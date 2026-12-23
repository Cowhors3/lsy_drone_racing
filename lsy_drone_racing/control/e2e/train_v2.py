"""PPO training of the v2 racer (``env_v2.py``). The PPO algorithm itself is that of ``train.py``.

Run from the repository root. Train from scratch:

    python -m lsy_drone_racing.control.e2e.train_v2 train --out policy_v2a.npz

Continue saved weights with other settings, e.g. more time pressure:

    python -m lsy_drone_racing.control.e2e.train_v2 train --init policy_v2a.npz \
        --time_penalty 0.04 --out policy_v2b.npz

Fly saved weights many times in the training environment and print how the flights end:

    python -m lsy_drone_racing.control.e2e.train_v2 check --policy policy_v2a.npz

Every entry of ``env_v2.OPTIONS`` (``--time_penalty``, ``--max_tilt``, ``--thrust_center``, ...)
and of ``train.Config`` (``--total_steps``, ``--n_envs``, ...) can be set on the command line.
"""

from __future__ import annotations

import time
from pathlib import Path

import fire
import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import Array

from lsy_drone_racing.control.e2e import env_v2 as env
from lsy_drone_racing.control.e2e.train import (
    Batch,
    Config,
    advantages,
    init_mlp,
    log_prob,
    mlp,
    policy_mean,
    ppo_loss,
    read_layers,
    save_policy,
)

POLICY_DIR = Path(__file__).parent
CAUSES = ("finished", "gate", "pole", "bounds", "timeout")

# region 1. Networks


def init_params(key: Array, cfg: Config, init: str | None, max_tilt: float) -> dict:
    """Create actor, critic and the exploration noise level, or load them from ``init``."""
    if init is not None:
        data = dict(np.load(POLICY_DIR / init))
        assert data["w0"].shape[0] == env.OBS_DIM, f"{init} is not a v2 policy"
        assert abs(float(data["max_tilt"]) - max_tilt) < 1e-6, f"{init} needs the same --max_tilt"
        log_std = jnp.asarray(data["log_std"])
        return {"actor": read_layers(data), "critic": read_layers(data, "c"), "log_std": log_std}
    k_actor, k_critic = jax.random.split(key)
    return {
        "actor": init_mlp(k_actor, [env.OBS_DIM, *cfg.hidden, env.ACTION_DIM], 0.01),
        "critic": init_mlp(k_critic, [env.OBS_DIM, *cfg.hidden, 1], 1.0),
        "log_std": jnp.full(env.ACTION_DIM, cfg.init_log_std),
    }


# region 2. Rollout and update


def rollout(params: dict, states: env.State, key: Array, track: env.Track, cfg: Config) -> tuple:
    """Fly the current policy for ``n_steps`` in every environment."""

    def one_step(states: env.State, key: Array) -> tuple:
        obs = jax.vmap(env.observe_state, (0, None))(states, track)
        noise = jax.random.normal(key, (cfg.n_envs, env.ACTION_DIM))
        action = policy_mean(params["actor"], obs) + jnp.exp(params["log_std"]) * noise
        value = mlp(params["critic"], obs)[..., 0]
        states, reward, done, info = jax.vmap(env.step, (0, 0, None))(states, action, track)
        batch = Batch(obs, action, log_prob(params, obs, action), value, reward, done)
        return states, (batch, info)

    states, (batch, info) = jax.lax.scan(one_step, states, jax.random.split(key, cfg.n_steps))
    last_obs = jax.vmap(env.observe_state, (0, None))(states, track)
    last_value = mlp(params["critic"], last_obs)[..., 0]
    return states, batch, last_value, info


def make_update(track: env.Track, cfg: Config, optimizer: optax.GradientTransformation) -> callable:
    """Build the compiled function that does one rollout followed by one PPO update."""

    @jax.jit
    def update(
        params: dict, opt_state: optax.OptState, states: env.State, key: Array, time_penalty: Array
    ) -> tuple:
        k_rollout, k_shuffle = jax.random.split(key)
        current = track._replace(time_penalty=time_penalty)
        states, batch, last_value, info = rollout(params, states, k_rollout, current, cfg)
        adv, returns = advantages(batch, last_value, cfg)
        # Flatten (n_steps, n_envs, ...) to (n_samples, ...) for minibatch sampling
        data = jax.tree.map(lambda x: x.reshape(-1, *x.shape[2:]), (batch, adv, returns))

        def minibatch_step(carry: tuple, idx: Array) -> tuple:
            params, opt_state = carry
            mb = jax.tree.map(lambda x: x[idx], data)
            grads = jax.grad(ppo_loss)(params, *mb, cfg)
            updates, opt_state = optimizer.update(grads, opt_state)
            return (optax.apply_updates(params, updates), opt_state), None

        def epoch(carry: tuple, key: Array) -> tuple:
            idx = jax.random.permutation(key, cfg.n_envs * cfg.n_steps)
            return jax.lax.scan(minibatch_step, carry, idx.reshape(cfg.minibatches, -1))

        (params, opt_state), _ = jax.lax.scan(
            epoch, (params, opt_state), jax.random.split(k_shuffle, cfg.epochs)
        )
        episodes = jnp.maximum(info["done"].sum(), 1)
        stats = {
            "reward": batch.reward.mean(),  # Average reward per step
            "gates": info["passed"].sum() / episodes,  # Gates passed per episode
            "crash": info["crashed"].sum() / episodes,  # Share of episodes ending in a crash
            "finish": info["finished"].sum() / episodes,  # Share of episodes reaching the last gate
            "std": jnp.exp(params["log_std"]).mean(),  # Exploration noise of the policy
        }
        return params, opt_state, states, stats

    return update


# region 3. Check


def fly(actor: list, track: env.Track, n_episodes: int, seed: int) -> tuple[np.ndarray, ...]:
    """Fly from the start pad without exploration noise.

    Returns:
        For every episode how it ended (index into ``CAUSES``) and how many steps it took.
    """

    def one_step(carry: tuple, _: None) -> tuple:
        states, alive, cause, length = carry
        obs = jax.vmap(env.observe_state, (0, None))(states, track)
        states, _, done, info = jax.vmap(env.step, (0, 0, None))(
            states, policy_mean(actor, obs), track
        )
        how = jnp.where(info["hit_gate"], 1, jnp.where(info["hit_pole"], 2, 4))
        how = jnp.where(info["out_of_bounds"] & ~info["hit_gate"] & ~info["hit_pole"], 3, how)
        how = jnp.where(info["finished"], 0, how)
        cause = jnp.where(alive & done, how, cause)
        return (states, alive & ~done, cause, length + alive), None

    @jax.jit
    def run(key: Array) -> tuple:
        states = jax.vmap(env.reset, (0, None))(jax.random.split(key, 2 * n_episodes), track)
        on_pad = states.target == 0  # Half of the resets start in the air, those are left out
        zeros = jnp.zeros(2 * n_episodes, dtype=jnp.int32)
        carry = (states, on_pad, zeros, zeros)
        (_, _, cause, length), _ = jax.lax.scan(one_step, carry, None, env.MAX_STEPS)
        return on_pad, cause, length

    on_pad, cause, length = (np.asarray(x) for x in run(jax.random.key(seed)))
    return cause[on_pad], length[on_pad]


def check(
    policy: str,
    config: str = "level2.toml",
    n_episodes: int = 2048,
    seed: int = 0,
    **options: float,
):
    """Print how flights with saved weights end, on the fixed track and on random tracks.

    The numbers come from the training environment. They show what to work on, they do not
    replace ``scripts/sim.py``.

    Args:
        policy: File name of the weights inside ``control/e2e/``.
        config: Level file in ``config/`` that defines the fixed track.
        n_episodes: Resets per track type. About half of them start on the pad and are counted.
        seed: Random seed, use the same one to compare two policies on the same tracks.
        options: Conditions as in training, any entry of ``env_v2.OPTIONS``.
    """
    data = dict(np.load(POLICY_DIR / policy))
    options = {"max_tilt": float(data["max_tilt"])} | options
    for name, share in (("Fixed track (level 2)", 0.0), ("Random tracks (level 3)", 1.0)):
        track = env.load_track(config, **(options | {"random_share": share}))
        cause, length = fly(read_layers(data), track, n_episodes, seed)
        finished = cause == 0
        lap = length[finished].mean() * env.CONTROL_DT if finished.any() else float("nan")
        ends = ", ".join(f"{c} {np.mean(cause == i):.1%}" for i, c in enumerate(CAUSES))
        print(f"{name}: {len(cause)} flights, lap {lap:.2f} s | {ends}")


# region 4. Training loop


def train(
    config: str = "level2.toml",
    init: str | None = None,
    out: str = "policy_v2.npz",
    **options: float,
):
    """Train a v2 racing policy and save its weights.

    Args:
        config: Level file in ``config/`` that defines the fixed track.
        init: File name of saved v2 weights in ``control/e2e/`` to continue from, instead of
            starting with a random network.
        out: File name of the saved weights inside ``control/e2e/``.
        options: Any entry of ``env_v2.OPTIONS`` (how the policy is trained) or of
            ``train.Config`` (PPO settings), e.g. ``--time_penalty 0.04 --total_steps 1e9``.

    The time penalty rises from ``env_v2.R_TIME`` to ``--time_penalty`` during the first half of
    training. A policy that is hurried from the start never learns to finish the track. With
    ``init`` the policy can already fly, so the value applies from the first step.
    """
    ppo = {k: type(getattr(Config(), k))(v) for k, v in options.items() if k in Config._fields}
    cfg = Config()._replace(**ppo)
    options = env.OPTIONS | {k: v for k, v in options.items() if k not in Config._fields}
    track = env.load_track(config, **options)
    path = POLICY_DIR / out
    n_updates = cfg.total_steps // (cfg.n_envs * cfg.n_steps)
    schedule = optax.linear_schedule(
        cfg.learning_rate, 0.0, n_updates * cfg.epochs * cfg.minibatches
    )
    optimizer = optax.chain(
        optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(schedule, eps=1e-5)
    )

    key, k_params, k_envs = jax.random.split(jax.random.key(cfg.seed), 3)
    params = init_params(k_params, cfg, init, options["max_tilt"])
    opt_state = optimizer.init(params)
    states = jax.vmap(env.reset, (0, None))(jax.random.split(k_envs, cfg.n_envs), track)
    update = make_update(track, cfg, optimizer)

    batch_size = cfg.n_envs * cfg.n_steps
    print(f"Training on {jax.devices()[0]}: {n_updates} updates of {batch_size} steps")
    print(", ".join(f"{k} {v}" for k, v in options.items()))
    print(f"Start from {init or 'scratch'}, saving to {path.name}")
    start = time.time()
    for i in range(1, n_updates + 1):
        key, k_update = jax.random.split(key)
        ramp = 1.0 if init else min(1.0, 2 * i / n_updates)  # 0 -> 1 over the first half
        penalty = env.R_TIME + ramp * (options["time_penalty"] - env.R_TIME)
        params, opt_state, states, stats = update(params, opt_state, states, k_update, penalty)
        if i % 10 == 0 or i == n_updates:
            steps = i * batch_size
            print(
                f"{steps / 1e6:7.1f}M steps | {steps / (time.time() - start):8.0f} steps/s | "
                f"reward {stats['reward']:6.3f} | gates {stats['gates']:4.2f} | "
                f"crash {stats['crash']:4.2f} | finish {stats['finish']:4.2f} | "
                f"std {stats['std']:4.2f} | time penalty {penalty:5.3f}"
            )
            save_policy(params, options["max_tilt"], path)
    print(f"Done in {time.time() - start:.0f} s. Policy saved to {path}")
    check(out, config, **options)


if __name__ == "__main__":
    fire.Fire({"train": train, "check": check})
