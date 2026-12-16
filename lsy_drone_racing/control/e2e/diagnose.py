"""Find out where a policy fails, by flying it many times in the training environment.

Every episode starts on the start pad and the policy flies without exploration noise. The report
is printed once for the fixed track of the config (level 2) and once for random tracks (level 3):
how many episodes finish, what ended the others and at which gate of the sequence.

Run from the repository root:

    python -m lsy_drone_racing.control.e2e.diagnose --policy policy_l3.npz

The numbers come from the simplified training environment. They show what to work on, they do not
replace ``scripts/sim.py``.
"""

from __future__ import annotations

import fire
import jax
import jax.numpy as jnp
import numpy as np

from lsy_drone_racing.control.e2e import env
from lsy_drone_racing.control.e2e.train import POLICY_PATH, load_policy, policy_mean

CAUSES = ("finished", "target gate", "gate just passed", "other gate", "pole", "bounds", "timeout")


def fly(actor: list, track: env.Track, n_episodes: int, seed: int) -> tuple[np.ndarray, ...]:
    """Fly ``n_episodes`` and return for each one how it ended, at which target, and its length."""

    def cause_of_end(state: env.State, info: dict) -> jax.Array:
        """Index into ``CAUSES``. A gate hit is attributed to the gate closest to the drone."""
        nearest = jnp.argmin(jnp.linalg.norm(state.gates_pos - state.pos, axis=-1))
        gate = track.gate_sequence[state.target]
        last_gate = track.gate_sequence[jnp.maximum(state.target - 1, 0)]
        which_gate = jnp.where(nearest == gate, 1, jnp.where(nearest == last_gate, 2, 3))
        cause = jnp.where(info["out_of_bounds"], 5, 6)
        cause = jnp.where(info["hit_pole"], 4, cause)
        cause = jnp.where(info["hit_gate"], which_gate, cause)
        return jnp.where(info["finished"], 0, cause)

    def one_step(carry: tuple, _: None) -> tuple:
        states, alive, cause, target, length = carry
        obs = jax.vmap(env.observe_state, (0, None))(states, track)
        action = policy_mean(actor, obs[:, : actor[0][0].shape[0]])
        next_states, _, done, info = jax.vmap(env.step, (0, 0, None))(states, action, track)
        ends = alive & done
        cause = jnp.where(ends, jax.vmap(cause_of_end)(states, info), cause)
        target = jnp.where(ends, states.target, target)
        length = length + alive
        return (next_states, alive & ~done, cause, target, length), None

    @jax.jit
    def run(key: jax.Array) -> tuple:
        states = jax.vmap(env.reset, (0, None))(jax.random.split(key, 2 * n_episodes), track)
        on_pad = states.target == 0  # Half of the resets start in the air, those are left out
        zeros = jnp.zeros(2 * n_episodes, dtype=jnp.int32)
        carry = (states, on_pad, zeros, zeros, zeros)
        (_, _, cause, target, length), _ = jax.lax.scan(one_step, carry, None, env.MAX_STEPS)
        return on_pad, cause, target, length

    on_pad, cause, target, length = (np.asarray(x) for x in run(jax.random.key(seed)))
    return cause[on_pad], target[on_pad], length[on_pad]


def diagnose(
    policy: str = POLICY_PATH.name,
    config: str = "level2.toml",
    n_episodes: int = 4096,
    seed: int = 0,
    **track_options: float,
):
    """Print where the policy fails on the fixed track and on random tracks.

    Args:
        policy: File name of the weights inside ``control/e2e/``.
        config: Level file in ``config/`` that defines the fixed track.
        n_episodes: Resets per track type. About half of them start on the pad and are counted.
        seed: Random seed, use the same one to compare two policies on the same tracks.
        track_options: Conditions as in training, e.g. ``--max_delay 4 --thrust_range 0.25``
            or ``--collision box``.
    """
    actor, max_tilt = load_policy(POLICY_PATH.with_name(policy))
    n_targets = len(env.load_track(config).gate_sequence)
    for name, share in (("Fixed track (level 2)", 0.0), ("Random tracks (level 3)", 1.0)):
        track = env.load_track(config, max_tilt=max_tilt, random_share=share, **track_options)
        cause, target, length = fly(actor, track, n_episodes, seed)
        finished = cause == 0
        lap_time = length[finished].mean() * env.CONTROL_DT if finished.any() else float("nan")
        print(
            f"\n{name}: {len(cause)} episodes, {finished.mean():.1%} finished, lap {lap_time:.2f} s"
        )
        print("  Failures in % of all episodes, by cause and by the gate the drone was heading to")
        print(" " * 20 + "".join(f"  gate {i + 1}" for i in range(n_targets)) + "   total")
        for c in range(1, len(CAUSES)):
            row = [np.mean((cause == c) & (target == t)) for t in range(n_targets)]
            cells = "".join(f"{100 * x:8.1f}" for x in [*row, sum(row)])
            print(f"  {CAUSES[c]:<18}{cells}")


if __name__ == "__main__":
    fire.Fire(diagnose)
