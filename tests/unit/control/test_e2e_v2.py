"""Checks of the v2 racer: the policy input is the same in training and on the drone."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.spatial.transform import Rotation

from lsy_drone_racing.control.e2e import env_v2, features


@pytest.mark.unit
def test_numpy_and_jax_observation_agree():
    track = env_v2.load_track()
    states = jax.vmap(env_v2.reset, (0, None))(jax.random.split(jax.random.key(0), 64), track)
    for i in range(64):
        state = jax.tree.map(lambda x: x[i], states)
        gates_pos, gates_rot, obstacles_pos = env_v2.known_track(state)
        ahead = state.target + jnp.arange(features.N_ROUTE)
        exists = ahead < track.gate_sequence.shape[0]
        ahead = jnp.minimum(ahead, track.gate_sequence.shape[0] - 1)
        args = (
            state.pos,
            state.vel,
            Rotation.from_euler("xyz", state.rpy).as_matrix(),
            gates_pos,
            gates_rot,
            state.gates_seen,
            obstacles_pos,
            state.obstacles_seen,
            track.gate_sequence[ahead],
            track.gate_direction[ahead],
            exists,
            jnp.ones((features.N_ACTION_HISTORY, 3)) * jnp.array([0.3, -0.5, 0.1]),
        )
        from_jax = features.observe(jnp, *args)
        from_numpy = features.observe(np, *(np.asarray(a) for a in args))
        assert from_jax.shape == (env_v2.OBS_DIM,)
        np.testing.assert_allclose(from_jax, from_numpy, atol=1e-4)


@pytest.mark.unit
def test_action_frame_round_trip():
    rng = np.random.default_rng(0)
    for _ in range(100):
        yaw = rng.uniform(-np.pi, np.pi)
        action = rng.uniform(-0.7, 0.7, 3)  # Inside the tilt circle, so nothing is clipped
        world = features.action_to_world(np, action, np.cos(yaw), np.sin(yaw))
        back = features.actions_in_frame(np, world[None], np.cos(yaw), np.sin(yaw))[0]
        np.testing.assert_allclose(back, action, atol=1e-9)


@pytest.mark.unit
def test_leaning_forward_flies_towards_the_gate():
    """A full lean forward must accelerate the drone along the gate frame's x axis."""
    track = env_v2.load_track(random_share=0.0, max_delay=0)
    state = env_v2.reset(jax.random.key(1), track)
    state = state._replace(pos=jnp.array([0.0, 0.0, 1.0]), vel=jnp.zeros(3), target=jnp.array(0))
    state = state._replace(step=jnp.array(100), rpy=jnp.zeros(3), thrust=state.mass * 9.81)
    gate_rot = env_v2.known_track(state)[1][track.gate_sequence[0]]
    cos, sin = features.gate_heading(jnp, gate_rot, track.gate_direction[0])
    for _ in range(10):
        state, *_ = env_v2.step(state, jnp.array([1.0, 0.0, 0.2]), track)
    forward = state.vel[0] * cos + state.vel[1] * sin
    sideways = -state.vel[0] * sin + state.vel[1] * cos
    assert forward > 0.5 and abs(sideways) < 0.2 * forward


@pytest.mark.unit
def test_rays_see_a_pole_ahead_only():
    rays = features.pole_rays(np, np.array([[1.0, 0.0], [50.0, 50.0]]))
    assert rays[0] == pytest.approx(1 - 0.7 / features.RAY_RANGE)
    assert np.all(rays[2:-1] == 0.0)


@pytest.mark.unit
def test_simple_pilot_passes_gates_from_its_observation():
    """A proportional pilot that only uses the policy input and output must get through a gate.

    The drone hovers about 1 m in front of the first gate of a random track, a little off its
    axis. The pilot leans towards the gate as the observation reports it. Random tracks turn the
    gate in every direction, so a wrong sign or a wrong rotation in the observation, in the
    action frame or in the reward would show up here.
    """
    track = env_v2.load_track(random_share=1.0, max_delay=0, thrust_center=1.0, thrust_range=0.0)
    n = 64

    def in_front_of_first_gate(key: jax.Array) -> env_v2.State:
        state = env_v2.reset(key, track)
        gate = track.gate_sequence[0]
        axes = Rotation.from_quat(state.gates_quat[gate]).as_matrix()
        offset = jax.random.uniform(key, (2,), minval=-0.3, maxval=0.3)
        pos = state.gates_pos[gate] - axes[:, 0] * track.gate_direction[0]
        pos = pos + axes[:, 1] * offset[0] + axes[:, 2] * offset[1]
        far = jnp.full_like(state.obstacles_pos, 10.0)  # No poles in this check
        state = state._replace(obstacles_pos=far, nominal_obstacles_pos=far, target=jnp.array(0))
        state = state._replace(pos=pos, vel=jnp.zeros(3), thrust=state.mass * 9.81)
        return state._replace(step=jnp.array(100, dtype=jnp.int32))

    def pilot(obs: jax.Array) -> jax.Array:
        vel, to_gate = obs[0:3], obs[15:18]
        ahead = to_gate[0] - 4.0 * jnp.linalg.norm(to_gate[1:])  # Line up before going in
        lean = jnp.stack([0.8 * ahead + 0.25, 1.2 * to_gate[1]]) - 0.5 * vel[:2]
        thrust = 3.0 * to_gate[2:] - 1.0 * vel[2:]
        return jnp.concatenate([jnp.clip(lean, -0.3, 0.3), jnp.clip(thrust, -1.0, 1.0)])

    def one_step(carry: tuple, _: None) -> tuple:
        states, alive, passed, reward = carry
        obs = jax.vmap(env_v2.observe_state, (0, None))(states, track)
        states, r, done, info = jax.vmap(env_v2.step, (0, 0, None))(
            states, jax.vmap(pilot)(obs), track
        )
        # The flight is only followed until it has passed the gate or crashed
        passed, reward = passed | (alive & info["passed"]), reward + alive * r
        return (states, alive & ~done & ~passed, passed, reward), None

    states = jax.vmap(in_front_of_first_gate)(jax.random.split(jax.random.key(2), n))
    carry = (states, jnp.ones(n, dtype=bool), jnp.zeros(n, dtype=bool), jnp.zeros(n))
    (_, _, passed, reward), _ = jax.lax.scan(one_step, carry, None, 150)
    assert jnp.mean(passed) > 0.8, f"only {jnp.mean(passed):.0%} of the flights pass the gate"
    assert jnp.all(reward[passed] > 0.5), "making way to a gate and passing it must pay off"
