"""Training environment of the v2 racer, written in pure JAX.

Same drone model, tracks and collision rules as ``env.py``. What is new:

* The policy sees and acts in the frame of the next gate (``features.py``) instead of the world
  frame, and it is told about three gates of the route instead of two.
* Gates and poles in the way are described by how they lie relative to the drone and to its
  route (drone position in each gate frame, pole rays), not only by their coordinates.
* The reward no longer limits the speed, penalizes quick turns less, and guides the drone around
  the nearest edge of the gate just passed (over the top or around either side), not always over
  the top.
* The conditions that were found on the real drone are the defaults: thrust centered at 90 % of
  the model, and extra room around the frame of the gate just passed.

The file is organised like ``env.py``:

1. Constants        reward weights and the default training options
2. Track            the nominal track loaded from a ``config/*.toml`` file, and the options
3. Geometry         gate passing and collision checks, way to the next gate
4. Observation      what the policy sees
5. Reset and step   the usual RL interface

Weights of ``env.py`` and of this file do not fit each other: they take different inputs.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import toml
from crazyflow.dynamics import load_params
from jax import Array
from jax.scipy.spatial.transform import Rotation

from lsy_drone_racing.control.e2e import env as v1
from lsy_drone_racing.control.e2e import features
from lsy_drone_racing.control.e2e.env import (
    ACTION_DIM,
    CONTROL_DT,
    DELAY_BUFFER,
    GATE_DEPTH,
    GATE_OPENING,
    GATE_OUTER,
    MAX_STEPS,
    N_GATES,
    N_OBSTACLES,
    STAND_HALF_WIDTH,
    TAKEOFF_STEPS,
    State,
)

__all__ = ["ACTION_DIM", "CONTROL_DT", "MAX_STEPS", "OBS_DIM", "State", "Track", "load_track"]
__all__ += ["observe_state", "reset", "step"]

# region 1. Constants

OBS_DIM = features.obs_dim(N_GATES, N_OBSTACLES)

AIM_MAX_DISTANCE = 0.6  # How far in front of a gate the reward may place its aim point
DETOUR_CLEARANCE = 0.2  # Distance kept from the frame of the gate just passed when going around it
START_SPEED = 3.0  # m/s, episodes that start in flight do so with up to this speed

# Reward weights
R_PROGRESS = 1.0  # Per meter of way to the next gate
R_GATE = 3.0  # Bonus for passing a gate
R_TIME = 0.01  # Penalty per step at the start of training, rises to ``time_penalty``
R_ACTION_RATE = 0.01  # Penalty on action changes, keeps commands smooth for the real drone
R_POLE = 0.1  # Penalty per step right at a pole, fades to zero at POLE_MARGIN
POLE_MARGIN = 0.4  # m, horizontal distance the drone should keep from the poles
R_FLOOR = 0.5  # Penalty per step for sinking right at the floor, fades to zero at FLOOR_MARGIN
FLOOR_MARGIN = 0.3  # m, height below which the drone should not descend. Gates open at 0.5 m

# Training options and their defaults. Every one can be set on the command line of ``train_v2``.
OPTIONS = {
    # Share of episodes on a random track (level 3) instead of the fixed one (level 2)
    "random_share": 0.7,
    # Reward lost per step, the only term that rewards a short lap time
    "time_penalty": 0.02,
    # Reward lost by a crash. Larger values trade lap time for a higher share of finished laps
    "crash_penalty": 2.0,
    # Reward lost per (rad/s)^2 of roll and pitch rate. Small, so that quick turns stay cheap
    "spin_penalty": 0.0005,
    # rad, largest tilt the policy can command, in any direction
    "max_tilt": 1.0,
    # m, collision size of the drone as a sphere. 3 cm more than its arms
    "drone_radius": 0.10,
    # m, collision size of the poles. The real poles are 1.5 cm, thicker ones teach a wide berth
    "pole_radius": 0.08,
    # s, how far ahead the pole penalty checks the flight path
    "pole_lookahead": 0.5,
    # m, the frame of the gate just passed counts as larger by this much on every side. On the
    # real drone the turn back over that gate came out about 0.1 m lower than in simulation.
    "frame_clearance": 0.1,
    # Thrust of the drone relative to the model: center and half range of the randomization.
    # The real drone was measured at 0.80 to 0.89, depending on the battery.
    "thrust_center": 0.9,
    "thrust_range": 0.12,
    # rad, the real drone holds roll and pitch with up to this constant offset
    "bias_range": 0.03,
    # Commands arrive 0 to this many control steps (20 ms each) late
    "max_delay": 2,
}


# region 2. Track


class Track(NamedTuple):
    """Fixed track layout of the config, the training options and the drone model."""

    gates_pos: Array  # (G, 3)
    gates_rpy: Array  # (G, 3)
    obstacles_pos: Array  # (O, 3), top of each pole
    start_pos: Array  # (3,)
    gate_sequence: Array  # (S,) gate ids in the order they must be passed
    gate_direction: Array  # (S,) +1 forward pass, -1 reverse pass
    sensor_range: Array  # True object positions are only visible within this distance
    pos_low: Array  # (3,) flight area limits
    pos_high: Array  # (3,)
    # Randomization half ranges, the same as the level uses in simulation
    gate_pos_noise: Array  # (3,)
    gate_rpy_noise: Array  # (3,)
    obstacle_noise: Array  # (3,)
    # Training options, see ``OPTIONS``
    random_share: Array
    time_penalty: Array
    crash_penalty: Array
    spin_penalty: Array
    max_tilt: Array
    drone_radius: Array
    pole_radius: Array
    pole_lookahead: Array
    frame_clearance: Array
    thrust_center: Array
    thrust_range: Array
    bias_range: Array
    max_delay: Array
    # Drone model
    mass: Array
    thrust_low: Array  # N, total thrust limits
    thrust_high: Array
    thrust_coef: Array
    thrust_rate: Array
    drag: Array  # (3,) body frame drag coefficients
    rpy_coef: Array  # (3,)
    rpy_rates_coef: Array  # (3,)
    cmd_rpy_coef: Array  # (3,)


def load_track(config: str = "level2.toml", drone: str = "cf21B_500", **options: float) -> Track:
    """Load the fixed track and the drone parameters.

    Args:
        config: Level file in ``config/`` that defines the fixed track.
        drone: Name of the drone model.
        options: Any entry of ``OPTIONS``, the others keep their default.
    """
    unknown = set(options) - set(OPTIONS)
    assert not unknown, f"Unknown options {sorted(unknown)}, known are {sorted(OPTIONS)}"
    options = OPTIONS | options
    cfg = toml.load(Path(__file__).parents[3] / "config" / config)["env"]
    track, noise = cfg["track"], cfg["randomizations"]
    order = jnp.array(track["gate_order"])
    p = load_params("so_rpy_rotor_drag", drone)
    f32 = lambda x: jnp.asarray(x, dtype=jnp.float32)  # noqa: E731
    return Track(
        gates_pos=f32([g["pos"] for g in track["gates"]]),
        gates_rpy=f32([g["rpy"] for g in track["gates"]]),
        obstacles_pos=f32([o["pos"] for o in track["obstacles"]]),
        start_pos=f32(track["drones"][0]["pos"]),
        gate_sequence=jnp.abs(order) - 1,
        gate_direction=jnp.sign(order),
        sensor_range=f32(cfg["sensor_range"]),
        pos_low=f32(track["safety_limits"]["pos_limit_low"]),
        pos_high=f32(track["safety_limits"]["pos_limit_high"]),
        gate_pos_noise=f32(noise["gate_pos"]["kwargs"]["maxval"]),
        gate_rpy_noise=f32(noise["gate_rpy"]["kwargs"]["maxval"]),
        obstacle_noise=f32(noise["obstacle_pos"]["kwargs"]["maxval"]),
        **{name: f32(value) for name, value in options.items() if name != "max_delay"},
        max_delay=jnp.asarray(min(int(options["max_delay"]), DELAY_BUFFER)),
        mass=f32(p["mass"]),
        thrust_low=f32(4 * p["thrust_min"]),
        thrust_high=f32(4 * p["thrust_max"]),
        thrust_coef=f32(p["cmd_f_coef"]),
        thrust_rate=f32(p["thrust_dyn_coef"]),
        drag=f32(p["drag_matrix"]).diagonal(),
        rpy_coef=f32(p["rpy_coef"]),
        rpy_rates_coef=f32(p["rpy_rates_coef"]),
        cmd_rpy_coef=f32(p["cmd_rpy_coef"]),
    )


# region 3. Geometry


def check_gates(last_pos: Array, state: State, track: Track) -> tuple[Array, Array]:
    """Check the motion of one step, from ``last_pos`` to ``state.pos``, against all gates.

    Returns:
        passed: True if the drone flew through its target gate in the right direction.
        crashed: True if the drone touched any gate frame or stand, or backed out of the gate it
            has just passed.
    """
    last = v1.to_gate_frames(last_pos, state.gates_pos, state.gates_quat)  # (G, 3)
    now = v1.to_gate_frames(state.pos, state.gates_pos, state.gates_quat)
    reach = track.drone_radius
    # Where did the drone cross each gate plane? If it did not cross, use the current position.
    crossed = last[:, 0] * now[:, 0] < 0
    alpha = jnp.where(crossed, last[:, 0] / (last[:, 0] - now[:, 0]), 1.0)
    yz = last[:, 1:] + alpha[:, None] * (now[:, 1:] - last[:, 1:])
    offset = jnp.abs(yz)  # Distance from the gate center line, sideways and vertically

    gate = track.gate_sequence[state.target]
    last_pass = jnp.maximum(state.target - 1, 0)
    last_gate = track.gate_sequence[last_pass]
    # The frame of the gate just passed counts as larger. The policy otherwise turns back around
    # it as close as this check allows, which is too close on the real drone.
    just_passed = (jnp.arange(N_GATES) == last_gate) & (state.target > 0) & (last_gate != gate)
    outer = GATE_OUTER + reach + track.frame_clearance * just_passed  # (G,)

    in_opening = jnp.all(offset < GATE_OPENING - reach, axis=-1)
    in_frame = ~in_opening & jnp.all(offset < outer[:, None], axis=-1)
    at_plane = crossed | (jnp.abs(now[:, 0]) < GATE_DEPTH + reach)
    hit_frame = at_plane & in_frame
    at_stand = jnp.all(jnp.abs(now[:, :2]) < STAND_HALF_WIDTH + reach, axis=-1)
    hit_stand = at_stand & (now[:, 2] < -GATE_OUTER)

    right_way = (now[gate, 0] - last[gate, 0]) * track.gate_direction[state.target] > 0
    passed = crossed[gate] & in_opening[gate] & right_way

    # A pass only needs the drone center to cross the gate plane. Without this rule the policy
    # learns to dip a few centimeters into a gate and reverse out of it when the next gate lies
    # behind it. Coming back through the opening of the gate just passed therefore ends the
    # episode, so the drone has to fly through completely and go around the frame.
    came_back = (now[last_gate, 0] - last[last_gate, 0]) * track.gate_direction[last_pass] < 0
    backed_out = crossed[last_gate] & in_opening[last_gate] & came_back
    backed_out &= (state.target > 0) & (last_gate != gate)  # The same gate may be the next target
    return passed, jnp.any(hit_frame | hit_stand) | backed_out


def check_obstacles(state: State, track: Track) -> Array:
    """True if the drone touches one of the vertical poles."""
    dist = jnp.linalg.norm(state.pos[:2] - state.obstacles_pos[:, :2], axis=-1)
    below_top = state.pos[2] < state.obstacles_pos[:, 2] + track.drone_radius
    return jnp.any((dist < track.pole_radius + track.drone_radius) & below_top)


def way_to_gate(
    pos: Array,
    gate_pos: Array,
    gate_quat: Array,
    direction: Array,
    last_gate_pos: Array,
    last_gate_quat: Array,
    has_last_gate: Array,
    clearance: Array,
) -> Array:
    """Length of the way from ``pos`` to the front of the next gate. Progress on it is rewarded.

    Flying straight at the gate center would pull a drone that is beside or behind the gate into
    the frame. The way therefore ends at an aim point in front of the gate, further out the more
    the drone is off the gate axis, which moves into the gate center as the drone lines up.

    The way leads around the gate the drone has just passed. If the straight line to the aim
    point goes back through that gate, the way bends around the nearest edge of its frame: over
    the top or around the left or the right side, whichever is shortest.
    """
    local = Rotation.from_quat(gate_quat).apply(pos - gate_pos, inverse=True)
    along = local[0] * direction  # Negative in front of the gate, positive behind it
    off_axis = jnp.linalg.norm(local[1:]) + 2.0 * jnp.maximum(along, 0.0)
    normal = Rotation.from_quat(gate_quat).as_matrix()[:, 0] * direction
    aim = gate_pos - normal * jnp.minimum(off_axis, AIM_MAX_DISTANCE)

    # Does the straight line cross the plane of the last gate inside its frame?
    last_rot = Rotation.from_quat(last_gate_quat)
    a = last_rot.apply(pos - last_gate_pos, inverse=True)
    b = last_rot.apply(aim - last_gate_pos, inverse=True)
    crosses = a[0] * b[0] < 0
    hit = a + jnp.where(crosses, a[0] / (a[0] - b[0]), 0.0) * (b - a)
    edge = GATE_OUTER + DETOUR_CLEARANCE + clearance
    blocked = has_last_gate & crosses & (jnp.max(jnp.abs(hit[1:])) < edge)
    # Detour points just outside the frame, on the side of the gate where the drone currently is
    side = jnp.sign(a[0]) * DETOUR_CLEARANCE
    via = jnp.array([[side, hit[1], edge], [side, edge, hit[2]], [side, -edge, hit[2]]])
    detour = jnp.min(jnp.linalg.norm(via - a, axis=-1) + jnp.linalg.norm(b - via, axis=-1))
    return jnp.where(blocked, detour, jnp.linalg.norm(aim - pos))


# region 4. Observation


def known_track(state: State) -> tuple[Array, Array, Array]:
    """Gates and poles as the drone knows them: exact once seen, at their nominal pose before.

    Returns:
        Gate positions (G, 3), gate rotation matrices (G, 3, 3) and pole positions (O, 3).
    """
    seen = state.gates_seen[:, None]
    gates_pos = jnp.where(seen, state.gates_pos, state.nominal_gates_pos)
    gates_quat = jnp.where(seen, state.gates_quat, state.nominal_gates_quat)
    obstacles_pos = jnp.where(
        state.obstacles_seen[:, None], state.obstacles_pos, state.nominal_obstacles_pos
    )
    return gates_pos, Rotation.from_quat(gates_quat).as_matrix(), obstacles_pos


def observe_state(state: State, track: Track) -> Array:
    """Observation of a training state, with measurement noise on the drone state."""
    gates_pos, gates_rot, obstacles_pos = known_track(state)
    k_pos, k_vel, k_rpy = jax.random.split(jax.random.fold_in(state.key, 1), 3)
    pos = state.pos + v1.POS_NOISE * jax.random.normal(k_pos, (3,))
    vel = state.vel + v1.VEL_NOISE * jax.random.normal(k_vel, (3,))
    rpy = state.rpy + v1.RPY_NOISE * jax.random.normal(k_rpy, (3,))
    # After the last gate there is no further target: the last gate is repeated and marked
    n_targets = track.gate_sequence.shape[0]
    ahead = state.target + jnp.arange(features.N_ROUTE)
    exists = ahead < n_targets
    ahead = jnp.minimum(ahead, n_targets - 1)
    return features.observe(
        jnp,
        pos,
        vel,
        Rotation.from_euler("xyz", rpy).as_matrix(),
        gates_pos,
        gates_rot,
        state.gates_seen,
        obstacles_pos,
        state.obstacles_seen,
        track.gate_sequence[ahead],
        track.gate_direction[ahead],
        exists,
        state.actions[: features.N_ACTION_HISTORY],
    )


# region 5. Reset and step


def reset(key: Array, track: Track) -> State:
    """Start a new episode with a freshly randomized track and drone.

    The nominal track is the fixed one of the config or, in ``random_share`` of the episodes, a
    new random one. The true track is the nominal one plus noise, as in level 2 and level 3.

    Half of the episodes start on the start pad. The other half start in flight just behind a
    random gate, at any speed up to ``START_SPEED``, so that the later gates and fast passes are
    practised as often as the take off.
    """
    keys = jax.random.split(key, 20)

    def uniform(k: Array, half_range: Array | float, shape: tuple = ()) -> Array:
        return jax.random.uniform(k, shape, minval=-1.0, maxval=1.0) * half_range

    # Nominal track and start pad: fixed, or random with the pad anywhere inside the arena
    flat = jnp.array([1.0, 1.0, 0.0])
    random_track = jax.random.uniform(keys[17]) < track.random_share
    center, size = (track.pos_high + track.pos_low) / 2, (track.pos_high - track.pos_low) / 2
    fixed_pad = track.start_pos + uniform(keys[5], 0.1, (3,)) * flat
    random_pad = (center + uniform(keys[18], size - v1.START_MARGIN, (3,))) * flat
    random_pad = random_pad + track.start_pos * (1 - flat)  # Same height as the fixed pad
    pad_pos = jnp.where(random_track, random_pad, fixed_pad)
    layout = v1.random_layout(keys[19], pad_pos, track)
    nominal_gates_pos = jnp.where(random_track, layout[0], track.gates_pos)
    nominal_gates_rpy = jnp.where(random_track, layout[1], track.gates_rpy)
    nominal_obstacles_pos = jnp.where(random_track, layout[2], track.obstacles_pos)

    # True track
    gates_pos = nominal_gates_pos + uniform(keys[0], track.gate_pos_noise, track.gates_pos.shape)
    gates_rpy = nominal_gates_rpy + uniform(keys[1], track.gate_rpy_noise, track.gates_rpy.shape)
    gates_quat = Rotation.from_euler("xyz", gates_rpy).as_quat()
    obstacles_pos = nominal_obstacles_pos + uniform(
        keys[2], track.obstacle_noise, track.obstacles_pos.shape
    )

    # Start on the pad (target 0) or behind the gate that precedes a random target
    n_targets = track.gate_sequence.shape[0]
    target = jnp.where(
        jax.random.bernoulli(keys[3]), 0, jax.random.randint(keys[4], (), 1, n_targets)
    )
    prev_gate = track.gate_sequence[target - 1]
    exit_dir = Rotation.from_quat(gates_quat[prev_gate]).as_matrix()[:, 0]
    exit_dir = exit_dir * track.gate_direction[target - 1]
    behind = 0.25 + uniform(keys[6], 0.15)  # Distance already flown past the previous gate
    air_pos = gates_pos[prev_gate] + behind * exit_dir + uniform(keys[7], 0.08, (3,))
    air_speed = (0.5 + uniform(keys[8], 0.5)) * START_SPEED
    air_vel = air_speed * exit_dir + uniform(keys[9], 0.5, (3,))
    on_pad = target == 0
    pos = jnp.where(on_pad, pad_pos, air_pos)
    vel = jnp.where(on_pad, jnp.zeros(3), air_vel)

    mass = track.mass + uniform(keys[10], v1.MASS_RANGE)
    state = State(
        pos=pos,
        vel=vel,
        rpy=jnp.array([0.0, 0.0, 1.0]) * uniform(keys[14], v1.START_YAW_RANGE),
        rpy_rates=jnp.zeros(3),
        thrust=jnp.where(on_pad, track.thrust_low, mass * 9.81),
        actions=jnp.zeros((1 + DELAY_BUFFER, ACTION_DIM)),
        target=target,
        step=jnp.zeros((), dtype=jnp.int32),
        nominal_gates_pos=nominal_gates_pos,
        nominal_gates_quat=Rotation.from_euler("xyz", nominal_gates_rpy).as_quat(),
        nominal_obstacles_pos=nominal_obstacles_pos,
        gates_pos=gates_pos,
        gates_quat=gates_quat,
        obstacles_pos=obstacles_pos,
        gates_seen=jnp.zeros(track.gates_pos.shape[0], dtype=bool),
        obstacles_seen=jnp.zeros(track.obstacles_pos.shape[0], dtype=bool),
        mass=mass,
        thrust_scale=track.thrust_center + uniform(keys[11], track.thrust_range),
        rpy_gain=1.0 + uniform(keys[15], v1.RPY_GAIN_RANGE),
        rpy_bias=jnp.array([1.0, 1.0, 0.0]) * uniform(keys[16], track.bias_range, (3,)),
        delay=jax.random.randint(keys[12], (), 0, track.max_delay + 1),
        key=keys[13],
    )
    return v1.update_seen(state, track)


def step(state: State, action: Array, track: Track) -> tuple[State, Array, Array, dict]:
    """Apply one policy action, given in the frame of the next gate.

    Returns:
        The next state (already reset if the episode ended), the reward, the done flag, and a dict
        with episode statistics for logging.
    """
    gate = track.gate_sequence[state.target]
    direction = track.gate_direction[state.target]
    last_gate = track.gate_sequence[jnp.maximum(state.target - 1, 0)]

    # 1) Move the drone. The policy acts in the gate frame as the drone knows it. The command
    # that reaches the drone may be a few steps old.
    heading = features.gate_heading(jnp, known_track(state)[1][gate], direction)
    action = features.action_to_world(jnp, action, *heading)
    actions = jnp.concatenate([action[None], state.actions[:-1]])
    command = v1.action_to_command(
        actions[state.delay], track.thrust_low, track.thrust_high, track.max_tilt
    )
    moved = v1.simulate(state, command, track)

    # 2) Check what happened during this step
    passed, hit_gate = check_gates(state.pos, moved, track)
    out_of_bounds = jnp.any((moved.pos < track.pos_low) | (moved.pos > track.pos_high))
    out_of_bounds |= (moved.pos[2] <= 0.0) & (state.step > TAKEOFF_STEPS)  # Landed outside takeoff
    hit_pole = check_obstacles(moved, track)
    crashed = hit_gate | hit_pole | out_of_bounds
    target = state.target + passed
    finished = target >= track.gate_sequence.shape[0]
    timeout = state.step + 1 >= MAX_STEPS
    done = crashed | finished | timeout

    # 3) Reward: make way to the next gate, pass it, lose no time, stay smooth, keep away from
    # the poles and the floor, do not crash
    way = partial(
        way_to_gate,
        gate_pos=state.gates_pos[gate],
        gate_quat=state.gates_quat[gate],
        direction=direction,
        last_gate_pos=state.gates_pos[last_gate],
        last_gate_quat=state.gates_quat[last_gate],
        has_last_gate=(state.target > 0) & (last_gate != gate),
        clearance=track.frame_clearance,
    )
    # The true pole positions are only revealed at close range, so the policy must keep a margin
    pole_dist = v1.pole_clearance(moved.pos, moved.vel, state.obstacles_pos, track.pole_lookahead)
    too_close = jnp.maximum(1.0 - pole_dist / POLE_MARGIN, 0.0)
    # Diving to the floor and pulling out at the last moment is a fast way down from a high gate,
    # but it leaves a few centimeters of room. The take off is not penalized.
    sinking = (moved.vel[2] < 0) & (state.step > TAKEOFF_STEPS)
    too_low = jnp.maximum(1.0 - moved.pos[2] / FLOOR_MARGIN, 0.0) * sinking
    reward = (
        R_PROGRESS * (way(state.pos) - way(moved.pos))
        + R_GATE * passed
        - track.crash_penalty * crashed
        - track.time_penalty
        - R_ACTION_RATE * jnp.sum((action - state.actions[0]) ** 2)
        - track.spin_penalty * jnp.sum(moved.rpy_rates[:2] ** 2)
        - R_POLE * too_close
        - R_FLOOR * too_low
    )

    # 4) Continue the episode, or start a new one if it ended
    key, reset_key = jax.random.split(state.key)
    moved = moved._replace(actions=actions, target=target, step=state.step + 1, key=key)
    moved = v1.update_seen(moved, track)
    fresh = reset(reset_key, track)
    next_state = jax.tree.map(lambda a, b: jnp.where(done, a, b), fresh, moved)
    info = {"passed": passed, "crashed": crashed, "finished": finished, "done": done}
    info |= {"hit_gate": hit_gate, "hit_pole": hit_pole, "out_of_bounds": out_of_bounds}
    return next_state, reward, done, info
