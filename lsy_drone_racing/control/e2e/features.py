"""Policy input and output of the v2 racer, shared by training and by the deployed controller.

Everything the v2 policy sees and commands is expressed in the **gate frame**: a level frame whose
x axis points through the next gate, in the direction the gate has to be passed. y points to the
left and z up. A track that is turned as a whole then looks the same to the policy, so what it
learns at one gate carries over to every other gate and to every random track.

Every function takes the array module ``xp`` as its first argument: ``jax.numpy`` in training,
``numpy`` in the controller. Both therefore run the very same code, and the policy can never be
fed a different input on the real drone than the one it was trained on.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from types import ModuleType

Array = Any  # A NumPy or a JAX array, depending on ``xp``

N_ROUTE = 3  # Gates of the route the policy is told about: the next gate and the two after it
N_ACTION_HISTORY = 2  # Past actions in the observation, lets the policy cope with delay
N_RAYS = 16  # Directions in which the policy is told how far the way is free of poles
RAY_RANGE = 2.0  # m, poles further away than this do not show up in the rays
RAY_CLEARANCE = 0.3  # m, a ray counts as blocked this far to the side of a pole
RAY_ANGLES = np.arange(N_RAYS) * 2 * np.pi / N_RAYS  # rad, in the gate frame, 0 = towards the gate


def obs_dim(n_gates: int, n_obstacles: int) -> int:
    """Length of the observation vector, see ``observe``."""
    drone = 3 + 9 + 3
    route = 4 + 7 * (N_ROUTE - 1)
    return drone + route + 6 * n_gates + 3 * n_obstacles + N_RAYS + 3 * N_ACTION_HISTORY


def gate_heading(xp: ModuleType, gate_rot: Array, direction: Array) -> tuple[Array, Array]:
    """Direction of the gate frame's x axis in the world, as (cos, sin) of its yaw angle.

    Args:
        xp: Array module.
        gate_rot: Rotation matrix of the next gate, shape (3, 3). Gates are passed along local x.
        direction: +1 if the gate is passed forwards, -1 if backwards.
    """
    x, y = gate_rot[0, 0] * direction, gate_rot[1, 0] * direction
    norm = xp.sqrt(x**2 + y**2) + 1e-9
    return x / norm, y / norm


def into_frame(xp: ModuleType, vectors: Array, cos: Array, sin: Array) -> Array:
    """Turn world vectors of shape (..., 3) into the gate frame."""
    x, y = vectors[..., 0], vectors[..., 1]
    return xp.stack([cos * x + sin * y, -sin * x + cos * y, vectors[..., 2]], axis=-1)


def action_to_world(xp: ModuleType, action: Array, cos: Array, sin: Array) -> Array:
    """Convert a policy action to the form that is sent on and remembered.

    The policy outputs [lean forward, lean left, thrust] in the gate frame, each in [-1, 1].
    Leaning forward tilts the drone towards the gate. The lean is limited to a circle, so the
    drone can tilt equally far in every direction.

    Returns:
        [roll, pitch, thrust] in [-1, 1] for a drone that keeps its yaw at zero.
    """
    action = xp.clip(action, -1.0, 1.0)
    shrink = 1.0 / xp.maximum(xp.sqrt(action[0] ** 2 + action[1] ** 2), 1.0)
    forward, left = action[0] * shrink, action[1] * shrink
    lean_x, lean_y = cos * forward - sin * left, sin * forward + cos * left  # World frame
    # Positive pitch leans the drone towards +x, positive roll towards -y
    return xp.stack([-lean_y, lean_x, action[2]])


def actions_in_frame(xp: ModuleType, actions: Array, cos: Array, sin: Array) -> Array:
    """Inverse of ``action_to_world`` for remembered actions of shape (N, 3).

    The gate frame turns whenever a gate is passed. Past actions are therefore stored in the
    world frame and turned into the current gate frame when the policy looks at them.
    """
    lean_x, lean_y = actions[:, 1], -actions[:, 0]
    forward, left = cos * lean_x + sin * lean_y, -sin * lean_x + cos * lean_y
    return xp.stack([forward, left, actions[:, 2]], axis=-1)


def pole_rays(xp: ModuleType, poles: Array) -> Array:
    """How blocked the way is in each of ``N_RAYS`` level directions around the drone.

    Like a coarse laser scan: each ray reports how far the drone could fly in its direction
    before it comes within ``RAY_CLEARANCE`` of a pole. A pole in the way shows up in the same
    input whichever pole it is, so the policy does not have to compare pole positions itself.

    Args:
        xp: Array module.
        poles: Level offsets from the drone to the poles in the gate frame, shape (O, 2).

    Returns:
        One value per ray: 0 if the way is free for ``RAY_RANGE``, 1 if blocked right here.
    """
    ray_x, ray_y = xp.asarray(np.cos(RAY_ANGLES)), xp.asarray(np.sin(RAY_ANGLES))
    along = ray_x[:, None] * poles[:, 0] + ray_y[:, None] * poles[:, 1]  # (N_RAYS, O)
    aside = -ray_y[:, None] * poles[:, 0] + ray_x[:, None] * poles[:, 1]
    blocked = (xp.abs(aside) < RAY_CLEARANCE) & (along > 0)
    reach = along - xp.sqrt(xp.maximum(RAY_CLEARANCE**2 - aside**2, 0.0))
    free = xp.clip(xp.where(blocked, reach, RAY_RANGE).min(axis=1), 0.0, RAY_RANGE)
    return 1.0 - free / RAY_RANGE


def observe(
    xp: ModuleType,
    pos: Array,
    vel: Array,
    rot: Array,
    gates_pos: Array,
    gates_rot: Array,
    gates_seen: Array,
    obstacles_pos: Array,
    obstacles_seen: Array,
    route: Array,
    directions: Array,
    exists: Array,
    last_actions: Array,
) -> Array:
    """Build the policy input.

    Args:
        xp: Array module, ``jax.numpy`` or ``numpy``.
        pos: Drone position, shape (3,).
        vel: Drone velocity, shape (3,).
        rot: Drone rotation matrix, shape (3, 3).
        gates_pos: Gate positions as currently known to the drone, shape (G, 3).
        gates_rot: Gate rotation matrices as currently known to the drone, shape (G, 3, 3).
        gates_seen: Which gates have been within sensor range, shape (G,).
        obstacles_pos: Pole positions as currently known to the drone, shape (O, 3).
        obstacles_seen: Which poles have been within sensor range, shape (O,).
        route: Ids of the next gates to pass, shape (N_ROUTE,).
        directions: Passing direction of those gates (+1 or -1), shape (N_ROUTE,).
        exists: 1 for route entries that are still to be passed, 0 after the last gate of the
            race, shape (N_ROUTE,).
        last_actions: Most recent actions as returned by ``action_to_world``, newest first,
            shape (N_ACTION_HISTORY, 3).

    The input has four groups:

    * Drone: velocity and attitude in the gate frame, position in the world (for the arena limits).
    * Route: where the next gate is, and where the two gates after it are and which way they
      face. The policy can so leave a gate already heading for the one that follows.
    * Things in the way: every gate, nearest first, given as the position of the drone in the
      frame of that gate (how far in front of its plane, how far off its center). The poles,
      nearest first, and the rays of ``pole_rays``.
    * The last actions.

    The seen flags tell the policy which positions are exact. An object that has not been seen
    yet may stand up to 15 cm from where it is reported.

    Returns:
        The observation vector of length ``obs_dim(G, O)``.
    """
    cos, sin = gate_heading(xp, gates_rot[route[0]], directions[0])
    turn = lambda v: into_frame(xp, v, cos, sin)  # noqa: E731
    gates_seen, obstacles_seen = gates_seen * 1.0, obstacles_seen * 1.0  # Flags as numbers
    exists = exists[:, None] * 1.0

    drone = [turn(vel), turn(rot.T).T, pos]
    # Route: the next gate, then the gates that follow it
    offset = turn(gates_pos[route] - pos)  # (N_ROUTE, 3)
    facing = turn(gates_rot[route][:, :, 0] * directions[:, None])[:, :2]
    seen = gates_seen[route][:, None]
    route_parts = [offset[0], seen[0], exists[1:] * offset[1:], exists[1:] * facing[1:]]
    route_parts += [exists[1:] * seen[1:], exists[1:]]
    # Gates as things in the way, nearest first
    to_drone = pos - gates_pos  # (G, 3)
    nearest = xp.argsort(xp.sqrt((to_drone**2).sum(axis=-1)))
    in_gate = (to_drone[:, :, None] * gates_rot).sum(axis=1)  # Drone in the frame of each gate
    gate_facing = turn(gates_rot[:, :, 0])[:, :2]
    gate_parts = [in_gate[nearest], gate_facing[nearest], gates_seen[nearest]]
    # Poles, nearest first. They are vertical, so only the level offset matters.
    poles = turn(obstacles_pos - pos)[:, :2]  # (O, 2)
    nearest = xp.argsort(xp.sqrt((poles**2).sum(axis=-1)))
    pole_parts = [poles[nearest], obstacles_seen[nearest], pole_rays(xp, poles)]

    parts = drone + route_parts + gate_parts + pole_parts
    parts += [actions_in_frame(xp, last_actions, cos, sin)]
    return xp.concatenate([xp.reshape(p, (-1,)) for p in parts])
