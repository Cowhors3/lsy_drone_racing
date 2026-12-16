"""Geometry-based teacher for simulated randomized gate lessons."""

import os

import numpy as np
from crazyflow.dynamics import load_params
from lsy_drone_racing.control import Controller
from scipy.interpolate import make_interp_spline
from scipy.spatial.transform import Rotation


class GateTeacher(Controller):
    def __init__(self, obs, info, config):
        super().__init__(obs, info, config)
        params = load_params(config.sim.dynamics, config.sim.drone)
        self.mass = float(params["mass"])
        self.thrust_min = 4 * float(params["thrust_min"])
        self.thrust_max = 4 * float(params["thrust_max"])
        self.overlap = float(os.environ.get("ADR_L3_OVERLAP", "0"))
        self.ascent_lead = float(os.environ.get("ADR_L3_ASCENT_LEAD", "0"))
        self.descent_clearance = float(os.environ.get("ADR_L3_DESCENT_CLEARANCE", "0"))
        self.descent_lead = float(os.environ.get("ADR_L3_DESCENT_LEAD", "0"))
        self.transit_height = float(os.getenv("ADR_L3_TRANSIT_HEIGHT", "1.79"))
        self.crossing_taper = float(os.getenv("ADR_L3_CROSSING_TAPER", "0"))
        self.crossing_gain = float(os.getenv("ADR_L3_CROSSING_GAIN", "1"))
        self.vertical_gain = float(os.getenv("ADR_L3_VERTICAL_GAIN", "1"))
        self.descent_gain = float(
            os.getenv("ADR_L3_DESCENT_GAIN", str(self.vertical_gain))
        )
        self.look_ahead = os.getenv("ADR_L3_LOOK_AHEAD") == "1"
        self.diagonal = float(os.getenv("ADR_L3_DIAGONAL", "0"))
        self.finish_boost = float(os.getenv("ADR_L3_FINISH_BOOST", "0"))
        self.turn_blend = float(os.getenv("ADR_L3_TURN_BLEND", "0"))
        self.midcourse_shortcut = float(os.getenv("ADR_L3_MIDCOURSE_SHORTCUT", "0"))
        self.exit_lookahead = float(os.getenv("ADR_L3_EXIT_LOOKAHEAD", "0"))
        self.corner_clearance = float(os.getenv("ADR_L3_CORNER_CLEARANCE", "0"))
        self.spline_lookahead = float(os.getenv("ADR_L3_SPLINE_LOOKAHEAD", "0.55"))
        self.spline_clearance = float(os.getenv("ADR_L3_SPLINE_CLEARANCE", "0"))
        self.corner_radius = float(os.getenv("ADR_L3_CORNER_RADIUS", "0"))
        self.detour_preview = float(os.getenv("ADR_L3_DETOUR_PREVIEW", "0"))
        self.allow_side_detour = os.getenv("ADR_L3_SIDE_DETOUR") == "1"
        self.merge_descent = os.getenv("ADR_L3_MERGE_DESCENT") == "1"
        self.gate_preview_limit = float(os.getenv("ADR_L3_GATE_PREVIEW_LIMIT", "inf"))
        self.gate_preview = float(os.getenv("ADR_L3_GATE_PREVIEW", "0"))
        self.gate_release = float(os.getenv("ADR_L3_GATE_RELEASE", "0"))
        self.segment_pace = os.getenv("ADR_L3_SEGMENT_PACE") == "1"
        self.approach_gain = float(os.getenv("ADR_L3_APPROACH_GAIN", "1"))
        self.detour_search = os.getenv("ADR_L3_DETOUR_SEARCH") == "1"
        self.detour_offset = float(os.environ.get("ADR_L3_DETOUR_OFFSET", "0"))
        self.gate_clearance = float(os.environ.get("ADR_L3_GATE_CLEARANCE", "0.53"))
        self.shortcut = float(os.environ.get("ADR_L3_SHORTCUT", "0"))
        self.gate_scale = float(os.environ.get("ADR_L3_GATE_SCALE", "1.0"))
        self.pace = float(os.environ.get("ADR_L3_PACE", "1.0"))
        self.flat_only = os.environ.get("ADR_L3_FLAT_ONLY") == "1"
        self.flat_brake = float(os.environ.get("ADR_L3_FLAT_BRAKE", "0"))
        self.cruise = float(os.environ.get("ADR_L3_CRUISE", "1.0"))
        self.blend = float(os.environ.get("ADR_L3_BLEND", "1.0"))
        self.gate_alignment = float(os.environ.get("ADR_L3_GATE_ALIGNMENT", "0.12"))
        self.gate_blend = float(os.environ.get("ADR_L3_GATE_BLEND", "1.0"))
        self.transit_only = os.environ.get("ADR_L3_TRANSIT_ONLY") == "1"
        self.episode_callback()

    def clear_transfer(
        self,
        obs,
        start,
        entry,
        gate,
        center,
        normal,
        *,
        check_side=True,
        extra_clearance=0,
    ):
        if check_side and (start - center) @ normal > -0.32:
            return False
        poles = np.asarray(obs["obstacles_pos"])[:, :2]
        centers = np.asarray(obs["gates_pos"])
        ignore = {gate}
        previous = int(obs["gate_sequence"][self.stage - 1])
        previous_normal = Rotation.from_quat(
            np.asarray(obs["gates_quat"][previous])
        ).as_matrix()[:, 0]
        side = (np.stack([start, entry]) - centers[previous]) @ previous_normal
        margin = min(0.25, self.gate_release) if self.gate_release else 0.25
        if np.all(side > margin) or np.all(side < -margin):
            ignore.add(previous)
        gates = centers[[i for i in range(len(centers)) if i not in ignore], :2]
        points = np.vstack([poles, gates])
        start = start[:2]
        delta = entry[:2] - start
        t = np.clip((points - start) @ delta / max(delta @ delta, 1e-8), 0, 1)
        separation = np.linalg.norm(points - start - t[:, None] * delta, axis=1)
        return bool(
            np.all(
                separation
                > np.r_[
                    np.full(len(poles), self.shortcut + extra_clearance),
                    np.full(len(gates), self.gate_clearance + extra_clearance),
                ]
            )
        )

    def short_detour(self, obs, start, entry, gate, center, normal):
        """Try two intermediate points on either side of the direct route."""
        delta = entry - start
        length = np.linalg.norm(delta[:2])
        if length < 0.6:
            return None
        side = self.detour_offset * np.r_[-delta[1], delta[0], 0] / length
        fractions = (0.5, 0.3, 0.7) if self.detour_search else (0.5,)
        scales = (1, 1.6, 2.2) if self.detour_search else (1,)
        for scale in scales:
            for fraction in fractions:
                midpoint = start + fraction * delta
                for waypoint in (midpoint + scale * side, midpoint - scale * side):
                    if self.allow_side_detour and (start - center) @ normal >= 0:
                        continue
                    if self.clear_transfer(
                        obs,
                        start,
                        waypoint,
                        gate,
                        center,
                        normal,
                        check_side=not self.allow_side_detour,
                    ) and self.clear_transfer(
                        obs, waypoint, entry, gate, center, normal
                    ):
                        return waypoint
        return None

    def rounded_detour(self, obs, start, entry, gate, center, normal):
        """Trim a waypoint corner and check each chord of its Bézier fillet."""
        waypoint = self.detour
        approach = start - waypoint
        onward = entry - waypoint
        a, b = np.linalg.norm(approach), np.linalg.norm(onward)
        radius = min(self.corner_radius, 0.45 * a, 0.45 * b)
        if radius < 0.10:
            return None
        before = waypoint + (radius / a) * approach
        after = waypoint + (radius / b) * onward
        t = np.linspace(0, 1, 13)[:, None]
        curve = (1 - t) ** 2 * before + 2 * t * (1 - t) * waypoint + t**2 * after
        route = np.vstack((start, curve, entry))
        if any(
            not self.clear_transfer(
                obs,
                p,
                q,
                gate,
                center,
                normal,
                check_side=False,
                extra_clearance=self.corner_clearance,
            )
            for p, q in zip(route[:-1], route[1:])
        ):
            return None
        distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(route, axis=0), axis=1))]
        return route, distance

    def plan_spline(self, obs, start, entry, gate, center, normal):
        """Compare a direct spline with one candidate on each side."""
        delta = entry - start
        length = np.linalg.norm(delta)
        horizontal = np.linalg.norm(delta[:2])
        if horizontal < 0.6 or (start - center) @ normal >= -0.2:
            return None
        side = np.r_[-delta[1], delta[0], 0] / horizontal
        measured = np.asarray(obs["vel"])
        speed = np.linalg.norm(measured)
        initial = (
            measured / speed if speed > 0.2 and measured @ delta > 0 else delta / length
        )
        best, best_cost = None, np.inf
        for offset in (0, 0.65, -0.65, 1.0, -1.0):
            middle = 0.5 * (start + entry) + offset * side
            spline = make_interp_spline(
                [0, 0.5, 1],
                [start, middle, entry],
                bc_type=([(1, 0.55 * length * initial)], [(1, 0.55 * length * normal)]),
            )
            route = spline(np.linspace(0, 1, 21))
            if np.any((route - center) @ normal > -0.18):
                continue
            if any(
                not self.clear_transfer(
                    obs,
                    p,
                    q,
                    gate,
                    center,
                    normal,
                    check_side=False,
                    extra_clearance=self.spline_clearance,
                )
                for p, q in zip(route[:-1], route[1:])
            ):
                continue
            steps = np.diff(route, axis=0)
            lengths = np.linalg.norm(steps, axis=1)
            if np.any(lengths < 1e-5):
                continue
            direction = steps / lengths[:, None]
            bend = np.linalg.norm(np.diff(direction, axis=0), axis=1)
            distance = np.r_[0, np.cumsum(lengths)]
            cost = distance[-1] + 0.4 * np.sum(bend**2)
            if cost < best_cost:
                best, best_cost = (route, distance), cost
        return best

    def target_velocity(self, obs):
        pos = np.asarray(obs["pos"])
        count = int(obs["n_gates_passed"])
        stage = min(count, len(obs["gate_sequence"]) - 1)
        gate = int(obs["gate_sequence"][stage])
        center = np.asarray(obs["gates_pos"][gate])
        normal = Rotation.from_quat(np.asarray(obs["gates_quat"][gate])).as_matrix()[
            :, 0
        ]
        normal *= int(obs["gate_sequence_direction"][stage])
        if count != self.stage:
            self.exit_target = self.crossing_target if self.stage >= 0 else None
            self.detour = None
            self.detour_curve = None
            self.stage, self.crossing = count, False
            self.transit = 0 if count else 3
        entry = center - 0.48 * self.gate_scale * normal
        offset = pos - center
        depth = offset @ normal
        lateral = np.linalg.norm(offset - depth * normal)
        approach_offset = offset
        preview = self.gate_preview if lateral < self.gate_preview_limit else 0
        if preview:
            measured = np.asarray(obs["vel"])
            approach_offset = offset + preview * measured
        approach_depth = approach_offset @ normal
        approach_error = np.linalg.norm(approach_offset - approach_depth * normal)
        crossing_target = center + 0.42 * self.gate_scale * normal
        if self.merge_descent and self.transit == 2 and self.exit_target is None:
            if depth < -0.22 * self.gate_scale and approach_error < 0.09:
                self.transit = 3
        if (
            self.transit == 3
            and self.detour is None
            and depth < -0.22 * self.gate_scale
            and approach_error < self.gate_alignment
            and np.linalg.norm(pos - entry) < 0.24 + preview
        ):
            self.crossing = True
        if self.crossing and depth > 0.18:
            self.crossing = False
        if (
            self.exit_lookahead
            and self.crossing
            and stage + 1 < len(obs["gate_sequence"])
        ):
            next_gate = int(obs["gate_sequence"][stage + 1])
            onward = np.asarray(obs["gates_pos"][next_gate]) - center
            onward -= (onward @ normal) * normal
            lateral_direction = onward / max(np.linalg.norm(onward), 1e-6)
            weight = np.clip((depth + 0.28) / 0.28, 0, 1)
            offset = self.exit_lookahead * weight * lateral_direction
            poles = np.asarray(obs["obstacles_pos"])[:, :2]
            if np.all(
                np.linalg.norm(poles - (crossing_target + offset)[:2], axis=1) > 0.4
            ):
                crossing_target += offset
        self.crossing_target = crossing_target
        if (
            self.exit_target is not None
            and np.linalg.norm(pos - self.exit_target)
            < (0.17 + self.gate_release) * self.gate_scale
        ):
            self.exit_target = None
        if (
            self.shortcut
            and self.transit == 0
            and self.exit_target is None
            and self.lift is None
        ):
            start = pos + 0.15 * np.asarray(obs["vel"])
            spline = (
                self.plan_spline(obs, start, entry, gate, center, normal)
                if self.spline_clearance
                else None
            )
            if spline is not None:
                self.detour_curve = spline
                self.detour = spline[0][len(spline[0]) // 2]
                self.rounded_detours += 1
                self.transit = 3
            elif self.clear_transfer(obs, start, entry, gate, center, normal):
                self.transit = 3
            elif self.detour_offset:
                self.detour = self.short_detour(obs, start, entry, gate, center, normal)
                if self.detour is not None:
                    if self.corner_radius:
                        self.detour_curve = self.rounded_detour(
                            obs, start, entry, gate, center, normal
                        )
                        self.rounded_detours += self.detour_curve is not None
                    self.transit = 3
        if (
            self.midcourse_shortcut
            and self.stage > 0
            and self.transit < 2
            and self.exit_target is None
            and self.lift is not None
            and np.linalg.norm(pos[:2] - entry[:2]) < self.midcourse_shortcut
            and self.clear_transfer(
                obs, pos + 0.12 * np.asarray(obs["vel"]), entry, gate, center, normal
            )
        ):
            self.transit = 3
        if self.detour_curve is not None:
            route, distance = self.detour_curve
            if (pos - route[-2]) @ (route[-1] - route[-2]) >= 0:
                self.detour = self.detour_curve = None
        elif self.detour is not None:
            waypoint_distance = np.linalg.norm(pos - self.detour)
            if waypoint_distance < 0.19 or (
                self.detour_preview
                and waypoint_distance < 0.19 + self.detour_preview
                and self.clear_transfer(
                    obs,
                    pos + 0.10 * np.asarray(obs["vel"]),
                    entry,
                    gate,
                    center,
                    normal,
                )
            ):
                self.detour = None
        target = self.crossing_target if self.crossing else entry
        if self.detour_curve is not None:
            route, distance = self.detour_curve
            segments = np.diff(route, axis=0)
            lengths = np.diff(distance)
            fractions = np.clip(
                np.sum((pos - route[:-1]) * segments, axis=1) / lengths**2, 0, 1
            )
            points = route[:-1] + fractions[:, None] * segments
            closest = np.argmin(np.linalg.norm(points - pos, axis=1))
            ahead = self.spline_lookahead if self.spline_clearance else 0.55
            lookahead = (
                distance[closest] + fractions[closest] * lengths[closest] + ahead
            )
            target = np.array(
                [np.interp(lookahead, distance, axis) for axis in route.T]
            )
        elif self.detour is not None:
            target = self.detour
        if self.exit_target is not None:
            target = self.exit_target
        elif self.transit < 3:
            if self.transit == 0:
                if self.lift is None:
                    self.lift = np.r_[pos[:2], self.transit_height]
                target = self.lift.copy()
                if self.overlap:
                    delta = entry[:2] - self.lift[:2]
                    direction = delta / max(np.linalg.norm(delta), 1e-6)
                    target[:2] += (
                        direction
                        * self.overlap
                        * np.clip(
                            (pos[2] - (self.transit_height - 0.17) + self.ascent_lead)
                            / (0.1 + self.ascent_lead),
                            0,
                            1,
                        )
                    )
                if self.diagonal:
                    direction = entry[:2] - pos[:2]
                    direction /= max(np.linalg.norm(direction), 1e-6)
                    objects = np.vstack((obs["obstacles_pos"], obs["gates_pos"]))
                    relative = objects[:, :2] - pos[:2]
                    separation = np.linalg.norm(relative, axis=1)
                    if self.look_ahead:
                        forward = relative @ direction
                        sideways = np.linalg.norm(
                            relative - forward[:, None] * direction, axis=1
                        )
                        blocking = (forward > 0) & (sideways < 0.45)
                        separation = np.where(blocking, separation, np.inf)
                    room = np.clip((separation.min() - 0.30) / 0.50, 0, 1)
                    height = np.clip((pos[2] - 1.05) / 0.65, 0, 1)
                    target[:2] += direction * self.diagonal * room * height
                if pos[2] > self.transit_height - 0.07:
                    self.transit = 1
            elif self.transit == 1:
                target = np.r_[entry[:2], self.transit_height]
                distance = np.linalg.norm(pos[:2] - entry[:2])
                if self.descent_lead:
                    # Release altitude progressively as the approach point comes into reach.
                    transition = np.clip(
                        (self.descent_lead - distance) / self.descent_lead, 0, 1
                    )
                    poles = np.asarray(obs["obstacles_pos"])[:, :2]
                    clearance = np.linalg.norm(poles - pos[:2], axis=1)
                    if np.all(clearance > self.descent_clearance):
                        target[2] += transition**2 * (entry[2] - target[2])
                if distance < 0.10 + self.overlap:
                    self.transit = 2
            else:
                target = entry
                if np.linalg.norm(pos - entry) < 0.14:
                    self.transit = 3
        else:
            self.lift = None
        transfer = self.transit < 3 and self.exit_target is None
        if self.flat_only:
            transfer = transfer and self.transit == 1
        pace = self.pace * (self.cruise if transfer else 1.0)
        velocity = 1.8 * pace * (target - pos)
        velocity *= min(
            1.0,
            pace
            * (1.35 if self.transit == 1 else 0.95)
            / max(np.linalg.norm(velocity), 1e-6),
        )
        if self.transit == 3 and not self.crossing and self.exit_target is None:
            distance = np.linalg.norm(target - pos)
            boost = (self.approach_gain - 1) * np.clip((distance - 0.45) / 0.8, 0, 1)
            if self.segment_pace:
                direction = (target - pos) / max(distance, 1e-6)
                measured = np.asarray(obs["vel"])
                sideways = np.linalg.norm(measured - (measured @ direction) * direction)
                alignment = np.clip((measured @ direction + 0.2) / 0.9, 0, 1)
                poles = np.asarray(obs["obstacles_pos"])[:, :2] - pos[:2]
                lookahead = direction[:2] * min(distance, 0.85)
                fraction = np.clip(
                    poles @ lookahead / max(lookahead @ lookahead, 1e-6), 0, 1
                )
                clearance = np.linalg.norm(
                    poles - fraction[:, None] * lookahead, axis=1
                )
                room = np.clip((clearance.min() - 0.25) / 0.35, 0, 1)
                boost *= alignment * room * np.clip(1 - sideways / 0.85, 0, 1)
            velocity *= 1 + boost
        if self.crossing and self.exit_target is None:
            boost = self.crossing_gain - 1
            if stage + 1 == len(obs["gate_sequence"]):
                boost += self.finish_boost
            if self.crossing_taper:
                boost *= np.clip(1 - lateral / self.crossing_taper, 0, 1)
            velocity += boost * max(0.0, velocity @ normal) * normal
        if transfer and self.transit != 1:
            velocity[2] *= (
                self.vertical_gain if self.transit == 0 else self.descent_gain
            )
        if self.flat_brake and transfer and self.transit == 1:
            distance = np.linalg.norm(target[:2] - pos[:2])
            speed_limit = np.sqrt(2 * self.flat_brake * distance)
            velocity[:2] *= min(
                1.0, speed_limit / max(np.linalg.norm(velocity[:2]), 1e-6)
            )
        if not self.crossing and self.transit == 3:
            poles = np.asarray(obs["obstacles_pos"])[:, :2] - pos[:2]
            length = np.linalg.norm(poles, axis=1)
            direction = velocity[:2] / max(np.linalg.norm(velocity[:2]), 1e-6)
            front = poles @ direction
            side = poles @ np.array([-direction[1], direction[0]])
            risky = (front > 0) & (front < 0.65) & (np.abs(side) < 0.25)
            if np.any(risky):
                i = np.argmin(np.where(risky, length, np.inf))
                strength = np.clip((0.65 - front[i]) / 0.4, 0, 1)
                velocity[:2] -= (
                    np.sign(side[i] + 1e-6)
                    * strength
                    * 0.7
                    * np.array([-direction[1], direction[0]])
                )
        if self.reference_velocity is None:
            self.reference_velocity = velocity
        else:
            blend = self.blend
            if self.transit_only and (
                self.transit == 3 or self.exit_target is not None
            ):
                blend = self.gate_blend
            if self.turn_blend:
                norms = np.linalg.norm(velocity) * np.linalg.norm(
                    self.reference_velocity
                )
                cosine = (velocity @ self.reference_velocity) / max(norms, 1e-6)
                sharpness = np.clip((0.9 - cosine) / 0.9, 0, 1)
                blend += sharpness * (min(blend, self.turn_blend) - blend)
            self.reference_velocity += blend * (velocity - self.reference_velocity)
        return self.reference_velocity

    def compute_control(self, obs, info=None):
        error = self.target_velocity(obs) - np.asarray(obs["vel"])
        return self.track_velocity(error)

    def track_velocity(self, error):
        force = 5 * error + [0.0, 0.0, 9.81]
        force[2] = np.clip(force[2], 4, 15)
        roll = np.arctan2(-force[1], np.hypot(force[0], force[2]))
        pitch = np.arctan2(force[0], force[2])
        thrust = np.clip(
            self.mass * np.linalg.norm(force), self.thrust_min, self.thrust_max
        )
        return np.array([roll, pitch, 0.0, thrust], dtype=np.float32)

    def episode_callback(self):
        self.reference_velocity = None
        self.stage, self.crossing = -1, False
        self.exit_target = self.crossing_target = None
        self.lift, self.transit = None, 3
        self.detour = self.detour_curve = None
        self.rounded_detours = 0

    def step_callback(self, action, obs, reward, terminated, truncated, info):
        return False
