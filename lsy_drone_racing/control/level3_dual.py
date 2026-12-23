"""Level 3, 50 Hz attitude control. Select the strategy before starting a race."""

from pathlib import Path

import numpy as np
from lsy_drone_racing.control import Controller

STRATEGY = 1  # 1 = experiment 1, round 1560 | 9 = experiment 9, round 75


def rotation(q):
    """Rotation matrix for the simulator's xyzw quaternion."""
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def pole_features(obs):
    """Current and predicted clearance risk over the next half second."""
    offset = obs["obstacles_pos"] - obs["pos"]
    xy, velocity = offset[:, :2], obs["vel"][:2]
    time = np.clip((xy * velocity).sum(1) / max(0.05, (velocity**2).sum()), 0, 0.5)
    future = xy - velocity * time[:, None]
    margin = 0.23 + 0.08 * (~obs["obstacles_visited"].astype(bool))

    def risk(delta, height):
        distance = np.linalg.norm(delta, axis=1)
        return np.clip((margin - distance) / (margin - 0.10), 0, 1) * np.clip(
            (height + 0.15) / 0.12, 0, 1
        )

    now = risk(xy, offset[:, 2])
    ahead = risk(future, offset[:, 2] - obs["vel"][2] * time)
    side = future / np.maximum(np.linalg.norm(future, axis=1, keepdims=True), 0.04)
    return (
        np.column_stack((now, ahead, ahead[:, None] * side, ahead * time * 2)).astype("f").ravel()
    )


class Level3Dual(Controller):
    def __init__(self, obs, info, config):
        super().__init__(obs, info, config)
        if STRATEGY not in (1, 9):
            raise ValueError("Set STRATEGY to 1 or 9.")
        if config.env.control_mode != "attitude" or config.env.freq != 50:
            raise ValueError("Use level3_attitude.toml at 50 Hz.")
        self.strategy = STRATEGY
        path = Path(__file__).with_name(f"level3_strategy_{self.strategy}.npz")
        with np.load(path, allow_pickle=False) as data:
            self.low, self.high, self.tilt = data["limits"]
            self.actors = [
                {key: data[key][i] for key in data.files if key != "limits"} for i in range(2)
            ]
        self.episode_reset()

    def episode_reset(self):
        self.last_velocity = None
        self.action = np.zeros(3, dtype=np.float32)

    def inputs(self, obs, passed):
        """Keep the original 81 features in training order."""
        pos, vel = obs["pos"], obs["vel"]
        last = self.last_velocity if self.last_velocity is not None else vel
        order = obs["gate_sequence"]

        def gate(ahead):
            slot = min(passed + ahead, len(order) - 1)
            index = int(order[slot])
            frame = rotation(obs["gates_quat"][index])
            delta = obs["gates_pos"][index] - pos
            return (
                delta / 2,
                frame[:, 0] * obs["gate_sequence_direction"][slot],
                frame.T @ vel / 4,
                frame.T @ delta / 2,
                [obs["gates_visited"][index]],
            )

        poles = obs["obstacles_pos"][:, :2] - pos[:2]
        x = np.concatenate(
            (
                pos / 2,
                vel / 4,
                rotation(obs["quat"]).ravel(),
                obs["ang_vel"] / 15,
                self.action,
                *gate(0),
                *gate(1),
                poles.ravel() / 2,
                obs["obstacles_visited"],
                np.arange(len(order) + 1) == passed,
                (vel - last) / 0.02 / 20,
                *gate(2),
            )
        )
        return np.clip(x, -10, 10).astype(np.float32)

    def strategy_9(self, obs, x, hidden, output, actor):
        """Add pole risk and convert target vertical speed to normalized thrust."""
        cosine = max(x[14], 0.45)
        z = np.tanh(output[2])
        inputs = np.concatenate(([4 * x[5], cosine, z, cosine * z], hidden)).astype("f")
        speed = (inputs @ actor["speed_w"] + actor["speed_b"])[0]
        output[2] = np.arctanh(np.clip(speed / 9, -0.999, 0.999))
        output = output + pole_features(obs) @ actor["risk_w"] + actor["risk_b"]
        action = np.tanh(output)
        acceleration = 4 * (9 * action[2] - obs["vel"][2])
        thrust = 0.0434 * (9.81 + acceleration) / cosine
        action[2] = (
            2 * (np.clip(thrust, self.low, self.high) - self.low) / (self.high - self.low) - 1
        )
        return action

    def compute_control(self, obs, info=None):
        passed = int(obs["n_gates_passed"])
        actor = self.actors[int(passed > 0)]
        x = self.inputs(obs, passed)
        hidden = np.tanh(x @ actor["w0"] + actor["b0"])
        hidden = np.tanh(hidden @ actor["w1"] + actor["b1"])
        output = hidden @ actor["w2"] + actor["b2"]
        if self.strategy == 1:
            target = np.tanh(output)
        else:
            target = self.strategy_9(obs, x, hidden, output, actor)

        self.action += (target - self.action) * np.array([0.65, 0.65, 1], dtype="f")
        self.last_velocity = obs["vel"].copy()
        roll, pitch, power = np.clip(self.action, -1, 1)
        thrust = self.low + (power + 1) * 0.5 * (self.high - self.low)
        return np.array([self.tilt * roll, self.tilt * pitch, 0, thrust], dtype=np.float32)

    def step_callback(self, action, obs, reward, terminated, truncated, info):
        return False
