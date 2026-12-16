"""Level 3 attitude policy, verified at training cycle 752 (50 Hz)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial.transform import Rotation

from lsy_drone_racing.control import Controller

if TYPE_CHECKING:
    from ml_collections import ConfigDict


def gate_features(obs: dict, slot: int) -> tuple:
    """Describe a gate in world coordinates and in its local frame."""
    gate = int(obs["gate_sequence"][slot])
    direction = obs["gate_sequence_direction"][slot]
    frame = Rotation.from_quat(obs["gates_quat"][gate]).as_matrix()
    offset = obs["gates_pos"][gate] - obs["pos"]
    return (
        offset / 2,
        direction * frame[:, 0],
        frame.T @ obs["vel"] / 4,
        frame.T @ offset / 2,
        [obs["gates_visited"][gate]],
    )


class Level3PPO(Controller):
    """Use the launch policy until the first gate, then the racing policy."""

    def __init__(self, obs: dict, info: dict, config: ConfigDict) -> None:
        """Load both actors from the adjacent weights file."""
        super().__init__(obs, info, config)
        if config.env.control_mode != "attitude" or config.env.freq != 50:
            raise ValueError("Level3PPO requires attitude mode at 50 Hz.")

        with np.load(Path(__file__).with_suffix(".npz"), allow_pickle=False) as weights:
            self.layers = [(weights[f"w{i}"], weights[f"b{i}"]) for i in range(3)]
            self.min_thrust, self.max_thrust, self.max_tilt = weights["limits"]
        self.episode_reset()

    def episode_reset(self) -> None:
        """Clear velocity and command history between races."""
        self.previous_velocity = None
        self.action = np.zeros(3, dtype=np.float32)

    def inputs(self, obs: dict, passed: int) -> np.ndarray:
        """Keep the feature order and normalization used during training."""
        velocity = obs["vel"]
        last = velocity if self.previous_velocity is None else self.previous_velocity
        acceleration = (velocity - last) * 50
        count = len(obs["gate_sequence"])
        obstacles = obs["obstacles_pos"][:, :2] - obs["pos"][:2]
        features = np.concatenate(
            (
                obs["pos"] / 2,
                velocity / 4,
                Rotation.from_quat(obs["quat"]).as_matrix().ravel(),
                obs["ang_vel"] / 15,
                self.action,
                *gate_features(obs, min(passed, count - 1)),
                *gate_features(obs, min(passed + 1, count - 1)),
                obstacles.ravel() / 2,
                obs["obstacles_visited"],
                np.arange(count + 1) == passed,
                acceleration / 20,
            )
        )
        return np.clip(features, -10, 10).astype(np.float32)

    def compute_control(self, obs: dict, info: dict | None = None) -> np.ndarray:
        """Return roll, pitch, yaw in radians and total thrust in newtons."""
        passed = int(obs["n_gates_passed"])
        policy = int(passed > 0)
        output = self.inputs(obs, passed)
        for weight, bias in self.layers:
            output = np.tanh(output @ weight[policy] + bias[policy])

        # Smooth tilt commands while keeping the full thrust response.
        self.action += (output - self.action) * (0.65, 0.65, 1.0)
        self.previous_velocity = obs["vel"].copy()
        roll, pitch, power = np.clip(self.action, -1, 1)
        thrust = self.min_thrust + (power + 1) * 0.5 * (self.max_thrust - self.min_thrust)
        return np.array([roll * self.max_tilt, pitch * self.max_tilt, 0, thrust], dtype=np.float32)

    def step_callback(
        self,
        action: np.ndarray,
        obs: dict,
        reward: float,
        terminated: bool,
        truncated: bool,
        info: dict,
    ) -> bool:
        """Let the race environment decide when to stop."""
        return False
