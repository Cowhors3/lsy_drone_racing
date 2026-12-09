"""Use the geometric gate planner with a learned velocity tracking policy."""

import os
import sys
from pathlib import Path

import numpy as np

FOLDER = Path(__file__).resolve().parent
if str(FOLDER) not in sys.path:
    sys.path.insert(0, str(FOLDER))

from policy import load_policy, network  # noqa: E402
from teacher import GateTeacher  # noqa: E402


class LearnedTracker(GateTeacher):
    def __init__(self, obs, info, config):
        super().__init__(obs, info, config)
        weights = os.environ.get("ADR_L3_TRACKER", "tracker.npz")
        self.layers, _ = load_policy(Path(__file__).with_name(weights))

    def track_velocity(self, error):
        roll, pitch, thrust_delta = network(self.layers, error, np)
        thrust = np.clip(
            self.mass * (9.81 + 5.0 * thrust_delta), self.thrust_min, self.thrust_max
        )
        return np.array([roll, pitch, 0.0, thrust], dtype=np.float32)
