"""Finite-horizon velocity MPC with a tabular reinforcement-learning pace policy."""

import os
from pathlib import Path

import numpy as np

from lsy_drone_racing.control.level3_hybrid.hybrid import LearnedTracker

ASSETS = Path(__file__).with_name("level3_hybrid")
DEFAULT_PROFILE = {
    "ADR_L3_APPROACH_GAIN": "2.25",
    "ADR_L3_ASCENT_LEAD": "0.15",
    "ADR_L3_BLEND": "0.25",
    "ADR_L3_CONTROL": "rl_mpc",
    "ADR_L3_CROSSING_GAIN": "1.20",
    "ADR_L3_CROSSING_TAPER": ".18",
    "ADR_L3_CRUISE": "1.15",
    "ADR_L3_DESCENT_CLEARANCE": "0.55",
    "ADR_L3_DESCENT_GAIN": "1.1",
    "ADR_L3_DESCENT_LEAD": "1.4",
    "ADR_L3_DETOUR_OFFSET": ".5",
    "ADR_L3_DETOUR_PREVIEW": ".35",
    "ADR_L3_DETOUR_SEARCH": "1",
    "ADR_L3_DIAGONAL": ".55",
    "ADR_L3_EXIT_LOOKAHEAD": ".11",
    "ADR_L3_FLAT_ONLY": "0",
    "ADR_L3_GATE_BLEND": ".4",
    "ADR_L3_GATE_PREVIEW": ".15",
    "ADR_L3_GATE_PREVIEW_LIMIT": ".15",
    "ADR_L3_GATE_RELEASE": ".20",
    "ADR_L3_GATE_SCALE": "0.75",
    "ADR_L3_LOOK_AHEAD": "1",
    "ADR_L3_MERGE_DESCENT": "1",
    "ADR_L3_MIDCOURSE_SHORTCUT": "1.15",
    "ADR_L3_MPC_EFFORT": ".016",
    "ADR_L3_OVERLAP": "0.16",
    "ADR_L3_PACE": "1.4",
    "ADR_L3_Q_FILE": "pace_q_responsive.npy",
    "ADR_L3_SEGMENT_PACE": "1",
    "ADR_L3_SHORTCUT": "0.25",
    "ADR_L3_SIDE_DETOUR": "1",
    "ADR_L3_TRACKER": "tracker_combined.npz",
    "ADR_L3_TRANSIT_ONLY": "1",
    "ADR_L3_VERTICAL_GAIN": "1.45",
}

PACE_FACTORS = (1.0, 0.88, 1.10, 1.20)
STATE_COUNT = 8


class RacingController(LearnedTracker):
    def __init__(self, obs, info, config):
        if config.env.control_mode != "attitude":
            raise ValueError("Level 3 hybrid controller requires attitude control mode")
        for name, value in DEFAULT_PROFILE.items():
            os.environ.setdefault(name, value)
        super().__init__(obs, info, config)
        self.base_cruise = self.cruise
        self.mode = os.getenv("ADR_L3_CONTROL", "rl_mpc")
        self.table = (
            np.load(
                ASSETS / os.environ["ADR_L3_Q_FILE"],
                allow_pickle=False,
            )
            if self.mode == "rl_mpc"
            else np.zeros((STATE_COUNT, len(PACE_FACTORS)))
        )
        self.interval = max(1, round(config.env.freq * 0.3))
        dt = 0.1
        horizon = 6
        influence = dt * np.tril(np.ones((horizon, horizon)))
        effort = float(os.getenv("ADR_L3_MPC_EFFORT", "0.03"))
        cost = influence.T @ influence + effort * np.eye(horizon)
        self.feedback = np.linalg.solve(cost, influence.T @ np.ones(horizon))[0]
        self.adaptive_feedback = float(os.getenv("ADR_L3_FEEDBACK_BOOST", "0"))
        self.tick = 0
        self.pace_action = 0

    def pace_state(self, obs):
        count = int(obs["n_gates_passed"])
        stage = min(count, len(obs["gate_sequence"]) - 1)
        gate = int(obs["gate_sequence"][stage])
        distance = np.linalg.norm(np.asarray(obs["gates_pos"][gate]) - obs["pos"])
        high = float(obs["pos"][2]) > 1.6
        return 4 * int(high) + int(np.digitize(distance, [0.65, 1.25, 2.0]))

    def compute_control(self, obs, info=None):
        if self.mode == "baseline":
            return super().compute_control(obs, info)
        if self.mode == "rl_mpc" and self.tick % self.interval == 0:
            self.pace_action = int(self.table[self.pace_state(obs)].argmax())
        self.tick += 1
        self.cruise = self.base_cruise * PACE_FACTORS[self.pace_action]
        reference = self.target_velocity(obs)
        measured = np.asarray(obs["vel"])
        error = reference - measured
        gain = self.feedback
        if self.adaptive_feedback:
            speed = np.linalg.norm(reference)
            along = (measured @ reference) / max(speed, 1e-6)
            lateral = np.linalg.norm(measured - along * reference / max(speed, 1e-6))
            matched = np.clip((along - 0.30) / 0.8, 0, 1)
            aligned = np.clip(1 - lateral / 0.6, 0, 1)
            gain *= 1 + self.adaptive_feedback * matched * aligned
        # MPC solves the velocity-integrator model over 0.6 s. The existing
        # inner loop accepts a velocity error calibrated at 5 m/s² per m/s.
        return self.track_velocity(error * (gain / 5.0))
