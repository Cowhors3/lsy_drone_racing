"""Controller that flies the v2 racing policies (trained with ``e2e/train_v2.py``).

Each control step does three things:

1. Build the policy input from the environment observation with ``e2e/features.observe``, the
   same function that training uses.
2. Evaluate the policy network.
3. Convert the network output, given in the frame of the next gate, to an attitude command
   [roll, pitch, yaw, thrust].

Requires ``control_mode = "attitude"`` in the level config.

Flies ``e2e/policy_v2.npz`` by default. Set the environment variable ``E2E_POLICY`` to fly other
v2 weights, e.g. ``E2E_POLICY=policy_v2b.npz python scripts/sim.py --controller
xji_e2e_racer_v2.py``. Weights of the older racer need ``xji_e2e_racer_np.py``.

Every flight on the real drone is recorded to ``logs/<time>_<policy>.npz``, see ``FlightLog``.
Set ``E2E_LOG=1`` to record simulated flights too.
"""

from __future__ import annotations  # Python 3.10 type hints

import os
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from crazyflow.dynamics import load_params
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.control import Controller
from lsy_drone_racing.control.e2e import features
from lsy_drone_racing.control.xji_e2e_racer_np import FlightLog, load_policy, policy_mean

if TYPE_CHECKING:
    from numpy.typing import NDArray

POLICY_DIR = Path(__file__).parent / "e2e"


def route(obs: dict[str, NDArray]) -> tuple[NDArray, NDArray, NDArray]:
    """The next gates to pass: their ids, passing directions and whether they are still to come.

    After the last gate of the race the last one is repeated and marked as not to come.
    """
    sequence = np.asarray(obs["gate_sequence"])
    ahead = int(obs["n_gates_passed"]) + np.arange(features.N_ROUTE)
    exists = ahead < len(sequence)
    ahead = np.minimum(ahead, len(sequence) - 1)
    return sequence[ahead], np.asarray(obs["gate_sequence_direction"])[ahead], exists


class E2ERacerV2(Controller):
    """End-to-end neural network racing controller using the attitude interface."""

    def __init__(self, obs: dict[str, NDArray[np.floating]], info: dict, config: dict):
        """Load the policy.

        Args:
            obs: The initial observation of the environment's state.
            info: Additional environment information from the reset.
            config: The configuration of the environment.
        """
        super().__init__(obs, info, config)
        params = load_params(config.sim.dynamics, config.sim.drone)
        self._thrust_low = 4 * float(params["thrust_min"])
        self._thrust_high = 4 * float(params["thrust_max"])
        policy_file = os.environ.get("E2E_POLICY", "policy_v2.npz")
        self._layers, self._max_tilt = load_policy(POLICY_DIR / policy_file)
        n_inputs = features.obs_dim(len(obs["gates_pos"]), len(obs["obstacles_pos"]))
        assert self._layers[0][0].shape[0] == n_inputs, f"{policy_file} is not a v2 policy"
        # Past actions as [roll, pitch, thrust] in [-1, 1], newest first
        self._last_actions = np.zeros((features.N_ACTION_HISTORY, 3), dtype=np.float32)
        # Real flights (the deploy script has loaded ROS) are always recorded
        record = "rclpy" in sys.modules or os.environ.get("E2E_LOG") == "1"
        self._log = FlightLog(policy_file) if record else None

    def compute_control(
        self, obs: dict[str, NDArray[np.floating]], info: dict | None = None
    ) -> NDArray[np.floating]:
        """Compute the next attitude command.

        Args:
            obs: The current observation of the environment.
            info: Optional additional information as a dictionary.

        Returns:
            The command [roll, pitch, yaw, thrust] as a numpy array.
        """
        start = time.perf_counter()
        gates, directions, exists = route(obs)
        gates_rot = R.from_quat(obs["gates_quat"]).as_matrix()
        policy_input = features.observe(
            np,
            obs["pos"],
            obs["vel"],
            R.from_quat(obs["quat"]).as_matrix(),
            obs["gates_pos"],
            gates_rot,
            np.asarray(obs["gates_visited"]),
            obs["obstacles_pos"],
            np.asarray(obs["obstacles_visited"]),
            gates,
            directions,
            exists,
            self._last_actions,
        )
        output = policy_mean(self._layers, policy_input.astype(np.float32))
        # The policy acts in the frame of the next gate, the drone is commanded in the world frame
        heading = features.gate_heading(np, gates_rot[gates[0]], directions[0])
        action = features.action_to_world(np, output, *heading).astype(np.float32)
        self._last_actions = np.roll(self._last_actions, 1, axis=0)
        self._last_actions[0] = action
        # Map the action in [-1, 1] to tilt angles and total thrust, yaw stays at zero
        roll, pitch = action[:2] * self._max_tilt
        thrust = self._thrust_low + (action[2] + 1) / 2 * (self._thrust_high - self._thrust_low)
        command = np.array([roll, pitch, 0.0, thrust], dtype=np.float32)
        if self._log is not None:
            self._log.add(obs, action, command, start)
        return command

    def step_callback(
        self,
        action: NDArray[np.floating],
        obs: dict[str, NDArray[np.floating]],
        reward: float,
        terminated: bool,
        truncated: bool,
        info: dict,
    ) -> bool:
        """The policy keeps flying until the environment ends the episode."""
        return False

    def episode_callback(self):
        """Forget the action history of the previous episode and save its flight log."""
        self._last_actions[:] = 0.0
        if self._log is not None:
            self._log.save()
