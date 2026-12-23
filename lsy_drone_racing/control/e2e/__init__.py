"""End-to-end reinforcement learning for drone racing.

* ``env.py``: training environment (drone model, track geometry, observation, reward).
* ``train.py``: PPO training loop, saves the policy weights to ``policy.npz``.
* ``diagnose.py``: flies a saved policy many times and reports where it fails.

The controller that flies the trained policy is ``control/xji_e2e_racer_np.py``.

The v2 racer sees and acts in the frame of the next gate. Its weights do not fit the files above:

* ``features.py``: policy input and output, shared by training and the controller.
* ``env_v2.py``: training environment, reuses the drone model and the tracks of ``env.py``.
* ``train_v2.py``: training (``train``) and a report of how flights end (``check``).

Its controller is ``control/xji_e2e_racer_v2.py``.
"""
