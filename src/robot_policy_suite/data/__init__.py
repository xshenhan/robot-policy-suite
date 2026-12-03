"""Data pipeline: recorded episodes in, trainer-ready datasets out.

`rps prepare` (`data.prepared`) is the entry point. The module command lines
(`python -m robot_policy_suite.data.<module>`) run single steps of it and are meant for
advanced use.

- `action_spaces`: registry of every `data.action_schema` value (dimensions and meaning).
- `geometry`: end-effector vector packing and rotation 6D conversions.
- `actions`: the `ee6d20_anchor` action space (chunks, episode-end tail policies, serving helpers).
- `spaces`: the six joint/end-effector action spaces.
- `xr1`: the `xr1_arms_delta14` action space.
- `arx_rosbag`, `cleaning`: conversion of ARX dual-arm ROS 2 bags into episodes, with
  static-frame trimming and fisheye rectification.
- `manifest`, `dataset`, `normalize`, `instructions`, `frame_cache`: data for the RPS
  training loop.
- `prepared`: what `rps prepare` writes for each trainer.
- `openpi`: OpenPI's training dataset and input transform.
- `export`: LeRobot, GR00T, WALL and LingBot dataset layouts.
- `xr1_native`: XR1's own dataset layout.
- `prepare_aligned`: opt-in parity gate against a reference XR1 conversion (`data.reference`).
"""
