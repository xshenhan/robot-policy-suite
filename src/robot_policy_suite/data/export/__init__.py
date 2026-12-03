"""Dataset writers for the layouts that upstream trainers read.

`rps prepare` (or `rps export`) calls these modules:

- `lerobot`: the canonical LeRobot v2.1 export of `ee6d20_anchor` (read by OpenPI PyTorch and
  converted for WALL and LingBot), and the writer that every LeRobot-layout export shares.
- `groot`: GR00T's LeRobot dataset with its modality config, for `ee6d20_anchor` and the
  joint/end-effector action spaces.
- `wall_lingbot`: WALL, LingBot and OpenPI layouts converted from the canonical export.
- `wall_lingbot_spaces`: WALL and LingBot datasets of the joint/end-effector action spaces.
"""
