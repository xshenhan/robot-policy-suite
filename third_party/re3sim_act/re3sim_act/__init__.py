"""Re3Sim's conditioned DINOv2 ACT model (`policies/act_plus_plus/detr`), vendored.

Source: https://github.com/InternRobotics/Re3Sim at 681da6f5d842f0de6c573a077926fe3722924708.
`models/` is `detr/models/` and `util/` is `detr/util/` (only `misc.py`), unchanged except that their
top-level `util` and `torch_utils` imports are package-relative and `dist.print0` replaces
`torch_utils.distributed`. ACT is MIT-licensed (LICENSE); its DETR parts are Apache-2.0 (LICENSE-DETR).
RPS's own adaptations live in `robot_policy_suite.methods.act.model`.
"""
