# Real-Robot Verification Matrix

This page reports the real-robot evaluation of Robot Policy Suite. Every supported method was
trained and evaluated on a bimanual robot in each action space, which exercises every training loop,
upstream trainer adapter, action-space transform and serving transport end-to-end.

## Protocol

- **Task.** Single-object bimanual pick task (`pick_anything`) with 100 recorded demonstrations:
  90 training episodes (~9.9k frames at 30 Hz) and 10 held-out episodes for offline open-loop checks.
- **Preprocessing.** Static frames are trimmed and fisheye views are rectified to a 105° pinhole
  model ([data](data.md)).
- **Action spaces.** The six shared spaces, `{joint, ee} × {abs, delta, rel}` with absolute
  grippers, plus XR1's native `xr1_arms_delta14` space.
- **Normalization.** Clipped quantile normalization (`q01_q99`) for policies normalized by RPS, and
  each upstream trainer's native normalization otherwise (`bounds_99` for LingBot).
- **Closed-loop evaluation.** Up to 10 real-robot trials per cell across 10 fixed object placements.
  Policies were served through `rps serve`, with `--transport openpi` for joint spaces;
  end-effector spaces were served over the robot's native TCP transport, which is not part of this
  release.
- **Initialization modes.**
  - **Pretrained (`policy.init: pretrained`).** The robot-pretrained checkpoint, evaluated in the
    action space aligned with its pretraining.
  - **VLM initialization with augmentation (`policy.init: vlm`).** For VLAs, weights start from the
    base VLM (PaliGemma-3B for π0/π0.5, Prismatic 7B for OpenVLA, SmolVLM2 for SmolVLA,
    Cosmos-Reason2-2B for GR00T, Qwen2.5-VL-3B for WALL, Qwen3-VL-4B for LingBot and XR1), action
    modules are randomly initialized, and OpenPI-style image augmentation is enabled. ACT, which has
    no VLM, uses a frozen pretrained DINOv2 ViT-S/14 backbone with `policy.augmentation: openpi` in
    this setting.

## Closed-Loop Real-Robot Results

Each cell gives the number of successful trials out of the trials run (up to 10 per cell, at the
fixed object placements); the matrix contains 811 recorded trials in total. The Pretrained column
gives the native action space of the pretrained checkpoint in parentheses, and the six action-space
columns use VLM initialization with augmentation. Bold marks 10/10.

| Method / Engine | Pretrained (native space) | `joint_abs` | `joint_delta` | `joint_rel` | `ee_abs` | `ee_delta` | `ee_rel` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Re3Sim ACT** (`act`) | — | 7/10 | **10/10** | 9/10 | 7/10 | **10/10** | **10/10** |
| **GR00T N1.7-3B** (`groot`) | 7/10 (`ee_rel`) | 8/10 | 9/10 | **10/10** | 8/10 | **10/10** | 9/10 |
| **LingBot-VLA 2.0** (`lingbot`) | 9/10 (`joint_rel`) | 6/10 | 9/10 | 8/10 | 5/10 | **10/10** | **10/10** |
| **WALL-OSS-0.5** (`wall`) | **10/10** (`ee_rel`) | 7/10 | 4/10 | 7/10 | 8/10 | 8/10 | **10/10** |
| **XR1** (`xr1`, native `delta14`: **10/10**) | **10/10** (`xr1_arms_delta14`) | 8/10 | 4/10 | 9/10 | 6/10 | 8/10 | **10/10** |
| **π0 OpenPI JAX** (`pi0_openpi_jax`) | **10/10** (`joint_rel`) | 9/10 | 8/10 | **10/10** | 9/10 | 9/10 | 9/10 |
| **π0.5 OpenPI JAX** (`pi05_openpi_jax`) | **10/10** (`joint_rel`) | 3/10 | 8/10 | **10/10** | 8/10 | 7/10 | 9/10 |
| **π0.5 OpenPI PyTorch** (`pi05_openpi_pytorch`) | 8/10 (`joint_rel`) | 8/10 | 6/10 | 3/10 | 6/10 | 9/10 | 8/10 |
| **π0 RPS loop** (`pi0_rps`) | 8/10 (`joint_rel`) | 5/10 | 8/10 | 4/10 | 7/10 | 8/10 | **10/10** |
| **π0.5 RPS loop** (`pi05_rps`) | **10/10** (`joint_rel`) | 2/10 | 6/10 | 0/2 | 8/10 | 7/10 | 8/10 |
| **SmolVLA** (`smolvla`) | 7/10 (`joint_abs`) | 6/10 | **10/10** | 8/10 | **10/10** | **10/10** | **10/10** |
| **OpenVLA-OFT** (`openvla`) | 8/10 (`ee_delta`) | 1/5 | 5/10 | 3/10 | 0/4 | 7/10 | 3/10 |

## Engineering Findings Reflected in the Defaults

1. **Normalization of a resting arm (`q01_q99` default and state clipping).** In single-arm tasks
   on a bimanual robot, the idle arm has near-zero variance in the training data (`1e-4` std floor).
   Under unclipped `mean_std` normalization, a 5–15 mrad resting offset on the robot becomes a
   40–150σ input and produces erratic predictions. RPS therefore defaults to clipped `q01_q99`
   normalization (`data.normalization: q01_q99`), clips serving states to the training
   `[q01, q99]` range even for legacy `mean_std` checkpoints, and maps `q01_q99` to LingBot's
   `bounds_99`.
2. **VLM initialization versus random initialization (`policy.init: vlm`).** A multi-billion-parameter
   VLA whose vision and language weights are randomly initialized memorizes the training
   trajectories when trained on ~10k frames (1–2 mm training error, ~20 mm on held-out episodes,
   0–1/10 on the robot). Initializing from the base VLM (`policy.init: vlm`) with randomly
   initialized action modules reaches 8–10/10 for almost every method and space.
3. **Static frames and fisheye rectification.** Dropping static frames at the start and end of each
   episode and rectifying fisheye cameras during preparation avoids anchor-frame collapse and keeps
   the camera geometry identical between training and the client.
4. **Float32 action integration for GR00T.** Integrating the flow-matching action chunk of GR00T
   N1.7 in `bfloat16` quantizes absolute joint targets into ~3 mrad steps. RPS keeps the backbone in
   `bfloat16` and integrates the action trajectory in `float32` (`keep_float32_actions`), with no
   added latency.
5. **EMA and NCCL timeout for OpenPI PyTorch.** A rank-0 float32 parameter EMA (`train.ema_decay`)
   and a 60-minute default NCCL process-group timeout bring the training stability of OpenPI PyTorch
   in line with the JAX trainer.
