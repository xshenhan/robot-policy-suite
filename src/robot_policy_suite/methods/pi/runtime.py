"""Serving runtime for π0/π0.5 checkpoints of either OpenPI trainer (`load_upstream_runtime` for `rps serve`).

Training (`openpi_pytorch/upstream_entry.py`, `openpi_jax/upstream_entry.py`) feeds samples through
`data.openpi.Inputs`, which makes ee6d20_anchor chunks relative to the observation (both xyz blocks only)
and passes XR1 local deltas and joint/end-effector space chunks unchanged. OpenPI's own quantile
normalization, tokenization and padding are used as they are, so its output after `Unnormalize` already
is an action chunk of the action space. Written against OpenPI at the commit pinned in
third_party/sources.json.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np

from robot_policy_suite.serve.acceleration import compile_mode

# OpenPI pads actions to its model's width (32), with the action space's own columns first. The default
# is the width of ee6d20_anchor; the runtime passes the width of its action space.
ACTION_DIM = 20


def canonical_action(output, execution_horizon, action_dim=ACTION_DIM):
    """Strip OpenPI's padding and keep the executed prefix of the action chunk.

    Args:
        output: OpenPI's `(horizon, padded_width)` actions.
        execution_horizon: Number of leading actions to keep.
        action_dim: Width of the action space.

    Returns:
        np.ndarray: `(execution_horizon, action_dim)` float32 actions.

    Raises:
        ValueError: If the output has the wrong rank, is too narrow or too short.
    """
    actions = np.asarray(output, np.float32)
    if actions.ndim != 2 or actions.shape[1] < action_dim:
        raise ValueError(f"Unexpected OpenPI action shape: {actions.shape}")
    result = actions[:execution_horizon, :action_dim].copy()
    if len(result) != execution_horizon:
        raise ValueError("OpenPI returned an invalid action horizon")
    return result


def observation(sample, cameras):
    """Convert an RPS sample into OpenPI's LeRobot-style observation dict.

    Raises:
        ValueError: If a camera's frames are not a single `(1, H, W, C)` uint8 frame.
    """
    obs = {"observation.state": np.asarray(sample["state"], np.float32), "prompt": sample["prompt"]}
    for camera in cameras:
        frames = np.asarray(sample["images"][camera])
        if frames.ndim != 4 or frames.shape[0] != 1 or frames.dtype != np.uint8:
            raise ValueError(f"Expected one uint8 HWC frame for {camera}")
        obs[f"observation.images.{camera}"] = frames[0]
    return obs


def clip_state(sample, low, high):
    """Clip the state to the training q01/q99 range before OpenPI normalizes it.

    OpenPI's quantile normalization does not clip, and π0 feeds the state as a continuous input: a
    dimension that never moved in training (a resting arm, range ~1e-4) would otherwise reach the
    model tens of range-widths away when the robot rests a few milliradians from the training pose.
    States that OpenPI reshapes first (XR1's 60D state) have a different width and pass unchanged.

    Args:
        sample: An RPS sample; only `state` is replaced.
        low, high: Per-dimension q01 and q99 of the training state.

    Returns:
        dict: The sample with its state clipped, or `sample` itself if the widths differ.
    """
    state = np.asarray(sample["state"], np.float32)
    if state.shape != low.shape:
        return sample
    return {**sample, "state": np.clip(state, low, high)}


def train_config(cfg, checkpoint, pytorch_compile_mode=None):
    """Rebuild OpenPI's training-time model and transform config for serving.

    Normalization statistics come from the checkpoint's `assets/rps`.

    Args:
        cfg: The experiment configuration saved with the checkpoint.
        checkpoint: The OpenPI checkpoint directory.
        pytorch_compile_mode: torch.compile mode for a PyTorch model's sampler (None runs eagerly);
            JAX checkpoints ignore it.

    Returns:
        openpi.training.config.TrainConfig: The config for `policy_config.create_trained_policy`.
    """
    from openpi import transforms
    from openpi.models import pi0_config
    from openpi.shared import normalize
    from openpi.training import config as config_module

    from robot_policy_suite.data.actions import SCHEMA
    from robot_policy_suite.data.openpi import Inputs

    assets = checkpoint / "assets"
    p = cfg["policy"]
    pi05 = p["name"] == "pi05"
    schema = cfg["data"].get("action_schema", SCHEMA)

    @dataclasses.dataclass(frozen=True)
    class DataFactory(config_module.DataConfigFactory):
        def create(self, assets_dirs, model_config):
            return config_module.DataConfig(
                repo_id=None, asset_id="rps", norm_stats=normalize.load(assets / "rps"), prompt_from_task=True,
                use_quantile_norm=True, action_sequence_keys=("action",),
                data_transforms=transforms.Group(inputs=[Inputs(tuple(cfg["data"]["cameras"]), schema)]),
                model_transforms=config_module.ModelTransformFactory()(model_config))

    return config_module.TrainConfig(
        name="rps", exp_name="serve", project_name="robot-policy-suite",
        model=pi0_config.Pi0Config(pi05=pi05, action_horizon=p["horizon"], discrete_state_input=pi05,
                                   pytorch_compile_mode=pytorch_compile_mode),
        data=DataFactory(), assets_base_dir=str(assets.parent), wandb_enabled=False)


class OpenPIRuntime:
    """Runtime for a π0 or π0.5 checkpoint of OpenPI's JAX or PyTorch trainer.

    Args:
        cfg: The experiment configuration saved with the checkpoint.
        checkpoint: The checkpoint directory (`Path`).
        device: Torch device string for PyTorch checkpoints.

    Raises:
        ValueError: If the experiment uses the RPS training loop, or the checkpoint's format does not
            match `policy.engine` or lacks its normalization statistics.
    """

    def __init__(self, cfg, checkpoint, device):
        from robot_policy_suite.data.actions import dimensions
        from robot_policy_suite.methods.pi import ENGINES, engine
        selected = engine(cfg)
        if ENGINES[selected].launch is None:
            raise ValueError("This experiment trains with the RPS training loop (policy.engine: rps); serve a "
                             "step_* checkpoint of it, or an experiment with an OpenPI engine")
        weights = "model.safetensors" if selected == "openpi_pytorch" else "params/_METADATA"
        # OpenPI loads a checkpoint as PyTorch whenever model.safetensors exists, so a JAX checkpoint
        # must not contain one.
        if selected == "openpi_jax" and (checkpoint / "model.safetensors").is_file():
            raise ValueError(f"OpenPI checkpoint format mismatch at {checkpoint}; select a JAX checkpoint "
                             "without model.safetensors")
        if not (checkpoint / weights).is_file():
            raise ValueError(f"OpenPI checkpoint format mismatch at {checkpoint}; select a {selected} checkpoint "
                             f"with {weights}")
        stats_path = checkpoint / "assets/rps/norm_stats.json"
        if not stats_path.is_file():
            raise ValueError(f"Incomplete OpenPI checkpoint {checkpoint}: missing assets/rps/norm_stats.json")
        if not 1 <= cfg["policy"]["execution_horizon"] <= cfg["policy"]["horizon"]:
            raise ValueError("execution_horizon must be within [1, horizon]")
        from openpi.policies import policy_config

        self.cfg = cfg
        self.action_dim, _ = dimensions(cfg["data"]["action_schema"])
        stats = json.loads(stats_path.read_text())["norm_stats"]["state"]
        self.state_range = np.asarray(stats["q01"], np.float32), np.asarray(stats["q99"], np.float32)
        # Default to max-autotune for the PyTorch sampler, as OpenPI itself does.
        config = train_config(cfg, checkpoint, compile_mode(device, default="max-autotune"))
        self.policy = policy_config.create_trained_policy(config, checkpoint, pytorch_device=device)

    def predict_sample(self, sample):
        """Return the first `policy.execution_horizon` actions of the predicted chunk, `(T, D)` float32."""
        output = self.policy.infer(observation(clip_state(sample, *self.state_range), self.cfg["data"]["cameras"]))
        return canonical_action(output["actions"], self.cfg["policy"]["execution_horizon"], self.action_dim)


def load_upstream_runtime(cfg, checkpoint, contract, device):
    """Load an OpenPI checkpoint for `rps serve`; `contract` is unused."""
    # OpenPI reads the PaliGemma tokenizer from $OPENPI_DATA_HOME/big_vision and downloads it when it is
    # missing there.
    checkpoint = Path(checkpoint)
    return OpenPIRuntime(cfg, checkpoint, device)
