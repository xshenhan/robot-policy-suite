"""Serving runtime for checkpoints of WALL's trainer (`load_upstream_runtime`, used by `rps serve`).

WALL's trainer (wall-x at the commit pinned in third_party/sources.json) builds each batch with
`PreprocessedDataset.__getitem__` and `DataCollator`. Inference replays that preprocessing: it feeds one
RPS observation through the same wall-x objects, then inverts the loader's relative-action transform.
Only the geometry conversions are implemented here.

Checkpoints of the joint/end-effector spaces (`data.export.wall_lingbot_spaces`) use the export's own
layout: RPS vectors as stored (no row conversion), with `*_relative` keys only for `*_rel`. Their action
chunks are returned in the trained space: `*_rel` targets are restored to absolute and re-encoded with
`spaces.encode`; `*_abs` and `*_delta` chunks are WALL's vectors as they come.
"""
from __future__ import annotations

import copy
import logging
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from robot_policy_suite.data import spaces
from robot_policy_suite.data.actions import SCHEMA, anchor_relative, matrix_from_6d
from robot_policy_suite.data.export.wall_lingbot import convert_vectors
from robot_policy_suite.training.checkpoints import completed

# WALL's layout of ee6d20_anchor exports, written by `data.export.wall_lingbot.convert_vectors(..., "wall")`.
ACTION_LAYOUT = {"follow_left_ee_cartesian_pos_relative": 3, "follow_left_ee_rotation_6D_relative": 6,
                 "follow_left_gripper": 1, "follow_right_ee_cartesian_pos_relative": 3,
                 "follow_right_ee_rotation_6D_relative": 6, "follow_right_gripper": 1}
STATE_LAYOUT = {k.replace("_relative", ""): v for k, v in ACTION_LAYOUT.items()}
PADDING = "action_padding"  # In wall-x's RELATIVE_SKIP_KEYS: a virtual tail, absent from the LeRobot vectors.
# Files a WALL checkpoint must hold to be served.
CHECKPOINT_FILES = ("model.safetensors", "config.json", "config.yml", "norm_stats.json",
                    "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json")


def rows_matrix(rot6):
    """Convert WALL 6D rotations (the first two rows of R) to rotation matrices.

    Orthonormalizes with Gram-Schmidt, like wall-x's `so3_to_matrix_batch_nb`.
    """
    return matrix_from_6d(rot6).swapaxes(-1, -2)


def to_wall(values):
    """Convert canonical absolute 20D vectors (rotation columns) to WALL's absolute 20D (rotation rows)."""
    values = np.asarray(values, np.float32)
    return convert_vectors(values.reshape(-1, 20), "wall").reshape(values.shape)


def from_wall(values):
    """Convert WALL absolute 20D vectors to canonical absolute 20D vectors."""
    values = np.asarray(values, np.float32)
    flat = values.reshape(-1, 20)
    parts = []
    for start in (0, 10):
        rot = rows_matrix(flat[:, start + 3:start + 9])
        parts.extend((flat[:, start:start + 3], rot[:, :, 0], rot[:, :, 1], flat[:, start + 9:start + 10]))
    return np.concatenate(parts, -1).astype(np.float32).reshape(values.shape)


def absolute_from_relative(relative, state, dof_config):
    """Invert wall-x's `PreprocessedDataset._to_relative_action` exactly.

    Per non-padding key: `*_relative` positions add the state, `*rotation*_relative` keys use
    R_abs = R_rel @ R_state (the inverse of `_compute_delta_from_state_and_abs_rot`), and other keys
    pass through. The arithmetic runs in float64.

    Args:
        relative: `(T, D)` relative action chunk.
        state: `(D,)` anchor state in the same layout.
        dof_config: Ordered `{key: width}` layout of the vectors.

    Returns:
        np.ndarray: `(T, D)` absolute float32 actions.

    Raises:
        ValueError: For a relative rotation that is not 6D, or a layout whose width differs from the state.
    """
    relative, state = np.asarray(relative, np.float64), np.asarray(state, np.float64).reshape(-1)
    parts, cur = [], 0
    for key, dim in dof_config.items():
        if key == PADDING:
            continue
        value, anchor = relative[:, cur:cur + dim], state[cur:cur + dim]
        if "relative" not in key:
            parts.append(value)
        elif "rotation" in key:
            if dim != 6:
                raise ValueError(f"Only 6D relative rotation is supported: {key}")
            rot = rows_matrix(value).astype(np.float64) @ rows_matrix(anchor).astype(np.float64)
            parts.append(rot[:, :2, :].reshape(-1, 6))
        else:
            parts.append(value + anchor)
        cur += dim
    if cur != state.shape[0]:
        raise ValueError("WALL dof_config width differs from the state vector")
    return np.concatenate(parts, 1).astype(np.float32)


def rps_chunk(relative, state):
    """Map WALL's relative action chunk and the canonical anchor state to an RPS `ee6d20_anchor` chunk.

    Raises:
        ValueError: If the chunk is not `(T, 20)` or the state is not `(20,)`.
    """
    state = np.asarray(state, np.float32)
    relative = np.asarray(relative, np.float32)
    if relative.ndim != 2 or relative.shape[1] != 20 or state.shape != (20,):
        raise ValueError(f"Expected [horizon,20] WALL actions and a [20] state, got {relative.shape}, {state.shape}")
    return anchor_relative(from_wall(absolute_from_relative(relative, to_wall(state), ACTION_LAYOUT)), state)


def layouts(schema):
    """Return WALL's `(dof_config, agent_pos_config)` for ee6d20_anchor or a space, without action_padding."""
    if schema == SCHEMA:
        return ACTION_LAYOUT, STATE_LAYOUT
    from robot_policy_suite.data.export.wall_lingbot_spaces import wall_layout
    return tuple({k: v for k, v in layout.items() if k != PADDING} for layout in wall_layout(schema))


def space_chunk(chunk, state, schema):
    """Map WALL's action chunk of a joint/end-effector space export and the absolute state to `schema`.

    Raises:
        ValueError: If the chunk or state width differs from the space's layout.
    """
    _, mode = spaces.parse(schema)
    chunk, state = np.asarray(chunk, np.float32), np.asarray(state, np.float32)
    action_layout, _ = layouts(schema)
    width = sum(action_layout.values())
    if chunk.ndim != 2 or chunk.shape[1] != width or state.shape != (width,):
        raise ValueError(f"Expected [horizon,{width}] WALL actions and a [{width}] state, got {chunk.shape}, {state.shape}")
    # Only *_rel exports carry *_relative keys; for abs/delta this is the identity.
    result = absolute_from_relative(chunk, state, action_layout)
    if mode == "rel":
        result = spaces.encode(schema, state, result)
    return np.asarray(result, np.float32)


def default_recipe(contract):
    """Return the file name of the recipe `rps train` gave node 0's trainer, beside experiment.json.

    Runs that only have native-0.yaml, the recipe's earlier file name, still resolve to it.
    """
    from robot_policy_suite.methods._wall_lingbot.launch import RECIPE
    current = RECIPE.format(rank=0)
    return current if (Path(contract) / current).is_file() or not (Path(contract) / "native-0.yaml").is_file() \
        else "native-0.yaml"


def asset(contract, value):
    """Resolve a WALL asset path, expanding `~` and environment variables, against the experiment directory.

    Raises:
        ValueError: If an environment variable is unset.
        FileNotFoundError: If the file does not exist.
    """
    text = os.path.expanduser(os.path.expandvars(str(value)))
    if "$" in text:
        raise ValueError(f"Unresolved environment variable in WALL asset path: {value}")
    path = Path(text) if Path(text).is_absolute() else Path(contract) / text
    if not path.is_file():
        raise FileNotFoundError(f"Missing WALL asset: {path}")
    return path.resolve()


def training_data(train):
    """Return `(flat config, lerobot config, dataload config)`, derived as wall-x's LeRobot build.py and
    loader.py derive them."""
    from wall_x.data.backends.lerobot.build import _build_flat_config
    from wall_x.data.backends.lerobot.loader import get_data_configs
    flat, lerobot = _build_flat_config(train)
    return flat, lerobot, get_data_configs(flat["data"])


class Observation:
    """One-frame stand-in for the LeRobotDataset that ``PreprocessedDataset`` wraps."""

    def __init__(self, camera_keys):
        self.meta = SimpleNamespace(camera_keys=camera_keys)
        self.item = None

    def __getitem__(self, index):
        return self.item

    def set(self, sample, cameras, horizon, schema=SCHEMA):
        """Store one RPS sample as the dataset item, in WALL's training format.

        Raises:
            ValueError: If a camera frame is not a single `(1, H, W, 3)` uint8 image.
        """
        import torch
        state = np.asarray(sample["state"], np.float32)
        state = to_wall(state) if schema == SCHEMA else state  # Space exports store RPS vectors.
        frames = {}
        for camera, key in zip(cameras, self.meta.camera_keys, strict=True):
            image = np.asarray(sample["images"][camera])
            if image.ndim != 4 or image.shape[0] != 1 or image.shape[-1] != 3 or image.dtype != np.uint8:
                raise ValueError(f"Expected one uint8 RGB frame for {camera}, got {image.shape} {image.dtype}")
            # As LeRobot's video decoding: uint8 -> float32 / 255, channels first (an exact uint8 round trip).
            frames[key] = torch.from_numpy(image[0]).permute(2, 0, 1).float() / 255
        # The action is a placeholder that only fixes dof_mask; the collated action_chunk is dropped.
        self.item = {**frames, "observation.state": torch.from_numpy(state),
                     "action": torch.from_numpy(np.repeat(state[None], horizon, 0)),
                     "task": sample["prompt"], "frame_index": torch.tensor(0)}


class Wall:
    """Runtime for a WALL checkpoint: predicts one action chunk per RPS sample.

    Args:
        cfg: The experiment configuration saved with the checkpoint.
        checkpoint: A completed WALL checkpoint directory.
        contract: The experiment directory, which holds the training recipe.
        device: Torch device for inference.

    Raises:
        ValueError: If the checkpoint has no completion marker.
        FileNotFoundError: If a checkpoint file or the training recipe is missing.
    """

    def __init__(self, cfg, checkpoint, contract, device):
        checkpoint = Path(checkpoint)
        if completed(checkpoint) is None:
            raise ValueError(f"WALL checkpoint {checkpoint} has no completion marker; select a completed checkpoint.")
        missing = [name for name in CHECKPOINT_FILES if not (checkpoint / name).is_file()]
        if missing:
            raise FileNotFoundError(f"WALL checkpoint {checkpoint} lacks {missing}")

        from safetensors.torch import load_file
        from wall_x.config.loader import load_config
        from wall_x.data.backends.lerobot.build import load_lerobot_normalizers
        from wall_x.data.backends.lerobot.loader import DataCollator, PreprocessedDataset
        from wall_x.data.backends.lerobot.utils import load_norm_stats
        from wall_x.model.qact.qwen2_5.adapter import Qwen2_5Adapter

        # Use the exact YAML given to train_fsdp.py: the checkpoint's config.yml drops data.max_length.
        train = load_config(str(asset(contract, cfg["upstream"]["wall"].get("train_config") or default_recipe(contract))))
        # The checkpoint carries copies of the processor, model config and normalization statistics.
        train.model.processor_path = str(checkpoint)
        train.model.config_path = str(checkpoint / "config.json")
        train.data.norm_stats_path = str(checkpoint / "norm_stats.json")

        # Data: the same objects and call order as wall_x/data/backends/lerobot/loader.py.
        flat, lerobot, dataload = training_data(train)
        norm_stats = load_norm_stats(flat["norm_stats_path"], dataload["key_mappings"],
                                     dof_config=flat["dof_config"], agent_pos_config=flat["agent_pos_config"])
        self.source = Observation(list(dataload["key_mappings"]["camera"]))
        self.dataset = PreprocessedDataset(self.source, flat, norm_stats, dataload, lerobot,
                                           seed=train.hyperparams.seed, test_only=True)
        self.collator = DataCollator(flat, dataload, norm_stats, lerobot)
        self.cameras = cfg["data"]["cameras"]
        self.schema = cfg["data"].get("action_schema", SCHEMA)

        # Model: as FSDPTrainer.load_normalizer, load_processor and load_model, then the checkpoint weights.
        adapter = Qwen2_5Adapter(cfg=train, logger=logging.getLogger(__name__))
        normalizer_action, normalizer_propri, _, self.norm_key = load_lerobot_normalizers(train)
        adapter.normalizer_action, adapter.normalizer_propri = normalizer_action, normalizer_propri
        processor = adapter.load_processor(None)["processor"]
        config = adapter.build_model_config()
        # wall-x's inference attention kernels: the prefix/postfix KV-cache pass needs mask-aware LLM
        # attention (sdpa); the flash kernel used in training applies the same causal mask.
        config._attn_implementation = "sdpa"
        config.vision_config._attn_implementation = "flash_attention_2"
        model = adapter.create_model(processor, None, config)
        state = load_file(str(checkpoint / "model.safetensors"))
        # Resize to the checkpoint's vocabulary (Qwen2.5-VL's plus WALL's added tokens); the strict load
        # below overwrites every row.
        model.resize_token_embeddings(state["model.embed_tokens.weight"].shape[0], mean_resizing=False)
        model.set_normalizer(copy.deepcopy(normalizer_action), copy.deepcopy(normalizer_propri))
        model.load_state_dict(state, strict=True)
        del state
        model.to_bfloat16_for_selected_params()
        self.model = model.eval().to(device)
        self.device = device
        self.horizon = train.task.action_horizon_flow
        self.action_dim = self.model.action_preprocessor.action_dim
        self.action_id = processor.tokenizer.convert_tokens_to_ids("<|action|>")
        self.execution_horizon = cfg["policy"]["execution_horizon"]

    def batch(self, sample):
        """Run one RPS sample through wall-x's PreprocessedDataset.__getitem__ and DataCollator.

        Raises:
            ValueError: If the prompt was truncated before all action tokens.
        """
        import torch
        self.source.set(sample, self.cameras, self.horizon, getattr(self, "schema", SCHEMA))
        batch = self.collator([self.dataset[0]])
        # Training-only fields; generation samples its own action chunk.
        for key in ("action_chunk", "sample_time", "labels", "frame_index"):
            batch.pop(key, None)
        if int((batch["input_ids"] == self.action_id).sum()) != self.horizon:
            raise ValueError("WALL prompt was truncated before the action tokens")
        return {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in batch.items()}

    def predict_sample(self, sample):
        """Return the first `policy.execution_horizon` actions of the predicted chunk, `(T, D)` float32."""
        import torch
        batch = self.batch(sample)
        with torch.no_grad():
            output = self.model.generate_flow_action(action_horizon=self.horizon, action_dim=self.action_dim, **batch)
        action = output["predict_action"]
        if tuple(action.shape) != (1, self.horizon, self.action_dim):
            raise ValueError(f"Unexpected WALL action shape: {tuple(action.shape)}")
        # Drop the virtual action_padding tail; the rest is the unnormalized (relative) chunk.
        schema = getattr(self, "schema", SCHEMA)
        width = sum(layouts(schema)[0].values())
        chunk = action[0, :self.execution_horizon, :width].float().cpu().numpy()
        if schema == SCHEMA:
            return rps_chunk(chunk, sample["state"])
        return space_chunk(chunk, sample["state"], schema)


def load_upstream_runtime(cfg, checkpoint, contract, device):
    """Load a WALL checkpoint for `rps serve`."""
    return Wall(cfg, checkpoint, contract, device)
