"""Serving runtime for LingBot-VLA 2.0 checkpoints (`load_upstream_runtime`, used by `rps serve`).

Checkpoints of LingBot's trainer are served after `methods.lingbot.export` converts them to Hugging Face
safetensors. Written against LingBot at the commit pinned in third_party/sources.json.

Training data come from `data.export.wall_lingbot.convert_vectors(..., "lingbot")`: canonical absolute
20D vectors repacked as 16D [left xyz, left quat xyzw, right xyz, right quat, left grip, right grip].
LingBot's `FeatureTransform` then makes both end-effector poses relative (`quaternion_world`) and
normalizes them. Serving reuses that transform, LingBot's model and the transform's inverse, and maps the
restored absolute action chunk once into the RPS `ee6d20_anchor` schema.

Checkpoints of the joint/end-effector spaces (`data.export.wall_lingbot_spaces`) use the export's robot
config (`lingbot_robot`): joints as 14D vectors, end effectors in the same 16D packing. The restored
chunk (absolute for `*_abs`/`*_rel`, per-frame steps for `*_delta`) is converted back to RPS vectors,
and `*_rel` is re-encoded with `spaces.encode`. Both export layouts resolve serving assets from the run
and its dataset.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from robot_policy_suite.data import spaces
from robot_policy_suite.data.actions import SCHEMA, anchor_relative
from robot_policy_suite.data.export.wall_lingbot import convert_vectors
from robot_policy_suite.methods.lingbot.export import EXPORT_MARKER

# RPS camera -> LingBot training camera; the export keeps the RPS key as the origin key.
CAMERAS = {"ego": "camera_top", "wrist_left": "camera_wrist_left", "wrist_right": "camera_wrist_right"}
# Robot config written by `data.export.wall_lingbot.export(..., "lingbot")`, without its norm_stats path.
ROBOT = dict(
    states=[{"observation.state.end.position": {"origin_keys": [{"observation.state": {"start": 0, "end": 14}}]}},
            {"observation.state.effector.position": {"origin_keys": [{"observation.state": {"start": 14, "end": 16}}]}}],
    actions=[{"action.end.position": {"origin_keys": [{"action": {"start": 0, "end": 14}}],
                                      "subtract_state": True, "relative_type": "quaternion_world"}},
             {"action.effector.position": {"origin_keys": [{"action": {"start": 14, "end": 16}}], "subtract_state": False}}],
    images=[{f"observation.images.{target}": {"origin_keys": f"observation.images.{source}"}}
            for source, target in CAMERAS.items()])
WIDTHS = {"observation.state.end.position": 14, "observation.state.effector.position": 2,
          "action.end.position": 14, "action.effector.position": 2}
# `upstream.lingbot` settings that serving needs (see `assets`).
ASSETS = ("train_config", "robot_config", "norm_stats", "base_model")


def lingbot_vectors(values):
    """Convert canonical absolute `(n, 20)` vectors to LingBot's `(n, 16)`, as the training export does."""
    return convert_vectors(values, "lingbot")


def canonical_vectors(vectors):
    """Convert LingBot absolute `(n, 16)` vectors to canonical absolute `(n, 20)` vectors.

    The quaternion sign does not matter, since both signs give the same rotation matrix.

    Raises:
        ValueError: If `vectors` is not `(n, 16)`.
    """
    vectors = np.asarray(vectors, np.float32)
    if vectors.ndim != 2 or vectors.shape[1] != 16:
        raise ValueError("Expected LingBot vectors with shape [n,16]")
    parts = []
    for side, start in enumerate((0, 7)):  # Per arm: xyz and an xyzw quaternion; both grippers last (14, 15).
        matrix = Rotation.from_quat(vectors[:, start + 3:start + 7]).as_matrix()
        parts.extend((vectors[:, start:start + 3], matrix[:, :, 0], matrix[:, :, 1], vectors[:, 14 + side:15 + side]))
    return np.concatenate(parts, -1).astype(np.float32)


def canonical_action(chunk, state, execution_horizon):
    """Map a restored absolute LingBot action chunk to ee6d20_anchor (xyz relative to the observed state).

    Returns:
        np.ndarray: `(execution_horizon, 20)` float32 actions.

    Raises:
        ValueError: If the chunk is not `(T, 16)` with `T >= execution_horizon`.
    """
    chunk = np.asarray(chunk, np.float32)
    if chunk.ndim != 2 or chunk.shape[1] != 16 or len(chunk) < execution_horizon:
        raise ValueError(f"Unexpected LingBot action shape: {chunk.shape}")
    return anchor_relative(canonical_vectors(chunk[:execution_horizon]), np.asarray(state, np.float32))


def space_action(chunk, state, schema, execution_horizon):
    """Map a restored LingBot action chunk of a joint/end-effector space export to actions in `schema`.

    Returns:
        np.ndarray: `(execution_horizon, D)` float32 actions.

    Raises:
        ValueError: If the chunk has the wrong width or fewer than `execution_horizon` steps.
    """
    kind, mode = spaces.parse(schema)
    chunk = np.asarray(chunk, np.float32)
    width = 14 if kind == "joint" else 16
    if chunk.ndim != 2 or chunk.shape[1] != width or len(chunk) < execution_horizon:
        raise ValueError(f"Unexpected LingBot action shape: {chunk.shape}")
    chunk = chunk[:execution_horizon]
    if kind == "ee":
        chunk = canonical_vectors(chunk)
    if mode == "rel":  # LingBot restored absolute targets around the observed state; re-encode them.
        chunk = spaces.encode(schema, state, chunk)
    return chunk


def observation(sample, cameras, schema=SCHEMA):
    """Convert an RPS sample into LingBot's observation, keyed by the training export's origin keys.

    Raises:
        ValueError: If the state width does not match the schema or a camera frame is not a single
            `(1, H, W, 3)` uint8 image.
    """
    state = np.asarray(sample["state"], np.float32)
    joint = schema != SCHEMA and spaces.parse(schema)[0] == "joint"
    if state.shape != ((14,) if joint else (20,)):
        raise ValueError(f"Expected a {'14' if joint else '20'}D state, got {state.shape}")
    obs = {"observation.state": state if joint else lingbot_vectors(state[None])[0], "task": sample["prompt"]}
    for camera in cameras:
        frames = np.asarray(sample["images"][camera])
        if frames.ndim != 4 or frames.shape[0] != 1 or frames.shape[-1] != 3 or frames.dtype != np.uint8:
            raise ValueError(f"Expected one uint8 HWC frame for {camera}")
        obs[f"observation.images.{camera}"] = frames[0]
    return obs


def model_input(transform, obs, image_size):
    """Reimplement LingBot's `_prepare_model_input` with the numerics used in training.

    Training resizes decoded uint8 CHW frames through LeRobot's `image_transforms=Resize` and keeps them
    uint8 for the Qwen processor, whereas LingBot's deploy code resizes float copies. The state stays
    float32: the model casts it to bfloat16 itself, while the inverse transform restores the absolute
    chunk around the exact anchor (LingBot's deploy code rounds it to bfloat16 first).

    Args:
        transform: LingBot's `FeatureTransform`.
        obs: The observation from `observation`.
        image_size: Side length of the square resized images, in pixels.
    """
    import torch
    from torchvision.transforms.v2 import Resize

    resize = Resize((image_size, image_size))
    item = dict(obs)
    for key in transform.org_features["images"]:
        item[key] = resize(torch.from_numpy(obs[key]).permute(2, 0, 1).contiguous())
    item["observation.state"] = torch.from_numpy(obs["observation.state"])
    return transform.apply(item, policy_eval=True)


def assets(cfg, contract):
    """Resolve the serving assets in `upstream.lingbot`.

    Environment variables are expanded, and relative paths resolve against the experiment directory.
    The robot config and normalization statistics default to the dataset's, and the base model to the
    tokenizer path of the training config.

    Args:
        cfg: The experiment configuration saved with the checkpoint.
        contract: The experiment directory (containing experiment.json).

    Returns:
        dict[str, Path]: One existing path per entry of `ASSETS`.

    Raises:
        ValueError: If an asset is unset, contains an unexpanded variable, or does not exist.
    """
    settings = dict(cfg.get("upstream", {}).get("lingbot", {}))
    settings.setdefault("train_config", "lingbotvla_cli.yaml")
    if settings.get("dataset"):
        settings.setdefault("robot_config", f"{settings['dataset']}/robot_configs/rps.yaml")
        settings.setdefault("norm_stats", f"{settings['dataset']}/normalize.json")
    train_config = settings["train_config"]
    if train_config and not settings.get("base_model"):
        train = Path(contract) / Path(os.path.expandvars(train_config)).expanduser()
        if train.is_file():
            settings["base_model"] = (yaml.safe_load(train.read_text()) or {}).get("model", {}).get("tokenizer_path")
    missing = [key for key in ASSETS if not settings.get(key)]
    if missing:
        raise ValueError(f"upstream.lingbot lacks serving assets: {', '.join(missing)}")
    result = {}
    for key in ASSETS:
        value = os.path.expandvars(str(settings[key]))
        if "$" in value:
            raise ValueError(f"Unexpanded variable in upstream.lingbot.{key}: {value}")
        path = (Path(contract) / Path(value).expanduser()).resolve()
        if not path.exists():
            raise ValueError(f"Missing LingBot asset upstream.lingbot.{key}: {path}")
        result[key] = path
    return result


def _server_class():
    """Define the serving class on LingBot's deploy server, importable only in LingBot's environment."""
    import importlib
    import importlib.util
    import sys
    from types import SimpleNamespace

    if importlib.util.find_spec("lerobot.utils.constants") is None:
        # LeRobot 0.3.3, pinned in LingBot's environment, keeps `constants` at the package root; the
        # training entry point installs the same alias.
        sys.modules["lerobot.utils.constants"] = importlib.import_module("lerobot.constants")
    import torch
    from deploy.lingbot_vla_v2_policy import LingBotVlaV2InferencePolicy, LingbotVLAv2Server
    from lingbotvla.data.vla_data.utils import FeatureTransform
    from lingbotvla.models import build_processor
    from lingbotvla.models.vla.lingbot_vla.configuration_lingbot_vla import LingbotVLAV2Config
    from transformers import AutoConfig

    class Server(LingbotVLAv2Server):
        """LingBot's server in bfloat16, with explicit asset paths instead of directory-layout and
        working-directory conventions."""

        def __init__(self, checkpoint, paths, device):
            device = torch.device(device)
            if device.type != "cuda":
                raise ValueError("LingBot upstream inference runs on CUDA only")
            if device.index is not None:
                torch.cuda.set_device(device)  # LingBot calls .cuda() and samples on "cuda".
            self.paths = paths
            super().__init__(str(checkpoint), robot_norm_path=str(paths["norm_stats"]),
                             use_length=-1, chunk_ret=True, use_bf16=True, use_compile=False)
            # Replaces LingBot's reset(), which reads configs/robot_configs/<name>.yaml from the working
            # directory.
            transform = FeatureTransform(str(paths["robot_config"]), self.data_config, self.config, self.processor,
                                         chunk_size=self.config.chunk_size, norm_stats_path=self.robot_norm_path)
            self.vla.feature_transform = transform
            self.action_key = transform.org_features["actions"]

        def load_vla(self, path):
            # LingBot's deploy/lingbot_vla_v2_policy.py load_vla, but with explicit paths in place of
            # <ckpt>/../../../lingbotvla_cli.yaml and the QWEN3VL_PATH environment variable.
            train = yaml.safe_load(self.paths["train_config"].read_text())
            options = {**train["model"], **train["train"]}
            config = LingbotVLAV2Config(**options)
            for key, value in options.items():
                if not hasattr(config, key):
                    setattr(config, key, value)
            config.attention_implementation = "eager"
            base = str(self.paths["base_model"])
            qwen = AutoConfig.from_pretrained(base)
            if qwen.model_type != "qwen3_vl":
                raise ValueError(f"LingBot base model must be Qwen3-VL, got {qwen.model_type}")
            config.tokenizer_path = base
            self.model_name, self.config = "qwen3vl", config
            self.merge_qwen_config(qwen)
            if train["model"].get("vocab_size"):
                config.vocab_size = train["model"]["vocab_size"]
            config.use_cache = True
            self.processor = build_processor(base)
            self.language_tokenizer = self.processor.tokenizer
            self.data_config = SimpleNamespace(**train["data"])
            self.vla = LingBotVlaV2InferencePolicy(config, eval=True)
            self.load_model_weights(path, strict=True)
            # __init__ installs the feature transform; serving runs the velocity predictor eagerly.
            self.vla.feature_transform = None
            self.vla.model._use_compile_predict_velocity = False
            self.vla.model._compiled_predict_velocity = None
            self.sample_actions_fn = self.vla.model.sample_actions
            return self.vla

        def _prepare_model_input(self, obs):
            return model_input(self.vla.feature_transform, obs, getattr(self.data_config, "img_size", 256))

    return Server


class Lingbot:
    """Runtime for an exported LingBot checkpoint: predicts one action chunk per RPS sample.

    Args:
        cfg: The experiment configuration saved with the checkpoint.
        checkpoint: A completed Hugging Face export (`hf_ckpt`) from `methods.lingbot.export`.
        contract: The experiment directory, against which relative asset paths resolve.
        device: A CUDA device string.

    Raises:
        ValueError: If the export is incomplete or a serving asset is missing.
    """

    def __init__(self, cfg, checkpoint, contract, device):
        paths = assets(cfg, contract)
        if not (Path(checkpoint) / EXPORT_MARKER).is_file():
            raise ValueError(f"Select a completed LingBot HF export (hf_ckpt), not {checkpoint}")
        self.cfg = cfg
        self.server = _server_class()(Path(checkpoint), paths, device)

    def predict_sample(self, sample):
        """Return the first `policy.execution_horizon` actions of the predicted chunk, `(T, D)` float32."""
        schema = self.cfg["data"].get("action_schema", SCHEMA)
        output = self.server.infer(observation(sample, self.cfg["data"]["cameras"], schema))
        chunk = output["action"]
        horizon = self.cfg["policy"]["execution_horizon"]
        if schema != SCHEMA:
            return space_action(chunk, sample["state"], schema, horizon)
        return canonical_action(chunk, sample["state"], horizon)


def load_upstream_runtime(cfg, checkpoint, contract, device):
    """Load an exported LingBot checkpoint for `rps serve`."""
    return Lingbot(cfg, Path(checkpoint), Path(contract), device)
