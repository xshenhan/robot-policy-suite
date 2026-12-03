"""Serving runtime for checkpoints of XR1's own trainer (`load_upstream_runtime`, used by `rps serve`).

Serves checkpoints trained in `xr1_arms_delta14` or an RPS action space; open-loop evaluation loads them
the same way. Runs inside XR1's environment (`envs/setup.sh xr1`, with `HF_HOME` holding
Qwen/Qwen3-VL-4B-Instruct) and replays XR1's own preprocessing:

- images: the recorded RGB frame, resized to XR1's `resize_image` size (960x720 -> 448x320) without
  the training colour augmentation, then the Qwen processor with `do_resize=False`
  (`JsonDataset._augment` / `CustomCollate`). Both run on the model's device: the resize is PIL's
  antialiased bicubic resampling reproduced in torch (`resize_like_pil`), and the prompt's token ids
  are computed once per prompt;
- prompt: the dataset's three-view conversation (`xr1_native.PROMPT_HEADER`) with `/no_cot` and the
  `<cot></cot>` reply; in training, the DiT conditions on exactly this prefix
  (`action_vlm_condition_segments`);
- state: the 60D state normalized with the checkpoint's q01/q99 (`normalize_quantile`);
- actions: denormalized with the per-horizon mean/std and the training action mask.

Normalization statistics and the mask come from the checkpoint's data config, read as the training data
module reads them (`methods.xr1.datamodule`): `normalize_path` (or inline values) and
`action_excluded_dims`. `xr1_arms_delta14` masks XR1's action slots except the excluded ones (16-19 from
`rps prepare`) and returns slots [0:7, 8:15]. The six RPS spaces place state and actions in
`xr1_native.SLOTS`; their mask covers their action slots, as in `xr1_native.space_sample`.

A checkpoint is a DeepSpeed directory `<run outputs>/project_rps/<name>/<tag>.ckpt` (`last.ckpt` or
`epoch=0-step=N.ckpt`); its parent holds XR1's resolved `config.py`, and the run directory above holds
the RPS `experiment.json`.

On CUDA the DiT, which runs once per flow-matching step, is compiled with torch.compile in the mode that
`RPS_COMPILE` selects (`robot_policy_suite.serve.acceleration`), and the VLM prefill is replayed as one
CUDA graph per prompt (`robot_policy_suite.methods.xr1.prefill`). `RPS_COMPILE=off` runs XR1's own
forward eagerly. `XR1.warm_up` compiles and captures before the server accepts requests.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from robot_policy_suite.data import spaces, xr1, xr1_native
from robot_policy_suite.data.xr1_native import CAMERAS, HORIZON, PROMPT_HEADER, slots
from robot_policy_suite.serve.acceleration import compile_mode
from robot_policy_suite.training.checkpoints import COMPLETED

HF_MODEL = "Qwen/Qwen3-VL-4B-Instruct"  # The processor of XR1's CustomCollate.


def layout(schema):
    """Return `(action slots, state slots)` in XR1's 60D vectors; state slots are None for
    xr1_arms_delta14, whose state is already 60D."""
    if schema == xr1.SCHEMA:
        return list(xr1.XR1_ACTION_INDICES), None
    spaces.parse(schema)
    return slots(schema)


def state60(schema, state):
    """Place an RPS state in XR1's 60D state vector (zeros elsewhere).

    Raises:
        ValueError: If the state width does not match the schema.
    """
    state = np.asarray(state, np.float32)
    _, state_slots = layout(schema)
    if state_slots is None:
        if state.shape != (xr1.STATE_DIM,):
            raise ValueError(f"Expected a 60D XR1 state, got {state.shape}")
        return state
    if state.shape != (len(state_slots),):
        raise ValueError(f"Expected a {len(state_slots)}D {schema} state, got {state.shape}")
    result = np.zeros(xr1.STATE_DIM, np.float32)
    result[state_slots] = state
    return result


def action_mask(schema, horizon, excluded_dims=()):
    """Return the training action mask `(horizon, 60)`: XR1's action slots except `excluded_dims`, or the
    space's action slots."""
    if schema == xr1.SCHEMA:
        return xr1_native.action_mask(horizon, excluded_dims)
    mask = np.zeros((horizon, xr1.STATE_DIM), np.int32)
    mask[:, layout(schema)[0]] = 1
    return mask


def conversation(prompt):
    """Build JsonDataset's conversation for one instruction; like `_prompt`, it appends /no_cot and fixes
    the reply to <cot></cot>."""
    return [{"from": "human", "value": PROMPT_HEADER + prompt.strip() + " /no_cot"},
            {"from": "gpt", "value": "<cot></cot>"}]


def check_checkpoint_completion(checkpoint, experiment_dir=None):
    """Require a completion marker on DeepSpeed checkpoints of RPS runs (those with an experiment.json).

    Raises:
        ValueError: If the checkpoint belongs to an RPS run but has no completion marker.
    """
    directories = (checkpoint, *checkpoint.parents)
    if experiment_dir is not None:
        directories = (Path(experiment_dir), *directories)
    if any((directory / "experiment.json").is_file() for directory in directories):
        marker = checkpoint / COMPLETED
        if not marker.is_file():
            raise ValueError(f"XR1 checkpoint {checkpoint} needs {COMPLETED}")


def checkpoint_weights(checkpoint, experiment_dir=None):
    """Locate the files of a DeepSpeed `<tag>.ckpt` checkpoint directory.

    Returns:
        tuple[Path, Path]: The run directory holding config.py, and the model states file.

    Raises:
        ValueError: If an RPS checkpoint has no completion marker.
        FileNotFoundError: If the model states or config.py are missing.
    """
    checkpoint = Path(checkpoint).resolve()
    check_checkpoint_completion(checkpoint, experiment_dir)
    tag = (checkpoint / "latest").read_text().strip() if (checkpoint / "latest").is_file() else "checkpoint"
    weights = checkpoint / tag / "mp_rank_00_model_states.pt"
    if not weights.is_file() or not (checkpoint.parent / "config.py").is_file():
        raise FileNotFoundError(f"Expected an XR1 DeepSpeed checkpoint with ../config.py: {checkpoint}")
    return checkpoint.parent, weights


def defaults(cfg):
    """Fill in the horizon fields that XR1 experiments omit: XR1 fixes a 30-step horizon and one
    observation frame. Modifies and returns `cfg`."""
    for key, value in (("horizon", HORIZON), ("execution_horizon", HORIZON), ("n_obs_steps", 1)):
        cfg["policy"].setdefault(key, value)
    return cfg


def resize_like_pil(frames, size):
    """Resize uint8 `(N, 3, H, W)` frames to `(N, 3, h, w)` as PIL's bicubic `Image.resize` does.

    PIL filters rows, rounds to 8 bits, then filters columns; torch's antialiased bicubic uses PIL's
    kernel, so two one-axis passes with rounding between them reproduce PIL to within one intensity
    level.

    Args:
        frames: uint8 tensor `(N, 3, H, W)`, on any device.
        size: Target `(height, width)` in pixels.
    """
    import torch
    import torch.nn.functional as F
    height, width = size
    x = frames.float()
    for target in ((x.shape[-2], width), (height, width)):
        if tuple(x.shape[-2:]) != target:
            x = F.interpolate(x, size=target, mode="bicubic", antialias=True, align_corners=False)
            x = x.round_().clamp_(0, 255)
    return x.to(torch.uint8)


def load_upstream_runtime(cfg, checkpoint, experiment_dir, device):
    """Load an XR1 checkpoint for `rps serve`."""
    return XR1(defaults(cfg), checkpoint, device, experiment_dir=experiment_dir)


def compile_dit(dit, mode):
    """Compile `DiT.forward` in place; it runs five times per request with the same query shape.

    Only the VLM cache length follows the prompt's token count, so it is marked dynamic and a different
    prompt does not trigger recompilation. When `mode` uses CUDA graphs, every call must come from one
    thread; the serving `Runtime` runs predictions on its model thread.
    """
    import torch
    compiled = torch.compile(dit.forward, mode=mode, fullgraph=True)

    def forward(hidden_states, past_key_values, attn_mask, *args):
        torch._dynamo.mark_dynamic(attn_mask, 3)
        for keys, values in past_key_values:
            torch._dynamo.mark_dynamic(keys, 2)
            torch._dynamo.mark_dynamic(values, 2)
        return compiled(hidden_states, past_key_values, attn_mask, *args)
    dit.forward = forward


def checkpoint_statistics(run, data, params):
    """Load the training normalization statistics `(mean, std, q01, q99)` of a checkpoint.

    A statistics file that is relative or no longer at its training path is looked up in the run
    directory.

    Raises:
        FileNotFoundError: If the statistics file is found in neither place.
    """
    path = data.get("normalize_path", params.get("normalize_path"))
    if path:
        original = Path(path)
        if not original.is_absolute() or not original.is_file():
            local = run / (original.name if original.is_absolute() else original)
            if not local.is_file():
                tried = f"{original} and {local}" if original.is_absolute() else str(local)
                raise FileNotFoundError(f"XR1 normalization statistics are missing at {tried}. "
                                        f"Copy the training statistics to {local}.")
            data = dict(data, normalize_path=str(local))
    return xr1_native.load_statistics(data, params)


class XR1:
    """Runtime for an XR1 checkpoint: predicts one action chunk per RPS sample, optionally continuing a
    committed prefix.

    Args:
        cfg: The experiment configuration saved with the checkpoint (with `defaults` applied).
        checkpoint: A DeepSpeed `<tag>.ckpt` directory.
        device: Torch device for inference.
        experiment_dir: The run directory holding experiment.json, if known.

    Raises:
        ValueError: For other cameras than XR1's, or unexpected action token ids.
    """

    # XR1 trains with a committed prefix of 1-6 actions in half of its samples (`async_train` in
    # `mibot/models/VLA/XR1.py`) and generates the rest of the action chunk around it.
    prefix_limit = 6

    def __init__(self, cfg, checkpoint, device, experiment_dir=None):
        run, weights = checkpoint_weights(checkpoint, experiment_dir)
        import torch
        from mibot.models import MIMODEL
        from mibot.models.VLM import qwen3vl
        from mibot.utils.io import validate_quantiles, validate_stats
        from mmengine import Config
        from transformers import AutoProcessor

        self.schema = cfg["data"]["action_schema"]
        trained_cfg = Config.fromfile(str(run / "config.py"))
        params = trained_cfg.data.params
        data = params.train_datasets
        if list(cfg["data"]["cameras"]) != list(CAMERAS):
            raise ValueError(f"XR1 prompts use cameras {list(CAMERAS)}")
        self.horizon = int(data.get("action_length", params.get("action_length", HORIZON)))
        # Use the training normalization statistics and action mask.
        mean, std, q01, q99 = checkpoint_statistics(run, data, params)
        self.mean, self.std = validate_stats(mean, std, self.horizon)
        self.q01, self.q99 = validate_quantiles(q01, q99)
        excluded = data.get("action_excluded_dims", params.get("action_excluded_dims"))
        self.mask = action_mask(self.schema, self.horizon, excluded)
        self.slots = layout(self.schema)[0]

        self.device = torch.device(device)
        model = MIMODEL.build(trained_cfg.model.params.model).to(torch.bfloat16)  # mibot.server.deploy.load_model
        state = torch.load(weights, map_location="cpu", mmap=True, weights_only=False)["module"]
        model.load_state_dict({k[len("model."):]: v for k, v in state.items() if k.startswith("model.")}, strict=True)
        del state
        self.model = model.eval().to(self.device)
        # XR1's tokens after Qwen3-VL's vocabulary, registered and checked as CustomCollate does.
        actions = qwen3vl.ACTION_END_ID - qwen3vl.ACTION_START_ID
        special = {"score": "<score>", "state": "<state>", **{f"a_{i}": f"<a_{i}>" for i in range(actions)}}
        self.processor = AutoProcessor.from_pretrained(HF_MODEL, use_fast=True, extra_special_tokens=special)
        ids = self.processor.tokenizer.convert_tokens_to_ids(["<score>", "<state>", "<a_0>", f"<a_{actions - 1}>"])
        if ids != [qwen3vl.SCORE_ID, qwen3vl.STATE_ID, qwen3vl.ACTION_START_ID, qwen3vl.ACTION_END_ID - 1]:
            raise ValueError(f"Unexpected XR1 action token ids: {ids}")
        self.execution_horizon = cfg["policy"]["execution_horizon"]
        # XR1 resizes recorded-size frames itself (960x720 -> 448x320), so it takes them unresized.
        self.input_image_size = tuple(cfg["data"]["native_image_size"])
        self.prompt_tokens = {}  # (prompt, image size) -> token ids, attention mask and image grid
        self.compile_mode = compile_mode(device)
        if self.compile_mode:
            from robot_policy_suite.methods.xr1 import prefill as xr1_prefill
            compile_dit(self.model.dit, self.compile_mode)
            xr1_prefill.install(self.model.vlm)

    def warm_up(self, prompt):
        """Run the first, slow requests on synthetic frames before serving: CUDA initialization and,
        when compiled, compilation and CUDA-graph capture, with and without a committed prefix.

        Returns:
            float: Seconds taken.
        """
        state_slots = layout(self.schema)[1]
        height, width = self.input_image_size
        sample = dict(state=np.zeros(xr1.STATE_DIM if state_slots is None else len(state_slots), np.float32),
                      images={camera: np.full((1, height, width, 3), 128, np.uint8) for camera in CAMERAS},
                      prompt=prompt)
        started = time.monotonic()
        self.predict_sample(sample)  # Five DiT steps: compile, record and replay.
        self.predict_sample(sample, np.zeros((self.prefix_limit, len(self.slots)), np.float32))
        return time.monotonic() - started

    def model_image_size(self, height, width):
        """Return the `(height, width)` that XR1's `resize_image` gives a recorded frame of this size."""
        from mibot.utils.io import resize_image
        from PIL import Image
        resized = resize_image(Image.new("RGB", (width, height)), factor=32, max_pixels=160000)
        return resized.height, resized.width

    def tokens(self, prompt, size):
        """Return `(image grid on the CPU, model inputs)` for the three-view prompt, cached.

        Token ids, attention mask and image grid depend only on the prompt and the image size, so the
        chat template runs once per pair (and, when compiled, the prefill plan is captured once).
        """
        from mibot.data.datasets.json_dataset import JsonDataset
        from PIL import Image
        key = prompt, size
        if key not in self.prompt_tokens:
            images = [Image.new("RGB", size[::-1])] * len(CAMERAS)
            messages = JsonDataset._messages(conversation(prompt), images)
            encoded = self.processor.apply_chat_template(messages, tokenize=True, return_dict=True,
                                                         return_tensors="pt", do_resize=False)
            # A prompt's prefill graph holds a few hundred MB of GPU memory, so the cache stays small.
            if len(self.prompt_tokens) >= (8 if self.compile_mode else 64):
                self.prompt_tokens.clear()
            inputs = {k: encoded[k].to(self.device) for k in ("input_ids", "attention_mask", "image_grid_thw")}
            if self.compile_mode:
                from robot_policy_suite.methods.xr1.prefill import PrefillPlan
                inputs["prefill"] = PrefillPlan(self.model.vlm, inputs["input_ids"], inputs["attention_mask"],
                                                inputs["image_grid_thw"])
            self.prompt_tokens[key] = encoded["image_grid_thw"], inputs
        grid, inputs = self.prompt_tokens[key]
        return grid, dict(inputs)

    def batch(self, sample, prefix=None):
        """Build XR1's inference batch for one RPS sample and an optional committed prefix.

        Raises:
            ValueError: For malformed camera frames, cameras of different sizes, a mismatched image
                grid, or an invalid prefix.
        """
        import torch
        from mibot.utils.io import ACTION_EPS, normalize_quantile

        frames = []
        for camera in CAMERAS:
            camera_frames = np.asarray(sample["images"][camera])
            if camera_frames.ndim != 4 or camera_frames.shape[-1] != 3 or camera_frames.dtype != np.uint8:
                raise ValueError(f"Expected uint8 RGB frames for {camera}, got {camera_frames.shape} {camera_frames.dtype}")
            frames.append(camera_frames[-1])
        if len({frame.shape for frame in frames}) != 1:
            raise ValueError(f"XR1 cameras must share one frame size, got {[frame.shape for frame in frames]}")
        size = self.model_image_size(*frames[0].shape[:2])
        # JsonDataset._augment without the random colour jitter, then CustomCollate's processor.
        pixels = torch.from_numpy(np.stack(frames)).to(self.device).permute(0, 3, 1, 2)
        images = self.processor.image_processor(images=list(resize_like_pil(pixels, size)), do_resize=False,
                                                return_tensors="pt", device=self.device)
        grid, batch = self.tokens(sample["prompt"], size)
        if not torch.equal(images["image_grid_thw"], grid):  # Both on the CPU: no device sync.
            raise ValueError("XR1 image grid differs from the prompt's image tokens")
        batch["pixel_values"] = images["pixel_values"]
        state = normalize_quantile(state60(self.schema, sample["state"])[None], self.q01, self.q99)
        batch["state"] = torch.from_numpy(np.asarray(state, np.float32))[None].to(self.device)  # [1, 1, 60]
        batch["action_mask"] = torch.from_numpy(self.mask)[None].to(self.device)
        # Normalized like the training targets: action slots by mean/std, every other dimension 0.
        action = np.zeros((self.horizon, xr1.STATE_DIM), np.float32)
        if prefix is not None:
            prefix = np.asarray(prefix, np.float32)
            n = len(prefix)
            if (not 0 < n <= self.prefix_limit or prefix.shape != (n, len(self.slots))
                    or not np.isfinite(prefix).all()):
                raise ValueError(f"Expected 1-{self.prefix_limit} finite committed actions of width "
                                 f"{len(self.slots)}, got {prefix.shape}")
            rows = np.arange(n)[:, None]
            mean, std = self.mean[rows, self.slots], self.std[rows, self.slots]
            action[rows, self.slots] = (prefix - mean) / (std + ACTION_EPS)
            batch["prefix_length"] = n  # XR1's DiT keeps these rows fixed and denoises the rest.
        batch["action"] = torch.from_numpy(action)[None].to(self.device, torch.bfloat16)
        return batch

    def predict_sample(self, sample, prefix=None):
        """Predict actions for a raw RPS sample with XR1's `generate`.

        Args:
            sample: A raw RPS sample (state, per-camera frames, prompt).
            prefix: Optional `(L, D)` committed actions (1 <= L <= `prefix_limit`) in the checkpoint's
                space, relative to this sample's state; the returned plan starts with them.

        Returns:
            np.ndarray: `(execution_horizon, D)` float32 actions in the checkpoint's space.
        """
        import torch
        from mibot.utils.io import denormalize_action
        batch = self.batch(sample, prefix)
        mask = batch["action_mask"]
        with torch.inference_mode():
            action = self.model.generate(batch)
        action = action.float() * mask
        mean = torch.as_tensor(self.mean, device=action.device, dtype=torch.float32)
        std = torch.as_tensor(self.std, device=action.device, dtype=torch.float32)
        action = (denormalize_action(action, mean, std) * mask)[0].cpu().numpy()
        return action[:self.execution_horizon, self.slots].astype(np.float32)
