"""Serving runtime for checkpoints of GR00T's own trainer (`load_upstream_runtime`, used by `rps serve`).

GR00T's saved processor owns normalization and the relative-action transform; this module maps an RPS
sample into GR00T's modalities and GR00T's output back into the action space. Written against GR00T
at the commit pinned in third_party/sources.json.
"""
from __future__ import annotations

import numpy as np

from robot_policy_suite.data import spaces
from robot_policy_suite.data.actions import SCHEMA, anchor_relative
from robot_policy_suite.data.export.groot import (
    GROUPS,
    LANGUAGE_KEY,
    from_groot,
    space_groups,
    to_groot,
)
from robot_policy_suite.serve.acceleration import compile_method, compile_mode


def groups_for(schema):
    """Return GR00T's modality groups, `{key: (start, end)}` column ranges, for an action schema."""
    return GROUPS if schema == SCHEMA else space_groups(schema)


def observation(sample, schema=SCHEMA):
    """Convert an RPS sample into GR00T's observation dict, with batch size 1.

    Args:
        sample: An RPS sample with `state`, `images` (per camera, `(1, H, W, 3)` frames) and `prompt`.
        schema: The action schema; joint/end-effector spaces convert the state with `to_groot`.

    Returns:
        dict: `video` (per camera `(1, 1, H, W, 3)`), `state` (per group `(1, 1, width)` float32) and
        `language` entries.
    """
    state = np.asarray(sample["state"], np.float32)
    if schema != SCHEMA:
        state = to_groot(schema, state)
    return dict(video={c: np.asarray(frames)[None] for c, frames in sample["images"].items()},
                state={k: state[None, None, lo:hi] for k, (lo, hi) in groups_for(schema).items()},
                language={LANGUAGE_KEY: [[sample["prompt"]]]})


def _concatenate(output, groups, execution_horizon):
    """Join GR00T's per-group `(1, T, width)` actions into one `(execution_horizon, D)` float32 array."""
    arrays = []
    for key, (lo, hi) in groups.items():
        array = np.asarray(output[key], np.float32)
        if array.ndim != 3 or array.shape[0] != 1 or array.shape[2] != hi - lo or array.shape[1] < execution_horizon:
            raise ValueError(f"Unexpected GR00T action shape: {key}: {array.shape}")
        arrays.append(array[0, :execution_horizon])
    return np.concatenate(arrays, -1)


def canonical_action(output, state, execution_horizon):
    """Map GR00T's absolute targets into an ee6d20_anchor action chunk relative to `state`.

    Returns:
        np.ndarray: `(execution_horizon, 20)` actions.
    """
    return anchor_relative(_concatenate(output, GROUPS, execution_horizon), np.asarray(state))


def space_action(output, state, execution_horizon, schema):
    """Map GR00T's processor output to an action chunk in an RPS joint/end-effector space.

    Absolute and relative spaces come back as absolute targets and are encoded against the measured
    state. Delta spaces are exported to GR00T as per-step deltas with the ABSOLUTE representation, so
    their output already is the space's action.

    Returns:
        np.ndarray: `(execution_horizon, D)` actions of `schema`.
    """
    targets = _concatenate(output, space_groups(schema), execution_horizon)
    if spaces.parse(schema)[1] == "delta":
        return targets
    return spaces.encode(schema, state, from_groot(schema, targets))



def keep_float32_actions(action_head):
    """Integrate GR00T's flow-matching actions in float32 while its networks stay in bfloat16.

    Upstream starts the noisy action chunk in the backbone's dtype and adds `dt * velocity` to it every
    denoising step, so under bfloat16 the final normalized actions keep 8 mantissa bits: absolute
    targets near |1| move in 2^-8 steps (about 3 mrad on a joint), which the robot plays as a tremor.
    With these hooks the decoder returns float32 velocities, which promotes the chunk to float32 from
    the first step, and the encoder casts the chunk back to its own dtype on the way in.

    Args:
        action_head: GR00T's action head (with `action_encoder` and `action_decoder`), modified in place.

    Returns:
        tuple: The two hook handles (encoder pre-hook, decoder hook).
    """
    dtype = next(action_head.action_encoder.parameters()).dtype

    def encoder_input(module, args):
        return (args[0].to(dtype), *args[1:])

    def decoder_output(module, args, output):
        return output.float()

    return (action_head.action_encoder.register_forward_pre_hook(encoder_input),
            action_head.action_decoder.register_forward_hook(decoder_output))


class Groot:
    """Runtime for a GR00T checkpoint: predicts one action chunk per RPS sample.

    Args:
        cfg: The experiment configuration saved with the checkpoint.
        checkpoint: A `checkpoint-<step>` directory written by GR00T's trainer.
        device: Torch device string for inference.
    """

    def __init__(self, cfg, checkpoint, device):
        from gr00t.policy.gr00t_policy import Gr00tPolicy
        self.cfg = cfg
        self.schema = cfg["data"].get("action_schema", SCHEMA)
        self.policy = Gr00tPolicy(embodiment_tag="NEW_EMBODIMENT", model_path=str(checkpoint), device=device, strict=True)
        keep_float32_actions(self.policy.model.action_head)
        mode = compile_mode(device)
        if mode:
            # The action head's DiT runs once per flow-matching step, so it is the part worth compiling.
            # Its vision-language token count follows the prompt length, hence the dynamic dimensions.
            compile_method(self.policy.model.action_head.model, "forward", mode,
                           dynamic={"encoder_hidden_states": 1, "image_mask": 1, "backbone_attention_mask": 1})

    def predict_sample(self, sample):
        """Return the first `policy.execution_horizon` actions of the predicted chunk, `(T, D)` float32."""
        output, _ = self.policy.get_action(observation(sample, self.schema))
        horizon = self.cfg["policy"]["execution_horizon"]
        if self.schema == SCHEMA:
            return canonical_action(output, sample["state"], horizon)
        return space_action(output, np.asarray(sample["state"], np.float32), horizon, self.schema)


def load_upstream_runtime(cfg, checkpoint, contract, device):
    """Load a GR00T checkpoint for `rps serve`; `contract` is unused.

    Raises:
        ValueError: If `checkpoint` has no config.json.
    """
    if not (checkpoint / "config.json").is_file():
        raise ValueError("Select a checkpoint-<step> directory written by GR00T's trainer")
    return Groot(cfg, checkpoint, device)
