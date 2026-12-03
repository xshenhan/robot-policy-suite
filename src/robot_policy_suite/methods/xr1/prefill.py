"""CUDA-graph VLM prefill for serving XR1 checkpoints: XR1's prefill without host synchronization,
replayed as one CUDA graph per prompt.

XR1 conditions its DiT on the Qwen3-VL key/value cache of a prompt with three camera images.
`vlm.forward` recomputes the vision position tables, the mRoPE positions and flash attention's sequence
lengths from GPU tensors on every request, and each read waits for the GPU (about 150 times per
request), so the GPU idles while Python launches the next kernels. For one prompt and image size these
values are constants. `PrefillPlan` computes them once with XR1's own functions; the prefill then runs
XR1's modules and the same flash-attention calls without synchronization, which lets the whole prefill
be captured as a CUDA graph. Its keys and values are bitwise identical to those of `vlm.forward`.

`install(vlm)` routes `vlm(..., prefill=plan)` to the plan; any other call runs `vlm.forward`.
"""
from __future__ import annotations

from types import SimpleNamespace


class PrefillPlan:
    """Prompt-dependent constants and the captured CUDA graph for one prompt and image grid.

    Only XR1's inference call is supported: one sequence without padding, images but no state, action
    or score tokens, and keys and values as the only output used (`skip_logits=True`).

    Args:
        vlm: XR1's Qwen3-VL (`xr1.vlm`).
        input_ids: `(1, L)` token ids of the prompt, on the VLM's device.
        attention_mask: `(1, L)` mask; must be all ones.
        image_grid_thw: `(num_images, 3)` temporal, height and width patch counts per image.
        graph: Capture a CUDA graph; without one, every call runs the synchronization-free prefill
            eagerly.

    Raises:
        ValueError: For a batched or padded prompt, state/action/score tokens, or image tokens that do
            not match the image grid.
    """

    def __init__(self, vlm, input_ids, attention_mask, image_grid_thw, graph=True):
        import torch
        import torch.nn.functional as F
        from mibot.models.VLM import qwen3vl
        from transformers.modeling_flash_attention_utils import prepare_fa_kwargs_from_position_ids

        core = vlm.model
        visual, text = core.visual, core.language_model
        self.vlm, self.input_ids, self.attention_mask = vlm, input_ids, attention_mask
        if input_ids.shape[0] != 1 or not bool(attention_mask.all()):
            raise ValueError("The XR1 prefill plan takes one unpadded sequence")
        if bool(((input_ids == qwen3vl.STATE_ID) | (input_ids == qwen3vl.SCORE_ID)
                 | ((input_ids >= qwen3vl.ACTION_START_ID) & (input_ids < qwen3vl.ACTION_END_ID))).any()):
            raise ValueError("The XR1 prefill plan takes no state, action or score tokens")
        with torch.inference_mode():
            # Qwen3VLModel.forward: mRoPE positions from the token layout and image grid.
            self.position_ids, _ = core.get_rope_index(input_ids, image_grid_thw, None, attention_mask=attention_mask)
            self.image_positions = (input_ids[0] == core.config.image_token_id).nonzero().view(-1)
            # Qwen3VLVisionModel.forward: position embeddings, rotary tables and image boundaries.
            self.vision_pos = visual.fast_pos_embed_interpolate(image_grid_thw)
            rotary = visual.rot_pos_emb(image_grid_thw).reshape(self.vision_pos.shape[0], -1)
            rotary = torch.cat((rotary, rotary), dim=-1)
            self.vision_rotary = rotary.cos(), rotary.sin()
            lengths = torch.repeat_interleave(image_grid_thw[:, 1] * image_grid_thw[:, 2], image_grid_thw[:, 0])
            self.vision_cu = F.pad(lengths.cumsum(dim=0, dtype=torch.int32), (1, 0), value=0)
            self.vision_max = int(lengths.max())
            if self.image_positions.numel() * visual.spatial_merge_unit != self.vision_pos.shape[0]:
                raise ValueError("XR1 image tokens differ from the image grid")
            # Qwen3VLTextModel: flash attention treats the text positions as one packed sequence.
            (cu_q, cu_k), (max_q, max_k) = prepare_fa_kwargs_from_position_ids(self.position_ids[0])
            self.text_attention = dict(cu_seq_lens_q=cu_q, cu_seq_lens_k=cu_k, max_length_q=int(max_q),
                                       max_length_k=int(max_k))
            self.cache_position = torch.arange(input_ids.shape[1], device=input_ids.device)
            self.text_rotary = text.rotary_emb(torch.zeros(1, device=input_ids.device, dtype=text.dtype),
                                               self.position_ids)
        self.graph = None
        if graph:
            # Static input buffer: one row of flattened pixels per vision patch.
            embed = visual.patch_embed
            width = embed.in_channels * embed.temporal_patch_size * embed.patch_size ** 2
            self.pixels = torch.zeros(self.vision_pos.shape[0], width, device=input_ids.device, dtype=visual.dtype)
            self.capture()

    def capture(self):
        """Warm up on a side stream, then capture the prefill of `self.pixels` as a CUDA graph."""
        import torch
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.inference_mode():
            for _ in range(2):  # Warm-up runs create library handles and workspaces outside the capture.
                prefill(self, self.pixels)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(self.graph):
            self.outputs = prefill(self, self.pixels)

    def __call__(self, pixel_values):
        """Return the keys and values of every text layer for these image patches.

        With a graph, the returned tensors are the graph's output buffers and are overwritten by the
        next call.
        """
        if self.graph is None:
            return prefill(self, pixel_values)
        self.pixels.copy_(pixel_values)
        self.graph.replay()
        return self.outputs


def prefill(plan, pixel_values):
    """Run `vlm.forward(input_ids, attention_mask, pixel_values, image_grid_thw, use_cache=True)` for the
    plan's prompt without host synchronization.

    Each step mirrors the named transformers Qwen3-VL method, with the plan's precomputed constants in
    place of the values those methods derive from GPU tensors.

    Returns:
        list: `(keys, values)` per text layer.
    """
    from flash_attn import flash_attn_varlen_func
    from mibot.models.VLM.qwen3vl import apply_rotary_pos_emb_vision
    from transformers.cache_utils import DynamicCache

    core = plan.vlm.model
    visual, text = core.visual, core.language_model
    # Qwen3VLVisionModel.forward with Qwen3VLVisionBlock / Qwen3VLVisionAttention (flash attention 2).
    hidden = visual.patch_embed(pixel_values.to(visual.dtype)) + plan.vision_pos
    cos, sin = plan.vision_rotary
    deepstack = []
    for index, block in enumerate(visual.blocks):
        attention, states = block.attn, block.norm1(hidden)
        length = states.shape[0]
        query, key, value = attention.qkv(states).reshape(length, 3, attention.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        query, key = apply_rotary_pos_emb_vision(query, key, cos, sin)
        output = flash_attn_varlen_func(query, key, value, plan.vision_cu, plan.vision_cu, plan.vision_max,
                                        plan.vision_max, dropout_p=0.0, softmax_scale=attention.scaling, causal=False)
        hidden = hidden + attention.proj(output.reshape(length, -1))
        hidden = hidden + block.mlp(block.norm2(hidden))
        if index in visual.deepstack_visual_indexes:
            merger = visual.deepstack_merger_list[visual.deepstack_visual_indexes.index(index)]
            deepstack.append(merger(hidden))
    images = visual.merger(hidden)
    # Qwen3VLModel.forward: image features replace the image tokens' embeddings.
    hidden = text.embed_tokens(plan.input_ids)
    hidden[0, plan.image_positions] = images.to(hidden.dtype)
    # Qwen3VLTextModel.forward. The DiT reads only the keys and values, so the last layer stops after
    # its attention has filled the cache.
    cache = DynamicCache(config=text.config)
    last = len(text.layers) - 1
    for index, layer in enumerate(text.layers):
        arguments = dict(position_embeddings=plan.text_rotary, attention_mask=None, position_ids=None,
                         past_key_values=cache, cache_position=plan.cache_position, **plan.text_attention)
        if index == last:
            layer.self_attn(hidden_states=layer.input_layernorm(hidden), **arguments)
            break
        hidden = layer(hidden, **arguments)
        if index < len(deepstack):  # Qwen3VLTextModel._deepstack_process
            hidden[0, plan.image_positions] = hidden[0, plan.image_positions] + deepstack[index].to(hidden.dtype)
    return list(cache)


def install(vlm):
    """Patch `vlm.forward` in place so that `vlm(..., prefill=plan)` runs the plan; idempotent.

    XR1's `forward` passes its batch through to the VLM, so `prefill=` reaches the patched method.
    """
    if getattr(vlm, "prefill_installed", False):
        return
    forward = vlm.forward

    def routed(*args, prefill=None, **kwargs):
        if prefill is None:
            return forward(*args, **kwargs)
        # The plan is valid only for the exact call it was built for.
        if (args or kwargs.get("input_ids") is not prefill.input_ids or not kwargs.get("use_cache")
                or not kwargs.get("skip_logits") or set(kwargs) - {"input_ids", "attention_mask", "pixel_values",
                                                                   "image_grid_thw", "use_cache", "skip_logits"}):
            raise ValueError("The XR1 prefill plan serves only XR1's inference call for its own prompt")
        return SimpleNamespace(past_key_values=prefill(kwargs["pixel_values"]), position_ids=prefill.position_ids,
                               attention_mask=prefill.attention_mask, hidden_states=None)

    vlm.forward = routed
    vlm.prefill_installed = True
