"""Position ids of the OpenVLA-OFT language model when prompts in a batch differ in length."""

from types import SimpleNamespace

import numpy as np
import torch

from robot_policy_suite.methods.openvla.model import (
    Collator,
    skip_padding_positions,
)


def test_oft_positions_match_in_single_and_mixed_prompt_batches():
    """Padding added for a longer prompt does not shift the position ids of a shorter prompt's tokens."""
    # Minimal stand-ins: the decoder returns its position ids, and OFT only rearranges the mask.
    class Decoder(torch.nn.Module):
        def forward(self, *, attention_mask, position_ids):
            return position_ids

    class OFT(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = Decoder()
            self.language_model.register_forward_pre_hook(skip_padding_positions, with_kwargs=True)

        def forward(self, text_mask):
            # OFT inserts visual patches and the proprioception token after BOS.
            patches = text_mask.new_ones((text_mask.shape[0], 3))
            mask = torch.cat([text_mask[:, :1], patches, text_mask[:, 1:]], dim=1)
            return self.language_model(attention_mask=mask, position_ids=None), mask.bool()

    class Tokenizer:
        pad_token_id = 0

        def __call__(self, prompt, **kwargs):
            return SimpleNamespace(input_ids=[1, *([5] * len(prompt.split()))])

    processor = SimpleNamespace(
        tokenizer=Tokenizer(),
        image_processor=lambda *args, **kwargs: {"pixel_values": torch.zeros(1, 3, 2, 2)},
    )
    cfg = dict(policy=dict(horizon=1), data=dict(cameras=["ego"]))
    collate = Collator(cfg, SimpleNamespace(transform=lambda x, name: x), processor)
    sample = dict(prompt="pick", images={"ego": np.zeros((1, 2, 2, 3), dtype=np.uint8)},
                  state=np.zeros(20), action=np.zeros((1, 20)))
    decoder = OFT()
    single, single_mask = decoder(collate([sample])["attention_mask"])
    mixed, mixed_mask = decoder(collate([sample, dict(sample, prompt="pick up the cup")])["attention_mask"])
    torch.testing.assert_close(single[0, single_mask[0]], torch.arange(single.shape[1]))
    torch.testing.assert_close(mixed[0, mixed_mask[0]], single[0, single_mask[0]])
