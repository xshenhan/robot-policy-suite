"""Batch collation for OpenVLA-OFT and ACT, and global batch identity across rank layouts."""

import numpy as np
import torch

from robot_policy_suite.config import experiment
from robot_policy_suite.methods.openvla.model import Collator, configure
from robot_policy_suite.training.batches import UniformSchedule


def test_oft_training_augmentation_only_when_training(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENVLA_PRETRAINED", str(tmp_path))
    cfg = experiment("tests/fixtures/task.yaml", "configs/policies/openvla.yaml")
    cfg["policy"]["official_augmentation"] = True
    rng = np.random.default_rng(0)
    samples = [dict(images={c: rng.integers(0, 255, (1, 16, 16, 3), dtype=np.uint8) for c in cfg["data"]["cameras"]})
               for _ in range(2)]
    torch.manual_seed(0)
    augmented = Collator(cfg, None, None, train=True).augment(samples)
    assert Collator(cfg, None, None).augmentation is None
    for _, after in zip(samples, augmented, strict=True):
        for c in cfg["data"]["cameras"]:
            assert after["images"][c].shape == (1, 16, 16, 3) and after["images"][c].dtype == np.uint8
    assert any(not np.array_equal(b["images"][c], a["images"][c])
               for b, a in zip(samples, augmented, strict=True) for c in cfg["data"]["cameras"])


def test_oft_token_mask_images_and_continuous_head(monkeypatch, tmp_path):
    """Collated batches mark the current and future action tokens, stack every camera, and train an L1
    regression head over the whole chunk."""
    monkeypatch.setenv("OPENVLA_PRETRAINED", str(tmp_path))
    cfg = experiment("tests/fixtures/task.yaml", "configs/policies/openvla.yaml")
    configure(cfg)
    from prismatic.models.action_heads import L1RegressionActionHead
    from prismatic.training.train_utils import get_current_action_mask, get_next_actions_mask

    class Tokenizer:
        pad_token_id = 0
        def __call__(self, query, **kwargs):
            return type("TokenResult", (), dict(input_ids=[1] + [42] * len(query.split())))()
    class Processor:
        tokenizer = Tokenizer()
        def image_processor(self, image, **kwargs):
            return dict(pixel_values=torch.full((1, 6, 8, 8), float(np.asarray(image)[0, 0, 0])))
    class Normalizer:
        def transform(self, value, field):
            return value
    samples = [dict(prompt=p, state=np.zeros(20, np.float32), action=np.zeros((30, 20), np.float32),
                    images={c: np.full((1, 8, 8, 3), i, np.uint8) for i, c in enumerate(cfg["data"]["cameras"])})
               for p in ["pack banana banana", "pack apple"]]
    batch = Collator(cfg, Normalizer(), Processor())(samples)
    ids = batch["labels"][:, 1:]
    current, future = get_current_action_mask(ids), get_next_actions_mask(ids)
    # 30 steps of 20 dimensions: the first step's 20 tokens are current, the other 580 are future.
    assert (current.sum(1) == 20).all()
    assert (future.sum(1) == 580).all()
    # Three cameras of 6 channels each; the third camera's pixels were filled with 2.
    assert batch["pixel_values"].shape == (2, 18, 8, 8)
    assert batch["pixel_values"][0, 12:].mean() == 2
    head = L1RegressionActionHead(input_dim=8, hidden_dim=16, action_dim=20)
    result = head.predict_action(torch.randn(2, 600, 8))
    assert result.shape == (2, 30, 20)
    result.square().mean().backward()
    assert head.model.fc1.weight.grad is not None


def test_batch_identity_and_resume():
    """Four ranks and two ranks with 2 accumulation steps draw the same global batches, and a resumed
    schedule continues where it stopped."""
    def global_batches(world, batch, accumulation, start=0):
        ranks = [iter(UniformSchedule(1000, batch, world, r, accumulation, 4, start, 42)) for r in range(world)]
        return [[i for _ in range(accumulation) for rank in ranks for i in next(rank)] for step in range(start, 4)]
    assert global_batches(4, 2, 1) == global_batches(2, 2, 2)
    assert global_batches(4, 2, 1, 2) == global_batches(4, 2, 1)[2:]


def test_act_without_language_skips_tokens():
    from robot_policy_suite.methods.act.model import Collator as ACTCollator
    class Identity:
        def transform(self, value, field):
            return value
    samples = [dict(prompt="pack banana", states=np.zeros((1, 20), np.float32), action=np.zeros((4, 20), np.float32),
                    images=dict(ego=np.zeros((1, 8, 8, 3), np.uint8)))]
    batch = ACTCollator(dict(policy=dict(language=False)), Identity())(samples)
    assert "tokens" not in batch and batch["images"]["ego"].shape == (1, 1, 3, 8, 8)
