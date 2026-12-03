"""Contract test for the vendored Re3Sim ACT: real transformer layers with tiny local encoders."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

pytest.importorskip('torchvision')
pytest.importorskip('transformers')


@pytest.mark.parametrize('language', [True, False])
def test_re3sim_conditioned_forward_backward_and_language(monkeypatch, tmp_path, language):
    """ACT trains and predicts with or without language, uses the instruction only when enabled, and
    reloads its saved modules."""
    from re3sim_act.models import detr_vae as upstream
    from re3sim_act.models.backbone import Joiner
    from re3sim_act.models.position_encoding import build_position_encoding

    from robot_policy_suite.methods.act.model import ACT

    # Tiny stand-ins for the DINOv2 image backbone and the CLIP text encoder.
    class LocalTokens(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(3, 8)
            self.embed_dim = 8

        def forward_features(self, image):
            x = F.avg_pool2d(image, 14).flatten(2).transpose(1,2)
            return {'x_norm_patchtokens': self.proj(x)}

    class LocalBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = LocalTokens()
            self.num_channels = 8

    class LocalText(nn.Module):
        config = SimpleNamespace(projection_dim=512)
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(8, 512)
        def forward(self, input_ids, **kwargs):
            return SimpleNamespace(text_embeds=self.embedding(input_ids).mean(1))

    def backbone(args):
        result = Joiner(LocalBackbone(), build_position_encoding(args))
        result.num_channels = 8
        return result
    monkeypatch.setattr(upstream, 'build_backbone', backbone)
    monkeypatch.setattr('transformers.CLIPTextModelWithProjection.from_pretrained', lambda *a, **kw: LocalText())
    cfg = dict(data=dict(action_schema='ee6d20_anchor', cameras=['ego', 'wrist_left', 'wrist_right']),
               policy=dict(horizon=4, execution_horizon=2, backbone='dinov2_vits14',
                           freeze_backbone=False, text_encoder='local', hidden_dim=32, dropout=0., nheads=4,
                           dim_feedforward=64, enc_layers=1, dec_layers=1, kl_weight=1., language=language))
    # Offline training must not probe GitHub or fall back to a home cache.
    assets = tmp_path / 'dinov2'
    assets.mkdir()
    weights = tmp_path / 'dinov2.pt'
    torch.save(LocalTokens().state_dict(), weights)
    cfg['policy'].update(backbone_repo=str(assets), backbone_weights=str(weights))
    def load_local(repo, model, *, source, pretrained):
        assert Path(repo) == assets and source == 'local' and pretrained is False
        return LocalTokens()
    monkeypatch.setattr(torch.hub, 'load', load_local)
    torch.manual_seed(17)
    model = ACT(cfg)
    batch = dict(state=torch.zeros(2,1,20), images={c: torch.rand(2,1,3,16,16) for c in cfg['data']['cameras']},
                 tokens=dict(input_ids=torch.ones(2,2, dtype=torch.long)), action=torch.zeros(2,4,20),
                 action_mask=torch.ones(2,4,20))
    loss = model(batch)
    assert torch.isfinite(loss)
    loss.backward()
    model.eval()
    first = model.predict(batch)
    # Predict again with different instruction tokens.
    batch['tokens']['input_ids'].fill_(2)
    second = model.predict(batch)
    assert first.shape == (2,2,20)
    if language:
        assert model.model.input_lang_emb_proj.weight.grad.abs().sum() > 0
        assert not torch.allclose(first, second)  # Language reaches inference, not the actions positional slot.
    else:
        assert model.text is None
        torch.testing.assert_close(first, second)  # Without language the instruction is ignored.
    # Saved modules reload to the same predictions.
    model.save_modules(tmp_path)
    model.load_modules(tmp_path)
    torch.testing.assert_close(second, model.predict(batch))
