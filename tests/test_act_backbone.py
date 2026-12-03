"""Offline fallback of the DINOv2 backbone in the vendored ACT model."""

from pathlib import Path
from unittest.mock import Mock, call

import pytest
import torch


def test_act_dinov2_fallback_uses_torch_home(tmp_path, monkeypatch):
    """When torch.hub cannot download DINOv2, the backbone loads the cached source and weights under
    TORCH_HOME."""
    pytest.importorskip("IPython")  # re3sim_act.models imports IPython; the `act` extra installs it.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "third_party/re3sim_act"))
    from re3sim_act.models.backbone import DINOv2BackBone

    monkeypatch.setenv("TORCH_HOME", str(tmp_path))
    monkeypatch.setattr(torch.hub, "_hub_dir", None)
    body = Mock()
    # The first hub call fails as it would without network access; the local retry succeeds.
    hub_load = Mock(side_effect=[OSError("offline"), body])
    weights = Mock(return_value={"weight": torch.ones(1)})
    monkeypatch.setattr(torch.hub, "load", hub_load)
    monkeypatch.setattr(torch, "load", weights)

    assert DINOv2BackBone().body is body
    hub = tmp_path / "hub"
    source = hub / "facebookresearch_dinov2_main"
    checkpoint = hub / "checkpoints/dinov2_vits14_pretrain.pth"
    assert hub_load.call_args_list == [
        call("facebookresearch/dinov2", "dinov2_vits14"),
        call(str(source), "dinov2_vits14", source="local", pretrained=False),
    ]
    weights.assert_called_once_with(checkpoint)
    body.load_state_dict.assert_called_once_with(weights.return_value)
