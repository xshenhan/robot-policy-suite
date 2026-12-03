"""Parameter EMA for the openpi PyTorch trainer: averaging, checkpoints, resume and hook installation."""
import types

import pytest

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")

from robot_policy_suite.methods.pi.openpi_pytorch.upstream_entry import (
    TRAIN_WEIGHTS,
    ParameterEMA,
    Weights,
    install_ema,
)


class Tied(torch.nn.Module):
    """A tiny model with a tied embedding and head, a trainable layer and a frozen layer."""

    def __init__(self, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.embed = torch.nn.Embedding(5, 4)
        self.head = torch.nn.Linear(4, 5, bias=False)
        self.head.weight = self.embed.weight
        self.mid = torch.nn.Linear(4, 4)
        self.frozen = torch.nn.Linear(4, 4)
        self.frozen.requires_grad_(False)

    def forward(self, tokens):
        return self.head(self.frozen(self.mid(self.embed(tokens)))).float().square().mean()


def train(model, ema, steps):
    """Train `model` for `steps` AdamW steps with `ema` hooked in; return the EMA expected per parameter."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.05)
    optimizer.register_step_pre_hook(ema.before_step)
    optimizer.register_step_post_hook(ema.after_step)
    expected = None
    for _ in range(steps):
        before = {n: p.detach().float().clone() for n, p in model.named_parameters()}
        expected = expected or before  # The average starts from the initial weights.
        model(torch.tensor([0, 1, 2, 3])).backward()
        optimizer.step()
        optimizer.zero_grad()
        expected = {n: ema.decay * expected[n] + (1 - ema.decay) * p.detach().float() for n, p in model.named_parameters()}
    return expected


def test_ema_tracks_trainable_weights_from_their_initial_values():
    model = Tied(0).to(torch.bfloat16)
    ema = ParameterEMA(0.75, lambda: True)
    expected = train(model, ema, 3)
    averages = {id(p): a for p, a in ema.shadow.values()}
    named = dict(model.named_parameters())
    assert len(ema.shadow) == 3  # The tied embedding once, mid weight and bias; the frozen layer is excluded.
    for name in ("embed.weight", "mid.weight", "mid.bias"):
        assert averages[id(named[name])].dtype == torch.float32
        torch.testing.assert_close(averages[id(named[name])], expected[name])
        assert not torch.equal(averages[id(named[name])], named[name].detach().float())


def test_checkpoint_exposes_ema_and_resume_restores_raw_and_average(tmp_path):
    """Checkpoints serve the averaged weights and keep the raw ones beside them for resuming."""
    model = Tied(0).to(torch.bfloat16)
    ema = ParameterEMA(0.75, lambda: True)
    train(model, ema, 3)
    raw = {n: p.detach().clone() for n, p in model.state_dict().items()}
    averages = {n: ema.shadow[id(p)][1].clone() for n, p in model.named_parameters() if p.requires_grad}
    step = tmp_path / "checkpoints/run/3"
    step.mkdir(parents=True)
    weights = Weights(safetensors_torch, tmp_path / "checkpoints/run", ema)
    weights.save_model(model, step / "model.safetensors")

    for name, value in model.state_dict().items():
        assert value.dtype == torch.bfloat16 and torch.equal(value, raw[name])  # Saving leaves the model as it was.
    inference = safetensors_torch.load_file(str(step / "model.safetensors"))
    torch.testing.assert_close(inference["mid.weight"], averages["mid.weight"])
    assert torch.equal(inference["frozen.weight"], raw["frozen.weight"])
    assert torch.equal(safetensors_torch.load_file(str(step / TRAIN_WEIGHTS))["mid.weight"], raw["mid.weight"])

    resumed = Tied(1).to(torch.bfloat16)
    resumed_ema = ParameterEMA(0.75, lambda: True)
    Weights(safetensors_torch, tmp_path / "checkpoints/run", resumed_ema).load_model(
        resumed, step / "model.safetensors", device="cpu")
    for name, value in resumed.state_dict().items():
        assert torch.equal(value, raw[name])
    restored = {n: resumed_ema.shadow[id(p)][1] for n, p in resumed.named_parameters() if p.requires_grad}
    for name, value in averages.items():
        torch.testing.assert_close(restored[name], value)

    # Fine-tuning from an EMA checkpoint outside this run starts from its averaged weights.
    finetune = Tied(2).to(torch.bfloat16)
    Weights(safetensors_torch, tmp_path / "checkpoints/other", None).load_model(finetune, step / "model.safetensors")
    assert torch.equal(finetune.mid.weight, averages["mid.weight"].to(torch.bfloat16))


def test_install_without_decay_keeps_upstream_checkpoints(tmp_path):
    native = types.SimpleNamespace(safetensors=types.SimpleNamespace(torch=safetensors_torch))
    assert install_ema(native, None, tmp_path) is None
    model = Tied(0)
    native.safetensors.torch.save_model(model, tmp_path / "model.safetensors")
    assert not (tmp_path / TRAIN_WEIGHTS).exists()
    assert native.safetensors.torch.load_file is safetensors_torch.load_file


def test_install_with_decay_registers_global_hooks(tmp_path):
    """With a decay, EMA hooks apply to any optimizer, so the upstream trainer needs no changes."""
    native = types.SimpleNamespace(safetensors=types.SimpleNamespace(torch=safetensors_torch))
    ema = install_ema(native, 0.5, tmp_path)
    try:
        model = Tied(0)
        optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
        start = model.mid.weight.detach().clone()
        model(torch.tensor([0, 1])).backward()
        optimizer.step()
        # One step with decay 0.5 averages the initial and the updated weight equally.
        torch.testing.assert_close(ema.shadow[id(model.mid.weight)][1], 0.5 * start + 0.5 * model.mid.weight.detach())
    finally:
        for hook in ema.hooks:
            hook.remove()


def test_process_group_waits_an_hour_unless_told_otherwise(monkeypatch):
    import datetime
    import torch.distributed as dist
    from robot_policy_suite.methods.pi.openpi_pytorch.upstream_entry import patient_process_group
    # The patch keeps an explicit timeout and replaces only the default one.
    calls = []
    monkeypatch.setattr(dist, "init_process_group", lambda *args, **kwargs: calls.append(kwargs))
    patient_process_group()
    dist.init_process_group(backend="nccl", init_method="env://")
    dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=5))
    assert calls[0]["timeout"] == datetime.timedelta(minutes=60)
    assert calls[1]["timeout"] == datetime.timedelta(minutes=5)
