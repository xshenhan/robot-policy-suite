"""Backend plugins and upstream launch plans, checked without model downloads or training."""
import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from prepared_records import export_contract

from robot_policy_suite import backends
from robot_policy_suite.config import experiment
from robot_policy_suite.data.openpi import Inputs, relative_actions
from robot_policy_suite.upstream.distributed import launcher
from robot_policy_suite.upstream.launch import render


def test_external_plugin_is_discovered_and_used_by_configuration(monkeypatch, tmp_path):
    """A backend published under the `robot_policy_suite.backends` entry-point group is found by name and
    validates configurations that select it."""
    calls = []
    descriptor = backends.Backend("example_plugin", "Third-party example", validate=lambda cfg: calls.append(cfg["task"]))
    class Entry:
        name = "example_plugin"
        def load(self):
            return lambda: descriptor
    class Entries:
        def select(self, *, group):
            assert group == "robot_policy_suite.backends"
            return [Entry()]
    monkeypatch.setattr(backends, "_REGISTRY", {})
    monkeypatch.setattr(backends, "_DISCOVERED", False)
    monkeypatch.setattr(backends.metadata, "entry_points", lambda: Entries())
    task, policy = tmp_path / "task.yaml", tmp_path / "policy.yaml"
    task.write_text("task: test\nprompt: Test.\ndata: {action_schema: ee6d20_anchor}\n")
    policy.write_text("policy: {name: example_plugin}\ntrain: {max_steps: 2}\n")
    assert experiment(task, policy)["policy"]["name"] == "example_plugin"
    assert calls == ["test"]


def test_real_robot_validation_names_what_was_tested():
    # README's method table lists the same set; docs/verification.md describes the runs.
    assert {b.name for b in backends.available() if b.robot_verified} == {
        "act", "groot", "lingbot", "openvla", "pi0", "pi05", "smolvla", "wall", "xr1",
    }
    assert "openpi_jax" in backends.get("pi05").robot_verified
    assert backends.get("wall").load_runtime is None and backends.get("wall").load_upstream_runtime


def test_launcher_uses_multinode_rendezvous_and_preserves_gbs(monkeypatch):
    """The launcher takes the node rank from the scheduler's environment and rejects batch settings that
    do not reproduce the global batch."""
    for k in ("RPS_NODE_RANK", "NODE_RANK", "RANK", "RPS_MASTER_ADDR", "MASTER_ADDR"):
        monkeypatch.delenv(k, raising=False)
    # 4 nodes x 8 GPUs x 8 samples = 256.
    allocation = dict(nodes=4, gpus_per_node=8)
    train = dict(batch_size=8, gradient_accumulation=1, global_batch_size=256)
    monkeypatch.setenv("RANK", "2")
    monkeypatch.setenv("MASTER_ADDR", "master.service")
    args = launcher("python", allocation, train)
    assert "--node-rank=2" in args and "--nproc-per-node=8" in args
    with pytest.raises(ValueError, match="Batch mismatch"):
        launcher("python", allocation, {**train, "global_batch_size": 128})


def test_openpi_relative_positions_preserve_rotation_and_gripper_and_arm_order():
    state = np.arange(20, dtype=np.float32)
    actions = np.stack([state + 3, state + 7])
    converted = relative_actions(actions, state)
    # Only positions (columns 0:3 and 10:13) become relative; rotations and grippers stay absolute.
    np.testing.assert_allclose(converted[:, :3], [[3]*3, [7]*3])
    np.testing.assert_allclose(converted[:, 10:13], [[3]*3, [7]*3])
    np.testing.assert_array_equal(converted[:, 3:10], actions[:, 3:10])
    np.testing.assert_array_equal(converted[:, 13:], actions[:, 13:])
    # A batch of chunks, each relative to its own state.
    states = np.stack([state, state + 100])
    batched = np.stack([actions, actions + 100])
    actual = relative_actions(batched, states)
    np.testing.assert_allclose(actual[:, :, :3], np.stack([converted[:, :3], converted[:, :3]]))
    np.testing.assert_array_equal(actual[:, :, 3:10], batched[:, :, 3:10])
    np.testing.assert_array_equal(actual[:, :, 13:], batched[:, :, 13:])
    # Statistics process one action per anchor; this is distinct from chunk broadcasting.
    np.testing.assert_array_equal(relative_actions(states + 3, states)[:, :3], np.full((2,3),3))
    # The input transform keeps the prompt, converts images to HWC uint8, and leaves actions untouched.
    prompt = "Pick banana, banana, apple in this order."
    data = {"observation.state": state, "action": actions, "prompt": prompt}
    for camera in ("ego", "wrist_left", "wrist_right"):
        data[f"observation.images.{camera}"] = np.ones((3,4,5),np.float32)
    result = Inputs()(data)
    assert result["prompt"] == prompt
    assert result["image"]["base_0_rgb"].shape == (4,5,3)
    assert result["image"]["base_0_rgb"].dtype == np.uint8
    np.testing.assert_array_equal(data["action"], actions)


def test_openpi_plan_is_real_ddp_with_separate_statistics_and_no_execution(tmp_path, monkeypatch):
    """The openpi PyTorch plan runs DDP on every node after a separate statistics step, executes nothing
    while rendering, and refuses serve mode."""
    monkeypatch.setattr("robot_policy_suite.upstream.provenance.verify_checkout", lambda *args: None)
    monkeypatch.setenv("RPS_NODE_RANK", "0")
    monkeypatch.setenv("RPS_MASTER_ADDR", "master.service")
    repo = tmp_path / "openpi"
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts/train_pytorch.py").write_text("raise RuntimeError('must not execute')")
    dataset = tmp_path / "data"
    (dataset / "meta").mkdir(parents=True)
    (dataset / "meta/info.json").write_text("{}")
    cfg = dict(task="test", prompt="Test.", data=dict(action_schema="ee6d20_anchor"),
               policy=dict(name="pi05", engine="openpi_pytorch", horizon=50),
               train=dict(batch_size=8, gradient_accumulation=1, global_batch_size=256),
               upstream=dict(pi05=dict(dataset=str(dataset))))
    (dataset / "RPS_EXPORT.json").write_text(json.dumps(dict(contract=export_contract(cfg))))
    site = dict(backends=dict(pi05=dict(repo=str(repo), python="python")),training=dict(nodes=4,gpus_per_node=8))
    plan = render(cfg, site, "train", tmp_path / "output")
    assert "--nnodes=4" in plan["argv"] and "robot_policy_suite.methods.pi.openpi_pytorch.upstream_entry" in plan["argv"]
    assert "--stats-only" in plan["before"][0]
    assert plan["env"]["JAX_PLATFORMS"] == "cpu"
    with pytest.raises(ValueError, match="rps serve"):
        render(cfg, site, "serve", tmp_path / "serve")


def test_wall_relative_rotation_uses_rows_and_world_frame_order():
    from scipy.spatial.transform import Rotation

    from robot_policy_suite.methods._wall_lingbot.stats import relative_rotation
    state = Rotation.from_euler("xyz", [.2, -.5, .7]).as_matrix()
    action = Rotation.from_euler("xyz", [-.6, .1, -.3]).as_matrix()
    # WALL's 6D rotation is the first two rows of the matrix; the relative rotation is action @ state.T.
    actual = relative_rotation(action[:2].reshape(1,6), state[:2].reshape(1,6))
    np.testing.assert_allclose(actual, (action @ state.T)[:2].reshape(1,6), atol=1e-6)
    assert not np.allclose(actual, (state.T @ action)[:2].reshape(1,6))


@pytest.mark.parametrize('family', ['wall', 'lingbot'])
def test_upstream_recipe_retains_architecture_and_translates_training_budget(tmp_path, monkeypatch, family):
    """WALL and LingBot recipes keep the upstream architecture, take RPS's step and batch settings, and are
    written only when the plan's `prepare` runs."""
    monkeypatch.setattr('robot_policy_suite.upstream.provenance.verify_checkout', lambda *args: None)
    monkeypatch.setenv('RPS_NODE_RANK', '1')
    monkeypatch.setenv('RPS_MASTER_ADDR', 'master.service')
    dataset = tmp_path / 'data'
    (dataset / 'meta').mkdir(parents=True)
    (dataset / 'meta/info.json').write_text(json.dumps({'codebase_version':'v2.1'}))
    cfg = yaml.safe_load(Path(f'configs/policies/{family}.yaml').read_text())
    cfg.update(task='test',prompt='Test.',data={'action_schema':'ee6d20_anchor',
                                       'cameras':['ego', 'wrist_left', 'wrist_right']})
    contract = export_contract(cfg)
    (dataset / "RPS_NATIVE_EXPORT.json").write_text(json.dumps(
        dict(backend=family, source_cache_key="source", contract=contract)))
    if family == "lingbot":
        (dataset / "robot_configs").mkdir()
        (dataset / "robot_configs/rps.yaml").write_text(yaml.safe_dump(dict(norm_stats="export/normalize.json")))
    cfg['upstream'][family] = dict(dataset=str(dataset), config=str(Path(f'configs/upstream/{family}.yaml').resolve()))
    cfg['policy']['pretrained'] = '/models/official.safetensors' if family=='wall' else '/models/official'
    site = dict(backends={family:dict(repo=str(tmp_path),python='python')}, training=dict(nodes=4,gpus_per_node=8))
    plan = render(cfg,site,'train',tmp_path/'run')
    assert not (tmp_path/'run').exists()  # Rendering a plan writes nothing.
    plan['prepare']()
    recipe = yaml.safe_load((tmp_path/'run/recipe-node1.yaml').read_text())
    assert '--node-rank=1' in plan['argv']
    if family=='lingbot':
        assert plan['argv'][plan['argv'].index('--lerobot-version')+1]=='v2.1'
    if family=='wall':
        assert recipe['hyperparams']['scheduler']['num_training_steps']==200000
        assert recipe['hyperparams']['batch_size_per_gpu']==4
        assert recipe['checkpoint']['resume_from']=='/models/official.safetensors'
        assert 'robot_policy_suite.methods._wall_lingbot.stats' in plan['before'][0]
    else:
        assert recipe['train']['max_steps']==60000 and recipe['train']['save_steps']==10000
        assert recipe['train']['global_batch_size']==256 and recipe['train']['micro_batch_size']==8
        assert recipe['train']['align_params']['depth']
        assert recipe['data']['robot_config_root'] == str(tmp_path / "run/robot_configs")
        robot = yaml.safe_load((tmp_path / "run/robot_configs/rps.yaml").read_text())
        assert robot["norm_stats"] == str(tmp_path / "run/normalize.json")
        assert "robot_policy_suite.methods._wall_lingbot.stats" in plan["before"][0]
        assert plan["before_lock"] == str(tmp_path / "run/.stats.lock")
    with pytest.raises(ValueError, match='rps serve'):
        render(cfg,site,'serve',tmp_path/'serve')


def test_failed_plugin_discovery_can_retry_without_publishing_partial_registry(monkeypatch):
    """A plugin that fails to load leaves the registry as it was, and discovery succeeds on a later call."""
    from types import SimpleNamespace

    def fail():
        raise RuntimeError("plugin failed")

    plugin = backends.Backend("example_first", "First example")
    entries = [SimpleNamespace(name=plugin.name, load=lambda: plugin),
               SimpleNamespace(name="example_second", load=fail)]
    existing = {"manual": backends.Backend("manual", "Manually registered")}
    monkeypatch.setattr(backends, "_REGISTRY", existing.copy())
    monkeypatch.setattr(backends, "_DISCOVERED", False)
    monkeypatch.setattr(backends.metadata, "entry_points", lambda: SimpleNamespace(select=lambda **kw: entries))
    with pytest.raises(RuntimeError, match="plugin failed"):
        backends.available()
    assert backends._REGISTRY == existing
    entries.pop()
    assert backends.get(plugin.name) is plugin
    assert backends.get("manual") is existing["manual"]
