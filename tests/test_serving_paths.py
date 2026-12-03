"""Serving runtime setup: loaders, image sizes, the model thread, caches, normalization and checkpoint choice."""

from pathlib import Path

import numpy as np
import pytest
import yaml

pytest.importorskip("cv2")
pytest.importorskip("msgpack")

from robot_policy_suite.backends import get  # noqa: E402
from robot_policy_suite.data import spaces  # noqa: E402
from robot_policy_suite.serve.runtime import Runtime, serving_sample  # noqa: E402

POLICIES = Path(__file__).resolve().parents[1] / "configs/policies"


def test_every_policy_has_a_serving_loader():
    for path in sorted(POLICIES.glob("*.yaml")):
        policy = yaml.safe_load(path.read_text())["policy"]["name"]
        backend = get(policy)
        assert backend.load_runtime or backend.load_upstream_runtime, (path.name, policy)


def runtime(schema, model=None, image_size=(8, 8)):
    """Return a `Runtime` with a minimal config, built without loading a checkpoint."""
    rt = Runtime.__new__(Runtime)
    rt.cfg = dict(task="t", prompt="p", policy=dict(horizon=4, n_obs_steps=1),
                  data=dict(action_schema=schema, image_size=list(image_size), cameras=["ego"]))
    rt.model = model
    return rt


def test_image_size_follows_a_runtime_that_resizes_frames_itself():
    class NativeSize:
        input_image_size = (720, 960)
    assert runtime("ee_rel").image_size == (8, 8)
    assert runtime("ee_rel", NativeSize()).image_size == (720, 960)


@pytest.mark.parametrize("schema", ["joint_rel", "ee_delta"])
def test_serving_sample_matches_the_action_space(schema):
    width = spaces.dimensions(schema)[0]
    state = np.ones(width, np.float32)
    sample = serving_sample(runtime(schema).cfg, state, {"ego": np.zeros((8, 8, 3), np.uint8)}, "p")
    np.testing.assert_array_equal(sample["states"], state[None])
    assert sample["images"]["ego"].shape == (1, 8, 8, 3) and sample["action"].shape == (4, width)


def test_predictions_from_any_thread_run_on_the_model_thread():
    import threading
    from concurrent.futures import ThreadPoolExecutor

    class Model:
        def __init__(self):
            self.threads = set()

        def predict_sample(self, sample):
            self.threads.add(threading.get_ident())
            return np.zeros((4, 14), np.float32)

    rt = runtime("joint_rel", Model())
    rt.upstream_runtime = True
    rt.worker = ThreadPoolExecutor(max_workers=1)
    with ThreadPoolExecutor(max_workers=4) as clients:
        list(clients.map(lambda _: rt.predict({}), range(16)))
    assert len(rt.model.threads) == 1 and threading.get_ident() not in rt.model.threads


def test_serving_keeps_cache_variables_the_deployment_sets(tmp_path, monkeypatch):
    """Training points every cache into the run folder; serving keeps cache variables that are already set."""
    from robot_policy_suite.config import cache_env
    monkeypatch.setenv("HF_HOME", "/shared/huggingface")
    monkeypatch.delenv("OPENPI_DATA_HOME", raising=False)
    training = cache_env(tmp_path)
    assert training["HF_HOME"] == str(tmp_path.resolve() / "cache/huggingface")
    serving = cache_env(tmp_path, keep_existing=True)
    assert serving["HF_HOME"] == "/shared/huggingface"
    assert serving["OPENPI_DATA_HOME"] == str(tmp_path.resolve() / "cache/openpi")


@pytest.mark.parametrize("bundled", [False, True])
def test_serve_cache_follows_experiment_precedence(tmp_path, monkeypatch, bundled):
    """The cache folder follows the experiment that is used: the checkpoint's bundled copy, else --experiment-dir."""
    from robot_policy_suite import cli

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    override = tmp_path / "override"
    override.mkdir()
    (tmp_path / "experiment.json").write_text("{}")
    (override / "experiment.json").write_text("{}")
    if bundled:
        (checkpoint / "experiment.json").write_text("{}")
    cache_calls = []
    monkeypatch.setattr(cli, "use_cache_env",
                        lambda directory, *, keep_existing: cache_calls.append((directory, keep_existing)))
    monkeypatch.setattr("robot_policy_suite.serve.server.serve", lambda **options: options["experiment_dir"])
    assert cli.main(["serve", "--checkpoint", str(checkpoint), "--experiment-dir", str(override)]) == str(override)
    assert cache_calls == [(checkpoint if bundled else override, True)]


def test_mean_std_state_is_held_inside_the_training_range(tmp_path):
    import json

    from robot_policy_suite.data.normalize import Normalizer
    resting = dict(q01=[0.7547, 0.0], q99=[0.7555, 1.0], mean=[0.7548, 0.5], std=[0.0, 0.3])
    path = tmp_path / "normalize.json"
    path.write_text(json.dumps(dict(action_schema="joint_rel", normalization="mean_std", std_floor=1e-4,
                                    state=resting, action=dict(mean=[0.0, 0.0], std=[0.0, 1.0]))))
    norm = Normalizer(path)
    # A resting joint about 5 mrad off its training pose stays within the range training saw, instead of
    # landing at -48 standard deviations of the floored std.
    state = norm.transform(np.array([0.75, 0.5], np.float32), "state")
    assert abs(state[0]) <= (0.7548 - 0.7547) / 1e-4 + 1e-3 and state[1] == 0
    assert norm.transform(np.array([0.5, 2.0], np.float32), "state")[1] == pytest.approx(0.5 / 0.3)
    # Actions are not clipped, so predicted targets outside the range stay invertible.
    action = norm.transform(np.array([3.0, 3.0], np.float32), "action")
    np.testing.assert_allclose(norm.transform(action, "action", inverse=True), [3.0, 3.0], rtol=1e-5)


def test_openpi_state_is_held_inside_the_checkpoint_range():
    from robot_policy_suite.methods.pi.runtime import clip_state
    low, high = np.array([0.7547, 0.0], np.float32), np.array([0.7555, 1.0], np.float32)
    sample = {"state": np.array([0.75, 0.5], np.float32), "prompt": "p"}
    clipped = clip_state(sample, low, high)
    np.testing.assert_allclose(clipped["state"], [0.7547, 0.5])
    assert sample["state"][0] == np.float32(0.75)  # The measured state stays untouched for decoding.
    native = {"state": np.zeros(60, np.float32)}
    assert clip_state(native, low, high) is native


def _normalizer(tmp_path, **stats):
    """Return a `Normalizer` for a joint_rel statistics file holding `stats`."""
    import json

    from robot_policy_suite.data.normalize import Normalizer
    path = tmp_path / "normalize.json"
    path.write_text(json.dumps(dict(action_schema="joint_rel", **stats)))
    return Normalizer(path)


def test_q01_q99_default_clips_states_and_actions_and_zeroes_constant_dimensions(tmp_path):
    bounds = dict(q01=[0.0, 0.5], q99=[1.0, 0.5], mean=[0.5, 0.5], std=[0.3, 0.0])
    norm = _normalizer(tmp_path, normalization="q01_q99", clip_action=True, state=bounds, action=bounds)
    for field in ("state", "action"):
        np.testing.assert_allclose(norm.transform(np.array([2.0, 0.7], np.float32), field), [1.0, 0.0])
        np.testing.assert_allclose(norm.transform(np.array([0.25, 0.5], np.float32), field), [-0.5, 0.0])
    # Predictions beyond the training range come back at its edge; constant dimensions at their value.
    np.testing.assert_allclose(norm.transform(np.array([1.5, 0.9], np.float32), "action", inverse=True), [1.0, 0.5])


def test_statistics_without_clip_action_keep_unclipped_action_targets(tmp_path):
    bounds = dict(q01=[0.0], q99=[1.0], mean=[0.5], std=[0.3])
    norm = _normalizer(tmp_path, state=bounds, action=bounds)
    assert norm.transform(np.array([2.0], np.float32), "action")[0] == pytest.approx(3.0)
    assert norm.transform(np.array([2.0], np.float32), "state")[0] == pytest.approx(1.0)
    assert norm.transform(np.array([3.0], np.float32), "action", inverse=True)[0] == pytest.approx(2.0)


def test_space_statistics_follow_the_requested_mode():
    from robot_policy_suite.data.normalize import requested_mode, space_statistics

    class Data:
        schema = "joint_rel"

        def __init__(self, mode):
            self.manifest = {"selection": {"normalization": mode} if mode else {}}

        def __len__(self):
            return 4

        def raw(self, index, images=False):
            return dict(state=np.full(14, index, np.float32), action=np.full((2, 14), index, np.float32),
                        action_mask=np.ones((2, 14), np.float32))

    default = space_statistics(Data(None), 2)
    assert default["normalization"] == "q01_q99" and default["clip_action"] is True
    legacy = space_statistics(Data("mean_std"), 2)
    assert legacy["normalization"] == "mean_std" and "clip_action" not in legacy
    with pytest.raises(ValueError, match="data.normalization"):
        requested_mode({"selection": {"normalization": "minmax"}})


def test_openvla_keeps_q01_q99_when_the_task_asks_for_mean_std(tmp_path, monkeypatch):
    from robot_policy_suite.config import experiment
    monkeypatch.setenv("OPENVLA_PRETRAINED", str(tmp_path))
    task = tmp_path / "task.yaml"
    task.write_text(yaml.safe_dump(dict(task="pick", prompt="pick up the object", data=dict(
        action_schema="joint_rel", normalization="mean_std", cameras=["ego"], image_size=[224, 224], fps=30,
        roots=[str(tmp_path)]))))
    cfg = experiment(task, Path(__file__).resolve().parents[1] / "configs/policies/openvla.yaml")
    assert cfg["data"]["normalization"] == "q01_q99" and cfg["data"]["action_schema"] == "joint_rel"


def test_rps_checkpoint_errors_guide_users_to_completed_steps(tmp_path):
    import json

    from robot_policy_suite.training.checkpoints import mark_completed

    for step in (9, 10):
        directory = tmp_path / f"step_{step:06d}"
        directory.mkdir()
        mark_completed(directory, step)
    unfinished = tmp_path / "step_000011"
    unfinished.mkdir()
    with pytest.raises(ValueError, match=r"Pass a completed step_\*.*Newest completed checkpoint: .*step_000010"):
        Runtime(tmp_path, "cpu")
    with pytest.raises(ValueError, match=r"Pass a completed step_\*"):
        Runtime(unfinished, "cpu")

    # An engine that uses the RPS training loop must report the missing marker even when the
    # same method has an upstream checkpoint loader.
    cfg = dict(task="pick", prompt="pick up the object", data=dict(action_schema="joint_rel"),
               policy=dict(name="pi05", engine="rps", horizon=4))
    (tmp_path / "experiment.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match=r"Pass a completed step_\*.*Newest completed checkpoint: .*step_000010"):
        Runtime(tmp_path, "cpu")
    with pytest.raises(ValueError, match=r"Pass a completed step_\*"):
        Runtime(unfinished, "cpu")


def test_bundled_experiment_takes_precedence_over_explicit_directory(tmp_path, monkeypatch):
    """The checkpoint's bundled experiment wins over --experiment-dir, and asset relocation still applies."""
    import json

    checkpoint, override = tmp_path / "checkpoint", tmp_path / "override"
    checkpoint.mkdir()
    override.mkdir()
    cfg = dict(task="pick", prompt="pick up the object", data=dict(cameras=["left", "right"]),
               policy=dict(name="openvla", horizon=4, pretrained="/training/base"))
    (checkpoint / "experiment.json").write_text(json.dumps(cfg))
    cfg["data"]["cameras"].reverse()
    cfg["policy"]["horizon"] = 8
    (override / "experiment.json").write_text(json.dumps(cfg))
    monkeypatch.setattr(Runtime, "load_rps_runtime", lambda self, backend: None)
    rt = Runtime(checkpoint, "cpu", experiment_dir=override, relocate={"policy.pretrained": "/serving/base"})
    assert rt.cfg["data"]["cameras"] == ["left", "right"]
    assert rt.cfg["policy"]["horizon"] == 4
    assert rt.cfg["policy"]["pretrained"] == "/serving/base"
