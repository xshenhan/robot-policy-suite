"""`rps serve` and open-loop evaluation load every checkpoint through one Runtime."""
import json
import sys

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

pytest.importorskip("msgpack")
pytest.importorskip("torch")

from robot_policy_suite.config import write_json  # noqa: E402
from robot_policy_suite.data import spaces  # noqa: E402
from robot_policy_suite.data.xr1_native import CAMERAS  # noqa: E402
from robot_policy_suite.serve.runtime import Runtime, find_experiment_dir  # noqa: E402

PROMPT = "pick up the object"


def experiment(directory, name, schema, **policy):
    """Write the `experiment.json` of a run of policy `name` in action space `schema` to `directory`."""
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "experiment.json", dict(
        task="pick_anything", prompt=PROMPT, policy=dict(name=name, **policy),
        data=dict(action_schema=schema, cameras=list(CAMERAS), image_size=[224, 224], native_image_size=[72, 96])))


def test_contract_is_the_nearest_directory_holding_the_experiment(tmp_path):
    experiment(tmp_path / "xr1_run", "xr1", "joint_rel")
    ckpt = tmp_path / "xr1_run/outputs/project_rps/xr1_run/epoch=0-step=10.ckpt"
    ckpt.mkdir(parents=True)
    assert find_experiment_dir(ckpt) == (tmp_path / "xr1_run").resolve()
    experiment(tmp_path / "openpi/train", "pi05", "joint_rel")
    step = tmp_path / "openpi/train/checkpoints/rps/train/9999"
    step.mkdir(parents=True)
    assert find_experiment_dir(step) == (tmp_path / "openpi/train").resolve()
    experiment(tmp_path / "act/train/step_010000", "act", "joint_rel")
    assert find_experiment_dir(tmp_path / "act/train/step_010000") == (tmp_path / "act/train/step_010000").resolve()
    (tmp_path / "orphan").mkdir()
    with pytest.raises(FileNotFoundError, match="--experiment-dir"):
        find_experiment_dir(tmp_path / "orphan")


class FakeXR1:
    """Stand in for methods.xr1.runtime.XR1: record samples and return fixed actions in the space."""
    samples = []
    prefixes = []
    prefix_limit = 6
    drift = 0.0  # ee_rel: left x moves by drift per step.

    def __init__(self, cfg, checkpoint, device, *, experiment_dir):
        self.schema = cfg["data"]["action_schema"]
        self.execution_horizon = cfg["policy"]["execution_horizon"]
        self.input_image_size = tuple(cfg["data"]["native_image_size"])
        FakeXR1.samples = []
        FakeXR1.prefixes = []

    def predict_sample(self, sample, prefix=None):
        FakeXR1.samples.append(sample)
        FakeXR1.prefixes.append(prefix)
        dim, _ = spaces.dimensions(self.schema)
        actions = np.zeros((self.execution_horizon, dim), np.float32)
        if self.schema == "ee_rel":  # Identity relative rotation: hold the current pose.
            for start in (0, 10):
                actions[:, start + 3:start + 9] = [1, 0, 0, 0, 1, 0]
                actions[:, start + 9] = .5
            actions[:, 0] = self.drift * np.arange(self.execution_horizon)
        else:
            actions[:, 3] = .01  # joint_rel: move left joint 3 by 0.01 rad.
        if prefix is not None:
            actions[:len(prefix)] = prefix  # XR1 keeps the committed rows fixed.
        return actions


@pytest.fixture
def xr1_runtime(tmp_path, monkeypatch):
    """Return a function that builds a Runtime over `FakeXR1` for a given action space."""
    from robot_policy_suite.methods.xr1 import runtime as xr1_policy
    monkeypatch.setattr(xr1_policy, "XR1", FakeXR1)

    def build(schema):
        run = tmp_path / schema
        experiment(run, "xr1", schema)  # XR1 experiments omit the horizon fields.
        ckpt = run / "outputs/project_rps" / schema / "epoch=0-step=10.ckpt"
        ckpt.mkdir(parents=True)
        return Runtime(ckpt, "cpu")
    return build


def test_xr1_checkpoints_load_through_the_shared_runtime(xr1_runtime):
    runtime = xr1_runtime("joint_rel")
    assert runtime.upstream_runtime
    assert {k: runtime.cfg["policy"][k] for k in ("horizon", "execution_horizon", "n_obs_steps")} == \
        dict(horizon=30, execution_horizon=30, n_obs_steps=1)
    assert runtime.image_size == (72, 96)  # XR1 takes recorded-size frames and resizes them itself.


def test_xr1_warm_up_runs_on_the_model_thread_before_serving(xr1_runtime):
    import threading
    runtime = xr1_runtime("joint_rel")
    calls = []
    runtime.model.warm_up = lambda prompt: calls.append((prompt, threading.current_thread().name)) or 1.5
    assert runtime.warm_up() == 1.5
    (prompt, thread), = calls
    assert prompt == PROMPT
    # CUDA graphs replay only on the capturing thread, which must be the one predict() uses.
    assert thread == runtime.worker.submit(lambda: threading.current_thread().name).result()
    del runtime.model.warm_up
    assert runtime.warm_up() is None



@pytest.mark.parametrize("schema", ["joint_rel", "ee_rel"])
def test_gpu_runtimes_warm_up_with_a_neutral_observation(xr1_runtime, schema):
    import threading
    from types import SimpleNamespace
    runtime = xr1_runtime(schema)
    threads = set()
    predict = runtime.model.predict_sample
    runtime.model.predict_sample = lambda sample: threads.add(threading.current_thread().name) or predict(sample)
    assert runtime.warm_up() is None  # Off the GPU a model without its own warm-up starts cold.
    runtime.device = SimpleNamespace(type="cuda")
    assert runtime.warm_up() >= 0
    assert len(FakeXR1.samples) == 3
    sample = FakeXR1.samples[0]
    identity = np.tile(np.asarray([0, 0, 0, 1, 0, 0, 0, 1, 0, 0], np.float32), 2)
    np.testing.assert_array_equal(sample["state"], np.zeros(14) if schema == "joint_rel" else identity)
    assert sample["prompt"] == PROMPT
    assert {c: v.shape for c, v in sample["images"].items()} == {c: (1, 72, 96, 3) for c in CAMERAS}
    assert threads == {runtime.worker.submit(lambda: threading.current_thread().name).result()}



def test_a_compiled_model_that_fails_its_warm_up_serves_eagerly(xr1_runtime, monkeypatch):
    from types import SimpleNamespace

    import torch

    from robot_policy_suite.serve import acceleration

    def broken(fn, mode=None, **options):
        def compiled(*args, **kwargs):
            raise RuntimeError("accessing tensor output of CUDAGraphs that has been overwritten")
        return compiled
    monkeypatch.setattr(torch, "compile", broken)
    runtime = xr1_runtime("ee_rel")
    other = xr1_runtime("joint_rel")
    for rt in (runtime, other):
        with acceleration.track_compiled_methods(rt.compiled_methods):
            acceleration.compile_method(rt.model, "predict_sample", "reduce-overhead")
    other_method = other.model.predict_sample
    runtime.device = SimpleNamespace(type="cuda")
    assert runtime.warm_up() >= 0
    assert "predict_sample" not in vars(runtime.model) and not runtime.compiled_methods
    assert other.model.predict_sample is other_method
    assert len(FakeXR1.samples) == 3  # The eager method served the warm-up after the compiled one failed.

def test_shared_runtimes_compile_models_that_support_it(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from robot_policy_suite import backends
    from robot_policy_suite.serve import runtime as server
    compiled = []

    class Model:
        def to(self, device):
            return self

        def eval(self):
            return self

        def compile_for_serving(self, mode):
            compiled.append(mode)
    fake = backends.Backend("fake", "fake", load_runtime=lambda cfg, n, c: (Model(), None))
    monkeypatch.setattr(server, "get", lambda name: fake)
    monkeypatch.setattr(server, "Normalizer", lambda path: SimpleNamespace(
        stats=dict(action_schema="ee6d20_anchor", horizon=30)))
    step = tmp_path / "step_000010"
    step.mkdir()
    write_json(step / "experiment.json", dict(task="t", prompt="p", data=dict(action_schema="ee6d20_anchor"),
                                              policy=dict(name="fake", horizon=30, n_obs_steps=1)))
    write_json(step / "COMPLETED.json", {})
    monkeypatch.delenv("RPS_COMPILE", raising=False)
    Runtime(step, "cpu")
    assert compiled == []
    Runtime(step, "cuda:0")
    assert compiled == ["reduce-overhead"]
    monkeypatch.setenv("RPS_COMPILE", "off")
    Runtime(step, "cuda:0")
    assert compiled == ["reduce-overhead"]

def test_compile_mode_defaults_to_cuda_graphs_on_the_gpu(monkeypatch):
    from robot_policy_suite.serve.acceleration import compile_mode
    monkeypatch.delenv("RPS_COMPILE", raising=False)
    assert compile_mode("cuda:0") == "reduce-overhead"
    assert compile_mode("cuda:0", default="max-autotune") == "max-autotune"
    assert compile_mode("cpu") is None
    monkeypatch.setenv("RPS_COMPILE", "off")
    assert compile_mode("cuda:0") is None
    monkeypatch.setenv("RPS_COMPILE", "max-autotune-no-cudagraphs")
    assert compile_mode("cuda:0") == "max-autotune-no-cudagraphs"
    monkeypatch.setenv("RPS_COMPILE", "fast")
    with pytest.raises(ValueError, match="RPS_COMPILE"):
        compile_mode("cuda:0")


def test_xr1_device_resize_matches_pil_bicubic():
    """XR1 trained on PIL-resized frames; the device resize reproduces them to within one level."""
    import torch
    from PIL import Image

    from robot_policy_suite.methods.xr1.runtime import resize_like_pil
    rng = np.random.default_rng(0)
    y, x = np.mgrid[0:720, 0:960]
    scene = np.stack([(x * 0.25) % 256, (y * 0.3 + x * 0.1) % 256, ((x // 40 + y // 40) % 2) * 255], -1)
    for image in (np.clip(scene + rng.normal(0, 8, scene.shape), 0, 255).astype(np.uint8),
                  rng.integers(0, 256, (720, 960, 3), dtype=np.uint8)):
        expected = np.asarray(Image.fromarray(image).resize((448, 320))).astype(int)
        frames = torch.from_numpy(np.stack([image, image])).permute(0, 3, 1, 2)
        resized = resize_like_pil(frames, (320, 448))
        assert resized.dtype == torch.uint8 and resized.shape == (2, 3, 320, 448)
        diff = np.abs(resized[1].permute(1, 2, 0).numpy().astype(int) - expected)
        assert diff.max() <= 1 and (diff > 0).mean() < 1e-3
    same = torch.from_numpy(rng.integers(0, 256, (1, 3, 320, 448), dtype=np.uint8))
    assert torch.equal(resize_like_pil(same, (320, 448)), same)


def test_xr1_prefill_plan_serves_only_its_own_inference_call():
    """`vlm(..., prefill=plan)` runs the plan (its CUDA graph); every other call runs XR1's forward."""
    from robot_policy_suite.methods.xr1 import prefill as xr1_prefill
    calls = []

    class VLM:
        def forward(self, *args, **kwargs):
            calls.append(kwargs)
            return "forward"

    vlm = VLM()
    xr1_prefill.install(vlm)
    xr1_prefill.install(vlm)  # Idempotent: XR1 installs it once per model.
    assert vlm.forward(input_ids="ids", use_cache=True) == "forward" and calls == [dict(input_ids="ids", use_cache=True)]

    class Plan:
        input_ids, position_ids, attention_mask = object(), "positions", "mask"

        def __call__(self, pixel_values):
            return [("keys", pixel_values)]

    plan = Plan()
    call = dict(input_ids=plan.input_ids, attention_mask="mask", pixel_values="pixels", image_grid_thw="grid",
                use_cache=True, skip_logits=True)
    out = vlm.forward(**call, prefill=plan)
    assert out.past_key_values == [("keys", "pixels")] and out.position_ids == "positions"
    assert out.attention_mask == "mask" and len(calls) == 1
    for wrong in (dict(call, input_ids=object()), dict(call, skip_logits=False), dict(call, labels="labels")):
        with pytest.raises(ValueError, match="only XR1's inference call"):
            vlm.forward(**wrong, prefill=plan)


def test_compiled_dit_marks_only_the_vlm_cache_length_dynamic(monkeypatch):
    import torch

    from robot_policy_suite.methods.xr1.runtime import compile_dit
    compiled, marked = [], []
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: compiled.append(kw) or fn)
    monkeypatch.setattr(torch._dynamo, "mark_dynamic", lambda tensor, dim: marked.append((tuple(tensor.shape), dim)))

    class DiT:
        def forward(self, hidden_states, past_key_values, attn_mask, position_embeds, timestep):
            return hidden_states + timestep

    dit = DiT()
    compile_dit(dit, "reduce-overhead")
    assert compiled == [dict(mode="reduce-overhead", fullgraph=True)]
    cache = [(torch.zeros(1, 8, 500, 4), torch.zeros(1, 8, 500, 4))] * 2
    out = dit.forward(torch.ones(1, 32, 4), cache, torch.ones(1, 1, 32, 532, dtype=torch.bool), None, 2.0)
    assert torch.equal(out, torch.full((1, 32, 4), 3.0))
    assert marked == [((1, 1, 32, 532), 3)] + [((1, 8, 500, 4), 2)] * 4


def test_xr1_joint_space_over_the_openpi_transport(xr1_runtime):
    from robot_policy_suite.serve.openpi_joint import IMAGE_KEYS, JointPolicy
    runtime = xr1_runtime("joint_rel")
    state = np.linspace(-.5, .5, 14).astype(np.float32)
    obs = {"observation/state": state, "prompt": PROMPT, "step": 0,
           **{key: np.full((224, 224, 3), 9, np.uint8) for key in IMAGE_KEYS.values()}}
    actions = JointPolicy(runtime).infer(obs)["actions"]
    (sample,) = FakeXR1.samples
    assert sample["images"]["ego"].shape == (1, 72, 96, 3) and sample["state"].shape == (14,)
    assert actions.shape == (30, 26)
    np.testing.assert_allclose(actions[:, 14:20], np.broadcast_to(state[0:6] + [0, 0, 0, .01, 0, 0], (30, 6)), atol=1e-6)


def observation(sequence=10, width=32, **extra):
    """A controller SDK observation in the end-effector convention."""
    from robot_policy_suite.client.conventions import EEF
    proprio = {}
    for side in ("left", "right"):
        proprio.update({f"{side}_ee_pos": np.array([.1, .2, .3], np.float32),
                        f"{side}_ee_aa": np.array([0, 0, .4], np.float32),
                        f"{side}_gripper_pos": np.array([.4], np.float32)})
    return dict(sequence=sequence, task="pick_anything", prompt=PROMPT, convention=EEF, distortion_mode="none",
                state=proprio, images={c: np.full((24, width, 3), 128, np.uint8) for c in CAMERAS}, **extra), proprio


def test_xr1_end_effector_space_over_zmq_at_the_recorded_size(xr1_runtime):
    from robot_policy_suite.serve.zmq_server import RuntimePolicy
    policy = RuntimePolicy(xr1_runtime("ee_rel"))
    policy.reset("s")
    obs, proprio = observation()
    plan = policy.predict(obs, "s")["actions"]
    (sample,) = FakeXR1.samples
    assert sample["images"]["wrist_left"].shape == (1, 72, 96, 3) and sample["state"].shape == (20,)
    for side in ("left", "right"):
        np.testing.assert_allclose(plan[f"{side}_ee_pos"], np.broadcast_to(proprio[f"{side}_ee_pos"], (30, 3)), atol=1e-6)
        np.testing.assert_allclose(Rotation.from_rotvec(plan[f"{side}_ee_aa"]).as_rotvec(),
                                   np.broadcast_to(proprio[f"{side}_ee_aa"], (30, 3)), atol=1e-5)


def test_open_loop_evaluation_predicts_through_the_serving_runtime(tmp_path, monkeypatch):
    from robot_policy_suite.data.manifest import create
    from robot_policy_suite.evaluation import open_loop
    from robot_policy_suite.serve import runtime as runtime_module
    n = 12
    video = tmp_path / "camera.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30, (32, 32))
    for i in range(n):
        writer.write(np.full((32, 32, 3), i * 10, np.uint8))
    writer.release()
    ep = dict(num_frames=n, actions={}, proprios={}, observations={c: [dict(path=str(video), start=0, end=n, fps=30)]
                                                                for c in CAMERAS})
    for group, offset in (("proprios", 0), ("actions", .01)):
        for side in ("left", "right"):
            ep[group][f"{side}_arm_joint"] = [[i * .02 + offset] * 6 for i in range(n)]
            ep[group][f"{side}_gripper_pos"] = [[.5]] * n
            ep[group][f"{side}_ee_pos"] = [[.1, .2, .3]] * n
            ep[group][f"{side}_ee_rotm"] = [np.eye(3).reshape(9).tolist()] * n
    (tmp_path / "source").mkdir()
    write_json(tmp_path / "source/ep.json", ep)
    cfg = dict(task="pick_anything", prompt=PROMPT, data=dict(
        roots=[str(tmp_path / "source")], action_schema="joint_rel", fps=30, cameras=list(CAMERAS),
        compile_arrays=True))
    create(cfg, tmp_path / "manifest.json", 4)
    seen = []

    class FakeRuntime(Runtime):
        def __init__(self, checkpoint, device, pretrained=None, experiment_dir=None, relocate=None):
            assert experiment_dir == str(tmp_path / "run")
            self.cfg = dict(cfg, policy=dict(name="fake", horizon=4, execution_horizon=3, n_obs_steps=1))
            self.checkpoint = tmp_path / "run"

        image_size = (8, 12)

        def warm_up(self):
            return None  # A CPU model without its own warm-up, as Runtime.warm_up returns.

        def sample(self, states, images, prompt):
            return runtime_module.serving_sample(self.cfg, states, images, prompt)

        def predict(self, sample):
            seen.append(sample)
            return np.zeros((3, 14), np.float32)  # joint_rel zeros: hold the measured joints.
    monkeypatch.setattr(runtime_module, "Runtime", FakeRuntime)
    (tmp_path / "run").mkdir()
    monkeypatch.setattr(sys, "argv", ["eval", "--checkpoint", str(tmp_path / "run"), "--experiment-dir",
                                      str(tmp_path / "run"), "--manifest", str(tmp_path / "manifest.json"),
                                      "--output", str(tmp_path / "out"), "--stride", "4"])
    open_loop.main(sys.argv[1:])
    summary = json.loads((tmp_path / "out/summary.json").read_text())
    assert summary["policy"] == "fake" and summary["anchors"] == len(seen) == 3
    assert seen[0]["images"]["ego"].shape == (1, 8, 12, 3) and seen[0]["state"].shape == (14,)
    assert set(seen[0]) == {"state", "states", "images", "prompt", "action"}
    assert summary["policy/right/joint_rad"] == pytest.approx(summary["hold/right/joint_rad"])


def test_xr1_async_openpi_plan_starts_with_the_committed_steps(xr1_runtime):
    from robot_policy_suite.serve.openpi_joint import IMAGE_KEYS, JointPolicy
    runtime = xr1_runtime("joint_rel")
    policy = JointPolicy(runtime)
    images = {key: np.full((224, 224, 3), 9, np.uint8) for key in IMAGE_KEYS.values()}
    state = np.linspace(-.5, .5, 14).astype(np.float32)
    def observe(state, step, executed, reset=False):
        obs = {"observation/state": state, "prompt": PROMPT, "step": step, **images, "rtc_enabled": True,
               "reset_rtc": reset, "executed_steps": executed, "inference_delay": 8}
        return obs
    first = policy.infer(observe(state, 0, 0, reset=True))
    moved = state + .002
    assert list(first) == ["actions", "server_timing"]
    second = policy.infer(observe(moved, 4, 4))
    assert FakeXR1.prefixes[0] is None
    targets = spaces.decode("joint_rel", state, np.tile(np.eye(14, dtype=np.float32)[3] * .01, (30, 1)))
    expected = spaces.encode("joint_rel", moved, targets[4:10])
    np.testing.assert_allclose(FakeXR1.prefixes[1], expected, atol=1e-6)
    # The new plan replays the six committed targets, then continues from the new state.
    np.testing.assert_allclose(second["actions"][:6], first["actions"][4:10], atol=1e-6)
    rest = np.broadcast_to(moved[0:6] + [0, 0, 0, .01, 0, 0], (24, 6))
    np.testing.assert_allclose(second["actions"][6:, 14:20], rest, atol=1e-6)
    policy.infer(observe(moved, 9, 0, reset=True))
    assert FakeXR1.prefixes[2] is None


def test_xr1_async_zmq_plan_starts_with_the_committed_steps(xr1_runtime, monkeypatch):
    from robot_policy_suite.serve.zmq_server import RuntimePolicy
    monkeypatch.setattr(FakeXR1, "drift", .001)
    policy = RuntimePolicy(xr1_runtime("ee_rel"))
    policy.reset("s")
    first = policy.predict(observation()[0], "s")
    assert first["committed_prefix"] == 0
    second = policy.predict(observation(13, committed_prefix=dict(offset=3, length=4))[0], "s")
    assert second["committed_prefix"] == 4 and FakeXR1.prefixes[1].shape == (4, 20)
    plans = [reply["actions"] for reply in (first, second)]
    np.testing.assert_allclose(plans[1]["left_ee_pos"][:4], plans[0]["left_ee_pos"][3:7], atol=1e-6)
    np.testing.assert_allclose(plans[0]["left_ee_pos"][:, 0], .1 + .001 * np.arange(30), atol=1e-6)


def test_compiled_methods_mark_the_prompt_dimension_dynamic(monkeypatch):
    import torch

    from robot_policy_suite.serve import acceleration
    marked, calls = [], []
    monkeypatch.setattr(torch, "compile", lambda fn, mode=None, **options: fn)
    monkeypatch.setattr(torch._dynamo, "mark_dynamic", lambda tensor, dim: marked.append((tuple(tensor.shape), dim)))

    class DiT:
        def forward(self, hidden_states, encoder_hidden_states=None, image_mask=None):
            calls.append(encoder_hidden_states.shape[1])
            return hidden_states
    dit = DiT()
    methods = []
    with acceleration.track_compiled_methods(methods):
        acceleration.compile_method(dit, "forward", "reduce-overhead",
                                    dynamic={"encoder_hidden_states": 1, "image_mask": 1})
    dit.forward(torch.zeros(1, 4), encoder_hidden_states=torch.zeros(1, 7, 2))
    assert marked == [((1, 7, 2), 1)] and calls == [7]  # Absent or non-tensor arguments are left alone.
    assert acceleration.restore(methods) == 1 and "forward" not in vars(dit)
    marked.clear()
    with acceleration.track_compiled_methods(methods):
        acceleration.compile_method(dit, "forward", "reduce-overhead", dynamic={1: 1})  # A positional argument.
    dit.forward(torch.zeros(1, 4), torch.zeros(1, 5, 2))
    assert marked == [((1, 5, 2), 1)]
    acceleration.restore(methods)



def test_upstream_runtime_rejects_pretrained_before_loading_checkpoint(tmp_path):
    experiment(tmp_path, "xr1", "joint_rel")
    with pytest.raises(ValueError, match="Remove --pretrained.*OpenVLA"):
        Runtime(tmp_path / "unused.ckpt", "cpu", pretrained="unused", experiment_dir=tmp_path)


@pytest.mark.parametrize("waist", [None, .25])
def test_xr1_handles_robots_with_and_without_a_lift(xr1_runtime, waist, monkeypatch):
    from robot_policy_suite.data.xr1 import SCHEMA, WAIST
    from robot_policy_suite.serve.zmq_server import RuntimePolicy

    runtime = xr1_runtime(SCHEMA)
    states = []

    def predict(sample, prefix=None):
        states.append(sample["state"])
        return np.zeros((runtime.execution_horizon, 14), np.float32)

    monkeypatch.setattr(runtime, "predict", predict)
    policy = RuntimePolicy(runtime)
    policy.reset("s")
    obs, _ = observation()
    for side in ("left", "right"):
        obs["state"][f"{side}_arm_joint"] = np.arange(6, dtype=np.float32)
    if waist is not None:
        obs["state"]["waist_pos"] = np.array([waist], np.float32)
    policy.predict(obs, "s")
    assert states[0][WAIST] == (0 if waist is None else waist)
