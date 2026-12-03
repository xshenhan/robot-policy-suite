"""Serving through `RuntimePolicy` with stub models, client image conversion, and asset relocation."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from robot_policy_suite.client.images import raw_rgb
from robot_policy_suite.data import xr1
from robot_policy_suite.serve.runtime import Runtime


def collate(samples, normalizer):
    """Batch samples like the training collators: NCHW images in [0, 1], normalized state and action."""
    return dict(
        images={c: torch.from_numpy(np.stack([s["images"][c] for s in samples]).transpose(0, 1, 4, 2, 3)).float() / 255
                for c in samples[0]["images"]},
        state=torch.from_numpy(normalizer.transform(np.stack([s["states"] for s in samples]), "state")),
        action=torch.from_numpy(normalizer.transform(np.stack([s["action"] for s in samples]), "action")),
        action_mask=torch.from_numpy(np.stack([s.get("action_mask", np.ones_like(s["action"])) for s in samples])),
    )


@pytest.mark.parametrize("family,schema,has_waist", [
    ("act", "ee6d20_anchor", False),
    ("act", "ee6d20_anchor", True),
    ("act", xr1.SCHEMA, True),
    ("groot", "ee6d20_anchor", True),
])
def test_absolute_response(family, schema, has_waist, tmp_path):
    """Each family's relative predictions reach the client as absolute poses, and the request is recorded."""
    class IdentityNorm:
        def transform(self, value, field, inverse=False):
            return value
    # Returns the same relative chunk for every request and checks the batch it receives.
    class FixedPolicy:
        def predict(self, batch):
            assert batch["images"]["ego"].shape == (1, 1, 3, 16, 16)
            if schema == xr1.SCHEMA:
                assert batch["state"].shape == (1, 1, 60)
                assert torch.equal(batch["state"][0, 0, :6], torch.arange(6))
                assert torch.equal(batch["state"][0, 0, 8:14], torch.arange(6))
                result = torch.zeros(1, 2, 14)
                for start in (0, 7):
                    result[..., start:start + 3] = torch.tensor([.01, -.02, .03])
                    result[..., start + 3:start + 6] = torch.tensor([.1, 0, -.2])
                    result[..., start + 6] = .1
                return result
            assert torch.allclose(batch["state"][0, 0, :3], torch.tensor([.1, .2, .3]))
            result = torch.zeros(1, 2, 20)
            for start in (0, 10):
                result[..., start:start + 3] = torch.tensor([.01, -.02, .03])
                result[..., start + 3:start + 9] = torch.tensor([1., 0, 0, 0, 1., 0])
                result[..., start + 9] = .5
            return result
        def predict_sample(self, sample):
            assert sample["prompt"] == "pack banana banana"
            return self.predict(collate([sample], IdentityNorm()))[0].numpy()
    proprio = {}
    if has_waist:
        proprio["waist_pos"] = np.array([.3], np.float32)
    for side in ("left", "right"):
        proprio.update({f"{side}_ee_pos": np.array([.1, .2, .3], np.float32),
                        f"{side}_ee_aa": np.array([0, 0, np.pi / 2], np.float32) if schema == xr1.SCHEMA else np.zeros(3, np.float32),
                        f"{side}_gripper_pos": np.array([.4], np.float32),
                        f"{side}_arm_joint": np.arange(6, dtype=np.float32)})
    # Assemble a runtime by hand instead of loading a checkpoint.
    runtime = Runtime.__new__(Runtime)
    runtime.cfg = dict(task="test", prompt="pack banana banana", data=dict(
        cameras=["ego", "wrist_left", "wrist_right"], image_size=[16, 16], action_schema=schema),
        policy=dict(name=family, horizon=2, n_obs_steps=1))
    runtime.normalizer = IdentityNorm() if family == "act" else None
    runtime.upstream_runtime = family == "groot"
    runtime.device = torch.device("cpu")
    runtime.collate = lambda samples: collate(samples, runtime.normalizer)
    runtime.model = FixedPolicy()
    runtime.worker = ThreadPoolExecutor(max_workers=1)
    from robot_policy_suite.serve.zmq_server import RuntimePolicy
    facade = RuntimePolicy(runtime, record_dir=tmp_path / "rec")
    facade.reset("test-session")
    named = facade.predict(dict(sequence=10, task="test", prompt="pack banana banana",
                                convention="dual_arm_eef_rotvec_v1", distortion_mode=0, state=proprio,
                                images={name: np.full((32, 32, 3), 128, np.uint8)
                                        for name in ("ego", "wrist_left", "wrist_right")}), "test-session")
    plan = named["actions"]
    assert named["sequence"] == 10
    for side in ("left", "right"):
        assert len(plan[f"{side}_ee_pos"]) == 2
        if schema == xr1.SCHEMA:
            # XR1 deltas are in the end-effector frame, here rotated 90 degrees about z.
            np.testing.assert_allclose(plan[f"{side}_ee_pos"], [[.12, .21, .33]] * 2, atol=1e-6)
            expected = (Rotation.from_rotvec(proprio[f"{side}_ee_aa"]) * Rotation.from_rotvec([.1, 0, -.2])).as_matrix()
            np.testing.assert_allclose(Rotation.from_rotvec(plan[f"{side}_ee_aa"]).as_matrix(), [expected] * 2, atol=1e-6)
            np.testing.assert_allclose(plan[f"{side}_gripper_pos"], .5)
        else:
            # Anchor offsets add to the current position directly.
            np.testing.assert_allclose(plan[f"{side}_ee_pos"], [[.11, .18, .33]] * 2, atol=1e-6)
    assert set(plan) == set(facade.describe()["action"]["components"])
    facade.reset("test-session")  # Closes the recorded episode.
    (episode,) = (tmp_path / "rec").glob("*zmq-test-session*/episode_000")
    assert {f.name for f in episode.iterdir()} == {"ego.mp4", "wrist_left.mp4", "wrist_right.mp4", "steps.jsonl"}
    assert len((episode / "steps.jsonl").read_text().splitlines()) == 1


def test_client_keeps_pixels_and_honors_identity_processor():
    class IdentityProcessor:
        def prep(self, frame):
            return frame
    image = np.zeros((480, 640, 3), np.uint8)
    image[..., 0] = 255
    result = raw_rgb(image, IdentityProcessor(), "RGB")
    np.testing.assert_array_equal(result, image)
    assert result.shape == image.shape
    bgr = raw_rgb(image, IdentityProcessor(), "BGR")
    assert bgr[0, 0, 2] == 255


def test_relocate_replaces_only_recorded_asset_paths():
    """Relocation rewrites keys that hold absolute paths and rejects other or missing keys."""
    from robot_policy_suite.serve.runtime import relocate_assets
    cfg = dict(policy=dict(text_encoder="/train/models/clip", horizon=100))
    assert relocate_assets(cfg, {"policy.text_encoder": "/srv/clip"})["policy"]["text_encoder"] == "/srv/clip"
    for key in ("policy.horizon", "policy.missing"):
        with pytest.raises(ValueError, match="absolute paths"):
            relocate_assets(cfg, {key: "/srv/x"})
