"""Edge cases of data preparation: short episodes, XR1 parity, malformed excluded files, tiny quantile spans."""

import json
import re
from copy import deepcopy

import numpy as np
import pytest

from robot_policy_suite.config import write_json
from robot_policy_suite.data import prepared, xr1
from robot_policy_suite.data.manifest import create
from robot_policy_suite.data.normalize import MIN_SPAN, Normalizer


@pytest.mark.parametrize("method", ["wall", "lingbot", "groot"])
def test_upstream_preparation_keeps_short_episodes(episode, tmp_path, method):
    """Upstream trainers keep episodes shorter than the horizon, while `data.min_frames` still applies."""
    ep, path, cfg = episode
    # Both episodes are shorter than the 40-step horizon; only the 11-frame one is below min_frames.
    cfg["policy"] = dict(name=method, horizon=40)
    shorter = deepcopy(ep)
    shorter["num_frames"] = 11
    for group in ("actions", "proprios"):
        shorter[group] = {key: values[:11] for key, values in ep[group].items()}
    for views in shorter["observations"].values():
        views[0]["end"] -= 1
    write_json(path.with_name("shorter.json"), shorter)
    cfg["data"].update(min_frames=12, tail_policy="complete")
    output = tmp_path / "prepared"
    prepared.prepare_rps(cfg, output, statistics=False, max_samples=4)
    manifest = json.loads((output / "manifest.json").read_text())
    assert [row["num_frames"] for row in manifest["episodes"]] == [12]



@pytest.fixture
def compiled_xr1(tmp_path):
    """A manifest with one compiled, all-zero 30-frame XR1 episode: (manifest path, array path)."""
    annotation = tmp_path / "episode.json"
    write_json(annotation, dict(num_frames=30, actions={}, proprios={}))
    array = tmp_path / "array.npy"
    np.save(array, np.zeros((30, 112), dtype=np.float32))
    manifest = tmp_path / "manifest.json"
    write_json(manifest, dict(action_schema=xr1.SCHEMA, cameras=[], episodes=[
        dict(path=str(annotation), num_frames=30,
             array_path=str(array)),
    ]))
    return manifest, array


@pytest.mark.parametrize(("field", "location"), [
    ("action", "window starting at frame 0"),
    ("state", "at frame 0"),
])
def test_xr1_parity_rejects_nonfinite_differences(compiled_xr1, tmp_path, monkeypatch, field, location):
    """A NaN in the reference tool's action or state output fails the parity check with the episode and frame."""
    from robot_policy_suite.data import prepare_aligned

    manifest, _ = compiled_xr1
    horizon = prepare_aligned.HORIZON
    # A stand-in for the reference implementation whose action or state output is NaN.
    tool = tmp_path / prepare_aligned.TOOL
    tool.parent.mkdir()
    action_value = 'float("nan")' if field == "action" else "0."
    state_value = 'float("nan")' if field == "state" else "0."
    tool.write_text(
        "import numpy as np\n"
        f"def make_action(ep, frame, horizon): return np.full((horizon, 15), {action_value})\n"
        f"def make_state(ep, frame): return np.full(60, {state_value})\n"
    )
    monkeypatch.setattr(xr1, "complete_chunks", lambda array, horizon: np.zeros((1, horizon, xr1.ACTION_DIM)))
    reference_path = tmp_path / "reference.json"
    state = dict(q01=[0.] * 60, q99=[0.] * 60)
    write_json(reference_path, dict(mean=[[0.] * 15] * horizon, std=[[0.] * 15] * horizon, **state))
    stats = dict(normalization_anchors=1, state=state,
                 action=dict(mean=[[0.] * 14] * horizon, std=[[0.] * 14] * horizon))
    reference = dict(code=str(tmp_path), normalize=str(reference_path), action_windows=1)
    with pytest.raises(ValueError, match=rf"episode\.json.*non-finite XR1 {field} difference.*{location}"):
        prepare_aligned.reference_parity(manifest, stats, reference)


@pytest.mark.parametrize("exclude", ["file", "date"])
def test_manifest_skips_excluded_malformed_annotation(episode, tmp_path, exclude):
    """An unparseable annotation excluded by file list or date folder is never read; otherwise the error
    names the file."""
    _, path, cfg = episode
    bad = path.parent / "excluded-date" / "bad.json"
    bad.parent.mkdir()
    bad.write_text("{")
    if exclude == "file":
        listing = tmp_path / "holdout.txt"
        listing.write_text(f"{bad}\n")
        setting, value = "exclude_files", [str(listing)]
    else:
        setting, value = "exclude_dates", ["excluded-date"]
    cfg["data"][setting] = value
    manifest = create(cfg, tmp_path / "manifest.json", 4)
    assert [row["path"] for row in manifest["episodes"]] == [str(path)]
    del cfg["data"][setting]
    with pytest.raises(ValueError, match=rf"Cannot parse JSON in {re.escape(str(bad))}.*Fix the file"):
        create(cfg, tmp_path / "manifest.json", 4)


@pytest.mark.parametrize("field", ["action", "state"])
def test_inverse_quantile_normalization_bounds_subfloor_spans(tmp_path, field):
    """With q99 - q01 below MIN_SPAN, inverse normalization still stays within [q01, q99]."""
    path = tmp_path / "normalize.json"
    high = MIN_SPAN / 2
    write_json(path, dict(action_schema="ee6d20_anchor", clip_action=True,
                          **{field: dict(q01=[0.], q99=[high])}))
    restored = Normalizer(path).transform([[-2.], [1.], [2.]], field, inverse=True)
    np.testing.assert_array_equal(restored, np.array([[0.], [high], [high]], dtype=np.float32))


