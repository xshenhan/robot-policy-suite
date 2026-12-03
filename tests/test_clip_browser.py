"""The clip browser's index, training overlay, media serving and thumbnail cache."""

import json
import os
from http import HTTPStatus
from io import BytesIO
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import pytest

BROWSER = run_path(str(Path(__file__).resolve().parents[1] / "tools/clip_browser/serve.py"))
Library = BROWSER["Library"]
Handler = BROWSER["Handler"]


def write_json(path, data):
    """Write `data` as JSON to `path`, creating parent folders."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def test_invalid_clip_fields_use_the_per_file_error_path(tmp_path):
    write_json(tmp_path / "valid.json", dict(observations={}, num_frames=10))
    write_json(tmp_path / "malformed.json", dict(observations={}, num_frames="invalid"))
    library = Library(tmp_path, [], None, tmp_path / "cache", 1, "Clips")
    library.scan()
    payload = json.loads(library.payload)
    assert [clip["name"] for clip in payload["clips"]] == ["valid"]
    assert payload["error_count"] == 1
    assert payload["errors"][0]["file"] == "malformed.json"
    assert "invalid" in payload["errors"][0]["error"]


def test_overlay_prefers_relative_paths_and_only_matches_unique_stems(tmp_path):
    """Overlay keys match clips by relative path first, and by stem only when the stem is unique."""
    for rel in ("a/shared.json", "b/shared.json", "a/unique.json", "b/also_unique.json"):
        write_json(tmp_path / rel, dict(observations={}, num_frames=10))
    overlay = tmp_path / "overlay.json"
    write_json(overlay, {"clips": {
        "a/shared.json": {"kept": [[1, 3]]},
        "shared": {"kept": [[0, 10]]},
        "missing.json": {},
        "typo": {},
        "unique": {"kept": [[2, 5]]},
        "b/also_unique.json": {"kept": [[1, 5]]},
        "also_unique": {"kept": [[0, 10]]},
    }})
    library = Library(tmp_path, [], overlay, tmp_path / "cache", 1, "Clips")
    library.scan()
    # The stem "shared" is ambiguous and matches nothing; a path key wins over a stem key for the same clip.
    assert {clip["json"]: clip["training"]["kept_frames"] for clip in library.clips.values()} == {
        "a/shared.json": 2, "b/shared.json": 0, "a/unique.json": 3, "b/also_unique.json": 4,
    }


@pytest.mark.parametrize("missing", [False, True])
def test_media_uses_open_handle_and_reports_missing_indexed_video(tmp_path, missing):
    """A range request is served from the handle opened for it even if the file is then deleted; a video
    already missing returns 404 with a hint to rescan."""
    write_json(tmp_path / "clip.json", dict(observations={"ego": {"path": "video.mp4", "fps": 24}}, num_frames=10))
    video = tmp_path / "video.mp4"
    video.write_bytes(b"video")
    library = Library(tmp_path, [], None, tmp_path / "cache", 1, "Clips")
    library.scan()
    handler = Handler.__new__(Handler)
    handler.library = library
    handler.command = "GET"
    handler.headers = {"Range": "bytes=1-2"}
    handler.wfile = BytesIO()
    statuses = []
    handler.send_response = statuses.append
    handler.send_header = lambda name, value: None
    if missing:
        video.unlink()
        handler.end_headers = lambda: None
    else:
        handler.end_headers = video.unlink  # Delete the file once the headers are out.
    handler.send_media("clip.json", "ego")
    if missing:
        assert statuses == [HTTPStatus.NOT_FOUND]
        assert "rescan" in json.loads(handler.wfile.getvalue())["error"]
    else:
        assert statuses == [HTTPStatus.PARTIAL_CONTENT]
        assert handler.wfile.getvalue() == b"id"


def test_static_asset_read_failure_returns_not_found(monkeypatch):
    def fail_read(path):
        raise FileNotFoundError(path)

    monkeypatch.setattr(Path, "read_bytes", fail_read)
    errors = []
    handler = Handler.__new__(Handler)
    handler.fail = lambda status, message: errors.append((status, message))
    handler.send_static("index.html")
    assert errors == [(HTTPStatus.NOT_FOUND, "static file cannot be read")]


@pytest.mark.parametrize("change", ["path", "name", "start", "end", "fps", "mtime", "size"])
def test_thumbnail_cache_tracks_source_and_frame_selection(tmp_path, monkeypatch, change):
    """A cached thumbnail is reused until the source file or the selected frame changes."""
    source = tmp_path / "video.mp4"
    source.write_bytes(b"video")
    stat = source.stat()
    library = Library(tmp_path, [], None, tmp_path / "cache", 1, "Clips")
    library.ffmpeg = "ffmpeg"
    camera = dict(name="ego", start=0, end=20, fps=30)
    library.clips["clip"] = {"cameras": [camera]}
    media = {"ego": source}
    library.files["clip"] = {"media": media}
    calls = []

    # Each ffmpeg call returns its call number, so a cache hit returns the earlier bytes.
    def fake_ffmpeg(argv, **kwargs):
        calls.append(argv)
        return SimpleNamespace(returncode=0, stdout=str(len(calls)).encode())

    monkeypatch.setattr("subprocess.run", fake_ffmpeg)
    assert library.thumbnail("clip") == library.thumbnail("clip") == b"1"
    if change == "path":
        other = tmp_path / "other.mp4"
        other.write_bytes(source.read_bytes())
        os.utime(other, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        media["ego"] = other
    elif change == "mtime":
        os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    elif change == "size":
        source.write_bytes(b"longer video")
        os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    elif change == "name":
        camera["name"] = "left"
        media["left"] = source
    else:
        camera[change] += 1
    assert library.thumbnail("clip") == library.thumbnail("clip") == b"2"


def test_clip_id_survives_adding_an_earlier_duplicate_stem(tmp_path):
    clip = dict(observations={}, num_frames=10)
    write_json(tmp_path / "z/shared.json", clip)
    library = Library(tmp_path, [], None, tmp_path / "cache", 1, "Clips")
    library.scan()
    clip_id = next(iter(library.clips))
    write_json(tmp_path / "a/shared.json", clip)
    library.scan()
    assert library.clips[clip_id]["json"] == "z/shared.json"
    assert {c["id"] for c in library.clips.values()} == {"a/shared.json", "z/shared.json"}


@pytest.mark.parametrize("prefix", ["/old", "/old/"])
def test_media_remap_joins_path_components(tmp_path, prefix):
    """A remap of /old applies to /old/clip.mp4 but not to /older/clip.mp4."""
    target = tmp_path / "new"
    target.mkdir()
    video = target / "clip.mp4"
    video.touch()
    # A decoy found only if "/old" were stripped from "/older/clip.mp4" as a string prefix and the rest
    # joined to the target.
    (target / "er" / "clip.mp4").parent.mkdir()
    (target / "er" / "clip.mp4").touch()
    library = Library(tmp_path, [(prefix, str(target))], None, tmp_path / "cache", 1, "Clips")
    assert library.resolve("/old/clip.mp4") == video
    assert library.resolve("/older/clip.mp4") is None


def test_overlay_merges_overlaps_before_counting_and_display(tmp_path):
    write_json(tmp_path / "clip.json", dict(observations={}, num_frames=12))
    overlay = tmp_path / "overlay.json"
    write_json(overlay, {"clips": {"clip": {"kept": [[4, 8], [2, 6], [3, 4], [10, 12]]}}})
    library = Library(tmp_path, [], overlay, tmp_path / "cache", 1, "Clips")
    library.scan()
    # The ranges merge into [2, 8) and [10, 12): 6 + 2 = 8 frames.
    assert library.clips["clip.json"]["training"] == {
        "selected": True, "kept": [[2, 8], [10, 12]], "kept_frames": 8,
    }


@pytest.mark.parametrize(("dagger", "label"), [
    ("src_infer", "policy"), ("src_teleop", "teleop"), (None, "unlabeled"),
])
def test_overlay_payload_reports_kept_frames_for_every_label(tmp_path, dagger, label):
    for name in ("kept", "empty", "missing"):
        write_json(tmp_path / f"{name}.json", dict(observations={}, num_frames=12, meta={"dagger": dagger}))
    overlay = tmp_path / "overlay.json"
    write_json(overlay, {"clips": {"kept.json": {"kept": [[2, 8]]}, "empty.json": {"selected": True, "kept": []}}})
    library = Library(tmp_path, [], overlay, tmp_path / "cache", 1, "Clips")
    library.scan()

    clips = {clip["name"]: clip for clip in json.loads(library.payload)["clips"]}
    assert {clip["label"] for clip in clips.values()} == {label}
    assert {name: clip["training"] for name, clip in clips.items()} == {
        "kept": {"selected": True, "kept": [[2, 8]], "kept_frames": 6},
        "empty": {"selected": True, "kept": [], "kept_frames": 0},
        "missing": {"selected": False, "kept": [], "kept_frames": 0},
    }


def test_root_must_be_an_existing_directory(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["serve.py", "--root", "missing"])
    main = run_path(str(Path(__file__).resolve().parents[1] / "tools/clip_browser/serve.py"))["main"]
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert str(tmp_path / "missing") in capsys.readouterr().err
    assert not (tmp_path / "missing").exists()


@pytest.mark.parametrize("instruction", [
    "Pick up the book.",
    {"general": {"instruction": ["Pick up the book."]}},
    {"general": [{"conversations": [
        {"from": "human", "value": "Image header.\nGenerate robot actions for the task:\nPick up the book."},
        {"from": "assistant", "value": "Robot actions"},
    ]}]},
])
def test_clip_index_reads_instruction_text(tmp_path, instruction):
    """The instruction is read from a plain string, an instruction list, or the human turn of a conversation."""
    write_json(tmp_path / "demo.json", dict(observations={}, num_frames=10, instruction=instruction))
    library = Library(tmp_path, [], None, tmp_path / "cache", 1, "Clips")
    library.scan()
    assert library.clips["demo.json"]["instruction"] == "Pick up the book."


def test_explicit_missing_overlay_reports_error_and_keeps_clips(tmp_path):
    write_json(tmp_path / "demo.json", dict(observations={}, num_frames=10))
    overlay = tmp_path / "missing.json"
    library = Library(tmp_path, [], overlay, tmp_path / "cache", 1, "Clips")
    library.scan()
    payload = json.loads(library.payload)
    assert str(overlay) in payload["overlay_error"]
    assert payload["overlay"] is None
    assert [clip["training"] for clip in payload["clips"]] == [None]
