# Clip browser

The clip browser is a local web page for reviewing recorded episodes in the RPS episode format (one JSON file per clip with per-camera MP4 files; see [docs/data.md](../../docs/data.md)). It provides:

- Overview: clip counts by label (policy rollout, human teleop, unlabeled), a grid with thumbnails, a per-session strip that shows the order of policy rollouts and human corrections (DAgger), and a sortable table.
- Clip page: synchronized camera videos, frame stepping, the session context, and end-effector position, rotation, gripper, and joint plots (state solid, command dashed).
- Optional training overlay: frame ranges kept for training, drawn on the timeline and charts.

Only the Python standard library is required; if `ffmpeg` is on the `PATH`, the grid shows thumbnails.
Set the `fps` of each camera in its annotation; the browser assumes 30 FPS when the value is absent.

## Run

Copy the clip JSON files and their videos under one root directory, keeping the absolute media paths named in the JSON files as subdirectories (a file at `/data/videos/a.mp4` goes to `ROOT/data/videos/a.mp4`), or map the paths with `--remap`. Then start the server:

```bash
python3 tools/clip_browser/serve.py --root "$CLIP_ROOT" --port 8770
```

Open `http://127.0.0.1:8770`. The server rescans the root every minute, so clips appear while a copy is still in progress. The server accepts the following options:

| Option | Purpose |
|---|---|
| `--root` | Existing directory with clip JSON files (env `CLIP_BROWSER_ROOT`). |
| `--remap OLD=NEW` | Rewrite media paths whose leading whole path components match `OLD`. Repeatable. |
| `--overlay` | JSON `{"clips": {"session/clip.json": {"selected": true, "kept": [[start, end], ...]}}}`. |
| `--host`, `--port` | Bind address; defaults to `127.0.0.1:8770`. Binding `0.0.0.0` exposes the data to the whole network without a login. |
| `--title` | Text shown under the page title. |

Each camera must have a single video segment. The overlay is keyed by the clip JSON path relative to `--root`.
Each kept range is `[start, end]` with an exclusive end; frames in overlapping ranges are counted once.

Keyboard shortcuts on a clip page: Space plays, the arrow keys step through frames (with Shift, ten at a time), J and K move between clips, L toggles looping, and Esc returns to the overview.
