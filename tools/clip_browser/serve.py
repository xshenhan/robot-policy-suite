#!/usr/bin/env python3
"""Browse recorded robot clips (RPS episode JSON plus per-camera MP4) in a web page.

The server indexes every clip JSON under --root, serves camera videos with HTTP
range support, and returns per-frame state and command series for plotting.
Absolute media paths inside a clip JSON are looked up under --root (a mirrored
copy of the original tree) or rewritten with --remap OLD=NEW prefixes.

Besides this repository's `src/` tree, only the Python standard library is
required. An optional ffmpeg on PATH enables grid thumbnails.

Usage:

    python tools/clip_browser/serve.py --root /data/clips [--remap /old=/new] [--port 8770]
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

# Running this script directly from a checkout needs no installed RPS package.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from robot_policy_suite.data.instructions import episode_instruction

STATIC_DIR = Path(__file__).resolve().parent / 'static'
STATIC_TYPES = {
    '.html': 'text/html; charset=utf-8',
    '.js': 'text/javascript; charset=utf-8',
    '.css': 'text/css; charset=utf-8',
    '.svg': 'image/svg+xml',
}
INDEX_VERSION = 7  # Bump when the index record format changes; older caches are rebuilt.
LABELS = {'src_teleop': 'teleop', 'src_infer': 'policy'}
# Clip file stems end in `_<index>` after the recording session name.
CLIP_NAME = re.compile(r'^(?P<session>.+)_(?P<index>\d+)$')
SESSION_TIME = re.compile(r'(\d{4}-\d{2}-\d{2})[_ T](\d{2})[_:](\d{2})[_:](\d{2})')
ARMS = ('left', 'right')
CAMERA_ORDER = ('ego', 'head', 'wrist_left', 'wrist_right')
CHUNK = 256 * 1024  # Bytes per write when streaming video.


def clip_instruction(instruction):
    """Return a clip's instruction text, or an empty string when it has none.

    Args:
        instruction: Plain text, the rosbag converter's instruction mapping, or an XR1 conversation.
    """
    if isinstance(instruction, str):
        return instruction.strip()
    try:
        text = episode_instruction({"instruction": instruction})
    except (AttributeError, KeyError, TypeError, ValueError):
        return ''
    return text.strip() if isinstance(text, str) else ''


def path_length(rows):
    """Return the length of the path through the XYZ positions in `rows`, rounded to four decimals."""
    if not rows:
        return 0.0
    total = 0.0
    for previous, current in zip(rows, rows[1:], strict=False):
        total += math.dist(previous[:3], current[:3])
    return round(total, 4)


def camera_rank(name):
    """Sort key that lists the known cameras first, in `CAMERA_ORDER`, and the rest by name."""
    return (CAMERA_ORDER.index(name) if name in CAMERA_ORDER else len(CAMERA_ORDER), name)


def summarize_clip(path):
    """Read one clip JSON and return its index record.

    Returns:
        The record, None if the file is not a clip, or `{'error': message}` if it cannot be read.
    """
    try:
        with open(path, 'rb') as handle:
            data = json.load(handle)
        if not isinstance(data, dict) or 'observations' not in data or 'num_frames' not in data:
            return None
        meta = data.get('meta') or {}
        frames = int(data.get('num_frames') or 0)
        stem = Path(path).stem
        match = CLIP_NAME.match(stem)
        session, index = (match['session'], int(match['index'])) if match else (stem, 0)
        stamp = SESSION_TIME.search(str(data.get('time') or '')) or SESSION_TIME.search(session)
        date = stamp.group(1) if stamp else str(meta.get('date') or '')
        seconds = int(stamp.group(2)) * 3600 + int(stamp.group(3)) * 60 + int(stamp.group(4)) if stamp else None

        cameras = []
        for name, views in (data.get('observations') or {}).items():
            view = views[0] if isinstance(views, list) and views else views
            if not isinstance(view, dict) or not view.get('path'):
                continue
            cameras.append({
                'name': name,
                'path': str(view['path']),
                'start': int(view.get('start') or 0),
                'end': int(view.get('end') or frames),
                'fps': float(view['fps']) if view.get('fps') is not None else None,
            })
        cameras.sort(key=lambda camera: camera_rank(camera['name']))
        proprios = data.get('proprios') or {}
        motion = {arm: path_length(proprios.get(arm + '_ee_pos')) for arm in ARMS}
        dagger = meta.get('dagger')
        return {
            'name': stem,
            'session': session,
            'index': index,
            'date': date,
            'session_start': seconds,
            'label': LABELS.get(str(dagger), 'unlabeled'),
            'dagger': None if dagger is None else str(dagger),
            'task': str(meta.get('task') or ''),
            'instruction': clip_instruction(data.get('instruction')),
            'collector': str(meta.get('collector') or ''),
            'quality': str(meta.get('quality') or ''),
            'accum': meta.get('accumNum'),
            'clip_offset': meta.get('clip_offset'),
            'camera_type': str(meta.get('camera_type') or ''),
            'frames': frames,
            'cameras': cameras,
            'motion': motion,
        }
    except (OSError, ValueError, TypeError, AttributeError, OverflowError) as error:
        return {'error': f'{type(error).__name__}: {error}'}


def rotation_from(reference, rows):
    """Return the geodesic angle in degrees between each flattened rotation matrix and the reference.

    The elementwise product of two flattened matrices equals trace(R0^T R), so
    the result does not depend on row- or column-major flattening.
    """
    angles = []
    for row in rows:
        cosine = (sum(a * b for a, b in zip(reference, row, strict=True)) - 1.0) / 2.0
        angles.append(round(math.degrees(math.acos(max(-1.0, min(1.0, cosine)))), 2))
    return angles


def clip_series(path):
    """Return a clip's per-frame state and command series for plotting.

    Returns:
        `{'state' | 'command': {arm: {'position', 'rotation', 'joints', 'gripper'}}}`; rotation is the angle
        in degrees from the first measured orientation, and missing streams are omitted.
    """
    with open(path, 'rb') as handle:
        data = json.load(handle)
    proprios = data.get('proprios') or {}
    actions = data.get('actions') or {}
    series = {}
    for kind, groups in (('state', proprios), ('command', actions)):
        series[kind] = {}
        for arm in ARMS:
            out = {}
            position = groups.get(arm + '_ee_pos')
            rotation = groups.get(arm + '_ee_rotm')
            joints = groups.get(arm + '_arm_joint')
            gripper = groups.get(arm + '_gripper_pos')
            reference = (proprios.get(arm + '_ee_rotm') or rotation or [None])[0]
            if position:
                out['position'] = [[round(v, 4) for v in row[:3]] for row in position]
            if rotation and reference:
                out['rotation'] = rotation_from(reference, rotation)
            if joints:
                out['joints'] = [[round(v, 4) for v in row] for row in joints]
            if gripper:
                out['gripper'] = [round(row[0] if isinstance(row, list) else row, 4) for row in gripper]
            series[kind][arm] = out
    return series


class Library:
    """The clip index, shared by all request threads.

    Args:
        root: Directory searched for clip JSON files.
        remaps: `(old_prefix, new_prefix)` pairs applied to absolute media paths.
        overlay: Optional JSON file of training-kept frame ranges per clip.
        cache_dir: Directory for the index cache and thumbnails.
        workers: Processes used to index many changed files.
        title: Page title shown by the browser.
    """

    def __init__(self, root, remaps, overlay, cache_dir, workers, title):
        self.root = root
        self.remaps = remaps
        self.overlay_path = overlay
        self.cache_dir = cache_dir
        self.workers = workers
        self.title = title
        self.ffmpeg = shutil.which('ffmpeg')
        self.lock = threading.Lock()
        self.scan_lock = threading.Lock()
        self.clips = {}
        self.files = {}
        self.payload = b'{}'
        self.payload_gzip = gzip.compress(self.payload)
        self.thumb_slots = threading.Semaphore(3)  # At most three ffmpeg processes at a time.

    def resolve(self, original):
        """Return the local file for a media path from a clip, or None if none exists.

        Remapped locations are tried first, then the path mirrored under the root.
        """
        source = Path(original)
        candidates = []
        for prefix, target in self.remaps:
            prefix = Path(prefix)
            if source.is_relative_to(prefix):
                base = Path(target).expanduser()
                candidates.append(base / source.relative_to(prefix))
        candidates.append(self.root / original.lstrip('/'))
        for path in candidates:
            candidate = path.resolve()
            if candidate.is_file():
                return candidate
        return None

    def load_overlay(self):
        """Return the parsed overlay JSON, or None when no overlay is configured."""
        if self.overlay_path is None:
            return None
        with open(self.overlay_path) as handle:
            return json.load(handle)

    def scan(self):
        """Re-index the root, reading only new or changed files, and publish the new index atomically."""
        with self.scan_lock:
            started = time.time()
            cache_file = self.cache_dir / 'index.json'
            try:
                cached = json.loads(cache_file.read_text())
                if cached.get('version') != INDEX_VERSION:
                    cached = {}
            except (OSError, ValueError):
                cached = {}
            entries = cached.get('entries', {})
            paths = []
            for directory, subdirs, names in os.walk(self.root):
                subdirs[:] = [d for d in subdirs if Path(directory, d) != self.cache_dir and not d.startswith('.')]
                for name in names:
                    if name.endswith('.json'):
                        path = Path(directory, name)
                        if path != self.overlay_path:
                            paths.append(path)

            # A file is re-read only when its size or modification time changed.
            fresh, pending = {}, []
            for path in paths:
                rel = path.relative_to(self.root).as_posix()
                try:
                    info = path.stat()
                except OSError:
                    continue
                key = [info.st_size, info.st_mtime_ns]
                entry = entries.get(rel)
                if entry and entry.get('key') == key:
                    fresh[rel] = entry
                else:
                    fresh[rel] = {'key': key, 'clip': None}
                    pending.append(rel)
            if pending:
                print(f'indexing {len(pending)} new or changed JSON files', flush=True)
                full = [str(self.root / rel) for rel in pending]
                if self.workers > 1 and len(full) > 8:
                    with ProcessPoolExecutor(max_workers=self.workers) as pool:
                        results = list(pool.map(summarize_clip, full, chunksize=4))
                else:
                    results = [summarize_clip(path) for path in full]
                for rel, result in zip(pending, results, strict=False):
                    fresh[rel]['clip'] = result
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(json.dumps({'version': INDEX_VERSION, 'entries': fresh}))

            valid = {rel: record for rel, entry in fresh.items()
                     if (record := entry.get('clip')) and 'error' not in record}
            # Overlay entries keyed by a bare stem apply only when that stem is unique.
            stems = Counter(record['name'] for record in valid.values())
            overlay = None
            overlay_error = None
            try:
                overlay = self.load_overlay()
            except (OSError, ValueError) as error:
                overlay_error = str(error)
            training = (overlay or {}).get('clips', {})

            clips, files, errors = {}, {}, []
            for rel, entry in sorted(fresh.items()):
                record = entry.get('clip')
                if not record:
                    continue
                if 'error' in record:
                    errors.append({'file': rel, 'error': record['error']})
                    continue
                record = dict(record)
                record['id'] = rel
                record['json'] = rel
                media = {}
                cameras = []
                for camera in record['cameras']:
                    resolved = self.resolve(camera['path'])
                    if resolved:
                        media[camera['name']] = resolved
                    cameras.append(dict(camera, fps=camera['fps'] or 30.0, available=resolved is not None))
                fps = cameras[0]['fps'] if cameras else 30.0
                record['cameras'] = cameras
                record['fps'] = fps
                record['duration'] = round(record['frames'] / fps, 3)
                overlay_entry = training.get(rel)
                if rel not in training and stems[record['name']] == 1:
                    overlay_entry = training.get(record['name'])
                if overlay is None:
                    record['training'] = None
                elif overlay_entry is None:
                    record['training'] = {'selected': False, 'kept': [], 'kept_frames': 0}
                else:
                    # Merge overlapping ranges before counting kept frames.
                    kept = []
                    for start, end in sorted(overlay_entry.get('kept', [])):
                        if kept and start < kept[-1][1]:
                            kept[-1][1] = max(kept[-1][1], end)
                        else:
                            kept.append([start, end])
                    record['training'] = {
                        'selected': overlay_entry.get('selected', bool(kept)),
                        'kept': kept,
                        'kept_frames': sum(b - a for a, b in kept),
                    }
                clips[rel] = record
                files[rel] = {'json': self.root / rel, 'media': media}

            ordered = sorted(clips.values(), key=lambda c: (c['date'], c['session_start'] or 0, c['session'], c['index']))
            payload = json.dumps({
                'title': self.title,
                'root': str(self.root),
                'scanned_at': time.time(),
                'thumbnails': bool(self.ffmpeg),
                'overlay': None if overlay is None else {
                    'path': str(self.overlay_path),
                    'note': overlay.get('note', ''),
                    'clips': len(training),
                },
                'overlay_error': overlay_error,
                'errors': errors[:200],
                'error_count': len(errors),
                'clips': ordered,
            }, separators=(',', ':')).encode()
            with self.lock:
                self.clips = clips
                self.files = files
                self.payload = payload
                self.payload_gzip = gzip.compress(payload, 6)
            print(f'indexed {len(clips)} clips ({len(errors)} unreadable) in {time.time() - started:.1f}s', flush=True)

    def thumbnail(self, clip_id):
        """Return a JPEG of the first available camera's middle frame, cached on disk, or None."""
        with self.lock:
            clip = self.clips.get(clip_id)
            media = self.files.get(clip_id, {}).get('media', {})
        if not clip or not media or not self.ffmpeg:
            return None
        camera = next((c for c in clip['cameras'] if c['name'] in media), None)
        source = media[camera['name']]
        stat = source.stat()
        # The cache key changes whenever the source file or the selected frame changes.
        key = json.dumps([str(source), camera['name'], camera['start'], camera['end'], camera['fps'],
                          stat.st_mtime_ns, stat.st_size])
        target = self.cache_dir / 'thumbs' / (hashlib.sha256(key.encode()).hexdigest() + '.jpg')
        if target.is_file():
            return target.read_bytes()
        seconds = (camera['start'] + (camera['end'] - camera['start']) * 0.5) / camera['fps']
        with self.thumb_slots:
            # Write to stdout: snap-packaged ffmpeg may not write outside home.
            result = subprocess.run(
                [self.ffmpeg, '-v', 'error', '-ss', f'{seconds:.3f}', '-i', str(source),
                 '-frames:v', '1', '-vf', 'scale=480:-2', '-q:v', '5',
                 '-f', 'image2', '-c:v', 'mjpeg', 'pipe:1'],
                stdin=subprocess.DEVNULL, capture_output=True, timeout=30)
        if result.returncode or not result.stdout:
            return None
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(result.stdout)
        return result.stdout


class Handler(BaseHTTPRequestHandler):
    """Serve the page, its static files, the clip index and series API, thumbnails and videos."""

    library: Library = None
    server_version = 'ClipBrowser/1.0'

    def log_message(self, fmt, *args):
        """Log requests only when CLIP_BROWSER_ACCESS_LOG is set."""
        if os.environ.get('CLIP_BROWSER_ACCESS_LOG'):
            super().log_message(fmt, *args)

    def send_bytes(self, body, content_type, status=HTTPStatus.OK, cache='no-cache', gzipped=False):
        """Send a complete response; the body is omitted for HEAD requests."""
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', cache)
        if gzipped:
            self.send_header('Content-Encoding', 'gzip')
            self.send_header('Vary', 'Accept-Encoding')
        self.end_headers()
        if self.command != 'HEAD':
            self.wfile.write(body)

    def send_json(self, value, status=HTTPStatus.OK):
        """Send `value` as JSON, gzip-compressed when the client accepts it and the body is large."""
        body = json.dumps(value, separators=(',', ':')).encode()
        if 'gzip' in self.headers.get('Accept-Encoding', '') and len(body) > 2048:
            self.send_bytes(gzip.compress(body, 5), 'application/json', status, gzipped=True)
        else:
            self.send_bytes(body, 'application/json', status)

    def fail(self, status, message):
        """Send an error as `{'error': message}`."""
        self.send_json({'error': message}, status)

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        """Route a GET request; disconnected clients are ignored."""
        url_path = urlsplit(self.path).path
        path = unquote(url_path)
        try:
            if path in ('/', '/index.html'):
                return self.send_static('index.html')
            if path.startswith('/static/'):
                return self.send_static(path[len('/static/'):])
            if path == '/api/summary':
                return self.send_summary()
            if path.startswith('/api/clips/'):
                return self.send_clip(path[len('/api/clips/'):])
            if path.startswith('/media/'):
                clip_id, _, camera = url_path[len('/media/'):].rpartition('/')
                return self.send_media(unquote(clip_id), unquote(camera))
            if path.startswith('/thumbs/') and path.endswith('.jpg'):
                return self.send_thumbnail(path[len('/thumbs/'):-4])
            self.fail(HTTPStatus.NOT_FOUND, 'not found')
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self):
        """Handle `POST /api/rescan`, which re-indexes the root before replying."""
        if urlsplit(self.path).path == '/api/rescan':
            self.library.scan()
            return self.send_json({'ok': True})
        self.fail(HTTPStatus.NOT_FOUND, 'not found')

    def send_static(self, name):
        """Send a file from the `static/` folder."""
        target = (STATIC_DIR / name).resolve()
        try:
            body = target.read_bytes()
        except OSError:
            return self.fail(HTTPStatus.NOT_FOUND, 'static file cannot be read')
        self.send_bytes(body, STATIC_TYPES.get(target.suffix, 'application/octet-stream'))

    def send_summary(self):
        """Send the prebuilt clip index, compressed if the client accepts gzip."""
        library = self.library
        with library.lock:
            plain, packed = library.payload, library.payload_gzip
        if 'gzip' in self.headers.get('Accept-Encoding', ''):
            self.send_bytes(packed, 'application/json', gzipped=True)
        else:
            self.send_bytes(plain, 'application/json')

    def send_clip(self, clip_id):
        """Send the state and command series of one clip."""
        with self.library.lock:
            files = self.library.files.get(clip_id)
        if not files:
            return self.fail(HTTPStatus.NOT_FOUND, 'unknown clip')
        try:
            self.send_json({'id': clip_id, 'series': clip_series(files['json'])})
        except (OSError, ValueError) as error:
            self.fail(HTTPStatus.INTERNAL_SERVER_ERROR, f'cannot read clip: {error}')

    def send_thumbnail(self, clip_id):
        """Send a clip's thumbnail, or 404 when none can be made."""
        try:
            body = self.library.thumbnail(clip_id)
        except (OSError, subprocess.SubprocessError):
            body = None
        if not body:
            return self.fail(HTTPStatus.NOT_FOUND, 'no thumbnail')
        self.send_bytes(body, 'image/jpeg')

    def send_media(self, clip_id, camera):
        """Stream one camera's video, honoring a single HTTP byte range.

        The response is served from the handle opened here, so a file replaced or deleted mid-request
        does not corrupt it.
        """
        with self.library.lock:
            source = self.library.files.get(clip_id, {}).get('media', {}).get(camera)
        if not source:
            return self.fail(HTTPStatus.NOT_FOUND, 'video not available')
        try:
            handle = source.open('rb')
        except OSError:
            return self.fail(HTTPStatus.NOT_FOUND, 'video cannot be opened; check the file and rescan the clips')
        with handle:
            try:
                size = os.fstat(handle.fileno()).st_size
            except OSError:
                return self.fail(HTTPStatus.NOT_FOUND, 'video cannot be read; check the file and rescan the clips')
            start, end = 0, size - 1
            status = HTTPStatus.OK
            requested = self.headers.get('Range')
            if requested:
                match = re.fullmatch(r'bytes=(\d*)-(\d*)', requested.strip())
                if not match or (not match.group(1) and not match.group(2)):
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header('Content-Range', f'bytes */{size}')
                    self.end_headers()
                    return
                if match.group(1):
                    start = int(match.group(1))
                    end = min(int(match.group(2)), size - 1) if match.group(2) else size - 1
                else:  # A suffix range: the last N bytes.
                    start = max(0, size - int(match.group(2)))
                if start > end:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header('Content-Range', f'bytes */{size}')
                    self.end_headers()
                    return
                status = HTTPStatus.PARTIAL_CONTENT
            self.send_response(status)
            self.send_header('Content-Type', 'video/mp4')
            self.send_header('Accept-Ranges', 'bytes')
            self.send_header('Content-Length', str(end - start + 1))
            self.send_header('Cache-Control', 'max-age=3600')
            if status == HTTPStatus.PARTIAL_CONTENT:
                self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
            self.end_headers()
            if self.command == 'HEAD':
                return
            handle.seek(start)
            remaining = end - start + 1
            while remaining > 0:
                chunk = handle.read(min(CHUNK, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)


def parse_remap(value):
    """Parse an `OLD=NEW` argument of `--remap` into a `(old, new)` pair."""
    old, separator, new = value.partition('=')
    if not separator or not old or not new:
        raise argparse.ArgumentTypeError('expected OLD_PREFIX=NEW_PREFIX')
    return old, new


def main():
    """Parse the command line, index the root and serve until interrupted."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--root', type=Path, default=os.environ.get('CLIP_BROWSER_ROOT'),
                        help='directory that holds the clip JSON files (and usually a mirrored video tree)')
    parser.add_argument('--remap', type=parse_remap, action='append', default=[],
                        help='rewrite media paths that start with OLD to NEW; repeatable')
    parser.add_argument('--overlay', type=Path, default=os.environ.get('CLIP_BROWSER_OVERLAY'),
                        help='JSON with training-kept frame ranges keyed by root-relative clip JSON path')
    parser.add_argument('--cache-dir', type=Path,
                        help='index and thumbnail cache (default: ROOT/_clip_browser_cache)')
    parser.add_argument('--title', default=os.environ.get('CLIP_BROWSER_TITLE', ''))
    parser.add_argument('--host', default=os.environ.get('CLIP_BROWSER_HOST', '127.0.0.1'))
    parser.add_argument('--port', type=int, default=int(os.environ.get('CLIP_BROWSER_PORT', '8770')))
    parser.add_argument('--workers', type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument('--rescan-seconds', type=float, default=60.0,
                        help='rescan interval for new or changed files; 0 disables')
    args = parser.parse_args()
    if not args.root:
        parser.error('--root (or CLIP_BROWSER_ROOT) is required')
    root = args.root.expanduser().resolve()
    if not root.is_dir():
        parser.error(f'--root must be an existing directory. Check the path: {root}')
    cache_dir = (args.cache_dir or root / '_clip_browser_cache').expanduser().resolve()
    overlay = args.overlay.expanduser().resolve() if args.overlay else None

    library = Library(root, args.remap, overlay, cache_dir, max(1, args.workers), args.title)
    library.scan()
    if args.rescan_seconds > 0:
        def rescan_forever():
            while True:
                time.sleep(args.rescan_seconds)
                try:
                    library.scan()
                except Exception as error:  # Keep serving the last good index.
                    print(f'rescan failed: {error}', file=sys.stderr, flush=True)
        threading.Thread(target=rescan_forever, daemon=True).start()

    Handler.library = library
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    print(f'serving {len(library.clips)} clips from {root} on http://{args.host}:{args.port}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
