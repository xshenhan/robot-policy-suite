"""Check out an upstream from third_party/sources.json at its pinned commit and apply RPS's patches.

    python envs/checkout.py wall /path/to/wall-x

Prints the directory to use as `backends.<method>.repo` in the site YAML. Re-running on an
existing checkout verifies its commit and applies any patch that is still missing.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def git(repo, *args, check=True):
    # Upstream LFS objects (e.g. OpenPI's test assets) are not needed to train or serve.
    env = dict(os.environ, GIT_LFS_SKIP_SMUDGE="1")
    result = subprocess.run(["git", "-C", str(repo), *args], env=env, text=True, capture_output=True)
    if check and result.returncode:
        raise SystemExit(f"git {' '.join(args)} failed in {repo}:\n{result.stderr.strip()}")
    return result


def checkout(name, dest):
    sources = json.loads((ROOT / "third_party/sources.json").read_text())["upstream"]
    if name not in sources or "commit" not in sources[name]:
        pinned = sorted(key for key, value in sources.items() if "commit" in value)
        raise SystemExit(f"No pinned checkout named {name!r}; choose one of {', '.join(pinned)}")
    source, dest = sources[name], Path(dest).expanduser().resolve()
    if not (dest / ".git").exists():
        dest.mkdir(parents=True, exist_ok=True)
        git(dest, "init", "-q")
        git(dest, "remote", "add", "origin", source["url"])
        git(dest, "fetch", "-q", "--depth", "1", "origin", source["commit"])
        git(dest, "checkout", "-q", "FETCH_HEAD")
    head = git(dest, "rev-parse", "HEAD").stdout.strip()
    if head != source["commit"]:
        raise SystemExit(f"{dest} is at {head}, expected {source['commit']}; use a new directory")
    for patch in source.get("patches", []):
        path = ROOT / patch
        if git(dest, "apply", "--reverse", "--check", str(path), check=False).returncode == 0:
            continue  # Already applied.
        git(dest, "apply", str(path))
    return dest / source.get("subdir", "")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    print(checkout(*sys.argv[1:]))
