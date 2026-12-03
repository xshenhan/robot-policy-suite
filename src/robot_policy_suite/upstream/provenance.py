"""Check upstream checkouts against the revisions RPS is written for, before a launch allocates GPUs.

RPS's entry points into upstream trainers (`methods/*/upstream_entry.py`) and its runtimes for
their checkpoints call or replace upstream functions by name, so they are correct only for these
revisions. Launch checks cover OpenPI, GR00T, WALL, LingBot and XR1 training. The supported
commits and patches are pinned in third_party/sources.json.
"""
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]  # RPS source checkout, which holds third_party/.


def verify_checkout(repo, upstream):
    """Check that the git checkout `repo` is at the commit pinned for `upstream` and return it.

    Args:
        repo: Path of the upstream checkout.
        upstream: Key in third_party/sources.json, e.g. "openpi".

    Raises:
        ValueError: If the pin file is missing or the checkout is at another commit.
    """
    repo = Path(repo).resolve()
    sources = ROOT / "third_party/sources.json"
    if not sources.is_file():
        raise ValueError(f"Cannot find upstream metadata at {sources}. Upstream launches need the RPS source "
                         "checkout (third_party/sources.json). Run envs/setup.sh from that checkout.")
    source = json.loads(sources.read_text())["upstream"][upstream]
    expected = source["commit"]
    site_key = "backends.pi0.repo or backends.pi05.repo" if upstream == "openpi" else f"backends.{upstream}.repo"
    setup = (f"From the RPS source checkout, run `python3 envs/checkout.py {upstream} NEW_CHECKOUT_DIR` "
             f"with a new directory, then set {site_key} in the site YAML to the printed path")
    actual = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if actual != expected:
        raise ValueError(f"{upstream} checkout {repo} is at {actual}; RPS supports {expected}. "
                         f"{setup}")
    return actual
