"""`third_party/sources.json`, the `envs/` locks, the setup script and the Docker build agree with each other."""
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SOURCES = json.loads((ROOT / "third_party/sources.json").read_text())
SETUP = (ROOT / "envs/setup.sh").read_text()


def setup_envs():
    """Return the environment names accepted by `envs/setup.sh`."""
    labels = re.search(r'^case "\$ENV" in (\S+)\) ;;', SETUP, re.M).group(1)
    return set(labels.split("|"))


def test_every_source_is_public_and_pinned():
    """Every source URL is on GitHub and every commit is a full 40-character hash."""
    for section in ("vendored", "upstream"):
        for name, source in SOURCES[section].items():
            if "url" in source:
                assert source["url"].startswith("https://github.com/"), name
            if "commit" in source:
                assert re.fullmatch(r"[0-9a-f]{40}", source["commit"]), name
    assert set(SOURCES) == {"vendored", "upstream", "weights", "not_public"}


def test_vendored_sources_and_patches_exist():
    for name, source in SOURCES["vendored"].items():
        path = ROOT / source.get("path", source.get("destination", ""))
        assert path.exists(), name
    act = ROOT / SOURCES["vendored"]["re3sim_act"]["path"] / "re3sim_act"
    for file in SOURCES["vendored"]["re3sim_act"]["files"]:
        relative = file.removeprefix("policies/act_plus_plus/detr/")
        assert (act / relative).is_file(), file
    for name, source in SOURCES["upstream"].items():
        for patch in source.get("patches", []):
            assert (ROOT / patch).is_file(), name


def test_every_environment_has_a_lock_and_a_setup_case():
    envs = setup_envs()
    assert envs == {"act", "openvla", "lerobot", "openpi", "groot", "wall", "lingbot", "xr1", "xr1-serve"}
    assert {source["env"] for source in SOURCES["upstream"].values()} <= envs
    for env in envs:
        assert (ROOT / f"envs/{env}.txt").is_file(), env
    for name, source in SOURCES["upstream"].items():
        if "commit" in source and source["env"] == name:  # Checked out by setup.sh.
            assert f"checkout {name})" in SETUP, name
    for compiled in (ROOT / "envs").glob("*.in"):
        assert compiled.with_suffix(".txt").is_file(), compiled.name


def test_locks_pin_every_distribution():
    """Every lock line pins an exact version or a git commit."""
    pinned = re.compile(r"[A-Za-z0-9_.\[\],-]+==[^\s;]+|[A-Za-z0-9_.-]+ @ git\+https://\S+@[0-9a-f]{40}")
    for lock in (ROOT / "envs").glob("*.txt"):
        for line in lock.read_text().splitlines():
            line = line.split(" #")[0].strip()
            if line and not line.startswith("#"):
                assert pinned.fullmatch(line), f"{lock.name}: {line}"


def test_environment_locks_match_sources_metadata():
    upstream = SOURCES["upstream"]
    assert upstream["transformers_oft"]["commit"] in (ROOT / "envs/openvla.txt").read_text()
    assert f"lerobot=={upstream['lerobot']['version']}" in (ROOT / "envs/lerobot.txt").read_text()


def test_every_lock_pins_the_server_transports():
    for env in setup_envs():
        lock = ROOT / f"envs/{env}.txt"
        for package in ("pyzmq", "websockets"):
            pin = re.search(rf"^{package}==\S+", lock.read_text(), re.M)
            assert pin, f"{lock.name}: missing {package}"
            inputs = lock.with_suffix(".in")
            if inputs.exists():
                assert pin.group() in inputs.read_text().splitlines()


@pytest.mark.parametrize("name", ["lerobot", "groot", "xr1"])
def test_setup_prints_zmq_for_generic_serving(tmp_path, name):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # Stub `uv` and `python3` so the script skips installation and checkout, then check its final output.
    for executable, script in {
        "uv": """if [ "$1" = venv ]; then
    mkdir -p "$5/bin"
    printf '#!/bin/sh\nexit 0\n' > "$5/bin/python"
    chmod +x "$5/bin/python"
fi
""",
        "python3": f'if [ "$1" = -c ]; then exec {shlex.quote(sys.executable)} "$@"; fi\nprintf "%s\\n" "$3"\n',
    }.items():
        path = bin_dir / executable
        path.write_text("#!/bin/sh\n" + script)
        path.chmod(0o755)
    # An install path full of shell metacharacters checks that every printed command is quoted.
    install = tmp_path / """install: # "robot's" $data \\ path"""
    result = subprocess.run(
        ["bash", str(ROOT / "envs/setup.sh"), name, str(install)],
        env={**os.environ, "PATH": str(bin_dir) + os.pathsep + os.environ["PATH"]},
        check=True, capture_output=True, text=True,
    )
    lines = result.stdout.splitlines()
    activation = next(line for line in lines if line.startswith(f"Built {name} "))
    assert shlex.split(activation.split("Activate it with: ", 1)[1]) == [
        "source", str(install / "venv/bin/activate"),
    ]
    if name != "lerobot":
        snippet = result.stdout.split("Site YAML for rps train --site:\n", 1)[1].split("Serve with:", 1)[0]
        assert 'repo: "' in snippet and 'python: "' in snippet
        assert yaml.safe_load(snippet)["backends"][name] == {
            "repo": str(install / "src" / name), "python": str(install / "venv/bin/python"),
        }
    commands = [line for line in lines if line.startswith("Serve with:")]
    assert len(commands) == 1 and "--transport zmq" in commands[0]
    if name == "xr1":
        assert commands == ["Serve with: rps serve --checkpoint CHECKPOINT --transport zmq"]
        assert "rps serve --site" not in result.stdout


def test_docker_excludes_local_files_and_copies_selected_sources():
    """The Docker context ignores everything git ignores, and the Dockerfile never copies the whole tree."""
    ignored = set((ROOT / ".dockerignore").read_text().splitlines())
    local = {line for line in (ROOT / ".gitignore").read_text().splitlines()
             if line and not line.startswith("#")}
    assert all(pattern in ignored or f"**/{pattern}" in ignored for pattern in local)
    dockerfile = (ROOT / "envs/Dockerfile").read_text()
    assert not re.search(r"^COPY\s+\.\s", dockerfile, re.M)
