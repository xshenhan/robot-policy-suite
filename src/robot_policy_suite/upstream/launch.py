"""Launch plans for upstream trainers and servers, and how they are run.

A plan is a dict with the command's `argv`, `cwd` and `env`, and optionally:
  - `prepare`: a callable that writes what the command reads (code snapshots, generated configs);
  - `before`: commands run first under the file lock `before_lock`, so that nodes sharing one
    output compute shared files (e.g. statistics) one at a time;
  - `distributed_before`: commands every node runs first (e.g. a torchrun job computing statistics).
`launch` prints the plan; only when executing does it run these and replace this process with the
command, so --dry-run writes nothing.
"""
from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path

from robot_policy_suite.config import UNSET_VARIABLE, create_cache_dirs, load, policy_name, require


def site_backend(site, method):
    """Return the site's `backends.<method>` entry after checking that `repo` and `python` are set.

    Raises:
        ValueError: If either is empty or names an unset environment variable.
    """
    key = f"backends.{method}"
    backend = site["backends"][method]
    require(backend.get("repo"), f"{key}.repo")
    require(backend.get("python"), f"{key}.python (use the path printed by envs/setup.sh)")
    return backend


def load_site(path, method):
    """Load the site YAML and resolve the selected backend's relative paths against its directory.

    Values that still contain an unset `${VAR}` placeholder are left as they are, so that `require`
    can name the variable.
    """
    path = Path(path).expanduser().resolve()
    site = load(path)
    backend = site.get("backends", {}).get(method)
    if backend is None:
        return site

    def absolute(value):
        if value is None or value == "":
            return value
        if UNSET_VARIABLE.search(value):
            return value
        return os.path.abspath(path.parent / Path(value).expanduser())

    for key in ("repo", "python", "tmp_dir"):
        if key in backend:
            backend[key] = absolute(backend[key])
    for key in ("library_paths", "pythonpath"):
        if key in backend:
            backend[key] = [absolute(item) for item in backend[key]]

    return site


def render(cfg, site, mode, output, checkpoint=None, host="0.0.0.0", port=7009, **options):
    """Return the method's launch plan for `mode` "train" or "serve" (its `Backend.upstream_launcher`).

    Raises:
        ValueError: If the method has no upstream launcher.
    """
    from robot_policy_suite.backends import get, resolve
    backend = get(policy_name(cfg))
    if backend.upstream_launcher is None:
        if mode == "serve":
            raise ValueError(f"{backend.name} has no server of its own; serve its checkpoint with "
                             "`rps serve --checkpoint` (without --site)")
        raise ValueError(f"{backend.name} trains with the RPS training loop: `rps train --data` (without --site)")
    return resolve(backend.upstream_launcher)(cfg, site, mode, output, checkpoint, host, port, **options)


def launch(plan, execute=False):
    """Print the plan and, with `execute`, run it.

    Executing creates the cache directories, calls `prepare`, runs the `before` commands under
    their lock and the `distributed_before` commands, then replaces this process with the command.
    """
    prepare = plan.get("prepare")
    if not execute:
        print("# Preview only. Running rps also creates configured cache directories.")
        if prepare:
            description = (prepare.__doc__ or "").strip() or (
                "Generate run files and resolve settings such as the resume checkpoint.")
            print(f"# Arguments may change during launch preparation: {description.splitlines()[0]}")
    print("cd " + shlex.quote(plan["cwd"]))
    for key in sorted(os.environ.keys() - plan["env"].keys()):
        print(f"unset {shlex.quote(key)}")
    for key, value in sorted(plan["env"].items()):
        if os.environ.get(key) != value:
            print(f"export {key}={shlex.quote(value)}")
    before = plan.get("before", [])
    if before and not execute:
        print(f"# The next {len(before)} command(s) run under the lock {shlex.quote(plan['before_lock'])}.")
    for command in before + plan.get("distributed_before", []):
        print(shlex.join(command), flush=True)
    if execute:
        create_cache_dirs(plan["env"])
        if prepare:
            prepare()
    # chr(92) is a backslash: print the command as one shell line with continuations.
    print((" " + chr(92) + "\n  ").join(shlex.quote(arg) for arg in plan["argv"]), flush=True)
    if not execute:
        return
    if plan.get("before"):
        import fcntl
        with open(plan["before_lock"], "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            for command in plan["before"]:
                subprocess.run(command, cwd=plan["cwd"], env=plan["env"], check=True)
    for command in plan.get("distributed_before", []):
        subprocess.run(command, cwd=plan["cwd"], env=plan["env"], check=True)
    os.chdir(plan["cwd"])
    os.execvpe(plan["argv"][0], plan["argv"], plan["env"])
