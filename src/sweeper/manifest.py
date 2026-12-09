"""Spec loading, environment capture and the files written to the output directory."""

from __future__ import annotations

import csv
import json
import platform
import shlex
import socket
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from sweeper.spec import Run

__all__ = ["environment", "load_spec", "write_manifest"]


def load_spec(path: Path) -> dict[str, Any]:
    """Read a YAML, TOML or JSON sweep definition.

    Parameters
    ----------
    path
        Spec file; ``.yaml``/``.yml`` files need pyyaml, ``.toml`` files are
        read with :mod:`tomllib` and anything else as JSON.

    Returns
    -------
    dict
        The keys of the spec: ``program``, ``command``, ``grid``, ``zip``,
        ``set``, ``out``, ``pack``, ``resources`` and any
        :class:`~sweeper.config.Settings` field.
    """
    text = path.read_text()
    if path.suffix in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as err:
            raise ImportError(
                "YAML specs need pyyaml: pip install 'sweeper[yaml]'."
            ) from err
        return yaml.safe_load(text) or {}
    if path.suffix == ".toml":
        import tomllib

        return tomllib.loads(text)
    return json.loads(text)


def _git_state(directory: Path) -> dict[str, Any] | None:
    """Commit and cleanliness of the repository containing ``directory``."""

    def git(*args: str) -> str:
        try:
            result = subprocess.run(
                ["git", "-C", str(directory), *args],
                capture_output=True,
                text=True,
                check=False,
            )
        except OSError:
            return ""
        return result.stdout.strip() if result.returncode == 0 else ""

    commit = git("rev-parse", "HEAD")
    if not commit:
        return None
    root = git("rev-parse", "--show-toplevel")
    return {
        "root": root,
        "commit": commit,
        "describe": git("describe", "--always", "--dirty"),
        "dirty": bool(git("status", "--porcelain")),
    }


def environment(version: str) -> dict[str, Any]:
    """Describe what runs the sweep, so that it can be reproduced later.

    Parameters
    ----------
    version
        Version of the sweeper.

    Returns
    -------
    dict
        Sweeper and Python versions, Python executable, platform, hostname,
        creation time and the git state (root, commit, ``describe`` and
        whether the tree is dirty) of the current directory, ``None`` outside
        a repository.
    """
    python = platform.python_version()
    return {
        "sweeper": version,
        "python": python,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "git": _git_state(Path.cwd()),
    }


def write_manifest(runs: list[Run], out: Path, meta: dict[str, Any]) -> None:
    """Write ``manifest.csv`` and ``sweep.json`` into the output directory.

    Parameters
    ----------
    runs
        All the runs of the sweep, including those already done.
    out
        Output directory, created if needed.
    meta
        Content of ``sweep.json``: spec, settings, resources, environment...
    """
    out.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(key for run in runs for key in run.params))
    with open(out / "manifest.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["index", "name", "output", "log", *keys, "command"])
        for run in runs:
            writer.writerow(
                [run.index, run.name, run.output, run.log]
                + [run.params.get(key, "") for key in keys]
                + [shlex.join(run.cmd)]
            )
    (out / "sweep.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")
