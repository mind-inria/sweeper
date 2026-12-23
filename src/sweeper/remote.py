r"""Clusters reached over SSH: a private per-user file, path mounts and tracking.

The user file describes how to reach each cluster, once, outside any project.
It is looked for in ``--config``, then ``$SWEEPER_CONFIG``, then
``$XDG_CONFIG_HOME/sweeper/config.{yaml,yml,toml,json}`` (``~/.config`` by
default):

.. code-block:: yaml


    default: jz                      # used when no --cluster is given
    clusters:
      jz:
        host: jz                     # ssh destination: an alias or user@host
        ssh_config: ~/.ssh/config    # optional, ssh -F
        ssh_options: [-o, ServerAliveInterval=15]
        workdir: $WORK/Codes/project # where `sweep` runs on the cluster
        prelude: |                   # login node, before `sweep`
          module load python
          source $WORK/Environments/sweep/bin/activate
        mounts:                      # local path: cluster path
          /mnt/jz/work: /lustre/fswork/projects/rech/abc/user
          /mnt/jz/scratch: /lustre/fsn1/projects/rech/abc/user
        resources:                   # SLURM defaults, below the spec's
          account: abc@h100
          constraint: h100
          setup: |                   # in each job, before its runs
            module load cuda
          slurm: {wckey: mine}

``sweep --cluster jz ...`` (or the ``default``) then runs the same ``sweep``
on the cluster's login node over SSH: local paths under a mount are rewritten
to their cluster paths, and the spec, merged with the cluster's resources, is
copied there. ``sweep status OUT`` and ``sweep cancel OUT`` follow the jobs
from the local machine.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import shlex
import subprocess
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from sweeper.manifest import load_spec

__all__ = [
    "Cluster",
    "Shell",
    "config_path",
    "load_cluster",
    "merge_resources",
    "shell_quote",
    "status",
    "submit_remote",
]

CONFIG_NAMES = ("config.yaml", "config.yml", "config.toml", "config.json")


def _lines(value: Any) -> list[str]:
    """Shell lines given as a block of text or as a list."""
    if not value:
        return []
    if isinstance(value, str):
        return [line for line in value.splitlines() if line.strip()]
    return [str(line) for line in value]


def shell_quote(text: str) -> str:
    r"""Quote for a remote shell, letting ``$VAR`` and ``${VAR}`` expand.

    Parameters
    ----------
    text
        A single argument.

    Returns
    -------
    str
        ``text`` in double quotes, with ``"``, ``\\`` and backquotes escaped,
        so that ``$WORK/out`` becomes the cluster's ``$WORK``.

    Examples
    --------
    >>> shell_quote('$SCRATCH/a b')
    '"$SCRATCH/a b"'
    """
    return '"' + re.sub(r'(["\\`])', r"\\\1", text) + '"'


@dataclass
class Cluster:
    """How to reach one cluster and run ``sweep`` there.

    Parameters
    ----------
    name
        Name of the cluster in the user file.
    host
        SSH destination: an alias of the SSH config, or ``user@host``. Keys
        and agents must already work without a password prompt.
    ssh
        Command running SSH, ``ssh`` by default.
    ssh_config
        SSH configuration file, given to ``ssh -F``.
    ssh_options
        Other SSH arguments, e.g. ``["-o", "ServerAliveInterval=15"]``.
    workdir
        Directory of the cluster where ``sweep`` runs, the base of relative
        paths. Default: the cluster path of the local directory, through
        ``mounts``, else the login directory.
    prelude
        Shell lines run on the login node before ``sweep``, e.g. activating the
        environment which provides it.
    sweep
        Command starting the sweeper on the cluster.
    mounts
        Local directories and the cluster directories they show, e.g. sshfs
        mounts: ``{"/mnt/jz/work": "/lustre/fswork/projects/rech/abc/user"}``.
    resources
        SLURM defaults, under those of the spec: ``account``, ``qos``,
        ``constraint``, ``cpus``, ``mem_gb``, ``time_min``, ``setup`` (lines
        run in each job) and ``slurm`` (other ``#SBATCH`` lines).
    """

    name: str
    host: str
    ssh: list[str] = field(default_factory=lambda: ["ssh"])
    ssh_config: str | None = None
    ssh_options: list[str] = field(default_factory=list)
    workdir: str | None = None
    prelude: list[str] = field(default_factory=list)
    sweep: str = "sweep"
    mounts: dict[str, str] = field(default_factory=dict)
    resources: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, name: str, values: dict[str, Any]) -> Cluster:
        """Build a cluster from its entry in the user file.

        Parameters
        ----------
        name
            Name of the cluster.
        values
            Its entry; unknown keys are rejected.

        Returns
        -------
        Cluster
            The cluster.

        Raises
        ------
        ValueError
            If the entry has no ``host`` or unknown keys.
        """
        known = {f.name for f in fields(cls)} - {"name"}
        unknown = set(values) - known
        if unknown:
            raise ValueError(
                f"Cluster {name!r}: unknown keys {sorted(unknown)}, "
                f"choose from {sorted(known)}."
            )
        if not values.get("host"):
            raise ValueError(f"Cluster {name!r} needs a `host` (an SSH destination).")
        values = dict(values)
        ssh = values.pop("ssh", ["ssh"])
        options = values.pop("ssh_options", [])
        return cls(
            name=name,
            ssh=shlex.split(ssh) if isinstance(ssh, str) else list(ssh),
            ssh_options=shlex.split(options) if isinstance(options, str) else options,
            prelude=_lines(values.pop("prelude", None)),
            mounts={
                os.path.expanduser(str(local)).rstrip("/"): str(remote).rstrip("/")
                for local, remote in (values.pop("mounts", None) or {}).items()
            },
            resources=dict(values.pop("resources", None) or {}),
            **values,
        )

    def ssh_command(self) -> list[str]:
        """Return the command opening an SSH session on the cluster."""
        command = list(self.ssh)
        if self.ssh_config:
            command += ["-F", os.path.expanduser(self.ssh_config)]
        return [*command, *self.ssh_options, self.host]

    def to_remote(self, text: str) -> str:
        """Rewrite the local paths under a mount, anywhere in ``text``.

        Parameters
        ----------
        text
            A path, an option such as ``--data=/mnt/jz/work/a.h5``, or a
            template.

        Returns
        -------
        str
            ``text`` with each mounted local directory replaced by its cluster
            directory, the longest mount first.
        """
        return _replace(text, self.mounts)

    def to_local(self, text: str) -> str:
        """Rewrite the cluster paths under a mount to their local paths."""
        return _replace(text, {remote: local for local, remote in self.mounts.items()})

    def is_mounted(self, path: str) -> bool:
        """Whether a cluster path is visible here through a mount."""
        return self.to_local(path) != path

    def remote_workdir(self, cwd: Path) -> str | None:
        """Cluster directory where ``sweep`` runs, see ``workdir``."""
        if self.workdir:
            return self.workdir
        mapped = self.to_remote(str(cwd))
        return mapped if mapped != str(cwd) else None


def _replace(text: str, mapping: dict[str, str]) -> str:
    """Replace path prefixes, longest first, in one pass."""
    if not mapping:
        return text
    sources = sorted(mapping, key=len, reverse=True)
    pattern = re.compile(
        r"(?<![\w./~$-])("
        + "|".join(re.escape(source) for source in sources)
        + r")(?=/|$|[\s,;:'\")\]}])"
    )
    return pattern.sub(lambda match: mapping[match.group(1)], text)


def config_path(explicit: str | Path | None = None) -> Path | None:
    """Find the user file: ``explicit``, ``$SWEEPER_CONFIG``, or the default.

    Parameters
    ----------
    explicit
        A path given with ``--config``.

    Returns
    -------
    pathlib.Path or None
        The file, or None if there is none.

    Raises
    ------
    FileNotFoundError
        If ``explicit`` or ``$SWEEPER_CONFIG`` names a missing file.
    """
    chosen = explicit or os.environ.get("SWEEPER_CONFIG")
    if chosen:
        path = Path(os.path.expanduser(str(chosen)))
        if not path.is_file():
            raise FileNotFoundError(f"Sweeper config {path} does not exist.")
        return path
    base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    for name in CONFIG_NAMES:
        if (base / "sweeper" / name).is_file():
            return base / "sweeper" / name
    return None


def load_cluster(
    name: str | None,
    config: str | Path | None = None,
    overrides: dict[str, Any] | str | None = None,
) -> Cluster | None:
    """Return the cluster to submit to, from the user file.

    Parameters
    ----------
    name
        Name of the cluster; ``"none"``/``"local"`` for none, ``None`` for the
        ``default`` of the user file (or ``$SWEEPER_CLUSTER``).
    config
        User file, see :func:`config_path`.
    overrides
        ``cluster`` entry of a spec: a name, or a mapping with an optional
        ``name`` whose other keys replace those of the user file (``mounts``
        and ``resources`` are merged), for one project.

    Returns
    -------
    Cluster or None
        The cluster, or None to stay on this machine.

    Raises
    ------
    ValueError
        If the cluster is not in the user file.
    """
    extra: dict[str, Any] = {}
    if isinstance(overrides, str):
        name = name or overrides
    elif overrides:
        extra = dict(overrides)
        name = name or extra.pop("name", None)
        extra.pop("name", None)
    path = config_path(config)
    data = load_spec(path) if path else {}
    name = name or os.environ.get("SWEEPER_CLUSTER") or data.get("default")
    if not name or name in ("none", "local"):
        return None
    entries = data.get("clusters") or {}
    if name not in entries and "host" not in extra:
        where = path or "no user file (see `sweep --help`)"
        known = ", ".join(sorted(entries)) or "none"
        raise ValueError(f"Unknown cluster {name!r} in {where}; known: {known}.")
    values = dict(entries.get(name) or {})
    for key, value in extra.items():
        if key in ("mounts", "resources") and isinstance(value, dict):
            values[key] = merge_resources(values.get(key) or {}, value)
        else:
            values[key] = value
    return Cluster.from_dict(name, values)


def merge_resources(base: dict[str, Any], top: dict[str, Any]) -> dict[str, Any]:
    """Merge SLURM resources, ``top`` winning.

    ``setup`` lines are concatenated, base first, and ``slurm`` mappings are
    merged; other keys of ``top`` replace those of ``base``.

    Parameters
    ----------
    base
        Defaults, e.g. those of the cluster.
    top
        Resources of the spec.

    Returns
    -------
    dict
        The merged resources.
    """
    merged = dict(base)
    for key, value in top.items():
        if key == "setup":
            merged[key] = _lines(base.get(key)) + _lines(value)
        elif key == "slurm" and isinstance(base.get(key), dict):
            merged[key] = {**base[key], **(value or {})}
        else:
            merged[key] = value
    if "setup" in merged:
        merged["setup"] = _lines(merged["setup"])
    return merged


class Shell:
    """Run shell scripts here, or on a cluster over SSH.

    Parameters
    ----------
    cluster
        The cluster, or None for this machine.
    """

    def __init__(self, cluster: Cluster | None) -> None:
        self.cluster = cluster

    def run(
        self, script: str, *, capture: bool = True, stdin: str | None = None
    ) -> subprocess.CompletedProcess:
        """Run a bash script, in a login shell on the cluster.

        Parameters
        ----------
        script
            Bash code.
        capture
            Return the output instead of printing it.
        stdin
            Text given on the standard input.

        Returns
        -------
        subprocess.CompletedProcess
            The finished process.
        """
        if self.cluster is None:
            command = ["bash", "-c", script]
        else:
            command = [
                *self.cluster.ssh_command(),
                "bash -lc " + shlex.quote(script),
            ]
        return subprocess.run(
            command, input=stdin, capture_output=capture, text=True, check=False
        )

    def read(self, path: str) -> str | None:
        """Read a cluster file, through a mount when there is one."""
        local = self.cluster.to_local(path) if self.cluster else path
        if self.cluster is None or local != path:
            try:
                return Path(local).read_text()
            except OSError:
                return None
        result = self.run(f"cat {shlex.quote(path)}")
        return result.stdout if result.returncode == 0 else None

    def exist(self, paths: list[str]) -> list[bool]:
        """Which cluster paths exist, through the mounts when possible."""
        if self.cluster is None or all(self.cluster.is_mounted(p) for p in paths):
            convert = self.cluster.to_local if self.cluster else str
            return [Path(convert(path)).exists() for path in paths]
        script = "".join(
            f"[ -e {shlex.quote(path)} ] && echo 1 || echo 0\n" for path in paths
        )
        result = self.run(script)
        found = [line == "1" for line in result.stdout.split()]
        return found if len(found) == len(paths) else [False] * len(paths)

    def tail(self, path: str, lines: int) -> str:
        """Last lines of a cluster file."""
        text = self.read(path)
        return "" if text is None else "\n".join(text.splitlines()[-lines:])


def submit_remote(
    cluster: Cluster, cwd: Path, spec: dict[str, Any], argv: list[str]
) -> int:
    """Run ``sweep`` on the cluster's login node, printing its output here.

    One SSH session runs the ``prelude``, copies the spec to
    ``$HOME/.cache/sweeper/specs/<hash>.json`` from the standard input, then
    runs ``sweep --cluster none --spec <it>`` in ``workdir``.

    Parameters
    ----------
    cluster
        The cluster.
    cwd
        Local directory, mapped to the cluster when ``workdir`` is not set.
    spec
        The spec, already merged with the cluster's resources and with its
        paths rewritten.
    argv
        Other arguments of ``sweep``, such as ``--dry-run``.

    Returns
    -------
    int
        Exit code of the remote ``sweep``.
    """
    text = json.dumps(spec, indent=1) + "\n"
    name = hashlib.sha1(text.encode()).hexdigest()[:16]
    workdir = cluster.remote_workdir(cwd)
    script = ["set -e", *cluster.prelude]
    script += [
        f'spec="$HOME/.cache/sweeper/specs/{name}.json"',
        'mkdir -p "$(dirname "$spec")"',
        'cat > "$spec"',
    ]
    if workdir:
        script.append(f"cd {shell_quote(workdir)}")
    script.append(
        " ".join(
            [cluster.sweep, "--cluster", "none", '--spec "$spec"']
            + [shell_quote(arg) for arg in argv]
        )
        + " < /dev/null"
    )
    print(f"[{cluster.name}] {cluster.host}:{workdir or '~'}", flush=True)
    return Shell(cluster).run("\n".join(script), capture=False, stdin=text).returncode


def _sweep_dir(out: str, cluster: Cluster | None) -> str:
    """Return the output directory as the cluster sees it."""
    out = os.path.expanduser(out)
    if cluster is not None:
        local = Path(os.path.abspath(out)) if not out.startswith("$") else None
        mapped = cluster.to_remote(str(local)) if local else out
        if local and mapped == str(local) and not local.exists():
            return out  # a cluster path already
        return mapped
    return os.path.abspath(os.path.expandvars(out))


def _states(shell: Shell, job_ids: list[str]) -> dict[str, tuple[str, str]]:
    """State and elapsed time of each array task, from ``sacct``."""
    arrays = sorted({job.split("_")[0] for job in job_ids})
    if not arrays:
        return {}
    result = shell.run(
        "sacct -X -n -P --format=JobID,State,Elapsed -j " + ",".join(arrays)
    )
    states = {}
    for line in result.stdout.splitlines():
        parts = line.split("|")
        if len(parts) >= 3:
            states[parts[0]] = (parts[1].split()[0], parts[2])
    return states


def status(
    out: str, cluster: Cluster | None, tail: int = 0, cancel: bool = False
) -> int:
    """Print the state of every run of a sweep, or cancel its jobs.

    Parameters
    ----------
    out
        Output directory of the sweep: a local path (under a mount for a
        cluster) or a cluster path.
    cluster
        Cluster which ran it, or None for this machine.
    tail
        Lines of log shown for the runs which are not done.
    cancel
        Cancel the jobs which are not finished instead.

    Returns
    -------
    int
        0, or 1 if the sweep is not found.
    """
    shell = Shell(cluster)
    where = _sweep_dir(out, cluster)
    meta_text = shell.read(f"{where}/sweep.json")
    manifest = shell.read(f"{where}/manifest.csv")
    if meta_text is None or manifest is None:
        print(f"No sweep in {where}" + (f" on {cluster.name}" if cluster else ""))
        return 1
    meta = json.loads(meta_text)
    runs = list(csv.DictReader(io.StringIO(manifest)))
    run_jobs: dict[str, str] = meta.get("run_jobs") or {}
    job_ids = sorted(set(run_jobs.values()) | set(meta.get("job_ids") or []))
    states = _states(shell, job_ids) if job_ids else {}
    if cancel:
        arrays = sorted({job.split("_")[0] for job in job_ids})
        if not arrays:
            print("No SLURM jobs to cancel.")
            return 0
        shell.run("scancel " + " ".join(arrays), capture=False)
        print(f"Cancelled {' '.join(arrays)}")
        return 0
    done = shell.exist([run["output"] for run in runs])
    counts: dict[str, int] = {}
    print(f"{where}: {len(runs)} runs, backend {meta.get('backend')}")
    for run, finished in zip(runs, done, strict=True):
        job = run_jobs.get(run["name"], "")
        state, elapsed = states.get(job, ("", ""))
        label = "DONE" if finished else (state or "UNKNOWN")
        counts[label] = counts.get(label, 0) + 1
        print(f"  {label:<10} {job:<14} {elapsed:>10}  {run['name']}")
        if tail and not finished:
            text = shell.tail(run["log"], tail)
            if text:
                print("      " + text.replace("\n", "\n      "))
    print("  " + ", ".join(f"{count} {label}" for label, count in counts.items()))
    return 0
