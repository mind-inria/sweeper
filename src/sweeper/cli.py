r"""``sweep``: run any command line for every combination of values.

A sweep is a program plus the command to run and the values to vary::

    sweep --grid 'data=glob(raw/*.dat)' --grid 'reg=logspace(3,-3,7)' \
        --pack 4 nsrec cg --trajectory traj

The program is the first positional argument. Each run is a plain subprocess, so a
run of the sweep behaves exactly like the same command typed by hand. Runs are
packed ``--pack`` per GPU: on SLURM, as the tasks of one job
(``--ntasks-per-node=pack`` with one GPU), each task running one command.
"""

from __future__ import annotations

import contextlib
import json
import os
import shlex
import shutil
import time
from dataclasses import asdict, fields
from pathlib import Path
from typing import Annotated

from cyclopts import App, Parameter

from sweeper._version import __version__
from sweeper.config import Settings
from sweeper.execution import gpu_ids, run_local, submit_slurm
from sweeper.manifest import environment, load_spec, write_manifest
from sweeper.profiles import settings_for
from sweeper.remote import load_cluster, merge_resources, status, submit_remote
from sweeper.spec import SweepSpec, expand_runs
from sweeper.values import expand_values, parse_assignments

__all__ = ["app", "main", "make_app"]


def _resolve_settings(
    base: Settings, cfg: dict, overrides: dict[str, object]
) -> Settings:
    """Combine the profile, the spec file, then the command line."""
    changes: dict[str, object] = {}
    for settings_field in fields(Settings):
        if overrides.get(settings_field.name) is not None:
            changes[settings_field.name] = overrides[settings_field.name]
        elif settings_field.name in cfg:
            changes[settings_field.name] = cfg[settings_field.name]
    return base.replace(**changes) if changes else base


def _command(cfg: dict, command: tuple[str, ...]) -> list[str]:
    if command:
        return list(command)
    base = cfg.get("command", [])
    if isinstance(base, str):
        return shlex.split(base)
    return [str(token) for token in base]


def make_app(
    settings: Settings | None = None,
    *,
    name: str = "sweep",
    help: str | None = None,
) -> App:
    """Build the cyclopts application, optionally with non-default conventions.

    Parameters
    ----------
    settings
        Base settings of the application. Their fields which differ from the
        :class:`~sweeper.config.Settings` defaults take precedence over the
        profile of the program (see :func:`~sweeper.profiles.settings_for`), and
        their ``program`` is used when none is given. Pass e.g.
        ``Settings(output_extension=".json", data_key="input")`` to make a variant
        of ``sweep`` for another package; spec files and command-line options
        still override it.
    name
        Name of the command shown in ``--help``.
    help
        Short description of the command.

    Returns
    -------
    cyclopts.App
        The application. Call it with a list of arguments, or call its
        ``default_command`` from Python with keyword arguments.
    """
    base_settings = settings or Settings()
    app = App(
        name=name,
        help=help
        or "Run any program for every combination of values, locally or on SLURM.",
        result_action="return_value",
    )

    @app.default
    def sweep(
        program: Annotated[
            str | None,
            Parameter(
                name="program",
                help='Program to run, e.g. `nsrec` or `"{python} -m mypkg.cli"`.',
            ),
        ] = None,
        *command: Annotated[str, Parameter(allow_leading_hyphen=True)],
        grid: Annotated[list[str] | None, Parameter(name="--grid")] = None,
        zip_: Annotated[list[str] | None, Parameter(name="--zip")] = None,
        set_: Annotated[list[str] | None, Parameter(name="--set")] = None,
        spec: Annotated[Path | None, Parameter(name="--spec")] = None,
        out: Annotated[Path | None, Parameter(name=["--out", "-o"])] = None,
        pack: int | None = None,
        local: bool = False,
        dry_run: bool = False,
        skip_done: bool | None = None,
        gpus: str | None = None,
        cpus: int | None = None,
        mem_gb: int | None = None,
        time_min: int | None = None,
        partition: str | None = None,
        account: str | None = None,
        qos: str | None = None,
        constraint: str | None = None,
        max_parallel: int | None = None,
        nodes: int | None = None,
        distributed: bool | None = None,
        setup: Annotated[list[str] | None, Parameter(name="--setup")] = None,
        slurm: Annotated[list[str] | None, Parameter(name="--slurm")] = None,
        env_prefix: Annotated[str | None, Parameter(name="--env-prefix")] = None,
        output_option: Annotated[str | None, Parameter(name="--output-option")] = None,
        output_ext: Annotated[str | None, Parameter(name="--output-ext")] = None,
        data_key: Annotated[str | None, Parameter(name="--data-key")] = None,
        name_pattern: Annotated[str | None, Parameter(name="--name-pattern")] = None,
        job_name: Annotated[str | None, Parameter(name="--job-name")] = None,
        cluster: Annotated[str | None, Parameter(name="--cluster")] = None,
        config: Annotated[Path | None, Parameter(name="--config")] = None,
    ) -> int:
        """Run PROGRAM for every combination of values in the rest of the command.

        Parameters
        ----------
        program
            Program to run, e.g. ``nsrec`` or ``"{python} -m mypkg.cli"`` (quote it
            if it contains spaces). Can also come from ``--spec`` or
            ``SWEEPER_PROGRAM``.
        command
            The command to repeat, e.g. ``cg data.dat --max-iter 30``. Put sweeper
            options before it, or use ``--`` before options that belong to the
            program (e.g. ``... nsrec -- cg --local``).
        grid
            ``key=values``, repeatable: the keys are combined as a Cartesian
            product. ``key`` is an option of the command without its dashes, e.g.
            ``physics.smaps.calib-width``, or ``data`` for the input file.
        zip_
            ``key=values``, repeatable: values changing together (same length),
            e.g. a data file and its field map.
        set_
            ``key=template``, repeatable: a value computed per run from the others,
            e.g. ``physics.orc.field-map=../b0/{data.stem}_b0.nii.gz``.
        spec
            YAML, TOML or JSON file with ``program``, ``command``, ``grid``,
            ``zip``, ``set``, ``out``, ``pack`` and ``resources``; options given
            here override it.
        out
            Output directory: one ``<index>_<values><ext>`` per run, ``logs/``,
            ``manifest.csv`` and ``sweep.json``. Default: ``sweep_<date>``.
        pack
            Number of runs sharing one GPU (tasks of one SLURM job). Default: 1.
        local
            Run on this machine instead of SLURM, ``pack`` runs at a time per GPU.
        dry_run
            Only print the runs.
        skip_done
            Skip the runs whose output already exists, to resume a sweep.
        gpus
            GPUs per SLURM job (default 1), or the GPU ids to use with ``--local``
            (default: all visible).
        cpus
            CPUs per run (SLURM task). Default: 8.
        mem_gb
            Memory per SLURM job, for all its packed runs. Default: 64. 0 asks
            for none, for clusters which tie memory to CPUs (Jean Zay).
        time_min
            Time limit of each SLURM job in minutes. Default: 120.
        partition
            SLURM partition. Default: ``<PROGRAM>_SLURM_PARTITION``.
        account
            SLURM account. Default: ``<PROGRAM>_SLURM_ACCOUNT``.
        qos
            SLURM QOS. Default: ``<PROGRAM>_SLURM_QOS``.
        constraint
            SLURM node constraint. Default: ``<PROGRAM>_SLURM_CONSTRAINT``.
        max_parallel
            Maximum number of SLURM jobs running at once.
        nodes
            Nodes per SLURM job, with ``--distributed``. Default: 1.
        distributed
            Each SLURM job runs one run as a ``torch.distributed`` program: one
            process per GPU (``--gpus`` per node) on ``--nodes`` nodes, with
            ``RANK``, ``WORLD_SIZE``, ``LOCAL_RANK``, ``MASTER_ADDR`` and
            ``MASTER_PORT`` set. ``--pack`` is ignored.
        setup
            Shell line run in each SLURM job before its runs, repeatable, e.g.
            ``"module load cuda"`` or ``"source venv/bin/activate"``. Replaces
            ``resources.setup`` of the spec and ``<PROGRAM>_SLURM_SETUP``.
        slurm
            ``key=value``, repeatable: any other ``#SBATCH --key=value`` line,
            e.g. ``wckey=mywckey`` or ``hint=nomultithread``; a key without
            ``=value`` is a flag. Added to ``resources.slurm`` of the spec.
        env_prefix
            Prefix of the SLURM environment variables. Default: derived from the
            program name (``NSREC`` for nsrec); ``SWEEPER_*`` always works too.
        output_option
            Flag used to pass the output path to the program. Default: the program
            profile's (``--output``).
        output_ext
            Suffix of each output file. Default: the program profile's.
        data_key
            Key holding the input file, ordered first in run names. Pass an empty
            string to disable. Default: the program profile's.
        name_pattern
            Template of the output stem, with ``{index}`` and ``{label}``.
        job_name
            SLURM job name. Default: the program profile's.
        cluster
            Cluster of the user file to submit to over SSH (see
            :mod:`sweeper.remote`); ``none`` stays here. Default: the spec's
            ``cluster``, ``$SWEEPER_CLUSTER``, or the user file's ``default``,
            unless ``--local`` is given or ``sbatch`` is available here.
        config
            User file describing the clusters. Default: ``$SWEEPER_CONFIG``,
            else ``~/.config/sweeper/config.yaml``.
        """
        cwd = Path.cwd()
        cfg = dict(load_spec(spec)) if spec else {}
        cfg_program = cfg.pop("program", None)
        cfg_cluster = cfg.pop("cluster", None)
        chosen = (
            program
            or cfg_program
            or base_settings.program
            or os.environ.get("SWEEPER_PROGRAM")
        )
        if not chosen:
            raise ValueError(
                "Give the program to sweep as the first argument, e.g. "
                "`sweep nsrec cg data.dat`, or set SWEEPER_PROGRAM."
            )
        remote = None
        if (
            not local
            and not cfg.get("local")
            and cluster not in ("none", "local")
            and (cluster or cfg_cluster or not shutil.which("sbatch"))
        ):
            remote = load_cluster(cluster, config, cfg_cluster)
        if remote is not None:
            merged = dict(cfg)
            merged["program"] = chosen
            merged["command"] = _command(cfg, command)
            for key, items in (("grid", grid), ("zip", zip_), ("set", set_)):
                merged[key] = dict(cfg.get(key) or {}) | {
                    name.strip(): value
                    for name, _, value in (item.partition("=") for item in items or [])
                }
            for key, value in {
                "env_prefix": env_prefix,
                "output_option": output_option,
                "output_extension": output_ext,
                "data_key": data_key,
                "name_pattern": name_pattern,
                "job_name": job_name,
                "pack": pack,
                "skip_done": skip_done,
            }.items():
                if value is not None:
                    merged[key] = value
            res = merge_resources(remote.resources, cfg.get("resources") or {})
            res |= {
                key: value
                for key, value in {
                    "cpus": cpus,
                    "mem_gb": mem_gb,
                    "time_min": time_min,
                    "gpus": gpus,
                    "partition": partition,
                    "account": account,
                    "qos": qos,
                    "constraint": constraint,
                    "array_parallelism": max_parallel,
                    "nodes": nodes,
                    "distributed": distributed,
                    "setup": setup,
                }.items()
                if value is not None
            }
            for item in slurm or []:
                key, sep, value = item.partition("=")
                res.setdefault("slurm", {})[key.strip().lstrip("-")] = (
                    value if sep else True
                )
            merged["resources"] = res
            raw_out = str(out or cfg.get("out") or "")
            if raw_out and not raw_out.startswith(("$", "~")):
                local_out = os.path.abspath(cwd / os.path.expanduser(raw_out))
                mapped = remote.to_remote(local_out)
                raw_out = mapped if mapped != local_out else raw_out
            merged["out"] = raw_out or f"sweep_{time.strftime('%Y%m%d_%H%M%S')}"
            merged = json.loads(remote.to_remote(json.dumps(merged)))
            code = submit_remote(remote, cwd, merged, ["--dry-run"] if dry_run else [])
            if code == 0 and not dry_run:
                print(
                    "Follow it with: sweep status "
                    f"{shlex.quote(merged['out'])} --cluster {remote.name}"
                )
            return code

        settings = _resolve_settings(
            settings_for(chosen, base_settings),
            cfg,
            {
                "env_prefix": env_prefix,
                "output_option": output_option,
                "output_extension": output_ext,
                "data_key": data_key,
                "name_pattern": name_pattern,
                "job_name": job_name,
            },
        )

        sweep_spec = SweepSpec(
            command=_command(cfg, command),
            grid={
                key: expand_values(value, cwd)
                for key, value in cfg.get("grid", {}).items()
            }
            | parse_assignments(grid, cwd),
            zip={
                key: expand_values(value, cwd)
                for key, value in cfg.get("zip", {}).items()
            }
            | parse_assignments(zip_, cwd),
            set={key: str(value) for key, value in cfg.get("set", {}).items()}
            | {
                key.strip(): value
                for key, _, value in (item.partition("=") for item in set_ or [])
            },
        )
        out = Path(
            os.path.expandvars(
                os.path.expanduser(
                    str(
                        out
                        or cfg.get("out")
                        or f"sweep_{time.strftime('%Y%m%d_%H%M%S')}"
                    )
                )
            )
        )
        out = (out if out.is_absolute() else cwd / out).resolve()
        pack = int(pack if pack is not None else cfg.get("pack", 1))
        local = bool(local or cfg.get("local", False) or cfg.get("backend") == "local")
        skip = cfg.get("skip_done", True) if skip_done is None else skip_done
        runs = expand_runs(sweep_spec, out, settings)

        todo = [run for run in runs if not (skip and Path(run.output).exists())]
        if local:
            devices = gpu_ids(gpus)
            where = f"{len(devices) * pack} slots on GPUs {','.join(devices)}"
        else:
            where = f"{-(-len(todo) // pack)} SLURM jobs"
        print(
            f"{len(runs)} runs ({len(runs) - len(todo)} already done), "
            f"{pack} per GPU -> {where}; outputs in {out}"
        )
        if dry_run:
            for run in runs:
                mark = "done " if run not in todo else ""
                print(f"  {mark}{run.name}\n      {shlex.join(run.cmd)}")
            return 0
        if not todo:
            return 0

        res = cfg.get("resources", {}) | {
            key: value
            for key, value in {
                "cpus": cpus,
                "mem_gb": mem_gb,
                "time_min": time_min,
                "nodes": nodes,
                "distributed": distributed,
            }.items()
            if value is not None
        }
        n_nodes = int(res.pop("nodes", 1) or 1)
        dist_runs = bool(res.pop("distributed", False))
        if dist_runs:
            pack = 1
        facts = environment(__version__)
        meta = {
            "cwd": str(cwd),
            "created": facts["created"],
            "backend": "local" if local else "slurm",
            "pack": pack,
            "spec": asdict(sweep_spec),
            "settings": asdict(settings),
            "resources": res,
            "environment": facts,
        }
        write_manifest(runs, out, meta)

        if local:
            failures = run_local(todo, cwd, devices, pack)
            print(f"Finished: {len(todo) - failures} ok, {failures} failed.")
            return int(failures > 0)

        env_setup = settings.env("SLURM_SETUP")
        extra = dict(res.pop("slurm", None) or {})
        for item in slurm or []:
            key, sep, value = item.partition("=")
            extra[key.strip().lstrip("-")] = value if sep else True
        res |= {
            "gpus": int(gpus) if gpus else res.get("gpus", 1),
            "partition": partition
            or res.get("partition")
            or settings.env("SLURM_PARTITION"),
            "account": account or res.get("account") or settings.env("SLURM_ACCOUNT"),
            "qos": qos or res.get("qos") or settings.env("SLURM_QOS"),
            "constraint": constraint
            or res.get("constraint")
            or settings.env("SLURM_CONSTRAINT"),
            "array_parallelism": max_parallel or res.get("array_parallelism"),
            "setup": setup
            or (
                res["setup"].splitlines()
                if isinstance(res.get("setup"), str)
                else res.get("setup")
            )
            or (
                [line for line in env_setup.split(";") if line.strip()]
                if env_setup
                else None
            ),
            "additional_parameters": extra or None,
        }
        jobs = submit_slurm(
            todo,
            cwd,
            out,
            pack,
            dict(res),
            job_name=settings.job_name,
            nodes=n_nodes if dist_runs else 1,
            distributed=dist_runs,
        )
        run_jobs: dict[str, str] = {}
        with contextlib.suppress(OSError, ValueError):
            run_jobs = json.loads((out / "sweep.json").read_text()).get("run_jobs", {})
        for number, job in enumerate(jobs):
            for run in todo[number * pack : (number + 1) * pack]:
                run_jobs[run.name] = job.job_id
        meta |= {
            "resources": res,
            "job_ids": [job.job_id for job in jobs],
            "run_jobs": run_jobs,
        }
        write_manifest(runs, out, meta)
        first = jobs[0].job_id.split("_")[0] if jobs else ""
        print(f"Submitted {len(jobs)} jobs: {first}")
        return 0

    @app.command(name="status")
    def status_command(
        out: Path,
        *,
        cluster: Annotated[str | None, Parameter(name="--cluster")] = None,
        config: Annotated[Path | None, Parameter(name="--config")] = None,
        tail: int = 0,
    ) -> int:
        """Show the state of every run of a sweep, here or on a cluster.

        Parameters
        ----------
        out
            Output directory of the sweep: a local path, under a mount of the
            cluster, or a cluster path such as ``$SCRATCH/runs``.
        cluster
            Cluster which runs it; ``none`` for this machine. Default: as for
            ``sweep``.
        config
            User file describing the clusters.
        tail
            Lines of log shown for each run which is not done.
        """
        return status(str(out), _cluster_for(cluster, config), tail=tail)

    @app.command(name="cancel")
    def cancel_command(
        out: Path,
        *,
        cluster: Annotated[str | None, Parameter(name="--cluster")] = None,
        config: Annotated[Path | None, Parameter(name="--config")] = None,
    ) -> int:
        """Cancel the SLURM jobs of a sweep, here or on a cluster.

        Parameters
        ----------
        out
            Output directory of the sweep.
        cluster
            Cluster which runs it; ``none`` for this machine.
        config
            User file describing the clusters.
        """
        return status(str(out), _cluster_for(cluster, config), cancel=True)

    return app


def _cluster_for(cluster: str | None, config: Path | None):
    if cluster in ("none", "local"):
        return None
    if cluster is None and shutil.which("sbatch"):
        return None
    return load_cluster(cluster, config)


app = make_app()


def main() -> None:
    """Console-script entry point."""
    raise SystemExit(app())


if __name__ == "__main__":
    main()
