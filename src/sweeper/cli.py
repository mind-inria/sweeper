"""``sweeper``: run any command line for every combination of values.

A sweep is the base command (after ``--``) plus the values to vary::

    sweeper --program nsrec --grid 'data=glob(raw/*.dat)' \\
        --grid 'reg=logspace(3,-3,7)' --pack 4 -- cg --trajectory traj

Each run is a plain process, so a run of the sweep behaves exactly like the same
command typed by hand. Runs are packed ``--pack`` per GPU: on SLURM, as the tasks
of one job (``--ntasks-per-node=pack`` with one GPU), each task running one command.
"""

from __future__ import annotations

import os
import shlex
import time
from dataclasses import asdict, fields
from pathlib import Path
from typing import Annotated

from cyclopts import App, Parameter

from sweeper._version import __version__
from sweeper.config import Settings
from sweeper.execution import gpu_ids, run_local, submit_slurm
from sweeper.manifest import environment, load_spec, write_manifest
from sweeper.spec import SweepSpec, expand_runs
from sweeper.values import expand_values, parse_assignments


def _resolve_settings(
    base: Settings, cfg: dict, overrides: dict[str, object]
) -> Settings:
    """Settings from the base, the spec file, then the command line."""
    changes: dict[str, object] = {}
    for spec_field in fields(Settings):
        if overrides.get(spec_field.name) is not None:
            changes[spec_field.name] = overrides[spec_field.name]
        elif spec_field.name in cfg:
            changes[spec_field.name] = cfg[spec_field.name]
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
    name: str = "sweeper",
    help: str | None = None,
) -> App:
    """Build the cyclopts application, optionally bound to one program's settings.

    Parameters
    ----------
    settings
        Default settings (program, output flag, environment prefix, ...). A
        package embedding the sweeper passes its own, e.g. nsrec binds
        ``program=nsrec`` and ``env_prefix=NSREC``.
    name
        Name of the command shown in ``--help``.
    help
        Short description of the command.
    """
    base_settings = settings or Settings.from_env()
    app = App(
        name=name,
        help=help
        or "Run a command for every combination of values, locally or on SLURM.",
        result_action="return_value",
    )

    @app.default
    def sweep(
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
        program: Annotated[str | None, Parameter(name="--program")] = None,
        env_prefix: Annotated[str | None, Parameter(name="--env-prefix")] = None,
        output_ext: Annotated[str | None, Parameter(name="--output-ext")] = None,
        data_key: Annotated[str | None, Parameter(name="--data-key")] = None,
        name_pattern: Annotated[str | None, Parameter(name="--name-pattern")] = None,
        job_name: Annotated[str | None, Parameter(name="--job-name")] = None,
    ) -> int:
        """Run the base command (after ``--``) for every combination of values.

        Parameters
        ----------
        command
            Base command line, after ``--``: e.g. ``-- cg data.dat --max-iter 30``.
        grid
            ``key=values``, repeatable: the keys are combined as a Cartesian
            product. ``key`` is an option of the command without its dashes, e.g.
            ``physics.girf.delay``, or ``data`` for the input file.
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
            Memory per SLURM job, for all its packed runs. Default: 64.
        time_min
            Time limit of each SLURM job in minutes. Default: 120.
        partition
            SLURM partition. Default: ``<ENV_PREFIX>_SLURM_PARTITION``.
        account
            SLURM account. Default: ``<ENV_PREFIX>_SLURM_ACCOUNT``.
        qos
            SLURM QOS. Default: ``<ENV_PREFIX>_SLURM_QOS``.
        constraint
            SLURM node constraint. Default: ``<ENV_PREFIX>_SLURM_CONSTRAINT``.
        max_parallel
            Maximum number of SLURM jobs running at once.
        program
            Command that starts the program, e.g. ``nsrec`` or
            ``"{python} -m mypkg.cli"``. Default: ``<ENV_PREFIX>_PROGRAM``.
        env_prefix
            Prefix of the SLURM environment variables. Default: ``SWEEPER``.
        output_ext
            Suffix of each output file. Default: from the embedded settings.
        data_key
            Key holding the input file, ordered first in run names. Pass an empty
            string to disable. Default: from the embedded settings.
        name_pattern
            Template of the output stem, with ``{index}`` and ``{label}``.
        job_name
            SLURM job name. Default: from the embedded settings.
        """
        cwd = Path.cwd()
        cfg = load_spec(spec) if spec else {}
        settings = _resolve_settings(
            base_settings,
            cfg,
            {
                "program": program,
                "env_prefix": env_prefix,
                "output_extension": output_ext,
                "data_key": data_key,
                "name_pattern": name_pattern,
                "job_name": job_name,
            },
        )
        if not settings.program:
            fallback = settings.env("PROGRAM") or os.environ.get("SWEEPER_PROGRAM")
            if fallback:
                settings = settings.replace(program=fallback)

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
        out = Path(out or cfg.get("out") or f"sweep_{time.strftime('%Y%m%d_%H%M%S')}")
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
            }.items()
            if value is not None
        }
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

        setup = settings.env("SLURM_SETUP")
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
            "setup": res.get("setup")
            or ([line for line in setup.split(";") if line.strip()] if setup else None),
        }
        jobs = submit_slurm(
            todo,
            cwd,
            out,
            pack,
            dict(res),
            job_name=settings.job_name,
        )
        meta |= {"resources": res, "job_ids": [job.job_id for job in jobs]}
        write_manifest(runs, out, meta)
        first = jobs[0].job_id.split("_")[0] if jobs else ""
        print(f"Submitted {len(jobs)} jobs: {first}")
        return 0

    return app


app = make_app()


def main() -> None:
    """Console-script entry point."""
    raise SystemExit(app())


if __name__ == "__main__":
    main()
