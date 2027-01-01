"""Execution backends: local subprocesses or a SLURM job array via submitit."""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path
from typing import Any

from sweeper.spec import Run

__all__ = ["gpu_ids", "run_chunk", "run_local", "submit_slurm"]


def _execute(run: dict[str, Any], cwd: str, env: dict[str, str] | None = None) -> int:
    """Run one serialised :class:`Run`, writing its output to its log file."""
    Path(run["log"]).parent.mkdir(parents=True, exist_ok=True)
    with open(run["log"], "w") as log:
        log.write(f"$ {shlex.join(run['cmd'])}\n")
        log.flush()
        proc = subprocess.run(
            run["cmd"],
            cwd=cwd,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            check=False,
        )
    return proc.returncode


def run_chunk(chunk: list[dict[str, Any]], cwd: str, distributed: bool = False) -> str:
    """Run one task of a SLURM job: task ``i`` of the job runs ``chunk[i]``.

    With ``distributed``, every task runs the single run of ``chunk`` as one process
    of a ``torch.distributed`` program (``RANK``, ``WORLD_SIZE``, ``LOCAL_RANK``,
    ``MASTER_ADDR``, ``MASTER_PORT`` set; the program picks its GPU from
    ``LOCAL_RANK``); the logs of the ranks other than 0 get a ``.rank<N>`` suffix.

    Parameters
    ----------
    chunk
        Serialised runs of the job, one per task.
    cwd
        Working directory of the runs.

    Returns
    -------
    str
        Output of the run, or ``"idle"`` for a task without a run.

    Raises
    ------
    RuntimeError
        If the run exits with a non-zero code.
    """
    import submitit

    rank = submitit.JobEnvironment().global_rank
    if distributed:
        from submitit.helpers import TorchDistributedEnvironment

        TorchDistributedEnvironment().export(overwrite=True)
        run = dict(chunk[0])
        if rank:
            run["log"] = f"{run['log']}.rank{rank}"
        code = _execute(run, cwd, env=dict(os.environ))
        if code != 0:
            raise RuntimeError(
                f"{run['name']} (rank {rank}) failed with exit code "
                f"{code}, see {run['log']}"
            )
        return run["output"]
    if rank >= len(chunk):
        return "idle"
    run = chunk[rank]
    code = _execute(run, cwd)
    if code != 0:
        raise RuntimeError(
            f"{run['name']} failed with exit code {code}, see {run['log']}"
        )
    return run["output"]


def gpu_ids(gpus: str | None) -> list[str]:
    """List the GPU ids to use locally.

    Parameters
    ----------
    gpus
        Comma separated ids, e.g. ``"0,1"``. If empty, ``CUDA_VISIBLE_DEVICES``
        is used, then the GPUs listed by ``nvidia-smi``, then ``["0"]``.

    Returns
    -------
    list of str
        The GPU ids.
    """
    if gpus:
        return [gpu.strip() for gpu in gpus.split(",") if gpu.strip()]
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        return [gpu for gpu in os.environ["CUDA_VISIBLE_DEVICES"].split(",") if gpu]
    if shutil.which("nvidia-smi"):
        listing = subprocess.run(
            ["nvidia-smi", "-L"], capture_output=True, text=True, check=False
        )
        count = sum(line.startswith("GPU ") for line in listing.stdout.splitlines())
        if count:
            return [str(index) for index in range(count)]
    return ["0"]


def run_local(runs: list[Run], cwd: Path, gpus: list[str], pack: int) -> int:
    """Run on this machine, ``pack`` runs at a time on each GPU.

    Each run is a subprocess with ``CUDA_VISIBLE_DEVICES`` set to its GPU and
    its output written to its log.

    Parameters
    ----------
    runs
        Runs to execute.
    cwd
        Working directory of the runs.
    gpus
        GPU ids, see :func:`gpu_ids`.
    pack
        Number of runs sharing one GPU.

    Returns
    -------
    int
        Number of runs which failed.
    """
    free = [gpu for gpu in gpus for _ in range(pack)]
    queue, active, failures, done = deque(runs), {}, 0, 0
    while queue or active:
        while queue and free:
            run, gpu = queue.popleft(), free.pop(0)
            Path(run.log).parent.mkdir(parents=True, exist_ok=True)
            log = open(run.log, "w")  # noqa: SIM115 -- closed when the run ends
            log.write(f"$ CUDA_VISIBLE_DEVICES={gpu} {shlex.join(run.cmd)}\n")
            log.flush()
            env = os.environ | {"CUDA_VISIBLE_DEVICES": gpu}
            proc = subprocess.Popen(
                run.cmd, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, env=env
            )
            active[proc] = (run, gpu, log, time.time())
            print(f"[start] {run.name} on GPU {gpu}", flush=True)
        time.sleep(1)
        for proc in [proc for proc in active if proc.poll() is not None]:
            run, gpu, log, start = active.pop(proc)
            log.close()
            free.append(gpu)
            done += 1
            failures += proc.returncode != 0
            status = "ok" if proc.returncode == 0 else f"FAILED ({proc.returncode})"
            print(
                f"[{done}/{len(runs)}] {status} {run.name} "
                f"({(time.time() - start) / 60:.1f} min) log: {run.log}",
                flush=True,
            )
    return failures


def submit_slurm(
    runs: list[Run],
    cwd: Path,
    out: Path,
    pack: int,
    resources: dict[str, Any],
    cluster: str | None = None,
    job_name: str = "sweep",
    nodes: int = 1,
    distributed: bool = False,
) -> list[Any]:
    """Submit one SLURM job array, ``pack`` runs per job sharing its GPUs.

    With ``distributed``, each job runs a single run on ``nodes`` nodes, with one task
    per GPU (``gpus`` per node), see :func:`run_chunk`.

    Parameters
    ----------
    runs
        Runs to execute.
    cwd
        Working directory of the runs.
    out
        Output directory; submitit's files go to ``out/slurm``.
    pack
        Number of runs per job, as the tasks of the job.
    resources
        ``gpus`` (per job, default 1), ``cpus`` (per task, default 8),
        ``mem_gb`` (per job, default 64; 0 leaves it to the
        cluster), ``time_min`` (default 120),
        ``job_name``, and any other ``slurm_*`` parameter of submitit without
        its prefix (``partition``, ``account``, ``qos``, ``constraint``,
        ``array_parallelism``, ``setup``, ``additional_parameters`` for any other
        ``#SBATCH`` line...). Empty values are ignored.
    cluster
        submitit cluster; ``"local"`` or ``"debug"`` run the jobs here, for
        tests. Default: SLURM.
    job_name
        Name of the jobs, unless ``resources`` has a ``job_name``.

    Returns
    -------
    list of submitit.Job
        One job per chunk of ``pack`` runs.

    Raises
    ------
    ImportError
        If submitit is not installed.
    RuntimeError
        If SLURM is requested but ``sbatch`` is not available.
    """
    try:
        import submitit
    except ImportError as err:
        raise ImportError(
            "SLURM sweeps need submitit: pip install 'sweeper[slurm]'."
        ) from err

    if cluster is None and shutil.which("sbatch") is None:
        raise RuntimeError(
            "sbatch not found: run on a SLURM login node, or use --local."
        )
    params = dict(resources)
    executor = submitit.AutoExecutor(
        folder=out / "slurm" / "%j", cluster=cluster or "slurm"
    )
    mem_gb = params.pop("mem_gb", 64)
    gpus = int(params.pop("gpus", 1))  # a string from the command line of remote sweeps
    executor.update_parameters(
        name=params.pop("job_name", job_name),
        nodes=nodes if distributed else 1,
        tasks_per_node=gpus if distributed else pack,
        gpus_per_node=gpus,
        cpus_per_task=params.pop("cpus", 8),
        timeout_min=params.pop("time_min", 120),
        **({"mem_gb": mem_gb} if mem_gb else {}),
    )
    if executor.cluster == "slurm":
        slurm = {
            f"slurm_{key}": value
            for key, value in params.items()
            if value not in (None, "", [])
        }
        executor.update_parameters(**slurm)
    pack = 1 if distributed else pack
    chunks = [
        [asdict(run) for run in runs[index : index + pack]]
        for index in range(0, len(runs), pack)
    ]
    n = len(chunks)
    return executor.map_array(run_chunk, chunks, [str(cwd)] * n, [distributed] * n)
