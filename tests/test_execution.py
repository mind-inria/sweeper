"""Tests of local execution and submitit submission, with a fake program."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

import sweeper.execution
from sweeper import Settings, SweepSpec, expand_runs, run_local, submit_slurm

BASE = ["cg", "--trajectory", "traj", "--max-iter", "10"]

# Writes the visible GPU to the output file, and fails when reg=bad is swept.
_FAKE = (
    "import os, sys, time; out = sys.argv[-1].split('=', 1)[1]; time.sleep(0.5); "
    "open(out, 'w').write(os.environ.get('CUDA_VISIBLE_DEVICES', '')); "
    "sys.exit(3 if 'reg=bad' in ' '.join(sys.argv) else 0)"
)
FAKE = Settings(program=(sys.executable, "-c", _FAKE))


def test_run_local_packing(tmp_path):
    spec = SweepSpec(command=BASE, grid={"reg": ["1", "2", "3", "4", "bad"]})
    runs = expand_runs(spec, tmp_path, FAKE)
    failures = run_local(runs, tmp_path, gpus=["0", "1"], pack=2)
    assert failures == 1
    gpus = [Path(run.output).read_text() for run in runs]
    assert set(gpus) <= {"0", "1"} and len(set(gpus)) == 2
    assert all(
        Path(run.log).read_text().startswith("$ CUDA_VISIBLE_DEVICES=") for run in runs
    )


def test_submitit_packing(tmp_path):
    """The SLURM code path, with submitit's local executor: `pack` tasks per job."""
    pytest.importorskip("submitit")
    spec = SweepSpec(command=BASE, grid={"reg": ["1", "2", "3", "4", "5"]})
    runs = expand_runs(spec, tmp_path, FAKE)
    jobs = submit_slurm(
        runs, tmp_path, tmp_path, pack=2, resources={"time_min": 5}, cluster="local"
    )
    assert len(jobs) == 3
    results = [job.results() for job in jobs]  # one result per task
    assert [len(result) for result in results] == [2, 2, 2]
    assert sorted(x for result in results for x in result if x != "idle") == sorted(
        run.output for run in runs
    )
    assert all(Path(run.output).exists() for run in runs)


# Writes its rank, world size and local rank next to the output file.
_FAKE_DIST = (
    "import os, sys; out = sys.argv[-1].split('=', 1)[1]; e = os.environ; "
    "open(f\"{out}.{e['RANK']}\", 'w').write(' '.join(e[k] for k in "
    "('RANK', 'WORLD_SIZE', 'LOCAL_RANK', 'MASTER_ADDR', 'MASTER_PORT')))"
)


def test_submitit_distributed(tmp_path):
    """--distributed: one run per job, one process per GPU, torch.distributed setup."""
    pytest.importorskip("submitit")
    spec = SweepSpec(command=BASE, grid={"reg": ["1", "2"]})
    fake = Settings(program=(sys.executable, "-c", _FAKE_DIST))
    runs = expand_runs(spec, tmp_path, fake)
    jobs = submit_slurm(
        runs,
        tmp_path,
        tmp_path,
        pack=4,
        resources={"time_min": 5, "gpus": "2"},
        cluster="local",
        distributed=True,
    )
    assert len(jobs) == 2
    assert [job.results() for job in jobs] == [[run.output] * 2 for run in runs]
    for run in runs:
        ranks = [Path(f"{run.output}.{r}").read_text().split() for r in range(2)]
        assert [r[:3] for r in ranks] == [["0", "2", "0"], ["1", "2", "1"]]
        assert ranks[0][3:] == ranks[1][3:]  # same rendezvous
        assert Path(f"{run.log}.rank1").exists()


def test_slurm_requires_sbatch(tmp_path, monkeypatch):
    """Without --local and without SLURM, fail instead of silently running here."""
    pytest.importorskip("submitit")
    monkeypatch.setattr(sweeper.execution.shutil, "which", lambda name: None)
    runs = expand_runs(SweepSpec(command=BASE), tmp_path, FAKE)
    with pytest.raises(RuntimeError, match="sbatch not found"):
        submit_slurm(runs, tmp_path, tmp_path, pack=1, resources={})


def test_gpu_ids_from_environment(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    assert sweeper.execution.gpu_ids(None) == ["2", "3"]
    assert sweeper.execution.gpu_ids("4, 5") == ["4", "5"]
