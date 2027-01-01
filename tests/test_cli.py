"""Tests of the command-line interface: expansion, manifest, resume and embedding."""

from __future__ import annotations

import csv
import shlex
import sys
from pathlib import Path

import pytest

from sweeper.cli import app, make_app
from sweeper.config import Settings

BASE = ["cg", "--trajectory", "traj", "--max-iter", "10"]

_FAKE = (
    "import os, sys, time; out = sys.argv[-1].split('=', 1)[1]; time.sleep(0.5); "
    "open(out, 'w').write(os.environ.get('CUDA_VISIBLE_DEVICES', '')); "
    "sys.exit(3 if 'reg=bad' in ' '.join(sys.argv) else 0)"
)
FAKE_PROGRAM = f"{shlex.quote(sys.executable)} -c {shlex.quote(_FAKE)}"


@pytest.fixture(autouse=True)
def _no_program_env(monkeypatch):
    """Do not let a SWEEPER_PROGRAM from the developer's shell leak into tests."""
    monkeypatch.delenv("SWEEPER_PROGRAM", raising=False)


def test_cli_dry_run_and_manifest(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a.dat").touch()
    (tmp_path / "b.dat").touch()
    out = tmp_path / "sw"
    assert (
        app.default_command(
            FAKE_PROGRAM,
            *BASE,
            grid=["data=glob(*.dat)", "reg=logspace(0,-1,2)"],
            out=out,
            dry_run=True,
        )
        == 0
    )
    assert "4 runs" in capsys.readouterr().out
    assert not out.exists()  # dry run writes nothing

    code = app.default_command(
        FAKE_PROGRAM,
        *BASE,
        grid=["data=glob(*.dat)", "reg=logspace(0,-1,2)"],
        out=out,
        local=True,
        gpus="0",
        pack=2,
    )
    assert code == 0
    with open(out / "manifest.csv") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 4 and all(Path(row["output"]).exists() for row in rows)
    assert rows[0]["command"].startswith(shlex.quote(sys.executable))
    meta = (out / "sweep.json").read_text()
    assert '"sweeper"' in meta and '"environment"' in meta and '"program"' in meta

    # resuming skips the finished runs
    capsys.readouterr()
    app.default_command(
        FAKE_PROGRAM,
        *BASE,
        grid=["data=glob(*.dat)", "reg=logspace(0,-1,2)"],
        out=out,
        local=True,
    )
    assert "4 already done" in capsys.readouterr().out


def test_skip_done_can_be_disabled(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "sw"
    out.mkdir()
    (out / "000_reg-1").touch()  # generic programs have no output suffix
    for skip in (True, False):
        capsys.readouterr()
        app.default_command(
            "tool",
            "run",
            grid=["reg=1,2"],
            out=out,
            skip_done=skip,
            dry_run=True,
        )
        expected = "1 already done" if skip else "0 already done"
        assert expected in capsys.readouterr().out


def test_nsrec_profile(tmp_path, monkeypatch, capsys):
    """`sweep nsrec ...` needs no nsrec-specific flags."""
    monkeypatch.chdir(tmp_path)
    app.default_command(
        "nsrec", *BASE, grid=["reg=1,2"], out=tmp_path / "o", dry_run=True
    )
    printed = capsys.readouterr().out
    assert "2 runs" in printed
    assert printed.count(".nii.gz") == 2
    assert "nsrec -v cg --trajectory traj --max-iter 10" in printed


def test_spec_file_with_cli_override(tmp_path, monkeypatch, capsys):
    pytest.importorskip("yaml")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "spec.yaml").write_text(
        "program: tool\n"
        "command: cg --trajectory traj --max-iter 10\n"
        "grid:\n  reg: logspace(1,-1,3)\n  physics.girf.order: [1, 2]\n"
        "pack: 3\n"
    )
    app.default_command(
        spec=tmp_path / "spec.yaml", grid=["reg=5"], out=tmp_path / "o", dry_run=True
    )
    printed = capsys.readouterr().out
    assert "2 runs" in printed and "3 per GPU" in printed and "--reg=5" in printed


def test_embedded_app_settings(tmp_path, capsys):
    """A package can bind its own prefix, output and environment."""
    embedded = make_app(
        Settings(
            prefix="-v",
            output_extension=".json",
            data_key="input",
            env_prefix="TOOL",
        ),
        name="sweep",
    )
    embedded.default_command(
        "tool",
        "run",
        grid=["input=a.dat,b.dat", "reg=1,2"],
        out=tmp_path / "o",
        dry_run=True,
    )
    printed = capsys.readouterr().out
    assert "4 runs" in printed
    assert "tool -v run" in printed
    assert printed.count(".json") == 4
    assert "input-a" not in printed  # the data key is shortened to its stem


def test_program_from_environment(tmp_path, monkeypatch, capsys):
    """A spec without `program` can take it from SWEEPER_PROGRAM."""
    monkeypatch.setenv("SWEEPER_PROGRAM", "tool")
    spec = tmp_path / "spec.json"
    spec.write_text('{"command": "run --max-iter 3"}')
    app.default_command(spec=spec, grid=["reg=1"], out=tmp_path / "o", dry_run=True)
    assert "tool run --max-iter 3" in capsys.readouterr().out


def test_missing_program_is_explained(capsys):
    with pytest.raises(ValueError, match="Give the program to sweep"):
        app.default_command(grid=["reg=1"], dry_run=True)


def test_cyclopts_parsing(capsys):
    """The console entry point takes the program first and parses options."""
    result = app(
        [
            "nsrec",
            "cg",
            "--max-iter",
            "3",
            "--grid",
            "reg=1,2",
            "--out",
            "unused",
            "--dry-run",
            "--no-skip-done",
        ]
    )
    assert result == 0
    printed = capsys.readouterr().out
    assert "2 runs" in printed and "nsrec -v cg --max-iter 3" in printed


def test_double_dash_protects_program_options(capsys):
    """Options belonging to the program go after `--`, so sweep does not take them."""
    result = app(["--dry-run", "--grid", "reg=1", "mytool", "--", "run", "--local"])
    assert result == 0
    assert "mytool run --local" in capsys.readouterr().out


def test_output_option_override(capsys):
    result = app(
        [
            "--output-option=--out",
            "--output-ext",
            ".json",
            "--grid",
            "reg=1",
            "--dry-run",
            "mytool",
            "run",
        ]
    )
    assert result == 0
    printed = capsys.readouterr().out
    assert "mytool run --reg=1 --out=" in printed and "--out=unused" not in printed
    assert printed.count(".json") == 1


def test_slurm_setup_and_extra_options(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TOOL_SLURM_SETUP", "module load ignored")
    seen = {}

    class Job:
        job_id = "123_0"

    def fake_submit(todo, cwd, out, pack, resources, job_name, **kwargs):
        seen.update(resources, runs=len(todo), pack=pack, job_name=job_name)
        return [Job()]

    monkeypatch.setattr("sweeper.cli.submit_slurm", fake_submit)
    spec = tmp_path / "study.yaml"
    spec.write_text(
        "resources:\n  setup: |\n    module purge\n    module load cuda\n"
        "  slurm:\n    wckey: from-spec\n    hint: nomultithread\n"
    )
    code = app(
        [
            "--spec",
            str(spec),
            "--zip",
            "Nc=20,30,40",
            "--zip",
            "center.seed=20000,30000,40000",
            "--pack",
            "3",
            "--constraint",
            "h100",
            "--slurm",
            "wckey=mine",
            "--slurm",
            "exclusive",
            "tool",
            "run",
        ]
    )
    assert code == 0
    assert seen["runs"] == 3 and seen["pack"] == 3
    assert seen["setup"] == ["module purge", "module load cuda"]
    assert seen["constraint"] == "h100"
    assert seen["additional_parameters"] == {
        "wckey": "mine",
        "hint": "nomultithread",
        "exclusive": True,
    }
    code = app(
        [
            "--out",
            "other",
            "--setup",
            "source env/bin/activate",
            "--grid",
            "a=1",
            "tool",
            "run",
        ]
    )
    assert seen["setup"] == ["source env/bin/activate"]
    assert seen["additional_parameters"] is None
    assert "Submitted 1 jobs: 123" in capsys.readouterr().out
