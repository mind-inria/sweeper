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
            *BASE,
            program=FAKE_PROGRAM,
            grid=["data=glob(*.dat)", "reg=logspace(0,-1,2)"],
            out=out,
            dry_run=True,
        )
        == 0
    )
    assert "4 runs" in capsys.readouterr().out
    assert not out.exists()  # dry run writes nothing

    code = app.default_command(
        *BASE,
        program=FAKE_PROGRAM,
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
        *BASE,
        program=FAKE_PROGRAM,
        grid=["data=glob(*.dat)", "reg=logspace(0,-1,2)"],
        out=out,
        local=True,
    )
    assert "4 already done" in capsys.readouterr().out


def test_skip_done_can_be_disabled(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "sw"
    out.mkdir()
    (out / "000_reg-1.nii.gz").touch()
    for skip in (True, False):
        capsys.readouterr()
        app.default_command(
            "run",
            program="tool",
            grid=["reg=1,2"],
            out=out,
            skip_done=skip,
            dry_run=True,
        )
        expected = "1 already done" if skip else "0 already done"
        assert expected in capsys.readouterr().out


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
    """A package can bind its own program, prefix, output and environment."""
    embedded = make_app(
        Settings(
            program="tool",
            prefix="-v",
            output_extension=".json",
            data_key="input",
            env_prefix="TOOL",
        ),
        name="sweep",
    )
    embedded.default_command(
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
    monkeypatch.setenv("TOOL_PROGRAM", "tool")
    embedded = make_app(Settings(env_prefix="TOOL"))
    embedded.default_command("run", grid=["reg=1"], out=tmp_path / "o", dry_run=True)
    assert "tool run" in capsys.readouterr().out


def test_missing_program_is_explained(tmp_path, capsys):
    embedded = make_app(Settings(), name="sweep")
    with pytest.raises(ValueError, match="No program to run"):
        embedded.default_command(
            "run", grid=["reg=1"], out=tmp_path / "o", dry_run=True
        )


def test_cyclopts_parsing(capsys):
    """The console entry point parses options, including `--` for the command."""
    result = app(
        [
            "--program",
            "tool",
            "--grid",
            "reg=1,2",
            "--out",
            "unused",
            "--dry-run",
            "--no-skip-done",
            "--data-key",
            "",
            "--",
            "run",
            "--max-iter",
            "3",
        ]
    )
    assert result == 0
    printed = capsys.readouterr().out
    assert "2 runs" in printed and "tool run --max-iter 3" in printed
