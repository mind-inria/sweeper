"""Tests of the program profiles and of how they combine with base settings."""

from __future__ import annotations

import sys

import pytest

from sweeper import PROFILES, Settings, SweepSpec, expand_runs, settings_for
from sweeper.cli import app
from sweeper.profiles import env_prefix_for, program_name


@pytest.mark.parametrize(
    ("program", "name"),
    [
        ("nsrec", "nsrec"),
        ("/opt/bin/nsrec", "nsrec"),
        ("{python} -m nsrec.cli", "nsrec"),
        (("{python}", "-m", "mypkg"), "mypkg"),
        ([sys.executable, "-m", "sparkling.cli"], "sparkling"),
        ("python3 scripts/run_me.py --fast", "run_me"),
        ("{python} -c 'print(1)'", "{python}"),
        ("sparkling-run", "sparkling-run"),
        ("", ""),
    ],
)
def test_program_name(program, name):
    assert program_name(program) == name


@pytest.mark.parametrize(
    ("name", "prefix"),
    [("nsrec", "NSREC"), ("my-tool", "MY_TOOL"), ("a.b--c", "A_B_C"), ("", "")],
)
def test_env_prefix_for(name, prefix):
    assert env_prefix_for(name) == prefix


def test_profiles_are_keyed_by_their_program():
    for name, profile in PROFILES.items():
        assert program_name(profile.program) == name


def test_nsrec_profile():
    settings = settings_for("nsrec")
    assert settings.program == ("nsrec",)
    assert settings.prefix == ("-v",)
    assert settings.output_option == "--output"
    assert set(settings.output_aliases) == {"-o", "--output"}
    assert settings.output_extension == ".nii.gz"
    assert settings.data_key == "data"
    assert settings.env_prefix == "NSREC"
    assert settings.job_name == "nsrec"


def test_profile_found_through_python_module():
    settings = settings_for("{python} -m nsrec.cli")
    assert settings.program == ("{python}", "-m", "nsrec.cli")
    assert settings.output_extension == ".nii.gz"


def test_sparkling_profile(tmp_path):
    settings = settings_for("sparkling-run")
    assert settings.output_option == "--output"
    assert settings.output_extension == ""
    assert settings.data_key is None
    assert settings.env_prefix == "SPARKLING"
    assert settings.job_name == "sparkling"
    runs = expand_runs(
        SweepSpec(command=["--Nc=4"], grid={"Ns": ["513", "1025"]}), tmp_path, settings
    )
    assert [run.cmd for run in runs] == [
        ["sparkling-run", "--Nc=4", "--Ns=513", f"--output={tmp_path}/000_Ns-513"],
        ["sparkling-run", "--Nc=4", "--Ns=1025", f"--output={tmp_path}/001_Ns-1025"],
    ]


def test_generic_defaults():
    settings = settings_for("my-tool")
    assert settings.program == ("my-tool",)
    assert settings.output_option == "--output"
    assert settings.output_extension == ""
    assert settings.data_key == "data"
    assert settings.env_prefix == "MY_TOOL"
    assert settings.job_name == "sweep"


def test_base_settings_override_profile():
    base = Settings(output_extension=".h5", env_prefix="LAB", job_name="mine")
    settings = settings_for("nsrec", base)
    assert settings.output_extension == ".h5"
    assert settings.env_prefix == "LAB"
    assert settings.job_name == "mine"
    assert settings.prefix == ("-v",)  # not set in base: from the profile


def test_base_settings_without_profile():
    base = Settings(program="ignored", prefix="-q", data_key="input")
    settings = settings_for("tool", base)
    assert settings.program == ("tool",)
    assert settings.prefix == ("-q",)
    assert settings.data_key == "input"
    assert settings.env_prefix == "TOOL"


def test_env_reads_profile_prefix_then_sweeper(monkeypatch):
    monkeypatch.setenv("SWEEPER_SLURM_QOS", "fallback")
    monkeypatch.setenv("SPARKLING_SLURM_QOS", "fast")
    monkeypatch.delenv("MY_TOOL_SLURM_QOS", raising=False)
    assert settings_for("sparkling-run").env("SLURM_QOS") == "fast"
    assert settings_for("my-tool").env("SLURM_QOS") == "fallback"


def test_cli_sparkling_dry_run(tmp_path, capsys):
    result = app(
        [
            "--dry-run",
            "--grid",
            "Ns=513,1025",
            "--out",
            str(tmp_path / "x"),
            "sparkling-run",
            "--Nc=4",
        ]
    )
    assert result == 0
    printed = capsys.readouterr().out
    assert "2 runs" in printed
    assert f"sparkling-run --Nc=4 --Ns=513 --output={tmp_path / 'x'}" in printed


def test_cli_options_override_profile(tmp_path, capsys):
    app.default_command(
        "nsrec",
        "cg",
        grid=["reg=1"],
        out=tmp_path / "o",
        output_ext=".h5",
        dry_run=True,
    )
    printed = capsys.readouterr().out
    assert ".h5" in printed and ".nii.gz" not in printed
