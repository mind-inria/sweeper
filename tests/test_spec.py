"""Tests of run expansion: grid/zip/set, naming, paths and base-command checks."""

from __future__ import annotations

import pytest

from sweeper import Settings, SweepSpec, expand_runs

BASE = ["cg", "--trajectory", "traj", "--max-iter", "10"]
SETTINGS = Settings(program="nsrec", prefix="-v", output_extension=".nii.gz")


def test_grid_zip_set(tmp_path):
    spec = SweepSpec(
        command=BASE,
        grid={"physics.girf.delay": ["-2e-6", "0"], "reg": ["1", "0.1", "0.01"]},
        zip={"data": ["/d/a.dat", "/d/b.dat"], "physics.girf.order": ["1", "2"]},
        set={"physics.orc.field-map": "{data.parent}/b0/{data.stem}_b0.nii.gz"},
    )
    runs = expand_runs(spec, tmp_path, SETTINGS)
    assert len(runs) == 2 * 3 * 2
    assert len({run.name for run in runs}) == len({run.output for run in runs})
    first = runs[0]
    assert first.params == {
        "physics.girf.delay": "-2e-6",
        "reg": "1",
        "data": "/d/a.dat",
        "physics.girf.order": "1",
        "physics.orc.field-map": "/d/b0/a_b0.nii.gz",
    }
    assert first.argv[: len(BASE)] == BASE
    assert "--physics.girf.delay=-2e-6" in first.argv
    assert first.argv[-1] == f"--output={tmp_path / first.name}.nii.gz"
    assert first.cmd[:3] == ["nsrec", "-v", *BASE[:1]]
    assert first.name.startswith("000_a_")  # data first in the name
    assert all(
        run.params["physics.girf.order"] == "2"
        for run in runs
        if "b.dat" in run.params["data"]
    )


def test_set_nested_template(tmp_path):
    spec = SweepSpec(
        command=BASE,
        grid={"physics.girf.girf-affine": ["ras", "lps"]},
        set={"physics.girf.file": "girf_{physics.girf.girf_affine}_{index}.mat"},
    )
    files = [
        run.params["physics.girf.file"] for run in expand_runs(spec, tmp_path, SETTINGS)
    ]
    assert files == ["girf_ras_0.mat", "girf_lps_1.mat"]


def test_generic_settings(tmp_path):
    """A non-nsrec program can name its output flag, extension and key."""
    settings = Settings(
        program="{python} -m mytool",
        output_option="-o",
        output_aliases=("-o",),
        output_extension="json",
        data_key="input",
    )
    spec = SweepSpec(
        command=["recon"],
        grid={"input": ["a.dat", "b.dat"], "reg": ["1", "2"]},
    )
    runs = expand_runs(spec, tmp_path, settings)
    assert runs[0].name.startswith("000_a_")
    assert runs[0].output.endswith(".json")
    assert f"-o={runs[0].output}" in runs[0].argv
    assert runs[0].cmd[0].endswith("python") or "python" in runs[0].cmd[0]
    assert runs[0].cmd[1:3] == ["-m", "mytool"]


def test_data_key_can_be_disabled(tmp_path):
    settings = Settings(program="tool", data_key=None)
    spec = SweepSpec(command=["run"], grid={"data": ["/d/a.dat", "/d/b.dat"]})
    runs = expand_runs(spec, tmp_path, settings)
    assert runs[0].name.startswith("000_data-a")


def test_data_positional_detected_after_leading_flags(tmp_path):
    spec = SweepSpec(command=["-v", "cg", "x.dat"], grid={"data": ["y.dat"]})
    with pytest.raises(ValueError, match="positional"):
        expand_runs(spec, tmp_path, SETTINGS)


def test_option_values_are_not_mistaken_for_data(tmp_path):
    spec = SweepSpec(
        command=["cg", "--trajectory", "traj.npy"], grid={"data": ["y.dat"]}
    )
    assert len(expand_runs(spec, tmp_path, SETTINGS)) == 1


def test_name_pattern_requires_index(tmp_path):
    settings = Settings(program="tool", name_pattern="{label}")
    spec = SweepSpec(command=["run"], grid={"reg": ["1 2", "1-2"]})
    with pytest.raises(ValueError, match="not unique"):
        expand_runs(spec, tmp_path, settings)


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        (SweepSpec(command=[]), "command to sweep"),
        (SweepSpec(command=[*BASE, "-o", "x"]), "Do not pass"),
        (SweepSpec(command=[*BASE, "--reg", "1"], grid={"reg": ["2"]}), "also set"),
        (SweepSpec(command=["cg", "x.dat"], grid={"data": ["y.dat"]}), "positional"),
        (SweepSpec(command=BASE, zip={"a": ["1"], "b": ["1", "2"]}), "same length"),
        (SweepSpec(command=BASE, set={"a": "{nope}"}), "unknown field"),
    ],
)
def test_invalid_specs(tmp_path, spec, message):
    with pytest.raises(ValueError, match=message):
        expand_runs(spec, tmp_path, SETTINGS)


def test_program_is_required(tmp_path):
    spec = SweepSpec(command=["run"])
    with pytest.raises(ValueError, match="No program"):
        expand_runs(spec, tmp_path, Settings())
