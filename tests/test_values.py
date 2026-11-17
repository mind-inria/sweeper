"""Tests of value expressions and of repeated ``key=values`` options."""

from __future__ import annotations

import pytest

from sweeper.values import expand_values, parse_assignments


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("a,b,c", ["a", "b", "c"]),
        ("1\\,2,3", ["1,2", "3"]),
        ("range(0,10,4)", ["0", "4", "8"]),
        ("range(3)", ["0", "1", "2"]),
        ("range(0,1,0.5)", ["0", "0.5"]),
        ("range(3,0,-1)", ["3", "2", "1"]),
        ("linspace(0,1,5)", ["0", "0.25", "0.5", "0.75", "1"]),
        ("logspace(3,-3,7)", ["1000", "100", "10", "1", "0.1", "0.01", "0.001"]),
        ("0,logspace(-2,-1,2)", ["0", "0.01", "0.1"]),
        (["x", 2, "range(2)"], ["x", "2", "0", "1"]),
        (1e-3, ["0.001"]),
        (1, ["1"]),
    ],
)
def test_expand_values(expr, expected):
    assert expand_values(expr) == expected


def test_expand_glob(tmp_path):
    for name in ("b.dat", "a.dat", "c.txt"):
        (tmp_path / name).touch()
    assert expand_values("glob(*.dat)", tmp_path) == [
        str(tmp_path / "a.dat"),
        str(tmp_path / "b.dat"),
    ]
    with pytest.raises(ValueError, match="matches no file"):
        expand_values("glob(*.nii)", tmp_path)


@pytest.mark.parametrize(
    ("expr", "message"),
    [
        ("linspace(0,1)", "3 arguments"),
        ("range(1,2,3,4)", "1 to 3"),
        ("range(0,1,0)", "step"),
        ("logspace(0,1)", "3 arguments"),
    ],
)
def test_expand_bad_arguments(expr, message):
    with pytest.raises(ValueError, match=message):
        expand_values(expr)


def test_parse_assignments(tmp_path):
    (tmp_path / "a.dat").touch()
    assert parse_assignments(["reg=1,2", "--data=glob(*.dat)"], tmp_path) == {
        "reg": ["1", "2"],
        "data": [str(tmp_path / "a.dat")],
    }
    with pytest.raises(ValueError, match="key=values"):
        parse_assignments(["reg"])
