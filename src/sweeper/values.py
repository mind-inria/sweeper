r"""Value expressions used by ``--grid``, ``--zip`` and spec files.

A value expression is a comma separated list of literals and generators::

    a,b,c
    range(0, 10, 2)
    linspace(0, 1, 5)
    logspace(-3, 3, 7)      # exponents, base 10
    glob(raw/*.dat)
    0,logspace(-6, -2, 5)   # mixes are allowed

Escape a literal comma as ``\,``.
"""

from __future__ import annotations

import glob as globlib
import math
import re
from pathlib import Path
from typing import Any

__all__ = ["expand_values", "parse_assignments"]

_FUNC = re.compile(r"^(range|linspace|logspace|glob)\((.*)\)$", re.DOTALL)


def _split_top(expr: str) -> list[str]:
    """Split on the commas outside parentheses, keeping escaped commas."""
    items: list[str] = []
    depth, current, i = 0, [], 0
    while i < len(expr):
        char = expr[i]
        if char == "\\" and i + 1 < len(expr) and expr[i + 1] == ",":
            current.append(",")
            i += 2
            continue
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        if char == "," and depth == 0:
            items.append("".join(current))
            current = []
        else:
            current.append(char)
        i += 1
    items.append("".join(current))
    return [item.strip() for item in items if item.strip()]


def _number(text: str) -> int | float:
    text = text.strip()
    try:
        return int(text)
    except ValueError:
        return float(text)


def _format(value: Any) -> str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.10g}"
    return str(value)


def _arange(start: float, stop: float, step: float) -> list[float]:
    """``numpy.arange``-like values, without depending on NumPy."""
    if step == 0:
        raise ValueError("range() step must not be zero.")
    count = math.ceil((stop - start) / step)
    count = max(0, count)
    return [start + index * step for index in range(count)]


def _linspace(start: float, stop: float, num: int) -> list[float]:
    if num < 0:
        raise ValueError("linspace()/logspace() count must be non-negative.")
    if num == 0:
        return []
    if num == 1:
        return [float(start)]
    step = (stop - start) / (num - 1)
    values = [start + index * step for index in range(num)]
    values[-1] = float(stop)  # numpy pins the last point to `stop`
    return values


def expand_values(expr: Any, cwd: Path | None = None) -> list[str]:
    """Expand a value expression (or a list of them) into a list of strings.

    Parameters
    ----------
    expr
        A value expression such as ``"0,logspace(-3,3,7)"``, a list of them, or
        a number (as read from a spec file).
    cwd
        Directory against which relative ``glob(...)`` patterns are resolved.
        Default: the current directory.

    Returns
    -------
    list of str
        The values, formatted as they are passed on the command line (floats
        with up to 10 significant digits, paths made absolute).

    Raises
    ------
    ValueError
        If a generator has the wrong number of arguments, a zero step, or a
        glob pattern matches no file.

    Examples
    --------
    >>> expand_values("0,logspace(-2,-1,2)")
    ['0', '0.01', '0.1']
    >>> expand_values("range(0,10,4)")
    ['0', '4', '8']
    """
    if isinstance(expr, (list, tuple)):
        return [value for item in expr for value in expand_values(item, cwd)]
    if not isinstance(expr, str):
        return [_format(expr)]

    cwd = Path(cwd or Path.cwd())
    values: list[str] = []
    for item in _split_top(expr):
        match = _FUNC.match(item)
        if match is None:
            values.append(item)
            continue
        func, args = match.groups()

        if func == "glob":
            pattern = Path(args.strip()).expanduser()
            pattern = pattern if pattern.is_absolute() else cwd / pattern
            found = sorted(globlib.glob(str(pattern), recursive=True))
            if not found:
                raise ValueError(f"glob({args.strip()}) matches no file in {cwd}.")
            values += [str(Path(path).resolve()) for path in found]
            continue

        numbers = [_number(arg) for arg in args.split(",") if arg.strip()]
        if func == "range":
            if not 1 <= len(numbers) <= 3:
                raise ValueError(f"range() takes 1 to 3 arguments, got {item!r}.")
            if len(numbers) == 1:
                start, stop, step = 0, numbers[0], 1
            elif len(numbers) == 2:
                start, stop = numbers
                step = 1
            else:
                start, stop, step = numbers
            sequence = _arange(start, stop, step)
            integers = all(isinstance(number, int) for number in numbers)
            values += [_format(int(v)) if integers else _format(v) for v in sequence]
        else:
            if len(numbers) != 3:
                raise ValueError(f"{func}() takes 3 arguments, got {item!r}.")
            start, stop, count = numbers
            if func == "linspace":
                sequence = _linspace(start, stop, int(count))
            else:
                sequence = [10.0**v for v in _linspace(start, stop, int(count))]
            values += [_format(value) for value in sequence]
    return values


def parse_assignments(
    items: list[str] | None, cwd: Path | None = None
) -> dict[str, list[str]]:
    """Parse repeated ``key=values`` command-line options into expanded values.

    Parameters
    ----------
    items
        Options such as ``["reg=logspace(3,-3,7)", "data=glob(*.dat)"]``. Leading
        dashes of the keys are removed.
    cwd
        Directory against which relative ``glob(...)`` patterns are resolved.

    Returns
    -------
    dict of str to list of str
        Expanded values by key, in the order of ``items``.

    Raises
    ------
    ValueError
        If an item has no ``=`` or an empty key.

    Examples
    --------
    >>> parse_assignments(["reg=1,2", "--Nc=range(2)"])
    {'reg': ['1', '2'], 'Nc': ['0', '1']}
    """
    out: dict[str, list[str]] = {}
    for item in items or []:
        key, sep, expr = item.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"Expected key=values, got {item!r}.")
        out[key.strip().lstrip("-")] = expand_values(expr, cwd)
    return out
