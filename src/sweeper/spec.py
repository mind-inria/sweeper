"""Turn a base command plus values to vary into the list of runs to execute."""

from __future__ import annotations

import hashlib
import itertools
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from sweeper.config import Settings, build_command


class _Val(str):
    """A value usable in ``--set`` templates, with path helpers: ``{data.stem}``."""

    @property
    def path(self) -> Path:
        return Path(self)

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def stem(self) -> str:
        name = self.path.name
        for suffix in (".nii.gz", ".tar.gz"):
            if name.endswith(suffix):
                return name[: -len(suffix)]
        return self.path.stem

    @property
    def parent(self) -> str:
        return str(self.path.parent)

    @property
    def suffix(self) -> str:
        return self.path.suffix


def _context(params: dict[str, str], index: int) -> dict[str, Any]:
    """Nested namespaces for ``str.format``: dotted keys, dashes as ``_``."""
    tree: dict[str, Any] = {}
    for key, value in params.items():
        parts = key.replace("-", "_").split(".")
        node = tree
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = _Val(value)

    def wrap(value: Any) -> Any:
        if isinstance(value, dict):
            return SimpleNamespace(**{k: wrap(v) for k, v in value.items()})
        return value

    return {"index": index, **{k: wrap(v) for k, v in tree.items()}}


def _short(key: str, value: str, settings: Settings) -> str:
    """A short, filesystem-safe label for one swept key and value."""
    label = key.split(".")[-1]
    looks_like_path = (
        os.sep in value or "/" in value or value.endswith(settings.path_extensions)
    )
    if looks_like_path:
        value = _Val(value).stem
    text = re.sub(
        r"[^A-Za-z0-9.+-]+",
        "-",
        value if label and label == settings.data_key else f"{label}-{value}",
    )
    return text.strip("-")


@dataclass
class Run:
    """One command line of a sweep, with the paths of its output and log."""

    index: int
    name: str
    params: dict[str, str]
    argv: list[str]
    output: str
    log: str
    cmd: list[str] = field(default_factory=list)
    """Executed command: ``settings.program`` plus ``argv``."""


@dataclass
class SweepSpec:
    """The program-independent definition of a sweep."""

    command: list[str] = field(default_factory=list)
    grid: dict[str, list[str]] = field(default_factory=dict)
    zip: dict[str, list[str]] = field(default_factory=dict)
    set: dict[str, str] = field(default_factory=dict)


def _check_base(command: list[str], keys: list[str], settings: Settings) -> None:
    if not command:
        raise ValueError(
            "Give the command to sweep after the program, e.g. "
            "`sweep nsrec cg data.dat --max-iter 30`."
        )
    flags = {tok.split("=", 1)[0] for tok in command if tok.startswith("-")}
    output_flags = {settings.output_option, *settings.output_aliases}
    if flags & output_flags:
        options = "/".join(sorted(output_flags))
        raise ValueError(f"Do not pass {options}: the sweep names every output itself.")
    clash = [key for key in keys if f"--{key}" in flags]
    if clash:
        raise ValueError(f"Swept keys also set in the base command: {clash}.")
    if settings.data_key in keys:
        tokens = list(command)
        while tokens and tokens[0].startswith("-"):
            tokens.pop(0)
        if len(tokens) > 1 and not tokens[1].startswith("-"):
            raise ValueError(
                f"`{settings.data_key}` is swept: remove the positional input file "
                "from the base command."
            )


def _all(spec: SweepSpec, key: str) -> list[str]:
    return spec.grid.get(key) or spec.zip.get(key) or []


def expand_runs(
    spec: SweepSpec, out: Path | str, settings: Settings | None = None
) -> list[Run]:
    """All the runs of a sweep: product of the grid axes and of the zipped group."""
    settings = settings or Settings.from_env()
    out = Path(out)
    lengths = {len(values) for values in spec.zip.values()}
    if len(lengths) > 1:
        raise ValueError(
            f"--zip values must have the same length, got {sorted(lengths)}."
        )
    swept = list(spec.grid) + list(spec.zip) + list(spec.set)
    _check_base(spec.command, swept, settings)

    axes = [[{key: value} for value in values] for key, values in spec.grid.items()]
    if spec.zip:
        count = lengths.pop()
        axes.append(
            [
                {key: values[index] for key, values in spec.zip.items()}
                for index in range(count)
            ]
        )
    varying = [key for key in [*spec.grid, *spec.zip] if len(_all(spec, key)) > 1]
    if settings.data_key in varying:
        varying.remove(settings.data_key)
        varying.insert(0, settings.data_key)

    runs: list[Run] = []
    for index, combo in enumerate(itertools.product(*axes) if axes else [()]):
        params: dict[str, str] = {}
        for part in combo:
            params |= part
        for key, template in spec.set.items():
            try:
                params[key] = template.format(**_context(params, index))
            except (KeyError, AttributeError) as err:
                raise ValueError(
                    f"--set {key}={template!r}: unknown field {err}."
                ) from err
        label = "_".join(_short(key, params[key], settings) for key in varying) or "run"
        try:
            name = settings.name_pattern.format(index=index, label=label)
        except (KeyError, IndexError) as err:
            raise ValueError(
                f"name_pattern {settings.name_pattern!r}: unknown field {err}."
            ) from err
        if len(name) > settings.name_max_length:
            name = name[:100] + "-" + hashlib.sha1(name.encode()).hexdigest()[:8]
        output = str(out / f"{name}{settings.output_extension}")
        argv = [*spec.command]
        argv += [f"--{key}={value}" for key, value in params.items()]
        argv += [f"{settings.output_option}={output}"]
        log = str(out / "logs" / f"{name}.log")
        runs.append(
            Run(
                index=index,
                name=name,
                params=params,
                argv=argv,
                output=output,
                log=log,
                cmd=build_command(settings, argv),
            )
        )

    names = [run.name for run in runs]
    if len(set(names)) != len(names):
        raise ValueError(
            "Run names are not unique: give name_pattern an `{index}` field or make "
            "the swept values distinguishable."
        )
    return runs
