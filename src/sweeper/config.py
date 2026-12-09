"""Settings that adapt the sweeper to a particular command-line program.

The sweeper itself knows how to expand values, build runs, write manifests and
execute commands. Everything program specific (how to invoke it, which flag names
its output, which input key is special, which environment variables configure
SLURM) lives in :class:`Settings`, so the same package can drive any CLI.
"""

from __future__ import annotations

import os
import shlex
import sys
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

__all__ = ["DEFAULT_PATH_EXTENSIONS", "Settings", "build_command"]

DEFAULT_PATH_EXTENSIONS = (
    ".dat",
    ".dcm",
    ".h5",
    ".hdf5",
    ".mat",
    ".mrd",
    ".nii",
    ".nii.gz",
    ".npy",
    ".npz",
    ".tif",
    ".tiff",
)
"""Suffixes of the values shortened to their stem in run names."""


def _as_tokens(value: str | Sequence[str]) -> tuple[str, ...]:
    """Return a command prefix, given either as a shell string or as tokens."""
    if isinstance(value, str):
        return tuple(shlex.split(value))
    return tuple(value)


def _as_extensions(value: str | Sequence[str]) -> tuple[str, ...]:
    """Return suffixes, given either as a comma separated string or as a list."""
    if isinstance(value, str):
        return tuple(part.strip() for part in value.split(",") if part.strip())
    return tuple(value)


@dataclass(frozen=True, init=False)
class Settings:
    """How to invoke and organise runs of one program.

    Parameters
    ----------
    program
        Command that starts the program, as tokens or as a shell string, e.g.
        ``("nsrec",)`` or ``"{python} -m mypkg.cli"``. ``{python}`` is replaced by
        the interpreter executing the sweeper, which keeps runs reproducible when
        several virtual environments are installed.
    prefix
        Arguments inserted between ``program`` and the base command, e.g. ``-v``.
    output_option
        Flag used to pass the output path to the program.
    output_aliases
        Extra spellings of the output flag, rejected in the base command.
    output_extension
        Suffix of each run's output file, e.g. ``.nii.gz`` for nsrec or ``.json``
        for another tool. The generic default is no suffix. A missing leading dot
        is added.
    data_key
        Swept key that holds the input file. It is ordered first in run names and
        cannot also be given positionally in the base command. Empty/``None``
        disables both behaviours.
    name_pattern
        ``str.format`` template of the output stem; available fields are ``index``
        and ``label``.
    name_max_length
        Run names longer than this are truncated with a content hash.
    path_extensions
        Values ending in one of these suffixes are treated as paths and shortened
        to their stem in run names, as ``.nii.gz``/``.dat`` are for nsrec. A
        string is split on commas.
    env_prefix
        Prefix of the environment variables used for SLURM defaults, e.g.
        ``NSREC`` reads ``NSREC_SLURM_PARTITION``. When empty, only the
        ``SWEEPER_*`` variables are read; :func:`~sweeper.profiles.settings_for`
        derives it from the program name.
    job_name
        Default SLURM job name.

    Notes
    -----
    The token fields (``program``, ``prefix``, ``output_aliases`` and
    ``path_extensions``) accept strings and are always stored as tuples of
    strings, so settings are hashable and compare by value.
    """

    program: tuple[str, ...]
    prefix: tuple[str, ...]
    output_option: str
    output_aliases: tuple[str, ...]
    output_extension: str
    data_key: str | None
    name_pattern: str
    name_max_length: int
    path_extensions: tuple[str, ...]
    env_prefix: str
    job_name: str

    def __init__(
        self,
        program: str | Sequence[str] = (),
        prefix: str | Sequence[str] = (),
        output_option: str = "--output",
        output_aliases: str | Sequence[str] = ("-o", "--output"),
        output_extension: str = "",
        data_key: str | None = "data",
        name_pattern: str = "{index:03d}_{label}",
        name_max_length: int = 120,
        path_extensions: str | Sequence[str] = DEFAULT_PATH_EXTENSIONS,
        env_prefix: str = "",
        job_name: str = "sweep",
    ) -> None:
        if output_extension and not output_extension.startswith("."):
            output_extension = f".{output_extension}"
        values = {
            "program": _as_tokens(program),
            "prefix": _as_tokens(prefix),
            "output_option": output_option,
            "output_aliases": _as_tokens(output_aliases),
            "output_extension": output_extension,
            "data_key": data_key or None,
            "name_pattern": name_pattern,
            "name_max_length": int(name_max_length),
            "path_extensions": _as_extensions(path_extensions),
            "env_prefix": env_prefix,
            "job_name": job_name,
        }
        for key, value in values.items():
            object.__setattr__(self, key, value)

    @classmethod
    def from_env(cls) -> Settings:
        """Create settings with ``SWEEPER_PROGRAM`` as the default program.

        Returns
        -------
        Settings
            The generic settings, with ``program`` read from the
            ``SWEEPER_PROGRAM`` environment variable when it is set.
        """
        program = os.environ.get("SWEEPER_PROGRAM")
        return cls(program=program) if program else cls()

    def env(self, name: str, default: str | None = None) -> str | None:
        """Read ``<ENV_PREFIX>_<name>``, falling back to ``SWEEPER_<name>``.

        Parameters
        ----------
        name
            Name of the variable without its prefix, e.g. ``SLURM_PARTITION``.
        default
            Value returned when neither variable is set.

        Returns
        -------
        str or None
            The value of the first variable which is set, or ``default``.
        """
        if self.env_prefix:
            value = os.environ.get(f"{self.env_prefix}_{name}")
            if value is not None:
                return value
        return os.environ.get(f"SWEEPER_{name}", default)

    def replace(self, **changes: Any) -> Settings:
        """Return a copy with changed fields.

        Parameters
        ----------
        **changes
            New values of fields, with the same conversions as the constructor
            (token fields accept strings).

        Returns
        -------
        Settings
            The modified copy.
        """
        return replace(self, **changes)


def build_command(settings: Settings, argv: list[str]) -> list[str]:
    """Build the full command line executing ``argv`` with ``settings.program``.

    Parameters
    ----------
    settings
        Settings giving the program and the prefix arguments.
    argv
        Arguments of one run, after the prefix.

    Returns
    -------
    list of str
        ``program + prefix + argv``, with ``{python}`` replaced by the current
        interpreter.

    Raises
    ------
    ValueError
        If ``settings.program`` is empty.
    """
    if not settings.program:
        raise ValueError(
            "No program to run: give it as the first argument "
            "(e.g. `sweep nsrec ...`) or set SWEEPER_PROGRAM."
        )
    program = [token.replace("{python}", sys.executable) for token in settings.program]
    return [*program, *settings.prefix, *argv]
