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
from dataclasses import dataclass, replace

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


def _as_tokens(value: str | list[str] | tuple[str, ...]) -> tuple[str, ...]:
    """A command prefix, given either as a shell string or as a token list."""
    if isinstance(value, str):
        return tuple(shlex.split(value))
    return tuple(value)


def _as_extensions(
    value: str | list[str] | tuple[str, ...],
) -> tuple[str, ...]:
    if isinstance(value, str):
        return tuple(part.strip() for part in value.split(",") if part.strip())
    return tuple(value)


@dataclass(frozen=True)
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
        for another tool. The generic default is no suffix.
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
        to their stem in run names, as ``.nii.gz``/``.dat`` are for nsrec.
    env_prefix
        Prefix of the environment variables used for SLURM defaults, e.g.
        ``NSREC`` reads ``NSREC_SLURM_PARTITION``. When empty it is derived from the
        program name, with ``SWEEPER_*`` as a fallback for every program.
    job_name
        Default SLURM job name.
    """

    program: tuple[str, ...] = ()
    prefix: tuple[str, ...] = ()
    output_option: str = "--output"
    output_aliases: tuple[str, ...] = ("-o", "--output")
    output_extension: str = ""
    data_key: str | None = "data"
    name_pattern: str = "{index:03d}_{label}"
    name_max_length: int = 120
    path_extensions: tuple[str, ...] = DEFAULT_PATH_EXTENSIONS
    env_prefix: str = ""
    job_name: str = "sweep"

    def __post_init__(self) -> None:
        object.__setattr__(self, "program", _as_tokens(self.program))
        object.__setattr__(self, "prefix", _as_tokens(self.prefix))
        object.__setattr__(self, "output_aliases", _as_tokens(self.output_aliases))
        object.__setattr__(
            self, "path_extensions", _as_extensions(self.path_extensions)
        )
        extension = self.output_extension
        if extension and not extension.startswith("."):
            object.__setattr__(self, "output_extension", f".{extension}")
        if self.data_key == "":
            object.__setattr__(self, "data_key", None)

    @classmethod
    def from_env(cls) -> Settings:
        """Settings with ``SWEEPER_PROGRAM`` as the default program."""
        program = os.environ.get("SWEEPER_PROGRAM")
        return cls(program=program) if program else cls()

    def env(self, name: str, default: str | None = None) -> str | None:
        """Read ``<ENV_PREFIX>_<name>``, falling back to ``SWEEPER_<name>``."""
        if self.env_prefix:
            value = os.environ.get(f"{self.env_prefix}_{name}")
            if value is not None:
                return value
        return os.environ.get(f"SWEEPER_{name}", default)

    def replace(self, **changes: object) -> Settings:
        """A copy with changed fields (accepts strings for token fields)."""
        return replace(self, **changes)


def build_command(settings: Settings, argv: list[str]) -> list[str]:
    """The full command line executing ``argv`` with ``settings.program``."""
    if not settings.program:
        raise ValueError(
            "No program to run: give it as the first argument "
            "(e.g. `sweep nsrec ...`) or set SWEEPER_PROGRAM."
        )
    program = [token.replace("{python}", sys.executable) for token in settings.program]
    return [*program, *settings.prefix, *argv]
