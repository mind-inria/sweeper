"""Profiles of known programs, so that they need no sweeper flags.

A profile is a :class:`~sweeper.config.Settings` registered in :data:`PROFILES`
under the name of a program. :func:`settings_for` finds the profile of the
program to sweep, from the way it is invoked (``nsrec``, ``/opt/bin/nsrec`` and
``"{python} -m nsrec.cli"`` all give ``nsrec``), and combines it with the base
settings of the application. A program without a profile gets the generic
defaults, with the environment prefix derived from its name.

Add an entry to :data:`PROFILES` for another program which should work without
flags; command-line options and spec files still override every field.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import fields
from pathlib import PurePath

from sweeper.config import Settings

__all__ = ["PROFILES", "env_prefix_for", "program_name", "settings_for"]

PROFILES: dict[str, Settings] = {
    # Non-Cartesian MRI reconstruction: `nsrec -v cg ... --output=x.nii.gz`.
    "nsrec": Settings(
        program="nsrec",
        prefix=("-v",),
        output_option="--output",
        output_aliases=("-o", "--output"),
        output_extension=".nii.gz",
        data_key="data",
        env_prefix="NSREC",
        job_name="nsrec",
    ),
    # SPARKLING trajectories (mind-inria/sparkling): `--output` is a directory.
    "sparkling-run": Settings(
        program="sparkling-run",
        output_option="--output",
        output_aliases=("-o", "--output"),
        output_extension="",
        data_key=None,
        env_prefix="SPARKLING",
        job_name="sparkling",
    ),
}
"""Settings of the known programs, by program name (see :func:`program_name`)."""


def _tokens(program: str | Sequence[str]) -> tuple[str, ...]:
    return Settings(program=program).program


def _is_python(token: str) -> bool:
    return token == "{python}" or PurePath(token).name.startswith("python")


def program_name(program: str | Sequence[str]) -> str:
    """Name of the program started by a command prefix.

    Parameters
    ----------
    program
        Command starting the program, as a shell string or as tokens.

    Returns
    -------
    str
        The file name of the executable (``nsrec`` for ``/opt/bin/nsrec``). For a
        Python interpreter, the top-level package of ``-m package.module`` or the
        stem of a ``script.py``. Empty if ``program`` is empty.

    Examples
    --------
    >>> program_name("nsrec")
    'nsrec'
    >>> program_name("{python} -m mypkg.cli")
    'mypkg'
    >>> program_name(["/usr/bin/python3", "tools/run_me.py"])
    'run_me'
    """
    tokens = _tokens(program)
    if not tokens:
        return ""
    if _is_python(tokens[0]):
        rest = list(tokens[1:])
        if "-m" in rest[:-1]:
            return rest[rest.index("-m") + 1].split(".")[0]
        if rest and rest[0].endswith(".py"):
            return PurePath(rest[0]).stem
    return PurePath(tokens[0]).name


def env_prefix_for(name: str) -> str:
    """Environment prefix derived from a program name.

    Parameters
    ----------
    name
        Program name, as returned by :func:`program_name`.

    Returns
    -------
    str
        ``name`` in capitals, with every run of other characters than letters
        and digits replaced by ``_``: ``my-tool`` gives ``MY_TOOL``, so that
        ``MY_TOOL_SLURM_PARTITION`` is read.

    Examples
    --------
    >>> env_prefix_for("my-tool")
    'MY_TOOL'
    """
    return re.sub(r"[^A-Z0-9]+", "_", name.upper()).strip("_")


def settings_for(
    program: str | Sequence[str], base_settings: Settings | None = None
) -> Settings:
    """Return the settings to run ``program``: its profile and base settings.

    Parameters
    ----------
    program
        Command starting the program, e.g. ``"nsrec"`` or
        ``"{python} -m mypkg.cli"``. It becomes the ``program`` of the result.
    base_settings
        Settings of the application, e.g. those given to
        :func:`sweeper.cli.make_app`. Their fields which differ from the
        :class:`~sweeper.config.Settings` defaults take precedence over the
        profile of the program; the other fields come from the profile, if the
        program has one in :data:`PROFILES`.

    Returns
    -------
    sweeper.config.Settings
        The combined settings. If neither the base settings nor the profile set
        ``env_prefix``, it is derived from the program name with
        :func:`env_prefix_for`.

    Examples
    --------
    >>> settings_for("nsrec").output_extension
    '.nii.gz'
    >>> settings_for("mytool").env_prefix
    'MYTOOL'
    >>> settings_for("nsrec", Settings(output_extension=".h5")).output_extension
    '.h5'
    """
    base = base_settings or Settings()
    name = program_name(program)
    changes: dict[str, object] = {}
    profile = PROFILES.get(name)
    if profile is not None:
        defaults = Settings()
        for settings_field in fields(Settings):
            key = settings_field.name
            if key != "program" and getattr(base, key) == getattr(defaults, key):
                changes[key] = getattr(profile, key)
    changes["program"] = program
    settings = base.replace(**changes)
    if not settings.env_prefix:
        settings = settings.replace(env_prefix=env_prefix_for(name))
    return settings
