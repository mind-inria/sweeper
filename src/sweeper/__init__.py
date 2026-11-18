"""Reproducible parameter sweeps for any command-line program.

The public API is program independent: choose a :class:`~sweeper.config.Settings`
describing how to invoke your program, then expand a :class:`SweepSpec` into
:class:`Run` objects, or use the ``sweep`` command.

Examples
--------
>>> from sweeper import SweepSpec, expand_runs, settings_for
>>> settings = settings_for("nsrec")
>>> spec = SweepSpec(command=["cg"], grid={"reg": ["1", "0.1"]})
>>> [run.name for run in expand_runs(spec, "out", settings)]  # doctest: +SKIP
['000_reg-1', '001_reg-0.1']
"""

from sweeper._version import __version__
from sweeper.config import Settings, build_command
from sweeper.execution import gpu_ids, run_local, submit_slurm
from sweeper.profiles import PROFILES, settings_for
from sweeper.spec import Run, SweepSpec, expand_runs
from sweeper.values import expand_values, parse_assignments

__all__ = [
    "PROFILES",
    "Run",
    "Settings",
    "SweepSpec",
    "__version__",
    "build_command",
    "expand_runs",
    "expand_values",
    "gpu_ids",
    "parse_assignments",
    "run_local",
    "settings_for",
    "submit_slurm",
]
