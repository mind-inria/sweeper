==============================
Profiles and embedding sweeper
==============================

Programs differ in how they take their output, which input is special, and how
their cluster is configured. The sweeper keeps all of this in one frozen
dataclass, :class:`~sweeper.config.Settings`, so its core works for any
program.

Settings
--------

================================  ============================  ===============================
Field                             Generic default               Meaning
================================  ============================  ===============================
``program``                       (none)                        the command starting the program
``prefix``                        (none)                        arguments before the command
``output_option``                 ``--output``                  flag giving each run its output
``output_aliases``                ``-o``, ``--output``          output flags refused in the command
``output_extension``              (none)                        suffix of each output
``data_key``                      ``data``                      key of the input file
``name_pattern``                  ``{index:03d}_{label}``       template of run names
``name_max_length``               120                           longer names get a hash
``path_extensions``               ``.dat``, ``.nii.gz``...      values shortened to their stem
``env_prefix``                    from the program name         prefix of ``*_SLURM_*`` variables
``job_name``                      ``sweep``                     SLURM job name
================================  ============================  ===============================

Profiles of known programs
--------------------------

:data:`sweeper.profiles.PROFILES` maps a program name to its settings, so that
known programs need no flags:

``nsrec``
    ``nsrec -v ... --output=<run>.nii.gz``: INFO logging, NIfTI outputs, the
    ``data`` key for the raw data file, ``NSREC_SLURM_*`` variables and
    ``nsrec`` jobs.
``sparkling-run``
    ``sparkling-run ... --output=<run>``: every run writes a directory
    (``trajectory.npy``, ``metrics.json``, ``config.json``), there is no data
    key, ``SPARKLING_SLURM_*`` variables and ``sparkling`` jobs.

.. code-block:: sh

    sweep --local --grid 'Ns=1025,2049' --grid 'seed=0,1' --out runs \
        sparkling-run --img-size=64,64 --fov=0.23,0.23 --Nc=16

The profile is found from the program name, computed by
:func:`~sweeper.profiles.program_name`: the file name of the executable
(``/opt/bin/nsrec`` is ``nsrec``) or, for a Python interpreter, the top-level
package after ``-m`` (``"{python} -m nsrec.cli"`` is ``nsrec``) or the stem of a
script. Other programs get the generic defaults, with ``env_prefix`` derived
from their name.

Settings are resolved in this order, each step overriding the previous one:

1. the generic defaults;
2. the profile of the program, if any;
3. the base settings of the application (see below), for the fields which
   differ from the generic defaults;
4. the :class:`~sweeper.config.Settings` fields of the spec file;
5. the command-line options ``--output-option``, ``--output-ext``,
   ``--data-key``, ``--name-pattern``, ``--env-prefix`` and ``--job-name``.

Adding a profile
----------------

For a program used often, add an entry to ``PROFILES`` in
``src/sweeper/profiles.py``, keyed by its program name, with a test in
``tests/test_profiles.py``:

.. code-block:: python

    "mytool": Settings(
        program="mytool",
        output_option="--out",
        output_aliases=("--out",),
        output_extension=".json",
        data_key="input",
        env_prefix="MYTOOL",
        job_name="mytool",
    ),

Until then, the same can be given on the command line:

.. code-block:: sh

    sweep --output-option=--out --output-ext .json --data-key input \
          --grid 'input=glob(data/*.h5)' mytool recon

Embedding: a ``sweep`` command for your package
-----------------------------------------------

A package can ship its own variant of the command with
:func:`~sweeper.cli.make_app`, without registering a profile:

.. code-block:: python

    # mypkg/sweep.py
    from sweeper import Settings
    from sweeper.cli import make_app

    app = make_app(
        Settings(program="{python} -m mypkg.cli", output_extension=".json", env_prefix="MYPKG"),
        name="mypkg-sweep",
        help="Sweep mypkg parameters.",
    )

    def main() -> None:
        raise SystemExit(app())

with ``mypkg-sweep = "mypkg.sweep:main"`` in its ``[project.scripts]``. The
options still override the settings. The ``program`` of the base settings is
used when no program is given, e.g. ``mypkg-sweep --spec study.yaml`` with a
spec file which has a ``command`` but no ``program``; on the command line, the
first positional argument is always the program.

From Python
-----------

The same core is available without the command line:

.. code-block:: python

    from pathlib import Path

    from sweeper import SweepSpec, expand_runs, expand_values, run_local, settings_for

    settings = settings_for("mytool")
    spec = SweepSpec(
        command=["recon", "--max-iter", "30"],
        grid={"reg": expand_values("logspace(0,-2,3)"), "data": ["a.dat", "b.dat"]},
    )
    runs = expand_runs(spec, "sweeps/reg", settings)
    for run in runs:
        print(run.name, run.cmd)
    failures = run_local(runs, Path.cwd(), gpus=["0"], pack=2)

:func:`~sweeper.execution.submit_slurm` submits the same runs to SLURM, and
:func:`~sweeper.manifest.write_manifest` writes ``manifest.csv`` and
``sweep.json``.
