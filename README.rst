=====
sweep
=====

Run **any** command-line program once for every combination of values, locally
or as a SLURM job array, with a reproducible record of what ran.

``sweep`` was extracted from ``nsrec sweep`` so that the same, versioned
machinery can drive any package. The target package needs **no changes**: the
sweeper only runs its CLI as a subprocess, so every run is exactly the command
you would type by hand.

.. code-block:: sh

    sweep --grid 'data=glob(raw_data/*.dat)' \
          --grid 'reg=logspace(3,-3,7)' \
          --set  'physics.orc.field-map=../b0/{data.stem}_b0.nii.gz' \
          --pack 4 --out sweeps/reg --local \
          nsrec cg --trajectory traj --max-iter 30

The program (``nsrec`` above) is the first positional argument; the rest is the
command to repeat. Each run gets one ``--key=value`` per swept key and an output
option, e.g. ``nsrec -v cg --trajectory traj --max-iter 30
--data=/abs/raw_data/a.dat --reg=1000 --physics.orc.field-map=../b0/a_b0.nii.gz
--output=/abs/sweeps/reg/000_a_reg-1000.nii.gz``.

Install
=======

.. code-block:: sh

    # core (cyclopts)
    pip install git+https://github.com/mind-inria/sweeper
    # + submitit (SLURM) + pyyaml (YAML specs)
    pip install "sweeper[all] @ git+https://github.com/mind-inria/sweeper"

From a clone, ``pip install -e '.[all]'``, or with
`uv <https://docs.astral.sh/uv/>`_, ``uv sync --all-extras``. Python 3.11 or
later is required.

This installs the ``sweep`` command (and the equivalent ``sweeper`` alias).

Concepts
========

================================  ==============================================================
Option / argument                 Meaning
================================  ==============================================================
``PROGRAM`` (first argument)      Program to run, e.g. ``nsrec`` or ``"{python} -m mypkg.cli"``.
                                  Can also come from ``--spec`` or ``SWEEPER_PROGRAM``.
``COMMAND...``                    The command to repeat, after the program.
``--grid key=values``             Repeatable; keys are combined as a Cartesian product.
``--zip key=values``              Repeatable; values change together and must have the same
                                  length.
``--set key=template``            A per-run value computed from the others.
``--pack k``                      ``k`` runs share one GPU: ``k`` tasks of one SLURM job, or
                                  ``k`` local processes per GPU.
``--local``                       Run here instead of submitting to SLURM.
``--dry-run``                     Print the commands without running anything.
``--spec FILE``                   Read the sweep from YAML, TOML or JSON; CLI options override
                                  it.
``--out DIR`` / ``-o DIR``        Where outputs, logs and the manifest go. Default
                                  ``sweep_<date>``.
================================  ==============================================================

Keys are option names of the command without their dashes
(``physics.smaps.calib-width``); each run passes them as ``--key=value``. The
*data key* (``data`` by default) holds the input file: it comes first in run
names and is shortened to the file stem, so it must not also be given
positionally in the command. The output option is added by the sweeper, so do
not pass it in the command.

Sweeper options may appear before or after the command. If the command itself
has an option with the same name as a sweeper option, put ``--`` before the
command so the rest is passed through untouched:

.. code-block:: sh

    sweep --dry-run --grid 'reg=1,2' mytool -- run --local

Values
======

.. code-block:: text

    a,b,c                         literal values (escape a comma as \,)
    range(0,10,2)                 start, stop [, step] - like numpy.arange
    linspace(0,1,5)               start, stop, count - like numpy.linspace
    logspace(-3,3,7)              exponents, base 10 - like numpy.logspace
    glob(raw/*.dat)               sorted matching paths, made absolute
    0,logspace(-6,-2,5)           mixes of the above

Quote expressions containing ``*`` or parentheses in the shell.

Per-run templates
=================

``--set`` computes a value for each run with ``str.format``:

.. code-block:: sh

    --set 'physics.orc.field-map=../b0/{data.stem}_b0.nii.gz'
    --set 'physics.smaps.source=../smaps/{data.stem}_smaps.nii'

Available: every swept key (dotted keys become nested attributes, dashes become
underscores), ``{index}``, and path helpers on values: ``{data.path}``,
``{data.name}``, ``{data.stem}``, ``{data.parent}``, ``{data.suffix}``.

What a sweep writes
===================

.. code-block:: text

    sweeps/reg/
    ├── 000_a_reg-1000.nii.gz     one output per run
    ├── 001_a_reg-100.nii.gz
    ├── logs/                     full stdout+stderr of each run
    │   └── 000_a_reg-1000.log
    ├── slurm/                    submitit files of each job (SLURM only)
    ├── manifest.csv              index, name, output, log, values and command per run
    └── sweep.json                the spec, settings, resources, job ids and environment

``sweep.json`` records the cwd, the exact program and settings, the sweeper and
Python versions, the Python executable, platform, hostname, and the git
commit/dirty state of the working directory. With ``manifest.csv`` this is
enough to reconstruct a sweep. Finished runs (existing outputs) are skipped, so
re-running resumes a sweep; use ``--no-skip-done`` to run everything again.

SLURM
=====

Without ``--local``, the sweeper submits one job array with ``submitit``;
``--pack k`` puts ``k`` runs in each job, one task each, sharing ``--gpus``
GPUs.

Defaults are read from environment variables prefixed by the program name in
capitals: ``NSREC_SLURM_PARTITION`` for ``sweep nsrec ...``,
``MYTOOL_SLURM_PARTITION`` for ``sweep mytool ...``. The generic
``SWEEPER_SLURM_*`` names work for every program as a fallback.

.. code-block:: sh

    export NSREC_SLURM_PARTITION=gpu
    export NSREC_SLURM_ACCOUNT=my_account
    export NSREC_SLURM_QOS=default
    export NSREC_SLURM_CONSTRAINT=a100
    export NSREC_SLURM_SETUP="module load cuda/12.8"   # ';'-separated lines

``--partition``, ``--account``, ``--qos`` and ``--constraint`` override the
environment; ``--cpus`` (per run), ``--mem-gb`` (per job), ``--time-min`` and
``--max-parallel`` size the jobs. If ``sbatch`` is not available, the sweeper
refuses to run instead of silently running locally.

Spec files
==========

The same sweep as a file, for versioning next to the code:

.. code-block:: yaml

    # study.yaml
    program: nsrec
    command: cg --trajectory traj --max-iter 30
    grid:
      data: glob(raw_data/*.dat)
      reg: logspace(3,-3,7)
      physics.smaps.calib-width: [24, 32]
    set:
      physics.orc.field-map: ../b0/{data.stem}_b0.nii.gz
    out: sweeps/reg
    pack: 4
    resources:
      cpus: 8
      mem_gb: 64
      time_min: 120

.. code-block:: sh

    sweep --spec study.yaml --local
    sweep --spec study.yaml --grid 'reg=1,0.1' --dry-run    # CLI overrides the file
    sweep nsrec --spec study.yaml                            # CLI program overrides the file

Other packages
==============

No package-specific code is needed: ``sweep mytool command --flag`` runs
``mytool`` directly. The generic defaults name outputs with ``--output``, have
no filename suffix, and treat ``data`` as the input key. Override them per
invocation:

.. code-block:: sh

    sweep --output-option=--out --output-ext .json --data-key input \
          --env-prefix MYTOOL --grid 'input=glob(data/*.h5)' \
          --grid 'reg=logspace(3,-3,5)' mytool recon --max-iter 30

Known programs get a small profile in ``src/sweeper/profiles.py``, so plain
``sweep nsrec ...`` knows about ``-o/--output``, ``.nii.gz`` outputs, INFO
logging (``-v``) and ``NSREC_SLURM_*`` without any flags, and
``sweep sparkling-run ...`` writes one output directory per run with
``--output`` and reads ``SPARKLING_SLURM_*``. Add a ``Settings(...)`` entry to
``PROFILES`` for another program that should work without flags; spec files and
command-line options still override every field.

Programmatic use is the same core:

.. code-block:: python

    from pathlib import Path

    from sweeper import SweepSpec, expand_runs, run_local, settings_for

    settings = settings_for("nsrec")  # or settings_for("mytool")
    spec = SweepSpec(command=["cg"], grid={"data": ["a.dat", "b.dat"], "reg": ["1", "0.1"]})
    runs = expand_runs(spec, "sweeps/reg", settings)
    failures = run_local(runs, Path.cwd(), gpus=["0"], pack=2)

Development
===========

.. code-block:: sh

    pip install -e '.[test,dev,doc]'
    pytest
    black --check .
    ruff check src tests
    ty check
    sphinx-build -W --keep-going docs docs/_build

See ``CONTRIBUTING.md`` for more.
