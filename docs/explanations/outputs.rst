=====================================
Outputs, manifest and reproducibility
=====================================

Everything a sweep writes goes into its output directory, ``--out`` (default
``sweep_<date>_<time>`` in the current directory):

.. code-block:: text

    sweeps/reg/
    ├── 000_a_reg-1000.nii.gz     one output per run
    ├── 001_a_reg-100.nii.gz
    ├── logs/                     full stdout+stderr of each run
    │   └── 000_a_reg-1000.log
    ├── slurm/                    submitit files of each job (SLURM only)
    ├── manifest.csv              one row per run
    └── sweep.json                how the sweep was made, and on what

Outputs
-------

The sweeper gives each run its output path with the output option of the
program (``--output=<out>/<name><extension>``); what is written there is up to
the program: a file (``.nii.gz`` for nsrec) or a directory (for
``sparkling-run``). Paths are absolute, so runs do not depend on their working
directory.

Logs
----

``logs/<name>.log`` starts with the exact command (with
``CUDA_VISIBLE_DEVICES`` for local runs), followed by everything the run
printed on its standard output and error.

Manifest
--------

``manifest.csv`` has one row per run of the sweep, done or not, with the
columns ``index``, ``name``, ``output``, ``log``, one column per key (swept or
computed by ``--set``) and the full ``command``, quoted for the shell. It is the
table to load when collecting results, e.g. with ``pandas.read_csv``.

Resuming
--------

A run is *done* when its output exists. By default, runs which are done are
skipped, so running the same sweep again resumes it after a crash, a timeout
or a few failed runs; the dry run marks them with ``done``.
``--no-skip-done`` runs everything again.

This relies on the program writing its output only at the end (or atomically,
as ``sparkling-run`` does by renaming a temporary directory): a partial output
would count as done. A failed run is reported in its log, and on SLURM in the
job's error file under ``slurm/``.

The record in ``sweep.json``
----------------------------

``sweep.json`` is written before anything runs, and updated with the job ids
after a SLURM submission. It contains:

``cwd``, ``created``
    Where and when the sweep was launched.
``backend``, ``pack``
    ``local`` or ``slurm``, and the number of runs per GPU.
``spec``
    The command and the *expanded* ``grid``, ``zip`` and ``set`` values (a
    ``glob`` is recorded as the list of files it matched).
``settings``
    Every field of the :class:`~sweeper.config.Settings` used: program,
    prefix, output option and extension, data key, name pattern, environment
    prefix...
``resources``
    CPUs, memory, time, GPUs, partition, account and the other SLURM
    parameters actually used.
``job_ids``
    The SLURM job ids (SLURM only).
``environment``
    The sweeper and Python versions, the Python executable, platform and
    hostname, and the git state of the current directory: repository root,
    commit, ``git describe --dirty`` and whether there are uncommitted
    changes (``null`` outside a git repository).

Together with ``manifest.csv``, this is enough to know which code produced each
output, and to run any single run again by hand: its command is a plain command
line.
