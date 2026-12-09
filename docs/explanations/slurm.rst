================
Running on SLURM
================

Without ``--local``, the sweeper submits the runs which are not done as one
SLURM job array, with `submitit <https://github.com/facebookincubator/submitit>`_
(``pip install 'sweeper[slurm]'``). If ``sbatch`` is not available, it stops
with an error instead of silently running locally.

Jobs and tasks
--------------

The runs are cut in chunks of ``--pack`` runs. Each chunk is one job of the
array, on one node, with ``--pack`` tasks sharing the job's ``--gpus`` GPUs
(default 1); task ``i`` runs the ``i``-th command of the chunk as a
subprocess. A task whose run fails raises an error, so the job is reported as
failed by SLURM and submitit, and the run's log tells why.

Resources
---------

===========================  ===========================  ===========================
Option                       Spec ``resources:`` key      Meaning (default)
===========================  ===========================  ===========================
``--gpus``                   ``gpus``                     GPUs per job (1)
``--cpus``                   ``cpus``                     CPUs per task, i.e. run (8)
``--mem-gb``                 ``mem_gb``                   memory per job (64)
``--time-min``               ``time_min``                 time limit in minutes (120)
``--partition``              ``partition``                SLURM partition
``--account``                ``account``                  SLURM account
``--qos``                    ``qos``                      SLURM QOS
``--constraint``             ``constraint``               node constraint, e.g. ``a100``
``--max-parallel``           ``array_parallelism``        jobs running at once
``--job-name``               ``job_name``                 job name (profile's, ``sweep``)
(spec only)                  ``setup``                    shell lines run before each job
===========================  ===========================  ===========================

Any other key of ``resources:`` in a spec file is passed to submitit as
``slurm_<key>``, e.g. ``exclude: node12`` or ``additional_parameters: {...}``.

Environment variables
---------------------

Site defaults are best kept out of the sweep, in environment variables. The
sweeper reads ``<PREFIX>_SLURM_PARTITION``, ``<PREFIX>_SLURM_ACCOUNT``,
``<PREFIX>_SLURM_QOS``, ``<PREFIX>_SLURM_CONSTRAINT`` and
``<PREFIX>_SLURM_SETUP`` (``;``-separated lines, e.g. ``module load cuda``), then
the same names with the ``SWEEPER`` prefix as a fallback for every program.

The prefix comes from the :doc:`profile <profiles>` (``NSREC``,
``SPARKLING``...), else from the program name in capitals, with other
characters than letters and digits replaced by ``_`` (``my-tool`` reads
``MY_TOOL_SLURM_*``), else from ``--env-prefix``.

.. code-block:: sh

    export SWEEPER_SLURM_ACCOUNT=my_account          # every program
    export NSREC_SLURM_PARTITION=gpu                 # nsrec only
    export NSREC_SLURM_SETUP="module load cuda/12.8; source ~/venv/bin/activate"

The precedence is: command-line option, then spec file ``resources:``, then
``<PREFIX>_SLURM_*``, then ``SWEEPER_SLURM_*``.

Submission prints the id of the array; the job ids are recorded in
``sweep.json``, and submitit's files (batch script, stdout and stderr of each
task) are in ``<out>/slurm/<job id>/``. Once jobs finish, running the same
sweep again submits only the runs whose output is missing.
