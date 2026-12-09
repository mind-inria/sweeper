===============
Getting Started
===============

``sweep`` runs a command-line program once for every combination of values,
on this machine or as a SLURM job array, and writes down what it ran.

Installation
------------

.. code-block:: sh

    pip install git+https://github.com/mind-inria/sweeper

Optional extras: ``slurm`` (submitit, to submit to SLURM), ``yaml`` (pyyaml,
for YAML spec files), ``all`` (both), and ``test``, ``dev`` and ``doc`` for
development. Python 3.11 or later is required.

The program to sweep does not need to be installed in the same environment: it
only needs to be on the ``PATH``, or be given by its path.

A first sweep, without running it
---------------------------------

Say ``mytool`` takes options as ``--name=value`` and writes its result to the
path given with ``--output``. To run it for three values of ``reg`` and two of
``iters``, look at the commands first with ``--dry-run``:

.. code-block:: console

    $ sweep --dry-run --grid 'reg=logspace(0,-2,3)' --grid 'iters=10,20' \
          --out runs mytool fit --model small
    6 runs (0 already done), 1 per GPU -> 6 SLURM jobs; outputs in /home/me/runs
      000_reg-1_iters-10
          mytool fit --model small --reg=1 --iters=10 --output=/home/me/runs/000_reg-1_iters-10
      001_reg-1_iters-20
          mytool fit --model small --reg=1 --iters=20 --output=/home/me/runs/001_reg-1_iters-20
      002_reg-0.1_iters-10
      ...

- The program (``mytool``) is the first positional argument, and everything
  after it is the command to repeat.
- ``--grid key=values`` gives the values of an option; several ``--grid`` are
  combined as a Cartesian product. Keys are the option names without their
  dashes.
- Every run gets its own ``--output``, named after its index and the values
  which change between runs. Do not put ``--output`` in the command.
- A dry run writes nothing.

Running it locally
------------------

Add ``--local`` to run the commands here, as subprocesses:

.. code-block:: sh

    sweep --local --gpus 0 --grid 'reg=logspace(0,-2,3)' --grid 'iters=10,20' \
        --out runs mytool fit --model small

Runs are started ``--pack`` at a time on each of the ``--gpus`` (default: all
visible GPUs, or ``0`` without a GPU), each with ``CUDA_VISIBLE_DEVICES`` set to
its GPU. When it is over, ``runs/`` holds:

.. code-block:: text

    runs/
    ├── 000_reg-1_iters-10        the output of each run
    ├── ...
    ├── logs/000_reg-1_iters-10.log
    ├── manifest.csv              one row per run: values, output, log, command
    └── sweep.json                how the sweep was made, and on what

Running the same command again skips the runs whose output exists, so an
interrupted sweep is resumed.

On a SLURM cluster
------------------

Without ``--local`` the runs are submitted as one job array (this needs the
``slurm`` extra):

.. code-block:: sh

    export MYTOOL_SLURM_PARTITION=gpu MYTOOL_SLURM_ACCOUNT=my_account
    sweep --pack 2 --time-min 60 --grid 'reg=logspace(0,-2,3)' --out runs mytool fit

What's next?
------------

- :doc:`explanations/index` describes every concept in more detail.
- :doc:`cli` lists every option of ``sweep``.
- The :doc:`api` documents the Python functions behind it.
