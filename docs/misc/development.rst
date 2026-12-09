==================
Developing sweeper
==================

If you are a first time contributor, check the
`CONTRIBUTING.md <https://github.com/mind-inria/sweeper/blob/main/CONTRIBUTING.md>`_
file.

Development environment
-----------------------

Use a virtual environment with Python 3.11 or later, and install sweeper in
editable mode with its development extras::

    pip install -e ".[test,dev,doc]"

or, with uv, ``uv sync --all-extras``.

Running tests
-------------

::

    pytest                    # unit tests and the doctests of src/
    pytest --cov --cov-branch # with coverage

The tests run a fake program (a Python one-liner) instead of a real tool, and
the SLURM code path with submitit's local executor, so they need neither GPUs
nor a cluster.

Style and types
---------------

::

    black --check .
    ruff check src tests
    ty check

Every public function has type hints and a numpy docstring.

Writing documentation
---------------------

The documentation is built with Sphinx::

    sphinx-build -W --keep-going docs docs/_build

Narrative pages live in ``docs/explanations``; the API pages are generated
from the docstrings, and the command-line reference from the cyclopts app.
