# Contributing to sweeper

Thanks for taking the time to contribute! Questions, bug reports, ideas and
code are all welcome.

## Questions and bugs

Search the [issues](https://github.com/mind-inria/sweeper/issues) first. If
nothing answers it, open a new issue with:

- the `sweep` command or spec file you ran (a `--dry-run` output helps) and what
  you expected;
- the full error;
- the versions of Python and sweeper, and whether you run locally or on SLURM
  (`sweep.json` in the output directory records most of it).

## Code

1. Fork the repository and create a branch from `main`.
2. Install in editable mode with the development extras:
   `pip install -e ".[test,dev,doc]"` (or `uv sync --all-extras`).
3. Make your change, with tests in `tests/`. To make a program work without
   flags, add a profile to `PROFILES` in `src/sweeper/profiles.py` and a test in
   `tests/test_profiles.py`.
4. Check that everything passes:

   ```sh
   black --check .
   ruff check src tests
   ty check
   pytest
   sphinx-build -W --keep-going docs docs/_build
   ```

5. Open a pull request which says what changes and why.

Some rules of the code base:

- The sweeper never imports the programs it runs: every run is a plain command
  line, so program-specific behaviour belongs in a `Settings` profile, not in
  the core.
- Every public function has type hints and a numpy docstring.

## Documentation

Fixes to the documentation are as welcome as code. Pages are in `docs/`; the
command-line reference is generated from the cyclopts app.
