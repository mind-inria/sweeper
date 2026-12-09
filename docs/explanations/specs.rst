==========
Spec files
==========

``--spec FILE`` reads the sweep from a YAML, TOML or JSON file (YAML needs
``pip install 'sweeper[yaml]'``), which can be versioned next to the code and
the results. Options given on the command line override the file: a CLI
``--grid`` key replaces the same key of the file and keeps the others, and a
CLI program replaces ``program:``.

Keys
----

``program``
    The program, as a string or a list of tokens.
``command``
    The base command, as a string (split like a shell) or a list.
``grid``, ``zip``
    Mappings of key to values: a value expression, a list, or a number.
``set``
    Mapping of key to template.
``out``, ``pack``, ``skip_done``
    As the options of the same name.
``local``
    ``true`` to run locally (or ``backend: local``).
``resources``
    SLURM resources, see :doc:`slurm`.
any :class:`~sweeper.config.Settings` field
    ``output_option``, ``output_extension``, ``data_key``, ``name_pattern``,
    ``env_prefix``, ``job_name``, ``prefix``... override the profile.

Examples
--------

.. tab-set::

   .. tab-item:: YAML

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

   .. tab-item:: TOML

      .. code-block:: toml

          # study.toml
          program = "nsrec"
          command = "cg --trajectory traj --max-iter 30"
          out = "sweeps/reg"
          pack = 4

          [grid]
          data = "glob(raw_data/*.dat)"
          reg = "logspace(3,-3,7)"
          "physics.smaps.calib-width" = [24, 32]

          [set]
          "physics.orc.field-map" = "../b0/{data.stem}_b0.nii.gz"

          [resources]
          cpus = 8
          mem_gb = 64
          time_min = 120

   .. tab-item:: JSON

      .. code-block:: json

          {
            "program": "nsrec",
            "command": ["cg", "--trajectory", "traj", "--max-iter", "30"],
            "grid": {"data": "glob(raw_data/*.dat)", "reg": "logspace(3,-3,7)"},
            "out": "sweeps/reg",
            "pack": 4
          }

.. code-block:: sh

    sweep --spec study.yaml --local
    sweep --spec study.yaml --grid 'reg=1,0.1' --dry-run    # CLI overrides the file
    sweep nsrec --spec study.yaml                            # CLI program overrides the file

Paths in ``glob(...)`` and a relative ``out`` are relative to the current
directory, not to the spec file.
