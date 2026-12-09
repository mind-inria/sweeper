=================
Per-run templates
=================

``--set key=template`` computes a value for each run with :meth:`str.format`,
from the values of that run:

.. code-block:: sh

    sweep --grid 'data=glob(raw/*.dat)' \
        --set 'physics.orc.field-map=../b0/{data.stem}_b0.nii.gz' \
        --set 'physics.smaps.source=../smaps/{data.stem}_smaps.nii' \
        nsrec cg --trajectory traj

Available fields
----------------

- every swept key of the run. Dotted keys become nested attributes and dashes
  become underscores: the value of ``physics.girf.girf-affine`` is
  ``{physics.girf.girf_affine}``;
- ``{index}``, the index of the run;
- path helpers on every value: ``{data.path}``, ``{data.name}`` (file name),
  ``{data.stem}`` (file name without its suffix; ``.nii.gz`` and ``.tar.gz``
  count as one suffix), ``{data.parent}`` and ``{data.suffix}``.

Templates are evaluated in the order they are given, so a template can use the
value of a previous ``--set``. A template which refers to an unknown field is
an error, reported before anything runs.

Computed keys are passed to the program as ``--key=value`` like the swept
ones, and appear in ``manifest.csv``, but not in run names.
