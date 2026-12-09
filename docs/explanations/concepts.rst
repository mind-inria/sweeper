========
Concepts
========

A sweep is made of a *program*, a *command* and the *values* to vary. The
sweeper expands them into a list of runs (:class:`~sweeper.spec.Run`), each one
an ordinary command line, then executes them here or on SLURM.

Program and command
-------------------

.. code-block:: sh

    sweep [SWEEP OPTIONS] PROGRAM [COMMAND...]

``PROGRAM`` is the executable, e.g. ``nsrec``, ``/opt/bin/mytool`` or, quoted as
a single argument, ``"{python} -m mypkg.cli"``. ``{python}`` is replaced by the
interpreter running the sweeper, which avoids picking up the wrong virtual
environment. The program can also come from a spec file (``program:``) or from
the ``SWEEPER_PROGRAM`` environment variable; the command line wins.

``COMMAND`` is the base command repeated by every run, e.g. ``cg --max-iter
30``. Sweeper options may come before or after it. If the command has an option
which the sweeper also has (``--local``, ``--out``...), put ``--`` before the
command so that the rest is passed through untouched:

.. code-block:: sh

    sweep --dry-run --grid 'reg=1,2' mytool -- run --local

Each run is ``PROGRAM [PREFIX] COMMAND --key=value... OUTPUT_OPTION=path``.
The prefix (``-v`` for nsrec) and the output option come from the
:doc:`profile <profiles>` of the program.

Keys
----

A key is an option of the command without its leading dashes, e.g. ``reg`` or
``physics.smaps.calib-width``, and every run passes it as a single
``--key=value`` token. A key must not also be set in the base command, and the
command must not set the output option: the sweeper reports both mistakes
before running anything.

The *data key* (``data`` by default, see
:attr:`Settings.data_key <sweeper.config.Settings>`) is the input file. It
comes first in run names, its value is shortened to the file stem (``a``
rather than ``data-a``), and the command must not also give an input file
positionally.

Grid, zip and set
-----------------

``--grid key=values`` (repeatable)
    The keys are combined as a Cartesian product, the first one varying
    slowest. ``--grid 'a=1,2' --grid 'b=x,y'`` gives four runs.

``--zip key=values`` (repeatable)
    The keys change together, like Python's :func:`zip`: all lists must have
    the same length. The zipped group is one more axis of the product, e.g.
    a data file and its matching field map.

``--set key=template`` (repeatable)
    A value computed for each run from the others, see :doc:`templates`.

.. code-block:: sh

    sweep --dry-run --grid 'reg=1,0.1' \
        --zip 'data=a.dat,b.dat' --zip 'te=10,20' \
        --set 'tag={data.stem}-{te}' mytool run

gives four runs: ``reg`` in ``1, 0.1`` times the pairs ``(a.dat, 10)`` and
``(b.dat, 20)``.

Run names
---------

Each run is named ``<index>_<label>`` (:attr:`Settings.name_pattern
<sweeper.config.Settings>`), where the label joins the keys which take more
than one value, as ``key-value``. Values which look like paths are shortened to
their stem, and characters which are not safe in file names become ``-``. The
output of the run is ``<out>/<name><extension>`` and its log
``<out>/logs/<name>.log``.

Packing runs on GPUs
--------------------

``--pack k`` makes ``k`` runs share one GPU (or the ``--gpus`` of one SLURM
job): locally, ``k`` processes run at once per GPU; on SLURM, each job has
``k`` tasks, one run each. Small runs which do not fill a GPU go ``k`` times
faster this way.
