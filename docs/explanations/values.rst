=================
Value expressions
=================

``--grid`` and ``--zip`` take ``key=values``, where ``values`` is a comma
separated list of literals and generators, expanded by
:func:`~sweeper.values.expand_values`:

===========================  ====================================================
Expression                   Values
===========================  ====================================================
``a,b,c``                    the literals ``a``, ``b`` and ``c``
``1\,2,3``                   ``1,2`` and ``3``: escape a literal comma as ``\,``
``range(0,10,2)``            ``0 2 4 6 8``: start, stop [, step], like
                             :func:`range` and ``numpy.arange``
``linspace(0,1,5)``          ``0 0.25 0.5 0.75 1``: start, stop, count
``logspace(3,-3,7)``         ``1000 100 ... 0.001``: exponents of 10, and count
``glob(raw/*.dat)``          the matching paths, sorted and made absolute
``0,logspace(-6,-2,5)``      any mix of the above
===========================  ====================================================

Numbers are written with up to 10 significant digits, so ``logspace(0,-2,3)``
gives ``1``, ``0.1`` and ``0.01`` rather than rounding noise. ``range`` keeps
integers when all its arguments are integers.

``glob`` patterns are relative to the current directory, support ``**``, and
are an error when they match nothing, so that a typo does not produce an empty
sweep.

Quote expressions containing ``*``, parentheses or spaces in the shell:

.. code-block:: sh

    sweep --grid 'data=glob(raw/**/*.dat)' --grid 'reg=0,logspace(-6,-2,5)' ...

In :doc:`spec files <specs>`, a value can also be a list, whose items are
expanded one by one (``reg: [0, "logspace(-6,-2,5)"]``), or a single number.
