"""
The model-field interface.

Inputs and outputs
------------------
A field is any object with:

- ``evaluate(lon, lat, pressure, time_index=None)`` -> ``(value, on_grid)``:
  ``lon`` and ``lat`` in degrees (any longitude range), ``pressure`` in hPa;
  the three broadcast together, and both results have the broadcast shape.
  ``value`` is float64 and NaN where there is none; ``on_grid`` is bool, True
  where the point is geometrically inside the field's support. A point can be
  on the grid and still have no value (missing data nearby).
- ``times``: ascending ``datetime64[us]`` array of the time steps, or None for
  a field with no time dependence ("all times").
- ``pressure_range``: ``(lowest, highest)`` pressure in hPa of the vertical
  range, used for the centre rule; ``(0, inf)`` if unlimited.
- ``pressure_in_range(pressure)``: bool array, inclusive, with a relative
  tolerance of 1e-12.
- ``description``: short text naming the field (for the output attributes).

The arguments are not broadcast before they are used where a field can avoid
it: the engine passes horizontal positions with shape (m, h, 1) and
pressures with shape (m, 1, v) so that a gridded field computes its
horizontal stencil m * h times and its vertical stencil m * v times, not
m * h * v times.

Origin
------
New code.

Validation
----------
Through ``tests/test_gridded.py`` and ``tests/test_engine_analytic.py``.

Status
------
New and preliminary. AI-written (Claude); not yet reviewed line by line.

Usage
-----
Subclass ``Field`` and implement ``evaluate``.

Change log
----------
2026/12/02 [Claude] first version
"""

import numpy as np


class Field:
    """Base class of model fields (see the module docstring)."""

    times = None
    pressure_range = (0.0, np.inf)
    description = ""
    files = ()  # model files read (empty for an in-memory field)

    def evaluate(self, lon, lat, pressure, time_index=None):
        raise NotImplementedError

    def pressure_in_range(self, pressure):
        low, high = self.pressure_range
        p = np.asarray(pressure, dtype=np.float64)
        with np.errstate(invalid="ignore"):
            return (p >= low * (1 - 1e-12)) & (p <= high * (1 + 1e-12))
