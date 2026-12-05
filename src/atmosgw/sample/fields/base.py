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
it: the engine calls ``evaluate_blobs(lon [m, h], lat [m, h], pressure [m, v],
time_index, block)`` -> ``(value, on_grid)`` of shape (m, h, v), so that a
gridded field computes its horizontal stencil m * h times and its vertical
stencil m * v times, not m * h * v times. The default calls ``evaluate`` with
shapes (m, h, 1) and (m, 1, v). For the slanted blobs of nadir plans it calls
``evaluate_layers(lon [..., v], lat, pressure [v], time_index, block, stencil)``,
points whose pressure depends only on their last index; the default calls
``evaluate``. ``layer_stencil(lon, lat)`` (default None) is their horizontal
stencil, computed once and passed to both ``block_request`` and
``evaluate_layers``.

Optional, for fields read in blocks (``GriddedField``): ``block_request(points,
time_index, with_values, with_vertical, stencils)`` (the model block the stencils
of the ``(lon, lat, pressure)`` arrays in ``points`` need, with its size in bytes;
the default returns None), ``limit_cache(nbytes)`` (a context that bounds the
block cache) and ``centre(lon, lat, pressure, time_index, block)`` -> ``(value,
supported)`` (the value at the measurement centres, and whether their pressure is inside
the field's vertical range; the default compares with ``pressure_range``).

Origin
------
New code.

Validation
----------
Through ``tests/sample/test_gridded.py`` and ``tests/sample/test_engine_analytic.py``.

Status
------
New and preliminary. AI-written (Claude); not yet reviewed line by line.

Usage
-----
Subclass ``Field`` and implement ``evaluate``.

Change log
----------
2026/12/02 [Claude] first version
2026/12/04 [Claude] evaluate_layers (nadir plans)
2026/12/04 [Claude] layer_stencil: one horizontal stencil for block and values
"""

from contextlib import nullcontext

import numpy as np


class Field:
    """Base class of model fields (see the module docstring)."""

    times = None
    pressure_range = (0.0, np.inf)
    description = ""
    files = ()  # model files read (empty for an in-memory field)
    column_dependent = False  # True if level pressures vary between columns

    def evaluate(self, lon, lat, pressure, time_index=None):
        raise NotImplementedError

    def evaluate_blobs(self, lon, lat, pressure, time_index=None, block=None):
        """Values at the nodes of m blobs: ``lon``, ``lat`` (m, nh) and
        ``pressure`` (m, nz) -> ``(value, on_grid)`` of shape (m, nh, nz)."""
        return self.evaluate(lon[:, :, None], lat[:, :, None], pressure[:, None, :],
                             time_index)

    def layer_stencil(self, lon, lat):
        """The horizontal stencil of the points of ``evaluate_layers``, to be
        computed once for ``block_request`` and ``evaluate_layers``; None for a
        field without one."""
        return None

    def evaluate_layers(self, lon, lat, pressure, time_index=None, block=None,
                        stencil=None):
        """Values at points whose pressure depends only on their last index:
        ``lon``, ``lat`` (..., nz) and ``pressure`` (nz,)."""
        return self.evaluate(lon, lat, pressure, time_index)

    def centre(self, lon, lat, pressure, time_index=None, block=None):
        """``(value, supported)`` at the measurement centres: ``supported`` is
        True where the pressure is inside the field's vertical range."""
        value, _ = self.evaluate(lon, lat, pressure, time_index)
        return value, self.pressure_in_range(pressure)

    def block_request(self, points, time_index=None, with_values=True,
                      with_vertical=True, stencils=None):
        """The model block the stencils of ``points`` need; None for a field
        that is not read in blocks."""
        return None

    def limit_cache(self, nbytes, hull_limit=None):
        """A context that bounds the field's block cache to ``nbytes``; nothing
        to do for a field without one."""
        return nullcontext(self)

    def pressure_in_range(self, pressure):
        low, high = self.pressure_range
        p = np.asarray(pressure, dtype=np.float64)
        with np.errstate(invalid="ignore"):
            return (p >= low * (1 - 1e-12)) & (p <= high * (1 + 1e-12))
