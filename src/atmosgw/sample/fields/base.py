"""The model-field interface: subclass ``Field`` and implement ``evaluate``.

Required:

- ``evaluate(lon, lat, pressure, time_index=None)`` -> ``(value, on_grid)``:
  degrees (any longitude range) and hPa, broadcast together; ``value``
  float64, NaN where none; ``on_grid`` True inside the field's support (a
  point may be on the grid with no value).
- ``times``: ascending ``datetime64[us]`` time steps, or None (no time
  dependence).
- ``pressure_range``: (lowest, highest) hPa, for the centre rule;
  ``(0, inf)`` if unlimited. ``pressure_in_range``: inclusive, relative
  tolerance 1e-12.
- ``description``: short text for output attributes.

Overridable for speed (defaults call ``evaluate``): ``evaluate_blobs``,
``evaluate_layers`` with ``layer_stencil``, ``centre``; for fields read in
blocks (``GriddedField``): ``block_request`` and ``limit_cache``.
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
        """Values at m blobs: lon, lat (m, nh), pressure (m, nz) -> (value, on_grid)
        (m, nh, nz), without broadcasting first."""
        return self.evaluate(lon[:, :, None], lat[:, :, None], pressure[:, None, :],
                             time_index)

    def layer_stencil(self, lon, lat):
        """Horizontal stencil for evaluate_layers, computed once; None if none."""
        return None

    def evaluate_layers(self, lon, lat, pressure, time_index=None, block=None,
                        stencil=None):
        """Values at points whose pressure depends only on the last index: lon, lat
        (..., nz), pressure (nz,)."""
        return self.evaluate(lon, lat, pressure, time_index)

    def centre(self, lon, lat, pressure, time_index=None, block=None):
        """(value, supported) at measurement centres; supported: pressure inside the
        vertical range."""
        value, _ = self.evaluate(lon, lat, pressure, time_index)
        return value, self.pressure_in_range(pressure)

    def block_request(self, points, time_index=None, with_values=True,
                      with_vertical=True, stencils=None):
        """Model block (and bytes) the stencils of points need; None if not read in
        blocks."""
        return None

    def limit_cache(self, nbytes, hull_limit=None):
        """Context bounding the block cache to nbytes; no-op by default."""
        return nullcontext(self)

    def pressure_in_range(self, pressure):
        low, high = self.pressure_range
        p = np.asarray(pressure, dtype=np.float64)
        with np.errstate(invalid="ignore"):
            return (p >= low * (1 - 1e-12)) & (p <= high * (1 + 1e-12))
