"""
Vertical coordinates of a gridded field: fixed, hybrid, or a stored pressure.

Inputs and outputs
------------------
Three descriptors, given to ``GriddedField(..., vertical=...)``:

- ``FixedLevels(pressure)``: pressures (hPa, any order) the same in every
  column (the default: ``GriddedField(lon, lat, pressure, values)``).
- ``HybridLevels(a, b, surface_pressure, *, axes=None,
  log_surface_pressure=False, pressure_scale=1.0)``: the pressure of level k in
  a column is ``pressure_scale * (a[k] + b[k] * ps)``, ``ps`` the surface
  pressure of the column and time step in the units of ``a`` (``a`` and ``ps``
  in the same unit; ``pressure_scale`` converts that unit to hPa, 0.01 for Pa).
  ``surface_pressure`` is an array-like read lazily, with stored axes ``axes``
  (default ``("time", "latitude", "longitude")``, ``"time"`` absent for a field
  without times; ``"level"`` of length 1 is allowed). With
  ``log_surface_pressure`` the stored variable is ln(ps) (ERA5 ``lnsp``).
- ``StoredPressure(pressure, *, axes=None, pressure_scale=1.0,
  increasing_with_index=True)``: a stored pressure variable with the same
  stored axes as the values (default: those), read lazily like the values.
  ``increasing_with_index=False`` if the stored level index runs from the
  surface upwards.

Attributes: ``kind`` ("fixed", "hybrid", "stored"), ``varies`` (False only for
fixed levels), ``order`` (stored index of each internal level; internal levels
are ordered by increasing pressure, a hybrid field by its nominal pressure at
1013.25 hPa) and ``n_levels``. Method ``identity_bytes()``: bytes identifying
the coefficients (not the surface pressure or the pressure data); ``independent
(pressure)``: see Science.

Science
-------
Level pressures must increase with internal level index in every column that is
used (checked where used). ``independent`` marks the pressures (hPa) at which
the outcome of a vertical node does not depend on the surface pressure of any
column: above the first level where b == 0 (the node is outside every column,
whatever the surface pressure), and between two leading levels where b == 0.
Anything else (a bracket that reaches a level with b != 0, or lies below the
lowest level) depends on the surface pressure, and so do the weight-table rows
that use it (``docs/sample/theory/relations.md``, S-R9). A stored pressure has no such
levels.

Origin
------
New code.

Validation
----------
``tests/sample/test_hybrid.py``.

Status
------
New and preliminary. AI-written (Claude); not yet reviewed line by line.

Usage
-----
>>> import numpy as np
>>> from atmosgw.sample.fields.vertical import HybridLevels
>>> levels = HybridLevels([0.1, 5.0, 0.0], [0.0, 0.0, 1.0], None)
>>> levels.order.tolist()  # nominal pressures 0.1, 5, 1013.25 hPa
[0, 1, 2]
>>> levels.independent(np.array([0.05, 1.0, 100.0])).tolist()
[True, True, False]

Change log
----------
2026/12/02 [Claude] first version
2026/12/02 [Claude] a level with b == 0 is at a even for a NaN surface pressure
"""

import numpy as np

PS_REFERENCE_HPA = 1013.25  # for ordering hybrid levels only
_TOL = 1e-12


class FixedLevels:
    kind = "fixed"
    varies = False

    def __init__(self, pressure):
        p = np.asarray(pressure, dtype=np.float64)
        if p.ndim != 1 or p.size < 2 or not np.all(np.isfinite(p)):
            raise ValueError("pressure must be a finite 1-D array of at least 2 "
                             "values.")
        self.order = np.argsort(p, kind="stable")
        self.pressure = p[self.order]
        if self.pressure[0] <= 0 or np.any(np.diff(self.pressure) <= 0):
            raise ValueError("pressure levels must be positive and distinct.")
        self.n_levels = p.size
        self.nominal = self.pressure

    def identity_bytes(self):
        return b"fixed" + np.ascontiguousarray(self.pressure).tobytes()

    def independent(self, pressure):
        return np.ones(np.shape(pressure), dtype=bool)


class HybridLevels:
    kind = "hybrid"
    varies = True

    def __init__(self, a, b, surface_pressure, *, axes=None,
                 log_surface_pressure=False, pressure_scale=1.0):
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        if a.ndim != 1 or a.shape != b.shape or a.size < 2:
            raise ValueError("a and b must be 1-D arrays of the same length "
                             "(at least 2).")
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
            raise ValueError("a and b must be finite.")
        self.scale = float(pressure_scale)
        if self.scale <= 0:
            raise ValueError("pressure_scale must be positive.")
        nominal = self.scale * (a + b * (PS_REFERENCE_HPA / self.scale))
        self.order = np.argsort(nominal, kind="stable")
        self.a, self.b = a[self.order], b[self.order]
        self.nominal = nominal[self.order]
        self.n_levels = a.size
        self.surface_pressure = surface_pressure
        self.axes = axes
        self.log_surface_pressure = bool(log_surface_pressure)
        # leading levels with b == 0: the same pressure in every column
        zero = self.b == 0
        self.n_fixed = int(zero.size if zero.all() else np.argmin(zero))

    def identity_bytes(self):
        return (b"hybrid" + np.float64(self.scale).tobytes()
                + bytes([self.log_surface_pressure])
                + np.ascontiguousarray(self.a).tobytes()
                + np.ascontiguousarray(self.b).tobytes())

    def surface_to_pressure(self, raw):
        """Surface pressure in the units of ``a`` from the stored values."""
        raw = np.asarray(raw, dtype=np.float64)
        return np.exp(raw) if self.log_surface_pressure else raw

    def column_pressure(self, block, lat, lon):
        """Pressure (hPa) of the block's levels in the columns at the local
        (latitude, longitude) indices: (len, levels)."""
        ps = block.surface[lat, lon]
        a, b = self.a[block.k0:block.k1], self.b[block.k0:block.k1]
        # a level with b == 0 is at a whatever the surface pressure (even NaN)
        with np.errstate(invalid="ignore"):
            full = a[None, :] + b[None, :] * ps[:, None]
        return self.scale * np.where(b[None, :] == 0, a[None, :], full)

    def level_bounds(self, ps_min, ps_max):
        """Lowest and highest pressure (hPa) of each level for surface
        pressures between ``ps_min`` and ``ps_max``."""
        p1 = self.scale * (self.a + self.b * ps_min)
        p2 = self.scale * (self.a + self.b * ps_max)
        return np.minimum(p1, p2), np.maximum(p1, p2)

    def independent(self, pressure):
        p = np.asarray(pressure, dtype=np.float64)
        n = self.n_fixed
        if n == 0:
            return np.zeros(p.shape, dtype=bool)
        top = self.scale * self.a[0]
        last = self.scale * self.a[n - 1]
        with np.errstate(invalid="ignore"):
            above = p < top * (1 - _TOL)
            between = (n >= 2) & (p >= top * (1 - _TOL)) & (p <= last * (1 + _TOL))
        return above | between


class StoredPressure:
    kind = "stored"
    varies = True

    def __init__(self, pressure, *, axes=None, pressure_scale=1.0,
                 increasing_with_index=True):
        self.pressure = pressure
        self.axes = axes
        self.scale = float(pressure_scale)
        if self.scale <= 0:
            raise ValueError("pressure_scale must be positive.")
        self.increasing = bool(increasing_with_index)
        self.order = None  # set by the field, which knows the number of levels
        self.n_levels = None
        self.nominal = None

    def attach(self, n_levels):
        self.n_levels = int(n_levels)
        index = np.arange(self.n_levels)
        self.order = index if self.increasing else index[::-1].copy()

    def identity_bytes(self):
        return (b"stored" + np.float64(self.scale).tobytes()
                + bytes([self.increasing]))

    def column_pressure(self, block, lat, lon):
        return self.scale * np.asarray(block.pressure[:, lat, lon].T,
                                       dtype=np.float64)

    def independent(self, pressure):
        return np.zeros(np.shape(pressure), dtype=bool)
