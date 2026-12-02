"""
A model field on a regular longitude-latitude grid with fixed pressure levels.

Inputs and outputs
------------------
``GriddedField(longitude, latitude, pressure, values, times=None, *,
description=None)``:

- ``longitude`` (degrees, ascending, regular), ``latitude`` (degrees, regular,
  ascending or descending), ``pressure`` (hPa, fixed levels, any order, at
  least 2) are 1-D;
- ``values``: shape (time, pressure, latitude, longitude), or without the time
  axis if ``times`` is None, in the order of the three coordinate arrays as
  given. Any object that supports ``values[t]`` and ``np.asarray`` (a NumPy
  array, an xarray ``DataArray``, a lazily loaded array) can be given; it is
  held by reference and one time step is read when asked for;
- ``times``: ``datetime64`` array, ascending, or None.

``GriddedField.from_dataset(ds, variable="temperature", description=None)``:
an ``xarray.Dataset`` with coordinates ``longitude``, ``latitude``,
``pressure`` (hPa) and, optionally, ``time``.

Methods: ``horizontal_stencil(lon, lat)`` -> ``(columns [..., 4], weights
[..., 4], on_grid)``, columns indexing the flattened (latitude, longitude)
grid; ``vertical_stencil(pressure)`` -> ``(levels [..., 2], weights [..., 2],
on_grid)``, levels indexing the sorted pressures; ``values(time_index)`` ->
float array (level, column), possibly with NaN; ``evaluate`` (see
``fields.base``). Attributes: ``longitude``, ``latitude`` (ascending),
``pressure`` (ascending), ``dlon``, ``dlat``, ``periodic``, ``times``,
``pressure_range``. Hybrid levels are not supported yet: a per-column
vertical stencil can be added behind the same ``vertical_stencil`` call.

Science
-------
- Horizontal: bilinear in (longitude, latitude), in degrees. Query
  longitudes are brought into the grid's own range by whole turns of 360
  degrees. A global grid (longitudes spanning 360 degrees minus one step)
  is periodic: the last column neighbours the first. A regional grid is not:
  a point beyond its edge has no value. Latitude is never periodic.
- Vertical: linear in log(pressure) between the two neighbouring levels;
  outside the levels' range there is no value.
- Missing data: a point has no value if it is off the grid or if any of the
  (up to eight) neighbours that carries non-zero weight is NaN; a NaN
  neighbour with zero weight (a point exactly on a grid line) is ignored.

Origin
------
New code. MATLAB used ``griddedInterpolant``/``scatteredInterpolant`` objects
(``sampling_core_v3.m``), whose NaN handling is the neighbour rule above only
approximately.

Validation
----------
``tests/test_gridded.py``: constants, stencil sums, wrap, edges, NaN cells,
against ``scipy.interpolate.RegularGridInterpolator``.

Status
------
New and preliminary. AI-written (Claude); not yet reviewed line by line.

Usage
-----
>>> import numpy as np
>>> from atmosgw.sample.fields.gridded import GriddedField
>>> lon, lat, p = np.arange(0, 360, 10.0), np.arange(-90, 91, 10.0), [10.0, 1.0]
>>> f = GriddedField(lon, lat, p, np.full((2, 19, 36), 250.0))
>>> v, on = f.evaluate(5.0, 20.0, 3.0)
>>> float(v)
250.0

Change log
----------
2026/12/02 [Claude] first version
"""

import numpy as np

from atmosgw.sample.fields.base import Field

_TOL_INDEX = 1e-9  # grid-index tolerance for a point exactly on an edge
_TOL_LOG_P = 1e-12


class GriddedField(Field):
    """See the module docstring."""

    def __init__(self, longitude, latitude, pressure, values, times=None, *,
                 description=None):
        lon = _axis(longitude, "longitude")
        lat = _axis(latitude, "latitude")
        pres = _axis(pressure, "pressure")
        if np.any(np.diff(lon) <= 0):
            raise ValueError("longitude must be ascending.")
        self.dlon = _regular_step(lon, "longitude")
        self._lat_order = np.arange(lat.size)
        if lat[0] > lat[-1]:
            self._lat_order = self._lat_order[::-1]
            lat = lat[::-1]
        if np.any(np.diff(lat) <= 0):
            raise ValueError("latitude must be monotonic.")
        self.dlat = _regular_step(lat, "latitude")
        self._lev_order = np.argsort(pres, kind="stable")
        pres = pres[self._lev_order]
        if pres[0] <= 0 or np.any(np.diff(pres) <= 0):
            raise ValueError("pressure levels must be positive and distinct.")
        self.longitude, self.latitude, self.pressure = lon, lat, pres
        self._log_p = np.log(pres)
        self.periodic = bool(abs(lon[-1] - lon[0] + self.dlon - 360.0)
                             < 1e-3 * self.dlon)
        self.pressure_range = (float(pres[0]), float(pres[-1]))

        if times is not None:
            times = np.asarray(times).astype("datetime64[us]")
            if times.ndim != 1 or times.size < 1 or np.any(np.isnat(times)):
                raise ValueError("times must be a 1-D array without NaT.")
            if np.any(np.diff(times.astype(np.int64)) <= 0):
                raise ValueError("times must be ascending.")
        self.times = times
        if not hasattr(values, "shape"):
            values = np.asarray(values)
        expected = (((times.size,) if times is not None else ())
                    + (self._lev_order.size, self._lat_order.size, lon.size))
        if tuple(values.shape) != expected:
            raise ValueError(f"values has shape {tuple(values.shape)}; expected "
                             f"{expected} (time, pressure, latitude, longitude, "
                             "without time if times is None).")
        self._values = values
        self._sorted = (bool(np.all(self._lev_order == np.arange(pres.size)))
                        and bool(np.all(self._lat_order == np.arange(lat.size))))
        self._cache = (None, None)
        self.description = description or (
            f"gridded field, {lon.size} x {lat.size} points, {pres.size} levels, "
            f"{0 if times is None else times.size} time steps")

    @classmethod
    def from_dataset(cls, ds, variable="temperature", description=None):
        """Build from an xarray Dataset (see the module docstring)."""
        da = ds[variable]
        for name in ("longitude", "latitude", "pressure"):
            if name not in da.dims:
                raise ValueError(f"{variable!r} has no dimension {name!r}; "
                                 f"its dimensions are {da.dims}.")
        units = str(ds["pressure"].attrs.get("units", "hPa")).lower()
        if units in ("pa", "pascal", "pascals"):
            raise ValueError("pressure must be in hPa; the dataset's is in Pa.")
        times = None
        if "time" in da.dims:
            times = ds["time"].values
        elif "time" in da.coords and da["time"].ndim == 0:
            da = da.expand_dims("time")
            times = np.atleast_1d(da["time"].values)
        order = (("time",) if times is not None else ()) + (
            "pressure", "latitude", "longitude")
        extra = [d for d in da.dims if d not in order]
        if extra:
            raise ValueError(f"{variable!r} has unexpected dimensions {extra}; "
                             "select them first.")
        da = da.transpose(*order)
        description = description or str(ds.attrs.get("title", "")) or (
            f"model dataset, variable {variable!r}")
        field = cls(da["longitude"].values, da["latitude"].values,
                    da["pressure"].values, da, times, description=description)
        source = ds.encoding.get("source")
        field.files = (str(source),) if source else ()
        return field

    # stencils

    def horizontal_stencil(self, lon, lat):
        """Bilinear stencil: (columns [..., 4], weights [..., 4], on_grid)."""
        lon, lat = np.broadcast_arrays(np.asarray(lon, dtype=np.float64),
                                       np.asarray(lat, dtype=np.float64))
        nlon, nlat = self.longitude.size, self.latitude.size
        finite = np.isfinite(lon) & np.isfinite(lat)
        d = np.mod(np.where(finite, lon, 0.0) - self.longitude[0], 360.0)
        d = np.where(d > 360.0 - 1e-9, d - 360.0, d)  # (rounding just below the edge)
        fi = d / self.dlon
        fj = (np.where(finite, lat, 0.0) - self.latitude[0]) / self.dlat
        on_j = finite & (fj >= -_TOL_INDEX) & (fj <= nlat - 1 + _TOL_INDEX)
        fj = np.clip(fj, 0.0, nlat - 1.0)
        j0 = np.minimum(np.floor(fj), nlat - 2).astype(np.int64)
        wj = fj - j0
        if self.periodic:
            on_i = finite
            i_floor = np.floor(fi).astype(np.int64)
            wi = fi - i_floor
            i0 = np.mod(i_floor, nlon)
            i1 = np.mod(i0 + 1, nlon)
        else:
            on_i = finite & (fi >= -_TOL_INDEX) & (fi <= nlon - 1 + _TOL_INDEX)
            fi = np.clip(fi, 0.0, nlon - 1.0)
            i0 = np.minimum(np.floor(fi), nlon - 2).astype(np.int64)
            i1 = i0 + 1
            wi = fi - i0
        on = on_i & on_j
        columns = np.stack([j0 * nlon + i0, j0 * nlon + i1,
                            (j0 + 1) * nlon + i0, (j0 + 1) * nlon + i1], axis=-1)
        weights = np.stack([(1 - wj) * (1 - wi), (1 - wj) * wi,
                            wj * (1 - wi), wj * wi], axis=-1)
        weights = np.where(on[..., None], weights, 0.0)
        columns = np.where(on[..., None], columns, 0)
        return columns, weights, on

    def vertical_stencil(self, pressure):
        """Linear-in-log-pressure stencil: (levels [..., 2], weights, on_grid)."""
        p = np.asarray(pressure, dtype=np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            q = np.log(np.where(p > 0, p, np.nan))
        on = np.isfinite(q) & (q >= self._log_p[0] - _TOL_LOG_P) \
            & (q <= self._log_p[-1] + _TOL_LOG_P)
        qc = np.where(on, np.clip(q, self._log_p[0], self._log_p[-1]),
                      self._log_p[0])
        k = np.clip(np.searchsorted(self._log_p, qc, side="right") - 1,
                    0, self._log_p.size - 2)
        w1 = np.clip((qc - self._log_p[k]) / (self._log_p[k + 1] - self._log_p[k]),
                     0.0, 1.0)
        levels = np.stack([k, k + 1], axis=-1)
        weights = np.where(on[..., None], np.stack([1 - w1, w1], axis=-1), 0.0)
        return levels, weights, on

    def values(self, time_index=None):
        """One time step as float array (level, column), levels ascending in
        pressure, columns the flattened (latitude ascending, longitude) grid."""
        if self.times is None:
            key = None
        else:
            if time_index is None or not 0 <= int(time_index) < self.times.size:
                raise IndexError(f"time_index {time_index!r} is outside the "
                                 f"{self.times.size} time steps.")
            key = int(time_index)
        if self._cache[0] == key and self._cache[1] is not None:
            return self._cache[1]
        step = self._values if key is None else self._values[key]
        step = np.asarray(step)
        if not self._sorted:
            step = step[self._lev_order][:, self._lat_order, :]
        step = step.reshape(self.pressure.size, -1)
        self._cache = (key, step)
        return step

    # evaluation

    def evaluate(self, lon, lat, pressure, time_index=None):
        columns, w_h, on_h = self.horizontal_stencil(lon, lat)
        levels, w_v, on_v = self.vertical_stencil(pressure)
        field = self.values(time_index)
        shape = np.broadcast_shapes(columns.shape[:-1], levels.shape[:-1])
        total = np.zeros(shape)
        bad = np.zeros(shape, dtype=bool)
        for c in range(4):
            for k in range(2):
                weight = w_h[..., c] * w_v[..., k]
                v = np.asarray(field[levels[..., k], columns[..., c]],
                               dtype=np.float64)
                missing = np.isnan(v)
                bad |= missing & (weight > 0)
                v[missing] = 0.0
                total += v * weight
        on = np.broadcast_to(on_h & on_v, shape)
        value = np.where(on & ~bad, total, np.nan)
        return value, on


# supporting functions


def _axis(values, name):
    a = np.asarray(values, dtype=np.float64)
    if a.ndim != 1 or a.size < 2 or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be a finite 1-D array of at least 2 values.")
    return a


def _regular_step(axis, name):
    steps = np.diff(axis)
    step = float(steps.mean())
    if np.any(np.abs(steps - step) > 1e-3 * abs(step)):
        raise ValueError(f"{name} must be regularly spaced.")
    return step
