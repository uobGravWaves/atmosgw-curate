"""
A model field on a regular longitude-latitude grid, read lazily in blocks.

Inputs and outputs
------------------
``GriddedField(longitude, latitude, pressure, values, times=None, *,
description=None, axes=None, vertical=None, pressure_range=None)``:

- ``longitude`` (degrees, ascending, regular, any range) and ``latitude``
  (degrees, regular, ascending or descending) are 1-D;
- ``pressure`` (hPa, fixed levels, any order, at least 2): the vertical
  coordinate when it is the same in every column. Give ``None`` and
  ``vertical=HybridLevels(...)`` or ``vertical=StoredPressure(...)`` (see
  ``fields.vertical``) when the pressure of a level depends on the column;
- ``values``: the BACKING array of the temperature (or other quantity): a NumPy
  array, a netCDF4 variable, an ``xarray.DataArray`` backed by a file, or any
  object with ``shape``, ``dtype`` and basic slicing by integers and slices. It
  is held by reference and read in contiguous blocks, in its stored order: the
  field never converts the whole of it. ``axes`` names its stored axes (default
  ``("time", "level", "latitude", "longitude")``, without ``"time"`` if ``times``
  is None; ``"pressure"`` is accepted for ``"level"``); the stored order of
  the levels and of the latitudes is that of the coordinate arrays as given
  (levels are put in ascending pressure and latitudes ascending internally);
- ``times``: ``datetime64`` array, ascending, or None;
- ``pressure_range``: ``(lowest, highest)`` hPa, for a column-dependent
  vertical only: the nominal range inside which a node counts as on the grid
  (default ``(0, inf)``: every node counts, and ``valid_weight_fraction``
  alone reports the nodes the columns do not support).

``GriddedField.from_dataset(ds, variable="temperature", description=None)``:
an ``xarray.Dataset`` with coordinates ``longitude``, ``latitude``,
``pressure`` (hPa) and, optionally, ``time``; the variable stays in its stored
order and is read lazily.

Reading: ``read_block(time_index, level_range, lat_range, lon_range, *,
with_values=True)`` -> ``Block`` (``fields.blocks``): a contiguous hyperslab in
stored order, returned in internal order (level, latitude, longitude) with
missing and masked values as NaN. Ranges: ``(start, stop)`` internal level and
latitude indices, ``(start, count)`` cyclic longitude indices (a range that
wraps a global grid is read as two stored slices). ``block_request(points,
time_index, with_values)`` -> ``BlockRequest`` (the ranges and bytes of the
smallest block covering the stencils of the ``(lon, lat, pressure)`` arrays in
``points``; None for fields that have no blocks). A small cache keeps the most
recent blocks (``limit_cache(nbytes)`` bounds it; the sampling functions set it
from ``memory_budget``). Blocks are copies made when read, and the cache lasts
between sampling calls: after changing a backing array in place, call
``clear_cache()``, or later calls may use the values read before the change.
``values(time_index)`` reads a WHOLE time step as float array (level, column):
for small fields and tests only.

Methods: ``horizontal_stencil(lon, lat)`` -> ``(columns [..., 4], weights
[..., 4], on_grid)``, columns indexing the flattened (latitude ascending,
longitude) grid; ``vertical_stencil(pressure)`` -> ``(levels [..., 2], weights
[..., 2], on_grid)`` (fixed levels only); ``evaluate(lon, lat, pressure,
time_index=None, block=None)`` -> ``(value, on_grid)``; ``centre(...)`` ->
``(value, supported)``; ``evaluate_blobs(lon [m, nh], lat, pressure [m, nz],
time_index, block)`` -> ``(value [m, nh, nz], on_grid)``;
``evaluate_layers(lon [..., nz], lat, pressure [nz], time_index, block, stencil)``
(points whose pressure depends only on the last index; ``stencil`` their
``layer_stencil(lon, lat)``, computed once for ``block_request(...,
stencils=[...])`` and the values); ``column_blobs`` (the
per-column brackets the factored method and the weight table use);
``vertical_identity(time_index, columns)`` (hash of the vertical description at
the columns). Attributes: ``longitude``, ``latitude`` (ascending), ``pressure``
(ascending; the nominal pressures of a hybrid field; None for a stored
pressure), ``dlon``, ``dlat``, ``periodic``, ``times``, ``pressure_range``,
``vertical``.

Science
-------
- Horizontal: bilinear in (longitude, latitude), in degrees. Query
  longitudes are brought into the grid's own range by whole turns of 360
  degrees. A global grid (longitudes spanning 360 degrees minus one step)
  is periodic: the last column neighbours the first. A regional grid is not:
  a point beyond its edge has no value. Latitude is never periodic.
- Vertical, fixed levels: linear in log(pressure) between the two neighbouring
  levels; outside the levels' range there is no value.
- Vertical, column-dependent levels (relation S-R7): the value at (lon, lat, p) is
  found by interpolating VERTICALLY WITHIN EACH of the (up to four) columns of
  the horizontal stencil that carry non-zero weight, linearly in log pressure
  between that column's two levels that bracket p, and then combining the
  column values with the bilinear weights. The point has a value only if every
  such column supports p (p between the pressure of its first and last level)
  and the values used are finite. The alternative order (bilinear on model
  levels first, then vertical) is a different operator when the level
  pressures vary between columns, and is not used.
- Missing data: a point has no value if it is off the grid or if any of the
  (up to eight) neighbours that carries non-zero weight is NaN; a NaN
  neighbour with zero weight (a point exactly on a grid line) is ignored.

Origin
------
New code. MATLAB used ``griddedInterpolant``/``scatteredInterpolant`` objects
(``sampling_core_v3.m``), whose NaN handling is the neighbour rule above only
approximately, and one fixed pressure axis for every column.

Validation
----------
``tests/sample/test_gridded.py``: constants, stencil sums, wrap, edges, NaN cells,
against ``scipy.interpolate.RegularGridInterpolator``. ``tests/sample/test_lazy.py``
(blocks, storage orders, the memory budget) and ``tests/sample/test_hybrid.py``
(column-dependent levels, closed form).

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
2026/12/02 [Claude] lazy blocks, stored axes, hybrid and stored-pressure levels
2026/12/02 [Claude] NaN surface pressure keeps the b == 0 levels; bounded level scan
2026/12/04 [Claude] evaluate_layers (nadir plans: one bracket per column and level)
2026/12/04 [Claude] layer_stencil: the horizontal stencil once for block and values
"""

import hashlib
from contextlib import contextmanager
from typing import NamedTuple

import numpy as np

from atmosgw.sample.fields.base import Field
from atmosgw.sample.fields.blocks import (
    Block,
    BlockCache,
    Hyperslab,
    cyclic_range,
    storage_itemsize,
)
from atmosgw.sample.fields.vertical import FixedLevels, HybridLevels, StoredPressure

_TOL_INDEX = 1e-9  # grid-index tolerance for a point exactly on an edge
_TOL_LOG_P = 1e-12
DEFAULT_CACHE_BYTES = 64 << 20  # block cache outside the sampling functions
_ALIASES = {"pressure": "level", "lat": "latitude", "lon": "longitude"}


class BlockRequest(NamedTuple):
    time_index: object
    level_range: tuple
    lat_range: tuple
    lon_range: tuple
    with_values: bool
    with_vertical: bool
    nbytes: int


class ColumnBlobs(NamedTuple):
    """Per-column vertical stencils of m blobs (see ``column_blobs``)."""

    cols: np.ndarray  # (m, nh, 4) horizontal stencil columns
    wb: np.ndarray  # (m, nh, 4) bilinear weights
    on_h: np.ndarray  # (m, nh)
    on_v: np.ndarray  # (m, nz) pressure usable and in the nominal range
    uidx: np.ndarray  # (m, nh, 4) pair index of each entry (n_pairs: none)
    u_meas: np.ndarray  # (n_pairs,) measurement of each pair
    u_col: np.ndarray  # (n_pairs,) column of each pair
    levs: np.ndarray  # (n_pairs, nz, 2) internal level indices
    wl: np.ndarray  # (n_pairs, nz, 2) vertical weights
    sup: np.ndarray  # (n_pairs, nz) the column supports the pressure


class LayerStencil(NamedTuple):
    """The horizontal stencil of the points of ``evaluate_layers`` (see
    ``layer_stencil``), computed once for the block request and the values."""

    cols: np.ndarray  # (..., nz, 4) horizontal stencil columns
    wb: np.ndarray  # (..., nz, 4) bilinear weights
    on_h: np.ndarray  # (..., nz)
    u_col: np.ndarray  # column-dependent levels: distinct columns with weight
    uidx: np.ndarray  # (..., nz, 4) row of u_col of each entry (u_col.size: none)


class GriddedField(Field):
    """See the module docstring."""

    def __init__(self, longitude, latitude, pressure, values, times=None, *,
                 description=None, axes=None, vertical=None, pressure_range=None):
        lon = _axis(longitude, "longitude")
        lat = _axis(latitude, "latitude")
        if np.any(np.diff(lon) <= 0):
            raise ValueError("longitude must be ascending.")
        self.dlon = _regular_step(lon, "longitude")
        self._lat_order = np.arange(lat.size)
        if lat[0] > lat[-1]:
            self._lat_order = self._lat_order[::-1].copy()
            lat = lat[::-1]
        if np.any(np.diff(lat) <= 0):
            raise ValueError("latitude must be monotonic.")
        self.dlat = _regular_step(lat, "latitude")
        self.longitude, self.latitude = lon, lat
        self.periodic = bool(abs(lon[-1] - lon[0] + self.dlon - 360.0)
                             < 1e-3 * self.dlon)

        if times is not None:
            times = np.asarray(times).astype("datetime64[us]")
            if times.ndim != 1 or times.size < 1 or np.any(np.isnat(times)):
                raise ValueError("times must be a 1-D array without NaT.")
            if np.any(np.diff(times.astype(np.int64)) <= 0):
                raise ValueError("times must be ascending.")
        self.times = times
        if not hasattr(values, "shape"):
            values = np.asarray(values)
        names = _axis_names(axes, ("time",) if times is not None else (),
                            "axes", "values")
        shape = tuple(values.shape)
        if len(shape) != len(names):
            raise ValueError(f"values has {len(shape)} dimensions; axes {names} "
                             f"names {len(names)}.")

        if vertical is None:
            if pressure is None:
                raise ValueError("give pressure, or vertical=HybridLevels(...) or "
                                 "StoredPressure(...).")
            vertical = FixedLevels(pressure)
        elif pressure is not None:
            raise ValueError("pressure must be None when vertical is given.")
        if isinstance(vertical, StoredPressure):
            vertical.attach(shape[names.index("level")])
        self.vertical = vertical
        n_lev = vertical.n_levels
        self._dims = {"time": None if times is None else times.size,
                      "level": n_lev, "latitude": lat.size, "longitude": lon.size}
        want = tuple(self._dims[a] for a in names)
        if shape != want:
            raise ValueError(f"values has shape {shape}; expected {want} for the "
                             f"axes {names} (time, pressure, latitude, longitude, "
                             "in that order unless axes says otherwise; without "
                             "time if times is None).")
        self._values = values
        self.axes = names
        self.pressure = vertical.nominal
        self._log_p = None if vertical.varies else np.log(vertical.pressure)
        if vertical.varies:
            self.pressure_range = (0.0, np.inf) if pressure_range is None \
                else (float(pressure_range[0]), float(pressure_range[1]))
        else:
            if pressure_range is not None:
                raise ValueError("pressure_range applies to column-dependent "
                                 "vertical coordinates only.")
            self.pressure_range = (float(vertical.pressure[0]),
                                   float(vertical.pressure[-1]))
        self._n_lev = n_lev
        self._itemsize = storage_itemsize(values)
        self._slab = Hyperslab(values, names, vertical.order, self._lat_order,
                               lon.size)
        self._slab_aux = None  # surface pressure or pressure
        self._aux_itemsize = 8
        self._setup_vertical(vertical, times is not None)
        self.column_dependent = bool(vertical.varies)
        self._hull_limit = None
        self._cache = BlockCache()
        self._cache.set_limit(DEFAULT_CACHE_BYTES)
        self._memo = {}  # single-entry memos: surface pressure hull, level bounds
        self.description = description or (
            f"gridded field, {lon.size} x {lat.size} points, {n_lev} levels, "
            f"{0 if times is None else times.size} time steps")

    def _setup_vertical(self, vertical, has_time):
        n_lon = self.longitude.size
        leading = ("time",) if has_time else ()
        if isinstance(vertical, HybridLevels):
            backing = vertical.surface_pressure
            if backing is None:
                raise ValueError("HybridLevels needs surface_pressure data.")
            if not hasattr(backing, "shape"):
                backing = vertical.surface_pressure = np.asarray(backing)
            names = _axis_names(vertical.axes, leading, "axes", "surface pressure",
                                level=False)
            want = tuple(1 if a == "level" else self._dims[a] for a in names)
            if tuple(backing.shape) != want:
                raise ValueError(f"surface_pressure has shape "
                                 f"{tuple(backing.shape)}; expected {want} for "
                                 f"the axes {names}.")
            self._slab_aux = Hyperslab(
                backing, names, np.zeros(1, dtype=np.int64) if "level" in names
                else None, self._lat_order, n_lon)
        elif isinstance(vertical, StoredPressure):
            backing = vertical.pressure
            if not hasattr(backing, "shape"):
                backing = vertical.pressure = np.asarray(backing)
            names = self.axes if vertical.axes is None else _axis_names(
                vertical.axes, leading, "axes", "stored pressure")
            want = tuple(self._dims[a] for a in names)
            if tuple(backing.shape) != want:
                raise ValueError(f"the stored pressure has shape "
                                 f"{tuple(backing.shape)}; expected {want} for "
                                 f"the axes {names}.")
            self._aux_itemsize = storage_itemsize(backing)
            self._slab_aux = Hyperslab(backing, names, vertical.order,
                                       self._lat_order, n_lon)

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
        allowed = (("time",) if times is not None else ()) + (
            "pressure", "latitude", "longitude")
        extra = [d for d in da.dims if d not in allowed]
        if extra:
            raise ValueError(f"{variable!r} has unexpected dimensions {extra}; "
                             "select them first.")
        description = description or str(ds.attrs.get("title", "")) or (
            f"model dataset, variable {variable!r}")
        field = cls(da["longitude"].values, da["latitude"].values,
                    da["pressure"].values, da, times, description=description,
                    axes=tuple(str(d) for d in da.dims))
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
        """Linear-in-log-pressure stencil: (levels [..., 2], weights, on_grid).
        Fixed levels only."""
        if self.vertical.varies:
            raise NotImplementedError(
                "the level pressures vary between columns: there is no single "
                "vertical stencil; use column_blobs or evaluate.")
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

    # reading

    def _step(self, time_index):
        if self.times is None:
            return None
        if time_index is None or not 0 <= int(time_index) < self.times.size:
            raise IndexError(f"time_index {time_index!r} is outside the "
                             f"{self.times.size} time steps.")
        return int(time_index)

    @contextmanager
    def limit_cache(self, nbytes, hull_limit=None):
        """Bound the block cache to ``nbytes`` while the context is open, and
        (``hull_limit``, bytes) the surface-pressure or pressure area a request
        may read to find its levels: a request whose columns cover more than that
        is not scanned but asked for all levels, which the caller's block share
        then refuses (it would otherwise read an unbounded area first)."""
        before = (self._cache.limit, self._hull_limit)
        self._cache.set_limit(nbytes)
        self._hull_limit = hull_limit
        try:
            yield self
        finally:
            self._cache.set_limit(before[0])
            self._hull_limit = before[1]

    def clear_cache(self):
        """Forget the cached blocks."""
        self._cache.clear()
        self._memo = {}

    def read_block(self, time_index, level_range, lat_range, lon_range, *,
                   with_values=True, with_vertical=True):
        """A ``Block`` (see the module docstring); ``time_index`` None only for
        a field without times. ``with_vertical=False`` skips the surface
        pressure or pressure of a column-dependent field (not needed to read
        values at known cells); ``with_values=False`` skips the values (not
        needed to find the vertical stencils)."""
        t = self._step(time_index)
        n_lat, n_lon = self.latitude.size, self.longitude.size
        k0, k1 = int(level_range[0]), int(level_range[1])
        j0, j1 = int(lat_range[0]), int(lat_range[1])
        i0, count = int(lon_range[0]), int(lon_range[1])
        if not (0 <= k0 < k1 <= self._n_lev and 0 <= j0 < j1 <= n_lat
                and 0 <= i0 < n_lon and 1 <= count <= n_lon
                and (self.periodic or i0 + count <= n_lon)):
            raise ValueError(f"block ranges levels {level_range}, latitudes "
                             f"{lat_range}, longitudes {lon_range} are outside "
                             f"the grid ({self._n_lev} levels, {n_lat} x {n_lon}"
                             f"{', periodic' if self.periodic else ''}).")
        args = (t, (k0, k1), (j0, j1), (i0, count), bool(with_values),
                bool(with_vertical))
        block = self._cache.find(*args)
        if block is None:
            block = self._load_block(*args)
            self._cache.add(block)
        return block

    def _load_block(self, t, level_range, lat_range, lon_range, with_values,
                    with_vertical):
        values = surface = pressure = None
        if with_values:
            values = self._slab.read(t, level_range, lat_range, lon_range)
        if with_vertical and isinstance(self.vertical, HybridLevels):
            surface = self._surface(t, lat_range, lon_range)
        elif with_vertical and isinstance(self.vertical, StoredPressure):
            pressure = self._slab_aux.read(t, level_range, lat_range, lon_range)
        return Block(t, level_range, lat_range, lon_range, self.longitude.size,
                     self.periodic, values, surface, pressure, self.vertical,
                     has_vertical=with_vertical or not self.vertical.varies)

    def _surface(self, t, lat_range, lon_range):
        """Surface pressure (units of ``a``) over a range, float64 (lat, lon)."""
        key = ("surface", t, tuple(lat_range), tuple(lon_range))
        if self._memo.get("surface", (None,))[0] != key:
            raw = self._slab_aux.read(t, (0, 1), lat_range, lon_range)[0]
            self._memo["surface"] = (key, self.vertical.surface_to_pressure(raw))
        return self._memo["surface"][1]

    def _level_bounds(self, t, lat_range, lon_range):
        """Lowest and highest pressure (hPa) of every internal level in a range
        of columns."""
        vertical = self.vertical
        if isinstance(vertical, HybridLevels):
            ps = self._surface(t, lat_range, lon_range)
            if not np.isfinite(ps).any():
                # only the levels with b == 0 exist; the others bracket nothing
                low, high = vertical.level_bounds(0.0, 0.0)
                fixed = vertical.b == 0
                return np.where(fixed, low, np.inf), np.where(fixed, high, np.inf)
            return vertical.level_bounds(np.nanmin(ps), np.nanmax(ps))
        key = ("bounds", t, tuple(lat_range), tuple(lon_range))
        if self._memo.get("bounds", (None,))[0] != key:
            low = np.empty(self._n_lev)
            high = np.empty(self._n_lev)
            for k in range(self._n_lev):  # one level at a time: bounded memory
                slab = self._slab_aux.read(t, (k, k + 1), lat_range, lon_range)
                if np.isfinite(slab).any():
                    low[k], high[k] = np.nanmin(slab), np.nanmax(slab)
                else:
                    low[k], high[k] = np.nan, np.nan
            self._memo["bounds"] = (key, (vertical.scale * low,
                                          vertical.scale * high))
        return self._memo["bounds"][1]

    def _level_range(self, t, lat_range, lon_range, p_lo, p_hi):
        """Internal levels that can bracket pressures between p_lo and p_hi in
        any column of the range: half-open, at least two levels."""
        n = self._n_lev
        if not p_lo <= p_hi:  # no usable pressure
            return 0, 2
        bounds = self._level_bounds(t, lat_range, lon_range)
        if bounds is None or np.isnan(bounds[0]).any() or np.isnan(bounds[1]).any():
            return 0, n
        low, high = bounds
        k0 = max(int(np.sum(high < p_lo)) - 1, 0)
        k1 = min(int(np.sum(low <= p_hi)) + 1, n)
        if k1 - k0 < 2:
            k1 = min(k0 + 2, n)
            k0 = k1 - 2
        return k0, k1

    def block_request(self, points, time_index=None, with_values=True,
                      with_vertical=True, stencils=None):
        """The smallest block covering the stencils of ``points``, a list of
        ``(lon, lat, pressure)`` arrays (each triple broadcasts as in
        ``evaluate``). ``stencils``: optional list aligned with ``points``, the
        ``layer_stencil`` of a triple (used instead of recomputing it) or None.
        On column-dependent levels a stencil's block covers its columns with
        weight (the only ones ``evaluate_layers`` reads)."""
        cols, levels, p_lo, p_hi = [], [], np.inf, 0.0
        stencils = [None] * len(points) if stencils is None else stencils
        for (lon, lat, pressure), stencil in zip(points, stencils):
            if stencil is None:
                c, _, on_h = self.horizontal_stencil(lon, lat)
                cols.append(c[on_h].reshape(-1))
            elif stencil.u_col is not None:
                cols.append(stencil.u_col)
            else:
                cols.append(stencil.cols[stencil.on_h].reshape(-1))
            p = np.asarray(pressure, dtype=np.float64)
            if self.vertical.varies:
                with np.errstate(invalid="ignore"):
                    use = np.isfinite(p) & (p > 0) & self.pressure_in_range(p)
                if use.any():
                    p_lo, p_hi = min(p_lo, float(p[use].min())), max(
                        p_hi, float(p[use].max()))
            else:
                levs, _, on_v = self.vertical_stencil(p)
                levels.append(levs[on_v].reshape(-1))
        return self._request(cols, levels, p_lo, p_hi, time_index, with_values,
                             with_vertical)

    def request_from_stencils(self, columns, levels, time_index=None):
        """The values block for cells already known: ``columns`` and
        ``levels`` are lists of arrays of the column and (internal) level
        indices they use. Works for every vertical kind and reads no surface
        pressure or pressure."""
        return self._request(columns, levels, np.inf, 0.0, time_index, True, False,
                             explicit_levels=True)

    def _request(self, cols, levels, p_lo, p_hi, time_index, with_values,
                 with_vertical, explicit_levels=False):
        t = self._step(time_index)
        n_lon = self.longitude.size
        c = np.concatenate(cols) if cols else np.zeros(0, dtype=np.int64)
        lev = np.concatenate(levels) if levels else np.zeros(0, dtype=np.int64)
        lev_lo, lev_hi = (int(lev.min()), int(lev.max()) + 1) if lev.size else (0, 0)
        if c.size:
            rows = c // n_lon
            lat_range = (int(rows.min()), int(rows.max()) + 1)
            lon_range = cyclic_range(c % n_lon, n_lon, self.periodic)
        else:
            lat_range, lon_range = (0, 1), (0, 1)
        cells = (lat_range[1] - lat_range[0]) * lon_range[1]
        if self.vertical.varies and not explicit_levels:
            if self._hull_limit is not None and cells * 8 > self._hull_limit:
                level_range = (0, self._n_lev)  # too wide to scan: the share says no
            else:
                level_range = self._level_range(t, lat_range, lon_range, p_lo, p_hi)
        else:
            level_range = (lev_lo, lev_hi) if lev_hi > lev_lo else (0, 2)
        level_range = (level_range[0], max(level_range[1], level_range[0] + 1))
        nl = level_range[1] - level_range[0]
        cells = (lat_range[1] - lat_range[0]) * lon_range[1]
        nbytes = 0
        if with_values:
            nbytes += nl * cells * self._itemsize
        if with_vertical and isinstance(self.vertical, HybridLevels):
            nbytes += cells * 8
        elif with_vertical and isinstance(self.vertical, StoredPressure):
            nbytes += nl * cells * self._aux_itemsize
        return BlockRequest(t, level_range, lat_range, lon_range, bool(with_values),
                            bool(with_vertical), int(nbytes))

    def _auto_block(self, points, time_index, with_values=True, with_vertical=True,
                    stencils=None):
        request = self.block_request(points, time_index, with_values, with_vertical,
                                     stencils)
        return self.read_block(request.time_index, request.level_range,
                               request.lat_range, request.lon_range,
                               with_values=with_values,
                               with_vertical=with_vertical)

    def values(self, time_index=None):
        """One WHOLE time step as float array (level, column), levels ascending
        in pressure, columns the flattened (latitude ascending, longitude) grid.
        Reads everything: for small fields and tests."""
        t = self._step(time_index)
        n_lat, n_lon = self.latitude.size, self.longitude.size
        block = self._load_block(t, (0, self._n_lev), (0, n_lat), (0, n_lon), True,
                                 False)
        return block.values.reshape(self._n_lev, -1)

    # evaluation

    def evaluate(self, lon, lat, pressure, time_index=None, block=None):
        value, on, _ = self._evaluate(lon, lat, pressure, time_index, block)
        return value, on

    def centre(self, lon, lat, pressure, time_index=None, block=None):
        """``(value, supported)`` at points: ``supported`` is True where the
        point's vertical position is inside the field's vertical range (every
        weighted column, for column-dependent levels), whatever the values."""
        value, _, supported = self._evaluate(lon, lat, pressure, time_index, block)
        if supported is None:
            supported = self.pressure_in_range(pressure)
        return value, supported

    def evaluate_blobs(self, lon, lat, pressure, time_index=None, block=None):
        """Values at the nodes of m blobs: ``lon``, ``lat`` (m, nh) horizontal
        nodes and ``pressure`` (m, nz) vertical nodes -> ``(value, on_grid)``
        of shape (m, nh, nz)."""
        if not self.vertical.varies:
            return self.evaluate(lon[:, :, None], lat[:, :, None],
                                 pressure[:, None, :], time_index, block)
        if block is None:
            block = self._auto_block([(lon, lat, pressure[:, None, :])], time_index)
        cb = self.column_blobs(lon, lat, pressure, block)
        return self.blob_values(cb, block)

    def layer_stencil(self, lon, lat):
        """``LayerStencil`` of the points ``lon``, ``lat`` (..., nz) of
        ``evaluate_layers``: the horizontal stencil and, on column-dependent
        levels, the distinct columns with weight (else None)."""
        cols, wb, on_h = self.horizontal_stencil(lon, lat)  # (..., nz, 4)
        if not self.vertical.varies:
            return LayerStencil(cols, wb, on_h, None, None)
        used = wb != 0
        u_col, inverse = np.unique(cols[used], return_inverse=True)
        uidx = np.full(cols.shape, u_col.size, dtype=np.int64)
        uidx[used] = inverse.reshape(-1)
        return LayerStencil(cols, wb, on_h, u_col, uidx)

    def evaluate_layers(self, lon, lat, pressure, time_index=None, block=None,
                        stencil=None):
        """Values at points whose pressure depends only on their last index:
        ``lon``, ``lat`` (..., nz), ``pressure`` (nz,) -> ``(value, on_grid)`` of
        the shape of ``lon``; the same values as ``evaluate``. On column-dependent
        levels each distinct column of the stencils is bracketed once per
        pressure, not once per point (the slanted blobs of nadir plans).
        ``stencil``: their ``layer_stencil``, if already computed."""
        pressure = np.asarray(pressure, dtype=np.float64)
        if stencil is None:
            stencil = self.layer_stencil(lon, lat)
        if block is None:
            block = self._auto_block([(lon, lat, pressure)], time_index,
                                     stencils=[stencil])
        if not self.vertical.varies:
            value, on, _ = self._evaluate(lon, lat, pressure, time_index, block,
                                          horizontal=stencil[:3])
            return value, on
        cols, wb, on_h, u_col, uidx = stencil
        k, w1, sup = column_brackets(block.column_pressure(u_col),
                                     np.broadcast_to(pressure, (u_col.size,
                                                                pressure.size)))
        k = block.k0 + k
        v0, v1 = block.gather(k, u_col[:, None]), block.gather(k + 1, u_col[:, None])
        bad = (np.isnan(v0) & (w1 != 1)) | (np.isnan(v1) & (w1 != 0))
        column_value = np.where(np.isnan(v0), 0.0, v0) * (1.0 - w1) \
            + np.where(np.isnan(v1), 0.0, v1) * w1
        # a last row for the entries without a column (zero weight)
        column_value = np.vstack([column_value, np.zeros((1, pressure.size))])
        ok_column = np.vstack([sup & ~bad, np.ones((1, pressure.size), bool)])
        level =np.broadcast_to(np.arange(pressure.size), cols.shape[:-1])
        with np.errstate(invalid="ignore"):
            on = on_h & np.isfinite(pressure) & (pressure > 0) \
                & self.pressure_in_range(pressure)
        total = np.zeros(on.shape)
        ok = on.copy()
        for a in range(4):
            total += wb[..., a] * column_value[uidx[..., a], level]
            ok &= ok_column[uidx[..., a], level]
        return np.where(ok, total, np.nan), on

    def _evaluate(self, lon, lat, pressure, time_index, block, horizontal=None):
        """``horizontal``: the horizontal stencil of the points, if known (fixed
        levels; with ``block`` given)."""
        if self.vertical.varies:
            return self._evaluate_columns(lon, lat, pressure, time_index, block)
        columns, w_h, on_h = (self.horizontal_stencil(lon, lat) if horizontal is None
                              else horizontal)
        levels, w_v, on_v = self.vertical_stencil(pressure)
        if block is None:
            block = self._auto_block([(lon, lat, pressure)], time_index)
        shape = np.broadcast_shapes(columns.shape[:-1], levels.shape[:-1])
        total = np.zeros(shape)
        bad = np.zeros(shape, dtype=bool)
        for c in range(4):
            for k in range(2):
                weight = w_h[..., c] * w_v[..., k]
                v = block.gather(levels[..., k], columns[..., c])
                missing = np.isnan(v)
                bad |= missing & (weight != 0)
                v[missing] = 0.0
                total += v * weight
        on = np.broadcast_to(on_h & on_v, shape)
        value = np.where(on & ~bad, total, np.nan)
        return value, on, None

    def _evaluate_columns(self, lon, lat, pressure, time_index, block):
        """Relation S-R7 at arbitrary broadcast points (vertical interpolation
        within each weighted column, then the bilinear weights)."""
        lon, lat, p = np.broadcast_arrays(np.asarray(lon, dtype=np.float64),
                                          np.asarray(lat, dtype=np.float64),
                                          np.asarray(pressure, dtype=np.float64))
        shape = lon.shape
        lon, lat, p = lon.reshape(-1), lat.reshape(-1), p.reshape(-1)
        if block is None:
            block = self._auto_block([(lon, lat, p)], time_index)
        cols, wb, levs, wl, on, supported = self.point_stencil(lon, lat, p, block)
        v0 = block.gather(levs[..., 0], cols)
        v1 = block.gather(levs[..., 1], cols)
        w0, w1 = wl[..., 0], wl[..., 1]
        bad = (np.isnan(v0) & (w0 != 0)) | (np.isnan(v1) & (w1 != 0))
        column_value = (np.where(np.isnan(v0), 0.0, v0) * w0
                        + np.where(np.isnan(v1), 0.0, v1) * w1)
        used = wb != 0
        total = np.sum(wb * column_value, axis=1)
        ok = supported & ~np.any(used & bad, axis=1)
        value = np.where(on & ok, total, np.nan)
        return value.reshape(shape), on.reshape(shape), supported.reshape(shape)

    def point_stencil(self, lon, lat, pressure, block=None, time_index=None):
        """Stencils of N points, for fixed and column-dependent levels alike:
        ``(columns [N, 4], weights [N, 4], levels [N, 4, 2], level weights
        [N, 4, 2], on_grid [N], supported [N])``: for each of the four columns of
        the horizontal stencil its two bracketing levels and their weights at the
        point's pressure; ``on_grid`` as ``evaluate``; ``supported`` True where
        every weighted column supports the pressure (fixed levels: where the
        pressure is inside the vertical range). ``block`` needs the vertical
        data (surface pressure or pressure) for column-dependent levels."""
        lon, lat, p = (np.asarray(x, dtype=np.float64).reshape(-1) for x in
                       np.broadcast_arrays(lon, lat, pressure))
        n = lon.size
        cols, wb, on_h = self.horizontal_stencil(lon, lat)
        if not self.vertical.varies:
            levs, wl, on_v = self.vertical_stencil(p)
            return (cols, wb, np.broadcast_to(levs[:, None, :], (n, 4, 2)),
                    np.broadcast_to(wl[:, None, :], (n, 4, 2)), on_h & on_v,
                    self.pressure_in_range(p))
        if block is None:
            block = self._auto_block([(lon, lat, p)], time_index,
                                     with_values=False)
        flat_cols = cols.reshape(-1)
        k, w1, sup = column_brackets(block.column_pressure(flat_cols),
                                     np.repeat(p, 4)[:, None])
        k = block.k0 + k[:, 0]
        w1 = w1[:, 0]
        levs = np.stack([k, k + 1], axis=-1).reshape(n, 4, 2)
        wl = np.stack([1.0 - w1, w1], axis=-1).reshape(n, 4, 2)
        supported = np.all((wb == 0) | sup[:, 0].reshape(n, 4), axis=1)
        with np.errstate(invalid="ignore"):
            on_v = np.isfinite(p) & (p > 0) & self.pressure_in_range(p)
        return cols, wb, levs, wl, on_h & on_v, supported

    def column_blobs(self, lon, lat, pressure, block):
        """The per-column vertical stencils of m blobs on a column-dependent
        field: ``lon``, ``lat`` (m, nh), ``pressure`` (m, nz), ``block`` a block
        covering them. Pairs (measurement, column) are the distinct columns
        with non-zero weight in the measurement's horizontal stencils; for each
        pair, the two bracketing levels and weights of every vertical node in
        that column and whether the column supports the node's pressure."""
        m, nz = pressure.shape
        n_cols = self.longitude.size * self.latitude.size
        cols, wb, on_h = self.horizontal_stencil(lon, lat)
        used = wb != 0
        key = (np.arange(m, dtype=np.int64)[:, None, None] * n_cols + cols)[used]
        unique, inverse = np.unique(key, return_inverse=True)
        n_pairs = unique.size
        uidx = np.full(cols.shape, n_pairs, dtype=np.int64)
        uidx[used] = inverse.reshape(-1)
        u_meas = unique // n_cols
        u_col = unique - u_meas * n_cols
        with np.errstate(invalid="ignore"):
            on_v = np.isfinite(pressure) & (pressure > 0) \
                & self.pressure_in_range(pressure)
        k, w1, sup = column_brackets(block.column_pressure(u_col), pressure[u_meas])
        k = block.k0 + k
        levs = np.stack([k, k + 1], axis=-1)
        wl = np.stack([1.0 - w1, w1], axis=-1)
        return ColumnBlobs(cols, wb, on_h, on_v, uidx, u_meas, u_col, levs, wl, sup)

    def blob_values(self, cb, block):
        """Node values (m, nh, nz) and on-grid flags from ``column_blobs``."""
        v0 = block.gather(cb.levs[..., 0], cb.u_col[:, None])
        v1 = block.gather(cb.levs[..., 1], cb.u_col[:, None])
        w0, w1 = cb.wl[..., 0], cb.wl[..., 1]
        bad = (np.isnan(v0) & (w0 != 0)) | (np.isnan(v1) & (w1 != 0))
        column_value = (np.where(np.isnan(v0), 0.0, v0) * w0
                        + np.where(np.isnan(v1), 0.0, v1) * w1)
        # a last row for the entries without a column (zero weight)
        column_value = np.vstack([column_value, np.zeros((1, column_value.shape[1]))])
        ok_pair = np.vstack([cb.sup & ~bad, np.ones((1, cb.sup.shape[1]), bool)])
        m, nh = cb.on_h.shape
        on = cb.on_h[:, :, None] & cb.on_v[:, None, :]
        total = np.zeros(on.shape)
        ok = on.copy()
        for a in range(4):
            u = cb.uidx[:, :, a]
            total += cb.wb[:, :, a, None] * column_value[u]
            ok &= ok_pair[u]
        return np.where(ok, total, np.nan), on

    # identity

    def vertical_identity(self, time_index=None, columns=None):
        """SHA-256 of the vertical description of a time step at the given
        columns (flattened indices): the coefficients and, for column-dependent
        levels, the surface pressure or pressure of those columns, read lazily
        one latitude row at a time."""
        t = self._step(time_index)
        h = hashlib.sha256()
        h.update(self.vertical.identity_bytes())
        if self.vertical.varies:
            cols = np.unique(np.asarray(columns, dtype=np.int64).reshape(-1))
            h.update(cols.tobytes())
            if cols.size:
                n_levels = 1 if isinstance(self.vertical, HybridLevels) \
                    else self._n_lev
                data = self._cells(self._slab_aux, n_levels, t, cols)
                if isinstance(self.vertical, HybridLevels):
                    data = self.vertical.surface_to_pressure(data)
                h.update(np.ascontiguousarray(data, dtype=np.float64).tobytes())
        return h.hexdigest()

    def _cells(self, slab, n_levels, t, cols):
        """Values (len(cols), n_levels) of the sorted columns, by latitude row."""
        n_lon = self.longitude.size
        out = np.empty((cols.size, n_levels))
        row = cols // n_lon
        for part in np.split(np.arange(cols.size), np.flatnonzero(np.diff(row)) + 1):
            j = int(row[part[0]])
            ii = cols[part] - j * n_lon
            i0, count = cyclic_range(ii, n_lon, self.periodic)
            block = slab.read(t, (0, n_levels), (j, j + 1), (i0, count))
            out[part] = block[:, 0, (ii - i0) % n_lon].T
        return out


# supporting functions


def column_brackets(pressure, p):
    """Vertical stencils in columns: ``pressure`` (rows, levels), increasing
    along each row (ValueError otherwise), and ``p`` (rows, q) -> ``(k [rows,
    q], w [rows, q], supported [rows, q])``: the lower of the two bracketing
    levels (block-local index), the weight of the upper one (linear in log
    pressure, in [0, 1]) and whether p lies between the first and last level of
    the row (tolerance 1e-12 in log p; False for p not positive and finite)."""
    n = pressure.shape[1]
    with np.errstate(invalid="ignore", divide="ignore"):
        log_levels = np.log(pressure)
        q = np.log(np.where(p > 0, p, np.nan))
    # only the leading run of finite levels of a column counts (a missing surface
    # pressure leaves the levels with b == 0, at the top, and nothing below)
    lead = np.cumprod(np.isfinite(log_levels), axis=1).astype(bool)
    n_lead = lead.sum(axis=1)
    use = np.where(lead, log_levels, np.inf)
    steps = np.where(lead[:, 1:],
                     np.diff(np.where(lead, log_levels, 0.0), axis=1), 1.0)
    if n < 2 or not np.all(steps > 0):
        raise ValueError("the level pressures must increase with level index "
                         "in every column used (and the block needs at least 2 "
                         "levels).")
    rows = np.arange(pressure.shape[0])[:, None]
    last = use[np.arange(pressure.shape[0]), np.maximum(n_lead - 1, 0)][:, None]
    sup = np.isfinite(q) & (n_lead > 0)[:, None] & (q >= use[:, :1] - _TOL_LOG_P) \
        & (q <= last + _TOL_LOG_P)
    count = np.zeros(p.shape, dtype=np.int64)
    for level in range(n):
        count += use[:, level:level + 1] <= q
    k = np.clip(count - 1, 0, n - 2)
    low, high = use[rows, k], use[rows, k + 1]
    with np.errstate(invalid="ignore"):
        w = np.clip((q - low) / (high - low), 0.0, 1.0)
    return k, np.where(sup, np.nan_to_num(w), 0.0), sup


def _axis_names(axes, leading, what, who, level=True):
    if axes is None:
        names = leading + (("level",) if level else ()) + ("latitude", "longitude")
    else:
        names = tuple(_ALIASES.get(str(a), str(a)) for a in axes)
    allowed = ("time", "level", "latitude", "longitude")
    if len(set(names)) != len(names) or any(a not in allowed for a in names):
        raise ValueError(f"{what} {names} of the {who} must be distinct names "
                         f"from {allowed}.")
    if ("time" in names) != ("time" in leading):
        raise ValueError(f"the {who} has a time axis if and only if times is "
                         f"given; {what} is {names}.")
    if "latitude" not in names or "longitude" not in names or (
            level and "level" not in names):
        raise ValueError(f"{what} {names} of the {who} lacks a required axis.")
    return names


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
