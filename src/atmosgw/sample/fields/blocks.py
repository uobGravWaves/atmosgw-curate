"""
Blocks: contiguous hyperslabs of a stored model array, read lazily.

Inputs and outputs
------------------
``Hyperslab(backing, axes, level_order, lat_order, n_lon)``: reads a block of
any array-like (a NumPy array, a netCDF4 variable, an ``xarray.DataArray`` on a
file, or any object with ``shape``, ``dtype`` and basic slicing by integers and
slices) in STORED order, and returns it in INTERNAL order (level, latitude,
longitude). ``axes`` names the stored axes: a permutation of ``"time"``,
``"level"``, ``"latitude"`` and ``"longitude"`` (``"time"`` and ``"level"``
may be absent). ``level_order`` and ``lat_order`` give the stored index of
each internal level and latitude row (descending latitude, or levels stored
top-down, are handled here); longitudes are in the stored order, which is the
internal one. ``Hyperslab.read(time_index, level_range, lat_range,
lon_range)``: ranges are half-open ``(start, stop)`` for levels and latitudes
and ``(start, count)`` for longitudes, the longitude range being cyclic: a
range that wraps the end of a global grid is read as two stored slices. Returns
a float array (level, latitude, longitude): masked values (netCDF4 masked
arrays) and integer types are decoded (masked to NaN; integers to float64).
The array is always a copy (a snapshot at the time of reading), never a view
of the backing.

``Block``: the values (and, for column-dependent vertical coordinates, the
surface pressure or the pressure) of one such range, with ``gather(levels,
columns)`` (float64 values at internal level indices and flattened
(latitude, longitude) column indices; indices outside the block return
arbitrary values and are the caller's to mask), ``column_pressure(columns)``,
``nbytes``, and ``covers(...)``. ``BlockCache``: the few most recent blocks,
bounded in bytes; a request covered by a cached block gets that block.

``cyclic_range(indices, n, periodic)`` -> ``(start, count)``: the shortest
(cyclic, if periodic) range covering the integer indices.

Science
-------
No science: only the order of axes and the cyclic cover are decided here. An
index range that is not a monotone run of stored indices (levels in an arbitrary
order) is read as the hull of the stored indices and then picked, so the read
transiently holds the hull as well as the block.

Origin
------
New code.

Validation
----------
``tests/sample/test_lazy.py``: every storage order, descending latitude, wrapping
longitude ranges (two reads), masked arrays and the cache.

Status
------
New and preliminary. AI-written (Claude); not yet reviewed line by line.

Usage
-----
>>> import numpy as np
>>> from atmosgw.sample.fields.blocks import Hyperslab
>>> data = np.arange(2 * 3 * 4, dtype=float).reshape(2, 3, 4)
>>> slab = Hyperslab(data, ("level", "latitude", "longitude"),
...                  np.arange(2), np.arange(3), 4)
>>> slab.read(None, (0, 2), (1, 2), (3, 2)).tolist()  # wraps: columns 3, 0
[[[7.0, 4.0]], [[19.0, 16.0]]]

Change log
----------
2026/12/02 [Claude] first version
2026/12/02 [Claude] blocks are always copies, never views of the backing
"""

from collections import OrderedDict

import numpy as np

_INTERNAL = ("level", "latitude", "longitude")
_ALIASES = {"pressure": "level", "lat": "latitude", "lon": "longitude"}


def cyclic_range(indices, n, periodic):
    """``(start, count)`` of the shortest range of 0..n-1 covering the indices
    (cyclic if ``periodic``); ``(0, 1)`` if there are none."""
    u = np.unique(np.asarray(indices, dtype=np.int64))
    if u.size == 0:
        return 0, 1
    if not periodic:
        return int(u[0]), int(u[-1] - u[0] + 1)
    gaps = np.diff(np.append(u, u[0] + n))  # distance to the next index, cyclic
    k = int(np.argmax(gaps))
    return int(u[(k + 1) % u.size]), int(n - gaps[k] + 1)


def decode(x):
    """A float array from what a backing returns: masked entries become NaN,
    integers become float64, float32 stays float32."""
    if np.ma.isMaskedArray(x):
        kind, size = x.dtype.kind, x.dtype.itemsize
        x = x.astype(np.float32 if kind == "f" and size <= 4 else np.float64)
        return np.ma.filled(x, np.nan)
    x = np.asarray(x)
    if x.dtype.kind != "f":
        return x.astype(np.float64)
    return x.astype(np.float32) if x.dtype.itemsize < 4 else x


def storage_itemsize(backing):
    """Bytes per decoded value of a backing (4 for float32, otherwise 8)."""
    dtype = np.dtype(getattr(backing, "dtype", np.float64))
    return 4 if dtype.kind == "f" and dtype.itemsize <= 4 else 8


class Hyperslab:
    """Blocks of one stored array, in internal order (see the module docstring)."""

    def __init__(self, backing, axes, level_order, lat_order, n_lon):
        axes = tuple(_ALIASES.get(a, a) for a in axes)
        known = ("time",) + _INTERNAL
        if len(set(axes)) != len(axes) or any(a not in known for a in axes):
            raise ValueError(f"axes {axes} must be distinct names from {known}.")
        if "latitude" not in axes or "longitude" not in axes:
            raise ValueError("axes must include 'latitude' and 'longitude'.")
        self.backing, self.axes = backing, axes
        self.level_order = (None if level_order is None
                            else np.asarray(level_order, dtype=np.int64))
        if (self.level_order is not None) != ("level" in axes):
            raise ValueError("axes has 'level' if and only if levels are given.")
        self.lat_order = np.asarray(lat_order, dtype=np.int64)
        self.n_lon = int(n_lon)
        self.itemsize = storage_itemsize(backing)

    def read(self, time_index, level_range, lat_range, lon_range):
        """The block, float array (level, latitude, longitude)."""
        k0, k1 = level_range
        j0, j1 = lat_range
        i0, count = lon_range
        stored = {}
        if self.level_order is not None:
            sk = self.level_order[k0:k1]
            stored["level"] = (sk, int(sk.min()), int(sk.max()) + 1)
        sj = self.lat_order[j0:j1]
        stored["latitude"] = (sj, int(sj.min()), int(sj.max()) + 1)
        first = min(count, self.n_lon - i0)
        pieces = [(i0, first)] + ([(0, count - first)] if count > first else [])
        names = [a for a in self.axes if a != "time"]
        parts = []
        for start, size in pieces:
            index = []
            for axis in self.axes:
                if axis == "time":
                    index.append(0 if time_index is None else int(time_index))
                elif axis == "longitude":
                    index.append(slice(start, start + size))
                else:
                    index.append(slice(*stored[axis][1:]))
            raw = decode(self.backing[tuple(index)])
            raw = raw.transpose([names.index(a) for a in _INTERNAL if a in names])
            internal = [a for a in _INTERNAL if a in names]
            for axis in ("level", "latitude"):
                if axis in stored:
                    raw = _pick(raw, stored[axis][0] - stored[axis][1],
                                internal.index(axis))
            parts.append(raw)
        out = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=-1)
        out = out if "level" in names else out[None]
        # always a snapshot, never a view of the backing
        return out if out.flags.owndata else out.copy()


class Block:
    """Values (and vertical-coordinate data) of one range; see the module
    docstring."""

    def __init__(self, time_index, level_range, lat_range, lon_range, n_lon,
                 periodic, values, surface=None, pressure=None, vertical=None,
                 has_vertical=True):
        self.time_index = time_index
        self.k0, self.k1 = level_range
        self.j0, self.j1 = lat_range
        self.i0, self.count = lon_range
        self.n_lon, self.periodic = int(n_lon), bool(periodic)
        self.values, self.surface, self.pressure = values, surface, pressure
        self.vertical = vertical
        self.has_vertical = has_vertical

    @property
    def nbytes(self):
        return int(sum(a.nbytes for a in (self.values, self.surface, self.pressure)
                       if a is not None))

    def _local(self, columns):
        row = columns // self.n_lon
        lat = np.clip(row - self.j0, 0, self.j1 - self.j0 - 1)
        lon = np.clip((columns - row * self.n_lon - self.i0) % self.n_lon, 0,
                      self.count - 1)
        return lat, lon

    def gather(self, levels, columns):
        """Float64 values at the (broadcast) level and column indices."""
        lat, lon = self._local(np.asarray(columns))
        level = np.clip(np.asarray(levels) - self.k0, 0, self.k1 - self.k0 - 1)
        return np.asarray(self.values[level, lat, lon], dtype=np.float64)

    def column_pressure(self, columns):
        """Pressure (hPa) of the block's levels in each column: (len, levels)."""
        columns = np.asarray(columns)
        lat, lon = self._local(columns)
        return self.vertical.column_pressure(self, lat, lon)

    def covers(self, time_index, level_range, lat_range, lon_range, with_values,
               with_vertical=True):
        if (self.time_index != time_index or (with_values and self.values is None)
                or (with_vertical and not self.has_vertical)
                or level_range[0] < self.k0 or level_range[1] > self.k1
                or lat_range[0] < self.j0 or lat_range[1] > self.j1):
            return False
        if self.count >= self.n_lon and self.periodic:
            return True
        offset = (lon_range[0] - self.i0) % self.n_lon if self.periodic \
            else lon_range[0] - self.i0
        return offset >= 0 and offset + lon_range[1] <= self.count


class BlockCache:
    """The most recent blocks, at most ``limit`` bytes in all."""

    def __init__(self):
        self.limit = 0
        self._items = OrderedDict()
        self._counter = 0

    @property
    def nbytes(self):
        return int(sum(b.nbytes for b in self._items.values()))

    def set_limit(self, nbytes):
        self.limit = int(nbytes)
        self._evict(0)

    def find(self, time_index, level_range, lat_range, lon_range, with_values,
             with_vertical=True):
        for key in reversed(self._items):
            block = self._items[key]
            if block.covers(time_index, level_range, lat_range, lon_range,
                            with_values, with_vertical):
                self._items.move_to_end(key)
                return block
        return None

    def add(self, block):
        if block.nbytes > self.limit:
            return
        self._evict(block.nbytes)
        self._counter += 1
        self._items[self._counter] = block

    def clear(self):
        self._items.clear()

    def _evict(self, incoming):
        while self._items and self.nbytes + incoming > self.limit:
            self._items.popitem(last=False)


def _pick(arr, relative, axis):
    """``arr`` along ``axis`` at the indices ``relative`` (stored index minus
    the first one read); a view if they are a run up or down."""
    n = relative.size
    if np.array_equal(relative, np.arange(n)):
        return arr
    if np.array_equal(relative, np.arange(n)[::-1]):
        return np.flip(arr, axis=axis)
    return np.take(arr, relative, axis=axis)
