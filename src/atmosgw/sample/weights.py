"""
The weight table: the factored weights of a plan on a grid, stored and reused.

Inputs and outputs
------------------
``build_weights(plan, field, *, nodes=DEFAULT_NODES, extent_sigma=4.0,
time="nearest", fixed_mask=None, batch_points=2_000_000)`` -> ``WeightTable``.
``field``: a ``GriddedField`` (only its grid, times and, for ``fixed_mask``,
its values are used). ``fixed_mask``: None, or a bool array (level, column) of
the cells known to hold valid values at build time, levels ascending in
pressure and columns the flattened (latitude ascending, longitude) grid (the
layout of ``GriddedField.values``); ``mask_from_field(field, time_index)``
makes one from a field's NaNs.

``apply_weights(table, field, *, plan=None, batch_points=2_000_000)`` -> the
dict of (profile, level) arrays of ``sample_direct``. ``field`` must be a
``GriddedField`` on the same grid (axes and time steps, checked by SHA-256:
ValueError otherwise; TypeError for anything else, since the layout of a bare
array cannot be checked). The plan stored in the table (a deep copy made at
build) is checked against its recorded hash, and ``plan``, if given, must be
the plan the table was built for (ValueError otherwise).

A ``WeightTable`` holds, for every measurement (profile-major flat position),
a row kind in ``kind``: 0 not sampled, 1 separable, 2 exception, 3
unsupported (no support, or centre pressure outside the vertical range:
NaN, ``valid_weight_fraction`` 0). Separable rows: ``H`` (CSR, rows x
columns) and ``V`` (CSR, rows x levels), each row summing to 1, for the
measurements ``separable_index``; exception rows: ``W`` (CSR, rows x
(levels * columns), row summing to 1) for ``exception_index``. Also the
centre-point stencils (``point_*``), ``on_grid_fraction`` and
``valid_weight_fraction`` implied by the fixed mask, ``step`` (model time
index), ``model_time``, ``model_time_offset_seconds``, ``settings``,
``grid_hash`` and ``plan_hash`` (SHA-256) and the ``plan`` itself.
Properties: ``counts`` (rows of each kind), ``nnz``, ``nbytes``.

Science
-------
Fixed mask. A node is dropped if any neighbour carrying non-zero weight is
invalid (the node-level missing-data rule, relation R6). Per measurement:

- all nodes valid (or only on-grid ones dropped): a separable row;
- the validity matrix [horizontal node, vertical node] is an exact outer
  product of a horizontal and a vertical vector: still separable, using only
  those nodes, renormalised;
- otherwise an exception row: the correctly renormalised node-level weights
  collapsed onto grid cells. (Two columns, two levels, equal weights and only
  the diagonal valid gives weights diag(1/2, 1/2), which no outer product
  H V^T can represent.)
- no valid node: unsupported.

Field-dependent missing values at apply time: every measurement whose stored
weights touch a NaN value is recomputed with the direct route (so the result
equals the direct route's); the others use the stored weights. The fixed mask
is stored in the table and wins over the field: a cell the mask marks invalid is
treated as missing everywhere (stored rows, the direct-route fallback and
``temperature_point``) even where the field holds a finite value there, so a
measurement gives the same answer whether or not another NaN sent it to the
fallback.

Origin
------
New code.

Validation
----------
``tests/test_routes.py``, ``tests/test_weights.py``.

Status
------
New and preliminary. AI-written (Claude); not yet reviewed line by line.

Usage
-----
>>> from atmosgw.sample.weights import build_weights, apply_weights  # doctest: +SKIP
>>> table = build_weights(plan, field)  # doctest: +SKIP
>>> result = apply_weights(table, field)  # doctest: +SKIP

Change log
----------
2026/12/02 [Claude] first version
"""

import hashlib
from dataclasses import dataclass
from dataclasses import field as dataclass_field

import numpy as np
import scipy.sparse as sp

from atmosgw.sample.engine import (
    nearest_time_index,
    node_stencils,
    pair_sum,
    prepare_plan,
    require_gridded,
    require_vertical_view,
    run_flat,
    separable_weights,
)
from atmosgw.sample.fields.gridded import GriddedField
from atmosgw.sample.quadrature import DEFAULT_NODES
from atmosgw.sample.templates import group_by_template, make_template

NOT_SAMPLED, SEPARABLE, EXCEPTION, UNSUPPORTED = 0, 1, 2, 3
KIND_NAMES = {NOT_SAMPLED: "not sampled", SEPARABLE: "separable",
              EXCEPTION: "exception", UNSUPPORTED: "unsupported"}


@dataclass
class WeightTable:
    shape: tuple
    kind: np.ndarray
    separable_index: np.ndarray
    h: sp.csr_matrix
    v: sp.csr_matrix
    exception_index: np.ndarray
    w: sp.csr_matrix
    point_cols: np.ndarray
    point_wh: np.ndarray
    point_levs: np.ndarray
    point_wv: np.ndarray
    point_on: np.ndarray
    on_grid_fraction: np.ndarray
    valid_weight_fraction: np.ndarray
    step: np.ndarray
    model_time: np.ndarray
    model_time_offset_seconds: np.ndarray
    settings: dict
    grid_hash: str
    plan_hash: str
    plan: object
    grid: dict = dataclass_field(repr=False)
    fixed_mask: object = dataclass_field(default=None, repr=False)

    @property
    def counts(self):
        return {name: int(np.count_nonzero(self.kind == code))
                for code, name in KIND_NAMES.items()}

    @property
    def nnz(self):
        return int(self.h.nnz + self.v.nnz + self.w.nnz)

    @property
    def nbytes(self):
        total = 0
        for m in (self.h, self.v, self.w):
            total += m.data.nbytes + m.indices.nbytes + m.indptr.nbytes
        for name in ("kind", "separable_index", "exception_index", "point_cols",
                     "point_wh", "point_levs", "point_wv", "point_on",
                     "on_grid_fraction", "valid_weight_fraction", "step",
                     "model_time", "model_time_offset_seconds"):
            total += getattr(self, name).nbytes
        return int(total)


def mask_from_field(field, time_index=None):
    """Bool array (level, column): True where the field's step is not NaN."""
    return ~np.isnan(np.asarray(field.values(time_index), dtype=np.float64))


def outer_product_validity(valid):
    """True if a bool matrix (..., nh, nz) is an exact outer product of a row
    vector and a column vector (an all-False matrix counts: nothing is valid)."""
    valid = np.asarray(valid, dtype=bool)
    rows = valid.any(axis=-1)
    cols = valid.any(axis=-2)
    return np.all(valid == (rows[..., :, None] & cols[..., None, :]), axis=(-2, -1))


def grid_hash(field):
    """SHA-256 identity of a gridded field's axes (and time steps)."""
    h = hashlib.sha256()
    for a in (field.longitude, field.latitude, field.pressure):
        h.update(np.ascontiguousarray(a, dtype=np.float64).tobytes())
    h.update(str(field.periodic).encode())
    if field.times is not None:
        h.update(np.ascontiguousarray(field.times.astype("datetime64[us]"))
                 .astype(np.int64).tobytes())
    return h.hexdigest()


def build_weights(plan, field, *, nodes=DEFAULT_NODES, extent_sigma=4.0,
                  time="nearest", fixed_mask=None, batch_points=2_000_000):
    """Build the weight table of a plan on a grid (see the module docstring)."""
    if time != "nearest":
        raise ValueError(f"time is {time!r}; only 'nearest' is available.")
    require_gridded(field, "the weight table")
    nodes = tuple(int(n) for n in nodes)
    flat, shape = prepare_plan(plan)
    n = flat["valid"].size
    index = np.flatnonzero(flat["valid"])
    require_vertical_view(flat, index)
    n_cols = field.longitude.size * field.latitude.size
    n_levs = field.pressure.size
    if fixed_mask is not None:
        fixed_mask = np.asarray(fixed_mask, dtype=bool)
        if fixed_mask.shape != (n_levs, n_cols):
            raise ValueError(f"fixed_mask has shape {fixed_mask.shape}; expected "
                             f"{(n_levs, n_cols)} (level, column).")

    kind = np.zeros(n, dtype=np.int8)
    on_frac = np.full(n, np.nan)
    val_frac = np.full(n, np.nan)
    pieces = {"h": [], "v": [], "w": [], "sep": [], "exc": []}

    # centre-point stencils and time steps (no weights involved)
    lat0, lon0, p0, az = (flat[k][index] for k in
                          ("latitude", "longitude", "pressure",
                           "line_of_sight_azimuth"))
    p_cols, p_wh, p_on_h = field.horizontal_stencil(flat["longitude"],
                                                    flat["latitude"])
    p_levs, p_wv, p_on_v = field.vertical_stencil(flat["pressure"])
    p_on = p_on_h & p_on_v & field.pressure_in_range(flat["pressure"]) & flat["valid"]
    centre_ok = np.asarray(field.pressure_in_range(p0))

    sigmas = np.stack([flat[k][index] for k in
                       ("sigma_along", "sigma_across", "sigma_vertical")], axis=1)
    unique_sigmas, group = group_by_template(sigmas)
    nx, ny, nz = nodes
    chunk = max(1, int(batch_points) // (nx * ny * 4 + 512))
    for g in np.unique(group):
        members = np.flatnonzero(group == g)
        template = make_template(*unique_sigmas[g], nodes=nodes,
                                 extent_sigma=extent_sigma)
        for start in range(0, members.size, chunk):
            sel = members[start:start + chunk]
            _build_chunk(field, template, sel, index, lat0, lon0, p0, az, centre_ok,
                         fixed_mask, kind, on_frac, val_frac, pieces,
                         n_cols, n_levs, batch_points)

    # model time steps, as the direct route
    step = np.full(n, -1, dtype=np.int64)
    model_time = np.full(n, np.datetime64("NaT", "us"), dtype="datetime64[us]")
    offset = np.full(n, np.nan)
    if field.times is None:
        step[index] = 0
    else:
        s = nearest_time_index(field.times, flat["time"][index])
        step[index] = s
        model_time[index] = field.times[s]
        offset[index] = ((field.times[s] - flat["time"][index])
                         / np.timedelta64(1, "us") / 1e6)

    def stack(name, width):
        parts = pieces[name]
        return (sp.vstack(parts, format="csr") if parts
                else sp.csr_matrix((0, width)))

    return WeightTable(
        shape=shape, kind=kind,
        separable_index=np.concatenate(pieces["sep"]) if pieces["sep"]
        else np.zeros(0, dtype=np.int64),
        h=stack("h", n_cols), v=stack("v", n_levs),
        exception_index=np.concatenate(pieces["exc"]) if pieces["exc"]
        else np.zeros(0, dtype=np.int64),
        w=stack("w", n_levs * n_cols),
        point_cols=p_cols, point_wh=p_wh, point_levs=p_levs, point_wv=p_wv,
        point_on=p_on, on_grid_fraction=on_frac, valid_weight_fraction=val_frac,
        step=step, model_time=model_time, model_time_offset_seconds=offset,
        settings={"nodes": list(nodes), "extent_sigma": float(extent_sigma),
                  "time": time, "fixed_mask": fixed_mask is not None},
        grid_hash=grid_hash(field), plan_hash=_plan_hash(flat),
        plan=plan.copy(deep=True),
        grid={"longitude": field.longitude, "latitude": field.latitude,
              "pressure": field.pressure, "times": field.times},
        fixed_mask=None if fixed_mask is None else fixed_mask.copy())


def apply_weights(table, field, *, plan=None, batch_points=2_000_000):
    """Apply a weight table to a field (see the module docstring)."""
    field = _as_field(table, field)
    flat, _ = prepare_plan(table.plan)
    if _plan_hash(flat) != table.plan_hash:
        raise ValueError("the plan stored in the weight table has changed since "
                         "the table was built.")
    if plan is not None and _plan_hash(prepare_plan(plan)[0]) != table.plan_hash:
        raise ValueError("the plan differs from the one the weight table was "
                         "built for.")
    if table.fixed_mask is not None:
        field = _MaskedField(field, table.fixed_mask)
    n = table.kind.size
    out = {"temperature": np.full(n, np.nan), "temperature_point": np.full(n, np.nan),
           "on_grid_fraction": table.on_grid_fraction.copy(),
           "valid_weight_fraction": table.valid_weight_fraction.copy(),
           "model_time_offset_seconds": table.model_time_offset_seconds.copy()}
    for t in np.unique(table.step[table.step >= 0]):
        values = np.asarray(field.values(None if field.times is None else int(t)),
                            dtype=np.float64)
        # separable rows
        rows = np.flatnonzero(table.step[table.separable_index] == t)
        if rows.size:
            h, v = table.h[rows], table.v[rows]
            out["temperature"][table.separable_index[rows]] = pair_sum(
                h, v, lambda wh, wv, k, c: wh * wv * values[k, c], batch_points)
        # exception rows
        rows = np.flatnonzero(table.step[table.exception_index] == t)
        if rows.size:
            out["temperature"][table.exception_index[rows]] = (
                table.w[rows] @ values.reshape(-1))
        # centre points
        out["temperature_point"] = _points(table, values, t, out["temperature_point"])
    # a NaN value under a stored weight: the direct route, for those measurements
    sampled = np.concatenate([table.separable_index, table.exception_index])
    redo = sampled[np.isnan(out["temperature"][sampled])]
    if redo.size:
        nodes = tuple(table.settings["nodes"])
        result, _ = run_flat(flat, redo, field, "direct", nodes,
                             table.settings["extent_sigma"], batch_points)
        for name in ("temperature", "valid_weight_fraction"):
            out[name][redo] = result[name][redo]
    shape = table.shape
    result = {name: values.reshape(shape) for name, values in out.items()}
    result["model_time"] = table.model_time.reshape(shape)
    return result


# supporting functions


def _as_field(table, x):
    """The field, if it is a GriddedField on the table's grid. (A bare array is
    refused: its layout cannot be checked against the table.)"""
    if not isinstance(x, GriddedField):
        raise TypeError("apply_weights needs a GriddedField (its grid is checked "
                        f"against the table's), not {type(x).__name__}.")
    if grid_hash(x) != table.grid_hash:
        raise ValueError("the field's grid (axes or time steps) differs from the "
                         "grid the weight table was built for.")
    return x


class _MaskedField(GriddedField):
    """A GriddedField whose values are NaN where a fixed mask is False: the
    view of a field the table's rows (and its direct-route fallback) see."""

    def __init__(self, base, mask):
        self.__dict__.update(base.__dict__)
        self._mask = mask
        self._masked_cache = (None, None)

    def values(self, time_index=None):
        base = super().values(time_index)
        key = None if time_index is None else int(time_index)
        if self._masked_cache[1] is None or self._masked_cache[0] != key:
            self._masked_cache = (key, np.where(self._mask, base, np.nan))
        return self._masked_cache[1]


def _points(table, values, t, point):
    """Point values of the measurements of time step t, added to ``point``."""
    idx = np.flatnonzero((table.step == t) & table.point_on)
    if idx.size == 0:
        return point
    total = np.zeros(idx.size)
    bad = np.zeros(idx.size, dtype=bool)
    for a in range(4):
        for b in range(2):
            w = table.point_wh[idx, a] * table.point_wv[idx, b]
            val = values[table.point_levs[idx, b], table.point_cols[idx, a]]
            missing = np.isnan(val)
            bad |= missing & (w > 0)
            total += np.where(missing, 0.0, val) * w
    point[idx] = np.where(bad, np.nan, total)
    return point


def _plan_hash(flat):
    h = hashlib.sha256()
    for name in sorted(flat):
        a = np.ascontiguousarray(flat[name])
        if a.dtype.kind == "M":
            a = a.astype("datetime64[us]").astype(np.int64)
        h.update(name.encode())
        h.update(a.tobytes())
    return h.hexdigest()


def _build_chunk(field, template, sel, index, lat0, lon0, p0, az, centre_ok,
                 fixed_mask, kind, on_frac, val_frac, pieces, n_cols, n_levs,
                 budget):
    """Classify and store the rows of one chunk of measurements."""
    where = index[sel]
    centre = centre_ok[sel]
    stencils = node_stencils(field, template, lat0[sel], lon0[sel], p0[sel], az[sel])
    h, v, sum_h, sum_v = separable_weights(field, template, stencils)
    on_frac[where] = sum_h * sum_v
    support = (sum_h * sum_v) > 0

    bad = np.zeros(sel.size, dtype=bool)
    if fixed_mask is not None:
        invalid = pair_sum(h, v, lambda wh, wv, k, c: (~fixed_mask[k, c]).astype(float),
                           budget)
        bad = invalid > 0
    clean = ~bad
    usable = clean & support & centre

    # separable rows straight from the stencils
    rows = np.flatnonzero(usable)
    if rows.size:
        _store_separable(pieces, where[rows], h[rows], v[rows], sum_h[rows],
                         sum_v[rows])
        kind[where[rows]] = SEPARABLE
        val_frac[where[rows]] = sum_h[rows] * sum_v[rows]
    dead = clean & ~usable
    kind[where[dead]] = UNSUPPORTED
    val_frac[where[dead]] = 0.0

    # rows touching an invalid cell: decide node by node
    rows = np.flatnonzero(bad)
    nh = stencils["cols"].shape[1]
    nz = template.nodes[2]
    sub = max(1, int(budget) // (nh * nz * 8))
    for start in range(0, rows.size, sub):
        part = rows[start:start + sub]
        _node_level(field, template, stencils, part, where, centre, fixed_mask, kind,
                    val_frac, pieces, n_cols, n_levs)


def _store_separable(pieces, where, h, v, sum_h, sum_v):
    pieces["h"].append(sp.diags(1.0 / sum_h) @ h)
    pieces["v"].append(sp.diags(1.0 / sum_v) @ v)
    pieces["sep"].append(where)


def _node_level(field, template, st, part, where, centre, fixed_mask, kind,
                val_frac, pieces, n_cols, n_levs):
    cols, wb, on_h, levs, wl, on_v = (st[k][part] for k in
                                      ("cols", "wb", "on_h", "levs", "wl", "on_v"))
    m, nh = cols.shape[:2]
    nz = levs.shape[1]
    bad = np.zeros((m, nh, nz), dtype=bool)
    for a in range(4):
        for b in range(2):
            w = wb[:, :, a][:, :, None] * wl[:, :, b][:, None, :]
            bad |= (w > 0) & ~fixed_mask[levs[:, :, b][:, None, :],
                                          cols[:, :, a][:, :, None]]
    keep = on_h[:, :, None] & on_v[:, None, :] & ~bad
    weights = template.horizontal_weights()[None, :, None] * template.wz[None, None, :]
    node_w = weights * keep
    total = node_w.sum(axis=(1, 2))
    ids = where[part]
    ok = centre[part] & (total > 0)
    kind[ids[~ok]] = UNSUPPORTED
    val_frac[ids[~ok]] = 0.0

    separable = ok & outer_product_validity(keep)
    rows = np.flatnonzero(separable)
    if rows.size:
        use_h = keep.any(axis=2)[rows]
        use_v = keep.any(axis=1)[rows]
        sub = {k: st[k][part][rows] for k in st}
        h, v, sum_h, sum_v = separable_weights(field, template, sub, use_h, use_v)
        _store_separable(pieces, ids[rows], h, v, sum_h, sum_v)
        kind[ids[rows]] = SEPARABLE
        val_frac[ids[rows]] = sum_h * sum_v

    rows = np.flatnonzero(ok & ~separable)
    if rows.size:
        coef = node_w[rows] / total[rows][:, None, None]
        r_all, c_all, d_all = [], [], []
        shape = coef.shape
        row_id = np.broadcast_to(np.arange(rows.size)[:, None, None], shape)
        for a in range(4):
            for b in range(2):
                w = (coef * wb[rows][:, :, a][:, :, None]
                     * wl[rows][:, :, b][:, None, :])
                cell = (levs[rows][:, :, b][:, None, :] * n_cols
                        + cols[rows][:, :, a][:, :, None])
                nonzero = w > 0
                r_all.append(row_id[nonzero])
                c_all.append(np.broadcast_to(cell, shape)[nonzero])
                d_all.append(w[nonzero])
        matrix = sp.csr_matrix((np.concatenate(d_all),
                                (np.concatenate(r_all), np.concatenate(c_all))),
                               shape=(rows.size, n_levs * n_cols))
        pieces["w"].append(matrix)
        pieces["exc"].append(ids[rows])
        kind[ids[rows]] = EXCEPTION
        val_frac[ids[rows]] = total[rows]
