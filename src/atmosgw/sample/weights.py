"""
The weight table: the factored weights of a plan on a grid, stored and reused.

Inputs and outputs
------------------
``build_weights(plan, field, *, fine_grid=None, extent_sigma=None,
time="nearest", fixed_mask=None, memory_budget=DEFAULT_MEMORY_BUDGET,
batch_points=None, fine_grid_tolerance=(0.01, 0.1))`` -> ``WeightTable``
(``fine_grid``, ``extent_sigma``, ``fine_grid_tolerance``: as ``engine``; the counts
used are in ``settings["nodes"]`` and, if chosen automatically,
``settings["fine_grid_choice"]``). ``field``: a ``GriddedField``. With given
``fine_grid`` only its grid, times and vertical coordinate are read (the model
values are not read to build a table); with automatic counts (``fine_grid=None``)
the check samples the field's values on a small subsample, seen through the
``fixed_mask`` if one is given. ``fixed_mask``: None, or a
bool array (level, column) of the cells known to hold valid values at build
time, levels ascending in pressure and columns the flattened (latitude
ascending, longitude) grid (the layout of ``GriddedField.values``);
``mask_from_field(field, time_index)`` makes one from a field's NaNs (it reads
a whole time step). ``time="linear"``: the table holds two sets of rows, one
for each bracketing step (``table.after`` is the second).

``apply_weights(table, field, *, plan=None, memory_budget=DEFAULT_MEMORY_BUDGET,
batch_points=None)`` -> the dict of (profile, level) arrays of
``sample_direct``. ``field`` must be a ``GriddedField`` on the same grid (axes,
vertical coefficients and time steps, checked by SHA-256: ValueError otherwise;
TypeError for anything else, since the layout of a bare array cannot be
checked). Rows that depend on the surface pressure (see Science) are applied
only if the field's surface pressure or pressure, at the columns they use, is
identical to the one the table was built with (ValueError otherwise). The plan
stored in the table (a deep copy made at build) is checked against its
recorded hash, and ``plan``, if given, must be the plan the table was built for
(ValueError otherwise). The model is read in blocks within ``memory_budget``
(``budget``); the table, the plan and the results are not counted.

A ``WeightTable`` holds, for every measurement (profile-major flat position),
a row kind in ``kind``: 0 not sampled, 1 separable, 2 exception, 3
unsupported (no support, or centre without vertical support: NaN,
``valid_weight_fraction`` 0). Separable rows: ``H`` (CSR, rows x columns) and
``V`` (CSR, rows x levels), each row summing to 1, for the measurements
``separable_index``; exception rows: ``W`` (CSR, rows x (levels * columns), row
summing to 1) for ``exception_index``. ``dependent`` (bool, per measurement):
the row depends on the surface pressure; ``simple_w`` (CSR, measurements x
(levels * columns)) the weights of the centre value, ``simple_on`` where it
exists and ``simple_dependent``; ``dependence``: for each time step with
dependent rows, the columns they use and the SHA-256 of the field's vertical
description at them. Also ``on_grid_fraction`` and ``valid_weight_fraction``
implied by the fixed mask and the vertical support, ``step`` (model time
index), ``model_time``, ``model_time_offset_seconds`` (NaT and NaN for linear
time, where ``time_before``, ``time_after`` and ``time_fraction`` hold the
steps), ``settings``, ``grid_hash`` and ``plan_hash`` (SHA-256) and the
``plan`` itself. Properties: ``counts`` (rows of each kind), ``nnz``,
``nbytes``.

Science
-------
Fixed mask. A node is dropped if any neighbour carrying non-zero weight is
invalid (the node-level missing-data rule, relation S-R6). Per measurement:

- all nodes valid (or only on-grid ones dropped): a separable row;
- the validity matrix [horizontal node, vertical node] is an exact outer
  product of a horizontal and a vertical vector: still separable, using only
  those nodes, renormalised;
- otherwise an exception row: the correctly renormalised node-level weights
  collapsed onto grid cells. (Two columns, two levels, equal weights and only
  the diagonal valid gives weights diag(1/2, 1/2), which no outer product
  H V^T can represent.)
- no valid node: unsupported.

Column-dependent levels (hybrid, stored pressure; S-R7-R9). The operator
interpolates vertically within each column, so the weight of a level differs
from column to column and a row is in general one sparse vector over (level,
column) with coefficient H[c] V[c, k], not the product of one horizontal and
one vertical vector. A row is stored separably only if every level it uses,
including the interpolation brackets, has b == 0 (the levels are then the same
in every column) and the node outcomes do not depend on the surface pressure;
any other supported row is an exception row, flagged ``dependent``. Rows with
no support are flagged too if their outcome depends on the surface pressure.
Dependent rows are valid only for the pressure field they were built with.

Field-dependent missing values at apply time: every measurement whose stored
weights touch a NaN value is recomputed with the direct method (so the result
equals the direct method's); the others use the stored weights. The fixed mask
is stored in the table and wins over the field: a cell the mask marks invalid is
treated as missing everywhere (stored rows, the direct-method fallback and
``temperature_simple``) even where the field holds a finite value there, so a
measurement gives the same answer whether or not another NaN sent it to the
fallback.

Linear time: two tables, one per bracketing step, each built with its own
vertical geometry; applying them gives the two sampled values, blended as in
``engine`` (the smaller of the two fractions of weight).

Origin
------
New code.

Validation
----------
``tests/sample/test_methods.py``, ``tests/sample/test_weights.py``,
``tests/sample/test_hybrid.py``,
``tests/sample/test_time_linear.py``, ``tests/sample/test_lazy.py``.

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
2026/12/02 [Claude] memory budget; column-dependent levels; linear time
2026/12/02 [Claude] fixed-mask build within the budget; weights tested with != 0
2026/12/03 [Claude] automatic node counts; settings["fine_grid_choice"]
2026/12/03 [Claude] WeightTable.save (files.save_weights)
2026/12/03 [Claude] renamed after Wright and Hindley (2018) (fine_grid, x/y/z, ...)
2026/12/04 [Claude] nadir plans refused (AIRS stage 2)
"""

import hashlib
from dataclasses import dataclass
from dataclasses import field as dataclass_field

import numpy as np
import scipy.sparse as sp

from atmosgw.sample.auto_fine_grid import DEFAULT_TOLERANCE, resolve_fine_grid, summary
from atmosgw.sample.blob import group_by_template, make_template
from atmosgw.sample.budget import (
    C_BYTES,
    DEFAULT_MEMORY_BUDGET,
    NODE_LEVEL_BYTES,
    P_BYTES,
    Shares,
    direct_bytes,
    factored_bytes,
    too_big,
)
from atmosgw.sample.engine import (
    _check_work,
    _nodes,
    _read,
    _run_chunks,
    _TooBigError,
    blend_linear,
    check_time,
    node_stencils,
    pair_limit,
    pair_sum,
    prepare_plan,
    require_gridded,
    require_method,
    require_vertical_view,
    sample_steps,
    separable_weights,
    time_steps,
)
from atmosgw.sample.fields.blocks import BlockCache
from atmosgw.sample.fields.gridded import GriddedField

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
    dependent: np.ndarray
    simple_w: sp.csr_matrix
    simple_on: np.ndarray
    simple_dependent: np.ndarray
    on_grid_fraction: np.ndarray
    valid_weight_fraction: np.ndarray
    step: np.ndarray
    model_time: np.ndarray
    model_time_offset_seconds: np.ndarray
    dependence: dict
    settings: dict
    grid_hash: str
    plan_hash: str
    plan: object
    grid: dict = dataclass_field(repr=False)
    fixed_mask: object = dataclass_field(default=None, repr=False)
    after: object = dataclass_field(default=None, repr=False)
    time_before: object = dataclass_field(default=None, repr=False)
    time_after: object = dataclass_field(default=None, repr=False)
    time_fraction: object = dataclass_field(default=None, repr=False)

    def save(self, path):
        """Write the table to a netCDF4 file (``files.save_weights``; read it
        back with ``load_weights``)."""
        from atmosgw.sample.files import save_weights
        save_weights(self, path)

    @property
    def counts(self):
        return {name: int(np.count_nonzero(self.kind == code))
                for code, name in KIND_NAMES.items()}

    @property
    def nnz(self):
        total = self.h.nnz + self.v.nnz + self.w.nnz + self.simple_w.nnz
        return int(total + (0 if self.after is None else self.after.nnz))

    @property
    def nbytes(self):
        total = 0
        for m in (self.h, self.v, self.w, self.simple_w):
            total += m.data.nbytes + m.indices.nbytes + m.indptr.nbytes
        for name in ("kind", "separable_index", "exception_index", "dependent",
                     "simple_on", "simple_dependent", "on_grid_fraction",
                     "valid_weight_fraction", "step", "model_time",
                     "model_time_offset_seconds"):
            total += getattr(self, name).nbytes
        return int(total + (0 if self.after is None else self.after.nbytes))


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
    """SHA-256 identity of a gridded field's axes, vertical coefficients and
    time steps."""
    h = hashlib.sha256()
    for a in (field.longitude, field.latitude):
        h.update(np.ascontiguousarray(a, dtype=np.float64).tobytes())
    h.update(field.vertical.identity_bytes())
    h.update(str(field.periodic).encode())
    if field.times is not None:
        h.update(np.ascontiguousarray(field.times.astype("datetime64[us]"))
                 .astype(np.int64).tobytes())
    return h.hexdigest()


def build_weights(plan, field, *, fine_grid=None, extent_sigma=None,
                  time="nearest", fixed_mask=None,
                  memory_budget=DEFAULT_MEMORY_BUDGET, batch_points=None,
                  fine_grid_tolerance=DEFAULT_TOLERANCE):
    """Build the weight table of a plan on a grid (see the module docstring)."""
    check_time(time)
    require_method(plan, "table")
    require_gridded(field, "the weight table")
    n_cols = field.longitude.size * field.latitude.size
    n_levs = field.vertical.n_levels
    if fixed_mask is not None:
        fixed_mask = np.asarray(fixed_mask, dtype=bool)
        if fixed_mask.shape != (n_levs, n_cols):
            raise ValueError(f"fixed_mask has shape {fixed_mask.shape}; expected "
                             f"{(n_levs, n_cols)} (level, column).")
    # the counts are checked on the field as the table will see it (masked)
    seen = field if fixed_mask is None else _MaskedField(field, fixed_mask)
    fine_grid, extent_sigma, fine_grid_choice = resolve_fine_grid(
        plan, seen, fine_grid, extent_sigma, time, fine_grid_tolerance, memory_budget,
        batch_points)
    flat, shape = prepare_plan(plan)
    index = np.flatnonzero(flat["valid"])
    require_vertical_view(flat, index)
    obs_time = flat["time"][index]
    before, after, fraction = time_steps(field, obs_time, time)
    shares = Shares(memory_budget)
    args = (flat, index, field, fine_grid, extent_sigma, fixed_mask, shares,
            batch_points)
    table = _build_part(*args, before, shape, plan, time, n_cols, n_levs)
    n = flat["valid"].size
    if after is None:
        if field.times is not None:
            used = before >= 0
            table.model_time[index[used]] = field.times[before[used]]
            table.model_time_offset_seconds[index[used]] = (
                (field.times[before[used]] - obs_time[used])
                / np.timedelta64(1, "us") / 1e6)
    else:
        table.after = _build_part(*args, after, shape, plan, time, n_cols, n_levs)
        table.time_before = np.full(n, np.datetime64("NaT", "us"),
                                    dtype="datetime64[us]")
        table.time_after = table.time_before.copy()
        table.time_fraction = np.full(n, np.nan)
        used = before >= 0
        table.time_before[index[used]] = field.times[before[used]]
        table.time_after[index[used]] = field.times[after[used]]
        table.time_fraction[index] = fraction
    if fine_grid_choice is not None:
        for part in (table, getattr(table, "after", None)):
            if part is not None:
                part.settings["fine_grid_choice"] = summary(fine_grid_choice)
    return table


def apply_weights(table, field, *, plan=None, memory_budget=DEFAULT_MEMORY_BUDGET,
                  batch_points=None):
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
    shares = Shares(memory_budget)
    first = _apply_part(table, field, flat, shares, batch_points)
    if table.after is None:
        out = first
        out["model_time"] = table.model_time
        out["model_time_offset_seconds"] = table.model_time_offset_seconds.copy()
    else:
        second = _apply_part(table.after, field, flat, shares, batch_points)
        out = blend_linear(first, second, table.time_fraction)
        out["model_time"] = table.model_time
        out["model_time_offset_seconds"] = table.model_time_offset_seconds.copy()
        out["model_time_before"] = table.time_before
        out["model_time_after"] = table.time_after
        out["model_time_fraction"] = table.time_fraction.copy()
    return {name: values.reshape(table.shape) for name, values in out.items()}


# supporting functions


def _as_field(table, x):
    """The field, if it is a GriddedField on the table's grid. (A bare array is
    refused: its layout cannot be checked against the table.)"""
    if not isinstance(x, GriddedField):
        raise TypeError("apply_weights needs a GriddedField (its grid is checked "
                        f"against the table's), not {type(x).__name__}.")
    if grid_hash(x) != table.grid_hash:
        raise ValueError("the field's grid (axes, vertical coefficients or time "
                         "steps) differs from the grid the weight table was "
                         "built for.")
    return x


class _MaskedField(GriddedField):
    """A GriddedField whose values are NaN where a fixed mask is False: the
    view of a field the table's rows (and its direct-method fallback) see."""

    def __init__(self, base, mask):
        self.__dict__.update(base.__dict__)
        self._cache = BlockCache()
        self._cache.set_limit(base._cache.limit)
        self._memo = {}
        self._mask3 = mask.reshape(base.vertical.n_levels, base.latitude.size,
                                   base.longitude.size)

    def _load_block(self, t, level_range, lat_range, lon_range, with_values,
                    with_vertical):
        block = super()._load_block(t, level_range, lat_range, lon_range,
                                    with_values, with_vertical)
        if block.values is not None:
            lon = (lon_range[0] + np.arange(lon_range[1])) % self.longitude.size
            mask = self._mask3[level_range[0]:level_range[1],
                               lat_range[0]:lat_range[1]][:, :, lon]
            block.values = np.where(mask, block.values, np.nan)
        return block


def _plan_hash(flat):
    h = hashlib.sha256()
    for name in sorted(flat):
        a = np.ascontiguousarray(flat[name])
        if a.dtype.kind == "M":
            a = a.astype("datetime64[us]").astype(np.int64)
        h.update(name.encode())
        h.update(a.tobytes())
    return h.hexdigest()


# supporting functions: build


def _build_part(flat, index, field, fine_grid, extent_sigma, fixed_mask, shares,
                batch_points, step, shape, plan, time, n_cols, n_levs):
    """The rows of the measurements ``index`` whose model step is ``step``
    (aligned with ``index``; -1 skips)."""
    n = flat["valid"].size
    acc = {"kind": np.zeros(n, dtype=np.int8), "on_frac": np.full(n, np.nan),
           "val_frac": np.full(n, np.nan), "dependent": np.zeros(n, dtype=bool),
           "simple_on": np.zeros(n, dtype=bool),
           "simple_dependent": np.zeros(n, dtype=bool),
           "h": [], "v": [], "w": [], "sep": [], "exc": [], "pt": [],
           "dep_cols": {}, "n_cols": n_cols, "n_levs": n_levs}
    lat0, lon0, p0, az = (flat[k][index] for k in
                          ("latitude", "longitude", "pressure",
                           "horizontal_viewing_angle"))
    sigmas = np.stack([flat[k][index] for k in
                       ("sigma_x", "sigma_y", "sigma_z")], axis=1)
    unique_sigmas, group = group_by_template(sigmas)
    nx, ny, nz = fine_grid
    nh = nx * ny
    column = bool(field.column_dependent)
    if column:
        start = direct_bytes(1, nh, nz, pairs=nh)
        points_per = nx * ny * nz
    else:
        start = factored_bytes(1, nh, nz)
        points_per = nx * ny * 4 + 512
    chunk = max(1, shares.work // start if batch_points is None
                else int(batch_points) // points_per)
    builder = _build_chunk_columns if column else _build_chunk
    with field.limit_cache(shares.cache, shares.block):
        for t in np.unique(step[step >= 0]):
            time_index = None if field.times is None else int(t)
            in_step = step == t
            for g in np.unique(group[in_step]):
                members = np.flatnonzero(in_step & (group == g))
                template = make_template(*unique_sigmas[g], fine_grid=fine_grid,
                                         extent_sigma=extent_sigma)

                def process(sel, template=template, time_index=time_index):
                    builder(field, template, index[sel], lat0[sel], lon0[sel],
                            p0[sel], az[sel], time_index, shares, fixed_mask, acc)

                chunk = _run_chunks(members, chunk, process, shares)

    # identity of the vertical description under the dependent rows
    dependence = {}
    for t, parts in acc["dep_cols"].items():
        columns = np.unique(np.concatenate(parts))
        dependence[t] = (columns, field.vertical_identity(
            None if field.times is None else t, columns))

    def stack(name, width):
        parts = acc[name]
        return (sp.vstack(parts, format="csr") if parts
                else sp.csr_matrix((0, width)))

    full_step = np.full(n, -1, dtype=np.int64)
    full_step[index] = step
    point = _stack_points(acc, n, n_levs * n_cols)
    return WeightTable(
        shape=shape, kind=acc["kind"],
        separable_index=np.concatenate(acc["sep"]) if acc["sep"]
        else np.zeros(0, dtype=np.int64),
        h=stack("h", n_cols), v=stack("v", n_levs),
        exception_index=np.concatenate(acc["exc"]) if acc["exc"]
        else np.zeros(0, dtype=np.int64),
        w=stack("w", n_levs * n_cols), dependent=acc["dependent"],
        simple_w=point, simple_on=acc["simple_on"],
        simple_dependent=acc["simple_dependent"],
        on_grid_fraction=acc["on_frac"], valid_weight_fraction=acc["val_frac"],
        step=full_step,
        model_time=np.full(n, np.datetime64("NaT", "us"), dtype="datetime64[us]"),
        model_time_offset_seconds=np.full(n, np.nan), dependence=dependence,
        settings={"fine_grid": list(fine_grid), "extent_sigma": float(extent_sigma),
                  "time": time, "fixed_mask": fixed_mask is not None},
        grid_hash=grid_hash(field), plan_hash=_plan_hash(flat),
        plan=plan.copy(deep=True),
        grid={"longitude": field.longitude, "latitude": field.latitude,
              "vertical": field.vertical.identity_bytes(), "times": field.times},
        fixed_mask=None if fixed_mask is None else fixed_mask.copy())


def _stack_points(acc, n, width):
    if not acc["pt"]:
        return sp.csr_matrix((n, width))
    rows, cells, data = (np.concatenate([p[i] for p in acc["pt"]]) for i in range(3))
    matrix = sp.csr_matrix((data, (rows, cells)), shape=(n, width))
    matrix.eliminate_zeros()
    return matrix


def _point_rows(field, where, lon0, lat0, p0, block, time_index, acc):
    """The centre-point rows (and their dependence) of measurements ``where``."""
    cols, wb, levs, wl, on, supported = field.point_stencil(lon0, lat0, p0, block,
                                                             time_index)
    ok = on & supported
    acc["simple_on"][where] = ok
    rows = np.flatnonzero(ok)
    if rows.size:
        cells = levs[rows] * acc["n_cols"] + cols[rows][:, :, None]
        data = wb[rows][:, :, None] * wl[rows]
        keep = data != 0
        ids = np.broadcast_to(where[rows][:, None, None], data.shape)
        acc["pt"].append((ids[keep], cells[keep], data[keep]))
    dependent = ~field.vertical.independent(p0) & (wb != 0).any(axis=1)
    acc["simple_dependent"][where] = dependent
    if dependent.any():
        _record_columns(acc, time_index, cols[dependent].reshape(-1))


def _record_columns(acc, time_index, columns):
    acc["dep_cols"].setdefault(0 if time_index is None else time_index,
                               []).append(np.unique(columns))


def _build_chunk(field, template, where, lat0, lon0, p0, az, time_index, shares,
                 fixed_mask, acc):
    """Classify and store the rows of one chunk of measurements (fixed levels)."""
    kind, on_frac, val_frac = (acc[k] for k in ("kind", "on_frac", "val_frac"))
    nx, ny, nz = template.fine_grid
    used = factored_bytes(where.size, nx * ny, nz)
    _check_work(used, shares)
    centre = np.asarray(field.pressure_in_range(p0))
    stencils = node_stencils(field, template, lat0, lon0, p0, az)
    h, v, sum_h, sum_v = separable_weights(field, template, stencils)
    on_frac[where] = sum_h * sum_v
    support = (sum_h * sum_v) > 0

    bad = np.zeros(where.size, dtype=bool)
    if fixed_mask is not None:
        invalid = pair_sum(h, v, lambda wh, wv, k, c: (~fixed_mask[k, c]).astype(float),
                           pair_limit(h, v, used, shares))
        bad = invalid > 0
    clean = ~bad
    usable = clean & support & centre

    # separable rows straight from the stencils
    rows = np.flatnonzero(usable)
    if rows.size:
        _store_separable(acc, where[rows], h[rows], v[rows], sum_h[rows],
                         sum_v[rows])
        kind[where[rows]] = SEPARABLE
        val_frac[where[rows]] = sum_h[rows] * sum_v[rows]
    dead = clean & ~usable
    kind[where[dead]] = UNSUPPORTED
    val_frac[where[dead]] = 0.0

    # rows touching an invalid cell: decide node by node
    rows = np.flatnonzero(bad)
    # the arrays of one row are about NODE_LEVEL_BYTES per node (nh nz); the
    # batch's own stencils are still held, so a row that does not fit raises
    # for the caller to halve the batch or name the budget
    per_row = NODE_LEVEL_BYTES * nx * ny * nz
    if rows.size:
        _check_work(used + per_row, shares)
    sub = max(1, int((shares.work - used) // per_row))
    for start in range(0, rows.size, sub):
        part = rows[start:start + sub]
        _node_level(field, template, stencils, part, where, centre, fixed_mask,
                    acc)
    _point_rows(field, where, lon0, lat0, p0, None, time_index, acc)


def _store_separable(acc, where, h, v, sum_h, sum_v):
    acc["h"].append(sp.diags(1.0 / sum_h) @ h)
    acc["v"].append(sp.diags(1.0 / sum_v) @ v)
    acc["sep"].append(where)


def _node_level(field, template, st, part, where, centre, fixed_mask, acc):
    kind, val_frac = acc["kind"], acc["val_frac"]
    n_cols, n_levs = acc["n_cols"], acc["n_levs"]
    cols, wb, on_h, levs, wl, on_v = (st[k][part] for k in
                                      ("cols", "wb", "on_h", "levs", "wl", "on_v"))
    m, nh = cols.shape[:2]
    nz = levs.shape[1]
    bad = np.zeros((m, nh, nz), dtype=bool)
    for a in range(4):
        for b in range(2):
            w = wb[:, :, a][:, :, None] * wl[:, :, b][:, None, :]
            bad |= (w != 0) & ~fixed_mask[levs[:, :, b][:, None, :],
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
        _store_separable(acc, ids[rows], h, v, sum_h, sum_v)
        kind[ids[rows]] = SEPARABLE
        val_frac[ids[rows]] = sum_h * sum_v

    rows = np.flatnonzero(ok & ~separable)
    if rows.size:
        coef = node_w[rows] / total[rows][:, None, None]
        del node_w, bad, keep
        matrix = None
        wb_r, wl_r = wb[rows], wl[rows]
        cols_r, levs_r = cols[rows], levs[rows]
        for a in range(4):
            for b in range(2):
                # one of the eight (column, level) corners at a time, summed into
                # the sparse matrix at once: no list of entries is kept
                w = (coef * wb_r[:, :, a][:, :, None] * wl_r[:, :, b][:, None, :])
                r_idx, n_idx, j_idx = np.nonzero(w != 0)
                cell = levs_r[r_idx, j_idx, b] * n_cols + cols_r[r_idx, n_idx, a]
                part_matrix = sp.csr_matrix(
                    (w[r_idx, n_idx, j_idx], (r_idx, cell)),
                    shape=(rows.size, n_levs * n_cols))
                del w, r_idx, n_idx, j_idx, cell
                matrix = part_matrix if matrix is None else matrix + part_matrix
        matrix.sum_duplicates()
        acc["w"].append(matrix)
        acc["exc"].append(ids[rows])
        kind[ids[rows]] = EXCEPTION
        val_frac[ids[rows]] = total[rows]


def _build_chunk_columns(field, template, where, lat0, lon0, p0, az, time_index,
                         shares, fixed_mask, acc):
    """Classify and store the rows of one chunk on column-dependent levels."""
    kind, on_frac, val_frac = acc["kind"], acc["on_frac"], acc["val_frac"]
    n_cols, n_levs = acc["n_cols"], acc["n_levs"]
    m = where.size
    nx, ny, nz = template.fine_grid
    nh = nx * ny
    _check_work(factored_bytes(m, nh, nz), shares)
    lat, lon, pressure = _nodes(template, lat0, lon0, p0, az)
    request = field.block_request([(lon[:, :, None], lat[:, :, None],
                                    pressure[:, None, :]), (lon0, lat0, p0)],
                                  time_index, with_values=False)
    block = _read(field, request, shares)
    cb = field.column_blobs(lon, lat, pressure, block)
    n_pairs = cb.u_col.size
    _check_work(direct_bytes(m, nh, nz, n_pairs), shares)
    node_h = template.horizontal_weights()[None, :] * cb.on_h
    node_v = template.wz[None, :] * cb.on_v
    sum_h, sum_v = node_h.sum(axis=1), node_v.sum(axis=1)
    on_frac[where] = sum_h * sum_v

    # nodes that have a value: every weighted column supports the pressure and
    # no invalid cell is under a weight
    pair_ok = cb.sup.copy()
    if fixed_mask is not None:
        pair_ok &= (fixed_mask[cb.levs[..., 0], cb.u_col[:, None]]
                    | (cb.wl[..., 0] == 0))
        pair_ok &= (fixed_mask[cb.levs[..., 1], cb.u_col[:, None]]
                    | (cb.wl[..., 1] == 0))
    ok_ext = np.vstack([pair_ok, np.ones((1, nz), dtype=bool)])
    keep = cb.on_h[:, :, None] & cb.on_v[:, None, :]
    for a in range(4):
        keep &= ok_ext[cb.uidx[:, :, a]]
    total = keep.reshape(m, -1) @ template.weights_2d().reshape(-1)

    cols_c, wb_c, levs_c, wl_c, on_c, supported = field.point_stencil(
        lon0, lat0, p0, block, time_index)
    usable = (total > 0) & supported

    # dependence on the surface pressure
    nfix = getattr(field.vertical, "n_fixed", 0)
    dep = (~field.vertical.independent(pressure) & (node_v != 0)).any(axis=1)
    dep |= ~field.vertical.independent(p0)
    first = np.searchsorted(cb.u_meas, np.arange(m))
    first = np.minimum(first, max(n_pairs - 1, 0))
    use_v = keep.any(axis=1)
    if n_pairs:
        touch = ((cb.levs[first] >= nfix) & (cb.wl[first] != 0)
                 & use_v[:, :, None]).any(axis=(1, 2))
        dep |= touch & usable
    acc["dependent"][where] = dep
    if dep.any():
        _record_columns(acc, time_index,
                        cb.u_col[dep[cb.u_meas]] if n_pairs else cols_c[:0, 0])

    kind[where[~usable]] = UNSUPPORTED
    val_frac[where[~usable]] = 0.0
    separable = usable & ~dep & outer_product_validity(keep)
    rows = np.flatnonzero(separable)
    if rows.size:
        sub = {"cols": cb.cols[rows], "wb": cb.wb[rows], "on_h": cb.on_h[rows],
               "on_v": cb.on_v[rows], "levs": cb.levs[first][rows],
               "wl": cb.wl[first][rows]}
        h, v, s_h, s_v = separable_weights(field, template, sub,
                                           keep.any(axis=2)[rows], use_v[rows])
        _store_separable(acc, where[rows], h, v, s_h, s_v)
        kind[where[rows]] = SEPARABLE
        val_frac[where[rows]] = s_h * s_v
    rows = np.flatnonzero(usable & ~separable)
    if rows.size:
        matrix = _sparse_rows(field, template, cb, keep, node_h, node_v, total, rows,
                              n_cols, n_levs)
        acc["w"].append(matrix)
        acc["exc"].append(where[rows])
        kind[where[rows]] = EXCEPTION
        val_frac[where[rows]] = total[rows]
    _point_rows(field, where, lon0, lat0, p0, block, time_index, acc)


def _sparse_rows(field, template, cb, keep, node_h, node_v, total, rows, n_cols,
                 n_levs):
    """Rows of the weight matrix over (level, column) for the measurements
    ``rows``: coefficient of pair u (a column of measurement i) and vertical node
    j at its two bracketing levels is
    sum over horizontal nodes n and stencil entries a with column u of
    w_n b_na keep[n, j], times the vertical node weight and the level weight,
    over the total weight."""
    m, nh = cb.on_h.shape
    nz = node_v.shape[1]
    n_pairs = cb.u_col.size
    local = np.full(m + 1, -1, dtype=np.int64)
    local[rows] = np.arange(rows.size)
    pair_local = local[cb.u_meas]
    chosen = np.flatnonzero(pair_local >= 0)
    new_id = np.full(n_pairs + 1, -1, dtype=np.int64)
    new_id[chosen] = np.arange(chosen.size)
    entry = new_id[cb.uidx]  # (m, nh, 4): -1 where not selected
    use = entry >= 0
    i_idx, n_idx, _ = np.nonzero(use)
    values = (node_h[:, :, None] * cb.wb)[use]
    a_mat = sp.csr_matrix((values, (entry[use], local[i_idx] * nh + n_idx)),
                          shape=(chosen.size, rows.size * nh))
    q = a_mat @ keep[rows].reshape(rows.size * nh, nz).astype(np.float64)
    u_meas = cb.u_meas[chosen]
    coef = q * node_v[u_meas] / total[u_meas][:, None]  # (pairs, nz)
    r_all, c_all, d_all = [], [], []
    for b in range(2):
        data = coef * cb.wl[chosen][..., b]
        cells = cb.levs[chosen][..., b] * n_cols + cb.u_col[chosen][:, None]
        nonzero = data != 0
        r_all.append(np.broadcast_to(pair_local[chosen][:, None], data.shape)[nonzero])
        c_all.append(cells[nonzero])
        d_all.append(data[nonzero])
    matrix = sp.csr_matrix((np.concatenate(d_all),
                            (np.concatenate(r_all), np.concatenate(c_all))),
                           shape=(rows.size, n_levs * n_cols))
    matrix.sum_duplicates()
    return matrix


# supporting functions: apply


def _apply_part(table, field, flat, shares, batch_points):
    """One part's sampled values (the four of the engine) at its steps."""
    n = table.kind.size
    out = {"temperature": np.full(n, np.nan),
           "temperature_simple": np.full(n, np.nan),
           "on_grid_fraction": table.on_grid_fraction.copy(),
           "valid_weight_fraction": table.valid_weight_fraction.copy()}
    limit = max(1, shares.work // P_BYTES if batch_points is None
                else int(batch_points))
    cell_limit = max(1, shares.work // C_BYTES if batch_points is None
                     else int(batch_points))
    with field.limit_cache(shares.cache, shares.block):
        for t in np.unique(table.step[table.step >= 0]):
            time_index = None if field.times is None else int(t)
            _check_identity(table, field, int(t), time_index)
            rows = np.flatnonzero(table.step[table.separable_index] == t)
            # the rows of a batch are copied out of the table (never a whole
            # step's rows at once: the table is not part of the budget)
            if rows.size:
                counts = (np.diff(table.h.indptr)[rows]
                          * np.diff(table.v.indptr)[rows])
                out["temperature"][table.separable_index[rows]] = _by_rows(
                    rows.size, counts, limit, shares,
                    lambda a, b: _separable_rows(
                        table.h[rows[a:b]], table.v[rows[a:b]], field, time_index,
                        shares, limit))
            rows = np.flatnonzero(table.step[table.exception_index] == t)
            if rows.size:
                out["temperature"][table.exception_index[rows]] = _by_rows(
                    rows.size, np.diff(table.w.indptr)[rows], cell_limit, shares,
                    lambda a, b: _cell_rows(table.w[rows[a:b]], field, time_index,
                                            shares))
            ids = np.flatnonzero((table.step == t) & table.simple_on)
            if ids.size:
                out["temperature_simple"][ids] = _by_rows(
                    ids.size, np.diff(table.simple_w.indptr)[ids], cell_limit, shares,
                    lambda a, b: _cell_rows(table.simple_w[ids[a:b]], field,
                                            time_index, shares))
        # a NaN value under a stored weight: the direct method, for those rows
        sampled = np.concatenate([table.separable_index, table.exception_index])
        redo = sampled[np.isnan(out["temperature"][sampled])]
        if redo.size:
            result = sample_steps(flat, redo, table.step[redo], field, "direct",
                                  tuple(table.settings["fine_grid"]),
                                  table.settings["extent_sigma"], shares.budget,
                                  batch_points)
            for name in ("temperature", "valid_weight_fraction"):
                out[name][redo] = result[name][redo]
    return out


def _check_identity(table, field, t, time_index):
    """Refuse a field whose vertical description differs, at the columns the
    dependent rows of step ``t`` use, from the one the table was built with."""
    n_rows = int(np.count_nonzero(table.dependent & (table.step == t))
                 + np.count_nonzero(table.simple_dependent & (table.step == t)))
    if not n_rows or t not in table.dependence:
        return
    columns, stored = table.dependence[t]
    if field.vertical_identity(time_index, columns) != stored:
        raise ValueError(
            f"the vertical coordinate (surface pressure or pressure) of model "
            f"time step {t} differs from the one the weight table was built "
            f"with, and {n_rows} of the table's rows depend on it (their levels "
            "have b != 0, or which nodes have support changes with the surface "
            "pressure). Build a table for this field; rows that do not depend "
            "on it could be reused, but a table is applied whole.")


def _by_rows(n, counts, limit, shares, fn):
    """Results of ``fn(first, last)`` for runs of rows with at most ``limit``
    entries in all, halving a run on ``_TooBig``; the concatenated result."""
    out = np.empty(n)
    ends = np.cumsum(counts)
    todo = []
    start = 0
    while start < n:
        before = ends[start - 1] if start else 0
        stop = int(np.searchsorted(ends, before + limit, side="right"))
        todo.append((start, min(max(stop, start + 1), n)))
        start = todo[-1][1]
    while todo:
        a, b = todo.pop(0)
        try:
            out[a:b] = fn(a, b)
        except _TooBigError as error:
            if b - a == 1:
                raise too_big(error.what, error.size, error.share,
                              shares.budget) from None
            mid = (a + b) // 2
            todo[0:0] = [(a, mid), (mid, b)]
    return out


def _separable_rows(h, v, field, time_index, shares, limit):
    block = _cells_block(field, [h.indices], [v.indices], time_index, shares)
    return pair_sum(h, v, lambda wh, wv, k, c: wh * wv * block.gather(k, c), limit)


def _cell_rows(w, field, time_index, shares):
    n_cols = field.longitude.size * field.latitude.size
    level, col = np.divmod(w.indices, n_cols)
    block = _cells_block(field, [col], [level], time_index, shares)
    rows = np.repeat(np.arange(w.shape[0]), np.diff(w.indptr))
    return np.bincount(rows, weights=w.data * block.gather(level, col),
                       minlength=w.shape[0])


def _cells_block(field, columns, levels, time_index, shares):
    request = field.request_from_stencils(columns, levels, time_index)
    return _read(field, request, shares)
