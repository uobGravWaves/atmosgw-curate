"""
The direct and factored routes: sum the model over the nodes of every blob.

Inputs and outputs
------------------
``sample_direct(plan, field, *, nodes=DEFAULT_NODES, extent_sigma=4.0,
time="nearest", batch_points=2_000_000)`` and ``sample_factored`` (same
arguments) return a dict of NumPy arrays on (profile, level):

=============================  ==============================================
``temperature``                float64; the weighted mean over the blob, NaN
                               where the measurement is not sampled, has no
                               node with a value, or its centre pressure is
                               outside the field's vertical range
``temperature_point``          float64; the field at the measurement centre,
                               NaN if unavailable
``on_grid_fraction``           float64; sum of weights of nodes geometrically
                               on the grid (NaN if not sampled)
``valid_weight_fraction``      float64; sum of weights of nodes that produced
                               a value (0 if there is none, and for a centre
                               outside the vertical range; NaN if not sampled)
``model_time``                 datetime64[us]; the time step used (NaT for a
                               field without times, or not sampled)
``model_time_offset_seconds``  float64; model minus observation time
=============================  ==============================================

``plan``: from ``make_plan`` (checked). ``field``: any ``fields.base.Field``
for the direct route; a ``GriddedField`` for the factored route (TypeError
otherwise). Every route needs ``view_zenith_angle`` == 0 at every sampled
measurement (limb geometry): oblique viewing is not implemented and raises
NotImplementedError rather than being ignored. ``nodes``: (along, across,
vertical) odd node counts (provisional default (33, 9, 13)). ``extent_sigma``:
the blob is cut at +/- this many sigma. ``time``: only "nearest".
``batch_points``: at most about this many nodes (direct) or stencil
entries (factored) are held at once; a single measurement is never split.

``nearest_time_index(model_times, times)`` -> int array, -1 where the time is
NaT; ties go to the earlier step.

Science
-------
Per measurement: the blob template (``templates``) of its three sigmas; its
nodes are placed by ``geometry.place_nodes`` from the line-of-sight azimuth;
the centre altitude is z_c = ``pressure_to_height`` of the measurement
pressure (US Standard Atmosphere, not the dataset's altitude), and a node at
vertical offset dz has pressure ``height_to_pressure(z_c + dz)``: the
Gaussian is in altitude. The field is evaluated at every node and

    temperature = sum(w T over nodes with a value) / sum(w over those nodes),

as MATLAB's ``IncludeNaNs`` option. Weights sum to 1 over the full Cartesian
product (nothing is pruned). No minimum on ``valid_weight_fraction`` is
imposed. The model time step is the nearest to the observation time (no
interpolation in time: a linear blend would smear phase fronts of fast
waves). Observation times outside the model's span use the first or last
step, and the offset says by how much. Measurements are sampled wherever
their geolocation is valid, whether or not the observed temperature was.

Centre rule: if the centre pressure is outside the field's vertical range the
measurement has no value, whatever part of the blob is inside (the node
counts are still computed: ``on_grid_fraction`` is reported, ``valid_weight
_fraction`` is 0). Nothing similar applies horizontally.

Factored route. On a grid with fixed pressure levels the horizontal nodes are
the same at every height and trilinear interpolation is a product of a
horizontal and a vertical stencil, so the sum over all nx ny nz nodes equals
sum over columns c and levels k of H[c] V[k] T[k, c], where H adds (horizontal
node weight x bilinear weight) over the nx ny horizontal nodes and V adds
(vertical node weight x level weight) over the nz vertical nodes (relation R5
in ``docs/theory/relations.md``). It is the same discrete sum as the direct
route, not an approximation. Whether a node is on the grid is separable (its
horizontal position is on the grid and its pressure is in range), so H and V
are summed over on-grid nodes and normalised by those sums: ``on_grid
_fraction`` is the product of the two sums, and with no missing values
``valid_weight_fraction`` equals it. A measurement for which any field value
with non-zero weight is NaN is recomputed with the direct route (the
node-level rule: nodes using a NaN value are dropped, the others kept).

Origin
------
Port of ``innercore`` (``sampling_core_v3.m``, Model-Sampling commit
9e2c32b) and ``gaussian_blob.m``, redesigned: vectorised over nodes and
measurements; nodes on a regular quadrature in (x, y, altitude) rather than
(x, y, log pressure); no pruning of small weights; the stencils are computed
once per horizontal position and once per vertical position. The factored
route is new.

Validation
----------
``tests/test_engine_analytic.py`` (exact plane-wave responses),
``tests/test_gridded.py``, ``tests/test_routes.py`` (factored against direct).

Status
------
New and preliminary. AI-written (Claude); not yet reviewed line by line.

Usage
-----
>>> from atmosgw.sample.engine import sample_direct  # doctest: +SKIP
>>> result = sample_direct(plan, field, nodes=(33, 9, 13))  # doctest: +SKIP

Change log
----------
2026/12/02 [Claude] first version
2026/12/02 [Claude] sample_factored; shared stencil and pair-sum helpers
"""

import numpy as np
import scipy.sparse as sp
from atmosgw.curate.atmosphere import height_to_pressure, pressure_to_height

from atmosgw.sample.geometry import place_nodes
from atmosgw.sample.plan import PLAN_DIMS, check_plan, plan_valid
from atmosgw.sample.quadrature import DEFAULT_NODES
from atmosgw.sample.templates import group_by_template, make_template

_FLAT_NAMES = ("latitude", "longitude", "pressure", "line_of_sight_azimuth",
               "view_zenith_angle", "sigma_along", "sigma_across", "sigma_vertical",
               "time")
_RESULT_NAMES = ("temperature", "temperature_point", "on_grid_fraction",
                 "valid_weight_fraction", "model_time_offset_seconds")


def sample_direct(plan, field, *, nodes=DEFAULT_NODES, extent_sigma=4.0,
                  time="nearest", batch_points=2_000_000):
    """Sample a field over the blobs of a plan (see the module docstring)."""
    return _run(plan, field, "direct", nodes, extent_sigma, time, batch_points)


def sample_factored(plan, field, *, nodes=DEFAULT_NODES, extent_sigma=4.0,
                    time="nearest", batch_points=2_000_000):
    """The factored route (see the module docstring)."""
    return _run(plan, field, "factored", nodes, extent_sigma, time, batch_points)


def nearest_time_index(model_times, times):
    """Index of the model time nearest each time; the earlier one on a tie;
    -1 where the time is NaT."""
    model_times = np.asarray(model_times).astype("datetime64[us]")
    times = np.asarray(times).astype("datetime64[us]")
    if np.any(np.diff(model_times.astype(np.int64)) <= 0):
        raise ValueError("the model times must be ascending.")
    n = model_times.size
    above = np.searchsorted(model_times, times)  # first model time >= time
    low = np.clip(above - 1, 0, n - 1)
    high = np.clip(above, 0, n - 1)
    d_low = np.abs((times - model_times[low]).astype(np.int64))
    d_high = np.abs((model_times[high] - times).astype(np.int64))
    choice = np.where(d_low <= d_high, low, high)
    return np.where(np.isnat(times), -1, choice)


def prepare_plan(plan):
    """Check a plan; return ``(flat, shape)``: 1-D arrays of every plan
    variable the routes use (all measurements, profile-major) with ``valid``."""
    check_plan(plan)
    shape = tuple(plan.sizes[d] for d in PLAN_DIMS)
    flat = {n: np.asarray(plan[n].transpose(*PLAN_DIMS).values).reshape(-1)
            for n in _FLAT_NAMES}
    flat["valid"] = plan_valid(plan).reshape(-1)
    return flat, shape


def require_vertical_view(flat, index):
    """Raise NotImplementedError if a sampled measurement has a non-zero view
    zenith angle: oblique viewing (nadir sounders) is not implemented in any
    route, and would otherwise be silently ignored."""
    if np.any(flat["view_zenith_angle"][index] != 0):
        raise NotImplementedError(
            "view_zenith_angle != 0 (oblique viewing, nadir sounders) is not "
            "implemented: every route supports limb geometry (angle 0) only.")


def require_gridded(field, what):
    if not (hasattr(field, "horizontal_stencil")
            and hasattr(field, "vertical_stencil")):
        raise TypeError(f"{what} needs a GriddedField (fixed pressure levels), "
                        f"not {type(field).__name__}; use the direct route.")


def run_flat(flat, index, field, route, nodes, extent_sigma, batch_points):
    """Sample the measurements ``index`` (flat positions) of a prepared plan;
    returns full-length 1-D result arrays (NaN elsewhere) and ``model_time``."""
    require_vertical_view(flat, index)
    nodes = tuple(int(n) for n in nodes)
    n_all = flat["valid"].size
    result = {name: np.full(n_all, np.nan) for name in _RESULT_NAMES}
    model_time = np.full(n_all, np.datetime64("NaT", "us"), dtype="datetime64[us]")
    lat0, lon0, p0, az = (flat[n][index] for n in
                          ("latitude", "longitude", "pressure",
                           "line_of_sight_azimuth"))
    sigmas = np.stack([flat[n][index] for n in
                       ("sigma_along", "sigma_across", "sigma_vertical")], axis=1)
    obs_time = flat["time"][index]

    # nearest model time step of every measurement
    if field.times is None:
        step = np.zeros(index.size, dtype=np.int64)
        step_of = [None]
    else:
        step = nearest_time_index(field.times, obs_time)
        model_time[index] = field.times[step]
        result["model_time_offset_seconds"][index] = (
            (field.times[step] - obs_time) / np.timedelta64(1, "us") / 1e6)
        step_of = np.unique(step)
    unique_sigmas, group = group_by_template(sigmas)

    nx, ny, nz = nodes
    if route == "direct":
        chunk_fn, cost = _direct_chunk, nx * ny * nz
    else:
        chunk_fn, cost = _factored_chunk, nx * ny * 4 + 512
    chunk = max(1, int(batch_points) // cost)
    for t in step_of:
        in_step = np.ones(index.size, dtype=bool) if t is None else step == t
        for g in np.unique(group[in_step]):
            members = np.flatnonzero(in_step & (group == g))
            template = make_template(*unique_sigmas[g], nodes=nodes,
                                     extent_sigma=extent_sigma)
            for start in range(0, members.size, chunk):
                sel = members[start:start + chunk]
                temp, point, on_frac, val_frac = chunk_fn(
                    field, template, lat0[sel], lon0[sel], p0[sel], az[sel], t)
                where = index[sel]
                result["temperature"][where] = temp
                result["temperature_point"][where] = point
                result["on_grid_fraction"][where] = on_frac
                result["valid_weight_fraction"][where] = val_frac
    return result, model_time


# supporting functions: the routes


def _run(plan, field, route, nodes, extent_sigma, time, batch_points):
    if time != "nearest":
        raise ValueError(f"time is {time!r}; only 'nearest' is available.")
    flat, shape = prepare_plan(plan)
    index = np.flatnonzero(flat["valid"])
    if route == "factored":
        require_gridded(field, "the factored route")
    result, model_time = run_flat(flat, index, field, route, nodes, extent_sigma,
                                  batch_points)
    out = {name: values.reshape(shape) for name, values in result.items()}
    out["model_time"] = model_time.reshape(shape)
    return out


def _direct_chunk(field, template, lat0, lon0, p0, az, time_index):
    """One chunk of measurements that share a template: temperature, point
    value, on-grid and valid weight fractions (all (m,))."""
    m = lat0.size
    nx, ny, nz = template.nodes
    # horizontal nodes (m, nx * ny, 1)
    lat, lon = place_nodes(lat0[:, None, None], lon0[:, None, None],
                           az[:, None, None], template.x[None, :, None],
                           template.y[None, None, :])
    lat = np.asarray(lat).reshape(m, nx * ny, 1)
    lon = np.asarray(lon).reshape(m, nx * ny, 1)
    # vertical nodes (m, 1, nz): the Gaussian is in altitude
    z_centre = pressure_to_height(p0)
    pressure = height_to_pressure(z_centre[:, None] + template.z[None, :])
    pressure = np.asarray(pressure).reshape(m, 1, nz)

    value, on_grid = field.evaluate(lon, lat, pressure, time_index)
    has_value = ~np.isnan(value)
    weights = template.weights_2d().reshape(-1)
    flat = (m, -1)
    numerator = np.where(has_value, value, 0.0).reshape(flat) @ weights
    valid_fraction = has_value.reshape(flat) @ weights
    on_fraction = on_grid.reshape(flat) @ weights
    with np.errstate(invalid="ignore", divide="ignore"):
        temperature = np.where(valid_fraction > 0, numerator / valid_fraction,
                               np.nan)
    return _centre_rule(field, lon0, lat0, p0, time_index, temperature, on_fraction,
                        valid_fraction)


def _centre_rule(field, lon0, lat0, p0, time_index, temperature, on_fraction,
                 valid_fraction):
    """Point value, and the centre rule applied to the blob's results."""
    point, _ = field.evaluate(lon0, lat0, p0, time_index)
    centre_ok = np.asarray(field.pressure_in_range(p0))
    return (np.where(centre_ok, temperature, np.nan),
            np.where(centre_ok, point, np.nan), on_fraction,
            np.where(centre_ok, valid_fraction, 0.0))


def _factored_chunk(field, template, lat0, lon0, p0, az, time_index):
    stencils = node_stencils(field, template, lat0, lon0, p0, az)
    h, v, sum_h, sum_v = separable_weights(field, template, stencils)
    values = field.values(time_index)
    numerator = pair_sum(h, v, lambda wh, wv, k, c: wh * wv * np.asarray(
        values[k, c], dtype=np.float64))
    valid_fraction = sum_h * sum_v
    with np.errstate(invalid="ignore", divide="ignore"):
        temperature = np.where(valid_fraction > 0, numerator / valid_fraction,
                               np.nan)
    on_fraction = valid_fraction.copy()
    # a NaN field value with non-zero weight: the node-level rule, directly
    redo = np.isnan(temperature) & (valid_fraction > 0)
    if redo.any():
        t2, _, _, v2 = _direct_chunk(field, template, lat0[redo], lon0[redo],
                                     p0[redo], az[redo], time_index)
        temperature[redo] = t2
        valid_fraction = valid_fraction.copy()
        valid_fraction[redo] = v2
    return _centre_rule(field, lon0, lat0, p0, time_index, temperature, on_fraction,
                        valid_fraction)


# supporting functions: stencils and sums, shared with weights.py


def node_stencils(field, template, lat0, lon0, p0, az):
    """Stencils of every node of the blobs of m measurements: a dict with
    ``cols`` (m, nh, 4), ``wb`` (m, nh, 4), ``on_h`` (m, nh) for the nh = nx ny
    horizontal nodes (index ix * ny + iy) and ``levs`` (m, nz, 2), ``wl``
    (m, nz, 2), ``on_v`` (m, nz) for the nz vertical nodes."""
    m = lat0.size
    nx, ny, nz = template.nodes
    lat, lon = place_nodes(lat0[:, None, None], lon0[:, None, None],
                           az[:, None, None], template.x[None, :, None],
                           template.y[None, None, :])
    lat = np.asarray(lat).reshape(m, nx * ny)
    lon = np.asarray(lon).reshape(m, nx * ny)
    z_centre = pressure_to_height(p0)
    pressure = np.asarray(height_to_pressure(z_centre[:, None]
                                             + template.z[None, :]))
    cols, wb, on_h = field.horizontal_stencil(lon, lat)
    levs, wl, on_v = field.vertical_stencil(pressure)
    return {"cols": cols, "wb": wb, "on_h": on_h, "levs": levs, "wl": wl,
            "on_v": on_v}


def separable_weights(field, template, stencils, use_h=None, use_v=None):
    """Unnormalised H (m, columns) and V (m, levels) as CSR matrices, and the
    sums ``sum_h`` (weights of the horizontal nodes used) and ``sum_v``.

    ``use_h`` (m, nh) and ``use_v`` (m, nz) select the nodes used (default:
    the on-grid ones; they must be subsets of those). Zero entries are not
    stored, so every stored weight is non-zero."""
    n_cols = field.longitude.size * field.latitude.size
    n_levs = field.pressure.size
    cols, wb, levs, wl = (stencils[k] for k in ("cols", "wb", "levs", "wl"))
    m = cols.shape[0]
    use_h = stencils["on_h"] if use_h is None else use_h
    use_v = stencils["on_v"] if use_v is None else use_v
    node_h = template.horizontal_weights()[None, :] * use_h  # (m, nh)
    node_v = template.wz[None, :] * use_v  # (m, nz)
    h = _csr((node_h[:, :, None] * wb), cols, m, n_cols)
    v = _csr((node_v[:, :, None] * wl), levs, m, n_levs)
    return h, v, node_h.sum(axis=1), node_v.sum(axis=1)


def _csr(data, index, m, width):
    """CSR matrix (m, width) whose row i adds data[i, ...] at index[i, ...]."""
    per_row = data.size // m
    rows = np.repeat(np.arange(m), per_row)
    matrix = sp.csr_matrix((data.reshape(-1), (rows, index.reshape(-1))),
                           shape=(m, width))
    matrix.eliminate_zeros()
    return matrix


def pair_sum(h, v, term, budget=2_000_000):
    """For each row i, the sum over the stored entries (c in h row i, k in v
    row i) of ``term(h_value, v_value, k, c)`` (arrays of one entry pair per
    element). Work is done in blocks of about ``budget`` pairs."""
    m = h.shape[0]
    n_h = np.diff(h.indptr)
    n_v = np.diff(v.indptr)
    counts = (n_h * n_v).astype(np.int64)
    ends = np.cumsum(counts)
    out = np.zeros(m)
    start = 0
    while start < m:
        before = ends[start - 1] if start else 0
        stop = int(np.searchsorted(ends, before + budget, side="right"))
        stop = min(max(stop, start + 1), m)
        c = counts[start:stop]
        total = int(c.sum())
        if total:
            row = np.repeat(np.arange(stop - start), c)
            first = np.cumsum(c) - c
            local = np.arange(total) - np.repeat(first, c)
            nv = n_v[start:stop][row]
            i_h = local // nv
            i_v = local - i_h * nv
            pos_h = h.indptr[start:stop][row] + i_h
            pos_v = v.indptr[start:stop][row] + i_v
            val = term(h.data[pos_h], v.data[pos_v], v.indices[pos_v],
                       h.indices[pos_h])
            out[start:stop] = np.bincount(row, weights=val, minlength=stop - start)
        start = stop
    return out
