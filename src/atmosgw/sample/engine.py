"""
The direct, factored and slant-column methods: sum the model over the nodes of
every blob.

Inputs and outputs
------------------
``sample_direct(plan, field, *, fine_grid=None, extent_sigma=None,
time="nearest", memory_budget=DEFAULT_MEMORY_BUDGET, batch_points=None,
fine_grid_tolerance=(0.01, 0.1))``, ``sample_factored`` and ``sample_column``
(same arguments) return a dict of NumPy arrays on (profile, level):

=============================  ==============================================
``temperature``                float64; the weighted mean over the blob, NaN
                               where the measurement is not sampled, has no
                               node with a value, or its centre has no
                               vertical support (see Science)
``temperature_simple``          float64; the field at the measurement centre,
                               NaN if unavailable
``on_grid_fraction``           float64; sum of weights of nodes geometrically
                               on the grid (NaN if not sampled)
``valid_weight_fraction``      float64; sum of weights of nodes that produced
                               a value (0 if there is none, and for a centre
                               without vertical support; NaN if not sampled)
``model_time``                 datetime64[us]; the time step used with
                               ``time="nearest"`` (NaT for a field without
                               times, not sampled, or ``time="linear"``)
``model_time_offset_seconds``  float64; model minus observation time (NaN as
                               ``model_time``)
=============================  ==============================================

and, with ``time="linear"`` only, ``model_time_before``, ``model_time_after``
(datetime64[us], the two bracketing steps; NaT where the measurement is not
sampled or is outside the model's span, and set even where the sampled value is
NaN) and ``model_time_fraction`` (float64: 0 at the earlier step, 1 at the
later; NaN likewise).

``plan``: from ``make_plan`` (checked). ``field``: any ``fields.base.Field``
for the direct method; a ``GriddedField`` for the factored method (TypeError
otherwise). A limb plan ("across_line_of_sight") needs
``vertical_viewing_angle`` == 90 at every sampled measurement in every method
(NotImplementedError otherwise). A nadir plan ("along_line_of_sight", see
``nadir``) is sampled by the column or the direct method only, and the column
method samples nadir plans only (``require_method``: NotImplementedError
otherwise); its counts are chosen automatically as below (checked with the
column method). ``fine_grid``: (along, across,
vertical) odd node counts, used as given; None or "auto" (default): chosen for
this plan and field by ``auto_fine_grid.choose_fine_grid`` so that the estimated
quadrature error is within ``fine_grid_tolerance`` ((rms, largest) in K, default
(0.01, 0.1)), starting from the instrument's counts (characterisation
``[sampling]``, carried by the plan; else ``DEFAULT_FINE_GRID``). ``extent_sigma``:
the blob is cut at +/- this many sigma (None: the instrument's, else 4.0).
``time``: "nearest" or "linear".

``memory_budget`` (bytes, default 1 GiB) bounds the incremental working memory
(``budget``: what is counted, the shares, the constants). Batches of
consecutive measurements are sized from it, each reads only the model block its
stencils touch, and a batch is halved, down to one measurement, if its block or
its working arrays exceed their share; ``MemoryBudgetError`` if one measurement
does not fit. ``batch_points`` (optional) replaces the starting batch size by
the number of nodes (direct) or stencil entries (factored) it allows.

``nearest_time_index(model_times, times)`` -> int array, -1 where the time is
NaT or outside the model's coverage (more than half the first or last model
interval beyond the first or last step: those measurements are not sampled);
ties go to the earlier step; a one-step model is a snapshot used for every
time (``sample_model`` warns if an observation time differs from it).
``linear_time_index(model_times, times)`` ->
``(before, after, fraction)``: the two bracketing steps and the weight of the
later one, -1 and NaN for a time outside the model's span (and for NaT).

Science
-------
Per measurement: the blob template (``templates``) of its three sigmas; its
nodes are placed by ``blob.place_nodes`` from the line-of-sight azimuth;
the centre altitude is z_c = ``pressure_to_height`` of the measurement
pressure (US Standard Atmosphere, not the dataset's altitude), and a node at
vertical offset dz has pressure ``height_to_pressure(z_c + dz)``: the
Gaussian is in altitude. The field is evaluated at every node and

    temperature = sum(w T over nodes with a value) / sum(w over those nodes),

as MATLAB's ``IncludeNaNs`` option. Weights sum to 1 over the full Cartesian
product (nothing is pruned). No minimum on ``valid_weight_fraction`` is
imposed.

Time. ``"nearest"``: the model time step nearest the observation time (ties to
the earlier step); times outside the model's span use the first or last step,
and the offset says by how much. ``"linear"``: each of the two steps that
bracket the observation time is sampled completely, with its own vertical
geometry (its own surface pressure), and the two sampled values are combined
with the time fraction, (1 - f) before + f after; a measurement outside the
model's span, or for which either step gives no value, has none (NaN, and NaN
fractions when outside the span). ``on_grid_fraction`` and
``valid_weight_fraction`` are the smaller of the two steps'. At a fraction of
exactly 0 or 1 (an observation at a model time) only that step is used. A field without
times cannot be sampled with ``"linear"`` (ValueError). Linear interpolation
smears the phase fronts of waves that move between steps (relation S-R10); it is
an option, not the default. Measurements are sampled wherever their
geolocation is valid, whether or not the observed temperature was.

Centre rule: for fixed levels, if the centre pressure is outside the field's
vertical range the measurement has no value, whatever part of the blob is
inside (``on_grid_fraction`` is reported, ``valid_weight_fraction`` is 0). For
column-dependent levels the centre needs vertical support: every column of its
horizontal stencil that carries weight must support the centre pressure
(``fields.gridded``, S-R7). Nothing similar applies horizontally.

Nadir plans (slanted blobs). The vertical nodes are the plan's shared grid
(``nadir.slant_setup``: ``fine_grid[2]`` nodes over ``altitude_range_km``),
each measurement using those where its kernel is non-zero with the weights of
``nadir.vertical_weights``; the horizontal nodes are a Gaussian product as
above, at altitude z moved ``nadir.slant_offset(z, beta)`` along -x. Every node
is interpolated separately (the horizontal position changes with height), and
the weighted mean, fractions, centre rule and time handling are those of the
direct method. Measurements are grouped by horizontal widths and vertical
nodes used. A kernel with no node in the grid is not sampled. The horizontal
stencil of the nodes is computed once, for the block request and the values
(``fields.base.layer_stencil``).

Slant-column method (nadir plans). The measurements of one footprint (its levels
or channels: same position, viewing angles, horizontal widths and model time
step) have the same horizontal nodes at every altitude of the shared grid. Their
column is computed once, over the nodes from the lowest first node to the
highest last node of its measurements: at each altitude z_k, the sums over the
nx ny horizontal nodes h of w_h T_hk (nodes with a value), of w_h (nodes with a
value) and of w_h (nodes on the grid). Each measurement is then the 1-D sum of
those three with its own vertical weights (0 outside its own nodes): the same
discrete sums as the direct method in another order, so the same result to
rounding, missing data (IncludeNaNs), fractions, centre rule and time handling
included. No measurement needs the direct method (unlike the factored method):
the column keeps the weights of the nodes with a value at each altitude. Batches
are runs of whole columns.

Factored method. On a grid with fixed pressure levels the horizontal nodes are
the same at every height and trilinear interpolation is a product of a
horizontal and a vertical stencil, so the sum over all nx ny nz nodes equals
sum over columns c and levels k of H[c] V[k] T[k, c], where H adds (horizontal
node weight x bilinear weight) over the nx ny horizontal nodes and V adds
(vertical node weight x level weight) over the nz vertical nodes (relation S-R5
in ``docs/sample/theory/relations.md``). It is the same discrete sum as the direct
method, not an approximation. Whether a node is on the grid is separable (its
horizontal position is on the grid and its pressure is in range), so H and V
are summed over on-grid nodes and normalised by those sums: ``on_grid
_fraction`` is the product of the two sums, and with no missing values
``valid_weight_fraction`` equals it. A measurement for which any field value
with non-zero weight is NaN is recomputed with the direct method (the
node-level rule: nodes using a NaN value are dropped, the others kept).
Column-dependent levels (S-R8): the horizontal weights H[c] are summed over the
columns c the blob touches and the vertical weights V[c, k] separately for each
such column, and the value is sum over c of H[c] sum over k of V[c, k] T[k, c].
That equals the direct method when every column supports every vertical node;
a measurement for which some column does not (near the surface or the model
top), or with a NaN value under a weight, is computed with the direct method.

Origin
------
Port of ``innercore`` (``sampling_core_v3.m``, Model-Sampling commit
9e2c32b) and ``gaussian_blob.m``, redesigned: vectorised over nodes and
measurements; nodes on a regular quadrature in (x, y, altitude) rather than
(x, y, log pressure); no pruning of small weights; the stencils are computed
once per horizontal position and once per vertical position. The factored
method, block reading, column-dependent levels and linear time are new.

Validation
----------
``tests/sample/test_engine_analytic.py`` (exact plane-wave responses),
``tests/sample/test_gridded.py``, ``tests/sample/test_methods.py`` (factored against
direct),
``tests/sample/test_lazy.py`` (memory budget), ``tests/sample/test_hybrid.py``,
``tests/sample/test_time_linear.py``, ``tests/sample/test_nadir.py`` (column against
direct).

Status
------
New and preliminary. AI-written (Claude); not yet reviewed line by line.

Usage
-----
>>> from atmosgw.sample.engine import sample_direct  # doctest: +SKIP
>>> result = sample_direct(plan, field, fine_grid=(33, 9, 13))  # doctest: +SKIP
"""

import numpy as np
import scipy.sparse as sp

from atmosgw.curate.atmosphere import height_to_pressure, pressure_to_height
from atmosgw.sample import nadir
from atmosgw.sample.auto_fine_grid import DEFAULT_TOLERANCE, resolve_fine_grid
from atmosgw.sample.blob import (
    gaussian_axis,
    group_by_template,
    make_template,
    place_nodes,
)
from atmosgw.sample.budget import (
    DEFAULT_MEMORY_BUDGET,
    P_BYTES,
    Shares,
    column_bytes,
    direct_bytes,
    factored_bytes,
    slant_bytes,
    too_big,
)
from atmosgw.sample.plan import along_line_of_sight, check_plan, plan_dims, plan_valid

_FLAT_NAMES = ("latitude", "longitude", "pressure", "horizontal_viewing_angle",
               "vertical_viewing_angle", "sigma_x", "sigma_y", "sigma_z",
               "time")
_STEP_NAMES = ("temperature", "temperature_simple", "on_grid_fraction",
               "valid_weight_fraction")
TIMES = ("nearest", "linear")
NADIR_METHODS = ("column", "direct")


class _TooBigError(Exception):
    """A batch exceeds a share of the budget (the batch is then halved)."""

    def __init__(self, what, size, share):
        super().__init__(what)
        self.what, self.size, self.share = what, size, share


def sample_direct(plan, field, *, fine_grid=None, extent_sigma=None,
                  time="nearest", memory_budget=DEFAULT_MEMORY_BUDGET,
                  batch_points=None, fine_grid_tolerance=DEFAULT_TOLERANCE):
    """Sample a field over the blobs of a plan (see the module docstring)."""
    return _run(plan, field, "direct", fine_grid, extent_sigma, time, memory_budget,
                batch_points, fine_grid_tolerance)


def sample_factored(plan, field, *, fine_grid=None, extent_sigma=None,
                    time="nearest", memory_budget=DEFAULT_MEMORY_BUDGET,
                    batch_points=None, fine_grid_tolerance=DEFAULT_TOLERANCE):
    """The factored method (see the module docstring)."""
    return _run(plan, field, "factored", fine_grid, extent_sigma, time, memory_budget,
                batch_points, fine_grid_tolerance)


def sample_column(plan, field, *, fine_grid=None, extent_sigma=None,
                  time="nearest", memory_budget=DEFAULT_MEMORY_BUDGET,
                  batch_points=None, fine_grid_tolerance=DEFAULT_TOLERANCE):
    """The slant-column method, for nadir plans (see the module docstring)."""
    return _run(plan, field, "column", fine_grid, extent_sigma, time, memory_budget,
                batch_points, fine_grid_tolerance)


def nearest_time_index(model_times, times):
    """Index of the model time nearest each time; the earlier one on a tie;
    -1 where the time is NaT, or more than half the first (last) model
    interval before the first (after the last) step. A model with one step
    gives that step for every time (a snapshot)."""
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
    out = np.where(np.isnat(times), -1, choice)
    if n > 1:  # coverage: half the local interval beyond each end
        first_half = (model_times[1] - model_times[0]) / 2
        last_half = (model_times[-1] - model_times[-2]) / 2
        safe = np.where(np.isnat(times), model_times[0], times)
        outside = ((safe < model_times[0] - first_half)
                   | (safe > model_times[-1] + last_half))
        out = np.where(outside, -1, out)
    return out


def linear_time_index(model_times, times):
    """``(before, after, fraction)`` for linear interpolation in time: the
    indices of the two model steps that bracket each time and the weight of the
    later one. A time outside [first, last] (and NaT) gives -1, -1 and NaN; a
    time equal to the last step gives the last two steps and fraction 1. A model
    with one step gives that step twice, fraction 0, only for a time equal to it."""
    model_times = np.asarray(model_times).astype("datetime64[us]")
    times = np.asarray(times).astype("datetime64[us]")
    if np.any(np.diff(model_times.astype(np.int64)) <= 0):
        raise ValueError("the model times must be ascending.")
    n = model_times.size
    nat = np.isnat(times)
    safe = np.where(nat, model_times[0], times)
    inside = ~nat & (safe >= model_times[0]) & (safe <= model_times[-1])
    if n == 1:
        before = np.where(inside, 0, -1)
        return before, before.copy(), np.where(inside, 0.0, np.nan)
    low = np.clip(np.searchsorted(model_times, safe, side="right") - 1, 0, n - 2)
    span = (model_times[low + 1] - model_times[low]).astype(np.int64)
    done = (safe - model_times[low]).astype(np.int64)
    fraction = np.where(inside, done / span, np.nan)
    return (np.where(inside, low, -1), np.where(inside, low + 1, -1), fraction)


def prepare_plan(plan):
    """Check a plan; return ``(flat, shape)``: 1-D arrays of every plan
    variable the methods use (all measurements, profile-major) with ``valid``."""
    check_plan(plan)
    dims = plan_dims(plan)
    shape = tuple(plan.sizes[d] for d in dims)
    flat = {n: np.asarray(plan[n].transpose(*dims).values).reshape(-1)
            for n in _FLAT_NAMES}
    flat["valid"] = plan_valid(plan).reshape(-1)
    return flat, shape


def require_method(plan, method):
    """NotImplementedError for a method that does not sample the plan: a nadir
    plan takes the column and direct methods only (not yet the factored, table
    and MATLAB modes), the column method nadir plans only."""
    nadir_plan = along_line_of_sight(plan)
    if nadir_plan and method not in NADIR_METHODS:
        raise NotImplementedError(
            f"the {method} method does not sample nadir sounders yet (slanted "
            "blobs, vertical_kernel 'along_line_of_sight'): use method='column' "
            "or 'direct'.")
    if not nadir_plan and method == "column":
        raise NotImplementedError(
            "the column method samples nadir sounders only (vertical_kernel "
            "'along_line_of_sight'): use method='factored' or 'direct'.")


def require_vertical_view(flat, index):
    """Raise NotImplementedError if a sampled measurement is not limb geometry
    (vertical viewing angle beta != 90 degrees from nadir): other viewing
    (nadir sounders) is not implemented in any method, and would otherwise be
    silently ignored."""
    if np.any(flat["vertical_viewing_angle"][index] != 90):
        raise NotImplementedError(
            "vertical_viewing_angle != 90 (not limb viewing: nadir sounders) is not "
            "implemented: every method supports limb geometry (beta = 90) only.")


def require_gridded(field, what):
    if not (hasattr(field, "horizontal_stencil")
            and hasattr(field, "read_block")):
        raise TypeError(f"{what} needs a GriddedField, not "
                        f"{type(field).__name__}; use the direct method.")


def check_time(time):
    if time not in TIMES:
        raise ValueError(f"time is {time!r}; available: {', '.join(TIMES)}.")


def time_steps(field, obs_time, time):
    """The model steps of each observation time: ``(before, after, fraction)``
    int, int and float arrays. Nearest: ``after`` is None and ``fraction`` None
    (``before`` is the step, -1 for NaT); a field without times gives step 0."""
    check_time(time)
    if field.times is None:
        if time == "linear":
            raise ValueError("time='linear' needs a field with times; this "
                             "field has none.")
        return np.where(np.isnat(obs_time), -1, 0), None, None
    if time == "nearest":
        return nearest_time_index(field.times, obs_time), None, None
    return linear_time_index(field.times, obs_time)


def blend_linear(first, second, fraction):
    """Combine the results of two time steps (dicts of the four ``_STEP_NAMES``
    arrays): temperatures (1 - f) a + f b, fractions of weight the smaller of
    the two; NaN if either is NaN. At f exactly 0 or 1 only that step is used
    (its own values and fractions; the other step may have none)."""
    only_first, only_second = fraction == 0, fraction == 1
    out = {}
    for name in _STEP_NAMES:
        if name in ("temperature", "temperature_simple"):
            both = (1.0 - fraction) * first[name] + fraction * second[name]
        else:
            both = np.minimum(first[name], second[name])
        out[name] = np.where(only_first, first[name],
                             np.where(only_second, second[name], both))
    return out


def run_flat(flat, index, field, method, fine_grid, extent_sigma, time,
             memory_budget, batch_points, slant=None):
    """Sample the measurements ``index`` (flat positions) of a prepared plan;
    returns full-length 1-D result arrays (NaN elsewhere): the four of
    ``_STEP_NAMES``, ``model_time`` and ``model_time_offset_seconds`` and, for
    linear time, ``model_time_before``, ``model_time_after`` and
    ``model_time_fraction``. ``slant``: ``nadir.slant_setup`` of a nadir plan."""
    n_all = flat["valid"].size
    obs_time = flat["time"][index]
    before, after, fraction = time_steps(field, obs_time, time)
    nat = np.datetime64("NaT", "us")
    args = (field, method, fine_grid, extent_sigma, memory_budget, batch_points, slant)
    first = sample_steps(flat, index, before, *args)
    result = {"model_time": np.full(n_all, nat, dtype="datetime64[us]"),
              "model_time_offset_seconds": np.full(n_all, np.nan)}
    if after is None:
        result.update(first)
        if field.times is not None:
            used = before >= 0
            result["model_time"][index[used]] = field.times[before[used]]
            result["model_time_offset_seconds"][index] = np.where(
                used, (field.times[np.maximum(before, 0)] - obs_time)
                / np.timedelta64(1, "us") / 1e6, np.nan)
        return result
    second = sample_steps(flat, index, after, *args)
    f_all = np.full(n_all, np.nan)
    f_all[index] = fraction
    result.update(blend_linear(first, second, f_all))
    result.update(linear_time_outputs(field, n_all, index, before, after, fraction))
    return result


def linear_time_outputs(field, n_all, index, before, after, fraction):
    """The bracketing times and fraction, as full-length arrays."""
    nat = np.datetime64("NaT", "us")
    used = before >= 0
    t_before = np.full(n_all, nat, dtype="datetime64[us]")
    t_after = np.full(n_all, nat, dtype="datetime64[us]")
    t_before[index[used]] = field.times[before[used]]
    t_after[index[used]] = field.times[after[used]]
    f_all = np.full(n_all, np.nan)
    f_all[index] = fraction
    return {"model_time_before": t_before, "model_time_after": t_after,
            "model_time_fraction": f_all}


def sample_steps(flat, index, step, field, method, fine_grid, extent_sigma,
                 memory_budget, batch_points, slant=None):
    """Sample the measurements ``index`` at the model time step ``step`` (an
    int array aligned with ``index``; -1: not sampled). Returns the four
    ``_STEP_NAMES`` arrays, full length, NaN where not sampled. ``slant``: a
    nadir plan's ``nadir.slant_setup`` (direct and column methods)."""
    if slant is not None:
        return _slanted_steps(flat, index, step, field, method, fine_grid,
                              extent_sigma, memory_budget, batch_points, slant)
    require_vertical_view(flat, index)
    fine_grid = tuple(int(n) for n in fine_grid)
    shares = Shares(memory_budget)
    n_all = flat["valid"].size
    out = {name: np.full(n_all, np.nan) for name in _STEP_NAMES}
    lat0, lon0, p0, az = (flat[n][index] for n in
                          ("latitude", "longitude", "pressure",
                           "horizontal_viewing_angle"))
    sigmas = np.stack([flat[n][index] for n in
                       ("sigma_x", "sigma_y", "sigma_z")], axis=1)
    unique_sigmas, group = group_by_template(sigmas)
    nx, ny, nz = fine_grid
    nh = nx * ny
    column = bool(field.column_dependent)
    if method == "direct":
        chunk_fn = _direct_chunk
        start = direct_bytes(1, nh, nz, pairs=nh if column else 0)
        points_per = nx * ny * nz
    else:
        chunk_fn = _factored_chunk_columns if column else _factored_chunk
        start = factored_bytes(1, nh, nz, pairs=nh if column else 0, column=column)
        points_per = nx * ny * 4 + 512
    if batch_points is None:
        chunk0 = max(1, shares.work // start)
    else:
        chunk0 = max(1, int(batch_points) // points_per)
    chunk = chunk0
    with field.limit_cache(shares.cache, shares.block):
        for t in np.unique(step[step >= 0]):
            time_index = None if field.times is None else int(t)
            in_step = step == t
            for g in np.unique(group[in_step]):
                members = np.flatnonzero(in_step & (group == g))
                template = make_template(*unique_sigmas[g], fine_grid=fine_grid,
                                         extent_sigma=extent_sigma)

                def process(sel, template=template, time_index=time_index):
                    results = chunk_fn(field, template, lat0[sel], lon0[sel],
                                       p0[sel], az[sel], time_index, shares)
                    where = index[sel]
                    for name, values in zip(_STEP_NAMES, results):
                        out[name][where] = values

                chunk = _run_chunks(members, chunk, process, shares)
    return out


# supporting functions: the methods


def _run(plan, field, method, fine_grid, extent_sigma, time, memory_budget,
         batch_points, fine_grid_tolerance=DEFAULT_TOLERANCE):
    check_time(time)
    require_method(plan, method)
    if method == "factored":
        require_gridded(field, "the factored method")
    fine_grid, extent_sigma, _ = resolve_fine_grid(plan, field, fine_grid,
                                           extent_sigma, time,
                                           fine_grid_tolerance, memory_budget,
                                           batch_points)
    flat, shape = prepare_plan(plan)
    index = np.flatnonzero(flat["valid"])
    slant = nadir.slant_setup(plan, fine_grid) if along_line_of_sight(plan) else None
    result = run_flat(flat, index, field, method, fine_grid, extent_sigma, time,
                      memory_budget, batch_points, slant)
    return {name: values.reshape(shape) for name, values in result.items()}


def _run_chunks(members, chunk, process, shares):
    """Call ``process`` on runs of ``members``, halving a run whenever it
    raises ``_TooBig``; the error for a single measurement that does not fit.
    Returns the run length in use at the end (it only shrinks)."""
    start = 0
    while start < members.size:
        sel = members[start:start + chunk]
        try:
            process(sel)
        except _TooBigError as error:
            if sel.size == 1:
                raise too_big(error.what, error.size, error.share,
                              shares.budget) from None
            chunk = max(1, sel.size // 2)
            continue
        start += sel.size
    return chunk


def _check_work(estimate, shares):
    if estimate > shares.work:
        raise _TooBigError("the working arrays of the batch", estimate, shares.work)


def _get_block(field, points, time_index, shares, stencils=None):
    """The model block the stencils of ``points`` touch (None for a field read
    without blocks); ``_TooBig`` if it exceeds its share. ``stencils``: as
    ``block_request``."""
    request = field.block_request(points, time_index, stencils=stencils)
    if request is None:
        return None
    return _read(field, request, shares)


def _read(field, request, shares):
    if request.nbytes > shares.block:
        raise _TooBigError("the model block of the batch", request.nbytes,
                           shares.block)
    return field.read_block(time_index=request.time_index,
                            level_range=request.level_range,
                            lat_range=request.lat_range,
                            lon_range=request.lon_range,
                            with_values=request.with_values,
                            with_vertical=request.with_vertical)


def _nodes(template, lat0, lon0, p0, az):
    """Horizontal node positions (m, nh) and vertical node pressures (m, nz)."""
    m = lat0.size
    nx, ny, nz = template.fine_grid
    lat, lon = place_nodes(lat0[:, None, None], lon0[:, None, None],
                           az[:, None, None], template.x[None, :, None],
                           template.y[None, None, :])
    lat = np.asarray(lat).reshape(m, nx * ny)
    lon = np.asarray(lon).reshape(m, nx * ny)
    z_centre = pressure_to_height(p0)
    pressure = np.asarray(height_to_pressure(z_centre[:, None]
                                             + template.z[None, :]))
    return lat, lon, pressure


def _direct_chunk(field, template, lat0, lon0, p0, az, time_index, shares):
    """One chunk of measurements that share a template: temperature, point
    value, on-grid and valid weight fractions (all (m,))."""
    m = lat0.size
    nx, ny, nz = template.fine_grid
    nh = nx * ny
    _check_work(direct_bytes(m, nh, nz), shares)
    lat, lon, pressure = _nodes(template, lat0, lon0, p0, az)
    block = _get_block(field, [(lon[:, :, None], lat[:, :, None],
                                pressure[:, None, :]), (lon0, lat0, p0)],
                       time_index, shares)
    if field.column_dependent:
        cb = field.column_blobs(lon, lat, pressure, block)
        _check_work(direct_bytes(m, nh, nz, cb.u_col.size), shares)
        value, on_grid = field.blob_values(cb, block)
        del cb
    else:
        value, on_grid = field.evaluate_blobs(lon, lat, pressure, time_index, block)
    has_value = ~np.isnan(value)
    weights = template.weights_2d().reshape(-1)
    flat = (m, -1)
    numerator = np.where(has_value, value, 0.0).reshape(flat) @ weights
    valid_fraction = has_value.reshape(flat) @ weights
    on_fraction = on_grid.reshape(flat) @ weights
    del value, has_value, on_grid
    with np.errstate(invalid="ignore", divide="ignore"):
        temperature = np.where(valid_fraction > 0, numerator / valid_fraction,
                               np.nan)
    return _centre_rule(field, lon0, lat0, p0, time_index, block, temperature,
                        on_fraction, valid_fraction)


def _centre_rule(field, lon0, lat0, p0, time_index, block, temperature, on_fraction,
                 valid_fraction):
    """Point value, and the centre rule applied to the blob's results."""
    point, centre_ok = field.centre(lon0, lat0, p0, time_index, block)
    centre_ok = np.asarray(centre_ok)
    return (np.where(centre_ok, temperature, np.nan),
            np.where(centre_ok, point, np.nan), on_fraction,
            np.where(centre_ok, valid_fraction, 0.0))


def _factored_chunk(field, template, lat0, lon0, p0, az, time_index, shares):
    m = lat0.size
    nx, ny, nz = template.fine_grid
    used = factored_bytes(m, nx * ny, nz)
    _check_work(used, shares)
    stencils = node_stencils(field, template, lat0, lon0, p0, az)
    c_cols, _, c_on = field.horizontal_stencil(lon0, lat0)
    c_levs, _, c_on_v = field.vertical_stencil(p0)
    request = field.request_from_stencils(
        [stencils["cols"][stencils["on_h"]].reshape(-1), c_cols[c_on].reshape(-1)],
        [stencils["levs"][stencils["on_v"]].reshape(-1),
         c_levs[c_on_v].reshape(-1)], time_index)
    block = _read(field, request, shares)
    h, v, sum_h, sum_v = separable_weights(field, template, stencils)
    numerator = pair_sum(h, v, lambda wh, wv, k, c: wh * wv * block.gather(k, c),
                         pair_limit(h, v, used, shares))
    del stencils, h, v
    valid_fraction = sum_h * sum_v
    with np.errstate(invalid="ignore", divide="ignore"):
        temperature = np.where(valid_fraction > 0, numerator / valid_fraction,
                               np.nan)
    on_fraction = valid_fraction.copy()
    # a NaN field value with non-zero weight: the node-level rule, directly
    redo = np.isnan(temperature) & (valid_fraction > 0)
    if redo.any():
        t2, v2 = _direct_subset(field, template, lat0[redo], lon0[redo], p0[redo],
                                az[redo], time_index, block, shares)
        temperature[redo] = t2
        valid_fraction = valid_fraction.copy()
        valid_fraction[redo] = v2
    return _centre_rule(field, lon0, lat0, p0, time_index, block, temperature,
                        on_fraction, valid_fraction)


def pair_limit(h, v, used, shares):
    """Entry pairs ``pair_sum`` may handle at once on top of a batch's own arrays
    (``used`` bytes): what is left of the working share. ``pair_sum`` takes at
    least one whole row, so ``_TooBigError`` if the largest row does not fit."""
    largest = int((np.diff(h.indptr) * np.diff(v.indptr)).max(initial=0))
    _check_work(used + P_BYTES * largest, shares)
    return max(1, (shares.work - used) // P_BYTES)


def _factored_chunk_columns(field, template, lat0, lon0, p0, az, time_index, shares):
    """The factored method on column-dependent levels: value = sum over the
    columns c of H[c] sum_k V[c, k] T[k, c], where every column supports every
    vertical node and no value under a weight is NaN; other measurements go to
    the direct method."""
    m = lat0.size
    nx, ny, nz = template.fine_grid
    nh = nx * ny
    _check_work(factored_bytes(m, nh, nz), shares)
    lat, lon, pressure = _nodes(template, lat0, lon0, p0, az)
    block = _get_block(field, [(lon[:, :, None], lat[:, :, None],
                                pressure[:, None, :]), (lon0, lat0, p0)],
                       time_index, shares)
    cb = field.column_blobs(lon, lat, pressure, block)
    n_pairs = cb.u_col.size
    _check_work(factored_bytes(m, nh, nz, n_pairs, column=True), shares)
    node_h = template.horizontal_weights()[None, :] * cb.on_h  # (m, nh)
    node_v = template.wz[None, :] * cb.on_v  # (m, nz)
    sum_h, sum_v = node_h.sum(axis=1), node_v.sum(axis=1)
    h_pair = np.bincount(cb.uidx.reshape(-1),
                         weights=(node_h[:, :, None] * cb.wb).reshape(-1),
                         minlength=n_pairs + 1)[:n_pairs]
    v0 = block.gather(cb.levs[..., 0], cb.u_col[:, None])
    v1 = block.gather(cb.levs[..., 1], cb.u_col[:, None])
    w0, w1 = cb.wl[..., 0], cb.wl[..., 1]
    u_weight = node_v[cb.u_meas]  # (pairs, nz): vertical node weights
    counted = u_weight != 0
    bad = ((np.isnan(v0) & (w0 != 0)) | (np.isnan(v1) & (w1 != 0))) & counted
    unsupported = ~cb.sup & counted
    column_value = (np.where(np.isnan(v0), 0.0, v0) * w0
                    + np.where(np.isnan(v1), 0.0, v1) * w1)
    pair_value = np.sum(u_weight * column_value, axis=1)  # sum_k V[c, k] T[k, c]
    numerator = np.bincount(cb.u_meas, weights=h_pair * pair_value, minlength=m)
    needs_direct = np.bincount(cb.u_meas, weights=(
        (bad | unsupported).any(axis=1) & (h_pair != 0)), minlength=m) > 0
    del v0, v1, column_value, bad, unsupported, cb
    valid_fraction = sum_h * sum_v
    with np.errstate(invalid="ignore", divide="ignore"):
        temperature = np.where(valid_fraction > 0, numerator / valid_fraction,
                               np.nan)
    on_fraction = valid_fraction.copy()
    redo = needs_direct & (valid_fraction > 0)
    if redo.any():
        t2, v2 = _direct_subset(field, template, lat0[redo], lon0[redo], p0[redo],
                                az[redo], time_index, block, shares)
        temperature[redo] = t2
        valid_fraction = valid_fraction.copy()
        valid_fraction[redo] = v2
    return _centre_rule(field, lon0, lat0, p0, time_index, block, temperature,
                        on_fraction, valid_fraction)


def _direct_subset(field, template, lat0, lon0, p0, az, time_index, block, shares):
    """The direct method (temperature, valid fraction) for a subset of a factored
    batch, using the batch's block, in runs sized by the DIRECT cost and checked
    like any batch: the factored batch was sized for the cheaper method. A run is
    halved on ``_TooBigError``; one measurement that does not fit raises it for
    the caller (which halves its own batch or names the budget)."""
    nx, ny, nz = template.fine_grid
    m = lat0.size
    temperature, valid = np.empty(m), np.empty(m)
    chunk = max(1, shares.work // direct_bytes(
        1, nx * ny, nz, nx * ny if field.column_dependent else 0))
    start = 0
    while start < m:
        part = slice(start, start + chunk)
        try:
            out = _direct_with_block(field, template, lat0[part], lon0[part],
                                     p0[part], az[part], time_index, block, shares)
        except _TooBigError:
            if chunk == 1:
                raise
            chunk = max(1, chunk // 2)
            continue
        n = out[0].size
        temperature[start:start + n], valid[start:start + n] = out[0], out[3]
        start += n
    return temperature, valid


def _direct_with_block(field, template, lat0, lon0, p0, az, time_index, block,
                       shares):
    """The direct method for a subset, using a block that covers it."""
    m = lat0.size
    nx, ny, nz = template.fine_grid
    _check_work(direct_bytes(m, nx * ny, nz), shares)
    lat, lon, pressure = _nodes(template, lat0, lon0, p0, az)
    if field.column_dependent:
        cb = field.column_blobs(lon, lat, pressure, block)
        _check_work(direct_bytes(m, nx * ny, nz, cb.u_col.size), shares)
        value, on_grid = field.blob_values(cb, block)
        del cb
    else:
        value, on_grid = field.evaluate_blobs(lon, lat, pressure, time_index, block)
    has_value = ~np.isnan(value)
    weights = template.weights_2d().reshape(-1)
    numerator = np.where(has_value, value, 0.0).reshape(m, -1) @ weights
    valid_fraction = has_value.reshape(m, -1) @ weights
    on_fraction = on_grid.reshape(m, -1) @ weights
    with np.errstate(invalid="ignore", divide="ignore"):
        temperature = np.where(valid_fraction > 0, numerator / valid_fraction,
                               np.nan)
    return temperature, None, on_fraction, valid_fraction


# supporting functions: nadir plans (slanted blobs)


def _slanted_steps(flat, index, step, field, method, fine_grid, extent_sigma,
                   memory_budget, batch_points, slant):
    """``sample_steps`` for a nadir plan, by the direct or the slant-column
    method (see the module docstring). Batches are runs of measurements
    (direct) or of whole columns (column method)."""
    nx, ny, _ = (int(n) for n in fine_grid)
    shares = Shares(memory_budget)
    out = {name: np.full(flat["valid"].size, np.nan) for name in _STEP_NAMES}
    lat0, lon0, p0, az, beta, sx, sy, sz = (flat[n][index] for n in (
        "latitude", "longitude", "pressure", "horizontal_viewing_angle",
        "vertical_viewing_angle", "sigma_x", "sigma_y", "sigma_z"))
    z_centre = np.asarray(pressure_to_height(p0), dtype=np.float64)
    k0, k1 = nadir.supports(slant, index, z_centre, sz, extent_sigma)
    footprint, c0, c1 = None, k0, k1  # the nodes each batch evaluates
    if method == "column":
        footprint, c0, c1 = _columns(step, lat0, lon0, az, beta, sx, sy, k0, k1,
                                     slant.altitude.size)
    keys, group = np.unique(np.column_stack([np.round(sx, 9), np.round(sy, 9), c0, c1]),
                            axis=0, return_inverse=True)
    group = group.reshape(-1)
    nh = nx * ny
    widest = max(1, int((c1 - c0).max(initial=1)))
    if footprint is None:
        unit_bytes = slant_bytes(1, nh, widest)
    else:
        unit_bytes = column_bytes(1, nh, widest, np.bincount(footprint).max())
    if batch_points is None:
        chunk = max(1, shares.work // unit_bytes)
    else:
        chunk = max(1, int(batch_points) // (nh * widest))
    with field.limit_cache(shares.cache, shares.block):
        for t in np.unique(step[step >= 0]):
            time_index = None if field.times is None else int(t)
            in_step = step == t
            for g in np.unique(group[in_step]):
                g_sx, g_sy, g_c0, g_c1 = keys[g]
                g_c0, g_c1 = int(g_c0), int(g_c1)
                if g_c1 <= g_c0:  # no node of the kernel in the grid
                    continue
                members = np.flatnonzero(in_step & (group == g))
                units = members if footprint is None else np.unique(footprint[members])
                x, wx = gaussian_axis(g_sx, nx, extent_sigma)
                y, wy = gaussian_axis(g_sy, ny, extent_sigma)
                horizontal = (x, (wx[:, None] * wy[None, :]).reshape(-1), y)
                z = slant.altitude[g_c0:g_c1]

                def process(part, members=members, horizontal=horizontal, z=z,
                            c=(g_c0, g_c1), time_index=time_index):
                    if footprint is None:
                        sel = part
                        wz = nadir.vertical_weights(slant, index[sel], z_centre[sel],
                                                    sz[sel], extent_sigma, *c)
                        results = _slanted_chunk(field, horizontal, z, wz, lat0[sel],
                                                 lon0[sel], p0[sel], az[sel],
                                                 beta[sel], slant.flat, time_index,
                                                 shares)
                    else:
                        sel = members[np.isin(footprint[members], part)]
                        _, first, row = np.unique(footprint[sel], return_index=True,
                                                  return_inverse=True)
                        f = sel[first]
                        wz = _column_weights(slant, index, sel, z_centre, sz,
                                             extent_sigma, k0, k1, *c)
                        results = _column_chunk(
                            field, horizontal, z, wz, row.reshape(-1),
                            (lat0[f], lon0[f], az[f], beta[f]),
                            (lon0[sel], lat0[sel], p0[sel]), slant.flat, time_index,
                            shares)
                    for name, values in zip(_STEP_NAMES, results):
                        out[name][index[sel]] = values

                chunk = _run_chunks(units, chunk, process, shares)
    return out


def _columns(step, lat0, lon0, az, beta, sx, sy, k0, k1, n_nodes):
    """The slant columns: the measurements of one footprint and time step (same
    position, viewing angles and horizontal widths, so the same horizontal nodes
    at every altitude) share one. Returns ``(footprint, c0, c1)``: each
    measurement's column (int) and the column's nodes ``altitude[c0:c1]``, from
    the lowest first node to the highest last node of its measurements (a
    measurement without nodes keeps its own empty range and is not sampled)."""
    _, footprint = np.unique(np.column_stack([step, lat0, lon0, az, beta, sx, sy]),
                             axis=0, return_inverse=True)
    footprint = footprint.reshape(-1)
    used = k1 > k0
    lowest = np.full(footprint.max(initial=-1) + 1, n_nodes, dtype=np.int64)
    highest = np.zeros(lowest.size, dtype=np.int64)
    np.minimum.at(lowest, footprint[used], k0[used])
    np.maximum.at(highest, footprint[used], k1[used])
    return (footprint, np.where(used, lowest[footprint], k0),
            np.where(used, highest[footprint], k1))


def _column_weights(slant, index, sel, z_centre, sz, extent_sigma, k0, k1, c0, c1):
    """Vertical weights (m, c1 - c0) of the measurements ``sel`` on the column
    nodes ``altitude[c0:c1]``: each its own, ``nadir.vertical_weights`` on its
    nodes k0:k1 as in the direct method, and 0 at the column's other nodes."""
    wz = np.zeros((sel.size, c1 - c0))
    ranges, which = np.unique(np.column_stack([k0[sel], k1[sel]]), axis=0,
                              return_inverse=True)
    which = which.reshape(-1)
    for r, (a, b) in enumerate(ranges):
        rows = np.flatnonzero(which == r)
        s = sel[rows]
        wz[rows, a - c0:b - c0] = nadir.vertical_weights(slant, index[s], z_centre[s],
                                                         sz[s], extent_sigma, a, b)
    return wz


def _column_chunk(field, horizontal, z, wz, row, footprints, centres, flat_shear,
                  time_index, shares):
    """The slant-column method for a batch of F footprints that share horizontal
    widths and column nodes ``z`` (km): ``footprints`` = (lat, lon, alpha, beta),
    each (F,); for the m measurements, their vertical weights ``wz`` (m, nz) on
    the column nodes, the row of their footprint ``row`` (m,) and ``centres`` =
    (lon, lat, pressure), each (m,). Returns as ``_slanted_chunk``."""
    wh = horizontal[1]
    lon0, lat0, p0 = centres
    _check_work(column_bytes(footprints[0].size, wh.size, z.size, row.size), shares)
    value, on_grid, block = _slanted_nodes(field, horizontal, z, *footprints,
                                           flat_shear, centres, time_index, shares)
    has_value = ~np.isnan(value)
    # the columns: sums over the horizontal nodes at each altitude, (F, nz)
    column_sum = np.einsum("fhz,h->fz", np.where(has_value, value, 0.0), wh)
    column_valid = np.einsum("fhz,h->fz", has_value, wh)
    column_on = np.einsum("fhz,h->fz", on_grid, wh)
    del value, has_value, on_grid
    numerator = np.einsum("mz,mz->m", wz, column_sum[row])
    valid_fraction = np.einsum("mz,mz->m", wz, column_valid[row])
    on_fraction = np.einsum("mz,mz->m", wz, column_on[row])
    with np.errstate(invalid="ignore", divide="ignore"):
        temperature = np.where(valid_fraction > 0, numerator / valid_fraction,
                               np.nan)
    return _centre_rule(field, lon0, lat0, p0, time_index, block, temperature,
                        on_fraction, valid_fraction)


def _slanted_chunk(field, horizontal, z, wz, lat0, lon0, p0, az, beta, flat_shear,
                   time_index, shares):
    """One chunk of a nadir plan's measurements that share horizontal widths
    and vertical nodes ``z`` (km), with vertical weights ``wz`` (m, nz):
    temperature, point value, on-grid and valid weight fractions (all (m,))."""
    wh = horizontal[1]
    _check_work(slant_bytes(lat0.size, wh.size, z.size), shares)
    value, on_grid, block = _slanted_nodes(field, horizontal, z, lat0, lon0, az, beta,
                                           flat_shear, (lon0, lat0, p0), time_index,
                                           shares)
    has_value = ~np.isnan(value)
    numerator = np.einsum("mhz,h,mz->m", np.where(has_value, value, 0.0), wh, wz)
    valid_fraction = np.einsum("mhz,h,mz->m", has_value, wh, wz)
    on_fraction = np.einsum("mhz,h,mz->m", on_grid, wh, wz)
    del value, has_value, on_grid
    with np.errstate(invalid="ignore", divide="ignore"):
        temperature = np.where(valid_fraction > 0, numerator / valid_fraction,
                               np.nan)
    return _centre_rule(field, lon0, lat0, p0, time_index, block, temperature,
                        on_fraction, valid_fraction)


def _slanted_nodes(field, horizontal, z, lat0, lon0, az, beta, flat_shear, centres,
                   time_index, shares):
    """The field at the slanted nodes of m footprints: horizontal nodes
    ``horizontal`` = (x, wh, y), at each altitude ``z`` (km) moved along the line
    of sight. Returns ``(value, on_grid, block)``, (m, nh, nz) arrays and the
    model block read, which also covers ``centres`` (lon, lat, pressure). The
    horizontal stencil of the nodes is computed once, for the block and the
    values."""
    x, wh, y = horizontal
    m, nz = lat0.size, z.size
    shift = nadir.slant_offset(z[None, :], beta[:, None], flat=flat_shear)  # (m, nz)
    lat, lon = place_nodes(lat0[:, None, None, None], lon0[:, None, None, None],
                           az[:, None, None, None],
                           x[None, :, None, None] - shift[:, None, None, :],
                           y[None, None, :, None])
    del shift
    pressure = np.asarray(height_to_pressure(z), dtype=np.float64)
    stencil = field.layer_stencil(lon, lat)
    block = _get_block(field, [(lon, lat, pressure), centres], time_index, shares,
                       stencils=[stencil, None])
    value, on_grid = field.evaluate_layers(lon, lat, pressure, time_index, block,
                                           stencil=stencil)
    return value.reshape(m, wh.size, nz), on_grid.reshape(m, wh.size, nz), block


# supporting functions: stencils and sums, shared with weights.py


def node_stencils(field, template, lat0, lon0, p0, az):
    """Stencils of every node of the blobs of m measurements (fixed levels): a
    dict with ``cols`` (m, nh, 4), ``wb`` (m, nh, 4), ``on_h`` (m, nh) for the
    nh = nx ny horizontal nodes (index ix * ny + iy) and ``levs`` (m, nz, 2),
    ``wl`` (m, nz, 2), ``on_v`` (m, nz) for the nz vertical nodes."""
    lat, lon, pressure = _nodes(template, lat0, lon0, p0, az)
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
    n_levs = field.vertical.n_levels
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
