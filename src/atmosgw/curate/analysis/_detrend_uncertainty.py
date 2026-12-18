"""Exact propagation of per-point uncertainties through ``detrend``.

Every detrend step is linear in the data once the pattern of NaN is fixed, so
the chain is a matrix M along the fit dimension of each row: perturbation =
M x. For independent input errors, var(perturbation_i) = sum_k M_ik^2 s_k^2
(and the same with the background's matrix). M is found by running the same
step code on unit impulses (one per level, with the row's NaN), so it is
exact for every preset and for chains whose steps all work along one
dimension. Chains mixing dimensions (e.g. a 2-D smooth then a cross-track
polynomial) are not propagated (their errors would need a full covariance).
"""

import importlib

import numpy as np

from atmosgw.curate.analysis.smooth import smooth_array

# impulse values handled at once (memory: a few copies of this many float64)
_CHUNK_VALUES = 4.0e6


def propagate(ds, dims, chain, current_start, sigma, skip_nan):
    """(perturbation sd, background sd, None) or (None, None, reason).

    ds: the Dataset given to detrend; dims: of the variable; chain: as
    detrend's; current_start: the values the chain starts from (their NaN fix
    the operator); sigma: 1-sigma uncertainty of those values (same shape).
    """
    # (the module: the package name "detrend" is the function)
    d = importlib.import_module("atmosgw.curate.analysis.detrend")

    operators = []
    for name, options in chain:
        if name in ("ern18", "hindley23", "pwgrid"):
            return None, None, (f"step {name!r} fits across profiles (planetary "
                                "waves)")
        op = _operator(d, ds, dims, name, options, skip_nan)
        if op is None:
            return None, None, (f"step {name!r} works along several dimensions "
                                "at once")
        operators.append(op)
    used = {dim for dim, _, _ in operators if dim is not None}
    if len(used) > 1:
        return None, None, ("the steps work along different dimensions "
                            f"({', '.join(sorted(used))})")
    dim = used.pop() if used else ("level" if "level" in dims else dims[-1])
    axis = dims.index(dim)

    def rows_of(values):
        moved = np.moveaxis(np.asarray(values, dtype=np.float64), axis, -1)
        return moved.reshape(-1, moved.shape[-1]), moved.shape

    values, shape = rows_of(current_start)
    heights = (rows_of(d._heights(ds, dims))[0] if "altitude" in ds
               else np.zeros_like(values))
    s = rows_of(sigma)[0]
    present = np.isfinite(values)
    with np.errstate(invalid="ignore"):
        s2 = np.where(present, s * s, 0.0)  # (NaN where a value has no sd)
    n_rows, n = values.shape
    # the operator depends only on a row's NaN and heights: one per pattern
    key = np.concatenate([present, np.nan_to_num(heights, nan=-1e30)], axis=1)
    patterns, first, which = np.unique(key, axis=0, return_index=True,
                                       return_inverse=True)
    which = which.ravel()
    by_pattern = np.split(np.argsort(which, kind="stable"),
                          np.cumsum(np.bincount(which, minlength=first.size))[:-1])
    var_p = np.full(values.shape, np.nan)
    var_b = np.full(values.shape, np.nan)
    eye = np.eye(n)
    chunk = max(1, int(_CHUNK_VALUES // max(1, n * n)))
    for begin in range(0, first.size, chunk):
        rows = first[begin:begin + chunk]
        r = rows.size
        # probes[pattern, k, :]: unit impulse at point k, NaN where the row is NaN
        probe = np.where(present[rows][:, None, :], eye[None, :, :],
                         np.nan).reshape(r * n, n)
        height = np.repeat(heights[rows], n, axis=0)
        back = np.zeros_like(probe)
        for _, highpass, fit_rows in operators:
            fit = fit_rows(probe, height)
            if highpass:
                probe, back = probe - fit, back + fit
            else:
                probe = fit
        probe, back = probe.reshape(r, n, n), back.reshape(r, n, n)
        for j in range(r):
            members = by_pattern[begin + j]
            var_p[members] = _variance(probe[j], s2[members])
            var_b[members] = _variance(back[j], s2[members])

    def back_to_shape(rows):
        return np.moveaxis(np.sqrt(rows).reshape(shape), -1, axis)

    return back_to_shape(var_p), back_to_shape(var_b), None


def _variance(response, s2):
    """[rows x points]: sum_k response[k, i]^2 s2[row, k]. A zero weight ignores
    its s2 (absent points); a NaN s2 with weight gives NaN; NaN responses (no
    output there) count as zero weight."""
    weight = np.nan_to_num(response * response)
    missing = np.isnan(s2)
    out = np.where(missing, 0.0, s2) @ weight
    if missing.any():
        out[(missing.astype(float) @ (weight > 0)) > 0] = np.nan
    return out


def _operator(d, ds, dims, name, o, skip_nan):
    """(dimension or None, highpass, fit_rows(values, heights)) of one step, with
    values and heights [rows x points along the dimension]; None if the step
    works along more than one dimension."""
    row_dims = ("row", "level")
    if name == "zink01":
        return ("level", True,
                lambda v, h: d._butterworth_step(h, v, row_dims, o, skip_nan)[0])
    highpass = o["filter"] == "highpass"
    kind = d._window_kind(o["window"])
    order = int(o["order"])
    if kind == "dict":
        size = {dim: d._points(ds, dims, dim, w) for dim, w in o["window"].items()}
        active = [dim for dim, points in size.items() if points > 1]
        if len(active) > 1:
            return None
        if not active:  # (nothing smoothed: the input itself)
            return None, highpass, lambda v, h: v.copy()
        dim = active[0]
        return dim, highpass, _smoother(ds, dim, size[dim], o["kernel"], o["sigma"],
                                         skip_nan)
    dim = o["dim"] or d._default_dim(ds)
    if kind == "all":
        options = {"order": order, "dim": dim, "abscissa": "index",
                   "min_points": o["min_points"]}
        return (dim, highpass, lambda v, h: d._polynomial_step(
            None, v, ("row", dim), options, skip_nan)[0])
    if kind == "sliding" and order == 0:
        points = d._points(ds, dims, dim, o["window"])
        return dim, highpass, _smoother(ds, dim, points, o["kernel"], o["sigma"],
                                         skip_nan)
    if kind == "sliding":
        options = {"order": order, "length_km": float(o["window"]),
                   "min_points": o["min_points"]}
        return ("level", highpass,
                lambda v, h: d._savgol_step(h, v, row_dims, options, skip_nan)[0])
    bands = d._bands(o["window"])
    return ("level", highpass, lambda v, h: d._bands_step(
        h, v, row_dims, order, bands, skip_nan, o["min_points"])[0])


def _smoother(ds, dim, points, kernel, sigma, skip_nan):
    """fit_rows of an order-0 sliding window along dim (within each along-track
    segment of a swath, as detrend's smoothing)."""
    sigma = [float(sigma), float(sigma)]
    segments = None
    if dim == "along_track" and "segment" in ds and points > 1:
        segments = np.asarray(ds["segment"].values)

    def fit_rows(v, h):
        if segments is None:
            return smooth_array(v, [1, points], kernel, sigma, skip_nan)
        out = np.full(v.shape, np.nan)
        for value in np.unique(segments):
            cols = np.flatnonzero(segments == value)
            out[:, cols] = smooth_array(v[:, cols], [1, points], kernel, sigma,
                                        skip_nan)
        return out

    return fit_rows
