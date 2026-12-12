"""Operations on sets of profiles as dicts of [profiles x levels (x ...)]
arrays (or DataFrames, one row per profile), used inside the loaders.
``skip``: variable names to leave untouched. ``OUTPUT_NAMES``: MATLAB names
and their profile-format names. Ports of steps of ``get_limbsounders``,
``cat_struct`` and ``reduce_struct``.

>>> import numpy as np
>>> from atmosgw.curate.profiles import interpolate_profiles
>>> alt = np.array([[10.0, 12.0, 14.0, 16.0]])
>>> interpolate_profiles(alt, 2 * alt, np.array([11.0, 15.0]), "linear", None)
array([[22., 30.]])
"""

import numpy as np
import pandas as pd

from atmosgw.curate.data import states
from atmosgw.curate.matlab_compat import interp1

# MATLAB variable names (used inside) -> names in the profile format
OUTPUT_NAMES = {
    "Lat": "latitude", "Lon": "longitude", "Time": "time", "Temp": "temperature",
    "Pres": "pressure", "Alt": "altitude", "Temp_Residual": "temperature_residual",
    "Temp_PW": "temperature_pw", "SourceProf": "source_profile",
    "SourceFile": "source_file", "OriginalFiles": "original_files", "dx": "dx",
    "HLOS": "hlos_wind", "HLOSErr": "hlos_wind_uncertainty",
    "TempErr": "temperature_uncertainty",
    "LOSAz": "line_of_sight_azimuth", "YawMode": "yaw_mode",
    "AltSource": "altitude_source",
}


def concat_profiles(days, names, consume=False):
    """Stack the days' (list of dicts) variables ``names`` along profiles, padded
    with NaN in the other dimensions, as float64 (MATLAB ``cat_struct``); no days
    gives 0 x 0 arrays. consume=True removes each variable from the days once
    stacked, to free memory.
    """
    out = {}
    for name in names:
        parts = [day[name] for day in days]
        if not parts:
            out[name] = np.empty((0, 0))
        elif any(isinstance(p, pd.DataFrame) for p in parts):
            out[name] = pd.concat(parts, ignore_index=True)
        else:
            out[name] = _concat_padded([np.asarray(p) for p in parts])
        if consume:
            del parts
            for day in days:
                day.pop(name, None)
    return out


def select_profiles(data, keep, skip=()):
    """Keep only the chosen profiles (index array or boolean mask)."""
    out = {}
    for name, value in data.items():
        if name in skip:
            out[name] = value
        elif isinstance(value, pd.DataFrame):
            out[name] = value.iloc[np.asarray(keep)].reset_index(drop=True)
        else:
            out[name] = np.asarray(value)[keep]
    return out


def interpolation_plan(alt, new_alt):
    """The height-only part of interpolate_profiles (piecewise methods), to reuse
    for every variable on the same heights: a list of (rows, plan) chunks.
    """
    alt = np.asarray(alt, dtype=float)
    new_alt = np.asarray(new_alt, dtype=float).ravel()
    rows = max(1, int(_CHUNK_ELEMENTS // max(1, alt.shape[1] * new_alt.size)))
    return [(slice(start, start + rows), _plan_rows(alt[start:start + rows], new_alt))
            for start in range(0, alt.shape[0], rows)]


def interpolate_profiles(alt, values, new_alt, method="linear", extrap=None,
                         plan=None):
    """Interpolate each profile (and trailing slice) of values from its heights
    alt (km, [profiles x levels]) to new_alt (1-D) with ``matlab_compat.interp1``.
    Uses finite heights only, the first of repeats; a profile with fewer than
    three is all NaN. extrap=None: MATLAB's default for the method. plan:
    ``interpolation_plan(alt, new_alt)``, to save recomputing it.
    """
    alt = np.asarray(alt, dtype=float)
    values = np.asarray(values)
    new_alt = np.asarray(new_alt, dtype=float).ravel()
    if values.ndim > 3:
        raise NotImplementedError("Variables with more than 3 dimensions.")
    n_slices = int(np.prod(values.shape[2:]))  # 1 for 2-D (also when empty)
    as_3d = values.reshape(values.shape[0], values.shape[1], n_slices)
    if method.lower() in _PIECEWISE:
        # all profiles at once; the same arithmetic as interp1, so bit-identical.
        # Levels of values beyond those of alt have no height and are never used
        # (as in the per-profile version and MATLAB; e.g. ALOMAR, Q7)
        levels = as_3d[:, : alt.shape[1]].astype(float)
        out = np.full((values.shape[0], new_alt.size, n_slices), np.nan)
        if plan is None:
            plan = interpolation_plan(alt, new_alt)
        for part, chunk in plan:
            out[part] = _apply_rows(chunk, levels[part], method.lower(), bool(extrap))
    else:
        out = _interpolate_each(alt, as_3d, new_alt, method, extrap)
    return out.reshape((values.shape[0], new_alt.size) + values.shape[2:])


def interpolate_uncertainty(alt, sigma, new_alt, extrap=None, plan=None):
    """1-sigma uncertainties [profiles x levels] on new_alt for independent errors
    of linearly interpolated values: sqrt((1-t)^2 s0^2 + t^2 s1^2) (exact for
    linear interpolation; grid_limb_sounders drops it for pchip, spline, makima)."""
    alt = np.asarray(alt, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    new_alt = np.asarray(new_alt, dtype=float).ravel()
    n_slices = int(np.prod(sigma.shape[2:]))  # (not -1: fails when empty)
    as_3d = sigma.reshape(sigma.shape[0], sigma.shape[1], n_slices)
    levels = as_3d[:, : alt.shape[1]]
    out = np.full((sigma.shape[0], new_alt.size, as_3d.shape[2]), np.nan)
    if plan is None:
        plan = interpolation_plan(alt, new_alt)
    for part, chunk in plan:
        out[part] = _apply_rows(chunk, levels[part], "uncertainty", bool(extrap))
    return out.reshape((sigma.shape[0], new_alt.size) + sigma.shape[2:])


def clip_to_height_range(data, alt, height_range, skip=(), copy=True):
    """NaN where alt is outside height_range (every variable shaped like alt),
    then drop levels with no finite in-range height. copy=False changes float
    arrays in place (halves memory).
    """
    alt = np.asarray(alt)
    bad = (alt < min(height_range)) | (alt > max(height_range))
    levels = np.flatnonzero(np.any(np.isfinite(alt) & ~bad, axis=0))
    all_levels = levels.size == bad.shape[1]
    out = {}
    for name, value in data.items():
        if name in skip or isinstance(value, pd.DataFrame):
            out[name] = value
            continue
        value = np.asarray(value)
        if value.shape[:2] == bad.shape:
            value = _set_nan(value, bad, copy)
        out[name] = value if all_levels and not copy else value[:, levels]
    return out


def mask_points(data, mask, skip=(), copy=True):
    """Set masked [profiles x levels] points to NaN in every variable; a 2-D
    variable of another shape via MATLAB linear indices. copy as
    clip_to_height_range.
    """
    mask = np.asarray(mask, dtype=bool)
    out = {}
    for name, value in data.items():
        if name in skip or isinstance(value, pd.DataFrame):
            out[name] = value
            continue
        value = np.asarray(value)
        if value.shape[:2] == mask.shape and (value.ndim > 2 or not copy):
            # (2-D of the mask's shape: the same points as the linear indices)
            out[name] = _set_nan(value, mask, copy)
        else:
            out[name] = _set_nan_linear(value, mask)
    return out


def profiles_in_box(lat, lon, lat_range, lon_range):
    """True for profiles with at least one level inside the box (``in_box``);
    profiles with no finite position are never kept (Q12).
    """
    return np.any(in_box(lat, lon, lat_range, lon_range), axis=1)


def in_box(lat, lon, lat_range, lon_range):
    """True where (lat, lon) are finite and inside the box. lat_range in either
    order; lon_range (west, east): west > east crosses the dateline, e.g.
    (170, -170). Longitudes -180 to 180 (or 0 to 360).
    """
    lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
    west, east = (float(x) for x in lon_range)
    lon = np.where(lon > 180, lon - 360, lon)
    with np.errstate(invalid="ignore"):
        inside_lat = (lat >= min(lat_range)) & (lat <= max(lat_range))
        if west <= east:
            inside_lon = (lon >= west) & (lon <= east)
        else:
            inside_lon = (lon >= west) | (lon <= east)
    return inside_lat & inside_lon & np.isfinite(lat) & np.isfinite(lon)


def state_flags(value, lat_shape, masks):
    """The state flag of one data variable (shape of value): the states of masks
    ({state name: [profiles x levels] bool}, repeated over further dimensions);
    then at every other NaN, ``missing`` between the profile's first and last
    value along level, ``no_observation`` outside.
    """
    def over_value(x):  # [profiles x levels] -> shape of value
        return np.broadcast_to(x.reshape(x.shape + (1,) * (value.ndim - 2)),
                               value.shape)

    flag = states.new_flags(lat_shape)
    for name, mask in masks.items():
        if np.shape(mask) != tuple(lat_shape):  # (a bug, not a data problem)
            raise ValueError(f"state mask {name} has shape {np.shape(mask)}, "
                             f"not that of the data {tuple(lat_shape)}")
        if states.state(name).no_value:
            states.set_state(flag, mask, name)
    flag = over_value(flag).copy()
    # qualified states (e.g. extrapolated) only where there is a value
    for name, mask in masks.items():
        if not states.state(name).no_value:
            states.set_state(flag, over_value(mask) & np.isfinite(value), name)
    # other NaN: missing inside the profile's measured coverage (between its
    # first and last value along level), no_observation outside it
    # (points removed as bad count as measured)
    removed = np.zeros(flag.shape, dtype=bool)
    for state in states.STATES:
        if state.group == "removed as bad":
            removed |= states.has_state(flag, state.name)
    unexplained = np.isnan(value) & ~states.no_value_mask(flag)
    states.set_state(flag, unexplained & _inside_coverage(np.isfinite(value) | removed),
                     "missing")
    states.set_state(flag, unexplained & ~states.has_state(flag, "missing"),
                     "no_observation")
    return flag


# supporting functions


def _inside_coverage(measured):
    """True strictly between each profile's first and last measured point along
    axis 1, per further dimension.
    """
    finite = np.asarray(measured, dtype=bool)
    value = finite
    if value.ndim < 2 or value.shape[1] == 0:
        return np.zeros(value.shape, dtype=bool)
    n_lev = value.shape[1]
    level = np.arange(n_lev).reshape((1, n_lev) + (1,) * (value.ndim - 2))
    first = np.argmax(finite, axis=1, keepdims=True)
    last = n_lev - 1 - np.argmax(finite[:, ::-1], axis=1, keepdims=True)
    has = finite.any(axis=1, keepdims=True)
    return has & (level > first) & (level < last)


def _concat_padded(parts):
    """cat_struct along dimension 1: pad with NaN, convert to float64, stack."""
    if any(p.dtype == object or p.dtype.kind in "US" for p in parts):
        return np.concatenate([np.atleast_2d(p) for p in parts], axis=0)
    parts = [np.atleast_2d(p) for p in parts]
    ndim = max(p.ndim for p in parts)
    parts = [p.reshape(p.shape + (1,) * (ndim - p.ndim)) for p in parts]
    other = [max(p.shape[d] for p in parts) for d in range(1, ndim)]
    # filled in place (no padded copy of each part): the same values as padding
    # each part and concatenating
    out = np.full((sum(p.shape[0] for p in parts), *other), np.nan)
    start = 0
    for p in parts:
        out[(slice(start, start + p.shape[0]),)
            + tuple(slice(0, s) for s in p.shape[1:])] = p
        start += p.shape[0]
    return out


_PIECEWISE = ("linear", "nearest", "next", "previous")
_CHUNK_ELEMENTS = 2e7  # profiles x levels x heights per chunk (bounds memory)


def _interpolate_each(alt, values, new_alt, method, extrap):
    """Profile by profile with matlab_compat.interp1 (all methods)."""
    out = np.full((values.shape[0], new_alt.size, values.shape[2]), np.nan)
    for i in range(values.shape[0]):
        good = _usable_levels(alt[i])
        if good.size > 2:
            for k in range(values.shape[2]):
                v = values[i, good, k]
                if method.lower() in ("pchip", "spline", "makima") and np.sum(
                        np.isfinite(v)) < 2:
                    continue  # (these drop NaN samples: fewer than 2 left, NaN)
                out[i, :, k] = interp1(alt[i, good], v, new_alt, method, extrap)
    return out


def _plan_rows(alt, q):
    """Height-only part of linear, nearest, next or previous interpolation of all
    profiles at once, with the arithmetic of matlab_compat.interp1 (identical
    results). alt [profiles x levels], q 1-D.
    """
    n_prof, n_lev = alt.shape
    if n_prof == 0 or n_lev < 3 or q.size == 0:  # (fewer than 3 levels: NaN)
        return {"empty": True, "shape": (n_prof, q.size)}

    # usable levels (finite heights, first of any repeats), sorted by height
    # and moved to the front of each row; n of them in each profile
    order = np.argsort(alt, axis=1, kind="stable")  # NaN last; repeats in order
    x = np.take_along_axis(alt, order, axis=1)
    usable = np.isfinite(x)
    usable[:, 1:] &= x[:, 1:] != x[:, :-1]
    front = np.argsort(~usable, axis=1, kind="stable")
    x = np.take_along_axis(x, front, axis=1)
    n = usable.sum(axis=1)
    x = np.where(np.arange(n_lev) < n[:, None], x, np.inf)
    m = np.maximum(n, 2)[:, None]  # rows with fewer than 3 are set to NaN below

    # interval j holds x[j] <= q < x[j+1]; the last sample goes in the last one
    qq = np.broadcast_to(q, (n_prof, q.size))
    j = (x[:, :, None] <= q[None, None, :]).sum(axis=1) - 1
    j = np.clip(j, 0, m - 2)
    x0 = np.take_along_axis(x, j, axis=1)
    x1 = np.take_along_axis(x, j + 1, axis=1)
    below = qq < x[:, :1]
    above = qq > np.take_along_axis(x, m - 1, axis=1)
    enough = (n > 2)[:, None]
    return {"empty": False, "order": order, "front": front, "qq": qq, "j": j,
            "x0": x0, "x1": x1, "m": m, "below": below, "above": above,
            "enough": enough}


def _apply_rows(plan, values, method, extrapolate):
    """Interpolate values [profiles x levels x slices] with a _plan_rows plan."""
    if plan["empty"]:
        return np.full(plan["shape"] + (values.shape[2],), np.nan)
    order, front, qq, j = plan["order"], plan["front"], plan["qq"], plan["j"]
    x0, x1, m = plan["x0"], plan["x1"], plan["m"]
    below, above, enough = plan["below"], plan["above"], plan["enough"]
    n_slices = values.shape[2]
    v = np.take_along_axis(values, order[:, :, None], axis=1)
    v = np.take_along_axis(v, front[:, :, None], axis=1)
    out = np.full((values.shape[0], qq.shape[1], n_slices), np.nan)

    with np.errstate(invalid="ignore", divide="ignore"):
        for k in range(n_slices):
            vk = v[:, :, k]
            v0 = np.take_along_axis(vk, j, axis=1)
            v1 = np.take_along_axis(vk, j + 1, axis=1)
            first, last = vk[:, :1], np.take_along_axis(vk, m - 1, axis=1)
            if method == "linear":
                t = (qq - x0) / (x1 - x0)
                r = (1 - t) * v0 + t * v1
                r = np.where(v0 == v1, v0, r)
                r = np.where(qq == x0, v0, np.where(qq == x1, v1, r))
            elif method == "uncertainty":
                # (independent errors: sigma^2 = (1-t)^2 s0^2 + t^2 s1^2)
                t = (qq - x0) / (x1 - x0)
                r = np.sqrt((1 - t) ** 2 * v0 ** 2 + t ** 2 * v1 ** 2)
                r = np.where(qq == x0, v0, np.where(qq == x1, v1, r))
            elif method == "nearest":
                r = np.where(qq - x0 < x1 - qq, v0, v1)
                r = np.where(below, first, np.where(above, last, r))
            elif method == "next":
                r = np.where(qq == x0, v0, v1)
                r = np.where(below, first, np.where(above, np.nan, r))
            else:  # previous
                r = np.where(qq == x1, v1, v0)
                r = np.where(below, np.nan, np.where(above, last, r))
            if not extrapolate:
                r = np.where(below | above, np.nan, r)
            r = np.where(np.isnan(qq) | ~enough, np.nan, r)
            out[:, :, k] = r
    return out


def _usable_levels(alt_row):
    """Indices of finite heights, first of any repeats, in index order."""
    _, first = np.unique(alt_row, return_index=True)
    return np.intersect1d(np.flatnonzero(np.isfinite(alt_row)), first)


def _set_nan(value, mask, copy=True):
    """NaN where a [profiles x levels] mask is set, on every trailing slice;
    copy=False works in place on float arrays.
    """
    if value.dtype.kind != "f":
        value = value.astype(float, copy=True)
    elif copy or not value.flags.writeable:
        value = value.copy()
    value[mask] = np.nan
    return value


def _set_nan_linear(value, mask):
    """MATLAB F(find(mask)) = NaN: linear (column-major) indices of the mask."""
    value = value.astype(float, copy=True) if value.dtype.kind != "f" else value.copy()
    index = np.flatnonzero(mask.ravel(order="F"))
    if index.size and index.max() >= value.size:
        raise ValueError("Mask is larger than the variable it is applied to.")
    flat = value.reshape(-1, order="F")
    flat[index] = np.nan
    return flat.reshape(value.shape, order="F")
