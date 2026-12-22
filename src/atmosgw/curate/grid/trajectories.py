"""Grid radiosonde ascents onto regular heights, as profiles.

``grid_trajectories(ds, dz_km=0.05, height_range=None)`` -> Dataset in the
profile format, one profile per flight, ready for ``detrend``. ``ds``: native
radiosonde trajectories (``load_trajectories``). It currently takes
radiosondes only: aircraft and balloon trajectories go as loaded to
``analyse_waves`` with "trajectory_wavelet", which does its own gridding.
"""

import json

import numpy as np
import xarray as xr

from atmosgw.curate.data import states
from atmosgw.curate.data.convert import _pressure, is_radiosondes
from atmosgw.curate.data.formats import FORMATS, WIND_NAMES
from atmosgw.curate.grid._common import (
    check_native,
    gridding_attr,
    increasing,
    native_record,
)

_NAME = "grid_trajectories"
_GEOLOCATION = ("latitude", "longitude", "time", "altitude")  # of a trajectory

DZ_KM = 0.05  # km: default radiosonde grid spacing (see grid_trajectories)
_RANGE_TOLERANCE = 1e-9  # in grid steps: a given height_range end on a multiple
_REMOVED_BITS = states.FLAG_DTYPE(sum(s.bit for s in states.STATES
                                      if s.group == "removed as bad"))
_QUALIFIED_BITS = states.FLAG_DTYPE(sum(s.bit for s in states.STATES
                                        if not s.no_value))


def grid_trajectories(ds, dz_km=DZ_KM, height_range=None):
    """
    Radiosonde ascents on one regular height grid, as a Dataset in the profile
    format: one profile per flight.

    ds : xarray.Dataset
        Native "trajectory" Dataset of radiosondes (``instrument`` ending in
        "sondes", or "SondeHub"), as ``load_trajectories`` returns it.
        Aircraft and balloons raise ValueError: they go as loaded to
        ``analyse_waves(ds, "trajectory_wavelet")``, which does its own
        gridding. Temperature is required (ValueError otherwise).
    dz_km : float, default 0.05
        Level spacing, km (the radiosonde spacing of Moffat-Griffin et al.).
    height_range : (low, high) km or None
        The levels k * dz_km inside it (ends to 1e-9 of a step); None: from
        the lowest to the highest level inside some ascent.

    Returns the profile format; ``converted_from`` is "trajectory".
    ``pressure`` is the input's own, else estimated from altitude with the
    US Standard Atmosphere [C-R1] (``origin`` "derived", ``derived`` state).
    ``source_profile`` is ``not_provided``; absent variables keep the input's
    ``availability`` reason. ``additional_vars`` and uncertainties are not
    carried.

    Only the ascent is kept (samples above every earlier valid altitude, so
    the descent and dips are dropped); a flight with fewer than two such
    samples has no values. Linear in height (longitude unwrapped across the
    dateline), pressure linear in log p ([C-R3]); no extrapolation beyond
    the ascent and no bridging of a NaN sample; levels bridged across
    samples with no height are ``filled``. Linear interpolation of 1-s
    samples (about 10 m apart) onto a 50 m grid aliases finer structure
    rather than averaging it. A ``gridding`` record is written (no hash
    check and no ``like=``), so ``detrend`` accepts the result.

    >>> sondes = grid_trajectories(load_trajectories("2010-01-15",
    ...                                              "DWDsondes"))  # doctest: +SKIP
    """
    check_native(ds, "trajectory", _NAME)
    if not is_radiosondes(ds):
        raise ValueError(
            f"{_NAME} currently takes radiosondes only; instrument "
            f"{str(ds.attrs.get('instrument', ''))!r} is not a radiosonde "
            "dataset. Aircraft and balloon trajectories go as loaded to "
            "analyse_waves(ds, \"trajectory_wavelet\"), which does its own "
            "gridding.")
    if "temperature" not in ds:
        raise ValueError(f"{_NAME} needs temperature (the profile format "
                         "requires it).")
    dz_km, height_range = _check_grid_options(dz_km, height_range)
    alt = np.asarray(ds["altitude"].values, dtype=np.float64)
    keep = increasing(alt)  # (the ascent)
    grid = _height_grid(alt, keep, dz_km, height_range)
    lower, upper, weight, inside = _interpolation_plan(alt, keep, grid)
    at_lower, at_upper = weight == 0, weight == 1  # (as sample.engine.blend_linear)
    n_prof, n_lev = alt.shape[0], grid.size
    pl = ("profile", "level")

    def take(values, index):  # (flight, sample) -> (profile, level)
        values = np.asarray(values)
        if values.shape[1] == 0:
            return np.zeros(index.shape, dtype=values.dtype)
        return np.take_along_axis(values, index, axis=1)

    # levels interpolated across samples with no height (NaN): filled
    no_height = np.cumsum(np.isnan(alt), axis=1)
    bridged = (inside & ~at_lower & ~at_upper
               & (take(no_height, np.maximum(upper - 1, lower))
                  > take(no_height, lower)))

    def interpolate(values):  # linear in height; NaN outside the ascent's range
        values = np.asarray(values, dtype=np.float64)
        a, b = take(values, lower), take(values, upper)
        out = a + weight * (b - a)  # (NaN if either neighbour is NaN)
        # a level on a sample takes that sample only (its neighbour may be NaN)
        out = np.where(at_lower, a, np.where(at_upper, b, out))
        out[~inside] = np.nan
        return out

    def grid_flag(name, value):
        source = ds[f"{name}_flag"].values
        a, b = take(source, lower), take(source, upper)
        carried = np.where(at_lower, a, np.where(at_upper, b, a | b))
        carried = np.where(inside, carried, 0)
        flag = _grid_flags(value, carried.astype(states.FLAG_DTYPE))
        return states.set_state(flag, bridged & np.isfinite(value), "filled")

    how = (f"linearly interpolated in height{{}} from the ascent's samples to a "
           f"regular {dz_km:g} km grid by grid_trajectories (no averaging)")

    def noted(attrs, extra=""):  # the variable's attributes, with the note added
        attrs = dict(attrs)
        prior = attrs.get("comment")
        text = how.format(extra)
        attrs["comment"] = f"{prior}; {text}" if prior else text
        return attrs

    altitude = np.broadcast_to(grid, (n_prof, n_lev)).astype(np.float64)
    # longitude: unwrapped along each ascent where it crosses the dateline,
    # interpolated, and wrapped back to [-180, 180]
    lon = np.array(ds["longitude"].values, dtype=np.float64)
    for k in range(n_prof):
        valid = keep[k] & np.isfinite(lon[k])
        if valid.sum() > 1 and np.any(np.abs(np.diff(lon[k, valid])) > 180):
            lon[k, valid] = np.unwrap(lon[k, valid], period=360.0)
    out = {
        "latitude": (pl, interpolate(ds["latitude"].values),
                     noted(ds["latitude"].attrs)),
        "longitude": (pl, _wrap_to_180(interpolate(lon)),
                      noted(ds["longitude"].attrs)),
        "time": (pl, _interpolate_time(ds, interpolate, (n_prof, n_lev)),
                 noted(ds["time"].attrs)),
        "altitude": (pl, altitude, ds["altitude"].attrs),
    }
    data_names = [n for n in ("temperature", "pressure") + WIND_NAMES
                  if n in ds and f"{n}_flag" in ds]
    gridded = {}
    for name in data_names:
        dtype = ds[name].dtype
        if name == "pressure":  # in log(pressure), as the limb loader (Q6, [C-R3])
            with np.errstate(invalid="ignore", divide="ignore"):
                log_p = np.log(np.where(ds[name].values > 0, ds[name].values, np.nan))
            value = np.exp(interpolate(log_p))
            attrs = noted(ds[name].attrs, " (pressure: in log(pressure))")
        else:
            value = interpolate(ds[name].values)
            attrs = noted(ds[name].attrs)
        gridded[name] = value.astype(dtype)
        gridded[f"{name}_flag"] = grid_flag(name, value)
        out[name] = (pl, gridded[name], attrs)
        out[f"{name}_flag"] = (pl, gridded[f"{name}_flag"], states.flag_attrs())
    if "pressure" not in gridded:  # (estimated from the grid's heights)
        pressure, pressure_flag, pressure_attrs = _pressure(
            ds, altitude, ds["temperature"].dtype, lambda name: gridded[name],
            by="grid_trajectories")
        out["pressure"] = (pl, pressure, pressure_attrs)
        out["pressure_flag"] = (pl, pressure_flag, states.flag_attrs())
        data_names.insert(1, "pressure")
    for name in ds.variables:  # per flight -> per profile (not source_file)
        if ds[name].dims == ("flight",) and name != "source_file":
            out[name] = (("profile",), ds[name].values.copy(), ds[name].attrs)
    if "source_file" in ds:  # (flight,) -> (profile, level)
        out["source_file"] = (pl, np.repeat(ds["source_file"].values[:, None], n_lev,
                                            axis=1), ds["source_file"].attrs)
    result = xr.Dataset(out)
    files = {name: ("file", ds[name].values.copy(), ds[name].attrs)
             for name in ("original_files", "original_file_version") if name in ds}
    if files:
        result = result.assign_coords(files)

    # absent tracked variables keep the trajectory's reason where it has one;
    # source_profile has no meaning for a flight (flight_id and source_file
    # identify it); uncertainties as the trajectory lists them
    traj_availability = states.parse_availability(ds.attrs.get("availability", ""))
    tracked = [n for n, s in FORMATS["profile"]["variables"].items()
               if s.get("tracked") and n not in result]
    availability = {n: traj_availability.get(n, "not_requested") for n in tracked}
    if "source_profile" in availability:
        availability["source_profile"] = "not_provided"
    for name in data_names:
        uncertainty = f"{name}_uncertainty"
        if uncertainty not in result:
            availability[uncertainty] = traj_availability.get(uncertainty,
                                                              "not_provided")
    result.attrs = dict(ds.attrs)
    result.attrs.update({
        "format": "profile", "format_version": FORMATS["profile"]["version"],
        "converted_from": "trajectory",
        "conversion": json.dumps({
            "dz_km": dz_km,
            "height_range": None if height_range is None else list(height_range),
            "levels": int(n_lev),
            "lowest_km": float(grid[0]) if n_lev else None,
            "highest_km": float(grid[-1]) if n_lev else None,
            "ascent": "samples above every earlier altitude (to the highest)",
            "interpolation": "linear in height; pressure linear in log(pressure); "
                             "no extrapolation; not across a missing sample; "
                             "a level on a sample takes that sample"}),
        # (the profiles are on a regular height grid: detrend takes them)
        "gridding": gridding_attr(_NAME, {"dz_km": dz_km, "height_range": height_range},
                                  native_record(ds, _GEOLOCATION)),
        "availability": states.format_availability(availability),
        "state_counts": states.counts_text(
            {n: result[f"{n}_flag"].values for n in data_names}),
    })
    return result


def _check_grid_options(dz_km, height_range):
    """(dz_km, height_range) as floats, checked."""
    try:
        dz_km = float(dz_km)
    except (TypeError, ValueError):
        raise ValueError(f"dz_km must be a number (km), not {dz_km!r}.") from None
    if not np.isfinite(dz_km) or dz_km <= 0:
        raise ValueError(f"dz_km must be a positive number of km, not {dz_km!r}.")
    if height_range is None:
        return dz_km, None
    try:
        low, high = (float(h) for h in height_range)
    except (TypeError, ValueError):
        raise ValueError("height_range must be (low, high) in km.") from None
    if not (np.isfinite(low) and np.isfinite(high) and low < high):
        raise ValueError(f"height_range must be (low, high) in km with low < high, "
                         f"not {height_range!r}.")
    return dz_km, (low, high)


def _height_grid(alt, keep, dz_km, height_range):
    """Levels k * dz_km (km, ascending, integer k), as ``grid_trajectories``."""
    if height_range is not None:
        k_low = int(np.ceil(height_range[0] / dz_km - _RANGE_TOLERANCE))
        k_high = int(np.floor(height_range[1] / dz_km + _RANGE_TOLERANCE))
        return np.arange(k_low, k_high + 1) * dz_km
    usable = keep.sum(axis=1) > 1  # (two samples are needed to interpolate)
    if not usable.any():
        return np.zeros(0)
    ascents = np.where(keep, alt, np.nan)[usable]
    low, high = np.nanmin(ascents), np.nanmax(ascents)
    k_low, k_high = int(np.ceil(low / dz_km)), int(np.floor(high / dz_km))
    # (the product k * dz_km, not the quotient, must lie inside the ascents)
    while k_low * dz_km < low:
        k_low += 1
    while (k_low - 1) * dz_km >= low:
        k_low -= 1
    while k_high * dz_km > high:
        k_high -= 1
    while (k_high + 1) * dz_km <= high:
        k_high += 1
    return np.arange(k_low, k_high + 1) * dz_km


_ON_SAMPLE = 1e-9  # (weight; ~1e-8 m at 10 m sample spacing)


def _interpolation_plan(alt, keep, grid):
    """(lower, upper, weight, inside) [flight x level]: bracketing ascent
    samples, the upper's weight, and whether the level is within the ascent."""
    shape = (alt.shape[0], grid.size)
    lower, upper = np.zeros(shape, dtype=np.intp), np.zeros(shape, dtype=np.intp)
    weight, inside = np.zeros(shape), np.zeros(shape, dtype=bool)
    for k in range(alt.shape[0]):
        index = np.flatnonzero(keep[k])
        if index.size < 2:
            continue
        z = alt[k, index]  # (strictly increasing)
        # (ends to rounding too, as on a sample below)
        within = ((grid >= z[0] - _ON_SAMPLE * (z[1] - z[0]))
                  & (grid <= z[-1] + _ON_SAMPLE * (z[-1] - z[-2])))
        # segment j holds z[j] <= level < z[j+1]; the top sample goes in the last
        j = np.clip(np.searchsorted(z, grid, side="right") - 1, 0, z.size - 2)
        lower[k], upper[k] = index[j], index[j + 1]
        w = np.where(within, (grid - z[j]) / (z[j + 1] - z[j]), 0.0)
        # a level on a sample to rounding (k * dz_km vs metres / 1000 differ
        # in the last bit for ~1/3 of coincident heights) is exactly on it
        w[w < _ON_SAMPLE] = 0.0
        w[w > 1.0 - _ON_SAMPLE] = 1.0
        weight[k] = w
        inside[k] = within
    return lower, upper, weight, inside


def _interpolate_time(ds, interpolate, shape):
    """Time on the grid: offsets from start_time (us) interpolated, rounded."""
    time = ds["time"].values.astype("datetime64[us]")
    ref = ds["start_time"].values.astype("datetime64[us]")
    ref = np.where(np.isnat(ref), np.datetime64(0, "us"), ref)
    offset = interpolate((time - ref[:, None]) / np.timedelta64(1, "us"))
    out = np.full(shape, np.datetime64("NaT", "us"))
    finite = np.isfinite(offset)
    ref_grid = np.broadcast_to(ref[:, None], shape)
    out[finite] = ref_grid[finite] + np.round(offset[finite]).astype(np.int64).astype(
        "timedelta64[us]")
    return out


def _wrap_to_180(lon):
    """Wrap to [-180, 180] as MATLAB wrapTo180 (positive odd multiples of
    180 -> 180)."""
    lon = np.array(lon, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        outside = (lon < -180) | (lon > 180)
    shifted = lon[outside] + 180
    wrapped = np.mod(shifted, 360)
    wrapped[(wrapped == 0) & (shifted > 0)] = 360
    lon[outside] = wrapped - 180
    return lon


def _grid_flags(value, carried):
    """Flag of a gridded variable: the two samples' states (removal states
    only at a NaN), then missing / no_observation as docs/formats.md."""
    nan = np.isnan(value)
    flag = np.where(nan, carried & _REMOVED_BITS,
                    carried & (_QUALIFIED_BITS | _REMOVED_BITS)).astype(
                        states.FLAG_DTYPE)
    measured = ~nan | ((flag & _REMOVED_BITS) != 0)
    cover = np.zeros(measured.shape, dtype=bool)
    if measured.shape[1]:
        levels = np.arange(measured.shape[1])
        first = np.argmax(measured, axis=1)
        last = measured.shape[1] - 1 - np.argmax(measured[:, ::-1], axis=1)
        cover = (measured.any(axis=1)[:, None] & (levels >= first[:, None])
                 & (levels <= last[:, None]))
    unexplained = nan & ~states.no_value_mask(flag)
    states.set_state(flag, unexplained & cover, "missing")
    states.set_state(flag, unexplained & ~cover, "no_observation")
    return flag
