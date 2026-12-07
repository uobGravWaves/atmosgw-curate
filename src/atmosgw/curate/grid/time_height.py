"""Grid time-height series: rows averaged in regular time bins (preliminary).

``grid_time_height(ds, **options)`` -> Dataset in the time_height format on a
regular ``time`` axis and regular heights, ready for ``detrend``. ``ds``: a
native time_height Dataset (``load_time_height``, or a model sampled at its
times and heights); other formats, gridded data and NaT times are refused.

Options (None gives the value in brackets):

- ``time_step`` (s or ``numpy.timedelta64``; [from the data]): axis step and
  bin width. Default: the median step between acquisitions, an acquisition
  being a run of rows each less than a tenth of the upper quartile of the
  steps between distinct times after the previous one (ALOMAR's close pairs
  count once: about 300 s).
- ``height_scale`` (array, km; [native heights]): heights to interpolate to.
  Native heights are kept only if they lie on one regular lattice
  (``LATTICE_TOLERANCE``; missing lattice levels are added, empty); otherwise
  ValueError.
- ``height_range`` ((min, max) km; [none]): clips the heights (UserWarning if
  beyond the loader's own ``height_range``).
- ``like`` (Dataset): grid exactly as ``like`` was (its ``gridding``); no
  other option allowed, and ``ds`` must have like's native geolocation.

Output: ``time`` (bin centres from the first native time, ``datetime64[us]``),
``altitude`` (km) and every (time, level) variable on the grid (floats in
their own type, datetime64 as ``datetime64[us]``, others float64);
per-row variables (``session``, ``source_*``) are dropped and listed
``not_provided``. Attribute ``gridding`` records the settings and the native
geolocation hash.

Time: each grid value is the mean, level by level (NaN ignored), of the rows
in [t - step/2, t + step/2); empty bins are NaN. Uncertainties assume
independent errors: sqrt(sum of squares) / n in a bin, squared weights in
height. Whole-number extras and datetime64
variables take the row nearest the bin centre (ties: earlier). Heights:
kept, or linear in height (pressure in log pressure [C-R3]), not across a
gap, no extrapolation. States: each value has the states of the values
averaged into it; other NaNs are ``missing`` within a row's coverage,
``no_observation`` outside. Limitation: ALOMAR's two streams (3-13 K apart)
are averaged, so the mean steps where the higher one starts.

>>> th = load_time_height("2007-01-23", "ALOMAR")  # doctest: +SKIP
>>> th_g = grid_time_height(th)  # doctest: +SKIP
"""

import numpy as np
import xarray as xr

from atmosgw.curate.data import states
from atmosgw.curate.data.formats import FORMATS
from atmosgw.curate.grid._common import (
    average_groups,
    carry_flags,
    check_native,
    flags_on_grid,
    gridding_attr,
    gridding_settings,
    in_own_type,
    interpolate_values,
    interpolated_altitude_attrs,
    interpolation_kind,
    linear_plan,
    native_record,
    nearest_extras,
    other_times,
    times_to_numbers,
    warn_dropped_heights,
)

_NAME = "grid_time_height"
_GEOLOCATION = ("time", "altitude", "latitude", "longitude")  # hashed, for like=
LATTICE_TOLERANCE = 1e-3  # of a step: heights this close to a lattice lie on it
_TL = ("time", "level")
_NO_OBSERVATION = states.FLAG_DTYPE(states.state("no_observation").bit)


def grid_time_height(ds, *, time_step=None, height_scale=None, height_range=None,
                     like=None):
    # (the module docstring, so that help(grid_time_height) shows it all)
    check_native(ds, "time_height", _NAME)
    times = ds["time"].values.astype("datetime64[us]")
    if np.isnat(times).any():
        raise ValueError(f"{_NAME}: {np.count_nonzero(np.isnat(times))} of "
                         f"{times.size} native times are not valid (NaT); drop "
                         "those rows first.")
    native = native_record(ds, _GEOLOCATION)
    given = gridding_settings(_NAME, {"time_step": time_step,
                                      "height_scale": height_scale,
                                      "height_range": height_range}, like, native)
    settings = _resolve(given, times)
    data, flags, nearest = _from_dataset(ds)
    axis, heights, data, flags = _grid_arrays(times, ds["altitude"].values, data,
                                              flags, nearest, settings)
    warn_dropped_heights(ds, heights, stacklevel=2)
    return _to_dataset(ds, axis, heights, data, flags, settings, native)


def _grid_arrays(times, altitude, data, flags, nearest, settings):
    """(time axis, heights, data, flags) on the grid. times: datetime64[us];
    altitude: km; data: {name: [time x level]}; flags: of the data variables;
    nearest: whole-number extras; settings: from _resolve. Flags returned are final.
    """
    kinds = {name: interpolation_kind(name, nearest) for name in data}
    axis, group = _bins(times, settings["time_step"])
    # (whole-number extras: the row nearest the bin centre, ties the earlier)
    distance = (times - axis[group]).astype(np.int64)  # us
    data, flags = average_groups(data, flags, group, axis.size, nearest,
                                 2 * np.abs(distance) + (distance > 0))
    heights, to_heights, absent = _heights(altitude, settings)
    data = {name: to_heights(value, kinds[name]) for name, value in data.items()}
    flags = {name: flags_on_grid(data[name], to_heights(flag, "flag"))
             for name, flag in flags.items()}
    for flag in flags.values():  # (lattice levels the data lack: never observed)
        flag[:, absent] = _NO_OBSERVATION
    return axis, heights, data, flags


# supporting functions


def _resolve(options, times):
    """The gridding settings: options (those given) with the defaults filled
    in from the native times, and checked."""
    options = {"time_step": None, "height_scale": None, "height_range": None,
               **options}
    time_step = _seconds(options["time_step"], "time_step")
    if time_step is None:
        time_step = _default_step(times)
    height_scale = options["height_scale"]
    if height_scale is not None:
        height_scale = np.asarray(height_scale, dtype=float).ravel()
        if height_scale.size == 0 or not np.all(np.isfinite(height_scale)):
            raise ValueError("height_scale must be finite heights (km).")
    height_range = options["height_range"]
    if height_range is not None:
        height_range = tuple(float(h) for h in height_range)
        if len(height_range) != 2:
            raise ValueError("height_range must be (min, max) in km.")
    return {"time_step": time_step, "height_scale": height_scale,
            "height_range": height_range}


def _default_step(times):
    """The default time_step (s), see the module docstring; None with fewer than
    two distinct times.
    """
    unique = np.unique(times).astype(np.int64)  # us
    if unique.size < 2:
        return None
    steps = np.diff(unique)
    firsts = unique[np.r_[True, steps >= np.percentile(steps, 75) / 10]]
    return float(np.median(np.diff(firsts))) / 1e6


def _seconds(value, label):
    """value (seconds, or numpy.timedelta64) as float seconds (None stays
    None); ValueError unless positive and finite."""
    if value is None:
        return None
    if isinstance(value, np.timedelta64):
        value = value / np.timedelta64(1, "s")
    value = float(value)
    if not (np.isfinite(value) and value > 0):
        raise ValueError(f"{label} must be a positive number of seconds.")
    return value


def _bins(times, time_step):
    """(axis, group): bin centres (datetime64[us]) and each row's bin (half-open
    [centre - step/2, centre + step/2)); without a step, the distinct times.
    """
    if time_step is None or times.size == 0:
        return np.unique(times, return_inverse=True)
    step = time_step * 1e6  # us
    start = times.min()
    offset = (times - start).astype(np.int64)  # us
    group = np.floor((offset + step / 2) / step).astype(np.intp)
    offsets = np.round(np.arange(group.max() + 1) * step).astype(np.int64)
    return start + offsets.astype("timedelta64[us]"), group


def _from_dataset(ds):
    """({name: [time x level] float64} of every (time, level) non-flag variable
    (datetime64 as microseconds); {name: flag} of the data variables; names taken
    by nearest).
    """
    data, flags = {}, {}
    for name, var in ds.variables.items():
        if var.dims == _TL and not name.endswith("_flag"):
            data[name] = times_to_numbers(var.values)
    for name in data:
        if f"{name}_flag" in ds:
            flags[name] = np.asarray(ds[f"{name}_flag"].values, dtype=states.FLAG_DTYPE)
    return data, flags, nearest_extras(data, flags, times=other_times(ds, _TL))


def _heights(altitude, settings):
    """(heights, to_heights, absent): output heights (km), the function putting a
    [time x level] array on them (kind as interpolate_values, or "flag"), and
    which output heights are lattice levels the data lack.
    """
    altitude = np.asarray(altitude, dtype=np.float64)
    kept = settings["height_scale"] is None
    if kept:
        heights, index = _lattice(altitude)
        absent = np.ones(heights.size, dtype=bool)
        absent[index] = False
    else:
        heights = settings["height_scale"]
        absent = np.zeros(heights.size, dtype=bool)
        order = np.argsort(altitude, kind="stable")
        if not (np.all(np.isfinite(altitude)) and np.all(np.diff(altitude[order]) > 0)):
            raise ValueError("grid_time_height needs distinct, finite native heights "
                             "to interpolate in height.")
        plan = linear_plan(altitude[order], heights)
    keep = np.ones(heights.size, dtype=bool)
    if settings["height_range"] is not None:
        low, high = min(settings["height_range"]), max(settings["height_range"])
        keep = (heights >= low) & (heights <= high)
        if heights.size and not keep.any():
            raise ValueError(f"height_range {settings['height_range']} leaves no "
                             f"heights ({heights.min():g} to {heights.max():g} km).")

    def to_heights(values, kind):
        if kept:  # (lattice levels without native data: no value, no state yet)
            fill = 0 if kind == "flag" else np.nan
            out = np.full((values.shape[0], heights.size), fill, dtype=values.dtype)
            out[:, index] = values
        elif kind == "flag":
            out = carry_flags(values[:, order].T, plan).T
        else:
            out = interpolate_values(values[:, order].T, plan, kind).T
        return out[:, keep]

    return heights[keep], to_heights, absent[keep]


def _lattice(altitude):
    """(heights, index): the lattice the native heights lie on and each native
    level's place on it; ValueError if not on one lattice.
    """
    if altitude.size < 2:
        return altitude.copy(), np.arange(altitude.size)
    steps = np.diff(np.sort(altitude))
    if np.all(np.isfinite(altitude)) and np.all(steps > 0):
        step = steps.min()
        position = (altitude - altitude.min()) / step
        index = np.round(position).astype(np.intp)
        if np.max(np.abs(position - index)) <= LATTICE_TOLERANCE:
            order = np.argsort(index)
            heights = np.interp(np.arange(index.max() + 1), index[order],
                                altitude[order])
            return heights, index
    raise ValueError(
        "grid_time_height: the native heights do not lie on one regular lattice "
        f"(within {LATTICE_TOLERANCE:g} of a step); give height_scale (km) to "
        "interpolate them to.")


def _to_dataset(ds, axis, heights, data, flags, settings, native):
    """The gridded arrays as a Dataset with the variables and attributes of ds."""
    variables, coords, dropped = {}, {}, []
    for name, var in ds.variables.items():
        target = coords if name in ds.coords else variables
        if name == "time":
            attrs = dict(var.attrs, comment="the regular time axis of "
                         f"{_NAME}: bin centres from the first native time, every "
                         "time_step")
            target[name] = (("time",), axis, attrs)
        elif name == "altitude":
            attrs = (dict(var.attrs) if settings["height_scale"] is None
                     else interpolated_altitude_attrs(var.attrs))
            target[name] = (("level",), heights, attrs)
        elif var.dims == _TL and name.endswith("_flag") and name[:-5] in flags:
            target[name] = (_TL, flags[name[:-5]], dict(var.attrs))
        elif var.dims == _TL:
            value = in_own_type(data[name], var.dtype)
            base = name[:-12] if name.endswith("_uncertainty") else None
            if base in data:  # (NaN wherever the value is)
                value[np.isnan(data[base])] = np.nan
            target[name] = (_TL, value, dict(var.attrs))
        elif "time" in var.dims:
            dropped.append(name)  # (per row: not carried)
        else:
            target[name] = var
    attrs = dict(ds.attrs)
    tracked = FORMATS["time_height"]["variables"]
    availability = states.parse_availability(attrs.get("availability", ""))
    availability.update({name: "not_provided" for name in dropped
                         if tracked.get(name, {}).get("tracked")})
    attrs["availability"] = states.format_availability(availability)
    attrs["state_counts"] = states.counts_text(flags)
    attrs["gridding"] = gridding_attr(_NAME, settings, native)
    return xr.Dataset(variables, coords=coords, attrs=attrs)


grid_time_height.__doc__ = __doc__

__all__ = ["grid_time_height", "LATTICE_TOLERANCE"]
