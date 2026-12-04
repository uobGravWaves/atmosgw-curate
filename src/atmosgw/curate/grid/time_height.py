"""
Grid time-height series: rows averaged in regular time bins (preliminary).

``load_time_height`` returns every row as measured: times can repeat (ALOMAR:
rows with the same time stamp and different values), come in close pairs
(ALOMAR: two rows 0.5-25 s apart every 5 minutes) and are not evenly spaced,
and the heights are the union of the sessions'. ``grid_time_height`` puts
such a native Dataset on a regular time axis and regular heights, so that it
can be analysed by ``detrend``. A model sampled at the observations' times
and heights is gridded with exactly the observations' settings through
``like=`` (``docs/design/gridding.md`` section 7.3). First version: the
defaults and rules below are preliminary.

Inputs and outputs
------------------
``grid_time_height(ds, **options)`` -> ``xarray.Dataset``

``ds``: a native Dataset in the time_height format, as ``load_time_height``
returns it, or a model sampled at its times and heights. Datasets of another
format, and gridded ones, are refused.

Options (type, default; None, the default of each, gives the value in
brackets):

- ``time_step`` (seconds, or ``numpy.timedelta64``; [from the data, below]):
  the step of the time axis, and the width of each bin. Default: the most
  common step between successive acquisitions (ties: the smallest), an
  acquisition being a run of rows each less than a tenth of the upper
  quartile (75th percentile) of the steps between distinct native times
  after the one before, timed by its first row. So ALOMAR's pairs count as
  one acquisition (default 300 s), and data without such close rows keep
  their own most common step. (The upper quartile, not the median: in a
  series of pairs half the steps are within pairs, so the median can be one
  of those.)
- ``height_scale`` (array, km, [the native heights]): heights to interpolate
  each row to. Without it the native heights are kept, if they lie on one
  regular lattice (every height within ``LATTICE_TOLERANCE`` of a step of
  the lowest height plus a whole number of steps, the step being the
  smallest spacing found; levels missing from the lattice are added, with no
  values); otherwise a ValueError asks for ``height_scale``.
- ``height_range`` ((min, max), km, [none]): clips the heights. A UserWarning
  is given if the heights reach outside the loader's own ``height_range``
  (recorded in the input's ``options`` attribute).
- ``like`` (Dataset, None): grid with exactly the settings ``like`` was
  gridded with (its ``gridding`` attribute). No other option may be given,
  and ``ds`` must have exactly the native times, heights and site that
  ``like`` was gridded from (same SHA-256 hash).

**Output**: an ``xarray.Dataset`` in the time_height format, dimensions
``time`` (the regular axis) and ``level``:

- ``time``: the bin centres, from the first native time every ``time_step``
  to the bin of the last native time, ``datetime64[us]``; with fewer than
  two distinct native times, those times;
- ``altitude``: the native heights (with any lattice levels they lack), or
  ``height_scale``, clipped to ``height_range``; km;
- every (time, level) variable of the input (data variables, their
  uncertainties, ``additional_vars``) on the new grid (see Science), in its
  own type; ``latitude``, ``longitude`` and the ``file`` variables
  unchanged;
- per-row variables (``session``, ``source_profile``, ``source_file``,
  per-row ``additional_vars``) are not carried: a gridded row can come from
  several native rows. Those of the format are listed in ``availability`` as
  ``not_provided``.

Data states: each grid value has every state of the native values averaged
into it (where none has a value, of every row in its bin); with
``height_scale``, of the values that carry weight in the height
interpolation. Points removed as bad by the loader are NaN, so they add
their state but no value. Every other NaN is ``missing`` between a row's
first and last value along ``level``, ``no_observation`` outside (so an
empty bin is a row of ``no_observation``).

Attributes: those of the input (``options`` stays the loader's call), with
``availability`` updated as above, ``state_counts`` recounted, and
``gridding`` (JSON): ``{"gridder": "grid_time_height", "version": 1,
"settings": {"time_step": <s>, "height_scale": [...] or null (native heights
kept), "height_range": [...] or null}, "native": {"geolocation_sha256": ...,
"shape": [times, levels]}}``. The hash is of the native time (integer
microseconds), altitude, latitude and longitude.

Science
-------
1. Time: grid time t is the average, level by level (NaN ignored; a level
   with one value keeps it exactly), of every native row whose time lies in
   [t - time_step / 2, t + time_step / 2) (half-open: a row exactly half a
   step after t goes to the next bin). Rows sharing a time stamp (ALOMAR:
   about 29 % of rows) and ALOMAR's pairs (two concurrent streams starting
   at different heights, probably two beams, UNVERIFIED) are thus averaged
   in one bin, so every native value counts once. Nothing is bridged: a bin
   with no row is NaN. Uncertainties are averaged as values, which assumes
   the errors of the rows are fully correlated (they are not combined as
   independent errors: what kind of uncertainty the files hold is not
   stated, UNVERIFIED); ``additional_vars`` are averaged too, whole numbers
   included.
2. Heights: kept, or with ``height_scale`` interpolated linearly in height
   (pressure in log(pressure) [R3]), not across a level without a value, no
   extrapolation.

Origin
------
New code (no MATLAB equivalent).

Validation
----------
``tests/test_grid_time_height.py``: bins with known answers, half-open bin
edges, paired and repeated rows in one bin, empty bins, the default step on
paired and on regular series, the lattice detected from the data (and a
non-lattice refused), states, ``like=``; real ALOMAR files (2007-01-23,
2007-06-04, 2007-07-02) where present.

Status
------
Proposal, preliminary (design of 2026-12-04). AI-originated (Claude); not yet
reviewed line by line.

Usage
-----
>>> from atmosgw.curate.obs import load_time_height  # doctest: +SKIP
>>> from atmosgw.curate.grid import grid_time_height  # doctest: +SKIP
>>> th = load_time_height("2007-01-23", "ALOMAR")  # doctest: +SKIP
>>> th_g = grid_time_height(th)  # (300 s bins)  # doctest: +SKIP

Change log
----------
2026/12/04 [Claude] initial version (preliminary)
2026/12/04 [Claude] binned in time (no max_gap); default step from acquisitions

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
    interpolate_values,
    interpolated_altitude_attrs,
    interpolation_kind,
    linear_plan,
    native_record,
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
    native = native_record(ds, _GEOLOCATION)
    given = gridding_settings(_NAME, {"time_step": time_step,
                                      "height_scale": height_scale,
                                      "height_range": height_range}, like, native)
    times = ds["time"].values.astype("datetime64[us]")
    settings = _resolve(given, times)
    data, flags, extra = _from_dataset(ds)
    axis, heights, data, flags = _grid_arrays(times, ds["altitude"].values, data,
                                              flags, extra, settings)
    warn_dropped_heights(ds, heights, stacklevel=2)
    return _to_dataset(ds, axis, heights, data, flags, settings, native)


def _grid_arrays(times, altitude, data, flags, extra, settings):
    """
    (time axis, heights, data, flags) on the grid: rows averaged in time
    bins, then put on the heights (module docstring, Science).

    times: datetime64[us] [time]; altitude: km [level]; data: {name: [time x
    level]}; flags: {name: flag} of the data variables; extra: names of the
    data entries that are extras (no flag, not an uncertainty); settings: as
    _resolve returns. The returned flags are final (flags_on_grid).
    """
    kinds = {name: interpolation_kind(name, value, name in extra)
             for name, value in data.items()}
    axis, group = _bins(times, settings["time_step"])
    data, flags = average_groups(data, flags, group, axis.size)
    heights, to_heights = _heights(altitude, settings)
    data = {name: to_heights(value, kinds[name]) for name, value in data.items()}
    flags = {name: flags_on_grid(data[name], to_heights(flag, "flag"))
             for name, flag in flags.items()}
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
    """The default time_step (s): the most common step between successive
    acquisitions' first times (ties: the smallest), rows closer than a tenth
    of the upper quartile of the steps between distinct times joined (module
    docstring); None with fewer than two distinct times."""
    unique = np.unique(times).astype(np.int64)  # us
    if unique.size < 2:
        return None
    steps = np.diff(unique)
    firsts = unique[np.r_[True, steps >= np.percentile(steps, 75) / 10]]
    values, counts = np.unique(np.diff(firsts), return_counts=True)
    return float(values[np.argmax(counts)]) / 1e6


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
    """(axis, group): the bin centres (datetime64[us]), from the first time
    every time_step seconds to the bin of the last, and each row's bin (row
    in bin k if its time lies in [centre_k - step/2, centre_k + step/2)).
    Without a step (fewer than two distinct times): the distinct times."""
    if time_step is None or times.size == 0:
        return np.unique(times, return_inverse=True)
    step = time_step * 1e6  # us
    start = times.min()
    offset = (times - start).astype(np.int64)  # us
    group = np.floor((offset + step / 2) / step).astype(np.intp)
    offsets = np.round(np.arange(group.max() + 1) * step).astype(np.int64)
    return start + offsets.astype("timedelta64[us]"), group


def _from_dataset(ds):
    """({name: [time x level] float64} of every (time, level) variable but the
    flags, {name: flag} of the data variables, the names of the extras)."""
    data, flags = {}, {}
    for name, var in ds.data_vars.items():
        if var.dims == _TL and not name.endswith("_flag"):
            data[name] = np.asarray(var.values, dtype=np.float64)
    for name in data:
        if f"{name}_flag" in ds:
            flags[name] = np.asarray(ds[f"{name}_flag"].values, dtype=states.FLAG_DTYPE)
    extra = {name for name in data if name not in flags
             and not (name.endswith("_uncertainty") and name[:-12] in flags)}
    return data, flags, extra


def _heights(altitude, settings):
    """(heights, to_heights): the output heights (km) and the function that
    puts a [time x level] array on them, to_heights(values, kind) (kind as
    interpolate_values, or "flag" for a state flag)."""
    altitude = np.asarray(altitude, dtype=np.float64)
    kept = settings["height_scale"] is None
    if kept:
        heights, index = _lattice(altitude)
    else:
        heights = settings["height_scale"]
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
        if kept:  # (lattice levels without native data: no_observation)
            fill = _NO_OBSERVATION if kind == "flag" else np.nan
            out = np.full((values.shape[0], heights.size), fill, dtype=values.dtype)
            out[:, index] = values
        elif kind == "flag":
            out = carry_flags(values[:, order].T, plan).T
        else:
            out = interpolate_values(values[:, order].T, plan, kind).T
        return out[:, keep]

    return heights[keep], to_heights


def _lattice(altitude):
    """(heights, index): the lattice the native heights lie on, from the
    lowest to the highest (native heights exactly; levels they lack at the
    lattice values), and each native level's place on it. ValueError if the
    heights are not on one lattice (LATTICE_TOLERANCE)."""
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
    """The gridded arrays as a Dataset with the variables and attributes of
    ds (see the module docstring)."""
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
            value = data[name].astype(var.dtype)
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
