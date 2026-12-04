"""
Grid trajectories: each flight on a regular axis (preliminary).

``load_trajectories`` returns each flight (a radiosonde ascent, an aircraft
flight) as its samples, in path order, at their own positions, times and
heights. ``grid_trajectories`` interpolates each flight to a regular axis:
altitude, distance along the flight, or time. Flights stay rows; the
``sample`` dimension becomes the regular axis. A model sampled along the
flights is gridded with exactly the observations' settings through
``like=`` (``docs/design/gridding.md`` section 7.4). First version: the
defaults and rules below are preliminary.

Inputs and outputs
------------------
``grid_trajectories(ds, **options)`` -> ``xarray.Dataset``

``ds``: a native Dataset in the trajectory format, as ``load_trajectories``
returns it, or a model sampled along its flights. Datasets of another
format, and gridded ones, are refused.

Options (type, default; None, the default of each, gives the value in
brackets):

- ``axis`` (str, [by the Dataset's ``product``: "altitude" for "sounding"
  (radiosondes), "distance" for "flight" (aircraft); ``DEFAULT_AXIS``]):
  "altitude" (km), "distance" (km along the flight from its first position,
  great-circle steps between successive positions, ``geodesy.haversine``)
  or "time" (seconds since the flight's ``start_time``). Another product
  needs ``axis``.
- ``spacing`` (km, or s for "time"; [the median step along the axis
  between successive distinct values of the usable samples (below) of every
  flight]).
- ``dx`` (bool, [False]): also return ``dx``, the great-circle distance (km)
  from the previous grid point of the same flight (NaN for the first).
- ``like`` (Dataset, None): grid with exactly the settings ``like`` was
  gridded with (its ``gridding`` attribute). No other option may be given,
  and ``ds`` must have exactly the native positions, times and heights that
  ``like`` was gridded from (same SHA-256 hash).

Usable samples: on "distance" and "time", every sample with a finite value
along the axis, so the whole flight counts (an aircraft's climb, cruise and
descent); samples sharing a value (a stationary aircraft, a repeated time
stamp) are averaged (below). On "altitude", the radiosondes' default, only
the ascent: the samples whose height is finite and above every earlier
one, in path order, up to the flight's highest point (a sonde's burst), as
in ``data.to_profiles`` (height can only be an axis while it increases). It
is the only axis that drops part of a flight: on it an aircraft keeps only
its climb.

Bad positions: a sample's latitude and longitude are not used where the
loader marked it ``bad_geolocation`` (in any variable's flag), or where
they are out of range (latitude beyond +-90, longitude outside -180..360)
or not finite: there they count as NaN, so the distance axis skips the
sample and the grid points it would carry weight in have no position.
(``load_trajectories`` already writes NaN positions at ``bad_geolocation``
samples; the rule guards sampled or hand-made inputs.)

**Output**: an ``xarray.Dataset`` in the trajectory format, dimensions
``flight`` (as the input) and ``sample`` (the regular axis):

- ``sample`` (coordinate): the axis, ``k * spacing`` for every whole number
  k between the lowest and the highest usable value of any flight;
- every (flight, sample) variable of the input interpolated to the axis
  (see Science), a floating one in its own type, any other as float64 (NaN
  where there is no value): ``latitude``, ``longitude`` (in [-180, 180]),
  ``time`` (``datetime64[us]``, to the microsecond), ``altitude`` (on the
  "altitude" axis: the axis itself), the data variables with their flags,
  ``additional_vars``; NaN (NaT) outside each flight's usable samples:
  nothing is extrapolated;
- ``dx`` (with ``dx``), km;
- per-flight variables and the ``file`` variables: unchanged.

Data states: each grid value has every state of the samples that carry
weight in it (of samples sharing an axis value, those with a value, or all
where none has one). Points removed as bad by the loader are NaN, so a grid value
interpolated from one is NaN, with its state. Every other NaN is
``missing`` between a flight's first and last value of that variable,
``no_observation`` outside (so beyond the flight); a value has at most one
of the two, and neither with a state of a point removed as bad.

Attributes: those of the input (``options`` stays the loader's call), with
``state_counts`` recounted, and ``gridding`` (JSON): ``{"gridder":
"grid_trajectories", "version": 1, "settings": {"axis": ..., "spacing":
..., "dx": ...}, "native": {"geolocation_sha256": ..., "shape": [flights,
samples]}}``. The hash is of the native latitude, longitude, time (integer
microseconds) and altitude.

Science
-------
Samples sharing a value along the axis are first averaged, variable by
variable (NaN ignored; one value kept exactly), their states ORed over
those with a value, so every usable sample contributes; ``additional_vars``
of whole numbers (flags, counts) are not averaged but take the value of the
first such sample (in path order) with a value. Then linear interpolation
along the axis between the two (averaged) samples either side of each grid
point; not across a missing value (NaN if either sample that carries weight
is NaN); a grid point on a sample takes its values (pressure and longitude
to rounding: through log and exp, and through radians). Pressure in
log(pressure) [R3]; longitudes unwrapped along the flight, so a flight
crossing the dateline interpolates correctly, and wrapped back
(``matlab_compat.unwrap_rows`` and ``wrap_to_pi``, in radians, as
``grid_limb_sounders``); ``additional_vars`` of whole numbers take the
nearer sample's value. Limitation (as ``data.to_profiles``): interpolating
to a grid coarser than the samples neither averages nor filters them, so
structure finer than the grid is aliased onto it.

Origin
------
New code (no MATLAB equivalent). The ascent rule and the interpolation
follow ``data.to_profiles`` (radiosondes to profiles).

Validation
----------
``tests/test_grid_trajectories.py``: synthetic sonde and aircraft flights
with known answers, stationary samples averaged on the distance axis
(whole-number extras by nearest), the altitude axis ascent only, NaN outside
each flight, bad positions not used, states (one coverage state per value),
integer variables as float64, ``dx``, ``like=``; real DWDsondes
(2020-01-02), IAGOS (2019-03-18) and FAAM (2025-07-09) files where present.

Status
------
Proposal, preliminary (design of 2026-12-04). AI-originated (Claude); not yet
reviewed line by line.

Usage
-----
>>> from atmosgw.curate.obs import load_trajectories  # doctest: +SKIP
>>> from atmosgw.curate.grid import grid_trajectories  # doctest: +SKIP
>>> sondes = load_trajectories("2020-01-02", "DWDsondes")  # doctest: +SKIP
>>> sondes_g = grid_trajectories(sondes, spacing=0.05)  # 50 m  # doctest: +SKIP

Change log
----------
2026/12/04 [Claude] initial version (preliminary)
2026/12/04 [Claude] distance and time keep every sample: shared axis values averaged
2026/12/04 [Claude] review: bad positions not used; one coverage state; extras by
  nearest; integers as float64; matlab_compat unwrap and wrap

"""

import numpy as np
import xarray as xr

from atmosgw.curate.data import states
from atmosgw.curate.grid._common import (
    average_groups,
    carry_flags,
    check_native,
    distance_to_previous,
    flags_on_grid,
    gridding_attr,
    gridding_settings,
    in_own_type,
    increasing,
    interpolate_values,
    interpolation_kind,
    linear_plan,
    native_record,
    nearest_extras,
)
from atmosgw.curate.matlab_compat import unwrap_rows, wrap_to_pi
from atmosgw.curate.obs._common import check_flags

_NAME = "grid_trajectories"
_GEOLOCATION = ("latitude", "longitude", "time", "altitude")  # hashed, for like=
_FS = ("flight", "sample")
# the default axis by the Dataset's product (load_trajectories sets the
# product from its instrument table: sondes "sounding", aircraft "flight")
DEFAULT_AXIS = {"sounding": "altitude", "flight": "distance"}
_AXIS_ATTRS = {
    "altitude": {"units": "km", "long_name": "altitude: the regular axis"},
    "distance": {"units": "km", "long_name": "distance along the flight from its "
                                             "first position: the regular axis"},
    "time": {"units": "s", "long_name": "time since the flight's start_time: the "
                                        "regular axis"},
}
_DX_ATTRS = {"units": "km", "long_name": "great-circle distance from the previous "
                                         "grid point of the flight"}


def grid_trajectories(ds, *, axis=None, spacing=None, dx=None, like=None):
    # (the module docstring, so that help(grid_trajectories) shows it all)
    check_native(ds, "trajectory", _NAME)
    native = native_record(ds, _GEOLOCATION)
    given = gridding_settings(_NAME, {"axis": axis, "spacing": spacing, "dx": dx},
                              like, native)
    name = _axis(given.get("axis"), ds.attrs.get("product"))
    data, flags, nearest = _from_dataset(ds)
    x = _abscissa(ds, name, data["latitude"], data["longitude"])
    settings = _resolve(given, name, x)
    grid, data, flags = _grid_arrays(x, _microseconds(ds["start_time"].values), data,
                                     flags, nearest, settings)
    return _to_dataset(ds, grid, data, flags, settings, native)


def _grid_arrays(x, start, data, flags, nearest, settings):
    """
    (axis, data, flags) on the regular axis (module docstring, Science).

    x: [flight x sample] values along the axis (_abscissa); start: each
    flight's start_time, microseconds since 1970; data: {name: [flight x
    sample] float64} (time as microseconds since 1970; positions NaN where
    not usable); flags: {name: flag} of the data variables; nearest: names
    of the whole-number extras (nearest_extras); settings: as _resolve
    returns. The returned flags are final (flags_on_grid); with
    settings["dx"], data has "dx".
    """
    usable = _usable(x, settings["axis"])
    grid = _axis_values(x[usable], settings["spacing"])
    shape = (x.shape[0], grid.size)
    kinds = {name: interpolation_kind(name, nearest) for name in data}
    if "longitude" in data:  # (radians, unwrapped along each flight; wrapped below)
        data["longitude"] = unwrap_rows(np.deg2rad(np.where(usable, data["longitude"],
                                                            np.nan)))
    new = {name: np.full(shape, np.nan) for name in data}
    carried = {name: np.zeros(shape, dtype=states.FLAG_DTYPE) for name in flags}
    for k in range(x.shape[0]):  # (samples sharing an axis value averaged first)
        axis_values, group = np.unique(x[k, usable[k]], return_inverse=True)
        means, ored = average_groups({name: value[k, usable[k]]
                                      for name, value in data.items()},
                                     {name: flag[k, usable[k]]
                                      for name, flag in flags.items()},
                                     group, axis_values.size, nearest)
        plan = linear_plan(axis_values, grid)
        for name, value in means.items():
            new[name][k] = interpolate_values(value, plan, kinds[name])
        for name, flag in ored.items():
            carried[name][k] = carry_flags(flag, plan)
    # the axis variable is exactly the axis, where the flight has values
    if settings["axis"] == "altitude":
        new["altitude"] = np.where(np.isfinite(new["altitude"]), grid, np.nan)
    elif settings["axis"] == "time":
        new["time"] = np.where(np.isfinite(new["time"]), start[:, None] + 1e6 * grid,
                               np.nan)
    if "longitude" in new:
        new["longitude"] = np.rad2deg(wrap_to_pi(new["longitude"]))
    out_flags = {name: flags_on_grid(new[name], flag) for name, flag in carried.items()}
    if settings["dx"]:
        new["dx"] = distance_to_previous(new["latitude"], new["longitude"], 1)
    return grid, new, out_flags


# supporting functions


def _axis(axis, product):
    """The axis: as given, else the product's default (DEFAULT_AXIS)."""
    if axis is None:
        if product not in DEFAULT_AXIS:
            raise ValueError(f"grid_trajectories has no default axis for product "
                             f"{product!r}: give axis ('altitude', 'distance' or "
                             "'time').")
        axis = DEFAULT_AXIS[product]
    if axis not in _AXIS_ATTRS:
        raise ValueError(f"axis is {axis!r}; it must be 'altitude', 'distance' or "
                         "'time'.")
    return axis


def _abscissa(ds, axis, lat, lon):
    """[flight x sample] float64: each sample's value along the axis (km, or
    s since the flight's start_time); NaN where it has none. lat, lon: the
    positions used (NaN where not usable, _from_dataset)."""
    if axis == "altitude":
        return np.asarray(ds["altitude"].values, dtype=np.float64)
    if axis == "time":
        offset = ds["time"].values - ds["start_time"].values[:, None]
        return np.where(np.isnat(offset), np.nan, offset / np.timedelta64(1, "s"))
    out = np.full(lat.shape, np.nan)
    for k in range(lat.shape[0]):  # distance from the first position, along the path
        valid = np.flatnonzero(np.isfinite(lat[k]) & np.isfinite(lon[k]))
        steps = distance_to_previous(lat[k, valid][None], lon[k, valid][None], 1)[0]
        out[k, valid] = np.nancumsum(steps)
    return out


def _resolve(options, axis, x):
    """The gridding settings: options (those given) with the defaults filled
    in (spacing: the median step between successive distinct values of the
    usable samples), and checked."""
    options = {"spacing": None, "dx": False, **options}
    check_flags(options, ("dx",))
    spacing = options["spacing"]
    if spacing is None:
        usable = _usable(x, axis)
        steps = np.concatenate([np.diff(np.unique(x[k, usable[k]]))
                                for k in range(x.shape[0])] + [np.zeros(0)])
        spacing = float(np.median(steps)) if steps.size else None
    elif not (np.isfinite(float(spacing)) and float(spacing) > 0):
        raise ValueError(f"spacing must be a positive number, not {spacing!r}.")
    return {"axis": axis, "spacing": None if spacing is None else float(spacing),
            "dx": bool(options["dx"])}


def _usable(x, axis):
    """[flight x sample] bool: the samples used (module docstring): on the
    "altitude" axis the ascent (``increasing``), on the others every sample
    with a finite value along the axis."""
    return increasing(x) if axis == "altitude" else np.isfinite(x)


def _axis_values(usable_values, spacing):
    """k * spacing for every whole number k from the lowest to the highest
    usable value (empty without values or spacing)."""
    if spacing is None or usable_values.size == 0:
        return np.zeros(0)
    low = int(np.ceil(usable_values.min() / spacing))
    high = int(np.floor(usable_values.max() / spacing))
    return np.arange(low, high + 1) * spacing


def _from_dataset(ds):
    """({name: [flight x sample] float64} of every (flight, sample) variable but
    the flags (time: microseconds since 1970; latitude and longitude NaN at
    bad positions, module docstring), {name: flag} of the data variables,
    the names of the whole-number extras, nearest_extras)."""
    data, flags = {}, {}
    for name, var in ds.variables.items():
        if var.dims == _FS and not name.endswith("_flag"):
            value = _microseconds(var.values) if name == "time" else var.values
            data[name] = np.asarray(value, dtype=np.float64)
    for name in data:
        if f"{name}_flag" in ds:
            flags[name] = np.asarray(ds[f"{name}_flag"].values, dtype=states.FLAG_DTYPE)
    lat, lon = data["latitude"], data["longitude"]
    with np.errstate(invalid="ignore"):
        bad = (~(np.isfinite(lat) & np.isfinite(lon)) | (np.abs(lat) > 90)
               | (lon < -180) | (lon > 360))
    for flag in flags.values():
        bad |= states.has_state(flag, "bad_geolocation")
    data["latitude"], data["longitude"] = (np.where(bad, np.nan, lat),
                                           np.where(bad, np.nan, lon))
    return data, flags, nearest_extras(data, flags, skip=_GEOLOCATION)


def _microseconds(times):
    """datetime64 times as float microseconds since 1970 (NaN for NaT)."""
    times = np.asarray(times).astype("datetime64[us]")
    return np.where(np.isnat(times), np.nan, times.view(np.int64).astype(np.float64))


def _to_dataset(ds, grid, data, flags, settings, native):
    """The gridded arrays as a Dataset with the variables and attributes of
    ds (see the module docstring)."""
    variables, coords = {}, {}
    for name, var in ds.variables.items():
        target = coords if name in ds.coords else variables
        if var.dims != _FS:
            target[name] = var  # (per flight, per file: unchanged)
        elif name.endswith("_flag") and name[:-5] in flags:
            target[name] = (_FS, flags[name[:-5]], dict(var.attrs))
        elif name == "time":
            micro = data[name]
            time = np.full(micro.shape, np.datetime64("NaT", "us"))
            finite = np.isfinite(micro)
            time[finite] = np.round(micro[finite]).astype(np.int64).astype(
                "datetime64[us]")
            target[name] = (_FS, time, dict(var.attrs))
        else:
            target[name] = (_FS, in_own_type(data[name], var.dtype), dict(var.attrs))
    coords["sample"] = (("sample",), grid, dict(_AXIS_ATTRS[settings["axis"]]))
    if settings["dx"]:
        variables["dx"] = (_FS, data["dx"], dict(_DX_ATTRS))
    attrs = dict(ds.attrs)
    attrs["state_counts"] = states.counts_text(flags)
    attrs["gridding"] = gridding_attr(_NAME, settings, native)
    return xr.Dataset(variables, coords=coords, attrs=attrs)


grid_trajectories.__doc__ = __doc__

__all__ = ["grid_trajectories", "DEFAULT_AXIS"]
