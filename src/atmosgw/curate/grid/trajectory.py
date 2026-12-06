"""Grid trajectories: each flight interpolated to a regular axis (preliminary).

``grid_trajectories(ds, *, axis=None, spacing=None, dx=None, like=None)``
-> ``xarray.Dataset`` in the trajectory format: ``flight`` rows kept,
``sample`` becomes the regular axis ``k * spacing`` over the range of usable
values. ``ds``: native trajectory data (``load_trajectories``) or a model
sampled along them; other formats and gridded data are refused.

axis : "altitude" (km), "distance" (km along the flight from its first
    position, great-circle steps) or "time" (s since ``start_time``).
    Default by ``product``: "altitude" for "sounding", "distance" for
    "flight" (``DEFAULT_AXIS``); another product needs ``axis``.
spacing : km (s for "time"); default the median step between successive
    distinct usable values.
dx : bool, False. Also return ``dx``, km from the previous grid point.
like : Dataset. Grid with the settings of ``like`` (its ``gridding``
    attribute); no other option allowed; ``ds`` must have the same native
    geolocation hash.

Usable samples: on "altitude" only the ascent (finite heights above every
earlier one, up to the highest point, as ``to_profiles``), so an aircraft
keeps only its climb; on the others every sample with a finite axis value.
Samples sharing an axis value are averaged (NaN ignored; whole-number
extras and non-``time`` datetime64 variables take the first with a value).
Positions flagged ``bad_geolocation``, out of range or non-finite count as
NaN.

Interpolation: linear between the samples either side, not across a NaN;
pressure in log(pressure) [C-R3]; longitude unwrapped along the flight
(output in [-180, 180]); whole-number extras and datetime64 variables other
than ``time`` (e.g. ``model_time``) by nearest. Nothing is extrapolated.
Non-float variables become float64. Coarser grids alias finer structure
(no averaging). Each grid value has the states of the samples with weight;
other NaN are ``missing`` within a flight's values, ``no_observation``
outside. Per-flight and ``file`` variables are unchanged. Format and
``gridding`` attribute: docs/formats.md.

>>> sondes = load_trajectories("2020-01-02", "DWDsondes")  # doctest: +SKIP
>>> sondes_g = grid_trajectories(sondes, spacing=0.05)  # 50 m  # doctest: +SKIP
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
    other_times,
    times_to_numbers,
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
    grid, data, flags = _grid_arrays(x, times_to_numbers(ds["start_time"].values),
                                     data, flags, nearest, settings)
    return _to_dataset(ds, grid, data, flags, settings, native)


def _grid_arrays(x, start, data, flags, nearest, settings):
    """(axis, data, flags) on the regular axis.

    x: [flight x sample] axis values; start: start_time (us since 1970); data:
    {name: [flight x sample] float64} (time in us; unusable positions NaN);
    flags: of the data variables; nearest: whole-number extras. Returned flags
    are final; with settings["dx"], data has "dx".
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
    """[flight x sample] float64 axis value of each sample (km, or s since start_time);
    NaN where none."""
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
    """The gridding settings with defaults filled in, checked."""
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
    """[flight x sample] bool: the ascent on "altitude", else finite axis values."""
    return increasing(x) if axis == "altitude" else np.isfinite(x)


def _axis_values(usable_values, spacing):
    """k * spacing for whole k over the usable range (empty if none)."""
    if spacing is None or usable_values.size == 0:
        return np.zeros(0)
    low = int(np.ceil(usable_values.min() / spacing))
    high = int(np.floor(usable_values.max() / spacing))
    return np.arange(low, high + 1) * spacing


def _from_dataset(ds):
    """({name: [flight x sample] float64} (time in us; bad positions NaN), {name:
    flag}, whole-number extras)."""
    data, flags = {}, {}
    for name, var in ds.variables.items():
        if var.dims == _FS and not name.endswith("_flag"):
            data[name] = times_to_numbers(var.values)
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
    return data, flags, nearest_extras(data, flags, skip=_GEOLOCATION,
                                       times=other_times(ds, _FS))


def _to_dataset(ds, grid, data, flags, settings, native):
    """The gridded arrays as a Dataset with the variables and attributes of ds."""
    variables, coords = {}, {}
    for name, var in ds.variables.items():
        target = coords if name in ds.coords else variables
        if var.dims != _FS:
            target[name] = var  # (per flight, per file: unchanged)
        elif name.endswith("_flag") and name[:-5] in flags:
            target[name] = (_FS, flags[name[:-5]], dict(var.attrs))
        else:  # (datetime64, time too: from microseconds, in_own_type)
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
