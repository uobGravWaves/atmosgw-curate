"""
Grid limb-sounder profiles: interpolate each profile to a common height scale.

``load_limb_sounders`` returns each profile on its own levels (the native
profile format). ``grid_limb_sounders`` interpolates every profile to one
height scale, so that profiles can be compared level by level and analysed
by ``detrend`` and ``analyse_waves``. A model sampled at the observations'
positions (atmosgw-sample) is gridded with exactly the observations'
settings through ``like=`` (``docs/design/gridding.md``).

Inputs and outputs
------------------
``grid_limb_sounders(ds, **options)`` -> ``xarray.Dataset``

``ds``: a native Dataset in the profile format, as ``load_limb_sounders``
returns it, or a model sampled at its positions. Datasets of another format,
and gridded ones (with a ``gridding`` attribute, or gridded by a version
before the split), are refused.

Options (type, default; None, the default of each, gives the value in
brackets):

- ``height_scale`` (array, km, [18:0.5:60]): heights to interpolate to.
  Without it, Aeolus data give a UserWarning (its winds lie mostly below
  18 km; the instrument's ``default_grid_warning`` in
  ``obs.limb.INSTRUMENTS``).
- ``height_range`` ((min, max), km, [(0, inf)]): clips ``height_scale``. A
  UserWarning is given if the clipped scale reaches heights outside the
  loader's own ``height_range`` (recorded in the input's ``options``
  attribute): the native levels there were dropped, so the grid has no data
  there.
- ``interp_type`` (str, ["linear"]): interpolation method (see
  ``matlab_compat.interp1``). "pchip", "spline" and "makima" give values
  only where "linear" does (Q18; MATLAB's ``interp1`` extrapolates them by
  default): not beyond a profile's own values, nor across a level without a
  value; with ``extrapolate``, beyond the profile's heights where linear
  extrapolation from its two end values has one.
- ``extrapolate`` (bool, [False]): extrapolate beyond each profile's heights
  (any method).
- ``dx`` (bool, [False]): also return ``dx``, the distance from the previous
  profile at each grid level.
- ``like`` (Dataset, None): grid with exactly the settings ``like`` was
  gridded with (its ``gridding`` attribute). No other option may be given,
  and ``ds`` must have exactly the native latitude, longitude, time and
  altitude that ``like`` was gridded from (same SHA-256 hash, see
  ``gridding``), e.g. a model sampled at the observations' positions.

Removed points: the gridder follows the loader's ``keep_outliers`` (from the
input's ``options`` attribute; False if not recorded; with ``like``, the one
recorded in ``like``'s ``gridding``, so a sampled model is masked exactly as
the observations were, whatever its own ``options``). Without it, a grid
point that a removed native point contributes to, or that fails a check on
the grid, is NaN in every variable (positions and ``altitude`` too); with
it, values are kept and the states set.

**Output**: an ``xarray.Dataset`` in the profile format, with dimensions
``profile`` (as the input) and ``level`` (the height scale):

- ``altitude``: the height scale, km (NaN at removed points); its comment
  names the native heights it was interpolated from;
- every other (profile, level) variable of the input interpolated to the
  height scale (see Science); ``time`` as ``datetime64[us]``, to the
  nearest millisecond; other ``datetime64`` variables (e.g. a sampled
  model's ``model_time``) by nearest, as ``datetime64[us]`` (NaT where there
  is no value); ``longitude`` in [-180, 180];
- SABER ``line_of_sight_azimuth`` and ``yaw_mode`` (``saber_los``), one value
  per profile: repeated over the grid's levels, not interpolated or removed
  (the instrument's ``per_profile`` in ``obs.limb.INSTRUMENTS``, the table
  the loader uses too);
- ``dx`` (with ``dx``): km, great-circle distance from the previous profile
  at the same level (``geodesy.haversine``); NaN for the first profile;
- variables not on the profile grid (``original_files``, per-profile table
  columns, ``ignore_non_modal`` extras): unchanged.

Data states (``data.states``): the native states are decoded from the
input's ``*_flag`` variables (a point has a state if any variable's flag has
it). Each state of a point removed as bad (``bad_geolocation``,
``outside_physical_range``, ``instrument_flag``) and each qualified one
(``a_priori_dominated``, ``qc_incomplete``) is given to every grid point the
native point contributes to (spread with the interpolation method; pchip,
spline and makima as linear, Q18; with ``keep_outliers``, the influence of
a kept bad point beyond its neighbouring levels is not marked: pchip's
reaches 2 intervals, makima's 3, spline's the whole profile). The grid
points are then checked again: ``outside_requested_range`` (outside the
height scale), ``bad_geolocation`` and ``outside_physical_range``
(interpolated temperature < 100 K, or > 400 K below 100 km). With
``extrapolate``, points outside a profile's own heights are
``extrapolated`` (where they have a value). Every other NaN is ``missing``
between the profile's first and last value, ``no_observation`` outside.
``origin`` is the input's; pressure of "mixed" origin (estimated from
height in some files) becomes "derived", "mixed" or "retrieved" by the grid
points interpolated mostly (weight > 0.5) from estimated values, which are
marked ``derived``; variables of "derived" origin are ``derived`` at every
value.

Attributes: those of the input (``options`` stays the loader's call),
with ``state_counts`` recounted, ``dx`` taken out of ``availability`` when
returned, and ``gridding`` (JSON): ``{"gridder": "grid_limb_sounders",
"version": 1, "settings": {"height_scale": [...], "interp_type": ...,
"extrapolate": ..., "dx": ...}, "native": {"geolocation_sha256": ...,
"shape": [profiles, levels], "keep_outliers": ...}}``; ``height_scale`` is
the grid after ``height_range``. The hash is of the native latitude,
longitude, time (integer microseconds) and altitude, NaN and -0.0 made
canonical.

Science
-------
- Interpolation to the height scale: each profile separately, in height,
  linear by default (``matlab_compat.interp1``); only levels with finite,
  distinct heights are used, and profiles with fewer than three are NaN.
  Extras (``additional_vars``) and MLS ``altitude_source`` whose values are
  all whole numbers (flags, counts) use nearest-neighbour instead.
  Longitudes are unwrapped along each profile before interpolating and
  wrapped back afterwards, so profiles crossing the dateline interpolate
  correctly; so are azimuths (Aeolus ``line_of_sight_azimuth``) in a
  profile crossing north, wrapped back to 0-360. Pressure is interpolated
  in log(pressure) [C-R3] (exact for an isothermal layer in geopotential
  height; in geometric height within about 5e-6 relative for 1 km levels),
  except with ``nearest``, ``next`` or ``previous``; pressures <= 0 become
  NaN. (Linear interpolation, as before 2026-11-25, overestimated it
  between levels: Q6 in ``docs/quirks.md``.)
- Removed points (Q13): the loader sets a native point failing its checks
  to NaN in every variable but height, so every height interpolated from it
  is NaN too, with its state, rather than a plausible blend of good and bad
  values; the interpolated values are then checked again.

Origin
------
Moved unchanged in arithmetic from ``obs/limb.py`` (the interpolation of
``load_limb_sounders`` before the split), a port of the interpolation step
of ``get_limbsounders.m`` (uobGravWaves/MultiInstrumentFunctions, commit
78eef78; C. Wright, with changes by Claude), the group's own code, with the
Python changes Q6, Q13 and Q18 (``docs/quirks.md``). The ``gridding`` record
and ``like=`` are new code.

Validation
----------
``tests/test_limb_matlab.py``: the private layers ``_load_limb_arrays`` then
``_grid_arrays`` against the MATLAB reference outputs (tolerances in that
test). ``tests/test_grid_limb.py``: options, ``like=``, refusals, states.
On 2026-12-04, the outputs of ``load_limb_sounders`` before the split
(HIRDLS, SABER, MLS, MIPAS, GNSS, ACE, SOFIE, LIMS, Aeolus, ROMEX, the
sampler; default and option cases) were compared with
``grid_limb_sounders(load_limb_sounders(...))``; the differences are those
of ``docs/design/gridding.md`` section 8.

Status
------
Proposal (design of 2026-12-04). The interpolation matched the MATLAB
reference outputs as part of ``load_limb_sounders`` (see its docstring).
AI-moved (Claude); not yet reviewed line by line.

Usage
-----
>>> from atmosgw.curate.obs import load_limb_sounders  # doctest: +SKIP
>>> from atmosgw.curate.grid import grid_limb_sounders  # doctest: +SKIP
>>> obs = load_limb_sounders("2007-01-01", "HIRDLS")  # doctest: +SKIP
>>> obs_g = grid_limb_sounders(obs)  # doctest: +SKIP
>>> model_g = grid_limb_sounders(model, like=obs_g)  # doctest: +SKIP
"""

import warnings

import numpy as np
import pandas as pd
import xarray as xr

from atmosgw.curate.data import states
from atmosgw.curate.grid._common import (
    SAMPLER_NEAREST,
    SAMPLER_SMALLER,
    check_native,
    distance_to_previous,
    gridding_attr,
    gridding_settings,
    interpolated_altitude_attrs,
    is_whole_numbers,
    loader_keep_outliers,
    native_record,
    numbers_to_times,
    other_times,
    times_to_numbers,
    warn_dropped_heights,
)
from atmosgw.curate.matlab_compat import unwrap_rows, wrap_to_pi
from atmosgw.curate.matlab_time import datenum_to_datetime, datetime_to_datenum
from atmosgw.curate.obs._common import check_flags, outside_physical_range
from atmosgw.curate.obs.limb import INSTRUMENTS
from atmosgw.curate.profiles import (
    OUTPUT_NAMES,
    interpolate_profiles,
    interpolation_plan,
    mask_points,
    state_flags,
)

_NAME = "grid_limb_sounders"
_GEOLOCATION = ("latitude", "longitude", "time", "altitude")  # hashed, for like=
_PIECEWISE = ("linear", "nearest", "next", "previous")  # (the others: pchip ...)
_ANGLES = ("LOSAz",)  # azimuths in degrees, interpolated on the circle
# native states given to the grid points a point contributes to: those of
# points removed as bad, and the qualified ones (derived: by the origin)
_SPREAD = tuple(s.name for s in states.STATES if s.group == "removed as bad"
                or (not s.no_value and s.name != "derived"))
_MATLAB_NAMES = {out: name for name, out in OUTPUT_NAMES.items()}
_DX_ATTRS = {"units": "km",
             "long_name": "great-circle distance from the previous profile, same level"}


def grid_limb_sounders(ds, *, height_scale=None, height_range=None, interp_type=None,
                       extrapolate=None, dx=None, like=None):
    # (the module docstring, so that help(grid_limb_sounders) shows it all)
    check_native(ds, "profile", _NAME)
    native = native_record(ds, _GEOLOCATION)
    given = gridding_settings(_NAME, {"height_scale": height_scale,
                                      "height_range": height_range,
                                      "interp_type": interp_type,
                                      "extrapolate": extrapolate, "dx": dx},
                              like, native)
    settings = _resolve(given)
    # instrument facts, from the loader's table (by the instrument attribute)
    info = INSTRUMENTS.get(ds.attrs.get("instrument"), {})
    if "height_scale" not in given and "default_grid_warning" in info:
        warnings.warn(info["default_grid_warning"], UserWarning, stacklevel=2)
    warn_dropped_heights(ds, settings["height_scale"], stacklevel=2)
    native["keep_outliers"] = loader_keep_outliers(ds, like)
    data, masks = _from_dataset(ds)
    data, masks = _grid_arrays(data, masks, settings, native["keep_outliers"],
                               info.get("per_profile", ()),
                               other_times(ds, ("profile", "level")))
    return _to_dataset(ds, data, masks, settings, native)


def _grid_arrays(data, masks, settings, keep_outliers=False, per_profile=(),
                 nearest=()):
    """
    The interpolation of load_limb_sounders before the split, step for step:
    returns (data, masks) on the height scale.

    data: native arrays with the MATLAB names and datenum times, as
    _load_limb_arrays returns them (consumed: entries are removed as they are
    interpolated, to save memory); masks: their state masks ({state:
    [profiles x levels] bool}; those of _SPREAD are used); settings: as
    _resolve returns; keep_outliers: as the loader did; per_profile: names of
    variables of one value per profile, repeated over levels; nearest: names
    of variables interpolated by nearest whatever their values (datetime64
    variables but time, as microseconds: other_times). Used by
    grid_limb_sounders, and, after _load_limb_arrays, compared directly with
    the MATLAB reference outputs by the tests.
    """
    height_scale = settings["height_scale"]
    lat_shape = np.shape(data["Lat"])
    # variables not on the [profiles x levels] grid of Lat are left untouched
    skip = [name for name, value in data.items()
            if isinstance(value, (list, pd.DataFrame))
            or np.shape(value)[:2] != lat_shape]
    repeat = {name: data.pop(name) for name in per_profile if name in data}
    alt = data["Alt"]
    # the height-only part of the interpolation, once for every variable
    # (the same arithmetic as computing it per variable: identical results)
    plan = interpolation_plan(alt, height_scale)
    # the native points' states reach the heights interpolated from them
    # (Q13); pchip, spline and makima give values only where linear
    # interpolation does (Q18), so their states are spread linearly
    method = settings["interp_type"].lower()
    reach = method if method in _PIECEWISE else "linear"
    extrap = True if settings["extrapolate"] else None
    contributed = {}
    for state in _SPREAD:
        if state in masks and np.any(masks[state]):
            spread = interpolate_profiles(alt, np.asarray(masks[state]).astype(float),
                                          height_scale, reach, extrap, plan)
            contributed[state] = np.nan_to_num(spread) != 0

    # unwrap longitudes along each profile (finite values only), so that
    # interpolation is safe across the dateline
    lon = unwrap_rows(np.deg2rad(np.asarray(data["Lon"], dtype=float)))
    # heights outside each profile's own heights: extrapolated (data state)
    extrapolated = None
    if settings["extrapolate"] and np.size(alt):
        alt_in = np.asarray(alt, dtype=float)
        with warnings.catch_warnings():  # (all-NaN profiles: no extrapolation)
            warnings.simplefilter("ignore", RuntimeWarning)
            low, high = np.nanmin(alt_in, axis=1), np.nanmax(alt_in, axis=1)
        extrapolated = ((height_scale[None, :] < low[:, None])
                        | (height_scale[None, :] > high[:, None]))
    # azimuths (degrees, 0-360): profiles crossing north unwrapped, so 359
    # and 1 interpolate to 0, not 180 (Aeolus files held: 99.7-260.3
    # degrees, none cross); wrapped back below
    crossing = {}
    for name in _ANGLES:
        if name in data and name not in skip:
            data[name], crossing[name] = _unwrap_crossing_rows(data[name])
    new = {}
    for name in list(data):
        value = data.pop(name)  # (each input freed once done: memory)
        if name == "Lon":
            value, lon = lon, None
        if name in skip:
            new[name] = value
        elif name == "Alt":
            new[name] = np.tile(height_scale, (lat_shape[0], 1))
        else:
            new[name] = _interpolate(name, value, alt, settings, extrap, plan,
                                     name in nearest)
    data = new
    data["Lon"] = np.rad2deg(wrap_to_pi(data["Lon"]))
    for name, rows in crossing.items():
        if rows.any():
            data[name][rows] = np.mod(data[name][rows], 360.0)

    # why grid points are bad (data states, recorded with keep_outliers too):
    # the checks on the grid, and the states of the native points used
    masks = _grid_outliers(data, height_scale)
    for state, reached in contributed.items():
        masks[state] = masks[state] | reached if state in masks else reached
    bad = np.logical_or.reduce([mask for state, mask in masks.items()
                                if states.state(state).no_value])
    if extrapolated is not None:
        masks["extrapolated"] = extrapolated
    if not keep_outliers:
        data = mask_points(data, bad, skip, copy=False)  # (in place: memory)

    for name, value in repeat.items():  # (one value per profile)
        data[name] = _repeat_levels(value, height_scale.size)
    if settings["dx"]:
        data["dx"] = distance_to_previous(data["Lat"], data["Lon"], 0)
    return data, masks


# supporting functions


def _resolve(options):
    """The gridding settings: options (those given) with the defaults filled
    in, and height_scale clipped to height_range and checked."""
    options = {"height_range": (0, np.inf), "interp_type": "linear",
               "extrapolate": False, "dx": False, **options}
    check_flags(options, ("extrapolate", "dx"))
    if options.get("height_scale") is None:
        height_scale = np.arange(18, 60.5, 0.5)
    else:
        height_scale = np.asarray(options["height_scale"], dtype=float).ravel()
    for label, values in (("height_scale", height_scale),
                          ("height_range", options["height_range"])):
        if not np.all(np.asarray(values, dtype=float) >= 0):
            raise ValueError(f"{label} must be >= 0.")
    height_range = tuple(float(h) for h in options["height_range"])
    clipped = height_scale[(height_scale >= min(height_range))
                           & (height_scale <= max(height_range))]
    if clipped.size == 0:
        raise ValueError(
            f"height_range {height_range} leaves no heights of the height scale "
            f"({height_scale.min():g} to {height_scale.max():g} km): widen it, or "
            "give height_scale.")
    return {"height_scale": clipped, "interp_type": options["interp_type"],
            "extrapolate": bool(options["extrapolate"]), "dx": bool(options["dx"])}


def _flagged(ds):
    """The data variables of ds (those with a state flag), in flag order."""
    return [name[:-5] for name in ds.data_vars
            if name.endswith("_flag") and name[:-5] in ds.data_vars]


def _from_dataset(ds):
    """
    (data, masks) of a native Dataset: its (profile, level) variables, data
    variables or coordinates, as arrays with the MATLAB names (times as
    datenums), as _load_limb_arrays returns them, and the native masks of
    the _SPREAD states (a point has a state if any variable's flag has it).
    Pressure of "mixed" origin also gives PresEstimated (1 at its derived
    points), as the loader made it.
    """
    flagged = _flagged(ds)
    flags = {f"{name}_flag" for name in flagged}
    data = {}
    for name, var in ds.variables.items():
        if var.dims[:2] == ("profile", "level") and name not in flags:
            value = var.values
            if name == "time":
                value = datetime_to_datenum(value)
            elif value.dtype.kind == "M":  # (other times: microseconds, by nearest)
                value = times_to_numbers(value)
            data[_MATLAB_NAMES.get(name, name)] = value
    masks = {}
    for state in _SPREAD:
        found = [np.any(states.has_state(ds[flag].values, state),
                        axis=tuple(range(2, ds[flag].ndim))) for flag in flags]
        if found and np.logical_or.reduce(found).any():
            masks[state] = np.logical_or.reduce(found)
    if "pressure" in flagged and ds["pressure"].attrs.get("origin") == "mixed":
        data["PresEstimated"] = states.has_state(ds["pressure_flag"].values,
                                                 "derived").astype(float)
    return data, masks


def _interpolate(name, value, alt, settings, extrap, plan, nearest=False):
    """One variable [profiles x levels (x ...)] interpolated to the height
    scale, as described in Science (by nearest if nearest)."""
    height_scale = settings["height_scale"]
    method = settings["interp_type"]
    # (extras, by their names in the files, and MLS altitude_source)
    extra = name == "AltSource" or (name not in OUTPUT_NAMES
                                    and name != "PresEstimated")
    if name in SAMPLER_SMALLER and not nearest:
        return _smaller_of_neighbours(value, alt, height_scale, extrap, plan)
    if nearest or name in SAMPLER_NEAREST or (extra and is_whole_numbers(value)):
        method = "nearest"  # flags and counts keep valid values
    # pressure in log(pressure) [C-R3], except for methods that only pick
    # existing values; pressures <= 0 have no log: NaN
    log_pres = name == "Pres" and method.lower() not in ("nearest", "next",
                                                         "previous")
    if log_pres:
        value = np.asarray(value)  # (keeps float32 as MATLAB)
        with np.errstate(invalid="ignore", divide="ignore"):
            value = np.log(np.where(value > 0, value, np.nan))
    out = interpolate_profiles(alt, value, height_scale, method, extrap, plan)
    if method.lower() not in _PIECEWISE:
        # pchip, spline and makima: values only where linear interpolation
        # gives one (Q18): not beyond a variable's own finite values unless
        # extrapolate (MATLAB's interp1 extrapolates them by default), and not
        # across a level with no value (they drop NaN samples and bridge it)
        linear = interpolate_profiles(alt, value, height_scale, "linear", extrap,
                                      plan)
        out = np.where(np.isnan(linear), np.nan, out)
    if log_pres:
        out = np.exp(out)
    return out


def _smaller_of_neighbours(value, alt, height_scale, extrap, plan):
    """value at the heights: the smaller of the two native samples either
    side, or the one sample where a height coincides with it; NaN wherever
    linear interpolation gives NaN, and the nearest sample where it
    extrapolates (SAMPLER_SMALLER)."""
    def at(kind):
        return interpolate_profiles(alt, value, height_scale, kind, extrap, plan)
    linear, nearest = at("linear"), at("nearest")
    smaller = np.minimum(at("previous"), at("next"))  # (one sample: itself)
    return np.where(np.isnan(linear), np.nan,
                    np.where(np.isnan(smaller), nearest, smaller))


def _grid_outliers(data, height_scale):
    """[profiles x levels] masks of grid points outside physical or requested
    limits, by data state: bad_geolocation, outside_requested_range (heights
    outside the height scale) and outside_physical_range (temperature; all
    False without Temp)."""
    lat, lon, alt = (np.asarray(data[k]) for k in ("Lat", "Lon", "Alt"))
    none = np.zeros(lat.shape, dtype=bool)
    with np.errstate(invalid="ignore"):
        return {
            "bad_geolocation": (lat < -90) | (lat > 90) | (lon < -180) | (lon > 180),
            "outside_requested_range": ((alt < height_scale.min())
                                        | (alt > height_scale.max())),
            "outside_physical_range": (outside_physical_range(data["Temp"], alt)
                                       if "Temp" in data else none),
        }


def _unwrap_crossing_rows(value):
    """(value, rows): an angle array [profiles x levels] (degrees) with the
    profiles whose successive finite values jump by more than 180 degrees
    unwrapped (others unchanged, bit for bit), and those profiles (bool)."""
    array = np.asarray(value)
    rows = np.zeros(array.shape[0], dtype=bool)
    for k, row in enumerate(array):
        finite = row[np.isfinite(row)]
        rows[k] = finite.size > 1 and np.any(np.abs(np.diff(finite)) > 180)
    if not rows.any():
        return value, rows  # (the usual case: untouched)
    out = np.array(array, dtype=array.dtype if array.dtype.kind == "f" else float)
    for k in np.flatnonzero(rows):
        finite = np.isfinite(out[k])
        out[k, finite] = np.unwrap(out[k, finite], period=360.0)
    return out, rows


def _repeat_levels(value, n_levels):
    """Each profile's value (its first level's) repeated over n_levels."""
    value = np.asarray(value)
    first = (value[:, :1] if value.shape[1] else
             np.full((value.shape[0], 1), np.nan if value.dtype.kind == "f" else 0,
                     dtype=value.dtype))
    return np.repeat(first, n_levels, axis=1)


def _origin(origin, value, estimated):
    """(origin, points to mark derived or None) of a gridded data variable
    from its native origin: "derived" stays so at every value; "mixed"
    (pressure estimated from height in some files) becomes "derived" or
    "mixed" by the points estimated (bool), or "retrieved" if none is."""
    finite = np.isfinite(value)
    if origin == "derived":
        return "derived", finite
    if origin == "mixed" and estimated is not None:
        estimated = estimated & finite
        if estimated.any():
            return ("derived" if estimated.sum() == finite.sum() else "mixed",
                    estimated)
        return "retrieved", None
    return origin, None


def _to_dataset(ds, data, masks, settings, native):
    """The gridded arrays as a Dataset with the variables and attributes of
    ds (see the module docstring)."""
    lat_shape = np.shape(data["Lat"])
    flagged = _flagged(ds)
    flags = {f"{name}_flag" for name in flagged}
    variables, coords = {}, {}
    for name, var in ds.variables.items():
        target = coords if name in ds.coords else variables
        if name in flags:
            continue  # (made again below)
        if var.dims[:2] != ("profile", "level"):
            target[name] = var  # (not on the profile grid: unchanged)
            continue
        value = data[_MATLAB_NAMES.get(name, name)]
        if name == "time":
            value = datenum_to_datetime(value, "ms")
        elif var.dtype.kind == "M":
            value = numbers_to_times(value)
        attrs = (interpolated_altitude_attrs(var.attrs) if name == "altitude"
                 else dict(var.attrs))
        target[name] = (var.dims, value, attrs)
    if settings["dx"]:
        variables["dx"] = (("profile", "level"), data["dx"], dict(_DX_ATTRS))

    estimated = data.get("PresEstimated")
    flags_by_variable = {}
    for name in flagged:
        dims, value, attrs = variables[name]
        flag = state_flags(value, lat_shape, masks)
        origin, derived = _origin(attrs.get("origin"), value,
                                  estimated > 0.5 if name == "pressure"
                                  and estimated is not None else None)
        if derived is not None:
            states.set_state(flag, derived, "derived")
        attrs["origin"] = origin
        if f"{name}_uncertainty" in variables:  # (NaN wherever the value is)
            u_dims, u_value, u_attrs = variables[f"{name}_uncertainty"]
            variables[f"{name}_uncertainty"] = (
                u_dims, np.where(np.isnan(value), np.nan, u_value), u_attrs)
        variables[f"{name}_flag"] = (dims, flag, states.flag_attrs())
        flags_by_variable[name] = flag

    attrs = dict(ds.attrs)
    if settings["dx"]:
        availability = states.parse_availability(attrs.get("availability", ""))
        availability.pop("dx", None)
        attrs["availability"] = states.format_availability(availability)
    attrs["state_counts"] = states.counts_text(flags_by_variable)
    attrs["gridding"] = gridding_attr(_NAME, settings, native)
    return xr.Dataset(variables, coords=coords, attrs=attrs)


grid_limb_sounders.__doc__ = __doc__

__all__ = ["grid_limb_sounders"]
