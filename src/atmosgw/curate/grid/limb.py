"""Grid limb-sounder profiles: interpolate each profile to a common height scale.

``grid_limb_sounders(ds, **options)`` -> Dataset in the profile format on
(``profile``, ``level``), for ``detrend`` and ``analyse_waves``. ``ds``: a
native profile Dataset (``load_limb_sounders``, or a model sampled at its
positions); other formats and gridded data are refused.

Options (None gives the value in brackets):

- ``height_scale`` (array, km; [18:0.5:60]): heights to interpolate to
  (Aeolus warns without it: its winds lie mostly below 18 km).
- ``height_range`` ((min, max) km; [(0, inf)]): clips ``height_scale``
  (UserWarning if beyond the loader's own ``height_range``: no data there).
- ``interp_type`` (str; ["linear"]): method of ``matlab_compat.interp1``;
  "pchip", "spline", "makima" give values only where "linear" does (Q18),
  and no ``*_uncertainty`` (listed ``not_provided`` in ``availability``).
- ``extrapolate`` (bool; [False]): extrapolate beyond each profile's heights.
- ``dx`` (bool; [False]): also return ``dx`` (km), the great-circle distance
  from the previous profile at each level (NaN for the first).
- ``like`` (Dataset): grid exactly as ``like`` was (its ``gridding``); no
  other option allowed, and ``ds`` must have like's native latitude,
  longitude, time and altitude (SHA-256), e.g. a model sampled there.

Each profile is interpolated separately in height, using finite distinct
heights (fewer than three: NaN). Whole-number extras and datetime64
variables use nearest; longitudes and azimuths are unwrapped across
+-180/north first; pressure is interpolated in log(pressure) [C-R3] (Q6;
<= 0 becomes NaN). ``time`` is ``datetime64[us]`` to the millisecond. SABER
per-profile ``line_of_sight_azimuth`` and ``yaw_mode`` are repeated over
levels. Variables not on the profile grid are unchanged.

Removed points (Q13): unless the loader's ``keep_outliers`` (from
``options``; with ``like``, like's), a grid point a removed native point
contributes to, or that fails the checks again on the grid (temperature
< 100 K or > 400 K below 100 km, bad position), is NaN in every variable.
Heights interpolated across native levels with no height (NaN altitude) get
``filled``. States of removed and qualified native points spread to the grid
points they affect (pchip, spline, makima as linear); ``extrapolated``,
``outside_requested_range``, ``missing`` and ``no_observation`` as in
docs/formats.md. Pressure of "mixed" origin becomes "derived", "mixed" or
"retrieved" by the points interpolated mostly from estimated values.
Attribute ``gridding`` records the settings and native hash.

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
    interpolate_uncertainty,
    interpolation_plan,
    mask_points,
    state_flags,
)

_NAME = "grid_limb_sounders"
_GEOLOCATION = ("latitude", "longitude", "time", "altitude")  # hashed, for like=
_PIECEWISE = ("linear", "nearest", "next", "previous")  # (the others: pchip ...)
_ANGLES = ("LOSAz",)  # azimuths in degrees, interpolated on the circle
_UNCERTAINTY_GRIDDING = ("independent errors: sqrt((1-t)^2 s0^2 + t^2 s1^2) with the "
                         "linear interpolation weight t (exact for interp_type "
                         "'linear'; nearest, next and previous copy the sample's)")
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
    """(data, masks) on the height scale; compared directly with the MATLAB
    reference outputs by the tests.

    data: native arrays with MATLAB names and datenum times, as
    _load_limb_arrays returns them (consumed to save memory); masks: {state:
    [profiles x levels] bool} (_SPREAD used); settings: from _resolve;
    keep_outliers: as the loader; per_profile: names repeated over levels;
    nearest: names interpolated by nearest (datetime64 but time, as microseconds).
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
    # heights bridged across native levels with no height: filled (stress D1)
    bridged = _bridged_heights(alt, height_scale)
    if bridged.any():
        masks["filled"] = masks.get("filled", False) | bridged
    if extrapolated is not None:  # (with the native points' own, if any)
        masks["extrapolated"] = masks.get("extrapolated", False) | extrapolated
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
    """(data, masks) of a native Dataset, as _load_limb_arrays returns them, with
    the native masks of the _SPREAD states (any variable's flag). "mixed"
    pressure also gives PresEstimated.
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
    """One variable [profiles x levels (x ...)] on the height scale."""
    height_scale = settings["height_scale"]
    method = settings["interp_type"]
    # (extras, by their names in the files, and MLS altitude_source)
    extra = name == "AltSource" or (name not in OUTPUT_NAMES
                                    and name != "PresEstimated")
    if (OUTPUT_NAMES.get(name, "").endswith("_uncertainty") and not nearest
            and method.lower() not in ("nearest", "next", "previous")):
        return interpolate_uncertainty(alt, value, height_scale, extrap, plan)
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
    """The smaller of the two native samples either side of each height (the
    sample itself at a coincident height); NaN where linear gives NaN, nearest
    where it extrapolates (SAMPLER_SMALLER).
    """
    def at(kind):
        return interpolate_profiles(alt, value, height_scale, kind, extrap, plan)
    linear, nearest = at("linear"), at("nearest")
    smaller = np.minimum(at("previous"), at("next"))  # (one sample: itself)
    return np.where(np.isnan(linear), np.nan,
                    np.where(np.isnan(smaller), nearest, smaller))


def _grid_outliers(data, height_scale):
    """[profiles x levels] masks by state: bad_geolocation,
    outside_requested_range, outside_physical_range (all False without Temp).
    """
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


def _bridged_heights(alt, height_scale):
    """[profiles x heights] True strictly between two finite heights of a
    profile (next to each other in level order) that have levels with no
    height (NaN) between them: values there are interpolated across the hole.
    """
    alt = np.asarray(alt, dtype=float)
    out = np.zeros((alt.shape[0], height_scale.size), dtype=bool)
    finite = np.isfinite(alt)
    if not finite.any():
        return out
    n_lev = alt.shape[1]
    first = np.argmax(finite, axis=1)
    last = n_lev - 1 - np.argmax(finite[:, ::-1], axis=1)
    holes = finite.any(axis=1) & (finite.sum(axis=1) < last - first + 1)
    for k in np.flatnonzero(holes):  # (usually none)
        index = np.flatnonzero(finite[k])
        for g in np.flatnonzero(np.diff(index) > 1):
            a, b = sorted(alt[k, index[[g, g + 1]]])
            out[k] |= (height_scale > a) & (height_scale < b)
    return out


def _unwrap_crossing_rows(value):
    """(value, rows): angles [profiles x levels] (degrees) with profiles jumping
    by more than 180 degrees unwrapped (others bit for bit unchanged), and those
    profiles (bool).
    """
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
    """(origin, points to mark derived or None) of a gridded variable: "derived"
    stays; "mixed" becomes "derived", "mixed" or "retrieved" by the estimated
    points (bool).
    """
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
    """The gridded arrays as a Dataset with the variables and attributes of ds."""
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
    dropped_uncertainty = settings["interp_type"].lower() not in _PIECEWISE
    no_uncertainty = []
    for name in flagged:
        dims, value, attrs = variables[name]
        flag = state_flags(value, lat_shape, masks)
        origin, derived = _origin(attrs.get("origin"), value,
                                  estimated > 0.5 if name == "pressure"
                                  and estimated is not None else None)
        if derived is not None:
            states.set_state(flag, derived, "derived")
        attrs["origin"] = origin
        if f"{name}_uncertainty" in variables and dropped_uncertainty:
            # pchip, spline and makima weight more than the two neighbouring
            # samples (spline weights can be negative), so the linear-weight
            # formula is wrong for them: no uncertainty rather than a wrong one
            del variables[f"{name}_uncertainty"]
            attrs["ancillary_variables"] = " ".join(
                v for v in str(attrs.get("ancillary_variables", "")).split()
                if v != f"{name}_uncertainty")
            note = (f"{name}_uncertainty dropped: interp_type "
                    f"{settings['interp_type']!r} has no independent-error "
                    "propagation (linear, nearest, next and previous do)")
            attrs["comment"] = (f"{attrs['comment']}; {note}"
                                if attrs.get("comment") else note)
            no_uncertainty.append(f"{name}_uncertainty")
        if f"{name}_uncertainty" in variables:  # (NaN wherever the value is)
            u_dims, u_value, u_attrs = variables[f"{name}_uncertainty"]
            u_attrs = dict(u_attrs, gridding=_UNCERTAINTY_GRIDDING)
            variables[f"{name}_uncertainty"] = (
                u_dims, np.where(np.isnan(value), np.nan, u_value), u_attrs)
        variables[f"{name}_flag"] = (dims, flag, states.flag_attrs())
        flags_by_variable[name] = flag

    attrs = dict(ds.attrs)
    availability = states.parse_availability(attrs.get("availability", ""))
    if settings["dx"]:
        availability.pop("dx", None)
    availability.update({name: "not_provided" for name in no_uncertainty})
    if settings["dx"] or no_uncertainty:
        attrs["availability"] = states.format_availability(availability)
    attrs["state_counts"] = states.counts_text(flags_by_variable)
    attrs["gridding"] = gridding_attr(_NAME, settings, native)
    return xr.Dataset(variables, coords=coords, attrs=attrs)


grid_limb_sounders.__doc__ = __doc__

__all__ = ["grid_limb_sounders"]
