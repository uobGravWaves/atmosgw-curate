"""
Conversions between the common data formats: ``to_profiles`` relabels gridded
3-D swaths and time-height series as profiles, so that profile tools
(sampler, detrending, Fuse) can use them. Radiosondes are gridded to profiles
by ``grid_trajectories``. Formats: docs/formats.md.
"""

import warnings

import numpy as np
import xarray as xr

from atmosgw.curate.atmosphere import height_to_pressure
from atmosgw.curate.data import states
from atmosgw.curate.data.formats import FORMATS, WIND_NAMES

_PER_PROFILE = ("granule", "granule_day", "segment", "source_row")


def to_profiles(ds):
    """
    A gridded 3-D swath or a time_height series as a Dataset in the profile
    format.

    ds : xarray.Dataset
        "swath" (gridded by ``grid_nadir_sounders``; native or 2-D swaths
        raise ValueError): one profile per (along, cross) point,
        p = along * n_cross + cross; per-profile ``swath_along``,
        ``swath_cross`` (1-based), ``granule``, ``granule_day``, ``segment``.
        "time_height": one profile per time; ``session`` kept per profile.
        Temperature is required (ValueError otherwise). Trajectories are a
        ValueError: radiosondes are gridded to profiles by
        ``grid_trajectories``.

    Returns the profile format; ``converted_from`` names the input format.
    ``pressure`` is the input's own, else estimated from altitude with the
    US Standard Atmosphere [C-R1] (``origin`` "derived", ``derived`` state).
    ``source_profile`` is ``not_provided`` for swaths; absent variables keep
    the input's ``availability`` reason. ``additional_vars`` and winds
    (time_height) are not carried, nor is anything ``detrend`` made: convert
    first, then detrend (a warning says so).

    >>> profiles = to_profiles(grid_nadir_sounders(load_nadir_sounders(
    ...     ["2007-01-01T00:00", "2007-01-01T01:00"], "AIRS")))  # doctest: +SKIP
    """
    kind = ds.attrs.get("format")
    if kind == "trajectory":
        if is_radiosondes(ds):
            raise ValueError("to_profiles takes gridded swaths and time-height "
                             "series; grid radiosondes with grid_trajectories(ds), "
                             "which returns profiles.")
        raise ValueError("to_profiles takes gridded swaths and time-height series, "
                         "not aircraft or balloon trajectories.")
    if kind not in ("swath", "time_height"):
        raise ValueError("to_profiles needs a Dataset in the 'swath' or "
                         "'time_height' format.")
    made = [str(n) for n in ds.data_vars if "detrending" in ds[n].attrs]
    if made:
        warnings.warn(f"to_profiles does not carry {', '.join(made)}: convert first, "
                      "then detrend the profiles.", stacklevel=2)
    if kind == "swath":
        return _swath_to_profiles(ds)
    return _time_height_to_profiles(ds)


def is_radiosondes(ds):
    """True for a radiosonde Dataset (``instrument`` ending in "sondes", or
    "SondeHub")."""
    instrument = str(ds.attrs.get("instrument", ""))
    return instrument.lower().endswith("sondes") or instrument == "SondeHub"


def _swath_to_profiles(ds):
    """A 3-D swath as profiles."""
    if "gridding" not in ds.attrs:
        raise ValueError("to_profiles needs a gridded swath (with a 'gridding' "
                         "attribute): grid the native swath with "
                         "atmosgw.curate.grid.grid_nadir_sounders first.")
    if "level" not in ds.dims or "temperature" not in ds:
        raise ValueError("to_profiles needs a 3-D swath (with levels).")
    n_along, n_cross = ds.sizes["along_track"], ds.sizes["cross_track"]
    n_lev = ds.sizes["level"]
    n_prof = n_along * n_cross
    pl = ("profile", "level")

    def per_point(name):  # (along, cross) -> (profile,)
        return ds[name].values.reshape(n_prof)

    def over_levels(values):  # (profile,) -> (profile, level)
        return np.repeat(values[:, None], n_lev, axis=1)

    altitude = ds["altitude"].values
    if altitude.ndim == 1:
        altitude = np.broadcast_to(altitude, (n_prof, n_lev)).copy()
    else:
        altitude = altitude.reshape(n_prof, n_lev)
    temp = ds["temperature"].values.reshape(n_prof, n_lev).copy()
    temp_flag = ds["temperature_flag"].values.reshape(n_prof, n_lev).copy()
    pressure, pressure_flag, pressure_attrs = _pressure(
        ds, altitude, np.float32, lambda name: ds[name].values.reshape(n_prof, n_lev))

    along, cross = np.meshgrid(np.arange(1, n_along + 1), np.arange(1, n_cross + 1),
                               indexing="ij")
    out = {
        "latitude": (pl, over_levels(per_point("latitude")), ds["latitude"].attrs),
        "longitude": (pl, over_levels(per_point("longitude")), ds["longitude"].attrs),
        "time": (pl, over_levels(per_point("time")), ds["time"].attrs),
        "altitude": (pl, altitude.astype(np.float64), ds["altitude"].attrs),
        "temperature": (pl, temp, ds["temperature"].attrs),
        "temperature_flag": (pl, temp_flag, ds["temperature_flag"].attrs),
        "pressure": (pl, pressure, pressure_attrs),
        "pressure_flag": (pl, pressure_flag, states.flag_attrs()),
        "swath_along": (("profile",), along.reshape(n_prof).astype(np.int32),
                        {"long_name": "along-track position in the swath (1-based)"}),
        "swath_cross": (("profile",), cross.reshape(n_prof).astype(np.int32),
                        {"long_name": "cross-track position in the swath (1-based)"}),
    }
    for name in _PER_PROFILE:
        if name in ds:
            out[name] = (("profile",), np.repeat(ds[name].values, n_cross),
                         ds[name].attrs)
    if "day_retrieval" in ds:
        out["day_retrieval"] = (("profile",), per_point("day_retrieval"),
                                ds["day_retrieval"].attrs)
    if "temperature_uncertainty" in ds:  # (supplied: kept)
        out["temperature_uncertainty"] = (pl, ds["temperature_uncertainty"].values
                                          .reshape(n_prof, n_lev).copy(),
                                          ds["temperature_uncertainty"].attrs)
    if "source_file" in ds:  # row value over cross-track positions and levels
        out["source_file"] = (pl, over_levels(np.repeat(ds["source_file"].values,
                                                        n_cross)),
                              ds["source_file"].attrs)
    result = xr.Dataset(out)
    if "original_files" in ds.coords:
        result = result.assign_coords(original_files=ds["original_files"])

    # absent tracked variables keep the swath's reason; source_profile has no
    # meaning for a swath (source_row and swath_cross locate the point)
    swath_availability = states.parse_availability(ds.attrs.get("availability", ""))
    tracked = [n for n, s in FORMATS["profile"]["variables"].items()
               if s.get("tracked") and n not in result]
    availability = {n: swath_availability.get(n, "not_requested") for n in tracked}
    for name in WIND_NAMES:  # (a swath saved before format version 2 lists none)
        if name in availability and name not in swath_availability:
            availability[name] = "not_measured"
    if "source_profile" in availability:
        availability["source_profile"] = "not_provided"
    for name in ("temperature_uncertainty", "pressure_uncertainty"):
        if name not in result:
            availability[name] = swath_availability.get(name, "not_provided")
    result.attrs = dict(ds.attrs)
    for name in ("spatial_dims", "grid_spacing_km"):
        result.attrs.pop(name, None)
    result.attrs.update({
        "format": "profile", "format_version": FORMATS["profile"]["version"],
        "converted_from": "swath",
        "availability": states.format_availability(availability),
        "state_counts": states.counts_text(
            {n: result[f"{n}_flag"].values for n in ("temperature", "pressure")}),
    })
    return result


def _time_height_to_profiles(ds):
    """A time_height Dataset (with temperature) as profiles: one per time."""
    if "temperature" not in ds:
        raise ValueError("to_profiles needs temperature (the profile format "
                         "requires it).")
    n_prof, n_lev = ds.sizes["time"], ds.sizes["level"]
    pl = ("profile", "level")

    def over_levels(values):  # (profile,) -> (profile, level)
        return np.repeat(np.asarray(values)[:, None], n_lev, axis=1)

    altitude = np.broadcast_to(ds["altitude"].values, (n_prof, n_lev)).astype(
        np.float64)
    temp = ds["temperature"].values.copy()  # (a copy: the input is not shared)
    pressure, pressure_flag, pressure_attrs = _pressure(
        ds, altitude, temp.dtype, lambda name: ds[name].values.copy())

    def site(name):  # the site position at every point
        return np.full((n_prof, n_lev), float(ds[name].values))

    out = {
        "latitude": (pl, site("latitude"), ds["latitude"].attrs),
        "longitude": (pl, site("longitude"), ds["longitude"].attrs),
        "time": (pl, over_levels(ds["time"].values), ds["time"].attrs),
        "altitude": (pl, altitude, ds["altitude"].attrs),
        "temperature": (pl, temp, ds["temperature"].attrs),
        "temperature_flag": (pl, ds["temperature_flag"].values.copy(),
                             ds["temperature_flag"].attrs),
        "pressure": (pl, pressure, pressure_attrs),
        "pressure_flag": (pl, pressure_flag, states.flag_attrs()),
    }
    own_pressure = "pressure" in ds and "pressure_flag" in ds  # (as _pressure)
    carried = ("temperature_uncertainty",) + (("pressure_uncertainty",)
                                              if own_pressure else ())
    for name in carried:
        if name in ds:
            out[name] = (pl, ds[name].values.copy(), ds[name].attrs)
    if "session" in ds:  # (a copy: the input is not shared)
        out["session"] = (("profile",), ds["session"].values.copy(),
                          ds["session"].attrs)
    for name in ("source_profile", "source_file"):  # (time,) -> (profile, level)
        if name in ds:
            out[name] = (pl, over_levels(ds[name].values), ds[name].attrs)
    result = xr.Dataset(out)
    # the files and the version each states (values only: not the site
    # coordinates)
    files = {name: ("file", ds[name].values.copy(), ds[name].attrs)
             for name in ("original_files", "original_file_version") if name in ds}
    if files:
        result = result.assign_coords(files)
    # ancillary references only to variables carried over
    for name in ("temperature", "pressure"):
        refs = str(result[name].attrs.get("ancillary_variables", "")).split()
        if refs:
            kept = [r for r in refs if r in result]
            attrs = {k: v for k, v in result[name].attrs.items()
                     if k != "ancillary_variables"}
            if kept:
                attrs["ancillary_variables"] = " ".join(kept)
            result[name].attrs = attrs

    # absent tracked variables keep the time_height reason where it has one
    th_availability = states.parse_availability(ds.attrs.get("availability", ""))
    tracked = [n for n, s in FORMATS["profile"]["variables"].items()
               if s.get("tracked") and n not in result]
    availability = {n: th_availability.get(n, "not_requested") for n in tracked}
    if "pressure_uncertainty" not in result:
        availability["pressure_uncertainty"] = "not_provided"
    if "temperature_uncertainty" not in result:
        availability["temperature_uncertainty"] = th_availability.get(
            "temperature_uncertainty", "not_provided")
    result.attrs = dict(ds.attrs)
    result.attrs.update({
        "format": "profile", "format_version": FORMATS["profile"]["version"],
        "converted_from": "time_height",
        "availability": states.format_availability(availability),
        "state_counts": states.counts_text(
            {n: result[f"{n}_flag"].values for n in ("temperature", "pressure")}),
    })
    return result


def _pressure(ds, altitude, dtype, take, by="data.convert.to_profiles"):
    """(pressure, flag, attrs): the Dataset's own (reshaped by ``take``), else
    estimated from altitude, marked derived."""
    if "pressure" in ds and "pressure_flag" in ds:
        return take("pressure"), take("pressure_flag"), dict(ds["pressure"].attrs)
    pressure = np.asarray(height_to_pressure(altitude), dtype=dtype)
    flag = states.new_flags(pressure.shape)
    states.set_state(flag, np.isfinite(pressure), "derived")
    states.set_state(flag, ~np.isfinite(pressure), "no_observation")
    return pressure, flag, {
        "units": "hPa", "standard_name": "air_pressure", "origin": "derived",
        "ancillary_variables": "pressure_flag",
        "comment": "estimated from altitude with atmosphere.height_to_pressure "
                   f"(U.S. Standard Atmosphere 1976) by {by}"}
