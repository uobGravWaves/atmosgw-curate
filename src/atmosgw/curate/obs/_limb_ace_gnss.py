"""Limb-sounder reader for ACE-FTS (``load_ace``), and for GNSS radio occultation and
"Misc" MATLAB day files (port of ``module_load_ACE_GNSS.m``).

ACE is the provider's netCDF file of the whole mission
(``ACEFTS_L2_v5p3_GLC.nc``; newest version below the dataset folder).

GNSS and Misc: one file per day of [profile x level] arrays (``Lat``, ``Lon``,
``Temp``; Misc ``Alt``, ``Time``; GNSS ``MSL_alt`` and a
``MetaData`` table). GNSS: ``merged_ro_yyyy_ddd.nc`` only, made by
scripts/make_gnss_ro.py (pressure in hPa, one copy per occultation; the old
MATLAB ``.mat`` files are no longer read). Without ``Pres``, pressure is from
``Alt`` (``height_to_pressure``). Files not at their usual path are searched
for by name below the dataset folder; Misc: first match of
``*<identifier>*<yyyy>d<ddd>*.mat`` or ``.nc`` below ``misc_path``, read by
its extension (netCDF: ``read_misc_netcdf``).
"""

import math
import os
import re

import numpy as np

from atmosgw.curate.atmosphere import height_to_pressure
from atmosgw.curate.matlab_time import datenum, datetime_to_datenum
from atmosgw.curate.obs._common import (
    choose_file,
    day_label,
    find_in,
    locate,
    note,
    note_sources,
    note_version,
    record,
    year_and_day,
)
from atmosgw.curate.obs._limb_tools import (
    VERSION_IN_NAME,
    conform_vars,
    loop_days,
    newest_version,
    note_estimated_pres,
    record_if_empty,
)
from atmosgw.curate.profiles import concat_profiles
from atmosgw.curate.readers import read_mat, read_netcdf


def load(settings, inst_info, var_names):
    """Read all days; returns (data, file_list). Arguments: see limb.py."""
    instrument = settings["instrument"]
    if instrument == "ACE":
        return load_ace(settings, inst_info, var_names)
    sources = {name: name for name in ("Lat", "Lon", "Temp", "Pres", "Alt", "Time")}
    if instrument == "GNSS":
        sources.update(Alt="MSL_alt", Time="MetaData.time")
    note_sources(inst_info, sources)

    def find_file(day):
        year, doy = year_and_day(day)
        # (the usual yyyy/ folder, else anywhere below the dataset folder)
        if instrument == "GNSS":
            name = f"merged_ro_{year:04d}_{doy:03d}.nc"
            return locate(inst_info, os.path.join(inst_info["path"], f"{year:04d}",
                                                  name), name, day_label(day))
        stem = f"*{inst_info['identifier']}*{year:04d}d{doy:03d}*"
        found = find_in(inst_info, f"{stem}.mat{os.pathsep}{stem}.nc")
        return choose_file(found, inst_info, day_label(day))

    def read_file(path, file_count, day):
        if instrument == "GNSS":
            inst_data = read_gnss_netcdf(path)
        elif not path.lower().endswith(".mat"):
            inst_data = read_misc_netcdf(path)
        else:
            inst_data = read_mat(path)
        rows = np.arange(np.shape(inst_data["Lat"])[0])  # file rows (0-based)
        note_version(inst_info, path, file_version(instrument, inst_data))
        needed = (("Lat", "Lon", "Temp", "MSL_alt", "MetaData")
                  if instrument == "GNSS" else ("Lat", "Lon", "Temp", "Alt", "Time"))
        for name in needed:
            if name not in inst_data and name in var_names + ["MSL_alt", "MetaData"]:
                raise KeyError(f"Variable {name} not found in {path}")
        estimated = "Pres" not in inst_data
        if estimated:  # (GNSS heights: MSL_alt, one row)
            heights = inst_data["MSL_alt"] if instrument == "GNSS" else inst_data["Alt"]
            inst_data["Pres"] = height_to_pressure(np.asarray(heights, dtype=float))
            note_estimated_pres(inst_info)
        # which points have estimated pressure (asked for by the core, for the
        # output's data states; not in the MATLAB)
        inst_data["PresEstimated"] = np.full(np.shape(inst_data["Pres"]),
                                             float(estimated))

        store = {}
        for name in var_names:
            computed = ("Alt", "Time", "SourceProf", "SourceFile")
            if name not in computed and name not in inst_data:
                raise KeyError(f"Variable {name} not found in {path}")
            if name == "Time":
                if instrument == "GNSS":
                    time = np.asarray(inst_data["MetaData"]["time"], dtype=float)
                    n_lev = np.shape(inst_data["Lat"])[1]
                    store["Time"] = np.tile(time.reshape(-1, 1), (1, n_lev))
                else:
                    store["Time"] = inst_data["Time"]
            elif name == "Alt":
                if instrument == "GNSS":
                    n_prof = np.shape(inst_data["Lat"])[0]
                    store["Alt"] = np.tile(inst_data["MSL_alt"], (n_prof, 1))
                else:
                    store["Alt"] = inst_data["Alt"]
            elif name == "SourceProf":
                n_lev = np.shape(store["Lat"])[1]
                profile = (rows + 1).astype(np.float32)  # 1-based row in the file
                store["SourceProf"] = np.tile(profile.reshape(-1, 1), (1, n_lev))
            elif name == "SourceFile":
                store["SourceFile"] = np.ones_like(store["SourceProf"]) * file_count
            else:
                store[name] = inst_data[name]
        shape = np.shape(store["Lat"])
        for name in ("Alt", "Pres", "PresEstimated"):  # (one row: per level)
            if name in store and np.shape(store[name]) == (1,) + shape[1:]:
                store[name] = np.tile(store[name], (shape[0], 1))
        for name in ("Lon", "Temp", "Pres", "Alt", "Time", "PresEstimated"):
            if name in store and np.shape(store[name]) != shape:
                raise ValueError(f"{path}: {name} has shape {np.shape(store[name])}, "
                                 f"not that of Lat {shape} [profiles x levels].")
        return conform_vars(store, settings)

    if instrument != "GNSS":
        return loop_days(settings, var_names, find_file, read_file, instrument,
                         inst_info)
    # GNSS day files hold the occultations whose id (start, to the minute) is on
    # that day, for every centre alike (bucket listing, 2026-12-11), while the
    # time is the reference time, which can fall after midnight: the day before
    # the start is read too, and the time window keeps what was asked for. A
    # missing or empty file is recorded for requested days only.
    first = math.floor(min(settings["time_range"]))
    last = math.floor(max(settings["time_range"]))

    def find_requested(day):
        path = find_file(day)
        if path is None and first <= day <= last:
            record(inst_info)["files_not_found"].append(day_label(day))
        return path

    def read_requested(path, file_count, day):
        out = read_file(path, file_count, day)
        if first <= day <= last:
            record_if_empty(inst_info, path, out.get("Temp"))
        return out

    shifted = dict(settings, time_range=(min(settings["time_range"]) - 1,
                                         max(settings["time_range"])))
    return loop_days(shifted, var_names, find_requested, read_requested, instrument)


def read_misc_netcdf(path):
    """A Misc netCDF day file as read_mat gives a MAT-file: every numeric
    variable, file (C) order, so dimensions (profile, level). ``Time`` with CF
    units ("... since ...") is converted to datenums; without units it is taken
    as datenums already, as in the MAT-files."""
    import netCDF4

    with netCDF4.Dataset(path) as f:
        names = [n for n, v in f.variables.items() if v.dtype.kind in "biuf"]
        time_attrs = ({a: f["Time"].getncattr(a) for a in f["Time"].ncattrs()}
                      if "Time" in f.variables else {})
    data = read_netcdf(path, names)
    for name in ("Alt", "Pres"):  # (per level: one row, as a MAT-file may give)
        if name in data and data[name].ndim == 1:
            data[name] = data[name][None, :]
    units = str(time_attrs.get("units", ""))
    if "Time" in data and "since" in units:
        time = data["Time"]
        out = np.full(time.shape, np.nan)
        finite = np.isfinite(time)
        dates = netCDF4.num2date(time[finite], units,
                                 time_attrs.get("calendar", "standard"),
                                 only_use_cftime_datetimes=False,
                                 only_use_python_datetimes=True)
        out[finite] = datetime_to_datenum(
            np.array([np.datetime64(d, "us") for d in np.ravel(dates)]))
        data["Time"] = out
    elif "Time" in data and units:
        raise ValueError(f"{path}: Time has units {units!r}; give CF units "
                         "('seconds since 2000-01-01 00:00:00') or none (MATLAB "
                         "datenums).")
    return data


def read_gnss_netcdf(path):
    """A merged GNSS netCDF day file (scripts/make_gnss_ro.py) as read_mat gives
    the old MAT-files: [profile x level] arrays, ``MSL_alt`` one row, and a
    ``MetaData`` table (time as datenums). Pressure is already hPa."""
    import netCDF4
    import pandas as pd

    names = ["Temp", "Pres", "Lat", "Lon", "Azim", "Bend_ang", "PTRes", "MSL_alt",
             "time", "ref_lat", "ref_lon", "position_from_ref"]
    data = read_netcdf(path, names)
    with netCDF4.Dataset(path) as f:
        text = {n: np.asarray(f[n][:], dtype=str)
                for n in ("occid", "mission", "receiver", "transmitter", "centre",
                          "source_atm", "source_ref")}
    out = {n: data[n]
           for n in ("Temp", "Pres", "Lat", "Lon", "Azim", "Bend_ang", "PTRes")}
    out["MSL_alt"] = data["MSL_alt"][None, :]
    # profiles placed at their reference point, at every level (data state
    # position_estimated)
    out["PositionFromRef"] = np.repeat(data["position_from_ref"][:, None],
                                       data["MSL_alt"].size, axis=1)
    out["MetaData"] = pd.DataFrame({
        "occid": text["occid"], "latitude": data["ref_lat"],
        "longitude": data["ref_lon"], "time": datenum(1970, 1, 1) + data["time"],
        "mission": text["mission"], "receiver": text["receiver"],
        "transmitter": text["transmitter"], "agency": text["centre"],
        "AtmSource": text["source_atm"], "RefSource": text["source_ref"]})
    return out


# output names -> names in the ACE netCDF file
ACE_NAMES = {"Lat": "GLC_latitude", "Lon": "GLC_longitude", "Temp": "temperature",
             "Pres": "pressure", "Alt": "altitude"}


def load_ace(settings, inst_info, var_names):
    """ACE profiles of the days asked for, in time order, from the provider's file of
    the whole mission [profile x 150 levels]; returns (data, file_list).

    Positions are per level (GLC); pressure Pa to hPa; time is that of the 30 km
    tangent point, at every level. ``SourceProf`` is the 1-based row in the file.
    Levels outside the retrieval (about 18-125 km) are a priori, and kept:
    additional variable ``temperature_fit`` is 1 where retrieved.
    """
    path = choose_file(find_in(inst_info, "ACEFTS_L2_v*p*_GLC.nc$"), inst_info,
                       "all days", newest_version(VERSION_IN_NAME["ACE"]))
    if path is None:
        record(inst_info)["files_not_found"].append("ACEFTS_L2_v*p*_GLC.nc")
        return concat_profiles([], var_names), []
    note_sources(inst_info, {**ACE_NAMES, "Time": "year, month, day, hour"})
    note(inst_info, "Pres", "file pressure in Pa / 100 (hPa)")
    note(inst_info, "Time", "time of the 30 km tangent point, used for the whole "
                            "profile")
    found = VERSION_IN_NAME["ACE"].search(os.path.basename(path))
    note_version(inst_info, path, f"v{found.group(1)}.{found.group(2)} (file name)")

    # rows on the days asked for, in time order (the file is not quite)
    date = read_netcdf(path, ["year", "month", "day", "hour"])
    time = datenum(date["year"], date["month"], date["day"]) + date["hour"] / 24
    first, last = (np.floor(t) for t in settings["time_range"])
    rows = np.flatnonzero((time >= first) & (time < last + 1))
    rows = rows[np.argsort(time[rows], kind="stable")]

    alt = read_netcdf(path, ["altitude"])["altitude"]
    # read only the file rows spanning these (the file is nearly in time order,
    # so a day is a short run of rows), then pick them
    span = (slice(int(rows.min()), int(rows.max()) + 1) if rows.size
            else slice(0, 0))
    picked = rows - span.start
    store = {}
    for name in var_names:
        if name == "Time":
            value = time[rows]
        elif name == "SourceProf":
            value = rows + 1.0
        elif name == "SourceFile":
            value = np.ones(rows.size)
        elif name == "PresEstimated":
            value = np.zeros(rows.size)
        elif name in ("Alt", "altitude"):
            value = np.tile(alt, (rows.size, 1))
        else:
            file_name = ACE_NAMES.get(name, name)
            try:
                value = read_netcdf(path, [file_name], span)[file_name][picked]
            except KeyError as error:
                raise KeyError(f"Variable {name} not found in {path}") from error
            if name == "Pres":
                value = value / 100
        if value.ndim == 1:  # (one value per profile)
            value = np.tile(value[:, None], (1, alt.size))
        store[name] = value
    return conform_vars(store, settings), [os.path.basename(path)]


_RETRIEVAL = re.compile(r"atmosphericRetrieval_[^_]+_([A-Za-z]+)_([^_]+)_")


def file_version(instrument, inst_data):
    """Data version stated: GNSS a list of centre retrieval versions (and merge
    version); Misc none."""
    if instrument != "GNSS" or "MetaData" not in inst_data:
        return ""
    meta = inst_data["MetaData"]
    pairs = set()
    if "AtmSource" in meta:
        for source in meta["AtmSource"].dropna().astype(str):
            found = _RETRIEVAL.search(source.replace("\\", "/").rsplit("/", 1)[-1])
            if found:
                pairs.add(f"{found.group(1)} {found.group(2)}")
    items = [f"{pair} retrieval" for pair in sorted(pairs)]
    settings = inst_data.get("Settings")
    if isinstance(settings, dict) and np.size(settings.get("Version", [])):
        items.append(f"merge {np.asarray(settings['Version']).ravel()[0]}")
    return items
