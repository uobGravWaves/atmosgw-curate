"""Limb-sounder reader for ACE-FTS (``load_ace``), and for GNSS radio occultation and
"Misc" MATLAB day files (port of ``module_load_ACE_GNSS.m``).

ACE is the provider's netCDF file of the whole mission
(``ACEFTS_L2_v5p3_GLC.nc``; newest version below the dataset folder).

GNSS and Misc: one file per day of [profile x level] arrays (``Lat``, ``Lon``,
``Temp``; Misc ``Alt``, ``Time``; GNSS ``MSL_alt`` and a
``MetaData`` table). Without ``Pres``, pressure is from ``Alt``
(``height_to_pressure``). Files not at their usual path are searched for by
name below the dataset folder; Misc: first match of
``*<identifier>*<yyyy>d<ddd>*.mat`` or ``.nc`` below ``misc_path``, read by
its extension (netCDF: ``read_misc_netcdf``).

Corrections not in MATLAB (Q9-Q11, docs/matlab_differences.md): GNSS pressure
(Pa) to hPa (Misc as read); GNSS fixes in ``gnss_fixes``.
"""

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
            name = f"merged_ro_{year:04d}_{doy:03d}.mat"
            return locate(inst_info, os.path.join(inst_info["path"], f"{year:04d}",
                                                  name), name, day_label(day))
        stem = f"*{inst_info['identifier']}*{year:04d}d{doy:03d}*"
        found = find_in(inst_info, f"{stem}.mat{os.pathsep}{stem}.nc")
        return choose_file(found, inst_info, day_label(day))

    def read_file(path, file_count, day):
        if instrument == "Misc" and not path.lower().endswith(".mat"):
            inst_data = read_misc_netcdf(path)
        else:
            inst_data = read_mat(path)
        rows = np.arange(np.shape(inst_data["Lat"])[0])  # file rows (0-based)
        if instrument == "GNSS":
            rows = gnss_fixes(inst_data, inst_info,
                              settings.get("keep_duplicate_occultations", False))
        note_version(inst_info, path, file_version(instrument, inst_data))
        needed = (("Lat", "Lon", "Temp", "MSL_alt", "MetaData")
                  if instrument == "GNSS" else ("Lat", "Lon", "Temp", "Alt", "Time"))
        for name in needed:
            if name not in inst_data and name in var_names + ["MSL_alt", "MetaData"]:
                raise KeyError(f"Variable {name} not found in {path}")
        if instrument in PRES_TO_HPA and "Pres" in inst_data:
            factor, text = PRES_TO_HPA[instrument]
            inst_data["Pres"] = np.asarray(inst_data["Pres"], dtype=float) * factor
            note(inst_info, "Pres", text)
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

    out = loop_days(settings, var_names, find_file, read_file, instrument, inst_info)
    note_gnss_counts(inst_info)
    return out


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


# pressure in the MAT files -> hPa (see the module docstring)
PRES_TO_HPA = {
    "GNSS": (0.01, "file Pres in Pa / 100 (hPa)"),
}

GNSS_FILL = 9.9e36  # values this large are the netCDF default fill (9.97e36)
ID_TIME_MINUTES = 10.0  # a MetaData time this far from its id's time is wrong
_ID_TIME = re.compile(r"(\d{12})$")  # yyyymmddHHMM at the end of an occid


def gnss_fixes(inst_data, inst_info, keep_duplicates=False):
    """GNSS corrections in place on one file's variables; returns the 0-based file rows
    kept.

    Fill 9.97e36 to NaN; MetaData time replaced by the occultation id's
    (``...-yyyymmddHHMM``) where more than 10 min off, or exactly on the hour
    and more than 1 min off (JPL rounds down); MetaData position at every level
    for profiles with none; one copy per occultation unless
    ``keep_duplicate_occultations``: among copies with positions and a good
    time, the smallest median ``PTRes``, first in file if equal.
    """
    n_prof = np.shape(inst_data["Lat"])[0]
    for name, value in list(inst_data.items()):
        value = np.asarray(value) if not hasattr(value, "columns") else value
        if isinstance(value, np.ndarray) and value.dtype.kind == "f":
            fill = np.abs(value) >= GNSS_FILL
            if fill.any():
                value = value.astype(float)
                value[fill] = np.nan
                inst_data[name] = value
    meta = inst_data.get("MetaData")
    if meta is None or len(meta) != n_prof:
        return np.arange(n_prof)
    meta = meta.copy()
    for column in ("latitude", "longitude", "time"):  # (fill values here too)
        if column in meta:
            value = np.asarray(meta[column], dtype=float)
            meta[column] = np.where(np.abs(value) >= GNSS_FILL, np.nan, value)
    meta["occid"] = meta["occid"].fillna("").astype(str)
    inst_data["MetaData"] = meta

    # times: the id's where the file's is more than ID_TIME_MINUTES away
    file_time = np.asarray(meta["time"], dtype=float)
    id_time = np.full(n_prof, np.nan)
    for k, occ in enumerate(meta["occid"]):
        found = _ID_TIME.search(occ)
        if found:
            stamp = found.group(1)
            try:
                id_time[k] = datetime_to_datenum(np.datetime64(
                    f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}T{stamp[8:10]}:"
                    f"{stamp[10:12]}", "m"))
            except ValueError:  # (digits that are not a date: no id time)
                pass
    def on_hour(t):  # (to within 0.4 ms)
        return np.abs(t * 24 - np.round(t * 24)) < 1e-7

    with np.errstate(invalid="ignore"):
        minutes = np.abs(file_time - id_time) * 1440
        off = np.isfinite(id_time) & (
            (minutes > ID_TIME_MINUTES) | ~np.isfinite(file_time)
            | (on_hour(file_time) & ~on_hour(id_time) & (minutes > 1)))
    if off.any():
        meta["time"] = np.where(off, id_time, file_time)
        if "Time" in inst_data:  # (PW files: one time per point)
            time = np.asarray(inst_data["Time"], dtype=float).copy()
            fix = off[:, None] & np.isfinite(time)  # (levels with a time only)
            time[fix] = np.broadcast_to(id_time[:, None], time.shape)[fix]
            inst_data["Time"] = time
        note(inst_info, "Time", "GNSS profiles whose MetaData time is more than "
                                f"{ID_TIME_MINUTES:g} min from the time in their "
                                "occultation id, or on the hour and more than a "
                                "minute from it (JPL: rounded down to the hour in "
                                "the files), "
                                "take the id's time (to the minute)")

    # positions: MetaData's at every level, for profiles with none
    lat = np.asarray(inst_data["Lat"], dtype=float)
    lon = np.asarray(inst_data["Lon"], dtype=float)
    has_position = (np.isfinite(lat) & np.isfinite(lon)).any(axis=1)
    meta_lat = np.asarray(meta["latitude"], dtype=float)
    meta_lon = np.asarray(meta["longitude"], dtype=float)
    filled = ~has_position & np.isfinite(meta_lat) & np.isfinite(meta_lon)
    if filled.any():
        lat, lon = lat.copy(), lon.copy()
        lat[filled] = meta_lat[filled, None]
        lon[filled] = meta_lon[filled, None]
        inst_data["Lat"], inst_data["Lon"] = lat, lon

    # one copy of each occultation
    occid = meta["occid"].to_numpy()
    ids, counts = np.unique(occid[occid != ""], return_counts=True)
    if keep_duplicates or not np.any(counts > 1):
        _count_note(inst_info, "gnss_metadata_positions", int(filled.sum()))
        return np.arange(n_prof)
    resolution = np.full(n_prof, np.inf)
    if "PTRes" in inst_data:
        with np.errstate(invalid="ignore"):
            res = np.asarray(inst_data["PTRes"], dtype=float)
            finite = np.isfinite(res).any(axis=1)
            resolution[finite] = np.nanmedian(res[finite], axis=1)
    good = has_position & ~off
    keep = np.ones(n_prof, dtype=bool)
    for occ in ids[counts > 1]:
        copies = np.flatnonzero(occid == occ)
        pool = copies[good[copies]] if good[copies].any() else copies
        best = pool[np.argmin(resolution[pool])]  # (argmin: first of equal)
        keep[copies] = False
        keep[best] = True
    rows = np.flatnonzero(keep)
    for name, value in list(inst_data.items()):
        if name in ("MSL_alt", "Settings", "Note"):
            continue
        if hasattr(value, "iloc") and len(value) == n_prof:
            inst_data[name] = value.iloc[rows].reset_index(drop=True)
        elif isinstance(value, np.ndarray) and value.ndim >= 1 \
                and value.shape[0] == n_prof:
            inst_data[name] = value[rows]
        elif np.ndim(value) >= 1 and n_prof in np.shape(value)[1:]:
            raise ValueError(
                f"GNSS variable {name!r} has shape {np.shape(value)}, with profiles "
                "not along its first dimension, so repeated occultations cannot be "
                "removed from it; use keep_duplicate_occultations=True.")
    _count_note(inst_info, "gnss_metadata_positions", int(filled[rows].sum()))
    _count_note(inst_info, "gnss_duplicates_removed", int(n_prof - rows.size))
    return rows


def _count_note(inst_info, key, n):
    """Add n to a running count in the load record (summed over files)."""
    counts = record(inst_info).setdefault("counts", {})
    counts[key] = counts.get(key, 0) + n


def note_gnss_counts(inst_info):
    """The counts of gnss_fixes, summed over the files read, as notes."""
    counts = record(inst_info).get("counts", {})
    n = counts.get("gnss_metadata_positions", 0)
    if n:
        for name in ("Lat", "Lon"):
            note(inst_info, name, f"{n} profiles of the files read (before time and "
                                  "box selection) have no position in the file and "
                                  "take their MetaData position at every level")
    n = counts.get("gnss_duplicates_removed", 0)
    if n:
        for name in ("Temp", "Temp_Residual", "Temp_PW"):
            note(inst_info, name, f"{n} repeated copies of occultations (the same "
                                  "occultation id from several processing centres) "
                                  "left out of the files read: per occultation, the "
                                  "copy with per-level positions and a good time, "
                                  "then the finest original resolution (PTRes), is "
                                  "kept")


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
