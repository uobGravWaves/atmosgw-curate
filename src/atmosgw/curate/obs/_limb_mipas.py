"""Limb-sounder reader for MIPAS (Oxford retrieval, CEDA netCDF; port of
``module_load_MIPAS.m``).

One file per day, path containing ``_<yyyy><mm><dd>_nom`` (newest version
in the name: Q19); read as ``rCDF`` (float64, -999 as NaN).

A file holds the orbits that start on its day; the last one runs past midnight
and the file gives those profiles times from 0 h again, at the end of the file
(the next day's file does not have them). Profiles after that wrap are put on
the next day, and the day before the start is read too (Q29). Exact repeats of
a profile in a file (time, position and temperature; 24 on 2003-01-15, beside
their originals) are dropped, the first copy kept.
"""

import math
import os
import re

import numpy as np

from atmosgw.curate.matlab_time import datenum_to_datetime
from atmosgw.curate.obs._common import (
    choose_file,
    day_label,
    find_in,
    note,
    note_sources,
    note_version,
    record,
)
from atmosgw.curate.obs._limb_tools import (
    VERSION_IN_NAME,
    conform_vars,
    loop_days,
    newest_version,
    record_if_empty,
)
from atmosgw.curate.readers import read_attrs, read_netcdf

# output names -> MIPAS variable names
FILE_NAMES = {"Temp": "TEM", "Lat": "latitude", "Lon": "longitude", "Alt": "hgt",
              "Pres": "PRE", "Time": "time"}


def load(settings, inst_info, var_names):
    """Read all days; returns (data, file_list). Arguments: see limb.py."""
    note_sources(inst_info, dict(FILE_NAMES))
    note(inst_info, "Time", "file time: hours since the start of the file's day; "
                            "profiles after it wraps past midnight on the next day")

    def find_file(day):
        date = str(datenum_to_datetime(day))[:10].replace("-", "")
        found = find_in(inst_info, f"_{date}_nom")
        # several versions of a day: the newest (Q19; MATLAB takes the first)
        return choose_file(found, inst_info, day_label(day),
                           newest_version(VERSION_IN_NAME["MIPAS"]))

    def read_file(path, file_count, day):
        names = [FILE_NAMES.get(n, n) for n in var_names
                 if n not in ("SourceProf", "SourceFile")]
        try:
            working = read_netcdf(path, sorted(set(names) | {"time"}))
        except KeyError as error:
            raise KeyError(f"Variable {error} not found in {path}") from error
        note_version(inst_info, path, _version(path))
        hours = next_day_hours(working["time"])
        if hours.size == 0:  # (a file with no profiles)
            return None
        keep = first_copies(hours, working, ("latitude", "longitude", "TEM"))
        store = {}
        for name in var_names:
            if name == "Time":
                store["Time"] = day + _column(hours[keep]) / 24
            elif name == "SourceProf":
                # 1-based row in the file
                store["SourceProf"] = (np.flatnonzero(keep) + 1.0)[:, None]
            elif name == "SourceFile":
                store["SourceFile"] = np.ones_like(store["SourceProf"]) * file_count
            else:
                store[name] = _column(working[FILE_NAMES.get(name, name)])[keep]

        n_lev = store["Alt"].shape[1]
        for name in ("Lat", "Lon", "Time", "SourceProf", "SourceFile"):
            if name not in store:  # (source indices only if asked for)
                continue
            store[name] = np.tile(store[name], (1, n_lev))
        return conform_vars(store, settings)

    # (the day before the start: its last orbit's profiles after midnight; a
    # missing file is recorded for requested days only, as GNSS)
    first = math.floor(min(settings["time_range"]))

    def find_requested(day):
        path = find_file(day)
        if path is None and day >= first:
            record(inst_info)["files_not_found"].append(day_label(day))
        return path

    def read_requested(path, file_count, day):
        out = read_file(path, file_count, day)
        if day >= first and out is None:
            record(inst_info).setdefault("files_without_data", []).append(
                os.path.basename(path))
        elif day >= first:
            record_if_empty(inst_info, path, out.get("Temp"))
        return out

    shifted = dict(settings, time_range=(min(settings["time_range"]) - 1,
                                         max(settings["time_range"])))
    return loop_days(shifted, var_names, find_requested, read_requested, "MIPAS")


def next_day_hours(hours):
    """File times (hours since the file's day) with 24 h added after each drop
    of more than 12 h in file order (the wrap past midnight; 0 or 1 a file)."""
    hours = np.asarray(hours, dtype=np.float64).ravel()
    with np.errstate(invalid="ignore"):
        drops = np.concatenate([[False], np.diff(hours) < -12.0])
    return hours + 24.0 * np.cumsum(drops)


def first_copies(hours, working, names):
    """Bool per profile: False for an exact repeat of an earlier profile (same
    time and the same values of names, NaN equal to NaN; names not read are
    left out)."""
    columns = [np.asarray(hours, dtype=np.float64).reshape(-1, 1)]
    columns += [np.asarray(working[n], dtype=np.float64).reshape(len(hours), -1)
                for n in names if n in working]
    rows = np.ascontiguousarray(np.nan_to_num(np.hstack(columns), nan=np.inf))
    seen, keep = set(), np.ones(len(hours), dtype=bool)
    for i, row in enumerate(rows):
        key = row.tobytes()
        keep[i] = key not in seen
        seen.add(key)
    return keep


def _version(path):
    """The L2 processing version in the file's history, else in its name."""
    found = re.search(r"L2 processing version ([0-9.]+)",
                      read_attrs(path).get("history", ""))
    if found:
        return f"L2 processing version {found.group(1)}"
    found = re.search(r"_v([0-9.]+)\.nc$", os.path.basename(path))
    return f"v{found.group(1)} (file name)" if found else ""


def _column(value):
    """1-D variables as columns, as rCDF gives them."""
    return value[:, None] if value.ndim == 1 else value
