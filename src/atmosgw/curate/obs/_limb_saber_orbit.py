"""Limb-sounder reader for SABER per-orbit Level 2A files (v2.0), selected with
``saber_files="orbit"`` (files: docs/instruments.md). The monthly reader is
``_limb_saber``. Of several versions of an orbit the newest is used (Q19).

A file is named for the day its orbit started, and ``time`` counts from
that midnight; event days follow the monthly reader's rule (Q21,
``_limb_saber.event_times``), so each day reads its own and the previous
day's files. Altitudes above 1000 km and negative times are NaN.
``SourceProf`` is the event's 1-based position in its file; ``SourceFile``
indexes the files that gave events. A day without files is in
``files_not_found`` (the look-back day is not reported).

``additional_vars``: any file variable; per-event ones are repeated over
levels, per-level ones over events, other shapes and ``_top`` variables
(separate 150-280 km grid) are a ValueError. Orbit files also hold levels
the monthly files drop (155-158 km, no temperature).
"""

import math
import os
import re

import numpy as np

from atmosgw.curate.matlab_time import datenum
from atmosgw.curate.obs._common import (
    choose_file,
    day_label,
    find_in,
    note,
    note_sources,
    note_version,
    record,
    year_and_day,
)
from atmosgw.curate.obs._limb_saber import FILE_NAMES, event_days, event_times
from atmosgw.curate.obs._limb_tools import conform_vars, newest_version
from atmosgw.curate.profiles import concat_profiles
from atmosgw.curate.readers import read_attrs, read_netcdf

ORBIT_NAME = re.compile(r"^SABER_L2A_(\d{4})(\d{3})_(\d+)_(\d+)\.(\d+)\.nc$",
                        re.IGNORECASE)
VERSION_IN_NAME = re.compile(r"_(\d+)\.(\d+)\.nc$", re.IGNORECASE)
_TOP = re.compile(r"_top(_|$)")


def check_additional_vars(names):
    """ValueError for a ``_top`` variable (own altitude grid, not supported)."""
    top = [n for n in names if _TOP.search(n)]
    if top:
        raise ValueError(
            f"additional_vars {top}: the '_top' variables of the SABER orbit files "
            "are on their own altitude grid (about 150-280 km), not that of the "
            "other variables, and are not supported.")


def load(settings, inst_info, var_names):
    """Read all days; returns (data, file_list). Arguments: see limb.py."""
    first = math.floor(min(settings["time_range"]))
    last = math.floor(max(settings["time_range"]))
    check_additional_vars(settings["additional_vars"])
    note_sources(inst_info, {**FILE_NAMES, "Time": "date, time"})
    note(inst_info, "Time", "orbit start day (file name) + time (ms since midnight "
         "of that day)")
    names = list(dict.fromkeys(
        ["date", "time"] + [FILE_NAMES.get(n, n) for n in var_names
                            if n not in ("Time", "SourceProf", "SourceFile")]))

    files_of = {}  # start day -> orbit files (newest version of each), by orbit
    contents = {}  # path -> what was read (dropped when no longer needed)
    numbers = {}  # path -> 1-based index in file_list
    days, file_list = [], []
    for k, day in enumerate(range(first, last + 1), start=1):
        if settings["verbose"]:
            print(f"----> Loading SABER data: day {k} of {last - first + 1}")
        for start in (day - 1, day):
            if start not in files_of:
                # (the day before the first is only looked at: nothing recorded)
                looked = inst_info if start >= first else {"path": inst_info["path"]}
                files_of[start] = _orbit_files(inst_info, start, looked)
                if not files_of[start] and start >= first:
                    record(inst_info)["files_not_found"].append(day_label(start))

        pieces = []
        for path in files_of[day - 1] + files_of[day]:
            if path not in contents:
                contents[path] = _read_orbit(path, names)
            content = contents[path]
            events = np.flatnonzero(np.floor(content["event_dates"]) == day)
            if events.size == 0:
                continue
            if path not in numbers:
                file_list.append(os.path.basename(path))
                numbers[path] = len(file_list)
                note_version(inst_info, path, content["version"])
            pieces.append(_orbit_store(content, events, numbers[path], var_names,
                                       settings))
        for path in files_of[day - 1]:  # (not needed for the next day)
            contents.pop(path, None)
        if pieces:
            days.append(conform_vars(concat_profiles(pieces, var_names, consume=True),
                                     settings))

    return concat_profiles(days, var_names, consume=True), file_list


def _orbit_files(inst_info, day, looked=None):
    """Orbit files named for a day (newest version of each), in orbit order;
    several versions recorded in ``looked``. Lists <path>/<yyyy>/<ddd>/ if it
    exists, else a once-per-load index of all orbit files.
    """
    year, day_of_year = year_and_day(day)
    stamp = year * 1000 + day_of_year
    folder = os.path.join(str(inst_info["path"]), f"{year:04d}", f"{day_of_year:03d}")
    if os.path.isdir(folder):
        paths = [os.path.join(folder, name) for name in sorted(os.listdir(folder))]
    else:
        if "_orbit_index" not in inst_info:
            index = {}
            for path in find_in(inst_info, "SABER_L2A_*.nc"):
                found = ORBIT_NAME.match(os.path.basename(path))
                if found:
                    index.setdefault(int(found.group(1) + found.group(2)),
                                     []).append(path)
            inst_info["_orbit_index"] = index
        paths = inst_info["_orbit_index"].get(stamp, [])
    by_orbit = {}
    for path in paths:
        found = ORBIT_NAME.match(os.path.basename(path))
        if (found and int(found.group(1) + found.group(2)) == stamp
                and os.path.isfile(path)):
            by_orbit.setdefault(int(found.group(3)), []).append(path)
    return [choose_file(by_orbit[orbit], inst_info if looked is None else looked,
                        day_label(day), newest_version(VERSION_IN_NAME))
            for orbit in sorted(by_orbit)]


def _read_orbit(path, names):
    """One orbit file: variables, datenums of the orbit's start day and of each
    event's day, and its Data_Product_Version.
    """
    try:
        data = read_netcdf(path, names)
    except KeyError as error:
        raise KeyError(f"AdditionalVar {error} was not found in the SABER orbit "
                       f"file {os.path.basename(path)}") from error
    found = ORBIT_NAME.match(os.path.basename(path))
    start = np.full(data["time"].shape[0],
                    float(datenum(int(found.group(1)), 1, int(found.group(2)))))
    version = read_attrs(path).get("Data_Product_Version", "")
    return {"data": data, "start": start,
            "event_dates": event_days(start, data["time"]),
            "version": f"Data_Product_Version {version}" if version else ""}


def _orbit_store(content, events, file_number, var_names, settings):
    """The chosen events' variables, as the monthly reader's: [events x levels],
    per-event extras repeated over levels.
    """
    n_events = content["data"]["date"].shape[0]
    n_lev = content["data"]["time"].shape[1]
    working = {}
    for name, value in content["data"].items():
        if value.ndim >= 1 and value.shape[0] == n_events:  # (event first)
            working[name] = value[events]
        elif value.ndim == 1 and value.shape[0] == n_lev:  # (one per level)
            working[name] = np.tile(value[None, :], (events.size, 1))
        else:
            raise ValueError(
                f"SABER orbit variable '{name}' has shape {value.shape}: only "
                f"variables per event ({n_events}), per event and level, or per "
                f"level ({n_lev}) are supported.")
    store = {}
    for name in var_names:
        if name == "SourceProf":
            store[name] = np.tile((events + 1.0)[:, None], (1, n_lev))  # 1-based
        elif name == "SourceFile":
            store[name] = np.full((events.size, n_lev), float(file_number))
        elif name != "Time":
            store[name] = working[FILE_NAMES.get(name, name)]
    for name in settings["additional_vars"]:  # (per-event: one value per event)
        if np.ndim(store[name]) == 1 and store[name].dtype.kind in "biuf":
            store[name] = np.tile(store[name][:, None], (1, n_lev))
    store["Alt"] = np.where(store["Alt"] > 1000, np.nan, store["Alt"])  # bad heights
    store["Time"] = event_times(content["start"][events], working["time"])
    return store
