"""Limb-sounder reader for SABER monthly Temp_O3_H2O netCDF files (v2.0). Port
of ``module_load_SABER.m``. One file per month (path contains
``<Month><yyyy>``, any case; newest version, Q19); float64, -999 as NaN.

``time`` is ms since midnight of the day the orbit started (>= 24 h just
after midnight), and ``date`` sometimes keeps that start day (Q21). Rule per
orbit and file: late = median valid time >= 24 h; start day S = most common
``date`` day - late (ties: smaller); event day = floor(S + median valid
time). Each requested day takes events whose event day is that day, from
its own and (if different) the previous day's month file; events without a
valid time are never selected (as MATLAB). Altitudes above 1000 km and
negative times are NaN.
"""

import math
import os
import warnings

import numpy as np

from atmosgw.curate.matlab_time import datenum, datenum_to_datetime
from atmosgw.curate.obs._common import (
    choose_file,
    find_in,
    note,
    note_sources,
    note_version,
    record,
)
from atmosgw.curate.obs._limb_tools import VERSION_IN_NAME, conform_vars, newest_version
from atmosgw.curate.profiles import concat_profiles
from atmosgw.curate.readers import read_attrs, read_netcdf

DAY_MS = 86_400_000.0

MONTHS = ("January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December")

# output names -> SABER variable names
FILE_NAMES = {"Lat": "tplatitude", "Lon": "tplongitude", "Pres": "pressure",
              "Alt": "tpaltitude", "Temp": "ktemp"}


def load(settings, inst_info, var_names):
    """Read all days; returns (data, file_list). Arguments: see limb.py."""
    first = math.floor(min(settings["time_range"])) - 1  # and the day before
    last = math.floor(max(settings["time_range"]))
    note_sources(inst_info, {**FILE_NAMES, "Time": "date, time"})
    note(inst_info, "Time", "orbit start day (from date, time and orbit) + time (ms "
         "since midnight of that day)")
    chosen, previous = None, None  # (the files of this day's and the last day's month)
    files = {}  # path -> what was read: number in file_list, start days, event days
    months_seen = set()  # (each month is looked up once)
    months_reported = set()  # (and a missing one recorded once)
    days, file_list = [], []
    for k, day in enumerate(range(first, last + 1), start=1):
        previous = chosen  # (an event can be in the file of the month before its day)
        if settings["verbose"]:
            print(f"----> Loading SABER data: day {k} of {last - first + 1}")
        t = datenum_to_datetime(day)
        year = int(t.astype("datetime64[Y]").astype(int)) + 1970
        month = MONTHS[int(t.astype("datetime64[M]").astype(int)) % 12]
        found = find_in(inst_info, f"{month}{year}")
        first_look = f"{month}{year}" not in months_seen
        months_seen.add(f"{month}{year}")
        if first_look:  # (the file of the month, recording duplicates;
            # several versions: the newest, Q19; MATLAB takes the first)
            chosen = choose_file(found, inst_info, f"{month}{year}",
                                 newest_version(VERSION_IN_NAME["SABER"]))
        if chosen is None:
            # (the day before the request is only looked at: not reported;
            # a month first seen on that day is reported for the days asked for)
            if day > first and f"{month}{year}" not in months_reported:
                months_reported.add(f"{month}{year}")
                record(inst_info)["files_not_found"].append(f"{month}{year}")
            # (no continue: the file of the month before can hold this day's events)
        elif chosen not in files:  # monthly files: each is read once
            file_list.append(os.path.basename(chosen))
            version = read_attrs(chosen).get("Data_Product_Version", "")
            note_version(inst_info, chosen,
                         f"Data_Product_Version {version}" if version else "")
            whole = read_netcdf(chosen, ["date", "orbit", "time"])
            start = start_days(whole["orbit"], np.floor(date_to_datenum(whole["date"])),
                               whole["time"])
            files[chosen] = {"number": len(file_list), "start": start,
                             "event_day": event_days(start, whole["time"])}
            del whole
        for path in [p for p in files if p not in (chosen, previous)]:
            del files[path]  # (only this day's and the last day's file are needed)

        # the day's events: those of its own month's file, and those of the file
        # before (an orbit starting on the last day of a month keeps that date for
        # its first profiles after midnight, which belong to the first of the next)
        pieces = []
        for path in dict.fromkeys([previous, chosen]):
            if path is None or path not in files:
                continue
            events = np.flatnonzero(files[path]["event_day"] == day)
            if events.size:
                pieces.append(_day_store(path, files[path], events, var_names))
        if pieces:
            days.append(conform_vars(concat_profiles(pieces, var_names, consume=True),
                                     settings))

    return concat_profiles(days, var_names, consume=True), file_list


def _day_store(path, info, events, var_names):
    """The variables of the chosen events (0-based rows) of one monthly file."""
    names = ["date", "time"] + [FILE_NAMES.get(n, n) for n in var_names
                                if n not in ("Time", "SourceProf", "SourceFile")]
    try:
        working = read_netcdf(path, list(dict.fromkeys(names)), rows=events)
    except KeyError as error:
        raise KeyError(f"Variable {error} not found in {path}") from error
    n_lev = working["time"].shape[1]

    store = {}
    for name in var_names:
        if name == "SourceProf":
            store[name] = np.tile((events + 1.0)[:, None], (1, n_lev))  # 1-based
        elif name == "SourceFile":
            store[name] = np.full((events.size, n_lev), float(info["number"]))
        elif name != "Time":
            store[name] = working[FILE_NAMES.get(name, name)]

    # one value per event: repeated over the levels here, so that the pieces of
    # two month files can be joined
    for name, value in store.items():
        if np.ndim(value) == 1 and value.dtype.kind in "biuf":
            store[name] = np.tile(value[:, None], (1, n_lev))

    # bad heights break the interpolation
    store["Alt"] = np.where(store["Alt"] > 1000, np.nan, store["Alt"])

    store["Time"] = event_times(info["start"][events], working["time"])
    return store


def date_to_datenum(date):
    """Datenum of SABER ``date`` values (yyyyddd; day of year rolls over)."""
    year_of = np.floor(date / 1000)
    return datenum(year_of, 1, date - year_of * 1000)


def _median_time(time_ms):
    """Median of the valid (>= 0) times of each event, [events]; NaN if none."""
    valid = np.where(time_ms >= 0, time_ms, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # (all-NaN events)
        return np.nanmedian(valid, axis=1)


def start_days(orbit, date_day, time_ms):
    """Datenum [events] of the day each event's orbit started (Q21): per event
    ``date_day - late``, per orbit the most common value (ties: smaller, as
    MATLAB ``mode``); a NaN orbit is its own group.
    """
    orbit = np.asarray(orbit, dtype=float)
    late = _median_time(time_ms) >= DAY_MS
    vote = date_day - late
    start = np.full(vote.shape, np.nan)
    if orbit.size == 0:  # (a file with no events)
        return start
    _, group = np.unique(orbit, return_inverse=True)
    group = np.asarray(group).reshape(-1)
    no_orbit = np.isnan(orbit)  # (NaN orbits: each its own group, as MATLAB unique)
    group[no_orbit] = group.max(initial=-1) + 1 + np.arange(no_orbit.sum())
    order = np.argsort(group, kind="stable")
    cuts = np.flatnonzero(np.diff(group[order])) + 1
    for rows in np.split(order, cuts):
        values, counts = np.unique(vote[rows], return_counts=True)
        start[rows] = values[np.argmax(counts)]  # (first maximum: smallest value)
    return start


def event_days(start, time_ms):
    """Datenum (whole day) of each event: floor(start + median valid time); NaN
    without a valid time.
    """
    return np.floor(start + _median_time(time_ms) / DAY_MS)


def event_times(start, time_ms):
    """Datenums [events x levels] from ``start`` [events] (orbit start day) and
    ``time_ms`` [events x levels] (Q21); negative times NaN. Also used by
    ``_limb_saber_orbit``.
    """
    time_ms = np.where(time_ms < 0, np.nan, time_ms)
    return start[:, None] + time_ms / DAY_MS
