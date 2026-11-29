"""
Limb-sounder reader for SABER (GATS monthly Temp_O3_H2O netCDF files, v2.0).
Port of ``module_load_SABER.m`` (uobGravWaves/MultiInstrumentFunctions,
commit 78eef78).

Files: one per month, the file below the SABER folder whose path contains
``<Month><yyyy>`` (e.g. ``January2007``, any case; of several, the newest
version in the name, e.g. ``_v2.0.nc``, else the first: Q19). Variables
are read as ``rCDF`` reads them (see ``readers.read_netcdf``): float64, with
``missing_value`` (-999) as NaN. Each event (profile) has ``date`` (yyyyddd),
``orbit`` and, at each level, ``time`` in ms since midnight of the day the
orbit STARTED, so >= 24 h for events just after midnight (00:00 to about
01:35 UTC). ``date`` is mostly the event's own UTC date, but for the first
profile(s) after midnight it keeps the start day (Q21). Rule, per orbit and
per file: late(event) = median valid time >= 24 h; start day S = most common
value of (day of ``date``) - late (ties: the smaller); time = S + time/24 h;
event day = floor(S + median valid time).

Days: from the day before the start (files are orbit-based, so a day's
profiles can be in the previous day's month file) to the end day. Each day
takes the events whose event day (not ``date``) is that day, from its own
month's file and, if different, from the previous day's month's file (the
first profile after midnight of an orbit that started on a month's last day
is in that month's file but belongs to the next month's first day; each event
is returned once). Events with no valid time have no event day (NaN) and are
never selected, as in MATLAB (Q21). Altitudes above 1000 km are set to NaN, as
are negative times.

``date``, ``orbit`` and ``time`` are read for the whole file, once; then
for each day only that day's events and the other variables needed.

Change log
----------
2026/11/29 [Claude] times = orbit start day + time, events by that day (not date):
profiles from 00:00 to about 01:35 UTC were a day late or early (Q21)
2026/11/29 [Claude] a day also takes its events from the previous month's file (Q21)
2026/11/29 [Claude] NaN orbits are each their own group in start_days (as MATLAB)
2026/11/29 [Claude] event_times split out for the per-orbit reader (outputs unchanged)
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
    """Read all days; returns (data, file_list). See limb.py for the arguments."""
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
            continue

        if chosen not in files:  # monthly files: each is read once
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
                pieces.append(_day_store(path, files[path], events, settings,
                                         var_names))
        if pieces:
            days.append(conform_vars(concat_profiles(pieces, var_names, consume=True),
                                     settings))

    return concat_profiles(days, var_names, consume=True), file_list


def _day_store(path, info, events, settings, var_names):
    """The variables of the chosen events (0-based rows) of one monthly file."""
    names = ["date", "time"] + [FILE_NAMES.get(n, n) for n in var_names
                                if n not in ("Time", "SourceProf", "SourceFile")]
    working = read_netcdf(path, list(dict.fromkeys(names)), rows=events)
    n_lev = working["time"].shape[1]

    store = {}
    for name in var_names:
        if name == "SourceProf":
            store[name] = np.tile((events + 1.0)[:, None], (1, n_lev))  # 1-based
        elif name == "SourceFile":
            store[name] = np.full((events.size, n_lev), float(info["number"]))
        elif name != "Time":
            store[name] = working[FILE_NAMES.get(name, name)]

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
    """
    Datenum of the day each event's orbit started, [events] (Q21). ``date_day``
    (datenum of ``date``, [events]) is an event's own UTC day, or the start day
    for the first events after midnight, whose ``time`` is already >= 24 h:
    per event ``date_day - late``, late = (median valid time >= 24 h); per
    orbit the most common value (ties: the smaller, as MATLAB ``mode``). An event
    with a NaN orbit is a group of its own (its vote is its own start day).
    """
    orbit = np.asarray(orbit, dtype=float)
    late = _median_time(time_ms) >= DAY_MS
    vote = date_day - late
    start = np.full(vote.shape, np.nan)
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
    """Datenum (whole day) of each event, [events]: floor(start + median valid
    time); NaN if the event has no valid time (then it is never selected)."""
    return np.floor(start + _median_time(time_ms) / DAY_MS)


def event_times(start, time_ms):
    """
    Datenums [events x levels] of SABER events: ``start`` [events] is the
    datenum of the day the orbit started, ``time_ms`` [events x levels] counts
    from its midnight (Q21). Negative times are NaN. Also used by the
    per-orbit reader (``_limb_saber_orbit``).
    """
    time_ms = np.where(time_ms < 0, np.nan, time_ms)
    return start[:, None] + time_ms / DAY_MS
