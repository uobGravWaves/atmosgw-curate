"""Trajectory reader for Loon superpressure balloon flights (Rhodes and Candido
2021, Zenodo, https://doi.org/10.5281/zenodo.5119968): gzipped CSV files of
all flights, one per period (``loon-flights-2011-2014``, ``-2015-2016``, then
``-<yyyy>Q<n>``), rows grouped by flight. The CSV files are read, not the
netCDF copies, which pack temperature to 1.4 K and pressure to 1.55 hPa steps.

Unlike the other trajectory sets, a flight is selected if any of its samples
is in the time range, and only those samples are kept (flights last up to
about 300 days and cross file boundaries); ``start_time`` is the first sample
kept, not the launch.

Read: ``latitude``, ``longitude`` (degrees), ``altitude`` (GPS, geometric, m
above sea level, at the payload), ``pressure`` (hPa, at the payload),
``temperature`` (K; not corrected for solar heating, biased high in daylight;
stated uncertainty 5 K by day, 2 K by night), ``velocity_u``,
``velocity_v`` (m s-1, the balloon's velocity from GPS positions over a
6-minute window, used as the wind; NaN when a propeller was on). Downlink
every 10 s to 20 min, typically 1 min. The files have no quality flags; any
other column (e.g. ``acs``, ``propeller_on``, ``is_daytime``, ``omega``) via
``additional_vars``. ``platform_type`` is the balloon class (README).
"""

import os
import re

import pandas as pd

from atmosgw.curate.matlab_time import datenum, datetime_to_datenum
from atmosgw.curate.obs._common import find_in, note, note_sources, note_version, record

_NAME = re.compile(r"loon-flights-(\d{4})(?:Q(\d)|-(\d{4}))\.csv(?:\.gz)?$")
FILE_NAMES = {"Lat": "latitude", "Lon": "longitude", "Alt": "altitude",
              "Pres": "pressure", "Temp": "temperature", "U": "velocity_u",
              "V": "velocity_v"}
# balloon classes by flight_id prefix (README of the dataset)
CLASSES = {"PT": "Pterodactyl (latex sounding)", "A": "Albatross (zero-pressure)",
           "F": "Falcon (superpressure)", "G": "Grackle (solar Montgolfiere)",
           "I": "Ibis (superpressure)", "K": "Kestrel (zero-pressure)",
           "L": "Lark (superpressure)", "M": "Merlin (superpressure)",
           "NG": "Nighthawk (superpressure)", "NR": "Nighthawk (superpressure)",
           "O": "Osprey (superpressure)", "OL": "Osprey Large (superpressure)",
           "P": "Plover (superpressure)", "PG": "Plover (superpressure)",
           "Q": "Quail (superpressure)", "LN": "Loon (Plover or Quail superpressure)"}


def load(settings, inst_info):
    """Flight segments in settings["time_range"] (datenums). Returns (flights,
    file_list); flight dicts: see trajectory.py.
    """
    note_sources(inst_info, dict(FILE_NAMES, Time="time"))
    note(inst_info, "Alt", "altitude (GPS, geometric, at the payload) / 1000")
    note(inst_info, "Temp", "temperature, not corrected for solar heating (biased "
                            "high in daylight)")
    for key in ("U", "V"):
        note(inst_info, key, "balloon velocity from GPS over a 6-minute window, "
                             "NaN while a propeller was on")
    note(inst_info, "Time", "only the samples in the time range; start_time is the "
                            "first of them, not the launch")
    start, end = settings["time_range"]
    files = []
    for path in find_in(inst_info, "loon-flights-*.csv*"):
        found = _NAME.search(os.path.basename(path))
        if not found or not os.path.isfile(path):
            continue
        first = int(found.group(1))
        if found.group(2):  # (a quarter)
            month = 3 * int(found.group(2)) - 2  # (month 13: MATLAB's next January)
            span = (datenum(first, month, 1), datenum(first, month + 3, 1))
        else:  # (years first to last)
            span = (datenum(first, 1, 1), datenum(int(found.group(3)) + 1, 1, 1))
        if span[0] - 1 <= end and start <= span[1] + 1:
            files.append((span[0], path))
    if not files:
        record(inst_info)["files_not_found"].append(
            "loon-flights-<period>.csv.gz files for the time range")
    columns = list(dict.fromkeys(["flight_id", "time", *FILE_NAMES.values(),
                                  *settings["additional_vars"]]))
    pieces, file_list = {}, []
    for k, (_, path) in enumerate(sorted(files), start=1):
        if settings["verbose"]:
            print(f"----> Loading Loon file {k} of {len(files)}")
        table = pd.read_csv(path, usecols=lambda c: c in columns)
        missing = [c for c in columns if c not in table.columns]
        if missing:
            raise KeyError(f"Variable(s) {', '.join(missing)} not found in {path}")
        time = datetime_to_datenum(pd.to_datetime(table["time"], format="ISO8601",
                                                  utc=True).dt.tz_localize(None)
                                   .to_numpy("datetime64[us]"))
        keep = (time >= start) & (time <= end)
        if not keep.any():
            continue
        name = os.path.basename(path)
        file_list.append(name)
        note_version(inst_info, name, "")
        table = table.loc[keep]
        table.insert(0, "Time", time[keep])
        for flight_id, rows in table.groupby("flight_id", sort=False):
            pieces.setdefault(flight_id, []).append((len(file_list), rows))
    flights = []
    for flight_id, parts in pieces.items():
        rows = pd.concat([p for _, p in parts])
        # (time order; a sample in two files kept once)
        rows = rows.sort_values("Time", kind="stable").drop_duplicates("Time")
        flight = {key: rows[name].to_numpy(dtype=float)
                  for key, name in FILE_NAMES.items()}
        flight["Alt"] = flight["Alt"] / 1000.0
        flight["Time"] = rows["Time"].to_numpy(dtype=float)
        for extra in settings["additional_vars"]:
            flight[extra] = pd.to_numeric(rows[extra], errors="coerce").to_numpy(
                dtype=float)
        prefix = str(flight_id).split("-")[0]
        flight.update(flight_id=str(flight_id), platform_id=str(flight_id),
                      platform_name=f"Loon balloon {flight_id}",
                      platform_type=CLASSES.get(prefix, f"{prefix} (experimental)"),
                      start_time=flight["Time"][0], source_file=parts[0][0])
        flights.append(flight)
    flights.sort(key=lambda f: (f["start_time"], f["flight_id"]))
    return flights, file_list
