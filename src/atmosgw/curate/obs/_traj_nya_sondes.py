"""Trajectory reader for the homogenized Ny-Alesund radiosondes, 1993-2025 (Maturilli
and Kayser, PANGAEA 845373, 875196, 961203, 992635; CC BY). PRELIMINARY: not
reviewed.

Files ``*PANGAEA.<number>.tab``, one per year: a ``/* ... */`` header naming the year,
then tab-separated rows of about daily ascents, already interpolated to heights
every 50 m up to 10 km and 100 m above (to 30 km), so shorter waves are not resolved.

- an ascent is a run of rows with one ``ID`` (sonde number) and rising height.
- whether height is geometric or geopotential is not stated, and the two differ by
  only about 15 m at 20 km here; hydrostatic heights agree to 50 m in every year.
- wind is from ``dd`` (direction it blows from) and ``ff``, confirmed by the drift.
- a temperature of exactly 0.0 with no humidity or wind is a fill value (2018-2022).

Output: ``Lat``, ``Lon``, ``Time`` (datenum), ``Alt`` (km), ``Pres`` (hPa), ``Temp``
(K), ``U``, ``V`` (m s-1); extras ``RH`` (%), ``dd``, ``ff``.
"""

import io
import os
import re

import numpy as np
import pandas as pd

from atmosgw.curate.matlab_time import datenum, datenum_to_datetime
from atmosgw.curate.obs._common import find_in, note, note_sources, record

KELVIN = 273.15
EXTRAS = ("RH", "dd", "ff")
COLUMNS = {"Date/Time": "time", "ID": "ID", "Altitude [m]": "Z", "Latitude": "Lat",
           "Longitude": "Lon", "PPPP [hPa]": "P", "TTT [°C]": "T", "RH [%]": "RH",
           "ff [m/s]": "ff", "dd [deg]": "dd"}


def load(settings, inst_info):
    """Flights launched in settings["time_range"] (datenums). Returns (flights,
    file_list); flight dicts: see trajectory.py.
    """
    note_sources(inst_info, {"Lat": "Latitude", "Lon": "Longitude", "Time": "Date/Time",
                             "Alt": "Altitude", "Pres": "PPPP", "Temp": "TTT",
                             "U": "ff, dd", "V": "ff, dd"})
    note(inst_info, "Alt", "as given (geometric or geopotential not stated) / 1000")
    note(inst_info, "Temp", "TTT (degrees C) + 273.15, homogenized by the producers")
    for name in settings["additional_vars"]:
        if name not in EXTRAS:
            raise KeyError(f"Variable {name} not found in the Ny-Alesund files "
                           f"(available: {', '.join(EXTRAS)})")
    start, end = settings["time_range"]
    years = range(int(str(datenum_to_datetime(start))[:4]),
                  int(str(datenum_to_datetime(end))[:4]) + 1)
    flights, file_list = [], []
    for path in sorted(find_in(inst_info, "*PANGAEA.*.tab")):
        with open(path, encoding="utf-8") as handle:
            found = re.search(r"Spitsbergen in (\d{4})", handle.read(3000))
        if not found or int(found[1]) not in years:
            continue
        if settings["verbose"]:
            print(f"----> Loading Ny-Alesund radiosondes: {os.path.basename(path)}")
        used = False
        for ascent in read_year(path):
            time = ascent["time"]
            if not start <= time[0] <= end:
                continue
            if not used:
                file_list.append(os.path.basename(path))
                used = True
            angle = np.deg2rad(ascent["dd"])
            flights.append({
                "Lat": ascent["Lat"], "Lon": ascent["Lon"], "Time": time,
                "Alt": ascent["Z"] / 1000, "Pres": ascent["P"],
                "Temp": ascent["T"] + KELVIN, "U": -ascent["ff"] * np.sin(angle),
                "V": -ascent["ff"] * np.cos(angle),
                **{name: ascent[name] for name in settings["additional_vars"]},
                "flight_id": f"01004-{str(datenum_to_datetime(time[0], 'ms'))[:19]}",
                "platform_id": "01004", "platform_name": "Ny-Alesund",
                "platform_type": "", "start_time": time[0],
                "source_file": len(file_list)})
    if not file_list:
        record(inst_info)["files_not_found"].append(
            f"Ny-Alesund ascents for {str(datenum_to_datetime(start))[:10]} to "
            f"{str(datenum_to_datetime(end))[:10]}")
    return flights, file_list


def read_year(path):
    """Ascents of one file: dicts of arrays (COLUMNS; ``time`` as datenum)."""
    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    table = pd.read_csv(io.StringIO(text[text.index("*/") + 2:].lstrip()), sep="\t",
                        dtype={"ID": str}).rename(columns=COLUMNS)
    when = pd.to_datetime(table["time"]).to_numpy("datetime64[s]")
    epoch = datenum(1970, 1, 1)
    fill = (table["T"] == 0) & table["RH"].isna() & table["ff"].isna()
    table["T"] = table["T"].where(~fill)
    height, sonde = table["Z"].to_numpy(float), table["ID"].to_numpy(str)
    breaks = np.flatnonzero((sonde[1:] != sonde[:-1]) | (np.diff(height) <= 0)) + 1
    columns = {name: table[name].to_numpy(float)
               for name in ("Z", "Lat", "Lon", "P", "T", "RH", "ff", "dd")}
    columns["time"] = epoch + when.astype(np.int64) / 86400
    return [{name: value[rows] for name, value in columns.items()}
            for rows in np.split(np.arange(height.size), breaks)]
