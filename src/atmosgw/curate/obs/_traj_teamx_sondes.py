"""Trajectory reader for the TEAMx winter campaign radiosondes from Sterzing
(Vipiteno), Italy, 27 January to 27 February 2025: netCDF files
``Sonde_YYYYMMDD-HHMM{a,b}.nc``, one per sonde, 1 s samples. PRELIMINARY: not
reviewed.

- ``a`` and ``b`` are two sondes launched together by two groups (different
  serial numbers; ``Laptop`` "Leeds" or "Manchester", the ``b`` files from
  Vaisala MW41): each is its own flight, ``flight_id`` ending in a or b.
- the files carry no units; they are hPa, degrees C, m s-1 and m (by value).
  ``Time`` is a MATLAB datenum (UTC).
- height ``HeightMSL`` is geopotential: it matches heights integrated
  hydrostatically from pressure, temperature and humidity to 5 m at 20 km, in
  files of both groups; ``GpsHeight`` is 40-80 m lower there.
- winds ``Ecomp``, ``Ncomp`` are eastward and northward (they match ``Speed``
  and ``Dir``).
- samples after the highest height (the descent) are dropped.

Output: ``Lat``, ``Lon``, ``Time`` (datenum), ``Alt`` (km), ``Pres`` (hPa),
``Temp`` (K), ``U``, ``V`` (m s-1); extras ``RH`` (%), ``GPS_HEIGHT`` (m).
"""

import os
import re

import numpy as np
import xarray as xr

from atmosgw.curate.matlab_time import datenum, datenum_to_datetime
from atmosgw.curate.obs._common import find_in, note, note_sources, record

KELVIN = 273.15
EXTRAS = {"RH": "RH", "GPS_HEIGHT": "GpsHeight"}
_NAME = re.compile(r"Sonde_(\d{4})(\d\d)(\d\d)-(\d\d)(\d\d)([ab])\.nc$")


def load(settings, inst_info):
    """Sondes launched in settings["time_range"] (datenums). Returns (flights,
    file_list); flight dicts: see trajectory.py.
    """
    note_sources(inst_info, {"Lat": "Lat", "Lon": "Lon", "Time": "Time",
                             "Alt": "HeightMSL", "Pres": "P", "Temp": "Temp",
                             "U": "Ecomp", "V": "Ncomp"})
    note(inst_info, "Alt", "geopotential height / 1000 (checked hydrostatically)")
    note(inst_info, "Temp", "Temp (degrees C) + 273.15")
    for name in settings["additional_vars"]:
        if name not in EXTRAS:
            raise KeyError(f"Variable {name} not found in the TEAMx sonde files "
                           f"(available: {', '.join(EXTRAS)})")
    start, end = settings["time_range"]
    flights, file_list = [], []
    for path in sorted(find_in(inst_info, "Sonde_*.nc")):
        found = _NAME.search(os.path.basename(path))
        if not found:
            continue
        nominal = datenum(*(int(found[k]) for k in range(1, 6)))
        if not start - 1 / 24 <= nominal <= end + 1 / 24:
            continue
        col = read_sonde(path)
        if col is None or not start <= col["Time"][0] <= end:
            continue
        if settings["verbose"]:
            print(f"----> Loading TEAMx radiosondes: {os.path.basename(path)}")
        file_list.append(os.path.basename(path))
        flights.append({
            "Lat": col["Lat"], "Lon": col["Lon"], "Time": col["Time"],
            "Alt": col["HeightMSL"] / 1000, "Pres": col["P"],
            "Temp": col["Temp"] + KELVIN, "U": col["Ecomp"], "V": col["Ncomp"],
            **{name: col[EXTRAS[name]] for name in settings["additional_vars"]},
            "flight_id": "Sterzing-"
                         + str(datenum_to_datetime(col["Time"][0], "ms"))[:19]
                         + "-" + found[6],
            "platform_id": "Sterzing", "platform_name": "Sterzing",
            "platform_type": f"sonde {col['Serial']} ({col['Laptop']})",
            "start_time": col["Time"][0], "source_file": len(file_list)})
    if not file_list:
        record(inst_info)["files_not_found"].append(
            f"TEAMx sondes for {str(datenum_to_datetime(start))[:10]} to "
            f"{str(datenum_to_datetime(end))[:10]}")
    return flights, file_list


def read_sonde(path):
    """Columns of one file up to its highest height (NaN rows dropped), plus
    ``Serial`` and ``Laptop`` text; None if it has no valid sample.
    """
    names = ("Time", "Lat", "Lon", "HeightMSL", "GpsHeight", "P", "Temp", "RH",
             "Ecomp", "Ncomp")
    with xr.open_dataset(path, decode_times=False) as ds:
        col = {n: np.asarray(ds[n].values, dtype=float).ravel() for n in names}
        text = {n: b"".join(np.ravel(ds[n].values, order="F")).decode(
            "latin-1").strip() if n in ds else "" for n in ("Serial", "Laptop")}
    ok = np.isfinite(col["Time"]) & np.isfinite(col["HeightMSL"])
    if not ok.any():
        return None
    col = {n: v[ok] for n, v in col.items()}
    top = int(np.argmax(col["HeightMSL"]))
    col = {n: v[:top + 1] for n, v in col.items()}
    return {**col, **text}
