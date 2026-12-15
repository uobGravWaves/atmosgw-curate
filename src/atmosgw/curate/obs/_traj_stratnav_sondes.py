"""Trajectory reader for the STRAT-NAV campaign radiosondes from Llanbedr, Wales,
from 29 November 2026: Vaisala MW41 sounding archives
``<site>_YYYYMMDD_HHMMSS[_<name>].digicora`` (zip files of XML tables), one per
sounding, RS41-SGE sondes. PRELIMINARY: not reviewed.

- read: ``SynchronizedSoundingData.xml`` (the processed 1 s samples), with
  ``Radiosondes.xml`` (serial number, sonde type), ``sounding_information.xml``
  and ``sounding_start_data.xml``. -32768 is the fill value; the site name is
  the file name's first word.
- time = ``RADIO_RESET_TIME`` (UTC) + ``RADIORXTIMEPK`` seconds; this gives the
  launch time in the file names to 2 s.
- height ``GEOPOTENTIAL_HEIGHT``; pressure is MW41's, computed from the GPS
  height (``PRESSURE_CALCULATION_MODE`` "PressureFromHeight"); temperature in K.
- samples marked ``DROPPING`` (the descent) and those after the highest height
  are dropped; the per-sample ``STATUS`` codes are not interpreted (UNVERIFIED).
- archives with no samples (failed preparations) or under 10 samples are
  skipped; several archives of one sonde (copies, or the same sounding
  re-recorded) give one flight: the non-telemetry one with most samples
  (others listed in ``multiple_matches``).

Output: ``Lat``, ``Lon``, ``Time`` (datenum), ``Alt`` (km), ``Pres`` (hPa),
``Temp`` (K), ``U``, ``V`` (m s-1); extras ``RH`` (%), ``GEOMETRIC_HEIGHT`` (m).
"""

import os
import re
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

from atmosgw.curate.matlab_time import datenum, datenum_to_datetime
from atmosgw.curate.obs._common import find_in, note, note_sources, record

FILL = -32768
MIN_SAMPLES = 10
EXTRAS = {"RH": "HUMIDITY", "GEOMETRIC_HEIGHT": "GEOMETRICHEIGHT"}
_COLUMNS = ("LATITUDE", "LONGITUDE", "GEOPOTENTIAL_HEIGHT", "PRESSURE", "TEMPERATURE",
            "WINDEAST", "WINDNORTH", "HUMIDITY", "GEOMETRICHEIGHT", "RADIORXTIMEPK")
_NAME = re.compile(r"_(\d{4})(\d\d)(\d\d)_(\d\d)(\d\d)(\d\d)(_[^/]*)?\.digicora$")


def load(settings, inst_info):
    """Sondes launched in settings["time_range"] (datenums). Returns (flights,
    file_list); flight dicts: see trajectory.py.
    """
    note_sources(inst_info, {"Lat": "LATITUDE", "Lon": "LONGITUDE",
                             "Time": "RADIO_RESET_TIME + RADIORXTIMEPK",
                             "Alt": "GEOPOTENTIAL_HEIGHT", "Pres": "PRESSURE",
                             "Temp": "TEMPERATURE", "U": "WINDEAST", "V": "WINDNORTH"})
    note(inst_info, "Alt", "geopotential height / 1000")
    note(inst_info, "Pres", "MW41 pressure from GPS height")
    for name in settings["additional_vars"]:
        if name not in EXTRAS:
            raise KeyError(f"Variable {name} not found in the STRAT-NAV sonde files "
                           f"(available: {', '.join(EXTRAS)})")
    start, end = settings["time_range"]
    by_serial = {}
    for path in sorted(find_in(inst_info, "*.digicora")):
        found = _NAME.search(os.path.basename(path))
        if not found:
            continue
        nominal = datenum(*(int(found[k]) for k in range(1, 7)))
        if not start - 1 / 24 <= nominal <= end + 1 / 24:
            continue
        sounding = read_sounding(path)
        if sounding is None or not start <= sounding["Time"][0] <= end:
            continue
        by_serial.setdefault(sounding["serial"], []).append(sounding)
    flights, file_list = [], []
    for serial, soundings in by_serial.items():
        soundings.sort(key=lambda s: (s["telemetry"], -s["Time"].size, s["file"]))
        col = soundings[0]
        if len(soundings) > 1:
            record(inst_info)["multiple_matches"].append(
                f"{str(datenum_to_datetime(col['Time'][0]))[:10]}: sonde {serial} in "
                f"{len(soundings)} archives; used {col['file']}")
        if settings["verbose"]:
            print(f"----> Loading STRAT-NAV radiosondes: {col['file']}")
        file_list.append(col["file"])
        flights.append({
            "Lat": col["LATITUDE"], "Lon": col["LONGITUDE"], "Time": col["Time"],
            "Alt": col["GEOPOTENTIAL_HEIGHT"] / 1000, "Pres": col["PRESSURE"],
            "Temp": col["TEMPERATURE"], "U": col["WINDEAST"], "V": col["WINDNORTH"],
            **{name: col[EXTRAS[name]] for name in settings["additional_vars"]},
            "flight_id": f"{col['site']}-"
                         + str(datenum_to_datetime(col["Time"][0], "ms"))[:19],
            "platform_id": col["site"], "platform_name": col["site"],
            "platform_type": f"{col['type']} {serial}",
            "start_time": col["Time"][0], "source_file": len(file_list)})
    order = np.argsort([f["start_time"] for f in flights], kind="stable")
    flights = [flights[k] for k in order]
    if not flights:
        record(inst_info)["files_not_found"].append(
            f"STRAT-NAV sondes for {str(datenum_to_datetime(start))[:10]} to "
            f"{str(datenum_to_datetime(end))[:10]}")
    return flights, file_list


def read_sounding(path):
    """Columns of one archive's ascent (fill values NaN; ``Time`` datenum) with
    ``serial``, ``type``, ``site``, ``telemetry``, ``file``; None if it has
    fewer than MIN_SAMPLES samples.
    """
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        if "SynchronizedSoundingData.xml" not in names:
            return None

        def first_row(name):
            if name not in names:
                return {}
            row = ET.fromstring(archive.read(name)).find("Row")
            return {} if row is None else row.attrib

        rows = ET.fromstring(
            archive.read("SynchronizedSoundingData.xml")).findall("Row")
        if len(rows) < MIN_SAMPLES:
            return None
        info = first_row("sounding_information.xml")
        start = first_row("sounding_start_data.xml")
        sonde = first_row("Radiosondes.xml")
    col = {n: np.array([float(r.get(n, FILL)) for r in rows]) for n in _COLUMNS}
    for value in col.values():
        value[value == FILL] = np.nan
    dropping = np.array([r.get("DROPPING") == "True" for r in rows])
    reset = np.datetime64(start["RADIO_RESET_TIME"][:26], "us")
    epoch = datenum(1970, 1, 1)
    col["Time"] = (epoch + reset.astype(np.int64) / 86400e6
                   + col.pop("RADIORXTIMEPK") / 86400)
    keep = (~dropping & np.isfinite(col["Time"])
            & np.isfinite(col["GEOPOTENTIAL_HEIGHT"]))
    if keep.sum() < MIN_SAMPLES:
        return None
    order = np.flatnonzero(keep)[np.argsort(col["Time"][keep], kind="stable")]
    col = {n: v[order] for n, v in col.items()}
    top = int(np.argmax(col["GEOPOTENTIAL_HEIGHT"]))
    col = {n: v[:top + 1] for n, v in col.items()}
    if col["Time"].size < MIN_SAMPLES:
        return None
    site = os.path.basename(str(path)).split("_")[0].split()[0] or "STRAT-NAV"
    return {**col, "serial": sonde.get("SERIALNBR", "unknown"),
            "type": sonde.get("SONDETYPENAME", "RS41"),
            "site": site,
            "telemetry": info.get("ISTELEMETRYSOUNDING") == "True",
            "file": os.path.basename(str(path))}
