"""Trajectory reader for Met Office high-resolution radiosondes (CEDA
``badc/ukmo-rad-hires``, Open Government Licence), one file per launch:
``metoffice-*radiosonde_<station>_<yyyymmddHH[MMSS]>*`` as ``.edt``, ``.spf``
(both Vaisala binary "edited data") or ``_autosonde-launch.tsv`` (the same data
as text, temperature to 0.01 K). PRELIMINARY: not reviewed. Where a launch
has both (stamps up to 1 s apart), the tsv is read.
Also reads the British Antarctic Survey's Halley and Rothera sondes (CEDA
``badc/bas``, "BASsondes"): ``radiosonde_<station>_<yyyymmddHH>.edt``.
Not read: ``.dat[.gz]`` (Aberporth 1990-2000, undocumented; nearly all have an
.edt).

Binary layout: Vaisala, "Sounding Data File Formats for PC-based Systems",
Files-T591en-1.3 (CEDA doc/edt_format.pdf), tables 2, 3 and 5: header (50
bytes), identification (196), SYSPAR (8087), 25 standard-level records
(skipped), then the 40-byte samples; little-endian, -32768 missing.

- time = launch (header, UTC; seconds from the file name where given) +
  elapsed time. The year is the folder's where the name disagrees (Gibraltar,
  March-April 2000, is stamped 2020).
- binary wind components are positive *from* the north and east: sign changed.
- height is geopotential (not stated; hydrostatic integration agrees to about
  2 m at 24 km, where geometric height would differ by 90 m).
- pressure is exp(Pscl / 4096), finer than the 0.1 hPa field at height.
- positions are the sonde's (0.01 degrees), computed from the station position
  in the header; that has the wrong sign in some files (e.g. Mount Pleasant
  2007-2012 at 51.8 N, 58.4 E; all of Gan): moved to the right station
  (recorded).
- stations filed under a number are given place names (PLACES).

Output: ``Lat``, ``Lon``, ``Time`` (datenum), ``Alt`` (km), ``Pres`` (hPa),
``Temp`` (K), ``U``, ``V`` (m s-1); extras ``RH`` (%), ``TD`` (K), ``MR``
(g kg-1), ``DD`` (degrees, from), ``FF`` (m s-1).
"""

import math
import os
import re

import numpy as np
import pandas as pd

from atmosgw.curate.matlab_time import datenum, datenum_to_datetime
from atmosgw.curate.obs._common import find_in, note, note_sources, record
from atmosgw.curate.obs._traj_dwd_sondes import _station_filter

MISSING = -32768
EXTRAS = ("RH", "TD", "MR", "DD", "FF")
_NAME = re.compile(r"(?:metoffice-.*)?radiosonde_([^_]+)_(\d{10})(\d{4})?"
                   r"(\.edt|\.spf|_autosonde-launch\.tsv)$")
_YEAR = re.compile(r"(?:^|[/\\])(\d{4})(?=[/\\])")
_RECORD = np.dtype([("time", "<f4"), *((name, "<i2") for name in (
    "Pscl", "T", "RH", "v", "u", "Height", "P", "TD", "MR", "DD", "FF", "AZ",
    "Range", "Lon", "Lat", "SpuKey", "UsrKey", "RadarH"))])
# file units -> tsv units (divisor, offset), as listed in the tsv headers
_SCALE = {"time": (1, 0), "Pscl": (1, 0), "T": (10, 0), "RH": (1, 0), "v": (-100, 0),
          "u": (-100, 0), "Height": (1, 30000), "TD": (10, 0), "MR": (100, 0),
          "DD": (1, 0), "FF": (10, 0), "Lon": (100, 0), "Lat": (100, 0)}
# places of the stations filed under a number, from the site name in the file's
# SYSPAR block and its position. 03999 in 1993: no name, launched at sea level
# north of Aberporth. 00000: site name Aberporth, header position wrong
PLACES = {("03022", 1996): "south-uist", ("03022", 1997): "south-uist",
          ("03810", 2015): "camborne", ("03999", 1993): "cardigan-bay",
          ("03999", 2012): "pendine", ("02313", 2004): "vantaa",
          ("00000", 2000): "aberporth"}
# station positions (median of the files' own headers; Gan's sign corrected),
# used for their signs
STATIONS = {
    "aberporth": (52.13, -4.57), "albemarle": (55.01, -1.87),
    "aughton": (53.55, -2.92), "boulmer": (55.41, -1.60),
    "camborne": (50.21, -5.32), "castor-bay": (54.50, -6.34),
    "crawley": (51.08, -0.22), "eskdalemuir": (55.31, -3.21),
    "gan": (-0.69, 73.14), "gibraltar": (36.15, -5.34),
    "halley": (-75.58, -26.57), "rothera": (-67.57, -68.12),
    "hemsby": (52.68, 1.68), "herstmonceux": (50.89, 0.32),
    "hillsborough": (54.48, -6.01), "lerwick": (60.13, -1.18),
    "mount-pleasant": (-51.81, -58.44), "shanwell": (56.43, -2.87),
    "south-uist": (57.42, -7.40), "st-helena": (-15.94, -5.66),
    "stornoway": (58.21, -6.31), "watnall": (53.01, -1.25),
    "woodvale": (53.58, -3.05),
}


def load(settings, inst_info):
    """Flights launched in settings["time_range"] (datenums) at the requested
    stations. Returns (flights, file_list); flight dicts: see trajectory.py.
    """
    note_sources(inst_info, {"Lat": "Lat", "Lon": "Lon", "Time": "launch time + time",
                             "Alt": "Height", "Pres": "Pscl", "Temp": "T", "U": "u",
                             "V": "v"})
    note(inst_info, "Alt", "geopotential height (inferred: hydrostatic check) / 1000")
    note(inst_info, "Pres", "exp(Pscl / 4096)")
    note(inst_info, "Time", "launch time (UTC) + elapsed time (s)")
    for name in settings["additional_vars"]:
        if name not in EXTRAS:
            raise KeyError(f"Variable {name} not found in the radiosonde "
                           f"files (available: {', '.join(EXTRAS)})")
    start, end = settings["time_range"]
    wanted = _station_filter(settings.get("stations"))
    launches, tsv = [], {}
    for path, station, hour, rest in _files(inst_info, start, end):
        if not math.floor(start) - 1 <= hour <= end:
            continue
        launch = hour + (int(rest[:2]) * 60 + int(rest[2:])) / 86400 if rest else None
        launches.append((hour, station, path, launch))
        if path.endswith(".tsv"):
            tsv.setdefault(station, []).append(launch)
    # one file per launch: no spf within 10 s of a tsv
    launches = [x for x in launches if not (
        x[2].endswith(".spf") and x[1] in tsv
        and np.min(np.abs(np.array(tsv[x[1]]) - x[3])) * 86400 < 10)]
    flights, file_list, matched = [], [], set()
    moved = filled = 0
    for hour, station, path, launch in sorted(launches, key=lambda x: x[:3]):
        if launch is not None and not start <= launch <= end:
            continue
        read = read_tsv if path.endswith(".tsv") else read_binary
        found = read(path)
        if found is None:
            record(inst_info).setdefault("files_without_data", []).append(
                os.path.basename(path))
            continue
        head, col = found
        names = {head["id"], station.lower()}
        if wanted is not None and not names & wanted:
            continue
        matched |= names
        if launch is None:
            launch = hour + head["minute"] / 1440
        if not start <= launch <= end:
            continue
        if settings["verbose"]:
            print(f"----> Loading {inst_info['inst']}: {os.path.basename(path)}")
        lat, lon, shifted = _right_signs(station, head, col["Lat"], col["Lon"])
        moved += shifted
        if np.all(np.isnan(lat) | np.isnan(lon)) and head["position"] is not None:
            lat0, lon0 = (STATIONS[station] if head["id"] == "00000"
                          else _signed(station, *head["position"]))
            lat, lon = np.full(lat.shape, lat0), np.full(lon.shape, lon0)
            filled += 1
        file_list.append(os.path.basename(path))
        flights.append({
            "Lat": lat, "Lon": lon, "Time": launch + col["time"] / 86400,
            "Alt": col["Height"] / 1000, "Pres": np.exp(col["Pscl"] / 4096),
            "Temp": col["T"], "U": col["u"], "V": col["v"],
            **{name: col[name] for name in settings["additional_vars"]},
            "flight_id": f"{station}-{str(datenum_to_datetime(launch, 'ms'))[:19]}",
            "platform_id": head["id"], "platform_name": station,
            "platform_type": head["sonde"], "start_time": launch,
            "source_file": len(file_list)})
    if wanted is not None:
        record(inst_info)["files_not_found"].extend(
            f"station {w}" for w in sorted(wanted - matched))
    elif not launches:
        record(inst_info)["files_not_found"].append(
            f"{inst_info['inst']} files for {str(datenum_to_datetime(start))[:10]} to "
            f"{str(datenum_to_datetime(end))[:10]}")
    position = (f"the sonde's position; the station's where the file gives none "
                f"({filled} of {len(flights)} flights); wrong sign in the file's "
                f"station position corrected for {moved} flights")
    note(inst_info, "Lat", position)
    note(inst_info, "Lon", position)
    return flights, file_list


def read_binary(path):
    """(head, columns) of an .edt or .spf file, or None if it has no samples or is
    not one. head: ``id`` (WMO, 5 digits), ``minute`` (of the launch hour),
    ``position`` (station lat, lon), ``sonde``; columns in tsv units, NaN missing.
    """
    with open(path, "rb") as handle:
        data = handle.read()
    if len(data) < 246 or not data.startswith(b"(C) Vaisala"):
        return None
    n_ident, n_syspar, n_rows, _, kind, length = (
        int(x) for x in np.frombuffer(data, "<i2", 6, 20))
    if kind != 2 or length != _RECORD.itemsize:
        return None
    ident = np.frombuffer(data, "<i2", 22, 50).astype(int)
    offset = 50 + n_ident + n_syspar + 25 * length
    n_rows = min(n_rows, (len(data) - offset) // length)
    if n_rows < 1:
        return None
    rows = np.frombuffer(data, _RECORD, n_rows, offset)
    col = {}
    for name, (divisor, shift) in _SCALE.items():
        value = rows[name].astype(float)
        value[value == MISSING] = np.nan
        col[name] = value / divisor + shift
    return {"id": f"{ident[2] * 1000 + ident[3]:05d}", "minute": int(ident[21]),
            "position": (ident[4] / 100, ident[5] / 100), "sonde": ""}, col


def read_tsv(path):
    """As read_binary, for an autosonde .tsv file (no station position)."""
    with open(path, encoding="latin-1") as handle:
        lines = handle.read().splitlines()
    info = dict(line.split(":", 1) for line in lines[:20] if ":" in line)
    first = next((k for k, line in enumerate(lines)
                  if line.split()[:2] == ["time", "Pscl"]), None)
    if first is None:
        return None
    names = lines[first].split()
    rows = [line.split() for line in lines[first + 1:]]
    rows = [row for row in rows if len(row) == len(names)]
    if not rows:
        return None
    values = np.array(rows, dtype=float)
    values[values == MISSING] = np.nan
    return {"id": info["Station"].split()[0], "minute": None, "position": None,
            "sonde": info.get("RS type", "").strip()}, {
                name: values[:, names.index(name)] for name in _SCALE}


def list_stations(inst_info):
    """One row per station below inst_info["path"]: id, name, latitude, longitude
    (from its latest binary file) and its first and last launch day.
    """
    by_station = {}
    for path, station, hour, _ in _files(inst_info):
        by_station.setdefault(station, []).append((hour, path))
    rows = []
    for station, files in sorted(by_station.items()):
        files.sort()
        row = {"station_id": "", "name": station, "latitude": np.nan,
               "longitude": np.nan,
               "first_day": datenum_to_datetime(math.floor(files[0][0])),
               "last_day": datenum_to_datetime(math.floor(files[-1][0]))}
        for _, path in reversed(files):
            found = None if path.endswith(".tsv") else read_binary(path)
            if found is not None:
                row["station_id"] = found[0]["id"]
                row["latitude"], row["longitude"] = _signed(station,
                                                            *found[0]["position"])
                break
        rows.append(row)
    return pd.DataFrame(rows, columns=["station_id", "name", "latitude", "longitude",
                                       "first_day", "last_day"])


# supporting functions


def _files(inst_info, start=None, end=None):
    """(path, station, datenum of the launch hour, MMSS or None) of each file; with
    start and end, only the folders of those years are searched if they exist.
    """
    root = inst_info["path"]
    folders = [root]
    if start is not None:
        years = range(int(str(datenum_to_datetime(start - 1))[:4]),
                      int(str(datenum_to_datetime(end))[:4]) + 1)
        folders = [f for f in (os.path.join(root, str(y)) for y in years)
                   if os.path.isdir(f)] or [root]
    out = []
    for folder in folders:
        for path in find_in(inst_info, "*radiosonde_*", root=folder):
            found = _NAME.search(os.path.basename(path))
            if not found:
                continue
            station, stamp, rest, _ = found.groups()
            year = _YEAR.findall(os.path.relpath(path, root))
            year = int(year[-1]) if year else int(stamp[:4])
            month, day, hour = int(stamp[4:6]), int(stamp[6:8]), int(stamp[8:])
            if month == 0 or day == 0:  # (one file without a date)
                continue
            out.append((path, PLACES.get((station, year), station),
                        datenum(year, month, day, hour), rest))
    return out


def _signed(station, lat, lon):
    """A station position with the signs of the known one (STATIONS)."""
    known = STATIONS.get(station)
    if known is None:
        return lat, lon
    return math.copysign(lat, known[0]), math.copysign(lon, known[1])


def _right_signs(station, head, lat, lon):
    """Sonde positions moved by any sign error in the header's station position
    they were computed from; and whether they were.
    """
    good = np.flatnonzero(np.isfinite(lat) & np.isfinite(lon))
    if head["position"] is None or good.size == 0:
        return lat, lon, False
    lat0, lon0 = head["position"]
    right = _signed(station, lat0, lon0)
    first = lat[good[0]], lon[good[0]]
    if math.dist(first, right) <= math.dist(first, (lat0, lon0)):  # (also if equal)
        return lat, lon, False
    return lat + (right[0] - lat0), lon + (right[1] - lon0), True
