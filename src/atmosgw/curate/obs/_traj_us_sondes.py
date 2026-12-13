"""Trajectory reader for US National Weather Service 1 s radiosondes ("B-BUFR",
NOAA NCEI C01630, from August 2005), one file per launch:
``<WBAN station>_<yyyymmddHH>[.gz]`` (nominal hour; launch is up to an hour
before, sometimes after, and in some 00 UTC files of 2021-2022 23 hours after:
the launch time in the file is right, by ERA5). PRELIMINARY: not reviewed.

BUFR edition 3 carrying its own tables, decoded here without a BUFR library
(checked against the NWS decoder's sample output, B-BUFR_Decoder.tar). Read:
NC002019 (registration), NC002023 (processed pressure, temperature, humidity)
and NC002024 (processed GPS wind and position); contents and quality codes from
Req9rev16.doc in the same archive. "Processed" data are smoothed and screened by
the NWS software; the raw messages are not read.

- temperature is the radiation-corrected one, pressure the smoothed one, height
  geopotential (GPS geometric height as an extra).
- winds, positions and their flags are put on the temperature times (both 1 s).
- sondes of type 154 (from 2021) store winds in knots although the file says
  m s-1: the drift of the positions gives a factor of 0.51 in every such ascent
  and 1.00 in all others. Found for each ascent from its drift (recorded).
- samples after the highest level that passed quality control (the descent, in
  some recent files) are dropped; heights that failed it are left out.
- values that failed or were deleted by quality control (codes 2, 3, 4, 7, 8;
  mostly gaps filled by interpolation) are flagged.

Output: ``Lat``, ``Lon``, ``Time`` (datenum), ``Alt`` (km), ``Pres`` (hPa),
``Temp`` (K), ``U``, ``V`` (m s-1); extras ``RH`` (%), ``TD`` (K, dew point),
``T_UNCORRECTED`` (K, no radiation correction), ``GPS_HEIGHT`` (m).
"""

import gzip
import math
import os
import re

import numpy as np
import pandas as pd

from atmosgw.curate.matlab_time import datenum, datenum_to_datetime
from atmosgw.curate.obs._common import (
    find_in,
    maybe_in_region,
    note,
    note_sources,
    record,
)
from atmosgw.curate.obs._traj_dwd_sondes import _station_filter

KNOT = 1852 / 3600  # m s-1
EXTRAS = ("RH", "TD", "T_UNCORRECTED", "GPS_HEIGHT")
BAD_QUALITY = (2, 3, 4, 7, 8)  # (Req9rev16 table 9-19)
_NAME = re.compile(r"(\d{5})_(\d{4})(\d\d)(\d\d)(\d\d)(\.gz)?$")
# columns of the messages (values; quality code = the next column)
_PTU = {"time": 16, "P": 27, "RH": 30, "T_UNCORRECTED": 34, "T": 38, "TD": 41, "Z": 44}
_GPS = {"time": 16, "Lat": 22, "Lon": 25, "GPS_HEIGHT": 28, "U": 31, "V": 34}
_EXPECTED = {23: {16: "YEAR", 27: "PRLC", 30: "REHU", 34: "TMDB", 38: "TMDB",
                  41: "TMDP", 44: "GPH10"},
             24: {16: "YEAR", 22: "CLATH", 25: "CLONH", 28: "HEIT", 31: "UWND",
                  34: "VWND"}}


def load(settings, inst_info):
    """Flights launched in settings["time_range"] (datenums) at the requested
    stations. Returns (flights, file_list); flight dicts: see trajectory.py.
    """
    note_sources(inst_info, {"Lat": "NC002024 CLATH", "Lon": "NC002024 CLONH",
                             "Time": "NC002023 TIMEST", "Alt": "NC002023 GPH10",
                             "Pres": "NC002023 PRLC (smoothed)",
                             "Temp": "NC002023 TMDB (corrected)",
                             "U": "NC002024 UWND", "V": "NC002024 VWND"})
    note(inst_info, "Alt", "geopotential height / 1000")
    for key in ("Pres", "Temp", "U", "V"):
        note(inst_info, f"{key}Bad", "quality code (MAQC) "
                                     + ", ".join(map(str, BAD_QUALITY)))
    for name in settings["additional_vars"]:
        if name not in EXTRAS:
            raise KeyError(f"Variable {name} not found in the US radiosonde files "
                           f"(available: {', '.join(EXTRAS)})")
    start, end = settings["time_range"]
    wanted = _station_filter(settings.get("stations"))
    files = [(hour, wban, path) for path, wban, hour in _files(inst_info, start, end)
             if start - 25 / 24 <= hour <= end + 3 / 24]
    flights, file_list, matched = [], [], set()
    knots = filled = 0


    def accept(site):  # (the time to a minute: the exact check is below)
        names = {site["id"], site["name"].lower(), site["wban"]}
        if wanted is not None and not names & wanted:
            return False
        matched.update(names)
        return (start - 1 / 1440 <= site["launch"] <= end + 1 / 1440
                and maybe_in_region(settings, *site["position"]))

    for _, wban, path in sorted(files):
        try:
            found = read_launch(path, accept)
        except (ValueError, IndexError, EOFError):  # (truncated file)
            found = None
        if found is None:
            record(inst_info).setdefault("files_without_data", []).append(
                os.path.basename(path))
            continue
        head, col = found
        if col is None or not start <= head["launch"] <= end:
            continue
        if settings["verbose"]:
            print(f"----> Loading US radiosondes: {os.path.basename(path)}")
        if np.all(np.isnan(col["Lat"]) | np.isnan(col["Lon"])):
            col["Lat"], col["Lon"] = (np.full(col["Lat"].shape, x)
                                      for x in head["position"])
            filled += 1
        knots += head["knots"]
        file_list.append(os.path.basename(path))
        flights.append({
            "Lat": col["Lat"], "Lon": col["Lon"], "Time": col["time"],
            # (heights that failed quality control are left out)
            "Alt": np.where(col["ZBad"], np.nan, col["Z"]) / 1000,
            "Pres": col["P"] / 100, "Temp": col["T"],
            "U": col["U"], "V": col["V"], "PresBad": col["PBad"],
            "TempBad": col["TBad"], "UBad": col["UBad"], "VBad": col["VBad"],
            **{name: col[name] for name in settings["additional_vars"]},
            # (by WBAN: some Alaskan sites give their parent office's name)
            "flight_id": f"{wban}-"
                         + str(datenum_to_datetime(head["launch"], "ms"))[:19],
            "platform_id": head["id"], "platform_name": head["name"],
            "platform_type": head["sonde"], "start_time": head["launch"],
            "source_file": len(file_list)})
    if wanted is not None:
        record(inst_info)["files_not_found"].extend(
            f"station {w}" for w in sorted(wanted - matched))
    elif not files:
        record(inst_info)["files_not_found"].append(
            f"US radiosonde files for {str(datenum_to_datetime(start))[:10]} to "
            f"{str(datenum_to_datetime(end))[:10]}")
    position = (f"the sonde's position; the station's where the file gives none "
                f"({filled} of {len(flights)} flights)")
    note(inst_info, "Lat", position)
    note(inst_info, "Lon", position)
    for key in ("U", "V"):
        note(inst_info, key, f"stored in knots in {knots} of {len(flights)} flights "
                             "(found from the drift): converted")
    return flights, file_list


def read_launch(path, accept=None):
    """(head, columns) of one file up to its highest level, or None if it lacks
    the messages needed. head: ``id`` (WMO, 5 digits), ``name`` (ICAO), ``wban``,
    ``position``, ``launch`` (datenum), ``sonde``, ``knots`` (winds converted);
    columns: 1 s samples in file units, NaN missing, and ``<name>Bad`` masks, or None
    if accept(head) is false for the registration message, read first.
    """
    with (gzip.open if str(path).endswith(".gz") else open)(path, "rb") as handle:
        data = handle.read()
    first = read_bufr(data, (19,)).get(19)
    if first is None:
        return None
    # (ICLX is given twice, for the parent office and the launch site: the last)
    info, names = dict(first), [name for name, _ in first]
    site = {"id": f"{int(info['WMOB'][0]):02d}{int(info['WMOS'][0]):03d}",
            "name": info["ICLX"].decode("latin-1").strip("\0 ").upper(),
            "wban": os.path.basename(str(path))[:5]}
    time, _ = _times(first, names.index("HOUR") - 3)  # (the launch's)
    if accept is not None and time.size and not accept(dict(
            site, launch=time[0], position=tuple(
                first[names.index(name)][1][0] for name in ("CLATH", "CLONH")))):
        return site, None
    messages = read_bufr(data, (23, 24))
    if 23 not in messages:
        return None
    for kind, names in _EXPECTED.items():
        if kind in messages and any(messages[kind][k][0] != name
                                    for k, name in names.items()):
            raise NotImplementedError(f"{path}: unexpected layout of message {kind}.")
    ptu = messages[23]
    time, order = _times(ptu, _PTU["time"])
    col = {"time": time}
    for name, k in _PTU.items():
        if name != "time":
            col[name] = ptu[k][1][order]
            col[f"{name}Bad"] = np.isin(ptu[k + 1][1][order], BAD_QUALITY)
    # the ascent ends at the highest height that passed quality control, so one
    # failed height spike cannot cut the sounding short
    good_z = np.where(col["ZBad"], np.nan, col["Z"])
    if np.all(np.isnan(good_z)):
        return None
    col = {name: value[:np.nanargmax(good_z) + 1] for name, value in col.items()}
    # GPS samples at the same times (to 0.5 s)
    n = col["time"].size
    at, same = np.zeros(n, dtype=int), np.zeros(n, dtype=bool)
    gps = messages.get(24)
    if gps is not None:
        gps_time, gps_order = _times(gps, _GPS["time"])
    if gps is not None and gps_time.size:
        right = np.clip(np.searchsorted(gps_time, col["time"]), 0, gps_time.size - 1)
        left = np.maximum(right - 1, 0)
        nearer = (np.abs(gps_time[left] - col["time"])
                  < np.abs(gps_time[right] - col["time"]))
        at = np.where(nearer, left, right)
        same = np.abs(gps_time[at] - col["time"]) * 86400 < 0.5
    for name, k in _GPS.items():
        if name == "time":
            continue
        col[name], col[f"{name}Bad"] = np.full(n, np.nan), np.zeros(n, dtype=bool)
        if same.any():
            col[name][same] = gps[k][1][gps_order][at[same]]
            col[f"{name}Bad"][same] = np.isin(gps[k + 1][1][gps_order][at[same]],
                                              BAD_QUALITY)
    sonde = int(ptu[3][1][0]) if np.isfinite(ptu[3][1][0]) else 0
    factor = wind_factor(col)
    knots = factor < 0.75 if np.isfinite(factor) else sonde == 154
    if knots:
        col["U"], col["V"] = col["U"] * KNOT, col["V"] * KNOT
    launch = _times(ptu, 5)[0]
    return {**site, "position": (ptu[11][1][0], ptu[12][1][0]), "launch": launch[0],
            "sonde": f"WMO radiosonde type {sonde}", "knots": bool(knots)}, col


def wind_factor(col):
    """Velocity from the positions relative to the file's wind, median over 60 s
    pieces with wind above 3: about 1, or 0.51 if in knots; NaN if unknown.
    """
    step = 60
    n = (col["time"].size - 1) // step
    if n < 3:
        return np.nan
    edge = np.arange(n + 1) * step
    seconds = np.diff(col["time"][edge]) * 86400
    lat, lon = col["Lat"][edge], col["Lon"][edge]
    metres = np.deg2rad(1) * 6371e3
    east = np.diff(lon) * np.cos(np.deg2rad(lat[1:])) * metres / seconds
    north = np.diff(lat) * metres / seconds
    u, v = (col[k][:n * step].reshape(n, step).mean(axis=1) for k in ("U", "V"))
    bad = (col["LatBad"] | col["LonBad"] | col["UBad"] | col["VBad"])
    bad = bad[:n * step].reshape(n, step).any(axis=1)
    good = (np.isfinite(east + north + u + v) & ~bad & (np.abs(seconds - step) < 5)
            & (np.hypot(u, v) > 3))
    if good.sum() < 3:
        return np.nan
    return np.median((east * u + north * v)[good] / (u**2 + v**2)[good])


def list_stations(inst_info):
    """One row per station below inst_info["path"]: WMO id, ICAO name, latitude,
    longitude (from its latest file) and its first and last nominal launch day.
    """
    by_station = {}
    for path, wban, hour in _files(inst_info):
        by_station.setdefault(wban, []).append((hour, path))
    rows = []
    for _, files in sorted(by_station.items()):
        files.sort()
        head = next((found[0] for found in (read_launch(p) for _, p in files[::-1])
                     if found is not None), None)
        if head is None:
            continue
        rows.append({"station_id": head["id"], "name": head["name"],
                     "latitude": head["position"][0], "longitude": head["position"][1],
                     "first_day": datenum_to_datetime(math.floor(files[0][0])),
                     "last_day": datenum_to_datetime(math.floor(files[-1][0]))})
    return pd.DataFrame(rows, columns=["station_id", "name", "latitude", "longitude",
                                       "first_day", "last_day"])


# BUFR


def read_bufr(data, kinds):
    """{message sub-type: [(name, values), ...]} of the sub-types in kinds, from a
    BUFR file that carries its own (NCEP) tables; values are float64 arrays over
    the samples, NaN missing, or bytes for text (first sample's).
    """
    elements, sequences, parts = {}, {}, {}
    at = data.find(b"BUFR")
    while at >= 0:
        size = int.from_bytes(data[at + 4:at + 7], "big")
        message = data[at:at + size]
        one = message[8:]
        length = int.from_bytes(one[:3], "big")
        category, kind, optional = one[8], one[9], one[7] & 128
        rest = one[length:]
        if optional:
            rest = rest[int.from_bytes(rest[:3], "big"):]
        length = int.from_bytes(rest[:3], "big")
        three, four = rest[:length], rest[length:]
        four = four[4:int.from_bytes(four[:3], "big")]
        count = int.from_bytes(three[4:6], "big")
        if category == 11:  # (table message; those that close the tables are empty)
            if count:
                _read_tables(four, elements, sequences)
        elif kind in kinds and count:
            codes = [int.from_bytes(three[k:k + 2], "big")
                     for k in range(7, len(three) - 1, 2)]
            keys = [f"{c >> 14}{(c >> 8) & 63:02d}{c & 255:03d}" for c in codes if c]
            parts.setdefault(kind, []).append(_decode(
                four, _expand(keys, elements, sequences), count, three[6] & 64))
        at = data.find(b"BUFR", at + max(size, 4))
    return {kind: [(column[0][0], column[0][1] if isinstance(column[0][1], bytes)
                    else np.concatenate([c[1] for c in column]))
                   for column in zip(*found, strict=True)]
            for kind, found in parts.items()}


def _read_tables(text, elements, sequences):
    """Add a table message's element and sequence definitions."""
    at = 0

    def take(n):
        nonlocal at
        at += n
        return text[at - n:at].decode("latin-1")

    def number():
        nonlocal at
        at += 1
        return text[at - 1]

    for _ in range(number()):
        take(67)
    for _ in range(number()):
        key, name, unit = take(6), take(64), take(24).strip()
        scale, reference = (int(take(1).strip() + take(n).strip())
                            for n in (3, 10))
        elements[key] = (name.split()[0], unit, scale, reference, int(take(3)))
    for _ in range(number()):
        key, _ = take(6), take(64)
        sequences[key] = [take(6) for _ in range(number())]


def _expand(keys, elements, sequences):
    """Elements (name, is text, scale, reference, bits) of a list of descriptors."""
    out, extra = [], {"201": 0, "202": 0}  # (extra bits, extra scale)

    def walk(keys):
        for key in keys:
            if key[0] == "3":
                walk(sequences[key])
            elif key[:3] in extra:
                extra[key[:3]] = int(key[3:]) - 128 if int(key[3:]) else 0
            elif key[0] == "0":
                name, unit, scale, reference, bits = elements[key]
                if unit not in ("CCITT IA5", "CODE TABLE", "FLAG TABLE"):
                    scale, bits = scale + extra["202"], bits + extra["201"]
                out.append((name, unit == "CCITT IA5", scale, reference, bits))
            else:
                raise ValueError(f"BUFR operator {key} is not supported.")

    walk(keys)
    return out


def _decode(data, layout, count, compressed):
    """[(name, values)] of one message's data section."""
    if not compressed and count > 1:
        raise ValueError("Uncompressed BUFR messages of several samples are not "
                         "supported.")
    bits = np.unpackbits(np.frombuffer(data, np.uint8))
    at, out = 0, []

    def integers(n, width):
        nonlocal at
        block = bits[at:at + n * width]
        if block.size < n * width:
            raise ValueError("BUFR message shorter than its contents.")
        at += n * width
        return block.reshape(n, width) @ (1 << np.arange(width, dtype=np.int64)[::-1])

    for name, is_text, scale, reference, width in layout:
        if is_text:
            value = np.packbits(bits[at:at + width]).tobytes()
            at += width
            if compressed:
                step = int(integers(1, 6)[0])  # (bytes per sample)
                at += count * 8 * step
            out.append((name, value))
            continue
        raw = np.repeat(integers(1, width), count)
        missing = np.zeros(count, dtype=bool)
        if compressed and (step := int(integers(1, 6)[0])):
            increment = integers(count, step)
            missing = increment == 2**step - 1
            raw = raw + increment
        # (all bits set: missing, also as base + increment in some recent files)
        missing |= raw == 2**width - 1
        value = (raw + reference) / 10.0**scale
        value[missing] = np.nan
        out.append((name, value))
    return out


# supporting functions


def _times(message, k):
    """Datenums of the date and time in columns k to k+5, increasing, and the rows
    they come from (those without a time, or repeating one, are dropped).
    """
    year, month, day, hour, minute, second = (message[k + j][1] for j in range(6))
    known = np.flatnonzero(np.isfinite(year + month + day + hour + minute + second))
    days, which = np.unique(np.stack([year, month, day])[:, known], axis=1,
                            return_inverse=True)
    starts = np.array([datenum(*(int(x) for x in d)) for d in days.T], dtype=float)
    time = np.full(year.shape, np.nan)
    if known.size:
        time[known] = starts[np.ravel(which)] + (
            hour[known] * 3600 + minute[known] * 60 + second[known]) / 86400
    _, first = np.unique(np.round(time[known] * 86400, 2), return_index=True)
    rows = known[first]
    return time[rows], rows


def _files(inst_info, start=None, end=None):
    """(path, WBAN station, datenum of the nominal hour) of each file; with start
    and end, only the folders YYYY/MM of those months are searched if they exist.
    """
    root = inst_info["path"]
    folders = [root]
    if start is not None:
        first, last = (np.datetime64(str(datenum_to_datetime(t))[:7])
                       for t in (start - 1, end + 1))
        months = np.arange(first, last + np.timedelta64(1, "M"))
        folders = [f for f in (os.path.join(root, *str(m).split("-")) for m in months)
                   if os.path.isdir(f)] or [root]
    out = []
    for folder in folders:
        for path in find_in(inst_info, "*_??????????*", root=folder):
            found = _NAME.fullmatch(os.path.basename(path))
            if found:
                out.append((path, found[1], datenum(*(int(found[k])
                                                      for k in range(2, 6)))))
    return out
