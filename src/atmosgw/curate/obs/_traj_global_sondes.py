"""Trajectory reader for the global high-resolution radiosonde reports archived by
ECMWF (NOAA NCEI C01549, from October 2014). PRELIMINARY: not reviewed.

Files ``<4 letters>0001<yyyymmddHH>.*`` each hold 6 hours of BUFR reports from all
stations, decoded here without a BUFR library, using the WMO tables in
``bufr_sonde_tables.txt`` (templates 309052 and 309057, with the national
additions). Every report must use exactly the bits it contains; others are
counted as unreadable.

- only reports of at least 300 levels are read (NCEI's advice): the rest are
  mostly old-style low-resolution reports. Sampling is 1-2 s for most, up to 20 s.
- of several reports of one ascent (same station, launches within 10 minutes;
  often one ends at 100 hPa), the one reaching highest is used.
- position = launch position + the level's displacement. Some stations' launch
  positions are wrong (signs, order, minutes as decimals), with displacements
  that start from the error, or are whole positions: the first displacement is
  moved to the launch position. Where that is still over 0.3 degrees from the
  station list's position, which ECMWF adds, the list's is used. Displacements
  that need over 200 m/s are removed.
- the drift is checked against the winds in each ascent: displacements of the
  wrong sign (Korea, early 2017) are reversed, and winds in knots (Tasiilaq,
  2014) converted. Corrections are counted in the variables' comments.
- direction 0 at every level means none (Torshavn, May-June 2017): no wind.
- time = launch + the level's time. Some stations give a nominal (whole) hour.
- height is geopotential; wind is from direction (1 degree) and speed. Pressure is
  to 10 Pa (309052) or 1 Pa.
- levels without a time (e.g. below ground) and any after the highest are dropped.

UK, German and US launches are here too, so also in UKMOsondes, DWDsondes and
USsondes. Reports carry no station names.

Output: ``Lat``, ``Lon``, ``Time`` (datenum), ``Alt`` (km), ``Pres`` (hPa), ``Temp``
(K), ``U``, ``V`` (m s-1); extras ``TD`` (K, dew point), ``DD`` (degrees, from),
``FF`` (m s-1).
"""

import functools
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from atmosgw.curate.matlab_time import datenum, datenum_to_datetime
from atmosgw.curate.obs._common import find_in, note, note_sources, record
from atmosgw.curate.obs._traj_dwd_sondes import _station_filter

MIN_LEVELS = 300
KNOT = 1852 / 3600  # m s-1
EXTRAS = ("TD", "DD", "FF")
_NAME = re.compile(r"[A-Z]{4}\d{4}(\d{4})(\d\d)(\d\d)(\d\d)\..*")
# descriptors of the level data and of the launch
_LEVEL = {"time": "004086", "P": "007004", "Z": "010009", "dLat": "005015",
          "dLon": "006015", "T": "012101", "TD": "012103", "DD": "011001",
          "FF": "011002"}
_LAUNCH = ("004001", "004002", "004003", "004004", "004005", "004006")


def load(settings, inst_info):
    """Flights launched in settings["time_range"] (datenums) at the requested
    stations. Returns (flights, file_list); flight dicts: see trajectory.py.
    """
    note_sources(inst_info, {"Lat": "005001 + 005015", "Lon": "006001 + 006015",
                             "Time": "launch time + 004086", "Alt": "010009",
                             "Pres": "007004", "Temp": "012101",
                             "U": "011002, 011001", "V": "011002, 011001"})
    note(inst_info, "Alt", "geopotential height / 1000")
    note(inst_info, "Time", "launch time + time of the level (s), UTC; some stations "
                            "give a nominal launch hour")
    for name in settings["additional_vars"]:
        if name not in EXTRAS:
            raise KeyError(f"Variable {name} not found in the global radiosonde files "
                           f"(available: {', '.join(EXTRAS)})")
    start, end = settings["time_range"]
    wanted = _station_filter(settings.get("stations"))

    def accept(head):
        return (start <= head["launch"] <= end
                and (wanted is None or head["id"].lower() in wanted))

    reports, files, unreadable = {}, _files(inst_info, start, end), 0
    for _, path in files:
        if settings["verbose"]:
            print(f"----> Loading global radiosondes: {os.path.basename(path)}")
        found, bad = read_file(path, accept)
        unreadable += bad
        for head, col in found:
            reports.setdefault(head["id"], []).append((head, col, path))
    flights, file_list, moved, knots, repeats = [], [], 0, 0, 0
    for group in _ascents(reports):
        repeats += len(group) - 1
        head, col, path = max(group, key=lambda r: (np.nanmax(r[1]["Z"]),
                                                    r[1]["time"].size))
        if os.path.basename(path) not in file_list:
            file_list.append(os.path.basename(path))
        moved += head["moved"]
        knots += head["knots"]
        angle = np.deg2rad(col["DD"])
        flights.append({
            "Lat": head["position"][0] + col["dLat"],
            "Lon": (head["position"][1] + col["dLon"] + 180) % 360 - 180,
            "Time": head["launch"] + col["time"] / 86400, "Alt": col["Z"] / 1000,
            "Pres": col["P"] / 100, "Temp": col["T"],
            "U": -col["FF"] * np.sin(angle), "V": -col["FF"] * np.cos(angle),
            **{name: col[name] for name in settings["additional_vars"]},
            "flight_id": f"{head['id']}-"
                         + str(datenum_to_datetime(head["launch"], "ms"))[:19],
            "platform_id": head["id"], "platform_name": head["id"],
            "platform_type": head["sonde"], "start_time": head["launch"],
            "source_file": file_list.index(os.path.basename(path)) + 1})
    if wanted is not None:
        record(inst_info)["files_not_found"].extend(
            f"station {w}" for w in sorted(wanted - {i.lower() for i in reports}))
    elif not files:
        record(inst_info)["files_not_found"].append(
            f"global radiosonde files for {str(datenum_to_datetime(start))[:10]} to "
            f"{str(datenum_to_datetime(end))[:10]}")
    if repeats:
        record(inst_info)["multiple_matches"].append(
            f"{repeats} further report(s) of the same ascents: the highest used")
    if unreadable:
        record(inst_info)["multiple_matches"].append(
            f"{unreadable} unreadable report(s) skipped")
    position = (f"launch position + displacement; errors in these corrected for "
                f"{moved} of {len(flights)} flights")
    note(inst_info, "Lat", position)
    note(inst_info, "Lon", position)
    for key in ("U", "V"):
        note(inst_info, key, f"from direction and speed; in knots in {knots} of "
                             f"{len(flights)} flights (found by drift): converted")
    return flights, file_list


def read_file(path, accept=None, min_levels=MIN_LEVELS):
    """([(head, columns), ...], number unreadable) of one file's reports with at
    least min_levels levels, for which accept(head) is true. head: ``id`` (WMO, 5
    digits, or call sign), ``launch`` (datenum), ``position``, ``moved`` (positions
    corrected), ``knots`` (winds converted), ``sonde``; columns: file units, NaN
    missing.
    """
    with open(path, "rb") as handle:
        data = handle.read()
    out, bad, at = [], 0, data.find(b"BUFR")
    while at >= 0:
        size = int.from_bytes(data[at + 4:at + 7], "big")
        message = data[at:at + size]
        if not message.endswith(b"7777"):
            at = data.find(b"BUFR", at + 4)
            continue
        at = data.find(b"BUFR", at + size)
        if size < 18 * min_levels:  # (a level is at least 19 bytes)
            continue
        try:
            report = _read_report(message, accept, min_levels)
        except (ValueError, KeyError, IndexError):
            bad += 1
            continue
        if report is not None:
            out.append(report)
    return out, bad


def _read_report(message, accept, min_levels):
    """(head, columns) of one BUFR message, or None if it is not wanted."""
    one = message[8:]
    edition, length = message[7], int.from_bytes(one[:3], "big")
    rest = one[length:]
    if one[7 if edition < 4 else 9] & 128:  # (optional section)
        rest = rest[int.from_bytes(rest[:3], "big"):]
    length = int.from_bytes(rest[:3], "big")
    three, four = rest[:length], rest[length:]
    if int.from_bytes(three[4:6], "big") != 1 or three[6] & 64:
        raise ValueError("not a single uncompressed report")
    codes = [int.from_bytes(three[k:k + 2], "big") for k in range(7, length - 1, 2)]
    keys = [f"{c >> 14}{(c >> 8) & 63:02d}{c & 255:03d}" for c in codes if c]
    bits = np.unpackbits(np.frombuffer(
        four[4:int.from_bytes(four[:3], "big")], np.uint8))
    at, values, levels, head = 0, [], None, None
    for step in _layout(tuple(keys)):
        if isinstance(step[0], str):  # (one element)
            key, kind, scale, reference, width = step
            piece = bits[at:at + width]
            at += width
            values.append((key, np.packbits(piece).tobytes() if kind == "text" else
                           _numbers(piece[None, :], scale, reference, width)[0]))
            continue
        width, body = step  # (replicated elements)
        count = int(_integers(bits[None, at:at + width])[0])
        at += width
        row = sum(element[4] for element in body)
        block = bits[at:at + count * row]
        if block.size < count * row:
            raise ValueError("report shorter than its contents")
        at += count * row
        if levels is None and any(element[0] == _LEVEL["T"] for element in body):
            if count < min_levels:
                return None
            head = _head(values, keys)
            if head is None or (accept is not None and not accept(head)):
                return None
            levels, column = {}, 0
            for key, _, scale, reference, size in body:
                piece = block.reshape(count, row)[:, column:column + size]
                levels[key] = _numbers(piece, scale, reference, size)
                column += size
        elif count and levels is None:
            values.append((body[0][0], np.nan))
    if not 0 <= bits.size - at < 16:
        raise ValueError("report does not use exactly its bits")
    if levels is None:
        return None
    col = _clean({name: levels[key] for name, key in _LEVEL.items()})
    if col is None or col["time"].size < min_levels:
        return None
    listed = (np.nan, np.nan)  # (the station list's position, added by ECMWF)
    if keys[-3:] == ["005001", "006001", "007001"]:
        listed = tuple(value for _, value in values[-3:-1])
    _correct(head, col, listed)
    return head, col


def _correct(head, col, listed):
    """Correct launch position, displacements and wind units in place (see above)."""
    first = np.array([np.median(d[np.isfinite(d)][:30]) if np.isfinite(d).any() else 0.0
                      for d in (col["dLat"], col["dLon"])])
    if np.abs(first).max() > 0.3:
        launch = np.array(head["position"])
        whole = not np.abs(first - launch).max() > 0.3  # (positions, or no launch's)
        head["position"] = tuple(first if whole else launch + first)
        head["moved"] = True
        col["dLat"], col["dLon"] = col["dLat"] - first[0], col["dLon"] - first[1]
    # (further than 200 m/s could carry it: e.g. the first levels at Marambio)
    far = (np.hypot(col["dLat"], col["dLon"] * np.cos(np.deg2rad(head["position"][0])))
           * 111195 > 200 * (np.abs(col["time"]) + 30))
    col["dLat"], col["dLon"] = (np.where(far, np.nan, col[k]) for k in ("dLat", "dLon"))
    if np.all(np.isfinite(listed)):
        apart = (abs(listed[0] - head["position"][0]),
                 abs((listed[1] - head["position"][1] + 180) % 360 - 180))
        if not max(apart) <= 0.3:  # (or no position in the report)
            head["position"], head["moved"] = listed, True
    ratio = _drift_over_wind(head, col)
    if ratio.real < -0.5:
        col["dLat"], col["dLon"], head["moved"] = -col["dLat"], -col["dLon"], True
        ratio = -ratio
    if 0.4 < ratio.real < 0.65:
        col["FF"], head["knots"] = col["FF"] * KNOT, True


def _drift_over_wind(head, col):
    """Drift velocity over wind as complex numbers (east + i north), median over 60 s
    pieces with wind above 4: about 1; -1 reversed, 0.51 for winds in knots; NaN if
    unknown or not consistent through the ascent.
    """
    angle = np.deg2rad(col["DD"])
    wind = -col["FF"] * (np.sin(angle) + 1j * np.cos(angle))
    place = (col["dLon"] * np.cos(np.deg2rad(head["position"][0])) + 1j * col["dLat"])
    good = np.isfinite(wind) & np.isfinite(place)
    if good.sum() < 100:
        return complex(np.nan)
    time, wind = col["time"][good], wind[good]
    place = place[good] * np.deg2rad(1) * 6371e3
    run = np.concatenate([[0], np.cumsum((wind[1:] + wind[:-1]) / 2 * np.diff(time))])
    edge = np.arange(time[0], time[-1], 60.0)
    wind, drift = (np.diff(np.interp(edge, time, x)) / 60 for x in (run, place))
    strong = np.abs(wind) > 4
    if strong.sum() < 5:
        return complex(np.nan)
    ratio = drift[strong] / wind[strong]
    middle = complex(np.median(ratio.real), np.median(ratio.imag))
    steady = abs(middle.imag) < 0.1 and np.median(np.abs(ratio - middle)) < 0.1
    return middle if steady else complex(np.nan)


def _head(values, keys):
    """Launch information from the elements before the levels; None without a
    launch time or station.
    """
    first = {}
    for key, value in values:
        first.setdefault(key, value)
    when = [first.get(key, np.nan) for key in _LAUNCH]
    if not np.all(np.isfinite(when[:5])):
        return None
    launch = datenum(*(int(x) for x in when[:5]))
    launch += (when[5] if np.isfinite(when[5]) else 0) / 86400
    block, number = first.get("001001", np.nan), first.get("001002", np.nan)
    if np.isfinite(block + number):
        name = f"{int(block):02d}{int(number):03d}"
    else:  # (ships: call sign)
        name = first.get("001011", b"").decode("latin-1")
        name = re.sub(r"[^A-Za-z0-9]", "", name)
        if not name:
            return None
    sonde = first.get("002011", np.nan)
    return {"id": name, "launch": launch, "moved": False, "knots": False,
            "position": (first.get("005001", np.nan), first.get("006001", np.nan)),
            "sonde": f"WMO radiosonde type {int(sonde)}" if np.isfinite(sonde) else ""}


def _clean(col):
    """Levels in time order up to the highest, one per time (the most complete);
    None if there is no height. Levels of pressure 0 are dropped (an all-zero first
    row at some US stations).
    """
    gaps = sum(np.isnan(col[name]).astype(int) for name in ("Z", "T", "FF", "DD", "P"))
    order = np.lexsort((gaps, col["time"]))
    order = order[np.isfinite(col["time"][order]) & ~(col["P"][order] <= 0)]
    _, first = np.unique(col["time"][order], return_index=True)
    col = {name: value[order[first]] for name, value in col.items()}
    if col["time"].size == 0 or np.all(np.isnan(col["Z"])):
        return None
    if not np.any(col["DD"] > 0):
        col["DD"] = np.full(col["DD"].shape, np.nan)
    last = int(np.nanargmax(col["Z"])) + 1
    col = {name: value[:last] for name, value in col.items()}
    if np.all(np.isnan(col["dLat"]) | np.isnan(col["dLon"])):  # (none given)
        col["dLat"], col["dLon"] = np.zeros(last), np.zeros(last)
    return col


def _ascents(reports):
    """Lists of the reports of each ascent: same station, launches within 10 min."""
    out = []
    for _, found in sorted(reports.items()):
        found.sort(key=lambda r: r[0]["launch"])
        group = [found[0]]
        for report in found[1:]:
            if (report[0]["launch"] - group[0][0]["launch"]) * 1440 < 10:
                group.append(report)
            else:
                out.append(group)
                group = [report]
        out.append(group)
    return sorted(out, key=lambda g: (g[0][0]["launch"], g[0][0]["id"]))


def list_stations(inst_info):
    """One row per station in the 00 and 12 UTC files of the first day of each month
    below inst_info["path"]: id, latitude, longitude and the first and last of those
    days with a high-resolution report. (Every file would take hours.)
    """
    rows = {}
    for when, path in _files(inst_info):
        day = datenum_to_datetime(when)
        if str(day)[8:13] not in ("01T00", "01T12"):
            continue
        for head, _ in read_file(path)[0]:
            row = rows.setdefault(head["id"], {
                "station_id": head["id"], "name": head["id"], "first_day": day})
            row["latitude"], row["longitude"] = head["position"]
            row["last_day"] = day
    table = pd.DataFrame(sorted(rows.values(), key=lambda r: r["station_id"]),
                         columns=["station_id", "name", "latitude", "longitude",
                                  "first_day", "last_day"])
    for column in ("first_day", "last_day"):
        table[column] = pd.to_datetime(table[column]).dt.normalize()
    return table


# supporting functions


@functools.cache
def _tables():
    """WMO elements {descriptor: (kind, scale, reference, bits)} and sequences."""
    elements, sequences = {}, {}
    text = Path(__file__).with_name("bufr_sonde_tables.txt").read_text("utf-8")
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        key, *rest = line.split()
        if rest[0] == "=":
            sequences[key] = rest[1:]
        else:
            elements[key] = (rest[0], *(int(x) for x in rest[1:]))
    return elements, sequences


@functools.lru_cache(maxsize=256)
def _layout(keys):
    """What a report holds, in order: elements (descriptor, kind, scale, reference,
    bits), and for each delayed replication (bits of the count, its elements).
    """
    elements, sequences = _tables()
    change = {"201": 0, "202": 0, "207": 0}

    def element(key):
        kind, scale, reference, bits = elements[key]
        if kind == "number":
            more = change["207"]
            bits += change["201"] + ((10 * more + 2) // 3 if more else 0)
            scale, reference = scale + change["202"] + more, reference * 10**more
        return key, kind, scale, reference, bits

    def walk(keys):
        out, k = [], 0
        while k < len(keys):
            key = keys[k]
            k += 1
            if key[0] == "0":
                out.append(element(key))
            elif key[0] == "3":
                out.extend(walk(sequences[key]))
            elif key[0] == "1":
                span, times = int(key[1:3]), int(key[3:])
                if times:
                    out.extend(walk(list(keys[k:k + span]) * times))
                else:
                    count = elements[keys[k]][3]
                    k += 1
                    body = walk(keys[k:k + span])
                    if any(not isinstance(step[0], str) for step in body):
                        raise ValueError("nested replication is not supported")
                    out.append((count, body))
                k += span
            elif key[:3] in ("201", "202"):
                change[key[:3]] = int(key[3:]) - 128 if int(key[3:]) else 0
            elif key[:3] == "207":
                change["207"] = int(key[3:])
            elif key[:3] == "205":
                out.append((key, "text", 0, 0, 8 * int(key[3:])))
            else:
                raise ValueError(f"BUFR operator {key} is not supported")
        return out

    return walk(list(keys))


def _integers(bits):
    """Unsigned integers from rows of bits."""
    return bits @ (1 << np.arange(bits.shape[1], dtype=np.int64)[::-1])


def _numbers(bits, scale, reference, width):
    """Values from rows of bits; all bits set is missing (NaN)."""
    if bits.shape[1] < width:
        raise ValueError("report shorter than its contents")
    raw = _integers(bits)
    value = (raw + reference) / 10.0**scale
    if width > 1:
        value[raw == 2**width - 1] = np.nan
    return value


def _files(inst_info, start=None, end=None):
    """(datenum of the file's hour, path), in order; with start and end, only those
    within 12 hours, searching only the folders YYYY/MM if they exist.
    """
    root = inst_info["path"]
    folders = [root]
    if start is not None:
        first, last = (np.datetime64(str(datenum_to_datetime(t))[:7])
                       for t in (start - 0.5, end + 0.5))
        months = np.arange(first, last + np.timedelta64(1, "M"))
        folders = [f for f in (os.path.join(root, *str(m).split("-")) for m in months)
                   if os.path.isdir(f)] or [root]
    out = []
    for folder in folders:
        for path in find_in(inst_info, "*0001??????????.*", root=folder):
            found = _NAME.fullmatch(os.path.basename(path))
            if not found or path.endswith(".part"):
                continue
            when = datenum(*(int(x) for x in found.groups()))
            if start is None or start - 0.5 <= when <= end + 0.5:
                out.append((when, path))
    return sorted(out)
