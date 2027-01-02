"""Trajectory reader for DWD high-resolution radiosondes ("Sekundenwerte aero",
CDC open data, CC BY: credit DWD). Files (docs/instruments.md):
``produkt_sec_aero_*_<station>.txt`` (``;``-separated, one row per sample,
-999 missing, sorted by reference time) with ``Metadaten_Sekunde_Aero_*``
(launch times, sonde type) and ``Metadaten_Geographie_*`` (station position)
beside it. A product file may instead be left inside its download,
``sekundenwerte_aero_<station>_<from>_<to>_hist.zip``, in the same folder: it
is then read from the zip (whole, into memory), with the same result.

No field description is published; meanings inferred from the files:

- sample time = ``AE_Start`` + ``MESSZEITPUNKT`` (s since launch), UTC
  (ERA5 wind check); where ``AE_Start`` is invalid or missing the reference
  time ``BEZUGSDATUM_SYNOP`` is used (recorded).
- ``AE_GPM`` is geopotential height (exactly 32768: a fill value -> NaN);
  ``AE_DD`` the direction the wind blows
  from, clockwise from north.
- positions are the sonde's; where absent (early years) the station position
  for that date is used (recorded). Exactly 0.00 is a fill value -> NaN.

Output: ``Lat``, ``Lon``, ``Time`` (datenum), ``Alt`` = AE_GPM / 1000 (km,
geopotential), ``Pres`` = AE_P (hPa), ``Temp`` = AE_TT + 273.15, ``U``,
``V`` (m s-1, u = -FF sin DD, v = -FF cos DD); extras by file name
(``AE_RF``, ``AE_TD``, ``AE_FF``, ``AE_DD``, ``QN_1``, ``MESSZEITPUNKT``).
"""

import io
import math
import os
import re
import zipfile

import numpy as np
import pandas as pd

from atmosgw.curate.matlab_time import datenum, datenum_to_datetime
from atmosgw.curate.obs._common import find_in, note, note_sources, record

KELVIN = 273.15
MISSING = -999.0
COLUMNS = ("STATIONS_ID", "BEZUGSDATUM_SYNOP", "MESSZEITPUNKT", "QN_1", "AE_GB_POS",
           "AE_GL_POS", "AE_GPM", "AE_P", "AE_TT", "AE_RF", "AE_TD", "AE_FF", "AE_DD")
EXTRAS = ("AE_RF", "AE_TD", "AE_FF", "AE_DD", "QN_1", "MESSZEITPUNKT")
_PRODUCT = re.compile(r"produkt_sec_aero_(\d{8})_(\d{8})_(\d{5})\.txt$")
_ZIP = re.compile(r"sekundenwerte_aero_(\d{5})_(\d{8})_(\d{8})_hist\.zip$")
_IN_ZIP = "::"  # (a product read from a zip: "<zip path>::<product name>")
_ENCODING = "latin-1"  # (the metadata files use ISO 8859-1)


def load(settings, inst_info):
    """Flights launched in settings["time_range"] (datenums) at the requested
    stations. Returns (flights, file_list): one dict per flight with per-sample
    arrays (Lat, Lon, Time, Alt, Pres, Temp, U, V, extras) and per-flight values
    (flight_id, platform_id, platform_name, platform_type, start_time,
    reference_time, source_file); file_list: product file names read.
    """
    note_sources(inst_info, {"Lat": "AE_GB_POS", "Lon": "AE_GL_POS",
                             "Time": "AE_Start (metadata) + MESSZEITPUNKT",
                             "Alt": "AE_GPM", "Pres": "AE_P", "Temp": "AE_TT",
                             "U": "AE_FF, AE_DD", "V": "AE_FF, AE_DD"})
    note(inst_info, "Alt", "geopotential height (AE_GPM, gpm / 1000)")
    note(inst_info, "Temp", "AE_TT (degrees C) + 273.15")
    note(inst_info, "U", "-AE_FF sin(AE_DD): AE_DD is the direction the wind "
                         "blows from (inferred from the balloons' drift)")
    note(inst_info, "V", "-AE_FF cos(AE_DD)")
    start, end = settings["time_range"]
    # reference times read: a day either side (launch is before the reference)
    ref_lo = _ref_number(math.floor(start) - 1)
    ref_hi = _ref_number(math.floor(end) + 2) - 1
    first_day, last_day = (int(_ref_number(math.floor(t)) // 100)
                           for t in (start - 1, end + 1))
    wanted = _station_filter(settings.get("stations"))
    by_name = {}
    for path in _product_sources(inst_info):
        found = _PRODUCT.search(_name(path))
        begin, finish = int(found.group(1)), int(found.group(2))
        if finish < first_day or begin > last_day:
            continue
        by_name.setdefault(_name(path), []).append((found.group(3), begin, path))
    products = []
    for file_name, copies in sorted(by_name.items()):
        # the same file in several folders (e.g. 1995/ holds older, shorter
        # copies of 1993 files): the copy in the folder of its own year, else
        # the largest; recorded
        def rank(copy):
            in_year = os.path.basename(_folder(copy[2])) == str(copy[1])[:4]
            return (not in_year, -_size(copy[2]))
        chosen = sorted(copies, key=rank)[0]
        if len(copies) > 1:
            record(inst_info)["multiple_matches"].append(
                f"{file_name}: " + ", ".join(os.path.relpath(c[2], inst_info["path"])
                                             for c in copies)
                + f" -> used {os.path.relpath(chosen[2], inst_info['path'])}")
        products.append(chosen)
    products.sort()
    seen_flights = set()  # (station, reference time): each ascent once
    flights, file_list = [], []
    counts = {"filled_positions": 0, "no_launch_time": 0, "flights": 0}
    names_seen = {}
    for station, _, path in products:
        folder = _folder(path)
        geography = _read_geography(os.path.join(
            folder, f"Metadaten_Geographie_{station}.txt"))
        name = geography[0][3] if geography else ""
        names_seen[station] = name
        if wanted is not None and station not in wanted and name.lower() not in wanted:
            continue
        if settings["verbose"]:
            print(f"----> Loading DWD radiosondes: {station} {name} "
                  f"({_name(path)})")
        rows = read_rows(path, ref_lo, ref_hi)
        if rows.shape[0] == 0:
            continue
        launches = _read_launches(os.path.join(
            folder, f"Metadaten_Sekunde_Aero_{station}.txt"))
        refs = rows[:, 1].astype(np.int64)
        breaks = np.flatnonzero(np.diff(refs) != 0) + 1
        file_used = False
        for chunk in np.split(np.arange(refs.size), breaks):
            ref = int(refs[chunk[0]])
            if (station, ref) in seen_flights:  # (in two overlapping files)
                counts["repeated"] = counts.get("repeated", 0) + 1
                continue
            seen_flights.add((station, ref))
            launch, sonde = launches.get(ref, (None, ""))
            ref_time = _ref_datenum(ref)
            if launch is None:
                counts["no_launch_time"] += 1
                launch = ref_time
            if not start <= launch <= end:
                continue
            if not file_used:
                file_list.append(_name(path))
                file_used = True
            flight = _flight(rows[chunk], launch, settings)
            if np.all(np.isnan(flight["Lat"])) or np.all(np.isnan(flight["Lon"])):
                lat, lon = _station_position(geography, ref // 100)
                missing = np.isnan(flight["Lat"]) | np.isnan(flight["Lon"])
                flight["Lat"] = np.where(missing, lat, flight["Lat"])
                flight["Lon"] = np.where(missing, lon, flight["Lon"])
                counts["filled_positions"] += 1
            flight.update(
                flight_id=f"{station}-{str(datenum_to_datetime(launch))[:16]}",
                platform_id=station, platform_name=name, platform_type=sonde,
                start_time=launch, reference_time=ref_time,
                source_file=len(file_list))
            flights.append(flight)
            counts["flights"] += 1
    if wanted is not None:
        unknown = sorted(w for w in wanted if w not in names_seen
                         and w not in {n.lower() for n in names_seen.values()})
        if unknown and products:
            record(inst_info)["files_not_found"].extend(f"station {w}" for w in unknown)
    if not products:
        record(inst_info)["files_not_found"].append(
            f"produkt_sec_aero files for {str(datenum_to_datetime(start))[:10]} to "
            f"{str(datenum_to_datetime(end))[:10]}")
    position = (f"the sonde's position; the station's where the file gives none "
                f"({counts['filled_positions']} of {counts['flights']} flights)")
    note(inst_info, "Lat", position)
    note(inst_info, "Lon", position)
    note(inst_info, "Time", f"launch time (AE_Start) + MESSZEITPUNKT (s), UTC "
                            f"(checked against ERA5); reference time used as the "
                            f"launch time for {counts['no_launch_time']} flights "
                            f"without a valid AE_Start")
    if counts.get("repeated"):
        record(inst_info)["multiple_matches"].append(
            f"{counts['repeated']} ascent(s) in more than one file: read once")
    return flights, file_list


def read_rows(path, ref_lo, ref_hi):
    """Rows of one product file (or "<zip>::<name>") with reference time in
    [ref_lo, ref_hi] as float [rows x 13] (COLUMNS), -999 as NaN; blank lines
    skipped. The first row is found by bisection on byte offsets; if any line
    looked at (probes, rows scanned, last row) is out of order the whole file is
    read. Disorder only among unread rows is not detected.
    """
    probes = []  # (offset, reference) of each line looked at
    with _open(path) as handle:
        header = handle.readline()
        body = len(header)
        size = handle.seek(0, os.SEEK_END)
        handle.seek(body)
        lo, hi = body, size
        while hi - lo > 65536:  # (then scan forward from lo)
            mid = (lo + hi) // 2
            handle.seek(mid)
            handle.readline()  # (the rest of a partial line)
            at = handle.tell()
            line = handle.readline()
            if line.strip():
                probes.append((at, _ref_of(line)))
            if not line.strip() or _ref_of(line) >= ref_lo:
                hi = mid
            else:
                lo = mid
        handle.seek(lo)
        if lo > body:
            handle.readline()
        lines, previous, unsorted = [], None, False
        while True:
            at = handle.tell()
            line = handle.readline()
            if not line:
                break
            if not line.strip():
                continue
            ref = _ref_of(line)
            unsorted |= previous is not None and ref < previous  # (every row read)
            previous = ref
            if ref < ref_lo:
                continue
            if ref > ref_hi:
                probes.append((at, ref))
                break
            lines.append(line)
        last = _last_line(handle, body, size)
        if last is not None:
            probes.append(last)
    refs = [ref for _, ref in sorted(probes)]  # (in file order)
    unsorted |= any(b < a for a, b in zip(refs, refs[1:], strict=False))
    rows = _parse(lines)
    if unsorted:  # (not sorted)
        with _open(path) as handle:
            handle.readline()
            lines = [line for line in handle
                     if line.strip() and ref_lo <= _ref_of(line) <= ref_hi]
        rows = _parse(lines)
        order = np.argsort(rows[:, 1], kind="stable")
        rows = rows[order]
    return rows


def _product_sources(inst_info):
    """Product files below the dataset folder: each produkt_sec_aero_*.txt, and
    "<zip>::<product name>" for each download zip whose product is not beside it.
    """
    sources, texts = [], set()
    for path in find_in(inst_info, "produkt_sec_aero_*.txt"):
        if _PRODUCT.search(os.path.basename(path)) and os.path.isfile(path):
            sources.append(path)
            texts.add(os.path.normpath(path))
    for path in find_in(inst_info, "sekundenwerte_aero_*_hist.zip"):
        found = _ZIP.search(os.path.basename(path))
        if not found:
            continue
        station, begin, finish = found.groups()
        name = f"produkt_sec_aero_{begin}_{finish}_{station}.txt"
        if os.path.normpath(os.path.join(os.path.dirname(path), name)) not in texts:
            sources.append(path + _IN_ZIP + name)
    return sources


def _name(path):
    """The product file name of a product source."""
    return os.path.basename(path.split(_IN_ZIP)[-1])


def _folder(path):
    """The folder of a product source (the zip's folder for one in a zip)."""
    return os.path.dirname(path.split(_IN_ZIP)[0])


def _size(path):
    """Size of a product source, in bytes (uncompressed for one in a zip)."""
    if _IN_ZIP in path:
        archive, name = path.split(_IN_ZIP)
        with zipfile.ZipFile(archive) as z:
            return z.getinfo(name).file_size
    return os.path.getsize(path)


def _open(path):
    """A binary file object for a product source (one in a zip read into memory)."""
    path = os.fspath(path)
    if _IN_ZIP in path:
        archive, name = path.split(_IN_ZIP)
        with zipfile.ZipFile(archive) as z:
            return io.BytesIO(z.read(name))
    return open(path, "rb")


def _last_line(handle, body, size):
    """(offset, reference) of the file's last non-empty line, or None."""
    start = max(body, size - 65536)
    handle.seek(start)
    if start > body:
        handle.readline()  # (the rest of a partial line)
    last = None
    while True:
        at = handle.tell()
        line = handle.readline()
        if not line:
            return last
        if line.strip():
            last = (at, _ref_of(line))


def _flight(rows, launch, settings):
    """Per-sample arrays of one flight (rows of read_rows)."""
    col = {name: rows[:, k] for k, name in enumerate(COLUMNS)}
    speed, direction = col["AE_FF"], np.deg2rad(col["AE_DD"])
    # (exactly 0 is a second fill value for positions: German stations)
    lat = np.where(col["AE_GB_POS"] == 0, np.nan, col["AE_GB_POS"])
    lon = np.where(col["AE_GL_POS"] == 0, np.nan, col["AE_GL_POS"])
    # (exactly 32768 is a second fill value for height, e.g. just after launch)
    height = np.where(col["AE_GPM"] == 32768, np.nan, col["AE_GPM"])
    out = {
        "Lat": lat, "Lon": lon,
        "Time": launch + col["MESSZEITPUNKT"] / 86400.0,
        "Alt": height / 1000.0, "Pres": col["AE_P"],
        "Temp": col["AE_TT"] + KELVIN,
        "U": -speed * np.sin(direction), "V": -speed * np.cos(direction),
    }
    for name in settings["additional_vars"]:
        if name not in col:
            raise KeyError(f"Variable {name} not found in the DWD radiosonde files "
                           f"(available: {', '.join(EXTRAS)})")
        out[name] = col[name]
    return out


def _parse(lines):
    """Rows of ``;``-separated values (first 13 fields) as float, -999 as NaN."""
    if not lines:
        return np.empty((0, len(COLUMNS)))
    text = b"".join(lines).decode(_ENCODING)
    values = np.array([line.split(";")[:len(COLUMNS)] for line in text.splitlines()],
                      dtype=float)
    values[values == MISSING] = np.nan
    return values


def _ref_of(line):
    """The reference time (yyyymmddhh) of one product line, as an integer."""
    return int(line.split(b";", 2)[1])


def _ref_number(day):
    """yyyymmddhh (hour 00) of an integer datenum, as an integer."""
    return int(str(datenum_to_datetime(day))[:10].replace("-", "")) * 100


def _ref_datenum(ref):
    """Datenum of a reference time yyyymmddhh."""
    text = str(ref)
    return datenum(int(text[:4]), int(text[4:6]), int(text[6:8]), int(text[8:10]))


def _read_launches(path):
    """{reference time: (launch datenum or None, sonde type)}; {} without a file."""
    if not os.path.isfile(path):
        return {}
    table = pd.read_csv(path, sep=";", encoding=_ENCODING, dtype=str,
                        index_col=False, skipinitialspace=True)
    table.columns = [c.strip() for c in table.columns]
    out = {}
    for ref, start, sonde in zip(table["Bezugsdatum"], table["AE_Start"],
                                 table.get("Geraete_Name", [""] * len(table))):
        ref, start = str(ref).strip(), str(start).strip()
        if not ref.isdigit():
            continue
        launch = None
        if len(start) == 12 and start.isdigit():
            launch = datenum(int(start[:4]), int(start[4:6]), int(start[6:8]),
                             int(start[8:10]), int(start[10:12]))
        out[int(ref)] = (launch, "" if pd.isna(sonde) else str(sonde).strip())
    return out


def _read_geography(path):
    """[(from yyyymmdd, to yyyymmdd or 99999999, (lat, lon), name)]; [] without a
    file.
    """
    if not os.path.isfile(path):
        return []
    table = pd.read_csv(path, sep=";", encoding=_ENCODING, dtype=str,
                        index_col=False, skipinitialspace=True)
    table.columns = [c.strip() for c in table.columns]
    out = []
    for _, row in table.iterrows():
        begin = str(row.get("von_datum", "")).strip()
        finish = str(row.get("bis_datum", "")).strip()
        out.append((int(begin) if begin.isdigit() else 0,
                    int(finish) if finish.isdigit() else 99999999,
                    (float(row["Geogr.Breite"]), float(row["Geogr.Laenge"])),
                    str(row.get("Stationsname", "")).strip()))
    return out


def list_stations(inst_info):
    """One row per station found below inst_info["path"]: id, name, latitude,
    longitude (latest known position) and the first and last day its product
    files cover. Reads only file names and the geography metadata.
    """
    rows = {}
    for path in _product_sources(inst_info):
        found = _PRODUCT.search(_name(path))
        station, begin, finish = found.group(3), found.group(1), found.group(2)
        row = rows.setdefault(station, {"station_id": station, "name": "",
                                        "latitude": np.nan, "longitude": np.nan,
                                        "first_day": begin, "last_day": finish})
        row["first_day"] = min(row["first_day"], begin)
        row["last_day"] = max(row["last_day"], finish)
        if not row["name"]:
            geography = _read_geography(os.path.join(
                _folder(path), f"Metadaten_Geographie_{station}.txt"))
            if geography:
                latest = max(geography, key=lambda g: g[0])
                row["name"] = latest[3]
                row["latitude"], row["longitude"] = latest[2]
    table = pd.DataFrame(sorted(rows.values(), key=lambda r: r["station_id"]),
                         columns=["station_id", "name", "latitude", "longitude",
                                  "first_day", "last_day"])
    for column in ("first_day", "last_day"):
        table[column] = pd.to_datetime(table[column], format="%Y%m%d")
    return table


def _station_position(geography, day):
    """(lat, lon) of the station on day (yyyymmdd); NaN if not known."""
    for begin, finish, position, _ in geography:
        if begin <= day <= finish:
            return position
    return (np.nan, np.nan)


def _station_filter(stations):
    """Set of station ids (5 digits) and lower-case names, or None for all."""
    if stations is None:
        return None
    if isinstance(stations, (str, int)):
        stations = [stations]
    out = set()
    for station in stations:
        text = str(station).strip()
        out.add(f"{int(text):05d}" if text.isdigit() else text.lower())
    return out
