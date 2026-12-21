"""SondeHub radiosondes: ``fetch_sondehub`` downloads flights from the SondeHub
archive (https://sondehub.org, data CC BY-SA 2.0) into a local folder, and the
trajectory reader ("SondeHub") reads that folder. PRELIMINARY: not reviewed.

SondeHub collects telemetry decoded by amateur receivers (radiosonde_auto_rx and
others) from operational and other launches, from 2018. Fetching reads the public
archive (``ARCHIVE``, an S3 bucket: ``date/YYYY/MM/DD/<serial>.json`` summaries,
``serial/<serial>.json.gz`` whole flights) over HTTPS; reading never goes online.

- the archive keeps every receiver's copy of every frame (9-60 copies per frame
  in flights of 20 Dec 2026; copies agree to 0.1 K, but some decoders leave out
  temperature, humidity or pressure): one copy per frame is kept, the one with
  most of temp, humidity and pressure, then radiosonde_auto_rx's, then by
  receiver callsign. ``n_copies`` counts them.
- one file per flight ``YYYY/YYYYMMDD_<serial>.nc`` (date of the first frame),
  every frame kept, descent included; the reader drops the frames before the
  sonde starts rising (``vel_v`` under 1 m/s at the start: on the ground) and
  after its highest point.
- ``alt`` is GPS height, above the WGS84 ellipsoid or mean sea level (receivers
  seldom say which, ``ref_position``); the reader converts it to geopotential with
  H = r0 z / (r0 + z), r0 = 6356.766 km (U.S. Standard Atmosphere 1976 eq. 19).
- wind is the sonde's GPS velocity: ``vel_h`` and ``heading`` (direction of
  travel, degrees true), at 1 s; not smoothed (pendulum motion stays).
- pressure is in the frames only for sondes with a pressure sensor (e.g.
  RS41-SGP), else NaN. SondeHub calls the sensor data uncalibrated: decoded by
  amateur software, not the manufacturer's processing (no radiation correction,
  UNVERIFIED).
- the lowest part of an ascent can be missing (no receiver near the launch site).
- stations are SondeHub ``launch_site`` ids (WMO numbers for operational sites,
  e.g. 03808 Camborne); flights with no launch site match only by region.

Output: ``Lat``, ``Lon``, ``Time`` (datenum), ``Alt`` (km, geopotential),
``Pres`` (hPa), ``Temp`` (K), ``U``, ``V`` (m s-1); extras ``RH`` (%), ``vel_v``
(m s-1), ``sats``, ``n_copies``, ``GPS_HEIGHT`` (m).
"""

import gzip
import http.client
import json
import os
import time
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

import netCDF4
import numpy as np

from atmosgw.curate.atmosphere import EARTH_RADIUS
from atmosgw.curate.matlab_time import datenum, datenum_to_datetime
from atmosgw.curate.obs._common import find_in, note, note_sources, record
from atmosgw.curate.obs._traj_dwd_sondes import _station_filter

KELVIN = 273.15
MIN_SAMPLES = 10
RISING = 1.0  # m s-1: vel_v from which the sonde is taken as launched
# a serial's frames more than this apart are different flights (reused serials)
SAME_FLIGHT_HOURS = 12
# fetch also takes flights first heard this long before time_range (on the ground)
EARLY_HOURS = 3
# reader extras -> file variables
EXTRAS = {"RH": "humidity", "vel_v": "vel_v", "sats": "sats", "n_copies": "n_copies",
          "GPS_HEIGHT": "alt"}
# per-frame fields kept (all float; NaN where a frame has none)
_FIELDS = ("lat", "lon", "alt", "temp", "humidity", "pressure", "vel_h", "vel_v",
           "heading", "sats")
_SENSORS = ("temp", "humidity", "pressure")
_TEXT = ("serial", "type", "subtype", "manufacturer", "launch_site")
# the public archive (S3 bucket sondehub-history), and how it is read
ARCHIVE = "https://history.sondehub.org"
TIMEOUT_S = 60
RETRIES = 3
THREADS = 8
_EPOCH = datenum(1970, 1, 1)


def fetch_sondehub(time_range, *, stations=None, lat_range=(-90, 90),
                   lon_range=(-180, 180), file_path=None, overwrite=False,
                   verbose=False):
    """Download SondeHub radiosonde flights for ``load_trajectories(...,
    "SondeHub")``.

    Flights whose first received frame is in ``time_range`` (one day, or
    (start, end), as for ``load_trajectories``; also up to 3 h before, as a sonde
    can be heard on the ground before launch) and that were launched at one of
    ``stations`` (SondeHub launch-site ids, e.g. 3808 or "03808"; None: any) and
    first heard inside ``lat_range``, ``lon_range``. Each flight is saved, one
    copy of each frame, to ``YYYY/YYYYMMDD_<serial>.nc`` under ``file_path``
    (default: the SondeHub data folder, created if missing); flights already
    there are skipped unless ``overwrite``. The archive can lag by up to a day.
    Every flight of each day is listed (about 700 small files, 20-30 s a day).

    Returns the list of files written.

    >>> gw.fetch_sondehub("2026-12-20", stations="03808")  # doctest: +SKIP
    """
    from atmosgw.curate.obs._common import (
        check_lon_range,
        expand_time_range,
        to_datenums,
    )
    from atmosgw.curate.paths import dataset_dir
    from atmosgw.curate.profiles import in_box

    (start, end), _ = expand_time_range(to_datenums(time_range), "fuzzy")
    lat_range = tuple(sorted(float(x) for x in lat_range))
    lon_range = check_lon_range(lon_range)
    root = str(file_path) if file_path is not None else str(
        dataset_dir("SondeHub", "raw", must_exist=False))
    os.makedirs(root, exist_ok=True)
    # summaries (first, highest and last frames) of every flight of each day
    # (date/: the launchsites/ index misses flights); a flight can be listed under
    # two days, and a serial can be reused (other flights months apart: split at
    # gaps of SAME_FLIGHT_HOURS)
    keys = []
    first_day = int(np.floor(start - EARLY_HOURS / 24))
    for day in range(first_day, int(np.floor(end)) + 1):
        stamp = datenum_to_datetime(day).astype("datetime64[D]").item()
        if verbose:
            print(f"----> Listing SondeHub flights of {stamp}")
        keys += list_keys(f"date/{stamp:%Y/%m/%d}/")
    summaries = {}
    with ThreadPoolExecutor(THREADS) as pool:
        for found in pool.map(get_json, keys):
            for frame in found if isinstance(found, list) else [found]:
                serial = frame.get("serial")
                if serial is None or "datetime" not in frame:
                    continue
                summaries.setdefault(serial, []).append(
                    dict(frame, _time=_datenum(frame["datetime"])))
    wanted = _station_filter(stations)
    written = []
    for serial, found in sorted(summaries.items()):
        for use in _split(found, lambda f: f["_time"]):
            first = use[0]
            if not start - EARLY_HOURS / 24 <= first["_time"] <= end:
                continue
            counts = Counter(str(f["launch_site"]) for f in use
                             if f.get("launch_site") is not None)
            site = counts.most_common(1)[0][0] if counts else None
            if wanted is not None and _site_id(site) not in wanted:
                continue
            if not in_box(np.array([first.get("lat", np.nan)], dtype=float),
                          np.array([first.get("lon", np.nan)], dtype=float),
                          lat_range, lon_range)[0]:
                continue
            stamp = datenum_to_datetime(first["_time"]).astype(
                "datetime64[D]").item()
            path = os.path.join(root, f"{stamp:%Y}",
                                f"{stamp:%Y%m%d}_{_safe(serial)}.nc")
            if os.path.exists(path) and not overwrite:
                continue
            if verbose:
                print(f"----> Fetching SondeHub flight {serial}")
            flight = deduplicate(get_json(f"serial/{quote(serial)}.json.gz"),
                                 near=first["_time"])
            if flight is None:
                continue
            os.makedirs(os.path.dirname(path), exist_ok=True)
            write_flight(path, flight)
            written.append(path)
    return written


def list_keys(prefix):
    """Keys of the archive below prefix (S3 ListObjectsV2, every page)."""
    keys, token = [], None
    while True:
        query = {"list-type": "2", "prefix": prefix}
        if token:
            query["continuation-token"] = token
        root = ET.fromstring(_get(f"{ARCHIVE}/?{urlencode(query)}"))
        space = {"s3": root.tag.split("}")[0].strip("{")} if "}" in root.tag else {}
        tag = (lambda n: f"s3:{n}") if space else (lambda n: n)
        keys += [c.findtext(tag("Key"), namespaces=space)
                 for c in root.findall(tag("Contents"), space)]
        token = root.findtext(tag("NextContinuationToken"), namespaces=space)
        if root.findtext(tag("IsTruncated"), namespaces=space) != "true" or not token:
            return keys


def get_json(key):
    """One archive file (gzipped or not) as JSON."""
    body = _get(f"{ARCHIVE}/{key}")
    if body[:2] == b"\x1f\x8b":
        body = gzip.decompress(body)
    return json.loads(body)


def _get(url):
    """The body at url, with a timeout, retried RETRIES times."""
    for attempt in range(RETRIES + 1):
        try:
            with urlopen(Request(url, headers={"User-Agent": "atmosgw-curate"}),
                         timeout=TIMEOUT_S) as response:
                return response.read()
        except (OSError, http.client.HTTPException) as error:
            if getattr(error, "code", None) == 404 or attempt == RETRIES:
                raise OSError(f"SondeHub download failed: {url} ({error})") from error
            time.sleep(2 ** attempt)


def _split(items, time_of):
    """items in time order, split where SAME_FLIGHT_HOURS pass with none."""
    items = sorted(items, key=time_of)
    out = []
    for item in items:
        if out and time_of(item) - time_of(out[-1][-1]) <= SAME_FLIGHT_HOURS / 24:
            out[-1].append(item)
        else:
            out.append([item])
    return out


def deduplicate(frames, near=None):
    """One copy per frame number, in time order: dict of arrays (``_FIELDS``,
    ``time`` datenum, ``n_copies``) and text (``_TEXT``, ``ref_position``); None
    if under MIN_SAMPLES frames. A reused serial's frames are split into flights
    at gaps of SAME_FLIGHT_HOURS: the one starting nearest ``near`` (datenum;
    None: the last) is kept.
    """
    frames = [dict(f, _time=_datenum(f["datetime"])) for f in frames
              if f.get("frame") is not None and f.get("datetime") is not None]
    if not frames:
        return None
    uses = _split(frames, lambda f: f["_time"])
    frames = (uses[-1] if near is None else
              min(uses, key=lambda u: abs(u[0]["_time"] - near)))
    best, copies = {}, Counter()
    for frame in frames:
        key = frame["frame"]
        copies[key] += 1
        # (most sensor fields; ties: radiosonde_auto_rx, then by receiver, so
        # that the choice does not depend on the order of the archive's file)
        score = (sum(frame.get(name) is not None for name in _SENSORS),
                 frame.get("software_name") == "radiosonde_auto_rx",
                 _negated(str(frame.get("uploader_callsign", ""))))
        if key not in best or score > best[key][0]:
            best[key] = (score, frame)
    if len(best) < MIN_SAMPLES:
        return None
    kept = [frame for _, frame in best.values()]
    times = np.array([f["_time"] for f in kept])
    order = np.argsort(times, kind="stable")
    kept = [kept[k] for k in order]
    out = {"time": times[order],
           "n_copies": np.array([copies[f["frame"]] for f in kept], dtype=float)}
    for name in _FIELDS:
        out[name] = np.array([np.nan if f.get(name) is None else float(f[name])
                              for f in kept])
    for name in _TEXT:
        values = Counter(str(f[name]) for f in kept if f.get(name) is not None)
        out[name] = values.most_common(1)[0][0] if values else ""
    refs = Counter(str(f["ref_position"]) for f in kept if f.get("ref_position"))
    out["ref_position"] = (", ".join(sorted(refs)) if refs else "not stated")
    return out


def write_flight(path, flight):
    """Save one flight (``deduplicate``'s dict) as netCDF."""
    tmp = path + ".part"
    with netCDF4.Dataset(tmp, "w") as nc:
        nc.createDimension("frame", flight["time"].size)
        time = nc.createVariable("time", "f8", ("frame",), zlib=True)
        time.units = "seconds since 1970-01-01 00:00:00"
        time[:] = np.round((flight["time"] - _EPOCH) * 86400, 3)
        units = {"lat": "degrees_north", "lon": "degrees_east", "alt": "m",
                 "temp": "degC", "humidity": "%", "pressure": "hPa",
                 "vel_h": "m s-1", "vel_v": "m s-1", "heading": "degrees",
                 "sats": "1", "n_copies": "1"}
        for name, unit in units.items():
            var = nc.createVariable(name, "f8", ("frame",), zlib=True,
                                    fill_value=np.nan)
            var.units = unit
            var[:] = flight[name]
        for name in (*_TEXT, "ref_position"):
            setattr(nc, name, flight[name])
        nc.source = (f"SondeHub archive {ARCHIVE}, serial/{flight['serial']}"
                     ".json.gz; one copy per frame")
        nc.license = "CC BY-SA 2.0 (SondeHub)"
        nc.fetched = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    os.replace(tmp, path)


def load(settings, inst_info):
    """Flights launched in settings["time_range"] (datenums) from the fetched
    files. Returns (flights, file_list); flight dicts: see trajectory.py.
    """
    note_sources(inst_info, {"Lat": "lat", "Lon": "lon", "Time": "time (datetime)",
                             "Alt": "alt", "Pres": "pressure", "Temp": "temp",
                             "U": "vel_h, heading", "V": "vel_h, heading"})
    note(inst_info, "Alt",
         "GPS height (datum often not stated) to geopotential, / 1000")
    note(inst_info, "Temp", "temp (degrees C, decoded by receivers) + 273.15")
    note(inst_info, "U", "GPS velocity: vel_h sin(heading), 1 s, not smoothed")
    note(inst_info, "V", "GPS velocity: vel_h cos(heading), 1 s, not smoothed")
    for name in settings["additional_vars"]:
        if name not in EXTRAS:
            raise KeyError(f"Variable {name} not found in the SondeHub files "
                           f"(available: {', '.join(EXTRAS)})")
    start, end = settings["time_range"]
    wanted = _station_filter(settings.get("stations"))
    first_day, last_day = (int(np.floor(t)) for t in (start - 1, end))
    flights, file_list = [], []
    for path in sorted(find_in(inst_info, "*_*.nc")):
        name = os.path.basename(path)
        try:
            day = datenum(int(name[:4]), int(name[4:6]), int(name[6:8]))
        except ValueError:
            continue
        if not first_day <= day <= last_day:
            continue
        col = read_flight(path)
        if col is None or not start <= col["Time"][0] <= end:
            continue
        if wanted is not None and _site_id(col["launch_site"]) not in wanted:
            continue
        if settings["verbose"]:
            print(f"----> Loading SondeHub radiosondes: {name}")
        file_list.append(name)
        site = col["launch_site"] or "unknown"
        angle = np.deg2rad(col["heading"])
        launch = str(datenum_to_datetime(col["Time"][0], "ms"))[:19]
        flights.append({
            "Lat": col["lat"], "Lon": col["lon"], "Time": col["Time"],
            "Alt": geopotential(col["alt"] / 1000), "Pres": col["pressure"],
            "Temp": col["temp"] + KELVIN,
            "U": col["vel_h"] * np.sin(angle), "V": col["vel_h"] * np.cos(angle),
            **{n: col[EXTRAS[n]] for n in settings["additional_vars"]},
            "flight_id": f"{site}-{launch}",
            "platform_id": site, "platform_name": site,
            "platform_type": f"{col['subtype'] or col['type']} {col['serial']}",
            "start_time": col["Time"][0], "source_file": len(file_list)})
    order = np.argsort([f["start_time"] for f in flights], kind="stable")
    flights = [flights[k] for k in order]
    if not flights:
        record(inst_info)["files_not_found"].append(
            f"SondeHub flights for {str(datenum_to_datetime(start))[:10]} to "
            f"{str(datenum_to_datetime(end))[:10]} (download them first with "
            "fetch_sondehub)")
    return flights, file_list


def read_flight(path):
    """The ascent of one fetched flight: arrays (file names, ``Time`` datenum) and
    text attributes; None if under MIN_SAMPLES frames.
    """
    with netCDF4.Dataset(path) as nc:
        nc.set_auto_mask(False)
        col = {name: np.asarray(nc[name][:], dtype=float)
               for name in nc.variables}
        text = {name: str(getattr(nc, name, "")) for name in _TEXT}
    col["Time"] = _EPOCH + col.pop("time") / 86400
    good = np.isfinite(col["Time"]) & np.isfinite(col["alt"])
    col = {name: value[good] for name, value in col.items()}
    if col["Time"].size < MIN_SAMPLES:
        return None
    # launch: the first frame from which the sonde is rising (frames on the
    # ground before it are dropped); end: the highest point
    rising = np.flatnonzero(col["vel_v"] >= RISING)
    first = int(rising[0]) if rising.size else 0
    top = first + int(np.argmax(col["alt"][first:]))
    col = {name: value[first:top + 1] for name, value in col.items()}
    if col["Time"].size < MIN_SAMPLES:
        return None
    return {**col, **text}


def geopotential(altitude):
    """Geometric altitude (km) to geopotential height (km'), [C-R1] eq. 19."""
    return EARTH_RADIUS * altitude / (EARTH_RADIUS + altitude)


def _site_id(site):
    """A launch-site id as ``_station_filter`` writes station ids."""
    text = "" if site is None else str(site).strip()
    return f"{int(text):05d}" if text.isdigit() else text.lower()


def _datenum(text):
    """ISO time (``...Z``, any fraction) to datenum."""
    stamp = np.datetime64(str(text).rstrip("Z")[:26], "us")
    return _EPOCH + stamp.astype(np.int64) / 86400e6


def _negated(text):
    """A key that sorts text in reverse (the first callsign scores highest)."""
    return tuple(-ord(c) for c in text) + (1,)


def _safe(serial):
    """A serial number as a file-name part."""
    return "".join(c if c.isalnum() or c in "-." else "_" for c in str(serial))
