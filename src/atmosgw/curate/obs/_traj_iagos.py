"""Trajectory reader for IAGOS (incl. MOZAIC) Level 2 time series, one netCDF
file per flight, unzipped or inside zip archives (files and choice among
copies: docs/instruments.md). Flights are selected by departure time; only
files whose name time is within a day of the request are opened.

Old files (``.nc``, MOZAIC): ``<var>_val`` validity all -9999 (no screening),
no GPS altitude, package temperature ``air_temp_PM``, aircraft in ``title``.
New files (``.nc4``, L2 3.1.x): ``<var>_validity_flag`` (0 good, 2 limited,
3 erroneous, 4 not_validated, 7 missing), package temperature
``air_temp_P1``, aircraft in ``platform``. Fill: -9999 (new files' time: 0).

Output: ``Temp`` = package temperature where the flight has values not
flagged 3 or 7, else ``air_temp_AC`` (per flight, ``temperature_source``).
Package temperatures without a validity flag (MOZAIC files) are screened
against ``air_temp_AC``: samples more than ``PACKAGE_MAX_DIFF`` apart are
flagged; a flight more than 3 K off in the median, or with over 5 % of
samples flagged, uses ``air_temp_AC``;
``Alt`` = GPS altitude likewise, else barometric (``altitude_source``), NaN
where flagged 3 or 7 even with ``keep_outliers`` (a coordinate has no flag;
no per-sample fallback, which would change the datum); ``Pres`` =
``air_press_AC`` / 100 (hPa; <= 0 missing); ``U``, ``V`` = ``zon_wind_AC``,
``mer_wind_AC``. Flags 3 and 7 are ``instrument_flag``. Any other file
variable via ``additional_vars``. ``platform_id`` is the registration.
"""

import math
import os
import re
import zipfile

import netCDF4
import numpy as np

from atmosgw.curate.matlab_time import datenum
from atmosgw.curate.obs._common import note, note_sources, note_version, record
from atmosgw.curate.readers import list_tree

_NAME = re.compile(r"IAGOS_timeseries_(\d{14})(\d{2})(?:_L2_([\d.]+))?\.nc4?$")
_UNITS = re.compile(r"seconds since (\d{4})-(\d\d)-(\d\d)[ T](\d\d):(\d\d):(\d\d)")
_ISO = re.compile(r"(\d{4})-(\d\d)-(\d\d)T(\d\d):(\d\d):(\d\d)")
REMOVED_FLAGS = (3, 7)  # erroneous, missing_values (new files)
FILL = -9999.0
PACKAGE_TEMPS = ("air_temp_P1", "air_temp_PM")
# Unflagged (MOZAIC) package temperatures against air_temp_AC: a sample more
# than PACKAGE_MAX_DIFF (K) off is flagged; a flight whose median difference
# exceeds FLIGHT_MAX_MEDIAN (K), or with more than FLIGHT_MAX_FRACTION of its
# samples flagged, uses air_temp_AC. Checked on all 1,530 package flights of
# 2009 and 194 of 1995-2012: good flights differ by a median 0.3 K (99.9th
# percentile 3-4 K); failed packages (126 flights in 2009, also 2002 and 2011,
# e.g. D-AIGI from 2009-09-17 at 163-374 K) run 3 K to over 100 K off. The
# flight rule switches no good flight there.
PACKAGE_MAX_DIFF = 10.0
FLIGHT_MAX_MEDIAN = 3.0
FLIGHT_MAX_FRACTION = 0.05


def load(settings, inst_info):
    """Flights departing in settings["time_range"] (datenums). Returns (flights,
    file_list); flight dicts: see trajectory.py.
    """
    note_sources(inst_info, {"Lat": "lat", "Lon": "lon", "Time": "UTC_time",
                             "Alt": "gps_alt_AC, else baro_alt_AC",
                             "Pres": "air_press_AC", "Temp": "air_temp_P1/PM, else "
                             "air_temp_AC", "U": "zon_wind_AC", "V": "mer_wind_AC"})
    note(inst_info, "Pres", "air_press_AC (Pa) / 100")
    note(inst_info, "Temp", "IAGOS package temperature (air_temp_P1 or air_temp_PM) "
                            "where the flight has values not flagged 3 or 7, else "
                            "the aircraft's (air_temp_AC); per flight in "
                            "temperature_source. Package values with no validity "
                            f"flag (MOZAIC) more than {PACKAGE_MAX_DIFF:g} K from "
                            "air_temp_AC are flagged; a flight more than "
                            f"{FLIGHT_MAX_MEDIAN:g} K off in the median, or with "
                            f"over {FLIGHT_MAX_FRACTION:.0%} flagged, uses "
                            "air_temp_AC")
    note(inst_info, "Alt", "GPS altitude (geometric, gps_alt_AC) where the flight "
                           "has values not flagged 3 or 7, else barometric "
                           "altitude (baro_alt_AC, pressure altitude); per "
                           "flight in altitude_source; samples of the chosen "
                           "altitude flagged 3 or 7 are NaN")
    for key in ("Pres", "Temp", "U", "V"):
        note(inst_info, f"{key}Bad", "validity flag 3 (erroneous) or 7 (missing)")
    start, end = settings["time_range"]
    sources = _sources(inst_info["path"])
    # the files whose name time is within a day of the request; one copy of
    # each flight (same departure time and number, whatever the version),
    # ranked: the newest L2 version (from
    # the name); then the newest date stored in the file (date_modified, else
    # date_created; read only for copies tied on version); then unzipped
    # before zip; then search order. An unzipped copy chosen over zip copies
    # is silent; other choices are recorded (only for the flights looked at)
    copies = {}
    for order, (source, member, stamp, flight, version) in enumerate(sources):
        when = datenum(int(stamp[:4]), int(stamp[4:6]), int(stamp[6:8]),
                       int(stamp[8:10]), int(stamp[10:12]), int(stamp[12:14]))
        if math.floor(start) - 1 <= when <= end + 1:
            copies.setdefault(flight, []).append(
                dict(version=version, zip=source.endswith(".zip"), order=order,
                     when=when, source=source, member=member))
    flights, file_list = [], []
    archives = {}
    try:
        candidates = []
        for flight, entries in copies.items():
            newest = max(e["version"] for e in entries)
            if sum(e["version"] == newest for e in entries) > 1:
                for e in entries:
                    if e["version"] == newest:
                        e["date"] = _file_date(e["source"], e["member"], archives)
            # (versions newest first, "3.1.2" before "3.1"; none last)
            entries.sort(key=lambda e: (tuple(-v for v in e["version"]) + (1,),
                                        _negated(e.get("date", "")), e["zip"],
                                        e["order"]))
            chosen = entries[0]
            candidates.append((chosen["when"], chosen["source"], chosen["member"]))
            # (silent: one unzipped copy chosen over the archive's; that is how
            # the archive is meant to be used)
            backup_only = not chosen["zip"] and all(e["zip"] for e in entries[1:])
            if len(entries) > 1 and not backup_only:
                record(inst_info)["multiple_matches"].append(
                    f"flight {flight}: {len(entries)} copies -> used "
                    + "/".join(chosen["member"].replace(os.sep, "/").split("/")[-2:]))
        candidates.sort()
        if not sources:
            record(inst_info)["files_not_found"].append(
                "IAGOS_timeseries files (or a zip of them)")
        for k, (_, source, member) in enumerate(candidates, start=1):
            if settings["verbose"]:
                print(f"----> Loading IAGOS flight {k} of {len(candidates)}")
            name = os.path.basename(member)
            with _open(source, member, archives) as handle:
                flight = read_flight(handle, settings)
            if flight is None or not start <= flight["start_time"] <= end:
                continue
            file_list.append(name)
            note_version(inst_info, name, flight.pop("version"))
            flight["source_file"] = len(file_list)
            flights.append(flight)
    finally:
        for archive in archives.values():
            archive.close()
    return flights, file_list


def read_flight(handle, settings):
    """One flight's per-sample arrays and per-flight values from an open file
    (None if no times).
    """
    handle.set_auto_maskandscale(False)
    names = set(handle.variables)

    def get(name):
        if name not in names:
            return None
        return _values(handle[name])

    def bad(name):
        """True where the variable's validity flag is 3 or 7 (new files)."""
        flag = handle[f"{name}_validity_flag"][:] if f"{name}_validity_flag" in names \
            else None
        if flag is None:
            return np.zeros(n, dtype=bool)
        return np.isin(np.asarray(flag), REMOVED_FLAGS)

    seconds = _time_seconds(handle["UTC_time"])
    found = _UNITS.search(str(getattr(handle["UTC_time"], "units", "")))
    if not found or seconds.size == 0:
        return None
    base = datenum(*(int(g) for g in found.groups()))
    n = seconds.size
    time = base + seconds / 86400.0

    def usable(name):
        """True if the file has values of name not flagged 3 or 7."""
        value = get(name)
        return value is not None and bool(np.any(np.isfinite(value) & ~bad(name)))

    # (a package temperature or GPS altitude whose every value is flagged
    # erroneous or missing is not used: about 2% of L2 3.1 flights)
    # A file without the fallback variable keeps the first choice it does
    # have, flagged values and all (temperature: their states say so;
    # altitude: flagged samples NaN, below); "none" only where the file has
    # no candidate at all.
    def choose(preferred, fallback):
        for name in preferred:
            if usable(name):
                return name
        present = [name for name in (fallback, *preferred) if name in names]
        return present[0] if present else "none"

    temp_source = choose(PACKAGE_TEMPS, "air_temp_AC")
    # (MOZAIC files have no validity flags, so a failed package loads as good:
    # screen it against the aircraft's own sensor)
    temp_screened = np.zeros(n, dtype=bool)
    if (temp_source in PACKAGE_TEMPS and f"{temp_source}_validity_flag" not in names
            and "air_temp_AC" in names):
        with np.errstate(invalid="ignore"):
            diff = np.abs(get(temp_source) - get("air_temp_AC"))
        compared = np.isfinite(diff)
        temp_screened = compared & (diff > PACKAGE_MAX_DIFF)
        if compared.any() and (
                np.median(diff[compared]) > FLIGHT_MAX_MEDIAN
                or temp_screened.sum() > FLIGHT_MAX_FRACTION * compared.sum()):
            temp_source, temp_screened = "air_temp_AC", np.zeros(n, dtype=bool)
    alt_source = choose(("gps_alt_AC",), "baro_alt_AC")

    def get_or_nan(name):
        """get(name), or NaN if the file lacks it."""
        value = get(name)
        return np.full(n, np.nan) if value is None else value

    pressure = get_or_nan("air_press_AC")
    with np.errstate(invalid="ignore"):
        # (pressure <= 0 is also missing: one 2023 flight has -999900 Pa, the
        # -9999 fill in hPa scaled to Pa)
        pressure = np.where(pressure > 0, pressure, np.nan) / 100.0
    # (the chosen altitude's samples flagged 3 or 7 are NaN: the source is
    # chosen per flight, so no sample falls back to the other datum)
    altitude = np.where(bad(alt_source), np.nan, get_or_nan(alt_source) / 1000.0)
    out = {
        "Lat": get_or_nan("lat"), "Lon": get_or_nan("lon"), "Time": time,
        "Alt": altitude,
        "Pres": pressure,
        "Temp": get_or_nan(temp_source),
        "U": get_or_nan("zon_wind_AC"), "V": get_or_nan("mer_wind_AC"),
        "PresBad": bad("air_press_AC"), "TempBad": bad(temp_source) | temp_screened,
        "UBad": bad("zon_wind_AC"), "VBad": bad("mer_wind_AC"),
    }
    for extra in settings["additional_vars"]:
        value = get(extra)
        out[extra] = np.full(n, np.nan) if value is None else value
    attrs = {a: str(handle.getncattr(a)) for a in handle.ncattrs()}
    departure = _ISO.search(attrs.get("departure_UTC_time", ""))
    start = (datenum(*(int(g) for g in departure.groups())) if departure
             else np.nanmin(time) if np.any(np.isfinite(time)) else np.nan)
    platform = attrs.get("platform") or attrs.get("title", "")
    parts = [p.strip() for p in platform.split(",")]
    registration = parts[3] if len(parts) > 3 else ""  # (e.g. D-AIGT, N384HA)
    out.update(
        flight_id=attrs.get("flight_name", ""),
        platform_id=registration, platform_name=platform,
        platform_type=("aircraft (IAGOS-MOZAIC)" if "MOZAIC" in attrs.get("source", "")
                       else "aircraft (IAGOS)"),
        departure_airport=attrs.get("departure_airport", ""),
        arrival_airport=attrs.get("arrival_airport", ""),
        temperature_source=temp_source, altitude_source=alt_source,
        start_time=start,
        version=(f"L2 {attrs['file_version']}" if "file_version" in attrs
                 else f"MOZAIC L2 revision {attrs.get('file_revision', '')}".strip()),
    )
    return out


def _time_seconds(var):
    """``UTC_time`` in seconds (``_values``); with a declared fill of 0, negative
    times are NaN too.
    """
    seconds = _values(var)
    if float(getattr(var, "_FillValue", FILL)) == 0.0:
        seconds[np.asarray(var[:], dtype=float) < 0] = np.nan
    return seconds


def _values(var):
    """A file variable as float64 with automatic scaling off: the declared
    ``_FillValue`` (else -9999) and anything <= -9999 as NaN; a non-trivial
    ``scale_factor``/``add_offset`` is then applied (without the <= -9999 rule).
    """
    value = np.asarray(var[:], dtype=float)
    scale = float(getattr(var, "scale_factor", 1.0))
    offset = float(getattr(var, "add_offset", 0.0))
    packed = scale != 1.0 or offset != 0.0
    fill = float(getattr(var, "_FillValue", FILL))
    value[(value == fill) | ((value <= FILL) & (not packed))] = np.nan
    return value * scale + offset if packed else value


def _open(source, member, archives):
    """An open netCDF4.Dataset of a file or of a zip member read in memory
    (archives: {zip path: open ZipFile}, kept open by the caller).
    """
    if source.endswith(".zip"):
        if source not in archives:
            archives[source] = zipfile.ZipFile(source)
        return netCDF4.Dataset(os.path.basename(member),
                               memory=archives[source].read(member))
    return netCDF4.Dataset(member)


def _file_date(source, member, archives):
    """``date_modified``, else ``date_created`` (ISO; "" if none or unreadable,
    ranking last).
    """
    try:
        with _open(source, member, archives) as handle:
            names = handle.ncattrs()
            for name in ("date_modified", "date_created"):
                text = str(handle.getncattr(name)).strip() if name in names else ""
                if text:
                    return text
    except OSError:
        pass
    return ""


def _negated(text):
    """Sort key putting later ISO dates first (and "" last)."""
    return tuple(-ord(c) for c in text) + (0,) if text else (1,)


def _sources(folder):
    """[(source, member or path, yyyymmddHHMMSS, flight, version)] of every IAGOS
    file below folder (zip members and files); version a tuple of ints (() if
    none in the name).
    """
    out = []

    def add(source, member):
        found = _NAME.search(member)
        if found:
            version = tuple(int(v) for v in found.group(3).split(".") if v.isdigit()) \
                if found.group(3) else ()
            out.append((source, member, found.group(1),
                        found.group(1) + found.group(2), version))

    for path in list_tree(folder):
        if path.endswith(".zip") and os.path.isfile(path):
            with zipfile.ZipFile(path) as archive:
                for member in archive.namelist():
                    add(path, member)
        elif _NAME.search(path) and os.path.isfile(path):
            add(path, path)
    return out
