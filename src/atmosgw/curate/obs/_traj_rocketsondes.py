"""Trajectory reader for the historical meteorological rocketsondes of the SPARC
Data Center (netCDF by M. Baldwin, NWRA, 2000; 48 stations, 1959-1992, mostly
the US-led Meteorological Rocket Network). PRELIMINARY: not reviewed.

Files ``*.nc``, one per station and all its years (e.g.
``ncc-gel-ven-wallops.nc``), as on ftp://sparc-ftp.ceda.ac.uk/sparc/rocket/,
with the ``README`` there. Each holds a table of soundings (``sounding``
dimension, unused slots with ``year`` -32767) and the levels of all soundings in
one ``observation`` dimension: sounding i has observations
``observation_begin_number[i]`` to ``observation_end_number[i]`` (1-based,
inclusive), from the lowest altitude up.

- only rocket levels are read: ``observation_type`` 30 (rocketsonde, geometric
  metres corrected for the Earth's curvature) and 35 (rocketsonde, metres; may
  be rawinsonde if miskeyed). The rawinsonde base (50, 55, geopotential) and
  the constant-pressure rocket levels (40, geopotential heights among the
  geometric ones) are left out, so the profile is one instrument on one height
  type. Levels with no valid altitude are dropped, and of several at one
  altitude the first is kept.
- heights are GEOMETRIC, unlike the other sonde sets (geopotential): about
  0.4 km higher at 50 km.
- the files hold no positions, only WMO/WBAN station numbers: positions are the
  README's station table (whole degrees), with these corrections: Thumba 77E
  (README 77W), Gan 0.7S (README 41S), San Nicolas Island 119.5W (README 110W);
  added: Ryori, Aberporth, Heiss Island (in the files, not in the table).
  Every level has the station position (no drift is given) and the launch time
  (no level times are given).
- fill codes (global attributes): 7777(77) not in this record type, 8888(88)
  missing, 9990(90) outside the valid range (removed by NWRA), 9999(99) removed by
  quality control; these exact values are missing (altitudes are in metres, so
  a magnitude threshold would not do).
- ``temperature`` already includes ``temperature_correction`` (README), e.g. the
  Wagner aerodynamic-heating correction, about -1 K at 25 km to -10 to -38 K at
  60-70 km (Wallops, White Sands, 1978-79). Rocket temperatures are whole
  degrees C in the files checked (1978-79), a 0.29 K rms quantisation.
  ``nwra_corrected_temperature`` is unused (all 777777).
- winds are from ``polar_wind_direction`` (degrees, from) and
  ``polar_wind_speed`` (corrected when corrected components exist): on rocket
  levels ``vwind`` has the opposite sign to ``vwind_corrected`` and to the
  direction (checked on Wallops, 1979), so the components are not used.
- layers named in ``bottom/top_questionable_thermodynamic_layer`` (and ``..._wind
  _layer``) are given ``instrument_flag`` and removed unless keep_outliers.
- ``platform_type`` is the thermodynamic sensor code (e.g. "010" Arcasonde 1A,
  "051" AN/DMQ-9, "060" Datasonde; README header).

Output: ``Lat``, ``Lon``, ``Time`` (datenum), ``Alt`` (km), ``Pres`` (hPa), ``Temp``
(K), ``U``, ``V`` (m s-1); extras (per level) ``density`` (g m-3),
``fall_velocity`` (m s-1), ``temperature_correction`` (K), ``speed_of_sound``,
``observation_type``, and (per sounding, repeated on its levels)
``thermodynamic_correction_method``, ``wind_correction_method``,
``data_source``.
"""

import os

import numpy as np
import xarray as xr

from atmosgw.curate.matlab_time import datenum, datenum_to_datetime
from atmosgw.curate.obs._common import find_in, note, note_sources, record

KELVIN = 273.15
ROCKET_TYPES = (30, 35)
FILL_CODES = (7777, 8888, 9990, 9999, 777777, 888888, 999990, 999999)
LEVEL_EXTRAS = ("density", "fall_velocity", "temperature_correction",
                "speed_of_sound", "observation_type")
SOUNDING_EXTRAS = ("thermodynamic_correction_method", "wind_correction_method",
                   "data_source")
EXTRAS = LEVEL_EXTRAS + SOUNDING_EXTRAS
_FIRST_YEAR, _LAST_YEAR = 1900, 2100  # a used sounding slot

# station number -> (name, latitude, longitude): the README table (SPARC Data
# Center, 18 November 2000), with the corrections and additions in the module
# docstring; NaN where no position is known
STATIONS = {}
for _numbers, _name, _lat, _lon in (
        ((3502,), "Aberporth", 52.1, -4.6),
        ((78861, 11604), "Antigua", 17.0, -61.0),
        ((8384,), "Arenosillo", 37.0, -6.0),
        ((61902, 50101), "Ascension Island", -8.0, -14.0),
        ((91162, 22509), "Barking Sands", 22.0, -159.0),
        ((74794, 12868), "Cape Kennedy", 28.0, -80.0),
        ((13858, 72221), "Eglin AFB", 30.0, -86.0),
        ((12713,), "Eleuthera Island", 25.0, -76.0),
        ((41601, 91250), "Eniwetok", 11.0, 162.0),
        ((26403,), "Fairbanks", 65.0, -148.0),
        ((15901, 72913, 71913), "Fort Churchill", 58.0, -93.0),
        ((26406, 70266), "Fort Greely", 64.0, -145.0),
        ((10720, 78783, 78801), "Fort Sherman", 9.0, -80.0),
        ((41350,), "Gan", -0.7, 73.0),
        ((12714,), "Grand Turk Island", 21.0, -71.0),
        ((20046,), "Heiss Island", 80.6, 58.0),
        ((23002,), "Holloman AFB", 33.0, -106.0),
        ((61998,), "Kerguelen", -49.0, 70.0),
        ((78016, 13601), "Kindley AFB", 32.0, -64.0),
        ((91366, 40604), "Kwajalein", 8.0, 167.0),
        ((87601,), "McMurdo Sound", -78.0, 167.0),
        ((87689,), "Mar Chiquita", -37.0, -57.0),
        ((89542,), "Molodezhnaya", -67.0, 46.0),
        ((82599,), "Natal", -5.0, -35.0),
        ((70192,), "Poker Flat", 65.0, -147.0),
        ((74124, 71124, 25129), "Primrose Lake", 54.0, -110.0),
        ((27504,), "Point Barrow", 71.0, -157.0),
        ((72391, 93111), "Point Mugu", 34.0, -119.0),
        ((47513,), "Ryori", 39.0, 141.8),
        ((72291,), "San Nicolas Island", 33.0, -119.5),
        ((12716,), "San Salvador Island", 24.0, -75.0),
        ((70414,), "Shemya AFB", 52.0, 174.0),
        ((1,), "Ship Sierra", np.nan, np.nan),
        ((52601,), "Tartagal", -23.0, -64.0),
        ((4202, 17602), "Thule", 76.0, -68.0),
        ((30703, 43373), "Thumba", 8.0, 77.0),
        ((3132, 72485), "Tonopah", 38.0, -116.0),
        ((43330, 47849), "Uchinoura", 31.0, 131.0),
        ((34560,), "Volgograd", 48.0, 44.0),
        ((72402, 13755), "Wallops Island", 38.0, -75.0),
        ((15043, 3023), "West Geirinish", 57.0, -7.0),
        ((72269, 23039), "White Sands", 32.0, -106.0),
        ((94659,), "Woomera", -31.0, 136.0),
        ((3125,), "Yuma", 33.0, -114.0),
        ((23156,), "Zurf WSMR", 34.0, -107.0)):
    for _number in _numbers:
        STATIONS[_number] = (_name, _lat, _lon)

_SOUNDING_VARS = ("year", "month", "day", "hour", "minute", "station",
                  "observation_begin_number", "observation_end_number",
                  *SOUNDING_EXTRAS)
_LAYER_VARS = ("bottom_questionable_thermodynamic_layer",
               "top_questionable_thermodynamic_layer",
               "bottom_questionable_wind_layer", "top_questionable_wind_layer")
_LEVEL_VARS = ("altitude", "pressure", "temperature", "polar_wind_direction",
               "polar_wind_speed", *LEVEL_EXTRAS)


def load(settings, inst_info):
    """Soundings launched in settings["time_range"] (datenums). Returns
    (flights, file_list); flight dicts: see trajectory.py.
    """
    note_sources(inst_info, {"Lat": "station table (README)",
                             "Lon": "station table (README)",
                             "Time": "year, month, day, hour, minute (GMT)",
                             "Alt": "altitude", "Pres": "pressure",
                             "Temp": "temperature",
                             "U": "polar_wind_speed, polar_wind_direction",
                             "V": "polar_wind_speed, polar_wind_direction"})
    note(inst_info, "Alt", "altitude / 1000, GEOMETRIC (observation types 30, 35)")
    note(inst_info, "Temp", "temperature (degrees C, corrected) + 273.15")
    note(inst_info, "Lat", "station position (README table, whole degrees); "
                           "no drift")
    note(inst_info, "Time", "launch time on every level")
    for name in settings["additional_vars"]:
        if name not in EXTRAS:
            raise KeyError(f"Variable {name} not found in the rocketsonde files "
                           f"(available: {', '.join(EXTRAS)})")
    wanted = _station_filter(settings.get("stations"))
    start, end = settings["time_range"]
    flights, file_list = [], []
    for path in sorted(find_in(inst_info, "*.nc")):
        found = _read_file(path, start, end, wanted, settings["additional_vars"])
        if not found:
            continue
        if settings["verbose"]:
            print(f"----> Loading rocketsondes: {os.path.basename(path)}")
        file_list.append(os.path.basename(path))
        for flight in found:
            flight["source_file"] = len(file_list)
        flights.extend(found)
    flights.sort(key=lambda f: (f["start_time"], f["platform_id"]))
    if not file_list:
        record(inst_info)["files_not_found"].append(
            f"rocketsondes for {str(datenum_to_datetime(start))[:10]} to "
            f"{str(datenum_to_datetime(end))[:10]}")
    return flights, file_list


def _read_file(path, start, end, wanted, extras):
    """The flights of one station file launched in [start, end]."""
    with xr.open_dataset(path, decode_times=False, mask_and_scale=False,
                         decode_cf=False) as ds:
        sounding = {n: np.asarray(ds[n].values) for n in _SOUNDING_VARS}
        year = sounding["year"].astype(int)
        used = np.flatnonzero((year >= _FIRST_YEAR) & (year <= _LAST_YEAR))
        if used.size == 0:
            return []
        when = np.array([datenum(int(sounding["year"][i]), int(sounding["month"][i]),
                                 int(sounding["day"][i]), int(sounding["hour"][i]),
                                 int(sounding["minute"][i])) for i in used])
        keep = used[(when >= start) & (when <= end)]
        when = when[(when >= start) & (when <= end)]
        if wanted is not None:
            chosen = [k for k, i in enumerate(keep)
                      if _station_matches(int(sounding["station"][i]), wanted)]
            keep, when = keep[chosen], when[chosen]
        if keep.size == 0:
            return []
        layers = {n: np.asarray(ds[n].values[keep], dtype=float) for n in _LAYER_VARS}
        sensor = np.asarray(ds["thermodynamic_sensor_code"].values[keep])
        n_obs = ds.sizes["observation"]
        begin = sounding["observation_begin_number"][keep].astype(np.int64)
        finish = sounding["observation_end_number"][keep].astype(np.int64)
        flights = []
        for k, i in enumerate(keep):
            if not 1 <= begin[k] <= finish[k] <= n_obs:
                continue
            rows = slice(int(begin[k]) - 1, int(finish[k]))
            level = {n: np.asarray(ds[n].values[rows], dtype=float)
                     for n in (*_LEVEL_VARS,) if n in ds}
            flight = _flight(level, layers, k, int(sounding["station"][i]),
                             _text(sensor[k]), when[k], extras,
                             {n: sounding[n][i] for n in SOUNDING_EXTRAS})
            if flight is not None:
                flights.append(flight)
    return flights


def _flight(level, layers, k, station, sensor, launch, extras, per_sounding):
    """One sounding's rocket levels, from the bottom up; None if none."""
    level = {n: _missing(v) for n, v in level.items()}
    kind = level["observation_type"]
    ok = np.isin(kind, ROCKET_TYPES) & np.isfinite(level["altitude"])
    if not ok.any():
        return None
    rows = np.flatnonzero(ok)
    rows = rows[np.argsort(level["altitude"][rows], kind="stable")]
    _, first = np.unique(level["altitude"][rows], return_index=True)
    rows = rows[np.sort(first)]
    col = {n: v[rows] for n, v in level.items()}
    alt_m = col["altitude"]
    angle = np.deg2rad(col["polar_wind_direction"])
    speed = col["polar_wind_speed"]
    name, lat, lon = STATIONS.get(station, ("", np.nan, np.nan))
    n = rows.size
    flight = {
        "Lat": np.full(n, lat), "Lon": np.full(n, lon), "Time": np.full(n, launch),
        "Alt": alt_m / 1000, "Pres": col["pressure"],
        "Temp": col["temperature"] + KELVIN,
        "U": -speed * np.sin(angle), "V": -speed * np.cos(angle),
        "TempBad": _in_layers(
            alt_m, layers["bottom_questionable_thermodynamic_layer"][k],
            layers["top_questionable_thermodynamic_layer"][k]),
        "flight_id": f"{station:05d}-"
                     f"{str(datenum_to_datetime(launch, 'ms'))[:19]}",
        "platform_id": f"{station:05d}", "platform_name": name,
        "platform_type": sensor, "start_time": launch}
    wind_bad = _in_layers(alt_m, layers["bottom_questionable_wind_layer"][k],
                          layers["top_questionable_wind_layer"][k])
    flight["UBad"], flight["VBad"] = wind_bad, wind_bad.copy()
    for extra in extras:
        if extra in LEVEL_EXTRAS:
            flight[extra] = col[extra]
        else:
            value = float(per_sounding[extra])
            flight[extra] = np.full(n, np.nan if value in FILL_CODES else value)
    return flight


def _missing(value):
    """The fill codes as NaN."""
    value = np.array(value, dtype=float)
    value[np.isin(value, FILL_CODES)] = np.nan
    return value


def _in_layers(alt_m, bottoms, tops):
    """True at altitudes (m) inside any questionable layer [bottom, top]; layers
    with a fill code, a negative height or top below bottom are no layer."""
    bad = np.zeros(alt_m.shape, dtype=bool)
    for bottom, top in zip(_missing(bottoms), _missing(tops), strict=True):
        if np.isfinite(bottom) and np.isfinite(top) and 0 <= bottom <= top:
            with np.errstate(invalid="ignore"):
                bad |= (alt_m >= bottom) & (alt_m <= top)
    return bad


def _text(chars):
    """A char(3) code as text."""
    chars = np.ravel(chars)
    if chars.dtype.kind == "S":
        return b"".join(chars).decode("latin-1").strip("\0 ")
    return "".join(str(c) for c in chars).strip("\0 ")


def _station_filter(stations):
    """Set of station numbers (int) and lower-case names, or None for all."""
    if stations is None:
        return None
    if isinstance(stations, (str, int)):
        stations = [stations]
    out = set()
    for station in stations:
        text = str(station).strip()
        out.add(int(text) if text.isdigit() else text.lower())
    return out


def _station_matches(number, wanted):
    """Whether a station number is wanted, by number or by its table name (any
    of a station's numbers names it)."""
    name = STATIONS.get(number, ("",))[0].lower()
    return number in wanted or (name != "" and name in wanted)
