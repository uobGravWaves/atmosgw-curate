"""Load in-situ measurements along a path (radiosondes, aircraft, balloons) in the
trajectory format.

``load_trajectories(time_range, instrument, **options)`` -> ``xarray.Dataset``
with one row per flight (``flight``) and its samples in path order
(``sample``, NaN/NaT-padded), each at its own position, time and height
(drift kept). Format and states: docs/formats.md; files and caveats:
docs/instruments.md.

time_range : one time (that day) or two (start, end), as for
    ``load_limb_sounders``; a flight is selected by its start time (Loon: any
    balloon aloft in the range, cut to the samples in it).
instrument : "DWDsondes", "UKMOsondes", "USsondes", "GLOBALsondes",
    "BASsondes", "NYAsondes", "Rocketsondes", "IAGOS", "FAAM" or "Loon" (any
    case); or
    "ALLsondes", every sonde set with each launch once (``source_set``: where
    from; the national sets are preferred, see ``obs/_traj_all_sondes.py``).
    Campaign sets (also in ALLsondes): "TEAMXsondes", "STRATNAVsondes".
    "SondeHub" (receivers' telemetry, from 2018) reads flights downloaded first
    with ``fetch_sondehub``; it is NOT in ALLsondes: load it with its own call.
    "Rocketsondes" (historical meteorological rockets, 1959-1992, rocket
    levels only, about 20-90 km, GEOMETRIC heights) is not in ALLsondes.
lat_range, lon_range : (min, max), (west, east) degrees, as for
    ``load_limb_sounders``, default the whole globe. Whole flights are kept:
    sondes launched inside the box (not those that drift into it), aircraft
    flights with any sample inside.
stations : sondes only (not NYAsondes, one station; SondeHub: launch-site ids
    only); station ids or names
    (e.g. 1757, "01757", "Greifswald"; 3808, "camborne"; 72489, "KREV"), or a
    list; None: all. Missing ones are listed in ``files_not_found``.
sample_rate : FAAM only; "1hz" (default; mean of each second's unflagged
    32 Hz samples) or "full". ``stations``/``sample_rate`` for another
    instrument is a TypeError.
time_handling : "fuzzy" (default), "strict" or "generous", as for
    ``load_limb_sounders``.
keep_outliers : bool, False. Keep values removed as bad (states still set;
    ``bad_geolocation`` positions stay NaN). IAGOS validity flags 3 and 7
    (MOZAIC temperatures: our check against the aircraft's), FAAM non-zero
    flags and US sonde quality codes give ``instrument_flag``.
additional_vars : extra per-sample file variables, as read (e.g. DWD
    ``AE_RF``, ``AE_TD``; UKMO and US ``RH``; IAGOS ``O3_P1``; FAAM ``TAT_ND_R``;
    Loon ``acs``, ``is_daytime``; none for ALLsondes).
file_source : bool, False. Also return ``source_file``, ``original_files``.
file_path : folder to read from (default: data root).
verbose, date_warning : as for ``load_limb_sounders``.

Output: float64 ``latitude``, ``longitude``, ``time`` (datetime64[us]),
``altitude`` (km; sondes geopotential, for Ny-Alesund not stated, rocketsondes
geometric; IAGOS/FAAM/Loon
GPS, IAGOS barometric where no GPS), ``pressure``, ``temperature``, winds
(``upward_wind`` FAAM only; Loon: balloon velocity) with flags; per flight
``flight_id``, ``platform_id``, ``platform_name``, ``platform_type``,
``start_time`` (DWD ``reference_time``; IAGOS airports, ``temperature_source``,
``altitude_source``; ALLsondes ``source_set``). ``product`` is "sounding"
(sondes) or "flight". DWD file-field meanings are inferred (see
``obs/_traj_dwd_sondes.py``); Loon details in ``obs/_traj_loon.py``.

>>> ds = load_trajectories("2020-01-07", "DWDsondes",  # doctest: +SKIP
...                        stations="Greifswald")
"""

import os
import warnings

import numpy as np
import xarray as xr

from atmosgw.curate.data import states
from atmosgw.curate.data.formats import FORMATS
from atmosgw.curate.matlab_time import datenum, datenum_to_datetime
from atmosgw.curate.obs import (
    _traj_all_sondes,
    _traj_dwd_sondes,
    _traj_faam,
    _traj_global_sondes,
    _traj_iagos,
    _traj_loon,
    _traj_nya_sondes,
    _traj_rocketsondes,
    _traj_sondehub,
    _traj_stratnav_sondes,
    _traj_teamx_sondes,
    _traj_ukmo_sondes,
    _traj_us_sondes,
)
from atmosgw.curate.obs._common import (
    COORD_ATTRS,
    check_additional_vars,
    check_flags,
    check_lon_range,
    check_time_handling,
    expand_time_range,
    file_versions,
    find_instrument,
    load_attrs,
    outside_physical_range,
    record,
    record_attrs,
    to_datenums,
    warn_if_no_data,
    warn_if_nothing_in_range,
    warn_missing_files,
    warn_mixed_versions,
    warn_multiple_matches,
    wrap_file_longitudes,
)
from atmosgw.curate.paths import dataset_dir
from atmosgw.curate.profiles import in_box, state_flags

_FAR = datenum(9999, 999, 999)  # "still running"

_SONDE_TEXT = {
    "flight_id": "flight identifier: <station>-<launch time>",
    "platform_id": "station identifier",
    "platform_name": "station name",
    "platform_type": "sonde type, as in the files' metadata",
}
_AIRCRAFT_TEXT = {
    "flight_id": "flight identifier, as in the files",
    "platform_id": "aircraft registration or identifier",
    "platform_name": "aircraft, as described in the files",
    "platform_type": "kind of platform",
}

# instruments: dates with data, reader, product, the main variables the
# reader gives (reader names, see _OUTPUTS), the format's variables the files
# do not have, per-flight text and times, and the options only they take.
# Start dates checked 2026-12-07: DWD the first local file; UKMO the CEDA
# catalogue begin date; FAAM CEDA's "in operation since March 2004".
INSTRUMENTS = {
    "ALLsondes": {"time_range": (datenum(1990, 1, 1), _FAR),
                  "reader": _traj_all_sondes, "product": "sounding",
                  "variables": ("Pres", "Temp", "U", "V"),
                  "not_in_files": (), "not_measured": ("upward_wind",),
                  "per_flight": {**_SONDE_TEXT,
                                 "source_set": "radiosonde set the flight is from"},
                  "flight_times": {}, "options": ("stations",)},
    "DWDsondes": {"time_range": (datenum(1990, 1, 1), _FAR),
                  "reader": _traj_dwd_sondes, "product": "sounding",
                  "variables": ("Pres", "Temp", "U", "V"),
                  "not_in_files": (), "not_measured": ("upward_wind",),
                  "per_flight": _SONDE_TEXT,
                  "flight_times": {"reference_time": "nominal (synoptic) reference "
                                                     "time of the ascent"},
                  "options": ("stations",)},
    "UKMOsondes": {"time_range": (datenum(1990, 3, 1), _FAR),
                   "reader": _traj_ukmo_sondes, "product": "sounding",
                   "variables": ("Pres", "Temp", "U", "V"),
                   "not_in_files": (), "not_measured": ("upward_wind",),
                   "per_flight": _SONDE_TEXT, "flight_times": {},
                   "options": ("stations",)},
    "GLOBALsondes": {"time_range": (datenum(2014, 10, 1), _FAR),
                     "reader": _traj_global_sondes, "product": "sounding",
                     "variables": ("Pres", "Temp", "U", "V"),
                     "not_in_files": (), "not_measured": ("upward_wind",),
                     "per_flight": _SONDE_TEXT, "flight_times": {},
                     "options": ("stations",)},
    "NYAsondes": {"time_range": (datenum(1993, 1, 1), _FAR),
                  "reader": _traj_nya_sondes, "product": "sounding",
                  "variables": ("Pres", "Temp", "U", "V"),
                  "not_in_files": (), "not_measured": ("upward_wind",),
                  "per_flight": _SONDE_TEXT, "flight_times": {}, "options": ()},
    # campaign sets (also in ALLsondes): TEAMx Sterzing 2025, STRAT-NAV Llanbedr 2026
    "TEAMXsondes": {"time_range": (datenum(2025, 1, 27), datenum(2025, 2, 28)),
                    "reader": _traj_teamx_sondes, "product": "sounding",
                    "variables": ("Pres", "Temp", "U", "V"),
                    "not_in_files": (), "not_measured": ("upward_wind",),
                    "per_flight": _SONDE_TEXT, "flight_times": {}, "options": ()},
    "STRATNAVsondes": {"time_range": (datenum(2026, 11, 29), _FAR),
                       "reader": _traj_stratnav_sondes, "product": "sounding",
                       "variables": ("Pres", "Temp", "U", "V"),
                       "not_in_files": (), "not_measured": ("upward_wind",),
                       "per_flight": _SONDE_TEXT, "flight_times": {},
                       "options": ()},
    # SondeHub (receivers' telemetry; fetch_sondehub first; not in ALLsondes)
    "SondeHub": {"time_range": (datenum(2018, 1, 1), _FAR),
                 "reader": _traj_sondehub, "product": "sounding",
                 "variables": ("Pres", "Temp", "U", "V"),
                 "not_in_files": (), "not_measured": ("upward_wind",),
                 "per_flight": {**_SONDE_TEXT,
                                "platform_id": "SondeHub launch site",
                                "platform_name": "SondeHub launch site",
                                "platform_type": "sonde type and serial number"},
                 "flight_times": {}, "options": ("stations",)},
    "BASsondes": {"time_range": (datenum(2001, 1, 1), datenum(2018, 2, 1)),
                  "reader": _traj_ukmo_sondes, "product": "sounding",
                  "variables": ("Pres", "Temp", "U", "V"),
                  "not_in_files": (), "not_measured": ("upward_wind",),
                  "per_flight": _SONDE_TEXT, "flight_times": {},
                  "options": ("stations",)},
    # SPARC rocketsonde archive (README station table: 1959 White Sands to
    # 1992 Kwajalein)
    "Rocketsondes": {"time_range": (datenum(1959, 1, 1), datenum(1993, 1, 1)),
                     "reader": _traj_rocketsondes, "product": "sounding",
                     "variables": ("Pres", "Temp", "U", "V"),
                     "not_in_files": (), "not_measured": ("upward_wind",),
                     "per_flight": {**_SONDE_TEXT,
                                    "platform_type": "thermodynamic sensor code "
                                                     "(README header)"},
                     "flight_times": {}, "options": ("stations",)},
    "USsondes": {"time_range": (datenum(2005, 8, 1), _FAR),
                 "reader": _traj_us_sondes, "product": "sounding",
                 "variables": ("Pres", "Temp", "U", "V"),
                 "not_in_files": (), "not_measured": ("upward_wind",),
                 "per_flight": _SONDE_TEXT, "flight_times": {},
                 "options": ("stations",)},
    "IAGOS": {"time_range": (datenum(1994, 8, 1), _FAR),
              "reader": _traj_iagos, "product": "flight",
              "variables": ("Pres", "Temp", "U", "V"),
              "not_in_files": (), "not_measured": ("upward_wind",),
              "per_flight": {**_AIRCRAFT_TEXT,
                             "departure_airport": "departure airport",
                             "arrival_airport": "arrival airport",
                             "temperature_source": "file variable used for "
                                                   "temperature",
                             "altitude_source": "file variable used for altitude"},
              "flight_times": {}, "options": ()},
    "FAAM": {"time_range": (datenum(2004, 3, 1), _FAR),
             "reader": _traj_faam, "product": "flight",
             "variables": ("Pres", "Temp", "U", "V", "W"),
             "not_in_files": (),
             "per_flight": {**_AIRCRAFT_TEXT},
             "flight_times": {}, "options": ("sample_rate",)},
    # (first and last samples of the Zenodo dataset: August 2011, May 2021)
    "Loon": {"time_range": (datenum(2011, 8, 1), datenum(2021, 6, 1)),
             "reader": _traj_loon, "product": "flight",
             "variables": ("Pres", "Temp", "U", "V"),
             "not_in_files": (), "not_measured": ("upward_wind",),
             "per_flight": {"flight_id": "flight identifier, as in the files",
                            "platform_id": "flight identifier, as in the files",
                            "platform_name": "balloon",
                            "platform_type": "balloon class (dataset README)"},
             "flight_times": {}, "options": ()},
}

# reader names -> output names and attributes
_OUTPUTS = {
    "Pres": ("pressure", {"units": "hPa", "standard_name": "air_pressure"}),
    "Temp": ("temperature", {"units": "K", "standard_name": "air_temperature"}),
    "U": ("eastward_wind", {"units": "m s-1", "standard_name": "eastward_wind"}),
    "V": ("northward_wind", {"units": "m s-1", "standard_name": "northward_wind"}),
    "W": ("upward_wind", {"units": "m s-1", "standard_name": "upward_air_velocity"}),
}
# options only some instruments take, with their defaults
_SPECIFIC = {"stations": None, "sample_rate": "1hz"}


def load_trajectories(
    time_range,
    instrument,
    *,
    lat_range=(-90, 90),
    lon_range=(-180, 180),
    stations=None,
    sample_rate="1hz",
    time_handling="fuzzy",
    keep_outliers=False,
    additional_vars=(),
    file_source=False,
    file_path=None,
    verbose=False,
    date_warning=True,
):
    # (the module docstring, so that help(load_trajectories) shows it all)
    options = {k: v for k, v in locals().items() if k not in ("time_range",
                                                              "instrument")}
    call = {"time_range": time_range, "instrument": instrument, **options}
    settings, inst_info, reader = _prepare(time_range, instrument, options)
    flights, file_list = reader.load(settings, inst_info)
    flights = _in_region(flights, settings)
    settings["record"] = record(inst_info)
    settings["files_read"] = list(file_list)
    warn_missing_files(settings, stacklevel=2)
    warn_multiple_matches(settings, stacklevel=2)
    # (IAGOS: flights of one day are often L2 3.1.1 and 3.1.2: not warned)
    warn_mixed_versions(settings, stacklevel=2, exempt=("IAGOS",))
    warn_if_nothing_in_range(settings, len(flights), stacklevel=2, what="flights")
    if (settings["scalar_time"] and settings["time_handling"] == "strict"
            and not flights):
        warnings.warn(
            "A single time_range value with time_handling='strict' selects only "
            "flights starting exactly at that instant, and none were found. Use "
            "time_handling 'generous' or 'fuzzy' (default) to get the whole day.",
            stacklevel=2,
        )
    return _to_dataset(flights, file_list, settings, call)


# supporting functions


def _in_region(flights, settings):
    """The flights in lat_range, lon_range: sondes by their first position, aircraft
    by any.
    """
    if settings["lat_range"] == (-90, 90) and settings["lon_range"] == (-180, 180):
        return flights
    sondes = INSTRUMENTS[settings["instrument"]]["product"] == "sounding"
    out = []
    for flight in flights:
        lat = np.asarray(flight["Lat"], dtype=float)
        lon = wrap_file_longitudes(np.asarray(flight["Lon"], dtype=float))
        good = np.flatnonzero(np.isfinite(lat) & np.isfinite(lon))
        good = good[:1] if sondes else good
        if np.any(in_box(lat[good], lon[good], settings["lat_range"],
                         settings["lon_range"])):
            out.append(flight)
    return out


def list_stations(instrument="DWDsondes", file_path=None):
    """Stations available for a radiosonde set ("DWDsondes", "UKMOsondes",
    "USsondes", "GLOBALsondes", "BASsondes").

    Returns a pandas DataFrame, one row per station in the data folder (or
    ``file_path``): ``station_id`` (5 digits), ``name``, ``latitude``,
    ``longitude`` (latest known station position) and ``first_day``,
    ``last_day`` (DWD: the span of its product files, not of actual ascents;
    global: only the first day of each month is read, and that is slow).
    Either column ``station_id`` or ``name`` can be passed as
    ``load_trajectories(..., stations=...)``.

    >>> gw.list_stations("DWDsondes")  # doctest: +SKIP
    """
    name = find_instrument(instrument, ("DWDsondes", "UKMOsondes", "USsondes",
                                        "GLOBALsondes", "BASsondes"),
                           " (station lists exist for radiosondes only)")
    path = str(file_path) if file_path is not None else str(
        dataset_dir(name, "raw", must_exist=False))
    if not os.path.isdir(path):
        raise FileNotFoundError(f"The {name} data folder {path} does not exist.")
    return INSTRUMENTS[name]["reader"].list_stations({"path": path, "inst": name})


def _prepare(time_range, instrument, options):
    """Check the arguments; return (settings, inst_info, reader)."""
    check_flags(options, ("keep_outliers", "file_source", "verbose", "date_warning"))
    check_time_handling(options)
    name = find_instrument(instrument, INSTRUMENTS,
                           " (satellite profiles: load_limb_sounders)")
    info = INSTRUMENTS[name]
    # (the readers' working names, e.g. the per-sample masks "TempBad", are
    # reserved too: an extra of that name would replace the mask)
    reserved = ({"Lat", "Lon", "Time", "Alt", *_OUTPUTS}
                | {f"{key}Bad" for key in _OUTPUTS}
                | {out for out, _ in _OUTPUTS.values()} | set(info["per_flight"])
                | set(info["flight_times"])
                | {"latitude", "longitude", "time", "altitude", "start_time",
                   "source_file", "original_files"})
    check_additional_vars(options, reserved)
    def given(option):  # (a value other than the default)
        value = options[option]
        if option == "sample_rate":
            return str(value).lower() != _SPECIFIC[option]
        return value is not None

    for option in _SPECIFIC:  # (options of other instruments)
        if option not in info["options"] and given(option):
            users = [n for n, i in INSTRUMENTS.items() if option in i["options"]]
            raise TypeError(f"{option} applies to {', '.join(users)} only, not {name}.")
    if str(options["sample_rate"]).lower() not in ("1hz", "full"):
        raise ValueError("sample_rate must be '1hz' or 'full'.")
    lat_range = tuple(sorted(float(x) for x in options["lat_range"]))
    if len(lat_range) != 2 or not all(-90 <= x <= 90 for x in lat_range):
        raise ValueError("lat_range must be two latitudes within [-90, 90].")
    raw = to_datenums(time_range)
    if options["date_warning"]:
        warn_if_no_data(raw, name, info["time_range"], stacklevel=3)
    expanded, scalar = expand_time_range(raw, options["time_handling"])
    settings = dict(options, instrument=name, time_range=expanded,
                    scalar_time=scalar, sample_rate=str(options["sample_rate"]).lower(),
                    additional_vars=list(options["additional_vars"]),
                    lat_range=lat_range,
                    lon_range=check_lon_range(options["lon_range"]))
    inst_info = {"path": "", "inst": name}
    if options["file_path"] is not None:
        inst_info["path"] = str(options["file_path"])
    else:
        inst_info["path"] = str(dataset_dir(name, "raw", must_exist=False))
    if not os.path.isdir(inst_info["path"]):
        given = ("file_path" if options["file_path"] is not None
                 else "the data root and datasets.toml")
        raise FileNotFoundError(f"The {name} data folder {inst_info['path']} does not "
                                f"exist (from {given}; see atmosgw.curate.paths).")
    settings["data_path"] = inst_info["path"]
    return settings, inst_info, info["reader"]


def _to_dataset(flights, file_list, settings, call):
    """The reader's flights as a Dataset in the trajectory format."""
    name = settings["instrument"]
    info = INSTRUMENTS[name]
    rec = settings["record"]
    n_flight = len(flights)
    n_sample = max((np.size(f["Time"]) for f in flights), default=0)

    def grid(key, fill=np.nan, dtype=float):
        out = np.full((n_flight, n_sample), fill, dtype=dtype)
        for k, flight in enumerate(flights):
            if key in flight:
                value = np.asarray(flight[key], dtype=dtype)
                out[k, :value.size] = value
        return out

    present = np.zeros((n_flight, n_sample), dtype=bool)
    for k, flight in enumerate(flights):
        present[k, :np.size(flight["Time"])] = True
    alt = grid("Alt")
    lat, lon = grid("Lat"), grid("Lon")
    # file longitudes of 180-360 wrapped; outside -180..360 bad (as Q13)
    lon = wrap_file_longitudes(lon)
    with np.errstate(invalid="ignore"):
        bad_geo = (np.abs(lat) > 90) | (lon < -180) | (lon > 180)
    # positions out of range are no geolocation: NaN there (the state is kept;
    # keep_outliers keeps the data values, not these positions)
    lat, lon = np.where(bad_geo, np.nan, lat), np.where(bad_geo, np.nan, lon)

    ts = ("flight", "sample")
    variables, flags = {}, {}
    for key in info["variables"]:
        out, attrs = _OUTPUTS[key]
        value = grid(key)
        masks = {"no_observation": ~present, "bad_geolocation": bad_geo}
        removed = bad_geo.copy()
        if key == "Temp":
            masks["outside_physical_range"] = outside_physical_range(value, alt)
            removed |= masks["outside_physical_range"]
        # the provider's own screening, per sample (e.g. IAGOS validity flags)
        provider = grid(f"{key}Bad", fill=False, dtype=bool)
        if provider.any():
            masks["instrument_flag"] = provider
            removed |= provider
        if not settings["keep_outliers"]:
            value = np.where(removed, np.nan, value)
        flag = state_flags(value, value.shape, masks)
        flags[out] = flag
        variables[out] = (ts, value, {
            **attrs, **record_attrs(key, rec), "origin": "measured",
            "ancillary_variables": f"{out}_flag"})
        variables[f"{out}_flag"] = (ts, flag, states.flag_attrs())
    for extra in settings["additional_vars"]:
        variables[extra] = (ts, grid(extra), {"source_variable": extra})

    for key, long_name in info["per_flight"].items():
        variables[key] = (("flight",), np.array([str(f.get(key, "")) for f in flights],
                                                dtype=str),
                          {"long_name": long_name, **record_attrs(key, rec)})
    for key, long_name in info["flight_times"].items():
        variables[key] = (("flight",), datenum_to_datetime(
            np.array([f[key] for f in flights], dtype=float), "ms"),
            {"long_name": long_name})
    coords = {
        "latitude": (ts, lat, {**COORD_ATTRS["latitude"], **record_attrs("Lat", rec)}),
        "longitude": (ts, lon, {**COORD_ATTRS["longitude"],
                                **record_attrs("Lon", rec)}),
        # (to the ms; FAAM at its full 32 Hz to the us)
        "time": (ts, datenum_to_datetime(grid("Time"), "us" if name == "FAAM" and
                                         settings["sample_rate"] == "full" else "ms"), {
            **COORD_ATTRS["time"], **record_attrs("Time", rec)}),
        "altitude": (ts, alt, {**COORD_ATTRS["altitude"], **record_attrs("Alt", rec)}),
        "start_time": (("flight",), datenum_to_datetime(
            np.array([f["start_time"] for f in flights], dtype=float), "ms"),
            {"long_name": "start (launch, take-off) time of the flight"}),
    }
    if settings["file_source"]:
        variables["source_file"] = (("flight",), np.array(
            [f["source_file"] for f in flights], dtype=np.int32),
            {"long_name": "index into original_files (1-based)"})
        coords["original_files"] = (("file",), np.array(file_list, dtype=str))
        coords["original_file_version"] = (("file",), np.array(
            file_versions(rec, file_list), dtype=str),
            {"long_name": "data version stated by each file"})

    spec = FORMATS["trajectory"]["variables"]
    availability = {n: ("not_in_files" if n in info["not_in_files"]
                        else "not_measured" if n in info.get("not_measured", ())
                        else "not_requested")
                    for n, s in spec.items() if s.get("tracked")
                    and n not in variables and n not in coords}
    availability.update({f"{out}_uncertainty": "not_provided" for out in flags})
    common = load_attrs(settings, call, "atmosgw.curate.obs.load_trajectories")
    product = info["product"]
    attrs = {
        "format": "trajectory",
        "format_version": FORMATS["trajectory"]["version"],
        "instrument": name, "product": product,
        "characterisation": f"{name}-{product.upper()}-placeholder/0",
        "data": "raw", "preprocessing": rec.get("preprocessing", ""),
        "time_range": common.pop("time_range"),
        "availability": states.format_availability(availability),
        **common,
        "state_counts": states.counts_text(flags),
    }
    if name == "FAAM":
        attrs["sample_rate"] = settings["sample_rate"]
    return xr.Dataset(variables, coords=coords, attrs=attrs)


load_trajectories.__doc__ = __doc__

__all__ = ["load_trajectories", "INSTRUMENTS"]
