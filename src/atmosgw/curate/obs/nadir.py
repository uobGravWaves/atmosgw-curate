"""Load nadir-sounder swaths (AIRS 3-D and 2-D, IASI 3-D, CrIS 2-D) on their
native pixels in the swath format (docs/formats.md); no gridding
(``grid_nadir_sounders`` regrids). Port of MATLAB ``prep_airs_3d`` up to its
regridding, without detrending or smoothing. Files and per-instrument
caveats: docs/instruments.md.

``load_nadir_sounders(time_range, instrument, **options)`` -> ``xarray.Dataset``

``time_range``: one time or two, with ``time_handling`` as
``load_limb_sounders``; whole granules whose mean time lies in the range
are loaded. May be None if ``granules`` is given.
``instrument``: ``"AIRS"``, ``"IASI"`` or ``"CrIS"`` (any case).

Options (type, default):

- ``product`` (str, "3d"): "3d" retrieval or "2d" brightness temperature
  (AIRS; CrIS has only "2d").
- ``time_handling`` (str, "fuzzy"): as ``load_limb_sounders``.
- ``granules`` (list of (date, number), None): load exactly these granules.
- ``lat_range``, ``lon_range`` ((min, max), whole globe): keep rows with any
  pixel in the box; longitudes in any convention, the box runs east from
  the first value (so (170, -170) crosses the dateline). Rows left out
  between kept rows start a new segment.
- ``height_range`` ((min, max) km, None): 3-D levels kept. None: the
  instrument's trusted range (AIRS, IASI 20-60 km); ``(0, np.inf)`` keeps all.
- ``keep_outliers`` (bool, False): keep values whose state marks them bad.
- ``channels`` (list of str, None): 2-D channel groups, in order (AIRS
  "4mu", "8mu", "15mu_low", "15mu_high"; CrIS also "10mu"; default all).
- ``satellite`` (str, None): CrIS "SNPP" (default) or "NOAA-20" ("J1").
- ``screen`` (None): outlier screen; None: instrument default (IASI
  ``"rolling"``: beyond 5 IQR of the level within 10 min, day and night
  apart; AIRS ``"none"``). A name, ``(name, settings)``, a function
  ``screen(temp, time, lat, lon, **settings) -> bool`` or "none"; see
  ``obs._screen``.
- ``day_night`` (bool, False): add ``day_retrieval`` (solar zenith < 96 deg).
- ``additional_vars`` (list of str, ()): extra 3-D file variables on the
  native pixels, levels as in the file (``<name>_dim2``); 2-D: TypeError.
- ``file_source`` (bool, False): add ``source_file``, ``source_row``,
  ``original_files``.
- ``file_path`` (str or Path, None): read files from this folder.
- ``sampled_from`` (str, None): the files are a model sampled as the
  instrument; names the model, ``data`` becomes "sampled".
- ``date_warning`` (bool, True), ``verbose`` (bool, False): as
  ``load_limb_sounders``.

Returns a swath Dataset (along_track, cross_track, level) on the native rows
and pixels with ``temperature`` (float32), ``temperature_flag``,
``altitude``, ``granule``, ``granule_day``, ``segment`` and load attributes
as ``load_limb_sounders``. No ``gridding`` attribute until gridded.

Surprises: a new segment starts where rows are more than 180 s (AIRS) or
12 s (IASI, CrIS) apart, so a missing IASI scan is not bridged (MATLAB
bridges it). Scans with missing or out-of-range positions, no valid time, or
a width outside 0.5-1.5 times nominal are ``bad_geolocation`` and form their
own segments, which the gridder leaves out. Temperatures outside 100-400 K
are ``outside_physical_range`` (IASI also exactly 100 K, the JURASSIC forward
model's lower limit, taken as a failed retrieval). Bad values are NaN unless
``keep_outliers``.

>>> ds = load_nadir_sounders(["2007-01-01T05:00", "2007-01-01T06:00"],
...                          "AIRS")  # doctest: +SKIP
"""

import os
import re
import warnings

import numpy as np
import xarray as xr

from atmosgw.curate.data import states
from atmosgw.curate.data.formats import FORMATS, WIND_NAMES
from atmosgw.curate.matlab_time import datenum, datenum_to_datetime
from atmosgw.curate.obs import (
    _nadir_airs,
    _nadir_airs2d,
    _nadir_cris,
    _nadir_iasi,
    _screen,
)
from atmosgw.curate.obs._common import (
    COORD_ATTRS,
    check_additional_vars,
    check_flags,
    check_lon_range,
    check_time_handling,
    day_label,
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
from atmosgw.curate.obs._nadir_common import (
    GEOMETRY,
    TRUSTED_HEIGHT_KM,
    derived_variable,
    placeable,
    plausible_width,
    swap_along_cross,
)
from atmosgw.curate.paths import dataset_dir
from atmosgw.curate.profiles import in_box
from atmosgw.curate.solar import day_retrieval

_FAR = datenum(9999, 999, 999)

# instruments: dates covered (IASI from the archive's first day), reader, products and
# what the files hold (the swath geometry, shared with the gridder:
# obs._nadir_common.GEOMETRY)
INSTRUMENTS = {
    "AIRS": {"time_range": (datenum(2002, 8, 30), _FAR),
             "reader": {"3d": _nadir_airs, "2d": _nadir_airs2d},
             "dataset_kind": {"3d": "raw", "2d": "2d"},
             "dataset": "AIRS",
             "products": ("3d", "2d"),
             "characterisation": {"3d": "AIRS-3D-placeholder/0",
                                  "2d": "AIRS-2D-placeholder/0"},
             "screen": ("none", {}),
             "not_in_files": ("satellite_latitude", "satellite_longitude",
                              "satellite_altitude", "view_zenith_angle",
                              "view_azimuth_angle")},
}

INSTRUMENTS["IASI"] = {
    "time_range": (datenum(2007, 5, 29), _FAR), "reader": _nadir_iasi,
    "dataset": "IASI", "products": ("3d",),
    "characterisation": {"3d": "IASI-3D-placeholder/0"},
    "screen": ("rolling", {}),
    # exactly 100 K (JURASSIC's TMIN) occurs in whole bad profiles: taken as
    # failed retrievals (inferred; removing them is right either way)
    "floor_is_bad": True,
    "not_in_files": INSTRUMENTS["AIRS"]["not_in_files"],
}

# CrIS: L. Hoffmann's daily 2-D files, in the index layout (90 across, 3 rows
# per 8 s scan) and pseudo-granules of 45 scans
INSTRUMENTS["CrIS"] = {
    "time_range": (datenum(2012, 1, 20), _FAR),  # SNPP CrIS first light
    "reader": {"2d": _nadir_cris}, "dataset_kind": {"2d": "raw"},
    "dataset": "CrIS",
    "products": ("2d",),
    "characterisation": {"2d": "CrIS-2D-placeholder/0"},
    "screen": ("none", {}),
    "not_in_files": INSTRUMENTS["AIRS"]["not_in_files"],
}


def load_nadir_sounders(
    time_range,
    instrument,
    *,
    product="3d",
    time_handling="fuzzy",
    granules=None,
    lat_range=(-90, 90),
    lon_range=(-180, 180),
    height_range=None,
    keep_outliers=False,
    screen=None,
    channels=None,
    satellite=None,
    day_night=False,
    additional_vars=(),
    file_source=False,
    file_path=None,
    sampled_from=None,
    date_warning=True,
    verbose=False,
):
    # (the module docstring, so that help(load_nadir_sounders) shows it all)
    options = {k: v for k, v in locals().items() if k not in ("time_range",
                                                              "instrument")}
    call = {"time_range": time_range, "instrument": instrument, **options}
    data, settings = _load_nadir_arrays(time_range, instrument, **options)
    return _to_dataset(data, settings, call)


def _load_nadir_arrays(time_range, instrument, **options):
    """MATLAB prep_airs_3d step for step up to its regridding: (data, settings) on
    native pixels, MATLAB-like names, [cross x along (x level)] arrays, datenum
    times, Flags {"Temp": states} and Segment. Compared directly with MATLAB.
    """
    settings, inst_info, info = _prepare(time_range, instrument, options)
    geometry = GEOMETRY[settings["instrument"]]
    say = print if settings["verbose"] else (lambda *a, **k: None)

    say("--> Loading data")
    var_names = (["Lat", "Lon", "Time", "Temp"]
                 + (["Alt"] if settings["product"] == "3d" else [])
                 + settings["additional_vars"])
    screen, screen_settings, screen_text, pad = _screen.resolve(settings["screen"],
                                                               info["screen"])
    settings["screen_text"] = screen_text
    # with a screen that needs neighbouring data, read beyond the request
    # (then trim), so a scan's flags do not depend on how it was requested
    load_settings, padded = settings, screen is not None and pad > 0
    settings["request_range"] = settings["time_range"]  # (before any padding)
    if padded:
        load_settings = dict(settings)
        if settings["granules"] is not None:
            # (granules are whole: half the window is enough context)
            # (half the window, plus the screen's block step: windows are
            # centred on blocks, so an edge scan needs up to that much)
            load_settings["granules"] = _with_neighbours(
                settings["granules"],
                max(pad - 3.0, 0.0) + float(screen_settings.get("step_minutes", 1.0)))
        else:
            t0, t1 = settings["time_range"]
            load_settings["time_range"] = np.array([t0 - pad / 1440, t1 + pad / 1440])
    data, file_list = inst_info["reader"].load(load_settings, inst_info, var_names)
    # file longitudes of 180-360 wrapped; outside -180..360 stay bad (as Q13)
    data["Lon"] = wrap_file_longitudes(data["Lon"])
    settings["record"] = record(inst_info)
    settings["files_read"] = list(file_list)
    warn_mixed_versions(settings, stacklevel=3)
    warn_multiple_matches(settings, stacklevel=3)
    if padded and settings["granules"] is not None:  # padding is not a request
        extra = {f"{day_label(d)} granule {g}"
                 for d, g in set(load_settings["granules"]) - set(settings["granules"])}
        settings["record"]["files_not_found"][:] = [
            f for f in settings["record"]["files_not_found"]
            if _granule_label(f) not in extra]
    warn_missing_files(settings, stacklevel=3, what="granules or files")

    # states, then bad values to NaN (unless keep_outliers)
    temp = np.asarray(data["Temp"], dtype=float)
    lat, lon = np.asarray(data["Lat"], float), np.asarray(data["Lon"], float)
    flags = states.new_flags(temp.shape)
    states.set_state(flags, np.isnan(temp), "missing")
    bad_geo = ~(np.isfinite(lat) & np.isfinite(lon) & (np.abs(lat) <= 90)
                & (np.abs(lon) <= 180) & np.isfinite(np.asarray(data["Time"], float)))
    states.set_state(flags, np.broadcast_to(bad_geo[..., None], temp.shape),
                     "bad_geolocation")
    # instrument statistical screen (swappable: see obs._screen), on the padded
    # data, before the range check as MATLAB
    if screen is not None:
        states.set_state(flags, screen(temp, np.asarray(data["Time"], float), lat, lon,
                                       **screen_settings), "statistical_outlier")
    with np.errstate(invalid="ignore"):
        implausible = outside_physical_range(
            temp, floor_is_bad=info.get("floor_is_bad", False))
        states.set_state(flags, implausible, "outside_physical_range")
    if not settings["keep_outliers"]:
        temp[states.no_value_mask(flags)] = np.nan
    data["Temp"] = temp
    temp = None  # (only data holds it now)
    if padded:
        keep = _requested_rows(data, settings)
        for name in _along_track_names(data):
            data[name] = np.take(data[name], keep, axis=1 if np.ndim(data[name]) > 1
                                 else 0)
        flags = flags[:, keep]
        lat, lon = data["Lat"], data["Lon"]
    warn_if_nothing_in_range(settings, int(np.shape(data["Lat"])[1]), stacklevel=3,
                             what="granules (selected whole, by their mean time)")
    # scans of implausible width (against the instrument's nominal width, so
    # the same whatever else is loaded)
    narrow = ~plausible_width(np.asarray(lat, float), np.asarray(lon, float),
                              geometry["scan_width_km"])
    if narrow.any():
        states.set_state(flags, np.broadcast_to(narrow[None, :, None], flags.shape),
                         "bad_geolocation")
        if not settings["keep_outliers"]:
            data["Temp"] = np.where(narrow[None, :, None], np.nan, data["Temp"])
    if (settings["scalar_time"] and settings["time_handling"] == "strict"
            and data["Lat"].shape[1] == 0):
        warnings.warn("A single time_range value with time_handling='strict' selects "
                      "only granules whose mean time is exactly that instant, and none "
                      "were found. Use 'fuzzy' (default) or two times.", stacklevel=3)
    if settings["time_range"] is None:  # granules given: record their times
        t = data["Time"]
        settings["time_range"] = ((np.nanmin(t), np.nanmax(t)) if t.size
                                  else (np.nan, np.nan))

    # segments: break where successive rows are more than max_row_gap_seconds
    # apart (GEOMETRY: AIRS 180 s, as its daily files store times as float32;
    # IASI and CrIS 12 s, 1.5 scans of 8 s, as their rows step by 0 or 8 s
    # apart from gaps, e.g. 12.3 and 19 s on SNPP 2016-01-17), so a missing
    # scan splits the swath instead of being bridged by the regridding. Each
    # row's time is its median, so one stray pixel time (up to 600 s off is
    # kept) cannot fake a gap.
    n_rows = lat.shape[1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        row_time = np.nanmedian(np.asarray(data["Time"], float), axis=0)
    gap = np.diff(row_time) * 86400 > geometry["max_row_gap_seconds"]
    # and around scans that cannot be placed (any position or time missing)
    good = placeable(data["Lat"], data["Lon"], data["Time"], geometry["scan_width_km"])
    gap |= good[1:] != good[:-1]
    data["Segment"] = 1.0 + np.concatenate([[0.0], np.cumsum(gap)]) if n_rows else (
        np.empty(0))

    # native levels within height_range (3-D products; a 2-D product's last
    # dimension is channels)
    if settings["product"] == "3d":
        z = np.asarray(data["Alt"], dtype=float).ravel()
        if settings["height_range"] is not None:
            low, high = settings["height_range"]
            keep = (z >= low) & (z <= high)
            if not keep.all():  # (all kept: no copy of the whole swath)
                data["Temp"], flags = data["Temp"][..., keep], flags[..., keep]
            z = z[keep]
        data["Alt"] = z

    # rows entering the latitude/longitude box (native positions)
    (la0, la1), (lo0, lo1) = settings["lat_range"], settings["lon_range"]
    whole = (min(la0, la1), max(la0, la1), min(lo0, lo1), max(lo0, lo1)) == (
        -90, 90, -180, 180)  # (as the limb loader: (180, -180) is the globe too)
    if not whole and n_rows:
        inside = in_box(data["Lat"], data["Lon"], (la0, la1), (lo0, lo1))
        keep = np.flatnonzero(np.any(inside, axis=0))
        for name in _along_track_names(data):
            data[name] = np.take(data[name], keep, axis=1 if data[name].ndim > 1
                                 else 0)
        flags = flags[:, keep]
        # a new segment wherever rows were left out between kept rows (Q14)
        if keep.size:
            broken = (np.diff(keep) > 1) | (np.diff(data["Segment"]) != 0)
            data["Segment"] = 1.0 + np.concatenate([[0.0], np.cumsum(broken)])

    if settings["day_night"]:
        data["DayNight"] = day_retrieval(data["Time"], data["Lat"], data["Lon"],
                                         datenum=True)
    data["Flags"] = {"Temp": flags}
    return data, settings


# supporting functions


def _prepare(time_range, instrument, options):
    """Check the arguments; return (settings, inst_info, info)."""
    check_flags(options, ("keep_outliers", "day_night", "file_source", "date_warning",
                          "verbose"))
    check_time_handling(options)
    if options["sampled_from"] is not None and not isinstance(options["sampled_from"],
                                                              str):
        raise TypeError("sampled_from must be text naming the model, or None.")
    name = find_instrument(instrument, INSTRUMENTS)
    info = INSTRUMENTS[name]
    product = str(options["product"]).lower()
    if product not in info["products"]:
        raise NotImplementedError(f"{name} product {product!r} is not available "
                                  f"yet (available: {', '.join(info['products'])}).")
    _screen.resolve(options["screen"], info["screen"])  # (checks the choice)
    channels = options["channels"]
    if channels is not None and (isinstance(channels, str)
                                 or not all(isinstance(c, str) for c in channels)):
        raise TypeError("channels must be a list of channel names.")
    if name == "CrIS":
        _nadir_cris.satellite_code(options["satellite"])  # (checks the name)
    elif options["satellite"] is not None:
        raise TypeError(f"satellite applies to CrIS only, not {name}.")
    # (names of the private layers' arrays, loader's and gridder's, and of the
    # outputs, which an extra file variable must not take)
    reserved = ({"Lat", "Lon", "Time", "Temp", "Alt", "Granule", "Day", "SourceFile",
                 "SourceRow", "Segment", "DayNight", "Flags", "DistAlong", "DistCross",
                 "Spacing", "TrackLat", "TrackLon", "Channel", "ChannelName",
                 "DerivedVars", "BTPert", "BTVar", "l1_time", "l1_lat", "l1_lon",
                 "ret_temp", "ret_z", "time", "lat", "lon", "dx", "dy",
                 "distance_along", "distance_cross"}
                | set(_ATTRS) | {"brightness_temperature_perturbation",
                                 "brightness_temperature_variance",
                                 "original_files", "original_file_version"})
    additional = check_additional_vars(options, reserved)
    if additional and product == "2d":  # (2-D readers: channel groups only)
        raise TypeError(f"additional_vars is not supported for {name} 2-D: its "
                        "file variables are the channel groups (channels option).")

    if not all(-90 <= float(x) <= 90 for x in options["lat_range"]):
        raise ValueError("lat_range must be within [-90, 90].")
    granules = options["granules"]
    if granules is not None:
        checked = []
        for d, g in granules:
            if float(g) != int(g) or not 1 <= int(g) <= 240:
                raise ValueError(f"Granule numbers run from 1 to 240 (1-based), not "
                                 f"{g!r}.")
            checked.append((int(np.floor(to_datenums(d)[0])), int(g)))
        granules = list(dict.fromkeys(checked))  # (each granule once, in order)
        expanded, scalar = None, False
    else:
        if time_range is None:
            raise ValueError("Give time_range, or granules.")
        raw = to_datenums(time_range)
        if options["date_warning"]:
            warn_if_no_data(raw, name, info["time_range"], stacklevel=3)
        expanded, scalar = expand_time_range(raw, options["time_handling"])

    height_range = options["height_range"]
    if height_range is None and product == "3d":  # (the instrument's trusted range)
        height_range = TRUSTED_HEIGHT_KM.get(name)
    settings = dict(options, instrument=name, product=product, granules=granules,
                    time_range=expanded, scalar_time=scalar,
                    height_range=(None if height_range is None
                                  else tuple(float(h) for h in height_range)),
                    lat_range=tuple(float(x) for x in options["lat_range"]),
                    lon_range=check_lon_range(options["lon_range"]),
                    additional_vars=list(additional))
    reader = info["reader"]
    if isinstance(reader, dict):  # a reader per product
        reader = reader[product]
    kind = info.get("dataset_kind", {}).get(product, "raw")
    inst_info = {"inst": name, "reader": reader}
    inst_info["path"] = (str(options["file_path"]) if options["file_path"] is not None
                         else str(dataset_dir(info["dataset"], kind,
                                              must_exist=False)))
    if not os.path.isdir(inst_info["path"]):
        given = "file_path" if options["file_path"] is not None else (
            f"the data root and datasets.toml ({info['dataset']} {kind})")
        raise FileNotFoundError(f"The {name} data folder {inst_info['path']} does not "
                                f"exist (from {given}; see atmosgw.curate.paths).")
    settings["data_path"] = inst_info["path"]
    return settings, inst_info, info


def _granule_label(entry):
    """'<day> granule g' at the start of a files_not_found entry, else entry."""
    match = re.match(r"^(\S+ granule \d+)(?=$| |:)", entry)
    return match.group(1) if match else entry


def _with_neighbours(granules, minutes=5.0):
    """The granules plus enough on each side to cover minutes (6 min a granule, at
    least one), as padding for the screen window.
    """
    out = set(granules)
    k = max(1, int(np.ceil(minutes / 6.0)))
    for day, g in granules:
        for step in [s for s in range(-k, k + 1) if s]:
            d, n = day, g + step
            while n < 1:
                d, n = d - 1, n + 240
            while n > 240:
                d, n = d + 1, n - 240
            out.add((d, n))
    return sorted(out)


def _requested_rows(data, settings):
    """Indices of the along-track rows of the granules actually requested."""
    key = np.asarray(data["Day"]) * 1000 + np.asarray(data["Granule"])
    if settings["granules"] is not None:
        wanted = [d * 1000 + g for d, g in settings["granules"]]
        return np.flatnonzero(np.isin(key, wanted))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        row_time = np.nanmean(np.asarray(data["Time"], float), axis=0)
    ids, inverse = np.unique(key, return_inverse=True)
    sums = np.bincount(inverse, weights=np.nan_to_num(row_time))
    counts = np.bincount(inverse, weights=np.isfinite(row_time).astype(float))
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = sums / counts
    t0, t1 = settings["time_range"]
    return np.flatnonzero(((mean >= t0) & (mean <= t1))[inverse])


def _along_track_names(data):
    """Names of the arrays with an along-track dimension."""
    n = data["Lat"].shape[1]
    names = []
    for name, value in data.items():
        if name in ("Flags", "Alt", "Channel", "ChannelName", "DerivedVars"):
            continue
        shape = np.shape(value)
        if (len(shape) >= 2 and shape[1] == n) or (len(shape) == 1 and shape[0] == n):
            names.append(name)
    return names


_ATTRS = {
    **COORD_ATTRS,
    "temperature": {"units": "K", "standard_name": "air_temperature",
                    "origin": "retrieved", "ancillary_variables": "temperature_flag"},
    "brightness_temperature": {"units": "K", "long_name": "brightness temperature",
                               "origin": "measured",
                               "ancillary_variables": "brightness_temperature_flag"},
    "channel_wavenumber": {"units": "cm-1", "long_name": "channel centre wavenumber"},
    "granule": {"long_name": "granule number within its day (1-based)"},
    "granule_day": {"long_name": "day of the granule"},
    "segment": {"long_name": "unbroken stretch of the swath (1-based)"},
    "source_file": {"long_name": "index into original_files (1-based)"},
    "source_row": {"long_name": "nearest along-track row within its granule "
                                "(1-based)"},
    "day_retrieval": {"long_name": "1: retrieval's day set-up (solar zenith "
                                   "angle < 96 degrees), 0: night"},
}


def _to_dataset(data, settings, call=None):
    """Arrange the arrays as a Dataset in the swath format."""
    ac = ("along_track", "cross_track")
    flags = data["Flags"]["Temp"].transpose(1, 0, 2)
    sampled = settings.get("sampled_from")
    if sampled:  # (a model sampled as the instrument: every value derived)
        flags = flags.copy()  # (data["Flags"] is left as it was)
        states.set_state(flags, np.isfinite(np.asarray(data["Temp"], dtype=float)
                                            .transpose(1, 0, 2)), "derived")
    three_d = settings["product"] == "3d"
    # the main variable: temperature on levels (3-D), or brightness temperature
    # (2-D), with a channel dimension unless there is one channel and no list
    main = "temperature" if three_d else "brightness_temperature"
    if three_d:
        main_dims = ac + ("level",)
    elif data["Temp"].shape[2] == 1 and "Channel" not in data:
        main_dims = ac
        flags = flags[..., 0]
    else:
        main_dims = ac + ("channel",)

    t = swap_along_cross  # [cross x along (x ...)] -> [along x cross (x ...)]

    def times(x):
        return datenum_to_datetime(np.asarray(x, dtype=float), "us")

    v = {
        "latitude": (ac, t(data["Lat"]).astype(np.float64)),
        "longitude": (ac, t(data["Lon"]).astype(np.float64)),
        "time": (ac, times(t(data["Time"]))),
        main: (main_dims, t(data["Temp"]).astype(np.float32).reshape(
            flags.shape)),
        f"{main}_flag": (main_dims, flags, states.flag_attrs()),
        "granule": (("along_track",), np.asarray(data["Granule"]).astype(np.int32)),
        "granule_day": (("along_track",), times(data["Day"])),
        "segment": (("along_track",), np.asarray(data["Segment"]).astype(np.int32)),
    }
    if not three_d and "ChannelName" in data and main_dims[-1] == "channel":
        v["channel_name"] = (("channel",), np.asarray(data["ChannelName"], dtype=str),
                             {"long_name": "channel or channel group"})
    # variables the files provide already derived (e.g. a producer's
    # perturbation): the main variable's states, plus "derived"
    derived_outputs = []
    for key, spec in data.get("DerivedVars", {}).items():
        out = spec["output"]
        value, dflag = derived_variable(t(data[key]), flags, settings["keep_outliers"])
        v[out] = (main_dims, value, {"units": spec["units"],
                                     "long_name": spec["long_name"],
                                     "origin": "derived",
                                     "ancillary_variables": f"{out}_flag",
                                     "comment": spec["comment"]})
        v[f"{out}_flag"] = (main_dims, dflag, states.flag_attrs())
        derived_outputs.append(out)
    if three_d:
        v["altitude"] = (("level",), np.asarray(data["Alt"], dtype=np.float64))
    elif "Channel" in data:
        v["channel_wavenumber"] = (("channel",), np.asarray(data["Channel"],
                                                           dtype=np.float64))
    if settings["file_source"]:
        v["source_file"] = (("along_track",),
                            np.asarray(data["SourceFile"]).astype(np.int32))
        v["source_row"] = (("along_track",),
                           np.asarray(data["SourceRow"]).astype(np.int32))
    if settings["day_night"]:
        v["day_retrieval"] = (ac, t(data["DayNight"]).astype(np.float32))
    for name in settings["additional_vars"]:
        if name not in data and np.size(data["Lat"]) == 0:
            # (no file read, so its shape is not known: taken as one value per pixel)
            value = np.empty(np.shape(data["Lat"]))
        else:
            value = np.asarray(data[name])
        if value.ndim >= 2 and value.shape[:2] == np.shape(data["Lat"]):
            v[name] = (ac + tuple(f"{name}_dim{d}" for d in range(2, value.ndim)),
                       t(value))
    ds = xr.Dataset({k: (val[0], val[1], val[2] if len(val) > 2 else
                         dict(_ATTRS.get(k, {}))) for k, val in v.items()})
    # where each variable comes from, from the readers' record (as limb)
    for name, out in (("Lat", "latitude"), ("Lon", "longitude"), ("Time", "time"),
                      ("Alt", "altitude"), ("Temp", main)):
        if out in ds:
            ds[out].attrs.update(record_attrs(name, settings["record"]))
    if settings["file_source"]:
        ds = ds.assign_coords(
            original_files=("file", np.array(settings["files_read"], dtype=str)),
            original_file_version=("file", np.array(file_versions(
                settings["record"], settings["files_read"]), dtype=str),
                {"long_name": "data version stated by each file"}))

    info = INSTRUMENTS[settings["instrument"]]
    tracked = [n for n, s in FORMATS["swath"]["variables"].items() if s.get("tracked")]
    availability = {n: ("not_in_files" if n in info["not_in_files"]
                        else "not_requested") for n in tracked if n not in ds}
    # the measured quantities (format version 2): no winds from these
    # instruments; the retrievals' files have no pressure; brightness
    # temperatures (2-D) are not temperature
    for name in ("temperature", "pressure") + WIND_NAMES:
        if name in availability:
            availability[name] = ("not_in_files" if name == "pressure" and three_d
                                  else "not_measured")
    availability[f"{main}_uncertainty"] = "not_provided"
    for out in derived_outputs:
        availability[f"{out}_uncertainty"] = "not_provided"
    flags_by_variable = {main: flags, **{out: v[f"{out}_flag"][1]
                                         for out in derived_outputs}}
    if three_d and call is not None:  # (the height_range used, default resolved)
        call = dict(call, height_range=settings["height_range"])
    common = load_attrs(settings, call, "atmosgw.curate.obs.load_nadir_sounders")
    # what was done to the files before loading, as the readers record it
    preprocessing = "; ".join(sorted(settings["record"].get("preprocessing", ())))
    if sampled:  # (added to any comment the variable already has)
        label = f"a model sampled as {settings['instrument']}: {sampled}"
        earlier = ds[main].attrs.get("comment")
        ds[main].attrs.update(origin="derived",
                              comment=f"{earlier}; {label}" if earlier else label)
    ds.attrs = {
        "format": "swath", "format_version": FORMATS["swath"]["version"],
        "instrument": settings["instrument"], "product": settings["product"],
        "characterisation": info["characterisation"][settings["product"]],
        "data": ("sampled" if sampled else "preprocessed" if preprocessing
                 else "raw"),
        "preprocessing": preprocessing,
        "time_range": common.pop("time_range"),
        "availability": states.format_availability(availability),
        **common,
        "state_counts": states.counts_text(flags_by_variable),
        "spatial_dims": "along_track cross_track" + (" level" if three_d else ""),
        "geolocation": "native pixel positions",
        "screen": settings["screen_text"],
    }
    if sampled:
        ds.attrs["sampled_from"] = str(sampled)
    if settings["instrument"] == "CrIS":
        code = _nadir_cris.satellite_code(settings.get("satellite"))
        ds.attrs["satellite"] = "NOAA-20" if code == "j1" else "SNPP"
    return ds


load_nadir_sounders.__doc__ = __doc__

__all__ = ["load_nadir_sounders", "INSTRUMENTS"]
