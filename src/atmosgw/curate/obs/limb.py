"""
Load limb-sounder and other profile data in the common "profile" format.

``load_limb_sounders(time_range, instrument, **options)`` -> ``xarray.Dataset``
of [profile x level] on each profile's own (native) levels, outliers removed.
``grid_limb_sounders`` puts them on a common height scale. Port of the MATLAB
``get_limbsounders`` (uobGravWaves/MultiInstrumentFunctions, 78eef78); AIRS and
IASI are loaded by ``load_nadir_sounders``. Files to point at and
per-instrument behaviour: docs/instruments.md; variables, states and
attributes: docs/formats.md; differences from MATLAB: docs/matlab_differences.md.

``time_range``: one time (that day) or two (start, end), as ``datetime64``,
ISO strings or ``datetime``. Numbers (MATLAB datenums) and impossible dates
such as "2022-01-34" are refused (use ``matlab_time.datenum_to_datetime`` or
``matlab_time.make_datetime``).

``instrument`` (any case): "ACE", "GNSS", "HIRDLS", "MIPAS", "MLS", "SABER",
"SOFIE", "ALOMAR", "LIMS", "ROMEX", "Aeolus" (``hlos_wind`` instead of
``temperature``, product "hlos_wind"), "Sampler" (output of the Wright and
Hindley (2018, https://doi.org/10.5194/acp-18-13703-2018) sampler) or "Misc"
(your own day files, MAT or netCDF: docs/extending.md).
ALOMAR is better loaded with ``load_time_height`` (a UserWarning says so).

Options (type, default):

- ``keep_outliers`` (bool, False): keep values that would be removed; their
  states are still set. Out-of-range positions are NaN regardless.
- ``height_range`` ((min, max) km, None): points outside are NaN in every
  variable (``outside_requested_range``); levels with no height inside are
  dropped. None keeps every native level, including any below 0 km.
- ``lat_range`` ((min, max), (-90, 90)), ``lon_range`` ((west, east),
  (-180, 180)): keep profiles with at least one level whose native position is
  in both. ``lon_range`` runs east from its first value, in any convention
  ((170, -170) and (170, 190) cross the dateline); 360 degrees or wider is the
  whole globe. Profiles with no position are dropped.
- ``time_handling`` (str, "fuzzy"): see below.
- ``verbose`` (bool, False): print progress.
- ``additional_vars`` (list of str, ()): extra variables, by their names in the
  files. A 3-D one gets a third dimension ``<name>_dim2``; a MATLAB table (e.g.
  GNSS ``MetaData``) becomes ``<name>_<column>`` along ``profile``.
- ``date_warning`` (bool, True): warn about dates with no data, files not
  found or empty, and no profiles in the times asked for (the attributes
  record them either way).
- ``pw_fit`` (None, "hindley23", "ern18" or "pwgrid"): also fit planetary waves and add
  ``temperature_pw`` (dimension ``mode``) and ``temperature_residual``. GNSS, HIRDLS,
  MLS and SABER. "hindley23": zonal waves 1-9 and the mean, fitted daily (modes:
  waves 1-9, the last with the mean). "ern18": the Ern et al. (2018, ESSD 10, 857,
  https://doi.org/10.5194/essd-10-857-2018) method: zonal waves 0-6 fitted in
  longitude and time over a 31-day window, then
  stationary waves for ascending and descending orbits separately (tides), then
  the strongest oscillation with vertical wavelength >= 40 km in each profile
  (modes: planetary waves, tides, long vertical); live only; tides need
  orbit nodes, so GNSS needs ``pw_options={"tides": False}``. "pwgrid": the zonal
  mean and waves 1-3, fitted daily to 20-degree longitude bin means in 5-degree
  latitude bands (modes: mean, waves 1-3); live only. The fit always
  uses all latitudes and longitudes and the default screening, also reading the
  data needed outside ``time_range``. Points whose fit is badly constrained are
  NaN (``not_computed``).
- ``pw_mode`` ("live" or "saved"): "live" fits now; "saved" ("hindley23" only)
  reads files made by ``save_planetary_waves`` (an error if a day is missing or
  was fitted with other settings). Misc, "saved" only: read MATLAB-made
  "Hindley23" MAT-files that hold these variables.
- ``pw_options`` (dict, None): "hindley23": ``fwhm`` ((4, 2, 1): degrees latitude,
  km, days), ``interval_hours`` (24: time between fits; must divide 24). "ern18":
  see ``atmosgw.curate.obs._limb_ernfit.DEFAULTS``; "pwgrid":
  ``_limb_gridfit.DEFAULTS``.
- ``ignore_non_modal`` (bool, False): pass through ``additional_vars`` that are
  not per point, profile or level, unprocessed (dimensions ``<name>_dim0``...).
- ``file_source`` (bool, False): also return ``source_profile`` and
  ``source_file`` (1-based) and ``original_files`` (with
  ``original_file_version``).
- ``misc_path`` (str or Path, None), ``misc_identifier`` (str, ""): Misc only:
  folder, and text in the file names before the date.
- ``file_path`` (str or Path, None): read the instrument's files from this
  folder instead of the data root.
- ``sample_path`` (str or Path, None): Sampler only: folder of the output.
- ``sampled_from`` (str, None): the model the data were sampled from (``data``
  "sampled", ``origin`` "derived"); Sampler output is always so labelled.
- ``instrument_qc`` (bool, True): apply the provider's screening where
  implemented (MLS, SOFIE, ROMEX, Aeolus): failures are ``instrument_flag``,
  removed unless ``keep_outliers``. HIRDLS negative-precision and MLS
  precision <= 0 values are kept, marked ``a_priori_dominated``; MLS files
  missing a quality field are marked ``qc_incomplete`` (kept). The rule
  applied is in the variable's ``comment``.
- ``aeolus_channel`` (str, "rayleigh"): Aeolus only: "rayleigh"
  (Rayleigh-clear) or "mie" (Mie-cloudy).
- ``saber_files`` (str, "monthly"): SABER only: "monthly" or "orbit" (per-orbit
  Level 2A files: same profiles and values, plus levels at 155-158 km without
  temperature and more ``additional_vars``; ``*_top`` variables are refused).
- ``line_of_sight`` (bool, False): load what ``sample_model`` needs for the
  line of sight. HIRDLS, MLS, GNSS: adds the file variable
  (``ViewDirectionAtNominalAltitude``, ``LineOfSightAngle``, ``Azim``). SABER:
  computes ``line_of_sight_azimuth`` (degrees clockwise from north, 0-360, from the
  tangent point towards the satellite, at the level nearest 35 km, repeated
  over levels; NaN where fewer than 8 profiles lie within +-900 s along the
  track) and ``yaw_mode`` (1 north-viewing, -1 south-viewing, 0
  undetermined). Files up to an hour beyond ``time_range`` are read for this
  and appear in ``files_read``.
- ``mls_height`` (str, None): MLS only: source of the level heights. "gph"
  (default): the same day's ML2GPH geopotential height, converted to geometric
  height [C-R4], per profile; days or profiles without usable GPH fall back to
  "hydrostatic", with a warning. "hydrostatic": integrated from the
  temperature profile from a monthly, latitude-dependent 100 hPa anchor
  (absolute heights uncertain by about 0.2 km). "pressure": standard-atmosphere
  heights of the pressure levels, the same for every profile. "gph" changes MLS
  values at fixed heights by up to about 6 K rms at 40 km; "pressure" reproduces earlier
  results (Q23). With "gph" or "hydrostatic", ``altitude_source`` records each
  point's source (1 product, 2 hydrostatic, 3 product at a point failing the
  MLS screening, 4 hydrostatic through such a point) and a temperature with
  no height is ``instrument_flag`` (NaN without ``instrument_qc``).

``time_handling`` (both ends included; profiles selected by mean time):
"fuzzy": one time means its whole day; two times are used as given, but an end
at exactly midnight includes that day. "generous": whole days, from the start
of the first to the end of the last. "strict": exactly the times given (one
time selects only profiles at that instant). "End of a day" is 1e-8 day before
the next midnight, as MATLAB.

Output: ``latitude``, ``longitude`` ([-180, 180]), ``time`` (to the nearest
ms), ``altitude`` (km), ``pressure`` (hPa; estimated from height with the US
Standard Atmosphere [C-R1] where the files have none, ``origin`` "derived" or
"mixed"), ``temperature`` (K), all (profile, level). Removed points (bad
position, temperature < 100 K or > 400 K below 100 km, provider QC) are NaN in
every variable but ``altitude``, so that ``grid_limb_sounders`` does not
interpolate across them (Q13). With no profiles, ``profile`` has length 0.
"""

import math
import os
import warnings

import numpy as np
import pandas as pd
import xarray as xr

from atmosgw.curate.data import states
from atmosgw.curate.data.formats import FORMATS, WIND_NAMES
from atmosgw.curate.matlab_time import datenum, datenum_to_datetime
from atmosgw.curate.obs import (
    _limb_ace_gnss,
    _limb_aeolus,
    _limb_alomar,
    _limb_ernfit,
    _limb_gridfit,
    _limb_hirdls,
    _limb_lims,
    _limb_mipas,
    _limb_mls,
    _limb_mls_height,
    _limb_pwdata,
    _limb_pwfit,
    _limb_romex,
    _limb_saber,
    _limb_saber_orbit,
    _limb_sampler,
    _limb_sofie,
    _saber_los,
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
from atmosgw.curate.obs._limb_tools import ESTIMATED_PRES
from atmosgw.curate.paths import dataset_dir
from atmosgw.curate.profiles import (
    OUTPUT_NAMES,
    clip_to_height_range,
    mask_points,
    profiles_in_box,
    select_profiles,
    state_flags,
)

SABER_FILES = ("monthly", "orbit")  # the choices of saber_files
_FAR = datenum(9999, 999, 999)  # "still running" in the MATLAB table
# reader masks of qualified states (values kept): reader name -> state
_READER_QUALIFIED = {"APrioriDominated": "a_priori_dominated",
                     "QcIncomplete": "qc_incomplete",
                     "PositionFromRef": "position_estimated"}

# instruments, with the dates and heights they have data for, and their reader
# (None: not ported; every instrument has a reader now). Heights are for
# information only, as in MATLAB. Start dates checked 2026-12-07: SABER the
# first CDAWeb Level 2A day; GNSS and ALOMAR the first day in the local files.
INSTRUMENTS = {
    "ACE": {"time_range": (datenum(2004, 1, 35), _FAR), "height_range": (18, 125),
            "reader": _limb_ace_gnss},
    "Aeolus": {"time_range": (datenum(2018, 9, 1), datenum(2023, 5, 2)),
               "height_range": (0, 30), "reader": _limb_aeolus,
               # (winds, not temperature: the main variables and the product)
               "variables": ("HLOS", "HLOSErr", "LOSAz"), "product": "hlos_wind",
               # (for grid_limb_sounders: its default height scale misses them)
               "default_grid_warning": (
                   "Aeolus winds lie mostly below 18 km, the bottom of the default "
                   "height_scale (18 to 60 km): pass height_scale (e.g. "
                   "np.arange(0, 25.5, 0.5)), or use the native levels.")},
    "ALOMAR": {"time_range": (datenum(2003, 1, 2), _FAR), "height_range": (0, 80),
               "reader": _limb_alomar},
    "GNSS": {"time_range": (datenum(2001, 5, 19), _FAR), "height_range": (0, 40),
             "reader": _limb_ace_gnss,
             # (the files are not the provider's raw data)
             "preprocessing": "AWS open-data profiles merged by "
                              "scripts/make_gnss_ro.py: interpolated onto 0-40 km "
                              "every 0.2 km, one copy per occultation"},
    "HIRDLS": {"time_range": (datenum(2005, 1, 29), datenum(2008, 1, 77)),
               "height_range": (0, 80), "reader": _limb_hirdls},
    "LIMS": {"time_range": (datenum(1978, 10, 25), datenum(1979, 5, 28)),
             "height_range": (0, 80), "reader": _limb_lims},
    "MIPAS": {"time_range": (datenum(2002, 7, 2), datenum(2012, 4, 8)),
              "height_range": (0, 80), "reader": _limb_mipas},
    "MLS": {"time_range": (datenum(2004, 1, 275), _FAR), "height_range": (0, 100),
            "reader": _limb_mls},
    "ROMEX": {"time_range": (datenum(2022, 9, 1), datenum(2022, 11, 30)),
              "height_range": (10, 60), "reader": _limb_romex},
    "SABER": {"time_range": (datenum(2002, 1, 25), _FAR), "height_range": (0, 120),
              "reader": _limb_saber,
              # (saber_los: one value per profile, repeated over its levels here
              # and over the grid's levels by grid_limb_sounders)
              "per_profile": ("LOSAz", "YawMode")},
    "SOFIE": {"time_range": (datenum(2007, 1, 135), _FAR), "height_range": (10, 110),
              "reader": _limb_sofie},
    "Sampler": {"time_range": (-_FAR, _FAR), "height_range": (-9999, 9999),
                "reader": _limb_sampler},
    "Misc": {"time_range": (-_FAR, _FAR), "height_range": (-9999, 9999),
             "reader": _limb_ace_gnss},
}

# the data variables of the profile format (each gets a state flag)
_DATA_VARIABLES = ("temperature", "pressure", "temperature_residual",
                   "temperature_pw", "hlos_wind")
# product name, for the attributes (proposal: one product, temperature
# profiles, for every limb instrument)
_PRODUCT = "temperature"

_ATTRS = {
    **{k: COORD_ATTRS[k] for k in ("latitude", "longitude", "time")},
    "temperature": {"units": "K", "standard_name": "air_temperature"},
    "temperature_residual": {"units": "K",
                             "long_name": "temperature minus planetary waves"},
    "temperature_pw": {"units": "K", "long_name": "planetary-wave temperature"},
    "hlos_wind": {"units": "m s-1", "long_name": "horizontal line-of-sight wind",
                  "sign_convention": _limb_aeolus.SIGN_CONVENTION},
    "hlos_wind_uncertainty": {
        "units": "m s-1", "long_name": "uncertainty of hlos_wind",
        "uncertainty_kind": "unknown", "uncertainty_source": "HLOSErr",
        "comment": "the provider's HLOS error estimate, as distributed (the kind "
                   "of uncertainty is not stated in the files)"},
    "temperature_uncertainty": {"units": "K",
                                "long_name": "uncertainty of temperature"},
    "line_of_sight_azimuth": {"units": "degree",
                              "long_name": "azimuth of the line of sight, as in "
                                           "the files"},
    "pressure": {"units": "hPa", "standard_name": "air_pressure"},
    "altitude": COORD_ATTRS["altitude"],
    "altitude_source": {
        "long_name": "where the point's height comes from (MLS mls_height): "
                     "1 ML2GPH product, 2 hydrostatic from temperature, 3 ML2GPH "
                     "product at a point failing the screening rules, 4 hydrostatic "
                     "through a temperature failing them"},
    "source_profile": {"long_name": "profile number in the source file (1-based)"},
    "source_file": {"long_name": "index into original_files (1-based)"},
}


def load_limb_sounders(
    time_range,
    instrument,
    *,
    keep_outliers=False,
    height_range=None,
    lat_range=(-90, 90),
    lon_range=(-180, 180),
    time_handling="fuzzy",
    verbose=False,
    additional_vars=(),
    date_warning=True,
    pw_fit=None,
    pw_mode="live",
    pw_options=None,
    ignore_non_modal=False,
    file_source=False,
    misc_path=None,
    misc_identifier="",
    file_path=None,
    sample_path=None,
    instrument_qc=True,
    aeolus_channel="rayleigh",
    saber_files="monthly",
    line_of_sight=False,
    sampled_from=None,
    mls_height=None,
):
    # (the module docstring, so that help(load_limb_sounders) shows it all)
    options = {k: v for k, v in locals().items() if k not in ("time_range",
                                                              "instrument")}
    call = {"time_range": time_range, "instrument": instrument, **options}
    if isinstance(instrument, str) and instrument.lower() == "alomar":
        warnings.warn(
            "ALOMAR is a lidar at a fixed site: load_time_height(time_range, "
            "'ALOMAR') gives it as a [time x level] series in the time_height "
            "format. load_limb_sounders still loads it as profiles, as MATLAB's "
            "get_limbsounders.",
            UserWarning, stacklevel=2,
        )
    data, settings = _load_limb_arrays(time_range, instrument, **options)
    ds = _to_dataset(data, settings, call)
    if settings["pw_mode"] is not None and ds.sizes["profile"] > 0:
        source = {k: options[k] for k in ("file_path", "saber_files", "mls_height")}
        fitter = {"hindley23": _limb_pwfit, "ern18": _limb_ernfit,
                  "pwgrid": _limb_gridfit}[settings["pw_fit"]]
        ds = fitter.add_waves(ds, settings["pw_mode"], options["pw_options"],
                              source, load_limb_sounders)
    return ds


def _load_limb_arrays(time_range, instrument, **options):
    """
    MATLAB get_limbsounders (OriginalZ), step for step: returns (data,
    settings). data: arrays with MATLAB names, datenum times;
    settings["state_masks"]: the points' states. Compared with MATLAB by tests.
    """
    settings, inst_info, reader = _prepare(time_range, instrument, options)
    verbose = settings["verbose"]

    # loading: instrument-specific, see the reader modules
    if verbose:
        print("--> Loading data")
    if settings["pw_files"]:
        var_names = ["Lat", "Lon", "Time", "Temp_Residual", "Temp_PW", "Pres", "Alt",
                     "SourceProf", "SourceFile"]
    else:
        # (the instrument's main variables: temperature, except for Aeolus winds)
        main = INSTRUMENTS[settings["instrument_name"]].get("variables", ("Temp",))
        var_names = ["Lat", "Lon", "Time", *main, "Pres", "Alt", "SourceProf",
                     "SourceFile"]
    # source indices are made only if asked for (MATLAB makes them, interpolates
    # them and drops them at the end; the other results are the same)
    if not settings["file_source"]:
        var_names = [name for name in var_names
                     if name not in ("SourceProf", "SourceFile")]
    var_names = var_names + list(settings["additional_vars"])
    # which pressures the reader estimated from height, point by point (for the
    # output's data states; not in the MATLAB, so taken out of data at the end)
    if "Pres" in var_names and reader in (_limb_ace_gnss, _limb_pwdata, _limb_aeolus):
        var_names = var_names + ["PresEstimated"]
    # the provider's own screening (MLS: its data quality document), point by
    # point, for the instrument_flag state (taken out of data below)
    # (MLS: its data quality document; SOFIE: the endorsed heights; HIRDLS:
    # values dominated by the a priori, kept but marked)
    if settings["instrument_qc"] and reader in (_limb_mls, _limb_sofie, _limb_aeolus,
                                                 _limb_romex):
        var_names = var_names + ["InstrumentBad"]
    if settings["instrument_qc"] and reader in (_limb_hirdls, _limb_mls):
        var_names = var_names + ["APrioriDominated"]
    # the providers' per-point precision, as temperature_uncertainty
    if reader in (_limb_hirdls, _limb_mls):
        var_names = var_names + ["TempErr"]
    if settings["instrument_qc"] and reader is _limb_mls:
        var_names = var_names + ["QcIncomplete"]
    # GNSS profiles placed at their reference point (position_estimated)
    if settings["instrument_name"] == "GNSS" and not settings["pw_files"]:
        var_names = var_names + ["PositionFromRef"]
    # MLS heights from the GPH product or the temperature: where each came from
    if reader is _limb_mls and settings["mls_height"] != "pressure":
        var_names = var_names + ["AltSource"]
    # saber_los: the azimuth needs each profile's neighbours along the track, so
    # profiles up to PAD_DAYS beyond the requested times are read, and the
    # azimuth is found on all of them before any selection (the selections below
    # then carry it with the profiles; the readers read the extra day if needed)
    read_settings = settings
    if settings["saber_los"]:
        low, high = min(settings["time_range"]), max(settings["time_range"])
        read_settings = dict(settings, time_range=(low - _saber_los.PAD_DAYS,
                                                   high + _saber_los.PAD_DAYS))
    data, file_list = reader.load(read_settings, inst_info, var_names)
    los = None  # (azimuth and yaw mode per profile, kept in step with the profiles)
    if settings["saber_los"]:
        _drop_padding_reports(inst_info, settings, reader)
        los = _saber_los.saber_los_profiles(data["Lat"], data["Lon"], data["Alt"],
                                            data["Time"])
    settings["record"] = record(inst_info)
    settings["files_read"] = list(file_list)
    warn_multiple_matches(settings, stacklevel=3)
    _limb_mls_height.warn_fallback(settings, stacklevel=3)
    # (GNSS files always hold several centres' versions; Misc and Sampler none)
    warn_mixed_versions(settings, stacklevel=3, exempt=("GNSS", "Misc", "Sampler"))
    warn_missing_files(settings, stacklevel=3)

    # variables not on the [profiles x levels] grid of Lat are left untouched
    # (only if ignore_non_modal; otherwise the readers have already refused them)
    skip = []
    if settings["ignore_non_modal"]:
        lat_shape = np.shape(data["Lat"])
        skip = [name for name, value in data.items()
                if not isinstance(value, pd.DataFrame)
                and np.shape(value)[:2] != lat_shape]

    # time range, by the mean time of each profile so profiles are not split
    mean_time = _nanmean_rows(data["Time"])
    keep = (mean_time >= settings["time_range"][0]) & (
        mean_time <= settings["time_range"][1])
    if not keep.all():  # (all kept: nothing to do, and no copy of everything)
        data = select_profiles(data, np.flatnonzero(keep), skip)
        if los is not None:
            los = tuple(x[keep] for x in los)
    span = None
    if np.any(np.isfinite(mean_time)):
        span = tuple(str(datenum_to_datetime(t, "ms"))[:19] for t in
                     (np.nanmin(mean_time), np.nanmax(mean_time)))
    warn_if_nothing_in_range(settings, int(keep.sum()), stacklevel=3, span=span)

    if (settings["scalar_time"] and settings["time_handling"] == "strict"
            and np.shape(data["Time"])[0] == 0):
        warnings.warn(
            "A single time_range value with time_handling='strict' selects only "
            "profiles at exactly that instant, and none were found. Use "
            "time_handling 'generous' or 'fuzzy' (default) to get the whole day.",
            stacklevel=3,
        )

    # (the ALOMAR reader always makes source indices: dropped here if not asked for)
    if not settings["file_source"]:
        data.pop("SourceProf", None)
        data.pop("SourceFile", None)

    # the provider's screening, and qualified states marked by the readers
    # (values kept): {state: mask}
    instrument_bad = data.pop("InstrumentBad", None)
    qualified = {state: np.asarray(data.pop(name), dtype=float) > 0.5
                 for name, state in _READER_QUALIFIED.items() if name in data}

    # clip to the height range: NaN outside it, then drop empty levels
    # (the points set to NaN are recorded for the data states, on the
    # levels kept, as clip_to_height_range chooses them)
    alt = np.asarray(data["Alt"])
    with np.errstate(invalid="ignore"):
        outside = ((alt < min(settings["height_range"]))
                   | (alt > max(settings["height_range"])))
    levels = np.flatnonzero(np.any(np.isfinite(alt) & ~outside, axis=0))
    # why points are bad (data states, recorded with keep_outliers too); raw
    # positions out of range, as Q13 (before longitudes are wrapped below,
    # which would make -200 160)
    masks = {"bad_geolocation": _bad_geolocation(data)[:, levels],
             "outside_requested_range": outside[:, levels]}
    if instrument_bad is not None:
        masks["instrument_flag"] = np.asarray(instrument_bad, float)[:, levels] > 0.5
    for state, mask in qualified.items():
        masks[state] = mask[:, levels]
    data = clip_to_height_range(data, data["Alt"], settings["height_range"], skip,
                                copy=False)  # (in place: memory)

    # positions out of range are no geolocation: latitude and longitude NaN
    # there, with keep_outliers too (the state is kept; keep_outliers keeps
    # the data values, not these positions)
    bad_geo = masks["bad_geolocation"]
    lon = np.array(data["Lon"], dtype=float)
    if bad_geo.any():
        data["Lat"] = np.where(bad_geo, np.nan, data["Lat"])
        lon[bad_geo] = np.nan
    # longitudes into [-180, 180]: the rest lie in -180..360, so only those
    # in (180, 360] move (by -360; as the single +-360 wrap before, for them)
    data["Lon"] = wrap_file_longitudes(lon)

    if verbose:
        print("--> Postprocessing")

    if "Temp" in data:
        masks["outside_physical_range"] = outside_physical_range(data["Temp"],
                                                                 data["Alt"])
    if not settings["keep_outliers"]:
        # NaN in every variable but height: a removed point keeps its height,
        # so that grid_limb_sounders does not interpolate across it (Q13)
        bad = np.logical_or.reduce([mask for state, mask in masks.items()
                                    if states.state(state).no_value])
        data = mask_points(data, bad, list(skip) + ["Alt"],
                           copy=False)  # (in place: memory)
        if verbose:
            print("----> Outliers removed")

    lat_range, lon_range = settings["lat_range"], settings["lon_range"]
    if (min(lat_range) != -90 or max(lat_range) != 90
            or min(lon_range) != -180 or max(lon_range) != 180):
        keep = profiles_in_box(data["Lat"], data["Lon"], lat_range, lon_range)
        data = select_profiles(data, np.flatnonzero(keep), skip)
        masks = select_profiles(masks, np.flatnonzero(keep))
        if los is not None:
            los = tuple(x[keep] for x in los)
        if verbose:
            print("----> Geographically filtered")

    if los is not None:  # (one value per profile: repeated over the levels)
        n_levels = np.shape(data["Lat"])[1]
        data["LOSAz"] = np.repeat(los[0][:, None], n_levels, axis=1)
        data["YawMode"] = np.repeat(los[1][:, None], n_levels, axis=1)

    if settings["file_source"]:
        data["OriginalFiles"] = list(file_list)

    settings["state_masks"] = masks  # (for the output's data states)
    estimated = data.pop("PresEstimated", None)
    settings["pres_estimated"] = (None if estimated is None else
                                  np.asarray(estimated, dtype=float) > 0.5)
    return data, settings


# supporting functions


# line_of_sight=True: the file variable sample_model reads (SABER: computed)
LINE_OF_SIGHT_VARS = {"HIRDLS": "ViewDirectionAtNominalAltitude",
                      "MLS": "LineOfSightAngle", "GNSS": "Azim"}


def _prepare(time_range, instrument, options):
    """Check the arguments; return (settings, inst_info, reader)."""
    check_flags(options, ("keep_outliers", "verbose", "date_warning",
                          "ignore_non_modal", "file_source",
                          "instrument_qc",
                          "line_of_sight"))
    check_time_handling(options)
    # (extras may not replace the loader's own variables: MATLAB names, output
    # names and flags, or the internal PresEstimated)
    reserved = (set(OUTPUT_NAMES) | set(OUTPUT_NAMES.values())
                | {"PresEstimated", "InstrumentBad", *_READER_QUALIFIED}
                | {f"{n}_uncertainty" for n in _DATA_VARIABLES})
    additional = check_additional_vars(options, reserved)

    # instrument: exact name, any case
    name = find_instrument(instrument, INSTRUMENTS,
                           " (for AIRS and IASI use load_nadir_sounders)")
    info = INSTRUMENTS[name]
    pw_fit, pw_mode = _check_pw_fit(options, name)
    pw_files = name == "Misc" and pw_mode is not None  # (MATLAB-made MAT-files)
    channel = str(options.get("aeolus_channel") or "rayleigh").lower()
    if channel not in _limb_aeolus.CHANNELS:
        raise ValueError(f"aeolus_channel must be one of "
                         f"{', '.join(_limb_aeolus.CHANNELS)}, not {channel!r}.")
    files_kind = str(options.get("saber_files") or "monthly").lower()
    if files_kind not in SABER_FILES:
        raise ValueError(f"saber_files must be one of {', '.join(SABER_FILES)}, "
                         f"not {options.get('saber_files')!r}.")
    if files_kind == "orbit":
        if name != "SABER":
            raise ValueError("saber_files='orbit' is for SABER only, not "
                             f"{name}.")
        _limb_saber_orbit.check_additional_vars(additional)
    if options["line_of_sight"]:
        if name != "SABER" and name not in LINE_OF_SIGHT_VARS:
            raise ValueError(f"line_of_sight=True is for "
                             f"{', '.join(['SABER', *LINE_OF_SIGHT_VARS])} only, "
                             f"not {name}.")
        if name in LINE_OF_SIGHT_VARS and LINE_OF_SIGHT_VARS[name] not in additional:
            additional = [*additional, LINE_OF_SIGHT_VARS[name]]
    sampled_from = options.get("sampled_from")
    if sampled_from is not None and not isinstance(sampled_from, str):
        raise TypeError("sampled_from must be text naming the model, or None.")
    mls_height = options.get("mls_height")
    if mls_height is not None:
        if (not isinstance(mls_height, str)
                or mls_height.lower() not in _limb_mls_height.HEIGHT_MODES):
            raise ValueError(f"mls_height must be one of "
                             f"{', '.join(_limb_mls_height.HEIGHT_MODES)} (or None), "
                             f"not {mls_height!r}.")
        mls_height = mls_height.lower()
        if name != "MLS":
            raise ValueError(f"mls_height is for MLS only, not {name}.")
    if mls_height is None:
        mls_height = "gph"

    if options["height_range"] is None:  # (default: every native level kept)
        height_range = (-np.inf, np.inf)
    elif not np.all(np.asarray(options["height_range"], dtype=float) >= 0):
        raise ValueError("height_range must be >= 0.")
    else:
        height_range = tuple(float(h) for h in options["height_range"])
    lat_range = tuple(float(x) for x in options["lat_range"])
    if not all(-90 <= x <= 90 for x in lat_range):
        raise ValueError("lat_range must be within [-90, 90].")
    lon_range = check_lon_range(options["lon_range"])  # (any convention)

    # times: datenums inside, so the MATLAB time rules apply exactly
    raw = to_datenums(time_range)
    # (no earliest date, unlike MATLAB's 1979 check: Misc files may be older;
    # dates outside an instrument's record only warn, below)
    if options["date_warning"]:
        warn_if_no_data(raw, name, info["time_range"], stacklevel=3)
    expanded, scalar = expand_time_range(raw, options["time_handling"])

    settings = dict(options, instrument=name, instrument_name=name,
                    pw_files=pw_files, pw_fit=pw_fit,
                    pw_mode=None if pw_files else pw_mode,
                    aeolus_channel=channel, saber_files=files_kind,
                    sampled_from=sampled_from, mls_height=mls_height,
                    time_range=expanded, scalar_time=scalar, height_range=height_range,
                    lat_range=lat_range, lon_range=lon_range,
                    additional_vars=list(additional),
                    saber_los=bool(options["line_of_sight"]) and name == "SABER")

    # where the files are
    inst_info = {"path": "", "identifier": "", "inst": name}
    reader = info["reader"]
    # (with file_path given, the data root is not needed, so is not looked up)
    if name not in ("Misc", "Sampler") and options["file_path"] is None:
        kind = "orbit" if files_kind == "orbit" else "raw"
        try:
            inst_info["path"] = str(dataset_dir(name, kind, must_exist=False))
        except KeyError as error:
            raise ValueError(f"No {kind} data are defined for {name}.") from error
    if files_kind == "orbit":
        reader = _limb_saber_orbit
    if pw_files:
        settings["instrument"] = "HindleyPWs"
        reader = _limb_pwdata
    if name == "Misc":
        if options["misc_path"] is None:
            raise ValueError("instrument 'Misc' needs misc_path (and usually "
                             "misc_identifier).")
        inst_info["path"] = str(options["misc_path"])
        inst_info["identifier"] = options["misc_identifier"]
    if options["file_path"] is not None:
        inst_info["path"] = str(options["file_path"])
    if reader is None:
        raise NotImplementedError(f"The {name} reader is not ported yet.")
    # a folder that does not exist is a set-up fault, not an absence of data
    if name != "Sampler" and not os.path.isdir(inst_info["path"]):
        given = ("file_path" if options["file_path"] is not None else "misc_path"
                 if name == "Misc" else "the data root and datasets.toml")
        raise FileNotFoundError(f"The {name} data folder {inst_info['path']} does not "
                                f"exist (from {given}; see atmosgw.curate.paths).")
    settings["data_path"] = inst_info["path"]
    return settings, inst_info, reader


def _check_pw_fit(options, name):
    """(None, "hindley23", "ern18" or "pwgrid"; None, "live" or "saved") from the
    pw_fit and pw_mode options."""
    fit, mode = options["pw_fit"], options["pw_mode"]
    if fit is None:
        if options.get("pw_options"):
            raise ValueError("pw_options needs pw_fit ('hindley23', 'ern18' or "
                             "'pwgrid').")
        return None, None
    if not isinstance(fit, str) or fit.lower() not in ("hindley23", "ern18",
                                                       "pwgrid"):
        raise ValueError("pw_fit must be None, 'hindley23', 'ern18' or 'pwgrid', "
                         f"not {fit!r}.")
    if not isinstance(mode, str) or mode.lower() not in ("live", "saved"):
        raise ValueError(f"pw_mode must be 'live' or 'saved', not {mode!r}: 'live' "
                         "fits the planetary waves now, 'saved' uses fits made by "
                         "save_planetary_waves.")
    fit, mode = fit.lower(), mode.lower()
    if name == "Misc":
        if fit != "hindley23" or mode != "saved":
            raise ValueError("Misc takes pw_fit='hindley23' with pw_mode='saved' "
                             "only: it reads MATLAB-made planetary-wave files.")
        return fit, mode
    if name not in _limb_pwfit.HEIGHTS:
        raise ValueError(f"pw_fit is for {', '.join(_limb_pwfit.HEIGHTS)} (and "
                         f"Misc files), not {name}.")
    if fit != "hindley23" and mode != "live":
        raise ValueError(f"pw_fit={fit!r} is live only (pw_mode='live').")
    if fit == "ern18":
        _limb_ernfit.check_options(options.get("pw_options"), name)
    elif fit == "pwgrid":
        _limb_gridfit.check_options(options.get("pw_options"))
    else:
        _limb_pwfit.check_options(options.get("pw_options"))
    return fit, mode


def _drop_padding_reports(inst_info, settings, reader):
    """Do not report files sought only for the saber_los padding as not found."""
    first = math.floor(min(settings["time_range"]))
    last = math.floor(max(settings["time_range"]))
    if reader is _limb_saber_orbit:
        wanted = {day_label(d) for d in range(first, last + 1)}
    else:  # (the monthly reader also looks at the day before)
        wanted = set()
        for day in range(first - 1, last + 1):
            t = datenum_to_datetime(day)
            month = _limb_saber.MONTHS[int(t.astype("datetime64[M]").astype(int)) % 12]
            wanted.add(f"{month}{int(t.astype('datetime64[Y]').astype(int)) + 1970}")
    not_found = record(inst_info)["files_not_found"]
    not_found[:] = [label for label in not_found if label in wanted]


def _nanmean_rows(x):
    """Mean of each row ignoring NaN (NaN for rows with no finite values)."""
    x = np.asarray(x, dtype=float)
    if x.ndim < 2:
        return np.full(x.shape[:1], np.nan)
    finite = ~np.isnan(x)
    count = finite.sum(axis=1)
    total = np.where(finite, x, 0).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def _bad_geolocation(data):
    """True where latitude is beyond +-90 or longitude outside -180 to 360."""
    lat, lon = np.asarray(data["Lat"], float), np.asarray(data["Lon"], float)
    with np.errstate(invalid="ignore"):
        return (np.abs(lat) > 90) | (lon < -180) | (lon > 360)


# temperature_uncertainty by instrument (docs/formats.md, "Uncertainties")
_TEMPERATURE_UNCERTAINTY = {
    "MLS": {"uncertainty_kind": "random_1sigma",
            "uncertainty_source": "L2gpPrecision",
            "comment": "the file's precision, 1-sigma, from radiance noise (MLS "
                       "v5.0x data quality document, sect. 1.5); values <= 0 "
                       "(worse than 50 % of the a priori precision: not to be "
                       "used) are NaN"},
    "HIRDLS": {"uncertainty_kind": "total_1sigma",
               "uncertainty_source": "TemperaturePrecision",
               "comment": "the file's predicted retrieval error, 1-sigma: "
                          "measurement noise plus forward-model, model-parameter "
                          "and smoothing errors (Khosravi et al. 2009, JGR 114, "
                          "D20304, sect. 5), so larger than the random part; "
                          "negative values (mostly a priori) are NaN"},
}


def _variable_attrs(name, out, settings):
    """Standard attributes of one output variable, plus where it came from."""
    attrs = dict(_ATTRS.get(out, {}))
    if out == "temperature_uncertainty":
        attrs.update(_TEMPERATURE_UNCERTAINTY.get(settings["instrument_name"], {}))
    if out == "line_of_sight_azimuth" and settings["instrument_name"] == "SABER":
        return dict(_saber_los.ATTRS)  # (derived by saber_los, not in the files)
    if out == "yaw_mode":
        return dict(_saber_los.YAW_ATTRS)
    attrs.update(record_attrs(name, settings["record"]))
    return attrs


def _origin(out, value, settings):
    """
    (origin, points to mark derived or None): "derived" if every value
    present is estimated or from a model, "mixed" if some are.
    """
    finite = np.isfinite(value)
    if out in ("temperature_residual", "temperature_pw"):
        return "derived", finite  # planetary-wave filtering
    if settings["instrument_name"] == "Sampler" or settings.get("sampled_from"):
        return "derived", finite  # sampled from a model
    if out == "pressure":
        if settings["record"]["notes"].get("Pres") == ESTIMATED_PRES:
            return "derived", finite  # every file (ALOMAR)
        estimated = settings.get("pres_estimated")
        if estimated is not None and np.shape(estimated) == value.shape:
            estimated = estimated & finite
            if estimated.any():
                return ("derived" if estimated.sum() == finite.sum() else "mixed",
                        estimated)
    return "retrieved", None


def _to_dataset(data, settings, call=None):
    """MATLAB-named arrays -> Dataset; call: the public call's arguments."""
    lat_shape = np.shape(data["Lat"])
    variables, coords = {}, {}
    for name, value in data.items():
        out = OUTPUT_NAMES.get(name, name)
        if name == "OriginalFiles":
            coords[out] = ("file", np.array(value, dtype=str))
            coords["original_file_version"] = ("file", np.array(
                file_versions(settings["record"], list(value)), dtype=str),
                {"long_name": "data version stated by each file"})
            continue
        if isinstance(value, pd.DataFrame):
            for column in value.columns:
                variables[f"{out}_{column}"] = ("profile", value[column].to_numpy())
            continue
        value = np.asarray(value)
        if name == "Time":
            value = datenum_to_datetime(value, "ms")
        if name == "Temp_PW" and value.size == 0 and value.ndim == 2:
            value = np.empty(lat_shape + (0,))  # (no profiles: still with mode)
        if value.shape[:2] == lat_shape:
            dims = ["profile", "level"]
            dims += ["mode" if out == "temperature_pw" else f"{out}_dim{d}"
                     for d in range(2, value.ndim)]
        elif value.size == 1:
            value, dims = value.reshape(()), []
        else:
            dims = [f"{out}_dim{d}" for d in range(value.ndim)]
        variables[out] = (dims, value, _variable_attrs(name, out, settings))

    # profile format: a state flag and an origin for each data variable
    flags_by_variable = {}
    for out in _DATA_VARIABLES:
        if out not in variables:
            continue
        dims, value, var_attrs = variables[out]
        flag = state_flags(value, lat_shape, settings.get("state_masks", {}))
        origin, derived = _origin(out, value, settings)
        if derived is not None:
            states.set_state(flag, derived, "derived")
        ancillary = f"{out}_flag"
        if f"{out}_uncertainty" in variables:  # (NaN wherever the value is)
            u_dims, u_value, u_attrs = variables[f"{out}_uncertainty"]
            u_value = np.where(np.isnan(value), np.nan, u_value)
            variables[f"{out}_uncertainty"] = (u_dims, u_value, u_attrs)
            ancillary += f" {out}_uncertainty"
        var_attrs.update(origin=origin, ancillary_variables=ancillary)
        variables[f"{out}_flag"] = (dims, flag, states.flag_attrs())
        flags_by_variable[out] = flag
    tracked = [n for n, s in FORMATS["profile"]["variables"].items()
               if s.get("tracked")]
    availability = {n: "not_requested" for n in tracked
                    if n not in variables and n not in coords}
    # the measured quantities (format version 3): winds are measured by no
    # limb instrument here (Aeolus gives only their line-of-sight component)
    # except the ALOMAR lidar, whose files hold none (as load_time_height);
    # temperature not by Aeolus; the PW files hold no temperature itself
    for name in ("temperature",) + WIND_NAMES:
        if name in availability:
            in_files = ((name == "temperature" and settings["pw_files"])
                        or (name in WIND_NAMES
                            and settings["instrument_name"] == "ALOMAR"))
            availability[name] = "not_in_files" if in_files else "not_measured"
    availability.update({f"{out}_uncertainty": "not_provided"
                         for out in _DATA_VARIABLES if out in variables
                         and f"{out}_uncertainty" not in variables})
    instrument = settings["instrument_name"]
    product = INSTRUMENTS[instrument].get("product", _PRODUCT)
    sampled = instrument == "Sampler" or bool(settings.get("sampled_from"))
    # (the PW files are a separate product: the raw files' text does not apply)
    preprocessing = ("" if settings["pw_files"]
                     else INSTRUMENTS[instrument].get("preprocessing", ""))
    common = load_attrs(settings, call, "atmosgw.curate.obs.load_limb_sounders")
    attrs = {
        "format": "profile", "format_version": FORMATS["profile"]["version"],
        "instrument": instrument, "product": product,
        "characterisation": f"{instrument}-{product.upper()}-placeholder/0",
        "data": ("planetary-wave-filtered" if settings["pw_files"]
                 else "sampled" if sampled
                 else "preprocessed" if preprocessing else "raw"),
        "preprocessing": preprocessing,
        "time_range": common.pop("time_range"),
        "availability": states.format_availability(availability),
        **common,
        "state_counts": states.counts_text(flags_by_variable),
    }
    if sampled:
        attrs["sampled_from"] = settings.get("sampled_from") or "a model (not named)"
    if instrument == "Aeolus":
        attrs["aeolus_channel"] = settings["aeolus_channel"]
    if instrument == "SABER":
        attrs["saber_files"] = settings["saber_files"]
    if instrument == "MLS":
        attrs.update(_limb_mls_height.height_attrs(settings["record"],
                                                    settings["mls_height"]))
    return xr.Dataset(variables, coords=coords, attrs=attrs)


load_limb_sounders.__doc__ = __doc__

__all__ = ["load_limb_sounders", "INSTRUMENTS"]
