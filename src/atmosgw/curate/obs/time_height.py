"""Load ground-based time-height data (lidars; radars later) at a fixed site as
one [time x level] array, as measured (repeated, irregular times), in the
"time_height" format (docs/formats.md). ``grid_time_height`` puts it on a
regular time axis; ``data.to_profiles`` turns it into profiles. Instrument:
ALOMAR lidar (caveats: docs/instruments.md).

``load_time_height(time_range, instrument, **options)`` -> ``xarray.Dataset``

``time_range``: one time (that day) or two, as datetime64, ISO string or
datetime (numbers refused). ``instrument``: ``"ALOMAR"`` (any case).

Options (type, default), as ``load_limb_sounders``:

- ``time_handling`` (str, "fuzzy"): applied to each row's own time.
- ``height_range`` ((min, max) km, (0, inf)): levels outside are dropped.
- ``keep_outliers`` (bool, False): keep values outside the physical range.
- ``additional_vars`` (list of str, ()): file variables (ALOMAR:
  ``T2_lidar``, ``T2_lidar_unc``, ``T_ecmwf``), passed through as read
  (outliers not removed).
- ``file_source`` (bool, False): add ``source_profile``, ``source_file``,
  ``original_files``.
- ``file_path`` (str or Path, None), ``verbose`` (bool, False),
  ``date_warning`` (bool, True).

Other ``load_limb_sounders`` options raise TypeError.

Returns a Dataset on (time, level): ``time`` (datetime64[us], stably sorted;
can repeat: about 29 % of ALOMAR rows share a stamp, all kept), ``altitude``
(km, union of the sessions' heights on a 0.15 km lattice, no
interpolation), scalar ``latitude``, ``longitude``, float64 ``temperature``
(K; ALOMAR ``T1_lidar``) with ``temperature_flag`` and
``temperature_uncertainty``, ``session`` (1-based HDF5 group). Values below
100 K or above 400 K (below 100 km) are removed with their uncertainty
unless ``keep_outliers``. A whole archive is about 1.7 GB per variable.

>>> ds = load_time_height("2007-01-23", "ALOMAR")  # doctest: +SKIP
"""

import os
import warnings

import numpy as np
import xarray as xr

from atmosgw.curate.data import states
from atmosgw.curate.data.formats import FORMATS
from atmosgw.curate.matlab_time import datenum
from atmosgw.curate.obs import _limb_alomar, _th_alomar
from atmosgw.curate.obs._common import (
    COORD_ATTRS,
    check_additional_vars,
    check_flags,
    check_time_handling,
    expand_time_range,
    file_versions,
    find_instrument,
    load_attrs,
    outside_physical_range,
    record,
    to_datenums,
    warn_if_no_data,
    warn_if_nothing_in_range,
    warn_missing_files,
    warn_mixed_versions,
)
from atmosgw.curate.paths import dataset_dir
from atmosgw.curate.profiles import state_flags

_FAR = datenum(9999, 999, 999)  # "still running"

# instruments: dates with data, reader, site, product, and the format's
# variables that the files do not have
INSTRUMENTS = {
    "ALOMAR": {"time_range": (datenum(2003, 1, 1), _FAR), "reader": _th_alomar,
               "site_name": "ALOMAR, Andoya, Norway",
               "latitude": _limb_alomar.SITE_LAT, "longitude": _limb_alomar.SITE_LON,
               "product": "temperature",
               "not_in_files": ("pressure", "eastward_wind", "northward_wind",
                                "upward_wind")},
}

# options of load_limb_sounders that have no meaning here
_LIMB_ONLY = ("lat_range", "lon_range", "hindley_pws", "ignore_non_modal",
              "misc_path", "misc_identifier", "sample_path")

_UNCERTAINTY_COMMENT = ("as supplied in the files; what kind of uncertainty it "
                        "is (e.g. 1-sigma random) is not stated there (UNVERIFIED)")


def load_time_height(
    time_range,
    instrument,
    *,
    time_handling="fuzzy",
    height_range=(0, np.inf),
    keep_outliers=False,
    additional_vars=(),
    file_source=False,
    file_path=None,
    verbose=False,
    date_warning=True,
    **other,
):
    # (the module docstring, so that help(load_time_height) shows it all)
    if other:
        limb = [name for name in other if name in _LIMB_ONLY]
        if limb:
            raise TypeError(f"load_time_height does not take {', '.join(limb)} "
                            "(options of load_limb_sounders: time-height data are "
                            "always on their own heights, at one site).")
        raise TypeError("load_time_height got unexpected keyword argument(s): "
                        + ", ".join(other))
    options = {k: v for k, v in locals().items()
               if k not in ("time_range", "instrument", "other")}
    call = {"time_range": time_range, "instrument": instrument, **options}
    settings, inst_info, reader = _prepare(time_range, instrument, options)
    rows, file_list = reader.load(settings, inst_info)
    settings["record"] = record(inst_info)
    settings["files_read"] = list(file_list)
    warn_mixed_versions(settings, stacklevel=2)
    warn_missing_files(settings, stacklevel=2, what="yearly files")
    warn_if_nothing_in_range(settings, rows["time_posix"].size, stacklevel=2,
                             what="measurements")
    if (settings["scalar_time"] and settings["time_handling"] == "strict"
            and rows["time_posix"].size == 0):
        warnings.warn(
            "A single time_range value with time_handling='strict' selects only "
            "times exactly at that instant, and none were found. Use "
            "time_handling 'generous' or 'fuzzy' (default) to get the whole day.",
            stacklevel=2,
        )
    return _to_dataset(rows, file_list, settings, call)


# supporting functions


def _prepare(time_range, instrument, options):
    """Check the arguments; return (settings, inst_info, reader)."""
    check_flags(options, ("keep_outliers", "file_source", "verbose", "date_warning"))
    check_time_handling(options)
    check_additional_vars(options, {
        "temperature", "temperature_uncertainty", "session", "time", "altitude",
        "latitude", "longitude", "source_profile", "source_file", "original_files",
        "original_file_version"})
    name = find_instrument(instrument, INSTRUMENTS,
                           " (satellite profiles: load_limb_sounders)")
    info = INSTRUMENTS[name]

    height_range = tuple(float(h) for h in options["height_range"])
    if len(height_range) != 2 or not all(h >= 0 for h in height_range):
        raise ValueError("height_range must be two heights >= 0 (km).")

    raw = to_datenums(time_range)
    if options["date_warning"]:
        warn_if_no_data(raw, name, info["time_range"], stacklevel=3)
    expanded, scalar = expand_time_range(raw, options["time_handling"])
    settings = dict(options, instrument=name, time_range=expanded,
                    scalar_time=scalar, height_range=height_range,
                    additional_vars=list(options["additional_vars"]))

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


def _to_dataset(rows, file_list, settings, call):
    """The reader's rows as a Dataset in the time_height format."""
    name = settings["instrument"]
    info = INSTRUMENTS[name]
    temp_name = f"{_limb_alomar.RESOLUTION}_lidar"
    unc_name = f"{_limb_alomar.RESOLUTION}_lidar_unc"
    rec = settings["record"]

    # heights: lattice values, then only those in height_range
    altitude = np.round(rows["level_index"] * _th_alomar.LEVEL_STEP, 2)
    low, high = min(settings["height_range"]), max(settings["height_range"])
    levels = np.flatnonzero((altitude >= low) & (altitude <= high))
    altitude = altitude[levels]

    # rows in time order (stable: repeated times keep file order)
    order = np.argsort(rows["time_posix"], kind="stable")

    def per_point(key):
        return rows[key][order][:, levels]

    temp, unc = per_point(temp_name), per_point(unc_name)
    present = per_point("present")
    masks = {"outside_physical_range": outside_physical_range(temp, altitude[None, :]),
             "no_observation": ~present}
    if not settings["keep_outliers"]:
        temp[masks["outside_physical_range"]] = np.nan
        unc[masks["outside_physical_range"]] = np.nan
    flag = state_flags(temp, temp.shape, masks)
    unc[np.isnan(temp)] = np.nan  # (no flag of its own: NaN where temperature is)

    # POSIX seconds to the microsecond
    micro = np.round(rows["time_posix"][order] * 1e6).astype(np.int64)
    time = micro.astype("datetime64[us]")

    tl = ("time", "level")
    variables = {
        "temperature": (tl, temp, {
            "units": "K", "standard_name": "air_temperature",
            "source_variable": rec["source_variables"]["Temp"],
            "origin": "retrieved",
            "ancillary_variables": "temperature_flag temperature_uncertainty"}),
        "temperature_flag": (tl, flag, states.flag_attrs()),
        "temperature_uncertainty": (tl, unc, {
            "units": "K", "long_name": "temperature uncertainty",
            "source_variable": rec["source_variables"]["TempUnc"],
            "comment": _UNCERTAINTY_COMMENT}),
        "session": (("time",), rows["session"][order].astype(np.int32), {
            "long_name": "measurement session (HDF5 group) in this output, "
                         "1-based, in file order"}),
    }
    for extra in settings["additional_vars"]:
        value = rows[extra][order]
        dims = ("time",) if value.ndim == 1 else tl
        if value.ndim == 2:
            value = value[:, levels]
        variables[extra] = (dims, value, {"source_variable": extra})
    coords = {
        "time": (("time",), time, {
            **COORD_ATTRS["time"],
            "source_variable": rec["source_variables"]["Time"],
            "comment": "POSIX seconds in the files, kept to the microsecond; "
                       "start or centre of the integration not stated "
                       "(UNVERIFIED); some times repeat"}),
        "altitude": (("level",), altitude, {
            **COORD_ATTRS["altitude"],
            "source_variable": rec["source_variables"]["Alt"],
            "comment": f"union of the sessions' heights, on their common "
                       f"{_th_alomar.LEVEL_STEP} km grid (within 1e-11 km of "
                       "the file values)"}),
        "latitude": ((), float(info["latitude"]), {
            **COORD_ATTRS["latitude"], "comment": rec["notes"]["Lat"]}),
        "longitude": ((), float(info["longitude"]), {
            **COORD_ATTRS["longitude"], "comment": rec["notes"]["Lon"]}),
    }
    if settings["file_source"]:
        variables["source_profile"] = (("time",), rows["source_profile"][order]
                                       .astype(np.int32), {
            "long_name": "row number in the source file (1-based, counting "
                         "every session in name order)"})
        variables["source_file"] = (("time",), rows["source_file"][order]
                                    .astype(np.int32), {
            "long_name": "index into original_files (1-based)"})
        coords["original_files"] = (("file",), np.array(file_list, dtype=str))
        coords["original_file_version"] = (("file",), np.array(
            file_versions(rec, file_list), dtype=str),
            {"long_name": "data version stated by each file"})

    spec = FORMATS["time_height"]["variables"]
    availability = {n: ("not_in_files" if n in info["not_in_files"]
                        else "not_requested")
                    for n, s in spec.items() if s.get("tracked")
                    and n not in variables and n not in coords}
    common = load_attrs(settings, call, "atmosgw.curate.obs.load_time_height")
    product = info["product"]
    attrs = {
        "format": "time_height",
        "format_version": FORMATS["time_height"]["version"],
        "instrument": name, "product": product,
        "characterisation": f"{name}-{product.upper()}-placeholder/0",
        "data": "raw", "preprocessing": "",
        "site_name": info["site_name"],
        "time_range": common.pop("time_range"),
        "availability": states.format_availability(availability),
        **common,
        "state_counts": states.counts_text({"temperature": flag}),
    }
    return xr.Dataset(variables, coords=coords, attrs=attrs)


load_time_height.__doc__ = __doc__

__all__ = ["load_time_height", "INSTRUMENTS"]
