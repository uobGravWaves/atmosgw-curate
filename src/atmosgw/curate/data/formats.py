"""
The common data formats, and a checker for them.

Every loader returns an ``xarray.Dataset`` in a named, versioned format, so
that the Detrender, Stockwell wrappers, Parameter Engine, sampler and Fuse can
use any instrument's data the same way. This module holds the format
definitions as data, a checker (``validate``) and the ``availability`` helper.
The formats are described in ``docs/design/data_formats.md``.

Inputs and outputs
------------------
============================================  ==================================
Function                                      Returns
============================================  ==================================
``validate(ds, format_name)``                 None; raises ``FormatError``
                                              listing every problem
``problems(ds, format_name)``                 list of str (empty if valid)
``availability(ds, name)``                    ``"present"``, or the variable's
                                              availability state
``data_variables(format_name)``               names of the format's data
                                              variables
============================================  ==================================

Formats (``FORMATS``): ``"profile"`` version 3 (2 added the HLOS wind
product; 3 lists the winds, and temperature where not required, in
``availability`` when absent), ``"swath"`` version 2 (lists pressure, the
winds and, for 2-D, temperature), ``"time_height"`` and ``"trajectory"``
version 1 (they list temperature, pressure and the winds from the start).
Older versions are still accepted, without the newer entries.

What ``validate`` checks:

- ``format`` and ``format_version`` attributes;
- dimensions, and the order of each variable's dimensions;
- required variables (some depend on ``product``, ``gridding`` or the data:
  e.g. ``temperature`` for 3-D swaths, ``brightness_temperature`` for 2-D
  unless it has ``temperature`` per channel (``swath_main_variable``);
  profiles: ``temperature``, or ``hlos_wind`` for the "hlos_wind" product;
  time_height and trajectory: at least one of temperature and the winds);
- time_height: ``time`` never decreases and has no NaT (repeated times are
  allowed);
- the "hlos_wind" product needs profile format version 2;
- trajectory: ``flight_id`` values unique;
- types: data variables float32 (profile and trajectory formats: float32 or
  float64, so the loaders' values are kept exactly); coordinates float64;
  ``time`` ``datetime64[us]``; flags ``states.FLAG_DTYPE``;
- ``units`` attributes; latitude in [-90, 90], longitude in [-180, 180];
- required dataset attributes, and that ``characterisation`` looks like
  ``<id>/<version>``;
- for every data variable: a ``<name>_flag`` variable of the same
  dimensions with the CF flag attributes of the registry, linked by
  ``ancillary_variables``; an ``origin`` attribute; and a "no value" state at
  every NaN;
- for every data variable with a ``<name>_uncertainty`` variable: the
  uncertainty has the dimensions, units and an allowed type of ``<name>``, a
  ``comment`` saying what kind it is, is named in ``<name>``'s
  ``ancillary_variables``, and is NaN wherever ``<name>`` is NaN (it has no
  flag of its own);
- every tracked optional variable (temperature, pressure, the winds,
  viewing geometry, uncertainties, source indices ...) is either present or
  listed in ``availability`` with a known state (entries added in a later
  format version are not required of older Datasets);
- ``<data variable>_perturbation`` and ``<data variable>_background``
  (added by ``analysis.detrend``), if present: checked as float32 data
  variables with the dimensions and units of the data variable.

Origin
------
New code (no MATLAB equivalent).

Validation
----------
``tests/test_data_formats.py``: a valid example of each format passes, and
each kind of fault is reported; the trajectory format, profile versions 1-3
and swath versions 1-2 also in ``tests/test_new_loaders.py``.

Status
------
Proposal (the format versions are drafts for agreement). AI-originated
(Claude), from the design agreed on 2026-11-25; not yet reviewed line by
line.

Usage
-----
>>> from atmosgw.curate.data import validate  # doctest: +SKIP
>>> validate(ds, "swath")  # doctest: +SKIP

Change log
----------
2026/11/25 [Claude] initial version
2026/11/25 [Claude] profile format: data variables may be float64
2026/11/26 [Claude] time_height format; checks of uncertainty variables
2026/11/27 [Claude] profile format version 2 (HLOS wind product); trajectory format
2026/11/27 [Claude] profile version 3, swath version 2: T, P and winds always listed
2026/11/28 [Claude] <data variable>_perturbation and _background are checked
2026/12/04 [Claude] swath: gridded means a gridding attribute (grid, grid_spacing_km
  no longer required: native swaths have neither)
2026/12/05 [Claude] swath: 2-D main variable may be temperature per channel

"""

import re

import numpy as np

from atmosgw.curate.data import states

# variable kinds: "data" (float32, with a flag variable and an origin), "coord"
# (float64), "time" (datetime64[us]), "index" (integers or float64 indices),
# "text", "flag"
ORIGINS = ("measured", "retrieved", "derived", "mixed")

COMMON_ATTRS = (
    "format", "format_version", "instrument", "product", "characterisation",
    "data", "time_range", "availability", "source",
    "atmosgw_curate_version",
    "options", "files_read", "files_not_found", "multiple_matches",
    "state_counts",
)

_POINT = ("along_track", "cross_track")
_NATIVE = ("native_along", "native_cross")
_GEOMETRY = ("satellite_latitude", "satellite_longitude", "satellite_altitude",
             "view_zenith_angle", "view_azimuth_angle")

# profile data variables: float32 or float64 (proposal, 2026-11-25: the limb
# loader's values stay exactly as loaded)
_PROFILE_DATA_TYPES = ("float32", "float64")

# time_height: data variables float32 or float64, as profiles (the ALOMAR
# files hold float64); winds defined now for radars (no reader yet)
_TH = ("time", "level")
_WINDS = ("eastward_wind", "northward_wind", "upward_wind")
WIND_NAMES = _WINDS  # (for the loaders' availability)

# trajectory: (flight, sample)
_TRAJ = ("flight", "sample")

FORMATS = {
    "swath": {
        "version": 2,
        "accepted_versions": (1, 2),  # (2 tracks pressure, winds; temperature in 2-D)
        "dims": ("along_track", "cross_track", "level", "channel", "native_along",
                 "native_cross"),
        # (gridded swaths also have "gridding" and "grid_spacing_km", set by
        # grid_nadir_sounders; native ones have neither)
        "attrs": COMMON_ATTRS + ("spatial_dims",),
        "variables": {
            "latitude": dict(kind="coord", dims=_POINT, units="degrees_north",
                             range=(-90, 90), required=True),
            "longitude": dict(kind="coord", dims=_POINT, units="degrees_east",
                              range=(-180, 180), required=True),
            "time": dict(kind="time", dims=_POINT, required=True),
            "altitude": dict(kind="coord", dims=[("level",), _POINT + ("level",)],
                             units="km", required="3d"),
            # (2-D swaths: temperature per channel, e.g. a model sampled as
            # the instrument, a kernel average of kinetic temperature)
            "temperature": dict(kind="data", dims=[_POINT + ("level",), _POINT,
                                                   _POINT + ("channel",)],
                                units="K", required="3d", tracked=True,
                                tracked_since=2),
            "pressure": dict(kind="data", dims=_POINT + ("level",), units="hPa",
                             required=False, tracked=True, tracked_since=2),
            **{name: dict(kind="data", dims=_POINT + ("level",), units="m s-1",
                          tracked=True, tracked_since=2)
               for name in _WINDS},
            "brightness_temperature": dict(
                kind="data", dims=[_POINT, _POINT + ("channel",)], units="K",
                required="2d_brightness"),
            "channel_wavenumber": dict(kind="coord", dims=("channel",),
                                       units="cm-1", required=False),
            "channel_name": dict(kind="text", dims=("channel",), required=False),
            "brightness_temperature_perturbation": dict(
                kind="data", dims=[_POINT, _POINT + ("channel",)], units="K",
                required=False),
            "brightness_temperature_variance": dict(
                kind="data", dims=[_POINT, _POINT + ("channel",)], units="K2",
                required=False),
            "granule": dict(kind="index", dims=("along_track",), required=True),
            "granule_day": dict(kind="time", dims=("along_track",), required=True),
            "segment": dict(kind="index", dims=("along_track",), required=True),
            "distance_along": dict(kind="coord", dims=("along_track",), units="km",
                                   required="regular"),
            "distance_cross": dict(kind="coord", dims=("cross_track",), units="km",
                                   required="regular"),
            "source_file": dict(kind="index", dims=("along_track",), tracked=True),
            "source_row": dict(kind="index", dims=("along_track",), tracked=True),
            "original_files": dict(kind="text", dims=("file",), tracked=True),
            "day_retrieval": dict(kind="index", dims=_POINT, tracked=True),
            "native_latitude": dict(kind="coord", dims=_NATIVE, units="degrees_north",
                                    tracked=True),
            "native_longitude": dict(kind="coord", dims=_NATIVE, units="degrees_east",
                                     tracked=True),
            "native_time": dict(kind="time", dims=_NATIVE, tracked=True),
            "scan_position": dict(kind="index", dims=("native_cross",), tracked=True),
            **{name: dict(kind="coord", dims=_POINT,
                          units="km" if name == "satellite_altitude" else
                          ("degrees_north" if name == "satellite_latitude" else
                           "degrees_east" if name == "satellite_longitude" else
                           "degree"),
                          tracked=True)
               for name in _GEOMETRY},
        },
    },
    "profile": {
        "version": 3,
        # (2 adds the hlos_wind product; 3 tracks the winds, and temperature
        # where not required)
        "accepted_versions": (1, 2, 3),
        "dims": ("profile", "level", "mode", "file"),
        "attrs": COMMON_ATTRS,
        "variables": {
            "latitude": dict(kind="coord", dims=("profile", "level"),
                             units="degrees_north", range=(-90, 90), required=True),
            "longitude": dict(kind="coord", dims=("profile", "level"),
                              units="degrees_east", range=(-180, 180),
                              required=True),
            "time": dict(kind="time", dims=("profile", "level"), required=True),
            "altitude": dict(kind="coord", dims=("profile", "level"), units="km",
                             required=True),
            "temperature": dict(kind="data", dims=("profile", "level"), units="K",
                                required="raw", dtypes=_PROFILE_DATA_TYPES,
                                tracked=True, tracked_since=3),
            **{name: dict(kind="data", dims=("profile", "level"), units="m s-1",
                          dtypes=_PROFILE_DATA_TYPES, tracked=True, tracked_since=3)
               for name in _WINDS},
            # (version 2: Aeolus winds; the uncertainty is checked as any
            # <name>_uncertainty)
            "hlos_wind": dict(kind="data", dims=("profile", "level"), units="m s-1",
                              required="hlos", dtypes=_PROFILE_DATA_TYPES),
            "line_of_sight_azimuth": dict(kind="coord", dims=("profile", "level"),
                                          units="degree", required="hlos"),
            "pressure": dict(kind="data", dims=("profile", "level"), units="hPa",
                             required=True, dtypes=_PROFILE_DATA_TYPES),
            "temperature_residual": dict(kind="data", dims=("profile", "level"),
                                         units="K", required="pw",
                                         dtypes=_PROFILE_DATA_TYPES),
            "temperature_pw": dict(kind="data", dims=("profile", "level", "mode"),
                                   units="K", required="pw",
                                   dtypes=_PROFILE_DATA_TYPES),
            "source_profile": dict(kind="index", dims=("profile", "level"),
                                   tracked=True),
            "source_file": dict(kind="index", dims=("profile", "level"),
                                tracked=True),
            "original_files": dict(kind="text", dims=("file",), tracked=True),
            "dx": dict(kind="coord", dims=("profile", "level"), units="km",
                       tracked=True),
        },
    },
    "time_height": {
        "version": 1,
        "dims": ("time", "level", "file"),
        "attrs": COMMON_ATTRS + ("site_name",),
        "require_one_of": ("temperature",) + _WINDS,
        "variables": {
            "time": dict(kind="time", dims=("time",), required=True,
                         non_decreasing=True),
            "altitude": dict(kind="coord", dims=("level",), units="km",
                             required=True),
            "latitude": dict(kind="coord", dims=(), units="degrees_north",
                             range=(-90, 90), required=True),
            "longitude": dict(kind="coord", dims=(), units="degrees_east",
                              range=(-180, 180), required=True),
            "temperature": dict(kind="data", dims=_TH, units="K", tracked=True,
                                dtypes=_PROFILE_DATA_TYPES),
            **{name: dict(kind="data", dims=_TH, units="m s-1", tracked=True,
                          dtypes=_PROFILE_DATA_TYPES)
               for name in _WINDS},
            "pressure": dict(kind="data", dims=_TH, units="hPa", tracked=True,
                             dtypes=_PROFILE_DATA_TYPES),
            "session": dict(kind="index", dims=("time",), tracked=True),
            "source_profile": dict(kind="index", dims=("time",), tracked=True),
            "source_file": dict(kind="index", dims=("time",), tracked=True),
            "original_files": dict(kind="text", dims=("file",), tracked=True),
        },
    },
    # in-situ measurements along a path (radiosondes and aircraft; later
    # balloons): one row per flight, samples in path order, padded with NaN
    # (NaT for time) to the longest flight; no level grid
    "trajectory": {
        "version": 1,
        "dims": ("flight", "sample", "file"),
        "attrs": COMMON_ATTRS,
        "require_one_of": ("temperature",) + _WINDS,
        "variables": {
            "latitude": dict(kind="coord", dims=_TRAJ, units="degrees_north",
                             range=(-90, 90), required=True),
            "longitude": dict(kind="coord", dims=_TRAJ, units="degrees_east",
                              range=(-180, 180), required=True),
            "time": dict(kind="time", dims=_TRAJ, required=True),
            "altitude": dict(kind="coord", dims=_TRAJ, units="km", required=True),
            "temperature": dict(kind="data", dims=_TRAJ, units="K", tracked=True,
                                dtypes=_PROFILE_DATA_TYPES),
            "pressure": dict(kind="data", dims=_TRAJ, units="hPa", tracked=True,
                             dtypes=_PROFILE_DATA_TYPES),
            **{name: dict(kind="data", dims=_TRAJ, units="m s-1", tracked=True,
                          dtypes=_PROFILE_DATA_TYPES)
               for name in _WINDS},
            "flight_id": dict(kind="text", dims=("flight",), required=True,
                              unique=True),
            "platform_id": dict(kind="text", dims=("flight",), required=True),
            "platform_name": dict(kind="text", dims=("flight",), tracked=True),
            "platform_type": dict(kind="text", dims=("flight",), tracked=True),
            "start_time": dict(kind="time", dims=("flight",), required=True),
            "source_file": dict(kind="index", dims=("flight",), tracked=True),
            "original_files": dict(kind="text", dims=("file",), tracked=True),
        },
    },
}

# variables analysis.detrend adds to any data variable of a format
ANALYSIS_SUFFIXES = ("_perturbation", "_background")

_CHARACTERISATION = re.compile(r"^[A-Za-z0-9_.-]+/\d+$")


class FormatError(ValueError):
    """A Dataset does not follow its format; the message lists every problem."""


def data_variables(format_name):
    """Names of the format's data variables (those that carry flags)."""
    return [n for n, v in _spec(format_name)["variables"].items()
            if v["kind"] == "data"]


def swath_main_variable(ds):
    """Name of a swath's main variable: ``temperature`` if ds has it (3-D, or
    2-D per channel), else ``brightness_temperature``."""
    return "temperature" if "temperature" in ds.variables else "brightness_temperature"


def availability(ds, name):
    """'present' if name is in ds, else its state from the 'availability' attribute.

    Raises KeyError if the variable is neither present nor listed.
    """
    if name in ds.variables:
        return "present"
    listed = states.parse_availability(ds.attrs.get("availability", ""))
    if name not in listed:
        raise KeyError(f"{name!r} is neither in the Dataset nor listed in "
                       "its 'availability' attribute.")
    return listed[name]


def validate(ds, format_name):
    """Raise FormatError listing every way ds does not follow the format."""
    found = problems(ds, format_name)
    if found:
        raise FormatError(f"Not a valid {format_name!r} Dataset:\n- "
                          + "\n- ".join(found))


def problems(ds, format_name):
    """Every way ds does not follow the format (empty list if it does)."""
    spec = _spec(format_name)
    out = []

    # identity and attributes
    if ds.attrs.get("format") != format_name:
        out.append(f"attribute 'format' is {ds.attrs.get('format')!r}, "
                   f"not {format_name!r}")
    accepted = spec.get("accepted_versions", (spec["version"],))
    if ds.attrs.get("format_version") not in accepted:
        out.append(f"attribute 'format_version' is "
                   f"{ds.attrs.get('format_version')!r}, not "
                   + " or ".join(str(v) for v in accepted))
    if (format_name == "profile" and str(ds.attrs.get("product")) == "hlos_wind"
            and ds.attrs.get("format_version") == 1):
        out.append("the 'hlos_wind' product needs profile format version 2")
    for attr in spec["attrs"]:
        if attr not in ds.attrs:
            out.append(f"missing dataset attribute {attr!r}")
    cp = ds.attrs.get("characterisation")
    if cp is not None and not _CHARACTERISATION.match(str(cp)):
        out.append(f"attribute 'characterisation' {cp!r} is not '<id>/<version>'")
    try:
        listed = states.parse_availability(ds.attrs.get("availability", ""))
    except ValueError as error:
        listed = {}
        out.append(f"attribute 'availability' cannot be read: {error}")
    for name, value in listed.items():
        if value not in states.AVAILABILITY:
            out.append(f"availability of {name!r} is {value!r}; known: "
                       f"{', '.join(states.AVAILABILITY)}")
        if name in ds.variables:
            out.append(f"{name!r} is present but also listed in 'availability'")

    # dimensions
    for dim in ds.dims:
        # (extras bring their own dimensions, named <variable>_dim<k>)
        if (dim not in spec["dims"] and dim != "file"
                and not re.fullmatch(r".+_dim\d+", str(dim))):
            out.append(f"unexpected dimension {dim!r}")

    # variables
    one_of = spec.get("require_one_of")
    if one_of and not any(name in ds.variables for name in one_of):
        out.append("needs at least one of " + ", ".join(repr(n) for n in one_of))
    conditions = _conditions(ds, format_name)
    for name, var in spec["variables"].items():
        required = var.get("required", False)
        if isinstance(required, str):
            required = conditions[required]
        if name not in ds.variables:
            if required:
                out.append(f"missing required variable {name!r}")
            elif (var.get("tracked") and name not in listed
                  and _version(ds) >= var.get("tracked_since", 0)):
                out.append(f"optional variable {name!r} is absent but not "
                           "listed in 'availability'")
            continue
        if name == "temperature" and conditions["3d"]:  # (on levels only)
            var = {**var, "dims": _POINT + ("level",)}
        out.extend(_check_variable(ds, name, var))
        if var["kind"] == "data":
            out.extend(_check_data_variable(ds, name, var, listed))
    # analysis outputs (analysis.detrend): <data variable>_perturbation and
    # _background, checked as float32 data variables on the same grid
    for base, var in spec["variables"].items():
        if var["kind"] != "data":
            continue
        for suffix in ANALYSIS_SUFFIXES:
            name = base + suffix
            if name in spec["variables"] or name not in ds.variables:
                continue
            derived = {**var, "required": False, "dtypes": ("float32",)}
            out.extend(_check_variable(ds, name, derived))
            out.extend(_check_data_variable(ds, name, derived, listed))
    return out


# supporting functions


def _spec(format_name):
    try:
        return FORMATS[format_name]
    except KeyError:
        raise ValueError(f"Unknown format {format_name!r}; known: "
                         f"{', '.join(FORMATS)}") from None


def _version(ds):
    """The Dataset's format_version as an integer (0 if unreadable)."""
    try:
        return int(ds.attrs.get("format_version"))
    except (TypeError, ValueError):
        return 0


def _conditions(ds, format_name):
    """Which conditional requirements apply to this Dataset."""
    product = str(ds.attrs.get("product", "")).lower()
    data = str(ds.attrs.get("data", "")).lower()
    return {
        "3d": format_name == "swath" and product == "3d",
        "2d": format_name == "swath" and product == "2d",
        # (a 2-D swath's main variable: brightness_temperature unless it has
        # temperature)
        "2d_brightness": (format_name == "swath" and product == "2d"
                          and "temperature" not in ds.variables),
        "regular": "gridding" in ds.attrs,
        "raw": (format_name == "profile" and not data.startswith("planetary")
                and product != "hlos_wind"),
        "pw": format_name == "profile" and data.startswith("planetary"),
        "hlos": format_name == "profile" and product == "hlos_wind",
    }


def _check_variable(ds, name, var):
    """Dimensions, type, units and range of one variable."""
    out = []
    v = ds[name]
    allowed = var["dims"] if isinstance(var["dims"], list) else [var["dims"]]
    if tuple(v.dims) not in [tuple(d) for d in allowed]:
        out.append(f"{name!r} has dimensions {tuple(v.dims)}, expected "
                   + " or ".join(str(tuple(d)) for d in allowed))
    kind, dtype = var["kind"], v.dtype
    allowed_types = [np.dtype(t) for t in var.get("dtypes", ("float32",))]
    if kind == "data" and dtype not in allowed_types:
        out.append(f"{name!r} is {dtype}, expected "
                   + " or ".join(str(t) for t in allowed_types))
    elif kind == "coord" and dtype != np.float64:
        out.append(f"{name!r} is {dtype}, expected float64")
    elif kind == "time" and dtype not in (np.dtype("datetime64[us]"),
                                          np.dtype("datetime64[ns]")):
        # (datetime64[ns]: as xarray reads a saved file back by default)
        out.append(f"{name!r} is {dtype}, expected datetime64[us]")
    if var.get("non_decreasing") and kind == "time" and v.size:
        values = np.asarray(v).ravel()
        if np.any(np.isnat(values)):
            out.append(f"{name!r} has {int(np.isnat(values).sum())} NaT value(s)")
        elif np.any(values[1:] < values[:-1]):
            out.append(f"{name!r} decreases (it must be sorted; repeated values "
                       "are allowed)")
    if var.get("unique") and v.size:
        values, counts = np.unique(np.asarray(v).ravel(), return_counts=True)
        if np.any(counts > 1):
            out.append(f"{name!r} has repeated values (e.g. {values[counts > 1][0]!r})")
    if "units" in var and v.attrs.get("units") != var["units"]:
        out.append(f"{name!r} has units {v.attrs.get('units')!r}, expected "
                   f"{var['units']!r}")
    if "range" in var and v.size:
        low, high = var["range"]
        values = np.asarray(v, dtype=float)
        bad = np.isfinite(values) & ((values < low) | (values > high))
        if np.any(bad):
            out.append(f"{name!r} has {int(bad.sum())} value(s) outside "
                       f"[{low}, {high}]")
    return out


def _check_data_variable(ds, name, var, listed):
    """Flag variable, origin, a 'no value' state at every NaN, and the
    uncertainty variable if there is one."""
    out = []
    v = ds[name]
    if v.attrs.get("origin") not in ORIGINS:
        out.append(f"{name!r} has origin {v.attrs.get('origin')!r}; expected one "
                   f"of {', '.join(ORIGINS)}")
    flag_name = f"{name}_flag"
    if flag_name not in str(v.attrs.get("ancillary_variables", "")).split():
        out.append(f"{name!r} does not name {flag_name!r} in ancillary_variables")
    if flag_name not in ds.variables:
        out.append(f"missing flag variable {flag_name!r}")
        return out
    f = ds[flag_name]
    if f.dims != v.dims:
        out.append(f"{flag_name!r} has dimensions {f.dims}, not those of {name!r}")
        return out
    if f.dtype != states.FLAG_DTYPE:
        out.append(f"{flag_name!r} is {f.dtype}, expected "
                   f"{np.dtype(states.FLAG_DTYPE)}")
    # (the registry, or its first states: a file saved before a state was
    # appended stays valid, as states.py promises)
    expected = states.flag_attrs()
    meanings = str(f.attrs.get("flag_meanings", "")).split()
    masks = np.asarray(f.attrs.get("flag_masks", []))
    known = expected["flag_meanings"].split()
    n = len(meanings)
    if (n == 0 or meanings != known[:n] or masks.shape != (n,)
            or not np.array_equal(masks, np.asarray(expected["flag_masks"])[:n])):
        out.append(f"{flag_name!r} does not have the registry's flag_masks and "
                   "flag_meanings")
    unexplained = np.isnan(np.asarray(v, dtype=float)) & ~states.no_value_mask(f)
    if np.any(unexplained):
        out.append(f"{name!r} has {int(unexplained.sum())} NaN value(s) with no "
                   "'no value' state in its flag")
    uncertainty = f"{name}_uncertainty"
    if uncertainty in ds.variables:
        out.extend(_check_uncertainty(ds, name, var))
    elif uncertainty not in listed:
        out.append(f"{uncertainty!r} is absent but not listed in 'availability'")
    return out


def _check_uncertainty(ds, name, var):
    """A present <name>_uncertainty: dimensions, units and type of <name>, a
    comment saying what kind it is, named in <name>'s ancillary_variables,
    and NaN wherever <name> is NaN (it has no flag of its own)."""
    out = []
    label = f"{name}_uncertainty"
    v, u = ds[name], ds[label]
    if u.dims != v.dims:
        out.append(f"{label!r} has dimensions {u.dims}, not those of {name!r}")
        return out
    if u.attrs.get("units") != v.attrs.get("units"):
        out.append(f"{label!r} has units {u.attrs.get('units')!r}, not those of "
                   f"{name!r} ({v.attrs.get('units')!r})")
    allowed_types = [np.dtype(t) for t in var.get("dtypes", ("float32",))]
    if u.dtype not in allowed_types:
        out.append(f"{label!r} is {u.dtype}, expected "
                   + " or ".join(str(t) for t in allowed_types))
    if not str(u.attrs.get("comment", "")).strip():
        out.append(f"{label!r} has no 'comment' saying what kind of uncertainty "
                   "it is")
    if label not in str(v.attrs.get("ancillary_variables", "")).split():
        out.append(f"{name!r} does not name {label!r} in ancillary_variables")
    extra = (np.isnan(np.asarray(v, dtype=float))
             & ~np.isnan(np.asarray(u, dtype=float)))
    if np.any(extra):
        out.append(f"{label!r} has {int(extra.sum())} value(s) where {name!r} is "
                   "NaN")
    return out
