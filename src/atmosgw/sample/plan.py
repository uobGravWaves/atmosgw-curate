"""
The sampling plan: where each measurement is, which way it looks and how wide
its blob is.

Inputs and outputs
------------------
``make_plan(obs, characterisation, *, line_of_sight=None, lon_mean="circular")``
-> an ``xarray.Dataset`` on (``profile``, ``level``). ``obs``: a "profile"
Dataset (``load_limb_sounders``) with ``latitude``, ``longitude``, ``time``,
``altitude`` and ``pressure``; or a native "swath" (``load_nadir_sounders``):
the plan is then on the swath's own dimensions and holds what ``nadir``
describes (``plan_dims(plan)`` gives the dimensions). ``characterisation``: a
mapping, a path or a
name (see ``characterisation``). ``line_of_sight`` (None): an optional array
of azimuths in degrees, shape (profile,) or (profile, level), that replaces
the characterisation's rule. ``lon_mean`` ("circular"): how the ``track_offset``
rule averages the longitudes of a profile; "arithmetic" is MATLAB's ``nanmean``
(used by the MATLAB-matching mode, ``matlab``), and is wrong for a profile
that straddles +/-180 degrees (``docs/sample/quirks.md``, Q6).

Variables, all (profile, level): float64 ``latitude`` (degrees_north),
``longitude`` (degrees_east), ``pressure`` (hPa), ``altitude`` (km, copied
from ``obs`` for information; it also selects the width from a table),
``horizontal_viewing_angle`` (degree; WH2018's alpha, clockwise from north),
``vertical_viewing_angle`` (degree; WH2018's beta, anticlockwise from nadir:
90 for limb sounders), ``sigma_x``, ``sigma_y``, ``sigma_z`` (km);
``time`` datetime64[us]; ``valid`` (bool); ``source_profile`` and
``source_file`` if ``obs`` has them (1-based, untouched).

Attributes: ``format`` "sampling_plan", ``plan_version`` 1, ``instrument``,
``characterisation`` (the id), ``characterisation_sha256``,
``line_of_sight_rule``, ``built_from`` (JSON of the attributes of ``obs``) and,
if the characterisation has a ``[sampling]`` table, ``fine_grid`` (three ints) and
``extent_sigma``: the instrument's default integration. The plan also carries
copies of the observation variables the sampled output keeps
(``OBSERVATION_KEEP``, as ``observation_<name>``, unchanged) and the names of
the observations' data variables (``observation_data_vars``, JSON), so that
``sample_model`` can be run from a saved plan (``files.save_plan``) without
the observations; ``observations_from_plan(plan)`` rebuilds them.

``sampling_settings(plan, fine_grid=None, extent_sigma=None)`` -> ``(nodes,
extent_sigma)``: an argument that is given wins, then the plan's ``fine_grid`` and
``extent_sigma`` attributes, then ``DEFAULT_FINE_GRID`` and 4.0. Every sampling
function resolves its settings this way.

A measurement is sampled only where ``valid``: latitude, longitude, pressure
(positive), time, azimuth and the three sigmas are finite (sigmas positive).

``check_plan(plan)``: raises ValueError listing every problem. ``plan_valid
(plan)``: the ``valid`` mask recomputed from the plan's values.

Line-of-sight rules (``line_of_sight.rule`` of the characterisation):

- ``file_variable``: the variable named in the characterisation, from ``obs``
  ((profile, level), or (profile,) repeated over levels). Absent: error naming
  ``load_limb_sounders(..., additional_vars=[name])``.
- ``saber_los``: ``obs["line_of_sight_azimuth"]`` (atmosgw-curate's name).
  Absent: error naming ``saber_los=True``.
- ``track_offset``: as MATLAB ``oif_mergedlimb.m``: the bearing between
  consecutive profiles' positions (means over levels of latitude and of
  longitude, the longitude mean circular, NaN ignored) as a backward
  difference, the first two profiles taking the third's value (with fewer than
  three profiles, the last one's), then ``wrapTo180(bearing - offset_degrees)``
  (bearing MINUS offset), repeated over levels. With ``lon_mean="arithmetic"``
  the longitude mean is the arithmetic one, as MATLAB.
- ``across_track`` (swaths): across track, away from the satellite
  (``nadir.look_azimuth``).

Science
-------
Sigma = FWHM / (2 sqrt(2 ln 2)), the FWHM from the characterisation at the
observation's altitude. ``offset_degrees`` applies to ``track_offset`` only;
for the other rules it is ignored. UNVERIFIED: that the stored
``horizontal_viewing_angle`` of each loader is the bearing of +X of the blob
frame (the direction the instrument looks along, in degrees clockwise from
north); this is the characterisation's responsibility.

Origin
------
New code; ``track_offset`` ports lines 178-186 of ``oif_mergedlimb.m``
(Model-Sampling, commit 9e2c32b).

Validation
----------
``tests/sample/test_plan.py``.

Status
------
New and preliminary. AI-written (Claude); not yet reviewed line by line.

Usage
-----
>>> from atmosgw.sample.plan import make_plan  # doctest: +SKIP
>>> plan = make_plan(obs, "HIRDLS-TEMPERATURE-gaussian/2")  # doctest: +SKIP

Change log
----------
2026/12/02 [Claude] first version
2026/12/02 [Claude] lon_mean option (MATLAB's arithmetic longitude mean)
2026/12/02 [Claude] per-instrument nodes and extent from [sampling]; sampling_settings
2026/12/03 [Claude] the plan carries the observation variables the output keeps
2026/12/03 [Claude] renamed after Wright and Hindley (2018) (fine_grid, x/y/z, ...)
2026/12/03 [Claude] vertical_viewing_angle is WH2018's beta (90 for limb, was 0)
2026/12/04 [Claude] native swaths (nadir sounders): plans on the swath's dimensions
"""

import json

import numpy as np
import xarray as xr

from atmosgw.curate.geodesy import azimuth
from atmosgw.sample.blob import DEFAULT_EXTENT_SIGMA, DEFAULT_FINE_GRID, fwhm_to_sigma
from atmosgw.sample.characterisation import (
    read_characterisation,
    vertical_kernel,
    widths_at,
)
from atmosgw.sample.nadir import swath_measurements

PLAN_DIMS = ("profile", "level")
SWATH_DIMS = (("along_track", "cross_track", "level"),
              ("along_track", "cross_track", "channel"))
LON_MEANS = ("circular", "arithmetic")
_PLAN_FLOATS = ("latitude", "longitude", "pressure", "altitude",
                "horizontal_viewing_angle", "vertical_viewing_angle", "sigma_x",
                "sigma_y", "sigma_z")
_UNITS = {"latitude": "degrees_north", "longitude": "degrees_east",
          "pressure": "hPa", "altitude": "km", "horizontal_viewing_angle": "degree",
          "vertical_viewing_angle": "degree", "sigma_x": "km", "sigma_y": "km",
          "sigma_z": "km"}
_PLAN_ATTRS = ("format", "plan_version", "instrument", "characterisation",
               "characterisation_sha256", "line_of_sight_rule", "built_from")
# variables of the observations that stay true of the sampled data (the output
# keeps them); the plan carries copies so that it can be sampled without them
OBSERVATION_KEEP = ("latitude", "longitude", "time", "altitude", "pressure",
                    "pressure_flag", "pressure_uncertainty", "source_profile",
                    "source_file", "original_files", "dx")
# the same for swaths (no pressure in the AIRS files)
SWATH_KEEP = ("latitude", "longitude", "time", "altitude", "granule", "granule_day",
              "segment", "channel_name", "channel_wavenumber", "day_retrieval",
              "source_file", "source_row", "original_files", "original_file_version")


def make_plan(obs, characterisation, *, line_of_sight=None, lon_mean="circular"):
    """The sampling plan of obs (see the module docstring)."""
    if lon_mean not in LON_MEANS:
        raise ValueError(f"lon_mean is {lon_mean!r}; available: "
                         f"{', '.join(LON_MEANS)}.")
    char = read_characterisation(characterisation)
    kind = obs.attrs.get("format")
    if kind not in ("profile", "swath"):
        raise ValueError("make_plan needs a 'profile' Dataset (load_limb_sounders) or "
                         "a native 'swath' (load_nadir_sounders); its 'format' "
                         f"attribute is {kind!r}.")
    needed = ("latitude", "longitude", "time") + (
        ("altitude", "pressure") if kind == "profile" else ())
    absent = [n for n in needed if n not in obs.variables]
    if absent:
        raise ValueError(f"the observations lack {', '.join(absent)}.")
    if kind == "swath":
        dims, out, extra, rule_used = swath_measurements(obs, char, line_of_sight)
    elif vertical_kernel(char) == "along_line_of_sight":
        raise ValueError(f"characterisation {char['id']!r} is for a nadir sounder: "
                         "it needs a native swath (load_nadir_sounders).")
    else:
        dims, extra = PLAN_DIMS, {"variables": {}, "attrs": {}}
        out, rule_used = _profile_measurements(obs, char, line_of_sight, lon_mean)

    plan = xr.Dataset(coords={d: obs[d] for d in dims if d in obs.coords})
    for name in _PLAN_FLOATS:
        plan[name] = (dims, out[name], {"units": _UNITS[name]})
    plan["time"] = (dims, out["time"])
    for name in ("source_profile", "source_file"):
        if name in obs.variables and obs[name].dims == dims:
            plan[name] = (dims, obs[name].transpose(*dims).values,
                          dict(obs[name].attrs))
    for name, variable in extra["variables"].items():
        plan[name] = variable
    plan.attrs = extra["attrs"]  # (read by plan_valid; ordered below)
    plan["valid"] = (dims, plan_valid(plan), {
        "comment": "True where the measurement is sampled: all of latitude, "
                   "longitude, pressure, time, azimuth and the three sigmas are "
                   "finite"})
    plan.attrs = {
        "format": "sampling_plan", "plan_version": 1,
        "instrument": char["instrument"], "characterisation": char["id"],
        "characterisation_sha256": char["sha256"], "line_of_sight_rule": rule_used,
        "built_from": json.dumps(dict(obs.attrs), default=_json_default),
        **extra["attrs"],
    }
    if "sampling" in char:
        plan.attrs["fine_grid"] = [int(n) for n in char["sampling"]["fine_grid"]]
        plan.attrs["extent_sigma"] = float(char["sampling"]["extent_sigma"])
        if kind == "swath" and "altitude_range_km" in char["sampling"]:
            plan.attrs["altitude_range_km"] = [
                float(v) for v in char["sampling"]["altitude_range_km"]]
    for name in OBSERVATION_KEEP if kind == "profile" else SWATH_KEEP:
        if name in obs.variables:
            plan[f"observation_{name}"] = obs[name].copy(deep=True)
    plan.attrs["observation_data_vars"] = json.dumps(list(obs.data_vars))
    return plan


def plan_dims(plan):
    """The dimensions of a plan's measurements: ``PLAN_DIMS`` for limb
    sounders, one of ``SWATH_DIMS`` for nadir sounders."""
    return tuple(plan["latitude"].dims)


def along_line_of_sight(plan):
    """True for a plan whose vertical sensitivity lies along the line of sight
    (nadir sounders: the blob slants)."""
    return plan.attrs.get("vertical_kernel") == "along_line_of_sight"


def observations_from_plan(plan):
    """``(obs, dropped)``: the observations' variables a plan carries
    (``observation_*``) as a Dataset of the observations' format with their
    attributes, and the names of the observations' other data variables (which
    the sampled output lists as no longer present). ValueError for a plan made
    without them."""
    carried = [n for n in dict.fromkeys(OBSERVATION_KEEP + SWATH_KEEP)
               if f"observation_{n}" in plan.variables]
    if "observation_data_vars" not in plan.attrs or not carried:
        raise ValueError("this plan does not carry the observations' variables "
                         "(made by an earlier version, or edited): sample it with "
                         "the observations, or make the plan again.")
    obs = xr.Dataset({n: plan[f"observation_{n}"].copy(deep=True) for n in carried},
                     coords={d: plan[d] for d in plan_dims(plan) if d in plan.coords})
    obs.attrs = json.loads(plan.attrs["built_from"])
    names = json.loads(plan.attrs["observation_data_vars"])
    return obs, [n for n in names if n not in carried]


def sampling_settings(plan, fine_grid=None, extent_sigma=None):
    """``(nodes, extent_sigma)``: the arguments if given, else the plan's
    attributes (from the characterisation's [sampling] table), else
    ``DEFAULT_FINE_GRID`` and 4.0."""
    if fine_grid is None:
        fine_grid = plan.attrs.get("fine_grid", DEFAULT_FINE_GRID)
    if extent_sigma is None:
        extent_sigma = plan.attrs.get("extent_sigma", DEFAULT_EXTENT_SIGMA)
    return tuple(int(n) for n in fine_grid), float(extent_sigma)


def plan_valid(plan):
    """Bool array (the plan's dimensions): measurements the plan lets be
    sampled. A "tabulated" kernel needs finite coefficients instead of
    ``sigma_z``; an along-line-of-sight one a finite beta."""
    dims = plan_dims(plan)
    tabulated = plan.attrs.get("kernel") == "tabulated"

    def values(name):
        return np.asarray(plan[name].transpose(*dims, ...).values)

    with np.errstate(invalid="ignore"):
        ok = ~np.isnat(values("time"))
        for name in ("latitude", "longitude", "horizontal_viewing_angle"):
            ok &= np.isfinite(values(name))
        ok &= np.isfinite(values("pressure")) & (values("pressure") > 0)
        for name in ("sigma_x", "sigma_y") + (() if tabulated else ("sigma_z",)):
            ok &= np.isfinite(values(name)) & (values(name) > 0)
        if tabulated:
            ok &= (values("kernel_index") >= 0) & np.all(
                np.isfinite(values("kernel_coefficients")), axis=-1)
        if along_line_of_sight(plan):
            ok &= np.isfinite(values("vertical_viewing_angle"))
    return ok


def check_plan(plan):
    """Raise ValueError listing every way plan is not a valid sampling plan."""
    bad = []
    if plan.attrs.get("format") != "sampling_plan":
        bad.append(f"attribute 'format' is {plan.attrs.get('format')!r}, not "
                   "'sampling_plan'")
    bad.extend(f"missing attribute {a!r}" for a in _PLAN_ATTRS
               if a not in plan.attrs)
    dims = plan_dims(plan) if "latitude" in plan.variables else PLAN_DIMS
    if dims != PLAN_DIMS and dims not in SWATH_DIMS:
        bad.append(f"the measurements have dimensions {dims}, not {PLAN_DIMS} or "
                   f"one of {SWATH_DIMS}")
    for name in _PLAN_FLOATS + ("time",):
        if name not in plan.variables:
            bad.append(f"missing variable {name!r}")
            continue
        if tuple(plan[name].dims) != dims:
            bad.append(f"{name!r} has dimensions {plan[name].dims}, not {dims}")
        elif name == "time":
            if plan[name].dtype != np.dtype("datetime64[us]"):
                bad.append(f"'time' is {plan[name].dtype}, not datetime64[us]")
        elif plan[name].dtype != np.float64:
            bad.append(f"{name!r} is {plan[name].dtype}, not float64")
    if not bad:
        valid = plan_valid(plan)
        if "valid" in plan.variables and not np.array_equal(
                plan["valid"].transpose(*dims).values, valid):
            bad.append("'valid' does not match the finite values of the plan")
        lat = plan["latitude"].values[valid]
        if np.any(np.abs(lat) > 90):
            bad.append("latitude outside [-90, 90] in a valid measurement")
    if bad:
        raise ValueError("Invalid sampling plan:\n- " + "\n- ".join(bad))


# supporting functions


def _profile_measurements(obs, char, line_of_sight, lon_mean):
    """``(out, rule)``: the plan's arrays of a profile Dataset (limb
    sounders), and the line-of-sight rule used."""
    shape = tuple(obs.sizes[d] for d in PLAN_DIMS)

    def get(name):
        return obs[name].transpose(*PLAN_DIMS).values

    out = {name: np.asarray(get(name), dtype=np.float64)
           for name in ("latitude", "longitude", "pressure", "altitude")}
    out["time"] = np.asarray(get("time")).astype("datetime64[us]")
    rule = char["line_of_sight"]["rule"]
    if line_of_sight is not None:
        azimuth_values = _as_grid(line_of_sight, shape, "line_of_sight")
        rule_used = f"{rule} (replaced by the line_of_sight argument)"
    else:
        azimuth_values = _line_of_sight(obs, char, out, shape, lon_mean)
        rule_used = rule
        if rule == "track_offset" and lon_mean == "arithmetic":
            rule_used = f"{rule} (arithmetic longitude mean, as MATLAB)"
    out["horizontal_viewing_angle"] = azimuth_values
    out["vertical_viewing_angle"] = np.full(shape, 90.0)  # beta: limb sounders
    along, across, vertical = widths_at(char, out["altitude"])
    out["sigma_x"] = fwhm_to_sigma(along)
    out["sigma_y"] = fwhm_to_sigma(across)
    out["sigma_z"] = fwhm_to_sigma(vertical)
    return out, rule_used


def _line_of_sight(obs, char, out, shape, lon_mean="circular"):
    los = char["line_of_sight"]
    rule = los["rule"]
    if rule == "file_variable":
        name = los["variable"]
        if name not in obs.variables:
            raise ValueError(
                f"the observations have no variable {name!r}, which the "
                f"characterisation {char['id']!r} needs for the line of sight. "
                f"Load it with load_limb_sounders(..., additional_vars=[{name!r}]).")
        return _as_grid(obs[name], shape, name, obs=obs)
    if rule == "saber_los":
        # atmosgw-curate's variable keeps its own name
        if "line_of_sight_azimuth" not in obs.variables:
            raise ValueError(
                "the observations have no 'line_of_sight_azimuth', which the "
                f"characterisation {char['id']!r} needs. Load SABER with "
                "load_limb_sounders(..., saber_los=True).")
        return _as_grid(obs["line_of_sight_azimuth"], shape,
                        "line_of_sight_azimuth", obs=obs)
    return _track_offset(out["latitude"], out["longitude"],
                         float(los["offset_degrees"]), lon_mean)


def _as_grid(values, shape, name, obs=None):
    """Azimuths as a float64 (profile, level) array from (profile,) or 2-D."""
    if isinstance(values, xr.DataArray):
        if values.dims == ("profile",):
            values = values.values
        elif set(values.dims) == set(PLAN_DIMS):
            values = values.transpose(*PLAN_DIMS).values
        else:
            raise ValueError(f"{name!r} has dimensions {values.dims}; expected "
                             "('profile',) or ('profile', 'level').")
    values = np.asarray(values, dtype=np.float64)
    if values.shape == shape:
        return values.copy()
    if values.shape == (shape[0],):
        return np.repeat(values[:, None], shape[1], axis=1)
    raise ValueError(f"{name!r} has shape {values.shape}; expected {shape} or "
                     f"({shape[0]},).")


def _track_offset(lat, lon, offset_degrees, lon_mean="circular"):
    """The MATLAB rule: wrapTo180(bearing of the track - offset), per profile."""
    mean_lat = _nanmean_rows(lat)
    if lon_mean == "arithmetic":
        # as MATLAB's nanmean: wrong for a profile that straddles +/-180
        mean_lon = _nanmean_rows(lon)
    else:
        # circular mean: a profile whose levels straddle +/-180 has no meaningful
        # arithmetic mean (MATLAB's nanmean has that fault; see docs/sample/quirks.md
        # Q6)
        mean_lon = np.rad2deg(np.arctan2(_nanmean_rows(np.sin(np.deg2rad(lon))),
                                         _nanmean_rows(np.cos(np.deg2rad(lon)))))
    n = mean_lat.size
    bearing = np.full(n, np.nan)
    if n > 1:
        bearing[1:] = azimuth(mean_lat[:-1], mean_lon[:-1], mean_lat[1:],
                              mean_lon[1:])
    # the first two profiles take the third's value (MATLAB: Azim(1:2) = Azim(3))
    if n >= 3:
        bearing[:2] = bearing[2]
    elif n == 2:
        bearing[0] = bearing[1]
    azimuth_values = _wrap_to_180(bearing - offset_degrees)
    return np.repeat(azimuth_values[:, None], lat.shape[1], axis=1)


def _nanmean_rows(a):
    finite = np.isfinite(a)
    count = finite.sum(axis=1)
    total = np.where(finite, a, 0.0).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / count, np.nan)


def _wrap_to_180(angle):
    """Degrees wrapped to [-180, 180] as MATLAB wrapTo180: values inside
    unchanged, positive odd multiples of 180 become 180."""
    angle = np.array(angle, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        outside = (angle < -180) | (angle > 180)
    shifted = angle[outside] + 180
    wrapped = np.mod(shifted, 360)
    wrapped[(wrapped == 0) & (shifted > 0)] = 360
    angle[outside] = wrapped - 180
    return angle


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return str(value)
