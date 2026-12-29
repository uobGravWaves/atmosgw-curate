"""Grid nadir-sounder swaths: gaps filled along track, a regular grid in
distance, and, for 3-D products, a regular vertical grid.

``grid_nadir_sounders(ds, **options)`` -> Dataset in the swath format on
(``along_track``, ``cross_track``, ``level``), segment by segment, for
``detrend`` and ``analyse_waves``. ``ds``: a native swath
(``load_nadir_sounders``, or a model sampled at its pixels); its
``instrument`` selects the defaults (``obs._nadir_common.GEOMETRY``). Other
formats and gridded data are refused. Port of the regridding of
``prep_airs_3d.m``; CrIS footprint regridding and gap filling are new.

Options (None gives the value in brackets; MATLAB name):

- ``n_cross`` (int, [90]; ``NXT``), ``n_along`` (int per granule, [135];
  ``NAT`` is the total), or ``dx_cross``, ``dx_along`` (km; ``dXT``,
  ``dAT``). With ``dx_cross`` the axis is centred, one point on the middle
  (Q20); ``n_cross`` runs edge to edge.
  ``n_along`` "native" (AIRS's default with a fixed ``cross_width_km``; IASI
  if given): one row per native scan, not interpolated along track, so a scan
  grids the same however the day is cut into granules; ``distance_along`` is
  then irregular (AIRS: about 1 %, with latitude) and ``grid_spacing_km``
  gives its mean, which the spectral analysis takes as constant. A scan step
  more than 5 % from its neighbours' (a missing or misplaced scan) starts a
  new segment, so each segment stays evenly spaced.
- ``cross_width_km`` (km, [AIRS 1755, IASI 2085; CrIS "data"]): fixed width, so a
  scan grids the same whatever else is loaded; any two of it, ``n_cross``,
  ``dx_cross`` fix the axis; "data": over the median loaded scan.
- ``cross_centre_km`` (km, [AIRS 5.6, IASI 15.8, CrIS 0]; not with "data"):
  axis centre from the scan's middle pixel, positive towards its last pixel
  (CrIS: from the track, right of it).
- ``interp_type`` (["linear"] or "nearest"; ``Interpolant``) and
  ``extrapolate`` (bool, [False]): horizontal only; vertical is linear.
- ``height_scale`` (array, km, 3-D only; [3 km steps from the lowest native
  level]; ``VerticalSpacing``): give the native ``altitude`` to keep native
  levels. The default is anchored on the lowest level the input has, so a
  loader ``height_range`` moves it: put vertical ranges on the gridder.
- ``height_range`` ((min, max) km; [(0, inf)]): clips ``height_scale``
  (UserWarning if beyond the loader's own ``height_range``).
- ``fill_gaps`` (["linear"] for IASI, ["none"] for AIRS and CrIS; or
  "nearest", ties to the later row): fill NaN of the main variable along
  track in native row number, within a segment (ends: nearest value), never
  at ``bad_geolocation``; filled values have only the state ``filled``;
  counts in the variable's ``comment``. Warns above 5 % filled.
- ``fill_max_scans`` (int, [5]): longer runs of missing rows are left
  unfilled; ``np.inf``: no limit (MATLAB).
- ``dx``, ``dy`` (bool, [False]): also return great-circle distances (km)
  from the previous along-track row (NaN in each segment's first) and the
  previous cross-track point (NaN in the first column).
- ``like`` (Dataset): grid exactly as ``like`` was (its ``gridding``,
  including the cross-track axis); no other option allowed, and ``ds`` must
  have like's native geolocation (SHA-256).

Output: per-pixel variables regridded (datetime64 by nearest;
``day_retrieval`` recomputed at the output positions), along-track variables
from the nearest native row, ``segment``, ``distance_along`` (km from each
segment's start), ``distance_cross`` (km); 3-D: per-pixel floats
interpolated to ``altitude``. The main variable is ``temperature`` if
present, else ``brightness_temperature``. Attributes ``grid_spacing_km``
([along, cross, vertical]), ``geolocation``, ``gap_fill``, ``gridding``.

Positions (Q14): each value's latitude and longitude are interpolated from
the native pixels it uses, with the same weights; the regular grid's own
where there is no value. One cross-track axis for all segments (fixed by
``cross_width_km``; "data": median over placeable scans); scans that cannot
be placed (bad position, no time, width under 0.5 or over 1.5 nominal) are
left out, and segments are not interpolated across; partial granules get
proportional rows. Cross-track points up to half a step beyond a segment's
edge take the edge value (``extrapolated``). With no two successive
placeable scans the result is empty, with a warning.

States: regridded points take the OR of the states of every input with
non-zero weight; bad values are already NaN unless the loader kept outliers,
so they spread; unexplained NaNs are ``no_observation``. Producer variables
take the main variable's states.

CrIS: fields of view do not lie on straight scan lines, so values are
interpolated barycentrically in Delaunay triangles of the footprints'
(along, cross) distances; fields of regard 1 and 30 are always left out; a
missing footprint makes nearby points NaN. Interpolation lowers variance
and wave amplitude (docs/validation.md).

>>> obs = load_nadir_sounders("2007-01-01", "AIRS")  # doctest: +SKIP
>>> obs_g = grid_nadir_sounders(obs)  # doctest: +SKIP
>>> model_g = grid_nadir_sounders(model, like=obs_g)  # doctest: +SKIP
"""

import numbers
import warnings

import numpy as np
import xarray as xr

from atmosgw.curate import swath
from atmosgw.curate.data import states
from atmosgw.curate.data.formats import swath_main_variable
from atmosgw.curate.grid._common import (
    SAMPLER_NEAREST,
    check_native,
    distance_to_previous,
    gridding_attr,
    gridding_settings,
    interpolated_altitude_attrs,
    loader_keep_outliers,
    native_record,
    numbers_to_times,
    other_times,
    times_to_numbers,
    warn_dropped_heights,
)
from atmosgw.curate.matlab_time import datenum_to_datetime, datetime_to_datenum
from atmosgw.curate.obs._common import check_flags
from atmosgw.curate.obs._nadir_common import GEOMETRY, derived_variable, placeable
from atmosgw.curate.obs._nadir_common import swap_along_cross as _swap
from atmosgw.curate.solar import day_retrieval

_NAME = "grid_nadir_sounders"
_GEOLOCATION = ("latitude", "longitude", "time")  # hashed, for like= (3-D: + altitude)
# per-pixel arrays of the private layer that are not regridded as extra fields
_PIXEL = ("Lat", "Lon", "Time", "Temp", "DayNight")
# along-track variables: Dataset name -> private-layer name
_ROWS = {"granule": "Granule", "granule_day": "Day", "segment": "Segment",
         "source_file": "SourceFile", "source_row": "SourceRow"}
_ATTRS = {
    "distance_along": {"units": "km",
                       "long_name": "along-track distance from the segment start"},
    "distance_cross": {"units": "km",
                       "long_name": "cross-track distance from the middle of the "
                                    "scan"},
    "dx": {"units": "km", "long_name": "great-circle distance from the previous "
                                       "along-track row, same cross-track point"},
    "dy": {"units": "km", "long_name": "great-circle distance from the previous "
                                       "cross-track point, same row"},
}
_GEOLOCATION_TEXT = ("the native pixel positions interpolated with the same weights "
                     "as the values (where there is no value: the regular grid's "
                     "position)")


def grid_nadir_sounders(ds, *, n_cross=None, n_along=None, dx_cross=None,
                        dx_along=None, interp_type=None, extrapolate=None,
                        height_scale=None, height_range=None, fill_gaps=None,
                        fill_max_scans=None, dx=None, dy=None, like=None,
                        cross_width_km=None, cross_centre_km=None):
    # (the module docstring, so that help(grid_nadir_sounders) shows it all)
    check_native(ds, "swath", _NAME)
    instrument = ds.attrs.get("instrument")
    if instrument not in GEOMETRY:
        raise ValueError(f"{_NAME} grids swaths of {', '.join(GEOMETRY)}, not "
                         f"{instrument!r} (attribute 'instrument').")
    three_d = "altitude" in ds.variables
    native = native_record(ds, _GEOLOCATION + (("altitude",) if three_d else ()))
    given = gridding_settings(_NAME, {
        "n_cross": n_cross, "n_along": n_along, "dx_cross": dx_cross,
        "dx_along": dx_along, "interp_type": interp_type, "extrapolate": extrapolate,
        "height_scale": height_scale, "height_range": height_range,
        "fill_gaps": fill_gaps, "fill_max_scans": fill_max_scans, "dx": dx, "dy": dy,
        "cross_width_km": cross_width_km, "cross_centre_km": cross_centre_km},
        like, native)
    data, main = _from_dataset(ds)
    settings = _resolve(given, instrument, data.get("Alt"), recorded=like is not None)
    if three_d:
        warn_dropped_heights(ds, settings["height_scale"], stacklevel=2)
    native["keep_outliers"] = loader_keep_outliers(ds, like)
    nearest = (tuple(other_times(ds, ("along_track", "cross_track")))
               + tuple(n for n in SAMPLER_NEAREST if n in ds.variables))
    data, note = _grid_arrays(data, settings, instrument, stacklevel=2,
                              nearest=nearest)
    return _to_dataset(ds, main, data, settings, native, note)


def _grid_arrays(data, settings, instrument, stacklevel=1, nearest=()):
    """Gap fill, horizontal regridding per segment, vertical grid; compared
    directly with the MATLAB reference outputs by the tests. Returns (data, note):
    gridded arrays (with DistAlong, DistCross, Spacing [cross, along, vertical]
    km, TrackLat, TrackLon: the grid's own positions; dx, dy if asked) and the
    gap-fill note (None if no fill ran).

    data: native arrays as _load_nadir_arrays returns them ([cross x along
    (x level)], datenums, Flags, Segment; consumed); settings: from _resolve
    (cross_axis set to the axis used); instrument: a key of GEOMETRY; nearest:
    other per-pixel fields regridded by nearest.
    """
    info = GEOMETRY[instrument]
    flags = data.pop("Flags")["Temp"]
    data["Temp"] = np.asarray(data["Temp"], dtype=float)
    lat = data["Lat"]
    n_rows = lat.shape[1]
    good = placeable(lat, data["Lon"], data["Time"], info["scan_width_km"])
    day_night = data.pop("DayNight", None) is not None
    # other per-pixel fields (additional_vars, the producer's variables),
    # regridded like the main variable
    extra = [n for n, v in data.items() if n not in _PIXEL and isinstance(v, np.ndarray)
             and v.ndim >= 2 and v.shape[:2] == lat.shape]

    # gaps filled along track (fill_gaps; IASI by default), at MATLAB's stage:
    # after the screen, before regridding; within segments of placeable scans
    note = _fill(data, flags, good, settings, instrument, stacklevel + 1)

    # evenly spaced rows over several granules drift off the scans, which damps
    # short waves (2 AIRS granules: amplitude about 15 %, momentum flux about
    # 35 % low), so warn; native rows (AIRS default) are not affected
    if settings["n_along"] != "native" and n_rows and "Granule" in data:
        granule, segment = np.asarray(data["Granule"]), np.asarray(data["Segment"])
        if any(np.unique(granule[segment == s]).size > 1 for s in np.unique(segment)):
            warnings.warn(
                f"{instrument}: consecutive granules are gridded together with "
                "evenly spaced along-track rows, which fall between the real scans "
                "and damp short waves (two AIRS granules: amplitude about 15 %, "
                "momentum flux about 35 % low). Grid one granule per call.",
                UserWarning, stacklevel=stacklevel + 1)

    # horizontal regridding, segment by segment
    spacing = [np.nan, np.nan, np.nan]
    if n_rows and _regriddable(data["Segment"], good):
        regridder = _regrid_footprints if info["regrid"] == "footprints" else _regrid
        data, flags, spacing[:2] = regridder(data, flags, settings, info, extra, good,
                                             nearest)
    else:
        if n_rows:
            warnings.warn("No two successive scans can be placed (positions or times "
                          "missing, e.g. fill values in the files, or scan widths "
                          "outside the instrument's range): the gridded Dataset is "
                          "empty.", stacklevel=stacklevel + 1)
        data, flags = _empty_grid(data, flags, settings, info, extra)
    settings["cross_axis"] = data["DistCross"]

    # vertical grid (3-D products; a 2-D product's last dimension is channels)
    if settings["height_scale"] is not None:
        z = np.asarray(data["Alt"], dtype=float).ravel()
        new_z = settings["height_scale"]
        data["Temp"], flags = _interpolate_with_states(z, data["Temp"], flags, new_z)
        # other per-pixel variables on the native levels: linearly, NaN outside
        for name in extra:
            value = np.asarray(data[name])
            if value.ndim == 3 and value.shape[2] == z.size and value.dtype.kind == "f":
                data[name] = swath.interpolate_levels(z, value, new_z)
        data["Alt"] = new_z
        steps = np.diff(new_z)
        if steps.size and np.allclose(steps, steps[0], rtol=0, atol=1e-9):
            spacing[2] = float(steps[0])
    data["Spacing"] = np.array(spacing)

    if day_night:  # (at the output positions and times)
        data["DayNight"] = day_retrieval(data["Time"], data["Lat"], data["Lon"],
                                         datenum=True)
    if settings["dx"] or settings["dy"]:
        data["dx"], data["dy"] = _distances(data["Lat"], data["Lon"], data["Segment"])
    data["Flags"] = {"Temp": flags}
    return data, note


# supporting functions


def _resolve(options, instrument, levels, recorded=False):
    """The gridding settings: those given (or recorded, with like=) with the
    instrument's defaults, checked; height_scale (None for 2-D) resolved and
    clipped to height_range (a recorded grid is kept as it is).
    """
    info = GEOMETRY[instrument]
    options = {"interp_type": "linear", "extrapolate": False,
               "fill_gaps": info["fill_gaps"], "fill_max_scans": 5, "dx": False,
               "dy": False, **options}
    check_flags(options, ("extrapolate", "dx", "dy"))
    interp_type = str(options["interp_type"]).lower()
    if interp_type not in ("linear", "nearest"):
        raise ValueError("interp_type must be 'linear' or 'nearest'.")
    fill = options["fill_gaps"]
    if not isinstance(fill, str) or fill.lower() not in ("linear", "nearest", "none"):
        raise ValueError("fill_gaps must be None (the instrument's default), "
                         "'linear', 'nearest' or 'none'.")
    most = options["fill_max_scans"]
    most = np.inf if most == "inf" else most  # (as the gridding record writes it)
    if (isinstance(most, bool) or not isinstance(most, numbers.Real) or most < 1
            or not (most == np.inf or float(most).is_integer())):
        raise ValueError("fill_max_scans must be a whole number of at least 1, or "
                         "np.inf (no limit).")
    for label in ("n_cross", "n_along"):
        value = options.get(label)
        if label == "n_along" and value == "native":
            continue  # (checked below)
        if value is not None and (not float(value).is_integer() or value < 2):
            raise ValueError(f"{label} must be a whole number of at least 2.")
    for label in ("dx_cross", "dx_along"):
        if options.get(label) is not None and not options[label] > 0:
            raise ValueError(f"{label} must be a spacing in km greater than 0.")
    height_scale = options.get("height_scale")
    height_range = options.get("height_range")
    if levels is None:
        if height_scale is not None or height_range is not None:
            raise TypeError("height_scale and height_range apply to 3-D products "
                            "only (2-D: the last dimension is channels).")
    else:
        height_scale = (swath.regular_levels(levels, 3.0) if height_scale is None
                        else np.asarray(height_scale, dtype=float).ravel())
        if not recorded:
            low, high = (float(h) for h in (height_range or (0, np.inf)))
            height_scale = height_scale[(height_scale >= low) & (height_scale <= high)]
    dx_cross, dx_along = options.get("dx_cross"), options.get("dx_along")
    cross_axis = options.get("cross_axis")
    # (n_cross, dx_cross) as before: dx_cross, if given, wins; the MATLAB axis
    # (_cross_axis "first_scan") and cross_width_km "data" use them so
    matlab_cross = (None if dx_cross is not None else int(options.get("n_cross")
                                                          or info["n_cross"]),
                    None if dx_cross is None else float(dx_cross))
    width, centre, n_cross, dx_cross = _cross_settings(options, info, recorded,
                                                       matlab_cross)
    # along track: n_along "native" (AIRS's default with a fixed width) keeps
    # the native scans, one row each, so a scan grids the same however the
    # day is cut into granules; otherwise evenly spaced over each segment
    n_along = options.get("n_along")
    fixed_lines = not isinstance(width, str) and info["regrid"] != "footprints"
    native_along = fixed_lines and dx_along is None and (
        n_along == "native" or n_along is None and info.get("native_rows", False))
    if n_along == "native" and not native_along:
        raise ValueError('n_along="native" needs a fixed cross_width_km and no '
                         "dx_along (scan-line instruments: AIRS, IASI).")
    return {
        "n_cross": n_cross, "dx_cross": dx_cross,
        "cross_width_km": width, "cross_centre_km": centre,
        "_matlab_cross": matlab_cross,
        "cross_axis": None if cross_axis is None else np.asarray(cross_axis,
                                                                 dtype=float),
        "n_along": ("native" if native_along else None if dx_along is not None
                    else int(n_along or info["rows_per_granule"])),
        "dx_along": None if dx_along is None else float(dx_along),
        "interp_type": interp_type, "extrapolate": bool(options["extrapolate"]),
        "height_scale": height_scale, "fill_gaps": fill.lower(),
        "fill_max_scans": most if most == np.inf else int(most),
        "dx": bool(options["dx"]), "dy": bool(options["dy"])}


def _cross_settings(options, info, recorded, matlab_cross):
    """(cross_width_km, cross_centre_km, n_cross, dx_cross) of the cross-track
    axis. "data": the old axis, from the median of the scans loaded (centre
    None; n_cross, dx_cross as matlab_cross). A width (km): any two of width,
    n_cross and dx_cross fix the axis (one of n_cross, dx_cross alone: with
    the instrument's width; all three must agree), and all four are returned
    as used (width: the axis's span, which with dx_cross may be under the
    width asked for: whole steps). recorded: a like= record; one made before
    cross_width_km existed used "data".
    """
    n, dx = options.get("n_cross"), options.get("dx_cross")
    width, centre = options.get("cross_width_km"), options.get("cross_centre_km")
    width_given = width is not None
    if width is None:
        width = "data" if recorded else info["cross_width_km"]
    if isinstance(width, str):
        if width != "data":
            raise ValueError("cross_width_km must be a width in km greater than 0, "
                             f"or 'data'; got {width!r}.")
        if centre is not None and not recorded:
            raise ValueError("cross_centre_km applies to a fixed cross_width_km, "
                             "not 'data' (the axis spans the median scan).")
        return "data", None, matlab_cross[0], matlab_cross[1]
    if (isinstance(width, bool) or not isinstance(width, numbers.Real)
            or not np.isfinite(width) or not width > 0):
        raise ValueError("cross_width_km must be a width in km greater than 0, or "
                         f"'data'; got {width!r}.")
    centre = info["cross_centre_km"] if centre is None else centre
    if (isinstance(centre, bool) or not isinstance(centre, numbers.Real)
            or not np.isfinite(centre)):
        raise ValueError(f"cross_centre_km must be a number of km; got {centre!r}.")
    width = float(width)
    if n is not None and dx is not None:
        span = (int(n) - 1) * float(dx)
        if not width_given:  # (n_cross and dx_cross: the width they make)
            width = span
        elif abs(span - width) > 1e-9 * width:
            raise ValueError(
                f"cross_width_km ({width:g}), n_cross ({int(n)}) and dx_cross "
                f"({float(dx):g}) disagree: (n_cross - 1) * dx_cross = {span:g} "
                "km. Give any two of them.")
        n = int(n)
    elif dx is not None:  # (centred: as many whole steps as fit either side)
        k = int(np.floor(0.5 * width / float(dx) * (1 + 1e-9)))
        if k < 1:
            raise ValueError(f"dx_cross ({float(dx):g} km) leaves fewer than 2 "
                             f"points across cross_width_km ({width:g} km).")
        n, width = 2 * k + 1, 2 * k * float(dx)
    else:
        n = int(n or info["n_cross"])
    return width, float(centre), n, width / (n - 1)


def _fixed_cross_axis(settings):
    """The cross-track axis (km) fixed by settings' cross_width_km,
    cross_centre_km and n_cross, edge to edge; None for "data"."""
    width = settings.get("cross_width_km", "data")
    if isinstance(width, str):
        return None
    centre = settings["cross_centre_km"]
    return swath._matlab_linspace(centre - 0.5 * width, centre + 0.5 * width,
                                  settings["n_cross"])


def _from_dataset(ds):
    """(data, main) of a native swath: arrays as _load_nadir_arrays returns them
    and the main variable's name. The main variable gets a trailing axis if it
    has none; "derived" is cleared from its states (set again by origin).
    """
    main = swath_main_variable(ds)
    value, flags = ds[main].values, ds[f"{main}_flag"].values
    flags = flags & ~states.FLAG_DTYPE(states.state("derived").bit)
    if value.ndim == 2:
        value, flags = value[..., None], flags[..., None]
    data = {"Lat": _swap(ds["latitude"].values), "Lon": _swap(ds["longitude"].values),
            "Time": datetime_to_datenum(_swap(ds["time"].values)),
            "Temp": _swap(value).astype(float), "Flags": {"Temp": _swap(flags)}}
    for name, key in _ROWS.items():
        if name in ds.variables:
            data[key] = ds[name].values
    data["Segment"] = data["Segment"].astype(float)
    if "altitude" in ds.variables:
        data["Alt"] = ds["altitude"].values.astype(float)
    if "day_retrieval" in ds.variables:
        data["DayNight"] = _swap(ds["day_retrieval"].values)
    known = ("latitude", "longitude", "time", main, "day_retrieval")
    for name, var in ds.variables.items():  # (data variables or coordinates)
        if (var.dims[:2] == ("along_track", "cross_track")
                and not name.endswith("_flag") and name not in known):
            value = var.values
            if value.dtype.kind == "M":  # (other times: microseconds, by nearest)
                value = times_to_numbers(value)
            data[name] = _swap(value)
    return data, main


def _fill(data, flags, good, settings, instrument, stacklevel):
    """Fill gaps of data["Temp"] along track in place, with their states; good:
    placeable rows. Returns the comment note, or None if no fill ran.
    """
    method = settings["fill_gaps"]
    most = _max_scans(settings)
    if method == "none" or not data["Lat"].shape[1]:
        return None
    n_filled, n_left, n_bad = _fill_along_track(data["Temp"], flags, data["Segment"],
                                                good, method, most)
    total = int(data["Temp"].size)
    rule = ("linearly in along-track row number between the nearest values "
            "either side" if method == "linear" else "from the nearest along-track row")
    limit = "" if most is None else f", runs of at most {most} along-track rows"
    text = (f"gaps filled along track {rule} (at a segment's ends: the nearest "
            f"value; within segments{limit}): {n_filled} of {total} values "
            f"({100 * n_filled / max(total, 1):.2f} %; {n_bad} removed as bad, "
            f"e.g. screened or out of range, {n_filled - n_bad} missing), "
            "state 'filled'")
    if n_left:
        longer = "" if most is None else "in longer runs or "
        text += (f"; {n_left} NaN values {longer}at a position and level with "
                 "no value in their segment left as they were")
    if n_filled > 0.05 * total:
        warnings.warn(
            f"{100 * n_filled / total:.1f} % of the {instrument} values gridded "
            f"were filled along track (fill_gaps={method!r}); they have the state "
            "'filled' and are counted in the main variable's comment.",
            stacklevel=stacklevel + 1)
    return text


def _max_scans(settings):
    """fill_max_scans as _fill_along_track takes it (None: no limit)."""
    most = settings["fill_max_scans"]
    return None if most == np.inf else int(most)


def _fill_text(settings):
    """The gap_fill attribute, e.g. "linear(max_scans=5)", or "none"."""
    method = settings["fill_gaps"]
    return method if method == "none" else f"{method}(max_scans={_max_scans(settings)})"


def _regrid(data, flags, settings, info, extra, placeable, nearest=()):
    """Regrid every segment; returns (data, flags, (cross km, along km)). The
    extras named in nearest are regridded by nearest."""
    lat, lon = data["Lat"], data["Lon"]
    segment = data["Segment"]
    by_median = settings.get("_cross_axis", "median") != "first_scan"
    n_cross, dx_cross = settings.get("_matlab_cross", (settings["n_cross"],
                                                       settings["dx_cross"]))
    if not by_median:
        # (MATLAB: the first scan of the first segment that can be placed;
        # kept for the comparison with MATLAB in the tests)
        first = np.flatnonzero(segment == segment[placeable][0])
        cross = swath.swath_distances(lat[:, first], lon[:, first])["cross"]
    else:
        # the median over every scan that can be placed, so one scan does not
        # set the grid for all, and a granule's grid hardly depends on what
        # else is loaded (Q14)
        cross_all = _scan_cross_distances(lat, lon)  # [cross x rows]
        cross = np.nanmedian(cross_all[:, placeable], axis=1)
    # (cross_width_km: fixed, the same whatever is loaded, so a scan grids
    # the same alone or with others; "data": over the median scan, dx_cross:
    # whole steps either side of the swath's middle, one point on it, where
    # the data are best; MATLAB, kept with "first_scan": from the edge pixel.
    # n_cross: linspace over the range either way. like=: the axis recorded)
    fixed = _fixed_cross_axis(settings) if by_median else None
    per_scan = fixed is not None  # (and each scan its own distances, below)
    native = settings["n_along"] == "native"
    cross_axis = (settings["cross_axis"] if settings["cross_axis"] is not None else
                  fixed if fixed is not None else
                  swath.regular_axis(cross, n_cross or info["n_cross"],
                                     dx_cross, centred=by_median))
    native_rows = 360 / info["row_seconds"]  # (native rows per granule)
    if native and per_scan:
        segment = _split_irregular_scans(lat, lon, segment, placeable)
    parts, spacing, steps = [], (np.nan, np.nan), []
    for seg in np.unique(segment):
        rows = np.flatnonzero(segment == seg)
        if rows.size < 2 or not placeable[rows[0]]:
            continue  # a single row, or scans without positions: not regridded
        # (segments are runs of successive rows: a slice gives views, not
        # copies, of the swath's arrays; the same values)
        take = (slice(int(rows[0]), int(rows[-1]) + 1)
                if rows[-1] - rows[0] + 1 == rows.size else rows)
        n_along = _rows_along(data, rows, settings, info, native_rows)
        d_seg = swath.swath_distances(lat[:, take], lon[:, take])
        # (n_along "native", fixed width: a row at each native scan, its weight
        # along track exactly 1, so no along-track interpolation)
        along_axis = d_seg["along"] if native and per_scan else None
        xyz = swath._unit(lat[:, take], lon[:, take])
        fields = {"Temp": data["Temp"][:, take], "Time": data["Time"][:, take],
                  **{n: data[n][:, take] for n in extra if n not in nearest},
                  "_X": xyz[0], "_Y": xyz[1], "_Z": xyz[2]}
        # this segment's own cross-track distances (used to interpolate and to
        # mark extrapolation alike); a fixed axis: each scan's own, so a scan's
        # values do not depend on the scans loaded with it
        seg_cross = (cross_all[:, take] if per_scan else
                     np.median(cross_all[:, take], axis=1) if by_median else
                     swath.swath_distances(lat[:, take], lon[:, take])["cross"])
        # (a segment (fixed axis: a scan) a little narrower than the common axis
        # keeps its edge columns: up to one native pixel spacing at the swath's
        # edge, so a granule's grid does not lose its edge columns, and with
        # them its whole detrended result, because a wider granule was loaded
        # with it)
        edge = 0.0
        if per_scan and cross_axis.size > 1:
            edge = np.maximum(np.abs(seg_cross[1] - seg_cross[0]),
                              np.abs(seg_cross[-1] - seg_cross[-2]))
        elif by_median and cross_axis.size > 1:
            spacing = np.abs(np.diff(seg_cross[np.isfinite(seg_cross)]))
            edge = float(max(spacing[0], spacing[-1])) if spacing.size else 0.0
        out = swath.regrid(lat[:, take], lon[:, take], fields, n_along=n_along,
                           dx_along=settings["dx_along"],
                           method=settings["interp_type"],
                           extrapolate="linear" if settings["extrapolate"] else None,
                           cross_axis=cross_axis, flags=flags[:, take],
                           cross=seg_cross if by_median else None, cross_edge=edge,
                           along_axis=along_axis)
        timed = [n for n in extra if n in nearest]
        if timed:  # (datetime64 extras, as microseconds: by nearest, same grid)
            out["fields"].update(swath.regrid(
                lat[:, take], lon[:, take], {n: data[n][:, take] for n in timed},
                n_along=n_along, dx_along=settings["dx_along"], method="nearest",
                extrapolate="linear" if settings["extrapolate"] else None,
                cross_axis=cross_axis, cross=seg_cross if by_median else None,
                cross_edge=edge, along_axis=along_axis)["fields"])
        # states: those of every input point used (swath.regrid), and
        # no_observation for NaN points outside the input
        new_flags = out["flags"]
        _drop_filled_where_nan(new_flags, out["fields"]["Temp"])
        unexplained = np.isnan(out["fields"]["Temp"]) & ~states.no_value_mask(new_flags)
        states.set_state(new_flags, unexplained, "no_observation")
        if out["cross_edge"].any():  # (edge value used: extrapolated)
            near = out["cross_edge"]
            edge = np.broadcast_to(near.reshape(
                near.shape + (1,) * (new_flags.ndim - near.ndim)), new_flags.shape)
            states.set_state(new_flags, edge & np.isfinite(out["fields"]["Temp"]),
                             "extrapolated")
        if settings["extrapolate"]:
            # outside this segment's own distances (e.g. cross-track, where the
            # common cross axis is wider than the segment): extrapolated, where
            # there is a value
            cross_out = (out["cross_outside"] if per_scan else
                         ((cross_axis < np.nanmin(seg_cross))
                          | (cross_axis > np.nanmax(seg_cross)))[:, None])
            along_out = ((out["along"] < np.nanmin(d_seg["along"]))
                         | (out["along"] > np.nanmax(d_seg["along"])))
            outside = cross_out | along_out[None, :]
            outside = np.broadcast_to(
                outside.reshape(outside.shape + (1,) * (new_flags.ndim - 2)),
                new_flags.shape)
            states.set_state(new_flags,
                             outside & np.isfinite(out["fields"]["Temp"]),
                             "extrapolated")
        parts.append(_part(data, out, new_flags, extra, rows, d_seg["along"], seg))
        steps.append(out["spacing"][1])
        spacing = (out["spacing"][0], spacing[1])
    return _join(data, parts, cross_axis, spacing, steps)


IRREGULAR_SCAN_STEP = 0.05  # native rows: a step this far from the median splits


def _split_irregular_scans(lat, lon, segment, placeable):
    """Segment numbers with a new segment wherever successive native scans are
    a step more than IRREGULAR_SCAN_STEP from the median of the nearest 9 (fewer
    near the ends of a segment; e.g. a missing or misplaced AIRS scan, which the
    180 s time rule cannot see), so native rows stay evenly spaced within each
    segment. The step alone decides, so the split does not depend on the granules
    loaded with it.
    """
    breaks = np.zeros(segment.size, dtype=bool)
    breaks[1:] = segment[1:] != segment[:-1]
    # repeated within the pieces until none splits further: a step next to a jump is
    # then compared with the steps on its own side of it only
    n_before = -1
    while np.count_nonzero(breaks) > n_before:
        n_before = np.count_nonzero(breaks)
        piece = np.cumsum(breaks)
        for number in np.unique(piece):
            rows = np.flatnonzero(piece == number)
            if rows.size < 4 or not placeable[rows[0]]:
                continue  # (of two different steps, neither is known to be the odd one)
            distance = swath.swath_distances(lat[:, rows], lon[:, rows])["along"]
            odd = _irregular_steps(np.diff(distance))
            breaks[rows[1:][odd]] = True
    return 1.0 + np.cumsum(breaks)


def _irregular_steps(step):
    """True where a step is more than IRREGULAR_SCAN_STEP from the median of itself
    and up to 4 steps either side (nearby ones, so the slow change of the native step
    with latitude never splits)."""
    local = np.empty(step.size)
    for i in range(step.size):
        local[i] = np.median(step[max(i - 4, 0):i + 5])
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.abs(step / local - 1) > IRREGULAR_SCAN_STEP


def _regrid_footprints(data, flags, settings, info, extra, placeable, nearest=()):
    """Regrid every segment from the footprints' own positions (CrIS,
    ``swath.regrid_footprints``); returns as ``_regrid``. One cross-track axis
    (median over placeable rows of each row's nearest and farthest footprint,
    ``empty_columns`` excluded by fixed rule so results do not depend on the
    channels asked for); points within half a cross-track step outside the
    footprints take the nearest value (``extrapolated``).
    """
    lat, lon = data["Lat"], data["Lon"]
    segment = data["Segment"]
    column_used = np.ones(lat.shape[0], dtype=bool)
    column_used[list(info["empty_columns"])] = False
    if settings["cross_axis"] is not None:  # (like=: the axis recorded)
        cross_axis = settings["cross_axis"]
    elif _fixed_cross_axis(settings) is not None:  # (cross_width_km: fixed)
        cross_axis = _fixed_cross_axis(settings)
    else:
        # (each segment measured from its own track)
        cross_all = np.full(lat.shape, np.nan)
        for seg in np.unique(segment):
            rows = np.flatnonzero((segment == seg) & placeable)
            if rows.size >= 2:
                _, cross_all[:, rows] = swath.footprint_coordinates(lat[:, rows],
                                                                    lon[:, rows])
        cross_all = cross_all[column_used][:, placeable]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # (rows without positions)
            low = float(np.nanmedian(np.nanmin(cross_all, axis=0)))
            high = float(np.nanmedian(np.nanmax(cross_all, axis=0)))
        cross_axis = swath.regular_axis(np.array([low, high]),
                                        settings["n_cross"] or info["n_cross"],
                                        settings["dx_cross"], centred=True)
    edge = 0.5 * abs(cross_axis[1] - cross_axis[0]) if cross_axis.size > 1 else 0.0
    native_rows = 360 / info["row_seconds"]
    parts, steps, spacing = [], [], (np.nan, np.nan)
    for seg in np.unique(segment):
        rows = np.flatnonzero(segment == seg)
        if rows.size < 2 or not placeable[rows[0]]:
            continue  # a single row, or rows without positions: not regridded
        take = (slice(int(rows[0]), int(rows[-1]) + 1)
                if rows[-1] - rows[0] + 1 == rows.size else rows)
        n_along = _rows_along(data, rows, settings, info, native_rows)
        xyz = swath._unit(lat[:, take], lon[:, take])
        vertices = np.broadcast_to(column_used[:, None], lat[:, take].shape)
        fields = {"Temp": data["Temp"][:, take], "Time": data["Time"][:, take],
                  **{n: data[n][:, take] for n in extra if n not in nearest},
                  "_X": xyz[0], "_Y": xyz[1], "_Z": xyz[2]}
        out = swath.regrid_footprints(lat[:, take], lon[:, take], fields,
                                      cross_axis, n_along=n_along,
                                      dx_along=settings["dx_along"],
                                      method=settings["interp_type"],
                                      extrapolate=settings["extrapolate"],
                                      flags=flags[:, take], edge=edge,
                                      vertices=vertices)
        timed = [n for n in extra if n in nearest]
        if timed:  # (datetime64 extras, as microseconds: by nearest, same grid)
            out["fields"].update(swath.regrid_footprints(
                lat[:, take], lon[:, take], {n: data[n][:, take] for n in timed},
                cross_axis, n_along=n_along, dx_along=settings["dx_along"],
                method="nearest", extrapolate=settings["extrapolate"], edge=edge,
                vertices=vertices)["fields"])
        new_flags = out["flags"]
        _drop_filled_where_nan(new_flags, out["fields"]["Temp"])
        unexplained = np.isnan(out["fields"]["Temp"]) & ~states.no_value_mask(new_flags)
        states.set_state(new_flags, unexplained, "no_observation")
        if out["extrapolated"].any():
            mark = np.broadcast_to(out["extrapolated"].reshape(
                out["extrapolated"].shape + (1,) * (new_flags.ndim - 2)),
                new_flags.shape)
            states.set_state(new_flags, mark & np.isfinite(out["fields"]["Temp"]),
                             "extrapolated")
        parts.append(_part(data, out, new_flags, extra, rows, out["track"]["along"],
                           seg))
        steps.append(out["spacing"][1])
        spacing = (out["spacing"][0], spacing[1])
    return _join(data, parts, cross_axis, spacing, steps)


def _rows_along(data, rows, settings, info, native_rows):
    """n_along of one segment (rows): n_along per granule times its granules,
    or None with dx_along."""
    n_gran = len({(d, g) for d, g in zip(data["Day"][rows], data["Granule"][rows],
                                         strict=True)})
    per_granule = (info["rows_per_granule"] if settings["n_along"] in (None, "native")
                   else settings["n_along"])
    n_along = None if settings["dx_along"] is not None else per_granule * n_gran
    if n_along is not None and rows.size < 0.95 * native_rows * n_gran:
        # part of a granule (e.g. scans missing): rows in proportion, so the
        # spacing is that of whole granules (Q14)
        n_along = max(2, int(round(per_granule * rows.size / native_rows)))
    return n_along


def _part(data, out, new_flags, extra, rows, d_in, seg):
    """The regridded arrays of one segment (out from swath.regrid(_footprints);
    rows: its native rows; d_in: their along-track distances).
    """
    # per-row information: from the nearest input row along track
    right = np.clip(np.searchsorted(d_in, out["along"]), 0, rows.size - 1)
    left = np.clip(right - 1, 0, rows.size - 1)
    closer_left = np.abs(out["along"] - d_in[left]) <= np.abs(d_in[right]
                                                             - out["along"])
    nearest = rows[np.where(closer_left, left, right)]  # (ties: the earlier)
    # positions: where the values come from, i.e. the native pixel positions
    # interpolated with the same weights (Q14); where there is no value
    # (outside the input), the regular grid's own position
    new_lat, new_lon = swath._from_unit(out["fields"].pop("_X"),
                                        out["fields"].pop("_Y"),
                                        out["fields"].pop("_Z"))
    no_source = ~np.isfinite(new_lat)
    new_lat[no_source], new_lon[no_source] = out["lat"][no_source], out["lon"][
        no_source]
    part = {"Lat": new_lat, "Lon": new_lon,
            "TrackLat": out["lat"], "TrackLon": out["lon"],
            "Time": out["fields"]["Time"], "Temp": out["fields"]["Temp"],
            **{n: out["fields"][n] for n in extra},
            "Flags": new_flags, "DistAlong": out["along"],
            "Segment": np.full(out["along"].size, float(seg))}
    for name in ("Granule", "Day", "SourceFile", "SourceRow"):
        if name in data:
            part[name] = np.asarray(data[name])[nearest]
    return part


def _join(data, parts, cross_axis, spacing, steps):
    """(data, flags, spacing) of the segments' parts joined along track."""
    new = dict(data)
    for name in parts[0]:
        if name == "Flags":
            continue
        new[name] = (parts[0][name] if len(parts) == 1 else  # (no copy of one)
                     np.concatenate([p[name] for p in parts],
                                    axis=1 if parts[0][name].ndim > 1 else 0))
    new["DistCross"] = cross_axis
    # along-track spacing: the median over segments (within about 5 % of each
    # other with the proportional rule; distance_along has each exactly)
    finite_steps = [s for s in steps if np.isfinite(s)]
    if finite_steps:
        spacing = (spacing[0], float(np.median(finite_steps)))
    flags = (parts[0]["Flags"] if len(parts) == 1
             else np.concatenate([p["Flags"] for p in parts], axis=1))
    return new, flags, spacing


def _empty_grid(data, flags, settings, info, extra):
    """(data, flags) of an empty regular grid shaped like a regridded swath, so
    empty and full results concatenate.
    """
    cross_axis = settings["cross_axis"]
    if cross_axis is None:
        cross_axis = _fixed_cross_axis(settings)
    n_x = (cross_axis.size if cross_axis is not None
           else settings["n_cross"] or info["n_cross"])
    for name in ("Lat", "Lon", "Time", "Temp", *extra):
        data[name] = np.empty((n_x, 0) + np.shape(data[name])[2:])
    for name in ("Segment", *_ROWS.values()):
        if name in data:
            data[name] = np.asarray(data[name])[:0]
    data["TrackLat"], data["TrackLon"] = data["Lat"], data["Lon"]
    data["DistAlong"] = np.empty(0)
    data["DistCross"] = (cross_axis if cross_axis is not None
                         else np.full(n_x, np.nan))
    return data, np.zeros((n_x, 0) + flags.shape[2:], dtype=flags.dtype)


def _regriddable(segment, placeable):
    """True if some segment of placeable rows has at least two rows."""
    ids, counts = np.unique(np.asarray(segment)[placeable], return_counts=True)
    return bool(np.any(counts >= 2))


def _scan_cross_distances(lat, lon):
    """[cross x scans] signed cross-track distance (km) of each pixel from the
    scan's middle pixel.
    """
    basis = swath._matlab_round(lat.shape[0] / 2) - 1
    arc, _ = swath.arc_distance(lat[basis][None, :], lon[basis][None, :], lat, lon)
    arc = np.asarray(arc, dtype=float).copy()
    arc[: basis + 1] = -arc[: basis + 1]
    return np.deg2rad(arc) * swath.EARTH_RADIUS_KM


def _distances(lat, lon, segment):
    """(dx, dy) [cross x along] km: see the ``dx``, ``dy`` options."""
    dx, dy = distance_to_previous(lat, lon, 1), distance_to_previous(lat, lon, 0)
    if lat.shape[1]:
        dx[:, np.concatenate([[True], np.diff(segment) != 0])] = np.nan
    return dx, dy


# "no value" states, none of which stays on a filled value: a value now
# exists, and a "removed as bad" state on it would make states.no_value_mask
# drop the filled value again; why the gap was there is kept as counts
_NO_VALUE = states.FLAG_DTYPE(sum(s.bit for s in states.STATES if s.no_value))
_REMOVED_AS_BAD = states.FLAG_DTYPE(sum(s.bit for s in states.STATES
                                        if s.group == "removed as bad"))


def _fill_along_track(temp, flags, segment, placeable, method, max_scans):
    """Fill NaN values of temp [cross x along (x level ...)] along track in place,
    per cross-track position and level, within each segment of placeable scans.
    ``bad_geolocation`` points are never filled nor donors.

    method: "linear" in row number between the nearest valid rows; "nearest",
    ties to the later row (as MATLAB fillmissing, checked on real data). Segment
    ends take the nearest valid value. max_scans: longer NaN runs are left
    whole; None: no limit. flags: filled values get "filled" and lose every "no
    value" state, in place.

    Returns (filled, NaN left, filled that had a "removed as bad" state);
    ``bad_geolocation`` points are not counted.
    """
    filled_bit = states.FLAG_DTYPE(states.state("filled").bit)
    geo_bit = states.FLAG_DTYPE(states.state("bad_geolocation").bit)
    n_filled = n_left = n_bad = 0
    segment = np.asarray(segment)
    for seg in np.unique(segment[placeable]):
        rows = np.flatnonzero(segment == seg)
        part = slice(int(rows[0]), int(rows[-1]) + 1)  # (segments are runs of rows)
        block, block_flags = temp[:, part], flags[:, part]
        n = block.shape[1]
        scan = np.arange(n)
        for k in np.ndindex(block.shape[2:]):  # (each level or channel)
            where = (slice(None), slice(None)) + k
            v, f = block[where], block_flags[where]  # [cross x scans] views
            bad = np.isnan(v)
            if not bad.any():
                continue
            good = ~bad
            fillable = bad & ((f & geo_bit) == 0)  # (bad_geolocation: never filled)
            before = np.maximum.accumulate(np.where(good, scan, -1), axis=1)
            after = np.minimum.accumulate(np.where(good, scan, n)[:, ::-1],
                                          axis=1)[:, ::-1]
            has_before, has_after = before >= 0, after < n
            run = after - before - 1  # (length of the NaN run each NaN is in)
            fill = fillable & (has_before | has_after)
            # (no value at this position and level in the segment: left)
            n_left += int(np.count_nonzero(fillable & ~(has_before | has_after)))
            if max_scans is not None:
                n_left += int(np.count_nonzero(fill & (run > max_scans)))
                fill &= run <= max_scans
            if not fill.any():
                continue
            v_before = np.take_along_axis(v, np.clip(before, 0, n - 1), axis=1)
            v_after = np.take_along_axis(v, np.clip(after, 0, n - 1), axis=1)
            both = has_before & has_after
            if method == "linear":
                with np.errstate(invalid="ignore", divide="ignore"):
                    w = (scan - before) / (after - before)
                    inner = v_before + (v_after - v_before) * w
            else:  # nearest (a tie: the later scan)
                inner = np.where(scan - before < after - scan, v_before, v_after)
            new = np.where(both, inner, np.where(has_before, v_before, v_after))
            v[fill] = new[fill]
            n_bad += int(np.count_nonzero(f[fill] & _REMOVED_AS_BAD))
            f[fill] = (f[fill] & ~_NO_VALUE) | filled_bit
            n_filled += int(np.count_nonzero(fill))
    return n_filled, n_left, n_bad


def _interpolate_with_states(z, values, flags, new_z):
    """Linear interpolation to new_z; each new level takes the states of the
    levels used (swath.interpolate_level_flags)."""
    out = swath.interpolate_levels(z, values, new_z)
    new_flags = swath.interpolate_level_flags(z, flags, new_z)
    _drop_filled_where_nan(new_flags, out)
    unexplained = np.isnan(out) & ~states.no_value_mask(new_flags)
    states.set_state(new_flags, unexplained, "no_observation")
    return out, new_flags


def _drop_filled_where_nan(flags, values):
    """Clear "filled" (in place) where values are NaN after regridding (the OR of
    inputs' states put it there); the point keeps its "no value" states.
    """
    flags[np.isnan(values)] &= ~states.FLAG_DTYPE(states.state("filled").bit)


def _to_dataset(ds, main, data, settings, native, note):
    """The gridded arrays as a Dataset with the variables and attributes of ds."""
    flags = _swap(data["Flags"]["Temp"])
    if ds[main].ndim == 2:  # (one channel, no channel dimension)
        flags = flags[..., 0]
    temp = _swap(data["Temp"]).astype(np.float32).reshape(flags.shape)
    if ds[main].attrs.get("origin") == "derived":  # (e.g. a sampled model)
        states.set_state(flags, np.isfinite(temp), "derived")
    flagged = {main: flags}
    derived = {}
    for name in ds.data_vars:
        if name != main and f"{name}_flag" in ds.data_vars and name in data:
            derived[name] = derived_variable(_swap(data[name]), flags,
                                             native["keep_outliers"])
            flagged[name] = derived[name][1]
    pixel = {"latitude": _swap(data["Lat"]).astype(np.float64),
             "longitude": _swap(data["Lon"]).astype(np.float64),
             "time": datenum_to_datetime(_swap(data["Time"]), "us"), main: temp,
             **{f"{name}_flag": value for name, value in flagged.items()},
             **{name: value for name, (value, _) in derived.items()}}
    if "DayNight" in data:
        pixel["day_retrieval"] = _swap(data["DayNight"]).astype(np.float32)

    variables, coords = {}, {}
    for name, var in ds.variables.items():
        target = coords if name in ds.coords else variables
        attrs = dict(var.attrs)
        if var.dims[:2] == ("along_track", "cross_track"):
            value = pixel[name] if name in pixel else _swap(data[name])
            if name not in pixel and var.dtype.kind == "M":
                value = numbers_to_times(value)
        elif var.dims == ("along_track",):
            value = data[_ROWS[name]]
            if name != "granule_day":
                value = np.asarray(value).astype(np.int32)
        elif name == "altitude":
            value, attrs = data["Alt"], interpolated_altitude_attrs(var.attrs)
        else:
            target[name] = var  # (not on the swath's grid: unchanged)
            continue
        target[name] = (var.dims, value, attrs)
    if note:
        comment = variables[main][2].get("comment")
        variables[main][2]["comment"] = f"{comment}; {note}" if comment else note
    variables["distance_along"] = (("along_track",), np.asarray(
        data["DistAlong"], dtype=np.float64), dict(_ATTRS["distance_along"]))
    variables["distance_cross"] = (("cross_track",), np.asarray(
        data["DistCross"], dtype=np.float64), dict(_ATTRS["distance_cross"]))
    for name in ("dx", "dy"):
        if settings[name]:
            variables[name] = (("along_track", "cross_track"), _swap(data[name]),
                               dict(_ATTRS[name]))

    spacing = data["Spacing"]
    attrs = dict(ds.attrs)
    attrs.update({
        "state_counts": states.counts_text(flagged),
        "grid_spacing_km": [float(spacing[1]), float(spacing[0]), float(spacing[2])],
        "geolocation": _GEOLOCATION_TEXT, "gap_fill": _fill_text(settings),
        "gridding": gridding_attr(_NAME, {k: v for k, v in settings.items()
                                          if not k.startswith("_")}, native)})
    return xr.Dataset(variables, coords=coords, attrs=attrs)


grid_nadir_sounders.__doc__ = __doc__

__all__ = ["grid_nadir_sounders"]
