"""
Grid nadir-sounder swaths: gaps filled along track, a regular grid in
distance, and, for 3-D products, a regular vertical grid.

``load_nadir_sounders`` returns each swath on its native pixels (the native
swath format). ``grid_nadir_sounders`` puts it on a regular grid in distance
along and across track, segment by segment, after filling short gaps along
track (IASI by default), and interpolates 3-D swaths to regular heights, so
that ``detrend`` and ``analyse_waves`` can use it. A model sampled at the
observations' pixels (atmosgw-sample) is gridded with exactly the
observations' settings through ``like=`` (``docs/design/gridding.md``). The
regridding is a port of the MATLAB ``prep_airs_3d`` (corwin365/
MatlabFunctions, commit f1a78c0); CrIS's is new code.

Inputs and outputs
------------------
``grid_nadir_sounders(ds, **options)`` -> ``xarray.Dataset``

``ds``: a native Dataset in the swath format, as ``load_nadir_sounders``
returns it, or a model sampled at its pixels; its ``instrument`` attribute
(AIRS, IASI, CrIS) selects the instrument facts the gridding needs (nominal
scan width, default gap fill, regridding kind, default grid sizes:
``obs._nadir_common.GEOMETRY``, the table the loader uses too). Datasets of
another format, and gridded ones (with a ``gridding`` attribute, or gridded
by a version before the split), are refused.

Options (type, default; None, the default of each, gives the value in
brackets; MATLAB name):

- ``n_cross`` (int, [the instrument's: 90]; ``NXT``), ``n_along`` (int per
  granule, [135]; ``NAT``, which in MATLAB is the total), ``dx_cross``,
  ``dx_along`` (km; ``dXT``, ``dAT``; override the numbers).
- ``interp_type`` (str, ["linear"]; ``Interpolant``): "linear" or
  "nearest", horizontal only (vertical is always linear, as MATLAB).
- ``extrapolate`` (bool, [False]; ``Extrapolant`` "linear" if True):
  horizontal only.
- ``height_scale`` (array, km, [a 3 km grid from the lowest native level up
  to the highest, ``swath.regular_levels``]; ``VerticalSpacing`` 3, as
  MATLAB): heights to interpolate to (3-D only). Give the native
  ``altitude`` to keep the native levels (the values are then those of the
  levels, unchanged). The default grid is anchored on the lowest level the
  input has, so a loader ``height_range`` that drops levels moves it (the
  loader's default keeps AIRS and IASI 3-D at 20-60 km, so the grid then
  starts at the lowest level kept, at or above 20 km): e.g.
  native levels 0.5 km and every 1.3 km to 19.7 km, then 20 km and every
  2.7 km: loader ``height_range=(20, 60)`` gives 20, 23, 26, ... km, the
  gridder's ``height_range=(20, 60)`` gives 21.5, 24.5, ... km, as the
  loader's did before the split (AIRS's levels, every 3 km below 60 km,
  give the same grid both ways). A vertical range belongs on the gridder.
- ``height_range`` ((min, max), km, [(0, inf)]): clips ``height_scale``
  (3-D only). A UserWarning is given if the clipped scale reaches heights
  outside the loader's own ``height_range`` (recorded in the input's
  ``options`` attribute): the native levels there were dropped.
- ``fill_gaps`` (str, [the instrument's: IASI "linear"; AIRS and CrIS
  "none"]): fill NaN values along track before regridding (MATLAB fills IASI
  with ``fillmissing(..., 'nearest', 3)``). ``"linear"``: linear in
  along-track row number between the nearest values either side;
  ``"nearest"``: the nearest row's value (a tie: the later row); ``"none"``.
  Along-track rows of the native swath, not 8-s scans: IASI has 2 rows per
  scan, CrIS 3, AIRS 1. For each cross-track position and level of the main
  variable (not ``additional_vars``, nor the producer's perturbation and
  variance of 2-D products, which the loader has set NaN where the main
  variable has no value), within a segment only; at a segment's ends, the
  nearest value. Values with ``bad_geolocation`` are never filled. Filled
  values have the state ``filled`` only (see Science); their number, split
  into values removed as bad and values missing, is in the main variable's
  ``comment``, and the choice in the attribute ``gap_fill``. Warns if more
  than 5 % of all the values gridded are filled; MATLAB's ``IasiFracBad``
  test is also over the whole call, but counts the NaN values before
  filling.
- ``fill_max_scans`` (int, [5]): a run of more than this many successive
  missing along-track rows (at one position and level) is not filled, all of
  it; ``np.inf``: no limit (as MATLAB).
- ``dx``, ``dy`` (bool, [False]): also return ``dx`` and ``dy``, per grid
  point the great-circle distance (km, ``geodesy.haversine``) from the
  previous along-track row (NaN in the first row of each segment) and from
  the previous cross-track point (NaN in the first column), between the
  output positions.
- ``like`` (Dataset, None): grid with exactly the settings ``like`` was
  gridded with (its ``gridding`` attribute), its cross-track axis included.
  No other option may be given, and ``ds`` must have exactly the native
  latitude, longitude, time (and, for 3-D, altitude) that ``like`` was
  gridded from (same SHA-256 hash, see ``gridding``), e.g. a model sampled at
  the observations' pixels.

**Output**: a Dataset in the swath format with dimensions
``(along_track, cross_track, level)`` on the regular grid: every per-pixel
variable of the input regridded (``latitude``, ``longitude``, ``time``, the
main variable and its flag, the producer's variables, ``additional_vars``;
other ``datetime64`` variables, e.g. a sampled model's ``model_time``, by
nearest whatever ``interp_type`` (model time steps: a blend of two is
meaningless), as ``datetime64[us]``, NaT where there is no value;
``day_retrieval`` computed again at the output positions and times); the
along-track variables (``granule``, ``granule_day``, ``source_file``,
``source_row``) from the nearest native row along track, ``segment`` the
segment of each row; ``distance_along`` (km from the start of each segment)
and ``distance_cross`` (km); 3-D: ``altitude`` the height scale (its comment
names the native heights), and every float per-pixel variable on the native
levels interpolated to it like the main variable (linear, NaN outside);
the main variable is ``temperature`` if the input has it (3-D, or a 2-D
model sampled as the instrument), else ``brightness_temperature``; ``dx``
and ``dy`` if asked; other variables unchanged. Attributes: those of the
input (``options`` stays the loader's call), with ``state_counts``
recounted, ``grid_spacing_km`` ([along, cross, vertical] km: the median
along-track spacing over segments, the cross-track spacing, the vertical
step if regular, else NaN), ``geolocation`` (how the positions were made),
``gap_fill`` (e.g. "linear(max_scans=5)", or "none")
and ``gridding`` (JSON): ``{"gridder": "grid_nadir_sounders", "version": 1,
"settings": {"n_cross": ..., "dx_cross": ..., "cross_axis": [...],
"n_along": ..., "dx_along": ..., "interp_type": ..., "extrapolate": ...,
"height_scale": [...] (null for 2-D), "fill_gaps": ..., "fill_max_scans":
..., "dx": ..., "dy": ...}, "native": {"geolocation_sha256": ..., "shape":
[along, cross], "keep_outliers": ...}}``; ``keep_outliers`` is the loader's
(from the input's ``options``; with ``like``, the one ``like`` recorded, so
a sampled model is masked as the observations were), ``cross_axis`` the
cross-track axis used (km), ``n_cross`` and ``n_along`` are null where a
spacing was given, ``height_scale`` is the grid after ``height_range``
(resolved into it, so not recorded), and an unlimited ``fill_max_scans`` is
recorded as "inf".

Positions of a regridded swath (Q14 in ``docs/quirks.md``): each value's
latitude and longitude are those of the native pixels it is interpolated
from, with the same weights (directions on the sphere); where there is no
value, the regular grid's own position. ``distance_along`` and
``distance_cross`` are the grid's coordinates in swath distance (along the
middle scan position, across from the middle of each scan). The cross-track
axis is the median over all scans that can be placed; scans less than half
or more than 1.5 times the instrument's nominal width (AIRS 1785 km, IASI
2125 km) cannot be placed (the loader marks them ``bad_geolocation``). With
``dx_cross`` the axis is the middle of its range (not the reference pixel:
5.0 km from it for AIRS 2007-01-01 granule 240 and 2007-01-02 granule 1)
plus and minus whole steps, one point exactly on the middle (where the data
are best), all within the range, for CrIS too (MATLAB: from the edge pixel,
min:step:max; Q20); the ``n_cross`` axis runs from edge to edge.
Cross-track points up to half a grid step beyond a segment's own edge take
its edge value (``extrapolated``). A segment with part of a granule gets rows
in proportion to its scans, so its spacing is that of whole granules;
``grid_spacing_km`` gives the median over segments.

Segments (numbered by the loader, ``segment``): each is regridded on its own
along-track axis, all on one cross-track axis (the median over every scan
that can be placed, Q14; MATLAB takes that of the first scan, assuming every
scan has the same cross-track geometry). Rows of different segments are not
interpolated across. A scan with any position missing or out of range, with
no valid time, or of implausible width cannot be placed: the loader puts
such scans in segments of their own, which are left out of the gridded
swath (as a missing granule is) and do not enter the cross-track axis. If no
two successive scans can be placed, the gridded swath is empty (with a
warning), as it is when the input is. A stray pixel time alone is
``bad_geolocation`` but does not stop its scan being regridded (its NaN time
spreads to the regridded times around it).

CrIS is regridded differently (``_regrid_footprints``,
``swath.regrid_footprints``; new code): its fields of view do not lie on
straight scan lines (each field of regard's 3 x 3 pattern rotates towards
the swath edges), so the values are interpolated from the footprints' own
positions in (along, cross) distance from the track, barycentrically in
their Delaunay triangles, instead of along scan lines. The track is
smoothed over one scan (3 rows). Fields of regard 1 and 30 (NaN in every
file held) are left out by a fixed rule, so the grid and the triangles are
the same whichever channels are asked for; the cross-track axis spans the
other footprints. A missing footprint makes the grid points around it NaN
in that variable (no bridging); grid points outside the footprints but
within half a cross-track step of one take its value (``extrapolated``);
"nearest" takes the nearest footprint in (along, cross) km. Interpolation
lowers variance: the 15 micron high perturbation of 2019-01-01 has a
standard deviation of 0.240 K native, 0.190 K regridded; how much of that is
footprint noise and how much signal is not established. A coherent wave
also loses amplitude: on the synthetic geometry of
``tests/test_nadir_cris.py`` an along-track wave of 100 km keeps about 96%
at the swath centre and 85% in the outer columns (200 km: 99% and 96%;
``docs/validation.md``).

Private layer (``_grid_arrays``, compared with MATLAB after the loader's
``_load_nadir_arrays``): MATLAB-like names and [cross x along (x level)]
arrays, times as datenums; it adds ``DistAlong``, ``DistCross``,
``Spacing`` ([cross, along, vertical] km), ``TrackLat`` and ``TrackLon``
(the regular grid's own positions, MATLAB's ``l1_lat``, ``l1_lon``).

Science
-------
- Regridding and vertical grid: ``swath.regrid``, ``swath.regular_levels``,
  ``swath.interpolate_levels`` (see ``swath``), as MATLAB.
- States (``data.states``): the native states are those of the input's
  main-variable flag ("derived" is set again from the variable's ``origin``:
  at every value of a variable of "derived" origin, e.g. a sampled model).
  Unless the loader kept outliers, bad values are already NaN, so a
  regridded point is NaN if any input it uses is (unless ``fill_gaps`` has
  filled it: ``filled``, and none of the "no value" states, neither
  ``missing`` nor the "removed as bad" one that explained the gap, so
  ``states.no_value_mask`` keeps it; how many filled values had been
  removed as bad and how many were missing is in the main variable's
  ``comment``). Regridded points take the states of the inputs they use (the
  OR of the flags of every input point with a non-zero weight; vertically,
  of the levels used); regridded cross-track points taking a segment's edge
  value, and with ``extrapolate`` points outside a segment's own distances,
  are ``extrapolated`` (Q14); NaN points with no other state (outside the
  input) are ``no_observation``. The producer's variables take the main
  variable's states (``obs._nadir_common.derived_variable``).
- Day/night (``day_retrieval``, if the input has it): ``solar.day_retrieval``
  at the output positions and times.

Origin
------
Moved unchanged in arithmetic from ``obs/nadir.py`` (``load_nadir_sounders``
before the split, steps 4-6 of ``docs/design/nadir_loader.md``), a port of
the regridding of ``prep_airs_3d.m`` (corwin365/MatlabFunctions, commit
f1a78c0; C. Wright, 2019-2026), the group's own code, with the Python
changes Q14 and Q20 (``docs/quirks.md``). The gap fill, CrIS footprint
regridding, ``dx``, ``dy``, the ``gridding`` record and ``like=`` are new
code.

Validation
----------
``tests/test_nadir_matlab.py``: the private layers ``_load_nadir_arrays``
then ``_grid_arrays`` against the MATLAB reference outputs of
``test_prep_airs_3d.m`` (AIRS 2007-01-01; IASI 2007-11-06 and 07 with
``screen="pooled"``; with ``fill_gaps="none"`` identical wherever Python has
a value, with ``fill_gaps="nearest", fill_max_scans=np.inf`` identical
everywhere, where the load is one segment; tolerances in the test).
``tests/test_grid_nadir.py``: gap filling, the centred ``dx_cross`` axis,
``like=``, ``dx`` and ``dy``, refusals. ``tests/test_nadir_*.py``: known
answers on synthetic files (CrIS: a field linear in position reproduced by
the footprint regridding to 1e-3 K, and fields linear in the true along-
and cross-track distance returned as the grid's distances to 3 km). On
2026-12-04 the outputs of ``load_nadir_sounders`` before the split (AIRS
3-D and 2-D, IASI, CrIS; default and option cases) were compared with
``grid_nadir_sounders(load_nadir_sounders(...))``; the differences are those
of ``docs/design/gridding.md`` section 8.

Status
------
Preliminary. The regridding matched the MATLAB reference outputs as part of
``load_nadir_sounders`` (see the tests). AI-moved (Claude); not yet reviewed
line by line.

Usage
-----
>>> from atmosgw.curate.obs import load_nadir_sounders  # doctest: +SKIP
>>> from atmosgw.curate.grid import grid_nadir_sounders  # doctest: +SKIP
>>> obs = load_nadir_sounders("2007-01-01", "AIRS")  # doctest: +SKIP
>>> obs_g = grid_nadir_sounders(obs)  # doctest: +SKIP
>>> model_g = grid_nadir_sounders(model, like=obs_g)  # doctest: +SKIP

Change log
----------
2026/12/04 [Claude] initial version: gap fill and regridding moved from
  obs/nadir.py; dx, dy; like=
2026/12/04 [Claude] dx, dy from grid/_common.distance_to_previous (shared; unchanged)
2026/12/04 [Claude] review: coordinates read; default vertical grid's anchor documented
2026/12/04 [Claude] other datetime64 by nearest, kept as times; like's keep_outliers
2026/12/04 [Claude] docstring: default grid after the loader's trusted height range
2026/12/05 [Claude] main variable from the data; all float level variables interpolated

"""

import numbers
import warnings

import numpy as np
import xarray as xr

from atmosgw.curate import swath
from atmosgw.curate.data import states
from atmosgw.curate.data.formats import swath_main_variable
from atmosgw.curate.grid._common import (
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
                                    "scan (the median over the scans)"},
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
                        fill_max_scans=None, dx=None, dy=None, like=None):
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
        "fill_gaps": fill_gaps, "fill_max_scans": fill_max_scans, "dx": dx, "dy": dy},
        like, native)
    data, main = _from_dataset(ds)
    settings = _resolve(given, instrument, data.get("Alt"), recorded=like is not None)
    if three_d:
        warn_dropped_heights(ds, settings["height_scale"], stacklevel=2)
    native["keep_outliers"] = loader_keep_outliers(ds, like)
    data, note = _grid_arrays(data, settings, instrument, stacklevel=2,
                              nearest=other_times(ds, ("along_track", "cross_track")))
    return _to_dataset(ds, main, data, settings, native, note)


def _grid_arrays(data, settings, instrument, stacklevel=1, nearest=()):
    """
    Steps 4-6 of load_nadir_sounders before the split, step for step: gaps
    filled along track, horizontal regridding segment by segment, the
    vertical grid. Returns (data, note): the gridded arrays (with DistAlong,
    DistCross, Spacing, TrackLat, TrackLon; dx and dy if asked) and the
    gap-fill note for the main variable's comment (None if no fill ran).

    data: native arrays with MATLAB-like names, [cross x along (x level)],
    datenum times, Flags {"Temp": flags} and Segment, as _load_nadir_arrays
    returns them (consumed); settings: as _resolve returns (cross_axis is set
    to the axis used); instrument: a key of GEOMETRY; nearest: names of
    the other per-pixel fields regridded by nearest (datetime64 variables
    but time, as microseconds: other_times). Used by
    grid_nadir_sounders, and, after _load_nadir_arrays, compared directly
    with the MATLAB reference outputs by the tests.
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
    """The gridding settings: options (those given, or with recorded True
    those recorded by like=) with the instrument's defaults filled in and
    checked; height_scale (None for 2-D, levels None) resolved to the actual
    grid and clipped to height_range (default (0, inf); a recorded grid is
    already clipped, and kept as it is)."""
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
    return {
        "n_cross": None if dx_cross is not None else int(options.get("n_cross")
                                                         or info["n_cross"]),
        "dx_cross": None if dx_cross is None else float(dx_cross),
        "cross_axis": None if cross_axis is None else np.asarray(cross_axis,
                                                                 dtype=float),
        "n_along": None if dx_along is not None else int(options.get("n_along")
                                                         or info["rows_per_granule"]),
        "dx_along": None if dx_along is None else float(dx_along),
        "interp_type": interp_type, "extrapolate": bool(options["extrapolate"]),
        "height_scale": height_scale, "fill_gaps": fill.lower(),
        "fill_max_scans": most if most == np.inf else int(most),
        "dx": bool(options["dx"]), "dy": bool(options["dy"])}


def _from_dataset(ds):
    """
    (data, main) of a native swath Dataset: its arrays as _load_nadir_arrays
    returns them ([cross x along (x ...)], MATLAB-like names, datenum times;
    other per-pixel variables under their own names), and the name of its
    main variable. The main variable gets a trailing axis if it has none (one
    channel); "derived" is cleared from its states (set again by origin).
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


def _swap(x):
    """[along x cross (x ...)] <-> [cross x along (x ...)] (a view)."""
    x = np.asarray(x)
    return np.swapaxes(x, 0, 1) if x.ndim >= 2 else x


def _fill(data, flags, good, settings, instrument, stacklevel):
    """Gaps of data["Temp"] filled along track (settings fill_gaps,
    fill_max_scans), in place, with their states (flags); good: the
    placeable rows. Returns the note for the main variable's comment, or None
    if no fill ran."""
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
    # (dx_cross: whole steps either side of the swath's middle, one point on
    # it, where the data are best; MATLAB, kept with "first_scan": from the
    # edge pixel. n_cross: linspace over the range either way. like=: the
    # axis recorded)
    cross_axis = (settings["cross_axis"] if settings["cross_axis"] is not None else
                  swath.regular_axis(cross, settings["n_cross"] or info["n_cross"],
                                     settings["dx_cross"], centred=by_median))
    native_rows = 360 / info["row_seconds"]  # (native rows per granule)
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
        xyz = swath._unit(lat[:, take], lon[:, take])
        fields = {"Temp": data["Temp"][:, take], "Time": data["Time"][:, take],
                  **{n: data[n][:, take] for n in extra if n not in nearest},
                  "_X": xyz[0], "_Y": xyz[1], "_Z": xyz[2]}
        # this segment's own cross-track distances (used to interpolate and to
        # mark extrapolation alike)
        seg_cross = (np.median(cross_all[:, take], axis=1) if by_median else
                     swath.swath_distances(lat[:, take], lon[:, take])["cross"])
        # (a segment a little narrower than the common axis keeps its edge
        # columns: up to half a grid step, and at most one native pixel)
        edge = 0.0
        if by_median and cross_axis.size > 1:
            edge = min(0.5 * abs(cross_axis[1] - cross_axis[0]),
                       float(np.median(np.abs(np.diff(seg_cross)))))
        out = swath.regrid(lat[:, take], lon[:, take], fields, n_along=n_along,
                           dx_along=settings["dx_along"],
                           method=settings["interp_type"],
                           extrapolate="linear" if settings["extrapolate"] else None,
                           cross_axis=cross_axis, flags=flags[:, take],
                           cross=seg_cross if by_median else None, cross_edge=edge)
        timed = [n for n in extra if n in nearest]
        if timed:  # (datetime64 extras, as microseconds: by nearest, same grid)
            out["fields"].update(swath.regrid(
                lat[:, take], lon[:, take], {n: data[n][:, take] for n in timed},
                n_along=n_along, dx_along=settings["dx_along"], method="nearest",
                extrapolate="linear" if settings["extrapolate"] else None,
                cross_axis=cross_axis, cross=seg_cross if by_median else None,
                cross_edge=edge)["fields"])
        # states: those of every input point used (swath.regrid), and
        # no_observation for NaN points outside the input
        new_flags = out["flags"]
        _drop_filled_where_nan(new_flags, out["fields"]["Temp"])
        unexplained = np.isnan(out["fields"]["Temp"]) & ~states.no_value_mask(new_flags)
        states.set_state(new_flags, unexplained, "no_observation")
        d_seg = swath.swath_distances(lat[:, take], lon[:, take])
        if out["cross_edge"].any():  # (edge value used: extrapolated)
            edge = np.broadcast_to(out["cross_edge"].reshape(
                (-1,) + (1,) * (new_flags.ndim - 1)), new_flags.shape)
            states.set_state(new_flags, edge & np.isfinite(out["fields"]["Temp"]),
                             "extrapolated")
        if settings["extrapolate"]:
            # outside this segment's own distances (e.g. cross-track, where the
            # common cross axis is wider than the segment): extrapolated, where
            # there is a value
            cross_out = ((cross_axis < np.nanmin(seg_cross))
                         | (cross_axis > np.nanmax(seg_cross)))
            along_out = ((out["along"] < np.nanmin(d_seg["along"]))
                         | (out["along"] > np.nanmax(d_seg["along"])))
            outside = cross_out[:, None] | along_out[None, :]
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


def _regrid_footprints(data, flags, settings, info, extra, placeable, nearest=()):
    """
    Regrid every segment from the footprints' own positions
    (``swath.regrid_footprints``; CrIS); returns (data, flags, (cross km,
    along km)), as ``_regrid``. One cross-track axis for all segments: over
    the median, over the rows that can be placed, of each row's nearest and
    farthest footprint across track (columns not in ``empty_columns``;
    ``n_cross`` points or ``dx_cross`` km);
    grid points outside the footprints but within half a cross-track step of
    one take its value (``extrapolated``), as ``_regrid``'s edge rule. The
    columns in ``info["empty_columns"]`` (CrIS fields of regard 1 and 30) are
    left out of the axis and the triangles by that fixed rule, not by which
    values the requested channels hold, so the grid, the triangles and each
    variable's NaNs do not depend on the channels asked for. The extras named
    in nearest are regridded by nearest.
    """
    lat, lon = data["Lat"], data["Lon"]
    segment = data["Segment"]
    column_used = np.ones(lat.shape[0], dtype=bool)
    column_used[list(info["empty_columns"])] = False
    if settings["cross_axis"] is not None:  # (like=: the axis recorded)
        cross_axis = settings["cross_axis"]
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
    per_granule = settings["n_along"] or info["rows_per_granule"]
    n_along = None if settings["dx_along"] is not None else per_granule * n_gran
    if n_along is not None and rows.size < 0.95 * native_rows * n_gran:
        # part of a granule (e.g. scans missing): rows in proportion, so the
        # spacing is that of whole granules (Q14; was n_gran whole granules'
        # worth, e.g. 135 rows for 75 scans, 9.9 km instead of 18 km)
        n_along = max(2, int(round(per_granule * rows.size / native_rows)))
    return n_along


def _part(data, out, new_flags, extra, rows, d_in, seg):
    """The regridded arrays of one segment (out, from swath.regrid or
    swath.regrid_footprints; rows: its native rows, d_in: their along-track
    distances)."""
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
    """(data, flags) of an empty regular grid (no rows), of the shape a
    regridded swath has, so that empty and full results concatenate."""
    cross_axis = settings["cross_axis"]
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
    scan's middle pixel, as swath.swath_distances does for one scan."""
    basis = swath._matlab_round(lat.shape[0] / 2) - 1
    arc, _ = swath.arc_distance(lat[basis][None, :], lon[basis][None, :], lat, lon)
    arc = np.asarray(arc, dtype=float).copy()
    arc[: basis + 1] = -arc[: basis + 1]
    return np.deg2rad(arc) * swath.EARTH_RADIUS_KM


def _distances(lat, lon, segment):
    """(dx, dy) [cross x along] km: great-circle distance from the previous
    along-track row (NaN in the first row of each segment) and from the
    previous cross-track point (NaN in the first column)."""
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
    """
    Fill NaN values of temp [cross x along (x level ...)] along track, in
    place, for each cross-track position and level separately, within each
    segment of placeable scans (never across a segment break; segments of
    scans without positions are left alone). Points with ``bad_geolocation``
    (e.g. a pixel without a valid time in a scan that can be placed) are
    never filled and keep their states; being NaN, they are no donors either.

    - method "linear": linear in along-track row number between the nearest
      valid rows either side; "nearest": the value of the nearest valid row, a
      tie going to the later row (assumed to be MATLAB's fillmissing 'nearest'
      rule; the MATLAB comparison in tests/test_nadir_matlab.py checks it on
      real data). At a segment's ends (valid values on one side only), both
      take the nearest valid value.
    - max_scans: a run of more than this many successive NaN along-track rows
      (at one position and level) is left as it is, all of it; None: no limit.
    - flags (same shape): filled values get "filled" and lose every "no
      value" state ("missing", and the "removed as bad" ones such as
      "statistical_outlier"), in place.

    Returns (number of values filled, number of NaN values left (in runs
    longer than max_scans, or in a position and level with no value in its
    segment), number of the filled values that had a "removed as bad" state,
    e.g. screened or out of range; the rest were missing). Points with
    ``bad_geolocation`` are in none of the counts.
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
    """Clear "filled" (in place) where values are NaN: after regridding a
    point takes the OR of its inputs' states, but "filled" sits only on
    values that exist. The point keeps its inputs' "no value" states (or
    gets no_observation from the caller where it has none)."""
    flags[np.isnan(values)] &= ~states.FLAG_DTYPE(states.state("filled").bit)


def _to_dataset(ds, main, data, settings, native, note):
    """The gridded arrays as a Dataset with the variables and attributes of
    ds (see the module docstring)."""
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
        "gridding": gridding_attr(_NAME, settings, native)})
    return xr.Dataset(variables, coords=coords, attrs=attrs)


grid_nadir_sounders.__doc__ = __doc__

__all__ = ["grid_nadir_sounders"]
