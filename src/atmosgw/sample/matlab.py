"""
MATLAB-matching mode: reproduce what the MATLAB sampler computes for a track.

The default method of this package deliberately differs from the MATLAB
sampler (``docs/sample/quirks.md``). This module reproduces the MATLAB calculation
step by step, so that Python can be compared with MATLAB reference outputs:
the same nodes, weights, ranked cut, single-precision arithmetic where MATLAB
uses single, interpolation and NaN rules. It is for checking, not speed: one
measurement at a time, vectorised inside a measurement.

Inputs and outputs
------------------
Every function takes and returns NumPy arrays whose floating-point class
follows MATLAB's rule (a ``single`` meeting a ``double`` gives ``single``;
see ``_compat``): the class of what you pass in is the class used, so read a
track file with its classes intact and the arithmetic follows. Quantities
MATLAB converts with ``single(...)`` are float32 here whatever came in. The
classes of the quantities that decide the result are the ones in the track
file (``Track.Lat``, ``Lon``, ``Prs``, ``ViewAngleH``, ``Weight.X``, ...);
``track_dtype``, ``weight_dtype`` and ``weight_rule`` (``plan_to_track``) say
which classes a plan is turned into, and ``placement_class``
(``sample_track``, ``sample_measurement``, ``place_blob``) is a diagnostic
(see Science). ``vertical_measure`` (``blob``, ``sample_measurement``,
``sample_track``) selects MATLAB's weighting of the vertical nodes or the
weight per height covered, which is not MATLAB's.

Steps, each a function (names after the MATLAB code):

======================  ====================================================
``read_track``          track file or mapping -> dict of ``Track``,
                        ``Weight``, ``Recon`` arrays (classes kept)
``prepare_model``       core set-up: log10, pressure range, sort, longitude
                        wrap, single arrays
``model_from_field``    the same from a ``GriddedField``
``blob``                ``gaussian_blob.m``: (X, Y, Prs, W), [nX, nY, nPrs]
``thin``                the ranked cut: kept indices and normalised weights
``rotate_blob``         the rotation to the line of sight (east, north)
``place_blob``          distance, direction and ``reckon``
``nearest_time_step``   nearest model time, first minimum on ties
``interpolate``         the ``griddedInterpolant`` (linear, no extrapolation)
``combine``             the weighted mean with ``IncludeNaNs``
``sample_measurement``  ``innercore`` for one measurement
``sample_track``        the loop, and ``unified_reconstructor``'s ordering
``reconstruct``         the reshape of the results to [levels x profiles]
``plan_to_track``       a sampling plan as ``Track``, ``Weight``, ``Recon``
======================  ====================================================

``sample_track(track, weight, model, *, fine_spacing, recon=None, ...)`` returns
a dict: ``T``, ``TSimple`` (flat, track order, class of ``Track.Lon``),
``status`` (int8: 0 sampled; 2 NaN input; 3 centre above the pressure range;
4 below it; MATLAB's ``InnerError``; 1 not computed, outside ``indices``),
``time_step`` (0-based model step used, -1 where none), ``valid_weight`` (sum
of the normalised weights of the nodes with a value), ``n_nodes`` (nodes kept
by the cut), ``elapsed_seconds``, and,
if ``recon`` is given, ``reconstructed``: ``T``, ``TSimple`` and every
numeric ``Track`` field with the right number of points, reshaped to
[levels x profiles] (float32 except ``Time``, as ``SaveSingles``).
``keep_nodes=True`` adds ``nodes``: for each sampled measurement a dict with
``X``, ``Y`` (blob frame, km), ``Prs`` (log10 hPa), ``W`` (normalised),
``kept`` (0-based linear indices, column-major, into the full blob),
``points`` (the same, 1-based as MATLAB's ``Points``), ``Lat``, ``Lon``,
and ``Tnodes`` (and ``Wfull``, the weights of the whole blob, only with
``keep_full_weights=True``); the total number of stored values is limited to
``MAX_KEPT_VALUES`` (2e7), checked as the run proceeds. ``indices`` restricts
the work to those flat track positions (0-based); the rest stay NaN.

``sample_model(..., mode="matlab", fine_spacing=...)`` (see ``output``) runs this
for a sampling plan and a ``GriddedField``.

Science
-------
The calculation is that of ``sampling_core_v3.m`` (``innercore`` and the set-up
above it) and ``common/gaussian_blob.m`` of Model-Sampling at commit 9e2c32b;
line numbers below are in that commit. Quantities in this mode are as MATLAB
holds them:

- pressure is log10(hPa) (lines 217, 286); height is the US Standard
  Atmosphere altitude of the pressure (``p2h``, ``h2p``: double);
- the blob extends BlobScale (3) sigma either way in X and Y, on grids made by
  MATLAB's colon operator from -3 sigma with step FineGrid(1) and FineGrid(2)
  km, which are generally NOT symmetric about 0 (``gaussian_blob.m`` 22-23);
- the vertical nodes are evenly spaced in log10 pressure with step FineGrid(3)
  (1/80 decade) between the pressures of the heights BlobScale sigma below
  and above the centre (31-36, 73), and the weights are the Gaussian in
  height at those nodes, with no Jacobian (92);
- the weights are the outer product of the three 1-D densities (99-103),
  ranked (stable, descending, NaNs first), accumulated, cut where the
  cumulative sum first reaches MinSignal (0.97) of the total, and normalised
  (640-655);
- non-zero ``ViewAngleZ`` (the shear of lines 667-671) is not implemented and
  raises ``NotImplementedError``; so do ``Weight.Z`` < 0 (channel weighting
  functions, ``gaussian_blob.m`` 38-70) and weight formats other than
  ``gaussian``; ``Weight.X`` or ``Weight.Y`` <= 0 raises ``ValueError`` as
  MATLAB stops there (82-89);
- the rotation is R = [cosd(90-A) -sind(90-A); sind(90-A) cosd(90-A)] applied
  to (X, Y) (683-690); distance is ``distdim(quadadd(X, Y), 'km', 'deg')``,
  direction ``wrapTo180(90 - atan2d(Y, X))``, position from ``reckon`` (701-714),
  latitude forced real;
- the model step is the nearest in time, the first minimum on ties (722); the
  interpolant is linear in (longitude, latitude, log10 p) with NaN outside
  the grid and NaN if any of the eight corners is NaN (351-357, 728);
- the value is sum(T W) / sum(W) over the nodes where both are numbers
  (``IncludeNaNs``, 735-738); ``TSimple`` is the interpolant at the centre
  (744).

Classes and arithmetic, as settled by the arithmetic fixture
(``tests/sample/data/matlab_arithmetic_fixture.mat``, MATLAB R2024b, compared in
``tests/sample/test_matlab_arithmetic.py``; the rules and the evidence are in
``_compat``):

- A ``single`` with a ``double`` in ``+ - * /`` is computed in double from the
  exact values and rounded once to single (not "the double is made single
  first"); a ``single`` compared with a ``double`` is compared exactly. Both
  apply to the blob's end points (``-BlobScale*WeightX``), the height edges
  ``BlobScale*[-1 1].*WeightZ + z``, the weights ``single(FWHM)/2.355``, the
  cut threshold ``max(WSort).*MinSignal``, the pressure limits and
  ``Sample.Prs < log10(MinPrs)``.
- ``Fine.X``, ``Fine.Y``: MATLAB's colon with a ``single`` end point and a
  double step is ``single`` (step kept as given): they take the class of the
  weight (``single`` in the track files written by
  ``oif_mergedlimb_singlefile.m`` lines 305-320). The densities (``normpdf``)
  and W follow the class mix of their arguments.
- Vertical: ``p2h`` and ``h2p`` return ``double``. The edges are single when
  WeightZ is, so the heights are rounded to single before ``h2p``; the colon
  between the two ``log10`` pressures is then double, and ``single()`` of it
  gives ``Fine.Prs`` (73). The vertical density is ``normpdf`` of double x and
  mu with a single sigma: single.
- Interpolation: ``single`` data and query points (354, 728, 744).
- Placement: ``quadadd``, ``distdim``, ``atan2d``, ``wrapTo180`` and ``reckon``
  work in the class of X and Y. MATLAB's ``reckon`` on single inputs computes in
  single (188 of 197 latitudes identical; a double calculation rounded at the end
  gives 55), so ``placement_class="double"`` is not MATLAB's behaviour; it is
  kept only as a diagnostic. The rotation ``R*A`` rounds the first product and
  adds the second with one rounding (bit-identical).
- Sums: ``cumsum`` is sequential in single (bit-identical) and so is
  ``sum(x,'omitnan')`` in the one table recorded; the plain ``sum`` of singles is
  neither sequential nor NumPy's pairwise order and was not identified, so
  ``combine`` can differ from MATLAB in the last bits (within 2 spacings of the
  result in the fixture; up to 6 spacings for sums of 2048 positive values over six
  decades). The ranked cut (sort, cumulative sum, ``Cidx``, thresholds that land
  on or beside a cumulative value) reproduces MATLAB exactly.
- Track classes: in the reference files made by the generator ``Track`` and
  ``Weight`` are double. A weight given by one number is ``single(ones).*FWHM
  ./2.355`` (single-valued, stored as double); a weight given as a table against
  height is a double ``interp1(...)./2.355`` (MLS across-track and vertical): see
  ``plan_to_track`` and its ``weight_rule``. The files read by ``read_track`` give
  arrays the class MATLAB gave them (whole numbers stored as ``uint8`` come back
  double). The track files of ``oif_mergedlimb_singlefile.m`` are single except
  ``Time``: pass float32 for those.

Settled by the committed fixtures (``tests/sample/data``): with the double-class track
of the sampler fixture (9 blobs, 2 model cases) ``Fine.X``, ``Fine.Y``,
``Fine.Prs`` and the kept indices (set and order) are bit-identical; ``W`` to
1.5e-13 relative; positions to 3e-14 degree; the interpolated values at the
nodes are bit-identical, NaN border included, so the interpolant's formula and
its NaN rule are right; the model limits and their rounding match the core's
``Settings``; ``T`` is within 1e-4 K and ``TSimple`` exact. The arithmetic
fixture settles the single-class paths function by function (blob in single,
double and mixed classes: axes and ``Fine.Prs`` bit-identical, ``W`` within 4
float32 spacings). What stays UNVERIFIED: a full sampler run on a single-class
track (the fixtures' tracks are double; the single-class arithmetic is verified
function by function, not end to end); the order of single-precision ``sum``;
the exact last element of a colon whose count is within rounding of an
integer (26 of 1,134 cases differ by up to 2 spacings of the larger end point);
single-precision ``exp``, ``sin``, ``cos``, ``atan2`` and ``log10``, which MATLAB
rounds differently from NumPy in a few percent of values (one unit in the last
place); the class of a colon with double end points and a single step; a NaN
corner with zero weight in ``griddedInterpolant``.

Origin
------
Port of ``sampling_core_v3.m`` (set-up lines 204-358, 441; ``innercore`` 520-753),
``common/gaussian_blob.m``, ``common/instrument_settings.m`` (FineGrid values) and
``common/unified_reconstructor.m`` (Model-Sampling, commit 9e2c32b), with
``p2h``/``h2p`` replaced by their Python equivalents in ``atmosgw.curate``. MATLAB
names to Python names: ``Settings.FineGrid`` ``fine_spacing``; ``BlobScale``
``blob_scale``; ``MinSignal`` ``min_signal``; ``MinPrs``, ``MaxPrs`` ``min_prs``,
``max_prs``; ``IncludeNaNs`` ``include_nans``; ``Sample.WeightX/Y/Z``
``weight_x/y/z``; ``Sample.AngleH`` ``angle_h``; ``Fine`` the tuple (X, Y, Prs);
``W`` ``w``; ``Points`` ``kept`` (0-based); ``TSample``/``TSimple`` ``T``/``TSimple``.

Validation
----------
``tests/sample/test_compat.py``, ``tests/sample/test_matlab_steps.py``,
``tests/sample/test_matlab_sampler.py``: known answers for every step and the agreement
with the default method on a smooth field. Against MATLAB:
``tests/sample/test_matlab_fixture.py`` (committed reference),
``tests/sample/test_matlab_arithmetic.py`` (the arithmetic fixture: every function, in
single and double) and ``tests/sample/test_matlab_reference.py`` (larger local
references).

Status
------
New and preliminary. AI-written (Claude); not yet reviewed line by line.

Usage
-----
>>> import numpy as np
>>> from atmosgw.sample.matlab import blob, thin
>>> x, y, p, w = blob(np.float32(1.0), np.float32(60.0), np.float32(8.0),
...                   np.float32(1.5), (10.0, 2.0, 1 / 80))
>>> kept, weights = thin(w)
>>> bool(abs(float(weights.sum()) - 1) < 1e-4)  # normalised by a sequential single sum
True

Change log
----------
2026/12/02 [Claude] first version
2026/12/02 [Claude] arithmetic follows the arithmetic fixture; keep_nodes capped by
2026/12/03 [Claude] renamed after Wright and Hindley (2018) (fine_grid, x/y/z, ...)
2026/12/03 [Claude] vertical_viewing_angle is WH2018's beta (90 for limb, was 0)
MAX_KEPT_VALUES, no Wfull unless asked; vertical_measure; weight_rule; _round_1e4
and the file classes corrected
"""

import os
import time as _time

import numpy as np

from atmosgw.curate.atmosphere import height_to_pressure, pressure_to_height
from atmosgw.curate.matlab_time import datetime_to_datenum
from atmosgw.sample._compat import (
    arith,
    atan2d,
    colon,
    cosd,
    fma,
    km_to_deg,
    log10,
    normpdf,
    quadadd,
    reckon,
    result_class,
    sequential_sum,
    sind,
    stable_descending_order,
    wrap_to_180,
)
from atmosgw.sample.blob import FWHM_PER_SIGMA

# common/instrument_settings.m lines 62-75: [along km, across km, decades of p]
FINE_SPACINGS = {
    "limb_regions": (10.0, 0.5, 1 / 80), "limb_merged": (10.0, 0.5, 1 / 80),
    "gnss_htest": (10.0, 0.5, 1 / 80), "COSMIC": (10.0, 0.5, 1 / 80),
    "HIRDLS": (10.0, 2.0, 1 / 80), "SABER": (10.0, 2.0, 1 / 80),
}
_REQUIRED_TRACK = ("Lat", "Lon", "Prs", "Time", "ViewAngleH", "ViewAngleZ")
_SIGMA_DIVISOR = 2.355  # oif_mergedlimb.m lines 211-213: sigma = FWHM / 2.355
# keep_nodes stores nine arrays per measurement, 245,000 nodes for one SABER blob on
# the (10, 0.5, 1/80) grid (about 18 MB): cap the total number of stored values
# (2e7 values are about 160 MB in float64 and int64)
MAX_KEPT_VALUES = 20_000_000
_STATUS_OK, _STATUS_NAN, _STATUS_ABOVE, _STATUS_BELOW = 0, 2, 3, 4


def read_track(source):
    """Track file (or mapping) -> ``{"Track": ..., "Weight": ..., "Recon": ...}``,
    each a dict of NumPy arrays with the classes of the file (see the module
    docstring). ``Track`` and ``Weight`` numeric arrays are flattened in MATLAB's
    column-major order; ``Weight["Format"]`` is an array of str. ``source``: a
    path to a MAT-file (version 7 through ``scipy``, version 7.3 through
    ``atmosgw.curate.readers.read_mat``) or a mapping with keys ``Track``,
    ``Weight`` and optionally ``Recon`` (e.g. from ``read_mat``)."""
    if isinstance(source, (str, os.PathLike)):
        source = _load_mat(source)
    if "Track" not in source or "Weight" not in source:
        raise ValueError("a track needs the variables 'Track' and 'Weight'.")
    track = _fields(source["Track"])
    missing = [n for n in _REQUIRED_TRACK if n not in track]
    if missing:
        raise ValueError(f"Track lacks {', '.join(missing)}.")
    n = track["Lat"].size
    track = {k: _flatten_if_points(v, n) for k, v in track.items()}
    weight = {k: _flatten_if_points(v, n) for k, v in _fields(source["Weight"]).items()}
    if "Format" not in weight:  # sampling_core_v3.m line 221
        weight["Format"] = np.array(["gaussian"] * n)
    elif weight["Format"].size == 1 and n != 1:
        weight["Format"] = np.repeat(weight["Format"].reshape(-1), n)
    recon = {k: np.asarray(v).reshape(-1, order="F")
             for k, v in _fields(source.get("Recon", {})).items()}
    return {"Track": track, "Weight": weight, "Recon": recon}


def prepare_model(lon, lat, pressure_hpa, time_datenum, t, *, min_prs=0.0,
                  max_prs=1100.0):
    """The core's model set-up (``sampling_core_v3.m`` 286-358, 441): log10
    pressure; levels within [log10 min_prs, log10 max_prs]; ``max_prs`` and
    ``min_prs`` narrowed to the model's range, rounded to 1e-4 hPa; every
    axis sorted ascending (stable) with ``t`` reordered; a wrap-around column
    at each end if the longitudes cover the globe without one; axes and values
    as float32. ``t`` is [time, lon, lat, pressure] in the order given;
    longitudes are used as given (MATLAB's loaders give -180 to 180).

    Returns a dict: ``Lon``, ``Lat``, ``Prs`` (log10 hPa), float32, ascending;
    ``Time`` float64; ``T`` float32 [time, lon, lat, prs]; ``MinPrs``,
    ``MaxPrs`` (hPa, as the core's ``Settings`` after set-up).

    Memory: the model is held several times over while this runs (the input
    ``t``, the level-trimmed copy, one sorted copy per axis, the wrap-around
    concatenation and the final float32 copy), so allow about five times the size
    of ``t``; the result holds one float32 copy. Nothing is released early, as
    this mode is for checking against MATLAB, not for large models."""
    lon, lat, time_datenum = (_float_axis(a) for a in (lon, lat, time_datenum))
    prs = log10(_float_axis(pressure_hpa))
    t = np.asarray(t)
    expected = (time_datenum.size, lon.size, lat.size, prs.size)
    if t.shape != expected:
        raise ValueError(f"t has shape {t.shape}; expected [time, lon, lat, "
                         f"pressure] = {expected}.")

    # keep the levels in range (line 299); a single against a double is compared exactly
    with np.errstate(divide="ignore"):
        high = np.log10(np.asarray(max_prs, dtype=np.float64))
        low = np.log10(np.asarray(min_prs, dtype=np.float64))
    keep = (prs.astype(np.float64) <= high) & (prs.astype(np.float64) >= low)
    if not keep.any():
        raise ValueError("no model level lies within [min_prs, max_prs].")
    prs, t = prs[keep], t[..., keep]

    # narrow the limits to the model's levels (lines 305-314); 10.^ and round in
    # the class of the model's pressure
    top = _ten_to(prs.max())
    if _less(top, max_prs):
        max_prs = _round_1e4(top)
    bottom = _ten_to(prs.min())
    if _less(min_prs, bottom):
        min_prs = _round_1e4(bottom)
    if min_prs == 0:  # line 441
        min_prs = bottom

    # sort every axis ascending (lines 317-331)
    axes = [time_datenum, lon, lat, prs]
    for i, axis in enumerate(axes):
        order = np.argsort(axis, kind="stable")
        axes[i] = axis[order]
        t = np.take(t, order, axis=i)
    time_datenum, lon, lat, prs = axes

    # wrap-around columns (lines 342-346)
    if lon.size > 1:
        step = np.diff(lon).mean(dtype=lon.dtype)
        turn = lon.dtype.type(360)
        if abs(lon[-1] - lon[0] + step - turn) < step / lon.dtype.type(2):
            t = np.concatenate([t[:, -1:], t, t[:, :1]], axis=1)
            lon = np.concatenate([lon[-1:] - turn, lon, lon[:1] + turn])
    return {"Lon": lon.astype(np.float32), "Lat": lat.astype(np.float32),
            "Prs": prs.astype(np.float32), "Time": time_datenum.astype(np.float64),
            "T": np.ascontiguousarray(t, dtype=np.float32),
            "MinPrs": min_prs, "MaxPrs": max_prs}


def model_from_field(field, *, min_prs=0.0, max_prs=1100.0):
    """``prepare_model`` for a ``GriddedField``: longitudes brought into
    [-180, 180] as MATLAB's model loaders do, one time step per model time
    (a single step at datenum 0 if the field has no times). Fixed pressure
    levels only: MATLAB has one pressure axis for every column."""
    if field.column_dependent:
        raise TypeError("the MATLAB-matching mode needs fixed pressure levels, "
                        "not hybrid or stored-pressure levels.")
    nlev, nlat, nlon = field.pressure.size, field.latitude.size, field.longitude.size
    steps = 1 if field.times is None else field.times.size
    t = np.empty((steps, nlon, nlat, nlev), dtype=np.float32)
    for i in range(steps):
        values = field.values(None if field.times is None else i)
        t[i] = np.asarray(values).reshape(nlev, nlat, nlon).transpose(2, 1, 0)
    lon = wrap_to_180(field.longitude)
    times = np.zeros(1) if field.times is None else datetime_to_datenum(field.times)
    return prepare_model(lon, field.latitude, field.pressure, times, t,
                         min_prs=min_prs, max_prs=max_prs)


def blob(sample_log10_prs, weight_x, weight_y, weight_z, fine_spacing, blob_scale=3.0,
         vertical_measure="log_pressure"):
    """``gaussian_blob.m``: (X, Y, Prs, W), each [nX, nY, nPrs], MATLAB's
    ``Fine.X``, ``Fine.Y``, ``Fine.Prs`` (``meshgrid`` of the three axes, as
    lines 99-103) and ``W`` (the product of three normal densities). Flatten
    with ``order="F"`` for MATLAB's ``(:)``. ``sample_log10_prs``: the centre in
    log10 hPa; ``weight_x/y/z``: sigmas in km; ``fine_spacing``: (km, km, decades).

    ``vertical_measure``: what a vertical node stands for. ``"log_pressure"``
    (default, MATLAB's): every node has the weight of the Gaussian in height at
    its height, as if the nodes were equally spaced in height, though they are
    equally spaced in log10 pressure, so the weight of a node per kilometre of
    height is the Gaussian divided by the local node density (a slow variation
    across the blob; ``docs/sample/quirks.md``, Q2). ``"height"``: each node's weight
    is multiplied by ``|dz/d log10 p|`` (the height covered by the node, from
    the gradient of the node heights), i.e. the quadrature of the Gaussian in
    height on these nodes. Not MATLAB's; it is the check of how much Q2 matters.
    """
    if vertical_measure not in ("log_pressure", "height"):
        raise ValueError(f"vertical_measure is {vertical_measure!r}; use "
                         "'log_pressure' (MATLAB) or 'height'.")
    sample_log10_prs, weight_x, weight_y, weight_z = (
        np.asarray(v).reshape(-1)[0] for v in (sample_log10_prs, weight_x,
                                                weight_y, weight_z))
    if not weight_x > 0 or not weight_y > 0:  # lines 82-89 (MATLAB stops)
        raise ValueError("Weight.X and Weight.Y must be positive: MATLAB stops "
                         "with 'Code not configured for fixed ... weighting'.")
    if weight_z < 0:
        raise NotImplementedError("Weight.Z < 0 selects a channel weighting "
                                  "function (gaussian_blob.m lines 38-70).")
    step_x, step_y, step_z = fine_spacing
    x = colon(arith(np.multiply, -blob_scale, weight_x), step_x,
              arith(np.multiply, blob_scale, weight_x))
    y = colon(arith(np.multiply, -blob_scale, weight_y), step_y,
              arith(np.multiply, blob_scale, weight_y))

    # vertical axis: even in log10 p between the pressures of centre -/+ 3 sigma
    class_p = result_class(sample_log10_prs)
    centre_height = pressure_to_height(_ten_to(class_p.type(sample_log10_prs)))
    edges = arith(np.multiply, np.array([-blob_scale, blob_scale], dtype=np.float64),
                  weight_z)  # BlobScale*[-1,1].*WeightZ: in the class of WeightZ
    edges = arith(np.add, edges, centre_height)  # + z: a single plus a double
    z = np.log10(height_to_pressure(edges.astype(np.float64)))  # (high p, low p)
    prs = colon(z[1], step_z, z[0]).astype(np.float32)

    # three 1-D densities (lines 82-92)
    wx = normpdf(x, 0.0, weight_x)
    wy = normpdf(y, 0.0, weight_y)
    height = pressure_to_height(_ten_to(prs))
    wz = normpdf(height, centre_height, weight_z)

    w = arith(np.multiply, arith(np.multiply, wx[:, None, None], wy[None, :, None]),
              wz[None, None, :])  # Wx.*Wy.*Wz, left to right
    if vertical_measure == "height" and prs.size > 1:
        log_p = prs.astype(np.float64)
        node_height = pressure_to_height(10.0 ** log_p)
        factor = np.abs(np.gradient(node_height, log_p))
        w = (w * factor[None, None, :]).astype(w.dtype)
    grid_x, grid_y, grid_p = np.meshgrid(x, y, prs, indexing="ij")
    return grid_x, grid_y, grid_p, w


def thin(w, min_signal=0.97):
    """The ranked cut (``sampling_core_v3.m`` 640-655). Returns ``(kept,
    weights)``: ``kept`` the 0-based indices (int64) into ``w.ravel(order="F")``
    of the highest-weight points whose cumulative |W| first reaches
    ``min_signal`` of the total, in ranked order; ``weights`` their W divided
    by their sum (NaNs omitted). Use ``kept + 1`` for MATLAB's ``Points``. If W
    has a NaN, nothing is kept (as MATLAB: ``find`` returns empty)."""
    flat = np.asarray(w).reshape(-1, order="F")
    if not np.issubdtype(flat.dtype, np.floating):
        flat = flat.astype(np.float64)
    absolute = np.abs(flat)
    order = stable_descending_order(absolute)
    cumulative = np.cumsum(np.abs(absolute[order]), dtype=flat.dtype)
    peak = np.nan if np.isnan(cumulative).all() else np.nanmax(cumulative)
    # max(WSort).*MinSignal: a single times a double, rounded once
    threshold = arith(np.multiply, peak, min_signal)
    with np.errstate(invalid="ignore"):
        reached = np.flatnonzero(cumulative >= threshold)
    kept = order[:reached[0] + 1] if reached.size else order[:0]
    chosen = flat[kept]
    with np.errstate(invalid="ignore", divide="ignore"):
        weights = chosen / sequential_sum(chosen)  # W./sum(W(:),'omitnan')
    return kept.astype(np.int64), weights.astype(flat.dtype, copy=False)


def rotate_blob(x, y, angle_h):
    """Rotate blob-frame offsets (km) so that +X points ``angle_h`` degrees
    clockwise from north (``sampling_core_v3.m`` 683-690); returns (east,
    north) in km. MATLAB's ``R*A`` multiplies the first term and then adds the
    second with one rounding (fused), which is reproduced (bit-identical to
    MATLAB in ``tests/sample/test_matlab_arithmetic.py``)."""
    turn = arith(np.subtract, 90.0, angle_h)
    c, s = cosd(turn), sind(turn)
    x, y = np.asarray(x), np.asarray(y)
    east = fma(-s, y, arith(np.multiply, c, x))
    north = fma(c, y, arith(np.multiply, s, x))
    return east, north


def place_blob(lat0, lon0, east, north, *, placement_class=None):
    """Latitude and longitude (degrees) of nodes at (east, north) km from
    (lat0, lon0) (``sampling_core_v3.m`` 701-714). ``placement_class``: None
    (MATLAB's class rule) or "double" (see the module docstring)."""
    dtype = _placement_dtype(placement_class)
    distance = km_to_deg(quadadd(east, north))
    cls = result_class(east, north)
    direction = wrap_to_180(-atan2d(north, east) + cls.type(90))
    return reckon(lat0, lon0, distance, direction, dtype=dtype)


def nearest_time_step(model_time, time):
    """0-based index of the model time nearest ``time`` (datenums); the first
    of equal distances (``min`` returns the first minimum, line 722)."""
    return int(np.argmin(np.abs(time - np.asarray(model_time, dtype=np.float64))))


def interpolate(model, step, lon, lat, log_prs):
    """The model's ``griddedInterpolant`` (linear, no extrapolation) at the
    points: float32 arithmetic, NaN outside the grid (edges inclusive), NaN
    where any of the eight corners is NaN. ``step``: 0-based time index."""
    queries = [np.asarray(q, dtype=np.float32) for q in (lon, lat, log_prs)]
    shape = np.broadcast_shapes(*(q.shape for q in queries))
    queries = [np.broadcast_to(q, shape).reshape(-1) for q in queries]
    axes = (model["Lon"], model["Lat"], model["Prs"])
    values = model["T"][step]
    index, fraction = [], []
    inside = np.ones(queries[0].shape, dtype=bool)
    for q, axis in zip(queries, axes):
        if axis.size < 2:
            raise ValueError("every model axis needs at least two points.")
        with np.errstate(invalid="ignore"):
            inside &= (q >= axis[0]) & (q <= axis[-1])
        i = np.clip(np.searchsorted(axis, q, side="right") - 1, 0, axis.size - 2)
        index.append(i)
        with np.errstate(invalid="ignore", divide="ignore"):
            fraction.append((q - axis[i]) / (axis[i + 1] - axis[i]))
    (i, j, k), (tx, ty, tz) = index, fraction
    with np.errstate(invalid="ignore"):
        def lerp(a, b, f):
            return (np.float32(1) - f) * a + f * b

        c00 = lerp(values[i, j, k], values[i + 1, j, k], tx)
        c10 = lerp(values[i, j + 1, k], values[i + 1, j + 1, k], tx)
        c01 = lerp(values[i, j, k + 1], values[i + 1, j, k + 1], tx)
        c11 = lerp(values[i, j + 1, k + 1], values[i + 1, j + 1, k + 1], tx)
        out = lerp(lerp(c00, c10, ty), lerp(c01, c11, ty), tz)
    out = np.where(inside, out, np.float32(np.nan)).astype(np.float32)
    return out.reshape(shape)


def combine(t_nodes, w, include_nans=True):
    """``TSample`` (``sampling_core_v3.m`` 735-741): returns ``(value,
    valid_weight)``. With ``include_nans`` the nodes where T and W are numbers
    only; value NaN if there are none. ``valid_weight`` is the sum of W over
    those nodes. Classes as MATLAB: the products ``T.*W`` and their sum are in
    the class of the pair (single if either is), the sum of ``W`` in the class of
    ``W``, and the division of a single by a double is rounded once to single.
    The sums use NumPy's order; MATLAB's order for single sums is not known
    (``docs/sample/validation.md``)."""
    t_nodes, w = np.asarray(t_nodes), np.asarray(w)
    cls = result_class(t_nodes, w)
    if include_nans:
        good = ~np.isnan(t_nodes) & ~np.isnan(w)
        if not good.any():
            return cls.type(np.nan), w.dtype.type(0)
        weight_sum = np.sum(w[good], dtype=w.dtype)
        product = arith(np.multiply, t_nodes[good], w[good])
        return (arith(np.divide, np.sum(product, dtype=cls), weight_sum), weight_sum)
    product = arith(np.multiply, t_nodes, w)
    return np.sum(product, dtype=cls), np.sum(w, dtype=w.dtype)


def sample_measurement(lat, lon, log_prs, time, angle_h, angle_z, weight_x, weight_y,
                       weight_z, model, *, fine_spacing, blob_scale=3.0,
                       min_signal=0.97, include_nans=True, placement_class=None,
                       keep_nodes=False, keep_full_weights=False,
                       vertical_measure="log_pressure"):
    """``innercore`` for one measurement (``sampling_core_v3.m`` 569-751).
    ``log_prs`` is log10 hPa, ``time`` a datenum, ``model`` from
    ``prepare_model``. Returns a dict: ``status``, ``T``, ``TSimple``,
    ``time_step``, ``valid_weight``, ``n_nodes`` and, if ``keep_nodes``,
    ``nodes`` (see the module docstring); ``keep_full_weights`` adds ``Wfull``,
    the weights of the whole blob, to ``nodes`` (large: not stored otherwise).
    ``vertical_measure``: see ``blob``."""
    out = {"status": _STATUS_NAN, "T": np.float32(np.nan),
           "TSimple": np.float32(np.nan), "time_step": -1,
           "valid_weight": np.float32(np.nan), "n_nodes": 0}
    if any(np.isnan(v) for v in (lon, lat, log_prs, time, angle_h, angle_z)):
        return out
    low = log10(np.asarray(model["MinPrs"]))  # MinPrs may be 0 -> -inf
    high = log10(np.asarray(model["MaxPrs"]))
    if _less(log_prs, low):
        out["status"] = _STATUS_ABOVE
        return out
    if _less(high, log_prs):
        out["status"] = _STATUS_BELOW
        return out
    if np.isnan(weight_x + weight_y + weight_z):
        return out
    if angle_z != 0:
        raise NotImplementedError("ViewAngleZ != 0 (the shear of lines 667-671) "
                                  "is not implemented.")

    grid_x, grid_y, grid_p, w_full = blob(log_prs, weight_x, weight_y, weight_z,
                                          fine_spacing, blob_scale, vertical_measure)
    kept, w = thin(w_full, min_signal)
    x = grid_x.reshape(-1, order="F")[kept]
    y = grid_y.reshape(-1, order="F")[kept]
    p = grid_p.reshape(-1, order="F")[kept]
    east, north = rotate_blob(x, y, angle_h)
    node_lat, node_lon = place_blob(lat, lon, east, north,
                                    placement_class=placement_class)
    step = nearest_time_step(model["Time"], time)
    t_nodes = interpolate(model, step, node_lon, node_lat, p)
    value, valid_weight = combine(t_nodes, w, include_nans)
    simple = interpolate(model, step, lon, lat, log_prs).reshape(-1)[0]
    out.update(status=_STATUS_OK, T=np.float32(value), TSimple=np.float32(simple),
               time_step=step, valid_weight=np.float32(valid_weight),
               n_nodes=int(kept.size))
    if keep_nodes:
        out["nodes"] = {"X": x, "Y": y, "Prs": p, "W": w, "kept": kept,
                        "points": kept + 1, "Lat": node_lat, "Lon": node_lon,
                        "Tnodes": t_nodes}
        if keep_full_weights:
            out["nodes"]["Wfull"] = w_full
    return out


def sample_track(track, weight=None, model=None, *, fine_spacing, recon=None,
                 blob_scale=3.0, min_signal=0.97, include_nans=True,
                 placement_class=None, indices=None, keep_nodes=False,
                 keep_full_weights=False, vertical_measure="log_pressure",
                 save_singles=True):
    """Sample ``model`` along a track as MATLAB does (see the module
    docstring). ``track`` and ``weight``: dicts as from ``read_track`` (or the
    whole ``read_track`` result as ``track``, with ``weight`` and ``recon``
    omitted). ``fine_spacing``: (km, km, decades) or a key of ``FINE_SPACINGS``.
    ``keep_nodes`` stores the node arrays of every measurement run; the total
    number of stored values is limited to ``MAX_KEPT_VALUES`` (2e7: about 9
    of the largest SABER blobs on the (10, 0.5, 1/80) grid, 245,000 nodes and nine
    arrays each, or thousands of small ones) and exceeding it
    raises ``ValueError`` as the run proceeds. ``keep_full_weights`` also keeps
    ``Wfull``, the weights of the whole blob. ``vertical_measure``: ``"log_pressure"``
    (MATLAB's) or ``"height"`` (see ``blob``)."""
    if "Track" in track:
        track, weight, recon = (track["Track"], track["Weight"],
                                recon if recon is not None else track.get("Recon"))
    if weight is None or model is None:
        raise TypeError("sample_track needs the track, its weights and a model.")
    fine_spacing = resolve_fine_spacing(fine_spacing)
    n = np.asarray(track["Lat"]).size
    formats = np.asarray(weight.get("Format", ["gaussian"] * n)).reshape(-1)
    if not all(str(f).lower() == "gaussian" for f in formats):
        raise NotImplementedError("only 'gaussian' weight formats are implemented.")
    angle_z = np.asarray(track["ViewAngleZ"])
    if np.any(np.nan_to_num(angle_z) != 0):
        raise NotImplementedError("ViewAngleZ != 0 (the shear of lines 667-671) "
                                  "is not implemented.")
    lat, lon, prs, time, angle_h = (np.asarray(track[k]).reshape(-1) for k in
                                    ("Lat", "Lon", "Prs", "Time", "ViewAngleH"))
    log_prs = log10(prs if np.issubdtype(prs.dtype, np.floating)
                    else prs.astype(np.float64))  # line 217
    weights = [np.asarray(weight[k]).reshape(-1) for k in ("X", "Y", "Z")]

    cls = np.asarray(track["Lon"]).dtype
    cls = cls if np.issubdtype(cls, np.floating) else np.dtype(np.float64)
    result = {"T": np.full(n, np.nan, dtype=cls),
              "TSimple": np.full(n, np.nan, dtype=cls),
              "status": np.full(n, 1, dtype=np.int8),
              "time_step": np.full(n, -1, dtype=np.int64),
              "valid_weight": np.full(n, np.nan, dtype=np.float32),
              "n_nodes": np.zeros(n, dtype=np.int64)}
    nodes = {}
    todo = np.arange(n) if indices is None else np.asarray(indices, dtype=np.int64)
    stored = 0
    started = _time.perf_counter()
    for i in todo:
        one = sample_measurement(
            lat[i], lon[i], log_prs[i], time[i], angle_h[i], angle_z.reshape(-1)[i],
            weights[0][i], weights[1][i], weights[2][i], model,
            fine_spacing=fine_spacing, blob_scale=blob_scale, min_signal=min_signal,
            include_nans=include_nans, placement_class=placement_class,
            keep_nodes=keep_nodes, keep_full_weights=keep_full_weights,
            vertical_measure=vertical_measure)
        for name in ("T", "TSimple", "status", "time_step", "valid_weight",
                     "n_nodes"):
            result[name][i] = one[name]
        if keep_nodes and "nodes" in one:
            stored += sum(np.size(v) for v in one["nodes"].values())
            if stored > MAX_KEPT_VALUES:
                raise ValueError(
                    f"keep_nodes has stored {stored:,} values after {len(nodes) + 1} "
                    f"measurements, more than the limit of {MAX_KEPT_VALUES:,} "
                    "(about 160 MB): it is for inspecting a few measurements. Pass "
                    "`indices` for the ones to inspect.")
            nodes[int(i)] = one["nodes"]
    result["elapsed_seconds"] = _time.perf_counter() - started
    result["mode"] = "matlab"
    if keep_nodes:
        result["nodes"] = nodes
    if recon:
        # MATLAB reshapes Track after taking log10 of Prs (line 217)
        result["reconstructed"] = reconstruct({**track, "Prs": log_prs}, recon, result,
                                              save_singles)
    return result


def reconstruct(track, recon, result, save_singles=True):
    """``unified_reconstructor.m``: the results and every ``Track`` variable
    with as many points as ``Recon``, reshaped to the shape given by ``Recon``
    (levels first, then profiles, for ``Recon.x`` the profile and ``Recon.z``
    the level). Returns a dict. ``ViewAngleH`` and ``ViewAngleZ`` are
    dropped; with ``save_singles`` the float64 arrays of one value per point
    except ``Time`` become float32. The scalar ``PatternDay`` stays float64: that
    is what the MATLAB output of the committed fixture holds (``SaveSingles``
    in ``unified_reconstructor.m`` would convert it; the file shows it did not)."""
    order, shape = reconstruction_order(recon)
    out = {}
    for name, values in track.items():
        if name in ("ViewAngleH", "ViewAngleZ"):
            continue
        values = np.asarray(values)
        if values.dtype.kind in "fiub" and values.size == order.size:
            values = values.reshape(-1, order="F")[order].reshape(shape, order="F")
        out[name] = values
    out["T"] = np.asarray(result["T"]).reshape(-1)[order].reshape(shape, order="F")
    out["TSimple"] = np.asarray(result["TSimple"]).reshape(-1)[order].reshape(
        shape, order="F")
    if save_singles:
        for name, values in out.items():
            if (isinstance(values, np.ndarray) and values.dtype == np.float64
                    and name != "Time" and values.size == order.size):
                out[name] = values.astype(np.float32)
    return out


def reconstruction_order(recon):
    """The ordering of ``unified_reconstructor.m`` 36-48: ``(order, shape)``,
    0-based flat indices that put the points in order and the shape. The
    ``Recon`` fields are the dimensions in descending name order (``z`` then
    ``x``: first dimension fastest); points are sorted by the last
    dimension first, as ``sortrows(List, NDims:-1:1)`` (stable)."""
    names = sorted((k for k in recon if k != "PatternDay"), reverse=True)
    if not names:
        raise ValueError("Recon has no dimension fields.")
    columns = [np.asarray(recon[k]).reshape(-1) for k in names]
    shape = tuple(int(np.nanmax(c)) for c in columns)
    order = np.lexsort(columns)  # last column is the primary key
    return order, shape


def plan_to_track(plan, *, track_dtype=np.float64, weight_dtype=np.float64,
                  sigma_divisor=_SIGMA_DIVISOR, weight_rule="single"):
    """A sampling plan as the MATLAB track: ``(track, weight, recon)`` dicts of
    flat arrays, profiles in order and levels fastest (as MATLAB's
    ``flatten(X')`` of a [profile x level] array), as ``read_track`` returns.

    Track values are converted to ``track_dtype`` except ``Time`` (datenum,
    float64); weights are sigma = FWHM / ``sigma_divisor`` (MATLAB's 2.355, not
    2 sqrt(2 ln 2)), stored in ``weight_dtype``. The generator forms them in two
    ways (``oif_mergedlimb.m`` 205-232): a width given by one number is
    ``single(ones).*FWHM./2.355``, a single divided by a double scalar, computed in
    double and rounded once to single (``weight_rule="single"``, the default); a
    width given as a table against height is ``interp1(...)./2.355``, a double
    (``"double"``), even where the table happens to be constant. The plan cannot
    say which, so give ``weight_rule`` as one string or a dict for ``"X"``,
    ``"Y"``, ``"Z"``. The committed fixture shows both: MLS along-track single,
    across-track and vertical double; HIRDLS and SABER all single.
    ``ViewAngleH`` is the plan's horizontal viewing angle; ``ViewAngleZ``, the
    tilt of the blob from the vertical, is 90 minus its vertical viewing angle
    (0 for limb sounders, as ``oif_mergedlimb.m`` 197). As the track generator
    (``oif_mergedlimb.m`` 238-246), measurements with latitude outside [-90, 90],
    longitude outside [-180, 180] (longitudes are first wrapped to
    [-180, 180], as MATLAB's loaders return them) or pressure outside
    [1e-5, 1200] hPa, and plan measurements that are not ``valid``, are NaN in
    every field. Recon: ``x`` the 1-based profile, ``z`` the 1-based level."""
    def flat(name):
        return np.asarray(plan[name].transpose("profile", "level").values).reshape(-1)

    valid = flat("valid").astype(bool)
    lat = flat("latitude").astype(np.float64)
    lon = wrap_to_180(flat("longitude").astype(np.float64))
    pressure = flat("pressure").astype(np.float64)
    with np.errstate(invalid="ignore"):
        bad = ~valid | (lat < -90) | (lat > 90) | (lon < -180) | (lon > 180) \
            | (pressure < 1e-5) | (pressure > 1200)
    track = {"Lat": lat, "Lon": lon, "Prs": pressure,
             "ViewAngleH": flat("horizontal_viewing_angle").astype(np.float64),
             # limb: MATLAB's tilt is 90 - beta (nadir sounders not implemented)
             "ViewAngleZ": 90.0 - flat("vertical_viewing_angle").astype(np.float64)}
    for name in track:
        track[name] = np.where(bad, np.nan, track[name]).astype(track_dtype)
    track["Time"] = np.where(bad, np.nan, datetime_to_datenum(
        flat("time").astype("datetime64[us]"))).astype(np.float64)
    wdt = np.dtype(weight_dtype)
    weight = {}
    for out_name, name in (("X", "sigma_x"), ("Y", "sigma_y"),
                           ("Z", "sigma_z")):
        fwhm = flat(name).astype(np.float64) * FWHM_PER_SIGMA
        rule = weight_rule
        if isinstance(weight_rule, dict):
            rule = weight_rule.get(out_name)
        if rule == "single":
            # single(ones).*FWHM./2.355: a single divided by a double scalar is
            # computed in double and rounded once to single
            sigma = arith(np.divide, fwhm.astype(np.float32), sigma_divisor)
        elif rule == "double":
            sigma = fwhm / sigma_divisor
        else:
            raise ValueError(f"weight_rule is {weight_rule!r}; use 'single' or "
                             "'double', or a dict of them for 'X', 'Y' and 'Z'.")
        weight[out_name] = np.where(bad, np.nan, sigma).astype(wdt)
    weight["Format"] = np.array(["gaussian"] * bad.size)
    n_profile, n_level = (plan.sizes["profile"], plan.sizes["level"])
    profile, level = np.meshgrid(np.arange(1, n_profile + 1),
                                 np.arange(1, n_level + 1), indexing="ij")
    recon = {"x": profile.reshape(-1).astype(np.float32),
             "z": level.reshape(-1).astype(np.float32)}
    return track, weight, recon


# supporting functions


def _load_mat(path):
    from scipy.io import loadmat

    try:
        # mat_dtype: give arrays the class they have in MATLAB (the file may store a
        # single or double that holds whole numbers as uint8 or int16)
        return loadmat(str(path), simplify_cells=True, mat_dtype=True)
    except NotImplementedError:  # MAT-file version 7.3 (HDF5)
        from atmosgw.curate.readers import read_mat

        return read_mat(path)


def _fields(struct):
    """A MATLAB struct (dict, structured array or mat_struct) as a dict of
    arrays; strings and cell arrays of strings become arrays of str."""
    if hasattr(struct, "_fieldnames"):
        struct = {k: getattr(struct, k) for k in struct._fieldnames}
    elif isinstance(struct, np.ndarray) and struct.dtype.names:
        struct = {k: struct[k].reshape(-1)[0] for k in struct.dtype.names}
    out = {}
    for key, value in dict(struct).items():
        if key.startswith("__"):
            continue
        array = np.atleast_1d(np.asarray(value))
        if array.dtype == object and all(isinstance(v, str) for v in array.reshape(-1)):
            array = array.astype(str)
        out[key] = array
    return out


def _flatten_if_points(value, n):
    if value.dtype.kind in "fiub" and value.size == n:
        return value.reshape(-1, order="F")
    return value


def _float_axis(a):
    a = np.asarray(a).reshape(-1)
    return a if np.issubdtype(a.dtype, np.floating) else a.astype(np.float64)


def _less(a, b):
    """a < b as MATLAB compares: exactly (a single is widened to double)."""
    with np.errstate(invalid="ignore"):
        return bool(np.float64(a) < np.float64(b))


def _ten_to(x):
    """10.^x in the class of x. A single result is the double result rounded
    (MATLAB's single power is correctly rounded; NumPy's ``powf`` is not and
    differs by one unit in the last place for some arguments)."""
    x = np.asarray(x)
    cls = result_class(x)
    out = np.power(10.0, x.astype(np.float64)).astype(cls)
    return out[()] if out.ndim == 0 else out


def _round_1e4(x):
    """round(x * 10000) / 10000 as MATLAB: the product is rounded to the class of
    x (a single times a double scalar is a single, so above 838 hPa the scaled
    value is a whole number of units already), then rounded half away from
    zero, then divided by 10000 and rounded to the class."""
    scaled = arith(np.multiply, x, 10000.0).astype(np.float64)
    rounded = np.sign(scaled) * np.floor(np.abs(scaled) + 0.5)
    out = arith(np.divide, rounded.astype(result_class(x)), 10000.0)
    return out[()] if out.ndim == 0 else out


def _placement_dtype(placement_class):
    if placement_class is None:
        return None
    if placement_class == "double":
        return np.float64
    raise ValueError(f"placement_class is {placement_class!r}; use None or "
                     "'double'.")


def resolve_fine_spacing(fine_spacing):
    if isinstance(fine_spacing, str):
        if fine_spacing not in FINE_SPACINGS:
            raise ValueError(f"fine_spacing {fine_spacing!r} is not one of "
                             f"{', '.join(FINE_SPACINGS)}; give (km, km, decades).")
        return FINE_SPACINGS[fine_spacing]
    fine_spacing = tuple(fine_spacing)
    if len(fine_spacing) != 3 or not all(v > 0 for v in fine_spacing):
        raise ValueError("fine_spacing needs three positive numbers (along km, "
                         "across km, decades of pressure).")
    return fine_spacing
