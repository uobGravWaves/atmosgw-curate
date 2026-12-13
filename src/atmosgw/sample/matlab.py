"""MATLAB-matching mode: reproduce what the MATLAB sampler computes for a track.

Port of ``sampling_core_v3.m`` (set-up 204-358, 441; ``innercore`` 520-753),
``common/gaussian_blob.m``, ``instrument_settings.m`` and
``unified_reconstructor.m`` (Model-Sampling 9e2c32b; line numbers below are
in that commit), for comparison with MATLAB reference outputs, not speed: one
measurement at a time. ``sample_model(..., matlab_compat=True)`` runs it for a
plan and a ``GriddedField``. Steps, named after the MATLAB code:
``read_track``, ``prepare_model``/``model_from_field``, ``blob``, ``thin``,
``rotate_blob``, ``place_blob``, ``nearest_time_step``, ``interpolate``,
``combine``, ``sample_measurement`` (``innercore``), ``sample_track``,
``reconstruct``, ``plan_to_track``.

Quantities as MATLAB holds them: pressure log10(hPa); height the US Standard
Atmosphere altitude (``p2h``, ``h2p``, double); X and Y nodes by MATLAB's
colon from -BlobScale sigma (not symmetric about 0); vertical nodes even in
log10 p, step FineGrid(3), weighted by the Gaussian in height with no
Jacobian; weights the outer product of three densities, ranked, cut at
MinSignal (0.97) of the total and normalised; rotation, ``distdim``,
``reckon`` placement; nearest model step (first minimum); linear
interpolant in (lon, lat, log10 p), NaN outside or at any NaN corner; value
sum(T W)/sum(W) over numeric nodes; ``TSimple`` at the centre. Non-zero
``ViewAngleZ``, ``Weight.Z`` < 0 and non-gaussian weights raise
``NotImplementedError``; ``Weight.X``/``Y`` <= 0 ``ValueError``.

Classes follow MATLAB (``_compat``): the class passed in is the class used,
so read track files with classes intact. A single with a double in
``+ - * /`` is computed in double and rounded once to single; comparisons
are exact. ``placement_class="double"`` is a diagnostic, not MATLAB's.
Not bit-checked: a full run on a single-class track (verified function by
function only); the order of MATLAB's single ``sum`` (``combine`` may differ
in the last bits); the last element of a colon whose count is within
rounding of an integer; single ``exp``/``sin``/``cos``/``atan2``/``log10``
(one ulp in a few percent of values); a colon with double ends and a single
step; a NaN corner with zero weight in ``griddedInterpolant``.

MATLAB -> Python names: FineGrid ``fine_spacing``, BlobScale ``blob_scale``,
MinSignal ``min_signal``, MinPrs/MaxPrs ``min_prs``/``max_prs``,
IncludeNaNs ``include_nans``, Points ``kept`` (0-based).

>>> import numpy as np
>>> from atmosgw.sample.matlab import blob, thin
>>> x, y, p, w = blob(np.float32(1.0), np.float32(60.0), np.float32(8.0),
...                   np.float32(1.5), (10.0, 2.0, 1 / 80))
>>> kept, weights = thin(w)
>>> bool(abs(float(weights.sum()) - 1) < 1e-4)  # normalised by a sequential single sum
True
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
    """Track file (MAT v7, or v7.3 with the ``matlab`` extra) or mapping ->
    ``{"Track", "Weight", "Recon"}`` dicts of NumPy arrays with the file's
    classes; numeric ``Track`` and ``Weight`` arrays flattened column-major;
    ``Weight["Format"]`` str.
    """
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
    """The core's model set-up (286-358, 441): log10 pressure, levels within
    [min_prs, max_prs] (narrowed to the model, rounded to 1e-4 hPa), axes sorted
    ascending, a wrap-around longitude column if global, float32. ``t`` is
    [time, lon, lat, pressure]; longitudes used as given.

    Returns ``Lon``, ``Lat``, ``Prs`` (log10 hPa) float32; ``Time`` float64;
    ``T`` float32 [time, lon, lat, prs]; ``MinPrs``, ``MaxPrs`` (hPa). Needs
    about five times the size of ``t`` in memory while running.
    """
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
    """``prepare_model`` for a fixed-level ``GriddedField``: longitudes into
    [-180, 180], one step per model time (datenum 0 if none).
    """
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
    """``gaussian_blob.m``: (X, Y, Prs, W), each [nX, nY, nPrs] (flatten with
    ``order="F"``). sample_log10_prs: centre (log10 hPa); weight_x/y/z: sigmas
    (km); fine_spacing: (km, km, decades).

    vertical_measure: "log_pressure" (default, MATLAB: Gaussian in height at
    each node, no Jacobian; SQ2) or "height" (weight times |dz/d log10 p|, the
    quadrature in height; not MATLAB's, for checking SQ2).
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
    """The ranked cut (640-655): ``(kept, weights)``, kept the 0-based int64
    indices into ``w.ravel(order="F")`` of the highest weights whose cumulative
    |W| first reaches min_signal of the total, in rank order; weights their W
    normalised (NaNs omitted). A NaN in W keeps nothing, as MATLAB.
    """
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
    """Rotate blob-frame offsets (km) so +X points ``angle_h`` degrees clockwise
    from north (683-690), with MATLAB's fused ``R*A`` rounding; returns (east,
    north) km.
    """
    turn = arith(np.subtract, 90.0, angle_h)
    c, s = cosd(turn), sind(turn)
    x, y = np.asarray(x), np.asarray(y)
    east = fma(-s, y, arith(np.multiply, c, x))
    north = fma(c, y, arith(np.multiply, s, x))
    return east, north


def place_blob(lat0, lon0, east, north, *, placement_class=None):
    """Latitude and longitude (degrees) of nodes at (east, north) km from (lat0,
    lon0) (701-714). placement_class: None (MATLAB's rule) or "double".
    """
    dtype = _placement_dtype(placement_class)
    distance = km_to_deg(quadadd(east, north))
    cls = result_class(east, north)
    direction = wrap_to_180(-atan2d(north, east) + cls.type(90))
    return reckon(lat0, lon0, distance, direction, dtype=dtype)


def nearest_time_step(model_time, time):
    """0-based index of the model time nearest ``time`` (datenum); first on ties."""
    return int(np.argmin(np.abs(time - np.asarray(model_time, dtype=np.float64))))


def interpolate(model, step, lon, lat, log_prs):
    """The model's ``griddedInterpolant`` (linear) at the points, in float32: NaN
    outside the grid (edges inclusive) or where any corner is NaN. step: 0-based.
    """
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
    """``TSample`` (735-741): ``(value, valid_weight)`` over nodes where T and W
    are numbers (with include_nans); NaN if none. Classes as MATLAB; sums in
    NumPy's order (MATLAB's single order unknown).
    """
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
    """``innercore`` for one measurement (569-751). log_prs: log10 hPa; time:
    datenum; model: from ``prepare_model``. Returns ``status``, ``T``,
    ``TSimple``, ``time_step``, ``valid_weight``, ``n_nodes`` and, with
    keep_nodes, ``nodes`` (see ``sample_track``; keep_full_weights adds
    ``Wfull``). vertical_measure: see ``blob``.
    """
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
    """Sample ``model`` along a track as MATLAB does.

    track, weight, recon: dicts from ``read_track`` (or its whole result as
    track). fine_spacing: (km, km, decades) or a key of ``FINE_SPACINGS``.
    indices: 0-based flat positions to compute (others NaN). vertical_measure:
    see ``blob``.

    Returns ``T``, ``TSimple`` (flat, track order), ``status`` (int8: 0 sampled,
    1 not computed, 2 NaN input, 3/4 centre above/below the pressure range),
    ``time_step`` (0-based, -1 none), ``valid_weight``, ``n_nodes``,
    ``elapsed_seconds``; with recon, ``reconstructed`` ([levels x profiles],
    float32 except ``Time``). keep_nodes adds per measurement ``nodes``: ``X``,
    ``Y`` (km), ``Prs`` (log10 hPa), ``W``, ``kept``, ``points`` (1-based),
    ``Lat``, ``Lon``, ``Tnodes`` (and ``Wfull`` with keep_full_weights); more
    than ``MAX_KEPT_VALUES`` (2e7) stored values raises ValueError.
    """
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
    """``unified_reconstructor.m``: the results and every ``Track`` variable with
    as many points as ``Recon``, reshaped to [levels x profiles]. ``ViewAngleH``,
    ``ViewAngleZ`` dropped; save_singles makes per-point float64 arrays except
    ``Time`` float32 (scalar ``PatternDay`` stays float64, as the fixture's
    MATLAB output).
    """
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
    """``unified_reconstructor.m`` 36-48: ``(order, shape)``: 0-based flat indices
    and shape; Recon fields in descending name order, rows sorted by the last
    dimension first (stable ``sortrows``).
    """
    names = sorted((k for k in recon if k != "PatternDay"), reverse=True)
    if not names:
        raise ValueError("Recon has no dimension fields.")
    columns = [np.asarray(recon[k]).reshape(-1) for k in names]
    shape = tuple(int(np.nanmax(c)) for c in columns)
    order = np.lexsort(columns)  # last column is the primary key
    return order, shape


def plan_to_track(plan, *, track_dtype=np.float64, weight_dtype=np.float64,
                  weight_rule="single"):
    """A sampling plan as the MATLAB track: ``(track, weight, recon)`` flat dicts
    (levels fastest), as ``read_track`` returns.

    Values in ``track_dtype`` except ``Time`` (datenum, float64). Weights are
    sigma = FWHM / 2.355 in ``weight_dtype``; weight_rule ("single", default, or
    "double"; or a dict for "X", "Y", "Z") picks the generator's rounding: a
    single number width is ``single(ones).*FWHM./2.355`` (single), a table
    width ``interp1(...)./2.355`` (double; e.g. MLS across-track and vertical).
    ``ViewAngleZ`` = 90 - vertical viewing angle. As ``oif_mergedlimb.m``
    238-246, measurements outside [-90, 90] latitude, [-180, 180] longitude
    (after wrapping), [1e-5, 1200] hPa, or not ``valid``, are NaN. Recon ``x``:
    1-based profile, ``z``: level.
    """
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
            sigma = arith(np.divide, fwhm.astype(np.float32), _SIGMA_DIVISOR)
        elif rule == "double":
            sigma = fwhm / _SIGMA_DIVISOR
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
    """10.^x in the class of x; single results rounded from double (MATLAB's
    single power is correctly rounded, NumPy's powf is not).
    """
    x = np.asarray(x)
    cls = result_class(x)
    out = np.power(10.0, x.astype(np.float64)).astype(cls)
    return out[()] if out.ndim == 0 else out


def _round_1e4(x):
    """round(x * 10000) / 10000 as MATLAB: product rounded to x's class, rounded
    half away from zero, divided and rounded to the class.
    """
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
