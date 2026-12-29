"""The swath routes of ``analyse_waves`` (analysis/waves.py): ``swath_3d``,
``swath_2dp1`` and ``swath_2d``. Ported from the group's ``gwanalyse_airs_3d.m``
and ``nph_2dst_plus1.m`` (``nph_finddomfreqs`` replaced by ndst's
``guided_fourier_scales``).
"""

import json
import os
import warnings
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import PackageNotFoundError, version
from time import perf_counter

import numpy as np
import scipy.fft
import xarray as xr
from ndst import guided_fourier_scales, ndst, nph_hilbertmask
from ndst._core import _zero_scale_window, fft_scale_vector, hermitian_fftn

from atmosgw.curate import __version__
from atmosgw.curate.analysis._waves_common import (
    _BIT,
    _BOOST_COMMENT,
    _HILBERT_NAME,
    CLEAN_SWATH,
    FLAG_BITS,
    FLAG_DTYPE,
    _amplitude_attrs,
    _ndst_commit,
    _positive,
    _ratio,
    _spacing_spread,
    record_json,
)
from atmosgw.curate.analysis.detrend import (
    REGULAR_GRID_TOLERANCE,
    _noop,
    _progress,
)
from atmosgw.curate.data import states

# swath_3d, swath_2d: scales transformed in batches at the same time (_batched_ndst)
BATCHES_MAX = ((50000, 8), (10000, 4), (0, 1))  # (points from, batches), as timed
BATCH_MEMORY = 2e9  # bytes, all batches together
BATCH_BYTES_PER_POINT = 150  # peak of one ndst call (122 measured)
# a segment longer than this shares its n_scales (per 1000) between too many waves;
# about 4 AIRS or IASI granules, a judgement
LONG_SEGMENT_KM = 10000.0
# the 2D+1 vertical average keeps levels whose Gaussian weight exceeds
# link_weight_min, and takes the FWHM as 2.355 standard deviations
# (nph_2dst_plus1.m lines 158, 258)
LINK_WEIGHT_MIN = CLEAN_SWATH["link_weight_min"]
FWHM_PER_SIGMA = 2.355
VERBOSE_LEVELS_MAX_SEGMENTS = 5  # verbose: progress over levels up to this many

# swath presets: input, transforms, output
#
# Axis order. MATLAB's AIRS arrays are XT x AT x Z = (cross_track, along_track,
# level); the Dataset's are (along_track, cross_track, level). The transforms
# below run on arrays in MATLAB's order, so that ndst's first axis is the
# cross-track one: F1 is the cross-track, F2 the along-track and F3 the vertical
# frequency, and the column-major tie rules of ndst (which member of a conjugate
# pair is kept, which of two equal peaks comes first) are those of MATLAB.
# Per-dimension options and results are converted at the edges: DS_TO_M turns a
# Dataset-order triple into MATLAB's order, and back (it is its own inverse).

DS_TO_M = (1, 0, 2)
SWATH_DIMS = ("along_track", "cross_track", "level")
SWATH_PASS_THROUGH = ("latitude", "longitude", "time", "altitude", "distance_along",
                      "distance_cross", "segment", "granule", "granule_day")
_SWATH_OUTPUTS = {
    "swath_3d": ("amplitude_voice", "wavenumber_along_track",
                 "wavenumber_cross_track", "wavenumber_level", "phase"),
    "swath_2dp1": ("amplitude_voice", "amplitude_voice_a", "amplitude_voice_b",
                   "amplitude_covarying", "wavenumber_along_track",
                   "wavenumber_cross_track", "wavenumber_level",
                   "phase_difference"),
    "swath_2d": ("amplitude_voice", "wavenumber_along_track",
                 "wavenumber_cross_track", "phase"),
}
_P_AT_SEA_LEVEL = ((1013.25, 0), (226.3210, 11), (54.7489, 20), (8.6802, 32),
                   (1.1091, 47), (0.6694, 51), (0.0396, 71))  # hPa, km


def _analyse_swath(ds, preset, var, set_name, opt, faithful, say=_noop, start=0.0):
    """The swath presets: each along-track segment is transformed on its own."""
    if var is None:  # (2-D swaths: brightness temperature unless renamed)
        var = ("brightness_temperature" if "temperature_perturbation" not in ds
               and "brightness_temperature_perturbation" in ds else "temperature")
    original, stand_in = ds, None
    if preset == "swath_2d":
        ds, stand_in = _two_d_as_levels(ds, var)
    data = _prepare_swath(ds, var, preset, opt.get("link", "level"))
    n_a, n_c, n_l = data["tp"].shape
    shape = (n_a, n_c, n_l)
    say(f"--> Analysing waves: {preset} on {var}, {n_a} along x {n_c} cross x {n_l} "
        f"levels in {len(data['runs'])} segments, option set {set_name}, "
        f"boost {opt['boost']}")
    rows = max((a1 - a0 for a0, a1 in data["runs"]), default=0)
    if rows * data["spacing"][0] > LONG_SEGMENT_KM * max(1, opt["n_scales"] / 1000):
        warnings.warn(f"{preset}: {rows} rows are being analysed in one pass with only "
                      f"{opt['n_scales']} scales, so many waves may be missed. "
                      "Consider looping over granules.", stacklevel=3)
    weights, scaling = _height_weights(data["altitude"], opt)
    names = list(_SWATH_OUTPUTS[preset])
    if opt["boost"]:
        names.insert(1, "amplitude_boosted")
    names.append("amplitude_hilbert")
    out = {n: np.full(shape, np.nan) for n in names}
    flag = np.zeros(shape, dtype=FLAG_DTYPE)
    flag[data["missing"]] |= _BIT["input_missing_or_filled"]
    flag_only = np.zeros(shape, bool)  # no_peak flag without NaN (own amplitude 0/NaN)
    segments = []
    began = perf_counter()
    # (progress over levels inside a segment only when there are few segments)
    say_levels = say if len(data["runs"]) <= VERBOSE_LEVELS_MAX_SEGMENTS else _noop
    for done, (a0, a1) in enumerate(data["runs"], start=1):
        part = None
        own = dict(data, spacing=np.array([data["run_along"][done - 1],
                                           *data["spacing"][1:]]),
                   rows=slice(a0, a1))
        if a1 - a0 >= opt["min_segment_rows"]:
            part = _swath_segment(preset, data["tp"][a0:a1], own, weights, opt,
                                  faithful, say_levels)
        if part is None:
            flag[a0:a1] |= _BIT["not_analysed"]
            segments.append({"rows": [a0 + 1, a1], "analysed": False})
            _progress(say, "segments", done, len(data["runs"]), began)
            continue
        for key, values in part["out"].items():
            out[key][a0:a1] = values
        flag[a0:a1][part["no_peak"]] |= _BIT["no_peak"]
        flag_only[a0:a1] |= part["flag_only"]
        flag[a0:a1][part["skipped"]] |= _BIT["not_analysed"]
        if part["unlinked"] is not None:  # (link other than level: no pair left)
            flag[a0:a1][part["unlinked"]] |= _BIT["too_few_linked_levels"]
        segments.append({"rows": [a0 + 1, a1], "analysed": True,
                         "scales": part["n_scales"],
                         "along_track_spacing_km": float(own["spacing"][0])})
        _progress(say, "segments", done, len(data["runs"]), began)
    for key in out:  # NaN only where nothing could be computed
        if key not in ("amplitude_voice", "amplitude_boosted", "amplitude_voice_a",
                       "amplitude_voice_b", "amplitude_covarying",
                       "amplitude_hilbert"):
            out[key][(flag & (_BIT["no_peak"] | _BIT["not_analysed"])) > 0] = np.nan
    if opt["boost"]:
        out["boost_factor"] = _ratio(out["amplitude_boosted"], out["amplitude_voice"])
    flag[flag_only] |= _BIT["no_peak"]  # flagged after the NaNs: those values are kept
    out["wave_flag"] = flag
    result = _assemble_swath(ds, var, preset, set_name, opt, scaling, data, out,
                             segments)
    if stand_in is not None:
        result = _levels_back(result, original, stand_in)
    say(f"--> Wave analysis done in {perf_counter() - start:.1f} s")
    return result


def _two_d_as_levels(ds, var):
    """swath_2d on a 2-D field (no level: brightness temperature): the field,
    and its flag, as one level, or each channel as a level. (ds, None) for a
    3-D swath; else (a copy with those two as [along x cross x level], what
    stood in for level: None or "channel")."""
    name = f"{var}_perturbation"
    if name not in ds or "level" in ds[name].dims:
        return ds, None
    dims = set(ds[name].dims)
    if dims == {"along_track", "cross_track"}:
        stand_in = "single"
    elif dims == {"along_track", "cross_track", "channel"}:
        stand_in = "channel"
    else:
        return ds, None  # (refused in _prepare_swath)
    work = ds.copy()
    for key in (name, f"{name}_flag"):
        if key not in ds:
            continue
        da = ds[key]
        if stand_in == "single":
            values = da.transpose("along_track", "cross_track").values[..., None]
        else:
            values = da.transpose("along_track", "cross_track", "channel").values
        work[key] = xr.DataArray(values, dims=SWATH_DIMS, attrs=dict(da.attrs))
    return work, stand_in


def _levels_back(result, ds, stand_in):
    """Undo _two_d_as_levels on the wave record; label it preliminary."""
    if stand_in == "single":
        result = result.isel(level=0, drop=True)
    else:
        result = result.rename({"level": "channel"})
        for key in ("channel_wavenumber", "channel_name"):
            if key in ds and ds[key].dims == ("channel",):
                result[key] = (("channel",), ds[key].values, dict(ds[key].attrs))
        if "channel" in ds.coords:
            result = result.assign_coords(channel=ds["channel"])
    record = json.loads(result.attrs["analysis"])
    record["spacing_km"] = record["spacing_km"][:2]
    record["spacing_order"] = record["spacing_order"][:2]
    record["two_d_input"] = ("one level" if stand_in == "single"
                             else "each channel alone")
    result.attrs["analysis"] = json.dumps(record)
    result.attrs["status"] = ("PRELIMINARY: swath_2d on a 2-D field (no level, "
                              "e.g. brightness temperature), each "
                              + ("channel" if stand_in == "channel" else "field")
                              + " alone; amplitudes are of that field (no Ep or "
                              "flux); interfaces may change")
    return result


def _prepare_swath(ds, var, preset, link="level"):
    """Check the Dataset; return tp [along x cross x level] (float64, 0 where
    NaN), missing (NaN or filled), no_value (NaN), spacing [along, cross, level]
    (km; level NaN for swath_2d), altitude and the along_track slices of the
    segments.
    """
    if ds.attrs.get("format") != "swath":
        raise ValueError("analyse_waves needs a nadir 'swath' Dataset from "
                         "load_nadir_sounders, grid_nadir_sounders and detrend.")
    name = f"{var}_perturbation"
    if name not in ds:
        raise ValueError(f"missing {name}: run analysis.detrend first.")
    if set(ds[name].dims) != set(SWATH_DIMS):
        raise ValueError(f"{name} has dimensions {ds[name].dims}; a 3-D swath "
                         f"{SWATH_DIMS} is needed" + (
                             "" if preset == "swath_2d" else
                             " (swath_2d also takes a 2-D field, with or "
                             "without a channel dimension)") + ".")
    pert = np.asarray(ds[name].transpose(*SWATH_DIMS).values, dtype=np.float64)
    n_a, n_c, n_l = pert.shape
    n_l_min = {"swath_3d": 2, "swath_2dp1": 3 if link == "level" else 2,
               "swath_2d": 1}[preset]
    if n_c < 2 or n_l < n_l_min:
        raise ValueError(f"{preset} needs at least 2 cross-track points and "
                         f"{n_l_min} levels; this has {n_c} and {n_l}.")
    dims = SWATH_DIMS
    check = ("along_track", "cross_track") + (
        () if preset == "swath_2d" else ("level",))
    for dim in check:  # regular spacing along every dimension used
        spread, source = _spacing_spread(ds, dims, dim)
        if spread is None:
            need = {"along_track": "distance_along", "cross_track": "distance_cross",
                    "level": "altitude"}[dim]
            raise ValueError(f"analyse_waves needs the spacing along {dim!r} "
                             f"({need} on a regular grid) and cannot find it: "
                             "grid the swath with grid_nadir_sounders before "
                             "detrend.")
        if np.isfinite(spread) and not abs(spread) < REGULAR_GRID_TOLERANCE:
            raise ValueError(
                f"analyse_waves needs evenly spaced data, but the spacing of "
                f"{source} (along {dim}) varies by {100 * abs(spread):.2g} % "
                f"(std / mean of the steps; regular: below "
                f"{100 * REGULAR_GRID_TOLERANCE:g} %). Grid the swath with "
                "grid_nadir_sounders before detrend; nothing is regridded or "
                "filled here.")

    # segments: runs of equal values of `segment` (one run if there is none)
    if "segment" in ds and ds["segment"].dims == ("along_track",):
        seg = np.asarray(ds["segment"].values)
        edges = np.flatnonzero(seg[1:] != seg[:-1]) + 1
    else:
        seg, edges = None, np.array([], dtype=int)
    runs = list(zip([0, *edges.tolist()], [*edges.tolist(), n_a])) if n_a else []

    # spacing: mean step (within a segment along track), as MATLAB's mean; reported,
    # while each segment is transformed with its own step (run_along)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # (mean of no steps)
        along = np.diff(np.asarray(ds["distance_along"].values, dtype=np.float64))
        if seg is not None:
            along = along[seg[1:] == seg[:-1]]
        dx_along = np.mean(along) if along.size else np.nan
        # each segment (granule) is transformed with its own along-track step
        steps = np.diff(np.asarray(ds["distance_along"].values, dtype=np.float64))
        run_along = [float(np.mean(steps[a0:a1 - 1])) if a1 - a0 > 1 else np.nan
                     for a0, a1 in runs]
        dx_cross = np.mean(np.diff(np.asarray(ds["distance_cross"].values,
                                              dtype=np.float64)))
        altitude = None
        dz = np.nan
        if "level" in check:
            if "altitude" not in ds or ds["altitude"].dims != ("level",):
                raise ValueError("altitude must be one height per level "
                                 "(dimension 'level') in a regular swath.")
            altitude = np.asarray(ds["altitude"].values, dtype=np.float64)
            dz = np.mean(np.diff(altitude))
    for label, value in (("along-track", dx_along), ("cross-track", dx_cross),
                         ("level", dz)):
        if np.isfinite(value) and value <= 0:
            raise ValueError(f"the {label} spacing is not positive: the "
                             f"{label} coordinate is in descending order; "
                             "reverse that dimension first.")

    # (as _prepare: 0 in the transform only where there is no value; filled
    # values enter it and are flagged)
    no_value = ~np.isfinite(pert)
    missing = no_value.copy()
    flag_name = f"{name}_flag"
    if flag_name in ds:
        flag = np.asarray(ds[flag_name].transpose(*SWATH_DIMS).values)
        missing |= states.has_state(flag, "filled")
    return {"tp": np.where(no_value, 0.0, pert), "missing": missing,
            "no_value": no_value, "spacing": np.array([dx_along, dx_cross, dz]),
            "altitude": altitude, "runs": runs, "run_along": run_along}


def _per_dimension(value, name):
    """An option given once or per dimension, as a Dataset-order array of 3."""
    if value is None:
        return None
    arr = np.asarray(value, dtype=np.float64).ravel()
    if arr.size == 1:
        arr = np.repeat(arr, 3)
    if arr.size != 3:
        raise ValueError(f"{name} must be one number or three (along_track, "
                         "cross_track, level).")
    return arr


def _piecewise_scale_height(altitude):
    """H (km) at altitude (km), as gwanalyse_airs_3d.m (constant above 71 km)."""
    p, z = zip(*_P_AT_SEA_LEVEL)
    heights = [-(z[i + 1] - z[i]) / np.log(p[i + 1] / p[i]) for i in range(6)]
    heights.append(heights[5])
    return heights[sum(altitude > zi for zi in z[1:])]


def _height_weights(altitude, opt):
    """(weights per level, description)."""
    scaling = opt["height_scaling"]
    if scaling is None or scaling is False or altitude is None:
        return np.ones(0), {"mode": "off"}  # (no weights: the input is untouched)
    if scaling is True:
        raise ValueError("height_scaling is None, 'piecewise', a scale height in "
                         "km or an array of weights per level.")
    if isinstance(scaling, str):
        if scaling != "piecewise":
            raise ValueError(f"height_scaling {scaling!r}: use 'piecewise', a "
                             "scale height in km or an array.")
        reference = float(opt["height_reference_km"])
        scale_height = _piecewise_scale_height(reference)
    elif np.ndim(scaling) == 0:
        reference = float(opt["height_reference_km"])
        scale_height = float(scaling)
        if not scale_height > 0:
            raise ValueError("height_scaling: the scale height must be positive.")
    else:
        weights = np.asarray(scaling, dtype=np.float64).ravel()
        if weights.size != altitude.size or not (np.isfinite(weights).all()
                                                 and (weights > 0).all()):
            raise ValueError(f"height_scaling: {altitude.size} positive weights "
                             "are needed, one per level.")
        return weights, {"mode": "weights", "weights": weights.tolist()}
    weights = np.exp(-(altitude - reference) / (2 * scale_height))
    return weights, {"mode": "scale_height", "scale_height_km": scale_height,
                     "reference_km": reference,
                     "scale_height_from": "piecewise" if isinstance(scaling, str)
                     else "given"}


def _swath_segment(preset, tp, data, weights, opt, faithful, say=_noop):
    """One segment, tp [rows x cross x level]. None if nothing can be analysed;
    else a dict: out, no_peak, skipped, n_scales.
    """
    spacing = data["spacing"][list(DS_TO_M)]  # [cross, along, level]
    c = _per_dimension(opt["c"], "c")[list(DS_TO_M)]
    lo = _per_dimension(opt["min_wavelength_km"], "min_wavelength_km")
    hi = _per_dimension(opt["max_wavelength_km"], "max_wavelength_km")
    lo = None if lo is None else lo[list(DS_TO_M)]
    hi = None if hi is None else hi[list(DS_TO_M)]
    x = np.ascontiguousarray(np.transpose(tp, DS_TO_M))  # [cross x along x level]
    if weights.size:
        x = x * weights
    if not np.isfinite(spacing[:2 if preset == "swath_2d" else 3]).all():
        return None
    if preset == "swath_3d":
        res = _swath_3d(x, spacing, c, lo, hi, weights, opt, faithful)
    elif preset == "swath_2dp1" and opt["link"] != "level":
        absent = np.transpose(data["no_value"][data["rows"]], DS_TO_M)
        res = _swath_2dp1_steps(x, spacing, c, lo, hi, weights, opt, absent, say)
    elif preset == "swath_2dp1":
        res = _swath_2dp1(x, spacing, c, lo, hi, weights, opt, say)
    else:
        res = _swath_2d(x, spacing, c, lo, hi, opt, faithful, say)
    if res is None:
        return None
    back = {k: np.transpose(v, DS_TO_M) for k, v in res["out"].items()}
    return {"out": back, "no_peak": np.transpose(res["no_peak"], DS_TO_M),
            "flag_only": np.transpose(
                res.get("flag_only", np.zeros_like(res["no_peak"])), DS_TO_M),
            "skipped": np.transpose(res["skipped"], DS_TO_M),
            "unlinked": None if "unlinked" not in res else np.transpose(
                res["unlinked"], DS_TO_M),
            "n_scales": res["n_scales"]}


def _zero_mask(opt, n_dims):
    """ndst 'zeroscales' mask (horizontal dimensions first) or None."""
    if not opt.get("zero_horizontal_wavenumbers"):
        return None
    return [True, True] + [False] * (n_dims - 2)


def _zero_args(opt, n_dims):
    mask = _zero_mask(opt, n_dims)
    return [] if mask is None else ["zeroscales", mask]


def _guided(x, opt, spacing, lo, hi, mask=False):
    """ndst guided-mode scales for x (MATLAB axis order), strongest first, N x M.
    mask: the zero-scale mask (False: _zero_mask's)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # (fewer scales than asked)
        if mask is False:
            mask = _zero_mask(opt, x.ndim)
        extra = {} if mask is None else {"zero_scales": mask}
        scales, _ = guided_fourier_scales(x, opt["n_scales"], spacing, lo, hi,
                                          **extra)
    return scales


def _transforms(args, opt, faithful):
    """The transform unboosted and (with boost) boosted: (the one giving wavenumbers,
    phase and peaks, unboosted, boosted or None). Legacy uses the boosted one.
    """
    plain = _batched_ndst(*args, opt["n_batches"], _zero_args(opt, args[0].ndim))
    boosted = _boost(args[0], plain) if opt["boost"] else None
    return (boosted if faithful else plain), plain, boosted


def _batched_ndst(x, scales, spacing, c, n_batches, extra=()):
    """C, A and F1 ... FN of ndst(x, scales, spacing, c, "noboost"). The scales (not
    the data) are split into batches transformed at the same time; the largest voice
    over the batches is that of a single run. n_batches None: chosen here.
    """
    if n_batches is None:
        most = next(n for points, n in BATCHES_MAX if x.size >= points)
        n_batches = min(_n_cores(), most,
                        int(BATCH_MEMORY // (BATCH_BYTES_PER_POINT * x.size)))
    n_batches = max(1, min(int(n_batches), scales.shape[1]))
    keys = ["C", "A"] + [f"F{i + 1}" for i in range(x.ndim)]

    def run(part):
        st = ndst(x, part, spacing, c, "noboost", *extra)
        return {k: st[k] for k in keys + ["HA"]}

    if n_batches == 1:
        return run(scales)
    with ThreadPoolExecutor(n_batches) as pool:
        batches = list(pool.map(run, np.array_split(scales, n_batches, axis=1)))
    best = batches[0]
    for batch in batches[1:]:  # in order: the first of equal voices is kept, as ndst
        larger = batch["A"] > best["A"]
        for k in keys:
            best[k][larger] = batch[k][larger]
    # HA needs the largest window over all scales (each batch normalises its own)
    zero = None if not extra else np.asarray(extra[1], dtype=bool)
    best["HA"] = _hilbert_amplitude(x, _largest_window(x.shape, scales, c, zero))
    return best


def _largest_window(shape, scales, c, zero_dims=None):
    """ndst's largest Gaussian window over the scales (N x M; its gws before
    normalising), step for step as ndst (STEP 4 and 5 without the transforms)."""
    shape, c = np.asarray(shape), np.asarray(c, dtype=float)
    good = np.ones(scales.shape[1], dtype=bool)  # (ndst's 'vector' scale checks)
    for n in range(len(shape)):
        if zero_dims is None or not zero_dims[n]:
            good[scales[n, :] == 0] = False
    if zero_dims is not None:
        good &= np.any(scales[zero_dims, :] != 0, axis=0)
    scales = scales[:, good]
    windows = []
    for i in range(len(shape)):
        x = fft_scale_vector(shape[i]).astype(float)
        s = scales[i, :][:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            gvec_a = np.exp((-2 * np.pi**2) * (c[i] / s) ** 2 * (x - s) ** 2)
            gvec_b = np.exp((-2 * np.pi**2) * (c[i] / s) ** 2 * (x + s) ** 2)
        if zero_dims is not None and zero_dims[i]:
            zero = scales[i, :] == 0
            if np.any(zero):
                g = _zero_scale_window(scales[:, zero], zero_dims, shape, None, i,
                                       c[i])
                gvec_a[zero, :] = g
                gvec_b[zero, :] = g
        windows.append((gvec_a, gvec_b))
    largest = np.zeros(tuple(shape))
    for k in range(scales.shape[1]):
        a_part, b_part = windows[0][0][k, :], windows[0][1][k, :]
        for n in range(1, len(shape)):
            a_part = np.multiply.outer(a_part, windows[n][0][k, :])
            b_part = np.multiply.outer(b_part, windows[n][1][k, :])
        np.maximum(largest, a_part + b_part, out=largest)
    return largest


def _hilbert_amplitude(x, windows):
    """ndst's HA: abs of the Hilbert transform of x (mean removed) with its
    spectrum weighted by windows, the largest S-transform window over all scales
    (normalised, self-paired coefficients kept, as ndst)."""
    spec = hermitian_fftn(x - np.mean(x)).astype(np.complex64)
    mask = nph_hilbertmask(spec.shape)
    windows = windows / np.max(windows)
    windows[windows < 0] = 0
    windows[mask == 1] = 1
    return np.abs(scipy.fft.ifftn(spec * mask.astype(np.float32)
                                  * windows.astype(np.float32), workers=-1))


def _n_cores():
    """Cores this process may use."""
    if hasattr(os, "sched_getaffinity"):  # (Linux)
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def _boost(x, plain):
    """Hilbert boosting of an unboosted transform of x: the last step of ndst (after
    nph_ndst.m), repeated here because it needs the largest voice over all batches.
    Bit for bit ndst's own (tests/test_waves.py).
    """
    x = x - np.mean(x)
    h_in = scipy.fft.ifftn(hermitian_fftn(x) * nph_hilbertmask(x.shape), workers=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        # same mean amplitude as the Hilbert transform of x
        mean = np.nanmean(plain["A"].astype(np.float64)).astype(np.float32)
        voice = plain["C"] * np.float32(np.float32(np.nanmean(np.abs(h_in))) / mean)
        # covarying amplitude of the two
        covarying = np.sqrt(voice * np.conj(h_in).astype(np.complex64))
        voice = voice * (np.abs(covarying) / np.abs(voice))
    return {**plain, "C": voice, "A": np.abs(voice)}


def _amplitudes(plain, boosted, weights, faithful):
    """(unboosted, boosted or None, peak, other): amplitudes scaled back by the
    weights, the peak mask, and points where only the other amplitude is 0 or
    NaN (flagged, values kept).
    """
    amp = plain["A"].astype(np.float64)
    amp_boosted = None if boosted is None else boosted["A"].astype(np.float64)
    if weights.size:  # scaled back (A only, as MATLAB; phase is unchanged)
        amp = amp / weights
        amp_boosted = None if boosted is None else amp_boosted / weights
    own = amp_boosted if faithful else amp
    peak = _positive(own)
    other = ~_positive(amp)
    if amp_boosted is not None:
        other = other | ~_positive(amp_boosted)
    return amp, amp_boosted, peak, other & peak


def _swath_3d(x, spacing, c, lo, hi, weights, opt, faithful):
    """swath_3d: the dominant voice of the 3-D transform at every point."""
    scales = _guided(x, opt, spacing, lo, hi)
    if scales.shape[1] == 0:
        return None
    st, plain, boosted = _transforms((x, scales, spacing, c), opt, faithful)
    amp, amp_boosted, peak, flag_only = _amplitudes(plain, boosted, weights, faithful)
    out = {"amplitude_voice": amp}
    if boosted is not None:
        out["amplitude_boosted"] = amp_boosted
    hilbert = plain["HA"].astype(np.float64)
    out["amplitude_hilbert"] = hilbert / weights if weights.size else hilbert
    out.update(phase=np.angle(st["C"]).astype(np.float64),
               wavenumber_cross_track=st["F1"].astype(np.float64),
               wavenumber_along_track=st["F2"].astype(np.float64),
               wavenumber_level=st["F3"].astype(np.float64))
    for key in out:
        if not key.startswith("amplitude"):
            out[key] = np.where(peak, out[key], np.nan)
    return {"out": out, "no_peak": ~peak, "flag_only": flag_only,
            "skipped": np.zeros(x.shape, bool), "n_scales": int(scales.shape[1])}


def _swath_2d(x, spacing, c, lo, hi, opt, faithful, say=_noop):
    """swath_2d: the dominant voice of the 2-D transform of each level."""
    began = perf_counter()
    n_c, n_a, n_l = x.shape
    keys = ["amplitude_voice"] + (["amplitude_boosted"] if opt["boost"] else []) + [
        "amplitude_hilbert", "phase", "wavenumber_cross_track",
        "wavenumber_along_track"]
    out = {k: np.full(x.shape, np.nan) for k in keys}
    flag_only = np.zeros(x.shape, bool)
    no_peak = np.zeros(x.shape, bool)
    skipped = np.zeros(x.shape, bool)
    counts = []
    for z in range(n_l):
        lo2 = None if lo is None else lo[:2]
        hi2 = None if hi is None else hi[:2]
        scales = _guided(x[:, :, z], opt, spacing[:2], lo2, hi2)
        if scales.shape[1] == 0:
            skipped[:, :, z] = True
            _progress(say, "levels", z + 1, n_l, began)
            continue
        counts.append(int(scales.shape[1]))
        st, plain, boosted = _transforms((x[:, :, z], scales, spacing[:2], c[:2]),
                                         opt, faithful)
        amp, amp_boosted, peak, other = _amplitudes(plain, boosted, np.ones(0),
                                                    faithful)
        out["amplitude_voice"][:, :, z] = amp
        if boosted is not None:
            out["amplitude_boosted"][:, :, z] = amp_boosted
        out["amplitude_hilbert"][:, :, z] = plain["HA"]
        flag_only[:, :, z] = other
        for key, field in (("phase", None), ("wavenumber_cross_track", "F1"),
                           ("wavenumber_along_track", "F2")):
            values = (np.angle(st["C"]) if field is None else st[field])
            out[key][:, :, z] = np.where(peak, values, np.nan)
        no_peak[:, :, z] = ~peak
        _progress(say, "levels", z + 1, n_l, began)
    if not counts:
        return None
    return {"out": out, "no_peak": no_peak, "flag_only": flag_only,
            "skipped": skipped, "n_scales": [min(counts), max(counts)]}


def _swath_2dp1(x, spacing, c, lo, hi, weights, opt, say=_noop):
    """swath_2dp1 (nph_2dst_plus1.m); see analyse_waves."""
    n_c, n_a, n_l = x.shape
    dz = spacing[2]
    scales = _pair_scales(_guided(x, opt, spacing, None, None),  # (as MATLAB)
                          (n_c, n_a), spacing, lo, hi)
    if scales.shape[1] == 0:
        return None
    n_s = scales.shape[1]

    # 2-D transforms of every level at those scales
    # (the spectra are the unboosted voices whether or not boosting is on; the
    # unboosted amplitude of the level is their largest abs, which is ndst's A
    # without boosting bit for bit, so no second transform is needed)
    spectra, own, hilbert = [], np.empty(x.shape), np.empty(x.shape)
    own_boosted = np.empty(x.shape) if opt["boost"] else None
    began = perf_counter()
    for z in range(n_l):
        st = ndst(x[:, :, z], scales[:2], spacing[:2], c[:2], "full",
                  *([] if opt["boost"] else ["noboost"]), *_zero_args(opt, 2))
        spectra.append(st["ST"])  # complex64 [cross x along x scale]
        hilbert[:, :, z] = st["HA"]
        if opt["boost"]:
            own[:, :, z] = np.abs(st["ST"]).max(axis=-1)
            own_boosted[:, :, z] = st["A"]
        else:
            own[:, :, z] = st["A"]
        _progress(say, "levels transformed", z + 1, n_l, began)

    def partner(i):  # the levels (lower, upper) whose cospectrum belongs to i
        if i == 0:
            return 0, 2
        if i == n_l - 1:
            return n_l - 3, n_l - 1
        return i - 1, i + 1

    # vertical average of the cospectra: Gaussian in height, FWHM dz / c_level
    zstd = dz / c[2] / FWHM_PER_SIGMA
    names = ("amplitude_voice_a", "amplitude_voice_b", "amplitude_covarying",
             "wavenumber_cross_track", "wavenumber_along_track",
             "wavenumber_level", "phase_difference")
    out = {k: np.empty(x.shape) for k in names}
    has = np.zeros(x.shape, bool)
    zero_phase = np.zeros(x.shape, bool)  # phase difference exactly 0 (zero_phase_nan)
    index = np.arange(n_l)
    began = perf_counter()
    for z in range(n_l):
        w = np.exp(-(((index - z) * dz) / (np.sqrt(2) * zstd)) ** 2)
        used = np.flatnonzero(w > float(opt["link_weight_min"]))
        w = w[used] / np.sum(w[used])
        average = np.zeros((n_c, n_a, n_s), dtype=np.complex64)  # (single, as MATLAB)
        for j, wj in zip(used, w):
            a, b = partner(int(j))
            average += float(wj) * (spectra[a] * np.conj(spectra[b]))
        peak = np.argmax(np.abs(average), axis=-1)
        at_peak = np.take_along_axis(average, peak[..., None], -1)[..., 0]
        has[:, :, z] = np.abs(at_peak) > 0
        a, b = partner(z)  # the linked levels
        out["amplitude_voice_a"][:, :, z] = np.abs(
            np.take_along_axis(spectra[a], peak[..., None], -1)[..., 0])
        out["amplitude_voice_b"][:, :, z] = np.abs(
            np.take_along_axis(spectra[b], peak[..., None], -1)[..., 0])
        out["amplitude_covarying"][:, :, z] = np.sqrt(np.abs(at_peak))
        k_cross = scales[0][peak] / (n_c * spacing[0])
        k_along = scales[1][peak] / (n_a * spacing[1])
        # phase of the upper level minus the lower (the cospectrum is
        # lower x conj(upper)); over 2 dz, both for the ends and the middle
        dphi = np.angle(np.conj(at_peak)).astype(np.float64)
        k_phase = dphi / (2 * np.pi * 2 * dz)
        if opt["zero_phase_nan"]:  # nph_2dst_plus1.m line 341
            zero_phase[:, :, z] = has[:, :, z] & (dphi == 0)
            dphi, k_phase = _zero_phase_to_nan(dphi, k_phase)
        out["phase_difference"][:, :, z] = dphi
        if opt["vertical_sign"] == "fft":  # nph_2dst_plus1.m lines 368-370
            out["wavenumber_level"][:, :, z] = np.sign(scales[2][peak]) * np.abs(
                k_phase)
        else:
            # a 2-D voice keeps the half of the spectrum with a positive
            # along-track component, or a positive cross-track one where the
            # along-track one is 0 (ndst's mask: the lower column-major index
            # of each conjugate pair), so for a scale in the other half its
            # phase runs as the opposite horizontal wavevector: report that
            # one, so that the three signs are those of one plane wave
            turned = np.where((k_along < 0) | ((k_along == 0) & (k_cross < 0)),
                              -1.0, 1.0)
            k_cross, k_along = turned * k_cross, turned * k_along
            out["wavenumber_level"][:, :, z] = k_phase
        out["wavenumber_cross_track"][:, :, z] = k_cross
        out["wavenumber_along_track"][:, :, z] = k_along
        if opt["amplitude_at_peak"]:
            # the level's own voice at the chosen wavevector, so that energy and
            # flux pair one wave's amplitude with its own wavevector (as
            # grid_3dp1); MATLAB takes the strongest voice of the level, which can
            # be another wave. Boosting as ndst's, on this voice, normalised by
            # the level's strongest-voice mean as ndst does.
            chosen = np.take_along_axis(spectra[z], peak[..., None], -1)[..., 0]
            if opt["boost"]:
                own_boosted[:, :, z] = _boost(
                    x[:, :, z], {"C": chosen, "A": own[:, :, z]})["A"]
            own[:, :, z] = np.abs(chosen)
        _progress(say, "levels linked", z + 1, n_l, began)
    if weights.size:  # own amplitude scaled back by its own level's weight, before
        own = own / weights  # any copy: a copied value keeps its source's scaling
        hilbert = hilbert / weights
        if opt["boost"]:
            own_boosted = own_boosted / weights
    if opt["copy_top_level"]:  # MATLAB copies every field but Ph from the level below
        # (the linked levels of the top level are those of the level below, so
        # the scaling of a_, b_ and covarying below stays right after the copy)
        for key in out:
            if key != "phase_difference":
                out[key][:, :, -1] = out[key][:, :, -2]
        own[:, :, -1] = own[:, :, -2]
        hilbert[:, :, -1] = hilbert[:, :, -2]
        if opt["boost"]:
            own_boosted[:, :, -1] = own_boosted[:, :, -2]
        has[:, :, -1] = has[:, :, -2]
        zero_phase[:, :, -1] |= zero_phase[:, :, -2]
    if weights.size:  # a, b, covarying: each by the weights of its linked levels
        w_a, w_b = weights[_linked(n_l, 0)], weights[_linked(n_l, 1)]
        out["amplitude_voice_a"] /= w_a
        out["amplitude_voice_b"] /= w_b
        out["amplitude_covarying"] /= np.sqrt(w_a * w_b)  # geometric mean of the two
    out["amplitude_voice"] = own
    # also flagged 16, with no value changed: the level's own amplitude (either) is
    # NaN or 0, or the exact-zero phase difference of zero_phase_nan
    flag_only = ~_positive(own) | zero_phase
    if opt["boost"]:
        out["amplitude_boosted"] = own_boosted
        flag_only = flag_only | ~_positive(own_boosted)
    out["amplitude_hilbert"] = hilbert
    flag_only &= has
    for key in out:
        if key not in ("amplitude_voice", "amplitude_boosted", "amplitude_hilbert"):
            out[key] = np.where(has, out[key], np.nan)
    return {"out": out, "no_peak": ~has, "flag_only": flag_only,
            "skipped": np.zeros(x.shape, bool),
            "n_scales": int(n_s)}


def _pair_scales(scales, sizes, spacing, lo, hi):
    """The 3-D scales reduced to one per pair of the first two (transformed)
    dimensions, strongest first, within the wavelength limits of those two."""
    # one scale per horizontal pair (the strongest first), in order of strength
    _, first = np.unique(scales[:2].T, axis=0, return_index=True)
    scales = scales[:, np.sort(first)]
    if lo is not None or hi is not None:  # horizontal wavelength limits only
        with np.errstate(divide="ignore"):
            wavelength = np.abs((spacing[:2] * np.array(sizes))[:, None]
                                / scales[:2])
        good = np.ones(scales.shape[1], bool)
        if lo is not None:
            good &= (wavelength >= lo[:2, None]).all(axis=0)
        if hi is not None:  # a zero scale (infinite wavelength) passes
            good &= ((wavelength <= hi[:2, None]) | (scales[:2] == 0)).all(axis=0)
        scales = scales[:, good]
    return scales


def _swath_2dp1_steps(x, spacing, c, lo, hi, weights, opt, absent, say=_noop):
    """swath_2dp1 with link "along_track" or "cross_track": as _swath_2dp1 with the
    linked dimension in place of the level, but linking adjacent steps (j, j + 1)
    as grid_3dp1. x, spacing, c, lo, hi, absent (NaN input) in MATLAB order
    (cross, along, level). Same outputs, plus unlinked (no pair left: too few
    linked steps)."""
    link = {"cross_track": 0, "along_track": 1}[opt["link"]]
    # work with the linked dimension last: swapping it with the level puts the
    # transformed pair in ndst's MATLAB order (the level first for cross_track),
    # so the data with two axes exchanged give the default's transform exactly
    perm = [0, 1, 2]
    perm[link], perm[2] = 2, link
    xp = np.ascontiguousarray(np.transpose(x, perm))
    sp, cp = spacing[perm], c[perm]
    lo = None if lo is None else lo[perm]
    hi = None if hi is None else hi[perm]
    n0, n1, n = xp.shape
    # zero scales: the horizontal dimensions are one group, as for the default
    mask = _zero_mask(opt, 3)
    scales = _pair_scales(_guided(xp, opt, sp, None, None, None if mask is None
                                  else np.asarray(mask)[perm].tolist()),
                          (n0, n1), sp, lo, hi)
    if scales.shape[1] == 0:
        return None

    # 2-D transforms of every step at those scales (as _swath_2dp1)
    spectra, own, hilbert = [], np.empty(xp.shape), np.empty(xp.shape)
    own_boosted = np.empty(xp.shape) if opt["boost"] else None
    began = perf_counter()
    for j in range(n):
        st = ndst(xp[:, :, j], scales[:2], sp[:2], cp[:2], "full",
                  *([] if opt["boost"] else ["noboost"]), *_zero_args(opt, 2))
        spectra.append(st["ST"])
        hilbert[:, :, j] = st["HA"]
        if opt["boost"]:
            own[:, :, j] = np.abs(st["ST"]).max(axis=-1)
            own_boosted[:, :, j] = st["A"]
        else:
            own[:, :, j] = st["A"]
        _progress(say, "steps transformed", j + 1, n, began)

    # weights of the pairs (j, j + 1) at each step: Gaussian around the step, FWHM
    # one step / c of the linked dimension, over the pair centres (as grid_3dp1);
    # pairs with a step without any value are dropped, the rest renormalised
    sigma = 1.0 / cp[2] / FWHM_PER_SIGMA  # (steps)
    w = np.exp(-((np.arange(n - 1)[None, :] + 0.5 - np.arange(n)[:, None])
                 / (np.sqrt(2) * sigma)) ** 2)
    w[w <= float(opt["link_weight_min"])] = 0.0
    if np.any(w.sum(axis=1) == 0):
        raise ValueError(f"link_weight_min removes every pair at some step along "
                         f"{opt['link']}: lower it, or lower c there.")
    gone = np.transpose(absent, perm).all(axis=(0, 1))
    w[:, gone[:-1] | gone[1:]] = 0.0
    total = w.sum(axis=1)
    linked = total > 0
    w = w / np.where(linked, total, 1.0)[:, None]
    # the pair reported as a, b: the heaviest, the later one on ties
    pair = np.where(linked, n - 2 - np.argmax(w[:, ::-1], axis=1),
                    np.minimum(np.arange(n), n - 2))

    names = ("amplitude_voice_a", "amplitude_voice_b", "amplitude_covarying",
             "k0", "k1", "k_link", "phase_difference")
    out = {k: np.empty(xp.shape) for k in names}
    has = np.zeros(xp.shape, bool)
    zero_phase = np.zeros(xp.shape, bool)
    began = perf_counter()
    for i in range(n):
        average = np.zeros((n0, n1, scales.shape[1]), dtype=np.complex64)
        for j in np.flatnonzero(w[i]):
            average += float(w[i, j]) * (spectra[j] * np.conj(spectra[j + 1]))
        peak = np.argmax(np.abs(average), axis=-1)
        at_peak = np.take_along_axis(average, peak[..., None], -1)[..., 0]
        has[:, :, i] = (np.abs(at_peak) > 0) & linked[i]
        for key, step in (("amplitude_voice_a", pair[i]),
                          ("amplitude_voice_b", pair[i] + 1)):
            out[key][:, :, i] = np.abs(
                np.take_along_axis(spectra[step], peak[..., None], -1)[..., 0])
        out["amplitude_covarying"][:, :, i] = np.sqrt(np.abs(at_peak))
        k0 = scales[0][peak] / (n0 * sp[0])
        k1 = scales[1][peak] / (n1 * sp[1])
        # phase of the later step minus the earlier, over one step
        dphi = np.angle(np.conj(at_peak)).astype(np.float64)
        k_link = dphi / (2 * np.pi * sp[2])
        if opt["zero_phase_nan"]:
            zero_phase[:, :, i] = has[:, :, i] & (dphi == 0)
            dphi, k_link = _zero_phase_to_nan(dphi, k_link)
        # the 2-D voice's half-spectrum (as _swath_2dp1): one plane wave
        turned = np.where((k1 < 0) | ((k1 == 0) & (k0 < 0)), -1.0, 1.0)
        out["k0"][:, :, i], out["k1"][:, :, i] = turned * k0, turned * k1
        out["k_link"][:, :, i] = k_link
        out["phase_difference"][:, :, i] = dphi
        if opt["amplitude_at_peak"]:  # (as _swath_2dp1)
            chosen = np.take_along_axis(spectra[i], peak[..., None], -1)[..., 0]
            if opt["boost"]:
                own_boosted[:, :, i] = _boost(
                    xp[:, :, i], {"C": chosen, "A": own[:, :, i]})["A"]
            own[:, :, i] = np.abs(chosen)
        _progress(say, "steps linked", i + 1, n, began)

    dims = ("wavenumber_cross_track", "wavenumber_along_track", "wavenumber_level")
    for key, axis in (("k0", 0), ("k1", 1), ("k_link", 2)):
        out[dims[perm[axis]]] = out.pop(key)
    out["amplitude_voice"] = own
    flag_only = ~_positive(own) | zero_phase
    if opt["boost"]:
        out["amplitude_boosted"] = own_boosted
        flag_only = flag_only | ~_positive(own_boosted)
    out["amplitude_hilbert"] = hilbert
    flag_only &= has
    for key in out:  # (as _swath_2dp1: the level's own amplitudes are kept)
        if key not in ("amplitude_voice", "amplitude_boosted", "amplitude_hilbert"):
            out[key] = np.where(has, out[key], np.nan)
    out = {k: np.transpose(v, perm) for k, v in out.items()}  # (own inverse)
    if weights.size:  # every amplitude by its own level's weight (a, b: same level)
        for key in out:
            if key.startswith("amplitude"):
                out[key] = out[key] / weights
    unlinked = np.broadcast_to(~linked, xp.shape)
    return {"out": out, "no_peak": np.transpose(~has, perm),
            "flag_only": np.transpose(flag_only, perm),
            "skipped": np.zeros(x.shape, bool),
            "unlinked": np.transpose(unlinked, perm),
            "n_scales": int(scales.shape[1])}


def _zero_phase_to_nan(phase_difference, wavenumber):
    """MATLAB's ``phasediff(phasediff == 0) = NaN``, also for the wavenumber."""
    zero = phase_difference == 0
    return (np.where(zero, np.nan, phase_difference),
            np.where(zero, np.nan, wavenumber))


def _linked(n_l, which):
    """For each level, the index of its lower (0) or upper (1) linked level."""
    pairs = [(0, 2)] + [(i - 1, i + 1) for i in range(1, n_l - 1)] + [
        (n_l - 3, n_l - 1)]
    return np.array([p[which] for p in pairs])


def _assemble_swath(ds, var, preset, set_name, opt, scaling, data, out, segments):
    name = f"{var}_perturbation"
    units = ds[name].attrs.get("units", "")
    scaled = scaling["mode"] != "off"
    amplitude_attrs = {"units": units, "height_scaling": json.dumps(scaling),
                       "amplitude_scaled_back": "yes" if scaled else "no"}
    voice = "the dominant voice"
    boost_note = ""
    if preset == "swath_2dp1":
        if opt["amplitude_at_peak"]:
            voice = "the level's own voice at the chosen (covarying) wavevector"
            boost_note = (" (scaled as ndst by the level's strongest-voice mean, "
                          "so not exactly ndst's own boost of this voice)")
        else:
            voice = ("the strongest voice of the level (MATLAB), not necessarily "
                     "the wave of the chosen wavevector")
        if opt.get("link", "level") != "level":  # (2-D voices of steps)
            voice = voice.replace("the level", f"the {opt['link']} step")
    descriptions = {
        "amplitude_voice": ("amplitude of " + voice + ", not boosted", units),
        "amplitude_boosted": ("amplitude of " + voice + ", Hilbert-boosted"
                              + boost_note, units),
        "boost_factor": ("amplitude_boosted / amplitude_voice", "1"),
        "amplitude_hilbert": (_HILBERT_NAME, units),
        "amplitude_voice_a": ("amplitude of the level below (a) at the "
                              "covarying wavevector", units),
        "amplitude_voice_b": ("amplitude of the level above (b) at the "
                              "covarying wavevector", units),
        "amplitude_covarying": ("sqrt(abs(averaged cospectrum)) at its peak",
                                units),
        "wavenumber_along_track": ("wavenumber along track, 1/wavelength, "
                                   "signed as measured (positive: phase "
                                   "increases along increasing along_track)",
                                   "km-1"),
        "wavenumber_cross_track": ("wavenumber across track, 1/wavelength, "
                                   "signed as measured (positive: phase "
                                   "increases along increasing cross_track)",
                                   "km-1"),
        "wavenumber_level": (
            "vertical wavenumber, 1/wavelength; swath_3d: positive by "
            "construction; swath_2dp1: phase_difference / (2 pi 2 dz), signed as "
            "measured (positive: phase increases with height)" +
            ("; sign from the 3-D Fourier scale (vertical_sign='fft')"
             if opt["vertical_sign"] == "fft" else ""), "km-1"),
        "phase": ("phase of the dominant voice", "rad"),
        "phase_difference": ("phase of the level above (b) minus the level below "
                             "(a) at the cospectrum peak, over 2 dz; PRELIMINARY "
                             "sign", "rad"),
    }
    link = opt.get("link", "level") if preset == "swath_2dp1" else "level"
    linked_comment = {}
    if link != "level":  # the linked dimension's wavenumber, and the pair
        linked = f"wavenumber_{link}"
        step = float(data["spacing"][SWATH_DIMS.index(link)])
        descriptions.update({
            "amplitude_voice_a": (f"amplitude of step a along {link} (the pair "
                                  "a, a + 1 weighted most) at the covarying "
                                  "wavevector", units),
            "amplitude_voice_b": (f"amplitude of step b = a + 1 along {link} at "
                                  "the covarying wavevector", units),
            "wavenumber_level": ("vertical wavenumber, 1/wavelength, of the 2-D "
                                 "voice at the covarying wavevector, signed as "
                                 "measured "
                                 "(positive: phase increases with height)", "km-1"),
            "phase_difference": (f"phase of step b minus step a (adjacent along "
                                 f"{link}) at the averaged cospectrum peak, over "
                                 "one step", "rad"),
        })
        linked_comment[linked] = (
            f"link={link!r}: phase_difference / (2 pi step) from Gaussian-averaged "
            f"cospectra of adjacent steps along {link}; unambiguous only for "
            f"|wavenumber| < 1/(2 step) ({1 / (2 * step):.4g} km-1, mean step "
            f"{step:.4g} km)")
    meaning = " ".join(n for n, _ in FLAG_BITS)
    masks = np.array([b for _, b in FLAG_BITS], dtype=FLAG_DTYPE)
    result = xr.Dataset()
    for key, values in out.items():
        if key == "wave_flag":
            result[key] = (SWATH_DIMS, values, {
                "long_name": "wave flags (bit mask)", "flag_masks": masks,
                "flag_meanings": meaning,
                "comment": "bits as for the limb presets (input_missing_or_filled: "
                           "this point's own input; not_analysed: segment too "
                           "short or no usable scales); values are kept, not "
                           "set to NaN, where a test fails"})
            continue
        long_name, unit = descriptions[key]
        attrs = {"long_name": long_name, "units": unit}
        if key.startswith("amplitude"):
            attrs.update(amplitude_attrs)
            attrs.update(_amplitude_attrs(key))
        elif key == "boost_factor":
            attrs["comment"] = _BOOST_COMMENT
        elif key in linked_comment:
            attrs["comment"] = linked_comment[key]
        result[key] = (SWATH_DIMS, np.asarray(values, dtype=np.float32), attrs)
    for key in SWATH_PASS_THROUGH:  # the input's geolocation and coordinates
        if key in ds and set(ds[key].dims) <= set(SWATH_DIMS):
            result[key] = (ds[key].dims, ds[key].values, dict(ds[key].attrs))
    for dim in SWATH_DIMS:
        if dim in ds.coords:
            result = result.assign_coords({dim: ds[dim]})

    try:
        ndst_version = version("ndst")
    except PackageNotFoundError:
        ndst_version = None
    spacing = data["spacing"]
    record = {
        "preset": preset, "matlab_compat": set_name == "legacy",
        "options": {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                    for k, v in opt.items()},
        "boost": bool(opt["boost"]),
        "variable": var, "waves_per_point": 1,
        "spacing_km": [None if not np.isfinite(s) else float(s) for s in spacing],
        "spacing_order": list(SWATH_DIMS), "height_scaling": scaling,
        "amplitude_scaled_back": scaled, "segments": segments,
        "ndst_version": ndst_version, "ndst_commit": _ndst_commit(),
        "atmosgw_curate_version": __version__,
    }
    for key in ("instrument", "product", "characterisation", "data", "time_range",
                "source", "gridding", "spatial_dims"):
        if key in ds.attrs:
            result.attrs[key] = ds.attrs[key]
    result.attrs.update({
        "format": "wave_record_swath", "format_version": 1, "preset": preset,
        "status": "established; interfaces may change",
        "amplitude_scaled_back": "yes" if scaled else "no",
        "detrending": ds[name].attrs.get("detrending", ds.attrs.get("detrending", "")),
        "analysis": record_json(record),
    })
    return result
