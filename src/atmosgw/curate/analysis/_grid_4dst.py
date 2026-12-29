"""analyse_waves preset "grid_4dst": one 4-D S-transform over (time, x, y, level)
(PRELIMINARY; new).

The whole grid_4d field is transformed at once by ndst, at the ``n_scales``
strongest components of its 4-D power spectrum (one member of each conjugate
pair, as ndst's guided mode); at each point the strongest voice gives the
wave. Unlike ``grid_3dp1`` the frequency comes from the transform itself, so
waves with the same wavevector but different frequencies are told apart and
the analysis is localised in time by period; but the FFT treats the record as
periodic (detrend and taper in time), a step with no value enters it as zeros,
and the Fourier bins in time are 1 / (record length) apart.

``refine`` (True): each component (k, l, m, f) is then taken from the local
phase gradient of the chosen voice, averaged over the adjacent pairs along that
dimension whose two points chose the same scale and have input values
(unambiguous below 1 / (2 step)), kept within one Fourier bin of the scale's
own bin, else the bin value; without such a pair, the bin value. This removes
the quantisation to Fourier bins, i.e. to the record length in time and the box
depth in height (median error ~1 % on synthetic plane waves, 2026-12-21; a
period longer than the record is not recovered). False: the bin values, as
ndst gives them.

Zero scales (``zero_horizontal_wavenumbers``, True): as grid_3dp1 with time
transformed: a zero x or y wavenumber and a zero frequency (stationary waves)
are candidates; k = l = 0, a zero vertical wavenumber and Nyquist bins are
not. ``matlab_compat=True``: plain ndst/nph_ndst guided mode (``n_scales``,
no zero scales, wavelength limits applied by ndst), no refinement.
Boosting (``boost``) is ndst's own, over the whole 4-D field. The level is
ndst's last dimension, so its half-spectrum gives ``wavenumber_level`` > 0;
the other components are signed relative to it (a refined m that comes out
negative flips the whole wave).
"""

import warnings
from importlib.metadata import PackageNotFoundError, version
from time import perf_counter

import numpy as np
import xarray as xr
from ndst import ndst, nph_hilbertmask
from ndst._core import fft_scale_vector, hermitian_fftn

from atmosgw.curate import __version__
from atmosgw.curate.analysis._grid_3dp1 import (
    DIMS,
    PASS_THROUGH,
    _per_dimension,
    _prepare,
)
from atmosgw.curate.analysis._waves_common import record_json
from atmosgw.curate.analysis.detrend import _noop

C_ORDER = ("x", "y", "level", "time")  # of the c option (as grid_3dp1)
CLEAN = {"c": 0.25, "n_scales": 1000, "min_wavelength_km": None,
         "max_wavelength_km": None, "zero_horizontal_wavenumbers": True,
         "boost": True, "refine": True}
BYTES_PER_VALUE = 250  # peak, measured 2026-12-21 (4 and 19 M values)


def analyse_grid_4dst(ds, var, options, bits, matlab_compat=False, say=_noop):
    """See analyse_waves (preset "grid_4dst"); bits: the wave_flag bits."""
    start = perf_counter()
    unknown = set(options) - set(CLEAN)
    if unknown:
        raise TypeError(f"grid_4dst has no option(s) {sorted(unknown)}; it has: "
                        f"{', '.join(CLEAN)}")
    opt = {**CLEAN, **options}
    if matlab_compat:
        opt["zero_horizontal_wavenumbers"] = False
        opt["refine"] = False
    var = var or "temperature"
    x, missing, _, spacing, dt = _prepare(ds, var)
    if min(x.shape) < 2:
        raise ValueError("grid_4dst needs at least 2 points along time, x, y and "
                         "level.")
    c4 = _per_dimension(opt["c"], "c", 4)
    lo = _per_dimension(opt["min_wavelength_km"], "min_wavelength_km", 3)
    hi = _per_dimension(opt["max_wavelength_km"], "max_wavelength_km", 3)
    _check_options(opt, c4, lo, hi)
    # in DIMS order (time, x, y, level): level last, so the half-spectrum is m > 0
    step = np.array([dt, *spacing])
    c = c4[[3, 0, 1, 2]]
    lo = None if lo is None else np.r_[0.0, lo]
    hi = None if hi is None else np.r_[np.inf, hi]
    say(f"--> Analysing waves: grid_4dst on {var}, "
        + " x ".join(str(n) for n in x.shape)
        + f" (about {BYTES_PER_VALUE * x.size / 1e9:.1f} GB held at peak)")

    args = [] if opt["boost"] else ["noboost"]
    if matlab_compat:
        for name, limit in (("minwavelengths", lo), ("maxwavelengths", hi)):
            if limit is not None:
                args += [name, limit]
        scales = int(opt["n_scales"])
    else:
        zero = bool(opt["zero_horizontal_wavenumbers"])
        scales = _strongest(x, int(opt["n_scales"]), step, lo, hi, zero)
        if scales.shape[1] == 0:
            raise ValueError("grid_4dst: no scale is left (wavelength limits?).")
        if zero:
            args += ["zeroscales", [True, True, True, False]]
    began = perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        st = ndst(x, scales, step, c, *args)
    say(f"--> ndst done in {perf_counter() - began:.1f} s")
    del x
    n_s = np.asarray(st["scales"]).shape[1]

    voice = st["C"]
    if opt["boost"]:
        boosted = st["A"].astype(np.float64)
        factor = st["BoostFactor"].astype(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            own = np.where(factor > 0, boosted / factor, 0.0)
    else:
        boosted = factor = None
        own = st["A"].astype(np.float64)
    part = [st[f"F{d + 1}"].astype(np.float64) for d in range(4)]
    if opt["refine"]:
        part = _refine(voice, part, missing, step, np.array(voice.shape))
    has = own > 0
    sign = np.where(part[3] < 0, -1.0, 1.0)  # (a refined m may turn negative)
    part = [p * sign for p in part]
    out = {
        "amplitude_voice": own,
        "wavenumber_x": part[1],
        "wavenumber_y": part[2],
        "wavenumber_level": part[3],
        # a voice of phase 2 pi (k x + l y + m z + F t): ground-based f = -F
        "frequency": 0.0 - part[0],
    }
    if boosted is not None:
        out["amplitude_boosted"] = boosted
        out["boost_factor"] = np.where(has, factor, np.nan)
    out["amplitude_hilbert"] = st["HA"].astype(np.float64)
    for key in ("wavenumber_x", "wavenumber_y", "wavenumber_level", "frequency"):
        out[key] = np.where(has, out[key], np.nan)
    flag = np.zeros(own.shape, dtype=np.uint16)
    flag[~has] |= bits["no_peak"]
    flag[missing] |= bits["input_missing_or_filled"]
    result = _assemble(ds, var, opt, matlab_compat, c4, spacing, dt, n_s, out,
                       flag)
    say(f"--> Wave analysis done in {perf_counter() - start:.1f} s")
    return result


# supporting functions


def _check_options(opt, c, lo, hi):
    """Refuse option values that would run but give meaningless output."""
    if not (np.all(np.isfinite(c)) and np.all(c > 0)):
        raise ValueError("c must be finite and above 0 (x, y, level, time).")
    n = opt["n_scales"]
    if isinstance(n, bool) or not float(n).is_integer() or n < 1:
        raise ValueError(f"n_scales is {n!r}; it must be a whole number, 1 or more.")
    for name, limit in (("min_wavelength_km", lo), ("max_wavelength_km", hi)):
        if limit is not None and not np.all(limit > 0):  # NaN fails too
            raise ValueError(f"{name} must be above 0 (km).")
    if lo is not None and hi is not None and np.any(lo > hi):
        raise ValueError("min_wavelength_km is above max_wavelength_km.")
    for name in ("zero_horizontal_wavenumbers", "boost", "refine"):
        if not isinstance(opt[name], (bool, np.bool_)):
            raise ValueError(f"{name} must be True or False.")


def _strongest(x, n, step, lo, hi, zero):
    """The n strongest candidates of the 4-D power spectrum (time, x, y, level)
    as 4 x M scales: ndst's guided-mode rule (one member per conjugate pair,
    column-major ties) and wavelength limits; zero: k = 0 or l = 0 (not both)
    and f = 0 allowed, m = 0 and Nyquist bins not (as grid_3dp1's _strongest);
    else no zero scale at all (ndst's default)."""
    power = np.abs(hermitian_fftn(x - np.mean(x)).astype(np.complex64)
                   .astype(np.complex128)) ** 2
    mask = nph_hilbertmask(power.shape)
    flat = power.ravel(order="F")
    cand = np.flatnonzero(mask.ravel(order="F") == 2)
    order = cand[np.argsort(-flat[cand], kind="stable")]
    index = np.unravel_index(order, power.shape, order="F")
    scales = np.vstack([fft_scale_vector(power.shape[d])[index[d]].astype(float)
                        for d in range(4)])
    if zero:
        good = (scales[3] != 0) & np.any(scales[1:3] != 0, axis=0)
        for d, n_d in enumerate(power.shape):
            if n_d % 2 == 0:
                good &= index[d] != n_d // 2
    else:
        good = np.all(scales != 0, axis=0)
    with np.errstate(divide="ignore"):
        wavelength = np.abs((np.array(power.shape) * step)[:, None] / scales)
    if lo is not None:
        good &= np.all(wavelength >= lo[:, None], axis=0)
    if hi is not None:  # a zero scale (infinite wavelength) passes the upper limit
        good &= np.all((wavelength <= hi[:, None]) | (scales == 0), axis=0)
    scales = scales[:, good]
    if n > scales.shape[1]:
        warnings.warn(f"grid_4dst: only {scales.shape[1]} scales available "
                      f"(n_scales {n}).", UserWarning, stacklevel=4)
    return scales[:, :n]


def _refine(voice, part, missing, step, shape):
    """Each component from the phase change of the chosen voice between adjacent
    points along its dimension, summed over the (up to two) pairs that chose the
    same scale and both have input; within one Fourier bin of the bin value."""
    same_scale = None
    for p in part:
        eq = [np.take(p, range(1, p.shape[a]), axis=a)
              == np.take(p, range(p.shape[a] - 1), axis=a) for a in range(4)]
        same_scale = eq if same_scale is None else [s & e for s, e in
                                                    zip(same_scale, eq)]
    good = ~missing
    out = []
    for a in range(4):
        n = voice.shape[a]
        later = np.take(voice, range(1, n), axis=a)
        earlier = np.take(voice, range(n - 1), axis=a)
        ok = (same_scale[a] & np.take(good, range(1, n), axis=a)
              & np.take(good, range(n - 1), axis=a))
        pair = np.where(ok, later * np.conj(earlier), 0).astype(np.complex128)
        total = np.zeros(voice.shape, dtype=np.complex128)
        pad = [(0, 0)] * 4
        pad[a] = (1, 0)
        total += np.pad(pair, pad)  # pair (i-1, i) at i
        pad[a] = (0, 1)
        total += np.pad(pair, pad)  # pair (i, i+1) at i
        refined = np.angle(total) / (2 * np.pi * step[a])
        width = 1.0 / (shape[a] * step[a])
        keep = (total != 0) & (np.abs(refined - part[a]) <= width)
        out.append(np.where(keep, refined, part[a]))
    return out


def _assemble(ds, var, opt, matlab_compat, c, spacing, dt, n_s, out, flag):
    from atmosgw.curate.analysis._waves_common import (
        _BOOSTED_COMMENT,
        _HILBERT_COMMENT,
        _HILBERT_NAME,
        FLAG_BITS,
    )
    name = f"{var}_perturbation"
    units = ds[name].attrs.get("units", "")
    how = ("phase gradient of the chosen voice (refine)" if opt["refine"]
           else "Fourier bin of the chosen voice")
    descriptions = {
        "amplitude_voice": ("amplitude of the strongest 4-D voice, not boosted",
                            units),
        "amplitude_boosted": ("amplitude of the strongest 4-D voice, "
                              "Hilbert-boosted (ndst, whole field)", units),
        "boost_factor": ("amplitude_boosted / amplitude_voice", "1"),
        "amplitude_hilbert": (_HILBERT_NAME, units),
        "wavenumber_x": ("wavenumber along x, 1/wavelength, signed (positive: "
                         "phase increases along +x)", "km-1"),
        "wavenumber_y": ("wavenumber along y, 1/wavelength, signed", "km-1"),
        "wavenumber_level": ("vertical wavenumber, 1/wavelength; > 0 (the "
                             "half-spectrum kept): the other signs are relative "
                             "to it", "km-1"),
        "frequency": ("ground-based frequency, 1/period, signed: positive where "
                      "phase moves along +(wavenumber_x, wavenumber_y, "
                      "wavenumber_level); unambiguous below 1 / (2 dt)", "s-1"),
    }
    result = xr.Dataset()
    for key, values in out.items():
        long_name, unit = descriptions[key]
        attrs = {"long_name": long_name, "units": unit}
        if key.startswith("amplitude"):
            attrs["amplitude_scaled_back"] = "no"
        if key.startswith(("wavenumber", "frequency")):
            attrs["comment"] = f"from the {how}"
        if key == "amplitude_boosted":
            attrs["comment"] = _BOOSTED_COMMENT
        if key == "amplitude_hilbert":
            attrs["comment"] = _HILBERT_COMMENT
        result[key] = (DIMS, np.asarray(values, dtype=np.float32), attrs)
    result["wave_flag"] = (DIMS, flag, {
        "long_name": "wave flags (bit mask)",
        "flag_masks": np.array([b for _, b in FLAG_BITS], dtype=np.uint16),
        "flag_meanings": " ".join(n for n, _ in FLAG_BITS),
        "comment": "bits as for the other presets; values are kept, not set to "
                   "NaN, where a test fails"})
    for key in PASS_THROUGH:
        if key in ds:
            result[key] = (ds[key].dims, ds[key].values, dict(ds[key].attrs))
    try:
        ndst_version = version("ndst")
    except PackageNotFoundError:
        ndst_version = None
    record = {
        "preset": "grid_4dst", "matlab_compat": bool(matlab_compat),
        "options": {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                    for k, v in opt.items()},
        "c_by_dimension": c.tolist(), "variable": var, "waves_per_point": 1,
        "spacing_km": spacing.tolist(), "time_step_s": dt,
        "spacing_order": ["x", "y", "level"], "n_scales_used": int(n_s),
        "ndst_version": ndst_version, "atmosgw_curate_version": __version__,
    }
    for key in ("instrument", "product", "characterisation", "data", "time_range",
                "source", "gridding"):
        if key in ds.attrs:
            result.attrs[key] = ds.attrs[key]
    result.attrs.update({
        "format": "wave_record_grid_4d", "format_version": 1,
        "preset": "grid_4dst", "status": "new and preliminary",
        "detrending": ds[name].attrs.get("detrending", ""),
        "analysis": record_json(record),
    })
    return result
