"""analyse_waves preset "grid_3dp1": 3-D S-transform per time step, frequency
from the phase change between time steps (PRELIMINARY; new, no MATLAB version).

The time analogue of ``swath_2dp1`` (which links levels): every time step is
transformed in 3-D (x, y, level) at the same spatial scales; at each step the
cospectra of adjacent steps, V(j) conj(V(j+1)), are averaged with a Gaussian
weight centred on the step (FWHM ``dt / c_time``, weights <= link_weight_min
dropped, as swath_2dp1 in height); the scale with the largest averaged
cospectrum gives the wavevector, and its phase the frequency [C-R13]. Adjacent steps
(Corwin, 2026-12-09) make frequencies up to the sampling Nyquist, 1 / (2 dt),
unambiguous; swath_2dp1's levels i-1, i+1 would halve that.

Scales: the ``n_scales`` strongest components of the 3-D power spectrum summed
over time steps (one member of each conjugate pair, as ndst's guided mode), so
waves steady in time (mountain waves) are found. The voices are ndst's, bit for
bit (``tests/test_grid_4d.py``); the 3-D FFT of each step is taken once and
every scale is transformed at all steps together.
``amplitude_voice`` is the step's own voice at the chosen wavevector (not, as
in swath_2dp1, the largest over scales), so energy and flux pair one wave's
amplitude with its own wavevector. With ``boost`` (True), ``amplitude_boosted``
is ndst's Hilbert boosting of that voice, per step, as swath_2dp1 with
amplitude_at_peak: scaled so that the step's mean strongest-over-scales voice
equals the step's mean envelope (the input's Hilbert amplitude), then
sqrt(abs(scaled voice) x envelope at the point).

``link`` ("time"; or "level", "x", "y") names the dimension linked by adjacent
cospectra, as time above; the other three are transformed (time in seconds:
cyclic frequency). Choose the worst-sampled dimension: its component is not
quantised to Fourier bins but is unambiguous only below 1 / (2 step). With time
transformed a zero frequency is a candidate (stationary waves); k = l = 0 stays
excluded where both are transformed. The transformed dimensions run in the
order x, y, level, time, so ndst's half-spectrum follows the dimensions' roles
(transposing the data and the link gives the same answer); unless time is
linked, the whole wave's sign is flipped where needed so that
wavenumber_level >= 0, as before.
"""

import warnings
from importlib.metadata import PackageNotFoundError, version
from time import perf_counter

import numpy as np
import scipy.fft
import xarray as xr
from ndst import nph_hilbertmask
from ndst._core import _zero_scale_window, fft_scale_vector, hermitian_fftn

from atmosgw.curate import __version__
from atmosgw.curate.analysis._waves_common import record_json
from atmosgw.curate.analysis.detrend import (
    REGULAR_GRID_TOLERANCE,
    _noop,
    _progress,
    _spread,
)
from atmosgw.curate.data import states

DIMS = ("time", "x", "y", "level")
ORDER = ("x", "y", "level", "time")  # of c and of the transformed dimensions
CLEAN = {"c": 0.25, "n_scales": 1000, "min_wavelength_km": None,
         "max_wavelength_km": None, "link_weight_min": 0.2,
         "zero_horizontal_wavenumbers": True, "link": "time", "boost": True}
FWHM_PER_SIGMA = 2.355
PASS_THROUGH = ("latitude", "longitude", "time", "altitude", "distance_x",
                "distance_y")
BYTES_PER_VALUE = 72  # held per (time, x, y, level) value, about (estimate)


def analyse_grid_3dp1(ds, var, options, bits, say=_noop):
    """See analyse_waves (preset "grid_3dp1"); bits: the wave_flag bits."""
    start = perf_counter()
    unknown = set(options) - set(CLEAN)
    if unknown:
        raise TypeError(f"grid_3dp1 has no option(s) {sorted(unknown)}; it has: "
                        f"{', '.join(CLEAN)}")
    opt = {**CLEAN, **options}
    link = opt["link"]
    if not isinstance(link, str) or link not in DIMS:
        raise ValueError(f"link is {link!r}; it must be one of {', '.join(DIMS)}.")
    var = var or "temperature"
    x, missing, absent, spacing, dt = _prepare(ds, var, link)
    # the link dimension first, then the transformed ones in the order x, y,
    # level, time: ndst's half-spectrum (the last of these > 0) then follows the
    # roles of the dimensions, not their order in the Dataset
    order = (DIMS.index(link),) + tuple(DIMS.index(d) for d in ORDER if d != link)
    dims = tuple(DIMS[i] for i in order[1:])
    x = np.transpose(x, order)
    n_t = x.shape[0]
    step = dict(zip(ORDER, (*spacing, dt)))
    c = _per_dimension(opt["c"], "c", 4)
    lo = _per_dimension(opt["min_wavelength_km"], "min_wavelength_km", 3)
    hi = _per_dimension(opt["max_wavelength_km"], "max_wavelength_km", 3)
    weight_min = float(opt["link_weight_min"])
    if not 0 <= weight_min < 1:
        raise ValueError("link_weight_min must be in [0, 1).")
    _check_options(opt, c, lo, hi)
    by_dim = {d: i for i, d in enumerate(ORDER)}
    t_step = np.array([step[d] for d in dims])
    t_c = np.array([c[by_dim[d]] for d in dims])
    lo, hi = (_limits(v, dims, link, name, fill) for v, name, fill in (
        (lo, "min_wavelength_km", 0.0), (hi, "max_wavelength_km", np.inf)))
    say(f"--> Analysing waves: grid_3dp1 on {var}, {n_t} steps x "
        + " x ".join(str(n) for n in x.shape[1:]) + f" (about "
        f"{BYTES_PER_VALUE * x.size / 1e9:.1f} GB held)"
        + ("" if link == "time" else f", linked along {link}"))

    # 3-D spectra of every step (ndst: mean removed, single precision, masked)
    shape = x.shape[1:]
    mask = nph_hilbertmask(shape)
    spec = np.empty(x.shape, dtype=np.complex64)
    power = np.zeros(shape)
    for t in range(n_t):
        one = x[t] - np.mean(x[t])
        s = hermitian_fftn(one).astype(np.complex64)
        power += np.abs(s.astype(np.complex128)) ** 2
        spec[t] = s * mask.astype(np.float32)
    del x
    zero = bool(opt["zero_horizontal_wavenumbers"])
    scales = _strongest(power, mask, int(opt["n_scales"]), t_step, lo, hi, zero,
                        dims)
    n_s = scales.shape[1]
    if n_s == 0:
        raise ValueError("grid_3dp1: no spatial scale is left (wavelength limits?).")

    # link weights: Gaussian along the link, FWHM step / c, around each step,
    # over the half-steps j + 1/2 of the adjacent pairs (j, j + 1)
    sigma = 1.0 / c[by_dim[link]] / FWHM_PER_SIGMA  # (in steps)
    centres = np.arange(n_t - 1) + 0.5
    weights = np.exp(-((centres[None, :] - np.arange(n_t)[:, None])
                       / (np.sqrt(2) * sigma)) ** 2)
    weights[weights <= weight_min] = 0.0
    if np.any(weights.sum(axis=1) == 0):
        raise ValueError(f"link_weight_min removes every pair at some step: lower "
                         f"it, or raise c's {link} value.")
    # a step with no value at all (e.g. a missing model output time) has a zero
    # voice: its pairs would pull the averaged cospectrum of its neighbours
    # towards 0, so they are dropped and the weights renormalised; a step left
    # with no pair gets no wave (no_peak)
    weights[:, absent[:-1] | absent[1:]] = 0.0
    total = weights.sum(axis=1, keepdims=True)
    linked = total[:, 0] > 0
    weights = (weights / np.where(linked[:, None], total, 1.0)).astype(np.float32)

    # every scale at all steps; keep the best averaged cospectrum
    best_abs = np.full(spec.shape, -1.0, dtype=np.float32)
    best_cospec = np.zeros(spec.shape, dtype=np.complex64)
    best_scale = np.zeros(spec.shape, dtype=np.int32)
    chosen = np.zeros(spec.shape, dtype=np.complex64)  # voice at the chosen scale
    strongest = np.zeros(spec.shape, dtype=np.float32)  # largest abs over scales
    largest_window = np.zeros(shape)  # over scales, for HA (ndst's allgws)
    vectors = [fft_scale_vector(n).astype(float) for n in shape]
    began = perf_counter()
    for k in range(n_s):
        window = _window(vectors, scales[:, k], t_c, t_step if zero else None)
        np.maximum(largest_window, window, out=largest_window)
        window = window.astype(np.float32)
        voice = scipy.fft.ifftn(spec * window, axes=(1, 2, 3), workers=-1)
        pairs = voice[:-1] * np.conj(voice[1:])
        averaged = np.tensordot(weights, pairs, axes=(1, 0))
        size = np.abs(averaged)
        better = size > best_abs
        best_abs[better] = size[better]
        best_cospec[better] = averaged[better]
        best_scale[better] = k
        chosen[better] = voice[better]
        np.maximum(strongest, np.abs(voice), out=strongest)
        _progress(say, "scales", k + 1, n_s, began)
    own = np.abs(chosen)
    boosted = _boost(spec, chosen, strongest) if opt["boost"] else None
    hilbert = _hilbert(spec, largest_window, mask)
    del spec, chosen, strongest

    has = (best_abs > 0) & linked[:, None, None, None]
    freqs = scales / (np.array(shape) * t_step)[:, None]  # 1/wavelength, km^-1
    # phase of the later step minus the earlier, per step; for a voice of phase
    # 2 pi (k x + l y + m z - f t) (the FFT's sign for f flipped), f = -dphi /
    # (2 pi dt) and, linked in space, k = dphi / (2 pi dx)
    dphi = np.angle(np.conj(best_cospec)).astype(np.float64)
    part = {d: freqs[i][best_scale] for i, d in enumerate(dims)}
    if "time" in part:
        part["time"] = 0.0 - part["time"]
    if link == "time":
        part["time"] = -dphi / (2 * np.pi * dt)
    else:
        part[link] = dphi / (2 * np.pi * step[link])
    if link != "time":  # m >= 0, as when the half-spectrum gives it
        sign = np.where(part["level"] < 0, -1.0, 1.0)
        part = {d: v * sign for d, v in part.items()}
        dphi = dphi * sign
    out = {
        "amplitude_voice": own.astype(np.float64),
        "amplitude_covarying": np.sqrt(np.maximum(best_abs, 0)).astype(np.float64),
        "wavenumber_x": part["x"],
        "wavenumber_y": part["y"],
        "wavenumber_level": part["level"],
        "frequency": part["time"],
        "phase_difference": dphi,
    }
    if boosted is not None:
        out["amplitude_boosted"] = boosted
        with np.errstate(divide="ignore", invalid="ignore"):
            out["boost_factor"] = np.where(own > 0, boosted / own, np.nan)
    out["amplitude_hilbert"] = hilbert
    kept = ("amplitude_voice", "amplitude_boosted", "boost_factor",
            "amplitude_hilbert")
    for key in out:
        if key not in kept:
            out[key] = np.where(has, out[key], np.nan)
    flag = np.zeros(own.shape, dtype=np.uint16)
    bad = ~has | ~(own > 0)
    if boosted is not None:
        bad |= ~(boosted > 0)
    flag[bad] |= bits["no_peak"]
    back = np.argsort(order)
    out = {key: np.transpose(v, back) for key, v in out.items()}
    flag = np.transpose(flag, back)
    flag[missing] |= bits["input_missing_or_filled"]
    result = _assemble(ds, var, opt, c, spacing, dt, n_s, weights, out, flag,
                       step[link])
    say(f"--> Wave analysis done in {perf_counter() - start:.1f} s")
    return result


# supporting functions


def _boost(spec, chosen, strongest):
    """Hilbert-boosted amplitude of the chosen voices, per step (ndst's boosting,
    normalised by the step's strongest voices as ndst normalises its A). spec:
    the masked half-spectra, so their inverse is the input's Hilbert transform."""
    out = np.empty(chosen.shape)
    for t in range(chosen.shape[0]):
        envelope = np.abs(scipy.fft.ifftn(spec[t], workers=-1)).astype(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            scale = np.mean(envelope) / np.mean(strongest[t], dtype=np.float64)
            out[t] = np.sqrt(np.abs(chosen[t]) * scale * envelope)
    return out


def _hilbert(spec, largest_window, mask):
    """ndst's HA per step: abs of the inverse of the masked half-spectrum weighted
    by the largest window over scales (normalised, self-paired coefficients
    kept, as ndst)."""
    window = largest_window / np.max(largest_window)
    window[window < 0] = 0
    window[mask == 1] = 1
    window = window.astype(np.float32)
    out = np.empty(spec.shape, dtype=np.float32)  # (stored as float32)
    for t in range(spec.shape[0]):
        out[t] = np.abs(scipy.fft.ifftn(spec[t] * window, workers=-1))
    return out


def _prepare(ds, var, link="time"):
    """[time x x x y x level] float64 (0 where NaN), missing (NaN or filled),
    absent (per step of the link dimension: no value at all), spacing (km; x, y,
    level) and the time step (s)."""
    if ds.attrs.get("format") != "grid_4d":
        raise ValueError("grid_3dp1 needs a 'grid_4d' Dataset (grid.grid_4d, then "
                         "detrend).")
    name = f"{var}_perturbation"
    if name not in ds:
        raise ValueError(f"missing {name}: run analysis.detrend first.")
    pert = np.asarray(ds[name].transpose(*DIMS).values, dtype=np.float64)
    axis = DIMS.index(link)
    if pert.shape[axis] < 2:
        raise ValueError(f"grid_3dp1 needs at least 2 {link} steps.")
    others = [d for d in DIMS if d != link]
    if min(n for d, n in zip(DIMS, pert.shape) if d != link) < 2:
        raise ValueError(f"grid_3dp1 needs at least 2 points along {others[0]}, "
                         f"{others[1]} and {others[2]}.")
    spacing = []
    for coord in ("distance_x", "distance_y", "altitude"):
        spacing.append(_step(np.asarray(ds[coord].values, dtype=np.float64), coord))
    seconds = (np.asarray(ds["time"].values).astype("datetime64[us]")
               - np.asarray(ds["time"].values[0]).astype("datetime64[us]")) \
        / np.timedelta64(1, "s")
    dt = _step(seconds.astype(np.float64), "time")
    no_value = ~np.isfinite(pert)
    missing = no_value.copy()
    if f"{name}_flag" in ds:
        flag = np.asarray(ds[f"{name}_flag"].transpose(*DIMS).values)
        missing |= states.has_state(flag, "filled")
    rest = tuple(i for i in range(4) if i != axis)
    return (np.where(no_value, 0.0, pert), missing, no_value.all(axis=rest),
            np.array(spacing), dt)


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
    if not isinstance(opt["zero_horizontal_wavenumbers"], (bool, np.bool_)):
        raise ValueError("zero_horizontal_wavenumbers must be True or False.")
    if not isinstance(opt["boost"], (bool, np.bool_)):
        raise ValueError("boost must be True or False.")


def _limits(limit, dims, link, name, fill):
    """Wavelength limits (x, y, level) for the transformed dims: none on time
    (fill); one on the linked dimension is not applied (warned)."""
    if limit is None:
        return None
    index = {"x": 0, "y": 1, "level": 2}
    if link in index and np.isfinite(limit[index[link]]):
        warnings.warn(f"grid_3dp1: {name} is not applied along {link}, the "
                      f"linked dimension.", UserWarning, stacklevel=4)
    return np.array([limit[index[d]] if d in index else fill for d in dims])


def _step(axis, name):
    """The mean step of a regular ascending axis (ValueError otherwise)."""
    steps = np.diff(axis)
    if not np.all(steps > 0):
        raise ValueError(f"grid_3dp1: {name} must be strictly ascending.")
    if steps.size > 1 and not abs(_spread(steps)) < REGULAR_GRID_TOLERANCE:
        raise ValueError(f"grid_3dp1 needs evenly spaced data, but the steps of "
                         f"{name} vary by {100 * abs(_spread(steps)):.2g} %.")
    return float(np.mean(steps))


def _per_dimension(value, name, n):
    if value is None:
        return None
    arr = np.asarray(value, dtype=np.float64).ravel()
    if arr.size == 1:
        arr = np.repeat(arr, n)
    if arr.size != n:
        what = "x, y, level, time" if n == 4 else "x, y, level"
        raise ValueError(f"{name} must be one number or {n} ({what}).")
    return arr


def _strongest(power, mask, n, spacing, lo, hi, zero=True,
               dims=("x", "y", "level")):
    """The n strongest candidates of a 3-D power spectrum as 3 x M scales:
    ndst's guided-mode rule (one member per conjugate pair, column-major ties,
    wavelength limits). zero: as ndst's 'zeroscales' [x, y]: a zero horizontal
    scale is allowed (else waves along a grid axis are lost: amplitude 0.1-0.5x
    within a transverse bin of x or y, tested 2026-12-10), but not k = l = 0
    (when both are transformed), a zero vertical scale or a Nyquist bin (scale 0
    in ndst's numbering). zero False: ndst's default rule (no zero scale).
    dims: the transformed dimensions; a zero frequency (time transformed, link
    elsewhere) is always allowed, as stationary waves have it."""
    flat = power.ravel(order="F")
    cand = np.flatnonzero(mask.ravel(order="F") == 2)
    order = cand[np.argsort(-flat[cand], kind="stable")]
    index = np.unravel_index(order, power.shape, order="F")
    scales = np.vstack([fft_scale_vector(power.shape[d])[index[d]].astype(float)
                        for d in range(3)])
    horizontal = [i for i, d in enumerate(dims) if d in ("x", "y")]
    if zero:
        good = np.ones(scales.shape[1], dtype=bool)
        if "level" in dims:
            good &= scales[dims.index("level")] != 0
        if len(horizontal) == 2:
            good &= np.any(scales[horizontal] != 0, axis=0)
        for d, n_d in enumerate(power.shape):
            if n_d % 2 == 0:
                good &= index[d] != n_d // 2
    else:
        space = [i for i, d in enumerate(dims) if d != "time"]
        good = np.all(scales[space] != 0, axis=0)
        if "time" in dims:  # a zero frequency, but not the Nyquist bin
            i, n_d = dims.index("time"), power.shape[dims.index("time")]
            if n_d % 2 == 0:
                good &= index[i] != n_d // 2
    with np.errstate(divide="ignore"):
        wavelength = np.abs((np.array(power.shape) * spacing)[:, None] / scales)
    if lo is not None:
        good &= np.all(wavelength >= lo[:, None], axis=0)
    if hi is not None:  # a zero scale (infinite wavelength) passes the upper limit
        good &= np.all((wavelength <= hi[:, None]) | (scales == 0), axis=0)
    scales = scales[:, good]
    if n > scales.shape[1]:
        warnings.warn(f"grid_3dp1: only {scales.shape[1]} scales available "
                      f"(n_scales {n}).", UserWarning, stacklevel=4)
    return scales[:, :n]


def _window(vectors, scale, c, spacing=None):
    """ndst's 3-D Gaussian window of one scale (float64). spacing given: a zero
    horizontal scale gets ndst's 'zeroscales' window (on 0, as wide as that of
    scale 1); its mirror is itself."""
    a = b = None
    sizes = np.array([x.size for x in vectors])
    for d, (x, s, ci) in enumerate(zip(vectors, scale, c)):
        if s == 0:
            ga = gb = _zero_scale_window(np.asarray(scale, float)[:, None],
                                         np.array([True, True, False]), sizes,
                                         np.asarray(spacing, float), d, ci)[0]
        else:
            ga = np.exp((-2 * np.pi ** 2) * (ci / s) ** 2 * (x - s) ** 2)
            gb = np.exp((-2 * np.pi ** 2) * (ci / s) ** 2 * (x + s) ** 2)
        a = ga if a is None else np.multiply.outer(a, ga)
        b = gb if b is None else np.multiply.outer(b, gb)
    return a + b


def _assemble(ds, var, opt, c, spacing, dt, n_s, weights, out, flag, link_step):
    from atmosgw.curate.analysis._waves_common import (
        _BOOSTED_COMMENT,
        _HILBERT_COMMENT,
        _HILBERT_NAME,
        FLAG_BITS,
    )
    name = f"{var}_perturbation"
    link = opt["link"]
    units = ds[name].attrs.get("units", "")
    descriptions = {
        "amplitude_voice": ("amplitude of this step's own voice at the chosen "
                            "wavevector, not boosted", units),
        "amplitude_boosted": ("amplitude of this step's own voice at the chosen "
                              "wavevector, Hilbert-boosted (ndst, per step)", units),
        "boost_factor": ("amplitude_boosted / amplitude_voice", "1"),
        "amplitude_hilbert": (_HILBERT_NAME + ", per step", units),
        "amplitude_covarying": ("sqrt(abs(time-averaged cospectrum of adjacent "
                                "steps)) at its peak", units),
        "wavenumber_x": ("wavenumber along x, 1/wavelength, signed (positive: "
                         "phase increases along +x)", "km-1"),
        "wavenumber_y": ("wavenumber along y, 1/wavelength, signed", "km-1"),
        "wavenumber_level": ("vertical wavenumber, 1/wavelength; positive by "
                             "construction (the half-spectrum kept): the other "
                             "signs are relative to it", "km-1"),
        "frequency": ("ground-based frequency, 1/period, signed: positive where "
                      "phase moves along +(wavenumber_x, wavenumber_y, "
                      "wavenumber_level); unambiguous below 1 / (2 dt)", "s-1"),
        "phase_difference": ("phase of the later step minus the earlier at the "
                             f"cospectrum peak, over one {link} step", "rad"),
    }
    if link != "time":
        descriptions["wavenumber_level"] = (
            "vertical wavenumber, 1/wavelength; >= 0 (the signs of the whole "
            "wave flipped where it was not): the other signs are relative to it",
            "km-1")
    linked = {"time": "frequency", "x": "wavenumber_x", "y": "wavenumber_y",
              "level": "wavenumber_level"}[link]
    unit = "s" if link == "time" else "km"
    comment = (f"from the phase of adjacent-step cospectra along {link} "
               f"(Gaussian-averaged along {link}), so not on Fourier bins; "
               f"unambiguous only below 1 / (2 step) = 1 / (2 x {link_step:.6g} "
               f"{unit})")
    result = xr.Dataset()
    for key, values in out.items():
        long_name, unit = descriptions[key]
        attrs = {"long_name": long_name, "units": unit}
        if key.startswith("amplitude"):
            attrs["amplitude_scaled_back"] = "no"
        if key == linked:
            attrs["comment"] = comment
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
        "preset": "grid_3dp1", "matlab_compat": False,
        "options": {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                    for k, v in opt.items()},
        "c_by_dimension": c.tolist(), "variable": var, "waves_per_point": 1,
        "spacing_km": spacing.tolist(), "time_step_s": dt,
        "spacing_order": ["x", "y", "level"], "n_scales_used": int(n_s),
        f"{link}_pairs": "adjacent", "pairs_per_step": [
            int(n) for n in np.count_nonzero(weights, axis=1)],
        "ndst_version": ndst_version, "atmosgw_curate_version": __version__,
    }
    for key in ("instrument", "product", "characterisation", "data", "time_range",
                "source", "gridding"):
        if key in ds.attrs:
            result.attrs[key] = ds.attrs[key]
    result.attrs.update({
        "format": "wave_record_grid_4d", "format_version": 1,
        "preset": "grid_3dp1", "status": "new and preliminary",
        "detrending": ds[name].attrs.get("detrending", ""),
        "analysis": record_json(record),
    })
    return result
