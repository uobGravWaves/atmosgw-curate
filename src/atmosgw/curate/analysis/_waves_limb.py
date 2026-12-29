"""The limb routes of ``analyse_waves`` (analysis/waves.py): ``limb_1d``,
``limb_pairs`` and ``limb_triplets``. Ported from the group's
``gwanalyse_limb.m``.
"""

import itertools
import warnings
from importlib.metadata import PackageNotFoundError, version
from time import perf_counter

import numpy as np
import xarray as xr
from ndst import ndst
from scipy.interpolate import interp1d

from atmosgw.curate import __version__
from atmosgw.curate.analysis import juwavelet_engine
from atmosgw.curate.analysis._waves_common import (
    _BIT,
    _BOOST_COMMENT,
    _HILBERT_NAME,
    FLAG_BITS,
    FLAG_DTYPE,
    _amplitude_attrs,
    _ndst_commit,
    _positive,
    _ratio,
    _resolve_options,
    _spacing_spread,
    record_json,
)
from atmosgw.curate.analysis.detrend import (
    REGULAR_GRID_TOLERANCE,
    _noop,
    _progress,
)
from atmosgw.curate.data import states
from atmosgw.curate.geodesy import haversine

TAPER_DEFAULT_KM = (0.0, 100.0)  # gwanalyse_limb.m TaperLimits, widened to the data
TAPER_LATTICE_TOLERANCE = 1e-6  # of a level step: (top - bottom) / dz is whole


# supporting functions: input


def _prepare(ds, var, pairs):
    """Check the Dataset; return float64 [profile x level] tp (0 where NaN),
    missing (NaN or filled), dz (km per profile) and, for pairs, latitude,
    longitude, time.
    """
    if ds.attrs.get("format") != "profile":
        raise ValueError("analyse_waves needs a limb 'profile' Dataset from "
                         "load_limb_sounders, grid_limb_sounders and detrend.")
    name = f"{var}_perturbation"
    need = [name, "altitude"] + (["latitude", "longitude", "time"] if pairs else [])
    absent = [n for n in need if n not in ds]
    if absent:
        raise ValueError(f"missing {', '.join(absent)}: run analysis.detrend "
                         "first.")
    dims = ("profile", "level")
    pert = np.asarray(ds[name].transpose(*dims).values, dtype=np.float64)
    n_prof = pert.shape[0]  # (0 on a day with no data: nothing to check)
    alt = np.asarray(ds["altitude"].transpose(*dims).values, dtype=np.float64)

    # regular, ascending levels (no regridding here)
    spread, _ = _spacing_spread(ds, dims, "level")
    if spread is not None and np.isfinite(spread) and not abs(spread) < \
            REGULAR_GRID_TOLERANCE:
        raise ValueError(
            f"analyse_waves needs evenly spaced levels, but the spacing of "
            f"altitude varies by {100 * abs(spread):.2g} % (std / mean of the "
            f"steps; regular: below {100 * REGULAR_GRID_TOLERANCE:g} %). Grid "
            "the data on regular heights with grid_limb_sounders (an even "
            "height_scale) before detrend; nothing is regridded here.")
    with np.errstate(invalid="ignore"):
        dz = np.array([np.nanmean(np.diff(a)) if np.isfinite(np.diff(a)).any()
                       else np.nan for a in alt])
    if n_prof and np.nanmean(dz) <= 0:
        raise ValueError("the levels are in descending height order: reverse "
                         "the level dimension first.")
    if pairs and n_prof:  # pairs combine spectra by level index: one height grid
        with warnings.catch_warnings(), np.errstate(invalid="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)  # (all-NaN levels)
            offset = np.nanmax(np.abs(alt - np.nanmedian(alt, axis=0)))
        if offset > REGULAR_GRID_TOLERANCE * np.nanmean(np.abs(dz)):
            raise ValueError(
                f"'limb_pairs' needs every profile on the same heights, but "
                f"altitude differs between profiles by up to {offset:.3g} km at "
                "a level. Grid with grid_limb_sounders first.")

    # missing (flagged in the output): NaN, or filled (detrend fill_nan, the
    # nadir gridder's fill_gaps); the transform gets 0 only where there is no
    # value, so a linear fill enters it (a zero fill is 0 either way)
    no_value = ~np.isfinite(pert)
    missing = no_value.copy()
    flag_name = f"{name}_flag"
    if flag_name in ds:
        flag = np.asarray(ds[flag_name].transpose(*dims).values)
        missing |= states.has_state(flag, "filled")
    tp = np.where(no_value, 0.0, pert)

    data = {"tp": tp, "missing": missing, "dz": dz, "altitude": alt}
    if pairs:
        data["latitude"] = np.asarray(ds["latitude"].transpose(*dims).values, float)
        data["longitude"] = np.asarray(ds["longitude"].transpose(*dims).values, float)
        data["time"] = np.asarray(ds["time"].transpose(*dims).values)
    else:
        for n in ("latitude", "longitude", "time"):
            if n in ds:
                data[n] = np.asarray(ds[n].transpose(*dims).values)
    return data


def _taper(data, opt, set_name):
    """PadandTaper of gwanalyse_limb.m, in place. Adds data["core"] (original
    levels), data["count"] (levels counted for min_valid_levels; legacy: the
    whole extended profile, as MATLAB) and data["taper_levels"] (below, above,
    ramp; None without taper).
    """
    tp = data["tp"]
    n_prof, n_lev = tp.shape
    data["core"] = data["count"] = slice(0, n_lev)
    data["taper_levels"] = None
    if opt["taper"] is False or n_prof == 0:
        return
    # as MATLAB: altitudes filled linearly along each profile, their range, mean step
    alt = _fill_linear(data["altitude"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # (all-NaN profiles)
        low, high = np.nanmin(alt), np.nanmax(alt)
        dz = np.nanmean(np.diff(alt, axis=1))
        mean_alt = np.nanmean(data["altitude"], axis=0)
    if not (np.isfinite(dz) and dz > 0):
        raise ValueError("taper needs at least two finite altitudes in a profile.")
    if opt["taper"] is True:  # MATLAB's default TaperLimits
        bottom = min(TAPER_DEFAULT_KM[0], np.nanmin(mean_alt))
        top = max(TAPER_DEFAULT_KM[1], np.nanmax(mean_alt))
    else:
        bottom, top = (float(v) for v in opt["taper"])
    # the tapered length depends on the limits and dz only, so that profiles of
    # different height ranges tapered to the same limits share their voices; the
    # data sit at the nearest level (MATLAB rounds each side up instead, which
    # gives the same counts when the levels lie on the limits' lattice). A limit
    # within the data is widened to the data (MATLAB fails there).
    bottom, top = min(bottom, low), max(top, high)
    n_span = int(np.floor((top - bottom) / dz + TAPER_LATTICE_TOLERANCE)) + 1
    below = max(int(np.floor((low - bottom) / dz + 0.5)), 0)
    above = max(n_span - n_lev - below, 0)
    ramp = int(np.floor(float(opt["taper_length_km"]) / dz + 0.5))  # MATLAB round
    ramp += 1 - ramp % 2  # make_odd: an even number goes up by one (0 -> 1)
    weight = np.linspace(1, 0, ramp + 2)[1:-1]
    n_ext = below + n_lev + above
    ext = np.zeros((n_prof, n_ext))
    ext[:, below:below + n_lev] = tp
    first, last = below, below + n_lev - 1
    for i in range(1, ramp + 1):
        if first - i >= 0:
            ext[:, first - i] = ext[:, first] * weight[i - 1]
        if last + i < n_ext - 1:  # (as MATLAB: never the very top level)
            ext[:, last + i] = ext[:, last] * weight[i - 1]
    data["tp"] = ext
    data["core"] = slice(below, below + n_lev)
    data["count"] = slice(0, n_ext) if set_name == "legacy" else data["core"]
    data["taper_levels"] = [below, above, ramp]


def _fill_linear(alt):
    """alt [profile x level] with NaN filled linearly along level (MATLAB
    fillmissing 'linear'); profiles with fewer than 2 values unchanged.
    """
    out = np.array(alt, dtype=np.float64)
    index = np.arange(out.shape[1])
    for row in out:
        good = np.isfinite(row)
        if 2 <= good.sum() < row.size:
            row[~good] = interp1d(index[good], row[good],
                                  fill_value="extrapolate")(index[~good])
    return out


def _choose_voices(opt, n_lev):
    """The scales (cycles over the padded profile) every profile is
    transformed with."""
    n_pad = n_lev + 2 * int(opt["pad"])
    scales = opt["scales"]
    if isinstance(scales, str):
        if scales == "all":
            return np.arange(1, n_pad // 2 + 1, dtype=float)
        if scales == "unpadded":  # 1:1:size(Alt,2)/2, of the unpadded length
            return np.arange(1, np.floor(n_lev / 2) + 1, dtype=float)
        raise ValueError(f"scales is {scales!r}; use 'all', 'unpadded' or an array.")
    return np.asarray(scales, dtype=float).ravel()


# supporting functions: transform


def _transform(tp, dz, scales, opt, boost, core=None, count=None):
    """ndst of one padded profile, or None if not analysed. core: levels returned;
    count: levels counted for min_valid_levels. Returns ST [scale x level],
    freqs (km^-1) and the dominant voice's C, A, F1 [level].
    """
    pad = int(opt["pad"])
    core = core or slice(0, tp.size)
    n_valid = np.count_nonzero(np.abs(tp[count or slice(None)]) > 0)
    if not np.isfinite(dz) or n_valid < opt["min_valid_levels"]:
        return None
    if opt.get("engine") == "juwavelet":
        st = juwavelet_engine.transform(np.pad(tp, pad), dz, scales, opt["dj"],
                                        boost)
        cut = slice(pad + core.start, pad + core.stop)
        return {k: v if k == "freqs" else v[..., cut] for k, v in st.items()}
    args = [np.pad(tp, pad), scales, [dz], [opt["c"]]]
    if not boost:
        args.append("noboost")
    if opt["min_wavelength_km"] is not None:
        args += ["minwavelengths", [opt["min_wavelength_km"]]]
    if opt["max_wavelength_km"] is not None:
        args += ["maxwavelengths", [opt["max_wavelength_km"]]]
    st = ndst(*args)
    cut = slice(pad + core.start, pad + core.stop)  # remove zero-padding and taper
    return {"ST": st["ST"][:, cut], "freqs": np.asarray(st["freqs"])[0],
            "C": st["C"][0, cut], "A": st["A"][0, cut], "F1": st["F1"][0, cut],
            "HA": st["HA"][0, cut]}


def _unboosted(voice):
    """A boosted _transform result with C, A and F1 of the same voice before boosting,
    from the spectrum ST (never boosted): as a run without boosting, bit for bit.
    """
    size = np.abs(voice["ST"])
    best = np.argmax(size, axis=0)  # (the first of equal voices, as ndst)
    level = np.arange(best.size)
    return {**voice, "C": voice["ST"][best, level], "A": size[best, level],
            "F1": voice["freqs"][best]}


def _new_spectra(opt, n_prof, n_lev):
    """Storage for full_spectrum (None without it): transforms [profile x level x
    scale] and frequencies [profile x scale]; NaN for unanalysed profiles.
    """
    if not opt["full_spectrum"]:
        return None
    return {"n_prof": n_prof, "n_lev": n_lev, "spectrum": None, "freqs": None}


_GRID_ERROR = ("full_spectrum needs one frequency grid for all profiles, but the "
               "level spacing differs between profiles.")


def _add_spectrum(spectra, i, voice):
    """Store profile i's transform (ST [scale x level], as ndst: not conjugated)."""
    if spectra is None:
        return
    n_scale = voice["ST"].shape[0]
    if spectra["spectrum"] is None:
        spectra["spectrum"] = np.full((spectra["n_prof"], spectra["n_lev"], n_scale),
                                      complex(np.nan, np.nan), np.complex64)
        spectra["freqs"] = np.full((spectra["n_prof"], n_scale), np.nan)
    if spectra["freqs"].shape[1] != n_scale:
        raise ValueError(_GRID_ERROR)
    spectra["spectrum"][i] = voice["ST"].T
    spectra["freqs"][i] = voice["freqs"]


def _spectrum_result(spectra):
    """spectrum_real, spectrum_imag [profile x level x scale] and wavenumbers
    [scale] (km^-1); profiles must share one frequency grid (1e-6 relative).
    """
    if spectra is None:
        return {}
    if spectra["spectrum"] is None:  # no profile analysed: no scales known
        spectrum = np.full((spectra["n_prof"], spectra["n_lev"], 0), np.nan,
                           np.complex64)
        return {"spectrum_real": spectrum.real, "spectrum_imag": spectrum.imag,
                "spectrum_wavenumber": np.zeros(0)}
    freqs = spectra["freqs"]
    analysed = np.isfinite(freqs).all(axis=1)
    wavenumber = freqs[analysed].mean(axis=0)
    if not np.allclose(freqs[analysed], wavenumber, rtol=1e-6, atol=0):
        raise ValueError(_GRID_ERROR)
    spectrum = spectra["spectrum"]
    return {"spectrum_real": spectrum.real, "spectrum_imag": spectrum.imag,
            "spectrum_wavenumber": wavenumber}


def _findpeaks(y):
    """Local maxima of y as MATLAB findpeaks (defaults): never the ends or next to
    a NaN; a flat peak gives its first point.
    """
    yt = np.concatenate(([np.nan], y, [np.nan]))  # bookended by NaN, as MATLAB
    finite = np.isfinite(yt)
    # keep the first of any run of equal values (and of NaNs)
    keep = np.concatenate(([0], 1 + np.flatnonzero(
        (yt[:-1] != yt[1:]) & (finite[:-1] | finite[1:]))))
    with np.errstate(invalid="ignore"):
        rise = np.sign(np.diff(yt[keep]))
        top = 1 + np.flatnonzero(np.diff(rise) < 0)
    return keep[top] - 1


def _choose_peaks(size, n_waves, rule):
    """Scale indices [n_waves x level] of the waves in size [scale x level] (NaN
    never chosen; -1: none). One wave: the largest (first on ties).
    """
    choosable = np.where(np.isnan(size), -1.0, size)
    largest = np.argmax(choosable, axis=0)
    if n_waves == 1:
        return largest[None, :]
    index = np.full((n_waves, size.shape[1]), -1)
    for j in range(size.shape[1]):
        column = size[:, j]
        peaks = _findpeaks(column)
        peaks = peaks[np.argsort(-column[peaks], kind="stable")]
        if rule == "consistent":
            peaks = np.concatenate(([largest[j]], peaks[peaks != largest[j]]))
        peaks = peaks[:n_waves]
        index[:len(peaks), j] = peaks
    return index


# supporting functions: limb_1d


def _single(data, scales, opt, faithful, say=_noop):
    """limb_1d: the dominant voice per profile and level, unboosted and (with
    boost) boosted. Wavenumber, phase and peaks from the boosted transform in
    the legacy set, else the unboosted one.
    """
    tp, missing = data["tp"], data["missing"]
    n_prof, n_lev = missing.shape
    n_waves = opt["n_waves"]
    shape = (n_prof, n_lev) if n_waves == 1 else (n_prof, n_lev, n_waves)
    amp = np.full(shape, np.nan)
    amp_dominant = np.full((n_prof, n_lev), np.nan)
    amp_boosted = np.full((n_prof, n_lev), np.nan)
    hilbert = np.full((n_prof, n_lev), np.nan)  # (ndst only)
    wavenumber = np.full(shape, np.nan)
    phase = np.full(shape, np.nan)
    flag = np.zeros(shape, dtype=FLAG_DTYPE)
    flag[missing] |= _BIT["input_missing_or_filled"]
    spectra = _new_spectra(opt, n_prof, n_lev)
    level = np.arange(n_lev)
    began = perf_counter()
    for i in range(n_prof):
        voice = _transform(tp[i], data["dz"][i], scales, opt, opt["boost"],
                           data["core"], data["count"])
        if voice is None:
            flag[i] |= _BIT["not_analysed"]
            _progress(say, "profiles", i + 1, n_prof, began)
            continue
        boosted = voice if opt["boost"] else None
        plain = _unboosted(voice) if opt["boost"] else voice
        voice = boosted if faithful else plain
        _add_spectrum(spectra, i, voice)
        if "HA" in voice:
            hilbert[i] = voice["HA"]
        a = plain["A"].astype(np.float64)
        amp_dominant[i] = a
        if n_waves == 1 and opt["drop_first_scale"]:
            # the strongest voice but the first (longest) scale, as wave 1 of
            # n_waves > 1 with the largest voice (2026-12-11: was ignored here)
            size = np.abs(voice["ST"]).astype(np.float64)
            size[0] = -1.0
            best = np.argmax(size, axis=0)
            s = voice["ST"][best, level]
            peak = size[best, level] > 0
            amp[i] = np.where(size[best, level] >= 0, np.abs(s), np.nan)
            wavenumber[i] = np.where(peak, voice["freqs"][best], np.nan)
            phase[i] = np.where(peak, np.angle(s), np.nan)
            flag[i, ~peak] |= _BIT["no_peak"]
        elif n_waves == 1:
            amp[i] = a
            peak = _positive(voice["A"])
            wavenumber[i] = np.where(peak, voice["F1"], np.nan)
            phase[i] = np.where(peak, np.angle(voice["C"]), np.nan)
            flag[i, ~peak] |= _BIT["no_peak"]
        else:  # several waves: chosen among the voices of ST [scale x level]
            size = np.abs(voice["ST"]).astype(np.float64)
            if opt["drop_first_scale"]:
                size[0] = np.nan
            index = _choose_peaks(size, n_waves, opt["peak_rule"]).T  # [level x wave]
            found = index >= 0
            safe = np.where(found, index, 0)
            s = voice["ST"][safe, level[:, None]]
            peak = found & (size[safe, level[:, None]] > 0)
            amp[i] = np.where(found, np.abs(s), np.nan)
            wavenumber[i] = np.where(peak, voice["freqs"][safe], np.nan)
            phase[i] = np.where(peak, np.angle(s), np.nan)
            flag[i][~peak] |= _BIT["no_peak"]
        # an amplitude that is 0 or NaN is always flagged, values kept (several
        # waves: the dominant voice's amplitudes, flagged in every wave)
        bad = ~_positive(a)
        if boosted is not None:
            amp_boosted[i] = boosted["A"]
            bad |= ~_positive(boosted["A"])
        flag[i, bad] |= _BIT["no_peak"]
        _progress(say, "profiles", i + 1, n_prof, began)
    out = {"amplitude_voice": amp}
    if opt["boost"]:
        out["amplitude_boosted"] = amp_boosted
        out["boost_factor"] = _ratio(amp_boosted, amp_dominant)
    if opt.get("engine") != "juwavelet":
        out["amplitude_hilbert"] = hilbert
    out.update(wavenumber_level=wavenumber, phase=phase, wave_flag=flag)
    out.update(_spectrum_result(spectra))
    for n in ("latitude", "longitude", "time", "altitude"):  # the input's
        if n in data:
            out[n] = data[n]
    return out


# supporting functions: limb_pairs


def _pairs(data, scales, opt, say=_noop):
    """limb_pairs: the cospectrum of adjacent profiles (a = i, b = i + 1)."""
    tp, missing = data["tp"], data["missing"]
    n_prof, n_lev = missing.shape
    n_pair = max(n_prof - 1, 0)
    n_waves = opt["n_waves"]
    shape = (n_pair, n_lev) if n_waves == 1 else (n_pair, n_lev, n_waves)
    names = ("amplitude_voice", "amplitude_voice_b", "amplitude_covarying",
             "wavenumber_level", "phase_difference", "wavenumber_link")
    out = {n: np.full(shape, np.nan) for n in names}
    flag = np.zeros(shape, dtype=FLAG_DTYPE)
    spectra = _new_spectra(opt, n_prof, n_lev)

    def transform(i):  # profile i, its spectrum stored if wanted
        spec = _transform(tp[i], data["dz"][i], scales, opt, False, data["core"],
                          data["count"])
        if spec is not None:
            _add_spectrum(spectra, i, spec)
        return spec

    # geometry of every pair: separation (km), time difference (s)
    lat, lon, time = data["latitude"], data["longitude"], data["time"]
    separation = np.full((n_pair, n_lev), np.nan)
    time_difference = np.full((n_pair, n_lev), np.nan)
    if n_pair:
        separation = haversine(lat[:-1], lon[:-1], lat[1:], lon[1:])
        step = time[1:] - time[:-1]  # timedelta64, NaT where a time is missing
        time_difference = np.where(np.isnat(step), np.nan,
                                   step / np.timedelta64(1, "us") / 1e6)
        flag[missing[:-1] | missing[1:]] |= _BIT["input_missing_or_filled"]

    previous = transform(0) if n_prof else None
    level = np.arange(n_lev)
    # per-level geometry, broadcast against waves when there are several
    sep = separation if n_waves == 1 else separation[..., None]
    began = perf_counter()
    for p in range(n_pair):  # pair (p, p + 1)
        this = transform(p + 1)
        spec_a, spec_b = previous, this
        previous = this
        if spec_a is None or spec_b is None:
            flag[p] |= _BIT["not_analysed"]
            _progress(say, "pairs", p + 1, n_pair, began)
            continue

        # 3 combine: cospectrum S_a conj(S_b); 4 select: the largest peak(s)
        cospectrum = spec_a["ST"] * np.conj(spec_b["ST"])  # [scale x level]
        size, index = _pair_peaks(cospectrum, opt)  # index [wave x level]
        found = index >= 0
        peak = np.where(found, index, 0)
        s_a, s_b = spec_a["ST"][peak, level], spec_b["ST"][peak, level]
        has_peak = found & (size[peak, level] > 0)
        nan = ~found
        if n_waves == 1:  # [level]
            s_a, s_b, peak, has_peak, nan = s_a[0], s_b[0], peak[0], has_peak[0], nan[0]
        else:  # [level x wave]
            s_a, s_b, peak, has_peak, nan = s_a.T, s_b.T, peak.T, has_peak.T, nan.T
        flag[p][~has_peak] |= _BIT["no_peak"]

        # 5 measure (NaN where a wave is missing)
        out["amplitude_voice"][p] = np.where(nan, np.nan, np.abs(s_a))
        out["amplitude_voice_b"][p] = np.where(nan, np.nan, np.abs(s_b))
        out["amplitude_covarying"][p] = np.where(
            nan, np.nan, np.sqrt(np.abs(s_a * np.conj(s_b))))
        out["wavenumber_level"][p] = np.where(has_peak, spec_a["freqs"][peak], np.nan)
        # phase of b minus phase of a (the voices are not conjugated)
        dphi = np.angle(np.conj(s_a) * s_b).astype(np.float64)
        out["phase_difference"][p] = np.where(has_peak, dphi, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            k_link = dphi / (2 * np.pi) / sep[p]
        out["wavenumber_link"][p] = np.where(has_peak & (sep[p] > 0), k_link, np.nan)
        small = has_peak & (np.abs(dphi / (2 * np.pi)) < opt["min_phase_cycles"])
        flag[p][small] |= _BIT["phase_difference_too_small"]

        # screening of the link: flag, never remove
        if opt["check_link"]:
            with np.errstate(invalid="ignore"):
                bad = (np.abs(time_difference[p]) > opt["max_time_s"]) | (
                    separation[p] > opt["max_distance_km"])
                # unknown or zero geometry where both profiles have data is a
                # bad link too (NaN fails no comparison; MATLAB let it pass).
                # Where data are missing the level is already input_missing and
                # is not counted, so short profiles do not fail min_fraction
                unknown = (~np.isfinite(time_difference[p])
                           | ~np.isfinite(separation[p]) | ~(separation[p] > 0))
                bad = bad | (unknown & ~(missing[p] | missing[p + 1]))
            flag[p, bad] |= _BIT["link_too_far_or_late"]
            if np.count_nonzero(bad) / n_lev > 1 - opt["min_fraction"]:
                flag[p] |= _BIT["too_few_linked_levels"]
        _progress(say, "pairs", p + 1, n_pair, began)

    out.update(separation=separation, time_difference=time_difference,
               wave_flag=flag)
    out.update(_spectrum_result(spectra))
    lat_mid, lon_mid = _midpoint(lat[:-1], lon[:-1], lat[1:], lon[1:])
    out["latitude"], out["longitude"] = lat_mid, lon_mid
    out["time"] = time[:-1] + (time[1:] - time[:-1]) // 2
    out["altitude"] = 0.5 * (data["altitude"][:-1] + data["altitude"][1:])
    return out


def _pair_peaks(cospectrum, opt):
    """abs(cospectrum) (float64) and scale indices [n_waves x level] (-1: none) of
    the waves of a cospectrum [scale x level]. Shared with the noise floor so it
    picks the same waves.
    """
    n_waves = opt["n_waves"]
    size = np.abs(cospectrum).astype(np.float64)
    # MATLAB's findpeaks runs on sqrt(abs()) in single precision, whose
    # rounding can make neighbouring values equal: use the same numbers
    search = np.sqrt(np.abs(cospectrum)).astype(np.float64) if (
        n_waves > 1 and opt["peak_rule"] == "findpeaks") else size.copy()
    if opt["drop_first_scale"]:
        search[0] = np.nan  # never chosen
    # one wave: the first maximum on ties, as MATLAB max
    return size, _choose_peaks(search, n_waves, opt["peak_rule"])


# supporting functions: limb_triplets (groups of 3+ profiles; analysis/_groups.py)

_GROUP_DESCRIPTIONS = {
    "amplitude_voice": ("amplitude of each member's voice at the chosen wave, not "
                        "boosted", None),
    "amplitude_covarying": ("geometric mean of the members' voice amplitudes", None),
    "amplitude_covarying_max": ("largest sqrt(abs(S_a conj(S_b))) over member "
                                "pairs (Alexander 2015: the larger arm)", None),
    "amplitude_voice_max": ("largest member voice amplitude (Schmidt et al. "
                            "2016)", None),
    "wavenumber_level": ("vertical wavenumber, 1/wavelength, positive by "
                         "construction (per_profile: 1 / mean member wavelength)",
                         "km-1"),
    "phase": ("phase of each member's voice", "rad"),
    "wavenumber_east": ("eastward wavenumber fitted to the members' phases, "
                        "1/wavelength, relative to a positive wavenumber_level "
                        "[C-R16]", "km-1"),
    "wavenumber_north": ("northward wavenumber, as wavenumber_east", "km-1"),
    "wavenumber_east_uncertainty": ("1-sigma of wavenumber_east from "
                                    "phase_error_deg (and mixed_phase_error_deg "
                                    "for groups of several instruments) [C-R16]",
                                    "km-1"),
    "wavenumber_north_uncertainty": ("1-sigma of wavenumber_north", "km-1"),
    "wavenumber_horizontal_uncertainty": ("1-sigma of the horizontal "
                                          "wavenumber magnitude", "km-1"),
    "separation": ("great-circle distance of each member pair", "km"),
    "time_difference": ("time of the later minus the earlier-listed member of "
                        "each pair", "s"),
    "unwrapped_baselines": ("member pairs whose fitted phase change exceeds pi "
                            "(the smallest-|k| solution needed a whole cycle "
                            "added; normal for obtuse triangles)", "1"),
    "smallest_angle": ("smallest interior angle of the members' triangle "
                       "(groups of 4+: of their best triangle)", "degrees"),
    "latitude": ("latitude of the members' centroid", "degrees_north"),
    "longitude": ("longitude of the members' centroid", "degrees_east"),
    "altitude": ("mean altitude of the members", "km"),
    "wavelength_spread": ("largest minus smallest member vertical wavelength "
                          "(wave_match per_profile)", "km"),
    "fit_residual": ("rms over member pairs of the phase misfit of the fitted "
                     "wavevector (groups of 4+)", "degrees"),
    "wavenumber_east_subsets": ("wavenumber_east of each triplet within the "
                                "group", "km-1"),
    "wavenumber_north_subsets": ("wavenumber_north of each triplet within the "
                                 "group", "km-1"),
}


def _analyse_triplets(ds, var, options, say, start):
    """limb_triplets (see analyse_waves): groups of 3+ profiles."""
    from atmosgw.curate.analysis import _groups

    options = dict(options)
    group_opt = _groups.resolve_group_options(options)
    options.pop("boost", None)  # (no boosted amplitude for groups)
    opt = _resolve_options("limb_pairs", "default", options)
    if opt["n_waves"] != 1 or opt["full_spectrum"]:
        raise ValueError("limb_triplets finds one wave per level, without "
                         "full_spectrum.")
    opt.update(group_opt, boost=False)
    data = _prepare(ds, var, True)
    n_prof, n_lev = data["tp"].shape
    _taper(data, opt, "default")
    scales = _choose_voices(opt, data["tp"].shape[1])
    say(f"--> Analysing waves: limb_triplets on {var}, {n_prof} profiles x "
        f"{n_lev} levels, {scales.size} scales")

    def transform(i):
        return _transform(data["tp"][i], data["dz"][i], scales, opt, False,
                          data["core"], data["count"])

    def choose(size):
        size = np.asarray(size, dtype=np.float64).copy()
        if opt["drop_first_scale"]:
            size[0] = np.nan
        return _choose_peaks(size, 1, opt["peak_rule"])[0]

    out, groups = _groups.analyse_groups(data, scales, opt, ds, transform, choose,
                                         say)
    name = f"{var}_perturbation"
    units = ds[name].attrs.get("units", "")
    n_grp, size = groups.shape
    result = xr.Dataset()
    for key, values in out.items():
        if key == "wave_flag":
            bits = FLAG_BITS + _groups.GROUP_BITS
            result[key] = (("group", "level"), values, {
                "long_name": "wave flags (bit mask)",
                "flag_masks": np.array([b for _, b in bits], dtype=FLAG_DTYPE),
                "flag_meanings": " ".join(n for n, _ in bits),
                "comment": "values are kept, not set to NaN, where a test fails"})
            continue
        if key == "time":
            result[key] = (("group", "level"), values)
            continue
        extra = {"separation": "member_pair", "time_difference": "member_pair",
                 "amplitude_voice": "member", "phase": "member",
                 "wavenumber_east_subsets": "subset",
                 "wavenumber_north_subsets": "subset"}.get(key)
        dims = ("group", "level") + ((extra,) if extra else ())
        long_name, unit = _GROUP_DESCRIPTIONS[key]
        attrs = {"long_name": long_name, "units": units if unit is None else unit}
        if key.startswith("amplitude"):
            attrs["amplitude_kind"] = "voice"
        dtype = np.float64 if key in ("latitude", "longitude", "altitude") \
            else np.float32
        result[key] = (dims, np.asarray(values, dtype=dtype), attrs)
    result["profile_index"] = (("group", "member"), groups + 1, {
        "long_name": "members of each group, 1-based positions in the input"})
    pairs = list(itertools.combinations(range(1, size + 1), 2))
    result["member_pair_a"] = (("member_pair",), np.array([a for a, _ in pairs]),
                               {"long_name": "first member of each pair"})
    result["member_pair_b"] = (("member_pair",), np.array([b for _, b in pairs]),
                               {"long_name": "second member of each pair"})
    if "instrument" in ds:
        inst = np.asarray(ds["instrument"].values).astype(str)
        mix = ["+".join(sorted(inst[g])) for g in groups] if n_grp else []
        result["instruments"] = (("group",), np.array(mix, dtype=object), {
            "long_name": "instruments of the members, sorted"})
    record = {
        "preset": "limb_triplets", "matlab_compat": False,
        "options": _groups._jsonable({k: (v.tolist() if isinstance(v, np.ndarray)
                                          else v) for k, v in opt.items()}),
        "variable": var, "scales_used": [float(scales[0]), float(scales[-1]),
                                         int(scales.size)],
        "group_size": int(size), "n_groups": int(n_grp),
        "sign_note": "wavenumber_east/north are relative to a positive "
                     "wavenumber_level (positive-frequency voices); "
                     "wave_parameters assumes upward propagation [C-R7]",
        "ndst_commit": _ndst_commit(), "atmosgw_curate_version": __version__,
    }
    for key in ("instrument", "product", "characterisation", "data", "time_range",
                "source"):
        if key in ds.attrs:
            result.attrs[key] = ds.attrs[key]
    result.attrs.update({
        "format": "wave_record", "format_version": 1, "preset": "limb_triplets",
        "status": "established; interfaces may change",
        "detrending": ds[name].attrs.get("detrending", ds.attrs.get("detrending", "")),
        "analysis": record_json(record),
    })
    say(f"--> Wave analysis done in {perf_counter() - start:.1f} s")
    return result


def _midpoint(lat1, lon1, lat2, lon2):
    """Midpoint of two points on a sphere (mean of the unit vectors), degrees."""
    xyz = []
    for lat, lon in ((lat1, lon1), (lat2, lon2)):
        p, q = np.deg2rad(lat), np.deg2rad(lon)
        xyz.append(np.stack([np.cos(p) * np.cos(q), np.cos(p) * np.sin(q),
                             np.sin(p)]))
    x, y, z = xyz[0] + xyz[1]
    return np.rad2deg(np.arctan2(z, np.hypot(x, y))), np.rad2deg(np.arctan2(y, x))


# supporting functions: output


def _assemble(ds, var, preset, set_name, opt, scales, data, out_vars, dims):
    name = f"{var}_perturbation"
    units = ds[name].attrs.get("units", "")
    meaning = " ".join(n for n, _ in FLAG_BITS)
    masks = np.array([b for _, b in FLAG_BITS], dtype=FLAG_DTYPE)
    descriptions = {
        "amplitude_voice": ("amplitude of the dominant voice, not boosted", units),
        "amplitude_voice_b": ("amplitude of the dominant voice, second profile, "
                              "not boosted", units),
        "amplitude_boosted": ("amplitude of the dominant voice, Hilbert-boosted",
                              units),
        "boost_factor": ("amplitude_boosted / amplitude_voice", "1"),
        "amplitude_hilbert": (_HILBERT_NAME, units),
        "amplitude_covarying": ("sqrt(abs(S_a conj(S_b))) at the cospectrum peak",
                                units),
        "wavenumber_level": ("vertical wavenumber of the dominant voice, "
                             "1/wavelength, positive by construction", "km-1"),
        "phase": ("phase of the dominant voice", "rad"),
        "phase_difference": ("phase of profile b minus phase of profile a at "
                             "the peak", "rad"),
        "wavenumber_link": ("horizontal wavenumber along the line from a to b, "
                            "phase_difference / (2 pi separation); PRELIMINARY "
                            "sign: positive when the phase increases from a "
                            "to b", "km-1"),
        "separation": ("great-circle distance between the profiles", "km"),
        "time_difference": ("time of profile b minus time of profile a", "s"),
        "latitude": ("latitude", "degrees_north"),
        "longitude": ("longitude", "degrees_east"),
        "altitude": ("altitude", "km"),
        "spectrum_real": ("real part of each profile's S-transform (ndst, not "
                          "conjugated)", units),
        "spectrum_imag": ("imaginary part of each profile's S-transform (ndst, "
                          "not conjugated)", units),
        "spectrum_wavenumber": ("vertical wavenumber of each scale of the "
                                "spectrum, 1/wavelength", "km-1"),
    }
    spectrum_dims = ("profile", "level", "scale")
    result = xr.Dataset()
    for key, values in out_vars.items():
        if key.startswith("spectrum_"):
            long_name, unit = descriptions[key]
            var_dims = ("scale",) if key == "spectrum_wavenumber" else spectrum_dims
            dtype = np.float64 if key == "spectrum_wavenumber" else np.float32
            result[key] = (var_dims, np.asarray(values, dtype=dtype),
                           {"long_name": long_name, "units": unit})
            continue
        var_dims = dims + ("wave",) if np.ndim(values) == 3 else dims
        if key == "wave_flag":
            result[key] = (var_dims, values, {
                "long_name": "wave flags (bit mask)", "flag_masks": masks,
                "flag_meanings": meaning,
                "comment": "bits map the MATLAB FailReason codes; values are "
                           "kept, not set to NaN, where a test fails"})
        elif key == "time":
            result[key] = (dims, values)
        else:
            long_name, unit = descriptions[key]
            attrs = {"long_name": long_name, "units": unit}
            if key.startswith("amplitude"):
                attrs.update(_amplitude_attrs(key))
            elif key.startswith("boost_factor"):
                attrs["comment"] = _BOOST_COMMENT
            dtype = np.float64 if key in ("latitude", "longitude", "altitude",
                                          "separation") else np.float32
            result[key] = (var_dims, np.asarray(values, dtype=dtype), attrs)
    if "wave" in result.dims:
        result = result.assign_coords(wave=("wave", np.arange(
            1, result.sizes["wave"] + 1, dtype=np.int64), {
                "long_name": "wave number at the point, 1 the strongest (see "
                             "the analysis attribute's peak_rule)"}))
    if "profile" in result.dims and "profile" in ds.coords and \
            result.sizes["profile"] == ds.sizes["profile"] and "profile" not in dims:
        result = result.assign_coords(profile=ds["profile"])  # (the spectrum's)
    if preset == "limb_pairs":
        n_pair = result.sizes["pair"]
        result["profile_a"] = (("pair",), np.arange(1, n_pair + 1, dtype=np.int64),
                               {"long_name": "first profile of the pair, 1-based "
                                             "position in the input"})
        result["profile_b"] = (("pair",), np.arange(2, n_pair + 2, dtype=np.int64),
                               {"long_name": "second profile of the pair, 1-based "
                                             "position in the input"})
    for dim in dims:  # (the input's coordinates, where it has them)
        if dim in ds.coords and dim in result.dims and \
                result.sizes[dim] == ds.sizes[dim]:
            result = result.assign_coords({dim: ds[dim]})

    try:
        ndst_version = version("ndst")
    except PackageNotFoundError:
        ndst_version = None
    spacing = [None, None]  # (no profiles)
    if data["dz"].size:
        spacing = [float(np.nanmin(data["dz"])), float(np.nanmax(data["dz"]))]
    record = {
        "preset": preset, "matlab_compat": set_name == "legacy",
        "options": {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                    for k, v in opt.items()},
        "boost": bool(opt["boost"]),
        "variable": var, "scales_used": [float(scales[0]), float(scales[-1]),
                                         int(scales.size)],
        "level_spacing_km": spacing,
        "waves_per_point": int(opt["n_waves"]),
        "taper_levels_below_above_ramp": data.get("taper_levels"),
        "ndst_version": ndst_version,
        "ndst_commit": _ndst_commit(), "atmosgw_curate_version": __version__,
    }
    for key in ("instrument", "product", "characterisation", "data", "time_range",
                "source"):
        if key in ds.attrs:
            result.attrs[key] = ds.attrs[key]
    result.attrs.update({
        "format": "wave_record", "format_version": 1, "preset": preset,
        "status": "established; interfaces may change",
        "detrending": ds[name].attrs.get("detrending", ds.attrs.get("detrending", "")),
        "analysis": record_json(record),
    })
    return result
