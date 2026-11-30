"""
Measure waves in detrended limb profiles with the Stockwell transform (preliminary).

``analyse_waves(ds, preset)`` takes the output of ``analysis.detrend`` and
S-transforms each profile along ``level`` with the ``ndst`` package, then
measures the dominant wave at every level: its amplitude and its vertical
wavenumber and, for the adjacent-profile pairs of Alexander et al. (2008), the
horizontal wavenumber along the line between the two profiles. It is signal
processing only: no gravity, buoyancy frequency, density, east/north rotation
or upward-propagation sign flip. Wavenumbers are reported as measured, as
1/wavelength in km^-1; turning them into wavelengths, directions, energy and
momentum flux is the job of a later step.

Inputs and outputs
------------------
``analyse_waves(ds, preset, var=None, **options)`` -> a new ``xarray.Dataset``
(the input is not altered).

``ds``: a "profile" Dataset (dimensions ``profile``, ``level``) holding
``<var>_perturbation`` and its flag from ``detrend`` (``fill_nan="zero",
fill_ends=True`` reproduces what MATLAB does before its transform), and
``altitude``. ``limb_pairs`` also needs ``latitude``, ``longitude``, ``time``.
Levels must be evenly spaced (spacing spread below 1 %, the test of
``detrend``) and ascending, or a ValueError is raised; nothing is regridded.
``var`` (None: ``temperature``): the variable that was detrended.

``preset``:

- ``"limb_1d"``: per profile, 1-D S-transform along ``level``; at each level
  the voice (scale) with the largest amplitude is the wave. Outputs on
  (profile, level).
- ``"limb_pairs"``: PRELIMINARY LAYOUT. Links are adjacent profile pairs
  (profile i, i+1). The cospectrum ``S_a conj(S_b)`` of the two spectra is
  taken at each level and its largest peak is the wave. Outputs live on their
  own ``pair`` dimension, (pair, level), length ``profile - 1``, with the
  midpoint of the pair as coordinates.

``options``: ``options="matlab"`` reproduces ``gwanalyse_limb.m`` as exactly
as the data format allows; ``options="default"`` (or none) is the clean set.
Any other keyword overrides the set chosen. Defaults (clean | matlab):

=====================  =====================  ==================================
option                 clean | matlab         meaning
=====================  =====================  ==================================
``c``                  1 | 1                  Gaussian window parameter (STc)
``pad``                20 | 20                zero levels added at each end
                                              before the transform (STPadSize)
``scales``             "all" | "matlab"       "all": 1 ... half the padded
                                              length (cycles over the padded
                                              profile); "matlab": 1 ... half
                                              the unpadded length (MATLAB's
                                              default); or an array
``min_wavelength_km``  None | None            shortest / longest vertical
``max_wavelength_km``  None | None            wavelength kept (MinLz, MaxLz)
``boost``              False | True           ``limb_1d`` only: the amplitude
                                              of ndst's Hilbert boosting
                                              (``ndst`` default, used by
                                              MATLAB), else the plain voice
``drop_first_scale``   False | pairs: True    ``limb_pairs``: ignore the first
                                              (longest) scale, as MATLAB's
                                              "drop modal frequency"
``min_valid_levels``   5 | 5                  profiles with fewer non-zero
                                              levels are not analysed
``max_distance_km``    300 | 300              ``limb_pairs``: a pair level
``max_time_s``         900 | 900              further apart in space or time
                                              is flagged (MaxdX, Maxdt)
``min_fraction``       0.5 | 0.5              a pair with a larger share of
                                              flagged levels than 1 - this is
                                              flagged as a whole (MinFracInProf)
``min_phase_cycles``   0.025 | 0.025          phase differences below this are
                                              flagged (MindPhi)
``check_link``         True | True            False: no distance or time
                                              checks (NoDistDiscard)
=====================  =====================  ==================================

Output variables, on (profile, level) for ``limb_1d`` and (pair, level) for
``limb_pairs``. There is no ``wave`` dimension: one wave per point. Data types
(computed in float64 and, as ndst, partly single precision): the wave
quantities, including ``time_difference``, are float32; ``separation``,
``latitude``, ``longitude`` and ``altitude`` are float64; ``time`` is
datetime64[us]; ``profile_a`` and ``profile_b`` are int64; ``wave_flag`` is
uint16.

- ``latitude``, ``longitude``, ``time``, ``altitude``: the input's (pairs:
  midpoint of the two profiles, by the mean of the unit vectors, and time
  halfway between; ``altitude`` the mean of the two). The midpoint longitude
  is returned in (-180, 180] whatever range the input uses (inputs 350 and 355
  give -7.5).
- ``amplitude_voice`` (units of the input): ``abs(S)`` of the dominant voice.
  Pairs: of the first profile of the pair; ``amplitude_voice_b``: of the second.
  With ``boost`` (``limb_1d``) it is the boosted amplitude; the attribute
  ``amplitude_kind`` says which.
- ``amplitude_covarying`` (pairs): ``sqrt(abs(S_a conj(S_b)))``, the geometric
  mean of the two voice amplitudes.
- ``wavenumber_level`` (km^-1): the voice's frequency, 1/(vertical
  wavelength). ndst keeps the positive half of the spectrum, so it is always
  positive: the vertical sign is not measured, and the horizontal sign below
  is relative to a vertical wavenumber taken as positive.
- ``phase`` (``limb_1d``, rad): the phase of the voice; ``ndst`` is not
  conjugated in 1-D, so the phase increases with height for a wave with
  positive wavenumber.
- ``phase_difference`` (pairs, rad, in (-pi, pi]): phase of member b minus
  phase of member a, ``angle(conj(S_a) S_b)`` at the peak.
- ``separation`` (pairs, km): great-circle distance between the two profiles at
  each level; ``time_difference`` (s): time of b minus time of a.
- ``wavenumber_link`` (pairs, km^-1): ``phase_difference / (2 pi separation)``,
  the horizontal wavenumber projected on the line from a to b. PRELIMINARY
  sign: as measured, positive when the phase increases from member a to
  member b. ``1/abs(wavenumber_link)`` is MATLAB's ``Lh``. A true phase
  difference of exactly +-pi (and anything beyond it) is aliased, so the sign
  of ``wavenumber_link`` is not determined there.
- ``profile_a``, ``profile_b`` (pairs, per pair): 1-based positions of the
  members along the input's ``profile`` dimension.
- ``wave_flag`` (uint16): bit mask; NaN is used only where nothing could be
  computed. A value is never removed because a test failed. The bits map the
  MATLAB ``FailReason`` codes: 1 ``link_too_far_or_late`` (code 1); 2
  ``too_few_linked_levels`` (code 2: the whole pair); 4
  ``phase_difference_too_small`` (code 3); 8 ``input_missing_or_filled`` (code
  4: the level is NaN or ``filled`` in the input; pairs: in either member,
  MATLAB tests the first only); 16 ``no_peak`` (code 5); 32 ``not_analysed``
  (code 6: too few valid levels, or a pair with a profile that was not
  analysed; values are NaN). More bits will be appended, never moved.
  MATLAB gives one code per point: the first that applies of 4, 6, 2, 1, 3.

Dataset attributes: ``format`` "wave_record" (PRELIMINARY name),
``format_version`` 1, ``preset``, the input's identifying attributes,
``detrending`` (the input's, unchanged) and ``analysis`` (JSON: preset, option
set, every option value used, ``ndst`` version and commit, package version,
the level spacing range, and the scales).

Differences from MATLAB (``options="matlab"`` removes those under "set")
-------------------------------------------------------------------------
- Values are kept and flagged where MATLAB sets NaN (FailReason 1, 2, 3, 4);
  only not-analysed points are NaN. Apply the flags to mask as MATLAB does.
- The phase sign: MATLAB's 1-D ``ST'`` conjugated, ``ndst`` does not;
  ``phase_difference`` is the same number as MATLAB's ``angle(cospectrum)``
  because the conjugation cancels in the product, and is signed here.
- Outputs are wavenumbers, not ``Lz`` and ``Lh``, and nothing is computed from
  g, N or density (no ``MF``, ``Ep``, ``BG``).
- MATLAB also skips a profile whose perturbations sum to exactly zero
  (``nansum(Tp) == 0``, FailReason 6); ``analyse_waves`` does not.
- Set: ``scales``, ``boost``, ``drop_first_scale`` (table above).
- Not reproduced: ``PadandTaper``, ``NPeaks`` above 1, ``FullST``, the height
  regularisation and the detrending (use ``detrend``).

Science
-------
- Stockwell transform with the Gaussian window of ``c`` and its voices: see
  ``ndst`` (Hindley et al. 2016, doi:10.5194/amt-9-2545-2016; Stockwell et al.
  1996), not re-derived here.
- Adjacent-profile pairs, cospectrum and horizontal wavenumber from the phase
  difference over the separation: Alexander et al. (2008,
  doi:10.1029/2007JD008807), as implemented in ``gwanalyse_limb.m``. UNVERIFIED
  against the paper (not read for this module); verified against the MATLAB code.
- ``wavenumber_link = phase_difference / (2 pi separation)`` assumes that the
  phase difference is below pi in magnitude (no aliasing: wavelengths shorter
  than twice the separation are folded) and that the separation is along the
  wave's horizontal direction only in projection; the result is a projection.
- The voice amplitude of a plane wave is not exactly its amplitude (the window
  retains part of it); the tests state the retention found.

Origin
------
The group's own MATLAB (port freely): ``gwanalyse_limb.m`` (corwin365/
MatlabFunctions, the S-transform call, Analysis 1 and 2). The selection,
flags and output layout are new code.

Validation
----------
``tests/test_waves.py`` (known answers); ``tests/test_waves_matlab.py``
(``options="matlab"`` against ``gwanalyse_limb_reference.mat``); see
``docs/validation.md``.

Status
------
New and preliminary: the pair layout, the flag bits, the output names and the
horizontal-wavenumber sign are proposals. AI-written (Claude); not yet reviewed
line by line.

Usage
-----
>>> from atmosgw.curate.analysis import detrend, analyse_waves  # doctest: +SKIP
>>> d = detrend(ds, fill_nan="zero", fill_ends=True)  # doctest: +SKIP
>>> w = analyse_waves(d, "limb_pairs", options="matlab")  # doctest: +SKIP

Change log
----------
2026/11/30 [Claude] initial version: limb_1d and limb_pairs
"""

import json
from importlib.metadata import PackageNotFoundError, distribution, version

import numpy as np
import xarray as xr
from ndst import ndst

from atmosgw.curate import __version__
from atmosgw.curate.analysis.detrend import REGULAR_GRID_TOLERANCE, _spacing_spread
from atmosgw.curate.data import states
from atmosgw.curate.geodesy import haversine

PRESETS = ("limb_1d", "limb_pairs")

# wave_flag bits (the MATLAB FailReason code in brackets); append only
FLAG_BITS = (
    ("link_too_far_or_late", 1),         # [1]
    ("too_few_linked_levels", 2),        # [2]
    ("phase_difference_too_small", 4),   # [3]
    ("input_missing_or_filled", 8),      # [4]
    ("no_peak", 16),                     # [5]
    ("not_analysed", 32),                # [6]
)
_BIT = dict(FLAG_BITS)
FLAG_DTYPE = np.uint16

CLEAN = {
    "c": 1.0, "pad": 20, "scales": "all", "min_wavelength_km": None,
    "max_wavelength_km": None, "boost": False, "drop_first_scale": False,
    "min_valid_levels": 5, "max_distance_km": 300.0, "max_time_s": 900.0,
    "min_fraction": 0.5, "min_phase_cycles": 0.025, "check_link": True,
}


def analyse_waves(ds, preset, var=None, **options):
    """Waves in detrended limb profiles (new and preliminary). See the module
    docstring."""
    if preset not in PRESETS:
        raise ValueError(f"preset {preset!r} is not available; use one of "
                         f"{', '.join(PRESETS)}.")
    set_name = options.pop("options", None) or "default"
    opt = _resolve_options(preset, set_name, options)
    var = var or "temperature"
    pairs = preset == "limb_pairs"

    # 1 prepare: [profile x level] arrays, checks, valid-input mask
    data = _prepare(ds, var, pairs, opt)
    n_prof, n_lev = data["tp"].shape

    # 2a choose voices: the same scales for every profile
    scales = _choose_voices(opt, n_lev)

    # 2b transform, 3 combine, 4 select, 5 measure
    if pairs:
        out_vars = _pairs(data, scales, opt)
        coords = ("pair", "level")
    else:
        out_vars = _single(data, scales, opt)
        coords = ("profile", "level")

    return _assemble(ds, var, preset, set_name, opt, scales, data, out_vars, coords)


# supporting functions: options and input


def _resolve_options(preset, set_name, given):
    """The options of a set, with the caller's overrides; unknown names raise."""
    if set_name not in ("default", "matlab"):
        raise ValueError(f"options is {set_name!r}; it must be 'default' or "
                         "'matlab'.")
    opt = dict(CLEAN)
    if set_name == "matlab":
        opt.update(scales="matlab", boost=True,
                   drop_first_scale=(preset == "limb_pairs"))
    unknown = sorted(set(given) - set(CLEAN))
    if unknown:
        raise ValueError(f"unknown option(s) {', '.join(unknown)}; known: "
                         f"{', '.join(CLEAN)}.")
    opt.update(given)
    return opt


def _prepare(ds, var, pairs, opt):
    """Check the Dataset and return float64 [profile x level] arrays: tp
    (perturbation, 0 where missing or filled), missing (bool), dz (km, per
    profile), and for pairs latitude, longitude, time."""
    if ds.attrs.get("format") != "profile":
        raise ValueError("analyse_waves needs a limb 'profile' Dataset from "
                         "load_limb_sounders and detrend.")
    name = f"{var}_perturbation"
    need = [name, "altitude"] + (["latitude", "longitude", "time"] if pairs else [])
    absent = [n for n in need if n not in ds]
    if absent:
        raise ValueError(f"missing {', '.join(absent)}: run analysis.detrend "
                         "first.")
    dims = ("profile", "level")
    pert = np.asarray(ds[name].transpose(*dims).values, dtype=np.float64)
    alt = np.asarray(ds["altitude"].transpose(*dims).values, dtype=np.float64)

    # regular, ascending levels (the test of detrend; no regridding here)
    spread, _ = _spacing_spread(ds, dims, "level")
    if spread is not None and np.isfinite(spread) and not abs(spread) < \
            REGULAR_GRID_TOLERANCE:
        raise ValueError(
            f"analyse_waves needs evenly spaced levels, but the spacing of "
            f"altitude varies by {100 * abs(spread):.2g} % (std / mean of the "
            f"steps; regular: below {100 * REGULAR_GRID_TOLERANCE:g} %). Load "
            "the data on a regular height grid; nothing is regridded here.")
    with np.errstate(invalid="ignore"):
        dz = np.array([np.nanmean(np.diff(a)) if np.isfinite(np.diff(a)).any()
                       else np.nan for a in alt])
    if np.nanmean(dz) <= 0:
        raise ValueError("the levels are in descending height order: reverse "
                         "the level dimension first.")

    # missing: NaN, or filled by detrend (a zero, not a measurement)
    missing = ~np.isfinite(pert)
    flag_name = f"{name}_flag"
    if flag_name in ds:
        flag = np.asarray(ds[flag_name].transpose(*dims).values)
        missing |= states.has_state(flag, "filled")
    tp = np.where(missing, 0.0, pert)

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


def _choose_voices(opt, n_lev):
    """The scales (cycles over the padded profile) every profile is
    transformed with."""
    n_pad = n_lev + 2 * int(opt["pad"])
    scales = opt["scales"]
    if isinstance(scales, str):
        if scales == "all":
            return np.arange(1, n_pad // 2 + 1, dtype=float)
        if scales == "matlab":  # 1:1:size(Alt,2)/2, of the unpadded length
            return np.arange(1, np.floor(n_lev / 2) + 1, dtype=float)
        raise ValueError(f"scales is {scales!r}; use 'all', 'matlab' or an array.")
    return np.asarray(scales, dtype=float).ravel()


# supporting functions: transform


def _transform(tp, dz, scales, opt, boost):
    """ndst of one zero-padded profile (n_lev,), or None if it is not analysed.
    Returns a dict with ST [scale x level] (complex64), freqs [scale]
    (km^-1) and, for boost, the dominant voice's C, A, F1 [level]."""
    pad, n_lev = int(opt["pad"]), tp.size
    n_valid = np.count_nonzero(np.abs(tp) > 0)
    if not np.isfinite(dz) or n_valid < opt["min_valid_levels"]:
        return None
    args = [np.pad(tp, pad), scales, [dz], [opt["c"]]]
    if not boost:
        args.append("noboost")
    if opt["min_wavelength_km"] is not None:
        args += ["minwavelengths", [opt["min_wavelength_km"]]]
    if opt["max_wavelength_km"] is not None:
        args += ["maxwavelengths", [opt["max_wavelength_km"]]]
    st = ndst(*args)
    cut = slice(pad, pad + n_lev)  # remove the zero-padding
    return {"ST": st["ST"][:, cut], "freqs": np.asarray(st["freqs"])[0],
            "C": st["C"][0, cut], "A": st["A"][0, cut], "F1": st["F1"][0, cut]}


# supporting functions: limb_1d


def _single(data, scales, opt):
    """limb_1d: the dominant voice of each profile at each level."""
    tp, missing = data["tp"], data["missing"]
    n_prof, n_lev = tp.shape
    amp = np.full((n_prof, n_lev), np.nan)
    wavenumber = np.full((n_prof, n_lev), np.nan)
    phase = np.full((n_prof, n_lev), np.nan)
    flag = np.zeros((n_prof, n_lev), dtype=FLAG_DTYPE)
    flag[missing] |= _BIT["input_missing_or_filled"]
    for i in range(n_prof):
        res = _transform(tp[i], data["dz"][i], scales, opt, opt["boost"])
        if res is None:
            flag[i] |= _BIT["not_analysed"]
            continue
        a = res["A"].astype(np.float64)
        peak = np.isfinite(a) & (a > 0)
        amp[i] = a
        wavenumber[i] = np.where(peak, res["F1"], np.nan)
        phase[i] = np.where(peak, np.angle(res["C"]), np.nan)
        flag[i, ~peak] |= _BIT["no_peak"]
    out = {"amplitude_voice": amp, "wavenumber_level": wavenumber,
           "phase": phase, "wave_flag": flag}
    for n in ("latitude", "longitude", "time", "altitude"):  # the input's
        if n in data:
            out[n] = data[n]
    return out


# supporting functions: limb_pairs


def _pairs(data, scales, opt):
    """limb_pairs: the cospectrum of adjacent profiles (a = i, b = i + 1)."""
    tp, missing = data["tp"], data["missing"]
    n_prof, n_lev = tp.shape
    n_pair = max(n_prof - 1, 0)
    names = ("amplitude_voice", "amplitude_voice_b", "amplitude_covarying",
             "wavenumber_level", "phase_difference", "wavenumber_link")
    out = {n: np.full((n_pair, n_lev), np.nan) for n in names}
    flag = np.zeros((n_pair, n_lev), dtype=FLAG_DTYPE)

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

    previous = _transform(tp[0], data["dz"][0], scales, opt, False) if n_prof else None
    for p in range(n_pair):  # pair (p, p + 1)
        this = _transform(tp[p + 1], data["dz"][p + 1], scales, opt, False)
        spec_a, spec_b = previous, this
        previous = this
        if spec_a is None or spec_b is None:
            flag[p] |= _BIT["not_analysed"]
            continue

        # 3 combine: cospectrum S_a conj(S_b); 4 select: the largest peak
        cospectrum = spec_a["ST"] * np.conj(spec_b["ST"])  # [scale x level]
        size = np.abs(cospectrum).astype(np.float64)
        if opt["drop_first_scale"]:
            size[0] = -1.0  # never chosen
        peak = np.argmax(size, axis=0)  # first maximum on ties, as MATLAB max
        level = np.arange(n_lev)
        s_a, s_b = spec_a["ST"][peak, level], spec_b["ST"][peak, level]
        has_peak = size[peak, level] > 0
        flag[p, ~has_peak] |= _BIT["no_peak"]

        # 5 measure
        out["amplitude_voice"][p] = np.abs(s_a)
        out["amplitude_voice_b"][p] = np.abs(s_b)
        out["amplitude_covarying"][p] = np.sqrt(np.abs(s_a * np.conj(s_b)))
        out["wavenumber_level"][p] = np.where(has_peak, spec_a["freqs"][peak], np.nan)
        # phase of b minus phase of a (the voices are not conjugated)
        dphi = np.angle(np.conj(s_a) * s_b).astype(np.float64)
        out["phase_difference"][p] = np.where(has_peak, dphi, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            k_link = dphi / (2 * np.pi) / separation[p]
        out["wavenumber_link"][p] = np.where(has_peak & (separation[p] > 0), k_link,
                                             np.nan)
        small = has_peak & (np.abs(dphi / (2 * np.pi)) < opt["min_phase_cycles"])
        flag[p, small] |= _BIT["phase_difference_too_small"]

        # screening of the link: flag, never remove
        if opt["check_link"]:
            with np.errstate(invalid="ignore"):
                bad = (np.abs(time_difference[p]) > opt["max_time_s"]) | (
                    separation[p] > opt["max_distance_km"])
            flag[p, bad] |= _BIT["link_too_far_or_late"]
            if np.count_nonzero(bad) / n_lev > 1 - opt["min_fraction"]:
                flag[p] |= _BIT["too_few_linked_levels"]

    out.update(separation=separation, time_difference=time_difference,
               wave_flag=flag)
    lat_mid, lon_mid = _midpoint(lat[:-1], lon[:-1], lat[1:], lon[1:])
    out["latitude"], out["longitude"] = lat_mid, lon_mid
    out["time"] = time[:-1] + (time[1:] - time[:-1]) // 2
    out["altitude"] = 0.5 * (data["altitude"][:-1] + data["altitude"][1:])
    return out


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


def _ndst_commit():
    """The commit ndst was installed from (None if not from Git)."""
    try:
        text = distribution("ndst").read_text("direct_url.json")
        return json.loads(text)["vcs_info"]["commit_id"] if text else None
    except (PackageNotFoundError, KeyError, ValueError):
        return None


def _assemble(ds, var, preset, set_name, opt, scales, data, out_vars, dims):
    name = f"{var}_perturbation"
    units = ds[name].attrs.get("units", "")
    meaning = " ".join(n for n, _ in FLAG_BITS)
    masks = np.array([b for _, b in FLAG_BITS], dtype=FLAG_DTYPE)
    descriptions = {
        "amplitude_voice": ("amplitude of the dominant voice", units),
        "amplitude_voice_b": ("amplitude of the dominant voice, second profile",
                              units),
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
    }
    result = xr.Dataset()
    for key, values in out_vars.items():
        if key == "wave_flag":
            result[key] = (dims, values, {
                "long_name": "wave flags (bit mask)", "flag_masks": masks,
                "flag_meanings": meaning,
                "comment": "bits map the MATLAB FailReason codes; values are "
                           "kept, not set to NaN, where a test fails"})
        elif key == "time":
            result[key] = (dims, values)
        else:
            long_name, unit = descriptions[key]
            attrs = {"long_name": long_name, "units": unit}
            if key == "amplitude_voice" and preset == "limb_1d":
                attrs["amplitude_kind"] = ("boosted" if opt["boost"]
                                           else "voice")
            dtype = np.float64 if key in ("latitude", "longitude", "altitude",
                                          "separation") else np.float32
            result[key] = (dims, np.asarray(values, dtype=dtype), attrs)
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
    record = {
        "preset": preset, "option_set": set_name,
        "options": {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                    for k, v in opt.items()},
        "variable": var, "scales_used": [float(scales[0]), float(scales[-1]),
                                         int(scales.size)],
        "level_spacing_km": [float(np.nanmin(data["dz"])),
                             float(np.nanmax(data["dz"]))],
        "waves_per_point": 1, "ndst_version": ndst_version,
        "ndst_commit": _ndst_commit(), "atmosgw_curate_version": __version__,
    }
    for key in ("instrument", "product", "characterisation", "data", "time_range",
                "source"):
        if key in ds.attrs:
            result.attrs[key] = ds.attrs[key]
    result.attrs.update({
        "format": "wave_record", "format_version": 1, "preset": preset,
        "status": "new and preliminary",
        "detrending": ds[name].attrs.get("detrending", ds.attrs.get("detrending", "")),
        "analysis": json.dumps(record),
    })
    return result
