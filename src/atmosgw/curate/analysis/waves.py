"""Measure waves in detrended limb profiles and nadir swaths with the Stockwell
transform (``ndst``; limb also JuWavelet, ``engine``). Signal processing only:
wavenumbers as measured
(1/wavelength, km^-1); wavelengths, directions and fluxes are
``atmosgw.curate.parameters.wave_parameters``. Options, outputs and MATLAB
differences: ``help(analyse_waves)``. Equations and sources: docs/theory.md;
evidence: docs/validation.md.

This file holds ``analyse_waves``. The limb routes are in ``_waves_limb.py``,
the swath routes in ``_waves_swath.py``, and what they share (preset names,
option sets, flag bits) in ``_waves_common.py``.

Ported from the group's ``gwanalyse_limb.m``, ``gwanalyse_airs_3d.m`` and
``nph_2dst_plus1.m`` (``nph_finddomfreqs`` replaced by ndst's
``guided_fourier_scales``). PRELIMINARY: pair and swath layouts, flag bits,
output names and the horizontal-wavenumber, vertical and phase-difference
signs are proposals.
"""

from time import perf_counter

import numpy as np

from atmosgw.curate.analysis import juwavelet_engine
from atmosgw.curate.analysis._grid_3dp1 import analyse_grid_3dp1
from atmosgw.curate.analysis._grid_4dst import analyse_grid_4dst
from atmosgw.curate.analysis._waves_common import (  # noqa: F401
    _BIT,
    CLEAN,
    CLEAN_SWATH,
    FLAG_BITS,
    FLAG_DTYPE,
    LIMB_PRESETS,
    LINKS,
    PEAK_RULES,
    PRESETS,
    SWATH_PRESETS,
    _resolve_options,
)
from atmosgw.curate.analysis._waves_limb import (
    _analyse_triplets,
    _assemble,
    _choose_voices,
    _pairs,
    _prepare,
    _single,
    _taper,
)
from atmosgw.curate.analysis._waves_swath import _analyse_swath
from atmosgw.curate.analysis.detrend import _noop, check_altitude_km
from atmosgw.curate.analysis.sonde_bands import analyse_sonde_bands
from atmosgw.curate.analysis.sonde_packets import analyse_sonde_packets
from atmosgw.curate.analysis.trajectory_wavelet import analyse_trajectory_wavelet


def analyse_waves(ds, preset, var=None, *, engine="ndst", matlab_compat=False,
                  verbose=False, check_units=True, **options):
    """Dominant waves in detrended limb profiles or nadir swaths (PRELIMINARY).

    Returns a new Dataset; the input is not altered.

    Parameters
    ----------
    ds : xarray.Dataset
        Output of ``detrend`` holding ``<var>_perturbation`` and its flag and
        ``altitude`` in km (a maximum above 1000 is refused as metres):
        wavenumbers come out per unit of ``altitude`` (use
        ``fill_nan="zero", fill_ends=True``: the transform
        cannot take NaN). Limb: a "profile" Dataset (``profile``, ``level``);
        ``limb_pairs`` also needs ``latitude``, ``longitude``, ``time``. Swath:
        a "swath" Dataset on its regular grid with ``distance_along``,
        ``distance_cross`` (km) and ``segment``. Spacings must be ascending and
        regular to 1 % (``REGULAR_GRID_TOLERANCE``) along every transformed or
        linked dimension, or a ValueError is raised; nothing is regridded.
        Swaths need at least 2 cross-track points and 2 levels (``swath_2dp1``: 3).
    preset : str
        ``"limb_1d"``: 1-D transform of each profile along ``level``; at each
        level the voice with the largest amplitude; outputs on (profile, level).
        ``"limb_pairs"``: adjacent profiles (i, i+1), Alexander et al. (2008,
        https://doi.org/10.1029/2007JD008807);
        the largest peak of the cospectrum ``S_a conj(S_b)`` at each level;
        outputs on (pair, level), ``pair`` of length ``profile - 1`` with the
        pair's midpoint (mean of unit vectors; longitude in (-180, 180]) and mean
        time and altitude as coordinates.
        ``"limb_triplets"``: groups of 3+ nearby profiles (one
        instrument, or several joined by ``combine_profiles`` after each was
        detrended); members from ``find_profile_groups`` (its options are
        accepted here) or ``groups=``; one voice per level (``wave_match``) and
        the horizontal wavevector ``wavenumber_east``/``_north`` fitted to the
        members' phases [C-R16]; outputs on (group, level); wave_flag bits
        16384 inconsistent_group, 32768 ill_conditioned; MATLAB mode refused.
        ``"swath_3d"``: 3-D transform at the ``n_scales`` strongest 3-D Fourier
        components; dominant voice at every point.
        ``"swath_2dp1"`` (nph_2dst_plus1.m): horizontal wavevectors from the 3-D
        Fourier scales; each level transformed in 2-D at them; the cospectrum of
        the levels below and above, averaged over levels with a Gaussian height
        weight (FWHM ``dz / c``, weights <= 0.2 dropped), picks the wavevector;
        vertical wavenumber = phase difference / (2 pi 2 dz), so unambiguous only
        for wavelengths above ``4 dz``.
        ``link="along_track"``/``"cross_track"``: 2-D transforms over the other
        two dimensions, that one's wavenumber from adjacent-step cospectra as
        ``grid_3dp1`` (2 steps suffice; unambiguous below 1/(2 step); empty
        steps left out, a step with no pair flagged 2 and 16); wavelength limits
        on the transformed two; ``vertical_sign="fft"``, ``copy_top_level``,
        ``matlab_compat`` refused; wavenumbers keep their variables (one plane
        wave; along_track: ``wavenumber_level`` > 0). Parallel limb planes
        (STRIVE): cross_track = plane, ``distance_cross`` = plane offsets (km,
        regular), ``link="cross_track"``.
        ``"swath_2d"``: each level alone at its ``n_scales`` strongest 2-D
        components; no vertical information. Also takes a 2-D field (AIRS or
        CrIS brightness temperature, PRELIMINARY): as one level, or each
        ``channel`` alone; output on the input's dimensions.
        ``"grid_3dp1"`` (a "grid_4d" Dataset, PRELIMINARY, no MATLAB
        version): every time step transformed in 3-D (x, y, level) at the
        ``n_scales`` strongest components of the 3-D power summed over steps;
        at each step the cospectra of adjacent steps, Gaussian-averaged in
        time (FWHM ``dt / c``, weights <= ``link_weight_min`` dropped), pick
        the wavevector, and its phase the ground-based ``frequency`` (1/period,
        s^-1, unambiguous below 1/(2 dt)). Options ``c`` (0.25; one or four
        values: x, y, level, time), ``n_scales`` (1000),
        ``min_wavelength_km``/``max_wavelength_km`` (x, y, level),
        ``link_weight_min`` (0.2), ``link`` ("time"; "level", "x", "y": that
        dimension is linked instead, its component unambiguous below 1/(2
        step), the other three transformed; pick the worst-sampled one, e.g.
        "level" for a thin airglow layer), ``boost`` (True). Outputs on (time,
        x, y, level): ``amplitude_voice`` (the step's voice at the chosen
        wavevector), ``amplitude_boosted`` and ``boost_factor`` (with ``boost``:
        ndst's Hilbert boosting of that voice, per step),
        ``amplitude_covarying``, ``wavenumber_x``, ``wavenumber_y``,
        ``wavenumber_level`` (> 0 by construction), ``frequency``,
        ``phase_difference``, ``wave_flag``. Holds about 72 bytes per input
        value (``help(atmosgw.curate.analysis._grid_3dp1)``).
        ``"grid_4dst"`` (a "grid_4d" Dataset, PRELIMINARY): one 4-D ndst
        transform over (time, x, y, level) at the ``n_scales`` strongest 4-D
        components; the strongest voice at each point gives the wave. Same
        outputs as ``grid_3dp1`` without ``amplitude_covarying`` and
        ``phase_difference``. Options ``c``, ``n_scales``,
        ``min_wavelength_km``/``max_wavelength_km``, ``boost``,
        ``zero_horizontal_wavenumbers`` as ``grid_3dp1``; ``refine`` (True:
        components from the local phase change of the chosen voice, not on
        Fourier bins). ``matlab_compat=True``: plain ndst guided mode. Needs a
        record several periods long; time is treated as periodic
        (``help(atmosgw.curate.analysis._grid_4dst)``).
        ``"sonde_bands"`` (radiosondes; no S-transform, no options): one value
        per (profile, band) of a band-preset detrend (e.g. ``"wang05"``):
        normalised temperature variance and the energy-weighted mean vertical
        wavenumber; with ``eastward_wind``/``northward_wind`` detrended on the
        same bands also the Stokes parameters, degree of polarisation,
        hodograph axis angle and axial ratio, rotary variances and the
        ambiguity covariance (``help(atmosgw.curate.analysis.sonde_bands)``).
        Bands with a NaN or under 8 levels are flagged ``not_analysed``.
        ``"zink01"`` (radiosondes, Zink & Vincent 2001,
        https://doi.org/10.1029/2000JD900847): Morlet wavelet packets
        in u, v and T detrended with ``"zink01"``; one record per (profile,
        packet) with the ``"sonde_bands"`` quantities of each reconstructed
        packet, plus its height, extent and peak power. Options
        ``power_threshold`` (0.01 m2 s-2), ``boundary_fraction`` (0.25),
        ``wavelengths_km`` (450 m x 2^(i/8), i < 40)
        (``help(atmosgw.curate.analysis.sonde_packets)``, [C-R12]).
        ``"trajectory_wavelet"`` (balloons, aircraft; a trajectory Dataset as
        loaded, not detrended): u', v', w' (and aircraft T') as complex Morlet
        coefficients on (flight, sample, scale) over passive-drift segments
        (balloons, after Green et al. 2024,
        https://doi.org/10.1029/2023JD039927) or straight and level legs
        (aircraft); fluxes and energies from ``wave_parameters``. Options
        ``platform`` ("balloon" for Loon, else "aircraft") and those in
        ``help(atmosgw.curate.analysis.trajectory_wavelet)`` ([C-R17]).
        Balloons need ``additional_vars=["acs", "propeller_on"]`` loaded.
        Swaths: each along-track segment (run of equal ``segment``) is
        transformed on its own; transforms run in MATLAB axis order (cross,
        along, level), so ndst's F1/F2/F3 and tie rules are MATLAB's; options
        and outputs are in Dataset order (along_track, cross_track, level).
    var : str, optional
        Detrended variable (default ``"temperature"``).
    engine : str, default "ndst"
        ``"juwavelet"`` (``limb_1d``, ``limb_pairs``; not ``matlab_compat``):
        the Morlet wavelet transform of the optional JuWavelet package instead
        of ndst; same outputs and conventions, equal to ndst with ``c=1`` at the
        same wavelengths. Wavelengths step by ``dj`` octaves (1/8) from
        ``min_wavelength_km`` (None: 2 x spacing) to ``max_wavelength_km`` (None:
        profile length), UNVERIFIED defaults; for a wave between two of them the
        amplitude reads up to 4 % low and the wavenumber is up to 4 % off.
        ``c`` and ``scales`` are refused.
    verbose : bool, default False
        Print progress (about every 10 %, elapsed seconds); not recorded.
    check_units : bool, default True
        Refuse an ``altitude`` reaching above 1000 (metres given for km).
        False skips the check.
    matlab_compat : bool, default False
        True reproduces MATLAB (``gwanalyse_limb``, ``gwanalyse_airs_3d``) as far
        as the format allows; False is the clean set.
    **options
        Override single options of the set; unknown names raise. clean |
        matlab_compat:

        Limb:

        ======================  ===================  ===============================
        ``c``                   1 | 1                Gaussian window (STc)
        ``pad``                 20 | 20              zero levels added each end
        ``scales``              "all" | "unpadded"   1 ... half the padded (or
                                                     unpadded/tapered) length, or
                                                     an array
        ``min_wavelength_km``,  None | None          vertical wavelength limits
        ``max_wavelength_km``                        (MinLz, MaxLz)
        ``boost``               True | True          ``limb_1d``: add
                                                     ``amplitude_boosted``
        ``drop_first_scale``    False | pairs, and   ignore the longest scale
                                limb_1d if n_waves>1
        ``min_valid_levels``    5 | 5                fewer non-zero levels: not
                                                     analysed
        ``max_distance_km``,    300 / 900 (both)     pair level further apart is
        ``max_time_s``                               flagged (MaxdX, Maxdt), as is
                                                     a level with data but NaN
                                                     time or separation, or zero
                                                     separation
        ``min_fraction``        0.5 | 0.5            pair with a larger share of
                                                     flagged levels than 1 - this
                                                     is flagged whole
        ``min_phase_cycles``    0.025 | 0.025        smaller phase differences
                                                     flagged (MindPhi)
        ``check_link``          True | True          False: no distance/time checks
        ``n_waves``             1 | 1                waves per point (NPeaks)
        ``peak_rule``           "consistent" |       choice of waves 2 ... (below)
                                "findpeaks"
        ``taper``               False | False        PadandTaper (below)
        ``taper_length_km``     5 | 5                taper ramp length
        ``full_spectrum``       False | False        also return each transform
        ======================  ===================  ===============================

        Swath (per-dimension values: one number or three in Dataset order):

        ========================  ====================  ============================
        ``c``                     0.25 | 0.25           Gaussian window
        ``n_scales``              1000 | 1000           Fourier components (NScales)
        ``min_wavelength_km``,    None | None           per-dimension limits
        ``max_wavelength_km``                           (``swath_2dp1``: horizontal
                                                        only, on the 3-D scales)
        ``boost``                 True | True           add ``amplitude_boosted``
        ``height_scaling``        None | "piecewise"    multiply input by
                                  (``swath_3d`` only)   exp(-(z - z_ref) / (2 H)),
                                                        divide amplitudes after; H
                                                        in km, "piecewise" (US
                                                        Standard Atmosphere layers,
                                                        7.29 km at 42 km) or an
                                                        array of weights per level;
                                                        not for ``swath_2d``
        ``height_reference_km``   42 | 42               z_ref
        ``vertical_sign``         "phase" | "fft"       ``swath_2dp1``: sign of
                                                        ``wavenumber_level`` from
                                                        the phase difference, or
                                                        always + (MATLAB)
        ``copy_top_level``        False | True          ``swath_2dp1``: top level
                                                        copies the one below
        ``zero_phase_nan``        False | True          ``swath_2dp1``: phase
                                                        difference exactly 0 -> NaN,
                                                        flagged 16
        ``amplitude_at_peak``     True | False          ``swath_2dp1``: level's own
                                                        amplitudes (voice, boosted)
                                                        at the chosen wavevector;
                                                        False: strongest voice of
                                                        the level (MATLAB), which
                                                        can be another wave
        ``zero_horizontal_wavenumbers`` True | False  swath presets: Fourier
                                                        components with a zero
                                                        cross- or along-track
                                                        wavenumber are candidates
                                                        (ndst 'zeroscales'); False:
                                                        dropped (MATLAB), which
                                                        loses or skews waves along
                                                        either axis
        ``min_segment_rows``      4 | 4                 shorter segments not
                                                        analysed (flag 32)
        ``link_weight_min``       0.2 | 0.2             ``swath_2dp1``: levels
                                                        averaged where their
                                                        Gaussian weight exceeds
                                                        this (0 <= x < 1; lower:
                                                        more vertical smoothing)
        ``link``                  "level" | "level"     ``swath_2dp1``: dimension
                                                        linked (below); the other
                                                        two transformed in 2-D
        ``n_batches``             None | None           ``swath_3d``, ``swath_2d``:
                                                        groups of scales run at the
                                                        same time; speed only, not
                                                        results. None: up to 8 and
                                                        2 GB; use 1 when running
                                                        several copies at once
        ========================  ====================  ============================

    Several waves (``n_waves`` > 1): wave outputs gain a last dimension ``wave``
    (1 = strongest); geometry and ``amplitude_boosted``/``boost_factor`` (dominant
    voice only) do not. Missing waves are NaN and flagged ``no_peak``.
    ``"consistent"``: wave 1 is the single-wave result, then the other local
    maxima over scale, largest first. ``"findpeaks"`` (MATLAB): local maxima only
    (never the first or last scale), so wave 1 can differ.

    Taper (PRELIMINARY): zero levels down and up to the limits (``True``: 0 and
    100 km; or ``(bottom_km, top_km)``), widened to the data; the first
    ``round(taper_length_km / dz)`` (made odd) ramp linearly to 0. Profiles
    tapered to the same explicit limits with the same ``pad`` and ``scales``
    share the same voices, but values at shared heights still differ because
    long windows reach heights only one covers. Outputs stay on the original
    levels; the ``analysis`` attribute records the levels added.

    Full spectrum: ``spectrum_real``, ``spectrum_imag`` (float32) on (profile,
    level, scale) and ``spectrum_wavenumber`` (km^-1); not conjugated, never
    boosted, values kept at missing levels; profiles must share one frequency
    grid or a ValueError is raised. Pairs: each profile's own spectrum.

    Returns
    -------
    xarray.Dataset
        Wave quantities float32, ``wave_flag`` uint16, positions float64.
        ``amplitude_voice`` (input units): ``abs(S)`` of the dominant voice,
        never boosted; a lower bound for compact packets (1.5 cycles: 0.53-0.66
        of the peak). Use it to decide whether a wave is present.
        ``amplitude_boosted``, ``boost_factor`` (not ``limb_pairs``): ndst's
        Hilbert boosting of the same voice (MATLAB's ``A``), nearer the amplitude
        of an isolated wave but partly the envelope of the whole input. The voice,
        wavenumbers and phase never depend on ``boost``.
        ``amplitude_hilbert`` (``limb_1d`` with ndst, swaths, ``grid_3dp1``; not
        per wave): ndst's ``HA``, the Hilbert envelope of the input with its
        spectrum weighted by the largest S-transform window over all scales;
        the envelope of all waves at the point, not of the chosen voice alone.
        Pairs: ``amplitude_voice`` (member a), ``amplitude_voice_b``,
        ``amplitude_covarying`` = ``sqrt(abs(S_a conj(S_b)))``,
        ``phase_difference`` (rad, b minus a, (-pi, pi]), ``separation`` (km),
        ``time_difference`` (s, b minus a), ``wavenumber_link`` =
        phase_difference / (2 pi separation) (km^-1, projection on a->b, positive
        when phase increases from a to b; aliased at |dphi| >= pi; MATLAB's ``Lh``
        is its inverse), ``profile_a``, ``profile_b`` (1-based).
        ``wavenumber_level`` (km^-1): limb and ``swath_3d`` always positive (sign
        not measured); ``swath_2dp1`` signed (positive: phase increases with
        height). ``phase`` (rad; ``limb_1d``, ``swath_3d``, ``swath_2d``): ndst is
        not conjugated, so phase increases with height for positive wavenumber.
        Swaths: ``wavenumber_along_track``, ``wavenumber_cross_track`` (km^-1,
        signed as measured); ``swath_2dp1`` also ``amplitude_voice_a``/``_b`` and
        ``amplitude_covarying`` and ``phase_difference`` (above minus below;
        MATLAB's ``Ph`` is the opposite). In ``swath_2dp1`` with
        ``vertical_sign="phase"`` the wavevector carries the tilt:
        cos(kx + ly - mz) is (k, l, -m) for l > 0; with ``"fft"`` it is (-k, -l, +m).
        ``wave_flag`` bits (MATLAB FailReason): 1 ``link_too_far_or_late`` (1),
        2 ``too_few_linked_levels`` (2), 4 ``phase_difference_too_small`` (3),
        8 ``input_missing_or_filled`` (4; a filled value enters the transform,
        a NaN enters as 0), 16 ``no_peak`` (5; also where an
        amplitude is 0 or NaN), 32 ``not_analysed`` (6; values NaN). 64 and 128
        are added by ``apply_noise_floor``. Values are flagged, never removed;
        mask with ``.where(wave_flag == 0)`` to match MATLAB.
        Attributes: ``format`` "wave_record" / "wave_record_swath", ``preset``,
        ``detrending`` (the input's), ``analysis`` (JSON: options, versions,
        spacing, scales).

    Notes
    -----
    Differences from MATLAB (``matlab_compat=True`` reverts those marked *):
    values kept and flagged instead of NaN; ``phase`` not conjugated
    (``phase_difference`` equals MATLAB's ``angle`` but signed); wavenumbers, not
    ``Lz``/``Lh``, and no g, N or density quantities; no skip of profiles summing
    to exactly 0; *``scales``, *``drop_first_scale``, *``peak_rule``; with NPeaks
    > 1 a missing pair wave is flagged ``no_peak``; taper length from the limits
    alone (MATLAB can add one more level) and a limit inside the data is widened
    (MATLAB fails); swath scales from ``guided_fourier_scales`` (can change the
    dominant voice at near-ties); swath along-track spacing from
    ``distance_along``, not the first cross-track column; *``vertical_sign``,
    *``copy_top_level``, *``zero_phase_nan``, *``height_scaling``; a pair level
    with data but unknown or zero geometry is a bad link. Choose levels
    with ``isel`` instead of ``ZRange``.

    >>> d = detrend(ds, fill_nan="zero", fill_ends=True)  # doctest: +SKIP
    >>> w = analyse_waves(d, "limb_pairs", matlab_compat=True)  # doctest: +SKIP
    """
    say = print if verbose else _noop
    start = perf_counter()
    if preset not in PRESETS:
        raise ValueError(f"preset {preset!r} is not available; use one of "
                         f"{', '.join(PRESETS)}.")
    if "options" in options:
        raise TypeError("options= was replaced by matlab_compat=True/False.")
    if not isinstance(matlab_compat, (bool, np.bool_)):
        raise TypeError("matlab_compat must be True or False.")
    if engine not in ("ndst", "juwavelet"):
        raise ValueError(f"engine is {engine!r}; use 'ndst' or 'juwavelet'.")
    if check_units:
        check_altitude_km(ds)
    juwavelet = engine == "juwavelet"
    if juwavelet:
        juwavelet_engine.check(preset, matlab_compat, options)
        dj = float(options.pop("dj", juwavelet_engine.DJ))
    if preset == "sonde_bands":
        return analyse_sonde_bands(ds, var, bool(matlab_compat), say, options)
    if preset == "zink01":
        return analyse_sonde_packets(ds, var, bool(matlab_compat), say, options)
    if preset == "trajectory_wavelet":
        if matlab_compat or juwavelet:
            raise ValueError("trajectory_wavelet has no MATLAB version and runs on "
                             "ndst only.")
        return analyse_trajectory_wavelet(ds, dict(options), say)
    if preset == "grid_3dp1":
        if matlab_compat or juwavelet:
            raise ValueError("grid_3dp1 has no MATLAB version and runs on ndst "
                             "only.")
        return analyse_grid_3dp1(ds, var, options, _BIT, say)
    if preset == "grid_4dst":
        if juwavelet:
            raise ValueError("grid_4dst runs on ndst only.")
        return analyse_grid_4dst(ds, var, options, _BIT, bool(matlab_compat), say)
    if preset == "limb_triplets":
        if matlab_compat or juwavelet:
            raise ValueError("limb_triplets has no MATLAB version and runs on ndst "
                             "only.")
        return _analyse_triplets(ds, var or "temperature", options, say, start)
    set_name = "legacy" if matlab_compat else "default"
    opt = _resolve_options(preset, set_name, options)
    if juwavelet:
        opt = {k: v for k, v in opt.items() if k not in juwavelet_engine.NDST_ONLY}
        opt.update(engine=engine, dj=dj)
    # the legacy set takes wavenumbers, phases and peaks from the boosted voice, as
    # MATLAB; otherwise from the unboosted one (the same voice either way)
    faithful = set_name == "legacy" and bool(opt["boost"])
    if preset in SWATH_PRESETS:
        return _analyse_swath(ds, preset, var, set_name, opt, faithful, say, start)
    var = var or "temperature"
    pairs = preset == "limb_pairs"

    # 1 prepare: [profile x level] arrays, checks, valid-input mask
    data = _prepare(ds, var, pairs)
    n_prof, n_lev = data["tp"].shape
    # 1b optional taper: zero levels to the taper limits, linear ramp at the ends
    _taper(data, opt, set_name)

    # 2a choose voices: the same scales for every profile (over the tapered length)
    if juwavelet:  # (wavelengths, km)
        if not np.isfinite(data["dz"]).any():
            raise ValueError("engine='juwavelet' has nothing to analyse: the Dataset "
                             "has no profiles with heights (no data on the days "
                             "loaded?).")
        scales = juwavelet_engine.wavelengths(np.nanmean(data["dz"]),
                                              data["tp"].shape[1], opt)
    else:
        scales = _choose_voices(opt, data["tp"].shape[1])
    say(f"--> Analysing waves: {preset} on {var}, {n_prof} profiles x {n_lev} "
        f"levels, option set {set_name}, {scales.size} scales, boost {opt['boost']}")

    # 2b transform, 3 combine, 4 select, 5 measure
    if pairs:
        out_vars = _pairs(data, scales, opt, say)
        coords = ("pair", "level")
    else:
        out_vars = _single(data, scales, opt, faithful, say)
        coords = ("profile", "level")

    result = _assemble(ds, var, preset, set_name, opt, scales, data, out_vars, coords)
    if juwavelet:
        result = juwavelet_engine.label(result, scales)
    say(f"--> Wave analysis done in {perf_counter() - start:.1f} s")
    return result
