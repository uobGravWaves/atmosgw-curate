"""Measure waves in detrended limb profiles and nadir swaths with the Stockwell
transform (``ndst``; limb also JuWavelet, ``engine``). Signal processing only:
wavenumbers as measured
(1/wavelength, km^-1); wavelengths, directions and fluxes are
``atmosgw.curate.parameters.wave_parameters``. Options, outputs and MATLAB
differences: ``help(analyse_waves)``. Equations and sources: docs/theory.md;
evidence: docs/validation.md.

Ported from the group's ``gwanalyse_limb.m``, ``gwanalyse_airs_3d.m`` and
``nph_2dst_plus1.m`` (``nph_finddomfreqs`` replaced by ndst's
``guided_fourier_scales``). PRELIMINARY: pair and swath layouts, flag bits,
output names and the horizontal-wavenumber, vertical and phase-difference
signs are proposals.
"""

import itertools
import json
import os
import warnings
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import PackageNotFoundError, distribution, version
from time import perf_counter

import numpy as np
import scipy.fft
import xarray as xr
from ndst import guided_fourier_scales, ndst, nph_hilbertmask
from ndst._core import _zero_scale_window, fft_scale_vector, hermitian_fftn
from scipy.interpolate import interp1d

from atmosgw.curate import __version__
from atmosgw.curate.analysis import juwavelet_engine
from atmosgw.curate.analysis._grid_3dp1 import analyse_grid_3dp1
from atmosgw.curate.analysis._grid_4dst import analyse_grid_4dst
from atmosgw.curate.analysis.detrend import (
    REGULAR_GRID_TOLERANCE,
    _heights,
    _level_last,
    _noop,
    _progress,
    _spread,
    check_altitude_km,
)
from atmosgw.curate.analysis.sonde_bands import analyse_sonde_bands
from atmosgw.curate.analysis.sonde_packets import analyse_sonde_packets
from atmosgw.curate.analysis.trajectory_wavelet import analyse_trajectory_wavelet
from atmosgw.curate.data import states
from atmosgw.curate.geodesy import haversine

LIMB_PRESETS = ("limb_1d", "limb_pairs")
SWATH_PRESETS = ("swath_3d", "swath_2dp1", "swath_2d")
PRESETS = LIMB_PRESETS + SWATH_PRESETS + ("grid_3dp1", "grid_4dst", "sonde_bands",
                                         "zink01", "limb_triplets",
                                         "trajectory_wavelet")
# the coordinates giving the spacing along the swath dimensions
_SPACING_COORDS = {"cross_track": "distance_cross", "along_track": "distance_along"}

# wave_flag bits (the MATLAB FailReason code in brackets); append only
FLAG_BITS = (
    ("link_too_far_or_late", 1),         # [1]
    ("too_few_linked_levels", 2),        # [2]
    ("phase_difference_too_small", 4),   # [3]
    ("input_missing_or_filled", 8),      # [4]
    ("no_peak", 16),                     # [5]
    ("not_analysed", 32),                # [6]
)  # bits 64 below_noise_floor and 128 no_noise_floor: apply_noise_floor adds them;
# 256, 512, 2048: wave_parameters; 1024: sonde_bands
_BIT = dict(FLAG_BITS)
FLAG_DTYPE = np.uint16

CLEAN = {
    "c": 1.0, "pad": 20, "scales": "all", "min_wavelength_km": None,
    "max_wavelength_km": None, "boost": True, "drop_first_scale": False,
    "min_valid_levels": 5, "max_distance_km": 300.0, "max_time_s": 900.0,
    "min_fraction": 0.5, "min_phase_cycles": 0.025, "check_link": True,
    "n_waves": 1, "peak_rule": "consistent", "taper": False,
    "taper_length_km": 5.0, "full_spectrum": False,
}
PEAK_RULES = ("consistent", "findpeaks")
TAPER_DEFAULT_KM = (0.0, 100.0)  # gwanalyse_limb.m TaperLimits, widened to the data
TAPER_LATTICE_TOLERANCE = 1e-6  # of a level step: (top - bottom) / dz is whole

# swath presets (clean set); per-dimension values are in the Dataset's order
# (along_track, cross_track, level) and a scalar applies to all three
CLEAN_SWATH = {
    "c": 0.25, "n_scales": 1000, "min_wavelength_km": None,
    "max_wavelength_km": None, "boost": True, "height_scaling": None,
    "height_reference_km": 42.0, "vertical_sign": "phase",
    "copy_top_level": False, "zero_phase_nan": False, "min_segment_rows": 4,
    "link_weight_min": 0.2, "n_batches": None, "amplitude_at_peak": True,
    "zero_horizontal_wavenumbers": True, "link": "level",
}
# swath_2dp1: the dimension linked by cospectra (the other two are transformed)
LINKS = ("level", "along_track", "cross_track")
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


# supporting functions: options and input


def _resolve_options(preset, set_name, given):
    """The options of a set, with the caller's overrides; unknown names raise."""
    if set_name not in ("default", "legacy"):
        raise ValueError(f"options is {set_name!r}; it must be 'default' or "
                         "'legacy'.")
    if preset in SWATH_PRESETS:
        opt = dict(CLEAN_SWATH)
        if set_name == "legacy":  # gwanalyse_airs_3d.m: scaling on the 3-D route only
            opt.update(boost=True, vertical_sign="fft", copy_top_level=True,
                       zero_phase_nan=True, amplitude_at_peak=False,
                       zero_horizontal_wavenumbers=False,
                       height_scaling="piecewise" if preset == "swath_3d" else None)
        unknown = sorted(set(given) - set(CLEAN_SWATH))
        if unknown:
            raise ValueError(f"unknown option(s) {', '.join(unknown)}; known: "
                             f"{', '.join(CLEAN_SWATH)}.")
        opt.update(given)
        if int(opt["min_segment_rows"]) < 2:
            raise ValueError("min_segment_rows must be at least 2.")
        if not 0 <= float(opt["link_weight_min"]) < 1:
            raise ValueError("link_weight_min must be in [0, 1).")
        if opt["n_batches"] is not None and int(opt["n_batches"]) < 1:
            raise ValueError("n_batches must be None (automatic) or at least 1.")
        if opt["vertical_sign"] not in ("phase", "fft"):
            raise ValueError(f"vertical_sign is {opt['vertical_sign']!r}; use "
                             "'phase' or 'fft'.")
        _check_link(preset, set_name, opt)
        if preset == "swath_2d" and opt["height_scaling"] not in (None, False):
            raise ValueError("height_scaling is for swath_3d and swath_2dp1: "
                             "the 2-D transform of a level does not depend on "
                             "the other levels.")
        return opt
    opt = dict(CLEAN)
    if set_name == "legacy":
        opt.update(scales="unpadded", boost=True, peak_rule="findpeaks",
                   drop_first_scale=(preset == "limb_pairs"))
    unknown = sorted(set(given) - set(CLEAN))
    if unknown:
        raise ValueError(f"unknown option(s) {', '.join(unknown)}; known: "
                         f"{', '.join(CLEAN)}.")
    opt.update(given)
    n_waves = opt["n_waves"]
    if isinstance(n_waves, bool) or int(n_waves) != n_waves or n_waves < 1:
        raise ValueError(f"n_waves is {n_waves!r}; it must be a whole number, 1 or "
                         "more.")
    opt["n_waves"] = int(n_waves)
    # MATLAB Analysis 1 drops the first scale only with NPeaks above 1
    if set_name == "legacy" and preset == "limb_1d" and "drop_first_scale" not in given:
        opt["drop_first_scale"] = opt["n_waves"] > 1
    if opt["peak_rule"] not in PEAK_RULES:
        raise ValueError(f"peak_rule is {opt['peak_rule']!r}; use "
                         f"{' or '.join(map(repr, PEAK_RULES))}.")
    taper = opt["taper"]
    if not (taper is False or taper is True or (
            np.size(taper) == 2 and np.all(np.isfinite(np.asarray(taper, float)))
            and float(taper[0]) < float(taper[1]))):
        raise ValueError(f"taper is {taper!r}; use False, True or (bottom_km, "
                         "top_km) with bottom below top.")
    if not float(opt["taper_length_km"]) > 0:
        raise ValueError("taper_length_km must be above 0.")
    return opt


def _check_link(preset, set_name, opt):
    """Refuse link values, and options that keep no meaning with them; the key
    is recorded for swath_2dp1 only."""
    link = opt["link"] if preset == "swath_2dp1" else opt.pop("link")
    if link not in LINKS:
        raise ValueError(f"link is {link!r}; use one of {', '.join(LINKS)}.")
    if link == "level":
        return
    if preset != "swath_2dp1":
        raise ValueError("link is a swath_2dp1 option.")
    if set_name == "legacy":
        raise ValueError("matlab_compat=True links levels only (as MATLAB): "
                         "link must be 'level'.")
    if opt["vertical_sign"] != "phase":
        raise ValueError("vertical_sign='fft' is for link='level' only: with "
                         f"link={link!r} every sign is measured.")
    if opt["copy_top_level"]:
        raise ValueError("copy_top_level is for link='level' only: adjacent "
                         "steps give the last step its own value.")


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
    if np.nanmean(dz) <= 0:
        raise ValueError("the levels are in descending height order: reverse "
                         "the level dimension first.")
    if pairs:  # pairs combine spectra by level index: one height grid for all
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
    if opt["taper"] is False:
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


def _spacing_spread(ds, dims, dim):
    """(std/mean spread of the steps along dim, coordinate used), or (None, None).
    along_track: the largest spread within one segment.
    """
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)  # (all-NaN, one step)
        if dim == "level" and "altitude" in ds:
            alt = _level_last(_heights(ds, dims), dims)[0]
            return _spread(np.diff(alt, axis=1)), "altitude"
        name = _SPACING_COORDS.get(dim)
        if name is None or name not in ds or ds[name].dims != (dim,):
            return None, None
        steps = np.diff(np.asarray(ds[name].values, dtype=np.float64))
        if dim == "along_track" and "segment" in ds and ds["segment"].dims == (dim,):
            segment = np.asarray(ds["segment"].values)
            spreads = [_spread(steps[(segment[1:] == s) & (segment[:-1] == s)])
                       for s in np.unique(segment)]
            spreads = [s for s in spreads if np.isfinite(s)]
            return (max(spreads, key=abs) if spreads else np.nan), name
        return _spread(steps), name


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


def _positive(a):
    """True where an amplitude is finite and above 0 (a peak was found)."""
    return np.isfinite(a) & (a > 0)


def _ratio(boosted, voice):
    """amplitude_boosted / amplitude_voice; NaN where the voice amplitude is 0/NaN."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(voice > 0, np.asarray(boosted, dtype=np.float64) / voice,
                        np.nan)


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
        "analysis": json.dumps(record),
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

_VOICE_COMMENT = ("not boosted: abs of the voice chosen at this point; a lower bound "
                  "for a compact wave packet; use it to decide whether a wave is "
                  "present")
_BOOSTED_COMMENT = ("Hilbert-boosted (ndst): the voice scaled by one number so that "
                    "its mean equals the mean envelope of the input, then "
                    "sqrt(abs(scaled voice) x envelope of the input at the point); "
                    "partly the envelope of the whole input (noise and other waves "
                    "included), so it depends on the rest of the array; for the "
                    "amplitude of an isolated wave")
_BOOST_COMMENT = ("boosted over unboosted amplitude; NaN where the unboosted one is "
                  "0 or NaN")
_HILBERT_NAME = "S-transform-filtered Hilbert amplitude of the input (ndst HA)"
_HILBERT_COMMENT = ("abs of the Hilbert transform of the input (each transform's "
                    "input, mean removed) after its spectrum is weighted by the "
                    "largest S-transform window over all scales; the envelope of "
                    "all waves (and noise) at the point, not of the chosen voice "
                    "alone")


def _amplitude_attrs(key):
    """amplitude_kind and comment of an amplitude variable."""
    if key.startswith("amplitude_boosted"):
        return {"amplitude_kind": "boosted", "comment": _BOOSTED_COMMENT}
    if key == "amplitude_hilbert":
        return {"amplitude_kind": "hilbert", "comment": _HILBERT_COMMENT}
    if key == "amplitude_covarying":
        return {"amplitude_kind": "voice", "comment": (
            "geometric mean of the unboosted voice amplitudes of the two linked "
            "profiles or levels at the cospectrum peak (never boosted)")}
    return {"amplitude_kind": "voice", "comment": _VOICE_COMMENT}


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
    record = {
        "preset": preset, "matlab_compat": set_name == "legacy",
        "options": {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                    for k, v in opt.items()},
        "boost": bool(opt["boost"]),
        "variable": var, "scales_used": [float(scales[0]), float(scales[-1]),
                                         int(scales.size)],
        "level_spacing_km": [float(np.nanmin(data["dz"])),
                             float(np.nanmax(data["dz"]))],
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
        "analysis": json.dumps(record),
    })
    return result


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
        "analysis": json.dumps(record),
    })
    return result
