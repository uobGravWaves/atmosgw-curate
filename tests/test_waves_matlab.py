"""analysis.waves (matlab_compat=True) against gwanalyse_limb.m.

Reference: ``gwanalyse_limb_reference.mat`` in reference_dir (SHA-256 pinned
below), made by MatlabFunctions-Tests/test_gwanalyse_limb.m with MATLAB
R2024b Update 6 on 2026-11-29. gwanalyse_limb is from
uobGravWaves/MultiInstrumentFunctions 52518fc
(the reference file does not record the commit; taken to be it, accepted by
C. Wright, 2026-12-05). It holds the real inputs (HIRDLS and
SABER 2007-01-01, [profile x level], the first 2 h and 6 h) and the outputs
of each call. Here the same inputs go through ``detrend`` (Savitzky-Golay as
MATLAB, ``fill_nan="zero", fill_ends=True``, no tropopause kink mask) and
``analyse_waves(matlab_compat=True)``, so the whole chain from raw profiles is
compared. Cases: HIRDLS Analysis 1 (HIRDLS_A1), HIRDLS and SABER Analysis 2
(HIRDLS_A2, SABER_A2), HIRDLS_nodist (NoDistDiscard), HIRDLS_options (MinLz 4,
MaxLz 25, STc 0.5, SGLength 12, SGOrder 3, MaxdX 500, MindPhi 0.05). NPeaks 2,
PadandTaper and FullST: see ``OPTION_CASES`` below.

MATLAB gives NaN where a test fails; analyse_waves keeps the values and flags, so
the comparison is made where MATLAB's FailReason is 0, the FailReason is
rebuilt from the flag bits (precedence 4, 6, 2, 1, 3; the "input missing" test
for pairs on the first profile only, as MATLAB), and must match exactly.

Mapping: A -> amplitude_boosted (Analysis 1, boosted; amplitude_voice is the same
voice unboosted and is not compared here) or amplitude_covarying (pairs);
Lz = 1 / wavenumber_level; Lh = abs(1 / wavenumber_link); Lat, Lon
-> latitude, longitude (pair midpoints). The last MATLAB row (no partner) is
code 6. Time is not compared (MATLAB keeps the first profile's time; analyse_waves
the midpoint).

Tolerances (largest seen 2026-11-30 in brackets; the transform runs in single
precision in both, so differences are single-precision rounding):
- A: rtol 5e-6 [1.2e-6].
- Lz: rtol 1e-6 [5.4e-8] (the frequency is the same number; float32 output).
- Lh: rtol 5e-5 [4.7e-6]; larger because a phase difference near MindPhi
  (0.025 cycles) amplifies single-precision error.
- Lat, Lon: 1e-9 degrees [2.8e-14] (mean of unit vectors against meanm).
- FailReason: exact. A phase difference within single-precision rounding of
  MindPhi, or an argmax tie in float32, could flip a point: none seen (0 of
  more than 150 000 points).

Skipped (not passed) if reference_dir is not set or the file is absent.

Swaths (swath_3d, swath_2dp1, swath_2d with matlab_compat=True):
``gwanalyse_airs_3d_reference.mat`` (SHA-256 below), made by
tests/matlab/make_waves_airs_reference.m with MATLAB R2024b Update 6 on
2026-11-30, from the AIRS granules 53 and 3 of 2007-01-01 as prepared
by prep_airs_3d (Tp, [cross x along x level]). For each: gwanalyse_airs_3d on the
3-D route and the 2D+1 route, with default options and with non-default ones
(NScales 300, c, ZRange, wavelength limits, HeightScaling off), and nph_ndst on
three single levels (swath_2d). The saved inputs go straight into a Dataset in
the swath format (the comparison tests analyse_waves, not the loader), with the
spacing MATLAB used; the levels are cut to ZRange as MATLAB does.

What is compared, and why not exactly. ndst is nph_ndst.m with the Hilbert mask
corrected (``ndst`` docs/validation.md, change A1): about 70 of 85,000 conjugate
pairs per 3-D AIRS granule were assigned to the wrong half-space in MATLAB, which
changes every voice by up to 2 % of the field maximum and so, at near-ties, which
voice is the largest. The same code run through ndst's faithful port of nph_ndst.m
(scratch check, docs/validation.md) agrees with this reference to single-precision
rounding in every case, so these differences come from A1 and nothing else. The
tests therefore measure agreement and bound it, with these measures:
- "same vector": the point's horizontal wavenumbers (and, in 3-D, the vertical
  one too) are those of MATLAB to 1e-6 relative: the same voice was chosen.
- A: |A - A_matlab| / max(A_matlab), its 99th percentile and maximum.
- the vertical wavenumber, 2D+1: relative difference at same-vector points
  (it follows from a phase difference, so it feels the 1 % voice differences).
- phase (3-D) and phase difference (2D+1, MATLAB's Ph = lower minus upper =
  -phase_difference): difference modulo 2 pi at same-vector points.
The bounds are the worst of the 2 granules x 2 cases per route (measured
2026-11-30, noted beside each) with a margin of 1.5 to 2.

Tight check: ``test_swath_tight_against_gwanalyse_airs_3d`` and
``test_swath_2d_tight_against_nph_ndst`` replace ``ndst`` inside _waves_swath.py by the
faithful (uncorrected) port of nph_ndst.m, ``tests/nph_ndst.py`` of the ``ndst``
repository, and ``guided_fourier_scales`` by MATLAB's scale choice, then compare
with the reference at single-precision tolerances (stated at ``TIGHT``). The port
is read from a sibling checkout, ``<repository>/../ndst/tests/nph_ndst.py``; these
tests are skipped (not passed) if that file or the reference is absent.
"""

import hashlib
import importlib
import importlib.util
import warnings
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from conftest import mark_gridded

from atmosgw.curate.analysis import analyse_waves, detrend
from atmosgw.curate.data import states
from atmosgw.curate.matlab_time import datenum_to_datetime
from atmosgw.curate.paths import DataDirNotSetError, reference_dir
from atmosgw.curate.readers import read_mat

SHA256 = "470c49df2368c3ff2cc9b6df829999a49b346721b5ce15c4771b4813cc67ecf5"
PL = ("profile", "level")
RTOL_A = 5e-6
RTOL_LZ = 1e-6
RTOL_LH = 5e-5
ATOL_DEG = 1e-9

# name, input, preset, detrend options, analyse_waves options
CASES = [
    ("HIRDLS_A1", "HIRDLS", "limb_1d", {}, {}),
    ("HIRDLS_A2", "HIRDLS", "limb_pairs", {}, {}),
    ("SABER_A2", "SABER", "limb_pairs", {}, {}),
    ("HIRDLS_nodist", "HIRDLS", "limb_pairs", {}, {"check_link": False}),
    ("HIRDLS_options", "HIRDLS", "limb_pairs", {"window": 12, "order": 3},
     {"min_wavelength_km": 4, "max_wavelength_km": 25, "c": 0.5,
      "max_distance_km": 500, "min_phase_cycles": 0.05}),
]


@pytest.fixture(scope="module")
def reference():
    try:
        file = reference_dir() / "gwanalyse_limb_reference.mat"
    except (DataDirNotSetError, FileNotFoundError) as error:
        pytest.skip(f"no reference folder: {error}")
    if not file.is_file():
        pytest.skip(f"{file} not found")
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    assert digest == SHA256, f"{file} is not the pinned reference"
    return read_mat(file)


def _dataset(inp):
    temp = np.asarray(inp["Temp"], dtype=float)
    flag = states.new_flags(temp.shape)
    states.set_state(flag, np.isnan(temp), "missing")
    ds = xr.Dataset({
        "latitude": (PL, np.asarray(inp["Lat"], dtype=float)),
        "longitude": (PL, np.asarray(inp["Lon"], dtype=float)),
        "time": (PL, datenum_to_datetime(np.asarray(inp["Time"], dtype=float), "us")),
        "altitude": (PL, np.asarray(inp["Alt"], dtype=float)),
        "temperature": (PL, temp, {"units": "K"}),
        "temperature_flag": (PL, flag, states.flag_attrs()),
    })
    ds.attrs["format"] = "profile"
    return mark_gridded(ds)  # (MATLAB's inputs: on a regular height grid)


def _fail_reason(flag, missing_first):
    """MATLAB FailReason from the flag bits (precedence 4, 6, 2, 1, 3, 5)."""
    code = np.zeros(flag.shape)
    code[(flag & 16) > 0] = 5
    for bit, value in ((4, 3), (1, 1), (2, 2), (32, 6)):
        code[(flag & bit) > 0] = value
    code[missing_first] = 4
    return code


def _close(got, want, good, rtol, name):
    got, want = np.asarray(got, float)[good], np.asarray(want, float)[good]
    assert np.isfinite(got).all() and np.isfinite(want).all(), name
    assert np.allclose(got, want, rtol=rtol, atol=0), (
        f"{name}: largest relative difference "
        f"{np.max(np.abs(got - want) / np.abs(want)):.3g} (rtol {rtol})")


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_against_gwanalyse_limb(reference, case):
    name, source, preset, det_options, options = case
    want = reference["Out"][name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # (FilledValuesWarning)
        detrended = detrend(_dataset(reference["In"][source]), fill_nan="zero",
                            fill_ends=True, mask_tropopause_kink=False,
                            **det_options)
    got = analyse_waves(detrended, preset, matlab_compat=True, **options)
    flag = got["wave_flag"].values
    fail = np.asarray(want["FailReason"])
    pert = detrended["temperature_perturbation"]
    missing = (~np.isfinite(pert.values)) | states.has_state(
        detrended["temperature_perturbation_flag"].values, "filled")
    if preset == "limb_1d":
        n = fail.shape[0]
        assert np.array_equal(_fail_reason(flag, missing), fail)
        good = fail == 0
        assert good.sum() > 1000  # (not an empty comparison)
        _close(got["amplitude_boosted"], want["A"], good, RTOL_A, "A")
        _close(1 / got["wavenumber_level"].values.astype(float), want["Lz"], good,
               RTOL_LZ, "Lz")
        return
    n = got.sizes["pair"]
    assert n == fail.shape[0] - 1
    assert (fail[-1] == 6).all()  # the last profile has no partner
    assert np.array_equal(_fail_reason(flag, missing[:-1]), fail[:n])
    good = fail[:n] == 0
    assert good.sum() > 1000
    sl = {k: np.asarray(want[k])[:n] for k in ("A", "Lz", "Lh", "Lat", "Lon")}
    _close(got["amplitude_covarying"], sl["A"], good, RTOL_A, "A")
    _close(1 / got["wavenumber_level"].values.astype(float), sl["Lz"], good,
           RTOL_LZ, "Lz")
    _close(np.abs(1 / got["wavenumber_link"].values.astype(float)), sl["Lh"], good,
           RTOL_LH, "Lh")
    for out, key in (("latitude", "Lat"), ("longitude", "Lon")):
        g, w = got[out].values[good], sl[key][good]
        assert np.allclose(g, w, rtol=0, atol=ATOL_DEG), out


# ------------------------------------------------- several waves, taper, spectrum
#
# The same reference holds NPeaks 2 (Analysis 1 and 2), PadandTaper and FullST
# calls on the real inputs, and synthetic ones made in memory by
# test_gwanalyse_limb.m make_synthetic (6 profiles on 15:1:65 km, quadratic
# background, 2 K waves; rebuilt here exactly, no jitter). Mapping as above, with:
# NPeaks -> n_waves (wave dimension last, as MATLAB's third); Analysis 1 with
# NPeaks above 1 reports MATLAB's unboosted abs(ST) -> amplitude_voice; where a
# pair has fewer peaks than NPeaks MATLAB leaves FailReason 0 (A NaN) and
# analyse_waves flags no_peak, so those points are code 5 here; FullST ->
# spectrum_real + 1j spectrum_imag where MATLAB is finite (MATLAB is NaN at
# missing levels; values are kept here), Freqs -> spectrum_wavenumber. MATLAB's
# FullST is not conjugated (nph_ndst.m's conjugating transpose is undone by
# gwanalyse_limb.m's ST'), so it is compared with ndst's spectrum directly.
# Tolerances as above (largest seen 2026-12-04: A 1.5e-6, Lz 5.8e-8, Lh 6.0e-6;
# FailReason exact in all 8 cases); the spectrum: |difference| at most 2e-6 of
# the profile's largest abs [3.5e-7], single-precision rounding; the wavenumbers
# 1e-12 relative [6.9e-16].
RTOL_SPECTRUM = 2e-6
RTOL_FREQS = 1e-12
D0 = 733043.0  # datenum(2007, 1, 1)


def _synthetic(lz, step):
    """make_synthetic of test_gwanalyse_limb.m without jitter: waves of vertical
    wavelength lz (km), phase advancing 0.1 step cycle per profile."""
    k, z = np.arange(6)[:, None], np.arange(15.0, 66.0)
    alt = np.tile(z, (6, 1))
    temp = 250 - 0.5 * (alt - 40) + 0.01 * (alt - 40) ** 2
    for lz_j, step_j in zip(lz, step):
        temp = temp + 2 * np.cos(2 * np.pi * alt / lz_j + k * 2 * np.pi * 0.1 * step_j)
    return {"Alt": alt, "Lat": np.tile(k * 0.9, (1, z.size)), "Lon": np.zeros_like(alt),
            "Time": np.tile(D0 + k * 60 / 86400, (1, z.size)), "Temp": temp}


def _first_40(inp):
    return {k: np.asarray(inp[k])[:40] for k in ("Lat", "Lon", "Alt", "Time", "Temp")}


# name, input (from the reference's In, or built), preset, options, waves
OPTION_CASES = [
    ("HIRDLS_A1_NP2", lambda r: r["In"]["HIRDLS"], "limb_1d", {"n_waves": 2}, 2),
    ("HIRDLS_A2_NP2", lambda r: r["In"]["HIRDLS"], "limb_pairs", {"n_waves": 2}, 2),
    ("SABER_taper", lambda r: r["In"]["SABER"], "limb_pairs", {"taper": True}, 1),
    ("HIRDLS_FullST", lambda r: _first_40(r["In"]["HIRDLS"]), "limb_pairs",
     {"full_spectrum": True}, 1),
    ("Syn_2waves_A1", lambda r: _synthetic([4, 9], [1, 2]), "limb_1d",
     {"n_waves": 2}, 2),
    ("Syn_2waves_A2", lambda r: _synthetic([4, 9], [1, 2]), "limb_pairs",
     {"n_waves": 2}, 2),
    ("Syn_FullST", lambda r: _synthetic([6], [1]), "limb_1d",
     {"full_spectrum": True}, 1),
    ("Syn_taper", lambda r: _synthetic([6], [1]), "limb_pairs", {"taper": True}, 1),
]


@pytest.mark.parametrize("case", OPTION_CASES, ids=[c[0] for c in OPTION_CASES])
def test_waves_taper_and_spectrum_against_gwanalyse_limb(reference, case):
    name, source, preset, options, n_waves = case
    want = reference["Out"][name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # (FilledValuesWarning)
        detrended = detrend(_dataset(source(reference)), fill_nan="zero",
                            fill_ends=True, mask_tropopause_kink=False)
    got = analyse_waves(detrended, preset, matlab_compat=True, **options)
    missing = (~np.isfinite(detrended["temperature_perturbation"].values)) | \
        states.has_state(detrended["temperature_perturbation_flag"].values, "filled")
    fail = np.asarray(want["FailReason"], float)
    amplitude = np.asarray(want["A"], float)
    if preset == "limb_1d":
        rows = slice(None)
        amp = got["amplitude_voice" if n_waves > 1 else "amplitude_boosted"]
    else:
        assert (fail[-1] == 6).all()  # the last profile has no partner
        rows = slice(0, got.sizes["pair"])
        missing = missing[:-1]
        amp = got["amplitude_covarying"]
        fail = np.where((fail == 0) & np.isnan(amplitude), 5, fail)
    if n_waves > 1:
        assert got["wave_flag"].dims[-1] == "wave"
        missing = np.repeat(missing[..., None], n_waves, axis=2)
    fail = fail[rows]
    assert np.array_equal(_fail_reason(got["wave_flag"].values, missing), fail)
    good = fail == 0
    assert good.sum() > (1000 if name[:3] != "Syn" else 200)
    _close(amp, amplitude[rows], good, RTOL_A, "A")
    _close(1 / got["wavenumber_level"].values.astype(float),
           np.asarray(want["Lz"])[rows], good, RTOL_LZ, "Lz")
    if preset == "limb_pairs":
        _close(np.abs(1 / got["wavenumber_link"].values.astype(float)),
               np.asarray(want["Lh"])[rows], good, RTOL_LH, "Lh")
    if "FullST" in want:
        full = np.asarray(want["FullST"])
        spectrum = got["spectrum_real"].values + 1j * got["spectrum_imag"].values
        assert spectrum.shape == full.shape
        finite = np.isfinite(full)
        assert finite.sum() > 5000
        largest = np.nanmax(np.abs(full), axis=(1, 2), keepdims=True)
        error = (np.abs(spectrum - full) / largest)[finite]
        assert error.max() <= RTOL_SPECTRUM, error.max()
        freqs = np.asarray(want["Freqs"], float).ravel()
        assert np.allclose(got["spectrum_wavenumber"].values, freqs, rtol=RTOL_FREQS,
                           atol=0)


# ------------------------------------------------------------------ swaths

SWATH_SHA256 = "4b5d2c883e3325e3f1a7a0efa7ca147117aaa515b22e5a496f85eee3c295e14d"
P2 = ("along_track", "cross_track")
P3 = ("along_track", "cross_track", "level")
SAME_RTOL = 1e-6  # the same wavenumber: float32 frequencies of the same scale
# options of each case in the Dataset's order (along_track, cross_track, level);
# MATLAB's are [XT AT Z] = [cross along level]; ZRange cuts the levels
SWATH_CASES = {
    "D3_default": ("swath_3d", {}),
    "D3_options": ("swath_3d", dict(
        n_scales=300, c=[0.4, 0.5, 0.5], height_scaling=None,
        min_wavelength_km=[30, 30, 6], max_wavelength_km=[1000, 1000, 40])),
    "P1_default": ("swath_2dp1", {}),
    "P1_options": ("swath_2dp1", dict(
        n_scales=300, c=[0.4, 0.5, 0.5], min_wavelength_km=[30, 30, 0],
        max_wavelength_km=[1000, 1000, 1e9])),
}
# bounds: same-vector fraction at least, A quantities at most, ...
# measured 2026-11-30 (worst of 2 granules), in brackets
BOUNDS = {
    "D3_default": dict(same=0.85, a99=0.006, amax=0.03, phase99=0.15,
                       f3_equal=0.99),
    # [0.898; 0.0030, 0.013; 0.068; 1.0]
    "D3_options": dict(same=0.95, a99=0.008, amax=0.03, phase99=0.1,
                       f3_equal=0.99),
    # [0.976; 0.0036, 0.011; 0.043; 1.0]
    "P1_default": dict(same=0.95, a99=0.004, amax=0.01, f3_5pc=0.98,
                       ph_01=0.99),
    # [0.982; 0.0017, 0.0043; 0.99+; 0.99+]
    "P1_options": dict(same=0.97, a99=0.005, amax=0.03, f3_5pc=0.98,
                       ph_01=0.99),
    # [0.991; 0.0025, 0.014; 0.99+; 0.99+]
}


@pytest.fixture(scope="module")
def airs_reference():
    try:
        file = reference_dir() / "gwanalyse_airs_3d_reference.mat"
    except (DataDirNotSetError, FileNotFoundError) as error:
        pytest.skip(f"no reference folder: {error}")
    if not file.is_file():
        pytest.skip(f"{file} not found")
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    assert digest == SWATH_SHA256, f"{file} is not the pinned reference"
    return read_mat(file)["Ref"]


def _along_first(x):
    """MATLAB [cross x along x level] -> Dataset [along x cross x level]."""
    return np.transpose(np.asarray(x), (1, 0, 2))


def _swath(tp, altitude, spacing):
    """Detrended swath Dataset from MATLAB's Tp and its spacing [XT AT Z]."""
    pert = _along_first(tp).astype(float)
    n_a, n_c, _ = pert.shape
    flag = states.new_flags(pert.shape)
    ds = xr.Dataset({
        "altitude": (("level",), np.ravel(altitude).astype(float), {"units": "km"}),
        "temperature_perturbation": (P3, pert, {"units": "K"}),
        "temperature_perturbation_flag": (P3, flag, states.flag_attrs()),
        "segment": (("along_track",), np.ones(n_a)),
        "distance_along": (("along_track",), spacing[1] * np.arange(n_a)),
        "distance_cross": (("cross_track",), spacing[0] * np.arange(n_c)),
    })
    ds.attrs["format"] = "swath"
    return ds


def _case(reference, granule, case):
    inp, out = reference["In"][granule], reference["Out"][granule][case]
    z = np.ravel(inp["ret_z"])
    zrange = np.ravel(out["ZRange"])
    cut = (z >= zrange[0]) & (z <= zrange[1])
    spacing = np.ravel(out["Spacing"])
    return _swath(np.asarray(inp["Tp"])[:, :, cut], z[cut], spacing), out


def _mod_2pi(x):
    return np.abs(np.angle(np.exp(1j * np.asarray(x, dtype=float))))


@pytest.mark.parametrize("granule", ["G53", "G3"])
@pytest.mark.parametrize("case", list(SWATH_CASES))
def test_swath_against_gwanalyse_airs_3d(airs_reference, granule, case):
    preset, options = SWATH_CASES[case]
    bound = BOUNDS[case]
    ds, want = _case(airs_reference, granule, case)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = analyse_waves(ds, preset, matlab_compat=True, **options)
    assert got["wave_flag"].values.max() == 0
    amp = got["amplitude_boosted"].values.astype(float)  # MATLAB boosts
    a_ref = _along_first(want["A"]).astype(float)
    assert amp.shape == a_ref.shape and amp.size > 100_000
    rel = np.abs(amp - a_ref) / a_ref.max()  # of the field maximum
    assert np.quantile(rel, 0.99) < bound["a99"], np.quantile(rel, 0.99)
    assert rel.max() < bound["amax"], rel.max()
    k1, k2 = (got["wavenumber_cross_track"].values.astype(float),
              got["wavenumber_along_track"].values.astype(float))
    r1 = _along_first(want["F1"]).astype(float)
    r2 = _along_first(want["F2"]).astype(float)
    k3, r3 = (got["wavenumber_level"].values.astype(float),
              _along_first(want["F3"]).astype(float))
    same = (np.abs(k1 - r1) <= SAME_RTOL * np.abs(r1)) & (
        np.abs(k2 - r2) <= SAME_RTOL * np.abs(r2))
    assert same.mean() >= bound["same"], same.mean()
    assert (np.sign(k3) == np.sign(r3)).all()  # the vertical sign: MATLAB's, by "fft"
    if preset == "swath_3d":
        f3_equal = np.abs(k3 - r3) <= SAME_RTOL * np.abs(r3)
        assert f3_equal[same].mean() >= bound["f3_equal"]
        phase = got["phase"].values.astype(float) - _along_first(want["Phase"])
        assert np.quantile(_mod_2pi(phase)[same & f3_equal], 0.99) < bound["phase99"]
        return
    assert (np.abs(k3 - r3) <= 0.05 * np.abs(r3))[same].mean() >= bound["f3_5pc"]
    ph = _mod_2pi(-got["phase_difference"].values.astype(float)
                  - _along_first(want["Ph"]))
    assert (ph[same] < 0.1).mean() >= bound["ph_01"]


@pytest.mark.parametrize("granule", ["G53", "G3"])
def test_swath_2d_against_nph_ndst(airs_reference, granule):
    """swath_2d is nph_ndst on each level (guided, 1000 scales, c 0.25): with
    boosting (legacy set) against MATLAB's boosted A, without (default) against
    its 'noboost' call. Same vector: 0.985-1.0 observed (>= 0.95 required);
    |dA| / max(A): 99th percentile 0.002 observed (< 0.005), max 0.004 (< 0.01);
    phase at same-vector points, 99th percentile 0.016 (< 0.04)."""
    two = airs_reference["Out"][granule]["TwoD"]
    z = np.ravel(airs_reference["In"][granule]["ret_z"])
    levels = np.ravel(two["Level"])
    cut = np.isin(z, levels)
    spacing = np.ravel(two["Spacing"])
    ds = _swath(np.asarray(airs_reference["In"][granule]["Tp"])[:, :, cut], z[cut],
                [spacing[0], spacing[1], 3.0])
    for options, suffix in (({"matlab_compat": True}, ""), ({}, "n")):
        got = analyse_waves(ds, "swath_2d", **options)
        # MATLAB's boosted A is amplitude_boosted, its 'noboost' A amplitude_voice
        a = got["amplitude_voice" if suffix else "amplitude_boosted"].values
        a, a_ref = a.astype(float), _along_first(two["A" + suffix]).astype(float)
        k1 = got["wavenumber_cross_track"].values.astype(float)
        k2 = got["wavenumber_along_track"].values.astype(float)
        r1 = _along_first(two["F1" + suffix]).astype(float)
        r2 = _along_first(two["F2" + suffix]).astype(float)
        same = (np.abs(k1 - r1) <= SAME_RTOL * np.abs(r1)) & (
            np.abs(k2 - r2) <= SAME_RTOL * np.abs(r2))
        assert same.mean() >= 0.95, (suffix, same.mean())
        rel = np.abs(a - a_ref) / a_ref.max()
        assert np.quantile(rel, 0.99) < 0.005 and rel.max() < 0.01, (suffix, rel.max())
        d = _mod_2pi(got["phase"].values.astype(float)
                     - _along_first(two["Phase" + suffix]))
        assert np.quantile(d[same], 0.99) < 0.04, suffix


# ------------------------------------------------- tight check (faithful port)

PORT_FILE = Path(__file__).resolve().parents[2] / "ndst" / "tests" / "nph_ndst.py"
# Tolerances, from the largest differences measured 2026-12-01 (both granules, all
# cases; the transform is single precision in both, so these are float32 rounding):
# - A: relative to the field maximum, 1e-6 [3.6e-7].
# - F1, F2 (horizontal wavenumbers): identical but at near-tie points, where
#   another voice wins (argmax tie in float32); "same" means within 1e-6 relative
#   [0 at all other points]. The number of such points is bounded per case in
#   TIE_POINTS (measured: 1 point of 170 100 in swath_3d G3 default; 2 in
#   swath_2dp1 G3 default; none in the other cases).
# - F3 at same-vector points: swath_3d identical; swath_2dp1 within 1e-7 km^-1
#   absolute [6e-8: float32 rounding of the phase of near-zero wavenumbers] or
#   1e-6 relative.
# - phase (phase difference, 2D+1) modulo 2 pi at same-vector points: 5e-6 rad
#   [2.4e-6].
TIGHT = {"A": 1e-6, "rtol_k": 1e-6, "f3_atol": 1e-7, "f3_rtol": 1e-6, "phase": 5e-6}
TIE_POINTS = {("G3", "D3_default"): 1, ("G3", "P1_default"): 2}


@pytest.fixture(scope="module")
def port():
    if not PORT_FILE.is_file():
        pytest.skip(f"faithful port of nph_ndst.m not found: {PORT_FILE} "
                    "(needs a sibling checkout of ndst)")
    spec = importlib.util.spec_from_file_location("nph_ndst_port", PORT_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Guided:
    """Stand-in for the scale array of ndst's guided mode: the port is called
    with MATLAB's scalar (guided) form and the limits, as MATLAB does."""

    def __init__(self, n_dims, n_scales, lo, hi):
        self.shape = (n_dims, n_scales)
        self.n_scales, self.lo, self.hi = n_scales, lo, hi


def _install_port(monkeypatch, port):
    """Run _waves_swath.py's ndst calls and scale choice through the faithful port."""
    waves = importlib.import_module("atmosgw.curate.analysis._waves_swath")

    def finddomfreqs(x, nfreqs):
        """nph_finddomfreqs of nph_2dst_plus1.m: MATLAB's sort and pairing."""
        f = port.hermitian_fftn(np.asarray(x, float))
        ab = np.abs(f).ravel(order="F")
        im = f.imag.ravel(order="F")
        order = np.argsort(-ab, kind="stable")
        first = order[im[order] != 0][0::2]
        index = np.unravel_index(first, f.shape, order="F")
        scales, good = [], np.ones(first.size, bool)
        for n in range(f.ndim):
            s = port.fft_scale_vector(f.shape[n])[index[n]].astype(float)
            scales.append(s)
            good &= s != 0
        return np.vstack([s[good] for s in scales])[:, :nfreqs]

    # the MATLAB port has no zero scales (ndst 'zeroscales'): requests are dropped,
    # so these runs compare the code around the transform with MATLAB's
    def guided(x, n_scales, spacing, lo, hi, zero_scales=None):
        if x.ndim == 3 and lo is None and hi is None:  # 2D+1: nph_finddomfreqs
            return finddomfreqs(x, n_scales), None
        return _Guided(x.ndim, n_scales, lo, hi), None

    def ndst(x, scales, spacing, c, *options):
        if "zeroscales" in options:
            i = options.index("zeroscales")
            options = options[:i] + options[i + 2:]
        if isinstance(scales, _Guided):
            limits = []
            if scales.hi is not None:
                limits += ["maxwavelengths", np.asarray(scales.hi, float)]
            if scales.lo is not None:
                limits += ["minwavelengths", np.asarray(scales.lo, float)]
            scales = scales.n_scales
            options = (*options, *limits)
        return port.nph_ndst(x, scales, spacing, c, *options)

    monkeypatch.setattr(waves, "ndst", ndst)
    monkeypatch.setattr(waves, "guided_fourier_scales", guided)


def _tight_compare(got, want, granule, case):
    """got, want: dicts of A, F1, F2, phase and (if present) F3, each [along x
    cross x level]. A, F1, F2 where finite in both; F3 and phase where, in
    addition, the horizontal wavevector is the same."""
    both = np.isfinite(got["A"]) & np.isfinite(want["A"])
    assert both.mean() > 0.9
    d_a = np.abs(got["A"] - want["A"])[both] / np.abs(want["A"][both]).max()
    assert d_a.max() <= TIGHT["A"], d_a.max()
    same = np.ones(both.shape, bool)
    for k in ("F1", "F2"):
        ok = np.isfinite(got[k]) & np.isfinite(want[k])
        same &= ok & (np.abs(got[k] - want[k]) <= TIGHT["rtol_k"] * np.abs(want[k]))
    ties = int((~same).sum())
    assert ties <= TIE_POINTS.get((granule, case), 0), ties
    if "F3" in got:
        ok = same & np.isfinite(got["F3"]) & np.isfinite(want["F3"])
        d3 = np.abs(got["F3"] - want["F3"])[ok]
        bound = TIGHT["f3_atol"] + TIGHT["f3_rtol"] * np.abs(want["F3"][ok])
        assert (d3 <= bound).all(), d3[d3 > bound].max()
    ok = same & np.isfinite(got["phase"]) & np.isfinite(want["phase"])
    d_p = _mod_2pi(got["phase"] - want["phase"])[ok]
    assert d_p.max() <= TIGHT["phase"], d_p.max()


@pytest.mark.parametrize("granule", ["G53", "G3"])
@pytest.mark.parametrize("case", list(SWATH_CASES))
def test_swath_tight_against_gwanalyse_airs_3d(airs_reference, port, monkeypatch,
                                               granule, case):
    """analyse_waves(matlab_compat=True) with ndst replaced by the faithful port of
    nph_ndst.m (and nph_finddomfreqs for 2D+1) against MATLAB, tightly."""
    preset, options = SWATH_CASES[case]
    if case == "D3_options":  # (a _Guided stand-in is no list of scales to split)
        options = {**options, "n_batches": 1}
    ds, want = _case(airs_reference, granule, case)
    _install_port(monkeypatch, port)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = analyse_waves(ds, preset, matlab_compat=True, **options)
    f = lambda name: got[name].values.astype(float)  # noqa: E731
    w = lambda name: _along_first(want[name]).astype(float)  # noqa: E731
    g = {"A": f("amplitude_boosted"), "F1": f("wavenumber_cross_track"),
         "F2": f("wavenumber_along_track"), "F3": f("wavenumber_level")}
    r = {"A": w("A"), "F1": w("F1"), "F2": w("F2"), "F3": w("F3")}
    if preset == "swath_3d":
        g["phase"], r["phase"] = f("phase"), w("Phase")
    else:
        g["phase"], r["phase"] = -f("phase_difference"), w("Ph")
    _tight_compare(g, r, granule, case)


@pytest.mark.parametrize("granule", ["G53", "G3"])
def test_swath_2d_tight_against_nph_ndst(airs_reference, port, monkeypatch, granule):
    two = airs_reference["Out"][granule]["TwoD"]
    z = np.ravel(airs_reference["In"][granule]["ret_z"])
    cut = np.isin(z, np.ravel(two["Level"]))
    spacing = np.ravel(two["Spacing"])
    ds = _swath(np.asarray(airs_reference["In"][granule]["Tp"])[:, :, cut], z[cut],
                [spacing[0], spacing[1], 3.0])
    _install_port(monkeypatch, port)
    for options, suffix in (({"matlab_compat": True}, ""), ({}, "n")):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # (a _Guided stand-in is no list of scales to split)
            got = analyse_waves(ds, "swath_2d", n_batches=1, **options)
        g = {"A": got["amplitude_voice" if suffix else "amplitude_boosted"]
             .values.astype(float),
             "F1": got["wavenumber_cross_track"].values.astype(float),
             "F2": got["wavenumber_along_track"].values.astype(float),
             "phase": got["phase"].values.astype(float)}
        r = {"A": _along_first(two["A" + suffix]).astype(float),
             "F1": _along_first(two["F1" + suffix]).astype(float),
             "F2": _along_first(two["F2" + suffix]).astype(float),
             "phase": _along_first(two["Phase" + suffix]).astype(float)}
        _tight_compare(g, r, granule, "TwoD" + suffix)


def test_swath_reference_covers_the_documented_cases(airs_reference):
    assert list(airs_reference["Out"]) == ["G53", "G3"]
    for granule in airs_reference["Out"]:
        assert set(SWATH_CASES) <= set(airs_reference["Out"][granule])
    meta = airs_reference["Meta"]
    assert "R2024b" in str(np.ravel(meta["Matlab"])[0])
