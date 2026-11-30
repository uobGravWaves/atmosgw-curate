"""analysis.waves (options="matlab") against gwanalyse_limb.m.

Reference: ``gwanalyse_limb_reference.mat`` in reference_dir (SHA-256 pinned
below), made by MatlabFunctions-Tests/test_gwanalyse_limb.m with MATLAB
R2024b Update 6 on 2026-11-29. gwanalyse_limb is from
uobGravWaves/MultiInstrumentFunctions 52518fc, as in test_detrend_matlab.py
(the reference file does not record the commit: UNVERIFIED that the copy of
gwanalyse_limb.m in use equals it). It holds the real inputs (HIRDLS and
SABER 2007-01-01, [profile x level], the first 2 h and 6 h) and the outputs
of each call. Here the same inputs go through ``detrend`` (Savitzky-Golay as
MATLAB, ``fill_nan="zero", fill_ends=True``, no tropopause kink mask) and
``analyse_waves(options="matlab")``, so the whole chain from raw profiles is
compared. Cases: HIRDLS Analysis 1 (HIRDLS_A1), HIRDLS and SABER Analysis 2
(HIRDLS_A2, SABER_A2), HIRDLS_nodist (NoDistDiscard), HIRDLS_options (MinLz 4,
MaxLz 25, STc 0.5, SGLength 12, SGOrder 3, MaxdX 500, MindPhi 0.05).

MATLAB gives NaN where a test fails; analyse_waves keeps the values and flags, so
the comparison is made where MATLAB's FailReason is 0, the FailReason is
rebuilt from the flag bits (precedence 4, 6, 2, 1, 3; the "input missing" test
for pairs on the first profile only, as MATLAB), and must match exactly.

Mapping: A -> amplitude_voice (Analysis 1, boosted) or amplitude_covarying
(pairs); Lz = 1 / wavenumber_level; Lh = abs(1 / wavenumber_link); Lat, Lon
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
"""

import hashlib
import warnings

import numpy as np
import pytest
import xarray as xr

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
    ("HIRDLS_options", "HIRDLS", "limb_pairs", {"length_km": 12, "order": 3},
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
    return ds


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
    got = analyse_waves(detrended, preset, options="matlab", **options)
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
        _close(got["amplitude_voice"], want["A"], good, RTOL_A, "A")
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
