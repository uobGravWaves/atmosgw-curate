"""parameters.wave_parameters (matlab_compat=True) against the MATLAB code.

Limb: ``gwanalyse_limb_reference.mat`` (pinned in test_waves_matlab.py). The
real inputs (HIRDLS and SABER, 2007-01-01) go through ``detrend``,
``analyse_waves(matlab_compat=True)`` and ``wave_parameters(matlab_compat=True)``;
MATLAB's MF and Ep are compared where its FailReason is 0 (HIRDLS_A1: Ep only,
from the boosted amplitude as MATLAB's Analysis 1; HIRDLS_A2, SABER_A2: MF and
Ep from the covarying amplitude). Pressure is the input's ``Pres``.

Swaths: ``wave_properties_airs_reference.mat`` (SHA-256 below), made by
tests/matlab/make_parameters_airs_reference.m with MATLAB R2024b Update 6 on
2026-12-04 (gwanalyse_airs_3d from corwin365/MatlabFunctions Personal 670f33c
plus the uncommitted wave_properties.m ForceUp fix, which leaves Ep, Mz, Mm
unchanged). AIRS granules 53 and 3 of 2007-01-01, 3-D and 2D+1 routes. Records
are built from MATLAB's own A, F1 (cross track), F2 (along track), F3 and the
geolocation, so the engine is compared alone, not the transform. Compared:
the rotated and flipped k, l, m (wave_properties's, after ForceUp), Ep, Mz, Mm
with T 250 K and P 3 hPa ("Fixed") and with P from the height ("Profile":
MATLAB h2p, here ``height_to_pressure``, the default when no pressure is given).

Tolerances (largest seen 2026-12-04 in brackets; float32 outputs and MATLAB's
single-precision transform):
- limb Ep: rtol 5e-6 [1.3e-6]; MF: rtol 2e-5 [4.8e-6].
- swath k, l: |difference| <= 5e-6 of the field's largest |value| [8.8e-7];
  m: rtol 1e-6 [0]; Ep: rtol 1e-6 [5.9e-8]; Mz, Mm: |difference| <= 1e-6
  |value| + 5e-6 of the largest |value| [the 2D+1 values agree to 6e-8
  relative; 3-D values near zero follow k, l].
- handedness: on the middle cross-track column the clean and legacy directions
  agree to 5 degrees [G53 2.0, G3 1.2: MATLAB's bearing is that of the start
  of each step, which turns by up to ~2 degrees per step at 74-90 N; a mirrored
  cross-track axis would give differences of tens of degrees. Away from the
  middle they differ by up to 75 degrees: the single centre-line bearing of
  MATLAB before its 2026-12-04 fix, which made this reference; see
  docs/validation.md and Q24].

Skipped (not passed) if reference_dir is not set or a file is absent.
"""

import hashlib
import warnings

import numpy as np
import pytest
import xarray as xr
from test_waves_matlab import SHA256 as LIMB_SHA256
from test_waves_matlab import _dataset

from atmosgw.curate.analysis import analyse_waves, detrend
from atmosgw.curate.parameters import wave_parameters
from atmosgw.curate.paths import DataDirNotSetError, reference_dir
from atmosgw.curate.readers import read_mat

AIRS_SHA256 = "7652f5d38a05c9beb49afbbf87ea0438ec43cebf2d0daa097ef877d9cca7c968"
P3 = ("along_track", "cross_track", "level")
RTOL_LIMB_EP = 5e-6
RTOL_LIMB_MF = 2e-5
SCALE_KL = 5e-6
RTOL_F32 = 1e-6
DIRECTION_MIDDLE_DEG = 5.0


def _load(name, digest):
    try:
        file = reference_dir() / name
    except (DataDirNotSetError, FileNotFoundError) as error:
        pytest.skip(f"no reference folder: {error}")
    if not file.is_file():
        pytest.skip(f"{file} not found")
    assert hashlib.sha256(file.read_bytes()).hexdigest() == digest, (
        f"{file} is not the pinned reference")
    return read_mat(file)


@pytest.fixture(scope="module")
def limb_reference():
    return _load("gwanalyse_limb_reference.mat", LIMB_SHA256)


@pytest.fixture(scope="module")
def airs_reference():
    return _load("wave_properties_airs_reference.mat", AIRS_SHA256)["Ref"]


def _rel(got, want, good):
    got = np.asarray(got, float)[good]
    want = np.asarray(want, float)[good]
    assert np.isfinite(got).all() and np.isfinite(want).all()
    return np.max(np.abs(got - want) / np.abs(want))


@pytest.mark.parametrize("case, source, preset", [
    ("HIRDLS_A1", "HIRDLS", "limb_1d"),
    ("HIRDLS_A2", "HIRDLS", "limb_pairs"),
    ("SABER_A2", "SABER", "limb_pairs"),
])
def test_limb_against_gwanalyse_limb(limb_reference, case, source, preset):
    inp = limb_reference["In"][source]
    ds = _dataset(inp)
    ds["pressure"] = (("profile", "level"), np.asarray(inp["Pres"], float),
                      {"units": "hPa"})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # (FilledValuesWarning)
        det = detrend(ds, fill_nan="zero", fill_ends=True, mask_tropopause_kink=False)
    rec = analyse_waves(det, preset, matlab_compat=True)
    amplitude = "boosted" if preset == "limb_1d" else "voice"
    got = wave_parameters(rec, det, amplitude=amplitude, matlab_compat=True)
    want = limb_reference["Out"][case]
    fail = np.asarray(want["FailReason"])
    if preset == "limb_1d":
        good = fail == 0
        assert good.sum() > 1000
        assert _rel(got["potential_energy"], want["Ep"], good) < RTOL_LIMB_EP
        return
    n = rec.sizes["pair"]
    good = fail[:n] == 0
    assert good.sum() > 1000
    ep, mf = np.asarray(want["Ep"])[:n], np.asarray(want["MF"])[:n]
    assert _rel(got["potential_energy"], ep, good) < RTOL_LIMB_EP
    assert _rel(got["momentum_flux"], mf, good) < RTOL_LIMB_MF


def _along_first(x):
    return np.transpose(np.asarray(x, float), (1, 0, 2))


def _records(inp, out, preset):
    amp = _along_first(out["A"])
    return xr.Dataset({
        "amplitude_voice": (P3, amp),
        "amplitude_boosted": (P3, amp),
        "wavenumber_along_track": (P3, _along_first(out["F2"])),
        "wavenumber_cross_track": (P3, _along_first(out["F1"])),
        "wavenumber_level": (P3, _along_first(out["F3"])),
        "latitude": (P3[:2], np.asarray(inp["l1_lat"], float).T),
        "longitude": (P3[:2], np.asarray(inp["l1_lon"], float).T),
        "altitude": (("level",), np.ravel(inp["ret_z"]).astype(float)),
        "segment": (("along_track",), np.ones(amp.shape[0])),
    }, attrs={"format": "wave_record_swath", "preset": preset})


def _close_scaled(got, want, name):
    got, want = np.asarray(got, float), np.asarray(want, float)
    limit = RTOL_F32 * np.abs(want) + SCALE_KL * np.abs(want).max()
    worst = np.max(np.abs(got - want) - limit)
    assert worst <= 0, f"{name}: exceeds the tolerance by {worst:.3g}"


@pytest.mark.parametrize("granule", ["G53", "G3"])
@pytest.mark.parametrize("route, preset", [("D3", "swath_3d"), ("P1", "swath_2dp1")])
def test_swath_against_wave_properties(airs_reference, granule, route, preset):
    inp, out = airs_reference["In"][granule], airs_reference["Out"][granule][route]
    rec = _records(inp, out, preset)
    fixed = wave_parameters(rec, amplitude="boosted", matlab_compat=True,
                            background_temperature=250.0, pressure=3.0)
    profile = wave_parameters(rec, amplitude="boosted", matlab_compat=True,
                              background_temperature=250.0)
    for name, key in (("wavenumber_zonal", "k"), ("wavenumber_meridional", "l")):
        want = _along_first(out["Fixed"][key])
        worst = np.max(np.abs(fixed[name].values - want))
        assert worst <= SCALE_KL * np.abs(want).max(), name
    m_want = _along_first(out["Fixed"]["m"])
    assert (m_want < 0).all()  # (wave_properties's ForceUp works)
    assert np.allclose(fixed["wavenumber_vertical"], m_want, rtol=RTOL_F32, atol=0)
    for got, case in ((fixed, "Fixed"), (profile, "Profile")):
        assert np.allclose(got["potential_energy"], _along_first(out[case]["Ep"]),
                           rtol=RTOL_F32, atol=0)
        _close_scaled(got["momentum_flux_zonal"], _along_first(out[case]["Mz"]),
                      f"{case} Mz")
        _close_scaled(got["momentum_flux_meridional"], _along_first(out[case]["Mm"]),
                      f"{case} Mm")


@pytest.mark.parametrize("granule", ["G53", "G3"])
def test_swath_cross_track_handedness(airs_reference, granule):
    """MATLAB takes the cross-track direction as 90 degrees clockwise from the
    along-track one. On the middle column, where MATLAB's bearing is local,
    the clean rotation (both directions from the geolocation) must agree."""
    inp, out = airs_reference["In"][granule], airs_reference["Out"][granule]["D3"]
    rec = _records(inp, out, "swath_3d")
    clean = wave_parameters(rec, background_temperature=250.0, pressure=3.0,
                            buoyancy_frequency=0.02)
    legacy = wave_parameters(rec, background_temperature=250.0, pressure=3.0,
                             matlab_compat=True)
    middle = rec.sizes["cross_track"] // 2 - 1
    diff = (clean["direction"] - legacy["direction"] + 180) % 360 - 180
    assert np.abs(diff.isel(cross_track=middle)).max() < DIRECTION_MIDDLE_DEG
