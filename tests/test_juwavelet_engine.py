"""analyse_waves(engine="juwavelet") against ndst on synthetic profiles.

Both transforms are given the same wavelengths (ndst takes them as fractional
scales), so only edge effects and rounding differ. Tolerances: amplitude 2 %, phase
0.05 rad (observed 0.1 % and 0.003 rad away from the ends).
"""

import json
import sys

import numpy as np
import pytest
import xarray as xr

from atmosgw.curate.analysis import analyse_waves, juwavelet_engine

N_LEV, DZ, PAD = 101, 0.5, 20
Z = 15 + DZ * np.arange(N_LEV)
MID = slice(30, 71)  # levels away from the ends
AMP_RTOL, PHASE_ATOL = 0.02, 0.05


def make(pert):
    """A detrended profile Dataset, profiles 1 degree of latitude and 60 s apart."""
    dims = ("profile", "level")
    i = np.arange(len(pert))[:, None] + np.zeros((1, N_LEV))
    ds = xr.Dataset({
        "latitude": (dims, i), "longitude": (dims, 0 * i),
        "time": (dims, np.datetime64("2007-01-01", "us")
                 + (60e6 * i).astype("timedelta64[us]")),
        "altitude": (dims, Z + 0 * i),
        "temperature_perturbation": (dims, np.asarray(pert), {"units": "K"})})
    ds.attrs["format"] = "profile"
    return ds


def wave(lz, phase=0.3, cycles=None):
    """2 K wave; cycles: Gaussian packet at 40 km with this FWHM in wavelengths."""
    envelope = 1 if cycles is None else np.exp(
        -0.5 * ((Z - 40) / (cycles * lz / 2.355)) ** 2)
    return 2 * envelope * np.cos(2 * np.pi * Z / lz + phase)


def both(ds, preset, **options):
    """JuWavelet's result and ndst's at the same wavelengths."""
    pytest.importorskip("juwavelet")
    w = analyse_waves(ds, preset, engine="juwavelet", **options)
    lam = juwavelet_engine.wavelengths(DZ, N_LEV, {
        "min_wavelength_km": None, "max_wavelength_km": None, "dj": 1 / 8})
    scales = (N_LEV + 2 * PAD) * DZ / lam[::-1]
    return w, analyse_waves(ds, preset, scales=scales, **options)


@pytest.mark.parametrize("cycles", [None, 3])
@pytest.mark.parametrize("lz", [3.0, 5.0, 7.3, 9.0])
def test_limb_1d_matches_ndst(lz, cycles):
    w, n = both(make([wave(lz, cycles=cycles)]), "limb_1d")
    at = MID if cycles is None else slice(45, 56)
    a, b = (d.isel(profile=0, level=at) for d in (w, n))
    assert np.allclose(a["amplitude_voice"], b["amplitude_voice"], rtol=AMP_RTOL)
    assert np.allclose(a["wavenumber_level"], b["wavenumber_level"], rtol=1e-6)
    assert np.abs(np.angle(np.exp(1j * (a["phase"] - b["phase"])))).max() < PHASE_ATOL
    assert np.allclose(a["amplitude_boosted"], b["amplitude_boosted"],
                       rtol=AMP_RTOL)
    if cycles is None:  # the truth, to half a step of wavelength
        assert np.allclose(a["wavenumber_level"], 1 / lz, rtol=2 ** (1 / 16) - 1 + 0.01)


@pytest.mark.parametrize("dphi", [0.8, -0.8])
def test_limb_pairs_matches_ndst(dphi):
    w, n = both(make([wave(5.0), wave(5.0, 0.3 + dphi)]), "limb_pairs")
    a, b = (d.isel(pair=0, level=MID) for d in (w, n))
    assert np.allclose(a["amplitude_covarying"], b["amplitude_covarying"],
                       rtol=AMP_RTOL)
    assert np.allclose(a["phase_difference"], dphi, atol=PHASE_ATOL)
    assert np.allclose(a["wavenumber_link"], b["wavenumber_link"], rtol=AMP_RTOL)


def test_taper_spectrum_and_record():
    ds = make([wave(5.0), wave(5.0, 1.1)])
    pytest.importorskip("juwavelet")
    w = analyse_waves(ds, "limb_1d", engine="juwavelet", taper=True,
                      full_spectrum=True, dj=0.25, max_wavelength_km=20)
    k = w["spectrum_wavenumber"].values
    assert (np.diff(k) > 0).all() and k[0] >= 1 / 20 and k[-1] == pytest.approx(1)
    assert w["spectrum_real"].shape == (2, N_LEV, k.size)
    size = np.hypot(w["spectrum_real"], w["spectrum_imag"]).max("scale")
    assert np.allclose(size, w["amplitude_voice"], rtol=1e-5)
    info = json.loads(w.attrs["analysis"])
    assert info["engine"] == "juwavelet" and info["options"]["dj"] == 0.25
    assert "c" not in info["options"] and "ndst_version" not in info


def test_refusals(monkeypatch):
    ds = make([wave(5.0)])
    for preset in ("swath_3d", "swath_2dp1", "swath_2d", "sonde_bands", "zink01"):
        with pytest.raises(ValueError, match="juwavelet"):
            analyse_waves(ds, preset, engine="juwavelet")
    with pytest.raises(ValueError, match="matlab_compat"):
        analyse_waves(ds, "limb_1d", engine="juwavelet", matlab_compat=True)
    with pytest.raises(ValueError, match="only for engine='ndst'"):
        analyse_waves(ds, "limb_1d", engine="juwavelet", c=0.5)
    with pytest.raises(ValueError, match="unknown option"):
        analyse_waves(ds, "limb_1d", dj=0.25)  # ndst has no dj
    with pytest.raises(ValueError, match="engine"):
        analyse_waves(ds, "limb_1d", engine="fft")
    monkeypatch.setitem(sys.modules, "juwavelet", None)  # as if not installed
    with pytest.raises(ImportError, match="uv pip install"):
        analyse_waves(ds, "limb_1d", engine="juwavelet")
