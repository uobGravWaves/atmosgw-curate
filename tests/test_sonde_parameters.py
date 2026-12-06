"""wave_parameters on "sonde_bands" records: synthetic inertia-gravity waves
built from the linear polarisation relations [C-R11]. The band fit takes a
little of each wave, so values are checked to a few per cent."""

import json

import numpy as np
import pytest
from test_detrend import example_profile

from atmosgw.curate.analysis import analyse_waves, detrend
from atmosgw.curate.parameters import wave_parameters

ZS = np.round(np.arange(0.0, 30.0001, 0.05), 6)  # km, 50 m
LZ = 2.3  # km
N = 0.02
OMEGA = 7.292115e-5


def _wave(azimuth, ratio=3.0, lat=50.0, upward=True, shear=(0.0, 0.0), eps=0.01):
    """One sonde with a wave propagating towards azimuth (degrees clockwise
    from north), omega-hat/|f| = ratio. Upward energy has m < 0. With phase
    mz: u_par = cos, v_left = (f/omega) sin, and from b = i N^2 k u / (m omega)
    T'/T = eps sin for m < 0, -eps sin for m > 0. The wind turns clockwise with
    height for upward energy in the north."""
    m = -2 * np.pi / LZ if upward else 2 * np.pi / LZ
    phase = m * ZS
    sign_f = np.sign(lat)
    u_par = 6.0 * np.cos(phase)
    v_left = sign_f * 6.0 / ratio * np.sin(phase)
    psi = np.radians(90.0 - azimuth)  # anticlockwise from east
    u = u_par * np.cos(psi) - v_left * np.sin(psi) + 10 + shear[0] * ZS * 1e3
    v = u_par * np.sin(psi) + v_left * np.cos(psi) + shear[1] * ZS * 1e3
    t = 220.0 * (1 + np.sign(-m) * eps * np.sin(phase))
    ds = example_profile(t[None, :], ZS, converted_from="trajectory")
    ds["latitude"][:] = lat
    for name, values in (("eastward_wind", u), ("northward_wind", v)):
        ds[name] = (("profile", "level"), values[None, :], {"units": "m s-1"})
    det = detrend(ds, "wang05")
    for w in ("eastward_wind", "northward_wind"):
        det = detrend(det, "wang05", var=w)
    return analyse_waves(det, "sonde_bands"), det


def _run(rec, det, **kw):
    kw.setdefault("buoyancy_frequency", N)
    return wave_parameters(rec, det, **kw)


@pytest.mark.parametrize("azimuth", [30.0, 200.0, 300.0])
@pytest.mark.parametrize("upward", [True, False])
def test_direction_resolved(azimuth, upward):
    """The covariance rule gives the propagation direction for both vertical
    directions of energy [C-R11]."""
    out = _run(*_wave(azimuth, upward=upward))
    diff = (out["direction"].values - azimuth + 180) % 360 - 180
    np.testing.assert_allclose(diff, 0, atol=3.0)


@pytest.mark.parametrize("lat", [50.0, -40.0])
def test_frequency_wavelength_energy_and_upward_fraction(lat):
    rec, det = _wave(120.0, lat=lat)
    out = _run(rec, det)
    np.testing.assert_allclose(out["intrinsic_frequency_ratio"], 3.0, rtol=0.05)
    f = 2 * OMEGA * np.sin(np.radians(lat))
    np.testing.assert_allclose(out["coriolis_parameter"], f, rtol=1e-6)
    np.testing.assert_allclose(out["intrinsic_frequency"],
                               out["intrinsic_frequency_ratio"] * abs(f), rtol=1e-6)
    # ellipse with minor/major r: rotary split (1 + r)^2 / (2 (1 + r^2)) upward
    r = 1 / 3
    np.testing.assert_allclose(out["upward_fraction"],
                               (1 + r) ** 2 / (2 * (1 + r * r)), atol=0.03)
    # Wang eq. 4 from the outputs themselves (alpha = g / (2 R T))
    m = 2 * np.pi * rec["wavenumber_level"].values * 1e-3
    w = out["intrinsic_frequency"].values.astype(float)
    alpha = 9.81 / (2 * 287.05 * out["background_temperature"].values)
    k = np.sqrt((m ** 2 + alpha ** 2) * (w ** 2 - f ** 2) / (N ** 2 - w ** 2))
    np.testing.assert_allclose(out["horizontal_wavelength"], 2 * np.pi / k * 1e-3,
                               rtol=1e-5)
    # Ep variance form, Ek
    np.testing.assert_allclose(out["potential_energy"],
                               0.5 * (9.81 / N) ** 2 * rec["temperature_variance"],
                               rtol=1e-5)
    np.testing.assert_allclose(out["kinetic_energy"], 0.5 * rec["wind_variance"],
                               rtol=1e-6)
    assert np.all(out["wave_flag"] == 0)
    assert "momentum_flux" not in out


def test_shear_term_and_correction():
    shear = (3e-3, -1e-3)  # s^-1
    rec, det = _wave(60.0, shear=shear)
    plain = _run(rec, det)
    psi = np.radians(30.0)  # 60 degrees from north = 30 anticlockwise from east
    expected = (-np.sin(psi) * shear[0] + np.cos(psi) * shear[1]) / N
    # (direction within a few degrees and wave leakage into the fit: ~5 %)
    np.testing.assert_allclose(plain["shear_term"], expected, rtol=0.06)
    corrected = _run(rec, det, shear_correction=True)
    np.testing.assert_allclose(corrected["intrinsic_frequency_ratio"],
                               plain["intrinsic_frequency_ratio"]
                               + plain["shear_term"],
                               rtol=1e-5)
    assert json.loads(corrected.attrs["parameters"])["shear_correction"] is True


def test_high_frequency_flagged_not_removed():
    out = _run(*_wave(30.0, ratio=15.0))
    assert np.all(out["wave_flag"] & 256)
    assert np.all(np.isfinite(out["intrinsic_frequency_ratio"]))
    assert "high_frequency" in out["wave_flag"].attrs["flag_meanings"]
    loose = _run(*_wave(30.0, ratio=15.0), max_frequency_ratio=20)
    assert not np.any(loose["wave_flag"] & 256)


def test_placeholder_n_warns_and_is_recorded():
    rec, det = _wave(30.0)
    with pytest.warns(UserWarning, match="placeholder"):
        out = wave_parameters(rec, det)
    assert "placeholder" in out["potential_energy"].attrs["comment"]
    assert "placeholder" in out["buoyancy_frequency"].attrs["comment"]
    np.testing.assert_allclose(out["buoyancy_frequency"], 0.02)


def test_temperature_only_gets_energy_only():
    rec, det = _wave(30.0)
    rec = rec.drop_vars([v for v in rec.data_vars
                         if v not in ("temperature_variance", "wavenumber_level",
                                      "wave_flag", "latitude", "longitude", "time")])
    out = _run(rec, det)
    assert "potential_energy" in out and "vertical_wavelength" in out
    assert "direction" not in out and "kinetic_energy" not in out


def test_errors():
    rec, det = _wave(30.0)
    with pytest.raises(ValueError, match="MATLAB"):
        _run(rec, det, matlab_compat=True)
    with pytest.raises(ValueError, match="variance"):
        _run(rec, det, amplitude="boosted")
    no_wind = det.drop_vars(["eastward_wind_background"])
    with pytest.raises(ValueError, match="shear_correction"):
        _run(rec, no_wind, shear_correction=True)
