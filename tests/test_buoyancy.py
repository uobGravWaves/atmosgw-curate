"""Buoyancy frequency from the background [C-R14] and the WMO tropopause
[C-R15] (parameters.background, wave_parameters)."""

import json

import numpy as np
import pytest
import xarray as xr

from atmosgw.curate.atmosphere import height_to_pressure
from atmosgw.curate.parameters import wave_parameters
from atmosgw.curate.parameters.background import (
    GAS_CONSTANT_DRY_AIR,
    GRAVITY,
    KAPPA,
    buoyancy_frequency,
    buoyancy_frequency_squared,
    find_tropopause,
    smooth_levels,
)

G, CP = GRAVITY, GAS_CONSTANT_DRY_AIR / KAPPA
Z = np.arange(10.0, 60.01, 0.25)  # km


def _hydrostatic_pressure(z_km, t):
    """p (hPa) from T(z) by the hypsometric equation, 1000 hPa at the bottom."""
    mean_t = 0.5 * (t[1:] + t[:-1])
    dlnp = -G * np.diff(z_km) * 1e3 / (GAS_CONSTANT_DRY_AIR * mean_t)
    return 1000.0 * np.exp(np.concatenate([[0.0], np.cumsum(dlnp)]))


def _layered_t(z_km):
    """Piecewise-linear T: -6.5 K/km to 12 km, isothermal to 20, +2 above."""
    return np.where(z_km < 12, 288.0 - 6.5 * z_km,
                    np.where(z_km < 20, 210.0, 210.0 + 2.0 * (z_km - 20)))


def test_isothermal_is_exact_in_both_forms():
    t = np.full(Z.size, 216.65)
    exact = np.sqrt(G * G / (CP * 216.65))
    p = _hydrostatic_pressure(Z, t)
    for pres in (None, p):
        n2 = buoyancy_frequency_squared(t, Z, pres)
        np.testing.assert_allclose(np.sqrt(n2), exact, rtol=1e-9)


def test_height_and_pressure_forms_agree_on_a_hydrostatic_profile():
    t = 240.0 + 2.0 * (Z - 10.0)  # +2 K/km
    n_z = np.sqrt(buoyancy_frequency_squared(t, Z))
    n_p = np.sqrt(buoyancy_frequency_squared(t, Z, _hydrostatic_pressure(Z, t)))
    np.testing.assert_allclose(n_z, np.sqrt(G / t * (2e-3 + G / CP)), rtol=1e-6)
    np.testing.assert_allclose(n_p, n_z, rtol=1e-3)


def test_smoothing_window_and_missing_values():
    values = np.array([0.0, 1.0, 2.0, 3.0, 4.0, np.nan, 6.0])
    z = np.arange(7.0)
    out = smooth_levels(values, z, 2.0)  # +-1 km: the two neighbours
    np.testing.assert_allclose(out, [0.5, 1, 2, 3, 3.5, np.nan, 6])
    wide = smooth_levels(values, z, 4.0)
    np.testing.assert_allclose(wide[2], 2.0)
    np.testing.assert_allclose(smooth_levels(values, z, 0.1)[1], 1.0)  # >= 3 levels
    # a height grid per profile gives the same as one shared grid
    two = smooth_levels(np.vstack([values, values]), np.vstack([z, z + 0.0]), 2.0)
    np.testing.assert_allclose(two[1], out)


def test_window_damps_a_wave_left_in_the_background():
    t = 240.0 + 2.0 * (Z - 10.0) + 3.0 * np.sin(2 * np.pi * Z / 10.0)
    temp = xr.DataArray(t[None, :], dims=("profile", "level"))
    raw = buoyancy_frequency(temp, Z, window_km=0).values[0]
    smooth = buoyancy_frequency(temp, Z, window_km=5.0).values[0]
    truth = np.sqrt(G / t * (2e-3 + G / CP))
    inner = slice(40, -40)
    assert (np.ptp((smooth / truth)[inner]) < 0.75 * np.ptp((raw / truth)[inner]))


def test_public_helper_on_a_pressure_grid():
    """A pressure-altitude grid (heights from the standard atmosphere): the
    pressure form uses only T and p."""
    t = _layered_t(Z)
    p = height_to_pressure(Z)
    temp = xr.DataArray(np.tile(t, (2, 1)), dims=("profile", "level"))
    n = buoyancy_frequency(temp, Z, p, window_km=0)
    assert n.attrs["units"] == "rad s-1" and "pressure form" in n.attrs["comment"]
    expected = np.sqrt(buoyancy_frequency_squared(t, Z, p))
    np.testing.assert_allclose(n.values[1], expected)


def test_tropopause():
    z = np.arange(0.0, 30.01, 0.1)
    assert abs(find_tropopause(z, _layered_t(z)) - 12.0) < 0.1
    assert np.isnan(find_tropopause(z, 288.0 - 6.5 * z))  # never stable
    # a thin stable layer (8-9 km) is not a tropopause: the 2-km test fails
    lapse = np.where((z >= 8) & (z < 9), 0.0,
                     np.where(z < 12, 6.5, np.where(z < 20, 0.0, -2.0)))
    t = 288.0 - np.concatenate([[0.0], np.cumsum(lapse[:-1] * np.diff(z))])
    assert abs(find_tropopause(z, t) - 12.0) < 0.15
    both = find_tropopause(z, np.vstack([_layered_t(z), 288.0 - 6.5 * z]))
    assert both.shape == (2,) and np.isnan(both[1])


def _limb(t_bg, *, pressure=None, pressure_flag=None):
    """limb_1d-like records on (profile, level) and their background."""
    n_prof = t_bg.shape[0]
    shape = t_bg.shape
    background = xr.Dataset({
        "temperature_background": (("profile", "level"), t_bg, {"units": "K"}),
        "altitude": (("level",), Z),
    })
    if pressure is not None:
        background["pressure"] = (("profile", "level"), pressure)
    if pressure_flag is not None:
        background["pressure_flag"] = (("profile", "level"), pressure_flag)
    rec = xr.Dataset({
        "amplitude_voice": (("profile", "level"), np.full(shape, 2.0, np.float32)),
        "wavenumber_level": (("profile", "level"), np.full(shape, 0.1, np.float32)),
        "altitude": (("level",), Z),
        "wave_flag": (("profile", "level"), np.zeros(shape, np.uint16)),
    }, attrs={"format": "wave_record", "preset": "limb_1d"})
    assert n_prof == shape[0]
    return rec, background


def test_wave_parameters_default_is_n_from_the_background():
    t = np.tile(_layered_t(Z), (2, 1))
    rec, background = _limb(t)
    out = wave_parameters(rec, background)
    expected = np.sqrt(smooth_levels(buoyancy_frequency_squared(t, Z), Z, 5.0))
    np.testing.assert_allclose(out["buoyancy_frequency"], expected, rtol=1e-6)
    ep = 0.5 * (G / expected) ** 2 * (2.0 / t) ** 2
    np.testing.assert_allclose(out["potential_energy"], ep, rtol=1e-5)
    record = json.loads(out.attrs["parameters"])
    assert "temperature_background" in record["buoyancy_frequency"]
    assert "height form" in out["buoyancy_frequency"].attrs["comment"]
    # window 0: no averaging; fixed and MATLAB modes: 0.02 exactly
    raw = wave_parameters(rec, background, buoyancy_window_km=0)
    np.testing.assert_allclose(raw["buoyancy_frequency"],
                               np.sqrt(buoyancy_frequency_squared(t, Z)), rtol=1e-6)
    for kw in ({"buoyancy_frequency": 0.02}, {"matlab_compat": True}):
        fixed = wave_parameters(rec, background, **kw)
        np.testing.assert_array_equal(fixed["buoyancy_frequency"], np.float32(0.02))


def test_pressure_form_unless_pressure_was_estimated():
    t = np.tile(_layered_t(Z), (2, 1))
    p = np.tile(_hydrostatic_pressure(Z, t[0]), (2, 1))
    rec, background = _limb(t, pressure=p)
    out = wave_parameters(rec, background, buoyancy_window_km=0)
    assert "pressure form" in out["buoyancy_frequency"].attrs["comment"]
    np.testing.assert_allclose(out["buoyancy_frequency"],
                               np.sqrt(buoyancy_frequency_squared(t, Z, p)),
                               rtol=1e-6)
    from atmosgw.curate.data import states
    flag = states.new_flags(p.shape)
    states.set_state(flag, np.ones(p.shape, bool), "derived")
    rec, background = _limb(t, pressure=p, pressure_flag=flag)
    est = wave_parameters(rec, background, buoyancy_window_km=0)
    assert "height form" in est["buoyancy_frequency"].attrs["comment"]
    np.testing.assert_allclose(est["buoyancy_frequency"],
                               np.sqrt(buoyancy_frequency_squared(t, Z)), rtol=1e-6)


def test_unstable_background_is_nan_and_flagged():
    t = np.tile(_layered_t(Z), (2, 1))
    t[1, 80:100] = t[1, 80] - 12.0 * (Z[80:100] - Z[80])  # superadiabatic
    rec, background = _limb(t)
    out = wave_parameters(rec, background, buoyancy_window_km=0)
    bad = (out["wave_flag"] & 4096) != 0
    assert bad.sum() > 10 and not bad[0].any()
    assert np.all(np.isnan(out["buoyancy_frequency"].values[bad.values]))
    assert np.all(np.isnan(out["potential_energy"].values[bad.values]))
    assert "unstable_background" in out["wave_flag"].attrs["flag_meanings"]


def test_near_neutral_background_is_nan_given_n_is_kept():
    """N just above 0 (lapse a hair below dry adiabatic) would give an
    enormous Ep: below 0.005 rad s-1 it is NaN and flagged; a given N stays."""
    t = np.tile(_layered_t(Z), (2, 1))
    gamma = G / CP * 1e3 - 0.01  # K/km: N about 0.002 rad s-1
    t[1, 80:100] = t[1, 80] - gamma * (Z[80:100] - Z[80])
    rec, background = _limb(t)
    out = wave_parameters(rec, background, buoyancy_window_km=0)
    bad = (out["wave_flag"] & 4096) != 0
    assert bad[1].sum() >= 15 and not bad[0].any()
    assert np.all(np.isnan(out["potential_energy"].values[bad.values]))
    assert np.nanmax(out["potential_energy"]) < 1e3
    given = wave_parameters(rec, background, buoyancy_frequency=0.003,
                            check_units=False)
    np.testing.assert_allclose(given["buoyancy_frequency"], 0.003, rtol=1e-6)
    n = buoyancy_frequency(xr.DataArray(t, dims=("profile", "level")), Z,
                           window_km=0)
    assert np.isnan(n.values[1, 85]) and np.isfinite(n.values[0, 85])


def test_refusals():
    t = np.tile(_layered_t(Z), (1, 1))
    rec, background = _limb(t)
    with pytest.raises(ValueError, match="needs the detrended Dataset"):
        wave_parameters(rec, background_temperature=250.0)
    wind = background.rename(temperature_background="hlos_wind_background")
    wind["hlos_wind_background"].attrs["units"] = "m s-1"
    with pytest.warns(UserWarning, match="not K"):  # (airglow, winds): NaN N
        out = wave_parameters(rec, wind, var="hlos_wind", background_temperature=250.0)
    assert np.all(np.isnan(out["potential_energy"]))
    assert "vertical_wavelength" in out
    with pytest.raises(ValueError, match="must be None"):
        wave_parameters(rec, background, buoyancy_frequency="reanalysis")
