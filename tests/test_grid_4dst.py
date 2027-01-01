"""analyse_waves "grid_4dst": one 4-D S-transform over (time, x, y, level)."""
# ruff: noqa: E741  (l is the standard y-wavenumber symbol)

import json

import numpy as np
import pytest
import xarray as xr
from ndst import ndst

import atmosgw as gw
from atmosgw.curate.analysis import _grid_4dst

X = np.arange(0, 800, 25.0)
Y = np.arange(0, 600, 25.0)
Z = np.arange(20, 46, 1.0)
T0 = np.datetime64("2007-01-01T00")
NAMES = ("wavenumber_x", "wavenumber_y", "wavenumber_level", "frequency")


def field(values, n_t):
    times = T0 + (np.arange(n_t) * 3600).astype("timedelta64[s]")
    ds = xr.Dataset({"temperature": (("time", "x", "y", "level"), values)},
                    coords={"time": times, "x": X, "y": Y, "level": Z})
    return gw.detrend(gw.grid_4d(ds, centre=(-50.0, -60.0)), "none")


def phase(k, l, m, f, n_t, t0=0.0):
    s = np.arange(n_t) * 3600.0 - t0
    return 2 * np.pi * (k * X[None, :, None, None] + l * Y[None, None, :, None]
                        + m * Z[None, None, None, :] - f * s[:, None, None, None])


def plane_wave(k, l, m, f, n_t=25, amplitude=2.0):
    """A 4-D cosine of 2 pi (k x + l y + m z - f t) on 240 K; f in s^-1."""
    return field(240 + amplitude * np.cos(phase(k, l, m, f, n_t)), n_t)


def medians(r, sl=None):
    sl = sl or dict(time=slice(4, -4), x=slice(6, -6), y=slice(6, -6),
                    level=slice(4, -4))
    return np.array([float(r[v].isel(**sl).median()) for v in NAMES])


@pytest.mark.parametrize("k, l, m, f", [
    (1 / 200, 1 / 300, 1 / 8, 1 / 36000),
    (1 / 200, -1 / 300, 1 / 8, -1 / 36000),  # negative frequency
    (1 / 170, 1 / 400, 1 / 6.3, 1 / (7.3 * 3600)),  # off every bin
    (1 / 250, 0.0, 1 / 10, 1 / (8 * 3600)),  # along x
    (1 / 300, 1 / 200, 1 / 12, 0.0),  # stationary
])
@pytest.mark.slow
def test_known_wave_refined(k, l, m, f):
    # (2026-12-21) refined medians within 1 % (|l| = 0: exact); the bin values
    # are up to 20 % off (f: bins 1/25 h apart, m: 1/26 km)
    d = plane_wave(k, l, m, f)
    r = gw.analyse_waves(d, "grid_4dst", n_scales=200)
    got = medians(r)
    want = np.array([k, l, m, f])
    np.testing.assert_allclose(got, want, rtol=0.015, atol=1e-9)
    amp = r.amplitude_boosted.isel(time=slice(4, -4), x=slice(6, -6),
                                   y=slice(6, -6), level=slice(4, -4))
    np.testing.assert_allclose(float(amp.median()), 2.0, rtol=0.1)
    assert json.loads(r.attrs["analysis"])["preset"] == "grid_4dst"


def test_on_bins_without_refine_are_exact():
    want = np.array([1 / 200, -1 / 300, 4 / 26, 1 / (5 * 3600)])
    r = gw.analyse_waves(plane_wave(*want), "grid_4dst", n_scales=100,
                         refine=False)
    np.testing.assert_allclose(medians(r), want, rtol=1e-6)


def test_bins_and_voices_are_ndsts():
    # refine False: amplitudes and bin values are ndst's, given the same scales
    rng = np.random.default_rng(1)
    x = rng.standard_normal((6, X.size, Y.size, Z.size))
    d = field(240 + x, 6)
    r = gw.analyse_waves(d, "grid_4dst", n_scales=40, refine=False)
    x = d.temperature_perturbation.transpose("time", "x", "y", "level").values
    x = x.astype(np.float64)  # (as curate passes it)
    step = np.array([3600.0, 25.0, 25.0, 1.0])
    scales = _grid_4dst._strongest(x, 40, step, None, None, True)
    st = ndst(x, scales, step, np.full(4, 0.25), "zeroscales",
              [True, True, True, False])
    np.testing.assert_allclose(r.amplitude_boosted.values, st["A"], rtol=1e-6)
    np.testing.assert_allclose(r.amplitude_hilbert.values, st["HA"], rtol=1e-6)
    np.testing.assert_allclose(r.wavenumber_x.values, st["F2"], rtol=1e-6)
    np.testing.assert_allclose(r.frequency.values, -st["F1"], rtol=1e-6)


def test_matlab_compat_is_ndst_guided_mode():
    rng = np.random.default_rng(2)
    d = field(240 + rng.standard_normal((6, X.size, Y.size, Z.size)), 6)
    r = gw.analyse_waves(d, "grid_4dst", n_scales=40, matlab_compat=True)
    x = d.temperature_perturbation.transpose("time", "x", "y", "level").values
    x = x.astype(np.float64)  # (as curate passes it)
    st = ndst(x, 40, np.array([3600.0, 25.0, 25.0, 1.0]), np.full(4, 0.25))
    np.testing.assert_allclose(r.amplitude_boosted.values, st["A"], rtol=1e-6)
    np.testing.assert_allclose(r.wavenumber_level.values, st["F4"], rtol=1e-6)


@pytest.mark.slow
def test_matches_grid_3dp1_through_wave_parameters():
    d = plane_wave(1 / 200, 1 / 300, 1 / 8, 1 / 36000)
    sl = dict(time=slice(4, -4), x=slice(6, -6), y=slice(6, -6),
              level=slice(4, -4))
    p4 = gw.wave_parameters(gw.analyse_waves(d, "grid_4dst", n_scales=200), d)
    p3 = gw.wave_parameters(gw.analyse_waves(d, "grid_3dp1", n_scales=200), d)
    for v in ("period", "phase_speed", "direction", "horizontal_wavelength"):
        np.testing.assert_allclose(float(p4[v].isel(**sl).median()),
                                   float(p3[v].isel(**sl).median()), rtol=0.01)


@pytest.mark.slow
def test_two_frequencies_at_one_wavevector_are_told_apart():
    # the case 3D+1 cannot separate: the same (k, l, m) at 6 h early in the
    # record and 3 h late; each half gets its own period
    n_t = 48
    hours = np.arange(n_t)[:, None, None, None]
    early = np.exp(-((hours - 12) / 7.0) ** 2)
    late = np.exp(-((hours - 36) / 7.0) ** 2)
    k, l, m = 1 / 200, 1 / 300, 1 / 8
    values = 240 + 2 * (early * np.cos(phase(k, l, m, 1 / (6 * 3600), n_t))
                        + late * np.cos(phase(k, l, m, 1 / (3 * 3600), n_t)))
    r = gw.analyse_waves(field(values, n_t), "grid_4dst", n_scales=300)
    period = 1 / r.frequency / 3600
    core = dict(x=slice(6, -6), y=slice(6, -6), level=slice(4, -4))
    assert abs(float(period.isel(time=slice(9, 16), **core).median()) - 6) < 0.3
    assert abs(float(period.isel(time=slice(33, 40), **core).median()) - 3) < 0.15


def test_zero_scales_not_favoured_on_noise():
    rng = np.random.default_rng(3)
    r = gw.analyse_waves(field(240 + rng.standard_normal((8, X.size, Y.size,
                                                          Z.size)), 8),
                         "grid_4dst", n_scales=300, refine=False)
    zero = (r.wavenumber_x.values == 0) | (r.wavenumber_y.values == 0)
    assert zero.mean() < 0.05
    assert np.all(r.wavenumber_level.values > 0)


def test_missing_step_is_flagged():
    d = plane_wave(1 / 200, -1 / 300, 1 / 6.5, 1 / (8 * 3600), n_t=24)
    d["temperature_perturbation"][dict(time=12)] = np.nan
    r = gw.analyse_waves(d, "grid_4dst", n_scales=100)
    bit = r.wave_flag.attrs["flag_masks"][3]
    assert np.all(r.wave_flag.isel(time=12).values & bit)
    assert not np.any(r.wave_flag.isel(time=4).values & bit)
    sl = dict(time=slice(2, 8), x=slice(6, -6), y=slice(6, -6), level=slice(4, -4))
    np.testing.assert_allclose(medians(r, sl),
                               [1 / 200, -1 / 300, 1 / 6.5, 1 / (8 * 3600)],
                               rtol=0.03)


@pytest.mark.parametrize("option", [
    {"c": 0}, {"c": [0.25, 0.25, 0.25, 0]}, {"n_scales": 0}, {"n_scales": 2.7},
    {"min_wavelength_km": 500, "max_wavelength_km": 100},
    {"max_wavelength_km": 0}, {"zero_horizontal_wavenumbers": "no"},
    {"boost": 1}, {"refine": "yes"},
])
def test_invalid_options_are_refused(option):
    d = plane_wave(1 / 200, -1 / 300, 1 / 6.5, 1 / (8 * 3600), n_t=4)
    with pytest.raises(ValueError):
        gw.analyse_waves(d, "grid_4dst", **{"n_scales": 20, **option})


def test_unknown_option_is_refused():
    d = plane_wave(1 / 200, -1 / 300, 1 / 6.5, 1 / (8 * 3600), n_t=4)
    with pytest.raises(TypeError, match="link"):
        gw.analyse_waves(d, "grid_4dst", link="level")
