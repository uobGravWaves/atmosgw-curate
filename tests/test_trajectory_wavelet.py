"""Known-answer tests for the "trajectory_wavelet" preset and its
wave_parameters (synthetic balloon and aircraft tracks). Tolerance: 5 % of the
sinusoid's flux (the wavelet's finite bandwidth and the 2-minute regrid),
away from segment ends."""

import json

import numpy as np
import pytest
import xarray as xr

from atmosgw.curate.analysis import analyse_waves
from atmosgw.curate.parameters import background as bg
from atmosgw.curate.parameters import wave_parameters
from atmosgw.curate.parameters.trajectory import colocated_profiles


def track(n, step_s, instrument, lat, lon, alt_km, u, v, w=None, temp=210.0,
          pres=70.0):
    t = np.datetime64("2019-01-01T00:00:00", "us") + (
        np.arange(n) * step_s * 1e6).astype("timedelta64[us]")
    ts = ("flight", "sample")
    data = {"eastward_wind": (ts, u[None]), "northward_wind": (ts, v[None]),
            "temperature": (ts, np.full((1, n), temp)),
            "pressure": (ts, np.full((1, n), pres)),
            "acs": (ts, np.zeros((1, n))), "propeller_on": (ts, np.zeros((1, n)))}
    if w is not None:
        data["upward_wind"] = (ts, w[None])
    return xr.Dataset(data, coords={
        "time": (ts, t[None]), "latitude": (ts, np.broadcast_to(lat, n)[None]),
        "longitude": (ts, np.broadcast_to(lon, n)[None]),
        "altitude": (ts, alt_km[None])},
        attrs={"format": "trajectory", "instrument": instrument})


def test_balloon_flux_known_answer():
    n, step = 5 * 1440, 60.0  # 5 days at 1 min
    t = np.arange(n) * step
    period, a, b, phase = 7200.0, 2.0, 0.03, 0.5  # s, m/s, m/s (isopycnal w), rad
    om = 2 * np.pi / period
    zeta = b / om * np.sin(om * t + phase)  # w = b cos(om t + phase)
    ds = track(n, step, "Loon", -45.0, 10.0 + t * 1e-5, 18.0 + zeta / 1e3,
               10.0 + a * np.cos(om * t), np.zeros(n))
    rec = analyse_waves(ds, "trajectory_wavelet")
    assert rec.attrs["platform"] == "balloon"
    par = wave_parameters(rec, temperature_gradient=0.0)
    factor = bg.GAS_CONSTANT_DRY_AIR / bg.KAPPA / bg.GAS_CONSTANT_DRY_AIR  # c_p/R
    rho = 70e2 / (bg.GAS_CONSTANT_DRY_AIR * 210.0)
    expected = rho * factor * a * b * np.cos(phase) / 2 * 1e3  # mPa
    zonal = par.momentum_flux_zonal.values[0]
    good = np.isfinite(zonal)
    assert good.sum() > 0.8 * n / 2  # (2 h trimmed each end, 2-minute grid)
    np.testing.assert_allclose(np.median(zonal[good]), expected, rtol=0.05)
    assert np.nanmax(np.abs(par.momentum_flux_west.values)) < 0.05 * expected
    assert float(np.nanmedian(par.isentrope_factor)) == pytest.approx(3.5, rel=1e-6)
    bands = np.nansum(par.momentum_flux_east_band.values[0], -1)
    np.testing.assert_allclose(bands[good], par.momentum_flux_east.values[0][good],
                               rtol=1e-5)
    # kinetic energy: 1/2 <u'^2> = a^2 / 4
    np.testing.assert_allclose(np.nanmedian(par.kinetic_energy), a ** 2 / 4, rtol=0.05)
    # (westward when w is in antiphase)
    ds2 = ds.copy()
    ds2["altitude"] = (("flight", "sample"), (18.0 - zeta / 1e3)[None])
    par2 = wave_parameters(analyse_waves(ds2, "trajectory_wavelet"),
                           temperature_gradient=0.0)
    np.testing.assert_allclose(np.nanmedian(par2.momentum_flux_zonal), -expected,
                               rtol=0.05)
    with pytest.raises(ValueError, match="temperature_gradient"):
        wave_parameters(rec)


def test_balloon_manoeuvre_and_short_segments():
    n, step = 3 * 1440, 60.0
    t = np.arange(n) * step
    ds = track(n, step, "Loon", 30.0, 0.0, 18.0 + 0 * t, np.sin(t / 3000),
               np.zeros(n))
    ds["acs"][0, 1440:1500] = 1  # (splits 3 days into two under 2 days)
    rec = analyse_waves(ds, "trajectory_wavelet")
    assert not np.any(rec.segment.values > 0)
    ds["acs"][0, 1440:1500] = 0
    rec = analyse_waves(ds, "trajectory_wavelet")
    assert int(rec.segment.max()) == 1


def test_colocated_profiles_no_segments():
    n, step = 1440, 60.0  # one day: shorter than a segment
    ds = track(n, step, "Loon", 30.0, 0.0, np.full(n, 18.0), np.zeros(n), np.zeros(n))
    rec = analyse_waves(ds, "trajectory_wavelet")
    with pytest.raises(ValueError, match="no analysed samples"):
        colocated_profiles(rec, ds)


def _balloon_records(n_samples, longitude):
    """Balloon records (2-minute samples at 18 km, 30 N) for colocated_profiles."""
    dims = ("flight", "sample")
    start = np.datetime64("2019-01-01T00:00:00", "us")
    time = start + np.arange(n_samples) * np.timedelta64(120, "s")
    return xr.Dataset({
        "time": (dims, time[None]),
        "altitude": (dims, np.full((1, n_samples), 18.0)),
        "latitude": (dims, np.full((1, n_samples), 30.0)),
        "longitude": (dims, np.full((1, n_samples), longitude))})


def _one_profile(longitudes):
    """One profile at 30 N, 2019-01-01 00:00, 200 K + 2 K/km above 10 km."""
    altitude = np.arange(10.0, 26.0)
    dims = ("profile", "level")
    shape = (1, altitude.size)
    time = np.full(shape, np.datetime64("2019-01-01T00:00:00", "us"))
    return xr.Dataset({
        "temperature": (dims, (200 + 2 * (altitude - 10))[None]),
        "altitude": (dims, altitude[None]),
        "latitude": (dims, np.full(shape, 30.0)),
        "longitude": (dims, np.asarray(longitudes, dtype=float)[None]),
        "time": (dims, time)})


def test_colocated_profiles_beyond_the_limits_give_nan():
    # one profile at the start of a 5-day flight, max_days=1: samples more than a
    # day later have no profile near them (they used to take the last value found)
    records = _balloon_records(5 * 720, longitude=10.0)
    temperature, gradient = colocated_profiles(records, _one_profile(np.full(16, 10.0)))
    days = np.arange(5 * 720) * 120 / 86400
    np.testing.assert_allclose(temperature.values[0, days < 0.9], 216.0)
    np.testing.assert_allclose(gradient.values[0, days < 0.9], 2.0)
    assert np.all(np.isnan(temperature.values[0, days > 1]))
    assert np.all(np.isnan(gradient.values[0, days > 1]))


def test_colocated_profile_across_the_dateline():
    # levels at 179.x E and 179.x W: the profile is at 180, not at 0 degrees
    longitudes = np.where(np.arange(16) < 8, 179.5, -179.5)
    at_dateline, _ = colocated_profiles(_balloon_records(100, longitude=179.0),
                                        _one_profile(longitudes))
    np.testing.assert_allclose(at_dateline.values, 216.0)
    at_greenwich, _ = colocated_profiles(_balloon_records(100, longitude=0.0),
                                         _one_profile(longitudes))
    assert np.all(np.isnan(at_greenwich.values))


def test_aircraft_flux_known_answer():
    n, step_km, speed = 4000, 0.1, 150.0  # 400 km leg at 0.1 km
    x = np.arange(n) * step_km
    lat = 50.0 + x / 111.2  # due north
    lam, a, b, phase = 20.0, 3.0, 1.0, 0.3
    k = 2 * np.pi / lam
    ds = track(n, step_km * 1e3 / speed, "FAAM", lat, -3.0, np.full(n, 10.0),
               a * np.cos(k * x), np.zeros(n), w=b * np.cos(k * x + phase),
               temp=220.0, pres=250.0)
    rec = analyse_waves(ds, "trajectory_wavelet")
    assert rec.attrs["platform"] == "aircraft" and int(rec.segment.max()) == 1
    par = wave_parameters(rec)
    rho = 250e2 / (bg.GAS_CONSTANT_DRY_AIR * 220.0)
    expected = rho * a * b * np.cos(phase) / 2 * 1e3
    mid = (rec.distance.values[0] > 100) & (rec.distance.values[0] < 300)
    np.testing.assert_allclose(np.median(par.momentum_flux_zonal.values[0][mid]),
                               expected, rtol=0.05)
    # a 20 km gap in w (over max_gap_km) is not filled: no flux there, and the
    # pieces either side (190 km each) still give the right flux mid-piece
    gap = (x > 190) & (x < 210)
    ds["upward_wind"][0, gap] = np.nan
    rec = analyse_waves(ds, "trajectory_wavelet")
    par = wave_parameters(rec)
    d = rec.distance.values[0]
    zonal = par.momentum_flux_zonal.values[0]
    assert np.all(np.isnan(zonal[(d > 192) & (d < 208)]))
    np.testing.assert_allclose(np.nanmedian(zonal[(d > 60) & (d < 130)]), expected,
                               rtol=0.05)
    # a short gap (1 km) is bridged
    ds["upward_wind"][0, :] = b * np.cos(k * x + phase)
    ds["upward_wind"][0, (x > 200) & (x < 201)] = np.nan
    par = wave_parameters(analyse_waves(ds, "trajectory_wavelet"))
    assert np.all(np.isfinite(par.momentum_flux_zonal.values[0][mid]))


def test_aircraft_repeated_positions():
    # one repeated position does not lose the leg; positions updated only
    # every 14 km leave nothing to analyse
    x = np.arange(400) * 1.0  # km
    k = 2 * np.pi / 20.0

    def run(position):
        ds = track(x.size, 4.0, "IAGOS", 50.0 + position / 111.2, -3.0,
                   np.full(x.size, 10.0), 3.0 * np.cos(k * x), np.zeros(x.size))
        return analyse_waves(ds, "trajectory_wavelet")

    frozen = x.copy()
    frozen[201] = x[200]
    full, rec = run(x), run(frozen)
    assert int(rec.segment.max()) == 1
    a, b = (np.abs(r["wavelet_eastward_wind"].values[0]) for r in (full, rec))
    np.testing.assert_allclose(b, a, atol=0.05 * 3.0)  # (5 % of the amplitude)
    assert int(run(x // 14 * 14).segment.max()) == 0


def test_aircraft_fine_samples_are_averaged_not_point_sampled():
    # 1 Hz at 125 m/s: a 1.25 km wave in w, point-sampled onto the 1 km grid,
    # appeared at 5 km with its full amplitude; a 5 km wave keeps its amplitude
    n, step_km = 4000, 0.125
    x = np.arange(n) * step_km
    lat = 50.0 + x / 111.2

    def amplitudes(wavelength):
        w = np.cos(2 * np.pi * x / wavelength)
        ds = track(n, 1.0, "FAAM", lat, -3.0, np.full(n, 10.0), 3 * w, np.zeros(n),
                   w=w, temp=220.0, pres=250.0)
        rec = analyse_waves(ds, "trajectory_wavelet")
        d = rec.distance.values[0]
        mid = (d > 200) & (d < 300)
        return np.abs(rec["wavelet_upward_velocity"].values[0][mid]).mean(axis=0)

    assert amplitudes(1.25).max() < 0.3  # (1.0 before)
    np.testing.assert_allclose(amplitudes(5.0).max(), 1.0, rtol=0.03)


def test_aircraft_gaps_give_nan_not_zero():
    # a 400 km leg with u, v, w and T waves; a 20 km gap in one variable at a
    # time: the quantities that need it are NaN there (not zero), the others
    # keep their values
    n, step_km, speed = 4000, 0.1, 150.0
    x = np.arange(n) * step_km
    k = 2 * np.pi / 20.0
    ds = track(n, step_km * 1e3 / speed, "FAAM", 50.0 + x / 111.2, -3.0,
               np.full(n, 10.0), 3.0 * np.cos(k * x), 2.0 * np.sin(k * x),
               w=np.cos(k * x + 0.3), temp=220.0, pres=250.0)
    ds["temperature"][0, :] = 220.0 + np.cos(k * x)
    gap = (x > 190) & (x < 210)

    def run(name):
        d = ds.copy(deep=True)
        if name:
            d[name][0, gap] = np.nan
        rec = analyse_waves(d, "trajectory_wavelet")
        dist = rec.distance.values[0]
        return wave_parameters(rec), (dist > 192) & (dist < 208), (
            dist > 60) & (dist < 130)

    full, _, _ = run(None)
    # provenance carried as the other presets
    ds.attrs.update(options='{"instrument": "FAAM"}', files_read="core_faam_x.nc")
    rec = analyse_waves(ds, "trajectory_wavelet")
    info = json.loads(rec.attrs["analysis"])
    assert rec.attrs["format_version"] == 1
    assert rec.attrs["load_options"] == '{"instrument": "FAAM"}'
    assert rec.attrs["files_read"] == "core_faam_x.nc"
    assert "ndst_commit" in info and "atmosgw_curate_version" in info
    assert "eastward_wind" in info["input_variables"]
    for name, gone, kept in (
            ("eastward_wind", ("momentum_flux_east", "momentum_flux_west",
                               "kinetic_energy"),
             ("momentum_flux_north", "momentum_flux_south",
              "temperature_perturbation_variance")),
            ("northward_wind", ("momentum_flux_north", "momentum_flux_south",
                                "kinetic_energy"),
             ("momentum_flux_east", "momentum_flux_west",
              "temperature_perturbation_variance")),
            ("temperature", ("temperature_perturbation_variance",),
             ("momentum_flux_east", "kinetic_energy"))):
        par, in_gap, away = run(name)
        for q in gone:
            assert np.all(np.isnan(par[q].values[0][in_gap])), (name, q)
            assert np.all(np.isfinite(par[q].values[0][away])), (name, q)
        for q in kept:
            assert np.all(np.isfinite(par[q].values[0][in_gap])), (name, q)
    # complete data: kinetic energy a^2/4 + b^2/4, T' variance 1/2
    mid = (full.distance.values[0] > 100) & (full.distance.values[0] < 300)
    np.testing.assert_allclose(np.median(full.kinetic_energy.values[0][mid]),
                               (9 + 4) / 4, rtol=0.05)
    np.testing.assert_allclose(
        np.median(full.temperature_perturbation_variance.values[0][mid]), 0.5,
        rtol=0.05)
    # (every scale, up to 200 km, only beyond 186 km from both ends)
    centre = np.abs(full.distance.values[0] - 200) < 5
    np.testing.assert_allclose(full.momentum_flux_scale_fraction.values[0][centre], 1.0)
    assert full.momentum_flux_scale_fraction.values[0][mid].min() < 1
