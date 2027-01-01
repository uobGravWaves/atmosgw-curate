"""Ern-style background (analysis._pw_ern18) on synthetic data."""

import numpy as np
import pytest
import xarray as xr

from atmosgw.curate.analysis import _pw_ern18 as ern

CENTRE = np.datetime64("2007-01-20T12:00", "us")
WINDOW = 31.0


def test_gram_equals_direct_products():
    rng = np.random.default_rng(1)
    terms = ern.basis(3, 4)
    gram = ern._Gram(terms)
    p = 500
    lon, days = rng.uniform(-np.pi, np.pi, p), rng.uniform(-15, 15, p)
    w, y = rng.uniform(0, 1, p), rng.normal(size=p)
    omega = 2 * np.pi / WINDOW
    e_lon = np.exp(1j * lon[:, None] * np.arange(2 * gram.max_n + 1))
    e_time = np.exp(-1j * omega * days[:, None]
                    * np.arange(-2 * gram.max_k, 2 * gram.max_k + 1))
    g, v = gram.tables(w, w * y, e_lon, e_time)
    n, k, s = terms.T
    phase = lon[:, None] * n - omega * days[:, None] * k
    b = np.where(s == 0, np.cos(phase), np.sin(phase))
    np.testing.assert_allclose(g, (b * w[:, None]).T @ b, atol=1e-9)
    np.testing.assert_allclose(v, (b * w[:, None]).T @ y, atol=1e-9)


def points(n=40000, seed=0):
    """Scattered points at 0-20 N, 20-30 km, +-16 days, with legs."""
    rng = np.random.default_rng(seed)
    lat = rng.uniform(0, 20, n)
    lon = rng.uniform(-np.pi, np.pi, n)
    alt = rng.uniform(20, 30, n)
    days = rng.uniform(-16, 16, n)
    legs = rng.integers(0, 2, n)
    return lat, lon, alt, days, legs


def field(lon, days, legs):
    w = 2 * np.pi / WINDOW
    planetary = (220 + 5 * np.cos(lon - 3 * w * days + 0.3)
                 + 3 * np.sin(2 * lon + 6 * w * days) + 2 * np.cos(6 * lon))
    tides = np.where(legs == 0, 1.5 + np.cos(2 * lon), -1.5 - np.cos(2 * lon))
    return planetary, tides


def fit(temp, lat, lon, alt, days, legs, **options):
    time = CENTRE + (days * 86400e6).astype("m8[us]")
    ctx = (lat, lon, alt, temp, time, np.arange(lat.size))
    heights = np.arange(19.0, 31.5, 0.5)
    o = ern.check_options(options)
    fits, tide_fits, terms, tide_terms = ern.fit_day(ctx, CENTRE, heights, o, legs)
    q = np.flatnonzero((np.abs(days) < 0.5) & (lat > 4) & (lat < 16)
                       & (alt > 22) & (alt < 28))
    got = ern._evaluate(fits, terms, lat[q], lon[q], alt[q], days[q], heights,
                        2 * np.pi / WINDOW)
    tide = np.full(q.size, np.nan)
    if tide_fits is not None:
        for leg in (0, 1):
            r = legs[q] == leg
            tide[r] = ern._evaluate(tide_fits[:, :, leg], tide_terms, lat[q][r],
                                    lon[q][r], alt[q][r], np.zeros(r.sum()), heights,
                                    0.0)
    return q, got, tide


def test_planetary_waves_recovered_exactly():
    lat, lon, alt, days, legs = points()
    planetary, _ = field(lon, days, legs)
    q, got, _ = fit(planetary, lat, lon, alt, days, legs, tides=False)
    np.testing.assert_allclose(got, planetary[q], atol=1e-3)


@pytest.mark.slow
def test_tides_recovered():
    # leg-dependent tides look like noise to the planetary-wave fit (as in the
    # method), so the recovery is statistical
    lat, lon, alt, days, legs = points(n=150000)
    planetary, tides = field(lon, days, legs)
    q, got, tide = fit(planetary + tides, lat, lon, alt, days, legs)
    assert np.sqrt(np.mean((got - planetary[q]) ** 2)) < 0.4
    assert np.sqrt(np.mean((got + tide - planetary[q] - tides[q]) ** 2)) < 0.35


def test_no_data_near_centre_is_nan():
    lat, lon, alt, days, legs = points()
    keep = np.abs(days) > 2
    lat, lon, alt, days, legs = (x[keep] for x in (lat, lon, alt, days, legs))
    temp = sum(field(lon, days, legs))
    time = CENTRE + (days * 86400e6).astype("m8[us]")
    o = ern.check_options({"tides": False})
    fits, tides, _, _ = ern.fit_day((lat, lon, alt, temp, time, np.arange(lat.size)),
                                    CENTRE, np.array([25.0]), o)
    assert tides is None
    assert np.all(np.isnan(fits))


def test_long_vertical_removes_the_strongest_long_wave():
    z = np.tile(np.arange(20.0, 100.0, 0.5), (3, 1))
    long = 4 * np.cos(2 * np.pi * z / 61.0 + 0.7)
    short = 1 * np.sin(2 * np.pi * z / 5.0)
    residual = long + short
    residual[2, :] = np.nan
    removed = ern.long_vertical(residual, z, 40.0)
    left = residual - removed
    assert np.max(np.abs(left[:2])) < 1.3
    assert np.std(left[:2]) < 0.8
    assert np.all(np.isnan(removed[2]))


def test_orbit_legs():
    t = np.datetime64("2007-01-01", "us") + np.arange(200) * np.timedelta64(60, "s")
    lat = 80 * np.sin(2 * np.pi * np.arange(200) / 95.0)
    ds = xr.Dataset({"latitude": (("profile", "level"), np.repeat(lat[:, None], 3, 1)),
                     "time": (("profile", "level"),
                              np.repeat(t[:, None], 3, 1))})
    legs = ern.orbit_legs(ds)
    rising = np.cos(2 * np.pi * np.arange(200) / 95.0) > 0.05
    falling = np.cos(2 * np.pi * np.arange(200) / 95.0) < -0.05
    assert np.all(legs[rising] == 0) and np.all(legs[falling] == 1)


def test_options():
    assert ern.check_options({})["window_days"] == 31.0
    with pytest.raises(ValueError, match="GNSS"):
        ern.check_options({}, "GNSS")
    ern.check_options({"tides": False}, "GNSS")
    with pytest.raises(ValueError, match="Unknown"):
        ern.check_options({"fwhm_days": 1})
    assert ern.check_options({"long_vertical_km": None})["long_vertical_km"] is None


@pytest.mark.slow
def test_fit_and_evaluate_on_an_orbit():
    # profiles every 2 minutes along a 95-minute orbit precessing slowly, 33 days
    minutes = np.arange(0, 33 * 1440, 2.0)
    phase = 2 * np.pi * minutes / 95.0
    lat = 60 * np.sin(phase)
    lon = (np.rad2deg(np.arctan2(np.cos(np.deg2rad(60)) * np.sin(phase), np.cos(phase)))
           - 360 * minutes / 1436.0 + 180) % 360 - 180
    alt = np.arange(20.0, 31.0, 1.0)
    days = minutes / 1440 - 16.5
    legs = (np.cos(phase) < 0).astype(int)
    planetary, tides = field(np.deg2rad(lon), days, legs)
    shape = (minutes.size, alt.size)
    time = (np.datetime64("2007-01-04", "us")
            + (minutes * 60e6).astype("m8[us]"))
    long = 2 * np.cos(2 * np.pi * alt / 50.0)
    temp = (planetary + tides)[:, None] + long
    dims = ("profile", "level")
    ds = xr.Dataset({"latitude": (dims, np.repeat(lat[:, None], alt.size, 1)),
                     "longitude": (dims, np.repeat(lon[:, None], alt.size, 1)),
                     "altitude": (dims, np.broadcast_to(alt, shape).copy()),
                     "temperature": (dims, temp),
                     "time": (dims, np.repeat(time[:, None], alt.size, 1))})
    np.testing.assert_array_equal(ern.orbit_legs(ds)[np.abs(np.cos(phase)) > 0.1],
                                  legs[np.abs(np.cos(phase)) > 0.1])
    target = ds.isel(profile=np.flatnonzero(np.abs(days - 0.5) < 0.5))
    o = ern.check_options({})
    out = ern.fit_and_evaluate(ds, target, o, np.arange(18.0, 33.5, 0.5))
    assert out.shape == target.temperature.shape + (3,)
    residual = target.temperature.values - out.sum(-1)
    inner = (np.abs(target.latitude.values) < 50)
    assert np.isfinite(residual[inner]).mean() > 0.95
    assert np.sqrt(np.nanmean(residual[inner] ** 2)) < 0.5


def test_long_vertical_on_a_short_profile():
    z = np.tile(np.arange(20.0, 60.0, 0.5), (1, 1))
    wave = 2 * np.cos(2 * np.pi * z / 45.0 + 1.0)
    removed = ern.long_vertical(wave, z, 40.0)
    assert np.sqrt(np.mean((removed - wave) ** 2)) < 0.15


def test_legs_from_the_full_load_for_a_boxed_load():
    minutes = np.arange(0, 2000, 1.0)
    lat = 70 * np.sin(2 * np.pi * minutes / 95.0)
    t = np.datetime64("2007-01-01", "us") + (minutes * 60e6).astype("m8[us]")
    dims = ("profile", "level")

    def make(q):
        return xr.Dataset({"latitude": (dims, np.repeat(lat[q, None], 2, 1)),
                           "time": (dims, np.repeat(t[q, None], 2, 1))})

    full = make(np.arange(minutes.size))
    boxed = np.flatnonzero((lat > 10) & (lat < 11))  # isolated profiles
    legs = ern.profile_legs(full, make(boxed))
    assert np.all(legs >= 0)
    np.testing.assert_array_equal(legs, ern.orbit_legs(full)[boxed])


@pytest.mark.slow
def test_shared_day_sums_match_day_by_day_fits(monkeypatch):
    # several output days (the sums of each day shared between windows, and in
    # chunks) give the fits made day by day, to rounding; profiles at midnight
    minutes = np.arange(0, 36 * 1440, 3.0)
    phase = 2 * np.pi * minutes / 95.0
    rng = np.random.default_rng(3)
    lat = 60 * np.sin(phase)
    lon = (-360 * minutes / 1436.0 + 30 * phase) % 360 - 180
    alt = np.arange(20.0, 29.0, 1.0)
    shape = (minutes.size, alt.size)
    days = minutes / 1440
    temp = (5 * np.cos(np.deg2rad(2 * lon) - 2 * np.pi * days / 6)[:, None]
            + rng.normal(0, 1, shape))
    time = np.datetime64("2007-01-01", "us") + (minutes * 60e6).astype("m8[us]")
    dims = ("profile", "level")
    ds = xr.Dataset({"latitude": (dims, np.repeat(lat[:, None], alt.size, 1)),
                     "longitude": (dims, np.repeat(lon[:, None], alt.size, 1)),
                     "altitude": (dims, np.broadcast_to(alt, shape).copy()),
                     "temperature": (dims, temp),
                     "time": (dims, np.repeat(time[:, None], alt.size, 1))})
    target = ds.isel(profile=np.flatnonzero((days >= 16) & (days < 19)))
    o = ern.check_options({"long_vertical_km": None})
    heights = np.arange(18.0, 31.5, 0.5)
    shared = ern.fit_and_evaluate(ds, target, o, heights)
    monkeypatch.setattr(ern, "CHUNK_DAYS", 2)
    chunked = ern.fit_and_evaluate(ds, target, o, heights)
    monkeypatch.setattr(ern, "_shared_sums", lambda o: False)
    by_day = ern.fit_and_evaluate(ds, target, o, heights)
    assert np.isfinite(by_day).mean() > 0.5
    np.testing.assert_allclose(shared, by_day, rtol=0, atol=1e-8)
    np.testing.assert_allclose(chunked, by_day, rtol=0, atol=1e-8)


def _orbit_dataset(n_days=36, step_minutes=3.0, levels=np.arange(20.0, 29.0, 1.0)):
    minutes = np.arange(0, n_days * 1440, step_minutes)
    phase = 2 * np.pi * minutes / 95.0
    rng = np.random.default_rng(3)
    lat = 60 * np.sin(phase)
    lon = (-360 * minutes / 1436.0 + 30 * phase) % 360 - 180
    shape = (minutes.size, levels.size)
    days = minutes / 1440
    temp = (5 * np.cos(np.deg2rad(2 * lon) - 2 * np.pi * days / 6)[:, None]
            * (1 + 0.02 * levels) + rng.normal(0, 1, shape))
    time = np.datetime64("2007-01-01", "us") + (minutes * 60e6).astype("m8[us]")
    dims = ("profile", "level")
    return xr.Dataset({"latitude": (dims, np.repeat(lat[:, None], levels.size, 1)),
                       "longitude": (dims, np.repeat(lon[:, None], levels.size, 1)),
                       "altitude": (dims, np.broadcast_to(levels, shape).copy()),
                       "temperature": (dims, temp),
                       "time": (dims, np.repeat(time[:, None], levels.size, 1))}), days


@pytest.mark.slow
def test_parallel_workers_and_solvers_agree(monkeypatch):
    # latitudes fitted in parallel (LU solves) give the serial (Cholesky) fits
    ds, days = _orbit_dataset()
    target = ds.isel(profile=np.flatnonzero((days >= 17) & (days < 19)))
    o = ern.check_options({"long_vertical_km": None})
    heights = np.arange(20.0, 29.0, 1.0)
    monkeypatch.setenv("ATMOSGW_FIT_WORKERS", "1")
    serial = ern.fit_and_evaluate(ds, target, o, heights)
    monkeypatch.setenv("ATMOSGW_FIT_WORKERS", "3")
    parallel = ern.fit_and_evaluate(ds, target, o, heights)
    assert np.isfinite(serial).mean() > 0.5
    np.testing.assert_array_equal(np.isnan(serial), np.isnan(parallel))
    np.testing.assert_allclose(parallel, serial, rtol=0, atol=1e-8)


@pytest.mark.slow
def test_level_sums_need_not_match_fit_heights(monkeypatch):
    # data on 1 km levels, fits on 0.5 km heights from 19 km: the per-level sums,
    # weighted to the heights, give the point-by-point fits (_fit_grid_points)
    ds, days = _orbit_dataset(n_days=34, step_minutes=6.0)
    ctx = ern._points(ds)
    heights = np.arange(19.0, 29.5, 0.5)
    day = np.array(["2007-01-17"], dtype="datetime64[D]")
    centre = day[0].astype("datetime64[us]") + ern._DAY // 2
    o = ern.check_options({"long_vertical_km": None, "tides": False})
    shared = ern._fit_planetary_days(ctx, day, heights, o)[0]
    by_level, _, _, _ = ern.fit_day(ctx, centre, heights, o)
    monkeypatch.setattr(ern, "_on_levels", lambda alt, heights: None)
    by_point, _, _, _ = ern.fit_day(ctx, centre, heights, o)
    assert np.isfinite(by_point).mean() > 0.3
    for got in (shared, by_level):
        np.testing.assert_array_equal(np.isnan(got), np.isnan(by_point))
        np.testing.assert_allclose(got, by_point, rtol=0, atol=1e-7)
