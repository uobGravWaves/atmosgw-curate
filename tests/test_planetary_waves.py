"""Planetary-wave fits (analysis._pw_hindley23, _pw_pwgrid) on synthetic data."""

import numpy as np
import pytest
import xarray as xr

from atmosgw.curate.analysis import _pw_ern18 as ern
from atmosgw.curate.analysis import _pw_hindley23 as pw
from atmosgw.curate.analysis import _pw_pwgrid as grid
from atmosgw.curate.obs.limb import load_limb_sounders

DAY = np.datetime64("2007-01-10", "us")
FWHM = (4.0, 2.0, 1.0)


def profiles(n=3000, seed=0, temperature=None, lon_range=(-180, 180)):
    """n profiles at 0-20 N over five days, 20-30 km."""
    rng = np.random.default_rng(seed)
    alt = np.tile(np.arange(20.0, 30.5, 1.0), (n, 1)) + rng.uniform(-0.3, 0.3, (n, 1))
    over = np.ones(alt.shape)
    lat = rng.uniform(0, 20, (n, 1)) * over
    lon = rng.uniform(*lon_range, (n, 1)) * over
    days = rng.uniform(-2, 3, (n, 1)) * over
    values = temperature(lat, np.deg2rad(lon), alt, days)
    dims = ("profile", "level")
    return xr.Dataset({"latitude": (dims, lat), "longitude": (dims, lon),
                       "altitude": (dims, alt), "temperature": (dims, values),
                       "time": (dims, DAY + (days * 86400e6).astype("m8[us]"))})


def steady(lat, lon, alt, days):
    return (220 + 8 * np.cos(lon - 0.5) + 3 * np.sin(2 * lon)
            + 1.5 * np.cos(9 * lon + 1))


def test_fit_equals_direct_weighted_least_squares():
    rng = np.random.default_rng(3)
    ds = profiles(temperature=lambda *x: steady(*x) + rng.normal(size=x[0].shape))
    fits = pw.fit_waves(ds, np.array([DAY]), np.array([25.0]), FWHM)
    lat, lon, alt, temp = (ds[n].values.ravel() for n in
                           ("latitude", "longitude", "altitude", "temperature"))
    days = (ds.time.values.ravel() - DAY) / pw._DAY
    std = np.array(FWHM) / 2.355
    w = np.exp(-((lat - 10) / std[0]) ** 2 / 2 - ((alt - 25) / std[1]) ** 2 / 2
               - (days / std[2]) ** 2 / 2)
    w = np.where(w > pw.MIN_WEIGHT, w, 0)
    angle = np.deg2rad(lon)[:, None] * pw.WAVES
    basis = np.concatenate([np.cos(angle), np.sin(angle), np.ones((lon.size, 1))], 1)
    want = np.linalg.lstsq(basis * np.sqrt(w)[:, None], temp * np.sqrt(w),
                           rcond=None)[0]
    at = fits.isel(time=0, height=0).sel(latitude=10)
    got = np.concatenate([at.cosine, at.sine, [at["mean"]]])
    np.testing.assert_allclose(got, want, atol=1e-9)


def test_waves_removed_and_mean_in_last_mode():
    ds = profiles(temperature=steady)
    times = pw._fit_times(DAY, DAY + pw._DAY, 24)
    fits = pw.fit_waves(ds, times, np.arange(19.0, 31.5, 0.5), FWHM)
    waves = pw.evaluate_waves(fits, ds)
    days = (ds.time.values - DAY) / pw._DAY
    inside = ((days > 0) & (days < 1) & (ds.altitude.values > 21)
              & (ds.altitude.values < 29))
    residual = ds.temperature.values - waves.sum(-1)
    assert np.max(np.abs(residual[inside])) < 1e-8
    lon = np.deg2rad(ds.longitude.values)
    np.testing.assert_allclose(waves[inside][:, 0], 8 * np.cos(lon - 0.5)[inside],
                               atol=1e-8)
    np.testing.assert_allclose(waves[inside][:, 8],
                               220 + 1.5 * np.cos(9 * lon + 1)[inside], atol=1e-8)
    assert np.all(np.isnan(waves[(days < 0) | (days > 1)]))


def test_badly_constrained_fit_is_nan():
    ds = profiles(temperature=steady, lon_range=(-180, 60))  # a 120 degree gap
    fits = pw.fit_waves(ds, np.array([DAY]), np.array([25.0]), FWHM)
    assert np.all(np.isnan(fits["mean"].values))


def test_fit_times():
    h = np.timedelta64(1, "h")
    np.testing.assert_array_equal(pw._fit_times(DAY + 7 * h, DAY + 13 * h, 6),
                                  DAY + np.array([6, 12, 18]) * h)
    np.testing.assert_array_equal(pw._fit_times(DAY, DAY + 23 * h, 24),
                                  [DAY, DAY + 24 * h])
    assert len(pw._fit_times(DAY, DAY, 24)) == 2


def test_option_checks():
    for check, options, match in (
            (pw.check_options, {"interval_hours": 7}, "divide 24"),
            (pw.check_options, {"fwhm": (4, 2)}, "three"),
            (pw.check_options, {"window": 1}, "Unknown"),
            (ern.check_options, {"window": 1}, "Unknown"),
            (grid.check_options, {"lon_bin": 50}, "divide 360"),
            (grid.check_options, {"max_wave": 6}, "too few")):
        with pytest.raises(ValueError, match=match):
            check(options)


def test_loader_has_no_fit(tmp_path):
    # (removed in favour of detrend's "ern18", "hindley23", "pwgrid")
    for option in ("pw_fit", "pw_mode", "pw_options"):
        with pytest.raises(TypeError, match=option):
            load_limb_sounders("2007-01-10", "SABER", file_path=tmp_path,
                               **{option: "hindley23"})


def three_waves(lat, lon, alt, days):
    return (220 + 0.5 * lat + 2 * alt + 8 * np.cos(lon - 0.5) + 3 * np.sin(2 * lon)
            + 2 * np.cos(3 * lon + 1))


def test_pwgrid_recovers_waves_with_empty_bins():
    # (no latitude gradient: bands average over the latitudes sampled)
    ds = profiles(temperature=lambda lat, *x: three_waves(0 * lat, *x),
                  lon_range=(-180, 100))  # 14 of 18 bins
    heights = np.arange(20.0, 30.5, 0.5)
    modes = grid.fit_and_evaluate(ds, ds, grid.check_options({}), heights)
    ok = np.isfinite(modes).all(-1)
    inside = ((ds.latitude.values > 0) & (ds.latitude.values < 20)
              & (ds.altitude.values > 21) & (ds.altitude.values < 29))
    assert ok[inside].all()
    lon = np.deg2rad(ds.longitude.values)
    want = np.stack([220 + 2 * ds.altitude.values, 8 * np.cos(lon - 0.5),
                     3 * np.sin(2 * lon), 2 * np.cos(3 * lon + 1)], -1)
    np.testing.assert_allclose(modes[ok], want[ok], atol=1e-8)


def test_pwgrid_bands_are_centred():
    ds = profiles(n=40000, temperature=three_waves)
    modes = grid.fit_and_evaluate(ds, ds, grid.check_options({}),
                                  np.arange(20.0, 30.5, 0.5))
    inside = (ds.latitude.values > 5) & (ds.latitude.values < 15)
    left = (ds.temperature.values - modes.sum(-1))[inside]
    assert abs(np.nanmean(left)) < 0.02  # (MATLAB's bin edges: 1.25 K)
    assert np.nanstd(left) < 0.1


def test_pwgrid_too_few_bins_is_nan():
    ds = profiles(temperature=three_waves, lon_range=(-180, 40))  # 11 of 18 bins
    modes = grid.fit_and_evaluate(ds, ds, grid.check_options({}),
                                  np.arange(20.0, 30.5, 0.5))
    assert np.isnan(modes).all()


def test_pwgrid_windows():
    h = np.timedelta64(1, "h")
    np.testing.assert_array_equal(
        grid.window_centres(DAY, DAY + 24 * h, 24), DAY + np.array([12, 36]) * h)
    np.testing.assert_array_equal(
        grid.window_centres(DAY + 7 * h, DAY + 13 * h, 6), DAY + np.array([9, 15]) * h)


def test_pwgrid_edge_of_coverage_uses_own_band():
    ds = profiles(temperature=lambda lat, *x: three_waves(0 * lat, *x))
    ds["latitude"] = ds.latitude * 0.85  # 0-17 N: no fit at 20 N or 5 S
    modes = grid.fit_and_evaluate(ds, ds, grid.check_options({}),
                                  np.arange(19.0, 31.5, 0.5))
    inside = (ds.altitude.values > 21) & (ds.altitude.values < 29)
    left = (ds.temperature.values - modes.sum(-1))[inside]
    assert np.max(np.abs(left)) < 1e-8
