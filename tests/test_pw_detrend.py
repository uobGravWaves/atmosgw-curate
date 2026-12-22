"""Planetary-wave backgrounds as detrend steps ("ern18", "hindley23", "pwgrid";
analysis._pw_fit): window completeness, the fit file, orbit legs after thinning
and pair averaging, and agreement with the fit functions."""

import warnings

import numpy as np
import pytest
from test_detrend import example_profile

from atmosgw.curate.analysis import _pw_ern18 as ern
from atmosgw.curate.analysis import _pw_fit
from atmosgw.curate.analysis import _pw_hindley23 as hindley
from atmosgw.curate.analysis import _pw_pwgrid as pwgrid
from atmosgw.curate.analysis.detrend import IncompleteFitWindowWarning, detrend
from atmosgw.curate.data import states
from atmosgw.curate.data.formats import validate
from atmosgw.curate.data.select import select_profiles

START = np.datetime64("2007-01-01", "us")
ALT = np.arange(20.0, 31.0, 1.0)
ERN_SMALL = {"window_days": 5, "min_period_days": 5, "max_wave": 2,
             "tide_window_days": 3, "long_vertical_km": None}
PERIOD = 95.0  # minutes


def orbit(n_days=7, step_minutes=1.0, start_day=0):
    """(time [profile] datetime64, latitude, longitude, leg) of a precessing
    orbit, one profile every step_minutes."""
    minutes = np.arange(start_day * 1440, (start_day + n_days) * 1440, step_minutes)
    phase = 2 * np.pi * minutes / PERIOD
    lat = 70 * np.sin(phase)
    lon = (np.rad2deg(np.arctan2(np.cos(np.deg2rad(70)) * np.sin(phase),
                                 np.cos(phase)))
           - 360 * minutes / 1436.0 + 180) % 360 - 180
    legs = (np.cos(phase) < 0).astype(int)
    time = START + (minutes * 60e6).astype("m8[us]")
    return time, lat, lon, legs


def field(lat, lon, days, legs):
    """A zonal wave 1 travelling slowly, a stationary wave 2, opposite tides on
    the two legs (K)."""
    lon = np.deg2rad(lon)
    return (220 + 0.1 * lat + 6 * np.cos(lon - 2 * np.pi * days / 5)
            + 3 * np.sin(2 * lon) + np.where(legs == 0, 1.0, -1.0) * np.cos(lon))


def gridded(time, lat, lon, temperature):
    """A gridded profile Dataset [profile x level] on ALT."""
    shape = (time.size, ALT.size)
    ds = example_profile(np.broadcast_to(temperature[:, None], shape), ALT)
    for name, value in (("latitude", lat), ("longitude", lon)):
        ds[name] = (ds[name].dims, np.repeat(value[:, None], ALT.size, 1),
                    ds[name].attrs)
    ds["time"] = (ds["time"].dims, np.repeat(time[:, None], ALT.size, 1))
    return ds


def orbit_profiles(n_days=7, **options):
    time, lat, lon, legs = orbit(n_days, **options)
    days = (time - START) / np.timedelta64(1, "D")
    return gridded(time, lat, lon, field(lat, lon, days, legs)), legs


def quiet(**kw):
    """detrend with the warnings of incomplete windows and the vertical filter
    silenced."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IncompleteFitWindowWarning)
        return detrend(**kw)


# ------------------------------------------------------------- orbit legs


@pytest.mark.parametrize("step", [1.0, 2.0, 4.0, 8.0])
def test_legs_after_thinning(step):
    """Thinned tracks (every 2nd, 4th, 8th profile of a 1-minute track) keep
    their legs: neighbours stay within MAX_GAP_MINUTES."""
    time, lat, lon, legs = orbit(1, step_minutes=step)
    got = ern.orbit_legs(gridded(time, lat, lon, np.zeros(time.size)))
    clear = np.abs(np.cos(2 * np.pi * (time - START) / np.timedelta64(1, "m")
                          / PERIOD)) > 0.1
    np.testing.assert_array_equal(got[clear], legs[clear])
    assert np.all(got >= 0)


def test_legs_lost_when_thinned_past_the_gap():
    # profiles 12 minutes apart: no neighbour within 10 minutes, no leg
    time, lat, lon, _ = orbit(1, step_minutes=12.0)
    assert np.all(ern.orbit_legs(gridded(time, lat, lon, np.zeros(time.size))) == -1)


def test_legs_after_pair_averaging():
    """Pairs of neighbouring profiles averaged (as LIMS V6: position and time the
    mean of the pair) keep the legs of the pair, except where the pair spans a
    turning point."""
    time, lat, lon, legs = orbit(1, step_minutes=0.2)
    n = time.size // 2 * 2
    pair_time = time[:n:2] + (time[1:n:2] - time[:n:2]) / 2
    pair_lat = (lat[:n:2] + lat[1:n:2]) / 2
    pair_lon = np.rad2deg(np.angle(np.exp(1j * np.deg2rad(lon[:n:2]))
                                   + np.exp(1j * np.deg2rad(lon[1:n:2]))))
    same = legs[:n:2] == legs[1:n:2]
    thinned = slice(None, None, 3)  # (then every third pair: 1.2 minutes apart)
    got = ern.orbit_legs(gridded(pair_time[thinned], pair_lat[thinned],
                                 pair_lon[thinned], np.zeros(pair_time[thinned].size)))
    keep = same[thinned]
    np.testing.assert_array_equal(got[keep], legs[:n:2][thinned][keep])


def test_legs_of_a_regional_cut_from_the_global_data():
    """A box cut after the fit's legs are known: profile_legs takes them from the
    whole track; on the box alone isolated profiles have none."""
    time, lat, lon, legs = orbit(1)
    full = gridded(time, lat, lon, np.zeros(time.size))
    box = np.flatnonzero((lat > 10) & (lat < 12))
    cut = full.isel(profile=box)
    np.testing.assert_array_equal(ern.profile_legs(full, cut), legs[box])
    assert np.any(ern.orbit_legs(cut) == -1)


def test_tides_on_thinned_and_paired_data_through_detrend():
    """The whole step on a track thinned to every 4th profile: the tides on the
    two legs are separated, so the residual is small."""
    ds, _ = orbit_profiles(n_days=7, step_minutes=4.0)
    out = quiet(ds=ds, preset="ern18", **ERN_SMALL, mask_tropopause_kink=False)
    # (the lowest and highest two levels: too few points per leg for the tides;
    # about 2 % of profiles, at the orbit's turning points, have no leg)
    pert = out.temperature_perturbation.values[:, 2:-2]
    middle = (np.abs(out.latitude.values[:, 2:-2]) < 50) & (
        out.time.values[:, 2:-2].astype("datetime64[D]")
        == np.datetime64("2007-01-04"))
    assert np.isfinite(pert[middle]).mean() > 0.95
    assert np.sqrt(np.nanmean(pert[middle] ** 2)) < 0.3


# ------------------------------------------------------------- the steps


@pytest.mark.parametrize("name, options", [
    ("ern18", ERN_SMALL),
    ("hindley23", {}),
    ("pwgrid", {}),
])
def test_steps_match_the_fit_functions(name, options):
    """detrend(ds, name) gives the method's own fit at the grid's levels, and a
    valid Dataset."""
    ds, _ = orbit_profiles(n_days=7, step_minutes=2.0)
    out = quiet(ds=ds, preset=name, outlier_removal=False, **options)
    method = _pw_fit.METHODS[name]
    o = method.check_options(options)
    want = method.fit_and_evaluate(ds, ds, o, ALT).sum(-1)
    np.testing.assert_allclose(out.temperature_background.values,
                               want.astype(np.float32), atol=1e-3)
    np.testing.assert_allclose(
        out.temperature_perturbation.values + out.temperature_background.values,
        np.where(np.isfinite(want), ds.temperature.values, np.nan), atol=1e-3)
    modes = out.temperature_background_modes
    assert modes.dims == ("profile", "level", "mode")
    assert modes.attrs["modes"].split("; ") == method.modes(o)
    validate(out, "profile")


def test_incomplete_window_warned_and_flagged():
    """With 7 days of data and a 5-day window, the first and last 2 days lack
    window days: a warning naming them, and the state on their values only."""
    ds, _ = orbit_profiles(n_days=7, step_minutes=2.0)
    with pytest.warns(IncompleteFitWindowWarning, match="4 of 7 days"):
        out = detrend(ds, "ern18", **ERN_SMALL)
    flag = out.temperature_perturbation_flag.values
    marked = states.has_state(flag, "incomplete_fit_window")
    day = out.time.values[:, 0].astype("datetime64[D]")
    edge = np.isin(day, np.array(["2007-01-01", "2007-01-02", "2007-01-06",
                                  "2007-01-07"], dtype="datetime64[D]"))
    finite = np.isfinite(out.temperature_perturbation.values)
    assert np.all(marked[edge] == finite[edge])
    assert not marked[~edge].any()
    steps = __import__("json").loads(
        out.temperature_perturbation.attrs["detrending"])["steps"]
    assert steps[0]["days_incomplete"] == ["2007-01-01", "2007-01-02",
                                           "2007-01-06", "2007-01-07"]


def test_missing_interior_day_counts():
    """A day with no data inside the window makes its neighbours incomplete."""
    ds, _ = orbit_profiles(n_days=7, step_minutes=2.0)
    day = ds.time.values[:, 0].astype("datetime64[D]")
    ds = ds.isel(profile=np.flatnonzero(day != np.datetime64("2007-01-04")))
    with pytest.warns(IncompleteFitWindowWarning) as caught:
        detrend(ds, "pwgrid", window_days=3)
    text = str(caught[0].message)
    assert "2007-01-03: 1 days missing" in text and "2007-01-05: 1" in text


@pytest.mark.parametrize("name, options, want", [
    ("ern18", {}, 31),
    ("ern18", {"window_days": 5, "tide_window_days": 7}, 7),
    ("hindley23", {}, 3),
    ("pwgrid", {}, 1),
    ("pwgrid", {"window_days": 3}, 3),
])
def test_window_spans(name, options, want):
    method = _pw_fit.METHODS[name]
    span = method.span_days(method.check_options(options))
    day = np.datetime64("2007-01-20", "D")
    need = _pw_fit.needed_days(day, span)
    assert need.size == want
    assert need[need.size // 2] == day


def test_fit_days_and_coverage_warning():
    ds, _ = orbit_profiles(n_days=3, step_minutes=2.0)
    out = quiet(ds=ds, preset="pwgrid", fit_days=("2007-01-02", "2007-01-02"))
    day = out.time.values[:, 0].astype("datetime64[D]")
    pert = out.temperature_perturbation.values
    assert np.all(np.isnan(pert[day != np.datetime64("2007-01-02")]))
    assert np.isfinite(pert[day == np.datetime64("2007-01-02")]).mean() > 0.5
    box = ds.isel(profile=np.flatnonzero(np.abs(ds.longitude.values[:, 0]) < 40))
    with pytest.warns(UserWarning, match="whole globe"):
        quiet(ds=box, preset="pwgrid")


def test_rules():
    ds, _ = orbit_profiles(n_days=1, step_minutes=4.0)
    with pytest.raises(ValueError, match="one planetary-wave step"):
        detrend(ds, steps=["hindley23", "pwgrid"])
    with pytest.raises(ValueError, match="not both"):
        detrend(ds, "pwgrid", save_fit="a.nc", fit="b.nc")
    with pytest.raises(ValueError, match="temperature only"):
        detrend(ds, "pwgrid", var="pressure")
    with pytest.raises(TypeError, match="no option"):
        detrend(ds, "ern18", fwhm_days=1)
    gnss = ds.assign_attrs(instrument="GNSS")
    with pytest.raises(ValueError, match="tides=False"):
        detrend(gnss, "ern18")
    uneven = ds.copy(deep=True)
    uneven["altitude"].values[0] += 0.3
    with pytest.raises(ValueError, match="grid_limb_sounders"):
        detrend(uneven, "hindley23")


def test_chain_after_a_lowpass_step():
    """The fit acts on what the steps before it leave: after a vertical
    smoothing, the background is the fit to the smoothed temperature."""
    ds, _ = orbit_profiles(n_days=3, step_minutes=2.0)
    out = quiet(ds=ds, steps=[("smooth", {"window": 3.0}), "pwgrid"],
                mask_tropopause_kink=False)
    steps = quiet(ds=ds, steps=[("smooth", {"window": 3.0}), "pwgrid"],
                  keep_steps=True, mask_tropopause_kink=False)
    smoothed = ds.copy()
    smoothed["temperature"] = (ds.temperature.dims, steps[
        "temperature_perturbation_step1"].values.astype(float))
    want = quiet(ds=smoothed, preset="pwgrid")
    np.testing.assert_allclose(out.temperature_background.values,
                               want.temperature_background.values, atol=1e-3)


# ------------------------------------------------------------- the fit file


@pytest.mark.parametrize("name, options", [
    ("ern18", {**ERN_SMALL, "long_vertical_km": 40.0}),
    ("hindley23", {}),
    ("pwgrid", {}),
])
def test_fit_file_round_trip(tmp_path, name, options):
    """Fit a week and save; then detrend one day with fit=: the same values (to
    float32 coefficients), and the day's incomplete-window state from the
    file."""
    ds, _ = orbit_profiles(n_days=7, step_minutes=2.0)
    path = tmp_path / f"{name}.nc"
    full = quiet(ds=ds, preset=name, save_fit=path, **options)
    assert path.exists() and not list(tmp_path.glob("*.part"))
    day = ds.time.values[:, 0].astype("datetime64[D]")
    for when, incomplete in (("2007-01-04", False), ("2007-01-01", True)):
        p = np.flatnonzero(day == np.datetime64(when))
        with warnings.catch_warnings():
            warnings.simplefilter("error", IncompleteFitWindowWarning)
            if incomplete and name != "pwgrid":
                with pytest.warns(IncompleteFitWindowWarning):
                    one = detrend(ds.isel(profile=p), name, fit=path, **options)
            else:
                one = detrend(ds.isel(profile=p), name, fit=path, **options)
        np.testing.assert_allclose(one.temperature_background.values,
                                   full.temperature_background.values[p], atol=2e-3)
        marked = states.has_state(one.temperature_perturbation_flag.values,
                                  "incomplete_fit_window")
        assert marked.any() == (incomplete and name != "pwgrid")
    with pytest.raises(FileExistsError):
        detrend(ds, name, save_fit=path, **options)


def test_fit_file_refuses_a_mismatch(tmp_path):
    ds, _ = orbit_profiles(n_days=3, step_minutes=2.0)
    path = tmp_path / "f.nc"
    quiet(ds=ds, preset="hindley23", save_fit=path,
          fit_days=("2007-01-02", "2007-01-02"))
    day = ds.time.values[:, 0].astype("datetime64[D]")
    one = ds.isel(profile=np.flatnonzero(day == np.datetime64("2007-01-02")))
    with pytest.raises(ValueError, match="other options"):
        detrend(one, "hindley23", fit=path, fwhm=(4, 2, 2))
    with pytest.raises(ValueError, match="hindley23"):
        detrend(one, "pwgrid", fit=path)
    with pytest.raises(ValueError, match="other heights"):
        detrend(one.isel(level=slice(1, None)), "hindley23", fit=path)
    with pytest.raises(ValueError, match="no fit for 2007-01-03"):
        detrend(ds, "hindley23", fit=path, fit_days=("2007-01-02", "2007-01-03"))
    with pytest.raises(FileNotFoundError):
        detrend(one, "hindley23", fit=tmp_path / "none.nc")


def test_hindley23_on_a_grid_equals_fit_waves():
    """The fits at the grid's levels are those of fit_waves at those heights."""
    ds, _ = orbit_profiles(n_days=3, step_minutes=2.0)
    o = hindley.check_options({})
    day = np.datetime64("2007-01-02", "D")
    _, got = next(hindley.fit_days(ds, np.array([day]), ALT, o))
    want = hindley.fit_waves(ds, hindley.day_times(day, o), ALT, o["fwhm"])
    np.testing.assert_array_equal(got["mean"], want["mean"].values)


def test_pwgrid_fast_path_on_heights():
    ds, _ = orbit_profiles(n_days=1, step_minutes=8.0)
    fast = pwgrid.on_heights(ds, ALT)
    slow = pwgrid.on_heights(ds, ALT + 0.0)  # (same heights)
    np.testing.assert_array_equal(fast, slow)
    shifted = ds.assign(altitude=ds.altitude + 1e-9)
    np.testing.assert_allclose(pwgrid.on_heights(shifted, ALT)[2][:, 1:-1],
                               fast[2][:, 1:-1])


def test_pwgrid_points_removed_by_the_gridder_are_not_bridged():
    # the gridder sets a removed point NaN in every variable, altitude too; the
    # fit then took a temperature interpolated across it from the levels beside
    time, lat, lon, legs = orbit(3)
    rng = np.random.default_rng(1)
    t = (field(lat, lon, (time - START) / np.timedelta64(1, "D"), legs)[:, None]
         + 3 * rng.standard_normal((time.size, ALT.size)))
    removed = rng.random(t.shape) < 0.02
    removed[:, [0, -1]] = False
    kept = gridded(time, lat, lon, t[:, 0])
    kept["temperature"] = (kept.temperature.dims, np.where(removed, np.nan, t),
                           kept.temperature.attrs)
    as_gridded = kept.copy()
    for name in ("latitude", "longitude", "altitude"):
        as_gridded[name] = kept[name].where(~removed)
    as_gridded["time"] = kept["time"].where(~removed)
    assert np.isnan(pwgrid.on_heights(as_gridded, ALT)[2][removed]).all()
    np.testing.assert_array_equal(
        detrend(as_gridded, "pwgrid")["temperature_background"].values[~removed],
        detrend(kept, "pwgrid")["temperature_background"].values[~removed])


def test_overwrite_drops_the_earlier_modes_and_steps():
    # a second detrend kept the first's temperature_background_modes (and
    # keep_steps outputs) beside its own background
    ds, _ = orbit_profiles(2)
    first = detrend(ds, "pwgrid", keep_steps=True)
    assert "temperature_background_modes" in first
    assert "temperature_perturbation_step1" in first
    again = detrend(first, "polynomial", order=1, overwrite=True)
    fresh = detrend(ds, "polynomial", order=1)
    assert set(again.data_vars) == set(fresh.data_vars)
    np.testing.assert_array_equal(again["temperature_background"],
                                  fresh["temperature_background"])


def test_no_default_planetary_wave_preset():
    ds, _ = orbit_profiles(n_days=1, step_minutes=8.0)
    out = detrend(ds, window=6.0, mask_tropopause_kink=False)
    assert "savgol" in out.temperature_perturbation.attrs["detrending"]
    assert "temperature_background_modes" not in out


def test_uncertainty_not_propagated_through_a_fit():
    ds, _ = orbit_profiles(n_days=1, step_minutes=4.0)
    ds["temperature_uncertainty"] = (ds.temperature.dims,
                                     np.full(ds.temperature.shape, 0.5),
                                     {"units": "K"})
    out = quiet(ds=ds, preset="pwgrid")
    assert "temperature_perturbation_uncertainty" not in out


def test_ern18_with_tides_on_misc_files(tmp_path):
    """Profiles written as Misc day files (e.g. reduced to another instrument's
    resolution elsewhere), loaded, gridded, then "ern18" with tides by orbit leg
    and the fit file: the planetary waves and tides are removed."""
    from scipy.io import savemat

    from atmosgw.curate.grid import grid_limb_sounders
    from atmosgw.curate.matlab_time import datenum
    from atmosgw.curate.obs import load_limb_sounders

    time, lat, lon, legs = orbit(7, step_minutes=2.0)
    days = (time - START) / np.timedelta64(1, "D")
    temp = field(lat, lon, days, legs)
    stamp = days.astype(int)
    for k in range(7):
        p = stamp == k
        shape = (p.sum(), ALT.size)
        savemat(tmp_path / f"mine_2007d{k + 1:03d}.mat", {
            "Alt": np.broadcast_to(ALT, shape).copy(),
            "Lat": np.repeat(lat[p, None], ALT.size, 1),
            "Lon": np.repeat(lon[p, None], ALT.size, 1),
            "Temp": np.repeat(temp[p, None], ALT.size, 1),
            "Pres": np.broadcast_to(1000 * np.exp(-ALT / 7), shape).copy(),
            "Time": np.repeat(datenum(2007, 1, 1) + days[p, None], ALT.size, 1)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        grid = grid_limb_sounders(load_limb_sounders(
            ("2007-01-01", "2007-01-07"), "Misc", misc_path=tmp_path,
            misc_identifier="mine"))
    assert grid.attrs["instrument"] == "Misc"
    assert np.mean(ern.orbit_legs(grid) >= 0) > 0.95
    path = tmp_path / "fit.nc"
    out = quiet(ds=grid, preset="ern18", save_fit=path,
                fit_days=("2007-01-03", "2007-01-05"), **ERN_SMALL)
    day = ern._profile_times(out).astype("datetime64[D]")
    middle = ((np.abs(np.nanmedian(out.latitude.values, 1)) < 50)
              & (day == np.datetime64("2007-01-04")))[:, None]
    pert = out.temperature_perturbation.values
    inner = middle & np.isfinite(grid.temperature.values)
    inner[:, :2] = inner[:, -2:] = False
    assert np.isfinite(pert[inner]).mean() > 0.95
    assert np.sqrt(np.nanmean(pert[inner] ** 2)) < 0.3
    one = grid.isel(profile=np.flatnonzero(day == np.datetime64("2007-01-04")))
    again = detrend(one, "ern18", fit=path, **ERN_SMALL)
    np.testing.assert_allclose(again.temperature_background.values,
                               out.temperature_background.values[
                                   day == np.datetime64("2007-01-04")], atol=2e-3)


# ---------------------------------------------------------------- midnight


@pytest.mark.parametrize("name, options", [
    ("ern18", ERN_SMALL), ("hindley23", {}), ("pwgrid", {})])
def test_profile_across_midnight(name, options, tmp_path):
    """A profile from 23:59:55 to 00:00:15 is on its mean time's day in the fits,
    in fit_days and in select_profiles, with a saved fit too."""
    ds, _ = orbit_profiles(3, step_minutes=2.0)
    i = int(np.flatnonzero(ds.time.values[:, 0] == START + np.timedelta64(1, "D"))[0])
    time = ds.time.values.copy()
    time[i] = (np.datetime64("2007-01-01T23:59:55", "us")
               + (np.linspace(0, 20, ALT.size) * 1e6).astype("m8[us]"))
    ds["time"] = (ds.time.dims, time)
    day = ("2007-01-02", "2007-01-02")
    path = tmp_path / "fit.nc"
    whole = quiet(ds=ds, steps=[(name, {**options, "fit_days": day,
                                        "save_fit": str(path)})])
    kept = select_profiles(whole, time_range=day[0])
    assert kept.sizes["profile"] == 720
    np.testing.assert_array_equal(kept["time"][0], time[i])
    assert np.all(np.isfinite(kept["temperature_background"][0]))
    one = quiet(ds=select_profiles(ds, time_range=day[0]),
                steps=[(name, {**options, "fit": str(path)})])
    inner = slice(3, -3)  # (orbit legs of the cut day's first and last profiles)
    np.testing.assert_allclose(one["temperature_background"][inner],
                               kept["temperature_background"][inner], atol=2e-4)
