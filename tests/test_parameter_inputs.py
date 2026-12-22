"""wave_parameters refuses or masks inputs that would give plausible but wrong
values: other variables, other dimensions, other profiles, N <= 0, gravity
arrays, flags and variables of an earlier run, reversed pairs."""

import numpy as np
import pytest
import xarray as xr
from test_detrend import example_profile

import atmosgw as gw

Z = np.arange(20.0, 70.5, 0.5)
SHAPE = (3, Z.size)
PL = ("profile", "level")


def detrended(var="temperature", units="K"):
    """Three gridded profiles with a 10 km wave of 2 (K or units) on 220, 240 and
    260 K, one degree of latitude apart."""
    t = np.array([220.0, 240.0, 260.0])[:, None] + 0 * Z
    wave = 2 * np.cos(2 * np.pi * Z / 10 + 0.5 * np.arange(3)[:, None])
    ds = example_profile(t + wave, Z)
    ds["latitude"] = (PL, np.arange(3.0)[:, None] + 0 * Z)
    ds["longitude"] = (PL, np.full(SHAPE, 180.0))
    ds["temperature_background"] = (PL, t, {"units": "K"})
    ds[f"{var}_perturbation"] = (PL, wave, {"units": units})
    if var != "temperature":
        ds[var] = (PL, wave, {"units": units})
        ds[f"{var}_background"] = (PL, 0 * wave, {"units": units})
    return ds


def analysed(ds, preset="limb_pairs", **kw):
    return gw.analyse_waves(ds, preset, verbose=False, **kw)


@pytest.mark.parametrize("given", [
    {}, {"var": "hlos_wind"},
    {"var": "hlos_wind", "background_temperature": 240.0,
     "buoyancy_frequency": 0.02}])
def test_wind_amplitudes_give_no_energy_or_flux(given):
    d = detrended("hlos_wind", "m s-1")
    w = analysed(d, var="hlos_wind")
    with pytest.warns(UserWarning, match="need a temperature amplitude"):
        p = gw.wave_parameters(w, d, **given)
    assert np.all(np.isnan(p["potential_energy"]))
    assert np.all(np.isnan(p["momentum_flux"]))
    assert np.all(np.isfinite(p["vertical_wavelength"]))
    assert np.all(np.isfinite(p["horizontal_wavelength"]))


@pytest.mark.parametrize("name, value", [
    ("buoyancy_frequency", 0.02), ("background_temperature", 240.0),
    ("pressure", 10.0), ("density", 0.01), ("gravity", 9.8)])
def test_profile_fields_are_refused_for_pairs(name, value):
    d = detrended()
    w = analysed(d)
    with pytest.raises(ValueError, match=f"{name} has dimension profile"):
        gw.wave_parameters(w, d, **{name: xr.DataArray(np.full(SHAPE, value),
                                                       dims=PL)})
    on_levels = xr.DataArray(np.full(Z.size, value), dims="level")
    assert gw.wave_parameters(w, d, **{name: on_levels})["momentum_flux"].shape \
        == (2, Z.size)


def test_given_labels_must_match():
    d = detrended().assign_coords(profile=[1, 2, 3])
    w = analysed(d, "limb_1d")
    n = xr.DataArray(np.full(3, 0.02), dims="profile", coords={"profile": [3, 2, 1]})
    with pytest.raises(ValueError, match="other profile labels"):
        gw.wave_parameters(w, d, buoyancy_frequency=n)


@pytest.mark.parametrize("preset", ["limb_1d", "limb_pairs", "limb_triplets"])
def test_background_must_hold_the_same_profiles(preset):
    d = detrended()
    kw = {"groups": np.array([[1, 2, 3]])} if preset == "limb_triplets" else {}
    if kw:  # (a triangle, across the dateline)
        d["longitude"] = (PL, np.array([179.0, -179.5, 179.0])[:, None] + 0 * Z)
    w = analysed(d, preset, **kw)
    p = gw.wave_parameters(w, d)
    # the same places written otherwise: 0-360 longitudes, float32
    same = d.assign(longitude=(d.longitude % 360).astype("f4"),
                    latitude=d.latitude.astype("f4"))
    xr.testing.assert_identical(gw.wave_parameters(w, same), p)
    with pytest.raises(ValueError, match="does not match the records"):
        gw.wave_parameters(w, d.isel(profile=[1, 1, 0]))
    with pytest.raises(ValueError, match="does not match the records"):
        gw.wave_parameters(w, d.isel(profile=[0, 1]))
    with pytest.raises(ValueError, match="times differ"):
        gw.wave_parameters(w, d.assign(time=d.time + np.timedelta64(1, "h")))
    with pytest.raises(ValueError, match="altitudes"):
        gw.wave_parameters(w, d.assign(altitude=d.altitude + 0.5))


def test_given_n_at_or_below_zero():
    d = detrended()
    w = analysed(d)
    n = np.full((2, Z.size), 0.02)
    n[0, 40], n[1, 40], n[0, 50] = 0.0, -0.01, 0.003
    p = gw.wave_parameters(w, d, buoyancy_frequency=n)
    bad = (p["wave_flag"].values & 4096) > 0
    assert bad[:, 40].all() and bad.sum() == 2
    for name in ("potential_energy", "momentum_flux", "buoyancy_frequency"):
        np.testing.assert_array_equal(np.isnan(p[name]), bad)
    np.testing.assert_allclose(p["buoyancy_frequency"][0, 50], 0.003, rtol=1e-6)
    for one in (0.0, -0.02, xr.DataArray(-0.02)):
        with pytest.raises(ValueError, match="above 0"):
            gw.wave_parameters(w, d, buoyancy_frequency=one, check_units=False)


def test_gravity_is_the_same_however_given():
    d = detrended()
    w = analysed(d)
    want = gw.wave_parameters(w, d, gravity=9.5)
    for g in (xr.DataArray(9.5), np.full((2, Z.size), 9.5),
              xr.DataArray(np.full(Z.size, 9.5), dims="level")):
        got = gw.wave_parameters(w, d, gravity=g)
        for name in ("buoyancy_frequency", "potential_energy", "momentum_flux"):
            np.testing.assert_array_equal(got[name], want[name])
    # g(z): each level as with that level's g alone (N^2 not smoothed)
    g = xr.DataArray(9.80665 * (6371 / (6371 + Z)) ** 2, dims="level")
    got = gw.wave_parameters(w, d, gravity=g, buoyancy_window_km=0)
    one = gw.wave_parameters(w, d, gravity=float(g[60]), buoyancy_window_km=0)
    np.testing.assert_allclose(got["potential_energy"][:, 60],
                               one["potential_energy"][:, 60], rtol=1e-6)
    with pytest.raises(ValueError, match="gravity varies"):
        gw.wave_parameters(w, d, gravity=np.linspace(9.4, 9.8, 2 * Z.size)
                           .reshape(2, -1))


def test_rerun_clears_only_its_own_flags():
    d = detrended()
    t = d["temperature_background"].values.copy()
    t[:, 40:] -= 12 * np.clip(Z[40:] - Z[40], 0, 6)
    d["temperature_background"] = (PL, t, {"units": "K"})
    w = analysed(d)
    w["wave_flag"][0, 40:60] |= 4  # phase_difference_too_small
    w["wave_flag"][1, 30:50] |= 64  # below_noise_floor
    w["wave_flag"].attrs["flag_masks"] = np.append(
        w["wave_flag"].attrs["flag_masks"], 64).astype("u2")
    w["wave_flag"].attrs["flag_meanings"] += " below_noise_floor"
    first = gw.wave_parameters(w, d)
    assert ((first["wave_flag"] & 4096) > 0).any()
    again = gw.wave_parameters(first, d, buoyancy_frequency=0.02)
    np.testing.assert_array_equal(again["wave_flag"], w["wave_flag"])
    np.testing.assert_array_equal(gw.wave_parameters(again, d)["wave_flag"],
                                  first["wave_flag"])


def _same_as_fresh(first, records, background, **kw):
    """A rerun on the result of an earlier run equals a fresh run."""
    fresh = gw.wave_parameters(records, background, **kw)
    xr.testing.assert_identical(gw.wave_parameters(first, background, **kw), fresh)
    return fresh


def test_rerun_drops_what_it_no_longer_computes():
    # grid_3dp1: with zero background winds every intrinsic frequency was negative
    # and flagged; a rerun without winds kept the values and lost the flags
    from test_grid_4d import plane_wave
    g = plane_wave(1 / 200, 1 / 600, 1 / 6.5, 1 / (8 * 3600), n_t=12)
    d = gw.detrend(g, steps=[("polynomial", {"order": 0, "dim": "x"})])
    r = gw.analyse_waves(d, "grid_3dp1", n_scales=20, verbose=False)
    r["wave_flag"][0] |= 64  # below_noise_floor: not ours, kept
    r["wave_flag"].attrs["flag_masks"] = np.append(
        r["wave_flag"].attrs["flag_masks"], 64).astype("u2")
    r["wave_flag"].attrs["flag_meanings"] += " below_noise_floor"
    r["mine"] = r["amplitude_voice"] * 2  # (an unrelated variable, kept)
    winds = d.assign({name: d.temperature * 0 for name in (
        "eastward_wind_background", "northward_wind_background")})
    first = gw.wave_parameters(r, winds)
    assert np.all(first["wave_flag"] & 2048) and "intrinsic_frequency" in first
    fresh = _same_as_fresh(first, r, d)
    assert "intrinsic_frequency" not in fresh and "mine" in fresh
    assert np.all(fresh["wave_flag"][0] & 64)
    _same_as_fresh(fresh, r, winds)  # (and back)


def test_rerun_of_bands_without_the_raw_temperature():
    # sonde_bands: the tropopause altitude stayed while its flag was cleared
    from test_sonde_parameters import _wave
    rec, det = _wave(30.0)
    first = gw.wave_parameters(rec, det)
    assert "tropopause_altitude" in first and np.any(first["wave_flag"] & 8192)
    fresh = _same_as_fresh(first, rec, det.drop_vars("temperature"))
    assert "tropopause_altitude" not in fresh
    with pytest.warns(UserWarning, match="fixed 0.02"):
        _same_as_fresh(first, rec, det, buoyancy_frequency=0.02)


def _two_profiles():
    """Two profiles (220 and 240 K) one degree and 60 s apart."""
    d = detrended().isel(profile=[0, 1])
    d["time"] = (PL, d.time.values + (np.arange(2)[:, None] * 60).astype(
        "timedelta64[s]"))
    return d


@pytest.mark.parametrize("matlab_compat", [True, False])
def test_reversed_pair_is_refused(matlab_compat):
    # the midpoint of a reversed pair is the same; with matlab_compat=True the
    # background is the first profile's, and the flux changed by a quarter
    d = _two_profiles()
    w = analysed(d)
    gw.wave_parameters(w, d, matlab_compat=matlab_compat)
    with pytest.raises(ValueError, match="time_difference of the profiles of a pair"):
        gw.wave_parameters(w, d.isel(profile=[1, 0]), matlab_compat=matlab_compat)


def test_other_group_members_with_the_same_centroid_are_refused():
    d = detrended()
    d["longitude"] = (PL, np.array([179.0, -179.5, 179.0])[:, None] + 0 * Z)
    d["time"] = (PL, d.time.values + (np.arange(3)[:, None] * 60).astype(
        "timedelta64[s]"))
    w = analysed(d, "limb_triplets", groups=np.array([[1, 2, 3]]))
    gw.wave_parameters(w, d)
    with pytest.raises(ValueError, match="of the profiles of a group"):
        gw.wave_parameters(w, d.isel(profile=[2, 0, 1]))


def test_given_n_mostly_at_or_below_zero_is_masked_not_refused():
    # the unit check took the median of all values: negative for this array
    d = detrended()
    w = analysed(d)
    n = np.full((2, Z.size), 0.02)
    n[:, :70] = -0.01
    p = gw.wave_parameters(w, d, buoyancy_frequency=n)
    np.testing.assert_array_equal(np.isnan(p["buoyancy_frequency"]), n <= 0)
    np.testing.assert_array_equal((p["wave_flag"].values & 4096) > 0, n <= 0)
    n[:, 70:] = 0.02 / (2 * np.pi)  # (cyclic: still refused)
    with pytest.raises(ValueError, match="must be angular"):
        gw.wave_parameters(w, d, buoyancy_frequency=n)
