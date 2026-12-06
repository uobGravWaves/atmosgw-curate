"""Tests of ``line_of_sight=True`` (``obs/_saber_los.py``, new code): a synthetic
circular orbit with a known answer (the function, and the loader on synthetic
orbit files, which run in CI), the option checks, and, where the data are
present, SABER 2007-01-01 against the spacecraft positions in the orbit files.

Truth is the great-circle bearing at the tangent point towards the sub-
spacecraft point (spherical), the standard initial-bearing formula, written
here independently of the module. Tolerances: synthetic 0.05 deg (the method
is exact for a circular orbit; the margin is for the fit); real data 0.3 deg
rms and 0.6 deg max (validated: 0.18 and 0.43 over 2,746 profiles).
"""

import netCDF4
import numpy as np
import pytest

from atmosgw.curate.grid import grid_limb_sounders
from atmosgw.curate.obs import load_limb_sounders
from atmosgw.curate.obs._saber_los import saber_los_azimuth

ROT = 360.98564736629 / 86400.0  # deg per s, sidereal
GAMMA = 26.0  # angular distance of the tangent points from the track, deg
KW = {"keep_outliers": True}


def _wrap180(x):
    return (np.asarray(x) + 180.0) % 360.0 - 180.0


def _bearing(lat1, lon1, lat2, lon2):
    """Initial great-circle bearing (deg clockwise from north) from point 1 to 2."""
    p1, p2, dl = np.deg2rad(lat1), np.deg2rad(lat2), np.deg2rad(lon2 - lon1)
    return np.rad2deg(np.arctan2(np.sin(dl) * np.cos(p2),
                                 np.cos(p1) * np.sin(p2)
                                 - np.sin(p1) * np.cos(p2) * np.cos(dl))) % 360.0


def _track(t, side, theta0=0.3, inclination=74.0):
    """Tangent points (lat, lon in the rotating frame, deg) at GAMMA degrees
    from a circular orbit (625 km, ~97 min), on the side (+1 or -1) of the
    orbit pole, at times t [s]; and the true azimuth towards the satellite."""
    a, mu = 6371.0 + 625.0, 398600.4418
    theta = theta0 + np.sqrt(mu / a**3) * np.asarray(t, dtype=float)
    i = np.deg2rad(inclination)
    e1, e2 = np.array([1.0, 0, 0]), np.array([0, np.cos(i), np.sin(i)])
    pole = np.cross(e1, e2)
    sat = np.cos(theta)[:, None] * e1 + np.sin(theta)[:, None] * e2
    g = np.deg2rad(GAMMA)
    tp = np.cos(g) * sat + side * np.sin(g) * pole

    def ground(v):
        lon = np.rad2deg(np.arctan2(v[:, 1], v[:, 0])) - ROT * np.asarray(t)
        return np.rad2deg(np.arcsin(v[:, 2])), (lon + 180.0) % 360.0 - 180.0

    lat, lon = ground(tp)
    sat_lat, sat_lon = ground(sat)
    return lat, lon, _bearing(lat, lon, sat_lat, sat_lon)


def test_known_answer_both_sides():
    t = np.arange(0.0, 3 * 5800.0, 60.0)
    results = {}
    for side in (1, -1):
        lat, lon, truth = _track(t, side)
        az, yaw = saber_los_azimuth(lat, lon, t)
        assert np.isfinite(az).all()
        assert yaw.dtype == np.int8 and (yaw == side).all()  # left +1, right -1
        assert np.abs(_wrap180(az - truth)).max() < 0.05
        results[side] = az
    # the other side looks the other way: at the same satellite position the
    # azimuths differ by roughly 180 deg (the tangent points are at different
    # latitudes and longitudes, so the difference varies a lot along the orbit:
    # only the sign of the mean cosine is tested; each side is exact above)
    assert np.mean(np.cos(np.deg2rad(results[1] - results[-1]))) < -0.3


def test_unsorted_input_and_nan_points():
    t = np.arange(0.0, 6000.0, 60.0)
    lat, lon, truth = _track(t, 1)
    order = np.random.default_rng(3).permutation(t.size)
    az, yaw = saber_los_azimuth(lat[order], lon[order], t[order])
    az0, yaw0 = saber_los_azimuth(lat, lon, t)
    np.testing.assert_array_equal(az, az0[order])
    np.testing.assert_array_equal(yaw, yaw0[order])
    lat2, lon2 = lat.copy(), lon.copy()
    lat2[10] = np.nan
    az2, yaw2 = saber_los_azimuth(lat2, lon2, t)
    assert np.isnan(az2[10]) and np.isfinite(np.delete(az2, 10)).all()
    assert yaw2[10] == 0 and (np.delete(yaw2, 10) == 1).all()


def test_gap_with_side_switch():
    # a yaw change inside a gap of 40 min: the sides must not be fitted together
    t1, t2 = np.arange(0.0, 3000.0, 60.0), np.arange(5400.0, 8400.0, 60.0)
    lat1, lon1, truth1 = _track(t1, 1)
    lat2, lon2, truth2 = _track(t2, -1)
    az, yaw = saber_los_azimuth(np.r_[lat1, lat2], np.r_[lon1, lon2], np.r_[t1, t2])
    assert np.isfinite(az).all()
    assert (yaw[:t1.size] == 1).all() and (yaw[t1.size:] == -1).all()
    assert np.abs(_wrap180(az - np.r_[truth1, truth2])).max() < 0.05


def test_isolated_and_short_segments_are_nan():
    t = np.r_[0.0, 5000.0 + 60.0 * np.arange(5), 9000.0 + 60.0 * np.arange(40),
              20000.0 + 60.0 * np.arange(7)]
    lat, lon, truth = _track(t, 1)
    az, yaw = saber_los_azimuth(lat, lon, t)
    assert (yaw[:6] == 0).all() and (yaw[46:] == 0).all() and (yaw[6:46] == 1).all()
    assert np.isnan(az[:6]).all()          # one alone, then five
    assert np.isfinite(az[6:46]).all()
    assert np.isnan(az[46:]).all()         # seven: one short of 8
    assert np.abs(_wrap180(az[6:46] - truth[6:46])).max() < 0.05
    empty_az, empty_yaw = saber_los_azimuth([], [], [])
    assert empty_az.size == empty_yaw.size == 0


# loader, on synthetic orbit files


def _synthetic_orbit(root, t, side, ms0=10 * 3600 * 1000):
    """One orbit file (start day 2007-01-01) with an event per time t [s from
    10:00], three levels (30, 35, 40 km) all at the track's tangent point."""
    lat, lon, truth = _track(t, side)
    folder = root / "2007" / "001"
    folder.mkdir(parents=True, exist_ok=True)
    n = len(t)
    with netCDF4.Dataset(folder / "SABER_L2A_2007001_30000_02.07.nc", "w") as f:
        f.createDimension("event", n)
        f.createDimension("altitude", 3)
        f.Data_Product_Version = "02.07"

        def var(name, value, dims=("event", "altitude"), kind="f8"):
            v = f.createVariable(name, kind, dims)
            v.missing_value = np.array(-999, dtype=kind)
            v[:] = value
        var("date", np.full(n, 2007001), ("event",), "i4")
        var("time", np.tile((ms0 + 1000.0 * np.asarray(t))[:, None], (1, 3)), kind="i4")
        var("tpaltitude", np.tile([30.0, 35.0, 40.0], (n, 1)))
        var("tplatitude", np.tile(lat[:, None], (1, 3)))
        var("tplongitude", np.tile(lon[:, None], (1, 3)))
        var("pressure", np.tile([50.0, 20.0, 8.0], (n, 1)))
        var("ktemp", np.full((n, 3), 220.0))
    return truth


def test_loader_on_synthetic_orbit(tmp_path):
    t = np.arange(0.0, 7200.0, 60.0)  # 10:00 to 11:59
    truth = _synthetic_orbit(tmp_path, t, 1)
    ds = load_limb_sounders("2007-01-01", "SABER", saber_files="orbit",
                            line_of_sight=True,
                            file_path=tmp_path, **KW)
    az = ds.line_of_sight_azimuth
    # (days read only as padding are not reported missing)
    assert ds.attrs["files_not_found"] == ""
    assert az.dims == ("profile", "level") and az.dtype == np.float64
    assert az.attrs["units"] == "degree"
    assert "35 km" in az.attrs["comment"] and "0.18" in az.attrs["comment"]
    # one value per profile, repeated over the levels
    np.testing.assert_array_equal(az.values, np.repeat(az.values[:, :1], 3, axis=1))
    assert np.abs(_wrap180(az.values[:, 0] - truth)).max() < 0.05
    # a part of the day (strict times) and a latitude box: the profiles kept
    # have the same values as in the whole day (neighbours beyond the range used)
    part = load_limb_sounders(["2007-01-01T10:29:30", "2007-01-01T11:10:30"], "SABER",
                              saber_files="orbit", line_of_sight=True,
                              file_path=tmp_path,
                              time_handling="strict", **KW)
    assert part.sizes["profile"] == 41
    np.testing.assert_array_equal(part.line_of_sight_azimuth.values[:, 0],
                                  az.values[30:71, 0])
    boxed = load_limb_sounders("2007-01-01", "SABER", saber_files="orbit",
                               line_of_sight=True, file_path=tmp_path, lat_range=(-30,
                               40),
                               **KW)
    keep = (ds.latitude.values[:, 1] >= -30) & (ds.latitude.values[:, 1] <= 40)
    assert 0 < boxed.sizes["profile"] == keep.sum() < t.size
    np.testing.assert_array_equal(boxed.line_of_sight_azimuth.values, az.values[keep])
    # interpolated heights: the profile's value copied to every output level
    grid = grid_limb_sounders(
        load_limb_sounders("2007-01-01", "SABER", saber_files="orbit",
                           line_of_sight=True, file_path=tmp_path),
        height_scale=np.arange(30.0, 40.5, 1.0))
    rows = grid.line_of_sight_azimuth.values
    np.testing.assert_array_equal(rows, np.repeat(rows[:, :1], rows.shape[1], axis=1))
    np.testing.assert_array_equal(rows[:, 0], az.values[:, 0])
    # yaw_mode: the same fit's side (this track is on the left: +1), int8, one
    # value per profile, 0 where the azimuth is NaN, equal under selection
    yaw = ds.yaw_mode
    assert yaw.dtype == np.int8 and yaw.dims == ("profile", "level")
    assert (yaw.values[np.isfinite(az.values)] == 1).all()
    assert (yaw.values[np.isnan(az.values)] == 0).all()
    assert list(yaw.attrs["flag_values"]) == [-1, 0, 1]
    assert "2007-01-12" in yaw.attrs["comment"]
    np.testing.assert_array_equal(part.yaw_mode.values[:, 0], yaw.values[30:71, 0])
    np.testing.assert_array_equal(boxed.yaw_mode.values, yaw.values[keep])
    np.testing.assert_array_equal(grid.yaw_mode.values[:, 0], yaw.values[:, 0])
    # without the option the variable is absent
    plain = load_limb_sounders("2007-01-01", "SABER", saber_files="orbit",
                               file_path=tmp_path, **KW)
    assert "line_of_sight_azimuth" not in plain and "yaw_mode" not in plain


def test_option_checks(tmp_path):
    with pytest.raises(ValueError, match="not ACE"):
        load_limb_sounders("2007-01-01", "ACE", line_of_sight=True, file_path=tmp_path)
    with pytest.raises(ValueError, match="hindley_pws"):
        load_limb_sounders("2007-01-01", "SABER", line_of_sight=True, hindley_pws=True,
                           file_path=tmp_path)
    with pytest.raises(TypeError, match="line_of_sight"):
        load_limb_sounders("2007-01-01", "SABER", line_of_sight="yes",
                           file_path=tmp_path)


# real data: SABER 2007-01-01 against the spacecraft positions (skipped if absent)


def _real_or_skip():
    from test_limb_saber_orbit import _real_or_skip as real_or_skip
    real_or_skip()


def _truth(ds):
    """Bearing towards the sub-spacecraft point at the level nearest 35 km."""
    z = np.where(np.isfinite(ds.altitude.values), ds.altitude.values, np.inf)
    k = np.argmin(np.abs(z - 35.0), axis=1)
    r = np.arange(z.shape[0])
    pick = lambda name: ds[name].values[r, k]  # noqa: E731
    lat, lon, sc_lat, sc_lon = (pick(n) for n in
                                ("latitude", "longitude", "sclatitude", "sclongitude"))
    # viewing side: +1 if the tangent point is left of the spacecraft's heading
    # (heading from the next profile, where it is less than 200 s later)
    t = pick("time").astype("datetime64[us]").astype(np.int64) / 1e6
    order = np.argsort(t, kind="stable")
    i, j = order[:-1], order[1:]
    heading = np.full(t.size, np.nan)
    near = (t[j] - t[i]) < 200.0
    heading[i[near]] = _bearing(sc_lat[i], sc_lon[i], sc_lat[j], sc_lon[j])[near]
    to_tangent = _bearing(sc_lat, sc_lon, lat, lon)
    side = np.where(np.isfinite(heading),
                    np.where(_wrap180(to_tangent - heading) < 0, 1, -1), 0)
    return _bearing(lat, lon, sc_lat, sc_lon), side


@pytest.mark.parametrize("files", ["monthly", "orbit"])
def test_real_day_against_spacecraft_positions(files):
    _real_or_skip()
    # (the spacecraft positions are read from the orbit files in both cases)
    truth, truth_side = _truth(load_limb_sounders(
        "2007-01-01", "SABER", saber_files="orbit",
        additional_vars=["sclatitude", "sclongitude"], **KW))
    ds = load_limb_sounders("2007-01-01", "SABER", saber_files=files,
                            line_of_sight=True,
                            **KW)
    az = ds.line_of_sight_azimuth.values[:, 0]
    yaw = ds.yaw_mode.values[:, 0]
    assert ds.yaw_mode.dtype == np.int8
    # 2007-01-01 is south-viewing: every determined profile is -1, as the truth
    determined = yaw != 0
    assert (determined == np.isfinite(az)).all()
    assert (yaw[determined] == -1).all()
    both = determined & (truth_side != 0)
    assert both.sum() > 0.95 * az.size and (yaw[both] == truth_side[both]).all()
    assert az.size == truth.size == 1429
    ok = np.isfinite(az) & np.isfinite(truth)
    assert ok.sum() > 0.95 * az.size  # (NaN only at the ends of data segments)
    err = _wrap180(az[ok] - truth[ok])
    print(f"{files}: n {ok.sum()} of {az.size}, rms {np.sqrt(np.mean(err**2)):.3f}, "
          f"max {np.abs(err).max():.3f}")
    assert np.sqrt(np.mean(err**2)) < 0.3
    assert np.abs(err).max() < 0.6  # (so no 180-degree errors either)


@pytest.mark.parametrize("files", ["monthly", "orbit"])
def test_real_selection_does_not_change_values(files):
    _real_or_skip()
    def key(ds):  # (a profile's first time, microseconds: identifies it)
        t = ds.time.values.astype("datetime64[us]")
        return np.nanmin(np.where(np.isnat(t), np.nan, t.astype(np.int64)), axis=1)

    whole = load_limb_sounders("2007-01-01", "SABER", saber_files=files,
                               line_of_sight=True,
                               **KW)
    part = load_limb_sounders(["2007-01-01T06:00", "2007-01-01T18:30"], "SABER",
                              saber_files=files, line_of_sight=True, lat_range=(-30,
                              40),
                              **KW)
    assert 0 < part.sizes["profile"] < whole.sizes["profile"]
    where = {k: i for i, k in enumerate(key(whole))}
    index = np.array([where[k] for k in key(part)])
    a, b = part.line_of_sight_azimuth.values, whole.line_of_sight_azimuth.values[index]
    assert np.isfinite(a).sum() > 300
    np.testing.assert_array_equal(a, b)  # (exact, NaN in the same places)
    np.testing.assert_array_equal(part.yaw_mode.values,
                                  whole.yaw_mode.values[index])
