"""Known-answer tests of the SABER, HIRDLS, MIPAS and SOFIE readers and the
AIRS daily-file layout, on small files written here in each product's layout,
so that they run in CI (the real-data tests run only where the data are).

Each test checks what a reader could get wrong without failing: the time
epoch and units, the position convention (longitude wrap, the HIRDLS
along-track shift and its sign), height and pressure units, and which events
belong to the day. Expected values are worked out by hand from the file
contents, not with the package's own functions (except height_to_pressure,
to write a plausible pressure).
"""

import h5py
import netCDF4
import numpy as np
import pytest
from test_nadir_known import seconds, write_granule

from atmosgw.curate.atmosphere import height_to_pressure
from atmosgw.curate.data import states, validate
from atmosgw.curate.grid import grid_nadir_sounders
from atmosgw.curate.obs import load_limb_sounders, load_nadir_sounders

KM_PER_DEG = 6371.0 * np.pi / 180  # (the package's sphere)


def _times(ds):
    return ds.time.values[:, 0]


# ------------------------------------------------------------------ SABER


def _saber(tmp_path):
    """January 2007 file, 3 events x 5 levels (GATS Level 2A layout)."""
    folder = tmp_path / "2007"
    folder.mkdir()
    alt = np.array([20.0, 25.0, 30.0, 35.0, 40.0])
    date = np.array([2007001, 2007002, 2007002], dtype=np.int32)
    # ms since midnight: 13:53:20, 01:00, 12:00
    ms = np.array([50_000_000, 3_600_000, 43_200_000], dtype=float)
    path = folder / "SABER_Temp_O3_H2O_January2007_v2.0.nc"
    with netCDF4.Dataset(path, "w") as f:
        f.createDimension("event", 3)
        f.createDimension("altitude", 5)
        f.Data_Product_Version = "02.07"

        def var(name, value, dims=("event", "altitude"), kind="f4"):
            v = f.createVariable(name, kind, dims)
            v.missing_value = np.array(-999, dtype=kind)
            v[:] = value
        var("date", date, ("event",), "i4")
        var("orbit", np.array([1, 2, 3]), ("event",), "i4")
        var("time", np.tile(ms[:, None], (1, 5)), kind="i4")
        tpalt = np.tile(alt, (3, 1))
        tpalt[2, 4] = 2000.0  # (a bad height: above 1000 km becomes NaN)
        var("tpaltitude", tpalt)
        var("tplatitude", np.full((3, 5), 10.0))
        var("tplongitude", np.tile(np.array([[10.0], [20.0], [200.0]]), (1, 5)))
        var("pressure", np.tile(height_to_pressure(alt), (3, 1)))
        var("ktemp", 200.0 + np.arange(15.0).reshape(3, 5))
    return alt


def test_saber_events_times_positions(tmp_path):
    alt = _saber(tmp_path)
    ds = load_limb_sounders("2007-01-02", "SABER", file_path=tmp_path,
                            keep_outliers=True, file_source=True)
    # events 2 and 3 are dated 2 January: 01:00 and 12:00 (date + ms since midnight)
    assert ds.source_profile.values[:, 0].tolist() == [2, 3]
    np.testing.assert_array_equal(
        _times(ds), np.array(["2007-01-02T01:00", "2007-01-02T12:00"],
                             dtype="datetime64[us]"))
    np.testing.assert_array_equal(ds.longitude.values[:, 0], [20.0, -160.0])  # (0-360)
    np.testing.assert_array_equal(ds.altitude.values[0], alt)
    assert np.isnan(ds.altitude.values[1, 4])  # (2000 km)
    np.testing.assert_array_equal(ds.temperature.values[0], 205.0 + np.arange(5.0))
    np.testing.assert_allclose(ds.pressure.values[0], height_to_pressure(alt),
                               rtol=1e-6)  # (float32 in the file)
    assert ds.attrs["source_versions"] == "Data_Product_Version 02.07 (1 file)"


def _saber_month(folder, name, date, ms, orbit=None):
    """Monthly file with one event per (date, ms) pair, 2 levels (ms may be
    [events x 2]); ``orbit`` per event, by default one orbit per event."""
    n = len(date)
    orbit = np.arange(1, n + 1) if orbit is None else np.array(orbit)
    ms = np.array(ms, dtype=float)
    ms = np.tile(ms[:, None], (1, 2)) if ms.ndim == 1 else ms
    with netCDF4.Dataset(folder / name, "w") as f:
        f.createDimension("event", n)
        f.createDimension("altitude", 2)
        f.Data_Product_Version = "02.07"

        def var(vname, value, dims=("event", "altitude"), kind="f4"):
            v = f.createVariable(vname, kind, dims)
            v.missing_value = np.array(-999, dtype=kind)
            v[:] = value
        var("date", np.array(date), ("event",), "i4")
        var("orbit", orbit, ("event",), "i4")
        var("time", ms, kind="i4")
        var("tpaltitude", np.tile([20.0, 25.0], (n, 1)))
        var("tplatitude", np.full((n, 2), 10.0))
        var("tplongitude", np.full((n, 2), 10.0))
        var("pressure", np.tile(height_to_pressure(np.array([20.0, 25.0])), (n, 1)))
        var("ktemp", np.full((n, 2), 210.0))


def test_saber_time_past_24h_is_next_day(tmp_path):
    # `time` counts from midnight of the orbit's start day; `date` is the event's own
    folder = tmp_path / "2007"
    folder.mkdir()
    # 2007-01-01, 30 s past 24 h: 00:00:30 (not 2 January); 12:00 as usual
    _saber_month(folder, "SABER_Temp_O3_H2O_January2007_v2.0.nc",
                 [2007001, 2007001], [86_430_000, 43_200_000])
    # 2006-12-31 at 86,000 s: 23:53:20, as before
    _saber_month(folder, "SABER_Temp_O3_H2O_December2006_v2.0.nc",
                 [2006365], [86_000_000])
    kw = {"file_path": tmp_path, "keep_outliers": True}
    ds = load_limb_sounders("2007-01-01", "SABER", **kw)
    np.testing.assert_array_equal(
        np.sort(_times(ds)), np.array(["2007-01-01T00:00:30", "2007-01-01T12:00"],
                                      dtype="datetime64[us]"))
    ds = load_limb_sounders("2006-12-31", "SABER", **kw)
    np.testing.assert_array_equal(
        _times(ds), np.array(["2006-12-31T23:53:20"], dtype="datetime64[us]"))


def _saber_days(tmp_path, date, ms, orbit, days):
    """Times (datetime64[ms], [profile x level]) loaded for each day of a
    January 2007 file; returns {day: array}."""
    folder = tmp_path / "2007"
    folder.mkdir()
    _saber_month(folder, "SABER_Temp_O3_H2O_January2007_v2.0.nc", date, ms, orbit)
    out = {}
    for day in days:
        ds = load_limb_sounders(day, "SABER", file_path=tmp_path, keep_outliers=True)
        out[day] = ds.time.values.astype("datetime64[ms]")
    return out


def test_saber_first_event_after_midnight_keeps_start_date(tmp_path):
    # orbit 27503 (Jan 2007 events 7002, 7003): `date` stays 2007005 for the
    # event 72 s after the previous one, whose time is already >= 24 h; it is
    # 2007-01-06 00:00:09.939 and belongs to 6 January, not 5 January
    out = _saber_days(tmp_path, [2007005] * 4,
                      [80_000_000, 84_000_000, 86_337_818, 86_409_939],
                      [27503] * 4, ["2007-01-05", "2007-01-06"])
    np.testing.assert_array_equal(
        out["2007-01-05"][:, 0],
        np.array(["2007-01-05T22:13:20", "2007-01-05T23:20:00",
                  "2007-01-05T23:58:57.818"], dtype="datetime64[ms]"))
    assert out["2007-01-06"].shape == (1, 2)
    assert abs(out["2007-01-06"][0, 0] - np.datetime64("2007-01-06T00:00:09.939")
               ) <= np.timedelta64(1, "ms")


def test_saber_profile_straddling_24h_has_no_jump(tmp_path):
    # levels at 86,399,000 and 86,401,000 ms: 2 s apart, both on start day + time;
    # the profile (median time 24 h) belongs to the next day
    out = _saber_days(tmp_path, [2007005] * 3,
                      [[80_000_000] * 2, [85_000_000] * 2, [86_399_000, 86_401_000]],
                      [7, 7, 7], ["2007-01-05", "2007-01-06"])
    assert out["2007-01-05"].shape[0] == 2
    row = out["2007-01-06"][0]
    assert row[1] - row[0] == np.timedelta64(2000, "ms")
    assert row[0] == np.datetime64("2007-01-05T23:59:59")


def test_saber_start_day_tie_takes_smaller(tmp_path):
    # one event dated 5 January at 22:13:20, one at 86.5e6 ms also dated 5 January
    # (late): votes 2007005 and 2007004 tie, so S = 2007004 (MATLAB mode)
    out = _saber_days(tmp_path, [2007005, 2007005], [80_000_000, 86_500_000],
                      [9, 9], ["2007-01-04", "2007-01-05"])
    assert out["2007-01-04"][0, 0] == np.datetime64("2007-01-04T22:13:20")
    assert out["2007-01-05"][0, 0] == np.datetime64("2007-01-05T00:01:40")


def test_saber_orbit_piece_at_month_start(tmp_path):
    # the file holds only the late part of an orbit that started on 31 December:
    # dates are 2007001 (start + 1), all times >= 24 h; another orbit is ordinary
    out = _saber_days(tmp_path, [2007001, 2007001, 2007001],
                      [86_430_000, 86_700_000, 43_200_000], [5, 5, 6],
                      ["2007-01-01"])
    np.testing.assert_array_equal(
        out["2007-01-01"][:, 0],
        np.array(["2007-01-01T00:00:30", "2007-01-01T00:05:00", "2007-01-01T12:00"],
                 dtype="datetime64[ms]"))


def _saber_two_months(tmp_path):
    """December 2006 and January 2007 files; the December file ends with the first
    profile after midnight of an orbit that started on 31 December (date kept)."""
    folder = tmp_path / "2007"
    folder.mkdir()
    _saber_month(folder, "SABER_Temp_O3_H2O_December2006_v2.0.nc",
                 [2006365] * 4, [43_200_000, 80_000_000, 86_000_000, 86_430_000],
                 [1, 2, 2, 2])
    _saber_month(folder, "SABER_Temp_O3_H2O_January2007_v2.0.nc",
                 [2007001, 2007001], [43_200_000, 50_000_000], [3, 4])
    return {"file_path": tmp_path, "keep_outliers": True, "file_source": True}


def test_saber_event_in_previous_month_file_is_returned_once(tmp_path):
    kw = _saber_two_months(tmp_path)
    ds = load_limb_sounders("2007-01-01", "SABER", **kw)  # (the 1 January events)
    np.testing.assert_array_equal(
        _times(ds), np.array(["2007-01-01T00:00:30", "2007-01-01T12:00",
                              "2007-01-01T13:53:20"], dtype="datetime64[us]"))
    assert ds.source_file.values[:, 0].tolist() == [1, 2, 2]  # (December file first)
    assert ds.source_profile.values[:, 0].tolist() == [4, 1, 2]
    ds = load_limb_sounders("2006-12-31", "SABER", **kw)  # (the other three)
    assert ds.sizes["profile"] == 3
    assert ds.source_profile.values[:, 0].tolist() == [1, 2, 3]
    ds = load_limb_sounders(["2006-12-31T00:00", "2007-01-01T23:59:59"], "SABER",
                            time_handling="strict", **kw)
    assert ds.sizes["profile"] == 6  # (each event once)
    assert np.unique(_times(ds)).size == 6
    assert sorted(ds.source_file.values[:, 0].tolist()) == [1, 1, 1, 1, 2, 2]


def test_saber_event_in_previous_month_file_without_its_own_month(tmp_path):
    # 1 January's first event is in the December file: returned although the January
    # file is missing, which is still reported
    kw = _saber_two_months(tmp_path)
    (tmp_path / "2007" / "SABER_Temp_O3_H2O_January2007_v2.0.nc").unlink()
    with pytest.warns(UserWarning, match="January2007"):
        ds = load_limb_sounders("2007-01-01", "SABER", **kw)
    np.testing.assert_array_equal(
        _times(ds), np.array(["2007-01-01T00:00:30"], dtype="datetime64[us]"))
    assert ds.attrs["files_not_found"] == "January2007"


def test_real_saber_event_dated_30_november_belongs_to_1_december():
    # November 2007 file, event 41354 (0-based; orbit 32383, date 30 Nov, 86,408,909 ms)
    from atmosgw.curate.paths import DataDirNotSetError, dataset_dir
    try:
        raw = dataset_dir("SABER", "raw", must_exist=False)
    except DataDirNotSetError:
        pytest.skip("no data directory set")
    if not all((raw / "2007" / f"SABER_Temp_O3_H2O_{m}2007_v2.0.nc").is_file()
               for m in ("November", "December")):
        pytest.skip("no SABER monthly files for November and December 2007")
    kw = {"keep_outliers": True, "file_source": True}
    day = load_limb_sounders("2007-12-01", "SABER", **kw)
    assert day.sizes["profile"] == 1428  # (1427 from the December file, and this one)
    assert day.source_file.values[0, 0] == 1
    assert day.source_profile.values[0, 0] == 41355
    assert abs(_times(day)[0] - np.datetime64("2007-12-01T00:00:08.909")
               ) <= np.timedelta64(1, "ms")
    both = load_limb_sounders(["2007-11-30T00:00", "2007-12-01T23:59:59"], "SABER",
                              time_handling="strict", **kw)
    mine = (both.source_file.values[:, 0] == 1) & (both.source_profile.values[:, 0]
                                                    == 41355)
    assert mine.sum() == 1 and np.unique(_times(both)).size == both.sizes["profile"]


def test_saber_nan_orbits_are_separate_groups():
    from atmosgw.curate.obs._limb_saber import start_days
    # two events with no orbit, dated 5 January: one late (time >= 24 h, start
    # 4 January), one not (start 5 January); as one group the tie would give 4 for both
    start = start_days(np.array([np.nan, np.nan, 7.0]), np.array([5.0, 5.0, 5.0]),
                       np.array([[86_500_000.0] * 2, [80_000_000.0] * 2,
                                 [80_000_000.0] * 2]))
    np.testing.assert_array_equal(start, [4.0, 5.0, 5.0])


# ----------------------------------------------------------------- HIRDLS


def _hirdls(tmp_path, scan_up=(1, 0, 1), precision=1.0):
    """3 profiles going north along 0 E, 5 levels (HDF-EOS5 layout)."""
    folder = tmp_path / "2007"
    folder.mkdir(exist_ok=True)
    path = folder / "HIRDLS-Aura_L2_v07-00-20-c01_2007d001.he5"
    alt_km = np.array([20.0, 25.0, 30.0, 35.0, 40.0])
    tai = (np.datetime64("2007-01-01T06:00") - np.datetime64("1993-01-01")) \
        / np.timedelta64(1, "s") + np.array([0.0, 60.0, 120.0])
    with h5py.File(path, "w") as f:
        geo = "HDFEOS/SWATHS/HIRDLS/Geolocation Fields"
        dat = "HDFEOS/SWATHS/HIRDLS/Data Fields"
        f[f"{geo}/Latitude"] = np.array([0.0, 1.0, 2.0], np.float32)
        f[f"{geo}/Longitude"] = np.zeros(3, np.float32)
        f[f"{geo}/Altitude"] = np.tile(alt_km * 1000, (3, 1)).astype(np.float32)
        f[f"{geo}/Pressure"] = height_to_pressure(alt_km).astype(np.float32)
        f[f"{geo}/Time"] = tai
        f[f"{geo}/ScanUpFlag"] = np.array(scan_up, np.float32)
        f[f"{dat}/Temperature"] = (220.0 + np.arange(15.0).reshape(3, 5)).astype(
            np.float32)
        prec = np.full((3, 5), precision, np.float32)
        prec[0, 0] = -1.0  # (mostly a priori)
        f[f"{dat}/TemperaturePrecision"] = prec
    return alt_km


def test_hirdls_time_heights_and_geolocation_shift(tmp_path):
    alt = _hirdls(tmp_path)
    ds = load_limb_sounders("2007-01-01", "HIRDLS", file_path=tmp_path)
    np.testing.assert_array_equal(
        _times(ds), np.array(["2007-01-01T06:00", "2007-01-01T06:01",
                              "2007-01-01T06:02"], dtype="datetime64[us]"))
    np.testing.assert_array_equal(ds.altitude.values[0], alt)  # (m -> km)
    # each point moved 0.6 km per km from 30 km along the track (north here):
    # forwards for up-scans, backwards for down-scans [C-R2]
    shift = 0.6 * (alt - 30) / KM_PER_DEG
    sign = np.array([1, -1, 1])[:, None]
    expected = np.array([0.0, 1.0, 2.0])[:, None] + sign * shift
    np.testing.assert_allclose(ds.latitude.values, expected, atol=1e-9)
    np.testing.assert_allclose(ds.longitude.values, 0.0, atol=1e-9)
    # negative precision: kept, marked a_priori_dominated (Q17)
    flag = ds.temperature_flag.values
    assert states.has_state(flag[0, 0], "a_priori_dominated")
    assert ds.temperature[0, 0] == 220
    assert not states.has_state(flag, "a_priori_dominated")[0, 1:].any()
    validate(ds, "profile")


# ------------------------------------------------------------------ MIPAS


def test_mipas_time_from_hours_and_values(tmp_path):
    folder = tmp_path / "2007"
    folder.mkdir()
    with netCDF4.Dataset(folder / "mipas_envisat_20070102_nom_oxf_v1.40.nc", "w") as f:
        f.createDimension("profiles", 2)
        f.createDimension("levels", 4)
        f.history = "L2 processing version 1.40"
        for name, value in (("TEM", 220.0 + np.arange(8.0).reshape(2, 4)),
                            ("PRE", np.tile(height_to_pressure([20, 30, 40, 50]),
                                            (2, 1))),
                            ("hgt", np.tile([20.0, 30.0, 40.0, 50.0], (2, 1)))):
            v = f.createVariable(name, "f4", ("profiles", "levels"), fill_value=-999.0)
            v[:] = value
        for name, value in (("latitude", [-45.0, 60.0]), ("longitude", [170.0, -30.0]),
                            ("time", [0.5, 23.25])):  # hours since the file's day
            f.createVariable(name, "f4", ("profiles",))[:] = value
        f["TEM"][1, 3] = -999.0  # (a fill value)
    ds = load_limb_sounders("2007-01-02", "MIPAS", file_path=tmp_path)
    np.testing.assert_array_equal(
        _times(ds), np.array(["2007-01-02T00:30", "2007-01-02T23:15"],
                             dtype="datetime64[us]"))
    np.testing.assert_array_equal(ds.latitude.values[:, 0], [-45.0, 60.0])
    np.testing.assert_array_equal(ds.altitude.values[1], [20.0, 30.0, 40.0, 50.0])
    assert np.isnan(ds.temperature.values[1, 3])
    assert states.has_state(ds.temperature_flag.values[1, 3], "no_observation")
    assert ds.attrs["source_versions"] == "L2 processing version 1.40 (1 file)"


def _mipas_file(folder, date, hours, lat, temp_offset=0.0):
    """A synthetic Oxford MIPAS day file: profiles at hours (file order), 4
    levels; temperature 220 + latitude / 10 + offset."""
    folder.mkdir(exist_ok=True)
    n = len(hours)
    with netCDF4.Dataset(folder / f"mipas_envisat_{date}_nom_oxf_v1.40.nc", "w") as f:
        f.createDimension("profiles", n)
        f.createDimension("levels", 4)
        tem = 220.0 + np.asarray(lat, float)[:, None] / 10 + temp_offset + np.zeros(4)
        for name, value in (("TEM", tem),
                            ("PRE", np.tile(height_to_pressure([20, 30, 40, 50]),
                                            (n, 1))),
                            ("hgt", np.tile([20.0, 30.0, 40.0, 50.0], (n, 1)))):
            f.createVariable(name, "f4", ("profiles", "levels"),
                             fill_value=-999.0)[:] = value
        for name, value in (("latitude", lat), ("longitude", np.zeros(n)),
                            ("time", hours)):
            f.createVariable(name, "f4", ("profiles",))[:] = value


def test_mipas_profiles_after_midnight_are_on_the_next_day(tmp_path):
    # the file of 2007-01-02 ends with its last orbit's profiles after midnight,
    # stored as 0.1 and 0.3 h after a wrap (as the real files): they belong to
    # 2007-01-03, whose own file starts later
    folder = tmp_path / "2007"
    _mipas_file(folder, "20070102", [0.5, 12.0, 23.9, 0.1, 0.3],
                [-10.0, 0.0, 10.0, 20.0, 30.0])
    _mipas_file(folder, "20070103", [1.0, 13.0], [40.0, 50.0])
    day2 = load_limb_sounders("2007-01-02", "MIPAS", file_path=tmp_path)
    np.testing.assert_array_equal(day2.latitude.values[:, 0], [-10.0, 0.0, 10.0])
    day3 = load_limb_sounders("2007-01-03", "MIPAS", file_path=tmp_path)
    np.testing.assert_array_equal(day3.latitude.values[:, 0], [20.0, 30.0, 40.0, 50.0])
    np.testing.assert_allclose(  # (float32 hours: within a second)
        (_times(day3) - np.datetime64("2007-01-03", "us")) / np.timedelta64(1, "h"),
        [0.1, 0.3, 1.0, 13.0], rtol=0, atol=1 / 3600)
    # (the day before the start is read, but only requested days missing count)
    assert "2007-01-01" not in str(day2.attrs)
    # both days together: each profile once, in time order
    both = load_limb_sounders(("2007-01-02", "2007-01-03T23:59"), "MIPAS",
                              file_path=tmp_path)
    np.testing.assert_array_equal(both.latitude.values[:, 0],
                                  [-10.0, 0.0, 10.0, 20.0, 30.0, 40.0, 50.0])
    # a file without a wrap is unchanged
    day3_only = load_limb_sounders("2007-01-03T12:00", "MIPAS", file_path=tmp_path)
    assert 50.0 in day3_only.latitude.values[:, 0]


def test_mipas_exact_repeats_dropped(tmp_path):
    # as 2003-01-15: copies beside their originals (same time, position and
    # temperature; the files' other variables may differ); a profile with the
    # same time and position but another temperature is kept
    folder = tmp_path / "2003"
    _mipas_file(folder, "20030115", [1.0, 2.0, 2.0, 3.0, 3.0, 4.0],
                [10.0, 20.0, 20.0, 30.0, 30.0, 40.0])
    with netCDF4.Dataset(next(folder.glob("*.nc")), "a") as f:
        f["TEM"][4, :] = 250.0
    ds = load_limb_sounders("2003-01-15", "MIPAS", file_path=tmp_path,
                            file_source=True)
    np.testing.assert_array_equal(ds.latitude.values[:, 0],
                                  [10.0, 20.0, 30.0, 30.0, 40.0])
    np.testing.assert_array_equal(ds.temperature.values[2:4, 0], [223.0, 250.0])
    # rows in the file (1-based) still name the copies kept
    np.testing.assert_array_equal(ds.source_profile.values[:, 0], [1, 2, 4, 5, 6])


# ------------------------------------------------------------------ SOFIE


def test_sofie_time_from_hours_and_endorsed_heights(tmp_path):
    folder = tmp_path / "2007"
    folder.mkdir()
    alt = np.array([90.0, 50.0, 20.0, 10.0])  # (the files' order: top down)
    with netCDF4.Dataset(folder / "SOFIE_Level2_2007152_01.3.nc", "w") as f:
        f.createDimension("event", 2)
        f.createDimension("altitude", 4)
        f.DP_Version = "01.3"
        temp = np.tile([180.0, 260.0, 220.0, 230.0], (2, 1))
        for name, value in (("Temperature", temp),
                            ("Pressure", np.tile(height_to_pressure(alt), (2, 1)))):
            v = f.createVariable(name, "f4", ("event", "altitude"))
            v.missing_value = np.float32(-1e24)
            v[:] = value
        f.createVariable("Altitude", "f4", ("altitude",))[:] = alt
        f.createVariable("Latitude_83km", "f4", ("event",))[:] = [70.0, -70.0]
        f.createVariable("Longitude_83km", "f4", ("event",))[:] = [10.0, 190.0]
        v = f.createVariable("Time_UT", "f4", ("event",))  # hours, though "msec"
        v.units = "msec"
        v[:] = [6.5, 18.0]
        f.createVariable("Date", "f8", ("event",))[:] = [2007152, 2007152]  # yyyyddd
    ds = load_limb_sounders("2007-06-01", "SOFIE", file_path=tmp_path,
                            keep_outliers=True)
    np.testing.assert_array_equal(
        _times(ds), np.array(["2007-06-01T06:30", "2007-06-01T18:00"],
                             dtype="datetime64[us]"))
    np.testing.assert_array_equal(ds.longitude.values[:, 0], [10.0, -170.0])
    np.testing.assert_array_equal(ds.altitude.values[0], alt)
    # outside the endorsed 15-88 km: instrument_flag (Q17)
    bad = states.has_state(ds.temperature_flag.values[0], "instrument_flag")
    np.testing.assert_array_equal(bad, [True, False, False, True])


def test_sofie_day_from_date_field_and_found_from_the_previous_file(tmp_path):
    # Q22: the last event of the file named for 2007-06-01 (2007152) is dated
    # 2007153, so is on 06-02 (00:15); a request for 06-02 finds it there,
    # and a request for 06-01 does not return it
    folder = tmp_path / "2007"
    folder.mkdir()
    with netCDF4.Dataset(folder / "SOFIE_Level2_2007152_01.3.nc", "w") as f:
        f.createDimension("event", 2)
        f.createDimension("altitude", 3)
        for name in ("Temperature", "Pressure"):
            var = f.createVariable(name, "f4", ("event", "altitude"))
            var[:] = np.full((2, 3), 200.0)
        f.createVariable("Altitude", "f4", ("altitude",))[:] = [60.0, 50.0, 40.0]
        f.createVariable("Latitude_83km", "f4", ("event",))[:] = [70.0, -70.0]
        f.createVariable("Longitude_83km", "f4", ("event",))[:] = [10.0, 20.0]
        f.createVariable("Time_UT", "f4", ("event",))[:] = [6.5, 0.25]
        f.createVariable("Date", "f8", ("event",))[:] = [2007152, 2007153]
    kwargs = {"file_path": tmp_path, "keep_outliers": True}
    first = load_limb_sounders("2007-06-01", "SOFIE", **kwargs)
    second = load_limb_sounders("2007-06-02", "SOFIE", **kwargs)
    np.testing.assert_array_equal(
        _times(first), np.array(["2007-06-01T06:30"], dtype="datetime64[us]"))
    np.testing.assert_array_equal(
        _times(second), np.array(["2007-06-02T00:15"], dtype="datetime64[us]"))


# -------------------------------------------------------- AIRS daily files


def test_airs_daily_file_equals_granule_files(tmp_path):
    # the same three granules as granule files and as one daily file (the
    # group's layout: dimension "time" over granules) give the same swath
    granules = tmp_path / "granules"
    daily = tmp_path / "daily"
    for g in (1, 2, 3):
        write_granule(granules, g, seconds(g))
    arrays = {}
    for g in (1, 2, 3):
        name_g = granules / "2007" / "001" / f"airs_2007_001_{g:03d}.nc"
        with netCDF4.Dataset(name_g) as f:
            for name in ("l1_lat", "l1_lon", "l1_time", "ret_temp", "ret_z"):
                arrays.setdefault(name, []).append(np.asarray(f[name][:]))
    (daily / "2007").mkdir(parents=True)
    with netCDF4.Dataset(daily / "2007" / "airs_2007d001.nc", "w") as f:
        f.createDimension("time", 3)
        f.createDimension("ALONG", 135)
        f.createDimension("ACROSS", 90)
        f.createDimension("ALTITUDE", 27)
        for name in ("l1_lat", "l1_lon", "l1_time"):
            f.createVariable(name, "f8", ("time", "ALONG", "ACROSS"))[:] = np.stack(
                arrays[name])
        dims = ("time", "ALONG", "ACROSS", "ALTITUDE")
        f.createVariable("ret_temp", "f4", dims)[:] = (
            np.stack(arrays["ret_temp"]))
        f.createVariable("ret_z", "f4", ("ALTITUDE",))[:] = arrays["ret_z"][0]
    request = [("2007-01-01", g) for g in (1, 2, 3)]
    a = grid_nadir_sounders(load_nadir_sounders(
        None, "AIRS", granules=request, file_path=granules))
    b = grid_nadir_sounders(load_nadir_sounders(
        None, "AIRS", granules=request, file_path=daily))
    for name in ("temperature", "latitude", "longitude", "time", "granule",
                 "distance_along"):
        np.testing.assert_array_equal(a[name].values, b[name].values, err_msg=name)
    assert a.attrs["data"] == "raw" and b.attrs["data"] == "preprocessed"
    assert b.attrs["files_read"] == "airs_2007d001.nc"


@pytest.mark.parametrize("granule", [2, 3])
def test_airs_daily_file_granule_rows(tmp_path, granule):
    # granule g is row g - 1 of the daily file (a 0- or 1-based slip gives
    # the neighbour's times)
    granules, daily = tmp_path / "granules", tmp_path / "daily"
    for g in (1, 2, 3):
        write_granule(granules, g, seconds(g))
    (daily / "2007").mkdir(parents=True)
    with netCDF4.Dataset(daily / "2007" / "airs_2007d001.nc", "w") as f:
        f.createDimension("time", 3)
        f.createDimension("ALONG", 135)
        f.createDimension("ACROSS", 90)
        f.createDimension("ALTITUDE", 27)
        stacks = {}
        for g in (1, 2, 3):
            with netCDF4.Dataset(granules / "2007" / "001" /
                                 f"airs_2007_001_{g:03d}.nc") as src:
                for name in ("l1_lat", "l1_lon", "l1_time", "ret_temp"):
                    stacks.setdefault(name, []).append(np.asarray(src[name][:]))
                z = np.asarray(src["ret_z"][:])
        for name in ("l1_lat", "l1_lon", "l1_time"):
            f.createVariable(name, "f8", ("time", "ALONG", "ACROSS"))[:] = np.stack(
                stacks[name])
        dims = ("time", "ALONG", "ACROSS", "ALTITUDE")
        f.createVariable("ret_temp", "f4", dims)[:] = (
            np.stack(stacks["ret_temp"]))
        f.createVariable("ret_z", "f4", ("ALTITUDE",))[:] = z
    ds = load_nadir_sounders(None, "AIRS", granules=[("2007-01-01", granule)],
                             file_path=daily)
    first = np.datetime64("2000-01-01", "us") + np.timedelta64(
        int(round(seconds(granule) * 1e6)), "us")
    assert abs(ds.time.values[0, 0] - first) < np.timedelta64(1, "ms")
