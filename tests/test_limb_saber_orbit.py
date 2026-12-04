"""Tests of the SABER per-orbit reader (``saber_files="orbit"``): synthetic
orbit files written here in the GATS Level 2A layout (they run in CI), and,
where the data are present, the same day as the monthly files.

Expected values are worked out by hand from the file contents. The real-data
comparison is exact (``np.array_equal``): both readers read the same float32
values from copies of the same data and apply the same time rule.
"""

import os

import netCDF4
import numpy as np
import pytest

from atmosgw.curate.grid import grid_limb_sounders
from atmosgw.curate.obs import load_limb_sounders

KW = {"keep_outliers": True}
ALT = np.array([20.0, 25.0, 30.0])


def _orbit(root, start_day, orbit, version, date, ms, temp0=200.0, extra=True,
           flat=False):
    """One orbit file, in <root>/<yyyy>/<ddd>/ of its start day (yyyyddd), or in
    root itself if flat, with one event per (date, ms) pair and 3 levels (ms
    may be [events x 3]); event k has ktemp temp0 + 10 k + level and per-event
    ``mode`` k % 2."""
    folder = root if flat else root / str(start_day)[:4] / str(start_day)[4:]
    folder.mkdir(parents=True, exist_ok=True)
    n = len(date)
    path = folder / f"SABER_L2A_{start_day}_{orbit}_{version}.nc"
    with netCDF4.Dataset(path, "w") as f:
        f.createDimension("event", n)
        f.createDimension("altitude", 3)
        f.Data_Product_Version = version
        f.Orbitnumber = str(orbit)

        def var(name, value, dims=("event", "altitude"), kind="f4"):
            v = f.createVariable(name, kind, dims)
            v.missing_value = np.array(-999, dtype=kind)
            v[:] = value
        var("date", np.array(date), ("event",), "i4")
        ms = np.array(ms, dtype=float)
        ms = np.tile(ms[:, None], (1, 3)) if ms.ndim == 1 else ms
        var("time", ms, kind="i4")
        var("tpaltitude", np.tile(ALT, (n, 1)))
        var("tplatitude", np.full((n, 3), 10.0))
        var("tplongitude", np.full((n, 3), 20.0))
        var("pressure", np.tile([50.0, 20.0, 8.0], (n, 1)))
        var("ktemp", temp0 + 10.0 * np.arange(n)[:, None] + np.arange(3.0))
        if extra:
            var("mode", np.arange(n) % 2, ("event",), "i2")
            var("O", np.full((n, 3), 7.0))
            var("time_top", ms, kind="i4")
            var("lev", [1.0, 2.0, 3.0], ("altitude",))  # (one per level)
            scalar = f.createVariable("scal", "f4", ())  # (one value in all)
            scalar.assignValue(3.0)
    return path


@pytest.fixture
def orbits(tmp_path):
    """Orbit 27429 started 2006-12-31 and crosses midnight; 27430 is 2007-01-01."""
    _orbit(tmp_path, 2006365, 27429, "02.07",
           [2006365, 2006365, 2007001, 2007001],
           [86_000_000, 86_300_000, 86_430_000, 86_700_000])  # 23:53:20 ... 00:05:00
    _orbit(tmp_path, 2007001, 27430, "02.07", [2007001, 2007001],
           [3_600_000, 43_200_000], temp0=300.0)
    return tmp_path


def _times(ds):
    return ds.time.values[:, 0]


def test_day_split_and_times_past_24h(orbits):
    ds = load_limb_sounders("2007-01-01", "SABER", saber_files="orbit",
                            file_path=orbits, file_source=True, **KW)
    # the two events of 27429 dated 2007-001: time 86,430,000 ms is 00:00:30
    # of 2007-01-01 (a day subtracted), not 2007-01-02
    np.testing.assert_array_equal(
        _times(ds), np.array(["2007-01-01T00:00:30", "2007-01-01T00:05:00",
                              "2007-01-01T01:00", "2007-01-01T12:00"],
                             dtype="datetime64[us]"))
    np.testing.assert_array_equal(ds.temperature.values[:, 0],
                                  [220.0, 230.0, 300.0, 310.0])
    assert ds.source_profile.values[:, 0].tolist() == [3, 4, 1, 2]  # (1-based)
    assert ds.source_file.values[:, 0].tolist() == [1, 1, 2, 2]
    assert ds.attrs["files_read"] == ("SABER_L2A_2006365_27429_02.07.nc, "
                                      "SABER_L2A_2007001_27430_02.07.nc")
    assert ds.attrs["saber_files"] == "orbit"
    assert ds.attrs["source_versions"] == "Data_Product_Version 02.07 (2 files)"
    assert ds.attrs["files_not_found"] == ""
    np.testing.assert_array_equal(ds.altitude.values[0], ALT)
    # (the day before is not reported missing: no 2006/364 folder here)


def test_previous_day_keeps_its_own_events(orbits):
    ds = load_limb_sounders("2006-12-31", "SABER", saber_files="orbit",
                            file_path=orbits, **KW)
    np.testing.assert_array_equal(
        _times(ds), np.array(["2006-12-31T23:53:20", "2006-12-31T23:58:20"],
                             dtype="datetime64[us]"))
    assert ds.attrs["files_not_found"] == ""


def test_missing_day_is_recorded(orbits):
    with pytest.warns(UserWarning, match="not found"):
        ds = load_limb_sounders(["2007-01-01", "2007-01-02"], "SABER",
                                saber_files="orbit", file_path=orbits,
                                time_handling="generous", **KW)
    assert ds.attrs["files_not_found"] == "2007-01-02"
    assert ds.sizes["profile"] == 4


def test_newest_version_is_used_and_recorded(orbits):
    # a second version of orbit 27430 with other temperatures
    _orbit(orbits, 2007001, 27430, "02.0", [2007001, 2007001],
           [3_600_000, 43_200_000], temp0=500.0)
    _orbit(orbits, 2007001, 27430, "02.10", [2007001, 2007001],
           [3_600_000, 43_200_000], temp0=400.0)
    with pytest.warns(UserWarning, match="more than one"):
        ds = load_limb_sounders("2007-01-01", "SABER", saber_files="orbit",
                                file_path=orbits, **KW)
    # 02.10 is newer than 02.07 (integers, not text) and 02.0
    np.testing.assert_array_equal(ds.temperature.values[2:, 0], [400.0, 410.0])
    assert "SABER_L2A_2007001_27430_02.10.nc" in ds.attrs["files_read"]
    assert "27430_02.07" not in ds.attrs["files_read"]
    note = ds.attrs["multiple_matches"]
    assert note.startswith("2007-01-01: ")
    assert "-> used SABER_L2A_2007001_27430_02.10.nc" in note
    assert all(v in note for v in ("02.0.nc", "02.07.nc", "02.10.nc"))


def test_per_event_extra_is_per_profile(orbits):
    ds = load_limb_sounders("2007-01-01", "SABER", saber_files="orbit",
                            file_path=orbits, additional_vars=["mode", "O"], **KW)
    assert ds["mode"].shape == ds.temperature.shape
    # event k of its orbit has mode k % 2: 27429 events 3, 4 (k = 2, 3), then 27430
    np.testing.assert_array_equal(ds["mode"].values,
                                  np.repeat([[0.0], [1.0], [0.0], [1.0]], 3, axis=1))
    assert np.all(ds["O"].values == 7.0)


def test_top_variables_are_refused(orbits):
    with pytest.raises(ValueError, match="_top"):
        load_limb_sounders("2007-01-01", "SABER", saber_files="orbit",
                           file_path=orbits, additional_vars=["time_top"], **KW)


def test_missing_additional_var_is_refused(orbits):
    with pytest.raises(KeyError, match="Nope"):
        load_limb_sounders("2007-01-01", "SABER", saber_files="orbit",
                           file_path=orbits, additional_vars=["Nope"], **KW)


def test_option_checks(orbits):
    with pytest.raises(ValueError, match="saber_files must be one of monthly, orbit"):
        load_limb_sounders("2007-01-01", "SABER", saber_files="weekly",
                           file_path=orbits)
    with pytest.raises(ValueError, match="SABER only"):
        load_limb_sounders("2007-01-01", "HIRDLS", saber_files="orbit",
                           file_path=orbits)
    with pytest.raises(ValueError, match="hindley_pws"):
        load_limb_sounders("2007-01-01", "SABER", saber_files="orbit",
                           hindley_pws=True, file_path=orbits)
    ds = load_limb_sounders("2007-01-01", "SABER", saber_files="ORBIT",
                            file_path=orbits, **KW)  # (any case)
    assert ds.attrs["saber_files"] == "orbit"
    assert '"saber_files": "ORBIT"' in ds.attrs["options"]


def test_monthly_records_its_choice(tmp_path):
    from test_readers_synthetic import _saber_month
    folder = tmp_path / "2007"
    folder.mkdir()
    _saber_month(folder, "SABER_Temp_O3_H2O_January2007_v2.0.nc", [2007001],
                 [43_200_000])
    ds = load_limb_sounders("2007-01-01", "SABER", file_path=tmp_path, **KW)
    assert ds.attrs["saber_files"] == "monthly"


def test_per_level_and_odd_variables(orbits):
    ds = load_limb_sounders("2007-01-01", "SABER", saber_files="orbit",
                            file_path=orbits, additional_vars=["lev"], **KW)
    # (one value per level: repeated over the profiles)
    np.testing.assert_array_equal(ds["lev"].values, np.tile([1.0, 2.0, 3.0], (4, 1)))
    with pytest.raises(ValueError, match="scal"):  # (a scalar: refused)
        load_limb_sounders("2007-01-01", "SABER", saber_files="orbit",
                           file_path=orbits, additional_vars=["scal"], **KW)


def test_time_exactly_24h_and_fill_times(tmp_path):
    # (the orbit started on 31 December: 36 h is 12:00 on 1 January)
    ms = np.array([[86_400_000] * 3, [129_600_000, -999, 129_601_000]])
    _orbit(tmp_path, 2006365, 5, "02.07", [2007001, 2007001], ms, extra=False)
    ds = load_limb_sounders("2007-01-01", "SABER", saber_files="orbit",
                            file_path=tmp_path, **KW)
    np.testing.assert_array_equal(
        ds.time.values[0], np.full(3, np.datetime64("2007-01-01T00:00:00", "us")))
    row = ds.time.values[1]
    assert np.isnat(row[1]) and not np.isnat(row[[0, 2]]).any()  # (NaT only there)
    assert row[0] == np.datetime64("2007-01-01T12:00:00", "us")
    assert row[2] == np.datetime64("2007-01-01T12:00:01", "us")


def test_first_event_after_midnight_keeps_start_date(tmp_path):
    # `date` stays the start day (2007005) for the event 72 s after the previous
    # one, whose time is >= 24 h: it is 2007-01-06 00:00:09.939, returned on 6 January
    _orbit(tmp_path, 2007005, 27503, "02.07", [2007005] * 4,
           [80_000_000, 84_000_000, 86_337_818, 86_409_939], extra=False)
    day5 = load_limb_sounders("2007-01-05", "SABER", saber_files="orbit",
                              file_path=tmp_path, **KW)
    day6 = load_limb_sounders("2007-01-06", "SABER", saber_files="orbit",
                              file_path=tmp_path, **KW)
    assert day5.sizes["profile"] == 3
    assert day6.sizes["profile"] == 1
    assert abs(_times(day6)[0].astype("datetime64[ms]")
               - np.datetime64("2007-01-06T00:00:09.939")) <= np.timedelta64(1, "ms")


def test_profile_straddling_24h_has_no_jump(tmp_path):
    # levels at 86,399,000 and 86,401,000 ms: 2 s apart, both start day + time;
    # the profile (median time exactly 24 h) belongs to the next day
    _orbit(tmp_path, 2007005, 7, "02.07", [2007005, 2007005],
           [[80_000_000] * 3, [86_399_000, 86_400_000, 86_401_000]], extra=False)
    ds = load_limb_sounders("2007-01-06", "SABER", saber_files="orbit",
                            file_path=tmp_path, **KW)
    assert ds.sizes["profile"] == 1
    t = ds.time.values[0].astype("datetime64[ms]")
    assert t.tolist() == np.array(["2007-01-05T23:59:59", "2007-01-06T00:00:00",
                                   "2007-01-06T00:00:01"],
                                  dtype="datetime64[ms]").tolist()


def _three_days(root, flat=False):
    """Orbits over three days: 100 (2006365, no event dated in the range), 101
    (2007001, crosses midnight into 2007002), 102 (2007002, one event), 103
    (2007003) and 104 (2007003, every event dated 2007004: none in range)."""
    kw = {"extra": False, "flat": flat}
    _orbit(root, 2006365, 100, "02.07", [2006365], [80_000_000], **kw)
    _orbit(root, 2007001, 101, "02.07", [2007001, 2007001, 2007002],
           [3_600_000, 80_000_000, 86_500_000], **kw)
    _orbit(root, 2007002, 102, "02.07", [2007002], [40_000_000], **kw)
    _orbit(root, 2007003, 103, "02.07", [2007003, 2007003],
           [1_000_000, 2_000_000], **kw)
    _orbit(root, 2007003, 104, "02.07", [2007004], [90_000_000], **kw)


def test_three_days_split_numbering_and_caching(tmp_path, monkeypatch):
    from atmosgw.curate.obs import _limb_saber_orbit as reader
    _three_days(tmp_path)
    reads = []
    original = reader._read_orbit
    monkeypatch.setattr(reader, "_read_orbit",
                        lambda path, names: reads.append(os.path.basename(path))
                        or original(path, names))
    ds = load_limb_sounders(["2007-01-01", "2007-01-03"], "SABER",
                            saber_files="orbit", file_path=tmp_path,
                            time_handling="generous", file_source=True, **KW)
    np.testing.assert_array_equal(
        _times(ds), np.array(["2007-01-01T01:00", "2007-01-01T22:13:20",
                              "2007-01-02T00:01:40", "2007-01-02T11:06:40",
                              "2007-01-03T00:16:40", "2007-01-03T00:33:20"],
                             dtype="datetime64[us]"))
    assert ds.source_file.values[:, 0].tolist() == [1, 1, 1, 2, 3, 3]
    assert ds.source_profile.values[:, 0].tolist() == [1, 2, 3, 1, 1, 2]
    # (files that gave no event are not listed: 100, 104)
    assert ds.attrs["files_read"] == ", ".join(
        f"SABER_L2A_{d}_{o}_02.07.nc" for d, o in
        ((2007001, 101), (2007002, 102), (2007003, 103)))
    assert ds.attrs["files_not_found"] == ""
    # each file read once, though 101 serves two days
    assert sorted(reads) == sorted(
        f"SABER_L2A_{d}_{o}_02.07.nc" for d, o in
        ((2006365, 100), (2007001, 101), (2007002, 102), (2007003, 103),
         (2007003, 104)))


def test_flat_folder_equals_server_layout(tmp_path):
    _three_days(tmp_path / "server")
    _three_days(tmp_path / "flat", flat=True)
    out = {}
    for layout in ("server", "flat"):
        out[layout] = load_limb_sounders(
            ["2007-01-01", "2007-01-03"], "SABER", saber_files="orbit",
            file_path=tmp_path / layout, time_handling="generous", file_source=True,
            **KW)
    for name in ("latitude", "time", "temperature", "source_file", "source_profile"):
        assert _same(out["server"][name].values, out["flat"][name].values), name
    for key in ("files_read", "files_not_found", "multiple_matches",
                "source_versions"):
        assert out["server"].attrs[key] == out["flat"].attrs[key], key


def test_day_before_first_records_nothing(orbits):
    # two versions of an orbit of the previous day: only looked at, not recorded
    _orbit(orbits, 2006365, 27429, "02.0", [2006365], [80_000_000])
    ds = load_limb_sounders("2007-01-01", "SABER", saber_files="orbit",
                            file_path=orbits, **KW)
    assert ds.attrs["multiple_matches"] == ""
    assert "27429_02.07" in ds.attrs["files_read"]


# real data: the same day from the orbit and the monthly files (skipped if absent)


def _real_or_skip():
    from atmosgw.curate.paths import DataDirNotSetError, dataset_dir

    try:
        orbit = dataset_dir("SABER", "orbit", must_exist=False)
        raw = dataset_dir("SABER", "raw", must_exist=False)
    except DataDirNotSetError:
        pytest.skip("no data directory set")
    needed = [orbit / "2006" / "365" / "SABER_L2A_2006365_27429_02.07.nc",
              orbit / "2007" / "001" / "SABER_L2A_2007001_27444_02.07.nc",
              raw / "2007" / "SABER_Temp_O3_H2O_January2007_v2.0.nc",
              raw / "2006" / "SABER_Temp_O3_H2O_December2006_v2.0.nc"]
    if not all(p.is_file() for p in needed):
        pytest.skip("no SABER orbit placeholder files or monthly files")


def _same(a, b):
    return a.shape == b.shape and np.array_equal(
        a, b, equal_nan=a.dtype.kind == "f")


def test_orbit_equals_monthly_default_levels():
    _real_or_skip()
    monthly = grid_limb_sounders(load_limb_sounders("2007-01-01", "SABER"), dx=True)
    orbit = grid_limb_sounders(
        load_limb_sounders("2007-01-01", "SABER", saber_files="orbit"), dx=True)
    assert monthly.sizes["profile"] == 1429
    for name in ("latitude", "longitude", "time", "altitude", "pressure",
                 "temperature", "temperature_flag", "pressure_flag", "dx"):
        assert _same(monthly[name].values, orbit[name].values), name  # (exact)


@pytest.mark.parametrize("time_range,options,n_profiles", [
    # (the box is on native positions: 4 and 1 more profiles near its edges than
    # on the old height-scale positions, which gave 672 and 345)
    ("2007-01-01", {"lat_range": (-30, 40)}, 676),
    (["2007-01-01T06:00", "2007-01-01T18:30"], {"lat_range": (-30, 40)}, 346),
    (["2007-01-01", "2007-01-01T12:00"], {"time_handling": "strict"}, 714),
    (["2007-01-01", "2007-01-01T12:00"], {"time_handling": "generous"}, 1429),
    (["2007-01-01", "2007-01-01T12:00"], {"time_handling": "fuzzy"}, 714),
])
def test_orbit_equals_monthly_selections(time_range, options, n_profiles):
    _real_or_skip()
    monthly = grid_limb_sounders(load_limb_sounders(time_range, "SABER", **options))
    orbit = grid_limb_sounders(
        load_limb_sounders(time_range, "SABER", saber_files="orbit", **options))
    assert monthly.sizes["profile"] == orbit.sizes["profile"] == n_profiles
    for name in ("latitude", "longitude", "time", "altitude", "pressure",
                 "temperature", "temperature_flag"):
        assert _same(monthly[name].values, orbit[name].values), name  # (exact)


def test_orbit_equals_monthly_native_levels():
    _real_or_skip()
    monthly = load_limb_sounders("2007-01-01", "SABER")
    orbit = load_limb_sounders("2007-01-01", "SABER", saber_files="orbit")
    assert monthly.sizes["profile"] == orbit.sizes["profile"] == 1429
    extra = 0
    for i in range(monthly.sizes["profile"]):
        alt_m, alt_o = monthly.altitude.values[i], orbit.altitude.values[i]
        # (altitude is kept at removed points, whose time is NaT: leave them out)
        in_m = np.isfinite(alt_m) & ~np.isnat(monthly.time.values[i])
        in_o = np.isfinite(alt_o) & ~np.isnat(orbit.time.values[i])
        position = {a: j for j, a in enumerate(alt_o[in_o])}
        shared = np.array([position.get(a, -1) for a in alt_m[in_m]])
        assert np.all(shared >= 0)  # (every monthly level is in the orbit file)
        for name in ("latitude", "longitude", "time", "pressure", "temperature"):
            value_m = monthly[name].values[i][in_m]
            value_o = orbit[name].values[i][in_o][shared]
            assert _same(value_m, value_o), (name, i)  # (exact)
        # the levels only the orbit files have (155-158 km) hold no temperature
        only_o = np.ones(in_o.sum(), dtype=bool)
        only_o[shared] = False
        extra += int(only_o.sum())
        assert not np.isfinite(orbit.temperature.values[i][in_o][only_o]).any()
    assert extra > 0
