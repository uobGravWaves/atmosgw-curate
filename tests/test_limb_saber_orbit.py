"""Tests of the SABER per-orbit reader (``saber_files="orbit"``): synthetic
orbit files written here in the GATS Level 2A layout (they run in CI), and,
where the data are present, the same day as the monthly files.

Expected values are worked out by hand from the file contents. The real-data
comparison is exact (``np.array_equal``): both readers read the same float32
values from copies of the same data and apply the same time rule.
"""

import netCDF4
import numpy as np
import pytest

from atmosgw.curate.obs import load_limb_sounders

KW = {"original_z": True, "keep_outliers": True}  # (levels as in the files)
ALT = np.array([20.0, 25.0, 30.0])


def _orbit(root, start_day, orbit, version, date, ms, temp0=200.0, extra=True):
    """One orbit file, in <root>/<yyyy>/<ddd>/ of its start day (yyyyddd),
    with one event per (date, ms) pair and 3 levels; event k has ktemp
    temp0 + 10 k + level and per-event ``mode`` k % 2."""
    folder = root / str(start_day)[:4] / str(start_day)[4:]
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
        var("time", np.tile(np.array(ms, dtype=float)[:, None], (1, 3)), kind="i4")
        var("tpaltitude", np.tile(ALT, (n, 1)))
        var("tplatitude", np.full((n, 3), 10.0))
        var("tplongitude", np.full((n, 3), 20.0))
        var("pressure", np.tile([50.0, 20.0, 8.0], (n, 1)))
        var("ktemp", temp0 + 10.0 * np.arange(n)[:, None] + np.arange(3.0))
        if extra:
            var("mode", np.arange(n) % 2, ("event",), "i2")
            var("O", np.full((n, 3), 7.0))
            var("time_top", np.tile(np.array(ms, dtype=float)[:, None], (1, 3)),
                kind="i4")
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
    monthly = load_limb_sounders("2007-01-01", "SABER", dx=True)
    orbit = load_limb_sounders("2007-01-01", "SABER", saber_files="orbit", dx=True)
    assert monthly.sizes["profile"] == 1429
    for name in ("latitude", "longitude", "time", "altitude", "pressure",
                 "temperature", "temperature_flag", "pressure_flag", "dx"):
        assert _same(monthly[name].values, orbit[name].values), name  # (exact)


def test_orbit_equals_monthly_original_levels():
    _real_or_skip()
    monthly = load_limb_sounders("2007-01-01", "SABER", original_z=True)
    orbit = load_limb_sounders("2007-01-01", "SABER", saber_files="orbit",
                               original_z=True)
    assert monthly.sizes["profile"] == orbit.sizes["profile"] == 1429
    extra = 0
    for i in range(monthly.sizes["profile"]):
        alt_m, alt_o = monthly.altitude.values[i], orbit.altitude.values[i]
        in_m = np.isfinite(alt_m)
        in_o = np.isfinite(alt_o)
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
