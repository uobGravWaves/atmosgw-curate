"""ACE and GNSS: pressure units, and the GNSS netCDF writer and reader
(scripts/make_gnss_ro.py; obs/_limb_ace_gnss.py).

Synthetic: an ACE file in the provider's layout (pressure in Pa); a GNSS day
written by the writer and read by the loader. Known answers: the conversion
factors, which copy of a repeated occultation is kept, angles interpolated
across the dateline and 0/360.

Real data (skipped if absent; a skip is not a pass): pressure within a factor
of 3 of the U.S. Standard Atmosphere at 12-40 km for every limb instrument,
which fails for a unit error of 100 (Pa) or 1013 (atm).
"""

import datetime
import os
import warnings

import netCDF4
import numpy as np
import pytest

from atmosgw.curate.atmosphere import height_to_pressure
from atmosgw.curate.data import validate
from atmosgw.curate.matlab_time import datenum
from atmosgw.curate.obs import load_limb_sounders
from atmosgw.curate.paths import DataDirNotSetError, dataset_dir

D1 = "2007-01-01"
T0 = datenum(2007, 1, 1)


def _writer():
    """scripts/make_gnss_ro.py as a module."""
    import importlib.util
    path = os.path.join(os.path.dirname(__file__), "..", "scripts", "make_gnss_ro.py")
    spec = importlib.util.spec_from_file_location("make_gnss_ro", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_gnss_netcdf_writer_and_reader(tmp_path):
    # three copies of one occultation (finest kept) and one other; written by
    # the writer, read by the loader: hPa as written, datenum times, one copy
    writer = _writer()
    n, k = 4, writer.OUT_Z.size
    temp = np.full((n, k), 230.0)
    temp[:, 150:] = np.nan  # (data to 30 km)
    temp[1, :] += 1.0
    pres = np.tile(height_to_pressure(writer.OUT_Z[None, :]), (n, 1))
    t1 = datenum(2007, 1, 1, 1, 10) - datenum(1970, 1, 1)
    p = {"Temp": temp, "Pres": pres, "Bend_ang": np.full((n, k), np.nan),
         "Lat": np.full((n, k), 10.0), "Lon": np.full((n, k), 179.0),
         "Azim": np.full((n, k), 359.0),
         "PTRes": np.array([[0.5], [0.1], [1.2], [0.1]]) * np.ones((n, k)),
         "time": np.array([t1, t1 + 2 / 1440, t1 + 1 / 1440, t1 + 1 / 24]),
         "ref_lat": np.full(n, 10.0), "ref_lon": np.full(n, 179.0),
         "position_from_ref": np.array([0, 0, 0, 1], dtype=np.int8),
         "occid": np.array(["c1-G01-200701010110", "c1-G01-200701010112",
                            "c1-G01-200701010111", "c1-G01-200701010210"]),
         "mission": np.full(n, "cosmic1"), "receiver": np.full(n, "c1"),
         "transmitter": np.full(n, "G01"),
         "centre": np.array(["jpl", "ucar", "romsaf", "ucar"]),
         "centre_version": np.full(n, "1"), "source_atm": np.full(n, "a.nc"),
         "source_ref": np.full(n, "r.nc")}
    keep = writer.one_per_occultation(p)
    assert keep.tolist() == [1, 3]  # (finest spacing of the three copies)
    # a copy with per-level positions beats a finer one without
    no_pos = {**p, "position_from_ref": np.array([0, 1, 0, 1], dtype=np.int8)}
    assert writer.one_per_occultation(no_pos).tolist() == [0, 3]
    p = {name: value[keep] for name, value in p.items()}
    writer.write_day(str(tmp_path / "2007" / "merged_ro_2007_001.nc"), p,
                     {"n_listed": 4, "n_read": 4, "n_duplicates_removed": 2,
                      "made_from": "test"})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds = load_limb_sounders(D1, "GNSS", file_path=tmp_path)
    assert ds.sizes["profile"] == 2
    rows = (ds.altitude.values[0] >= 10) & (ds.altitude.values[0] <= 20)
    np.testing.assert_allclose(ds.temperature.values[0][rows], 231.0)
    np.testing.assert_allclose(ds.pressure.values[0][rows],
                               height_to_pressure(ds.altitude.values[0][rows]),
                               rtol=1e-5)  # (float32)
    assert abs(ds.time.values[0, 0] - np.datetime64("2007-01-01T01:12")) \
        < np.timedelta64(1, "s")
    # the second profile was placed at its reference point: its values say so
    from atmosgw.curate.data.states import has_state
    estimated = has_state(ds.temperature_flag.values, "position_estimated")
    has_value = np.isfinite(ds.temperature.values)
    assert not estimated[0].any()
    assert np.array_equal(estimated[1], has_value[1]) and has_value[1].any()


def write_gnss_day(path):
    """A two-profile GNSS day at path, by the writer (for other tests)."""
    writer = _writer()
    k = writer.OUT_Z.size
    t1 = datenum(2007, 1, 1, 1, 10) - datenum(1970, 1, 1)
    p = {"Temp": np.full((2, k), 230.0), "Bend_ang": np.full((2, k), np.nan),
         "Pres": np.tile(height_to_pressure(writer.OUT_Z[None, :]), (2, 1)),
         "Lat": np.full((2, k), 10.0), "Lon": np.full((2, k), 20.0),
         "Azim": np.full((2, k), 90.0), "PTRes": np.full((2, k), 0.1),
         "time": np.array([t1, t1 + 1 / 24]), "ref_lat": np.full(2, 10.0),
         "ref_lon": np.full(2, 20.0), "position_from_ref": np.zeros(2, dtype=np.int8),
         "occid": np.array(["c1-G01-200701010110", "c1-G01-200701010210"]),
         "mission": np.full(2, "cosmic1"), "receiver": np.full(2, "c1"),
         "transmitter": np.full(2, "G01"), "centre": np.full(2, "ucar"),
         "centre_version": np.full(2, "1"), "source_atm": np.full(2, "a.nc"),
         "source_ref": np.full(2, "r.nc")}
    writer.write_day(str(path), p, {"n_listed": 2, "n_read": 2,
                                    "n_duplicates_removed": 0, "made_from": "test"})


def test_gnss_writer_refresh_rule(tmp_path):
    # a complete day is skipped by "refresh"; more files listed, or a profile
    # without a refractivity file, gets it redone
    writer = _writer()
    path = tmp_path / "merged_ro_2007_001.nc"
    write_gnss_day(path)
    assert writer.incomplete(str(path), 2) == ""
    assert writer.incomplete(str(path), 3) == "bucket lists more files"
    with netCDF4.Dataset(path, "a") as f:
        f["position_from_ref"][0] = 1
    assert writer.incomplete(str(path), 2) == "profiles without refractivity files"


def test_gnss_writer_angles_as_vectors():
    writer = _writer()
    alt = np.array([0.0, 1.0])
    lon = writer.interp_angle(alt, np.array([179.0, -179.0]), -180)
    assert np.all(np.abs(lon[:6]) > 178.9)  # (across the dateline, not via 0)
    azim = writer.interp_angle(alt, np.array([359.0, 1.0]), 0)
    assert np.all((azim[:6] > 358) | (azim[:6] < 2))


def _real_gnss(day, **options):
    try:
        folder = dataset_dir("GNSS")
    except (DataDirNotSetError, FileNotFoundError) as error:
        pytest.skip(f"no GNSS data: {error}")
    doy = (np.datetime64(day) - np.datetime64(day[:4] + "-01-01")).astype(int) + 1
    if not os.path.isfile(os.path.join(folder, day[:4],
                                       f"merged_ro_{day[:4]}_{doy:03d}.nc")):
        pytest.skip(f"no GNSS netCDF file for {day}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return load_limb_sounders(day, "GNSS", additional_vars=["MetaData"],
                                  **options)


@pytest.mark.parametrize("day", [D1, "2020-01-10"])
def test_real_gnss_times_ids_and_positions(day):
    # independent of the rules: every time returned is within 6 min of its
    # occultation id's time, every id is returned once, every profile placed
    ds = _real_gnss(day)
    assert ds.sizes["profile"] > 0
    ids = ds["MetaData_occid"].values.astype(str)
    assert len(set(ids)) == ids.size
    stamp = np.array([i[-12:] for i in ids])
    id_time = np.array([f"{s[:4]}-{s[4:6]}-{s[6:8]}T{s[8:10]}:{s[10:12]}"
                        for s in stamp], dtype="datetime64[us]")
    minutes = np.abs((ds.time.values[:, 0] - id_time) / np.timedelta64(1, "m"))
    assert minutes.max() < 6
    assert np.all(np.isfinite(ds.latitude.values).any(axis=1))


# real data: pressure against the standard atmosphere, every limb instrument

REAL = [("ACE", D1), ("GNSS", D1), ("GNSS", "2020-01-10"), ("HIRDLS", D1),
        ("MLS", D1), ("SABER", D1), ("MIPAS", "2007-01-02"), ("SOFIE", "2007-06-01")]


@pytest.mark.parametrize("instrument, day", REAL)
def test_real_pressure_near_standard_atmosphere(instrument, day):
    try:
        folder = dataset_dir(instrument)
    except (DataDirNotSetError, FileNotFoundError, KeyError) as error:
        pytest.skip(f"no {instrument} data: {error}")
    if not os.path.isdir(folder):
        pytest.skip(f"no {instrument} data")
    if instrument == "GNSS":
        ds = _real_gnss(day)  # (skipped if the day's netCDF file is absent)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ds = load_limb_sounders(day, instrument)
    assert ds.sizes["profile"] > 0, "no profiles: data missing?"
    z, p = ds.altitude.values, ds.pressure.values
    band = (z > 12) & (z < 40) & np.isfinite(p)
    ratio = np.median(p[band] / height_to_pressure(z[band]))
    assert 1 / 3 < ratio < 3, f"{instrument}: pressure / standard atmosphere {ratio}"


def _ace_netcdf(path, hours):
    """The provider's layout: one profile on 2006-12-31, two on 2007-01-01; pressure
    in Pa."""
    days = (31, 1, 1)
    alt = np.arange(0.5, 150)
    n = len(hours)
    with netCDF4.Dataset(path, "w", format="NETCDF3_CLASSIC") as f:
        f.createDimension("altitude", alt.size)
        f.createDimension("index", n)
        f.createVariable("altitude", "f8", ("altitude",))[:] = alt
        for name, value in {"year": (2006, 2007, 2007), "month": (12, 1, 1),
                            "day": days, "hour": hours, "orbit": (7, 9, 8)}.items():
            f.createVariable(name, "f8", ("index",))[:] = value
        for name, value in {
                "GLC_latitude": np.full(alt.size, 30.0),
                "GLC_longitude": 179.0 + alt / 100,
                "temperature": np.full(alt.size, 230.0),
                "temperature_fit": ((alt > 18) & (alt < 125)).astype(float),
                "pressure": height_to_pressure(alt) * 100}.items():
            f.createVariable(name, "f4", ("index", "altitude"))[:] = (
                np.tile(value, (n, 1)) + (np.arange(n)[:, None]
                                          if name == "GLC_latitude" else 0))


def test_ace_provider_netcdf(tmp_path):
    """The day's rows in time order; Pa to hPa."""
    _ace_netcdf(tmp_path / "ACEFTS_L2_v5p3_GLC.nc", hours=(23.5, 12.0, 1.0))
    ds = load_limb_sounders(D1, "ACE", file_path=tmp_path, file_source=True,
                            additional_vars=["orbit", "temperature_fit"])
    assert ds.sizes["profile"] == 2
    assert ds.source_profile.values[:, 0].tolist() == [3, 2]
    assert ds.orbit.values[:, 0].tolist() == [8, 9]
    assert ds.latitude.values[:, 0].tolist() == [32, 31]
    hours = (ds.time.values[:, 0] - np.datetime64(D1)) / np.timedelta64(1, "h")
    np.testing.assert_allclose(hours, [1, 12], atol=1e-6)
    np.testing.assert_allclose(ds.pressure.values[0], height_to_pressure(
        np.arange(0.5, 150)), rtol=1e-6)  # (float32 file)
    assert ds.temperature_fit.values[0].sum() == 107  # 18.5 to 124.5 km
    assert np.nanmax(ds.longitude.values) <= 180
    assert ds.attrs["source_versions"] == "v5.3 (file name) (1 file)"
    validate(ds, "profile")
    with pytest.warns(UserWarning, match="hold no profiles"):
        assert load_limb_sounders("2007-03-01", "ACE",
                                  file_path=tmp_path).sizes["profile"] == 0


def test_gnss_refresh_redoes_a_day_with_unread_listed_files(tmp_path):
    # the review's refresh defect (d55edc8): the same listing count as before,
    # but a listed file was not read -> redone (no other test covered this)
    writer = _writer()
    path = tmp_path / "merged_ro_2007_001.nc"
    write_gnss_day(path)
    with netCDF4.Dataset(path, "a") as f:
        f.setncattr("n_read", 1)  # 2 listed, 1 read
    assert writer.incomplete(str(path), 2) == "listed files not read"


def _two_copies(writer, lat, lon, ref_lat, ref_lon, versions=("1", "1"),
                centres=("ucar", "romsaf"), res=(0.1, 0.5)):
    k = writer.OUT_Z.size
    t = datenum(2007, 1, 1, 1, 10) - datenum(1970, 1, 1)
    return {"Temp": np.full((2, k), 230.0),
            "PTRes": np.array(res)[:, None] * np.ones(k),
            "Lat": np.array(lat, float)[:, None] * np.ones(k),
            "Lon": np.array(lon, float)[:, None] * np.ones(k),
            "time": np.array([t, t + 1 / 1440]), "ref_lat": np.array(ref_lat, float),
            "ref_lon": np.array(ref_lon, float),
            "receiver": np.array(["c1", "c1"]), "transmitter": np.array(["G01", "G01"]),
            "centre": np.array(centres), "centre_version": np.array(versions)}


def test_gnss_mat_copy_without_any_position_is_not_preferred(tmp_path, monkeypatch):
    # an old-file copy with neither per-level nor reference positions must not
    # count as positioned and beat a copy placed at its reference point
    import pandas as pd

    import atmosgw.curate.readers as readers
    writer = _writer()
    k = writer.OUT_Z.size
    t = datenum(2007, 1, 1, 1, 10)
    data = {"MSL_alt": writer.OUT_Z[None, :], "Temp": np.full((2, k), 230.0),
            "Pres": np.full((2, k), 1e4), "Lat": np.full((2, k), np.nan),
            "Lon": np.full((2, k), np.nan),
            "PTRes": np.array([[0.1], [0.5]]) * np.ones((2, k)),
            "MetaData": pd.DataFrame({
                "occid": ["c1-G01-200701010110"] * 2, "time": [t, t + 1 / 1440],
                "latitude": [np.nan, 12.0], "longitude": [np.nan, 22.0],
                "mission": ["cosmic1"] * 2, "receiver": ["c1"] * 2,
                "transmitter": ["G01"] * 2, "agency": ["ucar", "romsaf"],
                "AtmSource": ["atmosphericRetrieval_cosmic1_ucar_1_x.nc",
                              "atmosphericRetrieval_cosmic1_romsaf_1_x.nc"]})}
    monkeypatch.setattr(readers, "read_mat", lambda path: data)
    (tmp_path / "2007").mkdir()
    (tmp_path / "2007" / "merged_ro_2007_001.mat").write_bytes(b"")
    profiles, _ = writer.from_mat(datetime.date(2007, 1, 1), str(tmp_path), [])
    assert profiles["position_from_ref"].tolist() == [1, 1]
    assert writer.one_per_occultation(profiles).tolist() == [1]


@pytest.mark.parametrize("versions, kept", [
    (("2016.2430", "2021.0390"), 1),   # newer second
    (("2021.0390", "2016.2430"), 0),   # newer first
    (("v2.5", "v2.6"), 1),
    (("2021.0390", "v2.6"), 0),        # different forms: not ordered, first kept
    (("", "2021.0390"), 0),            # unknown: not ordered
])
def test_gnss_newest_version_of_a_centre_kept_when_otherwise_equal(versions, kept):
    writer = _writer()
    p = _two_copies(writer, (10, 10), (20, 20), (10, 10), (20, 20), versions,
                    centres=("ucar", "ucar"), res=(0.1, 0.1))
    p["position_from_ref"] = np.zeros(2, np.int8)
    assert writer.one_per_occultation(p).tolist() == [kept]
    # quality still comes first: a finer copy wins over a newer one
    p["PTRes"][1 - kept] = 0.05
    assert writer.one_per_occultation(p).tolist() == [1 - kept]


def test_gnss_profile_filed_on_the_day_before_is_found(tmp_path):
    # the bucket files an occultation by its id (start, to the minute; all
    # centres alike), while its time is the reference time: an occultation
    # starting 23:59 can have a time after midnight, in the earlier day's file
    writer = _writer()
    k = writer.OUT_Z.size
    t = datenum(2007, 1, 2, 0, 0, 30) - datenum(1970, 1, 1)
    p = {"Temp": np.full((2, k), 230.0), "Bend_ang": np.full((2, k), np.nan),
         "Pres": np.tile(height_to_pressure(writer.OUT_Z[None, :]), (2, 1)),
         "Lat": np.full((2, k), 10.0), "Lon": np.full((2, k), 20.0),
         "Azim": np.full((2, k), 90.0), "PTRes": np.full((2, k), 0.1),
         "time": np.array([t - 1 / 24, t]), "ref_lat": np.full(2, 10.0),
         "ref_lon": np.full(2, 20.0), "position_from_ref": np.zeros(2, np.int8),
         "occid": np.array(["c1-G01-200701012259", "c1-G02-200701012359"]),
         "mission": np.full(2, "cosmic1"), "receiver": np.full(2, "c1"),
         "transmitter": np.array(["G01", "G02"]), "centre": np.full(2, "ucar"),
         "centre_version": np.full(2, "1"), "source_atm": np.full(2, "a.nc"),
         "source_ref": np.full(2, "r.nc")}
    (tmp_path / "2007").mkdir()
    writer.write_day(str(tmp_path / "2007" / "merged_ro_2007_001.nc"), p,
                     {"n_listed": 2, "n_read": 2, "n_duplicates_removed": 0,
                      "made_from": "test"})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds = load_limb_sounders("2007-01-02", "GNSS", file_path=tmp_path)
        before = load_limb_sounders("2007-01-01", "GNSS", file_path=tmp_path)
    assert ds.sizes["profile"] == 1  # the one after midnight, not the 22:59 one
    assert before.sizes["profile"] == 1
