"""ACE and GNSS: pressure units and the GNSS corrections (Q9-Q11 in
docs/matlab_differences.md; obs/_limb_ace_gnss.py).

Synthetic: an ACE file in the provider's layout (pressure in Pa); GNSS files as
read_mat would return them (the MATLAB table MetaData cannot be written from
Python), given to the reader by replacing read_mat. Known answers: the
conversion factors, MetaData positions at every level, the occultation id's
time for hour-rounded times, and which copy of a repeated occultation is kept.

Real data (skipped if absent; a skip is not a pass): pressure within a factor
of 3 of the U.S. Standard Atmosphere at 12-40 km for every limb instrument,
which fails for a unit error of 100 (Pa) or 1013 (atm).
"""

import os
import warnings

import netCDF4
import numpy as np
import pandas as pd
import pytest

from atmosgw.curate.atmosphere import height_to_pressure
from atmosgw.curate.data import validate
from atmosgw.curate.matlab_time import datenum, datenum_to_datetime
from atmosgw.curate.obs import _limb_ace_gnss, load_limb_sounders
from atmosgw.curate.paths import DataDirNotSetError, dataset_dir

D1 = "2007-01-01"
T0 = datenum(2007, 1, 1)


# GNSS: six profiles of 4 levels; the occultation ids and centres are
#   0 ucar  A (positions, good time, PTRes 0.1)   1 jpl A (no positions, 0.4)
#   2 jpl   B (no positions, hour time, 0.4)       3 romsaf B (positions, 1.2)
#   4 jpl   C (alone: no positions, time 03:00 but id 03:37)
#   5 romsaf D (fill value in Temp and Pres at level 2)
MSL = np.array([[10.0, 20.0, 30.0, 40.0]])
IDS = ["cosmic1c1-G01-200701010110", "cosmic1c1-G01-200701010110",
       "champ-G02-200701010205", "champ-G02-200701010205",
       "champ-G04-200701010337", "metopa-G05-200701010412"]
CENTRES = ["ucar", "jpl", "jpl", "romsaf", "jpl", "romsaf"]
FILE_TIMES = [T0 + (1 + 10.5 / 60) / 24, T0 + 1 / 24, T0 + 2 / 24,
              T0 + (2 + 5.4 / 60) / 24, T0 + 3 / 24, T0 + (4 + 12.3 / 60) / 24]
META_LAT = [10.0, 10.5, 20.0, 20.3, -40.0, 60.0]
META_LON = [100.0, 100.2, -170.0, -170.1, 5.0, 30.0]
RES = [0.1, 0.4, 0.4, 1.2, 0.4, 1.2]
FILL = np.float32(9.96921e36)


def _gnss_content():
    n, k = len(IDS), MSL.shape[1]
    lat = np.tile(np.array(META_LAT)[:, None], (1, k)).astype(np.float32)
    lon = np.tile(np.array(META_LON)[:, None], (1, k)).astype(np.float32)
    for row in (1, 2, 4):  # (JPL: no per-level positions)
        lat[row], lon[row] = np.nan, np.nan
    temp = np.tile(np.array([220.0, 215.0, 225.0, 240.0], dtype=np.float32), (n, 1))
    temp = temp + np.arange(n, dtype=np.float32)[:, None]
    pres_pa = (height_to_pressure(np.tile(MSL, (n, 1))) * 100).astype(np.float32)
    temp[5, 2], pres_pa[5, 2] = FILL, FILL
    meta = pd.DataFrame({"occid": IDS, "latitude": META_LAT, "longitude": META_LON,
                         "time": FILE_TIMES, "agency": CENTRES})
    return {"Temp": temp, "Pres": pres_pa, "Lat": lat, "Lon": lon, "MSL_alt": MSL,
            "PTRes": np.tile(np.array(RES, dtype=np.float32)[:, None], (1, k)),
            "MetaData": meta}


@pytest.fixture
def gnss(tmp_path, monkeypatch):
    """A GNSS 'file' for 2007-01-01 under tmp_path, served by a fake read_mat."""
    folder = tmp_path / "2007"
    folder.mkdir()
    (folder / "merged_ro_2007_001.mat").write_bytes(b"")
    monkeypatch.setattr(_limb_ace_gnss, "read_mat", lambda path: _gnss_content())
    return tmp_path


def _load(gnss, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # (no warning expected)
        return load_limb_sounders(D1, "GNSS", file_path=gnss, file_source=True,
                                  **options)


def test_gnss_one_copy_per_occultation(gnss):
    ds = _load(gnss)
    # A: ucar over jpl; B: romsaf (positions, good time) over the finer jpl;
    # C: the only copy, kept although jpl; D: kept
    assert ds.source_profile.values[:, 0].tolist() == [1, 4, 5, 6]
    assert "2 repeated copies" in ds.temperature.attrs["comment"]
    validate(ds, "profile")


def test_gnss_keep_duplicate_occultations(gnss):
    ds = _load(gnss, keep_duplicate_occultations=True)
    assert ds.source_profile.values[:, 0].tolist() == [1, 2, 3, 4, 5, 6]


def test_gnss_positions_from_metadata(gnss):
    ds = _load(gnss, keep_duplicate_occultations=True)
    for row in (1, 2, 4):
        np.testing.assert_array_equal(ds.latitude.values[row], META_LAT[row])
        np.testing.assert_array_equal(ds.longitude.values[row], META_LON[row])
    # profiles with positions in the file keep them
    np.testing.assert_array_equal(ds.latitude.values[0],
                                  np.float32(META_LAT[0]).astype(float))
    assert ds.latitude.attrs["comment"].startswith("3 profiles of the files read")


def test_gnss_hour_rounded_times_take_the_id_time(gnss):
    ds = _load(gnss, keep_duplicate_occultations=True)
    got = ds.time.values[:, 0]
    want = [datenum_to_datetime(FILE_TIMES[0], "ms"),  # within 10 min of its id
            np.datetime64("2007-01-01T01:10"),         # 01:00 in the file
            np.datetime64("2007-01-01T02:05"),         # 02:00, 5 min, on the hour
            datenum_to_datetime(FILE_TIMES[3], "ms"),
            np.datetime64("2007-01-01T03:37"),
            datenum_to_datetime(FILE_TIMES[5], "ms")]
    np.testing.assert_array_equal(got, np.array(want, dtype="datetime64[us]"))
    assert "occultation id" in ds.time.attrs["comment"]


def test_gnss_pressure_in_hpa_and_fill_values_nan(gnss):
    ds = _load(gnss, keep_duplicate_occultations=True)
    want = height_to_pressure(np.tile(MSL, (6, 1)))
    want[5, 2] = np.nan
    np.testing.assert_allclose(ds.pressure.values, want, rtol=1e-6)  # (float32)
    assert np.isnan(ds.temperature.values[5, 2])
    assert ds.temperature_flag.values[5, 2] != 0  # missing, not physical range
    assert "Pa / 100" in ds.pressure.attrs["comment"]


def test_gnss_fixes_unit():
    content = _gnss_content()
    rows = _limb_ace_gnss.gnss_fixes(content, {"inst": "GNSS"})
    assert rows.tolist() == [0, 3, 4, 5]
    assert len(content["MetaData"]) == 4 and content["Lat"].shape == (4, 4)
    assert np.isnan(content["Temp"][3, 2]) and np.isnan(content["Pres"][3, 2])


def test_gnss_fixes_bad_ids_fills_and_missing_times():
    content = _gnss_content()
    meta = content["MetaData"]
    meta.loc[0, "occid"] = None              # missing id: no id time, not repeated
    meta.loc[3, "occid"] = "champ-G02-200701019960"  # not a date
    meta.loc[4, "latitude"] = 9.96921e36     # fill in MetaData: no position
    meta.loc[5, "time"] = np.nan             # no file time: the id's
    rows = _limb_ace_gnss.gnss_fixes(content, {"inst": "GNSS"})
    assert rows.tolist() == [0, 1, 2, 3, 4, 5]  # (no repeated id left)
    assert np.all(np.isnan(content["Lat"][4]))
    assert abs(content["MetaData"]["time"][5] - datenum(2007, 1, 1, 4, 12)) < 1e-9


def _real_gnss(day, **options):
    try:
        folder = dataset_dir("GNSS")
    except (DataDirNotSetError, FileNotFoundError) as error:
        pytest.skip(f"no GNSS data: {error}")
    if not os.path.isdir(folder):
        pytest.skip("no GNSS data")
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
    all_copies = _real_gnss(day, keep_duplicate_occultations=True)
    assert all_copies.sizes["profile"] > ds.sizes["profile"]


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
