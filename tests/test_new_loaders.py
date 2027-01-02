"""Known-answer tests for the loaders added on 2026-11-27: LIMS, Aeolus and
ROMEX (load_limb_sounders), netCDF sampler output (SWANS) and
``sampled_from`` (limb and nadir), DWD radiosondes (load_trajectories, the
trajectory format) and profile format version 2.

Synthetic files are written to temporary folders, so no real data are
needed; real-data checks are skipped if the files are absent.

Tolerances: values converted by the loaders (degrees C to K, cm/s to m s-1,
seconds to datenums) are compared to 1e-9 in their units, or to 1 ms for
times; everything else exactly.
"""

import os
import warnings
import zipfile

import netCDF4
import numpy as np
import pytest

from atmosgw.curate.analysis._pw_ern18 import _profile_times as profile_times
from atmosgw.curate.analysis.detrend import detrend
from atmosgw.curate.data import availability, problems, states, validate
from atmosgw.curate.grid import grid_limb_sounders
from atmosgw.curate.obs import (
    load_limb_sounders,
    load_nadir_sounders,
    load_trajectories,
)
from atmosgw.curate.obs._limb_aeolus import profile_groups
from atmosgw.curate.obs._limb_lims import read_lims_file
from atmosgw.curate.obs._traj_dwd_sondes import _parse, read_rows

# ------------------------------------------------------------------- LIMS

HEADER = "%5d%4d%4d%9.4f%9.4f%5d%4d%4d%3d:%2d:%2d%6d%3d%10.4f%6.2f%6.2f%3d%3d"
REST = ("  387100488  -28130831    3370145     0.8588     0.7113   -2.1  348.1"
        "  166.6 -2.803E-05  5  2  2  2  2  2")
CHANNEL = ("   1270   0 2.1562    1      0.000   0      0.000   0      0.000   0"
           "  2.457E-03")


def lims_header(lat, lon, irec, iday, hour, minute, second, idn=2, icloud=100):
    """A header line as the files write it (gt2 and icloud run together when
    icloud has three digits; blanks inside the time)."""
    return (HEADER % (3, 5, 6, lat, lon, 204, irec, iday, hour, minute, second, idn, 0,
                      947.6079, 0.0, 0.0, icloud, 2)) + REST


def write_lims(folder, stamp, year, scans):
    """A LIMS file with 3 levels per scan; scans: list of (header line,
    [3 x 18] level values)."""
    folder.mkdir(parents=True, exist_ok=True)
    lines = ["####  Platform = Nimbus-7", "####  Instrument = LIMS",
             f"####  Year = {year}", "####  Version = V6",
             f"####  Total_Scans = {len(scans)}"]
    for k, (header, levels) in enumerate(scans, start=1):
        lines += ["+" + "#" * 51, f"*###  SCAN {k}", "+" + "#" * 51, header]
        lines += [CHANNEL] * 6
        lines += [" ".join(f"{v:13.6E}" for v in row) for row in levels]
    (folder / f"LIMS_2_{stamp}_V6.ASCII").write_text("\n".join(lines) + "\n")


def lims_levels(temps, heights=(30.0, 25.0, 20.0)):
    rows = np.full((3, 18), 1e24)
    rows[:, 1] = heights            # zt_std
    rows[:, 2] = (10.0, 25.0, 55.0)  # pt_std
    rows[:, 3] = temps              # tt_std
    rows[:, 17] = np.asarray(heights) - 0.3  # geo_heights
    return rows


def test_lims_parsing_and_load(tmp_path):
    # day 312 (1978-11-08): one scan with a glued header, one after midnight
    write_lims(tmp_path / "1978", "19781108", 1978, [
        (lims_header(24.1859, 335.4459, 1, 312, 0, 36, 12),
         lims_levels((226.0, 220.0, 215.0))),
        (lims_header(-55.9227, 269.2260, 2, 312, 2, 4, 5, icloud=90),
         lims_levels((1e24, 221.0, 214.0))),
        (lims_header(10.0, 10.0, 3, 313, 0, 30, 0), lims_levels((227.0, 222.0, 216.0))),
    ])
    scans = read_lims_file(tmp_path / "1978" / "LIMS_2_19781108_V6.ASCII")
    assert scans["n_scans"] == 3 and scans["n_levels"] == 3
    assert scans["alat"][0] == 24.1859 and scans["alon"][1] == 269.2260
    assert scans["icloud"][0] == 100 and scans["second"][1] == 5
    assert np.isnan(scans["tt_std"][1, 0]) and scans["tt_std"][1, 1] == 221.0
    # the 8 Nov file: profiles on 8 Nov from it; the one after midnight is the 9th's
    ds = load_limb_sounders("1978-11-08", "LIMS", file_path=tmp_path,
                            additional_vars=["geo_heights"])
    validate(ds, "profile")
    assert ds.sizes["profile"] == 2
    assert str(ds.time.values[0, 0]) == "1978-11-08T00:36:12.000000"
    assert ds.longitude.values[0, 0] == pytest.approx(335.4459 - 360)
    assert np.allclose(ds.geo_heights.values[0], np.array([30.0, 25.0, 20.0]) - 0.3)
    nxt = load_limb_sounders("1978-11-09", "LIMS", file_path=tmp_path,
                             date_warning=False)
    assert nxt.sizes["profile"] == 1  # (read from the previous day's file)
    assert "LIMS_2_19781108_V6.ASCII" in nxt.attrs["files_read"]
    assert nxt.attrs["files_not_found"] == "1978-11-09"


def test_lims_truncated_file_warns(tmp_path):
    # (a file cut at a scan boundary lost its last scans silently)
    scans = [(lims_header(10.0 + k, 20.0, k + 1, 312, 1 + k, 0, 0),
              lims_levels((226.0, 220.0, 215.0))) for k in range(3)]
    write_lims(tmp_path / "1978", "19781108", 1978, scans)
    path = tmp_path / "1978" / "LIMS_2_19781108_V6.ASCII"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert read_lims_file(path)["n_scans"] == 3  # (complete: no warning)
    text = path.read_text()
    path.write_text(text[:text.index("+" + "#" * 51 + "\n*###  SCAN 3")])
    with pytest.warns(UserWarning, match="LIMS_2_19781108_V6.ASCII: 2 scans, but "
                      "its header states Total_Scans = 3"):
        assert read_lims_file(path)["n_scans"] == 2


def test_lims_year_rollover(tmp_path):
    write_lims(tmp_path, "19781231", 1978, [
        (lims_header(0.0, 0.0, 1, 365, 23, 50, 0), lims_levels((220.0, 220.0, 220.0))),
        (lims_header(0.0, 0.0, 2, 1, 0, 10, 0), lims_levels((220.0, 220.0, 220.0))),
    ])
    scans = read_lims_file(tmp_path / "LIMS_2_19781231_V6.ASCII")
    from atmosgw.curate.matlab_time import datenum_to_datetime
    assert str(datenum_to_datetime(scans["time"][1]))[:16] == "1979-01-01T00:10"


def test_lims_file_starting_in_the_previous_year(tmp_path):
    # the 1 Jan 1979 file (Year = 1979) with a first scan still on 31 Dec 1978:
    # was dated 31 Dec 1979, and the later scans 1980, so 1 Jan 1979 was empty
    write_lims(tmp_path / "1979", "19790101", 1979, [
        (lims_header(0.0, 0.0, 1, 365, 23, 50, 0), lims_levels((220.0, 220.0, 220.0))),
        (lims_header(0.0, 0.0, 2, 1, 0, 10, 0), lims_levels((221.0, 221.0, 221.0))),
        (lims_header(0.0, 0.0, 3, 1, 12, 0, 0), lims_levels((222.0, 222.0, 222.0))),
    ])
    scans = read_lims_file(tmp_path / "1979" / "LIMS_2_19790101_V6.ASCII")
    from atmosgw.curate.matlab_time import datenum_to_datetime
    assert [str(datenum_to_datetime(t))[:16] for t in scans["time"]] == [
        "1978-12-31T23:50", "1979-01-01T00:10", "1979-01-01T12:00"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds = load_limb_sounders("1979-01-01", "LIMS", file_path=tmp_path)
    assert ds.sizes["profile"] == 2


def test_before_1979_warns_not_refused(tmp_path):
    with pytest.warns(UserWarning, match="only available"):
        load_limb_sounders("1978-11-08", "SABER", file_path=tmp_path)


LIMS_FILE = "/data3/LIMS/LIMS_2_19781108_V6.ASCII"


@pytest.mark.skipif(not os.path.isfile(LIMS_FILE), reason="LIMS file absent")
def test_lims_real_matches_users_guide_example():
    # LIMS V6 User's Guide, section 5, "Data Example (day 312)"
    scans = read_lims_file(LIMS_FILE)
    assert (scans["alat"][0], scans["alon"][0]) == (24.1859, 335.4459)
    assert (scans["iorbit"][0], scans["iday"][0], scans["idn"][0]) == (204, 312, 2)
    k = int(np.nanargmin(np.abs(scans["pt_std"][0] - 1.6681)))
    assert scans["zt_std"][0, k] == pytest.approx(44.401, abs=1e-9)
    assert scans["tt_std"][0, k] == pytest.approx(266.908, abs=1e-9)
    assert scans["geo_heights"][0, k] == pytest.approx(44.09225, abs=1e-9)
    # the header format of the synthetic files reproduces a real header
    with open(LIMS_FILE) as handle:
        real = handle.readlines()[11]
    made = lims_header(24.1859, 335.4459, 1, 312, 0, 36, 12, icloud=90)
    assert real.rstrip("\n").replace(" 109 ", "   3 ", 1)[:90] == made[:90]


# ------------------------------------------------------------------ Aeolus


def test_profile_groups_rules():
    # top-down column, a jump back to the top, a repeated bin, a 12 s span
    seconds = np.array([0, 0, 0, 1, 1, 2, 2, 20.0])
    z_bot = np.array([2, 1, 0, 2, 1, 1, 0, 0.0])
    z_top = z_bot + 1
    assert list(profile_groups(seconds, z_bot, z_top)) == [0, 0, 0, 1, 1, 2, 2, 3]


def write_aeolus(folder, duplicate=False):
    """Monthly file 2019_01 with Rayleigh and Mie observations on 2019-01-10
    (duplicate: the first column's three observations twice)."""
    folder.mkdir(parents=True, exist_ok=True)
    t0 = (np.datetime64("2019-01-10T06:00") - np.datetime64("2000-01-01")) / \
        np.timedelta64(1, "s")
    ray = {  # columns top-down; a cloudy (type 1) observation that is not used
        "time": t0 + np.array([0, 0, 0, 0.5, 4, 4, 4]),
        "z_bot": np.array([2000, 1000, 0, 500, 2000, 1000, 0]),
        "hlos": np.array([1000, -250, 32767, 999, 500, 600, 700]),   # cm/s
        "hlos_err": np.array([300, 400, 500, 1, 65535, 200, 200]),
        "obs_type": np.array([2, 2, 2, 1, 2, 2, 2]),
        "valid": np.array([1, 1, 1, 1, 1, 0, 1]),
    }
    ray["lat"] = 10 + np.arange(ray["time"].size) * 0.01
    if duplicate:  # (exact copies right after the originals, as in the files)
        ray = {k: np.r_[v[:3], v[:3], v[3:]] for k, v in ray.items()}
    n = ray["time"].size
    with netCDF4.Dataset(folder / "Aeolus_L2B_monthly_2019_01.nc", "w") as f:
        f.Sources = "[('AE_OPER_ALD_U_N_2B_x', '2B16', '03.90')]"
        for ch in ("ray", "mie"):
            f.createDimension(f"{ch}_obs", n)
            for name, dtype in (("time", "f8"), ("lat", "f8"), ("lon", "f8"),
                                ("z_bot", "i4"), ("z_top", "i4"), ("hlos", "i2"),
                                ("hlos_err", "u2"), ("obs_type", "u1"),
                                ("valid", "u1"), ("az", "f8")):
                v = f.createVariable(f"{ch}_{name}", dtype, (f"{ch}_obs",))
                if name in ray:
                    v[:] = ray[name]
                elif name == "z_top":
                    v[:] = ray["z_bot"] + 1000
                elif name == "lat":
                    v[:] = 10 + np.arange(n) * 0.01
                elif name == "lon":
                    v[:] = 20.0
                elif name == "az":
                    v[:] = 260.0
    return ray


def test_aeolus_profiles_units_and_states(tmp_path):
    write_aeolus(tmp_path)
    ds = load_limb_sounders("2019-01-10", "Aeolus", file_path=tmp_path,
                            additional_vars=["z_bot"])
    validate(ds, "profile")
    assert ds.attrs["product"] == "hlos_wind" and ds.attrs["format_version"] == 3
    assert ds.attrs["aeolus_channel"] == "rayleigh"
    assert ds.sizes["profile"] == 2 and ds.sizes["level"] == 3
    assert "temperature" not in ds
    # bottom first; cm/s to m/s; the 32767 fill is missing
    assert np.allclose(ds.altitude.values[0], [0.5, 1.5, 2.5])
    hlos = ds.hlos_wind.values
    assert np.isnan(hlos[0, 0]) and hlos[0, 1] == pytest.approx(-2.5)
    assert hlos[0, 2] == pytest.approx(10.0)
    assert ds.hlos_wind_uncertainty.values[0, 2] == pytest.approx(3.0)
    # the invalid observation (valid 0) is instrument_flag and removed
    flag = ds.hlos_wind_flag.values
    assert states.has_state(flag, "instrument_flag")[1, 1] and np.isnan(hlos[1, 1])
    # uncertainty NaN wherever the wind is
    assert np.all(np.isnan(ds.hlos_wind_uncertainty.values[np.isnan(hlos)]))
    assert ds.hlos_wind.attrs["sign_convention"].startswith("hlos_wind = -u sin(az)")
    assert ds.pressure.attrs["origin"] == "derived"
    assert "L2B baseline 2B16 processor 03.90" in ds.attrs["source_versions"]
    # the cloudy observation is not used by the Rayleigh channel
    assert 999 / 100 not in hlos


def test_aeolus_channel_option(tmp_path):
    write_aeolus(tmp_path)
    ds = load_limb_sounders("2019-01-10", "Aeolus", file_path=tmp_path,
                            aeolus_channel="Mie")
    assert ds.attrs["aeolus_channel"] == "mie"
    assert ds.sizes["profile"] == 1  # (only the type 1 observation)
    with pytest.raises(ValueError, match="aeolus_channel"):
        load_limb_sounders("2019-01-10", "Aeolus", file_path=tmp_path,
                           aeolus_channel="x")


def test_aeolus_previous_month_file(tmp_path):
    # the 2018_12 "monthly" file runs into January: a day in January is found there
    write_aeolus(tmp_path)
    os.rename(tmp_path / "Aeolus_L2B_monthly_2019_01.nc",
              tmp_path / "Aeolus_L2B_monthly_2018_12.nc")
    ds = load_limb_sounders("2019-01-10", "Aeolus", file_path=tmp_path,
                            date_warning=False)
    assert ds.sizes["profile"] == 2
    assert ds.attrs["files_read"] == "Aeolus_L2B_monthly_2018_12.nc"


# ------------------------------------------------------------------- ROMEX


def write_romex(folder):
    folder.mkdir(parents=True, exist_ok=True)
    day = (np.datetime64("2022-10-15") - np.datetime64("1970-01-01")) / \
        np.timedelta64(1, "s")
    with netCDF4.Dataset(folder / "romex_testrmx_100m_v1a.nc", "w") as f:
        f.createDimension("profile", 3)
        f.createDimension("altitude", 4)
        f.createVariable("altitude", "f8", ("altitude",))[:] = [20.0, 20.1, 20.2, 20.3]
        f.createVariable("t", "i8", ("profile",))[:] = [day + 3600, 0, day + 7200]
        f.createVariable("is_bad", "i8", ("profile",))[:] = [0, 0, 1]
        f.createVariable("lat", "f8", ("profile",))[:] = [10.0, 20.0, 30.0]
        f.createVariable("lon", "f8", ("profile",))[:] = [100.0, 110.0, 120.0]
        lat = np.tile([[10.0], [20.0], [30.0]], (1, 4))
        lat[0, 3] = np.nan
        f.createVariable("lat_full", "f8", ("profile", "altitude"))[:] = lat
        f.createVariable("lon_full", "f8", ("profile", "altitude"))[:] = \
            np.tile([[100.0], [110.0], [120.0]], (1, 4))
        f.createVariable("temp", "f8", ("profile", "altitude"))[:] = -60.0
        f.createVariable("press", "f8", ("profile", "altitude"))[:] = 50.0


def test_romex(tmp_path):
    write_romex(tmp_path)
    ds = load_limb_sounders("2022-10-15", "ROMEX", file_path=tmp_path)
    validate(ds, "profile")
    assert ds.sizes["profile"] == 2  # (the profile with t = 0 is not returned)
    assert ds.temperature.values[0, 0] == pytest.approx(213.15, abs=1e-9)
    assert ds.latitude.values[0, 3] == 10.0  # (lat_full NaN: the profile's lat)
    flag = ds.temperature_flag.values
    assert np.all(states.has_state(flag[1], "instrument_flag"))  # is_bad
    assert np.all(np.isnan(ds.temperature.values[1]))
    assert "profiles with t = 0 are not returned (1" in ds.time.attrs["comment"]
    assert ds.attrs["source_versions"].startswith("ROMEX v1a")
    kept = load_limb_sounders("2022-10-15", "ROMEX", file_path=tmp_path,
                              instrument_qc=False)
    assert np.all(np.isfinite(kept.temperature.values[1]))


# --------------------------------------------------- sampled data (SWANS)


@pytest.mark.parametrize("stored_as", ["hPa", "log10 of hPa"])
def test_sampler_netcdf_and_sampled_from(tmp_path, stored_as):
    n_lev, n_prof = 4, 3
    with netCDF4.Dataset(tmp_path / "HIRDLS-test_model-2020d020.nc", "w") as f:
        f.createDimension("dim_3", n_lev)
        f.createDimension("dim_4", n_prof)
        def var(name, value):
            v = f.createVariable(name, "f8", ("dim_3", "dim_4"), fill_value=-9999.0)
            v[:] = value
        alt = np.tile(np.array([20.0, 25, 30, 35])[:, None], (1, n_prof))
        var("Alt", alt)
        var("Lat", np.tile(np.array([1.0, 2, 3]), (n_lev, 1)))
        var("Lon", np.tile(np.array([4.0, 5, 6]), (n_lev, 1)))
        day = 737810.0  # 2020-01-20
        var("Time", np.tile(day + np.array([0.1, 0.2, 0.3]), (n_lev, 1)))
        pressure = 1013.25 * np.exp(-alt / 7)
        prs = pressure if stored_as == "hPa" else np.log10(pressure)
        prs[0, 2] = -9999.0
        var("Prs", prs)
        temp = 200 + alt + np.arange(n_prof)[None, :]
        temp[0, 2] = -9999.0
        var("Temp", temp)
        var("ObsProf", np.tile(np.array([1.0, 2, 3]), (n_lev, 1)))
    ds = load_limb_sounders("2020-01-20", "Sampler", sample_path=tmp_path,
                            sampled_from="test model", file_source=True)
    validate(ds, "profile")
    assert ds.sizes["profile"] == 3
    assert ds.temperature.values[1, 2] == 231.0  # (profile 2, 30 km)
    assert np.isnan(ds.temperature.values[2, 0])  # (-9999 fill)
    assert np.isnan(ds.pressure.values[2, 0])
    expected = 1013.25 * np.exp(-ds.altitude.values[:2] / 7)
    np.testing.assert_allclose(ds.pressure.values[:2], expected, rtol=1e-6)
    assert ds.latitude.values[2, 0] == 3.0
    assert list(ds.source_profile.values[:, 0]) == [1, 2, 3]
    assert ds.attrs["data"] == "sampled" and ds.attrs["sampled_from"] == "test model"
    assert ds.temperature.attrs["origin"] == "derived"


def test_nadir_sampled_from(tmp_path):
    from test_nadir_known import D, seconds, write_granule
    write_granule(tmp_path, 53, seconds(53))
    plain = load_nadir_sounders(None, "AIRS", granules=[(D, 53)], file_path=tmp_path)
    ds = load_nadir_sounders(None, "AIRS", granules=[(D, 53)], file_path=tmp_path,
                             sampled_from="a model")
    validate(ds, "swath")
    assert plain.temperature.attrs["origin"] == "retrieved"
    assert plain.attrs["data"] == "raw"
    assert ds.temperature.attrs["origin"] == "derived" and ds.attrs["data"] == "sampled"
    assert ds.attrs["sampled_from"] == "a model"
    # the label is added to the variable's comment, after any it had
    earlier = plain.temperature.attrs.get("comment")
    label = "a model sampled as AIRS: a model"
    assert ds.temperature.attrs["comment"] == (f"{earlier}; {label}" if earlier
                                               else label)
    finite = np.isfinite(ds.temperature.values)
    assert np.all(states.has_state(ds.temperature_flag.values, "derived") == finite)
    np.testing.assert_array_equal(ds.temperature.values, plain.temperature.values)
    with pytest.raises(TypeError):
        load_nadir_sounders(None, "AIRS", granules=[(D, 53)], file_path=tmp_path,
                            sampled_from=3)


# ------------------------------------------------------- DWD radiosondes

PRODUCT_HEADER = ("STATIONS_ID;BEZUGSDATUM_SYNOP;MESSZEITPUNKT;QN_1;AE_GB_POS;"
                  "AE_GL_POS;AE_GPM;AE_P;AE_TT;AE_RF;AE_TD;AE_FF;AE_DD;eor")


def write_sondes(root, n_days=31, samples=60):
    """Station 01234 (Teststadt, 50 N 10 E), January 2020: ascents at 05 and
    11 (reference hours), launched 15 min before; the 2020-01-03T05 ascent
    has no positions; one sample has latitude 0.00 (a fill value)."""
    folder = root / "2020"
    folder.mkdir(parents=True)
    lines, meta = [PRODUCT_HEADER], [
        "Stations_id;Bezugsdatum;AE_Start;AE_Ende;Gipfel_hpa;Gipfel_gpm;P0-Boden;"
        "TT-Boden;RF-Boden;Geraete_Name;Geraete_Art;eor"]
    for day in range(1, n_days + 1):
        for hour in (5, 11):
            ref = f"202001{day:02d}{hour:02d}"
            meta.append(f"  1234;{ref};202001{day:02d}{hour - 1:02d}45;"
                        f"202001{day:02d}{hour:02d}45;  10; 30000; 1000.0;  1.0;"
                        "  80.0;Radiosonde TEST;MSGRT;eor;")
            for k in range(samples):
                no_pos = day == 3 and hour == 5
                lat = ("-999" if no_pos else "0.00" if k == 7
                       else f"{50 + k * 0.001:.2f}")
                lon = "-999" if no_pos else f"{10 + k * 0.01:.2f}"
                temp = "-223.2" if (day == 2 and k == 5) else f"{10 - k:.1f}"
                lines.append(f"  1234;{ref};{k * 2:6d}; -999; {lat} ; {lon} ; "
                             f"{100 + 10 * k}; {1000 - k:.2f}; {temp} ; 80.0 ; "
                             f"0.0 ; 10.0 ; 270;eor")
    (folder / "produkt_sec_aero_20200101_20201231_01234.txt").write_text(
        "\n".join(lines) + "\n")
    (folder / "Metadaten_Sekunde_Aero_01234.txt").write_text("\n".join(meta) + "\n",
                                                             encoding="latin-1")
    (folder / "Metadaten_Geographie_01234.txt").write_text(
        "Stations_id;Stationshoehe;Hoehe_Messfeld_Aerologie;Geogr.Breite;"
        "Geogr.Laenge;von_datum;bis_datum;Stationsname\n"
        "  1234;  100.00;        ; 50.0000; 10.0000;19900101;        ;Teststadt\n",
        encoding="latin-1")
    return folder / "produkt_sec_aero_20200101_20201231_01234.txt"


def test_sonde_bisection_equals_full_read(tmp_path):
    path = write_sondes(tmp_path)
    assert os.path.getsize(path) > 4 * 65536  # (so the bisection is used)
    with open(path, "rb") as handle:
        handle.readline()
        every = _parse(handle.readlines())
    for lo, hi in ((0, 2020010223), (2020011500, 2020011605), (2020013100, 9999999999),
                   (2020020100, 2020020223)):
        rows = read_rows(path, lo, hi)
        expected = every[(every[:, 1] >= lo) & (every[:, 1] <= hi)]
        np.testing.assert_array_equal(rows, expected)


def test_sondes_load(tmp_path):
    write_sondes(tmp_path)
    ds = load_trajectories("2020-01-02", "DWDsondes", file_path=tmp_path,
                           additional_vars=["AE_RF"], file_source=True)
    validate(ds, "trajectory")
    assert ds.sizes["flight"] == 2 and ds.sizes["sample"] == 60
    assert list(ds.flight_id.values) == ["01234-2020-01-02T04:45",
                                         "01234-2020-01-02T10:45"]
    assert list(ds.platform_name.values) == ["Teststadt"] * 2
    assert str(ds.start_time.values[0]) == "2020-01-02T04:45:00.000000"
    assert str(ds.time.values[0, 3]) == "2020-01-02T04:45:06.000000"  # (+ 2 s x 3)
    assert ds.altitude.values[0, 2] == pytest.approx(0.12)
    assert ds.temperature.values[0, 0] == pytest.approx(283.15, abs=1e-9)
    # wind from the west (270 degrees) at 10 m/s: eastward +10
    assert ds.eastward_wind.values[0, 0] == pytest.approx(10.0)
    assert abs(ds.northward_wind.values[0, 0]) < 1e-9
    # latitude exactly 0.00 is a fill value
    assert np.isnan(ds.latitude.values[0, 7]) and ds.latitude.values[0, 8] == 50.01
    # 50 K: outside the physical range, removed from temperature only
    flag = ds.temperature_flag.values
    assert states.has_state(flag, "outside_physical_range")[0, 5]
    assert np.isnan(ds.temperature.values[0, 5])
    assert np.isfinite(ds.pressure.values[0, 5])
    assert ds.temperature.attrs["origin"] == "measured"
    assert ds.AE_RF.values[0, 0] == 80.0 and ds.original_files.size == 1


def test_sondes_read_from_the_download_zip(tmp_path):
    # the product left inside its download zip reads the same as the text file
    path = write_sondes(tmp_path)
    options = dict(additional_vars=["AE_RF"], file_source=True)
    text = load_trajectories(["2020-01-02", "2020-01-20"], "DWDsondes",
                             file_path=tmp_path, **options)
    download = path.parent / "sekundenwerte_aero_01234_20200101_20201231_hist.zip"
    with zipfile.ZipFile(download, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(path, path.name)
    path.unlink()
    zipped = load_trajectories(["2020-01-02", "2020-01-20"], "DWDsondes",
                               file_path=tmp_path, **options)
    for name in text.variables:
        np.testing.assert_array_equal(zipped[name].values, text[name].values)
    assert list(zipped.original_files.values) == [path.name]
    import atmosgw as gw
    table = gw.list_stations("DWDsondes", file_path=tmp_path)
    assert list(table["station_id"]) == ["01234"]


def test_sondes_station_position_and_filters(tmp_path):
    write_sondes(tmp_path)
    ds = load_trajectories("2020-01-03", "DWDsondes", file_path=tmp_path,
                           stations="teststadt")
    assert ds.sizes["flight"] == 2
    assert np.all(ds.latitude.values[0] == 50.0)
    assert np.all(ds.longitude.values[0] == 10.0)
    assert "(1 of 2 flights)" in ds.latitude.attrs["comment"]
    assert load_trajectories("2020-01-03", "DWDsondes", file_path=tmp_path,
                             stations=1234).sizes["flight"] == 2
    with pytest.warns(UserWarning):
        none = load_trajectories("2020-01-03", "DWDsondes", file_path=tmp_path,
                                 stations=["99999"])
    assert none.sizes["flight"] == 0
    assert "station 99999" in none.attrs["files_not_found"]
    validate(none, "trajectory")


def test_sonde_launch_before_midnight_belongs_to_that_day(tmp_path):
    # an ascent for 00 UTC launched at 22:45 the day before
    write_sondes(tmp_path, n_days=2)
    folder = tmp_path / "2020"
    text = (folder / "produkt_sec_aero_20200101_20201231_01234.txt").read_text()
    text += ("  1234;2020010300;     0; -999; 50.00 ; 10.00 ; 100; 1000.00; 5.0 ;"
             " 80.0 ; 0.0 ; 1.0 ; 90;eor\n")
    (folder / "produkt_sec_aero_20200101_20201231_01234.txt").write_text(text)
    meta = folder / "Metadaten_Sekunde_Aero_01234.txt"
    with open(meta, "a", encoding="latin-1") as f:
        f.write("  1234;2020010300;202001022245;202001030045;  10; 30000; 1000.0;  1.0;"
                "  80.0;Radiosonde TEST;MSGRT;eor;\n")
    ds = load_trajectories("2020-01-02", "DWDsondes", file_path=tmp_path)
    assert ds.sizes["flight"] == 3
    assert str(ds.start_time.values[-1]) == "2020-01-02T22:45:00.000000"
    assert str(ds.reference_time.values[-1]) == "2020-01-03T00:00:00.000000"


# ----------------------------------------------------------------- formats


def test_profile_format_versions_and_products(tmp_path):
    write_romex(tmp_path)
    ds = load_limb_sounders("2022-10-15", "ROMEX", file_path=tmp_path)
    # version 3 tracks the winds: listed, as not measured
    assert availability(ds, "eastward_wind") == "not_measured"
    old = ds.copy()
    old.attrs["format_version"] = 1
    validate(old, "profile")  # (version 1 Datasets are still accepted)
    # an older Dataset without the version 3 entries is still valid as itself
    listed = states.parse_availability(ds.attrs["availability"])
    for name in ("eastward_wind", "northward_wind", "upward_wind"):
        listed.pop(name)
    older = ds.copy()
    older.attrs.update(format_version=2,
                       availability=states.format_availability(listed))
    validate(older, "profile")
    older.attrs["format_version"] = 3
    assert any("eastward_wind" in p for p in problems(older, "profile"))
    bad = ds.copy()
    bad.attrs["format_version"] = 4
    assert any("format_version" in p for p in problems(bad, "profile"))
    wind = ds.copy()
    wind.attrs["product"] = "hlos_wind"
    found = problems(wind, "profile")
    assert any("hlos_wind" in p for p in found)


def test_trajectory_needs_a_measured_variable(tmp_path):
    write_sondes(tmp_path, n_days=2)
    ds = load_trajectories("2020-01-02", "DWDsondes", file_path=tmp_path)
    stripped = ds.drop_vars([v for v in ds.data_vars if v.split("_flag")[0] in
                             ("temperature", "pressure", "eastward_wind",
                              "northward_wind")])
    assert any("needs at least one of" in p for p in problems(stripped, "trajectory"))


# ------------------------------------------- fixes after the review (2026-11-27)


def test_lims_profiles_from_the_next_days_file(tmp_path):
    # the 27 March file starts before 27 March: its first scan belongs to the 26th
    write_lims(tmp_path, "19790326", 1979, [
        (lims_header(0.0, 0.0, 1, 85, 1, 0, 0), lims_levels((220.0, 220.0, 220.0)))])
    write_lims(tmp_path, "19790327", 1979, [
        (lims_header(0.0, 0.0, 1, 85, 23, 0, 0), lims_levels((221.0, 221.0, 221.0))),
        (lims_header(0.0, 0.0, 2, 86, 1, 0, 0), lims_levels((222.0, 222.0, 222.0)))])
    ds = load_limb_sounders("1979-03-26", "LIMS", file_path=tmp_path,
                            date_warning=False)
    assert ds.sizes["profile"] == 2
    assert list(ds.temperature.values[:, 0]) == [220.0, 221.0]


def test_aeolus_duplicates_read_once(tmp_path):
    write_aeolus(tmp_path / "plain")
    write_aeolus(tmp_path / "copies", duplicate=True)
    plain, once = (load_limb_sounders("2019-01-10", "Aeolus", file_path=tmp_path / k)
                   for k in ("plain", "copies"))
    assert once.sizes == plain.sizes
    np.testing.assert_array_equal(once.hlos_wind.values, plain.hlos_wind.values)


def test_sondes_copies_of_a_file_read_once(tmp_path):
    path = write_sondes(tmp_path, n_days=3)
    copy = tmp_path / "1995"
    copy.mkdir()
    for name in os.listdir(path.parent):
        (copy / name).write_bytes((path.parent / name).read_bytes()[:-2000])
    with pytest.warns(UserWarning, match="more than one"):
        ds = load_trajectories("2020-01-02", "DWDsondes", file_path=tmp_path,
                               file_source=True)
    assert ds.sizes["flight"] == 2 and ds.original_files.size == 1
    assert "used 2020" in ds.attrs["multiple_matches"]
    validate(ds, "trajectory")
    repeated = ds.copy()
    repeated["flight_id"] = ("flight", np.array(["a", "a"]))
    assert any("repeated" in p for p in problems(repeated, "trajectory"))


def test_hlos_product_needs_version_2(tmp_path):
    write_aeolus(tmp_path)
    ds = load_limb_sounders("2019-01-10", "Aeolus", file_path=tmp_path)
    with pytest.warns(UserWarning, match="below 18 km"):  # (from the gridder)
        grid_limb_sounders(ds)
    ds.attrs["format_version"] = 1
    assert any("version 2" in p for p in problems(ds, "profile"))


# ------------------------------------------------------------ IAGOS, FAAM


def iagos_file(path, new=True, n=50):
    """An IAGOS flight departing 2019-03-18T16:40:00 (new: L2 3.1 style with
    validity flags and a package temperature; old: MOZAIC style)."""
    kind = "NETCDF4" if new else "NETCDF3_CLASSIC"
    with netCDF4.Dataset(path, "w", format=kind) as f:
        f.createDimension("UTC_time", n)
        t = f.createVariable("UTC_time", "f8", ("UTC_time",),
                             fill_value=0.0 if new else -9999.0)
        t.units = "seconds since 2019-03-18 00:00:00" + (" UTC" if new else "")
        t[:] = 60000 + 4.0 * np.arange(n)
        def var(name, value, flag=None):
            v = f.createVariable(name, "f8", ("UTC_time",), fill_value=-9999.0)
            v[:] = value
            if flag is not None and new:
                fv = f.createVariable(f"{name}_validity_flag", "i4", ("UTC_time",),
                                      fill_value=-9999)
                fv[:] = flag
        flags = np.zeros(n, dtype=int)
        flags[3], flags[4], flags[5] = 3, 2, 7  # erroneous, limited, missing
        var("lat", np.linspace(50, 52, n))
        var("lon", np.linspace(8, 10, n))
        var("baro_alt_AC", np.full(n, 10000.0))
        var("gps_alt_AC", np.full(n, 10100.0) if new else np.full(n, -9999.0))
        pres = np.full(n, 26500.0)
        pres[7] = -999900.0
        var("air_press_AC", pres, flags)
        var("air_temp_AC", np.full(n, 220.0), flags)
        var("air_temp_P1" if new else "air_temp_PM", np.full(n, 221.0), flags)
        var("zon_wind_AC", np.full(n, 30.0), flags)
        var("mer_wind_AC", np.full(n, -5.0), flags)
        f.flight_name = "2019031816400001"
        f.departure_UTC_time = "2019-03-18T16:40:00Z"
        f.departure_airport = "FRA, Frankfurt, Germany"
        f.arrival_airport = "CPT, Cape Town, South Africa"
        if new:
            f.platform = "Aircraft, IAGOS-01, MSN-304, D-AIGT, Lufthansa"
            f.file_version = "3.1.2"
        else:
            f.title = "Instrument-75, MOZAIC-05, A340, OE-LAG, Austrian"
            f.source = "IAGOS-MOZAIC"
            f.file_revision = "1.0 20191021"


def test_iagos_from_zip_and_folder(tmp_path):
    import zipfile
    work = tmp_path / "work"
    work.mkdir()
    iagos_file(work / "IAGOS_timeseries_2019031816400001_L2_3.1.2.nc4")
    with zipfile.ZipFile(tmp_path / "iagos.zip", "w") as archive:
        archive.write(work / "IAGOS_timeseries_2019031816400001_L2_3.1.2.nc4",
                      "TimeSeries/iagos_2019/IAGOS_timeseries_2019031816400001_L2_3.1.2.nc4")
    (tmp_path / "zip").mkdir()
    (tmp_path / "iagos.zip").rename(tmp_path / "zip" / "iagos.zip")
    from_zip = load_trajectories("2019-03-18", "IAGOS", file_path=tmp_path / "zip",
                                 additional_vars=["air_temp_AC"])
    from_folder = load_trajectories("2019-03-18", "IAGOS", file_path=work)
    with warnings.catch_warnings():  # (zip and an unzipped copy: no warning)
        warnings.simplefilter("error")
        both = load_trajectories("2019-03-18", "IAGOS", file_path=tmp_path)
    assert both.sizes["flight"] == 1 and both.attrs["multiple_matches"] == ""
    validate(from_zip, "trajectory")
    np.testing.assert_array_equal(from_zip.temperature.values,
                                  from_folder.temperature.values)
    ds = from_zip
    assert ds.sizes["flight"] == 1 and ds.flight_id.values[0] == "2019031816400001"
    assert ds.platform_id.values[0] == "D-AIGT"
    assert ds.temperature_source.values[0] == "air_temp_P1"
    assert ds.altitude_source.values[0] == "gps_alt_AC"
    assert ds.altitude.values[0, 0] == pytest.approx(10.1)
    assert ds.pressure.values[0, 0] == pytest.approx(265.0)
    assert np.isnan(ds.pressure.values[0, 7])  # (-999900 Pa)
    t = ds.temperature.values[0]
    assert t[0] == 221.0 and t[4] == 221.0  # (limited: kept)
    assert np.isnan(t[3]) and np.isnan(t[5])  # (erroneous, missing: removed)
    assert states.has_state(ds.temperature_flag.values[0], "instrument_flag")[3]
    assert str(ds.time.values[0, 1]) == "2019-03-18T16:40:04.000000"
    assert ds.air_temp_AC.values[0, 0] == 220.0
    assert ds.departure_airport.values[0].startswith("FRA")
    none = load_trajectories("2019-03-20", "IAGOS", file_path=tmp_path / "zip",
                             date_warning=False)
    assert none.sizes["flight"] == 0


def test_iagos_bad_positions_are_nan(tmp_path):
    # a synthetic IAGOS flight with a latitude of 95 and a longitude of -999:
    # the loader's output validates, NaN positions there with bad_geolocation
    path = tmp_path / "IAGOS_timeseries_2019031816400001_L2_3.1.2.nc4"
    iagos_file(path)
    with netCDF4.Dataset(path, "a") as f:
        lat, lon = f["lat"][:], f["lon"][:]
        lat[10], lon[20] = 95.0, -999.0
        f["lat"][:], f["lon"][:] = lat, lon
    ds = load_trajectories("2019-03-18", "IAGOS", file_path=tmp_path)
    validate(ds, "trajectory")
    for k in (10, 20):
        assert np.isnan(ds.latitude.values[0, k])
        assert np.isnan(ds.longitude.values[0, k])
        assert states.has_state(ds.temperature_flag.values[0, k], "bad_geolocation")
    assert np.isfinite(ds.altitude.values[0, [10, 20]]).all()  # (others unchanged)


def test_iagos_copies_zip_backup_and_versions(tmp_path):
    import zipfile
    work = tmp_path / "work"
    work.mkdir()
    a = work / "IAGOS_timeseries_2019031816400001_L2_3.1.2.nc4"
    b = work / "IAGOS_timeseries_2019031816400002_L2_3.1.2.nc4"
    iagos_file(a)
    iagos_file(b)
    with netCDF4.Dataset(b, "a") as f:
        f.flight_name = "2019031816400002"
    data = tmp_path / "IAGOS"
    data.mkdir()
    with zipfile.ZipFile(data / "iagos.zip", "w") as archive:
        for path in (a, b):
            archive.write(path, f"TimeSeries/iagos_2019/{path.name}")
    # flight 01 unzipped beside the archive as a newer version with other
    # values; flight 02 only in the archive
    unzipped = data / "TimeSeries" / "iagos_2019"
    unzipped.mkdir(parents=True)
    newer = unzipped / "IAGOS_timeseries_2019031816400001_L2_3.2.0.nc4"
    iagos_file(newer)
    with netCDF4.Dataset(newer, "a") as f:
        f["air_temp_P1"][0] = 230.0
        f.file_version = "3.2.0"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ds = load_trajectories("2019-03-18", "IAGOS", file_path=data)
    assert ds.sizes["flight"] == 2
    assert sorted(ds.flight_id.values) == ["2019031816400001", "2019031816400002"]
    one = int(np.flatnonzero(ds.flight_id.values == "2019031816400001")[0])
    assert ds.temperature.values[one, 0] == 230.0  # (the unzipped copy)
    assert ds.attrs["multiple_matches"] == ""
    # two unzipped versions of a flight: the newest, recorded
    older = unzipped / "IAGOS_timeseries_2019031816400001_L2_3.1.2.nc4"
    iagos_file(older)
    with pytest.warns(UserWarning, match="more than one"):
        ds = load_trajectories("2019-03-18", "IAGOS", file_path=data)
    one = int(np.flatnonzero(ds.flight_id.values == "2019031816400001")[0])
    assert ds.temperature.values[one, 0] == 230.0
    assert "3.2.0" in ds.attrs["multiple_matches"]


def test_iagos_old_files(tmp_path):
    iagos_file(tmp_path / "IAGOS_timeseries_2019031816400001.nc", new=False)
    ds = load_trajectories("2019-03-18", "IAGOS", file_path=tmp_path)
    validate(ds, "trajectory")
    assert ds.temperature_source.values[0] == "air_temp_PM"
    assert ds.altitude_source.values[0] == "baro_alt_AC"  # (no GPS altitude)
    assert ds.altitude.values[0, 0] == pytest.approx(10.0)
    assert ds.platform_id.values[0] == "OE-LAG"
    assert np.all(np.isfinite(ds.temperature.values[0]))  # (no flags: no screening)


def faam_file(path, n=4):
    with netCDF4.Dataset(path, "w") as f:
        f.createDimension("Time", n)
        f.createDimension("sps32", 32)
        t = f.createVariable("Time", "i4", ("Time",), fill_value=-9999)
        t.units = "seconds since 2025-07-09 00:00:00 +0000"
        t[:] = 36000 + np.arange(n)
        def var(name, value, flagged=None):
            v = f.createVariable(name, "f4", ("Time", "sps32"), fill_value=-9999.0)
            v[:] = value
            fl = f.createVariable(f"{name}_FLAG", "i1", ("Time", "sps32"))
            fl[:] = 0 if flagged is None else flagged
        ramp = np.tile(np.arange(32.0), (n, 1))
        var("LAT_GIN", 50 + 0 * ramp)
        var("LON_GIN", -1 + 0 * ramp)
        var("ALT_GIN", 5000 + 0 * ramp)
        var("PALT_RVS", 4900 + 0 * ramp)
        var("PS_RVSM", 540 + 0 * ramp)
        flagged = np.zeros((n, 32), dtype=int)
        flagged[1, :16] = 4  # (in cloud: half of second 1)
        flagged[2, :] = 1  # (all of second 2)
        var("TAT_DI_R", 260 + ramp, flagged)
        var("U_C", 10 + 0 * ramp)
        var("V_C", 0 * ramp)
        var("W_C", 0.1 + 0 * ramp)
        f.flight_number = "c999"
        f.platform = "FAAM BAe-146-301 Atmospheric Research Aircraft"
        f.time_coverage_start = "2025-07-09T10:00:00Z"
        f.revision_number = "0"
        f.processing_software_version = "25.0.0"


def test_faam_rates_and_flags(tmp_path):
    faam_file(tmp_path / "core_faam_20250709_v005_r0_c999.nc")
    ds = load_trajectories("2025-07-09", "FAAM", file_path=tmp_path,
                           additional_vars=["PALT_RVS"])
    validate(ds, "trajectory")
    assert ds.attrs["sample_rate"] == "1hz" and ds.sizes["sample"] == 4
    t = ds.temperature.values[0]
    assert t[0] == pytest.approx(260 + 15.5)  # (mean of 0..31)
    assert t[1] == pytest.approx(260 + 23.5)  # (mean of the unflagged 16..31)
    assert np.isnan(t[2])
    assert states.has_state(ds.temperature_flag.values[0], "instrument_flag")[2]
    assert ds.altitude.values[0, 0] == pytest.approx(5.0)
    assert ds.upward_wind.values[0, 0] == pytest.approx(0.1, abs=1e-6)
    assert str(ds.time.values[0, 0])[:23] == "2025-07-09T10:00:00.484"
    full = load_trajectories("2025-07-09", "FAAM", file_path=tmp_path,
                             sample_rate="full")
    validate(full, "trajectory")
    assert full.sizes["sample"] == 128
    assert full.temperature.values[0, 5] == 265.0
    assert np.isnan(full.temperature.values[0, 32 + 3])  # (flagged sample)
    assert np.isfinite(full.temperature.values[0, 32 + 20])
    # (1/32 s; a datenum resolves about 10 us today, hence the tolerance)
    step = np.diff(full.time.values[0, :3]).astype("timedelta64[us]").astype(int)
    assert np.all(np.abs(step - 31250) <= 20)
    with pytest.raises(TypeError, match="sample_rate"):
        load_trajectories("2019-03-18", "IAGOS", file_path=tmp_path, sample_rate="full")
    with pytest.raises(TypeError, match="stations"):
        load_trajectories("2025-07-09", "FAAM", file_path=tmp_path, stations=1)


def test_iagos_review_fixes(tmp_path):
    import zipfile
    # a flight whose package temperature is all flagged erroneous: the
    # aircraft's is used
    work = tmp_path / "work"
    work.mkdir()
    path = work / "IAGOS_timeseries_2019031816400001_L2_3.1.2.nc4"
    iagos_file(path)
    with netCDF4.Dataset(path, "a") as f:
        f["air_temp_P1_validity_flag"][:] = 3
    ds = load_trajectories("2019-03-18", "IAGOS", file_path=work)
    assert ds.temperature_source.values[0] == "air_temp_AC"
    assert ds.temperature.values[0, 0] == 220.0
    # copies of a flight on another day are not reported for this day
    other = work / "IAGOS_timeseries_2019010100000001_L2_3.1.2.nc4"
    iagos_file(other)
    with zipfile.ZipFile(tmp_path / "iagos.zip", "w") as archive:
        for folder in ("iagos_2018", "iagos_2019"):
            archive.write(other, f"TimeSeries/{folder}/{other.name}")
        archive.write(path, f"TimeSeries/iagos_2019/{path.name}")
    (tmp_path / "zip").mkdir()
    (tmp_path / "iagos.zip").rename(tmp_path / "zip" / "iagos.zip")
    ds = load_trajectories("2019-03-18", "IAGOS", file_path=tmp_path / "zip")
    assert ds.attrs["multiple_matches"] == ""
    with pytest.raises(TypeError, match="sample_rate"):
        load_trajectories("2019-03-18", "IAGOS", file_path=work, sample_rate="FULL")
    assert load_trajectories("2019-03-18", "IAGOS", file_path=work,
                             sample_rate="1HZ").sizes["flight"] == 1


def test_faam_review_fixes(tmp_path):
    faam_file(tmp_path / "core_faam_20250709_v005_r0_c999.nc")
    with netCDF4.Dataset(tmp_path / "core_faam_20250709_v005_r0_c999.nc", "a") as f:
        f.createDimension("sps20", 20)
        v = f.createVariable("X20", "f4", ("Time", "sps20"), fill_value=-9999.0)
        v[:] = 1.0
        f["LAT_GIN_FLAG"][0, :] = 1  # (no position for second 0)
    with pytest.raises(ValueError, match="20 Hz"):
        load_trajectories("2025-07-09", "FAAM", file_path=tmp_path, sample_rate="full",
                          additional_vars=["X20"])
    ds = load_trajectories("2025-07-09", "FAAM", file_path=tmp_path,
                           additional_vars=["X20"])
    assert ds.X20.values[0, 0] == 1.0  # (1 Hz: any rate)
    assert np.isnan(ds.latitude.values[0, 0]) and ds.latitude.values[0, 1] == 50.0
    full = load_trajectories("2025-07-09", "FAAM", file_path=tmp_path,
                             sample_rate="full")
    assert np.all(np.isnan(full.latitude.values[0, :32]))
    # a second revision of the flight: the highest is read
    faam_file(tmp_path / "core_faam_20250709_v005_r1_c999.nc")
    with pytest.warns(UserWarning, match="more than one"):
        ds = load_trajectories("2025-07-09", "FAAM", file_path=tmp_path,
                               file_source=True)
    assert ds.sizes["flight"] == 1
    assert ds.original_files.values[0] == "core_faam_20250709_v005_r1_c999.nc"
    # a newer core version beats a higher revision of an older one
    faam_file(tmp_path / "core_faam_20250709_v006_r0_c999.nc")
    with pytest.warns(UserWarning, match="more than one"):
        ds = load_trajectories("2025-07-09", "FAAM", file_path=tmp_path,
                               file_source=True)
    assert ds.original_files.values[0] == "core_faam_20250709_v006_r0_c999.nc"


def test_aircraft_scale_factor_applied(tmp_path):
    # (the readers switch automatic scaling off; real files have scale 1)
    (tmp_path / "iagos").mkdir()
    path = tmp_path / "iagos" / "IAGOS_timeseries_2019031816400001_L2_3.1.2.nc4"
    iagos_file(path)
    plain = load_trajectories("2019-03-18", "IAGOS", file_path=tmp_path / "iagos")
    with netCDF4.Dataset(path, "a") as f:
        f.set_auto_maskandscale(False)
        f["zon_wind_AC"][10] = -10000.0  # (a stored value, not fill, once packed)
        f["air_temp_P1"].setncattr("scale_factor", 1.0)
        f["zon_wind_AC"].setncattr("scale_factor", 0.5)
        f["zon_wind_AC"].setncattr("add_offset", 2.0)
    ds = load_trajectories("2019-03-18", "IAGOS", file_path=tmp_path / "iagos")
    np.testing.assert_array_equal(ds.temperature.values, plain.temperature.values)
    good = np.isfinite(plain.eastward_wind.values)
    good[0, 10] = False
    np.testing.assert_array_equal(ds.eastward_wind.values[good],
                                  plain.eastward_wind.values[good] * 0.5 + 2.0)
    assert ds.eastward_wind.values[0, 10] == -4998.0
    (tmp_path / "faam").mkdir()
    path = tmp_path / "faam" / "core_faam_20250709_v005_r0_c999.nc"
    faam_file(path)
    plain = load_trajectories("2025-07-09", "FAAM", file_path=tmp_path / "faam")
    with netCDF4.Dataset(path, "a") as f:
        f["U_C"].setncattr("scale_factor", 0.5)
    ds = load_trajectories("2025-07-09", "FAAM", file_path=tmp_path / "faam")
    good = np.isfinite(plain.eastward_wind.values)
    np.testing.assert_allclose(ds.eastward_wind.values[good],
                               plain.eastward_wind.values[good] * 0.5, rtol=1e-12)
    np.testing.assert_array_equal(ds.temperature.values, plain.temperature.values)


def test_iagos_file_without_pressure_altitude_or_winds(tmp_path):
    # no variable but the time is assumed present
    path = tmp_path / "IAGOS_timeseries_2019031816400001_L2_3.1.2.nc4"
    with netCDF4.Dataset(path, "w") as f:
        f.createDimension("UTC_time", 5)
        t = f.createVariable("UTC_time", "f8", ("UTC_time",), fill_value=0.0)
        t.units = "seconds since 2019-03-18 00:00:00 UTC"
        t[:] = 60000 + 4.0 * np.arange(5)
        for name, value in (("lat", 50.0), ("lon", 8.0), ("air_temp_AC", 220.0)):
            f.createVariable(name, "f8", ("UTC_time",), fill_value=-9999.0)[:] = value
        f.flight_name = "2019031816400001"
        f.departure_UTC_time = "2019-03-18T16:40:00Z"
        f.file_version = "3.1.2"
    ds = load_trajectories("2019-03-18", "IAGOS", file_path=tmp_path)
    validate(ds, "trajectory")
    assert ds.sizes["flight"] == 1 and np.all(ds.temperature.values == 220.0)
    for name in ("pressure", "eastward_wind", "northward_wind", "altitude"):
        assert np.all(np.isnan(ds[name].values))
    assert ds.altitude_source.values[0] == "none"
    assert ds.temperature_source.values[0] == "air_temp_AC"
    # only a package temperature, every value flagged erroneous, and only a
    # GPS altitude, all flagged: kept as the source (not "none"), flagged
    with netCDF4.Dataset(path, "w") as f:
        f.createDimension("UTC_time", 5)
        t = f.createVariable("UTC_time", "f8", ("UTC_time",), fill_value=0.0)
        t.units = "seconds since 2019-03-18 00:00:00 UTC"
        t[:] = 60000 + 4.0 * np.arange(5)
        for name, value in (("lat", 50.0), ("lon", 8.0), ("air_temp_P1", 221.0),
                            ("gps_alt_AC", 10100.0)):
            f.createVariable(name, "f8", ("UTC_time",), fill_value=-9999.0)[:] = value
        for name in ("air_temp_P1", "gps_alt_AC"):
            f.createVariable(f"{name}_validity_flag", "i4", ("UTC_time",))[:] = 3
        f.flight_name = "2019031816400001"
        f.departure_UTC_time = "2019-03-18T16:40:00Z"
        f.file_version = "3.1.2"
    ds = load_trajectories("2019-03-18", "IAGOS", file_path=tmp_path)
    assert ds.temperature_source.values[0] == "air_temp_P1"
    assert ds.altitude_source.values[0] == "gps_alt_AC"
    assert np.all(np.isnan(ds.temperature.values))
    assert np.all(states.has_state(ds.temperature_flag.values, "instrument_flag"))
    kept = load_trajectories("2019-03-18", "IAGOS", file_path=tmp_path,
                             keep_outliers=True)
    assert np.all(kept.temperature.values == 221.0)
    # flagged altitudes are NaN even so: a coordinate has no flag to carry
    # the state (as FAAM's flagged positions; since 2026-11-28)
    assert np.all(np.isnan(kept.altitude.values))


# ------------------------------- versions, availability, records (2026-11-27b)


def _iagos_copy(path, temp, version=None, modified=None):
    """An IAGOS flight file with temperature temp (and its stated dates)."""
    iagos_file(path)
    with netCDF4.Dataset(path, "a") as f:
        f["air_temp_P1"][:] = temp
        if version is not None:
            f.file_version = version
        if modified is not None:
            f.date_modified = modified


def test_iagos_newest_version_then_date_then_unzipped(tmp_path):
    import zipfile
    work = tmp_path / "work"
    work.mkdir()
    data = tmp_path / "IAGOS"
    unzipped = data / "TimeSeries" / "iagos_2019"
    unzipped.mkdir(parents=True)
    stem = "IAGOS_timeseries_2019031816400001_L2_"
    member = f"TimeSeries/iagos_2019/{stem}3.2.0.nc4"
    # (1) a newer version in the zip beats an older unzipped copy (recorded)
    _iagos_copy(work / f"{stem}3.2.0.nc4", 232.0, "3.2.0")
    with zipfile.ZipFile(data / "iagos.zip", "w") as archive:
        archive.write(work / f"{stem}3.2.0.nc4", member)
    _iagos_copy(unzipped / f"{stem}3.1.2.nc4", 231.0)
    with pytest.warns(UserWarning, match="more than one"):
        ds = load_trajectories("2019-03-18", "IAGOS", file_path=data)
    assert ds.temperature.values[0, 0] == 232.0
    assert "3.2.0" in ds.attrs["multiple_matches"]
    # (2) the same version: the later date stated in the file wins, even zipped
    (unzipped / f"{stem}3.1.2.nc4").unlink()
    _iagos_copy(unzipped / f"{stem}3.2.0.nc4", 233.0, "3.2.0", "2023-03-03T14:37:51Z")
    with zipfile.ZipFile(data / "iagos.zip", "w") as archive:
        _iagos_copy(work / f"{stem}3.2.0.nc4", 234.0, "3.2.0", "2024-01-01T00:00:00Z")
        archive.write(work / f"{stem}3.2.0.nc4", member)
    with pytest.warns(UserWarning, match="more than one"):
        ds = load_trajectories("2019-03-18", "IAGOS", file_path=data)
    assert ds.temperature.values[0, 0] == 234.0
    # (3) the same version and date: unzipped first, silently (the archive's
    # backup)
    with zipfile.ZipFile(data / "iagos.zip", "w") as archive:
        _iagos_copy(work / f"{stem}3.2.0.nc4", 235.0, "3.2.0", "2023-03-03T14:37:51Z")
        archive.write(work / f"{stem}3.2.0.nc4", member)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ds = load_trajectories("2019-03-18", "IAGOS", file_path=data)
    assert ds.temperature.values[0, 0] == 233.0 and ds.attrs["multiple_matches"] == ""


def test_newest_version_in_file_names(tmp_path):
    from atmosgw.curate.obs._common import choose_file
    from atmosgw.curate.obs._limb_tools import VERSION_IN_NAME, newest_version
    cases = {
        "HIRDLS": ["HIRDLS-Aura_L2_v06-00-00-c01_2007d001.he5",
                   "HIRDLS-Aura_L2_v07-00-20-c01_2007d001.he5"],
        "SABER": ["SABER_Temp_O3_H2O_January2007_v2.0.nc",
                  "SABER_Temp_O3_H2O_January2007_v2.07.nc"],
        "MIPAS": ["mipas_envisat_20070102_nom_oxf_v1.40.nc",
                  "mipas_envisat_20070102_nom_oxf_v1.5.nc"],
        "SOFIE": ["SOFIE_Level2_2007135_01.2.nc", "SOFIE_Level2_2007135_01.3.nc"],
    }
    for instrument, names in cases.items():
        folder = tmp_path / instrument
        (folder / "a").mkdir(parents=True)
        (folder / "b").mkdir()
        # the newer version is second in search order, so MATLAB would take
        # the older one
        paths = [str(folder / "a" / names[0]), str(folder / "b" / names[1])]
        for path in paths:
            open(path, "w").close()
        info = {"path": str(folder), "record": {"multiple_matches": []}}
        chosen = choose_file(paths, info, "day",
                             newest_version(VERSION_IN_NAME[instrument]))
        newest = paths[0] if instrument == "MIPAS" else paths[1]  # (1.40 > 1.5)
        assert chosen == newest, instrument
        assert len(info["record"]["multiple_matches"]) == 1
        # equal versions (the same name in two folders), or names with no
        # version: the first in the order given, as MATLAB
        same = str(folder / "b" / names[0])
        plain = [str(folder / sub / "x_2007d001.nc") for sub in ("b", "a")]
        for path in [same, *plain]:
            open(path, "w").close()
        prefer = newest_version(VERSION_IN_NAME[instrument])
        assert choose_file([same, paths[0]], info, "day", prefer) == same
        assert choose_file([paths[0], same], info, "day", prefer) == paths[0]
        assert choose_file(plain, info, "day", prefer) == plain[0]
        # a name with a version beats one without, wherever it comes
        assert choose_file([plain[0], paths[0]], info, "day", prefer) == paths[0]


def test_measured_quantities_always_listed(tmp_path):
    from test_nadir_known import D, seconds, write_granule
    write_granule(tmp_path / "airs", 53, seconds(53))
    swath = load_nadir_sounders(None, "AIRS", granules=[(D, 53)],
                                file_path=tmp_path / "airs")
    assert swath.attrs["format_version"] == 2
    assert availability(swath, "pressure") == "not_in_files"
    for name in ("eastward_wind", "northward_wind", "upward_wind"):
        assert availability(swath, name) == "not_measured"
    write_romex(tmp_path / "romex")
    limb = load_limb_sounders("2022-10-15", "ROMEX", file_path=tmp_path / "romex")
    assert availability(limb, "upward_wind") == "not_measured"
    write_aeolus(tmp_path / "aeolus")
    wind = load_limb_sounders("2019-01-10", "Aeolus", file_path=tmp_path / "aeolus")
    validate(wind, "profile")
    assert wind.sizes["profile"] > 0
    assert "instrument_flag: observations with ray_valid 0" in \
        wind.hlos_wind.attrs["comment"]
    assert availability(wind, "temperature") == "not_measured"
    write_sondes(tmp_path / "sondes", n_days=2)
    sondes = load_trajectories("2020-01-02", "DWDsondes", file_path=tmp_path / "sondes")
    assert availability(sondes, "upward_wind") == "not_measured"
    # an older swath (version 1, no such entries) is still valid
    listed = states.parse_availability(swath.attrs["availability"])
    for name in ("pressure", "eastward_wind", "northward_wind", "upward_wind"):
        listed.pop(name)
    old = swath.copy()
    old.attrs.update(format_version=1, availability=states.format_availability(listed))
    validate(old, "swath")


def test_screening_rules_in_comments_and_empty_files_recorded(tmp_path):
    write_romex(tmp_path / "romex")
    ds = load_limb_sounders("2022-10-15", "ROMEX", file_path=tmp_path / "romex")
    assert "instrument_flag: profiles the file marks is_bad" in \
        ds.temperature.attrs["comment"]
    assert "is_bad" in ds.pressure.attrs["comment"]
    (tmp_path / "iagos").mkdir()
    iagos_file(tmp_path / "iagos" / "IAGOS_timeseries_2019031816400001_L2_3.1.2.nc4")
    flights = load_trajectories("2019-03-18", "IAGOS", file_path=tmp_path / "iagos")
    for name in ("temperature", "pressure", "eastward_wind", "northward_wind"):
        assert "instrument_flag: validity flag 3" in flights[name].attrs["comment"]
    # a ROMEX file whose temperatures for the day are all missing
    with netCDF4.Dataset(tmp_path / "romex" / "romex_testrmx_100m_v1a.nc", "a") as f:
        f["temp"][:] = np.nan
    with pytest.warns(UserWarning):
        empty = load_limb_sounders("2022-10-15", "ROMEX", file_path=tmp_path / "romex")
    assert "romex_testrmx_100m_v1a.nc" in empty.attrs["files_without_data"]
    # an Aeolus month file whose winds that day are all fill values
    folder = tmp_path / "aeolus"
    write_aeolus(folder)
    with netCDF4.Dataset(folder / "Aeolus_L2B_monthly_2019_01.nc", "a") as f:
        f["ray_hlos"][:] = 32767
    with pytest.warns(UserWarning):
        empty = load_limb_sounders("2019-01-10", "Aeolus", file_path=folder)
    assert "Aeolus_L2B_monthly_2019_01.nc" in empty.attrs["files_without_data"]
    # LIMS: a file of the requested day without temperatures is recorded; the
    # same file read only as the day after a request is not
    lims = tmp_path / "lims"
    write_lims(lims, "19790325", 1979, [
        (lims_header(0.0, 0.0, 1, 84, 1, 0, 0), lims_levels((220.0, 220.0, 220.0)))])
    write_lims(lims, "19790326", 1979, [
        (lims_header(0.0, 0.0, 1, 85, 1, 0, 0), lims_levels((1e24, 1e24, 1e24)))])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        on_day = load_limb_sounders("1979-03-26", "LIMS", file_path=lims)
        day_before = load_limb_sounders("1979-03-25", "LIMS", file_path=lims)
    assert "LIMS_2_19790326_V6.ASCII" in on_day.attrs["files_without_data"]
    assert day_before.attrs.get("files_without_data", "") == ""
    assert day_before.sizes["profile"] == 1


def test_list_stations(tmp_path):
    import atmosgw as gw
    write_sondes(tmp_path)
    table = gw.list_stations("DWDsondes", file_path=tmp_path)
    assert list(table["station_id"]) == ["01234"]
    assert table["name"][0] == "Teststadt"
    assert (table["latitude"][0], table["longitude"][0]) == (50.0, 10.0)
    assert str(table["first_day"][0])[:10] == "2020-01-01"
    assert str(table["last_day"][0])[:10] == "2020-12-31"
    with pytest.raises(ValueError):
        gw.list_stations("IAGOS", file_path=tmp_path)


def write_ukmo_sonde(root, station, year, stamp, suffix, position, minute=15, n=30):
    """A synthetic Vaisala edited-data file: wind from the west at 10 m/s; the
    25 standard-level records are junk."""
    from atmosgw.curate.obs._traj_ukmo_sondes import _RECORD
    folder = root / str(year) / station
    folder.mkdir(parents=True, exist_ok=True)
    ident = np.zeros(98, "<i2")
    ident[2:6] = 3, 808, round(position[0] * 100), round(position[1] * 100)
    ident[21] = minute
    rows = np.zeros(25 + n, _RECORD)
    rows["T"] = 9999
    data = rows[25:]
    data["time"] = 2 * np.arange(n)
    data["Pscl"], data["T"], data["RH"] = round(4096 * np.log(500)), 2500, 80
    data["u"], data["Height"] = -1000, 100 + 10 * np.arange(n) - 30000
    data["Lat"], data["Lon"] = ident[4], ident[5] + np.arange(n)
    data["T"][5] = data["Lat"][6] = -32768
    head = b"(C) Vaisala 2.01".ljust(20, b"\0") + np.array(
        [196, 8087, n, 13, 2, 40], "<i2").tobytes() + b"\1".ljust(18, b"\0")
    (folder / f"metoffice-radiosonde_{station}_{stamp}{suffix}").write_bytes(
        head + ident.tobytes() + bytes(8087) + rows.tobytes())


def test_ukmo_sondes(tmp_path):
    import atmosgw as gw
    write_ukmo_sonde(tmp_path, "camborne", 2000, "2000040111", ".edt", (50.21, -5.32))
    # named 2020, flown in 2000; the header's station position has the wrong signs
    write_ukmo_sonde(tmp_path, "mount-pleasant", 2000, "2020040123", ".edt",
                     (51.81, 58.44))
    ds = load_trajectories("2000-04-01", "UKMOsondes", file_path=tmp_path,
                           additional_vars=["RH"])
    validate(ds, "trajectory")
    assert list(ds.platform_name.values) == ["camborne", "mount-pleasant"]
    assert ds.platform_id.values[0] == "03808"
    assert str(ds.time.values[0, 3])[:19] == "2000-04-01T11:15:06"
    assert str(ds.start_time.values[1])[:19] == "2000-04-01T23:15:00"
    assert ds.altitude.values[0, 2] == pytest.approx(0.12)
    assert ds.pressure.values[0, 0] == pytest.approx(500, rel=2e-4)
    assert ds.temperature.values[0, 0] == 250 and np.isnan(ds.temperature.values[0, 5])
    assert ds.eastward_wind.values[0, 0] == 10 and ds.northward_wind.values[0, 0] == 0
    assert ds.RH.values[0, 0] == 80 and np.isnan(ds.latitude.values[0, 6])
    # moved to the Falklands, drifting east as in the file
    np.testing.assert_allclose(ds.latitude.values[1, 0], -51.81, atol=1e-9)
    np.testing.assert_allclose(ds.longitude.values[1, [0, 10]], [-58.44, -58.34],
                               atol=1e-9)
    for station in (3808, "Camborne"):
        one = load_trajectories("2000-04-01", "UKMOsondes", file_path=tmp_path,
                                stations=station)
        assert "camborne" in one.platform_name.values
    write_ukmo_sonde(tmp_path, "03022", 1996, "1996070612", ".edt", (57.42, -7.40))
    numbered = load_trajectories("1996-07-06", "UKMOsondes", file_path=tmp_path,
                                 stations="south-uist")
    assert list(numbered.platform_name.values) == ["south-uist"]
    table = gw.list_stations("UKMOsondes", file_path=tmp_path)
    assert list(table["name"]) == ["camborne", "mount-pleasant", "south-uist"]
    assert table["latitude"][1] == -51.81


def test_bas_sondes(tmp_path):
    write_ukmo_sonde(tmp_path, "halley", 2005, "2005040111", ".edt", (-75.58, -26.57))
    path = next(tmp_path.rglob("*.edt"))
    path.rename(path.with_name("radiosonde_halley_2005040111.edt"))
    ds = load_trajectories("2005-04-01", "BASsondes", file_path=tmp_path)
    validate(ds, "trajectory")
    assert list(ds.platform_name.values) == ["halley"]
    np.testing.assert_allclose(ds.latitude.values[0, 0], -75.58)


def test_ukmo_sondes_tsv_preferred_to_spf(tmp_path):
    write_ukmo_sonde(tmp_path, "watnall", 2019, "20190201231503", ".spf",
                     (53.01, -1.25))
    names = ("time Pscl T RH v u Height P TD MR DD FF AZ Range Lon Lat SpuKey UsrKey "
             "RadarH").split()
    values = [("0.00 28241 279.83 90 2.39 0.24 142 987.04 278.32 5.61 186 2.40 -32768 "
               "0 -1.25 53.01 0 0 -32768").split(),
              ("2.00 28235 -32768 91 2.76 -0.97 153 985.76 278.41 5.65 161 2.92 63 7 "
               "-1.25 53.01 0 0 -32768").split()]
    (tmp_path / "2019" / "watnall" / "metoffice-vaisala-rs41-sg-radiosonde_watnall_"
     "20190201231504_autosonde-launch.tsv").write_text(
        "\nStation:       03354 Watnall\nRS type:      RS41-SG\n\n"
        + "\n".join("\t".join(row) for row in [names, *values]) + "\n")
    ds = load_trajectories("2019-02-01", "UKMOsondes", file_path=tmp_path)
    assert ds.sizes["flight"] == 1 and ds.platform_type.values[0] == "RS41-SG"
    assert str(ds.start_time.values[0])[:19] == "2019-02-01T23:15:04"  # (spf: 03)
    assert ds.temperature.values[0, 0] == 279.83
    assert np.isnan(ds.temperature.values[0, 1])
    assert ds.northward_wind.values[0, 0] == 2.39  # (tsv winds are already "towards")


def write_us_sonde(path, wind=10.0, sonde=87, n=400, spike=None):
    """A synthetic US B-BUFR file (tables, then compressed messages): launched at
    23:15:30 on 2020-01-31, drifting east at 10 m/s; the last 20 s descend.
    spike: a sample whose height is 30 km and failed quality control."""
    import gzip

    from atmosgw.curate.obs._traj_us_sondes import _EXPECTED
    table, width = {}, 32

    def key(name):  # (every element: 32 bits, scale 2, reference -1e6)
        return table.setdefault(name, f"0{len(table) // 200 + 1:02d}"
                                      f"{len(table) % 200 + 1:03d}")

    def message(category, kind, count, keys, body):
        codes = b"".join(((int(k[0]) << 14) + (int(k[1:3]) << 8) + int(k[3:]))
                         .to_bytes(2, "big") for k in keys)
        one = bytes([0, 0, 18, 0, 0, 0, 0, 0, category, kind, *[0] * 8])
        three = (8 + len(codes)).to_bytes(3, "big")
        three += bytes([0, *divmod(count, 256), 192])
        four = (len(body) + 4).to_bytes(3, "big") + b"\0" + body
        rest = one + three + codes + b"\0" + four + b"7777"
        return b"BUFR" + (len(rest) + 8).to_bytes(3, "big") + b"\3" + rest

    def pack(columns):
        bits = ""
        for values in columns:
            if isinstance(values, bytes):
                bits += "".join(f"{b:08b}" for b in values) + "0" * 6
                continue
            raw = [2**width - 1 if np.isnan(v) else round(v * 100) + 10**6
                   for v in values]
            # (missing as base + increment = all ones, as in some recent files)
            bits += f"{0:032b}{33:06b}" + "".join(f"{r:033b}" for r in raw)
        bits += "0" * (-len(bits) % 8)
        return int(bits, 2).to_bytes(len(bits) // 8, "big")

    second = np.arange(n, dtype=float)
    at = 23 * 3600 + 15 * 60 + 30 + second
    day, at = at // 86400, at % 86400
    ones = np.ones(n)
    when = [2020 * ones, 1 + day, 31 - 30 * day, at // 3600, at // 60 % 60, at % 60]
    launch = [x[0] * ones for x in when]
    height = 100 + 5 * np.minimum(second, 2 * (n - 21) - second)
    temperature = 280 - 0.01 * second
    temperature[5] = np.nan
    quality = np.where(second == 7, 3.0, 0.0)
    height_quality = 0 * ones
    if spike is not None:
        height[spike], height_quality[spike] = 30000.0, 3.0
    values = {23: {3: sonde * ones, 11: 40 * ones, 12: -100 * ones,
                   27: 90000 - 50 * second, 30: 50 * ones, 34: temperature + 1,
                   38: temperature, 39: quality,
                   41: 270 * ones, 44: height, 45: height_quality},
              24: {22: 40 * ones, 25: -100 + np.round(second * 10 / 85180, 2),
                   28: height, 31: wind * ones, 34: 0 * ones}}
    body, sequences = b"", {}
    head = [("ICLX", b"KXYZ"), ("ICLX", b"KABC"),
            ("WMOB", ones[:1] * 72), ("WMOS", ones[:1] * 5),
            *zip(("YEAR", "MNTH", "DAYS", "HOUR", "MINU", "SECO"),
                 (x[:1] for x in launch), strict=True),
            ("CLATH", 40 * ones[:1]), ("CLONH", -100 * ones[:1])]
    messages = [(19, 1, head)]
    for kind, size in ((23, 47), (24, 37)):
        columns = []
        for k in range(size):
            column = (launch[k - 5] if 5 <= k <= 10 else when[k - 16] if 16 <= k <= 21
                      else values[kind].get(k, 0 * ones))
            columns.append((_EXPECTED[kind].get(k, "OTHER"), column))
        messages.append((kind, n, columns))
    for kind, count, columns in messages:
        sequences[f"3090{kind}"] = [key(name) for name, _ in columns]
        body += message(2, kind, count, [f"3090{kind}"], pack([v for _, v in columns]))
    text = bytes([0, len(table)])
    for name, k in table.items():
        is_text = name == "ICLX"
        text += (k + name.ljust(64) + ("CCITT IA5" if is_text else "NUMERIC").ljust(24)
                 + ("+  0+         0 32" if is_text else "+  2-   1000000 32")).encode()
    text += bytes([len(sequences)])
    for k, keys in sequences.items():
        text += (k + k.ljust(64)).encode() + bytes([len(keys)]) + "".join(keys).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(message(11, 0, 1, ["103000"], text) + body))


def test_us_sondes(tmp_path):
    import atmosgw as gw
    write_us_sonde(tmp_path / "2020" / "02" / "01234_2020020100.gz")
    ds = load_trajectories("2020-01-31", "USsondes", file_path=tmp_path,
                           additional_vars=["T_UNCORRECTED"])
    validate(ds, "trajectory")
    assert ds.sizes == {"flight": 1, "sample": 380}  # (the descent is dropped)
    assert ds.platform_id.values[0] == "72005" and ds.platform_name.values[0] == "KABC"
    assert str(ds.time.values[0, 3])[:19] == "2020-01-31T23:15:33"
    np.testing.assert_allclose(ds.altitude.values[0, [0, 100]], [0.1, 0.6])
    np.testing.assert_allclose(ds.pressure.values[0, 2], 899)
    np.testing.assert_allclose(ds.temperature.values[0, [0, 100]], [280, 279])
    assert ds.T_UNCORRECTED.values[0, 0] == 281
    assert np.isnan(ds.temperature.values[0, 5])
    assert np.isnan(ds.temperature.values[0, 7])  # (failed quality control)
    assert states.has_state(ds.temperature_flag.values, "instrument_flag")[0, 7]
    np.testing.assert_allclose(ds.eastward_wind.values[0], 10)
    for station in ("kabc", 72005, "01234"):
        assert load_trajectories("2020-01-31", "USsondes", file_path=tmp_path,
                                 stations=station).sizes["flight"] == 1
    assert gw.list_stations("USsondes", file_path=tmp_path)["longitude"][0] == -100


def test_us_sonde_failed_height_spike_keeps_the_ascent(tmp_path):
    # one height that failed quality control (30 km at sample 50) does not end
    # the ascent there; before, samples 51-379 were dropped
    write_us_sonde(tmp_path / "2020" / "02" / "01234_2020020100.gz", spike=50)
    ds = load_trajectories("2020-01-31", "USsondes", file_path=tmp_path)
    assert ds.sizes == {"flight": 1, "sample": 380}
    assert np.isnan(ds.altitude.values[0, 50])


def test_us_sonde_winds_in_knots(tmp_path):
    write_us_sonde(tmp_path / "01234_2020020100.gz", wind=19.44, sonde=154)
    ds = load_trajectories("2020-01-31", "USsondes", file_path=tmp_path)
    np.testing.assert_allclose(ds.eastward_wind.values[0], 10, atol=0.01)
    assert "1 of 1 flights" in ds.eastward_wind.attrs["comment"]
    # a 00 UTC file named for the day of its launch, 23 h later
    (tmp_path / "01234_2020020100.gz").rename(tmp_path / "01234_2020013100.gz")
    assert load_trajectories(("2020-01-31T23:00", "2020-01-31T23:59"), "USsondes",
                             file_path=tmp_path).sizes["flight"] == 1


def global_report(station, launch, n=400, position=(50.0, 10.0), listed=(50.0, 10.0),
                  speed=10.0, direction=270, sign=1, offset=(0.0, 0.0),
                  template="309052"):
    """A synthetic BUFR radiosonde report (2 s levels, 10 m apart, wind from the
    west at 10 m/s) with the station list's position added at the end."""
    from atmosgw.curate.obs._traj_global_sondes import _layout
    keys = [template, "005001", "006001", "007001"]
    second = 2.0 * np.arange(n)
    level = {"004086": second, "007004": 90000 - 100 * np.arange(n),
             "010009": 100 + 10 * np.arange(n), "012101": 280 - 0.05 * second,
             "012103": 0 * second + 270, "011001": 0 * second + direction,
             "011002": 0 * second + speed, "008042": 0 * second,
             "005015": 0 * second + offset[0],
             "006015": offset[1] + sign * second * 10 / 71475}
    level["012101"][5] = np.nan
    level["005015"][1] = 60  # (a wrong displacement)
    single = {"001001": station // 1000, "001002": station % 1000, "002011": 141,
              **dict(zip(("004001", "004002", "004003", "004004", "004005", "004006"),
                         launch, strict=True))}
    places = {"005001": [position[0], listed[0]], "006001": [position[1], listed[1]]}
    bits, levels_done = "", False

    def code(value, scale, reference, width):
        raw = (2**width - 1 if value is None or np.isnan(value)
               else round(value * 10**scale) - reference)
        return f"{raw:0{width}b}"

    for step in _layout(tuple(keys)):
        if isinstance(step[0], str):
            key, kind, scale, reference, width = step
            value = places[key].pop(0) if key in places else single.get(key)
            bits += ("0" * width if kind == "text" else
                     code(value, scale, reference, width))
            continue
        width, body = step
        count = 0 if levels_done else n
        bits += f"{count:0{width}b}"
        for k in range(count):
            bits += "".join(code(level[e[0]][k], *e[2:]) for e in body)
        levels_done = True
    bits += "0" * (-len(bits) % 16)
    codes = b"".join(((int(k[0]) << 14) + (int(k[1:3]) << 8) + int(k[3:]))
                     .to_bytes(2, "big") for k in keys)
    data = int(bits, 2).to_bytes(len(bits) // 8, "big")
    rest = (bytes([0, 0, 18] + [0] * 15) + (8 + len(codes)).to_bytes(3, "big")
            + bytes([0, 0, 1, 128]) + codes + b"\0" + (len(data) + 4).to_bytes(3, "big")
            + b"\0" + data + b"7777")
    return b"BUFR" + (len(rest) + 8).to_bytes(3, "big") + b"\3" + rest


def test_nya_sondes(tmp_path):
    head = ("Date/Time\tID\tAltitude [m]\tLatitude\tLongitude\tPPPP [hPa]\tTTT [°C]\t"
            "RH [%]\tff [m/s]\tdd [deg]\n")
    rows = ["2018-01-02T23:57:22\tN1\t50\t78.92\t11.92\t990.0\t-9.6\t51\t6.0\t270",
            "2018-01-02T23:57:31\tN1\t100\t\t\t985.0\t0.0\t\t\t",  # (fill)
            "2018-01-03T10:57:00\tN2\t50\t78.92\t11.92\t990.0\t0.0\t51\t6.0\t180"]
    (tmp_path / "NyAlesund_2018_PANGAEA.961206.tab").write_text(
        "/* DATA DESCRIPTION:\nCitation: ... Spitsbergen in 2018\n*/\n" + head
        + "\n".join(rows) + "\n", encoding="utf-8")
    ds = load_trajectories("2018-01-02", "NYAsondes", file_path=tmp_path)
    validate(ds, "trajectory")
    assert ds.sizes == {"flight": 1, "sample": 2}
    assert str(ds.time.values[0, 1])[:19] == "2018-01-02T23:57:31"
    np.testing.assert_allclose(ds.temperature.values[0], [263.55, np.nan])
    np.testing.assert_allclose(ds.eastward_wind.values[0, 0], 6)
    later = load_trajectories("2018-01-03", "NYAsondes", file_path=tmp_path)
    assert later.temperature.values[0, 0] == 273.15
    np.testing.assert_allclose(later.northward_wind.values[0, 0], 6)


def test_global_sondes(tmp_path):
    folder = tmp_path / "2020" / "01"
    folder.mkdir(parents=True)
    eleven = (2020, 1, 2, 11, 5, 30)
    (folder / "BTEF00012020010212.DC1.DAT").write_bytes(b"".join([
        global_report(10393, eleven, n=350), global_report(10393, eleven),  # one ascent
        global_report(10410, eleven, n=100),                        # low resolution
        global_report(4360, eleven, speed=19.44),                   # knots
        global_report(47104, eleven, sign=-1),                      # reversed drift
        # wrong signs, with displacements that undo them; minutes as decimals
        global_report(89055, eleven, position=(-50, -10), offset=(80, 20),
                      listed=(30, 10)),
        # displacements that are whole positions
        global_report(6610, eleven, offset=(50, 10)),
        global_report(67083, eleven, position=(49.5, 10), template="309057")]))
    ds = load_trajectories("2020-01-02", "GLOBALsondes", file_path=tmp_path)
    validate(ds, "trajectory")
    assert sorted(ds.platform_id.values) == ["04360", "06610", "10393", "47104",
                                               "67083", "89055"]
    assert ds.sizes["sample"] == 400
    assert str(ds.time.values[0, 3])[:19] == "2020-01-02T11:05:36"
    np.testing.assert_allclose(ds.altitude.values[:, 100], 1.1)
    np.testing.assert_allclose(ds.pressure.values[:, 100], 800)
    np.testing.assert_allclose(ds.temperature.values[:, 100], 270)
    assert np.isnan(ds.temperature.values[0, 5])
    np.testing.assert_allclose(ds.eastward_wind.values, 10, atol=0.03)
    np.testing.assert_allclose(ds.northward_wind.values, 0, atol=1e-9)
    assert np.all(np.isnan(ds.latitude.values[:, 1]))
    np.testing.assert_allclose(ds.latitude.values[:5, 2:], 50, atol=0.01)
    np.testing.assert_allclose(ds.latitude.values[5, 2:], 30, atol=0.01)
    np.testing.assert_allclose(ds.longitude.values[:, 0], 10, atol=0.01)
    np.testing.assert_allclose(ds.longitude.values[:5, -1], 10.11, atol=0.01)
    assert "4 of 6 flights" in ds.latitude.attrs["comment"]
    assert "1 of 6 flights" in ds.eastward_wind.attrs["comment"]
    # direction 0 throughout: no wind, and nothing "corrected"
    (folder / "BTEF00012020010312.DC1.DAT").write_bytes(
        global_report(6011, (2020, 1, 3, 11, 5, 30), direction=0))
    none = load_trajectories("2020-01-03", "GLOBALsondes", file_path=tmp_path)
    assert np.all(np.isnan(none.northward_wind.values))
    assert "0 of 1 flights" in none.latitude.attrs["comment"]
    one = load_trajectories("2020-01-02", "GLOBALsondes", file_path=tmp_path,
                            stations=4360)
    assert list(one.platform_id.values) == ["04360"]


def test_sondes_in_a_region(tmp_path):
    eleven = (2020, 1, 2, 11, 5, 30)
    places = {10393: (50.0, 10.0), 10410: (50.0, 9.95), 91765: (-14.0, -170.7),
              91680: (-18.0, 177.4)}
    (tmp_path / "BTEF00012020010212.DC1.DAT").write_bytes(b"".join(
        global_report(i, eleven, position=p, listed=p) for i, p in places.items()))

    def ids(**region):
        ds = load_trajectories("2020-01-02", "GLOBALsondes", file_path=tmp_path,
                               date_warning=False, **region)
        return sorted(ds.platform_id.values)
    assert len(ids()) == 4
    # 10410 drifts into this box, 10393 out of it: the launch decides
    assert ids(lat_range=(45, 55), lon_range=(9.98, 10.05)) == ["10393"]
    assert ids(lat_range=(-30, 0), lon_range=(170, -170)) == ["91680", "91765"]
    assert ids(lon_range=(180, 360)) == ["91765"]
    with pytest.raises(ValueError):
        ids(lat_range=(-100, 0))


def test_us_sondes_in_a_region(tmp_path):
    write_us_sonde(tmp_path / "01234_2020020100.gz")
    for lon_range, n in (((-101, -99), 1), ((-99.9, -90), 0), ((0, 90), 0)):
        ds = load_trajectories("2020-01-31", "USsondes", file_path=tmp_path,
                               lon_range=lon_range, date_warning=False)
        assert ds.sizes["flight"] == n


def test_all_sondes_once_each(tmp_path):
    # launched at 23:15:30 at 40 N, 100 W
    write_us_sonde(tmp_path / "USsondes" / "01234_2020020100.gz")
    place, day = (40.0, -100.0), (2020, 1, 31)
    (tmp_path / "GLOBALsondes").mkdir()
    (tmp_path / "GLOBALsondes" / "BTEF00012020020100.DC1.DAT").write_bytes(b"".join([
        # the same launch, an earlier one, and one elsewhere
        global_report(72005, (*day, 23, 16, 0), position=place, listed=place),
        global_report(72005, (*day, 22, 15, 0), position=place, listed=place),
        global_report(72006, (*day, 23, 16, 0), position=(40.0, -99.0),
                      listed=(40.0, -99.0))]))
    ds = load_trajectories("2020-01-31", "ALLsondes", file_path=tmp_path,
                           date_warning=False)
    validate(ds, "trajectory")
    assert list(ds.source_set.values) == ["GLOBALsondes", "USsondes", "GLOBALsondes"]
    assert list(ds.platform_id.values) == ["72005", "72005", "72006"]
    assert ds.source_set.attrs["comment"].endswith("1 GLOBALsondes")
    assert "USsondes: geopotential" in ds.altitude.attrs["comment"]
    # copies either side of the end of the period are still one launch
    cut = load_trajectories(("2020-01-31T23:15:45", "2020-02-01T01:00"), "ALLsondes",
                            file_path=tmp_path, date_warning=False)
    assert list(cut.platform_id.values) == ["72006"]
    assert "DWDsondes (no folder)" in ds.attrs["files_not_found"]


def test_line_of_sight_option(tmp_path):
    import inspect

    from atmosgw.curate.obs import limb
    defaults = {k: p.default for k, p in
                inspect.signature(limb.load_limb_sounders).parameters.items()
                if k not in ("time_range", "instrument")}
    def prepare(name, **options):
        return limb._prepare("2007-01-01", name, {**defaults, "file_path": tmp_path,
                                                 "date_warning": False, **options})[0]
    settings = prepare("HIRDLS", line_of_sight=True)
    assert settings["additional_vars"] == ["ViewDirectionAtNominalAltitude"]
    assert not settings["saber_los"]
    settings = prepare("MLS", line_of_sight=True, additional_vars=["LineOfSightAngle"])
    assert settings["additional_vars"] == ["LineOfSightAngle"]
    assert prepare("SABER", line_of_sight=True)["saber_los"]
    assert prepare("GNSS", line_of_sight=True)["additional_vars"] == ["Azim"]
    with pytest.raises(ValueError, match="line_of_sight"):
        prepare("ACE", line_of_sight=True)


# ------------------------------------------------------------------- Loon


def test_loon_segments_across_files(tmp_path):
    import gzip
    head = ("flight_id,time,latitude,longitude,altitude,temperature,pressure,"
            "acs,velocity_u,velocity_v\n")
    row = "{},{},-20.5,{},18000.0,{},70.25,0,5.0,\n"
    # LN-1 crosses the quarter boundary (its 2021-04-01T00:00 sample in both
    # files); P-2 is only in Q1
    q1 = [row.format("LN-1", f"2021-03-31T23:{m:02d}:00.000Z", 170.0, 200 + m / 100)
          for m in (58, 59)] + [row.format("LN-1", "2021-04-01T00:00:00.000Z", 170.0,
                                           201.0)]
    q1 += [row.format("P-2", "2021-03-31T12:00:00.000Z", 190.0, 210.0)]
    q2 = [row.format("LN-1", f"2021-04-01T00:{m:02d}:00.000Z", -179.5, 201 + m)
          for m in (0, 1)]
    with gzip.open(tmp_path / "loon-flights-2021Q1.csv.gz", "wt") as f:
        f.write(head + "".join(q1))
    with gzip.open(tmp_path / "loon-flights-2021Q2.csv.gz", "wt") as f:
        f.write(head + "".join(q2))
    ds = load_trajectories(("2021-03-31T23:59", "2021-04-02"), "Loon",
                           file_path=tmp_path, additional_vars=["acs"])
    validate(ds, "trajectory")
    assert list(ds.flight_id.values) == ["LN-1"] and ds.sizes["sample"] == 3
    np.testing.assert_allclose(ds.temperature.values[0], [200.59, 201.0, 202.0])
    assert ds.altitude.values[0, 0] == pytest.approx(18.0)
    assert ds.pressure.values[0, 0] == 70.25 and ds.eastward_wind.values[0, 0] == 5.0
    assert np.all(np.isnan(ds.northward_wind.values[0]))  # (empty field)
    assert str(ds.start_time.values[0])[:19] == "2021-03-31T23:59:00"
    assert ds.longitude.values[0, 2] == -179.5 and ds.acs.values[0, 0] == 0.0
    assert ds.platform_type.values[0].startswith("Loon")
    both = load_trajectories("2021-03-31", "Loon", file_path=tmp_path)
    assert list(both.flight_id.values) == ["P-2", "LN-1"]
    assert both.platform_type.values[0].startswith("Plover")


def rocket_file(path, soundings):
    """A SPARC rocketsonde file (NWRA layout, as ncc-gel-ven-wallops.nc): each
    sounding a dict of per-sounding values and ``rows`` (altitude m, T degrees C,
    observation type, direction, speed, uwind, vwind, vwind_corrected)."""
    rows = [r for s in soundings for r in s["rows"]]
    with netCDF4.Dataset(path, "w", format="NETCDF3_CLASSIC") as nc:
        nc.createDimension("characters", 3)
        nc.createDimension("observation", None)
        nc.createDimension("layers", 10)
        nc.createDimension("sounding", 5)
        for name in ("data_source", "year", "month", "day", "hour", "minute",
                     "thermodynamic_correction_method", "wind_correction_method"):
            nc.createVariable(name, "i2", ("sounding",))[:] = -32767
        for name in ("observation_begin_number", "observation_end_number",
                     "station"):
            nc.createVariable(name, "i4", ("sounding",))[:] = 0
        nc.createVariable("thermodynamic_sensor_code", "S1",
                          ("sounding", "characters"))[:] = np.array(
                              [list("000")] * 5, dtype="S1")
        for name in ("bottom_questionable_thermodynamic_layer",
                     "top_questionable_thermodynamic_layer",
                     "bottom_questionable_wind_layer", "top_questionable_wind_layer"):
            nc.createVariable(name, "f4", ("sounding", "layers"))[:] = 888888
        level = {n: nc.createVariable(n, t, ("observation",)) for n, t in (
            ("altitude", "f4"), ("pressure", "f4"), ("temperature", "f4"),
            ("polar_wind_direction", "i2"), ("polar_wind_speed", "i2"),
            ("density", "f4"), ("fall_velocity", "f4"),
            ("temperature_correction", "f4"), ("speed_of_sound", "i2"),
            ("observation_type", "i2"), ("uwind", "f4"), ("vwind", "f4"),
            ("vwind_corrected", "f4"), ("sounding_number", "i4"))}
        n = 0
        for k, s in enumerate(soundings):
            for name in ("year", "month", "day", "hour", "minute", "station",
                         "thermodynamic_correction_method"):
                nc[name][k] = s[name]
            nc["thermodynamic_sensor_code"][k] = np.array(list(s["sensor"]),
                                                          dtype="S1")
            for name, value in s.get("layers", {}).items():
                nc[name][k, 0] = value
            nc["observation_begin_number"][k] = n + 1
            nc["observation_end_number"][k] = n + len(s["rows"])
            n += len(s["rows"])
        z, t, kind, dd, ff, u, v, vc = (np.array(c, dtype=float) for c in zip(*rows))
        level["altitude"][:] = z
        level["temperature"][:] = t
        level["observation_type"][:] = kind
        level["polar_wind_direction"][:] = dd
        level["polar_wind_speed"][:] = ff
        level["uwind"][:] = u
        level["vwind"][:] = v
        level["vwind_corrected"][:] = vc
        level["pressure"][:] = np.where(kind == 50, 10.0, 1.0)
        level["temperature_correction"][:] = np.where(kind == 50, 777777, 0)
        for name in ("density", "fall_velocity", "speed_of_sound"):
            level[name][:] = 7777 if name == "speed_of_sound" else 777777
        level["sounding_number"][:] = 1


def test_rocketsondes(tmp_path):
    # rows of the Wallops sounding of 1979-01-03 15:49 (SPARC file, checked
    # 2026-12-15), cut down: rawinsonde base (type 50), rocket (30) with a
    # constant-pressure level (40) between, a range-excluded temperature
    wallops = [
        (0.0, -7.6, 50, 290, 12, 12, -4, 777777),
        (26350.0, -50.9, 50, 270, 33, 33, 0, 777777),
        (31000.0, -55.0, 30, 273, 40, 40, 2, -2),
        (31150.0, -51.0, 40, 272, 41, 41, 2, -2),
        (32000.0, -42.0, 30, 271, 43, 43, 1, -1),
        (33000.0, -47.0, 30, 270, 46, 46, 0, 0),
        (46940.0, -16.0, 40, 256, 89, 87, -21, 21),
        (47000.0, -16.0, 30, 256, 87, 85, -20, 20),
        (71000.0, 999990, 30, 254, 50, 47, -14, 14),
        (72000.0, -46.0, 30, 8888, 8888, 888888, 888888, 888888)]
    base = {"year": 1979, "month": 1, "day": 3, "hour": 15, "minute": 49,
            "station": 72402, "thermodynamic_correction_method": 1, "sensor": "051",
            "layers": {"bottom_questionable_thermodynamic_layer": 31500,
                       "top_questionable_thermodynamic_layer": 32500}}
    later = dict(base, day=7, hour=16, minute=32, sensor="010", layers={},
                 rows=[(30000.0, -50.0, 30, 270, 10, 10, 0, 0),
                       (31000.0, -49.0, 30, 270, 10, 10, 0, 0)])
    other = dict(later, day=3, station=91366, rows=later["rows"])
    rocket_file(tmp_path / "ncc-gel-ven-wallops.nc", [dict(base, rows=wallops), later])
    rocket_file(tmp_path / "ncc-gel-ven-kwaj.nc", [other])
    ds = load_trajectories("1979-01-03", "Rocketsondes", file_path=tmp_path,
                           additional_vars=["observation_type"])
    validate(ds, "trajectory")
    assert list(ds.platform_name.values) == ["Wallops Island", "Kwajalein"]
    assert list(ds.platform_id.values) == ["72402", "91366"]
    assert ds.platform_type.values[0] == "051"
    wal = ds.isel(flight=0)
    np.testing.assert_allclose(wal.altitude.values[:6],
                               [31, 32, 33, 47, 71, 72])
    np.testing.assert_array_equal(wal.observation_type.values[:6], 30)
    # 32 km in the questionable layer; 71 km range-excluded; whole-degree C
    np.testing.assert_allclose(wal.temperature.values[:6],
                               [218.15, np.nan, 226.15, 257.15, np.nan, 227.15])
    assert wal.temperature_flag.values[1] != 0
    # winds from the polar pair: u as uwind, v as vwind_corrected
    angle = np.deg2rad(76)
    np.testing.assert_allclose(wal.eastward_wind.values[3], 87 * np.sin(angle))
    np.testing.assert_allclose(wal.northward_wind.values[3], 87 * np.cos(angle))
    assert np.isnan(wal.eastward_wind.values[5])
    assert wal.latitude.values[0] == 38 and wal.longitude.values[0] == -75
    assert str(wal.time.values[5])[:16] == "1979-01-03T15:49"
    kept = load_trajectories("1979-01-03", "Rocketsondes", file_path=tmp_path,
                             keep_outliers=True, stations="wallops island")
    assert kept.sizes["flight"] == 1
    np.testing.assert_allclose(kept.temperature.values[0, 1], 231.15)
    week = load_trajectories(["1979-01-01", "1979-01-08"], "Rocketsondes",
                             file_path=tmp_path, stations=72402)
    assert list(week.platform_type.values) == ["051", "010"]


def test_lims_planetary_wave_fits(tmp_path):
    # LIMS through detrend's planetary-wave steps: a stationary zonal wave 1
    # planted at every profile is removed by both fits
    rng = np.random.default_rng(3)
    for day in range(310, 315):  # 6-10 Nov 1978
        scans = []
        for k in range(600):
            lat, lon = rng.uniform(-60, 60), rng.uniform(0, 360)
            second = int(k * 86_399 / 600)
            t = 220.0 + 5.0 * np.cos(np.radians(lon))
            scans.append((lims_header(lat, lon, k + 1, day, second // 3600,
                                      second // 60 % 60, second % 60),
                          lims_levels((t, t, t))))
        date = np.datetime64("1978-01-01") + np.timedelta64(day - 1, "D")
        stamp = str(date).replace("-", "")
        write_lims(tmp_path / "1978", stamp, 1978, scans)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        grid = grid_limb_sounders(load_limb_sounders(("1978-11-06", "1978-11-10"),
                                                     "LIMS", file_path=tmp_path))
    # (hindley23's narrower weights leave some fits too sparse here: NaN)
    for fit, options, filled in (("ern18", {"window_days": 5, "min_period_days": 5,
                                            "max_wave": 2, "tides": False,
                                            "long_vertical_km": None}, 0.9),
                                 ("hindley23", {}, 0.5)):
        out = detrend(grid, fit, fit_days=("1978-11-08", "1978-11-08"), **options)
        residual = out.temperature_perturbation.values
        day = profile_times(out).astype("datetime64[D]")
        inside = ((np.abs(np.nanmedian(out.latitude.values, 1)) < 50)
                  & (day == np.datetime64("1978-11-08")))
        measured = inside[:, None] & np.isfinite(grid.temperature.values)
        assert np.isfinite(residual[measured]).mean() > filled, fit
        assert np.nanmax(np.abs(residual[measured])) < 0.05, fit
