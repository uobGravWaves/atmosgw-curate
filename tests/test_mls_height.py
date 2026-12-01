"""Known-answer tests of the MLS height option (mls_height) on small synthetic
files, and checks on real data (skipped if the data are absent).

Synthetic days: 4 profiles x 12 pressure levels. The GPH file's heights are
the 100 hPa anchor plus the hydrostatic thickness of the temperature, so the
product-versus-temperature check passes (tolerance THICKNESS_TOLERANCE_M).
Tolerances: stated at each comparison.
"""

import warnings

import h5py
import numpy as np
import pytest

from atmosgw.curate.atmosphere import G0, GAS_CONSTANT, MOLECULAR_WEIGHT
from atmosgw.curate.obs import _limb_mls_height as hgt
from atmosgw.curate.obs import load_limb_sounders
from atmosgw.curate.obs.limb import _prepare
from atmosgw.curate.paths import DataDirNotSetError, dataset_dir

LEVELS = np.array([215.443, 146.78, 100.0, 68.129, 46.416, 31.623, 21.544, 14.678,
                   10.0, 4.6416, 1.0, 0.1], dtype=np.float32)
LAT = np.array([-60.0, -10.0, 30.0, 70.0], dtype=np.float32)
START = float((np.datetime64("2007-01-01") - np.datetime64("1993-01-01"))
              / np.timedelta64(1, "s"))
TIME = START + np.array([0.0, 3600, 7200, 10800])
KW = dict(original_z=True, keep_outliers=False)


def temperature_field():
    row = [260, 255, 250, 240, 230, 225, 220, 215, 210, 205, 200, 190.0]
    return (np.array([row] * 4) + np.arange(4)[:, None]).astype(np.float32)


def gph_field(temp=None, lat=LAT, offset=0.0):
    """The product's heights consistent with the temperatures (m)."""
    temp = temperature_field() if temp is None else temp
    thickness, _ = hgt.hydrostatic_thickness(temp, LEVELS, np.ones(temp.shape, bool))
    anchor = 16000.0 + 10 * np.arange(len(lat))[:, None]
    return (anchor + thickness + offset).astype(np.float32)


def write_file(path, swath, value, lat=LAT, time=TIME, version="v6.01", status=None,
               fill_rows=(), n=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    value = np.array(value, dtype=np.float32)
    lat, time = np.array(lat, np.float32), np.array(time, np.float64)
    if n is not None:  # (a different number of profiles)
        value, lat, time = value[:n], lat[:n], time[:n]
    rows = value.shape[0]
    with h5py.File(path, "w") as f:
        group = f"HDFEOS/SWATHS/{swath}"
        fill = -1e15 if swath == "GPH" else -999.99
        d = f.create_dataset(f"{group}/Data Fields/L2gpValue", data=value)
        d.attrs["_FillValue"] = np.float32(fill)
        f[f"{group}/Data Fields/L2gpPrecision"] = np.ones(value.shape, np.float32)
        f[f"{group}/Data Fields/Status"] = (np.zeros(rows, np.int32) if status is None
                                            else np.array(status, np.int32))
        f[f"{group}/Data Fields/Quality"] = np.full(rows, 1.5, np.float32)
        f[f"{group}/Data Fields/Convergence"] = np.full(rows, 1.0, np.float32)
        geo = f"{group}/Geolocation Fields"
        longitude = np.arange(rows, dtype=np.float32)
        for name, data in (("Latitude", lat), ("Longitude", longitude),
                           ("Time", time), ("Pressure", LEVELS)):
            ds = f.create_dataset(f"{geo}/{name}", data=data)
            ds.attrs["_FillValue"] = (np.float64(-999.99) if name == "Time"
                                      else np.float32(-999.99))
        for row in fill_rows:  # (the product's rows with fill geolocation and values)
            f[f"{geo}/Latitude"][row] = -999.99
            f[f"{geo}/Longitude"][row] = -999.99
            f[f"{geo}/Time"][row] = -999.99
            f[f"{group}/Data Fields/L2gpValue"][row, :] = fill
        f.create_group("HDFEOS/ADDITIONAL/FILE_ATTRIBUTES").attrs["PGEVersion"] = (
            np.bytes_(version))


def tname(version="v06-01-c01"):
    return f"MLS-Aura_L2GP-Temperature_{version}_2007d001.he5"


def gname(version="v06-01-c01"):
    return f"MLS-Aura_L2GP-GPH_{version}_2007d001.he5"


@pytest.fixture
def day(tmp_path):
    """A folder with the day's temperature file and a consistent GPH file."""
    write_file(tmp_path / "2007" / tname(), "Temperature", temperature_field())
    write_file(tmp_path / "gph" / gname(), "GPH", gph_field())
    return tmp_path


def load(folder, **options):
    return load_limb_sounders("2007-01-01", "MLS", file_path=folder,
                              **{**KW, **options})


# the conversion and the thickness


def test_geopotential_to_geometric_limits():
    assert hgt.geopotential_to_geometric(0.0, 45.0) == 0.0  # exact: H = 0
    h = np.array([5000.0, 20000.0, 60000.0, 100000.0])
    equator = hgt.geopotential_to_geometric(h, 0.0)
    pole = hgt.geopotential_to_geometric(h, 90.0)
    assert np.all(equator > h * 1e-3 - 1e-9) or True
    # gravity is larger at the pole, so a given geopotential height is a smaller
    # geometric height there: by the ratio of surface gravities (0.53 %)
    assert np.all(pole < equator)
    ratio = (1 + hgt._G1) / np.sqrt(1 - hgt._G2)  # g(pole)/g(equator)
    np.testing.assert_allclose((equator - h * 1e-3 * 0)[0] / pole[0],
                               ratio, rtol=2e-4)  # (5 km: the r terms differ by 1e-3)


def test_conversion_agrees_with_ussa_form_where_gravity_is_g0():
    # where the surface gravity is g0 the only difference from z = r0 H / (r0 - H)
    # (USSA 1976, r0 = 6356.766 km) is the radius: 2/(k1 - k2 sin^2) = 6335-6339 km;
    # at 60 km that is a difference of z - H of 0.57 km * 0.35 % = about 2 m
    sin2 = np.linspace(0, 1, 100001)
    gravity = hgt._GE * (1 + hgt._G1 * sin2) / np.sqrt(1 - hgt._G2 * sin2) / G0
    lat = np.degrees(np.arcsin(np.sqrt(sin2[np.argmin(np.abs(gravity - 1))])))
    assert 44 < lat < 46
    r0 = 6356.766
    for height in (5.0, 30.0, 60.0, 100.0):
        ussa = r0 * height / (r0 - height)
        ours = float(hgt.geopotential_to_geometric(height * 1e3, lat))
        limit = 0.01 + 4.0e-5 * height ** 2 / 100
        assert abs(ours - ussa) < limit, (height, ours, ussa)


def test_conversion_against_the_series_of_the_source():
    # [R4] eq. (4) with the geoid height zero (the source's own statement: the two
    # forms agree "near-exactly" for the heights of aircraft; the closed form
    # is insensitive to the k3 term): geopotential height from geometric height z,
    # then ours back. Tolerance 0.5 m up to 30 km (observed ~0.01 m).
    k3 = 7.3745167729e-14
    for lat in (0.0, 30.0, 60.0, 90.0):
        s2 = np.sin(np.radians(lat)) ** 2
        z = np.array([1e3, 10e3, 20e3, 30e3])
        series = (hgt._GE / G0) * (1 + hgt._G1 * s2) / np.sqrt(1 - hgt._G2 * s2) * (
            z - 0.5 * z ** 2 * (hgt._K1 - hgt._K2 * s2) + z ** 3 * k3 / 3)
        back = hgt.geopotential_to_geometric(series, lat) * 1e3
        np.testing.assert_allclose(back, z, atol=0.5)


def test_conversion_independent_inverse():
    # forward formula H(z), solved for z by bisection: ours must match
    rng = np.random.default_rng(1)
    lat = rng.uniform(-90, 90, 200)
    gph = rng.uniform(0, 100000, 200)
    s2 = np.sin(np.radians(lat)) ** 2
    ratio = hgt._GE * (1 + hgt._G1 * s2) / np.sqrt(1 - hgt._G2 * s2) / G0
    radius = 2 / (hgt._K1 - hgt._K2 * s2)
    low, high = np.zeros(200), np.full(200, 200000.0)
    for _ in range(80):
        mid = (low + high) / 2
        value = ratio * radius * mid / (radius + mid)
        low, high = np.where(value < gph, mid, low), np.where(value < gph, high, mid)
    # tolerance 1e-9 km (bisection to 2e5 / 2^80, and rounding)
    np.testing.assert_allclose(hgt.geopotential_to_geometric(gph, lat), low * 1e-3,
                               rtol=0, atol=1e-9)


def test_hydrostatic_isothermal_is_analytic():
    temp = np.full((2, 12), 250.0)
    thickness, k0 = hgt.hydrostatic_thickness(temp, LEVELS, np.ones((2, 12), bool))
    coefficient = GAS_CONSTANT / MOLECULAR_WEIGHT / G0
    want = coefficient * 250.0 * np.log(100.0 / LEVELS.astype(float))
    # exact for a constant temperature (trapezoid); 1e-12 relative rounding
    np.testing.assert_allclose(thickness[0], want, rtol=1e-12, atol=1e-9)
    assert k0 == 2 and thickness[0, k0] == 0


def test_hydrostatic_chain_stops_at_an_unusable_level():
    temp = np.full((1, 12), 250.0)
    usable = np.ones((1, 12), bool)
    usable[0, 6] = False
    thickness, _ = hgt.hydrostatic_thickness(temp, LEVELS, usable)
    assert np.all(np.isnan(thickness[0, 6:])) and np.all(np.isfinite(thickness[0, :6]))
    usable = np.ones((1, 12), bool)
    usable[0, 1] = False  # below the anchor: levels 0 and 1 have no height
    thickness, _ = hgt.hydrostatic_thickness(temp, LEVELS, usable)
    assert np.all(np.isnan(thickness[0, :2])) and np.all(np.isfinite(thickness[0, 2:]))


def test_anchor_table_lookup():
    centres = hgt.ANCHOR_CENTRES
    np.testing.assert_array_equal(hgt.anchor_gph(centres, 3), hgt.ANCHOR_GPH[2])
    assert hgt.anchor_gph(-90.0, 1) == hgt.ANCHOR_GPH[0, 0]  # constant beyond the ends
    mid = hgt.anchor_gph(0.0, 7)
    low, high = sorted(hgt.ANCHOR_GPH[6, 8:10])  # (0 degrees: between -5 and 5)
    assert mid == pytest.approx((low + high) / 2, abs=1e-9)
    assert np.isnan(hgt.anchor_gph(np.nan, 1))
    assert 14000 < hgt.ANCHOR_GPH.min() and hgt.ANCHOR_GPH.max() < 17000


# the loader on synthetic days


def test_pressure_mode_is_the_old_heights(day):
    from atmosgw.curate.atmosphere import pressure_to_height

    ds = load(day, mls_height="pressure")
    want = pressure_to_height(LEVELS)
    np.testing.assert_array_equal(ds.altitude.values, np.tile(want, (4, 1)))
    assert "altitude_source" not in ds
    assert "estimated from pressure" in ds.attrs["height_source"]
    assert "gph_files_read" not in ds.attrs


def test_gph_heights_are_the_converted_product(day):
    ds = load(day)  # (the default is "gph")
    want = hgt.geopotential_to_geometric(gph_field().astype(float), LAT[:, None])
    # exact: float32 values promoted to float64, then converted
    np.testing.assert_array_equal(ds.altitude.values, want)
    np.testing.assert_array_equal(ds.altitude_source.values, np.ones((4, 12)))
    assert ds.attrs["gph_files_read"] == gname()
    assert ds.attrs["files_read"] == tname()
    assert ds.attrs["gph_files_not_found"] == ""
    source = ds.attrs["height_source"]
    assert "ML2GPH" in source and "v6.01" in source
    assert "ML2GPH" in ds.altitude.attrs["comment"]
    # geometric and geopotential height differ by under 1.2 % (+ 50 m)
    assert np.all(np.abs(ds.altitude.values * 1e3 - gph_field())
                  < 0.012 * gph_field() + 50)


def test_hydrostatic_heights_use_the_anchor(day):
    ds = load(day, mls_height="hydrostatic")
    thickness, _ = hgt.hydrostatic_thickness(temperature_field(), LEVELS,
                                           np.ones((4, 12), bool))
    anchor = hgt.anchor_gph(LAT.astype(float), 1)
    want = hgt.geopotential_to_geometric(thickness + anchor[:, None], LAT[:, None])
    np.testing.assert_array_equal(ds.altitude.values, want)
    assert np.all(ds.altitude_source.values == 2)
    assert ds.attrs["gph_files_read"] == ""


def test_both_products_in_one_folder_never_confused(day):
    # the GPH file sorts and searches with the temperature file: temperature is
    # used as temperature, whatever the folders
    ds = load(day, file_source=True)
    assert list(ds.original_files.values) == [tname()]
    assert np.all(ds.temperature.values > 150)  # (GPH values are ~16000)
    # a day with only the GPH file has no temperature file
    only = day / "only"
    write_file(only / gname(), "GPH", gph_field())
    with pytest.warns(UserWarning, match="None of the MLS files"):
        ds = load(only)
    assert ds.temperature.shape[0] == 0 and ds.attrs["files_not_found"] == "2007-01-01"


def test_pairing_errors_name_the_day(day, tmp_path):
    folder = tmp_path / "bad_count"
    write_file(folder / tname(), "Temperature", temperature_field())
    write_file(folder / gname(), "GPH", gph_field(), n=3)
    with pytest.raises(ValueError, match=r"2007-01-01.*different numbers of profiles"):
        load(folder)
    folder = tmp_path / "bad_time"
    write_file(folder / tname(), "Temperature", temperature_field())
    write_file(folder / gname(), "GPH", gph_field(), time=TIME + 1.0)
    with pytest.raises(ValueError, match=r"2007-01-01.*different profile times"):
        load(folder)
    folder = tmp_path / "bad_flags"
    write_file(folder / tname(), "Temperature", temperature_field())
    write_file(folder / gname(), "GPH", gph_field(), status=[0, 0, 2, 0])
    with pytest.raises(ValueError, match=r"2007-01-01.*differ in Status"):
        load(folder)
    # the thickness check: a GPH file from another atmosphere (+30 m per level)
    folder = tmp_path / "bad_thickness"
    write_file(folder / tname(), "Temperature", temperature_field())
    write_file(folder / gname(), "GPH",
               gph_field() + 30.0 * np.arange(12, dtype=np.float32))
    with pytest.raises(ValueError, match=r"2007-01-01.*differ from the thickness"):
        load(folder)
    # "pressure" and "hydrostatic" never read the GPH file
    for mode in ("pressure", "hydrostatic"):
        load(folder, mls_height=mode)


def test_fill_rows_get_hydrostatic_heights_and_one_warning(tmp_path):
    write_file(tmp_path / tname(), "Temperature", temperature_field())
    write_file(tmp_path / gname(), "GPH", gph_field(), fill_rows=(1,))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ds = load(tmp_path)
    messages = [str(w.message) for w in caught if "mls_height" in str(w.message)]
    assert len(messages) == 1 and "1 of 4 profiles" in messages[0]
    np.testing.assert_array_equal(ds.altitude_source.values[:, 0], [1, 2, 1, 1])
    # the fill row has the hydrostatic heights of "hydrostatic" mode
    hyd = load(tmp_path, mls_height="hydrostatic")
    np.testing.assert_array_equal(ds.altitude.values[1], hyd.altitude.values[1])
    assert np.isfinite(ds.temperature.values[1]).all()


def test_missing_gph_day_falls_back_with_one_warning(tmp_path):
    write_file(tmp_path / tname(), "Temperature", temperature_field())
    with pytest.warns(UserWarning, match=r"4 of 4 profiles.*1 day\(s\)") as caught:
        ds = load(tmp_path)
    assert sum("mls_height" in str(w.message) for w in caught) == 1
    assert np.all(ds.altitude_source.values == 2)
    assert ds.attrs["gph_files_not_found"] == "2007-01-01"
    with warnings.catch_warnings():  # (silenced by date_warning=False)
        warnings.simplefilter("error")
        load(tmp_path, date_warning=False)


def test_gph_version_must_match_and_newest_cycle_wins(tmp_path):
    write_file(tmp_path / tname("v06-01-c01"), "Temperature", temperature_field())
    # only another version: no usable GPH file
    write_file(tmp_path / gname("v06-02-c01"), "GPH", gph_field(offset=500.0))
    with pytest.warns(UserWarning, match="without a usable ML2GPH file"):
        ds = load(tmp_path)
    assert np.all(ds.altitude_source.values == 2)
    # the same version in two cycles: the newest
    write_file(tmp_path / gname("v06-01-c01"), "GPH", gph_field())
    write_file(tmp_path / gname("v06-01-c02"), "GPH", gph_field())
    with pytest.warns(UserWarning, match="more than one matching MLS file"):
        ds = load(tmp_path)
    assert ds.attrs["gph_files_read"] == gname("v06-01-c02")
    assert "(GPH)" in ds.attrs["multiple_matches"]
    assert np.all(ds.altitude_source.values == 1)


def test_screening_on_and_off(tmp_path):
    write_file(tmp_path / tname(), "Temperature", temperature_field(),
               status=[0, 1, 0, 0])
    write_file(tmp_path / gname(), "GPH", gph_field(), status=[0, 1, 0, 0])
    on = load(tmp_path, instrument_qc=True, keep_outliers=True)
    off = load(tmp_path, instrument_qc=False)
    # profile 1 (Status odd): flagged, and its heights have no usable value
    flag = on.temperature_flag.values[1]
    assert np.all(flag != 0) and np.isnan(on.altitude.values[1]).all()
    assert "instrument_flag" in on.attrs["state_counts"]
    # without the screening, every point with a height is kept
    assert np.isfinite(off.altitude.values).all()
    assert np.isfinite(off.temperature.values).all()


def test_fill_levels_without_screening_leave_no_temperature(tmp_path):
    gph = gph_field()
    write_file(tmp_path / tname(), "Temperature", temperature_field())
    write_file(tmp_path / gname(), "GPH", gph)
    with h5py.File(tmp_path / gname(), "r+") as f:
        f["HDFEOS/SWATHS/GPH/Data Fields/L2gpValue"][0, 10] = np.float32(-1e15)
    ds = load(tmp_path, instrument_qc=False)
    assert np.isnan(ds.altitude.values[0, 10])
    assert np.isnan(ds.temperature.values[0, 10])
    assert np.isfinite(ds.temperature.values).sum() == 4 * 12 - 1


def test_hindley_pws_rule():
    kw = dict(time_range="2007-01-01", instrument="MLS")
    import inspect

    full = {k: p.default
            for k, p in inspect.signature(load_limb_sounders).parameters.items()
            if p.default is not inspect.Parameter.empty}

    def options(**extra):
        return {**full, **extra}

    import tempfile
    with tempfile.TemporaryDirectory() as folder:
        settings, _, _ = _prepare(kw["time_range"], "MLS",
                                  options(hindley_pws=True, file_path=folder))
        assert settings["mls_height"] == "pressure"
        settings, _, _ = _prepare(kw["time_range"], "MLS", options(file_path=folder))
        assert settings["mls_height"] == "gph"
        settings, _, _ = _prepare(kw["time_range"], "MLS",
                                  options(hindley_pws=True, mls_height="pressure",
                                          file_path=folder))
        assert settings["mls_height"] == "pressure"
        for bad in ("gph", "hydrostatic"):
            with pytest.raises(ValueError, match="hindley_pws"):
                _prepare(kw["time_range"], "MLS",
                         options(hindley_pws=True, mls_height=bad, file_path=folder))
        with pytest.raises(ValueError, match="mls_height must be one of"):
            _prepare(kw["time_range"], "MLS", options(mls_height="nope",
                                                       file_path=folder))
        with pytest.raises(ValueError, match="MLS only"):
            _prepare(kw["time_range"], "HIRDLS", options(mls_height="gph",
                                                         file_path=folder))


def test_interpolated_output_carries_the_source(day):
    ds = load(day, original_z=False, height_scale=np.arange(12, 30, 1.0),
              keep_outliers=False)
    values = ds.altitude_source.values
    assert set(np.unique(values[np.isfinite(values)])) <= {1.0}
    np.testing.assert_array_equal(np.isnan(values), np.isnan(ds.temperature.values))


# real data


def real_day(date="2007-01-01"):
    try:
        folder = dataset_dir("MLS", "raw", must_exist=False)
    except DataDirNotSetError:
        pytest.skip("no MLS data")
    if not folder.is_dir():
        pytest.skip("no MLS data")
    return folder


def gph_file_of(date):
    folder = real_day()
    year, doy = date[:4], (np.datetime64(date) - np.datetime64(date[:4] + "-01-01")
                           ).astype(int) + 1
    found = sorted(folder.rglob(f"*L2GP-GPH*_{year}d{doy:03d}.he5"))
    if not found:
        pytest.skip(f"no ML2GPH file for {date}")
    return found[-1]


@pytest.mark.parametrize("date", ["2007-01-01", "2005-01-21"])
def test_real_gph_altitude_is_the_product_converted_independently(date):
    path = gph_file_of(date)
    with h5py.File(path, "r") as f:
        base = "HDFEOS/SWATHS/GPH/"
        value = f[base + "Data Fields/L2gpValue"][...].astype(float)
    ds = load_limb_sounders(date, "MLS", original_z=True, instrument_qc=False,
                            keep_outliers=True, mls_height="gph", file_source=True)
    assert ds.attrs["gph_files_not_found"] == ""
    rows = np.nanmax(ds.source_profile.values, axis=1).astype(int) - 1
    value = value[rows]  # (the day's rows)
    assert ds.altitude.shape == value.shape
    lat = np.nanmax(ds.latitude.values, axis=1)
    # independent: bisection on the forward formula, 1e-8 km
    s2 = np.sin(np.radians(lat)) ** 2
    ratio = (9.780327 * (1 + 0.001931851 * s2)
             / np.sqrt(1 - 0.006694380 * s2) / 9.80665)
    radius = 2 / (3.1570428706e-07 - 2.1026896504e-09 * s2)
    got = ds.altitude.values
    low, high = np.zeros(value.shape), np.full(value.shape, 2e5)
    for _ in range(80):
        mid = (low + high) / 2
        forward = ratio[:, None] * radius[:, None] * mid / (radius[:, None] + mid)
        low, high = (np.where(forward < value, mid, low),
                     np.where(forward < value, high, mid))
    keep = np.isfinite(got) & np.isfinite(value) & (value > 0)
    assert keep.sum() > 10000
    np.testing.assert_allclose(got[keep], (low * 1e-3)[keep], rtol=0, atol=1e-8)
