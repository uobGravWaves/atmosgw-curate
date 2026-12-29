"""The model readers on tiny synthetic files in every layout (always run).

Tolerances:

- decoded values against an independent decode of the packed shorts
  (``short * scale + offset``): 1e-9 K (the same float64 arithmetic);
- decoded values against the analytic field: the packing resolution, 0.005 K
  (half the scale factor of 0.01 K);
- sampling through a reader against the same arrays held in memory: 1e-9 K
  (the same interpolation of the same decoded values; only the order of
  summation of the batches can differ, about 1e-13 K);
- hybrid pressures against a + b ps written out in the test: 1e-9 relative.
"""

import netCDF4
import numpy as np
import pytest
import xarray as xr
from builders import make_obs
from reader_files import (
    FILL,
    LAT,
    LNSP_OFFSET,
    LNSP_SCALE,
    LON,
    LON360,
    N_LEV,
    SCALE,
    analytic,
    raw_decoded,
    surface_pressure,
    write_era5,
    write_merra2,
    write_pressure_levels,
)
from test_methods import characterisation

import atmosgw.sample.fields.readers as readers
from atmosgw.curate.atmosphere import height_to_pressure
from atmosgw.sample.engine import sample_direct, sample_factored
from atmosgw.sample.fields import (
    GriddedField,
    HybridLevels,
    StoredPressure,
    from_dataset,
    open_era5,
    open_jawara,
    open_jra3q,
    open_merra2,
    open_model,
)
from atmosgw.sample.fields.readers import ecmwf_l137, matlab_pressure_axis
from atmosgw.sample.plan import make_plan
from atmosgw.sample.weights import apply_weights, build_weights, mask_from_field

DAY1, DAY2 = np.datetime64("2007-01-01"), np.datetime64("2007-01-02")
NIGHT = np.datetime64("2007-01-01T23:00")
HOURS = range(0, 24, 3)
NODES = (9, 3, 9)


def era5_dir(tmp_path, kinds=("old", "old"), days=(DAY1, DAY2), lnsp=True):
    for day, kind in zip(days, kinds):
        year = tmp_path / str(day.astype("datetime64[Y]"))
        year.mkdir(parents=True, exist_ok=True)
        doy = int((day - day.astype("datetime64[Y]").astype("datetime64[D]"))
                  / np.timedelta64(1, "D")) + 1
        write_era5(year / f"era5_{str(day)[:4]}d{doy:03d}.nc", day, HOURS,
                   new=kind == "new", lnsp=lnsp)
    return tmp_path


def test_the_coefficients_match_ecmwfs_published_table():
    a, b = ecmwf_l137()
    assert a.size == b.size == 138
    # rows of "L137 model level definitions" (ECMWF Confluence, UDOC), n, a, b;
    # a to the 6 decimals of the table
    table = {0: (0.0, 0.0), 1: (2.000365, 0.0), 2: (3.102241, 0.0),
             56: (8159.354004, 0.000024), 57: (8608.525391, 0.000059),
             58: (9076.400391, 0.000112), 100: (15596.695313, 0.438391),
             136: (0.0, 0.997630), 137: (0.0, 1.0)}
    for n, (an, bn) in table.items():
        assert abs(a[n] - an) < 1e-5, n  # the MATLAB copy has 5 decimals there
        assert abs(b[n] - bn) < 1e-9, n
    assert np.all(np.diff(a[1:137]) * (np.arange(1, 136) < 80) >= 0)
    assert abs(matlab_pressure_axis()[0] - 0.01) < 1e-15


def test_old_format_two_days_across_midnight(tmp_path):
    root = era5_dir(tmp_path)
    field = open_era5((NIGHT + np.timedelta64(30, "m"),) * 2, path=root)
    # 23:30: the steps 21:00 (day 1) and 00:00 (day 2)
    assert field.times.tolist() == [np.datetime64("2007-01-01T21:00", "us").item(),
                                    np.datetime64("2007-01-02T00:00", "us").item()]
    assert len(field.files) == 2 and field.files[0].endswith("era5_2007d001.nc")
    assert "hybrid" in field.description and "2 steps" in field.description
    assert np.array_equal(field.longitude, LON) and np.array_equal(field.latitude, LAT)
    assert field.periodic and isinstance(field.vertical, HybridLevels)
    # decoded values: independent decode of the packed file, the fill as NaN
    for t, (file, step) in enumerate([(root / "2007" / "era5_2007d001.nc", 7),
                                      (root / "2007" / "era5_2007d002.nc", 0)]):
        raw = raw_decoded(file, "t")[step][:, ::-1]  # internal latitude ascending
        block = field.read_block(t, (0, N_LEV), (0, LAT.size), (0, LON.size),
                                 with_vertical=False)
        np.testing.assert_allclose(block.values, raw, rtol=0, atol=1e-9,
                                   equal_nan=True)
        analytic_field = np.stack([analytic(LAT, LON, np.arange(N_LEV),
                                            (7 * 3 if t == 0 else 0))])[0]
        finite = np.isfinite(raw)
        assert np.abs(block.values - analytic_field)[finite].max() <= SCALE / 2 + 1e-9
    assert np.isnan(raw_decoded(root / "2007" / "era5_2007d001.nc", "t")[0, 2, 3, 4])
    # hybrid pressure against a + b ps written out here
    a_half, b_half = ecmwf_l137()
    lnsp = raw_decoded(root / "2007" / "era5_2007d001.nc", "lnsp")[7][::-1]
    assert np.abs(lnsp - np.log(surface_pressure(LAT, LON, 21))).max() \
        <= LNSP_SCALE / 2 + 1e-9
    block = field.read_block(0, (0, N_LEV), (0, LAT.size), (0, LON.size))
    columns = np.array([5 * LON.size + 7, 12 * LON.size + 0])
    got = block.column_pressure(columns)
    ps = np.exp(lnsp).reshape(-1)[columns]
    full = (0.5 * (a_half[:-1] + a_half[1:]) + 0.5 * (b_half[:-1] + b_half[1:])
            * ps[:, None]) * 0.01
    np.testing.assert_allclose(got, full, rtol=1e-9, atol=0)
    assert abs(got[0, 0] - (0.5 * (0 + 2.000365) + 0) * 0.01) < 1e-6 * 100  # top level
    assert (np.diff(got, axis=1) > 0).all()
    assert LNSP_OFFSET and FILL


def test_new_format_and_mixed_days(tmp_path):
    root = era5_dir(tmp_path, kinds=("old", "new"))
    field = open_era5((NIGHT + np.timedelta64(30, "m"),) * 2, path=root)
    assert field.times[1] == np.datetime64("2007-01-02T00:00", "us")
    new = root / "2007" / "era5_2007d002.nc"
    block = field.read_block(1, (0, N_LEV), (0, LAT.size), (0, LON.size))
    raw = raw_decoded(new, "t")[0][:, ::-1]
    np.testing.assert_allclose(block.values, raw, rtol=0, atol=1e-5, equal_nan=True)
    assert np.isnan(block.values).sum() == 1  # the fill NaN, nothing else
    lnsp = raw_decoded(new, "lnsp")[0][::-1]
    assert abs(float(np.exp(lnsp[3, 4])) - surface_pressure(LAT, LON, 0)[3, 4]) < 1.0
    # time_range over a day: both days, and a single-day range keeps its brackets
    both = open_era5((np.datetime64("2007-01-01T10:00"),
                      np.datetime64("2007-01-02T01:00")), path=root)
    assert both.times.size == 7  # 09:00 ... 21:00 (5), 00:00, 03:00
    assert both.times[0] == np.datetime64("2007-01-01T09:00", "us")
    assert both.times[-1] == np.datetime64("2007-01-02T03:00", "us")
    # the observations themselves give the same span; NaT times are ignored
    times = np.array(["2007-01-01T10:00", "NaT", "2007-01-02T01:00", "NaT"],
                     dtype="datetime64[us]").reshape(2, 2)
    obs = xr.Dataset({"time": (("profile", "level"), times)})
    from_obs = open_era5(obs, path=root)
    np.testing.assert_array_equal(from_obs.times, both.times)
    with pytest.raises(ValueError, match="no valid times"):
        open_era5(obs.assign(time=obs["time"].where(False)), path=root)


def test_a_missing_day_and_a_missing_lnsp_are_clear_errors(tmp_path):
    root = era5_dir(tmp_path, days=(DAY1,), kinds=("old",))
    with pytest.raises(FileNotFoundError, match="era5_2007d002.nc"):
        open_era5((np.datetime64("2007-01-01T22:00"),) * 2, path=root)
    with pytest.raises(FileNotFoundError, match="era5_2007d003.nc"):
        open_era5((np.datetime64("2007-01-03T01:00"),) * 2, path=root)
    bare = era5_dir(tmp_path / "bare", lnsp=False)
    with pytest.raises(ValueError, match="no 'lnsp'"):
        open_era5((NIGHT,) * 2, path=bare)
    fixed = open_era5((NIGHT,) * 2, path=bare, matlab_compat=True)
    assert not fixed.column_dependent
    with pytest.raises(ValueError, match="unknown model"):
        open_model("era6", (NIGHT,) * 2)


def test_matlab_surface_pressure_is_a_fixed_axis_and_the_matlab_layout(tmp_path):
    root = era5_dir(tmp_path)
    field = open_era5((NIGHT + np.timedelta64(30, "m"),) * 2, path=root,
                      matlab_compat=True, min_pressure=0.5, max_pressure=100.0)
    prs = matlab_pressure_axis()
    keep = (prs >= 0.5) & (prs <= 100.0)
    np.testing.assert_allclose(field.pressure, prs[keep], rtol=1e-15)
    assert mask_from_field(field).shape == field.values(0).shape  # first step
    with pytest.raises(ValueError, match="matlab_compat=True"):
        open_era5((NIGHT,) * 2, path=root, min_pressure=0.5)
    a, b = ecmwf_l137()
    expected = 0.5 * ((a + b * np.exp(11.06059))[:-1] + (a + b * np.exp(11.06059))[1:])
    np.testing.assert_allclose(prs[1:], expected[1:] / 100.0, rtol=1e-12)
    model = readers.as_matlab_model(field)
    assert model["T"].shape == (2, LON.size + 2, LAT.size, keep.sum())
    assert model["T"].dtype == np.float64 and model["Prs"].size == keep.sum()
    from atmosgw.sample import matlab
    prepared = matlab.prepare_model(model["Lon"], model["Lat"], model["Prs"],
                                    model["Time"], model["T"])
    assert prepared["T"].shape == model["T"].shape
    assert np.all(np.diff(model["Lat"]) > 0) and model["Lon"][0] == -195.0
    assert np.isclose(model["Time"][1] - model["Time"][0], 3 / 24)


def test_pressure_level_readers_drop_dead_levels_and_match_matlab_levels(tmp_path):
    levels_hpa = np.array([500.0, 50.0, 5.0, 0.5, 0.05, 1e-6])
    for name, prefix, unit, level_name, root in (
            ("jawara", "jawara_t_", 1.0, "level", tmp_path / "jawara"),
            ("jra3q", "jra3q_t_", 100.0, "pressure", tmp_path / "jra3q")):
        for day in (DAY1, DAY2):
            folder = root / "2007"
            folder.mkdir(parents=True, exist_ok=True)
            write_pressure_levels(folder / f"{prefix}{str(day).replace('-', '')}.nc",
                                  day, name, [0, 6, 12, 18], levels_hpa, unit,
                                  level_name)
        opener = open_jawara if name == "jawara" else open_jra3q
        field = opener((np.datetime64("2007-01-01T20:00"),) * 2, path=root)
        assert field.times.tolist() == [np.datetime64("2007-01-01T18:00", "us").item(),
                                        np.datetime64("2007-01-02T00:00", "us").item()]
        np.testing.assert_allclose(field.pressure, np.sort(levels_hpa[:-1]), rtol=1e-6)
        assert "1e-06" in field.description or "dropped" in field.description
        # decoded values, the southernmost row of level 0 missing
        file = root / "2007" / f"{prefix}20070101.nc"
        raw = raw_decoded(file, "t")[3][:-1]  # step 18 h, the dead level out
        block = field.read_block(0, (0, 5), (0, LAT.size), (0, LON360.size),
                                 with_vertical=False)
        order = np.argsort(levels_hpa[:-1])  # internal levels: ascending pressure
        np.testing.assert_allclose(block.values, raw[order], rtol=0, atol=1e-9,
                                   equal_nan=True)
        assert np.isnan(block.values[order.tolist().index(0), 0]).all()
        # matlab_levels: drops the two end levels by pressure, and nothing else
        matlab = opener((np.datetime64("2007-01-01T20:00"),) * 2, path=root,
                        matlab_compat=True)
        np.testing.assert_allclose(matlab.pressure, np.sort(levels_hpa)[1:-1],
                                   rtol=1e-6)


def _set_units(file, name, units):
    with netCDF4.Dataset(file, "a") as ds:
        ds[name].units = units


def test_time_units_with_an_unread_reference_time_are_refused():
    class Variable:
        def __init__(self, units):
            self.units = units

        def __getitem__(self, key):
            return np.array([0.0, 6.0])

    for units, first in (("hours since 1900-01-01 00:00:00.0", "1900-01-01T00"),
                         ("hours since 2007-01-01T06:00:00Z", "2007-01-01T06"),
                         ("hours since 2007-01-01 06:00 UTC", "2007-01-01T06"),
                         ("hours since 2007-01-01", "2007-01-01T00")):
        assert readers._decode_times(Variable(units))[0] == np.datetime64(first)
    # these were read with the reference at 00:00 (every time 6 h early)
    for units in ("hours since 2007-01-01 6:00:00", "hours since 2007-01-01T06"):
        with pytest.raises(ValueError, match="reference time"):
            readers._decode_times(Variable(units))


def test_pressure_units_are_checked(tmp_path):
    levels_hpa = np.array([500.0, 50.0, 5.0, 0.5, 0.05, 1e-6])
    for day in (DAY1, DAY2):
        folder = tmp_path / "2007"
        folder.mkdir(exist_ok=True)
        write_pressure_levels(folder / f"jra3q_t_{str(day).replace('-', '')}.nc", day,
                              "jra3q", [0, 6, 12, 18], levels_hpa, 100.0, "pressure")
    when = (np.datetime64("2007-01-01T20:00"),) * 2
    for day in ("20070101", "20070102"):
        _set_units(tmp_path / "2007" / f"jra3q_t_{day}.nc", "pressure", "Pa")
    field = open_jra3q(when, path=tmp_path)  # accepted
    assert field.pressure.max() == pytest.approx(500.0)
    for ds in field._open_files:  # release the files before changing them
        ds.close()
    for day in ("20070101", "20070102"):
        _set_units(tmp_path / "2007" / f"jra3q_t_{day}.nc", "pressure", "hPa")
    with pytest.raises(ValueError, match="units 'hPa'"):  # values are in Pa
        open_jra3q(when, path=tmp_path)


def test_merra2_stored_pressure_and_the_fill_value(tmp_path):
    root = tmp_path
    for day in (DAY1, DAY2):
        year = root / "2007"
        year.mkdir(exist_ok=True)
        doy = int((day - np.datetime64("2007-01-01")) / np.timedelta64(1, "D")) + 1
        write_merra2(year / f"merra2_t_2007{doy:03d}.nc", day)
    field = open_merra2((NIGHT + np.timedelta64(30, "m"),) * 2, path=root)
    assert isinstance(field.vertical, StoredPressure)
    assert field.times[0] == np.datetime64("2007-01-01T21:00", "us")
    block = field.read_block(0, (0, 6), (0, LAT.size), (0, LON.size))
    assert np.isnan(block.values).sum() == 0  # the fill is in step 0 of day 1
    first = open_merra2((np.datetime64("2007-01-01T01:00"),) * 2, path=root)
    block = first.read_block(0, (0, 6), (0, LAT.size), (0, LON.size))
    assert np.isnan(block.values).sum() == 1 and np.isnan(block.values[2, 3, 4])
    ps = surface_pressure(LAT, LON, 0)
    expected = 0.01 * 50.0 * 4.0 ** np.arange(6)[:, None] * (ps.reshape(1, -1) / 1e5)
    got = block.column_pressure(np.arange(LAT.size * LON.size)).T
    np.testing.assert_allclose(got, expected, rtol=1e-6)  # float32 PL


def test_sampling_through_the_readers_equals_sampling_the_same_arrays_in_memory(
        tmp_path, monkeypatch):
    root = era5_dir(tmp_path)
    obs = make_obs(n_profiles=3, spacing_km=150.0, start=(40.0, 20.0),
                   heights=np.array([30.0, 38.0, 46.0]))
    obs["time"] = obs["time"] + np.timedelta64(11 * 3600 + 59 * 60 + 40, "s")
    obs["time"] = obs["time"] + (np.arange(3) * np.timedelta64(30, "s"))[:, None]
    plan = make_plan(obs, characterisation(), line_of_sight=[0.0, 40.0, 90.0])
    span = (obs["time"].values.min(), obs["time"].values.max())
    assert span[0] < DAY2 < span[1]  # the profiles straddle midnight
    field = open_era5(span, path=root)
    # 21:00 of day 1 and 00:00 and 03:00 of day 2 bracket the times
    assert field.times.tolist()[-1] == np.datetime64("2007-01-02T03:00", "us").item()
    assert field.times.size == 3
    # the same decoded arrays in memory
    a_half, b_half = ecmwf_l137()
    files = [root / "2007" / "era5_2007d001.nc", root / "2007" / "era5_2007d002.nc"]
    t_mem = np.stack([raw_decoded(files[0], "t")[7], raw_decoded(files[1], "t")[0],
                      raw_decoded(files[1], "t")[1]])
    ps_mem = np.stack([np.exp(raw_decoded(files[0], "lnsp")[7]),
                       np.exp(raw_decoded(files[1], "lnsp")[0]),
                       np.exp(raw_decoded(files[1], "lnsp")[1])])
    memory = GriddedField(
        LON, LAT[::-1], None, t_mem, field.times, vertical=HybridLevels(
            0.5 * (a_half[:-1] + a_half[1:]), 0.5 * (b_half[:-1] + b_half[1:]),
            ps_mem, pressure_scale=0.01))
    # never a whole variable: record every read the readers' lazy arrays do
    sizes = []
    real = readers.ConcatTime.__getitem__

    def recording(self, index):
        out = real(self, index)
        sizes.append(np.size(out))
        return out

    monkeypatch.setattr(readers.ConcatTime, "__getitem__", recording)
    whole = N_LEV * LAT.size * LON.size
    for time in ("nearest", "linear"):
        kw = {"fine_grid": NODES, "time": time, "memory_budget": 400_000}
        want = sample_direct(plan, memory, **{**kw, "memory_budget": 1 << 30})
        for result in (sample_direct(plan, field, **kw),
                       sample_factored(plan, field, **kw),
                       apply_weights(build_weights(plan, field, **kw), field,
                                     memory_budget=400_000)):
            np.testing.assert_allclose(result["temperature"], want["temperature"],
                                       rtol=0, atol=1e-9, equal_nan=True)
            np.testing.assert_allclose(result["temperature_simple"],
                                       want["temperature_simple"], rtol=0, atol=1e-9,
                                       equal_nan=True)
    assert np.isfinite(want["temperature"]).any()
    assert sizes and max(sizes) < whole  # blocks, not whole variables
    assert max(sizes) <= whole // 2
    print(f"{len(sizes)} reads, largest {max(sizes)} of {whole} values in a step")


def test_from_dataset_with_the_users_own_regular_dataset():
    p = np.array([100.0, 10.0, 1.0])
    values = analytic(LAT, LON360, np.arange(3), 0)
    ds = xr.Dataset({"temperature": (("pressure", "lat", "lon"), values)},
                    coords={"pressure": ("pressure", p, {"units": "hPa"}),
                            "lat": LAT, "lon": LON360}, attrs={"title": "mine"})
    field = from_dataset(ds, level="pressure", latitude="lat", longitude="lon")
    assert field.description == "mine" and field.times is None
    v, on = field.evaluate(30.0, 20.0, 3.0)
    assert on and 200 < float(v) < 300
    pa = ds.assign_coords(pressure=("pressure", p * 100.0, {"units": "Pa"}))
    with pytest.raises(ValueError, match="hPa"):
        from_dataset(pa, level="pressure", latitude="lat", longitude="lon")
    assert height_to_pressure(30.0) > 0


class _TimeVariable:
    """Stands in for a netCDF time variable."""

    def __init__(self, values, units, calendar=None):
        self.values = np.asarray(values)
        self.units = units
        if calendar is not None:
            self.calendar = calendar

    def __getitem__(self, key):
        return self.values[key]


def test_standard_calendars_are_read_as_without_the_attribute():
    values, units = np.array([0.0, 58.25, 59.0, 4000.5]), "days since 2000-01-01"
    plain = readers._decode_times(_TimeVariable(values, units))
    assert plain[2] == np.datetime64("2000-02-29")
    for calendar in ("standard", "gregorian", "proleptic_gregorian", "Standard"):
        np.testing.assert_array_equal(
            readers._decode_times(_TimeVariable(values, units, calendar)), plain)


@pytest.mark.parametrize("calendar", ["noleap", "365_day"])
def test_noleap_times_skip_29_february(calendar):
    # 2010-06-15 12:00 is 10 noleap years and 165.5 days after 2000-01-01 (it was
    # read as 12 June, the three 29 Februaries counted)
    values = [58, 59, 10 * 365 + 165.5]
    expected = np.array(["2000-02-28", "2000-03-01", "2010-06-15T12:00"],
                        dtype="datetime64[us]")
    times = readers._decode_times(
        _TimeVariable(values, "days since 2000-01-01 00:00:00", calendar))
    np.testing.assert_array_equal(times, expected)
    assert times.dtype == np.dtype("datetime64[us]")
    hours = readers._decode_times(_TimeVariable(
        np.array(values) * 24 - 6, "hours since 2000-01-01T06:00:00Z", calendar))
    np.testing.assert_array_equal(hours, expected)


def test_calendars_with_dates_that_do_not_exist_are_refused():
    for calendar in ("360_day", "all_leap", "julian"):
        with pytest.raises(ValueError, match=calendar):
            readers._decode_times(_TimeVariable([0], "days since 2000-01-01", calendar))


def test_no_model_step_at_or_before_the_start_is_refused(tmp_path):
    # the file starts at 03:00 and the previous day's is absent: a request at 00:30
    # gave a one-step field, valid for all times
    folder = tmp_path / "2007"
    folder.mkdir()
    write_era5(folder / "era5_2007d001.nc", DAY1, range(3, 24, 3))
    early = (np.datetime64("2007-01-01T00:30"),) * 2
    with pytest.raises(FileNotFoundError, match="at or before.*era5_2006d365.nc"):
        open_era5(early, path=tmp_path)
    field = open_era5((np.datetime64("2007-01-01T03:00"),) * 2, path=tmp_path)
    assert field.times.tolist() == [np.datetime64("2007-01-01T03:00", "us").item()]
