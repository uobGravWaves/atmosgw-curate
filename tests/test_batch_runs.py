"""What a batch loop meets and must not stop at: options given as NumPy scalars
(a loop over np.arange), days and files with no data, and SABER variables with
one value per event on the first of a month. Synthetic data only.
"""

import json

import h5py
import numpy as np
import pytest
import test_grid_4dst
import test_noise_floor
import test_trajectory_wavelet
import test_triplets
import test_waves
import xarray as xr
from test_readers_synthetic import (
    _hirdls,
    _mipas_file,
    _saber,
    _saber_month,
    _saber_two_months,
)

import atmosgw as gw
from atmosgw.curate.analysis.noise_floor import apply_noise_floor, make_noise_floor
from atmosgw.curate.parameters import buoyancy_frequency, wave_parameters

# ------------------------------------------------- options as NumPy scalars


def _options(waves):
    return json.loads(waves.attrs["analysis"])["options"]


@pytest.mark.parametrize("preset, options", [
    ("limb_1d", {"pad": np.int64(10), "c": np.float32(0.25)}),
    ("limb_pairs", {"pad": np.int64(10), "boost": np.bool_(True)}),
    ("limb_triplets", {"pad": np.int64(10), "min_separation_km": np.float32(0)}),
    ("swath_3d", {"n_scales": np.int64(10), "c": np.float32(0.25)}),
    ("swath_2dp1", {"n_scales": np.int64(10), "c": np.float32(0.25)}),
    ("grid_3dp1", {"n_scales": np.int64(10), "c": np.float32(0.25)}),
    ("grid_4dst", {"n_scales": np.int64(10), "c": np.float32(0.25)}),
])
def test_numpy_scalar_options_are_recorded_as_plain_numbers(preset, options):
    if preset == "limb_triplets":
        ds = test_triplets.make(**test_triplets.TRIANGLE)
    elif preset.startswith("limb"):
        ds = test_waves.make(test_waves.waves([0.3, 0.5]))
    elif preset.startswith("swath"):
        ds = test_waves.make_swath(test_waves.plane())
    else:
        ds = test_grid_4dst.plane_wave(1 / 200, 1 / 300, 1 / 8, 1 / 36000, n_t=8)
    plain = {name: value.item() for name, value in options.items()}
    from_numpy = gw.analyse_waves(ds, preset, **options)
    from_python = gw.analyse_waves(ds, preset, **plain)
    assert from_numpy.attrs["analysis"] == from_python.attrs["analysis"]
    xr.testing.assert_identical(from_numpy, from_python)


def test_groups_as_a_dataarray():
    ds = test_triplets.make(**test_triplets.TRIANGLE)
    groups = gw.find_profile_groups(ds, min_separation_km=np.float32(0))
    waves = gw.analyse_waves(ds, "limb_triplets", groups=groups)
    assert _options(waves)["groups"] == [[1, 2, 3]]


def test_balloon_record_is_strict_json():
    n, step = 3 * 1440, 60.0
    t = np.arange(n) * step
    ds = test_trajectory_wavelet.track(n, step, "Loon", 30.0, 0.0, 18.0 + 0 * t,
                                       np.sin(t / 3000), np.zeros(n))
    record = gw.analyse_waves(ds, "trajectory_wavelet").attrs["analysis"]

    def refuse(name):  # (called for Infinity and NaN, which JSON does not have)
        raise AssertionError(name)

    assert json.loads(record, parse_constant=refuse)["max_gap_s"] is None


# ------------------------------------------------------------ days with no data


@pytest.mark.parametrize("preset", ["limb_1d", "limb_pairs", "limb_triplets"])
def test_empty_day_from_loader_to_parameters(tmp_path, preset):
    _saber(tmp_path)  # (events on 1 and 2 January only)
    raw = gw.load_limb_sounders("2007-01-20", "SABER", file_path=tmp_path,
                                date_warning=False)
    assert gw.select_profiles(raw, time_range="2007-01-20").sizes["profile"] == 0
    detrended = gw.detrend(gw.grid_limb_sounders(raw))
    waves = gw.analyse_waves(detrended, preset)
    result = wave_parameters(waves, detrended)
    assert result["amplitude_voice" if preset == "limb_1d"
                  else "amplitude_covarying"].size == 0


def test_buoyancy_frequency_of_no_profiles():
    temperature = xr.DataArray(np.empty((0, 20)), dims=("profile", "level"))
    assert buoyancy_frequency(temperature, np.arange(20.0)).shape == (0, 20)


@pytest.mark.parametrize("n_profiles", [6, 0])
@pytest.mark.parametrize("per_year", [True, False])
def test_noise_floor_of_no_valid_profile(n_profiles, per_year):
    shape = (n_profiles, test_noise_floor.N_LEV)
    nothing = test_noise_floor.make(np.full(shape, np.nan))
    floor = make_noise_floor(nothing, per_year=per_year)
    assert not np.any(np.isfinite(floor["noise_amplitude"]))
    # applied to real waves: every amplitude has no floor (bit 128)
    records = test_noise_floor.make(test_noise_floor.noise(3, 1))
    waves = gw.analyse_waves(records, "limb_pairs")
    flag = apply_noise_floor(waves, floor, records=records)["wave_flag"].values
    has_amplitude = np.isfinite(waves["amplitude_covarying"].values)
    assert has_amplitude.any() and np.all(flag[has_amplitude] & 128)


@pytest.mark.parametrize("instrument, day, n_cross", [
    ("AIRS", "2007-01-01T05:00", 90), ("IASI", "2007-11-07T05:00", 60)])
def test_nadir_additional_vars_with_no_file(tmp_path, instrument, day, n_cross):
    ds = gw.load_nadir_sounders(day, instrument, file_path=tmp_path,
                                additional_vars=["extra"], date_warning=False)
    assert ds["extra"].dims == ("along_track", "cross_track")
    assert ds["extra"].shape == (0, n_cross)


# ----------------------------------------------------- files with no profiles


def test_saber_month_with_no_events(tmp_path):
    folder = tmp_path / "2007"
    folder.mkdir()
    _saber_month(folder, "SABER_Temp_O3_H2O_January2007_v2.0.nc", [], np.empty(0))
    ds = gw.load_limb_sounders("2007-01-02", "SABER", file_path=tmp_path,
                               date_warning=False)
    assert ds.sizes["profile"] == 0


def test_mipas_file_with_no_profiles(tmp_path):
    folder = tmp_path / "2007"
    _mipas_file(folder, "20070102", np.empty(0), np.empty(0))
    _mipas_file(folder, "20070103", [1.0, 13.0], [40.0, 50.0])
    ds = gw.load_limb_sounders(["2007-01-02", "2007-01-03"], "MIPAS",
                               file_path=tmp_path, date_warning=False)
    np.testing.assert_array_equal(ds.latitude.values[:, 0], [40.0, 50.0])
    assert ds.attrs["files_without_data"] == "mipas_envisat_20070102_nom_oxf_v1.40.nc"


@pytest.mark.parametrize("heights", ["no profiles", "all fill"])
def test_hirdls_file_with_no_heights(tmp_path, heights):
    _hirdls(tmp_path)
    path = next((tmp_path / "2007").glob("*.he5"))
    swath = "HDFEOS/SWATHS/HIRDLS"
    with h5py.File(path, "a") as f:
        if heights == "all fill":
            f[f"{swath}/Geolocation Fields/Altitude"][...] = -999.0
        else:
            for group in ("Geolocation Fields", "Data Fields"):
                for name in list(f[f"{swath}/{group}"]):
                    if name == "Pressure":  # (one value per level)
                        continue
                    values = f[f"{swath}/{group}/{name}"][...]
                    del f[f"{swath}/{group}/{name}"]
                    f[f"{swath}/{group}/{name}"] = values[:0]
    ds = gw.load_limb_sounders("2007-01-01", "HIRDLS", file_path=tmp_path,
                               date_warning=False)
    assert ds.sizes["profile"] == 0
    assert ds.attrs["files_without_data"] == path.name


# --------------------------------------------- SABER variables, one per event


def test_saber_per_event_variable_from_two_month_files(tmp_path):
    # 1 January 2007: one event from the December file (orbit 2), two from January's
    options = _saber_two_months(tmp_path)
    ds = gw.load_limb_sounders("2007-01-01", "SABER", additional_vars=["orbit"],
                               **options)
    np.testing.assert_array_equal(ds["orbit"].values, [[2, 2], [3, 3], [4, 4]])


# ------------------------------------------- messages that say what is wrong


def test_messages_when_there_is_no_data(tmp_path, monkeypatch):
    _saber(tmp_path)  # (events on 1 and 2 January only)
    raw = gw.load_limb_sounders("2007-01-20", "SABER", file_path=tmp_path,
                                date_warning=False)
    empty = gw.grid_limb_sounders(raw)
    with pytest.raises(ValueError, match="no profiles with heights"):
        gw.detrend(empty, "ern18")
    monkeypatch.setattr("atmosgw.curate.analysis.juwavelet_engine._load", lambda: None)
    with pytest.raises(ValueError, match="no profiles with heights"):
        gw.analyse_waves(gw.detrend(empty), "limb_1d", engine="juwavelet")

    ro_only = test_triplets.make([0, 1, 2], [0, 1, 0], [0, 10, 20],
                                 instrument=["GNSS"] * 3)
    with pytest.raises(ValueError, match="'ACE' has no profiles.*holds .'GNSS'.:"):
        gw.find_profile_groups(ro_only, select="anchor", track_instrument="ACE")


def test_unknown_saber_variable_names_the_file(tmp_path):
    _saber(tmp_path)
    with pytest.raises(KeyError, match="tpAD.*SABER_Temp_O3_H2O_January2007"):
        gw.load_limb_sounders("2007-01-01", "SABER", file_path=tmp_path,
                              additional_vars=["tpAD"])
