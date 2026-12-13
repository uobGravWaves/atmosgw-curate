"""The sampling plan: line-of-sight rules, widths, validity.

Tolerances: azimuths and sigmas are computed by closed formulas in float64
from the same inputs, so comparisons use 1e-9 (degrees or km), far above
rounding (1e-13) and far below any real error.
"""

import json
from pathlib import Path

import numpy as np
import pytest
from builders import LOS_NAME, make_obs

from atmosgw.curate.geodesy import azimuth
from atmosgw.sample.blob import FWHM_PER_SIGMA
from atmosgw.sample.characterisation import read_characterisation
from atmosgw.sample.plan import check_plan, make_plan

DATA = Path(__file__).parent / "data"
TOL = 1e-9


def test_file_variable_rule_and_widths():
    obs = make_obs(los_value=123.0)
    plan = make_plan(obs, DATA / "test-scalar.toml")
    check_plan(plan)
    assert dict(plan.sizes) == {"profile": 9, "level": obs.sizes["level"]}
    assert plan.attrs["format"] == "sampling_plan" and plan.attrs["plan_version"] == 1
    assert plan.attrs["characterisation"] == "TESTSCALAR-temperature-gaussian/1"
    assert len(plan.attrs["characterisation_sha256"]) == 64
    assert plan.attrs["instrument"] == "TESTSCALAR"
    assert json.loads(plan.attrs["built_from"])["options"] == '{"synthetic": true}'
    assert np.all(plan["horizontal_viewing_angle"] == 123.0)
    assert np.all(plan["vertical_viewing_angle"] == 90.0)  # beta of a limb sounder
    np.testing.assert_allclose(plan["sigma_x"], 150.0 / FWHM_PER_SIGMA,
                               rtol=0, atol=TOL)
    np.testing.assert_allclose(plan["sigma_y"], 20.0 / FWHM_PER_SIGMA,
                               rtol=0, atol=TOL)
    np.testing.assert_allclose(plan["sigma_z"], 1.0 / FWHM_PER_SIGMA,
                               rtol=0, atol=TOL)
    assert plan["latitude"].dtype == np.float64
    assert plan["time"].dtype == np.dtype("datetime64[us]")
    # 1-based source index passed through untouched
    assert np.array_equal(plan["source_profile"].values, obs["source_profile"].values)
    assert plan["valid"].values.all()


def test_file_variable_one_value_per_profile():
    obs = make_obs()
    per_profile = np.arange(obs.sizes["profile"]) * 10.0
    obs = obs.drop_vars(LOS_NAME)
    obs[LOS_NAME] = (("profile",), per_profile)
    plan = make_plan(obs, DATA / "test-scalar.toml")
    assert np.array_equal(plan["horizontal_viewing_angle"].values[:, 7], per_profile)


def test_table_widths_and_saber_rule():
    obs = make_obs()
    obs["line_of_sight_azimuth"] = (("profile", "level"),
                                    np.full(obs["latitude"].shape, 77.0))
    plan = make_plan(obs, DATA / "test-table.toml")
    assert np.all(plan["horizontal_viewing_angle"] == 77.0)
    char = read_characterisation(DATA / "test-table.toml")
    i = int(np.argmin(np.abs(obs["altitude"].values[0] - 50.0)))  # 6 km FWHM
    assert abs(plan["sigma_z"].values[0, i] - 6.0 / FWHM_PER_SIGMA) < TOL
    assert char["instrument"] == plan.attrs["instrument"]


def test_track_offset_rule_matches_matlab_recipe():
    # a track going north-east: the bearing between consecutive profiles
    # (backward difference), the first two profiles taking the third's value,
    # then wrapTo180(bearing - 90) (offset of test-track.toml)
    obs = make_obs(n_profiles=6, bearing=40.0)
    plan = make_plan(obs, DATA / "test-track.toml")
    lat = obs["latitude"].values[:, 0]
    lon = obs["longitude"].values[:, 0]
    expected = np.full(6, np.nan)
    expected[1:] = azimuth(lat[:-1], lon[:-1], lat[1:], lon[1:])
    expected[:2] = expected[2]
    expected = expected - 90.0  # already inside [-180, 180]
    got = plan["horizontal_viewing_angle"].values
    assert np.all(got == got[:, :1])  # repeated over levels
    np.testing.assert_allclose(got[:, 0], expected, rtol=0, atol=TOL)
    assert abs(got[0, 0] - (40.0 - 90.0)) < 0.5  # about the track bearing - 90


def test_track_offset_wraps_to_180():
    obs = make_obs(n_profiles=5, bearing=300.0)  # track bearing near 300
    plan = make_plan(obs, DATA / "test-track.toml")
    a = plan["horizontal_viewing_angle"].values
    # bearing 300 -> 210 after the offset -> wrapped to -150
    assert np.all((a >= -180) & (a <= 180))
    assert abs(a[2, 0] - (-150.0)) < 1.0


def test_missing_variable_errors_say_how_to_load_it():
    obs = make_obs(with_los=False)
    with pytest.raises(ValueError, match=r"additional_vars=\['ViewDirection"):
        make_plan(obs, DATA / "test-scalar.toml")
    with pytest.raises(ValueError, match="line_of_sight=True"):
        make_plan(obs, DATA / "test-table.toml")


def test_line_of_sight_argument_replaces_rule():
    obs = make_obs(with_los=False)
    plan = make_plan(obs, DATA / "test-scalar.toml", line_of_sight=45.0 + np.zeros(9))
    assert np.all(plan["horizontal_viewing_angle"] == 45.0)
    with pytest.raises(ValueError, match="shape"):
        make_plan(obs, DATA / "test-scalar.toml", line_of_sight=np.zeros(4))


def test_nan_makes_a_measurement_invalid():
    obs = make_obs()
    obs["latitude"].values[1, 3] = np.nan
    obs["pressure"].values[2, 4] = np.nan
    plan = make_plan(obs, DATA / "test-scalar.toml")
    valid = plan["valid"].values
    assert not valid[1, 3] and not valid[2, 4]
    assert valid.sum() == valid.size - 2
    check_plan(plan)


def test_check_plan_reports_problems():
    plan = make_plan(make_obs(), DATA / "test-scalar.toml")
    broken = plan.copy()
    broken["sigma_x"] = broken["sigma_x"].astype(np.float32)
    broken.attrs = {k: v for k, v in plan.attrs.items() if k != "plan_version"}
    with pytest.raises(ValueError) as error:
        check_plan(broken)
    assert "sigma_x" in str(error.value) and "plan_version" in str(error.value)


def test_track_offset_across_the_dateline_uses_a_circular_mean():
    # a track going east across +/-180 degrees, 30 km between profiles, with one
    # profile whose levels lie on both sides of the dateline (an arithmetic mean
    # of its longitudes is near 0, which gave a bearing off by tens of degrees)
    obs = make_obs(n_profiles=6, spacing_km=30.0, start=(0.0, 179.7), bearing=90.0)
    lon = obs["longitude"].values
    assert lon.min() < -179 and lon.max() > 179  # the track does cross the dateline
    half = lon.shape[1] // 2
    lon[2, :half], lon[2, half:] = 179.995, -179.995
    plan = make_plan(obs, DATA / "test-track.toml")  # offset 90: azimuth = bearing - 90
    azimuths = plan["horizontal_viewing_angle"].values[:, 0]
    # an eastward track has bearing about 90, so the azimuth is about 0, in every
    # profile (tolerance 1 degree: the great-circle bearing drifts by a few
    # hundredths of a degree over this track and the straddling profile's mean
    # is 5e-3 degree off the track)
    assert np.all(np.abs(azimuths) < 1.0), azimuths


def test_mipas_plan_from_a_loaded_file_looks_backward(tmp_path):
    # MIPAS through the reader and the shipped characterisation: one position
    # per profile in the files, no line-of-sight variable (loaded without
    # line_of_sight=True), so the line of sight is the track bearing - 180
    # (rearward viewing), and the widths are those of characterisations/mipas.toml
    import netCDF4

    from atmosgw.curate.atmosphere import height_to_pressure
    from atmosgw.curate.geodesy import km2deg, reckon
    from atmosgw.curate.obs import load_limb_sounders

    n, heights = 6, np.array([20.0, 30.0, 40.0, 50.0])
    lat, lon = reckon(-10.0, 30.0, km2deg(500.0 * np.arange(n)), 10.0)  # NNE track
    folder = tmp_path / "2007"
    folder.mkdir()
    with netCDF4.Dataset(folder / "mipas_envisat_20070102_nom_oxf_v1.40.nc",
                         "w") as f:
        f.createDimension("profiles", n)
        f.createDimension("levels", heights.size)
        for name, value in (("TEM", np.full((n, heights.size), 230.0)),
                            ("PRE", np.tile(height_to_pressure(heights), (n, 1))),
                            ("hgt", np.tile(heights, (n, 1)))):
            f.createVariable(name, "f4", ("profiles", "levels"),
                             fill_value=-999.0)[:] = value
        for name, value in (("latitude", lat), ("longitude", lon),
                            ("time", 1.0 + np.arange(n) / 48)):  # hours
            f.createVariable(name, "f8", ("profiles",))[:] = value
    obs = load_limb_sounders("2007-01-02", "MIPAS", file_path=tmp_path)
    plan = make_plan(obs, "mipas")
    check_plan(plan)
    assert plan.attrs["characterisation"] == "MIPAS-TEMPERATURE-gaussian/1"
    assert plan.attrs["line_of_sight_rule"] == "track_offset"
    assert plan["valid"].values.all()
    expected = np.full(n, np.nan)
    expected[1:] = azimuth(lat[:-1], lon[:-1], lat[1:], lon[1:]) - 180.0
    expected[:2] = expected[2]
    got = plan["horizontal_viewing_angle"].values
    assert np.all(got == got[:, :1])  # one azimuth per profile
    # (tolerance 1e-4 degree: the file stores float64 positions, the reader
    # passes them through; the bearing is recomputed from the same values)
    np.testing.assert_allclose(got[:, 0], expected, rtol=0, atol=1e-4)
    assert np.all(np.abs(got[:, 0] - (10.0 - 180.0)) < 1.0)  # about backward
    for name, fwhm in (("sigma_x", 300.0), ("sigma_y", 30.0), ("sigma_z", 3.0)):
        np.testing.assert_allclose(plan[name], fwhm / FWHM_PER_SIGMA, rtol=0,
                                   atol=TOL)
