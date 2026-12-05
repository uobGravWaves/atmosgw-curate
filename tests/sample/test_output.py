"""sample_model: format validity, attributes, native observations through the
gridder (``grid_limb_sounders(..., like=)``), and a vertical wave through the
pipeline (grid, detrend, then analyse_waves "limb_1d"; the synthetic levels are
the gridder's default 18-60 km every 0.5 km, so gridding changes no value).

Pipeline test. Field: a background (250 K minus 0.5 K/km) plus a plane wave of
amplitude 3 K, vertical wavelength 10 km and horizontal wavelength 3000 km,
with reference point at the middle profile. The characterisation has FWHM
150 km along, 20 km across and 4 km vertical (sigma 1.70 km), so at the
middle profile the exact response is exp(-0.5 ((k_along sigma_x)^2 +
(k_across sigma_y)^2 + (m sigma_z)^2)). The blob is a Gaussian, so the sampled
profile at the centre is R times the point profile (the wave at the centre,
temperature_simple), and the same detrend and S-transform, being linear before
the choice of the dominant voice, give amplitude_voice(sampled) /
amplitude_voice(point) = R at every level where the dominant voice is the
same. The ratio is compared in the middle of the profile (levels 12 km or more
from either end, away from the S-transform's end effects) to 1e-4 absolute:
detrend and the transform are linear, the dominant voice of the two profiles
is the same one, and the observed agreement is to five
figures (the ratio equals the response to better than 1e-5); the margin allows
for float32 storage (1.5e-5 K near 250 K, relative 5e-6 of the 3 K wave) and
quadrature error (1e-6, nodes from the helper).
"""

import json
from dataclasses import replace

import numpy as np
import pytest
from builders import make_obs

from atmosgw.curate import __version__ as curate_version
from atmosgw.curate.analysis import analyse_waves, detrend
from atmosgw.curate.atmosphere import height_to_pressure, pressure_to_height
from atmosgw.curate.data import states, validate
from atmosgw.curate.grid import grid_limb_sounders
from atmosgw.sample.blob import fine_grid_required, fwhm_to_sigma
from atmosgw.sample.fields import PlaneWave, gaussian_response, synthetic_field
from atmosgw.sample.output import sample_model
from atmosgw.sample.plan import make_plan


def characterisation(along=150.0, across=20.0, vertical=4.0):
    return {"id": "OUTPUT-test/1", "instrument": "OUTPUT", "product": "temperature",
            "kernel": "gaussian", "sha256": "ab" * 32,
            "widths_fwhm_km": {"along": along, "across": across, "vertical": vertical},
            "line_of_sight": {"rule": "file_variable",
                              "variable": "ViewDirectionAtNominalAltitude"},
            "sources": {k: "test" for k in ("along", "across", "vertical",
                                            "line_of_sight")}}


def test_sample_model_output_is_a_valid_profile_dataset():
    obs = make_obs(n_profiles=7)
    wave = PlaneWave(2.0, 0.003, 0.001, 0.4, 0.2, 41.0, -19.0, 40.0)
    model = synthetic_field([wave], background=lambda z: 250.0 - 0.5 * z)
    out = sample_model(obs, model, characterisation(), fine_grid=(9, 5, 7))
    validate(out, "profile")  # raises listing every problem
    assert out["temperature"].dtype == np.float32
    assert out["temperature_simple"].dtype == np.float32
    assert out["on_grid_fraction"].dtype == np.float32
    assert out["model_time_offset_seconds"].dtype == np.float64
    assert out["model_time"].dtype == np.dtype("datetime64[us]")
    assert out["horizontal_viewing_angle"].dtype == np.float64
    assert out["temperature"].attrs["origin"] == "derived"
    flag = out["temperature_flag"].values
    assert states.has_state(flag, "derived").all()
    assert not np.isnan(out["temperature"].values).any()
    # geolocation and source indices come through untouched (1-based)
    for name in ("latitude", "longitude", "time", "altitude", "pressure",
                 "source_profile"):
        assert np.array_equal(out[name].values, obs[name].values), name
    # observation-only variables are gone and listed
    assert "temperature_uncertainty" not in out
    assert "ViewDirectionAtNominalAltitude" not in out
    assert "temperature_uncertainty: not_provided" in out.attrs["availability"]
    attrs = out.attrs
    assert attrs["data"] == "sampled" and attrs["instrument"] == "OUTPUT"
    assert attrs["characterisation"] == "OUTPUT-test/1"
    assert attrs["characterisation_sha256"] == "ab" * 32
    assert "analytic" in attrs["sampled_from"]
    assert attrs["atmosgw_sample_version"]
    options = json.loads(attrs["options"])
    # the default method is "auto": direct for an analytic (not gridded) model
    assert options["method"] == "auto" and options["method_used"] == "direct"
    assert options["fine_grid"] == [9, 5, 7]
    assert options["extent_sigma"] == 4.0 and options["time"] == "nearest"
    assert json.loads(options["observation_options"]) == {"synthetic": True}
    # attributes describing how the OBSERVATIONS were loaded do not describe the
    # sampled data: the format's own ones are true of it, the originals moved
    assert attrs["source"] == attrs["sampled_from"] and "analytic" in attrs["source"]
    assert attrs["files_read"] == "" and attrs["files_not_found"] == ""
    assert attrs["multiple_matches"] == ""
    assert attrs["atmosgw_curate_version"] == curate_version
    for key in ("source", "files_read", "files_not_found", "multiple_matches",
                "atmosgw_curate_version"):
        assert attrs[f"observation_{key}"] == obs.attrs[key]
    assert obs.attrs["atmosgw_curate_version"] == ""  # (the synthetic obs has none)
    assert attrs["time_range"] == obs.attrs["time_range"]
    # the input is not altered
    assert obs.attrs["data"] == "raw" and "temperature_uncertainty" in obs


def test_nan_values_get_not_computed_and_still_validate():
    obs = make_obs(n_profiles=3)
    obs["latitude"].values[1, 5] = np.nan  # cannot be sampled
    model = synthetic_field([], background=250.0)
    out = sample_model(obs, model, characterisation(), fine_grid=(5, 3, 3))
    assert np.isnan(out["temperature"].values[1, 5])
    assert states.has_state(out["temperature_flag"].values, "not_computed")[1, 5]
    validate(out, "profile")


def _native_obs():
    """Observations as load_limb_sounders returns them: each profile on its own
    irregular levels (15-62 km, about 1.1 km apart), the second profile's last
    4 levels NaN padding (no_observation), one point removed as bad (NaN in
    every variable but altitude; outside_physical_range in every flag), one
    point with a value but a_priori_dominated in every flag (a qualifier), and
    one pressure estimated from height (derived in pressure_flag)."""
    obs = make_obs(n_profiles=5, heights=np.arange(15.0, 62.0, 1.1))
    shift = np.random.default_rng(1).uniform(-0.3, 0.3, obs["altitude"].shape)
    altitude = obs["altitude"].values + shift
    obs["altitude"].values[:] = altitude
    obs["pressure"].values[:] = height_to_pressure(altitude)
    pad = np.zeros(altitude.shape, dtype=bool)
    pad[1, -4:] = True
    removed = np.zeros(altitude.shape, dtype=bool)
    removed[2, 10] = True
    qualified = np.zeros(altitude.shape, dtype=bool)
    qualified[3, 20] = True
    for name in ("latitude", "longitude", "temperature", "pressure", "altitude"):
        obs[name].values[pad] = np.nan
    for name in ("latitude", "longitude", "temperature", "pressure"):
        obs[name].values[removed] = np.nan
    obs["time"].values[pad | removed] = np.datetime64("NaT", "us")
    for flag in ("temperature_flag", "pressure_flag"):
        states.set_state(obs[flag].values, pad, "no_observation")
        states.set_state(obs[flag].values, removed, "outside_physical_range")
        states.set_state(obs[flag].values, qualified, "a_priori_dominated")
    estimated = np.zeros(altitude.shape, dtype=bool)
    estimated[4, 5] = True
    states.set_state(obs["pressure_flag"].values, estimated, "derived")
    return obs, pad | removed


def test_native_observations_through_the_gridder_like_the_observations():
    """Native levels in, native levels out, then grid_limb_sounders(..., like=
    obs_g). Known answer: the model is linear in height (250 - 0.5 z K), so the
    blob mean and the point value are 250 - 0.5 z at each measurement (Gaussian
    symmetric in height) and linear interpolation to the grid is exact; the
    gridded model is compared with 250 - 0.5 z at the grid heights to 2e-4 K
    (float32 storage, 1.5e-5 K near 250 K, and quadrature with (9, 5, 7) nodes
    on a linear field: exact to rounding). NaN where obs_g is NaN (the removed
    point), nowhere else. The observations' qualifier (a_priori_dominated) is
    not carried to the model, by the observations or a plan; the "no value"
    states and the derived (estimated) pressure are."""
    obs, unsampled = _native_obs()
    char = characterisation()
    plan = make_plan(obs, char)
    assert np.array_equal(plan["valid"].values, ~unsampled)
    model = synthetic_field([], background=lambda z: 250.0 - 0.5 * z)
    sampled = sample_model(obs, model, char, fine_grid=(9, 5, 7))
    validate(sampled, "profile")
    pressure_flag = sampled["pressure_flag"].values
    assert not states.has_state(pressure_flag, "a_priori_dominated").any()
    assert np.array_equal(states.no_value_mask(pressure_flag), unsampled)
    assert np.array_equal(pressure_flag, obs["pressure_flag"].values
                          & ~states.FLAG_DTYPE(states.state("a_priori_dominated").bit))
    assert states.has_state(obs["pressure_flag"].values, "a_priori_dominated").any()
    assert np.array_equal(states.has_state(pressure_flag, "derived"),
                          states.has_state(obs["pressure_flag"].values, "derived"))
    assert states.has_state(pressure_flag, "derived").sum() == 1
    from_plan = sample_model(plan, model, char, fine_grid=(9, 5, 7))
    assert np.array_equal(from_plan["pressure_flag"].values, pressure_flag)
    t = sampled["temperature"].values
    assert np.isnan(t[unsampled]).all() and np.isfinite(t[~unsampled]).all()
    assert states.has_state(sampled["temperature_flag"].values[unsampled],
                            "not_computed").all()
    obs_g = grid_limb_sounders(obs)
    model_g = grid_limb_sounders(sampled, like=obs_g)
    validate(model_g, "profile")
    assert model_g.attrs["gridding"] == obs_g.attrs["gridding"]
    for name in ("latitude", "longitude", "time", "altitude", "pressure"):
        assert np.array_equal(model_g[name].values, obs_g[name].values,
                              equal_nan=True), name
    nan = np.isnan(obs_g["pressure"].values)
    assert nan.any() and not nan.all()  # the removed point reaches the grid
    expected = 250.0 - 0.5 * obs_g["altitude"].values
    for name in ("temperature", "temperature_simple"):
        value = model_g[name].values
        assert np.array_equal(np.isnan(value), nan), name
        np.testing.assert_allclose(value[~nan], expected[~nan], rtol=0, atol=2e-4)
        assert states.has_state(model_g[f"{name}_flag"].values[~nan], "derived").all()
    # the qualifier reaches obs_g but no flag of the gridded model
    assert states.has_state(obs_g["temperature_flag"].values,
                            "a_priori_dominated").any()
    for name in model_g.data_vars:
        if name.endswith("_flag"):
            assert not states.has_state(model_g[name].values,
                                        "a_priori_dominated").any(), name


def test_the_gridder_refuses_a_model_sampled_elsewhere():
    """like= needs the observations' native positions exactly: a model sampled
    at a latitude moved by 1e-6 degree at one point is refused."""
    obs, _ = _native_obs()
    obs_g = grid_limb_sounders(obs)
    moved = obs.copy(deep=True)
    moved["latitude"].values[0, 5] += 1e-6
    model = synthetic_field([], background=250.0)
    sampled = sample_model(moved, model, characterisation(), fine_grid=(5, 3, 3))
    with pytest.raises(ValueError, match="exactly the positions"):
        grid_limb_sounders(sampled, like=obs_g)


def test_unknown_route_and_model_type_are_refused():
    obs = make_obs(n_profiles=2)
    with pytest.raises(ValueError, match="method"):
        sample_model(obs, synthetic_field([]), characterisation(), method="weights")
    with pytest.raises(TypeError):
        sample_model(obs, "a file name", characterisation())


def test_vertical_wave_through_detrend_and_the_stockwell_analysis():
    n_profiles, middle = 9, 4
    obs = make_obs(n_profiles=n_profiles)
    char = characterisation()
    wavelength_z, wavelength_h = 10.0, 3000.0
    m = 2 * np.pi / wavelength_z
    k = 2 * np.pi / wavelength_h
    azimuth = float(obs["ViewDirectionAtNominalAltitude"].values[0, 0])  # 60
    lat0 = float(obs["latitude"].values[middle, 0])
    lon0 = float(obs["longitude"].values[middle, 0])
    # horizontal wave along the track's perpendicular: kx, ky from the azimuth
    a = np.deg2rad(azimuth)
    kx, ky = k * np.sin(a + 1.0), k * np.cos(a + 1.0)  # oblique to the line of sight
    wave = PlaneWave(3.0, kx, ky, m, 0.7, lat0, lon0, 40.0)
    model = synthetic_field([wave], background=lambda z: 250.0 - 0.5 * z)
    sigmas = [float(fwhm_to_sigma(char["widths_fwhm_km"][n]))
              for n in ("along", "across", "vertical")]
    response = gaussian_response(wave, *sigmas, azimuth)
    assert 0.5 < response < 0.99  # the vertical blob matters (m sigma_z = 1.07)
    fine_grid = tuple(fine_grid_required(s, kk, 1e-6, 5.0) for s, kk in zip(
        sigmas, (np.hypot(kx, ky), np.hypot(kx, ky), m)))
    sampled = grid_limb_sounders(
        sample_model(obs, model, char, fine_grid=fine_grid, extent_sigma=5.0),
        like=grid_limb_sounders(obs))
    control = sampled.copy()
    control["temperature"] = (control["temperature"].dims,
                              control["temperature_simple"].values,
                              control["temperature"].attrs)

    def waves(ds):
        d = detrend(ds, fill_nan="zero", fill_ends=True)
        return analyse_waves(d, "limb_1d")

    w_sampled, w_control = waves(sampled), waves(control)
    altitude = sampled["altitude"].values[middle]
    inner = (altitude >= 30.0) & (altitude <= 48.0)
    a_sampled = w_sampled["amplitude_voice"].values[middle][inner]
    a_control = w_control["amplitude_voice"].values[middle][inner]
    ratio = a_sampled / a_control
    print(f"predicted response {response:.5f}; ratio min {ratio.min():.5f} "
          f"max {ratio.max():.5f} mean {ratio.mean():.5f}")
    assert np.all(np.abs(ratio - response) < 1e-4)
    # both recover the vertical wavelength (10 km): the dominant voice's
    # wavenumber, 1/wavelength, to the scale resolution of the voices (cycles
    # over the padded profile: 0.025 / km spacing 1/(85+40) / 0.5 km); 0.01 /km
    for w in (w_sampled, w_control):
        kz = w["wavenumber_level"].values[middle][inner]
        assert np.all(np.abs(kz - 1.0 / wavelength_z) < 0.01)
    # the point-value control is exactly the wave at the centre, and the first
    # check of the sampling itself: the sampled profile is R times it plus the
    # background (float32 storage: 1e-4 K, ~7e-6 relative to 250 K)
    middle_sampled = sampled["temperature"].values[middle]
    middle_point = sampled["temperature_simple"].values[middle]
    z = pressure_to_height(sampled["pressure"].values[middle])
    background = 250.0 - 0.5 * z
    np.testing.assert_allclose(middle_sampled - background,
                               response * (middle_point - background),
                               rtol=0, atol=2e-4)


def test_oblique_wave_through_detrend_and_limb_pairs():
    """The pair analysis of a sampled oblique wave: the blob scales each member
    by its own real response R_i and leaves the phase alone, so the covarying
    amplitude sqrt(|S_a S_b|) of a pair is sqrt(R_a R_b) times that of the
    point-value control and the phase difference, hence ``wavenumber_link``,
    is unchanged. R_i varies along the track (by about 1 % here: each profile's
    line of sight follows the great circle and this wave's response depends on
    the angle to it), so R_i is measured from the profile itself (least squares
    of sampled against point perturbation, 30-48 km). Tolerances: pair ratio
    against sqrt(R_a R_b) 1e-3 (the dominant voice of a pair need not be exactly
    the profiles' own; observed 2e-7); wavenumber 1e-5 /km between sampled
    and control (float32 output); the link wavenumber recovers the wave's own
    phase difference over the separation to 5 % (observed up to 4 %, varying
    with altitude: the S-transform's phase on a finite, detrended profile, the
    same for the point-value control, so not a property of the sampling)."""
    obs = make_obs(n_profiles=9)  # 100 km apart, bearing 60 degrees
    char = characterisation()
    wavelength_z, wavelength_h = 10.0, 800.0
    m, k = 2 * np.pi / wavelength_z, 2 * np.pi / wavelength_h
    azimuth = float(obs["ViewDirectionAtNominalAltitude"].values[0, 0])
    a = np.deg2rad(azimuth + 30.0)  # 30 degrees from the track
    wave = PlaneWave(3.0, k * np.sin(a), k * np.cos(a), m, 0.7,
                     float(obs["latitude"].values[4, 0]),
                     float(obs["longitude"].values[4, 0]), 40.0)
    model = synthetic_field([wave], background=lambda z: 250.0 - 0.5 * z)
    sigmas = [float(fwhm_to_sigma(char["widths_fwhm_km"][n]))
              for n in ("along", "across", "vertical")]
    response = gaussian_response(wave, *sigmas, azimuth)
    fine_grid = tuple(fine_grid_required(s, kk, 1e-6, 5.0)
                      for s, kk in zip(sigmas, (k, k, m)))
    sampled = grid_limb_sounders(
        sample_model(obs, model, char, fine_grid=fine_grid, extent_sigma=5.0),
        like=grid_limb_sounders(obs))
    control = sampled.copy()
    control["temperature"] = (control["temperature"].dims,
                              control["temperature_simple"].values,
                              control["temperature"].attrs)

    def pairs(ds):
        return analyse_waves(detrend(ds, fill_nan="zero", fill_ends=True),
                             "limb_pairs")

    w_sampled, w_control = pairs(sampled), pairs(control)
    # each profile's response, from its own sampled and point perturbations
    z = pressure_to_height(sampled["pressure"].values)
    band = (z >= 30.0) & (z <= 48.0)
    s = np.where(band, sampled["temperature"].values - (250.0 - 0.5 * z), 0.0)
    p = np.where(band, sampled["temperature_simple"].values - (250.0 - 0.5 * z), 0.0)
    r = (s * p).sum(axis=1) / (p * p).sum(axis=1)
    assert abs(r[4] - response) < 1e-3  # the middle profile, as the test above
    altitude = w_sampled["altitude"].values
    inner = (altitude >= 30.0) & (altitude <= 48.0)
    ratio = (w_sampled["amplitude_covarying"].values
             / w_control["amplitude_covarying"].values)
    expected_ratio = np.sqrt(r[:-1] * r[1:])[:, None] * np.ones_like(ratio)
    error = np.abs(ratio - expected_ratio)[inner]
    print(f"predicted response {response:.5f}; profile responses {r.min():.5f} to "
          f"{r.max():.5f}; pair ratio error {error.max():.2e}")
    assert 0.3 < response < 0.95
    assert error.max() < 1e-3
    link_s = w_sampled["wavenumber_link"].values[inner]
    link_c = w_control["wavenumber_link"].values[inner]
    np.testing.assert_allclose(link_s, link_c, rtol=0, atol=1e-5)
    # the wave's own phase difference between the members, over 2 pi times the
    # separation (the angle between wave and link changes along the track)
    lon, lat = obs["longitude"].values, obs["latitude"].values
    height = obs["altitude"].values

    def phase_at(i):
        cos = wave.perturbation(lon[i], lat[i], height[i])
        sin = replace(wave, phase=wave.phase - np.pi / 2).perturbation(
            lon[i], lat[i], height[i])
        return np.arctan2(sin, cos)

    phase = np.stack([phase_at(i) for i in range(lon.shape[0])])
    jump = np.angle(np.exp(1j * (phase[1:] - phase[:-1])))
    expected = np.abs(jump) / (2 * np.pi * w_control["separation"].values)
    np.testing.assert_allclose(np.abs(link_c), expected[inner], rtol=0.05)
