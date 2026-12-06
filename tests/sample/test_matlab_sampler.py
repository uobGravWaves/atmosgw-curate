"""The MATLAB-matching mode as a whole (``sample_measurement``, ``sample_track``,
``sample_model(..., matlab_compat=True)``), without any MATLAB file.

Tolerances (each stated where used, with its reason):

- temperatures from float32 model values and float32 arithmetic: 1e-3 K (the
  spacing of float32 near 250 is 1.5e-5 K; weighted sums of about 2e4
  terms add a few units);
- matching mode against the default method: see
  ``test_matching_mode_agrees_with_the_default_route``.
"""

import json
from pathlib import Path

import numpy as np
import pytest
from builders import make_obs

from atmosgw.curate.atmosphere import height_to_pressure, pressure_to_height
from atmosgw.curate.data import validate
from atmosgw.curate.geodesy import azimuth
from atmosgw.sample import matlab as ml
from atmosgw.sample.fields.analytic import PlaneWave, field_on_grid, synthetic_field
from atmosgw.sample.matlab import (
    model_from_field,
    plan_to_track,
    prepare_model,
    sample_measurement,
    sample_track,
)
from atmosgw.sample.output import sample_model
from atmosgw.sample.plan import make_plan

DATA = Path(__file__).parent / "data"
SCALAR = DATA / "test-scalar.toml"
FINE = (10.0, 2.0, 1 / 80)
F32, F64 = np.float32, np.float64


def _constant_model(value=250.0, top=0.01):
    lon = np.arange(-180.0, 180.0, 5.0)
    lat = np.arange(-90.0, 90.1, 5.0)
    pressure = 10.0 ** np.arange(3.0, np.log10(top) - 0.1, -0.5)
    t = np.full((1, lon.size, lat.size, pressure.size), value)
    return prepare_model(lon, lat, pressure, [730000.0], t)


def _measure(model, **kwargs):
    args = dict(lat=F32(30.0), lon=F32(10.0), log_prs=F32(0.0), time=730000.0,
                angle_h=F32(37.0), angle_z=F32(0.0), weight_x=F32(63.7),
                weight_y=F32(8.5), weight_z=F32(1.5))
    args.update(kwargs)
    return sample_measurement(*args.values(), model, fine_spacing=FINE)


def _wave_field(wave, top_km=70.0):
    return field_on_grid(synthetic_field([wave], background=lambda z: 250.0 - 0.5 * z),
                         np.arange(0.0, 360.0, 2.5), np.arange(-90.0, 90.1, 2.5),
                         height_to_pressure(np.arange(10.0, top_km + 0.1, 1.0)))


# one measurement


def test_constant_field_gives_the_constant_everywhere_in_the_blob():
    out = _measure(_constant_model())
    assert out["status"] == 0 and out["time_step"] == 0
    assert out["T"].dtype == np.float32
    # normalised float32 weights summed over 2e4 nodes: a few 1e-5 K
    assert abs(float(out["T"]) - 250.0) < 1e-3
    assert abs(float(out["TSimple"]) - 250.0) < 1e-3
    assert abs(float(out["valid_weight"]) - 1.0) < 1e-4  # sum of the weights


def test_status_codes_for_nan_and_pressure_range():
    model = _constant_model()  # levels 1000 ... 0.01 hPa
    assert model["MaxPrs"] == pytest.approx(1000.0, abs=1e-9)
    assert model["MinPrs"] == pytest.approx(0.01, abs=1e-9)
    for name in ("lat", "lon", "log_prs", "time", "angle_h", "weight_x", "weight_z"):
        out = _measure(model, **{name: np.nan})
        assert out["status"] == 2 and np.isnan(out["T"]) and np.isnan(out["TSimple"])
    assert _measure(model, log_prs=F32(-2.5))["status"] == 3  # above the model top
    assert _measure(model, log_prs=F32(3.1))["status"] == 4  # below the bottom level
    assert _measure(model, log_prs=F32(-2.0))["status"] == 0  # exactly at the top


def test_nan_handling_when_the_blob_leaves_the_model():
    model = _constant_model(top=0.01)
    # centre at the top level with a tall blob: half its nodes are above the model
    kwargs = dict(log_prs=F32(-2.0), weight_z=F32(3.0))
    inside = _measure(model, **kwargs)
    assert abs(float(inside["T"]) - 250.0) < 1e-3  # IncludeNaNs: the nodes with values
    assert 0.2 < float(inside["valid_weight"]) < 0.8
    out = sample_measurement(F32(30.0), F32(10.0), F32(-2.0), 730000.0, F32(37.0),
                             F32(0.0), F32(63.7), F32(8.5), F32(3.0), model,
                             fine_spacing=FINE, include_nans=False)
    assert np.isnan(out["T"]) and not np.isnan(out["TSimple"])  # NaN propagates


def test_oblique_view_zenith_angle_and_unsupported_weights_are_refused():
    model = _constant_model()
    with pytest.raises(NotImplementedError, match="ViewAngleZ"):
        _measure(model, angle_z=F32(10.0))
    with pytest.raises(NotImplementedError):
        _measure(model, weight_z=F32(-1.0))
    with pytest.raises(ValueError):
        _measure(model, weight_x=F32(0.0))


def test_kept_nodes_are_consistent_with_the_blob_and_the_cut():
    nodes = _measure(_constant_model())  # no nodes asked for
    assert "nodes" not in nodes
    out = sample_measurement(F32(30.0), F32(10.0), F32(0.0), 730000.0, F32(37.0),
                             F32(0.0), F32(63.7), F32(8.5), F32(1.5),
                             _constant_model(), fine_spacing=FINE, keep_nodes=True)
    n = out["nodes"]
    assert "Wfull" not in n  # the weights of the whole blob only if asked for
    assert out["n_nodes"] == n["kept"].size == n["W"].size == n["Lat"].size
    np.testing.assert_array_equal(n["points"], n["kept"] + 1)
    assert abs(float(n["W"].astype(np.float64).sum()) - 1) < 1e-5
    n = sample_measurement(F32(30.0), F32(10.0), F32(0.0), 730000.0, F32(37.0),
                           F32(0.0), F32(63.7), F32(8.5), F32(1.5), _constant_model(),
                           fine_spacing=FINE, keep_nodes=True,
                           keep_full_weights=True)["nodes"]
    flat = n["Wfull"].reshape(-1, order="F")
    assert np.all(np.diff(flat[n["kept"]]) <= 0)  # ranked
    assert n["Lat"].dtype == np.float32 and n["Lon"].dtype == np.float32
    # the blob is rotated: its along axis points 37 degrees clockwise from north
    big = np.argmax(np.abs(n["X"]))
    bearing = azimuth(30.0, 10.0, float(n["Lat"][big]), float(n["Lon"][big]))
    expected = 37.0 if n["X"][big] > 0 else 217.0
    assert abs(((bearing - expected + 180) % 360) - 180) < 1.0  # great circle vs plane


def test_kept_node_storage_is_limited_by_the_total_number_of_values(monkeypatch):
    # the limit counts every stored value across measurements, checked as the run
    # proceeds: one measurement stores about 10 arrays of 2e4 nodes
    obs, plan, field = _plan_and_field()
    track, weight, _ = plan_to_track(plan)
    model = model_from_field(field)
    one = sample_track(track, weight, model, fine_spacing=FINE, indices=[3],
                       keep_nodes=True)
    stored = sum(np.size(v) for v in one["nodes"][3].values())
    assert stored > 1000
    monkeypatch.setattr(ml, "MAX_KEPT_VALUES", int(2.5 * stored))
    sample_track(track, weight, model, fine_spacing=FINE, indices=[3, 4],
                 keep_nodes=True)
    with pytest.raises(ValueError, match="stored .* values after"):
        sample_track(track, weight, model, fine_spacing=FINE, indices=[3, 4, 5, 6],
                     keep_nodes=True)
    # without keep_nodes there is no limit on the number of measurements
    sample_track(track, weight, model, fine_spacing=FINE, indices=[3, 4, 5, 6])
    assert not hasattr(ml, "MAX_KEEP_NODES")


def test_height_measure_weights_the_nodes_by_the_height_they_cover():
    args = (F32(0.0), F32(63.7), F32(8.5), F32(2.0), FINE)
    x, y, p, w = ml.blob(*args)
    xh, yh, ph, wh = ml.blob(*args, vertical_measure="height")
    np.testing.assert_array_equal(xh, x)
    np.testing.assert_array_equal(ph, p)
    assert wh.dtype == w.dtype
    log_p = p[0, 0, :].astype(np.float64)
    factor = np.abs(np.gradient(pressure_to_height(10.0 ** log_p), log_p))
    # every node is multiplied by |dz/dlog10 p| (about 16 km per decade here) ...
    np.testing.assert_allclose(wh / w, np.broadcast_to(factor, w.shape), rtol=2e-6)
    assert 14.0 < factor.mean() < 20.0
    # ... so that the sum over the vertical nodes times the step in log p is the
    # integral of the Gaussian in height: 0.9973 within +-3 sigma
    height = pressure_to_height(10.0 ** log_p)
    density = np.exp(-0.5 * ((height - pressure_to_height(10.0 ** 0.0)) / 2.0) ** 2) / (
        2.0 * np.sqrt(2 * np.pi))
    integral = np.sum(density * factor) * (1 / 80)
    assert abs(integral - 0.9973) < 0.01
    # the default is MATLAB's, and an unknown measure is refused
    np.testing.assert_array_equal(ml.blob(*args, vertical_measure="log_pressure")[3], w)
    with pytest.raises(ValueError, match="vertical_measure"):
        ml.blob(*args, vertical_measure="nonsense")
    # and it reaches the whole measurement
    model = _constant_model()
    a = sample_measurement(F32(30.0), F32(10.0), F32(0.0), 730000.0, F32(37.0),
                           F32(0.0), F32(63.7), F32(8.5), F32(1.5), model,
                           fine_spacing=FINE, vertical_measure="height")
    assert abs(float(a["T"]) - 250.0) < 1e-3  # a constant field is still a constant


# track and plan


def _plan_and_field(**kwargs):
    obs = make_obs(n_profiles=5, heights=np.arange(25.0, 56.0, 5.0), **kwargs)
    wave = PlaneWave(3.0, 2 * np.pi / 4000.0, 0.0, 2 * np.pi / 20.0, 0.5, 45.0, -10.0,
                     40.0)
    return obs, make_plan(obs, SCALAR), _wave_field(wave)


def test_plan_to_track_follows_the_matlab_track_conventions():
    obs, plan, _ = _plan_and_field()
    track, weight, recon = plan_to_track(plan)
    n = plan.sizes["profile"] * plan.sizes["level"]
    # the reference file has doubles (a width given by one number holds a single
    # value stored as a double; MLS's tabulated widths are plain doubles)
    assert track["Lat"].shape == (n,) and track["Lat"].dtype == np.float64
    assert track["Time"].dtype == np.float64 and weight["X"].dtype == np.float64
    # profile-major, levels fastest (MATLAB flatten(X')): the first level-count
    # entries are the first profile
    nlev = plan.sizes["level"]
    np.testing.assert_allclose(track["Prs"][:nlev], plan["pressure"].values[0],
                               rtol=1e-6)
    np.testing.assert_array_equal(recon["x"][:nlev], 1)
    np.testing.assert_array_equal(recon["z"][:nlev], np.arange(1, nlev + 1))
    # sigma = single(FWHM) / 2.355 as oif_mergedlimb.m: a single divided by a double
    # scalar, computed in double and rounded once (not 2.355 converted to single
    # first; the arithmetic fixture and test_matlab_arithmetic.py decide that)
    assert weight["X"][0] == F32(F64(F32(150.0)) / 2.355)
    assert weight["Z"][0] == F32(F64(F32(1.0)) / 2.355)
    # the two rules differ for 165 km
    assert F32(F64(F32(165.0)) / 2.355) != F32(165.0) / F32(2.355)
    assert abs(float(weight["Y"][0]) - 20.0 / 2.355) < 1e-5
    assert set(weight["Format"]) == {"gaussian"}
    np.testing.assert_array_equal(track["ViewAngleZ"], 0)
    np.testing.assert_allclose(track["ViewAngleH"][:nlev],
                               plan["horizontal_viewing_angle"].values[0], atol=1e-5)


def test_plan_to_track_wraps_longitude_and_screens_bad_values_like_the_generator():
    obs, plan, _ = _plan_and_field()
    plan = plan.copy(deep=True)
    plan["longitude"].values[0, 0] = 190.0  # data convention 0 to 360
    plan["pressure"].values[0, 1] = 2000.0  # outside [1e-5, 1200] hPa
    track, weight, _ = plan_to_track(plan)
    assert abs(float(track["Lon"][0]) - (-170.0)) < 1e-5
    assert np.isnan(track["Lat"][1]) and np.isnan(weight["X"][1]) and np.isnan(
        track["Time"][1])
    double = plan_to_track(plan, track_dtype=np.float64, weight_dtype=np.float64)
    assert double[0]["Lat"].dtype == np.float64 and double[1]["X"].dtype == np.float64


def test_sample_track_reshapes_like_the_reconstructor_and_restricts_to_indices():
    obs, plan, field = _plan_and_field()
    track, weight, recon = plan_to_track(plan)
    model = model_from_field(field)
    full = sample_track(track, weight, model, fine_spacing=FINE, recon=recon)
    nprof, nlev = plan.sizes["profile"], plan.sizes["level"]
    assert full["status"].dtype == np.int8 and np.all(full["status"] == 0)
    assert full["T"].dtype == np.float64 and full["elapsed_seconds"] > 0
    grid = full["reconstructed"]["T"]
    assert grid.shape == (nlev, nprof) and grid.dtype == np.float32
    np.testing.assert_array_equal(grid, full["T"].reshape(nprof, nlev).T)
    assert "ViewAngleH" not in full["reconstructed"]
    assert full["reconstructed"]["Time"].dtype == np.float64
    subset = sample_track(track, weight, model, fine_spacing=FINE, indices=[3, 7])
    assert np.isnan(subset["T"][0]) and subset["status"][0] == 1
    np.testing.assert_array_equal(subset["T"][[3, 7]], full["T"][[3, 7]])
    # the whole read_track-style dict can be passed as the track
    both = sample_track({"Track": track, "Weight": weight, "Recon": recon}, None,
                        model, fine_spacing="HIRDLS", indices=[3])
    assert both["T"][3] == full["T"][3]


def test_sample_track_refuses_oblique_views_and_other_weight_formats():
    obs, plan, field = _plan_and_field()
    track, weight, recon = plan_to_track(plan)
    model = model_from_field(field)
    oblique = dict(track, ViewAngleZ=np.full_like(track["ViewAngleZ"], 5.0))
    with pytest.raises(NotImplementedError, match="ViewAngleZ"):
        sample_track(oblique, weight, model, fine_spacing=FINE)
    other = dict(weight, Format=np.array(["specified_2d_x"] * weight["X"].size))
    with pytest.raises(NotImplementedError, match="gaussian"):
        sample_track(track, other, model, fine_spacing=FINE)
    with pytest.raises(ValueError, match="fine_spacing"):
        sample_track(track, weight, model, fine_spacing="nonsense")
    with pytest.raises(TypeError):
        sample_track(track, weight, None, fine_spacing=FINE)


# sample_model


def test_default_fine_grid_of_hirdls_and_saber_is_the_two_km_entry():
    from atmosgw.sample.output import _matlab_fine_spacing

    # MATLAB's entry for tracks NAMED HIRDLS or SABER; the merged-limb generator and
    # both large references use limb_regions, (10, 0.5, 1/80), which must be asked for
    for name in ("HIRDLS", "SABER"):
        assert _matlab_fine_spacing(None, {"instrument": name}) == (10.0, 2.0, 1 / 80)
    assert _matlab_fine_spacing("limb_regions", {"instrument": "HIRDLS"}) == (
        10.0, 0.5, 1 / 80)
    with pytest.raises(ValueError, match="fine_spacing"):
        _matlab_fine_spacing(None, {"instrument": "MLS"})


def test_sample_model_matlab_mode_output_and_options():
    obs, plan, field = _plan_and_field()
    out = sample_model(obs, field, SCALAR, matlab_compat=True, fine_spacing=FINE)
    validate(out, "profile")
    options = json.loads(out.attrs["options"])
    assert options["matlab_compat"] and options["method_used"] == "matlab"
    assert options["fine_spacing"] == list(FINE) and options["blob_scale"] == 3.0
    # only the settings this mode used (not the default mode's nodes, extent, ...)
    assert not {"fine_grid", "extent_sigma", "time", "method"} & set(options)
    assert options["min_signal"] == 0.97
    default = json.loads(sample_model(obs, field, SCALAR).attrs["options"])
    assert {"fine_grid", "extent_sigma", "time", "method"} <= set(default)
    assert "arithmetic longitude mean" in options["line_of_sight_rule"] or (
        "file_variable" in options["line_of_sight_rule"])
    assert out["temperature"].dtype == np.float32
    assert np.isnan(out["on_grid_fraction"].values).all()
    assert np.all(out["valid_weight_fraction"].values > 0.99)
    assert json.loads(sample_model(obs, field, SCALAR)
                      .attrs["options"])["matlab_compat"] is False


def test_sample_model_matlab_mode_needs_a_gridded_field_and_a_fine_grid():
    obs, _, field = _plan_and_field()
    analytic = synthetic_field([PlaneWave(1.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 40.0)],
                               background=250.0)
    with pytest.raises(TypeError, match="GriddedField"):
        sample_model(obs, analytic, SCALAR, matlab_compat=True, fine_spacing=FINE)
    with pytest.raises(ValueError, match="fine_spacing"):
        sample_model(obs, field, SCALAR, matlab_compat=True)  # TESTSCALAR is not listed
    with pytest.raises(TypeError, match="matlab_compat"):
        sample_model(obs, field, SCALAR, matlab_compat="other")


def test_model_time_step_choice_matches_the_default_route():
    # three model steps, the observations (12:00:00 to 12:01:00) nearest the
    # second; a different field in each, so a wrong step shows
    obs = make_obs(n_profiles=5, heights=np.arange(25.0, 56.0, 5.0))
    times = np.array(["2007-01-01T06:00", "2007-01-01T12:00:30", "2007-01-01T18:00"],
                     dtype="datetime64[us]")
    wave = PlaneWave(3.0, 2 * np.pi / 4000.0, 0.0, 2 * np.pi / 20.0, 0.5, 45.0,
                     -10.0, 40.0)
    base = _wave_field(wave)
    values = np.stack([np.asarray(base.values()) + 10.0 * i for i in range(3)])
    values = values.reshape(3, base.pressure.size, base.latitude.size,
                            base.longitude.size)
    field = type(base)(base.longitude, base.latitude, base.pressure, values, times)
    matlab = sample_model(obs, field, SCALAR, matlab_compat=True, fine_spacing=FINE)
    default = sample_model(obs, field, SCALAR)
    np.testing.assert_array_equal(matlab["model_time"].values,
                                  default["model_time"].values)
    np.testing.assert_array_equal(matlab["model_time_offset_seconds"].values,
                                  default["model_time_offset_seconds"].values)
    assert np.all(matlab["model_time"].values == times[1])
    # the step's own offset (10 K per step) is in the values: a wrong step would
    # differ by 10 K, the tolerance is that of the test below (0.02 A + 3e-3 K)
    np.testing.assert_allclose(matlab["temperature"].values,
                               default["temperature"].values, rtol=0,
                               atol=0.02 * 3.0 + 3e-3)


@pytest.mark.slow  # CI runs it on one cell only
def test_matching_mode_agrees_with_the_default_route():
    # Known differences (docs/matlab_differences.md): the matching mode cuts
    # the blob at 3 sigma
    # and keeps 97 % of the weight (Q1), puts the vertical nodes in log p with no
    # Jacobian (Q2), uses sigma = FWHM / 2.355 (relative width 8.6e-5) and float32
    # (Q3). All of them change the blob's response to the wave, so the difference
    # scales with the wave's amplitude A, and it must vanish for a field with no
    # wave. Tolerance: 0.02 A (observed: at most 0.0096 A, for a 800 km horizontal
    # wave with a 30 km vertical wavelength) plus 3e-3 K for the gradient of the
    # background (-0.5 K/km: observed 1e-3 K from the vertical node density) and
    # float32.
    waves = [PlaneWave(0.0, 0.0, 0.0, 0.3, 0.5, 45.0, -10.0, 40.0),
             PlaneWave(3.0, 2 * np.pi / 4000.0, 0.0, 2 * np.pi / 20.0, 0.5, 45.0, -10.0,
                       40.0),
             PlaneWave(3.0, 2 * np.pi / 800.0 * 0.6, 2 * np.pi / 800.0 * 0.8,
                       2 * np.pi / 30.0, 0.5, 45.0, -10.0, 40.0),
             PlaneWave(3.0, 0.0, 0.0, 2 * np.pi / 10.0, 0.5, 45.0, -10.0, 40.0)]
    for wave in waves:
        field = _wave_field(wave)
        for los in (0.0, 37.0, 120.0):
            obs = make_obs(n_profiles=5, heights=np.arange(25.0, 56.0, 5.0),
                           los_value=los)
            matlab = sample_model(obs, field, SCALAR, matlab_compat=True,
                                  fine_spacing=FINE)
            default = sample_model(obs, field, SCALAR)
            got = matlab["temperature"].values.astype(float)
            want = default["temperature"].values.astype(float)
            assert np.array_equal(np.isnan(got), np.isnan(want))
            assert np.all(np.abs(got - want) <= 0.02 * wave.amplitude + 3e-3)
            # the point values differ only by float32 interpolation (1e-3 K)
            np.testing.assert_allclose(matlab["temperature_simple"].values,
                                       default["temperature_simple"].values,
                                       rtol=0, atol=1e-3)


# the line-of-sight option


def test_arithmetic_longitude_mean_reproduces_the_matlab_fault():
    # as in test_plan: one profile straddling the dateline
    obs = make_obs(n_profiles=6, spacing_km=30.0, start=(10.0, 179.7), bearing=90.0)
    lon = obs["longitude"].values
    half = lon.shape[1] // 2
    lon[2, :half], lon[2, half:] = 179.995, -179.995
    circular = make_plan(obs, DATA / "test-track.toml")
    arithmetic = make_plan(obs, DATA / "test-track.toml", matlab_compat=True)
    assert "arithmetic" in arithmetic.attrs["line_of_sight_rule"]
    assert "arithmetic" not in circular.attrs["line_of_sight_rule"]
    lat = obs["latitude"].values[:, 0]
    mean_lon = lon.mean(axis=1)  # about -2 degrees for the straddling profile
    expected = np.full(6, np.nan)
    expected[1:] = azimuth(lat[:-1], mean_lon[:-1], lat[1:], mean_lon[1:])
    expected[:2] = expected[2]
    expected = (expected - 90.0 + 180) % 360 - 180
    got = arithmetic["horizontal_viewing_angle"].values[:, 0]
    # the wrapped values are compared as angles (tolerance 1e-6 degree: the
    # same formulas)
    assert np.all(np.abs((got - expected + 180) % 360 - 180) < 1e-6)
    assert np.abs(circular["horizontal_viewing_angle"].values[2, 0]) < 1.0
    assert abs(got[2]) > 20.0  # the fault: tens of degrees off
    with pytest.raises(TypeError, match="matlab_compat"):
        make_plan(obs, DATA / "test-track.toml", matlab_compat="arithmetic")
