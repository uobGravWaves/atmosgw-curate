"""Nadir sounders (AIRS stage 1): scan geometry, the slant, the 2-D kernels,
analytic waves through the slanted blob, and native swaths through
``grid_nadir_sounders(..., like=)``.

Tolerances (stated per test): geometry to 0.01 degree / 0.01 km (the published
numbers have one decimal); the format-4 blend against an independent
transcription to 1e-12 relative (rounding of a few sums); analytic waves to
1e-3 K on a 3 K wave (the Gaussian is cut at 4 sigma, a response change of up
to 6e-5 relative per axis, and evaluated at 21 x 21 nodes and a 0.25 km grid,
whose discretisation error is below 1e-6 relative); method checks to 1e-12;
the slant-column method against the direct one to 1e-10 K (summation order).
"""

import datetime
import json
import pathlib
import tracemalloc

import numpy as np
import pytest
import scipy.io
import xarray as xr
from builders import make_obs, make_swath
from test_hybrid import LAT, LON, PS, A, B, column_pressure, hybrid_field, stored_field
from test_methods import characterisation

from atmosgw.curate.atmosphere import height_to_pressure
from atmosgw.curate.data import states, validate
from atmosgw.curate.geodesy import azimuth
from atmosgw.curate.grid import grid_nadir_sounders
from atmosgw.curate.readers import read_mat
from atmosgw.sample import auto_fine_grid as afg
from atmosgw.sample import engine as eng
from atmosgw.sample.auto_fine_grid import choose_fine_grid
from atmosgw.sample.budget import Shares, column_bytes, slant_bytes
from atmosgw.sample.characterisation import read_characterisation, table_path
from atmosgw.sample.engine import sample_column, sample_direct, sample_factored
from atmosgw.sample.fields import GriddedField, HybridLevels, PlaneWave, synthetic_field
from atmosgw.sample.files import load_plan, save_plan
from atmosgw.sample.nadir import (
    blend_coefficients,
    footprint_fwhm,
    fwhm_from_table,
    median_altitude,
    read_kernel_table,
    slant_offset,
    zenith_angle,
)
from atmosgw.sample.output import sample_model
from atmosgw.sample.plan import make_plan, plan_valid
from atmosgw.sample.weights import build_weights

R = 6371.0


# geometry


def test_edge_zenith_angle_and_footprint_widths():
    """Edge footprint (position 1 or 90): zenith angle 56.9 degrees, FWHM 22.3 km
    along track and 40.9 km across (oif_airs.m); 13.5 km both ways at nadir."""
    char = read_characterisation("airs-3d")
    for i in (1, 90):
        assert abs(abs(zenith_angle(i, char["scan"])) - 56.886) < 0.01
        along_los, across_los = footprint_fwhm(i, char)
        assert abs(across_los - 22.34) < 0.01 and abs(along_los - 40.89) < 0.01
    along_los, across_los = footprint_fwhm(45, char)
    assert abs(along_los - 13.50) < 0.01 and abs(across_los - 13.50) < 0.01
    assert zenith_angle(1, char["scan"]) < 0 < zenith_angle(90, char["scan"])


@pytest.mark.parametrize("heading", [190.0, 10.0, 100.0])
def test_alpha_points_away_from_the_track_and_matches_the_index_rule(heading):
    """alpha from the footprint positions points away from the nadir track on
    both sides: left of travel (heading - 90) for positions below 45.5, right
    (heading + 90) above, as MATLAB's index rule (negative scan angle left of the
    along-track direction); to 3 degrees (the bearing at a footprint 880 km off
    the track differs from that at the track by the convergence of the
    meridians, 1.2 degrees here). Swaths built descending, ascending, eastward."""
    obs = make_swath(n_rows=3, heading=heading)
    plan = make_plan(obs, "airs-3d")
    alpha = plan["horizontal_viewing_angle"].values[1, :, 0]
    lat, lon = obs["latitude"].values, obs["longitude"].values
    track = azimuth(lat[0, 44], lon[0, 44], lat[2, 44], lon[2, 44])
    for i, expected in ((0, track - 90.0), (40, track - 90.0), (49, track + 90.0),
                        (89, track + 90.0)):
        assert abs((alpha[i] - expected + 180.0) % 360.0 - 180.0) < 3.0, i
    beta = plan["vertical_viewing_angle"].values[1, :, 0]
    assert np.allclose(beta, np.abs(zenith_angle(np.arange(1, 91), {
        "centre_position": 45.5, "step_degrees": 1.1, "orbit_height_km": 705.0})))


def test_spherical_slant_against_a_hand_computation():
    """The point of the straight line of sight at 40 km above a footprint seen at
    beta = 56.886 degrees: by the law of cosines, (R + 40)^2 = R^2 + s^2 + 2 R s
    cos(beta), solved with numpy.roots, then the central angle from the sine
    rule; 60.51 km on the ground, to 1e-9 km. the older MATLAB flat shear 40 tan(beta) =
    61.33 km is 0.82 km more (the planning note's 0.9 km at 40 km)."""
    beta = 56.886
    b = np.deg2rad(beta)
    s = max(np.roots([1.0, 2 * R * np.cos(b), R * R - (R + 40.0) ** 2]).real)
    gamma = np.arcsin(s * np.sin(b) / (R + 40.0))
    hand = R * gamma
    assert abs(slant_offset(40.0, beta) - hand) < 1e-9
    assert abs(hand - 60.51) < 0.01
    difference = slant_offset(40.0, beta, flat=True) - slant_offset(40.0, beta)
    assert 0.7 < difference < 0.9
    assert slant_offset(0.0, beta) == 0.0
    assert abs(slant_offset(40.0, 0.0)) < 1e-12


# the 2-D kernels


def _format4_reference(lat, doy, channel, mat):
    """airs_resolution.m format 4, transcribed line by line (independent of
    nadir.blend_coefficients): the blended kernel on the table's heights."""
    def date2doy(month, day):  # MATLAB year 1 (not a leap year)
        return datetime.date(1, month, day).timetuple().tm_yday

    taper = np.full(365, np.nan)
    taper[:date2doy(2, 28)] = 0
    taper[date2doy(12, 1) - 1:] = 0
    taper[date2doy(6, 1) - 1:date2doy(8, 31)] = 1
    mam = np.arange(date2doy(3, 1), date2doy(5, 31) + 1)
    taper[mam - 1] = np.linspace(0, 1, mam.size)
    son = np.arange(date2doy(9, 1), date2doy(11, 30) + 1)
    taper[son - 1] = np.linspace(1, 0, son.size)
    regions = mat["region"]
    k = mat["kernel"][mat["channel"].index(channel)]  # (region, Z)
    if lat > 0:
        jja, djf = regions.index("PolarSummer"), regions.index("PolarWinter")
    else:
        djf, jja = regions.index("PolarSummer"), regions.index("PolarWinter")
    t = taper[np.argmin(np.abs(doy - np.arange(1, 366)))]
    polar = (1 - t) * k[djf] + t * k[jja]
    polar = polar / polar.sum()
    lats = np.linspace(-90, 90, 1801)
    tropics = np.maximum(np.cos(np.deg2rad(2 * lats)), 0)
    midlats = np.maximum(np.sin(np.abs(np.deg2rad(2 * lats))), 0)
    poles = np.maximum(np.sin(np.deg2rad(np.abs(2 * lats) - 90)), 0)
    i = np.argmin(np.abs(lat - lats))
    w = np.array([poles[i], midlats[i], tropics[i]])
    w = w / w.sum()
    return (w[0] * polar + w[1] * k[regions.index("Midlatitudes")]
            + w[2] * k[regions.index("Equatorial")])


@pytest.mark.parametrize("lat, doy", [(-75.0, 20), (-61.3, 100), (-30.0, 200),
                                      (0.0, 1), (12.34, 366), (45.0, 120),
                                      (62.0, 250), (80.0, 300), (89.9, 180)])
def test_per_footprint_2d_kernels_match_airs_resolution_format_4(lat, doy):
    """The blend coefficients times the table equal the transcribed format 4
    (1e-12 relative), for each channel; the median height is the first point of
    0:0.5:100 km where the cumulative kernel reaches half (oif_airs_2d.m)."""
    char = read_characterisation("airs-2d")
    table = read_kernel_table(table_path(char, char["kernel_file"]))
    for c, channel in enumerate(table["channel"]):
        coefficients = blend_coefficients(np.array([lat]), np.array([doy]),
                                          table["kernel"][c], table["region"])[0]
        ours = coefficients @ table["kernel"][c]
        reference = _format4_reference(lat, doy, channel, table)
        np.testing.assert_allclose(ours, reference, rtol=1e-12,
                                   atol=1e-12 * np.abs(reference).max())
        z = np.arange(0.0, 100.25, 0.5)
        r = np.interp(z, table["altitude"], reference, left=np.nan, right=np.nan)
        r[np.isnan(r)] = 0
        cs = np.cumsum(r)
        expected = z[np.flatnonzero(cs >= r.sum() / 2)[0]]
        got = median_altitude(coefficients[None], np.array([c]), table)[0]
        assert got == expected, (channel, got, expected)


def test_channels_without_a_kernel_are_refused():
    obs = make_swath(n_rows=2, product="2d", channels=("4mu", "8mu"))
    with pytest.raises(ValueError, match="8mu.*channels="):
        make_plan(obs, "airs-2d")


# analytic waves through the slanted blob


def _single_level_plan(heading=190.0, height=40.0, sigma_z=3.0, slant="spherical"):
    obs = make_swath(n_rows=1, heading=heading, heights=np.array([height]))
    plan = make_plan(obs, "airs-3d")
    plan["sigma_z"][:] = sigma_z
    plan.attrs["slant"] = slant
    plan["valid"][:] = plan_valid(plan)
    return obs, plan


@pytest.mark.parametrize("position", [0, 30, 89])
def test_plane_wave_response_of_the_flat_sheared_blob(position):
    """Flat shear (MATLAB's), plane wave A cos(k_x x + k_y y + m (z - z0) + phi)
    in the footprint's frame (x along alpha): the nodes at height z sit at
    x - z tan(beta), so the blob mean is A exp(-((k_x s_x)^2 + (k_y s_y)^2 +
    ((m - k_x tan beta) s_z)^2) / 2) cos(phi + (m - k_x tan beta)(z_c - z0) -
    k_x z0 tan beta): the Gaussian response at the effective vertical
    wavenumber, and a phase shift of k_x times the horizontal offset z_c tan(beta)
    of the blob centre. To 1e-3 K (module docstring)."""
    obs, plan = _single_level_plan(slant="flat")
    alpha = float(plan["horizontal_viewing_angle"].values[0, position, 0])
    beta = float(plan["vertical_viewing_angle"].values[0, position, 0])
    sx, sy = (float(plan[n].values[0, position, 0]) for n in ("sigma_x", "sigma_y"))
    a = np.deg2rad(alpha)
    k_x, k_y, m, phase, z0 = 2 * np.pi / 400.0, 2 * np.pi / 900.0, 2 * np.pi / 20.0, \
        0.3, 40.0
    kx = k_x * np.sin(a) - k_y * np.cos(a)  # east (y is left of x)
    ky = k_x * np.cos(a) + k_y * np.sin(a)  # north
    lat0 = float(obs["latitude"].values[0, position])
    lon0 = float(obs["longitude"].values[0, position])
    wave = PlaneWave(3.0, kx, ky, m, phase, lat0, lon0, z0)
    out = sample_direct(plan, synthetic_field([wave]), fine_grid=(21, 21, 401))
    tb = np.tan(np.deg2rad(beta))
    z_c = 40.0
    expected = 3.0 * np.exp(-0.5 * ((k_x * sx) ** 2 + (k_y * sy) ** 2
                                    + ((m - k_x * tb) * 3.0) ** 2)) \
        * np.cos(phase + (m - k_x * tb) * (z_c - z0) - k_x * z0 * tb)
    assert abs(out["temperature"][0, position, 0] - expected) < 1e-3
    assert abs(out["temperature_simple"][0, position, 0] - 3.0 * np.cos(phase)) < 1e-9


def test_horizontal_wave_phase_shift_of_the_spherical_slant():
    """Spherical slant, horizontal wave along alpha (m = 0) and a narrow kernel
    (s_z 0.5 km): the blob mean is A exp(-(k_x s_x)^2 / 2) cos(phi - k_x d(z_c)),
    d = slant_offset(40 km, beta) the horizontal offset of the blob centre, to
    1e-3 K (the slant's curvature over +/- 2 km changes the phase by < 1e-6)."""
    obs, plan = _single_level_plan(sigma_z=0.5)
    for position in (0, 60):
        alpha = float(plan["horizontal_viewing_angle"].values[0, position, 0])
        beta = float(plan["vertical_viewing_angle"].values[0, position, 0])
        sx = float(plan["sigma_x"].values[0, position, 0])
        k = 2 * np.pi / 300.0
        a = np.deg2rad(alpha)
        wave = PlaneWave(3.0, k * np.sin(a), k * np.cos(a), 0.0, 0.7,
                         float(obs["latitude"].values[0, position]),
                         float(obs["longitude"].values[0, position]), 0.0)
        out = sample_direct(plan, synthetic_field([wave]), fine_grid=(21, 3, 401))
        expected = 3.0 * np.exp(-0.5 * (k * sx) ** 2) * np.cos(
            0.7 - k * slant_offset(40.0, beta))
        assert abs(out["temperature"][0, position, 0] - expected) < 1e-3


# native swaths through the gridder


@pytest.mark.parametrize("product", ["3d", "2d"])
@pytest.mark.slow
def test_native_swath_through_grid_nadir_sounders_like_the_observations(product):
    """A load-like native swath, then plan, sample (direct; ERA5-like fixed
    levels, 250 K everywhere, so every value is 250 K to float32), then
    grid_nadir_sounders(model, like=grid_nadir_sounders(obs)): the hash is
    accepted, the gridding records agree and the NaN patterns match. One scan
    has a footprint with no position (bad geolocation; the loader gives such a
    scan a segment of its own): not sampled, and left out of both grids."""
    obs = make_swath(n_rows=6, product=product)
    main = "temperature"  # (obs: brightness_temperature in 2-D)
    obs_main = "temperature" if product == "3d" else "brightness_temperature"
    obs["latitude"].values[3, 10] = np.nan
    obs["longitude"].values[3, 10] = np.nan
    obs[obs_main].values[3, 10] = np.nan
    states.set_state(obs[f"{obs_main}_flag"].values[3, 10], True, "bad_geolocation")
    obs["segment"].values[:] = [1, 1, 1, 2, 3, 3]
    field = GriddedField(np.arange(0.0, 360.0, 0.5), np.arange(-90.0, 90.1, 0.5),
                         height_to_pressure(np.arange(0.0, 101.0, 2.0)),
                         np.full((51, 361, 720), 250.0))
    sampled = sample_model(obs, field, f"airs-{product}", method="auto")
    assert json.loads(sampled.attrs["options"])["method_used"] == "column"
    validate(sampled, "swath")
    assert sampled.attrs["characterisation"] == read_characterisation(
        f"airs-{product}")["id"]
    value = sampled[main].values
    assert np.isnan(value[3, 10]).all() and np.isfinite(value[~np.isnan(
        obs["latitude"].values)]).all()
    np.testing.assert_allclose(value[np.isfinite(value)], 250.0, rtol=0, atol=1e-4)
    assert sampled["model_time"].dims == ("along_track", "cross_track")
    obs_g = grid_nadir_sounders(obs)
    with pytest.raises(ValueError, match="gridded swath"):
        sample_model(obs_g, field, f"airs-{product}")
    model_g = grid_nadir_sounders(sampled, like=obs_g)
    validate(model_g, "swath")
    assert model_g.attrs["gridding"] == obs_g.attrs["gridding"]
    assert np.array_equal(np.isnan(model_g[main].values),
                          np.isnan(obs_g[obs_main].values))
    for name in ("latitude", "longitude", "time"):
        assert np.array_equal(model_g[name].values, obs_g[name].values,
                              equal_nan=True), name
    # the diagnostics on levels or channels, gridded like temperature
    for name in ("temperature_simple", "on_grid_fraction", "valid_weight_fraction"):
        assert model_g[name].dims == model_g[main].dims, name


# the slant-column method


def _smooth(lon, lat, logp, shift):
    return (250.0 + 10.0 * np.sin(np.deg2rad(4 * lon + shift))
            * np.cos(np.deg2rad(3 * lat)) + 8.0 * np.sin(1.3 * logp + shift))


def _two_step_field(kind):
    """Two time steps (09 and 11 UTC on the swaths' day) of a smooth field with a
    NaN patch inside the swath: "hybrid", regional (test_hybrid's levels,
    0.05 hPa to about 60 hPa, so the kernels run off both ends), or "fixed",
    global, 1 degree, its top at 70 km (the 57-66 km levels' kernels reach it)."""
    times = np.array(["2020-01-20T09:00", "2020-01-20T11:00"], dtype="datetime64[us]")
    if kind == "hybrid":
        ps = np.stack([PS, PS[::-1]])
        lon, lat = np.meshgrid(LON, LAT)
        values = np.stack([_smooth(lon[None], lat[None], np.log(column_pressure(p)),
                                   40.0 * t) for t, p in enumerate(ps)])
        values[:, 6, 9:12, 9:11] = np.nan  # ~37 km
        return GriddedField(LON, LAT, None, values, times,
                            vertical=HybridLevels(A, B, ps)), (55.0, -5.0)
    lon, lat = np.arange(0.0, 360.0, 1.0), np.arange(-90.0, 90.1, 1.0)
    p = height_to_pressure(np.arange(0.0, 70.1, 2.0))
    lon2, lat2 = np.meshgrid(lon, lat)
    values = np.stack([_smooth(lon2[None], lat2[None], np.log(p)[:, None, None],
                               40.0 * t) for t in range(2)])
    values[:, 20, 98:101, 18:22] = np.nan  # 40 km
    return GriddedField(lon, lat, p, values, times), (10.0, 20.0)


@pytest.mark.parametrize("time", ["nearest", "linear"])
@pytest.mark.parametrize("kind", ["hybrid", "fixed"])
@pytest.mark.parametrize("product", [pytest.param("3d", marks=pytest.mark.slow),
                                     "2d"])
def test_slant_column_equals_the_direct_method(product, kind, time):
    """The column method is the direct method's sum in another order: every
    output to rounding (temperature 1e-10 K, observed 3.3e-12 K: sums of up to
    9 x 9 x 201 terms near 250 K, each rounded at 3e-14 K; fractions 1e-13,
    observed 7e-15), the same NaN patterns, and the point value and times
    identical. 3-D levels 15-66 km (kernels past both ends of the hybrid field
    and the top of the fixed one), NaN patches in the swath, batches of two
    columns."""
    field, start = _two_step_field(kind)
    obs = make_swath(n_rows=3, product=product, start=start,
                     heights=np.arange(15.0, 67.0, 3.0) if product == "3d" else None)
    plan = make_plan(obs, f"airs-{product}")
    kw = {"fine_grid": (7, 5, 201), "time": time}
    direct = sample_direct(plan, field, **kw)
    column = sample_column(plan, field, batch_points=15_000, **kw)  # 2 columns a batch
    valid = column["valid_weight_fraction"]
    assert np.isfinite(column["temperature"]).any()
    assert np.isnan(column["temperature"]).any() == (product == "3d")  # (15, 66 km)
    assert np.nanmin(valid[valid > 0]) < 0.9  # the NaN patches count
    for name, values in direct.items():
        a, b = values, column[name]
        if values.dtype.kind == "M" or name in ("temperature_simple",
                                                 "model_time_fraction"):
            assert np.array_equal(a, b, equal_nan=True), name
            continue
        assert np.array_equal(np.isnan(a), np.isnan(b)), name
        tol = 1e-10 if name == "temperature" else 1e-13
        np.testing.assert_allclose(b, a, rtol=0, atol=tol, err_msg=name)


@pytest.mark.parametrize("empty", ["no geolocation", "below the kernel table"])
def test_swath_with_no_valid_measurement_samples_as_nan(empty):
    obs = make_swath(n_rows=2)
    if empty == "no geolocation":
        obs["latitude"] = obs["latitude"] * np.nan
    else:
        obs = obs.isel(level=[0])
        obs["altitude"] = obs["altitude"] * 0 + 5.0
    field = synthetic_field([], background=lambda z: 250.0 - 0.5 * z)
    sampled = sample_model(obs, field, "airs-3d", fine_grid=(3, 3, 101))
    assert sampled["temperature"].shape == obs["temperature"].shape
    assert np.isnan(sampled["temperature"].values).all()


def test_a_saved_nadir_plan_samples_as_the_observations(tmp_path):
    obs = make_swath(n_rows=2, product="2d")
    plan = make_plan(obs, "airs-2d")
    field = synthetic_field([], background=lambda z: 250.0 - 0.5 * z)
    save_plan(plan, tmp_path / "plan.nc")
    again = load_plan(tmp_path / "plan.nc")
    a = sample_model(obs, field, "airs-2d", fine_grid=(3, 3, 101))
    b = sample_model(again, field, None, fine_grid=(3, 3, 101))
    assert np.array_equal(a["temperature"].values,
                          b["temperature"].values, equal_nan=True)


def test_other_methods_refuse_nadir_plans():
    obs = make_swath(n_rows=2)
    plan = make_plan(obs, "airs-3d")
    field = GriddedField(np.arange(0.0, 360.0, 2.5), np.arange(-90.0, 90.1, 2.5),
                         height_to_pressure(np.arange(0.0, 101.0, 5.0)),
                         np.full((21, 73, 144), 250.0))
    for call in (lambda: sample_factored(plan, field),
                 lambda: build_weights(plan, field),
                 lambda: sample_model(obs, field, "airs-3d", method="table"),
                 lambda: sample_model(obs, field, "airs-3d", matlab_compat=True)):
        with pytest.raises(NotImplementedError, match="nadir sounders"):
            call()
    limb = make_plan(make_obs(n_profiles=2), characterisation(),
                     line_of_sight=np.full(2, 45.0))
    with pytest.raises(NotImplementedError, match="nadir sounders only"):
        sample_column(limb, field)
    with pytest.raises(ValueError, match="nadir"):
        make_plan(obs, "hirdls")
    with pytest.raises(ValueError, match="native swath"):
        make_plan(make_obs(n_profiles=2), "airs-3d")


# automatic node counts


@pytest.mark.parametrize("product", ["3d", "2d"])
@pytest.mark.slow
def test_automatic_node_counts_for_nadir_plans(product):
    """choose_fine_grid on a swath plan: checked with the column method on a
    subsample of whole footprints (all their levels or channels); the counts
    chosen are within the tolerance of counts refined on every axis, on the
    whole plan (2 |d| as the estimate; fully supported measurements); a looser
    tolerance (0.1 K) gives no more nodes on any axis and reaches sample_model's
    options. The field reaches 100 km: the 2-D kernels run to 80 km, so
    below that no 2-D measurement is fully supported (nothing to estimate)."""
    lon, lat = np.arange(0.0, 360.0, 1.0), np.arange(-90.0, 90.1, 1.0)
    logp = np.log(height_to_pressure(np.arange(0.0, 100.1, 2.0)))
    lon2, lat2 = np.meshgrid(lon, lat)
    field = GriddedField(lon, lat, np.exp(logp),
                         _smooth(lon2[None], lat2[None], logp[:, None, None], 0.0))
    obs = make_swath(n_rows=3, product=product, start=(10.0, 20.0))
    plan = make_plan(obs, f"airs-{product}")
    sub, n, chosen = afg._subsample(plan, 120)
    keep = np.zeros(obs.latitude.shape, dtype=bool)
    keep.flat[chosen] = True
    assert 0 < n <= plan_valid(plan).sum() and n == plan_valid(sub).sum()
    rows = np.unique(chosen // obs.sizes["cross_track"])
    np.testing.assert_array_equal(plan_valid(sub).any(axis=-1), keep[rows])

    nodes, report = choose_fine_grid(plan, field, subsample=120)
    assert report["check_method"] == "column" and report["converged"]
    assert all(k % 2 == 1 for k in nodes)
    a = sample_column(plan, field, fine_grid=nodes)
    b = sample_column(plan, field, fine_grid=tuple(2 * k - 1 for k in nodes))
    full = ((a["valid_weight_fraction"] >= afg.FULL)
            & (b["valid_weight_fraction"] >= afg.FULL))
    d = 2 * np.abs(a["temperature"] - b["temperature"])[full]
    assert d.size and np.sqrt(np.mean(d * d)) <= afg.DEFAULT_TOLERANCE[0]

    loose, _ = choose_fine_grid(plan, field, subsample=120,
                                fine_grid_tolerance=(0.1, 1.0))
    assert all(m <= k for m, k in zip(loose, nodes))
    out = sample_model(obs, field, f"airs-{product}", fine_grid_tolerance=(0.1, 1.0))
    choice = json.loads(out.attrs["options"])["fine_grid_choice"]
    assert choice["tolerance"] == [0.1, 1.0]


# the field method and the memory estimate


@pytest.mark.parametrize("make_field", [hybrid_field, stored_field])
def test_evaluate_layers_equals_evaluate_on_column_dependent_levels(make_field):
    """Bracketing each distinct column once per pressure gives the values of
    evaluate at every point (1e-12 K), NaN and on-grid flags included."""
    field = make_field()
    rng = np.random.default_rng(3)
    lon = rng.uniform(LON[0] - 1, LON[-1] + 1, (5, 7, 9))
    lat = rng.uniform(LAT[0], LAT[-1], (5, 7, 9))
    pressure = np.geomspace(0.03, 30.0, 9)
    v1, on1 = field.evaluate_layers(lon, lat, pressure)
    v2, on2 = field.evaluate(lon, lat, pressure)
    assert np.array_equal(on1, on2) and np.array_equal(np.isnan(v1), np.isnan(v2))
    assert np.isfinite(v1).any() and np.isnan(v1).any()
    np.testing.assert_allclose(v1[np.isfinite(v1)], v2[np.isfinite(v2)], rtol=0,
                               atol=1e-12)


def test_slant_estimates_cover_the_traced_peak():
    """SLANT_BYTES per node is at least the traced peak of one batch of the
    slanted chunk, and column_bytes that of a batch of columns (6 footprints of
    20 levels each), on fixed and hybrid levels."""
    shares = Shares(1 << 30)
    x = np.linspace(-20.0, 20.0, 9)
    wh = np.full(81, 1 / 81)
    z = np.linspace(10.0, 60.0, 101)
    wz = np.full((6, z.size), 1 / z.size)
    lat0, lon0 = np.full(6, 50.0), np.linspace(-15.0, -5.0, 6)
    p0, az, beta = np.full(6, 3.0), np.full(6, 80.0), np.full(6, 40.0)
    fixed = GriddedField(LON, LAT, height_to_pressure(np.arange(0.0, 81.0, 4.0)),
                         np.full((21, LAT.size, LON.size), 250.0))
    row = np.repeat(np.arange(6), 20)
    wz_levels = np.full((row.size, z.size), 1 / z.size)
    centres = (lon0[row], lat0[row], np.geomspace(0.5, 50.0, 20)[np.arange(row.size)
                                                                % 20])
    for field in (fixed, hybrid_field()):
        slanted = (eng._slanted_chunk, (field, (x, wh, x), z, wz, lat0, lon0, p0, az,
                                        beta, False, None, shares),
                   slant_bytes(6, 81, z.size))
        column = (eng._column_chunk, (field, (x, wh, x), z, wz_levels, row,
                                      (lat0, lon0, az, beta), centres, False, None,
                                      shares),
                  column_bytes(6, 81, z.size, row.size))
        for function, args, estimate in (slanted, column):
            function(*args)  # warm
            tracemalloc.start()
            before = tracemalloc.get_traced_memory()[0]
            tracemalloc.reset_peak()
            function(*args)
            peak = tracemalloc.get_traced_memory()[1] - before
            tracemalloc.stop()
            print(f"{function.__name__} {field.column_dependent}: peak "
                  f"{peak / 1e6:.2f} MB, estimate {estimate / 1e6:.2f} MB")
            assert peak <= estimate


def test_kernel_table_files_match_their_sources_where_available():
    """The netCDF tables hold the .mat values unchanged (skipped without the
    group's files; a skip is not a pass)."""
    folder = pathlib.Path.home() / "Data" / "AIRS"
    if not (folder / "airs2d_resolution.mat").is_file():
        pytest.skip("the group's AIRS .mat files are not available")
    char2, char3 = read_characterisation("airs-2d"), read_characterisation("airs-3d")
    mat = scipy.io.loadmat(folder / "airs2d_resolution.mat")
    with xr.open_dataset(table_path(char2, char2["kernel_file"])) as ds:
        assert np.array_equal(ds["kernel"].values, mat["Resolution"].transpose(2, 1, 0))
    mat = read_mat(folder / "airs3d_resolution_e5.mat")
    with xr.open_dataset(table_path(char3, "airs-3d-resolution.nc")) as ds:
        assert np.array_equal(ds["vertical_resolution"].values, mat["Res"])


def test_3d_widths_are_bilinear_in_day_of_year_and_latitude():
    """Synthetic table, linear in latitude and day of year: the interpolation is
    exact at and between cell centres (1e-12 km), continuous across a cell edge
    (-10 degrees, where the nearest cell jumps), held beyond the latitude ends,
    and across the year end (day 360 lies between days 350 and 15 + 365)."""
    doy = np.array([15.0, 46.0, 350.0])
    lat = np.array([-15.0, -5.0, 5.0])
    alt = np.array([20.0, 30.0])
    res = (10.0 + 0.1 * lat[None, :, None, None] + 0.01 * doy[:, None, None, None]
           + np.zeros((3, 3, 2, 2)))
    table = {"vertical_resolution": res, "day_of_year": doy, "latitude": lat,
             "day": np.array([0.0, 1.0]), "altitude": alt}
    got = fwhm_from_table(table, np.array([30.5, 30.5, 30.5, 30.5]),
                          np.array([-10.0 - 1e-9, -10.0 + 1e-9, -12.5, -30.0]),
                          np.ones(4), alt)
    expected = 10.0 + 0.1 * np.array([-10.0, -10.0, -12.5, -15.0]) + 0.01 * 30.5
    np.testing.assert_allclose(got[:, 0], expected, rtol=0, atol=1e-8)
    step = fwhm_from_table(table, np.array([30.5, 30.5]), np.array([-10.1, -9.9]),
                           np.ones(2), alt, nearest=True)
    assert abs(step[1, 0] - step[0, 0] - 1.0) < 1e-12  # the nearest cell's jump
    wrap = fwhm_from_table(table, np.array([360.0]), np.array([-5.0]), np.ones(1), alt)
    f = (360.0 - 350.0) / (15.0 + 365.0 - 350.0)
    np.testing.assert_allclose(wrap[0, 0], 10.0 - 0.5 + 0.01 * ((1 - f) * 350 + f * 15),
                               rtol=0, atol=1e-12)
