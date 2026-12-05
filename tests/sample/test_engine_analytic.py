"""The direct method against exact answers: plane waves.

A plane wave T' = A cos(kx E + ky N + m (z - z0) + phi) in local Cartesian
coordinates about a reference point, sampled by a Gaussian blob centred at that
point, has the exact response (``gaussian_response``)

    R = exp(-((k_along sigma_x)^2 + (k_across sigma_y)^2 + (m sigma_z)^2) / 2)

with the sampled value A R cos(phi) (the Gaussian is even, so only the cosine
part survives at the centre).

Quadrature error budget (stated, used for the tolerances below). Nodes come
from ``fine_grid_required`` with eps = 1e-7 (the nearest alias of the discrete sum
is about exp(-c^2/2) = eps of the amplitude) and extent_sigma = 6, whose
truncation error is 2 Q(6) = 2e-9 of the amplitude. Both are far below the
1e-5 K tolerance used on a 1 K wave; the other errors are float64 rounding of
the great-circle round trip (about 1e-12).
"""

import numpy as np
import pytest
from builders import make_obs

from atmosgw.curate.atmosphere import pressure_to_height
from atmosgw.curate.geodesy import km2deg, reckon
from atmosgw.sample.blob import fine_grid_required, fwhm_to_sigma
from atmosgw.sample.engine import sample_direct
from atmosgw.sample.fields import PlaneWave, gaussian_response, synthetic_field
from atmosgw.sample.plan import make_plan

AMPLITUDE = 1.0  # K
TOL = 1e-5  # K, quadrature error budget in the module docstring
EPS = 1e-7
EXTENT = 6.0
HEIGHT = 40.0  # km
LAT0, LON0 = 52.0, 13.0
PHASES = 2 * np.pi * np.arange(8) / 8
SIGMA_ALONG, SIGMA_ACROSS, SIGMA_VERT = (float(fwhm_to_sigma(w))
                                         for w in (150.0, 20.0, 3.0))


def characterisation(along=150.0, across=20.0, vertical=3.0):
    return {"id": "ANALYTIC-test/1", "instrument": "ANALYTIC", "product": "temperature",
            "kernel": "gaussian", "sha256": "",
            "widths_fwhm_km": {"along": along, "across": across, "vertical": vertical},
            "line_of_sight": {"rule": "saber_los"},
            "sources": {k: "test" for k in ("along", "across", "vertical",
                                            "line_of_sight")}}


def one_point_plan(lat, lon, azimuth, **widths):
    obs = make_obs(n_profiles=1, heights=np.array([HEIGHT]))
    obs["latitude"] = (("profile", "level"), np.array([[lat]]))
    obs["longitude"] = (("profile", "level"), np.array([[lon]]))
    return make_plan(obs, characterisation(**widths), line_of_sight=[azimuth])


def wave_from_blob_frame(k_along, k_across, m, azimuth, phase, lat0=LAT0, lon0=LON0):
    """A plane wave with the given wavenumbers in the blob frame (inverse of
    k_along = kx sin A + ky cos A, k_across = -kx cos A + ky sin A)."""
    a = np.deg2rad(azimuth)
    kx = k_along * np.sin(a) - k_across * np.cos(a)
    ky = k_along * np.cos(a) + k_across * np.sin(a)
    z0 = float(_height_of(plan_pressure()))
    return PlaneWave(AMPLITUDE, kx, ky, m, phase, lat0, lon0, z0)


def plan_pressure():
    return make_obs(n_profiles=1, heights=np.array([HEIGHT]))["pressure"].values[0, 0]


def _height_of(p):
    return pressure_to_height(p)


def nodes_for(k_along, k_across, m):
    return (fine_grid_required(SIGMA_ALONG, abs(k_along), EPS, EXTENT),
            fine_grid_required(SIGMA_ACROSS, abs(k_across), EPS, EXTENT),
            fine_grid_required(SIGMA_VERT, abs(m), EPS, EXTENT))


def fit_cos_sin(phases, values):
    """Least-squares a, b in values = a cos(phase) + b sin(phase)."""
    design = np.stack([np.cos(phases), np.sin(phases)], axis=1)
    (a, b), *_ = np.linalg.lstsq(design, values, rcond=None)
    return a, b


def sample_phases(plan, k_along, k_across, m, azimuth, lat0=LAT0, lon0=LON0):
    fine_grid = nodes_for(k_along, k_across, m)
    sampled, point = [], []
    for phase in PHASES:
        wave = wave_from_blob_frame(k_along, k_across, m, azimuth, phase, lat0, lon0)
        result = sample_direct(plan, synthetic_field([wave]), fine_grid=fine_grid,
                               extent_sigma=EXTENT)
        sampled.append(result["temperature"][0, 0])
        point.append(result["temperature_simple"][0, 0])
    return np.array(sampled), np.array(point), result


WAVES = [  # (k_along, k_across, m) in rad/km: wavelengths along / across / vertical
    (2 * np.pi / 400.0, 0.0, 0.0),
    (0.0, 2 * np.pi / 60.0, 0.0),
    (0.0, 0.0, 2 * np.pi / 8.0),
    (2 * np.pi / 400.0, 2 * np.pi / 120.0, 2 * np.pi / 12.0),
]


@pytest.mark.parametrize("azimuth", [0.0, 37.0, 90.0, 227.0, -170.0])
@pytest.mark.parametrize("k_along, k_across, m", WAVES)
def test_plane_wave_at_its_reference_point(azimuth, k_along, k_across, m):
    plan = one_point_plan(LAT0, LON0, azimuth)
    sampled, point, result = sample_phases(plan, k_along, k_across, m, azimuth)
    wave = wave_from_blob_frame(k_along, k_across, m, azimuth, 0.0)
    response = gaussian_response(wave, SIGMA_ALONG, SIGMA_ACROSS, SIGMA_VERT, azimuth)
    real, imaginary = fit_cos_sin(PHASES, sampled)
    # the cosine part is A R; the sine part is 0 at the centre (even blob)
    assert abs(real - AMPLITUDE * response) < TOL
    assert abs(imaginary) < TOL
    # the point value is the wave itself at the centre, A cos(phi), to
    # float64 rounding of the great-circle round trip (1e-9 K)
    np.testing.assert_allclose(point, AMPLITUDE * np.cos(PHASES), rtol=0, atol=1e-9)
    assert result["on_grid_fraction"][0, 0] == pytest.approx(1.0, abs=1e-14)
    assert result["valid_weight_fraction"][0, 0] == pytest.approx(1.0, abs=1e-14)
    assert np.isnat(result["model_time"][0, 0])
    assert np.isnan(result["model_time_offset_seconds"][0, 0])


def test_displaced_blob_gets_the_phase_of_its_centre():
    # blob centre 20 km from the reference point, long wave (500 km along x):
    # the sampled phase is the wave's phase at the centre, theta = k . (E, N).
    # Tolerance 1e-4 K (found: 3e-6): the wave is plane in the tangent plane of
    # the reference point, the blob is placed on the sphere about its own
    # centre; the two differ by at most about k * d * L / R = 0.0126 * 20 * 130
    # / 6371 = 5e-3 rad at the blob's far nodes (weight ~1e-4), and much less
    # where the weight is.
    azimuth, distance, bearing = 60.0, 20.0, 100.0
    lat, lon = reckon(LAT0, LON0, km2deg(distance), bearing)
    plan = one_point_plan(lat, lon, azimuth)
    k_along, k_across, m = 2 * np.pi / 500.0, 0.0, 0.0
    sampled, _, _ = sample_phases(plan, k_along, k_across, m, azimuth)
    wave = wave_from_blob_frame(k_along, k_across, m, azimuth, 0.0)
    east = distance * np.sin(np.deg2rad(bearing))
    north = distance * np.cos(np.deg2rad(bearing))
    theta = wave.kx * east + wave.ky * north
    response = gaussian_response(wave, SIGMA_ALONG, SIGMA_ACROSS, SIGMA_VERT, azimuth)
    real, imaginary = fit_cos_sin(PHASES, sampled)
    # sampled(phi) = A R cos(phi + theta) = A R (cos theta cos phi - sin theta sin phi)
    assert abs(real - AMPLITUDE * response * np.cos(theta)) < 1e-4
    assert abs(imaginary + AMPLITUDE * response * np.sin(theta)) < 1e-4
    assert abs(np.sin(theta)) > 0.05  # the test does exercise a non-zero sine part


@pytest.mark.parametrize("azimuth", [30.0, 120.0, 210.0, -50.0])
def test_oblique_wave_distinguishes_the_true_geometry(azimuth):
    """Blob 150 km (along) x 20 km (across) FWHM, sigma 63.7 x 8.49 km; a
    horizontal wave with k_along = 0.012 and k_across = 0.02 rad/km in the
    blob frame (wavelength 524 km along, 314 km across; oblique to the line of
    sight). True response exp(-0.5 ((0.012 * 63.7)^2 + (0.02 * 8.49)^2)) =
    0.736. A mirrored azimuth (-A or 180 - A) puts nearly all the wavenumber
    along the long axis (responses about 0.33-0.38) and swapped long/short
    axes gives about 0.44, so the wrong geometries differ from the true one by
    0.3 or more (the exact numbers are printed by ``pytest -s``). The sampled
    amplitude must match the true response within 1e-4 and differ from each
    wrong alternative by at least 0.05."""
    k_along, k_across, m = 0.012, 0.02, 0.0
    plan = one_point_plan(LAT0, LON0, azimuth)
    sampled, _, _ = sample_phases(plan, k_along, k_across, m, azimuth)
    wave = wave_from_blob_frame(k_along, k_across, m, azimuth, 0.0)
    real, imaginary = fit_cos_sin(PHASES, sampled)
    response = gaussian_response(wave, SIGMA_ALONG, SIGMA_ACROSS, SIGMA_VERT, azimuth)
    wrong = {
        "mirrored -A": gaussian_response(wave, SIGMA_ALONG, SIGMA_ACROSS, SIGMA_VERT,
                                         -azimuth),
        "mirrored 180-A": gaussian_response(wave, SIGMA_ALONG, SIGMA_ACROSS,
                                            SIGMA_VERT, 180.0 - azimuth),
        "swapped axes": gaussian_response(wave, SIGMA_ACROSS, SIGMA_ALONG,
                                          SIGMA_VERT, azimuth),
    }
    assert response == pytest.approx(0.736, abs=1e-3)
    assert abs(real - response) < 1e-4
    assert abs(imaginary) < 1e-4
    for name, alternative in wrong.items():
        assert abs(real - alternative) > 0.05, name
    print(f"A={azimuth}: true {response:.5f} sampled {real:.5f} "
          + " ".join(f"{k} {v:.5f}" for k, v in wrong.items()))


def test_background_alone_is_returned_and_weights_sum_to_one():
    plan = one_point_plan(LAT0, LON0, 10.0)
    field = synthetic_field([], background=lambda z: 300.0 - 2.0 * z)
    result = sample_direct(plan, field, fine_grid=(9, 5, 15), extent_sigma=EXTENT)
    # a linear background is averaged exactly (even blob) apart from truncation of
    # the weights, which are renormalised: 1e-9 K
    centre = 300.0 - 2.0 * float(_height_of(plan_pressure()))
    assert abs(result["temperature"][0, 0] - centre) < 1e-9
    assert abs(result["temperature_simple"][0, 0] - centre) < 1e-9


def test_batches_do_not_change_the_result():
    obs = make_obs(n_profiles=3, heights=np.array([30.0, 40.0, 50.0]))
    plan = make_plan(obs, characterisation(), line_of_sight=[10.0, 50.0, 90.0])
    wave = PlaneWave(1.0, 0.01, 0.02, 0.3, 0.4, 40.0, -20.0, 40.0)
    field = synthetic_field([wave], background=250.0)
    one = sample_direct(plan, field, fine_grid=(9, 5, 7), batch_points=10**7)
    small = sample_direct(plan, field, fine_grid=(9, 5, 7), batch_points=1)
    # same arithmetic on the same nodes, only chunked: identical to 1e-12 K
    # (matrix-vector product summation order may differ in the last bits)
    np.testing.assert_allclose(one["temperature"], small["temperature"],
                               rtol=0, atol=1e-12)
    assert np.isfinite(one["temperature"]).all()
