"""Quadrature rules, templates and node placement.

Tolerances:
- weights sum to 1 within 1e-14 (a sum of at most a few thousand float64
  numbers of size up to 1, rounding about 1e-16 each);
- symmetry within 1e-15 (the axes are built symmetric, so it is exact up to
  rounding of the pdf at mirrored nodes);
- placement: 1e-6 degree of bearing for nodes 100 km from the centre. The
  nodes are placed by one spherical formula (reckon) and the bearing read back
  by another (azimuth); the round trip is exact in exact arithmetic and the
  float64 error is about 1e-12 degree, so 1e-6 is a loose bound.
"""

import numpy as np
import pytest

from atmosgw.curate.geodesy import azimuth, haversine
from atmosgw.sample.blob import (
    FWHM_PER_SIGMA,
    fine_grid_required,
    gaussian_axis,
    group_by_template,
    make_template,
    offsets_to_east_north,
    place_nodes,
)

SUM_TOL = 1e-14
BEARING_TOL = 1e-6  # degrees


@pytest.mark.parametrize("n", [1, 3, 9, 33])
def test_axis_weights_sum_and_symmetry(n):
    x, w = gaussian_axis(12.0, n, 4.0)
    assert x.shape == w.shape == (n,)
    assert abs(w.sum() - 1.0) < SUM_TOL
    np.testing.assert_allclose(x, -x[::-1], rtol=0, atol=1e-12)
    np.testing.assert_allclose(w, w[::-1], rtol=0, atol=1e-15)
    assert x[n // 2] == 0.0
    if n > 1:
        assert abs(x[-1] - 4.0 * 12.0) < 1e-12
        assert w[n // 2] == w.max()


def test_axis_rejects_even_or_bad_input():
    for n in (2, 0, 4):
        with pytest.raises(ValueError, match="odd"):
            gaussian_axis(1.0, n)
    with pytest.raises(ValueError):
        gaussian_axis(-1.0, 3)


def test_template_product_sums_to_one_and_keeps_axes():
    t = make_template(60.0, 8.0, 0.4, fine_grid=(33, 9, 13), extent_sigma=4.0)
    w = t.weights()
    assert w.shape == (33, 9, 13)  # the full Cartesian product, nothing pruned
    assert abs(w.sum() - 1.0) < SUM_TOL
    np.testing.assert_allclose(w[3, 4, 5], t.wx[3] * t.wy[4] * t.wz[5],
                               rtol=1e-15, atol=0)
    assert t.weights_2d().shape == (33 * 9, 13)
    # index ix * ny + iy
    np.testing.assert_allclose(t.horizontal_weights()[2 * 9 + 5],
                               t.wx[2] * t.wy[5], rtol=1e-15, atol=0)
    assert abs(t.weights_2d().sum() - 1.0) < SUM_TOL


def test_nodes_required_follows_the_bound():
    sigma, k, eps = 63.7, 0.02, 1e-6
    n = fine_grid_required(sigma, k, eps, extent_sigma=5.0)
    c = np.sqrt(2 * np.log(1 / eps))
    h = 2 * 5.0 * sigma / (n - 1)
    assert n % 2 == 1
    assert h <= 2 * np.pi / (k + c / sigma) + 1e-12
    # the next smaller odd number would break the bound
    h_small = 2 * 5.0 * sigma / (n - 3)
    assert n == 3 or h_small > 2 * np.pi / (k + c / sigma)
    # a more demanding tolerance or wave needs at least as many nodes
    assert fine_grid_required(sigma, 2 * k, eps, 5.0) >= n
    assert fine_grid_required(sigma, k, 1e-9, 5.0) >= n
    assert fine_grid_required(sigma, 0.0, 0.5) >= 3


def test_discretised_response_is_close_to_gaussian_where_helper_says():
    # the weighted mean of cos(k x) over the nodes against exp(-(k sigma)^2 / 2)
    sigma, k, eps, extent = 20.0, 0.1, 1e-6, 6.0
    n = fine_grid_required(sigma, k, eps, extent)
    x, w = gaussian_axis(sigma, n, extent)
    got = float(np.sum(w * np.cos(k * x)))
    # tolerance: alias exp(-c^2 / 2) = eps, truncation 2 Q(6) = 2e-9; 5 eps is generous
    assert abs(got - np.exp(-0.5 * (k * sigma) ** 2)) < 5 * eps


def test_group_by_template_shares_equal_widths():
    sig = np.array([[60.0, 8.0, 0.4], [60.0 + 1e-12, 8.0, 0.4], [60.0, 8.0, 0.5],
                    [60.0, 8.0, 0.4]])
    unique, inverse = group_by_template(sig)
    assert unique.shape == (2, 3)
    assert inverse[0] == inverse[1] == inverse[3] != inverse[2]
    np.testing.assert_allclose(unique[inverse], sig, rtol=0, atol=1e-9)


def test_fwhm_sigma_relation():
    assert abs(FWHM_PER_SIGMA - 2.3548200450309493) < 1e-14


@pytest.mark.parametrize("a", [0.0, 37.0, 90.0, 227.0, -170.0])
def test_plus_x_is_at_bearing_a_and_plus_y_at_a_minus_90(a):
    lat0, lon0 = 52.0, 13.0
    lat_x, lon_x = place_nodes(lat0, lon0, a, 100.0, 0.0)
    lat_y, lon_y = place_nodes(lat0, lon0, a, 0.0, 100.0)
    bx = azimuth(lat0, lon0, lat_x, lon_x)
    by = azimuth(lat0, lon0, lat_y, lon_y)

    def diff(p, q):  # smallest signed difference of two bearings, degrees
        return (p - q + 180.0) % 360.0 - 180.0

    assert abs(diff(bx, a)) < BEARING_TOL
    assert abs(diff(by, a - 90.0)) < BEARING_TOL
    # and both are 100 km away
    assert abs(haversine(lat0, lon0, lat_x, lon_x) - 100.0) < 1e-6
    assert abs(haversine(lat0, lon0, lat_y, lon_y) - 100.0) < 1e-6


def test_zero_offset_is_the_centre_and_matlab_matrix():
    lat, lon = place_nodes(10.0, 20.0, 33.0, 0.0, 0.0)
    assert abs(lat - 10.0) < 1e-12 and abs(lon - 20.0) < 1e-12
    # the MATLAB matrix R = [cosd(90-A) -sind(90-A); sind(90-A) cosd(90-A)]
    a = 123.0
    x, y = np.array([5.0, -3.0, 40.0]), np.array([2.0, 7.0, -11.0])
    r = np.array([[np.cos(np.deg2rad(90 - a)), -np.sin(np.deg2rad(90 - a))],
                  [np.sin(np.deg2rad(90 - a)), np.cos(np.deg2rad(90 - a))]])
    east, north = r @ np.stack([x, y])
    e2, n2 = offsets_to_east_north(x, y, a)
    np.testing.assert_allclose(e2, east, rtol=0, atol=1e-12)  # float64 rounding
    np.testing.assert_allclose(n2, north, rtol=0, atol=1e-12)


def test_a_blob_centred_exactly_on_a_pole_keeps_its_shape():
    """Nodes placed by distance and bearing from the centre are congruent
    wherever the centre is (a sphere): node-to-node distances at a pole equal
    those at the equator. reckon's longitude is 0/0 at a pole (2026-12-11: the
    nodes folded onto two meridians, distances wrong by up to 480 km)."""
    t = make_template(60.0, 8.0, 1.3, fine_grid=(11, 5, 3))

    def pairwise(lat0, bearing):
        lat, lon = place_nodes(lat0, 30.0, bearing, t.x[:, None], t.y[None, :])
        lat, lon = np.ravel(lat), np.ravel(lon)
        return haversine(lat[:, None], lon[:, None], lat[None, :], lon[None, :])

    for bearing in (0.0, 37.0):
        equator = pairwise(0.0, bearing)
        for pole in (90.0, -90.0):
            np.testing.assert_allclose(pairwise(pole, bearing), equator, rtol=0,
                                       atol=1e-6)
