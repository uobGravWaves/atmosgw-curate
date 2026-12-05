"""MATLAB-compatible helpers (``atmosgw.sample._compat``) against hand-worked
answers, closed forms, ``scipy`` and ``atmosgw.curate.geodesy``.

Tolerances:

- float64 closed forms: 1e-14 relative (a few rounding errors);
- float32 results against float64 truth: a few units of float32 epsilon
  (1.2e-7) relative, stated where used;
- ``colon`` values: exact where the answer is representable, otherwise the
  stated spacing of the class.
"""

import numpy as np
import pytest
from scipy.stats import norm

from atmosgw.curate.geodesy import reckon as reckon64
from atmosgw.sample._compat import (
    arith,
    atan2d,
    colon,
    cosd,
    fma,
    km_to_deg,
    log10,
    normpdf,
    quadadd,
    reckon,
    result_class,
    sequential_sum,
    sind,
    stable_descending_order,
    wrap_to_180,
)

EPS32 = float(np.finfo(np.float32).eps)


# colon


def test_colon_integers_and_decreasing_steps():
    np.testing.assert_array_equal(colon(1, 1, 5), [1, 2, 3, 4, 5])
    np.testing.assert_array_equal(colon(5, -2, 0), [5, 3, 1])
    np.testing.assert_array_equal(colon(0, 2.5, 5), [0, 2.5, 5])


def test_colon_empty_and_nan_and_infinite():
    assert colon(1, 1, 0).size == 0
    assert colon(0, -1, 1).size == 0
    assert colon(0, 0, 1).size == 0
    assert np.isnan(colon(np.nan, 1, 5)).all() and colon(np.nan, 1, 5).size == 1
    with pytest.raises(ValueError):
        colon(0, 1, np.inf)


def test_colon_reaches_the_stop_value_through_rounding():
    # 0:0.1:1 has 11 elements although 1/0.1 is 10 to within rounding, and the
    # last is exactly 1; 0.1 * 3 is 0.30000000000000004 but 0:0.1:0.3 stops at 0.3
    r = colon(0.0, 0.1, 1.0)
    assert r.size == 11 and r[-1] == 1.0
    np.testing.assert_allclose(r, np.arange(11) * 0.1, rtol=0, atol=1e-15)
    r = colon(0.0, 0.1, 0.3)
    assert r.size == 4 and r[-1] <= 0.3
    # never past the stop value, and the count is a floor
    r = colon(0.0, 0.3, 1.0)
    np.testing.assert_allclose(r, [0, 0.3, 0.6, 0.9], rtol=0, atol=1e-15)


def test_colon_is_exactly_antisymmetric_about_zero():
    # the second half is counted back from the end and an odd count has the
    # midpoint in the middle, so -a:d:a is exactly symmetric
    for step in (0.1, 0.3, 0.7):
        for count in (6, 7):  # even and odd number of intervals
            stop = count * step
            r = colon(-stop, step * 2 if count == 7 else step, stop)
            np.testing.assert_array_equal(r + r[::-1], 0.0)
    r = colon(-1.0, 0.1, 1.0)
    assert r.size == 21 and r[10] == 0.0


def test_colon_grid_not_symmetric_and_without_zero():
    # a blob axis -3 sigma : 10 : 3 sigma with 3 sigma = 191.08 km: 39 points
    # from -191.08 to 188.92, which does not contain 0 (nearest -1.08 and 8.92)
    x = colon(-191.08, 10.0, 191.08)
    assert x.size == 39
    assert x[0] == -191.08
    np.testing.assert_allclose(x[-1], 188.92, rtol=0, atol=1e-12)  # 38 * 10 - 191.08
    assert np.abs(x).min() == pytest.approx(1.08, abs=1e-12)
    assert not np.any(x == 0)


def test_colon_single_precision_class_and_values():
    x = colon(np.float32(-191.07), 10.0, np.float32(191.07))  # double step: single
    assert x.dtype == np.float32 and x.size == 39
    # float32 spacing near 190 is 1.5e-5; arithmetic in float32 adds a few units
    np.testing.assert_allclose(x, -191.07 + 10.0 * np.arange(39), rtol=0, atol=1e-4)
    assert colon(0.0, 1.0, 3.0, dtype=np.float32).dtype == np.float32
    assert colon(0.0, 1.0, np.float32(3.0)).dtype == np.float32  # MATLAB: single wins
    assert colon(0.0, 1.0, 3.0).dtype == np.float64
    # a double step is NOT rounded to single (the arithmetic fixture shows MATLAB
    # keeps it): the elements are a + k * 0.1 in double, rounded to single
    s = colon(np.float32(0.0), 0.1, np.float32(1.0))
    assert s.size == 11 and s[-1] <= np.float32(1.0)
    np.testing.assert_array_equal(s, (np.arange(11) * 0.1).astype(np.float32))


def test_colon_counts_a_range_within_rounding_of_an_integer_as_matlab_does():
    # cases recorded in the arithmetic fixture (MATLAB R2024b): the stop value is
    # a few eps short of a whole number of steps and the extra element is kept; the
    # first version of this function gave 1 and 2 elements
    assert colon(0.3, 0.1, 0.3999999999999999).size == 2
    assert colon(17.2, 0.1, 17.39999999999999).size == 3
    assert colon(np.float32(0.3), np.float32(0.1), np.float32(0.39999995)).size == 2
    # far enough short of it (here 1e-9) the extra element is not kept
    assert colon(0.0, 0.1, 0.3 - 1e-9).size == 3


def test_fma_rounds_once_and_the_sequential_sum_adds_in_order():
    a = 1 + 2.0 ** -30
    b = 1 - 2.0 ** -30
    assert fma(a, b, -1.0) == -(2.0 ** -60)  # a*b rounds to 1 first otherwise
    assert a * b - 1.0 == 0.0
    big = np.array([1e8] + [1.0] * 2000, dtype=np.float32)
    assert sequential_sum(big) == np.float32(1e8)  # each +1 is lost at spacing 8
    assert np.sum(big, dtype=np.float32) > np.float32(1e8) + 1000  # NumPy adds pairwise
    assert sequential_sum(np.array([np.nan, 1.0, 2.0], dtype=np.float32)) == 3.0
    assert sequential_sum(np.array([np.nan], dtype=np.float32)) == 0.0


def test_single_with_double_is_computed_in_double_and_rounded_once():
    # the generator's single(165)/2.355: 70.06369781, not 70.06369018
    assert arith(np.divide, np.float32(165), 2.355) == np.float32(70.06369781)
    # the other rule, 2.355 made single first, gives a different number
    assert np.float32(165) / np.float32(2.355) == np.float32(70.06369018)
    assert arith(np.divide, np.float32(165), 2.355).dtype == np.float32
    assert arith(np.add, 1.0, 2.0).dtype == np.float64
    assert log10(np.float32(1000.0)).dtype == np.float32 and log10(1000.0) == 3.0
    assert np.isinf(log10(0.0)) and log10(0.0) < 0


# wrapTo180


def test_wrap_to_180_keeps_plus_and_minus_180_and_wraps_the_rest():
    angle = np.array([-180, -179, 0, 179, 180, 181, -181, 360, 540, -540, 720, 359])
    expected = np.array([-180, -179, 0, 179, 180, -179, 179, 0, 180, -180, 0, -1])
    np.testing.assert_array_equal(wrap_to_180(angle), expected)
    single = wrap_to_180(np.array([181.0, 540.0], dtype=np.float32))
    assert single.dtype == np.float32
    np.testing.assert_array_equal(single, [-179.0, 180.0])
    assert np.isnan(wrap_to_180(np.array([np.nan]))[0])


# degree trigonometry


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_sind_cosd_exact_at_multiples_of_90(dtype):
    a = np.array([-450, -270, -180, -90, 0, 90, 180, 270, 360, 450], dtype=dtype)
    sin_expected = np.array([-1, 1, 0, -1, 0, 1, 0, -1, 0, 1])
    cos_expected = np.array([0, 0, -1, 0, 1, 0, -1, 0, 1, 0])
    np.testing.assert_array_equal(sind(a), sin_expected)
    np.testing.assert_array_equal(cosd(a), cos_expected)
    assert sind(a).dtype == dtype


def test_sind_cosd_elsewhere_close_to_numpy():
    a = np.array([10.0, 30.0, 45.0, 123.0, -77.0, 301.5])
    np.testing.assert_allclose(sind(a), np.sin(np.deg2rad(a)), rtol=1e-14, atol=1e-16)
    np.testing.assert_allclose(cosd(a), np.cos(np.deg2rad(a)), rtol=1e-14, atol=1e-16)
    a32 = a.astype(np.float32)
    np.testing.assert_allclose(sind(a32), np.sin(np.deg2rad(a)), rtol=0,
                               atol=4 * EPS32)  # float32 argument and result


def test_atan2d_exact_on_the_axes_and_close_elsewhere():
    y = np.array([0, 1, 0, -1, 0, 0, 1], dtype=np.float32)
    x = np.array([1, 0, -1, 0, 0, 1, 1], dtype=np.float32)
    out = atan2d(y, x)
    np.testing.assert_array_equal(out[:6], [0, 90, 180, -90, 0, 0])
    assert abs(float(out[6]) - 45.0) < 1e-5  # float32: 45 * 1.2e-7 * a few
    assert out.dtype == np.float32
    assert atan2d(-0.0, -1.0) == -180.0  # the sign of a zero y is kept


# normpdf


def test_normpdf_matches_scipy_in_double_and_single():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 5, 200)
    got = normpdf(x, 1.5, 2.5)
    np.testing.assert_allclose(got, norm.pdf(x, 1.5, 2.5), rtol=1e-14, atol=0)
    got32 = normpdf(x.astype(np.float32), 0.0, np.float32(2.5))
    assert got32.dtype == np.float32
    # float32 chain of 6 operations: the exponent q = z^2 / 2 carries a relative
    # rounding error of a few eps, which becomes q times that in exp(-q)
    want = norm.pdf(x.astype(np.float32), 0, 2.5)
    q = 0.5 * (x.astype(np.float32) / 2.5) ** 2
    assert np.all(np.abs(got32 - want) <= 8 * EPS32 * (1 + q) * want)


def test_normpdf_class_rule_and_nonpositive_sigma():
    # double x and mu with a single sigma (the vertical density): single
    z = normpdf(np.array([39.9, 40.0, 40.1]), 40.0, np.float32(1.5))
    assert z.dtype == np.float32
    assert z[1] == pytest.approx(1 / (1.5 * np.sqrt(2 * np.pi)), rel=4 * EPS32)
    assert normpdf(np.array([1.0]), 0.0, 1.0).dtype == np.float64
    assert np.isnan(normpdf(1.0, 0.0, 0.0)) and np.isnan(normpdf(1.0, 0.0, -2.0))


# ordering


def test_stable_descending_order_ties_and_nans():
    a = np.array([0.5, np.nan, 1.0, 0.5, np.nan, 2.0, 1.0, 0.0, -0.0])
    # NaNs first in original order, then 2.0, the 1.0s (2, 6), the 0.5s (0, 3),
    # then the zeros (7 before 8: +0 and -0 are equal)
    np.testing.assert_array_equal(stable_descending_order(a),
                                  [1, 4, 5, 2, 6, 0, 3, 7, 8])
    np.testing.assert_array_equal(stable_descending_order(np.full(5, 0.25)),
                                  [0, 1, 2, 3, 4])


# distances and positions


def test_quadadd_and_km_to_deg():
    assert quadadd(3.0, 4.0) == 5.0
    assert quadadd(np.float32(3), np.float32(4)).dtype == np.float32
    np.testing.assert_allclose(km_to_deg(6371.0 * np.pi / 180), 1.0, rtol=1e-14)
    k32 = km_to_deg(np.float32(111.19493))
    assert k32.dtype == np.float32 and abs(float(k32) - 1.0) < 4 * EPS32


def test_result_class_rule():
    assert result_class(1.0, 2) == np.float64
    assert result_class(1.0, np.float32(2)) == np.float32
    assert result_class(np.zeros(2, dtype=np.float32), np.zeros(2)) == np.float32


def test_reckon_double_matches_the_geodesy_module():
    rng = np.random.default_rng(2)
    lat = rng.uniform(-80, 80, 300)
    lon = rng.uniform(-180, 180, 300)
    arc = rng.uniform(0, 3, 300)
    az = rng.uniform(-180, 180, 300)
    want_lat, want_lon = reckon64(lat, lon, arc, az)
    got_lat, got_lon = reckon(lat, lon, arc, az)
    # the same formulas in the same order: equal to a few rounding errors of 180
    np.testing.assert_allclose(got_lat, want_lat, rtol=0, atol=1e-12)
    np.testing.assert_allclose(got_lon, want_lon, rtol=0, atol=1e-12)


def test_reckon_single_close_to_double():
    rng = np.random.default_rng(3)
    lat = rng.uniform(-60, 60, 300).astype(np.float32)
    lon = rng.uniform(-180, 180, 300).astype(np.float32)
    arc = rng.uniform(0, 2, 300).astype(np.float32)
    az = rng.uniform(-180, 180, 300).astype(np.float32)
    want_lat, want_lon = reckon64(lat.astype(float), lon.astype(float),
                                  arc.astype(float), az.astype(float))
    got_lat, got_lon = reckon(lat, lon, arc, az)
    assert got_lat.dtype == np.float32 and got_lon.dtype == np.float32
    # the spacing of float32 at 180 is 1.5e-5 degree; trigonometry in single and
    # a few operations add a few units: 1e-4 degree (11 m) is 7 spacings
    dlon = np.mod(got_lon - want_lon + 180, 360) - 180
    assert np.abs(got_lat - want_lat).max() < 1e-4
    assert np.abs(dlon).max() < 1e-4
    # asked for double: the double result from single inputs
    lat64, lon64 = reckon(lat, lon, arc, az, dtype=np.float64)
    assert lat64.dtype == np.float64
    np.testing.assert_allclose(lat64, want_lat, rtol=0, atol=1e-12)


def test_reckon_from_a_pole_ignores_the_azimuth_as_the_toolbox_does():
    # MATLAB's reckon sets the azimuth to 180 degrees at the north pole and to 0 at
    # the south pole, so every direction goes down (up) the starting meridian
    for az in (0.0, 45.0, 123.0, -90.0):
        lat, lon = reckon(90.0, 10.0, 10.0, az)
        assert abs(lat - 80.0) < 1e-12 and abs(lon - 10.0) < 1e-12
        lat, lon = reckon(-90.0, 10.0, 10.0, az)
        assert abs(lat + 80.0) < 1e-12 and abs(lon - 10.0) < 1e-12


def test_quadadd_of_a_single_and_a_double_is_not_converted_first():
    # x^2 is a single, y^2 a double and their sum is rounded once: x = 1.0000001
    x = np.float32(1.0000001)
    y = 1e-4 + 1e-12
    got = quadadd(x, y)
    want = np.float32(np.sqrt(np.float64(np.float32(np.float64(x) ** 2)) + y ** 2))
    assert got.dtype == np.float32 and got == want


def test_reckon_at_the_pole_is_real_and_inside_the_range():
    lat, lon = reckon(np.float32(90.0), np.float32(10.0), np.float32(0.0),
                      np.float32(90.0))
    assert abs(float(lat) - 90.0) < 1e-4
    # over the pole: the asin argument can exceed 1 by rounding
    lat, _ = reckon(np.float64(89.9999999), 0.0, 0.5, 0.0)
    assert np.isfinite(lat) and lat <= 90.0
