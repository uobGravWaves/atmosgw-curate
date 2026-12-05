"""The arithmetic of the MATLAB-matching mode against MATLAB output.

``tests/sample/data/matlab_arithmetic_fixture.mat`` (made by
``tests/sample/matlab/make_arithmetic_fixture.m``, MATLAB R2024b, Model-Sampling at
9e2c32b and the group's MatlabFunctions) holds the inputs and MATLAB's outputs,
with their classes, for the small pieces of arithmetic the sampler relies on.
Each table is compared with ``atmosgw.sample._compat`` and ``matlab.py``. The
fixture is part of the repository, so a missing file FAILS (it does not skip).

Tolerances. "Spacing" is the gap between neighbouring floating-point numbers of
the class at the value (``np.spacing``). Where a result is NOT bit-identical
the reason is a function that MATLAB and NumPy compute differently by up to
one unit in the last place (elementary functions of doubles; MATLAB's single
precision functions; the order of single-precision sums), or the one case
described in ``_compat.py`` (``colon`` at a count within rounding of an
integer, 26 of 1,134 cases, up to 2 spacings of the larger end point).

- bit for bit: the four operations in every class mix, comparisons, ``10.^x`` of
  single, ``cumsum``, the ranked cut (cumulative sum, ``Cidx``, order, threshold
  cases), ``sort`` with ties and NaNs, ``wrapTo180``, ``distdim``, ``quadadd``,
  the rotation ``R*A``, ``round(x*10000)/10000``, the blob axes, the colon of
  the blob (150 cases) and the number of elements of every colon;
- 1 spacing: ``log10``, double ``10.^x``, ``atan2d`` (double), ``sind``,
  ``cosd``, ``reckon`` (double: 4), and in single ``normpdf`` and the blob
  weights (2);
- sums of singles: not reproducible (order unknown); bounds below.
The spacing counts are those seen on the development machine; the tests allow
``PLATFORM_MARGIN`` more, for differences between mathematical libraries.
"""

from pathlib import Path

import matlab_compare as mc
import numpy as np
import pytest

from atmosgw.curate.atmosphere import height_to_pressure, pressure_to_height
from atmosgw.sample import _compat as cp
from atmosgw.sample import matlab as ml

FIXTURE = Path(__file__).parent / "data" / "matlab_arithmetic_fixture.mat"
F32, F64 = np.float32, np.float64
NAMES = {"single": np.float32, "double": np.float64}
OPS = {"add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide}


@pytest.fixture(scope="module")
def fx():
    assert FIXTURE.is_file(), (f"{FIXTURE} is missing: it is a committed file made by "
                               "tests/sample/matlab/make_arithmetic_fixture.m")
    data = mc.load(FIXTURE)
    for name in ("Colon", "Mixed", "Compare", "Pow", "Normpdf", "Sums", "Thin", "Sort",
                 "Geo", "Round", "Atmos", "Blob"):
        assert "Error" not in data[name], f"section {name} failed in MATLAB"
    return data


def spacings(got, want):
    """|got - want| in spacings of ``want``'s class (0 where both are equal)."""
    got, want = np.asarray(got), np.asarray(want)
    assert got.shape == want.shape, (got.shape, want.shape)
    assert got.dtype == want.dtype, f"class {got.dtype}, MATLAB {want.dtype}"
    both = ~np.isnan(want)
    assert np.array_equal(np.isnan(got), np.isnan(want)), "NaN pattern"
    difference = np.abs(got[both].astype(F64) - want[both].astype(F64))
    scale = np.maximum(np.spacing(np.abs(want[both])).astype(F64), 1e-300)
    return np.where(difference == 0, 0.0, difference / scale)


# Elementary functions (exp, log10, sin, cos, atan2, asin) differ by a spacing or
# two between platforms' mathematical libraries: atan2d was 1 spacing from MATLAB
# on the development machine and 2 on the Linux CI runners. Every comparison made
# with assert_within involves such functions, so each gets this margin on top of
# the number of spacings seen on the development machine.
PLATFORM_MARGIN = 2


def assert_within(got, want, max_spacings, label, floor=0.0):
    """Within ``max_spacings`` (plus ``PLATFORM_MARGIN``); ``floor`` is an absolute
    allowance for values near 0."""
    max_spacings = max_spacings + PLATFORM_MARGIN
    got, want = np.asarray(got), np.asarray(want)
    s = spacings(got, want)
    if floor:
        both = ~np.isnan(want)
        absolute = np.abs(got[both].astype(F64) - want[both].astype(F64))
        s = np.where(absolute <= floor, 0.0, s)
    assert s.size == 0 or s.max() <= max_spacings, f"{label}: {s.max()} spacings"


# arithmetic of single with double


@pytest.mark.parametrize("op", list(OPS))
def test_single_with_double_is_computed_in_double_and_rounded_once(fx, op):
    m = fx["Mixed"]
    assert list(m["Classes"][op]) == ["single"] * 4
    f = lambda a, b: cp.arith(OPS[op], a, b)  # noqa: E731
    for j, y in enumerate(np.atleast_1d(m["Ys"])):
        np.testing.assert_array_equal(f(m["X"], y), m[f"AS_{op}"][:, j])
        np.testing.assert_array_equal(f(y, m["X"]), m[f"SA_{op}"][:, j])
    np.testing.assert_array_equal(f(m["Xe"], m["Ye"]), m[f"EE_sd_{op}"])
    np.testing.assert_array_equal(f(m["Ye"], m["Xe"]), m[f"EE_ds_{op}"])
    for i, x in enumerate(np.atleast_1d(m["XS"])):
        for j, y in enumerate(np.atleast_1d(m["Ys"])):
            assert f(x, y) == m[f"SS_sd_{op}"][i, j]
            assert f(y, x) == m[f"SS_ds_{op}"][i, j]
    assert f(m["X"], m["Ys"][0]).dtype == np.float32


def test_convert_first_rule_would_be_wrong(fx):
    # the rule the first version used: the double is made single, then the operation
    m = fx["Mixed"]
    wrong = 0
    for op, f in OPS.items():
        for j, y in enumerate(np.atleast_1d(m["Ys"])):
            wrong += int(np.sum(f(m["X"], F32(y)) != m[f"AS_{op}"][:, j]))
    assert wrong > 100  # of 1800 results: the fixture can tell the rules apart


def test_generator_weights_and_blob_edges(fx):
    m = fx["Mixed"]
    fwhm = np.atleast_1d(m["GenFwhm"])
    # Weight = single(ones).*FWHM./2.355 (the generator) and single(FWHM)./2.355
    single_fwhm = fwhm.astype(F32)
    for key in ("Gen", "GenLoop", "DivSingle", "DivSingleLoop"):
        np.testing.assert_array_equal(cp.arith(np.divide, single_fwhm, 2.355), m[key])
    # (BlobScale*[-1,1].*WeightZ)+z
    wz, z0 = np.atleast_1d(m["EdgeWz"]), np.atleast_1d(m["EdgeZ0"])
    for i in range(wz.size):
        scaled = cp.arith(np.multiply, np.array([-3.0, 3.0]), wz[i])
        edges = cp.arith(np.add, scaled, z0[i])
        np.testing.assert_array_equal(edges, m["Edges"][i])
    assert str(m["EdgesClass"]) == "single"


def test_single_against_double_is_compared_exactly(fx):
    c = fx["Compare"]
    x, y = np.atleast_1d(c["X"]), c["Y"]
    for i in range(20):
        for j in range(y.shape[1]):
            assert ml._less(x[i], y[i, j]) == bool(c["SC_xy_lt"][i, j])
            assert ml._less(y[i, j], x[i]) == bool(c["SC_yx_lt"][i, j])
            assert ml._less(y[i, j], x[i]) == bool(c["SC_xy_gt"][i, j])
    # near ties: exact comparison and conversion to single give different results
    converted = (x[:, None] < y.astype(F32)).astype(np.uint8)
    exact = np.array([[ml._less(x[i], y[i, j]) for j in range(y.shape[1])]
                      for i in range(x.size)], dtype=np.uint8)
    np.testing.assert_array_equal(exact, c["XY_lt"].reshape(exact.shape))
    assert not np.array_equal(converted, exact)


# elementary functions


def test_ten_to_single_is_correctly_rounded_and_double_within_one_spacing(fx):
    p = fx["Pow"]
    np.testing.assert_array_equal(ml._ten_to(p["Xs"]), p["PowS"])
    assert ml._ten_to(p["Xs"]).dtype == np.float32
    assert_within(ml._ten_to(p["Xd"]), p["PowD"], 1, "10.^double")
    assert_within(np.power(10.0, p["Xs"].astype(F64)), p["PowDofS"], 1,
                  "10.^double(single)")


def test_log10_of_single_is_the_double_result_rounded_within_one_spacing(fx):
    p = fx["Pow"]
    got = cp.log10(p["Ls"])
    assert got.dtype == np.float32
    differ = int(np.sum(got != p["LogS"]))
    # 13 of 200 observed: MATLAB's single log10 is not correctly rounded
    assert differ <= 20
    assert_within(got, p["LogS"], 1, "log10 single")
    assert_within(cp.log10(p["Ld"]), p["LogD"], 1, "log10 double")
    assert cp.log10(p["Ld"]).dtype == np.float64


@pytest.mark.parametrize("key,xs,mu,sigma", [
    ("SDS", "Xs", 0.0, "SigS"), ("DDS", "Xh", "Mu", "SigS"),
    ("SSS", "Xs", F32(0), "SigS"), ("DDD", "Xd", 0.0, "SigD")])
def test_normpdf_class_combinations(fx, key, xs, mu, sigma):
    n = fx["Normpdf"]
    mu = n[mu] if isinstance(mu, str) else mu
    got = np.stack([cp.normpdf(n[xs], mu, s) for s in np.atleast_1d(n[sigma])], axis=1)
    want = n[key]
    assert got.dtype == want.dtype
    assert_within(got, want, 2, "normpdf " + key)  # exp of a double: 2 spacings seen
    assert np.all(np.isnan(want[:, -3:]))  # sigma = 0, -1 and NaN give NaN


# sums, the ranked cut, ordering


def test_cumsum_and_omitnan_sum_are_sequential(fx):
    s = fx["Sums"]
    np.testing.assert_array_equal(np.cumsum(s["V"], dtype=F32), s["CumV"])
    assert cp.sequential_sum(s["NormIn"]) == F32(s["NormSum"])
    assert cp.sequential_sum(s["NormIn"]).dtype == np.float32
    np.testing.assert_array_equal(s["NormIn"] / F32(s["NormSum"]), s["NormOut"])


def test_plain_single_sum_order_is_not_reproduced_but_close(fx):
    # MATLAB's sum of singles is neither sequential nor NumPy's pairwise order, and
    # is off the exact sum by up to 6 spacings itself (positive values spanning six
    # decades, up to 2048 terms)
    s = fx["Sums"]
    counts = np.atleast_1d(s["Counts"]).astype(int)
    got = np.array([np.sum(s["V"][:n], dtype=F32) for n in counts], dtype=F32)
    assert_within(got, s["SumPrefix"], 8, "sum of singles")
    # the sampler's combination, sum(T.*W)./sum(W): within 2 spacings
    for i, n in enumerate(np.atleast_1d(s["CombCounts"]).astype(int)):
        value, weight_sum = ml.combine(s["Ca"][:n], s["Cb"][:n])
        assert value.dtype == np.float32
        assert abs(float(value) - float(s["Ratio"][i])) <= 2 * np.spacing(s["Ratio"][i])
        value, _ = ml.combine(s["CaN"][:n], s["Cb"][:n])
        assert abs(float(value) - float(s["RatioMasked"][i])) <= 2 * np.spacing(
            s["RatioMasked"][i])


def test_ranked_cut_reproduces_matlab_exactly(fx):
    for case in fx["Thin"]:
        w = case["W"]
        assert w.dtype == np.float32
        order = cp.stable_descending_order(np.abs(w))
        np.testing.assert_array_equal(np.cumsum(np.abs(w[order]), dtype=F32),
                                      case["Cum"])
        kept, weights = ml.thin(w, 0.97)
        assert kept.size == int(case["Cidx"])
        np.testing.assert_array_equal(kept + 1, case["Widx"][:kept.size].astype(int))
        # the thresholds that land on or next to a cumulative value
        for signal, count in zip(np.atleast_1d(case["MinSignal"]),
                                 np.atleast_1d(case["CidxAt"])):
            assert ml.thin(w, float(signal))[0].size == int(count)


def test_sort_descending_with_ties_nans_and_zeros(fx):
    s = fx["Sort"]
    for key, index in (("IDouble", "V"), ("ISingle", "V")):
        v = s[index].astype(F64 if key == "IDouble" else F32)
        np.testing.assert_array_equal(cp.stable_descending_order(np.abs(v)) + 1,
                                      s[key].astype(int))
    np.testing.assert_array_equal(cp.stable_descending_order(np.abs(s["U"])) + 1,
                                  s["IU"].astype(int))


# colon


def _probes(v):
    n = v.size
    if n == 0:
        return np.full(4, np.nan, dtype=v.dtype)
    return v[[0, min(1, n - 1), n // 2, n - 1]]


@pytest.mark.parametrize("name,max_inexact", [
    ("NearDD", 10), ("NearSS", 8), ("NearSD", 8), ("BlobD", 0), ("BlobS", 0)])
def test_colon_against_matlab(fx, name, max_inexact):
    t = fx["Colon"][name]
    a, d, b, n, probe = t["A"], t["D"], t["B"], t["N"], t["Probe"]
    want_class = NAMES[str(t["Class"])]
    inexact = 0
    for i in range(a.size):
        got = cp.colon(a[i], d[i], b[i])
        assert got.dtype == want_class
        assert got.size == int(n[i]), (
            f"{name}[{i}]: {got.size} elements, MATLAB {int(n[i])}")
        if got.size:
            difference = np.abs(_probes(got).astype(F64) - probe[i].astype(F64))
            if np.any(difference > 0):
                inexact += 1
                limit = 2 * float(np.spacing(want_class(max(abs(a[i]), abs(b[i])))))
                assert difference.max() <= limit, f"{name}[{i}]: {difference.max()}"
    assert inexact <= max_inexact, f"{name}: {inexact} cases differ in a value"
    # every element of the recorded full vectors
    full = np.atleast_1d(t["Full"])
    for k, index in enumerate(np.atleast_1d(t["FullIndex"]).astype(int) - 1):
        offset = int(np.atleast_1d(t["FullOffset"])[k])
        want = full[offset:offset + int(n[index])]
        got = cp.colon(a[index], d[index], b[index])
        np.testing.assert_array_equal(got, want, err_msg=f"{name}[{index}]")


def test_colon_blob_endpoints_follow_the_weight_class(fx):
    for name, cls in (("BlobD", F64), ("BlobS", F32)):
        t = fx["Colon"][name]
        for s, lo, hi in zip(t["S"], t["A"], t["B"]):
            assert cp.arith(np.multiply, -3.0, cls(s)) == lo
            assert cp.arith(np.multiply, 3.0, cls(s)) == hi


# placement


@pytest.mark.parametrize("tag,cls,max_spacings", [("Double", F64, 4),
                                                  ("Single", F32, 2)])
def test_reckon_distdim_wrap_atan2d_trig_quadadd(fx, tag, cls, max_spacings):
    g = fx["Geo"]
    r = g["Reckon" + tag]
    lat, lon = cp.reckon(cls(g["Lat0"]), cls(g["Lon0"]), cls(g["Arc"]), cls(g["Az"]))
    assert lat.dtype == lon.dtype == cls
    assert_within(lat, r["Lat"], max_spacings, "reckon latitude")
    # the longitude is undefined at a pole: compare modulo 360 where |lat| > 89.99
    difference = np.abs(np.mod(lon.astype(F64) - r["Lon"] + 180, 360) - 180)
    near_pole = np.abs(g["Lat0"]) > 89.99
    scale = np.spacing(np.abs(r["Lon"]).astype(cls)).astype(F64)
    allowed = (max_spacings + PLATFORM_MARGIN) * np.maximum(scale, 1e-300)
    assert np.all(difference[~near_pole] <= allowed[~near_pole])
    distance, wrap = g["Dist" + tag], g["Wrap" + tag]
    np.testing.assert_array_equal(cp.km_to_deg(distance["X"]), distance["Y"])
    np.testing.assert_array_equal(cp.wrap_to_180(wrap["X"]), wrap["Y"])
    a = g["Atan2d" + tag]
    assert_within(cp.atan2d(a["Y"], a["X"]), a["Out"], 1 if cls is F64 else 2,
                  "atan2d")
    for fn, key in ((cp.sind, "Sind"), (cp.cosd, "Cosd")):
        t = g[key + tag]
        assert_within(fn(t["X"]), t["Y"], 1, key, floor=0.0)
    q = g["Quad" + tag]
    np.testing.assert_array_equal(cp.quadadd(q["X"], q["Y"]), q["Out"])
    q = g["QuadMixed"]
    np.testing.assert_array_equal(cp.quadadd(q["X"], q["Y"]), q["Out"])


def test_reckon_works_in_single_when_its_inputs_are_single(fx):
    # the question behind ``placement_class``: MATLAB's reckon on single inputs gives a
    # single computed in single (188 of 197 latitudes identical), not a double
    # computed from them and rounded (55 of 197)
    g = fx["Geo"]
    args = [F32(g[k]) for k in ("Lat0", "Lon0", "Arc", "Az")]
    want = g["ReckonSingle"]["Lat"]
    in_single, _ = cp.reckon(*args)
    promoted, _ = cp.reckon(*args, dtype=F64)
    assert np.sum(in_single == want) >= 180
    assert np.sum(promoted.astype(F32) == want) < 100


@pytest.mark.parametrize("tag", ["Double", "Single"])
def test_rotation_is_bit_identical(fx, tag):
    t = fx["Geo"]["Rot" + tag]
    for i, angle in enumerate(np.atleast_1d(t["Angle"])):
        east, north = ml.rotate_blob(t["X"], t["Y"], angle)
        np.testing.assert_array_equal(east, t["B"][0, :, i])
        np.testing.assert_array_equal(north, t["B"][1, :, i])


@pytest.mark.parametrize("mode,pos,xy", [("DD", F64, F64), ("SS", F32, F32),
                                         ("DS", F64, F32)])
def test_the_samplers_chain_from_xy_to_latitude_and_longitude(fx, mode, pos, xy):
    g = fx["Geo"]
    for i, c in enumerate(g["Chain" + mode]):
        assert not np.size(c["Error"]) or not str(c["Error"])
        east, north = c["X"], c["Y"]
        assert east.dtype == xy
        lat0, lon0 = pos(g["Starts"][i][0]), pos(g["Starts"][i][1])
        np.testing.assert_array_equal(cp.km_to_deg(cp.quadadd(east, north)),
                                      c["Distance"])
        lat, lon = ml.place_blob(lat0, lon0, east, north)
        assert lat.dtype == c["Lat"].dtype
        if abs(lat0) < 80:
            assert_within(lat, c["Lat"], 2, "chain latitude")
            assert_within(lon, c["Lon"], 2, "chain longitude")


# rounding and the atmosphere


def test_round_to_four_decimals_in_the_class(fx):
    r = fx["Round"]
    np.testing.assert_array_equal(ml._round_1e4(r["Xd"]), r["OutD"])
    np.testing.assert_array_equal(ml._round_1e4(r["Xs"]), r["OutS"])
    assert ml._round_1e4(r["Xs"]).dtype == np.float32
    # the model-limit expression, round(10.^max(Prs).*10000)./10000, for singles
    got = np.array([ml._round_1e4(ml._ten_to(p)) for p in r["Lp"]])
    np.testing.assert_array_equal(got, r["Limit"])
    got = np.array([ml._round_1e4(ml._ten_to(p)) for p in r["Lp"][:40]])
    np.testing.assert_array_equal(got, r["LimitLoop"])


def test_round_does_not_move_values_above_838_hpa():
    # the single product 838.87732 * 10000 is 8388773 (spacing 1): rounding it up by
    # adding 0.5 in single gave 838.87738
    assert ml._round_1e4(np.float32(838.87732)) == np.float32(838.8773)
    assert ml._round_1e4(np.float32(1013.25)) == np.float32(1013.25)
    assert ml._round_1e4(np.float64(838.87732)) == 838.8773


def test_p2h_and_h2p_return_double_and_match(fx):
    a = fx["Atmos"]
    for want in (a["ZofPd"], a["ZofPs"], a["PofZd"], a["PofZs"], a["ZofLp"]):
        assert want.dtype == np.float64  # begin with double(...)
    # 1e-13 relative: Python's standard atmosphere and MATLAB's differ in the last bits
    # (observed 2e-15)
    p2h, h2p = pressure_to_height, height_to_pressure
    np.testing.assert_allclose(p2h(a["Pd"]), a["ZofPd"], rtol=1e-13)
    np.testing.assert_allclose(p2h(a["Ps"].astype(F64)), a["ZofPs"], rtol=1e-13)
    np.testing.assert_allclose(h2p(a["Zd"]), a["PofZd"], rtol=1e-13)
    np.testing.assert_allclose(h2p(a["Zs"].astype(F64)), a["PofZs"], rtol=1e-13)
    np.testing.assert_allclose(p2h(ml._ten_to(a["Lp"])), a["ZofLp"], rtol=1e-13)
    np.testing.assert_allclose(np.log10(h2p(a["Zs"].astype(F64))), a["LogPofZs"],
                               rtol=0, atol=1e-14)


# blob


@pytest.mark.parametrize("index", range(9))
def test_blob_in_single_double_and_mixed_classes(fx, index):
    b = fx["Blob"][index]
    assert not np.size(b["Error"]) or not str(b["Error"])
    mode = str(b["Mode"])
    weight_class = F64 if mode == "double" else F32
    prs_class = F32 if mode == "single" else F64
    x, y, p, w = ml.blob(prs_class(b["Prs"]), weight_class(b["WeightX"]),
                         weight_class(b["WeightY"]), weight_class(b["WeightZ"]),
                         (80.0, 30.0, 0.2))
    for got, cls in zip((x, y, p, w), b["Classes"]):
        assert got.dtype == NAMES[str(cls)], f"{mode}: class {got.dtype}, MATLAB {cls}"
    np.testing.assert_array_equal(x[:, 0, 0], b["FineX"])
    np.testing.assert_array_equal(y[0, :, 0], b["FineY"])
    np.testing.assert_array_equal(p[0, 0, :], b["FinePrs"])
    assert w.shape == b["W"].shape
    # the weights pass through exp, p2h (Python's standard atmosphere differs from
    # MATLAB's in the last bits: 1.5e-13 in double) and three products
    assert_within(w, b["W"], 4 if weight_class is F32 else 64, "blob W")


# the plan as the generator's track


def test_plan_to_track_reproduces_the_fixtures_weights():
    # The small sampler fixture's Weight.X, Weight.Y, Weight.Z, one plan per
    # instrument. A width that is constant is single(ones).*FWHM./2.355, computed in
    # double and rounded once to single, and is reproduced bit for bit (165 km gives
    # 70.06369781, not the 70.06369018 of converting 2.355 to single first, which
    # this test would catch). A width that varies with height (MLS across-track and
    # vertical) is a double, FWHM./2.355: the plan holds sigma = FWHM / 2.3548, so
    # the round trip differs in the last bit: 1e-15 relative.
    import xarray as xr

    from atmosgw.curate.matlab_time import datenum_to_datetime
    from atmosgw.sample.blob import FWHM_PER_SIGMA
    from atmosgw.sample.plan import plan_valid

    ref = mc.load(Path(__file__).parent / "data" / "matlab_sampler_fixture.mat")
    track, weight, recon = ref["Track"], ref["Weight"], ref["Recon"]
    inst = np.asarray(track["Inst"]).astype(int)
    x_all = np.asarray(recon["x"]).astype(int) - 1
    z_all = np.asarray(recon["z"]).astype(int) - 1
    dims = ("profile", "level")
    single_valued, double_valued = 0, 0
    for k in np.unique(inst):
        sel = inst == k
        profiles = np.unique(x_all[sel])
        row = np.searchsorted(profiles, x_all[sel])
        col = z_all[sel]
        shape = (profiles.size, z_all.max() + 1)

        def grid(values, row=row, col=col, shape=shape, sel=sel):
            g = np.full(shape, np.nan)
            g[row, col] = np.asarray(values, dtype=F64)[sel]
            return g

        want, sigma = {}, {}
        for name, key in (("X", "sigma_x"), ("Y", "sigma_y"),
                          ("Z", "sigma_z")):
            w = np.asarray(weight[name])
            want[name] = w
            valid = w[sel][~np.isnan(w[sel])]
            if np.all(valid == valid.astype(F32)):  # single(FWHM)/2.355
                fwhm = np.round(w * 2.355, 3)
            else:
                fwhm = w * 2.355
            sigma[key] = grid(fwhm / FWHM_PER_SIGMA)
        plan = xr.Dataset({
            "latitude": (dims, grid(track["Lat"])),
            "longitude": (dims, grid(track["Lon"])),
            "pressure": (dims, grid(track["Prs"])),
            "altitude": (dims, grid(track["Alt"])),
            "horizontal_viewing_angle": (dims, grid(track["ViewAngleH"])),
            "vertical_viewing_angle": (dims, np.full(shape, 90.0)),
            **{key: (dims, value) for key, value in sigma.items()},
            "time": (dims, datenum_to_datetime(grid(track["Time"]), "us")),
        })
        plan["valid"] = (dims, plan_valid(plan))
        plan.attrs = {"format": "sampling_plan", "plan_version": 1, "instrument": "x",
                      "characterisation": "x", "characterisation_sha256": "",
                      "line_of_sight_rule": "x", "built_from": "{}"}
        rule = {"X": "single", "Y": "double", "Z": "double"} if k == 3 else "single"
        _, got, _ = ml.plan_to_track(plan, weight_rule=rule)
        for name in "XYZ":
            mapped = got[name].reshape(shape)[row, col]
            expected = want[name][sel]
            assert np.count_nonzero(~np.isnan(expected)) > 0
            valid = expected[~np.isnan(expected)]
            if np.all(valid == valid.astype(F32)):
                np.testing.assert_array_equal(
                    mapped, expected, err_msg=f"inst {k} Weight.{name}")
                single_valued += 1
            else:
                np.testing.assert_allclose(mapped, expected, rtol=1e-15, atol=0,
                                           err_msg=f"inst {k} Weight.{name}")
                double_valued += 1
    # MLS has two varying widths and every other width is constant
    assert double_valued == 2 and single_valued == 7
