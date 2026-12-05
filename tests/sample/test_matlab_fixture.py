"""The matching mode against the committed MATLAB fixture
``tests/sample/data/matlab_sampler_fixture.mat`` (made by ``tests/sample/matlab/`` from
Model-Sampling at commit 9e2c32b, MATLAB R2024b), for both model cases
(``global`` and ``regional``).

The fixture is part of the repository, so a missing file FAILS (it does not
skip).

Compared, step by step:

- the recorded blobs of 9 measurements (``Blobs``): ``Fine.X``, ``Fine.Y``,
  ``Fine.Prs`` (class and values; exact), ``W``, the kept indices ``Points``
  (set and order), the normalised weights, the rotated offsets, the placed
  latitudes and longitudes, the interpolated values at the kept nodes and the
  resulting ``T``; and the two measurements the core leaves before building a
  blob (status codes 3 and 4);
- ``T`` and ``TSimple`` of every measurement, as the core saved them
  ([level x profile]): NaN pattern identical, status codes and model steps
  identical; the reconstructed fields (``Lat``, ``Lon``, ``Prs`` as log10,
  ``Time``, ``Alt``, ...).

Tolerances:

- ``W`` 1e-12 relative (observed 1.5e-13): the Python standard-atmosphere
  height differs from MATLAB's ``p2h`` in the last bits;
- normalised weights 1e-13 absolute (observed 5e-16);
- rotated offsets 1e-9 km and positions 1e-9 degree (observed 6e-14 and
  3e-14: the same double-precision formulas);
- ``Fine.X`` and ``Fine.Y``: bit for bit (observed);
- ``Fine.Prs``, the interpolated values at the nodes and ``TSimple``: one
  float32 spacing. They are bit for bit on the machine that made the
  fixture, but they pass through elementary functions (``log10``, ``10.^x``,
  the interpolation arithmetic) that libraries may round differently by one
  unit in the last place of a double, which can move a float32 by one
  spacing; the kept-node sets stay exact (they are tested as sets and in
  order);
- ``T`` 5e-4 K: the target is 1e-2 K; the weighted sum is in single
  precision, in an order that differs from MATLAB's, so the last bits of the
  result differ (float32 spacing near 230 K is 1.5e-5 K; observed 9e-5 K);
- reconstructed ``Prs`` (log10, float32): 2e-7 relative, one float32 spacing.

The classes of every reconstructed field are compared with the classes of the
fixture's ``Sampled_Data`` (as MATLAB's ``SaveSingles`` leaves them), not only
the values.
"""

from pathlib import Path

import matlab_compare as mc
import numpy as np
import pytest

from atmosgw.sample.matlab import blob, interpolate, place_blob, rotate_blob, thin

FIXTURE = Path(__file__).parent / "data" / "matlab_sampler_fixture.mat"
CASES = ("global", "regional")
W_TOL, WN_TOL, GEO_TOL, T_TOL, PRS_RTOL = 1e-12, 1e-13, 1e-9, 5e-4, 2e-7


def assert_within_one_spacing(got, want, label):
    """float32 values equal, or one float32 spacing apart; NaNs in the same places."""
    got, want = np.asarray(got), np.asarray(want)
    assert got.dtype == want.dtype == np.float32, (
        f"{label}: class {got.dtype}/{want.dtype}")
    assert np.array_equal(np.isnan(got), np.isnan(want)), f"{label}: NaN pattern"
    both = ~np.isnan(want)
    spacing = np.spacing(np.abs(want[both]))
    difference = np.abs(got[both].astype(np.float64) - want[both].astype(np.float64))
    assert np.all(difference <= spacing), f"{label}: more than one spacing apart"


@pytest.fixture(scope="module")
def fixture():
    assert FIXTURE.is_file(), (f"{FIXTURE} is missing: it is a committed file made "
                               "by the MATLAB side (tests/sample/matlab/)")
    return mc.load(FIXTURE)


@pytest.fixture(scope="module")
def runs(fixture):
    return {case: mc.run_case(fixture, case, keep_nodes=True) for case in CASES}


def test_fixture_is_committed_and_has_both_cases(fixture):
    assert mc.case_names(fixture) == list(CASES)
    assert len(fixture["Blobs"]) >= 9


def test_model_limits_and_steps_follow_the_core(fixture, runs):
    for case in CASES:
        result, _, model = runs[case]
        st = mc.settings(fixture, case)
        assert float(model["MinPrs"]) == pytest.approx(float(st["MinPrs"]), abs=1e-12)
        assert float(model["MaxPrs"]) == pytest.approx(float(st["MaxPrs"]), abs=1e-12)
        summary = fixture["Summary"][case]
        np.testing.assert_array_equal(result["status"],
                                      np.asarray(summary["InnerError"]))
        sampled = result["status"] == 0
        np.testing.assert_array_equal(result["time_step"][sampled] + 1,
                                      np.asarray(summary["StepUsed"])[sampled])


def test_recorded_blobs_step_by_step(fixture, runs, record_property):
    fine_spacing = tuple(float(v) for v in np.atleast_1d(
        mc.settings(fixture, "global")["FineGrid"]))
    worst = {"W_rel": 0.0, "Wnorm": 0.0, "rot": 0.0, "pos": 0.0}
    n_built = 0
    for b in fixture["Blobs"]:
        if not b["Built"]:
            continue
        n_built += 1
        s = b["Sample"]
        x, y, p, w = blob(s["Prs"], s["WeightX"], s["WeightY"], s["WeightZ"],
                          fine_spacing)
        classes = b["FineClasses"]
        for got, name in ((x, "X"), (y, "Y"), (p, "Prs"), (w, "W")):
            assert got.dtype == np.dtype(classes[name]), f"{name} class"
        np.testing.assert_array_equal(x, np.asarray(b["FineX"]), err_msg="Fine.X")
        np.testing.assert_array_equal(y, np.asarray(b["FineY"]), err_msg="Fine.Y")
        assert_within_one_spacing(p, np.asarray(b["FinePrs"]), "Fine.Prs")
        want_w = np.asarray(b["W"])
        worst["W_rel"] = max(worst["W_rel"], float(np.max(np.abs(w - want_w) / want_w)))
        kept, weights = thin(w, 0.97)
        points = np.atleast_1d(b["Points"]).astype(np.int64)
        assert set(kept + 1) == set(points), "kept set"
        np.testing.assert_array_equal(kept + 1, points, err_msg="kept order")
        want_n = np.atleast_1d(b["WKept"])
        worst["Wnorm"] = max(worst["Wnorm"], float(np.max(np.abs(weights - want_n))))
        # the rotation and the placement of the kept nodes
        kx = x.reshape(-1, order="F")[kept]
        ky = y.reshape(-1, order="F")[kept]
        east, north = rotate_blob(kx, ky, s["AngleH"])
        worst["rot"] = max(worst["rot"], float(np.max(np.abs(east - b["RotX"]))),
                           float(np.max(np.abs(north - b["RotY"]))))
        lat, lon = place_blob(s["Lat"], s["Lon"], east, north)
        worst["pos"] = max(worst["pos"], float(np.max(np.abs(lat - b["Lat"]))),
                           float(np.max(np.abs(lon - b["Lon"]))))
    assert n_built == 9
    assert worst["W_rel"] < W_TOL and worst["Wnorm"] < WN_TOL
    assert worst["rot"] < GEO_TOL and worst["pos"] < GEO_TOL
    for key, value in worst.items():
        record_property(f"max_{key}", value)
    print("largest differences in the recorded blobs:", worst)


@pytest.mark.parametrize("case", CASES)
def test_values_at_the_nodes_and_blob_results(fixture, runs, case):
    result, track, model = runs[case]
    for b in fixture["Blobs"]:
        i = int(b["TrackIndex"]) - 1
        if not b["Built"]:
            assert result["status"][i] == b["InnerError"]
            assert np.isnan(result["T"][i])
            continue
        t_nodes = result["nodes"][i]["Tnodes"]
        want = np.atleast_1d(b[f"FineT_{case}"])
        assert_within_one_spacing(t_nodes, want, "values at the nodes")
        assert int(np.isnan(want).sum()) == b[f"NNaNFine_{case}"]
        core = b[f"TSampleCore_{case}"]
        if np.isnan(core):
            assert np.isnan(result["T"][i])
        else:
            assert abs(float(result["T"][i]) - core) <= T_TOL
        # the Python interpolant at the recorded node positions (one step)
        step = int(b[f"Step_{case}"]) - 1
        again = interpolate(model, step, b["Lon"], b["Lat"], b["Prs"])
        assert_within_one_spacing(again, want, "interpolant at the recorded positions")


@pytest.mark.parametrize("case", CASES)
def test_t_and_tsimple_of_every_measurement(fixture, runs, case, record_property):
    result, _, _ = runs[case]
    rec = result["reconstructed"]
    sampled = fixture[f"Sampled_Data_{case}"]
    stats = {}
    want = np.asarray(sampled["T"])
    assert rec["T"].dtype == want.dtype == np.float32
    stats["T"] = mc.difference_stats(rec["T"], want)
    assert stats["T"]["nan_pattern_equal"], "T: NaN pattern"
    assert stats["T"]["max"] <= T_TOL, f"T: {stats['T']}"
    assert stats["T"]["n_compared"] > 0
    # TSimple is the interpolant at the centre: one float32 spacing (see the header)
    assert_within_one_spacing(rec["TSimple"], np.asarray(sampled["TSimple"]), "TSimple")
    stats["TSimple"] = mc.difference_stats(rec["TSimple"],
                                           np.asarray(sampled["TSimple"]))
    for name in ("T", "TSimple"):
        record_property(f"max_abs_difference_{name}", stats[name]["max"])
    print(case, "largest differences (K):", stats)


@pytest.mark.parametrize("case", CASES)
def test_reconstructed_fields(fixture, runs, case):
    rec = runs[case][0]["reconstructed"]
    sampled = fixture[f"Sampled_Data_{case}"]
    numeric = [n for n, v in sampled.items() if np.asarray(v).dtype.kind == "f"]
    assert {"Lat", "Lon", "Time", "Alt", "SourceProf", "SourceFile", "Inst", "Prs",
            "PatternDay", "T", "TSimple"} <= set(numeric)
    for name in numeric:
        # the class as MATLAB's SaveSingles leaves it (single, except Time and the
        # scalar PatternDay, which MATLAB left double), not only the value
        assert np.asarray(rec[name]).dtype == np.asarray(sampled[name]).dtype, name
        assert np.asarray(rec[name]).shape == np.atleast_1d(sampled[name]).shape, name
    for name in ("Lat", "Lon", "Time", "Alt", "SourceProf", "SourceFile", "Inst",
                 "PatternDay"):
        np.testing.assert_array_equal(rec[name], np.asarray(sampled[name]),
                                      err_msg=name)
    assert rec["Time"].dtype == np.float64
    assert rec["Prs"].dtype == np.float32  # log10 of the pressure, as MATLAB
    np.testing.assert_allclose(rec["Prs"], sampled["Prs"], rtol=PRS_RTOL, atol=0)
    assert "ViewAngleH" not in rec and "ViewAngleZ" not in rec
    assert rec["T"].shape == (8, 12)  # levels x profiles


def test_read_track_gives_matlab_classes(fixture):
    # the file stores whole numbers as uint8, uint16 or int64; MATLAB's class is double
    track = mc.read_track({k: fixture[k] for k in ("Track", "Weight", "Recon")})
    for group in ("Track", "Weight", "Recon"):
        for name, value in track[group].items():
            if value.dtype.kind in "fiu":
                assert value.dtype == np.float64, f"{group}.{name}: {value.dtype}"
    raw = _load_raw_classes()
    assert raw["Alt"] != "float64", "the fixture stores Track.Alt in a narrower type"
    assert track["Track"]["Alt"].dtype == np.float64


def _load_raw_classes():
    """Storage classes of a few Track fields without the class restoration."""
    from scipy.io import loadmat

    track = loadmat(str(FIXTURE), simplify_cells=True)["Track"]
    return {name: str(np.asarray(track[name]).dtype) for name in ("Alt", "Inst")}
