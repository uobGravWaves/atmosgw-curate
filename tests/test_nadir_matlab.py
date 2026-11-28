"""Regression tests: load_nadir_sounders (AIRS, IASI) against the MATLAB prep_airs_3d.

Reference: <reference_dir>/prep_airs_3d_reference.mat, made 2026-11-25 by
corwin365/MatlabFunctions-Tests test_prep_airs_3d.m with MATLAB R2024b
Update 6, from corwin365/MatlabFunctions@059037e (AIRS outputs unchanged at
f1a78c0, checked in MATLAB on 2026-11-25). Its SHA-256 is pinned below; a
different file fails the test rather than being used.

What is compared: the private layer (_load_nadir_arrays), whose output has
MATLAB-like names, [cross x along (x level)] arrays and datenum times, against
each AIRS case of the MATLAB test (2007-01-01: granule 53 with default,
spacing, nearest, no vertical interpolation, day/night and load-only options;
granule 3, which crosses the dateline; granules 240 and 241 across midnight).
MATLAB has no outlier screen for AIRS, so keep_outliers=True. The IASI cases
(2007-11-06 and 07) are compared with screen="pooled" (see the IASI section
below), without filling (fill_gaps="none": wherever Python has a value) and
with MATLAB's fill (fill_gaps="nearest", fill_max_scans=None: everywhere).
Detrended
fields (Tp, BG) are compared when analysis.detrend is ported.

Tolerances (trig functions round differently in the last bits between MATLAB
and NumPy; see tests/test_swath.py):
- latitude and longitude: 1e-9 degrees (largest seen 2.6e-11);
- temperature: 1e-9 K (largest seen 8.8e-13);
- time: 1e-9 days, 0.1 ms (largest seen 3.5e-10);
- spacing: 1e-9 km;
- load-only, day/night, heights: identical.
NaN patterns and shapes must match exactly.

Deliberate differences since 0.5.1 (Q14 in docs/quirks.md): the regridded
positions are now those of the native pixels the values come from, and the
cross-track axis is the median of every scan's, not the first scan's. The
comparison is run with the MATLAB axis (the private setting
_cross_axis="first_scan") and compares MATLAB's positions with the regular
grid's own positions (TrackLat, TrackLon in the private layer), which the
regridding still computes; the new positions are tested in
tests/test_nadir_geometry.py.

Skipped (not passed) if reference_dir is not set, the reference is absent, or
the AIRS data are not found.
"""

import hashlib
import inspect

import numpy as np
import pytest

from atmosgw.curate.obs.nadir import _load_nadir_arrays, load_nadir_sounders
from atmosgw.curate.paths import DataDirNotSetError, dataset_dir, reference_dir
from atmosgw.curate.readers import read_mat

REFERENCE_SHA256 = "a56e4f892f0791c47b789a1fdc4ccf5287401396505d1b772f83b94a4001725a"
DEG, KELVIN, DAYS, KM = 1e-9, 1e-9, 1e-9, 1e-9
D, D2 = "2007-01-01", "2007-01-02"
DEFAULTS = {k: p.default for k, p in inspect.signature(load_nadir_sounders)
            .parameters.items() if p.default is not inspect.Parameter.empty}
CASES = {
    "AIRS_default": dict(granules=[(D, 53)]),
    "AIRS_dateline": dict(granules=[(D, 3)]),
    "AIRS_midnight": dict(granules=[(D, 240), (D2, 1)]),
    "AIRS_dXT_dAT": dict(granules=[(D, 53)], dx_cross=10, dx_along=10),
    "AIRS_nearest": dict(granules=[(D, 53)], interp_type="nearest"),
    "AIRS_novertinterp": dict(granules=[(D, 53)], original_z=True),
    "AIRS_daynight": dict(granules=[(D, 53)], day_night=True),
    "AIRS_loadonly": dict(granules=[(D, 53)], original_grid=True),
}


@pytest.fixture(scope="module")
def reference():
    try:
        file = reference_dir() / "prep_airs_3d_reference.mat"
        airs = dataset_dir("AIRS")
    except (DataDirNotSetError, FileNotFoundError) as error:
        pytest.skip(f"no reference folder or AIRS data: {error}")
    if not file.is_file():
        pytest.skip(f"{file} not found")
    if not (airs / "2007" / "airs_2007d001.nc").is_file():
        pytest.skip("AIRS 2007-01-01 not found")
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    assert digest == REFERENCE_SHA256, f"{file} is not the pinned reference"
    return read_mat(file)["Ref"]["Out"]


def arrays(**options):
    data, _ = _load_nadir_arrays(None, "AIRS",
                                 **{**DEFAULTS, **options, "keep_outliers": True,
                                    "_cross_axis": "first_scan"})
    return data


def assert_close(got, want, atol, what):
    got, want = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
    assert got.shape == want.shape, f"{what}: shape {got.shape} vs {want.shape}"
    np.testing.assert_array_equal(np.isnan(got), np.isnan(want), err_msg=what)
    np.testing.assert_allclose(got, want, rtol=0, atol=atol, equal_nan=True,
                               err_msg=what)


@pytest.mark.parametrize("case", list(CASES))
def test_against_matlab(reference, case):
    ref = reference[case]
    want = ref.get("Data", ref)
    data = arrays(**CASES[case])
    exact = case == "AIRS_loadonly"
    temp = want["ret_temp"]
    if exact:  # MATLAB LoadOnly returns [level x cross x along]
        temp = np.transpose(temp, (1, 2, 0))
    lat, lon = (data["Lat"], data["Lon"]) if exact else (data["TrackLat"],
                                                         data["TrackLon"])
    assert_close(lat, want["l1_lat"], 0 if exact else DEG, "latitude")
    dlon = np.mod(lon - want["l1_lon"] + 180, 360) - 180
    assert_close(dlon, np.zeros_like(dlon), 0 if exact else DEG, "longitude")
    assert_close(data["Time"], want["l1_time"], 0 if exact else DAYS, "time")
    assert_close(data["Temp"], temp, 0 if exact else KELVIN, "temperature")
    np.testing.assert_array_equal(np.ravel(data["Alt"]), np.ravel(want["ret_z"]))
    if "Spacing" in ref and "Data" in ref:
        assert_close(data["Spacing"], np.ravel(ref["Spacing"]), KM, "spacing")
    if case == "AIRS_daynight":
        # (Q14: the flag is now of the data's own positions; with the regular
        # grid's positions it is MATLAB's)
        from atmosgw.curate.solar import day_retrieval
        np.testing.assert_array_equal(
            day_retrieval(data["Time"], data["TrackLat"], data["TrackLon"],
                          datenum=True), want["DayNightFlag"])
        np.testing.assert_array_equal(
            data["DayNight"], day_retrieval(data["Time"], data["Lat"], data["Lon"],
                                            datenum=True))


# ------------------------------------------------------------------- IASI
#
# MATLAB refills screened IASI points from the nearest along-track value.
# With fill_gaps="none" Python leaves them NaN, with their state: identical
# (within the tolerances above) wherever Python has a value; every Python NaN
# has a "no value" state; and NaN is rare (below 1 % in these granules).
# With fill_gaps="nearest", fill_max_scans=None (MATLAB's fill): identical
# everywhere (each case is one segment, so the segment rule does not enter).

DI, DIP = "2007-11-07", "2007-11-06"
IASI_CASES = {
    "IASI_full": dict(granules=[(DI, 100), (DI, 101)], day_night=True),
    "IASI_loadonly": dict(granules=[(DI, 1)], original_grid=True),
    "IASI_midnight": dict(granules=[(DIP, 240), (DI, 1)]),
}


@pytest.fixture(scope="module")
def iasi_reference(reference):
    try:
        folder = dataset_dir("IASI")
    except (DataDirNotSetError, FileNotFoundError) as error:
        pytest.skip(f"no IASI data: {error}")
    if not (folder / "2007" / "311").is_dir():
        pytest.skip("IASI 2007-11-07 not found")
    return reference


@pytest.mark.parametrize("case", list(IASI_CASES))
def test_iasi_against_matlab(iasi_reference, case):
    from atmosgw.curate.data import states

    ref = iasi_reference[case]
    want = ref["Data"]
    # screen="pooled": the MATLAB screen, to compare like with like (the default
    # rolling screen flags slightly different points; see obs._screen)
    data, _ = _load_nadir_arrays(None, "IASI", **{**DEFAULTS, **IASI_CASES[case],
                                                  "screen": "pooled",
                                                  "fill_gaps": "none",
                                                  "_cross_axis": "first_scan"})
    exact = case == "IASI_loadonly"
    temp = want["ret_temp"]
    if exact:
        temp = np.transpose(temp, (1, 2, 0))
    lat, lon = (data["Lat"], data["Lon"]) if exact else (data["TrackLat"],
                                                         data["TrackLon"])
    assert_close(lat, want["l1_lat"], 0 if exact else DEG, "latitude")
    dlon = np.mod(lon - want["l1_lon"] + 180, 360) - 180
    assert_close(dlon, np.zeros_like(dlon), 0 if exact else DEG, "longitude")
    assert_close(data["Time"], want["l1_time"], 0 if exact else DAYS, "time")
    got = np.asarray(data["Temp"], dtype=float)
    assert got.shape == temp.shape
    finite = np.isfinite(got)
    np.testing.assert_allclose(got[finite], temp[finite], rtol=0,
                               atol=0 if exact else KELVIN)
    flags = data["Flags"]["Temp"]
    assert np.all(states.no_value_mask(flags)[~finite])
    assert np.mean(~finite) < 0.01
    np.testing.assert_array_equal(np.ravel(data["Alt"]), np.ravel(want["ret_z"]))
    if not exact:
        assert_close(data["Spacing"], np.ravel(ref["Spacing"]), KM, "spacing")
    if "DayNightFlag" in want:
        np.testing.assert_array_equal(data["DayNight"], want["DayNightFlag"])


@pytest.mark.parametrize("case", list(IASI_CASES))
def test_iasi_filled_as_matlab_everywhere(iasi_reference, case):
    # MATLAB's fill (fillmissing 'nearest' along track, no limit) reproduced:
    # every value, NaN pattern included, within the tolerances above (exact
    # for load-only). Single-scan gaps are ties, so this also checks the tie
    # rule (the later scan). Filled values are flagged "filled".
    from atmosgw.curate.data import states

    want = iasi_reference[case]["Data"]
    data, _ = _load_nadir_arrays(None, "IASI", **{**DEFAULTS, **IASI_CASES[case],
                                                  "screen": "pooled",
                                                  "fill_gaps": "nearest",
                                                  "fill_max_scans": None,
                                                  "_cross_axis": "first_scan"})
    exact = case == "IASI_loadonly"
    temp = want["ret_temp"]
    if exact:
        temp = np.transpose(temp, (1, 2, 0))
    assert_close(data["Temp"], temp, 0 if exact else KELVIN, "temperature")
    filled = states.has_state(data["Flags"]["Temp"], "filled")
    assert filled.any()
    assert not np.any(states.has_state(data["Flags"]["Temp"], "missing") & filled)
