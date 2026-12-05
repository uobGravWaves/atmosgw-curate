"""The production ERA5 reader against the MATLAB ERA5 reference (local only).

``sampler_reference_era5.mat`` (SHA-256 pinned as in ``test_matlab_reference.py``;
skipped, and a skip is not a pass, if absent) holds the loader's output
``Model_era5`` for 2007-01-01: the three model steps the profiles use (00, 03 and
06 UTC), 242 longitudes (the loader's padding columns included), 121 latitudes,
137 pressures and T [time x lon x lat x prs].

(i) ``open_era5(..., surface_pressure="matlab")`` and ``as_matlab_model`` give
those arrays: Lon, Lat, Prs and Time compared to 1e-9 (coordinates are the same
float32 values and the same formulas in double: observed 0 or 1e-13), T
compared at the resolution of its packing: the file stores ``t`` as short
integers with scale 0.0022 K, which MATLAB and netCDF4 decode in float64 and
float32 respectively, so T may differ by one float32 spacing (up to 1.5e-5 K
near 250 K) and the test allows 3e-5 K; the NaN pattern must be identical.
Read one time step at a time, never all of the file.

(ii) the matching mode fed from the reader's arrays reproduces the reference's
``T`` and ``TSimple`` of every 100th profile with the tolerances of
``test_matlab_reference.py``.
"""

import time

import matlab_compare as mc
import numpy as np
import pytest
from test_matlab_reference import ERA5_SHA256, T_TOL, TSIMPLE_TOL, _folder, _sha256

from atmosgw.sample import matlab
from atmosgw.sample.fields import as_matlab_model, open_era5

FILE = "sampler_reference_era5.mat"
COORD_TOL, T_RESOLUTION = 1e-9, 3e-5
FIRST = np.datetime64("2007-01-01T00:00", "us")
LAST = np.datetime64("2007-01-01T06:00", "us")


@pytest.fixture(scope="module")
def reference():
    folder, enforce = _folder()
    file = folder / FILE
    if not file.is_file():
        pytest.skip(f"{file} not found")
    previous = mc.limit_memory(8.0)
    try:
        if enforce:
            assert _sha256(file) == ERA5_SHA256, f"{file} is not the pinned reference"
        yield mc.load(file)
    finally:
        mc.restore_memory(previous)


@pytest.fixture(scope="module")
def reader_model():
    from atmosgw.curate import paths
    try:
        root = paths.local_data_dir()
    except Exception as error:
        pytest.skip(f"no data folder: {error}")
    if not (root / "ERA5/2007/era5_2007d001.nc").is_file():
        pytest.skip("ERA5 2007-01-01 not found")
    field = open_era5((FIRST, LAST), surface_pressure="matlab")
    return field, as_matlab_model(field)


def test_reader_arrays_equal_the_matlab_loaders(reference, reader_model):
    field, ours = reader_model
    theirs = reference["Model_era5"]
    assert field.times.tolist() == [np.datetime64("2007-01-01T00:00", "us").item(),
                                    np.datetime64("2007-01-01T03:00", "us").item(),
                                    np.datetime64("2007-01-01T06:00", "us").item()]
    report = {}
    for name in ("Lon", "Lat", "Prs", "Time"):
        want = np.atleast_1d(theirs[name]).reshape(-1)
        assert ours[name].shape == want.shape, name
        report[name] = float(np.abs(ours[name] - want).max())
        assert report[name] < COORD_TOL, (name, report[name])
    want = np.asarray(theirs["T"]).reshape(ours["T"].shape, order="F")
    both = np.isfinite(want) & np.isfinite(ours["T"])
    assert np.array_equal(np.isnan(want), np.isnan(ours["T"])), "NaN pattern"
    diff = np.abs(ours["T"] - want)[both]
    print(f"reader against Model_era5: coordinates {report}; T {both.sum()} values, "
          f"max {diff.max():.2e} K, rms {np.sqrt((diff ** 2).mean()):.2e} K, "
          f"{np.count_nonzero(diff == 0)} identical")
    assert diff.max() <= T_RESOLUTION


def test_matching_mode_from_the_reader_reproduces_the_reference(reference,
                                                                reader_model):
    _, ours = reader_model
    start = time.time()
    model = matlab.prepare_model(ours["Lon"], ours["Lat"], ours["Prs"], ours["Time"],
                                 ours["T"], min_prs=0.0, max_prs=1100.0)
    report = mc.compare_reference(reference, "era5", stride=100, model=model)
    print(f"matching mode from the reader, every 100th profile "
          f"({report['n_run']} measurements, {time.time() - start:.0f} s): "
          f"T max {report['T']['max']:.2e} K rms {report['T']['rms']:.2e} K; "
          f"TSimple max {report['TSimple']['max']:.2e} K")
    assert report["status_mismatches"] == 0 and report["step_mismatches"] == 0
    for name, tol in (("T", T_TOL), ("TSimple", TSIMPLE_TOL)):
        assert report[name]["nan_pattern_equal"], name
        assert report[name]["max"] <= tol, (name, report[name])
