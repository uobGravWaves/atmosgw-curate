"""The matching mode against the larger local MATLAB references
``sampler_reference_synthetic.mat`` and ``sampler_reference_era5.mat`` (made by
``tests/sample/matlab/make_sampler_reference.m``; same layout as the committed
fixture, see ``test_matlab_fixture.py``).

They are not in the repository. They are looked for in the folder returned by
``atmosgw.curate.paths.reference_dir()`` and each is pinned by its SHA-256
below, so a different file fails the test rather than being used. Skipped (a
skip is not a pass) if the reference folder is not set or does not exist, or
the file is absent.

For development, before the files are in the reference folder, set the
environment variable ``ATMOSGW_SAMPLE_REFERENCE_DIR`` to a folder holding them.
The files are then used WITHOUT the SHA-256 check (a note says so).

A full comparison is slow (one measurement at a time, about 16 measurements
per second on the (10, 0.5, 1/80) grid: 14,190 measurements took 15 minutes),
so the test compares every ``STRIDE``-th profile with all its
levels (so every instrument and level is covered). The default stride is 100
(about two minutes for both files; it was 10, about 18 minutes); set
``ATMOSGW_SAMPLE_REFERENCE_STRIDE`` (10, or 1 for every measurement) for a
fuller run. Statistics per
instrument and model case are printed (run with ``-s``) and recorded.

Tolerances: the NaN pattern, status codes and model steps must be identical;
``T`` within ``T_TOL`` = 2e-3 K (the weighted sum is in single precision, in a
different order from MATLAB's: float32 spacing near 250 K is 1.5e-5 K; 9e-5 K
was the largest seen on the fixture and 5.5e-4 K on blobs of 1e5 nodes; the
target is 1e-2 K) and ``TSimple`` within 3e-5 K (two float32 spacings; exact
on the fixture).
"""

import hashlib
import os
from pathlib import Path

import matlab_compare as mc
import pytest

from atmosgw.curate.paths import DataDirNotSetError, reference_dir

UNSET = "NOT YET SET"
SYNTHETIC_SHA256 = "559de2f08f73373212eb53de314faa33b5f596c0daf4db58ad6f918758eca01c"
ERA5_SHA256 = "cbd15e02aea74fe520af5120b24dcbdd5e832fa1740f6c0554cdd4599f40b88d"
FILES = {"synthetic": ("sampler_reference_synthetic.mat", SYNTHETIC_SHA256),
         "era5": ("sampler_reference_era5.mat", ERA5_SHA256)}
T_TOL, TSIMPLE_TOL = 2e-3, 3e-5
STRIDE = int(os.environ.get("ATMOSGW_SAMPLE_REFERENCE_STRIDE", "100"))


def _folder():
    development = os.environ.get("ATMOSGW_SAMPLE_REFERENCE_DIR")
    if development:
        return Path(development), False
    try:
        return reference_dir(), True
    except (DataDirNotSetError, FileNotFoundError) as error:
        pytest.skip(f"no reference folder: {error}")


def _sha256(file):
    """SHA-256 of a file, read in chunks (the files are hundreds of MB)."""
    digest = hashlib.sha256()
    with open(file, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@pytest.fixture(scope="module", params=list(FILES))
def reference(request):
    name, pinned = FILES[request.param]
    folder, enforce = _folder()
    file = folder / name
    if not file.is_file():
        pytest.skip(f"{file} not found")
    # a long run on real files: fail rather than exhaust a shared machine. The cap
    # is set before anything is read, and put back when the fixture is torn down.
    previous = mc.limit_memory(8.0)
    try:
        if enforce:
            digest = _sha256(file)
            assert pinned != UNSET, f"{name} is not pinned: its SHA-256 is {digest}"
            assert digest == pinned, f"{file} is not the pinned reference"
        yield mc.load(file)
    finally:
        mc.restore_memory(previous)


def test_t_and_tsimple_against_matlab(reference, record_property):
    for case in mc.case_names(reference):
        report = mc.compare_reference(reference, case, stride=STRIDE)
        print(case, report)
        record_property(f"{case}_seconds", report["seconds"])
        assert report["status_mismatches"] == 0 and report["step_mismatches"] == 0
        for name, tol in (("T", T_TOL), ("TSimple", TSIMPLE_TOL)):
            assert report[name]["nan_pattern_equal"], f"{case} {name}: NaN pattern"
            assert report[name]["max"] <= tol, f"{case} {name}: {report[name]}"
            record_property(f"{case}_max_{name}", report[name]["max"])
        assert report["blobs_kept_set_differs"] == 0
