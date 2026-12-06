"""The default method against MATLAB output, and the causes of the difference.

Run from the repository root with the package's environment:

    python validation/compare_default_with_matlab.py REFERENCE.mat --case CASE \\
        [--default-stride 3] [--variant-stride 24] [--out RESULT.json]

``REFERENCE.mat``: a MATLAB reference made by
``tests/sample/matlab/make_sampler_reference.m``
(layout in ``tests/sample/matlab/README.md``), e.g. the ERA5 file. ``--case``: its model
case (``global`` and ``regional`` for the synthetic files, ``era5``). ``--out``:
where the JSON record is written (default: print only).

What it measures. (1) The default mode (direct method, default node counts) is run on
a sampling plan rebuilt from the MATLAB track, with MATLAB's own sigmas and
line-of-sight angles, for every ``--default-stride``-th profile (all levels), and
compared with the MATLAB ``T`` and ``TSimple``: mean, rms, 95th percentile and
maximum of default minus MATLAB per instrument, and the measurements that have a
value in one and not in the other. (2) The matching mode is run on every
``--variant-stride``-th profile with four settings, and each is compared with the
MATLAB values and with the default mode: ``a_matlab`` (MATLAB's own: 3 sigma
extent, 0.97 cut, vertical nodes weighted by the Gaussian at their height), ``b_nocut``
(extent 4 sigma and no cut, as the default mode: ``docs/matlab_differences.md`` SQ1),
``c_height_measure`` (``vertical_measure="height"``: each vertical node weighted by
the height it covers, as the default mode: Q2) and ``bc_nocut_height`` (both). The
differences between these separate the causes of the difference between the default
mode and MATLAB. Nothing is written except the optional JSON file; the number of
measurements and the run times are recorded.

Resources: the process caps its threads (4) and its address space (8 GB) before
importing NumPy, so that a mistake fails with ``MemoryError`` instead of exhausting
a shared machine. The matching mode runs one measurement at a time and is slow
(about 16 measurements per second on the (10, 0.5, 1/80) grid).
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "4"
try:
    import resource

    _soft, _hard = resource.getrlimit(resource.RLIMIT_AS)
    _limit = 8 * 1024 ** 3
    for _existing in (_soft, _hard):
        if _existing != resource.RLIM_INFINITY:
            _limit = min(_limit, _existing)
    resource.setrlimit(resource.RLIMIT_AS, (_limit, _hard))
except ImportError:  # Windows has no address-space limit
    pass

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import xarray as xr  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
try:
    import atmosgw.sample  # noqa: F401
except ImportError:
    # run from a source checkout without installing the package
    sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tests" / "sample"))

import matlab_compare as mc  # noqa: E402

from atmosgw.curate.atmosphere import pressure_to_height  # noqa: E402
from atmosgw.curate.matlab_time import datenum_to_datetime  # noqa: E402
from atmosgw.sample import matlab as ml  # noqa: E402
from atmosgw.sample.engine import sample_direct  # noqa: E402
from atmosgw.sample.fields import GriddedField  # noqa: E402
from atmosgw.sample.plan import plan_valid  # noqa: E402

DIMS = ("profile", "level")
VARIANTS = {
    "a_matlab": {},
    "b_nocut": {"blob_scale": 4.0, "min_signal": 1.0},
    "c_height_measure": {"vertical_measure": "height"},
    "bc_nocut_height": {"blob_scale": 4.0, "min_signal": 1.0,
                        "vertical_measure": "height"},
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("reference", help="MATLAB reference file (.mat)")
    parser.add_argument("--case", required=True, help="model case in the file")
    parser.add_argument("--default-stride", type=int, default=3,
                        help="every n-th profile for the default mode (default 3)")
    parser.add_argument("--variant-stride", type=int, default=24,
                        help="every n-th profile for the matching mode (default 24)")
    parser.add_argument("--out", default=None, help="JSON file to write")
    args = parser.parse_args(argv)

    reference = mc.load(args.reference)
    report = compare(reference, args.case, args.default_stride, args.variant_stride)
    report["file"] = Path(args.reference).name
    text = json.dumps(report, indent=1, default=float)
    if args.out:
        Path(args.out).write_text(text)
    print(text)
    return 0


def compare(reference, case, default_stride, variant_stride):
    """The record described in the module docstring (a dict)."""
    track, weight, recon = reference["Track"], reference["Weight"], reference["Recon"]
    x = np.asarray(recon["x"]).astype(int) - 1
    z = np.asarray(recon["z"]).astype(int) - 1
    n_profile, n_level = x.max() + 1, z.max() + 1
    names = [str(n) for n in np.atleast_1d(track["InstNames"])]

    def grid(values):
        out = np.full((n_profile, n_level), np.nan)
        out[x, z] = np.asarray(values, dtype=np.float64)
        return out

    pressure = grid(track["Prs"])
    plan = xr.Dataset({
        "latitude": (DIMS, grid(track["Lat"])), "longitude": (DIMS, grid(track["Lon"])),
        "pressure": (DIMS, pressure), "altitude": (DIMS, pressure_to_height(pressure)),
        "horizontal_viewing_angle": (DIMS, grid(track["ViewAngleH"])),
        "vertical_viewing_angle": (DIMS, np.full((n_profile, n_level), 90.0)),
        # the sigmas MATLAB used (FWHM / 2.355), not the package's FWHM / 2.3548
        "sigma_x": (DIMS, grid(weight["X"])),
        "sigma_y": (DIMS, grid(weight["Y"])),
        "sigma_z": (DIMS, grid(weight["Z"])),
        "time": (DIMS, datenum_to_datetime(grid(track["Time"]), "us")),
    })
    plan["valid"] = (DIMS, plan_valid(plan))
    plan.attrs = {"format": "sampling_plan", "plan_version": 1, "instrument": "x",
                  "characterisation": "x", "characterisation_sha256": "",
                  "line_of_sight_rule": "x", "built_from": "{}"}
    instrument = grid(track["Inst"])
    sampled = reference["Sampled_Data_" + case]
    want = np.asarray(sampled["T"]).T  # (profile, level)
    want_simple = np.asarray(sampled["TSimple"]).T
    # Summary.InnerError is in track order: put it on the grid via Recon
    status = np.full((n_profile, n_level), -1.0)
    inner = reference["Summary"][case]["InnerError"]
    status[x, z] = np.asarray(inner, dtype=np.float64)

    model = reference["Model_" + case]
    values = np.transpose(np.asarray(model["T"]), (0, 3, 2, 1))
    field = GriddedField(
        np.asarray(model["Lon"], float), np.asarray(model["Lat"], float),
        np.asarray(model["Prs"], float), values,
        datenum_to_datetime(np.asarray(model["Time"], float), "us"))
    started = time.time()
    default = sample_direct(plan, field)
    default_seconds = time.time() - started
    got, got_simple = default["temperature"], default["temperature_simple"]

    chosen = np.zeros((n_profile, n_level), dtype=bool)
    chosen[np.arange(n_profile)[::default_stride], :] = True
    report = {"case": case, "default_stride": default_stride,
              "default_seconds_full_plan": default_seconds, "instruments": {}}
    for label, k in [("all", None)] + [(n, i + 1) for i, n in enumerate(names)]:
        mask = chosen & ((instrument == k) if k else True)
        report["instruments"][label] = {
            "T": _stats(got, want, mask),
            "TSimple": _stats(got_simple, want_simple, mask),
            "default_only": _only(got, want, mask, status),
            "matlab_only": _only(want, got, mask, status),
            "T_matlab_std": float(np.nanstd(want[mask]))}

    # the matching mode's variants on a smaller set
    subset = np.zeros((n_profile, n_level), dtype=bool)
    subset[np.arange(n_profile)[::variant_stride], :] = True
    parsed = ml.read_track({k: reference[k] for k in ("Track", "Weight", "Recon")})
    prepared = mc.prepared_model(reference, case)
    settings = mc.settings(reference, case)
    fine_spacing = tuple(float(v) for v in np.atleast_1d(settings["FineGrid"]))
    index = np.flatnonzero(subset[x, z])
    report["variants"] = {}
    for name, options in VARIANTS.items():
        started = time.time()
        result = ml.sample_track(parsed, model=prepared, fine_spacing=fine_spacing,
                                 indices=index, **options)
        seconds = time.time() - started
        values = np.full((n_profile, n_level), np.nan)
        values[x, z] = result["T"]
        entry = {"seconds": seconds, "n_run": int(index.size), "by_instrument": {}}
        for label, k in [("all", None)] + [(n, i + 1) for i, n in enumerate(names)]:
            mask = subset & ((instrument == k) if k else True)
            nan_d, nan_v = np.isnan(got), np.isnan(values)
            entry["by_instrument"][label] = {
                "variant_minus_matlab": _stats(values, want, mask),
                "default_minus_variant": _stats(got, values, mask),
                "n_nan_default_not_variant": int((mask & nan_d & ~nan_v).sum()),
                "n_nan_variant_not_default": int((mask & ~nan_d & nan_v).sum())}
        report["variants"][name] = entry
    return report


def _stats(a, b, mask):
    """Mean, rms, 95th percentile and maximum of a - b where both have values."""
    both = mask & ~np.isnan(a) & ~np.isnan(b)
    difference = (a - b)[both]
    if difference.size == 0:
        return {"n_both": 0}
    magnitude = np.abs(difference)
    return {"n_both": int(both.sum()), "mean": float(difference.mean()),
            "rms": float(np.sqrt((difference ** 2).mean())),
            "p95": float(np.percentile(magnitude, 95)), "max": float(magnitude.max())}


def _only(a, b, mask, status):
    """Measurements where a has a value and b has not, by MATLAB status code."""
    selected = mask & ~np.isnan(a) & np.isnan(b)
    codes = np.unique(status[selected])
    return {"n": int(selected.sum()), "by_matlab_status": {
        str(int(c)): int((selected & (status == c)).sum()) for c in codes}}


if __name__ == "__main__":
    raise SystemExit(main())
