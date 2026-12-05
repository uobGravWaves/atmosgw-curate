"""ERA5 with its real surface pressure against the MATLAB loader's fixed one.

The MATLAB loader gives every column the pressure axis of ln ps = 11.06059
(ps = 636 hPa); this script samples one day of HIRDLS geometry (every
``--stride``-th profile) from ERA5 opened with ``surface_pressure="file"`` and
with ``"matlab"`` and reports the difference (real minus fixed) by altitude band:
mean, rms and largest, and the number of measurements that have a value in one
and not the other. The observations are gridded (``grid_limb_sounders``; default
18-60 km every 0.5 km, or ``--heights``), as when Q9 was recorded. Real files are
read lazily; threads are capped at 4 and the address space at 8 GiB before numpy
is imported.

    python era5_surface_pressure_difference.py [--day 2007-01-01] [--stride 20]
        [--heights 5:0.5:60] [--fine-grid 33,9,61]
"""

import argparse
import json
import os
import resource
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "4"
soft, hard = resource.getrlimit(resource.RLIMIT_AS)
resource.setrlimit(resource.RLIMIT_AS, (8 * 1024 ** 3, hard))

import numpy as np  # noqa: E402

from atmosgw.curate.grid import grid_limb_sounders  # noqa: E402
from atmosgw.curate.obs import load_limb_sounders  # noqa: E402
from atmosgw.sample.fields import open_era5  # noqa: E402
from atmosgw.sample.output import sample_model  # noqa: E402

BANDS = ((0, 12), (12, 18), (18, 30), (30, 1000))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--day", default="2007-01-01")
    parser.add_argument("--stride", type=int, default=20)
    parser.add_argument("--heights", default=None, help="start:step:stop in km")
    parser.add_argument("--fine-grid", default="33,9,61")
    args = parser.parse_args()
    fine_grid = tuple(int(n) for n in args.fine_grid.split(","))
    grid = {}
    if args.heights:
        a, s, b = (float(x) for x in args.heights.split(":"))
        grid["height_scale"] = np.arange(a, b + s / 2, s)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        obs = grid_limb_sounders(load_limb_sounders(
            args.day, "HIRDLS", additional_vars=["ViewDirectionAtNominalAltitude"]),
            **grid)
    obs = obs.isel(profile=slice(None, None, args.stride))
    span = (obs["time"].values.min(), obs["time"].values.max())
    result = {}
    for label, option in (("real", "file"), ("fixed", "matlab")):
        field = open_era5(span, surface_pressure=option)
        out = sample_model(obs, field, "HIRDLS-TEMPERATURE-gaussian/2", method="auto",
                           fine_grid=fine_grid)
        result[label] = out["temperature"].values.astype(np.float64)
    alt = obs["altitude"].values
    real, fixed = result["real"], result["fixed"]
    report = {"day": args.day, "profiles": int(obs.sizes["profile"]),
              "levels": int(obs.sizes["level"]), "fine_grid": list(fine_grid),
              "altitude_range_km": [float(np.nanmin(alt)), float(np.nanmax(alt))],
              "bands": {}}
    for low, high in BANDS:
        band = (alt >= low) & (alt < high)
        both = band & np.isfinite(real) & np.isfinite(fixed)
        d = (real - fixed)[both]
        report["bands"][f"{low}-{high} km"] = {
            "measurements": int(band.sum()), "both": int(both.sum()),
            "only_real": int((band & np.isfinite(real) & ~np.isfinite(fixed)).sum()),
            "only_fixed": int((band & ~np.isfinite(real) & np.isfinite(fixed)).sum()),
            "mean": float(d.mean()) if d.size else None,
            "rms": float(np.sqrt((d ** 2).mean())) if d.size else None,
            "max": float(np.abs(d).max()) if d.size else None}
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
