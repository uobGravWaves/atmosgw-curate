"""Stage 4: node-count sensitivity on GEOS 3 km (DYAMOND winter).

Model: a regridded subset of GEOS 3 km temperature (2020-01-20 00 UTC; CDO
remapnn onto a 0.025 degree grid, lon 9.94-32.06, lat -15.06-9.06, 181 model
levels, one step), path given on the command line. The file has no pressure:
the levels get the nominal GEOS L181 pressures that Model-Sampling's
load_dyamond_common.m uses with FixedPFlag (an approximation below about 100
hPa; it does not matter for a convergence test, which compares node counts on
the same field).

Geometry: synthetic tracks (tests/sample/builders.make_obs), 25 per instrument, 8
profiles 50 km apart, random start (seed 20200120) and bearing well inside the
box, levels 20-60 km every 1 km, line of sight along the track. Part 1 (as
sensitivity_era5.py): reference (65, 17, 241), extent 4, one axis at a time,
extents at the reference spacing, and doubled counts (129, 33, 481). Part 2:
the chosen per-instrument counts and two finer candidates, against the
reference and the doubled counts. Threads capped at 4, address space at 8 GiB.

    python sensitivity_geos.py GEOS_FILE OUT_FOLDER
"""

import json
import os
import resource
import sys
import time
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "4"
resource.setrlimit(resource.RLIMIT_AS,
                   (8 << 30, resource.getrlimit(resource.RLIMIT_AS)[1]))
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests" / "sample")]

import netCDF4  # noqa: E402
import numpy as np  # noqa: E402
import xarray as xr  # noqa: E402
from builders import make_obs  # noqa: E402

from atmosgw.sample.engine import sample_factored  # noqa: E402
from atmosgw.sample.fields import GriddedField  # noqa: E402
from atmosgw.sample.plan import make_plan  # noqa: E402

# nominal GEOS L181 pressures (hPa), surface to top, from load_dyamond_common.m
FIXED_P = np.array([
    1008.3652, 1006.1125, 1003.6658, 1001.0101, 998.13165, 995.01276, 991.63477,
    987.98083, 984.02991, 979.76385, 975.15991, 970.19617, 964.85162, 959.10510,
    952.93085, 946.30682, 939.21198, 931.62286, 923.52069, 914.88068, 905.68677,
    895.92084, 885.56885, 874.61884, 863.06305, 850.89728, 838.11896, 824.73474,
    810.75177, 796.18555, 781.05774, 765.39398, 749.22852, 732.59888, 715.55164,
    698.13708, 680.41010, 662.42670, 644.25299, 625.95697, 607.60797, 589.27515,
    571.02869, 552.93750, 535.06641, 517.47650, 500.26202, 483.49414, 467.20297,
    451.38226, 436.02444, 421.11563, 406.64743, 392.61063, 378.99368, 365.78625,
    352.97913, 340.56210, 328.52609, 316.86224, 305.56061, 294.61130, 284.00595,
    273.73602, 263.79272, 254.16740, 244.85287, 235.83958, 227.11940, 218.68471,
    210.52814, 202.64204, 195.01849, 187.64998, 180.53036, 173.65205, 167.00713,
    160.59064, 154.39568, 148.41571, 142.64375, 137.07347, 131.70009, 126.51762,
    121.51954, 116.70026, 112.05444, 107.57777, 103.26315, 99.107353, 95.104362,
    91.248917, 87.538086, 83.963913, 80.518509, 77.193420, 73.981903, 70.876968,
    67.872124, 64.961655, 62.141167, 59.405766, 56.750366, 54.173119, 51.673130,
    49.250134, 46.903931, 44.634087, 42.440006, 40.321148, 38.276867, 36.306076,
    34.407806, 32.580643, 30.823042, 29.133589, 27.511152, 25.954039, 24.460752,
    23.030113, 21.660688, 20.350769, 19.098953, 17.904091, 16.764410, 15.678376,
    14.644983, 13.662410, 12.729040, 11.843728, 11.004971, 10.211002, 9.4605923,
    8.7524252, 8.0846062, 7.4559150, 6.8651080, 6.3103070, 5.7903557, 5.3039913,
    4.8493214, 4.4253492, 4.0306673, 3.6635652, 3.3233337, 3.0081916, 2.7167423,
    2.4482894, 2.2010057, 1.9739232, 1.7659978, 1.5756230, 1.4023839, 1.2446179,
    1.1013640, 0.97193444, 0.85479808, 0.74967796, 0.65521342, 0.57071102,
    0.49539959, 0.42822772, 0.36900148, 0.31642285, 0.27038151, 0.22983353,
    0.19446401, 0.16369103, 0.13698566, 0.11397021, 0.094084047, 0.077148452,
    0.062610246, 0.050387368, 0.039958704, 0.031233277, 0.023860855, 0.017500000,
    0.012000000, 0.0072500003, 0.0032572495])
REFERENCE = (65, 17, 241)
SWEEP = {"along": (9, 13, 17, 21, 25, 33, 41, 49),
         "across": (3, 5, 7, 9, 11, 13),
         "vertical": (13, 21, 31, 41, 61, 81, 101, 121, 161)}
EXTENTS = (3.0, 3.5, 4.5, 5.0, 6.0)
CANDIDATES = {"HIRDLS": [(49, 7, 31), (97, 13, 31), (129, 17, 31)],
              "SABER": [(49, 9, 31), (97, 17, 31), (129, 25, 31)],
              "MLS": [(49, 5, 121), (97, 9, 121), (129, 13, 121)]}


def settings():
    out = [("reference", REFERENCE, 4.0), ("default", (33, 9, 61), 4.0),
           ("doubled", tuple(2 * n - 1 for n in REFERENCE), 4.0)]
    for axis, counts in SWEEP.items():
        for n in counts:
            fine_grid = list(REFERENCE)
            fine_grid[("along", "across", "vertical").index(axis)] = n
            out.append((f"{axis} {n}", tuple(fine_grid), 4.0))
    for extent in EXTENTS:
        fine_grid = tuple(int(round((n - 1) * extent / 4.0 / 2)) * 2 + 1
                          for n in REFERENCE)
        out.append((f"extent {extent}", fine_grid, extent))
    for fine_grid in sum(CANDIDATES.values(), []):
        out.append((f"candidate {fine_grid}", fine_grid, 4.0))
    return out


def stats(d):
    a = np.abs(d)
    return {"rms": float(np.sqrt(np.mean(d * d))),
            "p999": float(np.percentile(a, 99.9)), "max": float(a.max())}


def main(path, out_dir):
    start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = netCDF4.Dataset(path)
    lon, lat = ds["lon"][:].data, ds["lat"][:].data
    field = GriddedField(lon, lat, FIXED_P[::-1], ds["ta"],
                         np.array(["2020-01-20T00:00"], dtype="datetime64[us]"),
                         axes=("time", "level", "latitude", "longitude"))
    rng = np.random.default_rng(20200120)
    summary = {}
    for instrument in ("HIRDLS", "SABER", "MLS"):
        tracks = [make_obs(n_profiles=8, spacing_km=50.0,
                           start=(float(rng.uniform(-9.0, 3.0)),
                                  float(rng.uniform(16.0, 26.0))),
                           bearing=float(rng.uniform(0.0, 360.0)),
                           heights=np.arange(20.0, 60.01, 1.0)) for _ in range(25)]
        obs = xr.concat(tracks, dim="profile")
        plan = make_plan(obs, instrument.lower(),
                         line_of_sight=obs["ViewDirectionAtNominalAltitude"].values)
        store = {}
        rows = {}
        for label, fine_grid, extent in settings():
            if (label.startswith("candidate")
                    and fine_grid not in CANDIDATES[instrument]):
                continue
            t0 = time.time()
            result = sample_factored(plan, field, fine_grid=fine_grid,
                                     extent_sigma=extent, memory_budget=1 << 30)
            store[label] = result["temperature"]
            store[label + " valid"] = result["valid_weight_fraction"]
            rows[label] = {"fine_grid": list(fine_grid), "extent": extent,
                           "seconds": time.time() - t0}
            print(f"  {instrument} {label}: {rows[label]['seconds']:.0f} s", flush=True)
        np.savez(out_dir / f"geos_{instrument}.npz", **store)
        for label, row in rows.items():
            bases = {"reference": store["reference"], "doubled": store["doubled"]}
            if label.startswith("extent"):
                bases = {"extent 6.0": store["extent 6.0"]}
            for name, base in bases.items():
                both = np.isfinite(base) & np.isfinite(store[label])
                if both.any() and label != name:
                    row["vs " + name] = stats((store[label] - base)[both])
        full = store["reference valid"] >= 0.9999
        has_value = np.isfinite(store["reference"])
        summary[instrument] = {"measurements": int(has_value.sum()),
                               "partial": int((has_value & ~full).sum()), "rows": rows}
        print(json.dumps(summary[instrument], indent=1), flush=True)
    summary["seconds"] = time.time() - start
    (out_dir / "geos_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
