"""Automatic node counts on ERA5 and GEOS 3 km: counts chosen, time, true error.

ERA5: the measurements of ``sensitivity_era5.py`` (the stride stored in its
.json) for 2007-01-01 and 2007-07-01; true error = the chosen counts against
that run's reference (65, 17, 241). GEOS: the tracks of
``sensitivity_geos.py`` (same seed); true error against its doubled counts
(129, 33, 481). Threads capped at 4, address space at 8 GiB.

    python sensitivity_auto.py ERA5_FOLDER GEOS_FILE GEOS_FOLDER OUT.json
"""

import json
import os
import resource
import sys
import time
import warnings
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "4"
resource.setrlimit(resource.RLIMIT_AS,
                   (8 << 30, resource.getrlimit(resource.RLIMIT_AS)[1]))
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests" / "sample"),
                str(ROOT / "validation")]

import netCDF4  # noqa: E402
import numpy as np  # noqa: E402
import xarray as xr  # noqa: E402
from builders import make_obs  # noqa: E402

from atmosgw.curate.grid import grid_limb_sounders  # noqa: E402
from atmosgw.curate.obs import load_limb_sounders  # noqa: E402
from atmosgw.sample.auto_fine_grid import choose_fine_grid  # noqa: E402
from atmosgw.sample.engine import sample_factored  # noqa: E402
from atmosgw.sample.fields import GriddedField, open_era5  # noqa: E402
from atmosgw.sample.plan import make_plan  # noqa: E402

EXTRA = {"HIRDLS": {"additional_vars": ["ViewDirectionAtNominalAltitude"]},
         "SABER": {"line_of_sight": True},
         "MLS": {"additional_vars": ["LineOfSightAngle"]}}


def true_error(got, base):
    both = np.isfinite(got) & np.isfinite(base)
    d = (got - base)[both]
    return {"rms": float(np.sqrt(np.mean(d * d))), "max": float(np.abs(d).max())}


def run(plan, field, base, **kw):
    t0 = time.time()
    fine_grid, report = choose_fine_grid(plan, field, **kw)
    choose = time.time() - t0
    t0 = time.time()
    got = sample_factored(plan, field, fine_grid=fine_grid, **kw)["temperature"]
    return {"fine_grid": list(fine_grid), "verified": report["verified_fine_grid"],
            "reduction_tests": len(report["coarsened"]),
            "confirmation": report["confirmation"],
            "rounds": [r["fine_grid"] for r in report["rounds"]],
            "estimated": report["estimated_error"], "true": true_error(got, base),
            "choose_seconds": choose, "run_seconds": time.time() - t0,
            "subsample": report["subsample"]}


def main(era5_folder, geos_file, geos_folder, out_file):
    out = {}
    for instrument in ("HIRDLS", "SABER", "MLS"):
        for day in ("2007-01-01", "2007-07-01"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                # on the 0.5 km grid, as the stored runs of sensitivity_era5.py
                obs = grid_limb_sounders(
                    load_limb_sounders(day, instrument, **EXTRA[instrument]))
            meta = json.loads(Path(era5_folder, f"{instrument}_{day}.json").read_text())
            obs = obs.isel(profile=slice(None, None, meta["stride"]))
            plan = make_plan(obs, instrument.lower())
            field = open_era5((obs["time"].values.min(), obs["time"].values.max()))
            stored = np.load(Path(era5_folder, f"{instrument}_{day}.npz"))
            out[f"ERA5 {instrument} {day}"] = run(plan, field,
                                                  stored["reference/temperature"])
            print(f"ERA5 {instrument} {day}", out[f"ERA5 {instrument} {day}"],
                  flush=True)
    from sensitivity_geos import FIXED_P  # the same level pressures
    ds = netCDF4.Dataset(geos_file)
    geos = GriddedField(ds["lon"][:].data, ds["lat"][:].data, FIXED_P[::-1], ds["ta"],
                        np.array(["2020-01-20T00:00"], dtype="datetime64[us]"),
                        axes=("time", "level", "latitude", "longitude"))
    rng = np.random.default_rng(20200120)
    for instrument in ("HIRDLS", "SABER", "MLS"):
        tracks = [make_obs(n_profiles=8, spacing_km=50.0,
                           start=(float(rng.uniform(-9.0, 3.0)),
                                  float(rng.uniform(16.0, 26.0))),
                           bearing=float(rng.uniform(0.0, 360.0)),
                           heights=np.arange(20.0, 60.01, 1.0)) for _ in range(25)]
        obs = xr.concat(tracks, dim="profile")
        plan = make_plan(obs, instrument.lower(),
                         line_of_sight=obs["ViewDirectionAtNominalAltitude"].values)
        doubled = np.load(Path(geos_folder, f"geos_{instrument}.npz"))["doubled"]
        out[f"GEOS {instrument}"] = run(plan, geos, doubled, memory_budget=1 << 30)
        print(f"GEOS {instrument}", out[f"GEOS {instrument}"], flush=True)
    Path(out_file).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:5])
