"""Stage 4: the chosen node counts, and candidates, checked as combinations.

ERA5: for each instrument and day of ``sensitivity_era5.py``'s output, the same
measurements (the stride stored in its .json) sampled with the chosen nodes,
against that run's stored reference (65, 17, 241). Gridded analytic waves (as
part B of ``sensitivity_analytic.py``: 1.5, 0.5 and 0.1 degree grids, levels
every 0.5 km): the chosen nodes and the candidates against (129, 33, 321),
worst error over waves and measurements, relative to the amplitude. One
process; threads capped at 4 and the address space at 8 GiB.

    python sensitivity_combinations.py ERA5_FOLDER OUT.json
"""

import json
import os
import resource
import sys
import warnings
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "4"
resource.setrlimit(resource.RLIMIT_AS,
                   (8 << 30, resource.getrlimit(resource.RLIMIT_AS)[1]))
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests" / "sample")]

import numpy as np  # noqa: E402
from builders import make_obs  # noqa: E402

from atmosgw.curate.atmosphere import height_to_pressure  # noqa: E402
from atmosgw.curate.grid import grid_limb_sounders  # noqa: E402
from atmosgw.curate.obs import load_limb_sounders  # noqa: E402
from atmosgw.sample.engine import sample_factored  # noqa: E402
from atmosgw.sample.fields import PlaneWave, open_era5, synthetic_field  # noqa: E402
from atmosgw.sample.fields.analytic import field_on_grid  # noqa: E402
from atmosgw.sample.plan import make_plan  # noqa: E402

CHOSEN = {"HIRDLS": (49, 7, 31), "SABER": (49, 9, 31), "MLS": (49, 5, 121)}
CANDIDATES = {"HIRDLS": [(33, 7, 31), (41, 7, 31), (49, 7, 31), (33, 9, 41),
                         (41, 9, 41), (49, 9, 41), (49, 9, 61)],
              "SABER": [(33, 9, 31), (41, 9, 31), (49, 9, 31), (33, 11, 41),
                        (41, 11, 41), (49, 11, 41), (49, 11, 61)],
              "MLS": [(49, 5, 121)]}
DAYS = ("2007-01-01", "2007-04-01", "2007-07-01", "2007-10-01")
EXTRA = {"HIRDLS": {"additional_vars": ["ViewDirectionAtNominalAltitude"]},
         "SABER": {"line_of_sight": True},
         "MLS": {"additional_vars": ["LineOfSightAngle"]}}


def era5(folder):
    out = {}
    for instrument, fine_grid in CHOSEN.items():
        diffs = []
        for day in DAYS:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                # on the 0.5 km grid, as the stored runs of sensitivity_era5.py
                obs = grid_limb_sounders(
                    load_limb_sounders(day, instrument, **EXTRA[instrument]))
            meta = json.loads(Path(folder, f"{instrument}_{day}.json").read_text())
            obs = obs.isel(profile=slice(None, None, meta["stride"]))
            plan = make_plan(obs, instrument.lower())
            field = open_era5((obs["time"].values.min(), obs["time"].values.max()))
            got = sample_factored(plan, field, fine_grid=fine_grid,
                                  memory_budget=1 << 30)
            stored = np.load(Path(folder, f"{instrument}_{day}.npz"))
            ref = stored["reference/temperature"]
            both = np.isfinite(ref) & np.isfinite(got["temperature"])
            diffs.append((got["temperature"] - ref)[both])
        d = np.concatenate(diffs)
        out[instrument] = {"fine_grid": list(fine_grid), "n": int(d.size),
                           "rms": float(np.sqrt(np.mean(d * d))),
                           "p999": float(np.percentile(np.abs(d), 99.9)),
                           "max": float(np.abs(d).max())}
        print(instrument, fine_grid, "ERA5:", out[instrument], flush=True)
    return out


def analytic():
    out = {}
    pressure = height_to_pressure(np.arange(10.0, 80.01, 0.5))
    obs = make_obs(n_profiles=3, spacing_km=100.0, start=(40.0, -20.0),
                   heights=np.arange(20.0, 60.1, 5.0))
    az = float(obs["ViewDirectionAtNominalAltitude"].values[0, 0])
    for step in (1.5, 0.5, 0.1):
        lon = np.arange(-38.0, -1.99, step)
        lat = np.arange(28.0, 52.01, step)
        fields = []
        for lam_h, lam_z in ((300.0, 6.0), (1000.0, 20.0)):
            k, m = 2 * np.pi / lam_h, 2 * np.pi / lam_z
            a = np.deg2rad(az + 40.0)
            wave = PlaneWave(1.0, k * np.sin(a), k * np.cos(a), m, 0.3, 40.0, -20.0,
                             40.0)
            fields.append(field_on_grid(synthetic_field([wave]), lon, lat, pressure))
        for instrument, options in CANDIDATES.items():
            plan = make_plan(obs, instrument.lower(),
                             line_of_sight=[az] * 3)
            refs = [sample_factored(plan, f, fine_grid=(129, 33, 321))["temperature"]
                    for f in fields]
            for fine_grid in options:
                worst = max(float(np.nanmax(np.abs(
                    sample_factored(plan, f, fine_grid=fine_grid)["temperature"] - r)))
                    for f, r in zip(fields, refs))
                out[f"{step} {instrument} {fine_grid}"] = worst
                print(f"grid {step} {instrument} {fine_grid}: {worst:.2e}", flush=True)
    return out


summary = {"chosen": {k: list(v) for k, v in CHOSEN.items()},
           "era5": era5(sys.argv[1]), "analytic": analytic()}
Path(sys.argv[2]).write_text(json.dumps(summary, indent=1))
