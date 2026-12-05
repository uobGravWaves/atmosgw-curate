"""Stage 4 sensitivity study on analytic waves: node counts per direction.

Part A, exact waves (no grid). The blob's nodes are a Cartesian product, so for
a plane wave the discrete response is the product of three 1-D discrete
responses sum_j w_j cos(k x_j) (``gaussian_axis``), and the exact response the
product of exp(-(k sigma)^2 / 2). The error relative to the wave amplitude is
evaluated per axis, for every width the instrument files give (all table rows,
every 1 km of altitude) and every wavelength from ``LAMBDA_MIN`` upwards
(log-spaced to 20,000 km horizontally, 200 km vertically), and the smallest odd
count with every error below ``TARGET / 3`` is reported (three axes: the 3-D
error is at most about the sum). Checked end to end with ``sample_direct`` on
``synthetic_field`` for oblique waves.

Part B, the same waves on grids (1.5, 0.5 and 0.1 degree; levels every 0.5 km):
the model is interpolated (bilinear, linear in log pressure), so the integrand
has kinks at the grid lines. Error of each node count against a refined count
on the same grid, per axis, relative to the wave amplitude.

    python sensitivity_analytic.py OUT_FOLDER
"""

import json
import os
import resource
import sys
import time
import tomllib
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
from atmosgw.sample.blob import fwhm_to_sigma, gaussian_axis  # noqa: E402
from atmosgw.sample.engine import sample_direct, sample_factored  # noqa: E402
from atmosgw.sample.fields import PlaneWave, gaussian_response, synthetic_field  # noqa: E402
from atmosgw.sample.fields.analytic import field_on_grid  # noqa: E402
from atmosgw.sample.plan import make_plan  # noqa: E402

TARGET = 1e-3  # 0.1 % of the wave amplitude
LAMBDA_MIN = {"along": 100.0, "across": 100.0, "vertical": 2.0}  # km
LAMBDA_MAX = {"along": 20000.0, "across": 20000.0, "vertical": 200.0}
AXES = ("along", "across", "vertical")
EXTENT = 4.0


def widths(instrument):
    """sigma (km) per axis over 0-100 km altitude, every 1 km."""
    char = tomllib.loads((ROOT / "characterisations" / f"{instrument.lower()}.toml")
                         .read_text())
    z = np.arange(0.0, 100.1, 1.0)
    out = {}
    for axis in AXES:
        w = char["widths_fwhm_km"][axis]
        fwhm = (np.interp(z, w["altitude_km"], w["fwhm_km"]) if isinstance(w, dict)
                else np.full(z.size, float(w)))
        out[axis] = np.unique(fwhm_to_sigma(fwhm))
    return out


def axis_error(sigma, n, k, extent=EXTENT):
    x, w = gaussian_axis(sigma, n, extent)
    discrete = (w[None, :] * np.cos(k[:, None] * x[None, :])).sum(axis=1)
    return np.abs(discrete - np.exp(-0.5 * (k * sigma) ** 2))


def part_a():
    result = {}
    for instrument in ("HIRDLS", "SABER", "MLS"):
        sig = widths(instrument)
        row = {}
        for axis in AXES:
            k = 2 * np.pi / np.geomspace(LAMBDA_MIN[axis], LAMBDA_MAX[axis], 400)
            k = np.append(k, 0.0)
            for n in range(3, 400, 2):
                worst = max(axis_error(s, n, k).max() for s in sig[axis])
                if worst < TARGET / 3:
                    break
            row[axis] = {"fine_grid": n, "worst_error": float(worst),
                         "sigma_km": [float(sig[axis].min()), float(sig[axis].max())]}
        result[instrument] = row
        print(instrument, {a: row[a]["fine_grid"] for a in AXES},
              {a: [round(v, 2) for v in row[a]["sigma_km"]] for a in AXES})
    # the extent alone: the truncation error at k = 0 is 0 (weights renormalised);
    # the largest over k of the error with a very fine spacing
    k = 2 * np.pi / np.geomspace(0.5, 1e5, 2000)
    result["extent_error"] = {str(e): float(axis_error(1.0, 2001, k, e).max())
                              for e in (3.0, 3.5, 4.0, 4.5, 5.0)}
    print("truncation error by extent:", result["extent_error"])
    return result


def oblique_check(counts):
    """sample_direct on exact waves with the Part A counts: error / amplitude."""
    out = {}
    for instrument, row in counts.items():
        if instrument == "extent_error":
            continue
        fine_grid = tuple(row[a]["fine_grid"] for a in AXES)
        char = instrument.lower()
        worst = 0.0
        for lam_h, lam_z, turn in ((100.0, 2.0, 30.0), (300.0, 6.0, 70.0),
                                   (1000.0, 20.0, 10.0), (150.0, 3.0, 50.0)):
            obs = make_obs(n_profiles=1, start=(40.0, -20.0),
                           heights=np.array([25.0, 40.0, 55.0]))
            az = float(obs["ViewDirectionAtNominalAltitude"].values[0, 0])
            k, m = 2 * np.pi / lam_h, 2 * np.pi / lam_z
            a = np.deg2rad(az + turn)
            for z0 in (25.0, 40.0, 55.0):
                wave = PlaneWave(1.0, k * np.sin(a), k * np.cos(a), m, 0.3, 40.0,
                                 -20.0, z0)
                plan = make_plan(obs, char, line_of_sight=[az])
                got = sample_direct(plan, synthetic_field([wave]), fine_grid=fine_grid)
                level = [25.0, 40.0, 55.0].index(z0)
                s = [float(plan[f"sigma_{n}"].values[0, level]) for n in "xyz"]
                exact = gaussian_response(wave, *s, az) * np.cos(0.3)
                worst = max(worst, abs(float(got["temperature"][0, level]) - exact))
        out[instrument] = {"fine_grid": list(fine_grid), "worst_error": worst}
        print(f"{instrument} {fine_grid}: "
              f"worst |sampled - exact| / amplitude {worst:.2e}")
    return out


def part_b():
    """Gridded waves: error per axis count against a refined count."""
    result = {}
    sweep = {"along": (9, 13, 17, 25, 33, 49, 65), "across": (3, 5, 7, 9, 13, 17),
             "vertical": (13, 21, 31, 41, 61, 81, 121, 161)}
    reference = (129, 33, 321)
    z = np.arange(10.0, 80.01, 0.5)
    pressure = height_to_pressure(z)
    obs = make_obs(n_profiles=3, spacing_km=100.0, start=(40.0, -20.0),
                   heights=np.arange(20.0, 60.1, 5.0))
    az = float(obs["ViewDirectionAtNominalAltitude"].values[0, 0])
    for step in (1.5, 0.5, 0.1):
        lon = np.arange(-38.0, -1.99, step)
        lat = np.arange(28.0, 52.01, step)
        for instrument in ("HIRDLS", "SABER", "MLS"):
            plan = make_plan(obs, instrument.lower(),
                             line_of_sight=[az] * 3)
            errors = {a: {} for a in AXES}
            for lam_h, lam_z in ((300.0, 6.0), (1000.0, 20.0)):
                k, m = 2 * np.pi / lam_h, 2 * np.pi / lam_z
                a = np.deg2rad(az + 40.0)
                wave = PlaneWave(1.0, k * np.sin(a), k * np.cos(a), m, 0.3, 40.0,
                                 -20.0, 40.0)
                field = field_on_grid(synthetic_field([wave]), lon, lat, pressure)
                ref = sample_factored(plan, field, fine_grid=reference)["temperature"]
                for axis, counts in sweep.items():
                    for n in counts:
                        fine_grid = list(reference)
                        fine_grid[AXES.index(axis)] = n
                        t = sample_factored(plan, field,
                                            fine_grid=tuple(fine_grid))["temperature"]
                        e = float(np.nanmax(np.abs(t - ref)))
                        errors[axis][n] = max(errors[axis].get(n, 0.0), e)
            result[f"{step} {instrument}"] = errors
            table = {ax: {n: f"{e:.1e}" for n, e in errs.items()}
                     for ax, errs in errors.items()}
            print(f"grid {step} deg, {instrument}:", table, flush=True)
    return result


start = time.time()
out_dir = Path(sys.argv[1])
out_dir.mkdir(parents=True, exist_ok=True)
summary = {"target": TARGET, "lambda_min_km": LAMBDA_MIN}
summary["part_a"] = part_a()
summary["oblique_check"] = oblique_check(summary["part_a"])
summary["part_b"] = part_b()
summary["seconds"] = time.time() - start
(out_dir / "sensitivity_analytic.json").write_text(json.dumps(summary, indent=1))
print(f"done in {summary['seconds']:.0f} s")
