"""Stage 4 sensitivity study on ERA5: node counts and blob extent per direction.

For each instrument (HIRDLS, SABER, MLS) and day, every n-th profile (about
``--target`` measurements) is sampled from ERA5 (``open_era5``, real surface
pressure, nearest time, factored method) with a refined REFERENCE setting and
with settings that change one thing at a time:

- along-track, across-track or vertical node count, the other two at the
  reference;
- the extent (``extent_sigma``) with the node SPACING of the reference kept
  (the counts scaled with the extent), against an extent of 6 sigma.

Every result is stored per measurement (temperature and the fractions of
weight) with the measurement's altitude, so the analysis can split by height
and by whether the blob is fully on the model (``valid_weight_fraction`` of the
reference). ``--check`` instead runs the reference against a doubled one.

Driver (no positional arguments): runs the jobs as separate processes, at most
``--parallel`` at once, each with ``--threads`` threads and an address-space cap
of ``--cap-gib``; writes ``<out>/<instrument>_<day>[_check].npz`` and a log.
Worker: ``python sensitivity_era5.py --worker INSTRUMENT DAY OUT [--check]``.
"""

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

DAYS = ("2007-01-01", "2007-04-01", "2007-07-01", "2007-10-01")
INSTRUMENTS = ("HIRDLS", "SABER", "MLS")
CHAR = {"HIRDLS": "HIRDLS-TEMPERATURE-gaussian/2",
        "SABER": "SABER-TEMPERATURE-gaussian/1",
        "MLS": "MLS-TEMPERATURE-gaussian/2"}
REFERENCE = (65, 17, 241)
EXTENT = 4.0
SWEEP = {"along": (9, 13, 17, 21, 25, 33, 41, 49),
         "across": (3, 5, 7, 9, 11, 13),
         "vertical": (13, 21, 31, 41, 61, 81, 101, 121, 161)}
EXTENTS = (3.0, 3.5, 4.5, 5.0, 6.0)


def settings(check):
    """[(label, nodes, extent_sigma)]; the reference first."""
    if check:
        return [("reference", REFERENCE, EXTENT),
                ("doubled", tuple(2 * n - 1 for n in REFERENCE), EXTENT)]
    out = [("reference", REFERENCE, EXTENT), ("default", (33, 9, 61), EXTENT)]
    for axis, counts in SWEEP.items():
        for n in counts:
            fine_grid = list(REFERENCE)
            fine_grid[("along", "across", "vertical").index(axis)] = n
            out.append((f"{axis} {n}", tuple(fine_grid), EXTENT))
    for extent in EXTENTS:  # the reference spacing, scaled counts (odd)
        fine_grid = tuple(int(round((n - 1) * extent / EXTENT / 2)) * 2 + 1
                      for n in REFERENCE)
        out.append((f"extent {extent}", fine_grid, extent))
    return out


def worker(instrument, day, out, check, target, budget_gib):
    import warnings

    import numpy as np

    from atmosgw.curate.grid import grid_limb_sounders
    from atmosgw.curate.obs import load_limb_sounders
    from atmosgw.sample.engine import sample_factored
    from atmosgw.sample.fields import open_era5
    from atmosgw.sample.plan import make_plan
    extra = {"HIRDLS": {"additional_vars": ["ViewDirectionAtNominalAltitude"]},
             "SABER": {"line_of_sight": True},
             "MLS": {"additional_vars": ["LineOfSightAngle"]}}[instrument]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # on the 0.5 km grid, as the stage 4 runs (the loader then gridded)
        obs = grid_limb_sounders(load_limb_sounders(day, instrument, **extra))
    per_profile = np.isfinite(obs["temperature"].values).sum(axis=1)
    stride = max(1, int(round(per_profile.sum() / target)))
    obs = obs.isel(profile=slice(None, None, stride))
    plan = make_plan(obs, CHAR[instrument])
    span = (obs["time"].values.min(), obs["time"].values.max())
    field = open_era5(span)
    store = {"altitude": obs["altitude"].values, "pressure": plan["pressure"].values,
             "latitude": plan["latitude"].values, "valid": plan["valid"].values}
    for name in ("sigma_x", "sigma_y", "sigma_z"):
        store[name] = plan[name].values
    meta = {"instrument": instrument, "day": day, "stride": stride,
            "profiles": int(obs.sizes["profile"]),
            "measurements": int(plan["valid"].values.sum()), "runs": []}
    print(f"{instrument} {day}: stride {stride}, {meta['measurements']} measurements",
          flush=True)
    for label, fine_grid, extent in settings(check):
        start = time.time()
        result = sample_factored(plan, field, fine_grid=fine_grid, extent_sigma=extent,
                                 memory_budget=int(budget_gib * 2**30))
        seconds = time.time() - start
        for name in ("temperature", "valid_weight_fraction", "on_grid_fraction"):
            store[f"{label}/{name}"] = result[name]
        meta["runs"].append({"label": label, "fine_grid": list(fine_grid),
                             "extent": extent, "seconds": seconds})
        print(f"  {instrument} {day} {label} {fine_grid} {extent}: {seconds:.0f} s",
              flush=True)
    meta["resident_peak_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    np.savez(out, **store)
    Path(out).with_suffix(".json").write_text(json.dumps(meta, indent=1))


def driver(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(i, d, False) for d in DAYS for i in INSTRUMENTS]
    jobs += [(i, DAYS[0], True) for i in INSTRUMENTS]
    running, start = [], time.time()
    log = open(out / "driver.log", "a")
    while jobs or running:
        while jobs and len(running) < args.parallel:
            instrument, day, check = jobs.pop(0)
            name = f"{instrument}_{day}" + ("_check" if check else "")
            if (out / f"{name}.json").exists():
                continue  # done in an earlier run
            command = [sys.executable, __file__, "--worker", instrument, day,
                       str(out / f"{name}.npz"), "--threads", str(args.threads),
                       "--cap-gib", str(args.cap_gib), "--target", str(args.target)]
            if check:
                command.append("--check")
            handle = open(out / f"{name}.log", "w")
            running.append((name, subprocess.Popen(command, stdout=handle,
                                                   stderr=subprocess.STDOUT)))
            print(f"[{(time.time() - start) / 60:.0f} min] started {name}", file=log,
                  flush=True)
        time.sleep(10)
        for item in list(running):
            code = item[1].poll()
            if code is not None:
                running.remove(item)
                print(f"[{(time.time() - start) / 60:.0f} min] finished {item[0]} "
                      f"(exit {code})", file=log, flush=True)
    print("all done", file=log, flush=True)


parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
parser.add_argument("--worker", nargs=3, metavar=("INSTRUMENT", "DAY", "OUT"))
parser.add_argument("--check", action="store_true")
parser.add_argument("--out", default="sensitivity_era5")
parser.add_argument("--parallel", type=int, default=1)  # 6 for the stage 4 run
parser.add_argument("--threads", type=int, default=4)
parser.add_argument("--cap-gib", type=float, default=8.0)  # 24 for the stage 4 run
parser.add_argument("--target", type=int, default=10000)
args = parser.parse_args()
if args.worker:
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = str(args.threads)
    cap = int(args.cap_gib * 2**30)
    resource.setrlimit(resource.RLIMIT_AS,
                       (cap, resource.getrlimit(resource.RLIMIT_AS)[1]))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    worker(*args.worker, args.check, args.target, budget_gib=args.cap_gib / 6)
else:
    driver(args)
