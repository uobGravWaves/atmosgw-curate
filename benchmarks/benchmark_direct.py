"""Time the direct route on a synthetic limb track (no data files needed).

Run from the repository root with the package's environment:
``python benchmarks/benchmark_direct.py [profiles]``. Prints the seconds and
the rate in measurements per second for the default node counts.
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from builders import make_obs, small_grid  # noqa: E402

from atmosgw.sample import (  # noqa: E402
    DEFAULT_FINE_GRID,
    GriddedField,
    PlaneWave,
    make_plan,
    sample_direct,
)

CHARACTERISATION = {
    "id": "BENCH-test/1", "instrument": "BENCH", "product": "temperature",
    "kernel": "gaussian", "sha256": "",
    "widths_fwhm_km": {"along": 150.0, "across": 20.0, "vertical": 1.0},
    "line_of_sight": {"rule": "file_variable",
                      "variable": "ViewDirectionAtNominalAltitude"},
    "sources": {k: "benchmark" for k in ("along", "across", "vertical",
                                         "line_of_sight")},
}


def main_timing(n_profiles):
    wave = PlaneWave(2.0, 0.01, 0.005, 0.6, 0.0, 40.0, -20.0, 40.0)
    lon, lat, pressure, values = small_grid(wave=wave)
    field = GriddedField(lon, lat, pressure, values)
    obs = make_obs(n_profiles=n_profiles, start=(40.0, -20.0))
    plan = make_plan(obs, CHARACTERISATION)
    n = int(plan["valid"].values.sum())
    start = time.perf_counter()
    # the package fallback; instruments carry their own counts ([sampling])
    sample_direct(plan, field, fine_grid=DEFAULT_FINE_GRID)
    seconds = time.perf_counter() - start
    print(f"{n} measurements, nodes {DEFAULT_FINE_GRID} "
          f"({int(np.prod(DEFAULT_FINE_GRID))} "
          f"per blob): {seconds:.2f} s, {n / seconds:.0f} measurements/s")


main_timing(int(sys.argv[1]) if len(sys.argv) > 1 else 50)
