"""Stage 3 benchmark: one real HIRDLS day against ERA5 opened lazily.

HIRDLS 2007-01-01 (``load_limb_sounders``, every ``--stride``-th profile; all
profiles by default, ``--smoke`` = every 50th) sampled from ERA5 on its model
levels with the real surface pressure (``open_era5``, lazy), with

- route "factored": time and traced peak memory;
- the weight table: build time, first-field time (apply to ``t``) and
  additional-field time (apply the same table to ``u`` of the same files, on the
  same grid and levels: checked);

and for each step: peak memory (``tracemalloc``, whose overhead is in the
times; and the process's peak resident size so far), the number of model block
reads and bytes read as a fraction of the two daily files, and how many
batches the memory budget split. Table: size and the split of its rows into
separable, sparse (exception) and rows flagged as depending on the surface
pressure. ``--memory-budget`` (bytes, default 1 GiB), ``--fine-grid`` (default
33,9,61), ``--out`` a folder for ``stage3_benchmark.txt`` and ``.json``
(default a new temporary folder). Threads are capped at 4 and the address
space at 8 GiB before numpy is imported.

    python stage3_benchmark.py --smoke
"""

import argparse
import json
import os
import resource
import sys
import tempfile
import time
import tracemalloc
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "4"
_soft, _hard = resource.getrlimit(resource.RLIMIT_AS)
resource.setrlimit(resource.RLIMIT_AS, (8 * 1024 ** 3, _hard))

import numpy as np  # noqa: E402
from atmosgw.curate.obs import load_limb_sounders  # noqa: E402

from atmosgw.sample import (  # noqa: E402
    apply_weights,
    build_weights,
    make_plan,
    open_era5,
    sample_factored,
)
from atmosgw.sample import engine as engine_module  # noqa: E402
from atmosgw.sample.fields import blocks as blocks_module  # noqa: E402
from atmosgw.sample.weights import EXCEPTION, SEPARABLE, grid_hash  # noqa: E402

CHARACTERISATION = "HIRDLS-TEMPERATURE-gaussian/1"


class Counters:
    reads = 0
    bytes = 0
    splits = 0


def install_counters():
    """Count every block read from a backing and every batch split."""
    original = blocks_module.Hyperslab.read

    def read(self, *args, **kwargs):
        out = original(self, *args, **kwargs)
        Counters.reads += 1
        Counters.bytes += out.nbytes
        return out

    blocks_module.Hyperslab.read = read
    init = engine_module._TooBigError.__init__

    def counted(self, *args, **kwargs):
        Counters.splits += 1
        init(self, *args, **kwargs)

    engine_module._TooBigError.__init__ = counted


def measure(label, report, function, *args, size, **kwargs):
    Counters.reads = Counters.bytes = Counters.splits = 0
    tracemalloc.start()
    start = time.time()
    result = function(*args, **kwargs)
    seconds = time.time() - start
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    entry = {"seconds": seconds, "peak_traced_MB": peak / 1e6,
             "resident_peak_so_far_MB": resource.getrusage(
                 resource.RUSAGE_SELF).ru_maxrss / 1024.0,
             "block_reads": Counters.reads,
             "bytes_read_MB": Counters.bytes / 1e6,
             "fraction_of_the_two_files": Counters.bytes / size,
             "batches_split": Counters.splits}
    report[label] = entry
    print(f"{label}: {seconds:.1f} s, traced peak {entry['peak_traced_MB']:.0f} MB, "
          f"resident {entry['resident_peak_so_far_MB']:.0f} MB, {Counters.reads} "
          f"reads, {Counters.bytes / 1e6:.0f} MB = "
          f"{100 * entry['fraction_of_the_two_files']:.1f} % of the files, "
          f"{Counters.splits} split")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--day", default="2007-01-01")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--smoke", action="store_true", help="every 50th profile")
    parser.add_argument("--memory-budget", type=int, default=1 << 30)
    parser.add_argument("--fine-grid", default="33,9,61")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    stride = 50 if args.smoke else args.stride
    fine_grid = tuple(int(n) for n in args.fine_grid.split(","))
    out_dir = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix="stage3_"))
    out_dir.mkdir(parents=True, exist_ok=True)
    install_counters()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        obs = load_limb_sounders(args.day, "HIRDLS",
                                 additional_vars=["ViewDirectionAtNominalAltitude"])
    obs = obs.isel(profile=slice(None, None, stride))
    plan = make_plan(obs, CHARACTERISATION)
    span = (obs["time"].values.min(), obs["time"].values.max())
    field_t = open_era5(span)
    field_u = open_era5(span, variable="u")
    size = sum(os.path.getsize(f) for f in field_t.files)
    report = {"day": args.day, "stride": stride, "profiles": int(obs.sizes["profile"]),
              "measurements": int(plan["valid"].values.sum()),
              "fine_grid": list(fine_grid),
              "memory_budget": args.memory_budget, "files": list(field_t.files),
              "files_MB": size / 1e6, "model_steps": int(field_t.times.size),
              "same_grid_and_levels": grid_hash(field_t) == grid_hash(field_u)}
    print(f"{report['measurements']} measurements of {args.day} (stride {stride}), "
          f"{field_t.times.size} model steps, {len(field_t.files)} files "
          f"({size / 1e6:.0f} MB); u on the same grid and levels: "
          f"{report['same_grid_and_levels']}")
    common = {"fine_grid": fine_grid, "memory_budget": args.memory_budget}
    measure("factored_temperature", report, sample_factored, plan, field_t,
            size=size, **common)
    table = measure("table_build", report, build_weights, plan, field_t, size=size,
                    **common)
    measure("table_apply_temperature", report, apply_weights, table, field_t,
            size=size, memory_budget=args.memory_budget)
    measure("table_apply_u", report, apply_weights, table, field_u, size=size,
            memory_budget=args.memory_budget)
    kinds = table.kind
    report["table"] = {
        "size_MB": table.nbytes / 1e6, "nnz": table.nnz,
        "separable": int(np.count_nonzero(kinds == SEPARABLE)),
        "sparse": int(np.count_nonzero(kinds == EXCEPTION)),
        "unsupported": int(np.count_nonzero(kinds == 3)),
        "flagged_surface_pressure": int(np.count_nonzero(table.dependent)),
        "centre_rows_flagged": int(np.count_nonzero(table.simple_dependent))}
    print("table:", json.dumps(report["table"]))
    text = json.dumps(report, indent=1)
    (out_dir / "stage3_benchmark.json").write_text(text)
    lines = [f"{k}: {v}" for k, v in report.items() if not isinstance(v, dict)]
    lines += [f"{k}: {json.dumps(v)}" for k, v in report.items() if isinstance(v, dict)]
    (out_dir / "stage3_benchmark.txt").write_text("\n".join(lines) + "\n")
    print(f"written to {out_dir}")


if __name__ == "__main__":
    main()
