"""Summarise ``sensitivity_era5.py`` output: errors against the reference.

For each instrument (the days pooled) and each setting: the difference from the
reference (K) over measurements with a value in both, as rms, 99.9th percentile
and maximum, for all measurements, for those whose blob is wholly on the model
("full": reference ``valid_weight_fraction`` >= 0.9999) and the others
("partial"); the number whose NaN state differs; and the run time. For the
vertical counts also the rms by altitude band, and the fitted order p of
rms ~ n^-p (full and partial separately). ``*_check`` files give the
reference's own error (reference against the doubled counts).

    python sensitivity_era5_analyse.py FOLDER
"""

import json
import sys
from pathlib import Path

import numpy as np

folder = Path(sys.argv[1])
BANDS = ((0, 20), (20, 40), (40, 60), (60, 100))


def stats(d):
    if d.size == 0:
        return {"n": 0}
    a = np.abs(d)
    return {"n": int(d.size), "rms": float(np.sqrt(np.mean(d * d))),
            "p999": float(np.percentile(a, 99.9)), "max": float(a.max())}


def load(instrument, check=False):
    tag = "_check" if check else ""
    files = sorted(folder.glob(f"{instrument}_2007-??-??{tag}.npz"))
    if not check:
        files = [f for f in files if not f.stem.endswith("_check")]
    data = [np.load(f) for f in files]
    metas = [json.loads(f.with_suffix(".json").read_text()) for f in files]
    return data, metas


def compare(data, metas, label, reference="reference"):
    d_all, full_all, alt_all, mismatch, seconds = [], [], [], 0, 0.0
    for d, meta in zip(data, metas):
        ref = d[f"{reference}/temperature"]
        got = d[f"{label}/temperature"]
        both = np.isfinite(ref) & np.isfinite(got)
        mismatch += int((np.isfinite(ref) != np.isfinite(got)).sum())
        d_all.append((got - ref)[both])
        full_all.append(d[f"{reference}/valid_weight_fraction"][both] >= 0.9999)
        alt_all.append(np.broadcast_to(d["altitude"], ref.shape)[both])
        seconds += next(r["seconds"] for r in meta["runs"] if r["label"] == label)
    diff, full, alt = (np.concatenate(x) for x in (d_all, full_all, alt_all))
    out = {"all": stats(diff), "full": stats(diff[full]), "partial": stats(diff[~full]),
           "nan_mismatch": mismatch, "seconds": seconds}
    out["bands_rms"] = {f"{lo}-{hi}": stats(diff[(alt >= lo) & (alt < hi)]).get("rms")
                        for lo, hi in BANDS}
    out["bands_rms_full"] = {f"{lo}-{hi}": stats(
        diff[(alt >= lo) & (alt < hi) & full]).get("rms") for lo, hi in BANDS}
    return out


summary = {}
for instrument in ("HIRDLS", "SABER", "MLS"):
    data, metas = load(instrument)
    if not data:
        continue
    labels = [r["label"] for r in metas[0]["runs"] if r["label"] != "reference"]
    rows = {label: compare(data, metas, label) for label in labels}
    # extent: against 6 sigma, at the reference spacing
    for label in [x for x in labels if x.startswith("extent")]:
        rows[label + " vs 6"] = compare(data, metas, label, "extent 6.0")
    ref_seconds = sum(next(r["seconds"] for r in m["runs"] if r["label"] == "reference")
                      for m in metas)
    order = {}
    for part in ("full", "partial"):
        n = np.array([int(x.split()[1]) for x in labels if x.startswith("vertical")])
        rms = np.array([rows[f"vertical {k}"][part].get("rms", np.nan) for k in n])
        ok = np.isfinite(rms) & (rms > 0) & (n >= 31) & (n <= 121)
        order[part] = (float(-np.polyfit(np.log(n[ok]), np.log(rms[ok]), 1)[0])
                       if ok.sum() >= 2 else None)
    check = {}
    cdata, cmetas = load(instrument, check=True)
    if cdata:
        check = compare(cdata, cmetas, "doubled")
    summary[instrument] = {"days": [m["day"] for m in metas],
                           "measurements": sum(m["measurements"] for m in metas),
                           "reference_seconds": ref_seconds, "rows": rows,
                           "vertical_order": order, "reference_vs_doubled": check}
    print(f"\n{instrument}: {summary[instrument]['measurements']} measurements over "
          f"{len(metas)} days; reference {ref_seconds:.0f} s in all")
    if check:
        full_rms, part_rms = (check[k].get("rms", 0) for k in ("full", "partial"))
        print(f"  reference vs doubled: rms {check['all']['rms']:.2e} K, max "
              f"{check['all']['max']:.2e} K (full rms {full_rms:.1e}, "
              f"partial rms {part_rms:.1e})")
    print(f"  vertical order p (rms ~ n^-p, 31-121 nodes): full {order['full']}, "
          f"partial {order['partial']}")
    print(f"  {'setting':22s} {'rms':>9s} {'p99.9':>9s} {'max':>9s} | {'full rms':>9s} "
          f"{'full max':>9s} | {'part rms':>9s} {'part max':>9s} {'n part':>7s} "
          f"{'NaN≠':>5s} {'sec':>6s}")
    for label, r in rows.items():
        a, f, p = r["all"], r["full"], r["partial"]
        print(f"  {label:22s} {a['rms']:9.2e} {a['p999']:9.2e} {a['max']:9.2e} | "
              f"{f.get('rms', np.nan):9.2e} {f.get('max', np.nan):9.2e} | "
              f"{p.get('rms', np.nan):9.2e} {p.get('max', np.nan):9.2e} "
              f"{p['n']:7d} {r['nan_mismatch']:5d} {r['seconds']:6.0f}")
    print("  vertical rms by altitude band (all / full):")
    for label in [x for x in labels if x.startswith("vertical") or x == "default"]:
        b, bf = rows[label]["bands_rms"], rows[label]["bands_rms_full"]
        print(f"    {label:14s} " + "  ".join(
            f"{k}: {b[k] if b[k] is None else round(b[k], 4)} / "
            f"{bf[k] if bf[k] is None else round(bf[k], 4)}" for k in b))
(folder / "summary.json").write_text(json.dumps(summary, indent=1))
