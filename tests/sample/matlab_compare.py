"""Shared helpers for the tests against MATLAB reference files made by
``tests/sample/matlab/make_sampler_reference.m`` (layout in
``tests/sample/matlab/README.md``).

Per file: ``Track``, ``Weight``, ``Recon``; per model case ``<case>``:
``Model_<case>`` (the loader's output, before the core's set-up),
``Settings_<case>`` (as the core saved them), ``Sampled_Data_<case>`` (``T``,
``TSimple`` and the reshaped track fields, [levels x profiles]) and
``Summary.<case>`` (``InnerError``, ``StepUsed``); ``Blobs`` (intermediate
arrays of a few measurements) in the small fixture.
"""

import numpy as np

from atmosgw.sample._compat import log10
from atmosgw.sample.matlab import (
    _load_mat,
    prepare_model,
    read_track,
    reconstruct,
    reconstruction_order,
    sample_track,
)


def limit_memory(max_gb=8.0):
    """Cap this process's address space, so that a mistake in a long comparison
    fails with MemoryError instead of exhausting a shared machine. An existing
    limit is never raised: the cap is the smaller of ``max_gb`` and a finite
    current soft limit (and of the hard limit). Returns the previous
    ``(soft, hard)`` limits, to pass to ``restore_memory``, or None where the
    operating system has no such limit (Windows)."""
    try:
        import resource
    except ImportError:
        return None
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    limit = int(max_gb * 1024 ** 3)
    for existing in (soft, hard):
        if existing != resource.RLIM_INFINITY:
            limit = min(limit, existing)
    resource.setrlimit(resource.RLIMIT_AS, (limit, hard))
    return soft, hard


def restore_memory(previous):
    """Put back the limits returned by ``limit_memory``."""
    if previous is None:
        return
    import resource

    resource.setrlimit(resource.RLIMIT_AS, previous)


def load(path):
    """The variables of a reference file, as a dict."""
    return _load_mat(path)


def case_names(reference):
    return [k[len("Model_"):] for k in reference if k.startswith("Model_")]


def settings(reference, case):
    return reference[f"Settings_{case}"]


def prepared_model(reference, case):
    """The core's model set-up, from the loader output saved in the file."""
    model = reference[f"Model_{case}"]
    st = settings(reference, case)
    axes = {k: np.atleast_1d(model[k]).reshape(-1)
            for k in ("Lon", "Lat", "Time", "Prs")}
    shape = (axes["Time"].size, axes["Lon"].size, axes["Lat"].size, axes["Prs"].size)
    t = np.asarray(model["T"]).reshape(shape, order="F")
    # the limits as the user asked for them (the core overwrites Settings.MinPrs
    # and .MaxPrs; the originals are kept in MinPrsSet and MaxPrsSet)
    return prepare_model(axes["Lon"], axes["Lat"], axes["Prs"], axes["Time"], t,
                         min_prs=float(st.get("MinPrsSet", st["MinPrs"])),
                         max_prs=float(st.get("MaxPrsSet", st["MaxPrs"])))


def run_case(reference, case, *, indices=None, placement_class=None, keep_nodes=False,
             model=None):
    """The matching mode on a reference file's inputs for one model case."""
    st = settings(reference, case)
    track = read_track({k: reference[k] for k in ("Track", "Weight", "Recon")})
    model = prepared_model(reference, case) if model is None else model
    result = sample_track(
        track, model=model,
        fine_spacing=tuple(float(v) for v in np.atleast_1d(st["FineGrid"])),
        blob_scale=float(st["BlobScale"]), min_signal=float(st["MinSignal"]),
        include_nans=bool(st["IncludeNaNs"]), indices=indices,
        placement_class=placement_class, keep_nodes=keep_nodes)
    result["reconstructed"] = reconstruct(
        {**track["Track"], "Prs": log10(np.asarray(track["Track"]["Prs"]))},
        track["Recon"], result)
    return result, track, model


def to_track_order(reshaped, recon):
    """Invert the reconstructor's reshape: [level x profile] -> flat track order."""
    order, _ = reconstruction_order(
        {k: np.atleast_1d(v).reshape(-1) for k, v in recon.items()})
    flat = np.empty(order.size, dtype=np.asarray(reshaped).dtype)
    flat[order] = np.asarray(reshaped).reshape(-1, order="F")
    return flat


def compare_reference(reference, case, *, stride=1, placement_class=None,
                      model=None):
    """Run the matching mode on every ``stride``-th profile (all levels, so every
    instrument and level is covered) and compare with the MATLAB output.
    Returns a report dict: per-instrument statistics of T and TSimple, status
    and step mismatches, kept-set differences of the recorded blobs (if any),
    the number of measurements run and the run time."""
    track = read_track({k: reference[k] for k in ("Track", "Weight", "Recon")})
    recon = track["Recon"]
    profile = np.asarray(recon["x"]).reshape(-1)
    inst = np.asarray(track["Track"]["Inst"]).reshape(-1)
    chosen = np.isin(profile, np.unique(profile)[::stride]) if stride > 1 else np.ones(
        profile.size, dtype=bool)
    indices = np.flatnonzero(chosen)
    blob_indices = [int(b["TrackIndex"]) - 1 for b in reference.get("Blobs", [])
                    if b["Built"]]
    # node arrays are kept ONLY for the few recorded blobs, in a separate small
    # run: keeping them for every measurement needs tens of gigabytes
    result, _, model = run_case(reference, case, indices=indices,
                                placement_class=placement_class, keep_nodes=False,
                                model=model)
    blob_nodes = {}
    if blob_indices:
        blob_result, _, _ = run_case(
            reference, case, indices=np.asarray(blob_indices),
            placement_class=placement_class, keep_nodes=True, model=model)
        blob_nodes = blob_result["nodes"]
    sampled = reference[f"Sampled_Data_{case}"]
    report = {"n_run": int(indices.size), "seconds": result["elapsed_seconds"],
              "instruments": {}}
    names = list(reference["Track"].get("InstNames", []))
    for name in ("T", "TSimple"):
        want = to_track_order(sampled[name], recon).astype(np.float64)
        got = np.asarray(result[name], dtype=np.float64)
        for k in np.unique(inst[chosen]):
            label = names[int(k) - 1] if names else str(int(k))
            mask = chosen & (inst == k)
            report["instruments"].setdefault(label, {})[name] = difference_stats(
                got, want, mask)
        report[name] = difference_stats(got, want, chosen)
    summary = reference["Summary"][case]
    report["status_mismatches"] = int(np.sum(
        result["status"][chosen] != np.asarray(summary["InnerError"])[chosen]))
    ok = chosen & (result["status"] == 0)
    report["step_mismatches"] = int(np.sum(
        result["time_step"][ok] + 1 != np.asarray(summary["StepUsed"])[ok]))
    differ = 0
    n_blobs = 0
    for b in reference.get("Blobs", []):
        if b["Built"]:
            n_blobs += 1
            kept = blob_nodes[int(b["TrackIndex"]) - 1]["points"]
            differ += set(kept) != set(np.atleast_1d(b["Points"]).astype(int))
    report["blobs_compared"], report["blobs_kept_set_differs"] = n_blobs, differ
    return report


def nan_pattern_equal(python, matlab):
    return bool(np.array_equal(np.isnan(np.asarray(python, dtype=np.float64)),
                               np.isnan(np.asarray(matlab, dtype=np.float64))))


def difference_stats(python, matlab, mask=None):
    """Max and rms absolute difference over the values both have, and the NaN
    pattern agreement."""
    python = np.asarray(python, dtype=np.float64)
    matlab = np.asarray(matlab, dtype=np.float64)
    assert python.shape == matlab.shape, f"{python.shape} vs {matlab.shape}"
    keep = np.ones(python.shape, dtype=bool) if mask is None else mask
    both = keep & ~np.isnan(python) & ~np.isnan(matlab)
    diff = np.abs(python - matlab)[both]
    return {"n": int(keep.sum()), "n_compared": int(both.sum()),
            "nan_pattern_equal": nan_pattern_equal(python[keep], matlab[keep]),
            "max": float(diff.max()) if diff.size else 0.0,
            "rms": float(np.sqrt(np.mean(diff ** 2))) if diff.size else 0.0}
