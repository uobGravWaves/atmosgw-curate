"""Blob node counts chosen for each call from an error target ("auto").

Used by ``sample_model`` and ``build_weights`` when ``fine_grid`` is None or
"auto" (an explicit tuple is used as given). Evidence: docs/validation.md.

Method: refining an axis from n to 2n - 1 nodes keeps every node; the
difference d estimates the error of n as 2 |d| (4/3 d for convergence as
n^-2, 2 d for n^-1). Only measurements whose blob is fully supported at both
counts are used: blobs cut by missing values, the surface or the model top
converge as n^-1 and would drive counts up without bound (counted as
``partial``). Each round refines all axes together and each alone; if the
combined estimate meets the tolerance the counts are accepted, else every
axis whose own estimate exceeds half the tolerance (or the worst one) is
refined. Verified counts are then reduced (``coarsen_margin``) and the
reduction confirmed on a second, disjoint subsample of twice the size.

The check uses the factored method on a ``GriddedField`` (else direct; the
column method for nadir plans, on whole footprints), so every method gets
the same counts. A 2-D kernel reaching above the model top (tables run to
80 km) is never fully supported: the start counts are kept, with a warning.

Assumptions: the subsample is representative (its largest error may be
below the plan's; the rms is more reliable); partly supported measurements
are unchecked; counts are in the asymptotic range (the start counts are, for
the models tested). The counts depend on the call's measurements (their
subsample), so a measurement's value can differ between requests within the
tolerance; a fixed ``fine_grid`` gives identical values whatever the request.
"""

import warnings

import numpy as np
import xarray as xr

from atmosgw.sample.budget import DEFAULT_MEMORY_BUDGET, MemoryBudgetError
from atmosgw.sample.plan import along_line_of_sight, plan_dims, sampling_settings

DEFAULT_TOLERANCE = (0.01, 0.1)  # K: rms, largest
MAX_NODES = 513
FULL = 1.0 - 1e-6  # valid_weight_fraction of a fully supported blob
MIN_USED = 30  # fully supported measurements needed for an estimate
MIN_NODES = 3  # floor of the reduction
MAX_REDUCTION = 4  # an axis is reduced to no less than a quarter of its count
KEEP_USED = 0.9  # a reduced count must keep 90 % of the measurements compared
DEFAULT_COARSEN_MARGIN = 0.5  # reduced counts must stay within half the tolerance
SEED = 20261203  # the subsample's profiles
_AXES = ("x", "y", "z")


def choose_fine_grid(plan, field, *, start=None, extent_sigma=None, time="nearest",
                 fine_grid_tolerance=DEFAULT_TOLERANCE,
                 memory_budget=DEFAULT_MEMORY_BUDGET,
                 batch_points=None, subsample=None,
                 coarsen_margin=DEFAULT_COARSEN_MARGIN):
    """Node counts (along, across, vertical) for ``plan`` on ``field`` within
    ``fine_grid_tolerance``.

    start : counts to begin from (default the plan's ``fine_grid`` attribute from
        the characterisation's ``[sampling]`` table, else ``DEFAULT_FINE_GRID``).
    extent_sigma, time, batch_points : as for sampling.
    fine_grid_tolerance : (rms, largest) in K, default (0.01, 0.1).
    memory_budget : bytes for a check.
    subsample : measurements to check (default 2 % of valid, 300 to 2000):
        whole profiles (nadir: footprints) chosen with the fixed seed ``SEED``,
        so every call on a plan checks the same ones.
    coarsen_margin : float in (0, 1], default 0.5 (0 or None: off). Each axis in
        turn (along, across, vertical: greedy) is reduced by bisection over odd
        counts, to no less than a quarter of the verified count (``MAX_REDUCTION``)
        nor ``MIN_NODES``; a trial is accepted if rms(d) + verified rms and
        max|d| + verified largest are within ``coarsen_margin`` x tolerance (d:
        difference from the verified result on the same subsample, triangle
        inequality). If the confirmation fails, the verified counts are used.

    Returns ``(fine_grid, report)``. ``report`` keys: ``start``, ``fine_grid``,
    ``verified_fine_grid``, ``coarsen_margin``, ``coarsened``,
    ``confirmation``, ``extent_sigma``, ``tolerance``, ``estimated_error`` (rms,
    largest; K), ``rounds``, ``subsample``, ``check_method``, ``converged``.
    ``converged`` is False, with a warning, if an axis reached ``MAX_NODES``, a
    check did not fit ``memory_budget`` (that round's counts are used; the
    previous estimate is an upper bound), or too few fully supported
    measurements (none, or fewer than ``MIN_USED`` and fewer than the partly
    supported).

    >>> nodes, report = choose_fine_grid(plan, field)  # doctest: +SKIP
    """
    from atmosgw.sample.engine import _run  # here: engine imports this module
    from atmosgw.sample.fields.gridded import GriddedField
    from atmosgw.sample.plan import check_plan

    check_plan(plan)
    start, extent_sigma = sampling_settings(plan, start, extent_sigma)
    tolerance = fine_grid_tolerance
    tol_rms, tol_max = (float(t) for t in tolerance)
    if not (tol_rms > 0 and tol_max > 0):
        raise ValueError(f"fine_grid_tolerance must be two positive numbers (rms, "
                         f"largest) in K, not {tolerance!r}.")
    if coarsen_margin is not None and not 0 <= float(coarsen_margin) <= 1:
        raise ValueError(f"coarsen_margin must be between 0 and 1, not "
                         f"{coarsen_margin!r}.")
    if along_line_of_sight(plan):  # (nadir: the same discrete sum as direct)
        method = "column"
    else:
        method = "factored" if isinstance(field, GriddedField) else "direct"
    sub, n_checked, chosen = _subsample(plan, subsample)

    def sample(fine_grid):
        out = _run(sub, field, method, fine_grid, extent_sigma, time, memory_budget,
                   batch_points)
        return out["temperature"], out["valid_weight_fraction"]

    def stop(message, estimate):
        warnings.warn(f"choose_fine_grid: {message}", stacklevel=4)
        return False, estimate

    fine_grid = start
    rounds = []
    converged, estimate = True, None
    while True:
        open_axes = [i for i in range(3) if fine_grid[i] < MAX_NODES]
        if not open_axes:  # nothing can be refined, so nothing can be checked
            last = rounds[-1]["combined"] if rounds else None
            converged, estimate = stop(
                f"every axis reached {MAX_NODES} with the estimated error still "
                f"above the tolerance; using {fine_grid}.", last)
            break
        try:
            base = sample(fine_grid)
            per_axis = {_AXES[i]: _estimate(base, sample(_refine(fine_grid, [i])))
                        for i in open_axes}
            combined = _estimate(base, sample(_refine(fine_grid, open_axes)))
        except MemoryBudgetError as error:
            # the counts of this round fit (they are at most the previous
            # round's all-axes check, or the start); only their check does not
            bound = rounds[-1]["combined"] if rounds else None
            converged, estimate = stop(
                f"the check of {fine_grid} does not fit in memory_budget ({error}); "
                f"using {fine_grid} unchecked"
                + (f" (the previous round's estimate, {bound['rms']:.3g} K rms, is "
                   "an upper bound)" if bound else ""), bound)
            break
        rounds.append({"fine_grid": list(fine_grid), "per_axis": per_axis,
                       "combined": combined})
        estimate = combined
        if combined["n"] == 0 or (combined["n"] < MIN_USED
                                  and combined["partial"] > combined["n"]):
            converged, estimate = stop(
                f"only {combined['n']} fully supported measurements in the "
                f"subsample ({combined['partial']} partly supported left out): "
                f"the error of {fine_grid} could not be estimated.", combined)
            break
        if combined["rms"] <= tol_rms and combined["max"] <= tol_max:
            break
        over = [i for i in open_axes
                if per_axis[_AXES[i]]["rms"] > tol_rms / 2
                or per_axis[_AXES[i]]["max"] > tol_max / 2]
        if not over and open_axes:  # the axes interact: refine the worst one
            score = [per_axis[_AXES[i]]["rms"] / tol_rms
                     + per_axis[_AXES[i]]["max"] / tol_max for i in open_axes]
            over = [open_axes[int(np.argmax(score))]]
        if not over:
            converged, estimate = stop(
                f"the counts reached {MAX_NODES} and the estimated error "
                f"({combined['rms']:.3g} K rms, {combined['max']:.3g} K largest) is "
                f"still above the tolerance; using {fine_grid}.", combined)
            break
        fine_grid = tuple(min(n, MAX_NODES) for n in _refine(fine_grid, over))
    if estimate is None:
        estimate = {"rms": float("nan"), "max": float("nan"), "n": 0, "partial": 0}
    verified, coarsened, confirmation = tuple(fine_grid), [], None
    if converged and coarsen_margin:
        verified_error = estimate
        fine_grid, estimate, coarsened = _coarsen(
            sample, base, verified, verified_error, coarsen_margin * tol_rms,
            coarsen_margin * tol_max)
        if tuple(fine_grid) != verified:
            # out of sample: the reduced counts against the verified ones on
            # other profiles (the search's own subsample favours what passed)
            sub2, n2, _ = _subsample(plan, 2 * n_checked, seed=SEED + 1,
                                     exclude=chosen)
            confirmation = {"subsample": n2}
            if n2:
                def sample2(counts):
                    out = _run(sub2, field, method, counts, extent_sigma, time,
                               memory_budget, batch_points)
                    return out["temperature"], out["valid_weight_fraction"]

                ref2 = sample2(verified)
                trial2 = sample2(tuple(fine_grid))
                diff = _difference(trial2, ref2)
                ok = (diff["n"] > 0
                      and diff["rms"] + verified_error["rms"] <= tol_rms
                      and diff["max"] + verified_error["max"] <= tol_max)
                confirmation.update(difference=diff, accepted=ok,
                                    partial_difference=_difference(
                                        trial2, ref2, partial=True))
                if not ok:
                    fine_grid, estimate = verified, verified_error
            else:  # the first subsample was the whole plan: nothing out of sample
                confirmation["accepted"] = None
    report = {"start": list(start), "fine_grid": list(fine_grid),
              "verified_fine_grid": list(verified), "extent_sigma": extent_sigma,
              "tolerance": [tol_rms, tol_max], "coarsen_margin": coarsen_margin,
              "estimated_error": estimate, "rounds": rounds, "coarsened": coarsened,
              "confirmation": confirmation, "subsample": n_checked,
              "check_method": method, "converged": converged}
    return tuple(fine_grid), report


def resolve_fine_grid(plan, field, fine_grid, extent_sigma, time, tolerance,
                      memory_budget, batch_points):
    """``(nodes, extent_sigma, report)``: ``fine_grid`` as given if a sequence, else
    chosen (report None for given counts)."""
    automatic = fine_grid is None or (isinstance(fine_grid, str)
                                      and fine_grid == "auto")
    if automatic:
        chosen, report = choose_fine_grid(plan, field, extent_sigma=extent_sigma,
                                      time=time, fine_grid_tolerance=tolerance,
                                      memory_budget=memory_budget,
                                      batch_points=batch_points)
        return chosen, report["extent_sigma"], report
    if isinstance(fine_grid, str):
        raise ValueError(f"fine_grid is {fine_grid!r}; "
                         "give three odd counts, None or 'auto'.")
    fine_grid, extent_sigma = sampling_settings(plan, fine_grid, extent_sigma)
    return fine_grid, extent_sigma, None


def summary(report):
    """Short form of a ``choose_fine_grid`` report kept in outputs.

    Keys: ``start``, ``verified``, ``tolerance``, ``coarsen_margin``,
    ``estimated_error``, ``subsample``, ``measurements_used`` (0: start counts
    kept), ``partial_left_out``, ``rounds``, ``reduction_tests``,
    ``reduction_confirmed`` (None: nothing to confirm), ``converged``.
    """
    return {"start": report["start"], "verified": report["verified_fine_grid"],
            "tolerance": report["tolerance"],
            "coarsen_margin": report["coarsen_margin"],
            "estimated_error": [report["estimated_error"]["rms"],
                                report["estimated_error"]["max"]],
            "subsample": report["subsample"],
            "measurements_used": report["estimated_error"]["n"],
            "partial_left_out": report["estimated_error"]["partial"],
            "rounds": len(report["rounds"]),
            "reduction_tests": len(report["coarsened"]),
            "reduction_confirmed": (None if report["confirmation"] is None
                                    else report["confirmation"].get("accepted")),
            "converged": report["converged"]}


# supporting functions


def _coarsen(sample, base, verified, verified_error, limit_rms, limit_max):
    """Reduce verified counts axis by axis by bisection (rules in choose_fine_grid);
    returns (nodes, bound, tests).

    The count kept passes where the next odd count below failed; with
    non-monotone convergence a smaller one might also pass.
    """
    tests = []
    best = {"rms": verified_error["rms"], "max": verified_error["max"],
            "n": verified_error["n"], "partial": verified_error["partial"]}
    if (verified_error["rms"] >= limit_rms or verified_error["max"] >= limit_max
            or verified_error["n"] == 0):
        return verified, best, tests
    need = KEEP_USED * verified_error["n"]

    def test(trial):
        diff = _difference(sample(tuple(trial)), base)
        bound = {"rms": diff["rms"] + verified_error["rms"],
                 "max": diff["max"] + verified_error["max"],
                 "n": diff["n"], "partial": diff["partial"]}
        ok = (diff["n"] >= need and bound["rms"] <= limit_rms
              and bound["max"] <= limit_max)
        tests.append({"fine_grid": list(trial), "difference": diff, "accepted": ok})
        return ok, bound

    current = list(verified)
    for axis in range(3):
        floor = _floor(verified[axis])
        low, high = floor, current[axis]  # high passes; low untested or failed
        low_tested = False
        while high - low > 2:
            middle = (low + high) // 2
            middle -= 1 - middle % 2  # odd
            middle = min(max(middle, low + 2), high - 2)
            trial = list(current)
            trial[axis] = middle
            ok, bound = test(trial)
            if ok:
                high, best, current = middle, bound, trial
            else:
                low, low_tested = middle, True
        if not low_tested and low < high:  # the floor itself, once
            trial = list(current)
            trial[axis] = low
            ok, bound = test(trial)
            if ok:
                best, current = bound, trial
    return tuple(current), best, tests


def _floor(n):
    """Lowest count an axis may be reduced to: odd, >= n/4 and >= MIN_NODES."""
    low = max(MIN_NODES, int(np.ceil(n / MAX_REDUCTION)))
    return min(low + (1 - low % 2), n)


def _difference(trial, base, partial=False):
    """|trial - base| rms and largest (K) over fully supported measurements; with
    partial, over the others."""
    (t0, v0), (t1, v1) = trial, base
    has = np.isfinite(t0) & np.isfinite(t1)
    full = has & (v0 >= FULL) & (v1 >= FULL)
    use = (has & ~full) if partial else full
    left = int((has & full).sum()) if partial else int((has & ~full).sum())
    if not use.any():
        return {"rms": float("inf") if not partial else 0.0,
                "max": float("inf") if not partial else 0.0, "n": 0,
                "partial": left}
    d = np.abs(t0[use] - t1[use])
    return {"rms": float(np.sqrt(np.mean(d * d))), "max": float(d.max()),
            "n": int(use.sum()), "partial": left}


def _refine(fine_grid, axes):
    """The counts with ``axes`` refined to 2n - 1 (for the check: not capped)."""
    return tuple(2 * n - 1 if i in axes else n for i, n in enumerate(fine_grid))


def _estimate(base, refined):
    """Estimated error (K) of base: 2 |base - refined|, rms and largest, over fully
    supported measurements; with n used and partial left out."""
    (t0, v0), (t1, v1) = base, refined
    has = np.isfinite(t0) & np.isfinite(t1)
    full = has & (v0 >= FULL) & (v1 >= FULL)
    partial = int((has & ~full).sum())
    if not full.any():
        return {"rms": 0.0, "max": 0.0, "n": 0, "partial": partial}
    d = 2.0 * np.abs(t0[full] - t1[full])
    return {"rms": float(np.sqrt(np.mean(d * d))), "max": float(d.max()),
            "n": int(full.sum()), "partial": partial}


def _subsample(plan, subsample, seed=SEED, exclude=None):
    """Random whole profiles (swath: footprints) with about ``subsample`` valid
    measurements; returns (subplan, valid, positions).

    Random, not every k-th (which can fall in step with an orbit). ``exclude``:
    positions not to use. Swath positions are flat (along x cross) indices.
    """
    dims = plan_dims(plan)
    valid = np.asarray(plan["valid"].transpose(*dims).values)
    swath = valid.ndim == 3
    per_profile = valid.sum(axis=2).reshape(-1) if swath else valid.sum(axis=1)
    usable = per_profile > 0
    if exclude is not None:
        usable[np.asarray(exclude, dtype=np.int64)] = False
    candidates = np.flatnonzero(usable)
    total = int(per_profile[candidates].sum())
    if subsample is None:
        subsample = int(np.clip(0.02 * total, 300, 2000))
    if total <= subsample or candidates.size <= 1:
        chosen = candidates
    else:
        mean = total / candidates.size
        count = int(np.clip(round(subsample / mean), 1, candidates.size))
        chosen = np.sort(np.random.default_rng(seed).choice(
            candidates, size=count, replace=False))
    if chosen.size == 0:
        if exclude is not None:
            return _take(plan, dims, valid, chosen), 0, chosen
        chosen = np.arange(min(1, per_profile.size))
    sub = _take(plan, dims, valid, chosen)
    return sub, int(np.asarray(sub["valid"].values).sum()), chosen


def _take(plan, dims, valid, chosen):
    """Subplan of the profiles or footprints (swath: others with pressure NaN) at
    ``chosen``."""
    if valid.ndim == 2:
        return plan.isel(profile=chosen)
    rows = np.unique(chosen // valid.shape[1])
    keep = np.zeros(valid.shape[:2], dtype=bool)
    keep.flat[chosen] = True
    sub = plan.isel({dims[0]: rows})
    mask = xr.DataArray(keep[rows][..., None] & valid[rows].astype(bool), dims=dims)
    sub["pressure"] = sub["pressure"].where(mask)
    if "valid" in sub.variables:
        sub["valid"] = sub["valid"].copy(data=mask.transpose(*sub["valid"].dims)
                                         .values.astype(sub["valid"].dtype))
    return sub
