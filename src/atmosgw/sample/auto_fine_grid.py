"""
Node counts chosen for each call from an error target ("auto").

Inputs and outputs
------------------
``choose_fine_grid(plan, field, *, start=None, extent_sigma=None, time="nearest",
tolerance=DEFAULT_TOLERANCE, memory_budget=DEFAULT_MEMORY_BUDGET,
batch_points=None, subsample=None, coarsen_margin=0.5)`` -> ``(nodes,
report)``. ``fine_grid``: the three counts (along, across, vertical) to use for
this plan and field. ``report``: a dict with ``start``, ``fine_grid``,
``verified_fine_grid`` (before any reduction), ``coarsen_margin``, ``coarsened``
(the reduction tests), ``confirmation`` (the out-of-sample check of reduced
counts: subsample size, difference, partly supported difference, accepted),
``extent_sigma``, ``tolerance``
(rms, largest; K), ``estimated_error`` (rms and largest, K, of the chosen
counts on the subsample), ``rounds`` (one entry per round: counts, per-axis
and combined estimates), ``subsample`` (measurements checked),
``check_method`` and ``converged``. ``converged`` is False, with a warning,
when the counts could not be shown to meet the tolerance: an axis reached
``MAX_NODES``; a check did not fit in ``memory_budget`` (the counts of that
round are used: they fit, only their check does not; the previous round's
estimate is reported as an upper bound, none in the first round); or no
fully supported measurement was in the subsample, or fewer than ``MIN_USED``
(30) and fewer than the partly supported ones (a small plan whose few
measurements are all fully supported is checked whole and is not flagged).
``start``: the counts to begin from (default the plan's ``fine_grid`` attribute
from the characterisation's ``[sampling]`` table, else ``DEFAULT_FINE_GRID``).
``tolerance`` = (rms, largest) in K, default (0.01, 0.1). ``subsample``:
number of measurements to check (default 2 % of the plan's valid
measurements, at least 300 and at most 2000): whole profiles with valid
measurements, chosen at random with a fixed seed (``SEED``), so every call on
the same plan checks the same profiles.

``sample_direct``, ``sample_factored``, ``build_weights`` and ``sample_model``
call it when ``fine_grid`` is None or "auto" (the default), and use the counts it
returns; an explicit tuple is used as given.

Science
-------
The blob's nodes are evenly spaced, so refining an axis from n to 2n - 1
nodes keeps every node and adds the midpoints. The difference d between the
sampled values at n and at 2n - 1 estimates the error of n: if the error falls
as n^-p it is d / (1 - 2^-p), i.e. 4/3 d for p = 2 (kinks in the interpolated
model, the usual case) and 2 d for p = 1 (a blob cut by the model's top or
surface). The estimate used is 2 |d| (conservative for both). Each round
samples the subsample at the current counts, with each axis refined alone and
with all three refined. The estimate uses only measurements whose blob is
fully supported at both counts (every node has a value): a blob cut by
missing values, the surface or the model top converges only as n^-1 and its
value is set by the missing-data rule, so such measurements would drive the
counts up without bound; they are counted (``partial``) but do not choose
the counts (a decision; see ``docs/validation.md``). If the estimate from the
all-axes refinement is within the tolerance (rms and largest), the counts are
accepted; otherwise every axis whose own estimate exceeds half the tolerance
is refined (or, if none does, the axis with the largest rms/tol_rms +
max/tol_max), and the round is repeated. An axis at ``MAX_NODES`` is neither
checked nor refined further.

Reduction (``coarsen_margin``, default 0.5, between 0 and 1; 0 or None turns
it off; only ``choose_fine_grid`` takes it, the sampling functions use the
default): once counts are verified within the tolerance, each axis in turn
(along, then across, then vertical: a greedy order, so the first axis takes
most of the error budget) is reduced by bisection over odd counts, to no less
than a quarter of its verified count (``MAX_REDUCTION``) nor ``MIN_NODES``
(3). A trial count is accepted if its result differs from the VERIFIED result
on the same subsample by d with rms(d) + verified rms and max|d| + verified
largest both within ``coarsen_margin`` times the tolerance, using at least
90 % of the fully supported measurements the verified estimate used. By the
triangle inequality that bounds the error of the reduced counts on the
subsample without relying on the reduced counts converging regularly (a coarse
node spacing can beat against the model's grid, which can mislead a
refinement test at low counts). It does not remove sampling error: the search
tests several counts on the same profiles and stops where the bound just
passes, so the bound is biased low for the plan as a whole. The reduced counts
are therefore CONFIRMED once on a second, disjoint subsample of twice the size
(another seed): kept if their difference from the verified counts there,
plus the verified estimate, is within the full tolerance; otherwise the
verified counts are used (``confirmation`` in the report; none when the first
subsample was the whole plan). The count kept on an axis passes where the
next odd count below failed (or is the floor); with non-monotone convergence
a smaller one might pass too. The estimate reported for reduced counts is the
first subsample's bound.

The check uses the factored method on a ``GriddedField`` (the same
discrete sum as the direct method, cheaper), else the direct method, so every
method gets the same counts. Nadir plans (slanted blobs): the column method
(the direct method's sum, cheaper), on a subsample of whole footprints (all
their levels or channels) instead of whole profiles; the vertical count is
the number of nodes over ``altitude_range_km``, and refining it to 2n - 1
also keeps every node. A 2-D kernel that reaches above the model top (the
tables run to 80 km) is never fully supported, so a model below 80 km gives
no estimate for it (the start counts are kept, with a warning).

Assumptions: the subsample (randomly chosen profiles) is representative of
the plan, and its largest error may be below the plan's largest (the rms
estimate is the more reliable one); counts are not checked for measurements
whose blobs are partly off the model, which converge more slowly (with
reduction they may be sampled at counts down to a quarter of the verified
ones; their difference is recorded, unchecked, in ``confirmation``); the estimate
holds once the counts are in the asymptotic range (a count
that is far too small can give a small d by chance; the starting counts from
the stage 4 study are in that range for the models tested).

Origin
------
New code (stage 4, ``docs/validation.md``).

Validation
----------
``tests/test_fine_grid.py``; ERA5 and GEOS 3 km checks in ``docs/validation.md``.

Status
------
New and preliminary. AI-written (Claude); not yet reviewed line by line.

Usage
-----
>>> from atmosgw.sample import choose_fine_grid  # doctest: +SKIP
>>> nodes, report = choose_fine_grid(plan, field)  # doctest: +SKIP

Change log
----------
2026/12/03 [Claude] first version
2026/12/03 [Claude] reduction below the verified counts (coarsen_margin)
2026/12/03 [Claude] renamed after Wright and Hindley (2018) (fine_grid, x/y/z, ...)
2026/12/04 [Claude] nadir plans: the characterisation's counts (no automatic choice yet)
2026/12/05 [Claude] nadir plans: automatic choice (column method, whole footprints)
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
                 tolerance=DEFAULT_TOLERANCE, memory_budget=DEFAULT_MEMORY_BUDGET,
                 batch_points=None, subsample=None,
                 coarsen_margin=DEFAULT_COARSEN_MARGIN):
    """Node counts for ``plan`` on ``field`` within ``tolerance`` (see the module
    docstring): ``(nodes, report)``."""
    from atmosgw.sample.engine import _run  # here: engine imports this module
    from atmosgw.sample.fields.gridded import GriddedField
    from atmosgw.sample.plan import check_plan

    check_plan(plan)
    start, extent_sigma = sampling_settings(plan, start, extent_sigma)
    tol_rms, tol_max = (float(t) for t in tolerance)
    if not (tol_rms > 0 and tol_max > 0):
        raise ValueError(f"tolerance must be two positive numbers (rms, largest) in "
                         f"K, not {tolerance!r}.")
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
    """``(nodes, extent_sigma, report)``: ``fine_grid`` as given if it is a sequence,
    else chosen by ``choose_fine_grid`` (report None for given counts)."""
    automatic = fine_grid is None or (isinstance(fine_grid, str)
                                      and fine_grid == "auto")
    if automatic:
        chosen, report = choose_fine_grid(plan, field, extent_sigma=extent_sigma,
                                      time=time, tolerance=tolerance,
                                      memory_budget=memory_budget,
                                      batch_points=batch_points)
        return chosen, report["extent_sigma"], report
    if isinstance(fine_grid, str):
        raise ValueError(f"fine_grid is {fine_grid!r}; "
                         "give three odd counts, None or 'auto'.")
    fine_grid, extent_sigma = sampling_settings(plan, fine_grid, extent_sigma)
    return fine_grid, extent_sigma, None


def summary(report):
    """The short form of a ``choose_fine_grid`` report kept in outputs: ``start``,
    ``verified`` (the counts verified before any reduction), ``tolerance``,
    ``coarsen_margin``, ``estimated_error`` (rms, largest), ``subsample``,
    ``measurements_used`` (fully supported; 0 means the estimate had nothing to
    go on and the start counts were kept), ``partial_left_out``, ``rounds``
    (number), ``reduction_tests`` (number), ``reduction_confirmed`` (True,
    False: the verified counts were used, or None: no reduction or nothing to
    confirm on) and ``converged``."""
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
    """Reduce the verified counts axis by axis (along, across, vertical) by
    bisection over odd counts, down to the axis's floor (``_floor``: a quarter
    of the verified count, at least ``MIN_NODES``). A trial count is accepted
    if its result differs from the verified result (same subsample, fully
    supported measurements, at least ``KEEP_USED`` of those the verified
    estimate used) by d with rms(d) + verified rms <= ``limit_rms`` and
    max|d| + verified largest <= ``limit_max`` (the triangle inequality: the
    error of the reduced counts is at most d plus the error of the verified
    ones). The count kept on an axis passes where the next odd count below it
    failed (or is the floor); with non-monotone convergence a smaller count
    might also pass. The combination returned is always one that was tested.
    Returns ``(nodes, estimate, tests)``: the estimate is that bound."""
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
    """The lowest count an axis may be reduced to: odd, at least a quarter of
    the verified count ``n`` and at least ``MIN_NODES`` (keeps the counts in
    the range the stage 4 study examined)."""
    low = max(MIN_NODES, int(np.ceil(n / MAX_REDUCTION)))
    return min(low + (1 - low % 2), n)


def _difference(trial, base, partial=False):
    """|trial - base| (K), rms and largest, over measurements fully supported in
    both (no factor: ``base`` is the verified result, not an estimate); with
    ``partial``, over the others with a value in both instead (for
    information: their error is not checked)."""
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
    """Estimated error (K) of ``base``: 2 |base - refined|, rms and largest, over
    the measurements fully supported in both (a value, and every node with a
    value: ``valid_weight_fraction`` at least ``FULL``); ``n`` used and
    ``partial`` left out (blobs cut by missing values or the model's edge
    converge slowly and their value is set by the missing-data rule)."""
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
    """Whole profiles with valid measurements, chosen at random with a fixed
    ``seed`` (the same for every call, so every method gets the same counts;
    random rather than every k-th, which can fall in step with an orbit): about
    ``subsample`` valid measurements (default 2 % of them, at least 300 and at
    most 2000). ``exclude``: profile positions not to use; if nothing is left,
    the result is empty (0). Returns ``(subplan, valid measurements,
    positions)``. Swath plans (nadir): footprints instead of profiles, each
    with all its levels or channels; positions are flat (along x cross)
    indices, and the subplan holds the rows of the chosen footprints with
    ``valid`` cleared elsewhere."""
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
    """The subplan of profiles (limb) or footprints (swath: their rows, with
    pressure NaN, so not valid, at the footprints not chosen) at positions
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
