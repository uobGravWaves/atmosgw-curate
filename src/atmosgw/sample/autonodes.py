"""
Node counts chosen for each call from an error target ("auto").

Inputs and outputs
------------------
``choose_nodes(plan, field, *, start=None, extent_sigma=None, time="nearest",
tolerance=DEFAULT_TOLERANCE, memory_budget=DEFAULT_MEMORY_BUDGET,
batch_points=None, subsample=None, coarsen_margin=0.5)`` -> ``(nodes,
report)``. ``nodes``: the three counts (along, across, vertical) to use for
this plan and field. ``report``: a dict with ``start``, ``nodes``,
``verified_nodes`` (before any reduction), ``coarsen_margin``, ``coarsened``
(the reduction tests), ``extent_sigma``, ``tolerance``
(rms, largest; K), ``estimated_error`` (rms and largest, K, of the chosen
counts on the subsample), ``rounds`` (one entry per round: counts, per-axis
and combined estimates), ``subsample`` (measurements checked),
``check_route`` and ``converged``. ``converged`` is False, with a warning,
when the counts could not be shown to meet the tolerance: an axis reached
``MAX_NODES``; a check did not fit in ``memory_budget`` (the counts of that
round are used: they fit, only their check does not; the previous round's
estimate is reported as an upper bound, none in the first round); or no
fully supported measurement was in the subsample, or fewer than ``MIN_USED``
(30) and fewer than the partly supported ones (a small plan whose few
measurements are all fully supported is checked whole and is not flagged).
``start``: the counts to begin from (default the plan's ``nodes`` attribute
from the characterisation's ``[sampling]`` table, else ``DEFAULT_NODES``).
``tolerance`` = (rms, largest) in K, default (0.01, 0.1). ``subsample``:
number of measurements to check (default 2 % of the plan's valid
measurements, at least 300 and at most 2000): whole profiles with valid
measurements, chosen at random with a fixed seed (``SEED``), so every call on
the same plan checks the same profiles.

``sample_direct``, ``sample_factored``, ``build_weights`` and ``sample_model``
call it when ``nodes`` is None or "auto" (the default), and use the counts it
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

Reduction (``coarsen_margin``, default 0.5; 0 or None turns it off): once
counts are verified within the tolerance, each axis in turn (along, across,
vertical) is reduced to the smallest odd count, down to ``MIN_NODES`` (3),
found by bisection, whose result differs from the VERIFIED result on the same
subsample by d with rms(d) + verified rms and max|d| + verified largest both
within ``coarsen_margin`` times the tolerance. By the triangle inequality
that bounds the error of the reduced counts, and it does not rely on the
reduced counts converging regularly (a coarse node spacing can beat against
the model's grid, so a refinement test at low counts can mislead; a direct
comparison with verified counts cannot). The margin leaves room for what the
subsample does not see. Every count kept was tested directly. The estimate
reported for reduced counts is that bound.

The check uses the factored route on a ``GriddedField`` (the same
discrete sum as the direct route, cheaper), else the direct route, so every
route gets the same counts.

Assumptions: the subsample (randomly chosen profiles) is representative of
the plan, and its largest error may be below the plan's largest (the rms
estimate is the reliable one); counts are not checked for measurements whose
blobs are partly off the model, which converge more slowly; the estimate
holds once the counts are in the asymptotic range (a count
that is far too small can give a small d by chance; the starting counts from
the stage 4 study are in that range for the models tested).

Origin
------
New code (stage 4, ``docs/validation.md``).

Validation
----------
``tests/test_autonodes.py``; ERA5 and GEOS 3 km checks in ``docs/validation.md``.

Status
------
New and preliminary. AI-written (Claude); not yet reviewed line by line.

Usage
-----
>>> from atmosgw.sample import choose_nodes  # doctest: +SKIP
>>> nodes, report = choose_nodes(plan, field)  # doctest: +SKIP

Change log
----------
2026/12/03 [Claude] first version
2026/12/03 [Claude] reduction below the verified counts (coarsen_margin)
"""

import warnings

import numpy as np

from atmosgw.sample.budget import DEFAULT_MEMORY_BUDGET, MemoryBudgetError
from atmosgw.sample.plan import PLAN_DIMS, sampling_settings

DEFAULT_TOLERANCE = (0.01, 0.1)  # K: rms, largest
MAX_NODES = 513
FULL = 1.0 - 1e-6  # valid_weight_fraction of a fully supported blob
MIN_USED = 30  # fully supported measurements needed for an estimate
MIN_NODES = 3  # floor of the reduction
DEFAULT_COARSEN_MARGIN = 0.5  # reduced counts must stay within half the tolerance
SEED = 20261203  # the subsample's profiles
_AXES = ("along", "across", "vertical")


def choose_nodes(plan, field, *, start=None, extent_sigma=None, time="nearest",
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
    route = "factored" if isinstance(field, GriddedField) else "direct"
    sub, n_checked = _subsample(plan, subsample)

    def sample(nodes):
        out = _run(sub, field, route, nodes, extent_sigma, time, memory_budget,
                   batch_points)
        return out["temperature"], out["valid_weight_fraction"]

    def stop(message, estimate):
        warnings.warn(f"choose_nodes: {message}", stacklevel=4)
        return False, estimate

    nodes = start
    rounds = []
    converged, estimate = True, None
    while True:
        open_axes = [i for i in range(3) if nodes[i] < MAX_NODES]
        if not open_axes:  # nothing can be refined, so nothing can be checked
            last = rounds[-1]["combined"] if rounds else None
            converged, estimate = stop(
                f"every axis reached {MAX_NODES} with the estimated error still "
                f"above the tolerance; using {nodes}.", last)
            break
        try:
            base = sample(nodes)
            per_axis = {_AXES[i]: _estimate(base, sample(_refine(nodes, [i])))
                        for i in open_axes}
            combined = _estimate(base, sample(_refine(nodes, open_axes)))
        except MemoryBudgetError as error:
            # the counts of this round fit (they are at most the previous
            # round's all-axes check, or the start); only their check does not
            bound = rounds[-1]["combined"] if rounds else None
            converged, estimate = stop(
                f"the check of {nodes} does not fit in memory_budget ({error}); "
                f"using {nodes} unchecked"
                + (f" (the previous round's estimate, {bound['rms']:.3g} K rms, is "
                   "an upper bound)" if bound else ""), bound)
            break
        rounds.append({"nodes": list(nodes), "per_axis": per_axis,
                       "combined": combined})
        estimate = combined
        if combined["n"] == 0 or (combined["n"] < MIN_USED
                                  and combined["partial"] > combined["n"]):
            converged, estimate = stop(
                f"only {combined['n']} fully supported measurements in the "
                f"subsample ({combined['partial']} partly supported left out): "
                f"the error of {nodes} could not be estimated.", combined)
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
                f"still above the tolerance; using {nodes}.", combined)
            break
        nodes = tuple(min(n, MAX_NODES) for n in _refine(nodes, over))
    if estimate is None:
        estimate = {"rms": float("nan"), "max": float("nan"), "n": 0, "partial": 0}
    verified, coarsened = tuple(nodes), []
    if converged and coarsen_margin:
        nodes, estimate, coarsened = _coarsen(
            sample, base, verified, estimate, coarsen_margin * tol_rms,
            coarsen_margin * tol_max)
    report = {"start": list(start), "nodes": list(nodes),
              "verified_nodes": list(verified), "extent_sigma": extent_sigma,
              "tolerance": [tol_rms, tol_max], "coarsen_margin": coarsen_margin,
              "estimated_error": estimate, "rounds": rounds, "coarsened": coarsened,
              "subsample": n_checked, "check_route": route, "converged": converged}
    return tuple(nodes), report


def resolve_nodes(plan, field, nodes, extent_sigma, time, tolerance, memory_budget,
                  batch_points):
    """``(nodes, extent_sigma, report)``: ``nodes`` as given if it is a sequence,
    else chosen by ``choose_nodes`` (report None for given counts)."""
    if nodes is None or (isinstance(nodes, str) and nodes == "auto"):
        chosen, report = choose_nodes(plan, field, extent_sigma=extent_sigma,
                                      time=time, tolerance=tolerance,
                                      memory_budget=memory_budget,
                                      batch_points=batch_points)
        return chosen, report["extent_sigma"], report
    if isinstance(nodes, str):
        raise ValueError(f"nodes is {nodes!r}; give three odd counts, None or 'auto'.")
    nodes, extent_sigma = sampling_settings(plan, nodes, extent_sigma)
    return nodes, extent_sigma, None


def summary(report):
    """The short form of a ``choose_nodes`` report kept in outputs: ``start``,
    ``verified`` (the counts verified before any reduction), ``tolerance``,
    ``coarsen_margin``, ``estimated_error`` (rms, largest), ``subsample``,
    ``measurements_used`` (fully supported; 0 means the estimate had nothing to
    go on and the start counts were kept), ``partial_left_out``, ``rounds``
    (number) and ``converged``."""
    return {"start": report["start"], "verified": report["verified_nodes"],
            "tolerance": report["tolerance"],
            "coarsen_margin": report["coarsen_margin"],
            "estimated_error": [report["estimated_error"]["rms"],
                                report["estimated_error"]["max"]],
            "subsample": report["subsample"],
            "measurements_used": report["estimated_error"]["n"],
            "partial_left_out": report["estimated_error"]["partial"],
            "rounds": len(report["rounds"]),
            "converged": report["converged"]}


# supporting functions


def _coarsen(sample, base, verified, verified_error, limit_rms, limit_max):
    """Reduce the verified counts axis by axis (along, across, vertical): for
    each axis the smallest odd count, down to ``MIN_NODES``, found by bisection,
    whose result differs from the verified result (on the same subsample, fully
    supported measurements) by d with rms(d) + verified rms <= ``limit_rms`` and
    max|d| + verified largest <= ``limit_max`` (the triangle inequality: the
    error of the reduced counts is at most d plus the error of the verified
    ones). Every count returned was tested directly against the verified
    result. Returns ``(nodes, estimate, tests)``: the estimate is that bound."""
    tests = []
    best = {"rms": verified_error["rms"], "max": verified_error["max"],
            "n": verified_error["n"], "partial": verified_error["partial"]}
    if (verified_error["rms"] >= limit_rms or verified_error["max"] >= limit_max
            or verified_error["n"] == 0):
        return verified, best, tests
    current = list(verified)
    for axis in range(3):
        low, high = MIN_NODES, current[axis]  # high passes (it is the current count)
        floor_tested = False
        while high - low > 2:
            middle = (low + high) // 2
            middle -= 1 - middle % 2  # odd
            middle = min(max(middle, low), high - 2)
            trial = list(current)
            trial[axis] = middle
            diff = _difference(sample(tuple(trial)), base)
            bound = {"rms": diff["rms"] + verified_error["rms"],
                     "max": diff["max"] + verified_error["max"],
                     "n": diff["n"], "partial": diff["partial"]}
            ok = (diff["n"] > 0 and bound["rms"] <= limit_rms
                  and bound["max"] <= limit_max)
            tests.append({"nodes": trial, "difference": diff, "accepted": ok})
            floor_tested |= middle == MIN_NODES
            if ok:
                high, best = middle, bound
                current = trial
            else:
                low = middle
        if low == MIN_NODES and high > MIN_NODES and not floor_tested:  # the floor
            trial = list(current)
            trial[axis] = MIN_NODES
            diff = _difference(sample(tuple(trial)), base)
            bound = {"rms": diff["rms"] + verified_error["rms"],
                     "max": diff["max"] + verified_error["max"],
                     "n": diff["n"], "partial": diff["partial"]}
            ok = (diff["n"] > 0 and bound["rms"] <= limit_rms
                  and bound["max"] <= limit_max)
            tests.append({"nodes": trial, "difference": diff, "accepted": ok})
            if ok:
                best, current = bound, trial
    return tuple(current), best, tests


def _difference(trial, base):
    """|trial - base| (K), rms and largest, over measurements fully supported in
    both (no factor: ``base`` is the verified result, not an estimate)."""
    (t0, v0), (t1, v1) = trial, base
    has = np.isfinite(t0) & np.isfinite(t1)
    full = has & (v0 >= FULL) & (v1 >= FULL)
    partial = int((has & ~full).sum())
    if not full.any():
        return {"rms": float("inf"), "max": float("inf"), "n": 0, "partial": partial}
    d = np.abs(t0[full] - t1[full])
    return {"rms": float(np.sqrt(np.mean(d * d))), "max": float(d.max()),
            "n": int(full.sum()), "partial": partial}


def _refine(nodes, axes):
    """The counts with ``axes`` refined to 2n - 1 (for the check: not capped)."""
    return tuple(2 * n - 1 if i in axes else n for i, n in enumerate(nodes))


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


def _subsample(plan, subsample):
    """Whole profiles with valid measurements, chosen at random with a fixed
    seed (the same for every call, so every route gets the same counts; random
    rather than every k-th, which can fall in step with an orbit): about
    ``subsample`` valid measurements (default 2 % of them, at least 300 and at
    most 2000)."""
    valid = np.asarray(plan["valid"].transpose(*PLAN_DIMS).values)
    per_profile = valid.sum(axis=1)
    candidates = np.flatnonzero(per_profile > 0)
    total = int(per_profile.sum())
    if subsample is None:
        subsample = int(np.clip(0.02 * total, 300, 2000))
    if total <= subsample or candidates.size <= 1:
        chosen = candidates
    else:
        mean = total / candidates.size
        count = int(np.clip(round(subsample / mean), 1, candidates.size))
        chosen = np.sort(np.random.default_rng(SEED).choice(
            candidates, size=count, replace=False))
    if chosen.size == 0:
        chosen = np.arange(min(1, valid.shape[0]))
    sub = plan.isel(profile=chosen)
    return sub, int(np.asarray(sub["valid"].values).sum())
