"""
Node counts chosen for each call from an error target ("auto").

Inputs and outputs
------------------
``choose_nodes(plan, field, *, start=None, extent_sigma=None, time="nearest",
tolerance=DEFAULT_TOLERANCE, memory_budget=DEFAULT_MEMORY_BUDGET,
batch_points=None, subsample=None)`` -> ``(nodes, report)``. ``nodes``: the
three counts (along, across, vertical) to use for this plan and field.
``report``: a dict with ``start``, ``nodes``, ``extent_sigma``, ``tolerance``
(rms, largest; K), ``estimated_error`` (rms and largest, K, of the chosen
counts on the subsample), ``rounds`` (one entry per round: counts, per-axis
and combined estimates), ``subsample`` (measurements checked),
``check_route`` and ``converged`` (False, with a warning, if an axis reached
``MAX_NODES`` or a refined check did not fit in ``memory_budget``; the last
counts that could be checked are used). ``start``: the counts to begin from (default the
plan's ``nodes`` attribute from the characterisation's ``[sampling]`` table,
else ``DEFAULT_NODES``). ``tolerance`` = (rms, largest) in K, default (0.01,
0.1). ``subsample``: number of measurements to check (default 2 % of the
plan's valid measurements, at least 300 and at most 2000, whole profiles).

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
accepted; otherwise every axis whose own estimate
exceeds half the tolerance is refined (or, if none does, the axis with the
largest estimate), and the round is repeated. Counts are never reduced below
``start``. The check uses the factored route on a ``GriddedField`` (the same
discrete sum as the direct route, cheaper), else the direct route, so every
route gets the same counts.

Assumptions: the subsample (every k-th profile) is representative of the
plan; the estimate holds once the counts are in the asymptotic range (a count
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
"""

import warnings

import numpy as np

from atmosgw.sample.budget import DEFAULT_MEMORY_BUDGET, MemoryBudgetError
from atmosgw.sample.plan import PLAN_DIMS, sampling_settings

DEFAULT_TOLERANCE = (0.01, 0.1)  # K: rms, largest
MAX_NODES = 513
FULL = 1.0 - 1e-6  # valid_weight_fraction of a fully supported blob
_AXES = ("along", "across", "vertical")


def choose_nodes(plan, field, *, start=None, extent_sigma=None, time="nearest",
                 tolerance=DEFAULT_TOLERANCE, memory_budget=DEFAULT_MEMORY_BUDGET,
                 batch_points=None, subsample=None):
    """Node counts for ``plan`` on ``field`` within ``tolerance`` (see the module
    docstring): ``(nodes, report)``."""
    from atmosgw.sample.engine import _run  # here: engine imports this module
    from atmosgw.sample.fields.gridded import GriddedField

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

    nodes = start
    rounds = []
    converged = True
    while True:
        try:
            base = sample(nodes)
            per_axis = {}
            for i, axis in enumerate(_AXES):
                per_axis[axis] = _estimate(base, sample(_refine(nodes, [i])))
            combined = _estimate(base, sample(_refine(nodes, [0, 1, 2])))
        except MemoryBudgetError as error:
            if not rounds:
                raise
            converged = False
            warnings.warn(f"choose_nodes: the refined check of {nodes} does not fit "
                          f"in memory_budget ({error}); using the counts of the "
                          f"previous round, {tuple(rounds[-1]['nodes'])}.",
                          stacklevel=2)
            nodes = tuple(rounds[-1]["nodes"])
            break
        rounds.append({"nodes": list(nodes), "per_axis": per_axis,
                       "combined": combined})
        if combined["rms"] <= tol_rms and combined["max"] <= tol_max:
            break
        over = [i for i, axis in enumerate(_AXES)
                if per_axis[axis]["rms"] > tol_rms / 2
                or per_axis[axis]["max"] > tol_max / 2]
        if not over:  # the axes interact: refine the worst one
            over = [int(np.argmax([per_axis[a]["rms"] / tol_rms
                                   + per_axis[a]["max"] / tol_max for a in _AXES]))]
        over = [i for i in over if nodes[i] < MAX_NODES]
        if not over:
            converged = False
            warnings.warn(f"choose_nodes: the counts reached {MAX_NODES} on the axes "
                          f"that need refining and the estimated error "
                          f"({combined['rms']:.3g} K rms, {combined['max']:.3g} K "
                          f"largest) is still above the tolerance; using {nodes}.",
                          stacklevel=2)
            break
        nodes = tuple(min(n, MAX_NODES) for n in _refine(nodes, over))
    report = {"start": list(start), "nodes": list(nodes),
              "extent_sigma": extent_sigma, "tolerance": [tol_rms, tol_max],
              "estimated_error": rounds[-1]["combined"], "rounds": rounds,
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
    ``tolerance``, ``estimated_error`` (rms, largest), ``subsample``,
    ``measurements_used`` (fully supported; 0 means the estimate had nothing to
    go on and the start counts were kept), ``partial_left_out``, ``rounds``
    (number) and ``converged``."""
    return {"start": report["start"], "tolerance": report["tolerance"],
            "estimated_error": [report["estimated_error"]["rms"],
                                report["estimated_error"]["max"]],
            "subsample": report["subsample"],
            "measurements_used": report["estimated_error"]["n"],
            "partial_left_out": report["estimated_error"]["partial"],
            "rounds": len(report["rounds"]),
            "converged": report["converged"]}


# supporting functions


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
    """Every k-th profile of the plan: about ``subsample`` valid measurements
    (default 2 % of them, at least 300 and at most 2000)."""
    valid = np.asarray(plan["valid"].transpose(*PLAN_DIMS).values)
    total = int(valid.sum())
    if subsample is None:
        subsample = int(np.clip(0.02 * total, 300, 2000))
    n_profiles = valid.shape[0]
    step = max(1, int(round(total / max(int(subsample), 1))) if total else 1)
    step = min(step, n_profiles) if n_profiles else 1
    sub = plan.isel(profile=slice(None, None, step))
    return sub, int(np.asarray(sub["valid"].values).sum())
