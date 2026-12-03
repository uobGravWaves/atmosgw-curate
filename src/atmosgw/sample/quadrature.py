"""
One-dimensional Gaussian quadrature rules for the blob.

Inputs and outputs
------------------
``gaussian_axis(sigma, n, extent_sigma=4.0)`` -> ``(offsets, weights)``: n
evenly spaced offsets (same units as sigma) symmetric about 0 spanning
+/- ``extent_sigma * sigma``, and weights proportional to the Gaussian
probability density at the offsets, normalised to sum to 1. ``n`` must be odd
(so that 0 is a node); n = 1 gives ``([0], [1])``.

``fine_grid_required(sigma, k_max, eps, extent_sigma=4.0)`` -> the smallest odd n
for which the discretisation error of the response to a wave of wavenumber
up to ``k_max`` is about ``eps`` (relative to the amplitude; at least 3).

``DEFAULT_FINE_GRID = (33, 9, 61)`` (nodes along, across and vertical) and
``DEFAULT_EXTENT_SIGMA = 4.0``: the fallback for a characterisation without a
``[sampling]`` table. The instrument files carry their own defaults, chosen by
the stage 4 sensitivity study (``docs/validation.md``): HIRDLS (49, 7, 31),
SABER (49, 9, 31), MLS (49, 5, 121), all at 4 sigma. These are the STARTING
counts of the automatic choice (``fine_grid``), which refines them for each
call until the estimated error is within the tolerance.

Science
-------
The weighted mean of a plane wave exp(i k x) over the nodes is, by the Poisson
summation formula, the sum over integers q of the transform of the weight
function at k + 2 pi q / h, where h is the spacing. The q = 0 term is the
exact Gaussian response exp(-(k sigma)^2 / 2); the nearest alias (q = -1) is
about exp(-(sigma (2 pi / h - k))^2 / 2). Requiring that alias to be below eps
gives sigma (2 pi / h - k) >= c with c = sqrt(2 ln(1 / eps)), i.e.

    h <= 2 pi / (k + c / sigma).

The truncation at +/- extent_sigma * sigma changes the response by up to about
the Gaussian tail mass 2 Q(extent_sigma): 6.3e-5 for 4 sigma, 3.8e-8 for 5.5
sigma. The nodes are not renormalised for that: the weights sum to 1 over the
nodes kept. UNVERIFIED against a reference; checked numerically in
``tests/test_templates.py`` and ``tests/test_engine_analytic.py``.

Origin
------
New code. The MATLAB ``gaussian_blob.m`` uses a fixed spacing instead.

Validation
----------
``tests/test_templates.py``.

Status
------
New and preliminary. AI-written (Claude); not yet reviewed line by line.

Usage
-----
>>> from atmosgw.sample.quadrature import gaussian_axis
>>> x, w = gaussian_axis(10.0, 5)
>>> x.tolist()
[-40.0, -20.0, 0.0, 20.0, 40.0]

Change log
----------
2026/12/02 [Claude] first version
2026/12/02 [Claude] DEFAULT_EXTENT_SIGMA; per-instrument defaults live in the files
2026/12/03 [Claude] renamed after Wright and Hindley (2018) (fine_grid, x/y/z, ...)
"""

import numpy as np

DEFAULT_FINE_GRID = (33, 9, 61)  # (along, across, vertical); fallback only
DEFAULT_EXTENT_SIGMA = 4.0


def gaussian_axis(sigma, n, extent_sigma=4.0):
    """Offsets and normalised Gaussian weights of one axis (see module docstring)."""
    n = _check_nodes(n)
    sigma = float(sigma)
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError(f"sigma must be positive and finite, not {sigma!r}.")
    if not extent_sigma > 0:
        raise ValueError(f"extent_sigma must be positive, not {extent_sigma!r}.")
    if n == 1:
        return np.zeros(1), np.ones(1)
    offsets = np.linspace(-extent_sigma * sigma, extent_sigma * sigma, n)
    offsets[n // 2] = 0.0  # exactly symmetric
    weights = np.exp(-0.5 * (offsets / sigma) ** 2)
    return offsets, weights / weights.sum()


def fine_grid_required(sigma, k_max, eps, extent_sigma=4.0):
    """Smallest odd number of nodes for tolerance eps and wavenumber k_max."""
    if not 0 < eps < 1:
        raise ValueError("eps must be between 0 and 1.")
    if sigma <= 0 or k_max < 0:
        raise ValueError("sigma must be positive and k_max not negative.")
    c = np.sqrt(2.0 * np.log(1.0 / eps))
    h_max = 2.0 * np.pi / (abs(k_max) + c / sigma)
    span = 2.0 * extent_sigma * sigma
    n = int(np.ceil(span / h_max - 1e-9)) + 1
    if n % 2 == 0:
        n += 1
    return max(n, 3)


def _check_nodes(n):
    if int(n) != n or n < 1 or n % 2 == 0:
        raise ValueError(f"the number of nodes must be a positive odd integer, "
                         f"not {n!r}.")
    return int(n)
