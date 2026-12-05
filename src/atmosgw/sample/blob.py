"""
The blob (the weighting volume of one measurement): its fine grid of points,
their Gaussian weights, and where they lie on the sphere.

Inputs and outputs
------------------
``fwhm_to_sigma(fwhm)``: Gaussian standard deviation from full width at half
maximum (same units, same shape).

``gaussian_axis(sigma, n, extent_sigma=4.0)`` -> ``(offsets, weights)``: n
evenly spaced offsets (same units as sigma) symmetric about 0 spanning
+/- ``extent_sigma * sigma``, and weights proportional to the Gaussian
probability density at the offsets, normalised to sum to 1. ``n`` must be odd
(so that 0 is a point); n = 1 gives ``([0], [1])``.

``fine_grid_required(sigma, k_max, eps, extent_sigma=4.0)`` -> the smallest odd n
for which the discretisation error of the response to a wave of wavenumber
up to ``k_max`` is about ``eps`` (relative to the amplitude; at least 3).

``DEFAULT_FINE_GRID = (33, 9, 61)`` (points in x, y, z) and
``DEFAULT_EXTENT_SIGMA = 4.0``: the fallback for a characterisation without a
``[sampling]`` table. The instrument files carry their own defaults, chosen by
the stage 4 sensitivity study (``docs/sample/validation.md``): HIRDLS (49, 7, 31),
SABER (49, 9, 31), MLS (49, 5, 121), all at 4 sigma. These are the STARTING
counts of the automatic choice (``auto_fine_grid``), which refines them for
each call until the estimated error is within the tolerance.

``make_template(sigma_x, sigma_y, sigma_z, fine_grid, extent_sigma)``
-> ``BlobTemplate``, a named tuple holding the widths, the counts and, for
each axis separately, 1-D offsets (km) and normalised 1-D weights: ``x``, ``wx``
(along), ``y``, ``wy`` (across), ``z``, ``wz`` (vertical). The axes are kept
separate because the product structure is what later methods exploit. Methods:

- ``weights()``: the full product, shape (nx, ny, nz), summing to 1 (no pruning);
- ``horizontal_weights()``: shape (nx * ny,), index ``ix * ny + iy``;
- ``weights_2d()``: shape (nx * ny, nz).

``group_by_template(sigmas, decimals=9)`` -> ``(unique_sigmas, inverse)``:
``sigmas`` is (n, 3) (x, y, z, km); widths are rounded to ``decimals`` places
(1e-9 km by default) to form keys, so measurements whose widths agree to that
tolerance share one template; ``unique_sigmas[inverse]`` are the (rounded)
widths used.

``offsets_to_east_north(x_km, y_km, azimuth)``: blob-frame offsets in km to
local (east, north) offsets in km; arguments broadcast together.

``place_nodes(lat0, lon0, azimuth, x_km, y_km)``: ``(latitude, longitude)`` in
degrees of the points at blob-frame offsets (x_km, y_km) from the position
(lat0, lon0); arguments broadcast together, longitude in [-180, 180].

Science
-------
Weights: the product of three normalised 1-D Gaussian weights, so they sum to
1 over the full Cartesian product (the fine grid of Wright and Hindley 2018,
Sect. A3.1, given here by counts rather than spacings). FWHM = 2 sqrt(2 ln 2)
sigma = 2.3548 sigma.

Counts: the weighted mean of a plane wave exp(i k x) over the points is, by the
Poisson summation formula, the sum over integers q of the transform of the
weight function at k + 2 pi q / h, where h is the spacing. The q = 0 term is
the exact Gaussian response exp(-(k sigma)^2 / 2); the nearest alias (q = -1)
is about exp(-(sigma (2 pi / h - k))^2 / 2). Requiring that alias to be below
eps gives sigma (2 pi / h - k) >= c with c = sqrt(2 ln(1 / eps)), i.e.

    h <= 2 pi / (k + c / sigma).

The truncation at +/- extent_sigma * sigma changes the response by up to about
the Gaussian tail mass 2 Q(extent_sigma): 6.3e-5 for 4 sigma, 3.8e-8 for 5.5
sigma. The points are not renormalised for that: the weights sum to 1 over the
points kept. UNVERIFIED against a reference; checked numerically in
``tests/sample/test_blob.py`` and ``tests/sample/test_engine_analytic.py``.

Blob frame (fixed convention): x along the horizontal line of sight, y across
it, z vertical. ``azimuth`` A (the horizontal viewing angle alpha) is the
bearing of +x in degrees clockwise from north; +y is to the LEFT of +x. Hence

    east  = x sin(A) - y cos(A)
    north = x cos(A) + y sin(A)

(for A = 0, +x is north and +y is west). This is the MATLAB rotation
``R = [cosd(90-A) -sind(90-A); sind(90-A) cosd(90-A)]`` applied to ``[X; Y]``.
A point at (east, north) is placed by great circle from the measurement
position: distance ``hypot(east, north)`` (spherical Earth of radius 6371 km,
``atmosgw.curate.geodesy``) and bearing ``atan2(east, north)``. A point at zero
distance is the measurement position itself.

Origin
------
New code for the weights and counts (the MATLAB ``gaussian_blob.m``,
Model-Sampling commit 9e2c32b, uses a fixed spacing instead). The placement
follows the rotation and the ``distdim``/``reckon`` step of ``innercore`` in
``sampling_core_v3.m``, rewritten.

Validation
----------
``tests/sample/test_blob.py``: weights and counts; a point at +x lies at bearing A
from the centre and a point at +y at bearing A - 90, for several A; zero
offset; MATLAB matrix.

Status
------
New and preliminary. AI-written (Claude); not yet reviewed line by line.

Usage
-----
>>> from atmosgw.sample.blob import gaussian_axis, make_template, place_nodes
>>> x, w = gaussian_axis(10.0, 5)
>>> x.tolist()
[-40.0, -20.0, 0.0, 20.0, 40.0]
>>> t = make_template(60.0, 8.0, 0.4, fine_grid=(5, 3, 3))
>>> round(float(t.weights().sum()), 12)
1.0
>>> lat, lon = place_nodes(0.0, 0.0, 90.0, 111.19, 0.0)  # 1 degree east
>>> round(float(lon), 3)
1.0

Change log
----------
2026/12/02 [Claude] first versions (geometry.py, quadrature.py, templates.py)
2026/12/02 [Claude] DEFAULT_EXTENT_SIGMA; per-instrument defaults live in the files
2026/12/03 [Claude] renamed after Wright and Hindley (2018) (fine_grid, x/y/z, ...)
2026/12/03 [Claude] the three modules merged into blob.py
"""

from typing import NamedTuple

import numpy as np

from atmosgw.curate.geodesy import km2deg, reckon

FWHM_PER_SIGMA = 2.0 * np.sqrt(2.0 * np.log(2.0))
DEFAULT_FINE_GRID = (33, 9, 61)  # (x, y, z); fallback only
DEFAULT_EXTENT_SIGMA = 4.0


class BlobTemplate(NamedTuple):
    sigma_x: float
    sigma_y: float
    sigma_z: float
    fine_grid: tuple
    extent_sigma: float
    x: np.ndarray
    wx: np.ndarray
    y: np.ndarray
    wy: np.ndarray
    z: np.ndarray
    wz: np.ndarray

    def weights(self):
        """Product weights, shape (nx, ny, nz)."""
        return self.wx[:, None, None] * self.wy[None, :, None] * self.wz[None, None, :]

    def horizontal_weights(self):
        """Horizontal product weights, shape (nx * ny,), index ix * ny + iy."""
        return (self.wx[:, None] * self.wy[None, :]).reshape(-1)

    def weights_2d(self):
        """Weights as (nx * ny, nz)."""
        return self.horizontal_weights()[:, None] * self.wz[None, :]


def fwhm_to_sigma(fwhm):
    """Gaussian sigma from FWHM (same units)."""
    return np.asarray(fwhm, dtype=np.float64) / FWHM_PER_SIGMA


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


def make_template(sigma_x, sigma_y, sigma_z,
                  fine_grid=DEFAULT_FINE_GRID, extent_sigma=4.0):
    """The template of one set of widths (km); see the module docstring."""
    fine_grid = tuple(int(n) for n in fine_grid)
    if len(fine_grid) != 3:
        raise ValueError("fine_grid must be (x, y, z) counts.")
    x, wx = gaussian_axis(sigma_x, fine_grid[0], extent_sigma)
    y, wy = gaussian_axis(sigma_y, fine_grid[1], extent_sigma)
    z, wz = gaussian_axis(sigma_z, fine_grid[2], extent_sigma)
    return BlobTemplate(float(sigma_x), float(sigma_y),
                        float(sigma_z), fine_grid, float(extent_sigma),
                        x, wx, y, wy, z, wz)


def group_by_template(sigmas, decimals=9):
    """Unique (rounded) width triples and the index of each row's triple."""
    sigmas = np.asarray(sigmas, dtype=np.float64)
    if sigmas.ndim != 2 or sigmas.shape[1] != 3:
        raise ValueError("sigmas must have shape (n, 3).")
    unique, inverse = np.unique(np.round(sigmas, decimals), axis=0,
                                return_inverse=True)
    return unique, inverse.reshape(-1)


def offsets_to_east_north(x_km, y_km, azimuth):
    """Blob-frame offsets (km) to local (east, north) offsets (km)."""
    a = np.deg2rad(np.asarray(azimuth, dtype=np.float64))
    x = np.asarray(x_km, dtype=np.float64)
    y = np.asarray(y_km, dtype=np.float64)
    east = x * np.sin(a) - y * np.cos(a)
    north = x * np.cos(a) + y * np.sin(a)
    return east, north


def place_nodes(lat0, lon0, azimuth, x_km, y_km):
    """Latitude and longitude (degrees) of nodes at blob-frame offsets."""
    east, north = offsets_to_east_north(x_km, y_km, azimuth)
    distance_km = np.hypot(east, north)
    bearing = np.rad2deg(np.arctan2(east, north))
    return reckon(lat0, lon0, km2deg(distance_km), bearing)


def _check_nodes(n):
    if int(n) != n or n < 1 or n % 2 == 0:
        raise ValueError(f"the number of nodes must be a positive odd integer, "
                         f"not {n!r}.")
    return int(n)
