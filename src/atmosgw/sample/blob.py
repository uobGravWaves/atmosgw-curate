"""
The blob (the weighting volume of one measurement): its fine grid of nodes,
their Gaussian weights, and where they lie on the sphere.

Weights are the product of three normalised 1-D Gaussians on evenly spaced
nodes (counts, not spacings, as Wright and Hindley 2018, A3.1,
https://doi.org/10.5194/acp-18-13703-2018), summing to 1
over the nodes kept (no pruning, no renormalisation for the truncation)
[S-R2, S-R3]. Blob frame: x along the horizontal line of sight, y to its
left, z up; nodes placed by great circle on a 6371 km sphere [S-R4].
``DEFAULT_FINE_GRID`` (x, y, z) and ``DEFAULT_EXTENT_SIGMA`` are the fallback
for a characterisation without ``[sampling]``; they only start the automatic
choice (``auto_fine_grid``).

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
    """``(offsets, weights)``: n (odd) evenly spaced offsets spanning
    +-extent_sigma * sigma (units of sigma) and Gaussian weights summing to 1;
    n = 1 gives ([0], [1])."""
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
    """Smallest odd node count (at least 3) with alias error about eps
    (relative) for wavenumbers up to k_max [S-R2]."""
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
    """``BlobTemplate`` of one set of widths (km): counts and per-axis 1-D
    offsets (km) and weights ``x``, ``wx`` (along), ``y``, ``wy`` (across),
    ``z``, ``wz`` (vertical)."""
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
    """``(unique_sigmas, inverse)`` of (n, 3) widths (km) rounded to
    ``decimals`` places."""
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
    """Latitude and longitude ([-180, 180]) of nodes at blob-frame offsets (km)
    from (lat0, lon0); ``azimuth``: bearing of +x (degrees); broadcasts."""
    east, north = offsets_to_east_north(x_km, y_km, azimuth)
    distance_km = np.hypot(east, north)
    bearing = np.rad2deg(np.arctan2(east, north))
    return reckon(lat0, lon0, km2deg(distance_km), bearing)


def _check_nodes(n):
    if int(n) != n or n < 1 or n % 2 == 0:
        raise ValueError(f"the number of nodes must be a positive odd integer, "
                         f"not {n!r}.")
    return int(n)
