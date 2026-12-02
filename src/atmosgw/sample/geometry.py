"""
Blob geometry: widths, and where the nodes of a blob lie on the sphere.

Inputs and outputs
------------------
``fwhm_to_sigma(fwhm)``: Gaussian standard deviation from full width at half
maximum (same units, same shape).

``offsets_to_east_north(x_km, y_km, azimuth)``: blob-frame offsets in km to
local (east, north) offsets in km; arguments broadcast together.

``place_nodes(lat0, lon0, azimuth, x_km, y_km)``: ``(latitude, longitude)`` in
degrees of the nodes at blob-frame offsets (x_km, y_km) from the position
(lat0, lon0); arguments broadcast together, longitude in [-180, 180].

Science
-------
Blob frame (fixed convention): X along the horizontal line of sight, Y across
it, z vertical. ``azimuth`` A is the bearing of +X in degrees clockwise from
north; +Y is to the LEFT of +X. Hence

    east  = X sin(A) - Y cos(A)
    north = X cos(A) + Y sin(A)

(for A = 0, +X is north and +Y is west). This is the MATLAB rotation
``R = [cosd(90-A) -sind(90-A); sind(90-A) cosd(90-A)]`` applied to ``[X; Y]``.
A node at (east, north) is placed by great circle from the measurement
position: distance ``hypot(east, north)`` (spherical Earth of radius 6371 km,
``atmosgw.curate.geodesy``) and bearing ``atan2(east, north)``. A node at zero
distance is the measurement position itself.

FWHM = 2 sqrt(2 ln 2) sigma = 2.3548 sigma.

Origin
------
After the rotation and the ``distdim``/``reckon`` step of ``innercore`` in
``sampling_core_v3.m`` (Model-Sampling, commit 9e2c32b), rewritten.

Validation
----------
``tests/test_templates.py``: a node at +X lies at bearing A from the centre and
a node at +Y at bearing A - 90, for several A; zero offset; MATLAB matrix.

Status
------
New and preliminary. AI-written (Claude); not yet reviewed line by line.

Usage
-----
>>> from atmosgw.sample.geometry import place_nodes
>>> lat, lon = place_nodes(0.0, 0.0, 90.0, 111.19, 0.0)  # 1 degree east
>>> round(float(lon), 3)
1.0

Change log
----------
2026/12/02 [Claude] first version
"""

import numpy as np
from atmosgw.curate.geodesy import km2deg, reckon

FWHM_PER_SIGMA = 2.0 * np.sqrt(2.0 * np.log(2.0))


def fwhm_to_sigma(fwhm):
    """Gaussian sigma from FWHM (same units)."""
    return np.asarray(fwhm, dtype=np.float64) / FWHM_PER_SIGMA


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
