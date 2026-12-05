"""
Analytic model fields: plane waves on an optional background.

Used to test the sampler against exact answers, and to build gridded test
fields.

Inputs and outputs
------------------
``PlaneWave(amplitude, kx, ky, m, phase, lat0, lon0, z0)``: a frozen
dataclass. ``amplitude`` in K; ``kx``, ``ky`` (east, north) and ``m``
(vertical) in rad/km; ``phase`` in rad; ``(lat0, lon0)`` in degrees and
``z0`` in km the reference point. ``PlaneWave.perturbation(lon, lat, z)``
gives the temperature perturbation at longitude and latitude (degrees) and
altitude z (km).

``synthetic_field(waves, background=None, description=None)`` ->
``SyntheticField`` (a ``fields.base.Field``): the sum of the waves plus the
background, a constant (K) or a callable of altitude in km. It has no grid and
no time dependence: ``times`` is None and ``evaluate`` works directly. A point
whose pressure is outside the range of the standard atmosphere
(``atmosphere.pressure_to_height`` is NaN) has no value and is off the grid.

``gaussian_response(wave, sigma_x, sigma_y, sigma_z,
azimuth)`` -> float: the factor by which a Gaussian blob centred at the
wave's reference point reduces the amplitude (the response is real there).

``field_on_grid(field, longitude, latitude, pressure, times=None)`` ->
``GriddedField``: the field evaluated at the nodes of a regular grid (and
repeated at each of ``times`` if given).

Science
-------
Local Cartesian coordinates about the reference point: for a query point the
great-circle distance d and bearing b are computed from the reference point
(spherical Earth, radius 6371 km), east = d sin(b), north = d cos(b) (km),
z = ``pressure_to_height(p)`` (US Standard Atmosphere). Then

    T' = amplitude cos(kx east + ky north + m (z - z0) + phase).

The exact response of an infinite Gaussian blob centred at the reference point
is exp(-((k_along sigma_x)^2 + (k_across sigma_y)^2
+ (m sigma_z)^2) / 2) times the wave's value at the centre with the
phase unchanged (a Gaussian is even, so only the cosine part survives), with
k_along = kx sin(A) + ky cos(A) and k_across = -kx cos(A) + ky sin(A), where
A is the line-of-sight azimuth (k_along is the wavenumber component along +X
of the blob frame and k_across along +Y, which is to the left of +X).

Origin
------
New code.

Validation
----------
``tests/sample/test_engine_analytic.py``, ``tests/sample/test_gridded.py``.

Status
------
New and preliminary. AI-written (Claude); not yet reviewed line by line.

Usage
-----
>>> from atmosgw.sample.fields.analytic import PlaneWave, synthetic_field
>>> wave = PlaneWave(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
>>> v, on = synthetic_field([wave], background=250.0).evaluate(0.0, 0.0, 100.0)
>>> float(v)
251.0

Change log
----------
2026/12/02 [Claude] first version
2026/12/03 [Claude] renamed after Wright and Hindley (2018) (fine_grid, x/y/z, ...)
"""

from dataclasses import dataclass

import numpy as np

from atmosgw.curate.atmosphere import pressure_to_height
from atmosgw.curate.geodesy import azimuth, haversine
from atmosgw.sample.fields.base import Field
from atmosgw.sample.fields.gridded import GriddedField


@dataclass(frozen=True)
class PlaneWave:
    amplitude: float
    kx: float
    ky: float
    m: float
    phase: float
    lat0: float
    lon0: float
    z0: float

    def local_km(self, lon, lat):
        """(east, north) in km of points from the reference point."""
        d = haversine(self.lat0, self.lon0, lat, lon)
        b = np.deg2rad(azimuth(self.lat0, self.lon0, lat, lon))
        return d * np.sin(b), d * np.cos(b)

    def perturbation(self, lon, lat, z):
        east, north = self.local_km(lon, lat)
        arg = self.kx * east + self.ky * north + self.m * (z - self.z0) + self.phase
        return self.amplitude * np.cos(arg)


class SyntheticField(Field):
    """Plane waves plus a background; see the module docstring."""

    def __init__(self, waves, background=None, description=None):
        self.waves = tuple(waves)
        self.background = background
        self.times = None
        self.pressure_range = (0.0, np.inf)
        self.description = description or (
            f"analytic field of {len(self.waves)} plane wave(s)")

    def evaluate(self, lon, lat, pressure, time_index=None):
        lon, lat, p = np.broadcast_arrays(np.asarray(lon, dtype=np.float64),
                                          np.asarray(lat, dtype=np.float64),
                                          np.asarray(pressure, dtype=np.float64))
        with np.errstate(invalid="ignore"):
            z = pressure_to_height(np.where(p > 0, p, np.nan))
        z = np.asarray(z, dtype=np.float64)
        if self.background is None:
            value = np.zeros(z.shape)
        elif callable(self.background):
            value = np.asarray(self.background(z), dtype=np.float64) + 0.0 * z
        else:
            value = np.full(z.shape, float(self.background))
        for wave in self.waves:
            value = value + wave.perturbation(lon, lat, z)
        on = np.isfinite(z) & np.isfinite(lon) & np.isfinite(lat)
        return np.where(on, value, np.nan), on


def synthetic_field(waves, background=None, description=None):
    """A ``SyntheticField`` of the waves (an iterable) and a background."""
    return SyntheticField(waves, background, description)


def gaussian_response(wave, sigma_x, sigma_y, sigma_z, azimuth_deg):
    """Exact Gaussian response of the wave (see the module docstring)."""
    a = np.deg2rad(azimuth_deg)
    k_along = wave.kx * np.sin(a) + wave.ky * np.cos(a)
    k_across = -wave.kx * np.cos(a) + wave.ky * np.sin(a)
    return float(np.exp(-0.5 * ((k_along * sigma_x) ** 2
                                + (k_across * sigma_y) ** 2
                                + (wave.m * sigma_z) ** 2)))


def field_on_grid(field, longitude, latitude, pressure, times=None):
    """Evaluate a field on a regular grid and return it as a GriddedField."""
    lon = np.asarray(longitude, dtype=np.float64)
    lat = np.asarray(latitude, dtype=np.float64)
    pres = np.asarray(pressure, dtype=np.float64)
    values, _ = field.evaluate(lon[None, None, :], lat[None, :, None],
                               pres[:, None, None])
    values = np.broadcast_to(values, (pres.size, lat.size, lon.size))
    if times is not None:
        times = np.asarray(times).astype("datetime64[us]")
        values = np.broadcast_to(values, (times.size,) + values.shape)
    return GriddedField(lon, lat, pres, values, times,
                        description=f"{field.description}, on a grid")
