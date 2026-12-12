"""Analytic model fields: plane waves on an optional background, for exact-answer tests
of the sampler.

``PlaneWave(amplitude, kx, ky, m, phase, lat0, lon0, z0)``: K; kx, ky (east,
north) and m in rad/km; phase rad; reference point (lat0, lon0) degrees, z0
km. T' = amplitude cos(kx east + ky north + m (z - z0) + phase), with east,
north the great-circle offset (km, 6371 km sphere) from the reference point
and z = ``pressure_to_height(p)``. Gaussian response: S-R1, docs/theory.md.

>>> from atmosgw.sample.fields.analytic import PlaneWave, synthetic_field
>>> wave = PlaneWave(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
>>> v, on = synthetic_field([wave], background=250.0).evaluate(0.0, 0.0, 100.0)
>>> float(v)
251.0
"""

from dataclasses import dataclass

import numpy as np

from atmosgw.curate.atmosphere import pressure_to_height
from atmosgw.curate.geodesy import azimuth, haversine
from atmosgw.sample.fields.base import Field
from atmosgw.sample.fields.gridded import GriddedField


@dataclass(frozen=True)
class PlaneWave:
    """T' = amplitude cos(kx east + ky north + m (z - z0) + phase).

    amplitude K; kx, ky (east, north), m: ANGULAR wavenumbers, rad/km (2 pi /
    wavelength; ``analyse_waves`` reports 1/wavelength, km^-1); phase rad;
    lat0, lon0 degrees; z0 km (east, north: great-circle offsets in km).
    """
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
    """Plane waves plus a background; no grid, ``times`` None. Pressures outside the
    standard atmosphere are off the grid."""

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
    """``SyntheticField`` of the waves plus ``background`` (K constant, or callable of
    altitude in km)."""
    return SyntheticField(waves, background, description)


def gaussian_response(wave, sigma_x, sigma_y, sigma_z, azimuth_deg):
    """Factor (float) by which a Gaussian blob centred at the wave's reference point
    scales its amplitude (S-R1)."""
    a = np.deg2rad(azimuth_deg)
    k_along = wave.kx * np.sin(a) + wave.ky * np.cos(a)
    k_across = -wave.kx * np.cos(a) + wave.ky * np.sin(a)
    return float(np.exp(-0.5 * ((k_along * sigma_x) ** 2
                                + (k_across * sigma_y) ** 2
                                + (wave.m * sigma_z) ** 2)))


def field_on_grid(field, longitude, latitude, pressure, times=None):
    """The field at the nodes of a regular grid as a GriddedField (repeated at each of
    ``times`` if given). longitude, latitude: degrees; pressure: hPa; times:
    datetime64."""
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
