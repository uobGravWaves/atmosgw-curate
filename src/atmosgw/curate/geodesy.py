"""Great-circle distances, directions and positions on a sphere of radius 6371 km.

MATLAB-compatible versions of the Mapping Toolbox ``azimuth``, ``reckon`` and
``km2deg`` (spherical defaults; written from their documented behaviour) and
a port of the group's ``nph_haversine.m`` (N. Hindley). Angles in degrees;
inputs broadcast; float64 outputs (floats for scalars). A sphere gives
distance errors up to about 0.5 %, as the MATLAB code.

>>> from atmosgw.curate.geodesy import haversine
>>> round(float(haversine(0, 0, 0, 90)))
10008
"""

import numpy as np

from atmosgw.curate.matlab_compat import wrap_to_pi

EARTH_RADIUS_KM = 6371.0


def haversine(lat1, lon1, lat2, lon2):
    """Great-circle distance in km (port of nph_haversine); lat, lon in degrees.

    The intermediate value is clipped to [0, 1], so nearly antipodal points give
    half a great circle, not NaN (Q4, docs/matlab_differences.md).
    """
    lat1, lon1, lat2, lon2 = (np.deg2rad(np.asarray(a, dtype=float))
                              for a in (lat1, lon1, lat2, lon2))
    delta_lat = lat2 - lat1
    delta_lon = lon2 - lon1
    a = (
        np.sin(delta_lat / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(delta_lon / 2) ** 2
    )
    a = np.clip(a, 0, 1)  # rounding can push a above 1 near antipodes (Q4)
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return _scalar(EARTH_RADIUS_KM * c)


def azimuth(lat1, lon1, lat2, lon2):
    """Direction from point 1 to point 2, degrees clockwise from north, [0, 360);
    lat, lon in degrees.

    From the north pole 180, from the south pole 0; identical points 0 (as MATLAB).
    """
    lat1, lon1, lat2, lon2 = np.broadcast_arrays(
        *(np.asarray(a, dtype=float) for a in (lat1, lon1, lat2, lon2))
    )
    p1, p2 = np.deg2rad(lat1), np.deg2rad(lat2)
    dlon = np.deg2rad(lon2) - np.deg2rad(lon1)
    az = np.arctan2(
        np.cos(p2) * np.sin(dlon),
        np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dlon),
    )
    az = np.mod(np.rad2deg(az), 360)
    az = np.where(az == 360, 0.0, az)
    # pole rules, as MATLAB: towards a pole, then from a pole (which takes priority)
    az = np.where(lat2 == 90, 0.0, np.where(lat2 == -90, 180.0, az))
    az = np.where(lat1 == 90, 180.0, np.where(lat1 == -90, 0.0, az))
    return _scalar(az)


def reckon(lat, lon, arc, az):
    """Point (lat2, lon2) reached from (lat, lon) after ``arc`` degrees (may be
    negative) in direction ``az`` (degrees clockwise from north); lat, lon in
    degrees. ``arc`` is an angle, not km: ``km2deg`` converts.

    ``lon2`` wrapped to [-180, 180] as ``wrapToPi`` (odd multiples of 180 give 180).
    """
    p1 = np.deg2rad(np.asarray(lat, dtype=float))
    l1 = np.deg2rad(np.asarray(lon, dtype=float))
    d = np.deg2rad(np.asarray(arc, dtype=float))
    th = np.deg2rad(np.asarray(az, dtype=float))
    p2 = np.arcsin(np.sin(p1) * np.cos(d) + np.cos(p1) * np.sin(d) * np.cos(th))
    l2 = l1 + np.arctan2(
        np.sin(th) * np.sin(d) * np.cos(p1), np.cos(d) - np.sin(p1) * np.sin(p2)
    )
    # from a pole the formula is 0/0 (rounding noise): its limit there, with az
    # taken against the meridian lon (for arc > 0: lon + 180 - az from the north
    # pole, lon + az from the south)
    pole = np.sign(np.where(np.abs(np.asarray(lat, dtype=float)) == 90, lat, 0.0))
    if np.any(pole):
        sd = np.sin(d)
        l2 = np.where(pole != 0, l1 + np.arctan2(np.sin(th) * sd,
                                                 -pole * np.cos(th) * sd), l2)
    return _scalar(np.rad2deg(p2)), _scalar(np.rad2deg(wrap_to_pi(l2)))


def km2deg(km, radius=EARTH_RADIUS_KM):
    """Distance in km as degrees of great-circle arc."""
    return _scalar((np.asarray(km, dtype=float) / radius) * (180 / np.pi))


# supporting functions


def _scalar(x):
    """Return a float for 0-d results, otherwise the array."""
    x = np.asarray(x)
    return float(x) if x.ndim == 0 else x
