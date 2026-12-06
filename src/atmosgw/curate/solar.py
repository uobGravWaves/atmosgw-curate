"""
Solar zenith angle, and the AIRS day/night retrieval switch (port of
``which_airs_retrieval.m``, from L. Hoffmann's C ``sza``).

``solar_zenith_angle(time, lat, lon)`` -> degrees [0, 180];
``day_retrieval(time, lat, lon, threshold=96)`` -> 1 day, 0 night, NaN where
the angle is NaN. ``time``: ``datetime64`` (UTC), or MATLAB datenums with
``datenum=True``; lat, lon degrees; all broadcast.

Low-precision solar coordinates (US Naval Observatory approximation, about
0.01-0.1 degrees), D days since 2000-01-01T12:00: g = 357.529 + 0.98560028 D,
q = 280.459 + 0.98564736 D, L = q + 1.915 sin g + 0.020 sin 2g, e = 23.439 -
3.6e-7 D (degrees); dec = asin(sin e sin L), RA = atan2(cos e sin L, cos L);
GMST = 18.697374558 + 24.06570982441908 D hours; cos(SZA) = sin(lat) sin(dec)
+ cos(lat) cos(dec) cos(h). The 96 degree threshold is where Hoffmann's
retrieval switches (IASI's too), not a property of the Sun.

>>> import numpy as np
>>> from atmosgw.curate.solar import solar_zenith_angle
>>> t = np.datetime64("2020-06-21T12:00")
>>> bool(solar_zenith_angle(t, 23.4, 0.0) < 1)
True
"""

import numpy as np

_J2000_NOON = np.datetime64("2000-01-01T12:00:00", "us")
_J2000_NOON_DATENUM = 730486.5  # MATLAB datenum(2000,1,1,12,0,0)


def solar_zenith_angle(time, lat, lon, datenum=False):
    """Solar zenith angle in degrees."""
    if datenum:
        d = np.asarray(time, dtype=float) - _J2000_NOON_DATENUM
    else:
        t = np.asarray(time).astype("datetime64[us]")
        d = (t - _J2000_NOON) / np.timedelta64(1, "D")
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)

    g = (357.529 + 0.98560028 * d) * np.pi / 180
    q = 280.459 + 0.98564736 * d
    ecl = (q + 1.915 * np.sin(g) + 0.020 * np.sin(2 * g)) * np.pi / 180
    obl = (23.439 - 0.00000036 * d) * np.pi / 180
    dec = np.arcsin(np.sin(obl) * np.sin(ecl))
    ra = np.arctan2(np.cos(obl) * np.sin(ecl), np.cos(ecl))
    gmst = 18.697374558 + 24.06570982441908 * d
    lst = gmst + lon / 15
    h = lst / 12 * np.pi - ra
    lat_r = lat * np.pi / 180
    cos_sza = np.sin(lat_r) * np.sin(dec) + np.cos(lat_r) * np.cos(dec) * np.cos(h)
    return np.arccos(cos_sza) * 180 / np.pi


def day_retrieval(time, lat, lon, threshold=96.0, datenum=False):
    """1 where the day retrieval is used, 0 for night, NaN where undefined."""
    sza = np.asarray(solar_zenith_angle(time, lat, lon, datenum))
    out = np.full(sza.shape, np.nan)
    out[sza < threshold] = 1.0
    out[sza >= threshold] = 0.0
    return out
