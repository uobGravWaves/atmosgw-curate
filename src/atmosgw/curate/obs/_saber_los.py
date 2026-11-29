"""
SABER line-of-sight azimuth from the tangent-point track alone, for
``load_limb_sounders(..., "SABER", saber_los=True)``. New code (no MATLAB
equivalent), ported unchanged in method from a validated scratch version.

Convention: ``line_of_sight_azimuth`` is the azimuth, at the tangent point, of
the horizontal direction FROM the tangent point TOWARDS the satellite, degrees
clockwise from north, 0-360, spherical Earth; the same direction as Aeolus's
(whose own direction is inferred from its HLOS sign convention, see
``_limb_aeolus.SIGN_CONVENTION``). The viewing direction (pointing away from
the satellite) is 180 degrees from it.

Method: SABER looks perpendicular to the orbit track, to one side. In the
non-rotating frame the tangent points at one fixed altitude (here the level
nearest 35 km) therefore lie on a small circle parallel to the orbit plane,
and the horizontal direction at a tangent point p along the great circle to
the orbit pole n (side = sign of p.n, the pole taken on p's side) is the
direction towards or away from the satellite. Per profile, n is fitted by a
PCA of the tangent points within +-``window_s`` (after adding the Earth's
rotation to the longitudes), with a mirror iteration so that a window
holding a yaw change still gives the common pole. Windows never cross data
gaps longer than ``split_gap_s`` (yaw changes happen in such gaps). Profiles
with fewer than ``min_points`` profiles in their window (isolated profiles,
short segments) get NaN.

Accuracy (validated against the spacecraft positions in GATS Level 2A orbit
files, 2,746 profiles of 2007, 2015 and 2020, both yaw modes and one yaw
change, spherical, at the level nearest 35 km): 0.18 deg rms, 0.43 deg max,
the side right for all. A side-dependent offset of about +-0.13 deg, whose
cause is not known, is NOT corrected. The azimuth changes along a profile
(median 0.12 deg, 95th percentile 1.6 deg between 20 and 60 km), so the
value is that at the reference height; WGS84 azimuths differ from spherical
ones by 0.075 deg rms.

Status: New code, AI-written (Claude); not reviewed line by line.

Change log
----------
2026/11/29 [Claude] initial version
"""

import numpy as np

# Earth's rotation in the inertial frame, degrees of longitude per second
# (sidereal rate); only differences of time matter
EARTH_ROT_DEG_PER_S = 360.98564736629 / 86400.0

EPOCH_DATENUM = 730486.0  # datenum of 2000-01-01, the origin of the times used
REFERENCE_HEIGHT = 35.0  # km, the level at which the azimuth is determined
REFERENCE_TOLERANCE = 1.0  # km: nearest level further from it gives NaN
WINDOW_S = 900.0  # half-width of the window of the pole fit, s
MIN_POINTS = 8  # profiles needed in a window
SPLIT_GAP_S = 600.0  # windows never cross gaps longer than this, s


PAD_DAYS = 3600.0 / 86400.0  # profiles read beyond the requested times, days
# (>= the window, so that profiles near the ends of the request have full windows)

# attributes of the output variable line_of_sight_azimuth for SABER
ATTRS = {
    "units": "degree",
    "long_name": "azimuth of the horizontal direction from the tangent point "
                 "towards the satellite",
    "origin": "derived",
    "comment": (
        "Derived by the loader (not in the files) from the tangent-point track "
        "(saber_los=True; atmosgw.curate.obs._saber_los). Method: the tangent "
        "points at the level nearest 35 km lie, in the non-rotating frame, on a "
        "small circle parallel to the orbit plane; the orbit pole is fitted per "
        "profile from the profiles within +-900 s (never across data gaps "
        "longer than 600 s) and the azimuth is the great-circle direction at "
        "the tangent point towards or away from the pole, by viewing side. "
        "Reference height 35 km: one value per profile, repeated over its "
        "levels (it varies by about 0.1 degree, at most 1.6, between 20 and "
        "60 km). Degrees clockwise from north, 0-360, spherical Earth. "
        "Direction towards the satellite, as Aeolus's line_of_sight_azimuth "
        "(Aeolus's direction is itself inferred from its HLOS sign convention). "
        "Accuracy against spacecraft positions in GATS Level 2A files: 0.18 "
        "degree rms, 0.43 degree max (2,746 profiles of 2007, 2015 and 2020); "
        "an unexplained side-dependent offset of about +-0.13 degree is not "
        "corrected. NaN where fewer than 8 profiles lie within +-900 s."),
}


YAW_ATTRS = {
    "long_name": "SABER yaw mode (viewing side): 1 north-viewing, -1 south-viewing",
    "flag_values": np.array([-1, 0, 1], dtype=np.int8),
    "flag_meanings": "south_viewing_looks_right undetermined north_viewing_looks_left",
    "origin": "derived",
    "comment": (
        "1 = north-viewing (latitude coverage about 52S to 83N; SABER looks left "
        "of the tangent track's direction of travel), -1 = south-viewing (looks "
        "right), 0 = undetermined (the profiles with NaN line_of_sight_azimuth). "
        "Derived from the tangent-point track (orbit-plane fit, same as "
        "line_of_sight_azimuth); one value per profile, repeated over its "
        "levels. The viewing side was correct for all 2,746 profiles checked "
        "against GATS Level 2A spacecraft positions (2007, 2015, 2020, "
        "including the 2007-01-12 yaw change); a yaw change without a data gap "
        "is untested."),
}


def _unit(lat, lon):
    """Unit vectors [N x 3] from latitude and longitude in degrees."""
    la, lo = np.deg2rad(lat), np.deg2rad(lon)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)],
                    axis=-1)


def _bearing_towards(p, target):
    """Azimuth (degrees clockwise from north, 0-360) at the unit vectors p
    [N x 3] of the great-circle direction towards target [N x 3, any length]."""
    lat = np.arcsin(np.clip(p[..., 2], -1, 1))
    lon = np.arctan2(p[..., 1], p[..., 0])
    east = np.stack([-np.sin(lon), np.cos(lon), np.zeros_like(lon)], axis=-1)
    north = np.stack([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon),
                      np.cos(lat)], axis=-1)
    tvec = target - np.sum(target * p, axis=-1, keepdims=True) * p
    return np.rad2deg(np.arctan2(np.sum(tvec * east, -1),
                                 np.sum(tvec * north, -1))) % 360.0


def _fit_pole(points, n_iter=3):
    """Orbit pole (unit vector along r x v) from the tangent-point unit vectors
    points [m x 3] of a time-ordered window in the inertial frame.

    The points lie on a small circle p.n = +-sin(gamma) (sign = viewing side).
    The pole is the smallest-variance direction of the centred points (PCA);
    points on the negative side are then mirrored through the plane
    perpendicular to n and the fit repeated, so that a window with a yaw change
    (two circles) still gives the common pole.
    """
    q = points
    n = None
    for _ in range(n_iter):
        qc = q - q.mean(axis=0)
        _, v = np.linalg.eigh(qc.T @ qc)
        n_new = v[:, 0]
        if np.sum(np.cross(q[:-1], q[1:]) @ n_new) < 0:  # along the motion
            n_new = -n_new
        n = n_new
        d = points @ n
        q = points - 2.0 * np.where(d < 0, d, 0.0)[:, None] * n[None, :]
    return n


def saber_los_azimuth(lat, lon, time_s, window_s=WINDOW_S, min_points=MIN_POINTS,
                      split_gap_s=SPLIT_GAP_S):
    """
    Azimuth towards the satellite at SABER tangent points, from the track alone.

    lat, lon [N] (degrees): tangent points at ONE fixed altitude (mixed
    altitudes add a spurious cross-track scatter); NaN allowed (that point is
    skipped, its result NaN). time_s [N]: float seconds (any epoch); the points
    need not be sorted. window_s, min_points, split_gap_s: see the module
    docstring.

    Returns (az, side), both [N]: az in degrees clockwise from north, 0-360,
    the direction from the tangent point towards the satellite; side (int8) =
    +1 if SABER looks left of the tangent track's direction of travel
    (north-viewing yaw mode), -1 right (south-viewing), 0 and az NaN where
    fewer than min_points points lie in the window.
    """
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    t = np.asarray(time_s, dtype=float)
    valid = np.isfinite(lat) & np.isfinite(lon) & np.isfinite(t)
    order = np.argsort(t, kind="stable")
    order = order[valid[order]]
    la, lo, ts = lat[order], lon[order], t[order]
    m = len(order)

    az_sorted = np.full(m, np.nan)
    if m > 0:
        p = _unit(la, lo + np.mod(EARTH_ROT_DEG_PER_S * ts, 360.0))
        first = np.searchsorted(ts, ts - window_s, side="left")
        last = np.searchsorted(ts, ts + window_s, side="right")
        # a yaw change happens inside a data gap, and the two sides must not be
        # fitted together: windows do not cross gaps longer than split_gap_s
        start_of = np.concatenate([[True], np.diff(ts) > split_gap_s])
        segment = np.cumsum(start_of) - 1
        seg_start = np.flatnonzero(start_of)
        seg_end = np.concatenate([seg_start[1:], [m]])
        first = np.maximum(first, seg_start[segment])
        last = np.minimum(last, seg_end[segment])
        side = np.zeros(m)
        pole = np.full((m, 3), np.nan)
        for i in range(m):
            if last[i] - first[i] < min_points:
                continue
            pole[i] = _fit_pole(p[first[i]:last[i]])
            side[i] = 1.0 if p[i] @ pole[i] > 0 else -1.0
        ok = side != 0
        # direction away from the satellite is towards side * pole; towards the
        # satellite is 180 degrees from it
        away = _bearing_towards(p[ok], side[ok, None] * pole[ok])
        az_sorted[ok] = (away - 180.0) % 360.0

    az = np.full(len(lat), np.nan)
    az[order] = az_sorted
    side_out = np.zeros(len(lat), dtype=np.int8)
    if m > 0:
        side_out[order] = side
    return az, side_out


def saber_los_profiles(lat, lon, alt, time_days, z_ref=REFERENCE_HEIGHT,
                       tolerance=REFERENCE_TOLERANCE, **kwargs):
    """
    One azimuth per profile (see ``saber_los_azimuth``) from [profiles x
    levels] arrays: lat, lon (degrees), alt (km), time_days (datenums, days).
    Each profile's point is its level nearest z_ref with finite position, time
    and height; NaN for a profile with none within ``tolerance`` km of z_ref.
    Other keyword arguments go to ``saber_los_azimuth``. Returns (az, side),
    each [profiles].
    """
    lat, lon, alt, tm = (np.asarray(a, dtype=float) for a in (lat, lon, alt, time_days))
    if lat.ndim != 2 or lat.shape[1] == 0:
        return np.full(lat.shape[:1], np.nan), np.zeros(lat.shape[:1], dtype=np.int8)
    good = np.isfinite(lat) & np.isfinite(lon) & np.isfinite(alt) & np.isfinite(tm)
    cost = np.where(good, np.abs(alt - z_ref), np.inf)
    k = np.argmin(cost, axis=1)
    rows = np.arange(lat.shape[0])
    ok = cost[rows, k] < tolerance
    # seconds from a fixed epoch (not from the first profile), so that a
    # profile's result does not depend on which other profiles were loaded
    t_ref = (np.where(ok, tm[rows, k], np.nan) - EPOCH_DATENUM) * 86400.0
    return saber_los_azimuth(np.where(ok, lat[rows, k], np.nan),
                             np.where(ok, lon[rows, k], np.nan), t_ref, **kwargs)
