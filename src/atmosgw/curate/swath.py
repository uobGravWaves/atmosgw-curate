"""Swath geometry and regridding for nadir sounders (arrays [cross x along (x level)]).

Distances across and along a swath, regridding onto a regular grid in
distance (port of ``regularise_airs`` and the vertical step of the group's
``prep_airs_3d.m``), regridding footprints at their own positions (new, for
CrIS), and regular vertical levels. Sphere of radius 6371 km
(``geodesy.EARTH_RADIUS_KM``), as MATLAB's defaults.

>>> import numpy as np
>>> from atmosgw.curate.swath import regular_levels
>>> regular_levels(np.array([0, 3, 6, 9, 12, 15, 20, 25])).tolist()
[0.0, 3.0, 6.0, 9.0, 12.0, 15.0, 18.0, 21.0, 24.0]
"""

import numpy as np

from atmosgw.curate.geodesy import EARTH_RADIUS_KM, azimuth, km2deg, reckon
from atmosgw.curate.matlab_compat import interp1
from atmosgw.curate.profiles import interpolate_profiles


def arc_distance(lat1, lon1, lat2, lon2):
    """Great-circle arc (degrees) and azimuth from point 1 to point 2 (degrees), as
    MATLAB ``distance``."""
    p1, l1, p2, l2 = (np.deg2rad(np.asarray(a, dtype=float))
                      for a in (lat1, lon1, lat2, lon2))
    a = (np.sin((p2 - p1) / 2) ** 2
         + np.cos(p1) * np.cos(p2) * np.sin((l2 - l1) / 2) ** 2)
    a = np.clip(a, 0, 1)
    arc = np.rad2deg(2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a)))
    return arc, azimuth(lat1, lon1, lat2, lon2)


def unwrap_degrees(x):
    """Add multiples of 360 where successive values jump by more than 180."""
    x = np.asarray(x, dtype=float)
    steps = np.diff(x)
    shift = 360.0 * np.cumsum((steps < -180).astype(float) - (steps > 180))
    return x + np.concatenate([[0.0], shift])


def swath_distances(lat, lon):
    """Cross- and along-track distances (km) and headings of a swath.

    Returns dict ``cross``, ``along`` (km), ``heading`` (degrees), ``basis``
    (0-based middle cross index, MATLAB ``round(n_cross/2)``). Cross-track
    distances are from the first scan (all scans assumed alike), negative on
    the side of the first position.
    """
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    basis = _matlab_round(lat.shape[0] / 2) - 1  # MATLAB round(n/2), 1-based

    # cross-track: from the basis point of the first scan, negative on side 1
    arc, _ = arc_distance(lat[basis, 0], lon[basis, 0], lat[:, 0], lon[:, 0])
    arc = np.asarray(arc, dtype=float).copy()
    arc[: basis + 1] = -arc[: basis + 1]
    cross = _deg2km(arc)

    # along-track: cumulative distance and heading between basis points
    seg, head = arc_distance(lat[basis, :-1], lon[basis, :-1],
                             lat[basis, 1:], lon[basis, 1:])
    along = np.concatenate([[0.0], np.cumsum(_deg2km(np.atleast_1d(seg)))])
    head = np.atleast_1d(head)
    heading = np.concatenate([head[:1], head]) if head.size else np.zeros(1)
    return {"cross": cross, "along": along, "heading": heading, "basis": basis}


def regular_axis(values, n=None, spacing=None, centred=False):
    """Regular axis over [min, max] of values: n points (linspace), or a step of
    spacing.

    With spacing: min:spacing:max (MATLAB), or with ``centred`` symmetric about
    the middle with a point on it. Points within a few rounding errors of an
    end are kept and put on it.
    """
    low, high = float(np.nanmin(values)), float(np.nanmax(values))
    if spacing is not None:
        if centred:
            return _centred_colon(low, abs(float(spacing)), high)
        return _matlab_colon(low, abs(float(spacing)), high)
    return _matlab_linspace(low, high, int(n))


def regrid(lat, lon, fields, n_cross=None, n_along=None, dx_cross=None,
           dx_along=None, method="linear", extrapolate=None, cross_axis=None,
           flags=None, cross=None, cross_edge=0.0, along_axis=None):
    """Regrid a swath onto a regular grid in distance (MATLAB ``regularise_airs``).

    lat, lon : [cross x along], degrees.
    fields : dict of [cross x along (x ...)] arrays; each trailing slice
        regridded separately.
    n_cross, n_along : number of points (default: as the input); ``dx_cross``,
        ``dx_along`` (km) override them (MATLAB ``NXT``, ``NAT``, ``dXT``, ``dAT``).
    method : "linear" or "nearest"; extrapolate : None (NaN outside), "linear"
        or "nearest" (MATLAB ``Interpolant``, ``Extrapolant``).
    flags : optional [cross x along (x ...)] state flags; each output point gets
        the OR of inputs with non-zero weight.
    cross_axis : cross-track axis (km) to share between segments (overrides
        n_cross, dx_cross).
    cross : per-scan-position cross-track distance (km) instead of the first
        scan's; [cross x along]: each scan's own (needs cross_axis), so a scan's
        values do not depend on the other scans.
    cross_edge : km beyond the outermost positions that take the outermost value
        instead of NaN (0, as MATLAB); only without extrapolate. Per scan (an
        array) with 2-D cross.
    along_axis : along-track positions (km from the first scan; overrides
        n_along, dx_along), e.g. the native scans' own: then the along spacing
        returned is the mean step.

    New positions: basis lat/lon/heading interpolated along track, then a
    great-circle step at heading + 90 degrees; longitude and heading are
    unwrapped first (dateline-safe). A NaN spreads only to grid points where its
    weight is non-zero (MATLAB: also zero weight; Q14).

    Returns dict ``lat``, ``lon`` [n_cross x n_along], ``fields``, ``flags``,
    ``cross``, ``along`` (km), ``spacing`` (km across, km along; NaN if one
    point), ``cross_edge`` (bool per cross point; with 2-D cross, per output
    point, and ``cross_outside``: a scan used does not reach the point).
    """
    method = method.lower()
    if method not in ("linear", "nearest"):
        raise ValueError("method must be 'linear' or 'nearest'.")
    if extrapolate not in (None, "linear", "nearest"):
        raise ValueError("extrapolate must be None, 'linear' or 'nearest'.")
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    dist = swath_distances(lat, lon)
    if cross is not None:  # (the input's cross-track distances, instead of scan 1's)
        dist["cross"] = np.asarray(cross, dtype=float)
    basis = dist["basis"]

    if cross_axis is None:
        new_cross = regular_axis(dist["cross"], n_cross or lat.shape[0], dx_cross)
    else:
        new_cross = np.asarray(cross_axis, dtype=float)
    new_along = (regular_axis(dist["along"], n_along or lat.shape[1], dx_along)
                 if along_axis is None else np.asarray(along_axis, dtype=float))
    per_scan = np.ndim(dist["cross"]) == 2
    if per_scan and cross_axis is None:
        raise ValueError("Each scan's own cross-track distances need a cross_axis.")

    # positions: along the basis track, then a step across at heading + 90
    def along_track(values):
        return interp1(dist["along"], values, new_along, "linear", True)

    heading = along_track(unwrap_degrees(dist["heading"]))
    lat_mid = along_track(lat[basis, :])
    lon_mid = along_track(unwrap_degrees(lon[basis, :]))
    n_x, n_a = new_cross.size, new_along.size
    new_lat, new_lon = reckon(np.broadcast_to(lat_mid, (n_x, n_a)),
                              np.broadcast_to(lon_mid, (n_x, n_a)),
                              km2deg(np.broadcast_to(new_cross[:, None], (n_x, n_a))),
                              np.broadcast_to(heading + 90, (n_x, n_a)))

    # fields: interpolation in distance space. The grid is rectilinear in
    # distance, so cells and weights are found once per axis and applied to
    # every field, level and flag (the arithmetic of scipy's
    # RegularGridInterpolator, which this replaced for speed)
    q_cross, q_along = new_cross, new_along
    if per_scan:  # (each scan interpolated across with its own distances)
        if extrapolate == "nearest":
            q_along = np.clip(q_along, dist["along"][0], dist["along"][-1])
        along_w = _axis_weights(dist["along"], q_along, method, extrapolate == "linear")
        scan_w, near, outside = _scan_weights(dist["cross"], new_cross, method,
                                              extrapolate, cross_edge)
        new_fields = {name: _apply_scan_weights(np.asarray(value, dtype=float),
                                                scan_w, along_w)
                      for name, value in fields.items()}
        new_flags = (None if flags is None
                     else _apply_scan_flags(np.asarray(flags), scan_w, along_w))
        used = ([np.arange(n_x)], [np.ones(n_x)])
        near, outside = (_apply_flags(m.astype(np.uint8), (used, along_w)) > 0
                         for m in (near, outside))
        spacing = (abs(new_cross[1] - new_cross[0]) if n_x > 1 else np.nan,
                   abs(new_along[1] - new_along[0]) if n_a > 1 else np.nan)
        if along_axis is not None and n_a > 1:  # (an irregular axis: its mean step)
            spacing = (spacing[0], abs(new_along[-1] - new_along[0]) / (n_a - 1))
        return {"lat": np.asarray(new_lat), "lon": np.asarray(new_lon),
                "fields": new_fields, "flags": new_flags, "cross": new_cross,
                "along": new_along, "cross_edge": near, "cross_outside": outside,
                "spacing": spacing}
    # cross-track queries up to cross_edge km beyond the input's edge scan
    # positions take the edge position's value (marked in "cross_edge")
    near = np.zeros(new_cross.size, dtype=bool)
    if cross_edge > 0 and extrapolate is None:
        lo, hi = np.nanmin(dist["cross"]), np.nanmax(dist["cross"])
        near = (((q_cross < lo) & (q_cross >= lo - cross_edge))
                | ((q_cross > hi) & (q_cross <= hi + cross_edge)))
        q_cross = np.where(near, np.clip(q_cross, lo, hi), q_cross)
    if extrapolate == "nearest":
        q_cross = np.clip(q_cross, dist["cross"][0], dist["cross"][-1])
        q_along = np.clip(q_along, dist["along"][0], dist["along"][-1])
    axes = (_axis_weights(dist["cross"], q_cross, method, extrapolate == "linear"),
            _axis_weights(dist["along"], q_along, method, extrapolate == "linear"))
    new_fields = {name: _apply_weights(np.asarray(value, dtype=float), axes)
                  for name, value in fields.items()}
    new_flags = None if flags is None else _apply_flags(np.asarray(flags), axes)

    spacing = (abs(new_cross[1] - new_cross[0]) if n_x > 1 else np.nan,
               abs(new_along[1] - new_along[0]) if n_a > 1 else np.nan)
    if along_axis is not None and n_a > 1:  # (an irregular axis: its mean step)
        spacing = (spacing[0], abs(new_along[-1] - new_along[0]) / (n_a - 1))
    return {"lat": np.asarray(new_lat), "lon": np.asarray(new_lon),
            "fields": new_fields, "flags": new_flags, "cross": new_cross,
            "along": new_along, "cross_edge": near,
            "spacing": spacing}


def footprint_track(lat, lon, span=3):
    """Track of a footprint swath [cross x along]: per row, the midpoint of its two
    middle footprints, smoothed over ``span`` rows.

    ``span`` 3 is one CrIS scan (unsmoothed, the heading zigzags by about 5
    degrees and the summed distance is too long). Heading (degrees from north)
    uses only fully smoothed points ``span`` rows either side. Returns dict
    ``lat``, ``lon``, ``along`` (km), ``heading``, per row.
    """
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    mid = lat.shape[0] // 2
    xyz = sum(_unit(lat[k], lon[k]) for k in (mid - 1, mid))  # [3 x along]
    n = xyz.shape[1]
    rows = np.arange(n)
    half = np.minimum.reduce([np.full(n, span // 2), rows, n - 1 - rows])
    if span > 1 and n > 2:
        total = np.concatenate([np.zeros((3, 1)), np.cumsum(xyz, axis=1)], axis=1)
        xyz = total[:, rows + half + 1] - total[:, rows - half]
    # (headings between smoothed points over a whole window only, where any)
    full = np.flatnonzero(half == span // 2)
    lo, hi = (full[0], full[-1]) if full.size >= 2 else (0, n - 1)
    t_lat, t_lon = _from_unit(*xyz)
    step, _ = arc_distance(t_lat[:-1], t_lon[:-1], t_lat[1:], t_lon[1:])
    along = np.concatenate([[0.0], np.cumsum(_deg2km(np.atleast_1d(step)))])
    if n > 1:
        before = np.clip(rows - span, lo, hi)
        after = np.clip(rows + span, lo, hi)
        heading = np.atleast_1d(azimuth(t_lat[before], t_lon[before],
                                        t_lat[after], t_lon[after]))
    else:
        heading = np.zeros(n)
    return {"lat": t_lat, "lon": t_lon, "along": along,
            "heading": np.asarray(heading, dtype=float)}


def footprint_coordinates(lat, lon, track=None):
    """(along, cross) km of every footprint [cross x along] from its own row's track
    point, exact on the sphere; cross positive right of the heading."""
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    track = footprint_track(lat, lon) if track is None else track
    arc, bearing = arc_distance(track["lat"][None, :], track["lon"][None, :], lat, lon)
    d = np.deg2rad(np.asarray(arc, dtype=float))
    a = np.deg2rad(np.asarray(bearing, dtype=float) - track["heading"][None, :])
    cross = np.arcsin(np.clip(np.sin(d) * np.sin(a), -1, 1)) * EARTH_RADIUS_KM
    offset = np.arctan2(np.sin(d) * np.cos(a), np.cos(d)) * EARTH_RADIUS_KM
    return track["along"][None, :] + offset, cross


def regrid_footprints(lat, lon, fields, cross_axis, n_along=None, dx_along=None,
                      method="linear", extrapolate=False, flags=None, edge=0.0,
                      max_edge_km=200.0, block=135, vertices=None):
    """Regrid footprints at their own positions onto a regular grid in distance (CrIS;
    new code; PRELIMINARY: not reviewed).

    lat, lon : [cross x along] degrees; rows follow the track (CrIS index layout).
        Every row needs positions.
    fields : dict of [cross x along (x ...)] arrays.
    cross_axis : regular cross-track axis (km, positive right of track);
        along-track: ``n_along`` points or ``dx_along`` km over the track.
    method : "linear" (barycentric in Delaunay triangles in (along, cross) km;
        exact for fields linear in distance) or "nearest".
    flags : OR of the flags of contributing vertices.
    edge, extrapolate : points outside the triangles (or in triangles with an
        edge > ``max_edge_km``) are NaN with no flag, unless the nearest
        footprint is within ``edge`` km or ``extrapolate``; then they take its
        value and are marked in ``extrapolated``.
    block : output rows per triangulation block (footprints within 300 km).
    vertices : [cross x along] bool, footprints allowed as vertices (default
        all with positions; leaving out never-valid ones lets the edge rule apply).

    A NaN vertex with non-zero weight makes the grid point NaN. Returns a dict
    as ``regrid`` plus ``extrapolated`` [cross x along] and ``track``.
    """
    from scipy.spatial import Delaunay, cKDTree

    method = method.lower()
    if method not in ("linear", "nearest"):
        raise ValueError("method must be 'linear' or 'nearest'.")
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    track = footprint_track(lat, lon)
    f_along, f_cross = footprint_coordinates(lat, lon, track)
    new_cross = np.asarray(cross_axis, dtype=float)
    new_along = regular_axis(track["along"], n_along or lat.shape[1], dx_along)
    n_x, n_a = new_cross.size, new_along.size

    # the grid's own positions: along the track, then a step across
    def along_track(values):
        return interp1(track["along"], values, new_along, "linear", True)

    heading = along_track(unwrap_degrees(track["heading"]))
    lat_mid = along_track(track["lat"])
    lon_mid = along_track(unwrap_degrees(track["lon"]))
    grid_lat, grid_lon = reckon(np.broadcast_to(lat_mid, (n_x, n_a)),
                                np.broadcast_to(lon_mid, (n_x, n_a)),
                                km2deg(np.broadcast_to(new_cross[:, None], (n_x, n_a))),
                                np.broadcast_to(heading + 90, (n_x, n_a)))

    flat = {name: np.asarray(v, dtype=float).reshape(lat.size, -1)
            for name, v in fields.items()}
    shapes = {name: np.shape(v)[2:] for name, v in fields.items()}
    flat_flags = None if flags is None else np.asarray(flags).reshape(lat.size, -1)
    points = np.column_stack([f_along.ravel(), f_cross.ravel()])
    usable = np.all(np.isfinite(points), axis=1)
    if vertices is not None:
        usable &= np.asarray(vertices, dtype=bool).ravel()
    out = {name: np.full((n_x * n_a, flat[name].shape[1]), np.nan) for name in flat}
    out_flags = (None if flat_flags is None else
                 np.zeros((n_x * n_a, flat_flags.shape[1]), dtype=flat_flags.dtype))
    extrapolated = np.zeros(n_x * n_a, dtype=bool)
    q_along = np.broadcast_to(new_along[None, :], (n_x, n_a)).ravel()
    q_cross = np.broadcast_to(new_cross[:, None], (n_x, n_a)).ravel()
    margin = 300.0  # km along track: more than a field of regard and its triangles
    for start in range(0, n_a, block):
        cols = np.arange(start, min(start + block, n_a))
        a0, a1 = new_along[cols[0]], new_along[cols[-1]]
        near = np.flatnonzero(usable & (points[:, 0] >= a0 - margin)
                              & (points[:, 0] <= a1 + margin))
        query = (np.arange(n_x)[:, None] * n_a + cols[None, :]).ravel()
        q = np.column_stack([q_along[query], q_cross[query]])
        if near.size < 3:
            continue
        tri = Delaunay(points[near])
        tree = cKDTree(points[near])
        simplex = tri.find_simplex(q)
        inside = simplex >= 0
        vertices = np.zeros((q.shape[0], 3), dtype=int)
        weights = np.zeros((q.shape[0], 3))
        if inside.any():
            s = simplex[inside]
            transform = tri.transform[s]
            b = np.einsum("ijk,ik->ij", transform[:, :2], q[inside] - transform[:, 2])
            weights[inside] = np.column_stack([b, 1 - b.sum(axis=1)])
            vertices[inside] = tri.simplices[s]
            # (long-edged triangles bridge more than the footprints' spacing)
            corners = points[near][vertices[inside]]  # [n x 3 x 2]
            sides = np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2)
            long_edge = np.max(sides, axis=1) > max_edge_km
            keep = np.flatnonzero(inside)
            inside[keep[long_edge]] = False
        weights[~inside] = 0.0
        if method == "nearest":
            # (the nearest footprint in (along, cross) km, inside the same
            # support; not the triangle's largest-weight vertex, which can be
            # a farther one, by up to 16 km)
            weights[:] = 0.0
            vertices[:] = 0
            if inside.any():
                vertices[inside, 0] = tree.query(q[inside])[1]
                weights[inside, 0] = 1.0
        used = weights > 1e-12
        source = near[vertices]  # [n x 3] footprint indices
        for name, value in flat.items():
            v = value[source]  # [n x 3 x k]
            bad = np.any(np.isnan(v) & used[:, :, None], axis=1)
            total = np.sum(np.where(used[:, :, None], weights[:, :, None] * v, 0.0),
                           axis=1)
            total[bad | ~inside[:, None]] = np.nan
            out[name][query] = total
        if out_flags is not None:
            fv = flat_flags[source]  # [n x 3 x k]
            out_flags[query] = np.bitwise_or.reduce(
                np.where(used[:, :, None], fv, 0), axis=1)
        # outside the triangles: the nearest footprint, if close enough
        outside = np.flatnonzero(~inside)
        if outside.size and (extrapolate or edge > 0):
            dist, nearest = tree.query(q[outside])
            take = outside[dist <= edge] if not extrapolate else outside
            pick = near[nearest[dist <= edge]] if not extrapolate else near[nearest]
            for name, value in flat.items():
                out[name][query[take]] = value[pick]
            if out_flags is not None:
                out_flags[query[take]] = flat_flags[pick]
            extrapolated[query[take]] = True

    new_fields = {name: out[name].reshape((n_x, n_a) + shapes[name])
                  for name in flat}
    new_flags = (None if out_flags is None else
                 out_flags.reshape((n_x, n_a) + np.shape(flags)[2:]))
    spacing = (abs(new_cross[1] - new_cross[0]) if n_x > 1 else np.nan,
               abs(new_along[1] - new_along[0]) if n_a > 1 else np.nan)
    return {"lat": np.asarray(grid_lat), "lon": np.asarray(grid_lon),
            "fields": new_fields, "flags": new_flags, "cross": new_cross,
            "along": new_along, "spacing": spacing,
            "extrapolated": extrapolated.reshape(n_x, n_a), "track": track}


def _unit(lat, lon):
    """(x, y, z) of points on the unit sphere."""
    la, lo = np.deg2rad(lat), np.deg2rad(lon)
    return np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def _from_unit(x, y, z):
    """(lat, lon) degrees of the directions (x, y, z) (need not be unit)."""
    return (np.rad2deg(np.arctan2(z, np.hypot(x, y))), np.rad2deg(np.arctan2(y, x)))


def regular_levels(z, spacing=3.0):
    """Regular heights (km) every ``spacing`` from the lowest level of z up to the
    highest (as MATLAB)."""
    z = np.asarray(z, dtype=float).ravel()
    middle = float(np.median(z))
    if middle not in z:
        middle = float(z[np.argmin(np.abs(z - middle))])
    low, high = z.min() - middle, z.max() - middle
    return _matlab_colon(low, float(spacing), high) + middle


def interpolate_levels(z, values, new_z):
    """Values [..., level] on levels z (km), linearly onto new_z; NaN outside."""
    values = np.asarray(values, dtype=float)
    plan = _level_plan(z, new_z)
    if plan is None:  # heights not finite and distinct: the general route
        z = np.asarray(z, dtype=float).ravel()
        flat = values.reshape(-1, values.shape[-1])
        out = interpolate_profiles(np.broadcast_to(z, flat.shape), flat, new_z)
        return out.reshape(values.shape[:-1] + (np.size(new_z),))
    j, t, q, x0, x1, outside, enough = plan[:7]
    flat = values.reshape(-1, values.shape[-1])
    if len(plan) > 7:
        flat = flat[:, plan[7]]
    out = np.empty((flat.shape[0], q.size))
    block = 200_000  # columns at a time, to bound temporary memory
    for start in range(0, flat.shape[0], block):
        v = flat[start:start + block]
        v0, v1 = v[:, j], v[:, j + 1]
        with np.errstate(invalid="ignore"):
            r = (1 - t) * v0 + t * v1
        r = np.where(v0 == v1, v0, r)
        r = np.where(q == x0, v0, np.where(q == x1, v1, r))
        r[:, outside] = np.nan
        if not enough:
            r[...] = np.nan
        out[start:start + block] = r
    return out.reshape(values.shape[:-1] + (q.size,))


def interpolate_level_flags(z, flags, new_z):
    """Flags [..., level] carried to new_z: OR of the levels with non-zero weight; none
    outside."""
    flags = np.asarray(flags)
    plan = _level_plan(z, new_z)
    if plan is None:
        raise ValueError("Flags need finite, distinct heights.")
    j, t, q, x0, x1, outside, enough = plan[:7]
    flat = flags.reshape(-1, flags.shape[-1])
    if len(plan) > 7:
        flat = flat[:, plan[7]]
    use0 = (t != 1) & ~outside
    use1 = (t != 0) & ~outside
    out = (np.where(use0, flat[:, j], 0) | np.where(use1, flat[:, j + 1], 0))
    return out.astype(flags.dtype).reshape(flags.shape[:-1] + (q.size,))


def _level_plan(z, new_z):
    """Intervals and weights from z to new_z (matlab_compat.interp1 rules); None if
    heights not finite and distinct."""
    z = np.asarray(z, dtype=float).ravel()
    q = np.asarray(new_z, dtype=float).ravel()
    if not np.all(np.isfinite(z)) or np.unique(z).size != z.size:
        return None
    order = np.argsort(z, kind="stable")
    x = z[order]
    n = x.size
    m = max(n, 2)
    j = np.clip((x[:, None] <= q[None, :]).sum(axis=0) - 1, 0, m - 2)
    x0, x1 = x[j], x[j + 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        t = (q - x0) / (x1 - x0)
    outside = (q < x[0]) | (q > x[-1]) | np.isnan(q)
    plan = (j, t, q, x0, x1, outside, n > 2)
    if not np.array_equal(order, np.arange(n)):
        plan = plan + (order,)
    return plan


def _axis_weights(grid, q, method, extrapolate):
    """Cell index and weights along one axis, as RegularGridInterpolator."""
    i = np.clip(np.searchsorted(grid, q) - 1, 0, grid.size - 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        y = (q - grid[i]) / (grid[i + 1] - grid[i])
    outside = (q < grid[0]) | (q > grid[-1])
    if method == "nearest":
        i = np.where(y <= 0.5, i, i + 1)
        w = [np.ones_like(y)]
        idx = [i]
    else:
        w = [1 - y, y]
        idx = [i, i + 1]
    if not extrapolate:
        w = [np.where(outside, np.nan, wk) for wk in w]
    return idx, w


def _scan_weights(cross, q, method, extrapolate, cross_edge, block=512):
    """Cells and weights ([q x scans] each) of q in each scan's own increasing
    cross-track distances cross [positions x scans], as _axis_weights; and
    [q x scans] near (within cross_edge, per scan, of the scan's edge: the edge
    value) and outside (beyond the scan's edge).
    """
    n_p, n_s = cross.shape
    lo, hi = np.nanmin(cross, axis=0), np.nanmax(cross, axis=0)
    query = np.broadcast_to(np.asarray(q, dtype=float)[:, None], (np.size(q), n_s))
    outside = (query < lo) | (query > hi)
    near = np.zeros(query.shape, dtype=bool)
    if extrapolate is None and np.any(np.asarray(cross_edge) > 0):
        edge = np.broadcast_to(cross_edge, (n_s,))
        near = outside & (query >= lo - edge) & (query <= hi + edge)
        query = np.where(near, np.clip(query, lo, hi), query)
    if extrapolate == "nearest":
        query = np.clip(query, lo, hi)
    i = np.empty(query.shape, dtype=np.intp)
    for start in range(0, n_s, block):  # (searchsorted, per scan)
        part = slice(start, start + block)
        i[:, part] = np.sum(cross[:, None, part] < query[None, :, part], axis=0)
    i = np.clip(i - 1, 0, n_p - 2)
    scans = np.arange(n_s)[None, :]
    low = cross[i, scans]
    with np.errstate(invalid="ignore", divide="ignore"):
        y = (query - low) / (cross[i + 1, scans] - low)
    beyond = (query < lo) | (query > hi)
    if method == "nearest":
        idx, w = [np.where(y <= 0.5, i, i + 1)], [np.ones_like(y)]
    else:
        idx, w = [i, i + 1], [1 - y, y]
    if extrapolate != "linear":
        w = [np.where(beyond, np.nan, wk) for wk in w]
    return (idx, w), near, outside


def _apply_scan_weights(value, scan_w, along_w):
    """Interpolate across each scan with its own cells and weights, then along
    track (_apply_weights); a corner with zero weight adds nothing."""
    ix, wx = scan_w
    extra = (None,) * (value.ndim - 2)
    scans = np.arange(value.shape[1])[None, :]
    across = None
    for a, w in zip(ix, wx, strict=True):
        w = w[(...,) + extra]
        with np.errstate(invalid="ignore"):
            term = np.where(w == 0, 0.0, value[a, scans] * w)
        across = term if across is None else across + term
    n_x = across.shape[0]
    return _apply_weights(across, (([np.arange(n_x)], [np.ones(n_x)]), along_w))


def _apply_scan_flags(flags, scan_w, along_w):
    """OR of the flags of every input point with a non-zero weight (per scan
    across, then along track)."""
    ix, wx = scan_w
    extra = (None,) * (flags.ndim - 2)
    scans = np.arange(flags.shape[1])[None, :]
    across = np.zeros((ix[0].shape[0],) + flags.shape[1:], dtype=flags.dtype)
    for a, w in zip(ix, wx, strict=True):
        used = (np.nan_to_num(w) != 0)[(...,) + extra]
        across |= np.where(used, flags[a, scans], 0).astype(flags.dtype)
    n_x = across.shape[0]
    return _apply_flags(across, (([np.arange(n_x)], [np.ones(n_x)]), along_w))


def _apply_weights(value, axes, block=1024):
    """Interpolate with per-axis cells and weights, in blocks of output rows."""
    (ix, wx), (iy, wy) = axes
    extra = (None,) * (value.ndim - 2)
    n_a = iy[0].size
    out = np.empty((ix[0].size, n_a) + value.shape[2:])
    for start in range(0, n_a, block):
        part = slice(start, start + block)
        acc = None
        for a, wxa in zip(ix, wx, strict=True):
            for b, wyb in zip(iy, wy, strict=True):
                weight = (wxa[:, None] * wyb[None, part])[(...,) + extra]
                # a corner with zero weight adds nothing, even if it is NaN
                # (as the flags, _apply_flags; MATLAB's griddedInterpolant
                # spreads the NaN: Q14)
                with np.errstate(invalid="ignore"):
                    term = np.where(weight == 0, 0.0,
                                    value[np.ix_(a, b[part])] * weight)
                acc = term if acc is None else acc + term
        out[:, part] = acc
    return out


def _apply_flags(flags, axes, block=1024):
    """OR of the flags of every input point with a non-zero weight (in blocks)."""
    (ix, wx), (iy, wy) = axes
    extra = (None,) * (flags.ndim - 2)
    n_a = iy[0].size
    out = np.zeros((ix[0].size, n_a) + flags.shape[2:], dtype=flags.dtype)
    for start in range(0, n_a, block):
        part = slice(start, start + block)
        for a, wxa in zip(ix, wx, strict=True):
            for b, wyb in zip(iy, wy, strict=True):
                used = ((np.nan_to_num(wxa[:, None]) != 0)
                        & (np.nan_to_num(wyb[None, part]) != 0))
                picked = flags[np.ix_(a, b[part])]
                out[:, part] |= np.where(used[(...,) + extra], picked, 0).astype(
                    flags.dtype)
    return out


def _deg2km(deg):
    """Degrees of arc to km, as MATLAB deg2km on the default sphere."""
    return np.deg2rad(np.asarray(deg, dtype=float)) * EARTH_RADIUS_KM


def _matlab_round(x):
    """MATLAB round: halves away from zero."""
    return int(np.sign(x) * np.floor(abs(x) + 0.5))


def _matlab_linspace(low, high, n):
    """MATLAB linspace: n points from low to high, both ends exact."""
    if n < 2:
        return np.array([high], dtype=float)
    out = low + np.arange(n) * ((high - low) / (n - 1))
    out[-1] = high
    return out


def _matlab_colon(low, step, high):
    """MATLAB low:step:high for step > 0; the last point kept within 2 eps of high."""
    if step <= 0 or high < low:
        return np.empty(0)
    tol = 2 * np.finfo(float).eps * max(abs(low), abs(high)) / step
    n = int(np.floor((high - low) / step + tol))
    return low + step * np.arange(n + 1)


def _centred_colon(low, step, high):
    """middle + step * (-k..k) with the largest k inside [low, high] (ends clipped)."""
    if step <= 0 or high < low:
        return np.empty(0)
    middle = 0.5 * (low + high)
    tol = 2 * np.finfo(float).eps * max(abs(low), abs(high)) / step
    k = int(np.floor(0.5 * (high - low) / step + tol))
    return np.clip(middle + step * np.arange(-k, k + 1), low, high)
