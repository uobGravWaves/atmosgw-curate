"""Ern-style planetary-wave and tide background for ``detrend(ds, "ern18")``.

After Ern et al. (2018, ESSD 10, 857, https://doi.org/10.5194/essd-10-857-2018,
sect. 3.2; method of Ern et al. 2011, https://doi.org/10.1029/2011JD015821): at
each latitude and height, zonal waves 0 to ``max_wave`` with periods of
``min_period_days`` or longer are fitted in longitude and time over a
``window_days`` window centred on each day (a 2-D longitude-time spectrum); then,
from what is left, stationary zonal waves 0 to ``max_wave`` are fitted
separately to ascending and descending orbit legs over ``tide_window_days``
(tides: for a slowly precessing orbit they are fixed in longitude on each leg);
then, in each profile, the strongest oscillation with vertical wavelength
``long_vertical_km`` or longer is removed. Modes of ``temperature_pw``:
planetary waves (with the zonal mean), tides, long vertical.

Ours, not from the paper (UNVERIFIED as Ern's choices):
- all modes of a window are fitted together by weighted least squares, with the
  Hindley23 Gaussian weights in latitude and height (``fwhm``) and none in time;
  frequencies are multiples of 1 / ``window_days`` (Mathew et al. 2026, AMT 19,
  949, https://doi.org/10.5194/amt-19-949-2026, fit all modes together on
  irregular sampling; GLOFI is this family);
- a small ridge (``RIDGE`` x mean diagonal) keeps fits with poor longitude-time
  coverage (e.g. SABER yaw) finite; fits with no data within half a day of the
  centre, or fewer than two points per unknown, are NaN;
- the tide window (5 days) is GLOFI's: Ern et al. 2018 do not give one;
- the long-vertical step fits A cos(2 pi z / L) + B sin(2 pi z / L) to each
  profile's residual for L from ``long_vertical_km`` to 5 times that (33 steps,
  geometric) and removes the largest; the paper does not say how the
  oscillation is found. This step is not linear in the data.
- an observation uses the fits centred on its own day (12:00 UTC).
"""

import warnings

import numpy as np
from scipy.linalg.lapack import dpotrf as _potrf
from scipy.linalg.lapack import dpotrs as _potrs

from atmosgw.curate.analysis import _fit_threads
from atmosgw.curate.analysis import _pw_hindley23 as _hindley
from atmosgw.curate.analysis._fit_threads import limited

DEFAULTS = {"window_days": 31.0, "max_wave": 6, "min_period_days": 2.0,
            "tides": True, "tide_window_days": 5.0, "long_vertical_km": 40.0,
            "fwhm": (4.0, 2.0)}  # degrees latitude, km
RIDGE = 1e-6
MAX_GAP_MINUTES = 10.0  # neighbouring profiles further apart do not set the leg
LONG_STEPS = 33
CHUNK_DAYS = 32  # days whose planetary fits are made together (memory ~1 GB)
_DAY = _hindley._DAY
_REACH = _hindley._REACH
LATITUDES = _hindley.LATITUDES
MODES = ("planetary_waves", "tides", "long_vertical")
# raise by one whenever a change here alters the fitted values: fit files
# (detrend save_fit) with another number are refused
FIT_VERSION = 1


def check_options(options, instrument=None):
    """The options with defaults filled in, checked."""
    given = dict(options or {})
    unknown = set(given) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown options {sorted(unknown)} for 'ern18'; known: "
                         f"{', '.join(DEFAULTS)}.")
    o = {**DEFAULTS, **given}
    for name in ("window_days", "min_period_days", "tide_window_days"):
        o[name] = float(o[name])
        if not np.isfinite(o[name]) or o[name] <= 0:
            raise ValueError(f"ern18: {name} must be > 0.")
    if isinstance(o["max_wave"], bool) or int(o["max_wave"]) != o["max_wave"] \
            or o["max_wave"] < 0:
        raise ValueError("ern18: max_wave must be a whole number >= 0.")
    o["max_wave"] = int(o["max_wave"])
    if o["min_period_days"] > o["window_days"]:
        raise ValueError("ern18: min_period_days must not exceed window_days.")
    o["tides"] = bool(o["tides"])
    if o["long_vertical_km"] is not None:
        o["long_vertical_km"] = float(o["long_vertical_km"])
        if not o["long_vertical_km"] > 0:
            raise ValueError("ern18: long_vertical_km must be > 0, or None (off).")
    fwhm = tuple(float(x) for x in o["fwhm"])
    if len(fwhm) != 2 or not all(np.isfinite(x) and x > 0 for x in fwhm):
        raise ValueError("ern18: fwhm must be two positive numbers: degrees "
                         "latitude, km.")
    o["fwhm"] = fwhm
    if o["tides"] and instrument == "GNSS":
        raise ValueError("'ern18' removes tides by orbit leg, which GNSS "
                         "occultations do not have: pass tides=False.")
    return o


# basis: (wave n, frequency index k, cos 0 / sin 1); phase n lon - 2 pi k t / window


def basis(max_wave, max_k):
    """[unknowns x 3] (n, k, sin): wave 0 with k >= 0 (sin of k = 0 dropped),
    waves >= 1 with k from -max_k to max_k."""
    rows = [(0, 0, 0)]
    rows += [(0, k, s) for k in range(1, max_k + 1) for s in (0, 1)]
    rows += [(n, k, s) for n in range(1, max_wave + 1)
             for k in range(-max_k, max_k + 1) for s in (0, 1)]
    return np.array(rows)


class _Gram:
    """Builds weighted normal equations for a basis from sums of
    exp(i (N lon - w_K t)), N and K over all sums and differences."""

    def __init__(self, terms):
        self.terms = terms
        n, k, s = terms.T
        self.max_n, self.max_k = int(n.max()), int(np.abs(k).max())
        dn, dk = n[:, None] - n, k[:, None] - k
        sn, sk = n[:, None] + n, k[:, None] + k
        rows, cols = 4 * self.max_n + 1, 4 * self.max_k + 1
        minus = (dn + 2 * self.max_n) * cols + dk + 2 * self.max_k
        plus = (sn + 2 * self.max_n) * cols + sk + 2 * self.max_k
        # gram = (sign_a table[a] + sign_b table[b]) / 2, table = [real, imag]
        # parts of the sums (flattened): cos cos = (Re- + Re+), sin sin =
        # (Re- - Re+), cos sin = (Im+ - Im-), sin cos = (Im+ + Im-)
        si, sj = s[:, None] == 1, s[None, :] == 1
        size = rows * cols
        mixed = si != sj
        self.a = np.where(mixed, plus + size, minus)
        self.b = np.where(mixed, minus + size, plus)
        self.sign_b = np.where(~mixed, np.where(si, -1.0, 1.0),
                               np.where(si, 1.0, -1.0))
        self.rhs = (n, k + self.max_k, s)
        self.lower = None

    def tables(self, w, wy, e_lon, e_time, lower=False):
        """Sums for one fit: (gram [unknowns x unknowns], right side [unknowns]).
        e_lon: exp(i N lon) for N = 0..2 max_n; e_time: exp(-i w_K t) for K =
        -2 max_k..2 max_k (points x ...)."""
        pos = (e_lon * w[:, None]).T @ e_time  # N >= 0
        k0 = 2 * self.max_k - self.max_k
        right = (e_lon[:, :self.max_n + 1] * wy[:, None]).T @ e_time[
            :, k0:k0 + 2 * self.max_k + 1]
        gram, vector = self.assemble_many(pos[None], right[None], lower)
        return gram[0], vector[0]

    def assemble(self, pos, right):
        """(gram, right side) from pos = sums of w exp(i (N lon - w_K t)), N =
        0..2 max_n, K = -2 max_k..2 max_k, and right = sums of w y exp(...), N =
        0..max_n, K = -max_k..max_k."""
        gram, vector = self.assemble_many(pos[None], right[None])
        return gram[0], vector[0]

    def assemble_many(self, pos, right, lower=False):
        """assemble for a stack of fits: pos [fit x N x K], right [fit x n x k];
        lower: fill only the lower triangle of the grams (zeros above)."""
        full = np.empty((pos.shape[0], 4 * self.max_n + 1, pos.shape[2]),
                        dtype=complex)
        full[:, 2 * self.max_n:] = pos
        # T(-N, -K) = conj T(N, K)
        full[:, :2 * self.max_n] = np.conj(pos[:, :0:-1, ::-1])
        table = np.concatenate([full.real.reshape(len(pos), -1),
                                full.imag.reshape(len(pos), -1)], axis=1)
        n, k, s = self.rhs
        vector = np.where(s == 0, right[:, n, k].real, right[:, n, k].imag)
        if not lower:
            return 0.5 * (table[:, self.a] + self.sign_b * table[:, self.b]), vector
        # the lower triangle only (all _solve reads)
        if self.lower is None:
            i, j = np.tril_indices(len(self.terms))
            self.lower = (i * len(self.terms) + j, self.a[i, j], self.b[i, j],
                          self.sign_b[i, j])
        flat, a, b, sign = self.lower
        gram = np.zeros((len(pos), len(self.terms) ** 2))
        gram[:, flat] = 0.5 * (np.take(table, a, axis=1)
                               + sign * np.take(table, b, axis=1))
        return gram.reshape(len(pos), len(self.terms), -1), vector


def _solve(grams, vectors):
    """Ridge-regularised solutions, [fits x unknowns]; only the lower triangle of
    each gram is read. Fitting serially (one worker, _fit_threads.workers), by
    Cholesky factorisation (the grams are symmetric and, with the ridge,
    positive definite), about twice as fast as LU; in parallel by LU
    (numpy.linalg.solve), as scipy's LAPACK calls hold Python's lock and would
    run one at a time. The two agree to rounding. A gram that does not
    factorise (rounding, on the edge of singular) is solved by LU."""
    size = grams.shape[-1]
    diagonal = np.arange(size)
    if _fit_threads.workers() > 1:
        full = grams + np.swapaxes(np.tril(grams, -1), 1, 2)
        scale = full[:, diagonal, diagonal].sum(1) / size
        full[:, diagonal, diagonal] += (RIDGE * scale)[:, None]
        return np.linalg.solve(full, vectors[..., None])[..., 0]
    grams = np.array(grams, dtype=float)  # (a copy: changed in place below)
    scale = grams[:, diagonal, diagonal].sum(1) / size
    grams[:, diagonal, diagonal] += (RIDGE * scale)[:, None]
    out = np.empty(vectors.shape)
    for i in range(len(grams)):
        # grams[i].T is Fortran-ordered, with the lower triangle as its upper
        factor, info = _potrf(grams[i].T, lower=False, overwrite_a=True,
                              clean=False)
        if info == 0:
            out[i], info = _potrs(factor, vectors[i], lower=False)
        if info != 0:
            g = np.tril(grams[i]) + np.tril(grams[i], -1).T
            out[i] = np.linalg.solve(g, vectors[i])
    return out


def _points(ds):
    """Finite points: (lat, lon radians, alt, temperature, time datetime64, index
    into the flattened arrays)."""
    lat, lon, alt, temp = (np.asarray(ds[n].values, dtype=float).ravel() for n in
                           ("latitude", "longitude", "altitude", "temperature"))
    time = np.broadcast_to(ds.time.values, ds.latitude.shape).ravel()
    ok = np.flatnonzero(np.isfinite(lat + lon + alt + temp) & ~np.isnat(time))
    return lat[ok], np.deg2rad(lon[ok]), alt[ok], temp[ok], time[ok], ok


def orbit_legs(ds):
    """[profile] 0 ascending, 1 descending, from the latitude change between
    neighbouring profiles in time (within MAX_GAP_MINUTES); -1 if unknown."""
    lat = np.asarray(ds.latitude.values, dtype=float)
    time = np.asarray(ds.time.values)
    if time.ndim == 2:
        time = time[np.arange(time.shape[0]), np.argmax(~np.isnat(time), axis=1)]
    with np.errstate(all="ignore"):
        middle = np.nanmedian(lat, axis=1) if lat.ndim == 2 else lat
    legs = np.full(middle.size, -1)
    good = np.flatnonzero(np.isfinite(middle) & ~np.isnat(time))
    if good.size < 2:
        return legs
    order = good[np.argsort(time[good], kind="stable")]
    t = (time[order] - time[order[0]]) / np.timedelta64(1, "m")
    y = middle[order]
    gap = np.diff(t)
    slope = np.full(order.size, np.nan)
    near = gap <= MAX_GAP_MINUTES
    forward = np.where(near, np.diff(y), np.nan)
    both = np.vstack([np.r_[np.nan, forward], np.r_[forward, np.nan]])
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # (no neighbour: NaN)
        slope = np.nanmean(both, axis=0)
    known = np.isfinite(slope) & (slope != 0)
    legs[order[known]] = (slope[known] < 0).astype(int)
    return legs


def _profile_times(ds):
    """[profile] the first valid time of each profile."""
    time = np.asarray(ds.time.values)
    if time.ndim == 2:
        time = time[np.arange(time.shape[0]), np.argmax(~np.isnat(time), axis=1)]
    return time


def fit_day(ctx, centre, heights, o, legs=None, planetary=None):
    """Fits centred on centre (datetime64) to the points ctx (from _points); legs:
    each point's orbit leg (needed for tides); planetary: that day's planetary fit
    if already made (_fit_planetary_days). Returns (planetary [latitude x height x
    unknowns], tides [latitude x height x 2 legs x unknowns] or None, terms, tide
    terms)."""
    lat, lon, alt, temp, time, index = ctx
    days = (time - centre) / _DAY
    max_k = int(np.floor(o["window_days"] / o["min_period_days"] + 1e-9))
    terms = basis(o["max_wave"], max_k)
    tide_terms = basis(o["max_wave"], 0)
    omega = 2 * np.pi / o["window_days"]
    std = np.asarray(o["fwhm"]) / 2.355
    reach = np.asarray(o["fwhm"]) * _REACH
    shape = (LATITUDES.size, heights.size)
    if planetary is None:
        planetary = np.full(shape + (len(terms),), np.nan)
        inside = np.flatnonzero(np.abs(days) <= o["window_days"] / 2)
        _fit_grid(_Gram(terms), planetary, lat, lon, alt, temp, days, inside,
                  heights, std, reach, omega, current=np.abs(days) <= 0.5)
    if not o["tides"]:
        return planetary, None, terms, tide_terms
    # tides: stationary waves on what the planetary waves leave, per leg
    near = np.flatnonzero(np.abs(days) <= o["tide_window_days"] / 2)
    left = temp.copy()
    left[near] -= _evaluate(planetary, terms, lat[near], lon[near], alt[near],
                            days[near], heights, omega)
    tides = np.full(shape + (2, len(tide_terms)), np.nan)
    tide_gram = _Gram(tide_terms)
    for leg in (0, 1):
        q = near[(legs[near] == leg) & np.isfinite(left[near])]
        _fit_grid(tide_gram, tides[:, :, leg], lat, lon, alt, left, days, q,
                  heights, std, reach, 0.0, current=np.abs(days) <= 0.5)
    return planetary, tides, terms, tide_terms


def _shared_sums(o):
    """Whether the planetary sums can be shared between days: the window is an
    odd whole number of days, so each window is whole days (centres at 12:00)."""
    half = o["window_days"] / 2 - 0.5
    return abs(half - round(half)) < 1e-9 and half >= 0


def _fit_planetary_days(ctx, out_days, heights, o):
    """The planetary fits of fit_day for several days (datetime64[D], sorted) at
    once, [day x latitude x height x unknowns]: the same fits, but the sums over
    each day's points are made once and added up, phase-shifted, for every window
    holding that day (only with _shared_sums). A point exactly at midnight is in
    one more window than the rest of its day, so is summed apart.

    The points must lie on a few levels (gridded data): the sums are made per
    level and then weighted to each fit height (_level_weights), which gives the
    sums of fit_day to rounding. Latitudes are fitted in parallel
    (_fit_threads.workers)."""
    lat, lon, alt, temp, time, _ = ctx
    max_k = int(np.floor(o["window_days"] / o["min_period_days"] + 1e-9))
    terms = basis(o["max_wave"], max_k)
    gram = _Gram(terms)
    unknowns = len(terms)
    omega = 2 * np.pi / o["window_days"]
    std = np.asarray(o["fwhm"]) / 2.355
    reach = np.asarray(o["fwhm"]) * _REACH
    half = int(round(o["window_days"] / 2 - 0.5))  # whole days each side
    origin = out_days[0].astype("datetime64[us]")
    wanted = ((out_days - out_days[0]) // np.timedelta64(1, "D")).astype(int)
    # x: microseconds from 00:00 of the first day; day m and midnight flag
    micro = (time - origin) // np.timedelta64(1, "us")
    day_us = _DAY // np.timedelta64(1, "us")
    m = micro // day_us
    edge = micro % day_us == 0
    low = wanted[0] - half
    n_days = wanted[-1] + 2 * half + 2 - wanted[0]
    b = m - low  # slot 2 b (+ 1 at midnight)
    use = np.flatnonzero((b >= 0) & ((b < n_days - 1) | (edge & (b < n_days))))
    slot = 2 * b + edge
    days = (time - (origin + _DAY // 2)) / _DAY  # from the first centre
    levels, level = _on_levels(alt[use], heights)
    point_level = np.full(alt.size, -1)
    point_level[use] = level
    weights = _level_weights(levels, heights, std[1], reach[1])
    n_slots, n_h = 2 * n_days, heights.size
    out = np.full((wanted.size, LATITUDES.size, n_h, unknowns), np.nan)
    dims = (gram.max_n, gram.max_k)
    k0 = gram.max_k

    def one_latitude(i_lat):
        lat_0 = LATITUDES[i_lat]
        q = use[np.abs(lat[use] - lat_0) < reach[0]]
        if q.size < 2 * unknowns:
            return
        sums = _slot_sums(q, slot[q], point_level[q], n_slots, levels.size,
                          (lat[q] - lat_0) ** 2 / (2 * std[0] ** 2), lon, days,
                          temp, omega, dims, weights)
        # slot 2 b is day b, slot 2 b + 1 the midnight starting it; a window
        # holds days first..last and midnights first..last + 1, so is the sum
        # of days + their midnights, from cumulative sums, and one midnight
        sums = [x.reshape((n_days, 2) + x.shape[1:]) for x in sums]
        pos, right, count, n_slice, n_used = sums
        cum = [np.cumsum(np.concatenate([np.zeros((1,) + x.shape[2:], x.dtype),
                                         x[:, 0] + x[:, 1]]), axis=0)
               for x in sums]

        def window(i, first):
            last = first + 2 * half  # last day
            return cum[i][last + 1] - cum[i][first] + sums[i][last + 1, 1]

        for i_day, j in enumerate(wanted):
            first = j - half - low  # this window's first day
            if window(2, first) < 2 * unknowns:
                continue
            d = j - low
            now = n_used[d, 0] + n_used[d, 1] + n_used[d + 1, 1]
            good = ((window(3, first) >= 2 * unknowns)
                    & (window(4, first) >= 2 * unknowns)
                    & (now >= _hindley.MIN_POINTS))
            used = np.flatnonzero(good)
            if not used.size:
                continue
            shift_pos = np.exp(1j * omega * np.arange(-2 * k0, 2 * k0 + 1) * j)
            shift_right = np.exp(1j * omega * np.arange(-k0, k0 + 1) * j)
            p = window(0, first)[used] * shift_pos
            r = window(1, first)[used] * shift_right
            for start in range(0, used.size, 16):
                part = slice(start, start + 16)
                g, v = gram.assemble_many(p[part], r[part], lower=True)
                out[i_day, i_lat, used[part]] = _solve(g, v)

    _fit_threads.run_parallel(one_latitude, range(LATITUDES.size))
    return out


def _level_weights(levels, heights, std, reach):
    """How the sums per data level make the sums per fit height: (cuts [class],
    lifts [height x level x tier]). A point at level l counts at fit height h
    with weight exp(-w_lat - dz^2 / 2 std^2), dz = levels[l] - heights[h], if
    that is above MIN_WEIGHT and h - reach <= levels[l] < h + reach (as fit_day).
    The cut depends on the point's w_lat and on dz^2 only: with the distinct
    dz^2 (classes, ascending) a point is kept by the classes up to its tier, so
    the points are summed per level and tier, and a tier's sums count at height
    h with exp(-dz^2 / 2 std^2) if the tier reaches the class of (h, l)."""
    dz = levels[None, :] - heights[:, None]
    inside = (dz >= -reach) & (dz < reach)
    square = np.round(dz ** 2, 9)
    classes = np.unique(square[inside])
    which = np.searchsorted(classes, square)
    lifts = np.zeros(dz.shape + (classes.size,))
    for tier in range(classes.size):
        lifts[..., tier] = np.where(inside & (which <= tier),
                                    np.exp(-dz ** 2 / (2 * std ** 2)), 0.0)
    return classes / (2 * std ** 2), lifts


def _on_levels(alt, heights):
    """(levels, [point] level index) if the points lie on few levels (gridded
    data), else None."""
    levels, level = np.unique(np.round(alt, 6), return_inverse=True)
    if levels.size > max(64, 4 * heights.size):
        return None
    return levels, level


def _slot_sums(q, slot, level, n_slots, n_levels, w_lat, lon, days, temp, omega,
               dims, weights):
    """Sums of the points q (slot, level and latitude weight term w_lat each) per
    slot and fit height: pos [slot x height x N x K] of w exp(i (N lon - w_K t)),
    N = 0..2 max_n, K = -2 max_k..2 max_k; right [slot x height x n x k] of w y
    exp(...), n = 0..max_n, k = -max_k..max_k; count [slot] points; n_slice [slot
    x height] points within reach of the height; n_used [slot x height] points of
    weight above MIN_WEIGHT (weights: _level_weights)."""
    cut, lifts = weights
    max_n, max_k = dims
    n_h, _, n_tiers = lifts.shape
    tier = (np.exp(-w_lat[:, None] - cut) > _hindley.MIN_WEIGHT).sum(1)
    flat = slot * n_levels + level
    count = np.bincount(slot, minlength=n_slots)
    per_level = np.bincount(flat, minlength=n_slots * n_levels).reshape(n_slots, -1)
    n_slice = per_level @ (lifts.sum(-1) > 0).T.astype(int)
    some = np.flatnonzero(tier)  # points with some weight
    group = level[some] * n_tiers + tier[some] - 1  # (level, tier)
    flat_lifts = lifts.reshape(n_h, -1)
    per_tier = np.bincount(slot[some] * (n_levels * n_tiers) + group,
                           minlength=n_slots * n_levels * n_tiers)
    n_used = per_tier.reshape(n_slots, -1) @ (flat_lifts > 0).T.astype(int)
    pos = np.zeros((n_slots, n_h, 2 * max_n + 1, 4 * max_k + 1), dtype=complex)
    right = np.zeros((n_slots, n_h, max_n + 1, 2 * max_k + 1), dtype=complex)
    if not some.size:
        return pos, right, count, n_slice, n_used
    p = q[some]
    f = np.exp(-w_lat[some])
    key = slot[some] * (n_levels * n_tiers) + group
    order = np.argsort(key, kind="stable")
    key = key[order]
    rank = np.arange(key.size) - np.searchsorted(key, key)
    by_slot = np.searchsorted(key // (n_levels * n_tiers), np.arange(n_slots + 1))
    columns = slice(max_k, 3 * max_k + 1)
    for i_slot in np.flatnonzero(np.diff(by_slot)):
        part = slice(by_slot[i_slot], by_slot[i_slot + 1])
        s, g, rk = order[part], key[part] % (n_levels * n_tiers), rank[part]
        e_lon = _powers(lon[p[s]], 0, 2 * max_n) * f[s, None]
        e_time = _powers(-omega * days[p[s]], -2 * max_k, 2 * max_k)
        e_right = e_lon[:, :max_n + 1] * temp[p[s]][:, None]
        size = (n_levels * n_tiers, rk.max() + 1)
        a = np.zeros(size + (e_lon.shape[1],), dtype=complex)
        r = np.zeros(size + (e_right.shape[1],), dtype=complex)
        b = np.zeros(size + (e_time.shape[1],), dtype=complex)
        a[g, rk], r[g, rk], b[g, rk] = e_lon, e_right, e_time
        sums_p = np.matmul(a.transpose(0, 2, 1), b)  # [group x N x K]
        sums_r = np.matmul(r.transpose(0, 2, 1), b[:, :, columns])
        pos[i_slot] = _real_times(flat_lifts, sums_p.reshape(size[0], -1)
                                  ).reshape(pos.shape[1:])
        right[i_slot] = _real_times(flat_lifts, sums_r.reshape(size[0], -1)
                                    ).reshape(right.shape[1:])
    return pos, right, count, n_slice, n_used


def _real_times(real, z):
    """real [a x b] @ z [b x c] complex, without making real complex."""
    z = np.ascontiguousarray(z)
    return (real @ z.view(float)).view(complex)


def _fit_grid(gram, out, lat, lon, alt, temp, days, use, heights, std, reach,
              omega, current):
    """Fill out [latitude x height x unknowns] with fits to the points use; per
    level (_slot_sums) for gridded data, else point by point."""
    on_levels = _on_levels(alt[use], heights)
    if on_levels is None:
        return _fit_grid_points(gram, out, lat, lon, alt, temp, days, use, heights,
                                std, reach, omega, current)
    levels, level = on_levels
    weights = _level_weights(levels, heights, std[1], reach[1])
    unknowns = len(gram.terms)
    slot = current[use].astype(int)  # 1: in the current day

    def one_latitude(i_lat):
        lat_0 = LATITUDES[i_lat]
        inside = np.flatnonzero(np.abs(lat[use] - lat_0) < reach[0])
        if inside.size < 2 * unknowns:
            return
        q = use[inside]
        pos, right, _, n_slice, n_used = _slot_sums(
            q, slot[inside], level[inside], 2, levels.size,
            (lat[q] - lat_0) ** 2 / (2 * std[0] ** 2), lon, days, temp, omega,
            (gram.max_n, gram.max_k), weights)
        good = ((n_slice.sum(0) >= 2 * unknowns) & (n_used.sum(0) >= 2 * unknowns)
                & (n_used[1] >= _hindley.MIN_POINTS))
        used = np.flatnonzero(good)
        pos, right = pos.sum(0)[used], right.sum(0)[used]
        for start in range(0, used.size, 16):
            part = slice(start, start + 16)
            g, v = gram.assemble_many(pos[part], right[part], lower=True)
            out[i_lat, used[part]] = _solve(g, v)

    _fit_threads.run_parallel(one_latitude, range(LATITUDES.size))


def _fit_grid_points(gram, out, lat, lon, alt, temp, days, use, heights, std,
                     reach, omega, current):
    """_fit_grid for points on many heights (not gridded), height by height."""
    unknowns = len(gram.terms)
    n_lon = np.arange(2 * gram.max_n + 1)
    k_time = np.arange(-2 * gram.max_k, 2 * gram.max_k + 1)

    def one_latitude(i_lat):
        lat_0 = LATITUDES[i_lat]
        q = use[np.abs(lat[use] - lat_0) < reach[0]]
        if q.size < 2 * unknowns:
            return
        q = q[np.argsort(alt[q], kind="stable")]
        z = alt[q]
        w_lat = (lat[q] - lat_0) ** 2 / (2 * std[0] ** 2)
        e_lon = _powers(lon[q], 0, n_lon[-1])
        e_time = _powers(-omega * days[q], k_time[0], k_time[-1])
        first = np.searchsorted(z, heights - reach[1])
        last = np.searchsorted(z, heights + reach[1])
        used, grams, vectors = [], [], []
        for i_z in np.flatnonzero(last - first >= 2 * unknowns):
            s = slice(first[i_z], last[i_z])
            w = np.exp(-w_lat[s] - (z[s] - heights[i_z]) ** 2 / (2 * std[1] ** 2))
            w[w <= _hindley.MIN_WEIGHT] = 0
            if (np.count_nonzero(w) < 2 * unknowns
                    or np.count_nonzero(w[current[q[s]]]) < _hindley.MIN_POINTS):
                continue
            g, v = gram.tables(w, w * temp[q[s]], e_lon[s], e_time[s], lower=True)
            used.append(i_z)
            grams.append(g)
            vectors.append(v)
            if len(grams) == 16:
                out[i_lat, used] = _solve(np.array(grams), np.array(vectors))
                used, grams, vectors = [], [], []
        if grams:
            out[i_lat, used] = _solve(np.array(grams), np.array(vectors))

    _fit_threads.run_parallel(one_latitude, range(LATITUDES.size))


def _evaluate(coefficients, terms, lat, lon, alt, days, heights, omega):
    """The fitted field at points: coefficients [latitude x height x unknowns]
    interpolated bilinearly (NaN if a weighted corner is NaN), times the basis."""
    out = np.full(lat.size, np.nan)
    row = np.interp(alt, heights, np.arange(heights.size), np.nan, np.nan)
    column = np.interp(lat, LATITUDES, np.arange(LATITUDES.size), np.nan, np.nan)
    n, k, s = terms.T
    k_low = k.min()
    # a cos(phase) + b sin(phase) = Re((a - i b) exp(i phase)), phase = n lon -
    # omega k t: the coefficients as complex amplitudes [lat x height x n x k]
    table = np.zeros(coefficients.shape[:2] + (n.max() + 1, k.max() - k_low + 1),
                     dtype=complex)
    np.add.at(table, (slice(None), slice(None), n, k - k_low),
              np.where(s == 0, 1.0, -1j) * coefficients)
    inside = np.flatnonzero(np.isfinite(column) & np.isfinite(row))

    def one_chunk(start):
        b = inside[start:start + 4000]
        e_lon = _powers(lon[b], 0, n.max())
        e_time = _powers(-omega * days[b], k_low, k.max())
        # bilinear in latitude and height, as _hindley._bilinear: NaN if a corner
        # with any weight is NaN
        i = np.minimum(column[b].astype(int), coefficients.shape[0] - 2)
        j = np.minimum(row[b].astype(int), coefficients.shape[1] - 2)
        u, v = column[b] - i, row[b] - j
        total = np.zeros(b.size)
        for d_i, w_i in ((0, 1 - u), (1, u)):
            for d_j, w_j in ((0, 1 - v), (1, v)):
                w = w_i * w_j
                part = np.einsum("pn,pnk,pk->p", e_lon, table[i + d_i, j + d_j],
                                 e_time, optimize=False).real
                total += np.where(w > 0, w * part, 0.0)
        out[b] = total

    _fit_threads.run_parallel(one_chunk, range(0, inside.size, 4000))
    return out


def _powers(angle, low, high):
    """[point x power] exp(i angle p) for p = low..high (low <= 0 <= high), by
    repeated multiplication (to a few units of rounding)."""
    z = np.exp(1j * np.asarray(angle, dtype=float))
    out = np.empty((z.size, high - low + 1), dtype=complex)
    up = out[:, -low:]  # powers 0..high
    up[:, 0] = 1.0
    if high:
        up[:, 1:] = z[:, None]
        np.cumprod(up[:, 1:], axis=1, out=up[:, 1:])
    if low:
        down = out[:, :-low]  # powers low..-1
        down[:, ::-1] = np.conj(z)[:, None]
        np.cumprod(down[:, ::-1], axis=1, out=down[:, ::-1])
    return out


def long_vertical(residual, altitude, shortest):
    """[profile x level] the A cos(2 pi z / L) + B sin(2 pi z / L) explaining most
    variance,
    L from shortest to 5 x shortest, fitted to each profile (0 where a profile
    has fewer than 4 values; NaN where the residual is NaN)."""
    ok = np.isfinite(residual) & np.isfinite(altitude)
    r = np.where(ok, residual, 0.0)
    z = np.where(ok, altitude, 0.0)
    best_amp = np.full(r.shape[0], -1.0)
    best = np.zeros(r.shape)
    for wavelength in np.geomspace(shortest, 5 * shortest, LONG_STEPS):
        angle = 2 * np.pi * z / wavelength
        c, s = np.where(ok, np.cos(angle), 0.0), np.where(ok, np.sin(angle), 0.0)
        cc, ss, cs = (c * c).sum(1), (s * s).sum(1), (c * s).sum(1)
        rc, rs = (r * c).sum(1), (r * s).sum(1)
        det = cc * ss - cs ** 2
        with np.errstate(all="ignore"):
            a = (rc * ss - rs * cs) / det
            b = (rs * cc - rc * cs) / det
        good = (ok.sum(1) >= 4) & (det > 1e-9 * np.maximum(cc * ss, 1e-300))
        # (the most variance explained, not the largest amplitude: long
        # wavelengths over a short profile give large cancelling A and B)
        explained = np.where(good, a * rc + b * rs, -1.0)
        better = explained > best_amp
        best_amp = np.where(better, explained, best_amp)
        best[better] = (a[better, None] * c[better] + b[better, None] * s[better])
    return np.where(ok, best, np.nan)


def profile_legs(ctx_ds, ds):
    """[profile] each profile's orbit leg, from the same profile (same time) in
    ctx_ds, whose neighbours are all there (ds may be cut to a latitude or longitude
    box or to some days); from ds itself where no profile matches."""
    ctx_legs, own = orbit_legs(ctx_ds), orbit_legs(ds)
    t_ctx, t = _profile_times(ctx_ds), _profile_times(ds)
    good = ~np.isnat(t_ctx)
    order = np.flatnonzero(good)[np.argsort(t_ctx[good], kind="stable")]
    legs = own.copy()
    if order.size:
        sorted_t = t_ctx[order]
        at = np.clip(np.searchsorted(sorted_t, t), 0, order.size - 1)
        same = ~np.isnat(t) & (np.abs(sorted_t[at] - t) <= np.timedelta64(1, "s"))
        legs[same] = ctx_legs[order[at[same]]]
    return legs


# the interface of the planetary-wave methods (analysis._pw_fit)


def modes(o):
    """Names of the background's modes."""
    return list(MODES)


def span_days(o):
    """(before, after): days of data needed before 00:00 and after 24:00 of a day
    (the windows are centred on 12:00)."""
    half = max(o["window_days"], o["tide_window_days"] if o["tides"] else 0) / 2
    return max(half - 0.5, 0.0), max(half - 0.5, 0.0)


def coefficient_layout(o, heights):
    """{name: (dims, shape)} of one day's coefficients."""
    max_k = int(np.floor(o["window_days"] / o["min_period_days"] + 1e-9))
    base = (LATITUDES.size, heights.size)
    out = {"planetary": (("latitude", "height", "unknown"),
                         base + (len(basis(o["max_wave"], max_k)),))}
    if o["tides"]:
        out["tides"] = (("latitude", "height", "leg", "tide_unknown"),
                        base + (2, len(basis(o["max_wave"], 0))))
    return out


def fit_days(ds, days, heights, o, legs=None):
    """Yield (day, coefficients) for each of days (datetime64[D], sorted), fitted
    to the points of ds; legs: [profile] orbit legs of ds (needed for tides)."""
    ctx = _points(ds)
    levels = ds.latitude.shape[1] if ds.latitude.ndim == 2 else 1
    ctx_legs = legs[ctx[-1] // levels] if o["tides"] else None
    shared = {}
    # (sums shared between days need gridded data)
    shared_sums = _shared_sums(o) and _on_levels(ctx[2], heights) is not None
    for i_day, day in enumerate(days):
        if shared_sums and i_day % CHUNK_DAYS == 0:  # (memory: chunks of days)
            chunk = days[i_day:i_day + CHUNK_DAYS]
            shared = dict(zip(chunk, _fit_planetary_days(ctx, chunk, heights, o)))
        centre = day.astype("datetime64[us]") + _DAY // 2
        planetary, tides, _, _ = fit_day(ctx, centre, heights, o, ctx_legs,
                                         shared.pop(day, None))
        out = {"planetary": planetary}
        if tides is not None:
            out["tides"] = tides
        yield day, out


def evaluate(coefficients, day, ds, heights, o, legs=None):
    """[profile x level x 3] the planetary-wave, tide and long-vertical parts at the
    points of ds (all on day); legs: [profile] orbit legs of ds."""
    lat, lon, alt, temp, time, index = _points(ds)
    levels = ds.latitude.shape[1] if ds.latitude.ndim == 2 else 1
    out = np.full(ds.latitude.shape + (3,), np.nan)
    flat = out.reshape(-1, 3)
    flat[index, 1:] = 0.0
    omega = 2 * np.pi / o["window_days"]
    max_k = int(np.floor(o["window_days"] / o["min_period_days"] + 1e-9))
    terms, tide_terms = basis(o["max_wave"], max_k), basis(o["max_wave"], 0)
    centre = day.astype("datetime64[us]") + _DAY // 2
    days = (time - centre) / _DAY
    flat[index, 0] = _evaluate(coefficients["planetary"], terms, lat, lon, alt, days,
                               heights, omega)
    if o["tides"]:
        point_legs = legs[index // levels]
        for leg in (0, 1):
            q = np.flatnonzero(point_legs == leg)
            flat[index[q], 1] = _evaluate(coefficients["tides"][:, :, leg], tide_terms,
                                          lat[q], lon[q], alt[q], np.zeros(q.size),
                                          heights, 0.0)
        flat[index[point_legs < 0], 1] = np.nan
    if o["long_vertical_km"] is not None:
        temperature = np.asarray(ds.temperature.values, dtype=float)
        residual = temperature - out[..., 0] - out[..., 1]
        altitude = np.asarray(ds.altitude.values, dtype=float)
        if residual.ndim == 1:
            residual, altitude = residual[:, None], altitude[:, None]
        out[..., 2] = long_vertical(residual, altitude,
                                    o["long_vertical_km"]).reshape(out.shape[:-1])
    return out


@limited
def fit_and_evaluate(ctx_ds, ds, o, heights):
    """[profile x level x 3] the planetary-wave, tide and long-vertical parts at
    the points of ds, fitted to ctx_ds (which must cover ds's days +- the
    windows)."""
    legs = profile_legs(ctx_ds, ds) if o["tides"] else None
    ctx_legs = orbit_legs(ctx_ds) if o["tides"] else None
    out = np.full(ds.latitude.shape + (3,), np.nan)
    day_of = _profile_times(ds).astype("datetime64[D]")
    days = np.unique(day_of[~np.isnat(day_of)])
    for day, coefficients in fit_days(ctx_ds, days, heights, o, ctx_legs):
        p = np.flatnonzero(day_of == day)
        out[p] = evaluate(coefficients, day, ds.isel(profile=p), heights, o,
                          None if legs is None else legs[p])
    return out
