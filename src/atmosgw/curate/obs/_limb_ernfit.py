"""Ern-style planetary-wave and tide background for
``load_limb_sounders(pw_fit="ern18")``.

After Ern et al. (2018, ESSD 10, 857, sect. 3.2; method of Ern et al. 2011): at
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
  949, fit all modes together on irregular sampling; GLOFI is this family);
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

import numpy as np

from atmosgw.curate.obs import _limb_pwfit as _hindley

DEFAULTS = {"window_days": 31.0, "max_wave": 6, "min_period_days": 2.0,
            "tides": True, "tide_window_days": 5.0, "long_vertical_km": 40.0,
            "fwhm": (4.0, 2.0)}  # degrees latitude, km
RIDGE = 1e-6
MAX_GAP_MINUTES = 10.0  # neighbouring profiles further apart do not set the leg
LONG_STEPS = 33
_DAY = _hindley._DAY
_REACH = _hindley._REACH
LATITUDES = _hindley.LATITUDES
MODES = ("planetary_waves", "tides", "long_vertical")


def check_options(pw_options, instrument=None):
    """The options with defaults filled in, checked."""
    given = dict(pw_options or {})
    unknown = set(given) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown pw_options {sorted(unknown)} for 'ern18'; known: "
                         f"{', '.join(DEFAULTS)}.")
    o = {**DEFAULTS, **given}
    for name in ("window_days", "min_period_days", "tide_window_days"):
        o[name] = float(o[name])
        if not np.isfinite(o[name]) or o[name] <= 0:
            raise ValueError(f"pw_options {name} must be > 0.")
    if isinstance(o["max_wave"], bool) or int(o["max_wave"]) != o["max_wave"] \
            or o["max_wave"] < 0:
        raise ValueError("pw_options max_wave must be a whole number >= 0.")
    o["max_wave"] = int(o["max_wave"])
    if o["min_period_days"] > o["window_days"]:
        raise ValueError("pw_options min_period_days must not exceed window_days.")
    o["tides"] = bool(o["tides"])
    if o["long_vertical_km"] is not None:
        o["long_vertical_km"] = float(o["long_vertical_km"])
        if not o["long_vertical_km"] > 0:
            raise ValueError("pw_options long_vertical_km must be > 0, or None (off).")
    fwhm = tuple(float(x) for x in o["fwhm"])
    if len(fwhm) != 2 or not all(np.isfinite(x) and x > 0 for x in fwhm):
        raise ValueError("pw_options fwhm must be two positive numbers: degrees "
                         "latitude, km.")
    o["fwhm"] = fwhm
    if o["tides"] and instrument == "GNSS":
        raise ValueError("pw_fit='ern18' removes tides by orbit leg, which GNSS "
                         "occultations do not have: pass pw_options={'tides': False}.")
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

    def tables(self, w, wy, e_lon, e_time):
        """Sums for one fit: (gram [unknowns x unknowns], right side [unknowns]).
        e_lon: exp(i N lon) for N = 0..2 max_n; e_time: exp(-i w_K t) for K =
        -2 max_k..2 max_k (points x ...)."""
        pos = (e_lon * w[:, None]).T @ e_time  # N >= 0
        full = np.empty((4 * self.max_n + 1, pos.shape[1]), dtype=complex)
        full[2 * self.max_n:] = pos
        full[:2 * self.max_n] = np.conj(pos[:0:-1, ::-1])  # T(-N, -K) = conj T(N, K)
        table = np.concatenate([full.real.ravel(), full.imag.ravel()])
        gram = 0.5 * (table[self.a] + self.sign_b * table[self.b])
        k0 = 2 * self.max_k - self.max_k
        right = (e_lon[:, :self.max_n + 1] * wy[:, None]).T @ e_time[
            :, k0:k0 + 2 * self.max_k + 1]
        n, k, s = self.rhs
        vector = np.where(s == 0, right[n, k].real, right[n, k].imag)
        return gram, vector


def _solve(grams, vectors):
    """Ridge-regularised solutions, [fits x unknowns]."""
    size = grams.shape[-1]
    scale = np.trace(grams, axis1=1, axis2=2) / size
    grams = grams + (RIDGE * scale)[:, None, None] * np.eye(size)
    return np.linalg.solve(grams, vectors[..., None])[..., 0]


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
    with np.errstate(all="ignore"):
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


def _legs_from(ctx_ds, ds, index):
    """Each point's leg, from the same profile (same time) in ctx_ds, whose
    neighbours are all there (ds may be cut to a latitude or longitude box);
    from ds itself where no profile matches."""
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
    levels = ds.latitude.shape[1] if ds.latitude.ndim == 2 else 1
    return legs[index // levels]


def _point_legs(ds, index):
    """orbit_legs for the flattened points index."""
    levels = ds.latitude.shape[1] if ds.latitude.ndim == 2 else 1
    return orbit_legs(ds)[index // levels]


def fit_day(ctx, centre, heights, o, legs=None):
    """Fits centred on centre (datetime64) to the points ctx (from _points); legs:
    each point's orbit leg (needed for tides). Returns (planetary [latitude x
    height x unknowns], tides [latitude x height x 2 legs x unknowns] or None,
    terms, tide terms)."""
    lat, lon, alt, temp, time, index = ctx
    days = (time - centre) / _DAY
    max_k = int(np.floor(o["window_days"] / o["min_period_days"] + 1e-9))
    terms = basis(o["max_wave"], max_k)
    tide_terms = basis(o["max_wave"], 0)
    omega = 2 * np.pi / o["window_days"]
    std = np.asarray(o["fwhm"]) / 2.355
    reach = np.asarray(o["fwhm"]) * _REACH
    gram = _Gram(terms)
    shape = (LATITUDES.size, heights.size)
    planetary = np.full(shape + (len(terms),), np.nan)
    inside = np.flatnonzero(np.abs(days) <= o["window_days"] / 2)
    _fit_grid(gram, planetary, lat, lon, alt, temp, days, inside, heights, std,
              reach, omega, current=np.abs(days) <= 0.5)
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


def _fit_grid(gram, out, lat, lon, alt, temp, days, use, heights, std, reach,
              omega, current):
    """Fill out [latitude x height x unknowns] with fits to the points use."""
    unknowns = len(gram.terms)
    n_lon = np.arange(2 * gram.max_n + 1)
    k_time = np.arange(-2 * gram.max_k, 2 * gram.max_k + 1)
    for i_lat, lat_0 in enumerate(LATITUDES):
        q = use[np.abs(lat[use] - lat_0) < reach[0]]
        if q.size < 2 * unknowns:
            continue
        q = q[np.argsort(alt[q], kind="stable")]
        z = alt[q]
        w_lat = (lat[q] - lat_0) ** 2 / (2 * std[0] ** 2)
        e_lon = np.exp(1j * lon[q][:, None] * n_lon)
        e_time = np.exp(-1j * omega * days[q][:, None] * k_time)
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
            g, v = gram.tables(w, w * temp[q[s]], e_lon[s], e_time[s])
            used.append(i_z)
            grams.append(g)
            vectors.append(v)
            if len(grams) == 16:
                out[i_lat, used] = _solve(np.array(grams), np.array(vectors))
                used, grams, vectors = [], [], []
        if grams:
            out[i_lat, used] = _solve(np.array(grams), np.array(vectors))


def _evaluate(coefficients, terms, lat, lon, alt, days, heights, omega):
    """The fitted field at points: coefficients [latitude x height x unknowns]
    interpolated bilinearly (NaN if a weighted corner is NaN), times the basis."""
    out = np.full(lat.size, np.nan)
    row = np.interp(alt, heights, np.arange(heights.size), np.nan, np.nan)
    column = np.interp(lat, LATITUDES, np.arange(LATITUDES.size), np.nan, np.nan)
    n, k, s = terms.T
    for start in range(0, lat.size, 20000):
        b = slice(start, start + 20000)
        c = _hindley._bilinear(coefficients, column[b], row[b])
        phase = lon[b][:, None] * n - omega * days[b][:, None] * k
        values = np.where(s == 0, np.cos(phase), np.sin(phase))
        out[b] = np.sum(c * values, axis=1)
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


def fit_and_evaluate(ctx_ds, ds, o, heights):
    """[profile x level x 3] the planetary-wave, tide and long-vertical parts at
    the points of ds, fitted to ctx_ds (which must cover ds's days +- the
    windows)."""
    ctx = _points(ctx_ds)
    ctx_legs = _point_legs(ctx_ds, ctx[-1]) if o["tides"] else None
    lat, lon, alt, temp, time, index = _points(ds)
    legs = _legs_from(ctx_ds, ds, index) if o["tides"] else None
    out = np.full(ds.latitude.shape + (3,), np.nan)
    flat = out.reshape(-1, 3)
    flat[index, 1:] = 0.0
    omega = 2 * np.pi / o["window_days"]
    day_of = (time.astype("datetime64[D]"))
    for day in np.unique(day_of):
        centre = day.astype("datetime64[us]") + _DAY // 2
        planetary, tides, terms, tide_terms = fit_day(ctx, centre, heights, o,
                                                      ctx_legs)
        p = np.flatnonzero(day_of == day)
        days = (time[p] - centre) / _DAY
        flat[index[p], 0] = _evaluate(planetary, terms, lat[p], lon[p], alt[p], days,
                                      heights, omega)
        if tides is not None:
            for leg in (0, 1):
                q = p[legs[p] == leg]
                flat[index[q], 1] = _evaluate(tides[:, :, leg], tide_terms, lat[q],
                                              lon[q], alt[q], np.zeros(q.size),
                                              heights, 0.0)
            flat[index[p[legs[p] < 0]], 1] = np.nan
    if o["long_vertical_km"] is not None:
        temperature = np.asarray(ds.temperature.values, dtype=float)
        residual = temperature - out[..., 0] - out[..., 1]
        altitude = np.asarray(ds.altitude.values, dtype=float)
        if residual.ndim == 1:
            residual, altitude = residual[:, None], altitude[:, None]
        out[..., 2] = long_vertical(residual, altitude,
                                    o["long_vertical_km"]).reshape(out.shape[:-1])
    return out


def add_waves(ds, mode, pw_options, source, load):
    """Add temperature_pw (modes: planetary waves, tides, long vertical) and
    temperature_residual to a loaded Dataset. mode: "live" only."""
    instrument = ds.attrs["instrument"]
    o = check_options(pw_options, instrument)
    low, high = _hindley.HEIGHTS[instrument]
    heights = np.arange(low, high + _hindley.HEIGHT_STEP / 2, _hindley.HEIGHT_STEP)
    valid = ds.time.values[~np.isnat(ds.time.values)]
    if valid.size:
        first = valid.min().astype("datetime64[D]").astype("datetime64[us]")
        last = valid.max().astype("datetime64[D]").astype("datetime64[us]") + _DAY
        pad = np.timedelta64(int(np.ceil(o["window_days"] / 2 * 86_400e6)), "us")
        ctx_ds = load((first - pad, last + pad), instrument, time_handling="strict",
                      date_warning=False, **source)
        waves = fit_and_evaluate(ctx_ds, ds, o, heights)
    else:
        waves = np.empty(ds.temperature.shape + (3,))
    return _hindley.attach_background(
        ds, waves, "background temperature (Ern et al. 2018 style): planetary waves "
        "with the zonal mean, tides, long vertical wavelengths",
        planetary_wave_fit="ern18", planetary_wave_fits=mode,
        planetary_wave_options=repr({k: v for k, v in o.items()}),
        planetary_wave_modes=list(MODES))
