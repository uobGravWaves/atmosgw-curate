"""Statistical outlier screens for nadir-sounder swaths, registered by name in
``SCREENS``. PRELIMINARY: not reviewed.

A screen is ``screen(temp, time, lat, lon, **settings) -> bool array``: temp
[cross x along x level], time [cross x along] datenums, lat/lon degrees;
True at outliers. The loader records them as ``statistical_outlier`` and sets
them to NaN (unless ``keep_outliers``). ``load_nadir_sounders(screen=...)``
takes a name, ``(name, settings)``, such a function or ``"none"``.

``"rolling"`` (IASI default): rows grouped into ``step_minutes`` (1) blocks
on a fixed UTC grid; per block and level, quartiles over the rows within
``window_minutes`` (10), separately for day and night if
``split_day_night`` (solar zenith angle 96 degrees, where the retrieval
switches set-up); outliers beyond ``factor`` (5) IQRs of their group. Not
applied with fewer than ``min_points`` (500) values or a zero IQR. The
loader reads ``pad_minutes`` beyond each end and trims, so flags do not
depend on the request.

``"pooled"``: MATLAB ``prep_airs_3d``: quartiles per level over everything
loaded in one call, ``factor`` 3; flags depend on what is loaded together.

Choice of defaults (3 h on each of 2007-01-01, 2010-07-01, 2013-01-15,
2016-06-01, 24-57 km): IASI at 3 IQRs flagged 301 points within 50 K of the
level median, mostly wave-like; at 5 only 3 of 12,473. AIRS at 3 flagged
none more than 50 K off (real variability in narrow distributions), so AIRS
has no screen. Quartiles as MATLAB ``prctile`` (NumPy "hazen"), NaN ignored.
"""

import warnings

import numpy as np

from atmosgw.curate.solar import day_retrieval


def rolling_screen(temp, time, lat, lon, window_minutes=10.0, step_minutes=1.0,
                   factor=5.0, min_points=500, split_day_night=True):
    """Rolling-window screen, day and night separately (module docstring)."""
    temp = np.asarray(temp, dtype=float)
    time = np.asarray(time, dtype=float)
    out = np.zeros(temp.shape, dtype=bool)
    if temp.size == 0:
        return out
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        row_time = np.nanmean(time, axis=0)
    step = step_minutes / 1440
    half = window_minutes / 2 / 1440
    block = np.floor(row_time / step)
    if split_day_night:
        day = day_retrieval(time, lat, lon, datenum=True)
        groups = [day == 1, day == 0]
    else:
        groups = [np.ones(time.shape, dtype=bool)]

    order = np.argsort(row_time, kind="stable")
    sorted_time = row_time[order]
    for b in np.unique(block[np.isfinite(block)]):
        centre = (b + 0.5) * step
        lo = np.searchsorted(sorted_time, centre - half, side="left")
        hi = np.searchsorted(sorted_time, centre + half, side="left")
        rows_w = order[lo:hi]
        rows_b = np.flatnonzero(block == b)
        window = temp[:, rows_w, :]
        target = temp[:, rows_b, :]
        for group in groups:
            in_w = group[:, rows_w]
            in_b = group[:, rows_b]
            if not in_b.any():
                continue
            values = window[in_w]  # [points x level]
            counts = np.sum(np.isfinite(values), axis=0)
            q1, q3 = hazen_quartiles(values)
            iqr = q3 - q1
            usable = (counts >= min_points) & (iqr > 0)  # IQR 0: safeguard
            xi, ai = np.nonzero(in_b)
            points = target[xi, ai, :]  # [points x level]
            with np.errstate(invalid="ignore"):
                bad = ((points < q1 - factor * iqr) | (points > q3 + factor * iqr))
            bad &= usable[None, :]
            out[xi, rows_b[ai], :] = bad
    return out


def hazen_quartiles(values):
    """(q1, q3) of each column of values [points x levels], NaN ignored; identical
    to np.nanpercentile(..., [25, 75], axis=0, method="hazen") but with one sort.
    NaN for a column without values.
    """
    values = np.asarray(values, dtype=float)
    ordered = np.sort(values, axis=0)  # (NaN last)
    n = np.sum(~np.isnan(values), axis=0)  # (as nanpercentile: inf counts)
    out = []
    for q in (0.25, 0.75):
        virtual = n * q - 0.5  # (NumPy's "hazen": alpha = beta = 0.5)
        below, above = virtual < 0, virtual >= n - 1
        previous = np.floor(virtual)
        gamma = virtual - previous
        previous = np.where(below, 0, np.where(above, n - 1, previous)).astype(int)
        following = np.where(below, 0, np.where(above, n - 1, previous + 1)).astype(int)
        previous, following = np.clip(previous, 0, None), np.clip(following, 0, None)
        columns = np.arange(values.shape[1])
        a = ordered[previous, columns] if values.shape[0] else np.full(n.shape, np.nan)
        b = ordered[following, columns] if values.shape[0] else np.full(n.shape, np.nan)
        gamma = np.where(above, virtual - (n - 1), gamma)
        diff = b - a  # (NumPy's _lerp)
        with np.errstate(invalid="ignore"):
            result = a + diff * gamma
            result = np.where(gamma >= 0.5, b - diff * (1 - gamma), result)
        out.append(np.where(n > 0, result, np.nan))
    return out[0], out[1]


def pooled_screen(temp, time, lat, lon, factor=3.0):
    """MATLAB's screen: quartiles of each level over all points."""
    temp = np.asarray(temp, dtype=float)
    flat = temp.reshape(-1, temp.shape[-1])
    if flat.size == 0:
        return np.zeros(temp.shape, dtype=bool)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        q1, q3 = np.nanpercentile(flat, [25, 75], axis=0, method="hazen")
    iqr = q3 - q1
    with np.errstate(invalid="ignore"):
        out = (flat < q1 - factor * iqr) | (flat > q3 + factor * iqr)
    return out.reshape(temp.shape)


SCREENS = {"rolling": rolling_screen, "pooled": pooled_screen, "none": None}

# extra data read beyond each end of a request, per screen (minutes)
PADDING = {"rolling": lambda s: s.get("window_minutes", 10.0) / 2 + 3.0}


def resolve(spec, default):
    """
    (function, settings, description, pad_minutes) for a screen choice.

    spec: None (use default), a name, (name, settings), or a function.
    default: the instrument's (name, settings).
    """
    if spec is None:
        spec = default
    if callable(spec):
        name = getattr(spec, "__name__", "custom")
        return spec, {}, f"custom: {name}", 0.0
    if isinstance(spec, str):
        spec = (spec, {})
    name, settings = spec
    if name not in SCREENS:
        raise ValueError(f"Unknown screen {name!r}; choose from {', '.join(SCREENS)}, "
                         "or pass a function.")
    function = SCREENS[name]
    if function is None:
        return None, {}, "none", 0.0
    text = ", ".join(f"{k}={v}" for k, v in sorted(settings.items()))
    pad = PADDING.get(name, lambda s: 0.0)(settings)
    return function, dict(settings), f"{name}({text})", pad
