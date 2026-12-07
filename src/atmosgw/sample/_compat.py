"""MATLAB-compatible numerical helpers for the MATLAB-matching mode (private to
``atmosgw.sample.matlab``).

Each function reproduces the MATLAB function's values and class: float32 if
any argument is float32 (``single``), else float64 (Python numbers count as
``double``), unless ``dtype`` is given. Rules observed in MATLAB R2024b
(fixture ``tests/sample/data/matlab_arithmetic_fixture.mat``): single with
double arithmetic is computed in double and rounded once; comparisons are
exact; ``cumsum`` and ``sum(x,'omitnan')`` of singles are sequential, plain
``sum`` of singles is not (order unknown); ``sort(...,'descend')`` keeps ties
in order, NaNs first. Elementary functions of singles are computed in double
and rounded (MATLAB may differ by one ulp). Written from documented
behaviour and the fixture, not MathWorks source.

>>> from atmosgw.sample._compat import colon
>>> colon(0.0, 0.25, 1.0).tolist()
[0.0, 0.25, 0.5, 0.75, 1.0]
"""

import numpy as np

EARTH_RADIUS_KM = 6371.0
_COLON_TOLERANCE_EPS = 2.0  # multiples of eps(class) times max(|a|, |b|)
_F64 = np.float64


def result_class(*values):
    """MATLAB's result class: float32 if any value is float32, else float64."""
    for value in values:
        if np.asarray(value).dtype == np.float32:
            return np.dtype(np.float32)
    return np.dtype(np.float64)


def log10(x):
    """``log10`` in the class of ``x``: the double result rounded to the class."""
    dt = result_class(x)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.log10(np.asarray(x, dtype=_F64)).astype(dt)
    return out[()] if out.ndim == 0 else out


def fma(a, b, c):
    """``a * b + c`` rounded once, in the arguments' class (as MATLAB's matrix product
    accumulates)."""
    dt = result_class(a, b, c)
    a, b, c = (np.asarray(v, dtype=_F64) for v in (a, b, c))
    if dt == np.float32:
        out = (a * b + c).astype(np.float32)
    else:
        p, e = _two_product(a, b)
        s, t = _two_sum(p, c)
        out = s + (t + e)
    return out[()] if out.ndim == 0 else out


def sequential_sum(x):
    """Sum of non-NaN values added in order in the class of ``x`` (MATLAB ``sum(x,
    'omitnan')``)."""
    x = np.asarray(x).reshape(-1)
    x = x if np.issubdtype(x.dtype, np.floating) else x.astype(_F64)
    x = x[~np.isnan(x)]
    return x.dtype.type(0) if x.size == 0 else np.cumsum(x, dtype=x.dtype)[-1]


def colon(start, step, stop, dtype=None):
    """MATLAB's ``start:step:stop`` for floating point; 1-D, empty if the range is
    empty, ``[nan]`` if an end is NaN.

    In double on the end points converted to the class and the step as given,
    with tol = 2 eps(class) max(|a|, |b|): n = floor((b - a) / d), +1 if
    |a + (n + 1) d - b| <= tol, -1 if a + n d passes b by more than tol; the
    last element is b if within tol; elements before the middle are a + k d,
    later ones count back from the last, an odd middle is a + (last - a) / 2;
    rounded to the class. Not bit-checked: values at counts within rounding of an
    integer (up to 2 spacings off in 26 of 1,134 fixture cases), and the class
    for double ends with a single step (assumed single).
    """
    dt = np.dtype(dtype) if dtype is not None else result_class(start, step, stop)
    if np.isnan(start) or np.isnan(step) or np.isnan(stop):
        return np.array([np.nan], dtype=dt)
    if not (np.isfinite(start) and np.isfinite(step) and np.isfinite(stop)):
        raise ValueError("colon: an end point or the step is infinite.")
    a, b = _F64(dt.type(start)), _F64(dt.type(stop))
    d = _F64(step)
    if d == 0 or (d > 0 and a > b) or (d < 0 and a < b):
        return np.zeros(0, dtype=dt)
    tolerance = _COLON_TOLERANCE_EPS * _F64(np.finfo(dt).eps) * max(abs(a), abs(b))
    n = int(np.floor((b - a) / d))  # intervals
    if abs(a + (n + 1) * d - b) <= tolerance:
        n += 1
    elif np.sign(d) * (a + n * d - b) > tolerance:
        n -= 1
    calculated = a + n * d
    last = b if abs(calculated - b) <= tolerance else calculated
    k = np.arange(n + 1, dtype=_F64)
    half = (n + 1) // 2
    out = np.empty(n + 1, dtype=_F64)
    out[:half] = a + k[:half] * d
    out[n + 1 - half:] = last - (n - k[n + 1 - half:]) * d
    if (n + 1) % 2:
        out[half] = a + (last - a) / 2
    out[n] = last
    return out.astype(dt)


def wrap_to_180(angle):
    """MATLAB ``wrapTo180`` (degrees), in the input's class: [-180, 180] untouched; 540
    gives +180."""
    angle = np.array(angle, dtype=result_class(angle), copy=True)
    dt = angle.dtype
    with np.errstate(invalid="ignore"):
        outside = (angle < -180) | (angle > 180)
    shifted = angle[outside] + dt.type(180)
    wrapped = np.mod(shifted, dt.type(360))
    wrapped[(wrapped == 0) & (shifted > 0)] = dt.type(360)
    angle[outside] = wrapped - dt.type(180)
    return angle[()] if angle.ndim == 0 else angle


def sind(angle):
    """Sine of degrees (MATLAB ``sind``; see _trig_degrees)."""
    return _trig_degrees(angle, np.sin)


def cosd(angle):
    """Cosine of degrees (MATLAB ``cosd``; see _trig_degrees)."""
    return _trig_degrees(angle, np.cos)


def atan2d(y, x):
    """``(180/pi) atan2(y, x)``; exact 0, +-90, +-180 on the axes (0 for atan2d(0,
    -0))."""
    dt = result_class(y, x)
    y = np.asarray(y, dtype=dt)
    x = np.asarray(x, dtype=dt)
    # radians, in the class
    angle = np.arctan2(y.astype(_F64), x.astype(_F64)).astype(dt)
    out = arith(np.multiply, angle, 180.0 / np.pi)
    out = np.where((x == 0) & (y != 0), np.copysign(dt.type(90), y), out)
    out = np.where((y == 0) & (x > 0), np.copysign(dt.type(0), y), out)
    out = np.where((y == 0) & (x < 0), np.copysign(dt.type(180), y), out)
    out = np.where((y == 0) & (x == 0), dt.type(0), out)
    out = out.astype(dt, copy=False)
    return out[()] if out.ndim == 0 else out


def normpdf(x, mu, sigma):
    """Normal density, operation by operation as the Statistics Toolbox file; NaN where
    sigma <= 0."""
    x, mu, sigma = np.asarray(x), np.asarray(mu), np.asarray(sigma)
    dt = result_class(x, mu, sigma)
    sigma_nan = np.where(sigma.astype(_F64) <= 0, np.nan, sigma.astype(_F64))
    sigma_nan = sigma_nan.astype(sigma.dtype)  # sigma(sigma <= 0) = NaN
    with np.errstate(invalid="ignore", divide="ignore", over="ignore", under="ignore"):
        z = arith(np.divide, arith(np.subtract, x, mu), sigma_nan)
        q = arith(np.multiply, -0.5, arith(np.multiply, z, z))
        numerator = np.exp(q.astype(_F64)).astype(q.dtype)
        denominator = arith(np.multiply, np.sqrt(2 * np.pi), sigma_nan)
        out = arith(np.divide, numerator, denominator)
    out = out.astype(dt, copy=False)
    return out[()] if out.ndim == 0 else out


def stable_descending_order(abs_w):
    """0-based indices sorting a flat array as MATLAB ``sort(a,'descend')``: NaNs
    first, ties in order."""
    a = np.asarray(abs_w).reshape(-1)
    is_nan = np.isnan(a)
    nan_index = np.flatnonzero(is_nan)
    number_index = np.flatnonzero(~is_nan)
    ordered = number_index[np.argsort(-a[number_index], kind="stable")]
    return np.concatenate([nan_index, ordered])


def quadadd(x, y):
    """sqrt(0 + x^2 + y^2), each operation in MATLAB's class (group's ``quadadd``)."""
    x, y = np.asarray(x), np.asarray(y)
    total = arith(np.add, arith(np.multiply, x, x), arith(np.multiply, y, y))
    return np.sqrt(total.astype(_F64)).astype(total.dtype)


def km_to_deg(km, dtype=None):
    """km as degrees of arc on a 6371 km sphere, each operation in the class (MATLAB
    ``distdim``)."""
    km = np.asarray(km)
    if dtype is not None:
        km = km.astype(dtype)
    radians = arith(np.divide, km, EARTH_RADIUS_KM)
    return arith(np.multiply, 180.0 / np.pi, radians)


def reckon(lat, lon, arc, az, dtype=None):
    """Point reached from (lat, lon) after ``arc`` degrees in direction ``az``
    (clockwise from north); (lat, lon) degrees.

    Mapping Toolbox ``greatcirclefwd`` on a sphere, every operation in MATLAB's
    class (``dtype``: convert the arguments first); azimuth set to pi/0 within
    1e-5 degrees of the north/south pole; longitude in [-180, 180]; latitude
    real (asin argument clipped; MATLAB's complex result has this real part).
    """
    values = [np.asarray(v) for v in (lat, lon, arc, az)]
    if dtype is not None:
        values = [v.astype(dtype) for v in values]
    shape = np.broadcast_shapes(*(v.shape for v in values))
    phi0, lam0, rng, azimuth = (np.broadcast_to(arith(np.multiply, np.pi / 180.0, v),
                                                shape) for v in values)
    tolerance = 10 * (np.pi / 180.0 * 1e-6)
    azimuth = np.where(phi0.astype(_F64) >= np.pi / 2 - tolerance,
                       np.asarray(np.pi).astype(azimuth.dtype), azimuth)
    azimuth = np.where(phi0.astype(_F64) <= tolerance - np.pi / 2,
                       azimuth.dtype.type(0), azimuth)

    def trig(function, v):
        return function(v.astype(_F64)).astype(v.dtype)

    sin_phi0, cos_phi0 = trig(np.sin, phi0), trig(np.cos, phi0)
    sin_rng, cos_rng = trig(np.sin, rng), trig(np.cos, rng)
    sin_az, cos_az = trig(np.sin, azimuth), trig(np.cos, azimuth)
    mul, add, sub = (lambda a, b: arith(np.multiply, a, b),
                     lambda a, b: arith(np.add, a, b),
                     lambda a, b: arith(np.subtract, a, b))
    sine_phi = add(mul(sin_phi0, cos_rng), mul(mul(cos_phi0, sin_rng), cos_az))
    # a value just beyond +-1 makes MATLAB's asin complex with real part +-pi/2
    phi = np.arcsin(np.clip(sine_phi.astype(_F64), -1.0, 1.0)).astype(sine_phi.dtype)
    east = mul(sin_rng, sin_az)
    north = sub(mul(cos_phi0, cos_rng), mul(mul(sin_phi0, sin_rng), cos_az))
    lam = add(lam0, np.arctan2(east.astype(_F64), north.astype(_F64)).astype(
        result_class(east, north)))
    lam = _wrap_to_pi(lam)
    lat2 = arith(np.multiply, 180.0 / np.pi, phi)
    lon2 = arith(np.multiply, 180.0 / np.pi, lam)
    return (lat2[()] if lat2.ndim == 0 else lat2,
            lon2[()] if lon2.ndim == 0 else lon2)


# supporting functions


def arith(op, a, b):
    """MATLAB ``+ - * /`` (or ``mod``): computed in double from exact values, rounded
    once to the result class."""
    dt = result_class(a, b)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        out = op(np.asarray(a, dtype=_F64), np.asarray(b, dtype=_F64))
    return np.asarray(out).astype(dt)


def _wrap_to_pi(lam):
    """``wrapToPi`` (radians), in the class of ``lam``."""
    dt = lam.dtype
    pi = np.pi
    lam = np.array(lam, copy=True)
    with np.errstate(invalid="ignore"):
        outside = (lam.astype(_F64) < -pi) | (pi < lam.astype(_F64))
    shifted = arith(np.add, lam[outside], pi)
    wrapped = arith(np.mod, shifted, 2 * pi)
    full_turn = np.asarray(2 * pi).astype(dt)
    wrapped = np.where((wrapped == 0) & (shifted > 0), full_turn, wrapped)
    lam[outside] = arith(np.subtract, wrapped, pi)
    return lam


def _two_sum(a, b):
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


def _two_product(a, b):
    """a * b = p + e exactly (Dekker's splitting)."""
    p = a * b
    split = 134217729.0  # 2^27 + 1
    ta, tb = split * a, split * b
    ah = ta - (ta - a)
    bh = tb - (tb - b)
    al, bl = a - ah, b - bh
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    return p, e


def _trig_degrees(angle, function):
    """sin or cos of degrees: reduce to a multiple of 90 plus r in [-45, 45], then
    (pi/180) r in the class; exact values at |r| = 30, 45 as MATLAB."""
    dt = result_class(angle)
    angle = np.asarray(angle, dtype=dt)
    with np.errstate(invalid="ignore"):
        reduced = np.fmod(angle, dt.type(360))
        quarter = np.round(reduced / dt.type(90))
        r = (reduced - dt.type(90) * quarter).astype(dt)
        argument = (dt.type(np.pi / 180.0) * r).astype(dt)
        sine = np.sin(argument.astype(_F64)).astype(dt)
        cosine = np.cos(argument.astype(_F64)).astype(dt)
    magnitude = np.abs(r)
    exact = ((30, 0.5, 0.8660254037844386),
             (45, 0.7071067811865476, 0.7071067811865476))
    for size, sin_value, cos_value in exact:
        at = magnitude == size
        sine = np.where(at, np.copysign(dt.type(sin_value), r), sine)
        cosine = np.where(at, dt.type(cos_value), cosine)
    which = np.mod(np.where(np.isfinite(quarter), quarter, 0).astype(np.int64), 4)
    if function is np.sin:
        table = (sine, cosine, -sine, -cosine)
    else:
        table = (cosine, -sine, -cosine, sine)
    out = np.choose(which, table).astype(dt, copy=False) + dt.type(0)  # +0 not -0
    out = np.where(np.isfinite(angle), out, dt.type(np.nan)).astype(dt, copy=False)
    return out[()] if out.ndim == 0 else out
