"""
MATLAB-compatible numerical helpers for the MATLAB-matching mode.

Private to ``atmosgw.sample.matlab``. Each function reproduces what the
corresponding MATLAB function does, including the numerical class it returns.

Inputs and outputs
------------------
MATLAB class rule used throughout (``result_class``): an operation involving a
``single`` and a ``double`` gives ``single``; Python floats and integers count
as ``double``; ``np.float32`` arrays and scalars count as ``single``. The
functions below return ``float32`` if any argument is ``float32``, else
``float64``, unless a ``dtype`` is given.

==============================================  ===============================
Function                                        MATLAB counterpart
==============================================  ===============================
``colon(start, step, stop, dtype=None)``        ``start:step:stop``
``wrap_to_180(angle)``                          ``wrapTo180`` (Mapping Toolbox)
``sind``, ``cosd``, ``atan2d``                  the functions of those names
``normpdf(x, mu, sigma)``                       ``normpdf`` (Statistics Toolbox)
``stable_descending_order(abs_w)``              second output of
                                                ``sort(abs(W(:)),'descend')``
``quadadd(x, y)``                               the group's ``quadadd``
``km_to_deg(km, dtype=None)``                   ``distdim(km,'km','deg')``
``reckon(lat, lon, arc, az, dtype=None)``       ``reckon`` (sphere, degrees)
``log10(x)``                                    ``log10`` in the class of ``x``
``fma(a, b, c)``                                ``a * b + c`` rounded once
``sequential_sum(x)``                           ``sum(x, 'omitnan')``
==============================================  ===============================

``colon`` returns a 1-D array; an empty array if the range is empty (MATLAB's
1-by-0), and ``[nan]`` if an end point is NaN. ``stable_descending_order``
returns 0-based indices of a flat array: NaNs first (in their original order),
then the others from largest to smallest, equal values in their original
order. ``reckon`` returns ``(latitude, longitude)`` in degrees, longitude in
[-180, 180], latitude forced real (the MATLAB code does the same where the
toolbox returns a complex latitude near the poles).

Science
-------
How MATLAB computes, as shown by ``tests/sample/data/matlab_arithmetic_fixture.mat``
(MATLAB R2024b; made by ``tests/sample/matlab/make_arithmetic_fixture.m``; compared
in ``tests/sample/test_matlab_arithmetic.py``):

- Arithmetic of a ``single`` with a ``double`` (``+ - * /``, scalars, arrays,
  either order): computed in double from the exact values and rounded once to
  single. NOT "convert the double to single first" (0 differences in 1,900
  results; the other rule differs in up to a third of them). ``arith``.
- A ``single`` compared with a ``double``: exact (the single is widened). The
  other rule differs in up to 60 percent of near ties.
- ``10.^x`` of a ``single``: the correctly rounded value. ``log10`` of a
  ``single``: not correctly rounded (13 of 200 differ by one unit in the last
  place from the double result rounded); ``log10`` here is that rounding.
  Elementary functions of doubles differ by one unit in the last place between
  libraries (``10.^x``: 20 of 200 against NumPy; ``log10``: 3 of 200), so
  double results are bit-identical only where the libraries agree. The
  elementary functions of single values are computed in double and rounded;
  MATLAB's single versions differ from that by at most one unit in the last
  place in a few percent of values.
- ``colon``: see below. ``cumsum`` of singles is sequential (bit-identical,
  2048 of 2048). ``sum`` of singles is NOT sequential and not numpy's pairwise
  order (its order was not identified); ``sum(x,'omitnan')`` was sequential in
  the one table recorded. ``sort(...,'descend')`` ties keep their order, NaNs
  first.

``colon``: the number of elements and the values follow, in double arithmetic
on the end points converted to the result class and the step as given (a
double step with single end points is NOT rounded to single), with
``tol = 2 eps(class) max(|a|, |b|)``: ``n = floor((b - a) / d)``; one more if
``|a + (n + 1) d - b| <= tol``, else one fewer if ``a + n d`` passes ``b`` by
more than ``tol``; the last element is ``b`` if ``|a + n d - b| <= tol``, else
``a + n d``; elements before the middle are ``a + k d``, the later ones count
back from the last element, and the middle of an odd count is
``a + (last - a) / 2``; the result is rounded to the class. This reproduces the
number of elements in all 1,134 near-integer cases of the fixture and all
elements of the blob-style colons (``-3*s : step : 3*s``, 150 cases, double and
single). UNVERIFIED: the values of 26 of the 1,134 near-integer cases differ
from MATLAB's by up to 2 spacings of ``max(|a|, |b|)`` (the middle or last
element at a count within rounding of an integer; the exact MATLAB rule for the
last element there was not found), and the class when the end points are double
and the step single (not in the fixture; assumed single, as MATLAB documents).

``wrap_to_180``: values already inside [-180, 180] are untouched (so +180
stays +180 and -180 stays -180); outside, wrapTo360(x + 180) - 180, where a
positive multiple of 360 maps to 360 and not 0 (so 540 gives +180). Bit-identical
to MATLAB in the fixture.

``sind``/``cosd``: reduce to the quadrant (fmod 360, nearest multiple of 90),
argument ``(pi/180) r`` in the class, sine and cosine of it, exact values at
``|r| = 30`` and ``45``, which MATLAB returns (0.5, 0.8660254037844386,
0.7071067811865476) where the plain formula is one unit in the last place off.
Fixture: 162 of 164 (double) and 160 of 164 (single) sines identical, the rest
within one spacing.

``atan2d``: ``(180/pi) atan2(y, x)``, exact 0, +-90 and +-180 on the axes
(0 for ``atan2d(0, -0)``). Within one spacing (double) and two (single) of MATLAB.

``normpdf``: ``exp(-0.5 ((x - mu)/sigma)^2) / (sqrt(2 pi) sigma)`` operation by
operation as the Statistics Toolbox file writes it, every operation rounded to
the class MATLAB gives it; NaN where ``sigma <= 0``.

``km_to_deg``: ``(180/pi) (km / 6371)``, each operation rounded to the class
(``distdim`` goes through ``km2rad`` and ``rad2deg``). Bit-identical in the
fixture for double and within one spacing for single.

``reckon``: the Mapping Toolbox formulation on a sphere (``greatcirclefwd``):
radians as ``(pi/180) x``; the azimuth is set to pi at a start within
``10 * deg2rad(1e-6)`` of the north pole and to 0 at the south pole;
``phi = asin(sin(phi0) cos(r) + cos(phi0) sin(r) cos(az))``,
``lambda = lambda0 + atan2(sin(r) sin(az), cos(phi0) cos(r) - sin(phi0) sin(r)
cos(az))``, longitude wrapped to [-pi, pi], then ``(180/pi) x``; every operation
in the class MATLAB gives it. A latitude whose ``asin`` argument is just beyond
+-1 is complex in MATLAB; the real part is +-pi/2, which is what the clipping
here gives. Fixture: latitude identical or within 2 (double) and 4 (single)
spacings; longitude likewise, except within about 1e-10 degree (double) and 0.01
degree (single) of a pole, where the longitude is not defined.

``quadadd``: ``sqrt(0 + x^2 + y^2)`` operation by operation (the group's
``quadadd.m``); a single x with a double y is NOT the same as converting y to
single first.

Origin
------
New code written to match documented MATLAB behaviour and the behaviour recorded
in the fixture; not a translation of MathWorks source code (the formulas of
``reckon``, ``normpdf`` and ``distdim`` were read in the toolbox files shipped with
MATLAB R2024b to find their order of operations). ``quadadd`` follows the group's
``quadadd.m``.

Validation
----------
``tests/sample/test_compat.py`` (known answers) and
``tests/sample/test_matlab_arithmetic.py``
(every function against MATLAB output, with the tolerances and their reasons).

Status
------
New and preliminary. AI-written (Claude); not yet reviewed line by line.

Usage
-----
>>> from atmosgw.sample._compat import colon
>>> colon(0.0, 0.25, 1.0).tolist()
[0.0, 0.25, 0.5, 0.75, 1.0]

Change log
----------
2026/12/02 [Claude] first version
2026/12/02 [Claude] arithmetic, colon, trigonometry, reckon, normpdf, quadadd, log10
follow the MATLAB arithmetic fixture
"""

import numpy as np

EARTH_RADIUS_KM = 6371.0
_COLON_TOLERANCE_EPS = 2.0  # multiples of eps(class) times max(|a|, |b|)
_F64 = np.float64


def result_class(*values):
    """MATLAB's result class of an operation on the values: float32 if any is
    float32, else float64 (Python numbers count as double)."""
    for value in values:
        if np.asarray(value).dtype == np.float32:
            return np.dtype(np.float32)
    return np.dtype(np.float64)


def as_class(value, dtype):
    """The value as an array of the given float class."""
    return np.asarray(value, dtype=dtype)


def log10(x):
    """``log10`` in the class of ``x``: the double result rounded to the class."""
    dt = result_class(x)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.log10(np.asarray(x, dtype=_F64)).astype(dt)
    return out[()] if out.ndim == 0 else out


def fma(a, b, c):
    """``a * b + c`` with one rounding, in the class of the arguments (the matrix
    product ``R * A`` of MATLAB accumulates this way). Doubles use error-free
    transformations; the result is the correctly rounded value except in rare
    ties."""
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
    """The sum of the non-NaN values, added one after another in the class of
    ``x`` (MATLAB's ``sum(x, 'omitnan')``, and the order of ``cumsum``)."""
    x = np.asarray(x).reshape(-1)
    x = x if np.issubdtype(x.dtype, np.floating) else x.astype(_F64)
    x = x[~np.isnan(x)]
    return x.dtype.type(0) if x.size == 0 else np.cumsum(x, dtype=x.dtype)[-1]


def colon(start, step, stop, dtype=None):
    """MATLAB's ``start:step:stop`` for floating point (see the module docstring)."""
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
    """MATLAB's ``wrapTo180`` (degrees), in the class of the input."""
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
    """Sine of an angle in degrees (see the module docstring)."""
    return _trig_degrees(angle, np.sin)


def cosd(angle):
    """Cosine of an angle in degrees (see the module docstring)."""
    return _trig_degrees(angle, np.cos)


def atan2d(y, x):
    """Four-quadrant arctangent in degrees; exact on the axes."""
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
    """Normal probability density (see the module docstring)."""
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
    """0-based indices that sort a flat array as MATLAB's ``sort(a,'descend')``:
    NaNs first, then largest first, ties in their original order."""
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
    """Distance in km as degrees of arc on a sphere of 6371 km."""
    km = np.asarray(km)
    if dtype is not None:
        km = km.astype(dtype)
    radians = arith(np.divide, km, EARTH_RADIUS_KM)
    return arith(np.multiply, 180.0 / np.pi, radians)


def reckon(lat, lon, arc, az, dtype=None):
    """Point reached from (lat, lon) after ``arc`` degrees of great circle in
    direction ``az`` (degrees clockwise from north); returns (lat, lon) in
    degrees, with MATLAB's class rule on the arguments (``dtype``: convert the
    arguments to that class first)."""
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
    """MATLAB's ``+ - * /`` (or ``mod``) of two operands: computed in double from
    the exact values and rounded once to the result class (single if either is
    single). This is also exact for two singles."""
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
    """sin or cos (``function``) of degrees: reduce to a multiple of 90 plus ``r``
    in [-45, 45], sine and cosine of ``(pi/180) r`` in the class, the quadrant by
    table; the exact results MATLAB gives at ``|r|`` = 30 and 45 are used."""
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
