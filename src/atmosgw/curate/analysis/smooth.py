"""Box and Gaussian smoothing, the ``"smooth"`` step of ``detrend`` (as MATLAB
``smoothn``, written from its documentation).
"""

import numpy as np
from scipy.ndimage import correlate1d


def smooth_array(values, size, kernel="box", sigma=0.65, skip_nan=False):
    """Smooth values with a separable box or Gaussian kernel.

    Parameters
    ----------
    values : array_like
    size : int or sequence of int
        Odd kernel length >= 1 per axis (1: no smoothing).
    kernel : {"box", "gaussian"}
    sigma : float or sequence, default 0.65
        Gaussian sd as a fraction of the half-width, i.e.
        ``sigma * (size - 1) / 2`` points.
    skip_nan : bool, default False
        False: a NaN makes every output within reach NaN (as MATLAB). True: mean
        of the values present; NaN only where the input is.

    Returns float64, same shape; edges padded by repeating edge values.
    """
    values = np.asarray(values, dtype=np.float64)
    size = _per_axis(size, values.ndim, "size")
    if any(int(s) != s or s < 1 or int(s) % 2 == 0 for s in size):
        raise ValueError(f"size must be odd integers >= 1, one per axis; got {size}")
    size = [int(s) for s in size]
    kind = str(kernel).lower()
    if kind not in ("box", "gaussian"):
        raise ValueError(f"kernel must be 'box' or 'gaussian', not {kernel!r}")
    sigma = _per_axis(sigma, values.ndim, "sigma")
    weights = [_weights(n, kind, s) for n, s in zip(size, sigma)]
    if not skip_nan:
        return _apply(values, weights)
    present = np.isfinite(values)
    total = _apply(np.where(present, values, 0.0), weights)
    share = _apply(present.astype(np.float64), weights)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = total / share
    out[~present] = np.nan
    return out


# supporting functions


def _per_axis(value, ndim, name):
    """value as a list with one entry per axis (a scalar is repeated)."""
    if np.ndim(value) == 0:
        return [value] * ndim
    value = list(value)
    if len(value) != ndim:
        raise ValueError(f"{name} needs one value per axis ({ndim}); got "
                         f"{len(value)}")
    return value


def _weights(n, kind, sigma):
    """The 1-D kernel of n points (summing to 1)."""
    half = (n - 1) // 2
    if half == 0:
        return np.ones(1)
    if kind == "box":
        return np.full(n, 1.0 / n)
    if not sigma > 0:
        raise ValueError(f"sigma must be positive; got {sigma}")
    offsets = np.arange(-half, half + 1, dtype=np.float64)
    weights = np.exp(-(offsets * offsets) / (2.0 * (sigma * half) ** 2))
    return weights / weights.sum()


def _apply(values, weights):
    """Apply the 1-D kernels along each axis in turn, edges repeated."""
    out = values
    for axis, w in enumerate(weights):
        if w.size > 1:
            out = correlate1d(out, w, axis=axis, mode="nearest")
    return out
