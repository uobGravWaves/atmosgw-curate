"""
Blob templates: the nodes and weights shared by measurements of equal widths.

Inputs and outputs
------------------
``make_template(sigma_along, sigma_across, sigma_vertical, nodes, extent_sigma)``
-> ``BlobTemplate``, a named tuple holding the widths, the node counts and, for
each axis separately, 1-D offsets (km) and normalised 1-D weights: ``x``, ``wx``
(along), ``y``, ``wy`` (across), ``z``, ``wz`` (vertical). The axes are kept
separate because the product structure is what later routes exploit. Methods:

- ``weights()``: the full product, shape (nx, ny, nz), summing to 1 (no pruning);
- ``horizontal_weights()``: shape (nx * ny,), index ``ix * ny + iy``;
- ``weights_2d()``: shape (nx * ny, nz).

``group_by_template(sigmas, decimals=9)`` -> ``(unique_sigmas, inverse)``:
``sigmas`` is (n, 3) (along, across, vertical, km); widths are rounded to
``decimals`` places (1e-9 km by default) to form keys, so measurements whose
widths agree to that tolerance share one template; ``unique_sigmas[inverse]``
are the (rounded) widths used.

Science
-------
The weights are the product of three normalised 1-D Gaussian weights, so they
sum to 1 over the full Cartesian product. See ``quadrature`` for the choice of
nodes.

Origin
------
New code (after ``gaussian_blob.m``, Model-Sampling commit 9e2c32b).

Validation
----------
``tests/test_templates.py``.

Status
------
New and preliminary. AI-written (Claude); not yet reviewed line by line.

Usage
-----
>>> from atmosgw.sample.templates import make_template
>>> t = make_template(60.0, 8.0, 0.4, nodes=(5, 3, 3))
>>> round(float(t.weights().sum()), 12)
1.0

Change log
----------
2026/12/02 [Claude] first version
"""

from typing import NamedTuple

import numpy as np

from atmosgw.sample.quadrature import DEFAULT_NODES, gaussian_axis


class BlobTemplate(NamedTuple):
    sigma_along: float
    sigma_across: float
    sigma_vertical: float
    nodes: tuple
    extent_sigma: float
    x: np.ndarray
    wx: np.ndarray
    y: np.ndarray
    wy: np.ndarray
    z: np.ndarray
    wz: np.ndarray

    def weights(self):
        """Product weights, shape (nx, ny, nz)."""
        return self.wx[:, None, None] * self.wy[None, :, None] * self.wz[None, None, :]

    def horizontal_weights(self):
        """Horizontal product weights, shape (nx * ny,), index ix * ny + iy."""
        return (self.wx[:, None] * self.wy[None, :]).reshape(-1)

    def weights_2d(self):
        """Weights as (nx * ny, nz)."""
        return self.horizontal_weights()[:, None] * self.wz[None, :]


def make_template(sigma_along, sigma_across, sigma_vertical,
                  nodes=DEFAULT_NODES, extent_sigma=4.0):
    """The template of one set of widths (km); see the module docstring."""
    nodes = tuple(int(n) for n in nodes)
    if len(nodes) != 3:
        raise ValueError("nodes must be (along, across, vertical).")
    x, wx = gaussian_axis(sigma_along, nodes[0], extent_sigma)
    y, wy = gaussian_axis(sigma_across, nodes[1], extent_sigma)
    z, wz = gaussian_axis(sigma_vertical, nodes[2], extent_sigma)
    return BlobTemplate(float(sigma_along), float(sigma_across),
                        float(sigma_vertical), nodes, float(extent_sigma),
                        x, wx, y, wy, z, wz)


def group_by_template(sigmas, decimals=9):
    """Unique (rounded) width triples and the index of each row's triple."""
    sigmas = np.asarray(sigmas, dtype=np.float64)
    if sigmas.ndim != 2 or sigmas.shape[1] != 3:
        raise ValueError("sigmas must have shape (n, 3).")
    unique, inverse = np.unique(np.round(sigmas, decimals), axis=0,
                                return_inverse=True)
    return unique, inverse.reshape(-1)
