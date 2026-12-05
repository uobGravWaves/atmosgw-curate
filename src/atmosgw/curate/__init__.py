"""AtmosGW Curate: atmospheric gravity-wave observations in common formats.

The pipeline functions can be imported from here directly:

>>> from atmosgw.curate import load_limb_sounders, grid_limb_sounders  # doctest: +SKIP
>>> from atmosgw.curate import detrend, analyse_waves, wave_parameters  # doctest: +SKIP

They live in subpackages, where they can also be imported from (the same
functions): loaders in ``atmosgw.curate.obs`` (``load_limb_sounders``,
``load_nadir_sounders``, ``load_time_height``, ``load_trajectories``);
gridders in ``atmosgw.curate.grid`` (``grid_limb_sounders``,
``grid_nadir_sounders``, ``grid_time_height``, ``grid_trajectories``); the
formats, data states, ``to_profiles``, ``to_netcdf`` and ``load_netcdf`` in
``atmosgw.curate.data``; ``detrend`` and ``analyse_waves`` in
``atmosgw.curate.analysis`` (also ``make_noise_floor`` and
``apply_noise_floor``); ``wave_parameters`` in
``atmosgw.curate.parameters``. Each module's docstring describes its options,
science and validation. Names are imported on first use, so
``import atmosgw.curate`` stays light (no xarray, SciPy or ndst until needed).

The same functions, and the model sampler's, can be imported from
``atmosgw`` itself. Status: pre-alpha (0.x). The ported loaders are checked
against the group's MATLAB code; what has been checked is listed in the
repository's ``README.md``.

Change log: 2026/12/04 [Claude] pipeline functions re-exported here (lazily)
"""

import importlib
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("atmosgw-curate")
except PackageNotFoundError:  # running from a source tree without installing
    __version__ = "0.0.0+unknown"

# name -> subpackage it lives in; imported on first use (PEP 562)
_EXPORTS = {
    "load_limb_sounders": "atmosgw.curate.obs",
    "load_nadir_sounders": "atmosgw.curate.obs",
    "load_time_height": "atmosgw.curate.obs",
    "load_trajectories": "atmosgw.curate.obs",
    "grid_limb_sounders": "atmosgw.curate.grid",
    "grid_nadir_sounders": "atmosgw.curate.grid",
    "grid_time_height": "atmosgw.curate.grid",
    "grid_trajectories": "atmosgw.curate.grid",
    "to_profiles": "atmosgw.curate.data",
    "to_netcdf": "atmosgw.curate.data",
    "load_netcdf": "atmosgw.curate.data",
    "detrend": "atmosgw.curate.analysis",
    "analyse_waves": "atmosgw.curate.analysis",
    "make_noise_floor": "atmosgw.curate.analysis",
    "apply_noise_floor": "atmosgw.curate.analysis",
    "wave_parameters": "atmosgw.curate.parameters",
}

__all__ = ["__version__", *_EXPORTS]


def __getattr__(name):
    """Import a re-exported name from its subpackage when first asked for."""
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(_EXPORTS[name]), name)
    globals()[name] = value  # later look-ups skip this function
    return value


def __dir__():
    return sorted(set(globals()) | set(_EXPORTS))
