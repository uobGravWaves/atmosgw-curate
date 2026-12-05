"""AtmosGW Curate: atmospheric gravity-wave observations in common formats.

Import the main functions from ``atmosgw`` itself (``import atmosgw as gw``).
The code lives in subpackages: loaders in ``obs``, gridders in ``grid``,
formats and data states in ``data``, ``detrend`` and ``analyse_waves`` in
``analysis``, ``wave_parameters`` in ``parameters``. Each module's docstring
describes its options, science and validation. Status: pre-alpha (0.x).
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("atmosgw-curate")
except PackageNotFoundError:  # running from a source tree without installing
    __version__ = "0.0.0+unknown"
