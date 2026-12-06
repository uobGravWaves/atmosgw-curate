"""AtmosGW Curate: gravity-wave observations in common formats. Use
``import atmosgw as gw``; code is in ``obs`` (loaders), ``grid``, ``data``
(formats, states), ``analysis`` and ``parameters``.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("atmosgw-curate")
except PackageNotFoundError:  # running from a source tree without installing
    __version__ = "0.0.0+unknown"
