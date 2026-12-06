"""Common data formats (docs/formats.md), data states and their checker:
``validate(ds, format_name)``, ``availability(ds, name)``, ``to_profiles``,
``to_netcdf``, ``load_netcdf`` (the last three exported by ``atmosgw``).
"""

from atmosgw.curate.data.convert import to_profiles
from atmosgw.curate.data.formats import (
    FORMATS,
    FormatError,
    availability,
    problems,
    validate,
)
from atmosgw.curate.data.netcdf import load_netcdf, to_netcdf

__all__ = ["FORMATS", "FormatError", "availability", "load_netcdf", "problems",
           "to_netcdf", "to_profiles", "validate"]
