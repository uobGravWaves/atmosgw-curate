"""
Make the AIRS vertical tables of airs-3d.toml and airs-2d.toml from the group's
MATLAB files, which airs_resolution.m (corwin365/MatlabFunctions,
Personal/DatasetSpecific/AIRS) reads:

- airs3d_resolution_e5.mat -> airs-3d-resolution.nc: vertical resolution (km)
  of the 3-D retrieval by day of year (12), latitude (18), night/day (2) and
  altitude (17, 15-63 km); variable Res, MATLAB order (DoY, Lat, Day, Z).
- airs2d_resolution.mat -> airs-2d-kernels.nc: weighting functions of the 2-D
  channel groups on 10-80 km (1 km), 4 regions x 3 channels; variable
  Resolution, MATLAB order (Z, Region, Channel).

Values are copied unchanged (float64). Run from anywhere, with the path of
the folder holding the .mat files (default ~/Data/AIRS):

    python characterisations/make_airs_tables.py [folder]
"""

import sys
from pathlib import Path

import numpy as np
import scipy.io
import xarray as xr

from atmosgw.curate.readers import read_mat

FOLDER = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "Data" / "AIRS"
HERE = Path(__file__).resolve().parent
SCRIPT = "characterisations/make_airs_tables.py (atmosgw-sample)"

# 3-D retrieval: resolution table (MAT-file v7.3)
mat = read_mat(FOLDER / "airs3d_resolution_e5.mat")
resolution = np.asarray(mat["Res"], dtype=np.float64)  # (DoY, Lat, Day, Z)
table = xr.Dataset(
    {"vertical_resolution": (("day_of_year", "latitude", "day", "altitude"),
                             resolution,
                             {"units": "km",
                              "long_name": "vertical resolution of the AIRS 3-D "
                                           "retrieval",
                              "comment": "used as a FWHM (sigma = value / 2.355, "
                                         "as oif_airs.m and Hindley et al. 2019)"})},
    coords={"day_of_year": ("day_of_year", np.asarray(mat["DoY"], float).ravel()),
            "latitude": ("latitude", np.asarray(mat["Lat"], float).ravel(),
                         {"units": "degrees_north"}),
            "day": ("day", np.asarray(mat["Day"], float).ravel(),
                    {"comment": "1: day retrieval, 0: night"}),
            "altitude": ("altitude", np.asarray(mat["Z"], float).ravel(),
                         {"units": "km"})},
    attrs={"title": "AIRS 3-D retrieval vertical resolution",
           "source": "airs3d_resolution_e5.mat (group file, 2023-10-24), as read by "
                     "airs_resolution.m: 'resolution profile for the Hoffmann and "
                     "Alexander (2009) [retrieval]'; made by L. Hoffmann for ISSI "
                     "International Team 567: column 5 of the avk_stats_*_nadir.tab "
                     "files",
           "history": f"converted unchanged by {SCRIPT}"})
table.to_netcdf(HERE / "airs-3d-resolution.nc")

# 2-D channel groups: weighting functions (MAT-file v5)
mat = scipy.io.loadmat(FOLDER / "airs2d_resolution.mat")
kernels = np.asarray(mat["Resolution"], dtype=np.float64)  # (Z, Region, Channel)
regions = [str(np.asarray(r).ravel()[0]) for r in mat["Region"].ravel()]
channels = [str(np.asarray(c).ravel()[0]) for c in mat["Channel"].ravel()]
table = xr.Dataset(
    {"kernel": (("channel", "region", "altitude"), kernels.transpose(2, 1, 0),
                {"units": "1",
                 "long_name": "vertical weighting function of the channel group",
                 "comment": "as stored (not normalised; a few small negative "
                            "values)"})},
    coords={"channel": ("channel", np.array(channels, dtype=str)),
            "region": ("region", np.array(regions, dtype=str)),
            "altitude": ("altitude", np.asarray(mat["Z"], float).ravel(),
                         {"units": "km"})},
    attrs={"title": "AIRS 2-D (brightness temperature) channel-group kernels",
           "source": "airs2d_resolution.mat (group file, 2025-12-09), as read by "
                     "airs_resolution.m formats 2 and 4; kernels identical to "
                     "L. Hoffmann's published kernel_clim.zip (doi:10.26165/"
                     "JUELICH-DATA/LQAAJA)",
           "history": f"converted unchanged by {SCRIPT}"})
table.to_netcdf(HERE / "airs-2d-kernels.nc")
print("written", HERE / "airs-3d-resolution.nc", HERE / "airs-2d-kernels.nc")
