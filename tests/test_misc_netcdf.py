"""Misc day files as netCDF load as the same file as a MAT-file does."""

import netCDF4
import numpy as np
import pytest
import xarray as xr
from scipy.io import savemat

from atmosgw.curate.matlab_time import datenum
from atmosgw.curate.obs.limb import load_limb_sounders

D1 = "2007-01-01"


def _content():
    temp = np.array([[220.0, 225.0, 230.0], [210.0, np.nan, 240.0]])
    return {"Alt": np.tile([20.0, 22.0, 24.0], (2, 1)), "Temp": temp,
            "Lat": np.full(temp.shape, 10.0), "Lon": np.full(temp.shape, 200.0),
            "Time": np.full(temp.shape, datenum(2007, 1, 1) + 0.5)}


def _write_nc(path, content, cf_time=True, alt_per_level=False):
    with netCDF4.Dataset(path, "w") as f:
        f.createDimension("profile", 2)
        f.createDimension("level", 3)
        for name, value in content.items():
            if name == "Alt" and alt_per_level:
                f.createVariable(name, "f8", ("level",))[:] = value[0]
                continue
            var = f.createVariable(name, "f8", ("profile", "level"))
            if name == "Time" and cf_time:
                var.units = "hours since 2007-01-01 00:00:00"
                var[:] = np.full(value.shape, 12.0)
            else:
                var[:] = value


def _load(folder):
    return load_limb_sounders(D1, "Misc", misc_path=folder, misc_identifier="mine")


@pytest.mark.parametrize("cf_time, alt_per_level",
                         [(True, False), (False, False), (True, True)])
def test_netcdf_matches_mat(tmp_path, cf_time, alt_per_level):
    (tmp_path / "mat").mkdir()
    (tmp_path / "nc").mkdir()
    savemat(tmp_path / "mat" / "mine_2007d001.mat", _content())
    _write_nc(tmp_path / "nc" / "mine_2007d001.nc", _content(), cf_time,
              alt_per_level)
    a, b = _load(tmp_path / "mat"), _load(tmp_path / "nc")
    xr.testing.assert_identical(a.drop_attrs(), b.drop_attrs())
    assert b.attrs["files_read"] == "mine_2007d001.nc"


def test_netcdf_time_units_checked(tmp_path):
    _write_nc(tmp_path / "mine_2007d001.nc", _content(), cf_time=True)
    with netCDF4.Dataset(tmp_path / "mine_2007d001.nc", "a") as f:
        f["Time"].units = "hours"
    with pytest.raises(ValueError, match="CF units"):
        _load(tmp_path)
