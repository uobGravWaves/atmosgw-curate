"""Fixtures shared by the limb tests: the synthetic Misc files of
test_limb_known.py (also used by test_grid_limb.py) and the one-profile Misc
file writer of test_limb_selection.py (also used by test_grid_limb.py).

Helper (imported by tests as ``from conftest import mark_gridded``):
mark_gridded, which marks a hand-built Dataset on a regular grid as gridded,
for the tests of what comes after the gridders (detrend, analyse_waves,
to_profiles)."""

import netCDF4
import numpy as np
import pytest
from scipy.io import savemat

from atmosgw.curate.atmosphere import height_to_pressure
from atmosgw.curate.grid._common import gridding_attr
from atmosgw.curate.matlab_time import datenum

SYN_LEV = np.arange(10, 52, 2, dtype=float)  # levels of the synthetic files, km


def mark_gridded(ds):
    """ds, a hand-built Dataset already on a regular grid, with a 'gridding'
    attribute as the gridders write it (gridder "mark_gridded", no settings),
    so that detrend and to_profiles take it; returns ds (changed in place)."""
    ds.attrs["gridding"] = gridding_attr("mark_gridded", {}, {})
    return ds


@pytest.fixture(scope="module")
def syn(tmp_path_factory):
    """Write the synthetic files; return their folder.

    2007-01-01 and 2007-01-02, 8 profiles x 21 levels per day; profile k (1-8)
    has heights 10:2:50 km + 0.3k, Temp = 200 + 1.5 * Alt, Lat linspace(-60,
    60, 8), Lon linspace(-157.5, 157.5, 8), and time (k - 0.5)/8 of the day.
    """
    folder = tmp_path_factory.mktemp("synthetic")
    (folder / "sampler").mkdir()
    n_prof, n_lev = 8, SYN_LEV.size
    d0 = datenum(2007, 1, 1)
    for day in (0, 1):
        tag = f"2007d{day + 1:03d}"
        alt = 0.3 * np.arange(1, n_prof + 1)[:, None] + SYN_LEV
        s = {
            "Alt": alt,
            "Lat": np.tile(np.linspace(-60, 60, n_prof)[:, None], (1, n_lev)),
            "Lon": np.tile(np.linspace(-157.5, 157.5, n_prof)[:, None], (1, n_lev)),
            "Time": np.tile(d0 + day + (np.arange(1, n_prof + 1)[:, None] - 0.5)
                            / n_prof, (1, n_lev)),
            "Temp": 200 + 1.5 * alt,
        }
        savemat(folder / f"synlin_{tag}.mat", s)
        # pressure in the first day's file only (the second day's is estimated)
        savemat(folder / f"synpres_{tag}.mat",
                {**s, "Pres": height_to_pressure(alt)} if day == 0 else s)

        b = {k: v.copy() for k, v in s.items()}
        if day == 0:
            b["Lat"][2, 4] = 95
            b["Temp"][5, 6] = 50
        savemat(folder / f"synbad_{tag}.mat", b)

        savemat(folder / f"syn3d_{tag}.mat",
                {**s, "Extra3": s["Temp"][:, :, None] * np.arange(1, 4)})

        p = {k: v for k, v in s.items() if k != "Temp"}
        p["Temp_Residual"] = 0.1 * alt
        p["Temp_PW"] = alt[:, :, None] * np.arange(1, 5)
        if day == 0:
            p["Lat"] = p["Lat"].copy()
            p["Lat"][2, 4] = 95
        p["Meta"] = np.array([[7.0]])
        savemat(folder / f"synpw_{tag}.mat", p)

        x = dict(s)
        x["PerPointT"] = s["Temp"].T
        x["PerProf"] = 10.0 * np.arange(1, n_prof + 1)[:, None]
        x["PerLev"] = (SYN_LEV + 0.5)[None, :]
        x["Meta"] = np.array([[7.0]])
        x["TempMeta"] = np.array([[3.0]])
        x["FlagVar"] = np.tile(np.mod(np.arange(n_lev), 3).astype(float), (n_prof, 1))
        savemat(folder / f"synext_{tag}.mat", x)

        w = dict(s)
        w["Lon"] = np.tile(np.array([190, -190, 350, -350, 0, 10, 20, 30.0])[:, None],
                           (1, n_lev))
        savemat(folder / f"synlon_{tag}.mat", w)

        if day == 0:  # (sampler netCDF day file, [levels x profiles])
            sampled = {"Alt": alt.T, "Lat": s["Lat"].T, "Lon": s["Lon"].T,
                       "Time": s["Time"].T, "Temp": s["Temp"].T,
                       "Prs": height_to_pressure(alt).T,
                       "ObsProf": np.tile(np.arange(1, n_prof + 1.0), (n_lev, 1))}
            with netCDF4.Dataset(folder / "sampler" / "model-2007d001.nc", "w") as f:
                f.createDimension("level", n_lev)
                f.createDimension("profile", n_prof)
                for name, value in sampled.items():
                    f.createVariable(name, "f8", ("level", "profile"))[:] = value
    return folder


@pytest.fixture
def write_mine():
    """The writer of one Misc day file "mine_2007d001.mat" (identifier "mine"):
    write_mine(folder, temp, lat=10.0, lon=20.0, heights=(20, 22, 24),
    **extra) writes profiles with the temperatures `temp` ([profiles x levels])
    on `heights` (km), at one time, plus any extra variables."""

    def write(folder, temp, lat=10.0, lon=20.0, heights=(20.0, 22.0, 24.0), **extra):
        alt = np.atleast_2d(np.asarray(heights, dtype=float))
        temp = np.atleast_2d(np.asarray(temp, dtype=float))
        alt = np.broadcast_to(alt, temp.shape).copy()
        content = {"Alt": alt, "Temp": temp,
                   "Lat": np.broadcast_to(np.asarray(lat, float), temp.shape).copy(),
                   "Lon": np.broadcast_to(np.asarray(lon, float), temp.shape).copy(),
                   "Time": np.full(temp.shape, datenum(2007, 1, 1) + 0.5), **extra}
        savemat(folder / "mine_2007d001.mat", content)

    return write
