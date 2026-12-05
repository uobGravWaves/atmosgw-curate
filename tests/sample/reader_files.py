"""Tiny model files in the layouts the readers open, made with netCDF4 from a
known analytic field, for tests/sample/test_sample_readers.py. Packing: shorts with a
scale
and offset and a fill value, as the real files that have them."""

import netCDF4
import numpy as np

LON = np.arange(-180.0, 180.0, 15.0)  # ERA5 and MERRA-2 style
LON360 = np.arange(0.0, 360.0, 15.0)  # JAWARA and JRA-3Q style
LAT = np.arange(-90.0, 90.1, 15.0)
SCALE, OFFSET = 0.01, 230.0  # packing of t: resolution SCALE, error <= SCALE / 2
LNSP_SCALE, LNSP_OFFSET = 1e-5, 11.5
FILL = -32767
N_LEV = 137


def analytic(lat, lon, level, hour):
    """T(lat, lon, level index, hour) in K: smooth, 215 to 275 K."""
    return (230.0 + 0.3 * level[:, None, None] + 0.25 * lat[None, :, None] / 15.0
            + 0.2 * np.sin(np.deg2rad(lon))[None, None, :] * 10.0 + 0.05 * hour)


def surface_pressure(lat, lon, hour):
    """Surface pressure (Pa), 96000 to 104000, varying from column to column."""
    return (100000.0 + 3000.0 * np.cos(np.deg2rad(2 * lon))[None, :]
            + 1000.0 * np.sin(np.deg2rad(lat))[:, None] + 20.0 * hour)


def _packed(ds, name, dims, scale, offset, data, fill=FILL):
    var = ds.createVariable(name, "i2", dims, fill_value=fill)
    var.scale_factor, var.add_offset = scale, offset
    var[:] = data
    return var


def write_era5(path, day, hours=range(0, 24, 3), new=False, lnsp=True, lat_down=True):
    """One daily ERA5 file. ``day``: ``np.datetime64`` day. ``new``: layout of the
    recent files (floats, ``valid_time`` in seconds since 1970); else the old one
    (packed shorts, ``time`` in hours since 1900). A fill value is written at
    one cell of ``t`` (step 0, level 2, latitude 3, longitude 4)."""
    lat = LAT[::-1] if lat_down else LAT
    level = np.arange(N_LEV)
    base = day.astype("datetime64[s]")
    t = np.stack([analytic(lat, LON, level, h) for h in hours])
    ps = np.stack([surface_pressure(lat, LON, h) for h in hours])
    ds = netCDF4.Dataset(path, "w")
    tname, lname = ("valid_time", "model_level") if new else ("time", "level")
    ds.createDimension(tname, len(hours))
    ds.createDimension(lname, N_LEV)
    ds.createDimension("latitude", lat.size)
    ds.createDimension("longitude", LON.size)
    ds.createVariable("longitude", "f4", ("longitude",))[:] = LON
    ds.createVariable("latitude", "f4", ("latitude",))[:] = lat
    ds.createVariable(lname, "i4", (lname,))[:] = level + 1
    when = ds.createVariable(tname, "i8" if new else "i4", (tname,))
    if new:
        when.units = "seconds since 1970-01-01"
        when[:] = (base - np.datetime64("1970-01-01", "s")).astype(np.int64) \
            + np.array(hours) * 3600
    else:
        when.units = "hours since 1900-01-01 00:00:00.0"
        when[:] = (base - np.datetime64("1900-01-01", "s")).astype(np.int64) // 3600 \
            + np.array(hours)
    dims = (tname, lname, "latitude", "longitude")
    t = np.ma.masked_array(t, mask=np.zeros(t.shape, bool))
    t[0, 2, 3, 4] = np.ma.masked
    if new:
        var = ds.createVariable("t", "f4", dims, fill_value=np.nan)
        var[:] = t.filled(np.nan)
        if lnsp:
            ds.createVariable("lnsp", "f4", (tname, "latitude", "longitude"))[:] = \
                np.log(ps)
    else:
        _packed(ds, "t", dims, SCALE, OFFSET, t)
        if lnsp:
            _packed(ds, "lnsp", (tname, "latitude", "longitude"), LNSP_SCALE,
                    LNSP_OFFSET, np.log(ps))
    ds.close()


def raw_decoded(path, name):
    """The variable decoded independently of netCDF4's auto-scaling:
    ``short * scale + offset`` (NaN at the fill value), or the floats."""
    with netCDF4.Dataset(path) as ds:
        var = ds[name]
        var.set_auto_maskandscale(False)
        raw = var[:]
        if raw.dtype.kind == "i":
            out = raw.astype(np.float64) * var.scale_factor + var.add_offset
            return np.where(raw == var._FillValue, np.nan, out)
        return np.where(np.isnan(raw), np.nan, raw.astype(np.float64))


def write_pressure_levels(path, day, name, hours, level_hpa, to_unit, level_name,
                          dead_top=True):
    """A JAWARA (``level`` in hPa) or JRA-3Q (``pressure`` in Pa) daily file:
    packed shorts, levels in the order given (descending pressure along the
    file as in the archive for the top), the last level entirely missing if
    ``dead_top`` and level 0 missing in the southernmost row."""
    level = np.asarray(level_hpa, dtype=np.float64)
    t = np.stack([analytic(LAT, LON360, np.arange(level.size), h) for h in hours])
    t = np.ma.masked_array(t, mask=np.zeros(t.shape, bool))
    t[:, 0, 0, :] = np.ma.masked
    if dead_top:
        t[:, -1] = np.ma.masked
    ds = netCDF4.Dataset(path, "w")
    ds.createDimension("time", len(hours))
    ds.createDimension(level_name, level.size)
    ds.createDimension("lat", LAT.size)
    ds.createDimension("lon", LON360.size)
    ds.createVariable("lon", "f8", ("lon",))[:] = LON360
    ds.createVariable("lat", "f8", ("lat",))[:] = LAT
    ds.createVariable(level_name, "f8", (level_name,))[:] = level * to_unit
    when = ds.createVariable("time", "i4", ("time",))
    when.units = "hours since 1900-01-01 00:00:00"
    when[:] = (day.astype("datetime64[s]") - np.datetime64("1900-01-01", "s")
               ).astype(np.int64) // 3600 + np.array(hours)
    _packed(ds, "t", ("time", level_name, "lat", "lon"), SCALE, OFFSET, t)
    ds.close()


def write_merra2(path, day, hours=range(0, 24, 3), n_lev=6):
    """A MERRA-2 daily file: ``T`` and ``PL`` (Pa, floats, fill 1e15), level 1 at
    the top, ``time`` in minutes since the day; one fill value in ``T`` (step 0,
    level 2, latitude 3, longitude 4)."""
    level = np.arange(n_lev)
    t = np.stack([analytic(LAT, LON, level, h) for h in hours])
    ps = np.stack([surface_pressure(LAT, LON, h) for h in hours])
    pl = (50.0 * 4.0 ** level)[None, :, None, None] * (ps / 1e5)[:, None]
    ds = netCDF4.Dataset(path, "w")
    ds.createDimension("time", len(hours))
    ds.createDimension("lev", n_lev)
    ds.createDimension("lat", LAT.size)
    ds.createDimension("lon", LON.size)
    ds.createVariable("lon", "f8", ("lon",))[:] = LON
    ds.createVariable("lat", "f8", ("lat",))[:] = LAT
    ds.createVariable("lev", "f8", ("lev",))[:] = level + 1.0
    when = ds.createVariable("time", "i4", ("time",))
    when.units = f"minutes since {str(day)} 00:00:00"
    when[:] = np.array(hours) * 60
    dims = ("time", "lev", "lat", "lon")
    var = ds.createVariable("T", "f4", dims, fill_value=1e15)
    t = np.ma.masked_array(t, mask=np.zeros(t.shape, bool))
    t[0, 2, 3, 4] = np.ma.masked
    var[:] = t
    ds.createVariable("PL", "f4", dims, fill_value=1e15)[:] = pl
    ds.close()
