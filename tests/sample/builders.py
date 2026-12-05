"""Synthetic inputs for the tests: a minimal valid limb "profile" Dataset on a
great-circle track, an AIRS-like native swath, and a small gridded field."""

import numpy as np
import xarray as xr

from atmosgw.curate.atmosphere import height_to_pressure
from atmosgw.curate.data import states
from atmosgw.curate.data.formats import FORMATS
from atmosgw.curate.geodesy import km2deg, reckon
from atmosgw.sample.fields.analytic import PlaneWave, field_on_grid, synthetic_field

PL = ("profile", "level")
LOS_NAME = "ViewDirectionAtNominalAltitude"


def make_obs(n_profiles=9, spacing_km=100.0, start=(40.0, -20.0), bearing=60.0,
             heights=None, los_value=None, with_los=True, temperature=None):
    """A HIRDLS-like profile Dataset: profiles about ``spacing_km`` apart along
    a great circle from ``start`` (lat, lon) in direction ``bearing``, levels
    18-60 km every 0.5 km, pressure from height_to_pressure (float64, as
    loaded), 15 s between profiles. ``los_value``: azimuth stored in the extra
    variable ViewDirectionAtNominalAltitude (default: the track bearing)."""
    heights = np.arange(18.0, 60.0 + 0.25, 0.5) if heights is None else heights
    shape = (n_profiles, heights.size)
    arc = km2deg(spacing_km * np.arange(n_profiles))
    lat, lon = reckon(start[0], start[1], arc, bearing)
    lat = np.repeat(np.asarray(lat)[:, None], heights.size, axis=1)
    lon = np.repeat(np.asarray(lon)[:, None], heights.size, axis=1)
    altitude = np.broadcast_to(heights, shape).copy()
    pressure = height_to_pressure(altitude)
    t0 = np.datetime64("2007-01-01T12:00:00", "us")
    time = t0 + (15 * np.arange(n_profiles))[:, None].astype("timedelta64[s]") \
        + np.zeros(shape, dtype="timedelta64[us]")
    if temperature is None:
        temperature = 220.0 + 0.1 * altitude
    temperature = np.asarray(temperature, dtype=np.float32)
    flag = states.new_flags(shape)
    ds = xr.Dataset({
        "latitude": (PL, lat, {"units": "degrees_north"}),
        "longitude": (PL, lon, {"units": "degrees_east"}),
        "time": (PL, time),
        "altitude": (PL, altitude, {"units": "km"}),
        "temperature": (PL, temperature, {
            "units": "K", "origin": "retrieved",
            "ancillary_variables": "temperature_flag temperature_uncertainty"}),
        "temperature_flag": (PL, flag, states.flag_attrs()),
        "temperature_uncertainty": (PL, np.full(shape, 1.0, dtype=np.float32), {
            "units": "K", "comment": "retrieval precision (1 sigma)"}),
        "pressure": (PL, pressure, {
            "units": "hPa", "origin": "derived",
            "ancillary_variables": "pressure_flag"}),
        "pressure_flag": (PL, states.new_flags(shape), states.flag_attrs()),
        "source_profile": (PL, np.broadcast_to(
            np.arange(1, n_profiles + 1)[:, None] * 10, shape).copy()),
    })
    if with_los:
        value = bearing if los_value is None else los_value
        ds[LOS_NAME] = (PL, np.full(shape, float(value)), {"units": "degree"})
    tracked = [n for n, v in FORMATS["profile"]["variables"].items()
               if v.get("tracked") and n not in ds.variables]
    ds.attrs = {a: "" for a in FORMATS["profile"]["attrs"]}
    ds.attrs.update(format="profile", format_version=3, instrument="TESTSCALAR",
                    product="temperature", data="raw",
                    characterisation="TESTSCALAR-placeholder/0",
                    options='{"synthetic": true}',
                    availability=states.format_availability(
                        {**{n: "not_requested" for n in tracked},
                         "pressure_uncertainty": "not_provided"}))
    ds.attrs["state_counts"] = states.counts_text({"temperature": flag})
    return ds


def make_swath(n_rows=4, product="3d", start=(10.0, 20.0), heading=190.0,
               heights=None, channels=("4mu", "15mu_low", "15mu_high")):
    """An AIRS-like native swath (load_nadir_sounders' layout): rows 18 km
    apart along a great circle from ``start`` towards ``heading``, 90 footprints
    per scan placed by the AIRS scan geometry (position i at ground arc R (zeta
    - theta) from the row's centre, to the right of travel for i > 45.5), 2.667 s
    between rows; 3-D levels ``heights`` (default 21-60 km every 3 km), 2-D the
    ``channels``. One granule, one segment, every value 230 K."""
    from atmosgw.sample.nadir import zenith_angle

    scan = {"centre_position": 45.5, "step_degrees": 1.1, "orbit_height_km": 705.0}
    position = np.arange(1, 91)
    zeta = zenith_angle(position, scan)
    theta = 1.1 * (position - 45.5)
    arc = np.deg2rad(np.abs(zeta - theta)) * 6371.0  # km from the nadir point
    side = np.where(position > 45.5, 90.0, -90.0)
    c_lat, c_lon = reckon(start[0], start[1], km2deg(18.0 * np.arange(n_rows)),
                          heading)
    c_lat, c_lon = np.asarray(c_lat)[:, None], np.asarray(c_lon)[:, None]
    lat, lon = reckon(c_lat, c_lon, km2deg(arc)[None, :], heading + side[None, :])
    lat, lon = np.asarray(lat), np.asarray(lon)
    t0 = np.datetime64("2020-01-20T10:00:00", "us")
    time = t0 + (np.arange(n_rows)[:, None] * 2667000
                 + np.arange(90)[None, :] * 20000).astype("timedelta64[us]")
    ac = ("along_track", "cross_track")
    three_d = product == "3d"
    if three_d:
        heights = np.arange(21.0, 60.5, 3.0) if heights is None else heights
        dims, extra = ac + ("level",), len(heights)
        main = "temperature"
    else:
        dims, extra = ac + ("channel",), len(channels)
        main = "brightness_temperature"
    shape = (n_rows, 90, extra)
    flag = states.new_flags(shape)
    ds = xr.Dataset({
        "latitude": (ac, lat, {"units": "degrees_north"}),
        "longitude": (ac, lon, {"units": "degrees_east"}),
        "time": (ac, time),
        main: (dims, np.full(shape, 230.0, dtype=np.float32),
               {"units": "K", "origin": "retrieved" if three_d else "measured",
                "ancillary_variables": f"{main}_flag"}),
        f"{main}_flag": (dims, flag, states.flag_attrs()),
        "granule": (("along_track",), np.ones(n_rows, dtype=np.int32)),
        "granule_day": (("along_track",), np.full(n_rows, np.datetime64(
            "2020-01-20", "us"))),
        "segment": (("along_track",), np.ones(n_rows, dtype=np.int32)),
    })
    if three_d:
        ds["altitude"] = (("level",), np.asarray(heights, float), {"units": "km"})
    else:
        ds["channel_name"] = (("channel",), np.array(channels, dtype=str))
    tracked = [n for n, v in FORMATS["swath"]["variables"].items()
               if v.get("tracked") and n not in ds.variables]
    ds.attrs = {a: "" for a in FORMATS["swath"]["attrs"]}
    ds.attrs.update(format="swath", format_version=2, instrument="AIRS",
                    product=product, data="raw",
                    characterisation=f"AIRS-{product.upper()}-placeholder/0",
                    options='{"keep_outliers": false}',
                    spatial_dims="along_track cross_track" + (" level" if three_d
                                                              else ""),
                    availability=states.format_availability(
                        {**{n: "not_requested" for n in tracked},
                         f"{main}_uncertainty": "not_provided"}))
    ds.attrs["state_counts"] = states.counts_text({main: flag})
    return ds


def small_grid(lon=None, lat=None, pressure=None, constant=None, wave=None):
    """Axes of a small global grid and (optionally) values: a constant, or
    the values of a plane wave on it."""
    lon = np.arange(0.0, 360.0, 2.5) if lon is None else lon
    lat = np.arange(-90.0, 90.0 + 1, 2.5) if lat is None else lat
    pressure = np.array([100.0, 30.0, 10.0, 3.0, 1.0, 0.3]) if pressure is None \
        else pressure
    if constant is not None:
        return lon, lat, pressure, np.full((pressure.size, lat.size, lon.size),
                                           constant)
    if wave is not None:
        field = synthetic_field([wave], background=250.0)
        return lon, lat, pressure, field_on_grid(field, lon, lat, pressure)._values
    return lon, lat, pressure, None


__all__ = ["LOS_NAME", "PlaneWave", "make_obs", "make_swath", "small_grid"]
