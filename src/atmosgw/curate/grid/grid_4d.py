"""Fields on a regular 4-D grid (time, x, y, level) as "grid_4d" Datasets
(PRELIMINARY).

x and y are km on a plane tangent to the Earth at a centre point (azimuthal
equidistant: distance and bearing from the centre are kept exactly), x east
and y north at the centre. Away from the centre the grid directions turn
from east/north (by about the longitude offset times sin(latitude)) and
distances stretch (by under 0.5 % within 1000 km); ``wave_parameters``
rotates wavenumbers with the local directions, so only the stretch is left.
"""

import json

import numpy as np
import xarray as xr

from atmosgw.curate import __version__
from atmosgw.curate.analysis.detrend import REGULAR_GRID_TOLERANCE, _spread
from atmosgw.curate.atmosphere import height_to_pressure
from atmosgw.curate.data import states
from atmosgw.curate.data.formats import FORMATS
from atmosgw.curate.geodesy import EARTH_RADIUS_KM, reckon
from atmosgw.curate.grid._common import gridding_attr
from atmosgw.curate.obs._common import COORD_ATTRS

_NAME = "grid_4d"
_DIMS = ("time", "x", "y", "level")
_UNITS = {"temperature": "K", "pressure": "hPa", "eastward_wind": "m s-1",
          "northward_wind": "m s-1", "upward_wind": "m s-1"}


def grid_4d(source, *, centre=None, x_km=None, y_km=None, altitude_km=None,
            times=None, variables=None, dims=None, instrument="unknown",
            product="4d", data="raw"):
    """A "grid_4d" Dataset (time, x, y, level) from a model field or a field
    already on a regular km grid (PRELIMINARY).

    Parameters
    ----------
    source : GriddedField, dict of them, or xarray.Dataset
        A field (``open_era5``, ``open_model``, ``from_dataset``; a dict
        ``{"temperature": field_t, "eastward_wind": field_u, ...}`` for
        several): evaluated (bilinear in the horizontal, the field's own
        vertical interpolation) at the grid nodes, at its own time steps (no
        interpolation in time). Needs ``centre``, ``x_km``, ``y_km``,
        ``altitude_km``. ``altitude_km`` is a pressure altitude: the field is
        evaluated at ``height_to_pressure(altitude_km)`` (US Standard
        Atmosphere).
        An ``xarray.Dataset`` already on the grid: its variables are copied.
        ``dims`` names its (time, x, y, level) dimensions (default those
        names); x, y must be ascending km coordinates (units "m" are
        converted; other units refused) and level an ascending altitude in
        km. Latitude and longitude come from ``centre`` (where x = y
        = 0) unless it has ``latitude`` and ``longitude`` on (x, y).
    centre : (latitude, longitude)
        Tangent point of the plane, degrees.
    x_km, y_km, altitude_km : 1-D arrays
        Grid nodes (field sources only); regular and ascending.
    times : array of datetime64, optional
        Field sources: the time steps to keep (each must be one of the
        field's); default all.
    variables : dict, optional
        ``{format name: name in source}`` for a Dataset source; default
        the format names present (temperature, pressure, eastward_wind,
        northward_wind, upward_wind).
    instrument, product, data : str
        Recorded in the attributes.

    Returns
    -------
    xarray.Dataset
        Format "grid_4d" (docs/formats.md): data float32 on (time, x, y,
        level) with flags (``missing`` at NaN) and origin; ``distance_x``,
        ``distance_y`` (km), ``altitude`` (km), ``latitude``/``longitude`` on
        (x, y), ``time``; attribute ``gridding``. Every regular step is
        checked (1 %, ``REGULAR_GRID_TOLERANCE``), time included.

    >>> t = open_era5(("2007-01-10", "2007-01-12"))  # doctest: +SKIP
    >>> g = grid_4d(t, centre=(-55, -65), x_km=np.arange(-1500, 1501, 50),
    ...             y_km=np.arange(-1000, 1001, 50),
    ...             altitude_km=np.arange(20, 50.1, 1.5))  # doctest: +SKIP
    """
    if isinstance(source, xr.Dataset):
        values, x, y, alt, time, lat, lon, info = _from_dataset(
            source, centre, variables, dims)
    else:
        fields = source if isinstance(source, dict) else {"temperature": source}
        values, x, y, alt, time, lat, lon, info = _from_fields(
            fields, centre, x_km, y_km, altitude_km, times)
    unknown = set(values) - set(_UNITS)
    if unknown:
        raise ValueError(f"unknown variable name(s) {sorted(unknown)}; use "
                         f"{', '.join(_UNITS)}.")
    for name, axis in (("distance_x", x), ("distance_y", y), ("altitude", alt)):
        _check_regular(name, axis)
    if time.size > 1:
        _check_regular("time", (time - time[0]) / np.timedelta64(1, "s"))

    out = {}
    flags = {}
    for name, v in values.items():
        v = np.asarray(v, dtype=np.float32)
        flag = states.new_flags(v.shape)
        states.set_state(flag, np.isnan(v), "missing")
        flags[name] = flag
        out[name] = (_DIMS, v, {
            "units": _UNITS[name], "origin": info["origin"],
            "ancillary_variables": f"{name}_flag"})
        out[f"{name}_flag"] = (_DIMS, flag, states.flag_attrs())
    tracked = [n for n, s in FORMATS["grid_4d"]["variables"].items()
               if s.get("tracked")]
    availability = {n: "not_requested" for n in tracked if n not in values}
    availability.update({f"{n}_uncertainty": "not_provided" for n in values})
    coords = {
        "time": (("time",), time.astype("datetime64[us]"), dict(COORD_ATTRS["time"])),
        "distance_x": (("x",), x, {"units": "km", "long_name":
                                   "distance east of the centre, on the tangent "
                                   "plane"}),
        "distance_y": (("y",), y, {"units": "km", "long_name":
                                   "distance north of the centre, on the "
                                   "tangent plane"}),
        "altitude": (("level",), alt, {**COORD_ATTRS["altitude"],
                                       "comment": info["altitude_comment"]}),
        "latitude": (("x", "y"), lat, dict(COORD_ATTRS["latitude"])),
        "longitude": (("x", "y"), lon, dict(COORD_ATTRS["longitude"])),
    }
    first, last = (str(t) for t in (time[0], time[-1])) if time.size else ("", "")
    settings = {"centre": info["centre"], "source": info["source"]}
    native = {"shape": [int(time.size), int(x.size), int(y.size), int(alt.size)]}
    attrs = {
        "format": "grid_4d", "format_version": FORMATS["grid_4d"]["version"],
        "instrument": str(instrument), "product": str(product),
        "characterisation": f"{instrument}-4D-placeholder/0", "data": str(data),
        "time_range": f"{first} to {last}",
        "availability": states.format_availability(availability),
        "source": "atmosgw.curate.grid.grid_4d",
        "atmosgw_curate_version": __version__,
        "options": json.dumps(settings), "files_read": "", "files_not_found": "",
        "multiple_matches": "",
        "state_counts": states.counts_text(flags),
        "gridding": gridding_attr(_NAME, settings, native),
    }
    return xr.Dataset(out, coords=coords, attrs=attrs)


# supporting functions


def _check_regular(name, axis):
    axis = np.asarray(axis, dtype=np.float64)
    if axis.ndim != 1 or axis.size < 2:
        raise ValueError(f"{name} needs at least 2 values on one axis.")
    steps = np.diff(axis)
    if not np.all(steps > 0):
        raise ValueError(f"{name} must be strictly ascending.")
    if axis.size > 2 and not abs(_spread(steps)) < REGULAR_GRID_TOLERANCE:
        raise ValueError(f"{name} is not regular: its steps vary by "
                         f"{100 * abs(_spread(steps)):.2g} % (limit "
                         f"{100 * REGULAR_GRID_TOLERANCE:g} %).")


def _plane_to_earth(centre, x, y):
    """Latitude, longitude (x, y) of tangent-plane nodes, azimuthal equidistant."""
    lat0, lon0 = (float(c) for c in centre)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    arc = np.degrees(np.hypot(xx, yy) / EARTH_RADIUS_KM)
    lat, lon = reckon(lat0, lon0, arc, np.degrees(np.arctan2(xx, yy)))
    return np.asarray(lat, dtype=np.float64), np.asarray(lon, dtype=np.float64)


def _from_fields(fields, centre, x_km, y_km, altitude_km, times):
    if centre is None or x_km is None or y_km is None or altitude_km is None:
        raise ValueError("a field source needs centre, x_km, y_km and "
                         "altitude_km.")
    x, y, alt = (np.asarray(a, dtype=np.float64).ravel()
                 for a in (x_km, y_km, altitude_km))
    lat, lon = _plane_to_earth(centre, x, y)
    pressure = np.asarray(height_to_pressure(alt), dtype=np.float64)
    reference = next(iter(fields.values()))
    if reference.times is None:
        raise ValueError("the field has no time axis.")
    field_times = np.asarray(reference.times).astype("datetime64[us]")
    wanted = field_times if times is None else np.atleast_1d(
        np.asarray(times).astype("datetime64[us]"))
    index = []
    for t in wanted:
        hit = np.flatnonzero(field_times == t)
        if not hit.size:
            raise ValueError(f"time {t} is not a time step of the field.")
        index.append(int(hit[0]))
    values = {}
    for name, field in fields.items():
        if not np.array_equal(np.asarray(field.times).astype("datetime64[us]"),
                              field_times):
            raise ValueError(f"{name}: the fields' time steps differ.")
        out = np.empty((len(index), x.size, y.size, alt.size), dtype=np.float32)
        for k, ti in enumerate(index):
            v, _ = field.evaluate(lon[:, :, None], lat[:, :, None],
                                  pressure[None, None, :], ti)
            out[k] = np.broadcast_to(v, out.shape[1:])
        values[name] = out
    info = {"origin": "derived", "centre": [float(c) for c in centre],
            "source": "; ".join(f"{n}: {getattr(f, 'description', '')}"
                                for n, f in fields.items()),
            "altitude_comment": "pressure altitude: the field was evaluated at "
                                "height_to_pressure(altitude) (US Standard "
                                "Atmosphere)"}
    return values, x, y, alt, field_times[index], lat, lon, info


def _from_dataset(ds, centre, variables, dims):
    t_dim, x_dim, y_dim, z_dim = dims or _DIMS
    if variables is None:
        variables = {n: n for n in _UNITS if n in ds}
    if not variables:
        raise ValueError(f"no variable to copy: name them with variables= "
                         f"({', '.join(_UNITS)}).")
    values = {}
    for name, given in variables.items():
        da = ds[given]
        if set(da.dims) != {t_dim, x_dim, y_dim, z_dim}:
            raise ValueError(f"{given!r} has dimensions {da.dims}, not "
                             f"{(t_dim, x_dim, y_dim, z_dim)}.")
        values[name] = da.transpose(t_dim, x_dim, y_dim, z_dim).values
    # a dimension without a coordinate would give its index (0, 1, ...) as km,
    # and integer times would be read as microseconds since 1970
    absent = [d for d in (t_dim, x_dim, y_dim, z_dim) if d not in ds.coords]
    if absent:
        raise ValueError(f"the Dataset has no coordinate values for "
                         f"{', '.join(absent)}: give them (km for x, y and level, "
                         "datetime64 for time).")
    if ds[t_dim].dtype.kind != "M":
        raise ValueError(f"{t_dim!r} is {ds[t_dim].dtype}, not datetime64: give the "
                         "times as datetime64.")
    x, y, alt = (np.asarray(ds[d].values, dtype=np.float64)
                 for d in (x_dim, y_dim, z_dim))
    x, y = (_in_km(ds[d], values) for d, values in ((x_dim, x), (y_dim, y)))
    time = np.asarray(ds[t_dim].values).astype("datetime64[us]")
    if "latitude" in ds and "longitude" in ds:
        lat = np.asarray(ds["latitude"].transpose(x_dim, y_dim).values, np.float64)
        lon = np.asarray(ds["longitude"].transpose(x_dim, y_dim).values,
                         np.float64)
        lon = np.where(lon > 180, lon - 360, lon)
        centre = None if centre is None else [float(c) for c in centre]
    elif centre is None:
        raise ValueError("give centre=(latitude, longitude) of x = y = 0, or "
                         "latitude and longitude on (x, y) in the Dataset.")
    else:
        lat, lon = _plane_to_earth(centre, x, y)
        centre = [float(c) for c in centre]
    info = {"origin": "mixed", "centre": centre,
            "source": str(ds.attrs.get("title", "xarray.Dataset")),
            "altitude_comment": "as given"}
    return values, x, y, alt, time, lat, lon, info


def _in_km(coord, values):
    """x or y in km by its units attribute: none or km as they are, m / 1000;
    other units refused."""
    units = str(coord.attrs.get("units", "km")).strip().lower()
    if units in ("km", "kilometre", "kilometres", "kilometer", "kilometers"):
        return values
    if units in ("m", "metre", "metres", "meter", "meters"):
        return values / 1000.0
    raise ValueError(f"{coord.name!r} has units {coord.attrs['units']!r}: give x "
                     "and y in km (or m).")

