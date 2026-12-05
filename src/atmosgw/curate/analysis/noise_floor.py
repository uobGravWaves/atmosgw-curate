"""
Noise floor of the adjacent-profile wave amplitudes (``limb_pairs``) from
pairs of unrelated profiles (new and preliminary).

Adjacent profiles that see the same wave covary, but noise covaries with
chance amplitudes too. Following Wright and Gille (2013, GRL 40,
doi:10.1002/grl.50378), Sect. 3.2, real *uncorrelated* (non-adjacent)
profile pairs give the distribution of the covarying amplitude
``sqrt(abs(S_a conj(S_b)))`` expected from unrelated profiles, as a function
of height and vertical wavenumber, localised in space and season. A wave from
a real adjacent pair is significant if its ``amplitude_covarying`` is above
the 99th percentile. The paper's method is a modification of McDonald (2012,
JGR 117, D15106, Sect. 2), whose null is 10,000 Monte Carlo pairs of
uncorrelated AR(1) profiles; Wright and Gille use real non-adjacent pairs
instead. Only the paper's Sect. 3.2 was used; its numbers and equations are not
quoted here.

``make_noise_floor(records, var)`` builds the table of percentiles;
``apply_noise_floor(waves, floor)`` looks each wave of a ``limb_pairs``
analysis up in it. Neither alters its input.

Decisions (the user's; where they differ from the paper this is said)
---------------------------------------------------------------------
1. Kelvin, NOT normalised. The paper normalises the profiles (detrended and
   scaled by their standard deviation); here they are not scaled. DEPARTURE
   from the paper. The floor has the units of the input. Two OPTIONS (not in
   the paper): ``normalise=True``
   divides each profile's spectrum by its standard deviation (ddof 0) over its
   valid levels (``analyse_waves``' rule: not NaN, not filled), as the paper
   says it normalised its profiles; the floor is then dimensionless (units
   "1", attribute ``normalised``) and ``apply_noise_floor`` needs ``records``:
   it takes the percentile of ``amplitude_covarying / sqrt(sigma_a sigma_b)``
   and reports ``noise_floor`` in the waves' units (table value times
   ``sqrt(sigma_a sigma_b)``). ``noise_std`` (a number in the variable's
   units) replaces the records by synthetic white Gaussian noise: one profile
   per real profile, N(0, noise_std) on its valid levels and 0 elsewhere, put
   through ``analyse_waves`` with the same options; windows, pairing and
   generator are unchanged (attributes ``null_source`` "white_noise",
   ``noise_std``; otherwise "records"). Both together raise a ValueError.
2. Two null pools from the same null pairs, both stored (dimension ``null``):
   ``"values"`` (the paper): the amplitude of every cospectrum value at each
   (level, scale); ``"peaks"`` (NEW, not in the paper): only the amplitudes
   the detector itself picks in each null pair (same ``n_waves``,
   ``peak_rule``, ``drop_first_scale`` and scale handling as ``limb_pairs``:
   one shared code path), at their (level, scale). Picks flagged ``no_peak``
   are not added.
3. Sampling: every analysed profile in a window is used (no subsampling);
   each is paired with ``partners`` others drawn at random without
   replacement from the same window, never itself, and only partners whose
   time differs by at least ``min_separation_hours``. Ordered pairs (a = the
   profile, b = the partner). ``numpy.random.default_rng(seed)``.
4. Localisation, default ``layout="sliding"``: window centres every 5 deg
   latitude (-87.5 ... 87.5), 30 deg longitude (-180 ... 150, cyclic) and 15
   days of year (1, 16, ... ; cyclic over 365.25 days); half-widths 5 deg,
   30 deg (cyclic) and 15.5 days (calendar season pooled over all years).
   Centres and half-widths are arguments; explicit centres restrict the
   region. Longitude half-width 180 is a zonal band. ``per_year=True``: the
   day axis is absolute time (``datetime64`` centres, default every 15 days
   over the data), windows +- half-width days, not pooled over years.
   ``layout="paper"``: the paper's fixed boxes, 10 x 60 deg (edges
   -90:10:90, -180:60:180), calendar months pooled over years, disjoint
   random pairs (each profile in at most one pair, same time rule), at most
   ``paper_pairs`` per box; centres and half-widths are ignored; the day axis
   is the month, stored as the day of year of the middle of the month, with
   attribute ``layout="paper"``. ``keys``: names of per-profile categorical
   variables of ``records`` (``profile`` dimension), e.g. ascending or
   descending; each adds a dimension (its unique values) and null pairs are
   formed only within one value.
5. Stored percentiles ``PERCENTILES``. A percentile p of a (cell, level,
   scale) is NaN unless at least ``min_tail`` samples lie above it, i.e.
   n (1 - p / 100) >= min_tail. The "peaks" pool is sparse (picks only), so
   its upper percentiles are often NaN.
6. Uncertainty: ``bootstrap`` cluster-bootstrap replicates: the window's
   profiles are resampled with replacement and each drawn profile brings its
   own pairs (those where it is member a); the percentiles are recomputed and
   their standard deviation is ``noise_amplitude_se``. This ignores the
   dependence through shared partners: approximate. ``bootstrap=0`` omits it.
7. A profile's time and position for the windows: the median over levels of
   its latitude, longitude (about the circular mean) and time.

Inputs and outputs
------------------
``make_noise_floor(records, var=None, *, layout="sliding", lat_centres=None,
lon_centres=None, day_centres=None, lat_half_width=5.0, lon_half_width=30.0,
day_half_width=15.5, per_year=False, keys=None, partners=10,
min_separation_hours=24.0, paper_pairs=2500, min_tail=10, bootstrap=20,
seed=0, normalise=False, noise_std=None, verbose=False, **wave_options)``
-> ``xarray.Dataset``.

``records``: gridded, detrended limb Dataset (what ``analyse_waves``
accepts); ``var`` (None: ``temperature``) the detrended variable;
``wave_options`` are those of ``analyse_waves`` (``limb_pairs``), which is
called with ``full_spectrum=True`` and gives each profile's S-transform, so
the null amplitudes are made by the transform the real pairs use. Profiles
not analysed (NaN spectrum) or without position or time are left out. A
whole cell is held in memory as [pair x level x scale] float32 (twice).

Output (float32; the Dataset is saved with plain ``Dataset.to_netcdf`` and
read with ``xarray.load_dataset``: not through curate's ``to_netcdf``):

- ``noise_amplitude`` (null, day, latitude, longitude, [keys...], altitude,
  wavenumber, percentile), units of the input; ``noise_amplitude_se`` (same,
  with bootstrap); ``sample_count`` (null, day, latitude, longitude,
  [keys...], altitude, wavenumber) int32; ``profile_count`` and ``pair_count``
  (day, latitude, longitude, [keys...]) int32.
- Coordinates: ``null`` ["values", "peaks"], ``day`` (day of year, or
  datetime64 with ``per_year``), ``latitude``, ``longitude`` (degrees),
  ``altitude`` (km, the records' levels), ``wavenumber`` (km^-1, the
  spectrum's), ``percentile``.
- Attributes: method, layout, per_year, partners, min_separation_hours,
  half-widths, min_tail, bootstrap, seed, keys (JSON), wave_options (JSON),
  n_waves, peak_rule, the records' instrument attributes and ``analysis``
  (the ``analyse_waves`` attribute of the spectra, used by ``apply_noise_floor``
  to check that the options agree).

``apply_noise_floor(waves, floor, *, null="values", floor_percentile=99.0,
mask=None, records=None, method=None)``: ``waves`` is ``limb_pairs`` output of
``analyse_waves`` or of ``wave_parameters``. Returns a copy with:

- ``noise_percentile`` (dims of ``amplitude_covarying``, float32, percent):
  where the amplitude falls in the local null distribution. The floor table is
  interpolated to the point (below), then amplitude to percentile linearly in
  the table (made non-decreasing by a running maximum). Below the lowest stored
  percentile 0, above the highest (99.9) 100; where the upper percentiles of the
  table are NaN (too few samples) an amplitude above the highest finite one
  reports that percentile (a lower bound). NaN where there is no floor or the
  amplitude is NaN.
- ``noise_floor``: the amplitude at ``floor_percentile`` (linear in percentile
  between stored ones).
- ``wave_flag`` bits 64 ``below_noise_floor`` (``noise_percentile`` below the
  threshold: ``mask`` if a number, else ``floor_percentile``) and 128
  ``no_noise_floor`` (a wave without a floor: outside the table, NaN table
  cells at the percentile, or key not in the floor). Never both.
- ``mask=None`` (or False): no value is changed (flags, never removal). ``mask=True``
  (threshold ``floor_percentile``) or a percentile: every float wave quantity
  with the dims of ``amplitude_covarying`` is set to NaN where below the
  threshold (not ``latitude``, ``longitude``, ``altitude``, ``time``,
  ``separation``, ``time_difference``, ``profile_a``, ``profile_b``,
  ``wave_flag``, ``noise_*`` or the ``background_*`` fields). Points without a
  floor are only flagged.
- Interpolation to a point: day of year of the point's time (time with
  ``per_year``); latitude linear between centres, the nearest centre up to
  half a centre step beyond the outermost, NaN further; longitude cyclic if
  the centres go round 360 deg (the gap from the last to the first is at most
  1.5 steps), else as latitude; day likewise over 365.25 days; altitude and
  wavenumber linear on the floor's axes (exact where the grids match), NaN
  outside. ``method`` "linear" or "nearest" applies to day, latitude and
  longitude (default "nearest" for ``layout="paper"``, which looks the month up
  from the time, else "linear"). A NaN in a table cell needed at a point
  means no floor there. With ``keys`` pass ``records`` (key value of member a,
  ``profile_a`` is 1-based). ``records`` must be the Dataset given to
  ``analyse_waves`` for ``waves``, unchanged (``profile_a``/``profile_b`` index
  it). The options of ``waves`` and ``floor`` that affect
  the spectrum or the peaks must agree (``c``, ``pad``, ``scales``, ``taper``,
  ``taper_length_km``, wavelength limits, ``n_waves``, ``peak_rule``,
  ``drop_first_scale``) or a ValueError is raised. The attribute ``noise_floor``
  records null, floor_percentile, mask, method and the floor's attributes.

Science
-------
- Method: Wright and Gille (2013), Sect. 3.2, as summarised above; decisions
  1, 2 and 6 are the user's departures or additions. The summary (real
  non-adjacent pairs, 10 x 60 degree monthly boxes, sqrt(abs(S_a conj(S_b))),
  99th percentile, normalised profiles) confirmed by C. Wright, 2026-12-05;
  McDonald (2012) Sect. 2 read 2026-12-05.
- Known answer used in the tests (derived here, not from the paper): for
  independent circular complex Gaussian voices with E|S|^2 = P_a, P_b, the
  product of the two Rayleigh amplitudes divided by sqrt(P_a P_b) / 2 exceeds u
  with probability u K1(u) (K1: modified Bessel function), so the 99th
  percentile of ``amplitude_covarying`` is sqrt(u99 sqrt(P_a P_b) / 2) with
  u99 K1(u99) = 0.01. The voices are not circular Gaussian at the ends of the
  profile and of the scale range.
- The floor is for the options it was made with. Pairs drawn from one window
  share profiles, so the samples are not independent; the bootstrap error is
  approximate.

Origin
------
New code (Wright and Gille, 2013, Sect. 3.2, as a method; no code of theirs
used). ``_pair_peaks`` was taken out of ``waves._pairs``, which is unchanged in
behaviour.

Validation
----------
``tests/test_noise_floor.py``; see ``docs/validation.md``.

Status
------
New and preliminary: the output layout, the "peaks" pool and the flag bits are
proposals. AI-written (Claude); not yet reviewed line by line.

Usage
-----
>>> from atmosgw.curate import detrend, analyse_waves  # doctest: +SKIP
>>> from atmosgw.curate import make_noise_floor, apply_noise_floor  # doctest: +SKIP
>>> d = detrend(ds, fill_nan="zero", fill_ends=True)  # doctest: +SKIP
>>> floor = make_noise_floor(d, bootstrap=0, n_waves=1)  # doctest: +SKIP
>>> floor.to_netcdf("floor.nc")  # doctest: +SKIP
>>> w = analyse_waves(d, "limb_pairs", n_waves=1)  # doctest: +SKIP
>>> w = apply_noise_floor(w, floor, mask=99)  # doctest: +SKIP

Change log
----------
2026/12/04 [Claude] initial version: make_noise_floor, apply_noise_floor
"""

import itertools
import json
import warnings
from time import perf_counter

import numpy as np
import xarray as xr

from atmosgw.curate import __version__
from atmosgw.curate.analysis.detrend import _noop, _progress
from atmosgw.curate.analysis.waves import (
    FLAG_BITS,
    FLAG_DTYPE,
    _pair_peaks,
    _prepare,
    analyse_waves,
)

PERCENTILES = (1, 5, 10, 25, 50, 75, 90, 95, 97.5, 99, 99.5, 99.8, 99.9)
NULLS = ("values", "peaks")
NOISE_FLAG_BITS = (("below_noise_floor", 64), ("no_noise_floor", 128))
YEAR_DAYS = 365.25
# options that change the spectrum or the picked peaks
SPECTRUM_OPTIONS = ("c", "pad", "scales", "taper", "taper_length_km",
                    "min_wavelength_km", "max_wavelength_km", "n_waves",
                    "peak_rule", "drop_first_scale")
# float variables of the waves that are not wave quantities (never masked)
NOT_MASKED = ("latitude", "longitude", "altitude", "time", "separation",
              "time_difference", "profile_a", "profile_b", "wave_flag",
              "noise_percentile", "noise_floor")
# interpolation weights this close to 0 or 1 are snapped, and altitude and
# wavenumber this close (in steps) to the ends of the floor's axes are covered:
# a float32 wavenumber is within about 1e-6 steps of its float64 grid value
WEIGHT_SNAP = 1e-4
TAIL_RTOL = 1e-9  # rounding allowed in n (100 - p) >= 100 min_tail
CHUNK = 100_000  # points looked up at once by apply_noise_floor
METHOD = ("Wright and Gille (2013, GRL 40, doi:10.1002/grl.50378) Sect. 3.2: "
          "percentiles of the covarying amplitude of non-adjacent profile "
          "pairs; not normalised; second pool of detected peaks added")


def make_noise_floor(records, var=None, *, layout="sliding", lat_centres=None,
                     lon_centres=None, day_centres=None, lat_half_width=5.0,
                     lon_half_width=30.0, day_half_width=15.5, per_year=False,
                     keys=None, partners=10, min_separation_hours=24.0,
                     paper_pairs=2500, min_tail=10, bootstrap=20, seed=0,
                     normalise=False, noise_std=None, verbose=False, **wave_options):
    """Percentiles of the covarying amplitude of unrelated profile pairs; see
    the module docstring."""
    say = print if verbose else _noop
    start = perf_counter()
    if layout not in ("sliding", "paper"):
        raise ValueError(f"layout is {layout!r}; use 'sliding' or 'paper'.")
    if normalise and noise_std is not None:
        raise ValueError("normalise and noise_std cannot be used together: "
                         "synthetic noise has no profile to normalise by.")
    var = var or "temperature"
    keys = list(keys or [])
    rng = np.random.default_rng(seed)

    # 1 each profile's spectrum, by the transform of the real pairs; with
    # noise_std, of white noise on each profile's valid levels (0 elsewhere)
    source = records
    if noise_std is not None or normalise:
        data = _prepare(records, var, True, {})  # analyse_waves' valid levels
    if noise_std is not None:
        name = f"{var}_perturbation"
        white = rng.normal(0.0, noise_std, data["missing"].shape)
        source = records.copy()
        source[name] = (("profile", "level"), np.where(data["missing"], np.nan, white),
                        records[name].attrs)
    spectra = analyse_waves(source, "limb_pairs", var, full_spectrum=True,
                            **wave_options)
    analysis = json.loads(spectra.attrs["analysis"])
    opt = analysis["options"]
    spec = (spectra["spectrum_real"].values
            + 1j * spectra["spectrum_imag"].values).astype(np.complex64)
    spec = spec.transpose(0, 2, 1)  # [profile x scale x level]
    if normalise:  # by each profile's standard deviation over its valid levels
        sigma = _profile_std(data)
        sigma = np.where(sigma > 0, sigma, np.nan).astype(np.float32)
        spec = spec / sigma[:, None, None]
    wavenumber = spectra["spectrum_wavenumber"].values
    n_prof, n_scale, n_lev = spec.shape
    altitude = np.nanmean(records["altitude"].transpose("profile", "level").values,
                          axis=0)

    # 2 each profile's position and time; windows
    lat, lon, time = _profile_position(records)
    valid = (np.isfinite(spec).any(axis=(1, 2)) & np.isfinite(lat)
             & np.isfinite(lon) & ~np.isnat(time))
    day = _day_of_year(time)
    hours = (time - np.datetime64("1970-01-01", "us")) / np.timedelta64(1, "h")
    key_values, key_masks = [], []
    for name in keys:
        values = np.asarray(records[name].values)
        unique = np.unique(values[valid])
        key_values.append(unique)
        key_masks.append(values[None, :] == unique[:, None])
    axes = _windows(layout, lat, lon, day, time, valid, lat_centres, lon_centres,
                    day_centres, lat_half_width, lon_half_width, day_half_width,
                    per_year)
    (lat_c, lon_c, day_c), (in_lat, in_lon, in_day) = axes

    # 3 pairs, pools, percentiles, bootstrap per cell
    cell_shape = (day_c.size, lat_c.size, lon_c.size) + tuple(
        k.size for k in key_values)
    n_perc = len(PERCENTILES)
    noise = np.full((2,) + cell_shape + (n_lev, n_scale, n_perc), np.nan, np.float32)
    noise_se = np.full_like(noise, np.nan) if bootstrap else None
    count = np.zeros((2,) + cell_shape + (n_lev, n_scale), np.int32)
    n_profiles = np.zeros(cell_shape, np.int32)
    n_pairs = np.zeros(cell_shape, np.int32)
    say(f"--> Noise floor: {int(valid.sum())} profiles, {np.prod(cell_shape)} cells, "
        f"layout {layout}")
    began = perf_counter()
    for done, cell in enumerate(np.ndindex(*cell_shape), start=1):
        member = valid & in_day[cell[0]] & in_lat[cell[1]] & in_lon[cell[2]]
        for j, mask in enumerate(key_masks):
            member &= mask[cell[3 + j]]
        members = np.flatnonzero(member)
        n_profiles[cell] = members.size
        if members.size >= 2:
            t = hours[members]
            a, b = (_draw_disjoint_pairs(t, min_separation_hours, paper_pairs, rng)
                    if layout == "paper"
                    else _draw_pairs(t, partners, min_separation_hours, rng))
            n_pairs[cell] = a.size
        if members.size >= 2 and a.size:
            pools = _pools(spec, members[a], members[b], opt)
            for i, pool in enumerate(pools):
                noise[(i,) + cell], count[(i,) + cell] = _percentiles(pool, min_tail)
            if bootstrap:
                se = _bootstrap(pools, a, members.size, bootstrap, min_tail, rng)
                for i in range(2):  # (no error where the percentile is NaN)
                    noise_se[(i,) + cell] = np.where(
                        np.isfinite(noise[(i,) + cell]), se[i], np.nan)
        _progress(say, "cells", done, int(np.prod(cell_shape)), began)

    # 4 the Dataset
    key_dims = tuple(keys)
    dims = ("day", "latitude", "longitude") + key_dims
    units = "1" if normalise else records[f"{var}_perturbation"].attrs.get("units", "")
    coords = {"null": ("null", list(NULLS)), "day": ("day", day_c),
              "latitude": ("latitude", lat_c, {"units": "degrees_north"}),
              "longitude": ("longitude", lon_c, {"units": "degrees_east"}),
              "altitude": ("altitude", altitude, {"units": "km"}),
              "wavenumber": ("wavenumber", wavenumber, {
                  "units": "km-1", "long_name": "vertical wavenumber of each scale"}),
              "percentile": ("percentile", np.array(PERCENTILES, float))}
    coords.update({k: (k, v) for k, v in zip(keys, key_values)})
    floor = xr.Dataset(coords=coords)
    amp_dims = ("null",) + dims + ("altitude", "wavenumber", "percentile")
    attrs = {"units": units, "long_name": "percentiles of the covarying amplitude "
             "of unrelated profile pairs"}
    floor["noise_amplitude"] = (amp_dims, noise, attrs)
    if bootstrap:
        floor["noise_amplitude_se"] = (amp_dims, noise_se, {
            "units": units, "long_name": "cluster-bootstrap standard deviation of "
            "noise_amplitude (approximate: shared partners ignored)"})
    floor["sample_count"] = (("null",) + dims + ("altitude", "wavenumber"), count)
    floor["profile_count"] = (dims, n_profiles)
    floor["pair_count"] = (dims, n_pairs)
    floor.attrs.update({
        "format": "noise_floor", "method": METHOD, "layout": layout,
        "per_year": int(per_year), "partners": partners,
        "min_separation_hours": min_separation_hours, "paper_pairs": paper_pairs,
        "lat_half_width": lat_half_width, "lon_half_width": lon_half_width,
        "day_half_width": day_half_width, "min_tail": min_tail,
        "bootstrap": bootstrap, "seed": seed, "keys": json.dumps(keys),
        "wave_options": json.dumps(wave_options, default=_json_default),
        "n_waves": opt["n_waves"], "peak_rule": opt["peak_rule"],
        "analysis": spectra.attrs["analysis"], "variable": var,
        "normalised": int(normalise),
        "null_source": "records" if noise_std is None else "white_noise",
        "atmosgw_curate_version": __version__, "status": "new and preliminary"})
    if noise_std is not None:
        floor.attrs["noise_std"] = float(noise_std)
    for key in ("instrument", "product", "characterisation", "data", "time_range",
                "source"):
        if key in records.attrs:
            floor.attrs[key] = records.attrs[key]
    say(f"--> Noise floor done in {perf_counter() - start:.1f} s")
    return floor


# supporting functions: profiles and windows


def _profile_std(data):
    """Standard deviation (ddof 0) of each profile over its valid levels
    (analyse_waves' rule: not NaN, not filled) from _prepare's data; NaN if
    none."""
    valid = ~data["missing"]
    count = valid.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = (data["tp"] * valid).sum(axis=1) / count
        return np.sqrt((((data["tp"] - mean[:, None]) * valid) ** 2).sum(axis=1)
                       / count)


def _profile_position(records):
    """Latitude, longitude (degrees), time (datetime64[us], NaT if none) of each
    profile: the median over levels (longitude about the circular mean)."""
    n = records.sizes["profile"]

    def table(name):  # [profile x level or 1]
        return records[name].transpose("profile", ...).values.reshape(n, -1)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # (all-NaN profiles)
        lat = np.nanmedian(table("latitude").astype(float), axis=1)
        angle = np.deg2rad(table("longitude").astype(float))
        mean = np.rad2deg(np.arctan2(np.nanmean(np.sin(angle), axis=1),
                                     np.nanmean(np.cos(angle), axis=1)))
        offset = _wrap(np.rad2deg(angle) - mean[:, None], 360.0)
        lon = mean + np.nanmedian(offset, axis=1)
        t = table("time").astype("datetime64[us]")
        seconds = np.where(np.isnat(t), np.nan, t.astype(np.int64).astype(float))
        median = np.nanmedian(seconds, axis=1)
    time = np.where(np.isfinite(median), np.nan_to_num(median).round(), 0
                    ).astype(np.int64).astype("datetime64[us]")
    time[~np.isfinite(median)] = np.datetime64("NaT", "us")
    return lat, _wrap(lon, 360.0), time


def _json_default(value):
    """JSON form of a NumPy scalar or array (attributes read from netCDF)."""
    return np.asarray(value).tolist()


def _wrap(x, period):
    """x wrapped into [-period / 2, period / 2)."""
    return np.mod(x + period / 2, period) - period / 2


def _day_of_year(time):
    """Day of year of datetime64 times, 1.0 at 1 January 00:00 (NaN for NaT)."""
    year_start = time.astype("datetime64[Y]").astype("datetime64[us]")
    return (time - year_start) / np.timedelta64(1, "D") + 1


def _month_centres():
    """Day of year of the middle of each calendar month (non-leap year)."""
    length = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    first = np.cumsum(length) - length + 1
    return (first + first + length - 1) / 2.0


def _windows(layout, lat, lon, day, time, valid, lat_c, lon_c, day_c, lat_hw, lon_hw,
             day_hw, per_year):
    """Centres (latitude, longitude, day) and the membership of each window,
    [centre x profile] bool arrays."""
    if layout == "paper":
        lat_c, lon_c = np.arange(-85.0, 90, 10.0), np.arange(-150.0, 180, 60.0)
        day_c = _month_centres()
        box_lat = np.floor((lat + 90) / 10).clip(0, 17)
        box_lon = np.floor((_wrap(lon, 360.0) + 180) / 60)
        month = np.where(np.isnat(time), -1,
                         time.astype("datetime64[M]").astype(np.int64) % 12)
        return (lat_c, lon_c, day_c), (box_lat[None, :] == np.arange(18)[:, None],
                                       box_lon[None, :] == np.arange(6)[:, None],
                                       month[None, :] == np.arange(12)[:, None])
    lat_c = np.arange(-87.5, 90, 5.0) if lat_c is None else np.atleast_1d(lat_c)
    lon_c = np.arange(-180.0, 180, 30.0) if lon_c is None else np.atleast_1d(lon_c)
    in_lat = np.abs(lat[None, :] - lat_c[:, None]) <= lat_hw
    in_lon = np.abs(_wrap(lon[None, :] - lon_c[:, None], 360.0)) <= lon_hw
    if per_year:
        if day_c is None:
            first = time[valid].min().astype("datetime64[D]")
            last = time[valid].max().astype("datetime64[D]") + np.timedelta64(1, "D")
            day_c = np.arange(first, last, np.timedelta64(15, "D"))
        day_c = np.atleast_1d(day_c).astype("datetime64[us]")
        gap = np.abs((time[None, :] - day_c[:, None]) / np.timedelta64(1, "D"))
    else:
        day_c = (np.arange(1.0, YEAR_DAYS, 15.0) if day_c is None
                 else np.atleast_1d(day_c))
        gap = np.abs(day[None, :] - day_c[:, None])
        gap = np.minimum(gap, YEAR_DAYS - gap)  # cyclic
    with np.errstate(invalid="ignore"):
        return (lat_c, lon_c, day_c), (in_lat, in_lon, gap <= day_hw)


# supporting functions: pairs, pools, percentiles


def _draw_pairs(hours, partners, min_separation, rng):
    """Ordered pairs (a, b) of positions in hours [n]: each a with `partners`
    others, at random without replacement, never itself, at least
    min_separation hours (of hours) apart; grouped by a."""
    first, second = [], []
    for a in range(hours.size):
        far = np.flatnonzero(np.abs(hours - hours[a]) >= min_separation)
        far = far[far != a]
        chosen = rng.choice(far, size=min(partners, far.size), replace=False)
        first.append(np.full(chosen.size, a))
        second.append(chosen)
    return np.concatenate(first).astype(int), np.concatenate(second).astype(int)


def _draw_disjoint_pairs(hours, min_separation, max_pairs, rng):
    """Ordered pairs (a, b) in which each position occurs at most once (the
    paper's layout), at most max_pairs, the time rule as _draw_pairs; sorted by a."""
    used = np.zeros(hours.size, bool)
    first, second = [], []
    for a in rng.permutation(hours.size):
        if len(first) >= max_pairs:
            break
        if used[a]:
            continue
        far = np.flatnonzero(~used & (np.abs(hours - hours[a]) >= min_separation))
        far = far[far != a]
        if far.size:
            b = rng.choice(far)
            used[[a, b]] = True
            first.append(a)
            second.append(b)
    order = np.argsort(first, kind="stable")
    return np.array(first, int)[order], np.array(second, int)[order]


def _pools(spec, a, b, opt):
    """The two null pools of the pairs (a[i], b[i]) of profiles of spec
    [profile x scale x level]: amplitudes sqrt(abs(S_a conj(S_b))) as float32
    [pair x level x scale], "values" every one, "peaks" only those the detector
    picks (NaN elsewhere)."""
    n_scale, n_lev = spec.shape[1:]
    values = np.empty((a.size, n_lev, n_scale), np.float32)
    peaks = np.full(values.shape, np.nan, np.float32)
    level = np.arange(n_lev)
    for i in range(a.size):
        cospectrum = spec[a[i]] * np.conj(spec[b[i]])  # [scale x level]
        amplitude = np.sqrt(np.abs(cospectrum))
        values[i] = amplitude.T
        size, index = _pair_peaks(cospectrum, opt)
        for wave in index:  # [level]
            picked = (wave >= 0) & (size[np.maximum(wave, 0), level] > 0)
            row, column = level[picked], wave[picked]
            peaks[i, row, column] = amplitude[column, row]
    return values, peaks


def _percentiles(samples, min_tail):
    """Percentiles of samples [sample x level x scale] (NaN: absent) as
    [level x scale x percentile] float32, and their counts [level x scale]. NaN
    where fewer than min_tail samples lie above the percentile."""
    ordered = np.sort(samples, axis=0)  # NaN last
    count = np.isfinite(samples).sum(axis=0)
    last = np.maximum(count - 1, 0)
    out = np.full(count.shape + (len(PERCENTILES),), np.nan, np.float32)
    for i, p in enumerate(PERCENTILES):
        position = last * p / 100
        low = np.floor(position).astype(int)
        high = np.minimum(low + 1, last)
        below = np.take_along_axis(ordered, low[None], 0)[0].astype(float)
        above = np.take_along_axis(ordered, high[None], 0)[0].astype(float)
        value = below + (position - low) * (above - below)
        enough = count * (100 - p) >= 100 * min_tail * (1 - TAIL_RTOL)
        out[..., i] = np.where(enough, value, np.nan)
    return out, count.astype(np.int32)


def _bootstrap(pools, a, n_members, replicates, min_tail, rng):
    """Standard deviation of the percentiles of both pools over cluster-bootstrap
    replicates: the window's members are drawn with replacement, each draw
    bringing its own pairs (a sorted); [pool][level x scale x percentile]."""
    per_member = np.bincount(a, minlength=n_members)
    begin = np.cumsum(per_member) - per_member
    runs = [[], []]
    empty = np.full(pools[0].shape[1:] + (len(PERCENTILES),), np.nan, np.float32)
    for _ in range(replicates):
        drawn = rng.integers(0, n_members, n_members)
        length = per_member[drawn]
        first = begin[drawn] - (np.cumsum(length) - length)
        pair = np.repeat(first, length) + np.arange(length.sum())
        for i in range(2):
            runs[i].append(_percentiles(pools[i][pair], min_tail)[0] if pair.size
                           else empty)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # (fewer than two finite)
        return [np.nanstd(np.stack(r), axis=0, ddof=1) for r in runs]


# apply


def apply_noise_floor(waves, floor, *, null="values", floor_percentile=99.0,
                      mask=None, records=None, method=None):
    """Percentile of each wave in the noise floor, the floor, and flags; see the
    module docstring."""
    layout = floor.attrs["layout"]
    method = method or ("nearest" if layout == "paper" else "linear")
    if method not in ("linear", "nearest"):
        raise ValueError(f"method is {method!r}; use 'linear' or 'nearest'.")
    if null not in NULLS:
        raise ValueError(f"null is {null!r}; use one of {NULLS}.")
    percent = np.array(PERCENTILES, float)
    if not percent[0] <= floor_percentile <= percent[-1]:
        raise ValueError(f"floor_percentile must be within {percent[0]} and "
                         f"{percent[-1]}.")
    if mask is False:  # the same as None: no value is changed
        mask = None
    threshold = floor_percentile if (mask is None or isinstance(mask, bool)) else mask
    if not percent[0] <= threshold <= percent[-1]:
        raise ValueError(f"mask must be True or a percentile within {percent[0]} "
                         f"and {percent[-1]}.")
    mine = json.loads(waves.attrs["analysis"])["options"]
    theirs = json.loads(floor.attrs["analysis"])["options"]
    differ = [k for k in SPECTRUM_OPTIONS if mine.get(k) != theirs.get(k)]
    if differ:
        raise ValueError("the floor was made with other wave options than these "
                         f"waves ({', '.join(differ)}): it does not describe them.")
    key_names = json.loads(floor.attrs["keys"])
    if key_names and records is None:
        raise ValueError(f"the floor has keys {key_names}: pass records.")
    normalised = bool(floor.attrs.get("normalised", 0))
    if normalised and records is None:
        raise ValueError("the floor is normalised (each profile divided by its "
                         "standard deviation): pass records, the Dataset the waves "
                         "came from.")

    amp = waves["amplitude_covarying"]
    dims = amp.dims

    def on_points(name):  # values of a variable on the waves' points
        return waves[name].broadcast_like(amp).transpose(*dims).values

    table = floor["noise_amplitude"].sel(null=null).transpose(
        "day", "latitude", "longitude", *key_names, "altitude", "wavenumber",
        "percentile").values
    lookup = _Lookup(floor, method, layout)
    lat, lon, time = on_points("latitude"), on_points("longitude"), on_points("time")
    alt, wavenumber = on_points("altitude"), on_points("wavenumber_level")
    amplitude = amp.values.astype(float)
    scale = np.ones(amplitude.shape)  # waves' units per unit of a normalised floor
    if normalised:  # sqrt(sigma_a sigma_b) of the pair, profile_a and _b 1-based
        sigma = _profile_std(_prepare(records, floor.attrs["variable"], True, {}))
        sigma = np.where(sigma > 0, sigma, np.nan)
        pair = {n: waves[n].broadcast_like(amp).transpose(*dims).values - 1
                for n in ("profile_a", "profile_b")}
        scale = np.sqrt(sigma[pair["profile_a"]] * sigma[pair["profile_b"]])
        amplitude = amplitude / scale
    key_index = []
    for name in key_names:
        member_a = waves["profile_a"].broadcast_like(amp).transpose(*dims).values
        value = np.asarray(records[name].values)[member_a - 1]
        coord = floor[name].values
        at = np.clip(np.searchsorted(coord, value), 0, coord.size - 1)
        key_index.append(np.where(coord[at] == value, at, -1))

    shape = amplitude.shape
    percentile = np.full(shape, np.nan)
    at_floor = np.full(shape, np.nan)
    has_floor = np.zeros(shape, bool)
    for part in range(0, amplitude.size, CHUNK):
        stop = min(part + CHUNK, amplitude.size)
        piece = np.unravel_index(np.arange(part, stop), shape)
        local = lookup.table(table, lat[piece], lon[piece], time[piece], alt[piece],
                             wavenumber[piece], [k[piece] for k in key_index])
        local = np.where(np.isfinite(local), local, np.nan)
        # non-decreasing in percentile (the NaN tail stays NaN)
        run = np.fmax.accumulate(np.where(np.isnan(local), -np.inf, local), axis=1)
        run = np.where(np.isnan(local), np.nan, run)
        need = [_at_percentile(run, floor_percentile)]
        if threshold != floor_percentile:
            need.append(_at_percentile(run, threshold))
        ok = np.all([np.isfinite(n) for n in need], axis=0)
        has_floor[piece] = ok
        at_floor[piece] = np.where(ok, need[0], np.nan)
        percentile[piece] = np.where(ok, _percentile_of(run, amplitude[piece]), np.nan)

    seen = np.isfinite(amplitude)
    no_floor = ~has_floor & seen
    below = has_floor & seen & (percentile < threshold)

    out = waves.copy()
    out["noise_percentile"] = (dims, percentile.astype(np.float32), {
        "long_name": "percentile of amplitude_covarying in the local noise floor",
        "units": "percent", "null": null,
        "comment": "linear between stored percentiles; 0 below the lowest, 100 "
                   "above the highest (99.9); where the upper percentiles are NaN "
                   "(too few samples) the highest finite one, a lower bound; NaN "
                   "where there is no floor or the amplitude is NaN"})
    out["noise_floor"] = (dims, (at_floor * scale).astype(np.float32), {
        "long_name": f"noise floor: amplitude at the {floor_percentile} percentile",
        "units": amp.attrs.get("units", ""), "null": null})
    flag = out["wave_flag"].transpose(*dims).values.astype(FLAG_DTYPE)
    bits = dict(NOISE_FLAG_BITS)
    flag[below] |= bits["below_noise_floor"]
    flag[no_floor] |= bits["no_noise_floor"]
    flag_attrs = dict(out["wave_flag"].attrs)
    both = tuple(FLAG_BITS) + NOISE_FLAG_BITS
    flag_attrs["flag_masks"] = np.array([b for _, b in both], dtype=FLAG_DTYPE)
    flag_attrs["flag_meanings"] = " ".join(n for n, _ in both)
    out["wave_flag"] = (dims, flag, flag_attrs)
    if mask is not None:
        for name in list(out.data_vars):
            var = out[name]
            if (var.dims == dims and var.dtype.kind == "f" and name not in NOT_MASKED
                    and not name.startswith("background_")):
                values = np.where(below, np.nan, var.values).astype(var.dtype)
                out[name] = (dims, values, var.attrs)
    out.attrs["noise_floor"] = json.dumps({
        "null": null, "floor_percentile": floor_percentile,
        "mask": None if mask is None else (threshold if not isinstance(mask, bool)
                                           else True),
        "threshold": threshold, "method": method, "floor": {
            k: floor.attrs[k] for k in ("layout", "per_year", "partners", "seed",
                                        "min_tail", "bootstrap", "wave_options",
                                        "normalised", "null_source")
                  if k in floor.attrs}},
        default=_json_default)
    return out


def _at_percentile(run, q):
    """Table value at percentile q [N] from run [N x percentile] (linear between
    the stored ones; NaN if a needed one is NaN)."""
    p = np.array(PERCENTILES, float)
    j = min(np.searchsorted(p, q, side="right") - 1, p.size - 2)
    fraction = (q - p[j]) / (p[j + 1] - p[j])
    if fraction == 0:
        return run[:, j]
    return run[:, j] + fraction * (run[:, j + 1] - run[:, j])


def _percentile_of(run, amplitude):
    """Percentile of amplitude [N] in the non-decreasing table run [N x percentile]
    (NaN tail): 0 below the first value, 100 above the last of a full table, the
    last finite percentile above that of a partial one, linear between."""
    p = np.array(PERCENTILES, float)
    finite = np.isfinite(run)
    n_finite = finite.sum(axis=1)
    with np.errstate(invalid="ignore"):
        k = (finite & (run <= amplitude[:, None])).sum(axis=1)  # values at or below
    row = np.arange(run.shape[0])
    low = np.clip(k - 1, 0, p.size - 1)
    high = np.clip(k, 0, p.size - 1)
    v_low, v_high = run[row, low], run[row, high]
    with np.errstate(invalid="ignore", divide="ignore"):
        between = p[low] + (amplitude - v_low) / (v_high - v_low) * (p[high] - p[low])
    top = np.where((n_finite == p.size) & (amplitude > v_low), 100.0, p[low])
    result = np.where(k == 0, 0.0, np.where(k >= n_finite, top, between))
    return np.where((n_finite == 0) | np.isnan(amplitude), np.nan, result)


class _Lookup:
    """Interpolation of a floor table to points: see apply_noise_floor."""

    def __init__(self, floor, method, layout):
        self.method = method
        self.month = layout == "paper" and method == "nearest"
        self.per_year = bool(floor.attrs["per_year"])
        self.lat = floor["latitude"].values.astype(float)
        self.lon = floor["longitude"].values.astype(float)
        self.alt = floor["altitude"].values.astype(float)
        self.wavenumber = floor["wavenumber"].values.astype(float)
        day = floor["day"].values
        self.reference = day[0] if self.per_year else None
        self.day = ((day - self.reference) / np.timedelta64(1, "D") if self.per_year
                    else day.astype(float))
        self.half = {n: float(floor.attrs[f"{n}_half_width"])
                     for n in ("lat", "lon", "day")}

    def table(self, table, lat, lon, time, alt, wavenumber, key_index):
        """Interpolated percentile vectors [N x percentile] (NaN: no floor)."""
        nearest = self.method == "nearest"
        if self.per_year:
            day = (time - self.reference) / np.timedelta64(1, "D")
            period = None
        else:
            day, period = _day_of_year(time), YEAR_DAYS
        located = [
            _locate(self.day, day, self.half["day"], period, nearest),
            _locate(self.lat, lat, self.half["lat"], None, nearest),
            _locate(self.lon, lon, self.half["lon"], 360.0, nearest),
            _locate(self.alt, alt, None, None, False),
            _locate(self.wavenumber, wavenumber, None, None, False)]
        if self.month:  # the calendar month, not the nearest centre
            month = np.where(np.isnat(time), 0, time.astype("datetime64[M]").astype(
                np.int64) % 12)
            located[0] = (month, month, np.zeros(month.shape), ~np.isnat(time))
        ok = np.all([loc[3] for loc in located], axis=0)
        keys = [np.where(k >= 0, k, 0) for k in key_index]
        ok &= np.all([k >= 0 for k in key_index], axis=0) if key_index else True
        out = np.zeros(lat.shape + (table.shape[-1],))
        for corner in itertools.product((0, 1), repeat=5):
            weight = np.prod([loc[2] if c else 1 - loc[2]
                              for c, loc in zip(corner, located)], axis=0)
            live = ok & (weight > 0)
            if not live.any():
                continue
            index = [(loc[1] if c else loc[0])[live] for c, loc in zip(corner, located)]
            cell = (index[0], index[1], index[2], *[k[live] for k in keys],
                    index[3], index[4])
            out[live] += weight[live, None] * table[cell]
        out[~ok] = np.nan
        return out


def _locate(centres, x, half_width, period, nearest):
    """Where x [N] lies on the sorted axis centres [n]: lower index, upper
    index, weight of the upper one and whether the point is covered. A periodic
    axis (period given) is cyclic if its centres go round it (the gap from the
    last to the first is at most 1.5 steps). Beyond the ends (non-cyclic) the
    nearest centre is used up to half a step, then not covered; a single centre
    covers half_width (altitude and wavenumber, half_width None: a tolerance of
    WEIGHT_SNAP steps, so that matching grids are exact)."""
    n = centres.size
    x = np.asarray(x, float)
    step = np.diff(centres)
    cyclic = (period is not None and n > 1
              and 0 < centres[0] + period - centres[-1] <= 1.5 * np.median(step))
    if cyclic:
        x = centres[0] + np.mod(x - centres[0], period)
        edges = np.append(centres, centres[0] + period)
        i0 = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, n - 1)
        w = (x - edges[i0]) / (edges[i0 + 1] - edges[i0])
        i1 = (i0 + 1) % n
        ok = np.isfinite(x)
    elif n == 1:
        d = x - centres[0]
        d = _wrap(d, period) if period else d
        with np.errstate(invalid="ignore"):
            ok = np.abs(d) <= (half_width if half_width is not None else WEIGHT_SNAP)
        i0 = i1 = np.zeros(x.shape, int)
        w = np.zeros(x.shape)
    else:
        if period:  # a regional axis: wrap x next to the centres
            middle = 0.5 * (centres[0] + centres[-1])
            x = middle + _wrap(x - middle, period)
        reach = ((0.5 * step[0], 0.5 * step[-1]) if half_width is not None
                 else (WEIGHT_SNAP * step[0], WEIGHT_SNAP * step[-1]))
        with np.errstate(invalid="ignore"):
            ok = (x >= centres[0] - reach[0]) & (x <= centres[-1] + reach[1])
        i0 = np.clip(np.searchsorted(centres, x, side="right") - 1, 0, n - 2)
        i1 = i0 + 1
        w = np.clip((x - centres[i0]) / (centres[i1] - centres[i0]), 0, 1)
    w = np.where(np.isfinite(w), w, 0.0)
    if nearest:
        w = (w >= 0.5).astype(float)
    w = np.where(w < WEIGHT_SNAP, 0.0, np.where(w > 1 - WEIGHT_SNAP, 1.0, w))
    return i0, i1, w, ok
