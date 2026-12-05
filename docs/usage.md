# Using the loaders and gridders

How to load limb-sounder and other profiles, nadir-sounder swaths,
ground-based time-height series and in-situ trajectories (radiosondes,
aircraft), grid them, read what comes back, and detrend it. Loading and
gridding are separate steps (`docs/design/gridding.md`):

1. **Load** (`load_*`): the data as measured, on their native levels and
   pixels, with bad points removed and flagged. Loaders never grid.
2. **Grid** (`grid_*`, named after the loaders): interpolate to regular
   heights, distances or times, so that `detrend` and `analyse_waves` can use
   the data.

```python
from atmosgw.curate import load_limb_sounders, grid_limb_sounders, detrend, analyse_waves

obs = load_limb_sounders("2007-01-01", "HIRDLS")     # native levels
obs_g = grid_limb_sounders(obs)                      # 18-60 km every 0.5 km
det = detrend(obs_g)
waves = analyse_waves(det, "limb_1d")
```

Every option is in the docstrings (`help(load_limb_sounders)`,
`help(grid_limb_sounders)` and so on) and in the module docstring of
`atmosgw.curate.analysis.detrend` (`help(detrend)` only points there).

| Loader | Gridder | Format, dimensions | Instruments |
|---|---|---|---|
| `load_limb_sounders` | `grid_limb_sounders` | profile, (profile, level) | ACE, GNSS, HIRDLS, MIPAS, MLS, SABER, SOFIE, ALOMAR; LIMS, ROMEX, Aeolus (winds); Sampler, Misc |
| `load_nadir_sounders` | `grid_nadir_sounders` | swath, (along_track, cross_track, level) | AIRS (3-D, 2-D), IASI, CrIS (2-D); model data in the AIRS layout |
| `load_time_height` | `grid_time_height` (preliminary) | time_height, (time, level) | ALOMAR |
| `load_trajectories` | `grid_trajectories` (preliminary) | trajectory, (flight, sample) | DWDsondes, IAGOS, FAAM |

Install the package and set the data root first (`README.md`, "Quick
start" and "Where the data are"). The files each loader reads, their layout
and their sources are in `docs/data_supply.md`. The examples below use:

```python
from atmosgw.curate import (load_limb_sounders, load_nadir_sounders,
                            load_time_height, load_trajectories,
                            grid_limb_sounders, grid_nadir_sounders,
                            grid_time_height, grid_trajectories, to_profiles)
from atmosgw.curate.data import validate, availability, states
```

The pipeline functions (loaders, gridders, `to_profiles`, `to_netcdf`,
`load_netcdf`, `detrend`, `analyse_waves`, `wave_parameters`) import from
`atmosgw.curate` directly; each also lives in its subpackage
(`atmosgw.curate.obs`, `.grid`, `.data`, `.analysis`, `.parameters`), which
is where `help()` and error messages name it. Both are the same function.
Other names (`validate`, `states`, warnings classes) import from their
subpackage.

# Part 1: Load

## Times

Every loader takes `time_range` as one time or two (start and end):
`numpy.datetime64`, ISO strings or `datetime` objects. `time_handling` sets
how they are read; both ends are included.

- `"fuzzy"` (default): one time means its whole day. Two times are used as
  given, except that an end at exactly midnight includes that whole day.
- `"generous"`: whole days, from the start of the first day to the end of
  the day the end falls in.
- `"strict"`: exactly as given. One time selects only data at exactly that
  instant, which is usually nothing.

| `time_range` | `"fuzzy"` | `"generous"` | `"strict"` |
|---|---|---|---|
| `"2007-01-01"` | 1 Jan | 1 Jan | 1 Jan 00:00 only |
| `"2007-01-01T06:00"` | 1 Jan | 1 Jan | 06:00 only |
| `["2007-01-01T06:00", "2007-01-01T12:00"]` | 06:00-12:00 | 1 Jan | 06:00-12:00 |
| `["2007-01-01", "2007-01-02"]` | 1 and 2 Jan | 1 and 2 Jan | 1 Jan 00:00 to 2 Jan 00:00 |
| `["2007-01-01T06:00", "2007-01-02T18:00"]` | 1 Jan 06:00 to 2 Jan 18:00 | 1 and 2 Jan | 1 Jan 06:00 to 2 Jan 18:00 |

So `["2007-01-01", "2007-01-02"]` is two days, not one. "The end of a day"
is about 1 ms (1e-8 day) before the next midnight, as in MATLAB.

```python
ds = load_limb_sounders("2007-01-01", "SABER")                                # one day
ds = load_limb_sounders(["2007-01-01", "2007-01-03"], "SABER")                # three days
ds = load_limb_sounders(["2007-01-01T06:00", "2007-01-01T12:00"], "SABER")    # six hours
```

Nothing is split across a request. Profiles (limb) and granules (nadir) are
selected by their mean time, time-height rows by their own time, and flights
by their start time (a radiosonde launched at 23:45 belongs to that day).
MATLAB datenums are refused: convert them with
`atmosgw.curate.matlab_time.datenum_to_datetime`. Dates must exist:
"2022-01-34" is an error (MATLAB would carry it over to 3 February).

## Limb sounders and other profiles

Instruments (any case): `"ACE"`, `"GNSS"`, `"HIRDLS"`, `"MIPAS"`, `"MLS"`,
`"SABER"`, `"SOFIE"`, `"ALOMAR"` (lidar), `"LIMS"` (Nimbus-7, 1978-79),
`"ROMEX"` (GNSS radio occultation, September-November 2022), `"Aeolus"`
(Level 2B winds, see below), `"Sampler"` (output of the
[Wright and Hindley sampler](https://github.com/corwin365/Model-Sampling),
in MATLAB or netCDF files) and `"Misc"` (any files in the ACE MATLAB
format). LIMS, ROMEX, Aeolus and Sampler's netCDF files are new code; the
rest is ported from MATLAB `get_limbsounders`. ALOMAR here is the
MATLAB-parity path and warns: for a time series use `load_time_height`
(below).

```python
# default: the file's own levels, outliers removed
ds = load_limb_sounders("2007-01-01", "HIRDLS")
ds.temperature                     # (profile, level), K

# the file's own levels, 20-80 km only
ds = load_limb_sounders("2007-01-01", "HIRDLS", height_range=(20, 80))

# a region (selected on the native positions), and where each profile came from
ds = load_limb_sounders("2007-01-01", "SABER", lat_range=(-30, 30), file_source=True)

# planetary-wave-filtered data (temperature_residual, temperature_pw)
ds = load_limb_sounders("2007-01-01", "HIRDLS", hindley_pws=True)

# files of your own, named <identifier>...<yyyy>d<ddd>...mat
ds = load_limb_sounders("2007-01-01", "Misc", misc_path="/path/to/files",
                        misc_identifier="mydata")
```

Output dimensions are `profile` and `level` (and `mode` for
`temperature_pw`). `altitude` holds the file's own heights, which differ from
profile to profile; a point removed as bad keeps its `altitude` (the other
variables are NaN there). `height_range` (default None: every native level,
also below 0 km) clips the native levels; `lat_range` and `lon_range` keep
profiles with a level whose native position is in the box. Heights on a common
scale (`height_scale`, `interp_type`, `extrapolate`, `dx`) are options of
`grid_limb_sounders` (Part 2). `pressure` is in hPa; its `origin` attribute
says whether it was read or estimated from height. `additional_vars=["name",
...]` adds other file variables.

**MLS heights** (`mls_height`, Q23). The file has no heights, so they are
estimated:

```python
ds = load_limb_sounders("2007-01-01", "MLS")                       # "gph" (default)
ds = load_limb_sounders("2007-01-01", "MLS", mls_height="hydrostatic")
ds = load_limb_sounders("2007-01-01", "MLS", mls_height="pressure")  # as before 2026-12
```

- `"gph"`: the geopotential height of the same day's ML2GPH file, converted
  to geometric height above the geoid (`docs/theory/relations.md` C-R4); each
  profile has its own heights. A day with no ML2GPH file of the temperature
  file's version, and a profile whose GPH is all fill, get `"hydrostatic"`
  heights, with one warning. `altitude_source` records per point: 1 the
  product, 2 hydrostatic from temperature, 3 the product at a point that
  fails the MLS screening rules (precision <= 0, i.e. a priori dominated, or
  outside 261-0.00046 hPa, or a failing profile), 4 hydrostatic through a
  temperature that fails them. Every level where the product (or the
  temperature) has a value has a height: in all three modes the loader
  returns all 55 levels, on the same pressure axis. The ML2GPH files go
  beside the temperature files (`docs/data_supply.md`); the loader tells them
  apart by name.
- `"hydrostatic"`: the thickness integrated from the temperature, starting at
  the 100 hPa level, which gets the product's mean height there for the month
  and latitude (a table from 2,390 days, 2004-2011; linear in time between
  mid-months, cyclic over the year, so heights do not jump at month
  boundaries). Vertical spacing is right, but each profile's height is
  uncertain by about 0.2 km (rms 133 m; 5th-95th percentile -0.20 to
  +0.23 km). Integration continues through levels whose temperature fails the
  screening (code 4 from there upwards), and a profile whose 100 hPa
  temperature fails it (Quality 0.2-0.9: about 1.2-1.7 % of profiles) is
  integrated anyway, with code 4 at every level. It stops only at a missing
  temperature.
- `"pressure"`: the old heights, the standard atmosphere's for MLS's 55
  pressure levels, the same for every profile.

**The default changed** (Q23): MLS altitudes, and so MLS values at fixed
heights, differ from before. Over 9 days (2004-2011) the "gph" height minus
the "pressure" height has median -0.05 km at 10 hPa, -0.1 km at 1 hPa and
-0.5 km at 0.1 hPa, with polar 5th-95th percentiles -4.0 to +0.9 km at
10 hPa. On the default 18-60 km grid the temperature at a fixed height
changes by an rms of 1.2 K at 20 km, 3.7 K at 30 km, 6.3 K at 40 km, 3.9 K
at 50 km and 5.2 K at 60 km, after `grid_limb_sounders` (`docs/validation.md`).
Use `mls_height="pressure"` to reproduce earlier results. With
`hindley_pws=True` the default is `"pressure"` (those files were made so);
"gph" or "hydrostatic" is an error.

The heights do not change which temperatures are kept. With `instrument_qc`
the screening is as with "pressure" heights: values outside the rules are
`instrument_flag` and removed (or kept with `keep_outliers`), and a priori
values are kept and marked in every mode, "pressure" included (see "Data
states"). A point reaches the height grid only if its temperature passes the
screening (or is a priori dominated, marked). A temperature that is present
but has no height at all (a missing GPH value, a missing temperature lower in
the hydrostatic integration, or no latitude) is `instrument_flag`
(`instrument_qc`), or NaN without it. A missing temperature stays `missing`:
a gap, not bridged on the height grid, with a placeholder height between its
neighbours' and no `altitude_source`. The 1000 hPa level's product height is
below zero for 14 to 25 % of profiles (4 days; lowest -0.4 to -1.2 km). The
loader keeps those levels (its `height_range` default keeps every native
level); the gridder's default `height_range` (0, inf) leaves them off its
grid. They fail the useful-range rule (261-0.00046 hPa) anyway. The
attributes `height_source`, `gph_files_read` and `gph_files_not_found` record
the choice. MATLAB: `'MLSHeight'`, the same values; `AltSource` for
`altitude_source`; no screening, as for temperature.

**LIMS** is the one instrument with data before 1979 (from
1978-10-25). A file holds complete orbits, so it runs into the next day
(and two start before their own); the neighbouring days' files are read
too. Each profile takes the position of its 30 km tangent point at every
level. Geopotential height is `additional_vars=["geo_heights"]`.

**ROMEX** is kept apart from `"GNSS"`, which holds many of the same
occultations for those months. Profiles the files mark `is_bad` are
`instrument_flag` (kept with `instrument_qc=False`). A day takes about 20 s.

**Aeolus** gives winds, not temperature: `hlos_wind` (horizontal
line-of-sight wind, m s-1), `hlos_wind_uncertainty` and
`line_of_sight_azimuth`, as the product "hlos_wind". Most Aeolus winds lie
below 18 km, the bottom of `grid_limb_sounders`'s default height scale (a
warning says so), so pass your own there:

```python
import numpy as np
ds = load_limb_sounders("2019-01-07", "Aeolus")
ds_g = grid_limb_sounders(ds, height_scale=np.arange(0, 25.5, 0.5))
ds = load_limb_sounders("2019-01-07", "Aeolus", aeolus_channel="mie")
```

`aeolus_channel` is "rayleigh" (Rayleigh-clear, the default) or "mie"
(Mie-cloudy).
The files hold single observations, so profiles are rebuilt from them by an
approximate heuristic (`help(atmosgw.curate.obs._limb_aeolus)`); each level
keeps its own time and position. The sign of HLOS is in `hlos_wind`'s
`sign_convention` attribute.

**Model data sampled as an instrument** (e.g. the SWANS DYAMOND runs):
`sample_path` points at the sampler output and `sampled_from` names the
model (if omitted, "a model (not named)"). The output has `data` "sampled",
the attribute `sampled_from`, and `derived` values:

```python
ds = load_limb_sounders("2020-01-20", "Sampler", sampled_from="DYAMOND GEOS 3 km",
                        sample_path="/path/to/SWANS/HIRDLS/dyamond_geos3km")
```

## Nadir sounders

Instruments: `"AIRS"` (3-D retrieval; 2-D brightness temperature with
`product="2d"`, from granule files or L. Hoffmann's published daily
files), `"IASI"` (3-D) and `"CrIS"` (2-D brightness temperature,
`product="2d"`; new code).

```python
# two hours of AIRS on the native pixels and levels (135 along-track x 90
# cross-track per granule; levels 20-60 km by default)
ds = load_nadir_sounders(["2007-01-01T00:00", "2007-01-01T02:00"], "AIRS")
ds.temperature                     # (along_track, cross_track, level), K, float32

# particular granules (day, granule number)
ds = load_nadir_sounders(None, "AIRS", granules=[("2007-01-01", 5), ("2007-01-01", 6)])

# IASI, with the day/night retrieval flag
ds = load_nadir_sounders(["2010-07-01T00:00", "2010-07-01T03:00"], "IASI",
                         day_night=True)

# AIRS 2-D brightness temperature, two of the four channel groups (needs
# L. Hoffmann's 2-D granule files in the "2d" AIRS folder of datasets.toml)
ds = load_nadir_sounders(["2020-01-20T00:00", "2020-01-20T01:00"], "AIRS",
                         product="2d", channels=["4mu", "15mu_high"])
```

The swath is split into `segment`s wherever successive scans are more than
180 s apart for AIRS (a missing granule, or separate times) or 12 s for
IASI and CrIS (1.5 scans, so a single missing scan splits it), or rows
were left out by a box. Native swaths have no `distance_along` or
`distance_cross`; `grid_nadir_sounders` adds them (the grid's swath
coordinates, for spectral analysis) and regrids each segment on its own, so
`distance_along` restarts at each. `ds.attrs["geolocation"]` is "native pixel
positions". `granule` and `granule_day` say where each along-track row came
from. Scans with a missing position or time (fill values in the files) form
segments of their own: the loader keeps them as `bad_geolocation`; the
gridded swath leaves them out.

Options of the loader beyond those above: `height_range` (3-D: clips the
native levels; default the instrument's trusted range, AIRS and IASI
20-60 km, as their 3-D retrievals are not trusted outside it;
`height_range=(0, np.inf)` keeps every level; the range used is recorded in
`ds.attrs["options"]`), `lat_range` and `lon_range` (keep the
along-track rows with any native pixel in the box, before any gridding),
`keep_outliers`, `channels`, `day_night`, `additional_vars`, `file_source`.
The regridding and gap-fill options belong to `grid_nadir_sounders`
(Part 2).

**CrIS** reads L. Hoffmann's daily files for SNPP (the default) or, with
`satellite="NOAA-20"`, NOAA-20, in pseudo-granules of 6 minutes (45 scans;
90 x 135 points, as AIRS), numbered by time of day:

```python
ds = load_nadir_sounders(["2019-01-01T00:00", "2019-01-01T01:00"], "CrIS",
                         product="2d", satellite="NOAA-20", channels=["15mu_high"])
```

Each field of regard holds 3 x 3 fields of view, a regular grid at nadir
but rotated by up to about 50 degrees towards the swath edges. The loader
lays the footprints out in rows and columns (3 x field of regard + column
across), each with its own position. `grid_nadir_sounders` interpolates from
every footprint's own position, not along scan lines: the median value lies
within about 1 km of its grid point even in the outer columns, though 5 % lie
more than 23 km away there (the scan-line method would put the median about
50 km away; `docs/validation.md`). The outermost fields of regard, 1 and 30,
hold no values in these files.

Model data sampled as AIRS, in the AIRS granule layout, load with
`file_path` and `sampled_from` (as for the limb loader):

```python
ds = load_nadir_sounders("2020-01-20", "AIRS", sampled_from="DYAMOND GEOS 3 km",
                         file_path="/path/to/SWANS/AIRS/dyamond_geos3km")
```

IASI has a statistical outlier screen on by default (`"rolling"`: values
more than 5 interquartile ranges beyond the quartiles of their height level
within a 10-minute window, day and night separately); AIRS has none. Choose
another with `screen=` (`"none"`, `"pooled"` as MATLAB, or a function); the
choice is recorded in the `screen` attribute.

The loader does not fill gaps: IASI's screened points and NaNs in the files
are NaN, with their states. Gap filling is a step of `grid_nadir_sounders`
(Part 2).

## Ground-based time-height series

Instruments: `"ALOMAR"` (the lidar at Andoya). The data stay on their own
heights and times at the site, with no interpolation. Every ALOMAR session's
heights lie on one 0.15 km lattice, and the number of levels depends on the
days loaded (765 for 2007-01-23, 766 for 2007-06-01).

```python
ds = load_time_height("2007-01-23", "ALOMAR")
ds.temperature                     # (time, level), K
ds.temperature_uncertainty         # as supplied by the files (kind UNVERIFIED)
ds.latitude, ds.longitude          # the site (no dimensions)
ds.session                         # which measurement session each row is from

# a few hours, 20-90 km, and where each row came from
ds = load_time_height(["2007-01-23T13:00", "2007-01-23T15:00"], "ALOMAR",
                      time_handling="strict", height_range=(20, 90),
                      file_source=True)

# the lower-resolution product and the ECMWF temperatures in the files
ds = load_time_height("2007-01-23", "ALOMAR", additional_vars=["T2_lidar", "T_ecmwf"])
```

Times can repeat: about 29% of ALOMAR rows in the whole archive share their
time stamp with another row, all in 2003-2010 (20-80 % of each year's rows;
none from 2011 on); the files do not say why (probably the lidar's two
beams: README, "Known limitations"). `ds.sel(time=slice(...))`
works, but aligning or merging with another Dataset on `time` does not.
`grid_time_height(ds)` averages them in time bins (Part 2). `to_profiles(ds)`
gives one profile per row (pressure estimated from height). A whole archive
is about 1.7 GB per variable.

## In-situ trajectories: radiosondes and aircraft

Instruments (any case): `"DWDsondes"` (the DWD high-resolution
radiosondes, 1990-2024; other sonde datasets will get names of their own),
`"IAGOS"` (in-service aircraft, IAGOS and MOZAIC, 1994-2024) and `"FAAM"`
(the FAAM research aircraft, core data). Each flight, or ascent, is a row.
Its samples are in path order, each with its own position, time and
height, and rows are padded with NaN to the longest flight.

```python
ds = load_trajectories("2020-01-07", "DWDsondes")                # every station
ds = load_trajectories("2020-01-07", "dwdsondes", stations=["Greifswald", 1303])
ds.temperature                     # (flight, sample), K
ds.flight_id, ds.platform_id, ds.start_time                     # (flight)

ds = load_trajectories("2019-03-18", "IAGOS", additional_vars=["O3_P1"])
ds.temperature_source, ds.altitude_source                       # (flight): which file variables

ds = load_trajectories("2025-07-09", "FAAM")                     # 1 Hz
ds = load_trajectories("2025-07-09", "FAAM", sample_rate="full") # 32 Hz
ds.upward_wind                     # FAAM only
```

- **DWDsondes**: positions drift with the balloon. The early years' files
  give none, so the station's position is used (recorded in the `latitude`
  comment). Altitude is geopotential height, and `reference_time` is the
  nominal synoptic time. `stations` takes ids or names. The files come with
  no field description, so the meanings are inferred
  (`docs/data_supply.md`).
- **IAGOS**: flight files, unzipped or in the zip archive; of several
  copies of a flight, the newest version (`docs/data_supply.md`).
  Temperature is the IAGOS package's where the flight has usable values
  (not all flagged erroneous or missing), else the aircraft's. Altitude is
  GPS on the same terms (MOZAIC-era files have none), else barometric.
  Winds are the files' `zon_wind_AC` and `mer_wind_AC`. Pressure,
  temperature and winds flagged erroneous (3) or missing (7) are
  `instrument_flag`; "limited" and "not validated" values are kept.
  Altitudes flagged 3 or 7 are NaN; position flags are not applied.
- **FAAM**: with `sample_rate="1hz"` (the default) each second is the mean
  of its unflagged 32 Hz samples (`instrument_flag` if it has none); with
  `"full"` every sample is returned, flagged ones as `instrument_flag`
  (extras at 20 or 64 Hz need `"1hz"`). A flagged position has no value.
  Of several copies of a flight, the newest is read (core version, then
  revision). Altitude is GPS-inertial, and temperature is from the de-iced
  sensor (`TAT_DI_R`; why: README, "Known limitations").

Every data variable is as measured (`origin` "measured"). The readers'
docstrings (`help(atmosgw.curate.obs._traj_dwd_sondes)`, `_traj_iagos`,
`_traj_faam`) say how each file field is used and what was checked.

## What comes back: formats, states and attributes

Each loader returns an `xarray.Dataset` in the format named in the table at
the top (defined in `docs/design/data_formats.md`); the gridders return the
same format, gridded. Units and conventions (times UTC as `datetime64[us]`,
longitude -180 to 180, altitude in km, pressure in hPa, wave signs) are
stated once, in section 2 of that document.

```python
ds.attrs["format"]                 # "profile", "swath", "time_height" or "trajectory"
validate(ds, ds.attrs["format"])   # raises FormatError listing any problem
```

**Why a value is missing.** Every data variable (`temperature`, `pressure`,
`brightness_temperature` ...) has a flag variable `<name>_flag` of the same
shape: one bit per data state, zero for a plain good value.

```python
ds = load_limb_sounders("2007-01-01", "HIRDLS")
flag = ds.temperature_flag.values
states.has_state(flag, "outside_physical_range")   # bool array
states.no_value_mask(flag)                         # True wherever there is no value
ds.attrs["state_counts"]                           # e.g. "temperature: no_observation 1264, ..."
```

| State | Value | Meaning |
|---|---|---|
| `no_observation` | NaN | nothing measured here: outside the swath, above or below a profile's values, padding between profiles |
| `missing` | NaN | a gap inside what was measured: a fill value at a scanned point, or between a profile's first and last value |
| `outside_requested_range` | NaN | outside the heights asked for (loader or gridder `height_range`; the gridder's height scale) |
| `bad_geolocation` | NaN | position out of range (nadir: also NaN, time missing, or a scan of implausible width; limb and trajectories: out of range only) |
| `outside_physical_range` | NaN | temperature < 100 K (IASI: also exactly 100 K, taken as failed retrievals: README, "Known limitations"), or > 400 K (limb, time-height and trajectories: only below 100 km; nadir: at any height) |
| `statistical_outlier` | NaN | marked by the instrument's screen (IASI) |
| `derived` | value | computed, not measured or retrieved (e.g. pressure from height) |
| `filled` | value | filled along track from neighbouring along-track rows (set by `grid_nadir_sounders`, `fill_gaps`; IASI by default), or by `detrend(fill_nan=...)` |
| `extrapolated` | value | outside the data's own coverage, with `extrapolate=True` of a gridder (nadir: also edge columns given a segment's edge value, Q14) |
| `instrument_flag` | NaN | failed the provider's own screening (below) |
| `a_priori_dominated` | value | mostly a priori, as the provider marks it (HIRDLS negative precision; MLS precision <= 0 where no other rule fails) |
| `qc_incomplete` | value | the provider's screening could not be completed (an MLS file missing a quality field) |
| `not_computed` | NaN | the input has a value, but an analysis step could not compute one (e.g. a gap in the filter's frame, or the tropopause kink mask; `analysis.detrend`) |

A zero flag means that none of these states applies, not that every
possible check was made: each loader's docstring says what it checks.

Some of the providers' own quality screening is applied, as
`instrument_flag`: MLS's temperature rules (from its data quality
documents), SOFIE's endorsed heights (15-88 km), ROMEX's `is_bad`, Aeolus's
`valid` flag, IAGOS's validity flags 3 and 7, and FAAM's flags. HIRDLS
values dominated by the a priori (negative precision) are marked
`a_priori_dominated` but kept; so are MLS values with `L2gpPrecision` <= 0
(since 2026-12-01; before, `instrument_flag` and removed), where no other MLS
rule (Status, Convergence, Quality, the 261-0.00046 hPa range) fails: where
one does, that rule wins and the value is removed. (MLS keeps 713 of 61
million points on 322 sampled days: the precision is <= 0 at 20 % of points,
nearly all outside the useful range.) MATLAB `get_limbsounders` applies no
MLS screening, so it is unchanged. An MLS file missing a quality field gets
the other rules, and its values are marked `qc_incomplete`.
In `load_limb_sounders`, `instrument_qc=False` switches all of this off;
`load_trajectories` has no such switch, so IAGOS and FAAM flags are always
applied. For the other instruments, request their quality fields with
`additional_vars` and screen as the product's documentation says.

The same rules hold in every format (`docs/design/data_formats.md` section
6.3). A point removed as bad is removed in every data variable at that
point; in trajectories, only in the failed sensor's variable, unless the
position itself is bad. The value states (`derived`, `filled`,
`extrapolated`) are set only on values that exist. To judge coverage, use
`missing` and `no_observation` together, not `no_observation` alone. With
`keep_outliers=True` (every loader) the values removed as bad are kept, with
their states still set; the gridders follow what the loader did (the
`keep_outliers` recorded in the input). The full list is `states.STATES`.

**Not raw data.** `ds.attrs["data"]` is "preprocessed" when the files were
altered before loading, and `ds.attrs["preprocessing"]` says how. This
applies to the GNSS files (pre-interpolated to a fixed height grid) and the
AIRS 3-D daily files (see "Things to know"). It is "sampled" for model data
sampled as an instrument (Sampler, or `sampled_from`).

**Variables that do not exist.** Optional variables of the format that are
not in the Dataset are listed in the `availability` attribute, with the
reason. Temperature, pressure and the winds are always accounted for: where
absent they are `not_measured` (e.g. winds from SABER or AIRS) or
`not_in_files`, as each loader's docstring says:

```python
availability(ds, "source_file")             # "present", or e.g. "not_requested"
airs = load_nadir_sounders(["2007-01-01T00:00", "2007-01-01T01:00"], "AIRS")
availability(airs, "satellite_latitude")    # "not_in_files"
availability(airs, "eastward_wind")         # "not_measured"
```

**The record of the load**, in the attributes: `instrument`, `time_range` (as
expanded), `options` (the call's arguments, JSON), `files_read`,
`files_not_found` (warned), `files_without_data` (files that hold no
values of the main variable; warned), `multiple_matches` (each day, file
or flight with more than one candidate, and the one used),
`source_versions` (the data versions the files state, with counts; with
`file_source`, `original_file_version` per file), `atmosgw_curate_version`,
and per variable `source_variable` and `comment`. All are text, so they
survive saving.

# Part 2: Grid

A gridder takes its loader's native Dataset (or a model sampled at the same
positions by `atmosgw-sample`) and returns the same format on a regular grid,
with states and attributes carried through. Other formats and already gridded
data are refused.

## The gridding record and `like=`

Every gridder writes a `gridding` attribute (JSON): gridder, version, every
setting resolved to its values (height grid, cross-track axis and spacings, gap
fill), and the native shape with a SHA-256 hash of the native latitude,
longitude, time and (where present) altitude. Native data have no `gridding`;
`detrend` and `to_profiles` (swaths) require it.

`like=gridded` reuses those settings exactly; no other gridding option may be
given, and the input must have the same native hash. A sampled model is gridded
this way, so the gridding's smoothing is common to model and observations:

```python
from atmosgw.sample import open_era5, sample_model   # the atmosgw-sample package

obs = load_limb_sounders("2020-01-20", "SABER", saber_los=True)
obs_g = grid_limb_sounders(obs)
waves = analyse_waves(detrend(obs_g), "limb_1d")

model = sample_model(obs, open_era5(obs), "saber")   # at the native levels
model_g = grid_limb_sounders(model, like=obs_g)      # same grid, same settings
```

```python
import json
json.loads(obs_g.attrs["gridding"])["settings"]["interp_type"]    # "linear"
```

Packing (`to_netcdf(pack=True)`, see Saving) rounds positions, so a packed
native file fails `like=`'s hash: save native data unpacked if they will be
gridded with `like=`.

## `grid_limb_sounders`

Interpolates each profile in height, as the loader did before the split
(linear; pressure in log(pressure); longitudes unwrapped; pchip, spline and
makima only where linear gives a value, Q18).

- `height_scale` (km, default 18 to 60 every 0.5 km); `height_range`
  (default (0, inf)) clips it, with a warning if the grid reaches heights the
  loader's `height_range` dropped.
- `interp_type` ("linear"); `extrapolate` (False; marks `extrapolated`).
- `dx=True`: distance to the previous profile at each level.
- `like`, as above.

```python
import numpy as np
obs_g = grid_limb_sounders(load_limb_sounders("2007-01-01", "SABER"),
                           height_scale=np.arange(20, 100.5, 1), dx=True)
```

Grid points take every state of the native points they come from;
`outside_requested_range` and `outside_physical_range` are checked again on
the grid.

## `grid_nadir_sounders`

Per segment: gap filling along track, regridding to a regular distance grid,
then (3-D) a regular vertical grid.

- `n_cross`, `n_along` (defaults 90 across, 135 along track per granule), or
  `dx_cross`, `dx_along` in km (override the numbers). A `dx_cross` axis is
  centred on the middle of the cross-track range, with a point there (MATLAB
  starts at the edge pixel; Q20); the `n_cross` axis runs edge to edge.
- `interp_type` ("linear" or "nearest") and `extrapolate`: horizontal only.
- `height_scale` (3-D; default a 3 km grid from the lowest native level; pass
  the native `altitude` to keep native levels); `height_range` (default
  (0, inf)) clips it and warns, as for limb. Because the default grid starts
  at the input's lowest level, a loader `height_range` shifts it (e.g. 20, 23,
  26 ... km instead of 21.5, 24.5 ... km for levels every 1.3 km to 19.7 km
  then every 2.7 km; AIRS's 3 km levels are unaffected): give other vertical
  ranges to the gridder. With the loader's default (AIRS and IASI 3-D:
  20-60 km) the grid starts at the lowest level kept.
- `fill_gaps`, `fill_max_scans`: below.
- `dx`, `dy`: distance (km) to the previous along-track row and cross-track
  point.
- `like`, as above.

```python
ds = load_nadir_sounders(["2007-01-01T00:00", "2007-01-01T02:00"], "AIRS")
airs_g = grid_nadir_sounders(ds)                          # 135 x 90 per granule
airs_g = grid_nadir_sounders(ds, dx_cross=20, dx_along=20)  # 20 km spacing
airs_g.attrs["grid_spacing_km"]                           # [along, cross, vertical]
```

**Gap filling.** IASI gaps (screened points and file NaNs) are filled by
default before regridding: `fill_gaps="linear"` in along-track row number
(nearest value at a segment's ends), within segments, for runs of up to
`fill_max_scans=5` rows of the native swath (IASI 2 rows per 8-s scan, CrIS 3,
AIRS 1; `np.inf` for no limit, None for the default). AIRS and CrIS are filled
only if asked; `"none"` turns filling off. `bad_geolocation` values are never
filled. Filled values have the state `filled` and no "no value" state (so
`states.no_value_mask` keeps them); their
count (removed as bad vs missing) is in the temperature's `comment`, the
choice in the `gap_fill` attribute, and filling over 5 % of the values warns.
`fill_gaps="nearest", fill_max_scans=np.inf` matches MATLAB to 1e-12 K where
the load is one segment (MATLAB fills across the whole array, this within
segments of placeable scans).

```python
ds = load_nadir_sounders(None, "IASI", granules=[("2007-11-06", 100)])
ds_g = grid_nadir_sounders(ds)
ds_g.attrs["gap_fill"]                                      # "linear(max_scans=5)"
states.has_state(ds_g.temperature_flag.values, "filled")    # where values were filled
ds_g = grid_nadir_sounders(ds, fill_gaps="none")            # gaps left as NaN
ds_g = grid_nadir_sounders(ds, fill_gaps="nearest", fill_max_scans=np.inf)   # as MATLAB
```

A swath with no two placeable scans gives an empty Dataset and a warning.

## `grid_time_height` and `grid_trajectories` (first versions, preliminary)

New code; defaults and rules may change.

- `grid_time_height(ds, time_step=, height_scale=, height_range=, like=)`
  averages rows in regular time bins (no interpolation): grid times every
  `time_step` from the first native time, each the level-by-level mean (NaN
  ignored) of rows in [t - step/2, t + step/2), states ORed. Repeated time
  stamps and ALOMAR's pairs (rows 0.5-25 s apart every 5 minutes) share a bin;
  empty bins are NaN (`no_observation`), so sessions are never bridged.
  Default `time_step`: the median step between acquisitions, rows closer than
  a tenth of the upper quartile of native steps counting as one (ALOMAR 300 s;
  299.5 s on 2007-01-23). Heights are kept if they lie on one regular lattice
  found from the data (ALOMAR 0.15 km), else `height_scale` is required.
  Whole-number extras take the row nearest the bin centre. NaT times are
  refused. Known limitation: ALOMAR's two streams start at different heights
  and differ by 3-13 K, so their mean steps where the second stream begins.
- `grid_trajectories(ds, axis=, spacing=, dx=, like=)` puts each flight on a
  regular axis: `"distance"` along the flight (aircraft default) or `"time"`,
  both keeping the whole flight (samples sharing an axis value, e.g. a
  stationary aircraft, are averaged), or `"altitude"` (radiosonde default),
  which keeps only the ascent (an aircraft's climb). `spacing` defaults to
  the median native step; NaN outside each flight, no extrapolation; `sample`
  becomes the regular axis. Positions marked `bad_geolocation` or out of
  range are ignored.

```python
th = grid_time_height(load_time_height("2007-06-04", "ALOMAR"))   # 300 s bins
sondes = grid_trajectories(load_trajectories("2010-01-15", "DWDsondes"))
```

## Swaths, time-height series and radiosondes as profiles

`to_profiles` turns a gridded 3-D swath (one profile per swath point), a
time-height series (one profile per time) or radiosonde ascents (one
profile per flight) into the profile format, so profile tools can use them
too. A native swath is refused (grid it first):

```python
swath = grid_nadir_sounders(load_nadir_sounders(["2007-01-01T00:00", "2007-01-01T01:00"], "AIRS"))
prof = to_profiles(swath)
prof.temperature                   # (profile, level)
prof.pressure                      # estimated from altitude, marked derived
prof = to_profiles(load_time_height("2007-01-23", "ALOMAR"))

# radiosondes: each ascent on one regular height grid (0.05 km by default)
prof = to_profiles(load_trajectories("2010-01-15", "DWDsondes"))
prof = to_profiles(load_trajectories("2010-01-15", "DWDsondes"), dz_km=0.1,
                   height_range=(0, 30))
```

For radiosondes, each flight's ascent (up to its highest altitude) is
interpolated linearly in height, pressure in log(pressure), with no
extrapolation and no bridging of a missing sample; the choices are in the
`conversion` attribute. Aircraft trajectories are refused.

Combining limb profiles with `to_profiles(swath)` output mixes float64 and
float32 data variables: both are valid profile data, but stacking them gives
float64.

## Detrending

`analysis.detrend` removes the background with the group's current
methods and returns a copy of the Dataset with two variables added,
`<var>_perturbation` and `<var>_background` (float32, each with a `_flag`;
`var` is `temperature`, or `brightness_temperature` for 2-D swaths). It needs
gridded data (the `gridding` attribute): given native data it raises an
error naming the gridder to use. The method is chosen from the data: a
Savitzky-Golay filter in height for profiles and time-height series (18 km,
order 2; 5 km for radiosondes, as Wright et al. 2016 are understood to have
used, confirmed by the group (2026-11-28)), a 4th-order polynomial across
track for swaths, and `"hindley23"` for planetary-wave-filtered profiles.
Every number is an option.

```python
import json
from atmosgw.curate import detrend
from atmosgw.curate.analysis import TropopauseKinkWarning

ds = grid_limb_sounders(load_limb_sounders("2007-01-01", "HIRDLS"))
out = detrend(ds)                              # Savitzky-Golay, 18 km, order 2
out.temperature_perturbation                   # (profile, level), K, float32
out.temperature_background
out = detrend(ds, length_km=10, order=3)       # any number can be changed

# AIRS: smooth 3 x 3 (cross x along track), then the polynomial across track
airs = grid_nadir_sounders(load_nadir_sounders(["2007-01-01T00:00", "2007-01-01T01:00"], "AIRS"))
out = detrend(airs, steps=[("smooth", {"size": {"cross_track": 3, "along_track": 3}}),
                           "polynomial"])

# planetary-wave-filtered files: load and grid them, then use them as the background
pw = grid_limb_sounders(load_limb_sounders("2007-01-01", "HIRDLS", hindley_pws=True))
out = detrend(pw, method="hindley23")          # (also the default for these data)
out = detrend(pw, steps=["hindley23", ("savgol", {"length_km": 18})])

# radiosondes: convert to profiles first (detrend refuses trajectories)
out = detrend(to_profiles(load_trajectories("2010-01-15", "DWDsondes")))

# time-height series
out = detrend(grid_time_height(load_time_height("2007-01-23", "ALOMAR")))

# native data are refused:
# detrend(load_limb_sounders("2007-01-01", "HIRDLS"))   # ValueError: grid it first
```

In a chain each step acts on what the previous one left, the backgrounds
are added, and `"hindley23"` must come first. After a smoothing step
(`kernel="box"` or `"gaussian"`), perturbation plus background is the
smoothed input, not the input. Time-height series get the limb default
(Savitzky-Golay, 18 km, order 2), because the package has no lidar-specific
method. Existing variables of the same names (e.g. the producer's
`brightness_temperature_perturbation` in AIRS 2-D files) are an error unless
`overwrite=True`.

**Missing values.** By default they spread as in MATLAB: a polynomial row
with any NaN gives NaN, and one NaN in a Savitzky-Golay frame removes half
a frame either side. With `skip_nan=True` each fit uses the values present,
so only the missing values stay missing. Values the input has but the
output could not compute are `not_computed` in the output's flags. The
input's other states are kept (e.g. `filled` on gap-filled IASI values).

**Gridded data only.** The Savitzky-Golay filter, the polynomial in pixel
index and smoothing work in index, not distance, so they need the regular
spacing the gridders give (native heights are irregular). The option
`require_regular` is removed (since 2026-12-04): native data cannot be
detrended. MATLAB's `gwanalyse_limb` interpolates to a regular height grid
itself before filtering; here `grid_limb_sounders` does (default grid, or
`height_scale`).

**Tropopause kink mask (off by default).** A tropopause kink is a sharp
reversal of the temperature gradient, cooling with height below and warming
above, most likely the tropopause. A vertical filter leaves a spike (several
K) in the perturbation there. With the mask, after a Savitzky-Golay step the
perturbation and background within 2 km either side of each profile's
tropopause kink are set to NaN (`not_computed`), with a
`TropopauseKinkWarning` giving the number of values. By default
(`mask_tropopause_kink=None`) the mask is applied only at tropopause heights
you give (`tropopause_kink_km`); `mask_tropopause_kink=True` also finds them.

It is off by default because the finding rule also fires on gravity waves
(about 1.5-3 K for vertical wavelengths of 3-8 km where the background
gradient is small, as in much of the lower stratosphere) and so removes the
strongest of them: on the default 18-60 km limb grid none of the kinks found
in HIRDLS and about 1 in 4 of those in SABER (2007) were at the tropopause.
It also misses a sharp kink into an isothermal layer. When the data reach
below 15 km and the mask is off by default, a `TropopauseKinkWarning` says
so: wave amplitudes within about 4-6 km of a sharp tropopause are then
dominated by the spike.

The rule: a tropopause kink is a level between 5 and 22 km where the mean
gradient over the 2 km below is negative, the one over the 2 km above is
positive, and the difference (its strength) is at least 3 K/km. It is looked
for in the values given to the first Savitzky-Golay step (for
`["hindley23", "savgol"]`, in the residual), and only for variables in K.
With the mask, the heights (and, where found rather than given, the
strengths) are returned as `tropopause_kink_altitude` and
`tropopause_kink_strength` (NaN where there is none). This is a guard for the
filter, not a tropopause product: it finds such reversals wherever they are
in the data, including noise that looks like one.
`find_tropopause_kink(altitude, temperature)` applies the same rule to any
[profile x level] arrays.

```python
out = detrend(ds, tropopause_kink_km=16)       # mask at given heights: one, or one per profile
out = detrend(ds, mask_tropopause_kink=True)   # find the tropopause kinks and mask them
out = detrend(ds, mask_tropopause_kink=True, mask_half_width_km=3)  # a wider mask (default 2 km)
out = detrend(ds, mask_tropopause_kink=True,
              tropopause_kink_options={"min_strength": 5, "search_km": (8, 20)})
                                               # passed to find_tropopause_kink; also
                                               # depth_km (2) and resolution_km (0.25)
out = detrend(ds, mask_tropopause_kink=False)  # no mask, and no warning for low data

import warnings
warnings.simplefilter("ignore", TropopauseKinkWarning)   # drop the warnings
```

**Filling NaN.** The S-transform cannot take NaN, and the perturbation
keeps those of the tropopause kink mask, the filter frames and the input.
`fill_nan="linear"` interpolates them linearly (in index) between the
values either side; `fill_nan="zero"` sets the perturbation to 0 there, as
MATLAB's `gwanalyse_limb` does before its S-transform, and leaves the
background NaN. Only NaN between two values of the same row along
`fill_dim` are filled (default `level` for profiles and time-height
series, `along_track` for swaths, within each `segment`). NaN at the ends
stay NaN unless `fill_ends=True`, which sets them to 0 in the perturbation
(with either method; nothing is extrapolated, and the background stays NaN
there), as MATLAB does. A row with no value at all is left NaN. Points with
`bad_geolocation` are never filled, and `fill_max_points` applies to end
runs too. Filling is applied last, so the fits never see filled values.
Filled values have the state `filled` (and `derived`, with no "no value"
state); a `FilledValuesWarning` gives the counts (end values separately),
which are also in the `detrending` attribute (`fill_nan`) and the
variables' `comment`. Off by default.

```python
out = detrend(ds, fill_nan="linear")             # interior NaN interpolated
out = detrend(ds, fill_nan="zero")               # 0 in the perturbation (as MATLAB)
out = detrend(ds, fill_nan="zero", fill_ends=True)  # the ends too: MATLAB's zeroed array
out = detrend(ds, fill_nan="linear", fill_max_points=8)  # runs of more than 8 NaN left
out = detrend(airs, fill_nan="linear", fill_dim="cross_track")
states.has_state(out.temperature_perturbation_flag.values, "filled")
```

**The record.** Each output variable's `detrending` attribute holds the
chain as JSON, with every option, the frame used and the mask (None when
it is off):

```python
out = detrend(ds)
json.loads(out.temperature_perturbation.attrs["detrending"])
# {'variable': 'temperature', 'steps': [{'method': 'savgol', 'order': 2,
#   'length_km': 18.0, ..., 'frame_levels': [37, 37], 'frame_km': 18.5}],
#  'skip_nan': False, 'tropopause_kink_mask': None}
```

The output still passes `validate` in its format.

`detrend(ds, verbose=True)` prints each step, the progress of long loops and
the elapsed time; the output is the same.

## Waves in limb profiles (new and preliminary)

`analyse_waves` S-transforms detrended limb profiles along height (with the
`ndst` package) and measures the dominant wave at every level. It is signal
processing only: no g, N, density, east/north rotation or upward-propagation
sign flip, and wavenumbers come back as measured, as 1/wavelength in km^-1.
`help(atmosgw.curate.analysis.waves)` has the options, outputs and flags.

```python
from atmosgw.curate import analyse_waves, detrend

d = detrend(ds, fill_nan="zero", fill_ends=True)     # zeros where input is missing
w1 = analyse_waves(d, "limb_1d")                     # (profile, level)
wp = analyse_waves(d, "limb_pairs")                  # (pair, level), adjacent profiles
wm = analyse_waves(d, "limb_pairs", options="legacy")  # the earlier analysis's choices
wp.wavenumber_link                                   # horizontal, along the pair
```

`verbose=True` prints progress (profiles or pairs done, elapsed seconds).

- `limb_pairs` results live on a `pair` dimension (profile i with i + 1; one
  fewer than profiles) with midpoint `latitude`, `longitude`, `time`, the two
  member positions (`profile_a`, `profile_b`), `separation` (km) and
  `time_difference` (s). The midpoint longitude is returned in (-180, 180]
  whatever range the input uses (inputs 350 and 355 give -7.5). This layout,
  the flag bits, the variable names and the sign of `wavenumber_link`
  (positive when the phase increases from the first profile of the pair to
  the second, for a vertical wavenumber taken as positive) are preliminary.
- Amplitudes (two, always named): `amplitude_voice` is the amplitude of the
  chosen voice, never boosted; `amplitude_boosted` (with `boost_factor`, their
  ratio) is ndst's boosted amplitude of the same voice, present unless
  `boost=False`. See "Which amplitude" below. Pairs have no boosted amplitude:
  `amplitude_voice` is that of the first profile of the pair, `amplitude_voice_b`
  of the second, and `amplitude_covarying` is the cospectrum's (all never
  boosted). There is no combined best estimate.
- Nothing is set to NaN because a test failed: `wave_flag` is a bit mask
  (pair too far or late, too few linked levels, phase difference too small,
  input missing or filled, no peak, not analysed). To mask as MATLAB does:

```python
good = wp.wave_flag == 0
amplitude = wp.amplitude_covarying.where(good)
```

- The levels must be evenly spaced and ascending, or a ValueError is raised;
  nothing is regridded here (use `grid_limb_sounders`). Fill the perturbation
  first (`fill_nan`): `analyse_waves` treats `filled` values as missing input,
  flags them and does not fill.
- The input's `detrending` attribute is passed through; `analysis` records
  the preset, every option (`boost` too), the `ndst` version and commit and the
  package version.
- Limb only (preliminary): `n_waves=2` reports several waves per point on a
  last `wave` dimension, wave 1 the strongest (`peak_rule`: "consistent", wave
  1 is the single-wave result, or "findpeaks", local maxima only, the `legacy`
  set's); `full_spectrum=True` adds each profile's whole transform as
  `spectrum_real`, `spectrum_imag` on (profile, level, scale) with
  `spectrum_wavenumber`. Details in `help(atmosgw.curate.analysis.waves)`.
- `taper=(bottom_km, top_km)` (with `taper_length_km`) extends each profile with
  zero levels to those limits, the first of them a linear ramp, before the
  transform; the outputs stay on the original levels. Use it to compare
  instruments with different height ranges voice by voice: put them on the same
  level spacing and give every one the same limits, covering all of them (and
  the same `pad` and `scales`); they then share the same voices
  (`spectrum_wavenumber`). `taper=True` means 0 to 100 km, widened to any data
  outside, so it gives the same voices only if every instrument lies within
  0-100 km. The values at a shared height still differ somewhat, because the
  longer voices also see heights only one instrument covers.

### Which amplitude (limb and swath presets)

The voice with the largest amplitude at a point is chosen first; its amplitude
is then reported in two ways.

- `amplitude_voice`: `abs` of the chosen voice, as the transform gives it. For a
  compact wave packet it is a lower bound. On a synthetic packet of 1.5 cycles
  it reads 0.53 to 0.66 of the true peak amplitude, the boosted one 0.69 to
  0.78 (`docs/validation.md`).
- `amplitude_boosted`: ndst's Hilbert boosting, in two steps. (1) The voice field
  is multiplied by one number, so that its mean equals the mean envelope of the
  input (the `abs` of its analytic signal). (2) At each point the amplitude is
  the square root of the scaled voice amplitude times the envelope of the input
  there. It is closer to the amplitude of an isolated compact wave, as the MATLAB
  analyses report it, but it is partly the envelope of the whole input (noise and
  other waves included), depends on what else is in the array (a strong wave
  elsewhere changes it), and is defined for the single dominant wave only: with
  `n_waves` above 1 it stays on (profile, level), for the largest voice.

Use `amplitude_boosted` for the amplitude of an isolated wave, and
`amplitude_voice` for anything that decides whether a wave is present (a
threshold, a detection, a mask): noise alone gives a boosted amplitude above
the voice amplitude at most points (median 1.4 to 2.4 times in the tests).

- Wavenumbers and the chosen voice never depend on `boost`. In the `legacy` set
  the phase comes from the boosted call and differs from the unboosted one by
  float32 rounding (up to 5e-7 rad); a point is also flagged where the boosted
  amplitude is 0 or NaN, so flags can differ from a `boost=False` run in such
  degenerate cases (none on the real data checked).
- `boost=False` omits `amplitude_boosted` and `boost_factor`.
- The covarying and linked amplitudes (`limb_pairs`, `swath_2dp1`) are never
  boosted. `limb_pairs` has no boosted amplitude and `boost` has no effect
  there: boosting is defined for a profile's or field's own dominant voice
  only, and the voice the cospectrum chooses is often not the profile's
  dominant one. For a boosted amplitude of the same profiles use `limb_1d`.
- With `height_scaling` both amplitudes are divided by the same weights.

## Waves in nadir swaths (new and preliminary)

The same function takes a detrended swath (`load_nadir_sounders`, then
`grid_nadir_sounders`, then `detrend`) with three more presets. Each
along-track `segment` is transformed on its own; the outputs are on the
input's (along_track, cross_track, level) with its coordinates and
geolocation. One dominant wave per point; wavenumbers are 1/wavelength in
km^-1, signed as measured; no rotation to east/north, upward-propagation flip
or momentum flux. The module's help has the options, the sign convention and
the flags.

```python
d = detrend(airs, fill_nan="zero", fill_ends=True)
d = d.isel(level=(d.altitude >= 20) & (d.altitude <= 60))    # MATLAB's ZRange
w3 = analyse_waves(d, "swath_3d")           # 3-D S-transform: amplitude, 3 wavenumbers, phase
wp = analyse_waves(d, "swath_2dp1")         # 2-D per level + phase difference between levels
w2 = analyse_waves(d, "swath_2d")           # 2-D per level only
wm = analyse_waves(d, "swath_3d", options="legacy")    # gwanalyse_airs_3d's choices
ws = analyse_waves(d, "swath_2dp1", height_scaling=7.0)  # scale height in km
```

`verbose=True` prints a line per segment with the elapsed seconds and, for
`swath_2d` and `swath_2dp1` with five segments or fewer, the levels done.

- `swath_2dp1` gives `wavenumber_level` from the measured phase difference
  (`phase_difference`, upper level minus lower: PRELIMINARY sign) and the
  amplitudes `amplitude_voice` and `amplitude_boosted` (the level's own, see
  "Which amplitude"), `amplitude_voice_a`/`_b` (the linked levels) and
  `amplitude_covarying` (both from the unboosted spectra). The default takes the sign of
  `wavenumber_level` from that phase difference and reports the horizontal
  wavevector with a positive along-track component, so the vertical sign is the
  tilt of the wave; `vertical_sign="fft"` (the `legacy` set) takes it from the
  3-D Fourier scale, which is always positive, and keeps that scale's horizontal
  signs. In `swath_3d` the vertical wavenumber is positive by construction.
- `height_scaling` (`swath_3d` and `swath_2dp1`; off by default) multiplies the
  input by `exp(-(z - z_ref) / (2 H))` before the transform and divides the
  amplitudes by it afterwards: give a scale height in km, `"piecewise"` (a
  piecewise scale height from standard-atmosphere pressure levels, 7.29 km at
  the reference of 42 km) or one weight per level. The output says whether
  amplitudes were scaled back (`amplitude_scaled_back`). The `legacy` set
  scales on `swath_3d` only. PRELIMINARY.
- The spacing must be regular along every dimension the preset transforms or
  links across (checked as for `detrend`: 1 %), the levels ascending; otherwise
  a ValueError. NaN and `filled` values count as zero and get flag 8; nothing is
  regridded (use `grid_nadir_sounders`) or filled. Short segments (under
  `min_segment_rows`, 4) are NaN with flag 32. Flags and options are as for
  the limb presets.
- `options="legacy"` reproduces `gwanalyse_airs_3d`'s choices (ndst's guided
  scales, boosting, height scaling on the 3-D route, the MATLAB vertical sign
  and top level), but not its numbers exactly: `ndst` corrects the Hilbert mask
  of `nph_ndst`, so 1 to 10 % of the points choose another voice (see
  `docs/validation.md`). MATLAB's boosted amplitude `A` is `amplitude_boosted`
  (boosting is on by default here too); `amplitude_voice` is the same voice
  unboosted. In the `legacy` set the phase (`swath_3d`, `swath_2d`, `limb_1d`) is
  that of the boosted voice, as MATLAB's; it differs from the unboosted voice's
  by float32 rounding (up to 5e-7 rad), the wavenumbers not at all.

## Wavelengths, directions, energy and momentum flux (new and preliminary)

`parameters.wave_parameters` turns the wave records into physical
quantities. Give it the records and the detrended Dataset they came from (for
the smooth background temperature and, where present, pressure).

```python
from atmosgw.curate import wave_parameters

p = wave_parameters(w3, d)                          # unboosted amplitude, N = 0.02 s^-1
p = wave_parameters(w3, d, amplitude="boosted")     # flux goes as amplitude squared
p = wave_parameters(w3, d, buoyancy_frequency=n_field, density=rho_field)  # your own state
p = wave_parameters(wm, d, options="legacy")        # MATLAB's rotation (and pair background)
p["momentum_flux_zonal"], p["momentum_flux_meridional"], p["direction"]
```

- Added: `potential_energy` (J kg^-1, every preset); `vertical_wavelength`
  and `horizontal_wavelength` (km); for swaths `wavenumber_zonal`,
  `wavenumber_meridional` (and, for `swath_3d` and `swath_2dp1`,
  `wavenumber_vertical`) and `direction` (degrees clockwise from north);
  `momentum_flux` (mPa: absolute and a lower limit for `limb_pairs`;
  magnitude for `swath_3d`, `swath_2dp1`) and the signed
  `momentum_flux_zonal`, `momentum_flux_meridional`; and the
  `background_temperature`, `background_pressure` and `background_density`
  used. Everything in the records is kept.
- `swath_3d` and `swath_2dp1`: upward propagation is assumed and the whole
  wavevector flipped to m <= 0; the attribute `parameters` says so.
  `swath_2d` has no vertical wavenumber, so its directions stay ambiguous by
  180 degrees and it gets no flux. `limb_1d` gets energy and vertical
  wavelength only.
- N (0.02 s^-1), g, temperature (the detrender's `<var>_background`, never the
  raw temperature), pressure (the data's, else from height) and density (ideal
  gas) are placeholders, each replaceable by a number or an array; the later
  global context will supply them. Every wave is treated on its own and as a
  point; no observational-filter or attenuation correction is applied.
- The default rotation takes the along- and cross-track directions at each
  point from the geolocation, as MATLAB `gwanalyse_airs_3d` does since
  2026-12-04. `options="legacy"` reproduces MATLAB before that fix: one
  centre-line bearing, wrong at the swath edges at high latitude (up to 40
  degrees at 81 N; Q24).

## Noise floor of the pair amplitudes (new and preliminary)

`make_noise_floor` gives the amplitude that unrelated profiles reach by
chance, per height, vertical wavenumber, place and season, after Wright and
Gille (2013, Sect. 3.2). `apply_noise_floor` looks the waves of a `limb_pairs`
analysis up in it. Details, and where this departs from the paper (Kelvin, not
normalised; a second pool of detected peaks), are in the module docstring of
`analysis.noise_floor`.

```python
from atmosgw.curate import make_noise_floor, apply_noise_floor, analyse_waves

d = detrend(g, fill_nan="zero", fill_ends=True)          # a month or more of limb profiles
floor = make_noise_floor(d, n_waves=1)                   # sliding windows: 5 deg x 30 deg x 15 days
floor.to_netcdf("floor.nc")                              # plain to_netcdf; xarray.load_dataset to read
w = analyse_waves(d, "limb_pairs", n_waves=1)            # the same wave options
w = apply_noise_floor(w, floor)                          # noise_percentile, noise_floor, flag bits 64, 128
w = apply_noise_floor(w, floor, null="peaks", floor_percentile=95)   # the pool of detected peaks
w = apply_noise_floor(w, floor, mask=99)                 # also NaN the wave quantities below the 99th
region = make_noise_floor(d, lat_centres=[50.0], lon_centres=[0.0],
                          day_centres=[1.0], lat_half_width=90, lon_half_width=180,
                          day_half_width=183)            # one window for everything
paper = make_noise_floor(d, layout="paper")              # the paper's 10 x 60 degree boxes, by month
```

- Every analysed profile is paired with `partners` (10) others from its window
  at least `min_separation_hours` (24) away; the amplitudes of those pairs
  are the null. A percentile is NaN where fewer than `min_tail` (10) samples
  lie above it, so the "peaks" pool (detected picks only) has few upper
  percentiles unless there are many pairs.
- The table is `noise_amplitude` (null, day, latitude, longitude, altitude,
  wavenumber, percentile) in the units of the input; a whole window is held in
  memory as pairs x levels x scales, and the default windows are 36 x 12 x 25,
  so restrict the region and the levels for a first try.
- A floor describes only waves made with the same options
  (`c`, `pad`, `scales`, `taper`, wavelength limits, `n_waves`, `peak_rule`,
  `drop_first_scale`); other options raise a ValueError.
- Other null distributions: `normalise=True` divides each profile by its
  standard deviation (then `apply_noise_floor(..., records=d)`), and
  `noise_std=1.0` takes the null from synthetic white noise of that standard
  deviation; not together.
- `mask=None` (default) changes no value; `wave_flag` gains 64
  (`below_noise_floor`) and 128 (`no_noise_floor`: no floor at the point, only
  flagged, never masked). `keys=["name"]` splits the floor by per-profile
  categories; pass `records=` to `apply_noise_floor` then.

## Saving

```python
from atmosgw.curate import load_netcdf, to_netcdf

to_netcdf(ds, "/path/to/output.nc")              # checked first: invalid data are refused
back = load_netcdf("/path/to/output.nc")         # the same Dataset, checked again
to_netcdf(ds, "/path/to/small.nc", pack=True)    # smaller, lossy: see below
```

`to_netcdf` compresses the file, keeps times exact (`datetime64[us]`), and
writes under a temporary name, renamed only when the file is complete, so a
failed write leaves nothing behind. An existing file is an error unless
`clobber=True`. With `pack=True`, temperatures are stored to 0.01 K,
uncertainties to 0.001 K, and computed positions and heights to about 1 cm
and 1 mm (as scaled integers); pressure, times, flags, extra variables and
positions read straight from float32 files are stored as they are. Missing
values in text extras (some GNSS `MetaData` columns) come back as empty
text. Use packing for archives, not where a result must be reproduced
bit for bit. (`ds.to_netcdf` from xarray works too, but writes invalid
Datasets as well, and times come back as `datetime64[ns]`.)

A gridded day of AIRS is 0.6 GB returned and needs about 2.6 GB while
loading (2007-01-01); IASI is similar. Save large outputs to a data disk
with room, not to your home folder.

## Same option, different behaviour

| Option | limb | nadir | trajectories |
|---|---|---|---|
| `lat_range`, `lon_range` (loaders) | keeps profiles with a native level inside the box | keeps along-track rows with any native pixel in the box | not available |
| `height_range` (loaders) | clips the native levels (default none) | the same; default the trusted range (AIRS, IASI 3-D: 20-60 km) | not available |
| default heights (gridders) | 18-60 km every 0.5 km (as MATLAB) | a 3 km grid from the lowest native level (as MATLAB) | none: `grid_trajectories` uses an axis (altitude for sondes) |
| `extrapolate` (gridders) | vertical, beyond each profile | horizontal, in the regridding | not available |

## Things to know

- The AIRS 3-D daily files store times as float32, so times are up to 8-32 s
  off, and temperatures rounded to whole kelvin (about 0.3 K rms).
- Limb data keep the type the files give (mostly float64); nadir data are
  float32. Either is far finer than the data's precision.
- `day_night=True` marks a pixel as day where the solar zenith angle is
  below 96 degrees, where L. Hoffmann's retrieval switches (his C code; IASI's
  retrieval shares it: `help(atmosgw.curate.solar)`).
- The UNVERIFIED items and other known limitations (IASI's start date and
  100 K values, ALOMAR, FAAM, leap seconds, MLS heights above the checked
  range) are listed once, in the README's "Known limitations".
- GNSS: the group's merged files hold the same occultation from several
  processing centres; one copy is returned (`keep_duplicate_occultations`
  for all). JPL profiles have no per-level positions (their profile
  position is used at every level) and hour-rounded times (the occultation
  id's time is used). See Q9-Q11 in `docs/quirks.md`.
- The newer readers leave the data as distributed: known oddities and gaps
  are listed in `docs/data_supply.md`, and open questions in the readers'
  docstrings.
