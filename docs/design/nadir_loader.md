> **Superseded.** This is the design record of 2026-11-25 and is kept for its
> decisions. The current behaviour is in `docs/usage.md`
> and the docstrings; where they differ from this page, they are right.

# Design: `load_nadir_sounders` (port of [`prep_airs_3d`](https://github.com/corwin365/MatlabFunctions/blob/master/DatasetSpecific/AIRS/prep_airs_3d.m))

**Status:** design of 2026-11-25, implemented in 0.4-0.5 (format version 1).
Built later, in 0.7.0 (CHANGELOG): `data.to_netcdf` with packing, and
detrending and smoothing as `analysis.detrend` (2026-11-28; §7), and gap
filling as the loader's `fill_gaps` and `detrend`'s `fill_nan`.
Decisions marked *agreed* were agreed on 2026-11-25; anything else was a
proposal at the time.

**Status note (2026-12-04): the gridding parts moved.** Gap filling,
horizontal regridding, the vertical grid and their options (`original_grid`,
`original_z`, `n_cross`, `n_along`, `dx_cross`, `dx_along`, `height_scale`,
`interp_type`, `extrapolate`, `fill_gaps`, `fill_max_scans`,
`keep_native_geolocation`) are no longer options of `load_nadir_sounders`,
which returns the native swath. They are options of `grid_nadir_sounders`;
see [`gridding.md`](gridding.md) and `help(grid_nadir_sounders)`. This
document is kept as the record of the design: the signature block (§6), its
option rows and the pipeline steps 3 (gap fill), 5 and 6 (§9) describe the
loader before the split and are marked *moved* below.

Companion document: [`data_formats.md`](data_formats.md), which defines the
output format this loader produces.

## 1. Purpose and scope

Port the MATLAB `prep_airs_3d` (corwin365/MatlabFunctions,
`DatasetSpecific/AIRS/prep_airs_3d.m`, as fixed in November 2026) to Python,
as `atmosgw.curate.obs.load_nadir_sounders`: load nadir-sounder swaths and
return them in a common format, on a regular grid by default.

- **Instruments now:** AIRS and IASI; CrIS (2-D, since 2026-11-27).
- **Instruments later**, without changing the core: IASI-NG and similar
  cross-track scanners.
- **Products:** 3-D (retrieved temperature on levels) and 2-D (a single layer,
  e.g. brightness temperature in one or more channels). The core handles both;
  2-D readers exist for AIRS (0.3.5) and CrIS (0.7.0).
- **Not in the loader:** detrending and smoothing, which become general
  analysis functions (§7), as the Curate pipeline has a separate Detrender.

## 2. Place in the Curate pipeline

From the Curate plan (*Seeing the Unseen* / GW-LIFT slides, "GW property
retrieval plan"):

```
instrument loader(s) -> Detrender -> Stockwell transform -> Parameter Engine -> Fuse
        ^                                                     ^        ^
        | characterisation package (CP)                       | CP     | geophysical context (GC)
```

What this asks of a loader, and how this design answers it:

| Plan requirement | In this design |
|---|---|
| Common interfaces and data structures ("very high" priority) | Formats specified and checked: `data_formats.md`, `data.validate` |
| Consistent treatment across instruments; extensible to new ones | One core shared with the limb loader; per-instrument readers behind a fixed contract (§5) |
| Fully incorporates instrument QC | Extensible per-variable state flags (`<variable>_flag`), shared registry of states; instruments' own flags passed through |
| Uncertainties: interfaces now, implementation later | `<variable>_uncertainty` naming; static uncertainty in the CP, linked by attribute |
| Provenance / independence for Fuse (e.g. 2-D and 3-D AIRS share radiances) | In the CP, linked by attribute |
| Sampler and CPs need sampling and viewing geometry | Native geolocation kept on request; slots for satellite geometry (§8) |
| Detrender consistent across 1-D/2-D/3-D | Detrending outside the loader, general over dimensions (§7) |

## 3. Decisions

| # | Question | Decision |
|---|---|---|
| 1 | Name | `load_nadir_sounders` (*agreed*) |
| 2 | Granules | Primary product is one continuous swath over the time range; granules are accounting. Data can be requested by granule, and every row records its granule (*agreed*) |
| 3 | Detrending, smoothing | Outside the loader, in `analysis/` (*agreed*) |
| 4 | 2-D products | No `level` dimension; a `channel` dimension where there are several (*agreed*) |
| 5 | Quality control | Extensible flags (*agreed*): one CF bitmask with a shared registry of bits (`data_formats.md` §6) |
| 6 | Uncertainty and provenance | In the characterisation package (*agreed*); data carry only per-point values supplied by the files, and a link to the CP |
| 7 | Shared helpers | Moved out of `obs/_limb_tools.py` into `obs/_common.py`, limb outputs bit-identical (*agreed*) |
| 8 | Selecting data | By `time_range` and `time_handling`, as limb; `granules=` as an option (*agreed*) |
| 9 | Formats | Written down and checked (`data_formats.md`) (*agreed*) |
| 10 | Bad points | NaN in every reader (*agreed*). Gaps are filled in the loader only by the visible, flagged `fill_gaps` step (2026-11-28; IASI default `"linear"`, others `"none"`; §6, §9), not by a separate function as first planned (§7) |
| 11 | Absent quantities | "Never available" (e.g. geometry not in the files) is recorded separately from "missing here" and "bad" (*agreed*; `data_formats.md` §6) |
| 12 | Smoothing | Our own boxcar implementation, not a port of `smoothn` (*agreed*) |
| 13 | Leap seconds | Ignored: well below wave timescales (*agreed*) |

## 4. Architecture

| Layer | Limb (exists) | Nadir (new) |
|---|---|---|
| Public loader | `obs.load_limb_sounders` | `obs.load_nadir_sounders` |
| Step-by-step core (MATLAB names, compared with MATLAB) | `obs/limb.py: _load_limb_arrays` | `obs/nadir.py: _load_nadir_arrays` |
| Instrument readers | `obs/_limb_<inst>.py` | `obs/_nadir_airs.py`, `obs/_nadir_airs2d.py`, `obs/_nadir_iasi.py`, `obs/_nadir_cris.py`; later `_nadir_iasing.py` |
| Load-time helpers | `obs/_limb_tools.py` | `obs/_common.py`, shared by both |
| Array maths | `profiles.py` | `profiles.py` (vertical interpolation, unchanged) + new `swath.py` |
| Formats and flags | (implicit) | `data/formats.py`, `data/states.py`, `data.validate` |
| Analysis | — | `analysis/detrend.py`, `analysis/smooth.py` |

### Shared with the limb loader

- **Used unchanged:** `paths.dataset_dir` and `datasets.toml` (new AIRS and
  IASI entries); `readers.find_files`, `readers.read_netcdf`; `matlab_time`;
  `geodesy` (`haversine`, `azimuth`, `reckon`, `km2deg`, which replace the
  Mapping Toolbox calls `prep_airs_3d` makes); `matlab_compat.interp1`;
  `profiles.interpolate_profiles` for the vertical grid (each swath column is
  a profile: reshape, interpolate, reshape back).
- **Moved to `obs/_common.py`:** `time_handling` rules; the load record
  (`files_read`, `files_not_found`, `multiple_matches`, variable sources and
  notes); `choose_file`; checks of shared options; the outlier rules; building
  the output Dataset and its attributes.
- **New, general:** `swath.py` (along/cross-track distance coordinates,
  regridding to a regular distance grid with the dateline unwrap, the regular
  vertical grid); solar zenith angle (port of `which_airs_retrieval`, in
  `geodesy.py` or a new `solar.py`).

## 5. Reader contract

Every nadir reader is a module with one function:

```python
load(settings, inst_info, var_names) -> (data, file_list)
```

- `settings`: the checked options, including the expanded time range and any
  requested granules.
- `inst_info`: where the files are, and the load record (as limb).
- `var_names`: the variables wanted, with MATLAB-style internal names
  (`Lat`, `Lon`, `Time`, `Temp`, `Alt`, ...) plus any `additional_vars`.
- `data`: a dict of NumPy arrays for all requested granules, in time order,
  already joined along track:
  - per point: `[cross, along]` (`Lat`, `Lon`, `Time` as datenums);
  - per point and level: `[cross, along, level]` (`Temp`, ...); 2-D products
    give `level` length 1 inside the core;
  - per level: `[level]` (`Alt`, km);
  - per row: `[along]` (`Granule`: granule number; `Day`: its day;
    `SourceFile`: 1-based index into `file_list`; `SourceRow`: 1-based row in
    that file);
  - optional geometry (§8) and instrument QC variables, same shapes.
- `file_list`: file names read, in order.

Gaps (missing granules or scans) are not closed up: the reader returns rows
in time order, and the core splits the swath into `segment`s at gaps (§6).

### Instrument registry

`INSTRUMENTS` in `obs/nadir.py` (as `INSTRUMENTS` in `limb.py`), one
entry per instrument; the main fields, as built:

| Field | AIRS | IASI | CrIS |
|---|---|---|---|
| `reader` | `_nadir_airs` (3-D), `_nadir_airs2d` (2-D) | `_nadir_iasi` | `_nadir_cris` |
| `n_cross` (default regridded width) | 90 | 90 (native 60) | 90 |
| `rows_per_granule` (default `n_along` per granule) | 135 | 135 | 135 |
| `row_seconds` (one along-track row) | 8/3 | 4 (2 rows per 8-s scan) | 8/3 (3 rows per 8-s scan) |
| `max_row_gap_seconds` (a longer gap ends a segment) | 180 | 12 | 12 |
| `scan_width_km` (nominal scan width) | 1785 | 2125 | 2145 |
| granule origin | from the files (granule numbers) | pseudo-granules: [6(k-1), 6k) min after 00:00 UTC | as IASI |
| `time_range` | 2002-08-30 onwards (the first daily file, `airs_2002d242.nc`) | 2007-05-29 onwards in the group's archive | 2012-01-20 onwards (SNPP CrIS first light) |
| `products` | `"3d"` (Hoffmann and Alexander retrieval), `"2d"` | `"3d"` | `"2d"` |
| `screen` (default) | none | rolling | none |
| `fill_gaps` (default) | none | `"linear"` | none |
| `regrid` | along scan lines | along scan lines | `"footprints"` |
| CP id (placeholder, *agreed*) | `AIRS-3D-placeholder/0`, `AIRS-2D-placeholder/0` | `IASI-3D-placeholder/0` | `CrIS-2D-placeholder/0` |

Adding an instrument means one registry entry, one reader and one
`datasets.toml` entry. The only constraint on a reader is that it delivers a
rectangular cross x along grid. CrIS's reader lays each field of regard's 3
x 3 fields of view out as rows and columns (the index layout); as that
pattern rotates towards the swath edges, CrIS is regridded from the
footprints' own positions (`swath.regrid_footprints`, chosen by the
registry entry's `"regrid": "footprints"`) instead of along scan lines
(decided 2026-11-27).

## 6. Public interface

*Before 2026-12-04; the gridding options below moved to
`grid_nadir_sounders`, and `keep_native_geolocation` was dropped.*

```python
load_nadir_sounders(time_range, instrument, *,
    product="3d",
    time_handling="fuzzy",
    granules=None,
    lat_range=(-90, 90), lon_range=(-180, 180),
    original_grid=False,
    n_cross=None, n_along=None, dx_cross=None, dx_along=None,
    original_z=False, height_scale=None, height_range=(0, np.inf),
    interp_type="linear", extrapolate=False,
    keep_outliers=False,
    screen=None, fill_gaps=None, fill_max_scans=5,
    channels=None, satellite=None,
    day_night=False,
    keep_native_geolocation=False,
    additional_vars=(), file_source=False, file_path=None,
    sampled_from=None,
    date_warning=True, verbose=False,
) -> xarray.Dataset
```

Options shared with `load_limb_sounders` have the same names, meanings and
defaults (`time_handling`, `lat_range`, `lon_range`, `original_z`,
`height_scale`, `height_range`, `interp_type`, `extrapolate`,
`keep_outliers`, `additional_vars`, `file_source`, `file_path`,
`date_warning`, `verbose`).

| Option | Meaning | MATLAB |
|---|---|---|
| `time_range`, `time_handling` | Which data: whole granules whose mean time is in range (as limb selects whole profiles) | `DateNum`, `GranuleId` |
| `granules` | Explicit granules: a list of `(day, number)`; overrides `time_range` selection | `DateNum`, `GranuleId` |
| `product` | `"3d"` or `"2d"` | — (3-D only) |
| `lat_range`, `lon_range` | Keep rows of the swath that enter the box (whole rows, so the grid stays rectangular). Since 2026-12-04 on native pixels, before gridding | — |
| `original_grid` | *Removed 2026-12-04: the loader is always native.* Return the native geometry, no horizontal regridding | `LoadOnly` (also skips vertical) |
| `n_cross`, `n_along` / `dx_cross`, `dx_along` | *Moved to `grid_nadir_sounders`.* Regular grid: number of points, or spacing in km (spacing overrides number). The `dx_cross` axis is centred on the middle of the swath's cross-track range (not the reference pixel), with a point on it, for CrIS too (MATLAB: from the first scan's edge pixel; `docs/quirks.md` Q20) | `NXT`, `NAT`, `dXT`, `dAT` |
| `original_z`, `height_scale`, `height_range` | *`original_z` removed; `height_scale` moved to `grid_nadir_sounders`; `height_range` in both (the loader clips native levels, default the trusted range: AIRS and IASI 3-D 20-60 km, 2026-12-04).* Vertical grid; default: regular 3 km grid from the lowest native level, as MATLAB (its comment says "from the middle outwards", but the code starts at the bottom) | `VerticallyInterpolate`, `VerticalSpacing` |
| `interp_type`, `extrapolate` | *Moved to `grid_nadir_sounders` (horizontal only).* Horizontal and vertical interpolation | `Interpolant`, `Extrapolant` |
| `keep_outliers` | Do not set flagged points to NaN (flags are always returned) | — |
| `screen` | Statistical outlier screen; None: the instrument's default (IASI rolling, AIRS none) | MATLAB's pooled IASI screen is `"pooled"` |
| `fill_gaps`, `fill_max_scans` | *Moved to `grid_nadir_sounders` (2026-12-04); the loader no longer fills, so native IASI has NaN where the old output was `filled`; an unlimited run is `np.inf` there.* Fill NaN values along track before regridding, within segments: `"linear"`, `"nearest"` or `"none"`; None: the instrument's default (IASI `"linear"`, others `"none"`); runs of more than `fill_max_scans` (5; None: no limit) missing along-track rows are left (rows of the loaded array, not 8-s scans: IASI has 2 rows per scan, CrIS 3, AIRS 1). Filled values have the state `filled` only; counts in the variable's `comment`, the choice in the attribute `gap_fill`; a warning when more than 5 % of all the values loaded are filled (MATLAB's `IasiFracBad` is also over the whole call, but counts NaN values before filling). `"nearest"` with no limit matches MATLAB's IASI fill to rounding (1e-12 K) where the load is one segment (the three reference cases); MATLAB fills across the whole loaded array, this within segments of placeable scans | `fillmissing(..., 'nearest', 3)`, `IasiFracBad` |
| `channels` | 2-D products: which channels or channel groups, in that order (AIRS "4mu", "8mu", "15mu_low", "15mu_high"; CrIS also "10mu"); None: all | — |
| `satellite` | CrIS only: "SNPP" (None, the default) or "NOAA-20"; recorded in the attribute `satellite` | — |
| `day_night` | Add `day_retrieval` (solar zenith angle < 96 deg, the angle at which L. Hoffmann's retrieval switches between its day and night set-ups, as stated by the group) | `DayNightFlag` |
| `keep_native_geolocation` | *Removed 2026-12-04: the loader's output is the native geolocation.* Also return native latitude, longitude and time before regridding (for the sampler and CPs) | `KeepOldTime` (time only) |
| `additional_vars` | Extra file variables | — |
| `file_source` | Also return `source_file`, `source_row` per row and `original_files` | `Source` |
| `sampled_from` | The files are a model sampled as the instrument (e.g. SWANS, read with `file_path`); names the model: `data` "sampled", attribute `sampled_from`, values `derived` | — |
| `date_warning`, `verbose` | As `load_limb_sounders`: warn of missing granules or days, and of loads that return nothing; print progress | — |

Not ported: `InputStruct` (use `swath.regrid` on your own arrays instead),
`NoISCheck`, `Python`, `PreSmooth` and `NoDetrend`/`DetrendMethod`
(analysis functions, §7), `IasiFracBad`/`IasiRegionFracBad` (replaced by the
flags, their counts in the attributes, and the `fill_gaps` warning).

### Output

A Dataset in the **swath** format of `data_formats.md`, version 1 (version
2 since 2026-11-27: pressure and winds listed in `availability`):

- dimensions `(along_track, cross_track, level)`; 2-D products
  `(along_track, cross_track)` or `(along_track, cross_track, channel)`;
- `granule`, `granule_day` and `segment` as data variables along `along_track`,
  so any row can be traced to its granule, and data can be split by granule
  for collaborators;
- data in float32 (a whole day of AIRS on the default grid is about
  90 x 32 400 x 31 values: 0.36 GB per 3-D variable in float32). Long ranges
  are best loaded a day at a time; lazy loading (dask) can come later if
  needed.

**Segments:** the swath is regridded segment by segment. A gap between
successive rows of more than 180 s (AIRS, whose daily files store times as
float32) or 12 s (IASI and CrIS, 1.5 scans) ends a segment; rows between segments are not
interpolated across, and the output has no rows for the gap (each segment is
regridded on its own distance axis, and segments are joined along track).
This reproduces MATLAB's joined multi-granule swath where the granules are
contiguous.

## 7. Analysis functions (outside the loader)

*Built (2026-11-28)* as one function for every format, `analysis.detrend`
(`help(atmosgw.curate.analysis.detrend)`), not as the separate functions
planned below. For swaths it fits a 4th-order polynomial across track to
pixel numbers 1..N, as `airs_4dp_detrend`, and adds
`temperature_perturbation` and `temperature_background` (`Tp`, `BG`;
matching MATLAB, `docs/validation.md`). `PreSmooth` is a smoothing step
before it, box or Gaussian (`analysis.smooth_array`, our own code written from
`smoothn`'s documented behaviour). As both work in pixel index, the
spacing must be regular: since 2026-12-04 `detrend` requires gridded swaths
(the `gridding` attribute; native swaths have no distance coordinates) and
its option `require_regular` is removed. (Before: `require_regular=True`, the
default, checked `distance_cross` and `distance_along` of regridded swaths,
and nothing on the native grid.)

```python
from atmosgw.curate.analysis import detrend
out = detrend(swath)                                   # Tp, BG of airs_4dp_detrend
out = detrend(swath, steps=[("smooth", {"size": {"cross_track": 3, "along_track": 3}}),
                            "polynomial"])             # with PreSmooth [3, 3, 1]
```

`analysis.fill` is not implemented: gap filling became the loader's
`fill_gaps` option (2026-11-28; §6), at MATLAB's stage, after the screen and
before regridding, and `detrend`'s `fill_nan` for its outputs.

*Superseded:* the original plan, from 2026-11-25, kept for the record. None
of these functions exists; what was built instead: `analysis.detrend`
(`method="polynomial"`, or a step in `steps=[...]`) for the polynomial,
`analysis.smooth_array(kernel="box")` (also a `"smooth"` step of `detrend`)
for the boxcar, and the loader's `fill_gaps` and `detrend`'s `fill_nan` for
filling.

- `analysis.detrend.polynomial(ds, var="temperature", dim="cross_track",
  order=4)`: fits and removes a polynomial along one dimension for each line
  of the others; adds `temperature_perturbation` and
  `temperature_background`. Port of `airs_4dp_detrend` (MATLAB `Tp`, `BG`,
  Method 2; Method 1 gives the same result). Works for any dimension, so the
  same function serves 1-D, 2-D and 3-D data.
- `analysis.smooth.boxcar(ds, var, size={...})`: N-D boxcar with edge
  replication, our own implementation (the MATLAB uses `smoothn`, File
  Exchange 725, which is not ported). Its output is compared with MATLAB's
  `PreSmooth` results as a check.
- `analysis.fill.fill_missing(ds, var, dims=..., method="linear")`: fills NaN
  points from their neighbours, for spectral methods that cannot take gaps,
  and sets the `filled` state on every point it fills (`data_formats.md` §6).
  The loader never calls it: filling is a visible, separate step.

## 8. Geometry hooks

The swath format has optional variables for viewing geometry
(`satellite_latitude`, `satellite_longitude`, `satellite_altitude`,
`view_zenith_angle`, `view_azimuth_angle`, `scan_position`), each
`[cross, along]`. Readers fill those the files hold; the regridding
interpolates them like latitude and longitude. A variable the files do not
hold is not in the output, and the dataset's `availability` attribute says
why (`not_in_files` here), so it can never be mistaken for a bad or missing
value (`data_formats.md` §6). The group's AIRS files had `l1_sat_*`
removed to save space; re-fetching the raw files will let the AIRS reader
fill them.
`scan_position` (the native cross-track index) is always available and is
returned with `keep_native_geolocation` (option removed 2026-12-04).

## 9. Processing order

As MATLAB, so the step-by-step core can be compared with it:

1. check options; expand the time range; find granules;
2. read (reader): AIRS daily or granule files; IASI orbit files overlapping
   each pseudo-granule; time from seconds since 2000-01-01 (leap seconds
   ignored, as MATLAB: agreed, well below wave timescales); file fill values
   become NaN with the `missing` state; so do the undeclared fill values and
   bad times of the AIRS and IASI files (`obs._common.nadir_fill_to_nan`:
   -999, -9999, 0/0 positions, zero, stray and misdated times), whose
   positions and times are then `bad_geolocation`; scans with any such
   position or time are their own segments, not regridded;
3. IASI screen (`obs._screen`; default rolling 5 x IQR) and the 100-400 K range check, setting
   their states; flagged points become NaN. Then segments are found. *Moved
   to `grid_nadir_sounders` (2026-12-04), as steps 5 and 6:* with
   `fill_gaps` (IASI default `"linear"`, runs of up to 5 along-track rows),
   NaN values are filled along track within each segment, flagged `filled`
   (never values with `bad_geolocation`). (MATLAB refills every IASI NaN from
   the nearest along-track value, across the whole loaded array; Python's
   `fill_gaps="nearest", fill_max_scans=None` is identical where the load is
   one segment, as in the three reference cases compared with MATLAB in
   `tests/test_nadir_matlab.py`.)
4. missing heights: the AIRS fallback height grid, as MATLAB (flagged in a
   variable note);
5. *Moved to `grid_nadir_sounders`:* split into segments; regrid each
   horizontally (distance space, dateline unwrap) unless `original_grid`;
6. *Moved to `grid_nadir_sounders`:* vertical grid unless `original_z` (5 km
   native levels above 60 km are interpolated to 3 km, as MATLAB);
7. outliers to NaN unless `keep_outliers`; geographic selection;
8. day/night, file source, attributes; validate against the swath format.

## 10. Validation

- **MATLAB reference:** `test_prep_airs_3d.m` (corwin365/MatlabFunctions-Tests)
  and its reference outputs (`prep_airs_3d_reference.mat`, made from
  MatlabFunctions commit 059037e; the AIRS outputs are unchanged at f1a78c0,
  checked in MATLAB on 2026-11-25). The private layer `_load_nadir_arrays`
  is compared case by case, as the limb port. Where Python differs by design
  (continuous swath across gaps, float32 output), the comparison is on the
  matching cases (contiguous granules, float64 inside the core).
- **Known answers:** the MATLAB test's checks, ported (midnight crossing, day
  shift, dateline, longitude rotation, IASI bins and file starts, outlier
  screen on a synthetic file).
- **Format:** every output passes `data.validate(ds, "swath")`.
- Tolerances stated in each test, as `CONTRIBUTING.md` requires.

## 11. Checkpoints

0. This design and `data_formats.md` (the first pull request).
1. `data/` (format spec, flag registry, validator) and `swath.py`, solar
   zenith angle; known-answer tests. *New files only.*
2. AIRS 3-D reader and `load_nadir_sounders`, matching the MATLAB reference.
3. `analysis.detrend`, `analysis.smooth` (MATLAB `Tp`, `BG`): at first
   deferred (agreed 2026-11-25) until a general Detrender. *Done*
   (2026-11-28) as the general `analysis.detrend` (§7), outside the loader,
   which still returns temperatures only: `detrend(swath)` gives `Tp` and
   `BG`, matching MATLAB for the 11 AIRS and IASI reference cases.
4. IASI reader. *Done.* The outlier screen is swappable (`obs._screen`;
   `load_nadir_sounders(screen=...)`): IASI uses a rolling 10-min window,
   day and night separately, 5 x IQR (agreed 2026-11-25, from measurements);
   AIRS has none (its 3 x IQR flags were real variability); MATLAB's
   pooled screen is kept for comparison. Regridding defaults to 90 x 135 per
   granule, as MATLAB (native 60 x 90).
5. The 2-D path, `data.to_profiles`, docs. *Done*.
   2-D products work in the core (tested with a stand-in reader, and on
   L. Hoffmann's AIRS 2-D perturbation files in a throwaway reader). Those
   files (`airs_YYYY_DDD_GGG.nc`, 135 x 90 per granule; e.g. 2020 days
   20-60) hold
   brightness temperature in channel groups `bt_4mu`, `bt_8mu`,
   `bt_15mu_low`, `bt_15mu_high`, each with a perturbation (`_pt`) and a
   variance (`_var`): an AIRS 2-D reader must decide which to load, the
   channel wavenumbers, and how to label the file's own perturbations
   (already detrended by their producer).
   *AIRS 2-D reader done* (`obs/_nadir_airs2d.py`), with these choices
   (implemented): all four channel groups by default (`channels=` to choose);
   nominal wavenumbers 10^4 / wavelength (UNVERIFIED) and a `channel_name`
   label, as both 15 micron groups share one; the files' perturbations and
   variances returned as `brightness_temperature_perturbation` and
   `brightness_temperature_variance`, `origin` "derived" (NaN for 8.1 micron,
   which has none); files in `YYYY/DDD/` or `DDD/`; data folder `AIRS` `2d`
   in `datasets.toml`.
6. Move the shared helpers into `obs/_common.py` and use them in both loaders
   (limb outputs bit-identical). *Done* (2026-11-25): `obs/_common.py` holds the
   time rules, the load record and file choice, the shared option checks,
   the temperature range check and the load attributes; limb and nadir
   outputs identical on real data (32 cases).

## 12. Open items

- Start dates for the registry: AIRS 2002-08-30 is its first daily file
  (checked 2026-11-28); IASI's 2007-05-29 is the first day in the group's
  archive and CrIS's 2012-01-20 is SNPP CrIS first light (CIMSS/SSEC weekly
  report, 27 January 2012; checked 2026-12-05).
- **AIRS daily files store time as float32**: `l1_time` (seconds since 2000)
  comes in steps of 16 s in 2007 and 64 s in 2025, so times are up to 8-32 s
  off (checked 2025-10-08, granule 93: up to 32.0 s against the granule
  file). The swath is therefore split into segments only at gaps over 180 s.
  Like the temperature rounding, rebuilding the daily files would fix it.
- **AIRS daily files are rounded to whole kelvin.** `merge_airs_into_daily.sh`
  stores `ret_temp` with `short()` and no scale factor. Checked on one
  profile (2025-10-08, granule 93): granule file 279.215, 267.145, 248.637 K;
  daily file 279, 267, 249 K (rounded to nearest, so unbiased, but with
  about 0.29 K rms quantisation noise). The original granule files keep full
  precision. *Agreed:* keep the option of replacing the daily files with
  unrounded ones (about 0.01 K, e.g. int16 with `scale_factor` 0.01, or
  float32). The reader must not assume whole kelvin: `readers.read_netcdf`
  already applies `scale_factor` and `add_offset`, so either form reads the
  same way, and nothing downstream may depend on the 1 K steps. The
  characterisation package records the precision of the files in use.
- *Agreed:* applying the format spec to `load_limb_sounders` output
  (attributes, state flags and `availability`; values unchanged) is a separate
  change, after the
  limb work in progress is merged. *Done* (2026-11-25).

## 13. MATLAB -> Python names

`l1_lat` latitude, `l1_lon` longitude, `l1_time` time, `ret_temp`
temperature, `ret_z` altitude, `ret_press` (IASI) via `additional_vars`,
`Tp` temperature_perturbation, `BG` temperature_background (both added by
`analysis.detrend`, not the loader), `DayNightFlag`
day_retrieval, `Spacing` the `grid_spacing_km` attribute, `Source` /
`FilePath` original_files.
