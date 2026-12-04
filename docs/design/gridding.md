# Design: loaders return native data; gridders grid it

**Status:** design of 2026-12-04, agreed with the maintainer the same day
(decisions marked *agreed*; section 12 lists those settled at the design
checkpoint).

Companion documents: [`data_formats.md`](data_formats.md) (the formats),
[`nadir_loader.md`](nadir_loader.md) (the nadir loader as it is now).

## 1. Why

Today `load_limb_sounders` interpolates every profile to a height grid and
`load_nadir_sounders` regrids every swath to a regular distance grid. A model
sampled as an instrument (atmosgw-sample) should be sampled where the
instrument measured, then gridded exactly as the observations were, so that
any smoothing the gridding adds is common to both. That needs the gridding as
a separate, public step. It is also the more truthful description of the
pipeline: reading and gridding are different operations.

## 2. Decisions

- *agreed* (F1): **loaders never grid.** Every loader returns the data where
  they were measured. Breaking change; no compatibility switch.
- *agreed* (E3): **four public gridders**, named after their loaders:
  `grid_limb_sounders`, `grid_nadir_sounders`, `grid_time_height`,
  `grid_trajectories`.
- *agreed* (F2): a gridder takes `like=gridded` to grid a second dataset
  (e.g. a sampled model) with exactly the settings another was gridded with.
- *agreed* (G1): gap filling (`fill_gaps`, `fill_max_scans`) moves from the
  nadir loader into `grid_nadir_sounders`, where it can be turned off.
- *agreed* (G2): `grid_time_height`: regular time axis, linear in time inside
  sessions, rows sharing a time averaged; heights from the data (no fixed
  0.15 km).
- *agreed* (G3): `grid_trajectories`: one regular axis per flight (altitude
  for sondes, distance for aircraft; option to change), NaN outside the
  flight, no extrapolation.
- *agreed* (G4): `detrend` requires the `gridding` attribute; its
  `require_regular` option is removed.
- *agreed*: the code must stay clean (sections 4 and 9).

## 3. The pipeline

```
observations:  load_*  ->  native  ->  grid_*  ->  gridded  ->  detrend  ->  analyse_waves
model:         sample_model(native obs, field) -> native -> grid_*(..., like=gridded obs) -> ...
```

```python
obs   = load_limb_sounders(day, "HIRDLS")              # native levels
obs_g = grid_limb_sounders(obs)                        # 18-60 km every 0.5 km
model   = sample_model(obs, era5)                      # atmosgw-sample, native levels
model_g = grid_limb_sounders(model, like=obs_g)        # same grid, same settings
```

## 4. Layout (clean-code rules)

```
src/atmosgw/curate/
  obs/              loaders: read, select, check, flag. Native output only.
  grid/             NEW: one module per format, mirroring obs/
    __init__.py     grid_limb_sounders, grid_nadir_sounders,
                    grid_time_height, grid_trajectories
    limb.py         vertical interpolation of profiles, with data states
    nadir.py        gap fill, horizontal regridding, vertical grid
    time_height.py  rows averaged in regular time bins
    trajectory.py   one regular axis per flight
    _common.py      the gridding record, `like=`, the native-position check
  profiles.py       numerical building blocks (unchanged behaviour)
  swath.py          numerical building blocks (unchanged behaviour)
  analysis/         detrend requires `gridding`
```

Rules, checked before the work is handed over:

1. A loader contains no gridding code and no gridding option. The switches
   `original_z` and `original_grid` disappear, and with them every
   "grid or not" branch.
2. A gridder reads only its input Dataset and its own options: no file
   reading, no instrument readers, no loader settings passed through.
   Instrument facts it needs (nominal swath width, default gap fill) come
   from one table that the loader and gridder share, keyed by the
   Dataset's `instrument` attribute.
3. Shared logic lives once, in `grid/_common.py`, `profiles.py` or
   `swath.py`; no copy-paste between gridders.
4. Each gridder module is a thin public function plus a private array
   layer (`_grid_arrays`) that the MATLAB comparison tests call, as the
   loaders' `_load_*_arrays` are called now.
5. Measured before and after: lines per module, and a search that no
   gridding name (`interpolate_profiles`, `swath.regrid`, `height_scale`,
   ...) is left in `obs/`.

## 5. Which option goes where

**Limb.**

| Option | Now | After |
|---|---|---|
| `height_scale`, `interp_type`, `extrapolate` | loader | `grid_limb_sounders` |
| `original_z` | loader | removed (loaders are always native) |
| `height_range` | loader (clips the grid, or the data with `original_z`) | *agreed*: both. Loader: clips the native levels. Gridder: clips its grid. The gridder warns if its grid reaches heights the loader's `height_range` dropped (recorded in the input), since it cannot create data there |
| `dx` (distance to the previous profile, per level) | loader, on the grid | *agreed*: `grid_limb_sounders`, defined on grid levels |
| `lat_range`, `lon_range` | loader, on gridded positions | *agreed*: loader, on native positions (see 8.1) |
| `keep_outliers` | loader | loader; the gridder follows what the loader did (recorded in the Dataset) |
| everything else (`hindley_pws`, `saber_los`, `mls_height`, `instrument_qc`, `file_source`, ...) | loader | loader |

**Nadir.**

| Option | Now | After |
|---|---|---|
| `n_cross`, `n_along`, `dx_cross`, `dx_along`, `interp_type`, `extrapolate` | loader | `grid_nadir_sounders` |
| `height_scale` (3-D vertical grid; None = regular 3 km from the lowest level) | loader | `grid_nadir_sounders` |
| `fill_gaps`, `fill_max_scans` | loader | `grid_nadir_sounders` (G1; per-instrument default kept, `"none"` turns it off) |
| `original_grid`, `original_z` | loader | removed |
| `height_range` | loader | *agreed*: both, as limb (loader clips native levels, gridder its grid, with the same warning) |
| `dx`, `dy` (new) | none | *agreed*: `grid_nadir_sounders` option adding, per grid point, the great-circle distance to the previous row (`dx`, along track) and to the previous cross-track point (`dy`); `grid_trajectories` likewise adds `dx` along the flight |
| `lat_range`, `lon_range` | loader, on regridded rows | *agreed*: loader, on native rows (8.1) |
| `keep_native_geolocation` | loader | removed: native output IS the native geolocation |
| `screen`, `keep_outliers`, `day_night`, `channels`, `granules`, ... | loader | loader |

**Time-height and trajectories:** no option moves (they never gridded).

## 6. The gridding record and `like=`

Every gridder writes one attribute, `gridding` (JSON):

```json
{"gridder": "grid_limb_sounders", "version": 1,
 "settings": {"height_scale": [18.0, 18.5, ...], "interp_type": "linear", ...},
 "native": {"geolocation_sha256": "...", "shape": [5553, 55]}}
```

- `settings` holds every setting **resolved to its values**: the actual
  height grid, the actual cross-track axis and spacings of a swath (they
  are derived from the swath's geometry), the gap fill used.
- `native.geolocation_sha256` is a hash of the native latitude, longitude,
  time (and, for profiles, altitude) arrays the grid was built from.
- `grid_*(ds, like=gridded)` reuses `gridded`'s settings exactly (no other
  gridding option may be given with `like`), and refuses unless `ds` has the
  same native geolocation hash: the model must sit exactly where the
  observations were measured.
- `detrend` requires `gridding` (G4); `analyse_waves` already requires
  regular grids and gets clearer messages that name the gridders.

The old attributes `grid` ("native"/"regular") and `heights`
("interpolated"/"original"/"none") are replaced: native data have no
`gridding`; gridded data have it. `grid_spacing_km` and `spatial_dims` stay
(set by the gridder). *Agreed.*

## 7. What each gridder does

All four: take a native Dataset of their format (from the loader, or from
atmosgw-sample), refuse anything else (wrong format, already gridded), and
return a new Dataset of the same format with `gridding` set, the data
states carried through (7.5) and the input's other attributes kept.

### 7.1 `grid_limb_sounders`
Today's interpolation, moved unchanged in arithmetic: each profile in height
onto `height_scale` (default 18-60 km every 0.5 km), pressure in
log(pressure), longitudes unwrapped then wrapped, azimuths on the circle,
whole-number extras by nearest; pchip/spline/makima only where linear gives a
value (Q18); `extrapolate` marks `extrapolated`. Then the checks that belong
on the grid: `outside_requested_range` (outside the height scale) and
`outside_physical_range` on the interpolated temperatures, and `dx`.

### 7.2 `grid_nadir_sounders`
Today's steps 4-6, moved unchanged: gap fill along track within segments
(per-instrument default; `fill_gaps="none"` off), horizontal regridding
segment by segment on one cross-track axis (`swath.regrid`; CrIS
`swath.regrid_footprints`), then for 3-D the vertical grid. Segments and
the "can this scan be placed" test are computed from the native Dataset
(the loader already numbers segments on the native grid).

### 7.3 `grid_time_height` (new; preliminary)
1. Time: binned, not interpolated (*settled 2026-12-04*). Grid times
   t0 + k `time_step` from the first native time; each grid row is the
   average, level by level (NaN ignored), of every native row whose time
   lies in [t - step/2, t + step/2) (half-open), states ORed over the rows
   that contribute a value. Empty bins are NaN (`no_observation`), so
   nothing is bridged and no `max_gap` is needed. Rows with the same time
   stamp are simply rows in the same bin, and so are ALOMAR's pairs (two
   rows 0.5-25 s apart every 5 minutes, two concurrent streams starting at
   different heights and differing by 3-13 K; probably two beams,
   UNVERIFIED), which the earlier linear interpolation half lost (about
   60 % of values on 2007-07-02). Uncertainties are averaged as values;
   whole-number extras (flags, counts) take the value of the row nearest
   the bin centre, as the other gridders take them by nearest.
2. Default `time_step` from the data: the median step between
   acquisitions, rows less than a tenth of the upper quartile of the steps
   between distinct times apart being one acquisition (timed by its first
   row). ALOMAR: 300 s on 2007-06-04 and 2007-07-02, 299.5 s on 2007-01-23
   (15 acquisitions; the 7th and 8th of its 14 sorted steps are 299.5 s);
   regular unpaired data keep their own step. Rows are joined by the upper
   quartile, not the median, because in a series of pairs half the steps
   are within pairs, so the median of all steps can be one of those
   (2007-01-23: median 111 s, pairs up to 25 s apart). Acquisitions are
   spaced by the median (the maintainer's rule; review of 2026-12-04), not
   the most common exact step, which under timing jitter is biased low
   (300 s +- 2 s gave 296.7 s).
3. Heights: kept if the data's heights already lie on one regular lattice
   (ALOMAR: 0.15 km), taken from the data, not hard-coded; otherwise an
   error asking for `height_scale`.

### 7.4 `grid_trajectories` (new; preliminary)
Each flight onto its own regular axis: `axis="altitude"` (default for
sondes) or `"distance"` along the flight (default for aircraft) or
`"time"`; spacing `spacing`, default the median native step along that axis
over the dataset (*agreed*: responds to the data, as 7.3); linear, NaN
outside the flight, no extrapolation. Flights stay rows; the sample
dimension becomes the regular axis.

Aircraft keep the whole flight record, not just the climb (*settled
2026-12-04*; the maintainer's reference for using the full flight:
doi:10.1029/2020JD033445). On "distance" (cumulative path length) and
"time", every sample with a finite axis value is used; samples sharing an
axis value (a stationary aircraft, a repeated time stamp) are averaged,
states ORed, not dropped. "altitude" keeps its ascent-only rule (height
can only be an axis while it increases): it is the only axis that drops
part of a flight, and it is the radiosondes' default, not the aircraft's.
Positions marked `bad_geolocation` (or out of range) are not used by the
gridder (review of 2026-12-04); the loader sets them NaN, so the rule
guards sampled or hand-made inputs.

### 7.5 Data states across the split
The native Dataset carries each point's states in its `*_flag` variables.
A gridder decodes them into masks, spreads each through the same
interpolation as the values (a grid point gets every state of the inputs
that carry weight), as the loaders do now internally, and adds its own
(`extrapolated`, `filled`, grid-level range checks). Points the loader
removed as bad are already NaN unless `keep_outliers`, which the gridder
reads from the input's recorded options (with `like=`, from `like`'s
gridding record, `native.keep_outliers`: a sampled model's options are the
sampler's, and it must be masked exactly as the observations were).

## 8. Where results will not be bit-identical

The test harness (9.1) compares old `load_*` against new `load_*` +
`grid_*` on real data. Expected differences, each measured and reported:

1. **Box selection** (`lat_range`, `lon_range`) moves to native positions.
   Profiles or rows near the box edge may enter or leave. Default calls
   (whole globe) are unaffected.
2. **Longitude round-off**: files in 0-360 are wrapped to -180..180 in the
   native output before the gridder unwraps them again; a last-bit
   difference is possible. Tolerance 1e-9 degree.
3. **Time**: the limb loader rounds native times to the millisecond, so the
   gridder interpolates rounded times; a gridded time can differ by 1 ms
   (SABER 2007-01-01: 6-22 of about 121,000 points). Tolerance 1 ms.
4. **Native altitude at points removed as bad** is now kept (it is
   geolocation, and the gridder needs it so as not to interpolate across a
   removed point); the old `original_z` output had NaN there.
5. **Loader `height_range` default** is None (every native level kept, also
   below 0 km), so the gridder sees the levels the old interpolation used;
   the old `original_z` output clipped at 0 km.
6. **Native IASI is no longer gap-filled** (G1): the old native-grid output
   (`original_grid`) carried the IASI default fill; the loader's native output
   now has those points NaN with their own states (IASI 2007-11-06: 717,480
   values, every difference at a point the old output marked `filled`).
   Gridded outputs are identical.
7. **Nadir box and the grid**: the box now selects native rows before
   gridding, so the cross-track axis is the median over the boxed scans and
   each segment's along-track axis starts at its first boxed row; no gridded
   row coincides with an old one (AIRS 2007-01-01, `lat_range=(-30, 30)`: 11,496
   rows before, 11,459 after; `distance_cross` differs by 0.02-7.5 km, median
   3.6 km). The native rows selected are exactly those with a pixel in the box
   (checked against the unboxed native load).
8. **Nadir default vertical grid and the loader's `height_range`**: the
   default 3-D grid (`swath.regular_levels`, as MATLAB) runs every 3 km from
   the lowest level of the input. Before the split the loader's
   `height_range` clipped that grid, built from every native level; now it
   drops native levels, so the grid starts at the lowest level kept and can
   move. Synthetic levels 0.5 km and every 1.3 km to 19.7 km, then 20 km and
   every 2.7 km: loader `height_range=(20, 60)` gives 20, 23, 26, ... km;
   the gridder's `height_range=(20, 60)` gives the old 21.5, 24.5, ... km.
   AIRS's levels (every 3 km below 60 km) give the same grid both ways. A
   vertical range belongs on the gridder (documented in `grid/nadir.py` and
   `docs/usage.md`; no code change).

Everything else is required to be bit-identical, every instrument, every
option combination the old tests cover.

## 9. Tests

1. **Equivalence harness** (scratch, run once per change set): every limb
   instrument and AIRS 3-D, AIRS 2-D, IASI, CrIS, 1-2 real days each, default
   options and the option cases the old tests cover; old (main) against new
   (branch); report per instrument: identical, or the differences of 8.
2. **Existing tests** rewritten mechanically to `grid_*(load_*(...))`;
   tests of gridding options move to `tests/test_grid_*.py`; MATLAB
   comparison tests call `_load_*_arrays` then `grid/*._grid_arrays`.
3. **New tests**: `like=` (same settings reused; other options refused;
   different geolocation refused); native output has no `gridding`;
   `detrend` refuses native data with a message naming the gridder;
   `grid_time_height` (time bins, paired and repeated rows in one bin,
   default step, lattice from data, empty bins NaN); `grid_trajectories`
   (sondes, aircraft, shared axis values averaged).
4. One independent review of the whole change, including a structure
   check against section 4.

## 10. Documentation changes

The inventory found gridding described in 8 documents (about 450-550
lines of prose) and 27 test files (about 330 loader calls).

| Document | Change |
|---|---|
| `docs/usage.md` (888 lines) | Restructure: a "Load" section (native) and a new "Grid" section (the four gridders, their options, `like=`); every example becomes load-then-grid; `fill_gaps` subsection moves to Grid; detrend section loses `require_regular`; options table updated. About 180 lines. |
| `docs/design/nadir_loader.md` (419) | Becomes historical for the gridding parts: a status note at the top pointing here; its pipeline steps 4-6, option tables and signature block marked as moved. About 150 lines touched, mostly by moving. |
| `docs/design/data_formats.md` (538) | Native and gridded forms of each format; the `gridding` attribute replaces `grid` and `heights`; `filled`/`extrapolated` states now set by gridders. About 40 lines. |
| `docs/design/gridding.md` | This document, kept as the design record. |
| `README.md` (217) | Quick-start becomes load-then-grid; detrend line. About 15 lines. |
| `docs/validation.md` (979) | Past results stay; a new section for the equivalence harness (9.1); the few sentences stating current behaviour point to the gridders. About 40 lines. |
| `docs/quirks.md` | Q6, Q13, Q14, Q18, Q20: "where" cells point to `grid/`. |
| `docs/data_supply.md`, `CONTRIBUTING.md` | CrIS regridding sentence; module map gains `grid/`. A few lines. |
| `CHANGELOG.md` | Unreleased: one "Breaking" entry (loaders native; gridders; `require_regular` removed) and "Added" (four gridders). |
| docstrings | `detrend`, `convert.to_profiles`, `time_height`, the readers' comments that mention the loader's interpolation. |

## 11. atmosgw-sample (after the split)

`sample_model` takes native observations and returns the sampled model in
the same native format (same dimensions, positions and attributes, plus
`sampled_from`), so `grid_*(model, like=obs_g)` applies. Limb sampling
therefore moves from the 0.5 km grid to the native levels; the size of
that change is reported on HIRDLS, SABER and MLS. The MATLAB-matching
mode is unchanged.

## 12. Points settled at the checkpoint (2026-12-04)

1. `height_range` in both loader and gridder; the gridder warns when its
   grid reaches heights the loader dropped.
2. `dx` moves to `grid_limb_sounders`; nadir gains `dx` and `dy`,
   trajectories `dx` (section 5).
3. Box selection on native positions (8.1).
4. `grid` and `heights` attributes replaced by `gridding`.
5. `grid_trajectories` default spacing = median native step. (The
   `grid_time_height` `max_gap` default agreed here was dropped with
   binning, point 7.)
6. `convert.to_profiles` (swath to profiles) requires a gridded swath.

Settled 2026-12-04, after the checkpoint:

7. `grid_time_height` bins instead of interpolating (7.3): each grid row
   the average of the native rows in [t - step/2, t + step/2); default step
   from the data, with ALOMAR's pairs as one acquisition; `max_gap`
   removed.
8. `grid_trajectories`: aircraft keep the whole flight; on "distance" and
   "time", samples sharing an axis value are averaged, not dropped (7.4);
   "altitude" stays ascent-only.
