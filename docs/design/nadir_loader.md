# Nadir loader: reader contract and processing order

The parts of the 2026-11-25 design of `load_nadir_sounders` that the code still
cites (the rest is in Git history). The current behaviour is in `docs/usage.md` and
the docstrings; where they differ from this page, they are right.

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
