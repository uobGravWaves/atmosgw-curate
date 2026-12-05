# What has been checked

This record covers the checks made up to version 0.12.0 and is no longer
kept up to date; the tests are the current record.

What each part of the package was compared with, at which version, and what
was not covered. Tolerances, and the largest differences seen, are in the
tests' docstrings. The MATLAB runs used R2024b Update 6, on Linux.

The MATLAB comparisons use the loaders' private layer (`_load_limb_arrays`,
`_load_nadir_arrays`): MATLAB names, array layout and datenum times, before
conversion to the public Dataset. Since 2026-12-04 the loaders no longer
grid: the tests call the loader's private layer, then the gridder's
(`grid.limb._grid_arrays`, `grid.nadir._grid_arrays`), so the comparisons
still cover all the old loaders did. The MATLAB tests (`test_get_limbsounders.m`,
`test_prep_airs_3d.m`) are in corwin365/MatlabFunctions-Tests, a private
repository.

## `load_limb_sounders`

Against MATLAB [`get_limbsounders`][get_limbsounders]:

- **`tests/test_limb_matlab.py`** (run by `pytest` when the reference files
  and data are installed; skipped otherwise, as on GitHub): 37 reference cases,
  14 synthetic and 23 real data, every instrument. Real-data dates are
  2007-01-01 and 02 for most instruments, MIPAS 2007-01-02, SOFIE
  2007-06-01, ALOMAR 2007-01-23 and 2005-01-15 (to 120 km), and MLS
  2026-01-01 (v05-04 and v06-04 files on one day). The reference was made
  2026-11-25 from MultiInstrumentFunctions@52518fc and
  MatlabFunctions@3b84a6b, which include the MATLAB fixes for Q1-Q8. Result:
  bit-identical, apart from last-bit differences in HIRDLS positions, `dx`,
  ALOMAR times, and values computed through log and exp.
- **At the port** (2026-11-24, 0.1.0), against the 33 cases then
  available (MultiInstrumentFunctions@78eef78, MatlabFunctions@c943399): 11
  cases bit-identical in every field. The rest differed only in HIRDLS
  positions (up to 7.1e-14 degrees), distances derived from them, and
  pressure computed from height (up to 4.9e-16 relative).
- **Sweep** at 0.3.4 (2026-11-25;
  [`tests/matlab/sweep/README.md`](../tests/matlab/sweep/README.md)): 1,420
  real-data calls, every instrument and year with data, interpolated and
  `original_z`, and the planetary-wave files. 409 bit-identical, 807 within
  the tolerances, 204 explained last-bit rounding, none unexplained.
- Outputs have been compared with MATLAB's (SABER, HIRDLS; 2026-11-25).
  The code has not been reviewed line by line.
- `tests/test_limb_known.py`: the MATLAB test's known-answer checks, on
  synthetic files and real data.

Each deliberate change from MATLAB (Q1-Q8) was measured before and after;
the sizes are in [`quirks.md`](quirks.md).

### MLS heights (`mls_height`, Q23), checked 2026-12-01

Method: `docs/theory/relations.md` C-R4 and C-R5. Data: the 3,703 complete
ML2GPH days then installed (2004 day 215 to 2014; v06-01 on 3,701 days, v06-02
on 2), each with a temperature file of the same version.

- **Pairing and thickness, every one of those days**: equal profile counts,
  pressure levels and times; Status, Quality and Convergence equal on every
  row whose GPH geolocation is not fill; no failure. The thickness above
  100 hPa integrated from the temperatures agrees with the product's to at
  most 3.75 m on every day (median of the daily maxima 3.56 m; levels at
  0.002 hPa or more, points passing the screening; tolerance in the code
  10 m). At 0.001 and 0.00046 hPa the product's layers are thicker by a median
  14 and 51 m (2007-01-01; cause not identified), so those levels are not
  used by the check. The product's `GPH` and `L2gpValue` fields (and their
  precisions) are identical (3 days checked).
- **All-fill GPH rows**: 35 days (2004-2014) have rows whose GPH is all fill
  and whose geolocation is fill, 2,011 rows in all. On 27 days, 265 of those
  rows (6-11 a day) have temperatures, so they get hydrostatic heights; on
  the other 8 days (2013 day 346: 884 rows, 2014 day 121: 809, 2013 day 309:
  17, and 2005 day 211, 2008 day 246, 2010 day 194, 2013 day 133, 2014 day
  86: 2-10) the temperature file has none either (a gap in the data), and the
  rows are not counted as fallbacks.
- **"gph" altitude against the product converted independently**
  (`tests/test_mls_height.py`, bisection on the forward formula): 1e-8 km or
  better, 2007-01-01 and 2005-01-21, every point. The conversion agrees with
  the series of its source (C-R4 eq. (4), geoid height zero) to under 0.01 m up
  to 30 km (largest 0.006 m, latitudes -45 to 90); against the same series
  taken beyond the heights it is meant for, 0.05 m at 100 km at the equator
  and 0.3 m at 60 degrees.
- **"hydrostatic" and "gph" against each other**, 9 days between 2004-08-04 and
  2011-02-01 (30,019 profiles with both; screened points), "hydrostatic" minus
  "gph" height, km (the difference is the same at all levels, since the
  thickness agrees to metres; the values are those at 100 hPa; at the upper
  levels 30,380 profiles have both, the 361 more being those whose 100 hPa
  temperature fails the screening, with the same percentiles to 0.002 km;
  re-measured with the anchor linear in time and the integration through such
  profiles):

  | band | median | 5th-95th percentile | largest |
  |---|---|---|---|
  | all | 0.010 | -0.17 to +0.26 | 0.67 |
  | tropics (|lat| < 20) | 0.007 | -0.06 to +0.06 | 0.18 |
  | mid-latitudes (20-60) | -0.005 | -0.21 to +0.18 | 0.67 |
  | polar (>= 60) | 0.047 | -0.16 to +0.34 | 0.67 |

  The 100 hPa anchor table (from 2,390 days, 2004-2011, 8,091,262 profiles)
  has an error of rms 133 m (5th-95th percentile -203 to +234 m) as the
  loader uses it (linear in latitude, and in time between the mid-months, at
  the middle of the request day; with the month's value as a step: 138 m,
  -215 to +243 m), against 296 m (-520 to +568 m) for a table by latitude
  alone and 552 m (-538 to +1193 m) for one constant; with the table made
  from the odd years only, on the even years, 139 m (-198 to +271 m; as a
  step 144 m, -210 to +276 m): chosen by month and latitude for that reason.
  The interpolation in time removes the jump of up to about 500 m at a month
  boundary near the poles (501 m at most between two months' values; the
  largest remaining step is 0.7 m an hour, 16 m a day:
  `test_anchor_is_continuous_in_time`). Profiles whose 100 hPa
  temperature fails the screening (Quality 0.2-0.9: 1.2-1.7 % of a day's
  profiles; 35 to 59 of 2,431-3,495 on 5 days) are integrated anyway, every
  level code 4.
- **"gph" minus "pressure" height**, km, same days (median; 5th-95th
  percentile; largest):

  | level | all | tropics | polar |
  |---|---|---|---|
  | 100 hPa | 0.17; -1.35 to 0.49; 2.05 | 0.45; 0.38 to 0.50; 0.63 | -0.65; -1.68 to 0.26; 2.05 |
  | 10 hPa | -0.05; -3.22 to 0.74; 4.42 | -0.01; -0.31 to 0.11; 0.40 | -0.94; -4.01 to 0.90; 4.42 |
  | 1 hPa | -0.12; -5.18 to 1.75; 6.94 | -0.04; -0.62 to 0.28; 0.82 | -0.65; -6.07 to 1.98; 6.94 |
  | 0.1 hPa | -0.55; -5.02 to 2.21; 6.91 | -0.49; -0.89 to -0.14; 1.60 | -1.01; -6.11 to 2.51; 6.91 |
  | 0.01 hPa | -1.20; -3.81 to 0.54; 5.41 | -1.09; -1.60 to -0.47; 2.32 | -0.95; -4.33 to 0.90; 5.41 |
  | 0.0022 hPa | -1.61; -3.17 to -0.62; 4.55 | -1.18; -2.02 to -0.35; 2.77 | -2.04; -3.64 to -0.88; 4.55 |

- **Effect on the default 18-60 km grid**, the same 9 days: valid
  temperatures 2,582,300 with "pressure", 2,582,294 with "gph" (6 fewer, at
  18 km) and 2,582,300 with "hydrostatic" (the integration goes through
  failing temperatures and failing 100 hPa profiles). Temperature(gph) minus
  temperature(pressure) at fixed heights, from a sample of 34 days between
  2004-08-04 and 2019-06-02 (about two a year, all seasons, 10,002,609 values
  on the grid; one run): median, 5th-95th percentile, rms and largest, K:
  20 km -0.18; -1.2 to 1.1; 1.3; 14.9. 30 km 0.09; -1.1 to 8.1; 3.4; 32.7.
  40 km 0.04; -3.1 to 12.9; 5.4; 46.2. 50 km 0.10; -0.9 to 8.8; 3.9; 48.6.
  60 km -0.42; -7.2 to 8.3; 4.9; 43.2. Over all 85 grid heights the rms is
  4.3 K and the largest 68.5 K (2007-06-21, 44.5 km, 55 degrees S); the
  largest cases of the sample are 55-68 K at 43-54 km at 54-68 degrees S in
  southern winter (June-August: 2007-06-21, 2004-08-04, 2005-07-10,
  2008-07-10), where the product's heights differ from the
  standard-atmosphere ones by up to 6 km (polar rows of the table above), so
  a steep temperature gradient near the stratopause is moved. A sample, not
  the whole archive: other days may differ more.
- **"pressure" against the earlier code**: Python, 4 days (2007-01-01,
  2026-01-01, 2004-08-04, 2012-03-05), interpolated, `original_z`, and
  `original_z` with `instrument_qc=False` and `keep_outliers`: 156 arrays
  (values, flags, times, positions) bit-identical, so with
  `instrument_qc=False` "pressure" gives the same output as before in every
  case; only `multiple_matches` differs, which no longer lists the ML2GPH file
  as a second match. With `instrument_qc` on, "pressure" differs from the
  earlier code only at points whose `L2gpPrecision` is <= 0 and that pass
  every other rule, which are now kept as `a_priori_dominated` (713 of 60.9
  million points on 322 sampled days, every 25th between 2004 and 2019; none on
  these 4 days). MATLAB, 6 days, interpolated and `original_z`: 12 cases
  bit-identical, and the 37 cases of the main MATLAB reference unchanged (with
  `MLSHeight` 'pressure' for the four MLS cases).
- **Python against MATLAB** (`tests/test_limb_matlab.py::test_mls_height_against_matlab`,
  own reference file `get_limbsounders_reference_mls_height.mat`, 11 cases:
  2007-01-01 "gph" and "hydrostatic", interpolated and `original_z`; 2004-08-04
  with 10 all-fill rows; 2009-06-15 and 16; 2007-01-03 with no ML2GPH file; the
  four `MLS_gap_*` cases (see below); MATLAB
  R2024b Update 6, `instrument_qc` off in Python as MATLAB screens nothing):
  heights from the product, positions, times, source indices and `AltSource`
  bit-identical; hydrostatic heights agree to 1.7e-12 relative (8.5e-14 km: sums of logs; tolerance 1e-11), temperature on the height scale to 4.9e-16
  relative (tolerance 1e-14), pressure interpolated in log(pressure) to
  3.9e-15 (tolerance 1e-14, as the other cases). The `MLS_gap_*` cases ("gph"
  and "hydrostatic", interpolated and `original_z`) load copies of the
  2007-01-03 files, made at run time, in which six profiles have a temperature
  and/or a height set to the file's fill value inside the profile (real files
  have no such points): a missing temperature, a temperature without a height,
  both missing, several adjacent levels and both ends missing, and a profile
  with a height at one level only. Python and MATLAB agree: identical NaN
  patterns and `AltSource`, temperature and the product's heights
  bit-identical, hydrostatic heights to 5e-13 relative, pressure to 4e-15
  (largest seen 2026-12-01). In both, a missing temperature stays missing and is
  not bridged over on the height grid, a level with neither temperature nor
  height gets a placeholder height interpolated in ln(p) between the nearest
  known heights of the profile (none beyond the first and last), and a present
  temperature with no height becomes NaN (and, with the height missing at that
  level only, is bridged over on the grid).

0.5.1 is the last release that reproduces `get_limbsounders`. Later changes
made in Python only (Q9-Q11, ACE and GNSS; Q12, boxes; Q13 with
`original_z` (removed 2026-12-04), file longitudes below -180 made NaN) are applied to the
MATLAB output in `tests/test_limb_matlab.py` before the comparison, and MLS
and SOFIE run there with `instrument_qc` off (Q15, Q17), so the rest is
still checked against MATLAB; to reproduce a MATLAB-era result, install
commit `66630f6` (0.5.1).

## `load_nadir_sounders`

Against MATLAB [`prep_airs_3d`][prep_airs_3d]. IASI is run with
`screen="pooled"`, MATLAB's screen. MATLAB fills in every NaN from the
nearest point along track: screened points, and NaNs already in the files
(up to about 10 % of profiles on some days, e.g. 2007-05-31). Python fills
them only with `fill_gaps` (IASI default `"linear"`, runs of up to 5
along-track rows, i.e. 2.5 of IASI's 8-s scans; state `filled`), so IASI is
compared twice: with `fill_gaps="none"` wherever Python has a value, and
with `fill_gaps="nearest", fill_max_scans=None` everywhere (MATLAB's fill
where the load is one segment, as in the three cases: MATLAB fills across
the whole loaded array, Python within segments). Since 2026-12-04 the
options below are those of `grid_nadir_sounders` (and an unlimited run is
`fill_max_scans=np.inf`); the loader no longer fills.

- **`tests/test_nadir_matlab.py`** (run when the reference files and data are
  installed), reference made
  2026-11-25 from MatlabFunctions@059037e. AIRS 3-D, 8 cases on 2007-01-01:
  default, spacing, nearest, no vertical interpolation, day/night,
  load-only, the dateline and midnight. Load-only is bit-identical; the rest
  differ in the last bits. IASI 3-D, 3 cases on 2007-11-06 and 07: identical
  wherever Python has a value without filling, and with MATLAB's fill
  identical everywhere (largest difference 1.0e-12 K).
- **Sweep** at 0.4.1 (2026-11-25/26; MatlabFunctions@5112703): 878
  real-data calls. AIRS 3-D every year 2002-2025 (672 calls) and IASI 3-D
  every year 2007-2018 (206), each with default, load-only and midnight
  cases, plus dateline, day/night and spacing cases for AIRS. No
  unexplained differences. AIRS load-only bit-identical; regridded calls
  differ by at most 1.2e-10 degrees, 2.0e-12 K and 4.7e-10 days. 8 calls
  failed in both languages: 4 with no data, 4 on AIRS granules made
  entirely of fill values. The sweep's scripts and report are not in the
  repository.
- Not compared with MATLAB: the AIRS granule-file reader (every day with
  granule files also has a daily file, which both prefer), the default IASI
  screen, the `extrapolate`, `lat_range`/`lon_range`, `height_scale` and
  `n_cross`/`n_along` options, AIRS 2-D, the fill-value handling added
  after the sweep (MATLAB reads fill values as data), the default
  `fill_gaps="linear"` with its 5-row limit, and the centred `dx_cross`
  axis (Q20; the MATLAB comparison uses the private `_cross_axis="first_scan"`).

Gap filling (`fill_gaps`, 2026-11-28; `tests/test_nadir_gapfill.py`, known
answers on synthetic arrays and files). IASI 2007-11-06 granules 100-101:
198 of 291,600 native values filled (0.068 %; 171 had been removed as bad,
27 were missing in the files); the default cross-track polynomial detrend
then leaves 0.00 % of the perturbation NaN, against 6.13 % without the
fill. The IASI file search (2026-11-28) found the same files as before on
the 10 days tested. Timed on 2012-06-15 and on the archive's first day,
2007-05-29 (5 runs each): the chain about 0.02 s per load, the whole walk
(3,877 folders, 57,318 entries) about 0.5 s. The walk now runs only when a
requested day has no file; before, 2007-05-29 also walked the whole tree,
as its padding day before has no file.

The fill-value handling (`CHANGELOG.md`, 0.5.1) comes from a census of
every AIRS daily file (8,431 at the time) and IASI file (53,439) on
2026-11-26. Against
the previous Python version, on 994 real-data calls: 974 bit-identical, 9
that crashed now load, 11 differ only at bad data.

AIRS 2-D: tests on synthetic files in the files' layout
(`tests/test_nadir_airs2d.py`); loads of real files (2020-01-20, a processed
test copy of L. Hoffmann's files) gave valid swaths. L. Hoffmann's daily
files as published (2016-01-01 and 2019-01-01, downloaded to a scratch
folder on 2026-11-27 and deleted after the checks; not kept in the group's
archive):

- **Layout:** 32,400 x 90, 240 granules of 135 rows, the first row at
  00:05:31 (granule 1); no NaN or fill values. Hour and whole-day loads
  validate; every granule's rows pass the 3-minute time check; the
  previous day's granule 240 is recorded as not found (its file was not
  downloaded); availability as for the granule files (temperature,
  pressure and winds `not_measured`).
- **Against AIRS 3-D** (the same footprints: positions equal to 4e-6
  degrees): the files' perturbations equal the brightness temperature minus
  a 4th-order polynomial fitted across track to each row, to 1e-4 K
  (4.3 and both 15 micron groups). With the same fit removed from the 3-D
  temperature at each level, the 2-D perturbation correlates best with
  the 3-D perturbation at 42 km (15 micron high, r 0.40 and 0.41) and 45 km
  (4.3 micron, r 0.26 and 0.38), with a negative lobe at 30-33 km (r down
  to -0.47), as expected of a weighting function a few scale heights deep
  over a wave of about 20 km vertical wavelength (an interpretation, not
  checked). The 15 micron low perturbation does not correlate with the 3-D
  perturbation at any height from 15 to 60 km (|r| below 0.05); not
  investigated. Peak heights from the data, not from published weighting
  functions.

CrIS 2-D (new code, 2026-11-27; L. Hoffmann's daily files):

- **Tests:** `tests/test_nadir_cris.py`, on synthetic files laid out as the
  real ones, with each field of regard's 3 x 3 pattern rotated (up to 50
  degrees) and spread towards the edges. Footprint distances from the track
  are exact to 1e-6 km; a brightness temperature linear in position is
  reproduced by the regridding to 1e-3 K; fields linear in the true along-
  and cross-track distance come back equal to the grid's own distances to
  3 km out to the swath edges, with track points zigzagging across track
  as in the real files; a missing footprint leaves at most 6 grid points
  NaN (`missing`), with every other value unchanged; the native grid is the
  index layout, footprint by footprint. Also tested: netCDF's default fill
  (9.97e36) read as missing, and granule numbers following time in a file
  with a gap.
- **Independent review** (2026-11-27, of the first version): found the
  track heading zigzagging with the 3-row scan pattern (values at the swath
  edge up to 90 km from their place along track), the fill value 9.97e36
  read as data (SNPP 2016-01-17, NOAA-20 2019-01-13), granule numbers
  counted by rows in a file with a 4.6-hour gap (SNPP 2016-01-17), and
  7.5% NaN in the outermost regridded column. All fixed; the numbers below
  are after the fixes.
- **External review** (2026-11-28, of b6ba9fd), reproduced and fixed:
  - the triangles were built from the requested channels' values, so a field of regard missing in one channel was bridged
    when that channel was asked for alone (675 good-looking values in the
    synthetic case);
  - a short dropout (two missing scans) was bridged within one segment;
  - `interp_type="nearest"` took the triangle's largest-weight vertex,
    farther than the nearest footprint for 1,698 of 12,150 points (by up to
    16 km).

  Now fields of regard 1 and 30 are left out by a fixed rule, IASI and CrIS
  split at 12 s, and "nearest" is the nearest footprint; each has a test.
  Against the previous version, on real data: CrIS SNPP and NOAA-20
  (2019-01-01, 2019-01-13 with its fill values, 1-2 hours each), IASI
  (2007-11-07, 2010-07-01) and AIRS (2007-01-01) are bit-identical; with
  "nearest", 13% of values change (up to 94 K at cloud edges in the 8.1
  micron window); SNPP 2016-01-17, the one file with short gaps (12.3 and
  19 s between scans), is now split there, which moves that day's
  along-track grid slightly (brightness temperatures by up to 0.019 K, no
  value gained or lost). Apart from those gaps, the rows of every IASI
  (2007-11-07, 2010-07-01, 2014-03-15) and CrIS day measured step by
  exactly 0 or 8 s. The 12.3 s step is a timing irregularity, not a missing
  scan (16 s), so the 12 s rule splits a swath where none is missing; a
  threshold of about 14 s would bridge it and still split at 16 s and 19 s
  (not yet decided). Row times are the median of each row's pixels
  (one stray pixel time, up to 600 s off, cannot fake a gap); unchanged
  results on every case above. An independent review of the nadir changes
  and a quality review of the whole set found nothing else that changes
  values.
- **The layout's effect, on real data** (SNPP, 2019-01-01, granules
  100-109): each regridded value lies within a median 0.2 km of its grid
  point at the centre of the swath and 1.1 km in the outer 8 columns (95%:
  4.1 and 23 km), and 99.9% of points have values. The index layout through
  the scan-line regridding used for AIRS would give 7.8 and 48.7 km (95%:
  32 and 111 km), with 86.7% of points.
- **Against the footprints** (SNPP, 2019-01-01, the whole day): regridded
  values within 4 km and 1 min of a footprint differ from it by 0.11-0.17 K
  at the 95th percentile (15 micron high, by latitude band; neighbouring
  footprints differ by up to 1.03 K); none of 322,975 by more than 2 K. The
  day's mean brightness temperature is unchanged (250.90 against 250.94 K).
  The perturbation's standard deviation falls from 0.240 to 0.190 K. How
  much of that is footprint noise and how much signal is not established:
  a coherent wave loses amplitude too.
- **Wave response** (`tests/test_nadir_cris.py`, the synthetic geometry,
  a unit along-track wave, amplitude fitted on `distance_along`; following
  the external review): 100 km keeps 0.956 at the swath centre and 0.848 in
  the outer columns, 200 km 0.988 and 0.959, 400 km 0.997 and 0.990. One
  geometry and one wave orientation only: not a correction factor.
- **SNPP against NOAA-20** (2019-01-01; regridded values within 25 km and
  50 min of each other, 571,388 pairs): median difference +0.03 to +0.18 K
  (8.1 to 15 micron high), correlation 0.946 (8.1 and 10.4 micron, which
  see clouds) to 0.995 (15 micron high). 4.3 micron: 68 SNPP and 56
  NOAA-20 footprints are NaN in the files where the other groups have
  values.
- **Against AIRS 2-D** (the daily files above; AIRS points within 25 km
  and 30 min of a regridded CrIS value: about a million a day for SNPP,
  median gap 8 min; 210,000 for NOAA-20, 26 min): brightness temperatures
  correlate at 0.964-0.996, with AIRS minus CrIS medians of -1.2 K
  (4.3 micron), -1.1 K (8.1), +0.7 to +0.9 K (15 low) and -0.5 to -0.6 K
  (15 high), the channels being different averages (UNVERIFIED which).
  Perturbations correlate weakly (15 micron high 0.08-0.40, 4.3 micron
  0.14-0.63, 15 micron low near 0): the waves move in the minutes between
  the overpasses, and the footprints differ.
- **Against AIRS 3-D** (the same matching; 3-D perturbations as in the
  AIRS 2-D check): the correlation peaks at the same heights as for AIRS
  2-D (42-45 km for 15 micron high and 4.3 micron), at r 0.05-0.20.
- **Existing instruments unchanged:** 23 real-data outputs (every loader,
  `to_profiles`) bit-identical before and after, apart from the new
  `satellite` key in `options` (`null` for AIRS and IASI).
- **Not covered:** the 2022 MATLAB granules (not read); days other than
  those named; NOAA-20 on 2016-01-01 (no file).

The default IASI screen (rolling, 5 x IQR) was chosen from measurements on
four dates (`help(atmosgw.curate.obs._screen)`). A study at 0.3.6 found it
flags bad profiles (98-99 % whole profiles; T < 150 K; about 38 % exactly
100 K) and removed
no wave signal in the strongest Andes granule (2010-07-01 granule 132); a
pooled screen on a single granule removed wave crests (up to 13.5 % rms at
54 km). The study is not in the repository.

## `load_time_height`

New code, no MATLAB equivalent. `tests/test_time_height_alomar.py` compares
the public Dataset with that of `load_limb_sounders(..., "ALOMAR",
original_z=True)` on five date ranges: rows, temperature, states and
`T_ecmwf` identical; heights within 1e-9 km, times within 1 ms. The same
comparison was run once (2026-11-26) on 34 dates: a session from every
year 2003-2026, the first day of each of the 6 height grids, and an 8-day
session.

## SABER per-orbit files (`saber_files="orbit"`)

New code (2026-11-29), no MATLAB counterpart. `tests/test_limb_saber_orbit.py`:
synthetic orbit files (day split at midnight, time >= 24 h, newest version,
per-event extras, refused options, missing days), and, where the placeholder
files are present, 2007-01-01 (the orbit crossing midnight from 2006-12-31
and orbits 27430-27444) against the monthly files: 1,429 profiles in the same
order; latitude, longitude, time, altitude, pressure, temperature and states
identical (exact) for the default grid, with `dx`, with a `lat_range` and a
part of the day, and for the three `time_handling` modes; with
`original_z=True`, identical on every level the monthly files have, and 2,639
extra levels in 1,286 profiles (155-158 km) with no temperature.

## SABER line of sight and yaw mode (`saber_los=True`)

New code (2026-11-29), no MATLAB counterpart; `obs/_saber_los.py`. The method
(orbit-plane fit to the tangent points at the level nearest 35 km, within
+-900 s, never across gaps over 600 s) was validated in a scratch study
against the spacecraft positions (`sclatitude`, `sclongitude`) of 29 GATS
Level 2A orbit files (2007-01-01, -02, -03 and -12, including the yaw change
of 2007-01-12; 2015-06-30 to 07-02 and 09-22; 2020-01-15 and -16): 2,746
profiles, azimuth error 0.18 deg rms, 0.43 deg max (truth: spherical bearing
towards the sub-spacecraft point), viewing side right for all. A side-dependent
offset of about +-0.13 deg is unexplained and not corrected; the azimuth varies
along a profile (median 0.12, 95th percentile 1.6 deg between 20 and 60 km),
so the value is that at 35 km. A yaw change without a data gap is untested.

`tests/test_saber_los.py`: a synthetic circular orbit (625 km, 74 deg, 97 min,
Earth rotation, tangent points 26 deg to either side): azimuth within 0.05 deg
of the construction, side right, a 40 min gap with a side switch handled,
fewer than 8 profiles in a window give NaN and `yaw_mode` 0; the loader on
synthetic orbit files (a part of the day, a latitude box and interpolated
heights give the same values as the whole day). Real data, 2007-01-01
(south-viewing), 1,429 profiles, `saber_files` "monthly" and "orbit": against
the orbit files' spacecraft positions at the level nearest 35 km, 0.169 deg
rms and 0.320 deg max, none NaN, no 180-degree errors; `yaw_mode` -1 for all
and equal to the side found from the positions; with `lat_range=(-30, 40)` and
06:00-18:30 the values equal those of the whole-day load exactly.

## New readers: LIMS, ROMEX, Aeolus, sampled data, trajectories

These readers are new code (2026-11-27) with no MATLAB counterpart, so they
were checked against their own files and against other data, with the
package's own environment (the scripts are not in the repository).
The ERA5 used here is 1.5 degrees and 3-hourly, so its comparisons test
units, signs, time bases and gross errors, not accuracy.

- **Tests:** `tests/test_new_loaders.py`: synthetic files with known
  answers, and the LIMS User's Guide example where the file is present.
- **Existing instruments are unchanged.** Ten limb cases (SABER, HIRDLS,
  MLS, GNSS, ACE and MIPAS on 2007-01-01; SOFIE 2007-06-01; ALOMAR
  2017-01-10; SABER with `original_z` and file sources; HIRDLS planetary
  waves) and a SWANS AIRS day are bit-identical apart from `format_version`
  (profile) and the new `options` keys. (MIPAS returned no profiles.)
- **Two days together equal the two single days**, with nothing lost or
  doubled at midnight or at the start of a file: LIMS 1978-11-08/09 and
  1979-03-26/27; ROMEX 2022-10-14/15; Aeolus 2019-01-04/05 and, for Mie,
  01-07/08; DWDsondes 2020-01-07/08 and 2004-12-31/2005-01-01; IAGOS
  2019-03-18/19; FAAM 2025-07-10/11.
- **Censuses:**
  - LIMS, all 201 files (214 days): each of the 630,053 scans is returned
    once.
  - ROMEX, every day of 2022-09 to 11: 3,126,854 profiles, every file
    profile whose time lies in those months (3,126,862 have a time).
  - Aeolus, the 15th of each month 2020-02 to 2023-04: every load passes
    `validate` (2022-10 and 11 are empty, a gap in the data, with a
    warning).
  - DWD: all 409 product files are in reference-time order, as the
    reader's bisection assumes.
- **Saving:** `to_netcdf`/`load_netcdf` round trips are identical unpacked,
  and within the packing resolution packed.
- **Heights**, by the hypsometric equation: LIMS `zt_std` and ROMEX
  `altitude` are geometric; LIMS `geo_heights` (to 0.04%) and DWD heights
  (to 0.06%) are geopotential.
- **ROMEX against the merged GNSS files** (2022-10-15; occultations matched
  within 1 min and about 1 degree; the 8 missions with over 100 matches):
  median difference at 18-40 km -0.26 to +0.08 K, median |difference|
  0.3-0.9 K.
- **SWANS:** the 5,552 sampled HIRDLS profiles of 2020-01-20 have the times
  of day of the real 2007-01-20 profiles, and positions within 0.06
  degrees of latitude and 0.14 of longitude (95%).
- **Against ERA5**, sampled linearly in time, bilinearly in position and
  linearly in log pressure (in height for Aeolus):
  - Aeolus HLOS (2019-01-07, 2020-07-01, 2022-06-01; both channels; 2-20
    km): with -u sin(az) - v cos(az), correlation 0.81-0.98 and slope
    0.99-1.02; with the other sign, correlation -0.81 to -0.98.
  - DWD sondes (2020-01-07, 01-08, 04-15, 07-15 and 2004-01-01):
    temperature within 0.2 K in the mean, wind slope 1.00-1.05. With the
    times shifted by 30 to 120 min either way (2020 days), the wind RMS is
    smallest, or within 0.01 m/s of the smallest, with no shift, and larger
    for every whole-hour shift. The times are therefore UTC, an offset of
    less than an hour being implausible.
  - ROMEX (2022-10-15; each mission, 10-50 km): mean difference -1.0 to
    +0.5 K, slope 0.97-1.07. COSMIC-2 heights, taken as geometric, match
    ERA5's within 30-70 m.
  - IAGOS (1998-02-27, 2010-12-04, 2019-03-18, 2023-11-15; above 400 hPa):
    0.4-0.7 K warmer than ERA5 (2023: -0.1 K), wind slope 1.01-1.03.
  - FAAM (2025-07-09, 07-15, 07-20): 0.2-0.65 K warmer; u slope 1.04-1.4
    and v correlation 0.45-0.93 (weak winds against a 1.5-degree grid).
- **Not covered:** the Aeolus profile rebuilding against the L2B product's
  own profiles (not held; the Aeolus `.mat` files do not match observation
  by observation); LIMS against independent data; other dates.
- **Code reviews.** Two independent reviews found sonde flights doubled by
  older copies in `sondes/1995/`, LIMS profiles lost where a file starts
  before its day, duplicate Aeolus observations, IAGOS flights losing their
  temperature when every package value is flagged, FAAM extras at 20 or 64
  Hz misplaced at full rate, and spurious IAGOS duplicate warnings. All
  were fixed, with tests.
- **Found in the data, and not screened:** ROMEX profiles above 330 K and
  IAGOS samples of exactly 173.16 K (`docs/data_supply.md`).
- **After these checks** (2026-11-27) the formats (profile 3, swath 2), the choice
  between copies of a file (Q19, IAGOS, FAAM), the screening comments and
  `files_without_data` changed. Twenty-three real-data outputs (every
  loader, `to_profiles` and the new readers) were compared old against new:
  every variable is bit-identical, and only `format_version`,
  `availability` (including DWD and IAGOS `upward_wind`, now
  `not_measured`) and the new comments differ. The ERA5 comparison, rerun,
  is unchanged.

## `analysis.detrend` and radiosondes as profiles

`analysis.detrend` against the group's MATLAB, in
`tests/test_detrend_matlab.py` (run when the reference files are
installed):

- **References:** `detrend_sgolay_ref.mat`, made by
  `tests/matlab/make_detrend_reference.m` from
  uobGravWaves/MultiInstrumentFunctions@e613ffe and
  corwin365/MatlabFunctions@670f33c (remade 2026-12-01): `func_filter_sgolay` on HIRDLS and
  SABER 2007-01-01 (five length and order cases, SABER also on its own
  descending, irregular heights), `func_filter_hindley23` (with and without
  `H23_OutRem`) and `smoothn` (box and Gaussian, with and without a NaN).
  The polynomial is compared with `Tp` and `BG` in
  `prep_airs_3d_reference.mat` (the nadir reference above): all 11 AIRS and
  IASI cases with `Tp`, including `PreSmooth` [3, 3, 1] as a smoothing step
  followed by the polynomial.
- **Arrays** (float64; tolerance 1e-10 K): Savitzky-Golay within
  4.6e-13 K, polynomial within 6.9e-13 K, smoothing within 1.8e-13 K,
  Hindley23 identical; NaN patterns identical. The polynomial is fitted by
  QR with column pivoting, as MATLAB's backslash: its design matrix (pixel
  number to the 4th power) has a condition number of 1e8-1e9, and NumPy's
  SVD-based least squares differed from MATLAB by up to 2.4e-7 K.
- **Datasets** (outputs float32): profiles within 3.1e-5 K (one float32
  spacing at 256-512 K), swaths within 1e-4 K (their float32 inputs'
  rounding carried through the fit, plus the output's; largest seen
  2.9e-5 K).
- **Deliberate difference:** the Hindley23 background is NaN where every
  mode is NaN (MATLAB: 0); no such point in the reference.
- **Known answers** (`tests/test_detrend.py`, synthetic): a polynomial of
  degree up to the order is its own background, a quadratic with gaps,
  `skip_nan`, chains, `find_tropopause_kink` (piecewise-linear profiles
  with known tropopause kink heights and strengths, weak, missing and
  out-of-range ones, fine noisy profiles) and the tropopause kink mask, the
  formats and the flags.
- **Not compared with MATLAB** (new code): `skip_nan`, the tropopause kink
  mask and `find_tropopause_kink`, chains other than smoothing then the
  polynomial, and radiosonde and time-height data.

The figures below were computed with Python 3.12.4 and default options,
unless stated.

`require_regular` (2026-11-28): default outputs are bit-identical to the
previous version for HIRDLS and SABER 2007-01-01 (default grid,
Savitzky-Golay), AIRS 2007-01-01 granules 239-240 (polynomial; smoothing
then polynomial; native grid), ALOMAR 2007-01-23 and January 2007, and the
DWD radiosondes of 2010-01-15 through `to_profiles`. HIRDLS on its original
heights (spacing spread 11 %) is refused; with `require_regular=False` it
matches the previous result bit for bit. Since 2026-12-04 the option is
removed: `detrend` requires the `gridding` attribute and refuses native
data, naming the gridder.

`fill_nan` (2026-11-28, new code). Known answers in `tests/test_detrend.py`
(linear and zero, ends not filled, the run limit, no fill across a
segment change, `bad_geolocation` left, the tropopause kink mask bridged,
flags, `validate`). Real data: with the default `fill_nan=None`,
perturbation, background and their flags are bit-identical to the previous
version for HIRDLS and SABER 2007-01-01 (default grid), AIRS 2007-01-01
granules 239-240, IASI 2007-11-06 granules 100-101, ALOMAR January 2007
and the DWD radiosondes of 2010-01-15 through `to_profiles`. With
`"linear"` and with `"zero"` (default `fill_dim`, no run limit), every
output passes `validate`, no NaN is left between a row's first and last
value, no NaN has `filled`, and values not filled are bit-identical to the
default:

| Case | Values filled (% of those present after) | NaN left at the ends |
|---|---|---|
| HIRDLS, default 18-60 km grid | 855 (0.18 %) | 512, in 61 profiles (tropopause kinks near the bottom) |
| SABER, default grid | 225 (0.19 %) | 352, in 43 profiles |
| HIRDLS, 5-60 km grid every 0.5 km | 42,705 (6.93 %) | - |
| DWD radiosondes | 1,442 (15.4 %) | - |
| AIRS, IASI (along track), ALOMAR | 0 (no interior NaN) | - |

`detrend` outputs that are NaN no longer keep an input's `filled` (from the
IASI gap fill, with or without `fill_nan`): on IASI 2010-08-12 and
2017-12-28 (one granule group each) 1,829 and 2,976 NaN values of the
default perturbation and background had kept it; now 0, with values
bit-identical and HIRDLS 2007-01-01 unchanged in values and flags.

`"zero"` against MATLAB (R2024b): `gwanalyse_limb.m` lines 400-401 applied
to the Python default perturbation of HIRDLS and SABER give 0 at the 855
and 225 interior points, as Python, and also 0 at the 512 and 352 end
points that Python leaves NaN; the other values are unchanged in both.

`fill_ends` (2026-11-28, new code). Known answers in `tests/test_detrend.py`
(linear and zero, the background untouched at the ends, a row with no
value left, the run limit at an end, segment ends on a swath,
`bad_geolocation`, flags, `validate`, `fill_ends=False` identical). Real
data: with `fill_ends` not given, the outputs of `fill_nan=None`,
`"linear"` and `"zero"` (values, flags and attributes) are bit-identical to
the previous version for HIRDLS and SABER 2007-01-01 (default grid), IASI
2007-11-06 granules 100-101 and the DWD radiosondes of 2010-01-15 through
`to_profiles`. With `fill_ends=True` (default `fill_dim`, no run limit),
for both methods: every output passes `validate`; no profile (or segment
row) with a value keeps a NaN, and none had no value at all; no NaN has
`filled`; the end values are exactly 0; elsewhere the perturbation, and
the whole background (NaN at every end), are bit-identical to
`fill_ends=False`:

| Case | Interior values filled | End values set to 0 |
|---|---|---|
| HIRDLS, default 18-60 km grid | 855 | 512 |
| SABER, default grid | 225 | 352 |
| HIRDLS, 5-60 km grid every 0.5 km | 42,705 | 54 |
| DWD radiosondes | 1,442 | 2,975 |
| IASI (along track) | 0 | 0 |

Against MATLAB (R2024b): `gwanalyse_limb.m` lines 400-401 applied to the
Python default perturbation equal the `fill_nan="zero", fill_ends=True`
perturbation exactly at all 472,005 (HIRDLS) and 120,020 (SABER) points,
0 mismatches. Neither day has a profile without a value (where MATLAB
would give 0 and Python NaN); that case is checked by a known-answer test.

`to_profiles` for radiosondes (new code): `tests/test_convert_trajectory.py`
against known answers (linear and exponential profiles, burst, wiggles,
gaps, the dateline, the grid options).

- **DWD radiosondes, 2010-01-15:** 18 ascents from 9 stations converted on
  the 0.05 km grid, 0-34.15 km; the profiles pass `validate`. `detrend`
  used Savitzky-Golay with 5 km (a frame of 101 levels, 5.05 km), found a
  tropopause kink in all 18 ascents (9.8-11.4 km, median 10.3 km), and the
  mask removed 1,442 values (15.4 % of those computed).
- **HIRDLS and SABER, 2007-01-01, default 18-60 km grid** (5,553 and 1,412
  profiles): the outputs pass `validate`; frame 37 levels (18.5 km);
  perturbation + background equals the temperature to 1.6e-5 K (float32
  output). HIRDLS: a tropopause kink in 156 profiles (19.5-22.0 km); 1,367
  values masked (0.3 % of those computed). SABER: 68 tropopause kinks, 577
  values masked (0.5 %). A lapse-rate tropopause finder was tried first
  and rejected. On this grid the lowest level whose lapse rate to the next
  level is 2 K/km or less lies at 18.5-22 km in 352 of the 5,553 HIRDLS
  profiles, 321 of them north of 50 N, in the winter polar stratosphere,
  where the temperature falls with height; at the grid's lowest level,
  18 km, in most of the rest.
- **HIRDLS, 2007-01-01, on a 5-60 km grid** (`height_scale`): a tropopause
  kink in 4,751 of the 5,553 profiles, median height 17.0 km at 0-30
  degrees latitude, 11.0 km at 30-60 and 9.0 km at 60-90; 42,759 values
  masked (6.9 % of those computed). The RMS perturbation at 10-20 km is
  2.59 K with the mask and 3.11 K without (5-10 km: 4.19 and 4.22 K;
  20-30 km: 1.78 K both).
- **Why 3 K/km and 2 km** (the same 5-60 km grid, every 0.5 km, no mask;
  sizes are medians of |perturbation| of the 18 km Savitzky-Golay filter,
  at the levels at the given distance above and below each profile's
  tropopause kink, by its strength): 1.14 K away from any tropopause kink
  (levels more than 8 km from it, and every level of profiles without
  one; the median over all levels farther than d from it is 1.13-1.14 K
  for any threshold d from 7 to 12 km). At a tropopause kink
  of strength below 3 K/km (the strongest gradient reversal of any
  strength, where `find_tropopause_kink` finds none) it is 1.05 K (no
  spike); 3-5 K/km, 3.27 K; 5-8 K/km, 5.84 K; 8-12 K/km, 8.51 K. At 2 km
  from the tropopause kink it is 1.37, 1.64 and 2.66 K for those three
  classes. A second lobe, at 5 km from it (1.53, 2.28 and 3.87 K; larger
  below the tropopause kink than above), is outside the default mask.
- **Hindley23 files, HIRDLS, 2007-01-01:** the perturbation is the stored
  residual exactly and the background the sum of the stored modes; the
  chain with Savitzky-Golay after it passes `validate`.
- **AIRS 3-D, granule 53 of 2007-01-01, and IASI, granule 100 of
  2007-11-06:** outputs pass `validate`. Through the private layer with
  the MATLAB cross-track axis, the AIRS perturbation matches MATLAB's `Tp`
  to 9e-13 K; the public loader's axis differs (Q14), so its values are
  not MATLAB's. IASI: with the default gap filling, the temperature and the
  perturbation are present at every point; with `fill_gaps="none"` the
  perturbation is present at 89.7 % of points by default and at 99.6 % with
  `skip_nan=True`, which is every point that has a temperature.
- **CrIS 2-D, 2016-01-17 00-01 UTC:** `detrend` refuses to replace the
  producer's perturbation unless `overwrite=True`; with it, the output
  passes `validate`, and correlates with the producer's perturbation at
  0.83-0.89 in the three channels that have one (the producer's method
  was not compared step by step).
- **ALOMAR, 2007-01-01 to 2007-02-28** (`load_time_height`: 2,429 rows,
  0.15 km levels): frame 121 levels (18.15 km); temperature is present at
  31.9 % of points, the perturbation at 20.6 % by default and 31.4 % with
  `skip_nan=True` (31.8 % without the tropopause kink mask); where the
  default has a value the two are identical (0 of 382,476 differ). A
  tropopause kink in 319 profiles, at 18.5-22 km, near the bottom of the
  lidar's range. By default the filter gives no values there anyway, so
  none are masked; with `skip_nan=True` the mask removes 8,245.

The runs above used the 0.7.0 default, with the tropopause kink mask on.
**Mask off by default (2026-11-30).** A study of the finding rule showed
that it also fires on gravity waves (about 1.5-3 K for vertical
wavelengths of 3-8 km where the background gradient is small); on the
18-60 km grid none of the HIRDLS kinks (2007-01-01 and 2007-07-01) and 17
of the 69 SABER kinks (2007-01-01) were within 1.5 km of the lapse-rate
tropopause. The mask is now off unless asked for (`mask_tropopause_kink=True`)
or given heights (`tropopause_kink_km`). Checks, HIRDLS and SABER
2007-01-01, default grid and 5-60 km grid: `mask_tropopause_kink=True`
gives the previous default output bit for bit (every variable and
attribute); the new default gives the previous `mask_tropopause_kink=False`
output bit for bit; against the previous default only the masked values
change (HIRDLS 1,367 values in 156 profiles on 18-60 km and 42,759 in
4,751 on 5-60 km; SABER 585 in 69 and 111 in 50). The new warning for
data reaching below 15 km fires on the 5-60 km grids (HIRDLS from 5 km,
SABER from 11 km) and not on the default grid.

## `analysis.waves` (new and preliminary)

`options="legacy"` against `gwanalyse_limb_reference.mat` (MATLAB R2024b
Update 6, 2026-11-29; pinned by SHA-256 in `tests/test_waves_matlab.py`; the
file does not record the MATLAB commit, so the `gwanalyse_limb.m` used is taken to
be `MultiInstrumentFunctions` 52518fc; accepted by C. Wright, 2026-12-05). The reference's own
real inputs (HIRDLS 462 and SABER 357 profiles x 85 levels, 2007-01-01) go
through `detrend` (`fill_nan="zero", fill_ends=True`, no tropopause kink mask)
and `analyse_waves`, so the whole chain from raw profiles is compared; five
cases (Analysis 1, Analysis 2 on HIRDLS and SABER, `NoDistDiscard`, and
non-default `MinLz`, `MaxLz`, `STc`, `SGLength`, `SGOrder`, `MaxdX`,
`MindPhi`). FailReason rebuilt from `wave_flag` matches at every point
(0 differences in 39,270 (Analysis 1) and about 30,000 to 39,000 (pairs)
points per case). Where MATLAB has a value (up to 39,270 points per case):
amplitude (`amplitude_boosted` for Analysis 1, `amplitude_covarying` for the pairs)
within 1.2e-6 relative, `Lz` 5.4e-8, `Lh` 4.7e-6 (single-precision
rounding; the largest are near `MindPhi`), pair midpoints 3e-14 degrees. The
sign of the phase difference is not in the reference (MATLAB keeps `Lh`
unsigned). Not covered: `Hindley23` and `PWgrid` filters (not in this
module), or descending or irregular heights (refused here).

`n_waves` (`NPeaks` 2), `taper` (`PadandTaper`) and `full_spectrum`
(`FullST`), added 2026-12-04, against the same reference: HIRDLS Analysis 1
and 2 with NPeaks 2, SABER pairs with PadandTaper, the first 40 HIRDLS
profiles with FullST, and the reference's synthetic cases (two waves of 4 and
9 km, Analysis 1 and 2; FullST; PadandTaper), rebuilt here as
`test_gwanalyse_limb.m` makes them. FailReason matches at every point (8
cases, up to 78,540 points; a pair wave MATLAB leaves at FailReason 0 with no
peak is `no_peak` here). Where MATLAB has a value: amplitude within 1.5e-6
relative, `Lz` 5.8e-8, `Lh` 6.0e-6; the spectrum within 3.5e-7 of each
profile's largest value (MATLAB's FullST is not conjugated, as ndst's), its
wavenumbers 6.9e-16. Not compared with MATLAB (no reference case):
`limb_1d` with `taper`, and `taper` with `n_waves` above 1. With the options
off the output data are identical to before: every case above and the clean
set on HIRDLS and SABER, compared with the previous code by a one-off script
on 2026-12-04 (not a permanent test).

Known answers (`tests/test_waves.py`): a plane wave on an exact scale gives
that scale's wavenumber to float32 rounding and 99.4-100 % of its amplitude
(boosted: up to 102 %); the phase of a positive-wavenumber wave increases
with height; a Gaussian packet peaks within 1 km of its centre; a pair with
a phase shift of +0.8 or -0.8 rad gives the horizontal wavenumber and its
sign (within 3e-3 rad); noise gives 4.8 % of phase differences flagged too
small (5 % expected for uniform phase); irregular and descending levels
are refused; pairs beyond 300 km or 900 s, missing or filled input, and
small phase differences are flagged and keep their values.

Known answers for the two amplitudes (`tests/test_waves.py`, synthetic; the
limits are stated beside each test). A plane wave filling the domain: the unboosted
amplitude is 0.994-1.000 and the boosted 0.994-1.021 of the true one in `limb_1d`
(`limb_pairs`, unboosted only: 0.994-1.000 for both profiles, covarying 0.995-1.000); in the clean swath
presets the unboosted one is 1.0000004 (3-D) or 1.00005 (2D+1, 2-D) and the boosted
1 +- 2e-7. A compact packet (Gaussian envelope, FWHM 1.5 cycles): the unboosted
amplitude reads 0.55 (`limb_1d`), 0.53 (`swath_3d`) and 0.66 (`swath_2dp1`,
`swath_2d`) of the true peak amplitude, the boosted 0.72, 0.69 and 0.78, so neither
reaches it and the unboosted one is the lower bound. Noise only (fixed seed): boosted
over unboosted has median 1.4 (`limb_1d`), 2.4 (`swath_3d`), 1.5
(`swath_2dp1`, `swath_2d`), and exceeds 1 at 86-98 % of the points, which is why a
detection must use `amplitude_voice`. The same wave alone and with a second strong
wave elsewhere in the array: in `limb_1d` the unboosted amplitude at the wave changes
by at most 1.2e-3 (relative) and the boosted one by up to 0.12; in `swath_3d` (same
horizontal wavenumbers) 2.1e-3 and, in the median, 0.045. (In `swath_2d` and
`swath_2dp1` the second wave changes the Fourier scales chosen, so the voice itself
changes; not tested.) `boost=False` leaves `amplitude_voice`, wavenumbers and flags
bit for bit as with boosting (the `legacy` set's phase within 5e-7 rad).

Real data, 2007-01-01 (`load_limb_sounders` -> `detrend(fill_nan="zero",
fill_ends=True)` -> `analyse_waves`; point counts are pair or profile x 85
levels; rerun 2026-12-01 with the current defaults, the tropopause kink mask
off):

| | HIRDLS (5,553 profiles) | SABER (1,429 profiles) |
|---|---|---|
| `limb_1d`, no flags | 100.0 % (no missing input) | 100.0 % (none) |
| `limb_pairs`, no flags | 65.7 % (small phase 34.3 %) | 31.1 % (too far 57.9 %, too few levels 57.4 %, small phase 18.0 %) |
| median pair separation | 101 km | 474 km |
| median `Lz` (unflagged) | 8.9 km | 8.9 km |
| median `Lh` (unflagged pairs) | 1,444 km | 2,160 km |
| median `amplitude_voice` / `amplitude_boosted`, `limb_1d` (unflagged) | 1.38 / 1.82 K | 1.40 / 1.79 K |
| boosted / voice, `limb_1d`: median (5-95 %) | 1.37 (0.77-1.94) | 1.31 (0.75-1.83) |
| the same in the quietest / strongest tenth of the points (by voice amplitude), median | 1.45 / 1.35 | 1.35 / 1.29 |
| median `amplitude_voice` of `limb_pairs`, first profile (unflagged; there is no boosted pair amplitude) | 1.18 K | 1.26 K |

With the mask on (`mask_tropopause_kink=True`, the 0.7.0 default; reproduced
in the same run) the `limb_1d` unflagged shares were 99.7 % (HIRDLS,
0.29 % missing input) and 99.5 % (SABER, 0.48 %), `limb_pairs` 65.8 % and
30.9 %, median `Lh` 1,442 and 2,158 km, and `limb_1d` amplitudes 1.37 / 1.82
and 1.39 / 1.79 K; the other rows are unchanged.

The clean defaults and the `legacy` set choose the same voice at 99.97 % or more of
points on both days (wavenumber identical to 1e-6; rechecked 2026-12-01, where
an earlier version of this note said every point): otherwise they differ only
in the options of the `legacy` set, and in `limb_1d` by float32 rounding of the
phase (below). Fraction of unflagged pairs with a positive
`wavenumber_link`: 0.44 (HIRDLS), 0.49 (SABER).

Two amplitudes (2026-12-01; `amplitude_voice` always unboosted, `amplitude_boosted`
ndst's boosting of the same voice, on by default; old = the code before this
change). Old against new on the real data above, both option sets, `limb_1d` and
`limb_pairs`: every variable that existed before (wavenumbers, phases, phase
differences, `wavenumber_link`, `amplitude_covarying`, `amplitude_voice_b` of the
pairs, all flags, position and time) is bit-identical; the old `amplitude_voice` is
the new `amplitude_voice` (clean set, and every pairs case) or the new
`amplitude_boosted` (`limb_1d`, `legacy` set), bit for bit. Boost on against off, new
code: every variable the same bit for bit in the clean set; in the `legacy` set the
voice and flags are the same, and the `limb_1d` phase (taken from the boosted voice,
as MATLAB) differs at 17 % of the points (both instruments) by up to 4.8e-7 rad
(float32 rounding). `limb_pairs` returns exactly the variables and values it did
before, whatever `boost` is: boosting is defined for a profile's own dominant voice
only, and the voice the cospectrum chooses differs from it at a large share of the
levels (38 % of levels on 100 HIRDLS profiles of 2007-01-01), so no boosted pair amplitude is reported.

How the unboosted amplitude is obtained with boosting on (measured on 300 HIRDLS
profiles, AIRS granule 53 levels 20-60 km in 2-D and 3-D): dividing the boosted
amplitude by ndst's `BoostFactor` agrees with ndst's unboosted amplitude to 6e-8
relative (median 2e-8; float32 rounding), never exactly, with no zero or NaN in these
data, but it gives 0/0 where the voice is 0 and not the unboosted phase (17 % of the
phases differ by up to 4.8e-7 rad), so the clean set's phases would no longer be bit
for bit those of a run without boosting. A second `noboost` call gives them exactly
and costs one more transform: `limb_1d` 16 s -> 32 s (HIRDLS, 5,553 profiles), 3.8 s
-> 8.0 s (SABER); `limb_pairs` is unchanged; the
boosting itself costs nothing measurable (3-D granule: 4.1 s without, 4.2 s with).
The second call is used for `limb_1d`, `swath_3d` and `swath_2d`; `swath_2dp1` takes its
unboosted own amplitude from the spectra it holds (the largest `abs`, bit for bit
ndst's unboosted `A`, checked).

### Nadir swaths (`swath_3d`, `swath_2dp1`, `swath_2d`; new and preliminary)

`options="legacy"` against `gwanalyse_airs_3d_reference.mat` (20.7 MB; MATLAB
R2024b Update 6, 2026-11-30; `gwanalyse_airs_3d`, `nph_2dst_plus1`
and `nph_ndst` from `corwin365/MatlabFunctions` 5112703; made by
`tests/matlab/make_waves_airs_reference.m` in one MATLAB run; pinned by SHA-256
in `tests/test_waves_matlab.py`). AIRS granules 53 and 3 of 2007-01-01 (the
`prep_airs_3d_reference.mat` ones, no NaN), 90 x 135 points, levels 20-60 km every
3 km (14); per granule four calls with `WaveMask` false: the 3-D route with
defaults and with `NScales` 300, `c` [0.5 0.4 0.5], `ZRange` [24 54],
`HeightScaling` false and wavelength limits; the 2D+1 route alone (so no height
scaling, as `gwanalyse_airs_3d` does) with defaults and with the same
non-default set; and `nph_ndst` (guided, 1000 scales, boosted and not) on three
single levels, for `swath_2d`. The saved prepared inputs go into a Dataset in the
swath format with the spacing MATLAB used, so `analyse_waves` itself is compared,
not the loader.

Why not exact. `ndst` corrects the Hilbert mask of `nph_ndst.m` (change A1 in
`ndst`'s `docs/validation.md`), which changes every voice by up to a few percent
of the field maximum and, at near-ties, which voice is the largest.
`nph_2dst_plus1.m`'s own `nph_finddomfreqs` pairs the FFT coefficients by sorting
and has the same fragility. Evidence that this is all of it: with `ndst`'s
faithful port of `nph_ndst.m` (`tests/nph_ndst.py` of the `ndst` repository) and a
Python version of `nph_finddomfreqs` (MATLAB's sort and pairing) put through the
same `analyse_waves` code (`test_swath_tight_against_gwanalyse_airs_3d` and
`test_swath_2d_tight_against_nph_ndst` in `tests/test_waves_matlab.py`), every case agrees with the
reference to single-precision rounding: amplitude within 4e-7 of the field
maximum (every case); horizontal wavenumbers identical except at 1 point of
170,100 (one `swath_3d` case) and 2 (one `swath_2dp1` case): near-ties, where
`F3` and `Ph` differ by up to 9e-4 km^-1 and 0.03 rad; `F3` within 1e-4 relative
at all but at most 78 points per case (0.05 %; absolute differences below 6e-8
km^-1, rounding of single-precision phases) and `Ph` within 2.4e-6 rad at all
others. These tight tests load the port from a sibling checkout
(`../ndst/tests/nph_ndst.py` next to this repository) and are skipped, not
passed, if it or the MATLAB reference is absent; the other swath tests use
`ndst` itself and the looser `BOUNDS`. The tolerances are stated at `TIGHT` in
`tests/test_waves_matlab.py`. So the weights, the
cospectra, the sign rule, the top-level copy, the height scaling and the option
set reproduce the MATLAB code, and the rest is A1.

Agreement of `analyse_waves(options="legacy")` with MATLAB (granule 53 | 3; MATLAB's
`A` is compared with `amplitude_boosted`, the numbers and the bounds in the tests are
those from before `amplitude_boosted` existed):

| Case | Same horizontal wavevector | `abs(A - A_matlab)` / max(`A_matlab`): median, 99 %, max | Other |
|---|---|---|---|
| `swath_3d`, defaults (1000 scales, height scaling) | 0.898 \| 0.914 | 1.7e-4, 3.0e-3, 0.013 \| 1.2e-4, 2.5e-3, 0.010 | `F3` equal at 0.99+ of those; phase: median 0.007 rad, 99 % 0.07 rad |
| `swath_3d`, options | 0.979 \| 0.976 | 3.1e-5, 3.5e-3, 0.011 \| 5.8e-5, 3.6e-3, 0.009 | phase 99 % 0.04 rad |
| `swath_2dp1`, defaults | 0.982 \| 0.984 | 2e-8, 7.4e-4, 0.0027 \| 3e-8, 1.7e-3, 0.0043 | `F3`: median 3e-4, 99 % 0.02 \| 5e-4, 0.04 relative; `Ph` 99 % 0.03 rad |
| `swath_2dp1`, options | 0.995 \| 0.991 | 4e-8, 1.0e-3, 0.0068 \| 5e-8, 2.5e-3, 0.014 | `F3` 99 % 0.012 \| 0.023; `Ph` 99 % 0.02 \| 0.04 rad |
| `swath_2d`, legacy set (3 levels) | 0.985 \| 1.000 | 3e-8, 9e-4, 0.002 \| 2e-8, 7e-8, 2e-7 | phase 99 % 0.016 rad \| 5e-7 |

Where the horizontal wavevector differs, a different voice was chosen (a
whole-vector sign flip of the 3-D pair, the other member of a conjugate pair,
was seen at 1e-4 of the points of `swath_3d` defaults only); the wavenumber then
differs by whole scales, not by rounding. The vertical sign agrees at every
point (it is +, by `vertical_sign="fft"` and ndst's positive vertical scales).
The 2D+1 `F3` follows from a phase difference of order 1 rad, so a 1 %
difference between voices gives about 1 % in `F3`; a few points in 10^5 are far
off at near-ties. The tolerances in `tests/test_waves_matlab.py` are the worst of
the two granules and two cases per route with a margin of 1.5 to 2, stated beside
each. Equivalence with MATLAB is not claimed beyond this: the unit of comparison
is the share of points where the same voice was chosen and how close the
measurements are there.

MATLAB observations outside this module: `gwanalyse_airs_3d` takes the along-track
spacing from the first cross-track column of the geolocation (line 248:
`Airs.l1_lat(1,:)`), 18.44 and 18.34 km here, where the regular grid
`prep_airs_3d` returns 18.10 km for granule 53 (`Spacing`); the across-track
spacing agrees for granule 53 (20.01 km). `Airs.Tp` is multiplied and then divided by the height scaling when both
routes are called together, so the 2D+1 route sees the input to rounding only.
`nph_finddomfreqs` reshapes the sorted FFT amplitudes into consecutive pairs,
which assumes that conjugates are adjacent (it fails when different pairs are
exactly tied).

Known answers (`tests/test_waves.py`; 24 x 20 x 12 points, 18, 20 and 3 km
apart): a plane wave on exact scales gives all three wavenumbers to float32
rounding (3-D: both tilts, `(+ka, +kc, +kz)` and `(-ka, -kc, +kz)`; 2D+1: the
vertical sign flips with the tilt, `(ka, kc, -kz)`, and the phase difference is
+-2.0944 rad; with `vertical_sign="fft"` it is `(-ka, -kc, +kz)`) and its
amplitude to 1e-3 (both amplitudes, clean set; with the height scaling of the `legacy`
set neither is exact: unboosted 0.86 to 1.56, boosted 0.65 to 1.72 of the true one,
as MATLAB); the phase advances by `2 pi k d`
between neighbours; a Gaussian packet peaks within 2 points of its centre below
its full amplitude and with its wavenumbers within two scales; two segments
give exactly the results of each alone (every preset and both option sets);
short segments, missing and filled input and an empty segment are flagged;
irregular, descending or missing spacing raise (`swath_2d` does not use the
levels); a wave growing as `exp(z / 2H)` is returned at its true amplitude at every
level with a scale height, with the equivalent array of weights (identical) and
with `"piecewise"` (as the scale height of `gwanalyse_airs_3d.m` at 42 km, 7.29
km), and not without; the stage 1 outputs are bit-identical to those before this
work (46 variables, both option sets, scratch check).

Real data (granules 53 and 3 through `load_nadir_sounders(keep_outliers=True)` ->
`detrend(fill_nan="zero", fill_ends=True)`, levels 20-60 km -> `analyse_waves`;
170,100 points per call; no flags set): the chain's temperature perturbation
differs from MATLAB's by up to 0.68 and 0.55 K, because the loader now grids by
the native pixels (Q14 of `docs/quirks.md`), and its spacing is the regular
grid's (18.10 | 20.04 km), so the chain is not expected to equal the reference;
the share of points with the same horizontal scale pair as MATLAB's own
reference calls is 0.85 | 0.89 (`swath_3d`) and 0.92 | 0.93 (`swath_2dp1`).
Medians for granule 53 (granule 3 similar), `amplitude_voice` (unboosted) with
`amplitude_boosted` in brackets, clean set | `legacy` set: `swath_3d` 1.09 (2.24) K |
1.17 (2.29) K (height scaling in the `legacy` set), `swath_2dp1` 1.50 (2.13) K |
1.49 (2.12) K, `swath_2d` 1.51 (2.13) K in both; horizontal
wavelength about 46 km (5-95 %: 36-82 km); vertical wavelength 21.0 km (3-D clean),
14.0 km (3-D `legacy`, height scaling changes the voice chosen) and 18.4 km (2D+1,
both); the covarying amplitude is 0.76 of the level's own unboosted amplitude
(clean set; 0.54 of the boosted one in the `legacy` set, the figure before this
change). Clean and `legacy` set against each other: the same horizontal wavevector at
5 to 7 % of the `swath_3d` points (the height scaling changes the 3-D Fourier
scales and the voice; the boosting alone changes none: `swath_2d` 100 %); at
41 to 56 % of the `swath_2dp1` points, 98 to 99 % up to the sign of the whole
horizontal vector (the clean one has a positive along-track component, the `legacy`
one the Fourier scale's); `wavenumber_level` is positive at 46 to 50 % of the clean
`swath_2dp1` points (the tilt relative to the along-track direction; the `legacy`
set: always). Run time per granule, with boosting (and the unboosted second call):
`swath_3d` 7 s, `swath_2dp1` 12 s, `swath_2d` 7 s (before: 4, 12 and 4 s).

Two amplitudes (2026-12-01; same granules and chain, old = the code before this
change). Old against new, both option sets, three presets, both granules: every
variable that existed before (all wavenumbers, phases, phase differences,
`amplitude_covarying`, `amplitude_voice_a` and `_b`, flags, geolocation) is
bit-identical, with no flag changed; the old `amplitude_voice` is the new
`amplitude_voice` (clean set) or the new `amplitude_boosted` (`legacy` set) bit for
bit. Boost on against off, new code: every variable bit for bit in the clean set; in
the `legacy` set `swath_3d` and `swath_2d` differ only in the phase (taken from the
boosted voice, as MATLAB), at 16 % of the points by up to 4.8e-7 rad (float32
rounding), and `swath_2dp1` not at all (its phase difference comes from the
unboosted spectra); the chosen voice is the same in every case. Boosted over
unboosted amplitude (granule 53 | granule 3; median, with the 5-95 % range, then the
median in the quietest and the strongest tenth of the points by unboosted
amplitude):

| Preset, set | boosted / voice | quietest tenth | strongest tenth |
|---|---|---|---|
| `swath_3d`, clean | 2.11 (1.10-3.04) \| 2.19 (1.15-3.14) | 2.10 \| 2.07 | 2.13 \| 2.21 |
| `swath_3d`, `legacy` | 1.94 (1.00-2.81) \| 1.98 (1.00-2.90) | 1.94 \| 1.98 | 1.82 \| 1.78 |
| `swath_2dp1`, clean | 1.46 (0.82-1.89) \| 1.50 (0.85-1.94) | 1.36 \| 1.39 | 1.51 \| 1.56 |
| `swath_2d`, both sets | 1.46 (0.82-1.88) \| 1.49 (0.84-1.92) | 1.35 \| 1.38 | 1.50 \| 1.55 |

(`swath_2dp1` in the `legacy` set: the same to the third figure.) These real swaths are
mostly background and noise rather than compact packets (an interpretation), so the
boosted amplitude is above
the unboosted one at most points, including the quietest tenth (the ratio does not
fall towards 1 where the voice is weakest): the boosted amplitude must not be used
to decide whether a wave is present.

Rerun 2026-12-01 with the current defaults (tropopause kink mask off): every
number in this paragraph is unchanged. Swath `detrend` does not use the mask
(the perturbation is bit-identical with `mask_tropopause_kink=True`, both
granules).

## `parameters.wave_parameters` (Parameter Engine; new and preliminary)

Checked 2026-12-04 (MATLAB R2024b Update 6), `options="legacy"`:

- Limb, against `gwanalyse_limb.m` (`gwanalyse_limb_reference.mat`, as
  above), the whole chain `detrend` -> `analyse_waves` -> `wave_parameters`
  from the real inputs, with the inputs' pressure, where MATLAB's FailReason
  is 0: HIRDLS Analysis 1 Ep (39,270 points; boosted amplitude) largest
  relative difference 1.1e-6; HIRDLS pairs (25,615) Ep 1.3e-6, MF 4.8e-6;
  SABER pairs (9,321) Ep 8.1e-7, MF 3.1e-6. The backgrounds of `detrend` and
  MATLAB agree to 6e-8 relative. The clean pair background (mean of the two
  profiles; geometric mean of their pressures) changes MF by a factor
  0.977-1.024 (1st-99th percentile; median 0.9998 HIRDLS, 0.9993 SABER).
- Swaths, against `gwanalyse_airs_3d.m` (rotation) and `wave_properties.m`
  (Ep, Mz, Mm; with its ForceUp fixed) on AIRS granules 53 and 3 of
  2007-01-01, both routes (`wave_properties_airs_reference.mat`, made by
  `tests/matlab/make_parameters_airs_reference.m`). Records are built from
  MATLAB's A, F1-F3 and geolocation, so the engine alone is compared. k and l
  agree to 8.8e-7 of the field's largest value, m exactly, Ep to 5.9e-8
  relative, Mz and Mm of 2D+1 to 5.9e-8 relative (3-D: values near zero
  follow k and l); the same with T 250 K and P 3 hPa and with P from height
  (`height_to_pressure` against MATLAB `h2p`: 3.9e-8).
- The default rotation differed from MATLAB's at the swath edges (Q24): on
  these polar granules by 8.9 degrees at the median and up to 75.5 degrees in
  direction, by under 1 % in flux magnitude. On the middle column the two
  agree to 2.0 and 1.2 degrees, which confirms that the cross-track index runs
  90 degrees clockwise from the flight direction, as MATLAB assumes.
- MATLAB fixed (corwin365/MatlabFunctions 3d00f4d, 2026-12-04, same two
  granules, both routes, R2024b Update 6; scratch check, not in the suite): its
  new k and l agree with the default rotation here to 1.0e-7 (3-D, MATLAB's
  single-precision F) and 1.9e-14 (2D+1) of their largest value; A, F1-F3 and
  m are bit-identical to the version before the fix. The pinned reference was
  made before the fix, so `options="legacy"` and the tests reproduce MATLAB at
  670f33c.
- The native AIRS geolocation has edge scan lines that nearly coincide
  (along-track steps of about 28 km, then 1.4-3 km, then 27 km, where the
  median is 18 km). A plain centred bearing put the two grid directions at up
  to 85 degrees from perpendicular there; weighting each step by its length
  brings the largest departure to 2.1 degrees. The gridded swaths that
  `analyse_waves` takes are regular, so this affects only inputs like these.
- Synthetic (`tests/test_parameters.py`): hand-computed Ep and MF; the
  upward flip; east/north recovered on rotated, southward and non-orthogonal
  grids and at 75 N (bearing to 0.01 degree where a start-point bearing is
  off by 0.3 degree or more); segments not bridged; `analyse_waves` output
  end to end; replaceable inputs and the record of them; errors.

Not checked: the clean pair background and the default rotation against any
independent data; N, density and temperature from a model (the global
context does not exist yet).

## `analysis.noise_floor` (new and preliminary)

Synthetic data only (`tests/test_noise_floor.py`, about 16 s); no MATLAB
reference exists and none of the method's numbers come from the paper
(McDonald 2012, Sect. 2, read 2026-12-05). 400 independent white-noise profiles
of 61 levels, one window, 25 partners each:

| Check | Result | Tolerance and why |
|---|---|---|
| "values" 99th percentile against the analytic one, sqrt(u99 P / 2) with u99 K1(u99) = 0.01 (5.767) and P the mean of abs(S)^2 per level and scale, 1,400 interior cells | empirical / analytic: median 0.9965, 0.946-1.060 | median 1 +- 0.02, every cell 1 +- 0.12: 10,000 pairs from 400 profiles, 1.9 % sampling error of one cell, 3 % from P |
| cluster-bootstrap error of the 99th percentile (5 replicates) | median 1.5 % | between 0.3 and 10 % |
| independent noise as adjacent pairs, 1.2 million cospectrum values above the "values" 99th | 1.16 % | 1 +- 0.3 %: thresholds from 400 profiles bias the rate up |
| the picked waves (maxima over scale) above the "values" 99th | 7.3 % | above 3 % |
| the picked waves above the "peaks" 99th (19,741 of 24,400 picks have a finite one) | 1.58 % | between 0.5 and 2.5 %, below half the rate above; 2-6 pool samples above each cell's threshold |
| coherent sinusoid (amplitude 1 against noise 0.1) in both members | `noise_percentile` 100 at its wavenumber (levels 15-45) | exact; noise alone: median 50.4 in the "peaks" pool (30-70) |
| sampling rules: no self pairs, time separation, `min(partners, available)` distinct partners, disjoint pairs and `paper_pairs`, seed | exact | exact |
| `apply_noise_floor`: cyclic longitude (179.9, -179.9) and day of year (363.625, 3), caps 0 and 100, 98th percentile, coverage, `mask=None` bit-identical except the new variables and flag bits, `mask=99` only the wave quantities, `wave_parameters` output, keys, option mismatch | as stated | relative 1e-5 (float32 table, float64 weights); percentiles 1e-4 |
| `limb_pairs` before and after taking `_pair_peaks` out of `_pairs`: 7 option sets (default, legacy, 2-3 waves, both peak rules, taper, full spectrum), every variable, dtype and attribute | bit-identical | exact (scratch comparison with the original `waves.py`, not in the suite) |

## Changes since the MATLAB comparisons

Every later change meant to leave values alone was checked old against new
on real data (3 to 39 cases each, 994 for the fill handling). Values were
identical except where intended, and times differed by up to 31
microseconds after the faster regridding (PR #25).

## Loader/gridder split (2026-12-04)

The loaders return native data; `grid_limb_sounders` and
`grid_nadir_sounders` grid them (`docs/design/gridding.md`). Old `load_*`
(`main`) against new `load_*` + `grid_*` on real data, default and option
cases:

| Instruments | Cases | Result |
|---|---|---|
| Limb: HIRDLS, SABER, MLS, MIPAS, GNSS, ACE, SOFIE, LIMS, Aeolus, ROMEX, Sampler | 40 | Identical except: (a) `time` 1 ms off at 6-23 points of a day (SABER, Aeolus; native times rounded to the millisecond); (b) longitude round-off up to 1.5e-13 degree (SABER, SOFIE, LIMS); (c) boxes select on native positions: HIRDLS 517 -> 519 profiles, SABER 136 -> 140, common profiles identical; (d) native altitude kept at points removed as bad (old `original_z`: NaN); (e) default `height_range` keeps every native level (old `original_z` clipped at 0 km) |
| Nadir: AIRS 3-D 2007-01-01, AIRS 2-D 2020-01-20, IASI 2007-11-06, CrIS 2016-01-01 | 20 | 18 identical in every variable, time and longitude. IASI native: 717,480 values, all marked `filled` before, now NaN with their own states; gridded output the same. AIRS `lat_range=(-30, 30)`: box applied to native rows, 11,496 -> 11,459 rows, `distance_cross` differs by 0.02-7.5 km (median 3.6) |

Test suite after the split: 1155 passed, 0 skipped; `ruff` clean.

`grid_time_height` and `grid_trajectories` are new (first, preliminary
versions), checked by known-answer tests and, where present, real DWD, IAGOS
and FAAM files, not against an earlier version. On ALOMAR (2007-01-23,
2007-06-04, 2007-07-02) every grid row equals the mean of the native rows in
its bin (to 1e-12 K), with a gridded value wherever a row of the bin has one,
so both paired streams contribute.

## Formats, states and supporting modules

Data states and the other metadata have no MATLAB counterpart.
`tests/test_data_formats.py`, `tests/test_states_conformance.py` and
`tests/test_data_convert.py` check them against the shared rules
(`docs/design/data_formats.md` section 6.3).

| Module | Checked against |
|---|---|
| `matlab_compat` | MATLAB output (`tests/data/matlab_compat_fixtures.mat`), plus 80,000 further MATLAB results for linear interpolation |
| `atmosphere` | MATLAB output of [`h2p.m`][h2p] and [`p2h.m`][p2h]; Table I of the U.S. Standard Atmosphere 1976 |
| `geodesy` | MATLAB output; `haversine` also against an independent method (10^6 pairs, within 4e-10 km) |
| `solar` | MATLAB [`which_airs_retrieval`][which_airs_retrieval] output, 2,166 places and times |
| `swath` | MATLAB output for synthetic swaths |
| `matlab_time` | MathWorks' documented examples and Python's own calendar; not MATLAB itself |
| `readers`, `paths`, `profiles` | known answers; `profiles` also through the limb MATLAB tests |
| `data.netcdf` | round trips of every format (`tests/test_netcdf.py`): unpacked identical, packed within half the stated resolution |

[get_limbsounders]: https://github.com/uobGravWaves/MultiInstrumentFunctions/blob/main/MultiInstrumentLoaders/get_limbsounders.m
[prep_airs_3d]: https://github.com/corwin365/MatlabFunctions/blob/master/DatasetSpecific/AIRS/prep_airs_3d.m
[h2p]: https://github.com/uobGravWaves/MultiInstrumentFunctions/blob/main/GeophysicalAndTime/h2p.m
[p2h]: https://github.com/uobGravWaves/MultiInstrumentFunctions/blob/main/GeophysicalAndTime/p2h.m
[which_airs_retrieval]: https://github.com/corwin365/MatlabFunctions/blob/master/DatasetSpecific/AIRS/which_airs_retrieval.m
