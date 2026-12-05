# Changelog

All notable changes to this package. Versions follow semantic versioning;
the package stays at 0.x until the ports match the MATLAB
reference outputs.


Frozen on 2026-12-05: changes are recorded in the Git log from then on (no releases).

## [Unreleased]
- [Claude] Docs: README gains the install line (GitHub `main` or a commit)
  and a "Known limitations" section; IASI data source (Jülich DATA,
  doi:10.26165/JUELICH-DATA/H2GLJ4) and ALOMAR and FAAM notes in
  `docs/data_supply.md`; stale test names, snippets and Q ranges corrected.
- Lighter process: CI on Python 3.12 only (Linux, Windows); shorter contributing guide; `docs/validation.md` frozen at 0.12.0
- [Claude] Docs: relation IDs carry the package prefix, `[C-R1]` to `[C-R8]`
  (were `[R1]` to `[R8]`; earlier entries below keep the old IDs), so they
  cannot be confused with atmosgw-sample's relations. Output attributes that
  cite a relation change with them.
- [Claude] CI: the locked matrix runs every cell to the end (`fail-fast:
  false`, as atmosgw-sample); ruff is pinned to 0.17.x in the dev extra.
- [Claude] Docs: README drops the stale note on Stockwell wrappers, lists all
  relations and summarises the `analyse_waves` checks; the nadir loader
  design page is marked superseded; CONTRIBUTING describes running the full
  suite with real data and MATLAB references.
- [Claude] Changed (behaviour change): the gas constant of dry air in
  `parameters.air_density` is now 287.05 J kg^-1 K^-1 (R* / M0 of the U.S.
  Standard Atmosphere 1976), not 286.9, so the default densities and momentum
  fluxes of `wave_parameters` are 0.05 % smaller. `options="legacy"` keeps
  286.9, as MATLAB's `cjw_airdensity.m`. `air_density` takes `gas_constant`.
- [Claude] Docs: sources checked on 2026-12-05 replace UNVERIFIED notes:
  McDonald (2012) and the Wright and Gille (2013) summary (noise floor);
  Alexander et al. (2008) and Wright et al. (2021, AMT) for the 2D+1 method;
  the piecewise scale height (USSA 1976 layer bases); the MLS v6 screening
  and EGM96 pages (the precision rule's section references corrected to
  3.23.6) and the Cooper memo's page images (C-R4); C-R2, C-R6 and C-R7 confirmed;
  the 96-degree day/night switch (L. Hoffmann's C code, IASI the same);
  CrIS start date and footprint rotation; Aeolus observation types; ROMEX;
  the IAGOS reference (Wright and Banyard 2020, JGR); the solar-coordinate
  source; the MATLAB commit of the limb waves reference.

## [0.12.0] - 2026-12-05
- Added: a 2-D swath's main variable may be `temperature` per channel (e.g. a
  model sampled as the instrument, a kernel average of kinetic temperature)
  instead of `brightness_temperature`; the swath format, `grid_nadir_sounders`
  and `detrend`'s default variable take it from the data.
- Fixed: `grid_nadir_sounders` interpolates every float per-pixel variable on
  the native levels to the height scale, as the main variable (linear, NaN
  outside); before, such a variable (e.g. a sampled model's extras) made the
  output inconsistent. Observations' outputs are unchanged.

## [0.11.0] - 2026-12-05
- Added (new and preliminary): `make_noise_floor` and `apply_noise_floor`
  (`atmosgw.curate.analysis.noise_floor`, also importable from `atmosgw.curate`):
  percentiles of the covarying amplitude of unrelated profile pairs (Wright and
  Gille 2013, Sect. 3.2; Kelvin, not normalised; a second pool of detected
  peaks) by height, vertical wavenumber, place and season, and the percentile
  of each `limb_pairs` wave in it, with `wave_flag` bits 64 and 128 and an
  optional mask. `analyse_waves` output is unchanged. Options `normalise=True`
  (each profile divided by its standard deviation; `apply_noise_floor` then
  needs `records`) and `noise_std=` (null from synthetic white noise).
- Changed (behaviour): `load_nadir_sounders` AIRS and IASI 3-D default to
  20-60 km, the trusted range of their retrievals; `height_range=(0, np.inf)`
  for all levels. The range used is recorded in the `options` attribute, so
  `grid_nadir_sounders`'s default grid (from the lowest level kept) gives no
  dropped-heights warning. 2-D products are unchanged.

## [0.10.0] - 2026-12-04
- Added: the pipeline functions can be imported from `atmosgw.curate`
  directly (`from atmosgw.curate import load_limb_sounders, grid_limb_sounders,
  detrend, analyse_waves, wave_parameters`, and the other loaders and
  gridders, `to_profiles`, `to_netcdf`, `load_netcdf`). Imported on first use,
  so `import atmosgw.curate` stays light; the subpackage paths still work and
  name the same functions. The docs now use the short form.
- Added (new and preliminary): the Parameter Engine,
  `atmosgw.curate.parameters.wave_parameters(records, background)`:
  wavelengths, east/north wavenumbers and direction, the upward-propagation
  flip, potential energy and momentum flux (absolute for limb pairs, signed
  for `swath_3d` and `swath_2dp1`) from `analyse_waves` records.
  `amplitude="unboosted"` (default) or `"boosted"`; N, g, temperature,
  pressure and density replaceable (`parameters.background` holds the
  defaults). `options="legacy"` reproduces `gwanalyse_limb.m`'s MF and Ep and
  `gwanalyse_airs_3d.m` + `wave_properties.m`'s k, l, m, Ep, Mz, Mm to float32
  rounding; the default rotation corrects MATLAB's at the swath edges
  (Q24; MATLAB fixed the same day, and `legacy` reproduces it before the
  fix). Relations [R6]-[R8].

## [0.9.0] - 2026-12-04
- Breaking (loader/gridder split, `docs/design/gridding.md`; limb part):
  `load_limb_sounders` returns the native levels only. Its options
  `original_z`, `height_scale`, `interp_type`, `extrapolate` and `dx` are
  removed; `height_range` clips the native levels; `lat_range` and `lon_range`
  select profiles on native positions (near a box edge a few profiles may
  enter: 2 of 519 HIRDLS, 4 of 140 SABER on 2007-01-01). A point removed as bad
  keeps its `altitude` (other variables NaN), so that gridding does not
  interpolate across it. The `heights` attribute is removed (limb and
  `load_time_height`).
- Added: `atmosgw.curate.grid.grid_limb_sounders(ds, height_scale=,
  height_range=, interp_type=, extrapolate=, dx=, like=)`: the interpolation
  of the old loader, unchanged in arithmetic, as a separate step. It records
  its settings in the new `gridding` attribute; `like=` grids another Dataset
  at the same native positions (e.g. a sampled model) with exactly the same
  settings. `load_limb_sounders(...)` then `grid_limb_sounders(...)` gives the
  old outputs, except: longitude in the last bits (1.4e-13 degrees) where the
  files use 0-360, times by 1 ms at a few points (native times are rounded to
  the millisecond before interpolation; 7 of 121,465 SABER points). The
  loader's default `height_range` keeps every native level, so gridding uses
  the levels the old interpolation used.
- Breaking (nadir part of the split): `load_nadir_sounders`
  returns swaths on their native pixels and levels only. Its options
  `original_grid`, `original_z`, `n_cross`, `n_along`, `dx_cross`, `dx_along`,
  `interp_type`, `extrapolate`, `height_scale`, `fill_gaps`, `fill_max_scans`
  and `keep_native_geolocation` are removed; `height_range` clips the native
  levels (default: none); `lat_range` and `lon_range` select rows on native
  positions. The attributes `grid`, `heights`, `gap_fill` and
  `grid_spacing_km` are no longer on native swaths; native IASI is no longer
  gap-filled.
- Added: `atmosgw.curate.grid.grid_nadir_sounders(ds, n_cross=, n_along=,
  dx_cross=, dx_along=, interp_type=, extrapolate=, height_scale=,
  height_range=, fill_gaps=, fill_max_scans=, dx=, dy=, like=)`: the gap fill,
  horizontal regridding and vertical grid of the old loader, unchanged in
  arithmetic. New: `dx` and `dy` (great-circle distance to the previous
  along-track row and cross-track point); `like=` reuses the recorded
  cross-track axis and spacings; an unlimited `fill_max_scans` is now
  `np.inf` (None means the default, 5); a swath with no two placeable scans
  gives an empty gridded Dataset (was: the native grid), with the warning.
  `load_nadir_sounders(...)` then `grid_nadir_sounders(...)` gives the old
  outputs bit for bit on AIRS 3-D and 2-D, IASI and CrIS (20 cases), except
  near a box edge (the grid follows the boxed native rows) and the altitude's
  attributes with native levels (`comment` instead of `source_variable`).
- Added (preliminary): `atmosgw.curate.grid.grid_time_height(ds, time_step=,
  height_scale=, height_range=, like=)`: rows averaged level by level in
  regular time bins [t - step/2, t + step/2), so repeated rows and ALOMAR's
  paired rows count once each and empty bins are NaN (no bridging); default
  step the median step between acquisitions, close rows taken together
  (ALOMAR: 300 s; 299.5 s on 2007-01-23); heights kept on the lattice they
  lie on (detected from the data; otherwise `height_scale` is required);
  whole-number extras take the row nearest the bin centre; integer variables
  come back as float64; NaT times are refused.
- Added (preliminary): `atmosgw.curate.grid.grid_trajectories(ds, axis=,
  spacing=, dx=, like=)`: each flight on a regular axis, "altitude" (default
  for radiosondes; the ascent only), "distance" along the flight (default for
  aircraft) or "time" (both keep the whole flight; samples sharing an axis
  value are averaged, whole-number extras taking the first sample's value);
  default spacing the median native step; NaN outside each flight, no
  extrapolation; positions marked `bad_geolocation` or out of range are not
  used; integer variables come back as float64.
- Fixed: `load_trajectories` sets latitude and longitude to NaN at samples
  marked `bad_geolocation` (positions out of range, e.g. a latitude of 95 or a
  longitude of -999), also with `keep_outliers`; the state is kept and every
  other value is unchanged. Its output was refused by
  `validate(ds, "trajectory")` where a flight had such a position.
- Fixed: `load_limb_sounders(..., keep_outliers=True)` kept file positions
  out of range (e.g. a latitude of 95; a longitude of -999 came back as -639,
  wrapped by 360 only once), so its output and the gridded output were
  refused by `validate(ds, "profile")`. Latitude and longitude are now NaN at
  points marked `bad_geolocation`, with `keep_outliers` too; the state and
  every other value are unchanged. Valid longitudes are wrapped as before, so
  outputs without positions out of range are unchanged.
- All gridders: `like=` refuses a `gridding` record of an unknown version;
  native variables that are coordinates are gridded too; a gridded value of
  `grid_time_height` or `grid_trajectories` has at most one of `missing` and
  `no_observation`, and neither with a "removed as bad" state.
- Fixed (all gridders): `datetime64` variables other than `time` (e.g. a
  sampled model's `model_time`) came back as float64 raw integers (NaT as
  -9.2e18); they are now gridded by nearest and returned as `datetime64[us]`,
  NaT where there is no value.
- Fixed (`grid_limb_sounders`, `grid_nadir_sounders`): with `like=`, the
  gridder follows the `keep_outliers` recorded in `like`'s `gridding` record,
  not the input's `options` (a sampled model's options are the sampler's, so
  a model gridded like observations loaded with `keep_outliers=True` was
  masked where the observations kept values).
- Breaking: `detrend` requires gridded data (the `gridding`
  attribute) and names the gridder to use otherwise; its `require_regular`
  option is removed (and `require_regular` from the `detrending` record).
  Values are unchanged. Radiosonde profiles from `data.to_profiles` record
  their height grid as `gridding`, so `detrend` takes them.
- Breaking: `data.to_profiles` requires a gridded swath
  (`grid_nadir_sounders`).
- Changed (breaking): `analyse_waves` option values renamed: `options="matlab"`
  is now `options="legacy"`, `scales="matlab"` is `"unpadded"` and
  `height_scaling="matlab"` is `"piecewise"`. The old names raise a
  ValueError. Results are unchanged.
- Added (preliminary): three limb options of `analyse_waves`, ports of
  `gwanalyse_limb.m`. `n_waves` (`NPeaks`): several waves per point on a new
  last `wave` dimension, chosen by `peak_rule` ("consistent": wave 1 is the
  single-wave result; "findpeaks": local maxima only, in the `legacy` set).
  `taper` and `taper_length_km` (`PadandTaper`): zero levels to the limits and
  a linear ramp added before the transform; the tapered length depends only
  on the limits and the level spacing, so profiles of different height ranges
  tapered to the same limits share the same voices. `full_spectrum` (`FullST`):
  each profile's transform as `spectrum_real`, `spectrum_imag` and
  `spectrum_wavenumber`. Checked against the MATLAB reference (FailReason
  exact; values to single-precision rounding). Without them the output is
  unchanged; the `analysis` record lists the new options and the taper levels.

## [0.8.0] - 2026-12-01
- Added: `verbose=True` for `detrend` and `analyse_waves`: progress lines and the
  elapsed time, as in the loaders. Output is unchanged.
- Changed (behaviour change, preliminary): `analyse_waves` reports two amplitudes.
  `amplitude_voice` is now always the unboosted amplitude of the chosen voice, in
  every preset and option set; the boosted amplitude (ndst's Hilbert boosting) is
  the new `amplitude_boosted`, with `boost_factor` (their ratio), and boosting is
  on by default (`boost=False` omits both). In the `matlab` set the MATLAB
  amplitude `A` is therefore in `amplitude_boosted` (it was `amplitude_voice`),
  with the same numbers; in the clean set `amplitude_voice` is unchanged.
  `limb_pairs` is unchanged: no boosted amplitude (boosting is defined for a
  profile's own dominant voice only; use `limb_1d`), and `boost` has no effect
  there. Wavenumbers and the chosen voice never depend on `boost`; in the `matlab`
  set the phase comes from the boosted call (float32 rounding from the unboosted
  one, up to 5e-7 rad), and a point is also flagged where an amplitude is 0 or
  NaN (no flag changed on the real data checked). The `amplitude_kind`
  attribute is now "voice" or "boosted" for every amplitude variable, with a
  `comment`, and the `analysis` record has `boost`. See `docs/usage.md`.
- Changed (behaviour change, Q23): MLS altitudes, and so MLS values on the
  height grid, differ from before by default. New option `mls_height`
  (MATLAB `MLSHeight`): `"gph"` (default) gives each profile the heights of
  the day's ML2GPH geopotential-height file, converted to geometric height;
  `"hydrostatic"` integrates the temperature from 100 hPa, anchored to a
  table of the product's mean 100 hPa height (by month and latitude, linear
  in time between mid-months); `"pressure"` is the old heights (the standard
  atmosphere's, the same for every profile). Days without an ML2GPH file of
  the temperature file's version, and profiles with all-fill GPH, get
  hydrostatic heights with one warning. New variable `altitude_source`, per
  point: 1 the product, 2 hydrostatic, 3 the product at a point failing the
  MLS screening rules (precision <= 0, outside 261-0.00046 hPa, a failing
  profile), 4 hydrostatic through a temperature failing them (the integration
  goes through such levels, and through a failing 100 hPa temperature, and
  stops at a missing temperature); new attributes `height_source`,
  `gph_files_read`, `gph_files_not_found`. Every level where the product (or,
  for "hydrostatic", the temperature) has a value has a height, so
  `original_z=True` returns all 55 levels in all three modes, and the heights
  do not change which temperatures are kept. A missing temperature stays
  `missing` and is not bridged over on the height grid. On the default 18-60
  km grid the temperature at a fixed height changes by an rms of 1.3 K at
  20 km, 3.4 K at 30 km, 5.4 K at 40 km, 3.9 K at 50 km and 4.9 K at 60 km,
  4.3 K over all heights (a sample of 34 days from 2004 to 2019; the
  largest, 55-68 K, are at 43-54 km at 54-68 degrees S in southern winter,
  where the product's heights differ most from the standard atmosphere's).
  `mls_height="pressure"` reproduces earlier results, bit for bit with
  `instrument_qc=False`; with `instrument_qc` on see the next entry. With
  `hindley_pws=True` the default is `"pressure"`. The MLS and ML2GPH files
  are now told apart by product name in both languages, so ML2GPH files may
  sit in the MLS folders (before, they were counted as extra matches for a
  day and listed in `multiple_matches`). The ML2GPH files must be installed
  for `"gph"` (`docs/data_supply.md`); they must have equal times, latitudes
  and longitudes as the temperature files on the rows with a GPH
  geolocation. The anchor table is made by
  `tests/tools/make_mls_gph_anchor_table.py`. MATLAB `get_limbsounders` and
  `module_load_MLS.m` changed alike (no screening there). [Claude]
- Changed (behaviour change, Q15): an MLS temperature whose `L2gpPrecision`
  is <= 0 and that passes the other MLS rules is kept and marked
  `a_priori_dominated`, as for HIRDLS, instead of being removed as
  `instrument_flag`; where another rule fails too, that rule wins and the
  value is removed. This applies in every height mode, `"pressure"`
  included, so `"pressure"` reproduces the previous output except for those
  points (713 of 60.9 million points on 322 sampled days between 2004 and
  2019; none on the default 18-60 km grid or in the original-level output of
  the 5 days checked). MATLAB, which applies no MLS screening, is unchanged.
  [Claude]
- Fixed: SOFIE times take the day from each event's file `Date`, not the file
  name (Q22): the last event of 123 of 4,996 files (123 of 122,278 events) was
  24 h early; a load of the next day now finds it. All else unchanged;
  MATLAB `module_load_SOFIE.m` fixed alike. [Claude]
- `ndst` dependency pinned to its release v1.0.0 (same code as the commit
  pinned before). [Claude]
- `.python-version` (3.12) so `uv sync` does not pick Python 3.14, for which
  `mat-io` has no ready-made builds; README note. [Claude]
- New (preliminary): `analyse_waves(ds, "swath_3d" | "swath_2dp1" | "swath_2d")`
  for detrended nadir swaths (3-D S-transform; 2-D per level with the vertical
  wavenumber from the phase difference between levels, after `nph_2dst_plus1`;
  2-D per level), segment by segment, optional height scaling, `options="matlab"`
  as `gwanalyse_airs_3d` (1 to 10 % of points differ: `ndst`'s corrected
  Hilbert mask); `tests/matlab/make_waves_airs_reference.m`. [Claude]
- Changed: `analysis.detrend`'s tropopause kink mask is off by default
  (`mask_tropopause_kink=None`; in 0.7.0 it was on). The rule that finds the
  kinks also fires on gravity waves (about 1.5-3 K for vertical wavelengths
  of 3-8 km where the background gradient is small) and so removed the
  strongest of them: on the default 18-60 km limb grid, all the HIRDLS
  kinks and about 3 in 4 of the SABER kinks found (2007) were away from the
  tropopause. Default outputs now differ from 0.7.0 wherever a kink was found
  (2007-01-01: 2.8 % of HIRDLS and 4.8 % of SABER profiles on the 18-60 km
  grid, 86 % of HIRDLS profiles on a 5-60 km grid): those values are no
  longer NaN (all others are unchanged), and
  `tropopause_kink_altitude` and `tropopause_kink_strength` are not returned.
  `mask_tropopause_kink=True` gives the 0.7.0 behaviour; with the default,
  heights given as `tropopause_kink_km` are still masked. New: when the mask
  is off by default and the data reach below 15 km, a
  `TropopauseKinkWarning` says the tropopause region is not masked (the
  filter's spike there is several K). `tropopause_kink_options` now needs
  `mask_tropopause_kink=True` (with the default it is a ValueError; in 0.7.0
  it worked), and `tropopause_kink_km` or `tropopause_kink_options` with
  `mask_tropopause_kink=False` is a ValueError (it was ignored);
  `mask_half_width_km` has no effect without the mask. [Claude]
- New (preliminary): `analysis.analyse_waves(ds, "limb_1d" | "limb_pairs")`,
  the Stockwell-transform wave measurement of detrended limb profiles
  (adjacent-profile pairs on a `pair` dimension; values flagged, not set to
  NaN), `options="matlab"` matching `gwanalyse_limb`. Adds `ndst` (from Git,
  pinned) as a dependency. [Claude]
- New: SABER line of sight, `load_limb_sounders(..., "SABER", saber_los=True)`
  (monthly or orbit files; not with `hindley_pws`): `line_of_sight_azimuth`
  (degrees clockwise from north of the direction from the tangent point
  towards the satellite, as Aeolus's; one value per profile at the level
  nearest 35 km, repeated over its levels) and `yaw_mode` (int8: 1
  north-viewing, -1 south-viewing, 0 undetermined), both derived from the
  tangent-point track alone (orbit-plane fit within +-900 s; NaN with fewer
  than 8 profiles). 0.18 degrees rms, 0.43 max against GATS spacecraft
  positions (2,746 profiles); computed on all profiles read, including up to an
  hour beyond `time_range`, before any selection, so values do not depend on
  the selection. [Claude]
- New: SABER per-orbit Level 2A files, `load_limb_sounders(...,
  saber_files="orbit")` (default "monthly", the existing reader; data folder
  kind `orbit`). The same profiles, times and values as the monthly files
  (checked for 2007-01-01), plus the 155-158 km levels the monthly files
  drop (without temperature) and the orbit-only variables through
  `additional_vars` (`_top` variables refused). The output records
  `saber_files`. [Claude]
- Fixed: SABER times of profiles from 00:00 to about 01:35 UTC (about 3.3 %
  of profiles) were a day late, so a day's load returned the previous day's
  early-hours profiles instead of its own. The file's `time` counts from
  midnight of the day the orbit started and can exceed 24 h, and `date` keeps
  the start day for the first profile(s) after midnight (1-7 a month): times
  are now the orbit's start day plus `time`, and a day's profiles are selected
  by that, not by `date` (Q21), also when the profile is in the previous
  month's monthly file (an orbit starting on a month's last day). The MATLAB
  loader has the same fix. [Claude]
- Tests: four MLS height cases (`MLS_gap_*`) compare Python with MATLAB on
  copies of the 2007-01-03 files with temperatures and heights set to fill
  inside six profiles; the MATLAB height reference now has 11 cases. [Claude]

## [0.7.0] - 2026-11-28
- New: detrending (`analysis.detrend`: Savitzky-Golay, polynomial,
  Hindley23 and smoothing steps, chains, `skip_nan`, the tropopause kink
  mask, `require_regular`, `fill_nan` and `fill_ends`); limb instruments
  LIMS, ROMEX and Aeolus, and the sampler's netCDF output (e.g. SWANS);
  `obs.load_trajectories` for DWD radiosondes, IAGOS and FAAM; CrIS in
  `load_nadir_sounders`; radiosonde ascents in `data.to_profiles`;
  `data.to_netcdf` and `data.load_netcdf`. Default output changes from
  0.6.0: IASI gaps are filled along track (`fill_gaps="linear"`, state
  `filled`); IASI swaths are split where scans are more than 12 s apart
  (180 s in 0.6.0); nadir scans are judged against the instrument's nominal
  width (Q14); nadir file longitudes of 180-360 are wrapped and kept (0.6.0:
  `bad_geolocation`); IASI reads a day's files from every folder layout;
  an MLS file missing a quality field is screened by the other rules and
  marked `qc_incomplete`; AIRS 2-D also reads the published daily files;
  `to_profiles` of a time-height series keeps file versions, pressure
  uncertainty and `session`; profile format version 3 and swath format
  version 2 (`format_version`, `availability`, new `options` keys,
  Sampler's attributes); new warnings for loads that return nothing;
  HIRDLS, SABER, SOFIE and MIPAS take the newest version when several
  files match (Q19); `lon_range` accepts any value (0.6.0 refused values
  outside [-180, 180]); GNSS files without pressure get it estimated from
  `MSL_alt` (0.6.0: an error). With
  options: the `dx_cross` axis is centred (Q20); "pchip", "spline" and
  "makima" no longer extrapolate or bridge gaps (Q18); with
  `original_z=True`, limb file longitudes outside -180 to 360 are
  `bad_geolocation`. Install 0.6.0 for the previous behaviour. [Claude]
- New `analysis` package: `analysis.detrend(ds, ...)` applies the group's
  current detrending to any loader's Dataset and adds
  `<var>_perturbation` and `<var>_background` (float32, each with a flag):
  a Savitzky-Golay filter in height for profiles and time-height series
  (18 km, order 2; 5 km for radiosondes, confirmed by the group
  (2026-11-28); port of `func_filter_sgolay`), a
  4th-order polynomial across track for 3-D and 2-D swaths (port of
  `airs_4dp_detrend` in `prep_airs_3d`), the Hindley23 planetary-wave files
  loaded with `hindley_pws=True` (`method="hindley23"`, from
  `func_filter_hindley23`), and box or Gaussian smoothing
  (`analysis.smooth_array`). Steps can be chained (`steps=[...]`); every
  number is an option, and the chain is recorded in the `detrending`
  attribute. New code, not in MATLAB: `skip_nan=True` (each fit uses the
  values present) and, after a Savitzky-Golay step, a tropopause kink mask:
  values within 2 km (`mask_half_width_km`) of each profile's strongest
  tropopause kink (a sharp reversal of the temperature gradient, cooling
  below and warming above by at least 3 K/km, most likely the tropopause;
  `find_tropopause_kink`) are set to NaN, with a `TropopauseKinkWarning`;
  the heights and strengths are returned as `tropopause_kink_altitude` and
  `tropopause_kink_strength` (`mask_tropopause_kink=False` switches it
  off). `"hindley23"` removes outliers as MATLAB's `H23_OutRem`
  (`outlier_removal=True`). Existing variables are replaced only with
  `overwrite=True`. Matches MATLAB R2024b at array level within 7e-13 K
  (`docs/validation.md`). [Claude]
- `analysis.detrend(require_regular=True)`: the Savitzky-Golay filter, the
  polynomial in pixel index and smoothing refuse spacing whose spread
  (standard deviation over mean of the steps) is 1 % or more, checked on
  `altitude` along `level`, `distance_cross`, and `distance_along` within
  each segment (not along `time` or `channel`, nor on native-grid swaths).
  MATLAB's `gwanalyse_limb` regularises heights itself before filtering;
  `detrend` does not. `require_regular=False` keeps a frame per profile. A
  profile whose heights are all NaN gives NaN (`not_computed`). HIRDLS on
  its original heights (spread 11 %) is refused. [Claude]
- `analysis.detrend(fill_nan=None)`: options `fill_nan` (`"linear"`:
  linear in index between the values either side; `"zero"`: 0 in the
  perturbation, as MATLAB's `gwanalyse_limb` before its S-transform, with
  the background not filled), `fill_dim` (default `level` for profiles and
  time-height series, `along_track` for swaths, within each segment) and
  `fill_max_points` (runs of more NaN are left). Applied last to the
  outputs; only NaN between two values of the same row are filled (MATLAB
  also zeroes the ends), never `bad_geolocation`. Filled values have the
  state `filled`, a `FilledValuesWarning` gives the counts, also in the
  `detrending` attribute and the `comment`. Off by default; on HIRDLS
  2007-01-01 on a 5-60 km grid it fills 42,705 values (6.9 % of those
  present after; the mask removes 42,759). A NaN `detrend` output never
  keeps an input's `filled` (e.g. from the IASI gap fill). [Claude]
- `analysis.detrend(fill_ends=False)`: with `fill_nan`, `fill_ends=True`
  also sets to 0 every NaN of the perturbation beyond a row's first or last
  value (within segments; either method, nothing extrapolated), as MATLAB's
  `gwanalyse_limb` before its S-transform; the background is not filled
  there, a row with no value is left NaN, and `fill_max_points` and
  `bad_geolocation` apply as to interior runs. End values are counted
  separately (warning, `detrending` attribute, `comment`). [Claude]
- `load_nadir_sounders`: new options `fill_gaps` (None: the instrument's
  default, IASI `"linear"`, others `"none"`; or `"linear"`, `"nearest"`,
  `"none"`) and `fill_max_scans` (5 along-track rows, not 8-s scans: IASI has
  2 rows per scan, CrIS 3, AIRS 1; None: no limit). NaN temperatures are
  filled along track within segments before regridding, with the state
  `filled` and none of the "no value" states (so `states.no_value_mask`
  keeps them); the numbers filled, split into values removed as bad and
  values missing, are in the variable's `comment`, the choice in the
  attribute `gap_fill`, and more than 5 % of all the values loaded filled
  gives a warning. Values with `bad_geolocation` are not filled, nor the
  producer's perturbation and variance of 2-D products. IASI
  values change by default: on 2007-11-06 granules 100-101, 198 of 291,600
  native values are filled (0.068 %), and the default detrend leaves no
  NaN in the perturbation instead of 6.13 %. `fill_gaps="nearest",
  fill_max_scans=None` matches MATLAB's IASI fill to rounding where the
  load is one segment (the three reference cases, within 1.0e-12 K);
  MATLAB fills across the whole loaded array, this within segments.
  [Claude]
- Not MATLAB-equivalent (Q20): with `dx_cross`, the cross-track axis is
  centred on the middle of the swath's cross-track range (not the reference
  pixel), with a point on it, instead of starting at the edge pixel; AIRS,
  IASI and CrIS (the footprint regridder) alike. AIRS 2007-01-01 granule 240
  and 2007-01-02 granule 1, `dx_cross=10`: against 0.6.0's axis
  (median cross-track distances, from the edge), 179 points instead of 180,
  temperatures changed by a median 0.04 K, at most 1.96 K; against MATLAB's
  own first-scan axis (178 points from -883.0 km), a median 0.11 K (99 %:
  1.95 K, max 6.8 K). The default `n_cross` grid is unchanged. [Claude]
- IASI files are found in a chain (the day's usual folder; then everything
  outside day folders; the whole archive walk only when a requested day,
  not one of the padding days either side, still has no file): about
  0.02 s per load instead of about 0.5 s for the whole walk, with the same
  files on the 10 days tested. [Claude]
- `data.to_profiles` also converts radiosonde trajectories (instrument
  ending in "sondes", e.g. `"DWDsondes"`): each ascent is interpolated
  linearly in height (pressure in log(pressure)) to one regular grid (new
  options `dz_km`, default 0.05 km, and `height_range`), without
  extrapolation or bridging a missing sample. Aircraft trajectories are
  refused. [Claude]
- New data state `not_computed` (bit 4096): the input has a value, but an
  analysis step could not compute one. `validate` checks
  `<data variable>_perturbation` and `_background` where present (float32,
  the data variable's dimensions and units, flag, origin). Files saved
  before the new state stay valid. [Claude]
- Fixes from an external review (2026-11-28), each with a test. [Claude]
  - `load_nadir_sounders`: IASI and CrIS swaths are split where successive
    scans are more than 12 s apart (1.5 scans; 180 s in 0.6.0 and still
    for AIRS), so a missing scan is not bridged by the regridding with
    good-looking values. On the IASI and CrIS days checked only SNPP
    2016-01-17 changes (up to 0.019 K). CrIS: fields of regard 1 and 30
    (empty in the files) are always left out of the regridding, so the grid
    and each channel's missing values do not depend on which channels are
    asked for; `interp_type="nearest"` takes the nearest footprint. A row's
    time for this rule is the median of its pixels' times, so one stray
    pixel cannot fake a gap. Segments are numbered on the native grid too;
    for IASI, splitting at a missing scan is a new difference from MATLAB.
  - IAGOS: a time stored as the file's fill (-9999 in old files) is NaT;
    samples of the flight's altitude (GPS, else barometric) flagged 3 or 7
    are NaN, with `keep_outliers` too (a flight whose only altitude is all
    flagged has none).
  - `load_trajectories`: an extra named like an internal mask (e.g.
    `TempBad`) is refused.
  - FAAM: 1 Hz longitudes are averaged on the circle at the dateline.
  - Aeolus: azimuths are interpolated across north; copies are matched on
    every field and across monthly files (none in the files held: they
    abut, and no azimuth crosses north).
  - DWD: a file found out of order at the row where reading stops, or at its
    last row, is read in full.
  - GNSS without pressure: estimated from `MSL_alt` (was a KeyError).
  - MLS: a file missing a quality field gets the other rules, and its values
    the new state `qc_incomplete` (bit 2048; was: no screening, no mark). Files saved before it (whose flags list the
    earlier states) stay valid for `validate` and `load_netcdf`.
  - File longitudes must lie in -180 to 360, in every loader (decided
    2026-11-28): 180-360 are wrapped and kept, beyond is `bad_geolocation`
    (Q13). This also applies with `original_z=True` (which in 0.6.0
    wrapped -200 to 160), and nadir files may hold 180-360 (0.6.0 marked
    them `bad_geolocation`). FAAM: a second with one position sample out of
    range is `bad_geolocation`, not averaged into a plausible value.
  - `to_profiles` (time-height): file versions and pressure uncertainty
    kept, `session` copied, dangling `ancillary_variables` dropped.
  - `to_netcdf`: a new file is published by hard link, so of two jobs
    writing it one fails.
  - `load_nadir_sounders`: `additional_vars` with a 2-D product is a clear
    TypeError (was a KeyError); docs: nadir extras keep their own levels.
- New `load_nadir_sounders` instrument `"CrIS"` (new code): 2-D brightness
  temperatures from L. Hoffmann's daily files, SNPP or NOAA-20 (new option
  `satellite`), in 6-minute pseudo-granules by time. As each field of
  regard's 3 x 3 fields of view rotate towards the swath edges, the swath
  is regridded from every footprint's own position (new
  `swath.regrid_footprints`), not along scan lines; `original_grid=True`
  gives the footprints in rows and columns. netCDF's default fill
  (9.97e36, in two of the 90 files checked) is read as missing. Other
  instruments' values are unchanged; their `options` attribute gains
  `"satellite": null`. [Claude]
- AIRS 2-D (`product="2d"`) also reads L. Hoffmann's daily files as
  published (`pert_airs_l1_yyyy_ddd.nc`), in 240 granules of 135 rows, for
  granules without a file of their own. [Claude]
- New `load_limb_sounders` instruments, all new code: `"LIMS"` (Nimbus-7
  V6, 1978-10-25 to 1979-05-28), `"ROMEX"` (GNSS radio occultation, 2022-09
  to 11; separate from `"GNSS"`) and `"Aeolus"` (L2B HLOS winds; option
  `aeolus_channel`, "rayleigh" by default or "mie"). Aeolus profiles are
  rebuilt from the files' observations, its HLOS sign was found from ERA5,
  and loading it on the default 18-60 km heights gives a warning.
  `instrument_qc` also flags ROMEX `is_bad` profiles and Aeolus `valid` 0
  observations. [Claude]
- New `obs.load_trajectories` and the "trajectory" format (flight, sample),
  for `"DWDsondes"` (DWD high-resolution radiosondes, 1990-2024; option
  `stations`), `"IAGOS"` (in-service aircraft, from unzipped files or the
  zip archive; validity flags 3 and 7 removed) and `"FAAM"` (core data;
  option `sample_rate`, "1hz" by default or "full"). Trajectory files may
  hold longitudes of 180-360. [Claude]
- `"Sampler"` also reads the sampler's netCDF output (e.g. SWANS) where a
  day has no `sampled_<datenum>.mat`. The new option `sampled_from` (limb
  and nadir) names the model: `data` is then "sampled", the attribute
  `sampled_from` is set, and `origin` and state are `derived` (always so
  for Sampler). [Claude]
- Profile format version 3 and swath format version 2: temperature,
  pressure and the three winds are always accounted for. Where one is
  absent and not required, `availability` says why (`not_measured` or
  `not_in_files`), as time_height and trajectory do. The profile format has
  the product "hlos_wind" (`hlos_wind`, `hlos_wind_uncertainty`,
  `line_of_sight_azimuth`), which needs no temperature (profile version 2,
  with that product alone, is also accepted). Older versions still
  validate, and no value changes: other limb outputs differ only in
  `format_version`, `availability`, the new `options` keys and Sampler's
  attributes. [Claude]
- Of several copies of a file, the newest wins. Not MATLAB-equivalent
  (Q19): HIRDLS, SABER, SOFIE and MIPAS take the newest data version in the
  file names when several files match a day (SABER: a month), as MLS does
  (Q8); no file in the group's archive changes. IAGOS ranks copies of a flight by
  version, then the file's date, then unzipped before zipped; FAAM by core
  version, then revision. [Claude]
- The providers' screening rules for ROMEX, Aeolus, IAGOS and FAAM are
  stated in the variables' `comment`, and LIMS, ROMEX and Aeolus record
  `files_without_data`. [Claude]
- Not MATLAB-equivalent (Q18): `interp_type` "pchip", "spline" and "makima"
  give values only where "linear" does: no extrapolation beyond a profile's
  own values unless `extrapolate=True` (then as linear extrapolation from the
  two end values; MATLAB's `interp1` extrapolates these methods by default,
  and the values had no state), and no bridging across a level with no
  value. [Claude]
- Nadir: a scan is judged against the instrument's nominal width (under half
  or over 1.5 times it: `bad_geolocation`; AIRS 1785 km, IASI 2125 km), not
  against the median of the scans loaded, so a collapsed granule is found
  when loaded alone and no longer stops a healthy granule loaded beside it
  being regridded (Q14). The warning for a swath that cannot be regridded
  names scan widths as a possible cause. [Claude]
- Loads that return nothing although nothing was recorded as missing now
  warn (files read that hold nothing in the requested times, e.g. an ALOMAR
  day without a session, or no file read at all); a missing SABER month is
  reported for a request starting mid-month; IASI reads a day's files from
  every folder layout (a day split between layouts was read in part; files
  in another day's folder are left out), warns of copies of a file in
  several places (`multiple_matches`, one used) and reports a day with no
  file anywhere, also when its day folder exists. The warning of several
  matching files counts days, not files. [Claude]
- A GitHub issue template for bug reports, asking for the output's
  attributes (the call, the package version, the files read). [Claude]
- Files not at their usual path are found through a name index of the data
  folder (the same files): a day of AIRS with no files takes under 1 s
  instead of about a minute. [Claude]
- `lon_range` (limb and nadir loaders) may be given in any longitude
  convention, with any number of turns: (350, 370) is (-10, 10), (170, 190)
  crosses the dateline as (170, -170), and a box 360 degrees or wider, e.g.
  (0, 360), is the whole globe. In 0.6.0, values outside [-180, 180] were
  refused; ranges it accepted select the same data. A `lon_range` that
  is not two finite numbers is refused with a message. [Claude]
- New `data.to_netcdf(ds, path, pack=False, clobber=False)` and
  `data.load_netcdf(path)`: save a Dataset in one of the formats and read it
  back checked. Only valid Datasets are written; times are kept exact
  (`datetime64[us]`); the file is written under a temporary name and renamed
  when complete, so a failed write leaves no file; an existing file is
  replaced only with `clobber=True`. `pack=True` stores temperatures (0.01 K),
  their uncertainties (0.001 K), positions (1e-7 degree) and heights (1 mm) as
  scaled integers. [Claude]

## [0.6.0] - 2026-11-26
- Not MATLAB-equivalent: fixes problems found in review that the MATLAB
  loaders share (Q9-Q17 in `docs/quirks.md`). Use 0.5.1 to reproduce
  MATLAB `get_limbsounders` and `prep_airs_3d`. Output changes: ACE and GNSS
  pressure now in hPa; GNSS returns one copy per occultation, with corrected
  times and positions; nadir positions and cross-track axis recomputed. [Claude]
- Data folders need no year or day folders: ACE, GNSS, planetary-wave, AIRS
  and IASI files not at their usual path are found by name anywhere below the
  dataset's folder (the other readers already searched it). Duplicates of a
  name are warned for nadir loads too. New `docs/data_supply.md`: the files
  each loader reads, their variables, units, fill values and provenance
  (placeholders where not yet documented). Usual layouts give the same files.
  [Claude]
- Tests: the SABER, HIRDLS, MIPAS and SOFIE readers and the AIRS daily-file
  layout now have known-answer tests on small files written by the tests, so
  they run in CI too (before, only where the real data are). [Claude]
- Nadir loads use about 25 % less memory (a regridded AIRS day: 3.4 to 2.6
  GB at peak), with identical results: segments are views, not copies; one
  segment is not copied again; the native temperature is freed once
  regridded; all levels kept means no copy. [Claude]
- `instrument_qc` extended (Q17): HIRDLS values with negative precision
  (mostly a priori, V7 data quality document) are kept and marked
  `a_priori_dominated`; SOFIE temperatures outside the endorsed 15-88 km
  (V1.3 data description) are `instrument_flag`. Default 18-60 km output:
  values unchanged for both; 0.3 % of HIRDLS points marked. [Claude]
- MLS temperatures are screened as the MLS data quality documents prescribe
  (v5.0x and v6.x, identical rules), as `instrument_flag`; new option
  `instrument_qc` (default True) (Q15). The limb ALOMAR reader also finds
  sessions that cross New Year (Q16). Empty regridded nadir results have the
  regridded shape (they concatenate with full ones); AIRS 2-D fill values
  and bad times become NaN, as for 3-D; IASI screen padding for explicit
  granules covers the screen's window. Faster, with identical results: limb
  loads about 2.5 times (the interpolation plan once per load, longitudes
  unwrapped for all profiles at once, each data folder listed once), IASI
  with the default screen about 18 % (quartiles for all levels in one
  sort). [Claude]
- Formats and conversion: a saved file read back with `xr.load_dataset`
  (times as datetime64[ns]) passes `validate`; extras' own dimensions
  (`<name>_dim<k>`) are accepted; an empty planetary-wave result keeps its
  `mode` dimension; `to_profiles` keeps a swath's or series' own pressure and
  temperature uncertainty (it always estimated pressure) and no longer shares
  memory with its input. `help(load_limb_sounders)` (and the other two
  loaders) shows the full documentation. Docs: data products and layouts in
  the README, pip and Windows set-up, the 0.5.1 pin, quality flags not
  applied, reading saved files; stale status lines corrected. CI: Windows
  and Python 3.12, doctests, skip reasons. `pandas` declared (>= 3.0).
  [Claude]
- Regridded nadir swaths (Q14): each value's position is that of the native
  pixels it comes from (new attribute `geolocation`; the regular-grid
  positions were up to 72 km off at the swath edges); the cross-track axis is
  the median of all scans' (one bad scan no longer sets it, and a granule
  hardly depends on what is loaded with it); scans whose width is more than
  20 % from the median cannot be placed; edge columns within half a grid step
  of a segment take its edge value (`extrapolated`); partial granules get
  rows in proportion, so the spacing is that of whole granules; boxes start
  new segments where rows are left out; zero-weight missing values no longer
  remove good neighbours; per-row granule and source row of the truly
  nearest scan. Temperatures change by a median 0.007 K. [Claude]
- Limb and nadir boxes: a profile (or row) needs one point whose latitude
  and longitude are both inside, and a `lon_range` with west > east crosses
  the dateline, e.g. (170, -170); profiles with no position are in no box
  (Q12). Limb: the file's own points are checked before interpolating, so a
  bad point (e.g. 50 K, or a sentinel longitude) can no longer be blended
  into a plausible value with no state (Q13). `additional_vars` that would
  replace the loaders' own variables (e.g. MIPAS `time`, a `temperature` in
  a Misc file, flags) are refused; repeated names are loaded once. [Claude]
- Failures are loud. A data folder that does not exist (data root,
  `datasets.toml`, `file_path` or `misc_path`) raises `FileNotFoundError`
  instead of giving an empty Dataset. One warning per load when files,
  granules or days looked for are missing (`date_warning=False` silences
  it), and when files read hold no values of the main variable (new
  attribute `files_without_data`; e.g. every merged GNSS file from late
  August 2025 on holds no temperature). Refused with a message: a
  `height_range` that leaves no heights; time strings such as "20070101"
  (read by NumPy as a year), empty or NaT times; AIRS/IASI granule numbers
  outside 1-240 or not whole (granule 0 silently gave granule 240 of the
  daily file), repeated granules (now loaded once), `n_cross`/`n_along`
  below 2, spacings <= 0, `lat_range`/`lon_range` outside the globe (nadir,
  as limb); Misc/ACE/GNSS variables of the wrong shape (a short `Temp` was
  padded at the wrong heights in multi-day loads); MLS files without their
  temperature, position, pressure or time fields (silently skipped before).
  Read errors name the file. A folder whose name matches a day's pattern is
  no longer chosen as the day's file. Profiles with one or two levels give
  NaN when interpolated (one level crashed); a HIRDLS file with one profile
  loads, with positions as in the file. IASI records missing days and
  explicitly requested granules when no file is read. netCDF variables with
  several `missing_value`s have all masked. `datetime64` arrays of any unit
  are accepted. Values unchanged otherwise (36 real-data cases). [Claude]
- New dataset attribute `source_versions` (all loaders): each data version
  the files read state, with how many files state it (SABER
  `Data_Product_Version`, MLS and HIRDLS `PGEVersion` and DOI, SOFIE
  `DP_Version`, MIPAS L2 processing version, ACE and ALOMAR from the file
  name, GNSS each processing centre's retrieval version and the merge
  version, planetary-wave files their code version; AIRS and IASI files state
  none). With `file_source`, `original_file_version` gives each file's. A
  warning when the files read state different versions (e.g. SABER 2020: 1
  file 02.07, 12 files 02.08, though every file name says v2.0); not for
  GNSS, whose files always mix centres. Values unchanged. [Claude]
- ACE and GNSS pressure converted to hPa: the files hold atmospheres (ACE)
  and pascals (GNSS), and were returned labelled hPa (Q9). GNSS: profiles
  without positions take their `MetaData` position at every level; JPL
  times, rounded down to the hour in the files, take the occultation id's
  time; the netCDF fill value 9.97e36 becomes NaN (Q10); an occultation held
  by more than one processing centre is returned once, the copy with
  positions and a good time and the finest original resolution (`PTRes`),
  unless the new option `keep_duplicate_occultations` (Q11). The same for
  GNSS planetary-wave files. Changes results against 0.5.1 and MATLAB for
  ACE and GNSS only; every other instrument bit-identical (36 real-data
  cases). [Claude]

## [0.5.1] - 2026-11-26
- Pinned as the last release whose limb and nadir loaders reproduce the
  MATLAB `get_limbsounders` and `prep_airs_3d` (with the differences listed
  in `docs/quirks.md` and `docs/validation.md`). Later releases fix
  problems found in review that the MATLAB loaders share. [Claude]
- Nadir: fill values and impossible times in the AIRS and IASI files (none
  declared as `_FillValue`; census of every file in the group's archive) now become NaN
  instead of being read as data: -999 (30,355 padded AIRS daily-file
  granules), -9999 AIRS positions (missing scans, 1,071 granules), latitude =
  longitude = 0 and zero times (IASI, 357 files with temperatures; one AIRS
  granule), stray pixel times (> 600 s from their scan) and scans more than a
  day outside their file (AIRS 2009 days 193-194). Counts are in the
  variables' `comment`. A missing time is `bad_geolocation`. Scans with a
  missing or out-of-range position (also e.g. IASI latitude -2147.48 on
  2011-06-30), or no valid time, are kept on the native grid and left out of
  regridding (their own segments), which no longer crashes on them; a stray
  pixel time alone does not stop regridding. If nothing can be regridded,
  the native grid is returned with a warning. AIRS granules with no valid
  time, and IASI scans with none (under their estimated granule), are listed
  in `files_not_found` when requested (time-range requests no longer drop
  them silently; padding neighbours are not reported). IASI scans whose first
  pixel's time is bad are placed by their median time, so they are no longer
  lost to a 2000-01-01 granule (e.g. 2011-06-30 granule 40 was missing
  entirely). Everything else bit-identical (974 of 994 real-data cases; the
  rest contain such data). MATLAB `prep_airs_3d` unchanged. [Claude]
- Documentation reorganised and shortened: a quick start and a "What has
  been checked" section in the README, the planned layout and proportionate
  docstring guidance in `CONTRIBUTING.md`, boilerplate removed from module
  docstrings; stale statements corrected (limb Validation names the current
  MATLAB reference; AIRS 2-D listed as implemented; IASI's MATLAB test
  described; `outside_physical_range` described as > 400 K at any height for
  nadir data, as the code does; `data_formats.md` section 6.2 brought up to
  date; MATLAB's IASI fill-in also covers NaNs in the files). New
  `docs/validation.md`: every check against MATLAB and real data, including
  the nadir sweep at 0.4.1. `time_handling` explained with examples. Links
  to the MATLAB code and the Wright and Hindley sampler. No code changes
  apart from the text of one state description.
  [Claude]

## [0.5.0] - 2026-11-26
- New loader `obs.load_time_height` and format "time_height" (version 1):
  ground-based [time x level] series at one site. First instrument: the
  ALOMAR lidar, on its own heights (one 0.15 km grid holds every session's
  heights exactly; no interpolation), with `temperature_uncertainty` from
  the files (kind UNVERIFIED), `session`, and rows selected by their own
  time, including sessions that started up to a year before (they last up
  to 8 days). Same values and rows as `load_limb_sounders(..., "ALOMAR",
  original_z=True)` on 34 real dates. Wind variables are defined for radars
  (no reader yet). [Claude]
- `data.to_profiles` also converts time_height Datasets (one profile per
  time, pressure estimated from height). [Claude]
- `validate`: a present `<variable>_uncertainty` is checked in every format
  (dimensions, units, type, `comment`, named in `ancillary_variables`, NaN
  where the variable is). Compatible: no earlier output had one. [Claude]
- `load_limb_sounders(..., "ALOMAR")`: a UserWarning pointing to
  `load_time_height`; values unchanged. [Claude]

## [0.4.1] - 2026-11-25
- IASI: temperatures of exactly 100 K, the retrieval's lower bound (the files
  never go below it, and it fills whole bad profiles), are now
  `outside_physical_range` and removed, whatever screen is used (2010-07-01:
  30,805 points in 6,467 profiles). Limb and AIRS unchanged (MLS has a few
  values at exactly 100 K, kept as MATLAB). [Claude]

## [0.4.0] - 2026-11-25
- One set of data-state rules for both loaders and `to_profiles`
  (`docs/design/data_formats.md` section 6.3), checked by the new
  `tests/test_states_conformance.py`. Limb: a NaN between a profile's first
  and last value is now `missing`, not `no_observation`. Nadir: points
  outside a segment's own coverage get `extrapolated` (with `extrapolate`).
  Values unchanged. [Claude]
- New dataset attributes in both formats: `preprocessing` (what was done to
  the files before loading; `data` is then "preprocessed": the GNSS files,
  pre-interpolated by C. Wright, and AIRS 3-D loads from the daily files, not
  the granule files) and `heights`. Written by both loaders; not required by
  `validate` in format version 1, so older files stay valid. [Claude]
- Nadir: `source_variable`/`comment` attributes from the readers' record, as
  for limb; `state_counts` covers every data variable. [Claude]
- README: real status, both loaders, and a validation-status section;
  `docs/usage.md`: state table, "same option, different behaviour". [Claude]
- `to_profiles` keeps the file provenance of a swath loaded with
  `file_source=True` (`source_file` over profiles and levels, `source_row`
  per profile, `original_files`), lists `source_profile` as `not_provided`,
  and keeps the swath's reason for other absent variables. [Claude]

## [0.3.6] - 2026-11-25
- `load_limb_sounders`: pressure estimated from height is marked `derived`
  point by point, and `origin` ("derived", "mixed", "retrieved") goes by the
  profiles in the output, not the files read; with `extrapolate=True`, points
  outside a profile's own heights have the `extrapolated` state. Values
  unchanged. [Claude]

## [0.3.5] - 2026-11-25
- New usage guide, `docs/usage.md`: loading limb profiles and nadir swaths,
  times, formats, data states, availability and saving. Loader docstrings
  brought up to date (IASI screen, segment rule). [Claude]
- `load_limb_sounders` output is now in the common "profile" format: a state
  flag (`<variable>_flag`) and an `origin` for each data variable, and the
  attributes `format`, `format_version`, `product`, `characterisation`,
  `availability` and `state_counts`. Values are unchanged (checked on real
  data for eight instruments). The profile format accepts float64 data
  variables. [Claude]
- Shared loader helpers (time rules, load record, file choice, option checks,
  range check, load attributes) moved into `obs/_common.py` and used by both
  `load_limb_sounders` and `load_nadir_sounders`; outputs unchanged. [Claude]
- Faster nadir regridding: `swath.regrid` finds cells and weights once per axis
  and applies them to every field, level and flag (in blocks), replacing
  scipy's interpolator; vertical interpolation onto shared heights is one
  array operation; data states are carried by OR-ing the flags of the points
  used (new `flags=` in `swath.regrid`, `swath.interpolate_level_flags`)
  instead of interpolating an indicator per state. A regridded day: AIRS
  27 s -> 12 s, IASI 96 s -> 23 s and 4.6 -> 2.8 GB peak. Results identical
  except times, which differ by up to 31 microseconds (datenum rounding).
  [Claude]
- `load_nadir_sounders`: AIRS 2-D (`product="2d"`): L. Hoffmann's granule files,
  brightness temperature in four channel groups (`channels=` to choose), with
  the files' perturbations and variances as derived variables. Readers and
  data folders can now differ by product. [Claude]
- `load_nadir_sounders`: 2-D products (brightness temperature, no levels,
  one or several channels) handled by the core; no 2-D reader yet. [Claude]
- New `data.to_profiles`: a 3-D swath as profiles (profile format), with
  pressure estimated from altitude and marked derived. [Claude]
- New `data` package (proposal, format version 1): the common "swath" and
  "profile" formats, a registry of data states (why a value is absent, or
  what kind of value it is) recorded per variable as CF flags, an
  `availability` record for variables that do not exist in a Dataset, and
  `data.validate`. See `docs/design/data_formats.md`. [Claude]
- New `swath` module: distances across and along a swath, regridding onto a
  regular distance grid (with the dateline unwrap) and the regular vertical
  grid; port of the regridding in the MATLAB `prep_airs_3d`, matching it on
  synthetic swaths (within 1e-9). [Claude]
- New `solar` module: solar zenith angle and the AIRS day/night retrieval
  switch (port of `which_airs_retrieval.m`). [Claude]
- New `obs.load_nadir_sounders` (preliminary; AIRS 3-D): nadir-sounder swaths
  in the swath format, port of the MATLAB `prep_airs_3d` without its
  detrending; continuous swath with granule and segment tracking, data states,
  optional day/night, native geolocation and file source. Matches the MATLAB
  reference outputs for every AIRS case (within 3e-11 degrees, 1e-12 K,
  4e-10 days; load-only bit-identical). AIRS added to `datasets.toml`.
  [Claude]
- `obs.load_nadir_sounders`: IASI 3-D (orbit files, 6-min pseudo-granules,
  every file overlapping a granule; files without temperature skipped and
  recorded). Outlier screens are swappable (`screen=`: a name, settings or a
  function; recorded in the `screen` attribute): IASI uses a rolling 10-min
  window, day and night separately, 5 x IQR, with data padded so flags do not
  depend on the request; AIRS has none; MATLAB's pooled screen is kept.
  Screened points are NaN and flagged, never refilled. Matches the MATLAB
  reference (with the pooled screen) wherever Python has a value. IASI added
  to `datasets.toml`. [Claude]
- Design notes for the nadir-sounder loader and the data formats
  (`docs/design/`). [Claude]
- `tests/matlab/sweep/`: a by-hand check of `load_limb_sounders` against the
  MATLAB `get_limbsounders` on many dates (every instrument and year with
  data; first run 2026-11-25: 1420 calls, all identical or within stated
  last-bit tolerances). Not run by `pytest` or CI. [Claude]
- `tests/test_limb_matlab.py`: four more MATLAB reference cases found by the
  sweep (MLS heights kept, ALOMAR heights to 120 km, SABER `dx`, an MLS day
  with v05 and v06 files), with their stated tolerances; new reference file
  (the 33 earlier cases bit-identical). [Claude]

## [0.3.4] - 2026-11-25
- `load_limb_sounders` needs about a third less memory at its peak (e.g.
  30 days of HIRDLS: 3.05 GB -> 1.97 GB, for 0.65 GB of output): source
  indices are made only when `file_source=True`; no copy when the time
  selection keeps every profile; days are freed as they are stacked;
  inputs are freed once interpolated; outliers and the height range are
  masked in place. Outputs unchanged (identical in 16 real-data cases and
  the MATLAB reference tests). [Claude]
- `profiles.concat_profiles` takes `consume`, and `clip_to_height_range`
  and `mask_points` take `copy`, to allow this; defaults unchanged. [Claude]
- HIRDLS: an unknown `additional_vars` name now raises `KeyError` (it gave
  a misleading size error, or NaN with `ignore_non_modal`). [Claude]

## [0.3.3] - 2026-11-25
- `load_limb_sounders`: a clear error for `time_range` strings that are not
  real dates, e.g. "2022-01-34" (MATLAB's datenum would carry it over to
  2022-02-03): the message gives that date and `matlab_time.make_datetime`.
  [Claude]
- Test that SOFIE `Time_UT` is in hours (its files say "msec"). [Claude]
- Documentation: R3 (log-pressure interpolation) now cites eq (33b) of the
  U.S. Standard Atmosphere 1976, checked against the document, instead of
  an unchecked textbook reference; notes the small error from interpolating
  in geometric rather than geopotential height (about 5e-6 for 1 km
  levels). [Claude]
- `load_limb_sounders`, MLS: when several files match a day (e.g. v05-04
  and v06-04, as for 155 days of 2026 in the group's MLS folder), the newest
  version is now used, not the first in name order (Q8; the same change in
  the MATLAB `module_load_MLS`). Results for days with one file are
  unchanged, bit for bit.
  [Claude]
- `load_limb_sounders`: a warning, and the output attribute
  `multiple_matches`, when more than one file matches a day (any
  instrument). [Claude]
- `load_limb_sounders`: new output attributes recording the load:
  `atmosgw_curate_version`, `options` (the call's arguments, JSON),
  `files_read` and `files_not_found`; and, on each variable,
  `source_variable` (its name in the files) and a `comment` where values
  are estimated or corrected (e.g. pressure from height). Data unchanged.
  [Claude]

## [0.3.2] - 2026-11-25
- Documentation: Q5 is now fixed on the MATLAB side (`wildcardsearch.m`
  clears `regexpdir`'s persistent root before each search), so MATLAB and
  `readers.find_files` agree. No change to this package's code or results.
  [Claude]

## [0.3.1] - 2026-11-25
- `geodesy.haversine`: nearly antipodal points (within about 1e-7 degrees)
  now give half a great circle instead of NaN (Q4); the same fix in the
  MATLAB `nph_haversine` and `nph_haversine_mars`, which stopped with an error
  there. All other results unchanged, bit for bit. [Claude]

## [0.3.0] - 2026-11-25
- `atmosphere.height_to_pressure` and `pressure_to_height` now implement the
  U.S. Standard Atmosphere 1976 (Q1-Q3), as the rewritten MATLAB `h2p` and
  `p2h`: the standard's equations up to 86 km and log-pressure interpolation
  of its Table I from 86 to 149 km, valid from -5 to 149 km (NaN outside).
  Constants and table values checked against the document. The old method
  (isothermal layers between seven pressures, geopotential heights used as
  geometric) was off by up to 15% in pressure at 60 km, and 1.1 km in height.
  Effects in `load_limb_sounders`: MLS heights move (up to 0.4 km near the
  stratopause, more above), so MLS temperatures on the height grid change by
  up to 10 K; pressures computed from height change (ALOMAR, Misc and PW
  files). Other instruments are unchanged. `pressure_to_height` now always
  computes in double precision (float32 MLS pressures were computed in single
  precision). MATLAB reference outputs regenerated. [Claude]

## [0.2.0] - 2026-11-25
- `load_limb_sounders`: pressure is now interpolated to the height scale in
  log(pressure), not linearly in height (Q6, fixed the same way in the MATLAB
  `get_limbsounders`). Linear interpolation overestimated pressure between
  levels: on the MATLAB test dates by up to 11% for MIPAS (median 1.2%), 1.9%
  for MLS, 0.5% for ACE, 0.12% for HIRDLS, 0.09% for SABER and 0.02% or less
  for SOFIE, GNSS and ALOMAR. Only `pressure` changes, and only when
  interpolating (not with `original_z`, nor with `nearest`, `next` or
  `previous`). The MATLAB reference outputs were regenerated from the fixed
  MATLAB. [Claude]

## [0.1.0] - 2026-11-25
- `load_limb_sounders` checked by comparing its outputs with
  the MATLAB `get_limbsounders` (SABER, HIRDLS); README and docstring
  updated to say so. [Claude]
- `load_limb_sounders(verbose=True)` now prints a line as each variable is
  interpolated, so long loads are not silent. [Claude]
- `load_limb_sounders`: the source indices are no longer interpolated when
  `file_source` is False (they were discarded afterwards), cutting
  interpolation time by about 2/7; results unchanged, bit for bit. [Claude]
- `profiles.interpolate_profiles`: linear, nearest, next and previous
  interpolation now handle all profiles at once (results unchanged, bit for
  bit); `load_limb_sounders` is now faster than the MATLAB original in every
  reference case. [Claude]
- ALOMAR: each day's own heights are now used (Q7). The first day's heights
  of a yearly file were used for every day, placing much of 2007 (from
  2007-05-14) 0.15 km too high. Fixed the same way in the MATLAB
  `module_load_ALOMAR.m`; the MATLAB reference cases are unchanged. [Claude]
- `load_limb_sounders`: added the MLS, MIPAS, SOFIE and ALOMAR readers; the
  port now covers every instrument except AIRS and IASI, and matches all 33
  MATLAB reference cases (11 bit for bit in every field; otherwise HIRDLS
  positions within 7.1e-14 degrees and pressure computed from height within
  4.9e-16 relative). [Claude]
- `atmosphere.pressure_to_height`: float32 input is computed in single
  precision, as MATLAB does (needed for MLS). [Claude]
- `load_limb_sounders`: added the HIRDLS and SABER readers. They match the
  MATLAB reference outputs for all 9 HIRDLS and SABER cases of 2007-01-01/02:
  SABER bit for bit; HIRDLS bit for bit except latitude and longitude (within
  7e-14 degrees, from the geolocation correction's trig functions). Added
  `readers.read_hdf5` and `readers.read_netcdf` (as the MATLAB `nph_getnet`).
  Adds `h5py` and `netCDF4`. [Claude]
- Added `atmosgw.curate.obs.load_limb_sounders` (port of the MATLAB
  `get_limbsounders`, in progress): the core, and the ACE/GNSS/Misc,
  planetary-wave and sampler readers. Matches the MATLAB reference outputs for
  all 14 synthetic cases (bit for bit, except pressure computed from height,
  within 4e-16 relative). The other instrument readers are still to come.
  [Claude]
- Added `atmosgw.curate.profiles` (join, select, interpolate, clip and mask
  [profiles x levels] data) and `atmosgw.curate.readers` (`find_files`,
  `read_mat`). Adds `mat-io`. [Claude]
- `matlab_compat.interp1`: linear interpolation between two equal values now
  returns exactly that value, as MATLAB does. [Claude]
- `docs/quirks.md`: added Q5 (a deliberate difference in file searching) and
  Q6 (pressure interpolated linearly in height). [Claude]
- Python 3.11 or later is now required (needed by the MATLAB file reader
  mat-io; Python 3.10 reached end of life in October 2026). The `tomli`
  dependency is no longer needed. [Claude]
- Added `atmosgw.curate.matlab_compat`: MATLAB-compatible `interp1`, `unwrap`
  and `wrap_to_pi`, checked against MATLAB R2024b output. Adds `scipy`.
  [Claude]
- Added `atmosgw.curate.atmosphere`: `height_to_pressure` and
  `pressure_to_height`, faithful ports of the MATLAB `h2p` and `p2h`, with
  their known limitations listed in `docs/quirks.md` (Q1-Q3). [Claude]
- Added `atmosgw.curate.geodesy`: spherical `haversine` (port of N. Hindley's
  `nph_haversine`), `azimuth`, `reckon` and `km2deg`, matching MATLAB.
  [Claude]
- Added `paths.dataset_dir()` and `paths.reference_dir()`: dataset folders
  default to `datasets.toml` and can be overridden in the settings file.
  [Claude]
- Added `docs/theory/relations.md` (physical relations and their sources) and
  `docs/quirks.md` (MATLAB behaviour kept for now, to fix later). [Claude]
- Added `atmosgw.curate.paths.local_data_dir()`: finds the data root from an
  argument, the `ATMOSGW_DATA` environment variable or a settings file,
  replacing hostname-based lookup. Adds `tomli` (Python 3.10 only). [Claude]
- Added `uv.lock`; CI now tests both the locked versions and the newest
  allowed versions. [Claude]
- Copyright holder in `LICENSE` is now Corwin Wright and the University of
  Bath. [Claude]
- Added `.gitattributes` pinning line endings (LF for text, CRLF for MATLAB
  and Windows scripts, no conversion for data files). [Claude]
- Added `atmosgw.curate.matlab_time`: MATLAB-compatible `datenum()` (with
  MATLAB's carry-over of out-of-range values), `make_datetime()`,
  `datenum_to_datetime()` and `datetime_to_datenum()`. [Claude]
- Added numpy and xarray (>= 2025.1.2, for non-nanosecond times) as
  dependencies. [Claude]
- Added CONTRIBUTING.md (contributor guidelines). [Claude]

## [0.0.1] - 2026-11-23
- Initial skeleton: `atmosgw` namespace package with the `atmosgw.curate`
  subpackage, packaging, licence, citation file, tests and CI. No scientific
  code. [Claude]
