# Changelog

All notable changes to this package. Versions follow semantic versioning;
the package stays at 0.x until the first stage is complete and checked.


Frozen on 2026-12-05: changes are recorded in the Git log from then on (no releases).

## [Unreleased]
- [Claude] Docs: relation IDs carry the package prefix, `[S-R1]` to `[S-R10]` (were `R1` to
  `R10`; earlier entries below keep the old IDs), as atmosgw-curate's `[C-R1]` onward.
- [Claude] Docs: known limitations collected in `docs/limitations.md` (linked from the
  README); GNSS added to the README's instrument table; bundled data files and their
  origins listed in `docs/characterisations.md`; stale upgrade options, open questions
  and CI description corrected.
- [Claude] AIRS stage 2 (needs `atmosgw-curate` 0.12.0): sampled 2-D values named `temperature`;
  3-D outputs keep `temperature_simple` and the weight fractions; automatic node counts for
  nadir plans (`fine_grid_tolerance` as for limb); AIRS sources completed.
- [Claude] Changed: required `atmosgw-curate` 0.11.0 (was 0.10.0; now 0.12.0, above). The sampler is
  unchanged, but `load_nadir_sounders` now loads AIRS 3-D at 20-60 km by default
  (`height_range=(0, np.inf)` for all levels), so default-loaded swaths have fewer levels.
- [Claude] Changed: AIRS 3-D vertical widths are interpolated bilinearly in latitude and day of
  year (cyclic) from the resolution table, instead of taken from the nearest cell, which put
  steps of about 1 K in the sampled field at every multiple of 10 degrees latitude.
  `nadir.fwhm_from_table(..., nearest=True)` keeps MATLAB's rule for the comparison.
- [Claude] Added: the slant-column method for AIRS (`method="column"`, `sample_column`, the
  default for nadir plans). Each footprint's slanted horizontal average is
  computed once per altitude and shared by its levels or channels. It equals
  the direct method to rounding (5e-12 K on ERA5). ERA5 granule: 2.7 min (3-D)
  and 1.8 min (2-D), down from 21 and 9 min (`docs/validation.md`).
- [Claude] Changed: the nadir nodes' horizontal stencil is computed once for the
  block request and the values (`layer_stencil`); results bit-identical, 25-30 %
  faster.
- [Claude] Added: AIRS 3-D (retrieved temperature) and 2-D (channel groups 4mu,
  15mu_low, 15mu_high), stage 1. `sample_model` takes native swaths from
  `load_nadir_sounders` and returns native swaths that
  `grid_nadir_sounders(model, like=obs_g)` grids. Blobs slant along the line of
  sight (straight line, spherical Earth), footprints grow off nadir (13.5 km to
  22.3 x 40.9 km), 3-D vertical widths and 2-D kernels per footprint
  (characterisations `airs-3d.toml`, `airs-2d.toml`, tables made by
  `characterisations/make_airs_tables.py`). Factored,
  table and MATLAB mode refuse nadir plans.
  New characterisation key `vertical_kernel` ("across_line_of_sight", the
  default, added to the limb files; limb results unchanged, bit for bit).
  `GriddedField.evaluate_layers` for nodes sharing a pressure per level.
- [Claude] Added: GNSS radio occultation characterisation `gnss.toml` (250 km along, 1.2 km across and vertical, as Model-Sampling; checked against Kursinski et al. 1997; line of sight from the file's `Azim`).
- [Claude] Fixed (behaviour change): MLS cross-track width is now 6 km below
  12 km, rising to 12 km at 16 km and held above, as the MLS v5.0x Data
  Quality Document states (Sect. 3.22: 6 km field of view in the troposphere,
  12 km in the stratosphere and above). It was 6 km up to 55 km (a misreading
  carried over from Model-Sampling). Characterisation id now
  `MLS-TEMPERATURE-gaussian/2`. The MATLAB-matching mode, which takes its
  widths from the track files, is unchanged. The vertical widths were checked
  against the document's Table 3.22.1 and agree; its pressures are now placed
  at US Standard Atmosphere 1976 altitudes (they came from an older `p2h`:
  0.1 to 1.2 km off below 65 km, up to 5.4 km at the top).
- [Claude] Docs: all 138 rows of the L137 coefficients checked against
  ECMWF's table (b identical, a within 5e-6 Pa, the file's rounding).
- [Claude] Changed: requires `atmosgw-curate` 0.10.0 (was 0.9.0), which adds
  the Parameter Engine (`wave_parameters`) and imports from `atmosgw.curate`
  directly. Additive only: the sampler is unchanged.
- [Claude] Changed (behaviour change): limb sampling now at native levels, then
  gridded like the observations. With `atmosgw-curate` 0.9.0 (now the pinned
  dependency), whose `load_limb_sounders` returns native levels,
  `sample_model` samples those levels and
  returns them in the same native format, which
  `grid_limb_sounders(model, like=grid_limb_sounders(obs))` grids with the
  observations' settings (and refuses a model sampled elsewhere). Against
  sampling at the gridded positions, ERA5, 2007-01-01: 0.042 K rms (HIRDLS),
  0.011 K (SABER), 0.13 K (MLS; largest 1.1 K near the stratopause)
  (`docs/validation.md`, `docs/quirks.md` Q12). No code change in the sampler;
  tests, validation scripts and documentation follow the new workflow (the
  stage 4 scripts grid the observations, as their recorded runs). The
  MATLAB-matching mode is unchanged.
- [Claude] Fixed: the observation flags the sampled output keeps
  (`pressure_flag`) now carry only the "no value" states (removed as bad,
  missing, no_observation ...) and `derived` (a pressure estimated from height
  stays flagged); other qualifiers such as `a_priori_dominated` or `filled`
  are cleared, because the gridder spreads every point's
  states to all variables and put them on the gridded model temperature (30
  HIRDLS points, 2007-01-01). The gridded model is still NaN exactly where the
  gridded observations are.
- [Claude] Documentation trimmed again (about 13,500 to 10,300 words); the
  validation record is now tables and short bullets.
- [Claude] Changed (breaking rename): `sample_model(route=...)` is
  `sample_model(method=...)` ("auto", "direct", "factored", "table"); `options`
  records `method` and `method_used` (were `route`, `route_used`); the automatic
  fine-grid report's `check_route` is `check_method`. A method is how the same
  value is computed; `mode` ("default", "matlab") remains what is computed.

## [0.2.0] - 2026-12-03
- [Claude] Documentation trimmed (about 44 % shorter); the README lists the
  differences from the MATLAB sampler.
- [Claude] The model readers (`open_model`, `open_era5`, `open_jawara`,
  `open_jra3q`, `open_merra2`) accept the observations or a plan as
  `time_range`: the span of their valid times (`open_era5(obs)`).
- [Claude] Changed (behaviour change): `sample_model`'s `route` defaults to
  `"auto"` (factored where valid, else direct; was `"direct"`). The result is
  the same to rounding (the routes agree to 1e-10 K in the tests); `options`
  records `route` "auto" and the route used.

## [0.1.0] - 2026-12-03
- Repository created.
- [Claude] First stage: limb-sounder sampling with Gaussian weighting volumes.
  Instrument files for HIRDLS, SABER and MLS in `characterisations/`; sampling
  plans; analytic plane-wave fields and regular fixed-level gridded fields; three
  routes that agree to rounding (direct, factored, weight table); output as an
  `atmosgw-curate` profile dataset. Checked so far on analytic waves and one day
  of HIRDLS geometry (see `docs/validation.md`); not yet compared with the
  MATLAB sampler.
- [Claude] MATLAB-matching mode (`sample_model(..., mode="matlab")`,
  `atmosgw.sample.matlab`): reproduces the MATLAB sampler node by node for
  comparison with MATLAB reference outputs; agrees with the committed MATLAB
  fixture to 1e-4 K (blobs and kept nodes bit-identical). `make_plan` gains
  `lon_mean="arithmetic"` (MATLAB's longitude mean in the `track_offset` rule).
  Against the larger MATLAB references (synthetic and ERA5, 2007-01-01) the
  mode agrees to 9e-4 K with identical NaN patterns (repeated after the
  arithmetic corrections below, with the same result).
  Only double-class tracks are verified against full sampler output (the
  fixtures' tracks are double); the single-class arithmetic (colon, mixed
  single and double operations, `normpdf`, `reckon`, `cumsum`, the rotation,
  `round`, `log10`) is verified function by function against a second fixture
  (`tests/sample/data/matlab_arithmetic_fixture.mat`), which settled the rules (a
  single with a double is computed in double and rounded once; comparisons are
  exact; `reckon` works in single) and changed `_compat.py` and `matlab.py`
  accordingly. `keep_nodes` limits the total stored values (2e7) instead of the
  number of measurements and no longer stores the whole-blob weights unless
  `keep_full_weights=True`; `vertical_measure="height"` replaces a monkey patch
  in the comparison script (`benchmarks/compare_default_with_matlab.py`);
  `plan_to_track(weight_rule=...)` says whether a width is single-valued or a
  double; files are read with MATLAB's classes.
- [Claude] Stage 3, part one (synthetic data only): lazy block reads and a memory
  budget. `GriddedField` holds its values by reference (NumPy array, netCDF4
  variable, file-backed `xarray.DataArray`, any sliceable object; `axes=` names the
  stored order) and reads contiguous blocks (`read_block`, `block_request`) with a
  small cache; every route reads only the block its batch touches. New
  `memory_budget` (bytes, default 1 GiB) on `sample_direct`, `sample_factored`,
  `build_weights`, `apply_weights` and `sample_model`, with `MemoryBudgetError`;
  `batch_points` is now optional and defaults to a size derived from the budget.
  A model larger than the budget is sampled within it (`tests/sample/test_lazy.py`).
- [Claude] Hybrid and stored-pressure vertical coordinates (`HybridLevels`,
  `StoredPressure`): the field is interpolated vertically within each column and
  then horizontally (R7); the factored route and the weight table handle them (R8),
  with rows that depend on the surface pressure flagged and refused for a different
  one (R9). The weight table stores the centre value as a sparse row (`point_w`)
  instead of stencil arrays, and `WeightTable.dependent`, `.dependence` are new.
- [Claude] `time="linear"`: linear interpolation in time of the sampled values,
  each bracketing step with its own vertical geometry (R10); new outputs
  `model_time_before`, `model_time_after`, `model_time_fraction`.
  `"nearest"` stays the default and unchanged.
- [Claude] Stage 3, part two: model readers `open_model`, `open_era5`,
  `open_jawara`, `open_jra3q`, `open_merra2` and `from_dataset` (`fields/readers.py`):
  lazy, spanning daily files, with the L137 coefficients as package data
  (`fields/data/ecmwf_l137.txt`, nine rows checked against ECMWF's table).
  ERA5 in both file layouts with the real surface pressure (default) or the
  MATLAB loader's fixed one (`surface_pressure="matlab"`, `as_matlab_model`);
  `open_era5(variable="u")` for reuse of a table. Checked on synthetic files in
  every layout and on 2007-01-01 against HIRDLS and SABER geometry; the ERA5 arrays
  equal the MATLAB reference's (identical) and the matching mode fed from the reader
  reproduces its `T` to 7.9e-4 K. Fixed a wrap of the surface-pressure block over
  the dateline (`Hyperslab.read`). `tests/sample/test_matlab_reference.py` now defaults to
  every 100th profile (was 10).
- [Claude] `benchmarks/stage3_benchmark.py` (lazy ERA5, factored route and table
  reuse on a second variable) and `benchmarks/era5_surface_pressure_difference.py`
  (real against fixed surface pressure, HIRDLS 2007-01-01: rms 10.9 K below 12 km,
  0.99 K at 12-18 km, 2.2e-4 K at 18-30 km, exactly 0 above 30 km).
- [Claude] Stage 3 review fixes: `build_weights` with a `fixed_mask` and the
  factored route's fallback to the direct route now stay within `memory_budget`
  (with a 64 MiB budget the traced peak was 799 MiB and 204 MiB; now 42 and
  22 MiB; `tests/sample/test_budget_adverse.py`); the surface-pressure area scanned to
  choose levels is bounded by the block share. A missing (NaN) surface pressure
  now leaves the levels with b == 0 in every route (before, the routes could
  disagree). Linear time at a fraction of exactly 0 or 1 uses only that step.
  Model blocks are always copies; `clear_cache()` after changing a backing array
  in place. Weights are tested with `!= 0` rather than `> 0`. The readers check
  the units of the pressure variables.
- [Claude] Stage 4: sensitivity study (`benchmarks/sensitivity_analytic.py`,
  `sensitivity_era5.py`, `sensitivity_era5_analyse.py`; results in
  `docs/validation.md`). Changed (behaviour change): node counts and extent now
  default to the instrument's own values, from a new optional `[sampling]` table
  in the characterisation files (carried by the plan; `plan.sampling_settings`):
  HIRDLS (49, 7, 31), SABER (49, 9, 31), MLS (49, 5, 121), all at 4 sigma, were
  (33, 9, 61). They meet 0.1 % of the amplitude on analytic waves down to a
  1.5 degree grid and 0.01 K rms / 0.1 K largest on ERA5. `nodes` and
  `extent_sigma` now default to None in `sample_direct`, `sample_factored`,
  `build_weights` and `sample_model`; an explicit value still wins;
  `DEFAULT_NODES` is the fallback for files without the table. MLS added to the
  real-data tests; a `limb_pairs` test on sampled waves. On GEOS 3 km the SABER
  default exceeds the ERA5 target (0.015 K rms) and HIRDLS is at it: km-scale
  models need about twice the horizontal counts (`benchmarks/sensitivity_geos.py`).
- [Claude] Changed (behaviour change): node counts are chosen automatically by
  default (`nodes=None` or `"auto"`; `autonodes.choose_nodes`, exported): a 2 %
  subsample (300 to 2000 measurements) is sampled at the instrument's starting
  counts and with each axis refined to 2n - 1, and axes are refined until the
  estimated error is within `node_tolerance` (default 0.01 K rms, 0.1 K
  largest). Every route gets the same counts. Recorded in
  `options["node_choice"]` (`sample_model`) and `settings["node_choice"]`
  (weight table). Explicit counts are used as given. On GEOS 3 km HIRDLS and
  SABER are refined to (97, 13, 31) and (97, 17, 31). Verified counts are then
  reduced while the result stays within half the tolerance of the verified
  one (`coarsen_margin`), each axis to no less than a quarter of its count,
  and the reduction is confirmed on a second, disjoint subsample against the
  full tolerance (else the verified counts are used); on ERA5 the counts fall
  several-fold (HIRDLS to (13, 3, 21) and (13, 3, 11) on two days), every
  true error within the tolerance (the first subsample's bound was exceeded
  by up to 1.4 times, for MLS).
- [Claude] Stage 5: plans and weight tables saved to and loaded from netCDF-4
  (`save_plan`, `load_plan`, `save_weights`, `WeightTable.save`, `load_weights`;
  `files.py`), exactly (bit-identical arrays). A table file carries its plan,
  checked against the recorded plan hash, and the second step of a linear-time
  table. `make_plan` now copies the observation variables the output keeps into
  the plan (`observation_<name>`, `plan.OBSERVATION_KEEP`), and `sample_model`
  accepts a plan in place of the observations (characterisation `None` means the
  plan's own), giving the same output. README and `docs/usage.md` completed.
- [Claude] Changed (behaviour change): HIRDLS is 200 km along the line of sight
  (was 150 km, MATLAB's value), after Wright and Hindley (2018), Sect. 2.4; the
  characterisation id is `HIRDLS-TEMPERATURE-gaussian/2`. The MATLAB-matching
  mode is unaffected when fed MATLAB's tracks. Size of the change:
  `docs/validation.md`, "Release 0.1.0".
- [Claude] Tidy-up: `geometry.py`, `quadrature.py` and `templates.py` merged into
  `blob.py` (same functions; imports from `atmosgw.sample` unchanged);
  `benchmarks/` renamed `validation/`, and the one-off scripts
  `stage1_milestone.py`, `stage3_benchmark.py` and `benchmark_direct.py` removed
  (their results stay in `docs/validation.md`).
- [Claude] Changed (renames, no change of values), after Wright and Hindley
  (2018), Appendix A: the counts `nodes` are `fine_grid` (also
  `choose_fine_grid`, `fine_grid_required`, `fine_grid_tolerance`,
  `fine_grid_choice`, `DEFAULT_FINE_GRID`, module `auto_fine_grid`, the
  `[sampling]` key `fine_grid`, report key `verified_fine_grid`); the MATLAB
  mode's `fine_grid` (spacings) is `fine_spacing` (`FINE_SPACINGS`);
  `sigma_along`/`sigma_across`/`sigma_vertical` are `sigma_x`/`sigma_y`/`sigma_z`
  and the per-axis keys of the automatic choice are x, y, z;
  `line_of_sight_azimuth` is `horizontal_viewing_angle` (alpha);
  `view_zenith_angle` is `vertical_viewing_angle`, now the paper's beta from
  nadir (90 for limb sounders, was 0; the MATLAB mode converts it to MATLAB's
  `ViewAngleZ` = 90 - beta); `temperature_point` is
  `temperature_simple` (the single-point approximation). The characterisation
  files keep `along`, `across`, `vertical`. `docs/usage.md` maps the package onto
  the paper's OIF, MIF and core; `docs/quirks.md` records three places where the
  paper and the MATLAB code differ (time, weight cut, vertical viewing angle).
- [Claude] Changed (behaviour change): the provisional default vertical node
  count is 61, was 13. With 13 nodes the default route differed from a converged
  calculation by 0.19 K rms (up to 3.2 K) for MLS on ERA5; 0.007 K rms for HIRDLS
  and SABER (the reference was (65, 17, 61), so part of the 13-node difference is
  also horizontal). Changing the horizontal counts from (33, 9) to (65, 17) at 61
  vertical nodes changes the result by 4e-3 K: that is horizontal convergence only.
  Against 121 vertical nodes, 61 differ by 0.0007 K rms (HIRDLS), 0.0004 K
  (SABER) and 0.026 K (MLS, up to 0.38 K): MLS is not yet converged in the
  vertical. 61 vertical nodes cost about 4.7
  times more than 13 in the direct route and in the size of the weight table.
