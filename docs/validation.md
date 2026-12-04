# Validation record

Evidence, stage by stage. Details of each check are in the named test; this file keeps the headline result and tolerance. Environment: Linux x86-64 (eepc-0184), Python 3.12.4, numpy 2.5.5, scipy 1.18.1, xarray 2026.9.0, netCDF4 1.7.5, `atmosgw-curate` v0.8.0 interfaces.

HIRDLS results below used `HIRDLS-TEMPERATURE-gaussian/1` (150 km along the line of sight, MATLAB's value). From 0.1.0 the file is `/2`, 200 km (Wright and Hindley 2018, Sect. 2.4); see "Release 0.1.0". MATLAB comparisons take MATLAB's widths from its tracks and are unaffected.

## Stage 1 (2026-12-02)

119 tests passed, 0 skipped; `ruff check .` clean; doctests 6 passed, 4 skipped (need observation files).

- **Quadrature and geometry** (`tests/test_blob.py`): weights sum to 1 within 1e-14; `fine_grid_required` meets the alias bound of R2 and the next smaller odd count does not; a node at +X lies at bearing A and at +Y at A - 90 to 1e-6 degree at 100 km.
- **Plane waves against the exact Gaussian response** (`tests/test_engine_analytic.py`, R1): direct method, 5 azimuths, 4 waves, nodes from `fine_grid_required` (eps = 1e-7), extent 6 sigma. Largest error 1.9e-8 of the amplitude (tolerance 1e-5; expected alias bound 1e-7, truncation 2e-9); point value equals the wave to 1e-9 K.
- **Oblique-wave geometry** (same file): blob 150 x 20 km FWHM, response 0.73597 true and sampled (1e-4 required). Mirrored azimuth (0.33176 or 0.38102) and swapped axes (0.44188) each differ by more than 0.29 (0.05 required), so such errors would fail. A blob displaced 20 km from the wave's reference point gets the centre's phase to 3e-6 of the amplitude (tolerance 1e-4: sphere against tangent plane).
- **Gridded fields** (`tests/test_gridded.py`): interpolation agrees with `scipy.interpolate.RegularGridInterpolator` (bilinear, linear in log pressure, periodic in longitude) to 1e-9 K; NaN cells, regional edges, dateline wrap, zero support and nearest-time ties as specified (details in the test). An analytic 2 K wave on a 0.25 degree, 1 km grid gives a blob value within 0.0103 K of the analytic sample (tolerance 0.03 K: grid interpolation error).
- **The three methods agree** (`tests/test_methods.py`, `tests/test_weights.py`, R5): direct, factored and table-applied results agree to 1e-10 K on non-constant global and regional fields, including `temperature_simple`, fractions and time outputs (largest seen 8e-13 K, rounding of sums in different orders); refusals (other grid, bare array, foreign or altered plan, non-zero view zenith angle, non-gridded field in the factored method) tested. `sample_model` gives the same dataset for every method (floats within one float32 spacing, 4e-5 K).
- **Exception rows** (`tests/test_weights.py`): a mask that is not an outer product gives an exception row equal to the direct method to 1e-10 K; the best rank-1 stand-in is wrong by 3.9e-4 K, 4 million times the tolerance, so dropping exception rows would fail.
- **Pipeline** (`tests/test_output.py`): output passes `validate(ds, "profile")`, `detrend` and `analyse_waves(..., "limb_1d")`; a 10 km vertical wave through a 4 km FWHM vertical blob keeps the predicted fraction 0.56425 to 5 figures. All instrument files in `characterisations/` parse with finite positive widths (0 to 110 km).

## Stage 2: MATLAB-matching mode (`atmosgw.sample.matlab`, `mode="matlab"`)

Run 2026-12-02. 249 passed, 2 skipped (the local reference tests, absent from the reference folder; a skip is not a pass, so they were run separately from a scratch copy, below); `ruff check .` clean; doctests 8 passed, 4 skipped.

- **Helpers and steps** (`tests/test_compat.py`, `tests/test_matlab_steps.py`): MATLAB `colon`, `wrap_to_180`, `sind`/`cosd`/`atan2d`, `normpdf`, stable sort, `reckon`, `blob`, `thin`, `prepare_model`, `rotate_blob`, `place_blob`, `interpolate`, `combine`, `reconstruct` checked against closed forms, hand examples, `scipy` and `atmosgw.curate.geodesy` (tolerances 1e-14 to 1e-4 by class; details in the tests). For example `reckon` in double equals the geodesy module to 1e-12 degree; the blob axis `-191.08:10:191.08` has 39 elements; the kept share after `thin` is 0.97 within 1e-4.
- **Whole mode** (`tests/test_matlab_sampler.py`): constant field gives the constant to 1e-3 K; statuses, `IncludeNaNs`, refusals and `plan_to_track` conventions tested. **Agreement with the default method** (4 fields x 3 azimuths x 35 measurements): largest `temperature` difference 0.029 K for a 3 K wave of 800 km horizontal, 30 km vertical wavelength (0.0096 of the amplitude), 0.003 K for a 20 km vertical wave, 0.001 K for the background gradient; `temperature_simple` within 3e-5 K; NaN patterns identical. The test allows 0.02 x amplitude + 3e-3 K because the known differences (node extent and cut, Q1; vertical node density, Q2; sigma constant; float32) scale with amplitude. The arithmetic longitude mean gives the MATLAB bearing for a profile straddling the dateline (tens of degrees off, Q6); the circular mean does not.

**Against MATLAB: the committed fixture** (`tests/test_matlab_fixture.py`; MATLAB R2024b, Model-Sampling 9e2c32b; 96 measurements of HIRDLS, SABER and MLS geometry of 2007-01-01, synthetic model, global and regional; `FineGrid` [25, 8, 0.05]). Status codes, model steps (including an exact time tie), blob nodes (`Fine.X`, `Fine.Y`, `Fine.Prs`), kept indices, rotated offsets, interpolated node values and `TSimple` are bit-identical (the comparisons of `Fine.Prs`, node values and `TSimple` allow one float32 spacing in the tests, as elementary functions may differ by one ulp across platforms); `W` within 1.5e-13 relative, placed positions within 3e-14 degree. `T`: NaN patterns identical, largest difference 9.2e-5 K (global) and 7.6e-5 K (regional), rms 2.9e-5 and 2.7e-5 K; the residual is the float32 weighted sum in a different order. The recorded status codes are re-derived by the generator from the saved track and settings with logic copied from the core (the core discards them): a copy of the rule, not independent MATLAB output.

**Against MATLAB: the arithmetic fixture** (`tests/test_matlab_arithmetic.py`; `tests/matlab/make_arithmetic_fixture.m`, one MATLAB R2024b run). It settled MATLAB's arithmetic rules, which `_compat.py` implements: single with double is computed in double and rounded once (5,136 results, 0 differences); single against double compares exactly; `10.^x` of a single is correctly rounded but `log10` is not (13 of 200 differ by one ulp), and doubles differ by one ulp between MATLAB and NumPy; near-integer colons have the right number of elements in all 1,134 cases, values exact except 26 (one element, up to 2 spacings); `cumsum`, the ranked cut and `sort` exact; plain `sum` of singles in an order not identified (up to 7 spacings from NumPy's); `reckon` within 4 spacings (double) and 2 (single) away from the poles, `distdim`, `wrapTo180`, `quadadd` and the rotation bit-identical; `gaussian_blob` classes, axes and `Fine.Prs` bit-identical, `W` within 4 float32 spacings; `plan_to_track` reproduces MATLAB's widths. Remaining UNVERIFIED: see `docs/quirks.md`.

Not covered by either fixture: a full single-class sampler run (single paths are checked function by function); NaN-input measurements (status 2: 0 of 96); `IncludeNaNs` false; a model level dropped by the pressure-range filter; profiles crossing the dateline or near a pole end to end; a centre at the model edge within the 1e-4 hPa rounding; `ViewAngleZ` other than 0.

**Against MATLAB: the larger references** (`tests/test_matlab_reference.py`; MATLAB R2024b Update 6, Model-Sampling 9e2c32b, run unmodified; HIRDLS, SABER, MLS geometry of 2007-01-01, `FineGrid` [10, 0.5, 1/80]; `sampler_reference_synthetic.mat`, SHA-256 559de2f0...eca01c, 96,681 measurements; `sampler_reference_era5.mat`, SHA-256 cbd15e02...0b88d, 83,139 measurements, ERA5 00-06 UTC through the MATLAB loader, compared using the model arrays stored in the file). Every 10th profile, all levels, 2026-12-02:

| Case | Compared | max abs T difference | rms | TSimple |
|---|---|---|---|---|
| synthetic, global | 5,776 | 7.6e-4 K | 1.5e-4 K | identical |
| synthetic, regional (NaN border) | 377 | 3.5e-4 K | 7.1e-5 K | identical |
| ERA5 | 8,037 | 8.5e-4 K | 1.8e-4 K | max 1.5e-5 K |

NaN patterns, statuses, model steps and the kept-node sets of all 27 recorded blobs are identical. The largest differences are for MLS (most nodes; float32 sum order). The test allows 2e-3 K for `T`, 3e-5 K for `TSimple`. The test reads the references from `reference_dir()` (pinned by SHA-256; skipped when absent) or `ATMOSGW_SAMPLE_REFERENCE_DIR` (not pinned) and uses every `ATMOSGW_SAMPLE_REFERENCE_STRIDE`-th profile (default 100; the table used 10, 15-17 minutes).

**Default mode against MATLAB** (ERA5 reference, every third profile, plan from the MATLAB track with MATLAB's sigmas and line-of-sight angles, direct method, nodes (33, 9, 61)). Default minus MATLAB, K:

| Instrument | n | mean | rms | 95th percentile | max |
|---|---|---|---|---|---|
| HIRDLS | 10,323 | +0.006 | 0.020 | 0.046 | 0.12 |
| SABER | 5,700 | +0.011 | 0.034 | 0.069 | 0.21 |
| MLS | 10,767 | +0.092 | 0.199 | 0.431 | 0.73 |

Unchanged to 4e-3 K at (65, 17, 61) (horizontal convergence only; both have 61 vertical nodes). No measurement has a value in one and not the other. Against 121 vertical nodes, 61 nodes give rms 0.0007 K (HIRDLS), 0.0004 K (SABER), 0.026 K (MLS; max 0.38 K): MLS is not converged at 61 (stage 4 gives the likely cause).

**Causes, separated** (matching mode's switches, every 24th profile of the ERA5 reference, 3,424 values; `validation/compare_default_with_matlab.py`, variant `vertical_measure="height"`): removing MATLAB's 3 sigma extent and 0.97 cut (Q1) changes its result by 0.015 K rms (HIRDLS), 0.025 K (SABER), 0.14 K (MLS); giving its vertical nodes the measure of height spacing (Q2) by 0.015, 0.014 and 0.20 K (MLS mean shift +0.13 K); with both, the matching mode is within 0.006 K (HIRDLS) and 0.005 K (SABER) rms of the default. The default vertical count was raised from 13 to 61 because (33, 9, 13) differed from (65, 17, 61) by 0.19 K rms (up to 3.2 K) for MLS. Inferred, not re-run at 61 nodes: the remaining MLS difference is Q1 plus Q2.

**Speed**, one core: 14,190 measurements of the three instruments in 15 minutes (about 16 per second, grid (10, 0.5, 1/80)); time is set by nodes kept, which varies by orders of magnitude (up to 245,216 for one SABER blob).

## Stage 1 milestone (`stage1_milestone.py`, removed in 0.1.0; in Git history at 005d6d4)

One real HIRDLS day (2007-01-01, 472,005 measurements, all sampled), `characterisations/hirdls.toml`; a global 1.5 degree model with a US-standard-like background and one analytic wave (500 km horizontal, 10 km vertical, 3 K); nodes (33, 9, 13), the default then. Times include `tracemalloc` overhead on a machine with other work.

| Step | Wall time | Peak memory (traced) |
|---|---|---|
| direct | 272.8 s | 173 MB |
| factored | 51.3 s | 146 MB |
| table build | 51.8 s | 401 MB |
| table apply, per field | 2.4 s | about 380 MB |

Table: 472,005 separable rows, none exceptional; 207.1 MB. `temperature` differences: direct against factored max 6.8e-13 K, against table 8.0e-13 K; a second field through the same table against the direct method (every 20th profile) 6.3e-13 K. Oblique wave on the real geometry (2000 measurements): error max 6.6e-5, rms 2.7e-5 of the amplitude (4-sigma truncation gives about 6e-5); mirrored-azimuth and swapped-axes predictions are 0.289 and 0.296 rms away, so the test discriminates. Pipeline (556 profiles, 10 km vertical wave): `amplitude_voice` ratio sampled over point value, 25-50 km, median 0.9665, std 0.0023, against predicted Gaussian response 0.9650; the 0.0015 offset comes from the grid's linear-in-log-pressure interpolation, which the Gaussian response omits.

## Stage 3, part one: lazy blocks, hybrid levels, linear time (synthetic data only)

Run 2026-12-02; no real file read. 286 passed in about 16 s (all except `tests/test_matlab_reference.py`); `ruff check .` clean; doctests 11 passed, 4 skipped.

- **Blocks** (`tests/test_lazy.py`): blocks read in every stored order tried (latitude descending, levels shuffled) equal the internal-order slice bit for bit; budgets of 150 kB and 1 MB give the same results as the default to 1e-10 K in all methods.
- **Model larger than the budget**: a never-realised synthetic model of 1 x 60 x 1801 x 3600 float64 (2.9 GiB; field exactly linear in latitude, longitude and ln p), 300-measurement track, nodes (33, 9, 61), `memory_budget` = 200 MiB:

| Method | Traced peak | Read | Of the model |
|---|---|---|---|
| direct | 65.6 MiB | 5 MiB | 0.16 % |
| factored | 68-92 MiB | 4 MiB | 0.14 % |
| table (build and apply) | 61-83 MiB | 6 MiB | 0.2 % |

  The test requires peak below budget plus 40 MiB, every read below the block share (25 MiB) and under 5 % of the model read. Results equal the analytic values and the same field realised on a window to 1e-9 K. A plan whose single-measurement block exceeds a 16 KiB budget raises `MemoryBudgetError`. The accounting constants in `atmosgw.sample.budget` are at least the traced peaks (measured 40-80 % of the estimates).
- **Hybrid levels and stored pressure** (`tests/test_hybrid.py`): regional grid with b = 0 above 0.7 hPa, surface pressure alternating 550 and 1050 hPa between neighbouring columns, T exactly linear in ln p. The operator of R7 equals the closed form to 5.7e-14 K, while the alternative order (bilinear on model levels first) differs by 0.057-0.471 K, so the test discriminates by more than 10^11 times its 1e-9 K tolerance. Blob values equal the closed form (node loop) to 1e-9 K in all methods; methods agree to 2.8e-13 K; the same for stored pressure a + b ps, top-down levels, transposed storage and Pa with ln ps. Rows depending on the surface pressure are flagged (a flagged row changes by 1.05 K when the surface pressure changes) and the table refuses a field with another surface pressure; rows independent of it are reused. Missing cells and `fixed_mask` follow the node-level rule (1e-10 K).
- **Linear time** (`tests/test_time_linear.py`): all methods equal (1 - f) a + f b of two single-step samplings to 1e-12 relative; hybrid fields with different surface pressure at the two steps equal the blend, which differs from a single-pressure blend by up to 1.58 K.

Not checked in this part: any real file, speed or memory on a real day, the block cache on chunked storage.

## Stage 3, part two: readers and real data

Run 2026-12-02; real files read read-only, lazily.

- **Coefficients**: the L137 half-level coefficients in `fields/data/ecmwf_l137.txt` are a copy of the group's `ecmwf_prs_v3.m` (case 137). Checked against ECMWF's table "L137 model level definitions" (https://confluence.ecmwf.int/display/UDOC/L137+model+level+definitions, fetched 2026-12-02) at n = 0, 1, 2, 56, 57, 58, 100, 136, 137 (a to 1e-5 Pa, b to 1e-9; `tests/test_readers.py`). The other 129 rows are verified against the MATLAB function only: UNVERIFIED against ECMWF.
- **Synthetic files in every layout** (`tests/test_readers.py`): ERA5 old (packed shorts) and new, JAWARA, JRA-3Q, MERRA-2, two consecutive days each. Decoded values match an independent decode to 1e-9 K and the analytic field to the packing resolution (0.005 K); times across midnight, hybrid pressure (1e-9 relative), fills, errors checked. Sampling through the readers equals sampling the same arrays in memory to 1e-9 K, reading only blocks.
- **Real models** (`tests/test_real_models.py`, 13 tests, 57 s): HIRDLS (every 20th profile of 2007-01-01: 278 profiles, 18-60 km; MERRA-2 every 40th) and SABER (72 profiles), method "auto", nodes (17, 5, 31). Every measurement has a value and `on_grid_fraction` 1. Blob minus point value (rms, largest, lag-1 correlation):

| Model | HIRDLS | SABER |
|---|---|---|
| ERA5 (lnsp), 9 steps | 0.170 K, 3.04 K, 0.62 | 0.422 K, 4.16 K, 0.77 |
| ERA5 (fixed surface pressure) | 0.170 K, 3.05 K, 0.62 | 0.422 K, 4.17 K, 0.77 |
| JAWARA, 25 steps | 0.118 K, 2.14 K, 0.49 | 0.317 K, 2.41 K, 0.80 |
| JRA-3Q, 5 steps | 0.135 K, 2.10 K, 0.59 | 0.347 K, 3.89 K, 0.77 |
| MERRA-2, 9 steps | 0.130 K, 1.95 K, 0.50 | 0.350 K, 2.57 K, 0.75 |

  Test bounds (rms below 1 K, largest below 8 K, correlation above 0.3) are generous: they only say the blob effect is small and smooth. Nearest against linear time over the day: ERA5 (3-hourly) rms 0.49 K, largest 3.2 K; JRA-3Q (6-hourly) rms 0.75 K, largest 6.5 K. One new-format ERA5 day (2020-01-20) sampled along a synthetic track gives 216.3-232.5 K with a point value within 3 K of the blob value.
- **Against the MATLAB ERA5 reference** (`tests/test_real_matlab_era5.py`): the reader's output (`open_era5(..., surface_pressure="matlab")`, `as_matlab_model`) equals the MATLAB loader's `Model_era5` exactly (all 12,034,902 values of `T`, difference 0 K). The matching mode fed from the reader reproduces the reference on every 100th profile (888 measurements): `T` largest difference 7.9e-4 K, rms 1.8e-4 K (tolerance 2e-3 K); `TSimple`, statuses, steps and NaN patterns identical.
- **Benchmark** (`stage3_benchmark.py`, removed in 0.1.0; in Git history at 005d6d4): full HIRDLS day (472,005 measurements), ERA5 lazily, default nodes, 1 GiB budget, one process, 4 threads: factored method 199 s (resident 365 MB); table build 269 s (only the surface pressure is read); first field 14.5 s; each further field 6.9 s. The table has 447,204 separable and 24,801 sparse rows (all flagged as depending on the surface pressure), 261 MB. A second field costs about 7 s against about 200 s for a fresh factored run. One run on a shared machine.
- **ERA5 with real against fixed surface pressure** (`validation/era5_surface_pressure_difference.py`): see `docs/quirks.md` (Q9).
- **After the stage 3 review** (`tests/test_budget_adverse.py`; 0.25 degree global models, `memory_budget` 64 MiB, peak required below budget plus 40 MiB): with NaN in every 5th level of every 3rd column (most measurements fall back to the direct method), largest peak 22 MiB in every method and time mode (before the fixes 167-204 MiB); a `fixed_mask` making every row exceptional builds in 42 MiB (before 799 MiB). Results equal the direct method to 1e-9 K. Each new test failed on the code before the fixes (14eaa87). Full suite: 330 passed, 0 skipped, 277 s.

Still unchecked: other days and years of every model (only 2007-01-01 for the four old-format models, 2020-01-20 for the new ERA5 format), day boundaries of real files, MERRA-2 and JRA-3Q against any reference, JAWARA and JRA-3Q level drops against MATLAB output, ERA5 files without `lnsp` (an error is raised), netCDF over a network file system, `open_model` with dataset folders set through `atmosgw-curate` (tested through `path=` only).

## Stage 4: sensitivity study and default integration

Targets (agreed 2026-12-02): on analytic waves 0.1 % of the amplitude; on ERA5 0.01 K rms and 0.1 K largest difference per instrument against a refined calculation. Scripts: `validation/sensitivity_analytic.py`, `sensitivity_era5.py` (with `sensitivity_era5_analyse.py`), `sensitivity_combinations.py`, `sensitivity_geos.py`.

- **Exact waves** (per-axis discrete response of `gaussian_axis` against exp(-(k sigma)^2/2), every width in the instrument files, each axis allowed a third of the target): smallest counts HIRDLS (13, 7, 9), SABER (17, 9, 11), MLS (13, 7, 29); `sample_direct` with them is within 6e-5 of the amplitude. Truncation changes the response by at most 4.4e-3 (3 sigma), 7.9e-4 (3.5), 1.1e-4 (4), 1.2e-5 (4.5) of the amplitude; this exceeds the tail mass 2 Q(4) = 6.3e-5 quoted in `blob.py`, which is the weight cut off, not the response change. Smooth waves need few nodes; the model's interpolation sets the counts.
- **Gridded waves** (1.5, 0.5, 0.1 degree grids, levels every 0.5 km; error against (129, 33, 321)): kinks at grid lines make convergence irregular, slowest on the coarsest grid. Per-axis errors do not simply add: (33, 7, 31) for HIRDLS and (33, 9, 31) for SABER reach 1.15e-3 and 1.12e-3 at 1.5 degree.
- **ERA5** (HIRDLS, SABER, MLS geometry on 2007-01-01, 04-01, 07-01, 10-01, about 10,000 measurements per instrument and day, factored method, real surface pressure; reference (65, 17, 241), extent 4). The reference against doubled counts (129, 33, 481): rms 2.1e-5 K (HIRDLS), 6.7e-5 K (SABER), 9.3e-5 K (MLS). The rms falls as n^-2.1 with the vertical count (31 to 121), as for a piecewise-linear integrand; MLS is about ten times worse (blobs 4-13 km deep): at 61 vertical nodes 1.3e-3 K rms, 0.015 K largest (HIRDLS 1.2e-4 K, SABER 3.1e-4 K). The stage 2 finding that MLS is not converged at 61 nodes (0.026 K) used levels up to about 90 km, where blobs reach past the model top; that is the likely cause (a cut blob converges only as n^-1); UNVERIFIED, since no partly-cut blob was in this sample. Extent: 4 against 6 sigma is 8.9e-5, 1.8e-4, 8.1e-4 K rms (HIRDLS, SABER, MLS); 3.5 sigma is 4.9e-3 K rms off for MLS.
- **Starting counts** (larger of the gridded-wave and ERA5 per-axis counts, along-track raised to 49 because the combinations exceeded the target at 33): HIRDLS (49, 7, 31), SABER (49, 9, 31), MLS (49, 5, 121), extent 4 sigma, in each instrument file's `[sampling]` table. `DEFAULT_FINE_GRID` (33, 9, 61) is the fallback without that table.

| instrument | nodes | ERA5 rms (K) | ERA5 largest (K) | analytic worst / amplitude (1.5, 0.5, 0.1 degree) |
|---|---|---|---|---|
| HIRDLS | (49, 7, 31) | 4.9e-4 | 1.6e-2 | 5.8e-4, 3.8e-4, 1.9e-4 |
| SABER | (49, 9, 31) | 1.2e-3 | 1.4e-2 | 4.0e-4, 1.7e-4, 1.0e-4 |
| MLS | (49, 5, 121) | 3.3e-4 | 3.6e-3 | 3.5e-4, 3.7e-4, 3.7e-4 |

- **End to end** (`tests/test_output.py`): `limb_pairs` on a sampled oblique wave gives each pair's covarying amplitude sqrt(R_a R_b) times the point-value control's to 2e-7; `wavenumber_link` unchanged. MLS on the five real models (`tests/test_real_models.py`, nodes (17, 5, 31)): every measurement 18-60 km has a value, blob minus point 1.43-1.65 K rms.
- **GEOS 3 km** (`validation/sensitivity_geos.py`; a 0.025 degree regridded subset of DYAMOND-winter GEOS 3 km temperature, 2020-01-20 00 UTC, 9.9-32.1 E, 15.1 S-9.1 N, 181 levels given nominal L181 pressures because the file has no pressure, which does not affect a node-count comparison; synthetic tracks, 8200 measurements per instrument at 20-60 km). A model resolving km-scale structure needs more horizontal nodes than ERA5: the reference (65, 17, 241) is itself 2.5e-3 (HIRDLS), 4.8e-3 (SABER), 1.4e-3 K (MLS) rms from doubled counts (ERA5: 2e-5 to 9e-5 K). The starting counts against doubled counts: HIRDLS 9.7e-3 K rms (0.091 K largest), SABER 0.015 K rms (ABOVE the 0.01 K target; 0.092 K largest), MLS 2.8e-3 K rms (0.019 K). Doubling the horizontal counts gives HIRDLS (97, 13, 31) 2.0e-3 K, SABER (97, 17, 31) 3.8e-3 K, MLS (97, 9, 121) 9.4e-4 K rms. The starting counts suit ERA5 resolution; the automatic choice raises them on such a model. One region and one time step only.
- **Automatic node counts** (`auto_fine_grid.choose_fine_grid`, default `fine_grid=None`; tolerance 0.01 K rms and 0.1 K largest). The starting counts are refined where needed, then reduced (each axis to no less than a quarter of its count) while the difference from the verified result plus the verified estimate stays within half the tolerance (`coarsen_margin=0.5`), and the reduction is confirmed on a second, disjoint subsample. The estimate uses a 2 % subsample (at least 300; whole profiles, random, fixed seed). Checked with the study measurements (about 10,000 per case), true error against the stored refined results (ERA5: (65, 17, 241); GEOS: doubled counts):

| case | verified | used (after reduction) | estimated rms / largest (K) | true rms / largest (K) |
|---|---|---|---|---|
| ERA5 HIRDLS 2007-01-01 | (49, 7, 31) | (13, 3, 21) | 4.8e-3 / 2.4e-2 | 2.5e-3 / 1.8e-2 |
| ERA5 HIRDLS 2007-07-01 | (49, 7, 31) | (13, 3, 11) | 4.9e-3 / 2.0e-2 | 5.4e-3 / 6.0e-2 |
| ERA5 SABER 2007-01-01 | (49, 9, 31) | (13, 7, 31) | 4.9e-3 / 1.9e-2 | 3.3e-3 / 2.2e-2 |
| ERA5 SABER 2007-07-01 | (49, 9, 31) | (19, 5, 27) | 4.9e-3 / 2.1e-2 | 3.1e-3 / 2.4e-2 |
| ERA5 MLS 2007-01-01 | (49, 5, 121) | (13, 3, 31) | 4.3e-3 / 1.8e-2 | 6.2e-3 / 6.4e-2 |
| ERA5 MLS 2007-07-01 | (49, 5, 121) | (13, 3, 35) | 5.0e-3 / 3.4e-2 | 4.1e-3 / 3.4e-2 |
| GEOS HIRDLS | (97, 13, 31) | (61, 13, 31) | 4.8e-3 / 2.7e-2 | 3.5e-3 / 3.7e-2 |
| GEOS SABER | (97, 17, 31) | (97, 17, 31) | 5.5e-3 / 2.1e-2 | 3.8e-3 / 3.1e-2 |
| GEOS MLS | (49, 5, 121) | (49, 5, 121) | 5.3e-3 / 2.5e-2 | 2.8e-3 / 1.9e-2 |

  On ERA5 the counts fall several-fold (HIRDLS from 343 x 31 to 39 x 21 nodes per blob); on GEOS the horizontal counts of HIRDLS and SABER are doubled. Every reduction was confirmed and every true error is within the tolerance (largest 6.2e-3 K rms, 0.064 K largest). The subsample bound is not a guarantee for the whole plan: the true rms exceeded it for MLS 2007-01-01 (6.2e-3 against 4.3e-3 K) and HIRDLS 2007-07-01 (5.4e-3 against 4.9e-3 K), and the largest true errors were up to three times the subsample's. For plans this small the check costs as much as the run; on a full day it is capped (2000 measurements, plus 4000 for the confirmation) and is a few per cent of the run. Measurements whose blob loses nodes to missing values or the model's edge are left out of the estimate (by decision: they converge only as n^-1; counted in `partial_left_out`); none was in these cases. Script `validation/sensitivity_auto.py`; known-answer test `tests/test_fine_grid.py` (plane wave, true error against counts four times finer).

## Stage 5: plans and weight tables in files (2026-12-03)

`files.py`; `tests/test_files.py`. A plan saved with `save_plan` and read with `load_plan` is identical to the original (`xarray.testing.assert_identical`, dtypes included) and gives identical samples; `sample_model` given the loaded plan returns a dataset identical to the one from the observations and records the characterisation hash. A table saved with `WeightTable.save` and read with `load_weights` has every array equal to the original and applies identically. A table with an exception row on hybrid levels, saved, reloaded and applied to a different field equals the direct method (1e-10 K) and still refuses a field with another surface pressure. Linear-time tables round-trip; a wrong kind or version, or a table whose stored plan does not match its hash, is refused. Full day of HIRDLS on ERA5 at (49, 7, 31): the plan file is 15.7 MB; the table took 214 s to build, is 151 MB on disk (load 1.1 s) and the loaded table applied to the ERA5 field gives a result identical to the original's (472,005 values; `np.array_equal`).

## Release 0.1.0 (2026-12-03)

**Renames after Wright and Hindley (2018).** Names only: the plan, the three methods, linear time, the automatic choice and the MATLAB-matching mode on HIRDLS 2007-01-01 (every 50th profile, ERA5) give values bit-identical to those before the renames, once new names are mapped to old and beta = 90 to the old angle 0.

**HIRDLS 200 km along the line of sight** (characterisation `/2`; was 150 km, `/1`). Same cases, 200 km minus 150 km, sampled temperature (K):

| Case | 18-30 km rms (max) | 30-45 km rms (max) | 45-60 km rms (max) | 18-60 km mean, rms (max) |
|---|---|---|---|---|
| direct, factored, table (fine grid 13, 3, 11) | 0.033 (0.20) | 0.054 (0.27) | 0.043 (0.26) | -0.0003, 0.045 (0.27) |
| linear time | 0.028 (0.18) | 0.044 (0.27) | 0.035 (0.22) | -0.0003, 0.037 (0.27) |
| automatic fine grid | 0.033 (0.20) | 0.054 (0.27) | 0.043 (0.25) | -0.0003, 0.045 (0.27) |

9408 values, identical for the three methods. `temperature_simple` is unchanged (it does not depend on the width). The automatic choice gave (13, 3, 15) at 200 km and (13, 3, 13) at 150 km. The difference exceeds the stage 4 quadrature target (0.01 K rms), so results made with the two widths should not be mixed; the effect on wave amplitudes has not been measured.

**Speed against MATLAB** (2026-12-03). MATLAB ERA5 reference (HIRDLS, SABER, MLS, 300 profiles each, 2007-01-01 00-06 UTC, MATLAB's (10, 0.5, 1/80) fine grid): MATLAB's core took 1570 s for 80,252 sampled measurements (51 per second; `Meta.CoreSeconds`, including model loading). The default mode on the same track and MATLAB's model arrays, direct method with the automatic fine grid (`validation/compare_default_with_matlab.py --default-stride 1`, 4 threads): 43.3 s (1850 per second), about 36 times faster; default minus MATLAB 0.13 K rms. The factored method, now the default for gridded models, was not timed on this track.

## Not yet checked

- Real model files beyond those above (readers on other days; MERRA-2 and JRA-3Q against any reference; `GriddedField.from_dataset` on a real file).
- Size of the differences from the MATLAB sampler (node range and cut, vertical node spacing): ERA5 2007-01-01 only (`docs/quirks.md`).
- The `track_offset` line-of-sight rule on real data.
- R7 (interpolate within each column, then horizontally) against a pressure-level product of the same model.
- Instrument values (widths, line-of-sight rules): see `docs/characterisations.md` for sources and what is UNVERIFIED.
- Non-limb geometry: `vertical_viewing_angle` is carried in the plan but oblique viewing is not implemented (MATLAB shifts each node across the line of sight by altitude x tan(angle), `sampling_core_v3.m` lines 664-671); every method raises `NotImplementedError` for an angle other than 90 degrees (`tests/test_methods.py::test_every_route_refuses_a_non_limb_vertical_viewing_angle`).
- The relations in `docs/theory/relations.md` are new derivations, checked numerically, not yet reviewed by a second person.

## Limitations

- No interpolation between the last latitude row and the pole.
- No minimum `valid_weight_fraction` (by decision); users filter on `on_grid_fraction` and `valid_weight_fraction`.
- The +Y side of the blob is pinned only by the placement test (`test_plus_x_is_at_bearing_a_and_plus_y_at_a_minus_90`).
- Plan, weight table, `fixed_mask` and results are outside `memory_budget`.
- `time="linear"` costs twice as much as nearest; a changed surface pressure invalidates all rows that depend on it.
- Default node counts come from ERA5 (four days of 2007) and analytic waves; blobs cut by the model top or surface (likely n^-1) were not in the sample. The automatic choice relies on a 2 % subsample being representative; the whole plan's largest error can exceed the subsamples' (`fine_grid_choice` records what was checked).
- `mask_from_field` and `GriddedField.values` read a whole time step.
- Non-Gaussian kernels and non-limb viewing are not implemented.
- Vertical distances are standard-atmosphere kilometres (as MATLAB's `p2h`) (`docs/quirks.md`, K5).
- A fixed mask given to `build_weights` wins over the field (`docs/usage.md`).
