# Validation record

Evidence by stage; detail is in the named tests and scripts. Linux x86-64 (eepc-0184), Python 3.12.4, numpy 2.5.5, scipy 1.18.1, xarray 2026.9.0, netCDF4 1.7.5, `atmosgw-curate` v0.8.0.

Results before Release 0.1.0 used `HIRDLS-TEMPERATURE-gaussian/1` (150 km along the line of sight). From 0.1.0 the file is `/2`, 200 km (Wright and Hindley 2018, Sect. 2.4). MATLAB comparisons use MATLAB's widths and are unaffected.

## Stage 1 (2026-12-02)

119 tests passed, 0 skipped; `ruff check .` clean; doctests 6 passed, 4 skipped.

| Check | Data | Result (tolerance) | Test |
|---|---|---|---|
| Weights, alias bound, bearing | blob nodes | weights sum to 1 within 1e-14; `fine_grid_required` meets the R2 bound, next smaller odd count does not; +X at bearing A, +Y at A - 90 to 1e-6 degree at 100 km | `tests/test_blob.py` |
| Plane waves vs exact Gaussian response (R1) | direct method, 5 azimuths, 4 waves, eps = 1e-7, extent 6 sigma | largest error 1.9e-8 of amplitude (1e-5); point value equals wave to 1e-9 K | `tests/test_engine_analytic.py` |
| Oblique-wave geometry | blob 150 x 20 km FWHM | response 0.73597 true and sampled (1e-4); mirrored azimuth (0.33176 or 0.38102) and swapped axes (0.44188) differ by more than 0.29 (0.05); blob 20 km from reference point gets centre phase to 3e-6 of amplitude (1e-4) | same |
| Gridded fields | `RegularGridInterpolator` (bilinear, linear in log p, periodic lon); 2 K analytic wave, 0.25 degree, 1 km grid | agreement 1e-9 K; blob within 0.0103 K of analytic sample (0.03 K) | `tests/test_gridded.py` |
| Three methods agree (R5) | non-constant global and regional fields, `temperature_simple`, fractions, times | direct, factored, table agree to 1e-10 K (largest 8e-13 K); `sample_model` datasets equal within one float32 spacing (4e-5 K) | `tests/test_methods.py`, `tests/test_weights.py` |
| Exception rows | non-outer-product mask | equals direct to 1e-10 K; best rank-1 stand-in wrong by 3.9e-4 K | `tests/test_weights.py` |
| Pipeline | `validate(ds, "profile")`, `detrend`, `analyse_waves(..., "limb_1d")` | 10 km wave through 4 km FWHM vertical blob keeps predicted fraction 0.56425 to 5 figures; all instrument files parse with finite positive widths (0 to 110 km) | `tests/test_output.py` |

## Stage 2: MATLAB-matching mode (`atmosgw.sample.matlab`, `mode="matlab"`)

2026-12-02. 249 passed, 2 skipped (local reference tests, run separately); `ruff check .` clean; doctests 8 passed, 4 skipped.

- **Helpers and steps** (`tests/test_compat.py`, `tests/test_matlab_steps.py`): MATLAB `colon`, `wrap_to_180`, `sind`/`cosd`/`atan2d`, `normpdf`, stable sort, `reckon`, `blob`, `thin`, `prepare_model`, `rotate_blob`, `place_blob`, `interpolate`, `combine`, `reconstruct` vs closed forms, `scipy`, `atmosgw.curate.geodesy` (1e-14 to 1e-4 by class); `reckon` 1e-12 degree; blob axis `-191.08:10:191.08` has 39 elements; kept share after `thin` 0.97 within 1e-4.
- **Whole mode** (`tests/test_matlab_sampler.py`): constant field gives the constant to 1e-3 K.
- **Matching vs default method** (4 fields x 3 azimuths x 35 measurements): largest `temperature` difference 0.029 K (3 K wave, 800 km horizontal, 30 km vertical wavelength; 0.0096 of amplitude), 0.003 K (20 km vertical wave), 0.001 K (background gradient); `temperature_simple` within 3e-5 K; NaN patterns identical. Tolerance 0.02 x amplitude + 3e-3 K.

**Against MATLAB: committed fixture** (`tests/test_matlab_fixture.py`; R2024b, Model-Sampling 9e2c32b; 96 measurements of HIRDLS, SABER, MLS geometry of 2007-01-01, synthetic model, global and regional; `FineGrid` [25, 8, 0.05]):
- Bit-identical: status codes, model steps, blob nodes (`Fine.X`, `Fine.Y`, `Fine.Prs`), kept indices, rotated offsets, node values, `TSimple` (`Fine.Prs`, node values, `TSimple` allow one float32 spacing).
- `W` within 1.5e-13 relative; placed positions within 3e-14 degree.
- `T`: NaN patterns identical; largest difference 9.2e-5 K (global), 7.6e-5 K (regional); rms 2.9e-5, 2.7e-5 K.

**Against MATLAB: arithmetic fixture** (`tests/test_matlab_arithmetic.py`, `tests/matlab/make_arithmetic_fixture.m`; R2024b):
- single with double computed in double, rounded once: 5,136 results, 0 differences; single vs double compares exactly.
- `log10` of a single not correctly rounded: 13 of 200 differ by one ulp.
- near-integer colons: right element count in all 1,134 cases; values exact except 26 (up to 2 spacings).
- `cumsum`, ranked cut, `sort` exact; plain `sum` of singles up to 7 spacings from NumPy's.
- `reckon` within 4 spacings (double), 2 (single) away from poles; `distdim`, `wrapTo180`, `quadadd`, rotation bit-identical.
- `gaussian_blob` classes, axes, `Fine.Prs` bit-identical; `W` within 4 float32 spacings; `plan_to_track` reproduces MATLAB's widths.
- Remaining UNVERIFIED: see `docs/quirks.md`.

Not covered by either fixture: full single-class sampler run; NaN-input measurements (status 2); `IncludeNaNs` false; a model level dropped by the pressure-range filter; dateline or pole profiles end to end; a centre at the model edge within 1e-4 hPa; `ViewAngleZ` other than 0.

**Against MATLAB: larger references** (`tests/test_matlab_reference.py`; R2024b Update 6, Model-Sampling 9e2c32b; HIRDLS, SABER, MLS geometry of 2007-01-01, `FineGrid` [10, 0.5, 1/80]; `sampler_reference_synthetic.mat` 96,681 measurements, `sampler_reference_era5.mat` 83,139 measurements; every 10th profile):

| Case | Compared | max abs T difference | rms | TSimple |
|---|---|---|---|---|
| synthetic, global | 5,776 | 7.6e-4 K | 1.5e-4 K | identical |
| synthetic, regional (NaN border) | 377 | 3.5e-4 K | 7.1e-5 K | identical |
| ERA5 | 8,037 | 8.5e-4 K | 1.8e-4 K | max 1.5e-5 K |

NaN patterns, statuses, steps and kept-node sets of all 27 recorded blobs identical. Tolerance 2e-3 K for `T`, 3e-5 K for `TSimple`.

**Default mode vs MATLAB** (ERA5 reference, every third profile, MATLAB's sigmas and line-of-sight angles, direct method, nodes (33, 9, 61)); default minus MATLAB, K:

| Instrument | n | mean | rms | 95th percentile | max |
|---|---|---|---|---|---|
| HIRDLS | 10,323 | +0.006 | 0.020 | 0.046 | 0.12 |
| SABER | 5,700 | +0.011 | 0.034 | 0.069 | 0.21 |
| MLS | 10,767 | +0.092 | 0.199 | 0.431 | 0.73 |

Unchanged to 4e-3 K at (65, 17, 61). Against 121 vertical nodes, 61 nodes give rms 0.0007 K (HIRDLS), 0.0004 K (SABER), 0.026 K (MLS; max 0.38 K).

**Causes, separated** (every 24th profile, 3,424 values; `validation/compare_default_with_matlab.py`, variant `vertical_measure="height"`): removing MATLAB's 3 sigma extent and 0.97 cut (Q1) changes its result by 0.015 K rms (HIRDLS), 0.025 K (SABER), 0.14 K (MLS); height-spacing measure for vertical nodes (Q2) by 0.015, 0.014, 0.20 K (MLS mean shift +0.13 K); with both, matching mode is within 0.006 K (HIRDLS), 0.005 K (SABER) rms of the default.

**Speed**, one core: 14,190 measurements in 15 minutes (about 16 per second, grid (10, 0.5, 1/80)).

## Stage 1 milestone (`stage1_milestone.py`, removed in 0.1.0; in Git history at 005d6d4)

HIRDLS 2007-01-01, 472,005 measurements; 1.5 degree model, one analytic wave (500 km horizontal, 10 km vertical, 3 K); nodes (33, 9, 13).

| Step | Wall time | Peak memory (traced) |
|---|---|---|
| direct | 272.8 s | 173 MB |
| factored | 51.3 s | 146 MB |
| table build | 51.8 s | 401 MB |
| table apply, per field | 2.4 s | about 380 MB |

- Table: 472,005 separable rows, none exceptional; 207.1 MB.
- `temperature` differences: direct vs factored 6.8e-13 K, vs table 8.0e-13 K; second field through the table vs direct 6.3e-13 K.
- Oblique wave on real geometry (2000 measurements): error max 6.6e-5, rms 2.7e-5 of amplitude; mirrored-azimuth and swapped-axes 0.289 and 0.296 rms away.
- Pipeline (556 profiles, 10 km wave): `amplitude_voice` ratio sampled/point 25-50 km median 0.9665, std 0.0023, predicted 0.9650.

## Stage 3, part one: lazy blocks, hybrid levels, linear time (synthetic data only)

2026-12-02. 286 passed; `ruff check .` clean; doctests 11 passed, 4 skipped.

- **Blocks** (`tests/test_lazy.py`): any stored order equals the internal-order slice bit for bit; budgets of 150 kB and 1 MB match the default to 1e-10 K in all methods.
- **Model larger than budget**: synthetic 1 x 60 x 1801 x 3600 float64 (2.9 GiB), 300 measurements, nodes (33, 9, 61), `memory_budget` 200 MiB. Peak below budget plus 40 MiB, reads under 5 % of model; results equal analytic values to 1e-9 K. A 16 KiB budget raises `MemoryBudgetError`.

| Method | Traced peak | Read | Of the model |
|---|---|---|---|
| direct | 65.6 MiB | 5 MiB | 0.16 % |
| factored | 68-92 MiB | 4 MiB | 0.14 % |
| table (build and apply) | 61-83 MiB | 6 MiB | 0.2 % |

- **Hybrid levels and stored pressure** (`tests/test_hybrid.py`): the R7 operator equals the closed form to 5.7e-14 K; the alternative order differs by 0.057-0.471 K (tolerance 1e-9 K). Blob values equal closed form to 1e-9 K in all methods; methods agree to 2.8e-13 K. Surface-pressure-dependent rows flagged (1.05 K change); table refuses another surface pressure. Missing cells and `fixed_mask` 1e-10 K.
- **Linear time** (`tests/test_time_linear.py`): all methods equal (1 - f) a + f b of two single-step samplings to 1e-12 relative; hybrid blend differs from single-pressure blend by up to 1.58 K.

Not checked here: any real file, speed or memory on a real day, block cache on chunked storage.

## Stage 3, part two: readers and real data

2026-12-02; real files read-only, lazily.

- **Coefficients** (`tests/test_readers.py`): L137 half-level coefficients in `fields/data/ecmwf_l137.txt` checked against ECMWF's table at n = 0, 1, 2, 56, 57, 58, 100, 136, 137 (a to 1e-5 Pa, b to 1e-9); every row checked against the table on 2026-12-05 (b identical, a within 5e-6 Pa, the file's rounding).
- **Synthetic files in every layout** (`tests/test_readers.py`): ERA5 old and new, JAWARA, JRA-3Q, MERRA-2; decode matches independent decode to 1e-9 K, analytic field to packing resolution (0.005 K); sampling through readers equals in-memory sampling to 1e-9 K.
- **Real models** (`tests/test_real_models.py`; HIRDLS 278 profiles of 2007-01-01, 18-60 km; SABER 72 profiles; method "auto", nodes (17, 5, 31)): every measurement has a value, `on_grid_fraction` 1. Blob minus point value (rms, largest, lag-1 correlation); bounds rms below 1 K, largest below 8 K, correlation above 0.3:

| Model | HIRDLS | SABER |
|---|---|---|
| ERA5 (lnsp), 9 steps | 0.170 K, 3.04 K, 0.62 | 0.422 K, 4.16 K, 0.77 |
| ERA5 (fixed surface pressure) | 0.170 K, 3.05 K, 0.62 | 0.422 K, 4.17 K, 0.77 |
| JAWARA, 25 steps | 0.118 K, 2.14 K, 0.49 | 0.317 K, 2.41 K, 0.80 |
| JRA-3Q, 5 steps | 0.135 K, 2.10 K, 0.59 | 0.347 K, 3.89 K, 0.77 |
| MERRA-2, 9 steps | 0.130 K, 1.95 K, 0.50 | 0.350 K, 2.57 K, 0.75 |

  Nearest vs linear time over the day: ERA5 (3-hourly) rms 0.49 K, largest 3.2 K; JRA-3Q (6-hourly) rms 0.75 K, largest 6.5 K. One new-format ERA5 day (2020-01-20), synthetic track: 216.3-232.5 K, point within 3 K of blob.
- **Against MATLAB ERA5 reference** (`tests/test_real_matlab_era5.py`): reader output equals MATLAB `Model_era5` exactly (12,034,902 values, 0 K). Matching mode from the reader, every 100th profile (888 measurements): `T` largest 7.9e-4 K, rms 1.8e-4 K (2e-3 K); `TSimple`, statuses, steps, NaN patterns identical.
- **Benchmark** (`stage3_benchmark.py`, removed in 0.1.0; Git 005d6d4): full HIRDLS day, ERA5, 1 GiB budget, 4 threads: factored 199 s (365 MB); table build 269 s; first field 14.5 s, each further field 6.9 s; table 447,204 separable and 24,801 sparse rows, 261 MB.
- **Real vs fixed surface pressure** (`validation/era5_surface_pressure_difference.py`): see `docs/quirks.md` (Q9).
- **Adverse memory** (`tests/test_budget_adverse.py`; 0.25 degree global, `memory_budget` 64 MiB, peak below budget plus 40 MiB): NaN in every 5th level of every 3rd column, peak 22 MiB in all methods and time modes; `fixed_mask` making every row exceptional builds in 42 MiB. Results equal direct to 1e-9 K. Full suite 330 passed, 0 skipped.

Still unchecked: other days and years (only 2007-01-01 for old-format models, 2020-01-20 for new ERA5); day boundaries; MERRA-2 and JRA-3Q against any reference; JAWARA and JRA-3Q level drops against MATLAB; ERA5 without `lnsp` (raises error); network file systems; `open_model` with `atmosgw-curate` dataset folders.

## Stage 4: sensitivity study and default integration

Targets: analytic waves 0.1 % of amplitude; ERA5 0.01 K rms and 0.1 K largest per instrument vs a refined calculation. Scripts: `validation/sensitivity_analytic.py`, `sensitivity_era5.py` (with `sensitivity_era5_analyse.py`), `sensitivity_combinations.py`, `sensitivity_geos.py`.

- **Exact waves**: smallest counts HIRDLS (13, 7, 9), SABER (17, 9, 11), MLS (13, 7, 29); `sample_direct` within 6e-5 of amplitude. Truncation changes the response by at most 4.4e-3 (3 sigma), 7.9e-4 (3.5), 1.1e-4 (4), 1.2e-5 (4.5) of amplitude.
- **Gridded waves** (1.5, 0.5, 0.1 degree; error vs (129, 33, 321)): (33, 7, 31) HIRDLS and (33, 9, 31) SABER reach 1.15e-3 and 1.12e-3 at 1.5 degree.
- **ERA5** (2007-01-01, 04-01, 07-01, 10-01, about 10,000 measurements per instrument and day, factored, real surface pressure; reference (65, 17, 241), extent 4): reference vs doubled counts rms 2.1e-5 K (HIRDLS), 6.7e-5 K (SABER), 9.3e-5 K (MLS). rms falls as n^-2.1 with vertical count (31 to 121). MLS at 61 vertical nodes 1.3e-3 K rms, 0.015 K largest (HIRDLS 1.2e-4 K, SABER 3.1e-4 K). Likely cause of the stage 2 MLS non-convergence (0.026 K): blobs cut by the model top, converging as n^-1; UNVERIFIED, no partly-cut blob in this sample. Extent 4 vs 6 sigma: 8.9e-5, 1.8e-4, 8.1e-4 K rms (HIRDLS, SABER, MLS); 3.5 sigma off by 4.9e-3 K rms for MLS.
- **Starting counts** in each instrument file's `[sampling]` table, extent 4 sigma; `DEFAULT_FINE_GRID` (33, 9, 61) is the fallback:

| instrument | nodes | ERA5 rms (K) | ERA5 largest (K) | analytic worst / amplitude (1.5, 0.5, 0.1 degree) |
|---|---|---|---|---|
| HIRDLS | (49, 7, 31) | 4.9e-4 | 1.6e-2 | 5.8e-4, 3.8e-4, 1.9e-4 |
| SABER | (49, 9, 31) | 1.2e-3 | 1.4e-2 | 4.0e-4, 1.7e-4, 1.0e-4 |
| MLS | (49, 5, 121) | 3.3e-4 | 3.6e-3 | 3.5e-4, 3.7e-4, 3.7e-4 |

- **End to end** (`tests/test_output.py`): `limb_pairs` on a sampled oblique wave gives covarying amplitude sqrt(R_a R_b) times the point-value control's to 2e-7. MLS on five real models (`tests/test_real_models.py`, nodes (17, 5, 31)): every 18-60 km measurement has a value, blob minus point 1.43-1.65 K rms.
- **GEOS 3 km** (`validation/sensitivity_geos.py`; 0.025 degree DYAMOND-winter subset, 2020-01-20 00 UTC, 9.9-32.1 E, 15.1 S-9.1 N, nominal L181 pressures; 8200 measurements per instrument, 20-60 km): reference (65, 17, 241) is 2.5e-3 (HIRDLS), 4.8e-3 (SABER), 1.4e-3 K (MLS) rms from doubled counts. Starting counts vs doubled: HIRDLS 9.7e-3 K rms (0.091 K largest), SABER 0.015 K rms (ABOVE the 0.01 K target; 0.092 K largest), MLS 2.8e-3 K rms (0.019 K). Doubled horizontal counts: HIRDLS (97, 13, 31) 2.0e-3 K, SABER (97, 17, 31) 3.8e-3 K, MLS (97, 9, 121) 9.4e-4 K rms. One region and time step.
- **Automatic node counts** (`auto_fine_grid.choose_fine_grid`, default `fine_grid=None`; tolerance 0.01 K rms, 0.1 K largest; 2 % subsample, at least 300; `coarsen_margin=0.5`, confirmed on a second subsample; `validation/sensitivity_auto.py`, `tests/test_fine_grid.py`). True error vs stored refined results:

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

  Every reduction confirmed; every true error within tolerance (largest 6.2e-3 K rms, 0.064 K largest). The subsample bound is not a guarantee: true rms exceeded it for MLS 2007-01-01 and HIRDLS 2007-07-01, and largest true errors were up to three times the subsample's. Blobs losing nodes to missing values or the model edge are excluded (`partial_left_out`); none here.

## Stage 5: plans and weight tables in files (2026-12-03)

`files.py`; `tests/test_files.py`.
- `save_plan`/`load_plan`: identical (`xarray.testing.assert_identical`, dtypes included); identical samples; `sample_model` with loaded plan identical and records characterisation hash.
- `WeightTable.save`/`load_weights`: every array equal, applies identically; hybrid-level exception-row table reloaded and applied to another field equals direct (1e-10 K) and refuses another surface pressure. Linear-time tables round-trip; wrong kind or version, or plan not matching its hash, refused.
- Full HIRDLS day, ERA5, (49, 7, 31): plan file 15.7 MB; table 214 s to build, 151 MB (load 1.1 s); result identical to original (472,005 values, `np.array_equal`).

## Release 0.1.0 (2026-12-03)

**Renames after Wright and Hindley (2018).** Plan, three methods, linear time, automatic choice and matching mode on HIRDLS 2007-01-01 (every 50th profile, ERA5): bit-identical to before the renames (new names mapped to old, beta = 90 to old angle 0).

**HIRDLS 200 km along the line of sight** (`/2`; was 150 km, `/1`). 200 km minus 150 km, sampled temperature (K), 9408 values:

| Case | 18-30 km rms (max) | 30-45 km rms (max) | 45-60 km rms (max) | 18-60 km mean, rms (max) |
|---|---|---|---|---|
| direct, factored, table (fine grid 13, 3, 11) | 0.033 (0.20) | 0.054 (0.27) | 0.043 (0.26) | -0.0003, 0.045 (0.27) |
| linear time | 0.028 (0.18) | 0.044 (0.27) | 0.035 (0.22) | -0.0003, 0.037 (0.27) |
| automatic fine grid | 0.033 (0.20) | 0.054 (0.27) | 0.043 (0.25) | -0.0003, 0.045 (0.27) |

`temperature_simple` unchanged. Automatic choice (13, 3, 15) at 200 km, (13, 3, 13) at 150 km. The difference exceeds the 0.01 K rms quadrature target: do not mix widths; effect on wave amplitudes not measured.

**Speed against MATLAB** (2026-12-03; ERA5 reference, HIRDLS, SABER, MLS, 300 profiles each, 00-06 UTC, MATLAB's (10, 0.5, 1/80) grid): MATLAB core 1570 s for 80,252 measurements (51 per second, including model loading). Default mode, direct method, automatic fine grid, 4 threads (`validation/compare_default_with_matlab.py --default-stride 1`): 43.3 s (1850 per second), about 36 times faster; default minus MATLAB 0.13 K rms. Factored method not timed on this track.

## Native levels, then gridded (2026-12-04)

With `atmosgw-curate` branch `gridding-split` (2199b8c, unreleased), `load_limb_sounders` returns native levels and `grid_limb_sounders` grids them. The model is now sampled at the native levels and gridded with `grid_limb_sounders(model, like=obs_g)`; until 0.2.0 it was sampled at the gridded positions (the loader gridded). New minus old on the 18-60 km, 0.5 km grid: HIRDLS, SABER, MLS, 2007-01-01, ERA5 (lnsp), every 50th profile, nearest time, factored method, both with each instrument's `[sampling]` counts; old = `sample_model(obs_g, ...)` with `obs_g = grid_limb_sounders(obs)`. Values: grid points with a value in both (none had a value in only one). K:

| Instrument | values (native sampled) | mean | rms | max (at) | rms 18-30 / 30-45 / 45-60 km | `temperature_simple` rms (max) |
|---|---|---|---|---|---|---|
| HIRDLS | 9,520 (13,362) | -0.004 | 0.042 | 0.48 (18 km) | 0.051 / 0.044 / 0.030 | 0.068 (0.85) |
| SABER | 2,465 (4,950) | -0.001 | 0.011 | 0.14 (18 km) | 0.017 / 0.009 / 0.006 | 0.034 (0.65) |
| MLS | 5,950 (2,648) | -0.038 | 0.130 | 1.12 (48.5 km) | 0.082 / 0.075 / 0.188 | 0.29 (4.19) |

- Native levels between 18 and 60 km are a median 0.7 km (HIRDLS), 0.4 km (SABER) and 1.4 km (MLS) apart, the same order as the change.
- Largest 1 % of differences: HIRDLS 18-52 km (median 27 km), SABER 18-42 km (median 19 km), MLS 46-55 km, around the stratopause, where linear interpolation between MLS levels cuts the curvature (45-60 km mean -0.10 K). Cause of the HIRDLS and SABER maxima at 18 km not examined.
- `temperature_simple` (no blob) changes more than `temperature`: the blob already smooths over the level spacing.
- Above the 0.01 K rms quadrature target for HIRDLS and MLS: do not mix outputs of the two ways.
- Real models (`tests/test_real_models.py`, native levels, 18-60 km): every measurement the plan can sample has a value; blob minus point 0.14-0.21 K rms (HIRDLS), 0.32-0.42 K (SABER), 1.27-1.52 K (MLS), largest 3.1, 4.5, 8.2 K; lag-1 correlation 0.41-0.86. Each output grids with `like=` and validates.
- Synthetic (`tests/test_output.py`): irregular levels, NaN padding and a removed point are not sampled; the gridded model equals a field linear in height at the grid heights to 2e-4 K and is NaN exactly where `obs_g` is; `like=` refuses a model sampled 1e-6 degree away.

## AIRS speed (2026-12-04)

ERA5, 2020-01-20, granule 100, the first 20 scans (1,800 footprints). 4 threads, a 16 GiB address cap, `memory_budget` 2 GiB, the characterisations' nodes (9 x 9 x 201). Per granule = per footprint x 12,150.

| | 2-D per footprint (per granule) | 3-D per footprint (per granule) | peak RSS 2-D / 3-D |
|---|---|---|---|
| direct, stage 1 (2c6c4ad) | 45 ms (9.1 min) | 106 ms (21.4 min) | 0.58 / 0.41 GiB |
| direct, stencil computed once | 34 ms (6.8 min) | 76 ms (15.4 min) | 0.56 / 0.39 GiB |
| column method | 8.7 ms (1.8 min) | 14.1 ms (2.9 min) | 0.31 / 0.37 GiB |
| column method, whole granule | 8.7 ms (1.8 min) | 13.4 ms (2.7 min) | 0.99 / 1.06 GiB |

- Computing the nodes' horizontal stencil once leaves the results bit-identical (real data and the synthetic cases).
- Column method against the direct method: largest differences 2.5e-12 K (2-D) and 5.0e-12 K (3-D), 1e-14 in the fractions; the same NaN patterns; `temperature_simple` identical. On synthetic swaths (`tests/test_nadir.py`): 3.3e-12 K.
- Speed-up of the column method: 3-D 6.2 times fewer nodes. The 15 km level (FWHM 321 km) covers the whole 0-100 km grid, so every column does too. Without the 15 and 18 km levels (`height_range=(20, 60)`, as MATLAB), the columns have 21 % fewer nodes and the direct method 26 % fewer. 2-D: 3 times fewer nodes (the three channels' kernels each cover 10-80 km).
- What remains is mostly the stencil itself: about 40 % is NumPy's sort in `np.unique` of the stencil columns on ERA5's hybrid levels. The rest is evaluation, node placement and `reckon`.

## AIRS against MATLAB, automatic counts, full day (2026-12-05)

MATLAB reference: Model-Sampling 42bf4c2 (`oif_airs.m`, `oif_airs_2d.m` with all three channels, `sampling_core_v3.m` defaults), R2024b, ERA5 2020-01-20, granules 100 (tropics, night), 11 (mid-latitudes, day), 14 (Arctic, night); scripts and outputs in scratch, not kept.

- Inputs: positions identical; centre pressures identical (3-D), within 0.05 km rms (2-D); footprint widths identical (MATLAB X along travel = Python y).
- `temperature_simple` against MATLAB's `TSimple`: 3-D within 1e-4 K; 2-D 0.08-0.21 K rms (centre altitudes differ by up to 0.5 km, MATLAB's kernel median on 0.5 km steps).
- Blob averages, Python's own rules minus MATLAB: 3-D 0.44-0.63 K rms, by level from +0.05 K (24-27 km) to +1.4 K (60 km); 2-D channel means +0.5 to +1.1 K (4mu), -0.7 to +0.5 K (15mu_high), +0.7 to +1.4 K (15mu_low). Python's per-footprint widths and kernels against MATLAB's granule latitude and row kernel: 0.02-0.24 K rms.
- The blob differences are Q1, Q2 and Q9, larger than for limb sounders because AIRS kernels are deep: given MATLAB's inputs, fixed surface pressure, its kernel cuts (MinZContrib, padding, 97 % cut) and its weights per log-pressure node, Python reproduces MATLAB's 2-D values to 0.01-0.02 K rms (granule 100, 15 scans). The kernels are weights per km (maintainer, 2026-12-05), so Python's values stand. 3-D not emulated; the same causes are assumed.
- Automatic counts, granule 100: 2-D 5 x 5 x 401 (0.005 K rms estimated), 3-D 3 x 3 x 401 (0.004 K); the characterisation's 9 x 9 x 201 is 0.011-0.014 K rms (its 0.5 km vertical spacing). Sampling 105 to 63 s (2-D), 119 to 27 s (3-D), plus 104 s and 67 s to choose.
- Full day, 2-D, those counts, 240 granules: all sampled and gridded with `like=`, no NaN, `temperature_simple` and the fractions gridded; median 94 s per granule. Model minus observation: +0.75 K (4mu), -1.01 K (15mu_low), +0.29 K (15mu_high).

## Not yet checked

- Real model files beyond those above (other days; MERRA-2 and JRA-3Q against any reference; `GriddedField.from_dataset` on a real file).
- Size of differences from the MATLAB sampler (node range and cut, vertical node spacing): ERA5 2007-01-01 only (`docs/quirks.md`).
- The `track_offset` line-of-sight rule on real data.
- R7 (interpolate within each column, then horizontally) against a pressure-level product of the same model.
- Instrument values (widths, line-of-sight rules): see `docs/characterisations.md` for sources and what is UNVERIFIED.
- Oblique limb geometry: limb plans with an angle other than 90 degrees raise `NotImplementedError` (`tests/test_methods.py::test_every_route_refuses_a_non_limb_vertical_viewing_angle`); nadir plans slant (AIRS).
- The relations in `docs/theory/relations.md` are new derivations, checked numerically, not yet reviewed by a second person.

## Limitations

- No interpolation between the last latitude row and the pole.
- No minimum `valid_weight_fraction` (by decision); filter on `on_grid_fraction` and `valid_weight_fraction`.
- The +Y side of the blob is pinned only by `test_plus_x_is_at_bearing_a_and_plus_y_at_a_minus_90`.
- Plan, weight table, `fixed_mask` and results are outside `memory_budget`.
- `time="linear"` costs twice as much as nearest; a changed surface pressure invalidates dependent rows.
- Default node counts come from ERA5 (four days of 2007) and analytic waves; blobs cut by model top or surface (likely n^-1) were not sampled. The automatic choice relies on a 2 % subsample being representative (`fine_grid_choice` records what was checked).
- `mask_from_field` and `GriddedField.values` read a whole time step.
- Non-Gaussian kernels and non-limb viewing are not implemented.
- Vertical distances are standard-atmosphere kilometres (as MATLAB's `p2h`) (`docs/quirks.md`, K5).
- A fixed mask given to `build_weights` wins over the field (`docs/usage.md`).
