# Validation record

What has been checked in stage 1 (the direct, factored and weight-table routes), with numbers, tolerances and reasons. Run on 2026-12-02, Linux x86-64, Python 3.12.4, numpy 2.5.5, scipy 1.18.1, xarray 2026.9.0, `atmosgw-curate` v0.8.0 interfaces. Test counts: 119 passed, 0 skipped (`pytest`); `ruff check .` clean; `pytest --doctest-modules src` passes (6 passed; 4 examples are marked to be skipped because they need observation files).

Everything here is against exact analytic answers, against other routes of this package, or against `scipy`. Nothing has been compared with MATLAB output yet.

## Checked

**Quadrature and templates** (`tests/test_templates.py`). Weights sum to 1 within 1e-14 (rounding of a sum of up to a few thousand float64 numbers); axes are symmetric to 1e-15; the product over the full Cartesian product (33 x 9 x 13) sums to 1. `nodes_required` meets the alias bound of relation R2 and the next smaller odd count does not. A node at +X lies at bearing A from the centre and a node at +Y at bearing A - 90, for A = 0, 37, 90, 227 and -170, to 1e-6 degree at 100 km (the round trip through two spherical formulas is exact to about 1e-12 degree; the bound is loose on purpose).

**Plane waves against the exact Gaussian response** (`tests/test_engine_analytic.py`, R1). The direct route, with a measurement at the wave's reference point, 5 azimuths and 4 waves (wavelengths 400 km along; 60 km across; 8 km vertical; and a combined wave), 8 phases fitted to a cosine and sine part. Nodes from `nodes_required` (eps = 1e-7, 13-15 nodes per axis) and extent 6 sigma. Largest error 1.9e-8 of the amplitude in the cosine part and 7e-14 in the sine part (tolerance 1e-5; expected from the alias bound 1e-7 and truncation 2e-9). The point value equals the wave to 1e-9 K.

**Oblique-wave geometry** (same file). Blob 150 x 20 km FWHM (sigma 63.69 x 8.49 km), k_along = 0.012 and k_across = 0.02 rad/km in the blob frame, for A = 30, 120, 210 and -50. True response 0.73597; sampled 0.73597 (agreement within 1e-4 required). Wrong geometries: mirrored azimuth (-A and 180 - A) 0.33176 (A = 30, 120, 210) or 0.38102 (A = -50); swapped axes 0.44188. Each differs from the sampled value by more than 0.29 (0.05 required), so a mirrored azimuth or swapped axes would fail the test. A blob displaced by 20 km from the wave's reference point gets the phase of its centre to 3e-6 of the amplitude (tolerance 1e-4: sphere against tangent plane).

**Gridded fields** (`tests/test_gridded.py`). Stencil weights sum to 1 (1e-14). Interpolation agrees with `scipy.interpolate.RegularGridInterpolator` (bilinear in latitude and longitude, linear in log pressure, periodic in longitude) to 1e-9 K on random points (the same formula in a different operation order; values near 250 K round at 1e-13). A constant field gives the constant to 1e-12 K. Unsorted levels and descending latitude give identical fields. A global grid wraps across the dateline and between its last and first columns (1e-12); a regional grid edge gives `on_grid_fraction` below 1 and a value renormalised over the nodes on the grid (checked against an independent calculation on a field linear in longitude to 1e-9 K). A NaN cell drops exactly the nodes that use it, checked against `scipy` (1e-9 K, and the weights to 1e-12). Zero support gives NaN and zero fractions; a centre pressure outside the vertical range gives NaN though part of the blob is inside; the nearest time step is taken with ties to the earlier; `model_time` and the offset are as stated (exact in float64). An analytic field put on a 0.25 degree, 1 km grid gives a blob value within 0.0103 K of the analytic sample (tolerance 0.03 K for a 2 K wave: interpolation error of the grid).

**The three routes agree** (`tests/test_routes.py`, `tests/test_weights.py`, R5). Direct, factored and table-applied results agree to 1e-10 K on non-constant global and regional fields (background plus an oblique wave, several azimuths, with and without two model time steps), including `temperature_point`, both fractions and the model time outputs; the limit is the rounding of sums of a few thousand products in different orders (about 1e-13 K; the largest difference seen is 8e-13 K). Clipping at a regional edge and above the top level stays separable and equals the direct route; zero support and the centre rule give the same NaN and zero fractions in all routes; every stored table row sums to 1 within 1e-12 with positive weights; a table refuses a field on another grid; every route refuses a non-zero view zenith angle, and the factored route non-gridded fields; a table refuses a bare array, a plan other than its own (`plan=`) and a stored plan altered after the build; a NaN with non-zero weight sends the measurement to the node-level rule. `sample_model` gives the same dataset for every route (floats within one float32 spacing, 4e-5 K; other variables and all attributes equal apart from `options`).

**Fixed masks and exception rows** (`tests/test_weights.py`). A mask whose invalid cell cuts the nodes in a way that is not an outer product gives an exception row, which equals the direct route on a field with a cross term to 1e-10 K. The best rank-1 (separable) stand-in for that row's weights, renormalised, is wrong by 3.9e-4 K on the same field (second singular value 1.8e-3 of the first), 4 million times the agreement tolerance, so dropping exception rows would fail the test. One table applied to two fields with different NaN cells equals the direct route for both; where a blob is wholly on the grid `on_grid_fraction` is 1 and `valid_weight_fraction` is below 1. The check of separability is tested on the 2 x 2 diagonal case (weights diag(1/2, 1/2) have rank 2).

**Pipeline** (`tests/test_output.py`). `sample_model` output passes `validate(ds, "profile")` and goes through `detrend` and `analyse_waves(..., "limb_1d")`; a 10 km vertical wave through the blob keeps exactly the predicted fraction (0.56425 for a 4 km FWHM vertical blob, the ratio equal to 5 figures at every level in 30-48 km) and both the sampled and point profiles recover the 10 km wavelength. Instrument files in `characterisations/` all parse and give finite positive widths from 0 to 110 km.

## Stage 1 milestone (`benchmarks/stage1_milestone.py`)

One real HIRDLS day (2007-01-01, from `load_limb_sounders`, 5553 profiles x 85 levels, 472,005 measurements, all sampled) and `characterisations/hirdls.toml`; a global 1.5 degree model (240 x 121 points, 81 levels from 0 to 80 km every 1 km, one time step) holding a US-standard-like background and one analytic wave (500 km horizontal, 10 km vertical, 3 K) for field one and another (800 km, 7 km, 2 K) for field two. Default nodes (33, 9, 13). Times include `tracemalloc` overhead (a second run was not made without it); the machine had other work running. The BLAS in the sparse and dense matrix products used many threads.

| Step | Wall time | Peak memory (traced) |
|---|---|---|
| direct, field one | 272.8 s (1730 measurements/s) | 173 MB |
| factored, field one | 51.3 s (9200 measurements/s) | 146 MB |
| table build | 51.8 s | 401 MB |
| table apply, field one | 2.4 s | 376 MB |
| table apply, field two | 2.4 s | 395 MB |

Table: 472,005 separable rows, no exception or unsupported rows; 11,204,502 non-zeros; 207.1 MB (about 440 bytes per measurement).

Differences in `temperature` (472,005 values each, no NaN mismatches): direct against factored max 6.8e-13 K, rms 1.5e-13 K; direct against table max 8.0e-13 K, rms 1.5e-13 K. Field two through the same table against the direct route on every 20th profile (23,630 values): max 6.3e-13 K, rms 1.5e-13 K.

Oblique wave on the real geometry (2000 random measurements, a 300 km wave 35 degrees from north with a 10 km vertical wavelength, defined about each measurement's own position so that the plane-wave geometry is exact at its centre; each uses its own azimuth and widths): error against amplitude x response x cos(phase) max 6.6e-5, rms 2.7e-5 of the amplitude (4-sigma truncation gives about 6e-5). The mirrored-azimuth prediction differs from the true one by 0.289 rms and the swapped-axes prediction by 0.296 rms, so the test discriminates: the sampled values are 0.289 and 0.296 rms from them.

Pipeline: 556 profiles (every 10th), route auto (factored), a horizontally uniform 10 km vertical wave on the 1 km grid; `amplitude_voice` ratio sampled over point value, 25-50 km, 28,356 values: median 0.9665, std 0.0023, 5-95% range 0.9632-0.9706; predicted Gaussian response 0.9650. The 0.0015 offset and the spread come from the grid's linear-in-log-pressure interpolation of a 10 km wave, which the Gaussian response does not include.

## Not yet checked

- Comparison with the MATLAB sampler (`docs/quirks.md`): the size of the changes in node range, vertical node spacing and the cut of small weights is UNVERIFIED.
- Real model files (a model dataset read with `GriddedField.from_dataset`, its pressure and time conventions) and real observation days other than 2007-01-01; SABER and MLS geometry (`saber_los`, `track_offset` on real data).
- Hybrid or model-level vertical coordinates.
- The default node counts (33, 9, 13) and the 4 sigma extent: provisional until a sensitivity study (R2 gives a rule, not a verified choice).
- The instrument values themselves (widths, line-of-sight rules): see `docs/characterisations.md` for their sources and what is UNVERIFIED.
- Non-limb geometry: `view_zenith_angle` is carried in the plan, but oblique viewing is not implemented (MATLAB shifts each node across the line of sight by altitude x tan(angle), `sampling_core_v3.m` lines 664-671). Every route raises `NotImplementedError` for a non-zero angle (`tests/test_routes.py::test_every_route_refuses_a_non_zero_view_zenith_angle`).
- The relations in `docs/theory/relations.md` are new derivations, checked numerically as stated, not yet reviewed by a second person.

## Limitations

- No interpolation between the last latitude row and the pole: a blob near the pole on a grid that stops short of it is only partly supported.
- A value can come from a very small supported weight: no minimum `valid_weight_fraction` is imposed, by decision; `on_grid_fraction` and `valid_weight_fraction` let users filter.
- The +Y side of the blob is pinned only by the placement test (`test_plus_x_is_at_bearing_a_and_plus_y_at_a_minus_90`): a symmetric kernel makes it invisible to response tests.
- Hybrid levels and lazy block reads are not implemented (a whole time step is read at once).
- Non-Gaussian kernels and non-zero view zenith angles are not implemented.
- Vertical distances are standard-atmosphere kilometres (as MATLAB's `p2h`), true kilometres only where the model's scale height matches (`docs/quirks.md`, K5).
- A fixed mask given to `build_weights` wins over the field: a cell the mask marks invalid is treated as missing even where a field is finite (`docs/usage.md`).
