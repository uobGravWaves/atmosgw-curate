# Differences from the MATLAB sampler

Reference: `sampling_core_v3.m` and `common/gaussian_blob.m` of github.com/corwin365/Model-Sampling, commit 9e2c32b. Sizes are UNVERIFIED unless a number is given (`docs/validation.md`).

## Deliberate differences

**Q1. Nodes: full Cartesian product to 4 sigma, no cut.** MATLAB keeps nodes to 3 sigma (`BlobScale`), then the highest-weight ones reaching `MinSignal` (0.97) of the total, and renormalises (lines 639-655). Here nodes span +/- `extent_sigma` (default 4), all are used, and `fine_grid` counts are set per model and day to 0.01 K rms. Undoing MATLAB's extent and cut changes its result by 0.015 K rms (HIRDLS), 0.025 K (SABER), 0.14 K (MLS) on ERA5, 2007-01-01.

**Q2. Vertical nodes even in height.** MATLAB spaces them evenly in log10 pressure with no change-of-variable factor (`gaussian_blob.m` lines 73, 92), so the weight is the Gaussian divided by local scale height. Here nodes are even in standard-atmosphere altitude. Giving MATLAB's nodes the height measure changes its result by 0.015 K rms (HIRDLS), 0.014 K (SABER), 0.20 K (MLS; mean +0.13 K, deep blobs).

**Q3. Float64 throughout.** MATLAB converts node positions and pressures to single (lines 727-728).

**Q4. Pressure in hPa.** MATLAB stores track pressure as log10 (line 217). Here vertical interpolation is explicitly linear in log(pressure).

**Q5. Line of sight from the data.** MATLAB uses a data variable or track bearing minus a fixed offset (`CreateTracks/oif_mergedlimb.m` lines 171-186). Here each instrument's characterisation file sets the rule (`file_variable`, `saber_los`, `track_offset`); `horizontal_viewing_angle` is returned.

**Q6. Circular mean of longitude in `track_offset`.** MATLAB averages longitudes arithmetically (`oif_mergedlimb.m` lines 180-181), so bearings across +/-180 degrees are wrong (6 azimuths off by 43 to 175 degrees in 3 of 5553 HIRDLS profiles, 2007-01-01). `make_plan(..., lon_mean="arithmetic")` reproduces MATLAB.

**Q7. Levels that vary between columns.** MATLAB uses one fixed pressure axis (lines 305-339); how the group's loaders convert hybrid levels is UNVERIFIED. Here a `GriddedField` keeps the model's levels and interpolates per column first (S-R7). Difference not measured; the MATLAB-matching mode refuses such fields.

**Q8. Linear interpolation in time is available.** `time="linear"` (S-R10); MATLAB and the default use the nearest step (K4).

**Q9. ERA5 surface pressure.** MATLAB's `load_era5.m` gives every column the pressure axis of ps = 636 hPa. Here each column uses its own `lnsp`; `open_era5(..., surface_pressure="matlab")` reproduces MATLAB. Real minus fixed, 2007-01-01 (HIRDLS geometry, 278 profiles, nodes (33, 9, 61), `validation/era5_surface_pressure_difference.py`): above 18 km rms 2.2e-4 K or less; 12-18 km rms 0.99 K (largest 4.7 K); below 12 km rms 10.9 K (largest 28.7 K).

**Q10. JAWARA and JRA-3Q end levels.** `load_jawara.m` and `load_jra3q.m` keep `Prs(2:end-1)`. Here all but entirely missing levels are kept; `matlab_levels=True` reproduces MATLAB. Values not compared.

**Q11. MERRA-2.** `load_merra2.m` reads `MERRA2_<version>.inst3_3d_asm_Nv.<date>.SUB.nc4` with a fixed table of 72 pressures, not the group's `merra2_t_YYYYDDD.nc`. `open_merra2` uses the files' `PL`; not compared.

**Q12. Native levels, then gridded.** MATLAB's track generator interpolates the profiles to 5-60 km every 0.5 km (`Settings.HeightScale`) and samples those points. Here the model is sampled at the instrument's native levels and then gridded with the observations' settings (`grid_limb_sounders(model, like=obs_g)`), so the gridding smooths model and observations alike. Against sampling at the gridded points, ERA5, 2007-01-01: 0.042 K rms (HIRDLS), 0.011 K (SABER), 0.13 K (MLS) (`docs/validation.md`). The MATLAB-matching mode samples whatever positions it is given.

**Q13. No sampling outside the model's time coverage.** MATLAB (line 722) and the MATLAB-matching mode take the nearest step however far the measurement is from it. Here, with `time="nearest"`, a measurement more than half the first (last) model interval before the first (after the last) step is not sampled; a one-step model is still used for every time, with a warning (2026-12-06).

## Kept as MATLAB

**K1. Centre rule.** A measurement whose centre pressure is outside the model's vertical range gets no value (lines 585-588); no horizontal equivalent.

**K2. Missing data.** A node with no value is dropped and the other weights renormalised (`IncludeNaNs`, lines 735-738); no minimum valid weight. Neighbour rule: S-R6.

**K3. No inheritance of the observation mask.** Only measurements with NaN geolocation, pressure, time or angles are skipped (lines 578-582), so output has no gaps where the observation had them.

**K4. Nearest model time step.** Line 722; a tie takes the earlier step.

**K5. Vertical distances in standard-atmosphere kilometres.** As MATLAB (`gaussian_blob.m` lines 33, 92, `p2h`); true kilometres only where the model's scale height matches.

## Where the published description and the MATLAB code differ

Wright and Hindley (2018, ACP 18, 13703; "WH2018"), Appendix A, differs from the code in the places below. The MATLAB-matching mode follows the code; the default follows neither exactly (Q1, Q8).

**P1. Time.** WH2018 Sect. A2 interpolates linearly; the code takes the nearest step (K4). Here the default is nearest; `time="linear"` is the paper's choice.

**P2. Weight cut.** WH2018 Sect. A3.2 and Fig. A1 (step C.v) keep a cumulative 99 % of the weight; the code's `MinSignal` is 0.97 (Q1). The MATLAB-matching mode uses 0.97 (`min_signal`); the default keeps every point.

**P3. Vertical viewing angle (settled).** WH2018 Sect. A1 defines beta "anticlockwise from instrument nadir". Here beta is measured locally: the angle of the look direction from the local downward vertical at the measurement, 0-90 (90 for limb sounders; for AIRS the zenith angle at the footprint, up to 56.9 degrees). Whether beta slants the blob depends on `vertical_kernel`: "across_line_of_sight" (limb) no slant; "along_line_of_sight" (nadir) nodes at height z move along the line of sight (`nadir`). The code's `ViewAngleZ` is the tilt from the vertical (0 for limb tracks, `oif_mergedlimb.m` line 197; the zenith angle for AIRS); the MATLAB-matching mode converts limb beta as 90 - beta.

**P4. AIRS geometry.** WH2018 Sect. A1 gives AIRS alpha as "directly below" and beta as the signed cross-track angle from the travel axis (-49.5 to 49.5 degrees), and tilts by a density-weighted rotation (A3.2) with circular 13.5 km footprints (App. B). Here (maintainer's decisions D1-D5, 2026-12-04): alpha across track away from the satellite, beta the zenith angle at the footprint; a shear along the line of sight from the ground, traced as a straight line on a sphere (as `sampling_core_v3.m` from 42bf4c2; its earlier flat shear, z tan(beta), 0.82 km more at 40 km and the edge zenith angle, is the private plan attribute `slant = "flat"`); footprints growing with slant range (`oif_airs.m`). Compared with MATLAB in `docs/validation.md` (2026-12-05). Also different from MATLAB on purpose: 3-D widths bilinear in latitude and day of year and per footprint (MATLAB: nearest cell, one granule-mean latitude); 2-D kernels blended per footprint (MATLAB: 1-degree bands, the modal kernel of each scan row); one 0-100 km grid of nodes even in height (Q2); the slant-column method (the direct method's sum in another order).

## Not implemented

**N1. Oblique viewing (closed for AIRS).** Nadir plans slant as P3 and P4; limb plans with beta other than 90 still raise `NotImplementedError`. Nadir plans are sampled by the column and direct methods: the factored and table methods and the MATLAB-matching mode refuse them. The automatic node counts handle them (stage 2), checked with the column method on whole footprints.

**N2. AIRS 3-D per-level diagnostics (closed).** `temperature_simple`, `on_grid_fraction` and `valid_weight_fraction` are in 3-D swath outputs again: `grid_nadir_sounders` interpolates every level variable from atmosgw-curate 0.12.

## Not yet compared

`griddedInterpolant`, `scatteredInterpolant` and pole behaviour beyond what the references exercise; Q3 separately from Q1 and Q2.

## MATLAB-matching mode

`sample_model(..., mode="matlab")` reproduces the MATLAB computation step by step: Q1-Q3 and Q6 undone, sigma = FWHM / 2.355 against the default FWHM / 2.3548 (8.6e-5 relative). Details: `tests/sample/test_matlab_*.py`, `docs/validation.md`. Still UNVERIFIED:

- a full run on a single-class (float32) track;
- summation order of single-precision `sum`;
- last element of colons whose length is near an integer;
- single-precision `exp`, `sin`, `cos`, `atan2`, `log10` to the last bit;
- `griddedInterpolant`'s NaN rule for zero-weight corners, and its arithmetic;
- longitudes within 0.01 degree of a pole.
