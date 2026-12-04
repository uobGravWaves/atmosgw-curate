# Differences from the MATLAB sampler

The reference is `sampling_core_v3.m` and `common/gaussian_blob.m` of github.com/corwin365/Model-Sampling at commit 9e2c32b (line numbers below refer to it; `CreateTracks/oif_mergedlimb.m` is the track generator). Sizes are UNVERIFIED unless a number is given (see `docs/validation.md`).

## Deliberate differences

**Q1. Nodes: full Cartesian product to 4 sigma, no cut.** MATLAB takes nodes to `BlobScale` sigma (default 3), keeps the highest-weight nodes reaching `MinSignal` (0.97) of the total weight and renormalises (`sampling_core_v3.m` lines 639-655). Here nodes span +/- `extent_sigma` (default 4) sigma, every node is used, and the per-blob point counts (`fine_grid`) are chosen automatically for each model and day, starting from each instrument's `[sampling]` counts, to 0.01 K rms. Undoing MATLAB's extent and cut changes its result by 0.015 K rms (HIRDLS), 0.025 K (SABER), 0.14 K (MLS) on ERA5, 2007-01-01.

**Q2. Vertical nodes evenly spaced in height, Gaussian in height.** MATLAB spaces vertical nodes evenly in log10 pressure and multiplies the weights with no change-of-variable factor (`gaussian_blob.m` lines 73, 92), so the effective vertical weight is the Gaussian divided by the local scale height. Here nodes are evenly spaced in standard-atmosphere altitude. Giving MATLAB's nodes the height measure changes its result by 0.015 K rms (HIRDLS), 0.014 K (SABER), 0.20 K (MLS; mean +0.13 K, deep blobs).

**Q3. Float64 throughout.** MATLAB converts node positions and pressures to single for interpolation (`sampling_core_v3.m` lines 727-728). Here everything is float64.

**Q4. Pressure in hPa.** MATLAB stores track pressure as log10 (line 217). Here it is hPa, and vertical interpolation is explicitly linear in log(pressure).

**Q5. Line of sight from the data.** MATLAB takes the horizontal view angle from a data variable or from the track bearing minus a fixed offset (`oif_mergedlimb.m` lines 171-186). Here the rule is in each instrument's characterisation file (`file_variable`, `saber_los` or `track_offset`, the MATLAB recipe) and the azimuth used is returned as `horizontal_viewing_angle`.

**Q6. Circular mean of longitude in the `track_offset` rule.** MATLAB averages longitudes arithmetically (`oif_mergedlimb.m` lines 180-181), giving wrong bearings for profiles straddling +/-180 degrees (6 azimuths off by 43 to 175 degrees in 3 of 5553 HIRDLS profiles, 2007-01-01). Here the mean is circular; `make_plan(..., lon_mean="arithmetic")` reproduces MATLAB.

**Q7. Levels that vary between columns.** MATLAB uses one fixed pressure axis (lines 305-339), so hybrid-level data must be converted by a separate step (UNVERIFIED how the group's loaders do it). Here a `GriddedField` can keep the model's own levels and interpolation in the vertical is done per column before horizontal combination (`docs/theory/relations.md`, R7). The difference from MATLAB's pre-processing is not measured; the MATLAB-matching mode refuses such fields.

**Q8. Linear interpolation in time is available.** MATLAB takes the nearest model step only (K4). Here `time="linear"` is an option (R10); the default stays nearest.

**Q9. ERA5 with one fixed surface pressure.** MATLAB's `load_era5.m` gives every column the pressure axis of ps = 636 hPa. Here each column uses its own `lnsp`; `open_era5(..., surface_pressure="matlab")` reproduces MATLAB. Real minus fixed, 2007-01-01 (HIRDLS geometry, 278 profiles, nodes (33, 9, 61), `validation/era5_surface_pressure_difference.py`): above 18 km rms 2.2e-4 K or less; at 12-18 km rms 0.99 K (largest 4.7 K); below 12 km rms 10.9 K (largest 28.7 K). The fixed axis is harmless above 18 km and wrong below.

**Q10. JAWARA and JRA-3Q drop their end levels in MATLAB.** `load_jawara.m` and `load_jra3q.m` keep `Prs(2:end-1)`. Here all levels are kept except entirely missing ones; `matlab_levels=True` reproduces MATLAB. No MATLAB comparison of values has been made.

**Q11. MERRA-2.** `load_merra2.m` reads `MERRA2_<version>.inst3_3d_asm_Nv.<date>.SUB.nc4` with a fixed table of 72 pressures, not the group's `merra2_t_YYYYDDD.nc`. `open_merra2` uses the files' own mid-level pressure `PL`; no MATLAB comparison exists.

## Kept as MATLAB

**K1. Centre rule.** A measurement whose centre pressure is outside the model's vertical range gets no value, whatever part of the blob lies inside (`sampling_core_v3.m` lines 585-588). Nothing equivalent applies horizontally.

**K2. Missing data.** A node with no value is dropped and the other weights renormalised (`IncludeNaNs`, lines 735-738); there is no minimum on the weight with a value. Neighbour rule: `docs/theory/relations.md` (R6).

**K3. No inheritance of the observation mask.** MATLAB skips only measurements with NaN geolocation, pressure, time or angles (lines 578-582). Here a measurement is sampled wherever those are finite, whether or not the observation was valid, so the output has no gaps where the observation had them.

**K4. Nearest model time step.** The nearest step is used (line 722), a tie taking the earlier step. There is no time interpolation by default (Q8).

**K5. Vertical distances in standard-atmosphere kilometres.** As MATLAB (`gaussian_blob.m` lines 33, 92, `p2h`), heights are US Standard Atmosphere altitudes, so vertical widths are true kilometres only where the model's scale height matches.

## Where the published description and the MATLAB code differ

Wright and Hindley (2018, ACP 18, 13703; "WH2018"), Appendix A, differs from the code in three places. The default mode follows neither exactly (Q1, Q8); the MATLAB-matching mode follows the code.

**P1. Time.** WH2018 Sect. A2 interpolates linearly in time; the code takes the nearest step (K4). Default here: nearest; `time="linear"` is the paper's choice (Q8).

**P2. Weight cut.** WH2018 Sect. A3.2 and Fig. A1 (step C.v) keep a cumulative 99 % of the weight; the code's `MinSignal` is 0.97 (Q1). The MATLAB-matching mode uses 0.97 (`min_signal`); the default mode keeps every point.

**P3. Vertical viewing angle.** WH2018 Sect. A1 defines beta "anticlockwise from instrument nadir", 90 degrees for limb sounders. The code's `ViewAngleZ` is the tilt of the weighting volume from the vertical (0 for limb tracks, `oif_mergedlimb.m` line 197; the zenith angle for AIRS), not beta. The plan's `vertical_viewing_angle` is beta; for limb sounders the code's tilt is 90 - beta, and the MATLAB-matching mode converts it so. The nadir mapping is to be settled with N1.

## Not implemented

**N1. Oblique viewing (nadir sounders).** MATLAB shears each node by altitude x tan(`AngleZ`) (lines 664-671). No method here implements it: any measurement with `vertical_viewing_angle` other than 90 raises `NotImplementedError`. Only limb sounders are supported.

## Not yet compared

MATLAB's interpolant objects (`griddedInterpolant`, `scatteredInterpolant`) and behaviour at the poles are not compared with MATLAB output beyond what the references exercise. The combined effect of Q1 and Q2 is measured (`docs/validation.md`); Q3 is not separated.

## MATLAB-matching mode

`sample_model(..., mode="matlab")` reproduces the MATLAB computation step by step (undoing Q1-Q3 and Q6, and with MATLAB's sigma = FWHM / 2.355 where the default mode uses FWHM / 2.3548, 8.6e-5 relative) for comparison with MATLAB reference outputs; details in `tests/test_matlab_*.py` and `docs/validation.md`. Still UNVERIFIED: a full run on a single-class (float32) track; the summation order of single-precision `sum`; the last element of colons whose length is near an integer; single-precision `exp`, `sin`, `cos`, `atan2`, `log10` to the last bit; `griddedInterpolant`'s NaN rule for zero-weight corners and its arithmetic; longitudes within 0.01 degree of a pole.
