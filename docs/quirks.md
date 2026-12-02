# Differences from the MATLAB sampler

The reference is `sampling_core_v3.m` and `common/gaussian_blob.m` of github.com/corwin365/Model-Sampling at commit 9e2c32b (line numbers below are in that commit; `CreateTracks/oif_mergedlimb.m` is the track generator). Only what has been read in that source is stated. No before/after comparison against MATLAB output has been made yet, so the size of each effect is UNVERIFIED unless a number is given (see `docs/validation.md`).

## Deliberate differences

**Q1. Nodes: full Cartesian product to 4 sigma, no cut.** MATLAB takes nodes out to `BlobScale` standard deviations, default 3 (`sampling_core_v3.m` line 102; `gaussian_blob.m` lines 22-23), then keeps only the highest-weight nodes whose cumulative weight reaches `MinSignal` times the total, default 0.97 (line 100; the ranking and cut are lines 639-649), and renormalises (line 655). Here the nodes span +/- `extent_sigma` (default 4) sigma and every node of the full Cartesian product is used (default 33 x 9 x 13, provisional, to be settled by a sensitivity study). The weights are normalised to sum to 1 over the product.

**Q2. Vertical nodes evenly spaced in height, with the Gaussian in height.** MATLAB spaces the vertical nodes evenly in log10 pressure (`FineGrid(3)` is in "vertical decades p", line 105; `gaussian_blob.m` line 73), evaluates the Gaussian of height at them (line 92) and multiplies the three weights (line 102) with no factor for the change of variable. The effective vertical weight is therefore the Gaussian divided by the local scale height (the density of nodes per km), a slow variation across the blob; the size of that effect is UNVERIFIED. Here the nodes are evenly spaced in altitude (US Standard Atmosphere altitude of the measurement pressure plus the offset) and the weights are the Gaussian in altitude.

**Q3. Float64 throughout.** MATLAB converts node positions and pressures to single precision for the interpolation (`sampling_core_v3.m` lines 727-728, 744-745, when `ScatteredInt` is not 1; `gaussian_blob.m` line 73). Here everything is float64 (model values may be stored as float32; they are read as float64).

**Q4. Pressure in hPa.** MATLAB stores the track pressure as log10 (`sampling_core_v3.m` line 217 and the comment at line 572). Here pressure is in hPa throughout and interpolation in the vertical is linear in log(pressure) explicitly.

**Q5. Line of sight from the data.** MATLAB takes the horizontal view angle from a variable in the data or, for instruments without one, from the bearing of the track minus a fixed offset (`oif_mergedlimb.m` lines 171-186: `wrapTo180(360-((360-Azim)+ViewAngle))`, which is `Azim - ViewAngle`, line 185). Here the rule is part of each instrument's characterisation file (`file_variable`, `saber_los` or `track_offset`, the last the MATLAB recipe) and the azimuth used is returned as `line_of_sight_azimuth`.

**Q6. Circular mean of longitude in the `track_offset` rule.** MATLAB averages each profile's longitudes arithmetically (`nanmean`, `oif_mergedlimb.m` lines 180-181), so a profile whose levels straddle +/-180 degrees gets a mean near 0 and a wrong track bearing (3 of 5553 HIRDLS profiles on 2007-01-01, giving 6 azimuths off by 43 to 175 degrees). Here the mean is circular (atan2 of the mean sine and cosine). The arithmetic mean would be reproduced only by a future MATLAB-matching mode, which does not exist yet.

## Kept as MATLAB

**K1. Centre rule.** A measurement whose centre pressure is outside the model's vertical range gets no value (`sampling_core_v3.m` lines 585-588; the limits are the settings, narrowed to the model's levels at lines 305-313 and, for a zero minimum, line 441), whatever part of the blob lies inside. Nothing equivalent applies horizontally.

**K2. Missing data.** A node with no value is dropped and the weights of the others renormalised (`IncludeNaNs`, lines 735-738); no minimum on the weight with a value is imposed. The neighbour rule is stated in `docs/theory/relations.md` (R6).

**K3. No inheritance of the observation mask.** MATLAB removes the observed temperature before sampling (`oif_mergedlimb.m` line 167) and skips only measurements whose longitude, latitude, pressure, time or angles are NaN (`sampling_core_v3.m` lines 578-582). Here a measurement is sampled wherever its geolocation, pressure, time, azimuth and widths are finite, whether or not the observed temperature was valid or flagged; the output has no gaps where the observation had them, and states `derived` or `not_computed` only for the sampled value.

**K5. Vertical distances in standard-atmosphere kilometres.** As MATLAB (`gaussian_blob.m` lines 33 and 92, `p2h`; `sampling_core_v3.m` line 668), heights and vertical offsets are altitudes of the US Standard Atmosphere for the pressure, not geometric heights above the real Earth: the vertical widths in kilometres are true kilometres only where the model's scale height matches the standard atmosphere's.

**K4. Nearest model time step.** The step nearest the observation time is used (line 722); a tie is taken as the earlier step (MATLAB's `min` returns the first of equal values, the earlier step if the model times ascend), and there is no interpolation in time.

## Not implemented

**N1. Oblique viewing (nadir sounders).** MATLAB slides each node across the line of sight by altitude x tan(`AngleZ`) (`sampling_core_v3.m` lines 664-671). The plan carries `view_zenith_angle`, but no route implements the shift: the direct and factored routes, `build_weights` and `sample_model` all raise `NotImplementedError` if any sampled measurement has a non-zero angle, rather than ignoring it. Only limb sounders (angle 0) are supported.

## Not yet compared

The horizontal and vertical interpolation of MATLAB's interpolant objects (`griddedInterpolant`, `scatteredInterpolant`), the exact behaviour at the poles, and the effect of Q1-Q3 on results have not been compared with MATLAB output.
