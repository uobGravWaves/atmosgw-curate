# Differences from MATLAB

Row labels are cited in code comments. "Revert" names a supported option; "historical" means only earlier code has the old behaviour (commit `66630f6`, 0.5.1, reproduces MATLAB-era loader results). Evidence: [`validation.md`](validation.md).

## Curate: loaders, gridding and analysis

"Both": MATLAB was changed the same way (a change from earlier results, not a current difference).

| ID | What differs | Representative size | Revert |
|---|---|---|---|
| Q1 | `h2p`/`p2h` implement the U.S. Standard Atmosphere 1976 [C-R1], -5 to 149 km (were isothermal layers at the wrong heights). Both. | Pressure from height was off by 15 % at 60 km; MLS heights by 1.1 km at 60 km. | historical |
| Q2 | Heights from -5 km get a pressure (were NaN below 0 km). Both. | Low-lying data only. | historical |
| Q3 | Pressures up to 1777.6 hPa (-5 km) are converted; higher ones are NaN (earlier result depended on the previous array element). Both. | Pressures above 1013.25 hPa only. | historical |
| Q4 | `haversine` clips its intermediate value to [0, 1]: nearly antipodal points give half a great circle, not NaN. Both. | Points within about 1e-7 degrees of antipodal; all others bit-identical. | none needed |
| Q5 | File search matches the path relative to each call's root (MATLAB `regexpdir` kept a session's first root). MATLAB fixed. | Only if the root path matched the pattern. | none needed |
| Q6 | Pressure is interpolated to the height grid in log(pressure) [C-R3] (except `nearest`, `next`, `previous`), not linearly. Both. | Largest overestimate removed: MIPAS 11 % (median 1.2 %), MLS 1.9 %; others below 0.5 %. | historical |
| Q7 | ALOMAR: each day's own `z_lidar` heights are used, not the first day's of the yearly file. Both. | 2007-06-01: median 0.39 K, up to 15.6 K (one level, 0.15 km). | historical |
| Q8 | MLS: of several files for a day, the newest version is used (listed in `multiple_matches`). Both. | 2026 days with v05-04 and v06: median 0.9 K at 40 km. | historical |
| Q9 | GNSS pressure (Pa) is converted to hPa. ACE pressure is in hPa (MATLAB: atm until 2026-12-07; both now). | Factor 100 (GNSS), 1013 (ACE); pressure only. | historical |
| Q10 | GNSS: profiles without per-level positions take the `MetaData` position; JPL hour-rounded times take the occultation id's time; fill value 9.97e36 is NaN (other variables kept; MATLAB blanks all). | Times off by up to an hour; 2007-01-01, 30 S-30 N: 2,727 profiles, now 1,100. | historical |
| Q11 | GNSS: one copy per occultation (finest original resolution, `PTRes`; in practice UCAR, then ROM SAF, then JPL). | 2007-01-01: 4,700 profiles, now 3,199; copies differ by a median 0.8 K. | `keep_duplicate_occultations=True` |
| Q12 | Box selection: a profile needs one level with both coordinates inside; `lon_range=(170, -170)` crosses the dateline. | SABER, longitude -1 to 1: 1 of 13 profiles was from the dateline. | historical |
| Q13 | Bad file points are found before interpolation, so they are not blended into plausible values; longitudes outside -180 to 360 are `bad_geolocation`. | One GNSS point in the real-data cases checked. | `keep_outliers=True` keeps values (states still set) |
| Q14 | Regridded nadir swaths: values placed at their native pixels (attribute `geolocation`); cross-track axis from the median of all scans per segment; scans under 0.5 or over 1.5 times the nominal width are `bad_geolocation`; partial granules get proportional rows; a box starts a new `segment` where rows were left out. | AIRS positions moved by a median 19 km, up to 72 km; temperatures median 0.007 K, max 1.1 K. | historical |
| Q15 | MLS screening of the data quality document: Status, Convergence, Quality, 261-0.00046 hPa fail → `instrument_flag`, removed; precision <= 0 alone → kept, `a_priori_dominated`. No cloud (ice water) screening. | 18-60 km: 0-0.17 % of points; about 22 % on native levels. | `instrument_qc=False` |
| Q16 | ALOMAR limb reader also reads the previous year's file for a start within 9 days of New Year. | No real session crosses New Year. | none needed |
| Q17 | HIRDLS negative-precision values kept, `a_priori_dominated`; SOFIE outside 15-88 km `instrument_flag`, removed. | HIRDLS: 0.3 % of points at 18-60 km marked; SOFIE none there. | `instrument_qc=False` |
| Q18 | `interp_type` "pchip", "spline", "makima" give values only where "linear" does (no silent extrapolation or bridging of missing levels). | GNSS 2007-01-02 "pchip": 99,041 of 225,457 temperatures had been invented. | historical |
| Q19 | HIRDLS, SABER, MIPAS, SOFIE: newest data version in the file name is used (as Q8); versions compare as integers (1.40 > 1.5); recorded in `multiple_matches`. | No day in the archive has two versions. | historical |
| Q20 | With `dx_cross`, the cross-track axis is centred, with a point on the middle (MATLAB: steps from the first scan's edge). | AIRS, `dx_cross=10`: median 0.11 K, max 6.8 K. | private `_cross_axis="first_scan"` |
| Q21 | SABER: event time from the orbit's start day plus `time` (which runs past 24 h after midnight). Both. | About 3.3 % of profiles (00:00 to about 01:35 UTC) were one day late. | historical |
| Q22 | SOFIE: event day from the per-event `Date`, not the file name. Both. | 123 of 122,278 events move by +24 h. | historical |
| Q23 | Default `mls_height="gph"` (MLS geopotential height [C-R4]) changes temperatures at fixed heights by up to about 6 K rms at 40 km; `altitude_source` records the source per point. Both (MATLAB `MLSHeight`). | Heights: median -0.5 km at 0.1 hPa. | `mls_height="pressure"` reproduces earlier results |
| Q24 | `wave_parameters`: swath wavenumbers rotated to east/north with grid directions at each point [C-R7], not one bearing per row. MATLAB fixed from 3d00f4d. | High-latitude AIRS: directions median 8.9 degrees, up to 75; flux within 1 %. | `matlab_compat=True` |
| Q25 | Planetary waves are fitted here (`pw_fit="hindley23"`, `pw_mode="live"` or `"saved"`), not read from MATLAB-made files: fixed 0.5 km heights, coefficients at the window centres, badly constrained fits NaN, MLS on geopotential heights. | Same inputs and fit heights: within 0.002 K of `pw_hindley_v2`. The GNSS files of 2001-2023 have longitudes 180 degrees wrong on many levels. | MATLAB files: `"Misc"`, `pw_fit="hindley23", pw_mode="saved"` |

Other analysis differences (`limb_pairs` background, R_d = 286.9 [C-R8], flags instead of NaN, phase sign, padding): listed in the `analyse_waves` and `wave_parameters` docstrings; `matlab_compat=True` reverts those marked there.

## Sampler (`sample_model`)

Reference: `sampling_core_v3.m` and `common/gaussian_blob.m`, corwin365/Model-Sampling commit 9e2c32b. `matlab_compat=True` reproduces the MATLAB computation step by step (undoes SQ1-SQ3 and SQ6, sigma = FWHM / 2.355).

| ID | What differs | Representative size | Revert |
|---|---|---|---|
| SQ1 | Nodes span +/- 4 sigma (`extent_sigma`), all used, counts set to 0.01 K rms. MATLAB: 3 sigma, cut at 97 % of weight (`MinSignal`). | 0.015-0.14 K rms (ERA5, 2007-01-01; MLS largest). | `matlab_compat=True` |
| SQ2 | Vertical nodes even in standard-atmosphere height; MATLAB even in log10 pressure with no change-of-variable factor. | 0.014-0.20 K rms (MLS largest, mean +0.13 K). | `matlab_compat=True` |
| SQ3 | Float64 throughout (MATLAB single for node positions and pressures). | Not measured separately. | `matlab_compat=True` |
| SQ4 | Pressure in hPa, interpolation linear in log(pressure) (MATLAB stores log10 p). | — | — |
| SQ5 | Line of sight set per instrument by its characterisation file (`file_variable`, `saber_los`, `track_offset`); `horizontal_viewing_angle` returned. | — | — |
| SQ6 | `track_offset` bearings use the circular mean of longitude (MATLAB arithmetic, wrong across +/-180). | 6 azimuths off by 43-175 degrees in 3 of 5553 HIRDLS profiles. | `matlab_compat=True` (`sample_model` or `make_plan`) |
| SQ7 | Model levels that vary between columns are kept; each column interpolated first [S-R7]. | Not measured; `matlab_compat=True` refuses such fields. | — |
| SQ8 | `time="linear"` [S-R10] is available; the default nearest step (K4) is as MATLAB. | — | default `time="nearest"` |
| SQ9 | ERA5: each column uses its own `lnsp` (MATLAB: one axis for ps = 636 hPa). | Above 18 km <= 2.2e-4 K rms; 12-18 km 0.99 K rms; below 12 km 10.9 K rms. | `open_era5(..., matlab_compat=True)` |
| SQ10 | JAWARA, JRA-3Q: all but entirely missing levels kept (MATLAB drops both end levels). | Not compared. | `matlab_compat=True` |
| SQ11 | MERRA-2: reads the group's `merra2_t_YYYYDDD.nc` with the files' `PL` (MATLAB: another product, fixed 72 pressures). | Not compared. | — |
| SQ12 | Model sampled at the instrument's native levels, then gridded like the observations (`grid_limb_sounders(model, like=obs_g)`); MATLAB samples a 5-60 km, 0.5 km grid. | 0.011-0.13 K rms (ERA5, 2007-01-01; MLS largest). | sample gridded observations instead |
| SQ13 | With `time="nearest"`, a measurement more than half the first (last) model interval outside the model's times is not sampled (a one-step model is used for all times, with a warning). | — | `matlab_compat=True` |
| P1-P4 | Wright and Hindley (2018, ACP 18, 13703, App. A) differs from the MATLAB code in time interpolation (linear vs nearest), weight cut (99 % vs 97 %), viewing angle beta and AIRS geometry. Here beta is from the local downward vertical (limb 90, AIRS the footprint zenith angle). `matlab_compat=True` follows the code. | — | — |
| AIRS | Kernels weight per km (MATLAB per log-pressure step); shear on a sphere; footprints grow with slant range; widths and kernels per footprint. | With MATLAB's rules 0.01-0.02 K rms; with these 0.44-0.63 K rms (3-D), up to 1.4 K in 2-D channel means. | private plan attribute `slant="flat"` for MATLAB's earlier flat shear only |

### Kept as MATLAB

- **K1** A measurement whose centre pressure is outside the model's vertical range gets no value; no horizontal equivalent.
- **K2** A node with no value is dropped and the other weights renormalised [S-R6]; no minimum valid weight.
- **K3** No observation mask is inherited: only measurements with NaN geolocation, pressure, time or angles are skipped.
- **K4** Nearest model time step; a tie takes the earlier step.
- **K5** Vertical distances in standard-atmosphere kilometres (true kilometres only where the model's scale height matches).

## Not implemented and known limitations

- Instrument-specific caveats: [`instruments.md`](instruments.md).
- Limb plans with a vertical viewing angle other than 90 degrees raise `NotImplementedError`; nadir plans use the column or direct method only (not factored, table or `matlab_compat=True`).
- Not sampled: GNSS-RO profiles from JPL (no `Azim`; about 6 % of points on 2007-01-01); AIRS scan lines missing footprint 45 or 46; AIRS 3-D levels outside 15-63 km; AIRS 2-D channel 8mu.
- AIRS slant is traced from 0 km, not the model surface; an AIRS 2-D value is a kernel average of kinetic temperature, not a brightness temperature.
- Widths constant with height for HIRDLS, SABER and GNSS; the MLS line-of-sight width does not grow above about 65 km.
- No interpolation between the last latitude row and the pole.
- No minimum `valid_weight_fraction`: filter on it and on `on_grid_fraction` yourself.
- Automatic node counts are estimated on a 2 % subsample, not guaranteed per measurement.
- `memory_budget` excludes plan, weight table, `fixed_mask` and results.
- `time="linear"` costs twice "nearest" and smears moving phase fronts; a changed surface pressure invalidates dependent weight-table rows [S-R9].
- The data formats are proposals; `analyse_waves`, `wave_parameters`, the noise floor, `grid_time_height` and `grid_trajectories` are preliminary.
- Not bit-checked in `matlab_compat=True`: float32 tracks, single-precision arithmetic to the last bit, `griddedInterpolant` NaN and pole behaviour.
