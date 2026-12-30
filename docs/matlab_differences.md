# Differences from MATLAB

Row labels are cited in code comments. "Revert" names a supported option; "historical" means only earlier code has the old behaviour (commit `66630f6`, 0.5.1, reproduces MATLAB-era loader results). Evidence: [`validation.md`](validation.md).

## Curate: loaders, gridding and analysis

Changed in MATLAB too, so no longer differences (sizes in the [history](history.md) quirks record): Q1 `h2p`/`p2h` follow the U.S. Standard Atmosphere 1976 [C-R1]; Q2 heights from -5 km get a pressure; Q3 pressures up to 1777.6 hPa convert; Q4 `haversine` clips to [0, 1]; Q5 file search relative to each call's root; Q6 pressure interpolated in log(pressure) [C-R3]; Q7 ALOMAR uses each day's own heights; Q8 newest MLS file version used; Q16 ALOMAR reads the previous year's file near New Year; Q21 SABER event time from the orbit's start day; Q22 SOFIE event day from `Date`.

| ID | What differs | Representative size | Revert |
|---|---|---|---|
| Q9 | GNSS pressure is in hPa (MATLAB: Pa until 2026-12-09; both now). ACE pressure is in hPa (MATLAB: atm until 2026-12-07; both now). | Factor 100 (GNSS), 1013 (ACE); pressure only. | historical |
| Q10 | GNSS: positions, times and fill values were fixed here for the old MAT-files. Since 2026-12-09 both languages read `merged_ro_yyyy_ddd.nc` from `scripts/make_gnss_ro.py`, which has these right at source; Python no longer reads the MAT-files. | Old files: times off by up to an hour; 2007-01-01, 30 S-30 N: 2,727 profiles, then 1,100. | historical |
| Q11 | GNSS: one copy per occultation (per-level positions preferred, then the finest native level spacing, `PTRes`), now in the netCDF files for both languages. | 2007-01-01: 4,700 profiles in the old file, 3,212 in the new. | historical |
| Q12 | Box selection: a profile needs one level with both coordinates inside; `lon_range=(170, -170)` crosses the dateline. | SABER, longitude -1 to 1: 1 of 13 profiles was from the dateline. | historical |
| Q13 | Bad file points are found before interpolation, so they are not blended into plausible values; longitudes outside -180 to 360 are `bad_geolocation`. | One GNSS point in the real-data cases checked. | `keep_outliers=True` keeps values (states still set) |
| Q14 | Regridded nadir swaths: values placed at their native pixels (attribute `geolocation`); scans under 0.5 or over 1.5 times the nominal width are `bad_geolocation`; partial granules get proportional rows; a box starts a new `segment` where rows were left out. | AIRS positions moved by a median 19 km, up to 72 km; temperatures median 0.007 K, max 1.1 K. | historical |
| Q15 | MLS screening of the data quality document: Status, Convergence, Quality, 261-0.00046 hPa fail → `instrument_flag`, removed; precision <= 0 alone → kept, `a_priori_dominated`. No cloud (ice water) screening. | 18-60 km: 0-0.17 % of points; about 22 % on native levels. | `instrument_qc=False` |
| Q17 | HIRDLS negative-precision values kept, `a_priori_dominated`; SOFIE outside 15-88 km `instrument_flag`, removed. | HIRDLS: 0.3 % of points at 18-60 km marked; SOFIE none there. | `instrument_qc=False` |
| Q18 | `interp_type` "pchip", "spline", "makima" give values only where "linear" does (no silent extrapolation or bridging of missing levels). | GNSS 2007-01-02 "pchip": 99,041 of 225,457 temperatures had been invented. | historical |
| Q19 | HIRDLS, SABER, MIPAS, SOFIE: newest data version in the file name is used (as Q8); versions compare as integers (1.40 > 1.5); recorded in `multiple_matches`. | No day in the archive has two versions. | historical |
| Q20 | With `dx_cross`, the cross-track axis is centred, with a point on the middle (MATLAB: steps from the first scan's edge). | AIRS, `dx_cross=10`: median 0.11 K, max 6.8 K. | private `_cross_axis="first_scan"` |
| Q23 | Default `mls_height="gph"` (MLS geopotential height [C-R4]) changes temperatures at fixed heights by up to about 6 K rms at 40 km; `altitude_source` records the source per point. Both (MATLAB `MLSHeight`). | Heights: median -0.5 km at 0.1 hPa. | `mls_height="pressure"` reproduces earlier results |
| Q24 | `wave_parameters`: swath wavenumbers rotated to east/north with grid directions at each point [C-R7], not one bearing per row. MATLAB fixed from 3d00f4d. | High-latitude AIRS: directions median 8.9 degrees, up to 75; flux within 1 %. | `matlab_compat=True` |
| Q25 | Planetary waves are fitted here, by `detrend(..., "hindley23")` (earlier by the loader, with `pw_fit`), not read from MATLAB-made files: at the grid's levels (the loader route used fixed 0.5 km heights), coefficients at the window centres, badly constrained fits NaN, MLS on geometric heights from its geopotential product. | Same inputs and fit heights (loader route, checked before it was removed): within 0.002 K of `pw_hindley_v2`. The old MATLAB planetary-wave files for GNSS (2001-2023) have longitudes 180 degrees wrong on many levels; the GNSS data themselves are not affected. | none: the MATLAB files are no longer read (2026-12-15) |
| Q26 | `detrend(..., "pwgrid")` is a corrected `PWgrid` filter, not a port. (a) Background not moved 10 degrees west and 2.5 degrees south (and half a level down, for data not on a regular height grid). | Wave 3 was 30 degrees out of phase. | none |
| | (b) Waves averaged over each bin's own points and evaluated at each longitude, not interpolated across 20 degrees. | Wave 3: 5 % weaker in the bin means, up to 13 % more between bins. | none |
| | (c) Mean and waves fitted together, not in turn with a constant each; waves never skipped. | 1.3 K rms with empty bins; MATLAB skipped waves in 18 % of fits. | none |
| | (d) No usable fit: NaN, not background 0. | 15 % of MATLAB perturbations were whole temperatures. | none |
| | (e) Perturbation + background = temperature. | MATLAB: 25 K rms out, mostly from (d). | none |
| | (f) `min_filled` % of bins is enough (MATLAB: more than), not counting the empty bin at 180 degrees. | 12 of 18 bins, was 13. | option `min_filled` |
| | (g) Windows centred on 12:00 UTC with all their data, not on 00:00 and half empty at the ends. Sizes (a)-(g): SABER, 2007-01-01, 18-60 km. | One day: two half-day fits became one. | none |
| Q27 | Swath presets: Fourier components with a zero cross- or along-track wavenumber are candidates (ndst 1.1 `'zeroscales'`; option `zero_horizontal_wavenumbers`), with a zero-scale window as wide as that of scale 1. MATLAB drops every zero scale, so waves along either swath axis are missed or put on the next bin. | Synthetic, unboosted, 1 degree off an axis: amplitude 0.40x, flux 0.16x, now about 1x; boosted: direction 2-6 degrees off, now right. | `matlab_compat=True` |
| Q28 | Nadir grids: a fixed cross-track width (`cross_width_km`; AIRS 1755 km, IASI 2085 km), each scan interpolated from its own distances; AIRS keeps one row per native scan along track (`n_along="native"`). MATLAB `prep_airs_3d` spreads rows evenly over all requested granules and takes the axis from the loaded scans, so results depend on what is loaded together. | AIRS 2007-01-01, MATLAB, 2 granules per call: perturbation rms 0.89x of single-granule calls (3 granules: 0.85x), short-wavelength variance lost; here identical however a day is split. | `cross_width_km="data"`, `n_along=135` |
| Q29 | MIPAS: profiles of a file's last orbit after midnight (file times 0-1.4 h after a wrap, at the end of the file; not in the next day's file) are put on the next day, and the day before the start is read; exact repeats (time, position, temperature) are dropped. MATLAB (the formula ported, day + time / 24) dates them 24 h early and keeps repeats. | 2003-01-15: 13 profiles dated a day early, 24 repeated; 2007-01-25: 83; 2010-01-15: 53 (2-75 a day in 20 sampled days, 5 with none). A same-time, same-place pair from two orbits (2011-10-29, other temperatures) is kept. | historical |
| Q30 | `wave_parameters` on `limb_1d` records: Ep from the unboosted `amplitude_voice`. MATLAB `gwanalyse_limb` with `Analysis = 1`, `NPeaks = 1` returns the boosted amplitude as `A` and computes `Ep` from it. | Mean Ep, 2007-01-01: HIRDLS 6.8 J/kg (MATLAB 13.0), SABER 7.3 (12.8), with N = 0.02 in both; `amplitude="boosted"` agrees with MATLAB to 6e-6. | `amplitude="boosted"`; not reverted by `matlab_compat=True` |
| Q31 | Range check (limb): a temperature above 400 K whose height is missing is removed. MATLAB tests height < 100 km, which is false for NaN, and keeps it. | Not measured on real files. | none |
| Q32 | `"Sampler"`: SWANS files hold log10 of pressure in hPa, without units; it is recognised from the heights and converted. MATLAB (`module_load_sampler.m`) passes it on as if hPa. | At 30 km MATLAB gives 1.07, not 11.7 hPa: momentum flux about 10 times too small; Ep unaffected. | none |

Other analysis differences (`limb_pairs` background, R_d = 286.9 [C-R8], flags instead of NaN, phase sign, padding): listed in the `analyse_waves` and `wave_parameters` docstrings; `matlab_compat=True` reverts those marked there.

## Sampler (`sample_model`)

Reference: `sampling_core_v3.m` and `common/gaussian_blob.m`, corwin365/Model-Sampling commit 9e2c32b (2 December 2026). `matlab_compat=True` reproduces that commit's computation step by step (undoes SQ1-SQ3 and SQ6, sigma = FWHM / 2.355).

MATLAB has changed since (commit d058cfa, 5 December 2026), towards the defaults here: vertical weights are per km (each node times its height step), tabulated kernels are zero outside their heights, the AIRS ray is traced on a spherical Earth, and the MLS cross-track width and table heights are those of `mls.toml`. `matlab_compat=True` does not follow these changes. On a standard-atmosphere profile it is below the current rule by up to 0.30 K for MLS (60-70 km) and 0.02 K for SABER and HIRDLS (the rule re-implemented in Python, not run in MATLAB).

| ID | What differs | Representative size | Revert |
|---|---|---|---|
| SQ1 | Nodes span +/- 4 sigma (`extent_sigma`), all used, counts set to 0.01 K rms. MATLAB: 3 sigma, cut at 97 % of weight (`MinSignal`). | 0.015-0.14 K rms (ERA5, 2007-01-01; MLS largest). | `matlab_compat=True` |
| SQ2 | Vertical nodes even in standard-atmosphere height. MATLAB: even in log10 pressure, without the height-step factor at 9e2c32b (as `matlab_compat=True`), with it since. | Against 9e2c32b: 0.014-0.20 K rms (MLS largest, mean +0.13 K). | `matlab_compat=True` |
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
| Widths | From each instrument's file in `characterisations/` ([`instruments.md`](instruments.md)). MATLAB's `oif_mergedlimb.m` differs for HIRDLS (150 km along; here 200), GNSS (250 / 1.2 / 1.2 km; here 270 / 1.5 / 1.5) and MLS along the line of sight above about 65 km (165 km; here 170-370). | GNSS, plane wave: amplitude 0.92 of MATLAB's at a vertical wavelength of 6 km, 0.83 at 4 km; 0.90 at 600 km along the line of sight. | a characterisation of your own (mapping or file) |
| P1-P4 | [Wright and Hindley (2018, ACP 18, 13703, App. A)](https://doi.org/10.5194/acp-18-13703-2018) differs from the MATLAB code in time interpolation (linear vs nearest), weight cut (99 % vs 97 %), viewing angle beta and AIRS geometry. Here beta is from the local downward vertical (limb 90, AIRS the footprint zenith angle). `matlab_compat=True` follows the code. | — | — |
| AIRS | Footprints grow with slant range; widths and kernels per footprint. Kernels weighted per km and the ray traced on a sphere, as MATLAB since d058cfa (9e2c32b: per log-pressure step, flat shear). | With MATLAB's rules 0.01-0.02 K rms; with these 0.44-0.63 K rms (3-D), up to 1.4 K in 2-D channel means. | private plan attribute `slant="flat"` for MATLAB's earlier flat shear only |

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
- Widths constant with height for SABER, GNSS and MIPAS, and horizontally for HIRDLS.
- No interpolation between the last latitude row and the pole.
- No minimum `valid_weight_fraction`: filter on it and on `on_grid_fraction` yourself.
- Automatic node counts are estimated on a 2 % subsample, not guaranteed per measurement.
- `memory_budget` excludes plan, weight table, `fixed_mask` and results.
- `time="linear"` costs twice "nearest" and smears moving phase fronts; a changed surface pressure invalidates dependent weight-table rows [S-R9].
- Not bit-checked in `matlab_compat=True`: float32 tracks, single-precision arithmetic to the last bit, `griddedInterpolant` NaN and pole behaviour.
