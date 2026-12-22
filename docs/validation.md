# Validation

A summary of the evidence. The detailed record covers checks up to curate
0.12.0 and is not kept up to date; the tests are the current record
([curate record][H], [sampler record][HS]; links below go to their sections).
MATLAB comparisons need private reference files (corwin365/MatlabFunctions-Tests)
and are skipped without them, as on GitHub. MATLAB runs: R2024b Update 6, Linux.

## Curate against MATLAB

The limb and nadir comparisons call the loaders' private layer
(`_load_limb_arrays`, `_load_nadir_arrays`) and then the gridders'
(`grid.limb._grid_arrays`, `grid.nadir._grid_arrays`), in MATLAB's names,
layout and datenum times. Tolerances and largest differences are in the tests' docstrings.

| Python | MATLAB | Result | Evidence |
|---|---|---|---|
| `load_limb_sounders` + `grid_limb_sounders` | [`get_limbsounders`][get_limbsounders] | 37 cases (14 synthetic, 23 real, every instrument): bit-identical apart from last bits (HIRDLS positions, `dx`, ALOMAR times, log/exp). Sweep of 1,420 real-data calls: 409 identical, 807 within tolerance, 204 explained last-bit rounding, none unexplained | `tests/test_limb_matlab.py`, `tests/test_limb_known.py`, `tests/matlab/sweep/README.md`; [record][h-limb] |
| `load_nadir_sounders` + `grid_nadir_sounders` | [`prep_airs_3d`][prep_airs_3d] | AIRS 3-D 8 cases (load-only bit-identical, rest last bits); IASI 3-D 3 cases identical where Python has an unfilled value, and everywhere with MATLAB's fill (`fill_gaps="nearest", fill_max_scans=np.inf`; 1.0e-12 K). Sweep of 878 calls (AIRS 2002-2025, IASI 2007-2018): at most 1.2e-10 degree, 2.0e-12 K, 4.7e-10 day; 8 calls fail in both languages | `tests/test_nadir_matlab.py`, `tests/test_nadir_known.py`; [record][h-nadir] |
| `detrend` (Savitzky-Golay, polynomial, smoothing, Hindley23) | `func_filter_sgolay`, `func_filter_hindley23`, `smoothn`, `prep_airs_3d` `Tp` | arrays within 7e-13 K (tolerance 1e-10 K), Hindley23 identical, NaN patterns identical; float32 Dataset outputs within 3.1e-5 K (profiles), 1e-4 K (swaths). Hindley23 background is NaN where every mode is NaN (MATLAB: 0) | `tests/test_detrend_matlab.py`, `tests/matlab/make_detrend_reference.m` |
| `detrend(fill_nan="zero", fill_ends=True)` | `gwanalyse_limb.m` lines 400-401 | equal at all 472,005 (HIRDLS) and 120,020 (SABER) points | [record][h-detrend] |
| `analyse_waves(matlab_compat=True)`, `limb_1d`, `limb_pairs` (whole chain from raw profiles) | `gwanalyse_limb.m` | FailReason matches `wave_flag` at every point; amplitude within 1.5e-6 relative, `Lz` 5.8e-8, `Lh` 6.0e-6 (single-precision rounding), also with `n_waves`, `taper`, `full_spectrum` | `tests/test_waves_matlab.py`; [record][h-waves] |
| `analyse_waves(matlab_compat=True)`, swaths | `gwanalyse_airs_3d`, `nph_2dst_plus1`, `nph_ndst` | agreement fractions below 1 (table below) | `tests/test_waves_matlab.py`, `tests/matlab/make_waves_airs_reference.m`; [record][h-swath] |
| `wave_parameters(matlab_compat=True)` | `gwanalyse_limb.m`; `gwanalyse_airs_3d.m` and `wave_properties.m` | limb Ep within 1.3e-6, MF 4.8e-6 relative; swath k, l within 8.8e-7 of the field maximum, m exact, Ep, Mz, Mm 5.9e-8 relative | `tests/test_parameters_matlab.py`, `tests/matlab/make_parameters_airs_reference.m`; [record][h-params] |
| `matlab_compat`, `atmosphere`, `geodesy`, `solar`, `swath`, `matlab_time` | MATLAB fixtures (80,000 interpolation results); [`h2p.m`][h2p], [`p2h.m`][p2h] and US Standard Atmosphere 1976; [`which_airs_retrieval`][which_airs_retrieval] (2,166 cases); `matlab_time` only against MathWorks' documented examples | as in the tests | `tests/test_matlab_compat.py`, `tests/test_atmosphere.py`, `tests/test_geodesy.py`, `tests/test_solar.py`, `tests/test_swath.py`, `tests/test_matlab_time.py` |

Qualifications:

- The limb loader's outputs have been compared with MATLAB's; the code has not
  been reviewed line by line.
- 0.5.1 (commit `66630f6`) is the last release that reproduces
  `get_limbsounders` as it is. Later Python-only changes are applied to the
  MATLAB output inside `tests/test_limb_matlab.py`, and MLS and SOFIE run there
  with `instrument_qc=False`.
- Not compared with MATLAB, nadir: the AIRS granule-file reader, the default
  IASI screen, `extrapolate`, `lat_range`/`lon_range`, `height_scale`,
  `n_cross`/`n_along`, AIRS 2-D, fill-value handling, the default
  `fill_gaps="linear"` with its 5-row limit, and the centred cross-track axis
  (the test uses the private `_cross_axis="first_scan"`).
- Not compared with MATLAB, analysis: `skip_nan`, the tropopause kink mask and
  `find_tropopause_kink`, `detrend` chains other than smoothing then
  polynomial, radiosonde and time-height `detrend`; the planetary-wave fits in
  `detrend`; `limb_1d` with `taper`; `taper` with
  `n_waves` > 1; the clean pair background and the default rotation in
  `wave_parameters` against any independent data.
- No MATLAB version (synthetic known answers only): `detrend` band windows
  (`"wang05"`, `"allen95"`), lowpass fits of order >= 1, and
  `analyse_waves(..., "sonde_bands")` (`tests/test_detrend_family.py`,
  `tests/test_sonde_bands.py`); `"zink01"` detrend and packets (synthetic
  packets, both hemispheres and vertical directions:
  `tests/test_sonde_packets.py`; the ndst voice equals an analytic Morlet to
  2e-7). The older presets keep their MATLAB
  comparisons above: the same calculations run under the new options.
- `analyse_waves(engine="juwavelet")`: compared with ndst only, on synthetic
  waves at the same wavelengths (0.1 % in amplitude, 0.003 rad, away from the
  ends; `tests/test_juwavelet_engine.py`, skipped without JuWavelet).
- `wave_parameters` default rotation against MATLAB before its fix: 8.9
  degrees median, up to 75.5 degrees in direction at the swath edges, under 1 %
  in flux magnitude; the pinned reference predates the MATLAB fix, which
  agrees with the default rotation to 1e-7 (scratch check, not in the suite).
  The clean pair background changes MF by 0.977-1.024 (1st-99th percentile).

### Swath wave analysis against MATLAB

Not exact, because `ndst` corrects the Hilbert mask of `nph_ndst.m` (its change
A1), which moves every voice by up to a few percent of the field maximum and
changes the chosen voice at near-ties. With `ndst`'s faithful port of
`nph_ndst.m` substituted, every case agrees to single-precision rounding
(amplitude within 4e-7 of the field maximum; wavenumbers identical except at 3
near-tie points of 170,100): `test_swath_tight_against_gwanalyse_airs_3d` and
`test_swath_2d_tight_against_nph_ndst` in `tests/test_waves_matlab.py`, skipped
unless `../ndst/tests/nph_ndst.py` is present. Against MATLAB with `ndst` itself
(AIRS granules 53 | 3 of 2007-01-01):

| Case | Same horizontal wavevector | abs(A - A_matlab) / max(A_matlab): median, 99 %, max |
|---|---|---|
| `swath_3d`, defaults | 0.898 \| 0.914 | 1.7e-4, 3.0e-3, 0.013 \| 1.2e-4, 2.5e-3, 0.010 |
| `swath_3d`, options | 0.979 \| 0.976 | 3.1e-5, 3.5e-3, 0.011 \| 5.8e-5, 3.6e-3, 0.009 |
| `swath_2dp1`, defaults | 0.982 \| 0.984 | 2e-8, 7.4e-4, 0.0027 \| 3e-8, 1.7e-3, 0.0043 |
| `swath_2dp1`, options | 0.995 \| 0.991 | 4e-8, 1.0e-3, 0.0068 \| 5e-8, 2.5e-3, 0.014 |
| `swath_2d`, 3 levels | 0.985 \| 1.000 | 3e-8, 9e-4, 0.002 \| 2e-8, 7e-8, 2e-7 |

Where the wavevector differs, a different voice was chosen and the wavenumber
differs by whole scales. Equivalence with MATLAB is not claimed beyond this.

## MLS heights (`mls_height`)

Method: [theory](theory.md) C-R4, C-R5. Evidence: `tests/test_mls_height.py`,
`tests/test_limb_matlab.py::test_mls_height_against_matlab` (11 cases, own
reference file), `tests/tools/make_mls_gph_anchor_table.py`; per-level
statistics in the [record][h-mls].

- ML2GPH and temperature files pair on all 3,703 days checked (2004-2014).
  Thickness above 100 hPa from temperature matches the product to 3.75 m;
  at 0.001 and 0.00046 hPa the product's layers are a median 14 and 51 m
  thicker (cause not identified; those levels are not used).
- C-R4 up to 100 km: within 0.4 m of Cooper's eq. (2) with k3, and 2 m (60 km)
  to 5 m (100 km) of a point-mass gravity with the centrifugal term.
- Python against MATLAB: product heights bit-identical, hydrostatic heights
  1.7e-12 relative. The 100 hPa anchor table errs by 133 m rms.
- "hydrostatic" minus "gph" height: median 0.010 km, 5-95 % -0.17 to +0.26 km.
- Effect on the default 18-60 km grid (34 days, 2004-2019): temperature("gph")
  minus temperature("pressure") is 4.3 K rms (1.3-5.4 K by height), up to
  68.5 K at 43-54 km, 54-68 degrees S in southern winter, where a steep
  stratopause gradient moves by up to 6 km.

## Curate: code with no MATLAB counterpart

| Component | Checked against | Headline | Evidence |
|---|---|---|---|
| `load_time_height` (ALOMAR) | `load_limb_sounders("ALOMAR")` native | rows, temperature, states identical; heights 1e-9 km, times 1 ms | `tests/test_time_height_alomar.py`, `tests/test_time_height_known.py` |
| SABER `saber_files="orbit"` | the monthly files, 2007-01-01 | 1,429 profiles identical; extra levels at 155-158 km have no temperature | `tests/test_limb_saber_orbit.py` |
| SABER `line_of_sight=True` | spacecraft positions, 29 GATS L2A orbit files (2,746 profiles) | azimuth 0.18 degree rms, 0.43 max, side correct for all | `tests/test_saber_los.py`; [record][h-saberlos] |
| IASI/CrIS `fill_gaps` | known answers; IASI 2007-11-06 | 198 of 291,600 values filled; perturbation NaN 6.13 % -> 0 % | `tests/test_nadir_gapfill.py`, `tests/test_nadir_fill.py` |
| AIRS 2-D (L. Hoffmann files) | AIRS 3-D, same footprints | the files' perturbation is BT minus a 4th-order cross-track polynomial to 1e-4 K; correlation with 3-D perturbation peaks at 42-45 km (r 0.26-0.41) | `tests/test_nadir_airs2d.py`; [record][h-nadir] |
| CrIS 2-D | synthetic rotated footprints; real footprints; NOAA-20; AIRS 2-D | regridded values a median 0.2 km (centre) and 1.1 km (outer columns) from their grid point; 95 % within 0.11-0.17 K of a footprint within 4 km; SNPP against NOAA-20 correlation 0.946-0.995 | `tests/test_nadir_cris.py`; [record][h-nadir] |
| LIMS, ROMEX, Aeolus, DWD sondes, IAGOS, FAAM, SWANS | synthetic files; censuses; day joins; ERA5 (1.5 degree, 3-hourly: tests units, signs and gross errors, not accuracy); merged GNSS | Aeolus HLOS -u sin(az) - v cos(az): r 0.81-0.98; DWD times UTC; ROMEX against GNSS -0.26 to +0.08 K (18-40 km); LIMS `geo_heights` and DWD heights geopotential, LIMS `zt_std` and ROMEX geometric | `tests/test_new_loaders.py`; [record][h-readers] |
| `USsondes` | the NWS decoder's sample output; ERA5; drift of the positions (about 11,000 ascents) | 5,712 decoded values identical; type 154 winds in knots: drift/wind 0.51, all other types 1.00 | `tests/test_new_loaders.py` |
| `GLOBALsondes` | DWD sondes, 33 ascents of 2017-06-05; ERA5 on 6 days; NOAA's IGRA station list | median differences 0.05 K (DWD rounding), 0 m/s, about 1 m; station positions within 1 degree except 3 errors in the list | `tests/test_new_loaders.py` |
| `UKMOsondes`, `BASsondes`, `NYAsondes` | ERA5 (gross errors only); drift; hydrostatic heights | heights geopotential to about 5 m (UKMO, BAS); NYA within 50 m | `tests/test_new_loaders.py` |
| `Rocketsondes` (PRELIMINARY) | a synthetic file with the layout and values of a real Wallops sounding (3 Jan 1979: rawinsonde base, rocket and constant-pressure levels, fill codes, questionable layers); the real 1978-79 files on eepc | rocket levels only, from the bottom up; fill codes NaN; winds from the polar pair match `uwind`, `vwind_corrected` | `tests/test_new_loaders.py` |
| `ALLsondes`; trajectory `lat_range`, `lon_range` | the separate sets, 17 days of 1995-2026 | no launch lost or repeated; regions equal filtering by first position | `tests/test_new_loaders.py` |
| `grid_trajectories`; `to_profiles`; `detrend` (`fill_nan`, `fill_ends`, tropopause kink) | known answers | as in the tests | `tests/test_grid_trajectories.py`, `tests/test_data_convert.py`, `tests/test_profiles.py`, `tests/test_detrend.py` |
| `analyse_waves` known answers | synthetic plane waves, packets, noise | plane wave: wavenumber to float32, amplitude 0.994-1.000 | `tests/test_waves.py` |
| `grid_4d`, `analyse_waves` `"grid_3dp1"`, its `wave_parameters` | the ndst voices; synthetic 4-D plane waves (both signs of frequency) and a drifting Gaussian packet; a field linear in latitude and ln p; ERA5 (1.5 degree, 3-hourly: plumbing only) | voices equal ndst's to 1e-6; plane wave: k, l, m to the grid's Fourier bin, frequency and period within 1 %, amplitude within 5 %; interpolation to 1e-4 K; ERA5 10-12 Jan 2007, 17 x 61 x 41 x 21 points: 95 s, 0.53 GB | `tests/test_grid_4d.py` |
| `analyse_waves` `"grid_4dst"`, its `wave_parameters` | ndst (vector scales; `matlab_compat=True`: guided mode); synthetic 4-D plane waves (both signs of frequency, along x, stationary, off the Fourier bins), two packets at one wavevector with 6 h and 3 h periods, white noise, a missing step; `grid_3dp1` on the same wave | amplitudes and bin values equal ndst's to 1e-6; refined k, l, m, f medians within 1.5 % (bin values up to 20 % off); two packets' periods within 5 %; period, phase speed, direction within 1 % of `grid_3dp1`; 19 M values, 50 scales: 35 s, 4 GB peak (4 cores) | `tests/test_grid_4dst.py` |
| `wave_parameters` N from the background, `find_tropopause` | isothermal (exact), hydrostatic profiles in both forms, a wave left in the background, superadiabatic layers, sonde bands | both forms agree to 1e-3; isothermal to 1e-9; 5 km window cuts a 10 km wave's N ripple to 0.6; tropopause of a layered profile within 0.1 km | `tests/test_buoyancy.py`, `tests/test_sonde_parameters.py` |
| `noise_floor` | synthetic only (no MATLAB; no number taken from [McDonald 2012](https://doi.org/10.1029/2011JD016715)) | "values" 99th percentile / analytic: median 0.9965; picked waves above the "peaks" 99th: 1.58 % | `tests/test_noise_floor.py` |
| `grid_time_height` | known answers; real ALOMAR | ALOMAR bin means to 1e-12 K | `tests/test_grid_time_height.py` |
| Formats, states, netCDF | shared format rules | round trips identical unpacked, within half the resolution packed | `tests/test_data_formats.py`, `tests/test_states_conformance.py`, `tests/test_data_convert.py`, `tests/test_netcdf.py`, `tests/test_formats_round_trip.py` |

Negative results and qualifications:

- SABER line of sight: a side-dependent offset of about 0.13 degree is
  unexplained and not corrected; the azimuth varies along a profile (95th
  percentile 1.6 degree, 20-60 km), so the value is that at 35 km; a yaw change
  without a data gap is untested.
- AIRS 2-D: the 15 micron low perturbation does not correlate with the 3-D
  perturbation at any height (abs(r) < 0.05); not investigated.
- CrIS: regridding lowers the perturbation's standard deviation (0.240 to
  0.190 K); how much is footprint noise and how much signal is not
  established. Wave response (100 km: 0.956 centre, 0.848 outer columns;
  400 km: 0.997, 0.990) is one geometry and orientation, not a correction
  factor. The 12 s split threshold also splits at a 12.3 s timing irregularity
  (SNPP 2016-01-17) where no scan is missing. AIRS minus CrIS brightness
  temperature medians -1.2 to +0.9 K by channel (CrIS channel sets not published).
- IASI default screen (rolling, 5 x IQR) was chosen from four dates
  (`help(gw.curate.obs._screen)`); a pooled screen on a single granule
  removed wave crests (up to 13.5 % rms at 54 km). The study is not in the
  repository.
- New readers: the Aeolus profile rebuilding is not checked against the L2B
  product's profiles, nor LIMS against independent data. Found in the data and
  not screened: ROMEX profiles above 330 K, IAGOS samples of exactly 173.16 K.
- Tropopause kink: the finder also fires on gravity waves (1.5-3 K for
  vertical wavelengths of 3-8 km); on the 18-60 km grid none of the HIRDLS
  kinks and 17 of 69 SABER kinks lay within 1.5 km of the lapse-rate
  tropopause. Hence the mask is off by default (`mask_tropopause_kink`).
- Wave amplitudes (synthetic): for a compact packet the unboosted amplitude
  reads 0.53-0.66 and the boosted 0.69-0.78 of the true peak; on noise the
  boosted amplitude is a median 1.4-2.4 times the unboosted one and exceeds it
  at 86-98 % of points. Real swaths behave the same (boosted / unboosted
  1.5-2.2, also in the quietest tenth). Detect waves with `amplitude_voice`,
  not `amplitude_boosted`.
- Real data, 2007-01-01: `limb_pairs` leaves 65.7 % (HIRDLS) and 31.1 %
  (SABER, mostly pairs too far apart) of points unflagged. The clean and
  `matlab_compat` option sets choose the same voice at >= 99.97 % of limb points but
  the same horizontal wavevector at only 5-7 % of `swath_3d` points (height
  scaling) and 41-56 % of `swath_2dp1` points.
- Sonde parameters against [Wang et al. (2005, JAS 62, 125)](https://doi.org/10.1175/JAS-3364.1) Fig. 6 (US sondes,
  2011-2015, every third day, 104,526 flights, 89 stations; Wang used
  1998-2002, so this is a climatology comparison): tropospheric omega/f and
  upward fraction within 4 %, stratospheric upward fraction within 15 %.
  lambda_z is 0.52-0.62 of Wang's because we average wavenumber, as his text
  says; averaging wavelength comes within 17 %. Stratospheric omega/f is
  0.62-0.81 of Wang's. Adding line-of-sight radio-theodolite angle noise of
  the size his 6 s Micro-ART winds had (0.05-0.1 degree, UNVERIFIED) closes
  this gap, mostly in winter, and leaves the troposphere unchanged, so his
  values are probably biased high. lambda_h inherits both differences.
- `grid_3dp1` on a wave packet (2026-12-09; the test wave, peak 2 K, under a
  Gaussian envelope of sd 120 x 100 km x 4 km drifting 16, 8 and 0.4 km/h; not
  in the tests): vertical wavelength and period exact across the packet;
  horizontal wavelength in bands at about 150 and 170 km about the true 166 km
  (the packet spans several Fourier bins); amplitude peak 1.4 K (0.7 of true),
  as for compact packets in the other presets. Boosted (added 2026-12-13;
  2 K synthetic waves, interior medians): plane waves 1.00-1.07 of true
  (unboosted 0.85-1.00), packet peak 0.90-0.92 (unboosted 0.81-0.85), white
  noise 2.6x the unboosted amplitude. Animations shown to Corwin, not
  in the repository. On ERA5, 7 % of points had negative intrinsic frequency
  (not investigated; 1.5 degree ERA5 resolves few gravity waves).
- `zink01` choices not stated in the papers (theory C-R12): the alternatives
  change the mean energy per packet by -22 to +22 % and packets per flight by
  -22 to +33 %, and the downward share by at most 3 points (Halley 2003-2013,
  Mount Pleasant 2002-2010, 15-22 km); dropping maxima inside stronger packets
  and the edge rule matter most.

## Against published results

v0.14.0 to af8da47, `matlab_compat=False`, Hindley23 planetary-wave files where
the paper removed planetary waves (made by the loader's `pw_fit`, `pw_mode` and
`save_planetary_waves`, since removed: those options in the rows below name
the route used then; now `detrend` with the same preset name). Their default N was 0.02 rad s^-1 (now N
from the background: usage.md, "Waves and parameters"); a row may have set its
own. Paper values are mostly read from figures, so
agreement is approximate. Not pass/fail.

Known limits (unexplained, open for v1; details in the rows below):

- [Hindley et al. (2019)](https://doi.org/10.5194/acp-19-15377-2019) AIRS
  momentum flux: curate gives about 0.8 of the published values. The analysis
  code has developed since that study, so exact agreement is not expected;
  settings tested so far (amplitude definition, zero-wavenumber handling) do
  not account for the difference.
- [Schmidt et al. (2016)](https://doi.org/10.1002/2015JD024135) GNSS-RO
  triplet momentum flux is 2.4-2.8x low at 60 S and 4-9x low elsewhere. The
  lambda_z matching rule and scale spacing are ruled out (under 1.5x). Low GNSS
  amplitudes (0.6-0.8x, so flux 0.4-0.6x) may explain about 2x (UNVERIFIED);
  closing it needs Schmidt et al.'s processing details (lambda_z band,
  amplitude method).

| Paper | Data | Agrees | Differs (explanations untested unless numbers are given) |
|---|---|---|---|
| [Wright et al. (2016, AMT 9, 877)](https://doi.org/10.5194/amt-9-877-2016) | HIRDLS, SABER, MLS, GNSS, Mt Pleasant sondes, 2002-2013 | annual and semi-annual cycles; r(Ep, wind) at 25 km within 0.04 (HIRDLS, SABER, GNSS); HIRDLS Ep within 15 % at 25-70 km with the paper's 80 km top and 18 km wavelength cap | MLS Ep 0.5-0.7x (unboosted; boosted 1.4-2.2x) and r 0.86 against 0.91: mostly the planetary-wave detrend. With the paper's (`pw_fit="pwgrid"`: mean and waves 1-3 per 5-degree band per day) instead of Hindley23 (waves 1-9), medians at 25, 40, 55, 70, 85 km are 1.07, 0.94, 0.78, 0.73, 0.94x the paper's (Hindley23 0.46-0.67x); with N from the background instead of 0.02, 0.89, 0.77, 1.16, 1.00, 0.85x (v6, every 10th day 2004-10 to 2013, 3,550 profiles). The data version adds a little (paper v3.3; medians v5 / v6 1.17, 1.52, 1.17, 0.84 at 25, 40, 55, 70 km); heights, grid and screening do not. So the gap is explained by the detrend choice; unchanged on 7c6fd98; GNSS at 40 km (PW files end there, and see below); SABER above 40 km; sonde r 0.13 against -0.28 |
| [Ern et al. (2018, ESSD 10, 857)](https://doi.org/10.5194/essd-10-857-2018), GRACILE | HIRDLS 2005-03 to 2008-02, SABER 2002-02 to 2015-01, monthly | latitude structure of MF, r 0.95-0.98 (HIRDLS 25-50 km, SABER 40-50 km); temperature variance 1.07-1.34x (HIRDLS), 0.93-1.54x (SABER) | MF 0.78x at 25 km to 0.30x at 50 km (HIRDLS), 0.5-1.0x (SABER). The HIRDLS fall with height is mostly the top of the S-transform window (run on 18-60 km; GRACILE fits in sliding 10 km windows): on 4 days of 2007 a top at 80 km raises unboosted A^2 by 1.30, 1.17, 1.24, 1.77x and pair MF by 2.6, 1.8, 1.7, 3.2x at 25, 30, 40, 50 km (MF range over days 1.2-4.3x), so MF becomes about 2.0, 1.2, 0.8, 0.95x; GRACILE's rule of matching wavelengths adds 9-15 %; unboosted and boosted amplitudes bracket it at most heights; SABER equatorial maximum above 60 km in April and October (tides?) |
| [Wright, Osprey & Gille (2013, JGR 118)](https://doi.org/10.1002/jgrd.50869) | HIRDLS 2005-2008, 25 km, 4.4 million pairs | flux carried by top 10 % (66 % against 61 %) and top 1 % (28 % against 21 %); Gini on the paper's scale 0.371 against 0.360 | absolute MF 3-5x for the dominant wave only; with every peak up to 20 km (37 days, no significance test) mean 0.28 against 0.40 mPa, percentiles 0.5-1.3x |
| [Wright et al. (2010, JGR 115, D02105)](https://doi.org/10.1029/2009JD011858) | HIRDLS (v7; paper V004) NH winters 2004/05-2006/07, pairs, `pw_fit="pwgrid"` (waves 1-3, 2.5 x 12 deg), lambda_z < 16 km, 16-64 km | 2006 SSW: 10 hPa 60 N MF in 10-28 Feb 31 % of the 2005/2007 mean (paper about a third); timing of the drop and recovery, latitude-height structure, February maps; 10 hPa T series | MF about 1.3-1.5x at 10 hPa, of which N = 0.02 against the 0.022-0.023 s^-1 in our zonal-mean T would give about 0.8x (the paper does not give N); at 100 hPa (the window's bottom) 2006 60-80 N 0.6-1.3 against about 2.5 mPa, 2005/2007 4-4.6 against about 3 |
| [Ern et al. (2022, ACP 22, 15093)](https://doi.org/10.5194/acp-22-15093-2022) | HIRDLS, SABER noise, Jan 2007 | | white-noise floor at 30 km 0.33 K (HIRDLS), 0.24 K (SABER) against about 0.13 K (different definitions); propagated HIRDLS sigma 0.51 K |
| [Hindley et al. (2019, ACP 19, 15377)](https://doi.org/10.5194/acp-19-15377-2019) | AIRS 3-D, all of June-August 2010; noise 2003-2012 | lambda_h 376 km (Andes; paper 300-400), 215 km (South Georgia; 150-250); zonal MF -0.77, -0.68, -0.37 against -0.96, -0.84, -0.46 mPa (0.80-0.81x every month); Andes share 43, 31, 22 % against 37, 28, 21 % | zonal MF 0.80x is not the averaging: counting only pixels above 1.5 K gives 3.3-5.4x, a polar-stereographic grid 0.75-0.81x; window and taper are the paper's; N (ours 0.02, real 0.023 at 40 km) and density are not given in the paper, and real values would lower ours. Unchanged on 7c6fd98 (0.81x; zero-wavenumber exclusion under 0.6 %); the paper's composite S-transform amplitude instead of the Hilbert boost gives 0.82-0.85x. Noise 1.10 K day, 1.65 K night against 0.8, 1.2 K (ours measured, theirs modelled), in all ten winters and not larger for colder profiles; it is pixel-scale noise in the files: a 3 x 3 second-difference estimate in the same quiet blocks gives 1.00-1.07 K day, 1.46-1.49 K night at 39 km |
| Wright et al. ([2017, ACP 17, 8553](https://doi.org/10.5194/acp-17-8553-2017); [2021, AMT 14, 5873](https://doi.org/10.5194/amt-14-5873-2021)) | AIRS 3-D cases; May-September 2014 and 2015 | peak MF 58 and 235 against 50 and 230 mPa (unboosted); `swath_2dp1` lambda_z continuous, lambda_h as `swath_3d`; two-winter directions and Peninsula peak dates; Andes 7-day peak 21-36 mPa unboosted (55-93 boosted) against about 30 | MF falls faster with height (little above 5 mPa at 51 km): mostly the vertical grid. Run on 21-60 km at 3 km; on the paper's 0-60 km at 16 levels, Andes zonal MF at 50 km is 2.3x larger and the 50/30 km ratio 0.32 (3 K cut) against 0.19 and about 0.3-0.4 in the paper's Fig. 10 (27 granules, 15 July-8 August 2014), because the window sets which lambda_z the 3-D ST can find (mean at 50 km 44 against 27 km); not checked which is closer to the truth; 2015 not stronger than 2014 |
| [Banyard et al. (2021, GRL 48)](https://doi.org/10.1029/2021GL092756) | Aeolus (baseline 2B16; paper B10), AIRS, 26 July 2019 | wave position, tilt; lambda_h 960-1040 km against about 900, lambda_z 9-10 against about 8 km | profile amplitude (phase r 0.68) |
| [Fetzer & Gille (1994, JAS 51, 2461)](https://doi.org/10.1175/1520-0469(1994)051%3C2461:GWVILT%3E2.0.CO;2) | LIMS V6, 1978-79 | seasonal pattern in all three latitude bands | variance 10-15 dB low, probably the data version: V6 retrieves from up/down-averaged radiances (Users Guide; `iud` = 0 in our files; perhaps 3-4 dB) about 150 km apart, the paper's V4 kept small vertical scales, 72 km apart; also waves 0-6 removed, ours savgol 18 km. Not the detrend or the definition: the paper's T' is LIMS minus Kalman-mapped waves 0-6 with no vertical filter, variance the mean over profiles in dB above 1 K^2 (its Eqs. 3-5, Appendix B), and our total V6 variance about the zonal mean is still 6-8 dB below its gravity-wave variance (7-12 January 1979) |
| [Mossad et al. (2025, ACP 25, 14839)](https://doi.org/10.5194/acp-25-14839-2025) | ALOMAR, 2 cases; 393 soundings over 12 h, 2003-2026 | rms T' at 35-60 km 5.8 and 2.3 K against 5.9 and 2.1 K; both typical of their seasons | |
| [Berkes et al. (2017, ACP 17, 12495)](https://doi.org/10.5194/acp-17-12495-2017) | IAGOS, North Atlantic 2008-2012 (flights on the 3rd, 13th, 23rd), against ERA5 | mean absolute difference 0.58 K, R^2 0.98, all 297 flights (paper 0.81 K, 0.97, against ERA-Interim) | found failed MOZAIC package temperatures loading as good (now screened; before: 1.07 K, R^2 0.36) |
| [Hoffmann et al. (2014, AMT 7, 4517)](https://doi.org/10.5194/amt-7-4517-2014) | AIRS 2-D (every 10th day), AIRS and IASI 3-D (345 days), 2008-2012 | AIRS 4.3 um variance maps for January and July; IASI has the same winter belts, Andes maximum and summer regions as AIRS | IASI / AIRS variance 1.17 by day, 1.95 by night against 1.45 (3-D retrievals against radiances) |
| [Moffat-Griffin et al. (2013, JGR 118, 10861)](https://doi.org/10.1002/jgrd.50859) | Mt Pleasant sondes, 2002-2010, 15-22 km | monthly energy, r 0.98; maximum 1.71 (April), minimum 0.90 J/kg (August) per `zink01` packet against 1.65, 0.88; downward waves in August 52 % against about 50 % | whole-band energy 7x (the paper's values look like per-packet ones) |
| [Moffat-Griffin & Colwell (2017, JGR 122, 8998)](https://doi.org/10.1002/2017JD027079) | Halley sondes, 2003-2013, 15-22 km | upward waves in September 1.72 against 1.7 J/kg (`zink01` detrend; 1.26 with the paper's polynomial); downward share at most 34-37 % against about 30 % | zonal flux about half, mostly the reproduction's density (1.3 exp(-z/6.5), 0.074 kg m^-3 at 18.6 km); with US Standard Atmosphere density (0.110) upward-wave zonal pMF is 0.07-0.25 mPa (March-November) against a maximum of about 0.3 |
| [Wang & Geller (2003, JGR 108)](https://doi.org/10.1029/2002JD002786); [Wang et al. (2005, JAS 62, 125)](https://doi.org/10.1175/JAS-3364.1) | US sondes, 2006-2026, every 4th day (papers 1998-2002; values from a talk by L. Wang) | upward fraction 0.75-0.81 and 0.48-0.49 (stratosphere, troposphere) against about 0.75, 0.50; tropospheric omega/f 3.9-4.0 against about 4; energy by latitude and season | lambda_z 0.6x: the spectral estimator, not the bands or detrend (both the paper's). 8 days of 2012, 1,042 flights, stratosphere / troposphere: 1/(mean wavenumber) of the untapered periodogram 1.31 / 1.61 km, with a Hann taper 1.54 / 2.18, energy-weighted mean wavelength 2.35 / 2.90, against 2.1-2.6 / 2.6-2.9; stratospheric omega/f 1.7-2.1 against 2.4-3 |
| [Alexander et al. (2008, JGR 113, D15S18)](https://doi.org/10.1029/2007JD008807) | HIRDLS v7 (paper v2.04.09), May 2006, pairs; `pw_fit="pwgrid"` (waves 0-3, 2.5 x 24 deg), data 20-60 km zero-padded to 0-70, lambda_z < 16 km | 169,017 pairs against 166,690; Fig. 4 patterns at 20-30 km; T' 0.5-1.1 K by latitude band, 1.4 K at the tip of South America; k_H 0.75-1.3 (10^3 km)^-1 against about 0.5-1.5; noise test (0.5 K random): 0.35 K, median lambda_h 385 km, 0.04-0.06 mPa against 0.36 K, 400 km, 0.03 mPa | lambda_z about 2 km longer (8.5-11.6 against about 6-10 km; noise test 1.4-1.7 against 2.2 km); flux at the tip of South America 5.5 against about 3 mPa (5 x 30 deg bins). Untested: data version; log-pressure against geometric altitude (at most about 7 %) |
| [Geller et al. (2013, J. Clim. 26, 6383)](https://doi.org/10.1175/JCLI-D-12-00545.1) | HIRDLS and SABER, Jan and Jul 2006 (Jul 2005-2007 at 20 km), pairs with the Alexander et al. (2008) settings for both (the paper's SABER and HIRDLS2 use Ern et al. 2011) | HIRDLS1 zonal-mean peaks at 30, 40, 50 km: January 0.97, 0.24, 0.07 against about 1.0, 0.2, 0.07 mPa; July 4.4, 1.0, 0.19 against about 6, 1.3, 0.22; mean scale height 9.7 and 10.8 against 9.1 and 8.8 km; 40 km maps: winter belts, Andes and Peninsula, summer subtropical maxima, no summer high-latitude maximum | 20 km peaks about half (2.3 against about 4.3 mPa in January, 8.5 against about 17 in July; untested: window bottom, clouds); SABER 0.3-0.6x and scale height 7.6-8.0 against 11.9-12.9 km (different method). Without the 16 km cap (Hindley23, 15-80 km window) 20 km flux is about 10x the paper's |
| [Tsuda et al. (2000, JGR 105, 7257)](https://doi.org/10.1029/1999JD901005) | GNSS-RO (paper GPS/MET 1995-97), Nov 2006-Oct 2007, every 2nd day; 0.5-10 km Butterworth, Ep over 10 km layers (their Table 1) | 10 S-10 N Ep 0.8-1.0x (e.g. 5.9 against 5.9 J/kg at 20-30 km, Nov-Feb); winter maxima in both hemispheres | 40-60 N and S Ep 0.35-0.65x; the normalised variance is low by the same factor, so not N. Untested: GPS/MET noise (the paper reports +30 % from A/S noise at 30-40 km) |
| [Schmidt et al. (2016, JGR 121, 4443)](https://doi.org/10.1002/2015JD024135) | GNSS-RO, May-Oct 2006, every 2nd day; `pw_fit="pwgrid"` (waves 0-6, 5 x 10 deg, 3 days) or 2-15 km band-pass; 20-40 km, `limb_1d` | Fig. 6b lambda_z 7-10 km, tropical minimum, SH maximum (with a 15 km cap; band-pass 7-10 km); Ep 0.75-1.2x (e.g. 9.3 against 7-8 J/kg at 60 S, 5 against 6-7.5 at the equator) | amplitude 0.6-0.8x (voice amplitudes); without the cap the waves 0-6 fit gives lambda_z 11-20 km. Triplet momentum flux (`limb_triplets`, cluster defaults, every day, 306 triplets): not reproduced. Mean pair distance 161 against about 160 km and lambda_h 750-1000 km at 50-60 S (paper 700-800) agree, but 20-25 km flux at 60 S is 3.7-4.4 against about 10.5 mPa, 0.5-1.0 against about 4.5 in the tropics, 0.6 against about 5 at 40-50 N, and tropical lambda_h is about 1000 against 2000-2200 km (7 triplets). The flux depends mostly on the lambda_z band: without the 2-15 km limits the 60 S mean is 26-28 mPa (median 10-14), so the paper lies between; per-profile wavelength matching (which drops 75 % of levels), finer scales and a 2-15 km band-pass background instead of the waves 0-6 fit change it by under 1.5x. With the amplitude factor above (flux 0.4-0.6x) and the band unknown, not pursued |
| [Alexander (2015, GRL 42, 6860)](https://doi.org/10.1002/2015GL065234) | HIRDLS v7 + GNSS-RO, 2007 every 5th day; each `pw_fit="pwgrid"` (waves 0-5, daily); 15-40 km; `limb_triplets` anchor (300 km, 20 min, no angle or spacing limit), 17-22 km; 2-D: `limb_pairs` on HIRDLS | 2-D mean flux 1.58 against 1.7 mPa; mean lambda_h (1 / mean wavenumber, 20-8000 km) 927 against 888 km (2-D), 416 against 354 km (3-D); winter maxima and mainly zonal flux near the equator | 3-D mean flux 11.4 against 6.4 mPa (3-D/2-D 7.3 against 3.7): a tail of short lambda_h groups (the top 1 % carry 38 % of the mean); 9.4 mPa with lambda_h 20-8000 km, 7.1 with 100-8000 km. Median lambda_h 754 (3-D) and 1345 (2-D) against 250 and 270 km: the paper's medians are below its 1 / mean wavenumber, which ours cannot be for positive wavelengths, so the definitions probably differ (signed wavenumbers?) |
| [Vincent & Alexander (2000, JGR 105, 17971)](https://doi.org/10.1029/2000JD900196) | Cocos Island sondes (96996), 2019-2024 every 2nd day, 843 profiles (paper 1992-98, about 1,700); one 18-25 km band, order 2; N from each profile | T'/T rms 0.72 against 0.7 %; KE 10.7 against 9.2 J/kg; omega/f 2.85 (median 1.8) against 2.7 (2.1); lambda_h 928 (755) against 1040 (790) km; upward fraction 0.74 against 0.72; 68 % with an eastward component (paper: mainly eastward) | lambda_z 1.48 against 2.2 km (as the US sondes); PE 4.4 against 5.6 J/kg (our N 0.025 s^-1; the paper's T'/T and PE imply about 0.021); intrinsic phase speed 7.7 against 9.5 m/s. |
| [Hoffmann et al. (2013, JGR 118, 416)](https://doi.org/10.1029/2012JD018658) | AIRS 2-D 4.3 um (L. Hoffmann's files and their 100 km variance), every 10th day 2003-2011, the paper's mean + 5 sigma thresholds (160-180 W, 10 deg bands, by month and orbit direction, maximum over 2003-2007), 1 deg | hotspot maxima: Antarctic Peninsula 18 against 17.3 %, Great Plains night 15.3 against 16.0, Patagonia night 37 against 31, Great Lakes 12 against 8, S Brazil 10 against 7-8 | NH winter hotspots (UK, Scandinavia, Altai) 3-4x and Bay of Bengal, Kerguelen, South Georgia 2-4x: our NH winter thresholds are about 2x lower than the paper's Fig. 5 (with its values read from the figure, UK 16-24 against 8-10 %); the rest probably the sampling (every 10th day, so noisier maxima) |

Without a paper:

- **Synthetic truth test** (2007-01-20 sampling; analytic plane waves of 2 K sampled
  with each instrument's weighting blob and white noise; default chains): the analysis returns what it is given. Pair k is 0.97-1.00 of the
  phase-difference truth, flux and Ep equal the formulas to 0.1 %, AIRS lambda_h
  0.92-1.01 and direction within 2 deg, lambda_z within the voice spacing (`swath_3d`
  on 3 km levels: 0.84 and 1.20 at 25 and 35 km; `swath_2dp1` 1.00). Before any
  instrument effect, limb voice amplitude is 0.82-0.94 for lambda_z 6-10 km and 0.25
  at 18 km (Savitzky-Golay), so flux 0.70-0.92. The weighting blobs dominate: amplitude
  at lambda_z 6 km is 0.70 (HIRDLS), 0.40 (SABER), 0.62 (GNSS, at its earlier 250 / 1.2 km widths), 0.12 (MLS); AIRS
  0.53 at 25 km and 0.21 at 15 km. Where the wave is mostly filtered out, noise takes
  over: AIRS lambda_z 15 km gives lambda_h 0.10x and `swath_2dp1` flux 3x; MLS pair k
  2-3x. Sondes: drift and ascent change nothing by more than 5 %; noise (0.2 K, 0.5 m/s
  per sample, UNVERIFIED: assumed values) shortens lambda_z and lambda_h to 0.70x (0.88x at half the
  noise), which may explain the short sonde lambda_z above, and gives `zink01` 4-5x
  as many packets, most of them noise.

- **Instruments against each other** (same day and 5 degree band, every 3rd day
  2005-2008, same processing): Ep relative to HIRDLS at 30, 40, 50 km is 1.00,
  0.94, 0.88 for SABER and 0.92, 0.76, 0.60 for MLS; r of log Ep 0.88-0.93.
- **JuWavelet against ndst** on the GRACILE months, squared amplitude: HIRDLS
  0.91 at 25 km, 0.98-1.02 at 30-50 km; SABER 0.74 at 30 km, 1.02-1.18 at 40-85 km.
- **limb_triplets, coincidences** (day 15 of each month of 2006, 2007, 2010, 2020):
  GNSS-only clusters (250 km, 15 min, Schmidt spacing) 0.2-2.5 a day; anchor
  triplets on HIRDLS 34-73 a day, MLS 31-86, SABER 5-18, MIPAS and ACE none (MIPAS
  profiles are further apart along track than 300 km). Groups of four: HIRDLS
  21-44, MLS 13-38 a day, SABER none. (Counted before a0f635b, which picks the
  nearest track profile by distance alone.)
- **limb_triplets, instrument heights** (2007, every 5th day; pairs within 150 km
  and 20 min, lambda_z 4-15 km, 20-35 km): phase of the other instrument minus
  GNSS, circular mean, +1.4 +- 0.8 deg (GNSS-GNSS), +7.6 +- 0.8 (HIRDLS), +7.9 +-
  1.2 (MLS), +9.7 +- 1.8 (SABER), so about +0.16 to +0.20 km. It does not change
  sign with the pairs' orientation and persists at 0-50 km separation: a height
  offset, not wave structure. Against reanalysis twins at each point's geometric
  height (12 days; dry hydrostatic heights; JRA-3Q anchored to ERA5 at 100 hPa),
  real minus model is GNSS -4.0, MLS +0.3, HIRDLS +3.6, SABER +7.9 deg (ERA5) and
  +2.6, +4.8, +9.5, +12.9 deg (JRA-3Q); the two models differ from each other by
  about 8 deg. So HIRDLS sits about 170 m and SABER about 250 m above GNSS on every
  route, MLS +50 to +200 m, and the absolute zero is not known. GNSS, HIRDLS and
  MLS are steady through the year (day-to-day 1-2 deg); SABER varies from 3 to 20
  deg, not with its yaw cycle (UNVERIFIED cause). HIRDLS and SABER altitude
  definitions are not stated in their readers (UNVERIFIED). `limb_triplets` treats
  this as extra phase error (`mixed_phase_error_deg`, 8) and does not shift heights.
- **limb_triplets, uncertainty**: in HIRDLS+GNSS groups of four (2007, 17-22 km),
  each 3-member subset with GNSS differs from the group by (k_sub - k_4) /
  sqrt(sigma_sub^2 - sigma_4^2), which should be unit normal. With 17 + 8 deg the
  median |z| is 0.81 (1.20x the normal 0.674); 24 + 8 deg (the default) gives 0.60.
  15 % lie beyond 2 sigma and 9 % beyond 3 at any width: outliers, probably
  subsets that alias to another wrap of the phases.
- **AIRS 2-D:** a 4th-order cross-track fit to the loaded 4.3 um brightness
  temperatures gives the files' own perturbations to 1e-5 K (2003-2011, every
  10th day).

Faults in the Hindley23 planetary-wave MAT-files (no longer read, nor the saved-fit files of `save_planetary_waves`;
kept here for results made from them):

- GNSS, 2001-2023: longitudes 180 degrees wrong on many levels (made with the
  MATLAB loader before its fix of 2026-11-22), so planetary waves of up to 20 K
  stay in the perturbation and polar-winter Ep is 5-10x too high. Do not use
  them; 2024-2025 are clean.
- SABER: backgrounds of 112-367 K at the edges of its latitude coverage
  (January 2007). The GRACILE and instrument comparisons drop profiles with a
  background outside 160-320 K or a perturbation above 35 K (0.1 % of SABER).

- **Loon momentum flux (trajectory_wavelet) against [Green et al. 2024](https://doi.org/10.1029/2023JD039927)**
  (2026-12-14), sample by sample against their published per-sample fluxes
  (`segments_2dayslong_fluxes_paper.feather` in the Google Drive folder their
  Open Research section gives; 938 segments, 5,252 days after their 2 h
  trim). Segment rules follow their notebooks. 2013-2021 with GNSS RO for T
  and dT/dz: 5,457 balloon-days; 96 % of our samples match one of theirs
  (same flight, within 60 s), covering all of theirs. On matched samples the
  east, west, north and south fluxes correlate at r = 0.94-0.96, and ours are
  uniformly 12-15 % lower (mean ratio 0.83-0.85, median 0.88). Cause
  (checked 2026-12-15): they normalise each segment by an empirical C_delta
  that sets its total wavelet power equal to its variance. Their code on a
  pure sinusoid gives the right flux with C_delta = 1.172; on the Loon
  segments C_delta is lower (median 1.046, 60 segments), because part of the
  variance lies outside the scales transformed, so their fluxes are 1.172 /
  C_delta too high. That prediction matches our/their ratio segment by segment
  (median observed/predicted 1.000, r = 0.80). Isentrope factor and density
  agree with theirs to 0.1 %. Ours is calibrated on sinusoids, so needs no
  change. Zonal
  area-weighted band means (mPa; ours, their file, their paper): 30-60 S
  -2.03, -2.51, -2.51; 30-60 N -0.31, -0.87, -0.62; 15 S-15 N -0.21, -0.23,
  -0.28. The 3x noise screen changes fluxes by under 5 %. Isentrope factor
  median 3.2 (theirs "typically 3-4"). A first version with our own segment
  rules (100 m jumps, 15 min gaps) kept only 3,209 days and ran 25-45 % low.
- **Aircraft leg thresholds (trajectory_wavelet)**, 27 FAAM [TEAMx](https://www.teamx-programme.org)
  flights (July–August 2025; usable flux from 21). Straight, level flight was
  identified independently from roll angle and pressure altitude (110 legs,
  10,068 km). The defaults (2 degrees, 30 m, 50 km) keep 88 % of it; 3 degrees
  94 %. Mean absolute zonal flux 41.5-42.4 mPa for 2-5 degrees and 30-60 m,
  against a 95 % interval over flights (bootstrap) of about 30-55 mPa; net zonal flux
  indistinguishable from zero throughout. A 15 m altitude limit lowers the
  median flux by 17 %. Gap limits of 1-5 km change it by under 3 %. Share of leg
  distance usable (outside the cone of influence): 58 % at 20 km, 21 % at 40 km, 4 % at
  60 km, none at 80 km. Limits: one campaign, legs up to 147 km; not tested on
  IAGOS or other long legs, and not a check of the flux itself.

## Synthetic and real-data checks (December 2026)

Synthetic truth and real data, run on 11-13 December 2026 against v0.16.2 and
its pre-release `main` (not repeated for v0.17.0; its `grid_3dp1` boost is
checked separately above). The scripts and raw results were not kept; this
table is the record.

| Area | Cases | Result |
|---|---|---|
| Synthetic plane waves, packets, several waves (all presets) | ~140,000 | no defects; method limits below. grid_3dp1 matches an independent 3D+1 implementation (amplitude 3e-5) |
| Randomised numerics (geodesy, time, interpolation, flags, detrend, parameters, sampler routes) | 4.1 M | only float conditioning (1e-7 degree from a pole, 0.2 m at antipodes, 1e-9 relative) |
| Missing data through every stage | 13,500 | state and flag invariants hold; values interpolated across missing heights (limb, sondes) are marked `filled` |
| Sampler against analytic fields | 51,000 | median 1e-11 K, p99 3e-9 K |
| Noise floor | 3,780 | "values" floor calibrated (false positives 1.0-1.1 % at the 99th percentile); levels without data are not pooled; points between window centres get no floor |
| ndst and limb analysis against MATLAB (randomised) | 2,600 | ndst 1998/2000 identical (2 near-tie voices); limb: no porting differences |
| Determinism | all families | bit-identical reruns and across machines |
| Units and 2 pi | 99 input mutations, 369 outputs | output values and units correct; the clearest wrong-unit inputs raise (override: `check_units=False`) |
| AIRS gridding, several granules per call | 3 days, 2 x 160 calls | grids bit-identical however a day is split into granules; no granule lost |
| `link` options (grid_3dp1, swath_2dp1) | 101,000 | no errors; linked wavenumber median error 0.1-5 % |

Method limits measured (synthetic, defaults): limb_1d amplitude -7 % at
lambda_z 8 km, -23 % at 15 km; swath_3d and grid_3dp1 vertical binning
momentum flux -8 to -45 % (median -20 %); nadir linear regridding -9 to -30 %
amplitude at 60-110 km wavelengths; two coherent waves attributed correctly at
only 4-7 % of swath points; S-transform segment length changes swath amplitude
by 5-8 % between a single granule and a day.

## Sampler

Evidence: `tests/sample/`, `validation/*.py`; [sampler record][HS].
Characterisation widths and their sources are in [instruments](instruments.md);
relations S-R* in [theory](theory.md).

| Check | Result | Evidence |
|---|---|---|
| Plane waves against the exact Gaussian response (S-R1) | 1.9e-8 of amplitude | `tests/sample/test_engine_analytic.py` |
| Oblique-wave geometry, blob axes and bearing | response 0.73597 to 1e-4; mirrored or swapped axes differ by > 0.29 | `tests/sample/test_engine_analytic.py`, `tests/sample/test_blob.py` |
| Methods agree (direct, factored, column, table; S-R5) | 1e-10 K (largest seen 8e-13 K); column against direct on AIRS 5e-12 K | `tests/sample/test_methods.py`, `tests/sample/test_weights.py`, `tests/sample/test_nadir.py` |
| Gridded-field interpolation | 1e-9 K | `tests/sample/test_gridded.py` |
| Hybrid levels (S-R7), stored pressure | closed form to 5.7e-14 K; the other interpolation order differs by 0.06-0.47 K | `tests/sample/test_hybrid.py` |
| Linear time | equals (1 - f) a + f b to 1e-12 relative | `tests/sample/test_time_linear.py` |
| Memory budget, lazy blocks | peak below budget + 40 MiB; 2.9 GiB model read at < 5 % | `tests/sample/test_lazy.py`, `tests/sample/test_budget_adverse.py` |
| Model readers (ERA5 old/new, JAWARA, JRA-3Q, MERRA-2); L137 coefficients | synthetic decode 1e-9 K; ERA5 reader equals MATLAB `Model_era5` exactly (12 million values) | `tests/sample/test_sample_readers.py`, `tests/sample/test_real_matlab_era5.py` |
| Real models, HIRDLS/SABER/MLS 2007-01-01 | blob minus point value rms 0.12-0.21 K (HIRDLS), 0.32-0.42 K (SABER), 1.27-1.65 K (MLS) | `tests/sample/test_real_models.py` |
| Plans and weight tables in files | identical after round trip | `tests/sample/test_files.py` |
| Matching mode (`matlab_compat=True`) against MATLAB Model-Sampling (commit 9e2c32b) | committed fixture: `T` within 9.2e-5 K, steps and nodes bit-identical; larger synthetic and ERA5 references: largest 8.5e-4 K (tolerance 2e-3 K) | `tests/sample/test_matlab_fixture.py`, `tests/sample/test_matlab_reference.py`, `tests/sample/test_matlab_arithmetic.py`, `tests/sample/test_compat.py`, `tests/sample/test_matlab_steps.py`, `tests/sample/test_matlab_sampler.py` |
| Default mode against MATLAB, ERA5, limb | rms 0.020 K (HIRDLS), 0.034 K (SABER), 0.199 K (MLS; largest 0.73 K); with MATLAB's node range and cut and its vertical node spacing, within 0.006 K rms (see [MATLAB differences](matlab_differences.md)) | `validation/compare_default_with_matlab.py`; [record][hs-stage2] |
| Default mode against MATLAB, AIRS (ERA5 2020-01-20, 3 granules) | 3-D 0.44-0.63 K rms; 2-D channel means -0.7 to +1.4 K (node range and cut, vertical node spacing, real surface pressure). Given MATLAB's inputs and rules, 2-D reproduced to 0.01-0.02 K rms; 3-D not emulated | [record][hs-airs] |
| Node counts (targets: 0.1 % of amplitude analytic; 0.01 K rms, 0.1 K largest on ERA5) | instrument `[sampling]` counts meet the ERA5 target (rms <= 1.2e-3 K); automatic counts: true error <= 6.2e-3 K rms, 0.064 K largest in all 9 cases | `validation/sensitivity_analytic.py`, `validation/sensitivity_era5.py`, `validation/sensitivity_era5_analyse.py`, `validation/sensitivity_combinations.py`, `validation/sensitivity_geos.py`, `validation/sensitivity_auto.py`, `tests/sample/test_fine_grid.py`; [record][hs-stage4] |
| Native-level sampling then `grid_*(like=)` against sampling gridded positions | rms 0.042 K (HIRDLS), 0.011 K (SABER), 0.130 K (MLS; largest 1.12 K near the stratopause) | `tests/sample/test_output.py`; [record][hs-native] |
| HIRDLS width 200 km against 150 km along the line of sight | 0.045 K rms (largest 0.27 K) | [record][hs-release] |

Negative results and qualifications:

- The last two differences exceed the 0.01 K rms target (native against
  gridded: HIRDLS and MLS): do not mix outputs sampled with different widths,
  or sampled at native and at gridded positions.
- GEOS 3 km: SABER at its starting counts is 0.015 K rms from doubled counts,
  above the target (one region, one time step).
- The automatic choice's subsample estimate is not a guarantee: the true rms
  exceeded it for MLS 2007-01-01 and HIRDLS 2007-07-01, and true largest errors
  were up to three times the subsample's. Blobs losing nodes to missing values
  or the model edge are excluded from the estimate.
- MLS non-convergence in the default-versus-MATLAB check (0.026 K at 61
  vertical nodes) is probably blobs cut by the model top.
- Matching mode not covered by either fixture: a full single-precision run,
  NaN-input measurements, `IncludeNaNs` false, a level dropped by the pressure
  filter, dateline or pole profiles end to end, `ViewAngleZ` other than 0.
- Not checked: real model files on days other than 2007-01-01 (2020-01-20 for
  new-format ERA5); MERRA-2 and JRA-3Q against any reference; day boundaries;
  the `track_offset` line-of-sight rule on real data; S-R7 against a
  pressure-level product of the same model; GNSS on real data or against
  MATLAB. Limb plans with a viewing angle other than 90 degrees raise
  `NotImplementedError`.
- The relations in [theory](theory.md) are new derivations, checked
  numerically, not reviewed by a second person.

[H]: https://github.com/uobGravWaves/atmosgw-curate/blob/9539571e34f02f3eb961a068ba3a7276d242f2aa/docs/validation.md
[HS]: https://github.com/uobGravWaves/atmosgw-curate/blob/9539571e34f02f3eb961a068ba3a7276d242f2aa/docs/sample/validation.md
[h-limb]: https://github.com/uobGravWaves/atmosgw-curate/blob/9539571e34f02f3eb961a068ba3a7276d242f2aa/docs/validation.md#load_limb_sounders
[h-mls]: https://github.com/uobGravWaves/atmosgw-curate/blob/9539571e34f02f3eb961a068ba3a7276d242f2aa/docs/validation.md#mls-heights-mls_height-q23-checked-2026-12-01
[h-nadir]: https://github.com/uobGravWaves/atmosgw-curate/blob/9539571e34f02f3eb961a068ba3a7276d242f2aa/docs/validation.md#load_nadir_sounders
[h-saberlos]: https://github.com/uobGravWaves/atmosgw-curate/blob/9539571e34f02f3eb961a068ba3a7276d242f2aa/docs/validation.md#saber-line-of-sight-and-yaw-mode-saber_lostrue
[h-readers]: https://github.com/uobGravWaves/atmosgw-curate/blob/9539571e34f02f3eb961a068ba3a7276d242f2aa/docs/validation.md#new-readers-lims-romex-aeolus-sampled-data-trajectories
[h-detrend]: https://github.com/uobGravWaves/atmosgw-curate/blob/9539571e34f02f3eb961a068ba3a7276d242f2aa/docs/validation.md#analysisdetrend-and-radiosondes-as-profiles
[h-waves]: https://github.com/uobGravWaves/atmosgw-curate/blob/9539571e34f02f3eb961a068ba3a7276d242f2aa/docs/validation.md#analysiswaves-new-and-preliminary
[h-swath]: https://github.com/uobGravWaves/atmosgw-curate/blob/9539571e34f02f3eb961a068ba3a7276d242f2aa/docs/validation.md#nadir-swaths-swath_3d-swath_2dp1-swath_2d-new-and-preliminary
[h-params]: https://github.com/uobGravWaves/atmosgw-curate/blob/9539571e34f02f3eb961a068ba3a7276d242f2aa/docs/validation.md#parameterswave_parameters-parameter-engine-new-and-preliminary
[hs-stage2]: https://github.com/uobGravWaves/atmosgw-curate/blob/9539571e34f02f3eb961a068ba3a7276d242f2aa/docs/sample/validation.md#stage-2-matlab-matching-mode-atmosgwsamplematlab-modematlab
[hs-stage4]: https://github.com/uobGravWaves/atmosgw-curate/blob/9539571e34f02f3eb961a068ba3a7276d242f2aa/docs/sample/validation.md#stage-4-sensitivity-study-and-default-integration
[hs-release]: https://github.com/uobGravWaves/atmosgw-curate/blob/9539571e34f02f3eb961a068ba3a7276d242f2aa/docs/sample/validation.md#release-010-2026-12-03
[hs-native]: https://github.com/uobGravWaves/atmosgw-curate/blob/9539571e34f02f3eb961a068ba3a7276d242f2aa/docs/sample/validation.md#native-levels-then-gridded-2026-12-04
[hs-airs]: https://github.com/uobGravWaves/atmosgw-curate/blob/9539571e34f02f3eb961a068ba3a7276d242f2aa/docs/sample/validation.md#airs-against-matlab-automatic-counts-full-day-2026-12-05
[get_limbsounders]: https://github.com/uobGravWaves/MultiInstrumentFunctions/blob/main/MultiInstrumentLoaders/get_limbsounders.m
[prep_airs_3d]: https://github.com/corwin365/MatlabFunctions/blob/master/DatasetSpecific/AIRS/prep_airs_3d.m
[h2p]: https://github.com/uobGravWaves/MultiInstrumentFunctions/blob/main/GeophysicalAndTime/h2p.m
[p2h]: https://github.com/uobGravWaves/MultiInstrumentFunctions/blob/main/GeophysicalAndTime/p2h.m
[which_airs_retrieval]: https://github.com/corwin365/MatlabFunctions/blob/master/DatasetSpecific/AIRS/which_airs_retrieval.m
