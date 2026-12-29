# Choosing a detrend

Every detrend trades two errors against each other. This page defines them,
describes the methods, explains how they were tested, gives the measured
numbers, and says which suits which study. The numbers come from a one-month
pilot (January 2007, real SABER, HIRDLS, GNSS-RO and ACE sampling, synthetic
waves without noise), so treat them as provisional. They describe these
conditions only: the share of a wave a method keeps depends on the sampling,
the period and region, and on how coherent the waves are, so the numbers here
are not correction factors for other studies (see "Which to use when"). The
pilot scripts are not part of this repository.

The answer depends on the instrument as well as the study. For SABER and
HIRDLS at 25-60 km, the methods differ widely. For GNSS-RO at 15-35 km,
Hindley and Ern perform about the same: the fast planetary waves and tides
that separate them higher up are weak at those heights.

## Concepts

- **Background:** the large-scale temperature field that a detrend tries to
  remove: the zonal mean, planetary waves and tides. In the pilot it was
  either a synthetic field or ERA5 ([Hersbach et al. 2020](https://doi.org/10.1002/qj.3803)) temperature reduced to zonal waves 0-6 (see
  "How the tests were done").
- **Perturbation:** what the detrend returns, taken to be gravity waves.
- **Leakage:** the background a method fails to remove, which then looks
  like gravity waves. It is measured as the RMS (K) of the perturbation the
  method returns when given the background alone.
- **Response (share kept):** the fraction of a known wave that survives the
  detrend, computed as sum(x y) / sum(x²), where x is the true wave and y the
  perturbation the method returns (the regression of y on x). A response of
  1 keeps the wave whole, and 0 removes it. For the zonal fits,
  values slightly above 1 or below 0 are sampling noise. For the vertical
  filters, values above 1 belong to the filter itself: it amplifies those
  waves. The default Savitzky-Golay detrend (order 2, 18 km frame, 0.5 km
  grid) keeps 0.89 of a wave of 6 km vertical wavelength, 1.11 at 7 km, 1.24
  at 8 km, 1.21 at 9 km, 1.10 at 10 km and 0.80 at 12 km, so an 8 km wave
  comes out with 1.24 times its amplitude and 1.53 times its potential energy
  and momentum flux.
- **Vertical filters** work on each profile alone (`detrend` presets
  `savgol`, `wang05`, `zink01`). They cannot tell a gravity wave from
  background with the same vertical wavelength. So they lose long vertical
  wavelengths, and they leak where the background bends sharply with height
  (tropopause, stratopause), but they do not depend on how densely an
  instrument samples.
- **Zonal fits** fit planetary waves in longitude (and time) across many
  profiles (`detrend(g, "ern18")` and the like). They keep long vertical
  wavelengths, but each fit has p unknowns, and those unknowns also absorb
  part of the real gravity waves. This is **overfitting**. They also leak
  background that changes faster, or on smaller scales, than their basis
  functions can follow.

## Overfitting: the 1 - p / N_eff estimate

A zonal fit estimates p unknowns (the coefficients of its basis functions:
cosines and sines of zonal waves, and in `ern18` also of their frequencies) at
each latitude and height, from the profiles near it. For waves with random phase
between profiles, the share kept is about

    kept ≈ 1 − p / N_eff,

where p is the number of unknowns in one fit, and N_eff is the effective
number of profiles in that fit.

- **Why.** A least-squares fit of p unknowns to N independent points is a
  projection of rank p (its hat matrix H has trace p), so on average it
  absorbs a share p/N of any signal unrelated to the fit's basis functions,
  and the residual keeps 1 − p/N of it.
- **Profiles, not levels.** All levels of one profile see the same wave, so
  the independent samples are profiles.
- **Weights.** Fits that weight profiles (Gaussian in latitude, height and
  time for `hindley23`; Gaussian in latitude and height within a time window
  for `ern18`) use Kish's effective sample size of the weights w (Kish 1965, *Survey Sampling*, Wiley; a book, no DOI):
  N_eff = (Σw)² / Σw². Using N_eff here is our approximation (UNVERIFIED: an
  unpublished derivation, checked only against our simulations).
- **Tides in `ern18`.** The tide step fits again, per orbit leg, so its loss
  adds: kept ≈ 1 − p/N_eff − p_tide/N_tide, with p_tide = 13 (waves 0-6,
  stationary) per leg and N_tide the profiles of one leg in the 5-day tide
  window.
- **Unknowns per fit:** `hindley23` 19 (mean and waves 1-9); `pwgrid` 7
  (mean and waves 1-3); `ern18` 403 at its defaults (waves 0-6 and
  frequencies k/31 cycles per day up to 1/2: 1 + 2×15 for the mean plus
  6 × 31 × 2 for the waves), 819 with `min_period_days` 1, 217 with
  `max_wave` 3.
- **Example.** SABER, `ern18` defaults: N_eff ≈ 1730, N_tide ≈ 139, so kept
  ≈ 1 − 403/1730 − 13/139 ≈ 0.67; measured 0.69-0.72.
- **How good it is.** It matched the simulations to within about 0.04 for
  random waves with dense sampling. It fails when the fits have few
  profiles: there the code rejects poorly conditioned fits, and the
  remaining ones keep more than predicted.
- **Real waves lose more.** Real gravity waves are coherent over hundreds of
  km, so neighbouring profiles are not independent and fewer of them count.
  For example, `ern18` on SABER keeps 0.53 of waves correlated over 300 km,
  against 0.71 predicted (HIRDLS 0.56 against 0.91). So estimate the loss
  by simulation for your own sampling, not with the formula.

<img src="images/detrend_overfitting.png" width="450" alt="Predicted share kept (1 - p/N_eff) against simulated share kept, random-phase and coherent waves">

## The methods

How each was run in the pilot. The planetary-wave fits are `detrend` steps on
gridded data: `detrend(g, "ern18", **options)`. The pilot ran them through the
loader (`load_limb_sounders(..., pw_fit=..., pw_options={...})`, since removed)
at fixed 0.5 km heights, before gridding; `detrend` now fits at the grid's
levels, so results can differ a little. The option names are the same.

<details>
<summary>Table: the methods and their curate options (15 rows)</summary>

| Method | How to get it | What it does |
|---|---|---|
| Savitzky-Golay ([Savitzky and Golay 1964](https://doi.org/10.1021/ac60214a047)) | `detrend(g, "savgol")` | 2nd-order polynomial fitted in a sliding 18 km frame of each profile; the fit is the background |
| Wang-style bands | `detrend(g, "wang05", window=((20, 27), (27, 34), ...))` | one quadratic per profile in each 7 km band, tiled from the grid bottom ([Wang et al. 2005](https://doi.org/10.1175/JAS-3364.1) use two fixed bands; the tiling is ours) |
| [Zink & Vincent](https://doi.org/10.1029/2000JD900847) band-pass | `detrend(g, "zink01", wavelengths_km=(1.5, 11.0), bottom_km=<grid bottom>)` | 5th-order zero-phase Butterworth band-pass in height; keeps vertical wavelengths 1.5-11 km. The radiosonde defaults (0.45-11 km from 12 km) need levels less than 0.225 km apart |
| Butterworth, 15 km | as above, `wavelengths_km=(1.5, 15.0)` | the same filter with a 15 km long limit ([Ehard et al. 2015](https://doi.org/10.5194/amt-8-4645-2015) / [Strube et al. 2020](https://doi.org/10.5194/amt-13-4927-2020) style) |
| Hindley | `detrend(g, "hindley23")` | N. Hindley's method (MATLAB `pw_hindley_v2`, unpublished): mean and zonal waves 1-9 at each latitude and height, Gaussian weights (FWHM 4°, 2 km, 1 day), one fit every 24 h, interpolated in time |
| Hindley, 6-hourly | `interval_hours=6` | as above, a fit every 6 h |
| Hindley, 8° / 2 d | `fwhm=(8, 2, 2)` | wider weights |
| Hindley, day/night split | pilot scripts only | the same fit made separately for ascending and descending orbit legs (SABER, HIRDLS) or local times 06-18 and 18-06 (GNSS); each profile gets its own half's fit |
| Ern | `detrend(g, "ern18", long_vertical_km=None)` | after [Ern et al. 2018](https://doi.org/10.5194/essd-10-857-2018), Sect. 3.2 (method of [Ern et al. 2011](https://doi.org/10.1029/2011JD015821)): zonal waves 0-6 with periods of 2 days or longer, fitted together in longitude and time over 31 days centred on each day; then stationary waves 0-6 per orbit leg over 5 days (tides; `tides=False` for GNSS-RO and ACE) |
| Ern with the 40 km step | `detrend(g, "ern18")` (`long_vertical_km` 40, the default) | Ern, then removes from each profile the strongest oscillation with a vertical wavelength of 40-200 km |
| Ern variants | options `max_wave` (3), `min_period_days` (4 or 1), `fwhm` ((8, 2)), `max_wave` 0 (zonal mean only) | fewer or more unknowns |
| PWGrid | `detrend(g, "pwgrid")` | a corrected version of the group's MATLAB `PWgrid` (unpublished): daily (window 1 day) mean and zonal waves 1-3, fitted to the means of 20° × 5° longitude-latitude bins at each height; bands with less than 66 % of bins filled have no fit |
| PWGrid variants | options `window_days` 3; `max_wave` 6 with `min_filled` 75; `max_wave` 7 with `min_filled` 85; `lon_bin` 10 | 6 and 7 waves need more filled bins than 66 % of 18 |
| GLOFI-like settings | `detrend(g, "ern18", max_wave=7, min_period_days=1, window_days=28, long_vertical_km=None)` | the wavenumber, period and window of GLOFI ([Mathew et al. 2026](https://doi.org/10.5194/amt-19-949-2026)), without GLOFI's smoothing of the fitted spectra |
| Along-track mean | pilot scripts only | a 31-day mean in 5° × 20° bins, then a 1000 km running mean of the residual along the orbit track (needs at least 3 profiles; adapted from the abstract of Yan, Arnold and Remedios 2010, [JGR 115, D10113](https://doi.org/10.1029/2008JD011511); details UNVERIFIED: the full paper not read) |

</details>

## How the tests were done

- **Sampling.** The real profile positions and times of each instrument from
  3 January to 6 February 2007 (SABER 49,776 profiles, HIRDLS 193,582,
  GNSS-RO 107,844, ACE 560), with synthetic temperatures put in place of the
  measured ones. Zonal fits used all 35 days; results were scored on
  20 January only.
- **Heights.** SABER, HIRDLS and ACE loaded at 15-80 km, GNSS-RO at 8-40 km
  (levels thinned to about 0.6 km). Zonal fits made at 0.5 km steps over the
  same ranges.
- **Scoring.** Leakage and plane-wave response on the regular 0.5 km grid of
  `grid_limb_sounders`, over 25-60 km and |latitude| < 50° (GNSS-RO
  15-35 km; ACE all latitudes, as it sampled only high latitudes in January),
  plus 50-80°N where stated. Overfitting on the native points, same region.
- **Plane waves (response).** 1 K, T' = cos(2π x / λh + 2π z / λz − ω t),
  with x = R cos(latitude) × longitude (eastward distance), λz 6, 12 and 25 km,
  λh 300 and 3000 km, stationary (ω = 0) or with an 8-hour period (for the
  waves shown, within about 0.1 of the stationary ones; only stationary
  waves are shown).
- **Random-phase waves (overfitting).** 1 K, cos(2π z / 12 km + φ), with φ
  random for each profile: no horizontal structure at all.
- **Coherent waves (overfitting).** 1 K RMS, cos(2π z / 12 km) in height
  times a Gaussian random field in the horizontal with correlation
  exp(−r² / 2L²), L = 300 or 1000 km, decorrelating over about 6 hours,
  made from 256 random Fourier components. Their horizontal wavelengths are
  typically 5-6 L (about 1500-2000 km for L = 300 km; 5000-6000 km for
  L = 1000 km).
  L = 1000 km waves reach planetary scales, so part of their loss is
  arguably correct.
- **Smooth synthetic background.** A zonal mean (220 K + 45 K exp(−((z −
  50 km)/12 km)²) + a 15 K winter gradient), a stationary wave 1 (10 K
  north of 20°N), a 16-day wave 1 (4 K), a quasi-2-day wave 3 (3 K above
  30 km), a 5-day wave 2 (2 K), a migrating diurnal tide (2.5 K) and a
  semidiurnal tide (1 K).
- **Harder synthetic background.** As above, but with a sharp tropopause (at
  12-16 km by latitude) and stratopause (50 km), a displaced polar vortex
  (−25 K, edge at 57-73°N by longitude, 5° wide, 25-55 km), a 6 K 2-day
  wave, and a Kelvin wave (wave 1, 3.5 days, 2 K, 10 km vertical wavelength,
  in the tropics).
- **ERA5 background.** ERA5 temperature (1.5°, 3-hourly, 137 levels) moved to
  150 pressure levels (450-0.01 hPa), reduced to zonal waves 0-6 at each
  latitude, level and time step (a light Gaussian smoothing in latitude,
  σ 1.5°), and sampled at each profile point by pressure, latitude and
  longitude at the nearest 3-hourly step. A version with waves 0-12 was also
  run: waves 7-12 add about 0.8 K RMS, about 90 % of it varying faster than
  a day, and raise the zonal fits' leakage by only 0.1-0.2 K. ERA5 is less
  realistic above about 1 hPa (48 km; UNVERIFIED: an assumption, no source found), so leakage was also scored at
  25-45 km.

## Results

<img src="images/detrend_tradeoff.png" width="900" alt="Leakage of the ERA5 background against share of gravity waves kept, per method, for SABER, HIRDLS and GNSS-RO">


### Plane waves: response (vertical / horizontal wavelength, km)

<img src="images/detrend_response.png" width="700" alt="Plane-wave response against vertical wavelength for vertical filters and zonal fits, SABER">


SABER:

<details>
<summary>Table: plane-wave response, SABER (18 rows)</summary>

| Method | 6 / 300 | 6 / 3000 | 12 / 300 | 12 / 3000 | 25 / 300 | 25 / 3000 |
|---|---|---|---|---|---|---|
| Wang-style bands | 0.54 | 0.54 | 0.05 | 0.05 | 0.00 | 0.00 |
| Zink & Vincent 1.5-11 km | 1.01 | 1.01 | 0.30 | 0.28 | 0.00 | 0.00 |
| Butterworth 1.5-15 km | 1.00 | 1.00 | 0.86 | 0.91 | 0.02 | 0.01 |
| Savitzky-Golay 18 km | 0.91 | 0.90 | 0.81 | 0.82 | 0.11 | 0.09 |
| Hindley | 0.82 | 0.68 | 0.77 | 0.58 | 0.75 | 0.55 |
| Hindley, 6-hourly | 0.77 | 0.60 | 0.69 | 0.47 | 0.67 | 0.43 |
| Hindley, day/night split | 0.68 | 0.51 | 0.58 | 0.36 | 0.55 | 0.32 |
| Hindley 8° / 2 d, split | 0.89 | 0.77 | 0.85 | 0.69 | 0.84 | 0.67 |
| Ern, no 40 km step | 0.77 | 0.77 | 0.70 | 0.68 | 0.68 | 0.65 |
| Ern with 40 km step | 0.77 | 0.77 | 0.70 | 0.68 | 0.51 | 0.67 |
| Ern, periods ≥ 1 day (SABER only) | 0.61 | 0.47 | 0.50 | 0.26 | 0.46 | 0.20 |
| Ern, zonal mean only | 0.97 | 1.00 | 0.96 | 1.00 | 0.96 | 0.99 |
| PWGrid | 0.88 | 0.73 | 0.88 | 0.72 | 0.88 | 0.72 |
| PWGrid, 3-day window | 0.98 | 0.95 | 0.98 | 0.95 | 0.98 | 0.95 |
| PWGrid, 6 waves | 0.80 | 0.61 | 0.80 | 0.60 | 0.80 | 0.59 |
| PWGrid, 7 waves | 0.77 | 0.59 | 0.77 | 0.58 | 0.77 | 0.58 |
| GLOFI-like settings | 0.57 | 0.46 | 0.44 | 0.25 | 0.40 | 0.18 |
| Along-track mean | 0.66 | 0.16 | 0.66 | 0.13 | 0.65 | 0.13 |

</details>

HIRDLS:

<details>
<summary>Table: plane-wave response, HIRDLS (16 rows)</summary>

| Method | 6 / 300 | 6 / 3000 | 12 / 300 | 12 / 3000 | 25 / 300 | 25 / 3000 |
|---|---|---|---|---|---|---|
| Wang-style bands | 0.54 | 0.54 | 0.05 | 0.05 | 0.00 | 0.00 |
| Zink & Vincent 1.5-11 km | 1.01 | 1.01 | 0.28 | 0.28 | 0.00 | 0.00 |
| Butterworth 1.5-15 km | 1.00 | 1.00 | 0.91 | 0.91 | 0.01 | 0.01 |
| Savitzky-Golay 18 km | 0.90 | 0.90 | 0.82 | 0.82 | 0.09 | 0.09 |
| Hindley | 0.90 | 0.81 | 0.87 | 0.75 | 0.86 | 0.73 |
| Hindley, day/night split | 0.81 | 0.68 | 0.75 | 0.58 | 0.73 | 0.55 |
| Hindley 8° / 2 d, split | 0.91 | 0.92 | 0.88 | 0.90 | 0.87 | 0.89 |
| Ern, no 40 km step | 0.81 | 0.66 | 0.75 | 0.56 | 0.74 | 0.53 |
| Ern with 40 km step | 0.81 | 0.66 | 0.75 | 0.56 | 0.78 | 0.56 |
| Ern, zonal mean only | 0.98 | 0.99 | 0.97 | 0.99 | 0.97 | 0.99 |
| PWGrid | 0.94 | 0.76 | 0.93 | 0.75 | 0.93 | 0.74 |
| PWGrid, 3-day window | 0.96 | 1.06 | 0.95 | 1.07 | 0.95 | 1.07 |
| PWGrid, 6 waves | 0.91 | 0.62 | 0.91 | 0.60 | 0.91 | 0.60 |
| PWGrid, 7 waves | 0.91 | 0.60 | 0.90 | 0.58 | 0.90 | 0.57 |
| GLOFI-like settings | 0.73 | 0.33 | 0.67 | 0.14 | 0.65 | 0.08 |
| Along-track mean | 0.85 | 0.16 | 0.84 | 0.12 | 0.84 | 0.11 |

</details>

The vertical filters do not depend on the horizontal wavelength or the
instrument. The 40 km step mostly affects vertical wavelengths near 40 km and
longer (SABER: a 50 km wave keeps about 0.01-0.05 with it, against about
0.6-0.75 without).

### Overfitting: share kept of 12 km waves

Random phase / coherent over L = 300 km / coherent over L = 1000 km (seed 1;
"-" not run). Vertical filters keep the same share as for a plane wave of the
same vertical wavelength (about 0.05-0.9 at 12 km, see above), whatever the
horizontal structure.

<details>
<summary>Table: share kept, random / coherent 300 km / coherent 1000 km (16 rows)</summary>

| Method | SABER | HIRDLS | GNSS-RO |
|---|---|---|---|
| Hindley | 0.77 / 0.59 / 0.49 | 0.92 / 0.64 / 0.57 | 0.87 / 0.75 / 0.60 |
| Hindley 8° / 2 d | - / 0.81 / 0.69 | - / 0.81 / 0.73 | - / 0.88 / 0.75 |
| Hindley, day/night split | 0.57 / 0.38 / 0.28 | 0.86 / 0.40 / 0.28 | 0.76 / 0.64 / 0.49 |
| Hindley 8° / 2 d, split | 0.83 / 0.70 / 0.55 | 0.95 / 0.68 / 0.51 | 0.91 / 0.83 / 0.68 |
| Ern | 0.69 / 0.53 / 0.37 | 0.90 / 0.56 / 0.46 | 0.87 / 0.75 / 0.54 |
| Ern, waves 0-3 | - / 0.72 / 0.62 | - / 0.75 / 0.72 | - / 0.85 / 0.74 |
| Ern, periods ≥ 4 days | - / 0.73 / 0.64 | - / 0.75 / 0.68 | - / 0.86 / 0.73 |
| Ern, 8° latitude | - / 0.66 / 0.42 | - / 0.67 / 0.48 | - / 0.83 / 0.59 |
| Ern, periods ≥ 1 day (SABER only) | 0.51 / 0.30 / 0.14 | - | - |
| Ern, zonal mean only | 0.98 / 0.97 / 0.94 | 0.99 / 0.96 / 0.95 | 0.99 / 0.97 / 0.95 |
| PWGrid | 0.89 / 0.80 / 0.66 | 0.97 / 0.81 / 0.75 | 0.95 / 0.89 / 0.76 |
| PWGrid, 3-day window | 0.97 / 0.92 / 0.88 | 0.99 / 0.93 / 0.91 | 0.98 / 0.95 / 0.90 |
| PWGrid, 6 waves | 0.81 / 0.62 / 0.44 | 0.94 / 0.67 / 0.54 | 0.91 / 0.79 / 0.57 |
| PWGrid, 7 waves | 0.78 / 0.56 / 0.39 | 0.93 / 0.63 / 0.47 | 0.89 / 0.76 / 0.54 |
| GLOFI-like settings | 0.46 / 0.22 / 0.09 | 0.81 / 0.23 / 0.08 | 0.72 / 0.54 / 0.24 |
| Along-track mean | 0.65 / 0.32 / 0.06 | 0.89 / 0.33 / 0.05 | - |

</details>

### Leakage (RMS K)

Smooth synthetic / harder synthetic / ERA5 waves 0-6 / ERA5 waves 0-6 at
50-80°N ("-" not run). ERA5 at 25-45 km is 0.0-0.3 K lower than at 25-60 km
for the zonal fits, and about the same or slightly higher (by up to 0.1 K) for
the vertical filters.

<details>
<summary>Table: leakage by background, per instrument (16 rows)</summary>

| Method | SABER | HIRDLS | GNSS-RO |
|---|---|---|---|
| Wang-style bands | 0.07 / 0.43 / 0.31 / 0.32 | 0.08 / 0.41 / 0.32 / 0.31 | 0.03 / 0.42 / 0.63 / 0.26 |
| Zink & Vincent 1.5-11 km | 0.02 / 0.61 / 0.62 / 0.64 | 0.02 / 0.60 / 0.65 / 0.63 | 0.06 / 0.64 / 1.22 / 0.48 |
| Butterworth 1.5-15 km | 0.06 / 0.95 / 0.98 / 1.19 | 0.05 / 0.94 / 1.01 / 1.17 | 0.15 / 0.83 / 1.63 / 0.74 |
| Savitzky-Golay 18 km | 0.29 / 1.02 / 1.06 / 1.28 | 0.31 / 1.02 / 1.11 / 1.28 | 0.24 / 1.31 / 2.47 / 0.89 |
| Hindley | 0.81 / 2.18 / 1.36 / 2.67 | 1.04 / 2.27 / 1.50 / 2.87 | 0.37 / 0.60 / 0.79 / 1.20 |
| Hindley, 6-hourly | 0.52 / 1.26 / 1.12 / 1.89 | - / 1.53 / 1.22 / 2.04 | - / 0.47 / 0.72 / 0.92 |
| Hindley, day/night split | 0.72 / 1.77 / 0.81 / 1.96 | 0.67 / 1.88 / 0.92 / 2.22 | 0.35 / 0.56 / 0.70 / 1.04 |
| Ern, no 40 km step | 0.09 / 0.26 / 0.85 / 1.64 | 0.08 / 0.26 / 0.89 / 1.94 | 0.21 / 0.37 / 0.75 / 0.89 |
| Ern with 40 km step | 0.06 / 0.14 / 0.73 / 1.33 | 0.02 / 0.11 / 0.79 / 1.48 | 0.16 / 0.35 / 0.72 / 0.74 |
| Ern, waves 0-3 | 0.10 / 0.27 / 1.14 / 2.13 | 0.08 / 0.26 / 1.26 / 2.35 | 0.22 / 0.37 / 1.20 / 1.23 |
| Ern, periods ≥ 4 days | 0.69 / 2.15 / 1.44 / 3.47 | 0.79 / 2.36 / 1.52 / 4.15 | 0.24 / 0.66 / 0.90 / 1.79 |
| Ern, periods ≥ 1 day (SABER only) | - / - / 0.37 / 0.61 | - | - |
| PWGrid | 0.96 / 1.95 / 1.60 / 3.29 | 1.08 / 2.12 / 1.70 / 2.87 | 0.54 / 0.68 / 1.22 / 1.65 |
| PWGrid, 7 waves | 1.00 / 2.01 / 1.50 / 2.92 | 1.12 / 2.21 / 1.59 / 2.66 | 0.53 / 0.67 / 0.76 / 1.50 |
| GLOFI-like settings | 0.07 / 0.18 / 0.29 / 0.44 | 0.02 / 0.10 / 0.23 / 0.47 | 0.10 / 0.33 / 0.56 / 0.53 |
| Along-track mean | 0.06 / 0.11 / 0.27 / 0.72 | 0.03 / 0.07 / 0.33 / 0.68 | - |

</details>

### Where the leakage comes from

<img src="images/detrend_leakage_sources.png" width="650" alt="Leakage by part of the harder synthetic background, per method, SABER">


Harder synthetic field, SABER, each part alone (RMS K; the vortex scored at
50-80°N, the rest at |latitude| < 50°):

<details>
<summary>Table: leakage by part of the harder field, SABER (13 rows)</summary>

| Method | sharp mean profile | vortex | 2-day wave (6 K) | Kelvin wave | other planetary waves and tides | all |
|---|---|---|---|---|---|---|
| Wang-style bands | 0.42 | 0.10 | 0.03 | 0.06 | 0.01 | 0.43 |
| Zink & Vincent 1.5-11 km | 0.59 | 0.25 | 0.04 | 0.16 | 0.00 | 0.61 |
| Butterworth 1.5-15 km | 0.92 | 0.40 | 0.08 | 0.21 | 0.01 | 0.95 |
| Savitzky-Golay 18 km | 0.99 | 0.57 | 0.09 | 0.23 | 0.07 | 1.02 |
| Hindley | 0.23 | 0.34 | 1.95 | 0.11 | 0.66 | 2.18 |
| Hindley, 6-hourly | 0.24 | 0.33 | 1.11 | 0.07 | 0.57 | 1.26 |
| Hindley, day/night split | 0.25 | 0.44 | 1.60 | 0.10 | 0.32 | 1.77 |
| Ern, no 40 km step | 0.12 | 0.20 | 0.21 | 0.04 | 0.08 | 0.26 |
| Ern with 40 km step | 0.10 | 0.09 | 0.04 | 0.04 | 0.08 | 0.14 |
| Ern, periods ≥ 4 days | 0.11 | 0.15 | 2.16 | 0.28 | 0.11 | 2.15 |
| PWGrid | 0.15 | 0.59 | 1.73 | 0.10 | 0.72 | 1.95 |
| GLOFI-like settings | 0.17 | 0.23 | 0.02 | 0.04 | 0.04 | 0.18 |
| Along-track mean | 0.03 | 0.58 | 0.08 | 0.02 | 0.05 | 0.11 |

</details>

- **Vertical filters** leak mainly at sharp bends of the profile
  (tropopause, stratopause) and keep any wave with a short vertical
  wavelength, such as the Kelvin wave.
- **Zonal fits** leak background that changes faster than they can follow.
  With the smooth synthetic field, `hindley23` removed the stationary and
  16-day waves to 0.01-0.04 K, but left about a fifth of the 5-day wave
  (0.32 K) and 0.6-0.7 K of the 2-day wave (SABER, HIRDLS); `ern18` left at
  most 0.08 K of any of them. Below about 35 km, where GNSS-RO is scored,
  these fast waves are weak, so the difference largely disappears there.
- **ERA5.** The zonal fits leak more on ERA5 than on either synthetic field,
  most in the polar winter. With periods down to 1 day, `ern18`'s leakage
  falls from 0.85 to 0.37 K (SABER) at the cost of keeping about half as much
  of the waves, so most of the remaining leakage is background that changes
  within one or two days.

### Other instruments

- **GNSS-RO** is scored at 15-35 km, where the tropopause adds about 1-2.5 K
  of leakage to the vertical filters (Savitzky-Golay 2.5 K). The 2-day wave
  lies mostly above this range. The tide step is off, and splitting by local
  time removes little of the tides.
- **Hindley and Ern are about even for GNSS-RO.** On ERA5 they leak 0.79 and
  0.75 K (Hindley 6-hourly 0.72 K), and they keep the same share of random
  waves (0.87), waves coherent over 300 km (0.75) and 12 km plane waves at
  300 km horizontal wavelength (0.87). Hindley keeps slightly more of waves
  coherent over 1000 km (0.60 against 0.54) and less of 3000 km horizontal
  waves (0.75 against 0.87). In the polar winter (50-80°N), daily Hindley
  fits leak 1.20 K against Ern's 0.89 K; 6-hourly fits bring that to 0.92 K.
  Hindley uses 19 unknowns per fit, against 403 for Ern. On the synthetic
  fields Ern leaked less (0.21 against 0.37 K, and 0.37 against 0.60 K on the
  harder field), but ERA5 is the more realistic background.
- **ACE** (560 profiles in 35 days) is too sparse for any zonal fit:
  `hindley23` and `pwgrid` gave no valid fits on 20 January, and `ern18` fits
  covered about 19 % of points and removed most of any wave there. The
  vertical filters behave as for the other instruments (ERA5 leakage: Wang
  bands 0.26 K, Zink & Vincent 0.54, Butterworth 0.99, Savitzky-Golay 1.04).

## Which to use when

- **Vertical wavelengths under about 10 km, or sparse data (ACE):** a
  vertical band-pass (`zink01`). It leaks about 0.6 K and keeps a 6 km wave
  whole. Wang-style bands leak less but suit only waves of about 5 km or
  shorter.
- **Longer vertical wavelengths, SABER or HIRDLS at 25-60 km:** Ern
  (`"ern18"`). Its share kept is lower than Hindley's or PWGrid's,
  but so is its leakage. Report the share removed (30-50 % in this pilot) and,
  to correct for it, simulate it for your own sampling and wave population. Set
  `long_vertical_km` to `None` if vertical wavelengths near 40 km or longer
  matter; the default 40 km step lowers leakage by about 0.1 K.
- **Longer vertical wavelengths, GNSS-RO at 15-35 km:** Hindley
  (`"hindley23"`) or Ern; they perform about the same. With Hindley,
  use 6-hourly fits (`interval_hours=6`) in the polar
  winter. Report the share removed (about 13-45 % in this pilot, depending on
  how coherent the waves are) and, to correct for it, simulate it for your
  own sampling and wave population.
- **Background leakage matters more than amplitude (for example the polar
  winter vortex):** Ern with `min_period_days=1`, or a vertical filter. State
  that about half the wave signal is removed (in this pilot).
- **Comparison with earlier studies:** use the published method. Report the
  leakage and share kept alongside the results: from your own simulation, or
  from this page as an indication only.
- **Any zonal fit:** never fit across instruments, and estimate the
  overfitting loss for your own sampling by simulation.

## Limits

One month (January 2007, northern winter), synthetic waves without instrument
noise, a single scored day, and our own choice of what counts as background
(ERA5 zonal waves 0-6). Plane waves and the coherent fields were single
realisations (seed 1; a second seed differed by up to about 0.03).
