# Choosing a detrend

Every detrend trades two errors against each other. This page defines them,
gives measured numbers for each method, and says which suits which study.
The numbers come from a one-month pilot (January 2007, real SABER, HIRDLS,
GNSS-RO and ACE sampling, synthetic waves without noise), so treat them as
provisional.

## Concepts

- **Background:** the large-scale temperature field that a detrend tries to
  remove: the zonal mean, planetary waves and tides. In the pilot it was ERA5
  temperature, reduced to zonal waves 0-6 at each latitude, height and time,
  and sampled at the real profile points.
- **Leakage:** the background a method fails to remove, which then looks
  like gravity waves. It is measured as the RMS (K) of the perturbation the
  method returns when given the background alone.
- **Response (share kept):** the fraction of a known wave that survives the
  detrend, computed as sum(x y) / sum(x²), where x is the true wave and y the
  perturbation the method returns. A response of 1 keeps the wave whole,
  and 0 removes it.
- **Vertical filters** work on each profile alone (`detrend` presets
  `savgol`, `wang05`, `zink01`). They cannot tell a gravity wave from
  background with the same vertical wavelength. So they lose long vertical
  wavelengths, and they leak where the background bends sharply with height
  (tropopause, stratopause).
- **Zonal fits** fit planetary waves in longitude (and time) across many
  profiles (`load_limb_sounders(..., pw_fit=...)`). They keep long vertical
  wavelengths, but each fit has p unknowns, and those unknowns also absorb
  part of the real gravity waves. This is **overfitting**.
- **The overfitting formula.** For waves with random phase between
  profiles, the share kept is about

      kept ≈ 1 − p / N_eff,

  where p is the number of unknowns in one fit, and N_eff is the effective
  number of profiles in that fit. N_eff is Kish's effective sample size of
  the fit weights w: N_eff = (Σw)² / Σw². The reason: a least-squares fit
  of p unknowns to N independent points is a projection of rank p, so on
  average it absorbs a share p/N of any signal unrelated to the fit's basis
  functions. This matches the simulations to within about 0.04 for
  random waves. Real gravity waves are coherent over hundreds of km, so
  neighbouring profiles are not independent, and they lose more than the
  formula predicts. For example, Ern on SABER keeps 0.53 of waves correlated
  over 300 km, against 0.71 predicted. So estimate the loss by simulation,
  not with the formula.

## Measured trade-offs (SABER / HIRDLS)

| Method | How to get it | Keeps a 12 km wave (300 km horizontal) | Keeps coherent waves (300 km) | ERA5 leakage, 25-60 km (K) | ERA5 leakage, 50-80°N, January (K) |
|---|---|---|---|---|---|
| Wang-style bands | `detrend(..., "wang05", window=...)`, 7 km bands tiled over the grid | 0.05 | 0.05 | 0.3 | 0.3 |
| Zink & Vincent band-pass | `detrend(..., "zink01", wavelengths_km=(1.5, 11), bottom_km=<grid bottom>)` | 0.3 | 0.3 | 0.6 | 0.6 |
| Butterworth, 15 km | as above, `wavelengths_km=(1.5, 15)` | 0.9 | 0.9 | 1.0 | 1.2 |
| Savitzky-Golay, 18 km | `detrend(..., "savgol")` | 0.8 | 0.8 | 1.1 | 1.3 |
| Hindley | `pw_fit="hindley23"` | 0.8-0.9 | 0.6 | 1.4-1.5 | 2.7-2.9 |
| PWGrid | `pw_fit="pwgrid"` | 0.9 | 0.8 | 1.6-1.7 | 2.9-3.3 |
| Ern | `pw_fit="ern18"`, `long_vertical_km=None` | 0.7-0.75 | 0.5 | 0.85-0.9 | 1.6-1.9 |
| Ern, 1-day periods | as above, `min_period_days=1` | 0.5 | 0.3 | 0.4 | 0.6 (SABER only) |

Notes:
- `zink01` defaults (0.45-11 km from 12 km) are for radiosondes: on a 0.5 km
  limb grid the short limit must be above 1 km, and `bottom_km` should be the
  grid bottom.
- The Ern options go in `pw_options`.
- The 40 km step (curate's default `long_vertical_km=40`) lowers Ern's
  leakage by about 0.1 K, but cuts a 25 km vertical wave to about 0.5.
- The vertical filters keep a 6 km wave almost whole, except Wang-style
  bands (about 0.5).
- GNSS-RO is scored at 15-35 km, where the tropopause adds about 1-2.5 K of
  leakage to the vertical filters (Savitzky-Golay 2.5 K).
- ACE is too sparse for any zonal fit.

## Which to use when

- **Vertical wavelengths under about 10 km, or sparse data (ACE):** a
  vertical band-pass (`zink01`). It leaks about 0.6 K and keeps a 6 km wave
  whole. Wang-style bands leak less but suit only waves of about 5 km or
  shorter.
- **Longer vertical wavelengths, dense sampling (SABER, HIRDLS, GNSS-RO):**
  Ern (`pw_fit="ern18"`). Its share kept is lower than Hindley's or PWGrid's,
  but so is its leakage. Report or correct the share removed (30-50 %).
- **Background leakage matters more than amplitude (for example the polar
  winter vortex):** Ern with `min_period_days=1`, or a vertical filter. State
  that about half the wave signal is removed.
- **Comparison with earlier studies:** use the published method. Report the
  leakage and share kept from this page alongside the results.
- **Any zonal fit:** never fit across instruments, and estimate the
  overfitting loss for your own sampling by simulation.
