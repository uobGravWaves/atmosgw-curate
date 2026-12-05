# Known limitations

The one list of what the sampler does not do, does differently on purpose, or
rests on unchecked information. Details are in the documents linked.

## Data that are not sampled

- **GNSS-RO profiles from JPL** in the merged files have no `Azim` (and no
  per-level positions), so they have no line of sight and are not sampled:
  about 6 % of points on 2007-01-01 (`docs/sample/characterisations.md`, GNSS).
- **An AIRS scan line with a missing centre footprint** (positions 45 or 46)
  is dropped: the look direction of every footprint in the scan is taken from
  the midpoint of those two (`nadir.look_azimuth`), so it is NaN and the plan
  marks the whole scan line not valid.
- **AIRS 3-D levels outside 15-63 km** (the resolution table's range) are not
  sampled. `load_nadir_sounders` loads 20-60 km by default, as MATLAB samples.
- **AIRS 2-D channel 8mu** has no kernel: `make_plan` refuses it.
- **Any measurement** with NaN latitude, longitude, pressure, time or viewing
  angle, or whose centre pressure is outside the model's levels
  (`docs/sample/quirks.md`, K1, K3). No observation mask is inherited.

## Approximations

- **AIRS slant over high terrain**: the line of sight is traced from 0 km
  (heights above the footprint, taken to be at 0 km), not from the model's
  surface (`nadir` module docstring).
- Vertical distances are standard-atmosphere kilometres, as MATLAB
  (`docs/sample/quirks.md`, K5; `docs/sample/upgrade_options.md`, 3 and 7).
- Widths constant with height for HIRDLS, SABER and GNSS; the MLS width along
  the line of sight does not grow above about 65 km (`docs/sample/characterisations.md`).
- An AIRS 2-D value is a kernel average of kinetic temperature, not a
  radiative-transfer brightness temperature.
- No interpolation between the last latitude row and the pole.
- No minimum `valid_weight_fraction` (by decision): filter on it and on
  `on_grid_fraction` yourself.
- Automatic node counts are checked on a subsample (2 %, at least 300):
  an estimate, not a guarantee for every measurement (`docs/sample/validation.md`,
  stage 4). Blobs cut by the model top or surface were not in the samples
  used to set the starting counts.
- Plan, weight table, `fixed_mask` and results are outside `memory_budget`;
  `mask_from_field` and `GriddedField.values` read a whole time step.
- `time="linear"` costs twice as much as "nearest" and smears moving phase
  fronts; a changed surface pressure invalidates dependent weight-table rows.
- Limb plans with a vertical viewing angle other than 90 degrees raise
  `NotImplementedError`; nadir plans cannot use the factored or table methods
  or `mode="matlab"`.

## Deliberate differences from the MATLAB sampler

Python and MATLAB differ by design (`docs/sample/quirks.md`), mainly:

- Q1: every node to 4 sigma, no 97 % cut;
- Q2: vertical nodes even in height, not in log pressure;
- Q9: ERA5 with each column's surface pressure, not a fixed 636 hPa;
- AIRS: MATLAB weights each kernel node per log-pressure step; here the
  kernels are weights per km (Corwin's decision, 2026-12-05). With MATLAB's
  rules Python reproduces MATLAB's 2-D values to 0.01-0.02 K rms; with its own
  rules it differs by 0.44-0.63 K rms (3-D) and by up to 1.4 K in 2-D channel
  means (`docs/sample/validation.md`, "AIRS against MATLAB").

## UNVERIFIED

- **`Azim` in ROM SAF profiles.** How the merged files filled `Azim` for ROM
  SAF profiles is unknown (the merge code is not in the repositories). ROM SAF's
  own `azimuth` is the GNSS-to-LEO line of sight from true north (ROPP IO User
  Guide v12.0, 2025-09-05, Table 3.1), 180 degrees from UCAR's `Azim`. Harmless
  for a symmetric Gaussian if the merge copied it.
- Instrument values and line-of-sight conventions marked UNVERIFIED or NOT
  OBTAINED in `docs/sample/characterisations.md` (e.g. the definitions of HIRDLS
  `ViewDirectionAtNominalAltitude` and MLS `LineOfSightAngle`; whether quoted
  resolutions are averaging-kernel FWHMs).
- The MATLAB-matching mode's single-precision details (`docs/sample/quirks.md`,
  "MATLAB-matching mode").
- The relations in `docs/sample/theory/relations.md` marked "derived here" have not
  been reviewed by a second person.
- Where the group's AIRS `.mat` files (`airs3d_resolution_e5.mat`,
  `airs2d_resolution.mat`) are published, if anywhere (`docs/sample/characterisations.md`,
  "Bundled data files").
