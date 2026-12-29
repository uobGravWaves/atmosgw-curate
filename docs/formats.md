# Data formats

Every loader, gridder, `grid_4d` and `to_profiles` returns an `xarray.Dataset`
in one of five named, versioned formats. The code is the specification
(`gw.curate.data.formats`, `gw.curate.data.states`);
`gw.curate.data.validate(ds, format)` checks a Dataset and raises with a
list of every problem.

| Format | Current version | Returned by | Used for |
|---|---|---|---|
| `profile` | 3 (1, 2 accepted) | `load_limb_sounders`, `grid_limb_sounders`, `grid_trajectories`, `to_profiles` | limb sounders, occultation, lidar, Aeolus winds, gridded radiosondes |
| `swath` | 2 (1 accepted) | `load_nadir_sounders`, `grid_nadir_sounders` | nadir sounders |
| `time_height` | 1 | `load_time_height`, `grid_time_height` | series at one site (ALOMAR lidar) |
| `trajectory` | 1 | `load_trajectories` | radiosondes, aircraft, balloons |
| `grid_4d` | 1 (preliminary) | `grid_4d` | fields on a regular (time, x, y, level) grid: models, gridded observations |

`profile`, `swath` and `time_height` have a **native** form (loader output:
data where they were measured) and a **gridded** form (gridder output, or
`to_profiles`), told apart by the attribute `gridding`, present only on gridded
data. `trajectory` is native only (`grid_trajectories` returns radiosondes as
gridded profiles). `grid_4d`
is gridded only. `analyse_waves` and `wave_parameters` output is not one of these
formats ("Wave outputs" below).

## Conventions

- `time`: `datetime64[us]`, UTC, leap seconds ignored; missing is NaT.
- Latitude degrees north [-90, 90]; longitude degrees east [-180, 180].
- Altitude km, geometric unless the variable's `comment` says geopotential (and
  how heights not in the files were found). Pressure hPa, temperature K, winds
  m s-1.
- No value is NaN, always with a state saying why; no fill values in outputs.
  (Wave records flag differently: "Wave outputs" below.)
- Types: data variables float32 (profile, time_height and trajectory also
  accept float64, keeping loaded values exactly); coordinates float64; flags
  uint16. Analysis functions compute in float64 and return float32.
- Source indices (rows, profiles, files) are 1-based.
- Signs and wave conventions: `CONTRIBUTING.md`.
- Attributes are text, numbers or lists of them, so Datasets survive
  `to_netcdf`.

## profile (version 3)

Dimensions `profile` (may be length 0), `level`; optional `mode`, `file`.

| Variable | Dimensions | Units | Required |
|---|---|---|---|
| `latitude`, `longitude`, `time`, `altitude` | (profile, level) | degrees, -, km | yes |
| `temperature` | (profile, level) | K | yes, except old PW data and the `hlos_wind` product (then tracked) |
| `pressure` | (profile, level) | hPa | yes; `origin` says whether measured or derived |
| `eastward_wind`, `northward_wind`, `upward_wind` | (profile, level) | m s-1 | tracked |
| `hlos_wind`, `line_of_sight_azimuth` | (profile, level) | m s-1, degree | `hlos_wind` product (Aeolus); `sign_convention` attribute; azimuth towards the satellite |
| `temperature_residual`, `temperature_pw` | (profile, level[, mode]) | K | old PW data only: the loader no longer makes them (use `detrend`); files that have them still load |
| `source_profile`, `source_file`; `original_files` | (profile, level); (file) | - | tracked |
| `dx` | (profile, level) | km | tracked; gridded with `dx=True` |

Optional extras: `temperature_uncertainty` (MLS, HIRDLS); `hlos_wind_uncertainty` (Aeolus); `altitude_source` (MLS: 1
GPH product, 2 hydrostatic, 3 product value at a point failing MLS screening,
4 hydrostatic through such a point); `line_of_sight_azimuth` and `yaw_mode`
(SABER with `line_of_sight=True`; `yaw_mode` 1 north-viewing, -1 south, 0
undetermined).

Native: each profile on its own levels. Gridded: one height scale for all.

## swath (version 2)

Dimensions, in this order: `along_track` (may be length 0), `cross_track`,
then `level` (3-D) or `channel` (2-D with several channels).

| Variable | Dimensions | Units | Required |
|---|---|---|---|
| `latitude`, `longitude`, `time` | (along_track, cross_track) | degrees, - | yes |
| `altitude` | (level), or (along_track, cross_track, level) | km | 3-D |
| `temperature` | (along_track, cross_track, level) | K | 3-D; tracked otherwise |
| `pressure`, `eastward_wind`, `northward_wind`, `upward_wind` | (along_track, cross_track, level) | hPa, m s-1 | tracked |
| `brightness_temperature` | (along_track, cross_track[, channel]) | K | 2-D |
| `brightness_temperature_perturbation`, `_variance` | as above | K, K2 | optional; from the files' producer (`origin` "derived") |
| `channel_wavenumber`, `channel_name` | (channel) | cm-1, - | 2-D with channels |
| `granule`, `granule_day`, `segment` | (along_track) | - | yes (`segment`: 1-based unbroken stretch) |
| `distance_along`, `distance_cross` | (along_track), (cross_track) | km | gridded |
| `dx`, `dy` | (along_track, cross_track) | km | optional, gridded |
| `source_file`, `source_row`; `original_files`; `day_retrieval` | (along_track); (file); (along_track, cross_track) | - | tracked |
| `satellite_latitude`, `satellite_longitude`, `satellite_altitude`, `view_zenith_angle`, `view_azimuth_angle` | (along_track, cross_track) | degrees, km | tracked |

Native: the instrument's pixels (AIRS 135 x 90 per granule, IASI 2 x 60 per
scan, CrIS 3 x 90 per scan). Gridded: a regular grid with `distance_along`,
`distance_cross`, `gap_fill`, `grid_spacing_km` ([along, cross, vertical], NaN
for an irregular vertical step). Both carry `spatial_dims`.

## time_height (version 1)

Dimensions `time` (may be length 0), `level`; optional `file`. `time` is sorted
(stable), never decreasing, no NaT; **repeated times are allowed** (ALOMAR), so
`xr.align` and `merge` on `time` fail.

| Variable | Dimensions | Units | Required |
|---|---|---|---|
| `time` | (time) | - | yes |
| `altitude` | (level) | km | yes |
| `latitude`, `longitude` | () | degrees | yes: the site |
| `temperature`, `eastward_wind`, `northward_wind`, `upward_wind` | (time, level) | K, m s-1 | at least one; others tracked |
| `pressure` | (time, level) | hPa | tracked |
| `<var>_uncertainty` | as `<var>` | as `<var>` | optional |
| `session`, `source_profile`, `source_file`; `original_files` | (time); (file) | - | tracked |

Extra required attribute: `site_name`. Gridded: rows averaged in regular time
bins (`time` the bin centres); per-row variables are dropped (`not_provided`).

## trajectory (version 1)

Dimensions `flight` (may be length 0), `sample`; optional `file`. One row per
flight, samples in path order, padded with NaN/NaT to the longest flight.

| Variable | Dimensions | Units | Required |
|---|---|---|---|
| `latitude`, `longitude`, `time`, `altitude` | (flight, sample) | degrees, -, km | yes (each sample's own position) |
| `temperature`, `pressure` | (flight, sample) | K, hPa | tracked |
| `eastward_wind`, `northward_wind`, `upward_wind` | (flight, sample) | m s-1 | tracked; at least one of these and temperature |
| `flight_id` (unique), `platform_id`, `start_time` | (flight) | - | yes |
| `platform_name`, `platform_type`, `source_file`; `original_files` | (flight); (file) | - | tracked |

Loaders may add per-flight variables (e.g. IAGOS `departure_airport`,
`temperature_source`; DWD `reference_time`; `ALLsondes` `source_set`). A trajectory
variable is removed only where its own sensor is bad; a bad position removes
all.

## grid_4d (version 1, preliminary)

Dimensions `time`, `x`, `y`, `level`; optional `file`. A field already on a
regular 4-D grid (a model, or observations gridded by their provider), made
by `grid_4d`. x and y are km on a plane tangent to the Earth at a centre
(azimuthal equidistant), x east and y north at the centre; every axis,
time included, is regular to 1 %.

| Variable | Dimensions | Units | Required |
|---|---|---|---|
| `time` | (time) | - | yes |
| `distance_x`, `distance_y` | (x), (y) | km | yes |
| `altitude` | (level) | km | yes (pressure altitude for model fields) |
| `latitude`, `longitude` | (x, y) | degrees | yes |
| `temperature`, `eastward_wind`, `northward_wind`, `upward_wind` | (time, x, y, level) | K, m s-1 | at least one; others tracked |
| `pressure` | (time, x, y, level) | hPa | tracked |

Extra required attribute: `gridding`. `detrend` has no default for it.

## Variables added by `detrend`

For a data variable `<var>` (default `temperature`; `brightness_temperature` for
2-D swaths), float32, same dimensions and units as `<var>`, `origin` "derived":

| Variable | Content |
|---|---|
| `<var>_perturbation`, `<var>_background` | what the chain left; the sum of backgrounds removed (band presets: NaN outside the bands fitted) |
| `<var>_background_modes` | planetary-wave steps (`"ern18"`, `"hindley23"`, `"pwgrid"`) only: the fitted parts of the background, (profile, level, mode); mode names in its `modes` attribute. Uncertainty is not propagated through these steps |
| `<var>_perturbation_flag`, `<var>_background_flag` | input states plus `derived`; `not_computed` where none could be computed; `filled` with `fill_nan` |
| `<var>_perturbation_uncertainty`, `<var>_background_uncertainty` | when the input has `<var>_uncertainty`: propagated through the steps, input errors taken as independent between grid levels (not so for interpolated data: usage.md, "Detrending"); NaN at filled values. Not made for chains whose steps work along different dimensions (`detrending` says why) |
| `<var>_perturbation_step<k>` | with `keep_steps`: after step k |
| `tropopause_kink_altitude` (km), `tropopause_kink_strength` (K km-1) | with the tropopause kink mask; dimensions of `<var>` without `level` |

Attribute `detrending`: the chain as JSON. `detrend` replaces an existing
`brightness_temperature_perturbation` (AIRS 2-D) only with `overwrite=True`.

## Data states

### Whole variables: `availability`

Temperature, pressure and the three wind components are tracked in every
format: each is returned where the data have it, and is otherwise listed in
the attribute `availability` with a reason, not returned as an all-NaN
array. (Pressure is required in profiles, so it is always returned there.)
Other tracked variables follow the same rule.
`gw.curate.data.availability(ds, name)` returns `"present"` or the
reason.

| Reason | Meaning |
|---|---|
| `not_measured` | the instrument cannot provide it (winds from AIRS) |
| `not_in_files` | it exists for this instrument, but not in the files read |
| `not_requested` | not asked for in this call (`source_file` without `file_source`) |
| `not_provided` | the data supply no per-point value (`temperature_uncertainty`) |

### Individual points: `<var>_flag`

Each data variable has a uint16 `<var>_flag` of the same shape (CF
`flag_masks`, `flag_meanings`, linked by `ancillary_variables`). Zero is a
plain, good value; several bits may be set.

| Bit | State | Value | Meaning |
|---|---|---|---|
| 1 | `no_observation` | NaN | nothing measured: outside the swath, above or below a profile's values, padding, gap between segments |
| 2 | `missing` | NaN | gap inside what was measured: a fill value, or NaN between a profile's (flight's) first and last value |
| 4 | `outside_requested_range` | NaN | outside the height, latitude or longitude range asked for |
| 8 | `bad_geolocation` | NaN | latitude or longitude out of range (nadir: also NaN, missing time, implausible scan width) |
| 16 | `outside_physical_range` | NaN | temperature < 100 K (IASI <= 100 K) or > 400 K (limb, time-height, trajectory: not at 100 km and above; a point without an altitude counts as below) |
| 32 | `statistical_outlier` | NaN | the instrument's statistical screen (IASI by default) |
| 64 | `instrument_flag` | NaN | the provider's QC (with `instrument_qc`: MLS, SOFIE, ROMEX, Aeolus; always: USsondes, Rocketsondes, FAAM, IAGOS, with our check of MOZAIC temperatures); rule in the variable's `comment` |
| 128 | `derived` | value | computed, not measured or retrieved (e.g. pressure from height; sampled model data) |
| 256 | `filled` | value | filled from neighbours (`grid_nadir_sounders` `fill_gaps`, IASI default; `grid_limb_sounders`, `grid_trajectories` across native levels with no height; `detrend` `fill_nan`); counts in `comment` |
| 512 | `extrapolated` | value | outside the source data's coverage, set by a gridder |
| 1024 | `a_priori_dominated` | value | provider marks little information (HIRDLS negative precision, MLS precision <= 0) |
| 2048 | `qc_incomplete` | value | a quality field the provider's QC needs is missing (MLS) |
| 4096 | `not_computed` | NaN | input has a value but an analysis step could not compute one (`detrend`) |
| 8192 | `position_estimated` | value | latitude and longitude are the profile's reference point, not its own tangent point (GNSS without a readable refractivity file) |
| 16384 | `incomplete_fit_window` | value | a planetary-wave background (`detrend` "ern18", "hindley23", "pwgrid") whose time window was not all in the data: fitted with the days present |

With `keep_outliers`, bits 8-64 are still set but the values are kept.
`states.no_value_mask(flags)` is true where any NaN state is set;
`state_counts` (attribute) gives counts per variable and state.

### Where a variable comes from: `origin`

Each data variable has `origin`: `measured`, `retrieved`, `derived` (with a
`comment` saying how) or `mixed` (the `derived` state marks the points).

### Uncertainties: `<var>_uncertainty`

Per-point uncertainties, where the files have them, are `<var>_uncertainty`:
1-sigma, in the units of `<var>`, converted by the loader from whatever the
provider gives. Attributes: `comment` (required: what the provider says),
`uncertainty_kind` (`random_1sigma`, `total_1sigma` (random plus systematic,
e.g. HIRDLS) or `unknown` (ALOMAR, Aeolus)) and `uncertainty_source` (the file
field). Provider sentinels (MLS precision <= 0, HIRDLS < 0: mostly a priori)
are NaN. Otherwise `availability` says `not_provided`; modelled noise for
instruments without per-point values (AIRS, GNSS, SABER, sondes) is not put
here. Gridders assume independent errors (squared interpolation weights; a bin
mean has sqrt(sum s^2)/n); `grid_limb_sounders` with "pchip", "spline" or
"makima" gives none. Reserved: a `member` dimension for ensembles of perturbed
inputs (not used yet).

## Required attributes (all formats)

| Attribute | Content |
|---|---|
| `format`, `format_version` | e.g. `"swath"`, `2` |
| `instrument`, `product` | e.g. `"AIRS"`, `"3d"` |
| `characterisation` | `<id>/<version>`; loaders write `<INSTRUMENT>-<PRODUCT>-placeholder/0` |
| `data` | `"raw"`, `"preprocessed"` (files altered before loading; see `preprocessing`), `"planetary-wave-filtered"` or `"sampled"` (with `sampled_from`) |
| `time_range` | ISO times |
| `availability` | see above |
| `source`, `atmosgw_curate_version`, `options` | provenance and the call's options |
| `files_read`, `files_not_found`, `multiple_matches` | see [`instruments.md`](instruments.md) |
| `state_counts` | e.g. `"temperature: outside_physical_range 12, missing 300"` |

Also: `spatial_dims` (swath), `site_name` (time_height). Optional:
`preprocessing`, `source_versions`, `files_without_data`, and instrument
attributes (`saber_files`, `satellite`, `sample_rate`, `aeolus_channel` ...).

### Gridding record

Gridded data carry `gridding` (JSON), written by the gridders:

```json
{"gridder": "grid_limb_sounders", "version": 1,
 "settings": {"height_scale": [18.0, 18.5, ...], ...},
 "native": {"geolocation_sha256": "...", "shape": [5553, 55]}}
```

`settings` holds every setting resolved to its values (the actual height grid,
a swath's cross-track axis and spacings, the gap fill); `native` the hash of
the native latitude, longitude, time and (except 2-D swaths) altitude, and the
shape (`grid_4d`: no hash; `grid_4d` and `grid_trajectories`: no `like=`). `like=` reuses `settings` and refuses data with another hash
([`usage.md`](usage.md)). `detrend` requires `gridding`.

## Wave outputs

`analyse_waves` returns wave records (attribute `format` "wave_record") on the
input's point dimensions: (profile, level), (pair, level), (group, level), (along_track,
cross_track, level), (time, x, y, level), (profile, band), (profile, packet) or
(flight, sample, scale),
with a `wave` dimension when `n_waves` > 1. `wave_parameters` returns a copy
with physical quantities added. `validate` does not check them; `to_netcdf`
saves them unchecked and never packs them; complex variables (the
`trajectory_wavelet` coefficients) are stored as `<name>_real` and `<name>_imag`
and joined again by `load_netcdf`. Every variable, unit and flag bit:
`help(gw.analyse_waves)`, `help(gw.wave_parameters)`; relations:
[theory.md](theory.md).

- **Flags.** The `<var>_flag` states above describe the observations; wave
  records carry one `wave_flag` bit mask describing the analysis (filled or
  missing input, failed tests, noise floor, `frequency_not_upward`,
  `unstable_background` 4096, `band_contains_tropopause` 8192;
  `limb_triplets`: `inconsistent_group` 16384, `ill_conditioned` 32768), not one
  flag per variable. A failed test does not set values to NaN; select with the
  bits yourself. Exceptions: `apply_noise_floor` with `mask`; N, Ep and flux
  where the background N is below 0.005 rad s^-1 (bit 4096); and
  `trajectory_wavelet`, whose quantities are NaN outside analysed segments or
  legs and where an input is missing (e.g. no w: no flux).
- **Amplitudes.** `amplitude_voice`: the S-transform voice (one scale) chosen
  at the point, unboosted; use it to decide whether a wave is present.
  `amplitude_boosted` (`limb_1d`, swaths, `grid_3dp1`, `grid_4dst`; with `boost_factor`):
  that voice rescaled by ndst towards the amplitude of an isolated wave, but
  partly the envelope of everything in the row. `amplitude_hilbert`
  (`limb_1d` with ndst, swaths, `grid_3dp1`, `grid_4dst`): ndst's `HA`, the Hilbert
  envelope of the input after its spectrum is weighted by the largest
  S-transform window over all scales; it is the envelope of all waves (and
  noise) at the point, not of the chosen wave. `amplitude_covarying`
  (`limb_pairs`, `swath_2dp1`, `grid_3dp1`): the square root of the magnitude
  of the cospectrum of two members, the amplitude they share.
  `wave_parameters` uses `amplitude_covarying` for `limb_pairs` and
  `limb_triplets`, else `amplitude_voice`; `amplitude="boosted"` or `"hilbert"` uses those. Energy and
  flux go as amplitude squared.
- **Wavevectors.** `analyse_waves` gives wavenumbers as 1/wavelength (km^-1)
  along the data's own axes (`wavenumber_level`, `wavenumber_along_track`,
  `wavenumber_x` ...), signs as measured. `swath_3d`, `swath_2dp1`,
  `grid_3dp1`, `grid_4dst` and `limb_triplets` give the complete 3-D wavevector;
  `wave_parameters` rotates it to `wavenumber_zonal`, `wavenumber_meridional`
  and flips it to upward propagation (`wavenumber_vertical` <= 0). `limb_pairs` gives only the
  component along the line joining the two profiles (`wavenumber_link`), so
  its `horizontal_wavelength` is an overestimate and its `momentum_flux` a
  lower limit [C-R6]. `limb_triplets` fits its horizontal components
  (`wavenumber_east`, `wavenumber_north`) to the members' phases. `limb_1d`
  gives only the vertical wavenumber,
  `swath_2d` only the horizontal ones.
- **Frequencies.** `frequency` (`grid_3dp1`, `grid_4dst`) is cyclic, 1/period in s^-1,
  ground-based. `intrinsic_frequency`, `coriolis_parameter` and
  `buoyancy_frequency` are angular (rad s^-1); `intrinsic_frequency_ratio`
  (sondes) is omega-hat/|f|.

## Saving

Use and options: [usage.md](usage.md), "Saving". On disk: netCDF-4 with zlib
compression, times as int64 microseconds; `pack=True` stores temperatures at
0.01 K, uncertainties at 0.001 K, positions at 1e-7 degree, altitude and `dx`
at 1e-6 km as int16/int32 (float32 variables only as int16: one whose range
needs int32 is stored unpacked). Missing text values are stored as empty text.
Details: `help(gw.curate.data.netcdf)`.
