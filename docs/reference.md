# Argument reference

One line per argument of each function exported by `import atmosgw as gw`; full details in `help(gw.<name>)`.
Private arguments (leading underscore) are omitted.

## Contents

- **[Load](#load)**: [`load_limb_sounders`](#load_limb_sounders), [`load_nadir_sounders`](#load_nadir_sounders), [`load_time_height`](#load_time_height), [`load_trajectories`](#load_trajectories), [`list_stations`](#list_stations), [`fetch_sondehub`](#fetch_sondehub)
- **[Grid and convert](#grid-and-convert)**: [`grid_limb_sounders`](#grid_limb_sounders), [`grid_nadir_sounders`](#grid_nadir_sounders), [`grid_time_height`](#grid_time_height), [`grid_trajectories`](#grid_trajectories), [`grid_4d`](#grid_4d), [`to_profiles`](#to_profiles), [`select_profiles`](#select_profiles), [`match_gaps`](#match_gaps)
- **[Save](#save)**: [`to_netcdf`](#to_netcdf), [`load_netcdf`](#load_netcdf)
- **[Detrend](#detrend)**: [`detrend`](#detrend-1)
- **[Waves and parameters](#waves-and-parameters)**: [`analyse_waves`](#analyse_waves), [`find_profile_groups`](#find_profile_groups), [`combine_profiles`](#combine_profiles), [`wave_parameters`](#wave_parameters), [`buoyancy_frequency`](#buoyancy_frequency), [`make_noise_floor`](#make_noise_floor), [`apply_noise_floor`](#apply_noise_floor)
- **[Sample models](#sample-models)**: [`sample_model`](#sample_model), [`open_model`](#open_model), [`open_era5`](#open_era5), [`open_jawara`](#open_jawara), [`open_jra3q`](#open_jra3q), [`open_merra2`](#open_merra2), [`from_dataset`](#from_dataset), [`synthetic_field`](#synthetic_field), [`PlaneWave`](#planewave), [`field_on_grid`](#field_on_grid)
- **[Plans and weights](#plans-and-weights)**: [`make_plan`](#make_plan), [`check_plan`](#check_plan), [`save_plan`](#save_plan), [`load_plan`](#load_plan), [`build_weights`](#build_weights), [`apply_weights`](#apply_weights), [`save_weights`](#save_weights), [`load_weights`](#load_weights), [`mask_from_field`](#mask_from_field), [`choose_fine_grid`](#choose_fine_grid), [`read_characterisation`](#read_characterisation), [`find_characterisation`](#find_characterisation)

---

# Load

### `load_limb_sounders`

| Argument | Default | Meaning |
|---|---|---|
| `time_range` | required | One time (that whole day) or (start, end): datetime64, ISO string or datetime; numbers refused. |
| `instrument` | required | "ACE", "GNSS", "HIRDLS", "MIPAS", "MLS", "SABER", "SOFIE", "ALOMAR", "LIMS", "ROMEX", "Aeolus", "Sampler" or "Misc". |
| `keep_outliers` | `False` | Keep values that would be removed (states still set). |
| `height_range` | `None` | (min, max) km; points outside are NaN, empty levels dropped; None keeps all levels. |
| `lat_range` | `(-90, 90)` | (min, max) degrees; keep profiles with a level inside the box. |
| `lon_range` | `(-180, 180)` | (west, east) degrees, eastwards from the first; any convention, may cross the dateline. |
| `time_handling` | `'fuzzy'` | "fuzzy" (one time = whole day), "generous" (whole days) or "strict" (exact times). |
| `verbose` | `False` | Print progress. |
| `additional_vars` | `()` | Extra variables to load, by their names in the files. |
| `date_warning` | `True` | Warn about dates with no data, missing or empty files, or no profiles in range. |
| `ignore_non_modal` | `False` | Pass through `additional_vars` not per point, profile or level, unprocessed. |
| `file_source` | `False` | Also return `source_profile`, `source_file` and `original_files`. |
| `misc_path` | `None` | Misc only: folder of the files (MAT or netCDF, by extension). |
| `misc_identifier` | `''` | Misc only: text in the file names before the date. |
| `file_path` | `None` | Read files from this folder instead of the data root. |
| `sample_path` | `None` | Sampler only: folder of netCDF day files of model output in an instrument's layout (e.g. SWANS). |
| `instrument_qc` | `True` | Apply provider screening (MLS, SOFIE, ROMEX, Aeolus); failures flagged `instrument_flag`. |
| `aeolus_channel` | `'rayleigh'` | Aeolus only: "rayleigh" (Rayleigh-clear) or "mie" (Mie-cloudy). |
| `saber_files` | `'monthly'` | SABER only: "monthly" or "orbit" (per-orbit Level 2A files). |
| `line_of_sight` | `False` | Load what `sample_model` needs for the line of sight (HIRDLS, MLS, GNSS, SABER). |
| `sampled_from` | `None` | Name of the model the data were sampled from (marks data "sampled"). |
| `mls_height` | `None` | MLS only: level heights from "gph" (default), "hydrostatic" or "pressure". |

---

### `load_nadir_sounders`

| Argument | Default | Meaning |
|---|---|---|
| `time_range` | required | One time or two, as `load_limb_sounders`; granules selected by mean time; None if `granules` given. |
| `instrument` | required | "AIRS", "IASI" or "CrIS". |
| `product` | `'3d'` | "3d" retrieval or "2d" brightness temperature (AIRS; CrIS "2d" only). |
| `time_handling` | `'fuzzy'` | "fuzzy", "generous" or "strict", as `load_limb_sounders`. |
| `granules` | `None` | List of (date, number): load exactly these granules. |
| `lat_range` | `(-90, 90)` | (min, max) degrees; keep rows with any pixel in the box. |
| `lon_range` | `(-180, 180)` | (west, east) degrees, eastwards from the first; keep rows with any pixel inside. |
| `height_range` | `None` | (min, max) km of 3-D levels kept; None: instrument's trusted range (AIRS, IASI 20-60 km). |
| `keep_outliers` | `False` | Keep values whose state marks them bad. |
| `screen` | `None` | Outlier screen: None (instrument default), a name, (name, settings), a function or "none". |
| `channels` | `None` | 2-D channel groups, e.g. "4mu", "8mu", "15mu_low", "15mu_high" (CrIS also "10mu"); None: all. |
| `satellite` | `None` | CrIS: "SNPP" (default) or "NOAA-20" ("J1"). |
| `day_night` | `False` | Add `day_retrieval` (solar zenith angle < 96 degrees). |
| `additional_vars` | `()` | Extra 3-D file variables on native pixels (`<name>_dim2`); 2-D products: TypeError. |
| `file_source` | `False` | Add `source_file`, `source_row` and `original_files`. |
| `file_path` | `None` | Read files from this folder instead of the data root. |
| `sampled_from` | `None` | Name of the model the files were sampled from (marks data "sampled"). |
| `date_warning` | `True` | Warn about missing dates, files or data. |
| `verbose` | `False` | Print progress. |

---

### `load_time_height`

| Argument | Default | Meaning |
|---|---|---|
| `time_range` | required | One time (that day) or two: datetime64, ISO string or datetime; numbers refused. |
| `instrument` | required | "ALOMAR". |
| `time_handling` | `'fuzzy'` | "fuzzy", "generous" or "strict", applied to each row's own time. |
| `height_range` | `(0, inf)` | (min, max) km; levels outside are dropped. |
| `keep_outliers` | `False` | Keep values outside the physical range (100-400 K below 100 km). |
| `additional_vars` | `()` | Extra file variables (ALOMAR: `T2_lidar`, `T2_lidar_unc`, `T_ecmwf`), passed through as read. |
| `file_source` | `False` | Add `source_profile`, `source_file` and `original_files`. |
| `file_path` | `None` | Read files from this folder instead of the data root. |
| `verbose` | `False` | Print progress. |
| `date_warning` | `True` | Warn about missing dates, files or data. |

---

### `load_trajectories`

| Argument | Default | Meaning |
|---|---|---|
| `time_range` | required | One time (that day) or (start, end), as `load_limb_sounders`; flights selected by start time (Loon: cut to the time range). |
| `instrument` | required | "ALLsondes" (every sonde set but SondeHub and Rocketsondes, each launch once), "DWDsondes", "UKMOsondes", "USsondes", "GLOBALsondes", "BASsondes", "NYAsondes", "TEAMXsondes", "STRATNAVsondes", "Rocketsondes" (historical rockets, not in ALLsondes), "SondeHub" (fetched with `fetch_sondehub`; not in ALLsondes), "IAGOS", "FAAM" or "Loon". |
| `lat_range` | `(-90, 90)` | (min, max) degrees; keep sondes launched, or aircraft flights with any sample, in the box. |
| `lon_range` | `(-180, 180)` | (west, east) degrees, eastwards from the first; any convention, may cross the dateline. |
| `stations` | `None` | Sondes only (not NYAsondes, TEAMXsondes or STRATNAVsondes, one station each): station id(s) or name(s), e.g. 1757, "01757", "Greifswald", "camborne", "KREV"; rocketsondes by number or README name, e.g. 72402, "Wallops Island"; SondeHub launch-site ids only; None: all. |
| `sample_rate` | `'1hz'` | FAAM only: "1hz" (mean of each second's unflagged 32 Hz samples) or "full". |
| `time_handling` | `'fuzzy'` | "fuzzy", "strict" or "generous", as `load_limb_sounders`. |
| `keep_outliers` | `False` | Keep values removed as bad (states still set; `bad_geolocation` positions stay NaN). |
| `additional_vars` | `()` | Extra per-sample file variables, as read (e.g. DWD `AE_RF`, UKMO and US `RH`, IAGOS `O3_P1`); not ALLsondes. |
| `file_source` | `False` | Also return `source_file` and `original_files`. |
| `file_path` | `None` | Folder to read from (default: the data root). |
| `verbose` | `False` | Print progress. |
| `date_warning` | `True` | Warn about missing dates, files or data. |

---

### `list_stations`

| Argument | Default | Meaning |
|---|---|---|
| `instrument` | `'DWDsondes'` | "DWDsondes", "UKMOsondes", "USsondes", "GLOBALsondes" or "BASsondes". |
| `file_path` | `None` | Folder to list instead of the data folder. |

---

### `fetch_sondehub`

Downloads SondeHub flights (public archive, HTTPS) for `load_trajectories(..., "SondeHub")`; returns the files written.

| Argument | Default | Meaning |
|---|---|---|
| `time_range` | required | One day or (start, end); flights by their first received frame. |
| `stations` | `None` | SondeHub launch-site id(s), e.g. 3808 or "03808"; None: any. |
| `lat_range` | `(-90, 90)` | (min, max) degrees of the first received position. |
| `lon_range` | `(-180, 180)` | (west, east) degrees, as `load_trajectories`. |
| `file_path` | `None` | Folder to save to (default: the SondeHub data folder, created if missing). |
| `overwrite` | `False` | Download flights already saved again. |
| `verbose` | `False` | Print progress. |

[Back to contents](#contents)

---

# Grid and convert

### `grid_limb_sounders`

| Argument | Default | Meaning |
|---|---|---|
| `ds` | required | Native profile Dataset (`load_limb_sounders`, or a model sampled there). |
| `height_scale` | `None` | Heights (km) to interpolate to; None: 18 to 60 km in 0.5 km steps. |
| `height_range` | `None` | (min, max) km clipping `height_scale`; None: (0, inf). |
| `interp_type` | `None` | "linear" (default), "pchip", "spline" or "makima" (`matlab_compat.interp1` method). |
| `extrapolate` | `None` | Extrapolate beyond each profile's heights; None: False. |
| `dx` | `None` | Also return `dx`, km from the previous profile at each level; None: False. |
| `like` | `None` | Dataset: grid exactly as `like` was; no other option allowed. |

---

### `grid_nadir_sounders`

| Argument | Default | Meaning |
|---|---|---|
| `ds` | required | Native swath (`load_nadir_sounders`, or a model sampled there). |
| `n_cross` | `None` | Cross-track points, edge to edge over `cross_width_km`; None: 90. |
| `n_along` | `None` | Along-track points per granule; None: 135, but AIRS with a fixed `cross_width_km` "native": one row per native scan, not interpolated, at its own `distance_along` (irregular by about 1 %; `grid_spacing_km` gives the mean; a step 5 % off its neighbours' starts a new segment); "native" may be given for IASI. |
| `dx_cross` | `None` | Cross-track spacing (km), axis centred, whole steps within `cross_width_km`. |
| `dx_along` | `None` | Along-track spacing (km); alternative to `n_along`. |
| `interp_type` | `None` | Horizontal interpolation: "linear" (default) or "nearest". |
| `extrapolate` | `None` | Extrapolate horizontally (vertical never); None: False. |
| `height_scale` | `None` | 3-D only: heights (km); None: 3 km steps from the lowest native level. |
| `height_range` | `None` | (min, max) km clipping `height_scale`; None: (0, inf). |
| `fill_gaps` | `None` | Along-track NaN filling: "linear", "nearest" or "none"; None: "linear" for IASI, else "none". |
| `fill_max_scans` | `None` | Longest run of missing rows to fill; None: 5; `np.inf`: no limit. |
| `dx` | `None` | Also return great-circle distance (km) from the previous along-track row; None: False. |
| `dy` | `None` | Also return great-circle distance (km) from the previous cross-track point; None: False. |
| `like` | `None` | Dataset: grid exactly as `like` was (including cross-track axis); no other option allowed. |
| `cross_width_km` | `None` | Total cross-track axis width (km), the same whatever is loaded; any two of it, `n_cross`, `dx_cross` fix the axis; None: the instrument's (narrowest real scan: AIRS 1755, IASI 2085; CrIS "data"); "data": over the median loaded scan. |
| `cross_centre_km` | `None` | Axis centre (km) from the scan's middle pixel, positive towards its last pixel (CrIS: right of track); None: the instrument's (AIRS 5.6, IASI 15.8, CrIS 0); not allowed with "data". |

---

### `grid_time_height`

| Argument | Default | Meaning |
|---|---|---|
| `ds` | required | Native time_height Dataset (`load_time_height`). |
| `time_step` | `None` | Axis step and bin width (s or timedelta64); None: median step between acquisitions. |
| `height_scale` | `None` | Heights (km) to interpolate to; None: native heights (must lie on a regular lattice). |
| `height_range` | `None` | (min, max) km clipping the heights; None: no clipping. |
| `like` | `None` | Dataset: grid exactly as `like` was; no other option allowed. |

---

### `grid_trajectories`

Grids radiosonde ascents onto regular heights and returns profiles (one per flight). Radiosondes only: aircraft and balloons go as loaded to `analyse_waves` with `"trajectory_wavelet"`, which does its own gridding.

| Argument | Default | Meaning |
|---|---|---|
| `ds` | required | Native radiosonde trajectory Dataset (`load_trajectories`). |
| `dz_km` | `0.05` | Level spacing, km. |
| `height_range` | `None` | (low, high) km of levels; None: span of the ascents. |

---

### `grid_4d`

| Argument | Default | Meaning |
|---|---|---|
| `source` | required | A model field (`open_era5`, `from_dataset`, ...), a dict of them by variable name, or an `xarray.Dataset` already on a regular km grid (x, y with `units` "m" are converted; other units refused). |
| `centre` | `None` | (latitude, longitude) of x = y = 0, the tangent point; required unless the Dataset has `latitude`/`longitude` on (x, y). |
| `x_km` | `None` | Fields: grid nodes east of the centre on the tangent plane (km). |
| `y_km` | `None` | Fields: grid nodes north of the centre (km). |
| `altitude_km` | `None` | Fields: pressure altitudes (km); evaluated at `height_to_pressure`. |
| `times` | `None` | Fields: time steps to keep (each one of the field's); None: all. |
| `variables` | `None` | Dataset: {format name: name in the Dataset}; None: the format names present. |
| `dims` | `None` | Dataset: names of its (time, x, y, level) dimensions; None: those. |
| `instrument` | `'unknown'` | Recorded in the attributes. |
| `product` | `'4d'` | Recorded in the attributes. |
| `data` | `'raw'` | Recorded in the attributes. |

---

### `to_profiles`

| Argument | Default | Meaning |
|---|---|---|
| `ds` | required | Gridded 3-D swath or time_height series (radiosondes: `grid_trajectories`). |

---

### `select_profiles`

The profiles of a "profile" Dataset (loaded, gridded or detrended) that pass every selection given, in their original order; e.g. to cut the padding days of a planetary-wave fit after `detrend`. `state_counts` is recounted; `profile_selection` records the selection.

| Argument | Default | Meaning |
|---|---|---|
| `ds` | required | A "profile" Dataset. |
| `time_range` | `None` | One or two times, read as `load_limb_sounders` reads its time_range (one date: that whole day; an end at midnight: that whole day too, so ("2007-01-01", "2007-01-31") is all of January). A profile is kept if its mean time over its levels is in the range; profiles with no time are dropped. |
| `profiles` | `None` | 1-based profile positions, or a True/False mask with one value per profile. |

---

### `match_gaps`

Two Datasets on the same grid (observations, and a model gridded with `like=`) with the same gaps: a point with no value in either is NaN in both, flagged `missing` unless it already had a "no value" state. Use after gridding and before `detrend`. Returns the two new Datasets in the order given; `state_counts` is recounted; `gap_matching` records how many values each lost.

| Argument | Default | Meaning |
|---|---|---|
| `obs_g` | required | Gridded Dataset. |
| `model_g` | required | Dataset on the same grid (equal `gridding` record), e.g. gridded with `like=obs_g`. |

[Back to contents](#contents)

---

# Save

### `to_netcdf`

| Argument | Default | Meaning |
|---|---|---|
| `ds` | required | Valid Dataset ("profile", "swath", "time_height", "trajectory" or "grid_4d"; checked before writing), or `analyse_waves` / `wave_parameters` output (not checked, never packed). |
| `path` | required | Output file (str or Path); its folder must exist. |
| `pack` | `False` | Lossy CF packing to int16/int32 (e.g. 0.01 K; float32 only int16, else unpacked); for archives, not exact reproduction. |
| `clobber` | `False` | Replace an existing file; otherwise FileExistsError. |
| `drop` | `None` | A name or list of names: variables left out of the file (names not present are ignored); the rest must still be valid. |

---

### `load_netcdf`

| Argument | Default | Meaning |
|---|---|---|
| `path` | required | netCDF file written by `to_netcdf`; must hold a valid Dataset (wave records are not checked). |

[Back to contents](#contents)

---

# Detrend

### `detrend`

| Argument | Default | Meaning |
|---|---|---|
| `ds` | required | Gridded Dataset (from a gridder or `to_profiles`). |
| `preset` | `None` | "savgol", "polynomial", "smooth"/"boxcar"/"gaussian", "wang05", "allen95", "zink01" (Butterworth band-pass), "ern18", "hindley23", "pwgrid" (planetary-wave backgrounds, limb profiles) or "none" (data already detrended); None chooses by the data (profiles: "savgol"). |
| `var` | `None` | Variable to detrend; None: `temperature` (`brightness_temperature` for 2-D swaths). |
| `steps` | `None` | Chain of presets instead of `preset`: names or (name, options) pairs. |
| `skip_nan` | `False` | Fit with the values present (at least `min_points`); False: any NaN in a frame, row or band gives NaN. |
| `mask_tropopause_kink` | `None` | Sliding highpass fits along level ("savgol") only: None masks at `tropopause_kink_km`; True also finds kinks; False never masks. |
| `tropopause_kink_km` | `None` | Heights (km) of tropopause kinks to mask: one, or one per profile. |
| `mask_half_width_km` | `2.0` | Half-width (km) of the masked region around each kink. |
| `tropopause_kink_options` | `None` | Dict of options for `find_tropopause_kink`. |
| `overwrite` | `False` | Replace an existing `<var>_perturbation`/`_background`; otherwise an error. |
| `keep_steps` | `False` | Also return `<var>_perturbation_step<k>` after each step k (1-based). |
| `fill_nan` | `None` | Fill interior NaN in the outputs: None, "linear" (in index) or "zero" (perturbation 0). |
| `fill_dim` | `None` | Dimension to fill along; None: `level` (profile, time_height) or `along_track` (swath). |
| `fill_max_points` | `None` | Leave runs longer than this many NaN unfilled; None: no limit. |
| `fill_ends` | `False` | With `fill_nan`: also set the perturbation to 0 beyond each row's first and last value. |
| `verbose` | `False` | Print progress and timings. |
| `check_units` | `True` | Refuse `altitude` above 1000 (metres for km); False skips (e.g. another planet). |
| `**params` | — | Override the preset: `filter` ("highpass"/"lowpass"), `order`, `dim`, `window` ("all", sliding length, km bands, or dict by dimension), `kernel` ("box"/"gaussian"), `sigma` (Gaussian sd as a fraction of the half-width, 0.65), `min_points`; "ern18", "hindley23", "pwgrid": the method's options (`docs/usage.md`) and `outlier_removal`, `fit_days`, `save_fit`, `fit` (environment variables: `ATMOSGW_FIT_WORKERS`, threads for "ern18" latitudes, default 1, same results; `ATMOSGW_FIT_THREADS`, BLAS threads, default 1); "zink01": `order`, `wavelengths_km`, `bottom_km`, `min_levels` (40, UNVERIFIED: fewer levels above `bottom_km` are not filtered; `analyse_waves` "zink01" always needs 40). |

[Back to contents](#contents)

---

# Waves and parameters

### `analyse_waves`

| Argument | Default | Meaning |
|---|---|---|
| `ds` | required | Output of `detrend` with `<var>_perturbation` (NaN-free: use `fill_nan="zero", fill_ends=True`). |
| `preset` | required | "limb_1d", "limb_pairs", "limb_triplets" (groups of 3+ nearby profiles, one or several instruments), "swath_3d", "swath_2dp1", "swath_2d", "grid_3dp1" and "grid_4dst" (a `grid_4d` Dataset; preliminary), "sonde_bands" (band-detrended radiosondes), "zink01" (wavelet packets in radiosondes) or "trajectory_wavelet" (balloons and aircraft, a trajectory Dataset as loaded; options in `help(gw.curate.analysis.trajectory_wavelet)`). |
| `var` | `None` | Detrended variable; None: "temperature". |
| `engine` | `'ndst'` | "ndst" or "juwavelet" (optional package; "limb_1d" and "limb_pairs" only). |
| `matlab_compat` | `False` | MATLAB-compatible behaviour; False uses the clean option set. |
| `verbose` | `False` | Print progress (about every 10 %, elapsed seconds). |
| `check_units` | `True` | Refuse `altitude` above 1000 (metres for km); False skips (e.g. another planet). |
| `**options` | — | Override single options of the preset, e.g. `c`, `pad`, `scales`, `n_waves`, `taper`; "swath_2dp1" and "grid_3dp1": `link_weight_min` (0.2: linked steps averaged where their Gaussian weight exceeds it); "swath_2dp1": `link` ("level"; "along_track" or "cross_track": that dimension linked by adjacent-step cospectra, the other two transformed, e.g. across parallel limb planes; with only 3-6 linked steps the linked wavenumber's sign, and so the direction, is unreliable); "grid_3dp1": `c` (0.25; one value or four: x, y, level, time), `n_scales` (1000), `min_wavelength_km`/`max_wavelength_km` (x, y, level), `link` ("time"; "level", "x" or "y": that dimension is linked by adjacent-step cospectra instead, the other three transformed; pick the worst-sampled one; the period then comes from the transformed time axis, at its frequency-bin resolution), `boost` (True: adds `amplitude_boosted` and `boost_factor`, as the swath presets); "grid_4dst": `c`, `n_scales`, `min_wavelength_km`/`max_wavelength_km` and `boost` as "grid_3dp1", and `refine` (True: each wavenumber and the frequency from the local phase change of the chosen voice, not quantised to Fourier bins; False: the bin values; `matlab_compat=True`: plain ndst guided mode, no zero scales, no refinement); swath presets, "grid_3dp1" and "grid_4dst": `zero_horizontal_wavenumbers` (True; False: zero horizontal scales dropped, as MATLAB and ndst's default, which loses waves along a grid or swath axis); "swath_3d", "swath_2d": `n_batches` (groups of scales run at the same time, speed only; None: automatic); engine "juwavelet": `dj` (wavelength step, octaves); "limb_triplets": the options of `find_profile_groups` (below) or `groups` (your own (group, member) array of 1-based profile positions; groups passed as `find_profile_groups` returned them keep the options that selected them, a plain array gets the defaults unless you give them), `wave_match` ("cospectrum": one scale for all members from their summed cospectra; "per_profile": each member's own strongest scale, flagged where their wavelengths differ by more than `max_wavelength_difference_km`, 2), `max_residual_deg` (groups of 4+: flag a larger phase misfit; None), `phase_error_deg` (24: per-pair phase error, for the wavenumber uncertainties only; validation.md), `mixed_phase_error_deg` (8: added in quadrature for mixed-instrument groups; validation.md), and the `limb_pairs` options; "zink01": `power_threshold`, `boundary_fraction`, `wavelengths_km`. |

---

### `find_profile_groups`

Groups of nearby profiles for "limb_triplets" (positions at `reference_height_km`; the analysis rechecks every level). Returns `profile_index` on (group, member), 1-based.

| Argument | Default | Meaning |
|---|---|---|
| `ds` | required | A profile Dataset; "anchor" also needs `instrument` on `profile` (`combine_profiles`). |
| `select` | `'cluster'` | "cluster": any `group_size` profiles all within the limits ([Faber et al. 2013](https://doi.org/10.5194/amt-6-3169-2013), [Schmidt et al. 2016](https://doi.org/10.1002/2015JD024135)). "anchor": each profile not of `track_instrument` with the nearest track profile and its neighbours before and after ([Alexander 2015](https://doi.org/10.1002/2015GL065234)): two triplets, or one group of 4. |
| `max_distance_km` | `None` | Largest member separation; None: 250 (cluster) or 300 (anchor). |
| `max_time_s` | `None` | Largest member time difference; None: 900 (cluster) or 1200 (anchor). |
| `min_separation_km` | `None` | Smallest member separation: a number, a function of latitude, or "schmidt16" (70 + 30 cos(2 lat) km). None: "schmidt16" (cluster) or 0 (anchor). |
| `min_angle_deg` | `20.0` | Smallest interior angle (groups of 4+: of their best triangle). UNVERIFIED choice. |
| `reference_height_km` | `30.0` | Height of the positions used to select. |
| `reuse` | `None` | False: each profile in one group at most, best-conditioned first. None: False (cluster) or True (anchor). |
| `group_size` | `3` | Members per group (anchor: 3 or 4). Groups of 4+ give a least-squares fit with a `fit_residual`. |
| `track_instrument` | `None` | anchor: the fixed-track instrument; None: the only one that is not GNSS. |

---

### `combine_profiles`

Several profile Datasets, each loaded, gridded (same `height_scale`) and detrended on its own, as one for "limb_triplets". Adds `instrument` on `profile`; keeps the variables all share (`dropped_variables` lists the rest); the perturbation's `detrending` becomes a JSON object by instrument. Attributes are kept only where every input has the same; each input's own are in `instrument_attributes` (JSON by instrument), on the Dataset and on any variable whose attributes differ (`origin` then "mixed"). With `file_source=True` in every input, `original_files` lists all their files and `source_file` points into it.

| Argument | Default | Meaning |
|---|---|---|
| `datasets` | required | List of detrended profile Datasets. |

---

### `wave_parameters`

| Argument | Default | Meaning |
|---|---|---|
| `records` | required | Output of `analyse_waves`; each quantity is computed where its inputs are present. |
| `background` | `None` | The detrended Dataset given to `analyse_waves` (background temperature, pressure; band records also the wind backgrounds). |
| `var` | `'temperature'` | Detrended variable whose `<var>_background` is used. |
| `amplitude` | `'voice'` | "voice" (`amplitude_covarying`/`amplitude_voice`), "boosted" (`amplitude_boosted`) or "hilbert" (`amplitude_hilbert`, ndst's HA: the envelope of all waves at the point, not of the chosen one); "limb_triplets" records also "amplitude_covarying_max" (largest member-pair covariance, as [Alexander 2015](https://doi.org/10.1002/2015GL065234)) or "amplitude_voice_max" (largest member, as [Schmidt et al. 2016](https://doi.org/10.1002/2015JD024135)). |
| `matlab_compat` | `False` | MATLAB-compatible behaviour. Does not change `amplitude`: for the Ep of MATLAB `gwanalyse_limb` Analysis 1 (one peak) also set `amplitude="boosted"` ([matlab_differences.md](matlab_differences.md), Q30). |
| `buoyancy_frequency` | `None` | N (rad s^-1). None: `"background"` (from `<var>_background`, theory C-R14; a background not in K, e.g. airglow, gives NaN N with a warning), or 0.02 with `matlab_compat=True`. A number or array overrides it (a fixed number warns for band records). |
| `gravity` | `None` | Gravitational acceleration (m s^-2); None: 9.81. |
| `background_temperature` | `None` | Background temperature (K; never the raw or perturbation temperature); None: `<var>_background` of `background`. |
| `pressure` | `None` | Pressure (hPa); None: `background.pressure`, else from altitude. |
| `density` | `None` | Density (kg m^-3); None: ideal gas from temperature and pressure. |
| `shear_correction` | `False` | Hodograph records: correct omega-hat/f for `shear_term` as [Hines (1989)](https://doi.org/10.1175/1520-0469(1989)046%3C0476:TMWOAA%3E2.0.CO;2) eq. 9 (theory C-R11). |
| `max_frequency_ratio` | `10.0` | Hodograph records: omega-hat/f above this sets wave_flag bit 256; values kept. |
| `check_units` | `True` | Refuse values clearly in a wrong unit for Earth (N median below 0.005 or any value above 0.1 rad s-1, g outside 9-10 m s-2, background temperature 100-500 K, p 1e-6-1100 hPa, density 0-2 kg m-3); False skips (e.g. another planet). |
| `buoyancy_window_km` | `5.0` | N^2 from the background averaged over this height (point and pair records; at least 3 levels); 0: none. |
| `temperature_gradient` | `None` | "trajectory_wavelet" balloons only, required: dT/dz at the balloon (K/km; number or (flight, sample) DataArray, e.g. from `parameters.trajectory.colocated_profiles` with GNSS RO), for the isentrope factor (theory C-R18). |
| `n_bands` | `3` | "trajectory_wavelet": flux sub-bands, equal steps in log(scale) ([Green et al. (2024)](https://doi.org/10.1029/2023JD039927) Sect. 6). |
| `pseudo_momentum` | `False` | "trajectory_wavelet" balloons: multiply by (1 - f^2/omega^2). |

---

### `buoyancy_frequency`

N (rad s^-1) from temperature profiles (theory C-R14), e.g. a reanalysis sampled to the data, for `wave_parameters(buoyancy_frequency=)`. NaN where N < 0.005 rad s^-1.

| Argument | Default | Meaning |
|---|---|---|
| `temperature` | required | DataArray (K) with dimension `dim`. |
| `altitude` | required | Heights (km), broadcastable; geometric unless `pressure` is given. |
| `pressure` | `None` | Pressure (hPa): the pressure form (no geometric height needed; right for pressure-altitude grids). None: the height form. |
| `dim` | `'level'` | Vertical dimension. |
| `window_km` | `5.0` | N^2 averaged over this height (at least 3 levels) before the square root; 0: none. |
| `gravity` | `9.81` | m s^-2. |

---

### `make_noise_floor`

| Argument | Default | Meaning |
|---|---|---|
| `records` | required | Gridded, detrended limb Dataset, as `analyse_waves` takes. |
| `var` | `None` | Detrended variable; None: `temperature`. |
| `layout` | `'sliding'` | "sliding" (overlapping lat/lon/day windows) or "paper" (fixed 10 x 60 degree boxes, months). |
| `lat_centres` | `None` | Latitude window centres (degrees); None: every 5 degrees, -87.5 to 87.5. |
| `lon_centres` | `None` | Longitude window centres (degrees); None: every 30 degrees, -180 to 150. |
| `day_centres` | `None` | Day-of-year window centres (datetime64 with `per_year`); None: every 15 days. |
| `lat_half_width` | `5.0` | Latitude window half-width (degrees). |
| `lon_half_width` | `30.0` | Longitude window half-width (degrees); 180 gives a zonal band. |
| `day_half_width` | `15.5` | Day window half-width (days). |
| `per_year` | `False` | Day axis in absolute time rather than seasons pooled over years. |
| `keys` | `None` | Per-profile categorical variables; each adds a dimension, pairs formed within one value. |
| `partners` | `10` | Random partners per profile ("sliding" layout). |
| `min_separation_hours` | `24.0` | Minimum time (hours) between the two profiles of a pair. |
| `paper_pairs` | `2500` | "paper" layout: maximum disjoint pairs per box. |
| `min_tail` | `10` | Minimum samples above a percentile for it to be reported (else NaN). |
| `bootstrap` | `20` | Cluster-bootstrap replicates for `noise_amplitude_se`; 0 omits it. |
| `seed` | `0` | Seed of `numpy.random.default_rng`. |
| `normalise` | `False` | Divide each profile's spectrum by its standard deviation (dimensionless floor). |
| `noise_std` | `None` | Replace the records by white Gaussian noise of this standard deviation; not with `normalise`. |
| `verbose` | `False` | Print progress. |
| `**wave_options` | — | `analyse_waves` ("limb_pairs") options; the floor is valid only for these. |

---

### `apply_noise_floor`

| Argument | Default | Meaning |
|---|---|---|
| `waves` | required | "limb_pairs" output of `analyse_waves` or `wave_parameters`. |
| `floor` | required | Output of `make_noise_floor`; spectrum and peak options must match `waves`. |
| `null` | `'values'` | Null distribution to use: "values" or "peaks". |
| `floor_percentile` | `99.0` | Percentile (%) of the reported `noise_floor`; also sets the below-floor flag (bit 64) unless `mask` is a percentile. |
| `mask` | `None` | None/False: flag only; True: set wave quantities below `floor_percentile` to NaN; a percentile: below that percentile instead, which then also sets bit 64 (so it can differ from `noise_floor`). |
| `records` | `None` | Dataset given to `analyse_waves`; needed with `keys` or a normalised floor. |
| `method` | `None` | Table interpolation in day, latitude, longitude: "linear" or "nearest"; None by layout. "sliding": a point farther than the half-width from both neighbouring centres (a gap between given centres) has no floor (`no_noise_floor`). |

[Back to contents](#contents)

---

# Sample models

### `sample_model`

| Argument | Default | Meaning |
|---|---|---|
| `obs` | required | Limb profiles (native or gridded), native nadir swaths, or a plan. |
| `model` | required | A `Field` (`GriddedField`, `synthetic_field`) or a Dataset with position, pressure, time, temperature. |
| `characterisation` | required | Characterisation: mapping, path or name (None allowed with a plan). |
| `method` | `'auto'` | "direct", "factored", "column", "table" or "auto". |
| `fine_grid` | `None` | Blob node counts (along, across, vertical); None/"auto": chosen by `choose_fine_grid`. |
| `extent_sigma` | `None` | Blob cut at this many sigma; None: the characterisation's, else 4. |
| `time` | `'nearest'` | Model time interpolation: "nearest" or "linear". |
| `instrument` | `None` | Instrument to imitate; None: the characterisation's. |
| `matlab_compat` | `False` | MATLAB-compatible behaviour (GriddedField only; ignores method, fine_grid, extent_sigma, time). |
| `fine_spacing` | `None` | With `matlab_compat`: (km along, km across, pressure decades) or a preset key. |
| `blob_scale` | `3.0` | With `matlab_compat`: MATLAB BlobScale. |
| `min_signal` | `0.97` | With `matlab_compat`: MATLAB MinSignal. |
| `memory_budget` | 1 GiB | Working-memory limit (bytes). |
| `batch_points` | `None` | Starting batch size (nodes or stencil entries). |
| `fine_grid_tolerance` | `(0.01, 0.1)` | (rms, largest) error target in K for the automatic `fine_grid`. |

---

### `open_model`

| Argument | Default | Meaning |
|---|---|---|
| `name` | required | "era5", "jawara", "jra3q" or "merra2". |
| `time_range` | required | (first, last) datetime64, one time, or a Dataset with `time`. |
| `path` | `None` | Model data folder; None: configured dataset folder or data root. |
| `**options` | — | Keyword options of the chosen `open_*` reader. |

---

### `open_era5`

| Argument | Default | Meaning |
|---|---|---|
| `time_range` | required | As `open_model`. |
| `path` | `None` | ERA5 data folder; None as `open_model`. |
| `matlab_compat` | `False` | MATLAB-compatible behaviour: one fixed pressure axis instead of each column's `lnsp`. |
| `variable` | `'t'` | Variable to read: "t" or another on the same grid ("u", "v"). |
| `min_pressure` | `None` | Keep levels at or above this pressure (hPa); needs `matlab_compat=True`, else ValueError. |
| `max_pressure` | `None` | Keep levels at or below this pressure (hPa); needs `matlab_compat=True`, else ValueError. |

---

### `open_jawara`

| Argument | Default | Meaning |
|---|---|---|
| `time_range` | required | As `open_model`. |
| `path` | `None` | JAWARA data folder; None as `open_model`. |
| `matlab_compat` | `False` | MATLAB-compatible behaviour: also drop both end levels. |

---

### `open_jra3q`

| Argument | Default | Meaning |
|---|---|---|
| `time_range` | required | As `open_model`. |
| `path` | `None` | JRA-3Q data folder; None as `open_model`. |
| `matlab_compat` | `False` | MATLAB-compatible behaviour: also drop both end levels. |

---

### `open_merra2`

| Argument | Default | Meaning |
|---|---|---|
| `time_range` | required | As `open_model`. |
| `path` | `None` | MERRA-2 data folder; None as `open_model`. |

---

### `from_dataset`

| Argument | Default | Meaning |
|---|---|---|
| `ds` | required | Regular gridded `xarray.Dataset`. |
| `variable` | `'temperature'` | Variable to sample, with dimensions (time,) level, latitude, longitude. |
| `vertical` | `None` | None: `level` is fixed pressure (hPa); else `HybridLevels(...)` or `StoredPressure(...)`. |
| `description` | `None` | Text describing the field. |
| `time` | `'time'` | Name of the time dimension (may be absent). |
| `level` | `'pressure'` | Name of the vertical dimension. |
| `longitude` | `'longitude'` | Name of the longitude dimension (ascending, regular). |
| `latitude` | `'latitude'` | Name of the latitude dimension. |

---

### `synthetic_field`

| Argument | Default | Meaning |
|---|---|---|
| `waves` | required | Sequence of `PlaneWave` objects. |
| `background` | `None` | Background temperature: constant (K) or callable of altitude (km); None: 0. |
| `description` | `None` | Text describing the field. |

---

### `PlaneWave`

| Argument | Default | Meaning |
|---|---|---|
| `amplitude` | required | Amplitude (K). |
| `kx` | required | Eastward wavenumber (rad/km). |
| `ky` | required | Northward wavenumber (rad/km). |
| `m` | required | Vertical wavenumber (rad/km). |
| `phase` | required | Phase at the reference point (rad). |
| `lat0` | required | Reference latitude (degrees). |
| `lon0` | required | Reference longitude (degrees). |
| `z0` | required | Reference altitude (km). |

---

### `field_on_grid`

| Argument | Default | Meaning |
|---|---|---|
| `field` | required | Field to evaluate (e.g. a `synthetic_field`). |
| `longitude` | required | Grid longitudes (degrees). |
| `latitude` | required | Grid latitudes (degrees). |
| `pressure` | required | Grid pressure levels (hPa). |
| `times` | `None` | Times (datetime64) to repeat the field at; None: no time axis. |

[Back to contents](#contents)

---

# Plans and weights

### `make_plan`

| Argument | Default | Meaning |
|---|---|---|
| `obs` | required | Profile Dataset (`load_limb_sounders`) or native swath (`load_nadir_sounders`). |
| `characterisation` | required | Characterisation: mapping, path or name. |
| `line_of_sight` | `None` | Azimuths (degrees), (profile,) or (profile, level), replacing the characterisation's rule. |
| `matlab_compat` | `False` | MATLAB-compatible behaviour: arithmetic longitude mean for `track_offset`. |

---

### `check_plan`

| Argument | Default | Meaning |
|---|---|---|
| `plan` | required | Sampling plan to check. |

---

### `save_plan`

| Argument | Default | Meaning |
|---|---|---|
| `plan` | required | Sampling plan from `make_plan`. |
| `path` | required | Output file. |

---

### `load_plan`

| Argument | Default | Meaning |
|---|---|---|
| `path` | required | File written by `save_plan`. |

---

### `build_weights`

| Argument | Default | Meaning |
|---|---|---|
| `plan` | required | Sampling plan from `make_plan`. |
| `field` | required | `GriddedField` whose grid the table is built on. |
| `fine_grid` | `None` | Blob node counts (along, across, vertical); None/"auto": chosen automatically. |
| `extent_sigma` | `None` | Blob cut at this many sigma; None: the instrument's, else 4. |
| `time` | `'nearest'` | Model time interpolation: "nearest" or "linear". |
| `fixed_mask` | `None` | Bool (level, column) of valid cells (e.g. `mask_from_field`); overrides the field. |
| `memory_budget` | 1 GiB | Working-memory limit (bytes). |
| `batch_points` | `None` | Starting batch size (nodes or stencil entries). |
| `fine_grid_tolerance` | `(0.01, 0.1)` | (rms, largest) error target in K for the automatic `fine_grid`. |

---

### `apply_weights`

| Argument | Default | Meaning |
|---|---|---|
| `table` | required | `WeightTable` from `build_weights` or `load_weights`. |
| `field` | required | `GriddedField` on the table's grid. |
| `plan` | `None` | Plan the table was built for; checked if given. |
| `memory_budget` | 1 GiB | Limit (bytes) on model blocks read. |
| `batch_points` | `None` | Starting batch size (nodes or stencil entries). |

---

### `save_weights`

| Argument | Default | Meaning |
|---|---|---|
| `table` | required | `WeightTable` from `build_weights`. |
| `path` | required | Output file. |

---

### `load_weights`

| Argument | Default | Meaning |
|---|---|---|
| `path` | required | File written by `save_weights`. |

---

### `mask_from_field`

| Argument | Default | Meaning |
|---|---|---|
| `field` | required | `GriddedField` to read. |
| `time_index` | `None` | Time step (0-based); None: the first step. |

---

### `choose_fine_grid`

| Argument | Default | Meaning |
|---|---|---|
| `plan` | required | Sampling plan from `make_plan`. |
| `field` | required | Model field the counts are checked on. |
| `start` | `None` | Counts to begin from; None: the plan's `fine_grid`, else `DEFAULT_FINE_GRID`. |
| `extent_sigma` | `None` | Blob cut at this many sigma; None: the instrument's, else 4. |
| `time` | `'nearest'` | Model time interpolation: "nearest" or "linear". |
| `fine_grid_tolerance` | `(0.01, 0.1)` | (rms, largest) error target in K. |
| `memory_budget` | 1 GiB | Memory limit (bytes) for one check. |
| `batch_points` | `None` | Starting batch size (nodes or stencil entries). |
| `subsample` | `None` | Measurements to check; None: 2 % of valid ones (300 to 2000). |
| `coarsen_margin` | `0.5` | Fraction of tolerance allowed when coarsening verified counts, in (0, 1]; 0 or None: off. |

---

### `read_characterisation`

| Argument | Default | Meaning |
|---|---|---|
| `path_or_name` | required | Path, name or id of a characterisation, or a mapping (checked and copied). |
| `folder` | `None` | Folder to search first; None: the checkout's `characterisations/`. |

---

### `find_characterisation`

| Argument | Default | Meaning |
|---|---|---|
| `name` | required | Path, file name or id (e.g. "HIRDLS-TEMPERATURE-gaussian/3"). |
| `folder` | `None` | Folder to search first; None: the checkout's `characterisations/`. |

[Back to contents](#contents)
