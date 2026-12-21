# Usage

Short examples first, one per kind of data and analysis; then, stage by
stage, what could surprise you. Every argument: [reference.md](reference.md)
and the docstrings (`help(gw.detrend)` ...). Formats, data states and
attributes: [formats.md](formats.md). Files each loader reads, and instrument
caveats: [instruments.md](instruments.md). Which detrend to use:
[choosing_a_detrend.md](choosing_a_detrend.md). From MATLAB:
[matlab.md](matlab.md).

## Examples

| Data | Analysis | Example |
|---|---|---|
| Limb profiles (SABER, HIRDLS, MLS, GNSS ...) | each profile alone (`limb_1d`) | [First try](#first-try-limb_1d) |
| Limb profiles | adjacent pairs along the orbit (`limb_pairs`) | [Pairs](#pairs-limb_pairs) |
| Limb profiles, one instrument or several | groups of 3+ nearby profiles (`limb_triplets`) | [Groups](#groups-of-profiles-limb_triplets) |
| Limb profiles | planetary waves fitted and removed (`detrend` "ern18" ...) | [Planetary waves](#planetary-wave-background) |
| Nadir swaths (AIRS, IASI) | 3-D, 2-D+1 or 2-D transform (`swath_*`) | [Swaths](#swaths-swath_3d) |
| Radiosondes | height bands or wavelet packets (`sonde_bands`, `zink01`) | [Radiosondes](#radiosondes-sonde_bands-zink01) |
| Balloons, aircraft | momentum flux along the path (`trajectory_wavelet`) | [Balloons and aircraft](#balloons-and-aircraft-trajectory_wavelet) |
| Model fields on a 4-D grid | frequency from successive time steps (`grid_3dp1`) or one 4-D transform (`grid_4dst`), both preliminary | [4-D grids](#4-d-grids-grid_3dp1-grid_4dst) |
| A model, as an instrument sees it | any of the above | [Model as observed](#a-model-as-the-instrument-sees-it) |
| Limb pairs | noise floor (preliminary) | [Noise floor](#noise-floor-preliminary) |
| Any of the above | save and reload | [Saving](#saving) |

Each example needs that instrument's files under the data root (README,
"Data root"; files: [instruments.md](instruments.md)) and starts with

```python
import numpy as np
import atmosgw as gw
```

### First try (limb_1d)

The quickest public start is one month of SABER, with no registration:
download e.g. `SABER_Temp_O3_H2O_January2020_v2.0.nc` (about 0.9 GB) from
<https://data.gats-inc.com/saber/custom/Temp_O3_H2O/v2.0/> into
`<your data folder>/SABER/raw/`, set the data folder, and run:

```python
obs = gw.load_limb_sounders("2020-01-20", "SABER")     # native levels
obs_g = gw.grid_limb_sounders(obs)                     # 18-60 km every 0.5 km
d = gw.detrend(obs_g, fill_nan="zero", fill_ends=True) # Savitzky-Golay, 18 km
waves = gw.analyse_waves(d, "limb_1d")                 # strongest wave per (profile, level)
params = gw.wave_parameters(waves, d)                  # amplitude, lambda_z, Ep

print(params)                                      # variables, dimensions, attributes
ep = params["potential_energy"].median("profile")  # median Ep (J kg-1) at each level
import matplotlib.pyplot as plt                    # optional; not installed with curate
plt.plot(ep, obs_g["altitude"][0]); plt.xlabel("Ep (J/kg)"); plt.ylabel("km"); plt.show()
```

### Pairs (limb_pairs)

```python
d = gw.detrend(gw.grid_limb_sounders(gw.load_limb_sounders("2007-01-01", "HIRDLS")),
               fill_nan="zero", fill_ends=True)
wp = gw.analyse_waves(d, "limb_pairs")   # each profile with the next, on a `pair` dimension
pp = gw.wave_parameters(wp, d)           # also lambda_h (an overestimate), momentum flux (a lower limit)
```

### Groups of profiles (limb_triplets)

```python
heights = np.arange(15, 40.5, 0.5)     # every member on the same heights
def prep(instrument):
    obs = gw.load_limb_sounders("2007-01-15", instrument)
    return gw.detrend(gw.grid_limb_sounders(obs, height_scale=heights),
                      fill_nan="zero", fill_ends=True)

both = gw.combine_profiles([prep("HIRDLS"), prep("GNSS")])
wa = gw.analyse_waves(both, "limb_triplets", select="anchor")  # GNSS profiles with HIRDLS's track
pa = gw.wave_parameters(wa, both)      # direction, lambda_h, zonal and meridional flux

# GNSS alone: gw.analyse_waves(prep("GNSS"), "limb_triplets") ("cluster", the default).
# Clusters are rare at the default limits (0.2-2.5 a day; validation.md): use months.
```

Screen `horizontal_wavelength` (e.g. 100-8000 km) before averaging fluxes:
a few very short ones dominate the mean.

### Planetary-wave background

`detrend` fits the planetary-wave background (`"ern18"`, `"hindley23"` or
`"pwgrid"`) to gridded limb profiles. The loader does not: the fit must come
after any gridding or reduction of resolution. The Dataset must hold the whole
globe and the days around each day that the fit's window needs: 15 days
either side for `"ern18"` with its default 31-day window, about 1 for
`"hindley23"`, none for `"pwgrid"`. A day whose window is not all there is
still fitted, with a warning (`IncompleteFitWindowWarning`) and the data state
`incomplete_fit_window` on its values.

```python
# SABER, 1-31 January 2007, with 15 days either side
obs = gw.load_limb_sounders(("2006-12-17", "2007-02-15"), "SABER")
grid = gw.grid_limb_sounders(obs)
d = gw.detrend(grid, "ern18", fit_days=("2007-01-01", "2007-01-31"),
               save_fit="saber_2007-01_ern18.nc")    # an error if the file exists
waves = gw.analyse_waves(d, "limb_1d")

# later: one day, with the saved fits (only evaluated, not fitted again)
one = gw.grid_limb_sounders(gw.load_limb_sounders("2007-01-20", "SABER"))
d1 = gw.detrend(one, "ern18", fit="saber_2007-01_ern18.nc")
```

`fit_days` keeps the padding days out of the output (they are NaN there).
With `fit=`, the options and heights must be the same as when the file was
made, and the day must be in the file; other options, heights, method or fit
version are an error. To fit after a change of resolution, put the step last
in a chain, e.g. `steps=[("gaussian", {...}), "ern18"]`; one planetary-wave
step per chain. The output also has `temperature_background_modes`
(profile, level, mode), the fitted parts (names in its `modes` attribute).
Uncertainty is not propagated through these steps.
The fits run with one BLAS thread, which is much faster for their many small
matrix calls; set the environment variable `ATMOSGW_FIT_THREADS` to a number,
or "default", to change it.
`ern18` can fit several latitudes at once: set the environment variable
`ATMOSGW_FIT_WORKERS` to the number of threads (default 1), e.g. half the
physical cores of a desktop. The results do not change (to rounding). Leave it
at 1 when running many fits side by side on a shared machine.

### Swaths (swath_3d)

```python
airs = gw.load_nadir_sounders(None, "AIRS", granules=[("2007-01-01", 5)])  # one granule
airs_g = gw.grid_nadir_sounders(airs)                       # 90 x 135, 3 km levels
d3 = gw.detrend(airs_g, fill_nan="zero", fill_ends=True)    # 4th-order polynomial across track
w3 = gw.analyse_waves(d3, "swath_3d")                       # or "swath_2dp1", "swath_2d"
p3 = gw.wave_parameters(w3, d3)                             # lambda_h, lambda_z, direction, Ep, flux
```

### Radiosondes (sonde_bands, zink01)

```python
sondes = gw.to_profiles(gw.load_trajectories("2010-01-15", "DWDsondes"))  # 0.05 km levels

# Wang et al. (2005): one record per (profile, band), 2-8.9 and 18-24.9 km
ds = gw.detrend(sondes, "wang05", skip_nan=True, fill_nan="linear", fill_max_points=10)
for w in ("eastward_wind", "northward_wind"):
    ds = gw.detrend(ds, "wang05", var=w, skip_nan=True, fill_nan="linear", fill_max_points=10)
ws = gw.analyse_waves(ds, "sonde_bands")
ps = gw.wave_parameters(ws, ds)          # Ep, Ek, lambda_z, direction, omega/f, lambda_h, upward fraction

# Zink and Vincent (2001): wavelet packets above 12 km, one record per (profile, packet)
dz = gw.detrend(sondes, "zink01", skip_nan=True)
for w in ("eastward_wind", "northward_wind"):
    dz = gw.detrend(dz, "zink01", var=w, skip_nan=True)
pz = gw.wave_parameters(gw.analyse_waves(dz, "zink01"), dz)
```

### Balloons and aircraft (trajectory_wavelet)

Records stay on the trajectory as loaded, not detrended or gridded.

```python
from atmosgw.curate.parameters.trajectory import colocated_profiles

loon = gw.load_trajectories(("2020-01-01", "2020-01-31"), "Loon",
                            additional_vars=["acs", "propeller_on"])  # to find passive drift
w = gw.analyse_waves(loon, "trajectory_wavelet")
gnss = gw.load_limb_sounders(("2019-12-31", "2020-02-01"), "GNSS")
t_bg, dtdz = colocated_profiles(w, gnss)        # background T and dT/dz at the balloon
p = gw.wave_parameters(w, background_temperature=t_bg,
                      temperature_gradient=dtdz)   # east, west, north, south flux; Ek

faam = gw.load_trajectories("2025-07-09", "FAAM")      # aircraft: level legs, no gradient needed
pf = gw.wave_parameters(gw.analyse_waves(faam, "trajectory_wavelet"))
```

### 4-D grids (grid_3dp1, grid_4dst)

Preliminary. `grid_3dp1`: a 3-D transform at each time step, with the
frequency from the phase change between steps. `grid_4dst`: one 4-D transform
over time too, so waves at the same wavevector but different frequencies are
separated; it needs a record several periods long, detrended in time (the
transform treats the record as periodic), and a missing step enters it as
zeros. For a few steps or gaps in time, use `grid_3dp1`.

```python
t = gw.open_era5(("2007-01-10", "2007-01-13"))       # or gw.from_dataset(your_ds)
g = gw.grid_4d(t, centre=(-55, -65), x_km=np.arange(-1500, 1501, 50),
               y_km=np.arange(-1000, 1001, 50), altitude_km=np.arange(20, 50.1, 1.5))
# no default detrend for 4-D data: e.g. vertical Savitzky-Golay, then a running
# mean over 9 time steps removed (filter="highpass" on an order-0 window)
d4 = gw.detrend(g, steps=["savgol", ("smooth", {"filter": "highpass", "dim": "time",
                                                "window": 9})])
w4 = gw.analyse_waves(d4, "grid_3dp1")                # adds frequency (1/period, s^-1)
# or: w4 = gw.analyse_waves(d4, "grid_4dst")          # same outputs, one 4-D transform
p4 = gw.wave_parameters(w4, d4)                       # also period, phase_speed
```

### A model as the instrument sees it

The model is sampled where the instrument measured, then gridded exactly as
the observations, so both go through the same pipeline.

```python
obs = gw.load_limb_sounders(["2020-01-20T00:00", "2020-01-20T03:00"], "SABER",
                            line_of_sight=True)   # the sampler needs the line of sight
model = gw.sample_model(obs, gw.open_era5(obs), "saber")            # where SABER measured
obs_g = gw.grid_limb_sounders(obs)
model_g = gw.grid_limb_sounders(model, like=obs_g)                   # exactly as obs_g

for ds in (obs_g, model_g):
    d = gw.detrend(ds, fill_nan="zero", fill_ends=True)
    params = gw.wave_parameters(gw.analyse_waves(d, "limb_1d"), d)
```

Sampling is slow: a whole day of SABER took over 30 minutes on a busy
machine, so start with a few hours. AIRS is the same with
`load_nadir_sounders`, `"airs-3d"` and `grid_nadir_sounders`. Details: [Sampling models](#sampling-models).

## Times

Every loader takes `time_range` as one time or `[start, end]` (ISO strings,
`datetime64` or `datetime`; both ends included) and `time_handling`:

| `time_range` | `"fuzzy"` (default) | `"generous"` | `"strict"` |
|---|---|---|---|
| `"2007-01-01"` | 1 Jan | 1 Jan | 1 Jan 00:00 only |
| `["2007-01-01T06:00", "2007-01-01T12:00"]` | 06:00-12:00 | 1 Jan | 06:00-12:00 |
| `["2007-01-01", "2007-01-02"]` | 1 and 2 Jan | 1 and 2 Jan | 1 Jan 00:00 to 2 Jan 00:00 |

Nothing is split: profiles
and granules are selected by their mean time, flights by their start time.
MATLAB datenums are refused (convert with
`atmosgw.curate.matlab_time.datenum_to_datetime`), and so are impossible
dates such as "2022-01-34".

## Loading

Loaders (`load_*`) return the data as measured, on native levels and pixels,
with bad points removed and flagged; they never grid. Gridders (`grid_*`,
named after the loaders) put them on regular grids, which `detrend` and
`analyse_waves` require.

| Loader | Gridder | Format, dims |
|---|---|---|
| `load_limb_sounders` | `grid_limb_sounders` | profile (profile, level) |
| `load_nadir_sounders` | `grid_nadir_sounders` | swath (along_track, cross_track, level) |
| `load_time_height` | `grid_time_height` (preliminary) | time_height (time, level) |
| `load_trajectories` | none: `to_profiles` (radiosondes) | trajectory (flight, sample) |

```python
# limb: (profile, level) on each profile's own heights
ds = gw.load_limb_sounders("2007-01-01", "HIRDLS", height_range=(20, 80))
ds = gw.load_limb_sounders("2007-01-01", "SABER", lat_range=(-30, 30), file_source=True)
#   file_source=True: adds source_file and source_profile, the file and the
#   profile within it that each profile came from

# nadir: native pixels; AIRS and IASI 3-D keep 20-60 km by default
ds = gw.load_nadir_sounders(["2007-01-01T00:00", "2007-01-01T02:00"], "AIRS")
ds = gw.load_nadir_sounders(None, "AIRS", granules=[("2007-01-01", 5)])  # exact granules (day, number), as MATLAB prep_airs_3d
ds = gw.load_nadir_sounders(["2020-01-20T00:00", "2020-01-20T01:00"], "AIRS",
                            product="2d", channels=["4mu", "15mu_high"])

# ground-based time-height series at one site
ds = gw.load_time_height("2007-01-23", "ALOMAR")

# radiosondes and aircraft: one row per flight, padded with NaN
ds = gw.load_trajectories("2020-01-07", "DWDsondes", stations=["Greifswald", 1303])
ds = gw.load_trajectories("2025-07-09", "FAAM", sample_rate="full")   # 32 Hz
```

- A data folder that does not exist is an error; missing days or files are
  listed in `ds.attrs["files_not_found"]`, with a warning.
- Every data variable has a `<name>_flag` saying why a value is missing or
  how it was obtained (`states.has_state`, `states.no_value_mask`, with
  `from atmosgw.curate.data import states`; the states are in
  [formats.md](formats.md)). A
  zero flag means no recorded state applies, not that every check was made.
- `keep_outliers=True` keeps the values removed as bad, with their states
  set. `instrument_qc=False` (limb only) switches off the providers' own
  screening (MLS, SOFIE, ROMEX, Aeolus).
- `lat_range`, `lon_range` select on native positions: limb keeps profiles
  with any level in the box, nadir along-track rows with any pixel in it,
  trajectories whole sonde ascents launched in it or aircraft flights that enter it.
- Planetary-wave fits are made by `detrend`, not the loader
  ([Planetary-wave background](#planetary-wave-background)): `"hindley23"`,
  the group's daily zonal-wave 1-9 fit (MATLAB `pw_hindley_v2`, after N.
  Hindley; unpublished; `fwhm=(4, 2, 1)`: window in degrees latitude, km and
  days; `interval_hours=24`: time between fits). `"ern18"`, after
  [Ern et al. (2018)](https://doi.org/10.5194/essd-10-857-2018): a 31-day
  longitude-time fit of zonal waves 0-6 with tides by orbit leg, then the
  strongest >= 40 km vertical oscillation per profile; it needs 15 days either
  side and takes minutes a day. GNSS needs `tides=False`. Tides use orbit legs
  found from the latitude change between neighbouring profiles within 10
  minutes (this works after thinning or pair averaging if neighbours stay
  within 10 minutes). `"pwgrid"`: mean and zonal waves 1-3 fitted daily to 20 x
  5 degree bins (MATLAB `PWgrid`, corrected). Common options: `outlier_removal`
  (True), `fit_days`, `save_fit`, `fit`. Every fit also
  removes some gravity-wave signal: of random-phase 1 K waves on SABER
  sampling (2007-01-20, 25-60 km), `"pwgrid"` keeps 0.91, `"hindley23"` 0.77,
  `"ern18"` 0.69. Trade-offs: [choosing_a_detrend.md](choosing_a_detrend.md).
- Aeolus gives winds (`hlos_wind`), mostly below 18 km, so grid it with your
  own `height_scale`, e.g. `np.arange(0, 25.5, 0.5)`.
- Nadir swaths are split into `segment`s at time gaps (AIRS 180 s; IASI and
  CrIS 12 s, so one missing scan splits); each segment is gridded on its own.
  IASI has an outlier screen on by default (`screen="rolling"`).
- Model output in an instrument's layout (e.g. SWANS netCDF day files) loads with
  `load_limb_sounders(..., "Sampler", sample_path=..., sampled_from=...)` or
  `load_nadir_sounders(..., "AIRS", file_path=..., sampled_from=...)`. Output of
  the old MATLAB sampler (`sampled_<datenum>.mat`) is no longer read. Save
  `sample_model` output with `gw.to_netcdf` and read it back with `gw.load_netcdf`.
- Sondes in a region: `gw.load_trajectories(day, "GLOBALsondes", lat_range=(35, 60),
  lon_range=(-10, 30))`. The launch position decides, and the whole ascent is kept.
- `"ALLsondes"` loads every sonde set with each launch once (`source_set` says from
  which; national sets are preferred to the global one). The network grows and
  precision differs between sets, so fix the stations for trends. A day can be 800
  ascents of 10,000 samples: load long periods in pieces.
- Radiosonde `stations` (`DWDsondes`, `UKMOsondes`, `USsondes`,
  `GLOBALsondes`, `BASsondes`) are names or 5-digit ids (global: ids only;
  default: all). `gw.list_stations("DWDsondes")` lists those in your data folder,
  with positions and the dates their files cover (global: from the first day of
  each month only, and slow).
- `ds.attrs` record the load: `options`, `files_read`,
  `source_versions`, `multiple_matches`, the package version.

## Gridding

```python
obs_g = gw.grid_limb_sounders(obs)                          # 18-60 km every 0.5 km
obs_g = gw.grid_limb_sounders(obs, height_scale=np.arange(20, 100.5, 1), dx=True)
airs_g = gw.grid_nadir_sounders(airs)                       # 90 x 135 per granule, 3 km levels
airs_g = gw.grid_nadir_sounders(airs, dx_cross=20, dx_along=20)
airs_g = gw.grid_nadir_sounders(airs, cross_width_km="data")  # axes from the loaded scans
th = gw.grid_time_height(gw.load_time_height("2007-06-04", "ALOMAR"))   # 300 s bins
prof = gw.to_profiles(airs_g)        # gridded swath or time-height series -> profiles
sondes = gw.to_profiles(gw.load_trajectories("2010-01-15", "DWDsondes"))  # sondes as loaded
```

- Every gridder writes a `gridding` attribute ([formats.md](formats.md)):
  the settings and a hash of the native positions, which `like=` reuses.
- `like=gridded` reuses those settings exactly (no other gridding option
  may be given) and refuses input whose native hash differs. It guarantees
  the same grid and treatment; it does not guarantee the same valid data
  (see "Sampling models").
- `grid_nadir_sounders` fills gaps along track for IASI by default
  (`fill_gaps="linear"`, up to `fill_max_scans=5` rows; `"none"` to turn
  off), marking filled values `filled`. AIRS and CrIS are filled only if
  asked.
- The nadir cross-track axis has a fixed width (`cross_width_km`, AIRS: the
  narrowest real swath), because swath widths vary with latitude and a granule
  is an arbitrary time chunk: a scan then grids the same alone, with its
  neighbours or in a whole day; wider scans lose their outermost sliver.
  AIRS also keeps one row per native scan along track (`n_along="native"`),
  so rows never fall between scans. IASI rows are spread evenly over
  each run of consecutive granules, which damps short waves when several
  granules are gridded in one call: grid IASI one granule per call.
- The default nadir height grid starts at the input's lowest level, so a
  loader `height_range` shifts it; give vertical ranges to the gridder.
- `to_profiles` turns trajectories (radiosonde ascents, 0.05 km by default)
  and time-height series into profiles directly; swaths must be gridded
  first. Aircraft are refused.

## Sampling models

`sample_model(obs, model, characterisation)` gives what the instrument
would have measured if the atmosphere were the model: each measurement
becomes the model averaged over the instrument's weighting volume (a 3-D
Gaussian "blob"), in the observations' format. Pass the observations native,
as loaded. Example: [A model as the instrument sees it](#a-model-as-the-instrument-sees-it).

**Characterisations.** Names: `"hirdls"`, `"saber"`, `"mls"`, `"gnss"`, `"mipas"`,
`"airs-3d"`, `"airs-2d"` (or a path to a TOML file). Limb sounders must be
loaded with `line_of_sight=True`, which adds what orients the blob (if it
is missing, the error says so); MIPAS needs nothing extra (track bearing). AIRS needs nothing extra for 3-D; AIRS 2-D
needs `product="2d", channels=["4mu", "15mu_low", "15mu_high"]`, and its
output is a kernel average of kinetic temperature (named `temperature`),
not a brightness temperature. Widths and their sources: [instruments.md](instruments.md).

**Models.** `open_era5`, `open_jawara`, `open_jra3q` and `open_merra2` read
the group's files from the data root (or `path=`), lazily, so they need not
fit in memory (files and levels: [instruments.md](instruments.md), "Models").
For any other regular latitude-longitude grid, wrap an xarray Dataset:
`gw.from_dataset(ds, "temperature", time="time", level="plev", latitude="lat", longitude="lon")`.
Model levels whose pressure varies by column take
`vertical=StoredPressure(ds["P"])`
(`from atmosgw.sample.fields.vertical import StoredPressure`).

**What comes back:** `temperature` (sampled), `temperature_simple` (the
model at the measurement centre, no blob), `on_grid_fraction` and
`valid_weight_fraction` (how much of the blob fell on the model and on
valid values; no threshold is applied), and the model time used for each
measurement. A measurement outside the model's time span or domain is NaN.

**Usually left alone:** `method="auto"` picks the fastest exact method;
node counts are chosen automatically to 0.01 K rms; `time="nearest"` (or
`"linear"`); `matlab_compat=True` reproduces the MATLAB sampler (slow; limb
only). The counts are chosen from a subsample of the call's own measurements,
so the same profile sampled in another request can differ within the
tolerance (up to 0.016 K seen): for bit-identical reruns pass the counts
recorded in the output's options as `fine_grid`.

**Alternative (limb only; swaths must be native):** gridded observations may be
passed instead; they are sampled at their grid points and the result is already
gridded.

### Same support

`like=` gives the model the same grid, not the same valid data: the
observations can be NaN where the model has a value, and the reverse
(outside a regional model, above its top). `detrend` and `analyse_waves`
fill or zero NaN along whole rows, so such differences change the spectra
beyond the points concerned. To compare on the same support, mask both
gridded datasets before `detrend`:

```python
from atmosgw.curate.data import states

gone = np.isnan(obs_g["temperature"].values) | np.isnan(model_g["temperature"].values)
no_value_bits = sum(s.bit for s in states.STATES if s.no_value)
for ds in (obs_g, model_g):
    ds["temperature"] = ds["temperature"].where(~gone)
    flag = ds["temperature_flag"].values.copy()
    flag[gone] &= no_value_bits
    states.set_state(flag, gone & ~states.no_value_mask(flag), "missing")
    ds["temperature_flag"] = ds["temperature_flag"].copy(data=flag)
```

(2-D swaths: the observations' variable is `brightness_temperature`; mask
`temperature_uncertainty` and `temperature_simple` too if you use them.)

### Many fields on one set of observations

To sample several fields (e.g.
temperature and winds) for the same observations and model grid, build the
weights once:

```python
era5 = gw.open_era5(obs)
plan = gw.make_plan(obs, "saber")
table = gw.build_weights(plan, era5, fixed_mask=gw.mask_from_field(era5))
gw.save_weights(table, "saber_20200120_era5_weights.nc")    # includes the plan
table = gw.load_weights("saber_20200120_era5_weights.nc")
wind = gw.apply_weights(table, gw.open_era5(obs, variable="u"))
```

A table is tied to its plan and model grid; `apply_weights` checks the grid.
`fixed_mask` marks model cells as invalid for every field. A saved plan or
table is refused if its characterisation file has since been edited (make
it again).

## Detrending

Which method to choose, and what each loses or leaks: [choosing_a_detrend.md](choosing_a_detrend.md).

`detrend` adds `<var>_perturbation` and `<var>_background` (float32, with
flags) to a gridded Dataset; native data are refused. If the Dataset has
`<var>_uncertainty` (MLS, HIRDLS, ALOMAR, Aeolus), their 1-sigma uncertainties
are added too, treating errors as independent between grid levels. Data
interpolated to a finer grid break this: on one day tested, the background's
uncertainty was about 2x too small for MLS (HIRDLS 1.4x) and the
perturbation's about 18 % too large (HIRDLS 5 %). It is slow for ALOMAR
(minutes per day with `skip_nan=True`); to skip it, detrend
`obs_g.drop_vars("temperature_uncertainty")`.

Every preset except the planetary-wave fits (`"ern18"`, `"hindley23"`, `"pwgrid"`) and `"zink01"` is the same operation: a least-squares
polynomial fit along one dimension. A `"highpass"` step subtracts the fit
(it is the background); a `"lowpass"` step keeps it (smoothing). Five options
describe any of them:

| Option | Values |
|---|---|
| `filter` | `"highpass"` or `"lowpass"` |
| `order` | polynomial order; 0 is a moving mean |
| `dim` | dimension to fit along; default `level` (`cross_track` for swaths) |
| `window` | `"all"` (one fit per row); a sliding length, keeping each fit's centre (km along `level`, odd points along other dimensions); a list of `(low, high)` km bands (one fit per band); or a dict of lengths by dimension (order 0 only) |
| `kernel` | `"box"` or `"gaussian"` (order-0 sliding windows) |

Presets set these; any can be overridden.

| Preset | filter | order | window | Use |
|---|---|---|---|---|
| `"savgol"` ([Savitzky and Golay 1964](https://doi.org/10.1021/ac60214a047)) | highpass | 2 | 18 km sliding (5 km for radiosondes) | profiles, time-height (default) |
| `"polynomial"` | highpass | 4 | `"all"`, across track | swaths (default) |
| `"smooth"`, `"boxcar"`, `"gaussian"` | lowpass | 0 | give it | smoothing before a highpass step |
| `"wang05"` | highpass | 2 | bands 2-8.9 and 18-24.9 km | radiosondes, [Wang et al. (2005)](https://doi.org/10.1175/JAS-3364.1) |
| `"allen95"` | highpass | 2 | bands 2-9 and 17-24 km | radiosondes, [Allen & Vincent (1995)](https://doi.org/10.1029/94JD02688) |
| `"zink01"` | Butterworth band-pass, order 5 | | 0.45-11 km wavelengths, from 12 km up | radiosondes, [Zink & Vincent (2001)](https://doi.org/10.1029/2000JD900847); for `analyse_waves(..., "zink01")` |
| `"ern18"`, `"hindley23"`, `"pwgrid"` | planetary-wave background fitted across profiles | | | gridded limb profiles; [Planetary-wave background](#planetary-wave-background) |
| `"none"` | none: the variable is the perturbation, the background NaN | | | data already detrended; must be the only step |

```python
out = gw.detrend(obs_g)                                # the default for the data
out = gw.detrend(obs_g, "savgol", window=10, order=3)
out = gw.detrend(airs_g, steps=[("smooth", {"window": {"cross_track": 3, "along_track": 3}}),
                                "polynomial"])         # lowpass, then highpass
sondes = gw.to_profiles(gw.load_trajectories("2010-01-15", "DWDsondes"))
out = gw.detrend(sondes)                               # savgol, 5 km
out = gw.detrend(sondes, "wang05", skip_nan=True, fill_nan="linear", fill_max_points=10)
out = gw.detrend(obs_g, skip_nan=True)                 # fits use the values present
out = gw.detrend(obs_g, fill_nan="zero", fill_ends=True)  # as MATLAB before its S-transform
```

- Bands: a band is fitted only if the profile has values at its lowest and
  highest level (a sonde that bursts inside a band gets NaN there). Values
  outside every band are NaN and are never filled. Detrend winds with
  `var="eastward_wind"` and `var="northward_wind"` on the same bands.
- Sliding fits of order >= 1 take the ends from the first and last full
  frame (as MATLAB `sgolayfilt`); order-0 sliding windows repeat the end
  values (as `smoothn`).
- By default NaN spread as in MATLAB: one NaN removes half a Savitzky-Golay
  frame either side, and a row or band with any NaN is NaN. Values the
  input had but the output could not compute are `not_computed`.
- The S-transform ([Stockwell et al. 1996](https://doi.org/10.1109/78.492555); in 2-D and 3-D
  [Hindley et al. 2016](https://doi.org/10.5194/amt-9-2545-2016), [Wright et al. 2017](https://doi.org/10.5194/acp-17-8553-2017)) cannot take NaN: use `fill_nan` (`"zero"` or
  `"linear"`) before `analyse_waves`. Filled values are flagged `filled`;
  `analyse_waves` uses them in the transform (a remaining NaN enters as 0)
  and flags those points `input_missing_or_filled`. `"zero"` with
  `fill_ends=True` is the MATLAB recipe.
- Tropopause: where the lapse rate changes sharply, the Savitzky-Golay
  background cannot follow the kink, so the perturbation has a spurious
  spike within about 4-6 km of the tropopause. `detrend` can blank that
  region: `tropopause_kink_km=` (heights you give) or
  `mask_tropopause_kink=True` (found per profile). It is off by default,
  because the finding rule also fires on strong gravity waves. A
  `TropopauseKinkWarning` says when data below 15 km are left unmasked.
- The chain and every option are recorded in each output variable's
  `detrending` attribute.

## Waves and parameters

Status: the limb, swath and radiosonde presets are established, checked
against MATLAB and published studies ([validation.md](validation.md)), but
their options and output names may still change. `trajectory_wavelet` is
established for balloons (checked against Green et al. 2024 sample by
sample); for aircraft it has been run on one FAAM campaign only, with no
published comparison.
`grid_3dp1`, `grid_4dst` and the noise floor are preliminary.

| Input | Preset | Main quantities (with `wave_parameters`) |
|---|---|---|
| Gridded limb profiles; time-height series or sondes via `to_profiles` | `"limb_1d"`: each profile alone; at each level the strongest wave in the vertical | amplitude, lambda_z, Ep |
| Gridded limb profiles, all on the same heights | `"limb_pairs"`: each profile with the next along the orbit ([Alexander et al. 2008](https://doi.org/10.1029/2007JD008807)); on `pair`, one shorter than `profile` | shared amplitude, lambda_z, wavenumber along the line joining the pair (lambda_h an overestimate, momentum flux a lower limit), Ep |
| Gridded limb profiles on the same heights, one instrument or several (`gw.combine_profiles`, each detrended first) | `"limb_triplets"`: groups of 3+ nearby profiles (`gw.find_profile_groups`: `"cluster"`, any close profiles, e.g. GNSS-RO; `"anchor"`, a fixed-track sounder plus another instrument); on `group` | horizontal wavevector from the members' phases, so direction, lambda_h, zonal and meridional momentum flux; lambda_z, Ep; groups of 4+ also a fit residual |
| Gridded 3-D swath (AIRS, IASI) | `"swath_3d"`: 3-D transform | full 3-D wavevector, direction, lambda_h, lambda_z, Ep, zonal and meridional momentum flux |
| Gridded 3-D swath | `"swath_2dp1"` (MATLAB `nph_2dst_plus1`): 2-D transform of each level, lambda_z from the phase difference between the levels above and below | as `swath_3d`; lambda_z unambiguous only above 4 level spacings |
| Gridded 3-D swath; 2-D brightness temperature (AIRS, CrIS; preliminary) | `"swath_2d"`: each level, or each channel, alone | amplitude, horizontal wavelengths and direction only; no Ep or flux (a warning) |
| `grid_4d` field | `"grid_3dp1"`: 3-D transform per time step, frequency from the phase change between steps | as `swath_3d`, plus ground-based frequency, period and phase speed; intrinsic ones with background winds |
| `grid_4d` field, several periods long | `"grid_4dst"`: one 4-D transform over (time, x, y, level) | as `grid_3dp1` |
| Radiosondes detrended with `"wang05"` or `"allen95"` (with winds) | `"sonde_bands"`: one value per (profile, band) | Ep, Ek, lambda_z; from the hodograph direction, omega-hat/f, lambda_h, upward fraction ([Wang et al. 2005](https://doi.org/10.1175/JAS-3364.1)) |
| Radiosondes detrended with `"zink01"` (with winds) | `"zink01"`: wavelet packets, one record per (profile, packet) | as `"sonde_bands"`, per packet, plus height, extent and peak power |
| Balloon or aircraft trajectories as loaded (Loon with `additional_vars=["acs", "propeller_on"]`; FAAM; IAGOS) | `"trajectory_wavelet"`: Morlet transform of u', v', w' along passive-drift segments (balloons, after [Green et al. 2024](https://doi.org/10.1029/2023JD039927)) or level legs (aircraft); on (flight, sample, scale) | eastward, westward, northward and southward momentum flux per sample and sub-band, Ek; IAGOS (no w): Ek and T' variance only |

Output variables, flags and amplitudes: [formats.md](formats.md), "Wave
outputs". Code: [Examples](#examples).

**Buoyancy frequency.** `wave_parameters` takes N from the detrended
background temperature (the same temperature as in Ep), so pass the detrended
Dataset as its second argument. N^2 is averaged over 5 km
(`buoyancy_window_km`), or over the band or packet for sondes. Where N < 0.005
rad s^-1 (unstable or near neutral), N, Ep and flux are NaN (`wave_flag`
4096). Without a temperature background (Aeolus winds, airglow) they are NaN,
with a warning. Override with `buoyancy_frequency=`: a number (`0.02` gives
the values of v0.17 and earlier, as `matlab_compat=True` does) or an array,
e.g. from a reanalysis sampled to the data:
`gw.buoyancy_frequency(t_era5, altitude, pressure)`. Against N = 0.02, Ep and
flux change by (0.02/N)^2: about 0.8-0.9x in the stratosphere, 3x in the
troposphere, 1.4x in the lower mesosphere.

**4-D grids.** Data already on a km grid: `gw.grid_4d(ds, centre=(lat, lon))` with `ds` on
(time, x, y, level). With `eastward_wind_background` and
`northward_wind_background` in the Dataset given to `wave_parameters`
(detrend `var="eastward_wind"` and `"northward_wind"` too), it also gives
`intrinsic_frequency` and `intrinsic_phase_speed`. `grid_3dp1` holds about 72
bytes per input value (`grid_4dst` about 250 at peak); frequencies are unambiguous below 1/(2 dt), and the
direction assumes upward energy. A negative `intrinsic_frequency` (`wave_flag`
bit 2048 `frequency_not_upward`) means downward energy, aliasing or wrong
background winds: `direction` and phase speeds may then be reversed. The
momentum flux sign is unaffected (it goes as -k_h/m, unchanged by the flip).

- `"limb_triplets"` assumes upward propagation [C-R7]. Mixed-instrument
  groups carry the instruments' height offsets (a few hundred metres;
  [validation.md](validation.md)) as extra phase error, uncorrected. Mean
  fluxes are dominated by a few groups with very short lambda_h: screen
  `horizontal_wavelength` (e.g. 100-8000 km) before averaging.
- `"trajectory_wavelet"` balloons need `temperature_gradient` (dT/dz at the
  balloon, e.g. from
  `atmosgw.curate.parameters.trajectory.colocated_profiles` with GNSS RO);
  take the background temperature from the same profiles, as
  [Green et al. (2024)](https://doi.org/10.1029/2023JD039927) and
  [validation.md](validation.md) do (Loon temperatures read high in daylight). Segment and leg rules: `help(atmosgw.curate.analysis.trajectory_wavelet)`.
- `"sonde_bands"` (radiosondes) gives, per band, the normalised temperature
  variance (for Ep) and the energy-weighted mean vertical wavenumber; with
  winds also the Stokes parameters, degree of polarisation, hodograph axis
  angle and axial ratio, rotary (clockwise/anticlockwise) variances, and the
  covariance that resolves the 180-degree ambiguity. `wave_flag` bit 8 marks
  filled temperature or winds in the band, bit 1024 `wind_not_analysed` winds
  that are not finite throughout it (temperature results kept). `wave_parameters` turns
  them into [Wang et al. (2005)](https://doi.org/10.1175/JAS-3364.1) parameters, with N from each band's
  background as Wang et al. (a fixed N warns: 0.02 s^-1 is about 2x too high
  in the troposphere). It adds `tropopause_altitude` (WMO lapse-rate rule)
  and sets bit 8192 where a band contains it (common in winter in the
  2-8.9 km band). omega-hat/f above
  `max_frequency_ratio` (10) is flagged (bit 256), not removed. Sonde Ep is
  the variance form, half the amplitude form of limb and swath records for
  one sinusoid.
- `"zink01"` ([Zink & Vincent 2001](https://doi.org/10.1029/2000JD900847)) finds packets as maxima of Morlet wavelet
  power in u and v above 12 km, reconstructs u, v and T over each packet,
  and gives the same quantities as `"sonde_bands"` per packet, plus its
  height, extent and peak power. Empty packet slots are flagged
  `not_analysed`. Upward packets: `upward_fraction > 0.5` (the sign of
  Stokes Q). Thresholds are the paper's; see [C-R12](theory.md).

- `analyse_waves` is signal processing only: wavenumbers as measured
  (1/wavelength, km^-1), no rotation or upward-propagation flip.
  `wave_parameters` adds the physics from whatever inputs the records hold,
  using N from the background, g 9.81, and pressure and density from the
  data, each replaceable by a number or array.
- Swaths are transformed as given, each unbroken along-track segment in one pass
  (a whole IASI day can be one segment), and share `n_scales` (1000) over it. Loop over
  granules, e.g. `d3.isel(along_track=d3["granule"].values == 5)`; segments over
  10,000 km warn. `swath_3d` and `swath_2d` use up to 8 cores and 2 GB for batches of
  scales: set `n_batches=1` when running several copies at once (same results).
- `engine="juwavelet"` (`limb_1d`, `limb_pairs` only) is about 1.6x faster
  than ndst, mostly from its coarser default wavelengths (`dj=1/8` octave): a
  wave between two of them can be up to 4 % off in amplitude and wavenumber. At
  the same wavelengths the two agree to 0.1 %. Separate install
  (AGPL-3.0-or-later), in the clone: `uv sync --extra dev --extra juwavelet`.
  <a id="juwavelet"></a>If you use it, cite:
  - Paper: Ungermann, J. and Reichert, R.: [JuWavelet - continuous wavelet
    transform and S transform for wave analysis](https://doi.org/10.5194/gmd-18-8613-2025),
    Geosci. Model Dev., 18, 8613-8626, 2025.
  - Code: Ungermann, J.: [JuWavelet (v01.03.00)](https://doi.org/10.5281/zenodo.16962346),
    Zenodo, 2025; repository
    <https://jugit.fz-juelich.de/j.ungermann/juwavelet> (FZ Jülich GitLab; no
    official GitHub mirror found). curate pins commit `28fa506`, newer than
    v01.03.00, so give that commit too.
- `matlab_compat=True` in `analyse_waves` and `wave_parameters` restores the
  analysis choices of the group's MATLAB (`gwanalyse_limb`,
  `gwanalyse_airs_3d`) marked in their docstrings; in `wave_parameters` also
  MATLAB's single centre-line bearing, wrong by up to 40 degrees at swath
  edges at high latitude. `matlab_compat=False` is the clean set. It does not
  undo changes earlier in the chain (loaders, gridding, planetary-wave fits:
  [matlab_differences.md](matlab_differences.md)), nor ndst's correction of
  the MATLAB S-transform, so swath results match MATLAB only approximately
  ([validation.md](validation.md)).
- Two amplitudes: decide whether a wave is present with `amplitude_voice`,
  not `amplitude_boosted` ([formats.md](formats.md), "Wave outputs").
  `wave_parameters(..., amplitude="boosted")` (`limb_1d`, swaths, `grid_3dp1`, `grid_4dst`)
  uses the boosted one; energy and flux go as amplitude squared, so the
  choice matters.
- Nothing is set to NaN by a failed test: `wave_flag` is a bit mask.
  As MATLAB: `wp.amplitude_covarying.where(wp.wave_flag == 0)`.
- Levels (and, for swaths, every transformed axis) must be regular and
  ascending.

## Noise floor (preliminary)

The amplitude unrelated profiles reach by chance, after [Wright and Gille
(2013)](https://doi.org/10.1002/grl.50378), for `limb_pairs` waves:

```python
floor = gw.make_noise_floor(d, n_waves=1)            # d: a month or more of detrended limb profiles
w = gw.analyse_waves(d, "limb_pairs", n_waves=1)     # the same wave options
w = gw.apply_noise_floor(w, floor)                   # noise_percentile; wave_flag bits 64, 128
```

The floor is memory-hungry (pairs x levels x scales per window): restrict
the region and levels for a first try. Options:
`help(atmosgw.curate.analysis.noise_floor)`.

## Saving

```python
gw.to_netcdf(ds, "out.nc")              # validated first; times stay datetime64[us]
back = gw.load_netcdf("out.nc")
gw.to_netcdf(ds, "small.nc", pack=True) # lossy: temperatures to 0.01 K
gw.to_netcdf(params, "waves.nc")        # analyse_waves / wave_parameters output too
```

An existing file is an error unless `clobber=True`. `pack=True` rounds
latitude and longitude to 1e-7 degrees (unless already float32), while
`like=` compares native positions exactly. Native data reloaded from a
packed file therefore no longer match a gridding made before saving, and
`like=` refuses them: save native data with `pack=False` if you will use
`like=` on them. A gridded day of AIRS is about 0.6 GB.

## Things to know

- Limb data keep the files' type (mostly float64); nadir data are float32.
- GNSS files (`merged_ro_yyyy_ddd.nc`, made by `scripts/make_gnss_ro.py` from
  the AWS open data) hold one copy of each occultation, preferring a copy with
  per-level positions, then the finest native levels. Profiles placed at their
  reference point are flagged `position_estimated`.
- `detrend` and `analyse_waves` work in index, not distance: they rely on
  the gridders' regular spacing.
- Units are mostly not read from attributes. Values clearly in a wrong unit raise a
  ValueError (`wave_parameters`: N median below 0.005 or any value above 0.1
  rad/s, g, background temperature outside 100-500 K, p outside 1e-6-1100 hPa,
  density; `analyse_waves`,
  `detrend`: altitude above 1000, i.e. metres); subtler mistakes (distances
  in m, winds in km/h) are not caught. The bounds are Earth's: for another
  planet pass `check_units=False` to all three.
- A measurement is sampled wherever its geolocation is valid, whatever the
  observed temperature; the gridded model takes NaN from the points the
  loader removed (through the kept `pressure_flag`), not from other gaps in
  the observed values.
- `availability(ds, name)` (`from atmosgw.curate.data import availability`)
  says why an optional variable is absent; `validate(ds, ds.attrs["format"])`
  checks a Dataset.
