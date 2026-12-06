# Usage

One worked example per stage, then what could surprise you. Every option is
in the docstrings (`help(gw.load_limb_sounders)` and so on); formats, data
states and attributes are in [formats.md](formats.md); the files each loader
reads, and instrument caveats, in [instruments.md](instruments.md);
differences from MATLAB in [matlab_differences.md](matlab_differences.md).

## The pipeline

```python
import atmosgw as gw

obs = gw.load_limb_sounders("2020-01-20", "SABER", saber_los=True)  # native levels
model = gw.sample_model(obs, gw.open_era5(obs), "saber")            # where SABER measured
obs_g = gw.grid_limb_sounders(obs)                                   # 18-60 km every 0.5 km
model_g = gw.grid_limb_sounders(model, like=obs_g)                   # exactly as obs_g

for ds in (obs_g, model_g):
    d = gw.detrend(ds, fill_nan="zero", fill_ends=True)
    waves = gw.analyse_waves(d, "limb_1d")
    params = gw.wave_parameters(waves, d)
```

Loaders (`load_*`) return the data as measured, on native levels and pixels,
with bad points removed and flagged; they never grid. Gridders (`grid_*`,
named after the loaders) put them on regular grids, which `detrend` and
`analyse_waves` require.

| Loader | Gridder | Format, dims |
|---|---|---|
| `load_limb_sounders` | `grid_limb_sounders` | profile (profile, level) |
| `load_nadir_sounders` | `grid_nadir_sounders` | swath (along_track, cross_track, level) |
| `load_time_height` | `grid_time_height` (preliminary) | time_height (time, level) |
| `load_trajectories` | `grid_trajectories` (preliminary) | trajectory (flight, sample) |

## Times

Every loader takes `time_range` as one time or `[start, end]` (ISO strings,
`datetime64` or `datetime`; both ends included) and `time_handling`:

| `time_range` | `"fuzzy"` (default) | `"generous"` | `"strict"` |
|---|---|---|---|
| `"2007-01-01"` | 1 Jan | 1 Jan | 1 Jan 00:00 only |
| `["2007-01-01T06:00", "2007-01-01T12:00"]` | 06:00-12:00 | 1 Jan | 06:00-12:00 |
| `["2007-01-01", "2007-01-02"]` | 1 and 2 Jan | 1 and 2 Jan | 1 Jan 00:00 to 2 Jan 00:00 |

So `["2007-01-01", "2007-01-02"]` is two days. Nothing is split: profiles
and granules are selected by their mean time, flights by their start time.
MATLAB datenums are refused (convert with
`atmosgw.curate.matlab_time.datenum_to_datetime`), and so are impossible
dates such as "2022-01-34".

## Loading

```python
import numpy as np

# limb: (profile, level) on each profile's own heights
ds = gw.load_limb_sounders("2007-01-01", "HIRDLS", height_range=(20, 80))
ds = gw.load_limb_sounders("2007-01-01", "SABER", lat_range=(-30, 30), file_source=True)
ds = gw.load_limb_sounders("2007-01-01", "HIRDLS", hindley_pws=True)  # planetary-wave filtered

# nadir: native pixels; AIRS and IASI 3-D keep 20-60 km by default
ds = gw.load_nadir_sounders(["2007-01-01T00:00", "2007-01-01T02:00"], "AIRS")
ds = gw.load_nadir_sounders(None, "AIRS", granules=[("2007-01-01", 5)])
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
  with any level in the box, nadir keeps along-track rows with any pixel in
  it.
- MLS heights default to `mls_height="gph"` (the ML2GPH product); this
  changes temperatures at fixed heights by an rms of 1-6 K between 20 and
  60 km compared with the standard-atmosphere heights,
  `mls_height="pressure"`.
- Aeolus gives winds (`hlos_wind`), mostly below 18 km, so grid it with your
  own `height_scale`, e.g. `np.arange(0, 25.5, 0.5)`.
- Nadir swaths are split into `segment`s at time gaps (AIRS 180 s; IASI and
  CrIS 12 s, so one missing scan splits); each segment is gridded on its own.
  IASI has an outlier screen on by default (`screen="rolling"`).
- ALOMAR rows can share a time stamp (about 29 % of the archive), so
  aligning on `time` with another Dataset fails; `grid_time_height` averages
  them.
- Model output in an instrument's layout (e.g. SWANS) loads with
  `load_limb_sounders(..., "Sampler", sample_path=..., sampled_from=...)` or
  `load_nadir_sounders(..., "AIRS", file_path=..., sampled_from=...)`.
- `ds.attrs` record the load: `options`, `files_read`,
  `source_versions`, `multiple_matches`, the package version.

## Gridding

```python
obs_g = gw.grid_limb_sounders(obs)                          # 18-60 km every 0.5 km
obs_g = gw.grid_limb_sounders(obs, height_scale=np.arange(20, 100.5, 1), dx=True)
airs_g = gw.grid_nadir_sounders(airs)                       # 90 x 135 per granule, 3 km levels
airs_g = gw.grid_nadir_sounders(airs, dx_cross=20, dx_along=20)
th = gw.grid_time_height(gw.load_time_height("2007-06-04", "ALOMAR"))   # 300 s bins
sondes = gw.grid_trajectories(gw.load_trajectories("2010-01-15", "DWDsondes"))
prof = gw.to_profiles(airs_g)        # gridded swath, time-height series or sondes -> profiles
```

- Every gridder writes a `gridding` attribute (JSON): every setting resolved
  to values, and a SHA-256 hash of the native positions and times.
- `like=gridded` reuses those settings exactly (no other gridding option
  may be given) and refuses input whose native hash differs. It guarantees
  the same grid and treatment; it does not guarantee the same valid data
  (see "Sampling models").
- `grid_nadir_sounders` fills gaps along track for IASI by default
  (`fill_gaps="linear"`, up to `fill_max_scans=5` rows; `"none"` to turn
  off), marking filled values `filled`. AIRS and CrIS are filled only if
  asked.
- The default nadir height grid starts at the input's lowest level, so a
  loader `height_range` shifts it; give vertical ranges to the gridder.
- `to_profiles` turns trajectories (radiosonde ascents, 0.05 km by default)
  and time-height series into profiles directly; swaths must be gridded
  first. Aircraft are refused.

## Sampling models

`sample_model(obs, model, characterisation)` returns what the instrument
would have seen: the model averaged over each measurement's weighting volume
(a 3-D Gaussian "blob"), in the observations' format, with `temperature`
(sampled), `temperature_simple` (the model at the measurement centre),
`on_grid_fraction`, `valid_weight_fraction` (no threshold applied: apply
your own) and the model times used.

```python
era5 = gw.open_era5(obs)                     # lazy; 137 levels, real surface pressure
model = gw.sample_model(obs, era5, "saber")

airs = gw.load_nadir_sounders(None, "AIRS", granules=[("2020-01-20", 100)])
model = gw.sample_model(airs, gw.open_era5(airs), "airs-3d")
model_g = gw.grid_nadir_sounders(model, like=gw.grid_nadir_sounders(airs))
```

- Point it at native observations: it samples where the instrument measured,
  and `like=` then grids the model as the observations. Gridded observations
  are also accepted and sampled at their grid points (the output keeps their
  `gridding`).
- Characterisations (in `characterisations/`; values and sources in
  [instruments.md](instruments.md)) are named by file stem or id:
  `"hirdls"`, `"saber"`, `"mls"`, `"gnss"`, `"airs-3d"`, `"airs-2d"`, or a
  path. Some need extra observation variables, and the error says which:
  HIRDLS `additional_vars=["ViewDirectionAtNominalAltitude"]`, MLS
  `["LineOfSightAngle"]`, GNSS `["Azim"]`, SABER `saber_los=True`. AIRS 2-D
  needs `channels=["4mu", "15mu_low", "15mu_high"]` (8mu has no kernel); its
  sampled value is a kernel average of kinetic temperature, named
  `temperature`, not a brightness temperature.
- Models: `open_era5`, `open_jawara`, `open_jra3q`, `open_merra2` (or
  `open_model("era5", ...)`) read daily files lazily from `path`, else the
  dataset folder under the data root; `time_range` may be the observations.
  For your own regular grid,
  `gw.from_dataset(ds, "temperature", time="time", level="plev", latitude="lat", longitude="lon")`;
  model levels with column-dependent pressure take
  `vertical=StoredPressure(ds["P"])`
  (`from atmosgw.sample.fields.vertical import StoredPressure`) or
  `HybridLevels`.
- `method="auto"` (default) picks the fastest valid method; all agree to
  rounding (`help(gw.sample_model)`).
- `time="nearest"` (default) or `"linear"`; a measurement outside the
  model's time span is not sampled (NaN, `not_computed`).
- `mode="matlab"` reproduces the MATLAB sampler node by node (limb, gridded
  field; slow); `open_era5(..., surface_pressure="matlab")` gives MATLAB's
  fixed-level ERA5.
- Blob node counts are chosen automatically to 0.01 K rms
  (`fine_grid_tolerance=(rms, largest)`, K). To choose once for many calls:
  `fine_grid, report = gw.choose_fine_grid(gw.make_plan(obs, "saber"), era5)`,
  then `sample_model(..., fine_grid=fine_grid)`; explicit counts are used
  unchecked.
- `memory_budget` (bytes, default 1 GiB) caps working memory; model fields
  are read lazily in blocks, so they may exceed memory.

Reusing weights for many fields on one grid:

```python
plan = gw.make_plan(obs, "saber")
table = gw.build_weights(plan, era5, fixed_mask=gw.mask_from_field(era5))
gw.save_weights(table, "saber_20200120_era5_weights.nc")    # includes the plan
table = gw.load_weights("saber_20200120_era5_weights.nc")
wind = gw.apply_weights(table, gw.open_era5(obs, variable="u"))
```

A table is tied to one plan and one model grid, and `apply_weights` checks
the grid. A `fixed_mask` wins over the field: a cell it marks invalid is
missing everywhere. Plans save and reload alone (`save_plan`, `load_plan`);
`sample_model(plan, model, None)` then needs no observation files.

**Same support.** `like=` does not make the valid data the same: the
observations can be NaN where the model has a value, and the reverse
(outside a regional model, above its top). Because `detrend` and
`analyse_waves` fill or zero NaN along whole rows, such differences change
the spectra beyond the points concerned, and masking the wave products
afterwards does not undo this. To compare on the same support, mask both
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

## Detrending

`detrend` adds `<var>_perturbation` and `<var>_background` (float32, with
flags) to a gridded Dataset; native data are refused. The method follows the
data: Savitzky-Golay in height (18 km, order 2; 5 km for radiosondes) for
profiles and time-height series, a 4th-order polynomial across track for
swaths, `"hindley23"` for planetary-wave-filtered profiles. Every number is
an option (`help(atmosgw.curate.analysis.detrend)`).

```python
out = gw.detrend(obs_g)                                # defaults
out = gw.detrend(obs_g, length_km=10, order=3)
out = gw.detrend(airs_g, steps=[("smooth", {"size": {"cross_track": 3, "along_track": 3}}),
                                "polynomial"])
out = gw.detrend(gw.to_profiles(gw.load_trajectories("2010-01-15", "DWDsondes")))
out = gw.detrend(obs_g, skip_nan=True)                 # fits use the values present
out = gw.detrend(obs_g, fill_nan="zero", fill_ends=True)  # as MATLAB before its S-transform
```

- By default NaN spread as in MATLAB: one NaN removes half a Savitzky-Golay
  frame either side, and a polynomial row with any NaN is NaN. Values the
  input had but the output could not compute are `not_computed`.
- The S-transform cannot take NaN: use `fill_nan` (`"zero"` or
  `"linear"`) before `analyse_waves`. Filled values are flagged `filled`.
- The tropopause kink mask is off by default (its finding rule also fires
  on gravity waves); give `tropopause_kink_km=` or
  `mask_tropopause_kink=True`. A `TropopauseKinkWarning` says when data
  below 15 km are left unmasked.
- The chain and every option are recorded in each output variable's
  `detrending` attribute.

## Waves and parameters (preliminary)

```python
d = gw.detrend(obs_g, fill_nan="zero", fill_ends=True)
w1 = gw.analyse_waves(d, "limb_1d")                   # dominant wave per (profile, level)
wp = gw.analyse_waves(d, "limb_pairs")                # adjacent profiles, on a pair dimension
d3 = gw.detrend(airs_g, fill_nan="zero", fill_ends=True)
w3 = gw.analyse_waves(d3, "swath_3d")                 # also "swath_2dp1", "swath_2d"
p = gw.wave_parameters(w3, d3)                        # wavelengths, direction, Ep, momentum flux
p = gw.wave_parameters(w3, d3, amplitude="boosted")
```

- `analyse_waves` is signal processing only: wavenumbers as measured
  (1/wavelength, km^-1), no rotation or upward-propagation flip.
  `wave_parameters` adds the physics, using placeholder N (0.02 s^-1), g,
  pressure and density, each replaceable by a number or array.
- `options="legacy"` reproduces the group's MATLAB analyses
  (`gwanalyse_limb`, `gwanalyse_airs_3d`); `options="default"` is the clean
  set. In `wave_parameters`, `"legacy"` also restores MATLAB's single
  centre-line bearing, wrong by up to 40 degrees at swath edges at high
  latitude.
- Two amplitudes: `amplitude_voice` (the chosen voice, unboosted; use it to
  decide whether a wave is present) and `amplitude_boosted` (nearer the
  amplitude of an isolated wave, but partly the envelope of everything in
  the row). Energy and flux go as amplitude squared, so the choice matters.
- Nothing is set to NaN by a failed test: `wave_flag` is a bit mask.
  As MATLAB: `wp.amplitude_covarying.where(wp.wave_flag == 0)`.
- Levels (and, for swaths, every transformed axis) must be regular and
  ascending.

## Noise floor (preliminary)

The amplitude unrelated profiles reach by chance, after Wright and Gille
(2013), for `limb_pairs` waves:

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
```

An existing file is an error unless `clobber=True`. Packing rounds positions,
so a packed native file fails `like=`'s hash: save native data unpacked if
they will be gridded with `like=`. A gridded day of AIRS is about 0.6 GB.

## Things to know

- Limb data keep the files' type (mostly float64); nadir data are float32.
- GNSS merged files hold the same occultation from several centres; one copy
  is returned (`keep_duplicate_occultations=True` for all).
- `detrend` and `analyse_waves` work in index, not distance: they rely on
  the gridders' regular spacing.
- A measurement is sampled wherever its geolocation is valid, whatever the
  observed temperature; the gridded model takes NaN from the points the
  loader removed (through the kept `pressure_flag`), not from other gaps in
  the observed values.
- `availability(ds, name)` (`from atmosgw.curate.data import availability`)
  says why an optional variable is absent; `validate(ds, ds.attrs["format"])`
  checks a Dataset.
