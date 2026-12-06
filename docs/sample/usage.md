# Usage

`atmosgw.sample` takes a model field and an instrument's observation geometry and returns what the instrument would have seen, as a "profile" `xarray.Dataset` that `atmosgw.curate` can detrend and analyse like real data. Instrument numbers come from a characterisation file (`docs/sample/characterisations.md`).

Quick start, SABER on ERA5:

```python
obs = load_limb_sounders("2020-01-20", "SABER", saber_los=True)  # native levels
obs_g = grid_limb_sounders(obs)                                   # 18-60 km, 0.5 km
model_g = grid_limb_sounders(sample_model(obs, open_era5(obs), "saber"), like=obs_g)
waves = analyse_waves(detrend(model_g), "limb_1d")
```

The model is sampled at the native levels, where the instrument measured, then gridded with exactly the settings the observations were gridded with (`atmosgw.curate.grid.grid_limb_sounders`), so any smoothing by the gridding is common to both. `like=` refuses a model whose latitude, longitude, time and altitude are not the observations' native ones. The kept `pressure_flag` carries only the observations' "no value" states and `derived` (estimated pressures stay flagged), so the gridded model is NaN where points the loader removed reach the grid, but does not inherit the observations' other qualifiers (`a_priori_dominated`, `filled` ...). `detrend` needs gridded data.

What `like=` guarantees, and what it does not:

- Guaranteed: the same native geolocation (latitude, longitude, time, altitude: a hash, else refused) and the same gridding settings (grid, interpolation, filling), so both are gridded identically. The loader's settings are not re-applied to the model: points the loader removed are not sampled (limb: their geolocation is NaN) and their states spread to the gridded model through the kept `pressure_flag` (limb only).
- Not guaranteed: the same valid data. The observations can be NaN where the model has a value (e.g. a temperature fill value at a point whose geolocation and pressure are valid; for swaths nothing from the observed temperature masks the model), and the model NaN where the observations have a value (outside a regional model, above its top). Nor the same later processing: that is up to the calls you make.

Differences in valid data are not confined to the points that differ: `detrend` fills NaN with zeros before the transform and `analyse_waves` zeroes NaN across the whole segment it transforms, so they change the spectrum along the whole row, and wide background fits spread them further. Masking the wave products afterwards does not undo this. For comparisons that need the same support, mask both gridded datasets before `detrend`, keeping values and flags consistent:

```python
import numpy as np
from atmosgw.curate.data import states

name = "temperature"  # (2-D swaths: the observations' brightness_temperature)
gone = np.isnan(obs_g[name].values) | np.isnan(model_g["temperature"].values)
no_value_bits = sum(s.bit for s in states.STATES if s.no_value)
for ds, var in ((obs_g, name), (model_g, "temperature")):
    ds[var] = ds[var].where(~gone)
    flag = ds[f"{var}_flag"].values.copy()
    flag[gone] &= no_value_bits  # (qualifiers such as derived or filled cleared)
    states.set_state(flag, gone & ~states.no_value_mask(flag), "missing")
    ds[f"{var}_flag"] = ds[f"{var}_flag"].copy(data=flag)
    if f"{var}_uncertainty" in ds:  # (the format: NaN where the value is)
        ds[f"{var}_uncertainty"] = ds[f"{var}_uncertainty"].where(~gone)
```

Independent masks are kept by default, since each is meaningful on its own. Apply the same mask to `temperature_simple` if you use it.

Units and conventions: characterisation widths are FWHM in km; the sampler's Gaussians use sigma = FWHM / 2.3548 (`docs/sample/theory/relations.md`, S-R3; the MATLAB-matching mode MATLAB's 2.355). Altitudes and vertical distances are US Standard Atmosphere km (`docs/sample/quirks.md`, K5); pressures hPa. `horizontal_viewing_angle` (alpha) is the bearing of the blob's +X axis, degrees clockwise from north; `vertical_viewing_angle` (beta) is from the local downward vertical (90 for limb sounders, the zenith angle at the footprint for AIRS). `model_time_offset_seconds` is model minus observation. Positions and times are the observations' own, in the `atmosgw-curate` format. Other places point here or to `docs/sample/theory/relations.md` ("Conventions").

Main calls:

- `sample_model(obs, model, characterisation)`: the whole job. `obs` comes from `load_limb_sounders`, native levels (AIRS: `load_nadir_sounders`, below) (HIRDLS needs `additional_vars=["ViewDirectionAtNominalAltitude"]`, MLS `additional_vars=["LineOfSightAngle"]`, GNSS `additional_vars=["Azim"]`); levels padded with NaN and points the loader removed are not sampled. `model` is a `GriddedField`; `characterisation` is an id, name or path.
- `method` is `"direct"`, `"factored"`, `"column"` (AIRS), `"table"` or `"auto"` (the default); all agree to rounding.
- `make_plan`, `sample_direct`, `sample_factored`, `sample_column`: the steps behind it.
- `build_weights(plan, field)`, `apply_weights(table, field)`: build weights once per grid, apply to many fields.
- `save_plan`, `load_plan`, `save_weights`, `load_weights`: see "Saving plans and weight tables".
- `open_model`, `open_era5`, ..., `from_dataset`: lazy model files; `choose_fine_grid(plan, field)`: see "Things to know".

The output is in the observations' native profile format and keeps their geolocation, times, pressure (with its flag, whose states the gridder gives the gridded model as it gives them to `obs_g`) and source indices, and adds:

- `temperature`: the sampled value (state `derived`; `not_computed` where NaN).
- `temperature_simple`: the model at the measurement centre, no blob (WH2018's single-point approximation).
- `on_grid_fraction`, `valid_weight_fraction` (no threshold applied: apply your own).
- `model_time`, `model_time_offset_seconds`, `horizontal_viewing_angle`.

Gridding these diagnostics (`grid_limb_sounders`, `grid_nadir_sounders`): `model_time`, `model_time_offset_seconds` and the viewing angles take the nearest native value (a time step and its offset stay paired; angles are not blended across 0/360). The weight fractions (limb) take the smaller of the two native values either side, or the native value where a grid height coincides with a native level, so that a threshold on them is conservative; for swaths they are interpolated linearly, as `temperature`.

Time coverage (`time="nearest"`): a measurement more than half the first model interval before the first step, or half the last interval after the last step, is not sampled (NaN, `not_computed`). A model with one time step is a snapshot used for every measurement, with one warning per call if any measurement time differs from it. `time="linear"` samples only within the model's steps. The MATLAB-matching mode keeps MATLAB's rule (the nearest step, however far).

Load attributes (`source`, `files_read`, ...) describe the sampled data; the originals are kept as `observation_source`, `observation_files_read`, and so on. Measurements are sampled wherever their geolocation is valid, whatever the observed temperature (`docs/sample/quirks.md`, K3).

## AIRS (nadir sounders)

Native swaths in, native swaths out:

```python
obs = load_nadir_sounders(None, "AIRS", product="3d", granules=[("2020-01-20", 100)])
obs_g = grid_nadir_sounders(obs)
model_g = grid_nadir_sounders(sample_model(obs, open_era5(obs), "airs-3d"), like=obs_g)
```

- `"airs-3d"`: retrieved temperature on levels; `"airs-2d"`: the channel groups 4mu, 15mu_low, 15mu_high. 8mu has no kernel: load the others with `load_nadir_sounders(..., product="2d", channels=["4mu", "15mu_low", "15mu_high"])`.
- The output keeps the swath's dimensions, positions, times, granules and segments, so `like=` accepts it. The sampled value is `temperature` on levels (3-D) or channels (2-D: a kernel average of kinetic temperature, not a radiative-transfer brightness temperature). Times and viewing angles are per footprint; `temperature_simple` and the weight fractions are on the levels or channels.
- Geometry (`nadir` module): `horizontal_viewing_angle` points across track away from the satellite, `vertical_viewing_angle` is the zenith angle at the footprint (up to 56.9 degrees). Nodes at height z lie on the straight line of sight from the footprint towards the satellite. Footprints are 13.5 km at nadir and grow with slant range to 22.3 km along track x 40.9 km across at the edge.
- Vertical: one altitude grid for every measurement (`[sampling]` `altitude_range_km`, `fine_grid[2]` nodes; 0-100 km every 0.5 km). 3-D: a Gaussian whose FWHM is the resolution table's at the footprint's latitude and day of year (bilinear, so no steps at the table's 10-degree cell edges; MATLAB takes the nearest cell) and day/night, linear in altitude; levels outside 15-63 km are not sampled, and the table's widths below 20 km are huge (321 km at 15 km); the loader's default 3-D range, 20-60 km, matches MATLAB (`height_range=(0, np.inf)` loads every level). 2-D: the regional kernels blended per footprint (`airs_resolution.m` format 4); the centre is the kernel's median height.
- Methods: `"column"` (the slant-column method; what `method="auto"` uses) and `"direct"`; they agree to rounding (1e-11 K). The direct method interpolates every node of every measurement. The column method averages each footprint's slanted horizontal nodes once at each altitude of the shared grid; each level or channel is then a weighted 1-D sum of that column with its own vertical weights. Missing data, the centre rule, the weight fractions and both time options give the same results as in the direct method. "factored", "table" and `mode="matlab"` raise `NotImplementedError` for nadir plans; the column method refuses limb plans.
- Node counts are chosen automatically (`fine_grid_tolerance`, as for limb sounders), checked with the column method on a subsample of footprints; the characterisation's 9 x 9 x 201 is the start. Cost at those start counts on ERA5, 2020-01-20 granule 100 (4 threads, `memory_budget` 2 GiB): column method 2.7 min per 3-D granule, 1.8 min per 2-D granule, about 1 GiB; the direct method 15 and 7 min (`docs/sample/validation.md`).

## How this maps onto Wright and Hindley (2018)

The names follow Wright and Hindley (2018, ACP 18, 13703; "WH2018"), Appendix A and Fig. A1, which divide the sampler into an observation import function (OIF), a model import function (MIF) and the core.

| WH2018 (Fig. A1) | Here |
|---|---|
| OIF, A.i: load original data | `atmosgw.curate.obs.load_limb_sounders`, native levels (not part of this package); the sampled model is gridded afterwards with `atmosgw.curate.grid.grid_limb_sounders(..., like=obs_g)` |
| OIF, A.ii: θ, φ, p, α, β of each point | `make_plan`: `longitude`, `latitude`, `pressure`, `horizontal_viewing_angle` (α, clockwise from north), `vertical_viewing_angle` (β, from the local downward vertical: 90 for limb sounders) |
| OIF, A.iii: weighting parameters in x, y, p | `make_plan`: `sigma_x`, `sigma_y`, `sigma_z` (km) from the characterisation file's `along`, `across`, `vertical` FWHM |
| MIF, B.i-B.ii: load model output, interpolant | `open_model`, `open_era5`, ..., `from_dataset`: a `GriddedField`, read in blocks and interpolated where needed |
| Core, C.i-C.ii: fine grid in x, y, p around the measurement | the blob template: `fine_grid` points (counts in x, y, z) within `extent_sigma` (4) standard deviations |
| Core, C.iii-C.iv: weights in x, y, p, combined into a 3-D volume | the product of three Gaussian weights |
| Core, C.v: points needed to reach ΣW = 0.99 | not done: every point is kept (`docs/sample/quirks.md`, Q1) |
| Core, C.vi: rotate to horizontal viewing angle α | `place_nodes` |
| Core, C.vii: rotate to vertical viewing angle β | limb: none; AIRS: a shear along the line of sight instead of the rotation (`docs/sample/quirks.md`, P3, P4) |
| Core, C.viii-C.x: to θ, φ, p, interpolate, multiply by weight and sum | the direct method (the factored method, the weight table and, for AIRS, the column method give the same sum) |
| "synthetic measurement" (A3.3) | `temperature` in the output |
| single-point approximation, SPA (Sect. 5, App. C); ΔT_SPA | `temperature_simple`; ΔT_SPA = `temperature` - `temperature_simple` |

Here the fine grid is set by counts out to `extent_sigma`, with z in height, not by WH2018's spacings out to 3 standard deviations in pressure. WH2018 interpolates linearly in time; the default here is the nearest model step, and `time="linear"` gives the paper's choice.

## Worked example

This runs as it stands (synthetic observations and model; a few seconds). In practice the observations come from `load_limb_sounders` and the model from `GriddedField.from_dataset`.

```python
import numpy as np
import xarray as xr

from atmosgw import (
    PlaneWave,
    analyse_waves,
    apply_weights,
    build_weights,
    detrend,
    field_on_grid,
    grid_limb_sounders,
    make_plan,
    sample_model,
    synthetic_field,
)
from atmosgw.curate.atmosphere import height_to_pressure
from atmosgw.curate.data import states, validate
from atmosgw.curate.data.formats import FORMATS

# 1. Observations: a minimal valid "profile" Dataset (in practice: the native
#    output of atmosgw.curate.obs.load_limb_sounders, loaded with
#    additional_vars=["ViewDirectionAtNominalAltitude"] for HIRDLS).
dims = ("profile", "level")
height = np.arange(18.0, 60.1, 0.5)
shape = (5, height.size)
ds = xr.Dataset({
    "latitude": (dims, np.full(shape, 50.0) + np.arange(5)[:, None] * 0.9,
                 {"units": "degrees_north"}),
    "longitude": (dims, np.full(shape, 10.0), {"units": "degrees_east"}),
    "time": (dims, np.full(shape, np.datetime64("2007-01-01T12:00", "us"))),
    "altitude": (dims, np.broadcast_to(height, shape).copy(), {"units": "km"}),
    "pressure": (dims, np.broadcast_to(height_to_pressure(height), shape).copy(),
                 {"units": "hPa", "origin": "derived",
                  "ancillary_variables": "pressure_flag"}),
    "pressure_flag": (dims, states.new_flags(shape), states.flag_attrs()),
    "temperature": (dims, np.full(shape, 220.0, dtype=np.float32),
                    {"units": "K", "origin": "retrieved",
                     "ancillary_variables": "temperature_flag"}),
    "temperature_flag": (dims, states.new_flags(shape), states.flag_attrs()),
    "ViewDirectionAtNominalAltitude": (dims, np.full(shape, 60.0)),
})
missing = [n for n, v in FORMATS["profile"]["variables"].items()
           if v.get("tracked") and n not in ds.variables]
ds.attrs = {a: "" for a in FORMATS["profile"]["attrs"]}
ds.attrs.update(
    format="profile", format_version=3, instrument="HIRDLS", product="temperature",
    data="raw", characterisation="HIRDLS-placeholder/0",
    availability=states.format_availability(
        {**{n: "not_requested" for n in missing},
         "temperature_uncertainty": "not_provided",
         "pressure_uncertainty": "not_provided"}))
validate(ds, "profile")

# 2. A model: a global 2.5 degree field, 1 km levels, background plus a wave
#    (here analytic; in practice GriddedField.from_dataset(model_dataset)).
wave = PlaneWave(amplitude=3.0, kx=0.0, ky=0.0, m=2 * np.pi / 10.0, phase=0.4,
                 lat0=50.0, lon0=10.0, z0=40.0)  # a 10 km vertical wave
analytic = synthetic_field([wave], background=lambda z: 250.0 - 0.5 * z)
field = field_on_grid(analytic, np.arange(0.0, 360.0, 2.5),
                      np.arange(-90.0, 90.1, 2.5),
                      height_to_pressure(np.arange(0.0, 80.1, 1.0)))

# 3. Sample it as HIRDLS would see it ("auto" uses the factored method for a
#    gridded field), grid it as the observations, then analyse it like real data.
sampled = sample_model(ds, field, "HIRDLS-TEMPERATURE-gaussian/2", method="auto")
validate(sampled, "profile")
gridded = grid_limb_sounders(sampled, like=grid_limb_sounders(ds))
waves = analyse_waves(detrend(gridded, fill_nan="zero", fill_ends=True), "limb_1d")
control = gridded.assign(temperature=gridded["temperature_simple"])
waves_point = analyse_waves(detrend(control, fill_nan="zero", fill_ends=True),
                            "limb_1d")
inner = (gridded["altitude"].values[2] > 30) & (gridded["altitude"].values[2] < 48)
ratio = (waves["amplitude_voice"].values[2][inner]
         / waves_point["amplitude_voice"].values[2][inner])
print(f"amplitude kept by the 1 km blob: {ratio.mean():.3f} "
      f"(Gaussian prediction {np.exp(-0.5 * (2 * np.pi / 10 * 1 / 2.3548) ** 2):.3f})")

# 4. Reusing the weights: build a table once for a grid, apply to many fields.
plan = make_plan(ds, "HIRDLS-TEMPERATURE-gaussian/2")
table = build_weights(plan, field)
again = apply_weights(table, field)  # a second model on the same grid works too
print(table.counts, f"{table.nbytes / 1e6:.1f} MB")
print(float(np.nanmax(np.abs(again["temperature"] - sampled["temperature"].values))))
```

Printed output:

```
amplitude kept by the 1 km blob: 0.958 (Gaussian prediction 0.965)
{'not sampled': 0, 'separable': 425, 'exception': 0, 'unsupported': 0} 0.1 MB
7.5452105647855205e-06
```

The levels here are already the default grid, so gridding changes no value. The 0.958 is below the prediction because linear interpolation in log pressure between 1 km levels slightly damps a 10 km wave. The last number is float32 rounding.

## MATLAB-matching mode

To compare with the MATLAB sampler (Model-Sampling, commit 9e2c32b), use `mode="matlab"`. It reproduces MATLAB node by node, slowly, and needs a `GriddedField` and limb geometry (`docs/sample/quirks.md`, "MATLAB-matching mode").

```python
sampled = sample_model(obs, field, "HIRDLS-TEMPERATURE-gaussian/2", mode="matlab")
```

- `fine_spacing` (km along, km across, decades of pressure) defaults to the instrument's entry of `matlab.FINE_SPACINGS` (HIRDLS, SABER: (10, 2, 1/80)); other instruments (MLS) must give it. Use `fine_spacing="limb_regions"` for the merged-limb references.
- `blob_scale` (3) and `min_signal` (0.97) are MATLAB's `BlobScale` and `MinSignal`; sigma = FWHM / 2.355.
- `method`, `fine_grid`, `extent_sigma` and `time` are ignored.

The steps are separate functions, in MATLAB's order, for checking against its saved arrays:

```python
from atmosgw.sample import matlab

track = matlab.read_track("track_HIRDLS_733043.mat")
model = matlab.prepare_model(lon, lat, pressure_hpa, datenum, t)  # t: [time, lon, lat, prs]
x, y, prs, w = matlab.blob(log10_prs, weight_x, weight_y, weight_z, (10, 2, 1 / 80))
kept, weights = matlab.thin(w)  # kept + 1 is MATLAB's Points
result = matlab.sample_track(track, model=model, fine_spacing="HIRDLS", keep_nodes=True)
```

## Memory budget and lazy fields

`memory_budget` (bytes, default 1 GiB) caps the incremental working memory; batches shrink to fit, and a single measurement that does not fit raises `MemoryBudgetError`.

A `GriddedField` reads its values lazily in blocks, so the model may exceed memory. Give a NumPy array, a netCDF4 variable, an `xarray.DataArray` on a file, or any object with `shape`, `dtype` and slicing. `axes=` names the stored axes (default `("time", "level", "latitude", "longitude")`).

```python
field = GriddedField.from_dataset(xr.open_dataset(path))  # lazy; dims longitude, latitude, pressure (hPa)
sampled = sample_model(obs, field, "HIRDLS-TEMPERATURE-gaussian/2", memory_budget=2 * 2**30)
```

## Reading model files

`open_model(name, time_range, *, path=None, **options)` (or `open_era5`, `open_jawara`, `open_jra3q`, `open_merra2`) opens daily files lazily as a `GriddedField`. `time_range` is `(first, last)` (datetime64) or the observations or a plan. A missing day raises `FileNotFoundError`. The folder is `path`, else `atmosgw.curate.paths.dataset_dir(name)`, else the data root (`ATMOSGW_DATA` or the settings' `data_dir`) plus `ERA5`, `JAWARA/regular`, `JRA-3Q/regular` or `MERRA2`.

```python
from atmosgw import open_era5, open_jawara, open_jra3q, open_merra2, sample_model

era5 = open_era5(obs)                         # 137 levels, real surface pressure
era5_matlab = open_era5(obs, surface_pressure="matlab")  # MATLAB's fixed levels
wind = open_era5(obs, variable="u")           # same grid: reuse a table
jawara = open_jawara(obs)                     # hPa, hourly
jra3q = open_jra3q(obs)                       # Pa to hPa, 6-hourly
merra2 = open_merra2(obs)                     # 72 levels, file pressure PL
sampled = sample_model(obs, era5, "HIRDLS-TEMPERATURE-gaussian/2")
```

- **ERA5**: a file without `lnsp` raises an error suggesting `surface_pressure="matlab"` (levels fixed at ln ps = 11.06059, 636 hPa); `as_matlab_model(field)` then gives the MATLAB loader's arrays.
- **JAWARA, JRA-3Q**: `matlab_levels=True` drops the top and bottom level as the MATLAB loaders do (`docs/sample/quirks.md`).
- **MERRA-2**: a `StoredPressure` field using `PL`; fill value 1e15 becomes NaN.

For your own regular gridded dataset, name the dimensions in `from_dataset`:

```python
import xarray as xr
from atmosgw import from_dataset, sample_model

ds = xr.open_dataset("my_model.nc")   # temperature(time, plev, lat, lon), plev in hPa
field = from_dataset(ds, "temperature", time="time", level="plev",
                     latitude="lat", longitude="lon")
# model levels with stored pressure: vertical=StoredPressure(ds["P"]), level="lev"
sampled = sample_model(obs, field, "SABER-TEMPERATURE-gaussian/1")
```

## Hybrid levels and stored pressure

When level pressure depends on the column, give the field its vertical coordinate.

```python
from atmosgw.sample.fields import GriddedField, HybridLevels, StoredPressure

# p[k, column] = a[k] + b[k] * ps[column, time]
field = GriddedField(lon, lat, None, temperature, times,
                     vertical=HybridLevels(a, b, ps, log_surface_pressure=False,
                                           pressure_scale=1.0))
# pressure stored like the values
field = GriddedField(lon, lat, None, temperature, times,
                     vertical=StoredPressure(pressure))
```

- `pressure_scale` converts `a` and `ps` to hPa (0.01 for Pa); `log_surface_pressure=True` means ln(ps) is stored.
- A node outside the levels of a weighted column is missing, so `valid_weight_fraction` falls below `on_grid_fraction` near the surface.
- In a weight table, rows with b == 0 work on any surface pressure; the rest need the same one, else `ValueError`.

## Linear time

`time="linear"` (default `"nearest"`) blends the two model steps bracketing each observation by time fraction.

- A measurement outside the model's span, or missing at either step, gets NaN. A field without times raises `ValueError`.
- The output also has `model_time_before`, `model_time_after` and `model_time_fraction`; `model_time` and `model_time_offset_seconds` are then NaT and NaN.
- Blending smears the phase fronts of fast waves (`docs/sample/theory/relations.md`, S-R10): keep "nearest" unless model steps are close in time.

## Saving plans and weight tables

A plan (the observation geometry) and a weight table (one plan on one grid) save to netCDF-4 and reload bit for bit.

```python
from atmosgw import (
    apply_weights,
    build_weights,
    load_plan,
    load_weights,
    make_plan,
    sample_model,
    save_plan,
)

plan = make_plan(obs, "HIRDLS-TEMPERATURE-gaussian/2")
save_plan(plan, "hirdls_20070101_plan.nc")

# later, without the observation files:
plan = load_plan("hirdls_20070101_plan.nc")
sampled = sample_model(plan, era5, None)   # None: the plan's characterisation

table = build_weights(plan, era5)
table.save("hirdls_20070101_era5_weights.nc")   # or save_weights(table, path)
table = load_weights("hirdls_20070101_era5_weights.nc")
wind = apply_weights(table, open_era5(plan, variable="u"))
```

- `sample_model(plan, ...)` returns the same variables as with `obs`, except coordinates of other dimensions.
- A given `characterisation` must match the plan's id (and SHA-256 when known). `mode="matlab"` with a `track_offset` line of sight needs a plan made with `lon_mean="arithmetic"`.
- A table file includes its plan. `apply_weights` checks the grid and, for pressure-dependent rows, the surface pressure.

## Things to know

- A `GriddedField` has regular longitude and latitude axes; a global grid wraps in longitude, a regional one does not.
- A table is tied to one grid and one plan; pass `plan=` to `apply_weights` to confirm the plan. It takes a `GriddedField` only.
- A `fixed_mask` (from `mask_from_field(field)`, stored in the table) wins over the field: a cell it marks invalid is missing everywhere, even if the field is finite there.
- Fine-grid counts are chosen automatically (`fine_grid=None`) to within `fine_grid_tolerance=(rms, largest)` (K; default (0.01, 0.1)), for every instrument, limb and AIRS; a looser tolerance is faster. Choose once with `fine_grid, report = choose_fine_grid(plan, field)` and pass `fine_grid=fine_grid`; explicit counts are used unchecked. The estimate is not a guarantee for every measurement (`docs/sample/validation.md`).
