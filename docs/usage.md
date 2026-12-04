# Usage

`atmosgw.sample` takes a model field and an instrument's observation geometry and returns what the instrument would have seen: a "profile" `xarray.Dataset` that `atmosgw.curate` can detrend and analyse like real data. Instrument numbers (blob widths, line of sight) come from a characterisation file in `characterisations/` (`docs/characterisations.md`).

The shortest use, for SABER on ERA5:

```python
obs = load_limb_sounders("2020-01-20", "SABER", saber_los=True)
waves = analyse_waves(detrend(sample_model(obs, open_era5(obs), "saber")), "limb_1d")
```

`open_era5(obs)` takes the observations' time span; `"saber"` names the characterisation file.

Main calls:

- `sample_model(obs, model, characterisation)`: the whole job. `obs` comes from `load_limb_sounders` (HIRDLS needs `additional_vars=["ViewDirectionAtNominalAltitude"]`). `model` is a `GriddedField` (or an `xarray.Dataset` with `longitude`, `latitude`, `pressure` in hPa, `time`, `temperature`). `characterisation` is an id, name or path. `method` is `"direct"`, `"factored"`, `"table"` or `"auto"` (default: factored where valid, else direct); the results agree to rounding.
- `make_plan`, `sample_direct`, `sample_factored`: the steps behind it.
- `build_weights(plan, field)`, `apply_weights(table, field)`: build weights once for a grid, apply to many fields on it. `fixed_mask=mask_from_field(field)` marks cells missing at build time.
- `save_plan`, `load_plan`, `WeightTable.save` (or `save_weights`), `load_weights`: see "Saving plans and weight tables". `sample_model` also accepts a loaded plan instead of the observations.
- `open_model`, `open_era5`, ..., `from_dataset`: lazy model files ("Reading model files").
- `choose_fine_grid(plan, field)`: choose fine-grid counts once ("Things to know").

The output keeps the observations' geolocation, times, pressure and source indices, replaces `temperature` with the sampled value (state `derived`; `not_computed` where NaN), and adds `temperature_simple` (the model at the measurement centre, no blob: WH2018's single-point approximation), `on_grid_fraction`, `valid_weight_fraction`, `model_time`, `model_time_offset_seconds` and `horizontal_viewing_angle`. Load-description attributes (`source`, `files_read`, ...) describe the sampled data; the originals are kept as `observation_source`, `observation_files_read`, and so on. Measurements are sampled wherever their geolocation is valid, whether or not the observed temperature was (`docs/quirks.md`, K3). `valid_weight_fraction` has no threshold: apply your own.

## How this maps onto Wright and Hindley (2018)

The names follow Wright and Hindley (2018, ACP 18, 13703; "WH2018"), Appendix A and Fig. A1, which divide the sampler into an observation import function (OIF), a model import function (MIF) and the core.

| WH2018 (Fig. A1) | Here |
|---|---|
| OIF, A.i: load original data | `atmosgw.curate.obs.load_limb_sounders` (not part of this package) |
| OIF, A.ii: θ, φ, p, α, β of each point | `make_plan`: `longitude`, `latitude`, `pressure`, `horizontal_viewing_angle` (α, clockwise from north), `vertical_viewing_angle` (β, anticlockwise from nadir: 90 for limb sounders) |
| OIF, A.iii: weighting parameters in x, y, p | `make_plan`: `sigma_x`, `sigma_y`, `sigma_z` (km) from the characterisation file's `along`, `across`, `vertical` FWHM |
| MIF, B.i-B.ii: load model output, interpolant | `open_model`, `open_era5`, ..., `from_dataset`: a `GriddedField`, read in blocks and interpolated where needed |
| Core, C.i-C.ii: fine grid in x, y, p around the measurement | the blob template: `fine_grid` points (counts in x, y, z) within `extent_sigma` (4) standard deviations |
| Core, C.iii-C.iv: weights in x, y, p, combined into a 3-D volume | the product of three Gaussian weights |
| Core, C.v: points needed to reach ΣW = 0.99 | not done: every point is kept (`docs/quirks.md`, Q1) |
| Core, C.vi: rotate to horizontal viewing angle α | `place_nodes` |
| Core, C.vii: rotate to vertical viewing angle β | not implemented (limb sounders only; `docs/quirks.md`) |
| Core, C.viii-C.x: to θ, φ, p, interpolate, multiply by weight and sum | the direct method (the factored method and the weight table give the same sum) |
| "synthetic measurement" (A3.3) | `temperature` in the output |
| single-point approximation, SPA (Sect. 5, App. C); ΔT_SPA | `temperature_simple`; ΔT_SPA = `temperature` - `temperature_simple` |

Differences: WH2018's fine grid is set by spacings (Table A1) out to 3 standard deviations, with z in pressure; here it is set by counts (`fine_grid`, chosen automatically), out to `extent_sigma`, with z in height. The MATLAB-matching mode uses spacings (`fine_spacing`) as MATLAB does. WH2018 interpolates linearly in time (A2); the default here is the nearest model step, and `time="linear"` gives the paper's choice.

## Worked example

This runs as it stands (synthetic observations and model; about 10 s). In practice the observations come from `load_limb_sounders` and the model from `GriddedField.from_dataset`.

```python
import numpy as np
import xarray as xr

from atmosgw.curate.analysis import analyse_waves, detrend
from atmosgw.curate.atmosphere import height_to_pressure
from atmosgw.curate.data import states, validate
from atmosgw.curate.data.formats import FORMATS
from atmosgw.sample import (
    PlaneWave,
    apply_weights,
    build_weights,
    field_on_grid,
    make_plan,
    sample_model,
    synthetic_field,
)

# 1. Observations: a minimal valid "profile" Dataset (in practice: the output
#    of atmosgw.curate.obs.load_limb_sounders, loaded with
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
#    gridded field), then analyse it like real data.
sampled = sample_model(ds, field, "HIRDLS-TEMPERATURE-gaussian/2", method="auto")
validate(sampled, "profile")
waves = analyse_waves(detrend(sampled, fill_nan="zero", fill_ends=True), "limb_1d")
control = sampled.assign(temperature=sampled["temperature_simple"])
waves_point = analyse_waves(detrend(control, fill_nan="zero", fill_ends=True),
                            "limb_1d")
inner = (sampled["altitude"].values[2] > 30) & (sampled["altitude"].values[2] < 48)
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
amplitude kept by the 1 km blob: 0.957 (Gaussian prediction 0.965)
{'not sampled': 0, 'separable': 425, 'exception': 0, 'unsupported': 0} 0.1 MB
7.609213696468942e-06
```

The 0.957 is below the Gaussian prediction because the model's 1 km levels are interpolated linearly in log pressure, which slightly damps a 10 km wave (the point value and the blob value both include this); the last number is the float32 rounding of the stored temperature.

## MATLAB-matching mode

To compare with the MATLAB sampler (Model-Sampling, commit 9e2c32b), use `mode="matlab"`. It reproduces MATLAB node by node, slowly, and needs a `GriddedField` and limb geometry (`docs/quirks.md`, "MATLAB-matching mode"). `fine_spacing` (km along, km across, decades of pressure) defaults to MATLAB's HIRDLS/SABER entry (10, 2, 1/80); give `fine_spacing="limb_regions"` to compare with the merged-limb references. `blob_scale` (3) and `min_signal` (0.97) are MATLAB's `BlobScale` and `MinSignal`, and widths use MATLAB's sigma = FWHM / 2.355. `method`, `fine_grid`, `extent_sigma` and `time` are ignored.

```python
sampled = sample_model(obs, field, "HIRDLS-TEMPERATURE-gaussian/2", mode="matlab")
```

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

The sampling functions take `memory_budget` (bytes, default 1 GiB): the incremental working memory (node arrays, model blocks and their cache), not the plan, results, weight table or the model's own array. Work is batched and batches shrink to fit; a single measurement that does not fit raises `MemoryBudgetError`.

A `GriddedField` reads its values lazily in blocks, so the model may exceed memory. Give a NumPy array, a netCDF4 variable, an `xarray.DataArray` on a file, or any object with `shape`, `dtype` and slicing. `axes=` names the stored axes (default `("time", "level", "latitude", "longitude")`); latitude and level order and longitude range are handled. `field.read_block(...)` reads a block (missing values as NaN); `field.values(t)` reads a whole step (small fields only).

```python
field = GriddedField.from_dataset(xr.open_dataset(path))  # lazy
sampled = sample_model(obs, field, "HIRDLS-TEMPERATURE-gaussian/2", memory_budget=2 * 2**30)
```

## Reading model files

`open_model(name, time_range, *, path=None, **options)` (or `open_era5`, `open_jawara`, `open_jra3q`, `open_merra2`) opens daily model files lazily as a `GriddedField`. `time_range` is `(first, last)` (datetime64) or the observations or a plan; the field holds the model steps that bracket that span. A missing day raises `FileNotFoundError`. The folder is `path`, else `atmosgw.curate.paths.dataset_dir(name)` (`[datasets.<name>]` in the settings), else the settings' `data_dir` plus `ERA5`, `JAWARA/regular`, `JRA-3Q/regular` or `MERRA2`.

```python
from atmosgw.sample import open_era5, open_jawara, open_jra3q, open_merra2, sample_model

era5 = open_era5(obs)                         # 137 levels, real surface pressure
era5_matlab = open_era5(obs, surface_pressure="matlab")  # MATLAB's fixed levels
wind = open_era5(obs, variable="u")           # same grid: reuse a table
jawara = open_jawara(obs)                     # hPa, hourly
jra3q = open_jra3q(obs)                       # Pa to hPa, 6-hourly
merra2 = open_merra2(obs)                     # 72 levels, file pressure PL
sampled = sample_model(obs, era5, "HIRDLS-TEMPERATURE-gaussian/2")
```

- **ERA5**: old and new archive layouts are read. Full-level pressure is the mean of the half-level pressures A + B ps. A file without `lnsp` raises an error suggesting `surface_pressure="matlab"`, which fixes the levels at ln ps = 11.06059 (636 hPa); `as_matlab_model(field)` then gives the MATLAB loader's arrays for the matching mode.
- **JAWARA, JRA-3Q**: all levels are kept except those entirely missing at the first step. `matlab_levels=True` drops the top and bottom level as the MATLAB loaders do (`docs/quirks.md`).
- **MERRA-2**: a `StoredPressure` field using `PL`; fill value 1e15 becomes NaN.
- Every field has `description` and `files` saying what was opened.

For your own regular gridded dataset, name the dimensions in `from_dataset`:

```python
import xarray as xr
from atmosgw.sample import from_dataset, sample_model

ds = xr.open_dataset("my_model.nc")   # temperature(time, plev, lat, lon), plev in hPa
field = from_dataset(ds, "temperature", time="time", level="plev",
                     latitude="lat", longitude="lon")
# model levels with stored pressure: vertical=StoredPressure(ds["P"]), level="lev"
sampled = sample_model(obs, field, "SABER-TEMPERATURE-gaussian/1")
```

## Hybrid levels and stored pressure

When level pressure depends on the column, give the field its vertical coordinate. `a` and `ps` share a unit; `pressure_scale` converts to hPa (0.01 for Pa); `log_surface_pressure=True` means ln(ps) is stored. A node with no value in a weighted column (below the lowest level, above the top) is missing, so `valid_weight_fraction` falls below `on_grid_fraction` near the surface. A weight table's rows with b == 0 (the stratosphere) work on any surface pressure; the rest need the same surface pressure, else `ValueError`. The matching mode needs fixed levels.

```python
from atmosgw.sample import GriddedField, HybridLevels, StoredPressure

# p[k, column] = a[k] + b[k] * ps[column, time]
field = GriddedField(lon, lat, None, temperature, times,
                     vertical=HybridLevels(a, b, ps, log_surface_pressure=False,
                                           pressure_scale=1.0))
# pressure stored like the values
field = GriddedField(lon, lat, None, temperature, times,
                     vertical=StoredPressure(pressure))
```

## Linear time

`time="linear"` (default `"nearest"`; any method, `build_weights`, `sample_model`) samples the two model steps that bracket each observation and blends them by time fraction. A measurement outside the model's span, or missing at either step, gets NaN. The output has `model_time_before`, `model_time_after` and `model_time_fraction` (0 at the earlier step, 1 at the later); `model_time` and `model_time_offset_seconds` are NaT and NaN. A field without times raises `ValueError`. Linear blending smears the phase fronts of fast waves (`docs/theory/relations.md`, R10): keep "nearest" unless model steps are close in time.

## Saving plans and weight tables

A plan (the observation geometry) and a weight table (weights for one plan on one grid) save to netCDF-4 and reload bit for bit, so results are identical. They are for reloading with this package, not for exchange.

```python
from atmosgw.sample import (apply_weights, build_weights, load_plan, load_weights,
                            make_plan, sample_model, save_plan)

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

- `sample_model(plan, ...)` returns the same variables as `sample_model(obs, ...)`, except the observed temperature, its flag and coordinates of other dimensions. A plan lacking its `observation_` variables is refused.
- With a plan, `characterisation` may be `None` (the plan's id must be a file in `characterisations/` or a path). One that is given must match the plan's id and, when known, its SHA-256. `mode="matlab"` with a `track_offset` line of sight needs a plan made with `lon_mean="arithmetic"`.
- A table file includes its plan and, for `time="linear"`, the second step's table. `apply_weights` checks the grid, the surface pressure for dependent rows, and `plan=` if given.

## Things to know

- A `GriddedField` has regular longitude and latitude axes and fixed, hybrid or stored-pressure levels. A global grid wraps in longitude; a regional one does not.
- A table is tied to one grid and one plan (both checked by hash; pass `plan=` to `apply_weights` to confirm the plan). `apply_weights` takes a `GriddedField` only, because a bare array's layout cannot be checked.
- A `fixed_mask` is stored in the table and wins over the field: a cell it marks invalid is missing everywhere (stored rows, the direct-method fallback, `temperature_simple`) even if the field is finite there.
- Fine-grid counts are chosen automatically (`fine_grid=None`): a ~2 % subsample is refined until the quadrature error is within `fine_grid_tolerance` (0.01 K rms, 0.1 K largest), then reduced where safe (`coarsen_margin`, default 0.5). Counts are in `options["fine_grid_choice"]`. Choose once with `fine_grid, report = choose_fine_grid(plan, field)` and pass `fine_grid=fine_grid`; explicit counts are used unchecked. The estimate is not a guarantee for every measurement (`docs/validation.md`).
