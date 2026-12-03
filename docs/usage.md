# Usage

`atmosgw.sample` takes a model field and the geometry of an instrument's observations and returns what the instrument would have seen: a "profile" `xarray.Dataset` that `atmosgw.curate` can detrend and analyse like real data. The instrument's numbers (blob widths, how the line of sight is found) come from a characterisation file in `characterisations/`; see `docs/characterisations.md`.

Main calls:

- `sample_model(obs, model, characterisation)`: the whole job. `obs` is the instrument's observations (`load_limb_sounders`; HIRDLS needs `additional_vars=["ViewDirectionAtNominalAltitude"]`), `model` a `GriddedField` (or an `xarray.Dataset` with `longitude`, `latitude`, `pressure` in hPa, `time` and `temperature`), `characterisation` an id, name or path. `route` is `"direct"`, `"factored"` (a gridded model and limb geometry), `"table"` or `"auto"` (the default: factored where valid, else direct); the results agree to rounding. From cold, for SABER on ERA5: `sample_model(obs, open_era5(obs), "saber")`.
- `make_plan`, `sample_direct`, `sample_factored`: the steps behind it.
- `build_weights(plan, field)` and `apply_weights(table, field)`: compute the weights once for a grid and apply them to many fields on that grid (a model run's time steps, ensemble members). `fixed_mask=mask_from_field(field)` marks cells known to be missing at build time.
- `save_plan`, `load_plan`, `WeightTable.save` (or `save_weights`) and `load_weights`: keep a plan or a table in a netCDF file (below, "Saving plans and weight tables"); `sample_model` also accepts a loaded plan in place of the observations.
- `open_model` and the readers (`open_era5`, ...), `from_dataset`: model files as lazy `GriddedField`s ("Reading model files").
- `choose_fine_grid(plan, field)`: the automatic fine-grid counts, to choose once and reuse ("Things to know").

The output keeps the observations' geolocation, times, pressure and source indices; replaces `temperature` with the sampled value (state `derived`; `not_computed` where NaN); and adds `temperature_simple` (the model at the measurement centre, no blob: the control, WH2018's single-point approximation), `on_grid_fraction`, `valid_weight_fraction`, `model_time`, `model_time_offset_seconds` and `horizontal_viewing_angle`. Attributes that describe how the observations were loaded (`source`, `files_read`, `files_not_found`, `multiple_matches`, `atmosgw_curate_version`, ...) are given values true of the sampled data (`source` is the model description) and the originals are kept as `observation_source`, `observation_files_read` and so on. Apply your own threshold to `valid_weight_fraction`: none is imposed. Measurements are sampled wherever their geolocation is valid, whether or not the observed temperature was (`docs/quirks.md`, K3).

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
| Core, C.viii-C.x: to θ, φ, p, interpolate, multiply by weight and sum | the direct route (the factored route and the weight table give the same sum) |
| "synthetic measurement" (A3.3) | `temperature` in the output |
| single-point approximation, SPA (Sect. 5, App. C); ΔT_SPA | `temperature_simple`; ΔT_SPA = `temperature` - `temperature_simple` |

Differences: WH2018's fine grid is set by spacings (Table A1) out to 3 standard deviations, with z in pressure; here it is set by counts (`fine_grid`, chosen automatically for each model and day), out to `extent_sigma`, with z in height. The MATLAB-matching mode uses spacings (`fine_spacing`) as MATLAB does. WH2018 interpolates linearly in time (A2); the default here is the nearest model step, and `time="linear"` gives the paper's choice.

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

# 3. Sample it as HIRDLS would see it ("auto" uses the factored route for a
#    gridded field), then analyse it like real data.
sampled = sample_model(ds, field, "HIRDLS-TEMPERATURE-gaussian/2", route="auto")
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

To compare with the MATLAB sampler (Model-Sampling, commit 9e2c32b) rather than to get the package's own answer, ask for the matching mode. It reproduces the MATLAB calculation node by node (see `docs/quirks.md`, "MATLAB-matching mode"), one measurement at a time (about 16 measurements per second on the (10, 0.5, 1/80) grid in the reference comparison, 14,190 measurements in 15 minutes; faster with fewer nodes, see `docs/validation.md`), and needs a `GriddedField` and limb geometry:

```python
sampled = sample_model(obs, field, "HIRDLS-TEMPERATURE-gaussian/2", mode="matlab")
```

`fine_spacing` is (km along, km across, decades of pressure); the default is the instrument's own entry of `atmosgw.sample.matlab.FINE_SPACINGS` (HIRDLS, SABER), and an instrument that is not listed must give it. That entry is MATLAB's for a track NAMED HIRDLS or SABER: (10, 2, 1/80). The merged-limb generator (`oif_mergedlimb.m`) and both large references use the entry for `limb_regions`, (10, 0.5, 1/80), which is not the default for HIRDLS or SABER here: give `fine_spacing="limb_regions"` to compare with them. `blob_scale` (3) and `min_signal` (0.97) are MATLAB's `BlobScale` and `MinSignal`. `route`, `fine_grid`, `extent_sigma` and `time` are ignored and not recorded; `options` records `mode`, `route_used` ("matlab"), `fine_spacing`, `blob_scale` and `min_signal`. `matlab.blob`, `matlab.sample_measurement` and `matlab.sample_track` take `vertical_measure="height"` to weight each vertical node by the height it covers (not MATLAB's; the default `"log_pressure"` is), and `sample_track(..., keep_nodes=True)` stores at most 2e7 values in total (about nine of the largest blobs; `keep_full_weights=True` adds the weights of the whole blob). The widths are FWHM / 2.355 and the `track_offset` line of sight uses MATLAB's arithmetic longitude mean (`make_plan(obs, char, lon_mean="arithmetic")` gives the same plan by itself).

The steps are separate functions for checking against MATLAB's saved arrays, in the order MATLAB runs them:

```python
from atmosgw.sample import matlab

track = matlab.read_track("track_HIRDLS_733043.mat")  # Track, Weight, Recon, classes kept
model = matlab.prepare_model(lon, lat, pressure_hpa, datenum, t)  # t: [time, lon, lat, prs]
x, y, prs, w = matlab.blob(log10_prs, weight_x, weight_y, weight_z, (10, 2, 1 / 80))
kept, weights = matlab.thin(w)  # kept + 1 is MATLAB's Points
result = matlab.sample_track(track, model=model, fine_spacing="HIRDLS", keep_nodes=True)
```

`result["reconstructed"]["T"]` is [levels x profiles] as the MATLAB output file; `result["nodes"]` has every kept blob. Whether MATLAB's `reckon` works in single is not known: `placement_class="double"` is the alternative to try if positions differ (`docs/quirks.md`).

## Memory budget and lazy fields

`sample_direct`, `sample_factored`, `build_weights`, `apply_weights` and `sample_model` take `memory_budget` (bytes, default 1 GiB): the sampler's incremental working memory, i.e. the node arrays and stencils of a batch of measurements, the model blocks it reads and the block cache. It does not count the plan, the results, the weight table or the model's own backing array. A batch is a run of consecutive measurements of one time step; each batch reads only the block of the model its stencils touch (a few levels, latitude rows and longitude columns), and a batch is halved, down to one measurement, if its block or its arrays exceed their share of the budget. A single measurement that does not fit raises `MemoryBudgetError`, naming the budget and the quantity. `batch_points` (optional) sets the starting batch size by node count. The accounting and its constants are in `atmosgw.sample.budget`.

A `GriddedField` holds its values by reference and reads them in blocks, so the model may be larger than the budget (and than memory): give a NumPy array, a netCDF4 variable, an `xarray.DataArray` on a file, or any object with `shape`, `dtype` and slicing by integers and slices. `axes=` names its stored axes (default `("time", "level", "latitude", "longitude")`); descending latitude, levels in any order and any longitude range are handled. `GriddedField.from_dataset` leaves the variable in its stored order. `field.read_block(time_index, level_range, lat_range, lon_range)` returns a block as a float array with missing and masked values as NaN; `field.values(t)` reads a whole step (for small fields). For a model on disk build the field from the file and pass the budget:

```python
field = GriddedField.from_dataset(xr.open_dataset(path))  # nothing is read yet
sampled = sample_model(obs, field, "HIRDLS-TEMPERATURE-gaussian/2", memory_budget=2 * 2**30)
```

## Reading model files

`open_model(name, time_range, *, path=None, **options)` (or `open_era5`, `open_jawara`, `open_jra3q`, `open_merra2`) opens daily model files lazily as a `GriddedField`. `time_range` is `(first, last)` (datetime64) of the observations, or the observations (or a plan) themselves, whose valid times give the span: the field has the model steps that bracket them, across the daily files (the first step of the following day, and the last of the previous day when it exists, are included). A missing day raises `FileNotFoundError` listing the paths looked for. The folder is `path`, else the dataset's folder in the `atmosgw-curate` settings (`atmosgw.curate.paths.dataset_dir(name)`, if you added one under `[datasets.<name>]`), else the data root `data_dir` of those settings plus `ERA5`, `JAWARA/regular`, `JRA-3Q/regular` or `MERRA2`. Nothing is read when a file is opened but its coordinates and times (and, for JAWARA and JRA-3Q, one step of each level to find levels that are entirely missing); values come in blocks within `memory_budget`.

```python
from atmosgw.sample import open_era5, open_jawara, open_jra3q, open_merra2, sample_model

era5 = open_era5(obs)                         # 137 model levels, real surface pressure (lnsp)
era5_matlab = open_era5(obs, surface_pressure="matlab")  # the MATLAB loader's fixed axis
wind = open_era5(obs, variable="u")           # same grid: a weight table can be reused
jawara = open_jawara(obs)                     # hPa levels, hourly; matlab_levels=True drops the end levels
jra3q = open_jra3q(obs)                       # Pa levels converted to hPa, 6-hourly
merra2 = open_merra2(obs)                     # 72 model levels with the file's own pressure PL
sampled = sample_model(obs, era5, "HIRDLS-TEMPERATURE-gaussian/2")
```

- **ERA5** (`era5_YYYYdDDD.nc`): both layouts of the group's archive are read, old (`time`, `level`; packed shorts) and new (`valid_time`, `model_level`; floats), also in one range. Full-level pressure is the mean of the two half-level pressures A + B ps (coefficients in `fields/data/ecmwf_l137.txt`). A file without `lnsp` raises an error that suggests `surface_pressure="matlab"`. With `"matlab"` the levels are fixed, at the MATLAB loader's ln ps = 11.06059 (636 hPa), and `as_matlab_model(field)` returns the arrays in the loader's layout (`Lon` wrapped and padded, `Lat`, `Prs`, `Time` as datenum, `T` [time, lon, lat, prs]) for the matching mode: `matlab.prepare_model(m["Lon"], m["Lat"], m["Prs"], m["Time"], m["T"])`.
- **JAWARA, JRA-3Q**: all levels are kept, except those that are entirely missing at the first step (named in `field.description`); the MATLAB loaders drop the top and bottom level, which `matlab_levels=True` reproduces (`docs/quirks.md`).
- **MERRA-2**: a `StoredPressure` field using the file's `PL`; the `T` and `PL` fill value 1e15 becomes NaN.
- Every field has `description` and `files` saying what was opened.

For your own regular gridded dataset use `from_dataset`. Names of the dimensions are arguments; the variable stays on disk:

```python
import xarray as xr
from atmosgw.sample import from_dataset, sample_model

ds = xr.open_dataset("my_model.nc")   # temperature(time, plev, lat, lon), plev in hPa
field = from_dataset(ds, "temperature", time="time", level="plev",
                     latitude="lat", longitude="lon")
# model levels with a pressure variable stored like the temperature:
# from_dataset(ds, "T", vertical=StoredPressure(ds["P"]), level="lev", ...)
sampled = sample_model(obs, field, "SABER-TEMPERATURE-gaussian/1")
```

## Hybrid levels and stored pressure

When the pressure of a level depends on the column, give the field its vertical coordinate:

```python
from atmosgw.sample import GriddedField, HybridLevels, StoredPressure

# p[k, column] = a[k] + b[k] * ps[column, time]; ps (or ln ps) is read lazily
field = GriddedField(lon, lat, None, temperature, times,
                     vertical=HybridLevels(a, b, ps, log_surface_pressure=False,
                                           pressure_scale=1.0))
# a pressure variable stored like the values
field = GriddedField(lon, lat, None, temperature, times,
                     vertical=StoredPressure(pressure))
```

`a` and `ps` are in the same unit; `pressure_scale` converts it to hPa (0.01 for Pa), and `log_surface_pressure=True` says the stored variable is ln(ps) (as ERA5 `lnsp`). The field at a point is found by interpolating vertically within each of the four columns of its horizontal stencil and then combining them (`docs/theory/relations.md`, R7). A node has no value if some column with weight does not contain its pressure (below the lowest level in a high-pressure column, above the top), so `valid_weight_fraction` falls below `on_grid_fraction` near the surface, and a measurement whose centre pressure some weighted column does not contain has no value. All three routes work; the factored route uses the direct one for the measurements that need it (R8). A weight table built on such a field stores sparse rows over (level, column); rows whose levels all have b == 0 (typically the stratosphere) are separable and reusable on any surface pressure, the others are flagged and applied only to a field with the same surface pressure (R9): `apply_weights` raises `ValueError` otherwise. The MATLAB-matching mode needs fixed levels.

## Linear time

`time="linear"` (every route, `build_weights` and `sample_model`; the default stays `"nearest"`) samples the two model steps that bracket each observation, each with its own surface pressure, and blends the results with the time fraction. A measurement outside the model's span, or for which either step has no value, gets NaN (NaN fractions outside the span). The output has `model_time_before`, `model_time_after` and `model_time_fraction` (0 at the earlier step, 1 at the later); `model_time` and `model_time_offset_seconds` are NaT and NaN. A field without times raises `ValueError`. Linear interpolation smears the phase fronts of fast waves (R10); keep "nearest" unless the model steps are close in time.

## Saving plans and weight tables

A plan (the geometry of the observations; a 16 MB file for a day of HIRDLS) and a weight table (the weights for one plan on one grid; 151 MB for that day on ERA5 at (49, 7, 31)) can be saved to netCDF-4 and loaded back exactly: every array of the loaded object equals the original bit for bit and has its dtype, so results computed from it are identical. Attribute values come back equal but as netCDF stores them (a list as a NumPy array).

```python
from atmosgw.sample import (apply_weights, build_weights, load_plan, load_weights,
                            make_plan, sample_model, save_plan)

plan = make_plan(obs, "HIRDLS-TEMPERATURE-gaussian/2")
save_plan(plan, "hirdls_20070101_plan.nc")

# later, without the observation files:
plan = load_plan("hirdls_20070101_plan.nc")
sampled = sample_model(plan, era5, None)   # None: the plan's own characterisation

table = build_weights(plan, era5)
table.save("hirdls_20070101_era5_weights.nc")   # or save_weights(table, path)
table = load_weights("hirdls_20070101_era5_weights.nc")
wind = apply_weights(table, open_era5(plan, variable="u"))
```

- A plan made by `make_plan` carries the observation variables the output keeps (geolocation, time, altitude, pressure and its flag and uncertainty, source indices, `dx`, as `observation_<name>`) and the observations' attributes, so `sample_model(plan, ...)` returns the same variables and values as `sample_model(obs, ...)` with the observations that made it. The observations' other variables (the observed temperature, its flag) and coordinates of other dimensions (e.g. `mode`) are not in the plan and not in the output, and the variables come in the plan's order; the attributes are rebuilt from JSON (a tuple becomes a list). The output records the characterisation hash the plan was made with. A plan without them (made by an older version, or with the `observation_` variables dropped) is refused.
- With a plan, `characterisation` may be `None` (the plan's id is looked up, so it must be a file in `characterisations/` or a path); a characterisation that is given must have the plan's id and, when both are known, the same SHA-256. `mode="matlab"` needs a plan made with `lon_mean="arithmetic"` when the line of sight is `track_offset`.
- A table file holds the table, a copy of its plan (checked against the table's recorded plan hash on load) and, for `time="linear"`, the second step's table. The checks of `apply_weights` are kept: the grid hash, the surface pressure for dependent rows on hybrid levels, and `plan=` if given.
- The files have the attributes `file_format` (`sampling_plan_file` or `weight_table_file`) and `file_version`; a file of the other kind or another version is refused. Times are stored as int64 microseconds, booleans as uint8, sparse matrices as their CSR arrays, settings as JSON attributes; arrays are compressed (zlib, level 4). They are meant for reloading with this package, not as an exchange format.

## Things to know

- A `GriddedField` has regular longitude and latitude axes and fixed pressure levels (any order) or hybrid or stored-pressure levels (above); a global grid wraps in longitude, a regional one does not.
- A table is tied to one grid (axes, vertical coefficients and time steps, checked by SHA-256) and one plan (a deep copy is stored and checked against its recorded hash; pass `plan=` to `apply_weights` to check that you are applying it to the plan you think). `apply_weights` takes a `GriddedField` only: a bare array is refused because its layout cannot be checked.
- A `fixed_mask` is stored in the table and wins over the field: a cell it marks invalid is missing everywhere (stored rows, the direct-route fallback, `temperature_simple`) even if the field is finite there, so a measurement gives the same answer whether or not another NaN sent it to the fallback.
- Node counts are chosen automatically by default (`fine_grid=None`): a subsample of the measurements (about 2 %) is sampled at the instrument's starting counts and with each axis refined, and an axis is refined until the estimated quadrature error is within `fine_grid_tolerance` (default 0.01 K rms and 0.1 K largest). The starting counts come from the `[sampling]` table of the characterisation file (HIRDLS (49, 7, 31), SABER (49, 9, 31), MLS (49, 5, 121), all at 4 sigma; stage 4 study, `docs/validation.md`; a file without the table starts from (33, 9, 61)). Once verified, the counts are reduced, each axis to no less than a quarter of its count, while the result stays within half the tolerance of the verified one, and the reduction is confirmed on a second set of profiles against the full tolerance (`choose_fine_grid(..., coarsen_margin=0.5)`; 0 keeps the verified counts; the sampling functions use 0.5). On ERA5 they come down several-fold (HIRDLS to (13, 3, 21) and (13, 3, 11) on two days); on a km-scale model (GEOS 3 km) the horizontal counts are raised instead. The estimate comes from a subsample and is not a guarantee for every measurement: on ERA5 the true rms of reduced counts was up to 1.4 times the first subsample's estimate, within the tolerance in every case (`docs/validation.md`). `sample_model` records the counts and how they were chosen in `options["fine_grid_choice"]`, a weight table in `settings["fine_grid_choice"]`. Measurements whose blob loses nodes to missing values or the model's edge are left out of the estimate (they converge slowly, and their value is set by the missing-data rule). To choose once and reuse, call `fine_grid, report = choose_fine_grid(plan, field)` and pass `fine_grid=fine_grid`; explicit counts are used as given, without the check. `fine_grid_required(sigma, k_max, eps)` gives the smallest odd count for a smooth wave of wavenumber `k_max` (a gridded model needs more, because of its interpolation).
