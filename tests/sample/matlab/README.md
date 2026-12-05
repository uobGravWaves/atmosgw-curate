# MATLAB reference for the model sampler

`make_sampler_reference.m` runs the group's MATLAB sampler (`Model-Sampling`: `CreateTracks/oif_mergedlimb.m`, `sampling_core_v3.m`) on 2007-01-01 HIRDLS, SABER and MLS geometry, in a scratch copy of the checkout; sampler files are unchanged. Other `sampler_*.m` files are helpers.

## Products

| Product | File | Content |
| --- | --- | --- |
| `fixture` | `tests/sample/data/matlab_sampler_fixture.mat` (committed, MAT v7, under 1 MB) | coarse synthetic model, 4 profiles per instrument, 20:5:55 km |
| `synthetic` | `sampler_reference_synthetic.mat` (local) | finer grids, about 300 profiles per instrument, 5:0.5:60 km |
| `era5` | `sampler_reference_era5.mat` (local) | model `era5`, profiles with median time 00-06 UTC |

## Running

MATLAB R2024b with Mapping and Statistics toolboxes.

```matlab
RepoDir      = '<Model-Sampling checkout, read only>';
FunctionsDir = '<MatlabFunctions folder holding Common and Personal, read only>';
DataDir      = '<data root holding HIRDLS, SABER, MLS and ERA5, read only>';
WorkDir      = '<scratch folder>';
Product      = 'fixture';              % or 'synthetic' or 'era5'
OutFile      = '<full path>/<name>.mat';
% optional: NProfiles = [300,300,300]  % profiles per instrument (synthetic, era5)
run('<path to>/tests/matlab/make_sampler_reference.m')
```

Refuses to overwrite `OutFile`; writes only below `WorkDir` and to `OutFile`. The run folder `WorkDir/run_<Product>` holds links to the read-only data.

## Variables

`Track`, `Weight`, `Recon`, `Params`: flattened profile by profile, levels fastest; `Track.Prs` in hPa.

Per case `<case>` (`global`, `regional` for synthetic; `era5`):

| Variable | Content |
| --- | --- |
| `Sampled_Data_<case>`, `Settings_<case>`, `RunTime_<case>` | as the core saved them; fields single (`Time` double), `[level x profile]` |
| `Model_<case>` | loader output: `Lon`, `Lat`, `Prs` (hPa), `Time` (datenum), `T` `[time x lon x lat x prs]`, `Error`; before log10 of `Prs`, sorting, longitude wrap, single. For `era5`, `T` holds the steps used (`StepIndex` into `TimeFull`) |
| `Summary.<case>` | counts of measurements and NaN outputs; `InnerError` (0 sampled, 2 NaN input, 3 centre above model top, 4 below bottom); `StepUsed`; time ties; `TSimple` check |

`Blobs(k)` (about 20 measurements): `Sample`, `SampleClasses`, `FineX`, `FineY`, `FinePrs`, `W`, `FineSize`, `FineClasses`, `Points` (column-major, 1-based), `WKept`, `RotX`, `RotY` (km), `Lat`, `Lon`, `Prs`, per case `FineT_<case>`, `TSampleChk_<case>`, `TSampleCore_<case>`, `TSampleDiff_<case>`; `Built` false if the core returns before the blob.

`Meta`: MATLAB version, date, checkout commits, core calls, generator settings, `FineGrid`, `BlobScale`, `MinSignal`, substitutions, identity checks, `which`, timings, `Sanitised`.

Fixture overrides `FineGrid` to `[25,8,1/20]` (default `[10,0.5,1/80]`). The fixture is public: paths and user name are replaced by placeholders; the script stops if any remain.

## Arithmetic fixture

`make_arithmetic_fixture.m` (same `RepoDir`, `FunctionsDir`, `OutFile`; refuses to overwrite) writes `tests/sample/data/matlab_arithmetic_fixture.mat` (about 160 kB), compared by `tests/sample/test_matlab_arithmetic.py`.
