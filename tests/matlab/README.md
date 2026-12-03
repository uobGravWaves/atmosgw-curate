# MATLAB reference for the model sampler

`make_sampler_reference.m` runs the group's MATLAB sampler (`Model-Sampling`:
`CreateTracks/oif_mergedlimb.m` builds the track, `sampling_core_v3.m` samples a model) on
2007-01-01 HIRDLS, SABER and MLS geometry and saves what a port needs for step-by-step
comparison. A scratch copy of the checkout is run; the sampler files are not changed.

## Products

| Product | File | Content |
| --- | --- | --- |
| `fixture` | `tests/data/matlab_sampler_fixture.mat` (committed, MAT v7, under 1 MB) | coarse synthetic model, 4 profiles per instrument on 20:5:55 km |
| `synthetic` | `sampler_reference_synthetic.mat` (local) | same family on finer grids, about 300 profiles per instrument, 5:0.5:60 km |
| `era5` | `sampler_reference_era5.mat` (local) | model `era5` via the MATLAB loader, profiles with median time 00-06 UTC |

## Running

Needs MATLAB R2024b with the Mapping and Statistics toolboxes. Set the variables, then run:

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

It refuses to overwrite `OutFile` and writes only below `WorkDir` and to `OutFile`. The other
`sampler_*.m` files here are helpers.

## How the sampler is run unchanged

- Only two files of the scratch copy differ from the checkout; `Meta.Identity` lists every file
  with a byte-for-byte comparison.
  - `CreateTracks/oif_mergedlimb.m`: exact-text substitutions, each matched once
    (`Meta.Substitutions`): dates to 2007-01-01; one global daily track file
    (`Settings.Subsets = [720,360,48]`, written as `_r001`); height scale 20:5:55 for the
    fixture; a profile-selection step after the line-of-sight angle is computed and before
    storage.
  - Synthetic model only: loader `common/models/load_leverhulme_urals.m` (model name `lurals`)
    is replaced by a call to `sampler_synthetic_model` (`Meta.LoaderReplacement`).
- `LocalDataDir` is a scratch function first on the path, returning a scratch data root with
  links to the read-only data and a real folder for tracks (`Meta.Which` records resolutions).
- The core is called with `'OutPath'` into the scratch folder (`Meta.CoreCalls`).

## Variables in each file

`Track`, `Weight`, `Recon`, `Params` as the generator wrote them (flattened profile by profile,
levels fastest; `Track.Prs` in hPa, not log10). Per model case `<case>` (`global`, `regional`
for synthetic; `era5`):

- `Sampled_Data_<case>`, `Settings_<case>`, `RunTime_<case>`: as the core saved them; fields
  single (`Time` double), `[level x profile]`.
- `Model_<case>`: loader output (`Lon`, `Lat`, `Prs` hPa, `Time` datenum, `T`
  `[time x lon x lat x prs]`, `Error`) from `model_settings(DayNumber,ModelName,Settings,ObsGrid)`,
  before log10 of `Prs`, axis sorting, longitude wrap columns and single conversion. For `era5`,
  `T` holds only the steps used (`StepIndex` into `TimeFull`).
- `Summary.<case>`: counts of measurements and NaN outputs; `InnerError` per measurement (0
  sampled, 2 NaN input, 3 centre above model top, 4 below bottom); `StepUsed`; number of exact
  time ties; check of the core's `TSimple` against interpolants rebuilt from `Model_<case>`.

Synthetic cases: `global` has a longitude axis starting away from -180 and ascending axes;
`regional` has descending latitude and pressure and a NaN border two cells wide. Pressure range
is 0.5-50 hPa, so centres outside it are NaN. The model has at least three differing time
steps; `Meta.Tie.Index` lies halfway between two steps (the earlier is used).

`Blobs(k)`, for about 20 measurements (three instruments; low, middle, high levels; centres
outside the pressure range): `Sample` (inputs, `SampleClasses`), `FineX`, `FineY`, `FinePrs`,
`W` (`gaussian_blob` output, `FineSize`, `FineClasses`), `Points` (kept linear indices,
column-major, 1-based), `WKept`, `RotX`, `RotY` (km east and north after shear and rotation),
`Lat`, `Lon`, `Prs` of kept points, and per case `FineT_<case>`, `TSampleChk_<case>`,
`TSampleCore_<case>`, `TSampleDiff_<case>`. `Built` is false when the core returns before
building a blob. Lines copied from `sampling_core_v3.m` for inspection are marked in
`sampler_blob_dump.m`.

`Meta`: MATLAB version, date, checkout commits and status, core calls, generator settings,
`FineGrid`, `BlobScale`, `MinSignal`, substitutions, identity checks, `which` results, timings.

Classes are as MATLAB produced them. The fixture overrides `FineGrid` (`[25,8,1/20]` instead of
the `limb_regions` default `[10,0.5,1/80]`) to stay small.

The committed fixture is public, so all strings are sanitised (`Meta.Sanitised`): folders
become `<DataRoot>`, `<RunDir>`, `<WorkDir>`, `<DataDir>`, `<RepoDir>`, `<FunctionsDir>`,
`<TestsMatlabDir>`, `<MatlabRoot>`, `<Home>`, and the core's personal folder name
(`Settings.MasterPath`) becomes `<CoreFolder>`. Leftovers (including the user name) become
`<removed>`, with a message; the script stops if any remain. Local files are not sanitised.

## Run folder safety

`WorkDir/run_<Product>` holds symbolic links to the read-only data. A previous run folder is
removed only if inside `WorkDir`: each link is removed with `rm -f`, `find -type l` confirms
none remain, then the folder is removed. `GetSettings` is read from the code copy so its
relative `addpath` cannot find another sampler copy.

## Arithmetic fixture

`make_arithmetic_fixture.m` records MATLAB's own results for the arithmetic the sampler relies
on (colon operator, single with double, comparisons, `10.^x`, `log10`, `normpdf`, sums, ranked
cut, `sort`, `reckon`, `distdim`, `wrapTo180`, `atan2d`, `sind`, `cosd`, `quadadd`, `R*A`,
`round`, `p2h`, `h2p`, `gaussian_blob` in single, double and mixed classes), with the class of
every result, in `tests/data/matlab_arithmetic_fixture.mat` (about 160 kB, no paths).
`tests/test_matlab_arithmetic.py` compares the Python functions with it. Run as described in
its header with `RepoDir`, `FunctionsDir` and `OutFile` set; it refuses to overwrite `OutFile`.
