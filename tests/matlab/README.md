# MATLAB reference for the model sampler

`make_sampler_reference.m` runs the group's MATLAB model sampler (`Model-Sampling`:
`CreateTracks/oif_mergedlimb.m` builds the track, `sampling_core_v3.m` samples a model with
it) on 2007-01-01 HIRDLS, SABER and MLS geometry, and saves what a port needs in order to be
compared with it step by step. The sampler files are not changed: a scratch copy of the
checkout is run, with only the places it reads and writes redirected.

## Files made

| Product | File | Content |
| --- | --- | --- |
| `fixture` | `tests/data/matlab_sampler_fixture.mat` (committed, MAT v7, well under 1 MB) | coarse synthetic model, 4 profiles per instrument on 20:5:55 km |
| `synthetic` | `sampler_reference_synthetic.mat` (local) | same synthetic family on finer grids, about 300 profiles per instrument on the generator's 5:0.5:60 km scale |
| `era5` | `sampler_reference_era5.mat` (local) | model `era5` through the MATLAB loader, profiles with median time 00-06 UTC |

## Running

Set the variables, then run the script (MATLAB R2024b, Mapping and Statistics toolboxes):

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

It refuses to overwrite `OutFile` and writes only below `WorkDir` and to `OutFile`. The
other `sampler_*.m` files in this folder are helpers (synthetic model, profile selection,
blob dump, interpolant rebuild, path scrubbing, generator runner).

## How the sampler is run unchanged

* A scratch copy of the whole checkout is made. Only two files of the copy differ from the
  checkout, and `Meta.Identity` lists every file with the result of a byte-for-byte comparison:
  * `CreateTracks/oif_mergedlimb.m`: exact-text substitutions, each checked to match once
    (`Meta.Substitutions` has old text, new text and reason): dates to 2007-01-01; one global
    daily track file (`Settings.Subsets = [720,360,48]`, written as `_r001`); for the
    fixture the height scale 20:5:55; and a profile-selection step placed after the
    line-of-sight angle is computed for the full day and before the data are stored.
  * for the synthetic model only, the loader `common/models/load_leverhulme_urals.m`
    (model name `lurals`), replaced by a call to `sampler_synthetic_model`
    (`Meta.LoaderReplacement`).
* `LocalDataDir` is a scratch function first on the path. It returns a scratch data root with
  links to the read-only data and a real folder for the tracks. `Meta.Which` records which
  file each function resolved to.
* The core is called with `'OutPath'` so its result lands in the scratch folder
  (`Meta.CoreCalls` has each call with all name-value arguments).

## Variables in each file

Per file: `Track`, `Weight`, `Recon`, `Params` exactly as the generator wrote them
(flattened profile by profile, levels fastest; `Track.Prs` in hPa, not yet log10).
Per model case `<case>` (`global` and `regional` for the synthetic files, `era5`):

* `Sampled_Data_<case>`, `Settings_<case>`, `RunTime_<case>`: as the core saved them. Fields
  are single (`Time` double), shaped `[level x profile]` in track order.
* `Model_<case>`: the loader's output (`Lon`, `Lat`, `Prs` in hPa, `Time` datenum, `T`
  `[time x lon x lat x prs]`, `Error`), obtained by the core's own registry call
  `model_settings(DayNumber,ModelName,Settings,ObsGrid)`. It is before the core takes log10 of
  `Prs`, sorts the axes, adds the longitude wrap columns and converts to single. For `era5`,
  `T` holds only the model steps the profiles use (`StepIndex` into `TimeFull`).
* `Summary.<case>`: counts of measurements, NaN outputs and the reason (`InnerError` per
  measurement: 0 sampled, 2 NaN input, 3 centre above model top, 4 centre below bottom), the
  model step used by each measurement (`StepUsed`), the number of exact time ties, and a
  check of the core's `TSimple` against interpolants rebuilt from the saved `Model_<case>`.

Synthetic cases: `global` has a longitude axis starting away from -180 and ascending axes;
`regional` has descending latitude and pressure and a NaN border two cells wide, so that
off-grid and NaN behaviour are both recorded. The pressure range is 0.5-50 hPa, so measurement
centres outside it are NaN. The model has at least three time steps with different fields;
measurement `Meta.Tie.Index` lies exactly halfway between two steps (the earlier step is
used, as `min` returns the first).

`Blobs(k)`: for about 20 measurements (three instruments, low, middle and high levels, and
centres outside the pressure range), the intermediate quantities of the pinned code: `Sample`
(inputs, with `SampleClasses`), `FineX`, `FineY`, `FinePrs`, `W` (the output of
`gaussian_blob`, `FineSize`, `FineClasses`), `Points` (kept linear indices, column-major,
1-based) and `WKept` (normalised weights of the kept points), `RotX`, `RotY` (after the
vertical shear and rotation, km east and north), `Lat`, `Lon`, `Prs` of the kept points,
and for each case `FineT_<case>`, `TSampleChk_<case>` (value rebuilt from these arrays),
`TSampleCore_<case>` (value in `Sampled_Data`) and `TSampleDiff_<case>`. `Built` is false when the core
returns before building a blob (`InnerError`). The lines that build `Sample`, thin the blob,
rotate and convert to latitude and longitude are copied from `sampling_core_v3.m` for
inspection only (marked in `sampler_blob_dump.m`).

`Meta`: MATLAB version, date, commits and status of the checkouts, core calls, generator and
its settings, `FineGrid`, `BlobScale`, `MinSignal`, substitutions, byte-identity checks, `which`
results, timings.

Classes are as MATLAB produced them (single or double) and are not converted. The fixture
overrides the core's `FineGrid` (`[25,8,1/20]` instead of the `limb_regions` default
`[10,0.5,1/80]`) to stay small.

The committed fixture is made public, so every string in it is sanitised (`Meta.Sanitised`):
the data root, run, work, data, repository, MatlabFunctions, tests, MATLAB-installation and
home folders are replaced by `<DataRoot>`, `<RunDir>`, `<WorkDir>`, `<DataDir>`, `<RepoDir>`,
`<FunctionsDir>`, `<TestsMatlabDir>`, `<MatlabRoot>`, `<Home>`, and the personal folder name
the core puts in `Settings.MasterPath` by `<CoreFolder>`. This covers `Settings_*`, the
`Meta.Which` and `Meta.CoreCalls` entries and every other string. Before the file is written the
script searches every string for any of those folders, the user name and the core's folder name,
replaces any that remain by `<removed>` (and says so), and stops if one is still found. The
local files (`synthetic`, `era5`) are not sanitised.

## Safety of the run folder

The run folder `WorkDir/run_<Product>` holds symbolic links to the read-only data folders. When
a previous run folder exists, the script refuses to run unless it is inside `WorkDir`, removes
each link itself (`rm -f` on the link, which does not follow it), checks with `find -type l`
that no link is left anywhere below it, and only then removes the folder. The core's settings
(`GetSettings`) are read from the code copy, so that its relative `addpath` cannot pick up
another copy of the sampler.

## Arithmetic fixture

`make_arithmetic_fixture.m` records what MATLAB itself does in the small pieces of arithmetic
the sampler relies on (colon operator, single with double, comparisons, `10.^x`, `log10`,
`normpdf`, sums, the ranked cut, `sort`, `reckon`, `distdim`, `wrapTo180`, `atan2d`, `sind`,
`cosd`, `quadadd`, `R*A`, `round`, `p2h`, `h2p`, `gaussian_blob` in single, double and mixed
classes) into `tests/data/matlab_arithmetic_fixture.mat` (about 160 kB, no paths), with the
class of every result. `tests/test_matlab_arithmetic.py` compares the Python functions with it.
Run it as described in its header with `RepoDir`, `FunctionsDir` and `OutFile` set; it refuses
to overwrite `OutFile`.
