# Contributing to AtmosGW Curate

## Package layout
- `atmosgw` is a namespace package shared with `atmosgw-fuse` and later family
  members. Never add `src/atmosgw/__init__.py`: it would stop the packages
  being installed together, and a test checks for it. All code for this
  package lives under `src/atmosgw/curate/`.
- Pipeline functions (loaders, gridders, `detrend`, `analyse_waves`,
  `wave_parameters`, ...) are re-exported lazily from `atmosgw.curate`: add a
  new one to `_EXPORTS` in `src/atmosgw/curate/__init__.py` and to
  `tests/test_top_level.py`. Helpers stay in their modules.
- Shared pieces (data formats, instrument characterisations, global-context
  interface) belong here. `atmosgw-fuse` depends on this package, not the
  other way round.
- The Stockwell transform is a separate package; only gravity-wave-specific
  wrappers live here.
- Agree new top-level folders under `atmosgw/curate/` with the maintainers
  first. Folders are added only when code for them exists. The planned
  layout:

```
src/atmosgw/curate/
    paths.py, datasets.toml   where the data are
    matlab_time.py            MATLAB-compatible dates
    matlab_compat.py          MATLAB-compatible interp1, unwrap, wrapToPi
    atmosphere.py             height <-> pressure (U.S. Standard Atmosphere 1976)
    geodesy.py                great-circle distance, azimuth, reckon
    profiles.py               join, select, interpolate, clip and mask profiles
                              (numerical building blocks of grid/)
    swath.py                  distances, regridding and vertical grids of swaths
                              (numerical building blocks of grid/)
    solar.py                  solar zenith angle; AIRS/IASI day-night switch
    readers.py                find files; read .mat, HDF5 and netCDF files
    data/         data formats, data states, validate, to_profiles,
                  to_netcdf/load_netcdf
    obs/          instrument loaders (native data, no gridding):
                  load_limb_sounders, load_nadir_sounders,
                  load_time_height, load_trajectories
    grid/         gridders, one module per format, named after the loaders:
                  grid_limb_sounders, grid_nadir_sounders,
                  grid_time_height, grid_trajectories
    instrument/   instrument characterisations (CPs)        (planned)
    context/      global context (GC) interface             (planned)
    analysis/     detrend, smooth; analyse_waves (S-transform
                  with the ndst package); make_noise_floor,
                  apply_noise_floor
    parameters/   parameter engine: wave_parameters; background
                  state (N, g, density) to be replaced by the GC
```

The model sampler, `atmosgw.sample`, lives here too (`src/atmosgw/sample`,
`tests/sample`, `docs/sample`, `characterisations`, `validation`). Its
relations are cited `[S-Rn]`.

## Style
- Naming is not linted. New code may keep MATLAB names (e.g. UpperCamelCase
  options) to match its MATLAB source; existing snake_case names stay as they are.
- Functions take and return `xarray.Dataset` objects. Times are
  `datetime64[us]`; convert MATLAB datenums with `atmosgw.curate.matlab_time`.
- Find data with `atmosgw.curate.paths.local_data_dir()`; never hard-code
  paths.
- Keep dependencies few. Change them with `uv add` / `uv remove` and commit
  `pyproject.toml` and `uv.lock` together.

## Porting from MATLAB
- Match the MATLAB reference outputs (from a pinned MATLAB commit) before
  changing any behaviour. Science fixes come afterwards, each in its own
  change with before/after tests, and are listed in `docs/quirks.md`.
- Common traps: `np.interp` clamps where `interp1` returns NaN (pass
  `left=np.nan, right=np.nan`); MATLAB is column-major (`order="F"`); MATLAB
  `'` is a conjugating transpose; `sort` is stable in MATLAB
  (`kind="stable"`); float32 can flip `argmax` ties; never test floats for
  exact equality; stored source indices stay 1-based.

## Code from other sources
- **MathWorks functions** (anything under `matlabroot`, e.g. `wrapToPi`,
  `interp1`): never copy or translate their source or documentation.
  Re-implement from the documented behaviour and test against MATLAB outputs.
- **Third-party code** (e.g. File Exchange): port only if the licence allows,
  and keep its notice.
- **The group's own code:** port freely.

Record which applies in the docstring.

## Science
- Physical relations are listed, with sources, in
  `docs/theory/relations.md`, and cited in code by ID, e.g. `[C-R2]`.
- Equations and citations are checked against the source; anything not yet
  checked is marked UNVERIFIED.
- Conventions: upward propagation (m ≤ 0); wavenumbers as 1/wavelength in
  km⁻¹; momentum flux in mPa, positive eastward/northward; directions as
  bearings clockwise from north.

## Documentation
Keep documentation short. `README.md` says what the package does;
`docs/usage.md` shows common tasks; the module docstrings are the reference
for options, outputs and science. `docs/validation.md` records the checks
made up to 0.12.0 and is not kept up to date: the tests are the record.

Module docstrings: a one-line summary, then the inputs and outputs (options,
units, dimensions, missing-data behaviour, MATLAB behaviour kept or changed)
and the science (equations with their source or relation ID; UNVERIFIED if
unchecked). Say which MATLAB file a port comes from. No change logs in
docstrings: Git and `CHANGELOG.md` are the record.

## Tests
- `uv sync --extra dev`, then `uv run ruff check .` and `uv run pytest`.
  `pip install -e ".[dev]"` also works, with the newest allowed versions
  instead of the locked ones. CI runs ruff and pytest with the locked
  versions on Python 3.12 (Linux and Windows), on pull requests (or run by
  hand), plus the doctests (`uv run pytest --doctest-modules src`).
- Tests that compare against MATLAB reference outputs find them in
  `reference_dir`, set in the settings file described in `README.md`
  ("Where the data are"; the entry itself is described in
  `help(atmosgw.curate.paths)`; relative paths are under `data_dir`). They skip if it is not set or
  the data are absent; a skip is not a pass.
- State the tolerance in every numerical comparison.

### The full suite with real data and references
- About 200 tests (the MATLAB comparisons and real-file readers) skip in CI,
  which has no data. Optionally, run the suite on a machine
  with the group's archive (`data_dir` and `reference_dir` set in the
  settings file, `README.md`, "Where the data are").

## Git
- Work on a branch and open a pull request; don't push to `main`.
- Don't commit data, large reference outputs or environments.
- Version numbers follow semantic versioning (0.x until the ports match
  MATLAB). Note user-visible changes in `CHANGELOG.md` under "Unreleased",
  one line each. Others install from `main` or a commit (README).
