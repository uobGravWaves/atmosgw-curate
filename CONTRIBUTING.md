# Contributing

Research code for a small group. Keep it simple: the smallest change that does
the job, no new layers, tooling or process unless agreed.

## Layout
- One package, `atmosgw`: observations and analysis in `src/atmosgw/curate/`,
  the model sampler in `src/atmosgw/sample/` (tests in `tests/` and
  `tests/sample/`, docs in `docs/`; the sampler's instrument
  files in `characterisations/`, its studies in `validation/`).
- Users import the main functions from `atmosgw` (`import atmosgw as gw`). A
  new main function is imported, and listed in `__all__`, in
  `src/atmosgw/__init__.py`; helpers stay in their modules.
- The Stockwell transform is the separate `ndst` package.

## Style
- Procedural, MATLAB-like code with NumPy and xarray. Naming is not linted:
  new code may keep MATLAB names; don't rename existing ones.
- Functions take and return `xarray.Dataset` objects. Times are
  `datetime64[us]`; convert MATLAB datenums with `atmosgw.curate.matlab_time`.
- Find data with `atmosgw.curate.paths.local_data_dir()`; never hard-code
  paths. Change dependencies with `uv add` / `uv remove` and commit
  `pyproject.toml` and `uv.lock` together.
- Module docstrings: what it does, inputs and outputs (units, dimensions,
  missing data), the science with sources, the MATLAB file a port comes from.
  No change logs in docstrings: Git is the record.

## Porting and science
- Match the MATLAB reference outputs before changing behaviour; science fixes
  come afterwards, each listed in `docs/matlab_differences.md`.
- Traps: `np.interp` clamps where `interp1` returns NaN (`left=np.nan,
  right=np.nan`); MATLAB is column-major (`order="F"`); `'` conjugates;
  MATLAB `sort` is stable (`kind="stable"`); float32 can flip `argmax` ties;
  stored source indices stay 1-based.
- Never copy or translate MathWorks source; re-implement from documented
  behaviour. Third-party code only if its licence allows. The group's own code
  ports freely.
- Relations are listed with sources in `docs/theory.md` (`[C-Rn]`,
  `[S-Rn]`). Unchecked equations,
  citations and values are marked UNVERIFIED.
- Conventions: upward propagation (m <= 0); wavenumbers as 1/wavelength in
  km^-1; momentum flux in mPa, positive eastward/northward; directions as
  bearings clockwise from north.

## Tests and Git
- `uv sync --extra dev`, then `uv run ruff check .` and `uv run pytest`
  (`-m "not slow"` leaves out the slowest tests, for everyday use).
  About 220 tests need the group's data and MATLAB references (`data_dir`,
  `reference_dir` in the settings file, `help(atmosgw.curate.paths)`) and skip
  without them; a skip is not a pass. Run the full suite with data before any
  commit that could change numbers. State the tolerance in numerical tests.
- Every change, code or docs, goes in as a pull request from a branch; nobody
  pushes to `main` directly. CI (Linux and Windows) must pass before merging.
  Report problems as GitHub issues. No releases or tags unless agreed; users install from the
  latest tag (now `v0.20.0`, in the README), developers from `main`.
  Don't commit data, large reference outputs or environments.

## Argument reference
`docs/reference.md` has one line per public argument. When you add, remove or
rename one, update it; `tests/test_reference_doc.py` fails until you do.

## History
Removed documentation, design records and changelogs are indexed in
`docs/history.md` (Git permalinks). Read it only when a task needs history.
