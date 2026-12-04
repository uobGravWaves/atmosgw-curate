# Contributing to AtmosGW Sample

Rules marked "as atmosgw-curate" follow its [CONTRIBUTING.md](https://github.com/uobGravWaves/atmosgw-curate/blob/main/CONTRIBUTING.md).

## Layout
- [ ] `atmosgw` is a namespace package: never add `src/atmosgw/__init__.py`. Code goes under `src/atmosgw/sample/`.
- [ ] Use `atmosgw-curate` for data formats, geodesy, standard atmosphere, time; no duplicates.
- [ ] Agree new top-level folders with the maintainers.

## Style
- [ ] PEP 8 naming; `ruff check .` (rule set `N`).
- [ ] Output: `atmosgw-curate` profile `xarray.Dataset`; times `datetime64[us]`; datenums via `atmosgw.curate.matlab_time`.
- [ ] Few dependencies; `uv add` / `uv remove`; commit `pyproject.toml` and `uv.lock` together.
- [ ] Units, sign, direction: as atmosgw-curate, in the docstring.

## Characterisation files
- [ ] Every value has a source or is marked UNVERIFIED.
- [ ] Change a value only with its source; record in `CHANGELOG.md`.

## Porting from MATLAB
- [ ] As atmosgw-curate: match MATLAB references (Model-Sampling commit 9e2c32b) before changing behaviour; keep MATLAB operation order; MATLAB-to-Python name map in docstring.
- [ ] List each science fix, with before/after tests, in `docs/quirks.md`.
- [ ] Direct, factored and weight-table methods agree with MATLAB and each other, tolerance stated.
- [ ] Origin section in docstring.

## Science and docs
- [ ] Relations with sources in `docs/theory/relations.md`, cited by ID (`[R2]`); UNVERIFIED until checked against the source, by a second person, and by a numerical test.
- [ ] No citation, equation number or published value unchecked against the source.
- [ ] One home per fact, linked elsewhere.
- [ ] Docstring sections: Inputs and outputs, Science, Origin, Validation, Status, Usage, Change log.

## Tests
- [ ] `uv sync --extra dev`; `uv run ruff check .`; `uv run pytest` (CI: Python 3.11, 3.12, 3.13, wheel build).
- [ ] MATLAB-reference tests skip if references are absent; a skip is not a pass.
- [ ] Prefer known-answer tests.
- [ ] State tolerance in every numerical comparison; no exact float equality unless bit-for-bit.

## Git
- [ ] Branch and pull request; never push to `main`.
- [ ] No data, large references or environments committed.
- [ ] Semantic versioning (0.x until first stage complete and checked); changes in `CHANGELOG.md` under "Unreleased".
