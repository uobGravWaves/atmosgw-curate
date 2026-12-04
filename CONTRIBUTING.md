# Contributing to AtmosGW Sample

Where a rule is the same as in
[AtmosGW Curate](https://github.com/uobGravWaves/atmosgw-curate/blob/main/CONTRIBUTING.md),
this file says "as atmosgw-curate" and that file applies.

## Layout
- `atmosgw` is a namespace package shared with `atmosgw-curate`. Never add
  `src/atmosgw/__init__.py` (a test checks). All code lives under
  `src/atmosgw/sample/`.
- Depend on `atmosgw-curate` for data formats, geodesy, standard atmosphere and
  time handling; do not duplicate it.
- Agree new top-level folders with the maintainers first.

```
src/atmosgw/sample/     the package
characterisations/      instrument constants (TOML); shipped in the wheel
tests/                  tests, and scripts that make MATLAB reference outputs
validation/             timing comparisons of the numerical methods
docs/theory/            relations.md: physical and numerical relations
docs/validation.md      every check, and what was not covered
docs/usage.md           common tasks
docs/quirks.md          MATLAB behaviour found wrong and changed
```

## Style
- PEP 8 naming throughout, including inside functions; `ruff check .` enforces it
  (rule set `N`).
- Output is an `atmosgw-curate` profile `xarray.Dataset`. Times are
  `datetime64[us]`; convert MATLAB datenums with `atmosgw.curate.matlab_time`.
- Keep dependencies few. Change them with `uv add` / `uv remove` and commit
  `pyproject.toml` and `uv.lock` together.
- Conventions (units, sign, direction): as atmosgw-curate; state them in the docstring.

## Characterisation files
- Every value in `characterisations/` carries its source (enough detail to find
  it) or is marked UNVERIFIED.
- Change a value only with its source, and record it in `CHANGELOG.md`.

## Porting from MATLAB
As atmosgw-curate: match the MATLAB reference outputs (pinned commit 9e2c32b of
Model-Sampling) before changing behaviour; keep the MATLAB order of operations;
give a MATLAB-to-Python name map in the docstring; list each science fix, with
before/after tests, in `docs/quirks.md`. Each numerical method (direct, factored,
weight table) must agree with the MATLAB reference and with each other, with the
tolerance stated. Record the code's origin in the docstring's Origin section.

## Science and documentation
- Relations are listed with sources in `docs/theory/relations.md` and cited in
  code by ID (e.g. `[R2]`). A relation stays UNVERIFIED until checked against
  the source, by a second person, and by a numerical test.
- Never write a citation, equation number or published value without checking it
  against the source.
- Each fact has one home, linked from elsewhere. Module docstrings use the
  numpydoc sections: Inputs and outputs, Science, Origin, Validation, Status,
  Usage, Change log.

## Tests
- `uv sync --extra dev`, then `uv run ruff check .` and `uv run pytest`. CI also
  runs both on Python 3.11, 3.12 and 3.13 and builds the wheel.
- Tests against MATLAB references skip if the references are absent; a skip is
  not a pass.
- Prefer known-answer tests (analytic fields, limiting cases).
- State the tolerance in every numerical comparison; no exact float equality
  unless bit-for-bit is intended.

## Git
- Work on a branch and open a pull request; don't push to `main`.
- Don't commit data, large reference outputs or environments.
- Semantic versioning (0.x until the first stage is complete and checked). Note
  user-visible changes in `CHANGELOG.md` under "Unreleased".
