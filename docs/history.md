# History index

For maintainers and agents. Read only when a task needs history (why something
was decided, an old result, a regression). The current docs and code take
precedence over anything linked here.

The full pre-consolidation documentation is at commit `9539571` (tag
`pre-docs-consolidation`). Links below are permalinks to that commit. Code
history: `git log`; the sampler's history before its merge is in this
repository's Git history and in the archived `uobGravWaves/atmosgw-sample`.

| Subject | Where |
|---|---|
| Release notes 0.0.1-0.12.0 (curate) and sampler 0.1.0-0.2.0 | [CHANGELOG.md](https://github.com/uobGravWaves/atmosgw-curate/blob/9539571e34f02f3eb961a068ba3a7276d242f2aa/CHANGELOG.md), [sampler CHANGELOG](https://github.com/uobGravWaves/atmosgw-curate/blob/9539571e34f02f3eb961a068ba3a7276d242f2aa/docs/sample/CHANGELOG.md) |
| MATLAB differences in full: what changed, fix dates, sizes, pinning tests (Q1-Q24) | [quirks.md](https://github.com/uobGravWaves/atmosgw-curate/blob/9539571e34f02f3eb961a068ba3a7276d242f2aa/docs/quirks.md) |
| Sampler differences, kept-as-MATLAB items, paper vs code, not implemented | [sample/quirks.md](https://github.com/uobGravWaves/atmosgw-curate/blob/9539571e34f02f3eb961a068ba3a7276d242f2aa/docs/sample/quirks.md), [sample/limitations.md](https://github.com/uobGravWaves/atmosgw-curate/blob/9539571e34f02f3eb961a068ba3a7276d242f2aa/docs/sample/limitations.md) |
| MLS height choice (Q23): per-level statistics, 1000 hPa negative heights, attributes | [validation.md, MLS heights](https://github.com/uobGravWaves/atmosgw-curate/blob/9539571e34f02f3eb961a068ba3a7276d242f2aa/docs/validation.md#mls-heights-mls_height-q23-checked-2026-12-01), [usage.md](https://github.com/uobGravWaves/atmosgw-curate/blob/9539571e34f02f3eb961a068ba3a7276d242f2aa/docs/usage.md) |
| Validation record in full (curate, to 0.12.0): MATLAB comparisons, real-data censuses, waves, parameters, noise floor | [validation.md](https://github.com/uobGravWaves/atmosgw-curate/blob/9539571e34f02f3eb961a068ba3a7276d242f2aa/docs/validation.md) |
| Sampler validation by stage (1-5), sensitivity study, AIRS speed and full-day checks | [sample/validation.md](https://github.com/uobGravWaves/atmosgw-curate/blob/9539571e34f02f3eb961a068ba3a7276d242f2aa/docs/sample/validation.md) |
| Input products in full: variables read, units, fill values, versions, SABER per-orbit detail | [data_supply.md](https://github.com/uobGravWaves/atmosgw-curate/blob/9539571e34f02f3eb961a068ba3a7276d242f2aa/docs/data_supply.md) |
| Characterisation sources, bundled AIRS tables, open questions | [sample/characterisations.md](https://github.com/uobGravWaves/atmosgw-curate/blob/9539571e34f02f3eb961a068ba3a7276d242f2aa/docs/sample/characterisations.md) |
| Data-format design: rationale, versioning, conversions, checking | [design/data_formats.md](https://github.com/uobGravWaves/atmosgw-curate/blob/9539571e34f02f3eb961a068ba3a7276d242f2aa/docs/design/data_formats.md) |
| Loader/gridder split: why, decisions, option placement, non-bit-identical cases | [design/gridding.md](https://github.com/uobGravWaves/atmosgw-curate/blob/9539571e34f02f3eb961a068ba3a7276d242f2aa/docs/design/gridding.md) |
| Nadir loader reader contract and processing order | [design/nadir_loader.md](https://github.com/uobGravWaves/atmosgw-curate/blob/9539571e34f02f3eb961a068ba3a7276d242f2aa/docs/design/nadir_loader.md) |
| Long-form usage (every option with examples, data states walk-through) | [usage.md](https://github.com/uobGravWaves/atmosgw-curate/blob/9539571e34f02f3eb961a068ba3a7276d242f2aa/docs/usage.md), [sample/usage.md](https://github.com/uobGravWaves/atmosgw-curate/blob/9539571e34f02f3eb961a068ba3a7276d242f2aa/docs/sample/usage.md) |
| Relations with check narratives (C-R1-C-R8, S-R1-S-R10) | [theory/relations.md](https://github.com/uobGravWaves/atmosgw-curate/blob/9539571e34f02f3eb961a068ba3a7276d242f2aa/docs/theory/relations.md), [sample/theory/relations.md](https://github.com/uobGravWaves/atmosgw-curate/blob/9539571e34f02f3eb961a068ba3a7276d242f2aa/docs/sample/theory/relations.md) |
| Sampler upgrade ideas and options decided against | [sample/upgrade_options.md](https://github.com/uobGravWaves/atmosgw-curate/blob/9539571e34f02f3eb961a068ba3a7276d242f2aa/docs/sample/upgrade_options.md) |
| Long docstrings (change histories, per-instrument detail, MATLAB names) | the `src/` files at [9539571](https://github.com/uobGravWaves/atmosgw-curate/blob/9539571e34f02f3eb961a068ba3a7276d242f2aa/src/atmosgw) |
| MATLAB-era loader results | install commit `66630f6` (0.5.1) |
