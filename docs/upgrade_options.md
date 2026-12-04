# Options for later upgrades

Recorded 2026-12-04. None is scheduled. Effect sizes are estimates unless a measurement is cited.

## Physical accuracy: AIRS (nadir)

1. **Footprint narrows with altitude.** The field of view is a cone, so the horizontal width at altitude z scales with the remaining distance to the satellite, (S - s(z)) / S: about 6 % narrower at 40 km. One factor per altitude in the column method.
2. **Radiance averaging for 2-D channels (option).** Weight the Planck radiance at each channel's central wavenumber and invert to brightness temperature. Small at 15 um; of order 1 K at 4.3 um where a deep kernel spans 10-20 K (rough estimate). Needs the channel-group wavenumbers (UNVERIFIED). The default stays the kernel average of kinetic temperature.
3. **Real heights instead of the standard atmosphere** (quirk K5). Place kilometre-defined kernels with each model column's hypsometric heights. These can differ by 1-2 km from standard-atmosphere heights in polar winter: a few K on the stratopause gradient. Affects limb sampling too. Depends on whether the 2-D kernel table is in geometric km (its origin is UNVERIFIED).
4. **Kernels for the actual atmosphere.** Per-footprint radiative transfer (e.g. JURASSIC): most faithful, but a research project.

## Physical accuracy: limb sounders

5. **Height-varying vertical widths.** HIRDLS: about 1 km in the stratosphere, rising to about 2 km in the mesosphere. SABER also varies. A table in the characterisation, as for MLS; citable sources still needed (`docs/characterisations.md`, open question 7).
6. **Along-line-of-sight extent follows the straight ray.** A limb ray is straight, so away from the tangent point it sits higher above the surface by d^2 / (2 R): 1.3-1.8 km at +-130-150 km, the HIRDLS and SABER half-widths, comparable to their vertical resolution. Reuses the AIRS spherical line-of-sight code with beta = 90. Departs from Wright and Hindley (2018) and the MATLAB sampler; check the literature on curved limb averaging kernels first.
7. **Real heights for vertical widths** (as 3). Limb blobs are centred on pressure, so only the width changes, by about +-10 % (scale height).
8. **Height-varying along-line-of-sight width.** MLS: 165 km, degrading to 195 km at the ends of its range (MLS v5 NRT user guide, Sect. 3.1). None known for HIRDLS or SABER.

## Speed (AIRS)

Measured on ERA5, 2020-01-20, granule 100, one core (`docs/validation.md`, "AIRS speed"): 2-D 1.8 min and 3-D 2.7-2.9 min per granule with the column method, against 9.1 and 21.4 min with the stage-1 direct method on the same machine and load.

- **Stencil columns without sorting.** About 40 % of the column method's time is the sort inside `np.unique` on hybrid levels. A lookup over the bounded column range gives the same result; probably 1.5-2x more (not measured).
- **Automatic node counts** for nadir plans, to the 0.01 K target: estimated 2-4x.
- **Weight tables per granule** ("build once, apply to any field"): pays off when several models are sampled on one geometry.
- **Height range.** 3-D columns span 0-100 km because the 15 km level's width is 321 km. Loading 3-D AIRS and IASI at 20-60 km (the trusted range) makes columns 21 % smaller and drops those levels.
- **Compiled interpolation (numba).** Estimated 10-30x, but adds a dependency that lags new NumPy and Python releases; not for a first version.
- **Parallel granules.** Run several processes outside the package, each with its own memory cap.

## Needed in atmosgw-curate

- 2-D sampled output named `temperature`: `grid_nadir_sounders` and the swath format should take the main variable from the data rather than the `product` attribute.
- `grid_nadir_sounders` should interpolate every (along, cross, level) variable vertically, so that 3-D output keeps `temperature_simple` and the weight fractions (quirk N2).

## Decided against

- The off-nadir rise of the 2-D kernels (about 1-2 km).
- Linear time interpolation as the default: nearest is deliberate, because blending smears moving phase fronts.
- SABER and HIRDLS line-of-sight offsets.
