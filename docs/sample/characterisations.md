# Instrument characterisations

One file per instrument and product in `characterisations/` defines the weighting volume. Values come from earlier group code; the Status column says which are checked.

## File format

```toml
id = "HIRDLS-TEMPERATURE-gaussian/2"
instrument = "HIRDLS"
product = "temperature"
kernel = "gaussian"

[widths_fwhm_km]
along = 200.0
across = 20.0
vertical = 1.0
# or, for a width that changes with height:
# vertical = { altitude_km = [0.0, 10.0], fwhm_km = [3.8, 3.8] }

[line_of_sight]
rule = "file_variable"
variable = "ViewDirectionAtNominalAltitude"
offset_degrees = 227.0

[sources]
along = "..."
across = "..."
vertical = "..."
line_of_sight = "..."

[sampling]          # optional
fine_grid = [49, 7, 31]
extent_sigma = 4.0
source = "..."
```

| Key | Meaning |
|---|---|
| `id` | `NAME/integer`; bump when an instrument value changes. The file's SHA-256 is recorded in plans and outputs. `[sampling]` does not bump it. |
| `instrument`, `product`, `kernel` | Labels; `kernel` is the weighting shape: "gaussian", or "tabulated" (weighting functions from `kernel_file`). |
| `vertical_kernel` | "across_line_of_sight" (default; limb, no slant) or "along_line_of_sight" (nadir: the blob slants along the line of sight; needs `[scan]`). |
| `[scan]` | Nadir only: `positions`, `centre_position`, `step_degrees`, `orbit_height_km`, `ifov_degrees` (recorded, not used). |
| `vertical = { file = ... }` | A netCDF width table beside the TOML file (AIRS 3-D). |
| `widths_fwhm_km.along` | FWHM (km) along the horizontal line of sight (nadir: at nadir; grows with slant range). |
| `widths_fwhm_km.across` | FWHM (km) across it at the tangent point. |
| `widths_fwhm_km.vertical` | FWHM (km), vertical. |
| table form | `{ altitude_km, fwhm_km }`: altitudes ascending, linear interpolation, end values held. |
| `line_of_sight.rule` | `file_variable` (loader variable `variable`), `saber_los` (pipeline computes it), `track_offset` (track bearing minus `offset_degrees`, wrapped to [-180, 180]), or `across_track` (swaths: away from the satellite). |
| `line_of_sight.offset_degrees` | `track_offset` only. |
| `sources` | One line per value: origin; checked against a document or UNVERIFIED. |
| `sampling` | Default `fine_grid` (odd counts x, y, z = along, across, vertical; starting counts of the automatic choice; nadir: z is the number of nodes over `altitude_range_km`), `extent_sigma` (cut in sigma), `source` (`docs/sample/validation.md`, stage 4). Else package defaults (nadir range 0-100 km). |

To edit a value: change it, update its `sources` entry, bump `id`. (T) marks a quote from a web-fetch summary, not the PDF; re-check it.

## HIRDLS (Aura), temperature

| Quantity | Value in file | Source says | Source | Status |
|---|---|---|---|---|
| Vertical FWHM | 1 km | (T) "a vertical resolution of 1 km throughout the stratosphere" | Wright and Hindley (2018), ACP 18, 13703, Sect. 2.4, citing Gille et al. (2013). https://acp.copernicus.org/articles/18/13703/2018/; Khosravi et al. (2009), JGR 114, D20304, Sect. 4.1: averaging kernels with 'a FWHM of 1 km at most tangent heights' | agrees; an averaging-kernel FWHM |
| Vertical, product | 1 km | (T) "Vertical: 1 km, in the altitude range 10-100 km." | WMO OSCAR. https://space.oscar.wmo.int/instruments/view/hirdls | agrees; FWHM not stated |
| Along line of sight | 200 km (/2; 150 km, MATLAB's, in /1) | (T) "~200 km in the along-line-of-sight direction" | Wright and Hindley (2018), Sect. 2.4 | agrees (package's reference paper, maintainer 2026-12-03); primary source: personal communication, J. Gille |
| Along (other) | 200 km | (T) "Horizontal effective resolution: ~ 300 km (limb geometry)" | WMO OSCAR | differs: 300 km, undefined |
| Across line of sight | 20 km | (T) "~20 km in the across-line-of-sight direction." | Wright and Hindley (2018), Sect. 2.4 | agrees (secondary) |
| Detector field of view | 20 km (across) | (T) "1 km vertical x 10 km horizontal" (search snippet) | https://aura.gsfc.nasa.gov/hirdls.html | UNVERIFIED (page not retrieved) |
| Line of sight | file variable; alternative track bearing - 227 degrees | (T) "47 degrees off-track in the opposite direction to satellite travel" | Wright and Hindley (2018), Sect. 2.4; GES DISC HIRDLS L2 README (47 degrees from the orbital plane, anti-Sun side); Smith and Gille (2014), AMT 7, 2775 ('looking backward') | 227 = 180 + 47 from the orbital plane; about 5 degrees from the ground-track bearing (orbital plane vs ground track, not checked) |
| Variable convention | `ViewDirectionAtNominalAltitude` | NOT OBTAINED | HIRDLS V7 Data Quality Document, ATBD-HIR-01/02 | UNVERIFIED |

NOT OBTAINED: Gille et al. (2008, JGR 113, D16S43); HIRDLS V7 Data Description and Quality document (over fetch limit); Alexander et al. (2008); Wright et al. (2015/2016). NOT STATED: averaging length along the line of sight as a limb path length.

## SABER (TIMED), temperature

| Quantity | Value in file | Source says | Source | Status |
|---|---|---|---|---|
| Vertical FWHM | 2 km | "vertical profiles with 2 km altitude resolution" | Russell et al. (1999), SPIE 3756, Abstract. https://data.gats-inc.com/saber/Version2_0/SABER_cooling/Documentation/Russell_1999_SPIE_SABER_Overview_SPIE.pdf | agrees; used as an averaging-kernel FWHM (maintainer, 2026-12-05) |
| Vertical IFOV | 2 km | "the 2 km vertical IFOV of each detector" | Russell et al. (1999), Sect. 3; https://spdf.gsfc.nasa.gov/pub/data/timed/documentation/mdc/SABER_Fact_Sheet.pdf | agrees |
| Vertical, why | 2 km | "Higher vertical resolution (2 km compared to 10-15 km) can be obtained because of the limb geometry and the exponential fall of density with altitude" | Russell et al. (1999), Sect. 2 | context |
| Along line of sight | 300 km | (T) "~300 km in the along-line-of-sight direction" | Wright and Hindley (2018), Sect. 2.5 | agrees (secondary) |
| Across line of sight | 50 km | (T) "~50 km in the across-line-of-sight direction." | Wright and Hindley (2018), Sect. 2.5 | agrees (secondary) |
| Line of sight | `saber_los`; alternative track bearing + 90 degrees (offset -90) | (T) "a line of sight lying 90 degrees off-track" | Wright and Hindley (2018), Sect. 2.5 | agrees; 17-degree difference from the tangent-point drift axis: the yaw geometry (maintainer) |
| Yaw cycle | (pipeline) | "SABER will always view on the anti-Sun side of the spacecraft"; "depending on the spacecraft yaw cycle" | Russell et al. (1999), Sects. 2, 5 | agrees; "about every 60 days" from "during any 60 day period", Sect. 5 |

NOT OBTAINED: Remsberg et al. (2008) (scanned PDF); saber.gats-inc.com documentation beyond Russell. NOT STATED: horizontal width of the sensitivity volume; whether 2 km is an averaging-kernel FWHM; line-of-sight angle relative to velocity.

## MLS (Aura), temperature

| Quantity | Value in file | Source says | Source | Status |
|---|---|---|---|---|
| Along line of sight | 165 km | "Horizontal resolution is 165 km, degrading to 195 km at the highest and lowest recommended levels." (NRT product, trained to match v5) | Aura MLS v5 L2 NRT Data User Guide, JPL D-48439_d, Sect. 3.1. https://mls.jpl.nasa.gov/data/NRT-user-guide-v5.pdf | partly agrees (195 km at the ends) |
| Profile spacing | n/a | "240 scans per orbit spaced at 1.5 degrees intervals (165 km)" | same, Sect. 1.1 | spacing, not resolution |
| Vertical FWHM | table (3.5 to 13 km) | "The retrieval vertical averaging kernel FWHM is ~5 km at 215 hPa, improving to 4 km at 147-100 hPa and to 3 km in the lower stratosphere. At 10 hPa, the vertical resolution is 4 km and it degrades to 8 km at 1.47 hPa and 10 km at 1 hPa." | same, Sect. 3.1 | in hPa; 3-5 km at 215-10 hPa agree; 1 hPa needs a pressure-height map |
| Vertical, v2.2 | table | (T) "3 km at 31.6 hPa, degrading to 6 km at 316 hPa and to ~13 km at 0.001 hPa" | Schwartz et al. (2008), JGR 113, D15S11 (abstract) | context only |
| Vertical, v5 summary | table | (T) "between 3 and 6 km" (261 to 0.001 hPa) | https://www.earthdata.nasa.gov/data/catalog/ges-disc-ml2t-005 | context only |
| Table 3.22.1 (16 rows) | 16 rows | V x H, 261 to 0.00022 hPa: 3.5-13 km x 165-370 km | MLS v5.0x Data Quality Document (JPL D-105336 Rev. B), p. 167. https://mls.jpl.nasa.gov/data/v5-0_data_quality_document.pdf | all 15 vertical widths agree (2026-12-05); rows placed at US Standard Atmosphere 1976 altitudes (until `/2`, the old `p2h`) |
| Across line of sight | 6 km below 12 km, 12 km above 16 km (linear between) | "set by the 6 km width of the MLS 240 GHz field of view in the troposphere and by the 12 km width of the MLS 118 GHz field of view in the stratosphere and above" | same, Sect. 3.22, pp. 160 and 163 | agrees (2026-12-05); 12 and 16 km break points chosen here. Until characterisation `/2`: 6 km below 55 km (a misreading) |
| Line of sight | file variable `LineOfSightAngle` | "in the forward direction of the Aura spacecraft flight track" | NRT User Guide, Sect. 1.1 | agrees in kind; convention NOT OBTAINED |

NOT OBTAINED: Schwartz et al. (2008) full text; definition of `LineOfSightAngle`.

## GNSS radio occultation (merged files), temperature

File `gnss.toml` (`GNSS-TEMPERATURE-gaussian/1`). Load with `load_limb_sounders(..., "GNSS", additional_vars=["Azim"])`.

| Quantity | Value in file | Source says | Source | Status |
|---|---|---|---|---|
| Along line of sight | 250 km | "the horizontal resolution corresponding to a vertical resolution of 1.4 km is about 270 km" (Eq. 13, ΔL = 2(2RΔZ)^1/2); 50% bending interval "160 to 320 km" | Kursinski et al. (1997), JGR 102(D19), 23429, Sects. 2.5.2-2.5.3, doi:10.1029/97JD01569 | close (MATLAB value kept); a 50% interval, not a FWHM |
| Across line of sight | 1.2 km | "The diffraction limited horizontal resolution ... in the cross-beam direction is approximately 1.4 km at all levels" | same, Sect. 2.5.3 | close (MATLAB value kept) |
| Vertical | 1.2 km | first Fresnel zone 1.4 km at L1 (Eq. 14), falling "from 1.4 km in the stratosphere to less than 0.5 km near the surface" | same, Sect. 2.5.3, Fig. 4b | close in the stratosphere; height variation not represented |
| Line of sight | file variable `Azim` | per-level `Azim`: "Azimuth angle of the occultation plane at perigee point clockwise with respect to North direction" | UCAR atmPrf format note (2012-02-10) | agrees for UCAR profiles |
| Line of sight, ROM SAF | file variable `Azim` | ROM SAF's own `azimuth`: "Line of sight GNSS to LEO azimuth direction w.r.t. true North" (180 degrees from UCAR's direction) | ROPP IO User Guide v12.0 (2025-09-05), Table 3.1, https://rom-saf.eumetsat.int/romsaf_ropp_ug_io.pdf | UNVERIFIED how the merged files filled `Azim` for ROM SAF (merge code not in the repositories); harmless for a symmetric Gaussian if copied |

All widths are `Params.GNSS` in `CreateTracks/oif_mergedlimb.m` (Model-Sampling commit 88d355d, lines 68-72). JPL profiles in the merged files have no `Azim` (nor per-level positions), so they are not sampled (about 6 % of points on 2007-01-01).

## AIRS (Aqua), 3-D temperature and 2-D channel groups

Files `airs-3d.toml` (`AIRS-3D-gaussian/1`) and `airs-2d.toml` (`AIRS-2D-tabulated/1`); tables `airs-3d-resolution.nc` and `airs-2d-kernels.nc`, copied unchanged from the group's `.mat` files by `characterisations/make_airs_tables.py`. Geometry and blending: `atmosgw.sample.nadir`.

| Quantity | Value in file | Source | Status |
|---|---|---|---|
| Footprint FWHM | 13.5 km at nadir, x slant range / 705 km; / cos(zenith) across track (22.3 x 40.9 km at the edge) | `oif_airs.m`, `oif_airs_2d.m` (Model-Sampling, fixed 2026-12-02) | as MATLAB; checked against WH2018 Sect. 2.2: cross-track width 13.5 km at the track centre to 40 km at the edges (agrees) |
| Scan | 90 positions, 1.1 degree step, centre 45.5, orbit 705 km, IFOV 1.1 degree | `oif_airs.m` | confirmed by the maintainer (2026-12-05) |
| Zenith angle | asin((R + H) / R sin(1.1 (i - 45.5))), 56.9 degrees at the edge | `oif_airs.m` | geometry (sine rule) |
| Line of sight | across track, away from the satellite (D2') | maintainer, 2026-12-04 | differs from WH2018's wording (quirks P4) |
| 3-D vertical | Gaussian, FWHM from the resolution table (12 days of year x 18 latitudes x day/night x 15-63 km), bilinear in latitude and day of year (nearest cell for the MATLAB comparison), linear in altitude | `airs3d_resolution_e5.mat` via `airs_resolution.m` format 3: "Hoffmann and Alexander (2009)" retrieval | made by L. Hoffmann for ISSI International Team 567 (SWANS) (column 5 of the `avk_stats_*_nadir.tab` files); treated as a FWHM, sigma = value / 2.355 (Corwin's decision, 2026-12-05; the code divides by 2.3548, S-R3), as Hindley et al. (2019, Sect. 2.2.1) |
| 2-D vertical | 4 regional kernels x 3 channel groups on 10-80 km, blended per footprint (latitude weights, polar seasonal taper) | `airs2d_resolution.mat` via `airs_resolution.m` format 4 | kernels from L. Hoffmann, personal communication; weights per km (Corwin's decision, 2026-12-05); not WH2018's 667.67 cm-1 channel |
| `[sampling]` | (9, 9, 201), 4 sigma, 0-100 km | `fine_grid_required` for the edge footprint at the Nyquist of a 0.25-degree model, eps 1e-3; 0.5 km as `oif_airs_2d.m` | starting counts of the automatic choice |

Notes: below 20 km the 3-D table's widths exceed 20 km (321 km at 15 km), so those levels average most of the column (MATLAB samples 20-60 km). Format 4 normalises the polar blend to sum 1 but uses the midlatitude and equatorial kernels as stored (sums 0.93-0.96); ported as is.

## Bundled data files

| File | Origin |
|---|---|
| `characterisations/*.toml` | written for this package; each value's source in its `[sources]` table |
| `characterisations/airs-3d-resolution.nc` | `airs3d_resolution_e5.mat` (group file, 2023-10-24; made by L. Hoffmann for ISSI Team 567), converted unchanged by `make_airs_tables.py` |
| `characterisations/airs-2d-kernels.nc` | `airs2d_resolution.mat` (group file, 2025-12-09; kernels from L. Hoffmann, personal communication), converted unchanged by `make_airs_tables.py` |
| `src/atmosgw/sample/fields/data/ecmwf_l137.txt` | ECMWF L137 A and B, from the group's `ecmwf_prs_v3.m`; every row checked against ECMWF's table (header of the file) |
| `tests/sample/data/test-*.toml` | made up for the tests (not instrument values) |
| `tests/sample/data/matlab_*_fixture.mat` | written by the scripts in `tests/sample/matlab/` (`tests/sample/matlab/README.md`) |

The two AIRS `.mat` files are read from a local folder (default `~/Data/AIRS`); where they are published, if anywhere, is UNVERIFIED.

## Open questions for the maintainer

1. Is a quoted "vertical resolution" an averaging-kernel FWHM or another measure? Only the MLS NRT guide says FWHM (settled for SABER, maintainer 2026-12-05; AIRS 3-D treated as FWHM, Corwin's decision 2026-12-05).
2. HIRDLS line of sight: the alternative rule uses track bearing minus 227 degrees (180 + 47 from the orbital plane), about 5 degrees from the file variable on 2007-01-01 (222 fits better). Is the 5 degrees the orbital plane against the ground track?
3. Height-varying widths for HIRDLS (2 km in the mesosphere) and SABER, as tables like MLS?
4. HIRDLS along width: Wright and Hindley (2018) give no primary source for 200 km; this table names a personal communication from J. Gille, `hirdls.toml` says no citation is given. Which is right?

Settled: HIRDLS along width 200 km (2026-12-03); MLS vertical table (compared with Table 3.22.1, 2026-12-05) and across width (Data Quality Document Sect. 3.22, 2026-12-05); SABER long axis (yaw geometry, 2026-12-05); AIRS table origins (2026-12-05).
