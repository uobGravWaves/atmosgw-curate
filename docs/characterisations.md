# Instrument characterisations

One file per instrument and product in `characterisations/` describes the 3-D Gaussian weighting volume used to average a model field as a limb sounder would see it. Values come from earlier group code; the status column says which are checked.

## File format

```toml
id = "HIRDLS-TEMPERATURE-gaussian/2"
instrument = "HIRDLS"
product = "temperature"
kernel = "gaussian"

[widths_fwhm_km]
along = 150.0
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
| `id` | `NAME/integer`, bumped whenever an instrument value (widths, line of sight) changes. The file's SHA-256 is recorded in plans and outputs so a result traces to the exact file; `[sampling]` is not an instrument value and does not bump the integer. |
| `instrument`, `product`, `kernel` | Labels; `kernel` is the weighting shape (`gaussian`). |
| `widths_fwhm_km.along` | FWHM (km) along the horizontal line of sight (long axis). |
| `widths_fwhm_km.across` | FWHM (km) across the line of sight at the tangent point. |
| `widths_fwhm_km.vertical` | FWHM (km) in the vertical. |
| table form | `{ altitude_km = [...], fwhm_km = [...] }`: altitudes ascending, linear interpolation, end values held outside the range. |
| `line_of_sight.rule` | `file_variable` (direction from the loader variable `variable`), `saber_los` (pipeline computes it; no `variable`), or `track_offset` (ground-track bearing minus `offset_degrees`, wrapped to [-180, 180]). |
| `line_of_sight.offset_degrees` | Used only by `track_offset`. |
| `sources` | One line per value: origin, and checked against a document or UNVERIFIED. |
| `sampling` (optional) | Default integration: `fine_grid` (three odd counts of fine-grid points, x, y, z = along, across, vertical; starting counts of the automatic choice), `extent_sigma` (blob cut at this many sigma), `source`. Used when `fine_grid` / `extent_sigma` are not given; otherwise package defaults. From the stage 4 study (`docs/validation.md`). |

To edit a value: change it, update its `sources` entry, bump the integer in `id`. (T) marks a quote from a web-fetch summary rather than the PDF; re-check it against the paper.

## HIRDLS (Aura), temperature

| Quantity | Value in file | Source says (quote) | Source | Status |
|---|---|---|---|---|
| Vertical FWHM | 1 km | (T) "a vertical resolution of 1 km throughout the stratosphere" | Wright and Hindley (2018), Atmos. Chem. Phys. 18, 13703, Sect. 2.4, citing Gille et al. (2013). https://acp.copernicus.org/articles/18/13703/2018/ | agrees (stratosphere); FWHM versus other measure UNVERIFIED |
| Vertical, product | 1 km | (T) "Vertical: 1 km, in the altitude range 10-100 km." | WMO OSCAR, HIRDLS. https://space.oscar.wmo.int/instruments/view/hirdls | agrees (not stated as FWHM) |
| Along line of sight | 200 km (id /2; 150 km, MATLAB's, in /1) | (T) "~200 km in the along-line-of-sight direction" | Wright and Hindley (2018), Sect. 2.4 (no citation given) | agrees: from the package's reference paper (maintainer, 2026-12-03); primary source UNVERIFIED |
| Along line of sight (other) | 200 km | (T) "Horizontal effective resolution: ~ 300 km (limb geometry)" | WMO OSCAR | differs: 300 km (definition not given) |
| Across line of sight | 20 km | (T) "~20 km in the across-line-of-sight direction." | Wright and Hindley (2018), Sect. 2.4 | agrees (secondary) |
| Detector field of view | 20 km (across) | (T) "1 km vertical x 10 km horizontal" (search snippet; page not read) | NASA Aura page https://aura.gsfc.nasa.gov/hirdls.html | UNVERIFIED (page not retrieved) |
| Line of sight | file variable; alternative track bearing - 227 degrees | (T) "47 degrees off-track in the opposite direction to satellite travel" | Wright and Hindley (2018), Sect. 2.4 | differs in kind: no 227 or 222 stated |
| File variable convention | `ViewDirectionAtNominalAltitude` | NOT OBTAINED | HIRDLS V7 Data Quality Document, ATBD-HIR-01/02 (too large or redirected) | UNVERIFIED |

NOT OBTAINED: Gille et al. (2008, JGR 113, D16S43) and the HIRDLS V7 Data Description and Quality document (exceed fetch limit); Alexander et al. (2008); Wright et al. (2015/2016). NOT STATED anywhere read: the averaging length along the line of sight as a defined limb path length.

## SABER (TIMED), temperature

| Quantity | Value in file | Source says (quote) | Source | Status |
|---|---|---|---|---|
| Vertical FWHM | 2 km | "vertical profiles with 2 km altitude resolution" | Russell et al. (1999), SPIE 3756, Abstract. https://data.gats-inc.com/saber/Version2_0/SABER_cooling/Documentation/Russell_1999_SPIE_SABER_Overview_SPIE.pdf | agrees (not stated as FWHM) |
| Vertical IFOV | 2 km | "the 2 km vertical IFOV of each detector" | Russell et al. (1999), Sect. 3; SABER Fact Sheet https://spdf.gsfc.nasa.gov/pub/data/timed/documentation/mdc/SABER_Fact_Sheet.pdf | agrees |
| Vertical, why | 2 km | "Higher vertical resolution (2 km compared to 10-15 km) can be obtained because of the limb geometry and the exponential fall of density with altitude" | Russell et al. (1999), Sect. 2 | agrees (context) |
| Along line of sight | 300 km | (T) "~300 km in the along-line-of-sight direction" | Wright and Hindley (2018), Sect. 2.5 (no citation) | agrees (secondary) |
| Across line of sight | 50 km | (T) "~50 km in the across-line-of-sight direction." | Wright and Hindley (2018), Sect. 2.5 | agrees (secondary) |
| Line of sight | `saber_los`; alternative track bearing + 90 degrees (offset -90) | (T) "a line of sight lying 90 degrees off-track" | Wright and Hindley (2018), Sect. 2.5 | agrees with nominal rule; 17-degree difference from the tangent-point drift axis UNVERIFIED |
| Yaw cycle | (pipeline) | "SABER will always view on the anti-Sun side of the spacecraft" and "depending on the spacecraft yaw cycle" | Russell et al. (1999), Sects. 2 and 5 | agrees; "about every 60 days" is from "during any 60 day period", Sect. 5 |

NOT OBTAINED: Remsberg et al. (2008) (scanned PDF); SABER documentation at saber.gats-inc.com beyond Russell. NOT STATED: any horizontal width of the sensitivity volume; whether the 2 km is an averaging-kernel FWHM; the line-of-sight angle relative to the velocity vector.

## MLS (Aura), temperature

| Quantity | Value in file | Source says (quote) | Source | Status |
|---|---|---|---|---|
| Along line of sight | 165 km | "Horizontal resolution is 165 km, degrading to 195 km at the highest and lowest recommended levels." (NRT product, trained to match v5) | Aura MLS v5 L2 NRT Data User Guide, JPL D-48439_d, Sect. 3.1. https://mls.jpl.nasa.gov/data/NRT-user-guide-v5.pdf | partly agrees (165 km mid levels; 195 km at the ends) |
| Profile spacing | n/a | "240 scans per orbit spaced at 1.5 degrees intervals (165 km)" | same, Sect. 1.1 | context: spacing, not resolution |
| Vertical FWHM | table (3.5 to 13 km) | "The retrieval vertical averaging kernel FWHM is ~5 km at 215 hPa, improving to 4 km at 147-100 hPa and to 3 km in the lower stratosphere. At 10 hPa, the vertical resolution is 4 km and it degrades to 8 km at 1.47 hPa and 10 km at 1 hPa." | same, Sect. 3.1 | pressure, not altitude; 3-5 km at 215-10 hPa agree in size; 1 hPa not comparable without a pressure-height map |
| Vertical, v2.2 | table | (T) "3 km at 31.6 hPa, degrading to 6 km at 316 hPa and to ~13 km at 0.001 hPa" | Schwartz et al. (2008), JGR 113, D15S11 (abstract, via search) | context only (v2.2) |
| Vertical, v5 summary | table | (T) "between 3 and 6 km" (261 to 0.001 hPa) | GES DISC ML2T v005. https://www.earthdata.nasa.gov/data/catalog/ges-disc-ml2t-005 | context only |
| Table 3.22.1 (all rows) | 16 rows | NOT OBTAINED | MLS v5.0x Data Quality Document (https://mls.jpl.nasa.gov/data/v5-0_data_quality_document.pdf; GES DISC copy) exceeded fetch limit; v4.2 and v6 likewise | UNVERIFIED |
| Across line of sight | 6 km below 55 km, 12 km above 65 km | NOT STATED in any document read | n/a | UNVERIFIED |
| Line of sight | file variable `LineOfSightAngle` | "in the forward direction of the Aura spacecraft flight track" | NRT User Guide, Sect. 1.1 | agrees in kind; variable convention NOT OBTAINED |

NOT OBTAINED: the temperature resolution table (Table 3.22.1 or v4.2x equivalent); Schwartz et al. (2008) full text; the definition of `LineOfSightAngle`.

## Open questions for the maintainer

1. HIRDLS along-line-of-sight width: settled 2026-12-03 as 200 km from Wright and Hindley (2018), the package's reference (id /2; MATLAB used 150 km). The paper gives no primary source; OSCAR says about 300 km.
2. Is a quoted "vertical resolution" an averaging-kernel FWHM or another measure (grid spacing, Fresnel zone, IFOV)? Only the MLS NRT guide says FWHM.
3. MLS vertical table: the MATLAB table is labelled table 3.22.1 of the v5-0 document, indexed by altitude, with values (e.g. 6.4 km at 64.45 km, 13 km at 102.51 km) not compared with the document. v4.2x, v5.0x or v6? Is the pressure-to-altitude conversion documented? (Maintainer believes it is from the v5 Data Quality Document, 2026-12-03; still not compared.)
4. MLS across-line-of-sight width (6 km, 12 km above 65 km): which document gives it?
5. HIRDLS line-of-sight offset: the MATLAB rule is track bearing minus 227 degrees (`offset_degrees = 227`; the code and `oif_mergedlimb.m` line 185 both subtract it), about 5 degrees from the file variable on 2007-01-01 data (222 fits better). Published: "47 degrees off-track in the opposite direction to satellite travel". Which sign and reference convention for the alternative rule?
6. SABER: track-plus-90 (`offset_degrees = -90`) is about 17 degrees from the axis along which the tangent point drifts with height (about 73 degrees from the track). Is the long axis the nominal line of sight (90 degrees) or the drift axis?
7. Height-varying widths for HIRDLS (2 km in the mesosphere) and SABER: tables, as for MLS?
