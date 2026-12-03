# Instrument characterisations

A characterisation file describes the 3-D Gaussian weighting volume used to average a model field as a limb sounder would see it. There is one file per instrument and product in `characterisations/`. The values are carried over from earlier group code and have not all been checked against primary sources; the status column below says which have.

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
nodes = [49, 7, 31]
extent_sigma = 4.0
source = "..."
```

| Key | Meaning |
|---|---|
| `id` | `NAME/integer`. The integer is bumped whenever an instrument value (widths, line of sight) changes, so outputs can be traced to the exact values used. The `[sampling]` table is not an instrument value and does not bump it (its values are recorded in each output's `options`; the file's SHA-256 changes in any case). |
| `instrument`, `product`, `kernel` | Labels. `kernel` is the weighting shape (`gaussian`). |
| `widths_fwhm_km.along` | Full width at half maximum (km) along the horizontal line of sight (the long axis). |
| `widths_fwhm_km.across` | FWHM (km) across the line of sight at the tangent point. |
| `widths_fwhm_km.vertical` | FWHM (km) in the vertical. |
| table form | A width may be an inline table `{ altitude_km = [...], fwhm_km = [...] }`: altitudes ascending, linear interpolation between rows, end values held outside the range. |
| `line_of_sight.rule` | `file_variable` (read the direction from the loader variable named in `variable`), `saber_los` (the pipeline computes the direction; no `variable`), or `track_offset` (bearing of the ground track minus `offset_degrees`, wrapped to [-180, 180]). |
| `line_of_sight.offset_degrees` | Used only by `track_offset`; kept so the earlier rule can be selected. |
| `sources` | One line per value: where it came from, and whether it was checked against a document or is UNVERIFIED. |
| `sampling` (optional) | The sampler's default integration for this instrument: `fine_grid` (three odd counts of fine-grid points: x, y, z, i.e. along, across, vertical; the starting counts of the automatic choice, which may refine them for a given model), `extent_sigma` (the blob is cut at this many sigma) and `source`. Used when `fine_grid` / `extent_sigma` are not given; without the table the package defaults apply. The values in the files come from the stage 4 study (`docs/validation.md`). |

To edit a value: change it, update the matching `sources` entry (say what was checked and where), and bump the integer in `id`. Quotes below are copied from the documents named; where a quote was returned by a web-fetch summary rather than read directly from the PDF it is marked (T) and should be re-checked against the paper.

## HIRDLS (Aura), temperature

| Quantity | Value in file | What the source says (quote) | Source | Status |
|---|---|---|---|---|
| Vertical FWHM | 1 km | (T) "a vertical resolution of 1 km throughout the stratosphere, falling to 2 km in the mesosphere" | Wright and Hindley (2018), Atmos. Chem. Phys. 18, 13703, Sect. 2.4, citing Gille et al. (2013). https://acp.copernicus.org/articles/18/13703/2018/ | agrees (stratosphere); FWHM versus other measure UNVERIFIED |
| Vertical, product | 1 km | (T) "Vertical: 1 km, in the altitude range 10-100 km." | WMO OSCAR instrument page for HIRDLS. https://space.oscar.wmo.int/instruments/view/hirdls | agrees (not stated as FWHM) |
| Along line of sight | 200 km (id /2; was 150 km, MATLAB's value, in id /1) | (T) "Horizontal resolution for individual measurements is ~200 km in the along-line-of-sight direction" | Wright and Hindley (2018), Sect. 2.4 (no citation given for this value) | agrees: taken from the paper, the reference for this package (maintainer, 2026-12-03); primary source UNVERIFIED |
| Along line of sight (other) | 200 km | (T) "Horizontal effective resolution: ~ 300 km (limb geometry)" | WMO OSCAR page, as above | differs: 300 km (definition not given) |
| Across line of sight | 20 km | (T) "~20 km in the across-line-of-sight direction." | Wright and Hindley (2018), Sect. 2.4 | agrees (secondary source) |
| Detector field of view | 20 km (across) | (T) detector field of view "1 km vertical x 10 km horizontal" (listed in a search snippet of the NASA Aura HIRDLS page; page itself not read) | NASA Aura mission page https://aura.gsfc.nasa.gov/hirdls.html | UNVERIFIED (page not retrieved) |
| Line of sight | file variable; alternative track bearing - 227 degrees | (T) "the instrument line of sight is directed 47 degrees off-track in the opposite direction to satellite travel" | Wright and Hindley (2018), Sect. 2.4 | differs in kind: no 227 or 222 stated |
| File variable convention | `ViewDirectionAtNominalAltitude` | NOT OBTAINED | HIRDLS V7 Data Quality Document and ATBD-HIR-01/02 could not be read (files too large or redirected) | UNVERIFIED |

NOT OBTAINED for HIRDLS: Gille et al. (2008, JGR 113, D16S43) full text (PDF exceeds the fetch size limit); HIRDLS V7 Data Description and Quality document (same); Alexander et al. (2008); Wright et al. (2015/2016). NOT STATED in anything read: the averaging length along the line of sight as a defined limb path length.

## SABER (TIMED), temperature

| Quantity | Value in file | What the source says (quote) | Source | Status |
|---|---|---|---|---|
| Vertical FWHM | 2 km | "provide vertical profiles with 2 km altitude resolution, of temperature, O3, H2O, and CO2" | Russell et al. (1999), SPIE 3756, "An overview of the SABER experiment and preliminary calibration results", Abstract. https://data.gats-inc.com/saber/Version2_0/SABER_cooling/Documentation/Russell_1999_SPIE_SABER_Overview_SPIE.pdf | agrees (not stated as FWHM) |
| Vertical IFOV | 2 km | "a single axis scan mirror that permits the 2 km vertical IFOV of each detector to be scanned from below the hard Earth to a 400 km tangent height" | Russell et al. (1999), Sect. 3 (also SABER Fact Sheet, Instrument Description) https://spdf.gsfc.nasa.gov/pub/data/timed/documentation/mdc/SABER_Fact_Sheet.pdf | agrees |
| Vertical, why | 2 km | "Higher vertical resolution (2 km compared to 10-15 km) can be obtained because of the limb geometry and the exponential fall of density with altitude that causes most of the limb path emission to arise at just above the tangent altitude." | Russell et al. (1999), Sect. 2 | agrees (context) |
| Along line of sight | 300 km | (T) "Horizontal resolution for individual measurements is ~300 km in the along-line-of-sight direction" | Wright and Hindley (2018), Sect. 2.5 (no citation) | agrees (secondary source) |
| Across line of sight | 50 km | (T) "~50 km in the across-line-of-sight direction." | Wright and Hindley (2018), Sect. 2.5 | agrees (secondary source) |
| Line of sight | `saber_los`; alternative track bearing + 90 degrees (offset -90) | (T) "a line of sight lying 90 degrees off-track" | Wright and Hindley (2018), Sect. 2.5 | agrees with the nominal rule; the 17-degree difference from the tangent-point drift axis is UNVERIFIED |
| Yaw cycle | (pipeline) | "SABER will always view on the anti-Sun side of the spacecraft ... Coverage of opposite poles occurs as the spacecraft periodically yaws." and "depending on the spacecraft yaw cycle" | Russell et al. (1999), Sects. 2 and 5 | agrees; "about every 60 days" is from "during any 60 day period" in Sect. 5 |

NOT OBTAINED for SABER: Remsberg et al. (2008) text (scanned PDF not readable by the fetch tool); SABER documentation at saber.gats-inc.com beyond the Russell paper. NOT STATED in the documents read: any horizontal (along or across) width of the SABER sensitivity volume; whether the 2 km is an averaging-kernel FWHM; the line-of-sight angle relative to the velocity vector (only "anti-Sun side" and the yaw cycle).

## MLS (Aura), temperature

| Quantity | Value in file | What the source says (quote) | Source | Status |
|---|---|---|---|---|
| Along line of sight | 165 km | "Horizontal resolution is 165 km, degrading to 195 km at the highest and lowest recommended levels." (NRT product, trained to match v5 standard product) | Aura MLS Version 5 Level-2 Near-Real-Time Data User Guide, JPL D-48439_d, Sect. 3.1. https://mls.jpl.nasa.gov/data/NRT-user-guide-v5.pdf | partly agrees (165 km at mid levels; 195 km at the ends) |
| Profile spacing | n/a | "240 scans per orbit spaced at 1.5 degrees intervals (165 km)" | same, Sect. 1.1 | context: this is spacing, not resolution |
| Vertical FWHM | table (3.5 to 13 km) | "The retrieval vertical averaging kernel FWHM is ~5 km at 215 hPa, improving to 4 km at 147-100 hPa and to 3 km in the lower stratosphere. At 10 hPa, the vertical resolution is 4 km and it degrades to 8 km at 1.47 hPa and 10 km at 1 hPa." | same, Sect. 3.1 | differs in vertical coordinate (pressure not altitude); values 3-5 km at 215-10 hPa agree in size; at 1 hPa the file's altitude table cannot be compared without a pressure-height map |
| Vertical, v2.2 | table | (T) "The vertical resolution is 3 km at 31.6 hPa, degrading to 6 km at 316 hPa and to ~13 km at 0.001 hPa." | Schwartz et al. (2008), JGR 113, D15S11 (abstract, via search result) | context only (v2.2) |
| Vertical, v5 summary | table | (T) "the vertical resolution is between 3 and 6 km" (useful range 261 to 0.001 hPa) | GES DISC ML2T v005 catalogue page. https://www.earthdata.nasa.gov/data/catalog/ges-disc-ml2t-005 | context only |
| Table 3.22.1 (all rows) | table of 16 rows | NOT OBTAINED | MLS v5.0x Data Quality Document (https://mls.jpl.nasa.gov/data/v5-0_data_quality_document.pdf; the GES DISC copy) exceeded the fetch size limit; v4.2 and v6 documents likewise | UNVERIFIED |
| Across line of sight | 6 km below 55 km, 12 km above 65 km | NOT STATED in any document read | n/a | UNVERIFIED |
| Line of sight | file variable `LineOfSightAngle` | "The MLS line-of-sight is in the forward direction of the Aura spacecraft flight track." | NRT User Guide, Sect. 1.1 | agrees in kind; variable convention NOT OBTAINED |

NOT OBTAINED for MLS: the temperature resolution table (Table 3.22.1 or its v4.2x equivalent) with vertical and along-track resolution by pressure level and cross-track width; Schwartz et al. (2008) full text (the web-archive copy returned empty); the definition of `LineOfSightAngle`.

## Open questions for the maintainer

1. HIRDLS along-line-of-sight width: settled 2026-12-03 as 200 km from Wright and Hindley (2018), the package's reference (id /2; MATLAB used 150 km). The paper gives no primary source for it; the OSCAR page says about 300 km.
2. Vertical widths: where a source gives "vertical resolution", is it an averaging-kernel FWHM or another measure (grid spacing, Fresnel zone, IFOV)? The MLS NRT guide states FWHM explicitly; the HIRDLS and SABER sources read do not.
3. MLS vertical table: the MATLAB table is labelled as table 3.22.1 of the v5-0 document, is indexed by altitude, and has values (for example 6.4 km at 64.45 km, 13 km at 102.51 km) that could not be compared with the document. Does it match v4.2x, v5.0x or v6? Is the pressure-to-altitude conversion documented? (The maintainer believes it is from the v5 Data Quality Document, 2026-12-03; still not compared with that document.)
4. MLS across-line-of-sight width (6 km, 12 km above 65 km): no source consulted states it. Which document gives it?
5. HIRDLS line-of-sight offset: the file default is the file variable; the MATLAB rule uses track bearing minus 227 degrees (`offset_degrees = 227`; the code and `oif_mergedlimb.m` line 185 both subtract the offset), which differs from the file variable by about 5 degrees (222 would fit better) on 2007-01-01 data. The published geometry read here is "47 degrees off-track in the opposite direction to satellite travel". Which sign and reference convention should the alternative rule use?
6. SABER line-of-sight axis: the track-plus-90 rule (`offset_degrees = -90`, bearing minus offset) is about 17 degrees from the axis along which the tangent point drifts with height (about 73 degrees from the track). Is the sensitivity volume's long axis the nominal line of sight (90 degrees) or the drift axis?
7. Height-varying widths for HIRDLS (2 km in the mesosphere) and SABER: should these be tables, as for MLS?
