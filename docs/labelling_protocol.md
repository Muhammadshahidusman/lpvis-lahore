# Expert Labelling Protocol (Validation Leg V3)

**Purpose:** an independent, within-Lahore check of the wealth map, made by looking at very-high-resolution imagery. Raters never see the model's predictions.

## Materials
- `Results/labelling/labelling_cells.kml` (from `scripts/12_labelling_sample.py`): 400 yellow squares, each 500 m × 500 m, named 1 to 400.
- `Results/labelling/labelling_sheet.csv`: one row per cell. Fill `rater_1` (you) or `rater_2` (second rater), `imagery_date` and `notes`.
- Google Earth Pro (free desktop app) or ArcGIS Pro with Esri World Imagery and World Imagery Wayback. Imagery is viewed only, never downloaded or scraped.

## Procedure
1. Open the KML in Google Earth Pro. Turn on **Historical Imagery** and pick the clearest image closest to 2024. Write its date in `imagery_date`.
2. Go through the cells in order (1, 2, 3, ...). Zoom so the whole square fills the screen.
3. Judge the **typical housing** in the built-up part of the square, ignoring fields, roads and large non-residential sites.
4. Give one class from 1 to 5 using the table below. When torn between two classes, pick the lower one and write why in `notes`.
5. Mark `notes` = `no housing` when the square has no residential buildings; leave the class blank.
6. Work in sessions of at most 60 cells to avoid fatigue. About 1 minute per cell: 400 cells take roughly 7 hours.

## Rating pages (recommended)
Three pages (not included in this repository) replace Google Earth and the spreadsheet for steps 1 to 6 above. They need Chrome or Edge and an internet connection (for the imagery).

| Page | For | What it does |
|---|---|---|
| `rater1.html` | first rater | rate the cells; downloads `labels_rater1_<date>.csv` |
| `rater2.html` | second rater | rate the cells; downloads `labels_rater2_<date>.csv` |
| `combine_ratings.html` | study team | merges the two files into `labelling_sheet.csv`, shows rater agreement (kappa) and who rated, and saves `rater_record.csv` |

For each rater:
1. Open your page, optionally fill in your name, designation and department (used only to record who did the rating), and press **Start rating**. Each cell's 500 m square is drawn in yellow on Esri World Imagery.
2. Press **1 to 5** to rate the housing inside the square (the page moves on), **N** if there is no housing, and add a note when torn between two classes. **Open this spot in Google Earth** gives a second look.
3. Ratings save automatically in that browser. Press **Download my ratings** at the end of every session as a backup; **Restore from file** loads it back, for example on another computer.
4. When finished, send the downloaded CSV to the study team.

Then the study team opens `combine_ratings.html`, selects both CSVs, saves the result as `Results/labelling/labelling_sheet.csv`, and re-runs step 13 (`run_13.bat`).

The pages contain only the cell locations, never any model output, so both raters stay blind. Imagery date is recorded as "Esri World Imagery, viewed <date>".

## Classes

| Class | Label | What you see |
|---|---|---|
| 1 | Very poor | Katchi abadi or informal cluster: tiny irregular plots, no setbacks, sheet or mixed roofs, unpaved lanes, no greenery |
| 2 | Poor | Dense unplanned old housing: small plots (under 3 marla), narrow winding streets, roofs mostly concrete but patchy, little greenery |
| 3 | Middle | Semi-planned colony: regular small to medium plots (3 to 7 marla), paved streets, some trees, mixed building heights |
| 4 | Affluent | Planned housing scheme: regular 7 to 20 marla plots, wide straight roads, parks, many trees, some rooftop water tanks and solar panels |
| 5 | Very affluent | Elite scheme (for example DHA phases, Gulberg, Model Town core): 1 kanal or larger plots, large houses with lawns, pools visible, gated layout |

Villages: use the same scale. Most villages fall in classes 1 to 3 depending on roof material, house size and lane paving.

## Raters and their roles
| Rater | Who | Cells | Analysis |
|---|---|---|---|
| Rater 1 | study team (the author; has seen the model and its maps) | the 400-cell sample | step 29, `v3_rater_independence.csv` |
| Rater 2 | independent (not on the study team, never saw model output) | the same 400 cells | step 29 |

Rater 1's ratings are reported but are not treated as independent, because the author had seen the map. The independence argument rests on rater 2. Raters 1 and 2 did not discuss cells until both were done. Agreement between two raters on the same cells is measured with quadratic weighted kappa; the target is 0.60 or higher. The primary check for every rater is Spearman rho between the map and the rater's classes, target 0.50 or higher. Both raters are reported, whatever the result.

Who the raters are (name, designation, department, date returned) is recorded separately and kept with the thesis records and never published or committed.

## Rules
- Do not open the LPVIS map or any model output while labelling.
- Do not use street names or local knowledge of who lives there; judge only what the image shows.
- Never add names, phone numbers or any personal information to `labelling_sheet.csv`. The rating pages ask each rater for an optional name, designation and department; these travel only in that rater's own download and in the separate `rater_record.csv` made by the combine page, which is kept with the thesis records and not published.
