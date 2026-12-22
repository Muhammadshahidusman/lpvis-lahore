# LPVIS: Lahore Poverty and Vulnerability Intelligence Service

Code for **An Open-Source Satellite-AI Framework for Intra-Urban Poverty and Heat-Risk Mapping in Lahore**.

LPVIS estimates relative household wealth on a 500 m grid across Lahore District, Pakistan, from open satellite and building data. It tests the map against four references, reports uncertainty for every cell, and identifies inhabited areas where low wealth and high summer surface temperature coincide.

MS Data Science thesis, Riphah School of Computing & Innovation, Riphah International University, Lahore. Student: Muhammad Shahid Usman. Supervisor: Dr. Waqar Mehmood. Co-supervisor: Dr. Ghani Rahman.

> **Use with care.** "Poverty" here means low relative wealth based on household assets, not income below a poverty line. All outputs are area-level planning estimates and must never be used to judge individual households.

## What is and is not in this repository

Included: the full pipeline, library, API, web map template, tests and documentation.

Not included: input data, results and the built web map. The Demographic and Health Survey (DHS) and Pakistan Social and Living Standards Measurement (PSLM) microdata cannot be redistributed, and individual visual ratings are not published. `DATA_SOURCES.md` lists where to obtain each dataset and its terms.

## Folder layout

The scripts expect `Dataset/` and `Results/` **beside** the cloned folder, not inside it:

```
your-project/
  lpvis-lahore/          this repository
    config.yaml            paths, years, model choice
    src/lpvis/             core library
    scripts/               the pipeline, steps 00 to 37
    bat_Files/             Windows launchers, one per step
    api/                   FastAPI service (file backend, optional PostGIS)
    web/                   map template
    tests/                 unit tests
    docs/                  usage guide, dataset list, rating protocol
  Dataset/               input data (you provide)
  Results/               outputs (created by the scripts)
```

## Setup

```
conda env create -f environment.yml
conda activate lpvis
python tests/test_core.py
```

Then set your own Earth Engine project and asset paths under `gee` in `config.yaml`, run `earthengine authenticate`, and place the DHS household recode (`PKHR71FL.DTA`) in `../Dataset/DHS/`. The `.bat` launchers assume the ArcGIS Pro conda installation used by the author; on any other setup, run the scripts directly.

## Pipeline

| Step | Script | What it does | Main output |
|---|---|---|---|
| 0-2 | `00_download_osm`, `01_clean_base_layers`, `02_make_grid` | OSM extract, base layers, 500 m grid and zones | `base.gpkg`, `grid.gpkg` |
| 3-4 | `03_dhs_labels`, `04_pslm_wealth_index` | DHS 2017-18 cluster wealth; PSLM 2019-20 district index | `dhs_clusters.csv` (private, never shared), `pslm_*.csv` |
| 5, 5b, 5c, 6 | `05_gee_export`, `05b_fetch_direct`, `05c_building_morphology`, `06_osm_features` | Earth Engine and OSM features | `GEE_Exports/*.csv` |
| 7 | `07_build_feature_tables` | joins features for clusters, districts and grid | `features_*.csv` |
| 8 | `08_feasibility_spike` | gate G2 | `validation/spike_results.md` |
| 9 | `09_train_models` | ridge / RF / XGBoost, 25 km spatial-block CV; fits the map model in `config.yaml` | `models/` |
| 10 | `10_uncertainty` | 80% intervals (point-centred conformal) | `uncertainty/uncertainty_report.md` |
| 11 | `11_predict_grid` | every cell, 2017-2024 | `wealth_500m.csv` |
| 12 | `12_labelling_sample` | 400-cell sample for visual ratings (V3) | `labelling/` |
| 13 | `13_validation` | legs V1-V4 + Meta RWI | `validation/validation_results.md` |
| 14 | `14_poverty_heat` | **superseded** all-cell overlay, kept as the audit baseline for 27/28 | `heat/poverty_heat_summary.md` |
| 15 | `15_export_web` | web layers and the offline map, from step 31 | `web/lpvis_map.html` |
| 16 | `16_export_formats` | Shapefile, Excel, GeoTIFF (never `private_DHS/`) | `Results/Exports/` |
| 17 | `17_thesis_figures` | six thesis maps, from step 31 | `figures/thesis/` |
| 18 | `18_morphology_ablation` | footprint features on vs off, planned decision rule | `validation/morphology_ablation.md` |
| 19 | `19_test_api` | starts the API and runs 15 checks | `reports/api_test.md` |
| 20-21 | `20_crosscheck_tables`, `21_official_crosscheck` | named places, mouzas, tehsils; FBR plot rates | `crosscheck/` |
| 22-24 | `22_methodology_flowchart`, `23_accuracy_tables`, `24_paper_material` | flowchart, accuracy tables, paper figures and tables | `ResearchPaper Material/` |
| 25 | `25_rerun_arms_ABC` | arms A/B/C re-run with bootstrap of the footprint gain | `validation/rerun_*` |
| 26 | `26_v4_holdout` | V4 with each district / province held out, plus baselines | `validation/v4_*` |
| 27 | `27_heat_sensitivity` | heat audit, inhabited mask, 24 overlay variants | `heat/` |
| 28 | `28_uncertainty_bootstrap` | 1,000 block-bootstrap refits, priority probability | `uncertainty/` |
| 29 | `29_validation_honest` | V1-V3 with baselines and confidence intervals | `validation/` |
| 30 | `30_review_checks` | extra review checks (block bootstrap, flipped baseline, refit without indices) | `validation/review_checks*` |
| **31** | `31_final_layers` | **final products**: wealth ranked over inhabited cells, priority on assessed cells with bootstrap probability | `lpvis_final.gpkg`, `final/` |
| 33 | `33_feature_groups` | RQ1: information per feature group (ridge per group, leave one group out) and the 500 m vs 2 km scale check | `models/rq1_*` |
| 34 | `34_thesis_tables` | thesis tables T1 to T10 by research question, CSV and one Excel workbook | `thesis_tables/` |
| 36 | `36_thesis_atlas` | every thesis map (title, north arrow, scale bar, legend, roads, places), graph and table in one folder | `Results/Thesis_Figures/` |

On Windows, `bat_Files/run_finalize.bat` rebuilds every product without refitting the model.

## Map model

- **Model:** DHS-only ridge regression (`config.yaml` → `model.final`), 78 predictors: 7 classic indices, 64 Satellite Embedding bands, 6 building-footprint shape measures (Open Buildings v3, one ~2022-23 epoch) and an urban dummy.
- **Training data:** 346 GPS-located DHS 2017-18 clusters; 25 km spatial-block cross-validation.
- **Footprint features** were added after the first validation round ranked katchi abadis poorly, under a written decision rule. No independent dated record shows that the rule preceded the features, so this is a **planned comparison**, not a pre-registration. Because the katchi leg motivated the change, it is not an untouched hold-out.

## Results at a glance (2024)

| Leg | Test | Target | Result |
|---|---|---|---|
| V1 | DHS spatial CV, Spearman | ≥ 0.50 | 0.831 (0.798 within Punjab; urban clusters 0.580; night lights alone 0.761) |
| V2 | Katchi abadi AUC within zone | ≥ 0.75 | 0.807 (urban core 0.835; pooled 0.680, fails; non-core 0.516) |
| V3 | Visual ratings | κ ≥ 0.60, ρ ≥ 0.50 | independent rater ρ 0.653; mean rating ρ 0.684; κ between raters 0.677 (CI 0.591 to 0.747). Rater 1 is the author and had seen the map |
| V4 | District MPI 2019-20, own clusters held out | ≤ -0.50 | -0.780 (building presence alone -0.811) |

- **RQ1, feature groups:** night lights alone 0.761, embeddings alone 0.809, footprint shape alone 0.778, all three 0.831. Dropping embeddings costs 0.030, footprints 0.015, classic indices 0.004 (not significant).

- **Validation history:** the first plan (12 October 2026) had six checks. A check against Zameen.com asking prices missed its 0.50 mark (0.329 with the earlier model, 0.483 with the map model), and a 2023 census comparison had only five units. Both were discontinued on 18 October 2026, leaving the four legs above.
- **Poverty x heat:** 403 priority cells among 3,593 assessed inhabited cells, holding 824,329 modelled residents. 222 cells have a priority probability of at least 0.80, 219 of them among the 403. The superseded all-cell overlay (399 cells, mostly cropland) is not used.

## Web map and API

Step 15 builds `web/lpvis_map.html`, which works offline. To serve the API and map at http://localhost:8000, see `docs/USAGE.md`. The database password in `docker-compose.yml` is a local default; change it before any deployment.

## Licence

The code is released under the licence in `LICENSE`. Input datasets keep their own licences. Place names and roads: © OpenStreetMap contributors (ODbL).
