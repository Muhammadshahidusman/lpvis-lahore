# Data Sources

One line per dataset: where it came from, when it was retrieved, and under what terms. Update this whenever a file is added.

## Inputs to the model

| Dataset | Source | Retrieved | Licence / terms | Location |
|---|---|---|---|---|
| Lahore mouza boundaries (362) | PULSE project, Board of Revenue Punjab | Sep 2026 | Government data, research use | `../Dataset/Vector/District_Lahore_Mouza_Bounday.shp` |
| Lahore land use (81,516 features, 20 classes) | Team dataset | Sep 2026 | Team's own | `../Dataset/Lahore_Landuse.geojson` |
| DHS Pakistan 2017-18 GPS (PKGE71FL) | dhsprogram.com | Sep 2026 | DHS data agreement: no redistribution | `../Dataset/Vector/PKGE71FL/` |
| DHS Pakistan 2017-18 household recode (PKHR71FL) | dhsprogram.com | Oct 2026 | DHS data agreement: no redistribution | `../Dataset/DHS/` |
| PSLM 2019-20 microdata | Pakistan Bureau of Statistics | Sep 2026 | PBS microdata terms | `../Dataset/stata_data_pslm_2019_20/` |
| FAO GAUL 2015 district boundaries | FAO via Earth Engine | Oct 2026 | FAO GAUL terms | read in Earth Engine (step 5) |
| Satellite Embedding V1 (AlphaEarth), annual 2017-2024 | Google / Google DeepMind via Earth Engine | Oct 2026 | CC-BY 4.0 | `../Dataset/GEE_Exports/*_embeddings_*.csv` |
| Landsat 8/9 Collection 2 Level 2 (indices, summer LST) | USGS via Earth Engine | Oct 2026 | Public domain | `../Dataset/GEE_Exports/*_classic_*.csv`, `grid_lst_*.csv` |
| VIIRS DNB monthly composites (VCMSLCFG) | EOG / NOAA via Earth Engine | Oct 2026 | Public | `../Dataset/GEE_Exports/*_classic_*.csv` |
| Open Buildings 2.5D Temporal (presence, height, count) | Google via Earth Engine | Oct 2026 | CC-BY 4.0 | `../Dataset/GEE_Exports/*_classic_*.csv` |
| Open Buildings v3 polygons (confidence ≥ 0.75) | Google via Earth Engine | 12-13 Oct 2026 | CC-BY 4.0 / ODbL | `../Dataset/GEE_Exports/*_bmorph_2023.csv` |
| ESA WorldCover v200 (2021), 10 m | ESA via Earth Engine | 18 Oct 2026 | CC-BY 4.0 | read in Earth Engine (step 27): cropland mask for summer LST |
| WorldPop 2020 constrained population, 100 m (not UN-adjusted) | University of Southampton via Earth Engine | 18 Oct 2026 | CC-BY 4.0 | step 27: inhabited-cell mask, residents per cell |
| MODIS Aqua LST 8-day (MYD11A2), 1 km, May-June 2020-2024 | NASA LP DAAC via Earth Engine | 18 Oct 2026 | Public domain | step 27: night-time heat sensitivity check |
| OpenStreetMap, Pakistan extract of 8 Oct 2026 | Geofabrik | Oct 2026 | ODbL | `../Dataset/OSM/lahore_osm_<date>.gpkg` |

## Validation and cross-check sources

| Dataset | Source | Retrieved | Licence / terms | Location |
|---|---|---|---|---|
| Informal settlement polygons, central Lahore (266) | SLUM-i benchmark (Mukhtar et al. 2026, arXiv 2602.04525) | 12 Oct 2026 | MIT | `../Dataset/External/katchi_abadis_slumi_lahore.geojson` |
| FBR immovable property valuation, Lahore, S.R.O. 1722(I)/2024 | fbr.gov.pk | 13 Oct 2026 | Public notification | `../Dataset/External/FBR_Lahore_SRO1722_2024.pdf` (+ parsed `_rates.csv`) |
| Pakistan MPI 2019-20, district table (Appendix D) | OPHI and Planning Commission (2024) | 12 Oct 2026 | Public report | `../Dataset/External/pakistan_mpi_2019_20_districts.csv` |
| Relative Wealth Index, Pakistan | Meta Data for Good (HDX) | Oct 2026 | CC-BY-NC 4.0 | `../Dataset/External/*relative_wealth_index*.csv` |
| District name crosswalk (PSLM / MPI ↔ GAUL 2015) | Hand-made | 12 Oct 2026 | Own | `../Dataset/External/district_name_map.csv` |
| Romanised OSM place names (418) | Hand-made | 13 Oct 2026 | Own | `data/place_names_roman.tsv` |

## Considered but not used

| Dataset | Reason |
|---|---|
| Lahore DC valuation tables | No machine-readable copy found; FBR valuation tables used instead |
| World Bank district poverty map (WPS 11012) | The Pakistan MPI 2019-20 district table was used for V4 |
| Notified katchi abadi list (LDA) | Not available as polygons; SLUM-i polygons used for V2 |
| Heatwave Management Plan hotspots (Urban Unit) | Not obtained |
