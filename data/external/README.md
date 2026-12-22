# External validation files

Put the files you download here, with exactly these names and columns. Every script skips a file that is missing.

| File | Columns | Source |
|---|---|---|
| `katchi_abadis.gpkg` | any; points or polygons | Notified katchi abadis of Lahore, geocoded in ArcGIS |
| `wb_district_poverty.csv` | `district`, `poverty_rate` (0-1) | World Bank Pakistan poverty map 2019-20 (WPS 11012) |
| `pak_rwi.csv` | `latitude`, `longitude`, `rwi`, `error` | Meta Relative Wealth Index for Pakistan (HDX) |
| `pslm_psu_location.csv` | `psu7`, `tehsil` | Your decoding of PSLM enumeration block codes (see `pslm_lahore_psu.csv`) |
| `heat_hotspots.gpkg` | any polygons | Heat hotspots from the Heatwave Management Plan of Lahore (Urban Unit) |
| `district_name_map.csv` | `pslm_name`, `gaul_name`, `score` | Hand-checked copy of `data/processed/district_name_map.csv` |

Tehsil names must match the mouza layer: Allama Iqbal, Lahore Cantt, Lahore City, Lahore Model Town, Lahore Raiwand, Lahore Shalamar, Nishter, Ravi, Sadar, Wahga.
