# Using the LPVIS web map and API

LPVIS gives a relative wealth estimate, an 80% interval and summer surface temperature for every 500 m cell in Lahore District (7,178 cells, 2017–2024), plus mouza and tehsil summaries. These are **area-level planning estimates**. Never use them to judge or rank individual households.

## 1. Web map (no installation)

Build `web/lpvis_map.html` with step 15 (it is not stored in the repository), then open it in any browser. It works offline, because the data are built into the file.

- **Layers:** Wealth, Heat, Wealth × heat, Uncertainty (buttons, top left).
- **Hover or tap a cell** to see its mouza, tehsil, predicted wealth, 80% interval, quintile and LST. Click to pin it.
- **Quintiles rank inhabited cells only** (at least one building footprint and 50 residents). Grey cells are uninhabited and not ranked: across all cells the poorest fifth would be almost entirely empty cropland.
- **Priority cells** (poorest third AND hottest third of the 3,593 inhabited cells with a cropland-masked summer temperature: 403 cells) are outlined in the Wealth × heat layer; a thick outline marks the 222 confident cells (priority in at least 80% of 1,000 bootstrap refits). The right panel lists the mouzas with the most *expected* priority cells.
- **+ / − / FIT** to zoom; the scale bar updates.

## 2. API on your PC (no database)

Double-click **`run_api.bat`**. It starts the server and opens the map at http://localhost:8000. Keep the black window open while you use it, and close it to stop.

| URL | Returns |
|---|---|
| http://localhost:8000/ | the web map |
| http://localhost:8000/docs | interactive documentation: try every endpoint in the browser |
| `/health` | status, data backend, latest year |
| `/model` | map model (DHS ridge + morphology, 78 features), CV Spearman 0.831, validation legs, inhabited / priority / confident cell counts |
| `/cells/{cell_id}?year=2024` | one cell: wealth, interval, inhabited flag, quintile (null if uninhabited), LST; for 2024 also the wealth × heat class, priority flag and `p_priority` |
| `/locate?lon=74.3436&lat=31.5204` | the same, for the cell containing a point |
| `/mouzas/{PULSEID}?year=2024` | building-weighted mouza mean; for 2024 also inhabited, assessed, priority, expected priority and confident cell counts |
| `/tehsils?year=2024` | all 10 tehsils, poorest first |
| `/priority?limit=50` | priority cells, most certain (`p_priority`) first, then poorest (1–1,000) |

`year` is optional on every endpoint (default: latest, 2024). Errors: **404** means the cell or mouza doesn't exist or the point is outside the grid; **422** means a parameter is out of range (for example, a point outside 73.9–74.8 °E / 31.1–31.8 °N).

### Example: what is the estimate at a point?

```
GET http://localhost:8000/locate?lon=74.3436&lat=31.5204
```
```json
{
  "cell_id": "C875_6974", "year": 2024, "zone": "urban_core",
  "mouza_name": "Icchra", "tehsil": "Lahore Model Town",
  "wealth_native": 1.6554, "wealth_lo": 0.9888, "wealth_hi": 2.3944,
  "inhabited": true, "wealth_quintile": 5, "lst_summer_c": 45.34,
  "biv_code": "W3H2", "assessed": true, "priority": false, "p_priority": 0.0, "confident": false
}
```

**Reading it:** `wealth_native` is the map's estimate on the DHS wealth-score scale (higher = richer; it's relative, not money). `wealth_lo` and `wealth_hi` bound the 80% interval. `wealth_quintile` runs from 1 (poorest 20% of inhabited cells) to 5, and is null for uninhabited cells. `biv_code` W3H2 means wealth tercile 3 and heat tercile 2 among assessed cells. `p_priority` is the share of 1,000 bootstrap refits in which the cell is a priority cell. (Values in this example are illustrative.)

### From Python

```python
import requests
r = requests.get("http://localhost:8000/priority", params={"limit": 10}).json()
for c in r:
    print(c["mouza_name"], c["wealth_native"], c["lst_masked_c"], c["p_priority"])
```

### From the command line

```
curl "http://localhost:8000/mouzas/17379"
```

**Cell IDs:** `C{column}_{row}`, where column = easting ÷ 500 and row = northing ÷ 500 in UTM 43N (EPSG:32643), rounded down. `/locate` does this conversion for you.

## 3. Optional: PostGIS backend

For a multi-user server, load the same outputs into PostGIS and point the API at it:

```
docker compose up -d db
python api/load_postgis.py
set DATABASE_URL=postgresql://lpvis:lpvis@localhost:5432/lpvis
run_api.bat
```

`docker compose up -d` also builds a container that serves the API and map on port 8000. Change the database password in `docker-compose.yml` before any public deployment.

## 4. Testing

Double-click **`run_19.bat`**. It starts the API on a free port, runs 15 checks with the real data (valid and invalid requests, ordering by probability, intervals, an uninhabited cell that must not be ranked) and writes `Results/reports/api_test.md`.

## 5. Keeping it current

After a model change, run `run_refresh_07_17.bat`, then steps 27, 28 and `run_finalize.bat`. Without a model change, `run_finalize.bat` alone rebuilds the final layer (step 31), the map, exports, figures and tables. The API reads `Dataset/Processed` when it starts, so restart `run_api.bat` afterwards. Step 15 rebuilds `web/lpvis_map.html` from `web/lpvis_map_template.html`.

## Data notes

- Model: ridge regression on Satellite Embedding V1, Landsat 8/9 indices, VIIRS night lights, Open Buildings 2.5D and footprint morphology (Open Buildings v3), trained on 346 DHS 2017-18 clusters with 25 km spatial-block cross-validation.
- The API serves model predictions only. DHS microdata and DHS-derived cluster tables are never exposed.
- Validation, its history and the limits are in `Results/FINAL_RESULTS.md`. In short: V1 DHS CV ρ 0.83 (urban clusters 0.58); V2 katchi abadi AUC 0.81 within zone, driven by the urban core (pooled 0.68 fails); V3 κ 0.68, map vs independent expert ρ 0.65; V4 district MPI ρ −0.78, no better than building presence alone. The asking-price check missed its 0.50 mark (ρ 0.33 with the earlier model, 0.48 with the map model) and was discontinued.
