"""20  Cross-check tables: LPVIS wealth and summer temperature by named place, mouza and tehsil (2024).

Built so results can be checked against the internet and official reports: every row has a recognisable
name, coordinates and a Google Maps link.

Outputs (Results/crosscheck/)
  lpvis_places_2024.csv    every named OpenStreetMap place in the district (neighbourhoods, suburbs, towns,
                           villages): wealth and LST of the cell it sits in and of all cells within 1 km
  lpvis_mouzas_2024.csv    every mouza: building-weighted wealth, rank, LST, priority cells, OSM places inside
  lpvis_tehsils_2024.csv   10 tehsils: building-weighted wealth, rank, LST, priority cells
  lpvis_cells_2024.csv     every 500 m cell with coordinates and the nearest named place
  LPVIS_crosscheck_2024.xlsx  the four tables as sheets, plus a README sheet
  README.md                column definitions and how to cross-check

Run:  python scripts/20_crosscheck_tables.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import geopandas as gpd
import numpy as np
import pandas as pd

import re

from lpvis.config import ROOT, get_logger, load_config

log = get_logger("20_xcheck")
cfg = load_config()
P, X, O = cfg["paths"]["processed"], cfg["paths"]["external"], cfg["paths"]["outputs"]
CRS = cfg["project"]["crs_analysis"]
OUT = O / "crosscheck"
OUT.mkdir(exist_ok=True)
OSM_DIR = P.parent / "OSM"


def _norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]", "", str(s))).strip()


ROMAN = {}
_rt = ROOT / "data" / "place_names_roman.tsv"      # hand-checked English spellings of Urdu-script OSM names
if _rt.exists():
    _r = pd.read_csv(_rt, sep="\t")
    ROMAN = {_norm(a): b for a, b in zip(_r.urdu, _r.roman)}


def roman(name):
    n = _norm(name)
    return ROMAN.get(n, n)


def gmaps(lat, lon):
    return f"https://www.google.com/maps/@{lat:.5f},{lon:.5f},16z/data=!3m1!1e3"   # satellite view


# ---------------------------------------------------------------- cells (district cells of the 2024 map)
ph = P / "lpvis_final.gpkg"                                          # step 31 final layer
layer = sorted(n for n in gpd.list_layers(ph).name if n.startswith("lpvis_final_"))[-1]
cells = gpd.read_file(ph, layer=layer).to_crs(CRS)
year = int(layer.rsplit("_", 1)[1])
for _c in ["inhabited", "assessed", "priority", "confident"]:
    cells[_c] = cells[_c].fillna(False).astype(bool)
# ranks over INHABITED cells only (0 poorest .. 1 richest); uninhabited cells are left blank, not ranked
cells["wealth_pct_district"] = cells.wealth_pct.round(3)
cells["wealth_quintile_district"] = cells.wealth_quintile
cent = cells.geometry.centroid
ll = gpd.GeoSeries(cent, crs=CRS).to_crs(4326)
cells["lat"], cells["lon"] = ll.y.round(5), ll.x.round(5)
cells["x"], cells["y"] = cent.x, cent.y
zone_label = {"urban_core": "urban core", "peri_urban": "peri-urban", "rural": "rural"}
log.info(f"{len(cells):,} district cells for {year}")

# ---------------------------------------------------------------- named places from OpenStreetMap
osm = sorted(OSM_DIR.glob("lahore_osm_*.gpkg"))
places = gpd.GeoDataFrame()
if osm:
    pl = gpd.read_file(osm[-1], layer="gis_osm_places_free").to_crs(CRS)
    pl = pl[pl["name"].notna() & (pl["name"].str.strip() != "")]
    pl = gpd.sjoin(pl[["name", "fclass", "geometry"]], cells[["cell_id", "geometry"]], predicate="within",
                   how="inner").drop(columns="index_right")
    places = pl.drop_duplicates(subset=["name", "cell_id"]).reset_index(drop=True)
    places["name_local"] = places["name"].map(_norm)
    places["name"] = places["name"].map(roman)
    log.info(f"romanised {int((places.name != places.name_local).sum())} Urdu-script names from {_rt.name}")
    log.info(f"{len(places)} named OSM places inside the district ({places.fclass.value_counts().to_dict()})")
else:
    log.warning(f"no OSM file in {OSM_DIR}; place table skipped")

keep = ["cell_id", "tehsil", "mouza_name", "zone", "wealth_native", "wealth_lo", "wealth_hi",
        "wealth_pct_district", "wealth_quintile_district", "lst_summer_c", "priority"]
if len(places):
    p = places.merge(cells[keep + ["x", "y"]], on="cell_id")
    # 1 km neighbourhood: all cells whose centre is within 1,000 m of the place
    # inhabited cells only, so a place's average is not pulled down by the empty fields around it
    inh = cells[cells.inhabited]
    xy = inh[["x", "y"]].to_numpy()
    w, t = inh.wealth_native.to_numpy(), inh.lst_summer_c.to_numpy()
    nb_w, nb_t, nb_n = [], [], []
    for px, py in zip(p.geometry.x, p.geometry.y):
        m = np.hypot(xy[:, 0] - px, xy[:, 1] - py) <= 1000
        nb_w.append(np.nanmean(w[m]) if m.any() else np.nan)
        nb_t.append(np.nanmean(t[m]) if m.any() else np.nan)
        nb_n.append(int(m.sum()))
    p["wealth_1km_mean"], p["lst_1km_mean"], p["cells_1km"] = np.round(nb_w, 3), np.round(nb_t, 1), nb_n
    pll = p.geometry.to_crs(4326)
    p["lat"], p["lon"] = pll.y.round(5), pll.x.round(5)
    p["google_maps"] = [gmaps(a, b) for a, b in zip(p.lat, p.lon)]
    p["zone"] = p.zone.map(zone_label)
    p = p.rename(columns={"name": "place_name", "name_local": "place_name_osm", "fclass": "place_type", "wealth_native": "wealth_cell",
                          "wealth_lo": "wealth_cell_lo80", "wealth_hi": "wealth_cell_hi80",
                          "lst_summer_c": "lst_cell_c", "priority": "priority_cell"})
    p["lst_cell_c"] = p.lst_cell_c.round(1)
    cols = ["place_name", "place_name_osm", "place_type", "tehsil", "mouza_name", "zone", "lat", "lon", "wealth_cell",
            "wealth_cell_lo80", "wealth_cell_hi80", "wealth_pct_district", "wealth_quintile_district",
            "wealth_1km_mean", "lst_cell_c", "lst_1km_mean", "cells_1km", "priority_cell", "cell_id", "google_maps"]
    p = p[cols].sort_values("wealth_1km_mean").reset_index(drop=True)
    p.insert(0, "rank_poorest_first", np.arange(1, len(p) + 1))
    p.to_csv(OUT / f"lpvis_places_{year}.csv", index=False, encoding="utf-8-sig")
else:
    p = pd.DataFrame()

# ---------------------------------------------------------------- mouzas
mz = pd.read_csv(P / "wealth_mouza.csv").query("year == @year")
agg = cells.groupby(["PULSEID"]).agg(cells=("cell_id", "size"), lst_mean_c=("lst_summer_c", "mean"),
                                    lst_max_c=("lst_summer_c", "max"), inhabited_cells=("inhabited", "sum"),
                                    priority_cells=("priority", "sum"), expected_priority_cells=("p_priority", "sum"),
                                    lat=("lat", "mean"), lon=("lon", "mean")).reset_index()
m = mz.merge(agg, on="PULSEID", how="inner")
m["priority_share"] = (m.priority_cells / m.cells).round(3)
m["expected_priority_cells"] = m.expected_priority_cells.round(2)
m["wealth_rank_poorest_first"] = m.wealth_mean.rank(method="min").astype(int)
m["wealth_quintile_mouzas"] = np.ceil(m.wealth_mean.rank(pct=True) * 5).clip(1, 5).astype(int)
if len(places):
    pm = places.merge(cells[["cell_id", "PULSEID"]], on="cell_id").groupby("PULSEID").name.apply(
        lambda s: "; ".join(list(dict.fromkeys(s))[:6]))
    m["osm_places_inside"] = m.PULSEID.map(pm).fillna("")
m["google_maps"] = [gmaps(a, b) for a, b in zip(m.lat, m.lon)]
m = m.rename(columns={"share_bottom_quintile": "bldg_share_in_bottom_quintile", "n_cells": "n_cells_all"})
mcols = ["wealth_rank_poorest_first", "mouza_name", "tehsil", "PULSEID", "wealth_mean", "wealth_quintile_mouzas",
         "lst_mean_c", "lst_max_c", "cells", "inhabited_cells", "priority_cells", "expected_priority_cells",
         "priority_share",
         "osm_places_inside", "lat", "lon", "google_maps"]
m = m[[c for c in mcols if c in m]].sort_values("wealth_rank_poorest_first")
for c in ["wealth_mean"]:
    m[c] = m[c].round(3)
m[["lst_mean_c", "lst_max_c", "lat", "lon"]] = m[["lst_mean_c", "lst_max_c", "lat", "lon"]].round(
    {"lst_mean_c": 1, "lst_max_c": 1, "lat": 5, "lon": 5})
m.to_csv(OUT / f"lpvis_mouzas_{year}.csv", index=False, encoding="utf-8-sig")
log.info(f"mouzas: {len(m)}")

# ---------------------------------------------------------------- tehsils
th = pd.read_csv(P / "wealth_tehsil.csv").query("year == @year")
ta = cells.groupby("tehsil").agg(cells=("cell_id", "size"), lst_mean_c=("lst_summer_c", "mean"),
                                 lst_p90_c=("lst_summer_c", lambda s: s.quantile(0.9)),
                                 inhabited_cells=("inhabited", "sum"), priority_cells=("priority", "sum"),
                                 expected_priority_cells=("p_priority", "sum"),
                                 share_inhabited_poorest_quintile=("wealth_quintile_district",
                                                                   lambda s: (s == 1).sum() / max(1, s.notna().sum())),
                                 share_cells_poorest_quintile=("wealth_quintile_allcells", lambda s: (s == 1).mean())
                                 ).reset_index()
t = th.merge(ta, on="tehsil").drop(columns=["year", "n_cells", "share_bottom_quintile"], errors="ignore")
t["wealth_rank_poorest_first"] = t.wealth_mean.rank(method="min").astype(int)
t = t.sort_values("wealth_rank_poorest_first")
num = t.select_dtypes("number").columns
t[num] = t[num].round(3)
t.to_csv(OUT / f"lpvis_tehsils_{year}.csv", index=False, encoding="utf-8-sig")

# ---------------------------------------------------------------- cells with nearest named place
cc = cells[["cell_id", "lat", "lon", "tehsil", "mouza_name", "zone", "wealth_native", "wealth_lo", "wealth_hi",
            "wealth_pct_district", "wealth_quintile_district", "inhabited", "lst_summer_c", "priority", "p_priority",
            "geometry"]].copy()
if len(places):
    near = gpd.sjoin_nearest(gpd.GeoDataFrame(cc[["cell_id"]], geometry=cent, crs=CRS),
                             places[["name", "fclass", "geometry"]], how="left", distance_col="d")
    near = near.drop_duplicates("cell_id")
    cc = cc.merge(near[["cell_id", "name", "fclass", "d"]], on="cell_id", how="left")
    cc = cc.rename(columns={"name": "nearest_place", "fclass": "nearest_place_type", "d": "nearest_place_m"})
    cc["nearest_place_m"] = cc.nearest_place_m.round(0)
cc["zone"] = cc.zone.map(zone_label)
cc["lst_summer_c"] = cc.lst_summer_c.round(1)
cc["google_maps"] = [gmaps(a, b) for a, b in zip(cc.lat, cc.lon)]
cc = pd.DataFrame(cc.drop(columns="geometry")).rename(columns={"wealth_native": "wealth", "wealth_lo": "wealth_lo80",
                                                               "wealth_hi": "wealth_hi80", "lst_summer_c": "lst_c"})
cc.to_csv(OUT / f"lpvis_cells_{year}.csv", index=False, encoding="utf-8-sig")

# ---------------------------------------------------------------- README + Excel
readme = f"""# LPVIS cross-check tables ({year})

Each table gives the LPVIS estimate of **relative household wealth** and **summer land surface temperature (LST)**
for a named area in Lahore District, with coordinates and a Google Maps satellite link, so it can be compared
with what you know of the area and with official reports.

## What the numbers mean
- **wealth** (also wealth_cell, wealth_mean): predicted DHS wealth score. Higher means richer. It is RELATIVE, with no
  unit of money; compare areas with each other, not with an income figure. District range about -0.9 to +2.6.
- **wealth_pct_district**: share of the district's INHABITED cells that are poorer (0 = poorest, 1 = richest).
  Blank for uninhabited cells (no building footprint or fewer than 50 residents): they are not ranked, because
  across all cells the poorest fifth is almost entirely empty cropland.
- **wealth_quintile_district**: 1 = poorest 20% of inhabited cells ... 5 = richest 20%; blank = not ranked.
- **inhabited**: at least one Open Buildings footprint and WorldPop 2020 population >= 50.
- **wealth_lo80 / wealth_hi80**: 80% prediction interval for the cell.
- **wealth_mean** (mouzas, tehsils): building-weighted mean of the cells in that unit, so dense built-up parts count more.
- **lst_c**: Landsat 8/9 land surface temperature, median of May-June 2020-2024, deg C. This is the temperature of the
  ground and roofs, NOT the air temperature in weather reports. LST is typically 5-10 deg C above air temperature
  on summer afternoons, so 45-48 deg C LST is normal for Lahore and does not mean the air reached that.
- **priority**: inhabited cell in the poorest third AND the hottest third (cropland-masked LST) of the 3,593 assessed
  cells (step 31). **p_priority**: share of 1,000 bootstrap refits in which it is a priority cell (blank = not assessed).
- **expected_priority_cells** (mouzas, tehsils): sum of p_priority; steadier than the point count.
- **share_inhabited_poorest_quintile** (tehsils): share of the tehsil's inhabited cells in the poorest inhabited fifth.
  **share_cells_poorest_quintile** is the old all-cell measure (poorest fifth of ALL cells, mostly cropland), kept
  because the paper's Table 6 uses it.
- **wealth_1km_mean / lst_1km_mean** (places): mean over the inhabited cells within 1 km of the place point; more stable than one cell.
- **place_type**: OpenStreetMap class (suburb, neighbourhood, village, hamlet, town, locality...).
- **place_name**: name in English letters. **place_name_osm** is the original OpenStreetMap spelling; for about 420 of
  520 places that is Urdu script, romanised by hand for this table (spellings may differ from other sources: also try
  the mouza_name, which is the official revenue-record spelling).

## How to cross-check
- **Rich vs poor areas:** sort lpvis_places by wealth_1km_mean. Known affluent areas (e.g. DHA, Gulberg, Model Town,
  Johar Town) should rank high; old walled-city mohallas, katchi abadis and peripheral villages should rank lower.
  Open the google_maps link to see the area.
- **Official land values:** official_crosscheck.md (step 21) compares places and mouzas with FBR residential plot
  rates. Expect a positive but not perfect relation.
- **Heat:** compare lst columns with published Lahore urban heat studies and the Urban Unit / PDMA heat maps. Agreement
  should be in PATTERN (built-up core hotter, Ravi river belt and green areas cooler), not exact values.

## Limits
- Estimates are for areas, not households. Never use them to judge an individual household.
- Reliable for district-wide and city-versus-periphery patterns and for spotting katchi abadis (AUC 0.81). Weaker for
  ranking neighbouring blocks inside the dense core. Check the 80% interval.
- OSM place points are volunteered data: names can be spelled differently or placed approximately.

Model: ridge regression on Satellite Embedding V1, Landsat 8/9, VIIRS night lights, Open Buildings 2.5D and footprint
morphology (Open Buildings v3), trained on 346 DHS 2017-18 clusters. Place names (c) OpenStreetMap contributors (ODbL).
"""
(OUT / "README.md").write_text(readme, encoding="utf-8")
try:
    with pd.ExcelWriter(OUT / f"LPVIS_crosscheck_{year}.xlsx", engine="openpyxl") as xw:
        pd.DataFrame({"README": readme.splitlines()}).to_excel(xw, sheet_name="README", index=False)
        if len(p):
            p.to_excel(xw, sheet_name="places", index=False)
        m.to_excel(xw, sheet_name="mouzas", index=False)
        t.to_excel(xw, sheet_name="tehsils", index=False)
        cc.to_excel(xw, sheet_name="cells", index=False)
        for ws in xw.book.worksheets:
            ws.freeze_panes = "B2"
            for col in ws.columns:
                width = max(len(str(c.value or "")) for c in list(col)[:200])
                ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 60)
except Exception as e:  # noqa: BLE001
    log.warning(f"Excel file not written: {e}")

log.info(f"wrote {OUT}: places {len(p)}, mouzas {len(m)}, tehsils {len(t)}, cells {len(cc)}")
if len(p):
    show = ["place_name", "place_type", "tehsil", "wealth_1km_mean", "wealth_quintile_district", "lst_1km_mean"]
    log.info("poorest 10 places:\n" + p[show].head(10).to_string(index=False))
    log.info("richest 10 places:\n" + p[show].tail(10).to_string(index=False))
log.info("tehsils:\n" + t[["tehsil", "wealth_mean", "wealth_rank_poorest_first", "lst_mean_c"]].to_string(index=False))
