"""15  Web map: GeoJSON layers (web/data/) and the standalone offline map (web/lpvis_map.html).

Both come from the step 31 final layer: wealth ranked over inhabited cells only, wealth x heat on assessed cells,
priority cells with their bootstrap probability. The map page is built from web/lpvis_map_template.html, so it
always shows the current numbers.

Run:  python scripts/15_export_web.py
Open web/lpvis_map.html in any browser (works offline), or run bat_Files/run_api.bat.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from lpvis.config import ROOT, get_logger, load_config, rpath

log = get_logger("15_web")
cfg = load_config()
P, O = cfg["paths"]["processed"], cfg["paths"]["outputs"]
WEB = ROOT / "web" / "data"
WEB.mkdir(parents=True, exist_ok=True)


def write(gdf, name, cols):
    gdf = gdf[cols + ["geometry"]].to_crs(4326).copy()
    gdf["geometry"] = shapely.set_precision(gdf.geometry.values, 1e-5)
    for c in gdf.columns:
        if gdf[c].dtype.kind == "f":
            gdf[c] = gdf[c].round(3)
    gdf.to_file(WEB / f"{name}.geojson", driver="GeoJSON", engine="pyogrio")
    log.info(f"{name}.geojson: {len(gdf):,} features")


layer = sorted(n for n in gpd.list_layers(P / "lpvis_final.gpkg").name if n.startswith("lpvis_final_"))[-1]
year = int(layer.rsplit("_", 1)[1])
cells = gpd.read_file(P / "lpvis_final.gpkg", layer=layer)
for c in ["inhabited", "assessed", "priority", "confident", "wide_interval"]:
    cells[c] = cells[c].fillna(False).astype(bool)
cols = [c for c in ["cell_id", "zone", "mouza_name", "tehsil", "wealth_native", "wealth_lo", "wealth_hi",
                    "inhabited", "wealth_quintile", "wide_interval", "lst_summer_c", "lst_masked_c", "assessed",
                    "biv_code", "priority", "p_priority", "confident"] if c in cells]
write(cells, "cells", cols)

mouza = gpd.read_file(P / "base.gpkg", layer="mouza")
fm = pd.read_csv(rpath(f"final_mouza_{year}.csv")).drop(columns=["mouza_name", "tehsil"])
wm = pd.read_csv(P / "wealth_mouza.csv").query("year == @year")[["PULSEID", "wealth_mean"]]   # building-weighted
mz_out = mouza.merge(wm, on="PULSEID", how="left").merge(fm, on="PULSEID", how="left")
write(mz_out, "mouzas", [c for c in ["PULSEID", "mouza_name", "tehsil", "wealth_mean", "inhabited_cells",
                                     "share_inhabited_in_poorest_quintile", "priority_cells",
                                     "expected_priority_cells", "confident_cells"] if c in mz_out.columns])

# ------------------------------------------------------------------ standalone map (data embedded)
X0, Y0 = 73.95, 31.15
ZONE = {"rural": 0, "peri_urban": 1, "urban_core": 2}
c4 = cells.to_crs(4326)
c4["mkey"] = list(zip(c4.mouza_name.fillna("").astype(str), c4.tehsil.fillna("").astype(str)))
names = list(dict.fromkeys(c4.mkey))
name_idx = {k: i for i, k in enumerate(names)}


def r3(v):
    return None if pd.isna(v) else round(float(v), 3)


rows = []
for r in c4.itertuples():
    ring = list(r.geometry.exterior.coords)[:4]
    corners = [int(round(v)) for x, y in ring for v in ((x - X0) * 1e5, (y - Y0) * 1e5)]
    biv = int(r.biv_code[1]) * 10 + int(r.biv_code[3]) if isinstance(r.biv_code, str) and len(r.biv_code) == 4 else 0
    rows.append(corners + [r3(r.wealth_native), r3(r.wealth_lo), r3(r.wealth_hi),
                           0 if pd.isna(r.wealth_quintile) else int(r.wealth_quintile),
                           None if pd.isna(r.lst_summer_c) else round(float(r.lst_summer_c), 1), biv,
                           int(r.priority), ZONE.get(r.zone, 0),
                           name_idx[r.mkey], int(r.wide_interval),
                           r3(r.p_priority), int(r.confident), int(r.inhabited), int(r.assessed)])

mz4 = mouza.to_crs(4326)
mz4["geometry"] = mz4.geometry.simplify(0.0002)
mzrows = []
for r in mz4.itertuples():
    geoms = getattr(r.geometry, "geoms", [r.geometry])
    rings = [[int(round(v)) for x, y in g.exterior.coords for v in ((x - X0) * 1e4, (y - Y0) * 1e4)]
             for g in geoms if g is not None and not g.is_empty]
    mzrows.append({"n": str(r.mouza_name), "t": str(r.tehsil), "r": rings})

top = (pd.read_csv(rpath(f"final_mouza_{year}.csv")).sort_values("expected_priority_cells", ascending=False).head(12))
toprows = [[str(t.mouza_name), str(t.tehsil), int(t.priority_cells), int(t.assessed_cells),
            round(float(t.expected_priority_cells), 1)] for t in top.itertuples()]
data = {"x0": X0, "y0": Y0, "cells": rows, "mz": mzrows, "mzn": [list(k) for k in names], "top": toprows}

meta = json.loads((O / "models" / "best_model.json").read_text())
n_inh, n_ass = int(cells.inhabited.sum()), int(cells.assessed.sum())
n_pri, n_conf = int(cells.priority.sum()), int(cells.confident.sum())
stats = (f"<span><b>{len(cells):,}</b> cells</span><span><b>{n_inh:,}</b> inhabited</span>"
         f"<span><b>{n_pri}</b> priority cells (<b>{n_conf}</b> confident)</span>"
         f"<span>DHS spatial CV ρ <b>{meta['cv_spearman']:.2f}</b></span>"
         f"<span>independent expert ρ <b>0.65</b></span>")
notes = f"""<p class="note"><strong>Wealth</strong> is a relative index predicted from open satellite data (Satellite Embedding, Landsat, VIIRS night lights, Open Buildings footprints) with a ridge model trained on {meta.get('n_train', 346)} DHS 2017-18 clusters. It ranks cells against each other; it is not a poverty line. Quintiles rank the {n_inh:,} <em>inhabited</em> cells (at least one building and 50 residents); grey cells are not ranked.</p>
      <p class="note"><strong>Priority</strong> cells are in the poorest third and the hottest third of {n_ass:,} assessed cells (inhabited, with summer surface temperature measured away from cropland, Landsat May to June 2020 to 2024). <strong>p</strong> is the share of 1,000 bootstrap refits in which a cell is a priority cell; thick outlines mark p ≥ 0.8.</p>
      <p class="note"><strong>Limits.</strong> Inside the dense urban core the ranking is weak (urban DHS clusters ρ 0.58; Meta's index ρ 0.11), the 13 DHS clusters in Lahore cannot validate it, and the mouzas that lead the priority list change with the heat measure. Use the interval and p, not one cell's colour.</p>
      <p class="note"><strong>Intervals</strong> are 80% prediction intervals calibrated on held-out DHS clusters (cross-fitted coverage 0.80). Area-level planning estimates only: never use them to judge a household.</p>"""

tpl = (ROOT / "web" / "lpvis_map_template.html").read_text(encoding="utf-8")
html = (tpl.replace("/*__LPVIS_DATA__*/", json.dumps(data, separators=(",", ":"), ensure_ascii=False))
           .replace("/*__STATS__*/", stats).replace("/*__NOTES__*/", notes))
(ROOT / "web" / "lpvis_map.html").write_text(html, encoding="utf-8")
log.info(f"lpvis_map.html: {len(rows):,} cells, {len(mzrows)} mouzas, {n_pri} priority / {n_conf} confident, "
         f"{len(html) / 1e6:.1f} MB")
