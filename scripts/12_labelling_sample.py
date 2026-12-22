"""12  Draw the 400-cell sample for expert visual labelling (validation leg V4).

Stratified by zone x built-up tercile (NOT by predicted wealth, so raters stay blind and the sample
does not depend on the model). Cells must be at least half inside the district and at least 5% built-up.

Outputs (Results/labelling/)
  labelling_sheet.csv   cell_id, order, centre lon/lat, rater_1, rater_2, notes (blank columns to fill)
  labelling_cells.kml   open in Google Earth Pro: one outlined square per cell, named by order number

Run:  python scripts/12_labelling_sample.py [--n 400]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import geopandas as gpd
import numpy as np
import pandas as pd

from lpvis.config import get_logger, load_config

log = get_logger("12_label")
cfg = load_config()
P, O = cfg["paths"]["processed"], cfg["paths"]["outputs"]
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=400)
n_total = ap.parse_args().n

grid = gpd.read_file(P / "grid.gpkg", layer="grid")
cand = grid[(grid.frac_in_district >= 0.5) & (grid.built_share >= 0.05)].copy()
cand["built_t"] = pd.qcut(cand.built_share.rank(method="first"), 3, labels=[1, 2, 3]).astype(int)
strata = cand.groupby(["zone", "built_t"])
per = int(np.ceil(n_total / strata.ngroups))
rng = np.random.default_rng(cfg["model"]["random_state"])
# explicit loop: pandas 3 groupby.apply drops the grouping columns (zone) from the result
pick = pd.concat([g.sample(min(len(g), per), random_state=int(rng.integers(1e9))) for _, g in strata],
                 ignore_index=True)
pick = gpd.GeoDataFrame(pick, geometry="geometry", crs=grid.crs)
pick = pick.sample(frac=1, random_state=1).head(n_total).reset_index(drop=True)
pick["order"] = np.arange(1, len(pick) + 1)
log.info(f"sampled {len(pick)} cells from {len(cand):,} candidates; by zone {pick.zone.value_counts().to_dict()}")

w = pick.to_crs(4326)
c = pick.geometry.centroid.to_crs(4326)          # centroid in metres (UTM), then to lon/lat
sheet = pd.DataFrame({"order": pick.order, "cell_id": pick.cell_id, "lon": c.x.round(6), "lat": c.y.round(6),
                      "rater_1": "", "rater_2": "", "imagery_date": "", "notes": ""})
out = O / "labelling"
out.mkdir(exist_ok=True)
sheet.to_csv(out / "labelling_sheet.csv", index=False)

placemarks = []
for _, r in w.iterrows():
    coords = " ".join(f"{x:.6f},{y:.6f},0" for x, y in r.geometry.exterior.coords)
    placemarks.append(
        f"<Placemark><name>{r.order}</name><description>{r.cell_id}</description><styleUrl>#cell</styleUrl>"
        f"<Polygon><outerBoundaryIs><LinearRing><coordinates>{coords}</coordinates></LinearRing></outerBoundaryIs>"
        f"</Polygon></Placemark>")
kml = ("<?xml version='1.0' encoding='UTF-8'?><kml xmlns='http://www.opengis.net/kml/2.2'><Document>"
       "<name>LPVIS labelling cells</name><Style id='cell'><LineStyle><color>ff00ffff</color><width>2</width>"
       "</LineStyle><PolyStyle><fill>0</fill></PolyStyle></Style>" + "".join(placemarks) + "</Document></kml>")
(out / "labelling_cells.kml").write_text(kml, encoding="utf-8")
log.info(f"wrote {out / 'labelling_sheet.csv'} and labelling_cells.kml")
