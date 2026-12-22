"""06  OpenStreetMap features per grid cell, from the local Lahore extract made by script 00.

Per cell: road density (km per km2) by road class, and distance (km) from the cell centre to the
nearest health facility (hospital, clinic, doctors) and education facility (school, college,
university, kindergarten). Point and polygon POIs are both used (polygons via a point inside them).
Lahore only: these are within-city features, not used in the national DHS model.

Input   ../Dataset/OSM/lahore_osm_<date>.gpkg   (newest file is used)
Outputs ../Dataset/Processed/osm_facilities.gpkg, ../Dataset/Processed/osm_grid_features.csv

Run:  python scripts/06_osm_features.py      (or double-click run_06.bat)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from lpvis.config import get_logger, load_config

log = get_logger("06_osm")
cfg = load_config()
CRS = cfg["project"]["crs_analysis"]
P = cfg["paths"]["processed"]
OSM_DIR = cfg["paths"]["raw"] / "OSM"

files = sorted(OSM_DIR.glob("lahore_osm_*.gpkg"))
if not files:
    sys.exit(f"No lahore_osm_*.gpkg in {OSM_DIR}. Run run_00_osm.bat first.")
src = files[-1]
log.info(f"OSM source: {src.name}")

ROAD_GROUPS = {
    "major": {"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link"},
    "secondary": {"secondary", "secondary_link", "tertiary", "tertiary_link"},
    "local": {"residential", "living_street", "unclassified", "service"},
}
HEALTH = {"hospital", "clinic", "doctors"}
EDUCATION = {"school", "college", "university", "kindergarten"}

grid = gpd.read_file(P / "grid.gpkg", layer="grid")
cell_km2 = grid.set_index("cell_id").area / 1e6

# ---------------------------------------------------------------- roads
roads = gpd.read_file(src, layer="gis_osm_roads_free", engine="pyogrio", columns=["fclass"]).to_crs(CRS)
roads["group"] = "other"
for g, vals in ROAD_GROUPS.items():
    roads.loc[roads.fclass.isin(vals), "group"] = g
roads = roads[roads.group != "other"]
log.info("road segments used: " + str(roads.group.value_counts().to_dict()))
ov = gpd.overlay(grid[["cell_id", "geometry"]], roads[["group", "geometry"]], how="intersection", keep_geom_type=True)
ov["km"] = ov.length / 1000
dens = ov.pivot_table(index="cell_id", columns="group", values="km", aggfunc="sum").fillna(0)
dens = dens.div(cell_km2.reindex(dens.index), axis=0)
dens.columns = [f"road_{c}_km_per_km2" for c in dens.columns]
dens["road_all_km_per_km2"] = dens.sum(axis=1)

# ---------------------------------------------------------------- facilities (points + polygons)
pts = gpd.read_file(src, layer="gis_osm_pois_free", engine="pyogrio", columns=["fclass", "name"])
polys = gpd.read_file(src, layer="gis_osm_pois_a_free", engine="pyogrio", columns=["fclass", "name"])
polys["geometry"] = polys.geometry.representative_point()
fac = pd.concat([pts, polys], ignore_index=True)
fac = gpd.GeoDataFrame(fac, geometry="geometry", crs=pts.crs).to_crs(CRS)
fac["kind"] = np.where(fac.fclass.isin(HEALTH), "health", np.where(fac.fclass.isin(EDUCATION), "education", None))
fac = fac[fac.kind.notna()].reset_index(drop=True)
log.info("facilities: " + str(fac.groupby(["kind", "fclass"]).size().to_dict()))

cent = np.column_stack([grid.centroid.x, grid.centroid.y])
out = pd.DataFrame({"cell_id": grid.cell_id})
for kind in ["health", "education"]:
    sel = fac[fac.kind == kind]
    d, _ = cKDTree(np.column_stack([sel.geometry.x, sel.geometry.y])).query(cent)
    out[f"dist_{kind}_km"] = d / 1000
    counts = gpd.sjoin(sel[["geometry"]], grid[["cell_id", "geometry"]], predicate="within").cell_id.value_counts()
    out[f"n_{kind}_in_cell"] = out.cell_id.map(counts).fillna(0).astype(int)
out = out.merge(dens, left_on="cell_id", right_index=True, how="left").fillna(0)

fac.to_file(P / "osm_facilities.gpkg", layer="facilities", engine="pyogrio")
out.to_csv(P / "osm_grid_features.csv", index=False)
log.info(f"wrote osm_grid_features.csv for {len(out):,} cells; median distance to health "
         f"{out.dist_health_km.median():.2f} km, to education {out.dist_education_km.median():.2f} km")
