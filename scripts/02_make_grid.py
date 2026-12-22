"""02  Build the 500 m analysis grid for Lahore District.

Each cell gets: cell_id, share inside the district, land use class shares, built-up share,
zone (urban_core / peri_urban / rural) and its majority mouza (PULSEID, name, tehsil).

Outputs
  Dataset/Processed/grid.gpkg                      layer grid (EPSG:32643)
  Dataset/Processed/gee_upload/lahore_grid_500m.shp  (WGS 84, cell_id only) -> upload as a GEE asset

Run:  python scripts/02_make_grid.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import geopandas as gpd

from lpvis.config import get_logger, load_config
from lpvis.geo import BUILT_CLASSES, assign_zone, class_shares, make_grid, majority_join

log = get_logger("02_grid")
cfg = load_config()
CRS = cfg["project"]["crs_analysis"]
P = cfg["paths"]["processed"]
G = cfg["grid"]

base = P / "base.gpkg"
district = gpd.read_file(base, layer="district")
mouza = gpd.read_file(base, layer="mouza")
lu = gpd.read_file(base, layer="landuse")

grid = make_grid(district.geometry.iloc[0], CRS, G["cell_size_m"])
log.info(f"grid cells touching district: {len(grid):,}")

shares = class_shares(grid, lu, "lu_class")
grid = grid.join(shares, on="cell_id")
built_cols = ["lu_" + c.lower().replace(" ", "_") for c in BUILT_CLASSES]
built_cols = [c for c in built_cols if c in grid.columns]
grid["built_share"] = grid[built_cols].sum(axis=1).clip(0, 1)
grid["zone"] = assign_zone(grid["built_share"], G["urban_core_min_built"], G["periurban_min_built"]).values

mz = majority_join(grid, mouza, ["PULSEID", "mouza_name", "tehsil"])
grid = grid.join(mz, on="cell_id")

log.info("cells by zone: " + str(grid.zone.value_counts().to_dict()))
log.info(f"cells without a mouza: {int(grid.PULSEID.isna().sum())}")
assert grid.cell_id.is_unique

out = P / "grid.gpkg"
grid.to_file(out, layer="grid", engine="pyogrio")
up = P / "gee_upload"
up.mkdir(exist_ok=True)
g84 = grid[["cell_id", "geometry"]].to_crs(4326)
g84.to_file(up / "lahore_grid_500m.shp", engine="pyogrio")
g84.to_file(up / "lahore_grid_500m_wgs84.geojson", driver="GeoJSON", engine="pyogrio")
log.info(f"wrote {out} and gee_upload/lahore_grid_500m(.shp/_wgs84.geojson)")
