"""01  Clean the base layers: mouzas, land use, DHS cluster points and buffers.

Fixes every issue found in docs/DATA_AUDIT.md:
  - mouza Shape_Area was computed in Web Mercator (38% too large)  -> recompute in UTM 43N
  - MOUZA_ID missing for 96 mouzas                                  -> key on PULSEID
  - land use has GeometryCollections, lines, points, slivers        -> polygons only, make_valid, drop < 10 m2
  - land use extends 1,317 km2 outside Lahore District              -> clip to the mouza outline
  - DHS: 214 gazetteered + 1 missing cluster                        -> keep GPS clusters (flag the rest)

Outputs
  Dataset/Processed/base.gpkg  layers: district, tehsil, mouza, landuse, dhs_points, dhs_buffers
  Dataset/Processed/shapefiles/Lahore_District_Boundary.shp, Lahore_Tehsil_Boundaries.shp
  Dataset/Processed/gee_upload/district_wgs84.geojson, dhs_buffers_wgs84.geojson  (for Earth Engine)

Run:  python scripts/01_clean_base_layers.py
"""
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import geopandas as gpd
import numpy as np
import pandas as pd

from lpvis.config import get_logger, load_config, raw_path
from lpvis.geo import accounting, district_outline, polygons_only

log = get_logger("01_base")
cfg = load_config()
CRS = cfg["project"]["crs_analysis"]
OUT = cfg["paths"]["processed"] / "base.gpkg"
UP = cfg["paths"]["processed"] / "gee_upload"
UP.mkdir(exist_ok=True)


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- mouza
m = gpd.read_file(raw_path(cfg, "mouza"), engine="pyogrio")
n0 = len(m)
m = m.to_crs(CRS)
m["geometry"] = m.geometry.make_valid()
m = m.rename(columns={"Mouza": "mouza_name", "Tehsil": "tehsil", "MOUZA_U": "mouza_urdu",
                      "STATUS": "record_status", "DIGITIZED": "digitized"})
m["PULSEID"] = m["PULSEID"].astype(int)
assert m["PULSEID"].is_unique, "PULSEID must be unique"
m["area_km2"] = m.area / 1e6
m = m[["PULSEID", "mouza_name", "mouza_urdu", "tehsil", "record_status", "digitized", "area_km2", "geometry"]]
accounting(log, "mouza", n0, len(m))
log.info(f"mouza total area {m.area_km2.sum():.1f} km2, tehsils {m.tehsil.nunique()}")

outline = district_outline(m)
district = gpd.GeoDataFrame({"name": ["Lahore District"], "area_km2": [outline.area / 1e6]},
                            geometry=[outline], crs=CRS)
tehsil = m.dissolve(by="tehsil", as_index=False)[["tehsil", "geometry"]]
tehsil["geometry"] = tehsil.geometry.make_valid()
tehsil["n_mouza"] = tehsil.tehsil.map(m.tehsil.value_counts())
tehsil["area_km2"] = tehsil.area / 1e6
log.info("tehsils (km2): " + tehsil.set_index("tehsil").area_km2.round(1).to_dict().__str__())

# ---------------------------------------------------------------- land use
lu_path = raw_path(cfg, "landuse")
log.info(f"land use file md5 {md5(lu_path)}")
lu = gpd.read_file(lu_path, engine="pyogrio")
n0 = len(lu)
lu = lu.to_crs(CRS)
lu = polygons_only(lu, log)
lu = gpd.clip(lu, district.geometry.iloc[0])
lu = lu[lu.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
lu["area_m2"] = lu.area
n_small = int((lu.area_m2 < 10).sum())
lu = lu[lu.area_m2 >= 10].copy()
lu = lu.rename(columns={"LandUse2": "lu_class", "Landuse": "lu_raw", "Name": "place_name"})
lu = lu[["src_fid", "lu_class", "lu_raw", "place_name", "area_m2", "geometry"]].reset_index(drop=True)
log.info(f"dropped {n_small:,} slivers < 10 m2")
accounting(log, "landuse", n0, len(lu))
assert lu.is_valid.all(), "invalid land use geometries remain"
summary = (lu.groupby("lu_class").area_m2.sum() / 1e6).sort_values(ascending=False)
log.info("land use inside district (km2):\n" + summary.round(1).to_string())

# ---------------------------------------------------------------- DHS points + buffers
d = gpd.read_file(raw_path(cfg, "dhs_gps"), engine="pyogrio")
n0 = len(d)
d = d[~((d.LATNUM == 0) & (d.LONGNUM == 0))].copy()
d["DHSCLUST"] = d["DHSCLUST"].astype(int)
d["keep"] = d["SOURCE"].isin(cfg["dhs"]["keep_sources"])
d["urban"] = (d["URBAN_RURA"] == "U").astype(int)
d = d[["DHSCLUST", "DHSREGNA", "URBAN_RURA", "urban", "SOURCE", "keep", "LATNUM", "LONGNUM", "geometry"]]
accounting(log, "dhs (drop 0,0)", n0, len(d))
log.info(f"DHS sources: {d.SOURCE.value_counts().to_dict()}  kept for training: {int(d.keep.sum())}")

# buffer each point in its own UTM zone (Pakistan spans zones 41-43), then return to WGS 84
d["utm_zone"] = (np.floor((d.LONGNUM + 180) / 6) + 1).astype(int)
bufs = []
for zone, part in d.groupby("utm_zone"):
    epsg = 32600 + zone
    p = part.to_crs(epsg)
    radius = np.where(p.urban == 1, cfg["dhs"]["buffer_urban_m"], cfg["dhs"]["buffer_rural_m"])
    p["geometry"] = p.geometry.buffer(radius, resolution=32)
    bufs.append(p.to_crs(4326))
buffers = gpd.GeoDataFrame(pd.concat(bufs), crs=4326).sort_values("DHSCLUST")

# ---------------------------------------------------------------- lahore clusters check
in_lhr = gpd.sjoin(d.to_crs(CRS), district[["geometry"]], predicate="within", how="inner")
log.info(f"DHS clusters inside Lahore: {len(in_lhr)} -> {sorted(in_lhr.DHSCLUST.tolist())}")
d["in_lahore"] = d.DHSCLUST.isin(in_lhr.DHSCLUST)

# ---------------------------------------------------------------- write
if OUT.exists():
    OUT.unlink()
district.to_file(OUT, layer="district", engine="pyogrio")
tehsil.to_file(OUT, layer="tehsil", engine="pyogrio")
m.to_file(OUT, layer="mouza", engine="pyogrio")
# shapefile copies for ArcGIS users
SHP = cfg["paths"]["processed"] / "shapefiles"
SHP.mkdir(exist_ok=True)
district.to_file(SHP / "Lahore_District_Boundary.shp", engine="pyogrio")
tehsil.to_file(SHP / "Lahore_Tehsil_Boundaries.shp", engine="pyogrio")
lu.to_file(OUT, layer="landuse", engine="pyogrio")
d.to_crs(CRS).to_file(OUT, layer="dhs_points", engine="pyogrio")
buffers.to_crs(CRS).to_file(OUT, layer="dhs_buffers", engine="pyogrio")

district.to_crs(4326).to_file(UP / "district_wgs84.geojson", driver="GeoJSON", engine="pyogrio")
buffers[buffers.keep | (buffers.SOURCE == "GAZ")][["DHSCLUST", "urban", "SOURCE", "geometry"]] \
    .to_file(UP / "dhs_buffers_wgs84.geojson", driver="GeoJSON", engine="pyogrio")
log.info(f"wrote {OUT}")
