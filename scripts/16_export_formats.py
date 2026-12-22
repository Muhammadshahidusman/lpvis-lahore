"""16  Export every dataset and result in standard formats, by type.

  vector (GeoPackage layers)   -> Shapefile  (.shp + .dbf + .shx + .prj + .cpg, UTF-8)
  tables (CSV)                 -> Excel      (.xlsx, one sheet per table)
  500 m grid values            -> GeoTIFF    (one single-band raster per variable, EPSG:32643, 500 m)

Shapefile field names are limited to 10 characters: long names are shortened and every layer gets a
<layer>_fields.csv listing the original and short names.

Sources:  ../Dataset/Processed/*.gpkg, *.csv   ../Dataset/OSM/lahore_osm_*.gpkg   ../Results/<sub-folder>/*.csv
          (never ../Results/private_DHS/ or DHS-derived Processed tables)
Outputs:  ../Dataset/Exports/{Shapefile,Excel,GeoTIFF}/   and   ../Results/Exports/{Shapefile,Excel,GeoTIFF}/

Run again any time new results exist (wealth maps, poverty-heat classes): it only rewrites outputs.
Run:  python scripts/16_export_formats.py [--results-only]     (or double-click run_16.bat / run_16_results.bat)
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import rasterio
from rasterio.transform import from_origin

from lpvis.config import get_logger, load_config

log = get_logger("16_export")
cfg = load_config()
RAW, P, R = cfg["paths"]["raw"], cfg["paths"]["processed"], cfg["paths"]["outputs"]
CRS = cfg["project"]["crs_analysis"]
CELL = cfg["grid"]["cell_size_m"]
EXCEL_MAX_ROWS = 1_048_575
MAX_EXCEL_CELLS = 3_000_000   # bigger tables take >10 min in openpyxl; their CSV stays in Processed/


def out_dirs(base: Path) -> dict:
    d = {k: base / "Exports" / k for k in ("Shapefile", "Excel", "GeoTIFF")}
    for p in d.values():
        p.mkdir(parents=True, exist_ok=True)
    return d


D_DATA, D_RES = out_dirs(RAW), out_dirs(R)


# ------------------------------------------------------------------ shapefile
def short_names(cols: list[str]) -> dict:
    """Map column names to unique names of at most 10 characters."""
    out, used = {}, set()
    for c in cols:
        s = re.sub(r"[^A-Za-z0-9_]", "_", c)
        for a, b in [("agricultural_or_open_space", "agri"), ("canal_or_drainage", "canal"),
                     ("historical_or_cultural", "hist"), ("sparsely_builtup", "sparse"),
                     ("transportation", "transp"), ("institutional", "instit"), ("recreational", "recr"),
                     ("educational", "edu"), ("residential", "resid"), ("commercial", "comm"),
                     ("industrial", "indus"), ("graveyard", "grave"), ("_km_per_km2", "_kmkm2"),
                     ("frac_in_district", "frac_in"), ("built_share", "built"), ("mouza_name", "mouza"),
                     ("mouza_urdu", "mouza_ur"), ("record_status", "rec_stat")]:
            s = s.replace(a, b)
        s = s[:10]
        base, i = s, 1
        while s.lower() in used:
            tag = str(i)
            s = base[:10 - len(tag)] + tag
            i += 1
        used.add(s.lower())
        out[c] = s
    return out


def to_shapefile(gdf: gpd.GeoDataFrame, name: str, folder: Path):
    gdf = gdf.copy()
    for c in gdf.columns:
        if c == gdf.geometry.name:
            continue
        if gdf[c].dtype == bool:
            gdf[c] = gdf[c].astype(int)
        elif str(gdf[c].dtype).startswith("datetime"):
            gdf[c] = gdf[c].astype(str)
    cols = [c for c in gdf.columns if c != gdf.geometry.name]
    mapping = short_names(cols)
    gdf = gdf.rename(columns=mapping)
    if any(k != v for k, v in mapping.items()):
        pd.DataFrame({"original_name": list(mapping), "shapefile_name": list(mapping.values())}) \
            .to_csv(folder / f"{name}_fields.csv", index=False)
    gtypes = set(gdf.geom_type.dropna().unique())
    if gtypes & {"Polygon", "MultiPolygon"} and gtypes - {"Polygon", "MultiPolygon"}:
        gdf = gdf[gdf.geom_type.isin(["Polygon", "MultiPolygon"])]
    gdf.to_file(folder / f"{name}.shp", engine="pyogrio", encoding="UTF-8", promote_to_multi=True)
    log.info(f"  shapefile {name}.shp  ({len(gdf):,} features)")


def export_gpkg(path: Path, folder: Path, prefix: str = ""):
    layers = [l for l, _ in pyogrio.list_layers(path)]
    for layer in layers:
        gdf = gpd.read_file(path, layer=layer, engine="pyogrio")
        if len(gdf) == 0:
            log.info(f"  skipped empty layer {layer}")
            continue
        if len(layers) == 1 and prefix:
            name = prefix.rstrip("_")
        else:
            name = prefix + layer.replace("gis_osm_", "").replace("_free", "")
        to_shapefile(gdf, name, folder)


# ------------------------------------------------------------------ excel
def to_excel(df: pd.DataFrame, path: Path, sheet: str = "data"):
    if df.size > MAX_EXCEL_CELLS:
        log.info(f"  skipped excel {path.name}: {df.size:,} cells; use the CSV instead")
        return
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        n = max(1, int(np.ceil(len(df) / EXCEL_MAX_ROWS)))
        for i in range(n):
            part = df.iloc[i * EXCEL_MAX_ROWS:(i + 1) * EXCEL_MAX_ROWS]
            part.to_excel(xw, sheet_name=(sheet if n == 1 else f"{sheet}_{i + 1}")[:31], index=False)
    log.info(f"  excel {path.name}  ({len(df):,} rows x {df.shape[1]} columns)")


# ------------------------------------------------------------------ geotiff
def grid_frame() -> pd.DataFrame:
    g = gpd.read_file(P / "grid.gpkg", layer="grid", engine="pyogrio")
    df = pd.DataFrame(g.drop(columns="geometry"))
    df["zone_code"] = df.zone.map({"rural": 1, "peri_urban": 2, "urban_core": 3})
    osm = P / "osm_grid_features.csv"
    if osm.exists():
        df = df.merge(pd.read_csv(osm), on="cell_id", how="left")
    return df


def to_geotiffs(df: pd.DataFrame, columns: list[str], folder: Path, prefix: str):
    x0, x1 = df.cell_x.min(), df.cell_x.max()
    y0, y1 = df.cell_y.min(), df.cell_y.max()
    width, height = int(x1 - x0 + 1), int(y1 - y0 + 1)
    transform = from_origin(x0 * CELL, (y1 + 1) * CELL, CELL, CELL)
    col_idx = (df.cell_x - x0).to_numpy(int)
    row_idx = (y1 - df.cell_y).to_numpy(int)
    for c in columns:
        if c not in df or not pd.api.types.is_numeric_dtype(df[c]):
            continue
        arr = np.full((height, width), -9999.0, dtype="float32")
        arr[row_idx, col_idx] = df[c].to_numpy("float32")
        arr[np.isnan(arr)] = -9999.0
        prof = dict(driver="GTiff", height=height, width=width, count=1, dtype="float32", crs=CRS,
                    transform=transform, nodata=-9999.0, compress="deflate", tiled=True,
                    blockxsize=256, blockysize=256)
        with rasterio.open(folder / f"{prefix}{c}.tif", "w", **prof) as dst:
            dst.write(arr, 1)
            dst.set_band_description(1, c)
    log.info(f"  geotiff: {len([c for c in columns if c in df])} rasters {width} x {height} cells at {CELL} m -> {folder.name}")


def read_table(path: Path):
    """CSV -> DataFrame, or None for an empty file (e.g. a validation table with no legs yet)."""
    try:
        return pd.read_csv(path, low_memory=False)
    except pd.errors.EmptyDataError:
        log.info(f"  skipped empty {path.name}")
        return None


# ================================================================== run
RESULTS_ONLY = "--results-only" in sys.argv
if not RESULTS_ONLY:
    log.info("DATA -> Dataset/Exports")
for gp in ([] if RESULTS_ONLY else sorted(P.glob("*.gpkg"))):
    if gp.name.startswith(("wealth_", "poverty_heat", "lpvis_final")):
        continue  # results (exported below) or the step 14 audit layer
    export_gpkg(gp, D_DATA["Shapefile"], prefix=f"{gp.stem}_" if gp.stem not in ("base", "grid") else "")
osm_files = sorted((RAW / "OSM").glob("lahore_osm_*.gpkg"))
if osm_files and not RESULTS_ONLY:
    (D_DATA["Shapefile"] / "OSM").mkdir(exist_ok=True)
    export_gpkg(osm_files[-1], D_DATA["Shapefile"] / "OSM", prefix="osm_")
for csv in ([] if RESULTS_ONLY else sorted(P.glob("*.csv"))):
    if csv.stem.startswith(("wealth_", "poverty_heat", "lpvis_final", "dhs_", "features_dhs", "_v4")):
        continue  # results (exported below) or DHS-derived tables, which are never exported
    t = read_table(csv)
    if t is not None:
        to_excel(t, D_DATA["Excel"] / f"{csv.stem}.xlsx")
if (P / "grid.gpkg").exists() and not RESULTS_ONLY:
    gdf = grid_frame()
    to_excel(gdf, D_DATA["Excel"] / "grid_attributes.xlsx", "grid")
    numeric = [c for c in gdf.columns if c not in ("cell_x", "cell_y", "PULSEID") and pd.api.types.is_numeric_dtype(gdf[c])]
    to_geotiffs(gdf, numeric, D_DATA["GeoTIFF"], "grid_")

log.info("RESULTS -> Results/Exports")
# final layer (step 31) and the per-year wealth grid; the step 14 all-cell overlay is an audit file, not exported
for gp in sorted(P.glob("lpvis_final*.gpkg")) + sorted(P.glob("wealth_*.gpkg")):
    export_gpkg(gp, D_RES["Shapefile"])
# result tables by sub-folder; private_DHS/ (DHS-derived) is never exported
for sub in ["final", "validation", "uncertainty", "heat", "models"]:
    folder = R / sub
    if not folder.exists():
        continue
    (D_RES["Excel"] / sub).mkdir(parents=True, exist_ok=True)
    for csv in sorted(folder.glob("*.csv")):
        t = read_table(csv)
        if t is not None:
            to_excel(t, D_RES["Excel"] / sub / f"{csv.stem}.xlsx")
wealth = P / "wealth_500m.csv"
cells = None
if wealth.exists() and (P / "grid.gpkg").exists():
    w = pd.read_csv(wealth)
    cells = gpd.read_file(P / "grid.gpkg", layer="grid", engine="pyogrio")[["cell_id", "cell_x", "cell_y"]]
    for year, part in w.groupby("year"):
        part = cells.merge(part, on="cell_id")
        # no quintile here: the per-year file ranks ALL cells; ranked quintiles are in the final layer below
        cols = [c for c in ["wealth_native", "wealth_smoothed", "wealth_lo", "wealth_hi", "interval_width",
                            "lst_summer_c"] if c in part]
        to_geotiffs(part, cols, D_RES["GeoTIFF"], f"{year}_")
    to_excel(w.rename(columns={"wealth_quintile": "wealth_quintile_allcells", "wealth_pct": "wealth_pct_allcells"}),
             D_RES["Excel"] / "wealth_500m.xlsx")
final_csv = sorted(P.glob("lpvis_final_cells_*.csv"))
if final_csv and cells is not None:
    f = pd.read_csv(final_csv[-1])
    yr = int(f.year.iloc[0])
    full = cells.merge(f, on="cell_id", how="left")           # same raster extent as the per-year files
    to_geotiffs(full, ["inhabited", "wealth_quintile", "wealth_tercile_zone", "lst_masked_c", "assessed", "priority",
                       "p_priority", "confident"], D_RES["GeoTIFF"], f"{yr}_final_")
    to_excel(f, D_RES["Excel"] / f"lpvis_final_cells_{yr}.xlsx")
for csv in ["wealth_mouza.csv", "wealth_tehsil.csv"]:
    if (P / csv).exists():
        to_excel(pd.read_csv(P / csv), D_RES["Excel"] / csv.replace(".csv", ".xlsx"))
log.info("done")
