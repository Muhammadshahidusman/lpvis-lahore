"""Vector helpers (geopandas / shapely 2). Imported only by scripts that need GIS."""
from __future__ import annotations

import numpy as np
import pandas as pd
import geopandas as gpd
import shapely
from shapely.geometry import box

POLY_TYPES = {"Polygon", "MultiPolygon"}

BUILT_CLASSES = {
    "Residential", "Commercial", "Village", "Industrial", "Institutional", "Educational", "Health",
    "Sparsely Builtup", "Transportation", "Religious", "Historical or Cultural", "Utility", "Military",
    "Recreational",
}


def accounting(log, stage: str, n_in: int, n_out: int):
    log.info(f"[{stage}] {n_in:,} in -> {n_out:,} out ({n_in - n_out:+,} removed)")


def polygons_only(gdf: gpd.GeoDataFrame, log=None) -> gpd.GeoDataFrame:
    """make_valid, then explode GeometryCollections / multiparts and keep polygon parts only."""
    n0 = len(gdf)
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    gdf["src_fid"] = gdf.index
    gdf["geometry"] = shapely.make_valid(gdf.geometry.values)
    parts = gdf.explode(index_parts=False, ignore_index=True)
    # a GeometryCollection may explode into further collections in old geopandas; loop until flat
    while (parts.geom_type == "GeometryCollection").any():
        parts = parts.explode(index_parts=False, ignore_index=True)
    parts = parts[parts.geom_type.isin(POLY_TYPES)].copy()
    if log:
        log.info(f"[polygons_only] {n0:,} features -> {len(parts):,} polygon parts "
                 f"from {parts.src_fid.nunique():,} source features")
    return parts


def district_outline(mouza: gpd.GeoDataFrame) -> shapely.Geometry:
    geom = mouza.geometry.union_all() if hasattr(mouza.geometry, "union_all") else mouza.geometry.unary_union
    return shapely.make_valid(geom)


def make_grid(outline: shapely.Geometry, crs, cell: float = 500.0) -> gpd.GeoDataFrame:
    """Square grid aligned to multiples of `cell` metres; keep cells touching the outline."""
    x0, y0, x1, y1 = outline.bounds
    x0, y0 = np.floor(x0 / cell) * cell, np.floor(y0 / cell) * cell
    xs = np.arange(x0, x1, cell)
    ys = np.arange(y0, y1, cell)
    cells = [box(x, y, x + cell, y + cell) for y in ys for x in xs]
    g = gpd.GeoDataFrame(geometry=cells, crs=crs)
    g = g[g.intersects(outline)].copy()
    g["frac_in_district"] = g.intersection(outline).area / (cell * cell)
    g["cell_x"] = (g.geometry.bounds.minx // cell).astype(int)
    g["cell_y"] = (g.geometry.bounds.miny // cell).astype(int)
    g["cell_id"] = "C" + g.cell_x.astype(str) + "_" + g.cell_y.astype(str)
    return g.reset_index(drop=True)


def class_shares(grid: gpd.GeoDataFrame, polys: gpd.GeoDataFrame, class_col: str,
                 id_col: str = "cell_id") -> pd.DataFrame:
    """Area share of each class inside each cell (columns: lu_<class>)."""
    ov = gpd.overlay(grid[[id_col, "geometry"]], polys[[class_col, "geometry"]], how="intersection",
                     keep_geom_type=True)
    ov["a"] = ov.area
    cell_area = grid.set_index(id_col).area
    piv = ov.pivot_table(index=id_col, columns=class_col, values="a", aggfunc="sum").fillna(0)
    piv = piv.div(cell_area.reindex(piv.index), axis=0)
    piv.columns = ["lu_" + str(c).lower().replace(" ", "_") for c in piv.columns]
    return piv.reindex(grid[id_col]).fillna(0)


def majority_join(grid: gpd.GeoDataFrame, zones: gpd.GeoDataFrame, cols: list[str],
                  id_col: str = "cell_id") -> pd.DataFrame:
    """For each cell, attributes of the zone polygon covering most of its area."""
    ov = gpd.overlay(grid[[id_col, "geometry"]], zones[cols + ["geometry"]], how="intersection",
                     keep_geom_type=True)
    ov["a"] = ov.area
    best = ov.sort_values("a", ascending=False).drop_duplicates(id_col)
    return best.set_index(id_col)[cols].reindex(grid[id_col])


def assign_zone(built_share: pd.Series, urban_min: float, peri_min: float) -> pd.Series:
    return pd.Series(np.where(built_share >= urban_min, "urban_core",
                              np.where(built_share >= peri_min, "peri_urban", "rural")),
                     index=built_share.index)
