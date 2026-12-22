"""07  Turn Earth Engine CSV exports into model-ready feature tables.

Put the CSVs from Drive/LPVIS_exports into Dataset/GEE_Exports/ first.

Outputs (Dataset/Processed/)
  features_dhs.csv        one row per DHS cluster: features averaged over the survey years 2017-2018 + label
  features_grid.csv       one row per cell and year (2017..2024) + OSM + LST + zone
  features_districts.csv  one row per Pakistan district (PSLM year 2019) + PSLM wealth label
  district_name_map.csv   PSLM <-> GAUL district names with a match score; fix low scores by hand and
                          save the corrected file as Dataset/External/district_name_map.csv (it then wins)

Run:  python scripts/07_build_feature_tables.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import geopandas as gpd
import numpy as np
import pandas as pd

from lpvis.config import get_logger, load_config
from lpvis.features import (district_weighted_means, match_districts, read_exports, tidy_classic,
                            tidy_embeddings)

log = get_logger("07_features")
cfg = load_config()
P, E, X = cfg["paths"]["processed"], cfg["paths"]["gee_exports"], cfg["paths"]["external"]


def morphology(prefix: str, id_col: str) -> pd.DataFrame:
    """Static building-footprint features from step 05c (one epoch, ~2022-23); empty if not exported yet."""
    files = sorted(f for f in E.glob(f"{prefix}_bmorph_2023*.csv") if "(" not in f.name)
    if not files:
        return pd.DataFrame()
    m = pd.concat([pd.read_csv(f) for f in files], ignore_index=True).drop_duplicates(subset=id_col)
    m["bm_area_median_log"] = np.log(pd.to_numeric(m.bm_area_median, errors="coerce"))
    return m[[id_col, "bm_n", "bm_count_ha", "bm_area_median_log", "bm_small_share", "bm_large_share",
              "bm_area_cv", "bm_cover"]]


def merge_parts(prefix_id: str, id_col: str) -> pd.DataFrame:
    emb = tidy_embeddings(read_exports(E, f"{prefix_id}_embeddings", id_col))
    cla = tidy_classic(read_exports(E, f"{prefix_id}_classic", id_col))
    if emb.empty and cla.empty:
        return pd.DataFrame()
    if emb.empty:
        return cla
    if cla.empty:
        return emb
    return emb.merge(cla, on=[id_col, "year"], how="outer")


# ---------------------------------------------------------------- DHS
dhs = merge_parts("dhs", "DHSCLUST")
if not dhs.empty:
    feat = dhs[dhs.year.isin([2017, 2018])].groupby("DHSCLUST").mean(numeric_only=True).drop(columns="year")
    labels = pd.read_csv(P / "dhs_clusters.csv")
    out = labels.merge(feat, left_on="DHSCLUST", right_index=True, how="inner")
    bm = morphology("dhs", "DHSCLUST")
    if not bm.empty:
        out = out.merge(bm, on="DHSCLUST", how="left")
        log.info(f"added building morphology to {int(out.bm_n.notna().sum())} clusters")
    out.to_csv(P / "features_dhs.csv", index=False)
    log.info(f"features_dhs.csv: {len(out)} clusters, {feat.shape[1]} features")
else:
    log.warning("no dhs_* exports found in Dataset/GEE_Exports")

# ---------------------------------------------------------------- grid
grid_feat = merge_parts("grid", "cell_id")
if not grid_feat.empty:
    grid = gpd.read_file(P / "grid.gpkg", layer="grid")
    keep = ["cell_id", "zone", "built_share", "PULSEID", "mouza_name", "tehsil", "frac_in_district"]
    lu_cols = [c for c in grid.columns if c.startswith("lu_")]
    g = grid[keep + lu_cols].copy()
    g["x"], g["y"] = grid.centroid.x, grid.centroid.y
    out = g.merge(grid_feat, on="cell_id", how="left")
    lst_all = sorted(E.glob("grid_lst_*_*.csv"))
    if lst_all:
        lst = pd.read_csv(lst_all[-1]).rename(columns={"lst_c": "lst_summer_c"})
        out = out.merge(lst, on="cell_id", how="left")
    bm = morphology("grid", "cell_id")
    if not bm.empty:
        out = out.merge(bm, on="cell_id", how="left")
        log.info(f"added building morphology to {bm.cell_id.nunique():,} cells")
    osm = P / "osm_grid_features.csv"
    if osm.exists():
        out = out.merge(pd.read_csv(osm), on="cell_id", how="left")
    out.to_csv(P / "features_grid.csv", index=False)
    log.info(f"features_grid.csv: {out.cell_id.nunique():,} cells x {out.year.nunique()} years")

# ---------------------------------------------------------------- districts (PSLM joint model)
wsum = read_exports(E, "districts_wsum", "ADM2_NAME")
if not wsum.empty:
    dmeans = district_weighted_means(wsum)
    pslm = pd.read_csv(P / "pslm_districts.csv")
    manual = X / "district_name_map.csv"
    if manual.exists():
        nm = pd.read_csv(manual)
        log.info("using the hand-checked Dataset/External/district_name_map.csv")
    else:
        nm = match_districts(pslm.district_name, dmeans.ADM2_NAME)
        nm.to_csv(P / "district_name_map.csv", index=False)
        log.info(f"auto-matched {int((nm.score >= 0.82).sum())}/{len(nm)} districts; "
                 f"review Dataset/Processed/district_name_map.csv")
    nm = nm.dropna(subset=["gaul_name"])
    nm = nm[nm.gaul_name.astype(str).str.strip() != ""]
    p2 = pslm.merge(nm[["pslm_name", "gaul_name"]], left_on="district_name", right_on="pslm_name")
    # Districts created after 2015 share their parent's GAUL polygon: combine them into ONE row per polygon
    # (household-weighted label), otherwise the model sees several labels for identical features.
    w = p2.n_households.astype(float)
    p2 = p2.assign(_ww=p2.wealth_mean * w, _uw=p2.urban_share * w, _w=w)
    agg = p2.groupby("gaul_name").agg(district_name=("district_name", lambda s: " + ".join(sorted(s))),
                                      n_pslm_districts=("district_name", "size"), n_households=("_w", "sum"),
                                      n_psu=("n_psu", "sum"), province=("province", "first"),
                                      _ww=("_ww", "sum"), _uw=("_uw", "sum")).reset_index()
    agg["wealth_mean"] = agg._ww / agg.n_households
    agg["urban_share"] = agg._uw / agg.n_households
    d = agg.drop(columns=["_ww", "_uw"]).merge(dmeans, left_on="gaul_name", right_on="ADM2_NAME")
    log.info(f"PSLM districts used: {len(p2)}; combined into {len(d)} GAUL polygons "
             f"({int((d.n_pslm_districts > 1).sum())} polygons hold more than one PSLM district)")
    d.to_csv(P / "features_districts.csv", index=False)
    log.info(f"features_districts.csv: {len(d)} districts with PSLM label and features")
