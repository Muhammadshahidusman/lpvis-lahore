"""13  Triangulated validation (RQ3): four independent legs, each skipped if its file is missing.

  V1  held-out DHS clusters          Results/model_results.csv (spatial CV, from script 09)
  V2  katchi abadis                  Dataset/External/katchi_abadis.gpkg (points or polygons, any CRS)
  V3  expert labels                  Results/labelling/labelling_sheet.csv with rater_1, rater_2 (1-5) filled
  V4  district poverty               Dataset/External/wb_district_poverty.csv columns: district, poverty_rate
  +   PSLM Lahore PSU groups         Dataset/External/pslm_psu_location.csv   columns: psu7, tehsil
  +   Meta RWI benchmark             Dataset/External/pak_rwi.csv             columns: latitude, longitude, rwi

Output: Results/validation_results.csv and .md
Run:    python scripts/13_validation.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import geopandas as gpd
import numpy as np
import pandas as pd

from lpvis.config import get_logger, load_config, rpath
from lpvis.features import match_districts
from lpvis.validation import (agreement_matrix, auc_lower_is_positive, bottom_quintile_share, spearman_ci,
                              weighted_kappa)

log = get_logger("13_valid")
cfg = load_config()
P, X, O = cfg["paths"]["processed"], cfg["paths"]["external"], cfg["paths"]["outputs"]
T = cfg["targets"]
CRS = cfg["project"]["crs_analysis"]

pred = pd.read_csv(P / "wealth_500m.csv")
year = pred.year.max()
cur = pred[pred.year == year].copy()
grid = gpd.read_file(P / "grid.gpkg", layer="grid")[["cell_id", "geometry"]]
results, detail = {}, []

# V1
mr = rpath("model_results.csv")
if mr.exists():
    bm_json = O / "models" / "best_model.json"
    if bm_json.exists():   # V1 = CV score of the model that makes the maps
        v1 = json.loads(bm_json.read_text())["cv_spearman"]
    else:
        v1 = pd.read_csv(mr).query("experiment in ['A_pooled','C_joint_pslm']").spearman.max()
    results["V1 DHS spatial CV"] = ("spearman", float(v1), "spearman_national", ">=")

# V2 katchi abadis: AUC within zone
f = next((X / n for n in ["katchi_abadis.gpkg", "katchi_abadis.geojson", "katchi_abadis_slumi_lahore.geojson"]
          if (X / n).exists()), None)
if f is not None:
    ka = gpd.read_file(f).to_crs(CRS)
    ka = ka[ka.geometry.notna() & ~ka.geometry.is_empty].copy()
    ka["geometry"] = ka.geometry.make_valid()
    gcells = grid.to_crs(CRS)
    # share of each cell covered by informal-settlement polygons; a cell is "katchi" if >= 25% is covered
    ov = gpd.overlay(gcells, ka[["geometry"]].dissolve(), how="intersection", keep_geom_type=True)
    share = (ov.set_index("cell_id").area / gcells.set_index("cell_id").area.reindex(ov.cell_id).values)
    cur["katchi_share"] = cur.cell_id.map(share.groupby(level=0).sum()).fillna(0.0)
    cur["katchi"] = cur.katchi_share >= 0.25
    # unlabelled is not the same as verified formal: compare only inside the area the annotators covered
    hull = ka.union_all().convex_hull.buffer(1000)
    inside = set(gcells[gcells.intersects(hull)].cell_id)
    n_all = len(cur)
    cur = cur[cur.cell_id.isin(inside)].copy()
    log.info(f"V2 polygons: {len(ka)} from {f.name}; {int(cur.katchi.sum())} katchi cells (>=25% covered) among "
             f"{len(cur):,} cells inside the annotated extent (of {n_all:,})")
    a_all = auc_lower_is_positive(cur.wealth_native[cur.katchi], cur.wealth_native[~cur.katchi])
    detail.append({"leg": "V2 katchi cells vs other cells, annotated extent (all zones)", **a_all})
    aucs = []
    for z, g in cur.groupby("zone"):
        if g.katchi.sum() >= 3:
            a = auc_lower_is_positive(g.wealth_native[g.katchi], g.wealth_native[~g.katchi])
            aucs.append((a["auc"], a["n_pos"]))
            detail.append({"leg": f"V2 {z}", **a})
    if aucs:
        auc = float(np.average([a for a, _ in aucs], weights=[n for _, n in aucs]))
        results["V2 katchi abadis (AUC)"] = ("auc", auc, "auc_katchi_abadi", ">=")
        detail.append({"leg": "V2 bottom-quintile share",
                       "value": bottom_quintile_share(cur.wealth_native[cur.katchi], cur.wealth_native)})
    for d in [x for x in detail if str(x["leg"]).startswith("V2")]:
        log.info(f"  {d}")
    cur = pred[pred.year == year].copy()        # restore the full grid for the legs that follow

# V3 expert labels
f = O / "labelling" / "labelling_sheet.csv"
if f.exists():
    lab = pd.read_csv(f).dropna(subset=["rater_1"])
    if len(lab) >= 30:
        both = lab.dropna(subset=["rater_2"])
        if len(both) >= 30:
            k = weighted_kappa(both.rater_1, both.rater_2)
            results["V3 rater agreement (kappa)"] = ("kappa", k, "kappa_raters", ">=")
        lab["label"] = lab[["rater_1", "rater_2"]].mean(axis=1)
        j = lab.merge(cur, on="cell_id")
        r = spearman_ci(j.label, j.wealth_native)
        results["V3 expert labels"] = ("spearman", r["rho"], "spearman_expert", ">=")
        detail.append({"leg": "V3", **r})

# PSLM Lahore PSUs grouped to tehsil
f = X / "pslm_psu_location.csv"
if f.exists():
    loc = pd.read_csv(f)
    psu = pd.read_csv(P / "pslm_lahore_psu.csv").merge(loc, on="psu7")
    tp = psu.groupby("tehsil").wealth_mean.mean().rename("pslm")
    th = pd.read_csv(P / "wealth_tehsil.csv").query("year == @year").set_index("tehsil").join(tp, how="inner")
    detail.append({"leg": "PSLM PSUs by tehsil", **spearman_ci(th.wealth_mean, th.pslm)})

# Benchmark: Meta Relative Wealth Index (Chi et al. 2022), ~2.4 km Bing tiles (zoom 14). An independent
# model (connectivity + imagery, also trained on DHS) -> agreement is convergent validity, not ground truth.
rwi_files = sorted(X.glob("*relative_wealth_index*.csv")) + sorted(X.glob("pak_rwi.csv"))
if rwi_files:
    rwi = pd.read_csv(rwi_files[0], usecols=["latitude", "longitude", "rwi"])
    rwi = gpd.GeoDataFrame(rwi, geometry=gpd.points_from_xy(rwi.longitude, rwi.latitude), crs=4326).to_crs(CRS)
    dist = gpd.read_file(P / "base.gpkg", layer="district").to_crs(CRS)
    rwi = gpd.clip(rwi, dist.buffer(2000)).reset_index(drop=True)
    cells = grid.to_crs(CRS).merge(cur[["cell_id", "wealth_native", "zone"]], on="cell_id")
    cells["geometry"] = cells.centroid
    j = gpd.sjoin_nearest(cells, rwi[["rwi", "geometry"]], max_distance=1700, how="inner")
    tiles = j.groupby("index_right").agg(wealth=("wealth_native", "mean"), rwi=("rwi", "first"),
                                         urban=("zone", lambda z: (z == "urban_core").mean() >= 0.5))
    r = spearman_ci(tiles.wealth, tiles.rwi)
    detail.append({"leg": "Meta RWI tiles (all)", **r})
    log.info(f"Meta RWI: {len(rwi)} tiles in Lahore; spearman {r['rho']:.3f} [{r['ci_low']:.2f}, {r['ci_high']:.2f}]")
    for flag, name in [(True, "urban core"), (False, "peri-urban + rural")]:
        t = tiles[tiles.urban == flag]
        if len(t) >= 10:
            rr = spearman_ci(t.wealth, t.rwi)
            detail.append({"leg": f"Meta RWI tiles ({name})", **rr})
            log.info(f"  {name}: n={rr['n']} spearman {rr['rho']:.3f} [{rr['ci_low']:.2f}, {rr['ci_high']:.2f}]")

# V4 district poverty (national model applied to district features)
f = X / "wb_district_poverty.csv"
v4_label = "V4 district poverty (WB)"
if not f.exists() and (X / "pakistan_mpi_2019_20_districts.csv").exists():
    # OPHI / Planning Commission MPI 2019-20, Appendix D: multidimensional headcount H (%) per district
    _m = pd.read_csv(X / "pakistan_mpi_2019_20_districts.csv").rename(columns={"H_pct": "poverty_rate"})
    f = P / "_v4_mpi_input.csv"   # working file, kept out of Results/
    _m[["district", "poverty_rate", "pop_share_pct"]].to_csv(f, index=False)
    v4_label = "V4 district MPI headcount (2019-20)"
fd = P / "features_districts.csv"
if f.exists() and fd.exists():
    import joblib
    meta = json.loads((O / "models" / "best_model.json").read_text())
    model = joblib.load(O / "models" / "best_model.joblib")
    if str(meta.get("experiment", "")).startswith("C"):
        # The joint model was trained on PSLM 2019-20 district rows, and district poverty / MPI figures come
        # from the same survey -> refit the same features on DHS clusters only so V4 stays independent.
        from lpvis.models import make_model
        dh = pd.read_csv(P / "features_dhs.csv")
        dh = dh[dh.keep].dropna(subset=["wealth_mean"])
        Xd = dh.reindex(columns=meta["features"]).copy()
        if "urban" in meta["features"]:
            Xd["urban"] = dh.urban
        model = make_model("ridge", cfg["model"]["random_state"]).fit(
            Xd.fillna(meta["fill_values"]).to_numpy(float), dh.wealth_mean.to_numpy(float))
        log.info(f"V4 uses a DHS-only ridge ({len(dh)} clusters), not the joint DHS+PSLM model")
    dd = pd.read_csv(fd)
    dd["urban"] = dd.urban_share
    dd["pred"] = model.predict(dd.reindex(columns=meta["features"]).fillna(meta["fill_values"]).to_numpy(float))
    wb = pd.read_csv(f)
    wb["_w"] = wb["pop_share_pct"] if "pop_share_pct" in wb else 1.0
    # poverty-table names -> PSLM 2019-20 names (near-identical lists) -> GAUL polygon via the hand-checked map,
    # then combine districts that share a 2015 polygon (population-weighted), exactly as step 07 does for labels
    dmap = X / "district_name_map.csv"
    if dmap.exists() and "gaul_name" in dd:
        gm = pd.read_csv(dmap).dropna(subset=["gaul_name"])
        nm = match_districts(wb.district, gm.pslm_name).rename(columns={"gaul_name": "pslm_match"})
        wb = (wb.merge(nm, left_on="district", right_on="pslm_name").drop(columns="pslm_name")
                .merge(gm[["pslm_name", "gaul_name"]], left_on="pslm_match", right_on="pslm_name"))
        wb = (wb.assign(_pw=wb.poverty_rate * wb._w).groupby("gaul_name")
                .agg(_pw=("_pw", "sum"), _w=("_w", "sum"), n_src=("district", "size")).reset_index())
        wb["poverty_rate"] = wb._pw / wb._w
        j = wb.merge(dd, on="gaul_name")
    else:
        nm = match_districts(wb.district, dd.district_name)
        j = wb.merge(nm, left_on="district", right_on="pslm_name").merge(dd, left_on="gaul_name", right_on="district_name")
    r = spearman_ci(j.pred, j.poverty_rate)
    detail.append({"leg": f"{v4_label}, districts' own clusters in training (H3)", **r,
                   "note": "expect a strong NEGATIVE rho; not the gate value"})
    log.info(f"{v4_label} H3 (own clusters in training): {len(j)} districts; spearman {r['rho']:.3f} "
             f"[{r['ci_low']:.2f}, {r['ci_high']:.2f}]")
    # Gate value = H1 from step 26: every district predicted by a model refitted without its own clusters, as the
    # synopsis specifies. Falls back to H3 (with a warning) if step 26 has not been run.
    h1f = rpath("v4_designs_H1_H2_H3.csv")
    h1 = pd.read_csv(h1f).query("design == 'H1' and subset == 'All matched districts'") if h1f.exists() else []
    if len(h1):
        h1 = h1.iloc[0]
        r = {"rho": float(h1.rho), "ci_low": float(h1.ci_low), "ci_high": float(h1.ci_high), "n": int(h1.n_districts)}
        detail.append({"leg": f"{v4_label}, each district's own clusters held out (H1, step 26): gate value", **r,
                       "note": "expect a strong NEGATIVE rho"})
        log.info(f"{v4_label} H1 (own clusters held out, gate value): spearman {r['rho']:.3f} "
                 f"[{r['ci_low']:.2f}, {r['ci_high']:.2f}], n {r['n']}")
    else:
        log.warning("step 26 output missing: V4 gate uses H3 (districts' own clusters in training)")
    results[v4_label] = ("spearman", r["rho"], "rho_district_poverty", "<=")

res = agreement_matrix(results, T)
res.to_csv(rpath("validation_results.csv"), index=False)
pd.DataFrame(detail).to_csv(rpath("validation_detail.csv"), index=False)
_leg = res["leg"].str.split().str[0]          # V3 has two rows (kappa and Spearman) but is one leg
n_legs = int(_leg.nunique())
passed = int(res["pass"].fillna(False).groupby(_leg).all().sum())
txt = ["# Validation results", "", f"Prediction year {year}. Legs available: {n_legs}. Passed: {passed}.",
       "Gate G3 (revised 18 Oct 2026): all four legs (V1, V2, V3, V4) must pass; V3 needs both rater kappa and expert "
       "Spearman; V4 uses each district predicted without its own clusters. The gate pre-registered on 12 Oct was 4 of 6 "
       "legs, including Zameen.com land prices (failed, rho 0.329) and a census tehsil check: see Results/FINAL_RESULTS.md.", "", "```", res.round(3).to_string(index=False), "```"]
if detail:
    txt += ["", "## Detail (bootstrap 95% intervals)", "", "```",
            pd.DataFrame(detail).round(3).to_string(index=False), "```"]
(rpath("validation_results.md")).write_text("\n".join(txt), encoding="utf-8")
log.info("\n" + res.round(3).to_string(index=False))
if detail:
    log.info("\n" + pd.DataFrame(detail).round(3).to_string(index=False))
