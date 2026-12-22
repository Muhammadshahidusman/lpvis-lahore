"""18  Morphology ablation: the building-footprint features (step 05c) on vs off, judged by a pre-registered rule.

Rule fixed before any result (Results/reports/preregistration_morphology.md, 12 Oct 2026):
  adopt only if  V2 within-zone AUC improves by >= 0.05  AND  DHS CV Spearman falls by <= 0.01.
Baseline   : A_pooled ridge, feature set "both" + urban dummy (346 GPS clusters, same 5 spatial-block folds)
Experiment : the same + 6 morphology features from 05c (Open Buildings v3, confidence >= 0.75)
Metrics    : DHS CV Spearman; V2 within-zone AUC (2024); Meta RWI urban core (2024)
V2/RWI are computed exactly as in step 13. ONE run; whatever comes out is reported.

Needs: Dataset/GEE_Exports/dhs_bmorph_2023.csv and grid_bmorph_2023.csv (from run_05c.bat)
Output: Results/morphology_ablation.md, Results/morphology_ablation.csv
Run:  python scripts/18_morphology_ablation.py   (run_18.bat)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import geopandas as gpd
import numpy as np
import pandas as pd

from lpvis.config import get_logger, load_config, rpath
from lpvis.cv import block_folds, cross_validate, metrics, spatial_blocks
from lpvis.features import feature_set
from lpvis.models import make_model
from lpvis.validation import auc_lower_is_positive, spearman_ci

log = get_logger("18_morph")
cfg = load_config()
P, E, X, O = (cfg["paths"][k] for k in ["processed", "gee_exports", "external", "outputs"])
M, CRS = cfg["model"], cfg["project"]["crs_analysis"]
seed = M["random_state"]
MORPH = ["bm_count_ha", "bm_area_median_log", "bm_small_share", "bm_large_share", "bm_area_cv", "bm_cover"]


def read_morph(name, idc):
    files = sorted(f for f in E.glob(f"{name}*.csv") if "(" not in f.name)   # whole file or _partNN pieces
    if not files:
        raise SystemExit(f"{name}.csv not found in {E}: run run_05c.bat and copy the Drive exports first")
    m = pd.concat([pd.read_csv(f) for f in files], ignore_index=True).drop_duplicates(subset=idc)
    m["bm_area_median_log"] = np.log(pd.to_numeric(m.bm_area_median, errors="coerce"))
    log.info(f"{name}: {len(files)} file(s), {len(m):,} rows, {int((m.bm_n == 0).sum())} with no buildings")
    return m[[idc] + MORPH]


def add_morph(d, name, idc):
    """Step 07 already joins the footprint features; read the 05c exports only if they are missing."""
    return d if all(c in d for c in MORPH) else d.merge(read_morph(name, idc), on=idc, how="left")


# ------------------------------------------------------------------ 1. DHS: CV on identical clusters and folds
df = pd.read_csv(P / "features_dhs.csv")
df = df[df.keep].dropna(subset=["wealth_mean"]).reset_index(drop=True)
df = add_morph(df, "dhs_bmorph", "DHSCLUST")
y = df.wealth_mean.to_numpy(float)
folds = block_folds(spatial_blocks(df.LONGNUM, df.LATNUM, M["cv_block_km"]), 5, seed)
log.info(f"{len(df)} clusters; morphology missing for {int(df[MORPH[0]].isna().sum())}")

base_cols = [c for c in feature_set("both") if c in df]
specs = {"baseline": base_cols, "morph": base_cols + MORPH}
fits, rows = {}, []
for name, cols in specs.items():
    Xd = df[cols].copy()
    fill = Xd.median()
    Xd = Xd.fillna(fill)
    Xd["urban"] = df.urban
    oof, m = cross_validate(lambda: make_model("ridge", seed), Xd.to_numpy(float), y, folds)
    mu = metrics(y[df.urban == 1], oof[df.urban == 1])
    model = make_model("ridge", seed).fit(Xd.to_numpy(float), y)
    fits[name] = (model, list(Xd.columns), fill)
    rows.append({"model": name, "n_features": Xd.shape[1], "dhs_cv_spearman": m["spearman"],
                 "dhs_cv_spearman_urban": mu["spearman"], "alpha": float(model[-1].alpha_)})
    log.info(f"{name}: CV spearman {m['spearman']:.3f} (urban {mu['spearman']:.3f}), alpha {model[-1].alpha_:.3g}")

# ------------------------------------------------------------------ 2. grid predictions for 2019 and 2024
feat = pd.read_csv(P / "features_grid.csv")
feat = add_morph(feat[feat.year.isin([2019, 2024])], "grid_bmorph", "cell_id")
feat["urban"] = (feat.zone != "rural").astype(int)
grid = gpd.read_file(P / "grid.gpkg", layer="grid")[["cell_id", "geometry"]].to_crs(CRS)
preds = {}
for name, (model, cols, fill) in fits.items():
    Xg = feat.reindex(columns=cols).fillna(fill)          # same fill rule as step 11 (training medians)
    p = feat[["cell_id", "year", "zone", "PULSEID", "frac_in_district", "bld_density_log"]].copy()
    p["wealth_native"] = model.predict(Xg.to_numpy(float))
    preds[name] = p


def mouza_means(p):
    """Building-weighted mouza means, as in step 11."""
    w = np.expm1(p.bld_density_log).fillna(0).clip(lower=1) * p.frac_in_district
    return (p.assign(_w=w, _ww=w * p.wealth_native).groupby("PULSEID")[["_w", "_ww"]].sum()
            .eval("wealth_mean = _ww / _w").reset_index()[["PULSEID", "wealth_mean"]])


# ------------------------------------------------------------------ 3a. V2 katchi abadis (copied from step 13)
f = next((X / n for n in ["katchi_abadis.gpkg", "katchi_abadis.geojson", "katchi_abadis_slumi_lahore.geojson"]
          if (X / n).exists()))
ka = gpd.read_file(f).to_crs(CRS)
ka = ka[ka.geometry.notna() & ~ka.geometry.is_empty].copy()
ka["geometry"] = ka.geometry.make_valid()
ov = gpd.overlay(grid, ka[["geometry"]].dissolve(), how="intersection", keep_geom_type=True)
share = (ov.set_index("cell_id").area / grid.set_index("cell_id").area.reindex(ov.cell_id).values)
kshare = share.groupby(level=0).sum()
inside = set(grid[grid.intersects(ka.union_all().convex_hull.buffer(1000))].cell_id)


def v3(p):
    c = p[(p.year == 2024) & p.cell_id.isin(inside)].copy()
    c["katchi"] = c.cell_id.map(kshare).fillna(0.0) >= 0.25
    pooled = auc_lower_is_positive(c.wealth_native[c.katchi], c.wealth_native[~c.katchi])["auc"]
    aucs = [(auc_lower_is_positive(g.wealth_native[g.katchi], g.wealth_native[~g.katchi])["auc"], g.katchi.sum())
            for _, g in c.groupby("zone") if g.katchi.sum() >= 3]
    within = float(np.average([a for a, _ in aucs], weights=[n for _, n in aucs]))
    full = p[p.year == 2024].wealth_native
    bottom = float((c.wealth_native[c.katchi] <= full.quantile(0.2)).mean())
    return {"v2_auc_within_zone": within, "v2_auc_pooled": pooled, "v2_katchi_bottom_quintile": bottom,
            "v2_n_katchi": int(c.katchi.sum())}


# ------------------------------------------------------------------ 3b. Meta RWI (copied from step 13)
rwi = pd.read_csv(sorted(X.glob("*relative_wealth_index*.csv"))[0], usecols=["latitude", "longitude", "rwi"])
rwi = gpd.GeoDataFrame(rwi, geometry=gpd.points_from_xy(rwi.longitude, rwi.latitude), crs=4326).to_crs(CRS)
rwi = gpd.clip(rwi, gpd.read_file(P / "base.gpkg", layer="district").to_crs(CRS).buffer(2000)).reset_index(drop=True)


def rwi_core(p):
    cells = grid.merge(p[p.year == 2024][["cell_id", "wealth_native", "zone"]], on="cell_id")
    cells["geometry"] = cells.centroid
    j = gpd.sjoin_nearest(cells, rwi[["rwi", "geometry"]], max_distance=1700, how="inner")
    t = j.groupby("index_right").agg(wealth=("wealth_native", "mean"), rwi=("rwi", "first"),
                                     urban=("zone", lambda s: (s == "urban_core").mean() >= 0.5))
    return {"rwi_all_spearman": spearman_ci(t.wealth, t.rwi)["rho"],
            "rwi_urban_core_spearman": spearman_ci(t.wealth[t.urban], t.rwi[t.urban])["rho"]}


# ------------------------------------------------------------------ 4. decision
for r in rows:
    p = preds[r["model"]]
    r.update(v3(p)); r.update(rwi_core(p))
res = pd.DataFrame(rows).set_index("model")
res.to_csv(rpath("morphology_ablation.csv"))
b, e = res.loc["baseline"], res.loc["morph"]
d_auc = e.v2_auc_within_zone - b.v2_auc_within_zone
d_cv = e.dhs_cv_spearman - b.dhs_cv_spearman
adopt = (d_auc >= 0.05) and (d_cv >= -0.01)
ridge = fits["morph"][0][-1]
coef = pd.Series(ridge.coef_, index=fits["morph"][1])[MORPH].round(3)
pear = df[MORPH + ["wealth_mean"]].corr(method="spearman")["wealth_mean"][MORPH].round(3)

md = ["# Morphology ablation: building-footprint features on vs off", "",
      "Pre-registered rule: adopt only if V2 within-zone AUC improves by >= 0.05 AND DHS CV Spearman falls by <= 0.01.",
      "One run, reported as it came out.", "",
      "| metric | baseline (A ridge, both) | + morphology | change |", "|---|---|---|---|"]
for col, lab in [("dhs_cv_spearman", "DHS spatial CV Spearman"), ("dhs_cv_spearman_urban", "DHS CV, urban clusters"),
                 ("v2_auc_within_zone", "V2 katchi AUC, within zone (2024)"), ("v2_auc_pooled", "V2 katchi AUC, pooled"),
                 ("v2_katchi_bottom_quintile", "katchi cells in bottom quintile"),
                 ("rwi_all_spearman", "Meta RWI, all tiles"), ("rwi_urban_core_spearman", "Meta RWI, urban core")]:
    md.append(f"| {lab} | {b[col]:.3f} | {e[col]:.3f} | {e[col] - b[col]:+.3f} |")
md += ["", f"V2 change {d_auc:+.3f} (need >= +0.050); DHS CV change {d_cv:+.3f} (need >= -0.010).", "",
       f"**Decision: {'ADOPT the morphology model' if adopt else 'KEEP the baseline (negative result)'}.**", "",
       "Morphology features in the DHS data (Spearman with cluster wealth) and standardised ridge coefficients:", "",
       "| feature | Spearman with wealth | ridge coef |", "|---|---|---|"]
md += [f"| {k} | {pear[k]:+.3f} | {coef[k]:+.3f} |" for k in MORPH]
md += ["", f"Clusters {len(df)}; katchi cells {int(b.v2_n_katchi)}. "
       "Footprints are a single ~2022-23 epoch, used for both 2019 and 2024 predictions."]
(rpath("morphology_ablation.md")).write_text("\n".join(md), encoding="utf-8")
log.info("\n" + "\n".join(md))
