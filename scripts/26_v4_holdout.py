"""26  V4 (district MPI) without leakage: three holdout designs, province breakdown, partial correlation, baselines.

  H3  original: the saved 78-predictor ridge (Results/models/best_model.joblib, fit on all 346 clusters), exactly
      as step 13. Must reproduce rho = -0.786 over n = 108 or the script stops.
  H1  leave-district-out: for each of the 108 district polygons, refit without the DHS clusters inside it, predict it.
  H2  leave-province-out: for each GAUL province, refit without its clusters, predict its districts.
Refits use the same predictors, RidgeCV alpha grid, seed, StandardScaler pipeline and median imputation (medians from
the training clusters of that refit). Footprint features of districts are filled with those DHS medians, as in the paper.

Clusters are assigned to GAUL 2015 level-2 polygons by point-in-polygon in Earth Engine (cached afterwards in
Results/v4_cluster_districts.csv; DHS-derived, do not share). Pass mark stays rho <= -0.50.

Outputs  Results/v4_matching_reconciliation.csv, v4_designs_H1_H2_H3.csv, v4_partial_province.csv,
         v4_baselines.csv, v4_log.txt
Run:     python scripts/26_v4_holdout.py     (bat_Files/run_26.bat)
"""
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata

from lpvis.config import get_logger, load_config, rpath
from lpvis.features import match_districts
from lpvis.models import ALPHAS, make_model
from lpvis.validation import spearman_ci

log = get_logger("26_v4")
cfg = load_config()
P, X, O = (cfg["paths"][k] for k in ["processed", "external", "outputs"])
SEED, N_BOOT = cfg["model"]["random_state"], 2000
LOG: list[str] = []
T0 = time.time()


def note(s=""):
    log.info(s)
    LOG.append(s)


def finish(code=0):
    note(f"total runtime {time.time() - T0:.0f} s")
    (rpath("v4_log.txt")).write_text("\n".join(LOG) + "\n", encoding="utf-8")
    sys.exit(code)


note(f"26_v4_holdout started {datetime.now():%Y-%m-%d %H:%M:%S}; seed {SEED}; bootstrap {N_BOOT} resamples of districts")
note(f"RidgeCV alphas = np.logspace(-2, 4, 25) ({len(ALPHAS)} values)")

# ------------------------------------------------------------------ 1. districts, exactly as step 13
meta = json.loads((O / "models" / "best_model.json").read_text())
FEATS = meta["features"]                                    # 78, last is 'urban'
BASE = [c for c in FEATS if c != "urban"]
mpi = pd.read_csv(X / "pakistan_mpi_2019_20_districts.csv")
wb = mpi.rename(columns={"H_pct": "poverty_rate"})[["district", "poverty_rate", "pop_share_pct", "province"]].copy()
wb["_w"] = wb["pop_share_pct"]
gm_all = pd.read_csv(X / "district_name_map.csv")
gm = gm_all.dropna(subset=["gaul_name"])
nm = match_districts(wb.district, gm.pslm_name).rename(columns={"gaul_name": "pslm_match"})
w = (wb.merge(nm, left_on="district", right_on="pslm_name", how="left").drop(columns="pslm_name")
       .merge(gm_all[["pslm_name", "gaul_name", "match_type"]], left_on="pslm_match", right_on="pslm_name", how="left"))
used = w.dropna(subset=["gaul_name"])
agg = (used.assign(_pw=used.poverty_rate * used._w).groupby("gaul_name")
           .agg(_pw=("_pw", "sum"), _w=("_w", "sum"), n_src=("district", "size"),
                members=("district", lambda s: " + ".join(sorted(s))), mpi_province=("province", "first"))
           .reset_index())
agg["poverty_rate"] = agg._pw / agg._w
dd = pd.read_csv(P / "features_districts.csv")
dd["urban"] = dd.urban_share
J = agg.merge(dd, on="gaul_name").reset_index(drop=True)
note(f"MPI rows {len(w)}; matched to a 2015 polygon {len(used)}; polygons {agg.gaul_name.nunique()}; "
     f"with features {len(J)}")

# ------------------------------------------------------------------ 2. DHS clusters -> GAUL 2015 polygons
dh = pd.read_csv(P / "features_dhs.csv")
dh = dh[dh.keep].dropna(subset=["wealth_mean"]).reset_index(drop=True)
cache = rpath("v4_cluster_districts.csv")
if cache.exists():
    cl = pd.read_csv(cache)
    note(f"cluster -> district join read from cache {cache.name}")
else:
    import ee
    ee.Initialize(project=cfg["gee"]["project_id"])
    pts = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([float(x), float(y)]), {"DHSCLUST": int(c)})
                                for c, x, y in zip(dh.DHSCLUST, dh.LONGNUM, dh.LATNUM)])
    gaul = ee.FeatureCollection("FAO/GAUL/2015/level2").filterBounds(pts.geometry().bounds())
    joined = ee.Join.saveFirst("d").apply(pts, gaul, ee.Filter.intersects(leftField=".geo", rightField=".geo",
                                                                           maxError=10))
    out = joined.map(lambda f: ee.Feature(None, {
        "DHSCLUST": f.get("DHSCLUST"), "ADM0_NAME": ee.Feature(f.get("d")).get("ADM0_NAME"),
        "ADM1_NAME": ee.Feature(f.get("d")).get("ADM1_NAME"), "ADM2_NAME": ee.Feature(f.get("d")).get("ADM2_NAME")}))
    cl = pd.DataFrame([f["properties"] for f in out.getInfo()["features"]])
    cl = dh[["DHSCLUST"]].merge(cl, on="DHSCLUST", how="left")
    cl.to_csv(cache, index=False)
    note("cluster -> district join done in Earth Engine (FAO/GAUL/2015/level2, point in polygon)")
dh = dh.merge(cl, on="DHSCLUST", how="left")
key_c = dh.ADM1_NAME.astype(str) + " | " + dh.ADM2_NAME.astype(str)
J["key"] = J.ADM1_NAME.astype(str) + " | " + J.ADM2_NAME.astype(str)
J["n_clusters"] = J.key.map(key_c.value_counts()).fillna(0).astype(int)
in108 = key_c.isin(set(J.key))
note(f"clusters with a GAUL polygon {int(dh.ADM2_NAME.notna().sum())}/{len(dh)}; inside the 108 analysed polygons "
     f"{int(in108.sum())}; elsewhere (AJK, GB, unmatched) {int((~in108).sum())}")
note(f"districts with 0 clusters: {int((J.n_clusters == 0).sum())}/108; with >= 1: {int((J.n_clusters > 0).sum())}; "
     f"max per district {J.n_clusters.max()} ({J.loc[J.n_clusters.idxmax(), 'gaul_name']})")
note("cluster counts per district: " + "; ".join(f"{g} {n}" for g, n in zip(J.gaul_name, J.n_clusters)))

# matching reconciliation file
rec = w[["district", "province", "match_type", "pslm_match", "gaul_name"]].copy()
rec["match_type"] = rec.match_type.fillna("excluded")          # the 3 names with no 2015 polygon
rec["used_in_v4"] = rec.gaul_name.notna() & rec.gaul_name.isin(J.gaul_name)
rec["polygon_members"] = rec.gaul_name.map(dict(zip(J.gaul_name, J.n_src)))
rec["n_dhs_clusters_in_polygon"] = rec.gaul_name.map(dict(zip(J.gaul_name, J.n_clusters)))
rec["reason"] = np.select(
    [rec.match_type.eq("excluded") | rec.gaul_name.isna(), rec.polygon_members.fillna(1) > 1],
    ["no 2015 polygon: excluded", "combined with other districts in one 2015 polygon (population-weighted)"],
    "own polygon")
rec.to_csv(rpath("v4_matching_reconciliation.csv"), index=False)
note(f"reconciliation: {len(rec)} MPI rows = " + ", ".join(f"{k} {v}" for k, v in rec.match_type.value_counts().items())
     + f"; used {int(rec.used_in_v4.sum())} rows in {J.gaul_name.nunique()} polygons")

# ------------------------------------------------------------------ 3. designs
def refit(train):
    Xt = dh.loc[train, BASE].copy()
    fill = Xt.median()
    Xt = Xt.fillna(fill)
    Xt["urban"] = dh.loc[train, "urban"]
    return make_model("ridge", SEED).fit(Xt.to_numpy(float), dh.loc[train, "wealth_mean"].to_numpy(float)), fill


def predict(model, fill, rows):
    Xd = J.loc[rows].reindex(columns=FEATS).copy()
    Xd[BASE] = Xd[BASE].fillna(fill)
    return model.predict(Xd.to_numpy(float))


pred = pd.DataFrame({"gaul_name": J.gaul_name})
# H3: the saved map model and its stored fill values, exactly as step 13
m3 = joblib.load(O / "models" / "best_model.joblib")
pred["H3"] = m3.predict(J.reindex(columns=FEATS).fillna(meta["fill_values"]).to_numpy(float))
r3 = spearman_ci(pred.H3, J.poverty_rate)
note(f"H3 (original): rho {r3['rho']:.4f} [{r3['ci_low']:.3f}, {r3['ci_high']:.3f}], n {r3['n']}")
if round(r3["rho"], 3) != -0.786 or r3["n"] != 108:
    note("STOPPED: H3 does not reproduce rho -0.786 / n 108. Nothing else run.")
    finish(1)

t = time.time()
h1, alphas1 = np.full(len(J), np.nan), []
for i, k in enumerate(J.key):
    mdl, fill = refit((key_c != k).to_numpy())
    h1[i] = predict(mdl, fill, [i])[0]
    alphas1.append(float(mdl[-1].alpha_))
pred["H1"] = h1
note(f"H1 leave-district-out: 108 refits ({time.time() - t:.0f} s); refits that actually dropped clusters "
     f"{int((J.n_clusters > 0).sum())}; alpha range {min(alphas1):.3g}-{max(alphas1):.3g}")

t = time.time()
h2 = np.full(len(J), np.nan)
for prov, idx in J.groupby("ADM1_NAME").groups.items():
    tr = (dh.ADM1_NAME != prov).to_numpy()
    mdl, fill = refit(tr)
    h2[list(idx)] = predict(mdl, fill, list(idx))
    note(f"H2 hold out {prov}: {int((~tr).sum())} clusters dropped, {len(idx)} districts predicted, "
         f"alpha {mdl[-1].alpha_:.3g}")
pred["H2"] = h2
note(f"H2 done ({time.time() - t:.0f} s)")

# ------------------------------------------------------------------ 4. correlations by subset + partial
prov = J.mpi_province
SUBSETS = {"All matched districts": np.ones(len(J), bool),
           "Punjab (MPI table, incl. Islamabad)": (prov == "Punjab").to_numpy(),
           "Punjab excl. Islamabad": ((prov == "Punjab") & ~J.gaul_name.str.contains("Islamabad")).to_numpy()}
for p_ in ["Khyber Pakhtunkhwa", "Sindh", "Balochistan"]:
    if (prov == p_).sum() >= 8:
        SUBSETS[p_] = (prov == p_).to_numpy()


def partial_rho(x, y, groups):
    rx, ry = rankdata(x), rankdata(y)
    D = pd.get_dummies(pd.Series(groups).astype(str), drop_first=False).to_numpy(float)
    ex = rx - D @ np.linalg.lstsq(D, rx, rcond=None)[0]
    ey = ry - D @ np.linalg.lstsq(D, ry, rcond=None)[0]
    return pearsonr(ex, ey).statistic


def partial_ci(x, y, groups):
    x, y, g = np.asarray(x, float), np.asarray(y, float), np.asarray(groups)
    est = partial_rho(x, y, g)
    rng = np.random.default_rng(SEED)
    boots = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(x), len(x))
        if len(np.unique(g[i])) > 1:
            boots.append(partial_rho(x[i], y[i], g[i]))
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return {"rho": float(est), "ci_low": float(lo), "ci_high": float(hi), "n": int(len(x))}


def table(series_by_name, kind):
    rows, prows = [], []
    for name, v in series_by_name.items():
        for sub, m in SUBSETS.items():
            r = spearman_ci(v[m], J.poverty_rate[m])
            rows.append({kind: name, "subset": sub, "n_districts": r["n"], "rho": r["rho"], "ci_low": r["ci_low"],
                         "ci_high": r["ci_high"], "passes_rho_le_-0.50": r["rho"] <= -0.50})
        pr = partial_ci(v, J.poverty_rate, prov)
        prows.append({kind: name, "subset": "All, partial on province (4 MPI provinces)", "n_districts": pr["n"],
                      "rho": pr["rho"], "ci_low": pr["ci_low"], "ci_high": pr["ci_high"],
                      "passes_rho_le_-0.50": pr["rho"] <= -0.50})
    return pd.DataFrame(rows), pd.DataFrame(prows)


des, par = table({d: pred[d].to_numpy(float) for d in ["H1", "H2", "H3"]}, "design")
des.to_csv(rpath("v4_designs_H1_H2_H3.csv"), index=False)
par.to_csv(rpath("v4_partial_province.csv"), index=False)

base = {"VIIRS night lights (building-weighted mean)": J.viirs.to_numpy(float),
        "Built-up: building presence (building-weighted mean)": J.bld_presence.to_numpy(float),
        "PSLM urban share (SAME SURVEY as MPI: not independent)": J.urban_share.to_numpy(float)}
bas, bpar = table(base, "baseline")
pd.concat([bas, bpar], ignore_index=True).to_csv(rpath("v4_baselines.csv"), index=False)

note("")
for df_ in (des, par, bas, bpar):
    for _, r in df_.iterrows():
        note(f"{r.iloc[0]:<55s} {r.subset:<45s} n {r.n_districts:>3d}  rho {r.rho:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}]")
    note("")
pj = des[(des.design == "H1") & (des.subset == "Punjab excl. Islamabad")].rho.iloc[0]
if pj > -0.30:
    note(f"NOTE: Punjab-only (excl. Islamabad) rho under H1 is weak ({pj:+.3f} > -0.30).")
note("DHS coordinates are displaced (2 km urban / 5 km rural); clusters near borders may sit in a neighbouring polygon.")
finish(0)
