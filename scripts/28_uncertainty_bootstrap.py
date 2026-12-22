"""28  Honest uncertainty: coverage audit, spatial-block bootstrap of the ridge, Mondrian conformal by zone,
    probabilistic priority list, mouza/tehsil intervals, katchi check. No retuning of the point model.

  1. Recompute step 10 exactly (QRF out-of-fold quantiles, ridge OOF centre, global k) and stop unless it reproduces
     k = 1.060 and cross-fitted coverage 0.803. Coverage by group with Wilson 95% CIs.
  2. 1000 bootstrap fits of the final 78-predictor ridge, resampling 25 km blocks with replacement
     (seed of draw d = 42 + d). Same alpha grid, StandardScaler pipeline, median imputation (medians of each draw's
     training sample). The full-sample fit must reproduce the mapped wealth_native exactly.
  3. Mondrian split conformal: separate k for DHS urban and rural clusters, cross-fitted as in step 10.
     Grid: urban core and peri-urban cells use the urban k, rural cells the rural k.
  4. P(priority) on the step-27 overlay (inhabited cells, L2 cropland-masked LST, terciles); LST fixed,
     wealth tercile cut recomputed inside every draw. Stops if fewer than 50 cells reach P >= 0.80.
  5. Katchi cells: bootstrap SD and P(poorest quintile).

Run: python scripts/28_uncertainty_bootstrap.py   (bat_Files/run_28.bat)
"""
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import geopandas as gpd
import numpy as np
import pandas as pd

from lpvis.config import get_logger, load_config, rpath
from lpvis.cv import block_folds, spatial_blocks
from lpvis.models import make_model
from lpvis.uncertainty import quantile_forest

log = get_logger("28_unc")
cfg = load_config()
P, E, X, O = (cfg["paths"][k] for k in ["processed", "gee_exports", "external", "outputs"])
M, CRS = cfg["model"], cfg["project"]["crs_analysis"]
SEED, N_DRAWS, LEVEL = M["random_state"], 1000, M["interval_level"]
LOG: list[str] = []
T0 = time.time()


def note(s=""):
    log.info(s)
    LOG.append(s)


def finish(code=0):
    note(f"total runtime {time.time() - T0:.0f} s")
    (rpath("uncertainty_log.txt")).write_text("\n".join(LOG) + "\n", encoding="utf-8")
    sys.exit(code)


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


note(f"28_uncertainty_bootstrap started {datetime.now():%Y-%m-%d %H:%M:%S}; base seed {SEED}; draws {N_DRAWS}")

# ------------------------------------------------------------------ 1. step 10 recomputed exactly
meta = json.loads((O / "models" / "best_model.json").read_text())
FEATS, BASE = meta["features"], [c for c in meta["features"] if c != "urban"]
df = pd.read_csv(P / "features_dhs.csv")
df = df[df.keep].dropna(subset=["wealth_mean"]).reset_index(drop=True)
cl = pd.read_csv(P / "dhs_clusters.csv")[["DHSCLUST", "DHSREGNA"]]
df = df.drop(columns=[c for c in ["DHSREGNA"] if c in df]).merge(cl, on="DHSCLUST", how="left")
Xc = df.reindex(columns=FEATS); Xc["urban"] = df.urban
Xc = Xc.fillna(meta["fill_values"]).to_numpy(float)
y = df.wealth_mean.to_numpy(float)
blocks = spatial_blocks(df.LONGNUM, df.LATNUM, M["cv_block_km"])
folds = block_folds(blocks, 5, SEED)
qlo, qhi = (1 - LEVEL) / 2, 1 - (1 - LEVEL) / 2
lo, mid, hi = (np.full(len(y), np.nan) for _ in range(3))
for f in np.unique(folds):
    tr = folds != f
    q = quantile_forest(SEED).fit(Xc[tr], y[tr]).predict(Xc[~tr], quantiles=[qlo, 0.5, qhi])
    lo[~tr], mid[~tr], hi[~tr] = q[:, 0], q[:, 1], q[:, 2]
oof = pd.read_csv(rpath("oof_predictions.csv"))
col = f"{meta['experiment'][0]}_{meta['feature_set']}_{meta['model']}"
p_oof = df[["DHSCLUST"]].merge(oof[["DHSCLUST", col]], on="DHSCLUST", how="left")[col].to_numpy(float)
EPS = 0.05
a, b = np.maximum(mid - lo, EPS), np.maximum(hi - mid, EPS)


def k_for(idx):
    sc = np.maximum((p_oof[idx] - y[idx]) / a[idx], (y[idx] - p_oof[idx]) / b[idx])
    n = len(sc)
    return float(np.quantile(sc, min(1.0, np.ceil((n + 1) * LEVEL) / n), method="higher"))


k_glob = k_for(np.arange(len(y)))
hold_g = np.zeros(len(y), bool)
for f in np.unique(folds):
    te = folds == f
    kf = k_for(np.where(~te)[0])
    hold_g[te] = (y[te] >= p_oof[te] - kf * a[te]) & (y[te] <= p_oof[te] + kf * b[te])
insample_g = (y >= p_oof - k_glob * a) & (y <= p_oof + k_glob * b)
note(f"step 10 recomputed: k {k_glob:.4f}; cross-fitted coverage {hold_g.mean():.4f}; in-sample {insample_g.mean():.4f}; "
     f"median width {np.median(k_glob * (a + b)):.4f}")
if round(k_glob, 3) != 1.060 or round(hold_g.mean(), 3) != 0.803:
    note("STOPPED: step 10 not reproduced (paper k 1.060, coverage 0.803)"); finish(1)

groups = {"all": np.ones(len(y), bool), "urban": df.urban.to_numpy() == 1, "rural": df.urban.to_numpy() == 0,
          "Punjab": (df.DHSREGNA.astype(str).str.lower() == "punjab").to_numpy(),
          "Lahore (13 clusters)": df.in_lahore.to_numpy(bool)}
arows = []
for g, m in groups.items():
    for kind, hit in [("cross-fitted (k from other 4 folds)", hold_g), ("in-sample (global k)", insample_g)]:
        kk, n = int(hit[m].sum()), int(m.sum())
        l_, h_ = wilson(kk, n)
        arows.append({"group": g, "coverage_type": kind, "n_clusters": n, "covered": kk, "coverage": kk / n,
                      "wilson_low": l_, "wilson_high": h_})
pd.DataFrame(arows).to_csv(rpath("interval_audit_coverage.csv"), index=False)
for r in arows:
    note(f"COVERAGE {r['group']:<20s} {r['coverage_type']:<36s} {r['covered']:>3}/{r['n_clusters']:<3} = {r['coverage']:.3f} "
         f"[{r['wilson_low']:.3f}, {r['wilson_high']:.3f}]")

# ------------------------------------------------------------------ 2. grid cells and full-sample check
cells = pd.DataFrame(gpd.read_file(P / "poverty_heat.gpkg", layer=sorted(
    n for n in gpd.list_layers(P / "poverty_heat.gpkg").name if n.startswith("poverty_heat_"))[-1]).drop(columns="geometry"))
cells["zone"] = cells.zone.astype(str)
fg = pd.read_csv(P / "features_grid.csv")
fg = fg[(fg.year == 2024) & fg.cell_id.isin(cells.cell_id)].copy()
fg["urban"] = (fg.zone != "rural").astype(int)
fg = cells[["cell_id"]].merge(fg, on="cell_id", how="left")             # same order as cells
Xg_raw = fg.reindex(columns=FEATS)
NC = len(cells)

dfb = df[BASE].copy()


def fit_predict(idx):
    Xt = dfb.iloc[idx]
    fill = Xt.median()
    Xa = Xt.fillna(fill).to_numpy(float)
    Xa = np.column_stack([Xa, df.urban.to_numpy(float)[idx]])
    mdl = make_model("ridge", SEED).fit(Xa, y[idx])
    Xg = Xg_raw.copy()
    Xg[BASE] = Xg[BASE].fillna(fill)
    return mdl.predict(Xg.to_numpy(float)), float(mdl[-1].alpha_)


# the map model used the 346-cluster medians from best_model.json; check the full-sample refit matches it
full_pred, full_alpha = fit_predict(np.arange(len(y)))
dmax = float(np.max(np.abs(full_pred - cells.wealth_native.to_numpy(float))))
note(f"full-sample refit vs mapped wealth_native: max |diff| {dmax:.2e}; alpha {full_alpha:.4g}")
if dmax > 1e-4:
    note("STOPPED: full-sample refit does not reproduce the mapped point estimates"); finish(1)

# ------------------------------------------------------------------ 3. spatial-block bootstrap
ublocks = np.unique(blocks)
rows_of = {bl: np.where(blocks == bl)[0] for bl in ublocks}
note(f"blocks: {len(ublocks)} (25 km) over {len(y)} clusters; resampling blocks with replacement")
t = time.time()
D = np.empty((N_DRAWS, NC), np.float32)
seedlog = []
for d in range(N_DRAWS):
    rng = np.random.default_rng(SEED + d)
    pick = rng.choice(ublocks, len(ublocks), replace=True)
    idx = np.concatenate([rows_of[bl] for bl in pick])
    D[d], al = fit_predict(idx)
    seedlog.append((d, SEED + d, len(idx), len(np.unique(pick)), al))
note(f"bootstrap: {N_DRAWS} fits in {time.time() - t:.0f} s; training sizes {min(s[2] for s in seedlog)}-"
     f"{max(s[2] for s in seedlog)} clusters; alpha range {min(s[4] for s in seedlog):.3g}-{max(s[4] for s in seedlog):.3g}")
pd.DataFrame(seedlog, columns=["draw", "seed", "n_train_clusters", "n_unique_blocks", "alpha"]).to_csv(
    rpath("bootstrap_draw_seeds.csv"), index=False)
np.savez_compressed(P / "bootstrap_cell_predictions_2024.npz", cell_id=cells.cell_id.to_numpy(), draws=D)

w0 = cells.wealth_native.to_numpy(float)
t_cut0 = np.quantile(w0, [1 / 3, 2 / 3])
cls0 = np.searchsorted(t_cut0, w0, side="left")                       # 0 poorest, 1 middle, 2 richest (<= cut is lower)
tq = np.quantile(D, [1 / 3, 2 / 3], axis=1).T                          # per draw tercile cuts (district-wide)
q20 = np.quantile(D, 0.2, axis=1)[:, None]
q80 = np.quantile(D, 0.8, axis=1)[:, None]
cls_d = (D > tq[:, [0]]).astype(int) + (D > tq[:, [1]]).astype(int)
summ = pd.DataFrame({
    "cell_id": cells.cell_id, "zone": cells.zone, "tehsil": cells.tehsil, "mouza_name": cells.mouza_name,
    "wealth_point": w0, "boot_mean": D.mean(0), "boot_sd": D.std(0, ddof=1),
    "boot_p10": np.percentile(D, 10, axis=0), "boot_p90": np.percentile(D, 90, axis=0),
    "p_poorest_tercile": (D <= tq[:, [0]]).mean(0), "p_poorest_quintile": (D <= q20).mean(0),
    "p_richest_quintile": (D > q80).mean(0), "tercile_point": cls0, "tercile_stability": (cls_d == cls0).mean(0)})
summ["boot_width80"] = summ.boot_p90 - summ.boot_p10
summ.to_csv(rpath("bootstrap_cell_summaries.csv"), index=False)
for z, g in summ.groupby("zone"):
    note(f"BOOT {z:<11s} cells {len(g):>5}: median SD {g.boot_sd.median():.3f}; median 80% width {g.boot_width80.median():.3f}; "
         f"median tercile stability {g.tercile_stability.median():.2f}; cells with stability >= 0.8: {(g.tercile_stability >= .8).mean():.0%}")
note(f"BOOT all: median 80% width {summ.boot_width80.median():.3f} (model-estimation uncertainty only; the conformal "
     f"interval also carries residual error); stability >= 0.8 in {(summ.tercile_stability >= .8).mean():.0%} of cells")

# ------------------------------------------------------------------ 4. Mondrian conformal by DHS urban/rural
zone_c = np.where(df.urban.to_numpy() == 1, "urban", "rural")
mrows, k_z = [], {}
for z in ["urban", "rural"]:
    iz = np.where(zone_c == z)[0]
    k_z[z] = k_for(iz)
    hold = np.zeros(len(y), bool)
    for f in np.unique(folds):
        te = (folds == f) & (zone_c == z)
        tr = np.where((folds != f) & (zone_c == z))[0]
        kf = k_for(tr)
        hold[te] = (y[te] >= p_oof[te] - kf * a[te]) & (y[te] <= p_oof[te] + kf * b[te])
    cov = hold[iz].mean()
    l_, h_ = wilson(int(hold[iz].sum()), len(iz))
    old = hold_g[iz].mean()
    mrows.append({"zone": z, "n_clusters": len(iz), "k_mondrian": k_z[z], "k_global": k_glob,
                  "coverage_mondrian_crossfit": cov, "wilson_low": l_, "wilson_high": h_,
                  "coverage_global_crossfit": old, "median_width_dhs_mondrian": float(np.median(k_z[z] * (a[iz] + b[iz]))),
                  "median_width_dhs_global": float(np.median(k_glob * (a[iz] + b[iz]))),
                  "thin_calibration": len(iz) < 100, "outside_0.75_0.85": not (0.75 <= cov <= 0.85)})
    note(f"MONDRIAN {z}: n {len(iz)}, k {k_z[z]:.3f} (global {k_glob:.3f}), cross-fitted coverage {cov:.3f} "
         f"[{l_:.3f}, {h_:.3f}] (global k: {old:.3f})" + ("  ** OUTSIDE 0.75-0.85 **" if not 0.75 <= cov <= 0.85 else ""))
qf = quantile_forest(SEED).fit(Xc, y)                                  # as step 10's final forest
Xg_fill = Xg_raw.fillna(meta["fill_values"]).to_numpy(float)
qg = qf.predict(Xg_fill, quantiles=[qlo, 0.5, qhi])
ag, bg = np.maximum(qg[:, 1] - qg[:, 0], EPS), np.maximum(qg[:, 2] - qg[:, 1], EPS)
w_old = k_glob * (ag + bg)
dw = float(np.max(np.abs(w_old - cells.interval_width.to_numpy(float))))
note(f"grid: recomputed global-k widths vs mapped interval_width: max |diff| {dw:.2e}"
     f"; median {np.median(w_old):.3f} (paper 1.46)")
if dw > 1e-3:
    note("FLAG: recomputed grid widths differ from the mapped interval_width")
kcell = np.where(cells.zone.to_numpy() == "rural", k_z["rural"], k_z["urban"])
note("grid: urban-core AND peri-urban cells use the urban k (DHS has only an urban/rural flag); rural cells the rural k")
w_new = kcell * (ag + bg)
summ["width_global_k"], summ["width_mondrian"] = w_old, w_new
summ.to_csv(rpath("bootstrap_cell_summaries.csv"), index=False)
for z in ["all", "urban_core", "peri_urban", "rural"]:
    m = np.ones(NC, bool) if z == "all" else (cells.zone.to_numpy() == z)
    mrows.append({"zone": f"grid {z}", "n_clusters": int(m.sum()), "median_width_grid_global": float(np.median(w_old[m])),
                  "median_width_grid_mondrian": float(np.median(w_new[m]))})
    note(f"GRID {z:<10s} cells {int(m.sum()):>5}: median width global k {np.median(w_old[m]):.3f} -> Mondrian {np.median(w_new[m]):.3f}")
allcov = sum(r["coverage_mondrian_crossfit"] * r["n_clusters"] for r in mrows[:2]) / len(y)
note(f"MONDRIAN overall cross-fitted coverage {allcov:.3f} (global {hold_g.mean():.3f})")
pd.DataFrame(mrows).to_csv(rpath("mondrian_conformal_by_zone.csv"), index=False)

# ------------------------------------------------------------------ 5. probabilistic priority list (step 27 overlay)
ha = pd.read_csv(rpath("heat_audit.csv"))[["cell_id", "inhabited", "l2", "l2_valid_share"]]
cells2 = cells.merge(ha, on="cell_id", how="left")
L2 = np.where(cells2.l2_valid_share >= 0.30, cells2.l2, np.nan)
S = (cells2.inhabited.fillna(False).to_numpy(bool)) & ~np.isnan(L2)
hot = L2[S] > np.quantile(L2[S], 2 / 3)
DS = D[:, S]
poor_d = DS <= np.quantile(DS, 1 / 3, axis=1)[:, None]
pri_d = poor_d & hot[None, :]
pri_point = (w0[S] <= np.quantile(w0[S], 1 / 3)) & hot
note(f"PRIORITY overlay: inhabited cells with L2 {int(S.sum())}; point-estimate priority cells {int(pri_point.sum())} "
     f"(step 27: 403); LST cut {np.quantile(L2[S], 2 / 3):.3f} C held fixed")
if int(pri_point.sum()) != 403:
    note("FLAG: point-estimate count differs from step 27's 403")
pp = pri_d.mean(0)
pc = cells2.loc[S, ["cell_id", "zone", "tehsil", "mouza_name", "PULSEID"]].copy()
pc["p_priority"], pc["priority_point"] = pp, pri_point
pc["confident"], pc["likely"] = pp >= 0.80, pp >= 0.50
pc["in_original_399"] = pc.cell_id.isin(set(cells.cell_id[cells.priority.astype(bool)]))
pc.to_csv(rpath("priority_probability_cells.csv"), index=False)
n_conf, n_like = int(pc.confident.sum()), int(pc.likely.sum())
note(f"PRIORITY confident (P>=0.80) {n_conf}; likely (P>=0.50) {n_like}; point list {int(pri_point.sum())}; "
     f"original 399 list ({int(pc.in_original_399.sum())} of them inhabited with L2)")
orig = cells[cells.priority.astype(bool)]
for by in ["zone", "tehsil"]:
    t1 = pc.groupby(by).agg(confident=("confident", "sum"), likely=("likely", "sum"), point=("priority_point", "sum"))
    t1["original_399"] = orig.groupby(by).size()
    note(f"PRIORITY by {by}:\n" + t1.fillna(0).astype(int).to_string())
if n_conf < 50:
    note(f"STOPPED: only {n_conf} confident priority cells (< 50). Threshold not loosened.")
    finish(0)

# mouza ranks
mz_ids = pc.PULSEID.to_numpy()
umz = np.unique(mz_ids)
cnt = np.stack([pri_d[:, mz_ids == m].sum(1) for m in umz], axis=1)          # draws x mouzas
ranks = np.zeros_like(cnt)                                  # rank 1 = most priority cells; ties share the min rank
for d_ in range(N_DRAWS):
    s = pd.Series(cnt[d_]); ranks[d_] = s.rank(method="min", ascending=False).to_numpy()
names = dict(zip(cells.PULSEID, cells.mouza_name)); teh = dict(zip(cells.PULSEID, cells.tehsil))
mr = pd.DataFrame({"PULSEID": umz, "mouza_name": [names[m] for m in umz], "tehsil": [teh[m] for m in umz],
                   "expected_priority_cells": np.array([pp[mz_ids == m].sum() for m in umz]),
                   "count_p2.5": np.percentile(cnt, 2.5, 0), "count_p97.5": np.percentile(cnt, 97.5, 0),
                   "rank_median": np.median(ranks, 0), "rank_p2.5": np.percentile(ranks, 2.5, 0),
                   "rank_p97.5": np.percentile(ranks, 97.5, 0), "share_draws_top15": (ranks <= 15).mean(0)})
old15 = pd.read_csv(rpath("poverty_heat_mouza.csv")).sort_values(["priority_cells", "priority_share"], ascending=False).head(15)
mr["in_paper_top15"] = mr.PULSEID.isin(old15.PULSEID)
mr = mr.sort_values("expected_priority_cells", ascending=False)
mr.to_csv(rpath("priority_mouza_ranks.csv"), index=False)
keep80 = mr[mr.in_paper_top15 & (mr.share_draws_top15 >= 0.8)]
note(f"MOUZA paper top-15 that stay top-15 in >= 80% of draws: {len(keep80)} "
     f"({', '.join(keep80.mouza_name) if len(keep80) else 'none'}); paper top-15 with no inhabited L2 cell: "
     f"{len(set(old15.PULSEID) - set(umz))}")
note("MOUZA top 15 by expected priority cells:\n" + mr.head(15)[["mouza_name", "tehsil", "expected_priority_cells", "count_p2.5",
                                                                  "count_p97.5", "rank_median", "rank_p2.5", "rank_p97.5", "share_draws_top15"]].round(2).to_string(index=False))

# tehsil means with bootstrap CI (all 7178 cells, simple cell mean as Table 6)
th = cells.tehsil.to_numpy()
tr_ = []
tmeans = {}
for t_ in np.unique(th):
    m = th == t_
    tm = D[:, m].mean(1)
    tmeans[t_] = tm
    tr_.append({"tehsil": t_, "cells": int(m.sum()), "mean_point": w0[m].mean(), "boot_p2.5": np.percentile(tm, 2.5),
                "boot_p97.5": np.percentile(tm, 97.5)})
tdf = pd.DataFrame(tr_).sort_values("mean_point")
pairs = []
tl = list(tdf.tehsil)
for i in range(len(tl)):
    for j in range(i + 1, len(tl)):
        A_, B_ = tdf.set_index("tehsil").loc[tl[i]], tdf.set_index("tehsil").loc[tl[j]]
        overlap = not (A_["boot_p97.5"] < B_["boot_p2.5"] or B_["boot_p97.5"] < A_["boot_p2.5"])
        diff = tmeans[tl[j]] - tmeans[tl[i]]
        pairs.append({"tehsil": f"PAIR {tl[i]} vs {tl[j]}", "cells": np.nan, "mean_point": float(w0[th == tl[j]].mean() - w0[th == tl[i]].mean()),
                      "boot_p2.5": np.percentile(diff, 2.5), "boot_p97.5": np.percentile(diff, 97.5),
                      "cis_overlap": overlap, "share_draws_diff_gt_0": float((diff > 0).mean())})
pd.concat([tdf, pd.DataFrame(pairs)], ignore_index=True).to_csv(rpath("tehsil_wealth_bootstrap_ci.csv"), index=False)
note("TEHSIL means (95% bootstrap):\n" + tdf.round(3).to_string(index=False))
for a_, b_ in [("Sadar", "Wahga"), ("Lahore Cantt", "Allama Iqbal")]:
    r = [p for p in pairs if p["tehsil"] in (f"PAIR {a_} vs {b_}", f"PAIR {b_} vs {a_}")][0]
    note(f"TEHSIL {r['tehsil']}: diff {r['mean_point']:+.3f} [{r['boot_p2.5']:+.3f}, {r['boot_p97.5']:+.3f}], CIs overlap: {r['cis_overlap']}")
note(f"TEHSIL pairs whose CIs do not overlap: {sum(not p['cis_overlap'] for p in pairs)} of {len(pairs)}")

# ------------------------------------------------------------------ 6. katchi cells (step 18 definition)
grid = gpd.read_file(P / "grid.gpkg", layer="grid")[["cell_id", "geometry"]].to_crs(CRS)
ka = gpd.read_file(X / "katchi_abadis_slumi_lahore.geojson").to_crs(CRS)
ka = ka[ka.geometry.notna() & ~ka.geometry.is_empty].copy(); ka["geometry"] = ka.geometry.make_valid()
ov = gpd.overlay(grid, ka[["geometry"]].dissolve(), how="intersection", keep_geom_type=True)
kshare = (ov.set_index("cell_id").area / grid.set_index("cell_id").area.reindex(ov.cell_id).values).groupby(level=0).sum()
inside = set(grid[grid.intersects(ka.union_all().convex_hull.buffer(1000))].cell_id)
summ["katchi"] = summ.cell_id.map(kshare).fillna(0) >= 0.25
summ["in_extent"] = summ.cell_id.isin(inside)
kk = summ[summ.katchi & summ.in_extent]
ctrl = summ[~summ.katchi & summ.in_extent]
krow = [{"group": g, "cells": len(s), "median_boot_sd": s.boot_sd.median(), "median_boot_width80": s.boot_width80.median(),
         "share_p_poorest_quintile_gt_0.5": (s.p_poorest_quintile > 0.5).mean(),
         "share_p_poorest_tercile_gt_0.5": (s.p_poorest_tercile > 0.5).mean(), "median_tercile_stability": s.tercile_stability.median()}
        for g, s in [("katchi cells (>=25% covered)", kk), ("other cells in annotated extent", ctrl)]]
pd.DataFrame(krow).to_csv(rpath("katchi_uncertainty.csv"), index=False)
for r in krow:
    note(f"KATCHI {r['group']:<34s} n {r['cells']:>4}: median SD {r['median_boot_sd']:.3f}; P(poorest quintile)>0.5 in "
         f"{r['share_p_poorest_quintile_gt_0.5']:.1%}; P(poorest tercile)>0.5 in {r['share_p_poorest_tercile_gt_0.5']:.1%}")
if len(kk) != 131:
    note(f"FLAG: {len(kk)} katchi cells, paper 131")
finish(0)
