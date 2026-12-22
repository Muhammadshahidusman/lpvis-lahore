"""29  Validation legs reported honestly: V2 with CIs and sensitivities, V1 against baselines, V3 cleaned and
    calibrated, and a blind third-rater package. No model retuning; targets unchanged.

Model used everywhere: the final 78-predictor ridge (V1 = out-of-fold from step 09; V2/V3 = 2024 grid predictions).
Seed 42 for every bootstrap (2000 resamples) and for the third-rater draw.

Outputs (Results/): v3_cell_set_reconciliation.csv, v2_auc_with_ci.csv, v2_sensitivity.csv, v1_baselines_by_subset.csv,
  v3_stats_three_versions.csv, v3_rater_independence.csv, v3_confusion_matrix.csv, v3_calibration_by_expert_class.csv,
  v3_by_zone.csv, v2_katchi_cells_exact.csv, validation_log.txt
  ../third_rater/: rating_sheet.csv, protocol.txt, key_PRIVATE.csv, analysis_plan.txt (+ SHA-256 in the log)
Run: python scripts/29_validation_honest.py   (bat_Files/run_29.bat)
"""
import hashlib
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata, spearmanr

from lpvis.config import get_logger, load_config, rpath
from lpvis.cv import block_folds, spatial_blocks
from lpvis.validation import weighted_kappa

log = get_logger("29_val")
cfg = load_config()
P, X, O = (cfg["paths"][k] for k in ["processed", "external", "outputs"])
M, CRS = cfg["model"], cfg["project"]["crs_analysis"]
SEED, NB = M["random_state"], 2000
ROOT = O.parent
LOG: list[str] = []
T0 = time.time()


def note(s=""):
    log.info(s)
    LOG.append(s)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def finish(code=0):
    note(f"total runtime {time.time() - T0:.0f} s")
    (rpath("validation_log.txt")).write_text("\n".join(LOG) + "\n", encoding="utf-8")
    sys.exit(code)


def auc(pos, neg):
    """P(katchi score < control score) + 0.5 ties (same as lpvis.validation.auc_lower_is_positive)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    r = rankdata(np.r_[neg, pos])
    return (r[:len(neg)].sum() - len(neg) * (len(neg) + 1) / 2) / (len(pos) * len(neg))


def ci(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    return (np.percentile(v, 2.5), np.percentile(v, 97.5)) if len(v) else (np.nan, np.nan)


def partial_rho(x, y, groups):
    rx, ry = rankdata(x), rankdata(y)
    D = pd.get_dummies(pd.Series(groups).astype(str)).to_numpy(float)
    ex = rx - D @ np.linalg.lstsq(D, rx, rcond=None)[0]
    ey = ry - D @ np.linalg.lstsq(D, ry, rcond=None)[0]
    return pearsonr(ex, ey).statistic


note(f"29_validation_honest started {datetime.now():%Y-%m-%d %H:%M:%S}; seed {SEED}; bootstrap {NB}")

# ------------------------------------------------------------------ cells (2024 map) and grid
# Same source as step 13 (which produced the paper's V2/V3 numbers): all 7540 grid cells for 2024.
# District percentile ranks and quintiles are computed over the 7178 mapped cells (>= 50% inside the district).
cells = pd.DataFrame(gpd.read_file(P / "wealth_500m.gpkg", layer="wealth_2024").drop(columns="geometry"))
cells["zone"] = cells.zone.astype(str)
note(f"wealth_500m.gpkg/wealth_2024 sha256 {sha(P / 'wealth_500m.gpkg')[:16]}; cells {len(cells)}")
grid = gpd.read_file(P / "grid.gpkg", layer="grid").to_crs(CRS)
fg = pd.read_csv(P / "features_grid.csv", usecols=lambda c: c in {"cell_id", "year", "viirs", "viirs_log"})
fg = fg[fg.year == 2024].drop(columns="year")
if "viirs_log" not in fg:
    fg["viirs_log"] = np.log1p(fg["viirs"].clip(lower=0))
fg = fg[["cell_id", "viirs_log"]].drop_duplicates("cell_id")
cells = cells.merge(grid[["cell_id", "built_share"]], on="cell_id", how="left").merge(fg, on="cell_id", how="left")
dist = cells.frac_in_district >= 0.5
note(f"cells in district map (>= 50% inside): {int(dist.sum())}")
cells.loc[dist, "pct"] = cells.loc[dist, "wealth_native"].rank(pct=True)
cells.loc[dist, "dq"] = pd.qcut(cells.loc[dist, "wealth_native"].rank(method="first"), 5, labels=False) + 1
cells["pct"] = cells.pct.fillna(cells.wealth_native.apply(lambda v: (cells.loc[dist, "wealth_native"] <= v).mean()))
cells["dq"] = cells.dq.fillna(np.ceil(cells.pct * 5).clip(1, 5))

# ================================================================== TASK 2: V2
ka = gpd.read_file(X / "katchi_abadis_slumi_lahore.geojson").to_crs(CRS)
ka = ka[ka.geometry.notna() & ~ka.geometry.is_empty].copy()
ka["geometry"] = ka.geometry.make_valid()
note(f"V2 polygons {len(ka)} (sha256 {sha(X / 'katchi_abadis_slumi_lahore.geojson')[:16]})")
ov = gpd.overlay(grid[["cell_id", "geometry"]], ka[["geometry"]].dissolve(), how="intersection", keep_geom_type=True)
cover = (ov.set_index("cell_id").area / grid.set_index("cell_id").area.reindex(ov.cell_id).values).groupby(level=0).sum()
hull = ka.union_all().convex_hull
extent = {d: set(grid[grid.intersects(hull.buffer(d))].cell_id) for d in (500, 1000, 2000)}
c2 = cells[["cell_id", "zone", "wealth_native", "built_share"]].copy()
c2["cover"] = c2.cell_id.map(cover).fillna(0.0)
cent = grid.set_index("cell_id").centroid
c2["blk2"] = [f"{int(p.x // 2000)}_{int(p.y // 2000)}" for p in cent.reindex(c2.cell_id)]
pd.DataFrame({"cell_id": c2.cell_id, "katchi_cover": c2.cover, "katchi_25": c2.cover >= 0.25,
              "in_extent_1km": c2.cell_id.isin(extent[1000])}).to_csv(rpath("v2_katchi_cells_exact.csv"), index=False)


def v2_set(rule=0.25, ext=1000):
    d = c2[c2.cell_id.isin(extent[ext])].copy()
    d["k"] = d.cover >= rule
    return d.reset_index(drop=True)


def v2_stats(d, score="wealth_native"):
    s, k, z = d[score].to_numpy(float), d.k.to_numpy(bool), d.zone.to_numpy()
    out = {"pooled": auc(s[k], s[~k])}
    a_, n_ = [], []
    for zz in ["urban_core", "peri_urban", "rural"]:
        m = z == zz
        out[zz] = auc(s[m & k], s[m & ~k])
        if (m & k).sum() >= 3:
            a_.append(out[zz]); n_.append((m & k).sum())
    out["within_zone"] = float(np.average(a_, weights=n_)) if a_ else np.nan
    nc = z != "urban_core"
    out["non_core"] = auc(s[nc & k], s[nc & ~k])
    return out


def strat_boot(d, score="wealth_native", nb=NB):
    rng = np.random.default_rng(SEED)
    zs = d.zone.to_numpy(); kk = d.k.to_numpy(bool)
    idx = {(zz, f): np.where((zs == zz) & (kk == f))[0] for zz in np.unique(zs) for f in (True, False)}
    res = []
    for _ in range(nb):
        pick = np.concatenate([rng.choice(v, len(v), replace=True) for v in idx.values() if len(v)])
        res.append(v2_stats(d.iloc[pick], score))
    return pd.DataFrame(res)


def block_boot(d, score="wealth_native", nb=NB):
    rng = np.random.default_rng(SEED)
    bl = d.blk2.to_numpy(); ub = np.unique(bl)
    rows_of = {b: np.where(bl == b)[0] for b in ub}
    res = []
    for _ in range(nb):
        pick = np.concatenate([rows_of[b] for b in rng.choice(ub, len(ub), replace=True)])
        res.append(v2_stats(d.iloc[pick], score))
    return pd.DataFrame(res)


main = v2_set()
note(f"V2 main set (cover >= 25%, hull + 1 km): katchi {int(main.k.sum())}, controls {int((~main.k).sum())}; "
     f"by zone katchi {main[main.k].zone.value_counts().to_dict()}")
if int(main.k.sum()) != 131 or int((~main.k).sum()) != 2191:
    note("STOPPED: V2 cell set does not reproduce 131 / 2191"); finish(1)
pt = v2_stats(main)
sb, bb = strat_boot(main), block_boot(main)
rng = np.random.default_rng(SEED)
rand = [auc(*(lambda s: (s[main.k.to_numpy()], s[~main.k.to_numpy()]))(rng.random(len(main)))) for _ in range(NB)]
built = v2_stats(main, "built_share")
rows = []
for key in ["within_zone", "pooled", "urban_core", "peri_urban", "rural", "non_core"]:
    zz = {"urban_core": "urban_core", "peri_urban": "peri_urban", "rural": "rural"}.get(key)
    nk = int(main.k.sum()) if zz is None else int((main.k & (main.zone == zz)).sum())
    if key == "non_core":
        nk = int((main.k & (main.zone != "urban_core")).sum())
    l1, h1 = ci(sb[key]); l2, h2 = ci(bb[key])
    rows.append({"measure": key, "n_katchi": nk, "auc": pt[key], "ci_cell_strat_low": l1, "ci_cell_strat_high": h1,
                 "ci_2km_block_low": l2, "ci_2km_block_high": h2, "builtup_share_only_auc": built[key],
                 "target": 0.75 if key in ("within_zone", "pooled") else np.nan,
                 "meets_0.75": pt[key] >= 0.75, "ci_excludes_0.75_below": (h1 < 0.75) and (h2 < 0.75)})
rl, rh = ci(rand)
rows.append({"measure": "random score baseline (pooled)", "auc": float(np.mean(rand)), "ci_cell_strat_low": rl, "ci_cell_strat_high": rh})
v2 = pd.DataFrame(rows)
v2.to_csv(rpath("v2_auc_with_ci.csv"), index=False)
for r in rows:
    note(f"V2 {r['measure']:<32s} n {r.get('n_katchi', '')!s:>4} AUC {r['auc']:.3f}  cell-CI [{r['ci_cell_strat_low']:.3f}, "
         f"{r['ci_cell_strat_high']:.3f}]  2km-block-CI [{r.get('ci_2km_block_low', np.nan):.3f}, {r.get('ci_2km_block_high', np.nan):.3f}]"
         f"  built-up-only {r.get('builtup_share_only_auc', np.nan):.3f}")

srows = []
for rule in (0.10, 0.25, 0.50):
    for ext in (500, 1000, 2000):
        d = v2_set(rule, ext)
        s_ = v2_stats(d)
        b_ = strat_boot(d, nb=1000)
        lo_, hi_ = ci(b_["within_zone"]); lp, hp = ci(b_["pooled"])
        srows.append({"katchi_rule_cover": rule, "control_extent_m": ext, "n_katchi": int(d.k.sum()), "n_control": int((~d.k).sum()),
                      "within_zone": s_["within_zone"], "within_ci_low": lo_, "within_ci_high": hi_,
                      "pooled": s_["pooled"], "pooled_ci_low": lp, "pooled_ci_high": hp,
                      "urban_core": s_["urban_core"], "non_core": s_["non_core"]})
        note(f"V2 sens cover>={rule:.2f} hull+{ext} m: katchi {int(d.k.sum())} ctrl {int((~d.k).sum())} within {s_['within_zone']:.3f} "
             f"[{lo_:.3f},{hi_:.3f}] pooled {s_['pooled']:.3f} [{lp:.3f},{hp:.3f}]")
pd.DataFrame(srows).to_csv(rpath("v2_sensitivity.csv"), index=False)

# ================================================================== TASK 3: V1
df = pd.read_csv(P / "features_dhs.csv")
df = df[df.keep].reset_index(drop=True)
df = df.drop(columns=[c for c in ["DHSREGNA"] if c in df]).merge(
    pd.read_csv(P / "dhs_clusters.csv")[["DHSCLUST", "DHSREGNA"]], on="DHSCLUST", how="left")
oof = pd.read_csv(rpath("oof_predictions.csv"))
df = df.merge(oof[["DHSCLUST", "y", "A_both_morph_ridge", "A_viirs_only_ridge", "A_classic_ridge"]], on="DHSCLUST", how="inner")
note(f"V1 clusters after keep + OOF merge: {len(df)}")
y = df.y.to_numpy(float)                     # the label stored with the step-09 OOF predictions
blocks = spatial_blocks(df.LONGNUM, df.LATNUM, M["cv_block_km"])
folds = block_folds(blocks, 5, SEED)
prov = df.DHSREGNA.astype(str).str.lower().to_numpy()
pm = np.full(len(y), np.nan)
for f in np.unique(folds):
    tr, te = folds != f, folds == f
    means = pd.Series(y[tr]).groupby(prov[tr]).mean()
    pm[te] = [means.get(p_, y[tr].mean()) for p_ in prov[te]]
df["province_mean_only"] = pm
PRED = {"final model (78)": "A_both_morph_ridge", "classic indicators only": "A_classic_ridge",
        "night lights only": "A_viirs_only_ridge", "province mean only (training fold)": "province_mean_only"}
SUB = {"all": np.ones(len(y), bool), "urban": df.urban.to_numpy() == 1}
for p_, n_ in pd.Series(prov).value_counts().items():
    if n_ >= 20:
        SUB[f"{p_} only"] = prov == p_
assert round(spearmanr(df.A_both_morph_ridge, y).statistic, 3) == 0.831, "V1 does not reproduce 0.831"
ub = np.unique(blocks); rows_of = {b: np.where(blocks == b)[0] for b in ub}
rng = np.random.default_rng(SEED)
picks = [np.concatenate([rows_of[b] for b in rng.choice(ub, len(ub), replace=True)]) for _ in range(NB)]
v1rows = []
for pname, colp in PRED.items():
    x = df[colp].to_numpy(float)
    for sname, m in list(SUB.items()) + [("all, partial on province", None)]:
        if m is None:
            est = partial_rho(x, y, prov)
            boots = [partial_rho(x[i], y[i], prov[i]) for i in picks]
            n_ = len(y)
        else:
            est = spearmanr(x[m], y[m]).statistic
            boots = [spearmanr(x[i][m[i]], y[i][m[i]]).statistic if m[i].sum() > 5 else np.nan for i in picks]
            n_ = int(m.sum())
        lo_, hi_ = ci(boots)
        v1rows.append({"predictor": pname, "subset": sname, "n_clusters": n_, "rho": est, "ci_low": lo_, "ci_high": hi_})
v1 = pd.DataFrame(v1rows)
v1.to_csv(rpath("v1_baselines_by_subset.csv"), index=False)
for _, r in v1.iterrows():
    note(f"V1 {r.predictor:<36s} {r.subset:<26s} n {r.n_clusters:>3}  rho {r.rho:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}]")
g = lambda p_, s_: float(v1[(v1.predictor == p_) & (v1.subset == s_)].rho.iloc[0])
note(f"V1 ONE LINE: of 0.831, {g('final model (78)', 'punjab only'):.2f} survives inside Punjab and "
     f"{g('final model (78)', 'all, partial on province'):.2f} after removing province effects "
     f"(province-mean-only baseline {g('province mean only (training fold)', 'all'):.2f}; night lights {g('night lights only', 'all'):.2f}).")

# ================================================================== TASK 4: V3
sheet_p = O / "labelling" / "labelling_sheet.csv"
r1p = ROOT / "lahore-poverty" / "labelling" / "labels_rater1_2026-10-19.csv"
r2p = ROOT / "lahore-poverty" / "labelling" / "labels_rater2_2026-10-20.csv"
for p_ in (sheet_p, r1p, r2p):
    note(f"V3 input {p_.name} sha256 {sha(p_)[:16]}")
s = pd.read_csv(sheet_p)
s["has1"], s["has2"] = s.rater_1.notna(), s.rater_2.notna()
s["set"] = np.select([s.has1 & s.has2, s.has1, s.has2], ["both", "rater 1 only", "rater 2 only"], "neither (no housing)")
rec = s.merge(cells[["cell_id", "zone"]], on="cell_id", how="left")
rec[["order", "cell_id", "zone", "rater_1", "rater_2", "set", "notes"]].to_csv(rpath("v3_cell_set_reconciliation.csv"), index=False)
cnt = s.set.value_counts().to_dict()
note(f"V3 sets: {cnt}; rater 1 {int(s.has1.sum())}, rater 2 {int(s.has2.sum())}, union {int((s.has1 | s.has2).sum())}")
if (int(s.has1.sum()), int(s.has2.sum()), int((s.has1 & s.has2).sum()), int((s.has1 | s.has2).sum())) != (337, 354, 330, 361):
    note("STOPPED: V3 cell sets do not reconcile (337/354/330/361)"); finish(1)
s["em"] = s[["rater_1", "rater_2"]].mean(axis=1)
e = s.merge(cells[["cell_id", "zone", "wealth_native", "dq", "pct", "viirs_log", "bld_density_log", "built_share"]], on="cell_id")
e["ec"] = np.ceil(e.em - 0.5)                                   # protocol: x.5 -> lower class


def boot_rho(a_, b_):
    a_, b_ = np.asarray(a_, float), np.asarray(b_, float)
    rng_ = np.random.default_rng(SEED)
    bs = [spearmanr(a_[i], b_[i]).statistic for i in (rng_.integers(0, len(a_), len(a_)) for _ in range(NB))]
    return spearmanr(a_, b_).statistic, *ci(bs)


def boot_kappa(a_, b_):
    a_, b_ = np.asarray(a_, int), np.asarray(b_, int)
    rng_ = np.random.default_rng(SEED)
    bs = [weighted_kappa(a_[i], b_[i]) for i in (rng_.integers(0, len(a_), len(a_)) for _ in range(NB))]
    return weighted_kappa(a_, b_), *ci(bs)


VERS = {"(i) both raters (330)": e.has1 & e.has2, "(ii) any rating, mean of available (361)": e.has1 | e.has2,
        "(iii) original: rater 1 rated (337)": e.has1}
both = e[e.has1 & e.has2]
kap = boot_kappa(both.rater_1, both.rater_2)
v3rows = []
for vname, m in VERS.items():
    d = e[m]
    rho = boot_rho(d.em, d.wealth_native)
    v3rows.append({"version": vname, "n_cells": len(d), "rater_kappa": kap[0], "kappa_ci_low": kap[1], "kappa_ci_high": kap[2],
                   "kappa_n": len(both), "map_vs_mean_rho": rho[0], "rho_ci_low": rho[1], "rho_ci_high": rho[2]})
    note(f"V3 {vname:<42s} n {len(d)}: kappa {kap[0]:.3f} [{kap[1]:.3f},{kap[2]:.3f}] (n {len(both)}); map rho {rho[0]:.3f} [{rho[1]:.3f},{rho[2]:.3f}]")
pd.DataFrame(v3rows).to_csv(rpath("v3_stats_three_versions.csv"), index=False)


def same_share_classes(score, ref):
    """Map classes with the same class shares as `ref` (the paper's 'same shares' cut)."""
    sh = pd.Series(ref).value_counts().sort_index().cumsum() / len(ref)
    return (np.searchsorted(sh.values, pd.Series(score).rank(pct=True, method="first").values, side="left") + 1).clip(1, 5)


irows = []
for rname, col, team in [("rater 1 (study team)", "rater_1", True), ("rater 2 (independent)", "rater_2", False)]:
    d = e[e[col].notna()]
    rho = boot_rho(d[col], d.wealth_native)
    k_ss = boot_kappa(d[col], same_share_classes(d.wealth_native, d[col]))
    k_dq = boot_kappa(d[col], d.dq)
    irows.append({"rater": rname, "team_member": team, "n_cells": len(d), "map_rho": rho[0], "rho_ci_low": rho[1], "rho_ci_high": rho[2],
                  "kappa_vs_map_same_shares": k_ss[0], "kss_ci_low": k_ss[1], "kss_ci_high": k_ss[2],
                  "kappa_vs_map_district_quintiles": k_dq[0], "kdq_ci_low": k_dq[1], "kdq_ci_high": k_dq[2],
                  "rho_meets_0.50": rho[0] >= 0.50})
    note(f"V3 {rname:<22s} n {len(d)}: map rho {rho[0]:.3f} [{rho[1]:.3f},{rho[2]:.3f}]; kappa vs map classes: same shares "
         f"{k_ss[0]:.3f}, district quintiles {k_dq[0]:.3f}" + ("" if rho[0] >= 0.5 else "  ** BELOW 0.50 **"))
d1 = both
irows.append({"rater": "rater 1 vs rater 2 on the 330 both-rated", "n_cells": len(d1),
              "map_rho": spearmanr(d1.rater_1, d1.rater_2).statistic})
pd.DataFrame(irows).to_csv(rpath("v3_rater_independence.csv"), index=False)

e3 = e[e.has1].copy()                                    # the paper's set, for comparability
e3["ec"] = e3.ec.astype(int)
e3["mc_ss"] = same_share_classes(e3.wealth_native, e3.ec)
cm = []
for cut, colc in [("same shares as experts (paper)", "mc_ss"), ("fixed district quintiles", "dq")]:
    t = pd.crosstab(e3.ec, e3[colc]).reindex(index=range(1, 6), columns=range(1, 6), fill_value=0)
    for i in t.index:
        cm.append({"map_cut": cut, "expert_class": i, **{f"map_{j}": int(t.loc[i, j]) for j in t.columns}, "row_n": int(t.loc[i].sum())})
    note(f"V3 confusion ({cut}), rows expert 1-5, cols map 1-5:\n{t.to_string()}")
pd.DataFrame(cm).to_csv(rpath("v3_confusion_matrix.csv"), index=False)

cal = []
for k_ in range(1, 6):
    d = e3[e3.ec == k_]
    if not len(d):
        cal.append({"expert_class": k_, "n": 0}); continue
    cal.append({"expert_class": k_, "n": len(d), "median_pred": d.wealth_native.median(),
                "pred_q25": d.wealth_native.quantile(.25), "pred_q75": d.wealth_native.quantile(.75),
                "median_district_pct_rank": d.pct.median(), "share_bottom20": (d.pct <= .2).mean(),
                "share_bottom40": (d.pct <= .4).mean(), "share_bottom60": (d.pct <= .6).mean()})
cal = pd.DataFrame(cal)
cal.to_csv(rpath("v3_calibration_by_expert_class.csv"), index=False)
note("V3 calibration:\n" + cal.round(3).to_string(index=False))
b1 = cal.loc[cal.expert_class == 1].iloc[0]
note(f"V3 bottom class: median district percentile {b1.median_district_pct_rank:.2f}; only {b1.share_bottom20:.0%} of 'very poor' cells "
     f"are in the district's poorest 20% -> {'COMPRESSED' if b1.median_district_pct_rank > 0.2 else 'not compressed'}")

zrows = []
for z, d in e3.groupby("zone"):
    r_ = boot_rho(d.em, d.wealth_native) if len(d) > 5 else (np.nan,) * 3
    bz = d[d.has2]
    kz = weighted_kappa(bz.rater_1.astype(int), bz.rater_2.astype(int)) if len(bz) > 5 else np.nan
    zrows.append({"zone": z, "n_cells": len(d), "n_both_rated": len(bz), "map_rho": r_[0], "rho_ci_low": r_[1], "rho_ci_high": r_[2],
                  "rater_kappa": kz})
    note(f"V3 zone {z:<11s} n {len(d)}: map rho {r_[0]:.3f} [{r_[1]:.3f},{r_[2]:.3f}]; rater kappa {kz:.3f} (n {len(bz)})")
pd.DataFrame(zrows).to_csv(rpath("v3_by_zone.csv"), index=False)

brow = []
for nm, col in [("LPVIS map", "wealth_native"), ("night lights (viirs_log)", "viirs_log"),
                ("built-up share", "built_share"), ("building density (log)", "bld_density_log")]:
    d = e3.dropna(subset=[col])
    r_ = boot_rho(d.em, d[col])
    brow.append({"predictor_vs_mean_rating": nm, "n": len(d), "rho": r_[0], "ci_low": r_[1], "ci_high": r_[2]})
    note(f"V3 cheap-indicator check: {nm:<26s} rho {r_[0]:+.3f} [{r_[1]:+.3f},{r_[2]:+.3f}] (n {len(d)})")
pd.concat([pd.read_csv(rpath("v3_by_zone.csv")), pd.DataFrame(brow)], ignore_index=True).to_csv(rpath("v3_by_zone.csv"), index=False)

# ================================================================== TASK 5: third-rater package (no ratings)
TR = ROOT / "third_rater"
TR.mkdir(exist_ok=True)
if (TR / "analysis_plan.txt").exists():
    # The package of 21 Oct 2026 is pre-registered by its SHA-256 hashes: never overwrite it on a re-run.
    note("THIRD RATER package already exists; left untouched (frozen, see claude/third_rater_preregistration.md)")
    for f_ in ["rating_sheet.csv", "protocol.txt", "key_PRIVATE.csv", "analysis_plan.txt"]:
        if (TR / f_).exists():
            note(f"THIRD RATER {f_}: sha256 {sha(TR / f_)}")
    finish(0)
rated = set(s.cell_id)
elig = grid[(grid.frac_in_district >= 0.5) & (grid.built_share >= 0.05) & ~grid.cell_id.isin(rated)][["cell_id", "geometry"]]
elig = elig.merge(cells[["cell_id", "zone", "wealth_native"]], on="cell_id")
elig["w_tercile"] = elig.groupby("zone").wealth_native.transform(lambda v: pd.qcut(v.rank(method="first"), 3, labels=[1, 2, 3])).astype(int)
rng = np.random.default_rng(SEED)
pick = []
for z in ["urban_core", "peri_urban", "rural"]:
    for t_, n_ in zip([1, 2, 3], [27, 27, 26]):
        g_ = elig[(elig.zone == z) & (elig.w_tercile == t_)]
        pick.append(g_.sample(min(n_, len(g_)), random_state=int(rng.integers(1e9))))
pick = gpd.GeoDataFrame(pd.concat(pick), geometry="geometry", crs=grid.crs).sample(frac=1, random_state=SEED).reset_index(drop=True)
cen = pick.geometry.centroid.to_crs(4326)
pd.DataFrame({"order": np.arange(1, len(pick) + 1), "cell_id": pick.cell_id, "lat": cen.y.round(6), "lon": cen.x.round(6),
              "class_1_to_5": "", "no_housing": "", "confidence_1_to_3": "", "notes": ""}).to_csv(TR / "rating_sheet.csv", index=False)
pick[["cell_id", "zone", "wealth_native", "w_tercile"]].rename(columns={"wealth_native": "predicted_wealth_2024",
                                                                        "w_tercile": "within_zone_wealth_tercile"}).to_csv(TR / "key_PRIVATE.csv", index=False)
(TR / "protocol.txt").write_text("""LPVIS third-rater protocol (one page)

Task: rate the dominant housing inside each 500 m x 500 m square listed in rating_sheet.csv.
You do not see, and must not look for, any map, model output or other rating of these cells.

Imagery: Esri World Imagery (or Google Earth Pro historical imagery). Use the clearest image dated
between January 2022 and December 2025; write the image date in notes if it is outside that window.
Open each cell at its lat/lon, view the whole 500 m square, and judge only what the image shows.

Rule: rate the DOMINANT (most common) housing type in the built-up part of the square. Ignore fields,
roads and large non-residential sites. When torn between two classes, choose the lower one and say why in notes.
If the square has no residential buildings, put 1 in no_housing and leave class_1_to_5 blank.
confidence_1_to_3: 1 = unsure, 2 = fairly sure, 3 = sure.

Classes (copied from the LPVIS labelling protocol):
1 Very poor     - Katchi abadi or informal cluster: tiny irregular plots, no setbacks, sheet or mixed roofs, unpaved lanes, no greenery
2 Poor          - Dense unplanned old housing: small plots (under 3 marla), narrow winding streets, roofs mostly concrete but patchy, little greenery
3 Middle        - Semi-planned colony: regular small to medium plots (3 to 7 marla), paved streets, some trees, mixed building heights
4 Affluent      - Planned housing scheme: regular 7 to 20 marla plots, wide straight roads, parks, many trees, some rooftop water tanks and solar panels
5 Very affluent - Elite scheme: 1 kanal or larger plots, large houses with lawns, pools visible, gated layout
Villages use the same scale; most villages fall in classes 1 to 3 depending on roof material, house size and lane paving.

Rules: work alone; do not use street names or local knowledge of who lives there; at most 60 cells per session;
do not add any personal information to the sheet. Return the completed rating_sheet.csv.
""", encoding="utf-8")
plan_created = datetime.now()
(TR / "analysis_plan.txt").write_text(f"""LPVIS third-rater analysis plan (pre-specified)
Written {plan_created:%Y-%m-%d %H:%M:%S} local time, BEFORE any third-rater rating exists.

Sample: 240 cells not among the 400 already rated; >= 50% inside Lahore District and >= 5% built-up (same eligibility
as the first sample); 80 per settlement zone, balanced across within-zone predicted-wealth terciles (27/27/26); seed {SEED}.
Order randomised. The rater sees only cell id and centroid; zone and model values are held in key_PRIVATE.csv.

Map scores: LPVIS 2024 wealth_native from the final 78-predictor ridge, unchanged (no refit, no retuning).

Primary metric: Spearman rho between the map and the third rater's class on cells with housing. Target rho >= 0.50.
Inter-rater metric: quadratic weighted kappa >= 0.60, computed ONLY if a second independent rater rates the same 240
cells; otherwise reported as "not available".
Secondary: kappa between rater and map classes (same-shares cut and fixed district quintiles); confusion matrix;
results by zone with n; 95% bootstrap CIs (2000 resamples, seed {SEED}).
Exclusions: cells marked no_housing. No other exclusions.

Reporting rule: results for all three raters (rater 1 = study team, rater 2 = independent, rater 3 = this rater) are
reported whatever they show. Targets will not be moved and no rater will be dropped.
""", encoding="utf-8")
for f_ in ["rating_sheet.csv", "protocol.txt", "key_PRIVATE.csv", "analysis_plan.txt"]:
    note(f"THIRD RATER {f_}: sha256 {sha(TR / f_)}")
note(f"THIRD RATER drawn {len(pick)} cells: {pick.groupby(['zone', 'w_tercile']).size().to_dict()}")
finish(0)
