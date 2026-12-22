"""25  Clean three-arm rerun of the footprint test (ridge only, one run per arm).

  Arm A: 71 predictors  = feature_set("both")                       (7 classic + 64 embeddings), no urban
  Arm B: 72 predictors  = Arm A + urban                              (= step 18 "baseline")
  Arm C: 78 predictors  = Arm A + 6 footprint features + urban       (= step 18 "morph")
The footprint test is B vs C (only the six bm_* columns differ).

Everything else is identical to steps 09/18 and is NOT changed here:
  346 GPS clusters, 5 spatial-block folds (25 km blocks, seed from config), RidgeCV alphas = lpvis.models.ALPHAS,
  StandardScaler inside the pipeline, median imputation from the 346 training clusters (computed once, as before),
  grid cells: urban = zone != rural, missing features filled with the training medians.
V2 labels are only scored, never used to fit or choose anything.

Stops before the bootstrap if Arms B/C do not reproduce the published numbers (0.816, 0.831, 0.712, 0.807,
0.680, 0.580). Otherwise: 2000 paired bootstrap replicates of the within-zone AUC change (B vs C), resampling
katchi and control cells with replacement within each zone.

Outputs  Results/rerun_arms_ABC.csv, Results/rerun_bootstrap_B_vs_C.csv,
         Results/rerun_bootstrap_B_vs_C_summary.csv, Results/rerun_log.txt
Run:     python scripts/25_rerun_arms_ABC.py      (bat_Files/run_25.bat)
"""
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from lpvis.config import get_logger, load_config, rpath
from lpvis.cv import block_folds, metrics, spatial_blocks
from lpvis.features import feature_set
from lpvis.models import ALPHAS, make_model
from lpvis.validation import auc_lower_is_positive, spearman_ci

log = get_logger("25_rerun")
cfg = load_config()
P, E, X, O = (cfg["paths"][k] for k in ["processed", "gee_exports", "external", "outputs"])
M, CRS = cfg["model"], cfg["project"]["crs_analysis"]
SEED = M["random_state"]
N_BOOT = 2000
MORPH = ["bm_count_ha", "bm_area_median_log", "bm_small_share", "bm_large_share", "bm_area_cv", "bm_cover"]
LOG: list[str] = []


def note(s=""):
    log.info(s)
    LOG.append(s)


T_START = time.time()
note(f"25_rerun_arms_ABC  started {datetime.now():%Y-%m-%d %H:%M:%S}")
note(f"seed (config model.random_state) = {SEED}; CV blocks {M['cv_block_km']} km; 5 folds; bootstrap reps {N_BOOT}")
note(f"RidgeCV alpha grid = np.logspace(-2, 4, 25): {', '.join(f'{a:.4g}' for a in ALPHAS)}")


# ------------------------------------------------------------------ helpers copied from step 18 (unchanged)
def read_morph(name, idc):
    files = sorted(f for f in E.glob(f"{name}*.csv") if "(" not in f.name)
    if not files:
        raise SystemExit(f"{name}.csv not found in {E}")
    m = pd.concat([pd.read_csv(f) for f in files], ignore_index=True).drop_duplicates(subset=idc)
    m["bm_area_median_log"] = np.log(pd.to_numeric(m.bm_area_median, errors="coerce"))
    return m[[idc] + MORPH]


def add_morph(d, name, idc):
    return d if all(c in d for c in MORPH) else d.merge(read_morph(name, idc), on=idc, how="left")


# ------------------------------------------------------------------ 1. DHS clusters, folds, arms
df = pd.read_csv(P / "features_dhs.csv")
df = df[df.keep].dropna(subset=["wealth_mean"]).reset_index(drop=True)
df = add_morph(df, "dhs_bmorph", "DHSCLUST")
y = df.wealth_mean.to_numpy(float)
folds = block_folds(spatial_blocks(df.LONGNUM, df.LATNUM, M["cv_block_km"]), 5, SEED)
u = df.urban.to_numpy() == 1
base = [c for c in feature_set("both") if c in df]
note(f"clusters {len(df)}; urban clusters {int(u.sum())}; fold sizes {np.bincount(folds).tolist()}")

ARMS = {  # (columns that get median imputation, add urban?)
    "A": (base, False),
    "B": (base, True),
    "C": (base + MORPH, True),
}


def design(cols, with_urban):
    """Exactly as steps 09/18: median fill over the 346 clusters, then append the urban dummy."""
    Xd = df[cols].copy()
    fill = Xd.median()
    Xd = Xd.fillna(fill)
    if with_urban:
        Xd["urban"] = df.urban
    return Xd, fill


rows, fits, timing = {}, {}, {}
for arm, (cols, with_urban) in ARMS.items():
    t0 = time.time()
    Xd, fill = design(cols, with_urban)
    Xa = Xd.to_numpy(float)
    oof, fold_alpha = np.full(len(y), np.nan), []
    for f in np.unique(folds):                       # same loop as lpvis.cv.cross_validate, alpha recorded
        tr, te = folds != f, folds == f
        mdl = make_model("ridge", SEED).fit(Xa[tr], y[tr])
        oof[te] = mdl.predict(Xa[te])
        fold_alpha.append(float(mdl[-1].alpha_))
    m, mu = metrics(y, oof), metrics(y[u], oof[u])
    full = make_model("ridge", SEED).fit(Xa, y)
    fits[arm] = (full, list(Xd.columns), fill)
    rows[arm] = {"arm": arm, "n_predictors": Xd.shape[1], "has_urban": with_urban,
                 "has_footprints": all(c in Xd for c in MORPH),
                 "dhs_rho": m["spearman"], "dhs_rho_urban": mu["spearman"], "dhs_r2": m["r2"],
                 "dhs_bottom_quintile_recall": m["bottom_quintile_recall"], "n_clusters": m["n"],
                 "n_urban_clusters": mu["n"], "alpha_selected_full": float(full[-1].alpha_),
                 "alpha_per_fold": ";".join(f"{a:.4g}" for a in fold_alpha)}
    timing[arm] = time.time() - t0
    note("")
    note(f"ARM {arm}: {Xd.shape[1]} predictors  (urban={with_urban}, footprints={rows[arm]['has_footprints']})")
    note(f"  columns: {', '.join(Xd.columns)}")
    note(f"  DHS CV rho {m['spearman']:.4f} | urban rho {mu['spearman']:.4f} | R2 {m['r2']:.4f} | "
         f"bottom-quintile recall {m['bottom_quintile_recall']:.4f}")
    note(f"  alpha (refit on all 346) {full[-1].alpha_:.4g}; per fold {rows[arm]['alpha_per_fold']}")

# ------------------------------------------------------------------ 2. grid predictions, 2024 (as in step 18)
t0 = time.time()
feat = pd.read_csv(P / "features_grid.csv")
feat = add_morph(feat[feat.year == 2024].copy(), "grid_bmorph", "cell_id")
feat["urban"] = (feat.zone != "rural").astype(int)
pred = feat[["cell_id", "zone"]].copy()
for arm, (model, cols, fill) in fits.items():
    pred[arm] = model.predict(feat.reindex(columns=cols).fillna(fill).to_numpy(float))
note("")
note(f"grid cells predicted for 2024: {len(pred):,} ({time.time() - t0:.0f} s)")

# ------------------------------------------------------------------ 3. V2 katchi labels (copied from step 18)
grid = gpd.read_file(P / "grid.gpkg", layer="grid")[["cell_id", "geometry"]].to_crs(CRS)
f = next((X / n for n in ["katchi_abadis.gpkg", "katchi_abadis.geojson", "katchi_abadis_slumi_lahore.geojson"]
          if (X / n).exists()))
ka = gpd.read_file(f).to_crs(CRS)
ka = ka[ka.geometry.notna() & ~ka.geometry.is_empty].copy()
ka["geometry"] = ka.geometry.make_valid()
ov = gpd.overlay(grid, ka[["geometry"]].dissolve(), how="intersection", keep_geom_type=True)
share = (ov.set_index("cell_id").area / grid.set_index("cell_id").area.reindex(ov.cell_id).values)
kshare = share.groupby(level=0).sum()
inside = set(grid[grid.intersects(ka.union_all().convex_hull.buffer(1000))].cell_id)
c = pred[pred.cell_id.isin(inside)].copy().reset_index(drop=True)
c["katchi"] = c.cell_id.map(kshare).fillna(0.0) >= 0.25
ZONES = [z for z, g in c.groupby("zone") if g.katchi.sum() >= 3]       # same >= 3 rule as steps 13/18
note(f"V2 source {f.name}: katchi cells {int(c.katchi.sum())}, control cells {int((~c.katchi).sum())}; "
     f"zones used {ZONES}")


def v2_metrics(w):
    out = {"auc_pooled": auc_lower_is_positive(w[c.katchi], w[~c.katchi])["auc"]}
    aucs, ns = [], []
    for z in ZONES:
        g = c.zone == z
        a = auc_lower_is_positive(w[g & c.katchi], w[g & ~c.katchi])["auc"]
        out[f"auc_{z}"] = a
        out[f"n_katchi_{z}"] = int((g & c.katchi).sum())
        out[f"n_control_{z}"] = int((g & ~c.katchi).sum())
        aucs.append(a); ns.append(int((g & c.katchi).sum()))
    out["auc_within_zone"] = float(np.average(aucs, weights=ns))           # Eq. 3
    out["n_katchi"], out["n_control"] = int(c.katchi.sum()), int((~c.katchi).sum())
    return out


# ------------------------------------------------------------------ 4. Meta RWI (copied from step 18)
rwi = pd.read_csv(sorted(X.glob("*relative_wealth_index*.csv"))[0], usecols=["latitude", "longitude", "rwi"])
rwi = gpd.GeoDataFrame(rwi, geometry=gpd.points_from_xy(rwi.longitude, rwi.latitude), crs=4326).to_crs(CRS)
rwi = gpd.clip(rwi, gpd.read_file(P / "base.gpkg", layer="district").to_crs(CRS).buffer(2000)).reset_index(drop=True)
cells = grid.merge(pred, on="cell_id")
cells["geometry"] = cells.centroid
J = gpd.sjoin_nearest(cells, rwi[["rwi", "geometry"]], max_distance=1700, how="inner")


def rwi_metrics(arm):
    t = J.groupby("index_right").agg(wealth=(arm, "mean"), rwi=("rwi", "first"),
                                     urban=("zone", lambda s: (s == "urban_core").mean() >= 0.5))
    a, b = spearman_ci(t.wealth, t.rwi), spearman_ci(t.wealth[t.urban], t.rwi[t.urban])
    return {"rwi_rho_all": a["rho"], "rwi_n_all": a["n"], "rwi_rho_urban_core": b["rho"], "rwi_n_urban_core": b["n"]}


for arm in ARMS:
    t0 = time.time()
    rows[arm].update(v2_metrics(c[arm].to_numpy(float)))
    rows[arm].update(rwi_metrics(arm))
    timing[arm] += time.time() - t0
    rows[arm]["runtime_s"] = round(timing[arm], 1)
    r = rows[arm]
    note(f"ARM {arm}: V2 within-zone AUC {r['auc_within_zone']:.4f} | pooled {r['auc_pooled']:.4f} | "
         + " | ".join(f"{z} {r['auc_' + z]:.4f}" for z in ZONES)
         + f" || RWI all {r['rwi_rho_all']:.4f} (n {r['rwi_n_all']}) | urban core {r['rwi_rho_urban_core']:.4f} "
           f"(n {r['rwi_n_urban_core']}) || runtime {r['runtime_s']} s")

res = pd.DataFrame(rows.values())
res.to_csv(rpath("rerun_arms_ABC.csv"), index=False)

# ------------------------------------------------------------------ 5. consistency with the published numbers
B, C = rows["B"], rows["C"]
checks = [("Arm B DHS rho", B["dhs_rho"], 0.816), ("Arm C DHS rho", C["dhs_rho"], 0.831),
          ("Arm C urban rho", C["dhs_rho_urban"], 0.580), ("Arm B V2 within", B["auc_within_zone"], 0.712),
          ("Arm C V2 within", C["auc_within_zone"], 0.807), ("Arm C V2 pooled", C["auc_pooled"], 0.680)]
counts = [("clusters", B["n_clusters"], 346), ("urban clusters", B["n_urban_clusters"], 154),
          ("katchi cells", B["n_katchi"], 131), ("control cells", B["n_control"], 2191),
          ("RWI tiles", B["rwi_n_all"], 501), ("RWI urban-core tiles", B["rwi_n_urban_core"], 111)]
bad = [f"{k}: got {v:.4f}, paper {p:.3f}" for k, v, p in checks if round(v, 3) != p]
bad += [f"{k}: got {v}, paper {p}" for k, v, p in counts if v != p]
note("")
note("consistency with paper: " + ("OK (all six values and six counts reproduce)" if not bad else "MISMATCH"))
for b_ in bad:
    note("  " + b_)


def write_log():
    note(f"total runtime {time.time() - T_START:.0f} s")
    (rpath("rerun_log.txt")).write_text("\n".join(LOG) + "\n", encoding="utf-8")


if bad:
    note("STOPPED: published numbers not reproduced; bootstrap NOT run. Nothing was adjusted.")
    write_log()
    sys.exit(1)

# ------------------------------------------------------------------ 6. paired bootstrap, B vs C, within zone
def auc_fast(pos, neg):
    """P(katchi cell predicted poorer than control) + 0.5 ties; equals auc_lower_is_positive."""
    r = rankdata(np.r_[neg, pos])
    u_neg = r[:len(neg)].sum() - len(neg) * (len(neg) + 1) / 2
    return u_neg / (len(pos) * len(neg))


wB, wC = c["B"].to_numpy(float), c["C"].to_numpy(float)
idx = {z: (np.where((c.zone == z) & c.katchi)[0], np.where((c.zone == z) & ~c.katchi)[0]) for z in ZONES}
nk = np.array([len(idx[z][0]) for z in ZONES], float)
for z in ZONES:                                   # the fast AUC must match the published function
    p_, n_ = idx[z]
    assert abs(auc_fast(wC[p_], wC[n_]) - auc_lower_is_positive(wC[p_], wC[n_])["auc"]) < 1e-12
rng = np.random.default_rng(SEED)
reps = []
for b_ in range(N_BOOT):
    aB, aC = [], []
    for z in ZONES:
        p_, n_ = idx[z]
        ip, ineg = rng.choice(p_, len(p_), replace=True), rng.choice(n_, len(n_), replace=True)
        aB.append(auc_fast(wB[ip], wB[ineg])); aC.append(auc_fast(wC[ip], wC[ineg]))
    reps.append((b_ + 1, np.average(aB, weights=nk), np.average(aC, weights=nk)))
bt = pd.DataFrame(reps, columns=["replicate", "auc_within_B", "auc_within_C"])
bt["delta_C_minus_B"] = bt.auc_within_C - bt.auc_within_B
bt.to_csv(rpath("rerun_bootstrap_B_vs_C.csv"), index=False)

d_auc = C["auc_within_zone"] - B["auc_within_zone"]
d_rho = C["dhs_rho"] - B["dhs_rho"]
lo, hi = np.percentile(bt.delta_C_minus_B, [2.5, 97.5])
rule = (d_auc >= 0.05) and (d_rho >= -0.01)
summ = pd.DataFrame([{
    "auc_within_B": B["auc_within_zone"], "auc_within_C": C["auc_within_zone"], "delta_auc": d_auc,
    "delta_auc_ci_low": lo, "delta_auc_ci_high": hi, "share_reps_delta_ge_0.05": float((bt.delta_C_minus_B >= 0.05).mean()),
    "share_reps_delta_le_0": float((bt.delta_C_minus_B <= 0).mean()),
    "dhs_rho_B": B["dhs_rho"], "dhs_rho_C": C["dhs_rho"], "delta_dhs_rho": d_rho,
    "rule_auc_up_ge_0.05": d_auc >= 0.05, "rule_rho_down_le_0.01": d_rho >= -0.01, "rule_holds": rule,
    "n_boot": N_BOOT, "seed": SEED, "resampling": "katchi and control cells with replacement within zone; paired B/C"}])
summ.to_csv(rpath("rerun_bootstrap_B_vs_C_summary.csv"), index=False)
note("")
note(f"BOOTSTRAP B vs C ({N_BOOT} paired reps, seed {SEED}, within-zone resampling):")
note(f"  within-zone AUC change {d_auc:+.4f}, 95% CI [{lo:+.4f}, {hi:+.4f}]; "
     f"{(bt.delta_C_minus_B >= 0.05).mean():.1%} of reps >= +0.05; {(bt.delta_C_minus_B <= 0).mean():.1%} of reps <= 0")
note(f"  DHS rho change {d_rho:+.4f}")
note(f"  decision rule (AUC up >= 0.05 AND rho down <= 0.01): {'HOLDS' if rule else 'FAILS'}")
note("  note: cells within one settlement are spatially correlated, so this cell-level CI is likely too narrow.")
write_log()
