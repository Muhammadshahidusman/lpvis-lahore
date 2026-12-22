"""30  Checks requested in review (no model retuning; arms B and C exactly as step 25).

  (a) Paired 2 km block bootstrap of the B -> C change in V2 AUC (within zone and pooled), 2000 reps, seed 42.
  (b) Built-up share baseline in both directions (denser = richer, as reported, and flipped), with 2 km block CIs.
  (c) Arm C refitted without NDVI, NDBI, MNDWI: full column list, DHS CV rho to 4 decimals, and Jaccard of the
      priority lists for the all-cell L1 overlay and for the paper's inhabited L2 overlay.

Outputs  Results/review_checks.csv, Results/review_checks_log.txt
Run:     python scripts/30_review_checks.py      (bat_Files/run_30.bat)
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
from lpvis.models import make_model

log = get_logger("30_review")
cfg = load_config()
P, E, X, O = (cfg["paths"][k] for k in ["processed", "gee_exports", "external", "outputs"])
M, CRS = cfg["model"], cfg["project"]["crs_analysis"]
SEED, NB = M["random_state"], 2000
MORPH = ["bm_count_ha", "bm_area_median_log", "bm_small_share", "bm_large_share", "bm_area_cv", "bm_cover"]
IDX = ["ndvi", "ndbi", "mndwi"]
LOG, ROWS = [], []
T0 = time.time()


def note(s=""):
    log.info(s)
    LOG.append(s)


def row(check, **kw):
    ROWS.append({"check": check, **kw})


def read_morph(name, idc):
    files = sorted(f for f in E.glob(f"{name}*.csv") if "(" not in f.name)
    m = pd.concat([pd.read_csv(f) for f in files], ignore_index=True).drop_duplicates(subset=idc)
    m["bm_area_median_log"] = np.log(pd.to_numeric(m.bm_area_median, errors="coerce"))
    return m[[idc] + MORPH]


def add_morph(d, name, idc):
    return d if all(c in d for c in MORPH) else d.merge(read_morph(name, idc), on=idc, how="left")


def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    r = rankdata(np.r_[neg, pos])
    return (r[:len(neg)].sum() - len(neg) * (len(neg) + 1) / 2) / (len(pos) * len(neg))


note(f"30_review_checks started {datetime.now():%Y-%m-%d %H:%M:%S}; seed {SEED}; bootstrap {NB}")

# ------------------------------------------------------------------ arms (identical to step 25)
df = pd.read_csv(P / "features_dhs.csv")
df = df[df.keep].dropna(subset=["wealth_mean"]).reset_index(drop=True)
df = add_morph(df, "dhs_bmorph", "DHSCLUST")
y = df.wealth_mean.to_numpy(float)
folds = block_folds(spatial_blocks(df.LONGNUM, df.LATNUM, M["cv_block_km"]), 5, SEED)
base = [c for c in feature_set("both") if c in df]
ARMS = {"B": (base, True), "C": (base + MORPH, True), "C_noidx": ([c for c in base if c not in IDX] + MORPH, True)}
fits = {}
for arm, (cols, urb) in ARMS.items():
    Xd = df[cols].copy(); fill = Xd.median(); Xd = Xd.fillna(fill)
    if urb:
        Xd["urban"] = df.urban
    Xa = Xd.to_numpy(float)
    oof = np.full(len(y), np.nan)
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        oof[te] = make_model("ridge", SEED).fit(Xa[tr], y[tr]).predict(Xa[te])
    full = make_model("ridge", SEED).fit(Xa, y)
    fits[arm] = (full, list(Xd.columns), fill)
    rho = metrics(y, oof)["spearman"]
    note(f"ARM {arm}: {Xd.shape[1]} predictors; DHS CV rho {rho:.4f}; alpha {full[-1].alpha_:.4g}")
    row(f"arm {arm} DHS CV rho", value=rho, n=len(y), detail=f"{Xd.shape[1]} predictors")
    if arm == "C_noidx":
        note(f"  C_noidx columns ({len(Xd.columns)}): {', '.join(Xd.columns)}")
        note(f"  removed from arm C: {', '.join(c for c in fits['C'][1] if c not in Xd.columns)}")

feat = pd.read_csv(P / "features_grid.csv")
feat = add_morph(feat[feat.year == 2024].copy(), "grid_bmorph", "cell_id")
feat["urban"] = (feat.zone != "rural").astype(int)
pred = feat[["cell_id", "zone"]].copy()
for arm, (model, cols, fill) in fits.items():
    pred[arm] = model.predict(feat.reindex(columns=cols).fillna(fill).to_numpy(float))
note(f"grid cells predicted for 2024: {len(pred):,}")

# ------------------------------------------------------------------ V2 cell set (identical to steps 13/25/29)
grid = gpd.read_file(P / "grid.gpkg", layer="grid").to_crs(CRS)
ka = gpd.read_file(X / "katchi_abadis_slumi_lahore.geojson").to_crs(CRS)
ka = ka[ka.geometry.notna() & ~ka.geometry.is_empty].copy(); ka["geometry"] = ka.geometry.make_valid()
ov = gpd.overlay(grid[["cell_id", "geometry"]], ka[["geometry"]].dissolve(), how="intersection", keep_geom_type=True)
kshare = (ov.set_index("cell_id").area / grid.set_index("cell_id").area.reindex(ov.cell_id).values).groupby(level=0).sum()
inside = set(grid[grid.intersects(ka.union_all().convex_hull.buffer(1000))].cell_id)
c = pred[pred.cell_id.isin(inside)].merge(grid[["cell_id", "built_share"]], on="cell_id").reset_index(drop=True)
c["k"] = c.cell_id.map(kshare).fillna(0.0) >= 0.25
cent = grid.set_index("cell_id").centroid.reindex(c.cell_id)
c["blk"] = [f"{int(p.x // 2000)}_{int(p.y // 2000)}" for p in cent]
note(f"V2 set: katchi {int(c.k.sum())}, controls {int((~c.k).sum())}, 2 km blocks {c.blk.nunique()}")
if int(c.k.sum()) != 131 or int((~c.k).sum()) != 2191:
    note("STOPPED: V2 set does not reproduce 131 / 2191")
    (rpath("review_checks_log.txt")).write_text("\n".join(LOG) + "\n", encoding="utf-8"); sys.exit(1)
ZONES = ["urban_core", "peri_urban", "rural"]


def v2(d, s):
    s = d[s].to_numpy(float); k = d.k.to_numpy(bool); z = d.zone.to_numpy()
    a_, n_ = [], []
    for zz in ZONES:
        m = z == zz
        if (m & k).sum() >= 1 and (m & ~k).sum() >= 1:
            a_.append(auc(s[m & k], s[m & ~k])); n_.append((m & k).sum())
    return (float(np.average(a_, weights=n_)) if a_ else np.nan), auc(s[k], s[~k])


c["built_dense_richer"] = c.built_share            # direction as reported: denser = richer (katchi poorer if less built)
c["built_dense_poorer"] = -c.built_share           # flipped: denser = poorer
rows_of = {b: np.where(c.blk.to_numpy() == b)[0] for b in c.blk.unique()}
ub = np.array(list(rows_of))
rng = np.random.default_rng(SEED)
picks = [np.concatenate([rows_of[b] for b in rng.choice(ub, len(ub), replace=True)]) for _ in range(NB)]

# (a) paired 2 km block bootstrap of the B -> C gain
pB, pC = v2(c, "B"), v2(c, "C")
dW, dP = pC[0] - pB[0], pC[1] - pB[1]
bw, bp = [], []
for i in picks:
    d = c.iloc[i]
    b_, c_ = v2(d, "B"), v2(d, "C")
    bw.append(c_[0] - b_[0]); bp.append(c_[1] - b_[1])
bw, bp = np.array(bw), np.array(bp)
lw, hw = np.nanpercentile(bw, [2.5, 97.5]); lp, hp = np.nanpercentile(bp, [2.5, 97.5])
note(f"(a) B -> C within-zone AUC {pB[0]:.4f} -> {pC[0]:.4f}, gain {dW:+.4f}, 2 km block 95% CI [{lw:+.4f}, {hw:+.4f}]; "
     f"share of reps >= 0.05: {(bw >= 0.05).mean():.1%}; <= 0: {(bw <= 0).mean():.1%}")
note(f"(a) B -> C pooled AUC {pB[1]:.4f} -> {pC[1]:.4f}, gain {dP:+.4f}, 2 km block 95% CI [{lp:+.4f}, {hp:+.4f}]")
row("V2 gain B->C within zone, paired 2 km block bootstrap", value=dW, ci_low=lw, ci_high=hw,
    share_ge_0_05=float((bw >= 0.05).mean()), share_le_0=float((bw <= 0).mean()), n=NB)
row("V2 gain B->C pooled, paired 2 km block bootstrap", value=dP, ci_low=lp, ci_high=hp, n=NB)

# (b) built-up share in both directions
for col, lab in [("built_dense_richer", "built-up share, denser = richer (as reported)"),
                 ("built_dense_poorer", "built-up share, flipped: denser = poorer")]:
    pt = v2(c, col)
    bs = np.array([v2(c.iloc[i], col) for i in picks])
    zz = {z: auc(c.loc[(c.zone == z) & c.k, col], c.loc[(c.zone == z) & ~c.k, col]) for z in ZONES}
    lo_w, hi_w = np.nanpercentile(bs[:, 0], [2.5, 97.5]); lo_p, hi_p = np.nanpercentile(bs[:, 1], [2.5, 97.5])
    note(f"(b) {lab}: within {pt[0]:.4f} [{lo_w:.3f}, {hi_w:.3f}], pooled {pt[1]:.4f} [{lo_p:.3f}, {hi_p:.3f}]; "
         + ", ".join(f"{z} {v:.3f}" for z, v in zz.items()))
    row(f"V2 {lab}, within zone", value=pt[0], ci_low=lo_w, ci_high=hi_w)
    row(f"V2 {lab}, pooled", value=pt[1], ci_low=lo_p, ci_high=hi_p)
    for z, v in zz.items():
        row(f"V2 {lab}, {z}", value=v)
note("(b) direction rule: AUC = P(katchi score < control score); a score is used with higher = richer.")

# (c) priority overlap, C vs C_noidx
ph = pd.DataFrame(gpd.read_file(P / "poverty_heat.gpkg", layer="poverty_heat_2024").drop(columns="geometry"))
L = ph[["cell_id", "lst_summer_c"]].merge(pred[["cell_id", "C", "C_noidx"]], on="cell_id")
note(f"(c) max |C - mapped wealth_native| on the 7178 cells: "
     f"{np.abs(L.C.to_numpy() - ph.set_index('cell_id').wealth_native.reindex(L.cell_id).to_numpy()).max():.2e}")


def terc(d, w, h):
    return set(d.cell_id[(d[w] <= d[w].quantile(1 / 3)) & (d[h] > d[h].quantile(2 / 3))])


ha = pd.read_csv(rpath("heat_audit.csv"))
ha["L2"] = np.where(ha.l2_valid_share >= 0.30, ha.l2, np.nan)
I = ha[ha.inhabited & ha.L2.notna()][["cell_id", "L2"]].merge(pred[["cell_id", "C", "C_noidx"]], on="cell_id")
for nm, d, h in [("all cells, daytime LST (L1)", L.dropna(subset=["lst_summer_c"]), "lst_summer_c"),
                 ("inhabited cells, cropland-masked LST (L2, paper)", I, "L2")]:
    a_, b_ = terc(d, "C", h), terc(d, "C_noidx", h)
    j = len(a_ & b_) / len(a_ | b_)
    r_ = d[["C", "C_noidx"]].corr("spearman").iloc[0, 1]
    note(f"(c) {nm}: priority C {len(a_)}, C_noidx {len(b_)}, shared {len(a_ & b_)}, Jaccard {j:.3f}; "
         f"cell-level Spearman C vs C_noidx {r_:.4f}")
    row(f"no-index refit, {nm}", value=j, n=len(a_), detail=f"noidx {len(b_)}, shared {len(a_ & b_)}, rho {r_:.4f}")

pd.DataFrame(ROWS).to_csv(rpath("review_checks.csv"), index=False)
note(f"total runtime {time.time() - T0:.0f} s")
(rpath("review_checks_log.txt")).write_text("\n".join(LOG) + "\n", encoding="utf-8")
