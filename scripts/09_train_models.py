"""09  Full model comparison (RQ1, RQ2) and the joint DHS + PSLM model.

Experiments (all with the same 5-fold spatial block CV on DHS clusters):
  A. models {ridge, rf, xgb} x feature sets {classic, embeddings, both}, pooled with an urban dummy
  B. urban-only models (trained and scored on urban clusters)
  C. joint ridge: DHS clusters + PSLM district rows (districts always in training, scored on clusters)
  D. sensitivity: add gazetteered (GAZ) clusters to training     (--include-gaz)
Baselines: VIIRS-only ridge; Meta RWI is compared in 13_validation.py.

Outputs
  Results/model_results.csv, Results/oof_predictions.csv
  Results/models/best_model.joblib + best_model.json (refit on all training clusters)

Run:  python scripts/09_train_models.py [--include-gaz]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib
import numpy as np
import pandas as pd

from lpvis.config import get_logger, load_config, rpath
from lpvis.cv import block_folds, cross_validate, metrics, spatial_blocks
from lpvis.features import feature_set
from lpvis.models import available_models, make_model

log = get_logger("09_train")
cfg = load_config()
P, O = cfg["paths"]["processed"], cfg["paths"]["outputs"]
M = cfg["model"]
seed = M["random_state"]
(O / "models").mkdir(exist_ok=True)

ap = argparse.ArgumentParser()
ap.add_argument("--include-gaz", action="store_true")
args = ap.parse_args()

df = pd.read_csv(P / "features_dhs.csv")
train_mask = df.keep | (args.include_gaz & (df.SOURCE == "GAZ"))
df = df[train_mask].dropna(subset=["wealth_mean"]).reset_index(drop=True)
y = df.wealth_mean.to_numpy(float)
folds = block_folds(spatial_blocks(df.LONGNUM, df.LATNUM, M["cv_block_km"]), 5, seed)
lah = df.in_lahore.to_numpy(bool)
models = available_models(M["models"])
log.info(f"{len(df)} clusters ({'with' if args.include_gaz else 'without'} GAZ); models {models}")


def design(cols, with_urban=True):
    X = df[cols].copy()
    X = X.fillna(X.median())
    if with_urban:
        X["urban"] = df.urban
    return X


rows, oofs = [], {}
for fs in M["feature_sets"] + ["viirs_only"]:
    cols = [c for c in feature_set(fs) if c in df]
    if not cols:
        continue
    for mn in (models if fs != "viirs_only" else ["ridge"]):
        X = design(cols).to_numpy(float)
        oof, m = cross_validate(lambda: make_model(mn, seed), X, y, folds)
        m_u = metrics(y[df.urban == 1], oof[df.urban == 1])
        m_l = metrics(y[lah], oof[lah]) if lah.sum() >= 5 else {"spearman": np.nan}
        rows.append({"experiment": "A_pooled", "feature_set": fs, "model": mn, **m,
                     "spearman_urban": m_u["spearman"], "spearman_lahore": m_l["spearman"]})
        oofs[f"A_{fs}_{mn}"] = oof
        log.info(f"A {fs:10s} {mn:5s} rho {m['spearman']:.3f} urban {m_u['spearman']:.3f} lahore {m_l['spearman']:.3f}")

# B. urban-only
u = df.urban.to_numpy() == 1
for fs in M["feature_sets"]:
    cols = [c for c in feature_set(fs) if c in df]
    for mn in models:
        X = design(cols, with_urban=False).to_numpy(float)[u]
        oof, m = cross_validate(lambda: make_model(mn, seed), X, y[u], folds[u])
        rows.append({"experiment": "B_urban_only", "feature_set": fs, "model": mn, **m, "spearman_urban": m["spearman"]})
        log.info(f"B {fs:10s} {mn:5s} urban-only rho {m['spearman']:.3f}")

# C. joint DHS + PSLM districts (ridge, linear disaggregation)
dist_path = P / "features_districts.csv"
if dist_path.exists():
    hh = pd.read_csv(P / "pslm_households.csv", usecols=["wealth_index", "weights"])
    mu = np.average(hh.wealth_index, weights=hh.weights)
    sd = np.sqrt(np.average((hh.wealth_index - mu) ** 2, weights=hh.weights))
    dd = pd.read_csv(dist_path)
    yd = ((dd.wealth_mean - mu) / sd).to_numpy(float)  # DHS factor scores are household z-scores too
    for fs in M["feature_sets"]:
        if any(c in df and c not in dd for c in feature_set(fs)):
            log.info(f"C {fs}: skipped, district features lack {[c for c in feature_set(fs) if c not in dd]}")
            continue
        cols = [c for c in feature_set(fs) if c in df and c in dd]
        Xc = df[cols].fillna(df[cols].median())
        Xc["urban"] = df.urban
        Xd = dd[cols].fillna(df[cols].median())
        Xd["urban"] = dd.urban_share
        oof = np.full(len(df), np.nan)
        for f in np.unique(folds):
            tr = folds != f
            Xtr = np.vstack([Xc.to_numpy(float)[tr], Xd.to_numpy(float)])
            ytr = np.r_[y[tr], yd]
            w = np.r_[np.ones(tr.sum()), np.full(len(dd), M["pslm_district_weight"])]
            mdl = make_model("ridge", seed)
            mdl.fit(Xtr, ytr, ridgecv__sample_weight=w)
            oof[~tr] = mdl.predict(Xc.to_numpy(float)[~tr])
        m = metrics(y, oof)
        m_l = metrics(y[lah], oof[lah]) if lah.sum() >= 5 else {"spearman": np.nan}
        rows.append({"experiment": "C_joint_pslm", "feature_set": fs, "model": "ridge", **m,
                     "spearman_urban": metrics(y[u], oof[u])["spearman"], "spearman_lahore": m_l["spearman"]})
        oofs[f"C_{fs}_ridge"] = oof
        log.info(f"C {fs:10s} joint ridge rho {m['spearman']:.3f}")
else:
    log.info("no features_districts.csv yet: skipping the joint PSLM model")

res = pd.DataFrame(rows)
suffix = "_with_gaz" if args.include_gaz else ""
res.to_csv(rpath(f"model_results{suffix}.csv"), index=False)
pd.DataFrame({"DHSCLUST": df.DHSCLUST, "y": y, **oofs}).to_csv(rpath(f"oof_predictions{suffix}.csv"), index=False)

# refit the best pooled model on all clusters
best = res[res.experiment.isin(["A_pooled", "C_joint_pslm"])].sort_values("spearman", ascending=False).iloc[0]
fin = M.get("final")
if fin:   # pre-registered choice (config.yaml model.final) instead of "highest CV wins"
    pick = res[(res.experiment == fin["experiment"]) & (res.feature_set == fin["feature_set"]) & (res.model == fin["model"])]
    if len(pick):
        best = pick.iloc[0]
        log.info(f"final model fixed by config: {fin}")
    else:
        log.warning(f"config model.final {fin} not found in results; using the highest CV Spearman")
cols = [c for c in feature_set(best.feature_set) if c in df]
X = design(cols)
final = make_model(best.model, seed)
if best.experiment == "C_joint_pslm":
    cols = [c for c in cols if c in dd]
    X = design(cols)
    Xd = dd[cols].fillna(df[cols].median())
    Xd["urban"] = dd.urban_share
    w = np.r_[np.ones(len(X)), np.full(len(dd), M["pslm_district_weight"])]
    final.fit(np.vstack([X.to_numpy(float), Xd.to_numpy(float)]), np.r_[y, yd], ridgecv__sample_weight=w)
else:
    final.fit(X.to_numpy(float), y)
meta = {"experiment": best.experiment, "feature_set": best.feature_set, "model": best.model,
        "features": list(X.columns), "fill_values": X.median().to_dict(), "cv_spearman": float(best.spearman),
        "n_train": int(len(df)), "include_gaz": bool(args.include_gaz)}
if not args.include_gaz:
    joblib.dump(final, O / "models" / "best_model.joblib")
    (O / "models" / "best_model.json").write_text(json.dumps(meta, indent=2))
log.info(f"best: {best.experiment} {best.feature_set} {best.model} rho {best.spearman:.3f}")
