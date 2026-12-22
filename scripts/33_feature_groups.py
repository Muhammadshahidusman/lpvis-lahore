"""33  RQ1: how much information on household wealth each feature group carries, and the scale check.

Part A. Ridge models (same design as step 09: median fill, urban dummy, RidgeCV, 5 folds of 25 km blocks, seed from
config.yaml) on every combination of the three feature groups, plus leave-one-group-out from the full 78-predictor
model. These are comparison models only: the map model in config.yaml is not touched and nothing is saved to models/.
Part B. Scale check promised in the synopsis: Spearman between native 500 m predictions and predictions from features
smoothed to 2 km (the DHS buffer scale), per year, over all district cells and over inhabited cells.

Outputs  Results/models/rq1_feature_groups.csv, rq1_scale_check.csv, rq1_log.txt
Run:     python scripts/33_feature_groups.py          (bat_Files/run_33.bat)
"""
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from lpvis.config import get_logger, load_config, rpath
from lpvis.cv import block_folds, cross_validate, metrics, spatial_blocks
from lpvis.features import CLASSIC_COLS, EMB_COLS, MORPH_COLS
from lpvis.models import make_model

log = get_logger("33_rq1")
cfg = load_config()
P, M = cfg["paths"]["processed"], cfg["model"]
SEED, NB = M["random_state"], 2000
LOG = []


def note(s):
    log.info(s)
    LOG.append(s)


note(f"33_feature_groups started {datetime.now():%Y-%m-%d %H:%M:%S}; seed {SEED}; bootstrap {NB}")

# ------------------------------------------------------------------ A. feature groups
df = pd.read_csv(P / "features_dhs.csv")
df = df[df.keep].dropna(subset=["wealth_mean"]).reset_index(drop=True)
y = df.wealth_mean.to_numpy(float)
folds = block_folds(spatial_blocks(df.LONGNUM, df.LATNUM, M["cv_block_km"]), 5, SEED)
urb = df.urban.to_numpy() == 1
note(f"clusters {len(df)}; urban {int(urb.sum())}; fold sizes {np.bincount(folds).tolist()}")

LIGHTS = ["viirs_log"]
GROUPS = {   # name: (columns, description)
    "urban dummy only": ([], "baseline"),
    "night lights only": (LIGHTS, "single group"),
    "classic indices (7)": (CLASSIC_COLS, "single group"),
    "footprint shape (6)": (MORPH_COLS, "single group"),
    "satellite embeddings (64)": (EMB_COLS, "single group"),
    "classic + footprints (13)": (CLASSIC_COLS + MORPH_COLS, "pair"),
    "embeddings + footprints (70)": (EMB_COLS + MORPH_COLS, "pair"),
    "classic + embeddings (71)": (CLASSIC_COLS + EMB_COLS, "pair"),
    "all three groups (77): map model": (CLASSIC_COLS + EMB_COLS + MORPH_COLS, "full"),
}
rng = np.random.default_rng(SEED)
boot_idx = [rng.integers(0, len(y), len(y)) for _ in range(NB)]


def run(cols):
    X = df[cols].copy() if cols else pd.DataFrame(index=df.index)
    X = X.fillna(X.median())
    X["urban"] = df.urban
    oof, m = cross_validate(lambda: make_model("ridge", SEED), X.to_numpy(float), y, folds)
    return oof, m


rows, OOF = [], {}
for name, (cols, kind) in GROUPS.items():
    cols = [c for c in cols if c in df]
    oof, m = run(cols)
    OOF[name] = oof
    bs = [spearmanr(y[i], oof[i]).statistic for i in boot_idx]
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    mu = metrics(y[urb], oof[urb])
    rows.append({"model": name, "kind": kind, "n_predictors": len(cols) + 1, "spearman": m["spearman"],
                 "ci_low": lo, "ci_high": hi, "r2": m["r2"], "bottom_quintile_recall": m["bottom_quintile_recall"],
                 "spearman_urban": mu["spearman"], "n_clusters": m["n"]})
    note(f"A {name:<34s} k {len(cols) + 1:>3}  rho {m['spearman']:.3f} [{lo:.3f}, {hi:.3f}]  R2 {m['r2']:.3f}  "
         f"urban {mu['spearman']:.3f}")

full = "all three groups (77): map model"
rho_full = [r for r in rows if r["model"] == full][0]["spearman"]
for drop, cols in [("without classic indices", EMB_COLS + MORPH_COLS), ("without embeddings", CLASSIC_COLS + MORPH_COLS),
                   ("without footprint shape", CLASSIC_COLS + EMB_COLS)]:
    name = f"full {drop}"
    oof, m = run(cols)
    d = [spearmanr(y[i], OOF[full][i]).statistic - spearmanr(y[i], oof[i]).statistic for i in boot_idx]
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    mu = metrics(y[urb], oof[urb])
    rows.append({"model": name, "kind": "leave one group out", "n_predictors": len(cols) + 1, "spearman": m["spearman"],
                 "r2": m["r2"], "bottom_quintile_recall": m["bottom_quintile_recall"], "spearman_urban": mu["spearman"],
                 "n_clusters": m["n"], "drop_from_full": rho_full - m["spearman"], "drop_ci_low": lo, "drop_ci_high": hi})
    note(f"B {name:<34s} rho {m['spearman']:.3f}; full minus this {rho_full - m['spearman']:+.3f} "
         f"(paired bootstrap {lo:+.3f} to {hi:+.3f})")
res = pd.DataFrame(rows)
res.to_csv(rpath("rq1_feature_groups.csv"), index=False)

ref = res.set_index("model").spearman
note(f"check against step 09: night lights {ref['night lights only']:.3f} (0.761), classic {ref['classic indices (7)']:.3f} "
     f"(0.765), embeddings {ref['satellite embeddings (64)']:.3f} (0.809), classic+embeddings "
     f"{ref['classic + embeddings (71)']:.3f} (0.816), full {ref[full]:.3f} (0.831)")

# ------------------------------------------------------------------ B. scale check (native vs 2 km smoothed)
w = P / "wealth_500m.csv"
fin = sorted(P.glob("lpvis_final_cells_*.csv"))
if w.exists():
    pred = pd.read_csv(w, usecols=["cell_id", "year", "wealth_native", "wealth_smoothed", "frac_in_district"])
    pred = pred[pred.frac_in_district >= 0.5]
    inh = set(pd.read_csv(fin[-1]).query("inhabited == True or inhabited == 1").cell_id) if fin else set()
    srows = []
    for yr, g in pred.groupby("year"):
        r_all = spearmanr(g.wealth_native, g.wealth_smoothed).statistic
        gi = g[g.cell_id.isin(inh)]
        r_inh = spearmanr(gi.wealth_native, gi.wealth_smoothed).statistic if len(gi) > 10 else np.nan
        srows.append({"year": yr, "cells": len(g), "spearman_all_cells": r_all, "inhabited_cells": len(gi),
                      "spearman_inhabited": r_inh})
    sc = pd.DataFrame(srows)
    sc.to_csv(rpath("rq1_scale_check.csv"), index=False)
    note("C scale check, native 500 m vs features smoothed to 2 km (Spearman):\n" + sc.round(3).to_string(index=False))
else:
    note("C scale check skipped: wealth_500m.csv not found")

rpath("rq1_log.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
note("done")
