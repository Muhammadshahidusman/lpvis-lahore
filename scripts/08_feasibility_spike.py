"""08  Feasibility spike (gate G2): does a simple ridge model predict DHS wealth at all?

Ridge regression on DHS clusters (GPS-located only), 5-fold spatial block CV (25 km blocks),
four feature sets. Gate G2 passes if the best set reaches Spearman >= 0.40.

Output: Results/spike_results.md
Run:    python scripts/08_feasibility_spike.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from lpvis.config import get_logger, load_config, rpath
from lpvis.cv import block_folds, cross_validate, metrics, spatial_blocks
from lpvis.features import feature_set
from lpvis.models import make_model

GATE = 0.40
log = get_logger("08_spike")
cfg = load_config()
P, O = cfg["paths"]["processed"], cfg["paths"]["outputs"]
seed = cfg["model"]["random_state"]

df = pd.read_csv(P / "features_dhs.csv")
df = df[df.keep].dropna(subset=["wealth_mean"]).reset_index(drop=True)
blocks = spatial_blocks(df.LONGNUM, df.LATNUM, cfg["model"]["cv_block_km"])
folds = block_folds(blocks, 5, seed)
log.info(f"{len(df)} clusters, {len(set(blocks))} spatial blocks")

rows = []
for fs in ["viirs_only", "classic", "embeddings", "both"]:
    cols = [c for c in feature_set(fs) if c in df]
    if not cols:
        continue
    X = df[cols].fillna(df[cols].median()).to_numpy(float)
    oof, m = cross_validate(lambda: make_model("ridge", seed), X, df.wealth_mean.to_numpy(float), folds)
    lah = df.in_lahore.to_numpy(bool)
    m_l = metrics(df.wealth_mean[lah], oof[lah]) if lah.sum() >= 5 else {"spearman": float("nan")}
    rows.append({"feature_set": fs, "n_features": len(cols), **m, "spearman_lahore": m_l["spearman"]})
    log.info(f"{fs:11s} spearman {m['spearman']:.3f}  r2 {m['r2']:.3f}  Lahore(n={int(lah.sum())}) {m_l['spearman']:.3f}")

res = pd.DataFrame(rows)
best = res.sort_values("spearman", ascending=False).iloc[0]
passed = best.spearman >= GATE
txt = [
    "# Feasibility spike (gate G2)", "",
    f"Clusters: {len(df)} GPS-located DHS 2017-18 clusters; 5-fold spatial block CV "
    f"({cfg['model']['cv_block_km']} km blocks). Model: ridge.", "",
    "```", res.round(3).to_string(index=False), "```", "",
    f"**Best: {best.feature_set}, Spearman {best.spearman:.3f}. Gate G2 (>= {GATE}): "
    f"{'PASS' if passed else 'FAIL'}.**", "",
    "Lahore Spearman uses only the Lahore clusters' out-of-fold predictions (n is tiny; read it as a sign, not a result).",
]
(rpath("spike_results.md")).write_text("\n".join(txt), encoding="utf-8")
log.info(f"gate G2 {'PASS' if passed else 'FAIL'}; wrote Results/spike_results.md")
