"""10  Prediction intervals: quantile regression forest + split-conformal calibration.

Out-of-fold 10th and 90th percentile predictions (spatial CV) give the calibration set; the conformal
adjustment makes held-out coverage of the 80% interval match 80%.

Outputs
  Results/models/qrf.joblib, Results/models/qrf.json (features, adjustment, coverage)
  Results/uncertainty_report.md

Run:  python scripts/10_uncertainty.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib
import numpy as np
import pandas as pd

from lpvis.config import get_logger, load_config, rpath
from lpvis.cv import block_folds, spatial_blocks
from lpvis.uncertainty import apply_conformal, conformal_scale, coverage, quantile_forest

log = get_logger("10_unc")
cfg = load_config()
P, O = cfg["paths"]["processed"], cfg["paths"]["outputs"]
M = cfg["model"]
level = M["interval_level"]
qlo, qhi = (1 - level) / 2, 1 - (1 - level) / 2

meta = json.loads((O / "models" / "best_model.json").read_text())
df = pd.read_csv(P / "features_dhs.csv")
df = df[df.keep].dropna(subset=["wealth_mean"]).reset_index(drop=True)
X = df.reindex(columns=meta["features"])
X["urban"] = df.urban
X = X.fillna(meta["fill_values"]).to_numpy(float)
y = df.wealth_mean.to_numpy(float)
folds = block_folds(spatial_blocks(df.LONGNUM, df.LATNUM, M["cv_block_km"]), 5, M["random_state"])

lo, mid, hi = (np.full(len(y), np.nan) for _ in range(3))
for f in np.unique(folds):
    tr = folds != f
    q = quantile_forest(M["random_state"]).fit(X[tr], y[tr])
    pr = q.predict(X[~tr], quantiles=[qlo, 0.5, qhi])
    lo[~tr], mid[~tr], hi[~tr] = pr[:, 0], pr[:, 1], pr[:, 2]

raw_cov = coverage(y, lo, hi)
adj = conformal_scale(y, lo, hi, level)
lo2, hi2 = apply_conformal(lo, hi, adj)
cal_cov = coverage(y, lo2, hi2)
log.info(f"QRF-centred {level:.0%} interval coverage: raw {raw_cov:.3f} -> conformal {cal_cov:.3f} (adj {adj:+.3f})")

# Point-centred intervals. The map's point estimate comes from the best model (a ridge), the interval from
# the QRF. A forest cannot predict beyond its training targets while a ridge extrapolates, so in the richest
# cells the estimate fell outside its own interval. Fix: keep the QRF's local spread (lower and upper
# half-widths) but centre it on the best model's out-of-fold prediction, and scale it with normalised split
# conformal: score = max((p - y) / a, (y - p) / b); k = conformal quantile of the scores.
oof = pd.read_csv(rpath("oof_predictions.csv"))
col = f"{meta['experiment'][0]}_{meta['feature_set']}_{meta['model']}"
p_oof = df[["DHSCLUST"]].merge(oof[["DHSCLUST", col]], on="DHSCLUST", how="left")[col].to_numpy(float)
EPS = 0.05
a, b = np.maximum(mid - lo, EPS), np.maximum(hi - mid, EPS)


def k_for(idx):
    sc = np.maximum((p_oof[idx] - y[idx]) / a[idx], (y[idx] - p_oof[idx]) / b[idx])
    n = len(sc)
    return float(np.quantile(sc, min(1.0, np.ceil((n + 1) * level) / n), method="higher"))


k = k_for(np.arange(len(y)))
plo, phi = p_oof - k * a, p_oof + k * b
pc_cov = coverage(y, plo, phi)
# honest check: calibrate k on 4 folds, test on the held-out fold
hold = np.zeros(len(y), bool)
for f in np.unique(folds):
    te = folds == f
    kf = k_for(np.where(~te)[0])
    hold[te] = (y[te] >= p_oof[te] - kf * a[te]) & (y[te] <= p_oof[te] + kf * b[te])
cf_cov = float(hold.mean())
log.info(f"point-centred: k {k:.3f}; coverage {pc_cov:.3f}; cross-fitted coverage {cf_cov:.3f}; "
         f"median width {np.median(phi - plo):.3f} (QRF-centred {np.median(hi2 - lo2):.3f})")
zone_cov = {("urban" if u else "rural"): coverage(y[df.urban == u], plo[df.urban == u], phi[df.urban == u])
            for u in (0, 1)}
log.info(f"cross-zone coverage: {zone_cov}")

final = quantile_forest(M["random_state"]).fit(X, y)
joblib.dump(final, O / "models" / "qrf.joblib")
info = {"features": meta["features"], "fill_values": meta["fill_values"], "level": level,
        "quantiles": [qlo, 0.5, qhi], "conformal_adjustment": adj, "coverage_raw": raw_cov,
        "coverage_calibrated": cal_cov, "median_width_qrf": float(np.median(hi2 - lo2)),
        "centering": "point", "scale_k": k, "half_width_eps": EPS, "coverage_point_centred": pc_cov,
        "coverage_cross_fitted": cf_cov, "coverage_by_zone": zone_cov, "median_width": float(np.median(phi - plo))}
(O / "models" / "qrf.json").write_text(json.dumps(info, indent=2))
ok = cfg["targets"]["coverage_low"] <= cf_cov <= cfg["targets"]["coverage_high"]
(rpath("uncertainty_report.md")).write_text(
    f"# Uncertainty\n\n{level:.0%} prediction intervals, calibrated on spatial-block out-of-fold predictions "
    f"({len(y)} DHS clusters).\n\n"
    f"## Method used for the maps: point-centred normalised conformal\n\n"
    f"Local spread from a quantile regression forest (10th to 90th percentile), centred on the best model's "
    f"prediction ({meta['experiment']}, {meta['feature_set']}, {meta['model']}) and scaled by k = {k:.3f}.\n\n"
    f"- Coverage (calibration set): {pc_cov:.3f}\n- Cross-fitted coverage (k from 4 folds, tested on the 5th): "
    f"{cf_cov:.3f} ({'within' if ok else 'OUTSIDE'} the 75-85% target)\n"
    f"- Coverage by zone: rural {zone_cov['rural']:.3f}, urban {zone_cov['urban']:.3f}\n"
    f"- Median width: {np.median(phi - plo):.3f}\n\n"
    f"## Previous method (QRF-centred, for comparison)\n\n"
    f"- Raw coverage {raw_cov:.3f}; conformal adjustment {adj:+.3f}; calibrated coverage {cal_cov:.3f}; "
    f"median width {np.median(hi2 - lo2):.3f}\n"
    f"- Problem: the QRF interval is centred on the forest's median, not on the mapped estimate, so the "
    f"ridge estimate could fall outside it in the richest cells.\n",
    encoding="utf-8")
