"""Metrics for the validation legs (V1, V2, V3, V4)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr


def spearman_ci(x, y, n_boot: int = 2000, seed: int = 42) -> dict:
    """Spearman rho with a bootstrap 95% interval."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    rho = spearmanr(x, y).statistic
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(x), len(x))
        boots.append(spearmanr(x[i], y[i]).statistic)
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return {"rho": float(rho), "ci_low": float(lo), "ci_high": float(hi), "n": int(len(x))}


def auc_lower_is_positive(scores_pos, scores_neg) -> dict:
    """AUC that a positive (e.g. katchi abadi cell) scores LOWER wealth than a negative cell."""
    pos = np.asarray(scores_pos, float)
    neg = np.asarray(scores_neg, float)
    u = mannwhitneyu(neg, pos, alternative="two-sided").statistic
    return {"auc": float(u / (len(pos) * len(neg))), "n_pos": int(len(pos)), "n_neg": int(len(neg))}


def weighted_kappa(a, b, n_classes: int = 5, weights: str = "quadratic") -> float:
    """Cohen's weighted kappa (Cohen 1968) for ordinal labels 1..n_classes."""
    a = np.asarray(a, int) - 1
    b = np.asarray(b, int) - 1
    O = np.zeros((n_classes, n_classes))
    for i, j in zip(a, b):
        O[i, j] += 1
    idx = np.arange(n_classes)
    W = (idx[:, None] - idx[None, :]) ** 2 if weights == "quadratic" else np.abs(idx[:, None] - idx[None, :])
    W = W / W.max()
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return float(1 - (W * O).sum() / (W * E).sum())


def bottom_quintile_share(scores_subset, scores_all) -> float:
    cut = np.nanquantile(np.asarray(scores_all, float), 0.2)
    return float(np.mean(np.asarray(scores_subset, float) <= cut))


def agreement_matrix(results: dict, targets: dict) -> pd.DataFrame:
    """One row per validation leg with its value, target and pass flag."""
    rows = []
    for leg, (metric, value, target_key, direction) in results.items():
        target = targets.get(target_key)
        if value is None or target is None:
            passed = None
        else:
            passed = value >= target if direction == ">=" else value <= target
        rows.append({"leg": leg, "metric": metric, "value": value, "target": target, "pass": passed})
    return pd.DataFrame(rows)
