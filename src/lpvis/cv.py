"""Spatial cross-validation and metrics.

Spatial blocks keep nearby observations out of each other's test folds (Roberts et al. 2017).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def spatial_blocks(lon: np.ndarray, lat: np.ndarray, block_km: float = 25.0) -> np.ndarray:
    """Assign each point to a square block of roughly `block_km` on a side.

    Uses an equirectangular projection centred on the data, adequate for blocking (not for areas).
    """
    lon = np.asarray(lon, float)
    lat = np.asarray(lat, float)
    lat0 = np.deg2rad(np.nanmean(lat))
    x = np.deg2rad(lon) * 6371.0 * np.cos(lat0)
    y = np.deg2rad(lat) * 6371.0
    bx = np.floor((x - np.nanmin(x)) / block_km).astype(int)
    by = np.floor((y - np.nanmin(y)) / block_km).astype(int)
    return bx * 100000 + by


def block_folds(blocks: np.ndarray, n_folds: int = 5, seed: int = 42) -> np.ndarray:
    """Randomly assign whole blocks to folds. Returns a fold id per observation."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(blocks)
    fold_of_block = dict(zip(uniq, rng.permutation(len(uniq)) % n_folds))
    return np.array([fold_of_block[b] for b in blocks])


def metrics(y_true, y_pred, bottom_q: float = 0.2) -> dict:
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    rho = spearmanr(y_true, y_pred).statistic
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    k = max(1, int(round(bottom_q * len(y_true))))
    true_bottom = set(np.argsort(y_true)[:k])
    pred_bottom = set(np.argsort(y_pred)[:k])
    recall = len(true_bottom & pred_bottom) / k
    return {"spearman": float(rho), "r2": float(r2), "bottom_quintile_recall": float(recall), "n": int(len(y_true))}


def cross_validate(make_model, X: np.ndarray, y: np.ndarray, folds: np.ndarray,
                   sample_weight: np.ndarray | None = None, eval_mask: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """Out-of-fold predictions and pooled metrics.

    `eval_mask` limits scoring to some rows (e.g. DHS clusters only when district rows are also trained on).
    """
    oof = np.full(len(y), np.nan)
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        model = make_model()
        if sample_weight is not None:
            model.fit(X[tr], y[tr], **_sw(model, sample_weight[tr]))
        else:
            model.fit(X[tr], y[tr])
        oof[te] = model.predict(X[te])
    m = np.ones(len(y), bool) if eval_mask is None else eval_mask
    return oof, metrics(y[m], oof[m])


def _sw(model, w):
    """Route sample_weight into the last step of a Pipeline when needed."""
    if hasattr(model, "steps"):
        return {f"{model.steps[-1][0]}__sample_weight": w}
    return {"sample_weight": w}


def results_table(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows).sort_values("spearman", ascending=False).reset_index(drop=True)
