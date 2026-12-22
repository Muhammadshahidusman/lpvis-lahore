"""Prediction intervals.

1. Quantile regression forests (Meinshausen 2006) via the `quantile-forest` package, when installed.
2. Split conformal calibration (Vovk et al. 2005): widens or narrows any interval so that held-out
   coverage matches the nominal level. Calibration rows come from whole spatial blocks.
"""
from __future__ import annotations

import numpy as np


def conformal_scale(y_cal, lo_cal, hi_cal, level: float = 0.80) -> float:
    """Conformalized quantile regression (Romano et al. 2019) adjustment term."""
    y_cal, lo_cal, hi_cal = map(lambda a: np.asarray(a, float), (y_cal, lo_cal, hi_cal))
    scores = np.maximum(lo_cal - y_cal, y_cal - hi_cal)
    n = len(scores)
    q = min(1.0, np.ceil((n + 1) * level) / n)
    return float(np.quantile(scores, q, method="higher"))


def apply_conformal(lo, hi, adj: float):
    return np.asarray(lo, float) - adj, np.asarray(hi, float) + adj


def coverage(y, lo, hi) -> float:
    y, lo, hi = map(lambda a: np.asarray(a, float), (y, lo, hi))
    return float(np.mean((y >= lo) & (y <= hi)))


def residual_interval(pred, residuals_cal, level: float = 0.80):
    """Fallback when no quantile model is available: symmetric split-conformal interval."""
    r = np.abs(np.asarray(residuals_cal, float))
    n = len(r)
    q = np.quantile(r, min(1.0, np.ceil((n + 1) * level) / n), method="higher")
    pred = np.asarray(pred, float)
    return pred - q, pred + q


def quantile_forest(random_state: int = 42, **kw):
    """Return a RandomForestQuantileRegressor or raise an informative error."""
    try:
        from quantile_forest import RandomForestQuantileRegressor
    except ImportError as e:  # pragma: no cover
        raise ImportError("pip install quantile-forest  (listed in environment.yml)") from e
    params = dict(n_estimators=500, min_samples_leaf=5, max_features=0.33, n_jobs=-1, random_state=random_state)
    params.update(kw)
    return RandomForestQuantileRegressor(**params)
