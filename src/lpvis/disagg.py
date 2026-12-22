"""Joint training on DHS clusters and PSLM district means (linear disaggregation).

For a linear model f(x) = w.x + b, the building-weighted mean of f over the cells of a district equals
f applied to the building-weighted mean features of that district. So district averages from PSLM can
be fitted with the same ridge model as DHS clusters, simply by adding one row per district whose
features are the district's weighted mean features. Both targets must be on one scale first.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def align_scale(source: pd.Series, reference: pd.Series) -> pd.Series:
    """Rank-preserving linear rescale of `source` to the mean and sd of `reference`."""
    z = (source - source.mean()) / source.std(ddof=0)
    return z * reference.std(ddof=0) + reference.mean()


def stack_training_rows(Xc: pd.DataFrame, yc: pd.Series, Xd: pd.DataFrame, yd: pd.Series,
                        district_weight: float = 5.0) -> tuple[pd.DataFrame, pd.Series, np.ndarray, np.ndarray]:
    """Combine cluster rows and district rows. Returns X, y, sample weights, is_cluster mask."""
    cols = [c for c in Xc.columns if c in Xd.columns]
    X = pd.concat([Xc[cols], Xd[cols]], ignore_index=True)
    y = pd.concat([yc, yd], ignore_index=True)
    w = np.r_[np.ones(len(Xc)), np.full(len(Xd), district_weight)]
    is_cluster = np.r_[np.ones(len(Xc), bool), np.zeros(len(Xd), bool)]
    return X, y, w, is_cluster


def joint_ridge(alpha: float = 10.0):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))
