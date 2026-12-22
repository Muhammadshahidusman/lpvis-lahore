"""Model factory shared by the training scripts."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ALPHAS = np.logspace(-2, 4, 25)


def make_model(name: str, random_state: int = 42):
    if name == "ridge":
        return make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS))
    if name == "rf":
        return RandomForestRegressor(n_estimators=500, min_samples_leaf=3, max_features=0.33,
                                     n_jobs=-1, random_state=random_state)
    if name == "xgb":
        try:
            from xgboost import XGBRegressor
        except ImportError as e:  # pragma: no cover
            raise ImportError("xgboost is in environment.yml") from e
        return XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8,
                            colsample_bytree=0.5, min_child_weight=3, reg_lambda=1.0,
                            random_state=random_state, n_jobs=-1)
    raise ValueError(name)


def available_models(names: list[str]) -> list[str]:
    out = []
    for n in names:
        try:
            make_model(n)
            out.append(n)
        except ImportError:
            pass
    return out
