"""Asset-based wealth index (Filmer & Pritchett 2001), as used by DHS.

PSLM 2019-20 coding (checked against the value labels in the .dta files):
  sech:  itc 1..35 durable items, a row exists only when the household owns the item
  secf1: sf1q05 floor, sf1q06 roof, sf1q07 walls, sf1q08 cooking fuel, sf1q11_1a internet,
         sf1q11_1d computer, sf1q11_1e laptop
  secf2: sf2q01 drinking water source, sf2q11 toilet type
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PSLM_ASSETS = {
    1: "radio", 2: "television", 3: "lcd_led", 4: "refrigerator", 5: "freezer", 6: "washing_machine",
    7: "clothes_dryer", 8: "air_conditioner", 9: "air_cooler", 10: "fans", 11: "stove", 12: "cooking_range",
    13: "microwave", 14: "sewing_machine", 15: "knitting_machine", 16: "iron", 17: "water_filter",
    18: "donkey_pump", 19: "turbine", 20: "chair", 21: "table", 22: "ups", 23: "generator", 24: "solar_panel",
    25: "heater", 26: "geyser", 27: "bicycle", 28: "motorcycle", 29: "rickshaw", 30: "car", 31: "van_truck_bus",
    32: "boat", 33: "tractor", 34: "watch", 35: "animal_cart",
}

HEAT_COPING = ["air_conditioner", "air_cooler", "ups", "generator", "solar_panel", "refrigerator"]


def pslm_indicator_matrix(sech: pd.DataFrame, secf1: pd.DataFrame, secf2: pd.DataFrame) -> pd.DataFrame:
    """Household x binary indicator matrix (assets + housing quality)."""
    own = (sech.assign(owned=1)
           .pivot_table(index="hhcode", columns="itc", values="owned", aggfunc="max")
           .reindex(columns=list(PSLM_ASSETS)).fillna(0))
    own.columns = [PSLM_ASSETS[c] for c in own.columns]
    f1 = secf1.set_index("hhcode")
    f2 = secf2.set_index("hhcode")
    housing = pd.DataFrame({
        "floor_finished": f1["sf1q05"].isin([3, 4, 5]),
        "roof_rcc": f1["sf1q06"].eq(1),
        "walls_burnt_brick": f1["sf1q07"].eq(1),
        "cooking_clean_fuel": f1["sf1q08"].isin([2, 3, 5]),
        "internet": f1["sf1q11_1a"].eq(1),
        "computer_or_laptop": f1["sf1q11_1d"].eq(1) | f1["sf1q11_1e"].eq(1),
        "flush_toilet": f2["sf2q11"].isin([1, 2, 3]).reindex(f1.index, fill_value=False),
        "piped_water": f2["sf2q01"].eq(1).reindex(f1.index, fill_value=False),
    }).astype(int)
    X = housing.join(own, how="left").fillna(0).astype(int)
    return X


def pca_wealth_index(X: pd.DataFrame, anchor: str | None = "car") -> tuple[pd.Series, pd.Series, float]:
    """First principal component of standardised indicators.

    Returns (score per row, loading per indicator, explained variance share).
    The sign is fixed so that owning `anchor` raises the score.
    """
    X = X.loc[:, X.std(ddof=0) > 0]
    Z = (X - X.mean()) / X.std(ddof=0)
    # PCA via SVD (no sklearn dependency needed)
    U, S, Vt = np.linalg.svd(Z.to_numpy(float), full_matrices=False)
    load = pd.Series(Vt[0], index=X.columns)
    score = Z.to_numpy(float) @ Vt[0]
    if anchor and anchor in load and load[anchor] < 0:
        load, score = -load, -score
    explained = float(S[0] ** 2 / np.sum(S ** 2))
    return pd.Series(score, index=X.index, name="wealth_index"), load, explained


def weighted_mean(values: pd.Series, weights: pd.Series | None) -> float:
    if weights is None:
        return float(values.mean())
    w = weights.fillna(0).to_numpy(float)
    return float(np.average(values.to_numpy(float), weights=w)) if w.sum() > 0 else float(values.mean())
