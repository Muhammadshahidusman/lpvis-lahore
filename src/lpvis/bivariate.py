"""Bivariate poverty-heat classes: terciles of each, crossed into a 3 x 3 class code."""
from __future__ import annotations

import numpy as np
import pandas as pd

WEALTH_LABELS = {1: "poorest third", 2: "middle third", 3: "richest third"}
HEAT_LABELS = {1: "coolest third", 2: "middle third", 3: "hottest third"}


def terciles(x: pd.Series) -> pd.Series:
    """1, 2, 3 by tercile; NaN stays NaN."""
    q = x.quantile([1 / 3, 2 / 3]).to_numpy()
    out = pd.Series(np.where(x <= q[0], 1, np.where(x <= q[1], 2, 3)), index=x.index, dtype="float")
    out[x.isna()] = np.nan
    return out


def bivariate_class(wealth: pd.Series, heat: pd.Series) -> pd.DataFrame:
    """Return wealth tercile, heat tercile, a code like 'W1H3', and a priority flag.

    Priority = poorest third AND hottest third (W1H3).
    """
    w = terciles(wealth)
    h = terciles(heat)
    code = ("W" + w.astype("Int64").astype(str) + "H" + h.astype("Int64").astype(str)).where(w.notna() & h.notna())
    return pd.DataFrame({"wealth_t": w, "heat_t": h, "biv_code": code, "priority": (w == 1) & (h == 3)})


def palette() -> dict:
    """A 3 x 3 bivariate palette (wealth rows: poor to rich, heat cols: cool to hot)."""
    return {
        "W1H1": "#e8e8e8", "W1H2": "#e4acac", "W1H3": "#c85a5a",
        "W2H1": "#b0d5df", "W2H2": "#ad9ea5", "W2H3": "#985356",
        "W3H1": "#64acbe", "W3H2": "#627f8c", "W3H3": "#574249",
    }
