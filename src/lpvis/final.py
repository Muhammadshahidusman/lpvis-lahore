"""Final LPVIS products: rank only inhabited cells and cross wealth with heat on the cells that can be assessed.

Why: across all 7,178 district cells the poorest wealth fifth is mostly empty cropland (1.7% of the population),
and an all-cell wealth x heat overlay picks hot, empty fields (step 27 audit). The rules here are the ones the
step 27/28 audit and the paper use:

  inhabited  at least one Open Buildings v3 footprint AND WorldPop 2020 population >= 50          (step 27)
  assessed   inhabited AND a cropland-masked summer LST (>= 30% of Landsat pixels not cropland)   (step 27, "L2")
  priority   poorest wealth third AND hottest masked-LST third, both cut among assessed cells    (step 27/28)
  p_priority share of 1,000 bootstrap refits in which the cell is a priority cell                  (step 28)
  confident  p_priority >= 0.80

Pure pandas, so it is unit-tested without GIS libraries.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_POP = 50            # WorldPop 2020 residents per cell (step 27)
MIN_L2_VALID = 0.30     # share of non-cropland Landsat pixels needed for a masked LST (step 27)
CONFIDENT = 0.80        # bootstrap probability for a "confident" priority cell (step 28)
LIKELY = 0.50


def quantile_class(values: pd.Series, k: int, mask: pd.Series) -> pd.Series:
    """Classes 1..k from quantiles of `values` among rows where `mask` is True; NaN elsewhere.

    Same rule as step 11 (ceil(percentile * k)), so a class holds k-th shares of the ranked cells.
    """
    out = pd.Series(np.nan, index=values.index)
    pct = values[mask].rank(pct=True)
    out[mask] = np.ceil(pct * k).clip(1, k)
    return out


def tercile_cut(values: pd.Series, mask: pd.Series) -> pd.Series:
    """Terciles 1..3 with the same cut rule as step 27/28 (<= 1/3 quantile, > 2/3 quantile); NaN outside mask."""
    v = values[mask]
    lo, hi = v.quantile(1 / 3), v.quantile(2 / 3)
    out = pd.Series(np.nan, index=values.index)
    out[mask] = np.where(v <= lo, 1, np.where(v <= hi, 2, 3))
    return out


def build_final_cells(cells: pd.DataFrame, audit: pd.DataFrame, prob: pd.DataFrame,
                      boot: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per district cell with the final classes.

    cells  2024 rows of wealth_500m.csv inside the district (cell_id, zone, wealth_native, ...)
    audit  Results/heat/heat_audit.csv (cell_id, pop, bm_n, inhabited, l2, l2_valid_share)
    prob   Results/uncertainty/priority_probability_cells.csv (cell_id, p_priority, priority_point, ...)
    boot   Results/uncertainty/bootstrap_cell_summaries.csv (optional: tercile_stability, p_poorest_quintile)
    """
    c = cells.copy()
    a = audit[["cell_id", "pop", "bm_n", "inhabited", "l2", "l2_valid_share"]]
    c = c.merge(a, on="cell_id", how="left", validate="one_to_one")
    c["pop"] = c["pop"].fillna(0.0)
    c["bm_n"] = c["bm_n"].fillna(0)
    c["inhabited"] = (c.bm_n >= 1) & (c["pop"] >= MIN_POP)
    c["lst_masked_c"] = np.where(c.l2_valid_share >= MIN_L2_VALID, c.l2, np.nan)
    c["assessed"] = c.inhabited & c.lst_masked_c.notna()

    # wealth classes over inhabited cells only (uninhabited cells are "not ranked")
    if "wealth_quintile" in c:
        c = c.rename(columns={"wealth_quintile": "wealth_quintile_allcells"})
    if "wealth_pct" in c:
        c = c.rename(columns={"wealth_pct": "wealth_pct_allcells"})
    c["wealth_pct"] = np.nan
    c.loc[c.inhabited, "wealth_pct"] = c.loc[c.inhabited, "wealth_native"].rank(pct=True)
    c["wealth_quintile"] = quantile_class(c.wealth_native, 5, c.inhabited)
    c["wealth_tercile_zone"] = np.nan
    for z, idx in c[c.inhabited].groupby("zone").groups.items():
        m = c.index.isin(idx)
        c.loc[m, "wealth_tercile_zone"] = quantile_class(c.wealth_native, 3, pd.Series(m, index=c.index))[m]

    # wealth x heat on assessed cells
    c["wealth_t"] = tercile_cut(c.wealth_native, c.assessed)
    c["heat_t"] = tercile_cut(c.lst_masked_c, c.assessed)
    ok = c.wealth_t.notna() & c.heat_t.notna()
    c["biv_code"] = None
    c.loc[ok, "biv_code"] = ("W" + c.loc[ok, "wealth_t"].astype(int).astype(str) + "H"
                             + c.loc[ok, "heat_t"].astype(int).astype(str))
    c["priority"] = (c.wealth_t == 1) & (c.heat_t == 3)

    p = prob[["cell_id", "p_priority", "priority_point"]]
    c = c.merge(p, on="cell_id", how="left", validate="one_to_one")
    c["p_priority"] = c.p_priority.where(c.assessed)
    c["confident"] = c.p_priority >= CONFIDENT
    c["likely"] = c.p_priority >= LIKELY
    if boot is not None and "tercile_stability" in boot:
        c = c.merge(boot[["cell_id", "tercile_stability", "p_poorest_quintile"]], on="cell_id", how="left",
                    validate="one_to_one")
    return c


def check_final(c: pd.DataFrame, expect: dict | None = None) -> list[str]:
    """Consistency checks. Returns a list of problems (empty = fine)."""
    bad = []
    pp = c.priority_point.fillna(False).astype(bool)
    if (pp != c.priority).any():
        bad.append(f"priority differs from step 28 priority_point in {(pp != c.priority).sum()} cells")
    if (c.priority & ~c.assessed).any():
        bad.append("priority cell that is not assessed")
    if c.p_priority.notna().sum() != c.assessed.sum():
        bad.append(f"p_priority present for {c.p_priority.notna().sum()} cells, assessed {c.assessed.sum()}")
    for key, val in (expect or {}).items():
        got = {"cells": len(c), "inhabited": int(c.inhabited.sum()), "assessed": int(c.assessed.sum()),
               "priority": int(c.priority.sum()), "confident": int(c.confident.sum()),
               "likely": int(c.likely.sum())}[key]
        if got != val:
            bad.append(f"{key}: expected {val}, got {got}")
    return bad


def unit_table(c: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Counts per mouza / tehsil / zone. Wealth means here are simple means over inhabited cells."""
    g = c.groupby(by, dropna=False)
    t = g.agg(cells=("cell_id", "size"), inhabited_cells=("inhabited", "sum"), population=("pop", "sum"),
              assessed_cells=("assessed", "sum"), priority_cells=("priority", "sum"),
              expected_priority_cells=("p_priority", "sum"), confident_cells=("confident", "sum"))
    inh = c[c.inhabited]
    t["wealth_mean_inhabited"] = inh.groupby(by).wealth_native.mean()
    t["share_inhabited_in_poorest_quintile"] = inh.assign(q1=inh.wealth_quintile == 1).groupby(by).q1.mean()
    t["priority_population"] = c[c.priority].groupby(by)["pop"].sum()
    t = t.reset_index()
    for col in ["inhabited_cells", "assessed_cells", "priority_cells", "confident_cells"]:
        t[col] = t[col].astype(int)
    t["population"] = t.population.round(0).astype(int)
    t["priority_population"] = t.priority_population.fillna(0.0).round(0).astype(int)
    return t
