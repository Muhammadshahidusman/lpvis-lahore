"""34  Thesis tables, numbered to match the synopsis and organised by research question.

Every table is assembled from result files written by earlier steps (nothing is typed by hand except the two
Zameen.com figures, which come from the dated log because the listing file is no longer on disk).

  T1  datasets (docs/datasets.csv, the same table as the synopsis)
  RQ1 T2  feature groups and leave-one-group-out (33)        T3  native vs 2 km scale check (33)
  RQ2 T4  model comparison under spatial CV (09)              T5  footprint planned comparison, arms A/B/C (25)
      T6  interval coverage and rank stability (10, 28)
  RQ3 T7  four validation legs with baselines (13, 26, 29)    T8  benchmarks and earlier-design checks (13, 21)
      T9  poverty x heat by zone (31)                         T10 mouzas with most expected priority cells (31)

Outputs  Results/thesis_tables/T*.csv and LPVIS_thesis_tables.xlsx (one sheet per table)
Run:     python scripts/34_thesis_tables.py          (bat_Files/run_34.bat)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from lpvis.config import ROOT, get_logger, load_config, rpath

log = get_logger("34_tables")
cfg = load_config()
P, O = cfg["paths"]["processed"], cfg["paths"]["outputs"]
OUT = O / "thesis_tables"
OUT.mkdir(parents=True, exist_ok=True)
T = {}


def ci(lo, hi, d=3):
    return "" if pd.isna(lo) else f"{lo:.{d}f} to {hi:.{d}f}"


def read(name):
    f = rpath(name)
    if not f.exists():
        log.warning(f"missing {f}; its table is skipped")
        return None
    return pd.read_csv(f)


# ------------------------------------------------------------------ T1 datasets
T["T1_datasets"] = pd.read_csv(ROOT / "docs" / "datasets.csv")

# ------------------------------------------------------------------ RQ1
fg = read("rq1_feature_groups.csv")
if fg is not None:
    t = fg.copy()
    t["95% CI"] = [ci(a, b) for a, b in zip(t.ci_low, t.ci_high)]
    t["Drop when removed (95% CI)"] = [("" if pd.isna(d) else f"{d:+.3f} ({lo:+.3f} to {hi:+.3f})")
                                      for d, lo, hi in zip(t.get("drop_from_full", np.nan), t.get("drop_ci_low", np.nan),
                                                           t.get("drop_ci_high", np.nan))]
    T["T2_RQ1_feature_groups"] = pd.DataFrame({
        "Model (ridge, + urban indicator)": t.model, "Predictors": t.n_predictors,
        "Spearman (346 clusters)": t.spearman.round(3), "95% CI": t["95% CI"], "R²": t.r2.round(3),
        "Urban clusters (154)": t.spearman_urban.round(3), "Drop when removed (95% CI)": t["Drop when removed (95% CI)"]})
sc = read("rq1_scale_check.csv")
if sc is not None:
    T["T3_RQ1_scale_check"] = sc.rename(columns={
        "year": "Year", "cells": "District cells", "spearman_all_cells": "Spearman, all cells",
        "inhabited_cells": "Inhabited cells", "spearman_inhabited": "Spearman, inhabited cells"}).round(3)

# ------------------------------------------------------------------ RQ2
mr = read("model_results.csv")
if mr is not None:
    a = mr[mr.experiment == "A_pooled"].pivot_table(index="feature_set", columns="model", values="spearman")
    order = [k for k in ["viirs_only", "classic", "embeddings", "both", "both_morph"] if k in a.index]
    names = {"viirs_only": "Night lights only", "classic": "Classic indices (7)", "embeddings": "Embeddings (64)",
             "both": "Classic + embeddings (71)", "both_morph": "+ footprint shape (77): map model"}
    a = a.loc[order].rename(index=names).rename(columns={"ridge": "Ridge", "rf": "Random forest", "xgb": "XGBoost"})
    b = mr[mr.experiment == "B_urban_only"].pivot_table(index="feature_set", columns="model", values="spearman")
    b = b.reindex(order).rename(index=names).rename(columns={"ridge": "Ridge", "rf": "Random forest", "xgb": "XGBoost"})
    b.columns = [f"{c}, urban-only model" for c in b.columns]
    T["T4_RQ2_model_comparison"] = a.join(b).round(3).reset_index().rename(columns={"feature_set": "Feature set"})
ab = read("rerun_arms_ABC.csv")
if ab is not None:
    cols = {"dhs_rho": "DHS CV Spearman", "dhs_rho_urban": "Urban clusters", "dhs_r2": "R²",
            "dhs_bottom_quintile_recall": "Poorest-fifth recall", "auc_within_zone": "Katchi AUC within zone",
            "auc_pooled": "Katchi AUC pooled", "auc_urban_core": "Katchi AUC urban core",
            "rwi_rho_all": "Meta RWI, all tiles", "rwi_rho_urban_core": "Meta RWI, urban core"}
    t = ab.set_index("arm")[list(cols)].rename(columns=cols).T.round(3)
    t.columns = ["A: indices + embeddings", "B: + urban indicator", "C: + footprint shape (map model)"]
    T["T5_RQ2_footprint_comparison"] = t.reset_index().rename(columns={"index": "Metric"})
ia, bs = read("interval_audit_coverage.csv"), read("bootstrap_cell_summaries.csv")
if ia is not None:
    t = ia[ia.coverage_type.str.startswith("cross-fitted")].copy()
    t = pd.DataFrame({"Group": t.group, "Clusters": t.n_clusters, "Covered": t.covered,
                      "80% interval coverage": t.coverage.round(3), "95% CI": [ci(a, b) for a, b in zip(t.wilson_low, t.wilson_high)]})
    if bs is not None:
        st = bs.groupby("zone").agg(cells=("cell_id", "size"), median_width=("width_global_k", "median"),
                                    stable=("tercile_stability", lambda s: (s >= 0.8).mean()))
        extra = pd.DataFrame({"Group": [f"grid, {z}" for z in st.index], "Clusters": st.cells,
                              "Covered": "", "80% interval coverage": "",
                              "95% CI": [f"median width {w:.2f}; tercile kept in >= 80% of refits: {s:.0%}"
                                         for w, s in zip(st.median_width, st.stable)]})
        t = pd.concat([t, extra], ignore_index=True)
    T["T6_RQ2_uncertainty"] = t

# ------------------------------------------------------------------ RQ3
rows = []
v1, v2 = read("v1_baselines_by_subset.csv"), read("v2_auc_with_ci.csv")
v3s, v3r = read("v3_stats_three_versions.csv"), read("v3_rater_independence.csv")
v4, v4b = read("v4_designs_H1_H2_H3.csv"), read("v4_baselines.csv")
if v1 is not None:
    f = v1.set_index(["predictor", "subset"])
    r, nl = f.loc[("final model (78)", "all")], f.loc[("night lights only", "all")]
    rows.append(["V1", "DHS clusters, spatial CV (Spearman), 346 clusters", "≥ 0.50", round(r.rho, 3), ci(r.ci_low, r.ci_high),
                 f"night lights only {nl.rho:.3f}", "pass" if r.rho >= 0.5 else "fail"])
    for sub, lab in [("urban", "urban clusters"), ("punjab only", "within Punjab"), ("all, partial on province", "partial on province")]:
        r = f.loc[("final model (78)", sub)]
        rows.append(["V1", f"   {lab}, n {int(r.n_clusters)}", "", round(r.rho, 3), ci(r.ci_low, r.ci_high), "", ""])
if v2 is not None:
    f = v2.set_index("measure")
    for m, lab, gate in [("within_zone", "Katchi abadis, AUC within zone (2 km block CI)", True),
                         ("pooled", "Katchi abadis, AUC pooled (2 km block CI)", False),
                         ("urban_core", "   urban core", False), ("non_core", "   peri-urban + rural", False)]:
        r = f.loc[m]
        rows.append(["V2", f"{lab}, {int(r.n_katchi)} katchi cells", "≥ 0.75" if gate or m == "pooled" else "",
                     round(r.auc, 3), ci(r.ci_2km_block_low, r.ci_2km_block_high),
                     f"built-up share only {r.builtup_share_only_auc:.3f}",
                     ("pass" if r.auc >= 0.75 else "fail") if m in ("within_zone", "pooled") else ""])
if v3s is not None:
    r = v3s[v3s.version.str.startswith("(iii)")].iloc[0]
    rows.append(["V3", f"Two raters, quadratic weighted kappa, {int(r.kappa_n)} cells", "≥ 0.60", round(r.rater_kappa, 3),
                 ci(r.kappa_ci_low, r.kappa_ci_high), "", "pass" if r.rater_kappa >= 0.6 else "fail"])
    rows.append(["V3", f"Map vs mean rating (Spearman), {int(r.n_cells)} cells", "≥ 0.50", round(r.map_vs_mean_rho, 3),
                 ci(r.rho_ci_low, r.rho_ci_high), "", "pass" if r.map_vs_mean_rho >= 0.5 else "fail"])
if v3r is not None:
    for _, r in v3r.dropna(subset=["rho_ci_low"]).iterrows():
        rows.append(["V3", f"   map vs {r.rater}, {int(r.n_cells)} cells", "", round(r.map_rho, 3),
                     ci(r.rho_ci_low, r.rho_ci_high), "", ""])
if v4 is not None:
    r = v4.query("design == 'H1' and subset == 'All matched districts'").iloc[0]
    bp = v4b.query("subset == 'All matched districts' and baseline.str.startswith('Built-up')").iloc[0] if v4b is not None else None
    rows.append(["V4", f"District MPI 2019-20, own clusters held out (Spearman), {int(r.n_districts)} districts", "≤ -0.50",
                 round(r.rho, 3), ci(r.ci_low, r.ci_high),
                 f"building presence only {bp.rho:.3f}" if bp is not None else "", "pass" if r.rho <= -0.5 else "fail"])
if rows:
    T["T7_RQ3_validation_legs"] = pd.DataFrame(rows, columns=["Leg", "Test", "Target", "Result", "95% CI",
                                                              "Simple baseline", "Outcome"])

bench = []
vd = read("validation_detail.csv")
if vd is not None:
    for lab in ["Meta RWI tiles (all)", "Meta RWI tiles (urban core)", "Meta RWI tiles (peri-urban + rural)"]:
        r = vd[vd.leg == lab]
        if len(r):
            r = r.iloc[0]
            bench.append(["Benchmark", lab.replace("tiles ", "").replace("(", "").replace(")", ""), int(r.n),
                          round(r.rho, 3), ci(r.ci_low, r.ci_high), "no pass mark"])
fb = O / "crosscheck" / "official_crosscheck_FBR_places.csv"
if fb.exists():
    f = pd.read_csv(fb, encoding="utf-8-sig")
    f = f[f.used_in_clean_set.astype(bool)]
    rho = spearmanr(f.wealth, np.log10(f.fbr_res_plot_rs_per_marla)).statistic
    bench.append(["Benchmark", "FBR S.R.O. 1722(I)/2024 plot rates, places (clean set)", len(f), round(rho, 3),
                  "0.250 to 0.650 (step 21)", "no pass mark"])
bench.append(["Earlier design (12 Oct)", "Zameen.com asking price per marla vs mouza wealth, earlier joint model, 2019",
              145, 0.329, "0.18 to 0.48", "target 0.50: fail; source Results/reports/LPVIS_results_2026-10-12.md"])
bench.append(["Earlier design (12 Oct)", "   localities with >= 5 listings", 356, 0.414, "0.33 to 0.49", ""])
bench.append(["Earlier design (12 Oct)", "Census 2023 housing by tehsil (5 tehsils)", 5, "", "", "descriptive only"])
T["T8_RQ3_benchmarks_and_earlier_checks"] = pd.DataFrame(bench, columns=["Type", "Check", "n", "Spearman", "95% CI", "Note"])

fz, fm = read("final_zone_2024.csv"), read("final_mouza_2024.csv")
if fz is not None:
    T["T9_RQ3_poverty_heat_by_zone"] = fz.rename(columns={
        "zone": "Zone", "cells": "Cells", "inhabited_cells": "Inhabited", "population": "Residents (WorldPop 2020)",
        "assessed_cells": "Assessed", "priority_cells": "Priority", "expected_priority_cells": "Expected priority",
        "confident_cells": "Confident (p ≥ 0.80)", "wealth_mean_inhabited": "Mean wealth, inhabited",
        "share_inhabited_in_poorest_quintile": "Share in poorest fifth", "priority_population": "Residents in priority cells"}).round(3)
if fm is not None:
    keep = [c for c in ["rank_expected_priority", "mouza_name", "tehsil", "assessed_cells", "priority_cells",
                        "expected_priority_cells", "count_p2.5", "count_p97.5", "confident_cells", "share_draws_top15"] if c in fm]
    t = fm[keep].head(15).copy()
    T["T10_RQ3_priority_mouzas"] = t.rename(columns={
        "rank_expected_priority": "Rank", "mouza_name": "Mouza", "tehsil": "Tehsil", "assessed_cells": "Assessed cells",
        "priority_cells": "Priority cells", "expected_priority_cells": "Expected (1,000 refits)",
        "count_p2.5": "2.5%", "count_p97.5": "97.5%", "confident_cells": "Confident", "share_draws_top15": "Top 15 in share of refits"}).round(2)

# ------------------------------------------------------------------ write
for name, t in T.items():
    t.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
try:
    with pd.ExcelWriter(OUT / "LPVIS_thesis_tables.xlsx", engine="openpyxl") as xw:
        for name, t in T.items():
            t.to_excel(xw, sheet_name=name[:31], index=False)
            ws = xw.book[name[:31]]
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = min(60, max(10, max(len(str(c.value or "")) for c in col) + 2))
except Exception as e:  # noqa: BLE001
    log.warning(f"Excel not written: {e}")
log.info(f"wrote {len(T)} tables to {OUT}: {', '.join(T)}")
