"""31  Final products: wealth ranked over inhabited cells only, and the wealth x heat priority list on assessed cells.

This is the step every map, export, table and the API read from. It replaces the all-cell overlay of step 14,
which the step 27 audit showed selects hot, empty cropland (399 cells, 97% rural, 78,470 residents). Step 14 is
kept unchanged as the audit baseline because steps 27 and 28 compare against it.

Rules (see src/lpvis/final.py): inhabited = >= 1 building footprint and WorldPop >= 50; assessed = inhabited with a
cropland-masked summer LST; priority = poorest third and hottest third among assessed cells; p_priority and
"confident" (p >= 0.80) from the 1,000 bootstrap refits of step 28. No model is refitted here.

Inputs   Dataset/Processed/wealth_500m.csv, grid.gpkg, wealth_mouza.csv
         Results/heat/heat_audit.csv (27), Results/uncertainty/priority_probability_cells.csv, priority_mouza_ranks.csv,
         bootstrap_cell_summaries.csv, tehsil_wealth_bootstrap_ci.csv (28)
Outputs  Dataset/Processed/lpvis_final.gpkg (layer lpvis_final_2024) and lpvis_final_cells_2024.csv
         Results/final/final_summary.md, final_mouza_2024.csv, final_tehsil_2024.csv, final_zone_2024.csv
Run:     python scripts/31_final_layers.py          (bat_Files/run_31.bat)
"""
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import geopandas as gpd
import pandas as pd

from lpvis.config import get_logger, load_config, rpath
from lpvis.final import CONFIDENT, MIN_L2_VALID, MIN_POP, build_final_cells, check_final, unit_table

log = get_logger("31_final")
cfg = load_config()
P = cfg["paths"]["processed"]

# the counts reported in the paper (steps 27 and 28); a mismatch means an input changed and must be explained
EXPECT = {"cells": 7178, "inhabited": 4300, "assessed": 3593, "priority": 403, "confident": 222, "likely": 394}

pred = pd.read_csv(P / "wealth_500m.csv")
year = int(pred.year.max())
cells = pred[(pred.year == year) & (pred.frac_in_district >= 0.5)].copy()
audit = pd.read_csv(rpath("heat_audit.csv"))
prob = pd.read_csv(rpath("priority_probability_cells.csv"))
boot = pd.read_csv(rpath("bootstrap_cell_summaries.csv")) if rpath("bootstrap_cell_summaries.csv").exists() else None

c = build_final_cells(cells, audit, prob, boot)
problems = check_final(c, EXPECT)
if problems:
    for p_ in problems:
        log.error(p_)
    sys.exit("STOPPED: final layer does not reproduce steps 27/28 (see messages above). Nothing was written.")
log.info(f"cells {len(c):,}; inhabited {int(c.inhabited.sum()):,}; assessed {int(c.assessed.sum()):,}; "
         f"priority {int(c.priority.sum())}; confident {int(c.confident.sum())}; likely {int(c.likely.sum())}")

# ------------------------------------------------------------------ cell layer
keep = ["cell_id", "year", "zone", "PULSEID", "mouza_name", "tehsil", "frac_in_district",
        "wealth_native", "wealth_lo", "wealth_hi", "interval_width", "wide_interval", "wealth_smoothed",
        "inhabited", "pop", "bm_n", "wealth_pct", "wealth_quintile", "wealth_tercile_zone",
        "wealth_quintile_allcells", "lst_summer_c", "lst_masked_c", "assessed", "wealth_t", "heat_t", "biv_code",
        "priority", "p_priority", "confident", "likely", "tercile_stability", "p_poorest_quintile"]
c = c[[k for k in keep if k in c]]
c.to_csv(P / f"lpvis_final_cells_{year}.csv", index=False)
grid = gpd.read_file(P / "grid.gpkg", layer="grid")[["cell_id", "geometry"]]
g = grid.merge(c, on="cell_id", how="inner")
g.to_file(P / "lpvis_final.gpkg", layer=f"lpvis_final_{year}", engine="pyogrio")
log.info(f"wrote lpvis_final.gpkg (layer lpvis_final_{year}) and lpvis_final_cells_{year}.csv: {len(g):,} cells")

# ------------------------------------------------------------------ mouza, tehsil, zone tables
mz = unit_table(c, ["PULSEID", "mouza_name", "tehsil"])
wm = pd.read_csv(P / "wealth_mouza.csv").query("year == @year")[["PULSEID", "wealth_mean"]]
mz = mz.merge(wm.rename(columns={"wealth_mean": "wealth_mean_bldg_weighted"}), on="PULSEID", how="left")
mr = rpath("priority_mouza_ranks.csv")
if mr.exists():
    r = pd.read_csv(mr)[["PULSEID", "count_p2.5", "count_p97.5", "rank_median", "rank_p2.5", "rank_p97.5",
                         "share_draws_top15"]]
    mz = mz.merge(r, on="PULSEID", how="left")
mz = mz.sort_values(["expected_priority_cells", "priority_cells"], ascending=False).reset_index(drop=True)
mz.insert(0, "rank_expected_priority", range(1, len(mz) + 1))
mz.round(4).to_csv(rpath(f"final_mouza_{year}.csv"), index=False)

th = unit_table(c, ["tehsil"])
tb = rpath("tehsil_wealth_bootstrap_ci.csv")
if tb.exists():
    t2 = pd.read_csv(tb)
    t2 = t2[~t2.tehsil.str.startswith("PAIR")][["tehsil", "mean_point", "boot_p2.5", "boot_p97.5"]]
    th = th.merge(t2.rename(columns={"mean_point": "wealth_mean_allcells", "boot_p2.5": "wealth_mean_allcells_p2.5",
                                     "boot_p97.5": "wealth_mean_allcells_p97.5"}), on="tehsil", how="left")
th = th.sort_values("wealth_mean_inhabited").reset_index(drop=True)
th.round(4).to_csv(rpath(f"final_tehsil_{year}.csv"), index=False)
zt = unit_table(c, ["zone"])
zt.round(4).to_csv(rpath(f"final_zone_{year}.csv"), index=False)

# ------------------------------------------------------------------ summary
n, inh, ass = len(c), int(c.inhabited.sum()), int(c.assessed.sum())
pop_all, pop_inh = c["pop"].sum(), c.loc[c.inhabited, "pop"].sum()
pri, conf = c[c.priority], c[c.confident]
top = mz.head(15)
lines = [
    f"# LPVIS final products ({year})", "",
    f"Written by `scripts/31_final_layers.py` on {datetime.now():%Y-%m-%d %H:%M}. No model was refitted.", "",
    "## Rules", "",
    f"- **Inhabited**: at least one Open Buildings v3 footprint and WorldPop 2020 population >= {MIN_POP}.",
    "- **Wealth quintile / percentile**: ranked over inhabited cells only. Uninhabited cells are *not ranked*.",
    f"- **Assessed**: inhabited and a cropland-masked summer LST (>= {MIN_L2_VALID:.0%} non-cropland Landsat pixels).",
    "- **Priority**: poorest third AND hottest third of masked LST, both cut among assessed cells.",
    f"- **p_priority**: share of 1,000 bootstrap refits (step 28) in which the cell is a priority cell; "
    f"**confident** = p >= {CONFIDENT:.2f}.", "",
    "## Counts", "",
    "| | cells | residents (WorldPop 2020) |", "|---|---|---|",
    f"| District cells (>= 50% inside) | {n:,} | {pop_all:,.0f} |",
    f"| Inhabited (ranked) | {inh:,} | {pop_inh:,.0f} ({pop_inh / pop_all:.1%}) |",
    f"| Not ranked (no footprints or < {MIN_POP} residents) | {n - inh:,} | {pop_all - pop_inh:,.0f} |",
    f"| Assessed for wealth x heat | {ass:,} | {c.loc[c.assessed, 'pop'].sum():,.0f} |",
    f"| Priority (point estimate) | {len(pri)} | {pri['pop'].sum():,.0f} |",
    f"| Confident priority (p >= {CONFIDENT:.2f}) | {len(conf)} | {conf['pop'].sum():,.0f} |",
    f"| Likely priority (p >= 0.50) | {int(c.likely.sum())} | {c.loc[c.likely, 'pop'].sum():,.0f} |", "",
    "## By zone", "", "```", zt.round(3).to_string(index=False), "```", "",
    "## Fifteen mouzas with the highest expected number of priority cells", "", "```",
    top[["rank_expected_priority", "mouza_name", "tehsil", "assessed_cells", "priority_cells",
         "expected_priority_cells", "confident_cells"] + [k for k in ["share_draws_top15"] if k in top]]
    .round(2).to_string(index=False), "```", "",
    "Which mouzas lead depends on the heat measure and cut-off: no mouza stays in the top 15 across all 24 "
    "combinations of the step 27 sensitivity test. Use `share_draws_top15` and the expected count, not the rank alone.",
    "",
    "## Superseded",
    "",
    "The step 14 all-cell overlay (399 priority cells; Results/heat/poverty_heat_summary.md) is kept only as the "
    "audit baseline. Do not use it for maps or targeting.",
]
rpath("final_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
log.info("\n".join(lines[14:23]))
log.info(f"wrote {rpath('final_summary.md')}")
