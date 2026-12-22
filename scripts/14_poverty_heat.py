"""14  All-cell poverty-heat overlay: 3 x 3 classes from wealth and summer LST terciles over ALL district cells.

SUPERSEDED for maps and targeting by step 31. The step 27 audit showed this overlay picks hot, empty cropland
(399 priority cells, 97% rural, 78,470 residents). It is kept, unchanged, because steps 27 and 28 use it as their
baseline (they stop if it no longer reproduces 399 / 388 / 7178). Use Results/final/ and lpvis_final.gpkg instead.

Outputs
  Dataset/Processed/poverty_heat.gpkg          cells with all-cell classes (audit input for steps 27/28)
  Results/heat/poverty_heat_summary.md, Results/heat/poverty_heat_mouza.csv
  Results/figures/audit/poverty_heat_map_allcells.png, wealth_quintiles_map_allcells.png

Run:  python scripts/14_poverty_heat.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pandas as pd

from lpvis.bivariate import bivariate_class, palette
from lpvis.config import get_logger, load_config, rpath

log = get_logger("14_heat")
cfg = load_config()
P, X, O = cfg["paths"]["processed"], cfg["paths"]["external"], cfg["paths"]["outputs"]
CRS = cfg["project"]["crs_analysis"]
FIG = O / "figures" / "audit"          # superseded all-cell maps, kept for the audit trail
FIG.mkdir(parents=True, exist_ok=True)


def save_png(fig, path):
    """Save a figure; if the file is locked (open in Photos/another viewer), save next to it with a suffix."""
    try:
        fig.savefig(path)
    except OSError:
        alt = path.with_name(f"{path.stem}_new{path.suffix}")
        fig.savefig(alt)
        log.warning(f"{path.name} is open in another program; saved {alt.name} instead")


pred = pd.read_csv(P / "wealth_500m.csv")
year = pred.year.max()
cur = pred[(pred.year == year) & pred.lst_summer_c.notna() & (pred.frac_in_district >= 0.5)].copy()
cur = cur.join(bivariate_class(cur.wealth_native, cur.lst_summer_c))
grid = gpd.read_file(P / "grid.gpkg", layer="grid")[["cell_id", "geometry"]]
g = grid.merge(cur, on="cell_id")
lines = [f"# Poverty-heat overlay over ALL cells ({year}): SUPERSEDED", "",
         "> Kept only as the baseline for the step 27/28 audit. This overlay selects hot, mostly empty cropland.",
         "> Use `Results/final/final_summary.md` (step 31: inhabited cells, cropland-masked LST, bootstrap probability).",
         "",
         f"Cells: {len(g):,}. Priority (poorest third and hottest third): {int(g.priority.sum()):,} "
         f"({g.priority.mean():.1%}).", ""]

hs = X / "heat_hotspots.gpkg"
if hs.exists():
    hot = gpd.read_file(hs).to_crs(CRS)
    inside = gpd.sjoin(g[g.priority], hot[["geometry"]], predicate="intersects", how="inner").cell_id.unique()
    share = len(inside) / max(1, int(g.priority.sum()))
    lines.append(f"Priority cells inside the Urban Unit heat hotspots: {share:.1%}; "
                 f"outside (new targets): {1 - share:.1%}.")
ka = X / "katchi_abadis.gpkg"
if ka.exists():
    k = gpd.read_file(ka).to_crs(CRS)
    kc = gpd.sjoin(g, k[["geometry"]], predicate="intersects", how="inner").cell_id.unique()
    lines.append(f"Katchi abadi cells that are priority cells: {g[g.cell_id.isin(kc)].priority.mean():.1%}.")

mz = g.groupby(["PULSEID", "mouza_name", "tehsil"]).agg(cells=("cell_id", "size"),
                                                         priority_cells=("priority", "sum")).reset_index()
mz["priority_share"] = mz.priority_cells / mz.cells
mz.sort_values("priority_cells", ascending=False).to_csv(rpath("poverty_heat_mouza.csv"), index=False)
lines += ["", "Top 10 mouzas by priority cells:", "", "```",
          mz.sort_values("priority_cells", ascending=False).head(10).to_string(index=False), "```"]
(rpath("poverty_heat_summary.md")).write_text("\n".join(lines), encoding="utf-8")
g.to_file(P / "poverty_heat.gpkg", layer=f"poverty_heat_{year}", engine="pyogrio")

pal = palette()
fig, ax = plt.subplots(figsize=(9, 10), dpi=150)
g.plot(ax=ax, color=g.biv_code.map(pal).fillna("#ffffff"), linewidth=0)
gpd.read_file(P / "base.gpkg", layer="mouza").boundary.plot(ax=ax, color="#999", linewidth=0.15)
# priority = poorest third AND hottest third: outlined so it can't be confused with the dark rich-and-hot core
g[g.priority].dissolve().boundary.plot(ax=ax, color="black", linewidth=0.9)
legend = [mpatches.Patch(color=pal[f"W{w}H{h}"], label=f"wealth {w}, heat {h}") for w in (1, 2, 3) for h in (1, 2, 3)]
legend.append(mpatches.Patch(facecolor="none", edgecolor="black", linewidth=1.2,
                             label=f"priority: poorest + hottest third ({int(g.priority.sum())} cells)"))
ax.legend(handles=legend, fontsize=6, loc="lower left", title="terciles (1 = poorest / coolest)", title_fontsize=6)
ax.set_title(f"SUPERSEDED all-cell overlay, Lahore {year} (audit baseline only)\n"
             "Priority = poorest and hottest third of ALL cells; mostly empty cropland", fontsize=10)
x0, y0 = g.total_bounds[2] - 12000, g.total_bounds[1] + 1500          # 10 km scale bar (EPSG:32643, metres)
ax.plot([x0, x0 + 10000], [y0, y0], color="black", linewidth=2)
ax.text(x0 + 5000, y0 + 600, "10 km", ha="center", fontsize=6)
ax.text(0.99, 0.01, "Wealth: LPVIS model (DHS 2017-18 + Satellite Embedding), terciles of predicted index.\n"
        "Heat: Landsat 8/9 LST, May-June 2020-2024 median. UTM 43N (EPSG:32643).",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=5, color="#444")
ax.set_axis_off()
plt.tight_layout()
save_png(fig, FIG / "poverty_heat_map_allcells.png")
plt.close(fig)

# relative wealth map: quintiles of the predicted index (relative ranking, not an absolute poverty line)
q = pd.qcut(g.wealth_native, 5, labels=False) + 1
cols5 = {1: "#d7191c", 2: "#fdae61", 3: "#ffffbf", 4: "#abd9e9", 5: "#2c7bb6"}   # RdYlBu, same as step 17
fig, ax = plt.subplots(figsize=(9, 10), dpi=150)
g.plot(ax=ax, color=q.map(cols5), linewidth=0)
gpd.read_file(P / "base.gpkg", layer="tehsil").boundary.plot(ax=ax, color="#333", linewidth=0.5)
names = {1: "1 poorest 20%", 2: "2", 3: "3", 4: "4", 5: "5 richest 20%"}
ax.legend(handles=[mpatches.Patch(color=cols5[k], label=names[k]) for k in cols5], fontsize=6, loc="lower left",
          title="Predicted relative wealth (quintile)", title_fontsize=6)
ax.set_title(f"SUPERSEDED: wealth quintiles over ALL cells, Lahore {year} (audit baseline only)", fontsize=10)
ax.plot([x0, x0 + 10000], [y0, y0], color="black", linewidth=2)
ax.text(x0 + 5000, y0 + 600, "10 km", ha="center", fontsize=6)
ax.text(0.99, 0.01, "LPVIS ridge model (DHS 2017-18; Satellite Embedding, Landsat, VIIRS, Open Buildings 2.5D +\n"
        "footprint morphology). Quintiles of cells inside the district. Tehsil boundaries. UTM 43N (EPSG:32643).",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=5, color="#444")
ax.set_axis_off()
plt.tight_layout()
save_png(fig, FIG / "wealth_quintiles_map_allcells.png")
plt.close(fig)
log.info("\n".join(lines[:4]))
