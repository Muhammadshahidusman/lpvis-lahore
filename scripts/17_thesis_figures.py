"""17  Publication map set for the thesis (300 dpi PNG + vector PDF), latest prediction year.

  fig_wealth_quintiles     relative wealth, quintiles of INHABITED cells (uninhabited cells grey, not ranked)
  fig_uncertainty          80% interval width of inhabited cells, 5 quantile classes
  fig_lst                  summer land surface temperature, fixed 2 deg C classes (all cells)
  fig_poverty_heat         3 x 3 wealth x heat terciles on ASSESSED cells (inhabited, cropland-masked LST);
                           priority cells outlined, confident priority cells (bootstrap p >= 0.80) thick
  fig_mouza_wealth         building-weighted mouza mean wealth (quintiles), 10 mouzas with most expected priority cells
  fig_overview_4panel      wealth, uncertainty, heat, priority side by side (same extent and scale)

Every map: UTM 43N (EPSG:32643), 10 km scale bar, legend with units and class rule, source line.
Classification is stated on each map; quintiles/terciles are relative rankings, not poverty lines.

Inputs  Dataset/Processed/lpvis_final.gpkg (step 31), base.gpkg, wealth_mouza.csv
        Results/final/final_mouza_2024.csv (step 31)
Outputs Results/figures/thesis/*.png and *.pdf, Results/figures/thesis/figure_notes.md
Run:    python scripts/17_thesis_figures.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lpvis.bivariate import palette
from lpvis.config import get_logger, load_config, rpath

log = get_logger("17_figs")
cfg = load_config()
P, O = cfg["paths"]["processed"], cfg["paths"]["outputs"]
OUT = O / "figures" / "thesis"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 10})

INK, MUTED, NODATA = "#1f2a30", "#5b6770", "#d9d9d9"
WEALTH5 = ["#d7191c", "#fdae61", "#ffffbf", "#abd9e9", "#2c7bb6"]          # ColorBrewer RdYlBu (CVD-safe;
#                                         middle class stays visible on a white page, unlike RdBu #f7f7f7)
UNC5 = ["#f1eef6", "#bdc9e1", "#74a9cf", "#2b8cbe", "#045a8d"]             # PuBu sequential
SRC_MODEL = "LPVIS ridge (DHS 2017-18; Satellite Embedding, Landsat, VIIRS, Open Buildings 2.5D + footprint morphology)"

# ------------------------------------------------------------------ data
_layer = sorted(n for n in gpd.list_layers(P / "lpvis_final.gpkg").name if n.startswith("lpvis_final_"))[-1]
g = gpd.read_file(P / "lpvis_final.gpkg", layer=_layer)          # step 31: district cells with final classes
year = int(_layer.rsplit("_", 1)[1])
for _c in ["inhabited", "assessed", "priority", "confident"]:
    g[_c] = g[_c].fillna(False).astype(bool)
district = gpd.read_file(P / "base.gpkg", layer="district").to_crs(g.crs)
tehsil = gpd.read_file(P / "base.gpkg", layer="tehsil").to_crs(g.crs)
mouza = gpd.read_file(P / "base.gpkg", layer="mouza").to_crs(g.crs)
ph = g                                                            # wealth x heat classes live in the same layer
INH = g.inhabited.to_numpy()
xmin, ymin, xmax, ymax = district.total_bounds
pad = 1500
notes = [f"# Thesis figures ({year})", "", f"Cells inside the district (>= 50% overlap): {len(g):,}; inhabited "
         f"(>= 1 building footprint and WorldPop >= 50) {int(INH.sum()):,}; assessed for wealth x heat "
         f"{int(g.assessed.sum()):,}. Wealth classes rank inhabited cells only.", ""]


def frame(ax):
    ax.set_xlim(xmin - pad, xmax + pad)
    ax.set_ylim(ymin - pad, ymax + pad)
    ax.set_aspect("equal")
    ax.set_axis_off()


def furniture(ax, source, scale=True):
    district.boundary.plot(ax=ax, color=INK, linewidth=0.7)
    if scale:
        x0, y0 = xmax - 11000, ymin + 600
        ax.plot([x0, x0 + 5000], [y0, y0], color=INK, linewidth=3, solid_capstyle="butt")
        ax.plot([x0 + 5000, x0 + 10000], [y0, y0], color="white", linewidth=3, solid_capstyle="butt")
        ax.plot([x0, x0 + 10000], [y0, y0], color=INK, linewidth=0.6)
        for xx, t in [(x0, "0"), (x0 + 5000, "5"), (x0 + 10000, "10 km")]:
            ax.text(xx, y0 + 700, t, ha="center", fontsize=6, color=INK)
    # north arrow in the empty south-west corner (the legend owns the north-west corner)
    ax.annotate("N", xy=(xmin + 800, ymin + 3800), xytext=(xmin + 800, ymin + 800), ha="center", fontsize=8,
                fontweight="bold", color=INK, arrowprops=dict(arrowstyle="-|>", color=INK, lw=1))
    if source:
        ax.text(1.0, -0.02, source + "\nProjection: WGS 84 / UTM zone 43N (EPSG:32643). Grid: 500 m.",
                transform=ax.transAxes, ha="right", va="top", fontsize=5.5, color=MUTED)


def classes(values, k):
    """Quantile classes 0..k-1 and their break values (for a legend that states real edges)."""
    qs = np.nanquantile(values, np.linspace(0, 1, k + 1))
    idx = np.clip(np.searchsorted(qs[1:-1], values, side="right"), 0, k - 1)
    return idx, qs


def legend_ramp(ax, colors, edges, title, fmt="{:+.2f}", loc="upper left", labels=None, nodata="no data"):
    lab = labels or [f"{fmt.format(edges[i])} to {fmt.format(edges[i + 1])}" for i in range(len(colors))]
    h = [mpatches.Patch(facecolor=c, edgecolor="#999999", linewidth=0.3, label=l) for c, l in zip(colors, lab)]
    h.append(mpatches.Patch(facecolor=NODATA, edgecolor="#999999", linewidth=0.3, label=nodata))
    ax.legend(handles=h, loc=loc, bbox_to_anchor=(0.0, 1.0), fontsize=6, title=title, title_fontsize=6.5,
              frameon=True, framealpha=0.95, edgecolor="#cccccc")


def save(fig, name):
    for ext in ("png", "pdf"):
        path = OUT / f"{name}.{ext}"
        try:
            fig.savefig(path, dpi=300, bbox_inches="tight")
        except OSError:                                   # file open in a viewer
            fig.savefig(path.with_name(f"{name}_new.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    log.info(f"wrote {name}")


# ------------------------------------------------------------------ panels (reused by the 4-panel figure)
def panel_wealth(ax, legend=True):
    _, qs = classes(g.wealth_native.to_numpy()[INH], 5)              # break values of the inhabited quintiles
    q = g.wealth_quintile.to_numpy()
    fc = np.where(INH, np.array(WEALTH5)[np.nan_to_num(q, nan=1).astype(int) - 1], NODATA)
    g.plot(ax=ax, color=fc, linewidth=0)
    tehsil.boundary.plot(ax=ax, color="#555555", linewidth=0.35)
    if legend:
        legend_ramp(ax, WEALTH5, qs, "Predicted wealth index\n(quintiles of inhabited cells)",
                    nodata="uninhabited: not ranked")
    return qs


def panel_unc(ax, legend=True):
    w = g.interval_width.to_numpy()
    idx, qs = classes(w[INH], 5)
    fc = np.full(len(g), NODATA, dtype=object)
    fc[INH] = np.array(UNC5)[idx]
    g.plot(ax=ax, color=fc, linewidth=0)
    tehsil.boundary.plot(ax=ax, color="#555555", linewidth=0.35)
    if legend:
        legend_ramp(ax, UNC5, qs, "80% interval width\n(inhabited cells, quintiles)", fmt="{:.2f}",
                    nodata="uninhabited")
    return qs


LST_EDGES = None


def panel_lst(ax, legend=True):
    global LST_EDGES
    v = g.lst_summer_c
    lo, hi = np.floor(v.quantile(0.01) / 2) * 2, np.ceil(v.quantile(0.99) / 2) * 2
    edges = np.arange(lo, hi + 2, 2)
    LST_EDGES = edges
    cmap = plt.get_cmap("YlOrRd", len(edges) - 1)
    cols = [matplotlib.colors.to_hex(cmap(i)) for i in range(len(edges) - 1)]
    idx = np.clip(np.searchsorted(edges[1:-1], v.to_numpy(), side="right"), 0, len(cols) - 1)
    fc = np.where(v.isna(), NODATA, np.array(cols)[idx])
    g.plot(ax=ax, color=fc, linewidth=0)
    tehsil.boundary.plot(ax=ax, color="#555555", linewidth=0.35)
    if legend:
        labels = [f"{edges[i]:.0f}-{edges[i + 1]:.0f}" for i in range(len(cols))]
        labels[0], labels[-1] = f"< {edges[1]:.0f}", f">= {edges[-2]:.0f}"
        legend_ramp(ax, cols, edges, "Summer LST (deg C)\nMay-June median,\n2020-2024",
                    labels=labels)


def panel_biv(ax, legend=True):
    pal = palette()
    ph.plot(ax=ax, color=ph.biv_code.map(pal).fillna(NODATA), linewidth=0)
    tehsil.boundary.plot(ax=ax, color="#888888", linewidth=0.3)
    pri = ph[ph.priority]
    if len(pri):
        pri.dissolve().boundary.plot(ax=ax, color="black", linewidth=0.5)
    conf = ph[ph.confident]
    if len(conf):
        conf.dissolve().boundary.plot(ax=ax, color="black", linewidth=1.3)
    if legend:
        sub = ax.inset_axes([0.05, 0.58, 0.19, 0.19])   # empty north-west corner
        for w in (1, 2, 3):
            for h in (1, 2, 3):
                sub.add_patch(mpatches.Rectangle((w - 1, h - 1), 1, 1, facecolor=pal[f"W{w}H{h}"],
                                                 edgecolor="black" if (w, h) == (1, 3) else "white",
                                                 linewidth=1.2 if (w, h) == (1, 3) else 0.5))
        sub.set_xlim(0, 3); sub.set_ylim(0, 3); sub.set_aspect("equal")
        sub.set_xticks([0.5, 2.5]); sub.set_xticklabels(["poorer", "richer"], fontsize=5.5)
        sub.set_yticks([0.5, 2.5]); sub.set_yticklabels(["cooler", "hotter"], fontsize=5.5)
        sub.tick_params(length=0, pad=1)
        for s in sub.spines.values():
            s.set_visible(False)
        sub.set_title("Terciles of assessed cells\nthin outline = priority\nthick = confident (p >= 0.8)\n"
                      "grey = not assessed", fontsize=5.5, pad=2)
    return int(ph.priority.sum())


# ------------------------------------------------------------------ single maps
fig, ax = plt.subplots(figsize=(6.5, 7.2))
qs = panel_wealth(ax); frame(ax); furniture(ax, SRC_MODEL)
ax.set_title(f"Predicted relative household wealth, Lahore District, {year} (inhabited cells)")
save(fig, "fig_wealth_quintiles")
notes += [f"- fig_wealth_quintiles: quintiles of {int(INH.sum()):,} inhabited cells; breaks "
          f"{', '.join(f'{x:+.2f}' for x in qs)} (index units). {int((~INH).sum()):,} uninhabited cells are grey."]

fig, ax = plt.subplots(figsize=(6.5, 7.2))
qu = panel_unc(ax); frame(ax); furniture(ax, SRC_MODEL + "; intervals: point-centred split conformal")
ax.set_title(f"Prediction uncertainty: width of the 80% interval, {year}")
save(fig, "fig_uncertainty")
notes += [f"- fig_uncertainty: width quintile breaks {', '.join(f'{x:.2f}' for x in qu)}; "
          f"median {np.median(g.interval_width[INH]):.2f} (inhabited cells)."]

fig, ax = plt.subplots(figsize=(6.5, 7.2))
panel_lst(ax); frame(ax); furniture(ax, "Landsat 8/9 Collection 2 Level 2 ST_B10, cloud-masked, May-June median")
ax.set_title("Summer land surface temperature, 2020-2024")
save(fig, "fig_lst")
notes += [f"- fig_lst: fixed 2 deg C classes {LST_EDGES[0]:.0f}-{LST_EDGES[-1]:.0f} (1st-99th percentile range)."]

fig, ax = plt.subplots(figsize=(6.5, 7.2))
n_pri = panel_biv(ax); frame(ax); furniture(ax, SRC_MODEL + "; Landsat LST")
n_conf = int(ph.confident.sum())
ax.set_title(f"Relative wealth x summer heat, {year}: {n_pri} priority cells, {n_conf} confident\n"
             f"(poorest and hottest third of {int(ph.assessed.sum()):,} inhabited cells; cropland-masked LST)")
save(fig, "fig_poverty_heat")
notes += [f"- fig_poverty_heat: {n_pri} priority cells ({n_pri / ph.assessed.sum():.1%} of {int(ph.assessed.sum()):,} "
          f"assessed cells); {n_conf} confident (p >= 0.80 over 1,000 bootstrap refits)."]

# ------------------------------------------------------------------ mouza map with numbered priority mouzas
wm = pd.read_csv(P / "wealth_mouza.csv").query("year == @year")
mz = mouza.merge(wm[["PULSEID", "wealth_mean"]], on="PULSEID", how="left")
fig, ax = plt.subplots(figsize=(6.5, 7.2))
ok = mz.wealth_mean.notna()
idx, qm = classes(mz.loc[ok, "wealth_mean"].to_numpy(), 5)
mz.loc[~ok].plot(ax=ax, color=NODATA, edgecolor="white", linewidth=0.2)
mz.loc[ok].plot(ax=ax, color=np.array(WEALTH5)[idx], edgecolor="white", linewidth=0.2)
top = pd.read_csv(rpath(f"final_mouza_{year}.csv")).sort_values("expected_priority_cells", ascending=False).head(10)
lines = []
for k, r in enumerate(top.itertuples(), start=1):
    shp = mz[mz.PULSEID == r.PULSEID]
    if shp.empty:
        continue
    pt = shp.geometry.union_all().representative_point()
    ax.plot(pt.x, pt.y, "o", ms=9, mfc="white", mec=INK, mew=0.8)
    ax.text(pt.x, pt.y, str(k), ha="center", va="center", fontsize=5.5, fontweight="bold", color=INK)
    name = str(r.mouza_name).title() if str(r.mouza_name).isupper() else str(r.mouza_name)
    lines.append(f"{k:>2}. {name} ({r.tehsil}): {r.expected_priority_cells:.1f} expected, "
                 f"{int(r.priority_cells)} of {int(r.assessed_cells)} assessed")
legend_ramp(ax, WEALTH5, qm, "Mouza mean wealth\n(building-weighted, quintiles)")
ax.text(1.02, 1.0, "Most expected priority cells\n(1,000 bootstrap refits)\n" + "\n".join(lines), transform=ax.transAxes, ha="left", va="top",
        fontsize=5.5, family="DejaVu Sans Mono", color=INK,
        bbox=dict(facecolor="white", edgecolor="#cccccc", alpha=0.95, boxstyle="round,pad=0.4"))
frame(ax); furniture(ax, SRC_MODEL + "; mouza boundaries: PULSE")
ax.set_title(f"Mouza-level relative wealth and the 10 mouzas with most expected priority cells, {year}")
save(fig, "fig_mouza_wealth")
notes += [f"- fig_mouza_wealth: {int(ok.sum())} of {len(mz)} mouzas with predictions; quintile breaks "
          f"{', '.join(f'{x:+.2f}' for x in qm)}.", "", "Top-10 mouzas by expected priority cells:", ""] + [f"    {l}" for l in lines]

# ------------------------------------------------------------------ 4-panel overview
fig, axs = plt.subplots(2, 2, figsize=(9.5, 10.5))
for ax, fn, t in [(axs[0, 0], panel_wealth, "a. Predicted relative wealth (quintiles of inhabited cells)"),
                  (axs[0, 1], panel_unc, "b. 80% interval width (quintiles)"),
                  (axs[1, 0], panel_lst, "c. Summer land surface temperature (deg C)"),
                  (axs[1, 1], panel_biv, "d. Wealth x heat terciles (assessed cells); priority outlined")]:
    fn(ax); frame(ax); furniture(ax, None, scale=(ax is axs[1, 1])); ax.set_title(t, fontsize=9, loc="left")
fig.text(0.5, 0.015, SRC_MODEL + ". Heat: Landsat 8/9 LST, May-June 2020-2024.\n"
         "All panels: WGS 84 / UTM zone 43N (EPSG:32643), 500 m grid, same extent and scale.",
         ha="center", fontsize=6.5, color=MUTED)
fig.suptitle(f"LPVIS: relative wealth, uncertainty and summer heat in Lahore District, {year}", fontsize=11, y=0.995)
plt.tight_layout(rect=[0, 0.03, 1, 0.985])
save(fig, "fig_overview_4panel")

(OUT / "figure_notes.md").write_text("\n".join(notes) + "\n", encoding="utf-8")
log.info(f"done: {OUT}")
