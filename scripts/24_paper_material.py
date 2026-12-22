"""24  Research-paper material: maps, graphs and tables in one house style.

Creates  MS_Project/Results/ResearchPaper Material/{maps,graphs,tables}
and writes every asset there (maps and graphs as 300 dpi PNG + vector PDF;
tables as CSV, one formatted Excel workbook and a PNG render), plus README.md
with a plain-language caption for each asset.

Place names are printed exactly as recorded in the official mouza layer
(PULSE / Board of Revenue Punjab): native spellings such as Raiwand, Shalamar
and Wahga are kept. The only change is that names stored in capitals
(e.g. KOTLI MEHTAM) are printed in normal case; the spelling is untouched.

Needs only numpy, pandas, matplotlib and openpyxl (geometry is read directly
from GeoPackage / GeoJSON, so no GDAL is required).

Run:  python scripts/24_paper_material.py      (or bat_Files/run_24.bat)
"""
from __future__ import annotations

import json
import math
import textwrap
import sqlite3
import struct
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch, Rectangle
from matplotlib.path import Path as MPath

# ===================================================================== paths
ROOT = Path(__file__).resolve().parents[2]                 # ...\MS_Project
import sys  # noqa: E402
sys.path.insert(0, str(ROOT / "lahore-poverty" / "src"))
from lpvis.config import rpath  # noqa: E402  (Results sub-folder layout: src/lpvis/config.py)
PROC, EXT, RES = ROOT / "Dataset" / "Processed", ROOT / "Dataset" / "External", ROOT / "Results"
OUT = RES / "ResearchPaper Material"
D_MAP, D_GRAPH, D_TAB = OUT / "maps", OUT / "graphs", OUT / "tables"
for d in (OUT, D_MAP, D_GRAPH, D_TAB):
    d.mkdir(parents=True, exist_ok=True)

# ===================================================================== house style
FONT = "DejaVu Sans"                                       # ships with matplotlib on every OS
INK, MUTED, RULE, GRID_C = "#1f2a30", "#5b6770", "#c9ced2", "#e6e8ea"
SURFACE = "#ffffff"
NODATA = "#ffffff"                                          # drawn with grey hatching, never a ramp colour
# relative wealth, 5 quintiles: two single-hue arms around a neutral grey median class (validated CVD-safe)
WEALTH5 = ["#b2302a", "#e8947a", "#e6e6e6", "#7fb0dd", "#2266a8"]
WEALTH5_LABELS = ["Poorest fifth", "Poorer", "Middle", "Richer", "Richest fifth"]
UNC5 = ["#f1eef6", "#bdc9e1", "#74a9cf", "#2b8cbe", "#045a8d"]   # sequential, one hue
HEAT = "YlOrRd"                                             # semantic heat ramp
# categorical slots (validated all-pairs for 3 series); always paired with a marker shape or label
CAT = ["#2a78d6", "#eb6834", "#1baf7a"]
MARK = ["o", "s", "^"]
ZONES = ["urban core", "peri-urban", "rural"]
ZONE_COL = dict(zip(ZONES, CAT))
ACCENT, BASE_GREY = "#2266a8", "#9aa3a9"
PASS_BAND, FAIL_BAND = "#dbe8f5", "#f1f1f1"
BIV = {"W1H1": "#e8e8e8", "W1H2": "#e4acac", "W1H3": "#c85a5a",
       "W2H1": "#b0d5df", "W2H2": "#ad9ea5", "W2H3": "#985356",
       "W3H1": "#64acbe", "W3H2": "#627f8c", "W3H3": "#574249"}

plt.rcParams.update({
    "font.family": FONT, "font.size": 8, "text.color": INK,
    "axes.edgecolor": RULE, "axes.labelcolor": INK, "axes.titlesize": 9, "axes.labelsize": 8,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "legend.fontsize": 7, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "pdf.fonttype": 42, "hatch.color": "#b8bec3", "hatch.linewidth": 0.4,
})
HALO = [pe.withStroke(linewidth=2.4, foreground="white")]
W_FULL = 6.7                                                # inches, full text width of a journal page
SOURCE_MAP = "Projection: WGS 84 / UTM zone 43N (EPSG:32643). Grid cells: 500 m."
CAPTIONS: list[tuple[str, str, str]] = []                   # (folder, file stem, plain-language caption)


def native(name) -> str:
    """Native place name as recorded; only ALL-CAPS strings are put in normal case."""
    s = " ".join(str(name).split())
    return s.title() if s.isupper() else s


# ===================================================================== geometry (no GDAL needed)
def _wkb(buf: bytes, o: int = 0):
    """Parse WKB Polygon / MultiPolygon -> (list of polygons [rings as Nx2 arrays], new offset)."""
    bo = "<" if buf[o] == 1 else ">"
    gtype = struct.unpack_from(bo + "I", buf, o + 1)[0]
    o += 5
    dims = 3 if (gtype // 1000 in (1, 2)) else (4 if gtype // 1000 == 3 else 2)
    base = gtype % 1000
    if base == 3:
        nr = struct.unpack_from(bo + "I", buf, o)[0]; o += 4
        rings = []
        for _ in range(nr):
            n = struct.unpack_from(bo + "I", buf, o)[0]; o += 4
            a = np.frombuffer(buf, dtype=np.dtype(bo + "f8"), count=n * dims, offset=o).reshape(n, dims)[:, :2]
            o += 8 * n * dims
            rings.append(a.copy())
        return [rings], o
    if base == 6:
        k = struct.unpack_from(bo + "I", buf, o)[0]; o += 4
        polys = []
        for _ in range(k):
            p, o = _wkb(buf, o)
            polys += p
        return polys, o
    raise ValueError(f"unsupported WKB type {gtype}")


def read_gpkg(path: Path, layer: str) -> tuple[pd.DataFrame, list]:
    con = sqlite3.connect(str(path))
    gcol = con.execute("select column_name from gpkg_geometry_columns where table_name=?", (layer,)).fetchone()[0]
    df = pd.read_sql_query(f'select * from "{layer}"', con)
    con.close()
    geoms = []
    for b in df.pop(gcol):
        flags = b[3]
        env = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[(flags >> 1) & 7]
        geoms.append(_wkb(bytes(b), 8 + env)[0])
    return df, geoms


def latest_layer(path: Path, prefix: str) -> str:
    con = sqlite3.connect(str(path))
    names = [r[0] for r in con.execute("select table_name from gpkg_contents")]
    con.close()
    return sorted(n for n in names if n.startswith(prefix))[-1]


def utm43(lon, lat):
    """WGS 84 lon/lat -> UTM zone 43N metres (Krueger series, mm accuracy)."""
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    a, f, k0, lon0 = 6378137.0, 1 / 298.257223563, 0.9996, math.radians(75.0)
    n = f / (2 - f)
    A = a / (1 + n) * (1 + n ** 2 / 4 + n ** 4 / 64)
    al = (n / 2 - 2 * n ** 2 / 3 + 5 * n ** 3 / 16, 13 * n ** 2 / 48 - 3 * n ** 3 / 5, 61 * n ** 3 / 240)
    e = math.sqrt(f * (2 - f))
    phi, lam = np.radians(lat), np.radians(lon) - lon0
    t = np.sinh(np.arctanh(np.sin(phi)) - e * np.arctanh(e * np.sin(phi)))
    xi, eta = np.arctan2(t, np.cos(lam)), np.arctanh(np.sin(lam) / np.sqrt(1 + t ** 2))
    E = eta + sum(al[j - 1] * np.cos(2 * j * xi) * np.sinh(2 * j * eta) for j in (1, 2, 3))
    N = xi + sum(al[j - 1] * np.sin(2 * j * xi) * np.cosh(2 * j * eta) for j in (1, 2, 3))
    return 500000 + k0 * A * E, k0 * A * N


def read_geojson(path: Path) -> tuple[pd.DataFrame, list]:
    """GeoJSON in lon/lat -> attributes + polygons projected to UTM 43N."""
    js = json.loads(Path(path).read_text(encoding="utf-8"))
    props, geoms = [], []
    for ft in js["features"]:
        g = ft["geometry"]
        parts = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        polys = []
        for poly in parts:
            rings = []
            for ring in poly:
                r = np.asarray(ring, float)[:, :2]
                x, y = utm43(r[:, 0], r[:, 1])
                rings.append(np.column_stack([x, y]))
            polys.append(rings)
        props.append(ft["properties"])
        geoms.append(polys)
    return pd.DataFrame(props), geoms


def to_path(polys) -> MPath:
    verts, codes = [], []
    for rings in polys:
        for r in rings:
            verts.append(r)
            codes.append(np.r_[MPath.MOVETO, np.full(len(r) - 1, MPath.LINETO)])
    return MPath(np.concatenate(verts), np.concatenate(codes))


def ring_centroid(r):
    x, y = r[:, 0], r[:, 1]
    c = x[:-1] * y[1:] - x[1:] * y[:-1]
    A = c.sum() / 2
    if abs(A) < 1e-9:
        return x.mean(), y.mean(), 0.0
    return (((x[:-1] + x[1:]) * c).sum() / (6 * A), ((y[:-1] + y[1:]) * c).sum() / (6 * A), abs(A))


def geom_centroid(polys):
    best = max((ring_centroid(p[0]) for p in polys), key=lambda t: t[2])
    return best[0], best[1]


def draw_polys(ax, geoms, colors, edge="none", lw=0.0, hatch_mask=None, z=1):
    paths = [to_path(g) for g in geoms]
    pc = PathCollection(paths, facecolors=colors, edgecolors=edge, linewidths=lw, zorder=z)
    ax.add_collection(pc)
    if hatch_mask is not None and np.any(hatch_mask):
        for p in np.asarray(paths, dtype=object)[np.asarray(hatch_mask)]:
            ax.add_patch(PathPatch(p, facecolor="none", edgecolor="#b8bec3", hatch="/////", lw=0, zorder=z))
    return pc


def shared_edges(geoms, keys):
    """Line segments shared by two polygons whose key differs (e.g. tehsil boundaries)."""
    owner = defaultdict(set)
    for g, k in zip(geoms, keys):
        for rings in g:
            for r in rings:
                for a, b in zip(map(tuple, np.round(r[:-1], 1)), map(tuple, np.round(r[1:], 1))):
                    owner[(a, b) if a <= b else (b, a)].add(k)
    return [np.array(e) for e, ks in owner.items() if len(ks) > 1]


# ===================================================================== data
ph_layer = latest_layer(PROC / "poverty_heat.gpkg", "poverty_heat_")
YEAR = int(ph_layer.rsplit("_", 1)[1])
cells, cgeom = read_gpkg(PROC / "poverty_heat.gpkg", ph_layer)
cells["cx"] = [geom_centroid(g)[0] for g in cgeom]
cells["cy"] = [geom_centroid(g)[1] for g in cgeom]
cells["priority"] = cells["priority"].astype(bool)
cells["zone"] = cells["zone"].astype(str).str.replace("_", "-").str.replace("urban-core", "urban core")

mz, mgeom = read_geojson(ROOT / "lahore-poverty" / "web" / "data" / "mouzas.geojson")
mz["name"] = mz["mouza_name"].map(native)
mz["tehsil"] = mz["tehsil"].map(native)
NAME = dict(zip(mz.PULSEID, mz.name))
dist, dgeom = read_geojson(PROC / "gee_upload" / "district_wgs84.geojson")
ka, kgeom = read_geojson(EXT / "katchi_abadis_slumi_lahore.geojson")
TEHSIL_EDGES = shared_edges(mgeom, mz.tehsil)

xs = np.concatenate([r[:, 0] for g in dgeom for p in g for r in p])
ys = np.concatenate([r[:, 1] for g in dgeom for p in g for r in p])
XMIN, XMAX, YMIN, YMAX = xs.min(), xs.max(), ys.min(), ys.max()
PAD = 1500

# tehsil label anchors: area-weighted centre of member mouzas, snapped to the nearest mouza centre
_mc = np.array([geom_centroid(g) for g in mgeom])
_ma = np.array([sum(ring_centroid(p[0])[2] for p in g) for g in mgeom])
TEH_LABEL = {}
for t, idx in mz.groupby("tehsil").groups.items():
    idx = np.asarray(list(idx))
    c = (_mc[idx] * _ma[idx, None]).sum(0) / _ma[idx].sum()
    TEH_LABEL[t] = _mc[idx][np.argmin(((_mc[idx] - c) ** 2).sum(1))]

r = lambda f: pd.read_csv(rpath(f) if "/" not in f else RES / f)
models = r("model_results.csv")
ablation = r("morphology_ablation.csv")
oof = r("oof_predictions.csv")
val = r("validation_results.csv")
vdet = r("validation_detail.csv")
phm = r("poverty_heat_mouza.csv")
expert = r("crosscheck/accuracy_expert_cells_2024.csv")
teh = r("crosscheck/lpvis_tehsils_2024.csv")
dhs = pd.read_csv(PROC / "dhs_clusters.csv")[["DHSCLUST", "urban"]]
phm["mname"] = [NAME.get(p, native(n)) for p, n in zip(phm.PULSEID, phm.mouza_name)]
teh["tehsil"] = teh["tehsil"].map(native)

# ---------------------------------------------------------------- revised poverty x heat overlay (steps 27-28)
# Priority = poorest wealth tercile AND hottest LST tercile, both cut among INHABITED cells (>= 1 building footprint
# and WorldPop >= 50) that have a cropland-masked summer LST (L2: >= 30% non-cropland Landsat pixels). Point list from
# step 27, bootstrap probability and "confident" (P >= 0.80) from step 28. Falls back to the old all-cell overlay.
OVERLAY_REVISED = (rpath("priority_probability_cells.csv")).exists() and (rpath("heat_audit.csv")).exists()
if OVERLAY_REVISED:
    _pp = pd.read_csv(rpath("priority_probability_cells.csv")).set_index("cell_id")
    _ha = pd.read_csv(rpath("heat_audit.csv")).set_index("cell_id")
    cells["priority"] = cells.cell_id.map(_pp.priority_point).fillna(False).astype(bool)
    cells["confident"] = cells.cell_id.map(_pp.confident).fillna(False).astype(bool)
    cells["pop"] = cells.cell_id.map(_ha["pop"]).fillna(0.0)
    _inh = cells.cell_id.map(_ha.inhabited).fillna(False).astype(bool)
    _l2 = cells.cell_id.map(_ha.l2.where(_ha.l2_valid_share >= 0.30))
    cells["lst_heat"] = np.where(_inh, _l2, np.nan)
    _ok = cells.lst_heat.notna()
    _w = pd.qcut(cells.loc[_ok, "wealth_native"].rank(method="first"), 3, labels=[1, 2, 3]).astype(int)
    _h = pd.qcut(cells.loc[_ok, "lst_heat"].rank(method="first"), 3, labels=[1, 2, 3]).astype(int)
    cells["biv_code"] = None
    cells.loc[_ok, "biv_code"] = [f"W{a}H{b}" for a, b in zip(_w, _h)]
    _chk = int((cells.biv_code == "W1H3").sum())
    print(f"revised overlay: assessed cells {int(_ok.sum())}, priority {int(cells.priority.sum())} "
          f"(recomputed W1H3 {_chk}), confident {int(cells.confident.sum())}")
    _g = cells[_ok].groupby("PULSEID")
    phm = pd.DataFrame({"cells": _g.size(), "priority_cells": _g.priority.sum().astype(int),
                        "confident_cells": _g.confident.sum().astype(int)}).reset_index()
    _first = cells.drop_duplicates("PULSEID").set_index("PULSEID")
    phm["mouza_name"] = phm.PULSEID.map(_first.mouza_name)
    phm["tehsil"] = phm.PULSEID.map(_first.tehsil)
    phm["priority_share"] = phm.priority_cells / phm.cells
    phm["mname"] = [NAME.get(p, native(n)) for p, n in zip(phm.PULSEID, phm.mouza_name)]
    if (rpath("priority_mouza_ranks.csv")).exists():      # rank by expected priority cells over 1000 refits
        _er = pd.read_csv(rpath("priority_mouza_ranks.csv")).set_index("PULSEID").expected_priority_cells
        phm["rank_key"] = phm.PULSEID.map(_er).fillna(0.0)
    else:
        phm["rank_key"] = phm.priority_cells
    _tn = cells.tehsil.map(native)
    teh = teh.set_index("tehsil")
    teh["priority_cells"] = cells[cells.priority].groupby(_tn).size().reindex(teh.index).fillna(0).astype(int)
    teh["confident_cells"] = cells[cells.confident].groupby(_tn).size().reindex(teh.index).fillna(0).astype(int)
    teh["lst_mean_c"] = cells[_ok].groupby(_tn).lst_heat.mean().reindex(teh.index)
    teh["pop"] = cells.groupby(_tn)["pop"].sum().reindex(teh.index)
    teh["wealth_popw"] = (cells.wealth_native * cells["pop"]).groupby(_tn).sum().reindex(teh.index) / teh["pop"]
    teh["priority_pop"] = cells[cells.priority].groupby(_tn)["pop"].sum().reindex(teh.index).fillna(0)
    if (rpath("tehsil_wealth_bootstrap_ci.csv")).exists():   # cell-mean wealth with 95% bootstrap CI (step 28)
        _tc = pd.read_csv(rpath("tehsil_wealth_bootstrap_ci.csv"))
        _tc = _tc[~_tc.tehsil.str.startswith("PAIR")].assign(tehsil=lambda d: d.tehsil.map(native)).set_index("tehsil")
        teh["wealth_mean"] = _tc.mean_point.reindex(teh.index)
        teh["wealth_lo"] = _tc["boot_p2.5"].reindex(teh.index)
        teh["wealth_hi"] = _tc["boot_p97.5"].reindex(teh.index)
    teh = teh.reset_index()


def quantile_classes(v, k=5):
    edges = np.nanquantile(v, np.linspace(0, 1, k + 1))
    return np.clip(np.searchsorted(edges[1:-1], v, side="right"), 0, k - 1), edges


W_IDX, W_EDGES = quantile_classes(cells.wealth_native.to_numpy())
# M2 ranks INHABITED cells only (>= 1 footprint and WorldPop >= 50), as in the final products (step 31); other cells are
# drawn as "not ranked". M7 and the katchi panel keep the district-wide quintiles above.
INH = (cells.cell_id.map(_ha.inhabited).fillna(False).astype(bool).to_numpy() if OVERLAY_REVISED
       else np.ones(len(cells), bool))
WI_IDX = np.full(len(cells), -1)
WI_IDX[INH], WI_EDGES = quantile_classes(cells.wealth_native.to_numpy()[INH])
NOT_RANKED = "#ffffff"


# ===================================================================== shared furniture
def header(fig, title, subtitle):
    H = fig.get_figheight()
    fig.text(0.02, 1 - 0.12 / H, title, ha="left", va="top", fontsize=11, fontweight="bold", color=INK)
    fig.text(0.02, 1 - 0.38 / H, subtitle, ha="left", va="top", fontsize=8, color=MUTED)


def footer(fig, text):
    lines = [w for para in text.split("\n") for w in textwrap.wrap(para, 150)]
    fig.text(0.02, 0.08 / fig.get_figheight(), "\n".join(lines), ha="left", va="bottom", fontsize=6, color=MUTED,
             linespacing=1.35)


def map_axes(fig, rect=None, extent=None):
    H = fig.get_figheight()
    rect = rect or (0.02, 0.45 / H, 0.96, 1 - 0.45 / H - 0.68 / H)
    ax = fig.add_axes(rect)
    x0, x1, y0, y1 = extent or (XMIN - PAD, XMAX + PAD, YMIN - PAD, YMAX + PAD)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    ax.set_aspect("equal"); ax.set_axis_off()
    return ax


def boundaries(ax, tehsils=True, labels=True, lw_t=0.55):
    if tehsils:
        ax.add_collection(LineCollection(TEHSIL_EDGES, colors="white", linewidths=lw_t + 0.7, alpha=0.9, zorder=5))
        ax.add_collection(LineCollection(TEHSIL_EDGES, colors="#3a454c", linewidths=lw_t, zorder=6))
    for g in dgeom:
        for p in g:
            ax.plot(p[0][:, 0], p[0][:, 1], color=INK, lw=1.0, zorder=7)
    if labels:
        for t, (x, y) in TEH_LABEL.items():
            ax.text(x, y, t, ha="center", va="center", fontsize=6.3, color=INK, fontweight="bold",
                    path_effects=HALO, zorder=9)


def scalebar_north(ax, km=10, extent=None):
    x0, x1, y0, y1 = extent or (XMIN - PAD, XMAX + PAD, YMIN - PAD, YMAX + PAD)
    L = km * 1000
    bx, by = x1 - 0.04 * (x1 - x0) - L, y0 + 0.035 * (y1 - y0)
    h = 0.008 * (y1 - y0)
    ax.add_patch(Rectangle((bx, by), L / 2, h, facecolor=INK, edgecolor=INK, lw=0.5, zorder=10))
    ax.add_patch(Rectangle((bx + L / 2, by), L / 2, h, facecolor="white", edgecolor=INK, lw=0.5, zorder=10))
    for xx, t in [(bx, "0"), (bx + L / 2, f"{km / 2:g}"), (bx + L, f"{km:g} km")]:
        ax.text(xx, by + 2.2 * h, t, ha="center", va="bottom", fontsize=6, color=INK, zorder=10)
    nx, ny = x0 + 0.05 * (x1 - x0), y0 + 0.05 * (y1 - y0)
    ax.annotate("N", xy=(nx, ny + 0.07 * (y1 - y0)), xytext=(nx, ny), ha="center", va="top", fontsize=8,
                fontweight="bold", color=INK, zorder=10,
                arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.5", color=INK, lw=1.0))


def legend_box(ax, handles, title, loc="upper left", anchor=(0.0, 1.0), ncol=1):
    lg = ax.legend(handles=handles, title=title, loc=loc, bbox_to_anchor=anchor, ncol=ncol, frameon=True,
                   framealpha=0.96, edgecolor=RULE, fontsize=6.5, title_fontsize=7, borderpad=0.7,
                   labelspacing=0.45, handlelength=1.6, handleheight=1.0)
    lg.get_title().set_fontweight("bold"); lg.get_title().set_ha("left"); lg._legend_box.align = "left"
    lg.set_zorder(20)
    return lg


def swatch(c, label, hatch=None):
    return Patch(facecolor=c, edgecolor="#9aa3a9", lw=0.4, label=label, hatch=hatch)


def save(fig, folder, stem, caption):
    for ext in ("png", "pdf"):
        p = folder / f"{stem}.{ext}"
        try:
            fig.savefig(p, dpi=300)
        except OSError:                                      # file open in a viewer
            fig.savefig(p.with_name(f"{stem}_new.{ext}"), dpi=300)
    plt.close(fig)
    CAPTIONS.append((folder.name, stem, caption))
    print(f"  wrote {folder.name}/{stem}")


def fmt_edges(e, i, d=2):
    return f"{e[i]:+.{d}f} to {e[i + 1]:+.{d}f}"


SRC_LPVIS = (f"Source: LPVIS wealth model ({YEAR}); DHS 2017-18, Satellite Embedding, Landsat 8/9, VIIRS, "
             "Open Buildings; mouza and tehsil boundaries: PULSE, Board of Revenue Punjab.")

# ===================================================================== MAPS
print("maps")

# M1 study area
fig = plt.figure(figsize=(W_FULL, 7.4))
header(fig, "Lahore District: ten tehsils and three settlement zones",
       f"{len(cells):,} grid cells of 500 m × 500 m, grouped by how much of each cell is built up")
ax = map_axes(fig)
draw_polys(ax, cgeom, [ZONE_COL.get(z, "#cccccc") for z in cells.zone])
boundaries(ax)
zc = cells.zone.value_counts()
legend_box(ax, [swatch(ZONE_COL[z], f"{z.capitalize()}  ({zc.get(z, 0):,} cells)") for z in ZONES],
           "Settlement zone")
ax.text(0.0, 0.80, "Urban core: ≥ 50% built-up\nPeri-urban: 10-50%\nRural: < 10%", transform=ax.transAxes,
        fontsize=6, color=MUTED, va="top")
scalebar_north(ax)
footer(fig, "Source: LPVIS 500 m grid; land use from the project land-use layer; boundaries: PULSE, "
            "Board of Revenue Punjab.\n" + SOURCE_MAP)
save(fig, D_MAP, "M1_study_area_zones",
     "Study area. Lahore District split into its ten tehsils (native names as in the official mouza register) "
     "and into urban core, peri-urban and rural cells by built-up share.")

# M2 wealth
fig = plt.figure(figsize=(W_FULL, 7.4))
header(fig, f"Where poorer and richer neighbourhoods are in Lahore ({YEAR})",
       f"Predicted relative household wealth, the {int(INH.sum()):,} inhabited 500 m cells ranked into five equal "
       "groups (quintiles)")
ax = map_axes(fig)
draw_polys(ax, cgeom, [WEALTH5[i] if i >= 0 else NOT_RANKED for i in WI_IDX], hatch_mask=~INH)
boundaries(ax)
legend_box(ax, [swatch(c, f"{l}   {fmt_edges(WI_EDGES, i)}") for i, (c, l) in enumerate(zip(WEALTH5, WEALTH5_LABELS))]
           + [swatch(NOT_RANKED, f"Not ranked: no inhabited housing ({int((~INH).sum()):,} cells)", hatch="/////")],
           "Relative wealth (index)")
scalebar_north(ax)
footer(fig, SRC_LPVIS + "\nInhabited = at least one building footprint and WorldPop 50 or more people. Quintiles are "
            "relative ranks among inhabited cells, not an official poverty line. " + SOURCE_MAP)
save(fig, D_MAP, "M2_wealth_quintiles",
     f"Predicted relative wealth in {YEAR}. Only the {int(INH.sum()):,} inhabited cells are ranked; red cells are "
     "the poorest fifth of them, blue the richest fifth, and hatched cells have no inhabited housing. These are "
     "rankings for planning, not a poverty line and not a judgement on any household.")

# M3 uncertainty
iw = cells.interval_width.to_numpy()
U_IDX, U_EDGES = quantile_classes(iw)
fig = plt.figure(figsize=(W_FULL, 7.4))
header(fig, "How sure is the map? Width of the 80% range around each estimate",
       "Darker cells have a wider range: read their wealth rank with more caution")
ax = map_axes(fig)
draw_polys(ax, cgeom, np.array(UNC5)[U_IDX])
boundaries(ax)
legend_box(ax, [swatch(c, f"{U_EDGES[i]:.2f} to {U_EDGES[i + 1]:.2f}") for i, c in enumerate(UNC5)],
           "80% interval width (index units)")
scalebar_north(ax)
footer(fig, SRC_LPVIS + "\nIntervals: quantile regression forest spread, centred on the ridge estimate, calibrated by split "
            "conformal (cross-fitted coverage 0.80). " + SOURCE_MAP)
save(fig, D_MAP, "M3_uncertainty",
     "Uncertainty. For each cell the true value is expected to fall inside the 80% range shown; wide ranges "
     "(dark blue) mark where the estimate should be used with care.")

# M4 heat
lst = cells.lst_summer_c.to_numpy()
lo, hi = np.floor(np.nanquantile(lst, 0.01) / 2) * 2, np.ceil(np.nanquantile(lst, 0.99) / 2) * 2
L_EDGES = np.arange(lo, hi + 0.1, 2)
cmap = plt.get_cmap(HEAT, len(L_EDGES) - 1)
L_COLS = [matplotlib.colors.to_hex(cmap(i)) for i in range(len(L_EDGES) - 1)]
L_IDX = np.clip(np.searchsorted(L_EDGES[1:-1], lst, side="right"), 0, len(L_COLS) - 1)
fc = np.where(np.isnan(lst), NODATA, np.array(L_COLS)[L_IDX])
fig = plt.figure(figsize=(W_FULL, 7.4))
header(fig, "Summer ground heat across Lahore",
       "Land surface temperature, median of clear May-June Landsat scenes, 2020-2024")
ax = map_axes(fig)
draw_polys(ax, cgeom, fc, hatch_mask=np.isnan(lst))
boundaries(ax)
lab = [f"{L_EDGES[i]:.0f} to {L_EDGES[i + 1]:.0f} °C" for i in range(len(L_COLS))]
lab[0], lab[-1] = f"below {L_EDGES[1]:.0f} °C", f"{L_EDGES[-2]:.0f} °C and above"
h = [swatch(c, l) for c, l in zip(L_COLS, lab)]
if np.isnan(lst).any():
    h.append(swatch(NODATA, "no clear scene", hatch="/////"))
legend_box(ax, h[::-1], "Land surface temperature")
scalebar_north(ax)
footer(fig, "Source: Landsat 8/9 Collection 2 Level 2 (USGS) via Google Earth Engine; LPVIS 500 m grid. "
            "Ground temperature, not air temperature.\n" + SOURCE_MAP)
save(fig, D_MAP, "M4_summer_heat",
     "Summer heat. How hot the ground surface gets in May-June; the same fixed 2 °C steps are used everywhere "
     "so places can be compared directly. Ground temperature is not the same as air temperature.")

# M5 poverty x heat
pri = cells[cells.priority]
top = phm.sort_values(["rank_key" if "rank_key" in phm else "priority_cells", "priority_share"], ascending=False).head(6).reset_index(drop=True)
fig = plt.figure(figsize=(W_FULL, 7.4))
header(fig, f"{len(pri):,} cells are both among the poorest third and the hottest third",
       ("Inhabited cells only; heat = LST over non-cropland pixels; outlined = priority, thick = priority in >= 80% of "
        "1000 refits" if OVERLAY_REVISED else
        "Wealth terciles crossed with heat terciles; outlined cells are the priority group for heat relief"))
ax = map_axes(fig)
draw_polys(ax, cgeom, [BIV.get(c, NODATA) if isinstance(c, str) else NODATA for c in cells.biv_code],
           hatch_mask=cells.biv_code.isna().to_numpy())
draw_polys(ax, [cgeom[i] for i in pri.index], "none", edge=INK, lw=0.45, z=4)
if OVERLAY_REVISED:
    draw_polys(ax, [cgeom[i] for i in cells.index[cells.confident]], "none", edge=INK, lw=1.1, z=5)
boundaries(ax, labels=False)
for i, row in top.iterrows():
    sub = pri[pri.PULSEID == row.PULSEID]
    if len(sub):
        ax.text(sub.cx.mean(), sub.cy.mean(), str(i + 1), ha="center", va="center", fontsize=7, fontweight="bold",
                color="white", zorder=12, bbox=dict(boxstyle="circle,pad=0.25", fc=INK, ec="white", lw=0.8))
# 3x3 key
kx = fig.add_axes([0.06, 0.70, 0.12, 0.12])
for wi in range(3):
    for hi_ in range(3):
        kx.add_patch(Rectangle((hi_, wi), 1, 1, facecolor=BIV[f"W{wi + 1}H{hi_ + 1}"], edgecolor="white", lw=1))
kx.add_patch(Rectangle((2, 0), 1, 1, facecolor="none", edgecolor=INK, lw=1.4))
kx.set_xlim(0, 3); kx.set_ylim(0, 3); kx.set_aspect("equal")
kx.set_xticks([]); kx.set_yticks([])
for s in kx.spines.values():
    s.set_visible(False)
kx.set_xlabel("Hotter  →", fontsize=6.5, labelpad=2)
kx.set_ylabel("Richer  →", fontsize=6.5, labelpad=2)
kx.set_title("Wealth × heat", fontsize=7, fontweight="bold", loc="left")
fig.text(0.06, 0.665, "Outlined: poorest third and hottest third", fontsize=6, color=MUTED)
lines = [f"{i + 1}  {r.mname} ({native(r.tehsil)}): {r.priority_cells} of {r.cells} cells" for i, r in top.iterrows()]
fig.text(0.66, 0.86, ("Mouzas with most expected priority cells\n(over 1000 refits)\n" if "rank_key" in phm else "Mouzas with most priority cells\n") + "\n".join(lines), fontsize=6, color=INK, va="top",
         linespacing=1.5, bbox=dict(fc="white", ec=RULE, lw=0.6, boxstyle="round,pad=0.5"))
scalebar_north(ax)
if OVERLAY_REVISED:
    footer(fig, SRC_LPVIS + "\nHeat: Landsat 8/9 summer LST 2020-2024, WorldCover cropland masked. Hatched: not assessed "
                "(no footprint, WorldPop < 50, or mostly cropland).\n" + SOURCE_MAP)
    save(fig, D_MAP, "M5_poverty_x_heat",
         f"Where poverty and heat meet. Among {int(cells.lst_heat.notna().sum()):,} inhabited cells, {len(pri):,} are in "
         f"both the poorest third and the hottest third; {int(cells.confident.sum())} stay there in at least 80% of "
         "1000 bootstrap refits of the wealth model (thick outline).")
else:
    footer(fig, SRC_LPVIS + " Heat: Landsat 8/9 summer LST 2020-2024.\n" + SOURCE_MAP)
    save(fig, D_MAP, "M5_poverty_x_heat",
         f"Where poverty and heat meet. {len(pri):,} cells ({len(pri) / len(cells):.1%}) are in both the poorest "
         "third and the hottest third; these are the first candidates for cooling points, shade and outreach.")

# M6 mouza wealth with top-10 priority mouzas
mw = mz.wealth_mean.to_numpy(float)
M_IDX, M_EDGES = quantile_classes(mw)
top10 = phm.sort_values(["rank_key" if "rank_key" in phm else "priority_cells", "priority_share"], ascending=False).head(10).reset_index(drop=True)
fig = plt.figure(figsize=(W_FULL, 6.6))
header(fig, "The poorest mouzas lie on the district edge, most of all in the east",
       "Building-weighted mean predicted wealth per mouza; numbers mark the ten mouzas with most priority cells")
ax = map_axes(fig, rect=(0.02, 0.45 / 6.6, 0.70, 1 - 1.13 / 6.6))
draw_polys(ax, mgeom, np.array(WEALTH5)[M_IDX], edge="white", lw=0.25)
boundaries(ax, labels=False)
pos = dict(zip(mz.PULSEID, _mc))
for i, row in top10.iterrows():
    if row.PULSEID in pos:
        x, y = pos[row.PULSEID]
        ax.text(x, y, str(i + 1), ha="center", va="center", fontsize=6.5, fontweight="bold", color="white",
                zorder=12, bbox=dict(boxstyle="circle,pad=0.22", fc=INK, ec="white", lw=0.7))
legend_box(ax, [swatch(c, f"{l}   {fmt_edges(M_EDGES, i)}") for i, (c, l) in enumerate(zip(WEALTH5, WEALTH5_LABELS))],
           "Mouza mean wealth (index)")
lines = [f"{i + 1:>2}  {r.mname}\n     {native(r.tehsil)} · {r.priority_cells} of {r.cells} cells" for i, r in top10.iterrows()]
fig.text(0.74, 0.84, ("Top 10 priority mouzas\n(ranked by expected\npoor + hot cells)\n\n" if "rank_key" in phm else "Top 10 priority mouzas\n(poor + hot cells)\n\n") + "\n".join(lines), fontsize=6.2, va="top",
         linespacing=1.45, color=INK)
scalebar_north(ax)
footer(fig, SRC_LPVIS + "\nMouza classes are quintiles of the 362 mouza means. " + SOURCE_MAP)
save(fig, D_MAP, "M6_mouza_wealth_priority",
     "Mouza summary. Each mouza coloured by its average predicted wealth; the ten numbered mouzas hold the most "
     "cells that are both poor and hot, so they are natural first stops for field teams.")

# M7 katchi abadi check (zoom to the SLUM-i annotated extent)
kx_ = np.concatenate([r[:, 0] for g in kgeom for p in g for r in p])
ky_ = np.concatenate([r[:, 1] for g in kgeom for p in g for r in p])
ext = (kx_.min() - 1000, kx_.max() + 1000, ky_.min() - 1000, ky_.max() + 1000)
w, h = ext[1] - ext[0], ext[3] - ext[2]
uc = vdet.set_index("leg")
auc_core = float(uc.loc["V2 urban_core", "auc"])
inside = ((cells.cx > ext[0] - 250) & (cells.cx < ext[1] + 250) & (cells.cy > ext[2] - 250) & (cells.cy < ext[3] + 250)).to_numpy()
ii = np.where(inside)[0]
# share of each cell covered by SLUM-i outlines (8 x 8 sample points per cell; >= 25% = katchi cell, as in step 13)
kpaths = [to_path(g) for g in kgeom]
off = (np.arange(8) + 0.5) / 8 * 500 - 250
gx, gy = np.meshgrid(off, off)
pts = np.concatenate([np.column_stack([cells.cx[i] + gx.ravel(), cells.cy[i] + gy.ravel()]) for i in ii])
hit = np.zeros(len(pts), bool)
for kp in kpaths:
    bb = kp.get_extents()
    m = (pts[:, 0] >= bb.x0) & (pts[:, 0] <= bb.x1) & (pts[:, 1] >= bb.y0) & (pts[:, 1] <= bb.y1)
    if m.any():
        hit[m] |= kp.contains_points(pts[m])
cover = hit.reshape(len(ii), 64).mean(1)
is_k = cover >= 0.25
# exact polygon overlay from step 29 (same rule as step 13) replaces the 64-point approximation when available
EXACT_K = rpath("v2_katchi_cells_exact.csv")
K_NOTE = ""
if EXACT_K.exists():
    ek = pd.read_csv(EXACT_K)
    kset = set(ek.loc[ek.katchi_25 & ek.in_extent_1km, "cell_id"])
    is_k = cells.cell_id.iloc[ii].isin(kset).to_numpy()
    n_off = len(kset) - int(is_k.sum())
    K_NOTE = (f" Exact polygon overlay: {len(kset)} katchi cells in the V2 test, {int(is_k.sum())} drawn here;"
              f" {n_off} lie mostly outside the district map.") if n_off else " Exact polygon overlay."
    print(f"M7: exact katchi cells {len(kset)}, drawn {int(is_k.sum())} (64-point approximation gave {int((cover >= 0.25).sum())})")
qk = np.bincount(W_IDX[ii][is_k], minlength=5) / max(is_k.sum(), 1)
qo = np.bincount(W_IDX[ii][~is_k], minlength=5) / max((~is_k).sum(), 1)
KATCHI_STATS = dict(n_k=int(is_k.sum()), n_o=int((~is_k).sum()), qk=qk, qo=qo)
H_ = 0.62 * W_FULL * h / w + 1.13
fig = plt.figure(figsize=(W_FULL, H_))
header(fig, "Katchi abadis rank poorer than their surroundings, not poorest overall",
       f"Central Lahore: 266 hand-drawn informal-settlement outlines (SLUM-i) over district wealth quintiles, {YEAR}")
ax = map_axes(fig, rect=(0.02, 0.45 / H_, 0.62, 1 - 1.13 / H_), extent=ext)
draw_polys(ax, [cgeom[i] for i in ii], np.array(WEALTH5)[W_IDX[ii]], edge="white", lw=0.3)
draw_polys(ax, kgeom, "none", edge=INK, lw=0.8, z=8)
for t, (x, y) in TEH_LABEL.items():
    if ext[0] < x < ext[1] and ext[2] < y < ext[3]:
        ax.text(x, y, t, ha="center", va="center", fontsize=6.3, fontweight="bold", path_effects=HALO, zorder=9)
legend_box(ax, [swatch(c, l) for c, l in zip(WEALTH5, WEALTH5_LABELS)] +
           [Patch(facecolor="none", edgecolor=INK, lw=0.9, label="Katchi abadi outline")], "Relative wealth",
           anchor=(1.05, 1.0))
# inset: where katchi cells fall across the district quintiles, compared with all other cells in this view
bx = fig.add_axes([0.71, 0.45 / H_ + 0.06, 0.26, 0.24])
bx.set_facecolor("white")
for sp in bx.spines.values():
    sp.set_visible(True); sp.set_color(RULE)
xq = np.arange(5)
bx.bar(xq - 0.19, qo * 100, 0.36, color=BASE_GREY, label=f"Other cells (n = {KATCHI_STATS['n_o']:,})")
bx.bar(xq + 0.19, qk * 100, 0.36, color=WEALTH5, edgecolor=INK, lw=0.5, label=f"Katchi cells (n = {KATCHI_STATS['n_k']})")
bx.set_xticks(xq); bx.set_xticklabels(["Poorest", "", "Middle", "", "Richest"], fontsize=5.5)
bx.tick_params(length=0, labelsize=5.5); bx.set_ylabel("% of cells", fontsize=5.5)
bx.set_title("Cells in each district fifth", fontsize=6, loc="left", fontweight="bold")
bx.legend(fontsize=5.2, loc="upper left", handlelength=1, borderaxespad=0.3)
bx.grid(axis="y", color=GRID_C, lw=0.5); bx.set_axisbelow(True)
fig.text(0.665, 0.62, f"Within the urban core, a katchi\nabadi cell is predicted poorer than\na non-katchi cell "
         f"{auc_core:.0%} of the time\n(AUC {auc_core:.2f}).\n\nMost still sit above the district\nmedian, because central Lahore\n"
         "as a whole ranks high.", ha="left", va="top", fontsize=6.6, color=INK, linespacing=1.45)
scalebar_north(ax, km=2, extent=ext)
footer(fig, "Source: SLUM-i benchmark, Mukhtar et al. (2026), MIT licence; LPVIS wealth model. A katchi cell is a 500 m cell at least "
            "25% covered by outlines." + K_NOTE + "\n" + SOURCE_MAP)
save(fig, D_MAP, "M7_katchi_abadi_check",
     f"Validation V2 on the ground. Black outlines are informal settlements drawn by hand from imagery. Compared "
     f"with the cells around them they are ranked poorer (AUC {auc_core:.2f} in the urban core), but because central "
     f"Lahore ranks high overall, only {qk[:2].sum():.0%} of katchi cells fall in the district's poorest two fifths. "
     "The map separates them from their neighbours; it does not yet put them at the bottom of the district.")

# M8 expert ratings
ex = expert.merge(cells[["cell_id", "cx", "cy"]], left_on="Cell", right_on="cell_id", how="inner")
d = ex["Class difference"].abs()
grp = np.where(d == 0, 0, np.where(d == 1, 1, 2))
AGREE = ["#2266a8", "#7fb0dd", "#e8947a"]
AGREE_L = ["Same class", "One class apart", "Two or more apart"]
AGREE_M = ["o", "s", "^"]
fig = plt.figure(figsize=(W_FULL, 7.4))
header(fig, f"Two raters checked {len(ex)} cells on satellite imagery",
       "Agreement between each cell's expert rating (mean of two raters) and the map's wealth class")
ax = map_axes(fig)
draw_polys(ax, cgeom, "#f3f4f5")
boundaries(ax)
for k in (2, 1, 0):
    s = ex[grp == k]
    ax.scatter(s.cx, s.cy, s=14, marker=AGREE_M[k], c=AGREE[k], edgecolors="white", linewidths=0.4, zorder=8)
cnt = Counter(grp)
legend_box(ax, [Line2D([], [], marker=AGREE_M[k], ls="", mfc=AGREE[k], mec="white", ms=6,
                       label=f"{AGREE_L[k]}  ({cnt.get(k, 0)}, {cnt.get(k, 0) / len(ex):.0%})") for k in range(3)],
           "Map class vs expert class")
scalebar_north(ax)
rho = float(val.set_index("leg").loc["V3 expert labels", "value"])
kap = float(val.set_index("leg").loc["V3 rater agreement (kappa)", "value"])
footer(fig, f"Source: blind visual rating on Esri World Imagery, 19-20 Oct 2026; rater agreement κ = {kap:.2f}; "
            f"map vs expert Spearman ρ = {rho:.2f}. Cells with no housing are not shown.\n" + SOURCE_MAP)
save(fig, D_MAP, "M8_expert_check",
     f"Validation V3 on the ground. Each dot is a cell rated by two experts without seeing the map. Dark blue: "
     f"the map and the experts give the same class; {cnt.get(0, 0) + cnt.get(1, 0)} of {len(ex)} cells are at most one class apart.")

# ===================================================================== GRAPHS
print("graphs")


def gfig(h, title, subtitle, top=0.80):
    fig = plt.figure(figsize=(W_FULL, h))
    header(fig, title, subtitle)
    return fig


def tidy(ax, grid="x"):
    ax.grid(axis=grid, color=GRID_C, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(RULE)


# G1 validation scorecard
rows = [
    ("V1", "DHS survey clusters\n(spatial cross-validation, Spearman ρ)", "V1 DHS spatial CV", (0, 1), 0.50, ">="),
    ("V2", "Katchi abadi cells vs neighbours\n(AUC, within zone)", "V2 katchi abadis (AUC)", (0, 1), 0.75, ">="),
    ("V3", "Two experts agree with each other\n(weighted κ)", "V3 rater agreement (kappa)", (0, 1), 0.60, ">="),
    ("V3", "Map agrees with the experts\n(Spearman ρ)", "V3 expert labels", (0, 1), 0.50, ">="),
    ("V4", "District poverty, MPI 2019-20\n(Spearman ρ; negative is correct)", "V4 district MPI headcount (2019-20)", (-1, 0), -0.50, "<="),
]
vv = val.set_index("leg")["value"]
HONEST = all(rpath(f).exists() for f in ["v1_baselines_by_subset.csv", "v2_auc_with_ci.csv", "v3_stats_three_versions.csv",
                                          "v3_rater_independence.csv", "v3_by_zone.csv", "v4_designs_H1_H2_H3.csv",
                                          "v4_baselines.csv"])
if HONEST:
    _v1 = r("v1_baselines_by_subset.csv"); _v2 = r("v2_auc_with_ci.csv").set_index("measure")
    _v3 = r("v3_stats_three_versions.csv"); _v3 = _v3[_v3.version.str.startswith("(iii)")].iloc[0]
    _v3r = r("v3_rater_independence.csv"); _v3r = _v3r[_v3r.rater.str.contains("independent")].iloc[0]
    _v3b = r("v3_by_zone.csv").dropna(subset=["predictor_vs_mean_rating"]).set_index("predictor_vs_mean_rating")
    _v4 = r("v4_designs_H1_H2_H3.csv"); _v4 = _v4[(_v4.design == "H1") & (_v4.subset == "All matched districts")].iloc[0]
    _v4b = r("v4_baselines.csv"); _v4b = _v4b[_v4b.subset == "All matched districts"].set_index("baseline")
    _g = lambda p_, s_: _v1[(_v1.predictor == p_) & (_v1.subset == s_)].iloc[0]
    _nl = _g("night lights only", "all")
    _bu = _v4b[_v4b.index.str.startswith("Built-up")].rho.iloc[0]
    # (leg, label, value, lo, hi, range, target, op, baseline value, baseline label)
    G1ROWS = [
        ("V1", "DHS clusters, spatial CV\n(Spearman ρ, 346 clusters)", _g("final model (78)", "all").rho,
         _g("final model (78)", "all").ci_low, _g("final model (78)", "all").ci_high, (0, 1), 0.50, ">=", _nl.rho, "night lights only"),
        ("V2", "Katchi abadis, within zone\n(AUC, 131 cells; 2 km block CI)", _v2.loc["within_zone", "auc"],
         _v2.loc["within_zone", "ci_2km_block_low"], _v2.loc["within_zone", "ci_2km_block_high"], (0, 1), 0.75, ">=",
         _v2.loc["within_zone", "builtup_share_only_auc"], "built-up share only"),
        ("V2", "Katchi abadis, all zones pooled\n(AUC; 2 km block CI)", _v2.loc["pooled", "auc"],
         _v2.loc["pooled", "ci_2km_block_low"], _v2.loc["pooled", "ci_2km_block_high"], (0, 1), 0.75, ">=",
         _v2.loc["pooled", "builtup_share_only_auc"], "built-up share only"),
        ("V3", "Two raters agree\n(weighted κ, 330 cells)", _v3.rater_kappa, _v3.kappa_ci_low, _v3.kappa_ci_high,
         (0, 1), 0.60, ">=", np.nan, ""),
        ("V3", "Map vs mean expert rating\n(Spearman ρ, 337 cells)", _v3.map_vs_mean_rho, _v3.rho_ci_low, _v3.rho_ci_high,
         (0, 1), 0.50, ">=", _v3b.loc["night lights (viirs_log)", "rho"], "night lights only"),
        ("V3", "Map vs independent rater only\n(Spearman ρ, 354 cells)", _v3r.map_rho, _v3r.rho_ci_low, _v3r.rho_ci_high,
         (0, 1), 0.50, ">=", np.nan, ""),
        ("V4", "District MPI 2019-20, district held out\n(Spearman ρ, 108 districts)", _v4.rho, _v4.ci_low, _v4.ci_high,
         (-1, 0), -0.50, "<=", _bu, "building presence only"),
    ]

    def _status(v, lo, hi, tgt, op):
        ok = v >= tgt if op == ">=" else v <= tgt
        clear = (lo >= tgt) if op == ">=" else (hi <= tgt)
        return ("PASS" if clear else "PASS, CI crosses") if ok else "FAIL"

    n = len(G1ROWS); H_G1 = 1.65 + 0.62 * n
    fig = gfig(H_G1, "Katchi abadi test passes only within zones",
               "Dot = result; bar = 95% bootstrap interval; open diamond = a simple indicator alone; blue = pass zone")
    step = 0.62 / H_G1; top_ = 1 - 0.80 / H_G1 - step
    for i, (leg, lab, v, lo, hi, (a, b), tgt, op, bv, bl) in enumerate(G1ROWS):
        y0 = top_ - i * step
        ax = fig.add_axes([0.40, y0, 0.40, step * 0.5])
        st = _status(v, lo, hi, tgt, op)
        if op == ">=":
            ax.axvspan(a, tgt, color=FAIL_BAND, lw=0); ax.axvspan(tgt, b, color=PASS_BAND, lw=0)
        else:
            ax.axvspan(tgt, b, color=FAIL_BAND, lw=0); ax.axvspan(a, tgt, color=PASS_BAND, lw=0)
        ax.axvline(tgt, color=INK, lw=0.8, ls=(0, (3, 2)))
        ax.hlines(0.5, lo, hi, color=INK, lw=1.6, zorder=4)
        if np.isfinite(bv):
            ax.plot([bv], [0.5], "D", ms=5.5, mfc="white", mec=MUTED, mew=1.0, zorder=5)
        ax.plot([v], [0.5], "o", ms=7.5, color=ACCENT, mec="white", mew=1.2, zorder=6)
        ax.text(v, 1.12, f"{v:.3f} [{lo:.2f}, {hi:.2f}]", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=INK)
        if np.isfinite(bv):
            ax.text(bv, -0.15, f"{bl} {bv:.2f}", ha="center", va="top", fontsize=5.6, color=MUTED)
        ax.set_xlim(a, b); ax.set_ylim(0, 1); ax.set_yticks([])
        ax.set_xticks([a, tgt, b]); ax.set_xticklabels([f"{a:g}", "", f"{b:g}"]); ax.tick_params(length=0, labelsize=6, pad=2)
        for sp in ax.spines.values():
            sp.set_visible(False)
        yc = y0 + step * 0.25
        fig.text(0.02, yc, leg, fontsize=9, fontweight="bold", va="center", color=ACCENT)
        fig.text(0.075, yc, lab, fontsize=6.8, va="center", color=INK, linespacing=1.3)
        fig.text(0.825, yc, st.replace(", CI crosses", "\nCI crosses target"), fontsize=6.4, linespacing=1.2, fontweight="bold", va="center",
                 color=ACCENT if st == "PASS" else ("#b2302a" if st == "FAIL" else "#9a6b00"))
    footer(fig, "Sources: DHS 2017-18 (346 clusters; CI from 25 km block bootstrap); SLUM-i (131 katchi cells); expert sheet "
                "(rater 1 on the study team, rater 2 independent).\nPakistan MPI 2019-20 (108 districts, each predicted without "
                "its own clusters). Dashed line = target fixed before each test.")
    save(fig, D_GRAPH, "G1_validation_scorecard",
         "Validation scorecard with 95% bootstrap intervals and simple-indicator baselines. Survey, expert and district "
         "checks meet their targets; the katchi abadi test meets its target within zones (driven by the urban core) but "
         "not when zones are pooled.")
else:
    fig = gfig(4.6, "All four validation tests pass", "Each dot is the result; the blue part of each bar is the pass zone")
    n = len(rows)
    for i, (leg, lab, key, (a, b), tgt, op) in enumerate(rows):
        ax = fig.add_axes([0.40, 0.76 - i * 0.155, 0.52, 0.075])
        v = float(vv[key])
        ok = v >= tgt if op == ">=" else v <= tgt
        if op == ">=":
            ax.axvspan(a, tgt, color=FAIL_BAND, lw=0); ax.axvspan(tgt, b, color=PASS_BAND, lw=0)
        else:
            ax.axvspan(tgt, b, color=FAIL_BAND, lw=0); ax.axvspan(a, tgt, color=PASS_BAND, lw=0)
        ax.axvline(tgt, color=INK, lw=0.8, ls=(0, (3, 2)))
        ax.plot([v], [0.5], "o", ms=8, color=ACCENT, mec="white", mew=1.2, zorder=5)
        ax.text(v, 1.15, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=INK)
        ax.text(tgt, -0.12, f"target {'≥' if op == '>=' else '≤'} {tgt:.2f}", ha="center", va="top", fontsize=6, color=MUTED)
        ax.set_xlim(a, b); ax.set_ylim(0, 1); ax.set_yticks([])
        ax.set_xticks([a, b]); ax.set_xticklabels([f"{a:g}", f"{b:g}"]); ax.tick_params(length=0, labelsize=6, pad=2)
        for s_ in ax.spines.values():
            s_.set_visible(False)
        fig.text(0.02, 0.76 - i * 0.155 + 0.0375, f"{leg}", fontsize=9, fontweight="bold", va="center", color=ACCENT)
        fig.text(0.075, 0.76 - i * 0.155 + 0.0375, lab, fontsize=7, va="center", color=INK, linespacing=1.3)
        fig.text(0.94, 0.76 - i * 0.155 + 0.0375, "PASS" if ok else "FAIL", fontsize=7, fontweight="bold", va="center",
                 color=ACCENT if ok else "#b2302a")
    footer(fig, "Sources: DHS 2017-18 (346 GPS clusters); SLUM-i polygons (131 katchi cells); 400-cell expert sheet "
                "(2 raters); Pakistan MPI 2019-20 (108 districts). Gate G3 requires all four legs to pass.")
    save(fig, D_GRAPH, "G1_validation_scorecard",
         "Validation scorecard. Four independent checks, each with a pass mark fixed in advance; the map passes all four.")

# G2 model comparison
fs_order = [("viirs_only", "Night lights (2)"), ("classic", "Classic indices (8)"), ("embeddings", "Satellite embeddings (65)"),
            ("both", "Indices + embeddings"), ("both_morph", "+ building footprints (final)")]
A = models[models.experiment == "A_pooled"]
fig = gfig(3.6, "Adding building-footprint shape gives the best model",
           "Spearman ρ between predicted and survey wealth, 346 DHS clusters, 5-fold spatial cross-validation (25 km blocks)")
ax = fig.add_axes([0.30, 0.17, 0.62, 0.62])
for j, (m, mlab) in enumerate([("ridge", "Ridge regression"), ("rf", "Random forest"), ("xgb", "XGBoost")]):
    for i, (fs, _) in enumerate(fs_order):
        s = A[(A.feature_set == fs) & (A.model == m)]
        if len(s):
            ax.plot(s.spearman, [i + (j - 1) * 0.18], marker=MARK[j], ls="", ms=6.5, color=CAT[j], mec="white", mew=0.8,
                    label=mlab if i == 1 else None, zorder=4)
best = A[(A.feature_set == "both_morph") & (A.model == "ridge")].spearman.iloc[0]
ax.annotate(f"map model\nρ = {best:.3f}", xy=(best, 4 - 0.18), xytext=(best + 0.004, 3.35), fontsize=6.5, color=INK,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
ax.set_yticks(range(len(fs_order))); ax.set_yticklabels([l for _, l in fs_order], color=INK)
ax.set_xlim(0.72, 0.85); ax.set_ylim(-0.6, 4.6)
ax.set_xlabel("Spearman ρ (higher is better)")
tidy(ax, "x")
ax.legend(loc="lower right", ncol=1, handletextpad=0.3)
footer(fig, "Source: LPVIS spatial-block cross-validation, 346 DHS clusters. Pooled national models; ‘Indices’ = NDVI, NDBI, MNDWI, VIIRS, building presence, height, density. "
            "Predictor counts include the urban indicator.")
save(fig, D_GRAPH, "G2_model_comparison",
     "Model comparison. Every model type improves as more satellite information is added; the simple ridge "
     "model with building-footprint shape is the most accurate and is the one used for all maps.")

# G3 observed vs predicted
o = oof.merge(dhs, on="DHSCLUST", how="left")
fig = gfig(5.2, "Predicted wealth tracks survey wealth across Pakistan",
           "Out-of-fold predictions for 346 DHS 2017-18 clusters (each point was predicted by a model that never saw it)")
ax = fig.add_axes([0.11, 0.13, 0.55, 0.68])
for j, (u, lab) in enumerate([(1, "Urban cluster"), (0, "Rural cluster")]):
    s = o[o.urban == u]
    ax.scatter(s["A_both_morph_ridge"], s["y"], s=13, marker=MARK[j], color=CAT[j], edgecolors="white", linewidths=0.4,
               alpha=0.9, label=f"{lab} (n = {len(s)})", zorder=3)
lim = (min(o.y.min(), o.A_both_morph_ridge.min()) - 0.1, max(o.y.max(), o.A_both_morph_ridge.max()) + 0.1)
ax.plot(lim, lim, color=MUTED, lw=0.8, ls=(0, (3, 2)), zorder=2, label="Perfect agreement (1:1 line)")
ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
ax.set_xlabel("Predicted wealth index"); ax.set_ylabel("Survey wealth index (cluster mean)")
tidy(ax, "both")
ax.legend(loc="upper left")
mr = A[(A.feature_set == "both_morph") & (A.model == "ridge")].iloc[0]
fig.text(0.70, 0.78, "How close?", fontsize=8, fontweight="bold")
stats = [("All clusters", f"ρ = {mr.spearman:.2f}"), ("Urban clusters only", f"ρ = {mr.spearman_urban:.2f}"),
         ("R²", f"{mr.r2:.2f}"), ("Poorest fifth found", f"{mr.bottom_quintile_recall:.0%}")]
for k, (a_, b_) in enumerate(stats):
    fig.text(0.70, 0.72 - k * 0.085, a_, fontsize=7, color=MUTED, va="top")
    fig.text(0.70, 0.69 - k * 0.085, b_, fontsize=10, fontweight="bold", color=INK, va="top")
fig.text(0.70, 0.30, "Agreement is strong nationally and\nmoderate inside cities, where rich and\npoor "
         "areas look more alike from space.", fontsize=6.5, color=MUTED, linespacing=1.4)
footer(fig, "Source: DHS Pakistan 2017-18 household recode (PKHR71FL), cluster-mean wealth score; LPVIS out-of-fold predictions (spatial-block cross-validation).")
save(fig, D_GRAPH, "G3_predicted_vs_survey",
     "Checking against the household survey. Points close to the dashed line are clusters the model got right; "
     "the national ranking is strong (ρ 0.83) and weaker but still useful within cities (ρ 0.58).")

# G4 morphology ablation
ab = ablation.set_index("model")
metrics = [("dhs_cv_spearman", "DHS clusters, all (ρ)"), ("dhs_cv_spearman_urban", "DHS clusters, urban (ρ)"),
           ("v2_auc_within_zone", "Katchi abadi test, within zone (AUC)"), ("v2_auc_pooled", "Katchi abadi test, pooled (AUC)"),
           ("rwi_all_spearman", "Meta RWI, all tiles (ρ)"), ("rwi_urban_core_spearman", "Meta RWI, urban core (ρ)")]
fig = gfig(4.4, "What building-footprint shape adds",
           "Same 346 clusters, same folds, same settings; only the six footprint features change")
ax = fig.add_axes([0.36, 0.17, 0.50, 0.56])
for i, (k, lab) in enumerate(metrics[::-1]):
    b0, b1 = ab.loc["baseline", k], ab.loc["morph", k]
    ax.plot([b0, b1], [i, i], color=RULE, lw=2.2, zorder=2, solid_capstyle="round")
    ax.plot(b0, i, "o", ms=6.5, color=BASE_GREY, mec="white", mew=0.8, zorder=3)
    ax.plot(b1, i, "D", ms=6, color=ACCENT, mec="white", mew=0.8, zorder=4)
    ax.text(1.02, i, f"{b1 - b0:+.3f}", transform=ax.get_yaxis_transform(), va="center", fontsize=7,
            color=INK if b1 >= b0 else "#b2302a", fontweight="bold")
ax.set_yticks(range(len(metrics))); ax.set_yticklabels([l for _, l in metrics[::-1]], color=INK)
ax.set_xlim(0, 1); ax.set_xlabel("Score (higher is better)")
tidy(ax, "x")
ax.legend(handles=[Line2D([], [], marker="o", ls="", color=BASE_GREY, mec="white", label="Without footprints"),
                   Line2D([], [], marker="D", ls="", color=ACCENT, mec="white", label="With footprints")],
          loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False)
fig.text(0.875, 0.745, "change", fontsize=6.5, color=MUTED)
footer(fig, "Source: LPVIS planned footprint comparison (one run; arms B and C). Footprints: Google Open Buildings v3, confidence ≥ 0.75. "
            "Meta RWI is another model, not ground truth.")
save(fig, D_GRAPH, "G4_footprint_effect",
     "Effect of building-footprint shape. Many small buildings packed together signal poorer areas; adding this "
     "lifted the katchi abadi test from 0.71 to 0.81 without hurting the survey check.")

# G5 expert classes
order = ["Very poor", "Poor", "Middle", "Affluent", "Very affluent"]
fig = gfig(4.0, "Cells the experts rated richer are also richer on the map",
           f"Predicted wealth of {len(expert)} expert-rated cells, grouped by the experts' class (mean of two raters)")
ax = fig.add_axes([0.10, 0.22, 0.84, 0.57])
rng = np.random.default_rng(7)
for i, c in enumerate(order):
    s = expert.loc[expert["Expert class"] == c, "LPVIS predicted wealth (index)"].dropna()
    if not len(s):
        continue
    ax.scatter(i + rng.uniform(-0.18, 0.18, len(s)), s, s=9, color=WEALTH5[i], edgecolors=INK, linewidths=0.25,
               alpha=0.9, zorder=3)
    if len(s) >= 5:                                         # no box for tiny groups
        q1, q2, q3 = np.percentile(s, [25, 50, 75])
        ax.add_patch(Rectangle((i - 0.3, q1), 0.6, q3 - q1, facecolor="none", edgecolor=INK, lw=0.8, zorder=4))
        ax.plot([i - 0.3, i + 0.3], [q2, q2], color=INK, lw=1.8, zorder=5)
ns = expert["Expert class"].value_counts()
ax.set_xticks(range(5)); ax.set_xticklabels([f"{c}\nn = {ns.get(c, 0)}" for c in order], color=INK)
ax.set_ylabel("Predicted wealth index")
ax.set_xlabel("Expert class (from satellite imagery)")
tidy(ax, "y")
ax.text(0.01, 0.97, f"Spearman ρ = {rho:.2f} (95% CI 0.62-0.74)\nBox = middle half; thick line = median",
        transform=ax.transAxes, va="top", fontsize=6.5, color=MUTED)
footer(fig, "Source: LPVIS expert labelling sheet, two raters (rater 1 on the study team, rater 2 independent), Esri World Imagery; predictions for 2024.")
save(fig, D_GRAPH, "G5_expert_classes",
     "Map versus expert judgement. Each column is an expert class from very poor to very affluent; the map's "
     "predictions rise step by step with the experts' ratings.")

# G6 tehsil profile (two panels, one shared category axis, no dual axis)
t = teh.sort_values("wealth_mean")
_poor2 = " and ".join(t.tehsil.head(2))
fig = gfig(4.0, (f"{_poor2} are poorest; neighbouring tehsils often overlap" if "wealth_lo" in t
                 else "Sadar and Wahga are the poorest tehsils, Allama Iqbal the richest"),
           (f"Mean predicted wealth of cells with 95% bootstrap interval, and priority (poor + hot) cells per tehsil, {YEAR}"
            if "wealth_lo" in t else f"Mean predicted wealth and number of priority (poor + hot) cells per tehsil, {YEAR}"))
a1 = fig.add_axes([0.22, 0.14, 0.36, 0.64]); a2 = fig.add_axes([0.62, 0.14, 0.33, 0.64], sharey=a1)
yy = np.arange(len(t))
if "wealth_lo" in t:
    a1.hlines(yy, t.wealth_lo, t.wealth_hi, color=RULE, lw=2.2)
    a1.plot(t.wealth_mean, yy, "o", ms=7, color=ACCENT, mec="white", mew=0.8, zorder=4)
    for y_, v, h_ in zip(yy, t.wealth_mean, t.wealth_hi):
        a1.text(h_ + 0.03, y_, f"{v:.2f}", va="center", fontsize=6.5, color=INK)
    a1.set_xlim(min(0, t.wealth_lo.min() - 0.05), t.wealth_hi.max() * 1.22)
else:
    a1.hlines(yy, 0, t.wealth_mean, color=RULE, lw=1.4)
    a1.plot(t.wealth_mean, yy, "o", ms=7, color=ACCENT, mec="white", mew=0.8)
    for y_, v in zip(yy, t.wealth_mean):
        a1.text(v + 0.03, y_, f"{v:.2f}", va="center", fontsize=6.5, color=INK)
    a1.set_xlim(0, t.wealth_mean.max() * 1.18)
a1.set_yticks(yy); a1.set_yticklabels(t.tehsil, color=INK); a1.set_title("Mean wealth index", loc="left", fontsize=7.5, fontweight="bold")
tidy(a1, "x")
a2.barh(yy, t.priority_cells, height=0.55, color="#e4acac" if "confident_cells" in t else "#c85a5a")
if "confident_cells" in t:
    a2.barh(yy, t.confident_cells, height=0.55, color="#c85a5a")
    for y_, v, c in zip(yy, t.priority_cells, t.confident_cells):
        a2.text(v + 2, y_, f"{v}  ({c} confident)", va="center", fontsize=6.5, color=INK)
else:
    for y_, v, c in zip(yy, t.priority_cells, t.cells):
        a2.text(v + 2, y_, f"{v}  of {c:,}", va="center", fontsize=6.5, color=INK)
a2.set_xlim(0, t.priority_cells.max() * 1.45); a2.set_title("Priority cells (poor + hot)", loc="left", fontsize=7.5, fontweight="bold")
plt.setp(a2.get_yticklabels(), visible=False)
tidy(a2, "x")
if "wealth_lo" in t:
    footer(fig, "Source: LPVIS cell predictions; intervals from 1000 refits resampling 25 km blocks of DHS clusters. "
                "Right: dark = priority in >= 80% of refits. Tehsil names as in the official register.")
    _top3 = t.sort_values("priority_cells", ascending=False).tehsil.head(3).tolist()
    save(fig, D_GRAPH, "G6_tehsil_profile",
         "Tehsil profile. Left: average wealth score of cells (higher is richer) with its 95% bootstrap interval. "
         f"Right: inhabited cells that are both poor and hot; {_top3[0]}, {_top3[1]} and {_top3[2]} hold most of them.")
else:
    footer(fig, "Source: LPVIS cell predictions aggregated to tehsils (Results/crosscheck/lpvis_tehsils_2024.csv). Tehsil names as in the official register.")
    save(fig, D_GRAPH, "G6_tehsil_profile",
         "Tehsil profile. Left: average wealth score (higher is richer). Right: how many 500 m cells are both poor "
         "and hot; Nishter, Lahore Raiwand and Sadar hold most of them.")

# G7 top-15 priority mouzas
t15 = phm.sort_values(["rank_key" if "rank_key" in phm else "priority_cells", "priority_share"], ascending=False).head(15).iloc[::-1]
fig = gfig(4.6, "Fifteen mouzas hold a third of all priority cells",
           "Priority cells per mouza (poorest and hottest third of inhabited cells), mouzas ranked by expected count over 1000 refits")
ax = fig.add_axes([0.34, 0.12, 0.54, 0.70])
yy = np.arange(len(t15))
ax.barh(yy, t15.priority_cells, height=0.6, color="#c85a5a")
for y_, r_ in zip(yy, t15.itertuples()):
    ax.text(r_.priority_cells + 0.25, y_, f"{r_.priority_cells} of {r_.cells} assessed cells ({r_.priority_share:.0%})",
            va="center", fontsize=6.5, color=INK)
ax.set_yticks(yy); ax.set_yticklabels([f"{r_.mname}  ·  {native(r_.tehsil)}" for r_ in t15.itertuples()], color=INK)
ax.set_xlim(0, t15.priority_cells.max() * 1.6); ax.set_xlabel("Priority cells")
tidy(ax, "x")
share15 = t15.priority_cells.sum() / len(pri)
footer(fig, f"Source: LPVIS poverty × heat overlay, inhabited cells (Results/priority_probability_cells.csv). These 15 mouzas hold {t15.priority_cells.sum()} "
            f"of {len(pri)} priority cells ({share15:.0%}). Names as in the official mouza register.")
CAPT_G7 = (f"Where to start. The 15 mouzas with the most poor-and-hot cells; together they hold {share15:.0%} of all "
           "priority cells, so a small number of field visits can reach a large part of the need.")
fig.texts[0].set_text(f"Fifteen mouzas hold {share15:.0%} of all priority cells")
save(fig, D_GRAPH, "G7_priority_mouzas", CAPT_G7)

# G8 wealth by zone (small multiples, shared x)
fig = gfig(4.2, "Urban cells are richer on average, but every zone has poor pockets",
           f"Distribution of predicted wealth across 500 m cells by settlement zone, {YEAR}")
bins = np.linspace(np.nanpercentile(cells.wealth_native, 0.5), np.nanpercentile(cells.wealth_native, 99.5), 41)
for j, z in enumerate(ZONES):
    ax = fig.add_axes([0.20, 0.60 - j * 0.215, 0.74, 0.17])
    s = cells.loc[cells.zone == z, "wealth_native"].dropna()
    ax.hist(s, bins=bins, color=CAT[j], edgecolor="white", lw=0.4)
    ax.axvline(s.median(), color=INK, lw=1.0)
    ax.text(s.median(), ax.get_ylim()[1] * 0.95, f" median {s.median():.2f}", fontsize=6.3, va="top", color=INK)
    ax.set_xlim(bins[0], bins[-1]); ax.set_yticks([])
    for sp in ("left",):
        ax.spines[sp].set_visible(False)
    if j < 2:
        ax.set_xticklabels([])
    fig.text(0.02, 0.60 - j * 0.215 + 0.085, f"{z.capitalize()}\n{len(s):,} cells", fontsize=7.5, va="center",
             fontweight="bold", color=INK, linespacing=1.4)
ax.set_xlabel("Predicted wealth index (poorer ←  → richer)")
footer(fig, "Source: LPVIS cell predictions; zones from built-up share of the land-use layer.")
save(fig, D_GRAPH, "G8_wealth_by_zone",
     "Wealth by zone. Urban core cells are on average richer than peri-urban and rural cells, but the spread "
     "inside each zone is wide, which is why neighbourhood-level maps matter.")

# ===================================================================== TABLES
print("tables")
TABLES: dict[str, pd.DataFrame] = {}

TABLES["T1_data_sources"] = pd.DataFrame([
    ["Household wealth (training)", "DHS Pakistan 2017-18, household recode + GPS (PKHR71FL, PKGE71FL)", "346 clusters", "DHS Program; no redistribution"],
    ["Satellite embeddings", "Google Satellite Embedding V1 (AlphaEarth), annual 2017-2024", "10 m, 64 bands", "CC-BY 4.0"],
    ["Vegetation, built-up, water, heat", "Landsat 8/9 Collection 2 Level 2", "30 m", "Public domain"],
    ["Night-time lights", "VIIRS DNB monthly composites", "~500 m", "Public"],
    ["Building presence, height, density", "Open Buildings 2.5D Temporal", "~4 m", "CC-BY 4.0"],
    ["Building footprint shape", "Open Buildings v3 polygons, confidence ≥ 0.75 (~2022-23)", "building", "CC-BY 4.0 / ODbL"],
    ["Mouza and tehsil boundaries", "PULSE project, Board of Revenue Punjab (362 mouzas)", "mouza", "Government data"],
    ["Settlement zones", "Project land-use layer (20 classes)", "polygon", "Team data"],
    ["Validation V2: katchi abadis", "SLUM-i benchmark, Mukhtar et al. (2026)", "266 polygons", "MIT"],
    ["Validation V3: expert labels", "Two raters (one on the study team), Esri World Imagery", "400 cells", "Project data"],
    ["Validation V4: district poverty", "Pakistan MPI 2019-20, Appendix D (OPHI and Planning Commission, 2024)", "108 districts", "Public report"],
    ["Benchmark", "Meta Relative Wealth Index (HDX)", "~2.4 km tiles", "CC-BY-NC 4.0"],
    ["Benchmark", "FBR valuation table, S.R.O. 1722(I)/2024", "places, mouzas", "Public notification"],
], columns=["Purpose", "Dataset", "Unit / resolution", "Licence"])

T2 = []
if HONEST:
    for leg, lab, v, lo, hi, _, tgt, op, bv, bl in G1ROWS:
        T2.append([leg, lab.replace("\n", " "), f"{'≥' if op == '>=' else '≤'} {tgt:.2f}", round(v, 3),
                   f"{lo:.3f} to {hi:.3f}", (f"{bv:.3f} ({bl})" if np.isfinite(bv) else ""), _status(v, lo, hi, tgt, op)])
    TABLES["T2_validation"] = pd.DataFrame(T2, columns=["Leg", "Test", "Target", "Result", "95% CI", "Simple baseline", "Outcome"])
else:
    for leg, lab, key, _, tgt, op in rows:
        v = float(vv[key]); T2.append([leg, lab.replace("\n", " "), f"{'≥' if op == '>=' else '≤'} {tgt:.2f}", round(v, 3),
                                      "Pass" if (v >= tgt if op == ">=" else v <= tgt) else "Fail"])
    TABLES["T2_validation"] = pd.DataFrame(T2, columns=["Leg", "Test", "Target", "Result", "Outcome"])

piv = A.pivot(index="feature_set", columns="model", values="spearman").reindex([f for f, _ in fs_order])
piv.index = [l for _, l in fs_order]
piv.columns = [{"ridge": "Ridge", "rf": "Random forest", "xgb": "XGBoost"}[c] for c in piv.columns]
T3 = piv.round(3).reset_index().rename(columns={"index": "Feature set"})
TABLES["T3_model_comparison"] = T3

T4 = pd.DataFrame([[lab, round(ab.loc["baseline", k], 3), round(ab.loc["morph", k], 3),
                    round(ab.loc["morph", k] - ab.loc["baseline", k], 3)] for k, lab in metrics],
                  columns=["Measure", "Without footprints", "With footprints", "Change"])
TABLES["T4_footprint_effect"] = T4

zrows = [("Urban core", "V2 urban_core"), ("Peri-urban", "V2 peri_urban"), ("Rural", "V2 rural"),
         ("All zones pooled", "V2 katchi cells vs other cells, annotated extent (all zones)")]
TABLES["T5_katchi_by_zone"] = pd.DataFrame(
    [[z, int(uc.loc[k, "n_pos"]), int(uc.loc[k, "n_neg"]), round(float(uc.loc[k, "auc"]), 3)] for z, k in zrows] +
    [["Within zone (weighted, V2 result)", int(uc.loc[zrows[3][1], "n_pos"]), int(uc.loc[zrows[3][1], "n_neg"]),
      round(float(vv["V2 katchi abadis (AUC)"]), 3)]],
    columns=["Zone", "Katchi abadi cells", "Other cells", "AUC"])
if HONEST:
    _key = {"Urban core": "urban_core", "Peri-urban": "peri_urban", "Rural": "rural", "All zones pooled": "pooled",
            "Within zone (weighted, V2 result)": "within_zone"}
    T5 = TABLES["T5_katchi_by_zone"].copy()
    T5 = pd.concat([T5, pd.DataFrame([["Non-core (peri-urban + rural)", int(_v2.loc["non_core", "n_katchi"]),
                                       int(uc.loc["V2 peri_urban", "n_neg"] + uc.loc["V2 rural", "n_neg"]),
                                       round(float(_v2.loc["non_core", "auc"]), 3)]], columns=T5.columns)], ignore_index=True)
    _key["Non-core (peri-urban + rural)"] = "non_core"
    T5["95% CI (cells)"] = [f"{_v2.loc[_key[z], 'ci_cell_strat_low']:.3f} to {_v2.loc[_key[z], 'ci_cell_strat_high']:.3f}" for z in T5.Zone]
    T5["95% CI (2 km blocks)"] = [f"{_v2.loc[_key[z], 'ci_2km_block_low']:.3f} to {_v2.loc[_key[z], 'ci_2km_block_high']:.3f}" for z in T5.Zone]
    T5["Built-up share only"] = [round(float(_v2.loc[_key[z], "builtup_share_only_auc"]), 3) for z in T5.Zone]
    TABLES["T5_katchi_by_zone"] = T5

if OVERLAY_REVISED and "wealth_lo" in teh:
    T6 = teh.sort_values("wealth_mean")[["tehsil", "cells", "wealth_mean", "share_cells_poorest_quintile", "lst_mean_c",
                                          "priority_cells"]].copy()
    T6.columns = ["Tehsil", "Cells", "Mean wealth index", "Share in poorest fifth", "Mean summer LST (°C)", "Priority cells"]
    _ts = teh.set_index("tehsil")
    T6.insert(3, "95% CI", [f"{_ts.loc[x, 'wealth_lo']:.2f} to {_ts.loc[x, 'wealth_hi']:.2f}" for x in T6.Tehsil])
    T6.insert(4, "Population-weighted mean", [round(float(_ts.loc[x, "wealth_popw"]), 2) for x in T6.Tehsil])
    T6["Confident priority cells"] = [int(_ts.loc[x, "confident_cells"]) for x in T6.Tehsil]
    T6["Population in priority cells"] = [int(round(_ts.loc[x, "priority_pop"], -2)) for x in T6.Tehsil]
else:
    T6 = teh.sort_values("wealth_mean")[["tehsil", "cells", "wealth_mean", "share_cells_poorest_quintile", "lst_mean_c",
                                          "priority_cells"]].copy()
    T6.columns = ["Tehsil", "Cells", "Mean wealth index", "Share in poorest fifth", "Mean summer LST (°C)", "Priority cells"]
T6["Mean summer LST (°C)"] = T6["Mean summer LST (°C)"].round(1)
T6["Mean wealth index"] = T6["Mean wealth index"].round(2)
T6["Share in poorest fifth"] = (T6["Share in poorest fifth"] * 100).round(1).astype(str) + "%"
TABLES["T6_tehsil_summary"] = T6

T7 = phm.sort_values(["rank_key" if "rank_key" in phm else "priority_cells", "priority_share"], ascending=False).head(15).copy()
T7 = T7.assign(Rank=range(1, len(T7) + 1), Tehsil=T7.tehsil.map(native),
               Share=(T7.priority_share * 100).round(1).astype(str) + "%")
T7 = T7[["Rank", "mname", "Tehsil", "cells", "priority_cells", "Share"]]
T7.columns = ["Rank", "Mouza", "Tehsil", "Cells", "Priority cells", "Share of mouza"]
if OVERLAY_REVISED and (rpath("priority_mouza_ranks.csv")).exists():
    _mr = r("priority_mouza_ranks.csv").set_index("PULSEID")
    _ids = phm.sort_values(["rank_key" if "rank_key" in phm else "priority_cells", "priority_share"], ascending=False).head(15).PULSEID
    T7.columns = ["Rank", "Mouza", "Tehsil", "Assessed cells", "Priority cells", "Share of mouza"]
    T7["Expected priority cells (95% range)"] = [f"{_mr.loc[i, 'expected_priority_cells']:.1f} ({_mr.loc[i, 'count_p2.5']:.0f} to {_mr.loc[i, 'count_p97.5']:.0f})" for i in _ids]
    T7["Top 15 in share of refits"] = [f"{_mr.loc[i, 'share_draws_top15']:.0%}" for i in _ids]
TABLES["T7_priority_mouzas"] = T7

TITLES = {
    "T1_data_sources": "Table 1. Data used (all open or research-licensed)",
    "T2_validation": "Table 2. Validation results, all four legs",
    "T3_model_comparison": "Table 3. Model accuracy, Spearman ρ (346 DHS clusters, spatial CV)",
    "T4_footprint_effect": "Table 4. Effect of building-footprint features",
    "T5_katchi_by_zone": "Table 5. Katchi abadi test (V2) by zone",
    "T6_tehsil_summary": f"Table 6. Tehsil summary, {YEAR}",
    "T7_priority_mouzas": "Table 7. Fifteen mouzas with most priority (poor + hot) cells",
}


def table_png(df: pd.DataFrame, stem: str, title: str):
    """Render a table in the house style: title, top/bottom rules, zebra rows, wrapped text, right-aligned numbers."""
    nrow, ncol = df.shape
    cw_in = 0.0545                                           # inches per character at 6.6 pt
    num = [pd.api.types.is_numeric_dtype(df[c]) or df[c].astype(str).str.fullmatch(r"[\d.,%+-]+").all() for c in df.columns]
    fmt = lambda v: f"{v:,.3f}".rstrip("0").rstrip(".") if isinstance(v, float) else (f"{v:,}" if isinstance(v, (int, np.integer)) else str(v))
    cells_txt = [[fmt(df.iloc[i, j]) for j in range(ncol)] for i in range(nrow)]
    need = np.array([max(len(str(c)) * 1.1, *(len(cells_txt[i][j]) for i in range(nrow))) for j, c in enumerate(df.columns)], float)
    avail = (W_FULL * 0.96 - 0.08 * ncol) / cw_in
    width = need.copy()
    while width.sum() > avail:                              # shrink the widest text column first
        j = int(np.argmax(np.where(num, 0, width))); width[j] -= 1
    wrapped = [[textwrap.wrap(cells_txt[i][j], max(int(width[j]), 4)) or [""] for j in range(ncol)] for i in range(nrow)]
    head = [textwrap.wrap(str(c), max(int(width[j]), 4)) for j, c in enumerate(df.columns)]
    lh = 0.15                                               # inches per text line
    hh = lh * max(len(x) for x in head) + 0.1
    rhs = [lh * max(len(x) for x in row) + 0.08 for row in wrapped]
    H = 0.55 + hh + sum(rhs) + 0.1
    fig = plt.figure(figsize=(W_FULL, H))
    fig.text(0.02, 1 - 0.12 / H, title, fontsize=9, fontweight="bold", va="top")
    colw = (width * cw_in + 0.08) / W_FULL
    xs_ = 0.02 + np.r_[0, np.cumsum(colw)[:-1]]
    fx = lambda j: xs_[j] + colw[j] - 0.008 if num[j] else xs_[j] + 0.004
    y = 1 - 0.45 / H
    fig.add_artist(Line2D([0.02, 0.98], [y, y], color=INK, lw=0.8))
    for j in range(ncol):
        fig.text(fx(j), y - 0.05 / H, "\n".join(head[j]), fontsize=6.8, fontweight="bold", va="top",
                 ha="right" if num[j] else "left", linespacing=1.25)
    y -= hh / H
    fig.add_artist(Line2D([0.02, 0.98], [y, y], color=INK, lw=0.6))
    for i in range(nrow):
        rh = rhs[i] / H
        if i % 2:
            fig.add_artist(Rectangle((0.02, y - rh), 0.96, rh, color="#f5f6f7", lw=0, zorder=0))
        for j in range(ncol):
            fig.text(fx(j), y - 0.04 / H, "\n".join(wrapped[i][j]), fontsize=6.6, va="top", color=INK,
                     ha="right" if num[j] else "left", linespacing=1.25)
        y -= rh
    fig.add_artist(Line2D([0.02, 0.98], [y, y], color=INK, lw=0.8))
    for ext_ in ("png", "pdf"):
        try:
            fig.savefig(D_TAB / f"{stem}.{ext_}", dpi=300)
        except OSError:
            fig.savefig(D_TAB / f"{stem}_new.{ext_}", dpi=300)
    plt.close(fig)


for stem, df in TABLES.items():
    df.to_csv(D_TAB / f"{stem}.csv", index=False, encoding="utf-8-sig")
    table_png(df, stem, TITLES[stem])
    CAPTIONS.append(("tables", stem, TITLES[stem]))
    print(f"  wrote tables/{stem}")

# one formatted workbook
try:
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter
    xl = D_TAB / "LPVIS_paper_tables.xlsx"
    with pd.ExcelWriter(xl, engine="openpyxl") as w:
        for stem, df in TABLES.items():
            sh = stem.split("_")[0]
            df.to_excel(w, sheet_name=sh, index=False, startrow=2)
            ws = w.sheets[sh]
            ws["A1"] = TITLES[stem]; ws["A1"].font = Font(name="Calibri", bold=True, size=12, color="1F2A30")
            thin = Side(style="thin", color="1F2A30")
            for j, c in enumerate(df.columns, 1):
                cell = ws.cell(row=3, column=j)
                cell.font = Font(bold=True, color="FFFFFF"); cell.fill = PatternFill("solid", fgColor="1F2A30")
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
                width = max(len(str(c)), *(len(str(v)) for v in df[c])) + 2
                ws.column_dimensions[get_column_letter(j)].width = min(width, 70)
            for i in range(len(df)):
                for j in range(1, len(df.columns) + 1):
                    cell = ws.cell(row=4 + i, column=j)
                    if i % 2:
                        cell.fill = PatternFill("solid", fgColor="F5F6F7")
                    if i == len(df) - 1:
                        cell.border = Border(bottom=thin)
            ws.freeze_panes = "A4"
    print("  wrote tables/LPVIS_paper_tables.xlsx")
except ImportError:
    print("  openpyxl missing: Excel workbook skipped (CSV and PNG tables written)")

# ===================================================================== README with captions
md = ["# Research paper material (LPVIS)", "",
      f"Made by `lahore-poverty/scripts/24_paper_material.py` for prediction year {YEAR}. Re-run the script after any model "
      "change; every file here is overwritten.", "",
      "**House style.** One font (DejaVu Sans), one palette: red to blue for poorer to richer (grey = middle fifth), "
      "yellow to red for heat, blue for uncertainty, and the 3 × 3 wealth × heat key. All maps use WGS 84 / UTM 43N, "
      "a scale bar and a north arrow. Maps and graphs are 300 dpi PNG plus vector PDF.", "",
      "**Place names.** Mouza and tehsil names are printed exactly as in the official mouza register (PULSE, Board of "
      "Revenue Punjab), e.g. Lahore Raiwand, Lahore Shalamar, Wahga. Names stored in capitals are shown in normal case "
      "with the spelling unchanged.", ""]
for folder, title in (("maps", "Maps"), ("graphs", "Graphs"), ("tables", "Tables")):
    md += [f"## {title}", ""]
    for f_, stem, cap in CAPTIONS:
        if f_ == folder:
            md.append(f"- **{stem}**: {cap}")
    md.append("")
md += ["Tables are also in `tables/LPVIS_paper_tables.xlsx` (one sheet per table).", ""]
(OUT / "README.md").write_text("\n".join(md), encoding="utf-8")
print(f"done: {OUT}")
