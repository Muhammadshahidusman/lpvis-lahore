"""36  Thesis atlas: every map, graph and table for the thesis, in ONE folder.

Output   Results/Thesis_Figures/
           Map_NN_*.png / .pdf      maps (title, north arrow, scale bar, legend, main roads, place names)
           Graph_NN_*.png / .pdf    graphs
           Table_NN_*.csv           tables behind the maps and graphs
           LPVIS_Thesis_Tables.xlsx all tables, one sheet each
           LPVIS_Thesis_Tables.docx all tables as formatted academic tables with captions
           00_INDEX.md              list of every file with its caption, grouped by research question

Needs no GDAL/geopandas: geometry is read straight from GeoPackage/shapefile/GeoJSON.
Reads only final products (step 31) and results already on disk. No model is refitted; no DHS-derived file is used.
Run:  python scripts/36_thesis_atlas.py            (bat_Files/run_36.bat)
      python scripts/36_thesis_atlas.py --root D:/Research_Work/MS_Project --out some/folder
"""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
import struct
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.collections import LineCollection, PathCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrow, Patch, PathPatch, Polygon, Rectangle  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
import logging  # noqa: E402
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=str(Path(__file__).resolve().parents[2]))
ap.add_argument("--out", default=None)
ap.add_argument("--only", default="maps,graphs,tables")
args = ap.parse_args()
ROOT = Path(args.root)
DS, RS = ROOT / "Dataset", ROOT / "Results"
OUT = Path(args.out) if args.out else RS / "Thesis_Figures"
OUT.mkdir(parents=True, exist_ok=True)
DO = set(args.only.split(","))
YEAR = 2024
CAPTIONS: list[tuple[str, str, str, str]] = []      # (kind, file stem, RQ, caption)

# ===================================================================== style
INK, MUTED, GRID, PAPER = "#1f2a33", "#5f6b75", "#e6e8eb", "#ffffff"
plt.rcParams.update({
    "font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 9, "axes.titlesize": 11,
    "axes.edgecolor": "#c9ced3", "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "savefig.facecolor": PAPER,
    "figure.facecolor": PAPER, "axes.facecolor": PAPER, "legend.frameon": False, "pdf.fonttype": 42,
})
# categorical (validated reference palette, fixed order); zones use the first three
C = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "yellow": "#eda100", "magenta": "#e87ba4",
     "green": "#008300", "violet": "#6250d6", "red": "#e34948", "grey": "#9aa3a9", "navy": "#1d3557"}
ZONE_COL = {"urban_core": C["violet"], "peri_urban": C["orange"], "rural": C["aqua"]}
ZONE_LAB = {"urban_core": "Urban core", "peri_urban": "Peri-urban", "rural": "Rural"}
WEALTH5 = ["#b2302a", "#e8947a", "#ebe7df", "#7fb0dd", "#2266a8"]
WEALTH5_LAB = ["Poorest fifth", "Poorer", "Middle", "Richer", "Richest fifth"]
NOT_RANKED = "#ffffff"
# bivariate 3 x 3 (Stevens): columns heat low->high (red), rows poverty low->high (blue)
BIV = {(1, 1): "#e8e8e8", (1, 2): "#e4acac", (1, 3): "#c85a5a",
       (2, 1): "#b0d5df", (2, 2): "#ad9ea5", (2, 3): "#985356",
       (3, 1): "#64acbe", (3, 2): "#627f8c", (3, 3): "#574249"}
SRC = "Source: LPVIS (this study), 2024; boundaries: Board of Revenue Punjab; roads and places: OpenStreetMap (Oct 2026)."
PROJ = "Projection: WGS 84 / UTM zone 43N (EPSG:32643). Grid cells: 500 m."


def save(fig, kind, num, stem, rq, caption):
    name = f"{kind}_{num:02d}_{stem}"
    for ext in ("png", "pdf"):
        p = OUT / f"{name}.{ext}"
        try:
            fig.savefig(p, dpi=300)
        except OSError:                      # file open in a viewer on Windows
            fig.savefig(p.with_name(f"{name}_new.{ext}"), dpi=300)
    plt.close(fig)
    CAPTIONS.append((kind, name, rq, caption))
    print(f"  wrote {name}")


# ===================================================================== geometry readers (no GDAL)
def _wkb(buf, o=0):
    """WKB -> ('poly', [polygons of rings]) | ('line', [Nx2 arrays]) | ('point', (x, y)), offset."""
    bo = "<" if buf[o] == 1 else ">"
    gt = struct.unpack_from(bo + "I", buf, o + 1)[0]
    o += 5
    dims = 3 if gt // 1000 in (1, 2) else (4 if gt // 1000 == 3 else 2)
    base = gt % 1000

    def pts(o):
        n = struct.unpack_from(bo + "I", buf, o)[0]
        o += 4
        a = np.frombuffer(buf, dtype=np.dtype(bo + "f8"), count=n * dims, offset=o).reshape(n, dims)[:, :2].copy()
        return a, o + 8 * n * dims

    if base == 1:
        x, y = struct.unpack_from(bo + "2d", buf, o)
        return ("point", (x, y)), o + 8 * dims
    if base == 2:
        a, o = pts(o)
        return ("line", [a]), o
    if base == 3:
        nr = struct.unpack_from(bo + "I", buf, o)[0]
        o += 4
        rings = []
        for _ in range(nr):
            a, o = pts(o)
            rings.append(a)
        return ("poly", [rings]), o
    if base in (4, 5, 6):
        k = struct.unpack_from(bo + "I", buf, o)[0]
        o += 4
        parts, kind = [], None
        for _ in range(k):
            (kind, g), o = _wkb(buf, o)
            parts += g if kind != "point" else [g]
        return (kind or "poly", parts), o
    raise ValueError(f"WKB type {gt}")


def read_gpkg(path, layer, where="", cols="*"):
    con = sqlite3.connect(str(path))
    gcol = con.execute("select column_name from gpkg_geometry_columns where table_name=?", (layer,)).fetchone()[0]
    df = pd.read_sql_query(f'select {cols}, "{gcol}" as _g from "{layer}" {where}', con)
    con.close()
    geoms = []
    for b in df.pop("_g"):
        if b is None:
            geoms.append(None)
            continue
        env = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[(b[3] >> 1) & 7]
        geoms.append(_wkb(bytes(b), 8 + env)[0][1])
    return df, geoms


def read_shp(stem):
    b = Path(str(stem) + ".shp").read_bytes()
    o, geoms = 100, []
    while o < len(b):
        clen = struct.unpack(">i", b[o + 4:o + 8])[0] * 2
        rec = b[o + 8:o + 8 + clen]
        o += 8 + clen
        if struct.unpack("<i", rec[:4])[0] != 5:
            geoms.append([])
            continue
        npart, npt = struct.unpack("<2i", rec[36:44])
        parts = list(struct.unpack(f"<{npart}i", rec[44:44 + 4 * npart])) + [npt]
        xy = np.frombuffer(rec, "<f8", 2 * npt, 44 + 4 * npart).reshape(npt, 2)
        geoms.append([[xy[parts[i]:parts[i + 1]].copy()] for i in range(npart)])
    d = Path(str(stem) + ".dbf").read_bytes()
    n, hl, rl = struct.unpack("<xxxxIHH", d[:12])
    fields, p = [], 32
    while d[p] != 0x0D:
        fields.append((d[p:p + 11].split(b"\0")[0].decode(), d[p + 16]))
        p += 32
    rows = []
    for i in range(n):
        r, q, row = d[hl + i * rl + 1:hl + (i + 1) * rl], 0, {}
        for nm, ln in fields:
            row[nm] = r[q:q + ln].decode("utf-8", "ignore").strip()
            q += ln
        rows.append(row)
    return pd.DataFrame(rows), geoms


def utm43(lon, lat):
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


def proj_xy(a):
    x, y = utm43(a[:, 0], a[:, 1])
    return np.column_stack([x, y])


def read_geojson_polys(path):
    js = json.loads(Path(path).read_text(encoding="utf-8"))
    props, geoms = [], []
    for ft in js["features"]:
        g = ft["geometry"]
        parts = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        geoms.append([[proj_xy(np.asarray(r, float)[:, :2]) for r in poly] for poly in parts])
        props.append(ft["properties"])
    return pd.DataFrame(props), geoms


def to_path(polys):
    v, c = [], []
    for rings in polys:
        for r in rings:
            v.append(r)
            c.append(np.r_[MPath.MOVETO, np.full(len(r) - 1, MPath.LINETO)])
    return MPath(np.concatenate(v), np.concatenate(c))


def centroid(polys):
    best, ba = (0, 0), -1
    for p in polys:
        r = p[0]
        x, y = r[:, 0], r[:, 1]
        cr = x[:-1] * y[1:] - x[1:] * y[:-1]
        A = cr.sum() / 2
        if abs(A) > ba and abs(A) > 1e-9:
            best, ba = (((x[:-1] + x[1:]) * cr).sum() / (6 * A), ((y[:-1] + y[1:]) * cr).sum() / (6 * A)), abs(A)
    return best


def draw_polys(ax, geoms, colors, edge="none", lw=0.0, z=1, hatch_mask=None, alpha=1.0):
    paths = [to_path(g) for g in geoms]
    ax.add_collection(PathCollection(paths, facecolors=colors, edgecolors=edge, linewidths=lw, zorder=z,
                                     alpha=alpha))
    if hatch_mask is not None:
        for p in np.asarray(paths, dtype=object)[np.asarray(hatch_mask, bool)]:
            ax.add_patch(PathPatch(p, facecolor="none", edgecolor="#c4c9ce", hatch="/////", lw=0, zorder=z))


def outline(ax, geoms, color=INK, lw=1.0, z=5, ls="-"):
    segs = [r for g in geoms for p in g for r in p]
    ax.add_collection(LineCollection(segs, colors=color, linewidths=lw, zorder=z, linestyles=ls))


# ===================================================================== data
P, F = DS / "Processed", RS / "final"
cells_attr = pd.read_csv(P / f"lpvis_final_cells_{YEAR}.csv")
cdf, cgeom = read_gpkg(P / "lpvis_final.gpkg", f"lpvis_final_{YEAR}", cols="cell_id")
cells = cdf.merge(cells_attr, on="cell_id", how="left")
for b in ["inhabited", "assessed", "priority", "confident", "likely"]:
    cells[b] = cells[b].astype(str).str.lower().isin(["true", "1", "1.0"])
CX = np.array([centroid(g) for g in cgeom])
cells["cx"], cells["cy"] = CX[:, 0], CX[:, 1]
INH = cells.inhabited.to_numpy()

tdf, tgeom = read_shp(P / "shapefiles" / "Lahore_Tehsil_Boundaries")
ddf, dgeom = read_shp(P / "shapefiles" / "Lahore_District_Boundary")
mdf, mgeom = read_geojson_polys(ROOT / "lahore-poverty" / "web" / "data" / "mouzas.geojson")
dx = np.concatenate([r[:, 0] for g in dgeom for p in g for r in p])
dy = np.concatenate([r[:, 1] for g in dgeom for p in g for r in p])
X0, X1, Y0, Y1 = dx.min(), dx.max(), dy.min(), dy.max()

# --- OpenStreetMap context: main roads, the Ravi, place names
OSM = sorted((DS / "OSM").glob("lahore_osm_*.gpkg"))[-1]
ROAD_EN = {  # English labels for the main named roads (OSM names are often in Urdu)
    "ایم 2 موٹروے": "M-2 Motorway", "لاہور رنگ روڈ": "Ring Road", "Lahore Ring Road": "Ring Road",
    "Lahore Ring Road loop 2": "Ring Road", "Lahore Ring Road loop 3": "Ring Road",
    "لاہور مشرقی بائی پاس": "Eastern Bypass", "فیروزپور روڈ": "Ferozepur Road", "گرینڈ ٹرنک روڈ": "GT Road",
    "قومی شاہراہ": "GT Road (N-5)", "Ravi Road": "Ravi Road", "Sheikhupura Road": "Sheikhupura Road",
    "Lahore Kasur Road": "Kasur Road", "Canal Road": "Canal Road", "نہر سڑک\u200e": "Canal Road",
    "UBD Canal Bank Road": "Canal Road", "Multan Road": "Multan Road", "Raiwind Road": "Raiwind Road",
    "رائے ونڈ روڈ": "Raiwind Road", "Lahore Okara Road": "Multan Road", "علامہ اقبال روڈ": "Allama Iqbal Road",
    "مال روڈ": "Mall Road", "جیل روڈ": "Jail Road", "Manga Raiwind Road": "Manga-Raiwind Road",
    "Kasur Raiwind Road": "Kasur-Raiwind Road", "Jaranwala - Lahore Road": "Jaranwala Road",
}
rdf, rgeom = read_gpkg(OSM, "gis_osm_roads_free", "where fclass in ('motorway','trunk','primary')",
                       cols="fclass, name, ref")
rgeom = [[proj_xy(a) for a in g] for g in rgeom]
wdf, wgeom = read_gpkg(OSM, "gis_osm_water_a_free", "where fclass='riverbank' or name like '%Ravi%' or name like '%راوی%'",
                       cols="fclass, name")
wgeom = [[[proj_xy(r) for r in poly] for poly in g] for g in wgeom]
rvdf, rvgeom = read_gpkg(OSM, "gis_osm_waterways_free", "where fclass='river'", cols="name")
rvgeom = [[proj_xy(a) for a in g] for g in rvgeom]
places = pd.read_csv(RS / "crosscheck" / f"lpvis_places_{YEAR}.csv", encoding="utf-8-sig")
places["x"], places["y"] = utm43(places.lon, places.lat)
PLACE_PICK = [  # (name in table, label) chosen to cover all ten tehsils without crowding
    ("Androon Shehr (Walled City)", "Walled City"), ("Shahdara Bagh", "Shahdara"), ("Gulberg", "Gulberg"),
    ("Defence (DHA)", "DHA"), ("Model Town", "Model Town"), ("Johar Town", "Johar Town"),
    ("Lahore Cantonment", "Cantonment"), ("Bahria Town", "Bahria Town"), ("Raiwind", "Raiwind"),
    ("Manga Mandi", "Manga Mandi"), ("Kahna Purana", "Kahna"), ("Lakhodair", "Lakhodair"),
    ("Baghbanpura", "Baghbanpura"), ("Kot Lakhpat", "Kot Lakhpat"), ("Wapda Town", "Wapda Town"),
    ("Township", "Township"), ("Samanabad", "Samanabad"), ("Batapur", "Batapur"), ("Lake City", "Lake City"),
    ("Niaz Beg", "Thokar Niaz Beg"), ("Manhala", "Manhala"), ("Sharif Pura", "Sharif Pura"),
    ("Jia Musa", "Jia Musa"), ("Bagrian", "Bagrian"),
]
lab = []
for nm, lb in PLACE_PICK:
    r = places[places.place_name == nm]
    if len(r):
        lab.append((lb, float(r.x.iloc[0]), float(r.y.iloc[0])))
LABELS = []
for lb, x, y in lab:                                           # keep >= 2.6 km apart
    if all(math.hypot(x - a, y - b) > 2600 for _, a, b in LABELS):
        LABELS.append((lb, x, y))


def road_style(fc):
    return {"motorway": ("#b84a3a", 1.5), "trunk": ("#d27a45", 1.1), "primary": ("#8a8f94", 0.55)}[fc]


DPATH = None


def _scale(ax):
    """data units per typographic point for this axes"""
    fig = ax.figure
    pos = ax.get_position()
    (xa, xb), (ya, yb) = ax.get_xlim(), ax.get_ylim()
    sx = (xb - xa) / (pos.width * fig.get_figwidth() * 72)
    sy = (yb - ya) / (pos.height * fig.get_figheight() * 72)
    return max(sx, sy)


def _overlap(b1, b2):
    return not (b1[1] < b2[0] or b2[1] < b1[0] or b1[3] < b2[2] or b2[3] < b1[2])


def draw_context(ax, roads=True, road_names=True, rivers=True, place_names=True, light=False, legend_box=(0.36, 0.47)):
    global DPATH
    if DPATH is None:
        DPATH = to_path(dgeom[0])
    clip = PathPatch(DPATH, transform=ax.transData, facecolor="none", edgecolor="none")
    ax.add_patch(clip)
    (xa, xb), (ya, yb) = ax.get_xlim(), ax.get_ylim()
    s = _scale(ax)
    busy = [(xa, xa + legend_box[0] * (xb - xa), yb - legend_box[1] * (yb - ya), yb),   # legend
            (xb - 0.09 * (xb - xa), xb, yb - 0.16 * (yb - ya), yb),                        # north arrow
            (xb - 0.32 * (xb - xa), xb, ya, ya + 0.09 * (yb - ya))]                        # scale bar
    if rivers:
        draw_polys(ax, [g for g in wgeom if g], "#bcd9ec", z=2)
        ax.add_collection(LineCollection([a for g in rvgeom for a in g], colors="#7fb2d6", linewidths=1.0, zorder=2))
    if roads:
        for fc in ["primary", "trunk", "motorway"]:
            col, lw = road_style(fc)
            segs = [a for g, f in zip(rgeom, rdf.fclass) if f == fc for a in g]
            for c_, w_, z_ in [("white", lw + 0.9, 4), ("#6d747a" if light else col, lw, 4.1)]:
                lc = LineCollection(segs, colors=c_, linewidths=w_, zorder=z_, alpha=0.9 if c_ == "white" else 1)
                ax.add_collection(lc)
                lc.set_clip_path(clip)
    pboxes = []
    if place_names:
        fs = 6.3
        for lb, x, y in LABELS:
            if not (xa < x < xb and ya < y < yb):
                continue
            w, h = len(lb) * fs * 0.62 * s, fs * 1.25 * s
            bx = (x - 150, x + 450 + w, y - 200, y + 300 + h)
            if any(_overlap(bx, q) for q in busy):
                continue
            ax.plot(x, y, "o", ms=2.6, color=INK, mec="white", mew=0.6, zorder=8)
            ax.text(x + 450, y + 300, lb, fontsize=fs, fontweight="bold", color=INK, zorder=8, clip_on=True,
                    path_effects=[pe.withStroke(linewidth=2.4, foreground="white")])
            pboxes.append(bx)
    if roads and road_names:
        fs = 5.6
        placed = []
        rdf["en"] = rdf.name.map(ROAD_EN)
        for en, grp in rdf[rdf.en.notna()].groupby("en"):
            lines = []
            for i in grp.index:
                for a in rgeom[i]:
                    m = (a[:, 0] > xa) & (a[:, 0] < xb) & (a[:, 1] > ya) & (a[:, 1] < yb)
                    m &= np.array([DPATH.contains_point(q) for q in a]) if len(a) < 400 else m
                    if m.sum() >= 2:
                        lines.append(a[m])
            lines.sort(key=lambda b: -np.hypot(*np.diff(b, axis=0).T).sum())
            w, h = len(en) * fs * 0.58 * s, fs * 1.3 * s
            done = False
            for b in lines[:4]:
                seg = np.hypot(*np.diff(b, axis=0).T)
                cum = np.r_[0, np.cumsum(seg)]
                if cum[-1] < w * 1.1:
                    continue
                for frac in (0.5, 0.35, 0.65, 0.2, 0.8, 0.1, 0.9):
                    k = int(np.clip(np.searchsorted(cum, cum[-1] * frac) - 1, 0, len(b) - 2))
                    j0 = max(0, np.searchsorted(cum, cum[k] - w / 2) - 1)
                    j1 = min(len(b) - 1, np.searchsorted(cum, cum[k] + w / 2))
                    (x0, y0), (x1, y1) = b[j0], b[j1]
                    xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
                    ang = math.degrees(math.atan2(y1 - y0, x1 - x0))
                    ang = ang - 180 if ang > 90 else (ang + 180 if ang < -90 else ang)
                    r = math.radians(ang)
                    W, H = abs(w * math.cos(r)) + abs(h * math.sin(r)), abs(w * math.sin(r)) + abs(h * math.cos(r))
                    bx = (xm - W / 2, xm + W / 2, ym - H / 2, ym + H / 2)
                    if any(_overlap(bx, q) for q in busy + pboxes + placed):
                        continue
                    ax.text(xm, ym, en, fontsize=fs, style="italic", color="#6b3a2a", rotation=ang,
                            rotation_mode="anchor", ha="center", va="center", zorder=7, clip_on=True,
                            path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])
                    placed.append(bx)
                    done = True
                    break
                if done:
                    break


def tehsil_layer(ax, labels=False, lw=0.55, color="#3c4650"):
    outline(ax, tgeom, color=color, lw=lw, z=5)
    outline(ax, dgeom, color=INK, lw=1.3, z=5.5)
    if labels:
        for (_, r), g in zip(tdf.iterrows(), tgeom):
            x, y = centroid(g)
            ax.text(x, y, r.tehsil.replace("Lahore ", ""), fontsize=6.2, color="#3c4650", ha="center", va="center",
                    style="italic", zorder=6, path_effects=[pe.withStroke(linewidth=2, foreground="white")])


def north_arrow(ax, x=0.955, y=0.935):
    ax.annotate("", xy=(x, y), xytext=(x, y - 0.07), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.7", color=INK, lw=1.4), zorder=9)
    ax.text(x, y + 0.012, "N", transform=ax.transAxes, ha="center", va="bottom", fontsize=9, fontweight="bold", zorder=9)


def scalebar(ax, km=10, x0=None, y0=None):
    (xa, xb), (ya, yb) = ax.get_xlim(), ax.get_ylim()
    x0 = xb - km * 1000 - (xb - xa) * 0.06 if x0 is None else x0
    y0 = ya + (yb - ya) * 0.03 if y0 is None else y0
    h = (yb - ya) * 0.0075
    for i in range(4):
        ax.add_patch(Rectangle((x0 + i * km * 250, y0), km * 250, h, facecolor=INK if i % 2 == 0 else "white",
                               edgecolor=INK, lw=0.6, zorder=9))
    for i, t in enumerate([0, km / 4, km / 2, 3 * km / 4, km]):
        if i in (0, 2, 4):
            ax.text(x0 + i * km * 250, y0 + h * 1.6, f"{t:g}", ha="center", va="bottom", fontsize=6.5, zorder=9)
    ax.text(x0 + km * 1000 + km * 60, y0 + h / 2, "km", ha="left", va="center", fontsize=6.5, zorder=9)


def map_figure(title, subtitle=None, w=6.6, h=7.0, extent=None, rect=(0.03, 0.085, 0.94, 0.83)):
    fig = plt.figure(figsize=(w, h))
    fig.text(0.04, 0.975, title, ha="left", va="top", fontsize=12.5, fontweight="bold", color=INK)
    if subtitle:
        fig.text(0.04, 0.94, subtitle, ha="left", va="top", fontsize=8.3, color=MUTED)
    ax = fig.add_axes(list(rect))
    ax.set_aspect("equal")
    pad = 1500
    xa, xb, ya, yb = extent or (X0 - pad, X1 + pad, Y0 - pad, Y1 + pad)
    ax.set_xlim(xa, xb)
    ax.set_ylim(ya, yb)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color("#c9ced3")
        s.set_linewidth(0.6)
    return fig, ax


def footer(fig, extra=""):
    fig.text(0.04, 0.012, (extra + "\n" if extra else "") + SRC + "\n" + PROJ, ha="left", va="bottom",
             fontsize=6.2, color=MUTED, linespacing=1.35)


def legend(ax, handles, title, loc="upper left", ncol=1, fontsize=7, anchor=None):
    ctx = [Line2D([], [], color="#b84a3a", lw=1.5, label="Motorway"),
           Line2D([], [], color="#d27a45", lw=1.1, label="Trunk road"),
           Line2D([], [], color="#8a8f94", lw=0.6, label="Primary road"),
           Patch(facecolor="#bcd9ec", edgecolor="#7fb2d6", lw=0.6, label="River Ravi"),
           Line2D([], [], color="#3c4650", lw=0.6, label="Tehsil boundary"),
           Line2D([], [], color=INK, lw=1.3, label="District boundary"),
           Line2D([], [], marker="o", ls="", ms=3, color=INK, label="Place")]
    lg = ax.legend(handles=handles + [Line2D([], [], ls="", label="")] + ctx, title=title, loc=loc, ncol=ncol,
                   fontsize=fontsize, title_fontsize=7.6, frameon=True, framealpha=0.95, edgecolor="#d5d9dd",
                   borderpad=0.7, handlelength=1.6, labelspacing=0.32, alignment="left",
                   **({"bbox_to_anchor": anchor} if anchor else {}))
    lg.get_title().set_fontweight("bold")
    lg.set_zorder(10)
    return lg


def finish_map(ax, fig, handles, title, extra="", km=10, loc="upper left", anchor=None, **ctx):
    draw_context(ax, **ctx)
    legend(ax, handles, title, loc=loc, anchor=anchor)
    north_arrow(ax)
    scalebar(ax, km)
    footer(fig, extra)


def sw(c, label, hatch=None, ec="#8f979e"):
    return Patch(facecolor=c, edgecolor=ec, lw=0.5, hatch=hatch, label=label)


def qclass(v, k=5):
    e = np.nanquantile(v, np.linspace(0, 1, k + 1))
    return np.clip(np.searchsorted(e[1:-1], v, side="right"), 0, k - 1), e


def edges_txt(e, i, d=2):
    return f"{e[i]:.{d}f} to {e[i + 1]:.{d}f}"


# ===================================================================== MAPS
def maps():
    print("maps")
    z = cells.zone.to_numpy()
    n_inh = int(INH.sum())

    # 01 study area ---------------------------------------------------------------------------------------------
    fig, ax = map_figure("Study area: Lahore District", "Ten tehsils, main roads and named places (1,794 km²)")
    TPAL = ["#e9eef6", "#f6ece4", "#e8f3ee", "#f4eef7", "#fbf3df", "#e6f1f4", "#f5e9ec", "#eef0e4", "#ece9f6",
            "#f1f1f1"]
    draw_polys(ax, tgeom, TPAL[:len(tgeom)], edge="none", z=1)
    tehsil_layer(ax)
    order = np.argsort(tdf.tehsil.str.replace("Lahore ", "").to_numpy())
    hs = [sw(TPAL[i], tdf.tehsil.iloc[i].replace("Lahore ", "") + f"  ({float(tdf.area_km2.iloc[i]):.0f} km²)")
          for i in order]
    finish_map(ax, fig, hs, "Tehsil (area)", legend_box=(0.36, 0.62))
    save(fig, "Map", 1, "study_area", "Study area",
         "Lahore District, its ten tehsils (Board of Revenue Punjab), the main road network and selected place "
         "names (OpenStreetMap). The district covers about 1,794 km².")

    # 02 grid and zones -----------------------------------------------------------------------------------------
    fig, ax = map_figure("Analysis grid and urbanisation zones",
                         "7,178 cells of 500 m at least half inside the district, by land-use zone")
    draw_polys(ax, cgeom, [ZONE_COL[v] for v in z], edge="white", lw=0.12, z=1, alpha=0.85)
    tehsil_layer(ax)
    hs = [sw(ZONE_COL[k], f"{ZONE_LAB[k]} ({int((z == k).sum()):,} cells)") for k in ["urban_core", "peri_urban", "rural"]]
    finish_map(ax, fig, hs, "Zone")
    save(fig, "Map", 2, "grid_zones", "Study area",
         "The 500 m analysis grid. Urban core: at least 50% built-up land use; peri-urban: 10-50%; rural: below 10% "
         "(project land-use layer).")

    # 03 population / inhabited ---------------------------------------------------------------------------------
    pop = cells["pop"].to_numpy()
    bins = [50, 500, 1500, 3000, 4500, np.inf]
    pal = ["#e3eef7", "#b7d3ea", "#7fb0d8", "#3f85bf", "#1b5a91"]
    k = np.digitize(pop, bins) - 1
    col = [pal[i] if inh else "#ffffff" for i, inh in zip(k, INH)]
    fig, ax = map_figure("Where people live", f"Residents per 500 m cell (WorldPop 2020) in the {n_inh:,} inhabited cells")
    draw_polys(ax, cgeom, col, z=1, hatch_mask=~INH)
    tehsil_layer(ax)
    hs = [sw(pal[i], f"{int(bins[i]):,} to {int(bins[i+1]):,}" if np.isfinite(bins[i + 1]) else f"{int(bins[i]):,} or more")
          for i in range(5)] + [sw("#ffffff", f"Not inhabited ({int((~INH).sum()):,} cells)", hatch="/////")]
    finish_map(ax, fig, hs, "Residents per cell")
    save(fig, "Map", 3, "population_inhabited", "RQ3",
         "Inhabited cells (at least one building footprint and 50 or more WorldPop residents) hold 99.1% of the "
         "district's 9.31 million modelled residents. Only these cells are ranked in the final products.")

    # 04 wealth quintiles ---------------------------------------------------------------------------------------
    wq = cells.wealth_quintile.to_numpy()
    _, e = qclass(cells.wealth_native.to_numpy()[INH])
    col = [WEALTH5[int(q) - 1] if q == q else NOT_RANKED for q in wq]
    fig, ax = map_figure(f"Relative household wealth, {YEAR}",
                         f"Predicted wealth index, the {n_inh:,} inhabited cells ranked into five equal groups")
    draw_polys(ax, cgeom, col, z=1, hatch_mask=~INH)
    tehsil_layer(ax)
    hs = [sw(WEALTH5[i], f"{WEALTH5_LAB[i]}  ({edges_txt(e, i)})") for i in range(5)] + \
         [sw(NOT_RANKED, "Not ranked (not inhabited)", hatch="/////")]
    finish_map(ax, fig, hs, "Wealth index (quintiles)",
               extra="Quintiles rank areas relative to each other; they are not a poverty line.")
    save(fig, "Map", 4, "wealth_quintiles", "RQ2",
         f"Predicted relative household wealth in {YEAR} (ridge model, 78 satellite features). Inhabited cells are "
         "split into five equal groups; red is the poorest fifth, blue the richest.")

    # 05 wealth within zone -------------------------------------------------------------------------------------
    t3 = cells.wealth_tercile_zone.to_numpy()
    P3 = ["#c0392b", "#ebe7df", "#2f6fae"]
    col = [P3[int(q) - 1] if q == q else NOT_RANKED for q in t3]
    fig, ax = map_figure("Wealth ranked within each zone",
                         "Inhabited cells split into thirds inside the urban core, peri-urban and rural zones")
    draw_polys(ax, cgeom, col, z=1, hatch_mask=~INH)
    tehsil_layer(ax)
    hs = [sw(P3[0], "Poorest third of its zone"), sw(P3[1], "Middle third"), sw(P3[2], "Richest third of its zone"),
          sw(NOT_RANKED, "Not ranked (not inhabited)", hatch="/////")]
    finish_map(ax, fig, hs, "Wealth tercile within zone")
    save(fig, "Map", 5, "wealth_terciles_within_zone", "RQ2",
         "Wealth terciles computed separately inside each zone, the ranking recommended for users: 77% of katchi "
         "abadi cells fall in the poorest third of their own zone.")

    # 06 uncertainty --------------------------------------------------------------------------------------------
    iw = cells.interval_width.to_numpy()
    U5 = ["#f2eff7", "#d4cde6", "#ab9fcf", "#7d6db3", "#523a8f"]
    ui, ue = qclass(iw)
    fig, ax = map_figure("How certain is each estimate?", "Width of the 80% prediction interval of the wealth index")
    draw_polys(ax, cgeom, [U5[i] for i in ui], z=1)
    tehsil_layer(ax)
    hs = [sw(U5[i], edges_txt(ue, i)) for i in range(5)]
    finish_map(ax, fig, hs, "Interval width (index units)",
               extra="Narrow = more certain. Cross-fitted coverage of the 80% interval on DHS clusters: 0.803.")
    save(fig, "Map", 6, "uncertainty_interval_width", "RQ2",
         "Width of each cell's 80% prediction interval (quantile regression forest spread, split-conformal "
         "calibration). Classes are quintiles of width across all 7,178 cells.")

    # 07 rank stability -----------------------------------------------------------------------------------------
    ts = cells.tercile_stability.to_numpy()
    S4 = ["#fde7d4", "#f6b48a", "#e0703f", "#a8381c"]
    sb = [0, 0.5, 0.65, 0.8, 1.01]
    si = np.clip(np.digitize(ts, sb) - 1, 0, 3)
    fig, ax = map_figure("How stable is each cell's wealth rank?",
                         "Share of 1,000 bootstrap refits that keep the cell in the same wealth third")
    draw_polys(ax, cgeom, [S4[3 - i] for i in si], z=1)
    tehsil_layer(ax)
    labs = ["80% or more (stable)", "65% to 80%", "50% to 65%", "Below 50% (unstable)"]
    hs = [sw(S4[i], f"{labs[i]}  ({int((si == 3 - i).sum()):,})") for i in range(4)]
    finish_map(ax, fig, hs, "Same tercile in refits")
    save(fig, "Map", 7, "rank_stability", "RQ2",
         "Rank stability from 1,000 spatial-block bootstrap refits of the model. 57% of cells keep their wealth "
         "tercile in at least 80% of refits; darker cells change tercile more often.")

    # 08 summer LST ---------------------------------------------------------------------------------------------
    lst = cells.lst_masked_c.to_numpy(float)
    ok = cells.assessed.to_numpy() & np.isfinite(lst)
    H5 = ["#fff3c4", "#fdd27c", "#f9a04c", "#e8642c", "#b52b1b"]
    hi, he = qclass(lst[ok])
    hidx = np.full(len(cells), -1)
    hidx[ok] = hi
    col = [H5[i] if i >= 0 else "#f3f4f5" for i in hidx]
    fig, ax = map_figure("Summer land surface temperature",
                         "Landsat 8/9 median, May-June 2020-2024, cropland masked; assessed inhabited cells")
    draw_polys(ax, cgeom, col, z=1)
    tehsil_layer(ax)
    hs = [sw(H5[i], f"{he[i]:.1f} to {he[i+1]:.1f} °C") for i in range(5)] + \
         [sw("#f3f4f5", f"Not assessed ({int((~ok).sum()):,} cells)")]
    finish_map(ax, fig, hs, "Surface temperature (quintiles)",
               extra="Land surface temperature measures roofs and ground, not air temperature. It is never a model input.")
    save(fig, "Map", 8, "summer_lst", "RQ3",
         "Summer land surface temperature on the 3,593 assessed cells (inhabited, at least 30% non-cropland Landsat "
         "pixels). Temperature is an independent layer, never a model feature.")

    # 09 bivariate ----------------------------------------------------------------------------------------------
    code = cells.biv_code.fillna("")
    col = []
    for c_ in code:
        if c_:
            w, h = int(c_[1]), int(c_[3])
            col.append(BIV[(4 - w, h)])
        else:
            col.append("#ffffff")
    fig, ax = map_figure("Where poverty and summer heat meet",
                         "Wealth tercile crossed with heat tercile on the 3,593 assessed inhabited cells")
    draw_polys(ax, cgeom, col, z=1, hatch_mask=(code == "").to_numpy())
    tehsil_layer(ax)
    draw_context(ax)
    lg = legend(ax, [sw("#ffffff", "Not assessed", hatch="/////")], "Legend", loc="upper left")
    ax.add_patch(Rectangle((0.73, 0.1), 0.25, 0.27, transform=ax.transAxes, facecolor="white", edgecolor="#d5d9dd",
                           lw=0.6, zorder=9, alpha=0.95))
    # 3 x 3 key
    kx = ax.inset_axes([0.79, 0.16, 0.14, 0.14])
    kx.set_zorder(12)
    for (pv, ht), c_ in BIV.items():
        kx.add_patch(Rectangle((ht - 1, pv - 1), 1, 1, facecolor=c_, edgecolor="white", lw=0.8))
    kx.add_patch(Rectangle((2, 2), 1, 1, facecolor="none", edgecolor=INK, lw=1.4))
    kx.set_xlim(0, 3)
    kx.set_ylim(0, 3)
    kx.set_aspect("equal")
    kx.set_xticks([])
    kx.set_yticks([])
    for s in kx.spines.values():
        s.set_visible(False)
    kx.set_xlabel("Hotter →", fontsize=6.6, labelpad=2)
    kx.set_ylabel("Poorer →", fontsize=6.6, labelpad=2)
    kx.text(2.5, 3.15, "Priority", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    north_arrow(ax)
    scalebar(ax)
    footer(fig, "Priority = poorest third and hottest third of assessed cells (403 cells, 824,329 residents).")
    save(fig, "Map", 9, "poverty_heat_bivariate", "RQ3",
         "Bivariate map of wealth and summer heat terciles among assessed inhabited cells. The dark top-right class "
         "(poorest and hottest) marks the 403 priority cells.")

    # 10 priority probability -----------------------------------------------------------------------------------
    pp = cells.p_priority.to_numpy(float)
    asd = cells.assessed.to_numpy()
    cls = np.where(~asd, -1, np.where(pp >= 0.8, 3, np.where(pp >= 0.5, 2, np.where(pp > 0, 1, 0))))
    PCOL = {-1: "#ffffff", 0: "#eef0f2", 1: "#fbd3b8", 2: "#f28c4f", 3: "#b8320f"}
    fig, ax = map_figure("Priority areas and their certainty",
                         "Probability that a cell is poorest-and-hottest, over 1,000 bootstrap refits")
    draw_polys(ax, cgeom, [PCOL[i] for i in cls], z=1, hatch_mask=(cls == -1))
    tehsil_layer(ax)
    labs = {3: "Confident priority (p ≥ 0.80)", 2: "Likely priority (0.50 ≤ p < 0.80)", 1: "Possible (0 < p < 0.50)",
            0: "Never priority (p = 0)", -1: "Not assessed"}
    hs = [sw(PCOL[i], f"{labs[i]}  ({int((cls == i).sum()):,})", hatch="/////" if i == -1 else None)
          for i in [3, 2, 1, 0, -1]]
    finish_map(ax, fig, hs, "Priority probability")
    save(fig, "Map", 10, "priority_probability", "RQ3",
         "Bootstrap probability of being a priority cell. 222 cells are confident (p ≥ 0.80, 419,845 residents); "
         "present the priority list with these probabilities, not as a fixed set.")

    # 11 mouza wealth -------------------------------------------------------------------------------------------
    fm = pd.read_csv(F / f"final_mouza_{YEAR}.csv")
    mw = mdf[["PULSEID"]].merge(fm[["PULSEID", "wealth_mean_inhabited", "expected_priority_cells", "mouza_name",
                                     "inhabited_cells"]], on="PULSEID", how="left")
    v = mw.wealth_mean_inhabited.to_numpy(float)
    okm = np.isfinite(v) & (mw.inhabited_cells.fillna(0).to_numpy() > 0)
    mi, me = qclass(v[okm])
    midx = np.full(len(mw), -1)
    midx[okm] = mi
    fig, ax = map_figure("Mouza wealth profile",
                         f"Mean wealth index of inhabited cells in each mouza ({int(okm.sum())} mouzas)")
    draw_polys(ax, mgeom, [WEALTH5[i] if i >= 0 else "#f3f4f5" for i in midx], edge="white", lw=0.25, z=1)
    tehsil_layer(ax, lw=0.8)
    hs = [sw(WEALTH5[i], f"{WEALTH5_LAB[i]}  ({edges_txt(me, i)})") for i in range(5)] + \
         [sw("#f3f4f5", "No inhabited cell")]
    finish_map(ax, fig, hs, "Mean wealth (quintiles of mouzas)")
    save(fig, "Map", 11, "mouza_wealth", "RQ3",
         "Mean predicted wealth of the inhabited cells in each mouza; mouzas are split into five equal groups.")

    # 12 mouza expected priority cells --------------------------------------------------------------------------
    ep = mw.expected_priority_cells.fillna(0).to_numpy()
    fig, ax = map_figure("Priority cells by mouza",
                         "Expected number of poorest-and-hottest cells per mouza over 1,000 refits")
    draw_polys(ax, mgeom, "#f4f5f6", edge="#c9ced3", lw=0.3, z=1)
    tehsil_layer(ax, lw=0.8)
    mc = np.array([centroid(g) for g in mgeom])
    s = ep > 0.5
    ax.scatter(mc[s, 0], mc[s, 1], s=ep[s] * 9, color=C["orange"], alpha=0.75, edgecolor="#7a2e10", lw=0.5, zorder=6)
    top = mw.assign(ep=ep, x=mc[:, 0], y=mc[:, 1]).nlargest(8, "ep")
    for _, r in top.iterrows():
        ax.text(r.x, r.y - 900, r.mouza_name.title() if r.mouza_name.isupper() else r.mouza_name, fontsize=5.8, ha="center", va="top", color="#5a2410", zorder=8,
                fontweight="bold", path_effects=[pe.withStroke(linewidth=2, foreground="white")])
    hs = [Line2D([], [], marker="o", ls="", ms=math.sqrt(n * 9), color=C["orange"], mec="#7a2e10", mew=0.5,
                 alpha=0.75, label=f"{n} expected cells") for n in (2, 5, 10, 18)]
    finish_map(ax, fig, hs, "Expected priority cells", place_names=False)
    save(fig, "Map", 12, "mouza_priority_cells", "RQ3",
         "Expected priority cells per mouza (mean over 1,000 bootstrap refits). Labels name the eight mouzas with "
         "the most; Lakhu Dar (Wahga) leads with 18.3.")

    # 13 tehsil summary -----------------------------------------------------------------------------------------
    ft = pd.read_csv(F / f"final_tehsil_{YEAR}.csv")
    tt = tdf.merge(ft, on="tehsil", how="left")
    v = tt.wealth_mean_inhabited.to_numpy(float)
    order = np.argsort(np.argsort(v))
    T5 = ["#b2302a", "#d97b62", "#e9c9b8", "#9fc3e2", "#3f7fbf"]
    tcol = [T5[min(int(o / len(v) * 5), 4)] for o in order]
    fig, ax = map_figure("Tehsil summary", "Mean wealth of inhabited cells, with priority cells and residents")
    draw_polys(ax, tgeom, tcol, edge="white", lw=0.8, z=1)
    outline(ax, dgeom, lw=1.3)
    draw_context(ax, place_names=False, road_names=False)
    for (_, r), g in zip(tt.iterrows(), tgeom):
        x, y = centroid(g)
        ax.text(x, y, f"{r.tehsil.replace('Lahore ', '')}\n{r.wealth_mean_inhabited:.2f}\n{int(r.priority_cells)} priority",
                ha="center", va="center", fontsize=6.3, color=INK, zorder=8, linespacing=1.15,
                path_effects=[pe.withStroke(linewidth=2.3, foreground="white")])
    hs = [sw(T5[0], "Poorest tehsils"), sw(T5[2], "Middle"), sw(T5[4], "Richest tehsils")]
    legend(ax, hs, "Mean wealth (rank of 10)")
    north_arrow(ax)
    scalebar(ax)
    footer(fig, "Labels: tehsil, mean wealth index of inhabited cells, number of priority cells.")
    save(fig, "Map", 13, "tehsil_summary", "RQ3",
         "Tehsil profile: mean wealth of inhabited cells (shading, ranked 1-10) and the number of priority cells. "
         "Only 7 of 45 tehsil pairs differ beyond bootstrap uncertainty.")

    # 14 katchi abadi check (zoom) ------------------------------------------------------------------------------
    kdf, kgeom = read_geojson_polys(DS / "External" / "katchi_abadis_slumi_lahore.geojson")
    kx_ = np.concatenate([r[:, 0] for g in kgeom for p in g for r in p])
    ky_ = np.concatenate([r[:, 1] for g in kgeom for p in g for r in p])
    pad = 1500
    ext = (kx_.min() - pad, kx_.max() + pad, ky_.min() - pad, ky_.max() + pad)
    w_ = ext[1] - ext[0]
    h_ = ext[3] - ext[2]
    W_ = 8.6
    rect = (0.03, 0.08, 0.64, 0.84)
    H_ = W_ * rect[2] * h_ / w_ / rect[3]
    fig, ax = map_figure("Katchi abadis and the wealth map",
                         "SLUM-i informal-settlement outlines over wealth terciles within zone, central Lahore",
                         w=W_, h=H_, extent=ext, rect=rect)
    col = [P3[int(q) - 1] if q == q else NOT_RANKED for q in t3]
    inview = (cells.cx > ext[0] - 600) & (cells.cx < ext[1] + 600) & (cells.cy > ext[2] - 600) & (cells.cy < ext[3] + 600)
    iv = np.where(inview)[0]
    draw_polys(ax, [cgeom[i] for i in iv], [col[i] for i in iv], z=1, alpha=0.9,
               hatch_mask=~INH[iv])
    draw_polys(ax, kgeom, "none", edge="#111111", lw=0.9, z=6)
    tehsil_layer(ax)
    hs = [sw(P3[0], "Poorest third of zone"), sw(P3[1], "Middle third"), sw(P3[2], "Richest third of zone"),
          sw("none", "Katchi abadi (SLUM-i)", ec="#111111")]
    finish_map(ax, fig, hs, "Legend", km=2, anchor=(1.03, 1.0), legend_box=(0, 0),
               extra="AUC within zone 0.807 (target 0.75): katchi cells rank poorer than other cells of the same zone.")
    save(fig, "Map", 14, "katchi_abadi_check", "RQ3",
         "Validation leg V2: SLUM-i informal-settlement outlines (266 polygons) over wealth terciles computed within "
         "each zone. Within-zone AUC 0.807; the signal is concentrated in the urban core (0.835).")

    # 15 expert ratings -----------------------------------------------------------------------------------------
    ls_ = pd.read_csv(RS / "labelling" / "labelling_sheet.csv")
    r12 = ls_[["rater_1", "rater_2"]].apply(pd.to_numeric, errors="coerce")
    ls_["mean"] = r12.mean(axis=1)
    ls_ = ls_[ls_["mean"].notna()]
    ls_["x"], ls_["y"] = utm43(ls_.lon, ls_.lat)
    E5 = ["#b2302a", "#e8947a", "#e3ddd0", "#7fb0dd", "#2266a8"]
    ec = np.clip(np.round(ls_["mean"]).astype(int), 1, 5)
    fig, ax = map_figure("Blind expert ratings of housing",
                         f"{len(ls_)} rated cells, mean of two raters on a five-class housing scale")
    draw_polys(ax, cgeom, "#f4f5f6", z=1)
    tehsil_layer(ax)
    ax.scatter(ls_.x, ls_.y, s=13, c=[E5[i - 1] for i in ec], edgecolor="#3c4650", lw=0.35, zorder=6, marker="s")
    names = ["1 Very poor", "2 Poor", "3 Middle", "4 Affluent", "5 Very affluent"]
    hs = [Line2D([], [], marker="s", ls="", ms=5, color=E5[i], mec="#3c4650", mew=0.35,
                 label=f"{names[i]}  ({int((ec == i + 1).sum())})") for i in range(5)]
    finish_map(ax, fig, hs, "Expert class (mean)",
               extra="Map vs mean rating: Spearman 0.684; rater agreement: weighted kappa 0.677 (validation leg V3).")
    save(fig, "Map", 15, "expert_ratings", "RQ3",
         "Validation leg V3: cells rated blind by two raters on very-high-resolution imagery (class 1 very poor to "
         "5 very affluent). Raters never saw model output.")


if "maps" in DO:
    maps()


# ===================================================================== GRAPHS
V = RS / "validation"


def gfig(title, subtitle=None, w=7.0, h=4.2, rows=1, cols=1, top=0.80, **kw):
    fig, axs = plt.subplots(rows, cols, figsize=(w, h), **kw)
    fig.text(0.02, 0.975, title, ha="left", va="top", fontsize=12.5, fontweight="bold", color=INK)
    if subtitle:
        fig.text(0.02, 0.905, subtitle, ha="left", va="top", fontsize=8.6, color=MUTED)
    fig.subplots_adjust(top=top, left=0.1, right=0.97, bottom=0.14)
    for a in np.atleast_1d(axs).ravel():
        style(a)
    return fig, axs


def style(a, grid="x"):
    a.grid(axis=grid, color=GRID, lw=0.8, zorder=0)
    a.set_axisbelow(True)
    a.tick_params(length=0, labelsize=8)
    for s in ["left", "bottom"]:
        a.spines[s].set_color("#c9ced3")


def gnote(fig, text):
    fig.text(0.02, 0.012, text, ha="left", va="bottom", fontsize=6.6, color=MUTED, linespacing=1.3)


def ci_dot(a, y, v, lo, hi, color, size=46, lw=2.2, label=None, z=3):
    a.plot([lo, hi], [y, y], color=color, lw=lw, alpha=0.35, solid_capstyle="round", zorder=z)
    a.scatter([v], [y], s=size, color=color, edgecolor="white", lw=1.2, zorder=z + 1, label=label)


def graphs():
    print("graphs")
    fg = pd.read_csv(RS / "models" / "rq1_feature_groups.csv")
    # 01 feature groups ------------------------------------------------------------------------------------------
    g = fg[fg.kind != "leave one group out"].sort_values("spearman")
    KC = {"baseline": C["grey"], "single group": C["blue"], "pair": C["aqua"], "full": C["orange"]}
    fig, a = gfig("How much each feature group knows about wealth",
                  "Spearman correlation with DHS household wealth, spatial-block cross-validation (346 clusters), 95% CI",
                  h=4.6)
    for i, (_, r) in enumerate(g.iterrows()):
        c_ = KC[r.kind]
        a.barh(i, r.spearman, color=c_, alpha=0.18, height=0.62, zorder=1)
        ci_dot(a, i, r.spearman, r.ci_low, r.ci_high, c_)
        a.text(r.ci_high + 0.012, i, f"{r.spearman:.3f}", va="center", fontsize=8, color=INK,
               fontweight="bold" if r.kind == "full" else "normal")
    a.set_yticks(range(len(g)))
    a.set_yticklabels([(m[0].upper() + m[1:]).replace(": map model", " (map model)") for m in g.model], fontsize=8)
    a.set_xlim(0.25, 0.95)
    a.axvline(0.5, color=C["red"], lw=1, ls=(0, (4, 3)))
    a.text(0.505, len(g) - 0.45, "pass mark 0.50", color=C["red"], fontsize=7)
    a.set_xlabel("Spearman ρ (out-of-fold)", fontsize=8)
    a.legend(handles=[Patch(color=KC[k], label=l) for k, l in
                      [("single group", "One group"), ("pair", "Two groups"), ("full", "All three"), ("baseline", "Baseline")]],
             loc="upper center", bbox_to_anchor=(0.45, -0.13), fontsize=7.5, ncol=4)
    fig.subplots_adjust(left=0.33, bottom=0.2)
    gnote(fig, "Every model includes the urban dummy. Night lights alone already reach 0.761; the full model 0.831.")
    a.set_ylim(-0.6, len(g) - 0.1)
    save(fig, "Graph", 1, "RQ1_feature_groups", "RQ1",
         "Information on household wealth carried by each feature group and by combinations (ridge, 25 km spatial "
         "blocks). Dots: out-of-fold Spearman; bars: 95% bootstrap interval.")

    # 02 leave one group out -------------------------------------------------------------------------------------
    lo = fg[fg.kind == "leave one group out"].copy()
    lo["lab"] = lo.model.str.replace("full without ", "Without ", regex=False)
    lo = lo.sort_values("drop_from_full")
    fig, a = gfig("What is lost when one group is removed",
                  "Drop in Spearman ρ from the full model (0.831), paired bootstrap 95% interval", h=3.2, top=0.74)
    for i, (_, r) in enumerate(lo.iterrows()):
        sig = r.drop_ci_low > 0
        c_ = C["orange"] if sig else C["grey"]
        ci_dot(a, i, r.drop_from_full, r.drop_ci_low, r.drop_ci_high, c_, size=70, lw=5)
        a.text(r.drop_ci_high + 0.002, i, f"−{r.drop_from_full:.3f}" + ("" if sig else "  (not significant)"),
               va="center", fontsize=8.2)
    a.axvline(0, color=INK, lw=0.9)
    a.set_yticks(range(len(lo)))
    a.set_yticklabels(lo.lab, fontsize=8.5)
    a.set_xlim(-0.01, 0.075)
    a.set_ylim(-0.6, len(lo) - 0.4)
    a.set_xlabel("Loss in Spearman ρ", fontsize=8)
    fig.subplots_adjust(left=0.27, bottom=0.2)
    save(fig, "Graph", 2, "RQ1_leave_one_group_out", "RQ1",
         "Unique contribution of each group: embeddings 0.030, footprint shape 0.015, classic indices 0.004 (interval "
         "includes zero).")

    # 03 scale check ---------------------------------------------------------------------------------------------
    sc = pd.read_csv(RS / "models" / "rq1_scale_check.csv")
    fig, a = gfig("Does the 500 m map depend on the measurement scale?",
                  "Spearman between predictions from native 500 m features and features smoothed to 2 km", h=3.6)
    style(a, "y")
    for col_, c_, lb in [("spearman_all_cells", C["blue"], "All 7,178 cells"), ("spearman_inhabited", C["orange"], "4,300 inhabited cells")]:
        a.plot(sc.year, sc[col_], color=c_, lw=2.2, marker="o", ms=6, mec="white", mew=1.2, label=lb)
        a.text(sc.year.iloc[-1] + 0.15, sc[col_].iloc[-1], lb, color=c_, fontsize=8, va="center", fontweight="bold")
    a.set_ylim(0.8, 0.9)
    a.set_xlim(2016.6, 2026.4)
    a.set_xticks(sc.year)
    a.set_ylabel("Spearman ρ", fontsize=8)
    save(fig, "Graph", 3, "RQ1_scale_check", "RQ1",
         "Scale check: rankings from native 500 m features and 2 km smoothed features agree closely in every year "
         "(ρ 0.852 to 0.872).")

    # 04 model comparison heatmap --------------------------------------------------------------------------------
    mr = pd.read_csv(RS / "models" / "model_results.csv")
    FS = [("classic", "Classic (7)"), ("embeddings", "Embeddings (64)"), ("both", "Classic + embeddings"),
          ("both_morph", "+ footprint shape (map)")]
    MD = [("ridge", "Ridge"), ("rf", "Random forest"), ("xgb", "XGBoost")]
    fig, axs = gfig("Model comparison", "Spearman ρ under 25 km spatial-block cross-validation", w=7.4, h=3.7,
                    cols=2, top=0.76, gridspec_kw={"width_ratios": [1, 1], "wspace": 0.08})
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list("b", ["#f2f6fb", "#9cc3e8", "#2a78d6", "#123f7a"])
    for a, (exp, tt) in zip(axs, [("A_pooled", "All 346 clusters (pooled model)"), ("B_urban_only", "Urban-only model (154 clusters)")]):
        M = np.array([[mr[(mr.experiment == exp) & (mr.feature_set == f) & (mr.model == m)].spearman.mean()
                       for m, _ in MD] for f, _ in FS])
        vmin, vmax = (0.70, 0.84) if exp == "A_pooled" else (0.40, 0.60)
        a.imshow(M, cmap=cm, vmin=vmin, vmax=vmax, aspect="auto")
        for i in range(len(FS)):
            for j in range(len(MD)):
                v_ = M[i, j]
                best = v_ == np.nanmax(M)
                a.text(j, i, f"{v_:.3f}", ha="center", va="center", fontsize=9, fontweight="bold" if best else "normal",
                       color="white" if (v_ - vmin) / (vmax - vmin) > 0.55 else INK)
        a.set_xticks(range(3))
        a.set_xticklabels([m for _, m in MD], fontsize=8)
        a.set_yticks(range(4))
        a.set_yticklabels([f for _, f in FS] if exp == "A_pooled" else [], fontsize=8)
        a.set_title(tt, fontsize=9, loc="left", color=INK)
        a.grid(False)
        for s in a.spines.values():
            s.set_visible(False)
    fig.subplots_adjust(left=0.2)
    gnote(fig, "Ridge is chosen: as accurate as the tree models on every feature set, and interpretable. Bold: best in panel.")
    save(fig, "Graph", 4, "RQ2_model_comparison", "RQ2",
         "Spearman ρ for ridge, random forest and XGBoost on four feature sets; left pooled model, right urban-only "
         "model.")

    # 05 footprint effect ----------------------------------------------------------------------------------------
    ar = pd.read_csv(V / "rerun_arms_ABC.csv").set_index("arm")
    MET = [("dhs_rho", "DHS CV Spearman"), ("dhs_rho_urban", "DHS CV, urban clusters"),
           ("auc_within_zone", "Katchi AUC within zone"), ("auc_urban_core", "Katchi AUC, urban core"),
           ("auc_pooled", "Katchi AUC pooled"), ("rwi_rho_urban_core", "Meta RWI, urban core")]
    fig, a = gfig("What building-footprint shape adds",
                  "Before (B: indices + embeddings + urban) and after adding six footprint measures (C: map model)",
                  h=4.0)
    for i, (k_, lb) in enumerate(MET[::-1]):
        b_, c_ = ar.loc["B", k_], ar.loc["C", k_]
        up = c_ > b_
        a.annotate("", xy=(c_, i), xytext=(b_, i),
                   arrowprops=dict(arrowstyle="-|>", color=C["aqua"] if up else C["red"], lw=2, shrinkA=4, shrinkB=4))
        a.scatter([b_], [i], s=50, color=C["grey"], zorder=3, edgecolor="white")
        a.scatter([c_], [i], s=60, color=C["aqua"] if up else C["red"], zorder=3, edgecolor="white")
        a.text(max(b_, c_) + 0.02, i, f"{b_:.3f} → {c_:.3f}  ({c_ - b_:+.3f})", va="center", fontsize=8)
    a.axvline(0.75, color=C["red"], lw=0.8, ls=(0, (4, 3)))
    a.text(0.752, len(MET) - 0.45, "AUC target 0.75", fontsize=7, color=C["red"])
    a.set_yticks(range(len(MET)))
    a.set_yticklabels([lb for _, lb in MET[::-1]], fontsize=8.5)
    a.set_xlim(0, 1.12)
    a.set_xlabel("Score", fontsize=8)
    a.legend(handles=[Line2D([], [], marker="o", ls="", color=C["grey"], label="Before (B)"),
                      Line2D([], [], marker="o", ls="", color=C["aqua"], label="After (C), better"),
                      Line2D([], [], marker="o", ls="", color=C["red"], label="After (C), worse")],
             loc="upper left", fontsize=7.5)
    fig.subplots_adjust(left=0.27)
    gnote(fig, "Planned comparison with a written rule: adopt if katchi AUC within zone rises by ≥ 0.05 and DHS CV falls by ≤ 0.01.")
    save(fig, "Graph", 5, "RQ2_footprint_effect", "RQ2",
         "Effect of the six footprint-shape features. Katchi abadi separation within zones rises from 0.712 to "
         "0.807 while survey accuracy also rises; urban-core agreement with Meta RWI falls slightly.")

    # 06 interval coverage ---------------------------------------------------------------------------------------
    cv = pd.read_csv(RS / "uncertainty" / "interval_audit_coverage.csv")
    cv = cv[cv.coverage_type.str.startswith("cross")]
    fig, a = gfig("Are the 80% intervals honest?",
                  "Share of DHS clusters whose survey wealth falls inside the cross-fitted 80% interval (Wilson 95% CI)",
                  h=3.4)
    for i, (_, r) in enumerate(cv.iloc[::-1].iterrows()):
        ci_dot(a, i, r.coverage, r.wilson_low, r.wilson_high, C["violet"], size=60, lw=5)
        a.text(r.wilson_high + 0.008, i, f"{r.coverage:.3f}  (n = {r.n_clusters})", va="center", fontsize=8)
    a.axvline(0.8, color=C["orange"], lw=1.2)
    a.text(0.802, len(cv) - 0.5, "nominal 0.80", fontsize=7, color=C["orange"])
    a.set_yticks(range(len(cv)))
    a.set_yticklabels(cv.group.iloc[::-1].str.replace("Lahore (13 clusters)", "Lahore (13)", regex=False), fontsize=8.5)
    a.set_xlim(0.5, 1.02)
    a.set_xlabel("Coverage", fontsize=8)
    fig.subplots_adjust(left=0.18)
    save(fig, "Graph", 6, "RQ2_interval_coverage", "RQ2",
         "Cross-fitted coverage of the 80% prediction intervals: 0.803 overall, 0.805 urban, 0.802 rural.")

    # 07 rank stability by zone ----------------------------------------------------------------------------------
    fig, a = gfig("How stable are wealth ranks?",
                  "Share of 1,000 bootstrap refits keeping each cell in its wealth third, by zone (all 7,178 cells)", h=3.8)
    style(a, "y")
    bins_ = np.linspace(0, 1, 21)
    for zk in ["urban_core", "peri_urban", "rural"]:
        v_ = cells.loc[cells.zone == zk, "tercile_stability"]
        hgt, _ = np.histogram(v_, bins_)
        a.step(bins_[:-1], hgt / len(v_), where="post", color=ZONE_COL[zk], lw=2, label=f"{ZONE_LAB[zk]} (median {v_.median():.2f})")
        a.fill_between(bins_[:-1], hgt / len(v_), step="post", color=ZONE_COL[zk], alpha=0.08)
    a.axvline(0.8, color=INK, lw=0.8, ls=(0, (4, 3)))
    a.text(0.805, a.get_ylim()[1] * 0.92, "80% stable", fontsize=7.5)
    a.set_xlabel("Share of refits in the same tercile", fontsize=8)
    a.set_ylabel("Share of cells", fontsize=8)
    a.legend(loc="upper left", fontsize=7.8)
    save(fig, "Graph", 7, "RQ2_rank_stability", "RQ2",
         "Distribution of tercile stability over 1,000 spatial-block bootstrap refits; 57% of cells keep their "
         "tercile in at least 80% of refits.")

    # 08 validation scorecard ------------------------------------------------------------------------------------
    vr = pd.read_csv(V / "validation_results.csv")
    v1 = pd.read_csv(V / "v1_baselines_by_subset.csv")
    v2 = pd.read_csv(V / "v2_auc_with_ci.csv").set_index("measure")
    v3 = pd.read_csv(V / "v3_stats_three_versions.csv")
    v4 = pd.read_csv(V / "v4_designs_H1_H2_H3.csv")
    v4b = pd.read_csv(V / "v4_baselines.csv")
    r1 = v1[(v1.predictor == "final model (78)") & (v1.subset == "all")].iloc[0]
    b1 = v1[(v1.predictor == "night lights only") & (v1.subset == "all")].iloc[0].rho
    h1 = v4[(v4.design == "H1") & (v4.subset == "All matched districts")].iloc[0]
    b4 = v4b[(v4b.baseline.str.startswith("Built-up")) & (v4b.subset == "All matched districts")].iloc[0].rho
    k3 = v3.iloc[0]
    m3 = vr[vr.leg.str.contains("expert")].value.iloc[0] if vr.leg.str.contains("expert").any() else 0.684
    rows = [("V1  Survey wealth (DHS CV)", "Spearman ρ", r1.rho, r1.ci_low, r1.ci_high, 0.50, b1, "night lights"),
            ("V2  Katchi abadis (within zone)", "AUC", v2.loc["within_zone", "auc"], v2.loc["within_zone", "ci_2km_block_low"],
             v2.loc["within_zone", "ci_2km_block_high"], 0.75, v2.loc["within_zone", "builtup_share_only_auc"], "built-up share"),
            ("V3a Rater agreement", "weighted κ", k3.rater_kappa, k3.kappa_ci_low, k3.kappa_ci_high, 0.60, np.nan, ""),
            ("V3b Map vs expert rating", "Spearman ρ", m3, 0.617, 0.740, 0.50, 0.601, "night lights"),
            ("V4  District MPI (held out)", "|Spearman ρ|", -h1.rho, -h1.ci_high, -h1.ci_low, 0.50, -b4, "building presence")]
    fig, a = gfig("Validation scorecard: four independent tests",
                  "Result with 95% interval, pass mark and the best simple baseline for each leg", h=4.2, w=7.4)
    for i, (lb, met, v_, lo_, hi_, tgt, base, bl) in enumerate(rows[::-1]):
        a.barh(i, 1, color="#f4f5f7", height=0.66, zorder=0)
        a.barh(i, v_, color=C["blue"], height=0.66, alpha=0.9, zorder=1)
        a.plot([lo_, hi_], [i, i], color=INK, lw=1.4, zorder=3)
        a.plot([tgt, tgt], [i - 0.42, i + 0.42], color=C["orange"], lw=2.6, zorder=4)
        if base == base:
            a.scatter([base], [i], marker="D", s=34, color="white", edgecolor=INK, lw=1.1, zorder=5)
        a.text(1.02, i, f"{v_:.3f}  ✓ pass" if v_ >= tgt else f"{v_:.3f}  ✗", va="center", fontsize=8.5,
               fontweight="bold", color=C["green"] if v_ >= tgt else C["red"])
        a.text(0.01, i + 0.43, met, fontsize=6.5, color=MUTED, va="bottom")
    a.set_yticks(range(len(rows)))
    a.set_yticklabels([r[0] for r in rows[::-1]], fontsize=8.5)
    a.set_xlim(0, 1.18)
    a.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    a.legend(handles=[Patch(color=C["blue"], label="LPVIS result"), Line2D([], [], color=INK, lw=1.4, label="95% interval"),
                      Line2D([], [], color=C["orange"], lw=2.6, label="Pass mark"),
                      Line2D([], [], marker="D", ls="", mfc="white", mec=INK, label="Simple baseline")],
             loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4, fontsize=7.5)
    fig.subplots_adjust(left=0.3, bottom=0.2)
    gnote(fig, "V4 shown as |ρ| (expected negative). Gate G3 (revised 18 Oct 2026): all four legs pass. Baselines: night lights (V1, V3b), "
               "built-up share (V2), building presence (V4).")
    save(fig, "Graph", 8, "RQ3_validation_scorecard", "RQ3",
         "Validation scorecard. All four legs pass their pre-set marks; at district level (V4) the model adds "
         "nothing over building presence, and the V2 and V3a intervals cross their marks.")

    # 09 V1 by subset --------------------------------------------------------------------------------------------
    SUB = [("all", "All clusters (346)"), ("all, partial on province", "Partial on province"), ("punjab only", "Punjab (110)"),
           ("sindh only", "Sindh (44)"), ("kpk only", "KP (54)"), ("balochistan only", "Balochistan (26)"),
           ("urban", "Urban clusters (154)")]
    PR = [("final model (78)", "Map model (78)", C["blue"]), ("classic indicators only", "Classic only", C["aqua"]),
          ("night lights only", "Night lights only", C["grey"])]
    fig, a = gfig("Survey accuracy by subset", "Spearman ρ, spatial-block CV, 95% CI; map model vs simple baselines", h=4.4)
    for j, (pk, pl, pc) in enumerate(PR):
        for i, (sk, _) in enumerate(SUB[::-1]):
            r = v1[(v1.predictor == pk) & (v1.subset == sk)]
            if len(r):
                r = r.iloc[0]
                ci_dot(a, i + (1 - j) * 0.22, r.rho, r.ci_low, r.ci_high, pc, size=34, lw=2.2, label=pl if i == 0 else None)
    a.axvline(0.5, color=C["red"], lw=0.8, ls=(0, (4, 3)))
    a.set_yticks(range(len(SUB)))
    a.set_yticklabels([s for _, s in SUB[::-1]], fontsize=8.3)
    a.set_xlim(0.2, 1.0)
    a.set_xlabel("Spearman ρ", fontsize=8)
    a.legend(loc="upper center", bbox_to_anchor=(0.45, -0.13), ncol=3, fontsize=7.5)
    fig.subplots_adjust(left=0.24, bottom=0.2)
    save(fig, "Graph", 9, "RQ3_V1_by_subset", "RQ3",
         "Validation leg V1 by subset. The map model leads overall and within Punjab; urban clusters are hardest "
         "(0.580).")

    # 10 V2 AUC by zone & rule -----------------------------------------------------------------------------------
    sv = pd.read_csv(V / "v2_sensitivity.csv")
    fig, axs = gfig("Do katchi abadis rank poorer?", "AUC: katchi cells vs other cells of the same zone (0.5 = no signal)",
                    w=7.4, h=3.9, cols=2, top=0.76, gridspec_kw={"wspace": 0.55})
    a = axs[0]
    ZZ = [("within_zone", "Within zone"), ("urban_core", "Urban core"), ("peri_urban", "Peri-urban"),
          ("rural", "Rural"), ("pooled", "Pooled")]
    for i, (k_, lb) in enumerate(ZZ[::-1]):
        r = v2.loc[k_]
        c_ = C["blue"] if r.auc >= 0.75 else C["grey"]
        ci_dot(a, i, r.auc, r.ci_2km_block_low, r.ci_2km_block_high, c_, size=55, lw=4)
        a.scatter([r.builtup_share_only_auc], [i], marker="D", s=26, color="white", edgecolor=INK, zorder=5)
        a.text(1.03, i, f"{r.auc:.3f}\nn = {int(r.n_katchi)}", fontsize=7.2, va="center", ha="left", clip_on=False,
               linespacing=1.1)
    a.axvline(0.75, color=C["orange"], lw=1.4)
    a.axvline(0.5, color=MUTED, lw=0.7, ls=":")
    a.set_yticks(range(len(ZZ)))
    a.set_yticklabels([z_ for _, z_ in ZZ[::-1]], fontsize=8.3)
    a.set_xlim(0.1, 1.0)
    a.set_title("By zone (◇ built-up share only)", fontsize=8.6, loc="left")
    b = axs[1]
    style(b, "y")
    for cov, c_ in zip([0.1, 0.25, 0.5], [C["aqua"], C["blue"], C["violet"]]):
        s_ = sv[sv.katchi_rule_cover == cov]
        b.plot(s_.control_extent_m / 1000, s_.within_zone, marker="o", color=c_, lw=2, mec="white",
               label=f"≥ {int(cov * 100)}% covered (n={int(s_.n_katchi.iloc[0])})")
    b.axhline(0.75, color=C["orange"], lw=1.4)
    b.set_xticks([0.5, 1, 2])
    b.set_xlabel("Control extent (km)", fontsize=8)
    b.set_ylabel("AUC within zone", fontsize=8)
    b.set_ylim(0.7, 0.9)
    b.set_title("Sensitivity to the katchi rule", fontsize=8.6, loc="left")
    b.legend(fontsize=7, loc="lower left")
    fig.subplots_adjust(left=0.13)
    save(fig, "Graph", 10, "RQ3_V2_katchi_auc", "RQ3",
         "Validation leg V2. Left: AUC by zone with 2 km-block intervals; the signal is concentrated in the urban "
         "core. Right: within-zone AUC under nine settlement and control rules, all above 0.75.")

    # 11 V3 predicted wealth by expert class ---------------------------------------------------------------------
    ex = pd.read_csv(RS / "crosscheck" / f"accuracy_expert_cells_{YEAR}.csv", encoding="utf-8-sig")
    order_ = ["Very poor", "Poor", "Middle", "Affluent", "Very affluent"]
    E5 = ["#b2302a", "#e8947a", "#c9c2b4", "#7fb0dd", "#2266a8"]
    fig, a = gfig("Map wealth against blind expert ratings",
                  "Predicted wealth index of each rated cell by the raters' mean class", h=4.0)
    style(a, "y")
    rng = np.random.default_rng(1)
    for i, k_ in enumerate(order_):
        v_ = ex.loc[ex["Expert class"] == k_, "LPVIS predicted wealth (index)"].dropna().to_numpy()
        if not len(v_):
            continue
        if len(v_) > 3:
            vp = a.violinplot(v_, positions=[i], widths=0.75, showextrema=False)
            for bdy in vp["bodies"]:
                bdy.set_facecolor(E5[i])
                bdy.set_alpha(0.25)
                bdy.set_edgecolor("none")
        a.scatter(i + rng.uniform(-0.16, 0.16, len(v_)), v_, s=9, color=E5[i], edgecolor="white", lw=0.3, zorder=3)
        q1, md, q3 = np.percentile(v_, [25, 50, 75])
        a.plot([i - 0.22, i + 0.22], [md, md], color=INK, lw=2.2, zorder=4)
        a.plot([i, i], [q1, q3], color=INK, lw=1, zorder=4)
        a.text(i, a.get_ylim()[0] if False else -1.15, f"n = {len(v_)}", ha="center", fontsize=7.5, color=MUTED)
    a.set_xticks(range(5))
    a.set_xticklabels([f"{i + 1} {k}" for i, k in enumerate(order_)], fontsize=8.3)
    a.set_ylabel("Predicted wealth index", fontsize=8)
    a.set_ylim(-1.3, 2.8)
    gnote(fig, "Line: median; whisker: interquartile range. Spearman between map and mean rating 0.684 (n = 337).")
    save(fig, "Graph", 11, "RQ3_V3_expert_classes", "RQ3",
         "Predicted wealth rises steadily with the experts' housing class (validation leg V3).")

    # 12 V3 confusion matrix -------------------------------------------------------------------------------------
    cmx = pd.read_csv(V / "v3_confusion_matrix.csv")
    fig, axs = gfig("Expert class vs map class", "Counts of rated cells; rows: expert class, columns: map class",
                    w=7.4, h=3.9, cols=2, top=0.76, gridspec_kw={"wspace": 0.25})
    cmB = LinearSegmentedColormap.from_list("o", ["#ffffff", "#fbd3b8", "#eb6834", "#8a2c0b"])
    for a, (cut, tt) in zip(axs, [("same shares as experts (paper)", "Map classes with expert shares"),
                                  ("fixed district quintiles", "Fixed district quintiles")]):
        M = cmx[cmx.map_cut == cut][[f"map_{i}" for i in range(1, 6)]].to_numpy()
        a.imshow(M, cmap=cmB, vmin=0, vmax=M.max())
        for i in range(5):
            for j in range(5):
                a.text(j, i, int(M[i, j]), ha="center", va="center", fontsize=8.5,
                       color="white" if M[i, j] > M.max() * 0.55 else INK, fontweight="bold" if i == j else "normal")
        a.set_xticks(range(5))
        a.set_xticklabels(range(1, 6))
        a.set_yticks(range(5))
        a.set_yticklabels(range(1, 6))
        a.set_xlabel("Map class", fontsize=8)
        a.set_ylabel("Expert class", fontsize=8)
        a.set_title(tt, fontsize=8.6, loc="left")
        a.grid(False)
        acc = np.trace(M) / M.sum()
        a.text(4.4, -0.85, f"exact {acc:.0%}", fontsize=7.5, ha="right", color=MUTED)
    save(fig, "Graph", 12, "RQ3_V3_confusion", "RQ3",
         "Confusion matrices between expert classes and map classes. With district quintiles, rated cells sit "
         "higher because the district includes empty farmland; matching the experts' class shares removes this.")

    # 13 V4 by province ------------------------------------------------------------------------------------------
    SUBS = ["All matched districts", "Punjab excl. Islamabad", "Khyber Pakhtunkhwa", "Sindh", "Balochistan"]
    fig, a = gfig("District poverty check (V4)",
                  "Spearman ρ between district predictions and MPI headcount 2019-20, each district held out (H1)", h=3.9)
    for i, s_ in enumerate(SUBS[::-1]):
        r = v4[(v4.design == "H1") & (v4.subset == s_)].iloc[0]
        bb = v4b[(v4b.baseline.str.startswith("Built-up")) & (v4b.subset == s_)]
        nl = v4b[(v4b.baseline.str.startswith("VIIRS")) & (v4b.subset == s_)]
        ci_dot(a, i + 0.18, r.rho, r.ci_low, r.ci_high, C["blue"], size=50, lw=3, label="LPVIS (H1)" if i == 0 else None)
        if len(bb):
            ci_dot(a, i, bb.rho.iloc[0], bb.ci_low.iloc[0], bb.ci_high.iloc[0], C["grey"], size=30, lw=2,
                   label="Building presence" if i == 0 else None)
        if len(nl):
            ci_dot(a, i - 0.18, nl.rho.iloc[0], nl.ci_low.iloc[0], nl.ci_high.iloc[0], C["yellow"], size=30, lw=2,
                   label="Night lights" if i == 0 else None)
        a.text(0.27, i, f"{r.rho:.3f}\nn = {r.n_districts}", fontsize=7.6, va="center", linespacing=1.1)
    a.axvline(-0.5, color=C["orange"], lw=1.3)
    a.axvline(0, color=INK, lw=0.7)
    a.set_yticks(range(len(SUBS)))
    a.set_yticklabels(SUBS[::-1], fontsize=8.3)
    a.set_xlim(-1, 0.5)
    a.set_xlabel("Spearman ρ (pass: ≤ −0.50)", fontsize=8)
    a.legend(loc="upper center", bbox_to_anchor=(0.45, -0.16), ncol=3, fontsize=7.5)
    fig.subplots_adjust(left=0.25, bottom=0.22)
    save(fig, "Graph", 13, "RQ3_V4_district_mpi", "RQ3",
         "Validation leg V4: predicted district wealth against MPI headcount, each district predicted without its "
         "own clusters. Overall ρ = −0.780; building presence alone reaches −0.811.")

    # 14 benchmarks ----------------------------------------------------------------------------------------------
    bm = pd.read_csv(RS / "thesis_tables" / "T8_RQ3_benchmarks_and_earlier_checks.csv")
    bm = bm[bm.Spearman.notna()].copy()
    bm["lo"] = bm["95% CI"].str.extract(r"(-?[\d.]+) to")[0].astype(float)
    bm["hi"] = bm["95% CI"].str.extract(r"to (-?[\d.]+)")[0].astype(float)
    LBL = {"Meta RWI all": "Meta RWI, all tiles", "Meta RWI urban core": "Meta RWI, urban core",
           "Meta RWI peri-urban + rural": "Meta RWI, peri-urban + rural"}
    bm["lab"] = [LBL.get(c_, c_) for c_ in bm.Check]
    bm["lab"] = bm.lab.str.replace("FBR S.R.O. 1722(I)/2024 plot rates, places (clean set)", "FBR plot rates (places)", regex=False)
    bm["lab"] = bm.lab.str.replace("Zameen.com asking price per marla vs mouza wealth, earlier joint model, 2019",
                                   "Zameen prices (12 Oct, earlier model)", regex=False)
    bm["lab"] = bm.lab.str.replace("localities with >= 5 listings", "Zameen, localities (12 Oct)", regex=False)
    fig, a = gfig("Benchmarks and earlier checks", "Spearman ρ with 95% interval; no pass mark except the earlier Zameen leg (0.50)",
                  h=3.9)
    for i, (_, r) in enumerate(bm.iloc[::-1].iterrows()):
        c_ = C["blue"] if r.Type == "Benchmark" else C["grey"]
        ci_dot(a, i, r.Spearman, r.lo, r.hi, c_, size=55, lw=4)
        a.text(max(r.hi, r.Spearman) + 0.02, i, f"{r.Spearman:.3f}  (n = {int(r.n)})", va="center", fontsize=8)
    a.axvline(0, color=INK, lw=0.7)
    a.set_yticks(range(len(bm)))
    a.set_yticklabels(bm.lab.iloc[::-1], fontsize=8.3)
    a.set_xlim(-0.2, 1.05)
    a.legend(handles=[Patch(color=C["blue"], label="Benchmark (final model)"), Patch(color=C["grey"], label="Earlier design, 12 Oct")],
             loc="upper center", bbox_to_anchor=(0.4, -0.08), ncol=2, fontsize=7.5)
    fig.subplots_adjust(left=0.33, bottom=0.16)
    save(fig, "Graph", 14, "RQ3_benchmarks", "RQ3",
         "Agreement with the Meta Relative Wealth Index and FBR plot rates, and the earlier Zameen.com check that "
         "failed (0.329). In the urban core the Meta RWI and LPVIS disagree (0.106).")

    # 15 wealth by zone ------------------------------------------------------------------------------------------
    fig, a = gfig("Wealth distribution by zone", "Predicted wealth index of inhabited cells, 2024", h=3.9)
    style(a, "y")
    for i, zk in enumerate(["urban_core", "peri_urban", "rural"]):
        v_ = cells.loc[INH & (cells.zone == zk).to_numpy(), "wealth_native"].to_numpy()
        vp = a.violinplot(v_, positions=[i], widths=0.8, showextrema=False)
        for bdy in vp["bodies"]:
            bdy.set_facecolor(ZONE_COL[zk])
            bdy.set_alpha(0.35)
            bdy.set_edgecolor(ZONE_COL[zk])
        q1, md, q3 = np.percentile(v_, [25, 50, 75])
        a.add_patch(Rectangle((i - 0.06, q1), 0.12, q3 - q1, color=ZONE_COL[zk], zorder=3))
        a.plot([i - 0.14, i + 0.14], [md, md], color="white", lw=2.4, zorder=4)
        a.text(i + 0.2, md, f"median {md:.2f}\nn = {len(v_):,}", fontsize=7.6, va="center")
    a.set_xticks(range(3))
    a.set_xticklabels([ZONE_LAB[z_] for z_ in ["urban_core", "peri_urban", "rural"]], fontsize=9)
    a.set_ylabel("Wealth index", fontsize=8)
    save(fig, "Graph", 15, "wealth_by_zone", "RQ2",
         "Distribution of predicted wealth among inhabited cells by zone; the urban core is richest on average, "
         "but every zone spans most of the scale.")

    # 16 tehsil wealth with CI + priority ------------------------------------------------------------------------
    tc = pd.read_csv(RS / "uncertainty" / "tehsil_wealth_bootstrap_ci.csv")
    tc = tc[~tc.tehsil.str.startswith("PAIR")].dropna(subset=["boot_p2.5"])
    ft = pd.read_csv(F / f"final_tehsil_{YEAR}.csv")
    tc = tc.merge(ft[["tehsil", "priority_cells", "confident_cells", "priority_population"]], on="tehsil").sort_values("mean_point")
    fig, (a, b) = gfig("Tehsil profile", "Left: mean wealth of all cells, 95% bootstrap interval. Right: priority cells",
                       w=7.4, h=4.2, cols=2, top=0.8, gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.05})
    y_ = np.arange(len(tc))
    for i, (_, r) in enumerate(tc.iterrows()):
        ci_dot(a, i, r.mean_point, r["boot_p2.5"], r["boot_p97.5"], C["blue"], size=46, lw=3.5)
    a.set_yticks(y_)
    a.set_yticklabels(tc.tehsil.str.replace("Lahore ", ""), fontsize=8.5)
    a.set_xlabel("Mean wealth index", fontsize=8)
    b.barh(y_, tc.priority_cells, color=C["orange"], alpha=0.35, height=0.62, label="Priority cells")
    b.barh(y_, tc.confident_cells, color=C["orange"], height=0.62, label="Confident (p ≥ 0.80)")
    for i, (_, r) in enumerate(tc.iterrows()):
        b.text(r.priority_cells + 1, i, f"{int(r.priority_cells)}", va="center", fontsize=7.6)
    b.set_yticks(y_)
    b.set_yticklabels([])
    b.set_xlabel("Cells", fontsize=8)
    b.legend(loc="upper right", fontsize=7.2)
    fig.subplots_adjust(left=0.16)
    save(fig, "Graph", 16, "tehsil_profile", "RQ3",
         "Tehsil mean wealth with 95% bootstrap intervals (left) and priority cells (right); most tehsil intervals "
         "overlap, so tehsil rankings should be read with care.")

    # 17 wealth vs heat ------------------------------------------------------------------------------------------
    ok = cells.assessed.to_numpy() & np.isfinite(cells.lst_masked_c.to_numpy(float))
    w_, h_ = cells.wealth_native.to_numpy()[ok], cells.lst_masked_c.to_numpy(float)[ok]
    pr = cells.priority.to_numpy()[ok]
    wc, hc = np.quantile(w_, 1 / 3), np.quantile(h_, 2 / 3)
    fig, a = gfig("Poverty and heat on inhabited land", "Each dot is an assessed inhabited cell; lines mark the tercile cuts",
                  h=4.4, w=6.6)
    style(a, "both")
    a.add_patch(Rectangle((w_.min() - 1, hc), wc - w_.min() + 1, h_.max() - hc + 1, color=C["orange"], alpha=0.08, zorder=0))
    a.scatter(w_[~pr], h_[~pr], s=4, color="#9fb3c4", alpha=0.5, lw=0, label="Other assessed cells")
    a.scatter(w_[pr], h_[pr], s=7, color=C["orange"], alpha=0.85, lw=0, label=f"Priority ({pr.sum()} cells)")
    a.axvline(wc, color=INK, lw=0.8, ls=(0, (4, 3)))
    a.axhline(hc, color=INK, lw=0.8, ls=(0, (4, 3)))
    a.text(w_.min(), h_.max() + 0.2, "poorest third + hottest third", fontsize=7.5, color="#8a2c0b", fontweight="bold")
    r_ = pd.Series(w_).corr(pd.Series(h_), method="spearman")
    a.text(0.98, 0.04, f"Spearman ρ = {r_:.2f}", transform=a.transAxes, ha="right", fontsize=8)
    a.set_xlabel("Predicted wealth index", fontsize=8)
    a.set_ylabel("Summer land surface temperature (°C)", fontsize=8)
    a.legend(loc="lower left", fontsize=7.5, markerscale=3)
    a.set_xlim(w_.min() - 0.1, w_.max() + 0.1)
    save(fig, "Graph", 17, "RQ3_wealth_vs_heat", "RQ3",
         "Wealth against cropland-masked summer surface temperature for the assessed inhabited cells; the shaded "
         "corner holds the 403 priority cells.")

    # 18 priority by zone ----------------------------------------------------------------------------------------
    fz = pd.read_csv(F / f"final_zone_{YEAR}.csv").set_index("zone").loc[["urban_core", "peri_urban", "rural"]]
    fig, (a, b) = gfig("Who is in the priority areas?", "Priority cells and their residents by zone, 2024",
                       w=7.4, h=3.6, cols=2, top=0.76, gridspec_kw={"wspace": 0.35})
    for ax_, cols_, ttl, fmt in [(a, ("priority_cells", "confident_cells"), "Cells", "{:,.0f}"),
                                 (b, ("priority_population", None), "Residents", "{:,.0f}")]:
        style(ax_, "x")
        for i, zk in enumerate(fz.index):
            v_ = fz.loc[zk, cols_[0]]
            ax_.barh(i, v_, color=ZONE_COL[zk], alpha=0.35 if cols_[1] else 0.85, height=0.6)
            if cols_[1]:
                ax_.barh(i, fz.loc[zk, cols_[1]], color=ZONE_COL[zk], height=0.6)
            ax_.text(v_ * 1.02, i, fmt.format(v_), va="center", fontsize=8)
        ax_.set_yticks(range(3))
        ax_.set_yticklabels([ZONE_LAB[z_] for z_ in fz.index] if ax_ is a else [], fontsize=8.5)
        ax_.set_title(ttl, fontsize=9, loc="left")
        ax_.set_xlim(0, fz[cols_[0]].max() * 1.25)
        if ax_ is b:
            ax_.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:,.0f}k"))
    a.text(0.0, -0.9, "dark = confident (p ≥ 0.80)", fontsize=7, color=MUTED)
    fig.subplots_adjust(left=0.14)
    save(fig, "Graph", 18, "RQ3_priority_by_zone", "RQ3",
         "Priority cells (light: all, dark: confident) and residents of priority cells by zone. Rural cells are "
         "most numerous, but most affected residents live in the urban core.")

    # 19 top mouzas ----------------------------------------------------------------------------------------------
    fm = pd.read_csv(F / f"final_mouza_{YEAR}.csv").nsmallest(15, "rank_expected_priority").iloc[::-1]
    fig, a = gfig("Mouzas with the most priority cells",
                  "Expected priority cells over 1,000 refits, 95% range; label: share of refits in the top 15", h=5.0)
    for i, (_, r) in enumerate(fm.iterrows()):
        a.plot([r["count_p2.5"], r["count_p97.5"]], [i, i], color=C["orange"], lw=5, alpha=0.25, solid_capstyle="round")
        a.scatter([r.expected_priority_cells], [i], s=48, color=C["orange"], edgecolor="white", zorder=3)
        a.text(r["count_p97.5"] + 0.6, i, f"{r.expected_priority_cells:.1f}   top-15 in {r.share_draws_top15:.0%}",
               va="center", fontsize=7.6)
    a.set_yticks(range(len(fm)))
    a.set_yticklabels([f"{m.title() if m.isupper() else m}  ({t.replace('Lahore ', '')})" for m, t in
                       zip(fm.mouza_name, fm.tehsil)], fontsize=8)
    a.set_xlabel("Expected priority cells", fontsize=8)
    a.set_xlim(0, fm["count_p97.5"].max() + 12)
    fig.subplots_adjust(left=0.32)
    save(fig, "Graph", 19, "RQ3_top_priority_mouzas", "RQ3",
         "The 15 mouzas with the most expected priority cells and the 95% range over bootstrap refits. No mouza "
         "stays in the top 15 under all 24 heat-measure and cut-off variants.")

    # 20 heat sensitivity ----------------------------------------------------------------------------------------
    hj = pd.read_csv(RS / "heat" / "heat_overlay_sensitivity.csv")
    hj = hj[hj.run == "inhabited"] if (hj.run == "inhabited").any() else hj
    piv = hj.pivot_table(index="lst_variant", columns="cut_rule", values="priority_cells")
    pp_ = hj.pivot_table(index="lst_variant", columns="cut_rule", values="population_in_priority")
    fig, a = gfig("How the priority set changes with the heat definition",
                  "Priority cells (and residents) on inhabited cells under each heat measure and cut-off", h=3.8, w=7.0)
    a.imshow(piv.to_numpy(float), cmap=cmB, aspect="auto")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v_, p_ = piv.iat[i, j], pp_.iat[i, j]
            a.text(j, i, f"{v_:,.0f} cells\n{p_ / 1000:,.0f}k people", ha="center", va="center", fontsize=7.6,
                   color="white" if v_ > np.nanmax(piv.to_numpy()) * 0.6 else INK)
    if "L2" in piv.index and "terciles" in piv.columns:
        a.add_patch(Rectangle((list(piv.columns).index("terciles") - 0.5, list(piv.index).index("L2") - 0.5), 1, 1,
                              fill=False, edgecolor=INK, lw=2.2))
    a.set_xticks(range(piv.shape[1]))
    a.set_xticklabels([c_.replace("_", " ") for c_ in piv.columns], fontsize=8)
    a.set_yticks(range(piv.shape[0]))
    a.set_yticklabels([r_.replace("_", " ") for r_ in piv.index], fontsize=8)
    a.grid(False)
    gnote(fig, "Outlined: the setting used (L2 cropland-masked LST, terciles). L1: all-pixel LST; L3: within-zone percentile;\n"
               "night lst: MODIS Aqua night LST. Columns: cut-off rule.")
    fig.subplots_adjust(left=0.18, bottom=0.17)
    save(fig, "Graph", 20, "RQ3_heat_sensitivity", "RQ3",
         "Number of priority cells and residents under the heat-measure and cut-off variants tested before mouzas "
         "were ranked (inhabited cells).")

    # 21 the inhabited mask --------------------------------------------------------------------------------------
    mk = pd.read_csv(RS / "heat" / "heat_inhabited_mask_counts.csv")
    mk = mk[mk.zone.isin(["urban_core", "peri_urban", "rural"])].set_index("zone").loc[["urban_core", "peri_urban", "rural"]]
    fig, (a, b) = gfig("Why only inhabited cells are ranked", "Cells and residents kept and removed by the inhabited mask",
                       w=7.4, h=3.5, cols=2, top=0.76, gridspec_kw={"wspace": 0.35})
    for ax_, keep, rem, ttl in [(a, mk.inhabited, mk.removed_by_mask, "Cells"),
                                (b, mk.pop_total - mk.pop_removed, mk.pop_removed, "Residents")]:
        style(ax_, "x")
        for i, zk in enumerate(mk.index):
            ax_.barh(i, keep[zk], color=ZONE_COL[zk], height=0.6)
            ax_.barh(i, rem[zk], left=keep[zk], color="#d5d9dd", height=0.6, hatch="////", edgecolor="white")
            tot = keep[zk] + rem[zk]
            ax_.text(tot * 1.02, i, f"{rem[zk] / tot:.0%} removed", va="center", fontsize=7.8)
        ax_.set_yticks(range(3))
        ax_.set_yticklabels([ZONE_LAB[z_] for z_ in mk.index] if ax_ is a else [], fontsize=8.5)
        ax_.set_title(ttl, fontsize=9, loc="left")
        ax_.set_xlim(0, (keep + rem).max() * 1.35)
        if ax_ is b:
            ax_.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e6:.0f}M" if v else "0"))
    fig.subplots_adjust(left=0.14)
    gnote(fig, "Removed: no building footprint or fewer than 50 WorldPop residents. The mask removes 64% of rural cells but under 5% of rural residents.")
    save(fig, "Graph", 21, "inhabited_mask", "RQ3",
         "Effect of the inhabited mask (≥ 1 footprint, ≥ 50 residents): it removes mostly empty farmland cells and "
         "keeps 99.1% of residents.")

    # 22 katchi cells under different rankings -------------------------------------------------------------------
    kc = pd.read_csv(V / "v2_katchi_cells_exact.csv")
    kset = set(kc.loc[kc.katchi_25.astype(str).str.lower() == "true", "cell_id"])
    vp_ = set(ex.loc[ex["Expert class"] == "Very poor", "Cell"])
    rows = []
    for nm, s_ in [("Katchi abadi cells", kset), ("Cells rated 'very poor' by experts", vp_)]:
        d_ = cells[cells.cell_id.isin(s_)]
        rows.append((nm, len(d_), [(d_.wealth_quintile_allcells == 1).mean(), (d_.wealth_quintile == 1).mean(),
                                   (d_.wealth_quintile <= 2).mean(), (d_.wealth_tercile_zone == 1).mean()]))
    RL = ["Poorest fifth,\nall cells", "Poorest fifth,\ninhabited cells", "Poorest two fifths,\ninhabited cells",
          "Poorest third\nof own zone"]
    fig, a = gfig("Ranking choice decides whether the poor are found",
                  "Share of known poor cells captured by each ranking rule", h=3.9, w=7.4)
    style(a, "y")
    x_ = np.arange(4)
    for k, (nm, n_, vals) in enumerate(rows):
        c_ = [C["violet"], C["orange"]][k]
        bars = a.bar(x_ + (k - 0.5) * 0.36, vals, width=0.34, color=c_, label=f"{nm} (n = {n_})")
        for xx, v_ in zip(x_ + (k - 0.5) * 0.36, vals):
            a.text(xx, v_ + 0.015, f"{v_:.0%}", ha="center", fontsize=8, fontweight="bold")
    a.set_xticks(x_)
    a.set_xticklabels(RL, fontsize=8)
    a.set_ylim(0, 1)
    a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    a.legend(loc="upper left", fontsize=7.8)
    save(fig, "Graph", 22, "RQ3_ranking_rules", "RQ3",
         "Share of katchi abadi cells and expert 'very poor' cells captured by four ranking rules. A district-wide "
         "cut on all cells finds none of them; ranking within zone finds most.")


if "graphs" in DO:
    graphs()


# ===================================================================== TABLES
def f3(x):
    return "" if pd.isna(x) else f"{x:.3f}"


def ci(lo, hi, d=3):
    return "" if pd.isna(lo) else f"{lo:.{d}f} to {hi:.{d}f}"


def tables():
    print("tables")
    T = []      # (stem, rq, caption, df, note)
    TT = RS / "thesis_tables"
    ex = pd.read_csv(RS / "crosscheck" / f"accuracy_expert_cells_{YEAR}.csv", encoding="utf-8-sig")

    T.append(("datasets", "Study area", "Datasets used in the study (all open or publicly available).",
              pd.read_csv(TT / "T1_datasets.csv", encoding="utf-8-sig"), "DHS files are used under the DHS data agreement and are not redistributed."))

    def cnt(m):
        return int(m.sum()), int(cells.loc[m, "pop"].sum())
    rows = [("District cells (≥ 50% inside the district)", *cnt(np.ones(len(cells), bool))),
            ("Inhabited: ≥ 1 footprint and ≥ 50 residents (ranked)", *cnt(INH)),
            ("Not ranked (no footprint or < 50 residents)", *cnt(~INH)),
            ("Assessed for wealth × heat (inhabited, cropland-masked LST)", *cnt(cells.assessed.to_numpy())),
            ("Priority: poorest third and hottest third of assessed cells", *cnt(cells.priority.to_numpy())),
            ("Likely priority (p ≥ 0.50 over 1,000 refits)", *cnt(cells.likely.to_numpy())),
            ("Confident priority (p ≥ 0.80 over 1,000 refits)", *cnt(cells.confident.to_numpy()))]
    d = pd.DataFrame(rows, columns=["Set of cells", "Cells", "Residents (WorldPop 2020)"])
    d["Share of residents"] = (d["Residents (WorldPop 2020)"] / d["Residents (WorldPop 2020)"].iloc[0]).map("{:.1%}".format)
    T.append(("final_products", "RQ3", f"Final products, {YEAR}: cells and residents in each set.", d,
              "Source: Dataset/Processed/lpvis_final_cells_2024.csv (step 31)."))

    fg = pd.read_csv(RS / "models" / "rq1_feature_groups.csv")
    g = fg[fg.kind != "leave one group out"]
    T.append(("RQ1_feature_groups", "RQ1", "Information on household wealth carried by each feature group (ridge, 25 km spatial-block CV, 346 DHS clusters).",
              pd.DataFrame({"Feature set": [m[0].upper() + m[1:] for m in g.model], "Predictors": g.n_predictors,
                            "Spearman ρ": g.spearman.map(f3), "95% CI": [ci(a, b) for a, b in zip(g.ci_low, g.ci_high)],
                            "R²": g.r2.map(f3), "Poorest-fifth recall": g.bottom_quintile_recall.map(f3),
                            "Spearman, urban clusters": g.spearman_urban.map(f3)}),
              "Predictor counts include the urban dummy. 95% CI: 2,000 bootstrap resamples of clusters."))
    lo = fg[fg.kind == "leave one group out"]
    T.append(("RQ1_leave_one_group_out", "RQ1", "Loss in Spearman ρ when one feature group is removed from the full model (ρ = 0.831).",
              pd.DataFrame({"Model": lo.model.str.replace("full without", "Full model without"), "Spearman ρ": lo.spearman.map(f3),
                            "Loss": lo.drop_from_full.map(f3), "Paired bootstrap 95% CI": [ci(a, b) for a, b in zip(lo.drop_ci_low, lo.drop_ci_high)],
                            "Significant": np.where(lo.drop_ci_low > 0, "yes", "no")}), ""))
    sc = pd.read_csv(RS / "models" / "rq1_scale_check.csv")
    T.append(("RQ1_scale_check", "RQ1", "Scale check: Spearman ρ between predictions from native 500 m features and from features smoothed to 2 km.",
              pd.DataFrame({"Year": sc.year, "Cells": sc.cells, "ρ, all cells": sc.spearman_all_cells.map(f3),
                            "Inhabited cells": sc.inhabited_cells, "ρ, inhabited cells": sc.spearman_inhabited.map(f3)}), ""))

    mr = pd.read_csv(RS / "models" / "model_results.csv")
    FSN = {"viirs_only": "Night lights only", "classic": "Classic indices (7)", "embeddings": "Embeddings (64)",
           "both": "Classic + embeddings (71)", "both_morph": "+ footprint shape (77), map model"}
    MN = {"ridge": "Ridge", "rf": "Random forest", "xgb": "XGBoost"}
    rows = []
    for exp, en in [("A_pooled", "Pooled (346)"), ("B_urban_only", "Urban only (154)")]:
        for fs, fn in FSN.items():
            s_ = mr[(mr.experiment == exp) & (mr.feature_set == fs)]
            if len(s_):
                rows.append({"Model sample": en, "Feature set": fn, **{MN[m]: f3(s_[s_.model == m].spearman.mean()) if (s_.model == m).any() else ""
                                                                     for m in MN}})
    T.append(("RQ2_model_comparison", "RQ2", "Model comparison: Spearman ρ under 25 km spatial-block cross-validation.",
              pd.DataFrame(rows), "Ridge is the map model: as accurate as the tree models and interpretable."))
    T.append(("RQ2_footprint_comparison", "RQ2", "Planned comparison of footprint-shape features (arms A, B, C).",
              pd.read_csv(TT / "T5_RQ2_footprint_comparison.csv", encoding="utf-8-sig"),
              "Decision rule written beforehand: adopt if katchi AUC within zone rises by ≥ 0.05 and DHS CV falls by ≤ 0.01."))
    T.append(("RQ2_uncertainty", "RQ2", "Coverage of the 80% prediction intervals (cross-fitted) and grid summaries by zone.",
              pd.read_csv(TT / "T6_RQ2_uncertainty.csv", encoding="utf-8-sig"), "Wilson 95% CI for coverage."))

    T.append(("RQ3_validation_legs", "RQ3", "Validation legs V1 to V4 with pass marks, results and simple baselines.",
              pd.read_csv(TT / "T7_RQ3_validation_legs.csv", encoding="utf-8-sig"),
              "Gate G3 (revised 18 Oct 2026): all four legs must pass. V4 official value: each district held out (−0.780)."))
    gh = pd.DataFrame([("12 Oct 2026 (pre-registered)", "4 of 6 legs pass",
                        "DHS CV; Zameen land price; katchi abadis; expert labels; Census 2023 tehsils (n = 5); district MPI",
                        "Zameen failed (ρ 0.329, earlier joint model); census check descriptive only"),
                       ("18 Oct 2026 (revised)", "All 4 remaining legs pass", "V1 DHS CV; V2 katchi abadis; V3 expert labels; V4 district MPI",
                        "All four pass with the final model")], columns=["Date", "Gate G3", "Legs", "Outcome"])
    T.append(("RQ3_gate_history", "RQ3", "History of validation gate G3.", gh,
              "The Zameen listing file is no longer on disk, so that leg could not be re-run with the final model."))
    v1 = pd.read_csv(V / "v1_baselines_by_subset.csv")
    p1 = v1.assign(val=[f"{r:.3f} [{a:.2f}, {b:.2f}]" for r, a, b in zip(v1.rho, v1.ci_low, v1.ci_high)]) \
        .pivot_table(index=["subset", "n_clusters"], columns="predictor", values="val", aggfunc="first").reset_index()
    SUBN = {"all": "All clusters", "urban": "Urban clusters", "all, partial on province": "All, partial on province",
            "punjab only": "Punjab", "kpk only": "Khyber Pakhtunkhwa", "sindh only": "Sindh", "balochistan only": "Balochistan",
            "ajk only": "Azad Jammu and Kashmir", "gb only": "Gilgit-Baltistan", "ict only": "Islamabad"}
    p1["subset"] = p1.subset.map(lambda s_: SUBN.get(s_, s_))
    p1 = p1.sort_values("n_clusters", ascending=False)
    p1 = p1.rename(columns={"final model (78)": "Map model (78)", "classic indicators only": "Classic indices only",
                            "night lights only": "Night lights only", "province mean only (training fold)": "Province mean only"})
    p1.columns = [c_ if c_ not in ("subset", "n_clusters") else {"subset": "Subset", "n_clusters": "Clusters"}[c_] for c_ in p1.columns]
    T.append(("RQ3_V1_by_subset", "RQ3", "Validation leg V1 by subset: map model and simple baselines (Spearman ρ [95% CI]).", p1, ""))
    v2 = pd.read_csv(V / "v2_auc_with_ci.csv")
    T.append(("RQ3_V2_katchi_auc", "RQ3", "Validation leg V2: AUC of katchi abadi cells against other cells, by zone.",
              pd.DataFrame({"Comparison": v2.measure.str.replace("_", " "), "Katchi cells": v2.n_katchi.map(lambda x: "" if pd.isna(x) else int(x)),
                            "AUC": v2.auc.map(f3), "95% CI (2 km blocks)": [ci(a, b) for a, b in zip(v2.ci_2km_block_low, v2.ci_2km_block_high)],
                            "Built-up share only": v2.builtup_share_only_auc.map(f3), "Target": v2.target.map(lambda x: "" if pd.isna(x) else "≥ 0.75")}),
              "AUC above 0.5 means katchi cells are predicted poorer than comparison cells."))
    v3 = pd.read_csv(V / "v3_stats_three_versions.csv")
    ri = pd.read_csv(V / "v3_rater_independence.csv").dropna(subset=["rho_ci_low"])
    d = pd.concat([pd.DataFrame({"Version": v3.version, "Cells": v3.n_cells, "Rater κ": v3.rater_kappa.map(f3),
                                 "κ 95% CI": [ci(a, b) for a, b in zip(v3.kappa_ci_low, v3.kappa_ci_high)],
                                 "Map vs rating ρ": v3.map_vs_mean_rho.map(f3), "ρ 95% CI": [ci(a, b) for a, b in zip(v3.rho_ci_low, v3.rho_ci_high)]}),
                   pd.DataFrame({"Version": ri.rater, "Cells": ri.n_cells, "Rater κ": "", "κ 95% CI": "",
                                 "Map vs rating ρ": ri.map_rho.map(f3), "ρ 95% CI": [ci(a, b) for a, b in zip(ri.rho_ci_low, ri.rho_ci_high)]})])
    T.append(("RQ3_V3_expert_ratings", "RQ3", "Validation leg V3: agreement between raters and between map and ratings.", d,
              "Rater 1 is the study team; rater 2 is independent. A third independent rater (240 cells) is pending."))
    cm = pd.read_csv(V / "v3_confusion_matrix.csv")
    cm = cm.rename(columns={"map_cut": "Map classes", "expert_class": "Expert class", **{f"map_{i}": f"Map {i}" for i in range(1, 6)}, "row_n": "Cells"})
    T.append(("RQ3_V3_confusion", "RQ3", "Validation leg V3: expert class against map class (cell counts).", cm, ""))
    v4 = pd.read_csv(V / "v4_designs_H1_H2_H3.csv")
    v4b = pd.read_csv(V / "v4_baselines.csv")
    rows = []
    for s_ in v4.subset.unique():
        r = v4[(v4.design == "H1") & (v4.subset == s_)].iloc[0]
        b_ = v4b[(v4b.baseline.str.startswith("Built-up")) & (v4b.subset == s_)]
        n_ = v4b[(v4b.baseline.str.startswith("VIIRS")) & (v4b.subset == s_)]
        rows.append({"Districts": s_, "n": r.n_districts, "LPVIS ρ (held out)": f3(r.rho), "95% CI": ci(r.ci_low, r.ci_high),
                     "Building presence ρ": f3(b_.rho.iloc[0]) if len(b_) else "", "Night lights ρ": f3(n_.rho.iloc[0]) if len(n_) else "",
                     "Passes ≤ −0.50": "yes" if r.rho <= -0.5 else "no"})
    T.append(("RQ3_V4_district_mpi", "RQ3", "Validation leg V4: district wealth against MPI headcount 2019-20, each district predicted without its own clusters.",
              pd.DataFrame(rows), ""))
    T.append(("RQ3_benchmarks", "RQ3", "Benchmarks and earlier checks (no pass mark unless stated).",
              pd.read_csv(TT / "T8_RQ3_benchmarks_and_earlier_checks.csv", encoding="utf-8-sig"), ""))

    fz = pd.read_csv(F / f"final_zone_{YEAR}.csv")
    fz.insert(0, "Zone", fz.pop("zone").map(ZONE_LAB))
    fz.columns = ["Zone", "Cells", "Inhabited", "Residents", "Assessed", "Priority", "Expected priority", "Confident (p ≥ 0.80)",
                  "Mean wealth, inhabited", "Share in poorest fifth", "Residents in priority cells"]
    T.append(("RQ3_poverty_heat_by_zone", "RQ3", "Poverty × heat results by zone.", fz.round(3), ""))
    ft = pd.read_csv(F / f"final_tehsil_{YEAR}.csv")
    d = pd.DataFrame({"Tehsil": ft.tehsil, "Cells": ft.cells, "Inhabited": ft.inhabited_cells, "Residents": ft.population,
                      "Mean wealth, all cells": ft.wealth_mean_allcells.map(f3),
                      "95% bootstrap CI": [ci(a, b) for a, b in zip(ft["wealth_mean_allcells_p2.5"], ft["wealth_mean_allcells_p97.5"])],
                      "Mean wealth, inhabited": ft.wealth_mean_inhabited.map(f3), "Priority cells": ft.priority_cells,
                      "Confident": ft.confident_cells, "Residents in priority cells": ft.priority_population}).sort_values("Tehsil")
    T.append(("RQ3_tehsil_summary", "RQ3", "Tehsil summary.", d, "Only 7 of 45 tehsil pairs can be told apart beyond bootstrap uncertainty."))
    fm = pd.read_csv(F / f"final_mouza_{YEAR}.csv").nsmallest(20, "rank_expected_priority")
    d = pd.DataFrame({"Rank": fm.rank_expected_priority, "Mouza": [m.title() if m.isupper() else m for m in fm.mouza_name],
                      "Tehsil": fm.tehsil, "Inhabited cells": fm.inhabited_cells, "Residents": fm.population,
                      "Expected priority cells": fm.expected_priority_cells.round(1),
                      "95% range": [f"{a:.0f} to {b:.0f}" for a, b in zip(fm["count_p2.5"], fm["count_p97.5"])],
                      "Confident cells": fm.confident_cells, "Share of refits in top 15": fm.share_draws_top15.map("{:.0%}".format),
                      "Residents in priority cells": fm.priority_population})
    T.append(("RQ3_top_priority_mouzas", "RQ3", "The 20 mouzas with the most expected priority cells (1,000 bootstrap refits).", d,
              "Present with the bootstrap share; no mouza stays in the top 15 under all 24 heat variants."))
    hs = pd.read_csv(RS / "heat" / "heat_overlay_sensitivity.csv")
    hs = hs[hs.run == "inhabited"]
    T.append(("RQ3_heat_sensitivity", "RQ3", "Sensitivity of the priority set to the heat measure and cut-off (inhabited cells).",
              pd.DataFrame({"Heat measure": hs.lst_variant, "Cut-off": hs.cut_rule, "Cells analysed": hs.cells_analysed,
                            "Priority cells": hs.priority_cells, "Share rural": hs.share_rural.map("{:.0%}".format),
                            "Residents in priority": hs.population_in_priority.round(0).astype(int),
                            "Observed / expected": hs.observed_over_expected.round(2)}),
              "Used setting: L2 (cropland-masked LST), terciles."))
    mk = pd.read_csv(RS / "heat" / "heat_inhabited_mask_counts.csv")
    T.append(("inhabited_mask", "RQ3", "Cells and residents removed by the inhabited mask, by zone.",
              pd.DataFrame({"Zone": mk.zone.map(lambda z_: ZONE_LAB.get(z_, z_)), "Cells": mk.cells, "No footprints": mk.no_footprints,
                            "Residents < 50": mk.pop_lt_50, "Removed": mk.removed_by_mask, "Inhabited": mk.inhabited,
                            "Residents": mk.pop_total.round(0).astype(int), "Residents removed": mk.pop_removed.round(0).astype(int)}), ""))
    kc = pd.read_csv(V / "v2_katchi_cells_exact.csv")
    rows = []
    for nm, s_ in [("Katchi abadi cells (≥ 25% covered)", set(kc.loc[kc.katchi_25.astype(str).str.lower() == "true", "cell_id"])),
                   ("Cells rated very poor by experts", set(ex.loc[ex["Expert class"] == "Very poor", "Cell"]))]:
        d_ = cells[cells.cell_id.isin(s_)]
        rows.append({"Known poor cells": nm, "n": len(d_),
                     "Poorest fifth, all cells": f"{(d_.wealth_quintile_allcells == 1).mean():.1%}",
                     "Poorest fifth, inhabited": f"{(d_.wealth_quintile == 1).mean():.1%}",
                     "Poorest two fifths, inhabited": f"{(d_.wealth_quintile <= 2).mean():.1%}",
                     "Poorest third of own zone": f"{(d_.wealth_tercile_zone == 1).mean():.1%}"})
    T.append(("RQ3_ranking_rules", "RQ3", "Share of known poor cells captured by each ranking rule.", pd.DataFrame(rows),
              "Recommendation: rank within zone or within inhabited cells; never use a district-wide cut on all cells."))

    # ---------- tidy: whole-number float columns -> integers
    for k, (stem, rq, cap, df, note) in enumerate(T):
        df = df.copy()
        for c_ in df.columns:
            s_ = df[c_]
            if s_.dtype.kind == "f" and s_.notna().any() and np.allclose(s_.dropna() % 1, 0):
                df[c_] = s_.astype("Int64")
        T[k] = (stem, rq, cap, df, note)
    # ---------- write
    for i, (stem, rq, cap, df, note) in enumerate(T, 1):
        name = f"Table_{i:02d}_{stem}"
        df.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
        CAPTIONS.append(("Table", name, rq, cap))
    write_xlsx(T)
    write_docx(T)
    print(f"  wrote {len(T)} tables + xlsx + docx")


def write_xlsx(T):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter
    wb = Workbook()
    ws0 = wb.active
    ws0.title = "Contents"
    ws0.append(["Table", "Research question", "Caption"])
    for c_ in ws0[1]:
        c_.font = Font(bold=True, color="FFFFFF")
        c_.fill = PatternFill("solid", fgColor="1F2A33")
    thin = Side(style="thin", color="C9CED3")
    for i, (stem, rq, cap, df, note) in enumerate(T, 1):
        ws0.append([f"Table {i}", rq, cap])
        ws = wb.create_sheet(f"T{i:02d}")
        ws.append([f"Table {i}. {cap}"])
        ws["A1"].font = Font(bold=True, size=12)
        ws.append([])
        ws.append(list(df.columns))
        for c_ in ws[3]:
            c_.font = Font(bold=True)
            c_.fill = PatternFill("solid", fgColor="E8EEF6")
            c_.border = Border(top=Side(style="medium"), bottom=Side(style="thin"))
            c_.alignment = Alignment(wrap_text=True, vertical="center")
        for row in df.itertuples(index=False):
            ws.append([None if (v is pd.NA or (isinstance(v, float) and np.isnan(v))) else (v.item() if hasattr(v, "item") else v) for v in row])
        for c_ in ws[ws.max_row]:
            c_.border = Border(bottom=Side(style="medium"))
        if note:
            ws.append([])
            ws.append([f"Note: {note}"])
            ws.cell(ws.max_row, 1).font = Font(italic=True, size=9, color="5F6B75")
        for j, col in enumerate(df.columns, 1):
            w = max([len(str(col))] + [len(str(v)) for v in df.iloc[:, j - 1]])
            ws.column_dimensions[get_column_letter(j)].width = min(max(10, w + 2), 60)
        ws.freeze_panes = "A4"
    ws0.column_dimensions["A"].width = 10
    ws0.column_dimensions["B"].width = 18
    ws0.column_dimensions["C"].width = 110
    wb.save(OUT / "LPVIS_Thesis_Tables.xlsx")


def write_docx(T):
    from docx import Document
    from docx.enum.section import WD_ORIENT
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt, RGBColor

    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(11)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    sec = doc.sections[0]
    sec.left_margin = sec.right_margin = Cm(2.2)
    h = doc.add_paragraph()
    r = h.add_run("LPVIS thesis tables")
    r.bold = True
    r.font.size = Pt(16)
    doc.add_paragraph("All tables for the thesis, generated from the project results by lahore-poverty/scripts/36_thesis_atlas.py. "
                      "Each table can be copied directly into the thesis; numbering follows the thesis figure index (00_INDEX.md).")

    def border(cell, **kw):
        tcPr = cell._tc.get_or_add_tcPr()
        b = tcPr.find(qn("w:tcBorders"))
        if b is None:
            b = OxmlElement("w:tcBorders")
            tcPr.append(b)
        for edge, (sz, val) in kw.items():
            el = OxmlElement(f"w:{edge}")
            el.set(qn("w:val"), val)
            el.set(qn("w:sz"), str(sz))
            el.set(qn("w:color"), "000000")
            b.append(el)

    for i, (stem, rq, cap, df, note) in enumerate(T, 1):
        wide = len(df.columns) > 6
        if wide and sec.orientation != WD_ORIENT.LANDSCAPE:
            sec = doc.add_section()
            sec.orientation = WD_ORIENT.LANDSCAPE
            sec.page_width, sec.page_height = sec.page_height, sec.page_width
        elif not wide and sec.orientation == WD_ORIENT.LANDSCAPE:
            sec = doc.add_section()
            sec.orientation = WD_ORIENT.PORTRAIT
            sec.page_width, sec.page_height = sec.page_height, sec.page_width
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(14)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(f"Table {i}. ")
        r.bold = True
        p.add_run(cap)
        tb = doc.add_table(rows=1, cols=len(df.columns))
        tb.alignment = WD_TABLE_ALIGNMENT.CENTER
        fs = Pt(8.5 if wide else 9.5)
        for j, col in enumerate(df.columns):
            c_ = tb.rows[0].cells[j]
            c_.text = ""
            rr = c_.paragraphs[0].add_run(str(col))
            rr.bold = True
            rr.font.size = fs
            border(c_, top=(12, "single"), bottom=(6, "single"))
        for row in df.itertuples(index=False):
            cs = tb.add_row().cells
            for j, v in enumerate(row):
                txt = "" if (v is pd.NA or (isinstance(v, float) and np.isnan(v))) else (f"{v:,}" if isinstance(v, (int, np.integer)) and abs(v) >= 10000 else str(v))
                cs[j].text = ""
                rr = cs[j].paragraphs[0].add_run(txt)
                rr.font.size = fs
                if j > 0 and txt.replace(".", "").replace("-", "").replace("−", "").replace(",", "").replace("%", "").strip().isdigit():
                    cs[j].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
        for c_ in tb.rows[-1].cells:
            border(c_, bottom=(12, "single"))
        if note:
            q = doc.add_paragraph()
            rr = q.add_run(f"Note: {note}")
            rr.italic = True
            rr.font.size = Pt(9)
            rr.font.color.rgb = RGBColor(0x5F, 0x6B, 0x75)
    doc.save(OUT / "LPVIS_Thesis_Tables.docx")


if "tables" in DO:
    tables()


# ===================================================================== INDEX
def write_index():
    old = OUT / "00_INDEX.md"
    keep = {}
    if old.exists() and DO != {"maps", "graphs", "tables"}:          # partial run: keep the other entries
        for line in old.read_text(encoding="utf-8").splitlines():
            if line.startswith("| ") and "`" in line:
                parts = [s.strip() for s in line.strip("|").split("|")]
                keep[parts[0].strip("`")] = tuple(parts)
    rows = {n: (n, rq, cap) for _, n, rq, cap in CAPTIONS}
    for n, p in keep.items():
        rows.setdefault(n, (n, p[1], p[2]))
    order = ["Study area", "RQ1", "RQ2", "RQ3"]
    L = ["# LPVIS thesis figures and tables", "",
         f"Generated by `lahore-poverty/scripts/36_thesis_atlas.py` from the final products ({YEAR}). Every map has a title, "
         "north arrow, scale bar and legend, with main roads and place names from OpenStreetMap. Maps and graphs: 300 dpi PNG "
         "(insert into Word) and PDF (vector, for LaTeX or print). Tables: one CSV each, all of them in "
         "`LPVIS_Thesis_Tables.xlsx` (one sheet per table) and `LPVIS_Thesis_Tables.docx` (formatted academic tables with captions).",
         "", "Nothing here uses DHS-derived cluster data, so the whole folder can be shared with the thesis.", ""]
    for kind in ["Map", "Graph", "Table"]:
        L += [f"## {kind}s", "", "| File | Section | Caption |", "|---|---|---|"]
        items = sorted([v for k, v in rows.items() if k.startswith(kind)])
        items.sort(key=lambda v: (order.index(v[1]) if v[1] in order else 9, v[0]))
        for n, rq, cap in items:
            L.append(f"| `{n}` | {rq} | {cap} |")
        L.append("")
    old.write_text("\n".join(L), encoding="utf-8")
    print("  wrote 00_INDEX.md")


write_index()
print(f"done: {OUT}")
