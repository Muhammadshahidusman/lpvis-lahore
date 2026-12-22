"""22  Methodology flowchart (thesis / proposal Figure 1).

Draws the LPVIS methodology as a standard flowchart: oval = start/end, parallelogram = data input,
rectangle = process, diamond = decision, wavy document = output. Shaded bands mark the three objectives.
Summer LST enters only as an independent layer in Objective 3 (it is never a model feature). Updated 22 Oct
2026 to the final method: planned (not pre-registered) footprint comparison, four validation legs with
baselines, bootstrap refits, and the overlay on inhabited cells with cropland-masked LST. Updated 25 Nov 2026: the third rater is
shown as validation data, and a leg that misses its mark is reported as a limitation without halting the
overlay (both branches rejoin the pipeline). Updated 28 Nov 2026 after supervisor review: shorter text in
every shape, single-line decisions with yes/no labels clear of the arrows, no in-figure title (the caption
carries it), muted palette and serif type to match the synopsis.

Output: ../Results/figures/flowchart/LPVIS_methodology_flowchart.png (300 dpi), .pdf and .svg
Run:    python scripts/22_methodology_flowchart.py      (or bat_Files/run_22.bat)
Needs:  matplotlib only
"""
from pathlib import Path

import logging

import matplotlib

matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)  # quiet fallback-font notes
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, PathPatch, Polygon
from matplotlib.path import Path as MPath

ROOT = Path(__file__).resolve().parents[2]          # MS_Project/
OUT = ROOT / "Results" / "figures" / "flowchart"
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- style
W, H = 760, 1150                 # drawing units (1 unit = 0.01 inch)
PT = 0.95                        # drawing unit -> font points (sized for a 4.6 in column)
TOP = 44                         # first drawn unit (no title band)
INK, QUIET, EDGE = "#2D3436", "#4F5F67", "#6B6B6B"
COL = {                          # (stroke, fill)
    "term": ("#4F5F67", "#EEF2F4"),   # start / end
    "data": ("#1A7A7A", "#E8F3F2"),   # data input
    "proc": ("#0B3C5D", "#FBFCFD"),   # process
    "dec":  ("#B5862A", "#FBF3E2"),   # decision
    "out":  ("#0B3C5D", "#E3EAF0"),   # output
    "neg":  ("#B5533C", "#FBEDE8"),   # negative branch
}
plt.rcParams["font.family"] = ["Times New Roman", "Liberation Serif", "DejaVu Serif"]

fig = plt.figure(figsize=(W / 100, (H - TOP) / 100))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, TOP)              # y grows downwards, like the SVG version
ax.axis("off")


def text(x, y, s, size=11.5, bold=False, color=INK, ha="center"):
    ax.text(x, y, s, ha=ha, va="center", fontsize=size * PT, fontweight="bold" if bold else "normal",
            color=color, zorder=5)


def lines(cx, cy, rows):
    """rows: list of (text, bold); first row bold heading, 16 units apart, centred on cy."""
    n = len(rows)
    for i, (s, b) in enumerate(rows):
        text(cx, cy + (i - (n - 1) / 2) * 18, s, 12.5 if b else 11.5, b)


def rect(cx, cy, w, h, kind="proc", rows=(), radius=6):
    s, f = COL[kind]
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                                fc=f, ec=s, lw=1.4, zorder=3))
    lines(cx, cy, rows)


def oval(cx, cy, w, h, label):
    rect(cx, cy, w, h, "term", [(label, True)], radius=h / 2)


def para(cx, cy, w, h, rows, sk=14):
    s, f = COL["data"]
    x0, x1, y0, y1 = cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2
    ax.add_patch(Polygon([(x0 + sk, y0), (x1, y0), (x1 - sk, y1), (x0, y1)], closed=True, fc=f, ec=s, lw=1.4, zorder=3))
    lines(cx, cy, rows)


def diamond(cx, cy, w, h, rows):
    s, f = COL["dec"]
    ax.add_patch(Polygon([(cx, cy - h / 2), (cx + w / 2, cy), (cx, cy + h / 2), (cx - w / 2, cy)], closed=True,
                         fc=f, ec=s, lw=1.4, zorder=3))
    lines(cx, cy, rows)


def document(cx, cy, w, h, rows):
    s, f = COL["out"]
    x0, x1, y0, y1 = cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2 - 6
    verts = [(x0, y0), (x1, y0), (x1, y1), (x1 - w / 4, y1 - 12), (cx, y1), (x0 + w / 4, y1 + 12), (x0, y1), (x0, y0)]
    codes = [MPath.MOVETO, MPath.LINETO, MPath.LINETO, MPath.CURVE3, MPath.CURVE3, MPath.CURVE3, MPath.CURVE3,
             MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(verts, codes), fc=f, ec=s, lw=1.4, zorder=3))
    lines(cx, cy - 4, rows)


def band(y0, h, label):
    ax.add_patch(FancyBboxPatch((12, y0), 736, h, boxstyle="round,pad=0,rounding_size=10", fc="#F5F6F7",
                                ec="#DDE1E4", lw=1, zorder=1))
    text(26, y0 + 20, label, 11.5, True, QUIET, ha="left")


def arrow(*pts):
    """Polyline through pts with an arrowhead at the last point."""
    xs, ys = zip(*pts)
    ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color=EDGE, lw=1.3, zorder=2, solid_capstyle="butt")
    ax.annotate("", xy=pts[-1], xytext=pts[-2], zorder=2,
                arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.3", color=EDGE, lw=1.3,
                                shrinkA=0, shrinkB=0))


# ---------------------------------------------------------------- layout
band(104, 264, "OBJECTIVE 1 · Build the feature dataset")
band(380, 282, "OBJECTIVE 2 · Develop the wealth model")
band(672, 330, "OBJECTIVE 3 · Validate and apply")

# connectors (drawn first, under the shapes)
arrow((380, 90), (380, 138))
arrow((136, 202), (136, 220), (340, 220), (340, 240))
arrow((380, 202), (380, 240))
arrow((624, 202), (624, 220), (420, 220), (420, 240))
arrow((380, 288), (380, 310))
arrow((380, 358), (380, 430))
arrow((380, 478), (380, 512))
arrow((510, 552), (542, 552))
arrow((250, 552), (218, 552))
arrow((660, 574), (660, 630), (580, 630))
arrow((100, 574), (100, 630), (180, 630))
arrow((380, 658), (380, 730))
arrow((210, 770), (260, 770))
arrow((500, 770), (542, 770))
arrow((380, 810), (380, 848))
arrow((210, 872), (230, 872))
arrow((380, 896), (380, 914), (250, 914), (250, 932))
arrow((380, 914), (510, 914), (510, 932))
arrow((250, 988), (250, 1040), (310, 1040))
arrow((510, 988), (510, 1006), (380, 1006), (380, 1022))
arrow((660, 792), (660, 872), (530, 872))

# shapes
oval(380, 72, 140, 36, "Start")
para(136, 170, 216, 64, [("Satellite data (GEE)", True), ("embeddings, Landsat,", False), ("VIIRS, Open Buildings", False)])
para(380, 170, 216, 64, [("Survey data", True), ("DHS 2017-18, 346 clusters", False)])
para(624, 170, 216, 64, [("Vector data", True), ("mouzas, land use, OSM", False)])
rect(380, 264, 400, 48, rows=[("Build 500 m grid", True), ("urban, peri-urban and rural zones", False)])
rect(380, 334, 400, 48, rows=[("Feature engineering", True), ("78 predictors per cell and year", False)])
rect(380, 454, 400, 48, rows=[("Train and compare three models", True), ("25 km spatial-block cross-validation", False)])
diamond(380, 552, 260, 80, [("Morphology rule met?", True)])
rect(642, 552, 200, 44, rows=[("Adopt morphology model", True)])
rect(118, 552, 200, 44, rows=[("Keep baseline model", True)])
text(525, 538, "Yes", color=QUIET)
text(235, 538, "No", color=QUIET)
rect(380, 630, 400, 56, rows=[("Predict wealth for every cell", True),
                              ("2017-2024, with intervals and bootstrap refits", False)])
para(112, 770, 188, 64, [("Validation data", True), ("SLUM-i, ratings, MPI", False)])
diamond(380, 770, 240, 80, [("All four legs met?", True)])
rect(642, 770, 200, 44, "neg", [("Report as limitation", True)])
text(520, 756, "No", color=QUIET)
text(390, 829, "Yes", color=QUIET, ha="left")
para(112, 872, 188, 56, [("Independent layers", True), ("summer LST, WorldPop", False)])
rect(380, 872, 300, 48, rows=[("Poverty and heat overlay", True), ("priority cells with probability", False)])
document(250, 960, 200, 60, [("GIS outputs", True), ("maps, Shapefile, GeoTIFF", False)])
document(510, 960, 200, 60, [("Web delivery", True), ("FastAPI service, web map", False)])
oval(380, 1040, 140, 36, "End")

# legend
ax.plot([12, 748], [1078, 1078], color="#DDE1E4", lw=1, zorder=1)
for x, kind, label in [(46, "term", "Start / End"), (196, "data", "Data input"), (338, "proc", "Process"),
                       (470, "dec", "Decision"), (602, "out", "Output")]:
    if kind == "term":
        rect(x, 1110, 44, 22, "term", radius=11)
    elif kind == "data":
        para(x, 1110, 48, 22, [], sk=8)
    elif kind == "proc":
        rect(x, 1110, 44, 22, "proc", radius=4)
    elif kind == "dec":
        diamond(x, 1110, 40, 26, [])
    else:
        document(x, 1112, 44, 26, [])
    text(x + 30, 1110, label, ha="left")

for ext in ("png", "pdf", "svg"):
    f = OUT / f"LPVIS_methodology_flowchart.{ext}"
    fig.savefig(f, dpi=300, facecolor="white")
    print("saved", f)
plt.close(fig)
