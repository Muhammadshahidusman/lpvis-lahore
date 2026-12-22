"""37  Conceptual framework (synopsis Figure 1).

Heat-poverty risk as the overlap of hazard, exposure and vulnerability (IPCC risk framing).
Redrawn 28 Nov 2026 after supervisor review: no multiplication formula in the risk box (the method
crosses wealth and heat terciles on inhabited cells), right-angled connectors only, independent checks
shown as a dashed test of the vulnerability estimate, serif type to match the synopsis.

Output: ../Results/figures/framework/LPVIS_conceptual_framework.png (300 dpi), .pdf and .svg
Run:    python scripts/37_conceptual_framework.py
Needs:  matplotlib only
"""
from pathlib import Path

import logging

import matplotlib

matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)  # quiet fallback-font notes
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

try:
    ROOT = Path(__file__).resolve().parents[2]          # MS_Project/
    OUT = ROOT / "Results" / "figures" / "framework"
except IndexError:
    OUT = Path(".")
OUT.mkdir(parents=True, exist_ok=True)

W, H = 780, 448                      # drawing units (1 unit = 0.01 inch)
INK, LINE, MUTED = "#2D3436", "#4A4A4A", "#5A6B73"
STYLE = {                            # (stroke, fill, title colour)
    "input": ("#5A6B73", "#F4F6F8", "#2D3436"),
    "hazard": ("#B5533C", "#FBEDE8", "#9A4330"),
    "exposure": ("#1A7A7A", "#E8F3F2", "#155F5F"),
    "vuln": ("#0B3C5D", "#E8EEF4", "#0B3C5D"),
    "risk": ("#8E3B2B", "#F7E1DA", "#7A3123"),
    "use": ("#4F5F67", "#F2F4F5", "#2D3436"),
    "check": ("#7A8C94", "#FFFFFF", "#4F5F67"),
}
plt.rcParams["font.family"] = ["Times New Roman", "Liberation Serif", "DejaVu Serif"]

fig = plt.figure(figsize=(W / 100, H / 100))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis("off")


def box(x, y, w, h, kind, title, rows, caps=False, dashed=False):
    s, f, tc = STYLE[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=5", fc=f, ec=s,
                                lw=1.3, ls=(0, (4, 3)) if dashed else "-", zorder=3))
    n = len(rows)
    cy = y + h / 2
    top = cy - (n * 15 + 20) / 2 + 9
    ax.text(x + w / 2, top, title.upper() if caps else title, ha="center", va="center", fontsize=11,
            fontweight="bold", color=tc, zorder=4)
    for i, r in enumerate(rows):
        ax.text(x + w / 2, top + 21 + i * 15, r, ha="center", va="center", fontsize=10, color=INK, zorder=4)


def line(*pts, dashed=False):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=LINE, lw=1.1, ls=(0, (4, 3)) if dashed else "-", zorder=2, solid_capstyle="butt")


def arrow(p0, p1, dashed=False):
    ax.annotate("", xy=p1, xytext=p0, zorder=2,
                arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.25", color=LINE, lw=1.1,
                                ls=(0, (4, 3)) if dashed else "-", shrinkA=0, shrinkB=0))


def header(x, s):
    ax.text(x, 16, s, ha="center", va="center", fontsize=10, style="italic", color=MUTED)


# columns
LX, LW = 10, 200          # estimation inputs
CX, CW = 262, 230         # risk components
RX, RW = 562, 208         # risk and use
header(LX + LW / 2, "Estimating vulnerability")
header(CX + CW / 2, "Components of risk")
header(RX + RW / 2, "Result and use")

# component rows (y, height)
ROWS = [(36, 78), (136, 78), (236, 78)]
box(CX, ROWS[0][0], CW, ROWS[0][1], "hazard", "Hazard", ["Summer land surface temperature", "(Landsat 8/9, May and June)"], caps=True)
box(CX, ROWS[1][0], CW, ROWS[1][1], "exposure", "Exposure", ["Inhabited cells", "(Open Buildings, WorldPop)"], caps=True)
box(CX, ROWS[2][0], CW, ROWS[2][1], "vuln", "Vulnerability", ["Low relative household wealth", "per 500 m cell"], caps=True)

# inputs to vulnerability, merged on one bus
box(LX, 196, LW, 72, "input", "Open satellite features", ["embeddings, spectral indices,", "night lights, building form"])
box(LX, 286, LW, 64, "input", "Survey labels", ["DHS 2017-18 wealth index,", "346 GPS-located clusters"])
BUS = 236
line((LX + LW, 232), (BUS, 232))
line((LX + LW, 318), (BUS, 318))
line((BUS, 232), (BUS, 318))
arrow((BUS, 275), (CX, 275))
ax.text((BUS + CX) / 2 + 1, 352 - 70, "", fontsize=1)
ax.text(LX + LW / 2, 368, "related through an interpretable model", ha="center", va="center", fontsize=9.5,
        style="italic", color=MUTED)

# independent checks test the vulnerability estimate
box(CX, 370, CW, 64, "check", "Independent checks", ["validation legs V1 to V4,", "baselines, 80% intervals"], dashed=True)
arrow((CX + CW / 2, 370), (CX + CW / 2, ROWS[2][0] + ROWS[2][1]), dashed=True)
ax.text(CX + CW / 2 + 8, 342, "tested by", ha="left", va="center", fontsize=9.5, style="italic", color=MUTED)

# components merge into risk
JX = 527
for y, h in ROWS:
    line((CX + CW, y + h / 2), (JX, y + h / 2))
line((JX, ROWS[0][0] + ROWS[0][1] / 2), (JX, ROWS[2][0] + ROWS[2][1] / 2))
RY, RH = 120, 110
arrow((JX, RY + RH / 2), (RX, RY + RH / 2))
box(RX, RY, RW, RH, "risk", "Heat-poverty risk", ["Overlap of the three:", "inhabited cells in the poorest", "and hottest thirds, each with", "a bootstrap probability"], caps=True)

UY, UH = 290, 94
arrow((RX + RW / 2, RY + RH), (RX + RW / 2, UY))
box(RX, UY, RW, UH, "use", "Planning use", ["Priority neighbourhoods for", "cooling centres, registration", "camps and water points"], caps=True)

for ext in ("png", "pdf", "svg"):
    f = OUT / f"LPVIS_conceptual_framework.{ext}"
    fig.savefig(f, dpi=300, facecolor="white")
    print("saved", f)
plt.close(fig)
