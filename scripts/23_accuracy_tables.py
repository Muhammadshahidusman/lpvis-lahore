"""23  Accuracy tables: LPVIS predictions next to independent references, place by place.

There is no measured "true wealth" per place (surveys stop at district level), so each row compares the
2024 prediction with an independent reference:
  FBR places   : official FBR residential plot rate (S.R.O. 1722(I)/2024), 73 clean named places (step 21)
  Expert cells : mean class of two independent raters from imagery, 337 sample cells (labelling sheet)
Agreement = same ranked group (Match), one group apart (Close), two or more apart (Mismatch).

Inputs : ../Results/crosscheck/official_crosscheck_FBR_places.csv, lpvis_cells_2024.csv
         ../Results/labelling/labelling_sheet.csv
Output : ../Results/crosscheck/LPVIS_accuracy_tables_2024.xlsx (+ two CSVs)
Run    : python scripts/23_accuracy_tables.py   (bat_Files/run_23.bat)
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from scipy.stats import spearmanr

ROOT = Path(os.environ.get("LPVIS_ROOT", Path(__file__).resolve().parents[2]))   # MS_Project/
R = ROOT / "Results"
OUT = R / "crosscheck"
LAB = {1: "Very poor", 2: "Poor", 3: "Middle", 4: "Affluent", 5: "Very affluent"}


def gmaps(lat, lon):
    return f"https://www.google.com/maps/@{lat:.5f},{lon:.5f},17z/data=!3m1!1e3"


def agree(d):
    return np.select([d.abs() == 0, d.abs() == 1], ["Match", "Close (±1)"], "Mismatch")


# ---------------------------------------------------------------- FBR places
f = pd.read_csv(OUT / "official_crosscheck_FBR_places.csv", encoding="utf-8-sig")
f = f[f.used_in_clean_set].copy()
f["fq"] = pd.qcut(f.fbr_res_plot_rs_per_marla.rank(method="first"), 5, labels=False) + 1
f["lq"] = pd.qcut(f.wealth.rank(method="first"), 5, labels=False) + 1
A = pd.DataFrame({
    "Place": f.place_name, "Tehsil": f.tehsil, "Zone": f.zone,
    "Reference: FBR plot rate (Rs/marla)": f.fbr_res_plot_rs_per_marla.astype(int),
    "Reference quintile (1 = cheapest)": f.fq,
    "LPVIS predicted wealth (index)": f.wealth.round(3),
    "Predicted quintile (1 = poorest)": f.lq,
    "Quintile difference": f.lq - f.fq, "Agreement": agree(f.lq - f.fq),
    "LPVIS district quintile": f.wealth_quintile, "Summer LST (°C)": f.lst_c,
    "Google Maps": [gmaps(a, b) for a, b in zip(f.lat, f.lon)],
}).sort_values("Reference: FBR plot rate (Rs/marla)", ascending=False)

# ---------------------------------------------------------------- expert cells
s = pd.read_csv(R / "labelling" / "labelling_sheet.csv")
c = pd.read_csv(OUT / "lpvis_cells_2024.csv", encoding="utf-8-sig")
s["em"] = s[["rater_1", "rater_2"]].mean(axis=1)
e = s.dropna(subset=["rater_1"]).merge(c, on="cell_id", suffixes=("_s", ""))
e["ec"] = np.ceil(e.em - 0.5).astype(int)                      # x.5 rounds down: protocol says pick the lower class
shares = e.ec.value_counts().sort_index().cumsum() / len(e)      # predicted classes use the experts' class shares
e["pc"] = (np.searchsorted(shares.values, e.wealth.rank(pct=True, method="first").values, side="left") + 1).clip(1, 5)
B = pd.DataFrame({
    "Cell": e.cell_id, "Nearest place": e.nearest_place, "Mouza": e.mouza_name, "Tehsil": e.tehsil, "Zone": e.zone,
    "Rater 1 class": e.rater_1.astype("Int64"), "Rater 2 class": e.rater_2.astype("Int64"),
    "Reference: expert mean (1-5)": e.em.round(2), "Expert class": e.ec.map(LAB),
    "LPVIS predicted wealth (index)": e.wealth.round(3),
    "80% interval low": e.wealth_lo80.round(2), "80% interval high": e.wealth_hi80.round(2),
    "Predicted class (expert class shares)": e.pc.map(LAB),
    "Class difference": e.pc - e.ec, "Agreement": agree(e.pc - e.ec),
    "Summer LST (°C)": e.lst_c, "Priority cell (poor + hot)": np.where(e.priority == 1, "Yes", "No"),
    "Google Maps": e.google_maps,
}).sort_values("Reference: expert mean (1-5)")


# ---------------------------------------------------------------- summary + README
def shares_pct(x):
    v = pd.Series(x).value_counts(normalize=True)
    return [round(100 * v.get(k, 0), 1) for k in ["Match", "Close (±1)", "Mismatch"]]


S = pd.DataFrame([
    ["Official land value (FBR S.R.O. 1722(I)/2024)", "Named places, clean set", len(A),
     round(spearmanr(f.wealth, np.log(f.fbr_res_plot_rs_per_marla))[0], 3)] + shares_pct(A.Agreement),
    ["Expert visual rating (2 raters, Esri imagery)", "500 m sample cells", len(B),
     round(spearmanr(e.em, e.wealth)[0], 3)] + shares_pct(B.Agreement),
], columns=["Reference", "Unit", "n", "Spearman rho", "Match %", "Close (±1) %", "Mismatch %"])
S["Match or close %"] = S["Match %"] + S["Close (±1) %"]
README = pd.DataFrame({"Note": [
    "LPVIS accuracy tables, 2024 predictions. No measured 'true wealth' exists per place: household surveys are not published below district level.",
    "Each row compares the LPVIS prediction with an independent reference: the official FBR residential plot rate (named places) or the mean class two experts gave from imagery (sample cells).",
    "LPVIS predicted wealth is a relative index (higher = richer; district range about -0.9 to +2.6). Compare ranks, not raw numbers.",
    "Agreement compares ranked groups: Match = same group, Close = one group apart, Mismatch = two or more apart.",
    "FBR sheet: both sides split into quintiles among the 73 places. Expert sheet: predictions grouped into five classes with the same shares the experts used.",
    "Land value also reflects location and market, so moderate agreement is expected there; the expert comparison is closer to what the map measures.",
    "Estimates are for areas, never for judging individual households.",
]})

fn = OUT / "LPVIS_accuracy_tables_2024.xlsx"
with pd.ExcelWriter(fn, engine="openpyxl") as w:
    README.to_excel(w, sheet_name="README", index=False)
    S.to_excel(w, sheet_name="Summary", index=False)
    A.to_excel(w, sheet_name="FBR places", index=False)
    B.to_excel(w, sheet_name="Expert cells", index=False)
wb = load_workbook(fn)
fills = {"Match": "D9EFDC", "Close (±1)": "FFF2CC", "Mismatch": "F4CCCC"}
for ws in wb:
    for cell in ws[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="2B6F8E")
        cell.alignment = Alignment(wrap_text=True, vertical="center")
    ws.freeze_panes = "B2"
    for col in ws.columns:
        width = max(len(str(x.value or "")) for x in col[:80]) + 2
        ws.column_dimensions[col[0].column_letter].width = min(max(10, width), 150 if ws.title == "README" else 48)
    hdr = [x.value for x in ws[1]]
    if "Agreement" in hdr:
        j = hdr.index("Agreement")
        for row in ws.iter_rows(min_row=2):
            if row[j].value in fills:
                row[j].fill = PatternFill("solid", fgColor=fills[row[j].value])
wb.save(fn)
A.to_csv(OUT / "accuracy_FBR_places_2024.csv", index=False, encoding="utf-8-sig")
B.to_csv(OUT / "accuracy_expert_cells_2024.csv", index=False, encoding="utf-8-sig")
print(S.to_string(index=False))
print("saved", fn)
