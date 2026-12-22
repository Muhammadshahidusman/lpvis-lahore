"""21  Cross-check LPVIS wealth against the official FBR property valuation table for Lahore.

Source: FBR S.R.O. 1722(I)/2024, 29 Oct 2024, immovable property valuation, Lahore (residential open plot, Rs per marla).
        https://download1.fbr.gov.pk/SROs/20241030Lahore1722.pdf
Inputs: Dataset/External/FBR_Lahore_SRO1722_2024_rates.csv   (parsed from the PDF; one row per valuation area)
        Results/crosscheck/lpvis_places_2024.csv, lpvis_mouzas_2024.csv  (step 20)
Output: Results/crosscheck/official_crosscheck_FBR_places.csv, official_crosscheck_FBR_mouzas.csv, official_crosscheck.md
Run:    python scripts/21_official_crosscheck.py
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
try:
    from lpvis.config import load_config
    O = Path(load_config()["paths"]["outputs"])
    EXT = Path(load_config()["paths"].get("external", ROOT.parent / "Dataset" / "External"))
except Exception:  # noqa: BLE001  (standalone use: python 21_official_crosscheck.py <fbr.csv> <crosscheck_dir>)
    O, EXT = None, None
if len(sys.argv) >= 3:
    FBR_CSV, CC = Path(sys.argv[1]), Path(sys.argv[2])
else:
    FBR_CSV, CC = EXT / "FBR_Lahore_SRO1722_2024_rates.csv", O / "crosscheck"

F = pd.read_csv(FBR_CSV)
F = F[F.res_plot_marla.notna()].copy()
BAD = r"\b(roads?|rd|bazar|bazaar|chowk|market|bus|stand|industrial|industry|commercial|street|link|canal bank|bypass|by pass|highway|gt|mall|boulevard|blvd|hadbast|from|to|upto|along|adda|plaza|mandi|depot|factory)\b"
STOP = {"coop","co","op","society","housing","scheme","mouza","mauza","moza","village","abadi","the","of","ltd","cooperative","hs","chs","phase","sector"}
ALIAS = {"dha":"defence housing authority","ichra":"ichhra","mazang":"mozang","sanda":"sanda","shadbagh":"shad bagh","shalamar":"shalimar","baghbanpura":"baghban pura","kotlakhpat":"kot lakhpat","wapda town":"wapda town"}
def norm(s):
    s = str(s).lower().replace("&"," ")
    s = re.sub(r"[^a-z0-9 ]"," ",s); s = re.sub(r"\s+"," ",s).strip()
    for a,b in ALIAS.items(): s = re.sub(rf"\b{a}\b", b, s)
    return s
def core(s):
    return " ".join(w for w in norm(s).split() if w not in STOP and not w.isdigit() and not re.fullmatch(r"[a-z]?\d+[a-z]?|[ivx]+|[a-z]",w))
F["bad"] = F.area.map(lambda a: bool(re.search(BAD, norm(a))))
F["core"] = F.area.map(core)
G = F[~F.bad & (F.core.str.len()>0)].copy()
GENERIC = {"lahore","city","town","new","old","main","park","garden","model","green","pak"}
COMPAT={"ALLAMAIQBALTOWN":{"Allama Iqbal","Lahore Raiwand","Sadar","Lahore Model Town","Nishter"},
"NISHTARTOWN":{"Nishter","Lahore Model Town","Sadar","Lahore Raiwand","Allama Iqbal"},
"DATAGUNJBUKSHTOWN":{"Lahore City","Ravi","Lahore Model Town","Lahore Shalamar"},
"RAVITOWN":{"Ravi","Lahore City","Lahore Shalamar"},
"SAMANABADTOWN":{"Lahore Model Town","Lahore City","Allama Iqbal"},
"SHALIMARTOWN":{"Lahore Shalamar","Lahore Cantt","Ravi","Wahga"},
"GULBERGTOWN":{"Lahore Model Town","Lahore Cantt","Lahore Shalamar","Lahore City"},
"WAGHATOWN":{"Wahga","Lahore Cantt","Sadar"},
"AZIZBHATTITOWN":{"Lahore Cantt","Wahga","Lahore Shalamar","Sadar"}}
def ok(r):
    towns=[t.upper() for t in r.fbr_town.split("; ")]
    return any(r.tehsil in COMPAT.get(t,set()) for t in towns)


def match(P):
    rows = []
    for _, p in P.iterrows():
        pc = core(p.place_name)
        if not pc or pc in GENERIC or len(pc) < 5:
            continue
        m = G[G.core.map(lambda c: c == pc or c.startswith(pc + " "))]   # place = main name of the FBR area
        if m.empty:
            continue
        rows.append(dict(place_name=p.place_name, level=p.level, tehsil=p.tehsil, zone=p.zone, lat=p.lat, lon=p.lon,
                         wealth=p.wealth, wealth_quintile=p.wq, lst_c=p.lst,
                         fbr_rows=len(m), fbr_res_plot_rs_per_marla=float(m.res_plot_marla.median()),
                         fbr_town="; ".join(sorted(set(m.town.str.title().str.replace(" ", "", regex=False)))),
                         fbr_areas="; ".join(m.area.head(6)), fbr_pdf_pages=",".join(map(str, sorted(set(m.page))))))
    R = pd.DataFrame(rows)
    dup = set(P.place_name.str.lower().value_counts().loc[lambda s: s > 1].index)
    R["fbr_old_town_consistent"] = R.apply(ok, axis=1)
    R["name_unique"] = ~R.place_name.str.lower().isin(dup)
    R["used_in_clean_set"] = R.fbr_old_town_consistent & R.name_unique
    R = R.drop_duplicates(["place_name", "tehsil"])
    return R.sort_values("fbr_res_plot_rs_per_marla").reset_index(drop=True)


rng = np.random.default_rng(42)


def stat(S, label):
    x, y = S.wealth.to_numpy(), np.log10(S.fbr_res_plot_rs_per_marla.to_numpy())
    rho, p = spearmanr(x, y)
    b = [spearmanr(x[i], y[i])[0] for i in (rng.integers(0, len(x), len(x)) for _ in range(5000))]
    lo, hi = np.nanpercentile(b, [2.5, 97.5])
    return dict(set=label, n=len(S), spearman=round(rho, 3), ci95_lo=round(lo, 2), ci95_hi=round(hi, 2), p=float(f"{p:.2g}"))


def md_table(d):
    """Markdown table without the optional 'tabulate' package."""
    d = d.reset_index()
    rows = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * d.shape[1]]
    rows += ["| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |" for r in d.itertuples(index=False)]
    return "\n".join(rows)


Pl = pd.read_csv(CC / "lpvis_places_2024.csv", encoding="utf-8-sig")
Pl = Pl.assign(level="place", wealth=Pl.wealth_1km_mean, wq=Pl.wealth_quintile_district, lst=Pl.lst_1km_mean)
Mz = pd.read_csv(CC / "lpvis_mouzas_2024.csv", encoding="utf-8-sig")
Mz = Mz.assign(level="mouza", place_name=Mz.mouza_name, zone="mouza", wealth=Mz.wealth_mean, wq=Mz.wealth_quintile_mouzas,
               lst=Mz.lst_mean_c)
RP, RM = match(Pl), match(Mz)
RP.to_csv(CC / "official_crosscheck_FBR_places.csv", index=False, encoding="utf-8-sig")
RM.to_csv(CC / "official_crosscheck_FBR_mouzas.csv", index=False, encoding="utf-8-sig")
C = RP[RP.used_in_clean_set]
S = pd.DataFrame([stat(RP, "places, all matches"), stat(C, "places, clean set"),
                  stat(C[C.zone == "urban core"], "places, clean, urban core"),
                  stat(RM, "mouzas, all matches"), stat(RM[RM.used_in_clean_set], "mouzas, clean set")])
C = C.assign(fbr_tercile=pd.qcut(C.fbr_res_plot_rs_per_marla, 3, labels=["low", "middle", "high"]))
T3 = C.groupby("fbr_tercile", observed=True).agg(places=("place_name", "size"),
                                                 fbr_median_rs_marla=("fbr_res_plot_rs_per_marla", lambda s: int(s.median())),
                                                 lpvis_wealth_median=("wealth", "median"),
                                                 share_lpvis_q5=("wealth_quintile", lambda s: round((s == 5).mean(), 2)),
                                                 share_lpvis_q1_q2=("wealth_quintile", lambda s: round((s <= 2).mean(), 2)))
md = ["# LPVIS cross-check against the FBR valuation table", "",
      f"FBR valuation rows parsed: {len(F)} with a residential plot rate; {int(F.bad.sum())} excluded as road frontage, "
      "commercial, industrial or road-segment entries; matching uses the area's main name.", "",
      "## 1. FBR S.R.O. 1722(I)/2024 residential plot rate vs LPVIS wealth", "",
      md_table(S.set_index("set")), "", "Spearman between LPVIS wealth (1 km mean around the place; mouza mean for mouzas) and "
      "log10 FBR residential open-plot rate (Rs/marla). 95% CI from 5,000 bootstrap resamples. Clean set = FBR old-town "
      "consistent with the 2022 tehsil and the place name is unique in OSM.", "",
      "### LPVIS wealth by FBR price tercile (clean places)", "", md_table(T3), ""]
(CC / "official_crosscheck.md").write_text("\n".join(md), encoding="utf-8")
print("\n".join(md))
