"""04  PSLM 2019-20 asset wealth index: households, districts, Lahore PSUs.

Uses 35 durable assets (sech) + 8 housing indicators (secf1, secf2), first principal component,
sign fixed so that owning a car raises the score. Same method as the DHS wealth index.

Outputs (Dataset/Processed/)
  pslm_households.csv     hhcode, district, region, psu7, ebcode, weight, wealth_index, heat-coping assets
  pslm_districts.csv      one row per district: weighted mean index, households, urban share
  pslm_lahore_psu.csv     one row per Lahore PSU (225): mean index, ebcode groups, heat-coping shares
  pslm_loadings.csv       PCA loading of every indicator

Run:  python scripts/04_pslm_wealth_index.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from lpvis.config import get_logger, load_config
from lpvis.wealth import HEAT_COPING, pca_wealth_index, pslm_indicator_matrix

log = get_logger("04_pslm")
cfg = load_config()
P = cfg["paths"]["processed"]
D = cfg["paths"]["raw"] / cfg["inputs"]["pslm_dir"]
LAHORE = 218


def read(name, **kw):
    return pd.read_stata(D / f"{name}.dta", convert_categoricals=False, **kw)


info = read("info")
info = info[info.int_status == 1][["hhcode", "psu", "province", "district", "ebcode"]].copy()
info["psu7"] = np.floor(info.psu).astype(int)
weights = read("weight_file")[["psu", "weights"]].rename(columns={"psu": "psu7"})
sech, secf1, secf2 = read("sech"), read("secf1"), read("secf2")
district_names = pd.io.stata.StataReader(D / "sech.dta").value_labels()["district"]
log.info(f"completed households {len(info):,}")

X = pslm_indicator_matrix(sech, secf1, secf2)
X = X.loc[X.index.intersection(info.hhcode)]
score, load, expl = pca_wealth_index(X, anchor="car")
log.info(f"indicators {X.shape[1]}, households {len(X):,}, PC1 explains {expl:.1%}")

hh = (info.set_index("hhcode").join(score, how="inner")
      .join(secf1.set_index("hhcode")["region"], how="left"))
hh["weights"] = hh.psu7.map(weights.set_index("psu7")["weights"])
hh = hh.join(X[[c for c in HEAT_COPING if c in X.columns]], how="left")
hh.index.name = "hhcode"
hh["urban"] = (hh.region == 2).astype(int)
hh["district_name"] = hh.district.map(lambda c: district_names.get(int(c), str(c)))
log.info(f"weights matched for {hh.weights.notna().mean():.1%} of households")


def wmean(g, col="wealth_index"):
    w = g.weights.fillna(0)
    return np.average(g[col], weights=w) if w.sum() > 0 else g[col].mean()


dist = hh.groupby(["district", "district_name"]).apply(lambda g: pd.Series({
    "wealth_mean": wmean(g), "n_households": len(g), "n_psu": g.psu7.nunique(),
    "urban_share": wmean(g, "urban"), "province": int(g.province.iloc[0]),
})).reset_index().sort_values("wealth_mean", ascending=False)

L = hh[hh.district == LAHORE].copy()
L["eb"] = L.ebcode.astype("int64").astype(str).str.zfill(9)
psu = L.groupby("psu7").apply(lambda g: pd.Series({
    "ebcode": g.eb.iloc[0], "eb3": g.eb.iloc[0][:3], "eb5": g.eb.iloc[0][:5],
    "n_households": len(g), "wealth_mean": g.wealth_index.mean(), "wealth_sd": g.wealth_index.std(),
    **{f"share_{c}": g[c].mean() for c in HEAT_COPING if c in g},
})).reset_index()

punjab = dist[dist.province == 2].reset_index(drop=True)
rank = int(punjab.index[punjab.district == LAHORE][0]) + 1
log.info(f"Lahore rank in Punjab: {rank} of {len(punjab)}")
log.info(f"SD between all {len(dist)} districts: {dist.wealth_mean.std():.2f}; "
         f"SD between {len(psu)} Lahore PSUs: {psu.wealth_mean.std():.2f}")
log.info("Lahore heat-coping ownership: " +
         ", ".join(f"{c} {L[c].mean():.1%}" for c in HEAT_COPING if c in L))

hh.reset_index().to_csv(P / "pslm_households.csv", index=False)
dist.to_csv(P / "pslm_districts.csv", index=False)
psu.to_csv(P / "pslm_lahore_psu.csv", index=False)
load.rename("loading").sort_values(ascending=False).to_csv(P / "pslm_loadings.csv")
log.info("wrote pslm_households.csv, pslm_districts.csv, pslm_lahore_psu.csv, pslm_loadings.csv")
