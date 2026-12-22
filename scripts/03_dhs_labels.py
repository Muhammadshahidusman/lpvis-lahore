"""03  DHS 2017-18 cluster wealth labels.

Needs the household recode PKHR71FL.DTA (download PKHR71DT from dhsprogram.com).
  hv001 cluster, hv005 household weight (x 1e6), hv025 urban/rural,
  hv270 wealth quintile, hv271 wealth factor score (x 1e5)

Output
  Dataset/Processed/dhs_clusters.csv   one row per cluster: wealth label + location + flags
  base.gpkg layer dhs_clusters

Run:  python scripts/03_dhs_labels.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import geopandas as gpd
import numpy as np
import pandas as pd

from lpvis.config import get_logger, load_config, raw_path

log = get_logger("03_dhs")
cfg = load_config()
P = cfg["paths"]["processed"]

hr_path = raw_path(cfg, "dhs_hr")
if not hr_path.exists():
    sys.exit(f"Missing {hr_path}. Download PKHR71DT (Stata) from dhsprogram.com and unzip it there.")

cols = ["hv001", "hv005", "hv024", "hv025", "hv270", "hv271"]
hr = pd.read_stata(hr_path, columns=cols, convert_categoricals=False)
hr["w"] = hr.hv005 / 1e6
hr["wealth"] = hr.hv271 / 1e5
log.info(f"households {len(hr):,}, clusters {hr.hv001.nunique()}")


# hv005 is a cluster-level design weight: identical for every household in a cluster, so the
# within-cluster weighted mean equals the plain mean. Some clusters (AJK / Gilgit-Baltistan, sampled
# separately) carry hv005 = 0 in the national weight, which broke np.average. Plain means are exact here;
# the cluster weight is kept as a column for national-level weighted summaries.
zero = hr.groupby("hv001").w.sum().eq(0)
log.info(f"clusters with zero national weight hv005: {int(zero.sum())} "
         f"(regions hv024 {sorted(hr[hr.hv001.isin(zero[zero].index)].hv024.unique().tolist())})")
cl = (hr.assign(poorest40=hr.hv270 <= 2)
        .groupby("hv001")
        .agg(wealth_mean=("wealth", "mean"), wealth_sd=("wealth", "std"),
             poorest40_share=("poorest40", "mean"), n_households=("wealth", "size"),
             cluster_weight=("w", "first"), hv024=("hv024", "first"))
        .reset_index().rename(columns={"hv001": "DHSCLUST"}))
cl["weight_zero"] = cl.cluster_weight.eq(0)
pts = gpd.read_file(P / "base.gpkg", layer="dhs_points")
cl = pts.merge(cl, on="DHSCLUST", how="inner")
missing = set(pts.DHSCLUST) - set(cl.DHSCLUST)
log.info(f"clusters with GPS and wealth: {len(cl)}; GPS points with no households: {len(missing)}")
log.info(f"training clusters (GPS only): {int(cl.keep.sum())}; Lahore clusters: {int(cl.in_lahore.sum())}")
log.info("wealth by region:\n" + cl.groupby("DHSREGNA").wealth_mean.agg(["count", "mean"]).round(2).to_string())

cl.drop(columns="geometry").to_csv(P / "dhs_clusters.csv", index=False)
cl.to_file(P / "base.gpkg", layer="dhs_clusters", engine="pyogrio")
log.info("wrote dhs_clusters.csv")
