"""11  Predict relative wealth for every Lahore cell and year, with intervals.

Two versions per cell (the scale-mismatch check from the proposal):
  native   : features of the 500 m cell itself
  smoothed : features averaged over cells within 2 km (the DHS training scale)

Outputs
  Dataset/Processed/wealth_500m.csv          cell x year predictions, interval, flags
  Dataset/Processed/wealth_500m.gpkg         latest year with geometry (for QGIS/ArcGIS and the API)
  Dataset/Processed/wealth_mouza.csv, wealth_tehsil.csv   building-weighted summaries

Run:  python scripts/11_predict_grid.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd

from lpvis.config import get_logger, load_config
from lpvis.features import smooth_features

log = get_logger("11_predict")
cfg = load_config()
P, O = cfg["paths"]["processed"], cfg["paths"]["outputs"]

meta = json.loads((O / "models" / "best_model.json").read_text())
model = joblib.load(O / "models" / "best_model.joblib")
qinfo_path = O / "models" / "qrf.json"
qrf = joblib.load(O / "models" / "qrf.joblib") if qinfo_path.exists() else None
qinfo = json.loads(qinfo_path.read_text()) if qrf else None

feat = pd.read_csv(P / "features_grid.csv")
feats = [c for c in meta["features"] if c != "urban"]
feat["urban"] = (feat.zone != "rural").astype(int)
out = []
for year, g in feat.groupby("year"):
    g = g.copy()
    X = g.reindex(columns=meta["features"]).fillna(meta["fill_values"])
    g["wealth_native"] = model.predict(X.to_numpy(float))
    sm = smooth_features(g, g.x.to_numpy(), g.y.to_numpy(), feats, radius=2000)
    Xs = X.copy()
    Xs[feats] = sm.fillna(meta["fill_values"])
    g["wealth_smoothed"] = model.predict(Xs.to_numpy(float))
    if qrf is not None:
        q = qrf.predict(X.to_numpy(float), quantiles=qinfo["quantiles"])
        adj = qinfo["conformal_adjustment"]
        if qinfo.get("centering") == "point":   # interval centred on the mapped estimate (see step 10)
            k, eps = qinfo["scale_k"], qinfo.get("half_width_eps", 0.05)
            a, b = np.maximum(q[:, 1] - q[:, 0], eps), np.maximum(q[:, 2] - q[:, 1], eps)
            p = g.wealth_native.to_numpy()
            g["wealth_lo"], g["wealth_q50"], g["wealth_hi"] = p - k * a, q[:, 1], p + k * b
        else:
            g["wealth_lo"], g["wealth_q50"], g["wealth_hi"] = q[:, 0] - adj, q[:, 1], q[:, 2] + adj
        g["interval_width"] = g.wealth_hi - g.wealth_lo
        g["wide_interval"] = g.interval_width >= g.interval_width.quantile(0.9)
    g["wealth_pct"] = g.wealth_native.rank(pct=True)
    g["wealth_quintile"] = np.ceil(g.wealth_pct * 5).clip(1, 5).astype(int)
    out.append(g)
    log.info(f"{year}: {len(g):,} cells; native vs smoothed Spearman "
             f"{g[['wealth_native', 'wealth_smoothed']].corr('spearman').iloc[0, 1]:.3f}")

pred = pd.concat(out, ignore_index=True)
keep = ["cell_id", "year", "zone", "PULSEID", "mouza_name", "tehsil", "wealth_native", "wealth_smoothed",
        "wealth_lo", "wealth_q50", "wealth_hi", "interval_width", "wide_interval", "wealth_pct",
        "wealth_quintile", "bld_density_log", "lst_summer_c", "frac_in_district"]
pred = pred[[c for c in keep if c in pred]]
pred.to_csv(P / "wealth_500m.csv", index=False)

# building-weighted summaries (cells with no buildings get a tiny weight)
dens = np.expm1(pred["bld_density_log"]).fillna(0) if "bld_density_log" in pred else pd.Series(1.0, index=pred.index)
pred["w"] = dens.clip(lower=1) * pred.frac_in_district
for unit, fname in [(["PULSEID", "mouza_name", "tehsil"], "wealth_mouza.csv"), (["tehsil"], "wealth_tehsil.csv")]:
    s = pred.groupby(unit + ["year"]).apply(lambda d: pd.Series({
        "wealth_mean": np.average(d.wealth_native, weights=d.w), "n_cells": len(d),
        "share_bottom_quintile": np.average(d.wealth_quintile == 1, weights=d.w)})).reset_index()
    s.to_csv(P / fname, index=False)

latest = pred.year.max()
grid = gpd.read_file(P / "grid.gpkg", layer="grid")[["cell_id", "geometry"]]
gg = grid.merge(pred[pred.year == latest].drop(columns="w"), on="cell_id")
gg.to_file(P / "wealth_500m.gpkg", layer=f"wealth_{latest}", engine="pyogrio")
log.info(f"wrote wealth_500m.csv/.gpkg (latest year {latest}), wealth_mouza.csv, wealth_tehsil.csv")
