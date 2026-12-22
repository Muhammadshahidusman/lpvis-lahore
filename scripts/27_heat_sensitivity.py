"""27  Poverty-heat overlay: audit and sensitivity (no tuning; original 399-cell result kept as labelled baseline).

Stage A (Earth Engine, cached to Dataset/GEE_Exports/heat_extra_cells.csv, so it runs once):
  ESA WorldCover 2021 (v200) class shares per cell; WorldPop 2020 constrained population (pop_age_sex_cons_unadj,
  NOT UN-adjusted: the constrained UN-adjusted layer is not in the EE catalog); LST with cropland (WorldCover 40)
  masked, same Landsat 8/9 C2 L2 May-June 2020-2024 median as step 05; MODIS Aqua night LST (MYD11A2) mean.
Stage B: inhabited mask, LST variants L1/L2/L3/night x cut rules (terciles, quintiles, 40%), Jaccard stability,
  independence refit without NDVI/NDBI/MNDWI, population-weighted tehsil and mouza tables.

Stops if the all-cell L1 tercile baseline does not reproduce 399 priority cells / 388 rural. If the inhabited L1
tercile count falls below 100, the sensitivity and stability tables are written and the script stops there.

Run: python scripts/27_heat_sensitivity.py   (bat_Files/run_27.bat)
"""
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata, spearmanr

from lpvis.config import get_logger, load_config, rpath
from lpvis.cv import block_folds, metrics, spatial_blocks
from lpvis.features import feature_set
from lpvis.models import make_model

log = get_logger("27_heat")
cfg = load_config()
P, E, O = (cfg["paths"][k] for k in ["processed", "gee_exports", "outputs"])
G, M = cfg["gee"], cfg["model"]
SEED = M["random_state"]
MORPH = ["bm_count_ha", "bm_area_median_log", "bm_small_share", "bm_large_share", "bm_area_cv", "bm_cover"]
WC = {10: "tree", 20: "shrub", 30: "grass", 40: "crop", 50: "built", 60: "bare", 80: "water", 90: "wetland"}
LOG: list[str] = []
T0 = time.time()


def note(s=""):
    log.info(s)
    LOG.append(s)


def finish(code=0):
    note(f"total runtime {time.time() - T0:.0f} s")
    (rpath("heat_log.txt")).write_text("\n".join(LOG) + "\n", encoding="utf-8")
    sys.exit(code)


note(f"27_heat_sensitivity started {datetime.now():%Y-%m-%d %H:%M:%S}; seed {SEED}")

# ------------------------------------------------------------------ A. Earth Engine extraction (cached)
cache = E / "heat_extra_cells.csv"
grid = gpd.read_file(P / "grid.gpkg", layer="grid")
if cache.exists():
    ex = pd.read_csv(cache)
    note(f"Earth Engine extras read from cache {cache.name} ({len(ex)} cells)")
else:
    import ee
    ee.Initialize(project=G["project_id"])
    try:
        fc_all = ee.FeatureCollection(G["grid_asset"]); fc_all.size().getInfo()
    except Exception as e:                       # same fallback as step 05: build the grid from the local GeoJSON
        import json
        note(f"grid asset not readable ({e}); using Dataset/Processed/gee_upload/lahore_grid_500m_wgs84.geojson")
        gj = json.loads((P / "gee_upload" / "lahore_grid_500m_wgs84.geojson").read_text(encoding="utf-8"))
        fc_all = ee.FeatureCollection([ee.Feature(ee.Geometry(f["geometry"], None, False),
                                                  {"cell_id": f["properties"]["cell_id"]}) for f in gj["features"]])
    wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
    wc_img = ee.Image.cat([wc.eq(k).rename(f"wc_{v}") for k, v in WC.items()])
    pop = (ee.ImageCollection("WorldPop/GP/100m/pop_age_sex_cons_unadj").filter(ee.Filter.eq("country", "PAK"))
           .filter(ee.Filter.eq("year", 2020)).mosaic().select("population").rename("pop"))
    ym, mm = G["lst_years"], G["lst_months"]

    def prep(img):
        qa = img.select("QA_PIXEL")
        clear = qa.bitwiseAnd(1 << 1).eq(0).And(qa.bitwiseAnd(1 << 3).eq(0)).And(qa.bitwiseAnd(1 << 4).eq(0))
        return img.select("ST_B10").multiply(0.00341802).add(149.0).subtract(273.15).updateMask(clear).rename("lst")

    lst = (ee.ImageCollection("LANDSAT/LC08/C02/T1_L2").merge(ee.ImageCollection("LANDSAT/LC09/C02/T1_L2"))
           .filter(ee.Filter.calendarRange(min(ym), max(ym), "year"))
           .filter(ee.Filter.calendarRange(min(mm), max(mm), "month")).map(prep).median())   # identical to step 05
    l2 = ee.Image.cat([lst.updateMask(wc.neq(40)).rename("l2"), ee.Image.constant(1).rename("one")])
    night = (ee.ImageCollection("MODIS/061/MYD11A2").filter(ee.Filter.calendarRange(min(ym), max(ym), "year"))
             .filter(ee.Filter.calendarRange(min(mm), max(mm), "month")).select("LST_Night_1km")
             .map(lambda i: i.multiply(0.02).subtract(273.15)).mean().resample("bilinear").rename("night"))
    ids = grid.cell_id.tolist()
    parts = []
    for k in range(0, len(ids), 400):
        fc = fc_all.filter(ee.Filter.inList("cell_id", ids[k:k + 400]))
        rows = {}
        for name, img, red, scale in [
                ("wc", wc_img, ee.Reducer.mean(), 10), ("pop", pop, ee.Reducer.sum(), 100),
                ("l2", l2, ee.Reducer.mean().combine(ee.Reducer.count(), sharedInputs=True), 30),
                ("night", night, ee.Reducer.mean(), 250)]:
            for attempt in (1, 2):
                try:
                    out = img.reduceRegions(collection=fc, reducer=red, scale=scale, tileScale=4).getInfo()
                    break
                except Exception as e:
                    if attempt == 2:
                        note(f"STOPPED: Earth Engine refused {name} for cells {k}-{k + 400}: {e}"); finish(1)
                    time.sleep(20)
            for f in out["features"]:
                rows.setdefault(f["properties"]["cell_id"], {}).update(
                    {kk: vv for kk, vv in f["properties"].items() if kk != "cell_id"})
        parts.append(pd.DataFrame.from_dict(rows, orient="index").rename_axis("cell_id").reset_index())
        note(f"  EE cells {k}-{min(k + 400, len(ids))} done")
    ex = pd.concat(parts, ignore_index=True)
    ex = ex.rename(columns={"sum": "pop", "mean": "night", "l2_mean": "l2", "one_count": "n_px", "l2_count": "n_valid"})
    ex["l2_valid_share"] = ex.n_valid / ex.n_px
    ex.to_csv(cache, index=False)
    note(f"Earth Engine extras written to {cache.name}")
ex = ex.rename(columns={"sum": "pop", "mean": "night"})

# ------------------------------------------------------------------ B0. assemble cells and check the baseline
c = gpd.read_file(P / "poverty_heat.gpkg", layer=sorted(n for n in gpd.list_layers(P / "poverty_heat.gpkg").name
                                                          if n.startswith("poverty_heat_"))[-1])
c = pd.DataFrame(c.drop(columns="geometry"))
c = (c.merge(pd.read_csv(E / "grid_bmorph_2023.csv")[["cell_id", "bm_n"]], on="cell_id", how="left")
      .merge(ex, on="cell_id", how="left")
      .merge(pd.DataFrame(grid.drop(columns="geometry"))[["cell_id", "built_share"]], on="cell_id", how="left"))
c["bm_n"] = c.bm_n.fillna(0)
c["pop"] = c["pop"].fillna(0)
c["priority0"] = c.priority.astype(bool)
c["zone"] = c.zone.astype(str)
N = len(c)
note(f"cells {N}; original priority {int(c.priority0.sum())}; rural among them {int((c.priority0 & (c.zone == 'rural')).sum())}; "
     f"expected under independence {N / 9:.1f}")
if int(c.priority0.sum()) != 399 or int((c.priority0 & (c.zone == "rural")).sum()) != 388 or N != 7178:
    note("STOPPED: baseline does not reproduce 399 / 388 / 7178"); finish(1)

# ------------------------------------------------------------------ B1. audit
c["no_buildings"] = c.bm_n == 0
c["inhabited"] = (c.bm_n >= 1) & (c["pop"] >= 50)
wc_cols = [f"wc_{v}" for v in WC.values()]
aud = c[["cell_id", "zone", "tehsil", "mouza_name", "priority0", "bm_n", "no_buildings", "pop", "inhabited",
         "wealth_native", "lst_summer_c", "l2", "l2_valid_share", "night", "built_share"] + wc_cols]
aud.to_csv(rpath("heat_audit.csv"), index=False)
pr = c.priority0
note(f"AUDIT no-footprint cells {int(c.no_buildings.sum())}; among priority {int((c.no_buildings & pr).sum())}")
for v in ["crop", "bare", "built", "tree", "grass", "water"]:
    note(f"AUDIT median {v} share: priority {c.loc[pr, 'wc_' + v].median():.3f} | non-priority {c.loc[~pr, 'wc_' + v].median():.3f}")
note(f"AUDIT priority cells with population < 50: {int((pr & (c['pop'] < 50)).sum())}; population in priority cells "
     f"{c.loc[pr, 'pop'].sum():,.0f}; district total {c['pop'].sum():,.0f} (WorldPop 2020 constrained, unadjusted)")
note(f"AUDIT tercile cuts (all cells): wealth {c.wealth_native.quantile(1/3):.4f} / {c.wealth_native.quantile(2/3):.4f}; "
     f"LST {c.lst_summer_c.quantile(1/3):.3f} / {c.lst_summer_c.quantile(2/3):.3f} C")

# ------------------------------------------------------------------ B2. inhabited mask
mrows = []
for z, g in c.groupby("zone"):
    mrows.append({"zone": z, "cells": len(g), "no_footprints": int(g.no_buildings.sum()),
                  "pop_lt_50": int((g["pop"] < 50).sum()), "removed_by_mask": int((~g.inhabited).sum()),
                  "inhabited": int(g.inhabited.sum()), "pop_total": g["pop"].sum(), "pop_removed": g.loc[~g.inhabited, "pop"].sum()})
mk = pd.DataFrame(mrows)
mk.loc[len(mk)] = {"zone": "all", **{k: mk[k].sum() for k in mk.columns if k != "zone"}}
mk.to_csv(rpath("heat_inhabited_mask_counts.csv"), index=False)
for _, r in mk.iterrows():
    note(f"MASK {r.zone:<11s} cells {r.cells:>5} removed {r.removed_by_mask:>5} (no footprints {r.no_footprints}, "
         f"pop<50 {r.pop_lt_50}) inhabited {r.inhabited:>5}")

# ------------------------------------------------------------------ B3. heat variants
c["L1"] = c.lst_summer_c
c["L2"] = np.where(c.l2_valid_share >= 0.30, c.l2, np.nan)
c["night_lst"] = c.night
note(f"L2: cells with < 30% non-cropland valid pixels set missing: {int(c.L2.isna().sum())}")
inh = c.inhabited
ok = inh & c.night_lst.notna()
note(f"night vs day LST, inhabited cells (n {int(ok.sum())}): Spearman {spearmanr(c.night_lst[ok], c.L1[ok]).statistic:+.3f}")

RULES = {"terciles": 1 / 3, "quintiles": 1 / 5, "40th_pct": 0.40}
VARIANTS = ["L1", "L2", "L3_within_zone", "night_lst"]
lists, srows, top15 = {}, [], {}


def overlay(df, var, q, wealth="wealth_native"):
    d = df.copy()
    if var == "L3_within_zone":
        d = d[d.L1.notna()]
        heat = d.groupby("zone").L1.rank(pct=True)
        hcut = 1 - q
        hot = heat > hcut
        hcut_txt = f"within-zone percentile > {hcut:.3f}"
    else:
        d = d[d[var].notna()]
        hcut = d[var].quantile(1 - q)
        hot = d[var] > hcut
        hcut_txt = f"{var} > {hcut:.3f}"
    wcut = d[wealth].quantile(q)
    poor = d[wealth] <= wcut
    pri = poor & hot
    return d, pri, poor, hot, wcut, hcut_txt


def mouza_top(d, pri, k=15, by="cells"):
    t = d.assign(p=pri, pp=d["pop"] * pri).groupby(["PULSEID", "mouza_name", "tehsil"]).agg(
        cells=("cell_id", "size"), priority_cells=("p", "sum"), priority_pop=("pp", "sum"), pop=("pop", "sum")).reset_index()
    t["share"] = t.priority_cells / t.cells
    key = ["priority_cells", "share"] if by == "cells" else ["priority_pop", "priority_cells"]
    return t.sort_values(key, ascending=False).head(k)


for run, base in [("all_cells", c), ("inhabited", c[inh])]:
    for var in VARIANTS:
        for rn, q in RULES.items():
            d, pri, poor, hot, wcut, htxt = overlay(base, var, q)
            n = len(d)
            exp = n * poor.mean() * hot.mean()
            ids = set(d.cell_id[pri])
            lists[(run, var, rn)] = ids
            top15[(run, var, rn)] = set(mouza_top(d, pri).PULSEID)
            srows.append({"run": run, "lst_variant": var, "cut_rule": rn, "cells_analysed": n,
                          "wealth_cut": round(wcut, 4), "heat_cut": htxt, "priority_cells": int(pri.sum()),
                          "priority_inhabited": int((pri & d.inhabited).sum()),
                          "share_rural": float((d.zone[pri] == "rural").mean()) if pri.any() else np.nan,
                          "population_in_priority": float(d.loc[pri, "pop"].sum()),
                          "expected_if_independent": round(exp, 1), "observed_over_expected": pri.sum() / exp,
                          "baseline": run == "all_cells" and var == "L1" and rn == "terciles"})
sens = pd.DataFrame(srows)
sens.to_csv(rpath("heat_overlay_sensitivity.csv"), index=False)
for _, r in sens.iterrows():
    note(f"OVERLAY {r.run:<10s} {r.lst_variant:<15s} {r.cut_rule:<9s} n {r.cells_analysed:>5} wealth<= {r.wealth_cut:+.4f} "
         f"{r.heat_cut:<34s} priority {r.priority_cells:>4} (inhabited {r.priority_inhabited:>4}) rural {r.share_rural:.0%} "
         f"pop {r.population_in_priority:>9,.0f} exp {r.expected_if_independent:>6.1f} obs/exp {r.observed_over_expected:.2f}")

base_ids = lists[("all_cells", "L1", "terciles")]
jac = [{"run": k[0], "lst_variant": k[1], "cut_rule": k[2], "n_cells": len(v),
        "jaccard_vs_original_399": len(v & base_ids) / len(v | base_ids) if v | base_ids else np.nan,
        "shared_with_original": len(v & base_ids)} for k, v in lists.items()]
robust_all = set.intersection(*top15.values())
robust_terc_inh = set.intersection(*[top15[("inhabited", v, "terciles")] for v in VARIANTS])
names = dict(zip(c.PULSEID, c.mouza_name))
jdf = pd.DataFrame(jac)
jdf.loc[len(jdf)] = {"run": "ROBUST top-15 mouzas in every one of the 24 combinations", "lst_variant": "", "cut_rule": "",
                     "n_cells": len(robust_all), "jaccard_vs_original_399": np.nan,
                     "shared_with_original": "; ".join(sorted(names[p] for p in robust_all))}
jdf.loc[len(jdf)] = {"run": "ROBUST top-15 mouzas in all 4 variants (inhabited, terciles)", "lst_variant": "", "cut_rule": "",
                     "n_cells": len(robust_terc_inh), "jaccard_vs_original_399": np.nan,
                     "shared_with_original": "; ".join(sorted(names[p] for p in robust_terc_inh))}
jdf.to_csv(rpath("heat_stability_jaccard.csv"), index=False)
note(f"robust mouzas, all 24 combinations ({len(robust_all)}): {', '.join(sorted(names[p] for p in robust_all))}")
note(f"robust mouzas, 4 variants x inhabited x terciles ({len(robust_terc_inh)}): "
     f"{', '.join(sorted(names[p] for p in robust_terc_inh))}")

main_n = int(sens[(sens.run == "inhabited") & (sens.lst_variant == "L1") & (sens.cut_rule == "terciles")].priority_cells.iloc[0])
if main_n < 100:
    note(f"STOPPED: inhabited L1 tercile overlay leaves {main_n} priority cells (< 100). Reported as is; Tasks 5-6 not run.")
    finish(0)

# ------------------------------------------------------------------ B5. independence check
dh = pd.read_csv(P / "features_dhs.csv")
dh = dh[dh.keep].dropna(subset=["wealth_mean"]).reset_index(drop=True)
y = dh.wealth_mean.to_numpy(float)
folds = block_folds(spatial_blocks(dh.LONGNUM, dh.LATNUM, M["cv_block_km"]), 5, SEED)
cols = [x for x in feature_set("both") + MORPH if x not in ("ndvi", "ndbi", "mndwi")]
fill = dh[cols].median()
Xd = dh[cols].fillna(fill); Xd["urban"] = dh.urban
Xa = Xd.to_numpy(float)
oof = np.full(len(y), np.nan)
for f in np.unique(folds):
    tr, te = folds != f, folds == f
    oof[te] = make_model("ridge", SEED).fit(Xa[tr], y[tr]).predict(Xa[te])
mcv = metrics(y, oof)
full = make_model("ridge", SEED).fit(Xa, y)
fg = pd.read_csv(P / "features_grid.csv")
fg = fg[fg.year == 2024].copy()
fg["urban"] = (fg.zone != "rural").astype(int)
fg["wealth_noidx"] = full.predict(fg.reindex(columns=list(Xd.columns)).fillna(fill).to_numpy(float))
c = c.merge(fg[["cell_id", "wealth_noidx"]], on="cell_id", how="left")
note(f"INDEPENDENCE refit without NDVI/NDBI/MNDWI: {len(Xd.columns)} predictors, DHS CV rho {mcv['spearman']:.4f} "
     f"(map model 0.8312), alpha {full[-1].alpha_:.4g}")


def partial(a, b, ctrl):
    ra, rb = rankdata(a), rankdata(b)
    Z = np.column_stack([np.ones(len(a))] + [rankdata(x) for x in ctrl])
    ea = ra - Z @ np.linalg.lstsq(Z, ra, rcond=None)[0]
    eb = rb - Z @ np.linalg.lstsq(Z, rb, rcond=None)[0]
    return pearsonr(ea, eb).statistic


irows = []
for run, d in [("all_cells", c), ("inhabited", c[c.inhabited])]:
    for wcol in ["wealth_native", "wealth_noidx"]:
        dd = d.dropna(subset=[wcol, "L1", "built_share", "wc_crop"])
        rho = spearmanr(dd[wcol], dd.L1).statistic
        prho = partial(dd[wcol], dd.L1, [dd.built_share, dd.wc_crop])
        _, pri, *_ = overlay(dd, "L1", 1 / 3, wealth=wcol)
        irows.append({"run": run, "wealth_map": wcol, "cells": len(dd), "spearman_wealth_lst": rho,
                      "partial_ctrl_builtshare_cropshare": prho, "tercile_priority_cells": int(pri.sum()),
                      "jaccard_vs_original_399": len(set(dd.cell_id[pri]) & base_ids) / len(set(dd.cell_id[pri]) | base_ids),
                      "dhs_cv_rho_of_wealth_model": 0.8312 if wcol == "wealth_native" else mcv["spearman"]})
ind = pd.DataFrame(irows)
ind.to_csv(rpath("heat_independence_check.csv"), index=False)
for _, r in ind.iterrows():
    note(f"INDEPENDENCE {r.run:<10s} {r.wealth_map:<14s} rho {r.spearman_wealth_lst:+.3f} partial {r.partial_ctrl_builtshare_cropshare:+.3f} "
         f"tercile priority {r.tercile_priority_cells} jaccard {r.jaccard_vs_original_399:.2f}")

# ------------------------------------------------------------------ B6. population-weighted tables (inhabited, L1, terciles)
d, pri, *_ = overlay(c[c.inhabited], "L1", 1 / 3)
d = d.assign(pri=pri, ppop=d["pop"] * pri, wpop=d.wealth_native * d["pop"])
t7 = d.groupby("tehsil").agg(inhabited_cells=("cell_id", "size"), population=("pop", "sum"), wpop=("wpop", "sum"),
                             priority_cells=("pri", "sum"), priority_population=("ppop", "sum")).reset_index()
t7["pop_weighted_mean_wealth"] = t7.wpop / t7.population
t7["priority_population_share"] = t7.priority_population / t7.population
t7 = t7.drop(columns="wpop").sort_values("pop_weighted_mean_wealth")
t7.to_csv(rpath("tehsil_table7_popweighted.csv"), index=False)
t8 = d.groupby(["PULSEID", "mouza_name", "tehsil"]).agg(inhabited_cells=("cell_id", "size"), population=("pop", "sum"),
                                                        priority_cells=("pri", "sum"), priority_population=("ppop", "sum")).reset_index()
t8["priority_population_share"] = t8.priority_population / t8.population
t8 = t8.sort_values(["priority_population", "priority_cells"], ascending=False).reset_index(drop=True)
t8["rank_new"] = np.arange(1, len(t8) + 1)
old = pd.read_csv(rpath("poverty_heat_mouza.csv")).sort_values(["priority_cells", "priority_share"], ascending=False).head(15)
old_ids = list(old.PULSEID)
new15 = set(t8.head(15).PULSEID)
t8["in_old_top15"] = t8.PULSEID.isin(old_ids)
t8["in_new_top15"] = t8.rank_new <= 15
keep = t8[t8.in_new_top15 | t8.in_old_top15].copy()
keep["status"] = np.select([keep.in_new_top15 & keep.in_old_top15, keep.in_new_top15], ["stays", "new"], "DROPS OUT")
keep.to_csv(rpath("mouza_table8_popweighted.csv"), index=False)
note(f"TABLE 7 total priority population (inhabited, L1 terciles): {t7.priority_population.sum():,.0f} in "
     f"{int(t7.priority_cells.sum())} cells")
note("TABLE 8 old top-15 dropping out: " + ", ".join(keep[keep.status == "DROPS OUT"].mouza_name) )
note("TABLE 8 new entries: " + ", ".join(keep[keep.status == "new"].mouza_name))
finish(0)
