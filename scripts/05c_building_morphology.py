"""05c  Building-footprint morphology features (Open Buildings v3). Part of the map model (feature set both_morph);
     step 18 is the ablation that tested them under a pre-registered rule.

Source: Google Open Buildings v3 polygons, confidence >= 0.75 (one imagery epoch, about 2022-23).
For every DHS cluster buffer and every Lahore 500 m cell:
  bm_n            number of buildings touching the polygon
  bm_count_ha     buildings per hectare
  bm_area_median  median footprint area, m2   (07 takes the log)
  bm_area_cv      coefficient of variation of footprint area
  bm_small_share  share of buildings < 60 m2
  bm_large_share  share of buildings > 250 m2
  bm_cover        total footprint area / polygon area
A building touching two polygons counts in both (small edge effect, same rule for DHS and grid).

Exports to Drive/LPVIS_exports:  dhs_bmorph_2023.csv, grid_bmorph_2023.csv
Run:  run_05c.bat            (starts both tasks, about 10-40 min on Earth Engine)
      run_05c.bat --status   (shows task progress)
"""
import argparse
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("gee05", HERE / "05_gee_export.py")
gee05 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gee05)          # reuses target_fc, config G and the logger setup (no exports run on import)

import ee

G, log = gee05.G, gee05.get_logger("05c_bmorph")
PROPS = ["bm_n", "bm_count_ha", "bm_area_median", "bm_area_cv", "bm_small_share", "bm_large_share", "bm_cover"]


def morph(f):
    g = f.geometry()
    ha = g.area(10).divide(1e4)
    b = (ee.FeatureCollection("GOOGLE/Research/open-buildings/v3/polygons")
         .filterBounds(g).filter(ee.Filter.gte("confidence", 0.75)))
    n = b.size()
    st = ee.Dictionary(b.reduceColumns(
        ee.Reducer.median().combine(ee.Reducer.mean(), "", True)
        .combine(ee.Reducer.stdDev(), "", True).combine(ee.Reducer.sum(), "", True), ["area_in_meters"]))
    small = b.filter(ee.Filter.lt("area_in_meters", 60)).size()
    large = b.filter(ee.Filter.gt("area_in_meters", 250)).size()
    has = n.gt(0)
    safe = n.max(1)
    mean = ee.Number(ee.Algorithms.If(has, st.get("mean"), 0))
    sd = ee.Number(ee.Algorithms.If(has, st.get("stdDev"), 0))
    return f.set({
        "bm_n": n,
        "bm_count_ha": n.divide(ha),
        "bm_area_median": ee.Algorithms.If(has, st.get("median"), None),
        "bm_area_cv": ee.Algorithms.If(has, sd.divide(mean.max(1e-6)), None),
        "bm_small_share": ee.Algorithms.If(has, small.divide(safe), None),
        "bm_large_share": ee.Algorithms.If(has, large.divide(safe), None),
        "bm_cover": ee.Number(ee.Algorithms.If(has, st.get("sum"), 0)).divide(ha.multiply(1e4)),
    })


def grid_chunks(n_parts):
    """Split the Lahore grid into n_parts smaller collections (same cells, same rule), run as parallel tasks."""
    import json
    gj = json.loads((gee05.UP / "lahore_grid_500m_wgs84.geojson").read_text(encoding="utf-8"))
    feats = gj["features"]
    size = -(-len(feats) // n_parts)
    for k in range(n_parts):
        part = feats[k * size:(k + 1) * size]
        yield k + 1, ee.FeatureCollection([ee.Feature(ee.Geometry(f["geometry"], None, False),
                                                      {"cell_id": f["properties"]["cell_id"]}) for f in part])


def run_parts(n_parts):
    for k, fc in grid_chunks(n_parts):
        name = f"grid_bmorph_2023_part{k:02d}"
        task = ee.batch.Export.table.toDrive(collection=fc.map(morph), description=name, folder=G["drive_folder"],
                                             fileNamePrefix=name, fileFormat="CSV", selectors=["cell_id"] + PROPS)
        task.start()
        log.info(f"started {name}  (task {task.id})")


def run(targets, test):
    for tgt in targets:
        fc, idp, _ = gee05.target_fc(tgt)
        out = fc.map(morph)
        if test:                                    # quick sanity check on 3 polygons, nothing exported
            log.info(f"{tgt} sample: {out.limit(3).select([idp] + PROPS).getInfo()['features']}")
            continue
        name = f"{tgt}_bmorph_2023"
        task = ee.batch.Export.table.toDrive(collection=out, description=name, folder=G["drive_folder"],
                                             fileNamePrefix=name, fileFormat="CSV", selectors=[idp] + PROPS)
        task.start()
        log.info(f"started {name}  (task {task.id})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", default=["dhs", "grid"], choices=["dhs", "grid"])
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--test", action="store_true", help="print 3 sample polygons per target, no export")
    ap.add_argument("--grid-parts", type=int, default=0, help="export the grid as N parallel parts instead")
    a = ap.parse_args()
    ee.Initialize(project=G["project_id"])
    if a.status:
        gee05.status()
    elif a.grid_parts:
        run_parts(a.grid_parts)
    else:
        run(a.targets, a.test)
