"""05  Earth Engine feature extraction -> CSV exports in your Google Drive folder LPVIS_exports.

Runs on YOUR PC under YOUR Earth Engine login. Nothing is sent anywhere else.
One-time setup:
    conda activate lpvis
    earthengine authenticate          # opens a browser; log in with your Google account
    edit config.yaml -> gee.project_id

Features per polygon and year
  embeddings : Satellite Embedding V1 (AlphaEarth), 64 bands, mean (+ sd for grid/DHS)
  classic    : Landsat 8/9 NDVI/NDBI/MNDWI (cloud-masked annual median), VIIRS annual radiance,
               Open Buildings 2.5D Temporal presence, height, density (per km2)
  lst        : Landsat 8/9 summer (May-June) land surface temperature, deg C
  districts  : building-weighted SUMS of embeddings + classic for every Pakistan district (FAO GAUL L2),
               used for the PSLM joint model (07 divides by the weight sum)

Targets: grid (Lahore 500 m cells), dhs (cluster buffers), districts (Pakistan)

Examples
  python scripts/05_gee_export.py --what embeddings classic --targets dhs --years 2017 2018
  python scripts/05_gee_export.py --what embeddings classic --targets grid
  python scripts/05_gee_export.py --what lst --targets grid
  python scripts/05_gee_export.py --what districts --years 2019
  python scripts/05_gee_export.py --status          # list running tasks
Then download the CSVs from Drive/LPVIS_exports into Dataset/GEE_Exports/ (or ask Claude to fetch them).
"""
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import ee

from lpvis.config import get_logger, load_config

log = get_logger("05_gee")
cfg = load_config()
G = cfg["gee"]
UP = cfg["paths"]["processed"] / "gee_upload"
EMB = [f"A{i:02d}" for i in range(64)]
CLASSIC = ["ndvi", "ndbi", "mndwi", "viirs", "bld_presence", "bld_height", "bld_density"]


# ------------------------------------------------------------------ collections
def fc_from_geojson(path: Path, keep_props: list[str]) -> ee.FeatureCollection:
    gj = json.loads(Path(path).read_text(encoding="utf-8"))
    feats = [ee.Feature(ee.Geometry(f["geometry"], None, False),
                        {k: f["properties"][k] for k in keep_props}) for f in gj["features"]]
    return ee.FeatureCollection(feats)


def target_fc(name: str) -> tuple[ee.FeatureCollection, str, int]:
    """Returns (collection, id property, reduce scale in metres)."""
    if name == "grid":
        try:
            fc = ee.FeatureCollection(G["grid_asset"])
            fc.size().getInfo()
        except Exception:
            log.info("grid asset not found, building it from the local GeoJSON")
            fc = fc_from_geojson(UP / "lahore_grid_500m_wgs84.geojson", ["cell_id"])
        return fc, "cell_id", 10
    if name == "dhs":
        return fc_from_geojson(UP / "dhs_buffers_wgs84.geojson", ["DHSCLUST", "urban", "SOURCE"]), "DHSCLUST", 20
    if name == "districts":
        fc = ee.FeatureCollection("FAO/GAUL/2015/level2").filter(ee.Filter.eq("ADM0_NAME", "Pakistan"))
        return fc, "ADM2_NAME", 100
    raise ValueError(name)


# ------------------------------------------------------------------ images
def embeddings(year: int) -> ee.Image:
    col = ee.ImageCollection("GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL").filterDate(f"{year}-01-01", f"{year + 1}-01-01")
    return col.mosaic().select(EMB)


def landsat_indices(year: int) -> ee.Image:
    """NDVI, NDBI, MNDWI from Landsat 8 (+9) surface reflectance, cloud-masked annual median.

    Landsat is used for every year (2017-2024) so the index series comes from one sensor family;
    Sentinel-2 surface reflectance has gaps over Pakistan before 2019 (the DHS survey years).
    """
    def prep(img):
        qa = img.select("QA_PIXEL")
        clear = qa.bitwiseAnd(1 << 1).eq(0).And(qa.bitwiseAnd(1 << 3).eq(0)).And(qa.bitwiseAnd(1 << 4).eq(0))
        sr = img.select(["SR_B3", "SR_B4", "SR_B5", "SR_B6"]).multiply(0.0000275).add(-0.2)
        return sr.updateMask(clear)
    col = (ee.ImageCollection("LANDSAT/LC08/C02/T1_L2").merge(ee.ImageCollection("LANDSAT/LC09/C02/T1_L2"))
           .filterDate(f"{year}-01-01", f"{year + 1}-01-01").map(prep))
    med = col.median()
    return ee.Image.cat([
        med.normalizedDifference(["SR_B5", "SR_B4"]).rename("ndvi"),
        med.normalizedDifference(["SR_B6", "SR_B5"]).rename("ndbi"),
        med.normalizedDifference(["SR_B3", "SR_B6"]).rename("mndwi"),
    ])


def viirs(year: int) -> ee.Image:
    """Night-time lights: median of the monthly VIIRS DNB composites (stray-light corrected, VCMSLCFG).

    The monthly product covers every year 2017-2024; the annual V22 product starts only in 2022,
    so using monthly everywhere keeps the series comparable across years.
    """
    monthly = (ee.ImageCollection("NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG")
               .filterDate(f"{year}-01-01", f"{year + 1}-01-01").select("avg_rad"))
    return monthly.median().rename("viirs")


def buildings_collection(year: int) -> ee.ImageCollection:
    """Open Buildings Temporal images for one year. Each year's inference time is stamped at
    midnight US Pacific on 30 June, so match the whole calendar year (UTC) rather than one instant."""
    start = int(dt.datetime(year, 1, 1, tzinfo=dt.timezone.utc).timestamp())
    end = int(dt.datetime(year + 1, 1, 1, tzinfo=dt.timezone.utc).timestamp())
    col = ee.ImageCollection("GOOGLE/Research/open-buildings-temporal/v1")
    return col.filter(ee.Filter.gte("inference_time_epoch_s", start)).filter(ee.Filter.lt("inference_time_epoch_s", end))


def buildings(year: int) -> ee.Image:
    y = min(max(year, 2016), 2023)  # Open Buildings Temporal covers 2016-2023
    sel = buildings_collection(y)
    mos = sel.mosaic()
    px = sel.first().projection().nominalScale()
    presence = mos.select("building_presence")
    height = mos.select("building_height").updateMask(presence.gt(0.5))
    density = mos.select("building_fractional_count").divide(px.pow(2)).multiply(1e6)  # buildings per km2
    return ee.Image.cat([presence.rename("bld_presence"), height.rename("bld_height"),
                         density.rename("bld_density")])


def classic(year: int) -> ee.Image:
    return ee.Image.cat([landsat_indices(year), viirs(year), buildings(year)])


def lst(years: list[int], months: list[int]) -> ee.Image:
    def prep(img):
        qa = img.select("QA_PIXEL")
        clear = (qa.bitwiseAnd(1 << 1).eq(0).And(qa.bitwiseAnd(1 << 3).eq(0)).And(qa.bitwiseAnd(1 << 4).eq(0)))
        st = img.select("ST_B10").multiply(0.00341802).add(149.0).subtract(273.15)
        return st.updateMask(clear).rename("lst_c")
    col = (ee.ImageCollection("LANDSAT/LC08/C02/T1_L2").merge(ee.ImageCollection("LANDSAT/LC09/C02/T1_L2"))
           .filter(ee.Filter.calendarRange(min(years), max(years), "year"))
           .filter(ee.Filter.calendarRange(min(months), max(months), "month")))
    return col.map(prep).median()


# ------------------------------------------------------------------ export
def export(fc, image, reducer, scale, id_prop, props, name, tile_scale=4):
    out = image.reduceRegions(collection=fc, reducer=reducer, scale=scale, tileScale=tile_scale)
    task = ee.batch.Export.table.toDrive(collection=out, description=name, folder=G["drive_folder"],
                                         fileNamePrefix=name, fileFormat="CSV", selectors=[id_prop] + props)
    task.start()
    log.info(f"started {name}  (task {task.id})")


def run(args):
    years = args.years or G["years"]
    for what in args.what:
        if what == "lst":
            fc, idp, scale = target_fc("grid")
            img = lst(G["lst_years"], G["lst_months"])
            export(fc, img, ee.Reducer.mean().setOutputs(["lst_c"]), 30, idp, ["lst_c"],
                   f"grid_lst_{min(G['lst_years'])}_{max(G['lst_years'])}")
            for y in G["lst_years"]:
                export(fc, lst([y], G["lst_months"]), ee.Reducer.mean().setOutputs(["lst_c"]), 30, idp,
                       ["lst_c"], f"grid_lst_{y}")
            continue
        if what == "districts":
            fc, idp, scale = target_fc("districts")
            for y in years:
                w = buildings(y).select("bld_presence").unmask(0)
                feats = ee.Image.cat([embeddings(y), classic(y).select(CLASSIC)]).unmask(0)
                weighted = feats.multiply(w).rename([f"s_{b}" for b in EMB + CLASSIC]).addBands(w.rename("s_w"))
                props = [f"s_{b}" for b in EMB + CLASSIC] + ["s_w", "ADM1_NAME"]
                export(fc, weighted, ee.Reducer.sum(), scale, idp, props, f"districts_wsum_{y}", tile_scale=16)
            continue
        for tgt in args.targets:
            fc, idp, scale = target_fc(tgt)
            for y in years:
                if what == "embeddings":
                    red = ee.Reducer.mean().combine(ee.Reducer.stdDev(), sharedInputs=True)
                    props = [f"{b}_mean" for b in EMB] + [f"{b}_stdDev" for b in EMB]
                    export(fc, embeddings(y), red, scale, idp, props, f"{tgt}_embeddings_{y}")
                elif what == "classic":
                    export(fc, classic(y), ee.Reducer.mean(), scale, idp, CLASSIC, f"{tgt}_classic_{y}")


def check(years):
    """Count source images per year before exporting (catches empty collections in seconds)."""
    lahore = ee.Geometry.Point([74.34, 31.52])
    for y in years:
        yb = min(max(y, 2016), 2023)
        n_bld = buildings_collection(yb).filterBounds(lahore).size().getInfo()
        n_ls = (ee.ImageCollection("LANDSAT/LC08/C02/T1_L2").merge(ee.ImageCollection("LANDSAT/LC09/C02/T1_L2"))
                .filterDate(f"{y}-01-01", f"{y + 1}-01-01").filterBounds(lahore).size().getInfo())
        n_emb = (ee.ImageCollection("GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL").filterDate(f"{y}-01-01", f"{y + 1}-01-01")
                 .filterBounds(lahore).size().getInfo())
        n_vi = ee.ImageCollection("NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG").filterDate(f"{y}-01-01", f"{y + 1}-01-01").size().getInfo()
        log.info(f"check {y}: open-buildings({yb}) {n_bld}, landsat scenes {n_ls}, embedding tiles {n_emb}, viirs monthly {n_vi}")
        if n_bld == 0 or n_ls == 0:
            raise SystemExit(f"empty source collection for {y}: fix before exporting")


def status():
    for t in ee.batch.Task.list()[:30]:
        s = t.status()
        log.info(f"{s['description']:40s} {s['state']:10s} {s.get('error_message', '')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", nargs="+", default=[], choices=["embeddings", "classic", "lst", "districts"])
    ap.add_argument("--targets", nargs="+", default=["grid"], choices=["grid", "dhs"])
    ap.add_argument("--years", nargs="+", type=int)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--check", action="store_true", help="count source images per year and stop")
    a = ap.parse_args()
    ee.Initialize(project=G["project_id"])
    if a.check:
        check(a.years or G["years"])
    elif a.status:
        status()
    else:
        run(a)
