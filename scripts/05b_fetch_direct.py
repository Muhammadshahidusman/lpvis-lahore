"""05b  Fetch grid classic features straight from Earth Engine into Dataset/GEE_Exports (no Drive),
then check that every expected export CSV is present and complete.

Why: Drive kept two copies of grid_classic_2022/2023/2024 (annual VIIRS, then monthly VIIRS).
This writes the monthly-VIIRS version under the clean name, so step 07 can't pick the wrong one.
Drive duplicates named like "grid_classic_2022 (1).csv" are ignored by step 07 anyway.

Run:  python scripts/05b_fetch_direct.py                 (fetch 2022-2024 + verify)
      python scripts/05b_fetch_direct.py --verify-only
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("gee05", HERE / "05_gee_export.py")
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)          # reuses classic(), target_fc(), config and logger
ee, log, cfg = g.ee, g.log, g.cfg
E = cfg["paths"]["gee_exports"]
E.mkdir(parents=True, exist_ok=True)
CHUNK = 500


def fetch_classic(year: int):
    fc, idp, scale = g.target_fc("grid")
    n = fc.size().getInfo()
    img = g.classic(year)
    rows = []
    fl = fc.toList(n)
    for i in range(0, n, CHUNK):
        part = ee.FeatureCollection(fl.slice(i, min(i + CHUNK, n)))
        red = img.reduceRegions(collection=part, reducer=ee.Reducer.mean(), scale=scale, tileScale=4)
        for f in red.getInfo()["features"]:
            p = f["properties"]
            rows.append({idp: p.get(idp), **{c: p.get(c) for c in g.CLASSIC}})
        log.info(f"  {year}: {min(i + CHUNK, n):,}/{n:,} cells")
    out = pd.DataFrame(rows)
    out.to_csv(E / f"grid_classic_{year}.csv", index=False)
    log.info(f"wrote grid_classic_{year}.csv  ({len(out):,} rows, viirs median {out.viirs.median():.2f})")


def verify():
    years = cfg["gee"]["years"]
    expect = {f"grid_embeddings_{y}.csv": 7540 for y in years}
    expect |= {f"grid_classic_{y}.csv": 7540 for y in years}
    expect |= {f"dhs_embeddings_{y}.csv": None for y in (2017, 2018)}
    expect |= {f"dhs_classic_{y}.csv": None for y in (2017, 2018)}
    expect |= {f"grid_lst_{y}.csv": 7540 for y in cfg["gee"]["lst_years"]}
    expect |= {"grid_lst_2020_2024.csv": 7540, "districts_wsum_2019.csv": None}
    missing = 0
    for name, n in expect.items():
        f = E / name
        if not f.exists():
            log.info(f"MISSING  {name}")
            missing += 1
            continue
        d = pd.read_csv(f)
        empty = d.drop(columns=d.columns[0]).isna().all(axis=1).sum()
        flag = "OK " if (n is None or len(d) == n) else "ROWS?"
        log.info(f"{flag}      {name:32s} {len(d):6,} rows  {d.shape[1]:3d} cols  {empty:5,} empty rows")
    extra = [f.name for f in E.glob("*.csv") if f.name not in expect]
    if extra:
        log.info("ignored extra files: " + ", ".join(sorted(extra)))
    log.info(f"verify done: {len(expect) - missing}/{len(expect)} files present")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="+", type=int, default=[2022, 2023, 2024])
    ap.add_argument("--verify-only", action="store_true")
    a = ap.parse_args()
    if not a.verify_only:
        ee.Initialize(project=cfg["gee"]["project_id"])
        for y in a.years:
            fetch_classic(y)
    verify()
