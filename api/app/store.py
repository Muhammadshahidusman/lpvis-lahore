"""Data access for the LPVIS API.

Two interchangeable backends with the same methods:
  FileStore  reads the pipeline outputs in Dataset/Processed directly (pandas only, no database needed)
  PgStore    queries PostGIS after api/load_postgis.py has loaded the same outputs

The API picks PgStore when DATABASE_URL is set, otherwise FileStore.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]          # lahore-poverty/
CELL = 500.0                                         # metres, EPSG:32643


def utm43n(lon: float, lat: float) -> tuple[float, float]:
    """WGS 84 lon/lat -> UTM zone 43N easting/northing (metres). Standard transverse Mercator series,
    accurate to well under a metre inside one zone, so no pyproj is needed."""
    a, f, k0, lon0 = 6378137.0, 1 / 298.257223563, 0.9996, math.radians(75.0)
    e2 = f * (2 - f)
    ep2 = e2 / (1 - e2)
    phi, lam = math.radians(lat), math.radians(lon)
    n = a / math.sqrt(1 - e2 * math.sin(phi) ** 2)
    t, c = math.tan(phi) ** 2, ep2 * math.cos(phi) ** 2
    aa = math.cos(phi) * (lam - lon0)
    m = a * ((1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256) * phi
             - (3 * e2 / 8 + 3 * e2 ** 2 / 32 + 45 * e2 ** 3 / 1024) * math.sin(2 * phi)
             + (15 * e2 ** 2 / 256 + 45 * e2 ** 3 / 1024) * math.sin(4 * phi)
             - (35 * e2 ** 3 / 3072) * math.sin(6 * phi))
    x = k0 * n * (aa + (1 - t + c) * aa ** 3 / 6 + (5 - 18 * t + t ** 2 + 72 * c - 58 * ep2) * aa ** 5 / 120) + 500000.0
    y = k0 * (m + n * math.tan(phi) * (aa ** 2 / 2 + (5 - t + 9 * c + 4 * c ** 2) * aa ** 4 / 24
                                       + (61 - 58 * t + t ** 2 + 600 * c - 330 * ep2) * aa ** 6 / 720))
    return x, y


def cell_id_at(lon: float, lat: float) -> str:
    """Grid cells are named C{column}_{row} with column = floor(easting / 500), row = floor(northing / 500)."""
    x, y = utm43n(lon, lat)
    return f"C{int(x // CELL)}_{int(y // CELL)}"


INT_KEYS = {"wealth_quintile", "wealth_tercile_zone", "wealth_t", "heat_t"}


def _clean(rec: dict) -> dict:
    out = {}
    for k, v in rec.items():
        if hasattr(v, "item"):                        # numpy scalar -> python
            v = v.item()
        if isinstance(v, float) and math.isnan(v):
            v = None
        if isinstance(v, float):
            v = int(v) if k in INT_KEYS else round(v, 4)
        out[k] = v
    return out


def processed_dir() -> Path:
    env = os.getenv("LPVIS_PROCESSED")
    if env:
        return Path(env)
    try:
        import sys
        sys.path.insert(0, str(ROOT / "src"))
        from lpvis.config import load_config
        return Path(load_config()["paths"]["processed"])
    except Exception:
        return ROOT.parent / "Dataset" / "Processed"


class FileStore:
    """Reads Dataset/Processed directly. Latest-year classes come from step 31 (lpvis_final_cells_<year>.csv):
    wealth quintiles rank inhabited cells only, and priority cells carry their bootstrap probability."""
    name = "files"

    def __init__(self, processed: Path | None = None, outputs: Path | None = None):
        P = Path(processed or processed_dir())
        self.P = P
        self.O = Path(outputs or os.getenv("LPVIS_RESULTS") or P.parent.parent / "Results")
        final = sorted(P.glob("lpvis_final_cells_*.csv"))
        if not final:
            raise FileNotFoundError("lpvis_final_cells_<year>.csv missing: run scripts/31_final_layers.py")
        self.cells = pd.read_csv(final[-1])
        for c in ["inhabited", "assessed", "priority", "confident", "likely", "wide_interval"]:
            if c in self.cells:
                self.cells[c] = self.cells[c].fillna(False).astype(bool)
        inhabited = set(self.cells.cell_id[self.cells.inhabited])
        y = pd.read_csv(P / "wealth_500m.csv").drop(columns=["wealth_quintile", "wealth_pct"], errors="ignore")
        y["wide_interval"] = y.wide_interval.astype(bool)
        y["inhabited"] = y.cell_id.isin(inhabited)
        # every year: quintiles over inhabited district cells only (others are not ranked)
        ranked = y.inhabited & (y.frac_in_district >= 0.5)
        y["wealth_quintile"] = np.nan
        y.loc[ranked, "wealth_quintile"] = np.ceil(
            y[ranked].groupby("year").wealth_native.rank(pct=True) * 5).clip(1, 5)
        self.years = y
        self.latest = int(y.year.max())
        self.mouza = pd.read_csv(P / "wealth_mouza.csv").drop(columns=["share_bottom_quintile"], errors="ignore")
        self.tehsil = pd.read_csv(P / "wealth_tehsil.csv").drop(columns=["share_bottom_quintile"], errors="ignore")
        fm = self.O / "final" / f"final_mouza_{self.latest}.csv"
        self.final_mouza = pd.read_csv(fm).set_index("PULSEID") if fm.exists() else None
        self.by_cell = self.years.set_index(["cell_id", "year"]).sort_index()
        extra = [c for c in ["biv_code", "assessed", "lst_masked_c", "priority", "p_priority", "confident"]
                 if c in self.cells]
        self.extra = self.cells.set_index("cell_id")[extra]

    def latest_year(self) -> int:
        return self.latest

    def cell(self, cell_id: str, year: int) -> dict | None:
        try:
            row = self.by_cell.loc[(cell_id, year)]
        except KeyError:
            return None
        rec = {"cell_id": cell_id, "year": year, **row.to_dict()}
        if year == self.latest and cell_id in self.extra.index:
            rec.update(self.extra.loc[cell_id].to_dict())
        return _clean(rec)

    def locate(self, lon: float, lat: float) -> str | None:
        cid = cell_id_at(lon, lat)
        return cid if (cid, self.latest) in self.by_cell.index else None

    def mouza_summary(self, pulseid: int, year: int) -> dict | None:
        r = self.mouza[(self.mouza.PULSEID == pulseid) & (self.mouza.year == year)]
        if not len(r):
            return None
        rec = r.iloc[0].to_dict()
        if year == self.latest and self.final_mouza is not None and pulseid in self.final_mouza.index:
            f = self.final_mouza.loc[pulseid]
            rec.update({k: f[k] for k in ["inhabited_cells", "assessed_cells", "priority_cells",
                                          "expected_priority_cells", "confident_cells",
                                          "share_inhabited_in_poorest_quintile"] if k in f})
        return _clean(rec)

    def tehsils(self, year: int) -> list[dict]:
        r = self.tehsil[self.tehsil.year == year].sort_values("wealth_mean")
        return [_clean(x) for x in r.to_dict("records")]

    def priority(self, limit: int) -> list[dict]:
        """Priority cells, most certain first (bootstrap probability), then poorest first."""
        r = (self.cells[self.cells.priority].sort_values(["p_priority", "wealth_native"], ascending=[False, True])
             [["cell_id", "mouza_name", "tehsil", "zone", "wealth_native", "lst_masked_c", "p_priority", "confident"]]
             .head(limit))
        return [_clean(x) for x in r.to_dict("records")]

    def model_info(self) -> dict:
        info = {}
        f = self.O / "models" / "best_model.json"
        if f.exists():
            m = json.loads(f.read_text())
            info = {"experiment": m.get("experiment"), "feature_set": m.get("feature_set"), "model": m.get("model"),
                    "n_features": len(m.get("features", [])), "cv_spearman": round(m.get("cv_spearman", float("nan")), 3),
                    "n_train_clusters": m.get("n_train")}
        v = self.O / "validation" / "validation_results.csv"
        if v.exists():
            info["validation"] = [_clean(x) for x in pd.read_csv(v).to_dict("records")]
        c = self.cells
        info.update({"cells": int(len(c)), "inhabited_cells": int(c.inhabited.sum()),
                     "assessed_cells": int(c.assessed.sum()), "priority_cells": int(c.priority.sum()),
                     "confident_priority_cells": int(c.confident.sum()), "latest_year": self.latest,
                     "note": "Wealth quintiles rank inhabited cells only. Priority = poorest and hottest third of "
                             "inhabited cells with cropland-masked LST; p_priority from 1,000 bootstrap refits. "
                             "Area-level planning estimates; never for judging households."})
        return info


class PgStore:
    name = "postgis"

    def __init__(self, url: str):
        import psycopg2  # noqa: F401  (imported here so the file backend works without it)
        self.url = url

    def _q(self, sql: str, params: tuple = ()) -> list[dict]:
        import psycopg2
        import psycopg2.extras
        with psycopg2.connect(self.url) as conn, conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(sql, params)
            return [_clean(dict(r)) for r in cur.fetchall()]

    def latest_year(self) -> int:
        return self._q("SELECT max(year) AS y FROM cell_years")[0]["y"]

    def cell(self, cell_id: str, year: int) -> dict | None:
        rows = self._q("SELECT * FROM cell_years WHERE cell_id = %s AND year = %s", (cell_id, year))
        if not rows:
            return None
        if year == self.latest_year():
            extra = self._q("SELECT biv_code, assessed, lst_masked_c, priority, p_priority, confident "
                            "FROM cells WHERE cell_id = %s", (cell_id,))
            if extra:
                rows[0].update(extra[0])
        return rows[0]

    def locate(self, lon: float, lat: float) -> str | None:
        rows = self._q("SELECT cell_id FROM cells WHERE ST_Contains(geometry, ST_SetSRID(ST_Point(%s, %s), 4326))",
                       (lon, lat))
        return rows[0]["cell_id"] if rows else None

    def mouza_summary(self, pulseid: int, year: int) -> dict | None:
        rows = self._q('SELECT * FROM mouza_years WHERE "PULSEID" = %s AND year = %s', (pulseid, year))
        return rows[0] if rows else None

    def tehsils(self, year: int) -> list[dict]:
        return self._q("SELECT * FROM tehsil_years WHERE year = %s ORDER BY wealth_mean", (year,))

    def priority(self, limit: int) -> list[dict]:
        return self._q("SELECT cell_id, mouza_name, tehsil, zone, wealth_native, lst_masked_c, p_priority, confident "
                       "FROM cells WHERE priority ORDER BY p_priority DESC, wealth_native LIMIT %s", (limit,))

    def model_info(self) -> dict:
        return {"backend": "postgis", "note": "model details are served by the file backend"}


def open_store():
    url = os.getenv("DATABASE_URL")
    return PgStore(url) if url else FileStore()
