"""00  Download all OpenStreetMap layers for the study area (Lahore District).

Source: Geofabrik extract of Pakistan, GeoPackage version (pakistan-latest-free.gpkg.zip, ~357 MB),
licence ODbL 1.0 (c) OpenStreetMap contributors. It holds the standard thematic layers:
roads, buildings, landuse, pois, pofw (places of worship), places, railways, waterways, water,
natural, traffic, transport (points and areas where available).

The study area is the union of the 362 mouza polygons in ../Dataset/Vector/District_Lahore_Mouza_Bounday.shp.
Every feature that touches the study area is kept whole (not cut at the boundary).

Needs only Python 3.9+ and numpy: runs in ArcGIS Pro's Python, Anaconda, or the lpvis environment.

Usage
  python scripts/00_download_osm.py                       # download (cached) + extract Lahore
  python scripts/00_download_osm.py --zip path/to/pakistan-latest-free.gpkg.zip   # use a file you already have
  python scripts/00_download_osm.py --gpkg ../Dataset/pakistan-261008-free.gpkg/pakistan.gpkg   # extracted file
  python scripts/00_download_osm.py --buffer-km 2         # include a 2 km margin around the district
  python scripts/00_download_osm.py --refresh             # force a fresh download

Output (MS_Project/Dataset/OSM/)
  lahore_osm_<YYYYMMDD>.gpkg     all layers, WGS 84, open in ArcGIS Pro or QGIS
  lahore_osm_summary.csv         features per layer
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import shutil
import sqlite3
import struct
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
URL = "https://download.geofabrik.de/asia/pakistan-latest-free.gpkg.zip"
DEFAULT_AOI = ROOT.parent / "Dataset" / "Vector" / "District_Lahore_Mouza_Bounday.shp"
CACHE = ROOT.parent / "Dataset" / "OSM" / "source"   # original Geofabrik download
OUT = ROOT.parent / "Dataset" / "OSM"                  # Lahore extract
RES = 0.0005  # mask cell in degrees, about 50 m


def log(msg):
    print(f"{time.strftime('%H:%M:%S')}  {msg}", flush=True)


# ------------------------------------------------------------------ download
def download(url: str, dest: Path, refresh: bool) -> Path:
    if dest.exists() and not refresh:
        log(f"using cached {dest.name} ({dest.stat().st_size / 1e6:.0f} MB); --refresh to download again")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    log(f"downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "LPVIS-thesis-script/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done, last = 0, 0.0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if time.time() - last > 5:
                pct = f"{100 * done / total:.0f}%" if total else ""
                log(f"  {done / 1e6:.0f} MB {pct}")
                last = time.time()
    if total and done != total:
        raise IOError(f"incomplete download: {done} of {total} bytes")
    tmp.replace(dest)
    log(f"saved {dest} ({done / 1e6:.0f} MB)")
    return dest


# ------------------------------------------------------------------ study area (pure-Python shapefile reader)
def read_polygons(shp: Path) -> list[list[np.ndarray]]:
    prj = shp.with_suffix(".prj")
    if prj.exists() and "PROJCS" in prj.read_text(errors="ignore"):
        sys.exit("The study area shapefile must be in geographic WGS 84 (EPSG:4326). Reproject it first.")
    polys = []
    with open(shp, "rb") as f:
        f.seek(100)
        while (h := f.read(8)) and len(h) == 8:
            _, clen = struct.unpack(">2i", h)
            c = f.read(clen * 2)
            if struct.unpack("<i", c[:4])[0] not in (5, 15, 25):
                continue
            nparts, npts = struct.unpack("<2i", c[36:44])
            parts = list(struct.unpack(f"<{nparts}i", c[44:44 + 4 * nparts])) + [npts]
            pts = np.frombuffer(c[44 + 4 * nparts:44 + 4 * nparts + 16 * npts], "<f8").reshape(-1, 2)
            polys.append([pts[parts[i]:parts[i + 1]] for i in range(nparts)])
    return polys


def point_in_rings(px, py, rings):
    inside = np.zeros(px.shape, bool)
    for r in rings:
        x, y = r[:, 0], r[:, 1]
        for xi, yi, xj, yj in zip(x, y, np.roll(x, -1), np.roll(y, -1)):
            cond = (yi > py) != (yj > py)
            with np.errstate(divide="ignore", invalid="ignore"):
                inside ^= cond & (px < (xj - xi) * (py - yi) / (yj - yi) + xi)
    return inside


class StudyMask:
    """Boolean raster of the study area (about 50 m cells) for fast vertex tests."""

    def __init__(self, polys, buffer_km: float = 0.0):
        allp = np.vstack([r for p in polys for r in p])
        pad = buffer_km / 100 + 2 * RES
        self.x0, self.y0 = allp.min(0) - pad
        x1, y1 = allp.max(0) + pad
        self.nx, self.ny = int((x1 - self.x0) / RES) + 1, int((y1 - self.y0) / RES) + 1
        m = np.zeros((self.ny, self.nx), bool)
        for p in polys:
            a = np.vstack(p)
            c0, c1 = int((a[:, 0].min() - self.x0) / RES), int((a[:, 0].max() - self.x0) / RES) + 1
            r0, r1 = int((a[:, 1].min() - self.y0) / RES), int((a[:, 1].max() - self.y0) / RES) + 1
            gx, gy = np.meshgrid(self.x0 + (np.arange(c0, c1) + .5) * RES, self.y0 + (np.arange(r0, r1) + .5) * RES)
            m[r0:r1, c0:c1] |= point_in_rings(gx, gy, p)
        steps = int(np.ceil(buffer_km * 1000 / 50))  # one ~50 m cell per step
        for _ in range(steps):  # dilate by one cell per step
            d = m.copy()
            d[1:] |= m[:-1]; d[:-1] |= m[1:]; d[:, 1:] |= m[:, :-1]; d[:, :-1] |= m[:, 1:]
            m = d
        self.mask = m
        ys, xs = np.nonzero(m)
        self.bbox = (self.x0 + xs.min() * RES, self.x0 + (xs.max() + 1) * RES,
                     self.y0 + ys.min() * RES, self.y0 + (ys.max() + 1) * RES)  # minx, maxx, miny, maxy
        cell_km2 = (RES * 111.32) ** 2 * np.cos(np.deg2rad(self.y0 + self.ny * RES / 2))
        log(f"study area mask {self.nx} x {self.ny} cells, about {m.sum() * cell_km2:.0f} km2")

    def any_inside(self, xy: np.ndarray) -> bool:
        ix = ((xy[:, 0] - self.x0) / RES).astype(np.int64)
        iy = ((xy[:, 1] - self.y0) / RES).astype(np.int64)
        ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        return bool(self.mask[iy[ok], ix[ok]].any())

    def overlaps(self, env) -> bool:
        minx, maxx, miny, maxy = env
        bx0, bx1, by0, by1 = self.bbox
        return not (maxx < bx0 or minx > bx1 or maxy < by0 or miny > by1)

    def contains_bbox(self, env) -> bool:
        minx, maxx, miny, maxy = env
        bx0, bx1, by0, by1 = self.bbox
        return minx <= bx0 and maxx >= bx1 and miny <= by0 and maxy >= by1


# ------------------------------------------------------------------ GeoPackage geometry parsing
ENV_LEN = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}


def gpkg_header(blob: bytes):
    """Returns (envelope or None, wkb offset, is_empty). Envelope order: minx, maxx, miny, maxy."""
    flags = blob[3]
    env_code = (flags >> 1) & 7
    empty = bool(flags & 0x10)
    bo = "<" if flags & 1 else ">"
    env = struct.unpack_from(bo + "4d", blob, 8) if env_code else None
    return env, 8 + ENV_LEN[env_code], empty


def wkb_coords(b: bytes, off: int, out: list) -> int:
    """Append (N, 2) coordinate arrays of any WKB geometry to `out`; return the new offset."""
    bo = "<" if b[off] == 1 else ">"
    t = struct.unpack_from(bo + "I", b, off + 1)[0]
    off += 5
    if t & 0xE0000000:  # EWKB flags
        dim = 2 + bool(t & 0x80000000) + bool(t & 0x40000000)
        if t & 0x20000000:
            off += 4  # SRID
        base = t & 0xFFFF
    else:
        base, k = t % 1000, t // 1000
        dim = (2, 3, 3, 4)[k]
    dtype = np.dtype(bo + "f8")
    if base == 1:
        out.append(np.frombuffer(b, dtype, dim, off).reshape(1, dim)[:, :2])
        return off + 8 * dim
    if base == 2:
        n = struct.unpack_from(bo + "I", b, off)[0]
        off += 4
        out.append(np.frombuffer(b, dtype, n * dim, off).reshape(n, dim)[:, :2])
        return off + 8 * dim * n
    if base == 3:
        nr = struct.unpack_from(bo + "I", b, off)[0]
        off += 4
        for _ in range(nr):
            n = struct.unpack_from(bo + "I", b, off)[0]
            off += 4
            out.append(np.frombuffer(b, dtype, n * dim, off).reshape(n, dim)[:, :2])
            off += 8 * dim * n
        return off
    if base in (4, 5, 6, 7):
        ng = struct.unpack_from(bo + "I", b, off)[0]
        off += 4
        for _ in range(ng):
            off = wkb_coords(b, off, out)
        return off
    raise ValueError(f"unsupported WKB type {t}")


def keep_feature(blob, aoi: StudyMask) -> bool:
    if blob is None:
        return False
    env, off, empty = gpkg_header(blob)
    if empty:
        return False
    if env is not None and not aoi.overlaps(env):
        return False
    parts = []
    wkb_coords(blob, off, parts)
    xy = np.vstack(parts)
    if env is None:
        env = (xy[:, 0].min(), xy[:, 0].max(), xy[:, 1].min(), xy[:, 1].max())
        if not aoi.overlaps(env):
            return False
    return aoi.any_inside(xy) or aoi.contains_bbox(env)


# ------------------------------------------------------------------ extract
def extract(src_gpkg: Path, dst: Path, aoi: StudyMask) -> list[dict]:
    shutil.copyfile(src_gpkg, dst)
    con = sqlite3.connect(dst)
    cur = con.cursor()
    layers = cur.execute("SELECT c.table_name, g.column_name, g.geometry_type_name FROM gpkg_contents c "
                         "JOIN gpkg_geometry_columns g ON g.table_name = c.table_name "
                         "WHERE c.data_type = 'features' ORDER BY c.table_name").fetchall()
    has_rtree = not bool(__import__("os").environ.get("LPVIS_FORCE_NO_RTREE"))  # env flag only for testing
    try:
        cur.execute("CREATE VIRTUAL TABLE temp._rt_probe USING rtree(id, a, b)")
        cur.execute("DROP TABLE temp._rt_probe")
    except sqlite3.OperationalError:
        has_rtree = False
    summary = []
    for table, geom_col, gtype in layers:
        pk = next(r[1] for r in cur.execute(f'PRAGMA table_info("{table}")') if r[5] == 1)
        n_all = cur.execute(f'SELECT count(*) FROM "{table}"').fetchone()[0]
        keep = [fid for fid, blob in cur.execute(f'SELECT "{pk}", "{geom_col}" FROM "{table}"').fetchall()
                if keep_feature(blob, aoi)]
        if not has_rtree:  # drop spatial-index triggers that need the rtree module
            for (trig,) in cur.execute("SELECT name FROM sqlite_master WHERE type='trigger' AND tbl_name=?",
                                       (table,)).fetchall():
                cur.execute(f'DROP TRIGGER "{trig}"')
        cur.execute("CREATE TEMP TABLE keep_ids(id INTEGER PRIMARY KEY)")
        cur.executemany("INSERT INTO keep_ids VALUES (?)", ((k,) for k in keep))
        cur.execute(f'DELETE FROM "{table}" WHERE "{pk}" NOT IN (SELECT id FROM keep_ids)')
        cur.execute("DROP TABLE keep_ids")
        bx0, bx1, by0, by1 = aoi.bbox
        cur.execute("UPDATE gpkg_contents SET min_x=?, max_x=?, min_y=?, max_y=?, last_change=? WHERE table_name=?",
                    (bx0, bx1, by0, by1, dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), table))
        con.commit()
        summary.append({"layer": table, "geometry": gtype, "features_pakistan": n_all, "features_study_area": len(keep)})
        log(f"  {table:28s} {gtype:14s} {len(keep):>9,} of {n_all:>10,}")
    if not has_rtree:
        # This Python's SQLite lacks the rtree module (true for ArcGIS Pro's Python), so the R-tree
        # spatial indexes cannot be updated or dropped normally. They are now stale, so remove them:
        # unregister the virtual tables, then drop their plain shadow tables. ArcGIS/QGIS work without
        # an index and can rebuild one.
        virt = [n for (n,) in cur.execute("SELECT name FROM sqlite_master WHERE type='table' "
                                          "AND name LIKE 'rtree_%' AND sql LIKE 'CREATE VIRTUAL%'").fetchall()]
        if virt:
            cur.execute("PRAGMA writable_schema=ON")
            cur.executemany("DELETE FROM sqlite_master WHERE type='table' AND name=?", ((v,) for v in virt))
            cur.execute("PRAGMA writable_schema=OFF")
            con.commit()
            con.close()
            con = sqlite3.connect(dst)
            cur = con.cursor()
            for v in virt:
                for suffix in ("_node", "_parent", "_rowid"):
                    cur.execute(f'DROP TABLE IF EXISTS "{v}{suffix}"')
        has_ext = cur.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='gpkg_extensions'").fetchone()
        if has_ext:
            cur.execute("DELETE FROM gpkg_extensions WHERE extension_name = 'gpkg_rtree_index'")
        con.commit()
        log(f"  removed {len(virt)} stale spatial indexes (rebuild in ArcGIS with 'Add Spatial Index' if wanted)")
    ok = con.execute("PRAGMA integrity_check").fetchone()[0]
    if ok != "ok":
        raise RuntimeError(f"GeoPackage integrity check failed: {ok}")
    con.execute("VACUUM")
    con.close()
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--aoi", type=Path, default=DEFAULT_AOI, help="study area polygon shapefile (WGS 84)")
    ap.add_argument("--zip", type=Path, help="use an already downloaded pakistan-latest-free.gpkg.zip")
    ap.add_argument("--gpkg", type=Path, help="use an already extracted pakistan .gpkg (skips download and unzip)")
    ap.add_argument("--buffer-km", type=float, default=0.0)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()

    if not a.aoi.exists():
        sys.exit(f"study area not found: {a.aoi}")
    aoi = StudyMask(read_polygons(a.aoi), a.buffer_km)
    if a.gpkg:
        if not a.gpkg.exists():
            sys.exit(f"not found: {a.gpkg}")
        src = a.gpkg
        stamp = dt.datetime.fromtimestamp(src.stat().st_mtime).strftime("%Y%m%d")
    else:
        z = a.zip or download(URL, CACHE / "pakistan-latest-free.gpkg.zip", a.refresh)
        work = CACHE / "unzipped"
        work.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(z) as zf:
            name = next(n for n in zf.namelist() if n.endswith(".gpkg"))
            src = work / Path(name).name
            if not src.exists() or src.stat().st_size != zf.getinfo(name).file_size:
                log(f"unzipping {name}")
                zf.extract(name, work)
                (work / name).replace(src) if (work / name) != src else None
            stamp = dt.datetime(*zf.getinfo(name).date_time).strftime("%Y%m%d")

    a.out.mkdir(parents=True, exist_ok=True)
    dst = a.out / f"lahore_osm_{stamp}.gpkg"
    log(f"extracting study-area features into {dst.name}")
    summary = extract(src, dst, aoi)
    with open(a.out / "lahore_osm_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    total = sum(s["features_study_area"] for s in summary)
    log(f"done: {total:,} features in {len(summary)} layers, {dst.stat().st_size / 1e6:.1f} MB -> {dst}")
    log("Data (c) OpenStreetMap contributors, ODbL 1.0, via Geofabrik. Add this line to DATA_SOURCES.md.")


if __name__ == "__main__":
    main()
