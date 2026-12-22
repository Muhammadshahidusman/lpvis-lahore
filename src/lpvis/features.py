"""Feature tables from Earth Engine exports, feature-set definitions and district name matching."""
from __future__ import annotations

import difflib
import re
from pathlib import Path

import numpy as np
import pandas as pd

EMB = [f"A{i:02d}" for i in range(64)]
EMB_COLS = [f"emb_{b}" for b in EMB]
EMB_SD_COLS = [f"embsd_{b}" for b in EMB]
CLASSIC_COLS = ["ndvi", "ndbi", "mndwi", "viirs_log", "bld_presence", "bld_height", "bld_density_log"]
# building-footprint morphology (Open Buildings v3, step 05c; adopted after the planned comparison in step 18)
MORPH_COLS = ["bm_count_ha", "bm_area_median_log", "bm_small_share", "bm_large_share", "bm_area_cv", "bm_cover"]


def feature_set(name: str) -> list[str]:
    if name == "classic":
        return CLASSIC_COLS
    if name == "embeddings":
        return EMB_COLS
    if name == "both":
        return CLASSIC_COLS + EMB_COLS
    if name == "both_morph":
        return CLASSIC_COLS + EMB_COLS + MORPH_COLS
    if name == "viirs_only":
        return ["viirs_log"]
    raise ValueError(name)


def tidy_embeddings(df: pd.DataFrame) -> pd.DataFrame:
    ren = {f"{b}_mean": f"emb_{b}" for b in EMB} | {f"{b}_stdDev": f"embsd_{b}" for b in EMB}
    return df.rename(columns=ren)


def tidy_classic(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "viirs" in df:
        df["viirs_log"] = np.log1p(df["viirs"].clip(lower=0))
    if "bld_density" in df:
        df["bld_density_log"] = np.log1p(df["bld_density"].clip(lower=0))
    if "bld_height" in df:
        df["bld_height"] = df["bld_height"].fillna(0)
    return df


def read_exports(folder: Path, prefix: str, id_col: str) -> pd.DataFrame:
    """Stack <prefix>_<year>.csv files into one long table with a `year` column."""
    frames = []
    for f in sorted(Path(folder).glob(f"{prefix}_*.csv")):
        m = re.search(r"_(\d{4})\.csv$", f.name)
        if not m:
            continue
        d = pd.read_csv(f)
        d["year"] = int(m.group(1))
        frames.append(d)
    if not frames:
        return pd.DataFrame(columns=[id_col, "year"])
    return pd.concat(frames, ignore_index=True)


def district_weighted_means(wsum: pd.DataFrame) -> pd.DataFrame:
    """Divide building-weighted sums (s_<band>) by the weight sum (s_w)."""
    out = wsum[["ADM2_NAME", "ADM1_NAME", "year"]].copy()
    w = wsum["s_w"].replace(0, np.nan)
    for c in wsum.columns:
        if c.startswith("s_") and c != "s_w":
            band = c[2:]
            name = f"emb_{band}" if band in EMB else band
            out[name] = wsum[c] / w
    out["building_weight"] = wsum["s_w"]
    return tidy_classic(out)


_ALIASES = {
    "dikhan": "deraismailkhan", "dgkhan": "deraghazikhan", "tts": "tobateksingh", "tobatek singh": "tobateksingh",
    "mbdin": "mandibahauddin", "mandibahauddin": "mandibahauddin", "muzaffargarh": "muzaffargarh",
    "rykhan": "rahimyarkhan", "nankanasahib": "nankanasahib", "sheikhupura": "sheikhupura",
}


def norm_name(s: str) -> str:
    s = re.sub(r"[^a-z]", "", str(s).lower())
    s = s.replace("district", "")
    return _ALIASES.get(s, s)


def match_districts(pslm_names: pd.Series, gaul_names: pd.Series, cutoff: float = 0.82) -> pd.DataFrame:
    """Best GAUL match for each PSLM district name, with a score for manual review."""
    g_norm = {norm_name(g): g for g in gaul_names.unique()}
    rows = []
    for p in pslm_names.unique():
        n = norm_name(p)
        if n in g_norm:
            rows.append((p, g_norm[n], 1.0))
            continue
        cand = difflib.get_close_matches(n, list(g_norm), n=1, cutoff=cutoff)
        if cand:
            rows.append((p, g_norm[cand[0]], round(difflib.SequenceMatcher(None, n, cand[0]).ratio(), 3)))
        else:
            rows.append((p, None, 0.0))
    return pd.DataFrame(rows, columns=["pslm_name", "gaul_name", "score"])


def smooth_features(df: pd.DataFrame, x: np.ndarray, y: np.ndarray, cols: list[str], radius: float) -> pd.DataFrame:
    """Mean of each feature over all cells within `radius` metres (matches the DHS buffer scale)."""
    from scipy.spatial import cKDTree
    tree = cKDTree(np.column_stack([x, y]))
    nbrs = tree.query_ball_point(np.column_stack([x, y]), r=radius)
    vals = df[cols].to_numpy(float)
    out = np.vstack([np.nanmean(vals[idx], axis=0) for idx in nbrs])
    return pd.DataFrame(out, columns=cols, index=df.index)
