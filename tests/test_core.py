"""Unit tests for the pure-Python core (no GIS libraries needed).

Run:  pytest -q      (or: python tests/test_core.py)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from lpvis.bivariate import bivariate_class, terciles
from lpvis.cv import block_folds, cross_validate, metrics, spatial_blocks
from lpvis.disagg import stack_training_rows
from lpvis.features import match_districts, norm_name, smooth_features
from lpvis.models import make_model
from lpvis.uncertainty import apply_conformal, conformal_scale, coverage, residual_interval
from lpvis.validation import agreement_matrix, auc_lower_is_positive, spearman_ci, weighted_kappa
from lpvis.wealth import pca_wealth_index
from lpvis.config import results_subfolder
from lpvis.final import build_final_cells, check_final, quantile_class, unit_table

rng = np.random.default_rng(0)


def test_spatial_blocks_group_nearby_points():
    lon = np.array([74.30, 74.31, 74.90, 67.0])
    lat = np.array([31.50, 31.51, 31.50, 24.9])
    b = spatial_blocks(lon, lat, 25)
    assert b[0] == b[1] and b[0] != b[2] and b[0] != b[3]


def test_block_folds_keep_blocks_together():
    blocks = np.repeat(np.arange(20), 5)
    folds = block_folds(blocks, 5)
    for blk in range(20):
        assert len(set(folds[blocks == blk])) == 1
    assert len(set(folds)) == 5


def test_metrics_perfect_ranking():
    y = np.arange(50, dtype=float)
    m = metrics(y, y * 2 + 1)
    assert abs(m["spearman"] - 1) < 1e-9 and m["bottom_quintile_recall"] == 1.0


def test_cross_validate_ridge_learns_signal():
    X = rng.normal(size=(300, 5))
    y = X @ np.array([1.0, -0.5, 0, 0, 0.2]) + rng.normal(scale=0.3, size=300)
    folds = block_folds(np.arange(300) // 10, 5)
    oof, m = cross_validate(lambda: make_model("ridge"), X, y, folds)
    assert m["spearman"] > 0.9 and not np.isnan(oof).any()


def test_cross_validate_with_sample_weight_pipeline():
    X = rng.normal(size=(100, 3))
    y = X[:, 0] + rng.normal(scale=0.1, size=100)
    folds = block_folds(np.arange(100) // 5, 5)
    _, m = cross_validate(lambda: make_model("ridge"), X, y, folds, sample_weight=np.ones(100))
    assert m["spearman"] > 0.9


def test_conformal_reaches_nominal_coverage():
    y = rng.normal(size=2000)
    lo, hi = np.full(2000, -0.5), np.full(2000, 0.5)          # far too narrow
    adj = conformal_scale(y[:1000], lo[:1000], hi[:1000], 0.8)
    lo2, hi2 = apply_conformal(lo[1000:], hi[1000:], adj)
    assert 0.76 <= coverage(y[1000:], lo2, hi2) <= 0.84


def test_residual_interval_symmetric():
    lo, hi = residual_interval(np.zeros(3), np.linspace(-1, 1, 101), 0.8)
    assert np.allclose(-lo, hi)


def test_terciles_and_priority():
    w = pd.Series(np.arange(9, dtype=float))
    h = pd.Series(np.arange(9, dtype=float)[::-1])
    t = terciles(w)
    assert list(t.value_counts().sort_index()) == [3, 3, 3]
    b = bivariate_class(w, h)
    assert b.priority.sum() == 3 and set(b.biv_code[b.priority]) == {"W1H3"}


def test_weighted_kappa_bounds():
    a = rng.integers(1, 6, 200)
    assert abs(weighted_kappa(a, a) - 1) < 1e-9
    assert weighted_kappa(a, rng.integers(1, 6, 200)) < 0.3


def test_auc_lower_is_positive():
    r = auc_lower_is_positive(rng.normal(-2, 1, 50), rng.normal(0, 1, 500))
    assert r["auc"] > 0.85


def test_spearman_ci_contains_rho():
    x = rng.normal(size=100)
    r = spearman_ci(x, x + rng.normal(scale=0.5, size=100), n_boot=300)
    assert r["ci_low"] <= r["rho"] <= r["ci_high"]


def test_agreement_matrix_directions():
    res = agreement_matrix({"a": ("rho", 0.6, "t1", ">="), "b": ("rho", -0.7, "t2", "<="), "c": ("rho", None, "t1", ">=")},
                           {"t1": 0.5, "t2": -0.5})
    assert list(res["pass"]) == [True, True, None]


def test_pca_sign_follows_anchor():
    car = rng.integers(0, 2, 500)
    X = pd.DataFrame({"car": car, "fridge": np.clip(car + rng.integers(0, 2, 500), 0, 1),
                      "mud_floor": 1 - car})
    s, load, ex = pca_wealth_index(X, anchor="car")
    assert load["car"] > 0 and load["mud_floor"] < 0 and s[car == 1].mean() > s[car == 0].mean()


def test_norm_and_match_districts():
    assert norm_name("D. I. Khan") == "deraismailkhan"
    m = match_districts(pd.Series(["lahore", "d. g. khan", "sheikhupura", "nowhere"]),
                        pd.Series(["Lahore", "Dera Ghazi Khan", "Sheikhupura", "Kasur"]))
    got = dict(zip(m.pslm_name, m.gaul_name))
    assert got["lahore"] == "Lahore" and got["d. g. khan"] == "Dera Ghazi Khan" and pd.isna(got["nowhere"])


def test_smooth_features_averages_neighbours():
    df = pd.DataFrame({"f": [0.0, 10.0, 100.0]})
    out = smooth_features(df, np.array([0, 500, 10000]), np.array([0, 0, 0]), ["f"], radius=2000)
    assert out.f.tolist() == [5.0, 5.0, 100.0]


def test_stack_training_rows():
    Xc = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    Xd = pd.DataFrame({"a": [5], "b": [6], "extra": [0]})
    X, y, w, is_c = stack_training_rows(Xc, pd.Series([0.1, 0.2]), Xd, pd.Series([0.3]), 5.0)
    assert list(X.columns) == ["a", "b"] and list(w) == [1, 1, 5] and is_c.tolist() == [True, True, False]


def test_results_layout_keeps_dhs_private():
    assert results_subfolder("oof_predictions.csv") == "private_DHS"
    assert results_subfolder("v4_cluster_districts.csv") == "private_DHS"
    assert results_subfolder("v4_baselines.csv") == "validation"
    assert results_subfolder("heat_audit.csv") == "heat"
    assert results_subfolder("priority_probability_cells.csv") == "uncertainty"
    assert results_subfolder("something_new.csv") is None


def _toy_final():
    n = 60
    ids = [f"C{i}_1" for i in range(n)]
    w = np.linspace(-1, 2, n)
    cells = pd.DataFrame({"cell_id": ids, "zone": ["rural"] * 30 + ["urban_core"] * 30, "wealth_native": w,
                          "wealth_quintile": np.ceil(pd.Series(w).rank(pct=True) * 5)})
    pop = np.where(np.arange(n) < 12, 0, 500)                    # the 12 poorest cells are empty
    audit = pd.DataFrame({"cell_id": ids, "pop": pop, "bm_n": np.where(pop > 0, 10, 0), "inhabited": pop > 0,
                          "l2": np.tile([44.0, 47.0, 45.0], n // 3), "l2_valid_share": 1.0})
    return cells, audit


def test_final_ranks_inhabited_cells_only():
    cells, audit = _toy_final()
    prob = pd.DataFrame({"cell_id": cells.cell_id, "p_priority": 0.0, "priority_point": False})
    c = build_final_cells(cells, audit, prob)
    assert c.loc[~c.inhabited, "wealth_quintile"].isna().all()           # empty cells are not ranked
    assert set(c.loc[c.inhabited, "wealth_quintile"].value_counts()) <= {9, 10}  # 48 inhabited cells in 5 classes
    assert c.loc[c.inhabited, "wealth_quintile"].min() == 1 and c.loc[~c.inhabited, "priority"].sum() == 0
    assert "wealth_quintile_allcells" in c                                  # the old column is kept, renamed


def test_final_priority_matches_point_list():
    cells, audit = _toy_final()
    prob = pd.DataFrame({"cell_id": cells.cell_id, "p_priority": 0.9, "priority_point": False})
    c0 = build_final_cells(cells, audit, prob)
    prob["priority_point"] = prob.cell_id.isin(c0.cell_id[c0.priority])
    c = build_final_cells(cells, audit, prob)
    assert check_final(c) == []
    assert c.priority.sum() > 0 and (c.wealth_t[c.priority] == 1).all() and (c.heat_t[c.priority] == 3).all()
    prob.loc[0, "priority_point"] = not prob.loc[0, "priority_point"]
    assert check_final(build_final_cells(cells, audit, prob))                # a mismatch is reported


def test_quantile_class_and_unit_table():
    v = pd.Series(np.arange(10.0))
    q = quantile_class(v, 5, pd.Series([True] * 10))
    assert q.tolist() == [1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    cells, audit = _toy_final()
    prob = pd.DataFrame({"cell_id": cells.cell_id, "p_priority": 0.5, "priority_point": False})
    c = build_final_cells(cells, audit, prob)
    t = unit_table(c, ["zone"])
    assert t.cells.sum() == 60 and t.inhabited_cells.sum() == 48


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok ", t.__name__)
    print(f"{len(tests)} tests passed")
