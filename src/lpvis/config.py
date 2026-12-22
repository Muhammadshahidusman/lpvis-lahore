"""Load config.yaml and resolve paths relative to the project root."""
from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]

# Where each result file lives inside ../Results. Scripts call rpath("name.csv") instead of building the
# path by hand, so the folder layout is defined once, here. Names not listed stay in the Results root.
RESULTS_LAYOUT = {
    # step 31: the final, inhabited-cell products used by the maps, API and exports
    "final": ["final_summary.md", "final_mouza_2024.csv", "final_tehsil_2024.csv", "final_zone_2024.csv"],
    # validation legs and the checks around them (steps 08, 13, 18, 25, 26, 29, 30)
    "validation": ["validation_results.csv", "validation_results.md", "validation_detail.csv", "validation_log.txt",
                   "morphology_ablation.csv", "morphology_ablation.md", "spike_results.md",
                   "review_checks.csv", "review_checks_log.txt"],
    # model comparison (step 09)
    "models": ["model_results.csv", "model_results_with_gaz.csv", "rq1_feature_groups.csv", "rq1_scale_check.csv",
               "rq1_log.txt"],
    # step 14 all-cell overlay (superseded, kept as the audit baseline) and step 27 heat audit
    "heat": ["poverty_heat_summary.md", "poverty_heat_mouza.csv", "mouza_table8_popweighted.csv",
             "tehsil_table7_popweighted.csv"],
    # intervals (step 10) and the bootstrap (step 28)
    "uncertainty": ["uncertainty_report.md", "uncertainty_log.txt", "interval_audit_coverage.csv",
                    "mondrian_conformal_by_zone.csv", "bootstrap_cell_summaries.csv", "bootstrap_draw_seeds.csv",
                    "katchi_uncertainty.csv", "tehsil_wealth_bootstrap_ci.csv", "priority_probability_cells.csv",
                    "priority_mouza_ranks.csv"],
    # DHS-derived tables (cluster ids with wealth or districts). Never share or commit this folder.
    "private_DHS": ["oof_predictions.csv", "oof_predictions_with_gaz.csv", "v4_cluster_districts.csv"],
}
_PREFIX_LAYOUT = [("v1_", "validation"), ("v2_", "validation"), ("v3_", "validation"), ("v4_", "validation"),
                  ("rerun_", "validation"), ("heat_", "heat")]
_BY_NAME = {n: sub for sub, names in RESULTS_LAYOUT.items() for n in names}


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    p = cfg["paths"]
    for key in ("raw", "processed", "external", "gee_exports", "outputs"):
        p[key] = (ROOT / p[key]).resolve()
    for key in ("processed", "external", "gee_exports", "outputs"):
        p[key].mkdir(parents=True, exist_ok=True)
    return cfg


@lru_cache(maxsize=1)
def _outputs() -> Path:
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        return (ROOT / yaml.safe_load(f)["paths"]["outputs"]).resolve()


def results_subfolder(name: str) -> str | None:
    """Subfolder of ../Results that holds the file `name` (None = Results root)."""
    if name in _BY_NAME:
        return _BY_NAME[name]
    for prefix, sub in _PREFIX_LAYOUT:
        if name.startswith(prefix):
            return sub
    return None


def rpath(name: str) -> Path:
    """Full path of a result file, e.g. rpath("validation_results.csv") -> Results/validation/validation_results.csv.

    The parent folder is created, so the same call works for reading and writing.
    """
    sub = results_subfolder(name)
    p = _outputs() / sub / name if sub else _outputs() / name
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def raw_path(cfg: dict, key: str) -> Path:
    """Absolute path of an input listed under `inputs:` in config.yaml."""
    return cfg["paths"]["raw"] / cfg["inputs"][key]


def get_logger(name: str) -> logging.Logger:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    return logging.getLogger(name)
