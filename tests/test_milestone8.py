"""Automated audit & mathematical invariant tests for Milestone 8 (exp17).

Reads only tracked results/ outputs + pure unit checks (zero raw-data dependency,
so fresh clones pass all Milestone 8 tests with 0 skips).

Run: pytest tests/test_milestone8.py -v
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp17_core5_publication_rigor import exact_conformal_quantile  # noqa: E402

RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
SAP_DOC = ROOT / "docs" / "CORE_5_PAPER_SAP_AND_TABLES.md"


def test_exact_conformal_quantile_fixes_off_by_one() -> None:
    """At n=100, alpha=0.10, ceil((100+1)*0.90) = 91st order statistic (91.0, NOT 92.0)."""
    scores = np.arange(1.0, 101.0)
    assert exact_conformal_quantile(scores, 0.10) == 91.0
    # n=9, alpha=0.10 -> ceil(10*0.90)=9 -> 9th smallest
    assert exact_conformal_quantile(np.arange(1.0, 10.0), 0.10) == 9.0
    # n=5, alpha=0.05 -> ceil(6*0.95)=6 > 5 -> returns 1.0 fallback
    assert exact_conformal_quantile(np.array([0.1, 0.2, 0.3, 0.4, 0.5]), 0.05) == 1.0


def test_exp17_json_and_csvs_complete() -> None:
    data = json.loads((RESULTS_DIR / "exp17_core5_publication_rigor.json").read_text(encoding="utf-8"))
    for fname in [
        "exp17_primary_hypotheses_sap.csv",
        "exp17_multiseed_stability.csv",
        "exp17_conformal_exact_vs_conservative.csv",
        "exp17_deployable_default_comparison.csv",
        "exp17_survey_psu_bootstrap.csv",
        "exp17_tawam_50splits_transfer.csv",
    ]:
        assert (RESULTS_DIR / fname).exists(), f"Missing {fname}"

    # 5 pre-specified Holm-adjusted primary hypotheses
    sap = data["primary_hypotheses_sap"]
    assert len(sap) == 5
    for r in sap:
        assert math.isfinite(r["estimate"])
        assert math.isfinite(r["ci_lo"]) and math.isfinite(r["ci_hi"])
        assert r["ci_lo"] <= r["ci_hi"]
        assert 0.0 <= r["p_raw"] <= r["p_holm"] <= 1.0

    # 10-seed stability for LightGBM HIJ & XGBoost
    df_ms = pd.read_csv(RESULTS_DIR / "exp17_multiseed_stability.csv")
    lgb_r = df_ms[df_ms["experiment_model"] == "core1__lgbm_hij_platt"]
    assert (lgb_r["n_seeds"] == 10).all()

    # 50 repeated Tawam cross-task splits
    df_tw = pd.read_csv(RESULTS_DIR / "exp17_tawam_50splits_transfer.csv")
    assert len(df_tw) == 3
    assert (df_tw["n_splits"] == 50).all()

    # Post-stratified DEMO_L adult population matches ~253.82M
    ps_m = data["post_stratification_meta"]["post_stratified_millions"]
    assert 250.0 <= ps_m <= 258.0, f"Unexpected post-stratified adult sum: {ps_m}"


def test_core5_sap_doc_matches_json_exactly() -> None:
    assert SAP_DOC.exists(), "Missing docs/CORE_5_PAPER_SAP_AND_TABLES.md"
    txt = SAP_DOC.read_text(encoding="utf-8")
    data = json.loads((RESULTS_DIR / "exp17_core5_publication_rigor.json").read_text(encoding="utf-8"))

    for r in data["primary_hypotheses_sap"]:
        assert r["hypothesis"] in txt
        assert f"{r['estimate']:+.4f}" in txt
        assert f"{r['p_holm']:.5f}" in txt

    for r in data["tawam_50splits_transfer"]:
        assert f"{r['roc_auc_mean']:.4f} ± {r['roc_auc_sd']:.4f}" in txt

    ps_m = data["post_stratification_meta"]["post_stratified_millions"]
    assert f"{ps_m:.2f}M" in txt


def test_fig21_exists() -> None:
    p = FIG_DIR / "fig21_core5_publication_rigor.png"
    assert p.exists(), f"Missing {p}"
    assert p.stat().st_size > 30_000, f"Too small: {p}"
