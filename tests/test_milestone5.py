"""Automated audit & mathematical invariant tests for Milestone 5.

Run: pytest tests/test_milestone5.py -v
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from harmonize import EXCLUDED_LEAKAGE_FEATURES, TIER1_COMMON_FEATURES, ekfc_2021_egfr  # noqa: E402

RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"


def test_ekfc_2021_reference_and_continuity() -> None:
    # At exact Q (0.7 F / 0.9 M) and age 40, EKFC MUST equal 107.3
    got = ekfc_2021_egfr(np.array([0.7, 0.9]), np.array([40.0, 40.0]), np.array([1, 0]))
    assert np.allclose(got, [107.3, 107.3], atol=1e-4)

    # Continuity across age 25 boundary (< 1 mL/min/1.73 m^2 jump)
    gf = ekfc_2021_egfr(np.array([0.7, 0.7]), np.array([24.99, 25.00]), np.array([1, 1]))
    gm = ekfc_2021_egfr(np.array([0.9, 0.9]), np.array([24.99, 25.00]), np.array([0, 0]))
    assert abs(gf[0] - gf[1]) < 1.0
    assert abs(gm[0] - gm[1]) < 1.0


def test_ekfc_excluded_and_tier1_unchanged() -> None:
    assert "egfr_ekfc2021" in EXCLUDED_LEAKAGE_FEATURES
    assert len(TIER1_COMMON_FEATURES) == 10
    assert "serum_uric_acid_mgdl" not in TIER1_COMMON_FEATURES
    assert "serum_albumin_gdl" not in TIER1_COMMON_FEATURES


def test_exp12_ekfc_and_six_tier_ladder() -> None:
    df_d = pd.read_csv(RESULTS_DIR / "exp12_definition_sensitivity.csv")
    df_t = pd.read_csv(RESULTS_DIR / "exp12_six_tier_ladder.csv")
    assert len(df_d) == 6
    assert len(df_t) == 12
    assert df_d["roc_auc"].notna().all()
    assert df_t["roc_auc"].notna().all()

    for m in ["lgbm", "xgb"]:
        sub = df_t[df_t["model"] == m].set_index("tier")
        assert sub.loc["Tier_2B_RoutineNoRenal", "roc_auc"] > sub.loc["Tier_0_Basic", "roc_auc"]
        assert sub.loc["Tier_2B_RoutineNoRenal", "pr_auc"] > sub.loc["Tier_0_Basic", "pr_auc"]


def test_exp13_shift_adaptive_conformal_and_tawam() -> None:
    data = json.loads((RESULTS_DIR / "exp13_shift_conformal_readiness.json").read_text(encoding="utf-8"))
    # Removed invalid 8-criterion scorecard must NOT be present
    assert "deployment_readiness_scorecard" not in data
    assert "readiness_totals" not in data
    assert not (RESULTS_DIR / "exp13_deployment_readiness_scorecard.csv").exists()
    assert "tawam_task_note" in data

    aci = {r["method"]: r for r in data["online_aci_summary"]}
    # All static & ACI baselines must be reported side by side (including static_mondrian)
    assert "static_mondrian" in aci
    assert aci["aci_marginal_g0.02"]["phase2_post_shock_coverage"] > aci["static_marginal"]["phase2_post_shock_coverage"]
    assert aci["aci_marginal_g0.02"]["worst_250_window_coverage"] > aci["static_marginal"]["worst_250_window_coverage"]
    assert abs(aci["aci_class_conditional_g0.02"]["phase2_post_shock_coverage"] - 0.90) <= 0.03

    # Cross-task US prev -> UAE 9-yr incident: Mondrian splitting prevents marginal collapse (0.00 -> >=0.85)
    tw = {r["method"]: r for r in data["tawam_weighted_conformal"]}
    assert tw["unweighted_us_mondrian_cp"]["class1_ckd_coverage"] >= 0.85
    assert tw["weighted_us_mondrian_cp"]["class1_ckd_coverage"] >= 0.85
    assert tw["weighted_us_mondrian_cp"]["class1_ckd_coverage"] > tw["unweighted_us_marginal_cp"]["class1_ckd_coverage"]
    assert tw["weighted_us_mondrian_cp"]["marginal_coverage"] > tw["unweighted_us_mondrian_cp"]["marginal_coverage"]


def test_m5_figures_exist() -> None:
    for fn in [
        "fig16_ekfc_age_adapted_and_biomarker_ladder.png",
        "fig17_shift_adaptive_conformal_and_readiness.png",
    ]:
        p = FIG_DIR / fn
        assert p.exists(), f"Missing {p}"
        assert p.stat().st_size > 30_000, f"Too small: {p}"
