"""Automated audit & mathematical invariant tests for Milestone 4.

Run: pytest tests/test_milestone4.py -v
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from clinical_triage_engine import CKDTriageEngine  # noqa: E402
from harmonize import TIER1_COMMON_FEATURES  # noqa: E402
from survival_utils import (  # noqa: E402
    PenalizedCoxPH,
    harrell_c_index,
    kaplan_meier,
    logrank_test_multigroup,
)

PROC_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"


def test_survival_utils_synthetic_exactness() -> None:
    """Verify Harrell's C-index, Cox PH sign recovery, KM monotonicity & log-rank test."""
    times = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    events = np.array([1, 1, 1, 1, 1, 1])
    risk_perfect = np.array([6.0, 5.0, 4.0, 3.0, 2.0, 1.0])
    assert abs(harrell_c_index(times, events, risk_perfect) - 1.0) < 1e-9

    # KM monotonicity
    u_t, s_v = kaplan_meier(times, events)
    assert np.all(np.diff(s_v) <= 1e-12)
    assert s_v[-1] == 0.0

    # Log-rank cleanly separates two distinct survival groups
    rng = np.random.default_rng(42)
    t_lo = rng.exponential(scale=10.0, size=60)
    t_hi = rng.exponential(scale=2.0, size=60)
    t_all = np.concatenate([t_lo, t_hi])
    e_all = np.ones(120, dtype=int)
    g_all = np.array([0] * 60 + [1] * 60)
    lr = logrank_test_multigroup(t_all, e_all, g_all)
    assert lr["p_value"] < 0.001

    # Penalized Cox recovers positive sign for higher-risk indicator
    cox = PenalizedCoxPH(l2=0.5).fit(g_all.reshape(-1, 1), t_all, e_all)
    assert cox.coef_[0] > 0.5


@pytest.mark.skipif(
    not (PROC_DIR / "nhanes_2021_2023.csv").exists(),
    reason="Gitignored data/processed/ not present in fresh clone; run src/download_data.py && src/harmonize.py.",
)
def test_enriched_nhanes_schema_and_no_cvd_leak() -> None:
    assert "cvd_hx" not in TIER1_COMMON_FEATURES
    assert "chf_hx" not in TIER1_COMMON_FEATURES
    assert "wtmec2yr" not in TIER1_COMMON_FEATURES

    nh_l = pd.read_csv(PROC_DIR / "nhanes_2021_2023.csv")
    for col in ["wtmec2yr", "ckd_albuminuria_only", "ckd_kdigo_high_risk", "cvd_hx", "chf_hx"]:
        assert col in nh_l.columns, f"Missing enriched column: {col}"
    assert (nh_l["wtmec2yr"] > 0).sum() > 4000
    assert set(nh_l["ckd_kdigo_high_risk"].unique()).issubset({0, 1})


def test_exp8_beats_mod_partial_scored_and_survey_weights() -> None:
    df_c = pd.read_csv(RESULTS_DIR / "exp8_baselines_comparison.csv")
    df_s = pd.read_csv(RESULTS_DIR / "exp8_survey_weighted.csv")
    assert "Bang_SCORED_2007" not in set(df_c["model"])
    assert "Bang_SCORED_2007" not in set(df_s["model"])
    for ep in ["ckd_kdigo", "ckd_stage35", "ckd_kdigo_high_risk"]:
        sub = df_c[df_c["endpoint"] == ep].set_index("model")
        assert sub.loc["Tier_1B_Common10_LGBM", "roc_auc"] > sub.loc["Mod_Partial_SCORED_2007", "roc_auc"]
        assert sub.loc["Tier_1C_CBC_LGBM", "roc_auc"] > sub.loc["Mod_Partial_SCORED_2007", "roc_auc"]
    assert (df_s["weighted_roc_auc"] > 0.75).all()
    assert (df_s["us_adults_represented_millions"] > 150.0).all()


def test_exp9_gc_mcp_fixes_young_adult_coverage() -> None:
    df_s = pd.read_csv(RESULTS_DIR / "exp9_gc_conformal_subgroups.csv")
    for m in ["lgbm", "xgb"]:
        sub = df_s[(df_s["model"] == m) & (df_s["subgroup"] == "18-44")].set_index("method")
        cov_mond = float(sub.loc["class_mondrian_cp", "class1_ckd_coverage"])
        cov_gcmcp = float(sub.loc["age_class_gc_mcp", "class1_ckd_coverage"])
        assert cov_gcmcp >= cov_mond + 0.20, f"Expected GC-MCP lift for 18-44: {cov_gcmcp} vs {cov_mond}"
        assert cov_gcmcp >= 0.85


def test_exp10_survival_transfer_and_logrank() -> None:
    data = json.loads((RESULTS_DIR / "exp10_survival_transfer.json").read_text(encoding="utf-8"))
    c_tr = data["summary"]["transfer_cox_ph"]["c_index"]["mean"]
    c_tw = data["summary"]["tawam_only_cox_ph"]["c_index"]["mean"]
    c_zs = data["summary"]["zero_shot_us_risk_score"]["c_index"]["mean"]
    assert c_tr > c_zs
    assert c_tr > c_tw
    assert data["oof_km_logrank_test"]["p_value"] < 1e-6


def test_exp11_multitask_phenotypes_valid() -> None:
    df_e = pd.read_csv(RESULTS_DIR / "exp11_endpoint_comparison.csv")
    df_r = pd.read_csv(RESULTS_DIR / "exp11_phenotype_routing.csv")
    assert len(df_e) == 20  # 5 models x 4 endpoints
    assert df_e["roc_auc"].notna().all()
    assert set(df_e["model"].unique()) >= {"DualHeadTabResNet", "DualHead_LGBM_Union", "lgbm", "xgb", "histgb"}
    assert len(df_r) == 4


def test_clinical_triage_engine_roundtrip() -> None:
    eng = CKDTriageEngine.load(RESULTS_DIR)
    sample = {
        "label": "Audit Case",
        "age": 60, "sex_female": 0, "bmi": 30.0, "sbp": 145, "dbp": 88,
        "hba1c": 7.5, "total_chol_mmol": 5.3, "diabetes_hx": 1, "hypertension_hx": 1, "smoking_hx": 0,
        "race_ethnicity": "Non-Hispanic Black",
    }
    res = eng.predict_patient(sample)
    assert 0.0 <= res["risk_any_ckd_global_platt"] <= 1.0
    assert 0.0 <= res["risk_any_ckd_multicalibrated"] <= 1.0
    assert res["triage_decision"] in {"SKIP_LAB", "REFER_LAB", "PRIORITY_REFER"}
    assert len(res["local_shap_log_odds"]) == len(TIER1_COMMON_FEATURES)
    assert all(math.isfinite(v) for v in res["local_shap_log_odds"].values())


def test_m4_figures_and_model_artifact_compact() -> None:
    for fn in [
        "fig11_clinical_baselines_and_survey_weights.png",
        "fig12_group_conditional_conformal.png",
        "fig13_tawam_survival_transfer.png",
        "fig14_multitask_kdigo_phenotypes.png",
        "fig15_patient_triage_vignettes.png",
    ]:
        p = FIG_DIR / fn
        assert p.exists(), f"Missing {p}"
        assert p.stat().st_size > 30_000, f"Too small: {p}"
    assert (RESULTS_DIR / "triage_engine_models.joblib").stat().st_size < 2_000_000
