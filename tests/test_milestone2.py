"""Automated verification tests for Milestone 2 experiments, statistics, and figures."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"


def test_exp1_outputs_and_calibration_improvement() -> None:
    data = json.loads((RESULTS_DIR / "exp1_temporal_benchmark.json").read_text(encoding="utf-8"))
    best_key = data["best_raw_platt_model"]
    assert best_key.endswith("__raw_platt")
    m_name = best_key.split("__")[0]

    # Verify raw_platt strictly improves ECE and Brier over uncalibrated smote and ro_tl
    platt_m = data["models"][best_key]["test_at_0.50"]
    smote_m = data["models"][f"{m_name}__smote"]["test_at_0.50"]
    rotl_m = data["models"][f"{m_name}__ro_tl"]["test_at_0.50"]

    assert platt_m["ece_10q"] < smote_m["ece_10q"]
    assert platt_m["ece_10q"] < rotl_m["ece_10q"]
    assert platt_m["brier"] < smote_m["brier"]
    assert platt_m["brier"] < rotl_m["brier"]

    # Check frozen OOF thresholds were carried directly into test evaluation
    for k, rec in data["models"].items():
        frozen = rec["frozen_oof_thresholds"]
        assert rec["test_at_0.50"]["threshold"] == frozen["default_0.50"]
        assert rec["test_at_youden_j"]["threshold"] == frozen["youden_j"]
        assert rec["test_at_bayes_5to1"]["threshold"] == frozen["bayes_5to1"]

        # Verify finite uncapped ROC-AUC & valid 95% bootstrap CI ordering
        auc = rec["test_at_0.50"]["roc_auc"]
        lo, hi = rec["test_ci_95_at_bayes_5to1"]["roc_auc"]
        assert math.isfinite(auc) and 0.5 < auc < 1.0
        assert lo <= auc <= hi, f"CI mismatch for {k}: {auc} not in [{lo}, {hi}]"

    # Check paired tests exist and have Holm-adjusted p-values in [0, 1]
    pt = data["paired_tests_vs_best_raw_platt"]
    assert len(pt) >= 12
    for row in pt:
        assert 0.0 <= row["p_holm"] <= 1.0


def test_exp2_domain_adaptation_outputs() -> None:
    data = json.loads((RESULTS_DIR / "exp2_domain_adaptation.json").read_text(encoding="utf-8"))
    assert data["n_splits"] == 20
    assert data["target_n"] == 491
    for m in ["logreg", "lgbm"]:
        reg = data["models"][m]["regularized_stacking_transfer"]["summary"]
        zs = data["models"][m]["zero_shot_source"]["summary"]
        mumu = data["models"][m]["mumu_retrain_ro_tl"]["summary"]
        assert math.isfinite(reg["roc_auc"]["mean"])
        assert reg["roc_auc"]["mean"] > zs["roc_auc"]["mean"]
        assert reg["brier"]["mean"] < mumu["brier"]["mean"]
        assert reg["ece_10q"]["mean"] < mumu["ece_10q"]["mean"]

    assert len(data["wilcoxon_tests"]) >= 12


def test_exp3_xai_and_fairness_outputs() -> None:
    data = json.loads((RESULTS_DIR / "exp3_xai_fairness.json").read_text(encoding="utf-8"))
    assert data["n_boot_xai"] == 30
    for s in ["raw", "smote", "ro_tl"]:
        rho = data["xai_stability"][s]["shap_pairwise_stability"]["spearman_mean"]
        assert -1.0 <= rho <= 1.0
    sub_df = pd.read_csv(RESULTS_DIR / "exp3_subgroup_fairness.csv")
    assert len(sub_df) >= 10
    assert {"Sex", "Age Band", "Diabetes Hx", "Race/Ethnicity"}.issubset(set(sub_df["group"].unique()))


def test_all_5_figures_exist_and_open() -> None:
    expected = [
        "fig1_calibration_reliability.png",
        "fig2_decision_curve_analysis.png",
        "fig3_cross_cohort_adaptation.png",
        "fig4_xai_stability_and_shap.png",
        "fig5_subgroup_fairness_audit.png",
    ]
    for fn in expected:
        p = FIG_DIR / fn
        assert p.exists(), f"Missing figure: {p}"
        assert p.stat().st_size > 30_000, f"Figure suspiciously small: {p}"
        with Image.open(p) as img:
            w, h = img.size
            assert w > 1000 and h > 800
