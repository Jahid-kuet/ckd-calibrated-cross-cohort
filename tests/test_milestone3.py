"""Automated audit & invariant tests for Milestone 3 advanced extensions.

Run: pytest tests/test_milestone3.py -v
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from harmonize import EXCLUDED_LEAKAGE_FEATURES, TIER1_COMMON_FEATURES  # noqa: E402

PROC_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
NB_PATH = ROOT / "notebooks" / "kaggle_gpu_deep_tabular_ckd.ipynb"


@pytest.mark.skipif(
    not all((PROC_DIR / f).exists() for f in ["nhanes_2013_2014.csv", "nhanes_2015_2016.csv", "nhanes_2017_2018.csv", "nhanes_2021_2023.csv", "nhanes_dev_2013_2018.csv"]),
    reason="Gitignored data/processed/ not present in fresh clone; run src/download_data.py && src/harmonize.py.",
)
def test_multicycle_nhanes_zero_overlap_and_size() -> None:
    cycles = {
        "H": pd.read_csv(PROC_DIR / "nhanes_2013_2014.csv"),
        "I": pd.read_csv(PROC_DIR / "nhanes_2015_2016.csv"),
        "J": pd.read_csv(PROC_DIR / "nhanes_2017_2018.csv"),
        "L": pd.read_csv(PROC_DIR / "nhanes_2021_2023.csv"),
    }
    dev = pd.read_csv(PROC_DIR / "nhanes_dev_2013_2018.csv")
    assert len(dev) > 14000
    assert len(dev) == len(cycles["H"]) + len(cycles["I"]) + len(cycles["J"])

    keys = list(cycles.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            ov = set(cycles[keys[i]]["patient_id"]).intersection(set(cycles[keys[j]]["patient_id"]))
            assert len(ov) == 0, f"Overlap between {keys[i]} and {keys[j]}: {len(ov)}"


def test_kiq022_awareness_strictly_excluded_from_features() -> None:
    assert "ckd_awareness_kiq022" in EXCLUDED_LEAKAGE_FEATURES
    assert "ckd_awareness_kiq022" not in TIER1_COMMON_FEATURES


def test_exp4_outputs_and_multicalibration_improvement() -> None:
    data = json.loads((RESULTS_DIR / "exp4_multicalibration_fairness.json").read_text(encoding="utf-8"))
    for fname in ["exp4_temporal_scaling.csv", "exp4_fairness_comparison.csv", "exp4_age_pareto.csv"]:
        assert (RESULTS_DIR / fname).exists()

    for m in ["xgb", "lgbm"]:
        regs = data["fairness_remediation"][m]["regimes"]
        glob = regs["global_platt__global_bayes5"]
        ra = regs["race_age_multical__global_bayes5"]
        assert math.isfinite(ra["max_race_abs_citl"])
        # Race×Age shrunk multicalibration must reduce max |CITL| & overall ECE vs global Platt
        assert ra["max_race_abs_citl"] < glob["max_race_abs_citl"]
        assert ra["ece_10q"] <= glob["ece_10q"]

    yld = data["undiagnosed_ckd_yield"]["phenotypes"]["all_ckd_kdigo"]
    assert 50.0 < yld["unaware_pct"] < 100.0
    assert 0.0 < yld["thresholds"]["bayes_5to1"]["pct_undiagnosed_detected"] <= 100.0


def test_exp5_conformal_coverage_guarantee() -> None:
    df_nh = pd.read_csv(RESULTS_DIR / "exp5_conformal_nhanes.csv")
    df_tw = pd.read_csv(RESULTS_DIR / "exp5_conformal_tawam.csv")
    assert len(df_nh) == 24  # 2 models * 3 treatments * 4 alphas
    assert len(df_tw) == 2

    sub90 = df_nh[df_nh["nominal_coverage"] == 0.90]
    for _, r in sub90.iterrows():
        assert r["class1_ckd_coverage"] >= 0.87, f"Low CKD coverage: {r.to_dict()}"
        assert r["class0_nonckd_coverage"] >= 0.87, f"Low non-CKD coverage: {r.to_dict()}"

    # Calibrated raw_platt yields sharper (smaller) sets than resampling @ 90%
    for m in ["xgb", "lgbm"]:
        sm = sub90[sub90["model"] == m].set_index("treatment")
        assert sm.loc["raw_platt", "avg_set_size"] <= sm.loc["smote", "avg_set_size"]
        assert sm.loc["raw_platt", "avg_set_size"] <= sm.loc["ro_tl", "avg_set_size"]


def test_exp6_deep_tabular_and_cost_ladder() -> None:
    df_m = pd.read_csv(RESULTS_DIR / "exp6_model_comparison.csv")
    df_l = pd.read_csv(RESULTS_DIR / "exp6_cost_ladder.csv")
    assert len(df_m) == 6
    assert len(df_l) == 8
    for col in ["roc_auc", "pr_auc", "brier", "ece_10q"]:
        assert df_m[col].notna().all()
        assert df_l[col].notna().all()

    # Tier 1C (with CBC hemoglobin) must beat Tier 0 (Zero-Lab) on ROC-AUC and PR-AUC
    for m in ["lgbm", "xgb"]:
        sm = df_l[df_l["model"] == m].set_index("tier")
        assert sm.loc["Tier_1C_CBC", "roc_auc"] > sm.loc["Tier_0_ZeroLab", "roc_auc"]
        assert sm.loc["Tier_1C_CBC", "pr_auc"] > sm.loc["Tier_0_ZeroLab", "pr_auc"]


def test_exp7_stress_and_sample_efficiency() -> None:
    df_e = pd.read_csv(RESULTS_DIR / "exp7_tawam_sample_efficiency.csv")
    df_m = pd.read_csv(RESULTS_DIR / "exp7_missing_lab_stress.csv")
    df_n = pd.read_csv(RESULTS_DIR / "exp7_noise_stress.csv")
    assert set(df_e["n_adapt"].unique()) == {25, 50, 75, 100, 150}
    assert set(df_m["mask_rate"].unique()) == {0.0, 0.2, 0.4, 0.6, 0.8, 1.0}
    assert set(df_n["noise_level"].unique()) == {"clean_0x", "mild_1x", "moderate_2x", "severe_3x"}

    # Stacking transfer beats naive RO+TL retraining at every target sample size
    for n_ad in [25, 50, 75, 100, 150]:
        sub = df_e[df_e["n_adapt"] == n_ad].set_index("strategy")
        assert sub.loc["regularized_stacking_transfer", "roc_auc_mean"] > sub.loc["mumu_retrain_ro_tl", "roc_auc_mean"]


def test_m3_figures_and_kaggle_notebook_valid() -> None:
    figs = [
        "fig6_multicycle_scaling_and_undiagnosed.png",
        "fig7_multicalibration_fairness_remediation.png",
        "fig8_conformal_selective_referral.png",
        "fig9_deep_tabular_and_cost_ladder.png",
        "fig10_stress_and_sample_efficiency.png",
    ]
    for fn in figs:
        p = FIG_DIR / fn
        assert p.exists(), f"Missing figure: {p}"
        assert p.stat().st_size > 30_000, f"Figure suspiciously small: {p}"

    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 3
