"""Automated audit & unit tests for Milestone 10 (exp19 & exp20, upgraded in M11).

Zero raw-data dependency so fresh clones pass all Milestone 10 tests with 0 skips.
Run: pytest tests/test_milestone10.py -v
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
M10_DOC = ROOT / "docs" / "MILESTONE_10_MORTALITY_ROLLING_AND_LMIC_EXTERNAL.md"


def test_exp19_mortality_and_rolling_outputs_valid() -> None:
    e19 = json.loads((RESULTS_DIR / "exp19_mortality_and_rolling_audit.json").read_text(encoding="utf-8"))
    assert e19["race_at_inference"] is False
    assert e19["n_eligible"] >= 15000
    assert e19["all_cause_deaths"] >= 600
    assert e19["heart_disease_deaths_ucod001"] == 184
    assert e19["combined_cvd_deaths_ucod001_005"] == 208
    assert e19["strata_overlap_across_cycles"] == 0
    assert e19["n_composite_strata"] == 45

    for fn in [
        "exp19_mortality_false_positives.csv",
        "exp19_competing_risk_cox_fg.csv",
        "exp19_mortality_conformal_safety.csv",
        "exp19_mortality_cindex.csv",
        "exp19_mortality_incremental_beyond_age.csv",
        "exp19_rolling_cycle_audit.csv",
    ]:
        assert (RESULTS_DIR / fn).exists(), f"Missing {fn}"

    df_fp = pd.read_csv(RESULTS_DIR / "exp19_mortality_false_positives.csv")
    t1b = df_fp[df_fp["model"] == "Tier_1B_Common10_LGBM"].set_index("group")
    assert t1b.loc["FP_NonCKD_ScreenPos", "weighted_all_cause_per_1000_py"] > t1b.loc["TN_NonCKD_ScreenNeg", "weighted_all_cause_per_1000_py"]

    hr_fp = e19["false_positive_cox_hr"]["Tier_1B_Common10_LGBM"]["all_cause_age_sex_cycle"]
    hr_full = e19["false_positive_cox_hr"]["Tier_1B_Common10_LGBM"]["all_cause_full_cardiometabolic"]
    assert hr_fp["ci_lo"] <= hr_fp["ahr"] <= hr_fp["ci_hi"] and hr_fp["ci_lo"] > 1.0
    assert hr_full["ci_lo"] <= hr_full["ahr"] <= hr_full["ci_hi"] and hr_full["ci_lo"] > 1.0

    fg_h = e19["false_positive_cox_hr"]["Tier_1B_Common10_LGBM"]["fine_gray_heart_001_age_sex_cycle"]
    assert fg_h["ci_lo"] <= fg_h["shr"] <= fg_h["ci_hi"]

    df_cf = pd.read_csv(RESULTS_DIR / "exp19_mortality_conformal_safety.csv").set_index("group")
    assert "weighted_heart_per_1000_py" in df_cf.columns
    assert df_cf.loc["Skip_{0}", "weighted_all_cause_per_1000_py"] < df_cf.loc["Refer_{0,1}", "weighted_all_cause_per_1000_py"]
    assert df_cf.loc["Refer_{0,1}", "weighted_all_cause_per_1000_py"] < df_cf.loc["Priority_{1}", "weighted_all_cause_per_1000_py"]

    df_ci = pd.read_csv(RESULTS_DIR / "exp19_mortality_cindex.csv")
    assert "Age_Only" in set(df_ci["model"])
    assert "Simple_AgeSexDMHTN_LogReg_OOF" in set(df_ci["model"])
    assert "delta_p_holm" in df_ci.columns

    df_rl = pd.read_csv(RESULTS_DIR / "exp19_rolling_cycle_audit.csv")
    assert list(df_rl["transition"]) == ["Step1_H_to_I", "Step2_HI_to_J", "Step3_HIJ_to_L"]
    assert (df_rl["n_splits"] == 10).all()
    assert "seed42_kdigo_delta_wsens" in df_rl.columns
    assert np.isfinite(df_rl["roc_auc"]).all()


def test_exp20_iraq_external_validation_valid() -> None:
    e20 = json.loads((RESULTS_DIR / "exp20_iraq_external_validation.json").read_text(encoding="utf-8"))
    assert e20["n_total"] == 1779
    assert e20["n_ckd_kdigo"] == 871
    assert e20["anomalous_chol_set_nan"] == 3

    df_zs = pd.read_csv(RESULTS_DIR / "exp20_iraq_zero_shot.csv")
    assert len(df_zs) == 15  # 3 endpoints x 5 models
    for _, r in df_zs.iterrows():
        assert r["roc_auc_ci_lo"] <= r["roc_auc"] <= r["roc_auc_ci_hi"]

    df_loc = pd.read_csv(RESULTS_DIR / "exp20_iraq_local_recal.csv")
    assert {"Platt_CV_Plus", "Target_Only_CV_Plus"}.issubset(set(df_loc["method"]))
    sub = df_loc[df_loc["source_model"] == "NHANES_Shared8_LGBM_ZeroShot"]
    zs_ece = float(sub[sub["n_local"] == 0].iloc[0]["ece_10q_mean"])
    pl200_ece = float(sub[(sub["n_local"] == 200) & (sub["method"] == "Platt_Recal")].iloc[0]["ece_10q_mean"])
    assert math.isfinite(pl200_ece) and pl200_ece < zs_ece
    # Fair OOF Target_Only_LGBM and CV+ conformal coverage checks
    t100_cov = float(sub[(sub["n_local"] == 100) & (sub["method"] == "Target_Only_LGBM")].iloc[0]["ckd_cov_mean"])
    cvp200_cov = float(sub[(sub["n_local"] == 200) & (sub["method"] == "Platt_CV_Plus")].iloc[0]["ckd_cov_mean"])
    assert t100_cov >= 0.80
    assert 0.85 <= cvp200_cov <= 0.98
    assert (sub[sub["n_local"] > 0]["n_splits"] == 20).all()


def test_exp19_exp20_zero_leakage_source_guards() -> None:
    s19 = (ROOT / "src" / "exp19_mortality_linkage_and_rolling_audit.py").read_text(encoding="utf-8")
    assert "cross_val_predict(" in s19
    assert "fit_weighted_group_quantiles(y_ckd[ci_i]" in s19
    assert "build_full_design_psu_replicates(" in s19
    assert "build_composite_strata(" in s19
    assert "FineGraySubdistCox(" in s19

    s20 = (ROOT / "src" / "exp20_iraq_lmic_external_validation.py").read_text(encoding="utf-8")
    assert "assert set(loc_idx).isdisjoint(set(ev_idx))" in s20
    assert "fit_global_platt(z_loc, y_loc)" in s20
    assert "fit_intercept_only(z_loc, y_loc)" in s20
    assert "cv_plus_mondrian_predict_sets(" in s20
    assert "nadeau_bengio" not in s20.lower()


def test_m10_doc_and_readme_sync() -> None:
    assert M10_DOC.exists()
    m10 = M10_DOC.read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    e19 = json.loads((RESULTS_DIR / "exp19_mortality_and_rolling_audit.json").read_text(encoding="utf-8"))
    e20 = json.loads((RESULTS_DIR / "exp20_iraq_external_validation.json").read_text(encoding="utf-8"))

    hr_val = f"{e19['false_positive_cox_hr']['Tier_1B_Common10_LGBM']['all_cause_full_cardiometabolic']['ahr']:.3f}"
    sh8_auc = f"{next(r for r in e20['zero_shot_external'] if r['endpoint'] == 'ckd_kdigo' and r['model'] == 'NHANES_Shared8_LGBM_ZeroShot')['roc_auc']:.4f}"
    for label, txt in (("MILESTONE_10", m10), ("README", readme)):
        assert hr_val in txt, f"Missing full cardiometabolic aHR '{hr_val}' in {label}"
        assert sh8_auc in txt, f"Missing Basrah Iraq AUC '{sh8_auc}' in {label}"
        assert "1,779" in txt, f"Missing Iraq n=1,779 in {label}"
        assert "UCOD 001" in txt or "Heart" in txt
        assert "NB 95% CI" not in txt, f"Stale NB label in {label}"


def test_fig24_and_fig25_exist() -> None:
    for fn in ["fig24_mortality_and_rolling_audit.png", "fig25_iraq_lmic_external_validation.png"]:
        p = FIG_DIR / fn
        assert p.exists(), f"Missing {p}"
        assert p.stat().st_size > 30_000, f"Too small: {p}"
