"""Automated audit & unit tests for Milestone 9 (exp18).

Zero raw-data dependency so fresh clones pass all Milestone 9 tests with 0 skips.
Run: pytest tests/test_milestone9.py -v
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

from exp18_survey_weighted_conformal_and_test_budget import weighted_exact_conformal_quantile  # noqa: E402

RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
M9_DOC = ROOT / "docs" / "MILESTONE_9_SURVEY_CONFORMAL_AND_TEST_BUDGET.md"


def test_weighted_exact_conformal_quantile_properties() -> None:
    # Uniform weights reduce to exact unweighted k = ceil((n+1)*(1-alpha)) -> 91.0 at n=100
    scores = np.arange(1.0, 101.0)
    w_unif = np.ones(100)
    assert weighted_exact_conformal_quantile(scores, w_unif, 0.10) == 91.0

    # Putting heavy weight on upper tail shifts quantile upward monotonically
    w_heavy = np.where(scores > 80.0, 5.0, 1.0)
    assert weighted_exact_conformal_quantile(scores, w_heavy, 0.10) >= 91.0


def test_exp18_outputs_and_race_free_invariants() -> None:
    data = json.loads((RESULTS_DIR / "exp18_survey_conformal_and_test_budget.json").read_text(encoding="utf-8"))
    assert data["race_at_inference"] is False
    assert data["threshold_selection_split"] == "dev_calibration_2013_2018_only_zero_test_leakage"
    for fname in [
        "exp18_survey_conformal_comparison.csv",
        "exp18_survey_conformal_10splits.csv",
        "exp18_test_budget_matched.csv",
        "exp18_tests_saved_matched_sens.csv",
        "exp18_test_budget_frontier.csv",
    ]:
        assert (RESULTS_DIR / fname).exists(), f"Missing {fname}"

    df_sd = pd.read_csv(RESULTS_DIR / "exp18_survey_conformal_comparison.csv")
    assert len(df_sd) == 4
    assert (df_sd["race_at_inference"] == False).all()  # noqa: E712
    for _, r in df_sd.iterrows():
        assert r["w_ckd_cov_ci_lo"] <= r["w_ckd_cov"] <= r["w_ckd_cov_ci_hi"]

    # Check dev-cal-frozen matched-budget columns, finite values, and CI ordering
    df_mt = pd.read_csv(RESULTS_DIR / "exp18_test_budget_matched.csv")
    for col in ["cal_target_tests_per_1000", "budget_drift_vs_cal_per_1000", "delta_tests_per_1000"]:
        assert col in df_mt.columns, f"Missing column {col}"
        assert np.isfinite(df_mt[col]).all()
    for _, r in df_mt.iterrows():
        assert r["tests_per_1000_ci_lo"] <= r["tests_per_1000"] <= r["tests_per_1000_ci_hi"]
        assert r["ckd_missed_per_1000_ci_lo"] <= r["ckd_missed_per_1000"] <= r["ckd_missed_per_1000_ci_hi"]
    sc_b = df_mt[df_mt["budget_label"] == "Budget_SCORED_ge_4"].set_index("policy")
    assert sc_b.loc["Tier_1B_Common10_LGBM", "ckd_missed_per_1000"] < sc_b.loc["Mod_Partial_SCORED_ge_4", "ckd_missed_per_1000"]

    # Check dev-cal-frozen matched-sensitivity columns & honest temporal drift audit
    df_sv = pd.read_csv(RESULTS_DIR / "exp18_tests_saved_matched_sens.csv")
    for col in ["cal_target_w_sensitivity", "blind_ref_w_sensitivity", "blind_model_w_sensitivity", "delta_blind_w_sensitivity"]:
        assert col in df_sv.columns, f"Missing column {col}"
        assert np.isfinite(df_sv[col]).all()
    for _, r in df_sv.iterrows():
        assert r["tests_saved_ci_lo"] <= r["tests_saved_per_1000"] <= r["tests_saved_ci_hi"]
        assert r["blind_model_w_sensitivity_ci_lo"] <= r["blind_model_w_sensitivity"] <= r["blind_model_w_sensitivity_ci_hi"]
    row_t1b_sc = df_sv[(df_sv["matched_to_reference"] == "Mod_Partial_SCORED_ge_4") & (df_sv["model"] == "Tier_1B_Common10_LGBM")].iloc[0]
    assert row_t1b_sc["tests_saved_per_1000"] > 0.0
    row_t1b_kd = df_sv[(df_sv["matched_to_reference"] == "KDIGO_Guideline_Rule") & (df_sv["model"] == "Tier_1B_Common10_LGBM")].iloc[0]
    assert math.isfinite(row_t1b_kd["tests_saved_per_1000"])
    assert row_t1b_kd["delta_blind_w_sensitivity"] > 0.0


def test_exp18_zero_oracle_threshold_leakage_source_guard() -> None:
    """Static source guard ensuring Part B thresholds never use blind-test data
    and Part C local recalibration uses strictly disjoint `loc_idx` only."""
    src_lines = (ROOT / "src" / "exp18_survey_weighted_conformal_and_test_budget.py").read_text(encoding="utf-8").splitlines()
    in_local_fn = False
    found_disjoint_assert = False
    for ln_no, raw in enumerate(src_lines, start=1):
        line = raw.strip()
        if line.startswith("def run_local_recalibration_experiment("):
            in_local_fn = True
            continue
        if in_local_fn and line.startswith("def main("):
            in_local_fn = False
            continue
        if not line or line.startswith("#") or line.startswith("def "):
            continue
        if in_local_fn:
            if "assert set(loc_idx).isdisjoint(set(ev_idx))" in line:
                found_disjoint_assert = True
            if "weighted_sens_threshold(" in line:
                assert "y_loc" in line and "w_loc" in line and "p_loc" in line, f"L{ln_no}: Part C must use *_loc only: {line}"
                for forbidden in ("ev_idx", "y_ev", "w_ev", "p_ev"):
                    assert forbidden not in line, f"L{ln_no}: holdout leakage '{forbidden}' in {line}"
            continue
        # Part B (dev-cal only; zero blind-test leakage)
        if "weighted_topk_threshold(" in line:
            assert "w_cal" in line, f"L{ln_no}: weighted_topk_threshold must use w_cal: {line}"
            for forbidden in ("w_ps", "p_te_", "p_sc_l"):
                assert forbidden not in line, f"L{ln_no}: test leakage '{forbidden}' in {line}"
        if "weighted_sens_threshold(" in line:
            assert "y_cal" in line and "w_cal" in line, f"L{ln_no}: weighted_sens_threshold must use y_cal & w_cal: {line}"
            for forbidden in ("y_l", "w_ps"):
                assert forbidden not in line, f"L{ln_no}: test leakage '{forbidden}' in {line}"
        if "tune_alpha_for_cal_budget(" in line:
            assert ("sc_budget_cal" in line) or ("kd_budget_cal" in line), f"L{ln_no}: tune_alpha_for_cal_budget must use *_budget_cal: {line}"
    assert found_disjoint_assert, "Missing disjointness assertion in Part C local recalibration"


def test_exp18_10split_and_local_recalibration_outputs() -> None:
    df_b10 = pd.read_csv(RESULTS_DIR / "exp18_test_budget_10splits.csv")
    assert len(df_b10) == 6
    assert (df_b10["n_splits"] == 10).all()
    assert np.isfinite(df_b10["ckd_missed_per_1000_mean"]).all()

    df_s10 = pd.read_csv(RESULTS_DIR / "exp18_tests_saved_10splits.csv")
    assert len(df_s10) == 4
    assert (df_s10["n_splits"] == 10).all()
    for _, r in df_s10.iterrows():
        assert r["tests_saved_per_1000_min"] <= r["tests_saved_per_1000_mean"] <= r["tests_saved_per_1000_max"]

    df_loc = pd.read_csv(RESULTS_DIR / "exp18_local_recalibration.csv")
    assert len(df_loc) == 16  # 2 refs x 2 models x 4 n_local values (0, 100, 200, 500)
    sub_nz = df_loc[df_loc["n_local"] > 0]
    assert (sub_nz["n_splits"] == 20).all()
    for _, r in df_loc.iterrows():
        assert r["tests_saved_per_1000_p05"] <= r["tests_saved_per_1000_mean"] <= r["tests_saved_per_1000_p95"]
        assert r["delta_w_sensitivity_p05"] <= r["delta_w_sensitivity_mean"] <= r["delta_w_sensitivity_p95"]


def test_m2_and_m9_prose_audit_clean() -> None:
    m2 = (ROOT / "docs" / "MILESTONE_2_METHODOLOGY_AND_RESULTS.md").read_text(encoding="utf-8")
    assert "p_holm = 0.00000" not in m2
    assert "beats" not in m2.lower()

    s18 = (ROOT / "src" / "exp18_survey_weighted_conformal_and_test_budget.py").read_text(encoding="utf-8")
    assert "nadeau_bengio" not in s18.lower()
    assert "temporal drift" not in s18.lower()

    m9 = M9_DOC.read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    data = json.loads((RESULTS_DIR / "exp18_survey_conformal_and_test_budget.json").read_text(encoding="utf-8"))
    kd_t1b_500 = next(
        r for r in data["local_recalibration"]
        if r["matched_to_reference"] == "KDIGO_Guideline_Rule" and r["model"] == "Tier_1B_Common10_LGBM" and r["n_local"] == 500
    )
    sv500 = f"{kd_t1b_500['tests_saved_per_1000_mean']:+.1f}"
    for label, txt in (("MILESTONE_9", m9), ("README", readme)):
        assert "heuristic" in txt.lower(), f"Missing 'heuristic' framing in {label}"
        assert "Wieczorek" in txt, f"Missing Wieczorek citation in {label}"
        assert "2606.10563" in txt, f"Missing arXiv:2606.10563 citation in {label}"
        assert "cross-cycle shift" in txt.lower(), f"Missing 'cross-cycle shift' wording in {label}"
        assert "negative savings" not in txt.lower(), f"Stale 'negative savings' in {label}"
        assert "negative realized savings" not in txt.lower(), f"Stale 'negative realized savings' in {label}"
        assert "NB 95% CI" not in txt, f"Stale 'NB 95% CI' label in {label}"
        assert sv500 in txt, f"Missing exact Part C n_local=500 value '{sv500}' in {label}"
        for num in ("65.1", "62.3", "-50.5" if label == "MILESTONE_9" else "−50.5", "33.2", "0.9373"):
            assert num in txt, f"Missing exact JSON number '{num}' in {label}"
    assert "exceeds 90% on all 5 groups" not in readme


def test_m9_doc_matches_json_exactly() -> None:
    assert M9_DOC.exists()
    txt = M9_DOC.read_text(encoding="utf-8")
    data = json.loads((RESULTS_DIR / "exp18_survey_conformal_and_test_budget.json").read_text(encoding="utf-8"))
    for r in data["survey_conformal_comparison"]:
        assert r["method"] in txt
        assert f"{r['w_ckd_cov']:.4f}" in txt
    for r in data["tests_saved_matched_sens"]:
        assert f"{r['tests_saved_per_1000']:.1f}" in txt


def test_fig22_exists() -> None:
    p = FIG_DIR / "fig22_survey_conformal_and_test_budget.png"
    assert p.exists(), f"Missing {p}"
    assert p.stat().st_size > 30_000, f"Too small: {p}"


def test_fig23_exists() -> None:
    p = FIG_DIR / "fig23_threshold_stability_and_local_recal.png"
    assert p.exists(), f"Missing {p}"
    assert p.stat().st_size > 30_000, f"Too small: {p}"
