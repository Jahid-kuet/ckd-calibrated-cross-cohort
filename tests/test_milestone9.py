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

    # At matched SCORED>=4 budget, Tier 1B must miss fewer CKD cases per 1,000 US adults
    df_mt = pd.read_csv(RESULTS_DIR / "exp18_test_budget_matched.csv")
    sc_b = df_mt[df_mt["budget_label"] == "Budget_SCORED_ge_4"].set_index("policy")
    assert sc_b.loc["Tier_1B_Common10_LGBM", "ckd_missed_per_1000"] < sc_b.loc["Mod_Partial_SCORED_ge_4", "ckd_missed_per_1000"]

    # Matched-sensitivity tests saved strictly finite and positive for Tier 1B vs SCORED
    df_sv = pd.read_csv(RESULTS_DIR / "exp18_tests_saved_matched_sens.csv")
    row_t1b_sc = df_sv[(df_sv["matched_to_reference"] == "Mod_Partial_SCORED_ge_4") & (df_sv["model"] == "Tier_1B_Common10_LGBM")].iloc[0]
    assert math.isfinite(row_t1b_sc["tests_saved_per_1000"])
    assert row_t1b_sc["tests_saved_per_1000"] > 0.0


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
