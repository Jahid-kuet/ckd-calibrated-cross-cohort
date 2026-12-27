"""Automated audit & invariant tests for Milestone 6.

Run: pytest tests/test_milestone6.py -v
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"


def test_exp14_intersectional_conformal_and_recourse() -> None:
    df_ic = pd.read_csv(RESULTS_DIR / "exp14_intersectional_conformal.csv")
    df_cf = pd.read_csv(RESULTS_DIR / "exp14_counterfactual_recourse.csv")
    assert len(df_ic) == 10  # 2 models x 5 methods
    assert len(df_cf) == 5

    for m in ["lgbm", "xgb"]:
        sub = df_ic[df_ic["model"] == m].set_index("method")
        env = sub.loc["max_envelope_gc_mcp"]
        cm = sub.loc["class_mondrian_cp"]
        ac = sub.loc["age_class_gc_mcp"]
        assert env["worst_age_ckd_cov"] >= 0.85
        assert env["worst_race_ckd_cov"] >= 0.85
        assert env["worst_age_ckd_cov"] > cm["worst_age_ckd_cov"]
        assert env["worst_race_ckd_cov"] >= ac["worst_race_ckd_cov"]

    comb = df_cf.set_index("intervention").loc["combined_cardiorenal_control"]
    assert comb["mean_delta_p"] < 0.0
    assert comb["pct_reclassified_below_bayes5"] > 10.0


def test_exp15_health_econ_murphy_brier_and_ablation() -> None:
    df_he = pd.read_csv(RESULTS_DIR / "exp15_health_economics.csv")
    df_br = pd.read_csv(RESULTS_DIR / "exp15_brier_decomposition.csv")
    df_ab = pd.read_csv(RESULTS_DIR / "exp15_pipeline_ablation.csv")
    assert len(df_ab) == 8

    # Health economics: Zero-Lab Bayes 5:1 strictly beats Universal & KDIGO on $/new case in both settings
    for setting in ["LMIC_Bangladesh_USD", "US_CMS_Medicare_USD"]:
        sub = df_he[df_he["setting"] == setting].set_index("policy")
        assert sub.loc["Tier0_ZeroLab_Bayes5", "cost_per_new_case_usd"] < sub.loc["Universal_Lab_Testing", "cost_per_new_case_usd"]
        assert sub.loc["Tier0_ZeroLab_Bayes5", "cost_per_new_case_usd"] < sub.loc["KDIGO_Guideline_Rule", "cost_per_new_case_usd"]

    # Verify survey weighting basis & null US savings for LMIC
    data15 = json.loads((RESULTS_DIR / "exp15_economics_brier_ablation.json").read_text(encoding="utf-8"))
    for row in data15["health_economics_per_10k"]:
        if row["setting"] == "US_CMS_Medicare_USD":
            assert row["weighting_basis"] == "cdc_wtmec2yr_weighted"
            assert row["us_national_savings_billions"] is not None
        elif row["setting"] == "LMIC_Bangladesh_USD":
            assert row["weighting_basis"] == "unweighted_nhanes_sample"
            assert row["us_national_savings_billions"] is None

    # Binned 10-bin Murphy Brier decomposition identity check
    for _, r in df_br.iterrows():
        assert abs(r["decomp_gap"]) < 0.005, f"Large Murphy gap: {r.to_dict()}"

    br_idx = df_br.set_index("model")
    assert br_idx.loc["xgb__ro_tl", "reliability"] > 10.0 * br_idx.loc["lgbm__raw_platt", "reliability"]


def test_m6_figures_exist() -> None:
    for fn in [
        "fig18_intersectional_conformal_and_recourse.png",
        "fig19_health_economics_and_brier_decomp.png",
    ]:
        p = FIG_DIR / fn
        assert p.exists(), f"Missing {p}"
        assert p.stat().st_size > 30_000, f"Too small: {p}"
