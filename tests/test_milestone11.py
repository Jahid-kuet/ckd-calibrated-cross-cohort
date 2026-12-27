"""Automated unit & audit tests for Milestone 11 (final pre-freeze hardening):
  - Survey-weighted PenalizedCoxPH exactness (equal weights == unweighted, unequal shifts)
  - FineGraySubdistCox synthetic competing-risk sign recovery (sHR > 1 primary, sHR < 1 competing)
  - Fast rank-histogram harrell_c_index == naive pairwise loop on tied synthetic data
  - age_stratified_harrell_c_index exactness
  - exp19 competing-risk & B=2,000 incremental-beyond-age outputs
  - exp21 3-setting DCA outputs (unstratified non-zero Basrah Treat_All CI, fair local comparators,
    exact 5-decimal README/M11 sync), CV+ 1-2alpha disclosure, no unweighted log-rank box in fig24

Zero raw-data dependency so fresh clones pass all Milestone 11 tests with 0 skips.
Run: pytest tests/test_milestone11.py -v
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from survival_utils import (  # noqa: E402
    FineGraySubdistCox,
    PenalizedCoxPH,
    age_stratified_harrell_c_index,
    harrell_c_index,
    kaplan_meier,
)

RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
M10_DOC = ROOT / "docs" / "MILESTONE_10_MORTALITY_ROLLING_AND_LMIC_EXTERNAL.md"
M11_DOC = ROOT / "docs" / "MILESTONE_11_DCA_COMPETING_RISK_AND_CVPLUS.md"


def test_weighted_cox_and_km_unit() -> None:
    rng = np.random.default_rng(123)
    n = 300
    x = rng.normal(size=(n, 2))
    rate = np.exp(0.8 * x[:, 0] - 0.5 * x[:, 1])
    t = rng.exponential(1.0 / rate)
    e = (t < 2.0).astype(int)
    t = np.minimum(t, 2.0)

    # Equal weights must reproduce unweighted Cox and KM identically
    m_u = PenalizedCoxPH(l2=0.1).fit(x, t, e)
    m_eq = PenalizedCoxPH(l2=0.1).fit(x, t, e, sample_weight=np.full(n, 7.5))
    assert np.allclose(m_u.coef_, m_eq.coef_, atol=1e-6)
    assert np.allclose(m_u.base_cumhaz_, m_eq.base_cumhaz_, atol=1e-6)

    ut1, sv1 = kaplan_meier(t, e)
    ut2, sv2 = kaplan_meier(t, e, sample_weight=np.full(n, 3.2))
    assert np.allclose(ut1, ut2) and np.allclose(sv1, sv2, atol=1e-9)

    # Positive unequal weights stressing early events shift estimates cleanly
    w_neq = np.where(x[:, 0] > 0, 5.0, 1.0)
    m_w = PenalizedCoxPH(l2=0.1).fit(x, t, e, sample_weight=w_neq)
    assert m_w.coef_[0] > 0.0 and not np.allclose(m_w.coef_, m_u.coef_, atol=1e-3)


def test_fast_harrell_c_index_matches_naive_on_ties() -> None:
    rng = np.random.default_rng(99)
    n = 250
    t = rng.integers(1, 20, size=n).astype(float)
    e = rng.integers(0, 2, size=n)
    r = rng.integers(0, 10, size=n).astype(float)  # heavy ties in both time & risk
    c_fast = harrell_c_index(t, e, r)

    conc = perm = 0.0
    for i in np.where(e == 1)[0]:
        lat = t > t[i]
        rj = r[lat]
        perm += float(len(rj))
        conc += float(np.sum(r[i] > rj)) + 0.5 * float(np.sum(r[i] == rj))
    assert abs(c_fast - (conc / perm)) < 1e-12


def test_fine_gray_competing_risk_sign_recovery() -> None:
    rng = np.random.default_rng(7)
    n = 500
    x = rng.normal(size=(n, 2))
    # x[:, 0] increases PRIMARY event (status=1) hazard; x[:, 1] increases COMPETING event (status=2) hazard
    t1 = rng.exponential(1.0 / np.exp(0.7 * x[:, 0]))
    t2 = rng.exponential(1.0 / np.exp(0.9 * x[:, 1]))
    tc = rng.uniform(1.0, 4.0, size=n)
    t = np.minimum.reduce([t1, t2, tc])
    status = np.where((t == t1) & (t1 <= tc), 1, np.where((t == t2) & (t2 <= tc), 2, 0))

    fg = FineGraySubdistCox(l2=1e-3).fit(x, t, status)
    assert fg.coef_[0] > 0.3, f"Expected primary sHR coef > 0.3, got {fg.coef_[0]:.3f}"
    assert fg.coef_[1] < -0.1, f"Expected competing sHR coef < -0.1, got {fg.coef_[1]:.3f}"


def test_age_stratified_c_index_exact() -> None:
    # Stratum 0: perfect concordance (1/1); Stratum 1: reversed (0/1) -> pooled 0.5
    t = np.array([1.0, 2.0, 1.0, 2.0])
    e = np.array([1, 0, 1, 0])
    r = np.array([10.0, 1.0, 1.0, 10.0])
    s = np.array([0, 0, 1, 1])
    assert abs(age_stratified_harrell_c_index(t, e, r, s) - 0.5) < 1e-12


def test_exp21_dca_and_fig26_and_sync() -> None:
    for fn in [
        "exp21_dca_nhanes_l_ckd.csv",
        "exp21_dca_nhanes_mortality_5yr.csv",
        "exp21_dca_iraq_basrah.csv",
        "exp21_dca_summary.json",
    ]:
        assert (RESULTS_DIR / fn).exists(), f"Missing {fn}"

    e19 = json.loads((RESULTS_DIR / "exp19_mortality_and_rolling_audit.json").read_text(encoding="utf-8"))
    assert e19["n_boot_incremental"] == 2000

    e21 = json.loads((RESULTS_DIR / "exp21_dca_summary.json").read_text(encoding="utf-8"))
    b5 = e21["nhanes_l_ckd"]["bayes_5to1"]
    assert b5["Tier_1B_Common10_LGBM"]["net_benefit"] > b5["Treat_All"]["net_benefit"]
    assert b5["Tier_1B_Common10_LGBM"]["net_benefit"] > b5["Age_Only_Cal"]["net_benefit"]
    assert b5["Tier_1B_Common10_LGBM"]["net_benefit"] > b5["Mod_Partial_SCORED_Cal"]["net_benefit"]
    assert "tests_avoided_per_100_vs_age" in b5["Tier_1B_Common10_LGBM"]
    assert "tests_avoided_per_100_vs_scored" in b5["Tier_1B_Common10_LGBM"]

    iq50 = e21["iraq_basrah"]["pt_0_50"]
    # Unstratified bootstrap MUST yield non-zero CI width on Treat_All!
    assert iq50["Treat_All"]["ci_hi"] > iq50["Treat_All"]["ci_lo"]
    assert e21["iraq_basrah"]["bootstrap_type"] == "unstratified_patient_level"
    assert iq50["NHANES_Shared8_Platt_CV_OOF"]["net_benefit"] > iq50["NHANES_Shared8_ZeroShot"]["net_benefit"]

    df_iq = pd.read_csv(RESULTS_DIR / "exp21_dca_iraq_basrah.csv")
    assert {"Age_Only_Iraq_CV_OOF", "Mod_Partial_SCORED_Iraq_CV_OOF"}.issubset(set(df_iq["model"]))

    df_cr = pd.read_csv(RESULTS_DIR / "exp19_competing_risk_cox_fg.csv")
    assert {"Cox_SurveyWeighted", "Cox_Unweighted_Sens", "FineGray_sHR_Wtd"}.issubset(set(df_cr["estimator"]))
    df_inc = pd.read_csv(RESULTS_DIR / "exp19_mortality_incremental_beyond_age.csv")
    assert {"Age_Stratified_CIndex", "Incremental_Cox_Beyond_Age_OOF"}.issubset(set(df_inc["analysis"]))

    fig26 = FIG_DIR / "fig26_decision_curve_and_competing_risk.png"
    assert fig26.exists() and fig26.stat().st_size > 30_000

    # Zero unweighted log-rank callout left in fig24 source
    s_m10 = (ROOT / "src" / "make_figures_m10.py").read_text(encoding="utf-8")
    assert "Log-rank" not in s_m10

    assert M11_DOC.exists() and M10_DOC.exists()
    m10 = M10_DOC.read_text(encoding="utf-8")
    m11 = M11_DOC.read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    t1b_nb = f"{b5['Tier_1B_Common10_LGBM']['net_benefit']:.5f}"
    assert t1b_nb in m11 and t1b_nb in readme, f"Exact 5-decimal {t1b_nb} missing in doc/README"
    assert ("1 − 2α" in m10 or "1-2α" in m10) and ("1 − 2α" in readme or "1-2α" in readme)
    assert "NB 95% CI" not in m11 and "Coverage Guarantee" not in m11
    assert "exp1_nhanes_l_predictions.csv" in readme
