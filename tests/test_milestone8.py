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
from scipy.stats import t as student_t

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
    assert exact_conformal_quantile(np.arange(1.0, 10.0), 0.10) == 9.0
    assert exact_conformal_quantile(np.array([0.1, 0.2, 0.3, 0.4, 0.5]), 0.05) == 1.0


def test_exp17_json_csvs_and_statistical_guards() -> None:
    data = json.loads((RESULTS_DIR / "exp17_core5_publication_rigor.json").read_text(encoding="utf-8"))
    for fname in [
        "exp17_primary_hypotheses_sap.csv",
        "exp17_multiseed_stability.csv",
        "exp17_conformal_exact_vs_conservative.csv",
        "exp17_conformal_descriptive_18_44.csv",
        "exp17_deployable_default_comparison.csv",
        "exp17_survey_psu_bootstrap.csv",
        "exp17_tawam_50splits_transfer.csv",
        "exp17_tawam_50splits_per_split.csv",
    ]:
        assert (RESULTS_DIR / fname).exists(), f"Missing {fname}"

    # 1. Post hoc 4-hypothesis family: strictly positive p-values (no p=0.00000 floor violation)
    sap = data["primary_hypotheses_sap"]
    assert len(sap) == 4
    sap_map = {r["hypothesis"]: r for r in sap}
    assert sap_map["H1_NaturalPrev_vs_RecalROTL"]["primary_metric"] == "delta_ece_10q", "H1 outcome switching guard failed!"
    for r in sap:
        assert math.isfinite(r["estimate"])
        assert math.isfinite(r["ci_lo"]) and math.isfinite(r["ci_hi"])
        assert r["ci_lo"] <= r["ci_hi"]
        assert 0.0 < r["p_raw"] <= r["p_holm"] <= 1.0, f"Invalid p-value floor in {r}"

    # Also verify README does not reintroduce stale Tawam superiority or p_holm = 0.00000 claims
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "significantly outperforming" not in readme
    assert "p_holm = 0.00000" not in readme

    # 2. Verify Nadeau-Bengio corrected resampled t-test directly from saved 50 per-split CSV
    df_ps50 = pd.read_csv(RESULTS_DIR / "exp17_tawam_50splits_per_split.csv")
    assert len(df_ps50) == 50
    diffs = df_ps50["diff_stack_minus_rotl_roc_auc"].to_numpy(dtype=float)
    n_tr = int(df_ps50["n_train"].iloc[0])
    n_te = int(df_ps50["n_test"].iloc[0])
    se_nb = math.sqrt((1.0 / 50.0 + n_te / n_tr) * float(np.var(diffs, ddof=1)))
    t_nb = float(np.mean(diffs)) / se_nb
    p_nb = float(2.0 * student_t.sf(abs(t_nb), df=49))
    saved_nb = data["tawam_nadeau_bengio"]["roc_auc"]
    assert abs(saved_nb["p_value"] - p_nb) < 1e-4, f"NB p mismatch: {saved_nb['p_value']} vs {p_nb}"

    # 3. Verify Part D conformalized EACH variant independently (distinct set sizes / refer rates)
    df_dep = pd.read_csv(RESULTS_DIR / "exp17_deployable_default_comparison.csv")
    assert len(df_dep) == 4
    assert df_dep["avg_set_size"].nunique() >= 3, "Variants appear to reuse identical conformal sets!"

    # 4. Verify CDC WTPH2YR phlebotomy weight & BIOPRO_L post-stratified adult target (~253.64M)
    meta = data["post_stratification_meta"]
    assert meta["weight_col"] == "wtph2yr"
    assert 250.0 <= meta["post_stratified_millions"] <= 258.0

    # 5. 10-seed stability & 50 Tawam splits
    df_ms = pd.read_csv(RESULTS_DIR / "exp17_multiseed_stability.csv")
    assert (df_ms[df_ms["experiment_model"] == "core1__lgbm_hij_platt"]["n_seeds"] == 10).all()
    assert (df_ms["experiment_model"] == "core1__lgbm_j_only_ro_tl_platt").any()
    df_tw = pd.read_csv(RESULTS_DIR / "exp17_tawam_50splits_transfer.csv")
    assert len(df_tw) == 3 and (df_tw["n_splits"] == 50).all()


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
