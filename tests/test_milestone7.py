"""Milestone 7 & Repo-Wide Independent-Auditor Verification Suite.

Verifies Experiment 16 (CAL-CON-MT), Figure 20, strict RFC 8259 JSON compliance,
zero hardcoded user paths, zero broken relative markdown links, and complete
requirements.txt coverage before handing the repo to an independent auditor (e.g. Claude AI).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from harmonize import TIER1_COMMON_FEATURES  # noqa: E402

RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"


def test_exp16_cal_con_mt_valid_and_race_free_inference() -> None:
    data = json.loads((RESULTS_DIR / "exp16_cal_con_mt.json").read_text(encoding="utf-8"))
    assert data["race_used_at_inference"] is False
    assert data["inference_features"] == TIER1_COMMON_FEATURES

    df = pd.read_csv(RESULTS_DIR / "exp16_cal_con_mt_comparison.csv")
    assert len(df) == 5
    for col in ["roc_auc_kdigo", "pr_auc_kdigo", "ece_kdigo", "roc_auc_stage35", "gc_mcp_avg_set_size"]:
        assert df[col].notna().all()
    sub = df.set_index("variant")
    assert sub.loc["CAL_CON_MT_Full", "roc_auc_kdigo"] > 0.78
    assert sub.loc["CAL_CON_MT_Full", "gc_mcp_worst_age_cov"] >= 0.80


def test_fig20_exists() -> None:
    p = FIG_DIR / "fig20_cal_con_mt_ablation.png"
    assert p.exists(), f"Missing {p}"
    assert p.stat().st_size > 30_000, f"Too small: {p}"


def test_all_results_json_strict_rfc8259() -> None:
    """Reject non-standard NaN / Infinity tokens inside tracked JSON files."""
    def forbid_constant(c: str) -> None:
        raise ValueError(f"Non-RFC8259 JSON token found: {c}")

    json_files = sorted(RESULTS_DIR.glob("*.json"))
    assert len(json_files) >= 15
    for jp in json_files:
        json.loads(jp.read_text(encoding="utf-8"), parse_constant=forbid_constant)


def test_no_hardcoded_user_paths_in_tracked_code_or_docs() -> None:
    needle_bs = "C:" + "\\" + "Users"
    needle_fs = "C:" + "/" + "Users"
    hits = []
    for folder in ["src", "web", "tests", "docs", "notebooks"]:
        for p in sorted((ROOT / folder).glob("*")):
            if p.is_file() and p.suffix in {".py", ".js", ".css", ".html", ".md", ".ipynb"}:
                txt = p.read_text(encoding="utf-8", errors="ignore")
                if needle_bs in txt or needle_fs in txt:
                    hits.append(str(p.relative_to(ROOT)))
    assert hits == [], f"Hardcoded user paths found: {hits}"


def test_all_markdown_relative_links_resolve() -> None:
    broken = []
    md_files = list((ROOT / "docs").glob("*.md")) + [ROOT / "README.md"]
    for mf in md_files:
        txt = mf.read_text(encoding="utf-8")
        for m in re.finditer(r"!?\[[^\]]*\]\(([^)]+)\)", txt):
            href = m.group(1).strip()
            if href.startswith(("http://", "https://", "#")):
                continue
            target = (mf.parent / href).resolve()
            if not target.exists():
                broken.append((str(mf.relative_to(ROOT)), href))
    assert broken == [], f"Broken relative markdown links: {broken}"


def test_requirements_txt_complete() -> None:
    req_txt = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    for pkg in [
        "imbalanced-learn", "lightgbm", "xgboost", "scikit-learn", "scipy",
        "pandas", "numpy", "matplotlib", "seaborn", "shap", "torch",
        "joblib", "openpyxl", "requests", "pytest",
    ]:
        assert pkg in req_txt, f"Missing dependency in requirements.txt: {pkg}"


def test_key_prose_numbers_match_results_tables() -> None:
    """Row-level checks ensuring headline prose matches results CSV/JSON tables."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    m6 = (ROOT / "docs" / "MILESTONE_6_FINAL_CONTRIBUTIONS.md").read_text(encoding="utf-8")
    m5 = (ROOT / "docs" / "LITERATURE_COMPARISON_AND_MILESTONE_5.md").read_text(encoding="utf-8")

    # 1. Exact exp14 max_envelope_gc_mcp referral rates (no stale 77.7% / 78.5%)
    df14 = pd.read_csv(RESULTS_DIR / "exp14_intersectional_conformal.csv")
    lgb_ref = float(df14[(df14["model"] == "lgbm") & (df14["method"] == "max_envelope_gc_mcp")]["pct_refer_01"].iloc[0])
    xgb_ref = float(df14[(df14["model"] == "xgb") & (df14["method"] == "max_envelope_gc_mcp")]["pct_refer_01"].iloc[0])
    assert f"{lgb_ref:.1f}%" in readme and f"{xgb_ref:.1f}%" in readme
    assert f"{lgb_ref:.1f}%" in m6 and f"{xgb_ref:.1f}%" in m6
    for txt in (readme, m6):
        assert "77.7%` refer" not in txt
        assert "78.5% refer" not in txt
        assert "77.7% refer" not in txt

    # 2. M6 §2.3 ablation table matches results/exp15_pipeline_ablation.csv
    df_ab = pd.read_csv(RESULTS_DIR / "exp15_pipeline_ablation.csv")
    ro_row = df_ab[df_ab["component_removed"].str.contains("RO\\+TL", regex=True)].iloc[0]
    env_row = df_ab[df_ab["component_removed"].str.contains("Max-Envelope", regex=True)].iloc[0]
    assert str(ro_row["with_component"]) in m6
    assert str(env_row["without_component"]) in m6
    assert "7.7× worse ECE" in m6
    assert f"{lgb_ref:.1f}%" in str(env_row["with_component"])

    # 3. Zero Bang_SCORED_2007 model keys in exp8 results outputs
    for fn in ["exp8_baselines_comparison.csv", "exp8_survey_weighted.csv", "exp8_clinical_baselines.json"]:
        assert "Bang_SCORED_2007" not in (RESULTS_DIR / fn).read_text(encoding="utf-8"), f"Stale key in {fn}"

    # 4. Zero "Coverage Guarantee" titles in figure scripts
    for fp in sorted((ROOT / "src").glob("make_figures*.py")):
        assert "Coverage Guarantee" not in fp.read_text(encoding="utf-8"), f"Stale title in {fp.name}"

    # 5. Cross-fitted exp13 Tawam conformal numbers match README & M5 doc
    df13 = pd.read_csv(RESULTS_DIR / "exp13_tawam_weighted_cp.csv").set_index("method")
    e13 = json.loads((RESULTS_DIR / "exp13_shift_conformal_readiness.json").read_text(encoding="utf-8"))
    assert e13.get("domain_weights_cross_fitted") is True
    for key in ["unweighted_us_mondrian_cp", "weighted_us_mondrian_cp"]:
        cov1 = f"{df13.loc[key, 'class1_ckd_coverage']:.4f}"
        marg = f"{df13.loc[key, 'marginal_coverage']:.4f}"
        assert cov1 in readme and marg in readme
        assert cov1 in m5 and marg in m5
    assert f"{e13['tawam_importance_weight_ess']:,.1f}" in readme
    assert f"{e13['tawam_importance_weight_ess']:,.1f}" in m5
