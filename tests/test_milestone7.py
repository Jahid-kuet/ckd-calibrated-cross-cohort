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
