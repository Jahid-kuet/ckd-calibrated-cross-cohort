"""Automated integrity, formula, leakage, and manifest verification tests.

Run: pytest tests/test_data_integrity.py -v
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from harmonize import (  # noqa: E402
    EXCLUDED_LEAKAGE_FEATURES,
    TIER1_COMMON_FEATURES,
    TIER1_NHANES_EXTRA,
    ckd_epi_2021_egfr,
)

RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def test_ckd_epi_2021_reference_values() -> None:
    """Verify race-free CKD-EPI 2021 against hand-calculated reference points."""
    # Case 1: 60yo Female, SCr = 0.7 mg/dL (exact kappa)
    # 142 * 1 * 1 * 0.9938^60 * 1.012
    expected_f = 142.0 * (0.9938 ** 60) * 1.012
    got_f = float(ckd_epi_2021_egfr(np.array([0.7]), np.array([60.0]), np.array([1]))[0])
    assert abs(got_f - expected_f) < 0.05, f"Female ref mismatch: {got_f} vs {expected_f}"

    # Case 2: 60yo Male, SCr = 0.9 mg/dL (exact kappa)
    # 142 * 1 * 1 * 0.9938^60 * 1.0
    expected_m = 142.0 * (0.9938 ** 60)
    got_m = float(ckd_epi_2021_egfr(np.array([0.9]), np.array([60.0]), np.array([0]))[0])
    assert abs(got_m - expected_m) < 0.05, f"Male ref mismatch: {got_m} vs {expected_m}"

    # Case 3: High creatinine drops eGFR well below 60 (stage 3-5)
    got_low = float(ckd_epi_2021_egfr(np.array([2.5]), np.array([65.0]), np.array([0]))[0])
    assert got_low < 35.0, f"Expected severe CKD eGFR < 35, got {got_low}"


def test_no_leakage_features_in_tier1() -> None:
    tier1_all = set(TIER1_COMMON_FEATURES + TIER1_NHANES_EXTRA)
    excluded = set(EXCLUDED_LEAKAGE_FEATURES)
    assert tier1_all.isdisjoint(excluded), f"Leakage overlap: {tier1_all & excluded}"


@pytest.mark.skipif(
    not (PROC_DIR / "nhanes_2017_2018.csv").exists() or not (PROC_DIR / "nhanes_2021_2023.csv").exists(),
    reason="Gitignored data/processed/ not present in fresh clone; run src/download_data.py && src/harmonize.py.",
)
def test_zero_seqn_overlap_between_nhanes_cycles() -> None:
    j = pd.read_csv(PROC_DIR / "nhanes_2017_2018.csv")
    l = pd.read_csv(PROC_DIR / "nhanes_2021_2023.csv")
    overlap = set(j["patient_id"]).intersection(set(l["patient_id"]))
    assert len(overlap) == 0, f"Found {len(overlap)} overlapping SEQNs!"


@pytest.mark.skipif(
    not all((PROC_DIR / f).exists() for f in ["nhanes_2017_2018.csv", "nhanes_2021_2023.csv", "tawam_uae.csv", "uci857_enam_audit.csv"]),
    reason="Gitignored data/processed/ not present in fresh clone; run src/download_data.py && src/harmonize.py.",
)
def test_processed_cohorts_schema_and_targets() -> None:
    j = pd.read_csv(PROC_DIR / "nhanes_2017_2018.csv")
    l = pd.read_csv(PROC_DIR / "nhanes_2021_2023.csv")
    tw = pd.read_csv(PROC_DIR / "tawam_uae.csv")
    uci = pd.read_csv(PROC_DIR / "uci857_enam_audit.csv")

    assert len(j) > 4000
    assert len(l) > 4000
    assert len(tw) == 491
    assert len(uci) == 200

    for df, col in [(j, "ckd_kdigo"), (l, "ckd_kdigo"), (tw, "event_ckd35")]:
        assert set(df[col].unique()).issubset({0, 1})
        for f in TIER1_COMMON_FEATURES:
            assert f in df.columns, f"Missing {f} in {df['cohort'].iloc[0]}"


@pytest.mark.skipif(
    not RAW_DIR.exists(),
    reason="Gitignored data/raw/ not present in fresh clone; run src/download_data.py.",
)
def test_raw_manifest_sha256_integrity() -> None:
    manifest = json.loads((RESULTS_DIR / "data_manifest.json").read_text(encoding="utf-8"))
    for key in ["nhanes_2017_2018", "nhanes_2021_2023"]:
        for entry in manifest["cohorts"][key]:
            assert entry["status"] in ("OK", "CACHED_OK"), f"Bad status: {entry}"
            fpath = RAW_DIR / key / entry["file"]
            assert fpath.exists()
            assert _sha256_file(fpath) == entry["sha256"], f"SHA-256 mismatch for {fpath}"

    tw = manifest["cohorts"]["tawam_uae"]
    assert tw["status"] in ("OK", "CACHED_OK")
    assert _sha256_file(RAW_DIR / "tawam_uae" / tw["file"]) == tw["sha256"]

    uci = manifest["cohorts"]["uci857_enam"]
    assert uci["status"] in ("OK", "CACHED_OK")
    assert _sha256_file(RAW_DIR / "uci857_enam" / uci["file"]) == uci["sha256"]


def test_gap_audit_outputs_valid_and_uncapped() -> None:
    data = json.loads((RESULTS_DIR / "gap_audit_results.json").read_text(encoding="utf-8"))
    assert "audit_1_uci857_and_majority_trap" in data
    assert "audit_2_circular_leakage" in data
    assert "audit_3_calibration_destruction" in data
    assert "audit_4_distribution_shift" in data

    # Circular feature (with creatinine) MUST strictly exceed Tier-1 non-circular ROC-AUC
    auc_circ = data["audit_2_circular_leakage"]["circular_with_creatinine"]["roc_auc"]
    auc_t1 = data["audit_2_circular_leakage"]["non_circular_tier1_common_10"]["roc_auc"]
    assert math.isfinite(auc_circ) and math.isfinite(auc_t1)
    assert auc_circ > auc_t1 + 0.05, f"Expected circular leakage boost: {auc_circ} vs {auc_t1}"

    # Verify SMOTE & RO+TL strictly degrade Brier/ECE vs raw on NHANES temporal test (for logreg & xgb)
    nh3 = data["audit_3_calibration_destruction"]["nhanes_temporal_j_to_l"]
    for m in ["logreg", "xgb"]:
        assert nh3[f"{m}__smote"]["ece_10q"] > nh3[f"{m}__raw"]["ece_10q"]
        assert nh3[f"{m}__ro_tl"]["ece_10q"] > nh3[f"{m}__raw"]["ece_10q"]
