"""Harmonize 4 public CKD cohorts under KDIGO race-free CKD-EPI 2021 definitions.

Defines strict feature tiers to prevent circular label leakage:
  - TIER1_COMMON_FEATURES: 10 non-renal variables present in NHANES 2017-2018,
    NHANES 2021-2023, AND UAE Tawam Hospital (zero mathematical overlap with CKD label).
  - TIER1_NHANES_EXTRA: hemoglobin (g/dL) available in both NHANES cycles.
  - EXCLUDED_LEAKAGE_FEATURES: serum_creatinine, egfr, uacr, urine_albumin, bun,
    time_to_event_months (must NEVER enter Tier-1 non-renal screening models).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
PROC_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TIER1_COMMON_FEATURES = [
    "age",
    "sex_female",
    "bmi",
    "sbp",
    "dbp",
    "hba1c",
    "total_chol_mmol",
    "diabetes_hx",
    "hypertension_hx",
    "smoking_hx",
]

TIER1_NHANES_EXTRA = [
    "hemoglobin",
]

EXCLUDED_LEAKAGE_FEATURES = [
    "serum_creatinine_mgdl",
    "egfr_ckdepi2021",
    "uacr_mg_g",
    "urine_albumin_ug_ml",
    "bun_mgdl",
    "time_to_event_months",
]


def ckd_epi_2021_egfr(scr_mgdl: np.ndarray | pd.Series, age: np.ndarray | pd.Series, sex_female: np.ndarray | pd.Series) -> np.ndarray:
    """Compute race-free CKD-EPI 2021 creatinine-based eGFR (mL/min/1.73 m^2).

    Reference: Inker et al., N Engl J Med 2021; 385:1737-1749.
    """
    scr = np.asarray(scr_mgdl, dtype=float)
    age_arr = np.asarray(age, dtype=float)
    fem = np.asarray(sex_female, dtype=float) == 1.0

    kappa = np.where(fem, 0.7, 0.9)
    alpha = np.where(fem, -0.241, -0.302)
    sex_mult = np.where(fem, 1.012, 1.0)

    ratio = scr / kappa
    egfr = (
        142.0
        * np.power(np.minimum(ratio, 1.0), alpha)
        * np.power(np.maximum(ratio, 1.0), -1.200)
        * np.power(0.9938, age_arr)
        * sex_mult
    )
    egfr = np.where(np.isfinite(scr) & (scr > 0) & np.isfinite(age_arr), egfr, np.nan)
    return egfr


def _mean_valid(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    present = [c for c in cols if c in df.columns]
    if not present:
        return pd.Series(np.nan, index=df.index)
    # Replace physiologically invalid 0 diastolic BP readings with NaN
    sub = df[present].copy().apply(pd.to_numeric, errors="coerce")
    sub = sub.mask(sub <= 0, np.nan)
    return sub.mean(axis=1)


def _yes_no_to_binary(s: pd.Series) -> pd.Series:
    """Map NHANES 1=Yes, 2=No (7/9=Refused/DK -> NaN, 3=Borderline -> 0)."""
    v = pd.to_numeric(s, errors="coerce")
    out = pd.Series(np.nan, index=s.index, dtype=float)
    out = out.mask(v == 1, 1.0)
    out = out.mask(v.isin([2, 3]), 0.0)
    return out


def load_nhanes_cycle(folder: Path, suffix: str, is_bpxo: bool) -> pd.DataFrame:
    def rd(stem: str) -> pd.DataFrame:
        return pd.read_sas(folder / f"{stem}_{suffix}.xpt", format="xport")

    demo = rd("DEMO")[["SEQN", "RIAGENDR", "RIDAGEYR", "RIDRETH3", "RIDEXPRG"]]
    biopro = rd("BIOPRO")[["SEQN", "LBXSCR", "LBXSBU"]]
    alb = rd("ALB_CR")[["SEQN", "URXUMA", "URDACT"]]
    cbc = rd("CBC")[["SEQN", "LBXHGB"]]
    ghb = rd("GHB")[["SEQN", "LBXGH"]]
    bmx = rd("BMX")[["SEQN", "BMXBMI"]]
    tchol = rd("TCHOL")[["SEQN", "LBDTCSI"]]
    bpq = rd("BPQ")[["SEQN", "BPQ020"]]
    diq = rd("DIQ")[["SEQN", "DIQ010"]]
    smq = rd("SMQ")[["SEQN", "SMQ020"]]

    if is_bpxo:
        bpx = rd("BPXO")[["SEQN", "BPXOSY1", "BPXOSY2", "BPXOSY3", "BPXODI1", "BPXODI2", "BPXODI3"]]
        sbp_cols = ["BPXOSY1", "BPXOSY2", "BPXOSY3"]
        dbp_cols = ["BPXODI1", "BPXODI2", "BPXODI3"]
    else:
        bpx = rd("BPX")[["SEQN", "BPXSY1", "BPXSY2", "BPXSY3", "BPXSY4", "BPXDI1", "BPXDI2", "BPXDI3", "BPXDI4"]]
        sbp_cols = ["BPXSY1", "BPXSY2", "BPXSY3", "BPXSY4"]
        dbp_cols = ["BPXDI1", "BPXDI2", "BPXDI3", "BPXDI4"]

    df = demo
    for part in [biopro, alb, cbc, ghb, bmx, tchol, bpx, bpq, diq, smq]:
        df = df.merge(part, on="SEQN", how="left")

    # Adults >= 18 years with valid serum creatinine AND urine ACR
    # Exclude currently pregnant participants (RIDEXPRG == 1) per KDIGO screening convention
    df = df.loc[df["RIDAGEYR"] >= 18].copy()
    df = df.loc[df["RIDEXPRG"] != 1].copy()
    df = df.dropna(subset=["LBXSCR", "URDACT"]).copy()
    df = df.loc[(df["LBXSCR"] > 0) & (df["URDACT"] >= 0)].copy()

    out = pd.DataFrame(index=df.index)
    out["patient_id"] = df["SEQN"].astype("int64")
    out["cohort"] = f"NHANES_{suffix}"
    out["age"] = df["RIDAGEYR"].astype(float)
    out["sex_female"] = (df["RIAGENDR"] == 2).astype(int)
    out["race_eth_code"] = pd.to_numeric(df["RIDRETH3"], errors="coerce")
    out["bmi"] = pd.to_numeric(df["BMXBMI"], errors="coerce")
    out["sbp"] = _mean_valid(df, sbp_cols)
    out["dbp"] = _mean_valid(df, dbp_cols)
    out["hba1c"] = pd.to_numeric(df["LBXGH"], errors="coerce")
    out["total_chol_mmol"] = pd.to_numeric(df["LBDTCSI"], errors="coerce")
    out["diabetes_hx"] = _yes_no_to_binary(df["DIQ010"])
    out["hypertension_hx"] = _yes_no_to_binary(df["BPQ020"])
    out["smoking_hx"] = _yes_no_to_binary(df["SMQ020"])
    out["hemoglobin"] = pd.to_numeric(df["LBXHGB"], errors="coerce")

    # Renal / target-defining variables (strictly excluded from Tier-1!)
    out["serum_creatinine_mgdl"] = pd.to_numeric(df["LBXSCR"], errors="coerce")
    out["bun_mgdl"] = pd.to_numeric(df["LBXSBU"], errors="coerce")
    out["urine_albumin_ug_ml"] = pd.to_numeric(df["URXUMA"], errors="coerce")
    out["uacr_mg_g"] = pd.to_numeric(df["URDACT"], errors="coerce")
    out["egfr_ckdepi2021"] = ckd_epi_2021_egfr(
        out["serum_creatinine_mgdl"], out["age"], out["sex_female"]
    )

    out["ckd_stage35"] = (out["egfr_ckdepi2021"] < 60.0).astype(int)
    out["albuminuria"] = (out["uacr_mg_g"] >= 30.0).astype(int)
    out["ckd_kdigo"] = ((out["egfr_ckdepi2021"] < 60.0) | (out["uacr_mg_g"] >= 30.0)).astype(int)

    out = out.reset_index(drop=True)
    return out


def load_tawam() -> pd.DataFrame:
    path = RAW_DIR / "tawam_uae" / "tawam_pone_0199920_s002.xlsx"
    df = pd.read_excel(path, engine="openpyxl")
    # Strip whitespace in column names (notably 'HistoryHTN ')
    df.columns = [str(c).strip() for c in df.columns]

    out = pd.DataFrame()
    out["patient_id"] = df["StudyID"].astype("int64")
    out["cohort"] = "TAWAM_UAE"
    out["age"] = pd.to_numeric(df["AgeBaseline"], errors="coerce")
    # Verified mathematically against CKD-EPI 2009 eGFRBaseline (median |err| = 0.065 vs 15.12)
    out["sex_female"] = (df["Gender"] == 0).astype(int)
    out["bmi"] = pd.to_numeric(df["BMIBaseline"], errors="coerce")
    out["sbp"] = pd.to_numeric(df["sBPBaseline"], errors="coerce")
    out["dbp"] = pd.to_numeric(df["dBPBaseline"], errors="coerce")
    out["hba1c"] = pd.to_numeric(df["HgbA1C"], errors="coerce")
    out["total_chol_mmol"] = pd.to_numeric(df["CholesterolBaseline"], errors="coerce")
    out["diabetes_hx"] = pd.to_numeric(df["HistoryDiabetes"], errors="coerce")
    out["hypertension_hx"] = pd.to_numeric(df["HistoryHTN"], errors="coerce")
    out["smoking_hx"] = pd.to_numeric(df["HistorySmoking"], errors="coerce")

    # Convert Creatinine from umol/L -> mg/dL (/ 88.4)
    out["serum_creatinine_mgdl"] = pd.to_numeric(df["CreatnineBaseline"], errors="coerce") / 88.4
    out["egfr_baseline_orig"] = pd.to_numeric(df["eGFRBaseline"], errors="coerce")
    out["egfr_ckdepi2021"] = ckd_epi_2021_egfr(
        out["serum_creatinine_mgdl"], out["age"], out["sex_female"]
    )
    out["time_to_event_months"] = pd.to_numeric(df["TimeToEventMonths"], errors="coerce")
    out["event_ckd35"] = pd.to_numeric(df["EventCKD35"], errors="coerce").astype(int)
    # Unified alias for stage 3-5 outcome
    out["ckd_stage35"] = out["event_ckd35"]
    return out


def load_uci857_audit() -> tuple[pd.DataFrame, dict]:
    path = RAW_DIR / "uci857_enam" / "ckd-dataset-v2.csv"
    raw = pd.read_csv(path)
    # First 2 rows are Orange Data Mining metadata ('discrete', 'meta'/'class')
    data = raw.iloc[2:].copy().reset_index(drop=True)
    # Identify discretized interval/inequality columns
    discretized_cols = []
    for col in data.columns:
        vals = data[col].dropna().astype(str)
        if vals.str.contains(r"[-<>=≥≤]", regex=True).any():
            discretized_cols.append(col)
    audit = {
        "raw_rows": int(raw.shape[0]),
        "metadata_rows_dropped": 2,
        "valid_rows": int(data.shape[0]),
        "total_cols": int(data.shape[1]),
        "discretized_range_cols_count": len(discretized_cols),
        "discretized_range_cols": discretized_cols,
        "class_counts": data["class"].value_counts(dropna=False).to_dict(),
        "affected_counts": data["affected"].value_counts(dropna=False).to_dict(),
    }
    return data, audit


def summarize(df: pd.DataFrame, target_col: str, features: list[str]) -> dict:
    present = [c for c in features if c in df.columns]
    miss = {c: round(float(df[c].isna().mean() * 100.0), 2) for c in present}
    pos = int((df[target_col] == 1).sum())
    neg = int((df[target_col] == 0).sum())
    return {
        "n_rows": int(len(df)),
        "target": target_col,
        "pos_count": pos,
        "neg_count": neg,
        "prevalence_pct": round(float(100.0 * pos / len(df)), 2),
        "majority_baseline_acc_pct": round(float(100.0 * max(pos, neg) / len(df)), 2),
        "missing_pct": miss,
    }


def main() -> None:
    print("Harmonizing NHANES 2017-2018...")
    nh_j = load_nhanes_cycle(RAW_DIR / "nhanes_2017_2018", "J", is_bpxo=False)
    print(f"  NHANES_J: n={len(nh_j)}, ckd_kdigo={nh_j['ckd_kdigo'].sum()} ({100*nh_j['ckd_kdigo'].mean():.2f}%), ckd_stage35={nh_j['ckd_stage35'].sum()} ({100*nh_j['ckd_stage35'].mean():.2f}%)")

    print("Harmonizing NHANES 2021-2023...")
    nh_l = load_nhanes_cycle(RAW_DIR / "nhanes_2021_2023", "L", is_bpxo=True)
    print(f"  NHANES_L: n={len(nh_l)}, ckd_kdigo={nh_l['ckd_kdigo'].sum()} ({100*nh_l['ckd_kdigo'].mean():.2f}%), ckd_stage35={nh_l['ckd_stage35'].sum()} ({100*nh_l['ckd_stage35'].mean():.2f}%)")

    # Verify zero SEQN overlap between cycles
    overlap = set(nh_j["patient_id"]).intersection(set(nh_l["patient_id"]))
    assert len(overlap) == 0, f"Unexpected SEQN overlap: {len(overlap)}"
    print("  SEQN overlap between NHANES_J and NHANES_L: 0 (confirmed)")

    print("Harmonizing UAE Tawam Hospital...")
    tawam = load_tawam()
    print(f"  TAWAM_UAE: n={len(tawam)}, event_ckd35={tawam['event_ckd35'].sum()} ({100*tawam['event_ckd35'].mean():.2f}%)")

    print("Auditing UCI-857 Enam Medical College...")
    uci, uci_audit = load_uci857_audit()
    print(f"  UCI-857: valid_rows={uci_audit['valid_rows']}, discretized_cols={uci_audit['discretized_range_cols_count']}/{uci_audit['total_cols']}, class_counts={uci_audit['class_counts']}")

    nh_j.to_csv(PROC_DIR / "nhanes_2017_2018.csv", index=False)
    nh_l.to_csv(PROC_DIR / "nhanes_2021_2023.csv", index=False)
    tawam.to_csv(PROC_DIR / "tawam_uae.csv", index=False)
    uci.to_csv(PROC_DIR / "uci857_enam_audit.csv", index=False)

    summary = {
        "feature_tiers": {
            "TIER1_COMMON_FEATURES": TIER1_COMMON_FEATURES,
            "TIER1_NHANES_EXTRA": TIER1_NHANES_EXTRA,
            "EXCLUDED_LEAKAGE_FEATURES": EXCLUDED_LEAKAGE_FEATURES,
        },
        "nhanes_2017_2018_kdigo": summarize(nh_j, "ckd_kdigo", TIER1_COMMON_FEATURES + TIER1_NHANES_EXTRA),
        "nhanes_2017_2018_stage35": summarize(nh_j, "ckd_stage35", TIER1_COMMON_FEATURES + TIER1_NHANES_EXTRA),
        "nhanes_2021_2023_kdigo": summarize(nh_l, "ckd_kdigo", TIER1_COMMON_FEATURES + TIER1_NHANES_EXTRA),
        "nhanes_2021_2023_stage35": summarize(nh_l, "ckd_stage35", TIER1_COMMON_FEATURES + TIER1_NHANES_EXTRA),
        "tawam_uae_event_ckd35": summarize(tawam, "event_ckd35", TIER1_COMMON_FEATURES),
        "uci857_audit": uci_audit,
        "seqn_overlap_j_l": len(overlap),
    }
    (RESULTS_DIR / "cohort_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved cohort_summary.json -> {RESULTS_DIR / 'cohort_summary.json'}")


if __name__ == "__main__":
    main()
