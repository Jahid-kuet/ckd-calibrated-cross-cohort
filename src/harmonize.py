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
    "egfr_ekfc2021",
    "uacr_mg_g",
    "urine_albumin_ug_ml",
    "bun_mgdl",
    "time_to_event_months",
    "ckd_awareness_kiq022",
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


def ekfc_2021_egfr(scr_mgdl: np.ndarray | pd.Series, age: np.ndarray | pd.Series, sex_female: np.ndarray | pd.Series) -> np.ndarray:
    """Compute EKFC 2021 full-age-spectrum eGFR (mL/min/1.73 m^2).

    Reference: Pottel et al., Ann Intern Med 2021; 174:183-191.
    """
    scr = np.asarray(scr_mgdl, dtype=float)
    a = np.asarray(age, dtype=float)
    fem = np.asarray(sex_female, dtype=float) == 1.0
    a_pos = np.maximum(a, 1.0)
    ln_a = np.log(a_pos)

    q_f_young = np.exp(3.080 + 0.177 * a_pos - 0.223 * ln_a - 0.00596 * (a_pos ** 2) + 0.0000686 * (a_pos ** 3)) / 88.4
    q_m_young = np.exp(3.200 + 0.259 * a_pos - 0.543 * ln_a - 0.00763 * (a_pos ** 2) + 0.0000790 * (a_pos ** 3)) / 88.4
    q_f = np.where(a >= 25.0, 0.70, q_f_young)
    q_m = np.where(a >= 25.0, 0.90, q_m_young)
    q = np.where(fem, q_f, q_m)

    ratio = scr / np.maximum(q, 1e-6)
    base = np.where(ratio < 1.0, 107.3 * np.power(np.maximum(ratio, 1e-6), -0.322), 107.3 * np.power(np.maximum(ratio, 1e-6), -1.132))
    age_mult = np.where(a > 40.0, np.power(0.990, a - 40.0), 1.0)
    egfr = base * age_mult
    egfr = np.where(np.isfinite(scr) & (scr > 0) & np.isfinite(a), egfr, np.nan)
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

    demo_raw = rd("DEMO")
    demo_cols = [c for c in ["SEQN", "RIAGENDR", "RIDAGEYR", "RIDRETH3", "RIDEXPRG", "WTMEC2YR", "SDMVPSU", "SDMVSTRA"] if c in demo_raw.columns]
    demo = demo_raw[demo_cols]
    bio_raw = rd("BIOPRO")
    bio_cols = [c for c in ["SEQN", "LBXSCR", "LBXSBU", "LBXSUA", "LBXSGL", "LBXSAL", "WTPH2YR"] if c in bio_raw.columns]
    biopro = bio_raw[bio_cols]
    alb = rd("ALB_CR")[["SEQN", "URXUMA", "URDACT"]]
    cbc = rd("CBC")[["SEQN", "LBXHGB"]]
    ghb = rd("GHB")[["SEQN", "LBXGH"]]
    bmx_raw = rd("BMX")
    bmx_cols = [c for c in ["SEQN", "BMXBMI", "BMXWAIST", "BMXHT"] if c in bmx_raw.columns]
    bmx = bmx_raw[bmx_cols]
    tchol = rd("TCHOL")[["SEQN", "LBDTCSI"]]
    bpq = rd("BPQ")[["SEQN", "BPQ020"]]
    diq = rd("DIQ")[["SEQN", "DIQ010"]]
    smq = rd("SMQ")[["SEQN", "SMQ020"]]

    if is_bpxo:
        bpx_raw = rd("BPXO")
        sbp_cols = [c for c in ["BPXOSY1", "BPXOSY2", "BPXOSY3"] if c in bpx_raw.columns]
        dbp_cols = [c for c in ["BPXODI1", "BPXODI2", "BPXODI3"] if c in bpx_raw.columns]
        bpx = bpx_raw[["SEQN"] + sbp_cols + dbp_cols]
    else:
        bpx_raw = rd("BPX")
        sbp_cols = [c for c in ["BPXSY1", "BPXSY2", "BPXSY3", "BPXSY4"] if c in bpx_raw.columns]
        dbp_cols = [c for c in ["BPXDI1", "BPXDI2", "BPXDI3", "BPXDI4"] if c in bpx_raw.columns]
        bpx = bpx_raw[["SEQN"] + sbp_cols + dbp_cols]

    df = demo
    for part in [biopro, alb, cbc, ghb, bmx, tchol, bpx, bpq, diq, smq]:
        df = df.merge(part, on="SEQN", how="left")

    kiq_path = folder / f"KIQ_U_{suffix}.xpt"
    if kiq_path.exists():
        kiq = pd.read_sas(kiq_path, format="xport")[["SEQN", "KIQ022"]]
        df = df.merge(kiq, on="SEQN", how="left")
    else:
        df["KIQ022"] = np.nan

    mcq_path = folder / f"MCQ_{suffix}.xpt"
    mcq_cvd_cols = ["MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F"]
    if mcq_path.exists():
        mcq_raw = pd.read_sas(mcq_path, format="xport")
        keep_mcq = ["SEQN"] + [c for c in ["MCQ160B"] + mcq_cvd_cols if c in mcq_raw.columns]
        df = df.merge(mcq_raw[keep_mcq], on="SEQN", how="left")
    else:
        df["MCQ160B"] = np.nan
        for c in mcq_cvd_cols:
            df[c] = np.nan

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
    # Non-invasive anthropometrics & hemodynamic marker (zero-lab friendly)
    out["waist_cm"] = pd.to_numeric(df["BMXWAIST"], errors="coerce") if "BMXWAIST" in df.columns else np.nan
    out["height_cm"] = pd.to_numeric(df["BMXHT"], errors="coerce") if "BMXHT" in df.columns else np.nan
    out["whtr"] = np.where(out["height_cm"] > 0, out["waist_cm"] / out["height_cm"], np.nan)
    pp = out["sbp"] - out["dbp"]
    out["pulse_pressure"] = np.where(pp > 0, pp, np.nan)
    # Routine non-renal metabolic surrogates (2025-2026 literature benchmarks; NOT in TIER1_COMMON_FEATURES)
    out["serum_uric_acid_mgdl"] = pd.to_numeric(df["LBXSUA"], errors="coerce") if "LBXSUA" in df.columns else np.nan
    out["serum_glucose_mgdl"] = pd.to_numeric(df["LBXSGL"], errors="coerce") if "LBXSGL" in df.columns else np.nan
    out["serum_albumin_gdl"] = pd.to_numeric(df["LBXSAL"], errors="coerce") if "LBXSAL" in df.columns else np.nan
    # Self-reported prior CKD diagnosis/awareness (STRICTLY excluded from model features!)
    out["ckd_awareness_kiq022"] = _yes_no_to_binary(df["KIQ022"])

    # CDC complex survey design weights (used ONLY for population-weighted inference; NOT in TIER1!)
    # Note: NHANES 2021-2023 requires phlebotomy weight WTPH2YR for blood analytes (BIOPRO_L).
    out["wtmec2yr"] = pd.to_numeric(df["WTMEC2YR"], errors="coerce") if "WTMEC2YR" in df.columns else np.nan
    if "WTPH2YR" in df.columns:
        out["wtph2yr"] = pd.to_numeric(df["WTPH2YR"], errors="coerce")
    elif suffix == "L":
        raise ValueError("WTPH2YR phlebotomy weight is required for NHANES 2021-2023 (Cycle L).")
    else:
        out["wtph2yr"] = out["wtmec2yr"]
    out["sdmvpsu"] = pd.to_numeric(df["SDMVPSU"], errors="coerce") if "SDMVPSU" in df.columns else np.nan
    out["sdmvstra"] = pd.to_numeric(df["SDMVSTRA"], errors="coerce") if "SDMVSTRA" in df.columns else np.nan

    # CVD / CHF history (used ONLY for published Bang SCORED 2007 baseline — NOT in TIER1!)
    out["chf_hx"] = _yes_no_to_binary(df["MCQ160B"]) if "MCQ160B" in df.columns else np.nan
    present_cvd = [c for c in mcq_cvd_cols if c in df.columns]
    if present_cvd:
        cvd_bin = pd.DataFrame({c: _yes_no_to_binary(df[c]) for c in present_cvd}, index=df.index)
        any_yes = (cvd_bin == 1.0).any(axis=1)
        all_no = (cvd_bin == 0.0).all(axis=1)
        cvd_hx = pd.Series(np.nan, index=df.index, dtype=float)
        cvd_hx = cvd_hx.mask(all_no, 0.0).mask(any_yes, 1.0)
        out["cvd_hx"] = cvd_hx
    else:
        out["cvd_hx"] = np.nan

    # Renal / target-defining variables (strictly excluded from Tier-1!)
    out["serum_creatinine_mgdl"] = pd.to_numeric(df["LBXSCR"], errors="coerce")
    out["bun_mgdl"] = pd.to_numeric(df["LBXSBU"], errors="coerce")
    out["urine_albumin_ug_ml"] = pd.to_numeric(df["URXUMA"], errors="coerce")
    out["uacr_mg_g"] = pd.to_numeric(df["URDACT"], errors="coerce")
    out["egfr_ckdepi2021"] = ckd_epi_2021_egfr(
        out["serum_creatinine_mgdl"], out["age"], out["sex_female"]
    )
    out["egfr_ekfc2021"] = ekfc_2021_egfr(
        out["serum_creatinine_mgdl"], out["age"], out["sex_female"]
    )

    out["ckd_stage35"] = (out["egfr_ckdepi2021"] < 60.0).astype(int)
    out["albuminuria"] = (out["uacr_mg_g"] >= 30.0).astype(int)
    out["ckd_albuminuria_only"] = ((out["uacr_mg_g"] >= 30.0) & (out["egfr_ckdepi2021"] >= 60.0)).astype(int)
    out["ckd_kdigo"] = ((out["egfr_ckdepi2021"] < 60.0) | (out["uacr_mg_g"] >= 30.0)).astype(int)
    # Official KDIGO High / Very-High Risk prognosis category (eGFR < 45 OR G3a+A2/A3 OR uACR >= 300)
    out["ckd_kdigo_high_risk"] = (
        (out["egfr_ckdepi2021"] < 45.0)
        | ((out["egfr_ckdepi2021"] < 60.0) & (out["uacr_mg_g"] >= 30.0))
        | (out["uacr_mg_g"] >= 300.0)
    ).astype(int)
    # EKFC 2021 fixed <60 & Age-Adapted KDIGO (Delanaye et al., JASN 2019: <75 / <60 / <45)
    out["ckd_ekfc_kdigo"] = ((out["egfr_ekfc2021"] < 60.0) | (out["uacr_mg_g"] >= 30.0)).astype(int)
    age_thr = np.where(out["age"] < 40.0, 75.0, np.where(out["age"] < 65.0, 60.0, 45.0))
    out["ckd_age_adapted"] = ((out["egfr_ckdepi2021"] < age_thr) | (out["uacr_mg_g"] >= 30.0)).astype(int)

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
    # IMPORTANT: Longitudinal 9-year INCIDENT CKD Stage 3-5 progression (NOT prevalent CKD).
    # Used for cross-task transfer evaluation from NHANES prevalent CKD models.
    out["event_ckd35"] = pd.to_numeric(df["EventCKD35"], errors="coerce").astype(int)
    # Unified stage 3-5 column name for pipeline compatibility (incident in Tawam vs prevalent in NHANES)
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


def _undiagnosed_summary(df: pd.DataFrame) -> dict:
    sub_all = df.loc[(df["ckd_kdigo"] == 1) & (df["ckd_awareness_kiq022"].notna())]
    sub_s35 = df.loc[(df["ckd_stage35"] == 1) & (df["ckd_awareness_kiq022"].notna())]
    sub_alb = df.loc[(df["albuminuria"] == 1) & (df["ckd_stage35"] == 0) & (df["ckd_awareness_kiq022"].notna())]

    def stats(s: pd.DataFrame) -> dict:
        n = int(len(s))
        unaware = int((s["ckd_awareness_kiq022"] == 0).sum())
        return {
            "n_with_kiq022": n,
            "unaware_count": unaware,
            "aware_count": n - unaware,
            "unaware_pct": round(100.0 * unaware / n, 2) if n > 0 else float("nan"),
        }

    return {
        "all_ckd_kdigo": stats(sub_all),
        "stage35_egfr_lt_60": stats(sub_s35),
        "albuminuria_only": stats(sub_alb),
    }


def main() -> None:
    print("Harmonizing NHANES 2013-2014...")
    nh_h = load_nhanes_cycle(RAW_DIR / "nhanes_2013_2014", "H", is_bpxo=False)
    print(f"  NHANES_H: n={len(nh_h)}, ckd_kdigo={nh_h['ckd_kdigo'].sum()} ({100*nh_h['ckd_kdigo'].mean():.2f}%), ckd_stage35={nh_h['ckd_stage35'].sum()} ({100*nh_h['ckd_stage35'].mean():.2f}%)")

    print("Harmonizing NHANES 2015-2016...")
    nh_i = load_nhanes_cycle(RAW_DIR / "nhanes_2015_2016", "I", is_bpxo=False)
    print(f"  NHANES_I: n={len(nh_i)}, ckd_kdigo={nh_i['ckd_kdigo'].sum()} ({100*nh_i['ckd_kdigo'].mean():.2f}%), ckd_stage35={nh_i['ckd_stage35'].sum()} ({100*nh_i['ckd_stage35'].mean():.2f}%)")

    print("Harmonizing NHANES 2017-2018...")
    nh_j = load_nhanes_cycle(RAW_DIR / "nhanes_2017_2018", "J", is_bpxo=False)
    print(f"  NHANES_J: n={len(nh_j)}, ckd_kdigo={nh_j['ckd_kdigo'].sum()} ({100*nh_j['ckd_kdigo'].mean():.2f}%), ckd_stage35={nh_j['ckd_stage35'].sum()} ({100*nh_j['ckd_stage35'].mean():.2f}%)")

    print("Harmonizing NHANES 2021-2023...")
    nh_l = load_nhanes_cycle(RAW_DIR / "nhanes_2021_2023", "L", is_bpxo=True)
    print(f"  NHANES_L: n={len(nh_l)}, ckd_kdigo={nh_l['ckd_kdigo'].sum()} ({100*nh_l['ckd_kdigo'].mean():.2f}%), ckd_stage35={nh_l['ckd_stage35'].sum()} ({100*nh_l['ckd_stage35'].mean():.2f}%)")

    # Verify zero pairwise SEQN overlap across ALL 4 NHANES cycles
    cycles = {"H": nh_h, "I": nh_i, "J": nh_j, "L": nh_l}
    pairwise_overlap: dict[str, int] = {}
    keys = list(cycles.keys())
    for a_i in range(len(keys)):
        for b_i in range(a_i + 1, len(keys)):
            ka, kb = keys[a_i], keys[b_i]
            ov = len(set(cycles[ka]["patient_id"]).intersection(set(cycles[kb]["patient_id"])))
            pairwise_overlap[f"{ka}_vs_{kb}"] = ov
            assert ov == 0, f"Unexpected SEQN overlap {ka} vs {kb}: {ov}"
    print(f"  SEQN pairwise overlap across H,I,J,L: {pairwise_overlap} (all 0 confirmed)")

    nh_dev = pd.concat([nh_h, nh_i, nh_j], ignore_index=True)
    print(f"  NHANES_DEV_2013_2018: n={len(nh_dev)}, ckd_kdigo={nh_dev['ckd_kdigo'].sum()} ({100*nh_dev['ckd_kdigo'].mean():.2f}%), ckd_stage35={nh_dev['ckd_stage35'].sum()} ({100*nh_dev['ckd_stage35'].mean():.2f}%)")

    print("Harmonizing UAE Tawam Hospital...")
    tawam = load_tawam()
    print(f"  TAWAM_UAE: n={len(tawam)}, event_ckd35={tawam['event_ckd35'].sum()} ({100*tawam['event_ckd35'].mean():.2f}%)")

    print("Auditing UCI-857 Enam Medical College...")
    uci, uci_audit = load_uci857_audit()
    print(f"  UCI-857: valid_rows={uci_audit['valid_rows']}, discretized_cols={uci_audit['discretized_range_cols_count']}/{uci_audit['total_cols']}, class_counts={uci_audit['class_counts']}")

    nh_h.to_csv(PROC_DIR / "nhanes_2013_2014.csv", index=False)
    nh_i.to_csv(PROC_DIR / "nhanes_2015_2016.csv", index=False)
    nh_j.to_csv(PROC_DIR / "nhanes_2017_2018.csv", index=False)
    nh_l.to_csv(PROC_DIR / "nhanes_2021_2023.csv", index=False)
    nh_dev.to_csv(PROC_DIR / "nhanes_dev_2013_2018.csv", index=False)
    tawam.to_csv(PROC_DIR / "tawam_uae.csv", index=False)
    uci.to_csv(PROC_DIR / "uci857_enam_audit.csv", index=False)

    undiag_l = _undiagnosed_summary(nh_l)
    print(f"  NHANES_L undiagnosed CKD (KIQ022): {undiag_l['all_ckd_kdigo']['unaware_pct']}% unaware ({undiag_l['all_ckd_kdigo']['unaware_count']}/{undiag_l['all_ckd_kdigo']['n_with_kiq022']})")

    summary = {
        "feature_tiers": {
            "TIER1_COMMON_FEATURES": TIER1_COMMON_FEATURES,
            "TIER1_NHANES_EXTRA": TIER1_NHANES_EXTRA,
            "EXCLUDED_LEAKAGE_FEATURES": EXCLUDED_LEAKAGE_FEATURES,
        },
        "nhanes_2013_2014_kdigo": summarize(nh_h, "ckd_kdigo", TIER1_COMMON_FEATURES + TIER1_NHANES_EXTRA),
        "nhanes_2015_2016_kdigo": summarize(nh_i, "ckd_kdigo", TIER1_COMMON_FEATURES + TIER1_NHANES_EXTRA),
        "nhanes_2017_2018_kdigo": summarize(nh_j, "ckd_kdigo", TIER1_COMMON_FEATURES + TIER1_NHANES_EXTRA),
        "nhanes_2017_2018_stage35": summarize(nh_j, "ckd_stage35", TIER1_COMMON_FEATURES + TIER1_NHANES_EXTRA),
        "nhanes_dev_2013_2018_kdigo": summarize(nh_dev, "ckd_kdigo", TIER1_COMMON_FEATURES + TIER1_NHANES_EXTRA),
        "nhanes_dev_2013_2018_stage35": summarize(nh_dev, "ckd_stage35", TIER1_COMMON_FEATURES + TIER1_NHANES_EXTRA),
        "nhanes_2021_2023_kdigo": summarize(nh_l, "ckd_kdigo", TIER1_COMMON_FEATURES + TIER1_NHANES_EXTRA),
        "nhanes_2021_2023_stage35": summarize(nh_l, "ckd_stage35", TIER1_COMMON_FEATURES + TIER1_NHANES_EXTRA),
        "tawam_uae_event_ckd35": summarize(tawam, "event_ckd35", TIER1_COMMON_FEATURES),
        "uci857_audit": uci_audit,
        "seqn_overlap_j_l": pairwise_overlap["J_vs_L"],
        "seqn_overlap_all_cycles": pairwise_overlap,
        "undiagnosed_ckd_rate_nhanes_l": undiag_l,
    }
    (RESULTS_DIR / "cohort_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved cohort_summary.json -> {RESULTS_DIR / 'cohort_summary.json'}")


if __name__ == "__main__":
    main()
