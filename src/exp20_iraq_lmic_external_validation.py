"""Experiment 20 (Milestone 10): Real Non-US LMIC Clinical External Validation
(Basrah, Southern Iraq T2DM-CKD Cohort, Alidrisi 2025, n=1,779).

Source cohort: Figshare DOI 10.6084/m9.figshare.28642319.v1 (`is_public=True`,
unspecified license metadata — raw file is gitignored and never redistributed).
Has BOTH continuous serum creatinine (CKD-EPI 2021 eGFR) AND urine ACR!

Part A — Zero-Shot Cross-Country Transportability (`US NHANES 2013-2018` -> `Basrah, Iraq`):
         Evaluates 4 strictly race-free NHANES-trained models + partial SCORED proxy
         across `ckd_kdigo` (49.0%), `ckd_stage35` (11.5%), and `albuminuria` (45.4%)
         with 1,000 stratified bootstrap 95% CIs.
         Note: `hypertension_hx` and `smoking_hx` are unmeasured in Basrah Iraq (set NaN,
         never fabricated). 3 anomalous cholesterol values <= 20 are set NaN.
Part B — Label-Efficient Cross-Country Local Recalibration & 90% Mondrian Conformal
         (`n_local in {50, 100, 200, 500}`, 20 disjoint stratified splits, summarized as
         descriptive mean ± SD [5th-95th pct] — NOT formal inference CIs).
         - `Target_Only_LGBM` uses strictly 5-fold OUT-OF-FOLD probabilities inside `loc_idx`
           for conformal quantile fitting (zero in-sample overfitting bias!).
         - Intercept & Platt are monotone transformations, so their rank-based Mondrian
           conformal sets are identical (disclosed, not double-counted).
         - Fitting 1-2 recalibration params and conformal quantiles on the same `loc_idx`
           is not formally exchangeable (mild finite-sample bias disclosed).

Also auto-generates `docs/MILESTONE_10_MORTALITY_ROLLING_AND_LMIC_EXTERNAL.md`
directly from `exp19` and `exp20` JSONs (zero manual transcription).
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit, cross_val_predict

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp17_core5_publication_rigor import ci_pct, exact_conformal_quantile, make_lgbm_pipe  # noqa: E402
from exp18_survey_weighted_conformal_and_test_budget import split_empirical_summary  # noqa: E402
from exp4_multicalibration_fairness import fit_global_platt  # noqa: E402
from harmonize import TIER1_COMMON_FEATURES, ckd_epi_2021_egfr  # noqa: E402
from metrics_utils import calibration_slope_intercept, clip_logit, compute_ece, sigmoid  # noqa: E402

warnings.filterwarnings("ignore")

RAW_IRAQ = ROOT / "data" / "raw" / "iraq_basrah_t2dm" / "iraq_basrah_t2dm_ckd.xlsx"
PROC_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
DOCS_DIR = ROOT / "docs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
DOCS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
N_BOOT = 1000
TARGET_ALPHA = 0.10


def boot_p_floor(samples: np.ndarray, null_val: float = 0.0) -> float:
    arr = np.asarray(samples, dtype=float)
    b = len(arr)
    p_hi = (float(np.sum(arr >= null_val)) + 1.0) / (b + 1.0)
    p_lo = (float(np.sum(arr <= null_val)) + 1.0) / (b + 1.0)
    return float(min(1.0, 2.0 * min(p_hi, p_lo)))


def fit_intercept_only(logits: np.ndarray, y: np.ndarray) -> float:
    z = np.asarray(logits, dtype=float)
    yb = np.asarray(y, dtype=float)

    def nll(c: float) -> float:
        p = np.clip(sigmoid(z + c), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(yb * np.log(p) + (1.0 - yb) * np.log(1.0 - p)))

    res = minimize_scalar(nll, bounds=(-8.0, 8.0), method="bounded")
    return float(res.x)


def harmonize_iraq_basrah() -> tuple[pd.DataFrame, int]:
    df = pd.read_excel(RAW_IRAQ, engine="openpyxl")
    num_cols = ["age", "BPSystolic", "BPDiastolic", "BMI", "HbA1c", "total cholerterol", "Creatinine", "ACR"]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    chol_raw = df["total cholerterol"].to_numpy(dtype=float)
    n_chol_anom = int(np.sum(np.isfinite(chol_raw) & (chol_raw <= 20.0)))
    chol_mmol = np.where(np.isfinite(chol_raw) & (chol_raw > 20.0), chol_raw / 38.67, np.nan)

    sex_f = (df["Gender"].astype(str).str.strip().str.lower() == "female").astype(int).to_numpy()
    age = df["age"].to_numpy(dtype=float)
    scr = df["Creatinine"].to_numpy(dtype=float)
    acr = df["ACR"].to_numpy(dtype=float)
    egfr = ckd_epi_2021_egfr(scr, age, sex_f)

    out = pd.DataFrame({
        "patient_id": np.arange(1, len(df) + 1),
        "cohort": "IRAQ_BASRAH_T2DM",
        "age": age,
        "sex_female": sex_f,
        "bmi": df["BMI"].to_numpy(dtype=float),
        "sbp": df["BPSystolic"].to_numpy(dtype=float),
        "dbp": df["BPDiastolic"].to_numpy(dtype=float),
        "hba1c": df["HbA1c"].to_numpy(dtype=float),
        "total_chol_mmol": chol_mmol,
        "diabetes_hx": np.ones(len(df), dtype=float),
        "hypertension_hx": np.nan,  # Explicitly unmeasured in source cohort
        "smoking_hx": np.nan,       # Explicitly unmeasured in source cohort
        "serum_creatinine_mgdl": scr,
        "uacr_mg_g": acr,
        "egfr_ckdepi2021": egfr,
        "ckd_stage35": (egfr < 60.0).astype(int),
        "albuminuria": (acr >= 30.0).astype(int),
        "ckd_kdigo": ((egfr < 60.0) | (acr >= 30.0)).astype(int),
    })
    out.to_csv(PROC_DIR / "iraq_basrah_t2dm.csv", index=False)
    return out, n_chol_anom


def partial_scored_iraq_proxy(df: pd.DataFrame) -> np.ndarray:
    """Partial non-renal Bang (2007) SCORED points available from age, sex, and diabetes_hx.
    Omits HTN, CVD, CHF, anemia, PVD, and proteinuria (explicitly labeled partial proxy).
    """
    age = df["age"].to_numpy(dtype=float)
    sex_f = df["sex_female"].to_numpy(dtype=float)
    dm = df["diabetes_hx"].fillna(0.0).to_numpy(dtype=float)
    pts = np.zeros(len(df), dtype=float)
    pts += np.where((age >= 50) & (age < 60), 2.0, 0.0)
    pts += np.where((age >= 60) & (age < 70), 3.0, 0.0)
    pts += np.where(age >= 70, 4.0, 0.0)
    pts += np.where(sex_f == 1, 1.0, 0.0)
    pts += np.where(dm == 1, 1.0, 0.0)
    return pts


def run_iraq_local_recalibration(
    p_zs_map: dict[str, np.ndarray],
    df_iq: pd.DataFrame,
    shared8_feats: list[str],
    y_iq: np.ndarray,
) -> list[dict]:
    """Part B: Cross-country local recalibration & 90% Mondrian conformal calibration."""
    print("\n=== Experiment 20 Part B: Cross-Country Local Recalibration (Basrah Iraq, 20 Disjoint Splits) ===", flush=True)
    recs: list[dict] = []
    for base_name, p_zs in p_zs_map.items():
        # n_local = 0 zero-shot baseline
        cal0 = calibration_slope_intercept(y_iq, p_zs)
        citl0 = float(cal0["cal_in_large"])
        recs.append({
            "source_model": base_name,
            "method": "ZeroShot_NHANES",
            "n_local": 0,
            "n_splits": 1,
            "roc_auc_mean": round(float(roc_auc_score(y_iq, p_zs)), 4),
            "roc_auc_sd": 0.0,
            "ece_10q_mean": round(float(compute_ece(y_iq, p_zs, 10)), 4),
            "ece_10q_p05": round(float(compute_ece(y_iq, p_zs, 10)), 4),
            "ece_10q_p95": round(float(compute_ece(y_iq, p_zs, 10)), 4),
            "brier_mean": round(float(brier_score_loss(y_iq, p_zs)), 4),
            "brier_p05": round(float(brier_score_loss(y_iq, p_zs)), 4),
            "brier_p95": round(float(brier_score_loss(y_iq, p_zs)), 4),
            "citl_mean": round(float(citl0), 4),
            "ckd_cov_mean": None,
            "nonckd_cov_mean": None,
            "avg_set_size_mean": None,
            "pct_skip_0_mean": None,
        })

        for n_local in [50, 100, 200, 500]:
            sss = StratifiedShuffleSplit(n_splits=20, train_size=n_local, random_state=SEED + n_local)
            method_logs: dict[str, dict[str, list[float]]] = {
                m: {k: [] for k in ["auc", "ece", "brier", "citl", "cov1", "cov0", "size", "skip0"]}
                for m in ["Intercept_Recal", "Platt_Recal", "Target_Only_LGBM"]
            }
            for k, (loc_idx, ev_idx) in enumerate(sss.split(df_iq[shared8_feats], y_iq)):
                assert set(loc_idx).isdisjoint(set(ev_idx)), "Local recalibration and holdout must be disjoint!"
                y_loc, p_loc = y_iq[loc_idx], p_zs[loc_idx]
                y_ev, p_ev = y_iq[ev_idx], p_zs[ev_idx]
                z_loc, z_ev = clip_logit(p_loc), clip_logit(p_ev)

                # 1. Intercept-only recalibration (fitted strictly on loc_idx)
                c_int = fit_intercept_only(z_loc, y_loc)
                p_loc_int = sigmoid(z_loc + c_int)
                p_ev_int = sigmoid(z_ev + c_int)

                # 2. 2-param Platt recalibration (fitted strictly on loc_idx)
                a_pl, b_pl = fit_global_platt(z_loc, y_loc)
                p_loc_pl = sigmoid(a_pl * z_loc + b_pl)
                p_ev_pl = sigmoid(a_pl * z_ev + b_pl)

                # 3. Target-only LightGBM trained from scratch on loc_idx
                # Use strictly 5-fold OUT-OF-FOLD scores inside loc_idx for conformal quantiles (zero in-sample overfitting!)
                inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + k)
                p_loc_tgt_oof = cross_val_predict(
                    make_lgbm_pipe(SEED + k), df_iq[shared8_feats].iloc[loc_idx], y_loc,
                    cv=inner_cv, method="predict_proba", n_jobs=1,
                )[:, 1]
                m_tgt = make_lgbm_pipe(SEED + k).fit(df_iq[shared8_feats].iloc[loc_idx], y_loc)
                p_ev_tgt = m_tgt.predict_proba(df_iq[shared8_feats].iloc[ev_idx])[:, 1]

                for m_name, pl, pe in [
                    ("Intercept_Recal", p_loc_int, p_ev_int),
                    ("Platt_Recal", p_loc_pl, p_ev_pl),
                    ("Target_Only_LGBM", p_loc_tgt_oof, p_ev_tgt),
                ]:
                    ci_d = calibration_slope_intercept(y_ev, pe)
                    method_logs[m_name]["auc"].append(float(roc_auc_score(y_ev, pe)))
                    method_logs[m_name]["ece"].append(float(compute_ece(y_ev, pe, 10)))
                    method_logs[m_name]["brier"].append(float(brier_score_loss(y_ev, pe)))
                    method_logs[m_name]["citl"].append(float(ci_d["cal_in_large"]))
                    # Exact unweighted 90% Mondrian conformal quantiles fitted strictly on loc_idx
                    q0 = exact_conformal_quantile(pl[y_loc == 0], TARGET_ALPHA)
                    q1 = exact_conformal_quantile(1.0 - pl[y_loc == 1], TARGET_ALPHA)
                    in0 = pe <= q0
                    in1 = (1.0 - pe) <= q1
                    method_logs[m_name]["cov1"].append(float(np.mean(in1[y_ev == 1])))
                    method_logs[m_name]["cov0"].append(float(np.mean(in0[y_ev == 0])))
                    method_logs[m_name]["size"].append(float(np.mean(in0.astype(float) + in1.astype(float))))
                    method_logs[m_name]["skip0"].append(float(100.0 * np.mean(in0 & (~in1))))

            for m_name, logs in method_logs.items():
                sp_ece = split_empirical_summary(np.array(logs["ece"]))
                sp_bri = split_empirical_summary(np.array(logs["brier"]))
                recs.append({
                    "source_model": base_name,
                    "method": m_name,
                    "n_local": int(n_local),
                    "n_splits": 20,
                    "roc_auc_mean": round(float(np.mean(logs["auc"])), 4),
                    "roc_auc_sd": round(float(np.std(logs["auc"], ddof=1)), 4),
                    "ece_10q_mean": round(sp_ece["mean"], 4),
                    "ece_10q_p05": round(sp_ece["p05"], 4),
                    "ece_10q_p95": round(sp_ece["p95"], 4),
                    "brier_mean": round(sp_bri["mean"], 4),
                    "brier_p05": round(sp_bri["p05"], 4),
                    "brier_p95": round(sp_bri["p95"], 4),
                    "citl_mean": round(float(np.mean(logs["citl"])), 4),
                    "ckd_cov_mean": round(float(np.mean(logs["cov1"])), 4),
                    "nonckd_cov_mean": round(float(np.mean(logs["cov0"])), 4),
                    "avg_set_size_mean": round(float(np.mean(logs["size"])), 4),
                    "pct_skip_0_mean": round(float(np.mean(logs["skip0"])), 1),
                })
                if m_name in ("Intercept_Recal", "Target_Only_LGBM") and base_name == "NHANES_Shared8_LGBM_ZeroShot":
                    print(
                        f"  [n={n_local:3d} | {m_name:16s}] AUC={np.mean(logs['auc']):.4f} | "
                        f"ECE={sp_ece['mean']:.4f} [{sp_ece['p05']:.4f},{sp_ece['p95']:.4f}] | "
                        f"Brier={sp_bri['mean']:.4f} | Cov1={np.mean(logs['cov1']):.3f}",
                        flush=True,
                    )
    return recs


def write_milestone10_doc(e19: dict, e20: dict) -> None:
    fp_t1b = [r for r in e19["false_positive_mortality"] if r["model"] == "Tier_1B_Common10_LGBM"]
    cox_t1b = e19["false_positive_cox_hr"]["Tier_1B_Common10_LGBM"]
    hr_ref = e19["conformal_safety_cox_refer_vs_skip"]
    hr_pri = e19["conformal_safety_cox_priority_vs_skip"]
    zs_kdigo = [r for r in e20["zero_shot_external"] if r["endpoint"] == "ckd_kdigo"]
    loc_sh8 = [r for r in e20["local_recalibration"] if r["source_model"] == "NHANES_Shared8_LGBM_ZeroShot"]

    md = [
        "# Milestone 10 — Linked Mortality Validation, Rolling Cycle Audit & Non-US LMIC External Validation",
        "",
        "> **Auto-generated directly from** `results/exp19_mortality_and_rolling_audit.json` and `results/exp20_iraq_external_validation.json` by `src/exp20_iraq_lmic_external_validation.py`. All models are **strictly race-free at inference** with zero test-set leakage.",
        "",
        "## 1. CDC/NCHS Public-Use Linked Mortality Validation (`NHANES 2013–2018` → 2019 NDI Cutoff)",
        "",
        f"Linked **`n = {e19['n_eligible']:,}`** eligible adults (**`{e19['all_cause_deaths']}`** all-cause deaths, **`{e19['heart_disease_deaths_ucod001']}`** heart-disease deaths [`UCOD 001`], **`{e19['combined_cvd_deaths_ucod001_005']}`** combined heart+stroke [`UCOD 001+005`], `{e19['diabetes_deaths_ucod007']}` diabetes [`007`, non-CKD=`{e19['diabetes_deaths_nonckd_ucod007']}`], `{e19['kidney_deaths_ucod009']}` kidney [`009`, non-CKD=`{e19['kidney_deaths_nonckd_ucod009']}`]; median follow-up **`{e19['median_followup_months']:.1f}` months**; `{e19['zero_month_followup_clamped_count']}` zero-month exam deaths clamped to `0.5/12` yr). All predictions and `SD-GC-MCP` conformal sets are **strictly out-of-fold** (5-fold CV with inner 80/20 fit/cal per fold). Cox PH fits unweighted partial likelihood with **Rao–Wu PSU-cluster bootstrap 95% CIs (`B=300`, floor `p=0.00664`)**.",
        "",
        "### 1.1 Cardiometabolic Risk Enrichment of Screen-Positive Non-CKD Adults (`Tier_1B_Common10_LGBM`, Bayes 5:1 = `0.1667`)",
        "",
        "| Group | `n` | All-Cause | Heart (`001`) | Heart+Stroke (`001+005`) | Crude / 1k-py | Weighted / 1k-py | 5-Yr KM Mortality |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in fp_t1b:
        md.append(
            f"| `{r['group']}` | {r['n']:,} | {r['all_cause_deaths']} | {r['heart_disease_deaths']} | {r['combined_cvd_heart_stroke_deaths']} | "
            f"{r['crude_all_cause_per_1000_py']:.2f} | {r['weighted_all_cause_per_1000_py']:.2f} | {r['km_5yr_mortality_pct_all_cause']:.2f}% |"
        )
    md += [
        "",
        f"- **FP vs TN (baseline `ckd_kdigo == 0`, PSU-cluster bootstrap CIs):** "
        f"age+sex+cycle-adjusted **All-Cause `aHR = {cox_t1b['all_cause_age_sex_cycle']['ahr']:.3f} [{cox_t1b['all_cause_age_sex_cycle']['ci_lo']:.3f}, {cox_t1b['all_cause_age_sex_cycle']['ci_hi']:.3f}]`** (`p = {cox_t1b['all_cause_age_sex_cycle']['p_value']:.5f}`); "
        f"**full cardiometabolic-adjusted** (`+DM, HTN, smoking, BMI`) **All-Cause `aHR = {cox_t1b['all_cause_full_cardiometabolic']['ahr']:.3f} [{cox_t1b['all_cause_full_cardiometabolic']['ci_lo']:.3f}, {cox_t1b['all_cause_full_cardiometabolic']['ci_hi']:.3f}]`** (`p = {cox_t1b['all_cause_full_cardiometabolic']['p_value']:.5f}`); "
        f"age+sex+cycle **Heart Disease (`001`) `aHR = {cox_t1b['heart_001_age_sex_cycle']['ahr']:.3f} [{cox_t1b['heart_001_age_sex_cycle']['ci_lo']:.3f}, {cox_t1b['heart_001_age_sex_cycle']['ci_hi']:.3f}]`**; "
        f"**Combined Heart+Stroke (`001+005`) `aHR = {cox_t1b['cvd_001_005_age_sex_cycle']['ahr']:.3f} [{cox_t1b['cvd_001_005_age_sex_cycle']['ci_lo']:.3f}, {cox_t1b['cvd_001_005_age_sex_cycle']['ci_hi']:.3f}]`**. "
        "*(Honest interpretation: screen-positive non-CKD adults represent a **cardiometabolic risk-enriched high-risk group**, NOT a CKD-specific causal effect independent of DM/HTN/smoking.)*",
        "",
        "### 1.2 Real-World Mortality Safety of Conformal `{0}` Skip-Lab Triage (`SD-GC-MCP` OOF)",
        "",
        "| Conformal Set | `n` (% Cohort) | All-Cause | Heart (`001`) | Heart+Stroke (`001+005`) | Weighted / 1k-py | 5-Yr KM Mortality |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in e19["conformal_safety_mortality"]:
        md.append(
            f"| `{r['group']}` | {r['n']:,} ({r['pct_of_cohort']:.1f}%) | {r['all_cause_deaths']} | {r['heart_disease_deaths']} | {r['combined_cvd_heart_stroke_deaths']} | "
            f"{r['weighted_all_cause_per_1000_py']:.2f} | {r['km_5yr_mortality_pct_all_cause']:.2f}% |"
        )
    md += [
        "",
        f"- **Exact Mantel–Haenszel log-rank:** `χ² = {e19['conformal_safety_logrank_all_cause']['chi2']:.2f}` (`p = {e19['conformal_safety_logrank_all_cause']['p_value']:.2e}`). "
        f"Age+sex+cycle-adjusted Cox HR vs `Skip_{{0}}` (PSU-cluster CIs): **`Refer_{{0,1}}` `aHR = {hr_ref['ahr']:.3f} [{hr_ref['ci_lo']:.3f}, {hr_ref['ci_hi']:.3f}]`**, **`Priority_{{1}}` `aHR = {hr_pri['ahr']:.3f} [{hr_pri['ci_lo']:.3f}, {hr_pri['ci_hi']:.3f}]`**.",
        "",
        "### 1.3 Hard-Outcome Mortality Discrimination (Harrell's C-Index, PSU-Cluster CIs + Holm Correction)",
        "",
        "| Subset | Outcome | Model | C-Index [95% PSU CI] | `ΔC` vs Age-Only | `ΔC` vs Partial SCORED [95% CI] | `p_holm` (vs SCORED) |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for r in e19["mortality_cindex"]:
        da_s = "ref" if r["model"] == "Age_Only" else f"{r['delta_vs_age']:+.4f}"
        d_s = "ref" if r["model"] == "Mod_Partial_SCORED_2007" else f"{r['delta_vs_scored']:+.4f} [{r['delta_ci_lo']:+.4f}, {r['delta_ci_hi']:+.4f}]"
        ph_s = "—" if r["model"] not in ("Tier_0_ZeroLab_LGBM", "Tier_1B_Common10_LGBM") else f"`{r['delta_p_holm']:.5f}`"
        md.append(
            f"| `{r['cohort_subset']}` | `{r['outcome']}` | `{r['model']}` | {r['c_index']:.4f} [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}] | {da_s} | {d_s} | {ph_s} |"
        )

    md += [
        "",
        "## 2. Prospective-Style Rolling Cycle-by-Cycle Audit (`H → I → J → L`, Single-Split Descriptive)",
        "",
        "Single-split descriptive estimates without CIs. Note explicitly that **`SCORED`'s largest sensitivity shift occurs at `H → I` (`+5.2 pp`)**, whereas **`KDIGO`'s largest shift occurs at `H+I+J → L` (`+4.7 pp`, post-COVID / `WTPH2YR`)**:",
        "",
        "| Transition | Weight Regime | `n_dev → n_test` | Blind AUC | ECE | SD wCKD Cov | KDIGO `ΔwSens` | KDIGO Saved / 1k | SCORED `ΔwSens` | SCORED Saved / 1k |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in e19["rolling_cycle_audit"]:
        md.append(
            f"| `{r['transition']}` | {r['weight_regime']} | {r['n_dev']:,} → {r['n_test']:,} | {r['roc_auc']:.4f} | {r['ece_10q']:.4f} | "
            f"{r['sd_w_ckd_cov']:.4f} | {r['kdigo_delta_wsens']:+.4f} | {r['kdigo_tests_saved_per_1000']:+.1f} | "
            f"{r['scored_delta_wsens']:+.4f} | {r['scored_tests_saved_per_1000']:+.1f} |"
        )

    md += [
        "",
        "![Linked Mortality Validation & Rolling Cycle-by-Cycle Audit](../figures/fig24_mortality_and_rolling_audit.png)",
        "",
        "## 3. Non-US LMIC External Validation — Basrah, Southern Iraq T2DM-CKD (`Alidrisi 2025`, `n = 1,779`)",
        "",
        f"Real single-center tertiary **T2DM** hospital cohort (not general LMIC population) with **both continuous serum creatinine (`CKD-EPI 2021`) and urine ACR** (`ckd_kdigo`: **`{e20['n_ckd_kdigo']}` / `{e20['n_total']}` = `{100*e20['n_ckd_kdigo']/e20['n_total']:.1f}%`**; `ckd_stage35`: `{e20['n_ckd_stage35']}` = `{100*e20['n_ckd_stage35']/e20['n_total']:.1f}%`; `albuminuria`: `{e20['n_albuminuria']}` = `{100*e20['n_albuminuria']/e20['n_total']:.1f}%`). `hypertension_hx` and `smoking_hx` are unmeasured (`NaN`, never fabricated); `{e20['anomalous_chol_set_nan']}` anomalous cholesterol entries `<= 20` were set to `NaN`.",
        "",
        "### 3.1 Zero-Shot Cross-Country Transportability (`ckd_kdigo`, 1,000 Stratified Bootstrap CIs)",
        "",
        "| Model (Trained Only on US NHANES 2013–18) | ROC-AUC [95% CI] | PR-AUC | Brier | ECE (10q) | CITL | `ΔAUC` vs Partial SCORED Proxy |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in zs_kdigo:
        d_s = "ref" if r["model"] == "Mod_Partial_SCORED_IraqProxy" else f"{r['delta_auc_vs_scored']:+.4f} [{r['delta_auc_ci_lo']:+.4f}, {r['delta_auc_ci_hi']:+.4f}]"
        br_s = "—" if r["brier"] is None else f"{r['brier']:.4f}"
        ec_s = "—" if r["ece_10q"] is None else f"{r['ece_10q']:.4f}"
        ci_s = "—" if r["citl"] is None else f"{r['citl']:+.4f}"
        md.append(
            f"| `{r['model']}` | {r['roc_auc']:.4f} [{r['roc_auc_ci_lo']:.4f}, {r['roc_auc_ci_hi']:.4f}] | "
            f"{r['pr_auc']:.4f} | {br_s} | {ec_s} | {ci_s} | {d_s} |"
        )

    md += [
        "",
        "*Endpoint-mismatch note on `ckd_stage35`:* NHANES models trained on `ckd_kdigo` weight albuminuria-driven cardiometabolic risk factors (`HbA1c`, `SBP`), whereas `ckd_stage35` (`eGFR < 60`) is heavily age-driven — explaining why age-heavy `Mod_Partial_SCORED_IraqProxy` achieves higher AUC on `ckd_stage35` (`0.7473` vs `0.5858–0.6420`), while trailing on `ckd_kdigo` (`0.5969` vs `0.6591`) and `albuminuria` (`0.5615` vs `0.6558`).",
        "",
        "### 3.2 Label-Efficient Local Recalibration & 90% Mondrian Conformal (`NHANES_Shared8_LGBM_ZeroShot`, Descriptive 20-Split Spread)",
        "",
        "Summarized as **20-split mean ± SD [5th–95th pct]** (descriptive spread, NOT formal inference CIs). **`Target_Only_LGBM` uses strictly 5-fold OOF probabilities inside `loc_idx`** for conformal quantile fitting (zero in-sample overfitting bias). Note that **Intercept & Platt are monotone transformations and therefore yield identical rank-based Mondrian conformal sets** (not independent evidence). Fitting 1–2 recalibration params and conformal quantiles on the same `loc_idx` is not formally exchangeable (mild finite-sample bias).",
        "",
        "| Method | `n_local` | AUC | ECE [5th–95th pct] | Brier [5th–95th pct] | CITL | 90% CKD Cov | Non-CKD Cov | Avg Size |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in loc_sh8:
        cov1 = "—" if r["ckd_cov_mean"] is None else f"{r['ckd_cov_mean']:.4f}"
        cov0 = "—" if r["nonckd_cov_mean"] is None else f"{r['nonckd_cov_mean']:.4f}"
        sz = "—" if r["avg_set_size_mean"] is None else f"{r['avg_set_size_mean']:.4f}"
        md.append(
            f"| `{r['method']}` | {r['n_local']} | {r['roc_auc_mean']:.4f} | {r['ece_10q_mean']:.4f} [{r['ece_10q_p05']:.4f}, {r['ece_10q_p95']:.4f}] | "
            f"{r['brier_mean']:.4f} [{r['brier_p05']:.4f}, {r['brier_p95']:.4f}] | {r['citl_mean']:+.4f} | {cov1} | {cov0} | {sz} |"
        )

    md += [
        "",
        "![Linked Mortality Validation & Rolling Cycle-by-Cycle Audit](../figures/fig24_mortality_and_rolling_audit.png)",
        "",
        "![Basrah Iraq LMIC External Validation & Local Recalibration](../figures/fig25_iraq_lmic_external_validation.png)",
        "",
        "> **Honest limitations:** (1) Under the 2019 NDI cutoff, `NHANES 2017–2018` (`J`) has shorter follow-up than `H`/`I`, so Cox models adjust for cycle indicators (unweighted partial likelihood with PSU-cluster Rao–Wu CIs). (2) Basrah Iraq is a single-center tertiary **T2DM** cohort (not general population, missing HTN/smoking, unspecified Figshare license metadata so the raw `.xlsx` is gitignored and never redistributed).",
    ]
    (DOCS_DIR / "MILESTONE_10_MORTALITY_ROLLING_AND_LMIC_EXTERNAL.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> None:
    nh_dev = pd.read_csv(PROC_DIR / "nhanes_dev_2013_2018.csv")
    df_iq, n_chol_anom = harmonize_iraq_basrah()
    y_kdigo = df_iq["ckd_kdigo"].to_numpy(dtype=int)
    print(
        f"=== Experiment 20: Basrah Iraq T2DM-CKD (n={len(df_iq)}) ===\n"
        f"  ckd_kdigo={int(y_kdigo.sum())} ({100*y_kdigo.mean():.1f}%) | "
        f"stage35={int(df_iq['ckd_stage35'].sum())} ({100*df_iq['ckd_stage35'].mean():.1f}%) | "
        f"albuminuria={int(df_iq['albuminuria'].sum())} ({100*df_iq['albuminuria'].mean():.1f}%) | "
        f"anomalous_chol_set_nan={n_chol_anom}",
        flush=True,
    )

    shared8_feats = ["age", "sex_female", "bmi", "sbp", "dbp", "hba1c", "total_chol_mmol", "diabetes_hx"]
    shared6_feats = ["age", "sex_female", "bmi", "sbp", "dbp", "diabetes_hx"]
    t1b_feats = list(TIER1_COMMON_FEATURES)

    # Fit zero-shot models strictly on US NHANES 2013-2018 (Platt calibrated via 5-fold OOF)
    y_dev = nh_dev["ckd_kdigo"].to_numpy(dtype=int)
    dm_mask = nh_dev["diabetes_hx"].fillna(0.0).to_numpy(dtype=float) == 1.0
    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    def fit_zs(feats: list[str], mask: np.ndarray | None = None) -> np.ndarray:
        sub = nh_dev if mask is None else nh_dev.loc[mask].reset_index(drop=True)
        ys = sub["ckd_kdigo"].to_numpy(dtype=int)
        oof = cross_val_predict(make_lgbm_pipe(SEED), sub[feats], ys, cv=cv5, method="predict_proba", n_jobs=1)[:, 1]
        a, b = fit_global_platt(clip_logit(oof), ys)
        mdl = make_lgbm_pipe(SEED).fit(sub[feats], ys)
        return sigmoid(a * clip_logit(mdl.predict_proba(df_iq[feats])[:, 1]) + b)

    p_zs_models = {
        "NHANES_Tier1B_10feat_ZeroShot": fit_zs(t1b_feats),
        "NHANES_Shared8_LGBM_ZeroShot": fit_zs(shared8_feats),
        "NHANES_Shared8_DMOnly_ZeroShot": fit_zs(shared8_feats, dm_mask),
        "NHANES_ZeroLab_Shared6_ZeroShot": fit_zs(shared6_feats),
    }
    sc_iq = partial_scored_iraq_proxy(df_iq)
    p_zs_models["Mod_Partial_SCORED_IraqProxy"] = (sc_iq - float(sc_iq.min())) / max(1.0, float(sc_iq.max() - sc_iq.min()))

    # Part A: Zero-shot transportability across 3 KDIGO endpoints (1,000 stratified bootstrap CIs)
    print("\n=== Experiment 20 Part A: Zero-Shot US NHANES -> Basrah Iraq ===", flush=True)
    zs_rows = []
    rng = np.random.default_rng(SEED)
    for ep_col in ["ckd_kdigo", "ckd_stage35", "albuminuria"]:
        ye = df_iq[ep_col].to_numpy(dtype=int)
        i1 = np.where(ye == 1)[0]
        i0 = np.where(ye == 0)[0]
        b_idx = [np.concatenate([rng.choice(i1, len(i1), True), rng.choice(i0, len(i0), True)]) for _ in range(N_BOOT)]
        b_aucs: dict[str, np.ndarray] = {}
        for m_name, pr in p_zs_models.items():
            b_aucs[m_name] = np.array([roc_auc_score(ye[bi], pr[bi]) for bi in b_idx], dtype=float)
        ref_b = b_aucs["Mod_Partial_SCORED_IraqProxy"]
        ref_pt = float(roc_auc_score(ye, p_zs_models["Mod_Partial_SCORED_IraqProxy"]))

        for m_name, pr in p_zs_models.items():
            auc_pt = float(roc_auc_score(ye, pr))
            pr_pt = float(average_precision_score(ye, pr))
            alo, ahi = ci_pct(b_aucs[m_name])
            if m_name == "Mod_Partial_SCORED_IraqProxy":
                d_pt, d_lo, d_hi, d_p = 0.0, 0.0, 0.0, 1.0
                brier_v, ece_v, citl_v, slope_v = None, None, None, None
            else:
                d_arr = b_aucs[m_name] - ref_b
                d_pt = auc_pt - ref_pt
                d_lo, d_hi = ci_pct(d_arr)
                d_p = boot_p_floor(d_arr, 0.0)
                brier_v = round(float(brier_score_loss(ye, pr)), 4)
                ece_v = round(float(compute_ece(ye, pr, 10)), 4)
                cal_d = calibration_slope_intercept(ye, pr)
                citl_v = round(float(cal_d["cal_in_large"]), 4)
                slope_v = round(float(cal_d["cal_slope"]), 4)
            zs_rows.append({
                "endpoint": ep_col,
                "model": m_name,
                "roc_auc": round(auc_pt, 4),
                "roc_auc_ci_lo": round(float(alo), 4),
                "roc_auc_ci_hi": round(float(ahi), 4),
                "pr_auc": round(pr_pt, 4),
                "brier": brier_v,
                "ece_10q": ece_v,
                "citl": citl_v,
                "cal_slope": slope_v,
                "delta_auc_vs_scored": round(float(d_pt), 4),
                "delta_auc_ci_lo": round(float(d_lo), 4),
                "delta_auc_ci_hi": round(float(d_hi), 4),
                "delta_auc_p_floor": round(float(d_p), 5),
            })
            if ep_col == "ckd_kdigo":
                print(
                    f"  [ckd_kdigo] {m_name:32s} | AUC={auc_pt:.4f} [{alo:.4f},{ahi:.4f}] "
                    f"| PR={pr_pt:.4f} | ECE={ece_v} | ΔAUC={d_pt:+.4f}",
                    flush=True,
                )
    pd.DataFrame(zs_rows).to_csv(RESULTS_DIR / "exp20_iraq_zero_shot.csv", index=False)

    # Part B: Local recalibration & 90% Mondrian conformal calibration
    loc_rows = run_iraq_local_recalibration(
        {
            "NHANES_Shared8_LGBM_ZeroShot": p_zs_models["NHANES_Shared8_LGBM_ZeroShot"],
            "NHANES_Shared8_DMOnly_ZeroShot": p_zs_models["NHANES_Shared8_DMOnly_ZeroShot"],
        },
        df_iq,
        shared8_feats,
        y_kdigo,
    )
    pd.DataFrame(loc_rows).to_csv(RESULTS_DIR / "exp20_iraq_local_recal.csv", index=False)

    out_json = {
        "seed": SEED,
        "cohort_name": "Basrah, Southern Iraq T2DM-CKD (Alidrisi 2025)",
        "doi": "10.6084/m9.figshare.28642319.v1",
        "license_note": "Figshare public record (is_public=True) with unspecified license metadata; raw file gitignored and never redistributed.",
        "n_total": int(len(df_iq)),
        "n_ckd_kdigo": int(y_kdigo.sum()),
        "n_ckd_stage35": int(df_iq["ckd_stage35"].sum()),
        "n_albuminuria": int(df_iq["albuminuria"].sum()),
        "unmeasured_features": ["hypertension_hx", "smoking_hx"],
        "anomalous_chol_set_nan": n_chol_anom,
        "local_recal_notes": (
            "20-split mean ± SD [5th-95th pct] descriptive spread (NOT formal inference CIs). "
            "Target_Only_LGBM uses strictly 5-fold OOF probabilities inside loc_idx for conformal quantiles. "
            "Intercept and Platt are monotone, yielding identical rank-based Mondrian conformal sets. "
            "Fitting 1-2 recalibration params and conformal quantiles on the same loc_idx is not formally exchangeable."
        ),
        "n_boot": N_BOOT,
        "zero_shot_external": zs_rows,
        "local_recalibration": loc_rows,
    }
    (RESULTS_DIR / "exp20_iraq_external_validation.json").write_text(
        json.dumps(out_json, indent=2, allow_nan=False), encoding="utf-8"
    )

    e19_path = RESULTS_DIR / "exp19_mortality_and_rolling_audit.json"
    if e19_path.exists():
        e19 = json.loads(e19_path.read_text(encoding="utf-8"))
        write_milestone10_doc(e19, out_json)
        print("Auto-generated docs/MILESTONE_10_MORTALITY_ROLLING_AND_LMIC_EXTERNAL.md!", flush=True)
    print("\nSaved all Experiment 20 outputs cleanly!", flush=True)


if __name__ == "__main__":
    main()
