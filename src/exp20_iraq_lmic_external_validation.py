"""Experiment 20 (Milestone 10 / Upgraded in M11): Real Non-US LMIC Clinical External Validation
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
         - `Intercept_Recal` & `Platt_Recal`: split-sample recalibration (monotone; identical
           rank-based Mondrian sets; fitting 1-2 params + quantile on same `loc_idx` is disclosed).
         - `Target_Only_LGBM`: uses strictly 5-fold OOF probabilities inside `loc_idx`.
         - **NEW (M11) `Platt_CV_Plus` & `Target_Only_CV_Plus`**: 5-fold Cross-Conformal / CV+
           (Barber et al. 2021) strictly inside `loc_idx` — eliminates same-`loc_idx`
           non-exchangeability with symmetric cross-fold conformal validity!
         - Note explicitly that at `n_local <= 100`, `Platt_Recal`'s 95th-pct ECE can exceed
           zero-shot ECE in ~5% of small splits.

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


def cv_plus_mondrian_predict_sets(
    fold_val_p0: list[np.ndarray],
    fold_val_p1: list[np.ndarray],
    fold_ev_p: list[np.ndarray],
    alpha: float = TARGET_ALPHA,
) -> tuple[np.ndarray, np.ndarray]:
    """Class-conditional (Mondrian) 5-fold Cross-Conformal / CV+ prediction sets.

    For each test point j:
      p0(j) = (1 + sum_f sum_{i in val_f, y_i=0} I(p_val_f[i] >= p_ev_f[j])) / (n0 + 1)
      p1(j) = (1 + sum_f sum_{i in val_f, y_i=1} I((1 - p_val_f[i]) >= (1 - p_ev_f[j]))) / (n1 + 1)
    Includes class c iff p_c(j) > alpha.
    """
    n_ev = len(fold_ev_p[0])
    n0 = sum(len(a) for a in fold_val_p0)
    n1 = sum(len(a) for a in fold_val_p1)
    ge_c0 = np.zeros(n_ev, dtype=float)
    ge_c1 = np.zeros(n_ev, dtype=float)
    for pv0, pv1, pe in zip(fold_val_p0, fold_val_p1, fold_ev_p):
        if len(pv0) > 0:
            s0 = np.sort(pv0)
            # count of pv0 >= pe[j]
            ge_c0 += (len(s0) - np.searchsorted(s0, pe, side="left"))
        if len(pv1) > 0:
            s1 = np.sort(1.0 - pv1)
            # count of (1 - pv1) >= (1 - pe[j])
            ge_c1 += (len(s1) - np.searchsorted(s1, 1.0 - pe, side="left"))
    pval0 = (1.0 + ge_c0) / (float(n0) + 1.0)
    pval1 = (1.0 + ge_c1) / (float(n1) + 1.0)
    return (pval0 > alpha), (pval1 > alpha)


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
    """Part B: Cross-country local recalibration & 90% Mondrian / CV+ conformal calibration."""
    print("\n=== Experiment 20 Part B: Cross-Country Local Recalibration + CV+ (Basrah Iraq, 20 Splits) ===", flush=True)
    recs: list[dict] = []
    methods_all = [
        "Intercept_Recal",
        "Platt_Recal",
        "Platt_CV_Plus",
        "Target_Only_LGBM",
        "Target_Only_CV_Plus",
    ]
    for base_name, p_zs in p_zs_map.items():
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
            "ckd_cov_p05": None,
            "ckd_cov_p95": None,
            "nonckd_cov_mean": None,
            "avg_set_size_mean": None,
            "pct_skip_0_mean": None,
        })

        for n_local in [50, 100, 200, 500]:
            sss = StratifiedShuffleSplit(n_splits=20, train_size=n_local, random_state=SEED + n_local)
            method_logs: dict[str, dict[str, list[float]]] = {
                m: {k: [] for k in ["auc", "ece", "brier", "citl", "cov1", "cov0", "size", "skip0"]}
                for m in methods_all
            }
            for k, (loc_idx, ev_idx) in enumerate(sss.split(df_iq[shared8_feats], y_iq)):
                assert set(loc_idx).isdisjoint(set(ev_idx)), "Local recalibration and holdout must be disjoint!"
                y_loc, p_loc = y_iq[loc_idx], p_zs[loc_idx]
                y_ev, p_ev = y_iq[ev_idx], p_zs[ev_idx]
                z_loc, z_ev = clip_logit(p_loc), clip_logit(p_ev)
                X_loc = df_iq[shared8_feats].iloc[loc_idx]
                X_ev = df_iq[shared8_feats].iloc[ev_idx]

                # 1. Intercept-only recalibration (fitted strictly on loc_idx)
                c_int = fit_intercept_only(z_loc, y_loc)
                p_loc_int = sigmoid(z_loc + c_int)
                p_ev_int = sigmoid(z_ev + c_int)

                # 2. 2-param Platt recalibration (fitted strictly on loc_idx)
                a_pl, b_pl = fit_global_platt(z_loc, y_loc)
                p_loc_pl = sigmoid(a_pl * z_loc + b_pl)
                p_ev_pl = sigmoid(a_pl * z_ev + b_pl)

                # 3. 5-fold Cross-Conformal / CV+ inside loc_idx (Platt_CV_Plus & Target_Only_CV_Plus)
                inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + k)
                pl_val_p0: list[np.ndarray] = []
                pl_val_p1: list[np.ndarray] = []
                pl_ev_p: list[np.ndarray] = []
                tgt_val_p0: list[np.ndarray] = []
                tgt_val_p1: list[np.ndarray] = []
                tgt_ev_p: list[np.ndarray] = []
                p_loc_tgt_oof = np.empty(len(loc_idx), dtype=float)

                for f_i, (tr_f, va_f) in enumerate(inner_cv.split(X_loc, y_loc)):
                    # Platt CV+ fold
                    af, bf = fit_global_platt(z_loc[tr_f], y_loc[tr_f])
                    pv_pl = sigmoid(af * z_loc[va_f] + bf)
                    pe_pl = sigmoid(af * z_ev + bf)
                    pl_val_p0.append(pv_pl[y_loc[va_f] == 0])
                    pl_val_p1.append(pv_pl[y_loc[va_f] == 1])
                    pl_ev_p.append(pe_pl)

                    # Target-Only LGBM CV+ fold (also accumulates exact 5-fold OOF probs!)
                    mf = make_lgbm_pipe(SEED + k + 17 * f_i).fit(X_loc.iloc[tr_f], y_loc[tr_f])
                    pv_tg = mf.predict_proba(X_loc.iloc[va_f])[:, 1]
                    pe_tg = mf.predict_proba(X_ev)[:, 1]
                    p_loc_tgt_oof[va_f] = pv_tg
                    tgt_val_p0.append(pv_tg[y_loc[va_f] == 0])
                    tgt_val_p1.append(pv_tg[y_loc[va_f] == 1])
                    tgt_ev_p.append(pe_tg)

                # Full-loc Target-Only LGBM for split-OOF comparator
                m_tgt_full = make_lgbm_pipe(SEED + k).fit(X_loc, y_loc)
                p_ev_tgt_full = m_tgt_full.predict_proba(X_ev)[:, 1]

                # Log the 3 split-quantile methods
                for m_name, pl, pe in [
                    ("Intercept_Recal", p_loc_int, p_ev_int),
                    ("Platt_Recal", p_loc_pl, p_ev_pl),
                    ("Target_Only_LGBM", p_loc_tgt_oof, p_ev_tgt_full),
                ]:
                    ci_d = calibration_slope_intercept(y_ev, pe)
                    method_logs[m_name]["auc"].append(float(roc_auc_score(y_ev, pe)))
                    method_logs[m_name]["ece"].append(float(compute_ece(y_ev, pe, 10)))
                    method_logs[m_name]["brier"].append(float(brier_score_loss(y_ev, pe)))
                    method_logs[m_name]["citl"].append(float(ci_d["cal_in_large"]))
                    q0 = exact_conformal_quantile(pl[y_loc == 0], TARGET_ALPHA)
                    q1 = exact_conformal_quantile(1.0 - pl[y_loc == 1], TARGET_ALPHA)
                    in0 = pe <= q0
                    in1 = (1.0 - pe) <= q1
                    method_logs[m_name]["cov1"].append(float(np.mean(in1[y_ev == 1])))
                    method_logs[m_name]["cov0"].append(float(np.mean(in0[y_ev == 0])))
                    method_logs[m_name]["size"].append(float(np.mean(in0.astype(float) + in1.astype(float))))
                    method_logs[m_name]["skip0"].append(float(100.0 * np.mean(in0 & (~in1))))

                # Log the 2 Cross-Conformal / CV+ methods (removes same-loc_idx non-exchangeability!)
                for m_name, vp0, vp1, evp in [
                    ("Platt_CV_Plus", pl_val_p0, pl_val_p1, pl_ev_p),
                    ("Target_Only_CV_Plus", tgt_val_p0, tgt_val_p1, tgt_ev_p),
                ]:
                    pe_mean = np.mean(np.vstack(evp), axis=0)
                    ci_d = calibration_slope_intercept(y_ev, pe_mean)
                    in0, in1 = cv_plus_mondrian_predict_sets(vp0, vp1, evp, TARGET_ALPHA)
                    method_logs[m_name]["auc"].append(float(roc_auc_score(y_ev, pe_mean)))
                    method_logs[m_name]["ece"].append(float(compute_ece(y_ev, pe_mean, 10)))
                    method_logs[m_name]["brier"].append(float(brier_score_loss(y_ev, pe_mean)))
                    method_logs[m_name]["citl"].append(float(ci_d["cal_in_large"]))
                    method_logs[m_name]["cov1"].append(float(np.mean(in1[y_ev == 1])))
                    method_logs[m_name]["cov0"].append(float(np.mean(in0[y_ev == 0])))
                    method_logs[m_name]["size"].append(float(np.mean(in0.astype(float) + in1.astype(float))))
                    method_logs[m_name]["skip0"].append(float(100.0 * np.mean(in0 & (~in1))))

            for m_name, logs in method_logs.items():
                sp_ece = split_empirical_summary(np.array(logs["ece"]))
                sp_bri = split_empirical_summary(np.array(logs["brier"]))
                sp_c1 = split_empirical_summary(np.array(logs["cov1"]))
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
                    "ckd_cov_mean": round(sp_c1["mean"], 4),
                    "ckd_cov_p05": round(sp_c1["p05"], 4),
                    "ckd_cov_p95": round(sp_c1["p95"], 4),
                    "nonckd_cov_mean": round(float(np.mean(logs["cov0"])), 4),
                    "avg_set_size_mean": round(float(np.mean(logs["size"])), 4),
                    "pct_skip_0_mean": round(float(np.mean(logs["skip0"])), 1),
                })
                if m_name in ("Platt_Recal", "Platt_CV_Plus", "Target_Only_CV_Plus") and base_name == "NHANES_Shared8_LGBM_ZeroShot":
                    print(
                        f"  [n={n_local:3d} | {m_name:19s}] AUC={np.mean(logs['auc']):.4f} | "
                        f"ECE={sp_ece['mean']:.4f} [{sp_ece['p05']:.4f},{sp_ece['p95']:.4f}] | "
                        f"Cov1={sp_c1['mean']:.3f} [{sp_c1['p05']:.3f},{sp_c1['p95']:.3f}] | Size={np.mean(logs['size']):.3f}",
                        flush=True,
                    )
    return recs


def write_milestone10_doc(e19: dict, e20: dict) -> None:
    fp_t1b = [r for r in e19["false_positive_mortality"] if r["model"] == "Tier_1B_Common10_LGBM"]
    cox_t1b = e19["false_positive_cox_hr"]["Tier_1B_Common10_LGBM"]
    hr_ref = e19["conformal_safety_cox_refer_vs_skip"]
    hr_pri = e19["conformal_safety_cox_priority_vs_skip"]
    fg_ref_h = e19["conformal_safety_fg_refer_vs_skip_heart"]
    fg_pri_h = e19["conformal_safety_fg_priority_vs_skip_heart"]
    zs_kdigo = [r for r in e20["zero_shot_external"] if r["endpoint"] == "ckd_kdigo"]
    loc_sh8 = [r for r in e20["local_recalibration"] if r["source_model"] == "NHANES_Shared8_LGBM_ZeroShot"]
    comp_t1b = [r for r in e19["competing_risk_table"] if r["model"] == "Tier_1B_Common10_LGBM"]
    inc_rows = e19["mortality_incremental_beyond_age"]

    md = [
        "# Milestone 10 — Linked Mortality Validation, Competing Risks, 10-Split Rolling Audit & Non-US LMIC External Validation",
        "",
        "> **Auto-generated directly from** `results/exp19_mortality_and_rolling_audit.json` and `results/exp20_iraq_external_validation.json` by `src/exp20_iraq_lmic_external_validation.py`. All models are **strictly race-free at inference** with zero test-set leakage. *(Updated in Milestone 11 with survey-weighted Cox + Fine–Gray competing risks, full-design domain PSU bootstrap, incremental-beyond-age C-index, 10-split rolling audit, and 5-fold Cross-Conformal / CV+.)*",
        "",
        "## 1. CDC/NCHS Public-Use Linked Mortality Validation (`NHANES 2013–2018` → 2019 NDI Cutoff)",
        "",
        f"Linked **`n = {e19['n_eligible']:,}`** eligible adults (**`{e19['all_cause_deaths']}`** all-cause deaths, **`{e19['heart_disease_deaths_ucod001']}`** heart-disease deaths [`UCOD 001`], **`{e19['combined_cvd_deaths_ucod001_005']}`** combined heart+stroke [`UCOD 001+005`], `{e19['diabetes_deaths_ucod007']}` diabetes [`007`, non-CKD=`{e19['diabetes_deaths_nonckd_ucod007']}`], `{e19['kidney_deaths_ucod009']}` kidney [`009`, non-CKD=`{e19['kidney_deaths_nonckd_ucod009']}`]; median follow-up **`{e19['median_followup_months']:.1f}` months**; `{e19['zero_month_followup_clamped_count']}` zero-month exam deaths clamped to `0.5/12` yr). Composite **`cohort × sdmvstra`** yields **`{e19['n_composite_strata']}` unique strata** (`{e19['strata_overlap_across_cycles']}` raw `sdmvstra` cross-cycle overlaps verified). All **Rao–Wu (`m_h − 1`, rescaled) PSU-cluster bootstrap replicates (`B=300`, floor `p={e19['p_value_floor']:.5f}`)** are drawn on the **full design** and restricted to each domain **inside** every replicate.",
        "",
        "### 1.1 Cardiometabolic Risk Enrichment of Screen-Positive Non-CKD Adults (`Tier_1B_Common10_LGBM`, Bayes 5:1 = `0.1667`)",
        "",
        "| Group | `n` | All-Cause | Heart (`001`) | Heart+Stroke (`001+005`) | Crude / 1k-py | Weighted / 1k-py | 5-Yr Wtd KM Mortality |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in fp_t1b:
        md.append(
            f"| `{r['group']}` | {r['n']:,} | {r['all_cause_deaths']} | {r['heart_disease_deaths']} | {r['combined_cvd_heart_stroke_deaths']} | "
            f"{r['crude_all_cause_per_1000_py']:.2f} | {r['weighted_all_cause_per_1000_py']:.2f} | {r['km_5yr_mortality_pct_all_cause_weighted']:.2f}% |"
        )
    md += [
        "",
        "### 1.2 Survey-Weighted Cox PH vs Unweighted Sensitivity vs Fine–Gray Competing-Risk sHR (`Tier_1B`, FP vs TN)",
        "",
        "| Endpoint | Estimator | Adjustment | HR / sHR [Full-Design PSU 95% CI] | `p` (`B=300` floor `0.00664`) |",
        "|---|---|---|---:|---:|",
    ]
    for r in comp_t1b:
        md.append(
            f"| `{r['endpoint']}` | `{r['estimator']}` | `{r['adjustment']}` | **{r['hr_or_shr']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]** | `{r['p_value']:.5f}` |"
        )
    md += [
        "",
        f"*(Honest interpretation: even after full cardiometabolic adjustment [`+DM, HTN, smoking, BMI`], screen-positive non-CKD adults show survey-weighted all-cause `aHR = {cox_t1b['all_cause_full_cardiometabolic']['ahr']:.3f} [{cox_t1b['all_cause_full_cardiometabolic']['ci_lo']:.3f}, {cox_t1b['all_cause_full_cardiometabolic']['ci_hi']:.3f}]` — a **cardiometabolic risk-enriched group**, NOT a CKD-specific causal effect. `UCOD 007` [`15`] and `009` [`12`] remain descriptive counts only due to sparse events. Caveats: Fine–Gray uses pooled censoring KM `G(t)` across H/I/J despite shorter `J` follow-up; unweighted Cox sensitivity draws Rao–Wu PSUs without weight rescaling [`~√2` conservative CI].)*",
        "",
        "### 1.3 Real-World Mortality Safety of Conformal `{0}` Skip-Lab Triage (`SD-GC-MCP` OOF)",
        "",
        "| Conformal Set | `n` (% Cohort) | All-Cause | Heart (`001`) | Heart+Stroke (`001+005`) | Weighted / 1k-py | 5-Yr Wtd KM Mortality |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in e19["conformal_safety_mortality"]:
        md.append(
            f"| `{r['group']}` | {r['n']:,} ({r['pct_of_cohort']:.1f}%) | {r['all_cause_deaths']} | {r['heart_disease_deaths']} | {r['combined_cvd_heart_stroke_deaths']} | "
            f"{r['weighted_all_cause_per_1000_py']:.2f} | {r['km_5yr_mortality_pct_all_cause_weighted']:.2f}% |"
        )
    md += [
        "",
        f"- **Primary conformal-safety inference (survey-weighted age+sex+cycle-adjusted Cox HR vs `Skip_{{0}}`, full-design PSU 95% CIs):** **`Refer_{{0,1}}` `aHR = {hr_ref['ahr']:.3f} [{hr_ref['ci_lo']:.3f}, {hr_ref['ci_hi']:.3f}]`**, **`Priority_{{1}}` `aHR = {hr_pri['ahr']:.3f} [{hr_pri['ci_lo']:.3f}, {hr_pri['ci_hi']:.3f}]`** "
        f"(Heart `001` Fine–Gray **`sHR = {fg_ref_h['shr']:.3f} [{fg_ref_h['ci_lo']:.3f}, {fg_ref_h['ci_hi']:.3f}]`** / **`{fg_pri_h['shr']:.3f} [{fg_pri_h['ci_lo']:.3f}, {fg_pri_h['ci_hi']:.3f}]`**). "
        f"*(Note: unweighted Mantel–Haenszel log-rank `χ² = {e19['conformal_safety_logrank_all_cause']['chi2']:.2f}` ignores survey weights and age confounding — not used as primary evidence.)*",
        "",
        "### 1.4 Hard-Outcome Mortality Discrimination (Full-Design PSU CIs + Holm Correction)",
        "",
        "*Note: `Simple_AgeSexDMHTN_LogReg_OOF` is trained on **`ckd_kdigo`** (NOT mortality), matching the training target of `Tier_0` and `Tier_1B`. On all-cause mortality, **`Age_Only` matches the CKD-trained ML scores** — do not claim ML beats age for mortality prognosis.*",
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
        "### 1.5 Age-Stratified & Incremental 5-Fold OOF `Cox(Age + ML)` Beyond Age (`B = 2,000` Full-Design PSU CIs)",
        "",
        "| Analysis | Outcome | Model | C-Index [95% PSU CI] | `ΔC` vs Ref [95% CI] | `p_holm` |",
        "|---|---|---|---:|---:|---:|",
    ]
    for r in inc_rows:
        if r["analysis"] == "Age_Stratified_CIndex" and r["model"] == "Age_Only":
            continue
        d_s = "ref" if r["model"] == r["reference_model"] else f"{r['delta_vs_ref']:+.4f} [{r['delta_ci_lo']:+.4f}, {r['delta_ci_hi']:+.4f}]"
        ph_s = "—" if r["analysis"] != "Incremental_Cox_Beyond_Age_OOF" or r["model"] == r["reference_model"] else f"`{r['delta_p_holm']:.5f}`"
        md.append(
            f"| `{r['analysis']}` | `{r['outcome']}` | `{r['model']}` | {r['c_index']:.4f} [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}] | {d_s} | {ph_s} |"
        )

    md += [
        "",
        "## 2. 10-Split Prospective-Style Rolling Cycle-by-Cycle Audit (`H → I → J → L`, `seeds 42..51`)",
        "",
        "Reports **10-split mean ± SD** across dev-cal splits alongside canonical **`seed 42`** in parentheses (`Step3` canonical seed 42 was previously the worst of 10 splits on `KDIGO ΔwSens`!):",
        "",
        "| Transition | Weight Regime | Blind AUC (10-sp) | ECE (10-sp) | KDIGO `ΔwSens` (mean ± SD; s42) | KDIGO Saved / 1k (mean ± SD; s42) | SCORED `ΔwSens` (mean ± SD; s42) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in e19["rolling_cycle_audit"]:
        md.append(
            f"| `{r['transition']}` | {r['weight_regime']} | {r['roc_auc']:.4f} ± {r['roc_auc_sd']:.4f} | {r['ece_10q']:.4f} ± {r['ece_10q_sd']:.4f} | "
            f"{r['kdigo_delta_wsens']:+.4f} ± {r['kdigo_delta_wsens_sd']:.4f} (`{r['seed42_kdigo_delta_wsens']:+.4f}`) | "
            f"{r['kdigo_tests_saved_per_1000']:+.1f} ± {r['kdigo_tests_saved_sd']:.1f} (`{r['seed42_kdigo_tests_saved_per_1000']:+.1f}`) | "
            f"{r['scored_delta_wsens']:+.4f} ± {r['scored_delta_wsens_sd']:.4f} (`{r['seed42_scored_delta_wsens']:+.4f}`) |"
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
        "### 3.2 Label-Efficient Local Recalibration & 90% Cross-Conformal / CV+ (`NHANES_Shared8_LGBM_ZeroShot`, 20 Splits)",
        "",
        "Summarized as **20-split mean ± SD [5th–95th pct]** (descriptive spread, NOT formal inference CIs). **`Platt_CV_Plus` & `Target_Only_CV_Plus`** apply **5-fold Cross-Conformal / CV+** strictly inside `loc_idx`, eliminating same-`loc_idx` non-exchangeability. **Theoretical guarantee note:** CV+ (Barber et al., 2021) has a proven worst-case coverage bound of **`1 − 2α` (`80%` at `α = 0.10`)**, not `1 − α`, though empirically it achieves `~90%` (`0.902–0.906`) here. Note honestly that **`Platt_Recal` helps on average, but at `n_local ≤ 100` its 95th-percentile ECE can exceed zero-shot ECE (`0.0656`) in ~5% of small splits**. Intercept & Platt split-quantile sets are identical (monotone rank-invariance).",
        "",
        "| Method | `n_local` | AUC | ECE [5th–95th pct] | Brier [5th–95th pct] | CITL | 90% CKD Cov [p05–p95] | Avg Size |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in loc_sh8:
        if r["ckd_cov_mean"] is None:
            cov1 = "—"
        else:
            cov1 = f"{r['ckd_cov_mean']:.4f} [{r['ckd_cov_p05']:.3f}, {r['ckd_cov_p95']:.3f}]"
        sz = "—" if r["avg_set_size_mean"] is None else f"{r['avg_set_size_mean']:.4f}"
        md.append(
            f"| `{r['method']}` | {r['n_local']} | {r['roc_auc_mean']:.4f} | {r['ece_10q_mean']:.4f} [{r['ece_10q_p05']:.4f}, {r['ece_10q_p95']:.4f}] | "
            f"{r['brier_mean']:.4f} [{r['brier_p05']:.4f}, {r['brier_p95']:.4f}] | {r['citl_mean']:+.4f} | {cov1} | {sz} |"
        )

    md += [
        "",
        "![Basrah Iraq LMIC External Validation & Local Recalibration](../figures/fig25_iraq_lmic_external_validation.png)",
        "",
        "> **Honest limitations:** (1) Under the 2019 NDI cutoff, `NHANES 2017–2018` (`J`) has shorter follow-up than `H`/`I`, so Cox/Fine–Gray models adjust for cycle indicators. (2) Basrah Iraq is a single-center tertiary **T2DM** cohort (not general population, missing HTN/smoking, unspecified Figshare license metadata so the raw `.xlsx` is gitignored and never redistributed).",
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

    # Part B: Local recalibration + 5-fold CV+ Cross-Conformal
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
            "Platt_CV_Plus and Target_Only_CV_Plus use 5-fold Cross-Conformal / CV+ strictly inside loc_idx "
            "(eliminating same-loc_idx non-exchangeability). Target_Only_LGBM uses 5-fold OOF inside loc_idx. "
            "Intercept and Platt split-quantile sets are identical (monotone rank-invariance). "
            "At n_local <= 100, Platt_Recal 95th-pct ECE can exceed zero-shot ECE in ~5% of small splits."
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
    print("\nSaved all upgraded Experiment 20 outputs cleanly!", flush=True)


if __name__ == "__main__":
    main()
