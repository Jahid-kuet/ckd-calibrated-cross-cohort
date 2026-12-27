"""Experiment 19 (Milestone 10): CDC/NCHS Public-Use Linked Mortality Validation
& Prospective-Style Rolling Cycle-by-Cycle Audit (H -> I -> J -> L).

Strictly RACE-FREE at inference across all models (`TIER1_COMMON_FEATURES` & `Tier_0`).

Part A — Hard-Outcome Mortality Linkage (`NHANES 2013-2018` -> 2019 NDI cutoff):
         Strictly out-of-fold (5-fold StratifiedKFold) calibrated predictions for
         `Tier_1B_Common10_LGBM`, `Tier_0_ZeroLab_LGBM`, and `SD_AgeClass_GC_MCP`
         (inner 80/20 fit/cal per outer fold — ZERO in-sample leakage!).
         - A.1: Prognostic validity of screen-positive "false positives"
                (ckd_kdigo==0 & p >= 0.1667 vs TN_NonCKD_ScreenNeg) for all-cause & CVD
                mortality via exact Mantel-Haenszel log-rank & age+sex(+cycle)-adjusted
                Cox PH (300 stratified bootstrap 95% CIs, (k+1)/(B+1) p-value floor).
         - A.2: Real-world clinical safety of conformal `{0}` Skip-Lab triage
                (`{0}` vs `{0,1}` vs `{1}`) — mortality rates per 1,000 person-years,
                exact log-rank, and age+sex+cycle-adjusted Cox HR.
         - A.3: Hard-outcome mortality discrimination (Harrell's C-index, 300 bootstrap
                CIs, paired ΔC vs Mod_Partial_SCORED_2007).
         Note: zero-month exam deaths (`PERMTH_EXM == 0`) are clamped to 0.5/12 yr.
Part B — Prospective-Style Rolling Cycle-by-Cycle Audit (`H -> I -> J -> L`):
         3 strictly chronological forward transitions separating constant-`WTMEC2YR`
         multi-year shift (`H->I`, `H+I->J`) from the post-COVID / `WTPH2YR` transition
         (`H+I+J->L`).

Outputs:
  - results/exp19_mortality_false_positives.csv
  - results/exp19_mortality_conformal_safety.csv
  - results/exp19_mortality_cindex.csv
  - results/exp19_rolling_cycle_audit.csv
  - results/exp19_mortality_and_rolling_audit.json
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit, cross_val_predict

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp17_core5_publication_rigor import (  # noqa: E402
    ci_pct,
    load_biopro_adult_targets,
    make_lgbm_pipe,
    post_stratify_vector,
)
from exp18_survey_weighted_conformal_and_test_budget import (  # noqa: E402
    fit_weighted_group_quantiles,
    weighted_budget_metrics,
    weighted_conformal_metrics,
    weighted_sens_threshold,
    weighted_topk_threshold,
)
from exp4_multicalibration_fairness import RACE_LABELS, age_band_arr, fit_global_platt  # noqa: E402
from exp8_clinical_baselines_and_survey_weights import (  # noqa: E402
    compute_bang_scored_2007,
    compute_kdigo_screening_rule,
)
from harmonize import TIER1_COMMON_FEATURES  # noqa: E402
from metrics_utils import clip_logit, compute_ece, sigmoid  # noqa: E402
from survival_utils import (  # noqa: E402
    PenalizedCoxPH,
    harrell_c_index,
    kaplan_meier,
    km_eval_step,
    logrank_test_multigroup,
)

warnings.filterwarnings("ignore")

RAW_MORT_DIR = ROOT / "data" / "raw" / "nhanes_linked_mortality"
PROC_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
BAYES_5TO1 = 1.0 / 6.0  # 0.1667
N_BOOT = 300
TARGET_ALPHA = 0.10


def boot_p_floor(samples: np.ndarray, null_val: float = 0.0) -> float:
    arr = np.asarray(samples, dtype=float)
    b = len(arr)
    p_hi = (float(np.sum(arr >= null_val)) + 1.0) / (b + 1.0)
    p_lo = (float(np.sum(arr <= null_val)) + 1.0) / (b + 1.0)
    return float(min(1.0, 2.0 * min(p_hi, p_lo)))


def load_linked_mortality() -> pd.DataFrame:
    col_specs = [(0, 6), (14, 15), (15, 16), (16, 19), (42, 45), (45, 48)]
    names = ["SEQN", "ELIGSTAT", "MORTSTAT", "UCOD_LEADING", "PERMTH_INT", "PERMTH_EXM"]
    parts = []
    for fn in [
        "NHANES_2013_2014_MORT_2019_PUBLIC.dat",
        "NHANES_2015_2016_MORT_2019_PUBLIC.dat",
        "NHANES_2017_2018_MORT_2019_PUBLIC.dat",
    ]:
        parts.append(pd.read_fwf(RAW_MORT_DIR / fn, colspecs=col_specs, names=names, na_values=["."]))
    df_m = pd.concat(parts, ignore_index=True)
    df_m["SEQN"] = pd.to_numeric(df_m["SEQN"], errors="coerce").astype("Int64")
    return df_m


def group_mortality_stats(
    mask: np.ndarray,
    time_yr: np.ndarray,
    event: np.ndarray,
    cvd_event: np.ndarray,
    weights: np.ndarray,
    label: str,
) -> dict:
    t = time_yr[mask]
    e = event[mask]
    ec = cvd_event[mask]
    w = weights[mask]
    py = float(np.sum(t))
    w_py = float(np.sum(w * t))
    ut, sv = kaplan_meier(t, e)
    s5 = float(km_eval_step(ut, sv, np.array([5.0]))[0])
    ut_c, sv_c = kaplan_meier(t, ec)
    s5_c = float(km_eval_step(ut_c, sv_c, np.array([5.0]))[0])
    return {
        "group": label,
        "n": int(np.sum(mask)),
        "all_cause_deaths": int(np.sum(e)),
        "cvd_deaths": int(np.sum(ec)),
        "person_years": round(py, 1),
        "crude_all_cause_per_1000_py": round(1000.0 * float(np.sum(e)) / max(py, 1e-6), 2),
        "weighted_all_cause_per_1000_py": round(1000.0 * float(np.sum(w * e)) / max(w_py, 1e-6), 2),
        "crude_cvd_per_1000_py": round(1000.0 * float(np.sum(ec)) / max(py, 1e-6), 2),
        "weighted_cvd_per_1000_py": round(1000.0 * float(np.sum(w * ec)) / max(w_py, 1e-6), 2),
        "km_5yr_survival_all_cause": round(s5, 4),
        "km_5yr_mortality_pct_all_cause": round(100.0 * (1.0 - s5), 2),
        "km_5yr_mortality_pct_cvd": round(100.0 * (1.0 - s5_c), 2),
    }


def cox_hr_with_boot(
    X: np.ndarray,
    time_yr: np.ndarray,
    event: np.ndarray,
    col_idx: int = 0,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict[str, float]:
    """Fit penalized Cox PH (l2=1e-4) and return aHR [95% stratified boot CI] + floor p."""
    if int(np.sum(event)) < 10:
        return {"ahr": 1.0, "ci_lo": 1.0, "ci_hi": 1.0, "p_value": 1.0}
    m0 = PenalizedCoxPH(l2=1e-4).fit(X, time_yr, event)
    b0 = float(m0.coef_[col_idx])
    rng = np.random.default_rng(seed)
    idx_e1 = np.where(event == 1)[0]
    idx_e0 = np.where(event == 0)[0]
    betas = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        bi = np.concatenate([
            rng.choice(idx_e1, size=len(idx_e1), replace=True),
            rng.choice(idx_e0, size=len(idx_e0), replace=True),
        ])
        mb = PenalizedCoxPH(l2=1e-4).fit(X[bi], time_yr[bi], event[bi])
        betas[b] = float(mb.coef_[col_idx])
    lo, hi = ci_pct(betas)
    return {
        "ahr": round(float(np.exp(b0)), 3),
        "ci_lo": round(float(np.exp(lo)), 3),
        "ci_hi": round(float(np.exp(hi)), 3),
        "p_value": round(boot_p_floor(betas, 0.0), 5),
    }


def downsample_km_curve(time_yr: np.ndarray, event: np.ndarray, grid: np.ndarray) -> list[dict[str, float]]:
    ut, sv = kaplan_meier(time_yr, event)
    vals = km_eval_step(ut, sv, grid)
    return [{"t_yr": round(float(t), 2), "surv": round(float(s), 4)} for t, s in zip(grid, vals)]


def main() -> None:
    nh_dev = pd.read_csv(PROC_DIR / "nhanes_dev_2013_2018.csv")
    nh_l = pd.read_csv(PROC_DIR / "nhanes_2021_2023.csv")
    df_mort = load_linked_mortality()

    t0_feats = ["age", "sex_female", "bmi", "sbp", "dbp", "diabetes_hx", "hypertension_hx", "smoking_hx"]
    t1b_feats = list(TIER1_COMMON_FEATURES)

    # ------------------------------------------------------------------
    # PART A: CDC/NCHS Public-Use Linked Mortality Validation (2013-2018)
    # ------------------------------------------------------------------
    print("=== Experiment 19 Part A: CDC/NCHS Linked Mortality Validation (NHANES 2013-2018) ===", flush=True)
    mrg = nh_dev.merge(df_mort, left_on="patient_id", right_on="SEQN", how="left")
    elig = mrg[(mrg["ELIGSTAT"] == 1) & mrg["PERMTH_EXM"].notna() & (mrg["PERMTH_EXM"] >= 0)].copy().reset_index(drop=True)

    y_ckd = elig["ckd_kdigo"].to_numpy(dtype=int)
    w_elig = elig["wtmec2yr"].to_numpy(dtype=float) / 3.0
    ab_elig = age_band_arr(elig["age"].to_numpy(dtype=float))
    age_s = (elig["age"].to_numpy(dtype=float) - 50.0) / 10.0
    sex_f = elig["sex_female"].to_numpy(dtype=float)
    coh_i = (elig["cohort"] == "NHANES_I").to_numpy(dtype=float)
    coh_j = (elig["cohort"] == "NHANES_J").to_numpy(dtype=float)
    mort_all = (elig["MORTSTAT"] == 1).to_numpy(dtype=int)
    mort_cvd = ((elig["MORTSTAT"] == 1) & (elig["UCOD_LEADING"] == 1)).to_numpy(dtype=int)
    permth = elig["PERMTH_EXM"].to_numpy(dtype=float)
    zero_m_count = int(np.sum(permth == 0))
    time_yr = np.maximum(permth, 0.5) / 12.0
    print(
        f"  Eligible n={len(elig)} / {len(nh_dev)} ({100*len(elig)/len(nh_dev):.2f}%) | "
        f"All-cause deaths={int(mort_all.sum())} | CVD deaths={int(mort_cvd.sum())} | "
        f"Median FU={float(np.median(permth)):.1f} mo | Zero-mo clamped={zero_m_count}",
        flush=True,
    )

    # Strictly out-of-fold (5-fold StratifiedKFold) calibrated predictions & SD-GC-MCP sets
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_p_1b = np.empty(len(elig), dtype=float)
    oof_p_0 = np.empty(len(elig), dtype=float)
    oof_in0 = np.zeros(len(elig), dtype=bool)
    oof_in1 = np.zeros(len(elig), dtype=bool)
    for k, (tr_idx, va_idx) in enumerate(skf.split(elig[t1b_feats], y_ckd)):
        inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + k)
        # Inner 80/20 split inside tr_idx so conformal quantiles are strictly out-of-fold!
        sss_in = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED + k)
        fi_rel, ci_rel = next(sss_in.split(tr_idx, y_ckd[tr_idx]))
        fi_i = tr_idx[fi_rel]
        ci_i = tr_idx[ci_rel]

        # Tier 1B: fit Platt on inner fi_i OOF, conformal on inner ci_i, predict va_idx
        oof_in_1b = cross_val_predict(make_lgbm_pipe(SEED + k), elig[t1b_feats].iloc[fi_i], y_ckd[fi_i], cv=inner_cv, method="predict_proba", n_jobs=1)[:, 1]
        a1, b1 = fit_global_platt(clip_logit(oof_in_1b), y_ckd[fi_i])
        m1 = make_lgbm_pipe(SEED + k).fit(elig[t1b_feats].iloc[fi_i], y_ckd[fi_i])
        p_ci_1b = sigmoid(a1 * clip_logit(m1.predict_proba(elig[t1b_feats].iloc[ci_i])[:, 1]) + b1)
        p_va_1b = sigmoid(a1 * clip_logit(m1.predict_proba(elig[t1b_feats].iloc[va_idx])[:, 1]) + b1)
        oof_p_1b[va_idx] = p_va_1b

        q0_m, q1_m, _ = fit_weighted_group_quantiles(y_ckd[ci_i], p_ci_1b, ab_elig[ci_i], w_elig[ci_i], TARGET_ALPHA)
        oof_in0[va_idx] = p_va_1b <= np.array([q0_m[g] for g in ab_elig[va_idx]])
        oof_in1[va_idx] = (1.0 - p_va_1b) <= np.array([q1_m[g] for g in ab_elig[va_idx]])

        # Tier 0 Zero-Lab: strictly out-of-fold
        oof_in_0 = cross_val_predict(make_lgbm_pipe(SEED + k), elig[t0_feats].iloc[fi_i], y_ckd[fi_i], cv=inner_cv, method="predict_proba", n_jobs=1)[:, 1]
        a0, b0 = fit_global_platt(clip_logit(oof_in_0), y_ckd[fi_i])
        m0 = make_lgbm_pipe(SEED + k).fit(elig[t0_feats].iloc[fi_i], y_ckd[fi_i])
        oof_p_0[va_idx] = sigmoid(a0 * clip_logit(m0.predict_proba(elig[t0_feats].iloc[va_idx])[:, 1]) + b0)

    sc_elig = compute_bang_scored_2007(elig)
    print(f"  OOF CKD ROC-AUC: Tier 1B={roc_auc_score(y_ckd, oof_p_1b):.4f} | Tier 0={roc_auc_score(y_ckd, oof_p_0):.4f}", flush=True)

    # A.1: False-positive prognostic validity (all-cause & CVD mortality)
    fp_rows = []
    km_grid = np.linspace(0.0, 6.0, 25)
    km_curves_fp: dict[str, list[dict[str, float]]] = {}
    fp_cox_results: dict[str, dict] = {}
    logrank_fp: dict[str, dict] = {}

    for m_lbl, oof_p in [("Tier_1B_Common10_LGBM", oof_p_1b), ("Tier_0_ZeroLab_LGBM", oof_p_0)]:
        sp = oof_p >= BAYES_5TO1
        masks = [
            ("TN_NonCKD_ScreenNeg", (y_ckd == 0) & (~sp)),
            ("FP_NonCKD_ScreenPos", (y_ckd == 0) & sp),
            ("FN_CKD_ScreenNeg", (y_ckd == 1) & (~sp)),
            ("TP_CKD_ScreenPos", (y_ckd == 1) & sp),
        ]
        grp_code = np.zeros(len(elig), dtype=int)
        for idx_g, (g_name, mk) in enumerate(masks):
            grp_code[mk] = idx_g
            st = group_mortality_stats(mk, time_yr, mort_all, mort_cvd, w_elig, g_name)
            st["model"] = m_lbl
            st["threshold"] = round(BAYES_5TO1, 4)
            fp_rows.append(st)
            if m_lbl == "Tier_1B_Common10_LGBM":
                km_curves_fp[g_name] = downsample_km_curve(time_yr[mk], mort_all[mk], km_grid)
                print(
                    f"  [A.1 {g_name:20s}] n={st['n']:5d} | Deaths={st['all_cause_deaths']:3d} (CVD={st['cvd_deaths']:2d}) "
                    f"| wRate={st['weighted_all_cause_per_1000_py']:5.2f}/1k-py | 5yr={st['km_5yr_mortality_pct_all_cause']:5.2f}%",
                    flush=True,
                )

        # Exact log-rank across 4 groups and pairwise FP vs TN
        nonckd = y_ckd == 0
        lr_4_all = logrank_test_multigroup(time_yr, mort_all, grp_code)
        lr_fp_all = logrank_test_multigroup(time_yr[nonckd], mort_all[nonckd], sp[nonckd].astype(int))
        lr_fp_cvd = logrank_test_multigroup(time_yr[nonckd], mort_cvd[nonckd], sp[nonckd].astype(int))
        logrank_fp[m_lbl] = {"all4_all_cause": lr_4_all, "fp_vs_tn_all_cause": lr_fp_all, "fp_vs_tn_cvd": lr_fp_cvd}

        # Adjusted Cox PH strictly inside baseline non-CKD adults (FP vs TN)
        X_as = np.column_stack([sp[nonckd].astype(float), age_s[nonckd], sex_f[nonckd]])
        X_asc = np.column_stack([sp[nonckd].astype(float), age_s[nonckd], sex_f[nonckd], coh_i[nonckd], coh_j[nonckd]])
        hr_all_as = cox_hr_with_boot(X_as, time_yr[nonckd], mort_all[nonckd], col_idx=0, n_boot=N_BOOT, seed=SEED)
        hr_all_asc = cox_hr_with_boot(X_asc, time_yr[nonckd], mort_all[nonckd], col_idx=0, n_boot=N_BOOT, seed=SEED + 1)
        hr_cvd_asc = cox_hr_with_boot(X_asc, time_yr[nonckd], mort_cvd[nonckd], col_idx=0, n_boot=N_BOOT, seed=SEED + 2)
        fp_cox_results[m_lbl] = {
            "all_cause_age_sex": hr_all_as,
            "all_cause_age_sex_cycle": hr_all_asc,
            "cvd_age_sex_cycle": hr_cvd_asc,
        }
        print(
            f"  [Cox FP vs TN | {m_lbl}] All-cause aHR(age+sex+cycle)={hr_all_asc['ahr']:.3f} [{hr_all_asc['ci_lo']:.3f},{hr_all_asc['ci_hi']:.3f}] p={hr_all_asc['p_value']:.5f} "
            f"| CVD aHR={hr_cvd_asc['ahr']:.3f} [{hr_cvd_asc['ci_lo']:.3f},{hr_cvd_asc['ci_hi']:.3f}] p={hr_cvd_asc['p_value']:.5f}",
            flush=True,
        )
    pd.DataFrame(fp_rows).to_csv(RESULTS_DIR / "exp19_mortality_false_positives.csv", index=False)

    # A.2: Real-world mortality safety of conformal {0} Skip-Lab triage (SD-GC-MCP OOF)
    conf_skip = oof_in0 & (~oof_in1)
    conf_both = oof_in0 & oof_in1
    conf_prio = (~oof_in0) & oof_in1
    conf_empty = (~oof_in0) & (~oof_in1)
    conf_grp = np.where(conf_skip, 0, np.where(conf_both, 1, np.where(conf_prio, 2, -1)))
    valid_c = conf_grp >= 0

    conf_rows = []
    for g_id, g_lbl, mk in [
        (0, "Skip_{0}", conf_skip),
        (1, "Refer_{0,1}", conf_both),
        (2, "Priority_{1}", conf_prio),
    ]:
        st = group_mortality_stats(mk, time_yr, mort_all, mort_cvd, w_elig, g_lbl)
        st["pct_of_cohort"] = round(100.0 * float(np.sum(mk)) / len(elig), 2)
        st["pct_of_cohort_weighted"] = round(100.0 * float(np.sum(w_elig[mk])) / float(np.sum(w_elig)), 2)
        conf_rows.append(st)
        print(
            f"  [A.2 Conformal {g_lbl:13s}] n={st['n']:5d} ({st['pct_of_cohort']:4.1f}%) | "
            f"Deaths={st['all_cause_deaths']:3d} | wRate={st['weighted_all_cause_per_1000_py']:5.2f}/1k-py | 5yr={st['km_5yr_mortality_pct_all_cause']:5.2f}%",
            flush=True,
        )
    lr_conf_all = logrank_test_multigroup(time_yr[valid_c], mort_all[valid_c], conf_grp[valid_c])
    lr_conf_cvd = logrank_test_multigroup(time_yr[valid_c], mort_cvd[valid_c], conf_grp[valid_c])
    X_conf = np.column_stack([
        (conf_grp[valid_c] == 1).astype(float),
        (conf_grp[valid_c] == 2).astype(float),
        age_s[valid_c], sex_f[valid_c], coh_i[valid_c], coh_j[valid_c],
    ])
    hr_ref_vs_skip = cox_hr_with_boot(X_conf, time_yr[valid_c], mort_all[valid_c], col_idx=0, n_boot=N_BOOT, seed=SEED + 3)
    hr_pri_vs_skip = cox_hr_with_boot(X_conf, time_yr[valid_c], mort_all[valid_c], col_idx=1, n_boot=N_BOOT, seed=SEED + 4)
    pd.DataFrame(conf_rows).to_csv(RESULTS_DIR / "exp19_mortality_conformal_safety.csv", index=False)

    # A.3: Harrell's C-index on hard mortality outcomes (300 stratified bootstrap CIs)
    kiq_e = elig["ckd_awareness_kiq022"].to_numpy(dtype=float)
    unaw_mask = (y_ckd == 1) & np.isfinite(kiq_e) & (kiq_e == 0)
    cindex_rows = []
    rng_c = np.random.default_rng(SEED + 10)
    for sub_lbl, sub_mk, ev_lbl, ev_arr in [
        ("All_Eligible_Adults", np.ones(len(elig), dtype=bool), "All_Cause_Mortality", mort_all),
        ("All_Eligible_Adults", np.ones(len(elig), dtype=bool), "CVD_Mortality", mort_cvd),
        ("Undiagnosed_CKD_KIQ022", unaw_mask, "All_Cause_Mortality", mort_all),
        ("Baseline_NonCKD", y_ckd == 0, "All_Cause_Mortality", mort_all),
    ]:
        t_sub = time_yr[sub_mk]
        e_sub = ev_arr[sub_mk]
        scores = {
            "Mod_Partial_SCORED_2007": sc_elig[sub_mk],
            "Tier_0_ZeroLab_LGBM": oof_p_0[sub_mk],
            "Tier_1B_Common10_LGBM": oof_p_1b[sub_mk],
        }
        pts = {mk: harrell_c_index(t_sub, e_sub, rv) for mk, rv in scores.items()}
        i1 = np.where(e_sub == 1)[0]
        i0 = np.where(e_sub == 0)[0]
        b_c = {mk: np.empty(N_BOOT, dtype=float) for mk in scores}
        for b in range(N_BOOT):
            bi = np.concatenate([rng_c.choice(i1, len(i1), replace=True), rng_c.choice(i0, len(i0), replace=True)])
            for mk, rv in scores.items():
                b_c[mk][b] = harrell_c_index(t_sub[bi], e_sub[bi], rv[bi])
        for mk in scores:
            lo, hi = ci_pct(b_c[mk])
            if mk == "Mod_Partial_SCORED_2007":
                d_pt, d_lo, d_hi, d_p = 0.0, 0.0, 0.0, 1.0
            else:
                d_arr = b_c[mk] - b_c["Mod_Partial_SCORED_2007"]
                d_pt = pts[mk] - pts["Mod_Partial_SCORED_2007"]
                d_lo, d_hi = ci_pct(d_arr)
                d_p = boot_p_floor(d_arr, 0.0)
            cindex_rows.append({
                "cohort_subset": sub_lbl,
                "outcome": ev_lbl,
                "n": int(np.sum(sub_mk)),
                "events": int(np.sum(e_sub)),
                "model": mk,
                "c_index": round(pts[mk], 4),
                "ci_lo": round(float(lo), 4),
                "ci_hi": round(float(hi), 4),
                "delta_vs_scored": round(float(d_pt), 4),
                "delta_ci_lo": round(float(d_lo), 4),
                "delta_ci_hi": round(float(d_hi), 4),
                "delta_p_floor": round(float(d_p), 5),
            })
        print(
            f"  [C-idx {sub_lbl:22s} | {ev_lbl:19s}] SCORED={pts['Mod_Partial_SCORED_2007']:.4f} "
            f"| T0={pts['Tier_0_ZeroLab_LGBM']:.4f} | T1B={pts['Tier_1B_Common10_LGBM']:.4f}",
            flush=True,
        )
    pd.DataFrame(cindex_rows).to_csv(RESULTS_DIR / "exp19_mortality_cindex.csv", index=False)

    # ------------------------------------------------------------------
    # PART B: Prospective-Style Rolling Cycle-by-Cycle Audit (H -> I -> J -> L)
    # ------------------------------------------------------------------
    print("\n=== Experiment 19 Part B: Rolling Cycle-by-Cycle Audit (H -> I -> J -> L) ===", flush=True)
    # Post-stratified WTPH2YR for Cycle L
    ab_l = age_band_arr(nh_l["age"].to_numpy(dtype=float))
    sex_l = nh_l["sex_female"].to_numpy(dtype=int)
    rc_l = pd.Series(nh_l["race_eth_code"]).fillna(7.0).astype(int).to_numpy()
    tgt_3, tgt_2, _ = load_biopro_adult_targets()
    w_l_ps, _ = post_stratify_vector(nh_l["wtph2yr"].to_numpy(dtype=float), ab_l, sex_l, rc_l, tgt_3, tgt_2)

    df_h = nh_dev[nh_dev["cohort"] == "NHANES_H"].reset_index(drop=True)
    df_i = nh_dev[nh_dev["cohort"] == "NHANES_I"].reset_index(drop=True)
    df_j = nh_dev[nh_dev["cohort"] == "NHANES_J"].reset_index(drop=True)

    transitions = [
        ("Step1_H_to_I", df_h, df_h["wtmec2yr"].to_numpy(float), df_i, df_i["wtmec2yr"].to_numpy(float), "WTMEC2YR->WTMEC2YR (same design)"),
        ("Step2_HI_to_J", pd.concat([df_h, df_i], ignore_index=True), pd.concat([df_h, df_i], ignore_index=True)["wtmec2yr"].to_numpy(float) / 2.0, df_j, df_j["wtmec2yr"].to_numpy(float), "WTMEC2YR/2->WTMEC2YR (same design)"),
        ("Step3_HIJ_to_L", nh_dev.reset_index(drop=True), nh_dev["wtmec2yr"].to_numpy(float) / 3.0, nh_l.reset_index(drop=True), w_l_ps, "WTMEC2YR/3->WTPH2YR (post-COVID shift)"),
    ]

    roll_rows = []
    for step_name, d_tr, w_tr, d_te, w_te, weight_regime in transitions:
        y_tr = d_tr["ckd_kdigo"].to_numpy(dtype=int)
        y_te = d_te["ckd_kdigo"].to_numpy(dtype=int)
        y_hr_te = d_te["ckd_kdigo_high_risk"].to_numpy(dtype=int)
        kiq_te = d_te["ckd_awareness_kiq022"].to_numpy(dtype=float)
        y_unaw_te = (y_te == 1) & np.isfinite(kiq_te) & (kiq_te == 0)
        ab_tr = age_band_arr(d_tr["age"].to_numpy(dtype=float))
        ab_te = age_band_arr(d_te["age"].to_numpy(dtype=float))
        rc_te = pd.Series(d_te["race_eth_code"].values).map(RACE_LABELS).fillna("Other/Multi-Racial").to_numpy()

        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
        fi, ci = next(sss.split(d_tr[t1b_feats], y_tr))
        cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

        oof1 = cross_val_predict(make_lgbm_pipe(SEED), d_tr[t1b_feats].iloc[fi], y_tr[fi], cv=cv5, method="predict_proba", n_jobs=1)[:, 1]
        a1, b1 = fit_global_platt(clip_logit(oof1), y_tr[fi])
        pf1 = make_lgbm_pipe(SEED).fit(d_tr[t1b_feats].iloc[fi], y_tr[fi])
        p_cal = sigmoid(a1 * clip_logit(pf1.predict_proba(d_tr[t1b_feats].iloc[ci])[:, 1]) + b1)
        p_te = sigmoid(a1 * clip_logit(pf1.predict_proba(d_te[t1b_feats])[:, 1]) + b1)

        # SD-GC-MCP strictly fitted on dev-cal (ci)
        q0_m, q1_m, _ = fit_weighted_group_quantiles(y_tr[ci], p_cal, ab_tr[ci], w_tr[ci], TARGET_ALPHA)
        in0_te = p_te <= np.array([q0_m[g] for g in ab_te])
        in1_te = (1.0 - p_te) <= np.array([q1_m[g] for g in ab_te])
        cm = weighted_conformal_metrics(y_te, in0_te, in1_te, w_te, ab_te, rc_te)

        # Guideline thresholds strictly frozen on dev-cal (ci)
        sc_tr = compute_bang_scored_2007(d_tr)
        sc_te = compute_bang_scored_2007(d_te)
        kd_tr = compute_kdigo_screening_rule(d_tr).astype(bool)
        kd_te = compute_kdigo_screening_rule(d_te).astype(bool)

        rec = {
            "transition": step_name,
            "weight_regime": weight_regime,
            "n_dev": int(len(d_tr)),
            "n_test": int(len(d_te)),
            "test_prev_w": round(float(np.sum(w_te[y_te == 1]) / np.sum(w_te)), 4),
            "roc_auc": round(float(roc_auc_score(y_te, p_te)), 4),
            "pr_auc": round(float(average_precision_score(y_te, p_te)), 4),
            "brier": round(float(brier_score_loss(y_te, p_te)), 4),
            "ece_10q": round(float(compute_ece(y_te, p_te, n_bins=10)), 4),
            "sd_w_ckd_cov": round(cm["w_ckd_cov"], 4),
            "sd_w_cov_18_44": round(cm["w_cov_18_44"], 4),
            "sd_w_avg_set_size": round(cm["w_avg_set_size"], 4),
            "sd_w_pct_refer_01": round(cm["w_pct_refer_01"], 1),
        }
        for tag, r_cal, r_te in [("scored", sc_tr[ci] >= 4.0, sc_te >= 4.0), ("kdigo", kd_tr[ci], kd_te)]:
            rs_cal = float(np.sum(w_tr[ci][(y_tr[ci] == 1) & r_cal]) / np.sum(w_tr[ci][y_tr[ci] == 1]))
            thr_s = weighted_sens_threshold(p_cal, y_tr[ci], w_tr[ci], rs_cal)
            fl_te = p_te >= thr_s
            rs_te = float(np.sum(w_te[(y_te == 1) & r_te]) / np.sum(w_te[y_te == 1]))
            ms_te = float(np.sum(w_te[(y_te == 1) & fl_te]) / np.sum(w_te[y_te == 1]))
            saved_te = 1000.0 * float(np.sum(w_te[r_te]) - np.sum(w_te[fl_te])) / float(np.sum(w_te))

            bf_cal = float(np.sum(w_tr[ci][r_cal]) / np.sum(w_tr[ci]))
            thr_b = weighted_topk_threshold(p_cal, w_tr[ci], bf_cal)
            m_b = weighted_budget_metrics(p_te >= thr_b, y_te, y_unaw_te, y_hr_te, w_te, ab_te)
            r_b = weighted_budget_metrics(r_te, y_te, y_unaw_te, y_hr_te, w_te, ab_te)

            rec[f"{tag}_cal_wsens"] = round(rs_cal, 4)
            rec[f"{tag}_blind_ref_wsens"] = round(rs_te, 4)
            rec[f"{tag}_blind_ml_wsens"] = round(ms_te, 4)
            rec[f"{tag}_delta_wsens"] = round(ms_te - rs_te, 4)
            rec[f"{tag}_tests_saved_per_1000"] = round(saved_te, 1)
            rec[f"{tag}_budget_delta_missed_per_1000"] = round(m_b["ckd_missed_per_1000"] - r_b["ckd_missed_per_1000"], 1)

        roll_rows.append(rec)
        print(
            f"  [{step_name:14s}] AUC={rec['roc_auc']:.4f} ECE={rec['ece_10q']:.4f} | SDwCKD={rec['sd_w_ckd_cov']:.4f} "
            f"| KDIGO ΔwSens={rec['kdigo_delta_wsens']:+.4f} saved={rec['kdigo_tests_saved_per_1000']:+.1f} "
            f"| SCORED saved={rec['scored_tests_saved_per_1000']:+.1f}",
            flush=True,
        )
    pd.DataFrame(roll_rows).to_csv(RESULTS_DIR / "exp19_rolling_cycle_audit.csv", index=False)

    out_json = {
        "seed": SEED,
        "race_at_inference": False,
        "mortality_cutoff": "2019-12-31 (CDC/NCHS Public-Use Linked Mortality Files)",
        "zero_month_followup_clamped_count": zero_m_count,
        "n_boot": N_BOOT,
        "p_value_floor": round(2.0 / (N_BOOT + 1.0), 5),
        "n_eligible": int(len(elig)),
        "all_cause_deaths": int(mort_all.sum()),
        "cvd_deaths": int(mort_cvd.sum()),
        "median_followup_months": round(float(np.median(permth)), 1),
        "conformal_empty_set_count": int(np.sum(conf_empty)),
        "false_positive_mortality": fp_rows,
        "false_positive_logrank": logrank_fp,
        "false_positive_cox_hr": fp_cox_results,
        "km_curves_tier1b": km_curves_fp,
        "conformal_safety_mortality": conf_rows,
        "conformal_safety_logrank_all_cause": lr_conf_all,
        "conformal_safety_logrank_cvd": lr_conf_cvd,
        "conformal_safety_cox_refer_vs_skip": hr_ref_vs_skip,
        "conformal_safety_cox_priority_vs_skip": hr_pri_vs_skip,
        "mortality_cindex": cindex_rows,
        "rolling_cycle_audit": roll_rows,
    }
    (RESULTS_DIR / "exp19_mortality_and_rolling_audit.json").write_text(
        json.dumps(out_json, indent=2, allow_nan=False), encoding="utf-8"
    )
    print("\nSaved all Experiment 19 outputs cleanly!", flush=True)


if __name__ == "__main__":
    main()
