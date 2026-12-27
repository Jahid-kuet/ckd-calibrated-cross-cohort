"""Experiment 19 (Milestone 10 / Upgraded in M11): CDC/NCHS Public-Use Linked Mortality
Validation & 10-Split Prospective-Style Rolling Cycle-by-Cycle Audit (H -> I -> J -> L).

Strictly RACE-FREE at inference across all models (`TIER1_COMMON_FEATURES` & `Tier_0`).

Upgrades implemented for Milestone 11 (addressing `265350d` audit findings):
  1. Composite `cohort x sdmvstra` stratum IDs (verified 0 overlap across H/I/J cycles).
  2. Full-design Rao-Wu (`m_h - 1`, rescaled by `m_h / (m_h - 1)`) PSU-cluster bootstrap
     drawn on the FULL eligible cohort (`n=15,697`) and restricted to each domain
     (`nonckd`, `valid_c`, `unaw_mask`) INSIDE each replicate (proper complex-survey domain variance!).
  3. Survey-weighted Breslow Cox PH (`WTMEC2YR/3`) as primary (plus unweighted Cox as sensitivity)
     AND survey-weighted Fine-Gray subdistribution hazard (`sHR`) competing-risk models for
     Heart Disease (`UCOD 001`) and Combined Heart+Stroke (`UCOD 001+005`) vs non-CVD death.
  4. Age-stratified Harrell's C-index (within 5 age strata `[18-44, 45-54, 55-64, 65-74, 75+]`)
     AND incremental 5-fold OOF survey-weighted Cox C-index comparing `Cox(Age)` vs
     `Cox(Age + SCORED)` vs `Cox(Age + Tier_0_logit)` vs `Cox(Age + Tier_1B_logit)`.
  5. 10-split rolling forward audit (`seeds 42..51`) across `H->I`, `H+I->J`, `H+I+J->L`,
     reporting mean ± SD [min, max] alongside canonical seed-42 values.
  6. Exports strictly-OOF mortality predictions to gitignored
     `data/processed/nhanes_dev_mortality_oof.csv` for Experiment 21 Survival DCA.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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
from metrics_utils import clip_logit, compute_ece, holm_bonferroni, sigmoid  # noqa: E402
from survival_utils import (  # noqa: E402
    FineGraySubdistCox,
    PenalizedCoxPH,
    age_stratified_harrell_c_index,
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
N_BOOT_INC = 2000
TARGET_ALPHA = 0.10
ROLL_SEEDS = list(range(42, 52))


def boot_p_floor(samples: np.ndarray, null_val: float = 0.0) -> float:
    arr = np.asarray(samples, dtype=float)
    b = len(arr)
    if b == 0:
        return 1.0
    p_hi = (float(np.sum(arr >= null_val)) + 1.0) / (b + 1.0)
    p_lo = (float(np.sum(arr <= null_val)) + 1.0) / (b + 1.0)
    return float(min(1.0, 2.0 * min(p_hi, p_lo)))


def build_composite_strata(cohorts: pd.Series, sdmvstra: pd.Series) -> tuple[np.ndarray, int]:
    """Create collision-proof composite (cohort x sdmvstra) integer stratum IDs."""
    overlap_count = int((pd.DataFrame({"c": cohorts, "s": sdmvstra}).groupby("s")["c"].nunique() > 1).sum())
    keys = cohorts.astype(str) + "__" + sdmvstra.astype(int).astype(str)
    codes, _ = pd.factorize(keys, sort=True)
    return codes.astype(int), overlap_count


def build_full_design_psu_replicates(
    strata_id: np.ndarray,
    psu: np.ndarray,
    base_weights: np.ndarray,
    n_boot: int,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate Rao-Wu (m_h - 1) PSU-cluster bootstrap replicates on the FULL survey design.

    Returns list of (idx_b, rescaled_weights_b) where weights within each stratum h
    are rescaled by m_h / draw_n so subpopulation/domain estimation preserves design variance.
    """
    st_arr = np.asarray(strata_id, dtype=int)
    ps_arr = np.asarray(psu, dtype=int)
    bw = np.asarray(base_weights, dtype=float)
    stratum_psu_idx: list[list[np.ndarray]] = [
        [np.where((st_arr == st) & (ps_arr == pv))[0] for pv in sorted(set(ps_arr[st_arr == st]))]
        for st in sorted(set(st_arr))
    ]
    rng = np.random.default_rng(seed)
    reps: list[tuple[np.ndarray, np.ndarray]] = []
    for _ in range(n_boot):
        idx_parts: list[np.ndarray] = []
        w_parts: list[np.ndarray] = []
        for psu_list in stratum_psu_idx:
            m_h = len(psu_list)
            draw_n = max(1, m_h - 1)
            scale = float(m_h) / float(draw_n)
            for pk in rng.integers(0, m_h, size=draw_n):
                ii = psu_list[pk]
                idx_parts.append(ii)
                w_parts.append(bw[ii] * scale)
        reps.append((np.concatenate(idx_parts), np.concatenate(w_parts)))
    return reps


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


def age_5strata_arr(ages: np.ndarray) -> np.ndarray:
    a = np.asarray(ages, dtype=float)
    return np.where(a < 45, 0, np.where(a < 55, 1, np.where(a < 65, 2, np.where(a < 75, 3, 4))))


def group_mortality_stats(
    mask: np.ndarray,
    time_yr: np.ndarray,
    event: np.ndarray,
    heart_event: np.ndarray,
    cvd_comb_event: np.ndarray,
    weights: np.ndarray,
    label: str,
) -> dict:
    t = time_yr[mask]
    e = event[mask]
    eh = heart_event[mask]
    ec = cvd_comb_event[mask]
    w = weights[mask]
    py = float(np.sum(t))
    w_py = float(np.sum(w * t))
    ut, sv = kaplan_meier(t, e)
    s5 = float(km_eval_step(ut, sv, np.array([5.0]))[0])
    ut_w, sv_w = kaplan_meier(t, e, sample_weight=w)
    s5_w = float(km_eval_step(ut_w, sv_w, np.array([5.0]))[0])
    return {
        "group": label,
        "n": int(np.sum(mask)),
        "all_cause_deaths": int(np.sum(e)),
        "heart_disease_deaths": int(np.sum(eh)),
        "combined_cvd_heart_stroke_deaths": int(np.sum(ec)),
        "person_years": round(py, 1),
        "crude_all_cause_per_1000_py": round(1000.0 * float(np.sum(e)) / max(py, 1e-6), 2),
        "weighted_all_cause_per_1000_py": round(1000.0 * float(np.sum(w * e)) / max(w_py, 1e-6), 2),
        "weighted_heart_per_1000_py": round(1000.0 * float(np.sum(w * eh)) / max(w_py, 1e-6), 2),
        "weighted_cvd_comb_per_1000_py": round(1000.0 * float(np.sum(w * ec)) / max(w_py, 1e-6), 2),
        "km_5yr_survival_all_cause": round(s5, 4),
        "km_5yr_mortality_pct_all_cause": round(100.0 * (1.0 - s5), 2),
        "km_5yr_mortality_pct_all_cause_weighted": round(100.0 * (1.0 - s5_w), 2),
    }


def cox_hr_domain_psu_boot(
    X_full: np.ndarray,
    time_full: np.ndarray,
    event_full: np.ndarray,
    base_weights_full: np.ndarray,
    domain_mask: np.ndarray,
    full_psu_reps: list[tuple[np.ndarray, np.ndarray]],
    col_idx: int = 0,
    weighted: bool = True,
) -> dict[str, float]:
    """Penalized Cox PH (l2=1e-4) with FULL-DESIGN domain Rao-Wu PSU-cluster 95% CIs."""
    Xd = X_full[domain_mask]
    td = time_full[domain_mask]
    ed = event_full[domain_mask]
    wd = base_weights_full[domain_mask] if weighted else None
    if int(np.sum(ed)) < 10:
        return {"ahr": 1.0, "ci_lo": 1.0, "ci_hi": 1.0, "p_value": 1.0, "n_valid_reps": 0}
    m0 = PenalizedCoxPH(l2=1e-4).fit(Xd, td, ed, sample_weight=wd)
    b0 = float(m0.coef_[col_idx])
    betas = []
    for idx_b, w_b in full_psu_reps:
        keep = domain_mask[idx_b]
        si = idx_b[keep]
        if int(np.sum(event_full[si])) < 5:
            continue
        sw = w_b[keep] if weighted else None
        mb = PenalizedCoxPH(l2=1e-4).fit(X_full[si], time_full[si], event_full[si], sample_weight=sw)
        betas.append(float(mb.coef_[col_idx]))
    b_arr = np.array(betas, dtype=float)
    lo, hi = ci_pct(b_arr)
    return {
        "ahr": round(float(np.exp(b0)), 3),
        "ci_lo": round(float(np.exp(lo)), 3),
        "ci_hi": round(float(np.exp(hi)), 3),
        "p_value": round(boot_p_floor(b_arr, 0.0), 5),
        "n_valid_reps": int(len(b_arr)),
    }


def fine_gray_shr_domain_psu_boot(
    X_full: np.ndarray,
    time_full: np.ndarray,
    status_full: np.ndarray,
    base_weights_full: np.ndarray,
    domain_mask: np.ndarray,
    full_psu_reps: list[tuple[np.ndarray, np.ndarray]],
    col_idx: int = 0,
    weighted: bool = True,
) -> dict[str, float]:
    """Survey-weighted Fine-Gray subdistribution hazard (sHR) with FULL-DESIGN domain PSU CIs."""
    Xd = X_full[domain_mask]
    td = time_full[domain_mask]
    sd = status_full[domain_mask]
    wd = base_weights_full[domain_mask] if weighted else None
    if int(np.sum(sd == 1)) < 10:
        return {"shr": 1.0, "ci_lo": 1.0, "ci_hi": 1.0, "p_value": 1.0, "n_valid_reps": 0}
    m0 = FineGraySubdistCox(l2=1e-4).fit(Xd, td, sd, sample_weight=wd)
    b0 = float(m0.coef_[col_idx])
    betas = []
    for idx_b, w_b in full_psu_reps:
        keep = domain_mask[idx_b]
        si = idx_b[keep]
        if int(np.sum(status_full[si] == 1)) < 5:
            continue
        sw = w_b[keep] if weighted else None
        mb = FineGraySubdistCox(l2=1e-4).fit(X_full[si], time_full[si], status_full[si], sample_weight=sw)
        betas.append(float(mb.coef_[col_idx]))
    b_arr = np.array(betas, dtype=float)
    lo, hi = ci_pct(b_arr)
    return {
        "shr": round(float(np.exp(b0)), 3),
        "ci_lo": round(float(np.exp(lo)), 3),
        "ci_hi": round(float(np.exp(hi)), 3),
        "p_value": round(boot_p_floor(b_arr, 0.0), 5),
        "n_valid_reps": int(len(b_arr)),
    }


def run_incremental_beyond_age(
    time_yr: np.ndarray,
    mort_all: np.ndarray,
    mort_heart: np.ndarray,
    mort_cvd_comb: np.ndarray,
    age_raw: np.ndarray,
    age_5: np.ndarray,
    age_s: np.ndarray,
    sc_elig: np.ndarray,
    oof_p_0: np.ndarray,
    oof_p_1b: np.ndarray,
    oof_p_s4: np.ndarray,
    w_elig: np.ndarray,
    fold_id: np.ndarray,
    strata_comp: np.ndarray,
    psu_all: np.ndarray,
    n_boot_inc: int = N_BOOT_INC,
    seed: int = SEED + 100,
) -> list[dict]:
    """Age-stratified C-index & 5-fold OOF incremental Cox(Age + ML) with B=n_boot_inc PSU CIs."""
    score_map_all = {
        "Age_Only": age_raw,
        "Simple_AgeSexDMHTN_LogReg_OOF": oof_p_s4,
        "Mod_Partial_SCORED_2007": sc_elig,
        "Tier_0_ZeroLab_LGBM": oof_p_0,
        "Tier_1B_Common10_LGBM": oof_p_1b,
    }
    full_psu_reps_inc = build_full_design_psu_replicates(strata_comp, psu_all, w_elig, n_boot_inc, seed)
    inc_rows: list[dict] = []

    # (1) Age-stratified C-index across 5 age strata (removes age confounding)
    for ev_lbl, ev_arr in [
        ("All_Cause_Mortality", mort_all),
        ("Heart_Disease_UCOD001", mort_heart),
        ("Combined_CVD_001_005", mort_cvd_comb),
    ]:
        pts_st = {mk: age_stratified_harrell_c_index(time_yr, ev_arr, rv, age_5) for mk, rv in score_map_all.items()}
        b_st = {mk: np.empty(n_boot_inc, dtype=float) for mk in score_map_all}
        for b, (idx_b, _) in enumerate(full_psu_reps_inc):
            tb, eb, ab_b = time_yr[idx_b], ev_arr[idx_b], age_5[idx_b]
            for mk, rv in score_map_all.items():
                b_st[mk][b] = age_stratified_harrell_c_index(tb, eb, rv[idx_b], ab_b)
        for mk in score_map_all:
            lo, hi = ci_pct(b_st[mk])
            if mk == "Mod_Partial_SCORED_2007":
                ds_pt, ds_lo, ds_hi, ds_p = 0.0, 0.0, 0.0, 1.0
            else:
                da = b_st[mk] - b_st["Mod_Partial_SCORED_2007"]
                ds_pt = pts_st[mk] - pts_st["Mod_Partial_SCORED_2007"]
                ds_lo, ds_hi = ci_pct(da)
                ds_p = boot_p_floor(da, 0.0)
            inc_rows.append({
                "analysis": "Age_Stratified_CIndex",
                "outcome": ev_lbl,
                "model": mk,
                "c_index": round(pts_st[mk], 4),
                "ci_lo": round(float(lo), 4),
                "ci_hi": round(float(hi), 4),
                "delta_vs_ref": round(float(ds_pt), 4),
                "delta_ci_lo": round(float(ds_lo), 4),
                "delta_ci_hi": round(float(ds_hi), 4),
                "delta_p_raw": round(float(ds_p), 5),
                "reference_model": "Mod_Partial_SCORED_2007",
            })
        print(
            f"    Age-Stratified [{ev_lbl:21s}]: SCORED={pts_st['Mod_Partial_SCORED_2007']:.4f} "
            f"| 4F={pts_st['Simple_AgeSexDMHTN_LogReg_OOF']:.4f} | T0={pts_st['Tier_0_ZeroLab_LGBM']:.4f} "
            f"| T1B={pts_st['Tier_1B_Common10_LGBM']:.4f}",
            flush=True,
        )

    # (2) Incremental 5-fold OOF survey-weighted Cox(Age + score) vs Cox(Age)
    z_t0 = clip_logit(oof_p_0)
    z_t1b = clip_logit(oof_p_1b)
    z_sc = (sc_elig - float(np.mean(sc_elig))) / max(1e-6, float(np.std(sc_elig)))
    z_t0_s = (z_t0 - float(np.mean(z_t0))) / max(1e-6, float(np.std(z_t0)))
    z_t1b_s = (z_t1b - float(np.mean(z_t1b))) / max(1e-6, float(np.std(z_t1b)))
    cox_specs = {
        "Cox_Age_Only": age_s[:, None],
        "Cox_Age_plus_SCORED": np.column_stack([age_s, z_sc]),
        "Cox_Age_plus_Tier0_Logit": np.column_stack([age_s, z_t0_s]),
        "Cox_Age_plus_Tier1B_Logit": np.column_stack([age_s, z_t1b_s]),
    }
    for ev_lbl, ev_arr in [
        ("All_Cause_Mortality", mort_all),
        ("Heart_Disease_UCOD001", mort_heart),
        ("Combined_CVD_001_005", mort_cvd_comb),
    ]:
        oof_lp: dict[str, np.ndarray] = {k: np.empty(len(time_yr), dtype=float) for k in cox_specs}
        for k_fold in range(5):
            va_mk = fold_id == k_fold
            tr_mk = ~va_mk
            for cname, Xc in cox_specs.items():
                mc = PenalizedCoxPH(l2=1e-4).fit(Xc[tr_mk], time_yr[tr_mk], ev_arr[tr_mk], sample_weight=w_elig[tr_mk])
                oof_lp[cname][va_mk] = mc.predict_linear_predictor(Xc[va_mk])
        pts_ix = {cname: harrell_c_index(time_yr, ev_arr, lp) for cname, lp in oof_lp.items()}
        b_ix = {cname: np.empty(n_boot_inc, dtype=float) for cname in cox_specs}
        for b, (idx_b, _) in enumerate(full_psu_reps_inc):
            tb, eb = time_yr[idx_b], ev_arr[idx_b]
            for cname, lp in oof_lp.items():
                b_ix[cname][b] = harrell_c_index(tb, eb, lp[idx_b])
        for cname in cox_specs:
            lo, hi = ci_pct(b_ix[cname])
            if cname == "Cox_Age_Only":
                d_pt, d_lo, d_hi, d_p = 0.0, 0.0, 0.0, 1.0
            else:
                da = b_ix[cname] - b_ix["Cox_Age_Only"]
                d_pt = pts_ix[cname] - pts_ix["Cox_Age_Only"]
                d_lo, d_hi = ci_pct(da)
                d_p = boot_p_floor(da, 0.0)
            inc_rows.append({
                "analysis": "Incremental_Cox_Beyond_Age_OOF",
                "outcome": ev_lbl,
                "model": cname,
                "c_index": round(pts_ix[cname], 4),
                "ci_lo": round(float(lo), 4),
                "ci_hi": round(float(hi), 4),
                "delta_vs_ref": round(float(d_pt), 4),
                "delta_ci_lo": round(float(d_lo), 4),
                "delta_ci_hi": round(float(d_hi), 4),
                "delta_p_raw": round(float(d_p), 5),
                "reference_model": "Cox_Age_Only",
            })
        print(
            f"    Inc Cox OOF (B={n_boot_inc}) [{ev_lbl:21s}]: Age={pts_ix['Cox_Age_Only']:.4f} "
            f"| +SCORED={pts_ix['Cox_Age_plus_SCORED']:.4f} | +T0={pts_ix['Cox_Age_plus_Tier0_Logit']:.4f} "
            f"| +T1B={pts_ix['Cox_Age_plus_Tier1B_Logit']:.4f}",
            flush=True,
        )

    # Holm-Bonferroni correction across the 9 non-reference incremental Cox comparisons
    inc_test_idx = [i for i, r in enumerate(inc_rows) if r["analysis"] == "Incremental_Cox_Beyond_Age_OOF" and r["model"] != "Cox_Age_Only"]
    holm_inc = {inc_test_idx[j]: float(v) for j, v in enumerate(holm_bonferroni([inc_rows[i]["delta_p_raw"] for i in inc_test_idx]))}
    for i, r in enumerate(inc_rows):
        r["delta_p_holm"] = round(holm_inc[i], 5) if i in holm_inc else 1.0
    return inc_rows


def downsample_km_curve(
    time_yr: np.ndarray,
    event: np.ndarray,
    grid: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> list[dict[str, float]]:
    ut, sv = kaplan_meier(time_yr, event, sample_weight=sample_weight)
    vals = km_eval_step(ut, sv, grid)
    return [{"t_yr": round(float(t), 2), "surv": round(float(s), 4)} for t, s in zip(grid, vals)]


def main() -> None:
    nh_dev = pd.read_csv(PROC_DIR / "nhanes_dev_2013_2018.csv")
    nh_l = pd.read_csv(PROC_DIR / "nhanes_2021_2023.csv")
    df_mort = load_linked_mortality()

    t0_feats = ["age", "sex_female", "bmi", "sbp", "dbp", "diabetes_hx", "hypertension_hx", "smoking_hx"]
    simple4_feats = ["age", "sex_female", "diabetes_hx", "hypertension_hx"]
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
    age_raw = elig["age"].to_numpy(dtype=float)
    age_5 = age_5strata_arr(age_raw)
    age_s = (age_raw - 50.0) / 10.0
    sex_f = elig["sex_female"].to_numpy(dtype=float)
    dm_hx = elig["diabetes_hx"].fillna(elig["diabetes_hx"].median()).to_numpy(dtype=float)
    htn_hx = elig["hypertension_hx"].fillna(elig["hypertension_hx"].median()).to_numpy(dtype=float)
    smk_hx = elig["smoking_hx"].fillna(elig["smoking_hx"].median()).to_numpy(dtype=float)
    bmi_v = elig["bmi"].fillna(elig["bmi"].median()).to_numpy(dtype=float)
    bmi_s = (bmi_v - float(np.median(bmi_v))) / max(1.0, float(np.std(bmi_v)))
    coh_i = (elig["cohort"] == "NHANES_I").to_numpy(dtype=float)
    coh_j = (elig["cohort"] == "NHANES_J").to_numpy(dtype=float)

    # Composite cohort x sdmvstra stratum IDs (guaranteed zero cross-cycle collision)
    strata_comp, strata_overlap = build_composite_strata(elig["cohort"], elig["sdmvstra"])
    psu_all = elig["sdmvpsu"].to_numpy(dtype=int)
    n_strata_comp = int(len(np.unique(strata_comp)))
    print(f"  Composite strata (cohort x sdmvstra): {n_strata_comp} strata | raw sdmvstra cross-cycle overlaps={strata_overlap}", flush=True)

    ucod = elig["UCOD_LEADING"].to_numpy(dtype=float)
    mort_all = (elig["MORTSTAT"] == 1).to_numpy(dtype=int)
    mort_heart = ((elig["MORTSTAT"] == 1) & (ucod == 1)).to_numpy(dtype=int)  # NCHS 001 = Diseases of heart ONLY
    mort_cvd_comb = ((elig["MORTSTAT"] == 1) & np.isin(ucod, [1, 5])).to_numpy(dtype=int)  # 001 heart + 005 stroke
    # Competing-risk status codes: 0=censored, 1=primary cause, 2=other-cause death
    status_heart = np.where(mort_heart == 1, 1, np.where(mort_all == 1, 2, 0)).astype(int)
    status_cvd = np.where(mort_cvd_comb == 1, 1, np.where(mort_all == 1, 2, 0)).astype(int)

    n_diab_death = int(np.sum((elig["MORTSTAT"] == 1) & (ucod == 7)))
    n_kid_death = int(np.sum((elig["MORTSTAT"] == 1) & (ucod == 9)))
    n_diab_nonckd = int(np.sum((y_ckd == 0) & (elig["MORTSTAT"] == 1) & (ucod == 7)))
    n_kid_nonckd = int(np.sum((y_ckd == 0) & (elig["MORTSTAT"] == 1) & (ucod == 9)))

    permth = elig["PERMTH_EXM"].to_numpy(dtype=float)
    zero_m_count = int(np.sum(permth == 0))
    time_yr = np.maximum(permth, 0.5) / 12.0
    print(
        f"  Eligible n={len(elig)} | All-cause={int(mort_all.sum())} | Heart(001)={int(mort_heart.sum())} "
        f"| Heart+Stroke(001+005)={int(mort_cvd_comb.sum())} | DM(007)={n_diab_death} (nonCKD={n_diab_nonckd}) "
        f"| Kidney(009)={n_kid_death} (nonCKD={n_kid_nonckd})",
        flush=True,
    )

    # Strictly out-of-fold (5-fold StratifiedKFold) calibrated predictions & SD-GC-MCP sets
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_p_1b = np.empty(len(elig), dtype=float)
    oof_p_0 = np.empty(len(elig), dtype=float)
    oof_p_s4 = np.empty(len(elig), dtype=float)
    oof_in0 = np.zeros(len(elig), dtype=bool)
    oof_in1 = np.zeros(len(elig), dtype=bool)
    fold_id = np.empty(len(elig), dtype=int)
    for k, (tr_idx, va_idx) in enumerate(skf.split(elig[t1b_feats], y_ckd)):
        fold_id[va_idx] = k
        inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + k)
        sss_in = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED + k)
        fi_rel, ci_rel = next(sss_in.split(tr_idx, y_ckd[tr_idx]))
        fi_i = tr_idx[fi_rel]
        ci_i = tr_idx[ci_rel]

        oof_in_1b = cross_val_predict(make_lgbm_pipe(SEED + k), elig[t1b_feats].iloc[fi_i], y_ckd[fi_i], cv=inner_cv, method="predict_proba", n_jobs=1)[:, 1]
        a1, b1 = fit_global_platt(clip_logit(oof_in_1b), y_ckd[fi_i])
        m1 = make_lgbm_pipe(SEED + k).fit(elig[t1b_feats].iloc[fi_i], y_ckd[fi_i])
        p_ci_1b = sigmoid(a1 * clip_logit(m1.predict_proba(elig[t1b_feats].iloc[ci_i])[:, 1]) + b1)
        p_va_1b = sigmoid(a1 * clip_logit(m1.predict_proba(elig[t1b_feats].iloc[va_idx])[:, 1]) + b1)
        oof_p_1b[va_idx] = p_va_1b

        q0_m, q1_m, _ = fit_weighted_group_quantiles(y_ckd[ci_i], p_ci_1b, ab_elig[ci_i], w_elig[ci_i], TARGET_ALPHA)
        oof_in0[va_idx] = p_va_1b <= np.array([q0_m[g] for g in ab_elig[va_idx]])
        oof_in1[va_idx] = (1.0 - p_va_1b) <= np.array([q1_m[g] for g in ab_elig[va_idx]])

        oof_in_0 = cross_val_predict(make_lgbm_pipe(SEED + k), elig[t0_feats].iloc[fi_i], y_ckd[fi_i], cv=inner_cv, method="predict_proba", n_jobs=1)[:, 1]
        a0, b0 = fit_global_platt(clip_logit(oof_in_0), y_ckd[fi_i])
        m0 = make_lgbm_pipe(SEED + k).fit(elig[t0_feats].iloc[fi_i], y_ckd[fi_i])
        oof_p_0[va_idx] = sigmoid(a0 * clip_logit(m0.predict_proba(elig[t0_feats].iloc[va_idx])[:, 1]) + b0)

        # Simple_AgeSexDMHTN_LogReg_OOF is trained on ckd_kdigo (NOT mortality!)
        s4_pipe = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=500)),
        ])
        s4_pipe.fit(elig[simple4_feats].iloc[tr_idx], y_ckd[tr_idx])
        oof_p_s4[va_idx] = s4_pipe.predict_proba(elig[simple4_feats].iloc[va_idx])[:, 1]

    sc_elig = compute_bang_scored_2007(elig)
    print(
        f"  OOF CKD ROC-AUC: Tier 1B={roc_auc_score(y_ckd, oof_p_1b):.4f} "
        f"| Tier 0={roc_auc_score(y_ckd, oof_p_0):.4f} | AgeSexDMHTN={roc_auc_score(y_ckd, oof_p_s4):.4f}",
        flush=True,
    )

    # Save strictly-OOF dataset for exp21 Survival DCA (gitignored under data/processed/)
    pd.DataFrame({
        "patient_id": elig["patient_id"].to_numpy(),
        "cohort": elig["cohort"].to_numpy(),
        "cohort_stratum": strata_comp,
        "sdmvpsu": psu_all,
        "w_elig": w_elig,
        "fold_id": fold_id,
        "age": age_raw,
        "sex_female": sex_f,
        "ckd_kdigo": y_ckd,
        "time_yr": time_yr,
        "mort_all": mort_all,
        "mort_heart": mort_heart,
        "mort_cvd_comb": mort_cvd_comb,
        "sc_elig": sc_elig,
        "oof_p_0": oof_p_0,
        "oof_p_1b": oof_p_1b,
        "oof_p_s4": oof_p_s4,
    }).to_csv(PROC_DIR / "nhanes_dev_mortality_oof.csv", index=False)

    # Build FULL-DESIGN Rao-Wu PSU-cluster replicates ONCE (used for ALL domains!)
    full_psu_reps = build_full_design_psu_replicates(strata_comp, psu_all, w_elig, N_BOOT, SEED)
    nonckd = y_ckd == 0
    all_mask = np.ones(len(elig), dtype=bool)

    # A.1: False-positive prognostic validity — survey-weighted & unweighted Cox + Fine-Gray sHR
    fp_rows = []
    comp_rows = []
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
            st = group_mortality_stats(mk, time_yr, mort_all, mort_heart, mort_cvd_comb, w_elig, g_name)
            st["model"] = m_lbl
            st["threshold"] = round(BAYES_5TO1, 4)
            fp_rows.append(st)
            if m_lbl == "Tier_1B_Common10_LGBM":
                km_curves_fp[g_name] = downsample_km_curve(time_yr[mk], mort_all[mk], km_grid, sample_weight=w_elig[mk])
                print(
                    f"  [A.1 {g_name:20s}] n={st['n']:5d} | All={st['all_cause_deaths']:3d} Heart={st['heart_disease_deaths']:2d} CVD01+05={st['combined_cvd_heart_stroke_deaths']:2d} "
                    f"| wRate={st['weighted_all_cause_per_1000_py']:5.2f}/1k-py | w5yr={st['km_5yr_mortality_pct_all_cause_weighted']:5.2f}%",
                    flush=True,
                )

        logrank_fp[m_lbl] = {
            "all4_all_cause": logrank_test_multigroup(time_yr, mort_all, grp_code),
            "fp_vs_tn_all_cause": logrank_test_multigroup(time_yr[nonckd], mort_all[nonckd], sp[nonckd].astype(int)),
            "fp_vs_tn_heart_001": logrank_test_multigroup(time_yr[nonckd], mort_heart[nonckd], sp[nonckd].astype(int)),
            "fp_vs_tn_cvd_001_005": logrank_test_multigroup(time_yr[nonckd], mort_cvd_comb[nonckd], sp[nonckd].astype(int)),
        }

        X_asc = np.column_stack([sp.astype(float), age_s, sex_f, coh_i, coh_j])
        X_full = np.column_stack([sp.astype(float), age_s, sex_f, coh_i, coh_j, dm_hx, htn_hx, smk_hx, bmi_s])

        # Survey-weighted Cox PH (PRIMARY) + Unweighted Cox PH (SENSITIVITY)
        w_all_asc = cox_hr_domain_psu_boot(X_asc, time_yr, mort_all, w_elig, nonckd, full_psu_reps, 0, weighted=True)
        w_all_full = cox_hr_domain_psu_boot(X_full, time_yr, mort_all, w_elig, nonckd, full_psu_reps, 0, weighted=True)
        u_all_asc = cox_hr_domain_psu_boot(X_asc, time_yr, mort_all, w_elig, nonckd, full_psu_reps, 0, weighted=False)
        u_all_full = cox_hr_domain_psu_boot(X_full, time_yr, mort_all, w_elig, nonckd, full_psu_reps, 0, weighted=False)

        # Cause-specific Cox PH (survey-weighted)
        w_ht_asc = cox_hr_domain_psu_boot(X_asc, time_yr, mort_heart, w_elig, nonckd, full_psu_reps, 0, weighted=True)
        w_ht_full = cox_hr_domain_psu_boot(X_full, time_yr, mort_heart, w_elig, nonckd, full_psu_reps, 0, weighted=True)
        w_cvd_asc = cox_hr_domain_psu_boot(X_asc, time_yr, mort_cvd_comb, w_elig, nonckd, full_psu_reps, 0, weighted=True)
        w_cvd_full = cox_hr_domain_psu_boot(X_full, time_yr, mort_cvd_comb, w_elig, nonckd, full_psu_reps, 0, weighted=True)

        # Fine-Gray subdistribution hazard (survey-weighted competing risks)
        fg_ht_asc = fine_gray_shr_domain_psu_boot(X_asc, time_yr, status_heart, w_elig, nonckd, full_psu_reps, 0, weighted=True)
        fg_ht_full = fine_gray_shr_domain_psu_boot(X_full, time_yr, status_heart, w_elig, nonckd, full_psu_reps, 0, weighted=True)
        fg_cvd_asc = fine_gray_shr_domain_psu_boot(X_asc, time_yr, status_cvd, w_elig, nonckd, full_psu_reps, 0, weighted=True)
        fg_cvd_full = fine_gray_shr_domain_psu_boot(X_full, time_yr, status_cvd, w_elig, nonckd, full_psu_reps, 0, weighted=True)

        fp_cox_results[m_lbl] = {
            "all_cause_age_sex_cycle": w_all_asc,
            "all_cause_full_cardiometabolic": w_all_full,
            "all_cause_age_sex_cycle_unweighted": u_all_asc,
            "all_cause_full_cardiometabolic_unweighted": u_all_full,
            "heart_001_age_sex_cycle": w_ht_asc,
            "heart_001_full_cardiometabolic": w_ht_full,
            "cvd_001_005_age_sex_cycle": w_cvd_asc,
            "cvd_001_005_full_cardiometabolic": w_cvd_full,
            "fine_gray_heart_001_age_sex_cycle": fg_ht_asc,
            "fine_gray_heart_001_full_cardiometabolic": fg_ht_full,
            "fine_gray_cvd_001_005_age_sex_cycle": fg_cvd_asc,
            "fine_gray_cvd_001_005_full_cardiometabolic": fg_cvd_full,
        }

        for row_spec in [
            ("All_Cause", "Cox_SurveyWeighted", "Age+Sex+Cycle", w_all_asc["ahr"], w_all_asc["ci_lo"], w_all_asc["ci_hi"], w_all_asc["p_value"]),
            ("All_Cause", "Cox_SurveyWeighted", "Full_Cardiometabolic", w_all_full["ahr"], w_all_full["ci_lo"], w_all_full["ci_hi"], w_all_full["p_value"]),
            ("All_Cause", "Cox_Unweighted_Sens", "Age+Sex+Cycle", u_all_asc["ahr"], u_all_asc["ci_lo"], u_all_asc["ci_hi"], u_all_asc["p_value"]),
            ("All_Cause", "Cox_Unweighted_Sens", "Full_Cardiometabolic", u_all_full["ahr"], u_all_full["ci_lo"], u_all_full["ci_hi"], u_all_full["p_value"]),
            ("Heart_001", "CauseSpecific_Cox_Wtd", "Age+Sex+Cycle", w_ht_asc["ahr"], w_ht_asc["ci_lo"], w_ht_asc["ci_hi"], w_ht_asc["p_value"]),
            ("Heart_001", "CauseSpecific_Cox_Wtd", "Full_Cardiometabolic", w_ht_full["ahr"], w_ht_full["ci_lo"], w_ht_full["ci_hi"], w_ht_full["p_value"]),
            ("Heart_001", "FineGray_sHR_Wtd", "Age+Sex+Cycle", fg_ht_asc["shr"], fg_ht_asc["ci_lo"], fg_ht_asc["ci_hi"], fg_ht_asc["p_value"]),
            ("Heart_001", "FineGray_sHR_Wtd", "Full_Cardiometabolic", fg_ht_full["shr"], fg_ht_full["ci_lo"], fg_ht_full["ci_hi"], fg_ht_full["p_value"]),
            ("CVD_001_005", "CauseSpecific_Cox_Wtd", "Age+Sex+Cycle", w_cvd_asc["ahr"], w_cvd_asc["ci_lo"], w_cvd_asc["ci_hi"], w_cvd_asc["p_value"]),
            ("CVD_001_005", "CauseSpecific_Cox_Wtd", "Full_Cardiometabolic", w_cvd_full["ahr"], w_cvd_full["ci_lo"], w_cvd_full["ci_hi"], w_cvd_full["p_value"]),
            ("CVD_001_005", "FineGray_sHR_Wtd", "Age+Sex+Cycle", fg_cvd_asc["shr"], fg_cvd_asc["ci_lo"], fg_cvd_asc["ci_hi"], fg_cvd_asc["p_value"]),
            ("CVD_001_005", "FineGray_sHR_Wtd", "Full_Cardiometabolic", fg_cvd_full["shr"], fg_cvd_full["ci_lo"], fg_cvd_full["ci_hi"], fg_cvd_full["p_value"]),
        ]:
            comp_rows.append({
                "model": m_lbl,
                "contrast": "FP_NonCKD_vs_TN_NonCKD",
                "endpoint": row_spec[0],
                "estimator": row_spec[1],
                "adjustment": row_spec[2],
                "hr_or_shr": row_spec[3],
                "ci_lo": row_spec[4],
                "ci_hi": row_spec[5],
                "p_value": row_spec[6],
            })

        print(
            f"  [Wtd Cox/FG | {m_lbl}] All(a+s+c)={w_all_asc['ahr']:.3f} [{w_all_asc['ci_lo']:.3f},{w_all_asc['ci_hi']:.3f}] "
            f"| All(FULL)={w_all_full['ahr']:.3f} [{w_all_full['ci_lo']:.3f},{w_all_full['ci_hi']:.3f}] "
            f"| FG-Heart={fg_ht_asc['shr']:.3f} [{fg_ht_asc['ci_lo']:.3f},{fg_ht_asc['ci_hi']:.3f}] "
            f"| FG-CVD={fg_cvd_asc['shr']:.3f} [{fg_cvd_asc['ci_lo']:.3f},{fg_cvd_asc['ci_hi']:.3f}]",
            flush=True,
        )
    pd.DataFrame(fp_rows).to_csv(RESULTS_DIR / "exp19_mortality_false_positives.csv", index=False)
    pd.DataFrame(comp_rows).to_csv(RESULTS_DIR / "exp19_competing_risk_cox_fg.csv", index=False)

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
        st = group_mortality_stats(mk, time_yr, mort_all, mort_heart, mort_cvd_comb, w_elig, g_lbl)
        st["pct_of_cohort"] = round(100.0 * float(np.sum(mk)) / len(elig), 2)
        st["pct_of_cohort_weighted"] = round(100.0 * float(np.sum(w_elig[mk])) / float(np.sum(w_elig)), 2)
        conf_rows.append(st)
        print(
            f"  [A.2 Conformal {g_lbl:13s}] n={st['n']:5d} ({st['pct_of_cohort']:4.1f}%) | "
            f"All={st['all_cause_deaths']:3d} Heart={st['heart_disease_deaths']:2d} | wRate={st['weighted_all_cause_per_1000_py']:5.2f}/1k-py",
            flush=True,
        )
    lr_conf_all = logrank_test_multigroup(time_yr[valid_c], mort_all[valid_c], conf_grp[valid_c])
    lr_conf_heart = logrank_test_multigroup(time_yr[valid_c], mort_heart[valid_c], conf_grp[valid_c])
    X_conf = np.column_stack([
        (conf_grp == 1).astype(float),
        (conf_grp == 2).astype(float),
        age_s, sex_f, coh_i, coh_j,
    ])
    hr_ref_vs_skip = cox_hr_domain_psu_boot(X_conf, time_yr, mort_all, w_elig, valid_c, full_psu_reps, col_idx=0, weighted=True)
    hr_pri_vs_skip = cox_hr_domain_psu_boot(X_conf, time_yr, mort_all, w_elig, valid_c, full_psu_reps, col_idx=1, weighted=True)
    fg_ref_heart = fine_gray_shr_domain_psu_boot(X_conf, time_yr, status_heart, w_elig, valid_c, full_psu_reps, col_idx=0, weighted=True)
    fg_pri_heart = fine_gray_shr_domain_psu_boot(X_conf, time_yr, status_heart, w_elig, valid_c, full_psu_reps, col_idx=1, weighted=True)
    pd.DataFrame(conf_rows).to_csv(RESULTS_DIR / "exp19_mortality_conformal_safety.csv", index=False)

    # A.3: Harrell's C-index (full-design domain PSU replicates + Holm correction)
    kiq_e = elig["ckd_awareness_kiq022"].to_numpy(dtype=float)
    unaw_mask = (y_ckd == 1) & np.isfinite(kiq_e) & (kiq_e == 0)
    score_map_all = {
        "Age_Only": age_raw,
        "Simple_AgeSexDMHTN_LogReg_OOF": oof_p_s4,
        "Mod_Partial_SCORED_2007": sc_elig,
        "Tier_0_ZeroLab_LGBM": oof_p_0,
        "Tier_1B_Common10_LGBM": oof_p_1b,
    }
    cindex_rows = []
    for sub_lbl, sub_mk, ev_lbl, ev_arr in [
        ("All_Eligible_Adults", all_mask, "All_Cause_Mortality", mort_all),
        ("All_Eligible_Adults", all_mask, "Heart_Disease_UCOD001", mort_heart),
        ("All_Eligible_Adults", all_mask, "Combined_CVD_001_005", mort_cvd_comb),
        ("Undiagnosed_CKD_KIQ022", unaw_mask, "All_Cause_Mortality", mort_all),
        ("Baseline_NonCKD", nonckd, "All_Cause_Mortality", mort_all),
    ]:
        pts = {mk: harrell_c_index(time_yr[sub_mk], ev_arr[sub_mk], rv[sub_mk]) for mk, rv in score_map_all.items()}
        b_c = {mk: np.empty(N_BOOT, dtype=float) for mk in score_map_all}
        for b, (idx_b, _) in enumerate(full_psu_reps):
            keep = sub_mk[idx_b]
            si = idx_b[keep]
            tb = time_yr[si]
            eb = ev_arr[si]
            for mk, rv in score_map_all.items():
                b_c[mk][b] = harrell_c_index(tb, eb, rv[si])
        for mk in score_map_all:
            lo, hi = ci_pct(b_c[mk])
            if mk == "Mod_Partial_SCORED_2007":
                ds_pt, ds_lo, ds_hi, ds_p = 0.0, 0.0, 0.0, 1.0
            else:
                da = b_c[mk] - b_c["Mod_Partial_SCORED_2007"]
                ds_pt = pts[mk] - pts["Mod_Partial_SCORED_2007"]
                ds_lo, ds_hi = ci_pct(da)
                ds_p = boot_p_floor(da, 0.0)
            if mk == "Age_Only":
                da_pt, da_lo, da_hi, da_p = 0.0, 0.0, 0.0, 1.0
            else:
                da2 = b_c[mk] - b_c["Age_Only"]
                da_pt = pts[mk] - pts["Age_Only"]
                da_lo, da_hi = ci_pct(da2)
                da_p = boot_p_floor(da2, 0.0)
            cindex_rows.append({
                "cohort_subset": sub_lbl,
                "outcome": ev_lbl,
                "n": int(np.sum(sub_mk)),
                "events": int(np.sum(ev_arr[sub_mk])),
                "model": mk,
                "c_index": round(pts[mk], 4),
                "ci_lo": round(float(lo), 4),
                "ci_hi": round(float(hi), 4),
                "delta_vs_age": round(float(da_pt), 4),
                "delta_vs_age_ci_lo": round(float(da_lo), 4),
                "delta_vs_age_ci_hi": round(float(da_hi), 4),
                "delta_vs_age_p_raw": round(float(da_p), 5),
                "delta_vs_scored": round(float(ds_pt), 4),
                "delta_ci_lo": round(float(ds_lo), 4),
                "delta_ci_hi": round(float(ds_hi), 4),
                "delta_p_raw": round(float(ds_p), 5),
            })
        print(
            f"  [C-idx {sub_lbl:22s} | {ev_lbl:21s}] Age={pts['Age_Only']:.4f} | 4F={pts['Simple_AgeSexDMHTN_LogReg_OOF']:.4f} "
            f"| SCORED={pts['Mod_Partial_SCORED_2007']:.4f} | T0={pts['Tier_0_ZeroLab_LGBM']:.4f} | T1B={pts['Tier_1B_Common10_LGBM']:.4f}",
            flush=True,
        )

    idx_sc = [i for i, r in enumerate(cindex_rows) if r["model"] in ("Tier_0_ZeroLab_LGBM", "Tier_1B_Common10_LGBM")]
    holm_sc = {idx_sc[j]: float(v) for j, v in enumerate(holm_bonferroni([cindex_rows[i]["delta_p_raw"] for i in idx_sc]))}
    holm_ag = {idx_sc[j]: float(v) for j, v in enumerate(holm_bonferroni([cindex_rows[i]["delta_vs_age_p_raw"] for i in idx_sc]))}
    for i, r in enumerate(cindex_rows):
        r["delta_p_holm"] = round(holm_sc[i], 5) if i in holm_sc else 1.0
        r["delta_vs_age_p_holm"] = round(holm_ag[i], 5) if i in holm_ag else 1.0
    pd.DataFrame(cindex_rows).to_csv(RESULTS_DIR / "exp19_mortality_cindex.csv", index=False)

    # A.4: Age-Stratified C-Index & Incremental 5-Fold OOF Cox(Age + ML) Beyond Age (B=2000)
    print(f"\n  [A.4] Age-Stratified & Incremental Beyond-Age Mortality C-Index (B={N_BOOT_INC})...", flush=True)
    inc_rows = run_incremental_beyond_age(
        time_yr, mort_all, mort_heart, mort_cvd_comb,
        age_raw, age_5, age_s, sc_elig, oof_p_0, oof_p_1b, oof_p_s4,
        w_elig, fold_id, strata_comp, psu_all,
        n_boot_inc=N_BOOT_INC, seed=SEED + 100,
    )
    pd.DataFrame(inc_rows).to_csv(RESULTS_DIR / "exp19_mortality_incremental_beyond_age.csv", index=False)

    # ------------------------------------------------------------------
    # PART B: 10-Split Prospective-Style Rolling Cycle-by-Cycle Audit (H -> I -> J -> L)
    # ------------------------------------------------------------------
    print("\n=== Experiment 19 Part B: 10-Split Rolling Cycle-by-Cycle Audit (H -> I -> J -> L) ===", flush=True)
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
        sc_tr = compute_bang_scored_2007(d_tr)
        sc_te = compute_bang_scored_2007(d_te)
        kd_tr = compute_kdigo_screening_rule(d_tr).astype(bool)
        kd_te = compute_kdigo_screening_rule(d_te).astype(bool)

        per_seed = []
        for s_val in ROLL_SEEDS:
            sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=s_val)
            fi, ci = next(sss.split(d_tr[t1b_feats], y_tr))
            cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=s_val)
            oof1 = cross_val_predict(make_lgbm_pipe(s_val), d_tr[t1b_feats].iloc[fi], y_tr[fi], cv=cv5, method="predict_proba", n_jobs=1)[:, 1]
            a1, b1 = fit_global_platt(clip_logit(oof1), y_tr[fi])
            pf1 = make_lgbm_pipe(s_val).fit(d_tr[t1b_feats].iloc[fi], y_tr[fi])
            p_cal = sigmoid(a1 * clip_logit(pf1.predict_proba(d_tr[t1b_feats].iloc[ci])[:, 1]) + b1)
            p_te = sigmoid(a1 * clip_logit(pf1.predict_proba(d_te[t1b_feats])[:, 1]) + b1)

            q0_m, q1_m, _ = fit_weighted_group_quantiles(y_tr[ci], p_cal, ab_tr[ci], w_tr[ci], TARGET_ALPHA)
            in0_te = p_te <= np.array([q0_m[g] for g in ab_te])
            in1_te = (1.0 - p_te) <= np.array([q1_m[g] for g in ab_te])
            cm = weighted_conformal_metrics(y_te, in0_te, in1_te, w_te, ab_te, rc_te)

            sr = {
                "seed": s_val,
                "roc_auc": float(roc_auc_score(y_te, p_te)),
                "pr_auc": float(average_precision_score(y_te, p_te)),
                "brier": float(brier_score_loss(y_te, p_te)),
                "ece_10q": float(compute_ece(y_te, p_te, n_bins=10)),
                "sd_w_ckd_cov": float(cm["w_ckd_cov"]),
                "sd_w_cov_18_44": float(cm["w_cov_18_44"]),
                "sd_w_avg_set_size": float(cm["w_avg_set_size"]),
                "sd_w_pct_refer_01": float(cm["w_pct_refer_01"]),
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
                sr[f"{tag}_delta_wsens"] = ms_te - rs_te
                sr[f"{tag}_tests_saved_per_1000"] = saved_te
                sr[f"{tag}_budget_delta_missed_per_1000"] = m_b["ckd_missed_per_1000"] - r_b["ckd_missed_per_1000"]
            per_seed.append(sr)

        df_ps = pd.DataFrame(per_seed)
        s42 = df_ps[df_ps["seed"] == 42].iloc[0]
        rec = {
            "transition": step_name,
            "weight_regime": weight_regime,
            "n_splits": len(ROLL_SEEDS),
            "n_dev": int(len(d_tr)),
            "n_test": int(len(d_te)),
            "test_prev_w": round(float(np.sum(w_te[y_te == 1]) / np.sum(w_te)), 4),
            "roc_auc": round(float(df_ps["roc_auc"].mean()), 4),
            "roc_auc_sd": round(float(df_ps["roc_auc"].std(ddof=1)), 4),
            "pr_auc": round(float(df_ps["pr_auc"].mean()), 4),
            "brier": round(float(df_ps["brier"].mean()), 4),
            "ece_10q": round(float(df_ps["ece_10q"].mean()), 4),
            "ece_10q_sd": round(float(df_ps["ece_10q"].std(ddof=1)), 4),
            "sd_w_ckd_cov": round(float(df_ps["sd_w_ckd_cov"].mean()), 4),
            "sd_w_ckd_cov_sd": round(float(df_ps["sd_w_ckd_cov"].std(ddof=1)), 4),
            "sd_w_cov_18_44": round(float(df_ps["sd_w_cov_18_44"].mean()), 4),
            "sd_w_avg_set_size": round(float(df_ps["sd_w_avg_set_size"].mean()), 4),
            "sd_w_pct_refer_01": round(float(df_ps["sd_w_pct_refer_01"].mean()), 1),
        }
        for tag in ("kdigo", "scored"):
            rec[f"{tag}_delta_wsens"] = round(float(df_ps[f"{tag}_delta_wsens"].mean()), 4)
            rec[f"{tag}_delta_wsens_sd"] = round(float(df_ps[f"{tag}_delta_wsens"].std(ddof=1)), 4)
            rec[f"{tag}_delta_wsens_min"] = round(float(df_ps[f"{tag}_delta_wsens"].min()), 4)
            rec[f"{tag}_delta_wsens_max"] = round(float(df_ps[f"{tag}_delta_wsens"].max()), 4)
            rec[f"{tag}_tests_saved_per_1000"] = round(float(df_ps[f"{tag}_tests_saved_per_1000"].mean()), 1)
            rec[f"{tag}_tests_saved_sd"] = round(float(df_ps[f"{tag}_tests_saved_per_1000"].std(ddof=1)), 1)
            rec[f"{tag}_budget_delta_missed_per_1000"] = round(float(df_ps[f"{tag}_budget_delta_missed_per_1000"].mean()), 1)
            rec[f"seed42_{tag}_delta_wsens"] = round(float(s42[f"{tag}_delta_wsens"]), 4)
            rec[f"seed42_{tag}_tests_saved_per_1000"] = round(float(s42[f"{tag}_tests_saved_per_1000"]), 1)
        roll_rows.append(rec)
        print(
            f"  [{step_name:14s}] AUC={rec['roc_auc']:.4f}±{rec['roc_auc_sd']:.4f} ECE={rec['ece_10q']:.4f} "
            f"| KDIGO ΔwSens={rec['kdigo_delta_wsens']:+.4f}±{rec['kdigo_delta_wsens_sd']:.4f} (s42={rec['seed42_kdigo_delta_wsens']:+.4f}) "
            f"saved={rec['kdigo_tests_saved_per_1000']:+.1f}±{rec['kdigo_tests_saved_sd']:.1f} "
            f"| SCORED ΔwSens={rec['scored_delta_wsens']:+.4f}±{rec['scored_delta_wsens_sd']:.4f}",
            flush=True,
        )
    pd.DataFrame(roll_rows).to_csv(RESULTS_DIR / "exp19_rolling_cycle_audit.csv", index=False)

    out_json = {
        "seed": SEED,
        "rolling_seeds": ROLL_SEEDS,
        "race_at_inference": False,
        "mortality_cutoff": "2019-12-31 (CDC/NCHS Public-Use Linked Mortality Files)",
        "strata_design_note": (
            f"Composite (cohort x sdmvstra) yields {n_strata_comp} unique strata across H/I/J "
            f"(verified {strata_overlap} raw sdmvstra cross-cycle overlaps). Rao-Wu (m_h - 1) PSU replicates "
            "are drawn on the FULL eligible cohort and restricted to each domain INSIDE every replicate."
        ),
        "strata_overlap_across_cycles": strata_overlap,
        "n_composite_strata": n_strata_comp,
        "cause_of_death_note": (
            "NCHS UCOD_LEADING == 1 is Diseases of Heart only (NOT all CVD); UCOD 1 or 5 combines "
            "heart disease + cerebrovascular/stroke. UCOD 7 (diabetes) and 9 (nephritis/kidney) are counted only "
            "(too sparse for Cox/Fine-Gray in baseline non-CKD)."
        ),
        "cox_estimation_note": (
            "Primary: survey-weighted Breslow Cox PH & survey-weighted Fine-Gray subdistribution hazard (WTMEC2YR/3, normalized to mean 1) "
            "with FULL-DESIGN domain Rao-Wu PSU-cluster bootstrap 95% CIs (B=300, floor p=0.00664). Unweighted Cox reported as sensitivity."
        ),
        "simple_baseline_training_note": "Simple_AgeSexDMHTN_LogReg_OOF is trained on ckd_kdigo (NOT mortality) using 5-fold CV.",
        "zero_month_followup_clamped_count": zero_m_count,
        "n_boot": N_BOOT,
        "p_value_floor": round(2.0 / (N_BOOT + 1.0), 5),
        "n_boot_incremental": N_BOOT_INC,
        "p_value_floor_incremental": round(2.0 / (N_BOOT_INC + 1.0), 5),
        "fine_gray_censoring_note": "Pooled censoring KM G(t) is used across NHANES H/I/J despite shorter administrative follow-up in 2017-2018 (J); cycle-stratified censoring G(t) is noted as a limitation.",
        "unweighted_cox_sensitivity_note": "Unweighted Cox sensitivity uses Rao-Wu (m_h - 1) PSU draws without weight rescaling, yielding conservative CIs (~sqrt(2) wider).",
        "logrank_note": "logrank_test_multigroup is unweighted and unadjusted for age; age+sex+cycle-adjusted survey-weighted Cox HRs with full-design PSU CIs are the primary conformal-safety inference.",
        "n_eligible": int(len(elig)),
        "all_cause_deaths": int(mort_all.sum()),
        "heart_disease_deaths_ucod001": int(mort_heart.sum()),
        "combined_cvd_deaths_ucod001_005": int(mort_cvd_comb.sum()),
        "diabetes_deaths_ucod007": n_diab_death,
        "diabetes_deaths_nonckd_ucod007": n_diab_nonckd,
        "kidney_deaths_ucod009": n_kid_death,
        "kidney_deaths_nonckd_ucod009": n_kid_nonckd,
        "median_followup_months": round(float(np.median(permth)), 1),
        "conformal_empty_set_count": int(np.sum(conf_empty)),
        "false_positive_mortality": fp_rows,
        "false_positive_logrank": logrank_fp,
        "false_positive_cox_hr": fp_cox_results,
        "competing_risk_table": comp_rows,
        "km_curves_tier1b": km_curves_fp,
        "conformal_safety_mortality": conf_rows,
        "conformal_safety_logrank_all_cause": lr_conf_all,
        "conformal_safety_logrank_heart_001": lr_conf_heart,
        "conformal_safety_cox_refer_vs_skip": hr_ref_vs_skip,
        "conformal_safety_cox_priority_vs_skip": hr_pri_vs_skip,
        "conformal_safety_fg_refer_vs_skip_heart": fg_ref_heart,
        "conformal_safety_fg_priority_vs_skip_heart": fg_pri_heart,
        "mortality_cindex": cindex_rows,
        "mortality_incremental_beyond_age": inc_rows,
        "rolling_cycle_audit": roll_rows,
    }
    (RESULTS_DIR / "exp19_mortality_and_rolling_audit.json").write_text(
        json.dumps(out_json, indent=2, allow_nan=False), encoding="utf-8"
    )
    print("\nSaved all upgraded Experiment 19 outputs cleanly!", flush=True)


if __name__ == "__main__":
    main()
