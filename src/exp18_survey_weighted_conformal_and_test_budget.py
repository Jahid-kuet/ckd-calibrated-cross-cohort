"""Experiment 18 (Milestone 9): Survey-Design-Aware Group-Conditional Conformal
Prediction (SD-GC-MCP) & Fixed Lab-Test Budget Clinical Triage Evaluation.

Strictly RACE-FREE at inference across all methods (`TIER1_COMMON_FEATURES` only;
zero race/ethnicity input at prediction or quantile-selection time).

Part A — Survey-Design-Aware Group-Conditional Conformal (`SD-GC-MCP`):
         Incorporates CDC survey weights (`WTMEC2YR / 3.0` on NHANES 2013-2018)
         into exact finite-sample weighted split conformal quantiles (Tibshirani
         et al., NeurIPS 2019), evaluated under US population-weighted `WTPH2YR`
         (BIOPRO_L post-stratified to 253.64M) with 500 Rao-Wu PSU-cluster reps
         and replicate-level post-stratification + 10-split stability.
Part B — Fixed Lab-Test Budget Clinical Triage (Per 1,000 US Adults):
         Head-to-head comparison of `Mod_Partial_SCORED_ge_4`, `KDIGO_Guideline_Rule`,
         `Tier_0_ZeroLab_LGBM`, `Tier_1B_Common10_LGBM`, and `sd_age_class_gc_mcp`
         at matched lab-test budgets (overall & young-adult 18-44 CKD missed per
         1,000 US adults) and matched-sensitivity lab tests saved, with paired
         Rao-Wu 95% CIs.

Outputs:
  - results/exp18_survey_conformal_and_test_budget.json
  - results/exp18_survey_conformal_comparison.csv
  - results/exp18_survey_conformal_10splits.csv
  - results/exp18_test_budget_matched.csv
  - results/exp18_tests_saved_matched_sens.csv
  - results/exp18_test_budget_frontier.csv
  - docs/MILESTONE_9_SURVEY_CONFORMAL_AND_TEST_BUDGET.md
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit, cross_val_predict

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp17_core5_publication_rigor import (  # noqa: E402
    boot_two_sided_pvalue,
    ci_pct,
    load_biopro_adult_targets,
    make_lgbm_pipe,
    post_stratify_vector,
)
from exp4_multicalibration_fairness import RACE_LABELS, age_band_arr, fit_global_platt  # noqa: E402
from exp8_clinical_baselines_and_survey_weights import (  # noqa: E402
    compute_bang_scored_2007,
    compute_kdigo_screening_rule,
)
from harmonize import TIER1_COMMON_FEATURES  # noqa: E402
from metrics_utils import clip_logit, sigmoid  # noqa: E402

warnings.filterwarnings("ignore")

PROC_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
DOCS_DIR = ROOT / "docs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
DOCS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
SEEDS_10 = list(range(42, 52))
TARGET_ALPHA = 0.10
N_BOOT_PSU = 500


# ---------------------------------------------------------------------------
# Exact Finite-Sample Weighted Split Conformal Quantile (Tibshirani et al. 2019)
# ---------------------------------------------------------------------------
def weighted_exact_conformal_quantile(
    scores: np.ndarray,
    weights: np.ndarray,
    alpha: float,
) -> float:
    """Finite-sample weighted split conformal quantile.

    With equal positive weights, reduces identically to the exact unweighted
    k = ceil((n + 1) * (1 - alpha)) order statistic (e.g., n=100, alpha=0.10 -> 91.0).
    Uses conservative test-point weight w_test = max(weights).
    """
    s = np.asarray(scores, dtype=float)
    w = np.maximum(np.asarray(weights, dtype=float), 0.0)
    n = len(s)
    if n == 0 or float(np.sum(w)) <= 0.0:
        return 1.0
    order = np.argsort(s, kind="mergesort")
    s_s = s[order]
    w_s = w[order]
    w_test = float(np.max(w_s))
    # Tiny float eps avoids rounding 0.9000000000000001 past exact equal-weight rank
    cdf = np.cumsum(w_s) / (float(np.sum(w_s)) + w_test)
    hits = np.where(cdf + 1e-12 >= (1.0 - alpha))[0]
    if len(hits) == 0:
        return 1.0
    return float(s_s[int(hits[0])])


def weighted_ess(weights: np.ndarray) -> float:
    w = np.maximum(np.asarray(weights, dtype=float), 0.0)
    s2 = float(np.sum(w ** 2))
    return float((np.sum(w) ** 2) / s2) if s2 > 0.0 else 0.0


def fit_weighted_group_quantiles(
    y_cal: np.ndarray,
    p_cal: np.ndarray,
    g_cal: np.ndarray,
    w_cal: np.ndarray,
    alpha: float,
    min_group_ess: float = 25.0,
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    q0_glob = weighted_exact_conformal_quantile(p_cal[y_cal == 0], w_cal[y_cal == 0], alpha)
    q1_glob = weighted_exact_conformal_quantile(1.0 - p_cal[y_cal == 1], w_cal[y_cal == 1], alpha)
    q0_map, q1_map, ess_map = {}, {}, {}
    for g in sorted(set(g_cal)):
        m0 = (g_cal == g) & (y_cal == 0)
        m1 = (g_cal == g) & (y_cal == 1)
        e0 = weighted_ess(w_cal[m0]) if np.any(m0) else 0.0
        e1 = weighted_ess(w_cal[m1]) if np.any(m1) else 0.0
        ess_map[f"{g}__y0"] = round(e0, 1)
        ess_map[f"{g}__y1"] = round(e1, 1)
        sw0 = min(1.0, e0 / min_group_ess) if e0 > 0.0 else 0.0
        sw1 = min(1.0, e1 / min_group_ess) if e1 > 0.0 else 0.0
        qg0 = weighted_exact_conformal_quantile(p_cal[m0], w_cal[m0], alpha) if np.any(m0) else q0_glob
        qg1 = weighted_exact_conformal_quantile(1.0 - p_cal[m1], w_cal[m1], alpha) if np.any(m1) else q1_glob
        q0_map[g] = float(sw0 * qg0 + (1.0 - sw0) * q0_glob)
        q1_map[g] = float(sw1 * qg1 + (1.0 - sw1) * q1_glob)
    return q0_map, q1_map, ess_map


def weighted_conformal_metrics(
    y: np.ndarray,
    in0: np.ndarray,
    in1: np.ndarray,
    w: np.ndarray,
    ab: np.ndarray,
    rc: np.ndarray,
) -> dict[str, float]:
    wt = float(np.sum(w))
    m1 = y == 1
    m0 = y == 0
    sz = (in0.astype(float) + in1.astype(float))
    only0 = in0 & (~in1)
    both = in0 & in1
    out = {
        "w_ckd_cov": float(np.sum(w[m1 & in1]) / np.sum(w[m1])),
        "w_nonckd_cov": float(np.sum(w[m0 & in0]) / np.sum(w[m0])),
        "w_avg_set_size": float(np.sum(w * sz) / wt),
        "w_pct_skip_0": float(100.0 * np.sum(w[only0]) / wt),
        "w_pct_refer_01": float(100.0 * np.sum(w[both]) / wt),
    }
    for a in ["18-44", "45-64", "65+"]:
        ma = m1 & (ab == a)
        out[f"w_cov_{a.replace('-', '_').replace('+', '_plus')}"] = float(np.sum(w[ma & in1]) / np.sum(w[ma]))
    rc_covs = [float(np.sum(w[m1 & (rc == r) & in1]) / np.sum(w[m1 & (rc == r)])) for r in sorted(set(rc)) if np.any(m1 & (rc == r))]
    out["w_worst_race_cov"] = float(min(rc_covs))
    return out


def weighted_budget_metrics(
    flag: np.ndarray,
    y: np.ndarray,
    y_unaw: np.ndarray,
    y_hr: np.ndarray,
    w: np.ndarray,
    ab: np.ndarray,
) -> dict[str, float]:
    wt = float(np.sum(w))
    young = ab == "18-44"
    wt_y = float(np.sum(w[young]))
    return {
        "tests_per_1000": float(1000.0 * np.sum(w[flag]) / wt),
        "ckd_missed_per_1000": float(1000.0 * np.sum(w[(y == 1) & (~flag)]) / wt),
        "undiag_missed_per_1000": float(1000.0 * np.sum(w[y_unaw & (~flag)]) / wt),
        "high_risk_missed_per_1000": float(1000.0 * np.sum(w[(y_hr == 1) & (~flag)]) / wt),
        "young_18_44_ckd_missed_per_1000_young": float(1000.0 * np.sum(w[young & (y == 1) & (~flag)]) / wt_y),
        "w_sensitivity": float(np.sum(w[(y == 1) & flag]) / np.sum(w[y == 1])),
    }


def weighted_topk_threshold(scores: np.ndarray, weights: np.ndarray, target_frac: float) -> float:
    order = np.argsort(-scores, kind="mergesort")
    cum_w = np.cumsum(weights[order]) / float(np.sum(weights))
    idx = int(np.searchsorted(cum_w, target_frac, side="left"))
    idx = min(idx, len(scores) - 1)
    return float(scores[order[idx]])


def weighted_sens_threshold(scores: np.ndarray, y: np.ndarray, weights: np.ndarray, target_sens: float) -> float:
    pos = y == 1
    s_p = scores[pos]
    w_p = weights[pos]
    order = np.argsort(-s_p, kind="mergesort")
    cum_w = np.cumsum(w_p[order]) / float(np.sum(w_p))
    idx = int(np.searchsorted(cum_w, target_sens, side="left"))
    idx = min(idx, len(s_p) - 1)
    return float(s_p[order[idx]])


def tune_alpha_for_cal_budget(
    y_cal: np.ndarray,
    p_cal: np.ndarray,
    ab_cal: np.ndarray,
    w_cal: np.ndarray,
    target_test_frac: float,
) -> float:
    """Tune SD-GC-MCP alpha strictly on dev calibration split (ZERO test leakage!)
    to approximate target confirmatory lab referral fraction (~1 - P(conf neg {0})).
    """
    alphas = np.linspace(0.05, 0.55, 101)
    best_a, best_gap = 0.10, 1e9
    for a in alphas:
        q0_m, q1_m, _ = fit_weighted_group_quantiles(y_cal, p_cal, ab_cal, w_cal, float(a))
        q0_v = np.array([q0_m[g] for g in ab_cal])
        q1_v = np.array([q1_m[g] for g in ab_cal])
        flag = ~((p_cal <= q0_v) & (~((1.0 - p_cal) <= q1_v)))
        frac = float(np.sum(w_cal[flag]) / np.sum(w_cal))
        gap = abs(frac - target_test_frac)
        if gap < best_gap:
            best_gap = gap
            best_a = float(a)
    return best_a


def main() -> None:
    nh_dev = pd.read_csv(PROC_DIR / "nhanes_dev_2013_2018.csv")
    nh_l = pd.read_csv(PROC_DIR / "nhanes_2021_2023.csv")

    t0_feats = ["age", "sex_female", "bmi", "sbp", "dbp", "diabetes_hx", "hypertension_hx", "smoking_hx"]
    t1b_feats = list(TIER1_COMMON_FEATURES)

    y_dev = nh_dev["ckd_kdigo"].to_numpy(dtype=int)
    w_dev = nh_dev["wtmec2yr"].to_numpy(dtype=float) / 3.0  # Pooled 3-cycle CDC 6-year weight
    ab_dev = age_band_arr(nh_dev["age"].to_numpy(dtype=float))

    y_l = nh_l["ckd_kdigo"].to_numpy(dtype=int)
    y_hr_l = nh_l["ckd_kdigo_high_risk"].to_numpy(dtype=int)
    kiq_l = nh_l["ckd_awareness_kiq022"].to_numpy(dtype=float)
    y_unaw_l = (y_l == 1) & np.isfinite(kiq_l) & (kiq_l == 0)
    ab_l = age_band_arr(nh_l["age"].to_numpy(dtype=float))
    sex_l = nh_l["sex_female"].to_numpy(dtype=int)
    rc_code_l = pd.Series(nh_l["race_eth_code"]).fillna(7.0).astype(int).to_numpy()
    rc_l = pd.Series(nh_l["race_eth_code"].values).map(RACE_LABELS).fillna("Other/Multi-Racial").to_numpy()

    # Post-stratified WTPH2YR + 500 Rao-Wu (m_h - 1 = 1, 2x rescaled) PSU-cluster replicates
    w_raw = nh_l["wtph2yr"].to_numpy(dtype=float)
    tgt_3, tgt_2, ps_meta = load_biopro_adult_targets()
    w_ps, _ = post_stratify_vector(w_raw, ab_l, sex_l, rc_code_l, tgt_3, tgt_2)
    ps_total_m = float(np.sum(w_ps) / 1e6)

    strata = nh_l["sdmvstra"].to_numpy(dtype=int)
    psu = nh_l["sdmvpsu"].to_numpy(dtype=int)
    stratum_psu_idx = [
        [np.where((strata == st) & (psu == pv))[0] for pv in sorted(set(psu[strata == st]))]
        for st in sorted(set(strata))
    ]
    rng_p = np.random.default_rng(SEED)
    rep_idx, rep_w_ps = [], []
    for _ in range(N_BOOT_PSU):
        ip, wp = [], []
        for psu_list in stratum_psu_idx:
            m_h = len(psu_list)
            draw_n = max(1, m_h - 1)
            scale = float(m_h) / float(draw_n)
            for pk in rng_p.integers(0, m_h, size=draw_n):
                arr = psu_list[pk]
                ip.append(arr)
                wp.append(w_raw[arr] * scale)
        bi = np.concatenate(ip)
        bwp, _ = post_stratify_vector(np.concatenate(wp), ab_l[bi], sex_l[bi], rc_code_l[bi], tgt_3, tgt_2)
        rep_idx.append(bi)
        rep_w_ps.append(bwp)

    # Fit canonical Tier 0, Tier 1B (80/20 cal split), and Modified Partial SCORED on seed=42
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    fi, ci = next(sss.split(nh_dev[t1b_feats], y_dev))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # Tier 1B (strictly race-free)
    oof_1b = cross_val_predict(make_lgbm_pipe(SEED), nh_dev[t1b_feats].iloc[fi], y_dev[fi], cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    a1, b1 = fit_global_platt(clip_logit(oof_1b), y_dev[fi])
    pf_1b = make_lgbm_pipe(SEED).fit(nh_dev[t1b_feats].iloc[fi], y_dev[fi])
    p_cal_1b = sigmoid(a1 * clip_logit(pf_1b.predict_proba(nh_dev[t1b_feats].iloc[ci])[:, 1]) + b1)
    p_te_1b = sigmoid(a1 * clip_logit(pf_1b.predict_proba(nh_l[t1b_feats])[:, 1]) + b1)

    # Tier 0 Zero-Lab (strictly race-free)
    oof_0 = cross_val_predict(make_lgbm_pipe(SEED), nh_dev[t0_feats].iloc[fi], y_dev[fi], cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    a0, b0 = fit_global_platt(clip_logit(oof_0), y_dev[fi])
    pf_0 = make_lgbm_pipe(SEED).fit(nh_dev[t0_feats].iloc[fi], y_dev[fi])
    p_te_0 = sigmoid(a0 * clip_logit(pf_0.predict_proba(nh_l[t0_feats])[:, 1]) + b0)

    # Modified Partial SCORED (2007)
    sc_dev = compute_bang_scored_2007(nh_dev)
    sc_l = compute_bang_scored_2007(nh_l)
    sc_lr = LogisticRegression(C=100.0, solver="lbfgs", max_iter=1000).fit(sc_dev.reshape(-1, 1), y_dev)
    p_sc_l = sc_lr.predict_proba(sc_l.reshape(-1, 1))[:, 1]
    scored_ge4_l = sc_l >= 4.0
    kdigo_rule_l = compute_kdigo_screening_rule(nh_l).astype(bool)

    y_cal = y_dev[ci]
    w_cal = w_dev[ci]
    w_ones = np.ones_like(w_cal)
    ab_cal = ab_dev[ci]

    # ------------------------------------------------------------------
    # PART A: Survey-Design-Aware Group-Conditional Conformal (Race-Free)
    # ------------------------------------------------------------------
    print("=== Experiment 18 Part A: Survey-Design-Aware GC-MCP (SD-GC-MCP, Race-Free) ===", flush=True)

    def make_sets_4(y_c: np.ndarray, p_c: np.ndarray, ab_c: np.ndarray, w_c: np.ndarray, p_t: np.ndarray, ab_t: np.ndarray):
        wo = np.ones_like(w_c)
        # 1. unweighted class Mondrian
        q0_um = weighted_exact_conformal_quantile(p_c[y_c == 0], wo[y_c == 0], TARGET_ALPHA)
        q1_um = weighted_exact_conformal_quantile(1.0 - p_c[y_c == 1], wo[y_c == 1], TARGET_ALPHA)
        # 2. survey-weighted class Mondrian
        q0_wm = weighted_exact_conformal_quantile(p_c[y_c == 0], w_c[y_c == 0], TARGET_ALPHA)
        q1_wm = weighted_exact_conformal_quantile(1.0 - p_c[y_c == 1], w_c[y_c == 1], TARGET_ALPHA)
        # 3. unweighted Age x Class GC-MCP
        q0_ua, q1_ua, _ = fit_weighted_group_quantiles(y_c, p_c, ab_c, wo, TARGET_ALPHA)
        # 4. Survey-Design-Aware Age x Class GC-MCP (SD-GC-MCP)
        q0_wa, q1_wa, ess_wa = fit_weighted_group_quantiles(y_c, p_c, ab_c, w_c, TARGET_ALPHA)
        return {
            "unweighted_class_mondrian": (p_t <= q0_um, (1.0 - p_t) <= q1_um),
            "survey_weighted_class_mondrian": (p_t <= q0_wm, (1.0 - p_t) <= q1_wm),
            "unweighted_age_class_gc_mcp": (p_t <= np.array([q0_ua[g] for g in ab_t]), (1.0 - p_t) <= np.array([q1_ua[g] for g in ab_t])),
            "sd_age_class_gc_mcp": (p_t <= np.array([q0_wa[g] for g in ab_t]), (1.0 - p_t) <= np.array([q1_wa[g] for g in ab_t])),
        }, ess_wa

    sets_4, cell_ess = make_sets_4(y_cal, p_cal_1b, ab_cal, w_cal, p_te_1b, ab_l)
    print(f"  Calibration cell ESS (WTMEC2YR/3): {cell_ess}", flush=True)

    sd_rows = []
    rep_sd_cache: dict[str, dict[str, np.ndarray]] = {}
    pt_sd_cache: dict[str, dict[str, float]] = {}
    for m_name, (in0, in1) in sets_4.items():
        pt = weighted_conformal_metrics(y_l, in0, in1, w_ps, ab_l, rc_l)
        pt_sd_cache[m_name] = pt
        bm = {k: np.empty(N_BOOT_PSU, dtype=float) for k in pt.keys()}
        for b in range(N_BOOT_PSU):
            bi = rep_idx[b]
            bv = weighted_conformal_metrics(y_l[bi], in0[bi], in1[bi], rep_w_ps[b], ab_l[bi], rc_l[bi])
            for k, v in bv.items():
                bm[k][b] = v
        rep_sd_cache[m_name] = bm
        row = {"method": m_name, "race_at_inference": False}
        for k in pt.keys():
            lo, hi = ci_pct(bm[k])
            row[k] = round(pt[k], 4)
            row[f"{k}_ci_lo"] = round(lo, 4)
            row[f"{k}_ci_hi"] = round(hi, 4)
        sd_rows.append(row)
        print(
            f"  {m_name:32s} | wCKD={row['w_ckd_cov']:.4f} [{row['w_ckd_cov_ci_lo']:.4f},{row['w_ckd_cov_ci_hi']:.4f}] "
            f"| 18-44={row['w_cov_18_44']:.4f} | Size={row['w_avg_set_size']:.4f} | Refer={row['w_pct_refer_01']:.1f}%",
            flush=True,
        )
    pd.DataFrame(sd_rows).to_csv(RESULTS_DIR / "exp18_survey_conformal_comparison.csv", index=False)

    # Paired Rao-Wu diffs: sd_age_class_gc_mcp vs unweighted_age_class_gc_mcp
    sd_paired = {}
    for k in ["w_ckd_cov", "w_cov_18_44", "w_avg_set_size", "w_pct_refer_01"]:
        d_pt = pt_sd_cache["sd_age_class_gc_mcp"][k] - pt_sd_cache["unweighted_age_class_gc_mcp"][k]
        d_arr = rep_sd_cache["sd_age_class_gc_mcp"][k] - rep_sd_cache["unweighted_age_class_gc_mcp"][k]
        lo, hi = ci_pct(d_arr)
        sd_paired[k] = {
            "delta": round(float(d_pt), 4),
            "ci_lo": round(float(lo), 4),
            "ci_hi": round(float(hi), 4),
            "p_value": round(boot_two_sided_pvalue(d_arr), 5),
        }

    # 10-split stability of unweighted vs survey-design-aware Age x Class GC-MCP
    print("  Running 10-split stability (seeds 42..51)...", flush=True)
    sp10_recs = []
    for sd in SEEDS_10:
        sss_s = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=sd)
        fi_s, ci_s = next(sss_s.split(nh_dev[t1b_feats], y_dev))
        cv_s = StratifiedKFold(n_splits=5, shuffle=True, random_state=sd)
        oof_s = cross_val_predict(make_lgbm_pipe(sd), nh_dev[t1b_feats].iloc[fi_s], y_dev[fi_s], cv=cv_s, method="predict_proba", n_jobs=1)[:, 1]
        as0, bs0 = fit_global_platt(clip_logit(oof_s), y_dev[fi_s])
        pfs = make_lgbm_pipe(sd).fit(nh_dev[t1b_feats].iloc[fi_s], y_dev[fi_s])
        p_c_s = sigmoid(as0 * clip_logit(pfs.predict_proba(nh_dev[t1b_feats].iloc[ci_s])[:, 1]) + bs0)
        p_t_s = sigmoid(as0 * clip_logit(pfs.predict_proba(nh_l[t1b_feats])[:, 1]) + bs0)
        s4, _ = make_sets_4(y_dev[ci_s], p_c_s, ab_dev[ci_s], w_dev[ci_s], p_t_s, ab_l)
        for mk in ["unweighted_age_class_gc_mcp", "sd_age_class_gc_mcp"]:
            met = weighted_conformal_metrics(y_l, s4[mk][0], s4[mk][1], w_ps, ab_l, rc_l)
            sp10_recs.append({"seed": sd, "method": mk, **met})
    df_sp10 = pd.DataFrame(sp10_recs)
    sp10_summary = []
    for mk, grp in df_sp10.groupby("method", sort=False):
        row = {"method": mk, "n_splits": int(len(grp))}
        for col in ["w_ckd_cov", "w_cov_18_44", "w_cov_45_64", "w_cov_65_plus", "w_worst_race_cov", "w_avg_set_size", "w_pct_skip_0", "w_pct_refer_01"]:
            row[f"{col}_mean"] = round(float(grp[col].mean()), 4)
            row[f"{col}_sd"] = round(float(grp[col].std(ddof=1)), 4)
        sp10_summary.append(row)
    pd.DataFrame(sp10_summary).to_csv(RESULTS_DIR / "exp18_survey_conformal_10splits.csv", index=False)

    # ------------------------------------------------------------------
    # PART B: Fixed Lab-Test Budget Clinical Triage (Per 1,000 US Adults)
    # ------------------------------------------------------------------
    print("\n=== Experiment 18 Part B: Fixed Lab-Test Budget Triage (Per 1,000 US Adults) ===", flush=True)
    wt_tot = float(np.sum(w_ps))
    sc_budget = float(np.sum(w_ps[scored_ge4_l]) / wt_tot)
    kd_budget = float(np.sum(w_ps[kdigo_rule_l]) / wt_tot)
    print(f"  US Weighted Budgets: SCORED>=4 = {1000*sc_budget:.1f}/1000 | KDIGO Rule = {1000*kd_budget:.1f}/1000", flush=True)

    # Tune SD-GC-MCP alpha strictly on dev calibration split for each guideline budget (zero test leakage!)
    a_sc = tune_alpha_for_cal_budget(y_cal, p_cal_1b, ab_cal, w_cal, sc_budget)
    a_kd = tune_alpha_for_cal_budget(y_cal, p_cal_1b, ab_cal, w_cal, kd_budget)

    def sd_flag_for_alpha(alpha_val: float) -> np.ndarray:
        q0_m, q1_m, _ = fit_weighted_group_quantiles(y_cal, p_cal_1b, ab_cal, w_cal, alpha_val)
        q0_v = np.array([q0_m[g] for g in ab_l])
        q1_v = np.array([q1_m[g] for g in ab_l])
        return ~((p_te_1b <= q0_v) & (~((1.0 - p_te_1b) <= q1_v)))

    matched_rows = []
    for b_lbl, b_frac, ref_name, ref_flag, a_tuned in [
        ("Budget_SCORED_ge_4", sc_budget, "Mod_Partial_SCORED_ge_4", scored_ge4_l, a_sc),
        ("Budget_KDIGO_Rule", kd_budget, "KDIGO_Guideline_Rule", kdigo_rule_l, a_kd),
    ]:
        t0_thr = weighted_topk_threshold(p_te_0, w_ps, b_frac)
        t1b_thr = weighted_topk_threshold(p_te_1b, w_ps, b_frac)
        policies = [
            (ref_name, ref_flag, "reference"),
            ("Tier_0_ZeroLab_LGBM", p_te_0 >= t0_thr, "risk_matched"),
            ("Tier_1B_Common10_LGBM", p_te_1b >= t1b_thr, "risk_matched"),
            (f"SD_GC_MCP_cal_alpha_{a_tuned:.3f}", sd_flag_for_alpha(a_tuned), "cal_tuned_conformal"),
        ]
        ref_pt = weighted_budget_metrics(ref_flag, y_l, y_unaw_l, y_hr_l, w_ps, ab_l)
        ref_reps = [weighted_budget_metrics(ref_flag[rep_idx[b]], y_l[rep_idx[b]], y_unaw_l[rep_idx[b]], y_hr_l[rep_idx[b]], rep_w_ps[b], ab_l[rep_idx[b]]) for b in range(N_BOOT_PSU)]

        for p_name, fl, p_type in policies:
            pt = weighted_budget_metrics(fl, y_l, y_unaw_l, y_hr_l, w_ps, ab_l)
            reps = [weighted_budget_metrics(fl[rep_idx[b]], y_l[rep_idx[b]], y_unaw_l[rep_idx[b]], y_hr_l[rep_idx[b]], rep_w_ps[b], ab_l[rep_idx[b]]) for b in range(N_BOOT_PSU)]
            row = {"budget_label": b_lbl, "policy": p_name, "policy_type": p_type}
            for k in ["tests_per_1000", "ckd_missed_per_1000", "undiag_missed_per_1000", "high_risk_missed_per_1000", "young_18_44_ckd_missed_per_1000_young", "w_sensitivity"]:
                arr = np.array([r[k] for r in reps], dtype=float)
                lo, hi = ci_pct(arr)
                row[k] = round(pt[k], 2 if "per_1000" in k else 4)
                row[f"{k}_ci_lo"] = round(lo, 2 if "per_1000" in k else 4)
                row[f"{k}_ci_hi"] = round(hi, 2 if "per_1000" in k else 4)
            # Paired Rao-Wu diff vs guideline reference
            for dk in ["ckd_missed_per_1000", "undiag_missed_per_1000", "young_18_44_ckd_missed_per_1000_young"]:
                d_pt = pt[dk] - ref_pt[dk]
                d_arr = np.array([reps[b][dk] - ref_reps[b][dk] for b in range(N_BOOT_PSU)], dtype=float)
                lo, hi = ci_pct(d_arr)
                row[f"delta_{dk}"] = round(float(d_pt), 2)
                row[f"delta_{dk}_ci_lo"] = round(float(lo), 2)
                row[f"delta_{dk}_ci_hi"] = round(float(hi), 2)
                row[f"delta_{dk}_p"] = round(boot_two_sided_pvalue(d_arr), 5) if p_type != "reference" else 1.0
            matched_rows.append(row)
            print(
                f"  [{b_lbl}] {p_name:28s} | Test={row['tests_per_1000']:5.1f} | MissCKD={row['ckd_missed_per_1000']:5.1f} "
                f"(Δ={row['delta_ckd_missed_per_1000']:+5.1f}) | Miss18-44={row['young_18_44_ckd_missed_per_1000_young']:4.1f}",
                flush=True,
            )
    pd.DataFrame(matched_rows).to_csv(RESULTS_DIR / "exp18_test_budget_matched.csv", index=False)

    # Matched-sensitivity tests saved per 1,000 US adults (paired Rao-Wu CIs)
    saved_rows = []
    for ref_name, ref_flag in [("Mod_Partial_SCORED_ge_4", scored_ge4_l), ("KDIGO_Guideline_Rule", kdigo_rule_l)]:
        ref_sens = float(np.sum(w_ps[(y_l == 1) & ref_flag]) / np.sum(w_ps[y_l == 1]))
        ref_tests_reps = np.array([1000.0 * float(np.sum(rep_w_ps[b][ref_flag[rep_idx[b]]]) / np.sum(rep_w_ps[b])) for b in range(N_BOOT_PSU)])
        ref_tests_pt = 1000.0 * float(np.sum(w_ps[ref_flag]) / wt_tot)
        for m_lbl, pr in [("Tier_0_ZeroLab_LGBM", p_te_0), ("Tier_1B_Common10_LGBM", p_te_1b)]:
            thr_s = weighted_sens_threshold(pr, y_l, w_ps, ref_sens)
            fl = pr >= thr_s
            m_tests_pt = 1000.0 * float(np.sum(w_ps[fl]) / wt_tot)
            m_tests_reps = np.array([1000.0 * float(np.sum(rep_w_ps[b][fl[rep_idx[b]]]) / np.sum(rep_w_ps[b])) for b in range(N_BOOT_PSU)])
            saved_pt = ref_tests_pt - m_tests_pt
            saved_arr = ref_tests_reps - m_tests_reps
            lo, hi = ci_pct(saved_arr)
            saved_rows.append({
                "matched_to_reference": ref_name,
                "target_w_sensitivity": round(ref_sens, 4),
                "model": m_lbl,
                "ref_tests_per_1000": round(ref_tests_pt, 1),
                "model_tests_per_1000": round(m_tests_pt, 1),
                "tests_saved_per_1000": round(saved_pt, 1),
                "tests_saved_ci_lo": round(float(lo), 1),
                "tests_saved_ci_hi": round(float(hi), 1),
                "us_millions_tests_saved": round(saved_pt * ps_total_m / 1000.0, 2),
                "p_value": round(boot_two_sided_pvalue(saved_arr), 5),
            })
            print(
                f"  [Saved @ {ref_name}] {m_lbl:22s} | saved={saved_pt:5.1f}/1000 [{lo:.1f}, {hi:.1f}] "
                f"({saved_pt * ps_total_m / 1000.0:.1f}M US tests, p={boot_two_sided_pvalue(saved_arr):.5f})",
                flush=True,
            )
    pd.DataFrame(saved_rows).to_csv(RESULTS_DIR / "exp18_tests_saved_matched_sens.csv", index=False)

    # Full fixed-budget frontier + SD-GC-MCP alpha sweep
    frontier_rows = []
    for b_1k in [200, 250, 300, 350, 400, 450, 500, 600, 700, 800]:
        bf = b_1k / 1000.0
        for m_lbl, pr in [("Mod_Partial_SCORED_2007", p_sc_l), ("Tier_0_ZeroLab_LGBM", p_te_0), ("Tier_1B_Common10_LGBM", p_te_1b)]:
            thr = weighted_topk_threshold(pr, w_ps, bf)
            mt = weighted_budget_metrics(pr >= thr, y_l, y_unaw_l, y_hr_l, w_ps, ab_l)
            frontier_rows.append({"curve": m_lbl, "param": f"budget_{b_1k}", **{k: round(v, 3) for k, v in mt.items()}})
    for nom in [0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.95]:
        fl = sd_flag_for_alpha(1.0 - nom)
        mt = weighted_budget_metrics(fl, y_l, y_unaw_l, y_hr_l, w_ps, ab_l)
        frontier_rows.append({"curve": "SD_AgeClass_GC_MCP", "param": f"nom_{nom:.2f}", **{k: round(v, 3) for k, v in mt.items()}})
    pd.DataFrame(frontier_rows).to_csv(RESULTS_DIR / "exp18_test_budget_frontier.csv", index=False)

    # Save strict RFC 8259 JSON
    out_json = {
        "seed": SEED,
        "race_at_inference": False,
        "n_boot_psu": N_BOOT_PSU,
        "post_stratified_us_adults_millions": round(ps_total_m, 2),
        "calibration_cell_ess_wtmec2yr": cell_ess,
        "survey_conformal_comparison": sd_rows,
        "sd_vs_unweighted_paired_rw": sd_paired,
        "survey_conformal_10splits": sp10_summary,
        "test_budget_matched": matched_rows,
        "tests_saved_matched_sens": saved_rows,
        "test_budget_frontier": frontier_rows,
    }
    (RESULTS_DIR / "exp18_survey_conformal_and_test_budget.json").write_text(
        json.dumps(out_json, indent=2, allow_nan=False), encoding="utf-8"
    )

    # Auto-generate Milestone 9 Markdown doc directly from JSON (zero manual transcription)
    md = [
        "# Milestone 9 — Survey-Design-Aware Group Conformal (`SD-GC-MCP`) & Fixed Lab-Test Budget Evaluation",
        "",
        "> **Auto-generated directly from** `results/exp18_survey_conformal_and_test_budget.json` by `src/exp18_survey_weighted_conformal_and_test_budget.py`. "
        "All methods are **strictly race-free at inference** (`TIER1_COMMON_FEATURES` only). All population estimates use CDC phlebotomy weight **`WTPH2YR`** post-stratified to `BIOPRO_L` (`253.64M` adults) with **500 Rao–Wu (`m_h − 1 = 1, 2×` rescaled) PSU-cluster replicates** and replicate-level post-stratification. *(No priority/\"first\" claim is made.)*",
        "",
        "## 1. Survey-Design-Aware Group-Conditional Conformal (`SD-GC-MCP`, 90% Nominal)",
        "",
        "| Method | wCKD Cov [95% RW CI] | `18–44` wCov | `45–64` wCov | `65+` wCov | Worst Race wCov | wAvg Size | `{0}` Skip | `{0,1}` Refer |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sd_rows:
        md.append(
            f"| `{r['method']}` | {r['w_ckd_cov']:.4f} [{r['w_ckd_cov_ci_lo']:.4f}, {r['w_ckd_cov_ci_hi']:.4f}] | "
            f"{r['w_cov_18_44']:.4f} | {r['w_cov_45_64']:.4f} | {r['w_cov_65_plus']:.4f} | {r['w_worst_race_cov']:.4f} | "
            f"{r['w_avg_set_size']:.4f} | {r['w_pct_skip_0']:.1f}% | {r['w_pct_refer_01']:.1f}% |"
        )

    md += [
        "",
        f"**Paired Rao–Wu difference (`sd_age_class_gc_mcp − unweighted_age_class_gc_mcp`):** "
        f"`ΔwCKD = {sd_paired['w_ckd_cov']['delta']:+.4f} [{sd_paired['w_ckd_cov']['ci_lo']:+.4f}, {sd_paired['w_ckd_cov']['ci_hi']:+.4f}]`, "
        f"`Δ18–44 = {sd_paired['w_cov_18_44']['delta']:+.4f} [{sd_paired['w_cov_18_44']['ci_lo']:+.4f}, {sd_paired['w_cov_18_44']['ci_hi']:+.4f}]`, "
        f"`ΔSize = {sd_paired['w_avg_set_size']['delta']:+.4f} [{sd_paired['w_avg_set_size']['ci_lo']:+.4f}, {sd_paired['w_avg_set_size']['ci_hi']:+.4f}]`.",
        "",
        "## 2. Fixed Lab-Test Budget Triage (Per 1,000 US Adults, Paired Rao–Wu 95% CIs)",
        "",
        "| Budget | Policy | Tests / 1k | CKD Missed / 1k (`Δ` vs Ref) | Undiag. Missed / 1k | `18–44` Missed / 1k Young | wSens |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in matched_rows:
        d_str = "ref" if r["policy_type"] == "reference" else f"{r['delta_ckd_missed_per_1000']:+.1f} [{r['delta_ckd_missed_per_1000_ci_lo']:+.1f}, {r['delta_ckd_missed_per_1000_ci_hi']:+.1f}]"
        md.append(
            f"| `{r['budget_label']}` | `{r['policy']}` | {r['tests_per_1000']:.1f} | {r['ckd_missed_per_1000']:.1f} ({d_str}) | "
            f"{r['undiag_missed_per_1000']:.1f} | {r['young_18_44_ckd_missed_per_1000_young']:.1f} | {r['w_sensitivity']:.4f} |"
        )

    md += [
        "",
        "## 3. Lab Tests Saved at Matched Guideline CKD Sensitivity (Paired Rao–Wu 95% CIs)",
        "",
        "| Matched Reference | Target wSens | Model | Ref Tests / 1k | Model Tests / 1k | Saved / 1k [95% CI] | US Millions Saved | `p` |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for r in saved_rows:
        md.append(
            f"| `{r['matched_to_reference']}` | {r['target_w_sensitivity']:.4f} | `{r['model']}` | "
            f"{r['ref_tests_per_1000']:.1f} | {r['model_tests_per_1000']:.1f} | "
            f"**{r['tests_saved_per_1000']:.1f}** [{r['tests_saved_ci_lo']:.1f}, {r['tests_saved_ci_hi']:.1f}] | "
            f"{r['us_millions_tests_saved']:.2f}M | `{r['p_value']:.5f}` |"
        )

    md += [
        "",
        "![Survey-Design-Aware Conformal & Fixed Lab-Test Budget Evaluation](../figures/fig22_survey_conformal_and_test_budget.png)",
    ]
    (DOCS_DIR / "MILESTONE_9_SURVEY_CONFORMAL_AND_TEST_BUDGET.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\nSaved all Experiment 18 outputs and docs/MILESTONE_9_SURVEY_CONFORMAL_AND_TEST_BUDGET.md!", flush=True)


if __name__ == "__main__":
    main()
