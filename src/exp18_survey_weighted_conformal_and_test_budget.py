"""Experiment 18 (Milestone 9): Survey-Design-Aware Group-Conditional Conformal
Prediction (SD-GC-MCP) & Dev-Cal-Frozen Lab-Test Budget Clinical Triage Audit.

Strictly RACE-FREE at inference across all methods (`TIER1_COMMON_FEATURES` only;
zero race/ethnicity input at prediction or quantile-selection time).

Part A — Design-Weighted Group-Conditional Conformal Heuristic (`SD-GC-MCP`):
         Incorporates CDC survey design weights (`WTMEC2YR / 3.0` on NHANES 2013-2018)
         into a design-weighted split conformal heuristic with conservative padding
         `w_test = max(weights)` across distinct survey cycles (2013-2018 -> 2021-2023).
         NOTE: This is NOT a formal Tibshirani et al. (2019) covariate-shift finite-sample
         coverage guarantee: CDC design weights are not `dP_target / dP_source` density
         ratios, `w_test = max(w)` is conservative padding, and temporal shift between
         survey cycles is unmodeled. Evaluated under US population-weighted `WTPH2YR`
         (BIOPRO_L post-stratified to 253.64M) with 500 Rao-Wu PSU-cluster replicates
         and replicate-level post-stratification + 10-split stability.
         Prior literature: Wieczorek (design-based conformal prediction) and NHANES
         survey-weighted conformal (arXiv:2606.10563). Application novelty only (no
         methodology or priority/"first" claim).
Part B — Dev-Cal-Frozen Lab-Test Budget Triage & Cross-Cycle Shift Audit (Per 1,000 US Adults):
         All policy thresholds and `SD-GC-MCP` alpha values are selected STRICTLY on the
         2013-2018 dev-calibration split (`ci`, using `y_cal`, `w_cal = WTMEC2YR / 3.0`
         only — ZERO blind 2021-2023 test leakage), frozen, and evaluated blindly on
         NHANES 2021-2023. Reports both single-split Rao-Wu 95% CIs (note: `p = 0.00399`
         is the `B = 500` `(k+1)/(B+1)` floor) and 10-split dev-cal threshold-selection
         stability (`seeds 42..51`). Cross-cycle shift conflates population, measurement,
         and survey-weight (`WTMEC2YR/3 -> WTPH2YR`) differences.
Part C — Label-Efficient Local Threshold Recalibration (`NHANES 2021-2023`):
         Tests whether recalibrating sensitivity thresholds on `n_local in {100, 200, 500}`
         labelled local patients (20 repeated stratified splits, strictly disjoint holdout
         `ev_idx`, Nadeau-Bengio corrected resampled 95% CIs) recovers guideline sensitivity
         and lab-test savings compared with static 2013-2018 frozen thresholds.

Outputs:
  - results/exp18_survey_conformal_and_test_budget.json
  - results/exp18_survey_conformal_comparison.csv
  - results/exp18_survey_conformal_10splits.csv
  - results/exp18_test_budget_matched.csv
  - results/exp18_tests_saved_matched_sens.csv
  - results/exp18_test_budget_frontier.csv
  - results/exp18_test_budget_10splits.csv
  - results/exp18_tests_saved_10splits.csv
  - results/exp18_local_recalibration.csv
  - docs/MILESTONE_9_SURVEY_CONFORMAL_AND_TEST_BUDGET.md
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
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
# Design-Weighted Split Conformal Quantile Heuristic
# ---------------------------------------------------------------------------
def weighted_exact_conformal_quantile(
    scores: np.ndarray,
    weights: np.ndarray,
    alpha: float,
) -> float:
    """Design-weighted split conformal quantile heuristic.

    With equal positive weights, reduces identically to the exact unweighted
    k = ceil((n + 1) * (1 - alpha)) order statistic (e.g., n=100, alpha=0.10 -> 91.0).
    Uses conservative test-point padding w_test = max(weights). Across distinct CDC
    survey cycles (2013-2018 -> 2021-2023), survey design weights are NOT density
    ratios dP_target/dP_source and temporal shift is unmodeled, so this is a
    design-weighted heuristic rather than a formal Tibshirani (2019) guarantee.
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


def nadeau_bengio_summary(diffs: np.ndarray, n_train: int, n_test: int) -> dict[str, float]:
    """Nadeau-Bengio (2003) corrected resampled t-test summary for overlapping splits."""
    arr = np.asarray(diffs, dtype=float)
    k = len(arr)
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if k > 1 else 0.0
    se_nb = float(np.sqrt((1.0 / k + float(n_train) / float(n_test)) * (sd ** 2))) if k > 1 else 0.0
    if se_nb > 0.0:
        t_crit = float(stats.t.ppf(0.975, df=k - 1))
        t_stat = mean / se_nb
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df=k - 1))
    else:
        t_crit = 0.0
        p_val = 1.0
    return {
        "mean": mean,
        "sd": sd,
        "se_nb": se_nb,
        "ci_lo": mean - t_crit * se_nb,
        "ci_hi": mean + t_crit * se_nb,
        "p_val": p_val,
        "p05": float(np.percentile(arr, 5.0)),
        "p95": float(np.percentile(arr, 95.0)),
    }


def run_local_recalibration_experiment(
    y_l: np.ndarray,
    w_ps: np.ndarray,
    p_te_0: np.ndarray,
    p_te_1b: np.ndarray,
    scored_ge4_l: np.ndarray,
    kdigo_rule_l: np.ndarray,
    static_thresholds: dict[tuple[str, str], float],
    static_rows_map: dict[tuple[str, str], dict],
    ps_total_m: float,
) -> list[dict]:
    """Part C: Label-efficient local threshold recalibration on NHANES 2021-2023.

    For n_local in {100, 200, 500}, fits sensitivity-matching threshold strictly inside
    `loc_idx` (20 repeated stratified splits) and evaluates on strictly disjoint holdout
    `ev_idx` with Nadeau-Bengio (2003) corrected resampled 95% CIs.
    """
    print("\n=== Experiment 18 Part C: Label-Efficient Local Threshold Recalibration (20 Disjoint Splits) ===", flush=True)
    recs: list[dict] = []
    for ref_name, ref_flag in [
        ("Mod_Partial_SCORED_ge_4", scored_ge4_l),
        ("KDIGO_Guideline_Rule", kdigo_rule_l),
    ]:
        for m_lbl, p_te_m in [
            ("Tier_0_ZeroLab_LGBM", p_te_0),
            ("Tier_1B_Common10_LGBM", p_te_1b),
        ]:
            # n_local = 0 static 2013-2018 dev-cal frozen baseline row (seed 42 full blind test)
            sr = static_rows_map[(ref_name, m_lbl)]
            recs.append({
                "matched_to_reference": ref_name,
                "model": m_lbl,
                "n_local": 0,
                "n_splits": 1,
                "n_eval": int(len(y_l)),
                "holdout_ref_w_sensitivity_mean": float(sr["blind_ref_w_sensitivity"]),
                "holdout_model_w_sensitivity_mean": float(sr["blind_model_w_sensitivity"]),
                "delta_w_sensitivity_mean": float(sr["delta_blind_w_sensitivity"]),
                "delta_w_sensitivity_sd": 0.0,
                "delta_w_sensitivity_nb_ci_lo": float(sr["delta_blind_w_sensitivity_ci_lo"]),
                "delta_w_sensitivity_nb_ci_hi": float(sr["delta_blind_w_sensitivity_ci_hi"]),
                "tests_saved_per_1000_mean": float(sr["tests_saved_per_1000"]),
                "tests_saved_per_1000_sd": 0.0,
                "tests_saved_per_1000_nb_ci_lo": float(sr["tests_saved_ci_lo"]),
                "tests_saved_per_1000_nb_ci_hi": float(sr["tests_saved_ci_hi"]),
                "tests_saved_per_1000_nb_p": float(sr["p_value"]),
                "us_millions_tests_saved_mean": float(sr["us_millions_tests_saved"]),
                "gain_saved_vs_static_mean": 0.0,
                "gain_saved_vs_static_nb_ci_lo": 0.0,
                "gain_saved_vs_static_nb_ci_hi": 0.0,
                "gain_saved_vs_static_nb_p": 1.0,
                "pct_splits_within_2pp_sens": 100.0 if abs(float(sr["delta_blind_w_sensitivity"])) <= 0.02 else 0.0,
            })

            thr_dev = static_thresholds[(ref_name, m_lbl)]
            for n_local in [100, 200, 500]:
                sss_loc = StratifiedShuffleSplit(n_splits=20, train_size=n_local, random_state=SEED + n_local)
                ref_sens_list, mod_sens_list, d_sens_list = [], [], []
                saved_list, gain_list, within2_list = [], [], []
                for loc_idx, ev_idx in sss_loc.split(p_te_m.reshape(-1, 1), y_l):
                    assert set(loc_idx).isdisjoint(set(ev_idx)), "Local calibration and holdout sets must be disjoint!"
                    y_loc, w_loc, p_loc, r_loc = y_l[loc_idx], w_ps[loc_idx], p_te_m[loc_idx], ref_flag[loc_idx]
                    ref_sens_loc = float(np.sum(w_loc[(y_loc == 1) & r_loc]) / np.sum(w_loc[y_loc == 1]))
                    thr_loc = weighted_sens_threshold(p_loc, y_loc, w_loc, ref_sens_loc)

                    y_ev, w_ev, p_ev, r_ev = y_l[ev_idx], w_ps[ev_idx], p_te_m[ev_idx], ref_flag[ev_idx]
                    wt_ev = float(np.sum(w_ev))
                    wt_ev_pos = float(np.sum(w_ev[y_ev == 1]))
                    ref_sens_ev = float(np.sum(w_ev[(y_ev == 1) & r_ev]) / wt_ev_pos)
                    fl_loc_ev = p_ev >= thr_loc
                    mod_sens_ev = float(np.sum(w_ev[(y_ev == 1) & fl_loc_ev]) / wt_ev_pos)
                    ds_ev = mod_sens_ev - ref_sens_ev

                    ref_t_ev = 1000.0 * float(np.sum(w_ev[r_ev]) / wt_ev)
                    mod_t_ev = 1000.0 * float(np.sum(w_ev[fl_loc_ev]) / wt_ev)
                    sv_ev = ref_t_ev - mod_t_ev

                    fl_stat_ev = p_ev >= thr_dev
                    stat_t_ev = 1000.0 * float(np.sum(w_ev[fl_stat_ev]) / wt_ev)
                    sv_stat_ev = ref_t_ev - stat_t_ev

                    ref_sens_list.append(ref_sens_ev)
                    mod_sens_list.append(mod_sens_ev)
                    d_sens_list.append(ds_ev)
                    saved_list.append(sv_ev)
                    gain_list.append(sv_ev - sv_stat_ev)
                    within2_list.append(1.0 if abs(ds_ev) <= 0.02 else 0.0)

                n_ev = int(len(y_l) - n_local)
                nb_ds = nadeau_bengio_summary(np.array(d_sens_list), n_local, n_ev)
                nb_sv = nadeau_bengio_summary(np.array(saved_list), n_local, n_ev)
                nb_gn = nadeau_bengio_summary(np.array(gain_list), n_local, n_ev)
                recs.append({
                    "matched_to_reference": ref_name,
                    "model": m_lbl,
                    "n_local": int(n_local),
                    "n_splits": 20,
                    "n_eval": n_ev,
                    "holdout_ref_w_sensitivity_mean": round(float(np.mean(ref_sens_list)), 4),
                    "holdout_model_w_sensitivity_mean": round(float(np.mean(mod_sens_list)), 4),
                    "delta_w_sensitivity_mean": round(nb_ds["mean"], 4),
                    "delta_w_sensitivity_sd": round(nb_ds["sd"], 4),
                    "delta_w_sensitivity_nb_ci_lo": round(nb_ds["ci_lo"], 4),
                    "delta_w_sensitivity_nb_ci_hi": round(nb_ds["ci_hi"], 4),
                    "tests_saved_per_1000_mean": round(nb_sv["mean"], 1),
                    "tests_saved_per_1000_sd": round(nb_sv["sd"], 1),
                    "tests_saved_per_1000_nb_ci_lo": round(nb_sv["ci_lo"], 1),
                    "tests_saved_per_1000_nb_ci_hi": round(nb_sv["ci_hi"], 1),
                    "tests_saved_per_1000_nb_p": round(nb_sv["p_val"], 5),
                    "us_millions_tests_saved_mean": round(nb_sv["mean"] * ps_total_m / 1000.0, 2),
                    "gain_saved_vs_static_mean": round(nb_gn["mean"], 1),
                    "gain_saved_vs_static_nb_ci_lo": round(nb_gn["ci_lo"], 1),
                    "gain_saved_vs_static_nb_ci_hi": round(nb_gn["ci_hi"], 1),
                    "gain_saved_vs_static_nb_p": round(nb_gn["p_val"], 5),
                    "pct_splits_within_2pp_sens": round(100.0 * float(np.mean(within2_list)), 1),
                })
                print(
                    f"  [LocalRecal n={n_local:3d} | {ref_name:23s} | {m_lbl:21s}] "
                    f"ΔwSens={nb_ds['mean']:+.4f} [{nb_ds['ci_lo']:+.4f},{nb_ds['ci_hi']:+.4f}] | "
                    f"saved={nb_sv['mean']:+5.1f}/1k [{nb_sv['ci_lo']:+.1f},{nb_sv['ci_hi']:+.1f}] "
                    f"| gain vs static={nb_gn['mean']:+5.1f}",
                    flush=True,
                )
    return recs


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
    p_cal_0 = sigmoid(a0 * clip_logit(pf_0.predict_proba(nh_dev[t0_feats].iloc[ci])[:, 1]) + b0)
    p_te_0 = sigmoid(a0 * clip_logit(pf_0.predict_proba(nh_l[t0_feats])[:, 1]) + b0)

    # Modified Partial SCORED (2007) — fitted strictly on fi to match Tier 0 / Tier 1B
    sc_dev = compute_bang_scored_2007(nh_dev)
    sc_l = compute_bang_scored_2007(nh_l)
    sc_lr = LogisticRegression(C=100.0, solver="lbfgs", max_iter=1000).fit(sc_dev[fi].reshape(-1, 1), y_dev[fi])
    p_sc_cal = sc_lr.predict_proba(sc_dev[ci].reshape(-1, 1))[:, 1]
    p_sc_l = sc_lr.predict_proba(sc_l.reshape(-1, 1))[:, 1]
    scored_ge4_cal = sc_dev[ci] >= 4.0
    kdigo_rule_cal = compute_kdigo_screening_rule(nh_dev.iloc[ci]).astype(bool)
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

    # 10-split stability of Part A (SD-GC-MCP) AND Part B (dev-cal-frozen threshold-selection variance)
    print("  Running 10-split stability for Part A & Part B thresholds (seeds 42..51)...", flush=True)
    sp10_recs = []
    b10_budget_recs = []
    b10_saved_recs = []
    for sd in SEEDS_10:
        sss_s = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=sd)
        fi_s, ci_s = next(sss_s.split(nh_dev[t1b_feats], y_dev))
        cv_s = StratifiedKFold(n_splits=5, shuffle=True, random_state=sd)
        oof_s = cross_val_predict(make_lgbm_pipe(sd), nh_dev[t1b_feats].iloc[fi_s], y_dev[fi_s], cv=cv_s, method="predict_proba", n_jobs=1)[:, 1]
        as0, bs0 = fit_global_platt(clip_logit(oof_s), y_dev[fi_s])
        pfs = make_lgbm_pipe(sd).fit(nh_dev[t1b_feats].iloc[fi_s], y_dev[fi_s])
        p_cal_1b_s = sigmoid(as0 * clip_logit(pfs.predict_proba(nh_dev[t1b_feats].iloc[ci_s])[:, 1]) + bs0)
        p_te_1b_s = sigmoid(as0 * clip_logit(pfs.predict_proba(nh_l[t1b_feats])[:, 1]) + bs0)

        oof_0_s = cross_val_predict(make_lgbm_pipe(sd), nh_dev[t0_feats].iloc[fi_s], y_dev[fi_s], cv=cv_s, method="predict_proba", n_jobs=1)[:, 1]
        a0_s, b0_s = fit_global_platt(clip_logit(oof_0_s), y_dev[fi_s])
        pf0_s = make_lgbm_pipe(sd).fit(nh_dev[t0_feats].iloc[fi_s], y_dev[fi_s])
        p_cal_0_s = sigmoid(a0_s * clip_logit(pf0_s.predict_proba(nh_dev[t0_feats].iloc[ci_s])[:, 1]) + b0_s)
        p_te_0_s = sigmoid(a0_s * clip_logit(pf0_s.predict_proba(nh_l[t0_feats])[:, 1]) + b0_s)

        y_cal_s = y_dev[ci_s]
        w_cal_s = w_dev[ci_s]
        ab_cal_s = ab_dev[ci_s]
        wt_cal_s = float(np.sum(w_cal_s))

        s4, _ = make_sets_4(y_cal_s, p_cal_1b_s, ab_cal_s, w_cal_s, p_te_1b_s, ab_l)
        for mk in ["unweighted_age_class_gc_mcp", "sd_age_class_gc_mcp"]:
            met = weighted_conformal_metrics(y_l, s4[mk][0], s4[mk][1], w_ps, ab_l, rc_l)
            sp10_recs.append({"seed": sd, "method": mk, **met})

        # Part B 10-split dev-cal-frozen threshold-selection stability (zero test leakage)
        sc_ge4_cal_s = sc_dev[ci_s] >= 4.0
        kd_rule_cal_s = compute_kdigo_screening_rule(nh_dev.iloc[ci_s]).astype(bool)
        sc_budget_cal_s = float(np.sum(w_cal_s[sc_ge4_cal_s]) / wt_cal_s)
        kd_budget_cal_s = float(np.sum(w_cal_s[kd_rule_cal_s]) / wt_cal_s)

        for b_lbl, b_frac_s, ref_flag_l_s in [
            ("Budget_SCORED_ge_4", sc_budget_cal_s, scored_ge4_l),
            ("Budget_KDIGO_Rule", kd_budget_cal_s, kdigo_rule_l),
        ]:
            t0_thr_s = weighted_topk_threshold(p_cal_0_s, w_cal_s, b_frac_s)
            t1b_thr_s = weighted_topk_threshold(p_cal_1b_s, w_cal_s, b_frac_s)
            a_sd_s = tune_alpha_for_cal_budget(y_cal_s, p_cal_1b_s, ab_cal_s, w_cal_s, sc_budget_cal_s if b_lbl == "Budget_SCORED_ge_4" else kd_budget_cal_s)
            q0_ms, q1_ms, _ = fit_weighted_group_quantiles(y_cal_s, p_cal_1b_s, ab_cal_s, w_cal_s, a_sd_s)
            sd_fl_s = ~((p_te_1b_s <= np.array([q0_ms[g] for g in ab_l])) & (~((1.0 - p_te_1b_s) <= np.array([q1_ms[g] for g in ab_l]))))
            ref_m_s = weighted_budget_metrics(ref_flag_l_s, y_l, y_unaw_l, y_hr_l, w_ps, ab_l)
            for p_name_s, fl_s in [
                ("Tier_0_ZeroLab_LGBM", p_te_0_s >= t0_thr_s),
                ("Tier_1B_Common10_LGBM", p_te_1b_s >= t1b_thr_s),
                ("SD_GC_MCP_cal_tuned", sd_fl_s),
            ]:
                ms = weighted_budget_metrics(fl_s, y_l, y_unaw_l, y_hr_l, w_ps, ab_l)
                b10_budget_recs.append({
                    "seed": sd,
                    "budget_label": b_lbl,
                    "policy": p_name_s,
                    "tests_per_1000": ms["tests_per_1000"],
                    "delta_tests_per_1000": ms["tests_per_1000"] - ref_m_s["tests_per_1000"],
                    "ckd_missed_per_1000": ms["ckd_missed_per_1000"],
                    "delta_ckd_missed_per_1000": ms["ckd_missed_per_1000"] - ref_m_s["ckd_missed_per_1000"],
                    "young_18_44_ckd_missed_per_1000_young": ms["young_18_44_ckd_missed_per_1000_young"],
                    "w_sensitivity": ms["w_sensitivity"],
                })

        wt_l_tot_s = float(np.sum(w_ps))
        for ref_name_s, ref_flag_cal_s, ref_flag_l_s in [
            ("Mod_Partial_SCORED_ge_4", sc_ge4_cal_s, scored_ge4_l),
            ("KDIGO_Guideline_Rule", kd_rule_cal_s, kdigo_rule_l),
        ]:
            ref_sens_cal_s = float(np.sum(w_cal_s[(y_cal_s == 1) & ref_flag_cal_s]) / np.sum(w_cal_s[y_cal_s == 1]))
            ref_sens_b_s = float(np.sum(w_ps[(y_l == 1) & ref_flag_l_s]) / np.sum(w_ps[y_l == 1]))
            ref_t_b_s = 1000.0 * float(np.sum(w_ps[ref_flag_l_s]) / wt_l_tot_s)
            for m_lbl_s, p_cal_ms, p_te_ms in [
                ("Tier_0_ZeroLab_LGBM", p_cal_0_s, p_te_0_s),
                ("Tier_1B_Common10_LGBM", p_cal_1b_s, p_te_1b_s),
            ]:
                thr_ms = weighted_sens_threshold(p_cal_ms, y_cal_s, w_cal_s, ref_sens_cal_s)
                fl_ms = p_te_ms >= thr_ms
                m_sens_b_s = float(np.sum(w_ps[(y_l == 1) & fl_ms]) / np.sum(w_ps[y_l == 1]))
                m_t_b_s = 1000.0 * float(np.sum(w_ps[fl_ms]) / wt_l_tot_s)
                sv_s = ref_t_b_s - m_t_b_s
                b10_saved_recs.append({
                    "seed": sd,
                    "matched_to_reference": ref_name_s,
                    "model": m_lbl_s,
                    "cal_target_w_sensitivity": ref_sens_cal_s,
                    "blind_model_w_sensitivity": m_sens_b_s,
                    "delta_blind_w_sensitivity": m_sens_b_s - ref_sens_b_s,
                    "tests_saved_per_1000": sv_s,
                    "us_millions_tests_saved": sv_s * ps_total_m / 1000.0,
                })

    df_sp10 = pd.DataFrame(sp10_recs)
    sp10_summary = []
    for mk, grp in df_sp10.groupby("method", sort=False):
        row = {"method": mk, "n_splits": int(len(grp))}
        for col in ["w_ckd_cov", "w_cov_18_44", "w_cov_45_64", "w_cov_65_plus", "w_worst_race_cov", "w_avg_set_size", "w_pct_skip_0", "w_pct_refer_01"]:
            row[f"{col}_mean"] = round(float(grp[col].mean()), 4)
            row[f"{col}_sd"] = round(float(grp[col].std(ddof=1)), 4)
        sp10_summary.append(row)
    pd.DataFrame(sp10_summary).to_csv(RESULTS_DIR / "exp18_survey_conformal_10splits.csv", index=False)

    df_b10_bud = pd.DataFrame(b10_budget_recs)
    b10_budget_summary = []
    for (bl, pol), grp in df_b10_bud.groupby(["budget_label", "policy"], sort=False):
        b10_budget_summary.append({
            "budget_label": bl,
            "policy": pol,
            "n_splits": int(len(grp)),
            "tests_per_1000_mean": round(float(grp["tests_per_1000"].mean()), 1),
            "tests_per_1000_sd": round(float(grp["tests_per_1000"].std(ddof=1)), 1),
            "tests_per_1000_min": round(float(grp["tests_per_1000"].min()), 1),
            "tests_per_1000_max": round(float(grp["tests_per_1000"].max()), 1),
            "delta_tests_per_1000_mean": round(float(grp["delta_tests_per_1000"].mean()), 1),
            "delta_tests_per_1000_sd": round(float(grp["delta_tests_per_1000"].std(ddof=1)), 1),
            "ckd_missed_per_1000_mean": round(float(grp["ckd_missed_per_1000"].mean()), 2),
            "ckd_missed_per_1000_sd": round(float(grp["ckd_missed_per_1000"].std(ddof=1)), 2),
            "ckd_missed_per_1000_min": round(float(grp["ckd_missed_per_1000"].min()), 2),
            "ckd_missed_per_1000_max": round(float(grp["ckd_missed_per_1000"].max()), 2),
            "delta_ckd_missed_per_1000_mean": round(float(grp["delta_ckd_missed_per_1000"].mean()), 2),
            "delta_ckd_missed_per_1000_sd": round(float(grp["delta_ckd_missed_per_1000"].std(ddof=1)), 2),
            "delta_ckd_missed_per_1000_min": round(float(grp["delta_ckd_missed_per_1000"].min()), 2),
            "delta_ckd_missed_per_1000_max": round(float(grp["delta_ckd_missed_per_1000"].max()), 2),
            "young_18_44_ckd_missed_mean": round(float(grp["young_18_44_ckd_missed_per_1000_young"].mean()), 2),
            "young_18_44_ckd_missed_sd": round(float(grp["young_18_44_ckd_missed_per_1000_young"].std(ddof=1)), 2),
            "w_sensitivity_mean": round(float(grp["w_sensitivity"].mean()), 4),
            "w_sensitivity_sd": round(float(grp["w_sensitivity"].std(ddof=1)), 4),
        })
    pd.DataFrame(b10_budget_summary).to_csv(RESULTS_DIR / "exp18_test_budget_10splits.csv", index=False)

    df_b10_sv = pd.DataFrame(b10_saved_recs)
    b10_saved_summary = []
    for (rn, ml), grp in df_b10_sv.groupby(["matched_to_reference", "model"], sort=False):
        b10_saved_summary.append({
            "matched_to_reference": rn,
            "model": ml,
            "n_splits": int(len(grp)),
            "cal_target_w_sensitivity_mean": round(float(grp["cal_target_w_sensitivity"].mean()), 4),
            "cal_target_w_sensitivity_sd": round(float(grp["cal_target_w_sensitivity"].std(ddof=1)), 4),
            "blind_model_w_sensitivity_mean": round(float(grp["blind_model_w_sensitivity"].mean()), 4),
            "blind_model_w_sensitivity_sd": round(float(grp["blind_model_w_sensitivity"].std(ddof=1)), 4),
            "delta_blind_w_sensitivity_mean": round(float(grp["delta_blind_w_sensitivity"].mean()), 4),
            "delta_blind_w_sensitivity_sd": round(float(grp["delta_blind_w_sensitivity"].std(ddof=1)), 4),
            "delta_blind_w_sensitivity_min": round(float(grp["delta_blind_w_sensitivity"].min()), 4),
            "delta_blind_w_sensitivity_max": round(float(grp["delta_blind_w_sensitivity"].max()), 4),
            "tests_saved_per_1000_mean": round(float(grp["tests_saved_per_1000"].mean()), 1),
            "tests_saved_per_1000_sd": round(float(grp["tests_saved_per_1000"].std(ddof=1)), 1),
            "tests_saved_per_1000_min": round(float(grp["tests_saved_per_1000"].min()), 1),
            "tests_saved_per_1000_max": round(float(grp["tests_saved_per_1000"].max()), 1),
            "us_millions_tests_saved_mean": round(float(grp["us_millions_tests_saved"].mean()), 2),
            "us_millions_tests_saved_sd": round(float(grp["us_millions_tests_saved"].std(ddof=1)), 2),
        })
    pd.DataFrame(b10_saved_summary).to_csv(RESULTS_DIR / "exp18_tests_saved_10splits.csv", index=False)

    # ------------------------------------------------------------------
    # PART B: Dev-Cal-Frozen Lab-Test Budget Triage & Temporal Drift Audit
    # ------------------------------------------------------------------
    print("\n=== Experiment 18 Part B: Dev-Cal-Frozen Lab-Test Budget Triage (Zero Test Leakage) ===", flush=True)
    wt_cal_tot = float(np.sum(w_cal))
    wt_tot = float(np.sum(w_ps))
    # Target guideline budgets strictly on dev-cal (2013-2018, w_cal = WTMEC2YR / 3.0)
    sc_budget_cal = float(np.sum(w_cal[scored_ge4_cal]) / wt_cal_tot)
    kd_budget_cal = float(np.sum(w_cal[kdigo_rule_cal]) / wt_cal_tot)
    sc_budget_blind = float(np.sum(w_ps[scored_ge4_l]) / wt_tot)
    kd_budget_blind = float(np.sum(w_ps[kdigo_rule_l]) / wt_tot)
    print(
        f"  Dev-Cal Budgets (2013-18): SCORED>=4 = {1000*sc_budget_cal:.1f}/1000 | KDIGO Rule = {1000*kd_budget_cal:.1f}/1000\n"
        f"  Blind 2021-23 Ref Budgets: SCORED>=4 = {1000*sc_budget_blind:.1f}/1000 | KDIGO Rule = {1000*kd_budget_blind:.1f}/1000",
        flush=True,
    )

    # Tune SD-GC-MCP alpha strictly on dev calibration split for each dev-cal guideline budget (ZERO test leakage!)
    a_sc = tune_alpha_for_cal_budget(y_cal, p_cal_1b, ab_cal, w_cal, sc_budget_cal)
    a_kd = tune_alpha_for_cal_budget(y_cal, p_cal_1b, ab_cal, w_cal, kd_budget_cal)

    def sd_flag_for_alpha(alpha_val: float, p_eval: np.ndarray, ab_eval: np.ndarray) -> np.ndarray:
        q0_m, q1_m, _ = fit_weighted_group_quantiles(y_cal, p_cal_1b, ab_cal, w_cal, alpha_val)
        q0_v = np.array([q0_m[g] for g in ab_eval])
        q1_v = np.array([q1_m[g] for g in ab_eval])
        return ~((p_eval <= q0_v) & (~((1.0 - p_eval) <= q1_v)))

    matched_rows = []
    for b_lbl, b_frac_cal, ref_name, ref_flag_cal, ref_flag_l, a_tuned in [
        ("Budget_SCORED_ge_4", sc_budget_cal, "Mod_Partial_SCORED_ge_4", scored_ge4_cal, scored_ge4_l, a_sc),
        ("Budget_KDIGO_Rule", kd_budget_cal, "KDIGO_Guideline_Rule", kdigo_rule_cal, kdigo_rule_l, a_kd),
    ]:
        # Freeze ALL thresholds strictly on dev-cal (ci) — NEVER touch test data!
        t0_thr = weighted_topk_threshold(p_cal_0, w_cal, b_frac_cal)
        t1b_thr = weighted_topk_threshold(p_cal_1b, w_cal, b_frac_cal)
        sd_flag_cal = sd_flag_for_alpha(a_tuned, p_cal_1b, ab_cal)
        sd_flag_l = sd_flag_for_alpha(a_tuned, p_te_1b, ab_l)

        policies = [
            (ref_name, ref_flag_cal, ref_flag_l, "reference", "fixed_rule"),
            ("Tier_0_ZeroLab_LGBM", p_cal_0 >= t0_thr, p_te_0 >= t0_thr, "risk_matched", f"p>={t0_thr:.5f}"),
            ("Tier_1B_Common10_LGBM", p_cal_1b >= t1b_thr, p_te_1b >= t1b_thr, "risk_matched", f"p>={t1b_thr:.5f}"),
            (f"SD_GC_MCP_cal_alpha_{a_tuned:.3f}", sd_flag_cal, sd_flag_l, "cal_tuned_conformal", f"alpha={a_tuned:.3f}"),
        ]
        ref_pt = weighted_budget_metrics(ref_flag_l, y_l, y_unaw_l, y_hr_l, w_ps, ab_l)
        ref_reps = [weighted_budget_metrics(ref_flag_l[rep_idx[b]], y_l[rep_idx[b]], y_unaw_l[rep_idx[b]], y_hr_l[rep_idx[b]], rep_w_ps[b], ab_l[rep_idx[b]]) for b in range(N_BOOT_PSU)]

        for p_name, fl_cal, fl, p_type, f_param in policies:
            cal_real = 1000.0 * float(np.sum(w_cal[fl_cal]) / wt_cal_tot)
            pt = weighted_budget_metrics(fl, y_l, y_unaw_l, y_hr_l, w_ps, ab_l)
            reps = [weighted_budget_metrics(fl[rep_idx[b]], y_l[rep_idx[b]], y_unaw_l[rep_idx[b]], y_hr_l[rep_idx[b]], rep_w_ps[b], ab_l[rep_idx[b]]) for b in range(N_BOOT_PSU)]
            row = {
                "budget_label": b_lbl,
                "policy": p_name,
                "policy_type": p_type,
                "frozen_param": f_param,
                "cal_target_tests_per_1000": round(1000.0 * b_frac_cal, 1),
                "cal_realized_tests_per_1000": round(cal_real, 1),
            }
            for k in ["tests_per_1000", "ckd_missed_per_1000", "undiag_missed_per_1000", "high_risk_missed_per_1000", "young_18_44_ckd_missed_per_1000_young", "w_sensitivity"]:
                arr = np.array([r[k] for r in reps], dtype=float)
                lo, hi = ci_pct(arr)
                row[k] = round(pt[k], 2 if "per_1000" in k else 4)
                row[f"{k}_ci_lo"] = round(lo, 2 if "per_1000" in k else 4)
                row[f"{k}_ci_hi"] = round(hi, 2 if "per_1000" in k else 4)

            # Temporal budget drift: blind 2021-23 realized tests/1k minus 2013-18 dev-cal realized tests/1k
            drift_arr = np.array([r["tests_per_1000"] - cal_real for r in reps], dtype=float)
            d_lo, d_hi = ci_pct(drift_arr)
            row["budget_drift_vs_cal_per_1000"] = round(pt["tests_per_1000"] - cal_real, 1)
            row["budget_drift_vs_cal_ci_lo"] = round(float(d_lo), 1)
            row["budget_drift_vs_cal_ci_hi"] = round(float(d_hi), 1)

            # Paired Rao-Wu diff vs guideline reference on blind 2021-23
            for dk in ["tests_per_1000", "ckd_missed_per_1000", "undiag_missed_per_1000", "young_18_44_ckd_missed_per_1000_young"]:
                d_pt = pt[dk] - ref_pt[dk]
                d_arr = np.array([reps[b][dk] - ref_reps[b][dk] for b in range(N_BOOT_PSU)], dtype=float)
                lo, hi = ci_pct(d_arr)
                row[f"delta_{dk}"] = round(float(d_pt), 2)
                row[f"delta_{dk}_ci_lo"] = round(float(lo), 2)
                row[f"delta_{dk}_ci_hi"] = round(float(hi), 2)
                row[f"delta_{dk}_p"] = round(boot_two_sided_pvalue(d_arr), 5) if p_type != "reference" else 1.0
            matched_rows.append(row)
            print(
                f"  [{b_lbl}] {p_name:28s} | Cal={cal_real:5.1f} -> Blind={row['tests_per_1000']:5.1f} (ΔRef={row['delta_tests_per_1000']:+5.1f}) "
                f"| MissCKD={row['ckd_missed_per_1000']:5.1f} (Δ={row['delta_ckd_missed_per_1000']:+5.1f}) | Miss18-44={row['young_18_44_ckd_missed_per_1000_young']:4.1f}",
                flush=True,
            )
    pd.DataFrame(matched_rows).to_csv(RESULTS_DIR / "exp18_test_budget_matched.csv", index=False)

    # Matched-sensitivity tests saved per 1,000 US adults (STRICTLY dev-cal-frozen thresholds; ZERO test labels used!)
    saved_rows = []
    static_thresholds: dict[tuple[str, str], float] = {}
    static_rows_map: dict[tuple[str, str], dict] = {}
    for ref_name, ref_flag_cal, ref_flag_l in [
        ("Mod_Partial_SCORED_ge_4", scored_ge4_cal, scored_ge4_l),
        ("KDIGO_Guideline_Rule", kdigo_rule_cal, kdigo_rule_l),
    ]:
        ref_sens_cal = float(np.sum(w_cal[(y_cal == 1) & ref_flag_cal]) / np.sum(w_cal[y_cal == 1]))
        ref_sens_blind_pt = float(np.sum(w_ps[(y_l == 1) & ref_flag_l]) / np.sum(w_ps[y_l == 1]))
        ref_sens_blind_reps = np.array([
            float(np.sum(rep_w_ps[b][(y_l[rep_idx[b]] == 1) & ref_flag_l[rep_idx[b]]]) / np.sum(rep_w_ps[b][y_l[rep_idx[b]] == 1]))
            for b in range(N_BOOT_PSU)
        ])
        ref_tests_reps = np.array([1000.0 * float(np.sum(rep_w_ps[b][ref_flag_l[rep_idx[b]]]) / np.sum(rep_w_ps[b])) for b in range(N_BOOT_PSU)])
        ref_tests_pt = 1000.0 * float(np.sum(w_ps[ref_flag_l]) / wt_tot)
        for m_lbl, p_cal_m, p_te_m in [
            ("Tier_0_ZeroLab_LGBM", p_cal_0, p_te_0),
            ("Tier_1B_Common10_LGBM", p_cal_1b, p_te_1b),
        ]:
            # Freeze threshold strictly on dev-cal (y_cal, w_cal) — ZERO test labels!
            thr_s = weighted_sens_threshold(p_cal_m, y_cal, w_cal, ref_sens_cal)
            static_thresholds[(ref_name, m_lbl)] = thr_s
            fl = p_te_m >= thr_s
            m_sens_blind_pt = float(np.sum(w_ps[(y_l == 1) & fl]) / np.sum(w_ps[y_l == 1]))
            m_sens_blind_reps = np.array([
                float(np.sum(rep_w_ps[b][(y_l[rep_idx[b]] == 1) & fl[rep_idx[b]]]) / np.sum(rep_w_ps[b][y_l[rep_idx[b]] == 1]))
                for b in range(N_BOOT_PSU)
            ])
            ds_pt = m_sens_blind_pt - ref_sens_blind_pt
            ds_arr = m_sens_blind_reps - ref_sens_blind_reps
            ms_lo, ms_hi = ci_pct(m_sens_blind_reps)
            ds_lo, ds_hi = ci_pct(ds_arr)

            m_tests_pt = 1000.0 * float(np.sum(w_ps[fl]) / wt_tot)
            m_tests_reps = np.array([1000.0 * float(np.sum(rep_w_ps[b][fl[rep_idx[b]]]) / np.sum(rep_w_ps[b])) for b in range(N_BOOT_PSU)])
            saved_pt = ref_tests_pt - m_tests_pt
            saved_arr = ref_tests_reps - m_tests_reps
            lo, hi = ci_pct(saved_arr)
            sv_row = {
                "matched_to_reference": ref_name,
                "cal_target_w_sensitivity": round(ref_sens_cal, 4),
                "frozen_threshold": round(thr_s, 5),
                "blind_ref_w_sensitivity": round(ref_sens_blind_pt, 4),
                "blind_model_w_sensitivity": round(m_sens_blind_pt, 4),
                "blind_model_w_sensitivity_ci_lo": round(float(ms_lo), 4),
                "blind_model_w_sensitivity_ci_hi": round(float(ms_hi), 4),
                "delta_blind_w_sensitivity": round(float(ds_pt), 4),
                "delta_blind_w_sensitivity_ci_lo": round(float(ds_lo), 4),
                "delta_blind_w_sensitivity_ci_hi": round(float(ds_hi), 4),
                "delta_blind_w_sensitivity_p": round(boot_two_sided_pvalue(ds_arr), 5),
                "model": m_lbl,
                "ref_tests_per_1000": round(ref_tests_pt, 1),
                "model_tests_per_1000": round(m_tests_pt, 1),
                "tests_saved_per_1000": round(saved_pt, 1),
                "tests_saved_ci_lo": round(float(lo), 1),
                "tests_saved_ci_hi": round(float(hi), 1),
                "us_millions_tests_saved": round(saved_pt * ps_total_m / 1000.0, 2),
                "p_value": round(boot_two_sided_pvalue(saved_arr), 5),
            }
            saved_rows.append(sv_row)
            static_rows_map[(ref_name, m_lbl)] = sv_row
            print(
                f"  [Saved @ {ref_name}] {m_lbl:22s} | calSens={ref_sens_cal:.3f} blind={m_sens_blind_pt:.3f} vs ref {ref_sens_blind_pt:.3f} (Δ={ds_pt:+.3f}) "
                f"| saved={saved_pt:5.1f}/1000 [{lo:.1f}, {hi:.1f}] ({saved_pt * ps_total_m / 1000.0:.1f}M US, p={boot_two_sided_pvalue(saved_arr):.5f})",
                flush=True,
            )
    pd.DataFrame(saved_rows).to_csv(RESULTS_DIR / "exp18_tests_saved_matched_sens.csv", index=False)

    # Part C: Label-efficient local threshold recalibration on NHANES 2021-2023 (disjoint holdout)
    local_recal_rows = run_local_recalibration_experiment(
        y_l, w_ps, p_te_0, p_te_1b, scored_ge4_l, kdigo_rule_l,
        static_thresholds, static_rows_map, ps_total_m,
    )
    pd.DataFrame(local_recal_rows).to_csv(RESULTS_DIR / "exp18_local_recalibration.csv", index=False)

    # Full dev-cal-frozen budget frontier + SD-GC-MCP alpha sweep
    frontier_rows = []
    for b_1k in [200, 250, 300, 350, 400, 450, 500, 600, 700, 800]:
        bf = b_1k / 1000.0
        for m_lbl, p_cal_m, p_te_m in [
            ("Mod_Partial_SCORED_2007", p_sc_cal, p_sc_l),
            ("Tier_0_ZeroLab_LGBM", p_cal_0, p_te_0),
            ("Tier_1B_Common10_LGBM", p_cal_1b, p_te_1b),
        ]:
            thr = weighted_topk_threshold(p_cal_m, w_cal, bf)
            mt = weighted_budget_metrics(p_te_m >= thr, y_l, y_unaw_l, y_hr_l, w_ps, ab_l)
            frontier_rows.append({
                "curve": m_lbl,
                "param": f"cal_budget_{b_1k}",
                "cal_target_tests_per_1000": b_1k,
                "frozen_threshold": round(thr, 5),
                **{k: round(v, 3) for k, v in mt.items()},
            })
    for nom in [0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.95]:
        a_nom = 1.0 - nom
        fl = sd_flag_for_alpha(a_nom, p_te_1b, ab_l)
        mt = weighted_budget_metrics(fl, y_l, y_unaw_l, y_hr_l, w_ps, ab_l)
        frontier_rows.append({
            "curve": "SD_AgeClass_GC_MCP",
            "param": f"nom_{nom:.2f}",
            "cal_target_tests_per_1000": None,
            "frozen_threshold": round(a_nom, 5),
            **{k: round(v, 3) for k, v in mt.items()},
        })
    pd.DataFrame(frontier_rows).to_csv(RESULTS_DIR / "exp18_test_budget_frontier.csv", index=False)

    # Save strict RFC 8259 JSON
    out_json = {
        "seed": SEED,
        "race_at_inference": False,
        "threshold_selection_split": "dev_calibration_2013_2018_only_zero_test_leakage",
        "weighted_conformal_method_note": (
            "Design-weighted split conformal heuristic using CDC survey weights (WTMEC2YR / 3.0) "
            "with conservative padding w_test = max(w) across distinct survey cycles (2013-2018 -> 2021-2023). "
            "NOT a formal Tibshirani (2019) covariate-shift finite-sample coverage guarantee; "
            "design weights are not dP_target/dP_source density ratios and temporal shift is unmodeled."
        ),
        "prior_literature_note": (
            "Prior work includes Wieczorek (design-based conformal prediction) and NHANES "
            "survey-weighted conformal prediction (arXiv:2606.10563). Application novelty only "
            "(race-free Age x Class CKD triage and dev-cal-frozen fixed-budget cross-cycle shift audit); "
            "no methodology or priority/'first' claim is made."
        ),
        "p_value_floor_note": "With B=500 Rao-Wu replicates, two-sided p = 0.00399 is the (k+1)/(B+1) resolution floor (0/500 sign reversals), not an exact asymptotic p-value.",
        "concept_validity_note": "ckd_kdigo is a single-visit eGFR/uACR screening indicator without 3-month repeat confirmation; intended strictly for screening triage, not clinical diagnosis.",
        "n_boot_psu": N_BOOT_PSU,
        "post_stratified_us_adults_millions": round(ps_total_m, 2),
        "calibration_cell_ess_wtmec2yr": cell_ess,
        "survey_conformal_comparison": sd_rows,
        "sd_vs_unweighted_paired_rw": sd_paired,
        "survey_conformal_10splits": sp10_summary,
        "test_budget_matched": matched_rows,
        "tests_saved_matched_sens": saved_rows,
        "test_budget_frontier": frontier_rows,
        "test_budget_10splits": b10_budget_summary,
        "tests_saved_10splits": b10_saved_summary,
        "local_recalibration": local_recal_rows,
    }
    (RESULTS_DIR / "exp18_survey_conformal_and_test_budget.json").write_text(
        json.dumps(out_json, indent=2, allow_nan=False), encoding="utf-8"
    )

    # Auto-generate Milestone 9 Markdown doc directly from JSON (zero manual transcription)
    sd_row_m = next(r for r in sd_rows if r["method"] == "sd_age_class_gc_mcp")
    kd_sd_m = next(r for r in matched_rows if r["budget_label"] == "Budget_KDIGO_Rule" and r["policy_type"] == "cal_tuned_conformal")
    md = [
        "# Milestone 9 — Design-Weighted Group Conformal Heuristic (`SD-GC-MCP`), Cross-Cycle Shift Audit & Local Recalibration",
        "",
        "> **Auto-generated directly from** `results/exp18_survey_conformal_and_test_budget.json` by `src/exp18_survey_weighted_conformal_and_test_budget.py`. "
        "All methods are **strictly race-free at inference** (`TIER1_COMMON_FEATURES` only). All population estimates use CDC phlebotomy weight **`WTPH2YR`** post-stratified to `BIOPRO_L` (`253.64M` adults) with **500 Rao–Wu (`m_h − 1 = 1, 2×` rescaled) PSU-cluster replicates** and replicate-level post-stratification.",
        "",
        "> **Methodological framing & prior literature:**",
        "> - **Design-weighted heuristic (not a formal Tibshirani guarantee):** Incorporating CDC survey weights (`WTMEC2YR / 3.0`) with conservative padding `w_test = max(w)` across distinct survey cycles (`2013–2018` → `2021–2023`) is an empirical **design-weighted heuristic**, *not* a formal Tibshirani (2019) covariate-shift finite-sample guarantee (design weights are not `dP_target / dP_source` density ratios and cross-cycle shift is unmodeled).",
        "> - **Prior literature (no priority claim):** Survey-weighted / design-based conformal prediction already exists — notably **Wieczorek** (design-based conformal prediction) and **NHANES survey-weighted conformal (`arXiv:2606.10563`)**. Our scope is strictly applied evaluation (race-free `Age×Class` CKD triage + dev-cal-frozen fixed-budget cross-cycle shift audit; targeted search, not a systematic review).",
        "> - **Zero test-set threshold leakage (Part B):** Every risk threshold, matched-sensitivity threshold, frontier cutoff, and `SD-GC-MCP` `α` in Part B is selected **strictly on the `2013–2018` dev-calibration split (`ci`)** using `y_cal` and `w_cal = WTMEC2YR / 3.0`, frozen, and evaluated blindly on `NHANES 2021–2023`. Note: **`p = 0.00399`** is the `B = 500` Rao–Wu `(k+1)/(B+1)` floor (`0 / 500` sign reversals).",
        "> - **Single-visit screening endpoint:** `ckd_kdigo` is derived from a single NHANES visit (`eGFR < 60` or `uACR ≥ 30 mg/g`) without 3-month repeat confirmation — screening triage only, not clinical diagnosis.",
        "",
        "## 1. Design-Weighted Group-Conditional Conformal Heuristic (`SD-GC-MCP`, 90% Nominal)",
        "",
        "| Method | wCKD Cov [95% RW CI] | `18–44` wCov [95% RW CI] | `45–64` wCov | `65+` wCov | Worst Race wCov | wAvg Size | `{0}` Skip | `{0,1}` Refer |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sd_rows:
        md.append(
            f"| `{r['method']}` | {r['w_ckd_cov']:.4f} [{r['w_ckd_cov_ci_lo']:.4f}, {r['w_ckd_cov_ci_hi']:.4f}] | "
            f"{r['w_cov_18_44']:.4f} [{r['w_cov_18_44_ci_lo']:.4f}, {r['w_cov_18_44_ci_hi']:.4f}] | "
            f"{r['w_cov_45_64']:.4f} | {r['w_cov_65_plus']:.4f} | {r['w_worst_race_cov']:.4f} | "
            f"{r['w_avg_set_size']:.4f} | {r['w_pct_skip_0']:.1f}% | {r['w_pct_refer_01']:.1f}% |"
        )

    md += [
        "",
        f"*Point-estimate vs CI nuance:* `sd_age_class_gc_mcp` exceeds `0.90` in **point estimate** on all 5 groups, but `18–44` (`{sd_row_m['w_cov_18_44']:.4f}`, Rao–Wu 95% CI **`[{sd_row_m['w_cov_18_44_ci_lo']:.4f}, {sd_row_m['w_cov_18_44_ci_hi']:.4f}]`**) extends below `0.90`, reflecting the modest calibration cell effective sample size (`18-44__y1 ESS = {cell_ess['18-44__y1']}`).",
        "",
        f"**Paired Rao–Wu difference (`sd_age_class_gc_mcp − unweighted_age_class_gc_mcp`):** "
        f"`ΔwCKD = {sd_paired['w_ckd_cov']['delta']:+.4f} [{sd_paired['w_ckd_cov']['ci_lo']:+.4f}, {sd_paired['w_ckd_cov']['ci_hi']:+.4f}]`, "
        f"`Δ18–44 = {sd_paired['w_cov_18_44']['delta']:+.4f} [{sd_paired['w_cov_18_44']['ci_lo']:+.4f}, {sd_paired['w_cov_18_44']['ci_hi']:+.4f}]`, "
        f"`ΔSize = {sd_paired['w_avg_set_size']['delta']:+.4f} [{sd_paired['w_avg_set_size']['ci_lo']:+.4f}, {sd_paired['w_avg_set_size']['ci_hi']:+.4f}]`.",
        "",
        "## 2. Dev-Cal-Frozen Lab-Test Budget Triage & Cross-Cycle Shift Audit (Per 1,000 US Adults)",
        "",
        "All thresholds and `SD-GC-MCP` `α` values are frozen on `2013–2018` dev-cal (`w_cal = WTMEC2YR / 3.0`) and applied blindly to `NHANES 2021–2023` (`WTPH2YR` post-stratified). **`cross-cycle shift` conflates population change, lab/measurement change, and survey-weight change (`WTMEC2YR/3 → WTPH2YR`), which cannot be separated in this dataset.** **`SD-GC-MCP` should be interpreted strictly as a young-adult (`18–44`) safeguard**, not an overall missed-CKD minimizer: at KDIGO-level budget, it trades higher overall missed CKD (`Δ = "
        f"{kd_sd_m['delta_ckd_missed_per_1000']:+.1f} [{kd_sd_m['delta_ckd_missed_per_1000_ci_lo']:+.1f}, {kd_sd_m['delta_ckd_missed_per_1000_ci_hi']:+.1f}] / 1k`) "
        f"to reduce `18–44` missed CKD (`Δ = {kd_sd_m['delta_young_18_44_ckd_missed_per_1000_young']:+.1f} / 1k` young adults). Note also that `Mod_Partial_SCORED_2007` is discrete-valued, producing flat steps on the budget frontier where adjacent dev-cal targets map to the same integer score cutoff.",
        "",
        "| Budget | Policy | Cal Target / 1k | Blind Tests / 1k (`Δ` vs Ref) | Shift vs Cal / 1k | CKD Missed / 1k (`Δ` vs Ref) | Undiag. Missed / 1k | `18–44` Missed / 1k Young | Blind wSens |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in matched_rows:
        dt_str = "ref" if r["policy_type"] == "reference" else f"{r['delta_tests_per_1000']:+.1f} [{r['delta_tests_per_1000_ci_lo']:+.1f}, {r['delta_tests_per_1000_ci_hi']:+.1f}]"
        dm_str = "ref" if r["policy_type"] == "reference" else f"{r['delta_ckd_missed_per_1000']:+.1f} [{r['delta_ckd_missed_per_1000_ci_lo']:+.1f}, {r['delta_ckd_missed_per_1000_ci_hi']:+.1f}]"
        md.append(
            f"| `{r['budget_label']}` | `{r['policy']}` | {r['cal_target_tests_per_1000']:.1f} | "
            f"{r['tests_per_1000']:.1f} ({dt_str}) | {r['budget_drift_vs_cal_per_1000']:+.1f} | "
            f"{r['ckd_missed_per_1000']:.1f} ({dm_str}) | "
            f"{r['undiag_missed_per_1000']:.1f} | {r['young_18_44_ckd_missed_per_1000_young']:.1f} | {r['w_sensitivity']:.4f} |"
        )

    md += [
        "",
        "## 3. Blind Tests Saved Using Dev-Cal-Frozen Guideline Sensitivity Thresholds (Zero Test Labels)",
        "",
        "Thresholds are frozen on `2013–2018` dev-cal (`y_cal`, `w_cal`) to match the dev-cal guideline sensitivity, then applied blindly to `NHANES 2021–2023`. Note that `Mod_Partial_SCORED_ge_4` and `KDIGO_Guideline_Rule` represent **two distinct clinical operating points** (not a head-to-head guideline ranking).",
        "",
        "| Reference Guideline | Cal Target wSens | Model | Blind Ref wSens | Blind Model wSens (`Δ` vs Ref [95% CI]) | Ref Tests / 1k | Model Tests / 1k | Saved / 1k [95% CI] | US Millions Saved | `p` (`B=500` floor `0.00399`) |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in saved_rows:
        md.append(
            f"| `{r['matched_to_reference']}` | {r['cal_target_w_sensitivity']:.4f} | `{r['model']}` | "
            f"{r['blind_ref_w_sensitivity']:.4f} | "
            f"{r['blind_model_w_sensitivity']:.4f} ({r['delta_blind_w_sensitivity']:+.4f} [{r['delta_blind_w_sensitivity_ci_lo']:+.4f}, {r['delta_blind_w_sensitivity_ci_hi']:+.4f}]) | "
            f"{r['ref_tests_per_1000']:.1f} | {r['model_tests_per_1000']:.1f} | "
            f"**{r['tests_saved_per_1000']:.1f}** [{r['tests_saved_ci_lo']:.1f}, {r['tests_saved_ci_hi']:.1f}] | "
            f"{r['us_millions_tests_saved']:.2f}M | `{r['p_value']:.5f}` |"
        )

    sc0_r = next(r for r in saved_rows if r["matched_to_reference"] == "Mod_Partial_SCORED_ge_4" and r["model"] == "Tier_0_ZeroLab_LGBM")
    sc1_r = next(r for r in saved_rows if r["matched_to_reference"] == "Mod_Partial_SCORED_ge_4" and r["model"] == "Tier_1B_Common10_LGBM")
    kd0_r = next(r for r in saved_rows if r["matched_to_reference"] == "KDIGO_Guideline_Rule" and r["model"] == "Tier_0_ZeroLab_LGBM")
    kd1_r = next(r for r in saved_rows if r["matched_to_reference"] == "KDIGO_Guideline_Rule" and r["model"] == "Tier_1B_Common10_LGBM")
    md += [
        "",
        f"> **Cross-cycle shift interpretation (spin-free):** "
        f"Against `Mod_Partial_SCORED_ge_4` (`cal {sc0_r['cal_target_w_sensitivity']:.4f} → blind ref {sc0_r['blind_ref_w_sensitivity']:.4f}`), frozen thresholds stay near matched sensitivity (`{sc0_r['blind_model_w_sensitivity']:.4f}–{sc1_r['blind_model_w_sensitivity']:.4f}`) and save **`{sc1_r['tests_saved_per_1000']:.1f}–{sc0_r['tests_saved_per_1000']:.1f}` tests / 1,000 US adults (`{sc1_r['us_millions_tests_saved']:.2f}–{sc0_r['us_millions_tests_saved']:.2f}M` tests; `p = {sc0_r['p_value']:.5f}` floor, `0/500` sign reversals)**. "
        f"Against `KDIGO_Guideline_Rule`, KDIGO sensitivity shifts down (`{kd0_r['cal_target_w_sensitivity']:.4f} → {kd0_r['blind_ref_w_sensitivity']:.4f}`) while static frozen ML thresholds **overshoot blind sensitivity by `{kd0_r['delta_blind_w_sensitivity']:+.4f}` to `{kd1_r['delta_blind_w_sensitivity']:+.4f}`**, therefore requiring **`{abs(kd0_r['tests_saved_per_1000']):.1f}–{abs(kd1_r['tests_saved_per_1000']):.1f}` extra tests / 1,000** (`tests_saved = {kd0_r['tests_saved_per_1000']:.1f}` to `{kd1_r['tests_saved_per_1000']:.1f}`). Those extra tests capture more CKD cases (not a \"loss\"), and in the apples-to-apples budget table above ML misses fewer CKD cases (`−4.1` and `−4.7 / 1k`). This pattern **is consistent with** cross-cycle operating-point shift and is directly tested via local recalibration in Section 4 (Part C) below.",
        "",
        "## 3B. 10-Split Dev-Cal Threshold-Selection Stability (`seeds 42..51`)",
        "",
        "Captures threshold-selection variance across 10 independent `80/20` dev-cal splits (complementing seed-42 Rao–Wu test-side CIs):",
        "",
        "| Reference | Model | Cal wSens (Mean ± SD) | Blind `ΔwSens` Mean ± SD [Min, Max] | Tests Saved / 1k Mean ± SD [Min, Max] | US Millions Mean ± SD |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in b10_saved_summary:
        md.append(
            f"| `{r['matched_to_reference']}` | `{r['model']}` | {r['cal_target_w_sensitivity_mean']:.4f} ± {r['cal_target_w_sensitivity_sd']:.4f} | "
            f"{r['delta_blind_w_sensitivity_mean']:+.4f} ± {r['delta_blind_w_sensitivity_sd']:.4f} [{r['delta_blind_w_sensitivity_min']:+.4f}, {r['delta_blind_w_sensitivity_max']:+.4f}] | "
            f"**{r['tests_saved_per_1000_mean']:+.1f} ± {r['tests_saved_per_1000_sd']:.1f}** [{r['tests_saved_per_1000_min']:+.1f}, {r['tests_saved_per_1000_max']:+.1f}] | "
            f"{r['us_millions_tests_saved_mean']:+.2f} ± {r['us_millions_tests_saved_sd']:.2f}M |"
        )

    md += [
        "",
        "## 4. Part C — Label-Efficient Local Threshold Recalibration (`NHANES 2021–2023`, 20 Disjoint Splits)",
        "",
        "Tests whether recalibrating sensitivity thresholds on `n_local ∈ {100, 200, 500}` labelled local patients (strictly disjoint from holdout `ev_idx`; 20 overlapping stratified splits summarized with **Nadeau–Bengio corrected resampled 95% CIs**, `df = 19`) recovers guideline sensitivity and test efficiency vs static `2013–2018` frozen thresholds (`n_local = 0`). *(Caveat: local subsets inherit NHANES `WTPH2YR` survey weights; real-world clinics would recalibrate unweighted or with local target-population weights.)*",
        "",
        "| Reference | Model | `n_local` | Holdout Ref wSens | Holdout Model wSens (`Δ` [NB 95% CI]) | Tests Saved / 1k [NB 95% CI] | Gain vs Static / 1k [NB 95% CI] | Splits `|ΔwSens| ≤ 2 pp` |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in local_recal_rows:
        md.append(
            f"| `{r['matched_to_reference']}` | `{r['model']}` | {r['n_local']} | {r['holdout_ref_w_sensitivity_mean']:.4f} | "
            f"{r['holdout_model_w_sensitivity_mean']:.4f} ({r['delta_w_sensitivity_mean']:+.4f} [{r['delta_w_sensitivity_nb_ci_lo']:+.4f}, {r['delta_w_sensitivity_nb_ci_hi']:+.4f}]) | "
            f"**{r['tests_saved_per_1000_mean']:+.1f}** [{r['tests_saved_per_1000_nb_ci_lo']:+.1f}, {r['tests_saved_per_1000_nb_ci_hi']:+.1f}] | "
            f"{r['gain_saved_vs_static_mean']:+.1f} [{r['gain_saved_vs_static_nb_ci_lo']:+.1f}, {r['gain_saved_vs_static_nb_ci_hi']:+.1f}] | "
            f"{r['pct_splits_within_2pp_sens']:.1f}% |"
        )

    md += [
        "",
        "![Design-Weighted Group Conformal Heuristic & Dev-Cal-Frozen Lab-Test Budget Audit](../figures/fig22_survey_conformal_and_test_budget.png)",
        "",
        "![10-Split Threshold-Selection Stability & Local Threshold Recalibration](../figures/fig23_threshold_stability_and_local_recal.png)",
    ]
    (DOCS_DIR / "MILESTONE_9_SURVEY_CONFORMAL_AND_TEST_BUDGET.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\nSaved all Experiment 18 outputs (Parts A, B, 10-split stability, Part C) and docs/MILESTONE_9_SURVEY_CONFORMAL_AND_TEST_BUDGET.md!", flush=True)


if __name__ == "__main__":
    main()
