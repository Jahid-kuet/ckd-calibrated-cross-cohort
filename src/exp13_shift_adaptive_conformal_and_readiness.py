"""Experiment 13: Shift-Adaptive Conformal Prediction Under Geographic/Task
and Abrupt Temporal Prevalence Shifts (following Eniolade, May 2026, arXiv:2605.21566).

Part A — Unlabeled Density-Ratio Weighted Conformal Prediction (Tibshirani et al.,
         NeurIPS 2019) on US NHANES (prevalent CKD 3-5) -> UAE Tawam (9-year
         incident CKD 3-5 progression; cross-task transfer, ZERO Tawam labels used).
Part B — Online Adaptive Conformal Inference (ACI, Gibbs & Candes NeurIPS 2021)
         under an abrupt 5,516-patient primary-care -> referral-clinic shock,
         compared against BOTH static marginal AND static Mondrian baselines.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp4_multicalibration_fairness import fit_global_platt  # noqa: E402
from harmonize import TIER1_COMMON_FEATURES  # noqa: E402
from metrics_utils import clip_logit, sigmoid  # noqa: E402

warnings.filterwarnings("ignore")

PROC_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42
TARGET_ALPHA = 0.10


def make_lgbm_pipe() -> Pipeline:
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("scl", StandardScaler()),
        ("clf", LGBMClassifier(
            n_estimators=200, max_depth=3, num_leaves=7, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=2.0,
            random_state=SEED, n_jobs=1, verbose=-1,
        )),
    ])


def weighted_conformal_quantile(scores: np.ndarray, weights: np.ndarray, alpha: float) -> float:
    """Weighted finite-sample quantile: inf{q: sum_{s_i<=q} w_i / sum(w) >= 1 - alpha}."""
    order = np.argsort(scores)
    s_s = scores[order]
    w_s = np.maximum(weights[order], 0.0)
    tot = float(np.sum(w_s))
    if tot <= 0:
        return 1.0
    cdf = np.cumsum(w_s) / tot
    idx = int(np.searchsorted(cdf, 1.0 - alpha, side="left"))
    idx = min(idx, len(s_s) - 1)
    return float(s_s[idx])


def eval_sets(y_true: np.ndarray, p_test: np.ndarray, q0: float, q1: float) -> dict:
    in0 = p_test <= q0
    in1 = (1.0 - p_test) <= q1
    sz = in0.astype(int) + in1.astype(int)
    only0 = in0 & (~in1)
    both = in0 & in1
    return {
        "q0": round(q0, 4),
        "q1": round(q1, 4),
        "marginal_coverage": round(float(np.mean(np.where(y_true == 1, in1, in0))), 4),
        "class1_ckd_coverage": round(float(np.mean(in1[y_true == 1])), 4),
        "class0_nonckd_coverage": round(float(np.mean(in0[y_true == 0])), 4),
        "avg_set_size": round(float(np.mean(sz)), 4),
        "pct_conf_neg_0": round(float(100.0 * np.mean(only0)), 2),
        "pct_refer_01": round(float(100.0 * np.mean(both)), 2),
        "npv_inside_neg": round(float(np.mean(y_true[only0] == 0)), 4) if np.any(only0) else float("nan"),
    }


def main() -> None:
    nh_dev = pd.read_csv(PROC_DIR / "nhanes_dev_2013_2018.csv")
    nh_l = pd.read_csv(PROC_DIR / "nhanes_2021_2023.csv")
    tawam = pd.read_csv(PROC_DIR / "tawam_uae.csv")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # ------------------------------------------------------------------
    # PART A: Unlabeled Density-Ratio Weighted Conformal
    #         Cross-task transfer: US prevalent CKD3-5 -> UAE 9-yr incident CKD3-5
    # ------------------------------------------------------------------
    print("=== Experiment 13 Part A: Unlabeled Covariate-Shift Weighted Conformal (US prev -> UAE Tawam 9-yr incident) ===", flush=True)
    X_dev = nh_dev[TIER1_COMMON_FEATURES]
    y_dev_s35 = nh_dev["ckd_stage35"].values
    X_tw = tawam[TIER1_COMMON_FEATURES]
    y_tw = tawam["event_ckd35"].values

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    fit_i, cal_i = next(sss.split(X_dev, y_dev_s35))
    oof_s = cross_val_predict(make_lgbm_pipe(), X_dev.iloc[fit_i], y_dev_s35[fit_i], cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    as0, bs0 = fit_global_platt(clip_logit(oof_s), y_dev_s35[fit_i])
    src_pf = make_lgbm_pipe().fit(X_dev.iloc[fit_i], y_dev_s35[fit_i])
    p_cal_us = sigmoid(as0 * clip_logit(src_pf.predict_proba(X_dev.iloc[cal_i])[:, 1]) + bs0)
    p_tw = sigmoid(as0 * clip_logit(src_pf.predict_proba(X_tw)[:, 1]) + bs0)
    y_cal_us = y_dev_s35[cal_i]

    # Fit unlabeled domain classifier: cal_us (0) vs tawam_uae (1) — ZERO Tawam labels!
    # Use 5-fold stratified cross-fitting so US calibration weights are strictly out-of-sample.
    imp_d = SimpleImputer(strategy="median")
    scl_d = StandardScaler()
    X_dom = np.vstack([X_dev.iloc[cal_i].values, X_tw.values])
    y_dom = np.array([0] * len(cal_i) + [1] * len(X_tw))
    dom_pipe = Pipeline([
        ("imp", imp_d),
        ("scl", scl_d),
        ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=SEED)),
    ])
    p_d_oof = cross_val_predict(dom_pipe, X_dom, y_dom, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    p_d_cal = np.clip(p_d_oof[: len(cal_i)], 1e-4, 1.0 - 1e-4)
    w_raw = (p_d_cal / (1.0 - p_d_cal)) * (len(cal_i) / len(X_tw))
    w_cap = float(np.quantile(w_raw, 0.98))
    w_cal = np.clip(w_raw, 0.05, w_cap)
    ess = float((np.sum(w_cal) ** 2) / np.sum(w_cal ** 2))
    print(f"  Cross-fitted domain shift weights on US cal (n={len(cal_i)}): ESS={ess:.1f} ({100*ess/len(cal_i):.1f}%), cap={w_cap:.2f}", flush=True)

    s_marg_cal = np.where(y_cal_us == 1, 1.0 - p_cal_us, p_cal_us)
    w_ones = np.ones_like(w_cal)

    qm_u = weighted_conformal_quantile(s_marg_cal, w_ones, TARGET_ALPHA)
    qm_w = weighted_conformal_quantile(s_marg_cal, w_cal, TARGET_ALPHA)

    q0_u = weighted_conformal_quantile(p_cal_us[y_cal_us == 0], w_ones[y_cal_us == 0], TARGET_ALPHA)
    q1_u = weighted_conformal_quantile(1.0 - p_cal_us[y_cal_us == 1], w_ones[y_cal_us == 1], TARGET_ALPHA)
    q0_w = weighted_conformal_quantile(p_cal_us[y_cal_us == 0], w_cal[y_cal_us == 0], TARGET_ALPHA)
    q1_w = weighted_conformal_quantile(1.0 - p_cal_us[y_cal_us == 1], w_cal[y_cal_us == 1], TARGET_ALPHA)

    tw_rows = [
        {"method": "unweighted_us_marginal_cp", **eval_sets(y_tw, p_tw, qm_u, qm_u)},
        {"method": "weighted_us_marginal_cp", **eval_sets(y_tw, p_tw, qm_w, qm_w)},
        {"method": "unweighted_us_mondrian_cp", **eval_sets(y_tw, p_tw, q0_u, q1_u)},
        {"method": "weighted_us_mondrian_cp", **eval_sets(y_tw, p_tw, q0_w, q1_w)},
    ]
    for r in tw_rows:
        print(
            f"  {r['method']:28s} | Marg={r['marginal_coverage']:.4f} | Cov1={r['class1_ckd_coverage']:.4f} "
            f"| Cov0={r['class0_nonckd_coverage']:.4f} | Size={r['avg_set_size']:.4f} | Neg={r['pct_conf_neg_0']:4.1f}%",
            flush=True,
        )

    # ------------------------------------------------------------------
    # PART B: Online Adaptive Conformal Inference (ACI) Under Abrupt Shock
    # ------------------------------------------------------------------
    print("\n=== Experiment 13 Part B: Online ACI Under Abrupt Referral-Clinic Shock ===", flush=True)
    y_dev_k = nh_dev["ckd_kdigo"].values
    X_l = nh_l[TIER1_COMMON_FEATURES]
    y_l = nh_l["ckd_kdigo"].values

    sss_k = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    kf_i, kc_i = next(sss_k.split(X_dev, y_dev_k))
    oof_k = cross_val_predict(make_lgbm_pipe(), X_dev.iloc[kf_i], y_dev_k[kf_i], cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    ak, bk = fit_global_platt(clip_logit(oof_k), y_dev_k[kf_i])
    k_pf = make_lgbm_pipe().fit(X_dev.iloc[kf_i], y_dev_k[kf_i])
    p_cal_k = sigmoid(ak * clip_logit(k_pf.predict_proba(X_dev.iloc[kc_i])[:, 1]) + bk)
    p_l = sigmoid(ak * clip_logit(k_pf.predict_proba(X_l)[:, 1]) + bk)
    y_cal_k = y_dev_k[kc_i]

    # Build abrupt shift stream on blind NHANES 2021-2023:
    # Phase 1 (n=2,500): general low-to-moderate risk primary care (age < 60 or no DM)
    # Phase 2 (n=3,016): sudden referral-clinic high-risk surge (remaining patients, high DM/HTN/age!)
    rng = np.random.default_rng(SEED)
    risk_flag = ((nh_l["age"].values >= 60) | (nh_l["diabetes_hx"].fillna(0).values == 1) | (nh_l["hypertension_hx"].fillna(0).values == 1))
    idx_low = rng.permutation(np.where(~risk_flag)[0])
    idx_high = rng.permutation(np.where(risk_flag)[0])
    # Take ~2,200 low-risk + 300 high-risk in Phase 1 (realistic primary care), then heavy high-risk surge in Phase 2!
    p1_idx = rng.permutation(np.concatenate([idx_low[:2200], idx_high[:300]]))
    p2_idx = rng.permutation(np.concatenate([idx_low[2200:], idx_high[300:]]))
    stream_idx = np.concatenate([p1_idx, p2_idx])
    y_st = y_l[stream_idx]
    p_st = p_l[stream_idx]
    n_st = len(y_st)
    shock_t = len(p1_idx)
    print(f"  Stream shock @ t={shock_t}: Phase1 prev={100*y_st[:shock_t].mean():.1f}% -> Phase2 prev={100*y_st[shock_t:].mean():.1f}%", flush=True)

    # Pre-sorted calibration nonconformity arrays for instant O(log n) quantile lookup
    s_marg_k = np.sort(np.where(y_cal_k == 1, 1.0 - p_cal_k, p_cal_k))
    s0_k = np.sort(p_cal_k[y_cal_k == 0])
    s1_k = np.sort(1.0 - p_cal_k[y_cal_k == 1])

    def q_sorted(arr: np.ndarray, alpha_t: float) -> float:
        if alpha_t <= 0.0:
            return 1.0
        if alpha_t >= 1.0:
            return 0.0
        lvl = min(1.0, max(0.0, float(np.ceil((len(arr) + 1) * (1.0 - alpha_t)) / len(arr))))
        return float(np.quantile(arr, lvl, method="higher"))

    def run_stream(mode: str, gamma: float) -> tuple[dict, np.ndarray, np.ndarray]:
        a_m = TARGET_ALPHA
        a_0, a_1 = TARGET_ALPHA, TARGET_ALPHA
        covered = np.zeros(n_st, dtype=float)
        sizes = np.zeros(n_st, dtype=float)
        for t in range(n_st):
            if mode == "static_marginal":
                q0 = q1 = q_sorted(s_marg_k, TARGET_ALPHA)
            elif mode == "static_mondrian":
                q0 = q_sorted(s0_k, TARGET_ALPHA)
                q1 = q_sorted(s1_k, TARGET_ALPHA)
            elif mode == "aci_marginal":
                q0 = q1 = q_sorted(s_marg_k, a_m)
            elif mode == "aci_class_conditional":
                q0 = q_sorted(s0_k, a_0)
                q1 = q_sorted(s1_k, a_1)
            else:
                raise ValueError(mode)

            in0 = p_st[t] <= q0
            in1 = (1.0 - p_st[t]) <= q1
            cov_t = float(in1 if y_st[t] == 1 else in0)
            covered[t] = cov_t
            sizes[t] = float(int(in0) + int(in1))
            err_t = 1.0 - cov_t

            if mode == "aci_marginal":
                a_m = float(np.clip(a_m + gamma * (TARGET_ALPHA - err_t), 0.001, 0.999))
            elif mode == "aci_class_conditional":
                if y_st[t] == 0:
                    a_0 = float(np.clip(a_0 + gamma * (TARGET_ALPHA - err_t), 0.001, 0.999))
                else:
                    a_1 = float(np.clip(a_1 + gamma * (TARGET_ALPHA - err_t), 0.001, 0.999))

        win = 250
        roll = pd.Series(covered).rolling(win, min_periods=win).mean().to_numpy()
        p2_roll = roll[shock_t + win:]
        summary = {
            "method": f"{mode}_g{gamma}" if gamma > 0 else mode,
            "overall_coverage": round(float(covered.mean()), 4),
            "phase1_coverage": round(float(covered[:shock_t].mean()), 4),
            "phase2_post_shock_coverage": round(float(covered[shock_t:].mean()), 4),
            "phase2_ckd_coverage": round(float(covered[shock_t:][y_st[shock_t:] == 1].mean()), 4),
            "worst_250_window_coverage": round(float(np.nanmin(roll)), 4),
            "avg_set_size": round(float(sizes.mean()), 4),
        }
        return summary, roll, covered

    aci_summaries = []
    stream_cols = {"t": np.arange(n_st)}
    for mode, g, col_key in [
        ("static_marginal", 0.0, "static_marginal"),
        ("static_mondrian", 0.0, "static_mondrian"),
        ("aci_marginal", 0.005, "aci_marginal_g0005"),
        ("aci_marginal", 0.02, "aci_marginal_g002"),
        ("aci_class_conditional", 0.02, "aci_mondrian_g002"),
    ]:
        s_out, roll_arr, _ = run_stream(mode, g)
        aci_summaries.append(s_out)
        stream_cols[col_key] = np.round(roll_arr, 4)
        print(
            f"  {s_out['method']:28s} | All={s_out['overall_coverage']:.3f} | P1={s_out['phase1_coverage']:.3f} "
            f"| P2={s_out['phase2_post_shock_coverage']:.3f} | P2_CKD={s_out['phase2_ckd_coverage']:.3f} "
            f"| WorstWin={s_out['worst_250_window_coverage']:.3f} | Size={s_out['avg_set_size']:.3f}",
            flush=True,
        )

    # Downsample trajectory every 25 steps for compact tracked CSV
    pd.DataFrame(stream_cols).iloc[249::25].to_csv(RESULTS_DIR / "exp13_online_aci_stream.csv", index=False)

    out_json = {
        "seed": SEED,
        "tawam_task_note": (
            "Cross-task transfer evaluation: NHANES development target is prevalent "
            "CKD Stage 3-5 (ckd_stage35), whereas UAE Tawam target is longitudinal "
            "9-year incident CKD Stage 3-5 progression (event_ckd35). Density-ratio "
            "weighted conformal prediction assumes invariant P(Y|X) across domains, "
            "which is violated by construction under prevalent-to-incident transfer. "
            "Domain-classifier weights are 5-fold cross-fitted out-of-sample, and "
            "Part A results should be interpreted as an empirical stress check rather "
            "than a theoretical coverage guarantee."
        ),
        "domain_weights_cross_fitted": True,
        "tawam_importance_weight_ess": round(ess, 1),
        "tawam_weighted_conformal": tw_rows,
        "online_aci_shock_t": int(shock_t),
        "online_aci_summary": aci_summaries,
    }
    (RESULTS_DIR / "exp13_shift_conformal_readiness.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    pd.DataFrame(tw_rows).to_csv(RESULTS_DIR / "exp13_tawam_weighted_cp.csv", index=False)
    print("\nSaved all Experiment 13 results cleanly!", flush=True)


if __name__ == "__main__":
    main()
