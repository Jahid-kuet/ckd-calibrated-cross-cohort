"""Experiment 4: Multi-cycle temporal scaling, empirical-Bayes multicalibration
fairness remediation, and undiagnosed CKD screening yield (KIQ022).

Part A — Decade-long rolling temporal drift & dev-size scaling (NHANES 2013-2023)
Part B — Post-hoc subgroup multicalibration & age-stratified thresholding
         (strictly OOF-fitted on NHANES 2013-2018, blind on NHANES 2021-2023)
Part C — Real-world undiagnosed CKD screening yield using KIQ022 on blind NHANES 2021-2023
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
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from harmonize import TIER1_COMMON_FEATURES  # noqa: E402
from metrics_utils import (  # noqa: E402
    clip_logit,
    compute_ece,
    evaluate_at_threshold,
    holm_bonferroni,
    paired_bootstrap_test,
    sigmoid,
)

warnings.filterwarnings("ignore")

PROC_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42
BAYES_5 = 1.0 / 6.0
BAYES_10 = 1.0 / 11.0

RACE_LABELS = {
    1.0: "Mexican American",
    2.0: "Other Hispanic",
    3.0: "Non-Hispanic White",
    4.0: "Non-Hispanic Black",
    6.0: "Non-Hispanic Asian",
    7.0: "Other/Multi-Racial",
}


def make_base_clf(model_name: str):
    if model_name == "xgb":
        return XGBClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=2.0,
            eval_metric="logloss",
            random_state=SEED,
            n_jobs=1,
        )
    if model_name == "lgbm":
        return LGBMClassifier(
            n_estimators=200,
            max_depth=3,
            num_leaves=7,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=2.0,
            random_state=SEED,
            n_jobs=1,
            verbose=-1,
        )
    raise ValueError(model_name)


def make_pipe(model_name: str) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", make_base_clf(model_name)),
    ])


def fit_global_platt(oof_logits: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Fit unregularized-ish global Platt scaling: logit_cal = a0 * z + b0."""
    lr = LogisticRegression(C=100.0, solver="lbfgs", max_iter=1000)
    lr.fit(oof_logits.reshape(-1, 1), y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def fit_shrunk_delta_platt(
    logits: np.ndarray,
    y: np.ndarray,
    a0: float,
    b0: float,
    l2_penalty: float = 10.0,
) -> tuple[float, float]:
    """Empirical-Bayes shrunk logistic recalibration around global Platt offset.

    Minimizes: sum log(1 + exp(-y_i * (a0*z_i + b0 + da*z_i + db))) + 0.5*lam*(da^2 + db^2)
    Small subgroups smoothly shrink toward (da, db) = (0, 0) i.e. global Platt.
    """
    if len(y) < 15 or len(np.unique(y)) < 2:
        return 0.0, 0.0
    offset = a0 * logits + b0
    da, db = 0.0, 0.0
    for _ in range(30):
        eta = offset + da * logits + db
        p = sigmoid(eta)
        diff = p - y
        w = np.clip(p * (1.0 - p), 1e-8, 0.25)

        g_da = float(np.sum(diff * logits) + l2_penalty * da)
        g_db = float(np.sum(diff) + l2_penalty * db)

        h_aa = float(np.sum(w * logits * logits) + l2_penalty)
        h_ab = float(np.sum(w * logits))
        h_bb = float(np.sum(w) + l2_penalty)

        det = h_aa * h_bb - h_ab * h_ab
        if det < 1e-12:
            break
        step_da = (h_bb * g_da - h_ab * g_db) / det
        step_db = (-h_ab * g_da + h_aa * g_db) / det
        # Backtracking damping for numerical safety
        da_new = float(np.clip(da - step_da, -1.5, 1.5))
        db_new = float(np.clip(db - step_db, -2.0, 2.0))
        if abs(da_new - da) < 1e-6 and abs(db_new - db) < 1e-6:
            da, db = da_new, db_new
            break
        da, db = da_new, db_new
    return da, db


def age_band_arr(age: np.ndarray) -> np.ndarray:
    return np.where(age < 45, "18-44", np.where(age < 65, "45-64", "65+"))


def fit_apply_multical(
    oof_logits: np.ndarray,
    y_oof: np.ndarray,
    strata_oof: np.ndarray,
    test_logits: np.ndarray,
    strata_test: np.ndarray,
    l2_penalty: float = 10.0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Post-hoc shrunk recalibration across `strata`.

    Note: when `strata` includes race/ethnicity (`race_age_multical`), the base
    tree model remains race-free, but race/ethnicity IS required at inference
    time to select the post-hoc recalibration stratum ("race-aware recalibration").
    Use `age_sex_multical` when strictly race-free inference is required.
    """
    a0, b0 = fit_global_platt(oof_logits, y_oof)
    p_oof_out = np.empty_like(oof_logits, dtype=float)
    p_te_out = sigmoid(a0 * test_logits + b0)
    params = {"global": {"a0": round(a0, 4), "b0": round(b0, 4)}, "strata": {}}
    for s in sorted(set(strata_oof)):
        m_oof = strata_oof == s
        da, db = fit_shrunk_delta_platt(oof_logits[m_oof], y_oof[m_oof], a0, b0, l2_penalty=l2_penalty)
        p_oof_out[m_oof] = sigmoid((a0 + da) * oof_logits[m_oof] + (b0 + db))
        m_te = strata_test == s
        if np.any(m_te):
            p_te_out[m_te] = sigmoid((a0 + da) * test_logits[m_te] + (b0 + db))
        params["strata"][str(s)] = {
            "n_oof": int(m_oof.sum()),
            "pos_oof": int(y_oof[m_oof].sum()),
            "delta_a": round(da, 4),
            "delta_b": round(db, 4),
        }
    return p_oof_out, p_te_out, params


def select_threshold_for_sensitivity(y_true: np.ndarray, y_prob: np.ndarray, target_sen: float) -> float:
    pos_probs = np.sort(y_prob[y_true == 1])
    if len(pos_probs) == 0:
        return BAYES_5
    # Highest threshold achieving empirical sensitivity >= target_sen
    q = max(0.0, min(1.0, 1.0 - target_sen))
    return float(np.clip(np.quantile(pos_probs, q, method="lower"), 0.01, 0.95))


def select_threshold_for_specificity(y_true: np.ndarray, y_prob: np.ndarray, target_spe: float) -> float:
    neg_probs = np.sort(y_prob[y_true == 0])
    if len(neg_probs) == 0:
        return BAYES_5
    # Lowest threshold achieving empirical specificity >= target_spe
    q = max(0.0, min(1.0, target_spe))
    return float(np.clip(np.quantile(neg_probs, q, method="higher"), 0.01, 0.95))


def net_benefit_from_preds(y_true: np.ndarray, y_pred: np.ndarray, pt: float = BAYES_5) -> float:
    n = len(y_true)
    w = pt / (1.0 - pt)
    tp = float(((y_true == 1) & (y_pred == 1)).sum())
    fp = float(((y_true == 0) & (y_pred == 1)).sum())
    return float((tp / n) - (fp / n) * w)


def compute_fairness_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_pred: np.ndarray,
    sex_female: np.ndarray,
    age: np.ndarray,
    race_codes: np.ndarray,
) -> dict:
    overall = evaluate_at_threshold(y_true, y_prob, threshold=BAYES_5)
    # Replace threshold-dependent metrics with actual y_pred (supports age-stratified thresholds!)
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    sen_all = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spe_all = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    bacc_all = 0.5 * (sen_all + spe_all)
    nb = net_benefit_from_preds(y_true, y_pred, pt=BAYES_5)

    race_names = pd.Series(race_codes).map(RACE_LABELS).fillna("Missing").values
    race_details = {}
    race_eces, race_abs_citls = [], []
    nhb_citl = float("nan")
    for r in sorted(set(race_names)):
        if r == "Missing":
            continue
        m = race_names == r
        if m.sum() < 50:
            continue
        ece_r = compute_ece(y_true[m], y_prob[m], n_bins=10)
        citl_r = float(y_prob[m].mean() - y_true[m].mean())
        sen_r = float(((y_true[m] == 1) & (y_pred[m] == 1)).sum() / max(1, (y_true[m] == 1).sum()))
        spe_r = float(((y_true[m] == 0) & (y_pred[m] == 0)).sum() / max(1, (y_true[m] == 0).sum()))
        race_details[r] = {
            "n": int(m.sum()),
            "prev": round(float(y_true[m].mean()), 4),
            "ece_10q": round(ece_r, 4),
            "citl": round(citl_r, 4),
            "sen": round(sen_r, 4),
            "spe": round(spe_r, 4),
        }
        race_eces.append(ece_r)
        race_abs_citls.append(abs(citl_r))
        if r == "Non-Hispanic Black":
            nhb_citl = citl_r

    ab = age_band_arr(age)
    age_details = {}
    for band in ["18-44", "45-64", "65+"]:
        m = ab == band
        ece_a = compute_ece(y_true[m], y_prob[m], n_bins=10)
        citl_a = float(y_prob[m].mean() - y_true[m].mean())
        sen_a = float(((y_true[m] == 1) & (y_pred[m] == 1)).sum() / max(1, (y_true[m] == 1).sum()))
        spe_a = float(((y_true[m] == 0) & (y_pred[m] == 0)).sum() / max(1, (y_true[m] == 0).sum()))
        age_details[band] = {
            "n": int(m.sum()),
            "prev": round(float(y_true[m].mean()), 4),
            "ece_10q": round(ece_a, 4),
            "citl": round(citl_a, 4),
            "sen": round(sen_a, 4),
            "spe": round(spe_a, 4),
        }

    m_f = sex_female == 1
    m_m = sex_female == 0
    sen_f = float(((y_true[m_f] == 1) & (y_pred[m_f] == 1)).sum() / max(1, (y_true[m_f] == 1).sum()))
    sen_m = float(((y_true[m_m] == 1) & (y_pred[m_m] == 1)).sum() / max(1, (y_true[m_m] == 1).sum()))
    spe_f = float(((y_true[m_f] == 0) & (y_pred[m_f] == 0)).sum() / max(1, (y_true[m_f] == 0).sum()))
    spe_m = float(((y_true[m_m] == 0) & (y_pred[m_m] == 0)).sum() / max(1, (y_true[m_m] == 0).sum()))

    return {
        "roc_auc": overall["roc_auc"],
        "pr_auc": overall["pr_auc"],
        "brier": overall["brier"],
        "ece_10q": overall["ece_10q"],
        "net_benefit_bayes5": round(nb, 5),
        "sensitivity": round(sen_all, 4),
        "specificity": round(spe_all, 4),
        "balanced_accuracy": round(bacc_all, 4),
        "worst_race_ece": round(float(max(race_eces)), 4),
        "max_race_abs_citl": round(float(max(race_abs_citls)), 4),
        "mean_race_ece": round(float(np.mean(race_eces)), 4),
        "nh_black_citl": round(float(nhb_citl), 4),
        "age_sen_gap_65_minus_18": round(float(age_details["65+"]["sen"] - age_details["18-44"]["sen"]), 4),
        "age_spe_gap_18_minus_65": round(float(age_details["18-44"]["spe"] - age_details["65+"]["spe"]), 4),
        "sex_sen_gap_m_minus_f": round(float(sen_m - sen_f), 4),
        "sex_details": {
            "Female": {"sen": round(sen_f, 4), "spe": round(spe_f, 4), "citl": round(float(y_prob[m_f].mean() - y_true[m_f].mean()), 4)},
            "Male": {"sen": round(sen_m, 4), "spe": round(spe_m, 4), "citl": round(float(y_prob[m_m].mean() - y_true[m_m].mean()), 4)},
        },
        "race_details": race_details,
        "age_details": age_details,
    }


def bootstrap_fairness_delta(
    y_true: np.ndarray,
    p_new: np.ndarray,
    p_base: np.ndarray,
    race_codes: np.ndarray,
    n_boot: int = 1000,
    seed: int = SEED,
) -> dict:
    rng = np.random.default_rng(seed)
    race_names = pd.Series(race_codes).map(RACE_LABELS).fillna("Missing").values
    valid_races = [r for r in sorted(set(race_names)) if r != "Missing" and (race_names == r).sum() >= 50]
    nhb_mask_full = race_names == "Non-Hispanic Black"
    idx_all = np.arange(len(y_true))

    d_brier, d_ece, d_worst_ece, d_max_citl, d_nhb_abs_citl = [], [], [], [], []
    for _ in range(n_boot):
        bi = rng.choice(idx_all, size=len(idx_all), replace=True)
        yt = y_true[bi]
        pn = p_new[bi]
        pb = p_base[bi]
        rn = race_names[bi]
        d_brier.append(brier_score_loss(yt, pn) - brier_score_loss(yt, pb))
        d_ece.append(compute_ece(yt, pn, 10) - compute_ece(yt, pb, 10))
        eces_n, eces_b, citls_n, citls_b = [], [], [], []
        for r in valid_races:
            mr = rn == r
            if mr.sum() < 20:
                continue
            eces_n.append(compute_ece(yt[mr], pn[mr], 10))
            eces_b.append(compute_ece(yt[mr], pb[mr], 10))
            citls_n.append(abs(pn[mr].mean() - yt[mr].mean()))
            citls_b.append(abs(pb[mr].mean() - yt[mr].mean()))
        d_worst_ece.append(max(eces_n) - max(eces_b))
        d_max_citl.append(max(citls_n) - max(citls_b))
        m_nhb = nhb_mask_full[bi]
        d_nhb_abs_citl.append(abs(pn[m_nhb].mean() - yt[m_nhb].mean()) - abs(pb[m_nhb].mean() - yt[m_nhb].mean()))

    def stat(arr: list[float]) -> dict:
        a = np.asarray(arr, dtype=float)
        lo, hi = np.quantile(a, [0.025, 0.975])
        p_two = float(min(1.0, 2.0 * min(np.mean(a <= 0), np.mean(a >= 0))))
        return {"mean_diff": round(float(a.mean()), 5), "ci_low": round(float(lo), 5), "ci_high": round(float(hi), 5), "p_value": round(p_two, 5)}

    return {
        "delta_brier": stat(d_brier),
        "delta_overall_ece": stat(d_ece),
        "delta_worst_race_ece": stat(d_worst_ece),
        "delta_max_race_abs_citl": stat(d_max_citl),
        "delta_nh_black_abs_citl": stat(d_nhb_abs_citl),
    }


def main() -> None:
    nh_h = pd.read_csv(PROC_DIR / "nhanes_2013_2014.csv")
    nh_i = pd.read_csv(PROC_DIR / "nhanes_2015_2016.csv")
    nh_j = pd.read_csv(PROC_DIR / "nhanes_2017_2018.csv")
    nh_l = pd.read_csv(PROC_DIR / "nhanes_2021_2023.csv")
    nh_dev = pd.read_csv(PROC_DIR / "nhanes_dev_2013_2018.csv")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # ------------------------------------------------------------------
    # PART A: Decade-Long Rolling Temporal Drift & Dev-Size Scaling
    # ------------------------------------------------------------------
    print("=== Experiment 4 Part A: Multi-Cycle Temporal Drift & Dev-Size Scaling ===", flush=True)
    experiments_a = [
        ("rolling", "H_to_I", nh_h, nh_i),
        ("rolling", "HI_to_J", pd.concat([nh_h, nh_i], ignore_index=True), nh_j),
        ("rolling", "HIJ_to_L", nh_dev, nh_l),
        ("scaling_on_L", "J_only_to_L", nh_j, nh_l),
        ("scaling_on_L", "IJ_to_L", pd.concat([nh_i, nh_j], ignore_index=True), nh_l),
        ("scaling_on_L", "HIJ_to_L", nh_dev, nh_l),
    ]

    scaling_rows = []
    cached_probs_l: dict[str, np.ndarray] = {}
    cached_oof_dev: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for m_name in ["xgb", "lgbm"]:
        for exp_type, label, df_tr, df_te in experiments_a:
            # Avoid retraining HIJ_to_L twice for the same model
            cache_key = f"{m_name}__{label}"
            if label == "HIJ_to_L" and cache_key in cached_probs_l:
                te_prob = cached_probs_l[cache_key]
            else:
                X_tr, y_tr = df_tr[TIER1_COMMON_FEATURES], df_tr["ckd_kdigo"].values
                X_te, y_te = df_te[TIER1_COMMON_FEATURES], df_te["ckd_kdigo"].values
                pipe_oof = make_pipe(m_name)
                oof_raw = cross_val_predict(pipe_oof, X_tr, y_tr, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
                oof_logits = clip_logit(oof_raw)
                a0, b0 = fit_global_platt(oof_logits, y_tr)

                pipe_final = make_pipe(m_name)
                pipe_final.fit(X_tr, y_tr)
                te_logits = clip_logit(pipe_final.predict_proba(X_te)[:, 1])
                te_prob = sigmoid(a0 * te_logits + b0)

                if label == "HIJ_to_L":
                    cached_oof_dev[m_name] = (oof_logits, te_logits)
                if df_te is nh_l:
                    cached_probs_l[cache_key] = te_prob

            ev = evaluate_at_threshold(df_te["ckd_kdigo"].values, te_prob, threshold=BAYES_5)
            row = {
                "model": m_name,
                "regime": exp_type,
                "split": label,
                "train_n": int(len(df_tr)),
                "test_n": int(len(df_te)),
                "train_prev": round(float(df_tr["ckd_kdigo"].mean()), 4),
                "test_prev": round(float(df_te["ckd_kdigo"].mean()), 4),
                "roc_auc": ev["roc_auc"],
                "pr_auc": ev["pr_auc"],
                "brier": ev["brier"],
                "ece_10q": ev["ece_10q"],
                "cal_slope": ev["cal_slope"],
                "cal_in_large": ev["cal_in_large"],
                "bacc_bayes5": ev["balanced_accuracy"],
                "sen_bayes5": ev["sensitivity"],
                "spe_bayes5": ev["specificity"],
            }
            scaling_rows.append(row)
            print(
                f"  [{m_name}] {exp_type:12s} | {label:12s} (n={len(df_tr):5d}->{len(df_te):4d}) "
                f"| AUC={ev['roc_auc']:.4f} | PR={ev['pr_auc']:.4f} | Brier={ev['brier']:.4f} "
                f"| ECE={ev['ece_10q']:.4f} | CITL={ev['cal_in_large']:+.4f}",
                flush=True,
            )

    scaling_tests = []
    y_l = nh_l["ckd_kdigo"].values
    for m_name in ["xgb", "lgbm"]:
        pa = cached_probs_l[f"{m_name}__HIJ_to_L"]
        pb = cached_probs_l[f"{m_name}__J_only_to_L"]
        for met_name, fn in [("roc_auc", roc_auc_score), ("pr_auc", average_precision_score), ("brier", brier_score_loss)]:
            res = paired_bootstrap_test(y_l, pa, pb, fn, n_boot=1000, seed=SEED)
            scaling_tests.append({"model": m_name, "compare": "HIJ_vs_J_only", "metric": met_name, **res})
    adj_ps = holm_bonferroni([t["p_value"] for t in scaling_tests])
    for t, ap in zip(scaling_tests, adj_ps):
        t["p_holm"] = ap
        t["significant_0.05"] = bool(ap < 0.05)

    # ------------------------------------------------------------------
    # PART B: Post-Hoc Fairness & Empirical-Bayes Multicalibration
    # ------------------------------------------------------------------
    print("\n=== Experiment 4 Part B: Multicalibration & Age-Stratified Thresholding ===", flush=True)
    y_dev = nh_dev["ckd_kdigo"].values
    ab_dev = age_band_arr(nh_dev["age"].values)
    ab_l = age_band_arr(nh_l["age"].values)
    sex_dev = nh_dev["sex_female"].values
    sex_l = nh_l["sex_female"].values
    race_dev = pd.Series(nh_dev["race_eth_code"].values).map(RACE_LABELS).fillna("Other/Multi-Racial").values
    race_l = pd.Series(nh_l["race_eth_code"].values).map(RACE_LABELS).fillna("Other/Multi-Racial").values

    agesex_dev = np.array([f"{a}__{'F' if s == 1 else 'M'}" for a, s in zip(ab_dev, sex_dev)])
    agesex_l = np.array([f"{a}__{'F' if s == 1 else 'M'}" for a, s in zip(ab_l, sex_l)])
    raceage_dev = np.array([f"{r}__{a}" for r, a in zip(race_dev, ab_dev)])
    raceage_l = np.array([f"{r}__{a}" for r, a in zip(race_l, ab_l)])

    fairness_rows = []
    fairness_details: dict = {}
    pareto_rows = []
    winner_probs: dict[str, np.ndarray] = {}
    base_probs: dict[str, np.ndarray] = {}
    best_model_probs_for_yield: np.ndarray | None = None

    for m_name in ["xgb", "lgbm"]:
        oof_logits, te_logits = cached_oof_dev[m_name]
        a0, b0 = fit_global_platt(oof_logits, y_dev)
        p_oof_glob = sigmoid(a0 * oof_logits + b0)
        p_te_glob = sigmoid(a0 * te_logits + b0)
        base_probs[m_name] = p_te_glob

        # Age×Sex race-free shrunk multicalibration (race-free at inference)
        p_oof_as, p_te_as, params_as = fit_apply_multical(
            oof_logits, y_dev, agesex_dev, te_logits, agesex_l, l2_penalty=10.0
        )
        # Race×Age race-aware post-hoc recalibration (base model race-free; requires race at inference)
        p_oof_ra, p_te_ra, params_ra = fit_apply_multical(
            oof_logits, y_dev, raceage_dev, te_logits, raceage_l, l2_penalty=10.0
        )
        winner_probs[f"{m_name}__age_sex"] = p_te_as
        winner_probs[f"{m_name}__race_age"] = p_te_ra

        # OOF-selected age-stratified thresholds (18-44: Sen>=0.55; 45-64: Bayes 5:1; 65+: Spe>=0.55)
        def make_age_preds(p_oof: np.ndarray, p_te: np.ndarray, t18_sen: float = 0.55, t65_spe: float = 0.55):
            thr18 = select_threshold_for_sensitivity(y_dev[ab_dev == "18-44"], p_oof[ab_dev == "18-44"], t18_sen)
            thr45 = BAYES_5
            thr65 = select_threshold_for_specificity(y_dev[ab_dev == "65+"], p_oof[ab_dev == "65+"], t65_spe)
            thrs = {"18-44": round(thr18, 4), "45-64": round(thr45, 4), "65+": round(thr65, 4)}
            t_vec = np.where(ab_l == "18-44", thr18, np.where(ab_l == "45-64", thr45, thr65))
            return (p_te >= t_vec).astype(int), thrs

        pred_glob_b5 = (p_te_glob >= BAYES_5).astype(int)
        pred_as_b5 = (p_te_as >= BAYES_5).astype(int)
        pred_ra_b5 = (p_te_ra >= BAYES_5).astype(int)
        pred_glob_age, thrs_glob_age = make_age_preds(p_oof_glob, p_te_glob, 0.55, 0.55)
        pred_as_age, thrs_as_age = make_age_preds(p_oof_as, p_te_as, 0.55, 0.55)

        regimes = [
            ("global_platt__global_bayes5", p_te_glob, pred_glob_b5, {"all": round(BAYES_5, 4)}),
            ("age_sex_multical__global_bayes5", p_te_as, pred_as_b5, {"all": round(BAYES_5, 4)}),
            ("race_age_multical__global_bayes5", p_te_ra, pred_ra_b5, {"all": round(BAYES_5, 4)}),
            ("global_platt__age_stratified_thr", p_te_glob, pred_glob_age, thrs_glob_age),
            ("age_sex_multical__age_stratified_thr", p_te_as, pred_as_age, thrs_as_age),
        ]

        fairness_details[m_name] = {
            "multical_params_age_sex": params_as,
            "multical_params_race_age": params_ra,
            "regimes": {},
        }
        print(f"\n--- Fairness Remediation: {m_name} (NHANES 2013-18 -> blind 2021-23) ---", flush=True)
        for r_name, pr, pd_bin, thrs_used in regimes:
            fm = compute_fairness_metrics(y_l, pr, pd_bin, sex_l, nh_l["age"].values, nh_l["race_eth_code"].values)
            fm["thresholds_used"] = thrs_used
            fairness_details[m_name]["regimes"][r_name] = fm
            fairness_rows.append({
                "model": m_name,
                "regime": r_name,
                "roc_auc": fm["roc_auc"],
                "pr_auc": fm["pr_auc"],
                "brier": fm["brier"],
                "ece_10q": fm["ece_10q"],
                "net_benefit_bayes5": fm["net_benefit_bayes5"],
                "sensitivity": fm["sensitivity"],
                "specificity": fm["specificity"],
                "balanced_accuracy": fm["balanced_accuracy"],
                "worst_race_ece": fm["worst_race_ece"],
                "max_race_abs_citl": fm["max_race_abs_citl"],
                "mean_race_ece": fm["mean_race_ece"],
                "nh_black_citl": fm["nh_black_citl"],
                "age_sen_gap_65_minus_18": fm["age_sen_gap_65_minus_18"],
                "sex_sen_gap_m_minus_f": fm["sex_sen_gap_m_minus_f"],
                "sen_18_44": fm["age_details"]["18-44"]["sen"],
                "spe_65_plus": fm["age_details"]["65+"]["spe"],
            })
            print(
                f"  {r_name:36s} | ECE={fm['ece_10q']:.4f} | WorstRE={fm['worst_race_ece']:.4f} "
                f"| Max|CITL|={fm['max_race_abs_citl']:.4f} | NHB={fm['nh_black_citl']:+.4f} "
                f"| AgeGap={fm['age_sen_gap_65_minus_18']:.3f} | NB={fm['net_benefit_bayes5']:.4f}",
                flush=True,
            )

        # Bootstrap deltas vs global baseline
        fairness_details[m_name]["bootstrap_delta_age_sex_vs_global"] = bootstrap_fairness_delta(
            y_l, p_te_as, p_te_glob, nh_l["race_eth_code"].values, n_boot=1000, seed=SEED
        )
        fairness_details[m_name]["bootstrap_delta_race_age_vs_global"] = bootstrap_fairness_delta(
            y_l, p_te_ra, p_te_glob, nh_l["race_eth_code"].values, n_boot=1000, seed=SEED
        )

        # Pareto curve: Age 18-44 sensitivity targets × 65+ specificity floors
        for s_tgt in [0.30, 0.40, 0.50, 0.60, 0.70]:
            for sp_tgt in [0.35, 0.45, 0.55, 0.65]:
                pd_par, thrs_par = make_age_preds(p_oof_as, p_te_as, s_tgt, sp_tgt)
                fm_p = compute_fairness_metrics(y_l, p_te_as, pd_par, sex_l, nh_l["age"].values, nh_l["race_eth_code"].values)
                pareto_rows.append({
                    "model": m_name,
                    "oof_target_sen_18_44": s_tgt,
                    "oof_target_spe_65_plus": sp_tgt,
                    "thr_18_44": thrs_par["18-44"],
                    "thr_65_plus": thrs_par["65+"],
                    "net_benefit_bayes5": fm_p["net_benefit_bayes5"],
                    "age_sen_gap_65_minus_18": fm_p["age_sen_gap_65_minus_18"],
                    "abs_age_sen_gap": round(abs(fm_p["age_sen_gap_65_minus_18"]), 4),
                    "sen_18_44": fm_p["age_details"]["18-44"]["sen"],
                    "spe_18_44": fm_p["age_details"]["18-44"]["spe"],
                    "sen_65_plus": fm_p["age_details"]["65+"]["sen"],
                    "spe_65_plus": fm_p["age_details"]["65+"]["spe"],
                    "balanced_accuracy": fm_p["balanced_accuracy"],
                })

        if m_name == "lgbm":
            best_model_probs_for_yield = p_te_glob

    # ------------------------------------------------------------------
    # PART C: Undiagnosed CKD Screening Yield (KIQ022 on blind NHANES_L)
    # ------------------------------------------------------------------
    print("\n=== Experiment 4 Part C: Undiagnosed CKD Screening Yield (KIQ022, NHANES 2021-23) ===", flush=True)
    assert best_model_probs_for_yield is not None
    kiq = nh_l["ckd_awareness_kiq022"].values
    valid_kiq = np.isfinite(kiq)
    y_s35 = nh_l["ckd_stage35"].values
    y_alb = nh_l["albuminuria"].values

    phenotypes = {
        "all_ckd_kdigo": (y_l == 1) & valid_kiq,
        "stage35_egfr_lt_60": (y_s35 == 1) & valid_kiq,
        "albuminuria_only": (y_alb == 1) & (y_s35 == 0) & valid_kiq,
    }
    yield_out: dict = {"model_used": "lgbm__HIJ_to_L_global_platt", "n_nhanes_l_with_kiq022": int(valid_kiq.sum()), "phenotypes": {}}
    n_screened_total = int(valid_kiq.sum())
    for ph_name, mask_ph in phenotypes.items():
        n_tot = int(mask_ph.sum())
        m_unaware = mask_ph & (kiq == 0)
        n_unaware = int(m_unaware.sum())
        unaware_pct = 100.0 * n_unaware / max(1, n_tot)
        ph_entry = {
            "total_with_kiq022": n_tot,
            "unaware_count": n_unaware,
            "aware_count": n_tot - n_unaware,
            "unaware_pct": round(unaware_pct, 2),
            "thresholds": {},
        }
        for t_label, thr in [("bayes_5to1", BAYES_5), ("bayes_10to1", BAYES_10)]:
            flagged = (best_model_probs_for_yield >= thr) & valid_kiq
            detected_unaware = int((flagged & m_unaware).sum())
            n_flagged = int(flagged.sum())
            pct_det = 100.0 * detected_unaware / max(1, n_unaware)
            nns = n_flagged / detected_unaware if detected_unaware > 0 else float("nan")
            ph_entry["thresholds"][t_label] = {
                "threshold": round(thr, 4),
                "total_flagged_for_lab": n_flagged,
                "pct_population_flagged": round(100.0 * n_flagged / n_screened_total, 2),
                "undiagnosed_detected": detected_unaware,
                "pct_undiagnosed_detected": round(pct_det, 2),
                "tests_per_new_case_nns": round(nns, 2),
            }
        yield_out["phenotypes"][ph_name] = ph_entry
        b5 = ph_entry["thresholds"]["bayes_5to1"]
        b10 = ph_entry["thresholds"]["bayes_10to1"]
        print(
            f"  {ph_name:20s} | unaware={n_unaware}/{n_tot} ({unaware_pct:.1f}%) "
            f"| @B5 det={b5['undiagnosed_detected']} ({b5['pct_undiagnosed_detected']:.1f}%, NNS={b5['tests_per_new_case_nns']:.1f}) "
            f"| @B10 det={b10['undiagnosed_detected']} ({b10['pct_undiagnosed_detected']:.1f}%, NNS={b10['tests_per_new_case_nns']:.1f})",
            flush=True,
        )

    out_json = {
        "seed": SEED,
        "temporal_scaling_rows": scaling_rows,
        "scaling_paired_tests_HIJ_vs_J": scaling_tests,
        "fairness_remediation": fairness_details,
        "undiagnosed_ckd_yield": yield_out,
    }
    (RESULTS_DIR / "exp4_multicalibration_fairness.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    pd.DataFrame(scaling_rows).to_csv(RESULTS_DIR / "exp4_temporal_scaling.csv", index=False)
    pd.DataFrame(fairness_rows).to_csv(RESULTS_DIR / "exp4_fairness_comparison.csv", index=False)
    pd.DataFrame(pareto_rows).to_csv(RESULTS_DIR / "exp4_age_pareto.csv", index=False)
    print("\nSaved all Experiment 4 results cleanly!", flush=True)


if __name__ == "__main__":
    main()
