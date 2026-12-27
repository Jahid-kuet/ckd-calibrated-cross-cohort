"""Experiment 17 (Milestone 8): Core-5 Publication-Grade Statistical Rigor Suite.

Pre-specified statistical analysis plan (SAP) consolidating the 5 core paper-ready
experiments with multi-seed stability, bootstrap & CDC PSU-stratified survey 95%
CIs, exact finite-sample conformal quantiles, race-free deployable defaults,
50-split cross-task UAE Tawam transfer, and programmatic Markdown table output.

Outputs:
  - results/exp17_core5_publication_rigor.json      (strict RFC 8259)
  - results/exp17_primary_hypotheses_sap.csv
  - results/exp17_multiseed_stability.csv
  - results/exp17_conformal_exact_vs_conservative.csv
  - results/exp17_deployable_default_comparison.csv
  - results/exp17_survey_psu_bootstrap.csv
  - results/exp17_tawam_50splits_transfer.csv
  - docs/CORE_5_PAPER_SAP_AND_TABLES.md             (100% programmatically generated)
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import TomekLinks
from lightgbm import LGBMClassifier
from scipy.stats import rankdata, wilcoxon
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp4_multicalibration_fairness import (  # noqa: E402
    RACE_LABELS,
    age_band_arr,
    fit_apply_multical,
    fit_global_platt,
)
from exp8_clinical_baselines_and_survey_weights import (  # noqa: E402
    compute_bang_scored_2007,
    compute_kdigo_screening_rule,
    weighted_ece,
)
from harmonize import TIER1_COMMON_FEATURES  # noqa: E402
from metrics_utils import (  # noqa: E402
    clip_logit,
    compute_ece,
    holm_bonferroni,
    sigmoid,
)

warnings.filterwarnings("ignore")

RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
DOCS_DIR = ROOT / "docs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
DOCS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
SEEDS_10 = list(range(42, 52))
BAYES_5 = 1.0 / 6.0
TARGET_ALPHA = 0.10
N_BOOT_IND = 1000
N_BOOT_PSU = 500
N_TAWAM_SPLITS = 50


# ---------------------------------------------------------------------------
# Conformal Quantile Helpers (Exact vs Legacy Conservative)
# ---------------------------------------------------------------------------
def exact_conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Exact finite-sample split conformal quantile: k-th smallest score,
    k = ceil((n + 1) * (1 - alpha)). Returns 1.0 if k > n.

    Example: n = 100, alpha = 0.10 -> k = 91 (91st order statistic, 0-based idx 90).
    """
    s = np.sort(np.asarray(scores, dtype=float))
    n = len(s)
    if n == 0:
        return 1.0
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    if k <= 0:
        return float(s[0])
    if k > n:
        return 1.0
    return float(s[k - 1])


def conservative_conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Legacy conservative helper used in exp5/exp9 (off-by-one rank at n=100)."""
    s = np.asarray(scores, dtype=float)
    n = len(s)
    if n == 0:
        return 1.0
    lvl = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha)) / n))
    return float(np.quantile(s, lvl, method="higher"))


def fit_group_quantiles_mode(
    y_cal: np.ndarray,
    p_cal: np.ndarray,
    g_cal: np.ndarray,
    alpha: float,
    q_fn,
    min_group_n: int = 25,
) -> tuple[dict[str, float], dict[str, float]]:
    q0_glob = q_fn(p_cal[y_cal == 0], alpha)
    q1_glob = q_fn(1.0 - p_cal[y_cal == 1], alpha)
    q0_map, q1_map = {}, {}
    for g in sorted(set(g_cal)):
        m0 = (g_cal == g) & (y_cal == 0)
        m1 = (g_cal == g) & (y_cal == 1)
        n0, n1 = int(m0.sum()), int(m1.sum())
        w0 = min(1.0, n0 / float(min_group_n)) if n0 > 0 else 0.0
        w1 = min(1.0, n1 / float(min_group_n)) if n1 > 0 else 0.0
        qg0 = q_fn(p_cal[m0], alpha) if n0 > 0 else q0_glob
        qg1 = q_fn(1.0 - p_cal[m1], alpha) if n1 > 0 else q1_glob
        q0_map[g] = float(w0 * qg0 + (1.0 - w0) * q0_glob)
        q1_map[g] = float(w1 * qg1 + (1.0 - w1) * q1_glob)
    return q0_map, q1_map


def eval_conformal_metrics(
    y_true: np.ndarray,
    p_test: np.ndarray,
    q0_vec: np.ndarray,
    q1_vec: np.ndarray,
    ab_test: np.ndarray,
    rc_test: np.ndarray,
) -> dict[str, float]:
    in0 = p_test <= q0_vec
    in1 = (1.0 - p_test) <= q1_vec
    sz = in0.astype(int) + in1.astype(int)
    only0 = in0 & (~in1)
    both = in0 & in1
    age_covs = {}
    for ab in ["18-44", "45-64", "65+"]:
        m = (ab_test == ab) & (y_true == 1)
        age_covs[ab] = float(np.mean(in1[m])) if np.any(m) else float("nan")
    race_covs = {}
    for rc in sorted(set(rc_test)):
        m = (rc_test == rc) & (y_true == 1)
        if np.any(m):
            race_covs[rc] = float(np.mean(in1[m]))
    return {
        "class1_ckd_coverage": float(np.mean(in1[y_true == 1])),
        "class0_nonckd_coverage": float(np.mean(in0[y_true == 0])),
        "cov_18_44": age_covs["18-44"],
        "cov_45_64": age_covs["45-64"],
        "cov_65_plus": age_covs["65+"],
        "worst_age_ckd_cov": float(min(age_covs.values())),
        "worst_race_ckd_cov": float(min(race_covs.values())),
        "avg_set_size": float(np.mean(sz)),
        "pct_conf_neg_0": float(100.0 * np.mean(only0)),
        "pct_refer_01": float(100.0 * np.mean(both)),
    }


# ---------------------------------------------------------------------------
# Model & Metric Helpers
# ---------------------------------------------------------------------------
def make_lgbm_pipe(seed: int) -> Pipeline:
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("scl", StandardScaler()),
        ("clf", LGBMClassifier(
            n_estimators=200, max_depth=3, num_leaves=7, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=2.0,
            random_state=seed, n_jobs=1, verbose=-1,
        )),
    ])


def make_xgb_pipe(seed: int) -> Pipeline:
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("scl", StandardScaler()),
        ("clf", XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=2.0,
            eval_metric="logloss", random_state=seed, n_jobs=1,
        )),
    ])


def make_lgbm_imb_pipe(treatment: str, seed: int) -> ImbPipeline:
    clf = LGBMClassifier(
        n_estimators=200, max_depth=3, num_leaves=7, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=2.0,
        random_state=seed, n_jobs=1, verbose=-1,
    )
    if treatment == "smote":
        return ImbPipeline([
            ("imp", SimpleImputer(strategy="median")), ("scl", StandardScaler()),
            ("sm", SMOTE(random_state=seed)), ("clf", clf),
        ])
    if treatment == "ro_tl":
        return ImbPipeline([
            ("imp", SimpleImputer(strategy="median")), ("scl", StandardScaler()),
            ("ro", RandomOverSampler(random_state=seed)), ("tl", TomekLinks(sampling_strategy="all")),
            ("clf", clf),
        ])
    raise ValueError(treatment)


def make_xgb_imb_pipe(treatment: str, seed: int) -> ImbPipeline:
    clf = XGBClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=2.0,
        eval_metric="logloss", random_state=seed, n_jobs=1,
    )
    if treatment == "ro_tl":
        return ImbPipeline([
            ("imp", SimpleImputer(strategy="median")), ("scl", StandardScaler()),
            ("ro", RandomOverSampler(random_state=seed)), ("tl", TomekLinks(sampling_strategy="all")),
            ("clf", clf),
        ])
    raise ValueError(treatment)


def fit_platt_predict(pipe_fn, X_tr: pd.DataFrame, y_tr: np.ndarray, X_te: pd.DataFrame, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_raw = cross_val_predict(pipe_fn(seed), X_tr, y_tr, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    oof_lo = clip_logit(oof_raw)
    a0, b0 = fit_global_platt(oof_lo, y_tr)
    pf = pipe_fn(seed).fit(X_tr, y_tr)
    te_lo = clip_logit(pf.predict_proba(X_te)[:, 1])
    return oof_lo, te_lo, sigmoid(a0 * te_lo + b0)


def net_benefit_single(y: np.ndarray, p: np.ndarray, thr: float = BAYES_5, weights: np.ndarray | None = None) -> float:
    pred = p >= thr
    odds = thr / (1.0 - thr)
    if weights is None:
        n = float(len(y))
        tp = float(np.sum((y == 1) & pred))
        fp = float(np.sum((y == 0) & pred))
        return (tp / n) - (fp / n) * odds
    wt = float(np.sum(weights))
    tp = float(np.sum(weights[(y == 1) & pred]))
    fp = float(np.sum(weights[(y == 0) & pred]))
    return (tp / wt) - (fp / wt) * odds


def fast_auc(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=int)
    pos = y == 1
    n1 = int(pos.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = rankdata(p, method="average")
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def paired_strat_boot(
    y: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    metric_fn,
    n_boot: int = N_BOOT_IND,
    seed: int = SEED,
) -> dict[str, float]:
    obs = float(metric_fn(y, p_a) - metric_fn(y, p_b))
    rng = np.random.default_rng(seed)
    pos_i = np.where(y == 1)[0]
    neg_i = np.where(y == 0)[0]
    diffs = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = np.concatenate([
            rng.choice(pos_i, size=len(pos_i), replace=True),
            rng.choice(neg_i, size=len(neg_i), replace=True),
        ])
        diffs[b] = float(metric_fn(y[idx], p_a[idx]) - metric_fn(y[idx], p_b[idx]))
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    p_val = float(min(1.0, 2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0))))
    return {
        "obs_diff": round(obs, 4),
        "ci_lo": round(float(lo), 4),
        "ci_hi": round(float(hi), 4),
        "p_value": round(p_val, 5),
    }


def race_citl_summary(y: np.ndarray, p: np.ndarray, race: np.ndarray) -> tuple[float, float]:
    max_abs = 0.0
    nhb = 0.0
    for r in sorted(set(race)):
        m = race == r
        c = float(np.mean(p[m]) - np.mean(y[m]))
        max_abs = max(max_abs, abs(c))
        if r == "Non-Hispanic Black":
            nhb = c
    return max_abs, nhb


def ci_pct(arr: np.ndarray) -> tuple[float, float]:
    lo, hi = np.quantile(arr, [0.025, 0.975])
    return float(lo), float(hi)


def compute_post_strat_weights(nh_l: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """Post-stratify complete-case NHANES 2021-2023 WTMEC2YR weights to full
    DEMO_L adult population margins (RIDAGEYR >= 18, WTMEC2YR > 0, ~253.82M).
    """
    demo = pd.read_sas(RAW_DIR / "nhanes_2021_2023" / "DEMO_L.xpt")
    ad = demo[(demo["RIDAGEYR"] >= 18) & (demo["WTMEC2YR"] > 0)].copy()
    ad["ab"] = age_band_arr(ad["RIDAGEYR"].to_numpy(dtype=float))
    ad["sex_f"] = (ad["RIAGENDR"].to_numpy(dtype=float) == 2.0).astype(int)
    ad["race"] = ad["RIDRETH3"].fillna(7.0).astype(int)
    target_total_m = float(ad["WTMEC2YR"].sum() / 1e6)

    cc = pd.DataFrame({
        "ab": age_band_arr(nh_l["age"].to_numpy(dtype=float)),
        "sex_f": nh_l["sex_female"].to_numpy(dtype=int),
        "race": pd.Series(nh_l["race_eth_code"]).fillna(7.0).astype(int).to_numpy(),
        "w": nh_l["wtmec2yr"].to_numpy(dtype=float),
    })

    # Check if every (ab, sex_f, race) cell is populated in complete-case rows
    tgt_3 = ad.groupby(["ab", "sex_f", "race"])["WTMEC2YR"].sum()
    cc_3 = cc.groupby(["ab", "sex_f", "race"])["w"].sum()
    missing_cells = [k for k in tgt_3.index if cc_3.get(k, 0.0) <= 0.0]

    if len(missing_cells) == 0:
        scheme = "age_band_x_sex_x_race_eth"
        factors = {k: float(tgt_3[k] / cc_3[k]) for k in tgt_3.index}
        w_ps = np.array([
            cc["w"].iat[i] * factors[(cc["ab"].iat[i], int(cc["sex_f"].iat[i]), int(cc["race"].iat[i]))]
            for i in range(len(cc))
        ], dtype=float)
        n_cells = int(len(tgt_3))
    else:
        scheme = "age_band_x_sex_fallback"
        tgt_2 = ad.groupby(["ab", "sex_f"])["WTMEC2YR"].sum()
        cc_2 = cc.groupby(["ab", "sex_f"])["w"].sum()
        factors = {k: float(tgt_2[k] / cc_2[k]) for k in tgt_2.index}
        w_ps = np.array([
            cc["w"].iat[i] * factors[(cc["ab"].iat[i], int(cc["sex_f"].iat[i]))]
            for i in range(len(cc))
        ], dtype=float)
        n_cells = int(len(tgt_2))

    ps_total_m = float(np.sum(w_ps) / 1e6)
    rel_err = abs(ps_total_m - target_total_m) / target_total_m
    meta = {
        "scheme": scheme,
        "n_cells": n_cells,
        "demo_l_adults_n": int(len(ad)),
        "demo_l_target_millions": round(target_total_m, 2),
        "raw_complete_case_millions": round(float(np.sum(cc["w"]) / 1e6), 2),
        "post_stratified_millions": round(ps_total_m, 2),
        "relative_total_error": round(rel_err, 8),
        "weight_scale_min": round(float(np.min(w_ps / cc["w"].to_numpy())), 3),
        "weight_scale_max": round(float(np.max(w_ps / cc["w"].to_numpy())), 3),
    }
    return w_ps, meta


def main() -> None:
    nh_j = pd.read_csv(PROC_DIR / "nhanes_2017_2018.csv")
    nh_dev = pd.read_csv(PROC_DIR / "nhanes_dev_2013_2018.csv")
    nh_l = pd.read_csv(PROC_DIR / "nhanes_2021_2023.csv")
    tawam = pd.read_csv(PROC_DIR / "tawam_uae.csv")

    t0_feats = ["age", "sex_female", "bmi", "sbp", "dbp", "diabetes_hx", "hypertension_hx", "smoking_hx"]
    t1b_feats = list(TIER1_COMMON_FEATURES)
    t1c_feats = list(TIER1_COMMON_FEATURES) + ["hemoglobin"]

    y_j = nh_j["ckd_kdigo"].to_numpy(dtype=int)
    y_dev = nh_dev["ckd_kdigo"].to_numpy(dtype=int)
    y_l = nh_l["ckd_kdigo"].to_numpy(dtype=int)
    ab_dev = age_band_arr(nh_dev["age"].to_numpy(dtype=float))
    ab_l = age_band_arr(nh_l["age"].to_numpy(dtype=float))
    sex_dev = nh_dev["sex_female"].to_numpy(dtype=int)
    sex_l = nh_l["sex_female"].to_numpy(dtype=int)
    rc_dev = pd.Series(nh_dev["race_eth_code"].values).map(RACE_LABELS).fillna("Other/Multi-Racial").to_numpy()
    rc_l = pd.Series(nh_l["race_eth_code"].values).map(RACE_LABELS).fillna("Other/Multi-Racial").to_numpy()
    as_dev = np.array([f"{a}__{'F' if s == 1 else 'M'}" for a, s in zip(ab_dev, sex_dev)])
    as_l = np.array([f"{a}__{'F' if s == 1 else 'M'}" for a, s in zip(ab_l, sex_l)])
    ra_dev = np.array([f"{r}__{a}" for r, a in zip(rc_dev, ab_dev)])
    ra_l = np.array([f"{r}__{a}" for r, a in zip(rc_l, ab_l)])

    # ------------------------------------------------------------------
    # PART B: 10-Seed Stability Across Core 1, Core 3, Core 5
    # ------------------------------------------------------------------
    print("=== Part B: 10-Seed Stability (seeds 42..51) ===", flush=True)
    seed_records: dict[str, list[dict[str, float]]] = {}
    def rec(key: str, d: dict[str, float]) -> None:
        seed_records.setdefault(key, []).append(d)

    # Save seed-42 canonical predictions for Part A / D / E
    canon: dict[str, np.ndarray] = {}

    sc_dev = compute_bang_scored_2007(nh_dev)
    sc_l = compute_bang_scored_2007(nh_l)
    sc_lr = LogisticRegression(C=100.0, solver="lbfgs", max_iter=1000).fit(sc_dev.reshape(-1, 1), y_dev)
    p_sc_l = sc_lr.predict_proba(sc_l.reshape(-1, 1))[:, 1]
    canon["Mod_Partial_SCORED_2007"] = p_sc_l
    sc_metrics = {
        "roc_auc": float(roc_auc_score(y_l, p_sc_l)),
        "pr_auc": float(average_precision_score(y_l, p_sc_l)),
        "brier": float(brier_score_loss(y_l, p_sc_l)),
        "ece_10q": float(compute_ece(y_l, p_sc_l, 10)),
        "nb_167": net_benefit_single(y_l, p_sc_l, BAYES_5),
    }
    rec("core3__Mod_Partial_SCORED_2007", sc_metrics)

    for s in SEEDS_10:
        # Core 1: J-only vs HIJ scaling + resampling
        _, _, p_lgb_j = fit_platt_predict(make_lgbm_pipe, nh_j[t1b_feats], y_j, nh_l[t1b_feats], s)
        lo_lgb_hij, te_lgb_hij, p_lgb_hij = fit_platt_predict(make_lgbm_pipe, nh_dev[t1b_feats], y_dev, nh_l[t1b_feats], s)
        p_lgb_sm = make_lgbm_imb_pipe("smote", s).fit(nh_j[t1b_feats], y_j).predict_proba(nh_l[t1b_feats])[:, 1]
        p_lgb_rt = make_lgbm_imb_pipe("ro_tl", s).fit(nh_j[t1b_feats], y_j).predict_proba(nh_l[t1b_feats])[:, 1]

        _, _, p_xgb_j = fit_platt_predict(make_xgb_pipe, nh_j[t1b_feats], y_j, nh_l[t1b_feats], s)
        _, _, p_xgb_hij = fit_platt_predict(make_xgb_pipe, nh_dev[t1b_feats], y_dev, nh_l[t1b_feats], s)
        p_xgb_rt = make_xgb_imb_pipe("ro_tl", s).fit(nh_j[t1b_feats], y_j).predict_proba(nh_l[t1b_feats])[:, 1]

        # Core 3: Screening tiers
        _, _, p_t0 = fit_platt_predict(make_lgbm_pipe, nh_dev[t0_feats], y_dev, nh_l[t0_feats], s)
        _, _, p_t1c = fit_platt_predict(make_lgbm_pipe, nh_dev[t1c_feats], y_dev, nh_l[t1c_feats], s)

        # Core 5: Multicalibration fairness (race-free age_sex vs race-aware race_age)
        _, p_as, _ = fit_apply_multical(lo_lgb_hij, y_dev, as_dev, te_lgb_hij, as_l, l2_penalty=10.0)
        _, p_ra, _ = fit_apply_multical(lo_lgb_hij, y_dev, ra_dev, te_lgb_hij, ra_l, l2_penalty=10.0)

        for key, pr in [
            ("core1__lgbm_j_only_platt", p_lgb_j),
            ("core1__lgbm_hij_platt", p_lgb_hij),
            ("core1__lgbm_j_only_smote", p_lgb_sm),
            ("core1__lgbm_j_only_ro_tl", p_lgb_rt),
            ("core1__xgb_j_only_platt", p_xgb_j),
            ("core1__xgb_hij_platt", p_xgb_hij),
            ("core1__xgb_j_only_ro_tl", p_xgb_rt),
            ("core3__Tier_0_ZeroLab_LGBM", p_t0),
            ("core3__Tier_1B_Common10_LGBM", p_lgb_hij),
            ("core3__Tier_1C_CBC_LGBM", p_t1c),
        ]:
            rec(key, {
                "roc_auc": float(roc_auc_score(y_l, pr)),
                "pr_auc": float(average_precision_score(y_l, pr)),
                "brier": float(brier_score_loss(y_l, pr)),
                "ece_10q": float(compute_ece(y_l, pr, 10)),
                "nb_167": net_benefit_single(y_l, pr, BAYES_5),
            })

        for key, pr in [
            ("core5__global_platt_racefree", p_lgb_hij),
            ("core5__age_sex_multical_racefree", p_as),
            ("core5__race_age_multical_raceaware", p_ra),
        ]:
            m_abs, nhb_c = race_citl_summary(y_l, pr, rc_l)
            rec(key, {
                "roc_auc": float(roc_auc_score(y_l, pr)),
                "brier": float(brier_score_loss(y_l, pr)),
                "ece_10q": float(compute_ece(y_l, pr, 10)),
                "max_race_abs_citl": m_abs,
                "nh_black_citl": nhb_c,
            })

        if s == SEED:
            canon["lgbm_j_only_platt"] = p_lgb_j
            canon["lgbm_j_only_ro_tl"] = p_lgb_rt
            canon["lgbm_hij_platt"] = p_lgb_hij
            canon["lgbm_hij_age_sex_mc"] = p_as
            canon["lgbm_hij_race_age_mc"] = p_ra
            canon["Tier_0_ZeroLab_LGBM"] = p_t0
            canon["Tier_1C_CBC_LGBM"] = p_t1c

    ms_rows = []
    for key, recs in seed_records.items():
        n_s = len(recs)
        for met in recs[0].keys():
            vals = np.array([r[met] for r in recs], dtype=float)
            ms_rows.append({
                "experiment_model": key,
                "metric": met,
                "n_seeds": n_s,
                "mean": round(float(np.mean(vals)), 4),
                "sd": round(float(np.std(vals, ddof=1)), 4) if n_s > 1 else 0.0,
                "min": round(float(np.min(vals)), 4),
                "max": round(float(np.max(vals)), 4),
            })
    pd.DataFrame(ms_rows).to_csv(RESULTS_DIR / "exp17_multiseed_stability.csv", index=False)
    for key in ["core1__lgbm_hij_platt", "core1__lgbm_j_only_ro_tl", "core3__Tier_0_ZeroLab_LGBM", "core5__race_age_multical_raceaware"]:
        sub = {r["metric"]: f"{r['mean']:.4f}±{r['sd']:.4f}" for r in ms_rows if r["experiment_model"] == key}
        print(f"  {key:36s} | {sub}", flush=True)

    # ------------------------------------------------------------------
    # PART C: Exact vs Conservative Conformal Rank Across 10 Splits
    # ------------------------------------------------------------------
    print("\n=== Part C: Exact vs Conservative Conformal Rank (10 splits, 90% nominal) ===", flush=True)
    conf_split_recs: list[dict] = []
    canon_conf: dict[str, dict] = {}
    for s in SEEDS_10:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=s)
        fi, ci = next(sss.split(nh_dev[t1b_feats], y_dev))
        cv_i = StratifiedKFold(n_splits=5, shuffle=True, random_state=s)
        oof_s = cross_val_predict(make_lgbm_pipe(s), nh_dev[t1b_feats].iloc[fi], y_dev[fi], cv=cv_i, method="predict_proba", n_jobs=1)[:, 1]
        a0, b0 = fit_global_platt(clip_logit(oof_s), y_dev[fi])
        pf = make_lgbm_pipe(s).fit(nh_dev[t1b_feats].iloc[fi], y_dev[fi])
        p_cal = sigmoid(a0 * clip_logit(pf.predict_proba(nh_dev[t1b_feats].iloc[ci])[:, 1]) + b0)
        p_te = sigmoid(a0 * clip_logit(pf.predict_proba(nh_l[t1b_feats])[:, 1]) + b0)
        y_cal_s = y_dev[ci]
        ab_cal_s = ab_dev[ci]
        rc_cal_s = rc_dev[ci]

        for mode_lbl, q_fn in [("exact_finite_sample", exact_conformal_quantile), ("legacy_conservative", conservative_conformal_quantile)]:
            q0_m = q_fn(p_cal[y_cal_s == 0], TARGET_ALPHA)
            q1_m = q_fn(1.0 - p_cal[y_cal_s == 1], TARGET_ALPHA)
            res_m = eval_conformal_metrics(
                y_l, p_te, np.full(len(y_l), q0_m), np.full(len(y_l), q1_m), ab_l, rc_l
            )
            conf_split_recs.append({"seed": s, "method": "class_mondrian_cp", "rank_rule": mode_lbl, **res_m})

            q0_a, q1_a = fit_group_quantiles_mode(y_cal_s, p_cal, ab_cal_s, TARGET_ALPHA, q_fn)
            q0_va = np.array([q0_a[a] for a in ab_l])
            q1_va = np.array([q1_a[a] for a in ab_l])
            res_a = eval_conformal_metrics(y_l, p_te, q0_va, q1_va, ab_l, rc_l)
            conf_split_recs.append({"seed": s, "method": "age_class_gc_mcp", "rank_rule": mode_lbl, **res_a})

            if s == SEED and mode_lbl == "exact_finite_sample":
                q0_r, q1_r = fit_group_quantiles_mode(y_cal_s, p_cal, rc_cal_s, TARGET_ALPHA, q_fn)
                q0_env = np.array([max(q0_a[a], q0_r[r]) for a, r in zip(ab_l, rc_l)])
                q1_env = np.array([max(q1_a[a], q1_r[r]) for a, r in zip(ab_l, rc_l)])
                # Also store paired seed-42 arrays for Part A H4 & Part D
                canon_conf["p_te"] = p_te
                canon_conf["mond_in1"] = (1.0 - p_te) <= q1_m
                canon_conf["age_in0"] = p_te <= q0_va
                canon_conf["age_in1"] = (1.0 - p_te) <= q1_va
                canon_conf["env_in0"] = p_te <= q0_env
                canon_conf["env_in1"] = (1.0 - p_te) <= q1_env

                # Age×Sex race-free and Race×Age race-aware recalibrated conformal on same split
                lo_oof_s = clip_logit(oof_s)
                lo_te_s = clip_logit(pf.predict_proba(nh_l[t1b_feats])[:, 1])
                _, p_te_as_s, _ = fit_apply_multical(lo_oof_s, y_dev[fi], as_dev[fi], lo_te_s, as_l, l2_penalty=10.0)
                _, p_te_ra_s, _ = fit_apply_multical(lo_oof_s, y_dev[fi], ra_dev[fi], lo_te_s, ra_l, l2_penalty=10.0)
                canon_conf["p_te_as"] = p_te_as_s
                canon_conf["p_te_ra"] = p_te_ra_s

    df_cs = pd.DataFrame(conf_split_recs)
    conf_cmp_rows = []
    for (meth, rr), grp in df_cs.groupby(["method", "rank_rule"], sort=False):
        row = {"method": meth, "rank_rule": rr, "n_splits": int(len(grp))}
        for col in ["class1_ckd_coverage", "cov_18_44", "cov_45_64", "cov_65_plus", "worst_race_ckd_cov", "avg_set_size", "pct_conf_neg_0", "pct_refer_01"]:
            row[f"{col}_mean"] = round(float(grp[col].mean()), 4)
            row[f"{col}_sd"] = round(float(grp[col].std(ddof=1)), 4)
        conf_cmp_rows.append(row)
        print(
            f"  {meth:20s} | {rr:20s} | CKD={row['class1_ckd_coverage_mean']:.4f}±{row['class1_ckd_coverage_sd']:.4f} "
            f"| 18-44={row['cov_18_44_mean']:.4f} | Size={row['avg_set_size_mean']:.4f} | Skip={row['pct_conf_neg_0_mean']:.1f}%",
            flush=True,
        )
    pd.DataFrame(conf_cmp_rows).to_csv(RESULTS_DIR / "exp17_conformal_exact_vs_conservative.csv", index=False)

    # ------------------------------------------------------------------
    # PART D: Race-Free Deployable Default vs Race-Aware Variants (95% CIs)
    # ------------------------------------------------------------------
    print("\n=== Part D: Race-Free Deployable Default vs Race-Aware Variants (1,000 bootstrap CIs) ===", flush=True)
    variants = [
        ("Default_RaceFree__GlobalPlatt_AgeClassGC", False, canon_conf["p_te"], canon_conf["age_in0"], canon_conf["age_in1"]),
        ("RaceFree__AgeSexMultical_AgeClassGC", False, canon_conf["p_te_as"], canon_conf["age_in0"], canon_conf["age_in1"]),
        ("RaceAware_Prob__RaceAgeMultical_AgeClassGC", True, canon_conf["p_te_ra"], canon_conf["age_in0"], canon_conf["age_in1"]),
        ("RaceAware_Conf__GlobalPlatt_MaxEnvelopeGC", True, canon_conf["p_te"], canon_conf["env_in0"], canon_conf["env_in1"]),
    ]
    rng_d = np.random.default_rng(SEED)
    pos_i = np.where(y_l == 1)[0]
    neg_i = np.where(y_l == 0)[0]
    boot_indices = [
        np.concatenate([rng_d.choice(pos_i, len(pos_i), replace=True), rng_d.choice(neg_i, len(neg_i), replace=True)])
        for _ in range(N_BOOT_IND)
    ]

    def eval_variant_vec(idx: np.ndarray, pr: np.ndarray, in0: np.ndarray, in1: np.ndarray) -> dict[str, float]:
        yi = y_l[idx]
        pi = pr[idx]
        i0 = in0[idx]
        i1 = in1[idx]
        abi = ab_l[idx]
        rci = rc_l[idx]
        max_c, nhb_c = race_citl_summary(yi, pi, rci)
        age_cs = [float(np.mean(i1[(abi == ab) & (yi == 1)])) for ab in ["18-44", "45-64", "65+"]]
        race_cs = [float(np.mean(i1[(rci == r) & (yi == 1)])) for r in sorted(set(rci)) if np.any((rci == r) & (yi == 1))]
        sz = i0.astype(int) + i1.astype(int)
        return {
            "roc_auc": fast_auc(yi, pi),
            "ece_10q": compute_ece(yi, pi, 10),
            "max_race_abs_citl": max_c,
            "nh_black_citl": nhb_c,
            "worst_age_ckd_cov": min(age_cs),
            "worst_race_ckd_cov": min(race_cs),
            "avg_set_size": float(np.mean(sz)),
            "pct_conf_neg_0": float(100.0 * np.mean(i0 & (~i1))),
            "pct_refer_01": float(100.0 * np.mean(i0 & i1)),
        }

    dep_rows = []
    full_idx = np.arange(len(y_l))
    for v_name, uses_race, pr, i0, i1 in variants:
        pt = eval_variant_vec(full_idx, pr, i0, i1)
        boots = {k: np.empty(N_BOOT_IND, dtype=float) for k in pt.keys()}
        for b, bidx in enumerate(boot_indices):
            bv = eval_variant_vec(bidx, pr, i0, i1)
            for k, val in bv.items():
                boots[k][b] = val
        row = {"variant": v_name, "race_at_inference": uses_race}
        for k in pt.keys():
            lo, hi = ci_pct(boots[k])
            row[k] = round(pt[k], 4)
            row[f"{k}_ci_lo"] = round(lo, 4)
            row[f"{k}_ci_hi"] = round(hi, 4)
        dep_rows.append(row)
        print(
            f"  {v_name:44s} | race={str(uses_race):5s} | AUC={row['roc_auc']:.4f} "
            f"| Max|CITL|={row['max_race_abs_citl']:.4f} | WAge={row['worst_age_ckd_cov']:.3f} "
            f"| WRace={row['worst_race_ckd_cov']:.3f} | Refer={row['pct_refer_01']:.1f}%",
            flush=True,
        )
    pd.DataFrame(dep_rows).to_csv(RESULTS_DIR / "exp17_deployable_default_comparison.csv", index=False)

    # ------------------------------------------------------------------
    # PART E: CDC Complex-Survey PSU-Stratified Bootstrap (Raw vs Post-Stratified)
    # ------------------------------------------------------------------
    print("\n=== Part E: CDC PSU-Stratified Survey Bootstrap (500 reps, Raw vs DEMO_L Post-Stratified) ===", flush=True)
    w_raw = nh_l["wtmec2yr"].to_numpy(dtype=float)
    w_ps, ps_meta = compute_post_strat_weights(nh_l)
    print(
        f"  Post-stratification ({ps_meta['scheme']}, {ps_meta['n_cells']} cells): "
        f"{ps_meta['raw_complete_case_millions']:.2f}M -> {ps_meta['post_stratified_millions']:.2f}M "
        f"(DEMO_L target={ps_meta['demo_l_target_millions']:.2f}M, rel_err={ps_meta['relative_total_error']:.2e})",
        flush=True,
    )

    strata = nh_l["sdmvstra"].to_numpy(dtype=int)
    psu = nh_l["sdmvpsu"].to_numpy(dtype=int)
    kiq_l = nh_l["ckd_awareness_kiq022"].to_numpy(dtype=float)
    unaw_ok = np.isfinite(kiq_l)
    unaw_flag = (y_l == 1) & unaw_ok & (kiq_l == 0)

    # Map each stratum to its PSU row index arrays
    stratum_psu_idx: list[list[np.ndarray]] = []
    for st in sorted(set(strata)):
        psus_in_st = sorted(set(psu[strata == st]))
        stratum_psu_idx.append([np.where((strata == st) & (psu == pv))[0] for pv in psus_in_st])

    rng_p = np.random.default_rng(SEED)
    psu_boot_idx: list[np.ndarray] = []
    for _ in range(N_BOOT_PSU):
        parts = []
        for psu_list in stratum_psu_idx:
            m_h = len(psu_list)
            picks = rng_p.integers(0, m_h, size=m_h)
            for pk in picks:
                parts.append(psu_list[pk])
        psu_boot_idx.append(np.concatenate(parts))

    kdigo_rule = compute_kdigo_screening_rule(nh_l).astype(bool)
    survey_models = [
        ("Mod_Partial_SCORED_2007", canon["Mod_Partial_SCORED_2007"], canon["Mod_Partial_SCORED_2007"] >= BAYES_5),
        ("Tier_0_ZeroLab_LGBM", canon["Tier_0_ZeroLab_LGBM"], canon["Tier_0_ZeroLab_LGBM"] >= BAYES_5),
        ("Tier_1B_Common10_LGBM_global", canon["lgbm_hij_platt"], canon["lgbm_hij_platt"] >= BAYES_5),
        ("Tier_1B_Common10_LGBM_race_age_mc", canon["lgbm_hij_race_age_mc"], canon["lgbm_hij_race_age_mc"] >= BAYES_5),
        ("Tier_1C_CBC_LGBM", canon["Tier_1C_CBC_LGBM"], canon["Tier_1C_CBC_LGBM"] >= BAYES_5),
    ]

    def calc_sw(idx: np.ndarray, w_base: np.ndarray, pr: np.ndarray, flag: np.ndarray) -> dict[str, float]:
        yi = y_l[idx]
        wi = w_base[idx]
        pi = pr[idx]
        fi = flag[idx]
        ui = unaw_flag[idx]
        return {
            "weighted_roc_auc": float(roc_auc_score(yi, pi, sample_weight=wi)),
            "weighted_pr_auc": float(average_precision_score(yi, pi, sample_weight=wi)),
            "weighted_brier": float(brier_score_loss(yi, pi, sample_weight=wi)),
            "weighted_ece": weighted_ece(yi, pi, wi, n_bins=10),
            "weighted_nb_167": net_benefit_single(yi, pi, BAYES_5, weights=wi),
            "us_undiag_detected_millions": float(np.sum(wi[fi & ui]) / 1e6),
        }

    psu_rows = []
    # Also cache PSU bootstrap AUC/NB diffs for H3 (Tier 1B global vs Mod. Partial SCORED)
    h3_wauc_diffs_ps = np.empty(N_BOOT_PSU, dtype=float)
    h3_wnb_diffs_ps = np.empty(N_BOOT_PSU, dtype=float)

    for basis_lbl, w_vec in [("raw_wtmec2yr", w_raw), ("post_stratified_wtmec2yr", w_ps)]:
        tot_m = float(np.sum(w_vec) / 1e6)
        for m_lbl, pr, fl in survey_models:
            pt = calc_sw(full_idx, w_vec, pr, fl)
            bm = {k: np.empty(N_BOOT_PSU, dtype=float) for k in pt.keys()}
            for b, bidx in enumerate(psu_boot_idx):
                bv = calc_sw(bidx, w_vec, pr, fl)
                for k, v in bv.items():
                    bm[k][b] = v
                if basis_lbl == "post_stratified_wtmec2yr" and m_lbl == "Tier_1B_Common10_LGBM_global":
                    h3_wauc_diffs_ps[b] = bv["weighted_roc_auc"]
                    h3_wnb_diffs_ps[b] = bv["weighted_nb_167"]
                elif basis_lbl == "post_stratified_wtmec2yr" and m_lbl == "Mod_Partial_SCORED_2007":
                    h3_wauc_diffs_ps[b] -= bv["weighted_roc_auc"]
                    h3_wnb_diffs_ps[b] -= bv["weighted_nb_167"]
            row = {"weight_basis": basis_lbl, "us_adults_millions": round(tot_m, 2), "model": m_lbl}
            for k in pt.keys():
                lo, hi = ci_pct(bm[k])
                row[k] = round(pt[k], 4)
                row[f"{k}_ci_lo"] = round(lo, 4)
                row[f"{k}_ci_hi"] = round(hi, 4)
            psu_rows.append(row)
            print(
                f"  [{basis_lbl[:3]}] {m_lbl:34s} | wAUC={row['weighted_roc_auc']:.4f} [{row['weighted_roc_auc_ci_lo']:.4f}, {row['weighted_roc_auc_ci_hi']:.4f}] "
                f"| Det={row['us_undiag_detected_millions']:.1f}M [{row['us_undiag_detected_millions_ci_lo']:.1f}, {row['us_undiag_detected_millions_ci_hi']:.1f}]",
                flush=True,
            )
        # KDIGO Guideline Rule detected millions row
        pt_kd = float(np.sum(w_vec[kdigo_rule & unaw_flag]) / 1e6)
        bkd = np.array([float(np.sum(w_vec[bidx][kdigo_rule[bidx] & unaw_flag[bidx]]) / 1e6) for bidx in psu_boot_idx])
        lo_k, hi_k = ci_pct(bkd)
        psu_rows.append({
            "weight_basis": basis_lbl, "us_adults_millions": round(tot_m, 2), "model": "KDIGO_Guideline_Rule",
            "weighted_roc_auc": None, "weighted_roc_auc_ci_lo": None, "weighted_roc_auc_ci_hi": None,
            "weighted_pr_auc": None, "weighted_pr_auc_ci_lo": None, "weighted_pr_auc_ci_hi": None,
            "weighted_brier": None, "weighted_brier_ci_lo": None, "weighted_brier_ci_hi": None,
            "weighted_ece": None, "weighted_ece_ci_lo": None, "weighted_ece_ci_hi": None,
            "weighted_nb_167": None, "weighted_nb_167_ci_lo": None, "weighted_nb_167_ci_hi": None,
            "us_undiag_detected_millions": round(pt_kd, 4),
            "us_undiag_detected_millions_ci_lo": round(lo_k, 4),
            "us_undiag_detected_millions_ci_hi": round(hi_k, 4),
        })
    # Note loop order: Mod_Partial_SCORED_2007 ran BEFORE Tier_1B_Common10_LGBM_global!
    # Recompute H3 paired differences cleanly without relying on loop order:
    h3_wauc_diffs = np.empty(N_BOOT_PSU, dtype=float)
    h3_wnb_diffs = np.empty(N_BOOT_PSU, dtype=float)
    p_t1b_c = canon["lgbm_hij_platt"]
    p_sc_c = canon["Mod_Partial_SCORED_2007"]
    for b, bidx in enumerate(psu_boot_idx):
        yi, wi = y_l[bidx], w_ps[bidx]
        h3_wauc_diffs[b] = float(roc_auc_score(yi, p_t1b_c[bidx], sample_weight=wi) - roc_auc_score(yi, p_sc_c[bidx], sample_weight=wi))
        h3_wnb_diffs[b] = net_benefit_single(yi, p_t1b_c[bidx], BAYES_5, weights=wi) - net_benefit_single(yi, p_sc_c[bidx], BAYES_5, weights=wi)

    pd.DataFrame(psu_rows).to_csv(RESULTS_DIR / "exp17_survey_psu_bootstrap.csv", index=False)

    # ------------------------------------------------------------------
    # PART F: 50-Split Cross-Task Transfer (US Prevalent -> UAE 9-Yr Incident)
    # ------------------------------------------------------------------
    print(f"\n=== Part F: {N_TAWAM_SPLITS}-Split Cross-Task Transfer (US Prevalent -> UAE 9-Yr Incident, LightGBM) ===", flush=True)
    X_src = nh_j[t1b_feats]
    y_src = nh_j["ckd_stage35"].to_numpy(dtype=int)
    X_tw = tawam[t1b_feats]
    y_tw = tawam["event_ckd35"].to_numpy(dtype=int)

    src_cal = CalibratedClassifierCV(estimator=make_lgbm_pipe(SEED), method="sigmoid", cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED))
    src_cal.fit(X_src, y_src)
    p_tw_zs_all = src_cal.predict_proba(X_tw)[:, 1]
    l_tw_zs_all = clip_logit(p_tw_zs_all)

    sss_tw = StratifiedShuffleSplit(n_splits=N_TAWAM_SPLITS, train_size=0.20, random_state=SEED)
    tw_metrics: dict[str, dict[str, list[float]]] = {
        s_n: {m: [] for m in ["roc_auc", "pr_auc", "brier", "ece_10q"]}
        for s_n in ["zero_shot_source", "mumu_retrain_ro_tl", "regularized_stacking_transfer"]
    }
    for sp_i, (ad_i, ho_i) in enumerate(sss_tw.split(X_tw, y_tw)):
        X_ad, y_ad = X_tw.iloc[ad_i], y_tw[ad_i]
        X_ho, y_ho = X_tw.iloc[ho_i], y_tw[ho_i]
        l_ad, l_ho = l_tw_zs_all[ad_i], l_tw_zs_all[ho_i]

        # 1. zero-shot
        p_zs = p_tw_zs_all[ho_i]
        # 2. mumu RO+TL retrain on target adapt split
        m_pipe = make_lgbm_imb_pipe("ro_tl", SEED + sp_i).fit(X_ad, y_ad)
        p_mm = m_pipe.predict_proba(X_ho)[:, 1]
        # 3. regularized stacking transfer anchored to source log-odds
        imp = SimpleImputer(strategy="median")
        scl = StandardScaler()
        X_ad_sc = scl.fit_transform(imp.fit_transform(X_ad))
        X_ho_sc = scl.transform(imp.transform(X_ho))
        st_lr = LogisticRegression(C=0.1, max_iter=1000, random_state=SEED).fit(np.column_stack([l_ad, X_ad_sc]), y_ad)
        p_st = st_lr.predict_proba(np.column_stack([l_ho, X_ho_sc]))[:, 1]

        for s_n, pr in [("zero_shot_source", p_zs), ("mumu_retrain_ro_tl", p_mm), ("regularized_stacking_transfer", p_st)]:
            tw_metrics[s_n]["roc_auc"].append(float(roc_auc_score(y_ho, pr)))
            tw_metrics[s_n]["pr_auc"].append(float(average_precision_score(y_ho, pr)))
            tw_metrics[s_n]["brier"].append(float(brier_score_loss(y_ho, pr)))
            tw_metrics[s_n]["ece_10q"].append(float(compute_ece(y_ho, pr, 10)))

    tw_50_rows = []
    for s_n in ["zero_shot_source", "mumu_retrain_ro_tl", "regularized_stacking_transfer"]:
        row = {"strategy": s_n, "n_splits": N_TAWAM_SPLITS}
        for m in ["roc_auc", "pr_auc", "brier", "ece_10q"]:
            vals = np.array(tw_metrics[s_n][m], dtype=float)
            lo, hi = ci_pct(vals)
            row[f"{m}_mean"] = round(float(np.mean(vals)), 4)
            row[f"{m}_sd"] = round(float(np.std(vals, ddof=1)), 4)
            row[f"{m}_ci_lo"] = round(lo, 4)
            row[f"{m}_ci_hi"] = round(hi, 4)
        tw_50_rows.append(row)
        print(
            f"  {s_n:30s} | AUC={row['roc_auc_mean']:.4f}±{row['roc_auc_sd']:.4f} [{row['roc_auc_ci_lo']:.4f}, {row['roc_auc_ci_hi']:.4f}] "
            f"| Brier={row['brier_mean']:.4f} | ECE={row['ece_10q_mean']:.4f}",
            flush=True,
        )
    pd.DataFrame(tw_50_rows).to_csv(RESULTS_DIR / "exp17_tawam_50splits_transfer.csv", index=False)

    # ------------------------------------------------------------------
    # PART A: Pre-Specified 5-Hypothesis Primary Family (Holm-Bonferroni)
    # ------------------------------------------------------------------
    print("\n=== Part A: Pre-Specified 5-Hypothesis Primary SAP Family ===", flush=True)
    # H1: ECE reduction (lgbm__raw_platt vs lgbm__ro_tl, NHANES_J -> NHANES_L)
    h1_ece = paired_strat_boot(y_l, canon["lgbm_j_only_platt"], canon["lgbm_j_only_ro_tl"], lambda yy, pp: compute_ece(yy, pp, 10), n_boot=N_BOOT_IND, seed=SEED)
    h1_nb = paired_strat_boot(y_l, canon["lgbm_j_only_platt"], canon["lgbm_j_only_ro_tl"], lambda yy, pp: net_benefit_single(yy, pp, BAYES_5), n_boot=N_BOOT_IND, seed=SEED)
    # H2: Multi-cycle scaling AUC gain (HIJ -> L vs J-only -> L, LightGBM)
    h2_auc = paired_strat_boot(y_l, canon["lgbm_hij_platt"], canon["lgbm_j_only_platt"], fast_auc, n_boot=N_BOOT_IND, seed=SEED)
    # H3: Survey-weighted post-stratified wAUC gain (Tier 1B vs Mod. Partial SCORED, PSU bootstrap)
    h3_obs = float(roc_auc_score(y_l, p_t1b_c, sample_weight=w_ps) - roc_auc_score(y_l, p_sc_c, sample_weight=w_ps))
    h3_lo, h3_hi = ci_pct(h3_wauc_diffs)
    h3_p = float(min(1.0, 2.0 * min(np.mean(h3_wauc_diffs <= 0.0), np.mean(h3_wauc_diffs >= 0.0))))
    h3_nb_obs = net_benefit_single(y_l, p_t1b_c, BAYES_5, weights=w_ps) - net_benefit_single(y_l, p_sc_c, BAYES_5, weights=w_ps)
    h3_nb_lo, h3_nb_hi = ci_pct(h3_wnb_diffs)
    # H4: Race-free age_class_gc_mcp vs class_mondrian_cp on 18-44 CKD coverage (exact finite-sample rank)
    m18 = (ab_l == "18-44") & (y_l == 1)
    c_age18 = canon_conf["age_in1"][m18].astype(float)
    c_mnd18 = canon_conf["mond_in1"][m18].astype(float)
    h4_obs = float(np.mean(c_age18 - c_mnd18))
    rng_h4 = np.random.default_rng(SEED)
    h4_diffs = np.array([float(np.mean(c_age18[idx] - c_mnd18[idx])) for idx in [rng_h4.integers(0, len(c_age18), len(c_age18)) for _ in range(N_BOOT_IND)]])
    h4_lo, h4_hi = ci_pct(h4_diffs)
    h4_p = float(min(1.0, 2.0 * min(np.mean(h4_diffs <= 0.0), np.mean(h4_diffs >= 0.0))))
    # H5: Cross-task transfer stacking vs RO+TL retrain across 50 UAE Tawam splits
    tw_d_auc = np.array(tw_metrics["regularized_stacking_transfer"]["roc_auc"]) - np.array(tw_metrics["mumu_retrain_ro_tl"]["roc_auc"])
    tw_d_br = np.array(tw_metrics["regularized_stacking_transfer"]["brier"]) - np.array(tw_metrics["mumu_retrain_ro_tl"]["brier"])
    _, h5_p = wilcoxon(tw_d_auc)
    h5_lo, h5_hi = ci_pct(tw_d_auc)

    sap_rows = [
        {
            "hypothesis": "H1_Calibration_vs_ROTL",
            "comparison": "lgbm_j_platt minus lgbm_j_ro_tl",
            "primary_metric": "delta_ece_10q",
            "estimate": h1_ece["obs_diff"],
            "ci_lo": h1_ece["ci_lo"],
            "ci_hi": h1_ece["ci_hi"],
            "p_raw": h1_ece["p_value"],
            "secondary_summary": f"delta_NB@0.167={h1_nb['obs_diff']:+.4f} [{h1_nb['ci_lo']:+.4f}, {h1_nb['ci_hi']:+.4f}]",
        },
        {
            "hypothesis": "H2_MultiCycle_Scaling",
            "comparison": "lgbm_hij_platt minus lgbm_j_platt",
            "primary_metric": "delta_roc_auc",
            "estimate": h2_auc["obs_diff"],
            "ci_lo": h2_auc["ci_lo"],
            "ci_hi": h2_auc["ci_hi"],
            "p_raw": h2_auc["p_value"],
            "secondary_summary": "NHANES 2013-18 (15,745) vs 2017-18 (5,016) -> blind 2021-23",
        },
        {
            "hypothesis": "H3_SurveyWeighted_vs_SCORED",
            "comparison": "Tier_1B_LGBM minus Mod_Partial_SCORED_2007",
            "primary_metric": "delta_poststrat_wAUC",
            "estimate": round(h3_obs, 4),
            "ci_lo": round(h3_lo, 4),
            "ci_hi": round(h3_hi, 4),
            "p_raw": round(h3_p, 5),
            "secondary_summary": f"delta_wNB@0.167={h3_nb_obs:+.4f} [{h3_nb_lo:+.4f}, {h3_nb_hi:+.4f}] (PSU boot B={N_BOOT_PSU})",
        },
        {
            "hypothesis": "H4_RaceFree_Conformal_18_44",
            "comparison": "age_class_gc_mcp minus class_mondrian_cp (exact rank)",
            "primary_metric": "delta_ckd_cov_18_44",
            "estimate": round(h4_obs, 4),
            "ci_lo": round(h4_lo, 4),
            "ci_hi": round(h4_hi, 4),
            "p_raw": round(h4_p, 5),
            "secondary_summary": f"n_pos_18_44={int(m18.sum())}, race_at_inference=False",
        },
        {
            "hypothesis": "H5_CrossTask_Tawam_Transfer",
            "comparison": "stacking_transfer minus mumu_retrain_ro_tl (50 splits)",
            "primary_metric": "mean_delta_roc_auc",
            "estimate": round(float(np.mean(tw_d_auc)), 4),
            "ci_lo": round(h5_lo, 4),
            "ci_hi": round(h5_hi, 4),
            "p_raw": round(float(h5_p), 6),
            "secondary_summary": f"mean_delta_brier={float(np.mean(tw_d_br)):+.4f} (US prev -> UAE 9-yr incident)",
        },
    ]
    p_holmed = holm_bonferroni([r["p_raw"] for r in sap_rows])
    for r, ph in zip(sap_rows, p_holmed):
        r["p_holm"] = ph
        print(
            f"  {r['hypothesis']:28s} | {r['primary_metric']:22s} = {r['estimate']:+.4f} "
            f"[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] | p_holm={r['p_holm']:.5f}",
            flush=True,
        )
    pd.DataFrame(sap_rows).to_csv(RESULTS_DIR / "exp17_primary_hypotheses_sap.csv", index=False)

    # Save strict RFC 8259 JSON
    out_json = {
        "seed": SEED,
        "seeds_10": SEEDS_10,
        "n_boot_ind": N_BOOT_IND,
        "n_boot_psu": N_BOOT_PSU,
        "n_tawam_splits": N_TAWAM_SPLITS,
        "post_stratification_meta": ps_meta,
        "primary_hypotheses_sap": sap_rows,
        "multiseed_stability": ms_rows,
        "conformal_exact_vs_conservative": conf_cmp_rows,
        "deployable_default_comparison": dep_rows,
        "survey_psu_bootstrap": psu_rows,
        "tawam_50splits_transfer": tw_50_rows,
    }
    (RESULTS_DIR / "exp17_core5_publication_rigor.json").write_text(
        json.dumps(out_json, indent=2, allow_nan=False), encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # PART G: Programmatic Canonical Markdown Tables (Zero Manual Copying)
    # ------------------------------------------------------------------
    md_lines = [
        "# Core-5 Paper Statistical Analysis Plan & Canonical Result Tables",
        "",
        "> **Auto-generated directly from** `results/exp17_core5_publication_rigor.json` by `src/exp17_core5_publication_rigor.py` (**zero manual transcription**). Every row is verified by `tests/test_milestone8.py`. This is a verified results registry — **not** a manuscript draft.",
        "",
        "## 1. Pre-Specified 5-Hypothesis Primary Family (Holm-Bonferroni Adjusted)",
        "",
        "| Hypothesis | Comparison | Primary Metric | Estimate | 95% CI | `p_raw` | `p_holm` | Secondary Note |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for r in sap_rows:
        md_lines.append(
            f"| `{r['hypothesis']}` | {r['comparison']} | `{r['primary_metric']}` | `{r['estimate']:+.4f}` | "
            f"`[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]` | `{r['p_raw']:.5f}` | **`{r['p_holm']:.5f}`** | {r['secondary_summary']} |"
        )

    md_lines += [
        "",
        "## 2. Exact Finite-Sample vs Legacy Conservative Conformal Rank (10 Splits, 90% Nominal)",
        "",
        "| Method | Rank Rule | CKD Cov (Mean ± SD) | `18–44` Cov | `45–64` Cov | `65+` Cov | Worst Race | Avg Size | `{0}` Skip | `{0,1}` Refer |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in conf_cmp_rows:
        md_lines.append(
            f"| `{r['method']}` | `{r['rank_rule']}` | {r['class1_ckd_coverage_mean']:.4f} ± {r['class1_ckd_coverage_sd']:.4f} | "
            f"{r['cov_18_44_mean']:.4f} | {r['cov_45_64_mean']:.4f} | {r['cov_65_plus_mean']:.4f} | "
            f"{r['worst_race_ckd_cov_mean']:.4f} | {r['avg_set_size_mean']:.4f} | {r['pct_conf_neg_0_mean']:.1f}% | {r['pct_refer_01_mean']:.1f}% |"
        )

    md_lines += [
        "",
        "## 3. Race-Free Deployable Default vs Race-Aware Variants (1,000 Stratified Bootstrap CIs)",
        "",
        "| Variant | Race at Inf.? | ROC-AUC [95% CI] | ECE [95% CI] | Max Race `\\|CITL\\|` | NH Black CITL | Worst Age Cov | Worst Race Cov | Avg Size | `{0,1}` Refer |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in dep_rows:
        md_lines.append(
            f"| `{r['variant']}` | `{'Yes' if r['race_at_inference'] else 'No (Default)'}` | "
            f"{r['roc_auc']:.4f} [{r['roc_auc_ci_lo']:.4f}, {r['roc_auc_ci_hi']:.4f}] | "
            f"{r['ece_10q']:.4f} [{r['ece_10q_ci_lo']:.4f}, {r['ece_10q_ci_hi']:.4f}] | "
            f"{r['max_race_abs_citl']:.4f} | {r['nh_black_citl']:+.4f} | "
            f"{r['worst_age_ckd_cov']:.3f} | {r['worst_race_ckd_cov']:.3f} | {r['avg_set_size']:.3f} | {r['pct_refer_01']:.1f}% |"
        )

    md_lines += [
        "",
        f"## 4. CDC Complex-Survey PSU-Stratified Bootstrap (500 Reps; Raw `{ps_meta['raw_complete_case_millions']:.2f}M` vs Post-Stratified `{ps_meta['post_stratified_millions']:.2f}M`)",
        "",
        f"Post-stratification scheme: `{ps_meta['scheme']}` ({ps_meta['n_cells']} cells, `DEMO_L` adult target = `{ps_meta['demo_l_target_millions']:.2f}M`, `n = {ps_meta['demo_l_adults_n']}`).",
        "",
        "| Weight Basis | Model | wROC-AUC [95% CI] | wPR-AUC [95% CI] | wECE [95% CI] | Undiag. Detected (Millions) [95% CI] |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in psu_rows:
        if r["weighted_roc_auc"] is None:
            md_lines.append(
                f"| `{r['weight_basis']}` | `{r['model']}` | — | — | — | "
                f"{r['us_undiag_detected_millions']:.2f}M [{r['us_undiag_detected_millions_ci_lo']:.2f}, {r['us_undiag_detected_millions_ci_hi']:.2f}] |"
            )
        else:
            md_lines.append(
                f"| `{r['weight_basis']}` | `{r['model']}` | "
                f"{r['weighted_roc_auc']:.4f} [{r['weighted_roc_auc_ci_lo']:.4f}, {r['weighted_roc_auc_ci_hi']:.4f}] | "
                f"{r['weighted_pr_auc']:.4f} [{r['weighted_pr_auc_ci_lo']:.4f}, {r['weighted_pr_auc_ci_hi']:.4f}] | "
                f"{r['weighted_ece']:.4f} [{r['weighted_ece_ci_lo']:.4f}, {r['weighted_ece_ci_hi']:.4f}] | "
                f"{r['us_undiag_detected_millions']:.2f}M [{r['us_undiag_detected_millions_ci_lo']:.2f}, {r['us_undiag_detected_millions_ci_hi']:.2f}] |"
            )

    md_lines += [
        "",
        f"## 5. {N_TAWAM_SPLITS}-Split Cross-Task Transfer (`US Prevalent` → `UAE Tawam 9-Yr Incident`, LightGBM)",
        "",
        "> Caveat: NHANES source label is prevalent CKD Stage 3–5 whereas Tawam target is 9-year incident CKD Stage 3–5 (`event_ckd35`).",
        "",
        "| Strategy | ROC-AUC (Mean ± SD) [95% CI] | PR-AUC (Mean ± SD) | Brier (Mean ± SD) | ECE (Mean ± SD) |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in tw_50_rows:
        md_lines.append(
            f"| `{r['strategy']}` | {r['roc_auc_mean']:.4f} ± {r['roc_auc_sd']:.4f} [{r['roc_auc_ci_lo']:.4f}, {r['roc_auc_ci_hi']:.4f}] | "
            f"{r['pr_auc_mean']:.4f} ± {r['pr_auc_sd']:.4f} | {r['brier_mean']:.4f} ± {r['brier_sd']:.4f} | {r['ece_10q_mean']:.4f} ± {r['ece_10q_sd']:.4f} |"
        )

    md_lines += [
        "",
        "## 6. 10-Seed Stability Summary (`seeds 42..51`)",
        "",
        "| Core / Model | Metric | Seeds | Mean ± SD | [Min, Max] |",
        "|---|---|---:|---:|---:|",
    ]
    for r in ms_rows:
        md_lines.append(
            f"| `{r['experiment_model']}` | `{r['metric']}` | {r['n_seeds']} | {r['mean']:.4f} ± {r['sd']:.4f} | [{r['min']:.4f}, {r['max']:.4f}] |"
        )

    md_lines += [
        "",
        "![Milestone 8 Core-5 Publication Rigor Summary](../figures/fig21_core5_publication_rigor.png)",
    ]
    (DOCS_DIR / "CORE_5_PAPER_SAP_AND_TABLES.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\nSaved all Experiment 17 outputs and docs/CORE_5_PAPER_SAP_AND_TABLES.md cleanly!", flush=True)


if __name__ == "__main__":
    main()
