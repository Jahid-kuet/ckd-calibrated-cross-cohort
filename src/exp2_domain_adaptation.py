"""Experiment 2: Real cross-cohort domain adaptation (US NHANES 2017-18 -> UAE Tawam).

Endpoint alignment:
  - Source (NHANES 2017-18, n=5,016): ckd_stage35 (eGFR < 60, prev=8.19%)
  - Target (UAE Tawam, n=491): event_ckd35 (incident CKD Stage 3-5, prev=11.41%)
  - Features: Strictly TIER1_COMMON_FEATURES (10 non-renal variables)

20 repeated stratified 20% adaptation (n~98) / 80% blind holdout (n~393) splits on UAE Tawam.
Strategies compared on exact same 20 blind holdouts:
  1. zero_shot_source              (0 target labels; preserves source model)
  2. mumu_retrain_ro_tl            (discards source model; retrains RO+TL on 20% target)
  3. prior_shift_odds              (Bayes log-odds prior correction using target adapt prev)
  4. intercept_recal               (1 scalar intercept shift on logit(p_source))
  5. platt_recal                   (2-param slope+intercept logistic recalibration on logit(p_source))
  6. coral_plus_platt              (CORAL covariance alignment + source model + Platt recal)
  7. regularized_stacking_transfer (L2 LogisticRegression on [logit(p_source), X_scaled])
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import TomekLinks
from lightgbm import LGBMClassifier
from scipy.linalg import fractional_matrix_power
from scipy.stats import wilcoxon
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from harmonize import TIER1_COMMON_FEATURES  # noqa: E402
from metrics_utils import clip_logit, evaluate_at_threshold, holm_bonferroni, sigmoid  # noqa: E402

warnings.filterwarnings("ignore")

PROC_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42
N_SPLITS = 20
ADAPT_FRAC = 0.20


def make_source_clf(model_name: str):
    if model_name == "logreg":
        return LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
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


def fit_intercept_only(logits: np.ndarray, y: np.ndarray) -> float:
    """Exact Newton-Raphson MLE for 1-parameter intercept shift alpha with slope=1."""
    alpha = 0.0
    for _ in range(25):
        p = sigmoid(logits + alpha)
        g = float(np.sum(p - y))
        h = float(np.sum(p * (1.0 - p))) + 1e-8
        step = g / h
        alpha -= step
        if abs(step) < 1e-6:
            break
    return float(np.clip(alpha, -10.0, 10.0))


def coral_align_matrix(X_src: np.ndarray, X_tgt_fit: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute CORAL affine map aligning X_tgt (zero-centered) covariance to X_src covariance."""
    mu_s = X_src.mean(axis=0, keepdims=True)
    mu_t = X_tgt_fit.mean(axis=0, keepdims=True)
    d = X_src.shape[1]
    reg = 1e-2 * np.eye(d)
    C_s = np.cov(X_src - mu_s, rowvar=False) + reg
    C_t = np.cov(X_tgt_fit - mu_t, rowvar=False) + reg
    C_t_inv_sqrt = np.real(fractional_matrix_power(C_t, -0.5))
    C_s_sqrt = np.real(fractional_matrix_power(C_s, 0.5))
    A = C_t_inv_sqrt @ C_s_sqrt
    return mu_s, mu_t, A


def main() -> None:
    nh_j = pd.read_csv(PROC_DIR / "nhanes_2017_2018.csv")
    tawam = pd.read_csv(PROC_DIR / "tawam_uae.csv")

    X_src_df = nh_j[TIER1_COMMON_FEATURES]
    y_src = nh_j["ckd_stage35"].values
    pi_src = float(y_src.mean())

    X_tgt_df = tawam[TIER1_COMMON_FEATURES]
    y_tgt = tawam["event_ckd35"].values

    print(
        f"=== Experiment 2: NHANES_J (n={len(y_src)}, stage35={pi_src*100:.2f}%) "
        f"-> UAE Tawam (n={len(y_tgt)}, event_ckd35={y_tgt.mean()*100:.2f}%) | {N_SPLITS} splits ===",
        flush=True,
    )

    strategies = [
        "zero_shot_source",
        "mumu_retrain_ro_tl",
        "prior_shift_odds",
        "intercept_recal",
        "platt_recal",
        "coral_plus_platt",
        "regularized_stacking_transfer",
    ]
    metrics_to_track = ["roc_auc", "pr_auc", "brier", "ece_10q", "balanced_accuracy", "sensitivity", "specificity", "cal_in_large"]

    full_results: dict = {
        "seed": SEED,
        "n_splits": N_SPLITS,
        "adapt_frac": ADAPT_FRAC,
        "source_n": int(len(y_src)),
        "source_prevalence": round(pi_src, 4),
        "target_n": int(len(y_tgt)),
        "target_prevalence": round(float(y_tgt.mean()), 4),
        "models": {},
        "wilcoxon_tests": [],
    }
    summary_rows = []

    for model_name in ["logreg", "lgbm"]:
        # Fit calibrated source model ONCE on NHANES 2017-18 (ckd_stage35)
        src_prep = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        X_src_sc = src_prep.fit_transform(X_src_df)
        inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        src_raw_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", make_source_clf(model_name)),
        ])
        src_cal = CalibratedClassifierCV(estimator=src_raw_pipe, method="sigmoid", cv=inner_cv)
        src_cal.fit(X_src_df, y_src)

        # Also fit a pure model on already-scaled X_src_sc for CORAL transformed inputs
        src_clf_sc = CalibratedClassifierCV(estimator=make_source_clf(model_name), method="sigmoid", cv=inner_cv)
        src_clf_sc.fit(X_src_sc, y_src)

        # Precompute zero-shot predictions on Tawam (note: source model never saw Tawam!)
        p_tgt_zs_all = src_cal.predict_proba(X_tgt_df)[:, 1]
        logit_zs_all = clip_logit(p_tgt_zs_all)

        sss = StratifiedShuffleSplit(n_splits=N_SPLITS, train_size=ADAPT_FRAC, random_state=SEED)
        per_strat: dict[str, list[dict]] = {s: [] for s in strategies}

        for split_i, (ad_idx, ho_idx) in enumerate(sss.split(X_tgt_df, y_tgt)):
            X_ad_df, y_ad = X_tgt_df.iloc[ad_idx], y_tgt[ad_idx]
            X_ho_df, y_ho = X_tgt_df.iloc[ho_idx], y_tgt[ho_idx]
            l_ad = logit_zs_all[ad_idx]
            l_ho = logit_zs_all[ho_idx]

            # 1. Zero-shot source
            p_zs = p_tgt_zs_all[ho_idx]
            per_strat["zero_shot_source"].append(evaluate_at_threshold(y_ho, p_zs, threshold=1.0 / 6.0))

            # 2. Mumu-style retrain (throw away source, train fresh RO+TL on 20% target)
            mumu_pipe = ImbPipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("ro", RandomOverSampler(random_state=SEED + split_i)),
                ("tl", TomekLinks(sampling_strategy="all")),
                ("clf", make_source_clf(model_name)),
            ])
            mumu_pipe.fit(X_ad_df, y_ad)
            p_mumu = mumu_pipe.predict_proba(X_ho_df)[:, 1]
            per_strat["mumu_retrain_ro_tl"].append(evaluate_at_threshold(y_ho, p_mumu, threshold=1.0 / 6.0))

            # 3. Bayes prior-shift log-odds correction
            pi_ad = float(np.clip(y_ad.mean(), 1e-4, 1.0 - 1e-4))
            delta = np.log((pi_ad / (1.0 - pi_ad)) / (pi_src / (1.0 - pi_src)))
            p_prior = sigmoid(l_ho + delta)
            per_strat["prior_shift_odds"].append(evaluate_at_threshold(y_ho, p_prior, threshold=1.0 / 6.0))

            # 4. 1-parameter Intercept Recalibration (slope = 1)
            alpha = fit_intercept_only(l_ad, y_ad)
            p_int = sigmoid(l_ho + alpha)
            per_strat["intercept_recal"].append(evaluate_at_threshold(y_ho, p_int, threshold=1.0 / 6.0))

            # 5. 2-parameter Platt Recalibration (slope + intercept)
            platt = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
            platt.fit(l_ad.reshape(-1, 1), y_ad)
            p_platt = platt.predict_proba(l_ho.reshape(-1, 1))[:, 1]
            per_strat["platt_recal"].append(evaluate_at_threshold(y_ho, p_platt, threshold=1.0 / 6.0))

            # 6. CORAL feature alignment (fitted ONLY on X_ad_df!) + source model + Platt
            tgt_imp = SimpleImputer(strategy="median")
            tgt_scl = StandardScaler()
            X_ad_sc = tgt_scl.fit_transform(tgt_imp.fit_transform(X_ad_df))
            X_ho_sc = tgt_scl.transform(tgt_imp.transform(X_ho_df))
            mu_s, mu_t, A = coral_align_matrix(X_src_sc, X_ad_sc)
            X_ad_coral = (X_ad_sc - mu_t) @ A + mu_s
            X_ho_coral = (X_ho_sc - mu_t) @ A + mu_s
            l_ad_coral = clip_logit(src_clf_sc.predict_proba(X_ad_coral)[:, 1])
            l_ho_coral = clip_logit(src_clf_sc.predict_proba(X_ho_coral)[:, 1])
            platt_c = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
            platt_c.fit(l_ad_coral.reshape(-1, 1), y_ad)
            p_coral = platt_c.predict_proba(l_ho_coral.reshape(-1, 1))[:, 1]
            per_strat["coral_plus_platt"].append(evaluate_at_threshold(y_ho, p_coral, threshold=1.0 / 6.0))

            # 7. Regularized stacking transfer anchored to source log-odds
            Z_ad = np.column_stack([l_ad, X_ad_sc])
            Z_ho = np.column_stack([l_ho, X_ho_sc])
            stack_lr = LogisticRegression(C=0.1, max_iter=1000, random_state=SEED)
            stack_lr.fit(Z_ad, y_ad)
            p_stack = stack_lr.predict_proba(Z_ho)[:, 1]
            per_strat["regularized_stacking_transfer"].append(evaluate_at_threshold(y_ho, p_stack, threshold=1.0 / 6.0))

        # Aggregate mean & std across 20 splits
        model_agg = {}
        print(f"\n--- Source Model: {model_name} (mean ± std across {N_SPLITS} splits, thr=Bayes 5:1 = 0.1667) ---", flush=True)
        for s in strategies:
            recs = per_strat[s]
            agg = {}
            for met in metrics_to_track:
                vals = np.array([r[met] for r in recs], dtype=float)
                agg[met] = {
                    "mean": round(float(np.nanmean(vals)), 4),
                    "std": round(float(np.nanstd(vals, ddof=1)), 4),
                }
            model_agg[s] = {"summary": agg, "splits": recs}
            summary_rows.append({
                "model": model_name,
                "strategy": s,
                **{f"{m}_mean": agg[m]["mean"] for m in metrics_to_track},
                **{f"{m}_std": agg[m]["std"] for m in metrics_to_track},
            })
            print(
                f"  {s:30s} | AUC={agg['roc_auc']['mean']:.4f}±{agg['roc_auc']['std']:.3f} "
                f"| PR={agg['pr_auc']['mean']:.4f}±{agg['pr_auc']['std']:.3f} "
                f"| Brier={agg['brier']['mean']:.4f}±{agg['brier']['std']:.3f} "
                f"| ECE={agg['ece_10q']['mean']:.4f}±{agg['ece_10q']['std']:.3f} "
                f"| BAcc={agg['balanced_accuracy']['mean']:.3f}",
                flush=True,
            )
        full_results["models"][model_name] = model_agg

        # Paired Wilcoxon signed-rank tests (Holm-corrected)
        tests_m = []
        for s_new in ["intercept_recal", "platt_recal", "coral_plus_platt", "regularized_stacking_transfer"]:
            for s_ref in ["zero_shot_source", "mumu_retrain_ro_tl"]:
                for met in ["roc_auc", "brier", "ece_10q"]:
                    a = np.array([r[met] for r in per_strat[s_new]], dtype=float)
                    b = np.array([r[met] for r in per_strat[s_ref]], dtype=float)
                    diff = a - b
                    if np.allclose(diff, 0.0):
                        stat, pval = 0.0, 1.0
                    else:
                        stat, pval = wilcoxon(a, b)
                    tests_m.append({
                        "model": model_name,
                        "strategy_a": s_new,
                        "strategy_b": s_ref,
                        "metric": met,
                        "mean_diff": round(float(diff.mean()), 5),
                        "wilcoxon_stat": round(float(stat), 2),
                        "p_value": round(float(pval), 5),
                    })
        adj_ps = holm_bonferroni([t["p_value"] for t in tests_m])
        for t, ap in zip(tests_m, adj_ps):
            t["p_holm"] = ap
            t["significant_0.05"] = bool(ap < 0.05)
        full_results["wilcoxon_tests"].extend(tests_m)

    (RESULTS_DIR / "exp2_domain_adaptation.json").write_text(
        json.dumps(full_results, indent=2), encoding="utf-8"
    )
    pd.DataFrame(summary_rows).to_csv(RESULTS_DIR / "exp2_domain_adaptation_summary.csv", index=False)
    print("\nSaved all Experiment 2 results cleanly!", flush=True)


if __name__ == "__main__":
    main()
