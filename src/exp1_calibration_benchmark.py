"""Experiment 1: Leak-free calibration, cost-sensitive thresholding & DCA benchmark.

Development cohort: NHANES 2017-2018 (n=5,016, KDIGO CKD)
Blind temporal test: NHANES 2021-2023 (n=5,516, KDIGO CKD, 0 SEQN overlap)
Features: Strictly TIER1_COMMON_FEATURES (10 non-renal variables, zero circularity)
Models: LogisticRegression, XGBoost, LightGBM, MLP
Treatments: raw, smote, ro_tl, raw_platt, raw_isotonic, smote_platt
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
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from harmonize import TIER1_COMMON_FEATURES  # noqa: E402
from metrics_utils import (  # noqa: E402
    bootstrap_ci,
    decision_curve_net_benefit,
    evaluate_at_threshold,
    holm_bonferroni,
    paired_bootstrap_test,
    select_oof_thresholds,
)

warnings.filterwarnings("ignore")

PROC_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42


def make_base_clf(model_name: str):
    if model_name == "logreg":
        return LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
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
    if model_name == "mlp":
        return MLPClassifier(
            hidden_layer_sizes=(64, 32),
            alpha=1e-2,
            learning_rate_init=1e-3,
            max_iter=300,
            early_stopping=True,
            n_iter_no_change=15,
            random_state=SEED,
        )
    raise ValueError(f"Unknown model: {model_name}")


def make_treatment_estimator(model_name: str, treatment: str):
    clf = make_base_clf(model_name)
    base_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", clf),
    ])
    smote_pipe = ImbPipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("smote", SMOTE(random_state=SEED)),
        ("clf", make_base_clf(model_name)),
    ])
    ro_tl_pipe = ImbPipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("ro", RandomOverSampler(random_state=SEED)),
        ("tl", TomekLinks(sampling_strategy="all")),
        ("clf", make_base_clf(model_name)),
    ])
    cv_inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    if treatment == "raw":
        return base_pipe
    if treatment == "smote":
        return smote_pipe
    if treatment == "ro_tl":
        return ro_tl_pipe
    if treatment == "raw_platt":
        return CalibratedClassifierCV(estimator=base_pipe, method="sigmoid", cv=cv_inner)
    if treatment == "raw_isotonic":
        return CalibratedClassifierCV(estimator=base_pipe, method="isotonic", cv=cv_inner)
    if treatment == "smote_platt":
        return CalibratedClassifierCV(estimator=smote_pipe, method="sigmoid", cv=cv_inner)
    raise ValueError(f"Unknown treatment: {treatment}")


def main() -> None:
    nh_j = pd.read_csv(PROC_DIR / "nhanes_2017_2018.csv")
    nh_l = pd.read_csv(PROC_DIR / "nhanes_2021_2023.csv")

    X_tr = nh_j[TIER1_COMMON_FEATURES]
    y_tr = nh_j["ckd_kdigo"].values
    X_te = nh_l[TIER1_COMMON_FEATURES]
    y_te = nh_l["ckd_kdigo"].values

    models = ["logreg", "xgb", "lgbm", "mlp"]
    treatments = ["raw", "smote", "ro_tl", "raw_platt", "raw_isotonic", "smote_platt"]
    cv_outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    dca_thresholds = np.round(np.arange(0.05, 0.501, 0.025), 4)

    all_results: dict = {
        "seed": SEED,
        "features": TIER1_COMMON_FEATURES,
        "train_n": int(len(y_tr)),
        "train_pos": int(y_tr.sum()),
        "test_n": int(len(y_te)),
        "test_pos": int(y_te.sum()),
        "models": {},
        "best_raw_platt_model": None,
        "paired_tests_vs_best_raw_platt": [],
    }
    summary_rows = []
    threshold_rows = []
    dca_rows = []
    pred_df = pd.DataFrame({
        "patient_id": nh_l["patient_id"].values,
        "y_true_ckd_kdigo": y_te,
        "sex_female": nh_l["sex_female"].values,
        "age": nh_l["age"].values,
        "diabetes_hx": nh_l["diabetes_hx"].values,
        "race_eth_code": nh_l["race_eth_code"].values,
    })

    print("=== Experiment 1: NHANES 2017-18 -> 2021-23 (Tier-1 Common 10) ===", flush=True)
    test_probs: dict[str, np.ndarray] = {}
    for m_name in models:
        for tr_name in treatments:
            key = f"{m_name}__{tr_name}"
            est_oof = make_treatment_estimator(m_name, tr_name)
            oof_prob = cross_val_predict(
                est_oof, X_tr, y_tr, cv=cv_outer, method="predict_proba", n_jobs=1
            )[:, 1]
            frozen_thrs = select_oof_thresholds(y_tr, oof_prob)

            # Fit final model on full NHANES 2017-18 and predict blind NHANES 2021-23
            est_final = make_treatment_estimator(m_name, tr_name)
            est_final.fit(X_tr, y_tr)
            te_prob = est_final.predict_proba(X_te)[:, 1]
            test_probs[key] = te_prob
            pred_df[key] = np.round(te_prob, 6)

            oof_m = evaluate_at_threshold(y_tr, oof_prob, threshold=0.50)
            te_default = evaluate_at_threshold(y_te, te_prob, threshold=frozen_thrs["default_0.50"])
            te_youden = evaluate_at_threshold(y_te, te_prob, threshold=frozen_thrs["youden_j"])
            te_bayes5 = evaluate_at_threshold(y_te, te_prob, threshold=frozen_thrs["bayes_5to1"])
            ci_bayes5 = bootstrap_ci(y_te, te_prob, frozen_thrs["bayes_5to1"], n_boot=1000, seed=SEED)

            policy_evals = {}
            for p_name, p_thr in frozen_thrs.items():
                pm = evaluate_at_threshold(y_te, te_prob, threshold=p_thr)
                policy_evals[p_name] = pm
                threshold_rows.append({"key": key, "model": m_name, "treatment": tr_name, "policy": p_name, **pm})

            all_results["models"][key] = {
                "model": m_name,
                "treatment": tr_name,
                "frozen_oof_thresholds": frozen_thrs,
                "oof_at_0.50": oof_m,
                "test_at_0.50": te_default,
                "test_at_youden_j": te_youden,
                "test_at_bayes_5to1": te_bayes5,
                "test_ci_95_at_bayes_5to1": ci_bayes5,
                "test_policies": policy_evals,
            }
            summary_rows.append({
                "key": key,
                "model": m_name,
                "treatment": tr_name,
                "roc_auc": te_default["roc_auc"],
                "roc_auc_ci_lo": ci_bayes5["roc_auc"][0],
                "roc_auc_ci_hi": ci_bayes5["roc_auc"][1],
                "pr_auc": te_default["pr_auc"],
                "brier": te_default["brier"],
                "bss": te_default["brier_skill_score"],
                "ece_10q": te_default["ece_10q"],
                "cal_slope": te_default["cal_slope"],
                "cal_intercept": te_default["cal_intercept"],
                "sen_050": te_default["sensitivity"],
                "spe_050": te_default["specificity"],
                "bacc_050": te_default["balanced_accuracy"],
                "sen_bayes5": te_bayes5["sensitivity"],
                "spe_bayes5": te_bayes5["specificity"],
                "bacc_bayes5": te_bayes5["balanced_accuracy"],
                "mcc_bayes5": te_bayes5["mcc"],
                "youden_thr": frozen_thrs["youden_j"],
                "sen_youden": te_youden["sensitivity"],
                "spe_youden": te_youden["specificity"],
                "bacc_youden": te_youden["balanced_accuracy"],
            })

            print(
                f"  {key:22s} | AUC={te_default['roc_auc']:.4f} | PR={te_default['pr_auc']:.4f} "
                f"| Brier={te_default['brier']:.4f} | ECE={te_default['ece_10q']:.4f} "
                f"| Slope={te_default['cal_slope']:.3f} | BAcc@B5={te_bayes5['balanced_accuracy']:.4f} "
                f"(Sen={te_bayes5['sensitivity']:.3f}, Spe={te_bayes5['specificity']:.3f})",
                flush=True,
            )

            # DCA curves for raw, smote, ro_tl, raw_platt, raw_isotonic, smote_platt
            for row in decision_curve_net_benefit(y_te, te_prob, dca_thresholds):
                dca_rows.append({"key": key, "model": m_name, "treatment": tr_name, **row})

    # Select best raw_platt model by highest ROC-AUC on OOF (strictly leak-free!)
    best_key = max(
        [f"{m}__raw_platt" for m in models],
        key=lambda k: all_results["models"][k]["oof_at_0.50"]["roc_auc"],
    )
    best_model = best_key.split("__")[0]
    all_results["best_raw_platt_model"] = best_key
    print(f"\nBest raw_platt selected by OOF ROC-AUC: {best_key}", flush=True)

    # Paired bootstrap tests (Holm-corrected) comparing best_raw_platt vs smote, ro_tl, smote_platt
    raw_tests = []
    comparisons = [
        f"{best_model}__raw",
        f"{best_model}__smote",
        f"{best_model}__ro_tl",
        f"{best_model}__smote_platt",
        f"{best_model}__raw_isotonic",
    ]
    metric_fns = [
        ("roc_auc", roc_auc_score),
        ("pr_auc", average_precision_score),
        ("brier", brier_score_loss),
    ]
    for comp in comparisons:
        for met_name, fn in metric_fns:
            res = paired_bootstrap_test(y_te, test_probs[best_key], test_probs[comp], fn, n_boot=1000, seed=SEED)
            raw_tests.append({"model_a": best_key, "model_b": comp, "metric": met_name, **res})

    adj_ps = holm_bonferroni([t["p_value"] for t in raw_tests])
    for t, ap in zip(raw_tests, adj_ps):
        t["p_holm"] = ap
        t["significant_0.05"] = bool(ap < 0.05)
    all_results["paired_tests_vs_best_raw_platt"] = raw_tests

    # Save outputs
    (RESULTS_DIR / "exp1_temporal_benchmark.json").write_text(
        json.dumps(all_results, indent=2), encoding="utf-8"
    )
    pd.DataFrame(summary_rows).to_csv(RESULTS_DIR / "exp1_temporal_summary.csv", index=False)
    pd.DataFrame(threshold_rows).to_csv(RESULTS_DIR / "exp1_threshold_policies.csv", index=False)
    pd.DataFrame(dca_rows).to_csv(RESULTS_DIR / "exp1_dca_curves.csv", index=False)
    pred_df.to_csv(RESULTS_DIR / "exp1_nhanes_l_predictions.csv", index=False)
    print("Saved all Experiment 1 results cleanly!", flush=True)


if __name__ == "__main__":
    main()
