"""Empirically verify the 4 core CKD research gaps using real public cohorts.

Audits:
  1. Audit 1 — UCI-857 Discretization & Majority-Baseline Trap (Mumu et al. 2026)
  2. Audit 2 — Circular Label Leakage Proof (with vs without Serum Creatinine)
  3. Audit 3 — SMOTE / RO+TL Calibration Destruction Proof (Raw vs SMOTE vs RO+TL vs Class-Weighted)
     on BOTH NHANES 2017-18 -> 2021-23 (temporal external test) AND UAE Tawam Hospital (5-fold CV)
  4. Audit 4 — Cross-Cohort Feature Distribution Shift (KS statistic + PSI)

Zero artificial capping, zero synthetic noise injection, deterministic random_state=42.
Saves exact outputs to results/gap_audit_results.json and results/gap_audit_summary.csv.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.combine import SMOTETomek
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import TomekLinks
from scipy.stats import ks_2samp
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from harmonize import TIER1_COMMON_FEATURES, TIER1_NHANES_EXTRA  # noqa: E402

PROC_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error using quantile bins (consistent with Chouit et al. 2026)."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(y_prob, quantiles))
    if len(edges) <= 2:
        return float(abs(y_prob.mean() - y_true.mean()))
    bin_ids = np.digitize(y_prob, edges[1:-1], right=True)
    ece = 0.0
    n = len(y_true)
    for b in range(len(edges) - 1):
        mask = bin_ids == b
        if mask.sum() == 0:
            continue
        ece += (mask.sum() / n) * abs(y_prob[mask].mean() - y_true[mask].mean())
    return float(ece)


def evaluate_probs(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    y_pred = (y_prob >= threshold).astype(int)
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    base_brier = float(y_true.mean() * (1.0 - y_true.mean()))
    return {
        "n": int(len(y_true)),
        "pos": int(y_true.sum()),
        "neg": int((y_true == 0).sum()),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "sensitivity": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "specificity": round(float(specificity), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "mcc": round(float(matthews_corrcoef(y_true, y_pred)), 4),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 4),
        "brier_baseline": round(base_brier, 4),
        "ece_10q": round(compute_ece(y_true, y_prob, n_bins=10), 4),
        "mean_pred_prob": round(float(y_prob.mean()), 4),
        "true_prevalence": round(float(y_true.mean()), 4),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def make_xgb(scale_pos_weight: float = 1.0) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=2.0,
        eval_metric="logloss",
        scale_pos_weight=scale_pos_weight,
        random_state=SEED,
        n_jobs=1,
    )


def make_pipeline(model_name: str, strategy: str, pos_ratio: float):
    """Build strictly leak-free preprocessing + optional resampling + classifier pipeline."""
    steps = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
    if strategy == "smote":
        steps.append(("smote", SMOTE(random_state=SEED)))
    elif strategy == "ro_tl":
        steps.append(("ro", RandomOverSampler(random_state=SEED)))
        steps.append(("tl", TomekLinks(sampling_strategy="all")))

    if model_name == "logreg":
        cw = "balanced" if strategy == "class_weighted" else None
        clf = LogisticRegression(C=1.0, max_iter=1000, class_weight=cw, random_state=SEED)
    elif model_name == "xgb":
        spw = pos_ratio if strategy == "class_weighted" else 1.0
        clf = make_xgb(scale_pos_weight=spw)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    steps.append(("clf", clf))
    if strategy in ("smote", "ro_tl"):
        return ImbPipeline(steps)
    return Pipeline(steps)


def compute_psi(ref: np.ndarray, cur: np.ndarray, n_bins: int = 10) -> float:
    """Population Stability Index using reference quantile bins."""
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) <= 2:
        # Binary/discrete fallback
        vals = np.unique(np.concatenate([ref, cur]))
        eps = 1e-6
        psi = 0.0
        for v in vals:
            p = max((ref == v).mean(), eps)
            q = max((cur == v).mean(), eps)
            psi += (q - p) * np.log(q / p)
        return float(psi)
    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    eps = 1e-6
    p = np.clip(ref_counts / len(ref), eps, None)
    q = np.clip(cur_counts / len(cur), eps, None)
    return float(np.sum((q - p) * np.log(q / p)))


def main() -> None:
    cohort_summary = json.loads((RESULTS_DIR / "cohort_summary.json").read_text(encoding="utf-8"))
    nh_j = pd.read_csv(PROC_DIR / "nhanes_2017_2018.csv")
    nh_l = pd.read_csv(PROC_DIR / "nhanes_2021_2023.csv")
    tawam = pd.read_csv(PROC_DIR / "tawam_uae.csv")

    results: dict = {
        "seed": SEED,
        "audit_1_uci857_and_majority_trap": {},
        "audit_2_circular_leakage": {},
        "audit_3_calibration_destruction": {
            "nhanes_temporal_j_to_l": {},
            "tawam_5fold_cv": {},
        },
        "audit_4_distribution_shift": {
            "nhanes_j_vs_nhanes_l": {},
            "nhanes_j_vs_tawam": {},
        },
    }
    summary_rows = []

    # ------------------------------------------------------------------
    # Audit 1: UCI-857 discretization & Mumu et al. (2026) majority trap
    # ------------------------------------------------------------------
    uci_a = cohort_summary["uci857_audit"]
    # Exact numbers reported in Mumu et al. (2026) PLOS One Table 9 / Section 4.2
    mumu_n = 1494
    mumu_pos = 1372
    mumu_neg = 122
    mumu_dummy_acc = mumu_pos / mumu_n
    mumu_reported_acc = 0.9197
    mumu_reported_spec = 0.0574
    mumu_reported_bacc = 0.5269
    results["audit_1_uci857_and_majority_trap"] = {
        "uci857_valid_rows": uci_a["valid_rows"],
        "uci857_total_cols": uci_a["total_cols"],
        "uci857_discretized_range_cols_count": uci_a["discretized_range_cols_count"],
        "uci857_discretized_range_cols": uci_a["discretized_range_cols"],
        "uci857_class_counts": uci_a["class_counts"],
        "mumu2026_blind_holdout_n": mumu_n,
        "mumu2026_ckd_pos": mumu_pos,
        "mumu2026_non_ckd_neg": mumu_neg,
        "mumu2026_dummy_majority_acc": round(mumu_dummy_acc, 4),
        "mumu2026_reported_ro_tl_etc_acc": mumu_reported_acc,
        "mumu2026_acc_gain_over_dummy_pct_pts": round((mumu_reported_acc - mumu_dummy_acc) * 100.0, 2),
        "mumu2026_reported_specificity": mumu_reported_spec,
        "mumu2026_reported_balanced_acc": mumu_reported_bacc,
    }
    print(f"[Audit 1] UCI-857 discretized cols: {uci_a['discretized_range_cols_count']}/{uci_a['total_cols']} | Mumu dummy acc={mumu_dummy_acc*100:.2f}% vs reported 91.97% (+{(mumu_reported_acc - mumu_dummy_acc)*100:.2f} pp)")

    # ------------------------------------------------------------------
    # Audit 2: Circular Label Leakage Proof (NHANES J -> L, KDIGO CKD)
    # ------------------------------------------------------------------
    tier1_nh = TIER1_COMMON_FEATURES + TIER1_NHANES_EXTRA
    circular_feats = tier1_nh + ["serum_creatinine_mgdl"]
    y_tr = nh_j["ckd_kdigo"].values
    y_te = nh_l["ckd_kdigo"].values
    spw_j = float((y_tr == 0).sum() / (y_tr == 1).sum())

    for label, feats in [
        ("circular_with_creatinine", circular_feats),
        ("non_circular_tier1_plus_hgb", tier1_nh),
        ("non_circular_tier1_common_10", TIER1_COMMON_FEATURES),
    ]:
        pipe = make_pipeline("xgb", "raw", spw_j)
        pipe.fit(nh_j[feats], y_tr)
        prob = pipe.predict_proba(nh_l[feats])[:, 1]
        m = evaluate_probs(y_te, prob, threshold=0.5)
        m["features_count"] = len(feats)
        results["audit_2_circular_leakage"][label] = m
        summary_rows.append({"audit": "audit2_leakage", "cohort": "NHANES_J->L", "model": "xgb", "strategy": label, **m})
        print(f"[Audit 2] {label:30s} | AUC={m['roc_auc']:.4f} | PR-AUC={m['pr_auc']:.4f} | BAcc={m['balanced_accuracy']:.4f} | Brier={m['brier']:.4f}")

    # ------------------------------------------------------------------
    # Audit 3A: SMOTE / RO+TL Calibration Destruction (NHANES J -> L)
    # ------------------------------------------------------------------
    print("\n--- Audit 3A: NHANES 2017-18 -> 2021-23 (Tier-1 Common 10, KDIGO CKD) ---")
    for model_name in ["logreg", "xgb"]:
        for strategy in ["raw", "smote", "ro_tl", "class_weighted"]:
            pipe = make_pipeline(model_name, strategy, spw_j)
            pipe.fit(nh_j[TIER1_COMMON_FEATURES], y_tr)
            prob = pipe.predict_proba(nh_l[TIER1_COMMON_FEATURES])[:, 1]
            m = evaluate_probs(y_te, prob, threshold=0.5)
            key = f"{model_name}__{strategy}"
            results["audit_3_calibration_destruction"]["nhanes_temporal_j_to_l"][key] = m
            summary_rows.append({"audit": "audit3_calib", "cohort": "NHANES_J->L", "model": model_name, "strategy": strategy, **m})
            print(f"  {key:24s} | AUC={m['roc_auc']:.4f} | PR={m['pr_auc']:.4f} | Sen={m['sensitivity']:.3f} | Spe={m['specificity']:.3f} | BAcc={m['balanced_accuracy']:.3f} | Brier={m['brier']:.4f} | ECE={m['ece_10q']:.4f}")

    # ------------------------------------------------------------------
    # Audit 3B: SMOTE / RO+TL Calibration Destruction (UAE Tawam, 5-fold CV)
    # ------------------------------------------------------------------
    print("\n--- Audit 3B: UAE Tawam Hospital (n=491, 5-fold Stratified OOF, EventCKD35) ---")
    X_tw = tawam[TIER1_COMMON_FEATURES].copy()
    y_tw = tawam["event_ckd35"].values
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for model_name in ["logreg", "xgb"]:
        for strategy in ["raw", "smote", "ro_tl", "class_weighted"]:
            oof_prob = np.zeros(len(y_tw), dtype=float)
            for tr_idx, va_idx in skf.split(X_tw, y_tw):
                spw_fold = float((y_tw[tr_idx] == 0).sum() / (y_tw[tr_idx] == 1).sum())
                pipe = make_pipeline(model_name, strategy, spw_fold)
                pipe.fit(X_tw.iloc[tr_idx], y_tw[tr_idx])
                oof_prob[va_idx] = pipe.predict_proba(X_tw.iloc[va_idx])[:, 1]
            m = evaluate_probs(y_tw, oof_prob, threshold=0.5)
            key = f"{model_name}__{strategy}"
            results["audit_3_calibration_destruction"]["tawam_5fold_cv"][key] = m
            summary_rows.append({"audit": "audit3_calib", "cohort": "TAWAM_5FCV", "model": model_name, "strategy": strategy, **m})
            print(f"  {key:24s} | AUC={m['roc_auc']:.4f} | PR={m['pr_auc']:.4f} | Sen={m['sensitivity']:.3f} | Spe={m['specificity']:.3f} | BAcc={m['balanced_accuracy']:.3f} | Brier={m['brier']:.4f} | ECE={m['ece_10q']:.4f}")

    # ------------------------------------------------------------------
    # Audit 4: Cross-Cohort Feature Distribution Shift (KS + PSI)
    # ------------------------------------------------------------------
    print("\n--- Audit 4: Distribution Shift (KS stat, p-value, PSI) ---")
    for feat in TIER1_COMMON_FEATURES:
        a = nh_j[feat].dropna().values
        b = nh_l[feat].dropna().values
        c = tawam[feat].dropna().values
        ks_jl = ks_2samp(a, b)
        ks_jt = ks_2samp(a, c)
        results["audit_4_distribution_shift"]["nhanes_j_vs_nhanes_l"][feat] = {
            "mean_j": round(float(a.mean()), 3),
            "mean_l": round(float(b.mean()), 3),
            "ks_stat": round(float(ks_jl.statistic), 4),
            "ks_pvalue": float(ks_jl.pvalue),
            "psi": round(compute_psi(a, b), 4),
        }
        results["audit_4_distribution_shift"]["nhanes_j_vs_tawam"][feat] = {
            "mean_j": round(float(a.mean()), 3),
            "mean_tawam": round(float(c.mean()), 3),
            "ks_stat": round(float(ks_jt.statistic), 4),
            "ks_pvalue": float(ks_jt.pvalue),
            "psi": round(compute_psi(a, c), 4),
        }
        print(f"  {feat:18s} | J={a.mean():6.2f} L={b.mean():6.2f} (PSI={compute_psi(a,b):.3f}) | Tawam={c.mean():6.2f} (PSI={compute_psi(a,c):.3f})")

    out_json = RESULTS_DIR / "gap_audit_results.json"
    out_csv = RESULTS_DIR / "gap_audit_summary.csv"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    pd.DataFrame(summary_rows).to_csv(out_csv, index=False)
    print(f"\nSaved -> {out_json} and {out_csv}")


if __name__ == "__main__":
    main()
