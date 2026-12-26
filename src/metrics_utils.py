"""Reusable, leak-free calibration, discrimination, thresholding, and statistical utilities."""

from __future__ import annotations

from typing import Callable

import numpy as np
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
    roc_curve,
)


def clip_logit(prob: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(prob, dtype=float), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(z, dtype=float), -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-z))


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error using quantile bins."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    edges = np.unique(np.quantile(y_prob, np.linspace(0.0, 1.0, n_bins + 1)))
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


def calibration_slope_intercept(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Logistic recalibration slope & intercept plus calibration-in-the-large."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    citl = float(y_prob.mean() - y_true.mean())
    if len(np.unique(y_true)) < 2 or np.std(y_prob) < 1e-9:
        return {"cal_slope": float("nan"), "cal_intercept": float("nan"), "cal_in_large": citl}
    lp = clip_logit(y_prob).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    lr.fit(lp, y_true)
    return {
        "cal_slope": float(lr.coef_[0, 0]),
        "cal_intercept": float(lr.intercept_[0]),
        "cal_in_large": citl,
    }


def evaluate_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    y_pred = (y_prob >= threshold).astype(int)

    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tp = int(((y_true == 1) & (y_pred == 1)).sum())

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    prev = float(y_true.mean())
    brier = float(brier_score_loss(y_true, y_prob))
    brier_base = prev * (1.0 - prev)
    bss = (1.0 - brier / brier_base) if brier_base > 0 else float("nan")
    cal = calibration_slope_intercept(y_true, y_prob)

    has_both = len(np.unique(y_true)) == 2
    return {
        "n": int(len(y_true)),
        "pos": int(y_true.sum()),
        "neg": int((y_true == 0).sum()),
        "threshold": round(float(threshold), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4) if has_both else float("nan"),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4) if has_both else float("nan"),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4) if has_both else float("nan"),
        "sensitivity": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "specificity": round(float(specificity), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "npv": round(float(npv), 4),
        "fpr": round(float(1.0 - specificity), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "mcc": round(float(matthews_corrcoef(y_true, y_pred)), 4) if has_both else float("nan"),
        "brier": round(brier, 4),
        "brier_baseline": round(brier_base, 4),
        "brier_skill_score": round(float(bss), 4) if np.isfinite(bss) else float("nan"),
        "ece_10q": round(compute_ece(y_true, y_prob, n_bins=10), 4),
        "cal_slope": round(cal["cal_slope"], 4) if np.isfinite(cal["cal_slope"]) else float("nan"),
        "cal_intercept": round(cal["cal_intercept"], 4) if np.isfinite(cal["cal_intercept"]) else float("nan"),
        "cal_in_large": round(cal["cal_in_large"], 4),
        "mean_pred_prob": round(float(y_prob.mean()), 4),
        "true_prevalence": round(prev, 4),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def select_oof_thresholds(y_true_oof: np.ndarray, y_prob_oof: np.ndarray) -> dict[str, float]:
    """Select frozen decision thresholds purely from OOF predictions (zero test leakage)."""
    y_true = np.asarray(y_true_oof, dtype=int)
    y_prob = np.clip(np.asarray(y_prob_oof, dtype=float), 0.0, 1.0)
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    valid = np.isfinite(thr)
    fpr_v, tpr_v, thr_v = fpr[valid], tpr[valid], thr[valid]

    # Youden's J = TPR - FPR
    j_idx = int(np.argmax(tpr_v - fpr_v))
    youden_thr = float(np.clip(thr_v[j_idx], 0.01, 0.99))

    # Lowest threshold achieving Specificity >= 0.75 (i.e. FPR <= 0.25)
    mask_75 = (1.0 - fpr_v) >= 0.75
    if np.any(mask_75):
        spec75_thr = float(np.clip(np.min(thr_v[mask_75]), 0.01, 0.99))
    else:
        spec75_thr = 0.50

    return {
        "default_0.50": 0.50,
        "youden_j": round(youden_thr, 4),
        "spec_ge_0.75": round(spec75_thr, 4),
        "bayes_5to1": round(1.0 / 6.0, 4),
        "bayes_10to1": round(1.0 / 11.0, 4),
    }


def bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, list[float]]:
    """Stratified bootstrap 95% CIs for key discrimination, calibration, and threshold metrics."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]

    aucs, pr_aucs, briers, eces, baccs, sens_l, spec_l = [], [], [], [], [], [], []
    for _ in range(n_boot):
        idx = np.concatenate([
            rng.choice(pos_idx, size=len(pos_idx), replace=True),
            rng.choice(neg_idx, size=len(neg_idx), replace=True),
        ])
        yt = y_true[idx]
        yp = y_prob[idx]
        ypred = (yp >= threshold).astype(int)
        aucs.append(roc_auc_score(yt, yp))
        pr_aucs.append(average_precision_score(yt, yp))
        briers.append(brier_score_loss(yt, yp))
        eces.append(compute_ece(yt, yp, n_bins=10))
        tn = ((yt == 0) & (ypred == 0)).sum()
        fp = ((yt == 0) & (ypred == 1)).sum()
        fn = ((yt == 1) & (ypred == 0)).sum()
        tp = ((yt == 1) & (ypred == 1)).sum()
        sen = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spe = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        sens_l.append(sen)
        spec_l.append(spe)
        baccs.append(0.5 * (sen + spe))

    def ci(arr: list[float]) -> list[float]:
        lo, hi = np.quantile(arr, [0.025, 0.975])
        return [round(float(lo), 4), round(float(hi), 4)]

    return {
        "roc_auc": ci(aucs),
        "pr_auc": ci(pr_aucs),
        "brier": ci(briers),
        "ece_10q": ci(eces),
        "balanced_accuracy": ci(baccs),
        "sensitivity": ci(sens_l),
        "specificity": ci(spec_l),
    }


def paired_bootstrap_test(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Two-sided paired stratified bootstrap test comparing prob_a - prob_b."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, dtype=int)
    pa = np.clip(np.asarray(prob_a, dtype=float), 0.0, 1.0)
    pb = np.clip(np.asarray(prob_b, dtype=float), 0.0, 1.0)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]

    obs_diff = float(metric_fn(y_true, pa) - metric_fn(y_true, pb))
    diffs = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = np.concatenate([
            rng.choice(pos_idx, size=len(pos_idx), replace=True),
            rng.choice(neg_idx, size=len(neg_idx), replace=True),
        ])
        diffs[i] = metric_fn(y_true[idx], pa[idx]) - metric_fn(y_true[idx], pb[idx])

    p_pos = float(np.mean(diffs <= 0.0))
    p_neg = float(np.mean(diffs >= 0.0))
    p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return {
        "obs_diff": round(obs_diff, 5),
        "ci_low": round(float(lo), 5),
        "ci_high": round(float(hi), 5),
        "p_value": round(p_two, 5),
    }


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Apply Holm-Bonferroni step-down multiplicity adjustment."""
    m = len(p_values)
    order = np.argsort(p_values)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p_values[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [round(float(x), 5) for x in adj]


def decision_curve_net_benefit(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray | list[float],
) -> list[dict[str, float]]:
    """Compute Vickers & Elkin (2006) Decision Curve Analysis Net Benefit."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    n = len(y_true)
    prev = float(y_true.mean())
    rows = []
    for pt in thresholds:
        pt_f = float(pt)
        weight = pt_f / (1.0 - pt_f)
        pred = (y_prob >= pt_f).astype(int)
        tp = float(((y_true == 1) & (pred == 1)).sum())
        fp = float(((y_true == 0) & (pred == 1)).sum())
        nb_model = (tp / n) - (fp / n) * weight
        nb_all = prev - (1.0 - prev) * weight
        rows.append({
            "threshold": round(pt_f, 4),
            "net_benefit_model": round(nb_model, 5),
            "net_benefit_treat_all": round(nb_all, 5),
            "net_benefit_treat_none": 0.0,
        })
    return rows
