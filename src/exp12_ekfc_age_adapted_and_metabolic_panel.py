"""Experiment 12: EKFC 2021 / Age-Adapted CKD Sensitivity & 2025-2026 6-Tier
Metabolic Biomarker Ladder.

Directly addresses:
  - MERWACS (PLOS Digital Health 2025/2026): EKFC equation & age-adapted kidney decline
  - 2025-2026 NHANES metabolic-index CKD studies: waist-to-height ratio (WHtR),
    pulse pressure, serum uric acid, glucose, and serum albumin (ZERO renal markers!).
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp4_multicalibration_fairness import age_band_arr, fit_global_platt  # noqa: E402
from harmonize import TIER1_COMMON_FEATURES  # noqa: E402
from metrics_utils import (  # noqa: E402
    bootstrap_ci,
    clip_logit,
    decision_curve_net_benefit,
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


def make_pipe(m_name: str) -> Pipeline:
    if m_name == "lgbm":
        clf = LGBMClassifier(
            n_estimators=200, max_depth=3, num_leaves=7, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=2.0,
            random_state=SEED, n_jobs=1, verbose=-1,
        )
    elif m_name == "xgb":
        clf = XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=2.0,
            eval_metric="logloss", random_state=SEED, n_jobs=1,
        )
    else:
        raise ValueError(m_name)
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("scl", StandardScaler()),
        ("clf", clf),
    ])


def main() -> None:
    nh_dev = pd.read_csv(PROC_DIR / "nhanes_dev_2013_2018.csv")
    nh_l = pd.read_csv(PROC_DIR / "nhanes_2021_2023.csv")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    ab_l = age_band_arr(nh_l["age"].values)

    # ------------------------------------------------------------------
    # PART A: CKD-EPI 2021 vs EKFC 2021 vs Age-Adapted KDIGO Sensitivity
    # ------------------------------------------------------------------
    print("=== Experiment 12 Part A: Equation & Age-Adapted Definition Sensitivity ===", flush=True)
    def_rows = []
    for target_col, label in [
        ("ckd_kdigo", "CKD-EPI 2021 (fixed <60 | uACR≥30)"),
        ("ckd_ekfc_kdigo", "EKFC 2021 (fixed <60 | uACR≥30)"),
        ("ckd_age_adapted", "Age-Adapted (<75/<60/<45 | uACR≥30)"),
    ]:
        y_dev = nh_dev[target_col].values
        y_l = nh_l[target_col].values
        prev_age = {b: round(100.0 * float(y_l[ab_l == b].mean()), 2) for b in ["18-44", "45-64", "65+"]}
        for m_name in ["lgbm", "xgb"]:
            oof_raw = cross_val_predict(make_pipe(m_name), nh_dev[TIER1_COMMON_FEATURES], y_dev, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
            a0, b0 = fit_global_platt(clip_logit(oof_raw), y_dev)
            pf = make_pipe(m_name).fit(nh_dev[TIER1_COMMON_FEATURES], y_dev)
            p_te = sigmoid(a0 * clip_logit(pf.predict_proba(nh_l[TIER1_COMMON_FEATURES])[:, 1]) + b0)
            ev = evaluate_at_threshold(y_l, p_te, threshold=BAYES_5)
            pred = (p_te >= BAYES_5).astype(int)
            sen18 = float(((y_l[ab_l == "18-44"] == 1) & (pred[ab_l == "18-44"] == 1)).sum() / max(1, (y_l[ab_l == "18-44"] == 1).sum()))
            sen65 = float(((y_l[ab_l == "65+"] == 1) & (pred[ab_l == "65+"] == 1)).sum() / max(1, (y_l[ab_l == "65+"] == 1).sum()))
            def_rows.append({
                "target": target_col,
                "definition": label,
                "model": m_name,
                "prev_overall_pct": round(100.0 * float(y_l.mean()), 2),
                "prev_18_44_pct": prev_age["18-44"],
                "prev_45_64_pct": prev_age["45-64"],
                "prev_65_plus_pct": prev_age["65+"],
                "roc_auc": ev["roc_auc"],
                "pr_auc": ev["pr_auc"],
                "brier": ev["brier"],
                "ece_10q": ev["ece_10q"],
                "bacc_bayes5": ev["balanced_accuracy"],
                "sen_18_44": round(sen18, 4),
                "sen_65_plus": round(sen65, 4),
                "age_sen_gap": round(sen65 - sen18, 4),
            })
            print(
                f"  [{m_name}] {target_col:16s} | prev={100*y_l.mean():5.2f}% (18-44:{prev_age['18-44']:.1f}%, 65+:{prev_age['65+']:.1f}%) "
                f"| AUC={ev['roc_auc']:.4f} | PR={ev['pr_auc']:.4f} | ECE={ev['ece_10q']:.4f} | AgeGap={sen65-sen18:.3f}",
                flush=True,
            )

    # ------------------------------------------------------------------
    # PART B: 6-Tier Clinical & 2025-2026 Metabolic Biomarker Ladder
    # ------------------------------------------------------------------
    print("\n=== Experiment 12 Part B: 6-Tier Clinical & Metabolic Biomarker Ladder ===", flush=True)
    t0_basic = ["age", "sex_female", "bmi", "sbp", "dbp", "diabetes_hx", "hypertension_hx", "smoking_hx"]
    t0_noninv = t0_basic + ["whtr", "pulse_pressure"]
    t1b = list(TIER1_COMMON_FEATURES)
    t1c = t1b + ["hemoglobin"]
    t2a = t1c + ["whtr", "pulse_pressure", "serum_uric_acid_mgdl", "serum_glucose_mgdl"]
    t2b = t2a + ["serum_albumin_gdl"]

    tiers = [
        ("Tier_0_Basic", t0_basic, "Demographics + Vitals ($0 lab)"),
        ("Tier_0_NonInvasive_Plus", t0_noninv, "Tier 0 + WHtR + Pulse Pressure ($0 lab)"),
        ("Tier_1B_Common10", t1b, "Common 10 (+HbA1c, Chol)"),
        ("Tier_1C_CBC", t1c, "Tier 1B + Hemoglobin (CBC)"),
        ("Tier_2A_UricAcid_Metab", t2a, "Tier 1C + WHtR, PP, Uric Acid, Glucose"),
        ("Tier_2B_RoutineNoRenal", t2b, "Tier 2A + Serum Albumin (No renal labs)"),
    ]

    y_dev_k = nh_dev["ckd_kdigo"].values
    y_l_k = nh_l["ckd_kdigo"].values
    tier_probs: dict[str, np.ndarray] = {}
    tier_rows = []
    shap_rank_t2b: dict = {}

    for m_name in ["lgbm", "xgb"]:
        for t_key, feats, desc in tiers:
            oof_raw = cross_val_predict(make_pipe(m_name), nh_dev[feats], y_dev_k, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
            a0, b0 = fit_global_platt(clip_logit(oof_raw), y_dev_k)
            pf = make_pipe(m_name).fit(nh_dev[feats], y_dev_k)
            p_te = sigmoid(a0 * clip_logit(pf.predict_proba(nh_l[feats])[:, 1]) + b0)
            tier_probs[f"{m_name}__{t_key}"] = p_te

            ev = evaluate_at_threshold(y_l_k, p_te, threshold=BAYES_5)
            ci = bootstrap_ci(y_l_k, p_te, BAYES_5, n_boot=1000, seed=SEED)
            nb = decision_curve_net_benefit(y_l_k, p_te, [BAYES_5])[0]["net_benefit_model"]
            tier_rows.append({
                "model": m_name,
                "tier": t_key,
                "description": desc,
                "n_features": len(feats),
                "roc_auc": ev["roc_auc"],
                "roc_auc_ci_lo": ci["roc_auc"][0],
                "roc_auc_ci_hi": ci["roc_auc"][1],
                "pr_auc": ev["pr_auc"],
                "pr_auc_ci_lo": ci["pr_auc"][0],
                "pr_auc_ci_hi": ci["pr_auc"][1],
                "brier": ev["brier"],
                "ece_10q": ev["ece_10q"],
                "net_benefit_bayes5": nb,
            })
            print(
                f"  [{m_name}] {t_key:24s} ({len(feats):2d} feats) | AUC={ev['roc_auc']:.4f} "
                f"| PR={ev['pr_auc']:.4f} | Brier={ev['brier']:.4f} | ECE={ev['ece_10q']:.4f} | NB={nb:.4f}",
                flush=True,
            )

            # Exact TreeSHAP importance ranking on Tier_2B_RoutineNoRenal (LightGBM)
            if m_name == "lgbm" and t_key == "Tier_2B_RoutineNoRenal":
                X_te_scl = pf.named_steps["scl"].transform(pf.named_steps["imp"].transform(nh_l[feats]))
                exp = shap.TreeExplainer(pf.named_steps["clf"])
                sv = exp.shap_values(X_te_scl)
                if isinstance(sv, list):
                    sv_pos = sv[1]
                elif sv.ndim == 3:
                    sv_pos = sv[:, :, 1]
                else:
                    sv_pos = sv
                mean_abs = np.mean(np.abs(sv_pos), axis=0)
                order = np.argsort(mean_abs)[::-1]
                shap_rank_t2b = [
                    {"rank": int(rk + 1), "feature": feats[fi], "mean_abs_shap": round(float(mean_abs[fi]), 5)}
                    for rk, fi in enumerate(order)
                ]

    print("\n  Top-10 TreeSHAP features on Tier_2B_RoutineNoRenal (LightGBM, blind NHANES 2021-23):", flush=True)
    for item in shap_rank_t2b[:10]:
        print(f"    #{item['rank']:2d} {item['feature']:24s}: {item['mean_abs_shap']:.4f}", flush=True)

    # Paired bootstrap tests (Holm-corrected) vs Tier_0_Basic and Tier_1B_Common10
    p_tests = []
    for m_name in ["lgbm", "xgb"]:
        p0 = tier_probs[f"{m_name}__Tier_0_Basic"]
        p1b = tier_probs[f"{m_name}__Tier_1B_Common10"]
        for tk in ["Tier_0_NonInvasive_Plus", "Tier_2A_UricAcid_Metab", "Tier_2B_RoutineNoRenal"]:
            pt = tier_probs[f"{m_name}__{tk}"]
            for ref_name, pr_ref in [("Tier_0_Basic", p0), ("Tier_1B_Common10", p1b)]:
                for met_name, fn in [("roc_auc", roc_auc_score), ("pr_auc", average_precision_score)]:
                    r = paired_bootstrap_test(y_l_k, pt, pr_ref, fn, n_boot=1000, seed=SEED)
                    p_tests.append({"model": m_name, "tier_a": tk, "tier_b": ref_name, "metric": met_name, **r})
    adj = holm_bonferroni([t["p_value"] for t in p_tests])
    for t, ap in zip(p_tests, adj):
        t["p_holm"] = ap
        t["significant_0.05"] = bool(ap < 0.05)

    out_json = {
        "seed": SEED,
        "definition_sensitivity": def_rows,
        "six_tier_ladder": tier_rows,
        "paired_bootstrap_tests": p_tests,
        "tier2b_shap_ranking_lgbm": shap_rank_t2b,
    }
    (RESULTS_DIR / "exp12_ekfc_and_biomarkers.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    pd.DataFrame(def_rows).to_csv(RESULTS_DIR / "exp12_definition_sensitivity.csv", index=False)
    pd.DataFrame(tier_rows).to_csv(RESULTS_DIR / "exp12_six_tier_ladder.csv", index=False)
    print("\nSaved all Experiment 12 results cleanly!", flush=True)


if __name__ == "__main__":
    main()
