"""Experiment 14: Joint Intersectional Hierarchical Conformal Prediction (H-GC-MCP
& Max-Envelope GC-MCP) + Actionable Modifiable-Only Counterfactual Recourse Audit.

Part A — Closes the Age-vs-Race conformal coverage trade-off simultaneously across
         Age Bands (3), Race/Ethnicity (6), Sex (2), and 18 Age×Race cells.
Part B — Simulates realistic guideline-concordant modifiable interventions
         (BP control, HbA1c control, 10% weight loss, smoking cessation, combined)
         with immutable variables strictly frozen.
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
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp4_multicalibration_fairness import age_band_arr, fit_global_platt  # noqa: E402
from exp9_group_conditional_conformal import RACE_LABELS, finite_q, fit_group_quantiles  # noqa: E402
from harmonize import TIER1_COMMON_FEATURES  # noqa: E402
from metrics_utils import clip_logit, sigmoid  # noqa: E402

warnings.filterwarnings("ignore")

PROC_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42
ALPHA = 0.10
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


def eval_intersectional(
    y_true: np.ndarray,
    in0: np.ndarray,
    in1: np.ndarray,
    ab: np.ndarray,
    race: np.ndarray,
    sex: np.ndarray,
) -> tuple[dict, list[dict]]:
    sz = in0.astype(int) + in1.astype(int)
    only0 = in0 & (~in1)
    both = in0 & in1

    def min_cov(groups: np.ndarray, min_pos: int = 1) -> float:
        vals = []
        for g in sorted(set(groups)):
            m = (groups == g) & (y_true == 1)
            if m.sum() >= min_pos:
                vals.append(float(np.mean(in1[m])))
        return float(min(vals)) if vals else float("nan")

    cells = np.array([f"{a}__{r}" for a, r in zip(ab, race)])
    cell_rows = []
    for c in sorted(set(cells)):
        mc = cells == c
        mp = mc & (y_true == 1)
        if mp.sum() >= 15:
            cell_rows.append({
                "cell": c,
                "n": int(mc.sum()),
                "n_pos": int(mp.sum()),
                "ckd_coverage": round(float(np.mean(in1[mp])), 4),
                "pct_refer": round(float(100.0 * np.mean(both[mc])), 2),
            })

    w_age = min_cov(ab)
    w_race = min_cov(race)
    w_sex = min_cov(sex)
    w_cell = min(r["ckd_coverage"] for r in cell_rows) if cell_rows else float("nan")
    summ = {
        "class1_ckd_coverage": round(float(np.mean(in1[y_true == 1])), 4),
        "class0_nonckd_coverage": round(float(np.mean(in0[y_true == 0])), 4),
        "worst_age_ckd_cov": round(w_age, 4),
        "worst_race_ckd_cov": round(w_race, 4),
        "worst_sex_ckd_cov": round(w_sex, 4),
        "simultaneous_worst_marginal": round(min(w_age, w_race, w_sex), 4),
        "worst_intersectional_cell_npos15": round(w_cell, 4),
        "n_cells_below_085": int(sum(1 for r in cell_rows if r["ckd_coverage"] < 0.85)),
        "n_cells_evaluated": int(len(cell_rows)),
        "avg_set_size": round(float(np.mean(sz)), 4),
        "pct_conf_neg_0": round(float(100.0 * np.mean(only0)), 2),
        "pct_refer_01": round(float(100.0 * np.mean(both)), 2),
        "npv_inside_neg": round(float(np.mean(y_true[only0] == 0)), 4) if np.any(only0) else float("nan"),
    }
    return summ, cell_rows


def main() -> None:
    nh_dev = pd.read_csv(PROC_DIR / "nhanes_dev_2013_2018.csv")
    nh_l = pd.read_csv(PROC_DIR / "nhanes_2021_2023.csv")

    X_dev = nh_dev[TIER1_COMMON_FEATURES]
    y_dev = nh_dev["ckd_kdigo"].values
    X_l = nh_l[TIER1_COMMON_FEATURES]
    y_l = nh_l["ckd_kdigo"].values

    ab_dev = age_band_arr(nh_dev["age"].values)
    ab_l = age_band_arr(nh_l["age"].values)
    rc_dev = pd.Series(nh_dev["race_eth_code"].values).map(RACE_LABELS).fillna("Other/Multi-Racial").values
    rc_l = pd.Series(nh_l["race_eth_code"].values).map(RACE_LABELS).fillna("Other/Multi-Racial").values
    sx_l = np.where(nh_l["sex_female"].values == 1, "Female", "Male")

    # ------------------------------------------------------------------
    # PART A: Joint Intersectional Hierarchical & Max-Envelope GC-MCP
    # ------------------------------------------------------------------
    print("=== Experiment 14 Part A: Joint Intersectional Conformal Prediction (@ 90%) ===", flush=True)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    fit_i, cal_i = next(sss.split(X_dev, y_dev))
    cv_in = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    inter_rows = []
    cell_rows_all = []
    inter_json: dict = {}

    for m_name in ["lgbm", "xgb"]:
        oof_raw = cross_val_predict(make_pipe(m_name), X_dev.iloc[fit_i], y_dev[fit_i], cv=cv_in, method="predict_proba", n_jobs=1)[:, 1]
        a0, b0 = fit_global_platt(clip_logit(oof_raw), y_dev[fit_i])
        pf = make_pipe(m_name).fit(X_dev.iloc[fit_i], y_dev[fit_i])
        p_cal = sigmoid(a0 * clip_logit(pf.predict_proba(X_dev.iloc[cal_i])[:, 1]) + b0)
        p_te = sigmoid(a0 * clip_logit(pf.predict_proba(X_l)[:, 1]) + b0)

        y_cal = y_dev[cal_i]
        ab_cal = ab_dev[cal_i]
        rc_cal = rc_dev[cal_i]

        q0_g = finite_q(p_cal[y_cal == 0], ALPHA)
        q1_g = finite_q(1.0 - p_cal[y_cal == 1], ALPHA)
        q0_a, q1_a = fit_group_quantiles(y_cal, p_cal, ab_cal, ALPHA, min_group_n=25)
        q0_r, q1_r = fit_group_quantiles(y_cal, p_cal, rc_cal, ALPHA, min_group_n=25)

        # Build Hierarchical EB-shrunk cell quantiles AND Max-Envelope quantiles
        tau_a, tau_r, tau_g = 15.0, 15.0, 5.0
        q0_h_map, q1_h_map = {}, {}
        q0_max_map, q1_max_map = {}, {}
        for a in sorted(set(ab_l)):
            for r in sorted(set(rc_l)):
                key = f"{a}__{r}"
                m0 = (ab_cal == a) & (rc_cal == r) & (y_cal == 0)
                m1 = (ab_cal == a) & (rc_cal == r) & (y_cal == 1)
                n0, n1 = float(m0.sum()), float(m1.sum())
                q0_cell = finite_q(p_cal[m0], ALPHA) if n0 > 0 else q0_g
                q1_cell = finite_q(1.0 - p_cal[m1], ALPHA) if n1 > 0 else q1_g
                q0_h_map[key] = (n0 * q0_cell + tau_a * q0_a[a] + tau_r * q0_r[r] + tau_g * q0_g) / (n0 + tau_a + tau_r + tau_g)
                q1_h_map[key] = (n1 * q1_cell + tau_a * q1_a[a] + tau_r * q1_r[r] + tau_g * q1_g) / (n1 + tau_a + tau_r + tau_g)
                q0_max_map[key] = max(q0_a[a], q0_r[r])
                q1_max_map[key] = max(q1_a[a], q1_r[r])

        cell_l = np.array([f"{a}__{r}" for a, r in zip(ab_l, rc_l)])
        specs = [
            ("class_mondrian_cp", p_te <= q0_g, (1.0 - p_te) <= q1_g),
            ("age_class_gc_mcp", p_te <= np.array([q0_a[a] for a in ab_l]), (1.0 - p_te) <= np.array([q1_a[a] for a in ab_l])),
            ("race_class_gc_mcp", p_te <= np.array([q0_r[r] for r in rc_l]), (1.0 - p_te) <= np.array([q1_r[r] for r in rc_l])),
            ("hierarchical_eb_gc_mcp", p_te <= np.array([q0_h_map[c] for c in cell_l]), (1.0 - p_te) <= np.array([q1_h_map[c] for c in cell_l])),
            ("max_envelope_gc_mcp", p_te <= np.array([q0_max_map[c] for c in cell_l]), (1.0 - p_te) <= np.array([q1_max_map[c] for c in cell_l])),
        ]
        inter_json[m_name] = {}
        print(f"\n--- Model: {m_name} ---", flush=True)
        for meth, i0, i1 in specs:
            summ, crows = eval_intersectional(y_l, i0, i1, ab_l, rc_l, sx_l)
            inter_rows.append({"model": m_name, "method": meth, **summ})
            inter_json[m_name][meth] = {"summary": summ, "cells": crows}
            for cr in crows:
                cell_rows_all.append({"model": m_name, "method": meth, **cr})
            print(
                f"  {meth:24s} | Cov1={summ['class1_ckd_coverage']:.3f} | WAge={summ['worst_age_ckd_cov']:.3f} "
                f"| WRace={summ['worst_race_ckd_cov']:.3f} | SimWorst={summ['simultaneous_worst_marginal']:.3f} "
                f"| WCell={summ['worst_intersectional_cell_npos15']:.3f} | Size={summ['avg_set_size']:.3f} "
                f"| Neg={summ['pct_conf_neg_0']:4.1f}% (NPV={summ['npv_inside_neg']:.3f})",
                flush=True,
            )

    # ------------------------------------------------------------------
    # PART B: Actionable Modifiable-Only Counterfactual Recourse Audit
    # ------------------------------------------------------------------
    print("\n=== Experiment 14 Part B: Modifiable-Only Counterfactual Recourse (Blind NHANES 2021-23) ===", flush=True)
    cv_full = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_f = cross_val_predict(make_pipe("lgbm"), X_dev, y_dev, cv=cv_full, method="predict_proba", n_jobs=1)[:, 1]
    af, bf = fit_global_platt(clip_logit(oof_f), y_dev)
    pf_full = make_pipe("lgbm").fit(X_dev, y_dev)

    def pred_prob(df_in: pd.DataFrame) -> np.ndarray:
        return sigmoid(af * clip_logit(pf_full.predict_proba(df_in[TIER1_COMMON_FEATURES])[:, 1]) + bf)

    p_orig = pred_prob(X_l)
    flagged = p_orig >= BAYES_5
    hi_risk = p_orig >= 0.30
    X_flag = X_l.loc[flagged].copy().reset_index(drop=True)
    p_flag_orig = p_orig[flagged]
    print(f"  Flagged patients (p >= 0.167): n={len(X_flag)}/{len(X_l)} ({100*len(X_flag)/len(X_l):.1f}%), mean p={p_flag_orig.mean():.4f}", flush=True)

    immutable_cols = ["age", "sex_female", "diabetes_hx", "hypertension_hx"]

    def apply_intervention(df_base: pd.DataFrame, name: str) -> pd.DataFrame:
        df_cf = df_base.copy()
        if name in ("bp_control_lt_130_80", "combined_cardiorenal_control"):
            df_cf["sbp"] = np.minimum(df_cf["sbp"].astype(float), 128.0)
            df_cf["dbp"] = np.minimum(df_cf["dbp"].astype(float), 78.0)
        if name in ("glycemic_control_lt_7", "combined_cardiorenal_control"):
            df_cf["hba1c"] = np.minimum(df_cf["hba1c"].astype(float), 6.8)
        if name in ("weight_loss_10pct", "combined_cardiorenal_control"):
            bmi_v = df_cf["bmi"].astype(float)
            df_cf["bmi"] = np.where(bmi_v > 25.0, np.maximum(22.0, bmi_v * 0.90), bmi_v)
        if name == "smoking_cessation":
            df_cf["smoking_hx"] = 0.0
        # Verify strict immutability of protected/fixed clinical history
        for ic in immutable_cols:
            assert np.array_equal(
                df_cf[ic].fillna(-999).values, df_base[ic].fillna(-999).values
            ), f"Immutable column modified: {ic}"
        return df_cf

    interventions = [
        ("bp_control_lt_130_80", "BP Control (<130/80 mmHg)"),
        ("glycemic_control_lt_7", "Glycemic Control (HbA1c ≤6.8%)"),
        ("weight_loss_10pct", "Weight Loss (-10% BMI if >25)"),
        ("smoking_cessation", "Smoking Cessation"),
        ("combined_cardiorenal_control", "Combined (BP + HbA1c + Weight)"),
    ]
    cf_rows = []
    hi_in_flag = p_flag_orig >= 0.30
    for key, lbl in interventions:
        df_cf = apply_intervention(X_flag, key)
        p_cf = pred_prob(df_cf)
        delta_p = p_cf - p_flag_orig
        rel_red_pct = -100.0 * float(np.mean(delta_p)) / float(np.mean(p_flag_orig))
        reclass_pct = 100.0 * float(np.mean(p_cf < BAYES_5))
        hi_delta = float(np.mean((p_cf - p_flag_orig)[hi_in_flag]))
        cf_rows.append({
            "intervention": key,
            "label": lbl,
            "n_flagged": int(len(X_flag)),
            "mean_risk_before": round(float(np.mean(p_flag_orig)), 4),
            "mean_risk_after": round(float(np.mean(p_cf)), 4),
            "mean_delta_p": round(float(np.mean(delta_p)), 4),
            "median_delta_p": round(float(np.median(delta_p)), 4),
            "relative_risk_reduction_pct": round(rel_red_pct, 2),
            "pct_reclassified_below_bayes5": round(reclass_pct, 2),
            "high_risk_mean_delta_p": round(hi_delta, 4),
        })
        print(
            f"  {lbl:32s} | Δp={np.mean(delta_p):+.4f} ({rel_red_pct:+5.1f}% rel) "
            f"| Reclass<0.167={reclass_pct:5.1f}% | HighRisk Δp={hi_delta:+.4f}",
            flush=True,
        )

    out_json = {
        "seed": SEED,
        "alpha": ALPHA,
        "intersectional_conformal": inter_json,
        "counterfactual_recourse": cf_rows,
    }
    (RESULTS_DIR / "exp14_intersectional_recourse.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    pd.DataFrame(inter_rows).to_csv(RESULTS_DIR / "exp14_intersectional_conformal.csv", index=False)
    pd.DataFrame(cell_rows_all).to_csv(RESULTS_DIR / "exp14_intersectional_cells.csv", index=False)
    pd.DataFrame(cf_rows).to_csv(RESULTS_DIR / "exp14_counterfactual_recourse.csv", index=False)
    print("\nSaved all Experiment 14 results cleanly!", flush=True)


if __name__ == "__main__":
    main()
