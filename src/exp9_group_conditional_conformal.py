"""Experiment 9: Group-Conditional Shrunk Mondrian Conformal Prediction (GC-MCP).

Directly solves the Milestone 3 discovery where global class-conditional Mondrian
conformal prediction gave 92.1% overall CKD coverage but only 58.3% coverage for
young adults (18-44) vs 100% for 65+.

Compares 5 conformal methods across nominal coverages 1-alpha in {0.85, 0.90, 0.95}:
  1. marginal_split_cp
  2. class_mondrian_cp
  3. age_class_gc_mcp                (6 quantiles: {0,1} x {18-44, 45-64, 65+})
  4. multical_plus_age_class_gc_mcp  (race_age_multical probs + 6 Age x Class quantiles)
  5. race_class_gc_mcp               (12 quantiles with shrinkage if n_{g,c} < 25)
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
from exp4_multicalibration_fairness import age_band_arr, fit_apply_multical, fit_global_platt  # noqa: E402
from harmonize import TIER1_COMMON_FEATURES  # noqa: E402
from metrics_utils import clip_logit, sigmoid  # noqa: E402

warnings.filterwarnings("ignore")

PROC_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42
ALPHAS = [0.15, 0.10, 0.05]

RACE_LABELS = {
    1.0: "Mexican American",
    2.0: "Other Hispanic",
    3.0: "Non-Hispanic White",
    4.0: "Non-Hispanic Black",
    6.0: "Non-Hispanic Asian",
    7.0: "Other/Multi-Racial",
}


def make_pipe(model_name: str) -> Pipeline:
    if model_name == "lgbm":
        clf = LGBMClassifier(
            n_estimators=200, max_depth=3, num_leaves=7, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=2.0,
            random_state=SEED, n_jobs=1, verbose=-1,
        )
    elif model_name == "xgb":
        clf = XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=2.0,
            eval_metric="logloss", random_state=SEED, n_jobs=1,
        )
    else:
        raise ValueError(model_name)
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("scl", StandardScaler()),
        ("clf", clf),
    ])


def finite_q(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    if n == 0:
        return 1.0
    lvl = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha)) / n))
    return float(np.quantile(scores, lvl, method="higher"))


def fit_group_quantiles(
    y_cal: np.ndarray,
    p_cal: np.ndarray,
    g_cal: np.ndarray,
    alpha: float,
    min_group_n: int = 25,
) -> tuple[dict[str, float], dict[str, float]]:
    """Class-conditional quantiles per group with empirical-Bayes shrinkage for small strata."""
    q0_glob = finite_q(p_cal[y_cal == 0], alpha)
    q1_glob = finite_q(1.0 - p_cal[y_cal == 1], alpha)
    q0_map, q1_map = {}, {}
    for g in sorted(set(g_cal)):
        m0 = (g_cal == g) & (y_cal == 0)
        m1 = (g_cal == g) & (y_cal == 1)
        n0, n1 = int(m0.sum()), int(m1.sum())
        w0 = min(1.0, n0 / float(min_group_n)) if n0 > 0 else 0.0
        w1 = min(1.0, n1 / float(min_group_n)) if n1 > 0 else 0.0
        q0_raw = finite_q(p_cal[m0], alpha) if n0 > 0 else q0_glob
        q1_raw = finite_q(1.0 - p_cal[m1], alpha) if n1 > 0 else q1_glob
        q0_map[str(g)] = w0 * q0_raw + (1.0 - w0) * q0_glob
        q1_map[str(g)] = w1 * q1_raw + (1.0 - w1) * q1_glob
    return q0_map, q1_map


def predict_sets_and_eval(
    y_true: np.ndarray,
    p_test: np.ndarray,
    in_0: np.ndarray,
    in_1: np.ndarray,
    age_band: np.ndarray,
    race_names: np.ndarray,
    nominal_cov: float,
) -> tuple[dict, list[dict]]:
    size = in_0.astype(int) + in_1.astype(int)
    only_0 = in_0 & (~in_1)
    only_1 = in_1 & (~in_0)
    both = in_0 & in_1

    marg_cov = float(np.mean(np.where(y_true == 1, in_1, in_0)))
    cov_1 = float(np.mean(in_1[y_true == 1]))
    cov_0 = float(np.mean(in_0[y_true == 0]))
    npv0 = float(np.mean(y_true[only_0] == 0)) if np.any(only_0) else float("nan")
    ppv1 = float(np.mean(y_true[only_1] == 1)) if np.any(only_1) else float("nan")

    sub_rows = []
    age_c1, race_c1 = [], []
    for g_type, g_arr in [("Age Band", age_band), ("Race/Ethnicity", race_names)]:
        for lv in sorted(set(g_arr)):
            mg = g_arr == lv
            m1 = mg & (y_true == 1)
            m0 = mg & (y_true == 0)
            c1 = float(np.mean(in_1[m1])) if m1.any() else float("nan")
            c0 = float(np.mean(in_0[m0])) if m0.any() else float("nan")
            ref_pct = float(100.0 * np.mean(both[mg]))
            neg_pct = float(100.0 * np.mean(only_0[mg]))
            pos_pct = float(100.0 * np.mean(only_1[mg]))
            sub_rows.append({
                "group_type": g_type,
                "subgroup": str(lv),
                "n": int(mg.sum()),
                "n_pos": int(m1.sum()),
                "class1_ckd_coverage": round(c1, 4),
                "class0_nonckd_coverage": round(c0, 4),
                "coverage_violation": round(max(0.0, nominal_cov - c1), 4),
                "avg_set_size": round(float(np.mean(size[mg])), 4),
                "pct_conf_neg": round(neg_pct, 2),
                "pct_conf_pos": round(pos_pct, 2),
                "pct_refer": round(ref_pct, 2),
            })
            if g_type == "Age Band":
                age_c1.append(c1)
            else:
                race_c1.append(c1)

    summary = {
        "marginal_coverage": round(marg_cov, 4),
        "class1_ckd_coverage": round(cov_1, 4),
        "class0_nonckd_coverage": round(cov_0, 4),
        "worst_age_ckd_coverage": round(float(min(age_c1)), 4),
        "worst_race_ckd_coverage": round(float(min(race_c1)), 4),
        "max_age_violation": round(float(max(0.0, nominal_cov - min(age_c1))), 4),
        "max_race_violation": round(float(max(0.0, nominal_cov - min(race_c1))), 4),
        "avg_set_size": round(float(np.mean(size)), 4),
        "pct_conf_neg_0": round(float(100.0 * np.mean(only_0)), 2),
        "pct_conf_pos_1": round(float(100.0 * np.mean(only_1)), 2),
        "pct_refer_01": round(float(100.0 * np.mean(both)), 2),
        "npv_inside_conf_neg": round(npv0, 4) if np.isfinite(npv0) else float("nan"),
        "ppv_inside_conf_pos": round(ppv1, 4) if np.isfinite(ppv1) else float("nan"),
    }
    return summary, sub_rows


def main() -> None:
    nh_dev = pd.read_csv(PROC_DIR / "nhanes_dev_2013_2018.csv")
    nh_l = pd.read_csv(PROC_DIR / "nhanes_2021_2023.csv")

    X_dev = nh_dev[TIER1_COMMON_FEATURES]
    y_dev = nh_dev["ckd_kdigo"].values
    X_l = nh_l[TIER1_COMMON_FEATURES]
    y_l = nh_l["ckd_kdigo"].values

    ab_dev = age_band_arr(nh_dev["age"].values)
    ab_l = age_band_arr(nh_l["age"].values)
    race_dev = pd.Series(nh_dev["race_eth_code"].values).map(RACE_LABELS).fillna("Other/Multi-Racial").values
    race_l = pd.Series(nh_l["race_eth_code"].values).map(RACE_LABELS).fillna("Other/Multi-Racial").values
    ra_dev = np.array([f"{r}__{a}" for r, a in zip(race_dev, ab_dev)])
    ra_l = np.array([f"{r}__{a}" for r, a in zip(race_l, ab_l)])

    # Strictly exchangeable 80/20 split of NHANES 2013-2018
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    fit_idx, cal_idx = next(sss.split(X_dev, y_dev))
    cv_in = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    summary_rows = []
    sub_rows_90 = []
    details_json: dict = {"seed": SEED, "fit_n": int(len(fit_idx)), "cal_n": int(len(cal_idx)), "test_n": int(len(y_l)), "models": {}}

    print(f"=== Experiment 9: Group-Conditional Shrunk Mondrian Conformal (fit={len(fit_idx)}, cal={len(cal_idx)}, test={len(y_l)}) ===", flush=True)

    for m_name in ["lgbm", "xgb"]:
        # Fit base model + OOF Platt + OOF race×age multical STRICTLY inside fit_idx!
        oof_raw = cross_val_predict(make_pipe(m_name), X_dev.iloc[fit_idx], y_dev[fit_idx], cv=cv_in, method="predict_proba", n_jobs=1)[:, 1]
        oof_logits = clip_logit(oof_raw)
        a0, b0 = fit_global_platt(oof_logits, y_dev[fit_idx])

        pipe_f = make_pipe(m_name).fit(X_dev.iloc[fit_idx], y_dev[fit_idx])
        cal_logits = clip_logit(pipe_f.predict_proba(X_dev.iloc[cal_idx])[:, 1])
        te_logits = clip_logit(pipe_f.predict_proba(X_l)[:, 1])

        p_cal_g = sigmoid(a0 * cal_logits + b0)
        p_te_g = sigmoid(a0 * te_logits + b0)

        _, p_cal_mc, _ = fit_apply_multical(oof_logits, y_dev[fit_idx], ra_dev[fit_idx], cal_logits, ra_dev[cal_idx], l2_penalty=10.0)
        _, p_te_mc, _ = fit_apply_multical(oof_logits, y_dev[fit_idx], ra_dev[fit_idx], te_logits, ra_l, l2_penalty=10.0)

        y_cal = y_dev[cal_idx]
        ab_cal = ab_dev[cal_idx]
        rc_cal = race_dev[cal_idx]

        details_json["models"][m_name] = {}
        print(f"\n--- Model: {m_name} @ 90% nominal coverage ---", flush=True)

        for alpha in ALPHAS:
            nom = round(1.0 - alpha, 2)
            # 1. Marginal split conformal
            s_marg_cal = np.where(y_cal == 1, 1.0 - p_cal_g, p_cal_g)
            q_marg = finite_q(s_marg_cal, alpha)
            in0_m, in1_m = p_te_g <= q_marg, (1.0 - p_te_g) <= q_marg

            # 2. Class-conditional Mondrian
            q0_c = finite_q(p_cal_g[y_cal == 0], alpha)
            q1_c = finite_q(1.0 - p_cal_g[y_cal == 1], alpha)
            in0_c, in1_c = p_te_g <= q0_c, (1.0 - p_te_g) <= q1_c

            # 3. Age×Class Group-Conditional Mondrian
            q0_a, q1_a = fit_group_quantiles(y_cal, p_cal_g, ab_cal, alpha, min_group_n=25)
            in0_a = p_te_g <= np.array([q0_a[str(g)] for g in ab_l])
            in1_a = (1.0 - p_te_g) <= np.array([q1_a[str(g)] for g in ab_l])

            # 4. Multicalibrated + Age×Class GC-MCP
            q0_ma, q1_ma = fit_group_quantiles(y_cal, p_cal_mc, ab_cal, alpha, min_group_n=25)
            in0_ma = p_te_mc <= np.array([q0_ma[str(g)] for g in ab_l])
            in1_ma = (1.0 - p_te_mc) <= np.array([q1_ma[str(g)] for g in ab_l])

            # 5. Race×Class Shrunk GC-MCP
            q0_r, q1_r = fit_group_quantiles(y_cal, p_cal_g, rc_cal, alpha, min_group_n=25)
            in0_r = p_te_g <= np.array([q0_r[str(g)] for g in race_l])
            in1_r = (1.0 - p_te_g) <= np.array([q1_r[str(g)] for g in race_l])

            methods = [
                ("marginal_split_cp", p_te_g, in0_m, in1_m),
                ("class_mondrian_cp", p_te_g, in0_c, in1_c),
                ("age_class_gc_mcp", p_te_g, in0_a, in1_a),
                ("multical_plus_age_class_gc_mcp", p_te_mc, in0_ma, in1_ma),
                ("race_class_gc_mcp", p_te_g, in0_r, in1_r),
            ]
            for meth_name, p_arr, i0, i1 in methods:
                summ, srows = predict_sets_and_eval(y_l, p_arr, i0, i1, ab_l, race_l, nom)
                summary_rows.append({"model": m_name, "method": meth_name, "nominal_coverage": nom, **summ})
                if nom == 0.90:
                    details_json["models"][m_name][meth_name] = {"summary": summ, "subgroups": srows}
                    for sr in srows:
                        sub_rows_90.append({"model": m_name, "method": meth_name, "nominal_coverage": nom, **sr})
                    age_18 = next(s["class1_ckd_coverage"] for s in srows if s["subgroup"] == "18-44")
                    print(
                        f"  {meth_name:32s} | Cov1={summ['class1_ckd_coverage']:.3f} "
                        f"| 18-44={age_18:.3f} | WorstAge={summ['worst_age_ckd_coverage']:.3f} "
                        f"| WorstRace={summ['worst_race_ckd_coverage']:.3f} | Size={summ['avg_set_size']:.3f} "
                        f"| Neg={summ['pct_conf_neg_0']:4.1f}% (NPV={summ['npv_inside_conf_neg']:.3f})",
                        flush=True,
                    )

    details_json["summary_rows"] = summary_rows
    (RESULTS_DIR / "exp9_gc_conformal.json").write_text(json.dumps(details_json, indent=2), encoding="utf-8")
    pd.DataFrame(summary_rows).to_csv(RESULTS_DIR / "exp9_gc_conformal_summary.csv", index=False)
    pd.DataFrame(sub_rows_90).to_csv(RESULTS_DIR / "exp9_gc_conformal_subgroups.csv", index=False)
    print("\nSaved all Experiment 9 results cleanly!", flush=True)


if __name__ == "__main__":
    main()
