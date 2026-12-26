"""Experiment 5: Class-Conditional (Mondrian) Split Conformal Prediction & Selective Referral.

Part A — Temporal External Validation (NHANES 2013-2018 -> blind NHANES 2021-2023):
  - Stratified 80/20 split of NHANES 2013-2018 into fit_train / cal_holdout
  - Compare raw_platt vs smote vs ro_tl for XGBoost and LightGBM
  - Nominal coverages 1-alpha in {0.80, 0.85, 0.90, 0.95}
  - Subgroup Class-1 (CKD) coverage audit at 1-alpha = 0.90

Part B — Cross-Continent Conformal Prediction on UAE Tawam (20 repeated splits):
  - 15% adapt / 15% conformal cal / 70% blind holdout on Tawam
  - Zero-shot US quantiles vs Regularized Stacking Transfer + Target Mondrian calibration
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
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from harmonize import TIER1_COMMON_FEATURES  # noqa: E402
from metrics_utils import clip_logit  # noqa: E402

warnings.filterwarnings("ignore")

PROC_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42
ALPHAS = [0.20, 0.15, 0.10, 0.05]
N_SPLITS_TAWAM = 20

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


def make_estimator(model_name: str, treatment: str):
    base_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", make_base_clf(model_name)),
    ])
    if treatment == "raw_platt":
        cv_in = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        return CalibratedClassifierCV(estimator=base_pipe, method="sigmoid", cv=cv_in)
    if treatment == "smote":
        return ImbPipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("smote", SMOTE(random_state=SEED)),
            ("clf", make_base_clf(model_name)),
        ])
    if treatment == "ro_tl":
        return ImbPipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("ro", RandomOverSampler(random_state=SEED)),
            ("tl", TomekLinks(sampling_strategy="all")),
            ("clf", make_base_clf(model_name)),
        ])
    raise ValueError(treatment)


def mondrian_quantiles(y_cal: np.ndarray, p_cal: np.ndarray, alpha: float) -> tuple[float, float]:
    """Finite-sample class-conditional nonconformity quantiles (q0, q1)."""
    s0 = p_cal[y_cal == 0]
    s1 = 1.0 - p_cal[y_cal == 1]
    n0, n1 = len(s0), len(s1)
    lvl0 = min(1.0, float(np.ceil((n0 + 1) * (1.0 - alpha)) / n0))
    lvl1 = min(1.0, float(np.ceil((n1 + 1) * (1.0 - alpha)) / n1))
    q0 = float(np.quantile(s0, lvl0, method="higher"))
    q1 = float(np.quantile(s1, lvl1, method="higher"))
    return q0, q1


def eval_conformal_sets(y_true: np.ndarray, p_test: np.ndarray, q0: float, q1: float) -> dict:
    in_0 = p_test <= q0
    in_1 = (1.0 - p_test) <= q1
    set_size = in_0.astype(int) + in_1.astype(int)

    empty = set_size == 0
    only_0 = in_0 & (~in_1)
    only_1 = in_1 & (~in_0)
    both = in_0 & in_1

    marg_cov = float(np.mean(np.where(y_true == 1, in_1, in_0)))
    cov_1 = float(np.mean(in_1[y_true == 1])) if np.any(y_true == 1) else float("nan")
    cov_0 = float(np.mean(in_0[y_true == 0])) if np.any(y_true == 0) else float("nan")
    npv_c0 = float(np.mean(y_true[only_0] == 0)) if np.any(only_0) else float("nan")
    ppv_c1 = float(np.mean(y_true[only_1] == 1)) if np.any(only_1) else float("nan")
    return {
        "q0": round(q0, 4),
        "q1": round(q1, 4),
        "marginal_coverage": round(marg_cov, 4),
        "class1_ckd_coverage": round(cov_1, 4),
        "class0_nonckd_coverage": round(cov_0, 4),
        "avg_set_size": round(float(np.mean(set_size)), 4),
        "pct_empty": round(float(100.0 * np.mean(empty)), 2),
        "pct_conf_neg_0": round(float(100.0 * np.mean(only_0)), 2),
        "pct_conf_pos_1": round(float(100.0 * np.mean(only_1)), 2),
        "pct_indeterminate_refer": round(float(100.0 * np.mean(both)), 2),
        "npv_inside_conf_neg": round(npv_c0, 4) if np.isfinite(npv_c0) else float("nan"),
        "ppv_inside_conf_pos": round(ppv_c1, 4) if np.isfinite(ppv_c1) else float("nan"),
    }


def main() -> None:
    nh_dev = pd.read_csv(PROC_DIR / "nhanes_dev_2013_2018.csv")
    nh_l = pd.read_csv(PROC_DIR / "nhanes_2021_2023.csv")
    tawam = pd.read_csv(PROC_DIR / "tawam_uae.csv")

    X_dev = nh_dev[TIER1_COMMON_FEATURES]
    y_dev = nh_dev["ckd_kdigo"].values
    X_l = nh_l[TIER1_COMMON_FEATURES]
    y_l = nh_l["ckd_kdigo"].values

    # Stratified 80/20 split of NHANES 2013-2018 into fit_train / cal_holdout
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    fit_idx, cal_idx = next(sss.split(X_dev, y_dev))
    X_fit, y_fit = X_dev.iloc[fit_idx], y_dev[fit_idx]
    X_cal, y_cal = X_dev.iloc[cal_idx], y_dev[cal_idx]

    print(
        f"=== Experiment 5 Part A: Mondrian Conformal Prediction "
        f"(fit={len(y_fit)}, cal={len(y_cal)}, blind test={len(y_l)}) ===",
        flush=True,
    )
    nhanes_rows = []
    subgroup_cov_90: dict = {}

    for m_name in ["xgb", "lgbm"]:
        for tr_name in ["raw_platt", "smote", "ro_tl"]:
            est = make_estimator(m_name, tr_name)
            est.fit(X_fit, y_fit)
            p_cal = est.predict_proba(X_cal)[:, 1]
            p_te = est.predict_proba(X_l)[:, 1]
            for alpha in ALPHAS:
                q0, q1 = mondrian_quantiles(y_cal, p_cal, alpha)
                ev = eval_conformal_sets(y_l, p_te, q0, q1)
                row = {
                    "model": m_name,
                    "treatment": tr_name,
                    "alpha": alpha,
                    "nominal_coverage": round(1.0 - alpha, 2),
                    **ev,
                }
                nhanes_rows.append(row)
                if alpha == 0.10:
                    print(
                        f"  {m_name}__{tr_name:9s} @90% | Cov1={ev['class1_ckd_coverage']:.4f} "
                        f"| Cov0={ev['class0_nonckd_coverage']:.4f} | Size={ev['avg_set_size']:.4f} "
                        f"| Neg={ev['pct_conf_neg_0']:5.1f}% (NPV={ev['npv_inside_conf_neg']:.3f}) "
                        f"| Pos={ev['pct_conf_pos_1']:4.1f}% | Refer={ev['pct_indeterminate_refer']:5.1f}%",
                        flush=True,
                    )
                    # Subgroup Class-1 coverage at 90% nominal for raw_platt
                    if tr_name == "raw_platt":
                        in_1 = (1.0 - p_te) <= q1
                        in_0 = p_te <= q0
                        both = in_0 & in_1
                        groups = {
                            "Sex": np.where(nh_l["sex_female"].values == 1, "Female", "Male"),
                            "Age Band": np.where(nh_l["age"].values < 45, "18-44", np.where(nh_l["age"].values < 65, "45-64", "65+")),
                            "Race/Ethnicity": pd.Series(nh_l["race_eth_code"].values).map(RACE_LABELS).fillna("Missing").values,
                        }
                        sub_dict = {}
                        for g_name, g_vals in groups.items():
                            sub_dict[g_name] = {}
                            for lv in sorted(set(g_vals)):
                                if lv == "Missing":
                                    continue
                                mg = g_vals == lv
                                if mg.sum() < 50:
                                    continue
                                mg_pos = mg & (y_l == 1)
                                sub_dict[g_name][str(lv)] = {
                                    "n": int(mg.sum()),
                                    "n_pos": int(mg_pos.sum()),
                                    "class1_coverage": round(float(np.mean(in_1[mg_pos])), 4) if mg_pos.any() else float("nan"),
                                    "pct_refer": round(float(100.0 * np.mean(both[mg])), 2),
                                }
                        subgroup_cov_90[m_name] = sub_dict

    # ------------------------------------------------------------------
    # PART B: Cross-Continent Conformal Prediction on UAE Tawam (20 splits)
    # ------------------------------------------------------------------
    print(f"\n=== Experiment 5 Part B: UAE Tawam Cross-Continent Conformal ({N_SPLITS_TAWAM} splits, 15/15/70, 90% nominal) ===", flush=True)
    y_dev_s35 = nh_dev["ckd_stage35"].values
    X_tw = tawam[TIER1_COMMON_FEATURES]
    y_tw = tawam["event_ckd35"].values

    tawam_rows = []
    tawam_details: dict = {}
    alpha_tw = 0.10

    for m_name in ["lgbm"]:
        # Fit source model on 80% of NHANES_DEV (stage35) and US conformal quantiles on 20%
        sss_s = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
        s_fit_idx, s_cal_idx = next(sss_s.split(X_dev, y_dev_s35))
        src_est = make_estimator(m_name, "raw_platt")
        src_est.fit(X_dev.iloc[s_fit_idx], y_dev_s35[s_fit_idx])
        p_src_cal = src_est.predict_proba(X_dev.iloc[s_cal_idx])[:, 1]
        q0_us, q1_us = mondrian_quantiles(y_dev_s35[s_cal_idx], p_src_cal, alpha_tw)

        p_tw_zs = src_est.predict_proba(X_tw)[:, 1]
        l_tw_zs = clip_logit(p_tw_zs)

        sss_tw = StratifiedShuffleSplit(n_splits=N_SPLITS_TAWAM, train_size=0.30, random_state=SEED)
        recs_zs, recs_tr = [], []
        for sp_i, (dev_idx, ho_idx) in enumerate(sss_tw.split(X_tw, y_tw)):
            # Cleanly split 30% target dev into 15% adapt / 15% conformal cal
            sss_in = StratifiedShuffleSplit(n_splits=1, train_size=0.50, random_state=SEED + sp_i)
            ad_rel, cal_rel = next(sss_in.split(X_tw.iloc[dev_idx], y_tw[dev_idx]))
            ad_idx = dev_idx[ad_rel]
            c_idx = dev_idx[cal_rel]

            # 1. Zero-shot US model + US conformal quantiles
            recs_zs.append(eval_conformal_sets(y_tw[ho_idx], p_tw_zs[ho_idx], q0_us, q1_us))

            # 2. Regularized stacking transfer (on 15% adapt) + Target Mondrian (on 15% cal)
            imp = SimpleImputer(strategy="median")
            scl = StandardScaler()
            X_ad_sc = scl.fit_transform(imp.fit_transform(X_tw.iloc[ad_idx]))
            X_c_sc = scl.transform(imp.transform(X_tw.iloc[c_idx]))
            X_ho_sc = scl.transform(imp.transform(X_tw.iloc[ho_idx]))

            Z_ad = np.column_stack([l_tw_zs[ad_idx], X_ad_sc])
            Z_c = np.column_stack([l_tw_zs[c_idx], X_c_sc])
            Z_ho = np.column_stack([l_tw_zs[ho_idx], X_ho_sc])

            stack_lr = LogisticRegression(C=0.1, max_iter=1000, random_state=SEED)
            stack_lr.fit(Z_ad, y_tw[ad_idx])
            p_c = stack_lr.predict_proba(Z_c)[:, 1]
            p_ho = stack_lr.predict_proba(Z_ho)[:, 1]
            q0_t, q1_t = mondrian_quantiles(y_tw[c_idx], p_c, alpha_tw)
            recs_tr.append(eval_conformal_sets(y_tw[ho_idx], p_ho, q0_t, q1_t))

        track = ["marginal_coverage", "class1_ckd_coverage", "class0_nonckd_coverage", "avg_set_size", "pct_conf_neg_0", "pct_conf_pos_1", "pct_indeterminate_refer", "npv_inside_conf_neg"]
        tawam_details[m_name] = {}
        for s_name, recs in [("zero_shot_us_quantiles", recs_zs), ("transfer_plus_target_mondrian", recs_tr)]:
            agg = {}
            for k in track:
                v = np.array([r[k] for r in recs], dtype=float)
                agg[k] = {"mean": round(float(np.nanmean(v)), 4), "std": round(float(np.nanstd(v, ddof=1)), 4)}
            tawam_details[m_name][s_name] = {"summary": agg, "splits": recs}
            tawam_rows.append({
                "model": m_name,
                "strategy": s_name,
                "nominal_coverage": 0.90,
                **{f"{k}_mean": agg[k]["mean"] for k in track},
                **{f"{k}_std": agg[k]["std"] for k in track},
            })
            print(
                f"  {s_name:30s} | Cov1={agg['class1_ckd_coverage']['mean']:.3f}±{agg['class1_ckd_coverage']['std']:.3f} "
                f"| Cov0={agg['class0_nonckd_coverage']['mean']:.3f}±{agg['class0_nonckd_coverage']['std']:.3f} "
                f"| Size={agg['avg_set_size']['mean']:.3f}±{agg['avg_set_size']['std']:.3f} "
                f"| Refer={agg['pct_indeterminate_refer']['mean']:.1f}%",
                flush=True,
            )

    out_json = {
        "seed": SEED,
        "alphas": ALPHAS,
        "nhanes_fit_n": int(len(y_fit)),
        "nhanes_cal_n": int(len(y_cal)),
        "nhanes_test_n": int(len(y_l)),
        "nhanes_conformal_results": nhanes_rows,
        "nhanes_subgroup_coverage_90": subgroup_cov_90,
        "tawam_conformal_results": tawam_details,
    }
    (RESULTS_DIR / "exp5_conformal_uncertainty.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    pd.DataFrame(nhanes_rows).to_csv(RESULTS_DIR / "exp5_conformal_nhanes.csv", index=False)
    pd.DataFrame(tawam_rows).to_csv(RESULTS_DIR / "exp5_conformal_tawam.csv", index=False)
    print("\nSaved all Experiment 5 results cleanly!", flush=True)


if __name__ == "__main__":
    main()
