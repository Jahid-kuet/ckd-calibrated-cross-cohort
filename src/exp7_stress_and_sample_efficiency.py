"""Experiment 7: Target adaptation sample-efficiency curve + missing-lab &
measurement-noise stress tests for low-resource clinic deployment.

Part A — UAE Tawam sample-efficiency curve (n_adapt in {25, 50, 75, 100, 150}, 20 splits each)
Part B — Missing-lab MCAR stress test on blind NHANES 2021-2023 (drop hba1c & total_chol_mmol)
Part C — Low-cost clinic measurement-noise stress test (0x, 1x, 2x, 3x Gaussian perturbation)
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
from sklearn.calibration import CalibratedClassifierCV
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from harmonize import TIER1_COMMON_FEATURES  # noqa: E402
from metrics_utils import clip_logit, evaluate_at_threshold, sigmoid  # noqa: E402

warnings.filterwarnings("ignore")

PROC_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42
BAYES_5 = 1.0 / 6.0


def fit_intercept_only(logits: np.ndarray, y: np.ndarray) -> float:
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


def make_lgbm(seed: int = SEED) -> LGBMClassifier:
    return LGBMClassifier(
        n_estimators=200, max_depth=3, num_leaves=7, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=2.0,
        random_state=seed, n_jobs=1, verbose=-1,
    )


def make_xgb(seed: int = SEED) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=2.0,
        eval_metric="logloss", random_state=seed, n_jobs=1,
    )


def main() -> None:
    nh_dev = pd.read_csv(PROC_DIR / "nhanes_dev_2013_2018.csv")
    nh_l = pd.read_csv(PROC_DIR / "nhanes_2021_2023.csv")
    tawam = pd.read_csv(PROC_DIR / "tawam_uae.csv")
    cv_in = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # ------------------------------------------------------------------
    # PART A: UAE Tawam Sample-Efficiency Curve (n_adapt = 25..150)
    # ------------------------------------------------------------------
    print("=== Experiment 7 Part A: UAE Tawam Sample-Efficiency Curve ===", flush=True)
    X_src_df = nh_dev[TIER1_COMMON_FEATURES]
    y_src_s35 = nh_dev["ckd_stage35"].values
    X_tw_df = tawam[TIER1_COMMON_FEATURES]
    y_tw = tawam["event_ckd35"].values

    src_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", make_lgbm()),
    ])
    src_cal = CalibratedClassifierCV(estimator=src_pipe, method="sigmoid", cv=cv_in)
    src_cal.fit(X_src_df, y_src_s35)
    p_tw_zs = src_cal.predict_proba(X_tw_df)[:, 1]
    l_tw_zs = clip_logit(p_tw_zs)

    sample_sizes = [25, 50, 75, 100, 150]
    strategies = ["zero_shot_source", "intercept_recal", "platt_recal", "regularized_stacking_transfer", "mumu_retrain_ro_tl"]
    eff_rows = []

    for n_ad in sample_sizes:
        sss = StratifiedShuffleSplit(n_splits=20, train_size=n_ad, random_state=SEED + n_ad)
        per_s: dict[str, list[dict]] = {s: [] for s in strategies}
        for sp_i, (ad_idx, ho_idx) in enumerate(sss.split(X_tw_df, y_tw)):
            X_ad, y_ad = X_tw_df.iloc[ad_idx], y_tw[ad_idx]
            X_ho, y_ho = X_tw_df.iloc[ho_idx], y_tw[ho_idx]
            l_ad, l_ho = l_tw_zs[ad_idx], l_tw_zs[ho_idx]

            per_s["zero_shot_source"].append(evaluate_at_threshold(y_ho, p_tw_zs[ho_idx], BAYES_5))

            a_int = fit_intercept_only(l_ad, y_ad)
            per_s["intercept_recal"].append(evaluate_at_threshold(y_ho, sigmoid(l_ho + a_int), BAYES_5))

            pl = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
            pl.fit(l_ad.reshape(-1, 1), y_ad)
            per_s["platt_recal"].append(evaluate_at_threshold(y_ho, pl.predict_proba(l_ho.reshape(-1, 1))[:, 1], BAYES_5))

            imp = SimpleImputer(strategy="median")
            scl = StandardScaler()
            X_ad_sc = scl.fit_transform(imp.fit_transform(X_ad))
            X_ho_sc = scl.transform(imp.transform(X_ho))
            st_lr = LogisticRegression(C=0.1, max_iter=1000, random_state=SEED)
            st_lr.fit(np.column_stack([l_ad, X_ad_sc]), y_ad)
            per_s["regularized_stacking_transfer"].append(
                evaluate_at_threshold(y_ho, st_lr.predict_proba(np.column_stack([l_ho, X_ho_sc]))[:, 1], BAYES_5)
            )

            mumu = ImbPipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("ro", RandomOverSampler(random_state=SEED + sp_i)),
                ("tl", TomekLinks(sampling_strategy="all")),
                ("clf", make_lgbm(SEED + sp_i)),
            ])
            mumu.fit(X_ad, y_ad)
            per_s["mumu_retrain_ro_tl"].append(evaluate_at_threshold(y_ho, mumu.predict_proba(X_ho)[:, 1], BAYES_5))

        for s in strategies:
            recs = per_s[s]
            row = {"n_adapt": n_ad, "strategy": s}
            for met in ["roc_auc", "pr_auc", "brier", "ece_10q", "balanced_accuracy"]:
                v = np.array([r[met] for r in recs], dtype=float)
                row[f"{met}_mean"] = round(float(np.nanmean(v)), 4)
                row[f"{met}_std"] = round(float(np.nanstd(v, ddof=1)), 4)
            eff_rows.append(row)
        print(
            f"  n_adapt={n_ad:3d} | Stack AUC={eff_rows[-2]['roc_auc_mean']:.4f} (ECE={eff_rows[-2]['ece_10q_mean']:.4f}) "
            f"| Mumu AUC={eff_rows[-1]['roc_auc_mean']:.4f} (ECE={eff_rows[-1]['ece_10q_mean']:.4f}) "
            f"| IntRecal ECE={eff_rows[-4]['ece_10q_mean']:.4f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # PART B: Missing-Lab MCAR Stress Test on Blind NHANES 2021-2023
    # ------------------------------------------------------------------
    print("\n=== Experiment 7 Part B: Missing-Lab Stress Test (masking hba1c & total_chol_mmol) ===", flush=True)
    y_dev_k = nh_dev["ckd_kdigo"].values
    X_l_base = nh_l[TIER1_COMMON_FEATURES].copy()
    y_l = nh_l["ckd_kdigo"].values

    miss_models = {
        "xgb_median": CalibratedClassifierCV(
            Pipeline([("imp", SimpleImputer(strategy="median")), ("scl", StandardScaler()), ("clf", make_xgb())]),
            method="sigmoid", cv=cv_in,
        ),
        "xgb_mice_ind": CalibratedClassifierCV(
            Pipeline([
                ("imp", IterativeImputer(max_iter=10, random_state=SEED, add_indicator=True)),
                ("scl", StandardScaler()),
                ("clf", make_xgb()),
            ]),
            method="sigmoid", cv=cv_in,
        ),
        "lgbm_native_nan": CalibratedClassifierCV(
            make_lgbm(),
            method="sigmoid", cv=cv_in,
        ),
    }
    for m_k, est in miss_models.items():
        est.fit(X_src_df, y_dev_k)

    rates = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    miss_rows = []
    for rate in rates:
        for m_k, est in miss_models.items():
            aucs, pras, briers, eces = [], [], [], []
            n_seeds = 1 if rate in (0.0, 1.0) else 5
            for si in range(n_seeds):
                rng = np.random.default_rng(SEED + si * 100 + int(rate * 10))
                Xm = X_l_base.copy()
                if rate > 0.0:
                    for col in ["hba1c", "total_chol_mmol"]:
                        mask = rng.random(len(Xm)) < rate
                        Xm.loc[mask, col] = np.nan
                p = est.predict_proba(Xm)[:, 1]
                ev = evaluate_at_threshold(y_l, p, BAYES_5)
                aucs.append(ev["roc_auc"])
                pras.append(ev["pr_auc"])
                briers.append(ev["brier"])
                eces.append(ev["ece_10q"])
            miss_rows.append({
                "model": m_k,
                "mask_rate": rate,
                "roc_auc_mean": round(float(np.mean(aucs)), 4),
                "roc_auc_std": round(float(np.std(aucs, ddof=1)) if n_seeds > 1 else 0.0, 4),
                "pr_auc_mean": round(float(np.mean(pras)), 4),
                "brier_mean": round(float(np.mean(briers)), 4),
                "ece_10q_mean": round(float(np.mean(eces)), 4),
            })
        r_slice = [r for r in miss_rows if r["mask_rate"] == rate]
        print(
            f"  mask={int(rate*100):3d}% | "
            + " | ".join(f"{r['model']}: AUC={r['roc_auc_mean']:.4f}, ECE={r['ece_10q_mean']:.4f}" for r in r_slice),
            flush=True,
        )

    # ------------------------------------------------------------------
    # PART C: Low-Cost Clinic Measurement-Noise Stress Test
    # ------------------------------------------------------------------
    print("\n=== Experiment 7 Part C: Measurement-Noise Stress Test (0x, 1x, 2x, 3x) ===", flush=True)
    noise_base = {"sbp": 5.0, "dbp": 3.0, "bmi": 0.5, "hba1c": 0.2, "total_chol_mmol": 0.2}
    noise_models = {
        "logreg_platt": CalibratedClassifierCV(
            Pipeline([("imp", SimpleImputer(strategy="median")), ("scl", StandardScaler()), ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=SEED))]),
            method="sigmoid", cv=cv_in,
        ),
        "xgb_platt": miss_models["xgb_median"],
        "lgbm_platt": CalibratedClassifierCV(
            Pipeline([("imp", SimpleImputer(strategy="median")), ("scl", StandardScaler()), ("clf", make_lgbm())]),
            method="sigmoid", cv=cv_in,
        ),
    }
    noise_models["logreg_platt"].fit(X_src_df, y_dev_k)
    noise_models["lgbm_platt"].fit(X_src_df, y_dev_k)

    noise_rows = []
    for mult, lvl in [(0.0, "clean_0x"), (1.0, "mild_1x"), (2.0, "moderate_2x"), (3.0, "severe_3x")]:
        for m_k, est in noise_models.items():
            aucs, pras, briers, eces = [], [], [], []
            n_seeds = 1 if mult == 0.0 else 5
            for si in range(n_seeds):
                rng = np.random.default_rng(SEED + si * 200 + int(mult * 10))
                Xn = X_l_base.copy()
                if mult > 0.0:
                    for col, sig in noise_base.items():
                        vals = Xn[col].to_numpy(dtype=float, copy=True)
                        valid = np.isfinite(vals)
                        vals[valid] = vals[valid] + rng.normal(0.0, sig * mult, size=int(valid.sum()))
                        Xn[col] = vals
                p = est.predict_proba(Xn)[:, 1]
                ev = evaluate_at_threshold(y_l, p, BAYES_5)
                aucs.append(ev["roc_auc"])
                pras.append(ev["pr_auc"])
                briers.append(ev["brier"])
                eces.append(ev["ece_10q"])
            noise_rows.append({
                "model": m_k,
                "noise_level": lvl,
                "noise_mult": mult,
                "roc_auc_mean": round(float(np.mean(aucs)), 4),
                "roc_auc_std": round(float(np.std(aucs, ddof=1)) if n_seeds > 1 else 0.0, 4),
                "pr_auc_mean": round(float(np.mean(pras)), 4),
                "brier_mean": round(float(np.mean(briers)), 4),
                "ece_10q_mean": round(float(np.mean(eces)), 4),
            })
        n_slice = [r for r in noise_rows if r["noise_level"] == lvl]
        print(
            f"  {lvl:11s} | "
            + " | ".join(f"{r['model']}: AUC={r['roc_auc_mean']:.4f}, ECE={r['ece_10q_mean']:.4f}" for r in n_slice),
            flush=True,
        )

    out_json = {
        "seed": SEED,
        "noise_1x_sigma": noise_base,
        "tawam_sample_efficiency": eff_rows,
        "missing_lab_stress": miss_rows,
        "measurement_noise_stress": noise_rows,
    }
    (RESULTS_DIR / "exp7_stress_and_efficiency.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    pd.DataFrame(eff_rows).to_csv(RESULTS_DIR / "exp7_tawam_sample_efficiency.csv", index=False)
    pd.DataFrame(miss_rows).to_csv(RESULTS_DIR / "exp7_missing_lab_stress.csv", index=False)
    pd.DataFrame(noise_rows).to_csv(RESULTS_DIR / "exp7_noise_stress.csv", index=False)
    print("\nSaved all Experiment 7 results cleanly!", flush=True)


if __name__ == "__main__":
    main()
