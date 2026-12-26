"""Experiment 3: Quantitative XAI rank stability & subgroup fairness/calibration audit.

Part A — XAI Stability (30 stratified bootstrap resamples of NHANES 2017-18, evaluated on NHANES 2021-23):
  - LightGBM under raw, smote, ro_tl
  - Exact TreeSHAP mean(|SHAP|) + Permutation Importance (PR-AUC drop)
  - Pairwise Spearman rho across 435 pairs + Top-5 Jaccard + SHAP-vs-PIA Spearman rho
  - Cross-cohort SHAP ranking Spearman rho: NHANES_J vs NHANES_L vs UAE Tawam

Part B — Subgroup Fairness & Calibration Audit on blind NHANES 2021-2023 (n=5,516):
  - Uses best raw_platt model predictions from results/exp1_nhanes_l_predictions.csv
  - Stratified by Sex, Age band (18-44, 45-64, 65+), Diabetes history, and Race/Ethnicity (RIDRETH3)
"""

from __future__ import annotations

import itertools
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.under_sampling import TomekLinks
from lightgbm import LGBMClassifier
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from harmonize import TIER1_COMMON_FEATURES  # noqa: E402
from metrics_utils import evaluate_at_threshold  # noqa: E402

warnings.filterwarnings("ignore")

PROC_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42
N_BOOT = 30

RACE_LABELS = {
    1.0: "Mexican American",
    2.0: "Other Hispanic",
    3.0: "Non-Hispanic White",
    4.0: "Non-Hispanic Black",
    6.0: "Non-Hispanic Asian",
    7.0: "Other/Multi-Racial",
}


def make_lgbm(seed: int) -> LGBMClassifier:
    return LGBMClassifier(
        n_estimators=200,
        max_depth=3,
        num_leaves=7,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=2.0,
        random_state=seed,
        n_jobs=1,
        verbose=-1,
    )


def shap_global_importance(clf: LGBMClassifier, X_mat: np.ndarray) -> np.ndarray:
    explainer = shap.TreeExplainer(clf)
    sv = explainer.shap_values(X_mat)
    if isinstance(sv, list):
        sv_pos = sv[1]
    elif sv.ndim == 3:
        sv_pos = sv[:, :, 1]
    else:
        sv_pos = sv
    return np.mean(np.abs(sv_pos), axis=0)


def pairwise_stability(mat: np.ndarray, top_k: int = 5) -> dict[str, float]:
    """mat shape: (n_runs, n_features)."""
    rhos = []
    jaccards = []
    n_runs = mat.shape[0]
    top_sets = [set(np.argsort(mat[i])[::-1][:top_k]) for i in range(n_runs)]
    for i, j in itertools.combinations(range(n_runs), 2):
        rho, _ = spearmanr(mat[i], mat[j])
        rhos.append(rho)
        inter = len(top_sets[i] & top_sets[j])
        union = len(top_sets[i] | top_sets[j])
        jaccards.append(inter / union if union > 0 else 1.0)
    return {
        "spearman_mean": round(float(np.mean(rhos)), 4),
        "spearman_std": round(float(np.std(rhos, ddof=1)), 4),
        "spearman_min": round(float(np.min(rhos)), 4),
        "top5_jaccard_mean": round(float(np.mean(jaccards)), 4),
        "top5_jaccard_std": round(float(np.std(jaccards, ddof=1)), 4),
    }


def main() -> None:
    nh_j = pd.read_csv(PROC_DIR / "nhanes_2017_2018.csv")
    nh_l = pd.read_csv(PROC_DIR / "nhanes_2021_2023.csv")
    tawam = pd.read_csv(PROC_DIR / "tawam_uae.csv")
    exp1 = json.loads((RESULTS_DIR / "exp1_temporal_benchmark.json").read_text(encoding="utf-8"))
    pred_df = pd.read_csv(RESULTS_DIR / "exp1_nhanes_l_predictions.csv")

    X_tr_raw = nh_j[TIER1_COMMON_FEATURES].values
    y_tr = nh_j["ckd_kdigo"].values
    X_te_raw = nh_l[TIER1_COMMON_FEATURES].values
    y_te = nh_l["ckd_kdigo"].values

    # Preprocess fixed evaluation matrices using NHANES_J scaler/imputer (no leakage)
    imp = SimpleImputer(strategy="median")
    scl = StandardScaler()
    X_tr_sc = scl.fit_transform(imp.fit_transform(X_tr_raw))
    X_te_sc = scl.transform(imp.transform(X_te_raw))
    X_tw_sc = scl.transform(imp.transform(tawam[TIER1_COMMON_FEATURES].values))

    # Subsample 1,500 rows for fast exact PIA across 30 bootstrap resamples (fixed seed)
    rng_eval = np.random.default_rng(SEED)
    eval_idx = rng_eval.choice(len(y_te), size=min(1500, len(y_te)), replace=False)
    X_te_sub = X_te_sc[eval_idx]
    y_te_sub = y_te[eval_idx]

    print(f"=== Part A: XAI Rank Stability ({N_BOOT} bootstrap resamples, LightGBM) ===", flush=True)
    xai_summary: dict = {}
    ranking_rows = []
    pos_idx = np.where(y_tr == 1)[0]
    neg_idx = np.where(y_tr == 0)[0]

    for strategy in ["raw", "smote", "ro_tl"]:
        rng = np.random.default_rng(SEED)
        shap_mat = np.zeros((N_BOOT, len(TIER1_COMMON_FEATURES)))
        pia_mat = np.zeros((N_BOOT, len(TIER1_COMMON_FEATURES)))
        shap_pia_rhos = []

        for b in range(N_BOOT):
            b_idx = np.concatenate([
                rng.choice(pos_idx, size=len(pos_idx), replace=True),
                rng.choice(neg_idx, size=len(neg_idx), replace=True),
            ])
            Xb, yb = X_tr_sc[b_idx], y_tr[b_idx]
            if strategy == "smote":
                Xb, yb = SMOTE(random_state=SEED + b).fit_resample(Xb, yb)
            elif strategy == "ro_tl":
                Xb, yb = RandomOverSampler(random_state=SEED + b).fit_resample(Xb, yb)
                Xb, yb = TomekLinks(sampling_strategy="all").fit_resample(Xb, yb)

            clf = make_lgbm(SEED + b)
            clf.fit(Xb, yb)
            sv_imp = shap_global_importance(clf, X_te_sub)
            pi = permutation_importance(
                clf, X_te_sub, y_te_sub, scoring="average_precision", n_repeats=3, random_state=SEED + b, n_jobs=1
            )
            shap_mat[b] = sv_imp
            pia_mat[b] = pi.importances_mean
            rho_sp, _ = spearmanr(sv_imp, pi.importances_mean)
            shap_pia_rhos.append(rho_sp)

        st_shap = pairwise_stability(shap_mat, top_k=5)
        st_pia = pairwise_stability(pia_mat, top_k=5)
        mean_shap = shap_mat.mean(axis=0)
        std_shap = shap_mat.std(axis=0, ddof=1)
        mean_pia = pia_mat.mean(axis=0)

        xai_summary[strategy] = {
            "shap_pairwise_stability": st_shap,
            "pia_pairwise_stability": st_pia,
            "shap_vs_pia_spearman_mean": round(float(np.mean(shap_pia_rhos)), 4),
            "shap_vs_pia_spearman_std": round(float(np.std(shap_pia_rhos, ddof=1)), 4),
            "mean_abs_shap": {f: round(float(mean_shap[i]), 5) for i, f in enumerate(TIER1_COMMON_FEATURES)},
            "std_abs_shap": {f: round(float(std_shap[i]), 5) for i, f in enumerate(TIER1_COMMON_FEATURES)},
            "mean_pia_prauc_drop": {f: round(float(mean_pia[i]), 5) for i, f in enumerate(TIER1_COMMON_FEATURES)},
        }
        order = np.argsort(mean_shap)[::-1]
        for rank, fi in enumerate(order, start=1):
            ranking_rows.append({
                "strategy": strategy,
                "feature": TIER1_COMMON_FEATURES[fi],
                "shap_rank": rank,
                "mean_abs_shap": round(float(mean_shap[fi]), 5),
                "std_abs_shap": round(float(std_shap[fi]), 5),
                "mean_pia_prauc_drop": round(float(mean_pia[fi]), 5),
            })
        print(
            f"  {strategy:8s} | SHAP rho={st_shap['spearman_mean']:.4f}±{st_shap['spearman_std']:.4f} "
            f"| Top-5 J={st_shap['top5_jaccard_mean']:.4f} | PIA rho={st_pia['spearman_mean']:.4f} "
            f"| SHAP-vs-PIA rho={np.mean(shap_pia_rhos):.4f}",
            flush=True,
        )

    # Cross-cohort SHAP stability (full raw LightGBM trained on NHANES_J, Stage 3-5 aligned for Tawam!)
    clf_kdigo = make_lgbm(SEED).fit(X_tr_sc, y_tr)
    sh_j_kdigo = shap_global_importance(clf_kdigo, X_tr_sc)
    sh_l_kdigo = shap_global_importance(clf_kdigo, X_te_sc)
    rho_jl, _ = spearmanr(sh_j_kdigo, sh_l_kdigo)

    clf_s35 = make_lgbm(SEED).fit(X_tr_sc, nh_j["ckd_stage35"].values)
    sh_j_s35 = shap_global_importance(clf_s35, X_tr_sc)
    sh_tw_s35 = shap_global_importance(clf_s35, X_tw_sc)
    rho_jtw, _ = spearmanr(sh_j_s35, sh_tw_s35)

    cross_cohort_shap = {
        "nhanes_j_vs_nhanes_l_kdigo_spearman": round(float(rho_jl), 4),
        "nhanes_j_vs_tawam_stage35_spearman": round(float(rho_jtw), 4),
        "tawam_mean_abs_shap_stage35": {f: round(float(sh_tw_s35[i]), 5) for i, f in enumerate(TIER1_COMMON_FEATURES)},
        "nhanes_j_mean_abs_shap_stage35": {f: round(float(sh_j_s35[i]), 5) for i, f in enumerate(TIER1_COMMON_FEATURES)},
    }
    print(f"  Cross-cohort SHAP Spearman: NHANES_J vs NHANES_L = {rho_jl:.4f} | NHANES_J vs Tawam (Stage 3-5) = {rho_jtw:.4f}", flush=True)

    # ------------------------------------------------------------------
    # Part B: Subgroup Fairness & Calibration Audit on Blind NHANES_L
    # ------------------------------------------------------------------
    best_key = exp1["best_raw_platt_model"]
    best_thr = exp1["models"][best_key]["frozen_oof_thresholds"]["bayes_5to1"]
    y_true = pred_df["y_true_ckd_kdigo"].values
    y_prob = pred_df[best_key].values

    print(f"\n=== Part B: Subgroup Fairness Audit ({best_key}, frozen Bayes 5:1 thr={best_thr}) ===", flush=True)
    sub_rows = []
    groups = {
        "Sex": np.where(pred_df["sex_female"].values == 1, "Female", "Male"),
        "Age Band": np.where(pred_df["age"].values < 45, "18-44", np.where(pred_df["age"].values < 65, "45-64", "65+")),
        "Diabetes Hx": np.where(pred_df["diabetes_hx"].values == 1, "Diabetes", np.where(pred_df["diabetes_hx"].values == 0, "No Diabetes", "Missing")),
        "Race/Ethnicity": pred_df["race_eth_code"].map(RACE_LABELS).fillna("Missing").values,
    }
    for g_name, g_vals in groups.items():
        for level in sorted(set(g_vals)):
            if level == "Missing":
                continue
            mask = g_vals == level
            if mask.sum() < 50:
                continue
            m = evaluate_at_threshold(y_true[mask], y_prob[mask], threshold=best_thr)
            row = {"group": g_name, "subgroup": str(level), **m}
            sub_rows.append(row)
            print(
                f"  {g_name:14s} | {str(level):20s} | n={m['n']:4d} | prev={m['true_prevalence']:.3f} "
                f"| AUC={m['roc_auc']:.3f} | Sen={m['sensitivity']:.3f} | Spe={m['specificity']:.3f} "
                f"| ECE={m['ece_10q']:.4f} | CITL={m['cal_in_large']:+.4f}",
                flush=True,
            )

    out_json = {
        "seed": SEED,
        "n_boot_xai": N_BOOT,
        "best_model_for_fairness": best_key,
        "fairness_threshold_bayes_5to1": best_thr,
        "xai_stability": xai_summary,
        "cross_cohort_shap_stability": cross_cohort_shap,
        "subgroup_fairness": sub_rows,
    }
    (RESULTS_DIR / "exp3_xai_fairness.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    pd.DataFrame(ranking_rows).to_csv(RESULTS_DIR / "exp3_xai_rankings.csv", index=False)
    pd.DataFrame(sub_rows).to_csv(RESULTS_DIR / "exp3_subgroup_fairness.csv", index=False)
    print("\nSaved all Experiment 3 results cleanly!", flush=True)


if __name__ == "__main__":
    main()
