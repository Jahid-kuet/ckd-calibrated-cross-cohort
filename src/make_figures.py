"""Generate 5 publication-quality (300 DPI) figures directly from Milestone 2 outputs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
})


def quantile_reliability(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10):
    edges = np.unique(np.quantile(y_prob, np.linspace(0.0, 1.0, n_bins + 1)))
    bin_ids = np.digitize(y_prob, edges[1:-1], right=True)
    xs, ys = [], []
    for b in range(len(edges) - 1):
        m = bin_ids == b
        if m.sum() == 0:
            continue
        xs.append(float(y_prob[m].mean()))
        ys.append(float(y_true[m].mean()))
    return np.array(xs), np.array(ys)


def make_fig1(exp1: dict, pred_df: pd.DataFrame) -> None:
    best_key = exp1["best_raw_platt_model"]
    m_name = best_key.split("__")[0]
    y_te = pred_df["y_true_ckd_kdigo"].values

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.7))
    # Left: Reliability diagram
    ax = axes[0]
    ax.plot([0, 1], [0, 1], "--", color="#64748b", lw=1.2, label="Perfect calibration")
    styles = [
        (f"{m_name}__raw", "Raw (uncalibrated)", "#0f172a", "o-"),
        (f"{m_name}__raw_platt", "Raw + Platt (ours)", "#16a34a", "s-"),
        (f"{m_name}__smote", "SMOTE (no recal)", "#dc2626", "^-"),
        (f"{m_name}__ro_tl", "RO + TL (no recal)", "#ea580c", "v-"),
        (f"{m_name}__smote_platt", "SMOTE + Platt", "#2563eb", "d--"),
    ]
    for key, lbl, col, fmt in styles:
        p = pred_df[key].values
        ece = exp1["models"][key]["test_at_0.50"]["ece_10q"]
        xs, ys = quantile_reliability(y_te, p, n_bins=10)
        ax.plot(xs, ys, fmt, color=col, lw=1.8, markersize=5, label=f"{lbl} (ECE={ece:.3f})")
    ax.set_xlabel("Mean Predicted Probability (10 quantile bins)")
    ax.set_ylabel("Observed CKD Frequency")
    ax.set_title(f"A. Reliability Diagram — {m_name.upper()} (NHANES 2021–23)")
    ax.set_xlim(0, 0.95)
    ax.set_ylim(0, 0.95)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.8, loc="upper left", frameon=True, framealpha=0.9)

    # Right: ECE bar comparison across all 4 models
    ax2 = axes[1]
    models = ["logreg", "xgb", "lgbm", "mlp"]
    tr_cfg = [
        ("raw", "Raw", "#334155"),
        ("raw_platt", "Raw+Platt", "#16a34a"),
        ("smote", "SMOTE", "#dc2626"),
        ("ro_tl", "RO+TL", "#ea580c"),
        ("smote_platt", "SMOTE+Platt", "#2563eb"),
    ]
    x = np.arange(len(models))
    w = 0.16
    for i, (tr, lbl, col) in enumerate(tr_cfg):
        vals = [exp1["models"][f"{m}__{tr}"]["test_at_0.50"]["ece_10q"] for m in models]
        ax2.bar(x + (i - 2) * w, vals, width=w, color=col, label=lbl, edgecolor="white", linewidth=0.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels([m.upper() for m in models])
    ax2.set_ylabel("ECE (10 quantile bins) — lower is better")
    ax2.set_title("B. Calibration Error Across Models & Resampling")
    ax2.set_ylim(0, 0.315)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=7.8, loc="upper center", frameon=True, ncol=3)

    fig.tight_layout(pad=1.6)
    fig.savefig(FIG_DIR / "fig1_calibration_reliability.png", dpi=300)
    plt.close(fig)


def make_fig2(exp1: dict, dca_df: pd.DataFrame) -> None:
    best_key = exp1["best_raw_platt_model"]
    m_name = best_key.split("__")[0]

    fig, ax = plt.subplots(figsize=(8.6, 4.9))
    sub_ref = dca_df[dca_df["key"] == best_key].sort_values("threshold")
    ax.plot(sub_ref["threshold"], sub_ref["net_benefit_treat_none"], "--", color="#64748b", lw=1.3, label="Treat None (refer nobody)")
    ax.plot(sub_ref["threshold"], sub_ref["net_benefit_treat_all"], ":", color="#0f172a", lw=1.5, label="Treat All (refer everybody)")

    curves = [
        (f"{m_name}__raw_platt", "Raw + Platt (ours)", "#16a34a", "-", 2.3),
        (f"{m_name}__smote_platt", "SMOTE + Platt", "#2563eb", "--", 1.8),
        (f"{m_name}__smote", "SMOTE (uncalibrated)", "#dc2626", "-.", 1.9),
        (f"{m_name}__ro_tl", "RO + TL (uncalibrated)", "#ea580c", ":", 2.0),
    ]
    for key, lbl, col, ls, lw in curves:
        sub = dca_df[dca_df["key"] == key].sort_values("threshold")
        ax.plot(sub["threshold"], sub["net_benefit_model"], linestyle=ls, color=col, lw=lw, label=lbl)

    ax.axvline(1.0 / 6.0, color="#15803d", alpha=0.35, lw=1.2)
    ax.text(1.0 / 6.0 + 0.006, 0.145, "Bayes 5:1\n(p=0.167)", fontsize=7.6, color="#15803d")
    ax.set_ylim(-0.04, 0.18)
    ax.set_xlim(0.05, 0.50)
    ax.set_xlabel("Threshold Probability ($p_t$)")
    ax.set_ylabel("Net Benefit (per patient screened)")
    ax.set_title(f"Decision Curve Analysis — Blind NHANES 2021–23 ({m_name.upper()}, KDIGO CKD)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.2, loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_decision_curve_analysis.png", dpi=300)
    plt.close(fig)


def make_fig3(exp2_df: pd.DataFrame) -> None:
    strat_order = [
        ("mumu_retrain_ro_tl", "Mumu-style\nRO+TL Retrain"),
        ("zero_shot_source", "Zero-Shot\nSource"),
        ("prior_shift_odds", "Prior-Shift\nOdds"),
        ("intercept_recal", "Intercept\nRecal (1p)"),
        ("platt_recal", "Platt\nRecal (2p)"),
        ("coral_plus_platt", "CORAL +\nPlatt"),
        ("regularized_stacking_transfer", "Reg. Stacking\nTransfer"),
    ]
    labels = [l for _, l in strat_order]
    keys = [k for k, _ in strat_order]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0))
    for ax, met, title in [
        (axes[0], "roc_auc", "A. Cross-Cohort Discrimination (ROC-AUC ↑)"),
        (axes[1], "brier", "B. Cross-Cohort Calibration Error (Brier ↓)"),
    ]:
        x = np.arange(len(keys))
        w = 0.36
        for i, (m, col, m_lbl) in enumerate([("logreg", "#2563eb", "LogReg Source"), ("lgbm", "#0f766e", "LightGBM Source")]):
            sub = exp2_df[exp2_df["model"] == m].set_index("strategy")
            means = [sub.loc[k, f"{met}_mean"] for k in keys]
            stds = [sub.loc[k, f"{met}_std"] for k in keys]
            ax.bar(x + (i - 0.5) * w, means, width=w, yerr=stds, capsize=3, color=col, alpha=0.9, label=m_lbl, edgecolor="white")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.6)
        ax.set_ylabel(title.split("(")[1].split(")")[0])
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8.2, frameon=True)
        if met == "roc_auc":
            ax.set_ylim(0.55, 0.90)

    fig.suptitle("Cross-Task Transfer: US Prevalent → UAE 9-Yr Incident CKD 3–5 (20 × 20/80 Splits)", fontsize=11.2, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_cross_cohort_adaptation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig4(exp3: dict, rank_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.8))

    # Left: Global mean(|SHAP|) ± std for raw LightGBM
    ax = axes[0]
    sub = rank_df[rank_df["strategy"] == "raw"].sort_values("mean_abs_shap", ascending=True)
    y = np.arange(len(sub))
    ax.barh(y, sub["mean_abs_shap"], xerr=sub["std_abs_shap"], capsize=3, color="#1d4ed8", alpha=0.88, edgecolor="white")
    ax.set_yticks(y)
    ax.set_yticklabels(sub["feature"])
    ax.set_xlabel("Mean |SHAP| value (± SD over 30 bootstrap resamples)")
    ax.set_title("A. Global SHAP Importance (LightGBM Raw, NHANES 2021–23)")
    ax.grid(axis="x", alpha=0.25)

    # Right: Stability comparison across raw, smote, ro_tl
    ax2 = axes[1]
    strats = ["raw", "smote", "ro_tl"]
    s_lbls = ["Raw", "SMOTE", "RO + TL"]
    x = np.arange(len(strats))
    w = 0.25
    shap_rho = [exp3["xai_stability"][s]["shap_pairwise_stability"]["spearman_mean"] for s in strats]
    top5_jac = [exp3["xai_stability"][s]["shap_pairwise_stability"]["top5_jaccard_mean"] for s in strats]
    sh_pia = [exp3["xai_stability"][s]["shap_vs_pia_spearman_mean"] for s in strats]

    ax2.bar(x - w, shap_rho, width=w, color="#16a34a", label="SHAP Pairwise Spearman ρ")
    ax2.bar(x, top5_jac, width=w, color="#2563eb", label="SHAP Top-5 Jaccard")
    ax2.bar(x + w, sh_pia, width=w, color="#7c3aed", label="SHAP vs PIA Spearman ρ")
    ax2.set_xticks(x)
    ax2.set_xticklabels(s_lbls)
    ax2.set_ylim(0.5, 1.04)
    ax2.set_ylabel("Stability / Agreement Score (higher is better)")
    ax2.set_title("B. XAI Rank Stability (30 Bootstraps, 435 Pairs)")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=7.8, loc="lower left", frameon=True)

    fig.tight_layout(pad=1.5)
    fig.savefig(FIG_DIR / "fig4_xai_stability_and_shap.png", dpi=300)
    plt.close(fig)


def make_fig5(sub_df: pd.DataFrame, exp3: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2))
    df = sub_df.copy()
    df["label"] = df["group"].replace({"Age Band": "Age", "Diabetes Hx": "Diab", "Race/Ethnicity": "Race"}) + ": " + df["subgroup"]
    y = np.arange(len(df))

    # Left: Sensitivity & Specificity
    ax = axes[0]
    h = 0.36
    ax.barh(y - h / 2, df["sensitivity"], height=h, color="#0f766e", label="Sensitivity (TPR)")
    ax.barh(y + h / 2, df["specificity"], height=h, color="#2563eb", label="Specificity (TNR)")
    ax.set_yticks(y)
    ax.set_yticklabels(df["label"], fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Rate")
    ax.set_title("A. Sensitivity & Specificity by Subgroup")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(fontsize=8.0, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=True)

    # Right: Calibration-in-the-large & ECE
    ax2 = axes[1]
    colors = ["#dc2626" if abs(v) > 0.03 else "#16a34a" for v in df["cal_in_large"]]
    ax2.barh(y, df["cal_in_large"], color=colors, alpha=0.85, edgecolor="white")
    ax2.axvline(0, color="#0f172a", lw=1.0)
    ax2.axvline(0.03, color="#dc2626", ls="--", lw=0.9, alpha=0.5)
    ax2.axvline(-0.03, color="#dc2626", ls="--", lw=0.9, alpha=0.5)
    ax2.set_yticks(y)
    ax2.set_yticklabels(df["label"], fontsize=8.0)
    ax2.invert_yaxis()
    ax2.set_xlabel("Calibration-in-the-Large (Mean Pred − Observed Prev)")
    ax2.set_title("B. Calibration Bias by Subgroup (|bias|>0.03 flagged red)")
    ax2.grid(axis="x", alpha=0.25)

    fig.suptitle(
        f"Subgroup Fairness & Calibration Audit — {exp3['best_model_for_fairness']} (NHANES 2021–23, thr={exp3['fairness_threshold_bayes_5to1']})",
        fontsize=11.0, fontweight="bold", y=1.01
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_subgroup_fairness_audit.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    exp1 = json.loads((RESULTS_DIR / "exp1_temporal_benchmark.json").read_text(encoding="utf-8"))
    pred_df = pd.read_csv(RESULTS_DIR / "exp1_nhanes_l_predictions.csv")
    dca_df = pd.read_csv(RESULTS_DIR / "exp1_dca_curves.csv")
    exp2_df = pd.read_csv(RESULTS_DIR / "exp2_domain_adaptation_summary.csv")
    exp3 = json.loads((RESULTS_DIR / "exp3_xai_fairness.json").read_text(encoding="utf-8"))
    rank_df = pd.read_csv(RESULTS_DIR / "exp3_xai_rankings.csv")
    sub_df = pd.read_csv(RESULTS_DIR / "exp3_subgroup_fairness.csv")

    make_fig1(exp1, pred_df)
    make_fig2(exp1, dca_df)
    make_fig3(exp2_df)
    make_fig4(exp3, rank_df)
    make_fig5(sub_df, exp3)
    for fn in sorted(FIG_DIR.glob("*.png")):
        print(f"[FIG OK] {fn.name} | {fn.stat().st_size//1024} KB")


if __name__ == "__main__":
    main()
