"""Generate 5 publication-quality 300-DPI figures for Milestone 3 (fig6 - fig10).

All figures read directly from verified CSV/JSON files inside results/ (zero hardcoding).
"""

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
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

PAL = {
    "blue": "#1f6fb2",
    "teal": "#159895",
    "orange": "#e07a22",
    "red": "#c0392b",
    "purple": "#6c5ce7",
    "slate": "#576574",
    "green": "#27ae60",
    "gold": "#d4a017",
}


def make_fig6() -> None:
    """Fig 6: Multi-cycle dev-size scaling (H+I+J -> L) & Undiagnosed CKD yield."""
    df_sc = pd.read_csv(RESULTS_DIR / "exp4_temporal_scaling.csv")
    e4 = json.loads((RESULTS_DIR / "exp4_multicalibration_fairness.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))

    # Panel A: Dev-size scaling on blind NHANES 2021-2023 (ROC-AUC & ECE)
    ax = axes[0]
    order = ["J_only_to_L", "IJ_to_L", "HIJ_to_L"]
    x_labels = ["2017–18\n(n=5,016)", "2015–18\n(n=10,265)", "2013–18\n(n=15,745)"]
    x = np.arange(len(order))

    sub_lgb = df_sc[(df_sc["regime"] == "scaling_on_L") & (df_sc["model"] == "lgbm")].set_index("split").loc[order]
    sub_xgb = df_sc[(df_sc["regime"] == "scaling_on_L") & (df_sc["model"] == "xgb")].set_index("split").loc[order]

    ax.plot(x, sub_lgb["roc_auc"], "o-", color=PAL["blue"], lw=2.2, ms=7, label="LightGBM ROC-AUC")
    ax.plot(x, sub_xgb["roc_auc"], "s--", color=PAL["teal"], lw=2.0, ms=6.5, label="XGBoost ROC-AUC")
    ax.set_ylabel("ROC-AUC (Blind NHANES 2021–23)", color=PAL["blue"])
    ax.set_ylim(0.792, 0.810)
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.grid(axis="y", alpha=0.25)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(x, sub_lgb["ece_10q"], "^:", color=PAL["orange"], lw=2.0, ms=7, label="LightGBM ECE ↓")
    ax2.plot(x, sub_xgb["ece_10q"], "d:", color=PAL["red"], lw=1.8, ms=6, label="XGBoost ECE ↓")
    ax2.set_ylabel("ECE (10 quantile bins, lower is better)", color=PAL["red"])
    ax2.set_ylim(0.008, 0.026)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True, fontsize=8.0, ncol=2)
    ax.set_title("A. Multi-Cycle Scaling on Blind NHANES 2021–23")

    # Panel B: Undiagnosed CKD (KIQ022) & Screening Detection Yield
    ax = axes[1]
    ph_data = e4["undiagnosed_ckd_yield"]["phenotypes"]
    ph_keys = ["all_ckd_kdigo", "stage35_egfr_lt_60", "albuminuria_only"]
    ph_names = ["All KDIGO CKD\n(n=918)", "Stage 3–5\n(eGFR<60, n=451)", "Albuminuria-Only\n(n=467)"]
    xb = np.arange(len(ph_keys))
    w = 0.25

    unaware = [ph_data[k]["unaware_pct"] for k in ph_keys]
    det_b5 = [ph_data[k]["thresholds"]["bayes_5to1"]["pct_undiagnosed_detected"] for k in ph_keys]
    det_b10 = [ph_data[k]["thresholds"]["bayes_10to1"]["pct_undiagnosed_detected"] for k in ph_keys]

    b1 = ax.bar(xb - w, unaware, w, color=PAL["red"], alpha=0.88, label="Unaware of CKD (KIQ022=No)")
    b2 = ax.bar(xb, det_b5, w, color=PAL["blue"], alpha=0.90, label="Detected @ Bayes 5:1 (0.167)")
    b3 = ax.bar(xb + w, det_b10, w, color=PAL["teal"], alpha=0.90, label="Detected @ Bayes 10:1 (0.091)")

    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.3, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.6)

    ax.set_xticks(xb)
    ax.set_xticklabels(ph_names)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Percentage (%)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper center", frameon=True, fontsize=7.8, ncol=1, bbox_to_anchor=(0.5, 1.0))
    ax.set_title("B. Real-World Undiagnosed CKD & Screening Yield")

    fig.tight_layout(pad=1.6)
    fig.savefig(FIG_DIR / "fig6_multicycle_scaling_and_undiagnosed.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig7() -> None:
    """Fig 7: Multicalibration fairness remediation & Age Pareto frontier."""
    e4 = json.loads((RESULTS_DIR / "exp4_multicalibration_fairness.json").read_text(encoding="utf-8"))
    df_par = pd.read_csv(RESULTS_DIR / "exp4_age_pareto.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0))

    # Panel A: LightGBM Race/Ethnicity CITL before vs after Empirical-Bayes Multicalibration
    ax = axes[0]
    regimes = e4["fairness_remediation"]["lgbm"]["regimes"]
    r_glob = regimes["global_platt__global_bayes5"]["race_details"]
    r_as = regimes["age_sex_multical__global_bayes5"]["race_details"]
    r_ra = regimes["race_age_multical__global_bayes5"]["race_details"]

    races = sorted(r_glob.keys())
    short_names = [r.replace("Non-Hispanic ", "NH ").replace("Mexican American", "Mex. Amer.") for r in races]
    y_pos = np.arange(len(races))
    h = 0.26

    ax.barh(y_pos + h, [r_glob[r]["citl"] for r in races], h, color=PAL["red"], alpha=0.88, label="Global Platt (race-free)")
    ax.barh(y_pos, [r_as[r]["citl"] for r in races], h, color=PAL["orange"], alpha=0.88, label="Age×Sex Multical (race-free)")
    ax.barh(y_pos - h, [r_ra[r]["citl"] for r in races], h, color=PAL["teal"], alpha=0.92, label="Race×Age Multical (shrunk)")
    ax.axvline(0.0, color="#222", lw=1.0, ls="--")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(short_names)
    ax.set_xlim(-0.062, 0.045)
    ax.set_xlabel("Calibration-in-the-Large (Mean Pred − True Prev)")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower left", frameon=True, fontsize=8.0)
    ax.set_title("A. Subgroup Calibration Bias Before vs After Multicalibration")

    # Panel B: Age Sensitivity Gap vs Clinical Net Benefit Pareto Frontier (LightGBM)
    ax = axes[1]
    sub = df_par[df_par["model"] == "lgbm"].copy()
    sc = ax.scatter(
        sub["abs_age_sen_gap"],
        sub["net_benefit_bayes5"],
        c=sub["oof_target_sen_18_44"],
        cmap="viridis",
        s=75,
        edgecolor="#222",
        linewidth=0.6,
        alpha=0.92,
        zorder=3,
    )
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("OOF 18–44 Sensitivity Target", fontsize=8.8)

    # Mark global Bayes 5:1 reference and Age-Stratified (0.55 / 0.55)
    g_nb = regimes["global_platt__global_bayes5"]["net_benefit_bayes5"]
    g_gap = abs(regimes["global_platt__global_bayes5"]["age_sen_gap_65_minus_18"])
    a_nb = regimes["age_sex_multical__age_stratified_thr"]["net_benefit_bayes5"]
    a_gap = abs(regimes["age_sex_multical__age_stratified_thr"]["age_sen_gap_65_minus_18"])

    ax.scatter([g_gap], [g_nb], marker="*", s=240, color=PAL["red"], edgecolor="#111", zorder=5, label="Global Bayes 5:1")
    ax.scatter([a_gap], [a_nb], marker="D", s=110, color=PAL["orange"], edgecolor="#111", zorder=5, label="Age-Stratified (0.55/0.55)")

    ax.set_xlabel("|Age Sensitivity Gap|  (|Sen 65+ − Sen 18–44|)")
    ax.set_ylabel("Clinical Net Benefit (pₜ = 0.167)")
    ax.grid(alpha=0.25)
    ax.set_xlim(-0.02, 0.80)
    ax.set_ylim(0.032, 0.095)
    ax.legend(loc="lower right", frameon=True, fontsize=8.2)
    ax.set_title("B. Fairness–Utility Trade-Off (Age Gap vs Net Benefit)")

    fig.tight_layout(pad=1.6)
    fig.savefig(FIG_DIR / "fig7_multicalibration_fairness_remediation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig8() -> None:
    """Fig 8: Mondrian Split Conformal Prediction & Selective Clinical Referral."""
    df_c = pd.read_csv(RESULTS_DIR / "exp5_conformal_nhanes.csv")
    df_t = pd.read_csv(RESULTS_DIR / "exp5_conformal_tawam.csv")

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.5))

    # Panel A: Empirical CKD Class-1 coverage vs nominal 1-alpha (LightGBM)
    ax = axes[0]
    sub = df_c[df_c["model"] == "lgbm"]
    nom_line = [0.78, 0.97]
    ax.plot(nom_line, nom_line, "--", color="#555", lw=1.2, label="Nominal target (y=x)")
    for tr, col, mk, lbl in [
        ("raw_platt", PAL["blue"], "o", "Raw + Platt"),
        ("smote", PAL["orange"], "s", "SMOTE"),
        ("ro_tl", PAL["red"], "^", "RO+TL"),
    ]:
        s = sub[sub["treatment"] == tr].sort_values("nominal_coverage")
        ax.plot(s["nominal_coverage"], s["class1_ckd_coverage"], f"{mk}-", color=col, lw=2.0, ms=6.5, label=lbl)
    ax.set_xlim(0.78, 0.97)
    ax.set_ylim(0.78, 0.99)
    ax.set_xlabel("Nominal Coverage (1 − α)")
    ax.set_ylabel("Empirical CKD (Class-1) Coverage")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", frameon=True, fontsize=8.0)
    ax.set_title("A. CKD Coverage Guarantee (Blind NHANES)")

    # Panel B: Average Set Size across treatments @ 90% nominal
    ax = axes[1]
    s90 = df_c[df_c["nominal_coverage"] == 0.90]
    x = np.arange(3)
    trs = ["raw_platt", "smote", "ro_tl"]
    tr_lbls = ["Raw + Platt", "SMOTE", "RO+TL"]
    w = 0.34
    xgb_sz = [float(s90[(s90["model"] == "xgb") & (s90["treatment"] == t)]["avg_set_size"].iloc[0]) for t in trs]
    lgb_sz = [float(s90[(s90["model"] == "lgbm") & (s90["treatment"] == t)]["avg_set_size"].iloc[0]) for t in trs]
    b1 = ax.bar(x - w / 2, xgb_sz, w, color=PAL["teal"], label="XGBoost")
    b2 = ax.bar(x + w / 2, lgb_sz, w, color=PAL["blue"], label="LightGBM")
    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.004, f"{h:.3f}", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(x)
    ax.set_xticklabels(tr_lbls)
    ax.set_ylim(1.48, 1.60)
    ax.set_ylabel("Average Prediction Set Size (smaller = sharper)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", frameon=True, fontsize=8.2)
    ax.set_title("B. Set Sharpness @ 90% Nominal Coverage")

    # Panel C: Clinical Selective Triage Distribution @ 90% nominal
    ax = axes[2]
    nh_lgb = s90[(s90["model"] == "lgbm") & (s90["treatment"] == "raw_platt")].iloc[0]
    tw_zs = df_t[df_t["strategy"] == "zero_shot_us_quantiles"].iloc[0]
    tw_tr = df_t[df_t["strategy"] == "transfer_plus_target_mondrian"].iloc[0]

    cats = ["NHANES 2021–23\n(US Temporal)", "UAE Tawam\n(Zero-Shot US q)", "UAE Tawam\n(Transfer + Tgt q)"]
    neg_v = np.array([nh_lgb["pct_conf_neg_0"], tw_zs["pct_conf_neg_0_mean"], tw_tr["pct_conf_neg_0_mean"]])
    pos_v = np.array([nh_lgb["pct_conf_pos_1"], tw_zs["pct_conf_pos_1_mean"], tw_tr["pct_conf_pos_1_mean"]])
    ref_v = np.array([nh_lgb["pct_indeterminate_refer"], tw_zs["pct_indeterminate_refer_mean"], tw_tr["pct_indeterminate_refer_mean"]])

    xc = np.arange(3)
    ax.bar(xc, neg_v, 0.56, color=PAL["green"], alpha=0.88, label="Confident Neg {0} (Skip lab)")
    ax.bar(xc, pos_v, 0.56, bottom=neg_v, color=PAL["red"], alpha=0.85, label="Confident Pos {1} (Prioritize)")
    ax.bar(xc, ref_v, 0.56, bottom=neg_v + pos_v, color=PAL["gold"], alpha=0.88, label="Indeterminate {0,1} (Refer lab)")

    for i in range(3):
        if neg_v[i] > 10:
            ax.text(i, neg_v[i] / 2, f"{neg_v[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.0)
        if pos_v[i] > 8:
            ax.text(i, neg_v[i] + pos_v[i] / 2, f"{pos_v[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.0)
        ax.text(i, neg_v[i] + pos_v[i] + ref_v[i] / 2, f"{ref_v[i]:.1f}%", ha="center", va="center", color="#222", fontweight="bold", fontsize=8.0)

    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Share of Screened Patients (%)")
    ax.legend(loc="upper center", frameon=True, fontsize=7.5, ncol=1, bbox_to_anchor=(0.5, 1.0))
    ax.set_title("C. Selective Triage Workflow @ 90% Coverage")

    fig.tight_layout(pad=1.5)
    fig.savefig(FIG_DIR / "fig8_conformal_selective_referral.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig9() -> None:
    """Fig 9: Modern Tabular Deep Learning + Stacking vs GBDTs & 4-Tier Cost Ladder."""
    df_m = pd.read_csv(RESULTS_DIR / "exp6_model_comparison.csv")
    df_l = pd.read_csv(RESULTS_DIR / "exp6_cost_ladder.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.9))

    # Panel A: Model Comparison (ROC-AUC with 95% CI + ECE annotation)
    ax = axes[0]
    label_map = {
        "logreg_platt": "LogReg (Platt)",
        "ft_transformer_platt": "FT-Transformer",
        "tabresnet_platt": "TabResNet",
        "xgb_platt": "XGBoost (Platt)",
        "lgbm_platt": "LightGBM (Platt)",
        "calibrated_stack_ensemble": "Stack Ensemble",
    }
    sub_m = df_m.sort_values("roc_auc", ascending=True).reset_index(drop=True)
    yp = np.arange(len(sub_m))
    colors = [
        PAL["purple"] if "stack" in k else (PAL["orange"] if ("resnet" in k or "ft_" in k) else PAL["blue"])
        for k in sub_m["model"]
    ]
    lo_err = sub_m["roc_auc"] - sub_m["roc_auc_ci_lo"]
    hi_err = sub_m["roc_auc_ci_hi"] - sub_m["roc_auc"]

    ax.barh(yp, sub_m["roc_auc"], height=0.58, color=colors, alpha=0.88)
    ax.errorbar(sub_m["roc_auc"], yp, xerr=[lo_err, hi_err], fmt="none", ecolor="#222", capsize=3.5, lw=1.2)
    for i, r in sub_m.iterrows():
        ax.text(
            r["roc_auc_ci_hi"] + 0.0018,
            i,
            f"AUC {r['roc_auc']:.4f} | PR {r['pr_auc']:.3f} | ECE {r['ece_10q']:.3f}",
            va="center",
            fontsize=7.6,
        )
    ax.set_yticks(yp)
    ax.set_yticklabels([label_map.get(k, k) for k in sub_m["model"]])
    ax.set_xlim(0.755, 0.858)
    ax.set_xlabel("ROC-AUC with 95% Stratified Bootstrap CI")
    ax.grid(axis="x", alpha=0.25)
    ax.set_title("A. Deep Tabular, GBDTs & Stacking (Blind NHANES 2021–23)")

    # Panel B: 4-Tier Clinical Diagnostic Cost Ladder (LightGBM & XGBoost)
    ax = axes[1]
    t_order = ["Tier_0_ZeroLab", "Tier_1A_HbA1c", "Tier_1B_Lipids", "Tier_1C_CBC"]
    t_lbls = ["Tier 0\nZero-Lab\n(8 feats)", "Tier 1A\n+HbA1c\n(9 feats)", "Tier 1B\n+Chol\n(10 feats)", "Tier 1C\n+CBC Hgb\n(11 feats)"]
    xt = np.arange(len(t_order))
    lgb_t = df_l[df_l["model"] == "lgbm"].set_index("tier").loc[t_order]
    xgb_t = df_l[df_l["model"] == "xgb"].set_index("tier").loc[t_order]

    ax.plot(xt, lgb_t["roc_auc"], "o-", color=PAL["blue"], lw=2.2, ms=7, label="LightGBM ROC-AUC")
    ax.plot(xt, xgb_t["roc_auc"], "s--", color=PAL["teal"], lw=2.0, ms=6.5, label="XGBoost ROC-AUC")
    ax.set_ylabel("ROC-AUC", color=PAL["blue"])
    ax.set_ylim(0.770, 0.825)
    ax.set_xticks(xt)
    ax.set_xticklabels(t_lbls, fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(xt, lgb_t["pr_auc"], "^:", color=PAL["orange"], lw=2.0, ms=7, label="LightGBM PR-AUC")
    ax2.plot(xt, xgb_t["pr_auc"], "d:", color=PAL["red"], lw=1.8, ms=6, label="XGBoost PR-AUC")
    ax2.set_ylabel("PR-AUC", color=PAL["red"])
    ax2.set_ylim(0.435, 0.545)

    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper left", frameon=True, fontsize=8.0, ncol=2)
    ax.set_title("B. Clinical Diagnostic Cost Ladder (Zero-Lab to CBC)")

    fig.tight_layout(pad=1.6)
    fig.savefig(FIG_DIR / "fig9_deep_tabular_and_cost_ladder.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig10() -> None:
    """Fig 10: Tawam sample efficiency, missing-lab stress test & measurement noise."""
    df_e = pd.read_csv(RESULTS_DIR / "exp7_tawam_sample_efficiency.csv")
    df_m = pd.read_csv(RESULTS_DIR / "exp7_missing_lab_stress.csv")
    df_n = pd.read_csv(RESULTS_DIR / "exp7_noise_stress.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))

    # Panel A: UAE Tawam Sample-Efficiency Learning Curve
    ax = axes[0]
    styles = [
        ("regularized_stacking_transfer", PAL["blue"], "o-", "Stacking Transfer"),
        ("intercept_recal", PAL["teal"], "s--", "Intercept Recal"),
        ("zero_shot_source", PAL["slate"], "^:", "Zero-Shot Source"),
        ("mumu_retrain_ro_tl", PAL["red"], "d-.", "Mumu Retrain (RO+TL)"),
    ]
    for st, col, fmt, lbl in styles:
        s = df_e[df_e["strategy"] == st].sort_values("n_adapt")
        ax.plot(s["n_adapt"], s["roc_auc_mean"], fmt, color=col, lw=2.0, ms=6, label=lbl)
        if st in ("regularized_stacking_transfer", "mumu_retrain_ro_tl"):
            ax.fill_between(
                s["n_adapt"],
                s["roc_auc_mean"] - s["roc_auc_std"],
                s["roc_auc_mean"] + s["roc_auc_std"],
                color=col,
                alpha=0.12,
            )
    ax.set_xlabel("Target Labeled Samples (n_adapt, UAE Tawam)")
    ax.set_ylabel("Holdout ROC-AUC (mean ± SD, 20 splits)")
    ax.set_xticks([25, 50, 75, 100, 150])
    ax.set_ylim(0.58, 0.87)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", frameon=True, fontsize=7.6)
    ax.set_title("A. Target Adaptation Sample Efficiency")

    # Panel B: Missing-Lab MCAR Stress Test
    ax = axes[1]
    for mk, col, fmt, lbl in [
        ("lgbm_native_nan", PAL["blue"], "o-", "LightGBM (native NaN)"),
        ("xgb_mice_ind", PAL["teal"], "s--", "XGBoost (MICE + ind)"),
        ("xgb_median", PAL["orange"], "^:", "XGBoost (median)"),
    ]:
        s = df_m[df_m["model"] == mk].sort_values("mask_rate")
        ax.plot(s["mask_rate"] * 100, s["roc_auc_mean"], fmt, color=col, lw=2.0, ms=6, label=lbl)
    ax.set_xlabel("Simultaneous HbA1c & Chol Missingness (%)")
    ax.set_ylabel("Blind NHANES 2021–23 ROC-AUC")
    ax.set_ylim(0.770, 0.812)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", frameon=True, fontsize=7.8)
    ax.set_title("B. Missing-Lab Robustness (0–100% MCAR)")

    # Panel C: Measurement-Noise Stress Test
    ax = axes[2]
    lvl_order = ["clean_0x", "mild_1x", "moderate_2x", "severe_3x"]
    x_n = np.arange(len(lvl_order))
    for mk, col, fmt, lbl in [
        ("lgbm_platt", PAL["blue"], "o-", "LightGBM (Platt)"),
        ("xgb_platt", PAL["teal"], "s--", "XGBoost (Platt)"),
        ("logreg_platt", PAL["purple"], "^:", "LogReg (Platt)"),
    ]:
        s = df_n[df_n["model"] == mk].set_index("noise_level").loc[lvl_order]
        ax.plot(x_n, s["roc_auc_mean"], fmt, color=col, lw=2.0, ms=6, label=lbl)
    ax.set_xticks(x_n)
    ax.set_xticklabels(["Clean\n(0×)", "Mild\n(1×)", "Moderate\n(2×)", "Severe\n(3×)"])
    ax.set_xlabel("Clinic Measurement Noise Severity")
    ax.set_ylabel("Blind NHANES 2021–23 ROC-AUC")
    ax.set_ylim(0.770, 0.812)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", frameon=True, fontsize=7.8)
    ax.set_title("C. Device Measurement-Noise Robustness")

    fig.tight_layout(pad=1.5)
    fig.savefig(FIG_DIR / "fig10_stress_and_sample_efficiency.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    make_fig6()
    make_fig7()
    make_fig8()
    make_fig9()
    make_fig10()
    print("Generated fig6 - fig10 cleanly in figures/", flush=True)


if __name__ == "__main__":
    main()
