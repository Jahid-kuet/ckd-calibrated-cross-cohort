"""Generate 300-DPI 2x2 publication figure for Milestone 8 (fig21).

All data read strictly from results/exp17_*.csv and exp17_core5_publication_rigor.json.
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
    "font.size": 9.2,
    "axes.titlesize": 10.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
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
}


def make_fig21() -> None:
    df_ms = pd.read_csv(RESULTS_DIR / "exp17_multiseed_stability.csv")
    df_cf = pd.read_csv(RESULTS_DIR / "exp17_conformal_exact_vs_conservative.csv")
    df_ps = pd.read_csv(RESULTS_DIR / "exp17_survey_psu_bootstrap.csv")
    df_tw = pd.read_csv(RESULTS_DIR / "exp17_tawam_50splits_transfer.csv")
    meta = json.loads((RESULTS_DIR / "exp17_core5_publication_rigor.json").read_text(encoding="utf-8"))["post_stratification_meta"]

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.6))

    # Panel A: 10-Seed Stability (ROC-AUC vs ECE mean ± SD)
    ax = axes[0, 0]
    models_a = [
        ("core1__lgbm_j_only_ro_tl", "LGBM RO+TL\n(J→L)", PAL["red"]),
        ("core1__lgbm_j_only_smote", "LGBM SMOTE\n(J→L)", PAL["orange"]),
        ("core3__Mod_Partial_SCORED_2007", "Mod. Partial\nSCORED", PAL["slate"]),
        ("core3__Tier_0_ZeroLab_LGBM", "Tier 0\nZero-Lab", PAL["purple"]),
        ("core3__Tier_1B_Common10_LGBM", "Tier 1B\nCommon-10", PAL["blue"]),
        ("core3__Tier_1C_CBC_LGBM", "Tier 1C\n+CBC Hgb", PAL["teal"]),
    ]
    xa = np.arange(len(models_a))
    auc_m, auc_s, ece_m, ece_s = [], [], [], []
    for k, _, _ in models_a:
        s_a = df_ms[(df_ms["experiment_model"] == k) & (df_ms["metric"] == "roc_auc")].iloc[0]
        s_e = df_ms[(df_ms["experiment_model"] == k) & (df_ms["metric"] == "ece_10q")].iloc[0]
        auc_m.append(s_a["mean"]); auc_s.append(s_a["sd"])
        ece_m.append(s_e["mean"]); ece_s.append(s_e["sd"])

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    w = 0.36
    b1 = ax.bar(xa - w / 2, auc_m, w, yerr=auc_s, capsize=3, color=PAL["blue"], alpha=0.88, label="ROC-AUC (mean ± SD)")
    b2 = ax2.bar(xa + w / 2, ece_m, w, yerr=ece_s, capsize=3, color=PAL["red"], alpha=0.78, label="ECE 10-bin (mean ± SD)")
    ax.set_xticks(xa)
    ax.set_xticklabels([lbl for _, lbl, _ in models_a], fontsize=7.8)
    ax.set_ylim(0.74, 0.83)
    ax2.set_ylim(0.0, 0.27)
    ax.set_ylabel("Blind ROC-AUC (↑ better)", color=PAL["blue"])
    ax2.set_ylabel("Calibration Error ECE (↓ better)", color=PAL["red"])
    ax.grid(axis="y", alpha=0.22)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.8, frameon=True)
    ax.set_title("A. 10-Seed Stability: Discrimination & Calibration (n=5,516)")

    # Panel B: Exact Finite-Sample vs Legacy Conservative Conformal Rank (10 splits)
    ax = axes[0, 1]
    groups = ["18–44 CKD", "45–64 CKD", "65+ CKD", "Worst Race"]
    xg = np.arange(len(groups))
    bw = 0.19
    series_b = [
        ("class_mondrian_cp", "exact_finite_sample", PAL["orange"], "Class Mondrian (Exact)"),
        ("class_mondrian_cp", "legacy_conservative", "#f3c18c", "Class Mondrian (Legacy)"),
        ("age_class_gc_mcp", "exact_finite_sample", PAL["blue"], "Age×Class GC (Exact)"),
        ("age_class_gc_mcp", "legacy_conservative", "#8ab9e0", "Age×Class GC (Legacy)"),
    ]
    for i, (meth, rr, col, lbl) in enumerate(series_b):
        r = df_cf[(df_cf["method"] == meth) & (df_cf["rank_rule"] == rr)].iloc[0]
        means = [r["cov_18_44_mean"], r["cov_45_64_mean"], r["cov_65_plus_mean"], r["worst_race_ckd_cov_mean"]]
        sds = [r["cov_18_44_sd"], r["cov_45_64_sd"], r["cov_65_plus_sd"], r["worst_race_ckd_cov_sd"]]
        ax.bar(xg + (i - 1.5) * bw, means, bw, yerr=sds, capsize=2.5, color=col, alpha=0.92, label=lbl)
    ax.axhline(0.90, color="#111", ls="--", lw=1.2, label="90% Nominal Target")
    ax.set_xticks(xg)
    ax.set_xticklabels(groups, fontsize=8.5)
    ax.set_ylim(0.45, 1.15)
    ax.set_ylabel("Empirical CKD Coverage (Mean ± SD, 10 Splits)")
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="lower right", fontsize=7.4, ncol=2, frameon=True)
    ax.set_title("B. Exact Finite-Sample vs Conservative Rank (Race-Free GC-MCP)")

    # Panel C: CDC PSU-Stratified Survey 95% CIs (Raw vs DEMO_L Post-Stratified)
    ax = axes[1, 0]
    m_ord = [
        ("Mod_Partial_SCORED_2007", "Mod. Partial\nSCORED"),
        ("Tier_0_ZeroLab_LGBM", "Tier 0\nZero-Lab"),
        ("Tier_1B_Common10_LGBM_global", "Tier 1B\n(Global)"),
        ("Tier_1B_Common10_LGBM_race_age_mc", "Tier 1B\n(Race-Aware)"),
        ("Tier_1C_CBC_LGBM", "Tier 1C\n+CBC"),
        ("KDIGO_Guideline_Rule", "KDIGO\nRule"),
    ]
    yc = np.arange(len(m_ord))
    off = 0.17
    for basis, dy, col, lbl in [
        ("raw_wtmec2yr", -off, PAL["slate"], f"Raw Complete-Case ({meta['raw_complete_case_millions']:.1f}M)"),
        ("post_stratified_wtmec2yr", off, PAL["teal"], f"DEMO_L Post-Stratified ({meta['post_stratified_millions']:.1f}M)"),
    ]:
        pts, lo_e, hi_e = [], [], []
        for mk, _ in m_ord:
            r = df_ps[(df_ps["weight_basis"] == basis) & (df_ps["model"] == mk)].iloc[0]
            pt = float(r["us_undiag_detected_millions"])
            pts.append(pt)
            lo_e.append(pt - float(r["us_undiag_detected_millions_ci_lo"]))
            hi_e.append(float(r["us_undiag_detected_millions_ci_hi"]) - pt)
        ax.errorbar(pts, yc + dy, xerr=[lo_e, hi_e], fmt="o", color=col, ms=6.2, lw=1.9, capsize=3.5, label=lbl)
    ax.set_yticks(yc)
    ax.set_yticklabels([lbl for _, lbl in m_ord], fontsize=8.3)
    ax.set_xlabel("Undiagnosed US CKD Adults Detected (Millions, 95% PSU-Cluster CI)")
    ax.grid(axis="x", alpha=0.22)
    ax.legend(loc="lower right", fontsize=7.6, frameon=True)
    ax.set_title("C. CDC PSU-Stratified Survey 95% CIs (500 Cluster Reps)")

    # Panel D: 50-Split Cross-Task UAE Tawam Transfer (US Prevalent -> 9-Yr Incident)
    ax = axes[1, 1]
    st_ord = [
        ("zero_shot_source", "Zero-Shot\nUS Source", PAL["slate"]),
        ("mumu_retrain_ro_tl", "Mumu RO+TL\nRetrain", PAL["red"]),
        ("regularized_stacking_transfer", "Reg. Stacking\nTransfer", PAL["teal"]),
    ]
    xd = np.arange(len(st_ord))
    aucs, a_lo, a_hi, brs, b_lo, b_hi = [], [], [], [], [], []
    for sk, _, _ in st_ord:
        r = df_tw[df_tw["strategy"] == sk].iloc[0]
        aucs.append(r["roc_auc_mean"])
        a_lo.append(r["roc_auc_mean"] - r["roc_auc_ci_lo"])
        a_hi.append(r["roc_auc_ci_hi"] - r["roc_auc_mean"])
        brs.append(r["brier_mean"])
        b_lo.append(r["brier_mean"] - r["brier_ci_lo"])
        b_hi.append(r["brier_ci_hi"] - r["brier_mean"])
    ax_d2 = ax.twinx()
    ax_d2.spines["top"].set_visible(False)
    ax.bar(xd - 0.19, aucs, 0.36, yerr=[a_lo, a_hi], capsize=3.5, color=PAL["blue"], alpha=0.88, label="ROC-AUC (95% Split CI)")
    ax_d2.bar(xd + 0.19, brs, 0.36, yerr=[b_lo, b_hi], capsize=3.5, color=PAL["orange"], alpha=0.86, label="Brier Score (↓ better)")
    ax.set_xticks(xd)
    ax.set_xticklabels([lbl for _, lbl, _ in st_ord], fontsize=8.6)
    ax.set_ylim(0.65, 0.89)
    ax_d2.set_ylim(0.0, 0.22)
    ax.set_ylabel("ROC-AUC (↑ better)", color=PAL["blue"])
    ax_d2.set_ylabel("Brier Score (↓ better)", color=PAL["orange"])
    ax.grid(axis="y", alpha=0.22)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_d2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.6, frameon=True)
    ax.set_title("D. 50-Split Cross-Task Transfer (US Prev → UAE 9-Yr Incident)")

    fig.suptitle("Milestone 8: Core-5 Publication-Grade Statistical Rigor & Uncertainty Summary", fontsize=12.5, fontweight="bold", y=1.005)
    fig.tight_layout(pad=1.8)
    fig.savefig(FIG_DIR / "fig21_core5_publication_rigor.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Generated fig21_core5_publication_rigor.png cleanly!", flush=True)


if __name__ == "__main__":
    make_fig21()
