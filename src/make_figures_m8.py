"""Generate 300-DPI 2x2 dot-and-CI publication figure for Milestone 8 (fig21).

Uses dot-and-CI plots (no truncated bars) to avoid visual distortion.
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
    "font.size": 9.1,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.4,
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
}


def make_fig21() -> None:
    df_ms = pd.read_csv(RESULTS_DIR / "exp17_multiseed_stability.csv")
    df_cf = pd.read_csv(RESULTS_DIR / "exp17_conformal_exact_vs_conservative.csv")
    df_ps = pd.read_csv(RESULTS_DIR / "exp17_survey_psu_bootstrap.csv")
    df_tw = pd.read_csv(RESULTS_DIR / "exp17_tawam_50splits_transfer.csv")
    e17 = json.loads((RESULTS_DIR / "exp17_core5_publication_rigor.json").read_text(encoding="utf-8"))
    meta = e17["post_stratification_meta"]
    nb_auc = e17["tawam_nadeau_bengio"]["roc_auc"]

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.8))

    # Panel A: Dot-and-SD 10-Seed Stability (includes recalibrated RO+TL + Platt!)
    ax = axes[0, 0]
    models_a = [
        ("core1__lgbm_j_only_ro_tl", "RO+TL\n(uncal., J→L)"),
        ("core1__lgbm_j_only_ro_tl_platt", "RO+TL\n(+Platt, J→L)"),
        ("core1__lgbm_j_only_smote_platt", "SMOTE\n(+Platt, J→L)"),
        ("core3__Mod_Partial_SCORED_2007", "Mod. Partial\nSCORED"),
        ("core3__Tier_0_ZeroLab_LGBM", "Tier 0\nZero-Lab"),
        ("core3__Tier_1B_Common10_LGBM", "Tier 1B\nCommon-10"),
        ("core3__Tier_1C_CBC_LGBM", "Tier 1C\n+CBC Hgb"),
    ]
    xa = np.arange(len(models_a))
    auc_m, auc_s, ece_m, ece_s = [], [], [], []
    for k, _ in models_a:
        sa = df_ms[(df_ms["experiment_model"] == k) & (df_ms["metric"] == "roc_auc")].iloc[0]
        se = df_ms[(df_ms["experiment_model"] == k) & (df_ms["metric"] == "ece_10q")].iloc[0]
        auc_m.append(sa["mean"]); auc_s.append(sa["sd"])
        ece_m.append(se["mean"]); ece_s.append(se["sd"])

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax.errorbar(xa - 0.14, auc_m, yerr=auc_s, fmt="o", color=PAL["blue"], ms=7.2, lw=1.8, capsize=3.5, label="ROC-AUC (mean ± SD)")
    ax2.errorbar(xa + 0.14, ece_m, yerr=ece_s, fmt="s", color=PAL["red"], ms=6.8, lw=1.8, capsize=3.5, label="ECE 10-bin (mean ± SD)")
    ax.set_xticks(xa)
    ax.set_xticklabels([lbl for _, lbl in models_a], fontsize=7.5)
    ax.set_ylim(0.755, 0.818)
    ax2.set_ylim(-0.008, 0.255)
    ax.set_ylabel("Blind ROC-AUC (↑ better)", color=PAL["blue"])
    ax2.set_ylabel("Calibration Error ECE (↓ better)", color=PAL["red"])
    ax.grid(axis="y", alpha=0.22)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.6, frameon=True)
    ax.set_title("A. 10-Seed Algorithmic/CV Stability (Dot-and-SD, n=5,516)")

    # Panel B: Dot-and-SD Exact vs Legacy Conservative Conformal Rank (10 splits)
    ax = axes[0, 1]
    groups = ["18–44 CKD", "45–64 CKD", "65+ CKD", "Worst Race"]
    xg = np.arange(len(groups))
    offs = [-0.21, -0.07, 0.07, 0.21]
    series_b = [
        ("class_mondrian_cp", "exact_finite_sample", PAL["orange"], "s", "Class Mondrian (Exact)"),
        ("class_mondrian_cp", "legacy_conservative", "#e8a86b", "D", "Class Mondrian (Legacy)"),
        ("age_class_gc_mcp", "exact_finite_sample", PAL["blue"], "o", "Age×Class GC (Exact)"),
        ("age_class_gc_mcp", "legacy_conservative", "#76a8d9", "^", "Age×Class GC (Legacy)"),
    ]
    for off, (meth, rr, col, mk, lbl) in zip(offs, series_b):
        r = df_cf[(df_cf["method"] == meth) & (df_cf["rank_rule"] == rr)].iloc[0]
        means = [r["cov_18_44_mean"], r["cov_45_64_mean"], r["cov_65_plus_mean"], r["worst_race_ckd_cov_mean"]]
        sds = [r["cov_18_44_sd"], r["cov_45_64_sd"], r["cov_65_plus_sd"], r["worst_race_ckd_cov_sd"]]
        ax.errorbar(xg + off, means, yerr=sds, fmt=mk, color=col, ms=6.8, lw=1.7, capsize=3.0, label=lbl)
    ax.axhline(0.90, color="#111", ls="--", lw=1.2, label="90% Nominal Target")
    ax.set_xticks(xg)
    ax.set_xticklabels(groups, fontsize=8.4)
    ax.set_ylim(0.48, 1.04)
    ax.set_ylabel("Empirical CKD Coverage (Mean ± SD, 10 Splits)")
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="lower right", fontsize=7.4, frameon=True)
    ax.set_title("B. Exact Finite-Sample vs Conservative Rank (Race-Free GC-MCP)")

    # Panel C: Rao-Wu PSU-Stratified Survey 95% CIs (WTPH2YR Raw vs Post-Stratified)
    ax = axes[1, 0]
    m_ord = [
        ("Mod_Partial_SCORED_2007", "Mod. Partial\nSCORED ≥4"),
        ("Tier_1B_matched_to_SCORED_ge_4", "Tier 1B\n(Matched 48.3%)"),
        ("Tier_0_ZeroLab_LGBM", "Tier 0\n(Bayes 5:1)"),
        ("Tier_1B_Common10_LGBM_global", "Tier 1B\n(Bayes 5:1)"),
        ("Tier_1B_Common10_LGBM_race_age_mc", "Tier 1B\n(Race-Aware)"),
        ("Tier_1C_CBC_LGBM", "Tier 1C\n+CBC (5:1)"),
        ("KDIGO_Guideline_Rule", "KDIGO\nRule (60.2%)"),
    ]
    yc = np.arange(len(m_ord))
    off_c = 0.18
    for basis, dy, col, lbl in [
        ("raw_wtph2yr", -off_c, PAL["slate"], f"Raw WTPH2YR ({meta['raw_complete_case_millions']:.1f}M)"),
        ("post_stratified_wtph2yr", off_c, PAL["teal"], f"Post-Stratified WTPH2YR ({meta['post_stratified_millions']:.1f}M)"),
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
    ax.set_yticklabels([lbl for _, lbl in m_ord], fontsize=8.0)
    ax.set_xlabel("Undiagnosed US CKD Adults Detected (Millions, Rao–Wu 95% CI)")
    ax.grid(axis="x", alpha=0.22)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7.4, frameon=True)
    ax.set_title("C. Rao–Wu PSU-Cluster 95% CIs (WTPH2YR, 500 Replicates)")

    # Panel D: Dot-and-CI 50-Split Cross-Task Transfer (US Prevalent -> UAE 9-Yr Incident)
    ax = axes[1, 1]
    st_ord = [
        ("zero_shot_source", "Zero-Shot\nUS Source"),
        ("mumu_retrain_ro_tl", "Mumu RO+TL\nRetrain"),
        ("regularized_stacking_transfer", "Reg. Stacking\nTransfer"),
    ]
    xd = np.arange(len(st_ord))
    aucs, a_lo, a_hi, brs, b_lo, b_hi = [], [], [], [], [], []
    for sk, _ in st_ord:
        r = df_tw[df_tw["strategy"] == sk].iloc[0]
        aucs.append(r["roc_auc_mean"])
        a_lo.append(r["roc_auc_mean"] - r["roc_auc_ci_lo"])
        a_hi.append(r["roc_auc_ci_hi"] - r["roc_auc_mean"])
        brs.append(r["brier_mean"])
        b_lo.append(r["brier_mean"] - r["brier_ci_lo"])
        b_hi.append(r["brier_ci_hi"] - r["brier_mean"])
    ax_d2 = ax.twinx()
    ax_d2.spines["top"].set_visible(False)
    ax.errorbar(xd - 0.14, aucs, yerr=[a_lo, a_hi], fmt="o", color=PAL["blue"], ms=8.0, lw=2.0, capsize=4.0, label="ROC-AUC (95% Split Range)")
    ax_d2.errorbar(xd + 0.14, brs, yerr=[b_lo, b_hi], fmt="s", color=PAL["orange"], ms=7.4, lw=2.0, capsize=4.0, label="Brier Score (↓ better)")
    ax.set_xticks(xd)
    ax.set_xticklabels([lbl for _, lbl in st_ord], fontsize=8.6)
    ax.set_ylim(0.70, 0.87)
    ax_d2.set_ylim(0.06, 0.16)
    ax.set_ylabel("ROC-AUC (↑ better)", color=PAL["blue"])
    ax_d2.set_ylabel("Brier Score (↓ better)", color=PAL["orange"])
    ax.grid(axis="y", alpha=0.22)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_d2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.5, frameon=True)
    ax.set_title(f"D. 50-Split Cross-Task Transfer (NB p={nb_auc['p_value']:.3f} for ΔAUC)")

    fig.suptitle("Milestone 8 (Audit-Clean): Core-5 Statistical Rigor & Uncertainty Summary", fontsize=12.4, fontweight="bold", y=1.005)
    fig.tight_layout(pad=1.8)
    fig.savefig(FIG_DIR / "fig21_core5_publication_rigor.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Generated audit-clean dot-and-CI fig21_core5_publication_rigor.png!", flush=True)


if __name__ == "__main__":
    make_fig21()
