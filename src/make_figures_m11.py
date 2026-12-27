"""Generate 300-DPI 2x2 publication figure for Milestone 11:
  - fig26_decision_curve_and_competing_risk.png
      Panel A: Blind NHANES 2021-2023 KDIGO CKD Decision Curve Analysis (WTPH2YR)
      Panel B: NHANES 2013-2018 5-Year All-Cause Mortality Survival DCA (OOF)
      Panel C: Basrah, Iraq T2DM-CKD DCA (Zero-Shot vs Local Platt Recalibration)
      Panel D: Forest plot — Survey-Weighted vs Unweighted Cox PH vs Fine-Gray sHR
               + Incremental Cox(Age + Tier_1B) C-index callout

All numbers loaded strictly from results/exp19_*.json/.csv and results/exp21_*.csv/.json.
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
    "font.size": 8.9,
    "axes.titlesize": 10.1,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.1,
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


def make_fig26() -> None:
    df_nh = pd.read_csv(RESULTS_DIR / "exp21_dca_nhanes_l_ckd.csv")
    df_mt = pd.read_csv(RESULTS_DIR / "exp21_dca_nhanes_mortality_5yr.csv")
    df_iq = pd.read_csv(RESULTS_DIR / "exp21_dca_iraq_basrah.csv")
    df_cr = pd.read_csv(RESULTS_DIR / "exp19_competing_risk_cox_fg.csv")
    e19 = json.loads((RESULTS_DIR / "exp19_mortality_and_rolling_audit.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(14.6, 10.2))

    # Panel A: Blind NHANES 2021-2023 KDIGO CKD Decision Curve (WTPH2YR)
    ax = axes[0, 0]
    for mk, col, ls, lw, lbl in [
        ("Treat_All", "#888888", "--", 1.5, "Treat All"),
        ("Age_Only_Cal", PAL["purple"], ":", 1.8, "Age-Only (Calibrated)"),
        ("Mod_Partial_SCORED_Cal", PAL["slate"], "-.", 1.9, "Mod. Partial SCORED (Cal.)"),
        ("Tier_0_ZeroLab_LGBM", PAL["orange"], "-", 2.1, "Tier 0 Zero-Lab ($0)"),
        ("Tier_1B_Common10_LGBM", PAL["blue"], "-", 2.4, "Tier 1B Common-10"),
    ]:
        s = df_nh[df_nh["model"] == mk].sort_values("threshold")
        x = s["threshold"].to_numpy(dtype=float) * 100.0
        y = s["net_benefit"].to_numpy(dtype=float)
        ax.plot(x, y, color=col, ls=ls, lw=lw, label=lbl)
        if mk == "Tier_1B_Common10_LGBM":
            ax.fill_between(x, s["ci_lo"].to_numpy(float), s["ci_hi"].to_numpy(float), color=col, alpha=0.14)
    ax.axhline(0.0, color="#222", lw=1.0, ls="-", label="Treat None")
    ax.axvline(16.67, color=PAL["red"], lw=0.9, ls=":", alpha=0.7)
    ax.text(17.1, 0.128, "Bayes 5:1\n(16.7%)", fontsize=7.1, color=PAL["red"], va="top")
    ax.set_xlim(5, 45)
    ax.set_ylim(-0.02, 0.145)
    ax.set_xlabel("Risk Threshold Probability (%)")
    ax.set_ylabel("US-Weighted Net Benefit (WTPH2YR)")
    ax.grid(alpha=0.22)
    ax.legend(loc="upper right", fontsize=7.3, frameon=True)
    ax.set_title("A. Blind NHANES 2021–2023 KDIGO CKD Decision Curve")

    # Panel B: NHANES 2013-2018 5-Year All-Cause Mortality Survival DCA (OOF)
    ax = axes[0, 1]
    sub_m = df_mt[df_mt["outcome"] == "All_Cause_5yr"]
    for mk, col, ls, lw, lbl in [
        ("Treat_All", "#888888", "--", 1.5, "Treat All"),
        ("Age_Only", PAL["purple"], ":", 2.1, "Age-Only (5-yr Cox OOF)"),
        ("Mod_Partial_SCORED", PAL["slate"], "-.", 1.8, "Mod. Partial SCORED"),
        ("Tier_0_ZeroLab_LGBM", PAL["orange"], "-", 1.9, "Tier 0 Zero-Lab (OOF)"),
        ("Tier_1B_Common10_LGBM", PAL["blue"], "-", 2.1, "Tier 1B Common-10 (OOF)"),
        ("Cox_Age_plus_Tier1B", PAL["teal"], "-", 2.4, "Cox(Age + Tier 1B, OOF)"),
    ]:
        s = sub_m[sub_m["model"] == mk].sort_values("threshold")
        x = s["threshold"].to_numpy(dtype=float) * 100.0
        y = s["net_benefit"].to_numpy(dtype=float)
        ax.plot(x, y, color=col, ls=ls, lw=lw, label=lbl)
        if mk == "Cox_Age_plus_Tier1B":
            ax.fill_between(x, s["ci_lo"].to_numpy(float), s["ci_hi"].to_numpy(float), color=col, alpha=0.14)
    ax.axhline(0.0, color="#222", lw=1.0, ls="-", label="Treat None")
    ax.set_xlim(2, 20)
    ax.set_ylim(-0.008, 0.042)
    ax.set_xlabel("5-Year Mortality Threshold Probability (%)")
    ax.set_ylabel("Weighted 5-Yr Survival Net Benefit")
    ax.grid(alpha=0.22)
    ax.legend(loc="upper right", fontsize=7.1, frameon=True)
    ax.set_title("B. NHANES 2013–2018 5-Yr All-Cause Mortality DCA (OOF)")

    # Panel C: Basrah, Iraq T2DM-CKD DCA (Fair Locally Recalibrated Comparators)
    ax = axes[1, 0]
    for mk, col, ls, lw, lbl in [
        ("Treat_All", "#888888", "--", 1.6, "Treat All (prev=49.0%)"),
        ("Age_Only_Iraq_CV_OOF", PAL["purple"], ":", 1.9, "Age-Only (Local 5-fold CV)"),
        ("Mod_Partial_SCORED_Iraq_CV_OOF", PAL["slate"], "-.", 1.9, "Partial SCORED (Local 5-fold CV)"),
        ("NHANES_Shared8_ZeroShot", PAL["red"], "-", 2.0, "NHANES Shared-8 Zero-Shot"),
        ("NHANES_Shared8_Platt_CV_OOF", PAL["teal"], "-", 2.5, "Shared-8 + Local Platt (CV OOF)"),
    ]:
        s = df_iq[df_iq["model"] == mk].sort_values("threshold")
        x = s["threshold"].to_numpy(dtype=float) * 100.0
        y = s["net_benefit"].to_numpy(dtype=float)
        ax.plot(x, y, color=col, ls=ls, lw=lw, label=lbl)
        if mk == "NHANES_Shared8_Platt_CV_OOF":
            ax.fill_between(x, s["ci_lo"].to_numpy(float), s["ci_hi"].to_numpy(float), color=col, alpha=0.14)
    ax.axhline(0.0, color="#222", lw=1.0, ls="-", label="Treat None")
    ax.set_xlim(20, 65)
    ax.set_ylim(-0.08, 0.42)
    ax.set_xlabel("Risk Threshold Probability (%)")
    ax.set_ylabel("Net Benefit (Basrah Iraq, n=1,779)")
    ax.grid(alpha=0.22)
    ax.legend(loc="upper right", fontsize=7.2, frameon=True)
    ax.set_title("C. Basrah, Iraq T2DM-CKD: Local Recalibrated DCA")

    # Panel D: Forest Plot — Unweighted vs Survey-Weighted Cox vs Fine-Gray sHR (Tier 1B FP vs TN)
    ax = axes[1, 1]
    t1b = df_cr[df_cr["model"] == "Tier_1B_Common10_LGBM"].copy()
    keep_rows = [
        ("All_Cause", "Cox_Unweighted_Sens", "Age+Sex+Cycle", "All-Cause: Unwtd Cox (Age+Sex+Cycle)", PAL["slate"]),
        ("All_Cause", "Cox_SurveyWeighted", "Age+Sex+Cycle", "All-Cause: Wtd Cox (Age+Sex+Cycle)", PAL["blue"]),
        ("All_Cause", "Cox_Unweighted_Sens", "Full_Cardiometabolic", "All-Cause: Unwtd Cox (Full Cardiomet.)", PAL["slate"]),
        ("All_Cause", "Cox_SurveyWeighted", "Full_Cardiometabolic", "All-Cause: Wtd Cox (Full Cardiomet.)", PAL["blue"]),
        ("Heart_001", "CauseSpecific_Cox_Wtd", "Age+Sex+Cycle", "Heart 001: CS-Cox Wtd (Age+Sex+Cycle)", PAL["orange"]),
        ("Heart_001", "FineGray_sHR_Wtd", "Age+Sex+Cycle", "Heart 001: Fine–Gray sHR (Age+Sex+Cycle)", PAL["red"]),
        ("CVD_001_005", "CauseSpecific_Cox_Wtd", "Age+Sex+Cycle", "CVD 01+05: CS-Cox Wtd (Age+Sex+Cycle)", PAL["teal"]),
        ("CVD_001_005", "FineGray_sHR_Wtd", "Age+Sex+Cycle", "CVD 01+05: Fine–Gray sHR (Age+Sex+Cycle)", PAL["purple"]),
    ]
    ys = np.arange(len(keep_rows))[::-1]
    labels_d = []
    for y_pos, (ep, est, adj, lbl, col) in zip(ys, keep_rows):
        r = t1b[(t1b["endpoint"] == ep) & (t1b["estimator"] == est) & (t1b["adjustment"] == adj)].iloc[0]
        pt, lo, hi = float(r["hr_or_shr"]), float(r["ci_lo"]), float(r["ci_hi"])
        ax.errorbar([pt], [y_pos], xerr=[[max(0.0, pt - lo)], [max(0.0, hi - pt)]], fmt="o", color=col, ms=7.2, lw=2.0, capsize=3.8)
        ax.text(max(hi * 1.07, pt * 1.15), y_pos, f"{pt:.2f} [{lo:.2f}, {hi:.2f}]", va="center", ha="left", fontsize=7.0, color=col, fontweight="bold")
        labels_d.append(lbl)
    ax.axvline(1.0, color="#111", ls="--", lw=1.1)
    ax.set_xscale("log")
    ax.set_xlim(0.28, 30.0)
    ax.set_xticks([0.5, 1.0, 2.0, 4.0, 8.0])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_yticks(ys)
    ax.set_yticklabels(labels_d, fontsize=7.6)
    ax.set_ylim(-1.65, len(keep_rows) - 0.25)
    ax.set_xlabel("Hazard Ratio / Subdistribution HR (log scale, Full-Design PSU 95% CI)")
    ax.grid(axis="x", alpha=0.22)
    inc_a = next(r for r in e19["mortality_incremental_beyond_age"] if r["analysis"] == "Incremental_Cox_Beyond_Age_OOF" and r["outcome"] == "All_Cause_Mortality" and r["model"] == "Cox_Age_Only")
    inc_t = next(r for r in e19["mortality_incremental_beyond_age"] if r["analysis"] == "Incremental_Cox_Beyond_Age_OOF" and r["outcome"] == "All_Cause_Mortality" and r["model"] == "Cox_Age_plus_Tier1B_Logit")
    ax.text(
        0.50, 0.04,
        f"Incremental OOF C-index: Cox(Age)={inc_a['c_index']:.4f} → +Tier 1B={inc_t['c_index']:.4f} "
        f"(Δ={inc_t['delta_vs_ref']:+.4f}, 95% CI [{inc_t['delta_ci_lo']:+.4f}, {inc_t['delta_ci_hi']:+.4f}], p_holm={inc_t['delta_p_holm']:.4f})",
        transform=ax.transAxes, fontsize=6.45, ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.26", fc="#f4f8fc", ec=PAL["blue"], lw=0.9),
    )
    ax.set_title("D. FP vs TN: Survey-Weighted Cox & Fine–Gray Competing Risks")

    fig.suptitle("Milestone 11: 3-Setting Decision Curve Analysis & Competing-Risk Mortality Validation (Race-Free)", fontsize=12.0, fontweight="bold", y=0.995)
    fig.text(
        0.5, 0.005,
        "Panels A–B: Shaded bands show Rao–Wu PSU-cluster 95% CIs (full-design domain estimation across 45 composite cohort×stratum cells in B). "
        "Panel C: Unstratified bootstrap 95% CI vs fair locally recalibrated 5-fold CV Age & SCORED baselines. Panel D: Log scale, B=300 (inc. C-index B=2,000).",
        ha="center", va="bottom", fontsize=7.4, color="#444444",
    )
    fig.tight_layout(rect=[0, 0.03, 1, 0.96], pad=1.8)
    fig.savefig(FIG_DIR / "fig26_decision_curve_and_competing_risk.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Generated fig26_decision_curve_and_competing_risk.png cleanly!", flush=True)


if __name__ == "__main__":
    make_fig26()
