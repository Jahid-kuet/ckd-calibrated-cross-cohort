"""Generate 300-DPI 2x2 publication figure for Milestone 9 (fig22).

Strictly race-free survey-design-aware conformal & fixed lab-test budget plots.
All data read strictly from results/exp18_*.csv and exp18_*.json.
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
    "green": "#27ae60",
}


def make_fig22() -> None:
    df_sd = pd.read_csv(RESULTS_DIR / "exp18_survey_conformal_comparison.csv")
    df_fr = pd.read_csv(RESULTS_DIR / "exp18_test_budget_frontier.csv")
    df_mt = pd.read_csv(RESULTS_DIR / "exp18_test_budget_matched.csv")
    df_sv = pd.read_csv(RESULTS_DIR / "exp18_tests_saved_matched_sens.csv")

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 10.0))

    # Panel A: Dot-and-CI Survey-Design-Aware vs Unweighted Conformal (Race-Free)
    ax = axes[0, 0]
    metrics_a = [
        ("w_ckd_cov", "All CKD"),
        ("w_cov_18_44", "18–44 CKD"),
        ("w_cov_45_64", "45–64 CKD"),
        ("w_cov_65_plus", "65+ CKD"),
        ("w_worst_race_cov", "Worst Race"),
    ]
    methods_a = [
        ("unweighted_class_mondrian", -0.21, PAL["slate"], "s", "Unweighted Class Mondrian"),
        ("survey_weighted_class_mondrian", -0.07, PAL["orange"], "D", "Survey-Wtd Class Mondrian"),
        ("unweighted_age_class_gc_mcp", 0.07, PAL["blue"], "^", "Unweighted Age×Class GC"),
        ("sd_age_class_gc_mcp", 0.21, PAL["teal"], "o", "SD-GC-MCP (Survey-Wtd)"),
    ]
    xa = np.arange(len(metrics_a))
    for mk, off, col, shp, lbl in methods_a:
        r = df_sd[df_sd["method"] == mk].iloc[0]
        pts = [float(r[k]) for k, _ in metrics_a]
        lo_e = [float(r[k]) - float(r[f"{k}_ci_lo"]) for k, _ in metrics_a]
        hi_e = [float(r[f"{k}_ci_hi"]) - float(r[k]) for k, _ in metrics_a]
        ax.errorbar(xa + off, pts, yerr=[lo_e, hi_e], fmt=shp, color=col, ms=6.6, lw=1.7, capsize=3.0, label=lbl)
    ax.axhline(0.90, color="#111", ls="--", lw=1.1, label="90% Nominal Target")
    ax.set_xticks(xa)
    ax.set_xticklabels([lbl for _, lbl in metrics_a], fontsize=8.3)
    ax.set_ylim(0.45, 1.04)
    ax.set_ylabel("US-Weighted Empirical Coverage (Rao–Wu 95% CI)")
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="lower right", fontsize=7.3, frameon=True)
    ax.set_title("A. Design-Weighted Group Conformal Heuristic (Race-Free)")

    # Panel B: Dev-Cal Frozen Lab-Test Budget Frontier (Overall CKD Missed / 1,000 US Adults)
    ax = axes[0, 1]
    for c_key, col, fmt, lbl in [
        ("Mod_Partial_SCORED_2007", PAL["slate"], "s--", "Mod. Partial SCORED (discrete)"),
        ("Tier_0_ZeroLab_LGBM", PAL["orange"], "^-", "Tier 0 Zero-Lab ($0)"),
        ("Tier_1B_Common10_LGBM", PAL["blue"], "o-", "Tier 1B Common-10"),
        ("SD_AgeClass_GC_MCP", PAL["teal"], "D:", "SD-GC-MCP (α sweep)"),
    ]:
        sub = df_fr[df_fr["curve"] == c_key].sort_values("tests_per_1000")
        ax.plot(sub["tests_per_1000"], sub["ckd_missed_per_1000"], fmt, color=col, lw=2.0, ms=6.0, label=lbl)
    # Mark KDIGO guideline rule operating point
    kd_r = df_mt[(df_mt["budget_label"] == "Budget_KDIGO_Rule") & (df_mt["policy"] == "KDIGO_Guideline_Rule")].iloc[0]
    ax.scatter([kd_r["tests_per_1000"]], [kd_r["ckd_missed_per_1000"]], color=PAL["red"], marker="*", s=200, zorder=6, label="KDIGO Rule")
    ax.set_xlabel("Realized Blind Confirmatory Tests / 1,000 US Adults (WTPH2YR)")
    ax.set_ylabel("CKD Cases Missed / 1,000 US Adults (↓ better)")
    ax.grid(alpha=0.22)
    ax.legend(loc="upper right", fontsize=7.5, frameon=True)
    ax.set_title("B. Dev-Cal Frozen Lab-Budget Frontier (Overall CKD Missed)")

    # Panel C: Young-Adult (18–44) CKD Missed / 1,000 Young Adults
    ax = axes[1, 0]
    for c_key, col, fmt, lbl in [
        ("Mod_Partial_SCORED_2007", PAL["slate"], "s--", "Mod. Partial SCORED (discrete)"),
        ("Tier_0_ZeroLab_LGBM", PAL["orange"], "^-", "Tier 0 Zero-Lab ($0)"),
        ("Tier_1B_Common10_LGBM", PAL["blue"], "o-", "Tier 1B Common-10"),
        ("SD_AgeClass_GC_MCP", PAL["teal"], "D:", "SD-GC-MCP (Age-Aware)"),
    ]:
        sub = df_fr[df_fr["curve"] == c_key].sort_values("tests_per_1000")
        ax.plot(sub["tests_per_1000"], sub["young_18_44_ckd_missed_per_1000_young"], fmt, color=col, lw=2.0, ms=6.0, label=lbl)
    ax.scatter([kd_r["tests_per_1000"]], [kd_r["young_18_44_ckd_missed_per_1000_young"]], color=PAL["red"], marker="*", s=200, zorder=6, label="KDIGO Rule")
    ax.set_xlabel("Realized Blind Overall Confirmatory Tests / 1,000 US Adults")
    ax.set_ylabel("Young-Adult CKD Missed / 1,000 (Age 18–44, ↓)")
    ax.grid(alpha=0.22)
    ax.legend(loc="upper right", fontsize=7.5, frameon=True)
    ax.set_title("C. Young-Adult (18–44) Safeguard Across Lab Budgets")

    # Panel D: Diverging Paired Rao-Wu 95% CIs — Blind Tests Saved (Frozen on 2013–18 Dev-Cal)
    ax = axes[1, 1]
    ys = np.arange(len(df_sv))
    pts = df_sv["tests_saved_per_1000"].to_numpy(dtype=float)
    lo_e = pts - df_sv["tests_saved_ci_lo"].to_numpy(dtype=float)
    hi_e = df_sv["tests_saved_ci_hi"].to_numpy(dtype=float) - pts
    lbls = [
        f"{'T0' if 'Tier_0' in r['model'] else 'T1B'} vs {'SCORED≥4' if 'SCORED' in r['matched_to_reference'] else 'KDIGO'}\n"
        f"(cal {r['cal_target_w_sensitivity']:.3f} → blind {r['blind_model_w_sensitivity']:.3f}, Δ{r['delta_blind_w_sensitivity']:+.3f})"
        for _, r in df_sv.iterrows()
    ]
    x_min = min(float(df_sv["tests_saved_ci_lo"].min()) - 28.0, -85.0)
    x_max = max(float(df_sv["tests_saved_ci_hi"].max()) + 28.0, 105.0)
    for i in range(len(df_sv)):
        col = PAL["red"] if pts[i] < 0 else (PAL["blue"] if "Tier_1B" in df_sv.iloc[i]["model"] else PAL["orange"])
        ax.errorbar([pts[i]], [ys[i]], xerr=[[lo_e[i]], [hi_e[i]]], fmt="o", color=col, ms=8.0, lw=2.2, capsize=4.5)
        us_m = float(df_sv.iloc[i]["us_millions_tests_saved"])
        ax.text(
            pts[i], ys[i] + 0.19,
            f"{pts[i]:+.1f}/1k ({us_m:+.1f}M US)",
            ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=col,
        )
    ax.axvline(0.0, color="#111", ls="--", lw=1.1)
    ax.set_xlim(x_min, x_max)
    ax.set_yticks(ys)
    ax.set_yticklabels(lbls, fontsize=7.9)
    ax.set_ylim(-0.65, len(df_sv) - 0.15)
    ax.text(x_min + 3.0, -0.53, "← Extra tests (sens overshoot)", fontsize=7.1, color=PAL["red"], va="center", ha="left")
    ax.text(x_max - 3.0, -0.53, "Tests saved →", fontsize=7.1, color=PAL["teal"], va="center", ha="right")
    ax.set_xlabel("Blind Lab Tests Saved per 1,000 US Adults (Rao–Wu 95% CI)")
    ax.grid(axis="x", alpha=0.22)
    ax.set_title("D. Blind Tests Saved (Frozen on 2013–18 Dev-Cal)")

    fig.suptitle("Milestone 9: Design-Weighted Conformal Heuristic & Dev-Cal-Frozen Lab-Budget Audit (Race-Free)", fontsize=12.1, fontweight="bold", y=0.995)
    fig.text(
        0.5, 0.005,
        "Note: All Part B thresholds & SD-GC-MCP α are frozen strictly on 2013–2018 dev-cal (w_cal = WTMEC2YR/3.0; zero blind-test leakage). "
        "Discrete Mod. Partial SCORED integer cutoffs create flat steps in Panels B–C; SCORED≥4 and KDIGO Rule are distinct clinical operating points.",
        ha="center", va="bottom", fontsize=7.9, color="#444444",
    )
    fig.tight_layout(rect=[0, 0.03, 1, 0.97], pad=1.8)
    fig.savefig(FIG_DIR / "fig22_survey_conformal_and_test_budget.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Generated fig22_survey_conformal_and_test_budget.png cleanly!", flush=True)


if __name__ == "__main__":
    make_fig22()
