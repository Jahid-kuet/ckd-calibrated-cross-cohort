"""Generate 2 publication-quality 300-DPI figures for Milestone 6 (fig18 & fig19)."""

from __future__ import annotations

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
}


def make_fig18() -> None:
    """Fig 18: Simultaneous Intersectional Conformal & Modifiable Counterfactual Recourse."""
    df_ic = pd.read_csv(RESULTS_DIR / "exp14_intersectional_conformal.csv")
    df_cf = pd.read_csv(RESULTS_DIR / "exp14_counterfactual_recourse.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0))

    # Panel A: LightGBM Simultaneous Worst-Age, Worst-Race & Worst-Sex CKD Coverage
    ax = axes[0]
    sub = df_ic[df_ic["model"] == "lgbm"].set_index("method")
    m_ord = ["class_mondrian_cp", "age_class_gc_mcp", "race_class_gc_mcp", "hierarchical_eb_gc_mcp", "max_envelope_gc_mcp"]
    m_lbls = ["Class\nMondrian", "Age×Class\nGC-MCP", "Race×Class\nGC-MCP", "Hierarchical\nEB GC-MCP", "Max-Envelope\nGC-MCP"]
    x = np.arange(len(m_ord))
    w = 0.25
    b1 = ax.bar(x - w, sub.loc[m_ord, "worst_age_ckd_cov"], w, color=PAL["orange"], alpha=0.90, label="Worst Age Band")
    b2 = ax.bar(x, sub.loc[m_ord, "worst_race_ckd_cov"], w, color=PAL["teal"], alpha=0.90, label="Worst Race/Ethnicity")
    b3 = ax.bar(x + w, sub.loc[m_ord, "simultaneous_worst_marginal"], w, color=PAL["blue"], alpha=0.92, label="Simultaneous Min")
    for bars in [b1, b2, b3]:
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=6.4, rotation=90)
    ax.axhline(0.90, color="#111", ls="--", lw=1.2, label="90% Target")
    ax.set_xticks(x)
    ax.set_xticklabels(m_lbls, fontsize=8.1)
    ax.set_ylim(0.45, 1.24)
    ax.set_ylabel("Empirical Worst-Subgroup CKD Coverage")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper center", frameon=True, fontsize=7.6, ncol=2)
    ax.set_title("A. Closing Age & Race Conformal Gaps Simultaneously")

    # Panel B: Modifiable-Only Counterfactual Recourse
    ax = axes[1]
    dfc = df_cf.sort_values("relative_risk_reduction_pct", ascending=True).reset_index(drop=True)
    yp = np.arange(len(dfc))
    cols = [PAL["purple"] if "Combined" in l else PAL["teal"] for l in dfc["label"]]
    bars = ax.barh(yp, dfc["relative_risk_reduction_pct"], color=cols, height=0.58, alpha=0.90)
    for i, r in dfc.iterrows():
        ax.text(
            r["relative_risk_reduction_pct"] + 0.6, i,
            f"−{r['relative_risk_reduction_pct']:.1f}% rel  |  {r['pct_reclassified_below_bayes5']:.1f}% < 0.167",
            va="center", fontsize=7.9, fontweight="bold",
        )
    ax.set_yticks(yp)
    ax.set_yticklabels(dfc["label"], fontsize=8.5)
    ax.set_xlim(0, max(dfc["relative_risk_reduction_pct"]) * 1.62)
    ax.set_xlabel("Mean Relative CKD Risk Reduction Among Flagged Patients (%)")
    ax.grid(axis="x", alpha=0.25)
    ax.set_title("B. Modifiable Counterfactual Recourse (Immutable Frozen)")

    fig.tight_layout(pad=1.6)
    fig.savefig(FIG_DIR / "fig18_intersectional_conformal_and_recourse.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig19() -> None:
    """Fig 19: Health-Economic Cost-Effectiveness Frontier (Survey-Weighted) & 10-Bin Murphy Brier."""
    df_he = pd.read_csv(RESULTS_DIR / "exp15_health_economics.csv")
    df_br = pd.read_csv(RESULTS_DIR / "exp15_brier_decomposition.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0))

    # Panel A: US CMS Cost per 10k vs Undiagnosed CKD Detected per 10k (CDC WTMEC2YR weighted)
    ax = axes[0]
    us = df_he[df_he["setting"] == "US_CMS_Medicare_USD"].copy()
    short = {
        "Universal_Lab_Testing": "Universal\n(100%)",
        "KDIGO_Guideline_Rule": "KDIGO Rule",
        "Mod_Partial_SCORED_ge_4_CBC_new": "Mod. SCORED\n(+CBC)",
        "Mod_Partial_SCORED_ge_4_EHR": "Mod. SCORED\n(EHR)",
        "Tier0_ZeroLab_Bayes5": "T0 Zero-Lab\n(Bayes 5:1)",
        "Tier0_ZeroLab_Bayes10": "T0 Zero-Lab\n(Bayes 10:1)",
        "Tier0_Conformal_TwoStage": "T0 Conformal\n(90% Env.)",
        "Tier1B_Common10_EHR": "T1B (EHR)",
        "Tier1B_Common10_NewLabs": "T1B\n(New Labs)",
    }
    offsets = {
        "Universal_Lab_Testing": (-18, 12),
        "KDIGO_Guideline_Rule": (10, -10),
        "Mod_Partial_SCORED_ge_4_CBC_new": (12, -8),
        "Mod_Partial_SCORED_ge_4_EHR": (10, -34),
        "Tier0_ZeroLab_Bayes5": (-2, 18),
        "Tier0_ZeroLab_Bayes10": (-56, 12),
        "Tier0_Conformal_TwoStage": (-76, -12),
        "Tier1B_Common10_EHR": (-18, -32),
        "Tier1B_Common10_NewLabs": (-26, 14),
    }
    for _, r in us.iterrows():
        pol = r["policy"]
        col = PAL["blue"] if "Tier0" in pol else (PAL["teal"] if "Tier1B" in pol else (PAL["red"] if "Universal" in pol else PAL["orange"]))
        mk = "o" if ("Tier0" in pol or "Tier1B" in pol) else "s"
        ax.scatter(r["cost_per_10k_usd"] / 1000.0, r["undiag_detected_per_10k"], s=110, color=col, marker=mk, edgecolor="#111", lw=0.7, zorder=4)
        dx, dy = offsets.get(pol, (6, 6))
        ax.annotate(short.get(pol, pol), (r["cost_per_10k_usd"] / 1000.0, r["undiag_detected_per_10k"]),
                    xytext=(dx, dy), textcoords="offset points", fontsize=6.9, fontweight="bold", color="#222",
                    arrowprops=dict(arrowstyle="-", color="#777", lw=0.6))
    ax.set_xlabel("Total Screening Cost per 10,000 Adults (US CMS, $ Thousands)")
    ax.set_ylabel("Undiagnosed CKD Detected / 10k (WTMEC2YR)")
    ax.set_xlim(38, 355)
    ax.set_ylim(735, 1300)
    ax.grid(alpha=0.25)
    ax.set_title("A. Survey-Weighted Cost Frontier (US CMS Medicare)")

    # Panel B: Binned 10-Bin Murphy (1973) Brier Decomposition (Reliability vs Resolution)
    ax = axes[1]
    sub_b = df_br.sort_values("brier", ascending=False).reset_index(drop=True)
    yb = np.arange(len(sub_b))
    w = 0.36
    lbl_map = {
        "xgb__ro_tl": "XGB RO+TL",
        "xgb__smote": "XGB SMOTE",
        "Mod_Partial_SCORED_2007": "Mod. Partial SCORED",
        "xgb__raw": "XGB Raw",
        "lgbm__Tier_0_Basic": "LGBM T0 ($0)",
        "lgbm__raw_platt": "LGBM Platt",
        "lgbm__race_age_multical": "LGBM Multical",
        "lgbm__Tier_2B_RoutineNoRenal": "LGBM T2B (+UA)",
    }
    ax.barh(yb + w / 2, sub_b["reliability"], w, color=PAL["red"], alpha=0.88, label="Reliability Error (↓ better)")
    ax.barh(yb - w / 2, sub_b["resolution"], w, color=PAL["teal"], alpha=0.88, label="Resolution (↑ better)")
    ax.set_yticks(yb)
    ax.set_yticklabels([lbl_map.get(m, m) for m in sub_b["model"]], fontsize=8.4)
    ax.set_xlabel("Brier Component Value (UNC = 0.1422 fixed)")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right", frameon=True, fontsize=7.9)
    ax.set_title("B. 10-Bin Murphy (1973) Brier Decomposition")

    fig.tight_layout(pad=1.6)
    fig.savefig(FIG_DIR / "fig19_health_economics_and_brier_decomp.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    make_fig18()
    make_fig19()
    print("Generated fig18 & fig19 cleanly in figures/", flush=True)


if __name__ == "__main__":
    main()
