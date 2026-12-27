"""Generate 2 publication-quality 300-DPI figures for Milestone 5 (fig16 & fig17).

All figures read directly from verified CSV/JSON files inside results/.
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
}


def make_fig16() -> None:
    """Fig 16: EKFC/Age-Adapted Sensitivity & 6-Tier 2025-2026 Biomarker Ladder."""
    df_d = pd.read_csv(RESULTS_DIR / "exp12_definition_sensitivity.csv")
    df_t = pd.read_csv(RESULTS_DIR / "exp12_six_tier_ladder.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0))

    # Panel A: CKD-EPI 2021 vs EKFC 2021 vs Age-Adapted (LightGBM)
    ax = axes[0]
    order = ["ckd_kdigo", "ckd_ekfc_kdigo", "ckd_age_adapted"]
    lbls = ["CKD-EPI 2021\n(fixed <60)", "EKFC 2021\n(fixed <60)", "Age-Adapted\n(<75/<60/<45)"]
    sub_d = df_d[df_d["model"] == "lgbm"].set_index("target").loc[order]
    x = np.arange(3)
    w = 0.24
    b1 = ax.bar(x - w, sub_d["prev_18_44_pct"], w, color=PAL["teal"], alpha=0.88, label="Prev 18–44 (%)")
    b2 = ax.bar(x, sub_d["prev_65_plus_pct"], w, color=PAL["orange"], alpha=0.88, label="Prev 65+ (%)")
    b3 = ax.bar(x + w, sub_d["roc_auc"] * 100.0, w, color=PAL["blue"], alpha=0.90, label="ROC-AUC (×100)")
    for bars, fmt in [(b1, "{:.1f}"), (b2, "{:.1f}"), (b3, "{:.1f}")]:
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.0, fmt.format(h), ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(lbls)
    ax.set_ylim(0, 98)
    ax.set_ylabel("Prevalence (%)  /  ROC-AUC × 100")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", frameon=True, fontsize=7.9, ncol=2)
    ax.set_title("A. Equation & Age-Adapted CKD Sensitivity (MERWACS)")

    # Panel B: Extended 6-Tier Clinical & 2025-2026 Metabolic Biomarker Ladder
    ax = axes[1]
    t_ord = [
        "Tier_0_Basic", "Tier_0_NonInvasive_Plus", "Tier_1B_Common10",
        "Tier_1C_CBC", "Tier_2A_UricAcid_Metab", "Tier_2B_RoutineNoRenal",
    ]
    t_lbls = ["T0 Basic\n(8, $0)", "T0+ WHtR\n& PP (10, $0)", "T1B Comm.\n(10)", "T1C +CBC\n(11)", "T2A +Uric\nAcid (15)", "T2B +Alb.\n(16)"]
    sub_l = df_t[df_t["model"] == "lgbm"].set_index("tier").loc[t_ord]
    sub_x = df_t[df_t["model"] == "xgb"].set_index("tier").loc[t_ord]
    xt = np.arange(len(t_ord))

    ax.plot(xt, sub_l["roc_auc"], "o-", color=PAL["blue"], lw=2.2, ms=7, label="LightGBM ROC-AUC")
    ax.plot(xt, sub_x["roc_auc"], "s--", color=PAL["teal"], lw=2.0, ms=6.5, label="XGBoost ROC-AUC")
    ax.axhline(0.7688, color=PAL["slate"], ls=":", lw=1.3, label="Mod. Partial SCORED (0.769)")
    ax.axhline(0.7300, color=PAL["red"], ls="-.", lw=1.2, alpha=0.75, label="MERWACS ext. upper (0.73)")
    ax.set_xticks(xt)
    ax.set_xticklabels(t_lbls, fontsize=7.6)
    ax.set_ylim(0.715, 0.875)
    ax.set_ylabel("Blind NHANES 2021–23 ROC-AUC (No Renal Labs)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right", frameon=True, fontsize=7.4)
    ax.set_title("B. 6-Tier Zero-Lab & Metabolic Surrogate Ladder")

    fig.tight_layout(pad=1.6)
    fig.savefig(FIG_DIR / "fig16_ekfc_age_adapted_and_biomarker_ladder.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig17() -> None:
    """Fig 17: Online ACI Shift Recovery & Cross-Task UAE Tawam Unlabeled Conformal Comparison."""
    df_st = pd.read_csv(RESULTS_DIR / "exp13_online_aci_stream.csv")
    e13 = json.loads((RESULTS_DIR / "exp13_shift_conformal_readiness.json").read_text(encoding="utf-8"))
    shock_t = e13["online_aci_shock_t"]
    tw = pd.DataFrame(e13["tawam_weighted_conformal"])

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.1), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Online ACI vs Static Split Conformal under abrupt shift @ t=2500
    ax = axes[0]
    t = df_st["t"]
    ax.plot(t, df_st["static_marginal"], color=PAL["red"], lw=2.0, alpha=0.90, label="Static Marginal CP (P2=0.873)")
    ax.plot(t, df_st["static_mondrian"], color=PAL["orange"], lw=1.9, ls="--", label="Static Mondrian (P2=0.880, CKD=0.996)")
    ax.plot(t, df_st["aci_marginal_g002"], color=PAL["blue"], lw=2.1, label="Online ACI Marginal γ=0.02 (P2=0.897)")
    ax.plot(t, df_st["aci_mondrian_g002"], color=PAL["teal"], lw=2.0, ls=":", label="Online ACI Mondrian γ=0.02 (P2=0.899)")
    ax.axhline(0.90, color="#111", ls="--", lw=1.1, alpha=0.7, label="90% Nominal Target")
    ax.axvline(shock_t, color="#444", ls="-.", lw=1.3)
    ax.text(shock_t + 60, 0.72, "Abrupt High-Risk\nReferral Shock →", fontsize=7.6, color="#333", fontweight="bold")
    ax.set_xlabel("Streaming Patient Index (Blind NHANES 2021–23)")
    ax.set_ylabel("Rolling 250-Patient Coverage")
    ax.set_ylim(0.68, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", frameon=True, fontsize=7.1)
    ax.set_title("A. Online ACI vs Static Baselines Under Abrupt Shift")

    # Panel B: Apples-to-apples Unlabeled Conformal Comparison (US prev -> UAE Tawam 9-yr incident)
    ax = axes[1]
    order = [
        "unweighted_us_marginal_cp",
        "weighted_us_marginal_cp",
        "unweighted_us_mondrian_cp",
        "weighted_us_mondrian_cp",
    ]
    tw_s = tw.set_index("method").loc[order]
    lbls = ["Unweighted\nMarginal", "Weighted\nMarginal", "Unweighted\nMondrian", "Weighted\nMondrian"]
    x = np.arange(len(order))
    w = 0.25
    b1 = ax.bar(x - w, tw_s["marginal_coverage"], w, color=PAL["blue"], alpha=0.90, label="Marginal Cov")
    b2 = ax.bar(x, tw_s["class1_ckd_coverage"], w, color=PAL["orange"], alpha=0.90, label="Incident CKD Cov (n=56)")
    b3 = ax.bar(x + w, tw_s["pct_conf_neg_0"] / 100.0, w, color=PAL["teal"], alpha=0.88, label="Conf. Rule-Out {0}")
    for bars in [b1, b2, b3]:
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.0, rotation=90)
    ax.axhline(0.90, color="#111", ls="--", lw=1.1, label="90% Nominal Target")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=8.1)
    ax.set_ylim(0.0, 1.24)
    ax.set_ylabel("Empirical Coverage / Rule-Out Fraction")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper center", frameon=True, fontsize=7.3, ncol=2)
    ax.set_title("B. US Prevalent → UAE 9-yr Incident Conformal (No Tawam Labels)")

    fig.tight_layout(pad=1.6)
    fig.savefig(FIG_DIR / "fig17_shift_adaptive_conformal_and_readiness.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    make_fig16()
    make_fig17()
    print("Generated fig16 & fig17 cleanly in figures/", flush=True)


if __name__ == "__main__":
    main()
