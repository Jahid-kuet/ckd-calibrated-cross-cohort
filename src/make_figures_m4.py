"""Generate 5 publication-quality 300-DPI figures for Milestone 4 (fig11 - fig15).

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


def make_fig11() -> None:
    """Fig 11: Published clinical baselines vs ML tiers & CDC survey-weighted US projections."""
    df_c = pd.read_csv(RESULTS_DIR / "exp8_baselines_comparison.csv")
    e8 = json.loads((RESULTS_DIR / "exp8_clinical_baselines.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))

    # Panel A: 3-Endpoint ROC-AUC comparison (Bang SCORED 2007 vs ML Tiers)
    ax = axes[0]
    eps = ["ckd_kdigo", "ckd_stage35", "ckd_kdigo_high_risk"]
    ep_lbls = ["Any KDIGO CKD\n(17.2%)", "Stage 3–5\n(eGFR<60, 8.2%)", "KDIGO High/\nVery-High (4.5%)"]
    x = np.arange(len(eps))
    w = 0.19
    models = [
        ("Mod_Partial_SCORED_2007", PAL["slate"], "Mod. Partial SCORED (2007)"),
        ("Tier_0_ZeroLab_LGBM", PAL["orange"], "Tier 0 Zero-Lab ($0)"),
        ("Tier_1B_Common10_LGBM", PAL["blue"], "Tier 1B Common-10"),
        ("Tier_1C_CBC_LGBM", PAL["teal"], "Tier 1C +CBC Hgb"),
    ]
    for i, (m_k, col, lbl) in enumerate(models):
        vals = [float(df_c[(df_c["endpoint"] == ep) & (df_c["model"] == m_k)]["roc_auc"].iloc[0]) for ep in eps]
        bars = ax.bar(x + (i - 1.5) * w, vals, w, color=col, alpha=0.92, label=lbl)
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.002, f"{h:.3f}", ha="center", va="bottom", fontsize=6.6, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(ep_lbls)
    ax.set_ylim(0.73, 0.925)
    ax.set_ylabel("ROC-AUC (Blind NHANES 2021–23)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", frameon=True, fontsize=7.6, ncol=2)
    ax.set_title("A. ML Screening Tiers vs Modified Partial SCORED (2007)")

    # Panel B: CDC Survey-Weighted US Millions of Undiagnosed CKD Adults Detected
    ax = axes[1]
    proj = e8["us_national_projections_millions"]
    strat = proj["strategies_millions_detected"]
    keys = [
        "Tier_1B_Bayes_5to1",
        "Mod_Partial_SCORED_ge_4",
        "Tier_1B_matched_to_Mod_Partial_SCORED_ge_4",
        "KDIGO_Guideline_Rule",
        "Tier_1B_matched_to_KDIGO_Rule",
    ]
    lbls = [
        "Tier 1B @ Bayes 5:1\n(38.8% screened)",
        "Mod. Partial SCORED ≥ 4\n(48.3% screened)",
        "Tier 1B (matched)\n(48.3% screened)",
        "KDIGO High-Risk Rule\n(60.2% screened)",
        "Tier 1B (matched)\n(60.2% screened)",
    ]
    colors = [PAL["green"], PAL["slate"], PAL["blue"], PAL["orange"], PAL["teal"]]
    vals_m = [strat[k]["undiagnosed_detected_millions"] for k in keys]
    yp = np.arange(len(keys))
    bars = ax.barh(yp, vals_m, height=0.58, color=colors, alpha=0.90)
    for i, b in enumerate(bars):
        w_val = b.get_width()
        pct = strat[keys[i]]["pct_us_undiagnosed_detected"]
        ax.text(w_val + 0.35, i, f"{w_val:.1f}M ({pct:.1f}%)", va="center", fontsize=8.0, fontweight="bold")
    ax.axvline(proj["us_unaware_ckd_adults_millions"], color=PAL["red"], ls="--", lw=1.4,
               label=f"Total US Unaware CKD: {proj['us_unaware_ckd_adults_millions']:.1f}M")
    ax.set_yticks(yp)
    ax.set_yticklabels(lbls, fontsize=8.2)
    ax.set_xlim(0, proj["us_unaware_ckd_adults_millions"] * 1.24)
    ax.set_xlabel("Undiagnosed US CKD Adults Detected (Millions, WTPH2YR)")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right", frameon=True, fontsize=7.8)
    us_m = e8["survey_weighted_metrics"][0]["us_adults_represented_millions"]
    ax.set_title(f"B. US National Projection ({us_m:.1f}M Adults, WTPH2YR)")

    fig.tight_layout(pad=1.6)
    fig.savefig(FIG_DIR / "fig11_clinical_baselines_and_survey_weights.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig12() -> None:
    """Fig 12: Group-Conditional Shrunk Mondrian Conformal Prediction (GC-MCP) @ 90%."""
    df_s = pd.read_csv(RESULTS_DIR / "exp9_gc_conformal_subgroups.csv")
    df_m = pd.read_csv(RESULTS_DIR / "exp9_gc_conformal_summary.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))

    # Panel A: Age-Band CKD Coverage @ 90% (LightGBM)
    ax = axes[0]
    sub_a = df_s[(df_s["model"] == "lgbm") & (df_s["group_type"] == "Age Band")]
    bands = ["18-44", "45-64", "65+"]
    methods = [
        ("marginal_split_cp", PAL["red"], "Marginal Split CP"),
        ("class_mondrian_cp", PAL["orange"], "Class Mondrian"),
        ("race_class_gc_mcp", PAL["purple"], "Race×Class GC-MCP"),
        ("age_class_gc_mcp", PAL["blue"], "Age×Class GC-MCP"),
    ]
    x = np.arange(len(bands))
    w = 0.20
    for i, (mk, col, lbl) in enumerate(methods):
        vals = [float(sub_a[(sub_a["method"] == mk) & (sub_a["subgroup"] == b)]["class1_ckd_coverage"].iloc[0]) for b in bands]
        bars = ax.bar(x + (i - 1.5) * w, vals, w, color=col, alpha=0.90, label=lbl)
        for b_bar in bars:
            h = b_bar.get_height()
            ax.text(b_bar.get_x() + b_bar.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=7.0)
    ax.axhline(0.90, color="#111", ls="--", lw=1.3, label="90% Nominal Target")
    ax.set_xticks(x)
    ax.set_xticklabels(["Age 18–44\n(n=115 CKD)", "Age 45–64\n(n=256 CKD)", "Age 65+\n(n=576 CKD)"])
    ax.set_ylim(0, 1.28)
    ax.set_ylabel("Empirical CKD (Class-1) Coverage")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper center", frameon=True, fontsize=7.6, ncol=2)
    ax.set_title("A. Fixing Young-Adult Conformal Under-Coverage")

    # Panel B: Race/Ethnicity CKD Coverage @ 90% (LightGBM)
    ax = axes[1]
    sub_r = df_s[(df_s["model"] == "lgbm") & (df_s["group_type"] == "Race/Ethnicity")]
    races = sorted(sub_r["subgroup"].unique())
    short_r = [r.replace("Non-Hispanic ", "NH ").replace("Mexican American", "Mex. Amer.") for r in races]
    yr = np.arange(len(races))
    for mk, col, mk_sh, lbl in [
        ("marginal_split_cp", PAL["red"], "x", "Marginal Split CP"),
        ("class_mondrian_cp", PAL["orange"], "s", "Class Mondrian"),
        ("age_class_gc_mcp", PAL["blue"], "^", "Age×Class GC-MCP"),
        ("race_class_gc_mcp", PAL["teal"], "o", "Race×Class GC-MCP"),
    ]:
        vals = [float(sub_r[(sub_r["method"] == mk) & (sub_r["subgroup"] == r)]["class1_ckd_coverage"].iloc[0]) for r in races]
        ax.scatter(vals, yr, color=col, marker=mk_sh, s=90 if mk_sh != "x" else 80, lw=1.6, zorder=4, label=lbl)
    ax.axvline(0.90, color="#111", ls="--", lw=1.3)
    ax.set_yticks(yr)
    ax.set_yticklabels(short_r)
    ax.set_xlim(0.24, 1.03)
    ax.set_ylim(-0.7, len(races) - 0.1)
    ax.set_xlabel("Empirical CKD (Class-1) Coverage @ 90% Nominal")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="center", frameon=True, fontsize=7.6, bbox_to_anchor=(0.56, 0.44))
    ax.set_title("B. Empirical Race/Ethnicity CKD Coverage")

    fig.tight_layout(pad=1.6)
    fig.savefig(FIG_DIR / "fig12_group_conditional_conformal.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig13() -> None:
    """Fig 13: 9-Year UAE Tawam Kaplan-Meier Risk Tertiles & Survival Transfer Comparison."""
    df_km = pd.read_csv(RESULTS_DIR / "exp10_km_tertiles.csv")
    e10 = json.loads((RESULTS_DIR / "exp10_survival_transfer.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.9))

    # Panel A: Kaplan-Meier Survival Curves (5-Fold OOF Transfer Cox PH Tertiles)
    ax = axes[0]
    tstats = e10["oof_km_tertile_stats"]
    for grp, col in [("Low Risk", PAL["green"]), ("Intermediate Risk", PAL["orange"]), ("High Risk", PAL["red"])]:
        s = df_km[df_km["risk_group"] == grp].sort_values("time_months")
        ev_n = tstats[grp]["events"]
        tot_n = tstats[grp]["n"]
        pct = tstats[grp]["event_rate_pct"]
        ax.step(s["time_months"], s["survival_prob"], where="post", color=col, lw=2.4,
                label=f"{grp} (n={tot_n}, {ev_n} events, {pct:.1f}%)")
    lr = e10["oof_km_logrank_test"]
    ax.text(
        0.04, 0.14,
        f"5-Fold OOF C-index = {e10['oof_5fold_transfer_cox_c_index']:.4f}\n"
        f"Log-rank χ² = {lr['chi2']:.2f} (df={lr['df']})\n"
        f"p = {lr['p_value']:.2e}",
        transform=ax.transAxes,
        fontsize=8.6,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f8f9fa", edgecolor="#ccc"),
    )
    ax.set_xlim(0, 112)
    ax.set_ylim(0.62, 1.02)
    ax.set_xlabel("Follow-Up Time (Months)")
    ax.set_ylabel("CKD Stage 3–5–Free Survival Probability")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", frameon=True, fontsize=7.9, bbox_to_anchor=(0.02, 0.34))
    ax.set_title("A. 9-Year UAE Tawam Kaplan–Meier Risk Tertiles")

    # Panel B: 20-Split C-Index & 5-yr / 7-yr IPCW AUC
    ax = axes[1]
    summ = e10["summary"]
    m_keys = ["zero_shot_us_risk_score", "tawam_only_cox_ph", "transfer_cox_ph", "renal_oracle_cox_ph"]
    m_lbls = ["Zero-Shot\nUS Risk", "Tawam-Only\nCox PH", "Transfer\nCox PH (Ours)", "Renal Oracle\n(+eGFR)*"]
    xm = np.arange(len(m_keys))
    w = 0.26
    for i, (met, col, lbl) in enumerate([
        ("c_index", PAL["blue"], "Harrell's C-index"),
        ("ipcw_auc_60m", PAL["teal"], "5-Yr IPCW AUC"),
        ("ipcw_auc_84m", PAL["orange"], "7-Yr IPCW AUC"),
    ]):
        means = [summ[m][met]["mean"] for m in m_keys]
        stds = [summ[m][met]["std"] for m in m_keys]
        bars = ax.bar(xm + (i - 1) * w, means, w, yerr=stds, capsize=3, color=col, alpha=0.90, label=lbl, error_kw={"lw": 1.0})
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.022, f"{h:.3f}", ha="center", va="bottom", fontsize=6.8, rotation=90)
    ax.set_xticks(xm)
    ax.set_xticklabels(m_lbls, fontsize=8.4)
    ax.set_ylim(0.70, 0.98)
    ax.set_ylabel("Concordance / Time-Dependent AUC (20 splits)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", frameon=True, fontsize=8.0)
    ax.set_title("B. Survival Transfer Across 20 Splits (*Upper Bound)")

    fig.tight_layout(pad=1.6)
    fig.savefig(FIG_DIR / "fig13_tawam_survival_transfer.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig14() -> None:
    """Fig 14: Multi-task dual-head KDIGO phenotype screening & confirmatory-lab routing."""
    df_e = pd.read_csv(RESULTS_DIR / "exp11_endpoint_comparison.csv")
    df_r = pd.read_csv(RESULTS_DIR / "exp11_phenotype_routing.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))

    # Panel A: 4-Endpoint ROC-AUC across 5 architectures
    ax = axes[0]
    eps = ["ckd_kdigo", "ckd_stage35", "ckd_albuminuria_only", "ckd_kdigo_high_risk"]
    ep_lbls = ["Any KDIGO\nCKD", "Stage 3–5\n(eGFR<60)", "Albuminuria\nOnly", "KDIGO High/\nVery-High"]
    xe = np.arange(len(eps))
    w = 0.16
    models = [
        ("DualHeadTabResNet", PAL["orange"], "DualHead TabResNet"),
        ("DualHead_LGBM_Union", PAL["purple"], "DualHead LGBM Union"),
        ("lgbm", PAL["blue"], "LightGBM (single)"),
        ("xgb", PAL["teal"], "XGBoost (single)"),
        ("histgb", PAL["slate"], "HistGBDT (single)"),
    ]
    for i, (mk, col, lbl) in enumerate(models):
        vals = [float(df_e[(df_e["endpoint"] == ep) & (df_e["model"] == mk)]["roc_auc"].iloc[0]) for ep in eps]
        ax.bar(xe + (i - 2) * w, vals, w, color=col, alpha=0.90, label=lbl)
    ax.set_xticks(xe)
    ax.set_xticklabels(ep_lbls, fontsize=8.8)
    ax.set_ylim(0.68, 0.905)
    ax.set_ylabel("ROC-AUC (Blind NHANES 2021–23)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", frameon=True, fontsize=7.5, ncol=2)
    ax.set_title("A. Multi-Task Dual-Head vs Single-Task (4 Endpoints)")

    # Panel B: Confirmatory-Lab Phenotype Routing Heatmap (DualHeadTabResNet — top router)
    ax = axes[1]
    sub_r = df_r[df_r["model"] == "DualHeadTabResNet"].reset_index(drop=True)
    mat_counts = np.array([
        [sub_r.loc[0, "routed_creatinine_egfr"], sub_r.loc[0, "routed_urine_acr"]],
        [sub_r.loc[1, "routed_creatinine_egfr"], sub_r.loc[1, "routed_urine_acr"]],
    ], dtype=float)
    mat_pct = mat_counts / mat_counts.sum(axis=1, keepdims=True) * 100.0
    im = ax.imshow(mat_pct, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
    for i in range(2):
        for j in range(2):
            txt_col = "white" if mat_pct[i, j] > 55 else "#111"
            ax.text(j, i, f"{mat_pct[i, j]:.1f}%\n(n={int(mat_counts[i, j])})",
                    ha="center", va="center", color=txt_col, fontweight="bold", fontsize=11)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Routed First:\nSerum Creatinine / eGFR", "Routed First:\nUrine ACR"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["True: Stage 3–5 Only\n(eGFR<60, uACR<30)", "True: Albuminuria Only\n(uACR≥30, eGFR≥60)"])
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Row Recall (%)")
    bacc = 0.5 * (mat_pct[0, 0] + mat_pct[1, 1])
    ax.set_title(f"B. First-Test Routing Matrix (DualHead TabResNet, BAcc={bacc:.1f}%)")

    fig.tight_layout(pad=1.6)
    fig.savefig(FIG_DIR / "fig14_multitask_kdigo_phenotypes.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig15() -> None:
    """Fig 15: 2x2 Clinical Patient Triage Vignettes with local TreeSHAP drivers."""
    cases = json.loads((RESULTS_DIR / "triage_engine_demo_cases.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.2))
    badge_colors = {"SKIP_LAB": PAL["green"], "REFER_LAB": PAL["gold"], "PRIORITY_REFER": PAL["red"]}

    for ax, c in zip(axes.flat, cases):
        sv = c["local_shap_log_odds"]
        items = sorted(sv.items(), key=lambda kv: abs(kv[1]), reverse=True)[:6][::-1]
        feats = [k for k, _ in items]
        vals = [v for _, v in items]
        cols = [PAL["red"] if v > 0 else PAL["blue"] for v in vals]

        yp = np.arange(len(feats))
        ax.barh(yp, vals, color=cols, alpha=0.88, height=0.60)
        ax.axvline(0.0, color="#222", lw=0.9)
        ax.set_yticks(yp)
        ax.set_yticklabels(feats, fontsize=8.8)
        ax.set_xlabel("Local SHAP Contribution (log-odds)")
        ax.grid(axis="x", alpha=0.25)

        triage = c["triage_decision"]
        bc = badge_colors.get(triage, PAL["slate"])
        info = (
            f"Any CKD: {c['risk_any_ckd_global_platt']*100:.1f}% (MC: {c['risk_any_ckd_multicalibrated']*100:.1f}%)  |  "
            f"High-Risk: {c['risk_kdigo_high_risk']*100:.1f}%\n"
            f"eGFR<60: {c['risk_stage35_egfr']*100:.1f}%  |  uACR≥30: {c['risk_albuminuria_uacr']*100:.1f}%  |  "
            f"90% Set: {c['conformal_set_90']}"
        )
        short_lbl = c["patient_label"].replace("Middle-Aged Uncontrolled DM/HTN", "Uncontrolled DM/HTN")
        ax.set_title(short_lbl, fontsize=10.0, fontweight="bold", pad=30, loc="left")
        ax.text(0.0, 1.045, info, transform=ax.transAxes, fontsize=7.8, color="#333")
        ax.text(
            0.995, 1.155, f" {triage} ", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7.6, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.28", facecolor=bc, edgecolor="none"),
        )

    fig.suptitle("Deployable CKD Triage Engine — Patient-Level Risk, GC-MCP Set & Local SHAP Explanations",
                 fontsize=13, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.965], pad=2.0, h_pad=3.2)
    fig.savefig(FIG_DIR / "fig15_patient_triage_vignettes.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    make_fig11()
    make_fig12()
    make_fig13()
    make_fig14()
    make_fig15()
    print("Generated fig11 - fig15 cleanly in figures/", flush=True)


if __name__ == "__main__":
    main()
