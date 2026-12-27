"""Generate 300-DPI publication figures for Milestone 10 (upgraded in M11):
  - fig24_mortality_and_rolling_audit.png (2x2: KM curves, conformal safety, 10-split rolling H->I->J->L)
  - fig25_iraq_lmic_external_validation.png (1x2: zero-shot Basrah Iraq, local recal + 5-fold CV+)

All values loaded strictly from results/exp19_*.json/.csv and results/exp20_*.json/.csv.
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
    "font.size": 9.0,
    "axes.titlesize": 10.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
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


def make_fig24() -> None:
    e19 = json.loads((RESULTS_DIR / "exp19_mortality_and_rolling_audit.json").read_text(encoding="utf-8"))
    df_conf = pd.read_csv(RESULTS_DIR / "exp19_mortality_conformal_safety.csv")
    df_roll = pd.read_csv(RESULTS_DIR / "exp19_rolling_cycle_audit.csv")

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 10.0))

    # Panel A: Survey-Weighted Kaplan-Meier Survival (Tier 1B OOF Bayes 5:1 vs baseline CKD)
    ax = axes[0, 0]
    km_map = e19["km_curves_tier1b"]
    styles = [
        ("TN_NonCKD_ScreenNeg", PAL["green"], "-", "TN: Non-CKD, Screen− (ref)"),
        ("FN_CKD_ScreenNeg", PAL["teal"], "--", "FN: CKD, Screen−"),
        ("FP_NonCKD_ScreenPos", PAL["orange"], "-", "FP: Non-CKD, Screen+"),
        ("TP_CKD_ScreenPos", PAL["red"], "-", "TP: CKD, Screen+"),
    ]
    for g_key, col, ls, lbl in styles:
        pts = km_map[g_key]
        ts = [p["t_yr"] for p in pts]
        sv = [100.0 * p["surv"] for p in pts]
        ax.step(ts, sv, where="post", color=col, ls=ls, lw=2.2, label=lbl)
    hr_fp = e19["false_positive_cox_hr"]["Tier_1B_Common10_LGBM"]["all_cause_age_sex_cycle"]
    hr_full = e19["false_positive_cox_hr"]["Tier_1B_Common10_LGBM"]["all_cause_full_cardiometabolic"]
    ax.text(
        0.03, 0.05,
        f"FP vs TN (Survey-Wtd Cox, Full-Design PSU):\n"
        f"Age+sex+cycle: aHR={hr_fp['ahr']:.2f} [{hr_fp['ci_lo']:.2f}, {hr_fp['ci_hi']:.2f}]\n"
        f"Full cardiomet.: aHR={hr_full['ahr']:.2f} [{hr_full['ci_lo']:.2f}, {hr_full['ci_hi']:.2f}]\n"
        f"p={hr_full['p_value']:.5f} (B=300 floor)",
        transform=ax.transAxes,
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.32", fc="#fff8f0", ec=PAL["orange"], lw=1.0),
    )
    ax.set_ylim(72.0, 101.0)
    ax.set_xlabel("Follow-up Time (Years, 2019 NDI Cutoff)")
    ax.set_ylabel("US-Weighted All-Cause Survival (%)")
    ax.grid(alpha=0.22)
    ax.legend(loc="lower left", bbox_to_anchor=(0.02, 0.34), fontsize=7.5, frameon=True)
    ax.set_title("A. Weighted KM Survival: Screen+ Non-CKD Adults (OOF)")

    # Panel B: Conformal {0} Skip Safety — Weighted Mortality Rates / 1,000 person-years
    ax = axes[0, 1]
    xg = np.arange(len(df_conf))
    w_all = df_conf["weighted_all_cause_per_1000_py"].to_numpy(dtype=float)
    w_heart = df_conf["weighted_heart_per_1000_py"].to_numpy(dtype=float)
    bw = 0.34
    b1 = ax.bar(xg - bw / 2, w_all, width=bw, color=PAL["blue"], label="All-Cause Mortality")
    b2 = ax.bar(xg + bw / 2, w_heart, width=bw, color=PAL["red"], alpha=0.88, label="Heart Disease (UCOD 001)")
    for bar, v in zip(b1, w_all):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    for bar, v in zip(b2, w_heart):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8)
    lbls_b = [f"{r['group']}\n(n={int(r['n']):,}, {r['pct_of_cohort']:.1f}%)" for _, r in df_conf.iterrows()]
    ax.set_xticks(xg)
    ax.set_xticklabels(lbls_b, fontsize=8.3)
    ax.set_ylim(0, max(w_all) * 1.24)
    ax.set_ylabel("Weighted Deaths / 1,000 Person-Years")
    ax.grid(axis="y", alpha=0.22)
    hr_ref = e19["conformal_safety_cox_refer_vs_skip"]
    hr_pri = e19["conformal_safety_cox_priority_vs_skip"]
    ax.text(
        0.04, 0.80,
        f"Survey-Wtd Cox vs Skip_{{0}} (Age+Sex+Cycle):\n"
        f"Refer: aHR={hr_ref['ahr']:.2f} [{hr_ref['ci_lo']:.2f}, {hr_ref['ci_hi']:.2f}]\n"
        f"Priority: aHR={hr_pri['ahr']:.2f} [{hr_pri['ci_lo']:.2f}, {hr_pri['ci_hi']:.2f}]",
        transform=ax.transAxes,
        fontsize=7.1,
        bbox=dict(boxstyle="round,pad=0.3", fc="#f4f8fc", ec=PAL["blue"], lw=0.9),
    )
    ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.74), fontsize=7.8, frameon=True)
    ax.set_title("B. Conformal Triage Mortality Safety (SD-GC-MCP OOF)")

    # Panel C: Rolling Cycle-by-Cycle Audit — 10-Split Mean ± SD Blind ROC-AUC & ECE
    ax = axes[1, 0]
    xr = np.arange(len(df_roll))
    rlbls = ["H → I\n(WTMEC2YR)", "H+I → J\n(WTMEC2YR)", "H+I+J → L\n(WTPH2YR, post-COVID)"]
    aucs = df_roll["roc_auc"].to_numpy(dtype=float)
    auc_sds = df_roll["roc_auc_sd"].to_numpy(dtype=float)
    eces = df_roll["ece_10q"].to_numpy(dtype=float)
    ece_sds = df_roll["ece_10q_sd"].to_numpy(dtype=float)
    ax.errorbar(xr, aucs, yerr=auc_sds, fmt="o-", color=PAL["blue"], lw=2.3, ms=8.0, capsize=3.5, label="Blind ROC-AUC ± SD (left)")
    for i, v in enumerate(aucs):
        ax.text(xr[i], v + auc_sds[i] + 0.0035, f"{v:.4f}", ha="center", va="bottom", fontsize=7.8, color=PAL["blue"], fontweight="bold")
    ax.set_ylim(0.76, 0.83)
    ax.set_ylabel("Blind ROC-AUC (Tier 1B LGBM, 10 splits)", color=PAL["blue"])
    ax.tick_params(axis="y", labelcolor=PAL["blue"])
    ax.set_xticks(xr)
    ax.set_xticklabels(rlbls, fontsize=8.1)
    ax.grid(axis="y", alpha=0.22)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.errorbar(xr, eces, yerr=ece_sds, fmt="s--", color=PAL["orange"], lw=2.1, ms=7.2, capsize=3.5, label="Blind ECE 10q ± SD (right)")
    for i, v in enumerate(eces):
        ax2.text(xr[i], v + ece_sds[i] + 0.0018, f"{v:.4f}", ha="center", va="bottom", fontsize=7.6, color=PAL["orange"], fontweight="bold")
    ax2.set_ylim(0.0, 0.048)
    ax2.set_ylabel("Blind ECE (10 quantile bins, ↓)", color=PAL["orange"])
    ax2.tick_params(axis="y", labelcolor=PAL["orange"])
    lines1, l1 = ax.get_legend_handles_labels()
    lines2, l2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, l1 + l2, loc="upper left", fontsize=7.4, frameon=True)
    ax.set_title("C. Rolling Forward Audit: 10-Split AUC & Calibration")

    # Panel D: 10-Split Rolling Audit — KDIGO vs SCORED Sensitivity Shift (± SD + seed 42)
    ax = axes[1, 1]
    kd_ds = df_roll["kdigo_delta_wsens"].to_numpy(dtype=float) * 100.0
    kd_sd = df_roll["kdigo_delta_wsens_sd"].to_numpy(dtype=float) * 100.0
    kd_42 = df_roll["seed42_kdigo_delta_wsens"].to_numpy(dtype=float) * 100.0
    sc_ds = df_roll["scored_delta_wsens"].to_numpy(dtype=float) * 100.0
    sc_sd = df_roll["scored_delta_wsens_sd"].to_numpy(dtype=float) * 100.0
    sc_42 = df_roll["seed42_scored_delta_wsens"].to_numpy(dtype=float) * 100.0

    ax.bar(xr - 0.18, kd_ds, yerr=kd_sd, capsize=3.5, width=0.33, color=PAL["red"], alpha=0.88, label="KDIGO Rule (10-sp mean ± SD)")
    ax.bar(xr + 0.18, sc_ds, yerr=sc_sd, capsize=3.5, width=0.33, color=PAL["teal"], alpha=0.88, label="Mod. Partial SCORED≥4 (mean ± SD)")
    ax.scatter(xr - 0.18, kd_42, marker="D", s=38, facecolor="white", edgecolor="#111", lw=1.2, zorder=6, label="Seed 42 (single split)")
    ax.scatter(xr + 0.18, sc_42, marker="D", s=38, facecolor="white", edgecolor="#111", lw=1.2, zorder=6)

    for i in range(len(xr)):
        top_k = max(kd_ds[i] + kd_sd[i], kd_42[i])
        ax.text(xr[i] - 0.18, top_k + 0.35, f"{kd_ds[i]:+.1f} pp\n(s42:{kd_42[i]:+.1f})",
                ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=PAL["red"])
        top_s = max(sc_ds[i] + sc_sd[i], sc_42[i])
        ax.text(xr[i] + 0.18, top_s + 0.35, f"{sc_ds[i]:+.1f} pp\n(s42:{sc_42[i]:+.1f})",
                ha="center", va="bottom", fontsize=6.7, color=PAL["teal"])
    ax.axhline(0.0, color="#111", ls="--", lw=1.0)
    ax.set_xticks(xr)
    ax.set_xticklabels(rlbls, fontsize=8.1)
    ax.set_ylim(-3.2, 8.8)
    ax.set_ylabel("Frozen ML − Guideline Blind wSens (pp)")
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="upper left", fontsize=7.2, frameon=True)
    ax.set_title("D. Rolling Forward Audit: Guideline Shift (10 Splits + s42)")

    fig.suptitle("Milestone 10 (Upgraded M11): Survey-Weighted Mortality & 10-Split Rolling Audit (H→I→J→L)", fontsize=11.9, fontweight="bold", y=0.995)
    fig.text(
        0.5, 0.005,
        f"Panels A–B: n={e19['n_eligible']:,} NHANES 2013–2018 adults ({e19['all_cause_deaths']} all-cause / {e19['heart_disease_deaths_ucod001']} heart [001] / {e19['combined_cvd_deaths_ucod001_005']} heart+stroke [001+005]; "
        f"survey-weighted Cox + full-design PSU CIs, {e19['n_composite_strata']} composite strata). Panels C–D: 10 dev-cal splits (seeds 42..51).",
        ha="center", va="bottom", fontsize=7.4, color="#444444",
    )
    fig.tight_layout(rect=[0, 0.03, 1, 0.96], pad=1.8)
    fig.savefig(FIG_DIR / "fig24_mortality_and_rolling_audit.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Generated fig24_mortality_and_rolling_audit.png cleanly!", flush=True)


def make_fig25() -> None:
    df_zs = pd.read_csv(RESULTS_DIR / "exp20_iraq_zero_shot.csv")
    df_loc = pd.read_csv(RESULTS_DIR / "exp20_iraq_local_recal.csv")

    fig, axes = plt.subplots(1, 2, figsize=(14.6, 5.9))

    # Panel A: Zero-Shot External Transportability (US NHANES -> Basrah, Iraq T2DM, n=1,779)
    ax = axes[0]
    eps = [("ckd_kdigo", "Any CKD\n(49.0%)"), ("ckd_stage35", "Stage 3–5\n(11.5%)"), ("albuminuria", "Albuminuria\n(45.4%)")]
    models = [
        ("Mod_Partial_SCORED_IraqProxy", -0.26, PAL["slate"], "s", "Mod. Partial SCORED Proxy"),
        ("NHANES_ZeroLab_Shared6_ZeroShot", -0.13, PAL["orange"], "^", "NHANES Zero-Lab (6 feats)"),
        ("NHANES_Shared8_LGBM_ZeroShot", 0.00, PAL["blue"], "o", "NHANES Shared-8 LGBM"),
        ("NHANES_Shared8_DMOnly_ZeroShot", 0.13, PAL["teal"], "D", "NHANES Shared-8 (DM-Only)"),
        ("NHANES_Tier1B_10feat_ZeroShot", 0.26, PAL["purple"], "P", "NHANES Tier-1B (10 feats)"),
    ]
    xe = np.arange(len(eps))
    for mk, off, col, shp, lbl in models:
        pts, lo_e, hi_e = [], [], []
        for ep, _ in eps:
            r = df_zs[(df_zs["endpoint"] == ep) & (df_zs["model"] == mk)].iloc[0]
            pts.append(float(r["roc_auc"]))
            lo_e.append(float(r["roc_auc"]) - float(r["roc_auc_ci_lo"]))
            hi_e.append(float(r["roc_auc_ci_hi"]) - float(r["roc_auc"]))
        ax.errorbar(xe + off, pts, yerr=[lo_e, hi_e], fmt=shp, color=col, ms=7.0, lw=1.8, capsize=3.2, label=lbl)
    ax.axhline(0.50, color="#888", ls=":", lw=1.0)
    ax.set_xticks(xe)
    ax.set_xticklabels([l for _, l in eps], fontsize=8.8)
    ax.set_ylim(0.50, 0.85)
    ax.set_ylabel("Zero-Shot ROC-AUC (1,000 Bootstrap 95% CI)")
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="upper right", fontsize=7.3, frameon=True)
    ax.set_title("A. Zero-Shot Transfer: US NHANES → Basrah, Iraq T2DM (n=1,779)")

    # Panel B: Cross-Country Local Recalibration + 5-Fold Cross-Conformal / CV+
    ax = axes[1]
    sub_sh = df_loc[df_loc["source_model"] == "NHANES_Shared8_LGBM_ZeroShot"].copy()
    x_pos = np.array([0, 1, 2, 3, 4], dtype=float)
    x_lbls = ["0\n(zero-shot)", "50", "100", "200", "500"]
    zs_ece = float(sub_sh[sub_sh["n_local"] == 0].iloc[0]["ece_10q_mean"])

    series_b = [
        ("Platt_Recal", -0.20, PAL["blue"], "o", "NHANES + Platt Split"),
        ("Platt_CV_Plus", -0.05, PAL["teal"], "D", "NHANES + Platt CV+ (5-fold)"),
        ("Target_Only_CV_Plus", 0.19, PAL["orange"], "^", "Iraq Target-Only CV+ (scratch)"),
    ]
    for m_key, off, col, shp, lbl in series_b:
        s = sub_sh[sub_sh["method"] == m_key].sort_values("n_local")
        xp_m = np.array([1, 2, 3, 4], dtype=float) + off
        pts = s["ece_10q_mean"].to_numpy(dtype=float)
        lo_e = np.maximum(0.0, pts - s["ece_10q_p05"].to_numpy(dtype=float))
        hi_e = np.maximum(0.0, s["ece_10q_p95"].to_numpy(dtype=float) - pts)
        ax.errorbar(xp_m, pts, yerr=[lo_e, hi_e], fmt=f"{shp}-", color=col, ms=6.8, lw=2.0, capsize=3.5, label=lbl)
        if m_key == "Platt_CV_Plus":
            for j, (_, r) in enumerate(s.iterrows()):
                y_top = float(r["ece_10q_p95"])
                ax.text(
                    xp_m[j], max(0.004, float(r["ece_10q_p05"]) - 0.009),
                    f"CV+\nCov1={r['ckd_cov_mean']:.2f}",
                    ha="center", va="top", fontsize=6.0, color=PAL["teal"], fontweight="bold",
                )
        elif m_key == "Target_Only_CV_Plus":
            for j, (_, r) in enumerate(s.iterrows()):
                ax.text(
                    xp_m[j], float(r["ece_10q_p95"]) + 0.005,
                    f"Cov1={r['ckd_cov_mean']:.2f}",
                    ha="center", va="bottom", fontsize=6.2, color=PAL["orange"], fontweight="bold",
                )
    ax.scatter([0.0], [zs_ece], color=PAL["red"], marker="*", s=220, zorder=6, label=f"Zero-Shot NHANES (ECE={zs_ece:.3f})")
    ax.axhline(zs_ece, color=PAL["red"], ls=":", lw=1.0, alpha=0.55)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_lbls, fontsize=8.4)
    ax.set_xlim(-0.45, 4.45)
    ax.set_ylim(-0.015, 0.175)
    ax.set_xlabel("Local Labelled Iraqi T2DM Patients (n_local)")
    ax.set_ylabel("Holdout ECE (10 quantile bins, ↓, 5th–95th pct)")
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="upper right", fontsize=7.2, frameon=True)
    ax.set_title("B. Cross-Country Local Recalibration & 5-Fold CV+ Conformal")

    fig.suptitle("Milestone 10 (Upgraded M11): Basrah, Iraq T2DM-CKD External Validation & CV+ (Alidrisi 2025)", fontsize=11.9, fontweight="bold", y=0.995)
    fig.text(
        0.5, 0.005,
        "Cohort: n=1,779 T2DM patients (both SCr/CKD-EPI 2021 & uACR; ckd_kdigo=49.0%). HTN/smoking unmeasured (NaN). "
        "Panel B: 20-split [5th–95th pct]; CV+ eliminates same-loc_idx non-exchangeability. Note Platt split n≤100 tail ECE exceeds zero-shot in ~5% of small splits.",
        ha="center", va="bottom", fontsize=7.3, color="#444444",
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.96], pad=1.8)
    fig.savefig(FIG_DIR / "fig25_iraq_lmic_external_validation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Generated fig25_iraq_lmic_external_validation.png cleanly!", flush=True)


if __name__ == "__main__":
    make_fig24()
    make_fig25()
