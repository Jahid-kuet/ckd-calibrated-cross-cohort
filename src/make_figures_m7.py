"""Generate 300-DPI Figure 20 for Milestone 7 (CAL-CON-MT end-to-end ablation)."""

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

PAL = {"blue": "#1f6fb2", "teal": "#159895", "orange": "#e07a22", "red": "#c0392b", "purple": "#6c5ce7"}


def make_fig20() -> None:
    df = pd.read_csv(RESULTS_DIR / "exp16_cal_con_mt_comparison.csv")
    order = ["Base_DualHead", "DualHead_SubgroupCal", "DualHead_ConformalSharp", "CAL_CON_MT_Full", "Modular_LGBM_Platt"]
    lbls = ["Base\nDualHead", "+Subgroup\nCal Loss", "+Conformal\nSharp Loss", "CAL-CON-MT\n(Full E2E)", "Modular\nLGBM+Platt"]
    sub = df.set_index("variant").loc[order]
    x = np.arange(len(order))

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0))

    # Panel A: Race-free inference NH Black |CITL| & Overall ECE (lower = better)
    ax = axes[0]
    w = 0.34
    nhb_abs = np.abs(sub["nh_black_citl"].to_numpy())
    b1 = ax.bar(x - w / 2, nhb_abs, w, color=PAL["red"], alpha=0.88, label="|NH Black CITL| (↓ better)")
    b2 = ax.bar(x + w / 2, sub["ece_kdigo"], w, color=PAL["blue"], alpha=0.88, label="Overall ECE (↓ better)")
    for bars in [b1, b2]:
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.0012, f"{h:.3f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=8.1)
    ax.set_ylim(0, max(float(nhb_abs.max()), float(sub["ece_kdigo"].max())) * 1.32)
    ax.set_ylabel("Calibration Error (Zero Race Input at Test Time)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", frameon=True, fontsize=8.0)
    ax.set_title("A. End-to-End CAL-CON-MT Calibration & Equity")

    # Panel B: Discrimination (Any CKD AUC & Stage 3-5 AUC) + Rule-Out % annotation
    ax = axes[1]
    ax.plot(x, sub["roc_auc_kdigo"], "o-", color=PAL["blue"], lw=2.2, ms=7, label="Any KDIGO CKD AUC")
    ax.plot(x, sub["roc_auc_stage35"], "s--", color=PAL["teal"], lw=2.0, ms=6.5, label="Stage 3–5 AUC")
    for i, (_, r) in enumerate(sub.iterrows()):
        ax.text(i, r["roc_auc_kdigo"] + 0.0035, f"{r['roc_auc_kdigo']:.3f}\n(Neg {r['gc_mcp_pct_conf_neg']:.0f}%)",
                ha="center", va="bottom", fontsize=6.8, color="#222")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=8.1)
    ax.set_ylim(0.775, 0.885)
    ax.set_ylabel("Blind NHANES 2021–23 ROC-AUC")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="center left", frameon=True, fontsize=8.0)
    ax.set_title("B. Discrimination & 90% GC-MCP Rule-Out Share")

    fig.tight_layout(pad=1.6)
    fig.savefig(FIG_DIR / "fig20_cal_con_mt_ablation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Generated fig20 cleanly in figures/", flush=True)


if __name__ == "__main__":
    make_fig20()
