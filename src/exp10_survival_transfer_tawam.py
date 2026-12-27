"""Experiment 10: Cross-Continent Time-to-Event Survival Transfer Learning
on the 9-year UAE Tawam Hospital longitudinal cohort (n=491, 56 incident CKD3-5 events).

Compares across 20 repeated stratified 20/80 splits:
  1. zero_shot_us_risk_score (0 target labels; US NHANES 2013-18 LightGBM log-odds)
  2. cox_recal_us_only       (1-feature penalized Cox PH anchored on US log-odds)
  3. tawam_only_cox_ph       (L2-penalized Cox PH on 10 local features; discards source)
  4. transfer_cox_ph         (L2-penalized Cox PH on [US log-odds, 10 local features])
  5. renal_oracle_cox_ph     (UPPER-BOUND CEILING with baseline eGFR — NOT Tier-1!)

Also produces 5-fold OOF Kaplan-Meier risk tertiles with exact Mantel-Haenszel log-rank test.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import wilcoxon
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp4_multicalibration_fairness import fit_global_platt  # noqa: E402
from harmonize import TIER1_COMMON_FEATURES  # noqa: E402
from metrics_utils import clip_logit, holm_bonferroni, sigmoid  # noqa: E402
from survival_utils import (  # noqa: E402
    PenalizedCoxPH,
    harrell_c_index,
    ipcw_brier_and_auc,
    kaplan_meier,
    logrank_test_multigroup,
)

warnings.filterwarnings("ignore")

PROC_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42
N_SPLITS = 20
HORIZONS = [36.0, 60.0, 84.0]  # 3-yr, 5-yr, 7-yr


def main() -> None:
    nh_dev = pd.read_csv(PROC_DIR / "nhanes_dev_2013_2018.csv")
    tawam = pd.read_csv(PROC_DIR / "tawam_uae.csv")

    X_src = nh_dev[TIER1_COMMON_FEATURES]
    y_src = nh_dev["ckd_stage35"].values

    X_tw = tawam[TIER1_COMMON_FEATURES]
    time_tw = tawam["time_to_event_months"].to_numpy(dtype=float)
    event_tw = tawam["event_ckd35"].to_numpy(dtype=int)
    egfr_tw = tawam["egfr_ckdepi2021"].to_numpy(dtype=float).reshape(-1, 1)

    # Fit calibrated US source model (NHANES 2013-18 Stage 3-5) ONCE
    cv_in = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    src_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("scl", StandardScaler()),
        ("clf", LGBMClassifier(
            n_estimators=200, max_depth=3, num_leaves=7, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=2.0,
            random_state=SEED, n_jobs=1, verbose=-1,
        )),
    ])
    oof_s = cross_val_predict(src_pipe, X_src, y_src, cv=cv_in, method="predict_proba", n_jobs=1)[:, 1]
    a0, b0 = fit_global_platt(clip_logit(oof_s), y_src)
    src_pipe.fit(X_src, y_src)
    p_tw_zs = sigmoid(a0 * clip_logit(src_pipe.predict_proba(X_tw)[:, 1]) + b0)
    l_tw_zs = clip_logit(p_tw_zs)

    print(
        f"=== Experiment 10: 9-Year UAE Tawam Survival Transfer Learning "
        f"(n={len(event_tw)}, events={event_tw.sum()}, {N_SPLITS} splits) ===",
        flush=True,
    )

    models = [
        "zero_shot_us_risk_score",
        "cox_recal_us_only",
        "tawam_only_cox_ph",
        "transfer_cox_ph",
        "renal_oracle_cox_ph",
    ]
    per_m: dict[str, list[dict]] = {m: [] for m in models}
    sss = StratifiedShuffleSplit(n_splits=N_SPLITS, train_size=0.20, random_state=SEED)

    for sp_i, (ad_idx, ho_idx) in enumerate(sss.split(X_tw, event_tw)):
        imp = SimpleImputer(strategy="median")
        scl = StandardScaler()
        X_ad = scl.fit_transform(imp.fit_transform(X_tw.iloc[ad_idx].values))
        X_ho = scl.transform(imp.transform(X_tw.iloc[ho_idx].values))
        t_ad, e_ad = time_tw[ad_idx], event_tw[ad_idx]
        t_ho, e_ho = time_tw[ho_idx], event_tw[ho_idx]

        # Standardize source log-odds strictly on adapt split for penalized Cox stability
        l_mu, l_sd = float(np.mean(l_tw_zs[ad_idx])), max(1e-6, float(np.std(l_tw_zs[ad_idx])))
        l_ad = ((l_tw_zs[ad_idx] - l_mu) / l_sd).reshape(-1, 1)
        l_ho = ((l_tw_zs[ho_idx] - l_mu) / l_sd).reshape(-1, 1)

        eg_scl = StandardScaler()
        e_ad_sc = eg_scl.fit_transform(egfr_tw[ad_idx])
        e_ho_sc = eg_scl.transform(egfr_tw[ho_idx])

        # 1. Zero-shot US risk score (ranking only; no target survival baseline)
        zs_rec = {"split": sp_i, "c_index": round(harrell_c_index(t_ho, e_ho, l_tw_zs[ho_idx]), 4)}
        for h in HORIZONS:
            ir = ipcw_brier_and_auc(t_ad, e_ad, t_ho, e_ho, p_tw_zs[ho_idx], h)
            zs_rec[f"ipcw_auc_{int(h)}m"] = round(ir["ipcw_auc"], 4)
            zs_rec[f"ipcw_brier_{int(h)}m"] = round(ir["ipcw_brier"], 4)
        per_m["zero_shot_us_risk_score"].append(zs_rec)

        # 2-5. Penalized Cox PH variants
        cox_specs = [
            ("cox_recal_us_only", l_ad, l_ho, 0.5),
            ("tawam_only_cox_ph", X_ad, X_ho, 5.0),
            ("transfer_cox_ph", np.column_stack([l_ad, X_ad]), np.column_stack([l_ho, X_ho]), 5.0),
            ("renal_oracle_cox_ph", np.column_stack([e_ad_sc, X_ad]), np.column_stack([e_ho_sc, X_ho]), 5.0),
        ]
        for m_name, Z_tr, Z_te, l2 in cox_specs:
            cox = PenalizedCoxPH(l2=l2).fit(Z_tr, t_ad, e_ad)
            lp_te = cox.predict_linear_predictor(Z_te)
            rec = {"split": sp_i, "c_index": round(harrell_c_index(t_ho, e_ho, lp_te), 4)}
            for h in HORIZONS:
                pr_h = cox.predict_event_prob(Z_te, h)
                ir = ipcw_brier_and_auc(t_ad, e_ad, t_ho, e_ho, pr_h, h)
                rec[f"ipcw_auc_{int(h)}m"] = round(ir["ipcw_auc"], 4)
                rec[f"ipcw_brier_{int(h)}m"] = round(ir["ipcw_brier"], 4)
            per_m[m_name].append(rec)

    track_cols = ["c_index"] + [f"ipcw_auc_{int(h)}m" for h in HORIZONS] + [f"ipcw_brier_{int(h)}m" for h in HORIZONS]
    summary = {}
    split_rows = []
    for m_name in models:
        recs = per_m[m_name]
        for r in recs:
            split_rows.append({"model": m_name, **r})
        agg = {}
        for col in track_cols:
            v = np.array([r[col] for r in recs], dtype=float)
            agg[col] = {"mean": round(float(np.nanmean(v)), 4), "std": round(float(np.nanstd(v, ddof=1)), 4)}
        summary[m_name] = agg
        print(
            f"  {m_name:24s} | C={agg['c_index']['mean']:.4f}±{agg['c_index']['std']:.3f} "
            f"| AUC@60m={agg['ipcw_auc_60m']['mean']:.4f} | Brier@60m={agg['ipcw_brier_60m']['mean']:.4f} "
            f"| AUC@84m={agg['ipcw_auc_84m']['mean']:.4f} | Brier@84m={agg['ipcw_brier_84m']['mean']:.4f}",
            flush=True,
        )

    # Paired Wilcoxon tests comparing transfer_cox_ph vs zero_shot & tawam_only
    w_tests = []
    for ref in ["zero_shot_us_risk_score", "tawam_only_cox_ph", "cox_recal_us_only"]:
        for met in ["c_index", "ipcw_auc_60m", "ipcw_brier_60m"]:
            a = np.array([r[met] for r in per_m["transfer_cox_ph"]], dtype=float)
            b = np.array([r[met] for r in per_m[ref]], dtype=float)
            diff = a - b
            stat, pval = wilcoxon(a, b) if not np.allclose(diff, 0.0) else (0.0, 1.0)
            w_tests.append({
                "model_a": "transfer_cox_ph",
                "model_b": ref,
                "metric": met,
                "mean_diff": round(float(diff.mean()), 5),
                "wilcoxon_stat": round(float(stat), 2),
                "p_value": round(float(pval), 5),
            })
    adj_ps = holm_bonferroni([t["p_value"] for t in w_tests])
    for t, ap in zip(w_tests, adj_ps):
        t["p_holm"] = ap
        t["significant_0.05"] = bool(ap < 0.05)

    # ------------------------------------------------------------------
    # 5-Fold OOF Kaplan-Meier Risk Tertiles across all 491 Tawam patients
    # ------------------------------------------------------------------
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_lp = np.zeros(len(event_tw), dtype=float)
    for tr_i, va_i in skf.split(X_tw, event_tw):
        imp = SimpleImputer(strategy="median")
        scl = StandardScaler()
        X_tr_s = scl.fit_transform(imp.fit_transform(X_tw.iloc[tr_i].values))
        X_va_s = scl.transform(imp.transform(X_tw.iloc[va_i].values))
        mu_l, sd_l = float(np.mean(l_tw_zs[tr_i])), max(1e-6, float(np.std(l_tw_zs[tr_i])))
        Z_tr = np.column_stack([((l_tw_zs[tr_i] - mu_l) / sd_l), X_tr_s])
        Z_va = np.column_stack([((l_tw_zs[va_i] - mu_l) / sd_l), X_va_s])
        cox = PenalizedCoxPH(l2=5.0).fit(Z_tr, time_tw[tr_i], event_tw[tr_i])
        oof_lp[va_i] = cox.predict_linear_predictor(Z_va)

    oof_c = harrell_c_index(time_tw, event_tw, oof_lp)
    q1, q2 = np.quantile(oof_lp, [1.0 / 3.0, 2.0 / 3.0])
    tertiles = np.where(oof_lp <= q1, "Low Risk", np.where(oof_lp <= q2, "Intermediate Risk", "High Risk"))
    lr_res = logrank_test_multigroup(time_tw, event_tw, tertiles)
    print(f"\n  5-Fold OOF Transfer Cox C-index={oof_c:.4f} | Log-rank chi2={lr_res['chi2']:.2f}, p={lr_res['p_value']:.3e}", flush=True)

    km_rows = []
    tertile_stats = {}
    for grp in ["Low Risk", "Intermediate Risk", "High Risk"]:
        mg = tertiles == grp
        u_t, s_v = kaplan_meier(time_tw[mg], event_tw[mg])
        # Prepend time 0, survival 1.0
        km_rows.append({"risk_group": grp, "time_months": 0.0, "survival_prob": 1.0})
        for tu, sv in zip(u_t, s_v):
            km_rows.append({"risk_group": grp, "time_months": round(float(tu), 2), "survival_prob": round(float(sv), 5)})
        # Append flat end point at max observed time in group
        km_rows.append({"risk_group": grp, "time_months": round(float(time_tw[mg].max()), 2), "survival_prob": round(float(s_v[-1]), 5)})
        tertile_stats[grp] = {
            "n": int(mg.sum()),
            "events": int(event_tw[mg].sum()),
            "event_rate_pct": round(100.0 * float(event_tw[mg].mean()), 2),
        }
        print(f"    {grp:18s}: n={mg.sum():3d}, events={event_tw[mg].sum():2d} ({100*event_tw[mg].mean():.1f}%)", flush=True)

    out_json = {
        "seed": SEED,
        "n_splits": N_SPLITS,
        "horizons_months": HORIZONS,
        "summary": summary,
        "wilcoxon_tests": w_tests,
        "oof_5fold_transfer_cox_c_index": round(oof_c, 4),
        "oof_km_logrank_test": lr_res,
        "oof_km_tertile_stats": tertile_stats,
    }
    (RESULTS_DIR / "exp10_survival_transfer.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    pd.DataFrame(split_rows).to_csv(RESULTS_DIR / "exp10_survival_splits.csv", index=False)
    pd.DataFrame(km_rows).to_csv(RESULTS_DIR / "exp10_km_tertiles.csv", index=False)
    print("\nSaved all Experiment 10 results cleanly!", flush=True)


if __name__ == "__main__":
    main()
