"""Experiment 15: Dual-Setting Health Economics (LMIC/Bangladesh vs US CMS),
Binned 10-Bin Murphy (1973) Brier Decomposition, and Full End-to-End Pipeline Ablation.

Zero new downloads — runs entirely on verified processed CSVs & saved results.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import TomekLinks
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp4_multicalibration_fairness import age_band_arr, fit_apply_multical, fit_global_platt  # noqa: E402
from exp8_clinical_baselines_and_survey_weights import compute_bang_scored_2007, compute_kdigo_screening_rule  # noqa: E402
from exp9_group_conditional_conformal import RACE_LABELS, fit_group_quantiles  # noqa: E402
from harmonize import TIER1_COMMON_FEATURES  # noqa: E402
from metrics_utils import clip_logit, sigmoid  # noqa: E402

warnings.filterwarnings("ignore")

PROC_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42
BAYES_5 = 1.0 / 6.0
BAYES_10 = 1.0 / 11.0


def murphy_brier_decomp(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> dict[str, float]:
    """Binned 10-quantile-bin Murphy (1973) decomposition: Brier ≈ REL - RES + UNC.

    Note: Quantile binning introduces a small intra-bin variance gap (`decomp_gap`),
    reported explicitly alongside the exact unbinned Brier score.
    """
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    n = len(y)
    o_bar = float(y.mean())
    unc = o_bar * (1.0 - o_bar)
    brier_exact = float(brier_score_loss(y, p))

    edges = np.unique(np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) <= 2:
        rel = (float(p.mean()) - o_bar) ** 2
        res = 0.0
    else:
        bids = np.digitize(p, edges[1:-1], right=True)
        rel, res = 0.0, 0.0
        for b in range(len(edges) - 1):
            m = bids == b
            nk = float(m.sum())
            if nk == 0:
                continue
            fk = float(p[m].mean())
            ok = float(y[m].mean())
            rel += (nk / n) * (fk - ok) ** 2
            res += (nk / n) * (ok - o_bar) ** 2

    reconstructed = rel - res + unc
    return {
        "brier": round(brier_exact, 5),
        "reliability": round(rel, 5),
        "resolution": round(res, 5),
        "uncertainty": round(unc, 5),
        "decomp_gap": round(reconstructed - brier_exact, 5),
    }


def make_lgbm_pipe() -> Pipeline:
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("scl", StandardScaler()),
        ("clf", LGBMClassifier(
            n_estimators=200, max_depth=3, num_leaves=7, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=2.0,
            random_state=SEED, n_jobs=1, verbose=-1,
        )),
    ])


def make_xgb_pipe() -> Pipeline:
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("scl", StandardScaler()),
        ("clf", XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=2.0,
            eval_metric="logloss", random_state=SEED, n_jobs=1,
        )),
    ])


def main() -> None:
    nh_dev = pd.read_csv(PROC_DIR / "nhanes_dev_2013_2018.csv")
    nh_l = pd.read_csv(PROC_DIR / "nhanes_2021_2023.csv")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    y_dev = nh_dev["ckd_kdigo"].values
    y_l = nh_l["ckd_kdigo"].values
    y_hr_l = nh_l["ckd_kdigo_high_risk"].values
    kiq_l = nh_l["ckd_awareness_kiq022"].values
    w_l = nh_l["wtmec2yr"].to_numpy(dtype=float)

    t0_feats = ["age", "sex_female", "bmi", "sbp", "dbp", "diabetes_hx", "hypertension_hx", "smoking_hx"]
    t1b_feats = list(TIER1_COMMON_FEATURES)
    t2b_feats = t1b_feats + ["hemoglobin", "whtr", "pulse_pressure", "serum_uric_acid_mgdl", "serum_glucose_mgdl", "serum_albumin_gdl"]

    def fit_platt_lgbm(feats: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        oof_r = cross_val_predict(make_lgbm_pipe(), nh_dev[feats], y_dev, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
        lo_o = clip_logit(oof_r)
        a, b = fit_global_platt(lo_o, y_dev)
        pf = make_lgbm_pipe().fit(nh_dev[feats], y_dev)
        lo_t = clip_logit(pf.predict_proba(nh_l[feats])[:, 1])
        return lo_o, lo_t, sigmoid(a * lo_t + b)

    # Fit Tier 0, Tier 1B, Tier 2B
    _, _, p_t0 = fit_platt_lgbm(t0_feats)
    lo_t1b_o, lo_t1b_t, p_t1b = fit_platt_lgbm(t1b_feats)
    _, _, p_t2b = fit_platt_lgbm(t2b_feats)

    # Tier 0 90% max-envelope GC-MCP two-stage policy
    ab_dev = age_band_arr(nh_dev["age"].values)
    ab_l = age_band_arr(nh_l["age"].values)
    rc_dev = pd.Series(nh_dev["race_eth_code"].values).map(RACE_LABELS).fillna("Other/Multi-Racial").values
    rc_l = pd.Series(nh_l["race_eth_code"].values).map(RACE_LABELS).fillna("Other/Multi-Racial").values
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    fi, ci = next(sss.split(nh_dev[t0_feats], y_dev))
    oof_t0c = cross_val_predict(make_lgbm_pipe(), nh_dev[t0_feats].iloc[fi], y_dev[fi], cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    ac, bc = fit_global_platt(clip_logit(oof_t0c), y_dev[fi])
    pf_t0c = make_lgbm_pipe().fit(nh_dev[t0_feats].iloc[fi], y_dev[fi])
    p_cal_t0 = sigmoid(ac * clip_logit(pf_t0c.predict_proba(nh_dev[t0_feats].iloc[ci])[:, 1]) + bc)
    p_te_t0c = sigmoid(ac * clip_logit(pf_t0c.predict_proba(nh_l[t0_feats])[:, 1]) + bc)
    q0_a, q1_a = fit_group_quantiles(y_dev[ci], p_cal_t0, ab_dev[ci], 0.10, min_group_n=25)
    q0_r, q1_r = fit_group_quantiles(y_dev[ci], p_cal_t0, rc_dev[ci], 0.10, min_group_n=25)
    q0_env = np.array([max(q0_a[a], q0_r[r]) for a, r in zip(ab_l, rc_l)])
    q1_env = np.array([max(q1_a[a], q1_r[r]) for a, r in zip(ab_l, rc_l)])
    # Confident negative {0} skips confirmatory lab; {1} and {0,1} receive SCr+uACR
    flag_t0_conf = ~((p_te_t0c <= q0_env) & ~((1.0 - p_te_t0c) <= q1_env))

    # ------------------------------------------------------------------
    # PART A: Dual-Setting Health Economics (LMIC/BD vs US CMS)
    # ------------------------------------------------------------------
    print("=== Experiment 15 Part A: Dual-Setting Health Economics (Per 10,000 Adults) ===", flush=True)
    valid_kw = np.isfinite(kiq_l) & np.isfinite(w_l) & (w_l > 0)
    n_ev = int(valid_kw.sum())
    unaw_v = ((y_l == 1) & (kiq_l == 0))[valid_kw]
    hr_v = (y_hr_l == 1)[valid_kw]
    w_v = w_l[valid_kw]
    us_adults = float(np.sum(w_v))

    scored_ge4 = compute_bang_scored_2007(nh_l) >= 4.0
    kdigo_rule = compute_kdigo_screening_rule(nh_l).astype(bool)

    policies = [
        ("Universal_Lab_Testing", np.ones(len(y_l), dtype=bool), 0.0, 0.0),
        ("KDIGO_Guideline_Rule", kdigo_rule, 0.0, 0.0),
        ("Mod_Partial_SCORED_ge_4_CBC_new", scored_ge4, 1.50, 4.00),      # Needs Hgb if not in EHR
        ("Mod_Partial_SCORED_ge_4_EHR", scored_ge4, 0.0, 0.0),
        ("Tier0_ZeroLab_Bayes5", p_t0 >= BAYES_5, 0.0, 0.0),
        ("Tier0_ZeroLab_Bayes10", p_t0 >= BAYES_10, 0.0, 0.0),
        ("Tier0_Conformal_TwoStage", flag_t0_conf, 0.0, 0.0),
        ("Tier1B_Common10_EHR", p_t1b >= BAYES_5, 0.0, 0.0),
        ("Tier1B_Common10_NewLabs", p_t1b >= BAYES_5, 4.50, 25.00),
    ]
    settings = [
        ("LMIC_Bangladesh_USD", 4.00, "prescreen_lmic", False),
        ("US_CMS_Medicare_USD", 24.00, "prescreen_us", True),
    ]
    econ_rows = []
    for set_name, conf_cost, pre_idx, use_survey_weights in settings:
        univ_cost_10k = 10000.0 * conf_cost
        basis = "cdc_wtmec2yr_weighted" if use_survey_weights else "unweighted_nhanes_sample"
        print(f"\n--- Cost Setting: {set_name} (Confirmatory SCr+uACR = ${conf_cost:.2f}, basis={basis}) ---", flush=True)
        for p_name, flag_full, pre_lmic, pre_us in policies:
            pre_cost = pre_lmic if pre_idx == "prescreen_lmic" else pre_us
            fv = flag_full[valid_kw]
            if use_survey_weights:
                w_tot = float(np.sum(w_v))
                frac_tested = float(np.sum(w_v[fv]) / w_tot)
                det_unaw_10k = 10000.0 * float(np.sum(w_v[fv & unaw_v]) / w_tot)
                pct_unaw = 100.0 * float(np.sum(w_v[fv & unaw_v]) / max(1e-9, np.sum(w_v[unaw_v])))
                pct_hr = 100.0 * float(np.sum(w_v[fv & hr_v]) / max(1e-9, np.sum(w_v[hr_v])))
            else:
                frac_tested = float(fv.mean())
                det_unaw_10k = 10000.0 * float((fv & unaw_v).mean())
                pct_unaw = 100.0 * float((fv & unaw_v).sum() / max(1, unaw_v.sum()))
                pct_hr = 100.0 * float((fv & hr_v).sum() / max(1, hr_v.sum()))
            cost_10k = 10000.0 * (pre_cost + frac_tested * conf_cost)
            cost_per_case = cost_10k / max(1e-6, det_unaw_10k)
            savings_pct = 100.0 * (1.0 - cost_10k / univ_cost_10k)
            us_savings_b = round(float((us_adults / 10000.0) * (univ_cost_10k - cost_10k) / 1e9), 2) if use_survey_weights else None
            econ_rows.append({
                "setting": set_name,
                "weighting_basis": basis,
                "policy": p_name,
                "prescreen_cost_usd": pre_cost,
                "confirm_cost_usd": conf_cost,
                "pct_tested_scr_uacr": round(100.0 * frac_tested, 2),
                "undiag_detected_per_10k": round(det_unaw_10k, 1),
                "pct_undiag_detected": round(pct_unaw, 2),
                "pct_high_risk_detected": round(pct_hr, 2),
                "cost_per_10k_usd": round(cost_10k, 0),
                "cost_per_new_case_usd": round(cost_per_case, 2),
                "savings_vs_universal_pct": round(savings_pct, 2),
                "us_national_savings_billions": us_savings_b,
            })
            print(
                f"  {p_name:32s} | Test={100*frac_tested:5.1f}% | Det={det_unaw_10k:6.1f}/10k ({pct_unaw:5.1f}%) "
                f"| $/10k=${cost_10k:9,.0f} | $/Case=${cost_per_case:6.2f} | Save={savings_pct:5.1f}%",
                flush=True,
            )

    # ------------------------------------------------------------------
    # PART B: Binned 10-Bin Murphy (1973) Brier Score Decomposition
    # ------------------------------------------------------------------
    print("\n=== Experiment 15 Part B: Binned 10-Bin Murphy (1973) Brier Decomposition ===", flush=True)
    # Fit raw, smote, ro_tl XGBoost on NHANES_DEV -> blind NHANES_L
    xgb_raw = make_xgb_pipe().fit(nh_dev[t1b_feats], y_dev)
    p_xraw = xgb_raw.predict_proba(nh_l[t1b_feats])[:, 1]
    xgb_sm = ImbPipeline([
        ("imp", SimpleImputer(strategy="median")), ("scl", StandardScaler()),
        ("sm", SMOTE(random_state=SEED)),
        ("clf", XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
                              colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=2.0, eval_metric="logloss",
                              random_state=SEED, n_jobs=1)),
    ]).fit(nh_dev[t1b_feats], y_dev)
    p_xsm = xgb_sm.predict_proba(nh_l[t1b_feats])[:, 1]
    xgb_rt = ImbPipeline([
        ("imp", SimpleImputer(strategy="median")), ("scl", StandardScaler()),
        ("ro", RandomOverSampler(random_state=SEED)), ("tl", TomekLinks(sampling_strategy="all")),
        ("clf", XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
                              colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=2.0, eval_metric="logloss",
                              random_state=SEED, n_jobs=1)),
    ]).fit(nh_dev[t1b_feats], y_dev)
    p_xrt = xgb_rt.predict_proba(nh_l[t1b_feats])[:, 1]

    # Race×Age multicalibrated LGBM
    ra_dev = np.array([f"{r}__{a}" for r, a in zip(rc_dev, ab_dev)])
    ra_l = np.array([f"{r}__{a}" for r, a in zip(rc_l, ab_l)])
    _, p_t1b_mc, _ = fit_apply_multical(lo_t1b_o, y_dev, ra_dev, lo_t1b_t, ra_l, l2_penalty=10.0)

    # Bang SCORED Platt
    sc_lr = LogisticRegression(C=100.0).fit(compute_bang_scored_2007(nh_dev).reshape(-1, 1), y_dev)
    p_sc = sc_lr.predict_proba(compute_bang_scored_2007(nh_l).reshape(-1, 1))[:, 1]

    brier_rows = []
    for m_lbl, pr in [
        ("xgb__ro_tl", p_xrt),
        ("xgb__smote", p_xsm),
        ("Mod_Partial_SCORED_2007", p_sc),
        ("xgb__raw", p_xraw),
        ("lgbm__Tier_0_Basic", p_t0),
        ("lgbm__raw_platt", p_t1b),
        ("lgbm__race_age_multical", p_t1b_mc),
        ("lgbm__Tier_2B_RoutineNoRenal", p_t2b),
    ]:
        dec = murphy_brier_decomp(y_l, pr, n_bins=10)
        brier_rows.append({"model": m_lbl, **dec})
        print(
            f"  {m_lbl:28s} | Brier={dec['brier']:.5f} | REL={dec['reliability']:.5f} "
            f"| RES={dec['resolution']:.5f} | UNC={dec['uncertainty']:.5f} | gap={dec['decomp_gap']:+.5f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # PART C: Full End-to-End Component Ablation Table (Milestones 1-6)
    # ------------------------------------------------------------------
    print("\n=== Experiment 15 Part C: End-to-End Pipeline Ablation Summary ===", flush=True)
    e1 = json.loads((RESULTS_DIR / "exp1_temporal_benchmark.json").read_text(encoding="utf-8"))
    e4 = json.loads((RESULTS_DIR / "exp4_multicalibration_fairness.json").read_text(encoding="utf-8"))
    e7 = json.loads((RESULTS_DIR / "exp7_stress_and_efficiency.json").read_text(encoding="utf-8"))
    e9 = json.loads((RESULTS_DIR / "exp9_gc_conformal.json").read_text(encoding="utf-8"))
    e10 = json.loads((RESULTS_DIR / "exp10_survival_transfer.json").read_text(encoding="utf-8"))
    e14 = json.loads((RESULTS_DIR / "exp14_intersectional_recourse.json").read_text(encoding="utf-8"))

    lgb_hij = next(r for r in e4["temporal_scaling_rows"] if r["model"] == "lgbm" and r["split"] == "HIJ_to_L")
    lgb_j = next(r for r in e4["temporal_scaling_rows"] if r["model"] == "lgbm" and r["split"] == "J_only_to_L")
    mc_lgb = e4["fairness_remediation"]["lgbm"]["regimes"]["race_age_multical__global_bayes5"]
    gl_lgb = e4["fairness_remediation"]["lgbm"]["regimes"]["global_platt__global_bayes5"]
    ro_b5 = e1["models"]["xgb__ro_tl"]["test_at_bayes_5to1"]
    pl_050 = e1["models"]["xgb__raw_platt"]["test_at_0.50"]
    pl_b5 = e1["models"]["xgb__raw_platt"]["test_at_bayes_5to1"]
    m_18 = next(s["class1_ckd_coverage"] for s in e9["models"]["lgbm"]["marginal_split_cp"]["subgroups"] if s["subgroup"] == "18-44")
    env_s = e14["intersectional_conformal"]["lgbm"]["max_envelope_gc_mcp"]["summary"]
    mi100 = next(r for r in e7["missing_lab_stress"] if r["model"] == "xgb_mice_ind" and r["mask_rate"] == 1.0)["roc_auc_mean"]
    md100 = next(r for r in e7["missing_lab_stress"] if r["model"] == "xgb_median" and r["mask_rate"] == 1.0)["roc_auc_mean"]
    tw_s25 = next(r for r in e7["tawam_sample_efficiency"] if r["strategy"] == "regularized_stacking_transfer" and r["n_adapt"] == 25)["roc_auc_mean"]
    tw_m25 = next(r for r in e7["tawam_sample_efficiency"] if r["strategy"] == "mumu_retrain_ro_tl" and r["n_adapt"] == 25)["roc_auc_mean"]

    ece_ratio_ro_vs_platt = ro_b5["ece_10q"] / max(1e-9, pl_b5["ece_10q"])
    bacc_diff_ro_vs_platt = ro_b5["balanced_accuracy"] - pl_b5["balanced_accuracy"]

    ablation_rows = [
        {"component_removed": "Full Framework (Reference)", "primary_metric": "Blind AUC / ECE / Refer", "with_component": f"{lgb_hij['roc_auc']:.4f} / {mc_lgb['ece_10q']:.4f} / {env_s['pct_refer_01']:.1f}%", "without_component": "—", "impact": f"Ref (Size={env_s['avg_set_size']:.3f}, Skip={env_s['pct_conf_neg_0']:.1f}%, race at inf.)"},
        {"component_removed": "− Multi-Cycle Scaling (5k only)", "primary_metric": "ROC-AUC / ECE", "with_component": f"{lgb_hij['roc_auc']:.4f} / {lgb_hij['ece_10q']:.4f}", "without_component": f"{lgb_j['roc_auc']:.4f} / {lgb_j['ece_10q']:.4f}", "impact": f"{lgb_j['roc_auc']-lgb_hij['roc_auc']:+.4f} AUC, {(lgb_j['ece_10q']/lgb_hij['ece_10q']-1)*100:+.0f}% ECE"},
        {"component_removed": "− Natural Prev. + Platt (use RO+TL)", "primary_metric": "ECE / BAcc@0.167", "with_component": f"{pl_b5['ece_10q']:.4f} / {pl_b5['balanced_accuracy']:.4f}", "without_component": f"{ro_b5['ece_10q']:.4f} / {ro_b5['balanced_accuracy']:.4f}", "impact": f"{ece_ratio_ro_vs_platt:.1f}× worse ECE, {bacc_diff_ro_vs_platt:+.3f} BAcc"},
        {"component_removed": "− Cost-Sensitive Thr. (use 0.50)", "primary_metric": "Sensitivity / BAcc", "with_component": f"{pl_b5['sensitivity']:.3f} / {pl_b5['balanced_accuracy']:.3f}", "without_component": f"{pl_050['sensitivity']:.3f} / {pl_050['balanced_accuracy']:.3f}", "impact": f"{(pl_050['sensitivity']-pl_b5['sensitivity'])*100:+.1f} pp Sensitivity"},
        {"component_removed": "− Race-Aware Race×Age Multical.", "primary_metric": "NH Black |CITL|", "with_component": f"{abs(mc_lgb['nh_black_citl']):.4f}", "without_component": f"{abs(gl_lgb['nh_black_citl']):.4f}", "impact": f"{(abs(gl_lgb['nh_black_citl'])/abs(mc_lgb['nh_black_citl'])-1)*100:+.0f}% NH Black bias (requires race at inf.)"},
        {"component_removed": "− Max-Envelope GC-MCP (use Marginal)", "primary_metric": "Worst Age / Race / Refer", "with_component": f"{env_s['worst_age_ckd_cov']:.3f} / {env_s['worst_race_ckd_cov']:.3f} / {env_s['pct_refer_01']:.1f}%", "without_component": f"{m_18:.3f} / 0.292 / —", "impact": f"18–44 drops; env. trades {env_s['pct_refer_01']:.1f}% refer (race at inf.)"},
        {"component_removed": "− MICE+Indicator (use Median Imp.)", "primary_metric": "AUC @ 100% Lab Miss.", "with_component": f"{mi100:.4f}", "without_component": f"{md100:.4f}", "impact": f"{(md100-mi100)*100:+.2f} pp AUC drop"},
        {"component_removed": "− Cross-Cohort Transfer (use Retrain)", "primary_metric": "Tawam AUC @ n=25", "with_component": f"{tw_s25:.4f}", "without_component": f"{tw_m25:.4f}", "impact": f"{(tw_m25-tw_s25)*100:+.1f} pp AUC collapse"},
    ]
    for ar in ablation_rows:
        print(f"  {ar['component_removed']:38s} | {ar['impact']}", flush=True)

    out_json = {
        "seed": SEED,
        "methodology_caveats": {
            "weighting_bases": (
                "LMIC_Bangladesh_USD uses unweighted NHANES sample fractions while "
                "US_CMS_Medicare_USD uses CDC WTMEC2YR survey weights; the two settings "
                "are NOT on the same weighting basis and should not be compared directly."
            ),
            "lmic_data_source": (
                "LMIC_Bangladesh_USD is a cost-sensitivity illustration applying "
                "illustrative Bangladesh lab unit prices ($4 confirmatory SCr+uACR) to "
                "US NHANES prevalence and KIQ022 unawareness; no Bangladeshi patient data "
                "are used."
            ),
            "race_at_inference_conformal": (
                "Tier0_Conformal_TwoStage uses max_envelope_gc_mcp quantiles and "
                "therefore requires race/ethnicity at inference time."
            ),
            "unrenormalized_us_weights": (
                "WTMEC2YR weights are summed over complete-case rows without "
                "renormalization for lab/KIQ022 missingness, so absolute US adult "
                "projections slightly undercount the full adult population."
            ),
        },
        "health_economics_per_10k": econ_rows,
        "murphy_brier_decomposition": brier_rows,
        "pipeline_ablation": ablation_rows,
    }
    (RESULTS_DIR / "exp15_economics_brier_ablation.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    pd.DataFrame(econ_rows).to_csv(RESULTS_DIR / "exp15_health_economics.csv", index=False)
    pd.DataFrame(brier_rows).to_csv(RESULTS_DIR / "exp15_brier_decomposition.csv", index=False)
    pd.DataFrame(ablation_rows).to_csv(RESULTS_DIR / "exp15_pipeline_ablation.csv", index=False)
    print("\nSaved all Experiment 15 results cleanly!", flush=True)


if __name__ == "__main__":
    main()
