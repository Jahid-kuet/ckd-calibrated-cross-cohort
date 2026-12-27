"""Experiment 8: Modified partial clinical risk score baseline (modified partial
Bang SCORED 2007 non-renal proxy omitting proteinuria and PVD; originally
developed for eGFR < 60), KDIGO screening rule, NRI/IDI, matched-workload
undiagnosed yield, and CDC survey-weighted (WTMEC2YR) US population inference.

Dev: NHANES 2013-2018 (n=15,745) -> Blind test: NHANES 2021-2023 (n=5,516)
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp4_multicalibration_fairness import age_band_arr, fit_apply_multical, fit_global_platt  # noqa: E402
from harmonize import TIER1_COMMON_FEATURES  # noqa: E402
from metrics_utils import (  # noqa: E402
    clip_logit,
    compute_ece,
    decision_curve_net_benefit,
    evaluate_at_threshold,
    holm_bonferroni,
    paired_bootstrap_test,
    sigmoid,
)

warnings.filterwarnings("ignore")

PROC_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42
BAYES_5 = 1.0 / 6.0
BAYES_10 = 1.0 / 11.0

RACE_LABELS = {
    1.0: "Mexican American",
    2.0: "Other Hispanic",
    3.0: "Non-Hispanic White",
    4.0: "Non-Hispanic Black",
    6.0: "Non-Hispanic Asian",
    7.0: "Other/Multi-Racial",
}


def compute_bang_scored_2007(df: pd.DataFrame) -> np.ndarray:
    """Modified partial Bang et al. (Arch Intern Med 2007) SCORED non-renal proxy.

    Caveats (important for fair comparison):
      1. Proteinuria/uACR is strictly excluded to avoid circular leakage.
      2. Peripheral vascular disease (PVD) is unavailable in NHANES 2013-2023 and omitted.
      3. Originally developed for eGFR < 60 mL/min/1.73m2, whereas this benchmark also
         evaluates KDIGO CKD (eGFR < 60 OR uACR >= 30).
    Included items:
      - Age: 50-59 (+2), 60-69 (+3), >=70 (+4)
      - Female sex: +1
      - Anemia (Hgb < 12 g/dL female, < 13 g/dL male): +1
      - Hypertension history: +1
      - Diabetes history: +1
      - Cardiovascular disease history (MI/CHD/angina/stroke): +1
      - Heart failure / CHF history: +1
    Missing binary items conservatively treated as 0 (primary-care scoring).
    """
    age = df["age"].to_numpy(dtype=float)
    fem = df["sex_female"].to_numpy(dtype=float) == 1.0
    hgb = df["hemoglobin"].to_numpy(dtype=float)
    htn = (df["hypertension_hx"].fillna(0).to_numpy(dtype=float) == 1.0)
    dm = (df["diabetes_hx"].fillna(0).to_numpy(dtype=float) == 1.0)
    cvd = (df["cvd_hx"].fillna(0).to_numpy(dtype=float) == 1.0) if "cvd_hx" in df.columns else np.zeros(len(df), dtype=bool)
    chf = (df["chf_hx"].fillna(0).to_numpy(dtype=float) == 1.0) if "chf_hx" in df.columns else np.zeros(len(df), dtype=bool)

    anemia = np.where(np.isfinite(hgb), np.where(fem, hgb < 12.0, hgb < 13.0), False)
    score = (
        np.where((age >= 50) & (age < 60), 2.0, 0.0)
        + np.where((age >= 60) & (age < 70), 3.0, 0.0)
        + np.where(age >= 70, 4.0, 0.0)
        + fem.astype(float)
        + anemia.astype(float)
        + htn.astype(float)
        + dm.astype(float)
        + cvd.astype(float)
        + chf.astype(float)
    )
    return score


def compute_kdigo_screening_rule(df: pd.DataFrame) -> np.ndarray:
    """Standard high-risk screening trigger: Diabetes OR Hypertension OR Age >= 60."""
    dm = df["diabetes_hx"].fillna(0).to_numpy(dtype=float) == 1.0
    htn = df["hypertension_hx"].fillna(0).to_numpy(dtype=float) == 1.0
    age60 = df["age"].to_numpy(dtype=float) >= 60.0
    return (dm | htn | age60).astype(int)


def weighted_ece(y_true: np.ndarray, y_prob: np.ndarray, weights: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    w = np.asarray(weights, dtype=float)
    order = np.argsort(p)
    p_s, y_s, w_s = p[order], y[order], w[order]
    cum_w = np.cumsum(w_s) / np.sum(w_s)
    bins = np.searchsorted(np.linspace(0.0, 1.0, n_bins + 1)[1:], cum_w, side="left")
    bins = np.clip(bins, 0, n_bins - 1)
    ece = 0.0
    w_tot = np.sum(w_s)
    for b in range(n_bins):
        m = bins == b
        if not np.any(m):
            continue
        wb = np.sum(w_s[m])
        if wb <= 0:
            continue
        ece += (wb / w_tot) * abs(np.average(p_s[m], weights=w_s[m]) - np.average(y_s[m], weights=w_s[m]))
    return float(ece)


def nri_idi_with_bootstrap(
    y_true: np.ndarray,
    p_new: np.ndarray,
    p_ref: np.ndarray,
    thr: float = BAYES_5,
    n_boot: int = 1000,
    seed: int = SEED,
) -> dict:
    """Compute Continuous NRI, Categorical NRI (at thr), and IDI with 95% CIs."""
    def calc(yt: np.ndarray, pn: np.ndarray, pr: np.ndarray) -> tuple[float, float, float]:
        ev = yt == 1
        nev = yt == 0
        diff = pn - pr
        # Continuous NRI
        nri_ev_c = np.mean(diff[ev] > 0) - np.mean(diff[ev] < 0)
        nri_nev_c = np.mean(diff[nev] < 0) - np.mean(diff[nev] > 0)
        nri_cont = float(nri_ev_c + nri_nev_c)
        # Categorical NRI at thr
        cn = (pn >= thr).astype(int)
        cr = (pr >= thr).astype(int)
        cd = cn - cr
        nri_ev_cat = np.mean(cd[ev] == 1) - np.mean(cd[ev] == -1)
        nri_nev_cat = np.mean(cd[nev] == -1) - np.mean(cd[nev] == 1)
        nri_cat = float(nri_ev_cat + nri_nev_cat)
        # IDI
        idi = float((np.mean(pn[ev]) - np.mean(pr[ev])) - (np.mean(pn[nev]) - np.mean(pr[nev])))
        return nri_cont, nri_cat, idi

    obs_nc, obs_nct, obs_idi = calc(y_true, p_new, p_ref)
    rng = np.random.default_rng(seed)
    pos_i = np.where(y_true == 1)[0]
    neg_i = np.where(y_true == 0)[0]
    nc_b, nct_b, idi_b = [], [], []
    for _ in range(n_boot):
        idx = np.concatenate([
            rng.choice(pos_i, size=len(pos_i), replace=True),
            rng.choice(neg_i, size=len(neg_i), replace=True),
        ])
        a, b, c = calc(y_true[idx], p_new[idx], p_ref[idx])
        nc_b.append(a); nct_b.append(b); idi_b.append(c)

    def pack(obs: float, arr: list[float]) -> dict:
        v = np.asarray(arr, dtype=float)
        lo, hi = np.quantile(v, [0.025, 0.975])
        p_two = float(min(1.0, 2.0 * min(np.mean(v <= 0), np.mean(v >= 0))))
        return {"value": round(obs, 4), "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4), "p_value": round(p_two, 5)}

    return {
        "continuous_nri": pack(obs_nc, nc_b),
        "categorical_nri_at_bayes5": pack(obs_nct, nct_b),
        "idi": pack(obs_idi, idi_b),
    }


def make_lgbm_pipe() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LGBMClassifier(
            n_estimators=200, max_depth=3, num_leaves=7, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=2.0,
            random_state=SEED, n_jobs=1, verbose=-1,
        )),
    ])


def main() -> None:
    nh_dev = pd.read_csv(PROC_DIR / "nhanes_dev_2013_2018.csv")
    nh_l = pd.read_csv(PROC_DIR / "nhanes_2021_2023.csv")

    sc_dev = compute_bang_scored_2007(nh_dev)
    sc_l = compute_bang_scored_2007(nh_l)
    kdigo_rule_l = compute_kdigo_screening_rule(nh_l)
    scored_ge4_l = (sc_l >= 4.0).astype(int)

    tier0_feats = ["age", "sex_female", "bmi", "sbp", "dbp", "diabetes_hx", "hypertension_hx", "smoking_hx"]
    tier1b_feats = list(TIER1_COMMON_FEATURES)
    tier1c_feats = list(TIER1_COMMON_FEATURES) + ["hemoglobin"]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    endpoints = ["ckd_kdigo", "ckd_stage35", "ckd_kdigo_high_risk"]

    print("=== Experiment 8 Part A: Clinical Baselines vs ML Tiers (3 Endpoints) ===", flush=True)
    comp_rows = []
    nri_tests = []
    cached_kdigo_probs: dict[str, np.ndarray] = {}
    cached_kdigo_oof_logits: dict[str, np.ndarray] = {}
    cached_kdigo_te_logits: dict[str, np.ndarray] = {}

    for ep in endpoints:
        y_dev = nh_dev[ep].values
        y_l = nh_l[ep].values

        # 1. Platt-calibrated Bang SCORED 2007 (integer point score -> logistic probability)
        sc_lr = LogisticRegression(C=100.0, solver="lbfgs", max_iter=1000)
        sc_lr.fit(sc_dev.reshape(-1, 1), y_dev)
        p_sc_l = sc_lr.predict_proba(sc_l.reshape(-1, 1))[:, 1]

        models_ep: dict[str, np.ndarray] = {"Mod_Partial_SCORED_2007": p_sc_l}
        for label, feats in [
            ("Tier_0_ZeroLab_LGBM", tier0_feats),
            ("Tier_1B_Common10_LGBM", tier1b_feats),
            ("Tier_1C_CBC_LGBM", tier1c_feats),
        ]:
            pipe_oof = make_lgbm_pipe()
            oof_raw = cross_val_predict(pipe_oof, nh_dev[feats], y_dev, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
            oof_logits = clip_logit(oof_raw)
            a0, b0 = fit_global_platt(oof_logits, y_dev)

            pipe_f = make_lgbm_pipe().fit(nh_dev[feats], y_dev)
            te_logits = clip_logit(pipe_f.predict_proba(nh_l[feats])[:, 1])
            models_ep[label] = sigmoid(a0 * te_logits + b0)
            if ep == "ckd_kdigo" and label == "Tier_1B_Common10_LGBM":
                cached_kdigo_oof_logits["t1b"] = oof_logits
                cached_kdigo_te_logits["t1b"] = te_logits

        if ep == "ckd_kdigo":
            cached_kdigo_probs = dict(models_ep)

        print(f"\n--- Endpoint: {ep} (prev={y_l.mean()*100:.2f}%) ---", flush=True)
        for m_label, pr in models_ep.items():
            ev = evaluate_at_threshold(y_l, pr, threshold=BAYES_5)
            dca = {f"nb_{int(round(d['threshold']*1000))}": d["net_benefit_model"]
                   for d in decision_curve_net_benefit(y_l, pr, [0.10, BAYES_5, 0.25])}
            comp_rows.append({
                "endpoint": ep,
                "model": m_label,
                "roc_auc": ev["roc_auc"],
                "pr_auc": ev["pr_auc"],
                "brier": ev["brier"],
                "ece_10q": ev["ece_10q"],
                "sen_bayes5": ev["sensitivity"],
                "spe_bayes5": ev["specificity"],
                "bacc_bayes5": ev["balanced_accuracy"],
                **dca,
            })
            print(
                f"  {m_label:24s} | AUC={ev['roc_auc']:.4f} | PR={ev['pr_auc']:.4f} "
                f"| Brier={ev['brier']:.4f} | ECE={ev['ece_10q']:.4f} | NB@0.167={dca['nb_167']:.4f}",
                flush=True,
            )

        # NRI / IDI / paired bootstrap AUC vs Bang SCORED 2007
        for m_label in ["Tier_0_ZeroLab_LGBM", "Tier_1B_Common10_LGBM", "Tier_1C_CBC_LGBM"]:
            auc_t = paired_bootstrap_test(y_l, models_ep[m_label], p_sc_l, roc_auc_score, n_boot=1000, seed=SEED)
            ni = nri_idi_with_bootstrap(y_l, models_ep[m_label], p_sc_l, thr=BAYES_5, n_boot=1000, seed=SEED)
            nri_tests.append({
                "endpoint": ep,
                "model_vs_scored": m_label,
                "delta_roc_auc": auc_t,
                **ni,
            })
            print(
                f"    vs SCORED [{m_label:21s}]: dAUC={auc_t['obs_diff']:+.4f} (p={auc_t['p_value']:.4f}) "
                f"| cNRI={ni['continuous_nri']['value']:+.3f} | catNRI={ni['categorical_nri_at_bayes5']['value']:+.3f} "
                f"| IDI={ni['idi']['value']:+.4f}",
                flush=True,
            )

    # Holm-adjust delta-AUC p-values
    adj_p = holm_bonferroni([t["delta_roc_auc"]["p_value"] for t in nri_tests])
    for t, ap in zip(nri_tests, adj_p):
        t["delta_roc_auc"]["p_holm"] = ap

    # Matched-workload undiagnosed CKD yield (KIQ022)
    kiq_l = nh_l["ckd_awareness_kiq022"].values
    valid_k = np.isfinite(kiq_l)
    y_l_k = nh_l["ckd_kdigo"].values
    unaware_mask = (y_l_k == 1) & valid_k & (kiq_l == 0)
    n_unaware = int(unaware_mask.sum())
    p_t1b = cached_kdigo_probs["Tier_1B_Common10_LGBM"]

    def workload_yield(flag_bool: np.ndarray, name: str) -> dict:
        f_v = flag_bool & valid_k
        n_flag = int(f_v.sum())
        det = int((f_v & unaware_mask).sum())
        return {
            "rule": name,
            "n_flagged": n_flag,
            "pct_population_flagged": round(100.0 * n_flag / int(valid_k.sum()), 2),
            "undiagnosed_detected": det,
            "pct_undiagnosed_detected": round(100.0 * det / n_unaware, 2),
            "nns": round(n_flag / max(1, det), 2),
        }

    # Exact top-k threshold matching SCORED>=4 and KDIGO rule screening fraction
    def match_workload_mask(scores: np.ndarray, target_flag_count: int) -> np.ndarray:
        thr_val = np.sort(scores[valid_k])[-target_flag_count]
        return scores >= thr_val

    n_sc4 = int((scored_ge4_l.astype(bool) & valid_k).sum())
    n_kd = int((kdigo_rule_l.astype(bool) & valid_k).sum())
    matched_yield = [
        workload_yield(scored_ge4_l.astype(bool), "Mod_Partial_SCORED_ge_4"),
        workload_yield(match_workload_mask(p_t1b, n_sc4), "Tier_1B_LGBM_matched_to_Mod_Partial_SCORED_ge_4"),
        workload_yield(kdigo_rule_l.astype(bool), "KDIGO_Guideline_Rule"),
        workload_yield(match_workload_mask(p_t1b, n_kd), "Tier_1B_LGBM_matched_to_KDIGO_Rule"),
        workload_yield(p_t1b >= BAYES_5, "Tier_1B_LGBM_Bayes_5to1"),
        workload_yield(p_t1b >= BAYES_10, "Tier_1B_LGBM_Bayes_10to1"),
    ]
    print("\n--- Matched-Workload Undiagnosed CKD Yield (KIQ022, NHANES 2021-23) ---", flush=True)
    for row in matched_yield:
        print(
            f"  {row['rule']:36s} | flagged={row['pct_population_flagged']:5.1f}% "
            f"| det={row['undiagnosed_detected']:3d}/{n_unaware} ({row['pct_undiagnosed_detected']:5.1f}%) "
            f"| NNS={row['nns']:.2f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # PART B: CDC Survey-Weighted Nationally Representative Inference (WTPH2YR)
    # ------------------------------------------------------------------
    print("\n=== Experiment 8 Part B: CDC Survey-Weighted US Population Inference (WTPH2YR) ===", flush=True)
    w_all = nh_l["wtph2yr"].to_numpy(dtype=float)
    w_ok = np.isfinite(w_all) & (w_all > 0)
    w = w_all[w_ok]
    yw = nh_l["ckd_kdigo"].to_numpy(dtype=int)[w_ok]
    us_adults_m = float(np.sum(w) / 1e6)
    us_ckd_m = float(np.sum(w[yw == 1]) / 1e6)

    # Race×Age multicalibrated probabilities (fitted strictly on dev OOF)
    ab_dev = age_band_arr(nh_dev["age"].values)
    ab_l = age_band_arr(nh_l["age"].values)
    race_dev = pd.Series(nh_dev["race_eth_code"].values).map(RACE_LABELS).fillna("Other/Multi-Racial").values
    race_l = pd.Series(nh_l["race_eth_code"].values).map(RACE_LABELS).fillna("Other/Multi-Racial").values
    ra_dev = np.array([f"{r}__{a}" for r, a in zip(race_dev, ab_dev)])
    ra_l = np.array([f"{r}__{a}" for r, a in zip(race_l, ab_l)])
    _, p_t1b_mc, _ = fit_apply_multical(
        cached_kdigo_oof_logits["t1b"], nh_dev["ckd_kdigo"].values, ra_dev,
        cached_kdigo_te_logits["t1b"], ra_l, l2_penalty=10.0,
    )

    sw_rows = []
    for m_lbl, p_full in [
        ("Mod_Partial_SCORED_2007", cached_kdigo_probs["Mod_Partial_SCORED_2007"]),
        ("Tier_0_ZeroLab_LGBM", cached_kdigo_probs["Tier_0_ZeroLab_LGBM"]),
        ("Tier_1B_Common10_LGBM_global", p_t1b),
        ("Tier_1B_Common10_LGBM_race_age_mc", p_t1b_mc),
        ("Tier_1C_CBC_LGBM", cached_kdigo_probs["Tier_1C_CBC_LGBM"]),
    ]:
        pw = p_full[w_ok]
        w_auc = float(roc_auc_score(yw, pw, sample_weight=w))
        w_pr = float(average_precision_score(yw, pw, sample_weight=w))
        w_brier = float(brier_score_loss(yw, pw, sample_weight=w))
        w_ece = weighted_ece(yw, pw, w, n_bins=10)
        w_citl = float(np.average(pw, weights=w) - np.average(yw, weights=w))
        sw_rows.append({
            "model": m_lbl,
            "n_unweighted": int(w_ok.sum()),
            "us_adults_represented_millions": round(us_adults_m, 2),
            "weighted_prevalence_pct": round(100.0 * float(np.average(yw, weights=w)), 2),
            "weighted_roc_auc": round(w_auc, 4),
            "weighted_pr_auc": round(w_pr, 4),
            "weighted_brier": round(w_brier, 4),
            "weighted_ece_10q": round(w_ece, 4),
            "weighted_citl": round(w_citl, 4),
        })
        print(
            f"  [WTPH2YR] {m_lbl:34s} | AUC={w_auc:.4f} | PR={w_pr:.4f} "
            f"| Brier={w_brier:.4f} | ECE={w_ece:.4f} | CITL={w_citl:+.4f}",
            flush=True,
        )

    # Weighted Race/Ethnicity CITL before vs after race_age_multical
    race_w = race_l[w_ok]
    w_race_citl = {}
    for r in sorted(set(race_w)):
        mr = race_w == r
        w_race_citl[r] = {
            "us_millions": round(float(np.sum(w[mr]) / 1e6), 2),
            "weighted_prev_pct": round(100.0 * float(np.average(yw[mr], weights=w[mr])), 2),
            "global_platt_citl": round(float(np.average(p_t1b[w_ok][mr], weights=w[mr]) - np.average(yw[mr], weights=w[mr])), 4),
            "race_age_mc_citl": round(float(np.average(p_t1b_mc[w_ok][mr], weights=w[mr]) - np.average(yw[mr], weights=w[mr])), 4),
        }

    # US National Projections (Millions of Adults) for Undiagnosed CKD
    w_k = w_all[w_ok & valid_k]
    yw_k = y_l_k[w_ok & valid_k]
    kiq_w = kiq_l[w_ok & valid_k]
    unaw_w = (yw_k == 1) & (kiq_w == 0)
    us_unaw_m = float(np.sum(w_k[unaw_w]) / 1e6)
    us_proj = {
        "us_adults_with_kiq022_millions": round(float(np.sum(w_k) / 1e6), 2),
        "us_ckd_adults_millions": round(float(np.sum(w_k[yw_k == 1]) / 1e6), 2),
        "us_unaware_ckd_adults_millions": round(us_unaw_m, 2),
        "us_unaware_pct_weighted": round(100.0 * us_unaw_m / float(np.sum(w_k[yw_k == 1]) / 1e6), 2),
        "strategies_millions_detected": {},
    }
    for s_name, mask_full in [
        ("Mod_Partial_SCORED_ge_4", scored_ge4_l.astype(bool)),
        ("Tier_1B_matched_to_Mod_Partial_SCORED_ge_4", match_workload_mask(p_t1b, n_sc4)),
        ("KDIGO_Guideline_Rule", kdigo_rule_l.astype(bool)),
        ("Tier_1B_matched_to_KDIGO_Rule", match_workload_mask(p_t1b, n_kd)),
        ("Tier_1B_Bayes_5to1", p_t1b >= BAYES_5),
        ("Tier_1B_Bayes_10to1", p_t1b >= BAYES_10),
    ]:
        mw = mask_full[w_ok & valid_k]
        det_m = float(np.sum(w_k[mw & unaw_w]) / 1e6)
        scr_m = float(np.sum(w_k[mw]) / 1e6)
        us_proj["strategies_millions_detected"][s_name] = {
            "screened_millions": round(scr_m, 2),
            "undiagnosed_detected_millions": round(det_m, 2),
            "pct_us_undiagnosed_detected": round(100.0 * det_m / us_unaw_m, 2),
        }
    print(f"  US adults represented (NHANES 2021-23): {us_adults_m:.1f}M | CKD: {us_ckd_m:.1f}M | Unaware: {us_unaw_m:.1f}M ({us_proj['us_unaware_pct_weighted']:.1f}%)", flush=True)

    out_json = {
        "seed": SEED,
        "bang_scored_caveat": (
            "Model key 'Mod_Partial_SCORED_2007' denotes a modified partial non-renal proxy "
            "omitting proteinuria/uACR (to prevent circular leakage) and peripheral "
            "vascular disease (PVD, unavailable in NHANES 2013-2023). The original "
            "Bang et al. (2007) score was developed for eGFR < 60 mL/min/1.73m2, not "
            "albuminuria-inclusive KDIGO CKD."
        ),
        "survey_weight_note": (
            "us_adults_represented_millions sums CDC phlebotomy weight WTPH2YR "
            "(required for blood-analyte analysis in NHANES 2021-2023) over complete-case "
            "adults without renormalizing for missing-lab or KIQ022 exclusions (232.27M "
            "complete-case vs 253.64M full BIOPRO_L adult target)."
        ),
        "baselines_comparison": comp_rows,
        "nri_idi_delta_auc_vs_bang_scored": nri_tests,
        "matched_workload_undiagnosed_yield": matched_yield,
        "survey_weighted_metrics": sw_rows,
        "survey_weighted_race_citl": w_race_citl,
        "us_national_projections_millions": us_proj,
    }
    (RESULTS_DIR / "exp8_clinical_baselines.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    pd.DataFrame(comp_rows).to_csv(RESULTS_DIR / "exp8_baselines_comparison.csv", index=False)
    pd.DataFrame(sw_rows).to_csv(RESULTS_DIR / "exp8_survey_weighted.csv", index=False)
    print("\nSaved all Experiment 8 results cleanly!", flush=True)


if __name__ == "__main__":
    main()
