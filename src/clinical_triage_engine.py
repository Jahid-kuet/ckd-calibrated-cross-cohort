"""Deployable Clinical CKD Triage Engine (Milestone 4).

Integrates:
  1. Calibrated LightGBM models (any KDIGO CKD, Stage 3-5 eGFR<60, Albuminuria uACR>=30, KDIGO High-Risk)
  2. Empirical-Bayes Shrunk Race×Age Multicalibration (on top of strictly race-free base models)
  3. Exchangeable Age×Class Group-Conditional Mondrian Conformal Prediction (90% nominal coverage)
  4. Exact patient-level TreeSHAP local feature attributions

CLI:
  python src/clinical_triage_engine.py --fit-and-demo
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp4_multicalibration_fairness import age_band_arr, fit_apply_multical, fit_global_platt  # noqa: E402
from exp9_group_conditional_conformal import RACE_LABELS, fit_group_quantiles  # noqa: E402
from harmonize import TIER1_COMMON_FEATURES  # noqa: E402
from metrics_utils import clip_logit, sigmoid  # noqa: E402

warnings.filterwarnings("ignore")

PROC_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42
NOMINAL_ALPHA = 0.10


def _make_lgbm_pipe(seed: int = SEED) -> Pipeline:
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("scl", StandardScaler()),
        ("clf", LGBMClassifier(
            n_estimators=200, max_depth=3, num_leaves=7, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=2.0,
            random_state=seed, n_jobs=1, verbose=-1,
        )),
    ])


def _age_band_single(age: float) -> str:
    if age < 45.0:
        return "18-44"
    if age < 65.0:
        return "45-64"
    return "65+"


class CKDTriageEngine:
    """Self-contained CKD non-renal screening & selective-referral triage engine."""

    def __init__(self) -> None:
        self.models: dict[str, Pipeline] = {}
        self.config: dict[str, Any] = {}
        self._explainer: shap.TreeExplainer | None = None

    def fit_from_processed_data(self, dev_csv: Path | None = None) -> "CKDTriageEngine":
        path = dev_csv or (PROC_DIR / "nhanes_dev_2013_2018.csv")
        df = pd.read_csv(path)
        X = df[TIER1_COMMON_FEATURES]
        ab = age_band_arr(df["age"].values)
        race = pd.Series(df["race_eth_code"].values).map(RACE_LABELS).fillna("Other/Multi-Racial").values
        ra = np.array([f"{r}__{a}" for r, a in zip(race, ab)])

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        endpoints = {
            "any_ckd": "ckd_kdigo",
            "stage35_egfr": "ckd_stage35",
            "albuminuria_uacr": "albuminuria",
            "kdigo_high_risk": "ckd_kdigo_high_risk",
        }

        platt_params: dict[str, dict[str, float]] = {}
        base_prevalences: dict[str, float] = {}

        for key, col in endpoints.items():
            y = df[col].values
            base_prevalences[key] = round(float(y.mean()), 5)
            pipe_oof = _make_lgbm_pipe()
            oof_raw = cross_val_predict(pipe_oof, X, y, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
            oof_lo = clip_logit(oof_raw)
            a0, b0 = fit_global_platt(oof_lo, y)
            platt_params[key] = {"a0": round(a0, 5), "b0": round(b0, 5)}

            pipe_f = _make_lgbm_pipe().fit(X, y)
            self.models[key] = pipe_f

            if key == "any_ckd":
                _, _, mc_params = fit_apply_multical(oof_lo, y, ra, oof_lo, ra, l2_penalty=10.0)

        # Exchangeable 80/20 Age×Class GC-MCP quantiles for any_ckd at 90% nominal coverage
        y_all = df["ckd_kdigo"].values
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
        fit_i, cal_i = next(sss.split(X, y_all))
        oof_c = cross_val_predict(_make_lgbm_pipe(), X.iloc[fit_i], y_all[fit_i], cv=cv, method="predict_proba", n_jobs=1)[:, 1]
        ac, bc = fit_global_platt(clip_logit(oof_c), y_all[fit_i])
        p_fit = _make_lgbm_pipe().fit(X.iloc[fit_i], y_all[fit_i])
        p_cal = sigmoid(ac * clip_logit(p_fit.predict_proba(X.iloc[cal_i])[:, 1]) + bc)
        q0_map, q1_map = fit_group_quantiles(y_all[cal_i], p_cal, ab[cal_i], alpha=NOMINAL_ALPHA, min_group_n=25)

        self.config = {
            "version": "4.0.0",
            "features": list(TIER1_COMMON_FEATURES),
            "nominal_coverage": 1.0 - NOMINAL_ALPHA,
            "bayes_5to1_threshold": round(1.0 / 6.0, 4),
            "platt_params": platt_params,
            "race_age_multical": mc_params,
            "base_prevalences": base_prevalences,
            "age_class_gc_mcp_q0": {k: round(float(v), 5) for k, v in q0_map.items()},
            "age_class_gc_mcp_q1": {k: round(float(v), 5) for k, v in q1_map.items()},
        }
        self._explainer = shap.TreeExplainer(self.models["any_ckd"].named_steps["clf"])
        return self

    def save(self, out_dir: Path = RESULTS_DIR) -> tuple[Path, Path]:
        cfg_path = out_dir / "triage_engine_config.json"
        mod_path = out_dir / "triage_engine_models.joblib"
        cfg_path.write_text(json.dumps(self.config, indent=2), encoding="utf-8")
        joblib.dump(self.models, mod_path, compress=3)
        return cfg_path, mod_path

    @classmethod
    def load(cls, in_dir: Path = RESULTS_DIR) -> "CKDTriageEngine":
        eng = cls()
        eng.config = json.loads((in_dir / "triage_engine_config.json").read_text(encoding="utf-8"))
        eng.models = joblib.load(in_dir / "triage_engine_models.joblib")
        eng._explainer = shap.TreeExplainer(eng.models["any_ckd"].named_steps["clf"])
        return eng

    def predict_patient(self, patient: dict[str, Any]) -> dict[str, Any]:
        row = {f: patient.get(f, np.nan) for f in self.config["features"]}
        df_one = pd.DataFrame([row])
        age = float(patient["age"])
        ab = _age_band_single(age)
        race = str(patient.get("race_ethnicity", "Other/Multi-Racial"))
        stratum = f"{race}__{ab}"

        probs: dict[str, float] = {}
        raw_logits: dict[str, float] = {}
        for key, pipe in self.models.items():
            p_raw = float(pipe.predict_proba(df_one)[0, 1])
            lo = float(clip_logit(np.array([p_raw]))[0])
            raw_logits[key] = lo
            pp = self.config["platt_params"][key]
            probs[key] = float(sigmoid(pp["a0"] * lo + pp["b0"]))

        # Empirical-Bayes shrunk race×age multicalibrated probability for any_ckd
        mc = self.config["race_age_multical"]
        a0, b0 = mc["global"]["a0"], mc["global"]["b0"]
        st = mc["strata"].get(stratum, {"delta_a": 0.0, "delta_b": 0.0})
        p_any_mc = float(sigmoid((a0 + st["delta_a"]) * raw_logits["any_ckd"] + (b0 + st["delta_b"])))

        # Age×Class Group-Conditional Mondrian Conformal Prediction Set (90% nominal)
        q0 = float(self.config["age_class_gc_mcp_q0"].get(ab, 0.25))
        q1 = float(self.config["age_class_gc_mcp_q1"].get(ab, 0.90))
        in_0 = probs["any_ckd"] <= q0
        in_1 = (1.0 - probs["any_ckd"]) <= q1
        pred_set = ([0] if in_0 else []) + ([1] if in_1 else [])

        if in_0 and not in_1:
            triage = "SKIP_LAB"
            recommendation = "Low risk (rule-out). Routine preventive follow-up; defer immediate kidney labs."
        elif in_1 and not in_0:
            triage = "PRIORITY_REFER"
            recommendation = "High risk (confident positive). Order confirmatory serum creatinine/eGFR + urine ACR promptly."
        else:
            triage = "REFER_LAB"
            recommendation = "Indeterminate risk. Refer for confirmatory serum creatinine/eGFR + urine ACR."

        # Phenotype first-test routing suggestion
        bp = self.config["base_prevalences"]
        rr_egfr = probs["stage35_egfr"] / max(1e-6, bp["stage35_egfr"])
        rr_uacr = probs["albuminuria_uacr"] / max(1e-6, bp["albuminuria_uacr"])
        primary_pathway = "Serum Creatinine / eGFR" if rr_egfr >= rr_uacr else "Urine ACR (Albuminuria)"

        # Local exact TreeSHAP attribution (log-odds contribution)
        pipe_any = self.models["any_ckd"]
        X_imp = pipe_any.named_steps["imp"].transform(df_one)
        X_scl = pipe_any.named_steps["scl"].transform(X_imp)
        if self._explainer is None:
            self._explainer = shap.TreeExplainer(pipe_any.named_steps["clf"])
        sv = self._explainer.shap_values(X_scl)
        if isinstance(sv, list):
            sv_arr = np.asarray(sv[1])[0]
        elif sv.ndim == 3:
            sv_arr = np.asarray(sv)[0, :, 1]
        else:
            sv_arr = np.asarray(sv)[0]
        shap_dict = {f: round(float(sv_arr[i]), 4) for i, f in enumerate(self.config["features"])}

        return {
            "patient_label": patient.get("label", "Patient"),
            "age_band": ab,
            "race_ethnicity": race,
            "risk_any_ckd_global_platt": round(probs["any_ckd"], 4),
            "risk_any_ckd_multicalibrated": round(p_any_mc, 4),
            "risk_stage35_egfr": round(probs["stage35_egfr"], 4),
            "risk_albuminuria_uacr": round(probs["albuminuria_uacr"], 4),
            "risk_kdigo_high_risk": round(probs["kdigo_high_risk"], 4),
            "conformal_set_90": pred_set,
            "conformal_thresholds": {"q0": round(q0, 4), "q1": round(q1, 4)},
            "triage_decision": triage,
            "primary_confirmatory_test": primary_pathway,
            "recommendation": recommendation,
            "local_shap_log_odds": shap_dict,
        }


DEMO_VIGNETTES = [
    {
        "label": "Case 1: Young Healthy Adult (28F)",
        "age": 28, "sex_female": 1, "bmi": 22.1, "sbp": 110, "dbp": 70,
        "hba1c": 5.1, "total_chol_mmol": 4.4, "diabetes_hx": 0, "hypertension_hx": 0, "smoking_hx": 0,
        "race_ethnicity": "Non-Hispanic White",
    },
    {
        "label": "Case 2: Middle-Aged Uncontrolled DM/HTN (54M, NH Black)",
        "age": 54, "sex_female": 0, "bmi": 33.4, "sbp": 156, "dbp": 94,
        "hba1c": 9.1, "total_chol_mmol": 5.9, "diabetes_hx": 1, "hypertension_hx": 1, "smoking_hx": 1,
        "race_ethnicity": "Non-Hispanic Black",
    },
    {
        "label": "Case 3: Borderline Pre-Diabetic (52F, Mex. Amer.)",
        "age": 52, "sex_female": 1, "bmi": 28.5, "sbp": 134, "dbp": 84,
        "hba1c": 6.0, "total_chol_mmol": 5.2, "diabetes_hx": 0, "hypertension_hx": 1, "smoking_hx": 0,
        "race_ethnicity": "Mexican American",
    },
    {
        "label": "Case 4: Elderly Hypertensive Smoker (74M, NH White)",
        "age": 74, "sex_female": 0, "bmi": 27.2, "sbp": 148, "dbp": 76,
        "hba1c": 6.3, "total_chol_mmol": 4.9, "diabetes_hx": 0, "hypertension_hx": 1, "smoking_hx": 1,
        "race_ethnicity": "Non-Hispanic White",
    },
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit-and-demo", action="store_true")
    args = parser.parse_args()

    if args.fit_and_demo:
        print("=== Fitting Deployable CKD Triage Engine (NHANES 2013-2018) ===", flush=True)
        eng = CKDTriageEngine().fit_from_processed_data()
        cfg_p, mod_p = eng.save(RESULTS_DIR)
        print(f"Saved config -> {cfg_p} ({cfg_p.stat().st_size/1024:.1f} KB)", flush=True)
        print(f"Saved models -> {mod_p} ({mod_p.stat().st_size/1024:.1f} KB)", flush=True)

        # Reload from disk to verify end-to-end portability
        eng_rt = CKDTriageEngine.load(RESULTS_DIR)
        outputs = [eng_rt.predict_patient(v) for v in DEMO_VIGNETTES]
        for o in outputs:
            print(
                f"  {o['patient_label']:52s} | Any={o['risk_any_ckd_global_platt']:.3f} "
                f"(MC={o['risk_any_ckd_multicalibrated']:.3f}) | Set={o['conformal_set_90']} "
                f"| {o['triage_decision']:14s} | FirstTest={o['primary_confirmatory_test']}",
                flush=True,
            )
        out_p = RESULTS_DIR / "triage_engine_demo_cases.json"
        out_p.write_text(json.dumps(outputs, indent=2), encoding="utf-8")
        print(f"Saved demo cases -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
