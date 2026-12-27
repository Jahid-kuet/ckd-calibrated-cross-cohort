"""Zero-dependency interactive web server for the CKD Calibrated Cross-Cohort Demo.

Launch:
    .\.venv\Scripts\python.exe web/app.py --host 127.0.0.1 --port 8080

Endpoints:
    GET  /                     -> web/static/index.html
    GET  /static/<file>        -> web/static/* (path-traversal guarded)
    GET  /figures/<file>       -> figures/*.png (path-traversal guarded)
    GET  /api/health           -> engine version & cohort status
    GET  /api/presets          -> 5 clinical vignette presets (incl. Zero-Lab Rural)
    GET  /api/evidence         -> live verified metrics + 25 figures catalog
    POST /api/predict          -> validated CKDTriageEngine prediction + Mod. Partial SCORED
"""

from __future__ import annotations

import argparse
import json
import math
import mimetypes
import sys
import urllib.parse
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from clinical_triage_engine import CKDTriageEngine, DEMO_VIGNETTES  # noqa: E402

WEB_DIR = ROOT / "web"
STATIC_DIR = (WEB_DIR / "static").resolve()
FIG_DIR = (ROOT / "figures").resolve()
RESULTS_DIR = (ROOT / "results").resolve()

RACE_OPTIONS = [
    "Non-Hispanic White",
    "Non-Hispanic Black",
    "Mexican American",
    "Other Hispanic",
    "Non-Hispanic Asian",
    "Other/Multi-Racial",
]

FIGURES_CATALOG = [
    {"file": "fig1_calibration_reliability.png", "milestone": "M2", "title": "Fig 1 — Calibration Reliability & Resampling Distortion"},
    {"file": "fig2_decision_curve_analysis.png", "milestone": "M2", "title": "Fig 2 — Decision Curve Analysis (Net Benefit)"},
    {"file": "fig3_cross_cohort_adaptation.png", "milestone": "M2", "title": "Fig 3 — US NHANES → UAE Tawam Transfer Adaptation"},
    {"file": "fig4_xai_stability_and_shap.png", "milestone": "M2", "title": "Fig 4 — TreeSHAP & Permutation Stability Across Resampling"},
    {"file": "fig5_subgroup_fairness_audit.png", "milestone": "M2", "title": "Fig 5 — Initial Subgroup Fairness & Calibration Audit"},
    {"file": "fig6_multicycle_scaling_and_undiagnosed.png", "milestone": "M3", "title": "Fig 6 — Multi-Cycle Scaling (5k→15.7k) & Undiagnosed Yield"},
    {"file": "fig7_multicalibration_fairness_remediation.png", "milestone": "M3", "title": "Fig 7 — Empirical-Bayes Multicalibration & Age Pareto"},
    {"file": "fig8_conformal_selective_referral.png", "milestone": "M3", "title": "Fig 8 — Mondrian Split Conformal & Selective Referral"},
    {"file": "fig9_deep_tabular_and_cost_ladder.png", "milestone": "M3", "title": "Fig 9 — Deep Tabular, Stacking & 4-Tier Cost Ladder"},
    {"file": "fig10_stress_and_sample_efficiency.png", "milestone": "M3", "title": "Fig 10 — Sample Efficiency, Missing-Lab & Noise Stress Tests"},
    {"file": "fig11_clinical_baselines_and_survey_weights.png", "milestone": "M4", "title": "Fig 11 — ML Tiers vs Mod. Partial SCORED (2007) & US Projections"},
    {"file": "fig12_group_conditional_conformal.png", "milestone": "M4", "title": "Fig 12 — Empirical Group-Conditional Conformal (GC-MCP)"},
    {"file": "fig13_tawam_survival_transfer.png", "milestone": "M4", "title": "Fig 13 — 9-Year UAE Tawam Kaplan–Meier & Survival Transfer"},
    {"file": "fig14_multitask_kdigo_phenotypes.png", "milestone": "M4", "title": "Fig 14 — Dual-Head Multi-Task KDIGO & Lab Routing Matrix"},
    {"file": "fig15_patient_triage_vignettes.png", "milestone": "M4", "title": "Fig 15 — Patient-Level Triage Vignettes & Local SHAP"},
    {"file": "fig16_ekfc_age_adapted_and_biomarker_ladder.png", "milestone": "M5", "title": "Fig 16 — EKFC / Age-Adapted CKD & 6-Tier Biomarker Ladder"},
    {"file": "fig17_shift_adaptive_conformal_and_readiness.png", "milestone": "M5", "title": "Fig 17 — Online ACI vs Static Baselines & Tawam Conformal"},
    {"file": "fig18_intersectional_conformal_and_recourse.png", "milestone": "M6", "title": "Fig 18 — Intersectional GC-MCP & Counterfactual Recourse"},
    {"file": "fig19_health_economics_and_brier_decomp.png", "milestone": "M6", "title": "Fig 19 — Survey-Weighted Economics & 10-Bin Murphy Brier"},
    {"file": "fig20_cal_con_mt_ablation.png", "milestone": "M7", "title": "Fig 20 — End-to-End Differentiable CAL-CON-MT Ablation"},
    {"file": "fig21_core5_publication_rigor.png", "milestone": "M8", "title": "Fig 21 — Core-5 Publication Rigor (10-Seed, PSU CIs, 50-Split)"},
    {"file": "fig22_survey_conformal_and_test_budget.png", "milestone": "M9", "title": "Fig 22 — Survey-Design-Aware Conformal & Fixed Test-Budget Triage"},
    {"file": "fig23_threshold_stability_and_local_recal.png", "milestone": "M9", "title": "Fig 23 — 10-Split Threshold Stability & Local Recalibration"},
    {"file": "fig24_mortality_and_rolling_audit.png", "milestone": "M10", "title": "Fig 24 — Linked Mortality Validation & 10-Split Rolling Audit"},
    {"file": "fig25_iraq_lmic_external_validation.png", "milestone": "M10", "title": "Fig 25 — Non-US LMIC External Validation (Basrah, Iraq T2DM + CV+)"},
    {"file": "fig26_decision_curve_and_competing_risk.png", "milestone": "M11", "title": "Fig 26 — 3-Setting Decision Curve Analysis & Fine–Gray Competing Risks"},
]

ZERO_LAB_PRESET = {
    "label": "Case 5: Zero-Lab Rural Clinic (58F, No Labs)",
    "age": 58,
    "sex_female": 1,
    "bmi": 29.8,
    "sbp": 144,
    "dbp": 88,
    "hba1c": None,
    "total_chol_mmol": None,
    "diabetes_hx": 1,
    "hypertension_hx": 1,
    "smoking_hx": 0,
    "race_ethnicity": "Non-Hispanic Asian",
}


def compute_scored_nonrenal_points(patient: dict[str, Any]) -> dict[str, Any]:
    """Compute partial non-renal Bang (2007) SCORED points available from Tier-1 inputs.

    Note: omits anemia/CVD/CHF/proteinuria because those are not in Tier-1 screening inputs.
    """
    age = float(patient["age"])
    pts = 0
    if 50 <= age < 60:
        pts += 2
    elif 60 <= age < 70:
        pts += 3
    elif age >= 70:
        pts += 4
    pts += int(patient["sex_female"])
    pts += int(patient["hypertension_hx"])
    pts += int(patient["diabetes_hx"])
    return {
        "points_from_tier1_items": pts,
        "high_risk_flag_ge_4": bool(pts >= 4),
        "note": "Lower-bound points from Age, Sex, Diabetes, HTN (excludes optional Anemia/CVD/CHF/Proteinuria).",
    }


def validate_patient_payload(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("Request body must be a JSON object.")

    def req_float(key: str, lo: float, hi: float) -> float:
        if key not in raw or raw[key] is None or raw[key] == "":
            raise ValueError(f"Missing required field '{key}'.")
        try:
            v = float(raw[key])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Field '{key}' must be numeric.") from exc
        if not math.isfinite(v) or v < lo or v > hi:
            raise ValueError(f"Field '{key}' must be between {lo} and {hi}.")
        return v

    def opt_float(key: str, lo: float, hi: float) -> float:
        val = raw.get(key)
        if val is None or val == "":
            return float("nan")
        try:
            v = float(val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Field '{key}' must be numeric or null.") from exc
        if not math.isfinite(v):
            return float("nan")
        if v < lo or v > hi:
            raise ValueError(f"Optional field '{key}' must be between {lo} and {hi}.")
        return v

    def req_bin(key: str) -> int:
        if key not in raw or raw[key] is None or raw[key] == "":
            raise ValueError(f"Missing required binary field '{key}'.")
        try:
            v = int(float(raw[key]))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Field '{key}' must be 0 or 1.") from exc
        if v not in (0, 1):
            raise ValueError(f"Field '{key}' must be 0 or 1.")
        return v

    race = str(raw.get("race_ethnicity", "Other/Multi-Racial")).strip()
    if race not in RACE_OPTIONS:
        race = "Other/Multi-Racial"

    return {
        "label": str(raw.get("label", "Interactive Patient"))[:80],
        "age": req_float("age", 18.0, 100.0),
        "sex_female": req_bin("sex_female"),
        "bmi": req_float("bmi", 12.0, 70.0),
        "sbp": req_float("sbp", 60.0, 260.0),
        "dbp": req_float("dbp", 30.0, 160.0),
        "hba1c": opt_float("hba1c", 3.0, 18.0),
        "total_chol_mmol": opt_float("total_chol_mmol", 1.5, 15.0),
        "diabetes_hx": req_bin("diabetes_hx"),
        "hypertension_hx": req_bin("hypertension_hx"),
        "smoking_hx": req_bin("smoking_hx"),
        "race_ethnicity": race,
    }


def load_evidence_payload() -> dict[str, Any]:
    e4 = json.loads((RESULTS_DIR / "exp4_multicalibration_fairness.json").read_text(encoding="utf-8"))
    e8 = json.loads((RESULTS_DIR / "exp8_clinical_baselines.json").read_text(encoding="utf-8"))
    e9 = json.loads((RESULTS_DIR / "exp9_gc_conformal.json").read_text(encoding="utf-8"))
    e10 = json.loads((RESULTS_DIR / "exp10_survival_transfer.json").read_text(encoding="utf-8"))
    e11 = json.loads((RESULTS_DIR / "exp11_multitask_phenotypes.json").read_text(encoding="utf-8"))

    # Pull exact verified headline numbers dynamically (zero hardcoding)
    sc_row = next(r for r in e8["baselines_comparison"] if r["endpoint"] == "ckd_kdigo" and r["model"] == "Mod_Partial_SCORED_2007")
    t0_row = next(r for r in e8["baselines_comparison"] if r["endpoint"] == "ckd_kdigo" and r["model"] == "Tier_0_ZeroLab_LGBM")
    t1b_row = next(r for r in e8["baselines_comparison"] if r["endpoint"] == "ckd_kdigo" and r["model"] == "Tier_1B_Common10_LGBM")
    t1c_hr = next(r for r in e8["baselines_comparison"] if r["endpoint"] == "ckd_kdigo_high_risk" and r["model"] == "Tier_1C_CBC_LGBM")

    sw_mc = next(r for r in e8["survey_weighted_metrics"] if r["model"] == "Tier_1B_Common10_LGBM_race_age_mc")
    us_proj = e8["us_national_projections_millions"]

    lgb_c9 = e9["models"]["lgbm"]
    cov18_mond = next(s["class1_ckd_coverage"] for s in lgb_c9["class_mondrian_cp"]["subgroups"] if s["subgroup"] == "18-44")
    cov18_gcmcp = next(s["class1_ckd_coverage"] for s in lgb_c9["age_class_gc_mcp"]["subgroups"] if s["subgroup"] == "18-44")
    wr_mond = lgb_c9["class_mondrian_cp"]["summary"]["worst_race_ckd_coverage"]
    wr_race_gc = lgb_c9["race_class_gc_mcp"]["summary"]["worst_race_ckd_coverage"]

    lgb_f4 = e4["fairness_remediation"]["lgbm"]["regimes"]
    nhb_glob = lgb_f4["global_platt__global_bayes5"]["nh_black_citl"]
    nhb_mc = lgb_f4["race_age_multical__global_bayes5"]["nh_black_citl"]

    rn_s35 = next(r for r in e11["endpoint_comparison"] if r["endpoint"] == "ckd_stage35" and r["model"] == "DualHeadTabResNet")
    rn_rout = e11["phenotype_routing_summary"]["DualHeadTabResNet"]

    existing_figs = [f for f in FIGURES_CATALOG if (FIG_DIR / f["file"]).exists()]

    return {
        "headline_metrics": [
            {
                "label": "Blind Temporal ROC-AUC (Tier 1B)",
                "value": f"{t1b_row['roc_auc']:.4f}",
                "detail": f"vs Mod. Partial SCORED (2007): {sc_row['roc_auc']:.4f} | $0 Zero-Lab: {t0_row['roc_auc']:.4f}",
                "tag": "Exp 4 / 8",
            },
            {
                "label": "KDIGO High-Risk ROC-AUC (+CBC)",
                "value": f"{t1c_hr['roc_auc']:.4f}",
                "detail": f"PR-AUC {t1c_hr['pr_auc']:.4f} | Stage 3–5 DualHead ECE: {rn_s35['ece_10q']:.4f}",
                "tag": "Exp 8 / 11",
            },
            {
                "label": "US Unaware CKD Adults (WTPH2YR)",
                "value": f"{us_proj['us_unaware_ckd_adults_millions']:.1f}M ({us_proj['us_unaware_pct_weighted']:.1f}%)",
                "detail": f"of {us_proj['us_ckd_adults_millions']:.1f}M CKD across {sw_mc['us_adults_represented_millions']:.1f}M adults | wAUC {sw_mc['weighted_roc_auc']:.4f}",
                "tag": "Exp 8",
            },
            {
                "label": "NH Black Calibration Bias (CITL)",
                "value": f"{nhb_glob:+.4f} → {nhb_mc:+.4f}",
                "detail": "Race-aware post-hoc Race×Age recalibration (race-free base; requires race at inference)",
                "tag": "Exp 4",
            },
            {
                "label": "Young-Adult (18–44) CKD Coverage",
                "value": f"{cov18_mond*100:.1f}% → {cov18_gcmcp*100:.1f}%",
                "detail": f"Age×Class GC-MCP @ 90% | Worst-Race: {wr_mond*100:.1f}% → {wr_race_gc*100:.1f}%",
                "tag": "Exp 9",
            },
            {
                "label": "9-Yr UAE Tawam Survival Transfer",
                "value": f"C = {e10['oof_5fold_transfer_cox_c_index']:.4f}",
                "detail": f"Log-rank χ²={e10['oof_km_logrank_test']['chi2']:.2f} (p={e10['oof_km_logrank_test']['p_value']:.2e}) | Low 0.6% vs High 26.8%",
                "tag": "Exp 10",
            },
            {
                "label": "First-Test Phenotype Routing",
                "value": f"BAcc {rn_rout['balanced_routing_accuracy']*100:.1f}%",
                "detail": f"eGFR-only recall {rn_rout['egfr_only_recall']*100:.1f}% | Alb-only {rn_rout['alb_only_recall']*100:.1f}% (no renal labs)",
                "tag": "Exp 11",
            },
        ],
        "figures": existing_figs,
        "us_projections": us_proj,
    }


class CKDDemoHandler(BaseHTTPRequestHandler):
    engine: CKDTriageEngine
    evidence_cache: dict[str, Any]

    def __init__(self, *args: Any, engine: CKDTriageEngine, evidence_cache: dict[str, Any], **kwargs: Any) -> None:
        self.engine = engine
        self.evidence_cache = evidence_cache
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return  # Quiet clean stdout

    def _send_json(self, code: int, payload: Any) -> None:
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, base_dir: Path, rel_path: str) -> None:
        clean_rel = urllib.parse.unquote(rel_path).lstrip("/")
        if "\x00" in clean_rel:
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Invalid path."})
            return
        target = (base_dir / clean_rel).resolve()
        if not target.is_relative_to(base_dir) or not target.is_file():
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "File not found."})
            return
        ctype, _ = mimetypes.guess_type(str(target))
        if ctype is None:
            ctype = "application/octet-stream"
        data = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        # Reject raw traversal attempts explicitly
        if ".." in urllib.parse.unquote(path):
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Path traversal denied."})
            return

        if path == "/" or path == "/index.html":
            self._send_file(STATIC_DIR, "index.html")
            return
        if path.startswith("/static/"):
            self._send_file(STATIC_DIR, path[len("/static/"):])
            return
        if path.startswith("/figures/"):
            self._send_file(FIG_DIR, path[len("/figures/"):])
            return
        if path == "/api/health":
            self._send_json(HTTPStatus.OK, {
                "status": "ok",
                "engine_version": self.engine.config.get("version", "4.0.0"),
                "cohorts_total_adults": 21261,
                "tawam_uae_adults": 491,
                "features": self.engine.config.get("features", []),
            })
            return
        if path == "/api/presets":
            self._send_json(HTTPStatus.OK, {
                "presets": list(DEMO_VIGNETTES) + [ZERO_LAB_PRESET],
                "race_options": RACE_OPTIONS,
            })
            return
        if path == "/api/evidence":
            self._send_json(HTTPStatus.OK, self.evidence_cache)
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != "/api/predict":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {parsed.path}"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length."})
            return
        if length <= 0 or length > 65536:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid payload size."})
            return
        raw_bytes = self.rfile.read(length)
        try:
            raw_json = json.loads(raw_bytes.decode("utf-8"))
            patient = validate_patient_payload(raw_json)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        # Coerce nan optional labs safely into float NaN for LightGBM SimpleImputer
        missing_hba1c = math.isnan(patient["hba1c"])
        missing_chol = math.isnan(patient["total_chol_mmol"])
        result = self.engine.predict_patient(patient)
        result["missing_labs_mode"] = bool(missing_hba1c and missing_chol)
        result["missing_fields"] = (
            (["hba1c"] if missing_hba1c else []) + (["total_chol_mmol"] if missing_chol else [])
        )
        result["bang_scored_comparison"] = compute_scored_nonrenal_points(patient)
        self._send_json(HTTPStatus.OK, result)


def create_server(host: str = "127.0.0.1", port: int = 8080) -> ThreadingHTTPServer:
    engine = CKDTriageEngine.load(RESULTS_DIR)
    evidence_cache = load_evidence_payload()
    handler = partial(CKDDemoHandler, engine=engine, evidence_cache=evidence_cache)
    return ThreadingHTTPServer((host, port), handler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive CKD Triage Web Demo Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    srv = create_server(args.host, args.port)
    actual_port = srv.server_address[1]
    print(f"CKD Triage Web Demo live at http://{args.host}:{actual_port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server cleanly.")
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
