"""Automated tests for the interactive CKD Triage Web Demo (web/app.py).

Binds an ephemeral port (port=0) so tests never collide with a running demo server.
Run: pytest tests/test_web_demo.py -v
"""

from __future__ import annotations

import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "web"))
from app import create_server  # noqa: E402


@pytest.fixture(scope="module")
def base_url() -> str:
    server = create_server("127.0.0.1", 0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{port}"
    server.shutdown()
    server.server_close()
    thread.join(timeout=3)


def _get(url: str) -> tuple[int, str, bytes]:
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            return r.status, r.headers.get("Content-Type", ""), r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type", ""), e.read()


def _post_json(url: str, payload: dict) -> tuple[int, dict]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def test_index_and_health(base_url: str) -> None:
    st, ctype, body = _get(f"{base_url}/")
    assert st == 200
    assert "text/html" in ctype
    assert b"Not a Medical Device" in body

    st_h, _, body_h = _get(f"{base_url}/api/health")
    assert st_h == 200
    data = json.loads(body_h.decode("utf-8"))
    assert data["status"] == "ok"
    assert data["cohorts_total_adults"] == 21261


def test_presets_and_evidence(base_url: str) -> None:
    st_p, _, body_p = _get(f"{base_url}/api/presets")
    assert st_p == 200
    presets = json.loads(body_p.decode("utf-8"))["presets"]
    assert len(presets) >= 5

    st_e, _, body_e = _get(f"{base_url}/api/evidence")
    assert st_e == 200
    ev = json.loads(body_e.decode("utf-8"))
    assert len(ev["figures"]) == 21
    assert len(ev["headline_metrics"]) >= 6


def test_predict_full_and_zero_lab_and_validation(base_url: str) -> None:
    full_payload = {
        "label": "Test DM/HTN",
        "age": 54, "sex_female": 0, "bmi": 33.4, "sbp": 156, "dbp": 94,
        "hba1c": 9.1, "total_chol_mmol": 5.9,
        "diabetes_hx": 1, "hypertension_hx": 1, "smoking_hx": 1,
        "race_ethnicity": "Non-Hispanic Black",
    }
    st, data = _post_json(f"{base_url}/api/predict", full_payload)
    assert st == 200
    assert 0.0 <= data["risk_any_ckd_global_platt"] <= 1.0
    assert data["triage_decision"] in {"SKIP_LAB", "REFER_LAB", "PRIORITY_REFER"}
    assert len(data["local_shap_log_odds"]) == 10
    assert data["missing_labs_mode"] is False

    zero_payload = dict(full_payload, hba1c=None, total_chol_mmol=None)
    st_z, data_z = _post_json(f"{base_url}/api/predict", zero_payload)
    assert st_z == 200
    assert data_z["missing_labs_mode"] is True
    assert 0.0 <= data_z["risk_any_ckd_global_platt"] <= 1.0

    bad_payload = dict(full_payload, age=5)
    st_b, _ = _post_json(f"{base_url}/api/predict", bad_payload)
    assert st_b == 400


def test_figures_and_path_traversal_guard(base_url: str) -> None:
    st, ctype, body = _get(f"{base_url}/figures/fig15_patient_triage_vignettes.png")
    assert st == 200
    assert "image/png" in ctype
    assert body.startswith(b"\x89PNG")

    st_t1, _, _ = _get(f"{base_url}/static/../../README.md")
    assert st_t1 in (403, 404)

    st_t2, _, _ = _get(f"{base_url}/figures/..%2F..%2FREADME.md")
    assert st_t2 in (403, 404)
