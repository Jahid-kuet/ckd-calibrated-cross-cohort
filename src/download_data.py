"""Download and verify legal open-access public CKD clinical & mortality cohorts.

Cohorts:
  1. US CDC NHANES 2013-2014 (*_H.xpt) — Multi-cycle development cohort
  2. US CDC NHANES 2015-2016 (*_I.xpt) — Multi-cycle development cohort
  3. US CDC NHANES 2017-2018 (*_J.xpt) — Development cohort
  4. US CDC NHANES 2021-2023 (*_L.xpt) — Temporal external validation cohort
  5. UAE Tawam Hospital longitudinal cohort (PLOS One 2018 / Figshare 6711155, n=491)
  6. UCI-857 Enam Medical College, Bangladesh (source dataset audit for Mumu et al. 2026)
  7. US CDC/NCHS Public-Use Linked Mortality Files (2013-2018, 2019 NDI cutoff)
  8. Basrah, Southern Iraq T2DM-CKD Cohort (Alidrisi 2025, Figshare 28642319, n=1,779)

Writes exact SHA-256 checksums, byte sizes, HTTP status, and row/column counts
to results/data_manifest.json for independent auditability.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "*/*",
}

NHANES_2013_BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2013/DataFiles/"
NHANES_2013_FILES = [
    "DEMO_H.xpt",
    "BIOPRO_H.xpt",
    "ALB_CR_H.xpt",
    "CBC_H.xpt",
    "GHB_H.xpt",
    "BPX_H.xpt",
    "BPQ_H.xpt",
    "DIQ_H.xpt",
    "BMX_H.xpt",
    "TCHOL_H.xpt",
    "SMQ_H.xpt",
    "KIQ_U_H.xpt",
    "MCQ_H.xpt",
]

NHANES_2015_BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2015/DataFiles/"
NHANES_2015_FILES = [
    "DEMO_I.xpt",
    "BIOPRO_I.xpt",
    "ALB_CR_I.xpt",
    "CBC_I.xpt",
    "GHB_I.xpt",
    "BPX_I.xpt",
    "BPQ_I.xpt",
    "DIQ_I.xpt",
    "BMX_I.xpt",
    "TCHOL_I.xpt",
    "SMQ_I.xpt",
    "KIQ_U_I.xpt",
    "MCQ_I.xpt",
]

NHANES_2017_BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/"
NHANES_2017_FILES = [
    "DEMO_J.xpt",
    "BIOPRO_J.xpt",
    "ALB_CR_J.xpt",
    "CBC_J.xpt",
    "GHB_J.xpt",
    "GLU_J.xpt",
    "BPX_J.xpt",
    "BPQ_J.xpt",
    "DIQ_J.xpt",
    "BMX_J.xpt",
    "TCHOL_J.xpt",
    "TRIGLY_J.xpt",
    "SMQ_J.xpt",
    "KIQ_U_J.xpt",
    "MCQ_J.xpt",
]

NHANES_2021_BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/"
NHANES_2021_FILES = [
    ("DEMO_L.xpt", []),
    ("BIOPRO_L.xpt", []),
    ("ALB_CR_L.xpt", []),
    ("CBC_L.xpt", []),
    ("GHB_L.xpt", []),
    ("GLU_L.xpt", []),
    ("BPXO_L.xpt", ["BPX_L.xpt"]),
    ("BPQ_L.xpt", []),
    ("DIQ_L.xpt", []),
    ("BMX_L.xpt", []),
    ("TCHOL_L.xpt", []),
    ("TRIGLY_L.xpt", []),
    ("SMQ_L.xpt", []),
    ("KIQ_U_L.xpt", []),
    ("MCQ_L.xpt", []),
]

TAWAM_URLS = [
    (
        "https://journals.plos.org/plosone/article/file?"
        "type=supplementary&id=info:doi/10.1371/journal.pone.0199920.s002"
    ),
    "https://ndownloader.figshare.com/files/12242270",
]

UCI857_URL = (
    "https://archive.ics.uci.edu/static/public/857/"
    "risk+factor+prediction+of+chronic+kidney+disease.zip"
)

NCHS_MORT_BASE = "https://ftp.cdc.gov/pub/health_statistics/nchs/datalinkage/linked_mortality/"
NCHS_MORT_FILES = [
    "NHANES_2013_2014_MORT_2019_PUBLIC.dat",
    "NHANES_2015_2016_MORT_2019_PUBLIC.dat",
    "NHANES_2017_2018_MORT_2019_PUBLIC.dat",
]

IRAQ_BASRAH_URL = "https://ndownloader.figshare.com/files/53153282"
IRAQ_BASRAH_DOI = "10.6084/m9.figshare.28642319.v1"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_with_retry(url: str, timeout: int = 40, retries: int = 3) -> requests.Response:
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, headers=HEADERS, timeout=timeout, allow_redirects=True)
            if r.status_code == 200:
                return r
            last_err = RuntimeError(f"HTTP {r.status_code} (len={len(r.content)}) for {url}")
            if r.status_code in (403, 404):
                break
        except Exception as exc:
            last_err = exc
        time.sleep(2 * attempt)
    raise RuntimeError(str(last_err))


def download_nhanes_file(base_url: str, filename: str, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / filename
    url = base_url + filename
    if dest.exists() and dest.stat().st_size > 1000:
        raw = dest.read_bytes()
        if raw.startswith(b"HEADER RECORD"):
            df = pd.read_sas(io.BytesIO(raw), format="xport")
            return {
                "file": filename,
                "url": url,
                "status": "CACHED_OK",
                "bytes": len(raw),
                "sha256": sha256_bytes(raw),
                "rows": int(df.shape[0]),
                "cols": int(df.shape[1]),
                "columns": list(df.columns),
            }
    r = fetch_with_retry(url)
    raw = r.content
    if not raw.startswith(b"HEADER RECORD"):
        raise ValueError(f"{filename} is not a valid SAS XPORT file (header={raw[:32]!r})")
    df = pd.read_sas(io.BytesIO(raw), format="xport")
    dest.write_bytes(raw)
    return {
        "file": filename,
        "url": url,
        "status": "OK",
        "bytes": len(raw),
        "sha256": sha256_bytes(raw),
        "rows": int(df.shape[0]),
        "cols": int(df.shape[1]),
        "columns": list(df.columns),
    }


def download_tawam(out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / "tawam_pone_0199920_s002.xlsx"
    if dest.exists() and dest.stat().st_size > 5000:
        raw = dest.read_bytes()
        if raw.startswith(b"PK\x03\x04"):
            df = pd.read_excel(dest, engine="openpyxl")
            return {
                "file": dest.name,
                "url": "cached",
                "status": "CACHED_OK",
                "bytes": len(raw),
                "sha256": sha256_bytes(raw),
                "rows": int(df.shape[0]),
                "cols": int(df.shape[1]),
                "columns": [str(c) for c in df.columns],
            }
    errors = []
    for url in TAWAM_URLS:
        try:
            r = fetch_with_retry(url, timeout=45, retries=3)
            raw = r.content
            if not raw.startswith(b"PK\x03\x04"):
                errors.append(f"{url}: invalid xlsx header={raw[:24]!r}")
                continue
            dest.write_bytes(raw)
            df = pd.read_excel(dest, engine="openpyxl")
            return {
                "file": dest.name,
                "url": url,
                "status": "OK",
                "bytes": len(raw),
                "sha256": sha256_bytes(raw),
                "rows": int(df.shape[0]),
                "cols": int(df.shape[1]),
                "columns": [str(c) for c in df.columns],
            }
        except Exception as exc:
            errors.append(f"{url}: {exc}")
    return {"file": dest.name, "status": "FAIL", "errors": errors}


def download_uci857(out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / "uci857_ckd.zip"
    csv_path = out_dir / "ckd-dataset-v2.csv"
    if not (csv_path.exists() and csv_path.stat().st_size > 1000):
        r = fetch_with_retry(UCI857_URL, timeout=40, retries=3)
        raw = r.content
        if not raw.startswith(b"PK\x03\x04"):
            raise ValueError(f"UCI-857 is not a valid zip (header={raw[:24]!r})")
        zip_path.write_bytes(raw)
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            names = zf.namelist()
            csv_name = next(n for n in names if n.lower().endswith(".csv"))
            csv_bytes = zf.read(csv_name)
            csv_path.write_bytes(csv_bytes)
    df = pd.read_csv(csv_path)
    return {
        "file": csv_path.name,
        "url": UCI857_URL,
        "status": "OK",
        "bytes": int(csv_path.stat().st_size),
        "sha256": sha256_file(csv_path),
        "rows_raw": int(df.shape[0]),
        "cols": int(df.shape[1]),
        "columns": list(df.columns),
    }


def download_nchs_mortality_file(filename: str, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / filename
    url = NCHS_MORT_BASE + filename
    if dest.exists() and dest.stat().st_size > 10_000:
        raw = dest.read_bytes()
        lines = raw.decode("ascii", errors="ignore").splitlines()
        return {
            "file": filename,
            "url": url,
            "status": "CACHED_OK",
            "bytes": len(raw),
            "sha256": sha256_bytes(raw),
            "rows": int(len(lines)),
        }
    r = fetch_with_retry(url, timeout=45, retries=3)
    raw = r.content
    lines = raw.decode("ascii", errors="ignore").splitlines()
    if len(lines) < 1000:
        raise ValueError(f"{filename} unexpectedly short ({len(lines)} lines)")
    dest.write_bytes(raw)
    return {
        "file": filename,
        "url": url,
        "status": "OK",
        "bytes": len(raw),
        "sha256": sha256_bytes(raw),
        "rows": int(len(lines)),
    }


def download_iraq_basrah(out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / "iraq_basrah_t2dm_ckd.xlsx"
    if dest.exists() and dest.stat().st_size > 50_000:
        raw = dest.read_bytes()
        if raw.startswith(b"PK\x03\x04"):
            df = pd.read_excel(dest, engine="openpyxl")
            return {
                "file": dest.name,
                "url": IRAQ_BASRAH_URL,
                "doi": IRAQ_BASRAH_DOI,
                "license_note": "Figshare public record (is_public=True) with unspecified license metadata; raw file gitignored and never redistributed.",
                "status": "CACHED_OK",
                "bytes": len(raw),
                "sha256": sha256_bytes(raw),
                "rows": int(df.shape[0]),
                "cols": int(df.shape[1]),
                "columns": [str(c) for c in df.columns],
            }
    last_err: Exception | None = None
    raw: bytes | None = None
    for hdrs in (None, HEADERS):
        for attempt in range(1, 3):
            try:
                r = requests.get(IRAQ_BASRAH_URL, headers=hdrs, timeout=60, allow_redirects=True)
                if r.status_code == 200 and r.content.startswith(b"PK\x03\x04"):
                    raw = r.content
                    break
                last_err = RuntimeError(f"HTTP {r.status_code} (len={len(r.content)}) for {IRAQ_BASRAH_URL}")
            except Exception as exc:
                last_err = exc
            time.sleep(1.5 * attempt)
        if raw is not None:
            break
    if raw is None:
        raise RuntimeError(str(last_err))
    dest.write_bytes(raw)
    df = pd.read_excel(dest, engine="openpyxl")
    if df.shape[0] != 1779:
        raise ValueError(f"Unexpected Basrah Iraq row count: {df.shape[0]} (expected 1779)")
    return {
        "file": dest.name,
        "url": IRAQ_BASRAH_URL,
        "doi": IRAQ_BASRAH_DOI,
        "license_note": "Figshare public record (is_public=True) with unspecified license metadata; raw file gitignored and never redistributed.",
        "status": "OK",
        "bytes": len(raw),
        "sha256": sha256_bytes(raw),
        "rows": int(df.shape[0]),
        "cols": int(df.shape[1]),
        "columns": [str(c) for c in df.columns],
    }


def main() -> None:
    manifest: dict = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cohorts": {},
    }

    # 0a. NHANES 2013-2014
    print("=== Downloading NHANES 2013-2014 (*_H.xpt) ===", flush=True)
    ch = []
    for fn in NHANES_2013_FILES:
        try:
            entry = download_nhanes_file(NHANES_2013_BASE, fn, RAW_DIR / "nhanes_2013_2014")
            print(f"  [{entry['status']}] {fn:14s} | {entry['rows']:5d} x {entry['cols']:2d} | {entry['bytes']//1024:4d} KB", flush=True)
        except Exception as exc:
            entry = {"file": fn, "url": NHANES_2013_BASE + fn, "status": "FAIL", "error": str(exc)}
            print(f"  [FAIL] {fn}: {exc}", flush=True)
        ch.append(entry)
    manifest["cohorts"]["nhanes_2013_2014"] = ch

    # 0b. NHANES 2015-2016
    print("=== Downloading NHANES 2015-2016 (*_I.xpt) ===", flush=True)
    ci = []
    for fn in NHANES_2015_FILES:
        try:
            entry = download_nhanes_file(NHANES_2015_BASE, fn, RAW_DIR / "nhanes_2015_2016")
            print(f"  [{entry['status']}] {fn:14s} | {entry['rows']:5d} x {entry['cols']:2d} | {entry['bytes']//1024:4d} KB", flush=True)
        except Exception as exc:
            entry = {"file": fn, "url": NHANES_2015_BASE + fn, "status": "FAIL", "error": str(exc)}
            print(f"  [FAIL] {fn}: {exc}", flush=True)
        ci.append(entry)
    manifest["cohorts"]["nhanes_2015_2016"] = ci

    # 1. NHANES 2017-2018
    print("=== Downloading NHANES 2017-2018 (*_J.xpt) ===", flush=True)
    c1 = []
    for fn in NHANES_2017_FILES:
        try:
            entry = download_nhanes_file(NHANES_2017_BASE, fn, RAW_DIR / "nhanes_2017_2018")
            print(f"  [{entry['status']}] {fn:14s} | {entry['rows']:5d} x {entry['cols']:2d} | {entry['bytes']//1024:4d} KB", flush=True)
        except Exception as exc:
            entry = {"file": fn, "url": NHANES_2017_BASE + fn, "status": "FAIL", "error": str(exc)}
            print(f"  [FAIL] {fn}: {exc}", flush=True)
        c1.append(entry)
    manifest["cohorts"]["nhanes_2017_2018"] = c1

    # 2. NHANES 2021-2023
    print("=== Downloading NHANES 2021-2023 (*_L.xpt) ===", flush=True)
    c2 = []
    for primary, fallbacks in NHANES_2021_FILES:
        entry = None
        for candidate in [primary] + fallbacks:
            try:
                entry = download_nhanes_file(NHANES_2021_BASE, candidate, RAW_DIR / "nhanes_2021_2023")
                print(f"  [{entry['status']}] {candidate:14s} | {entry['rows']:5d} x {entry['cols']:2d} | {entry['bytes']//1024:4d} KB", flush=True)
                break
            except Exception as exc:
                entry = {"file": candidate, "url": NHANES_2021_BASE + candidate, "status": "FAIL", "error": str(exc)}
                print(f"  [WARN] {candidate}: {exc}", flush=True)
        c2.append(entry)
    manifest["cohorts"]["nhanes_2021_2023"] = c2

    # 3. UAE Tawam Hospital
    print("=== Downloading UAE Tawam Hospital (n=491) ===", flush=True)
    t_entry = download_tawam(RAW_DIR / "tawam_uae")
    print(f"  [{t_entry['status']}] {t_entry.get('file')} | {t_entry.get('rows')} x {t_entry.get('cols')}", flush=True)
    manifest["cohorts"]["tawam_uae"] = t_entry

    # 4. UCI-857 Enam Medical College
    print("=== Downloading UCI-857 Enam Medical College ===", flush=True)
    try:
        u_entry = download_uci857(RAW_DIR / "uci857_enam")
        print(f"  [{u_entry['status']}] {u_entry['file']} | {u_entry['rows_raw']} raw rows x {u_entry['cols']}", flush=True)
    except Exception as exc:
        u_entry = {"file": "ckd-dataset-v2.csv", "status": "FAIL", "error": str(exc)}
        print(f"  [FAIL] UCI-857: {exc}", flush=True)
    manifest["cohorts"]["uci857_enam"] = u_entry

    # 5. CDC/NCHS Public-Use Linked Mortality Files (2013-2018 -> 2019 NDI cutoff)
    print("=== Downloading CDC/NCHS Linked Mortality Files (2013-2018) ===", flush=True)
    cm = []
    for fn in NCHS_MORT_FILES:
        try:
            entry = download_nchs_mortality_file(fn, RAW_DIR / "nhanes_linked_mortality")
            print(f"  [{entry['status']}] {fn:40s} | {entry['rows']:5d} lines | {entry['bytes']//1024:4d} KB", flush=True)
        except Exception as exc:
            entry = {"file": fn, "url": NCHS_MORT_BASE + fn, "status": "FAIL", "error": str(exc)}
            print(f"  [FAIL] {fn}: {exc}", flush=True)
        cm.append(entry)
    manifest["cohorts"]["nhanes_linked_mortality"] = cm

    # 6. Basrah, Southern Iraq T2DM-CKD Cohort (Alidrisi 2025, Figshare 28642319)
    print("=== Downloading Basrah, Iraq T2DM-CKD Cohort (n=1,779) ===", flush=True)
    try:
        iq_entry = download_iraq_basrah(RAW_DIR / "iraq_basrah_t2dm")
        print(f"  [{iq_entry['status']}] {iq_entry['file']} | {iq_entry['rows']} x {iq_entry['cols']} | {iq_entry['bytes']//1024} KB", flush=True)
    except Exception as exc:
        iq_entry = {"file": "iraq_basrah_t2dm_ckd.xlsx", "status": "FAIL", "error": str(exc)}
        print(f"  [FAIL] Basrah Iraq: {exc}", flush=True)
    manifest["cohorts"]["iraq_basrah_t2dm"] = iq_entry

    out_path = RESULTS_DIR / "data_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nSaved manifest -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
