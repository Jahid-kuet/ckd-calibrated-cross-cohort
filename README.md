# Cross-Dataset, Non-Circular, Calibrated & Cost-Sensitive CKD Screening Research

A fully reproducible, leak-free, zero-private-data research repository addressing verified methodological gaps in recent Chronic Kidney Disease (CKD) machine learning literature:
- **Mumu et al. (2026)**, *PLOS One* (`10.1371/journal.pone.0362320`)
- **Chouit et al. (2026)**, *PLOS One* (`10.1371/journal.pone.0343205`)
- **Moreno-Sánchez (2023)**, *IEEE Access* (`10.1109/access.2023.3264270`)

## Public Cohorts Used (100% Legal Open Access — Zero Private Data)

| Cohort | Role | n | Target Definition | Prevalence |
|---|---|---:|---|---:|
| US CDC **NHANES 2017–2018** (`*_J.xpt`) | Development / Training | 5,016 | KDIGO CKD (`eGFR < 60` OR `uACR >= 30 mg/g`, CKD-EPI 2021 race-free) | 18.70% (938) |
| US CDC **NHANES 2021–2023** (`*_L.xpt`) | Temporal External Validation (0 SEQN overlap) | 5,516 | KDIGO CKD (and Stage 3–5 `eGFR < 60`: 8.23%) | 17.17% (947) |
| **UAE Tawam Hospital** (PLOS One 2018 / Figshare) | Geographic & Clinical External Validation | 491 | Incident CKD Stage 3–5 (`EventCKD35`) | 11.41% (56) |
| **UCI-857 Enam Medical College** (Bangladesh) | Literature Audit (Mumu et al. 2026 source set) | 200 | Discretized binary label (audit only — not used for continuous modeling) | 64.00% (128) |

## Repository Structure

```text
ckd_research/
├── src/
│   ├── download_data.py     # Fetches all 4 legal public cohorts + SHA-256 manifest
│   ├── harmonize.py         # CKD-EPI 2021 eGFR, KDIGO labels, strict Tier-1 schema
│   └── audit_gaps.py        # Empirical proof of the 4 verified research gaps
├── tests/
│   └── test_data_integrity.py  # Automated formula, leakage, overlap & SHA-256 checks
├── results/
│   ├── data_manifest.json      # Exact URLs, byte sizes, SHA-256 hashes, row counts
│   ├── cohort_summary.json     # Prevalence, missingness, feature tier definitions
│   ├── gap_audit_results.json  # Complete numeric audit results (uncapped, deterministic)
│   └── gap_audit_summary.csv   # Tabular summary of Audits 2 & 3
├── figures/                    # 5 publication-quality (300 DPI) PNG figures
└── docs/
    ├── MILESTONE_1_GAP_VERIFICATION.md        # Gap audit report (Bangla + English)
    └── MILESTONE_2_METHODOLOGY_AND_RESULTS.md # Full Milestone 2 methodology & results
```

## Quick Verification (For Any User or Independent Auditor Agent)

```powershell
# 1. Create local venv & install dependencies (if fresh clone)
python -m venv --system-site-packages .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Download & harmonize public cohorts (raw files are gitignored; manifest is tracked)
.\.venv\Scripts\python.exe src\download_data.py
.\.venv\Scripts\python.exe src\harmonize.py

# 3. Run Milestone 1 gap audit & Milestone 2 experiments + figures
.\.venv\Scripts\python.exe src\audit_gaps.py
.\.venv\Scripts\python.exe src\exp1_calibration_benchmark.py
.\.venv\Scripts\python.exe src\exp2_domain_adaptation.py
.\.venv\Scripts\python.exe src\exp3_xai_and_fairness.py
.\.venv\Scripts\python.exe src\make_figures.py

# 4. Run full automated integrity & results test suite (10 tests)
.\.venv\Scripts\python.exe -m pytest tests/ -v
```

## Headline Milestone 2 Results (See `docs/MILESTONE_2_METHODOLOGY_AND_RESULTS.md`)

- **Experiment 1 (NHANES 2017–18 → 2021–23, n=5,516, 10 non-renal features):**
  - `lgbm__raw_isotonic`: **ROC-AUC `0.8003`**, **PR-AUC `0.4967`**, **Brier `0.1130`**, **ECE `0.0166`**.
  - `xgb__raw_platt` (OOF-selected): **ROC-AUC `0.7997`** vs `xgb__smote` (`0.7895`, `p_holm = 0.00000`) and `xgb__ro_tl` (`0.7956`, `p_holm = 0.02400`).
  - At the clinical **Bayes 5:1 threshold (`p = 0.1667`)**: `xgb__raw_platt` achieves **BAcc `0.7437`** (`Sen 0.722 / Spe 0.765`), whereas uncalibrated `xgb__ro_tl` collapses to **BAcc `0.5636`** (`Sen 0.967 / Spe 0.160`).
- **Experiment 2 (US NHANES → UAE Tawam Stage 3–5, 20 repeated 20/80 splits):**
  - `regularized_stacking_transfer` (`lgbm`): **ROC-AUC `0.8222 ± 0.015`**, **PR-AUC `0.3628 ± 0.031`**, **Brier `0.0871`**, **ECE `0.0342`** — significantly outperforming both `zero_shot_source` (`0.7585`, `p_holm = 0.00000`) and Mumu-style `RO+TL` retraining (`0.7947`, `ECE 0.0884`, `p_holm ≤ 0.00352`).
- **Experiment 3 (XAI Stability & Fairness Audit):**
  - `raw` LightGBM achieves **SHAP Spearman ρ `0.9025`** & **Top-5 Jaccard `0.8102`** vs `smote` (`0.8432`, Top-5 Jaccard **`0.6877`**).
  - Cross-cohort SHAP stability: `NHANES_J vs NHANES_L` = **`1.0000`**, `NHANES_J vs UAE Tawam` = **`0.9758`**.
  - Fairness audit flags `Non-Hispanic Black` under-prediction (`CITL = -0.0500`, `ECE = 0.0643`) and `18–44` low sensitivity (`0.226`) under a single global threshold.

## Key Milestone 1 Results (See `docs/MILESTONE_1_GAP_VERIFICATION.md`)

1. **Majority-Class Accuracy Trap (Mumu et al. 2026):** `1372 / 1494 = 91.83%` trivial baseline vs `91.97%` reported accuracy (+0.14 pp, with only `5.74%` specificity). Also **14 / 29** columns in UCI-857 are pre-discretized interval strings.
2. **Circular Label Leakage:** Adding `serum_creatinine_mgdl` on NHANES 2017–18 → 2021–23 inflates PR-AUC from **`0.4930` → `0.7405`** (+24.75 pp) and ROC-AUC from **`0.7991` → `0.8691`**.
3. **Calibration Destruction by Resampling:** On NHANES 2017–18 → 2021–23 (`XGBoost`), **`SMOTE` increases ECE 13.3×** (`0.0143` → `0.1901`) and **`RO+TL` increases ECE 16.0×** (`0.0143` → `0.2285`) while *hurting* ROC-AUC (`0.7991` → `0.7895` / `0.7956`) and PR-AUC! Even `class_weighted` degrades ECE to `0.2262`. Training on natural prevalence + post-hoc calibration + cost-sensitive thresholding (Milestone 2) solves this directly.
4. **Severe Geographic/Clinical Distribution Shift:** NHANES 2017–18 → UAE Tawam shows `PSI > 0.25` on **6 of 10** Tier-1 features (`hba1c` PSI = `0.559`, `age` PSI = `0.519`, `diabetes_hx` PSI = `0.414`, `hypertension_hx` PSI = `0.411`, `smoking_hx` PSI = `0.337`, `sbp` PSI = `0.278`).

## Note on GitHub Setup
This repository is initialized locally on branch `main`. To push to GitHub, set your real GitHub identity and remote:
```powershell
git config user.name "Your GitHub Name"
git config user.email "your-email@example.com"
git remote add origin https://github.com/<your-username>/<repo-name>.git
git push -u origin main
```
