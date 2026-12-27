# Independent Reviewer & AI Auditor Verification Guide

> **Purpose:** Designed specifically so any independent reviewer (human peer reviewer or AI auditor such as **Claude AI**) can verify every claim, formula, data checksum, leakage invariant, experiment output, and limitation in under 2 minutes.

---

## 1. One-Command Verification Checklist

```powershell
# 1. Run full automated audit suite (66 tests across Milestones 1–11 + Web Demo)
.\.venv\Scripts\pytest.exe tests/ -v

# 2. (Optional) Re-download & verify SHA-256 checksums of all 6 public cohorts
.\.venv\Scripts\python.exe src/download_data.py
.\.venv\Scripts\python.exe src/harmonize.py

# 3. (Optional) Launch offline interactive triage demo (zero extra packages)
.\.venv\Scripts\python.exe web/app.py --host 127.0.0.1 --port 8080
```

### What `pytest tests/ -v` Automatically Enforces
- **Clinical Formula Exactness:** Race-free **CKD-EPI 2021** & **EKFC 2021** (`107.30` at age 40, `< 1` mL/min discontinuity at age 25), **Harrell's C-index**, **Cox PH** sign recovery, **Kaplan–Meier** monotonicity, **Mantel–Haenszel log-rank** test, **10-bin binned Murphy (1973) Brier decomposition** (`|REL - RES + UNC - Brier| < 0.005`).
- **Strict Zero-Leakage Invariants:**
  - `TIER1_COMMON_FEATURES` (10 variables) is strictly disjoint from `EXCLUDED_LEAKAGE_FEATURES` (`serum_creatinine_mgdl`, `egfr_ckdepi2021`, `egfr_ekfc2021`, `uacr_mg_g`, `urine_albumin_ug_ml`, `bun_mgdl`, `time_to_event_months`, `ckd_awareness_kiq022`).
  - `cvd_hx`, `chf_hx`, `wtmec2yr`, `serum_uric_acid_mgdl`, `serum_albumin_gdl` are **never** inside `TIER1_COMMON_FEATURES`.
  - **0 pairwise `SEQN` overlap** across all 6 cycle pairs of `NHANES H (2013–14), I (2015–16), J (2017–18), L (2021–23)` (`n = 21,261` unique adults).
- **Manifest & Repo Hygiene:**
  - Exact SHA-256 checksums verified for all raw XPT/XLSX/CSV files in `results/data_manifest.json`.
  - Every `results/*.json` parses cleanly under **strict RFC 8259** (no `NaN`/`Infinity`).
  - Zero hardcoded Windows user-directory paths in `src/`, `web/`, `tests/`, `docs/`, `notebooks/`.
  - Zero broken relative Markdown links across `README.md` and `docs/*.md`.
  - Complete `requirements.txt` covering every imported package.

---

## 2. Complete Index of Experiments (21) & Figures (26)

| Milestone | Scripts | Primary Outputs | Figures | Doc Log |
|---|---|---|---|---|
| **M1** Gap Audit | `download_data.py`, `harmonize.py`, `audit_gaps.py` | `data_manifest.json`, `cohort_summary.json`, `gap_audit_*` | — | [MILESTONE_1_GAP_VERIFICATION.md](MILESTONE_1_GAP_VERIFICATION.md) |
| **M2** Calibration, Transfer & XAI | `exp1_calibration_benchmark.py`, `exp2_domain_adaptation.py`, `exp3_xai_and_fairness.py` | `exp1_*`, `exp2_*`, `exp3_*` | `fig1`–`fig5` | [MILESTONE_2_METHODOLOGY_AND_RESULTS.md](MILESTONE_2_METHODOLOGY_AND_RESULTS.md) |
| **M3** Scaling, Multical, Conformal, DL & Stress | `exp4_*`, `exp5_*`, `exp6_*`, `exp7_*` | `exp4_*`–`exp7_*` | `fig6`–`fig10` | [MILESTONE_3_ADVANCED_EXTENSIONS.md](MILESTONE_3_ADVANCED_EXTENSIONS.md) |
| **M4** Baselines, GC-MCP, Survival, Multi-Task & Engine | `exp8_*`, `exp9_*`, `exp10_*`, `exp11_*`, `clinical_triage_engine.py` | `exp8_*`–`exp11_*`, `triage_engine_*` (`253 KB`) | `fig11`–`fig15` | [MILESTONE_4_CLINICAL_TRANSLATION.md](MILESTONE_4_CLINICAL_TRANSLATION.md) |
| **M5** 2024–2026 Literature Parity | `exp12_*`, `exp13_*` | `exp12_*`, `exp13_*` | `fig16`–`fig17` | [LITERATURE_COMPARISON_AND_MILESTONE_5.md](LITERATURE_COMPARISON_AND_MILESTONE_5.md) |
| **M6** Intersectional CP, Recourse, Econ & Ablation | `exp14_*`, `exp15_*` | `exp14_*`, `exp15_*` | `fig18`–`fig19` | [MILESTONE_6_FINAL_CONTRIBUTIONS.md](MILESTONE_6_FINAL_CONTRIBUTIONS.md) |
| **M7** End-to-End `CAL-CON-MT` & Audit Polish | `exp16_end_to_end_conformal_fair_net.py` | `exp16_cal_con_mt*` | `fig20` | This guide |
| **M8** Core-5 SAP, 10-Seed, PSU CIs & 50-Split | `exp17_core5_publication_rigor.py` | `exp17_*` | `fig21` | [CORE_5_PAPER_SAP_AND_TABLES.md](CORE_5_PAPER_SAP_AND_TABLES.md) |
| **M9** Race-Free `SD-GC-MCP`, Shift Audit & Local Recal | `exp18_survey_weighted_conformal_and_test_budget.py` | `exp18_*` | `fig22`–`fig23` | [MILESTONE_9_SURVEY_CONFORMAL_AND_TEST_BUDGET.md](MILESTONE_9_SURVEY_CONFORMAL_AND_TEST_BUDGET.md) |
| **M10** Linked Mortality, Rolling & Iraq LMIC External | `exp19_*`, `exp20_*` | `exp19_*`, `exp20_*` | `fig24`–`fig25` | [MILESTONE_10_MORTALITY_ROLLING_AND_LMIC_EXTERNAL.md](MILESTONE_10_MORTALITY_ROLLING_AND_LMIC_EXTERNAL.md) |
| **M11** 3-Setting DCA, Fine–Gray & 5-Fold `CV+` | `exp21_decision_curve_and_clinical_utility.py` | `exp21_*`, `exp19_competing_risk_*`, `exp19_mortality_incremental_*` | `fig26` | [MILESTONE_11_DCA_COMPETING_RISK_AND_CVPLUS.md](MILESTONE_11_DCA_COMPETING_RISK_AND_CVPLUS.md) |

---

## 3. Experiment 16 (`CAL-CON-MT`) — Honest Summary (No Spin)

Strict 80/20 split of `NHANES 2013–2018` (`fit=12,596`, `cal=3,149`) → blind `NHANES 2021–2023` (`n=5,516`). **Zero race input at inference time** for all 5 models:

| Variant | `λ_cal` | `λ_conf` | Any CKD AUC / PR | ECE | Stage 3–5 AUC | Max Race `\|CITL\|` | NH Black `CITL` | Set Size | `{0}` Skip |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Base_DualHead` | 0.0 | 0.0 | 0.7997 / 0.4946 | 0.0161 | 0.8628 | 0.0364 | −0.0364 | 1.619 | 26.6% |
| `DualHead_SubgroupCal` | 3.0 | 0.0 | 0.7996 / **0.4986** | 0.0188 | **0.8637** | 0.0359 | −0.0359 | 1.628 | 25.9% |
| `DualHead_ConformalSharp` | 0.0 | 0.15 | 0.7995 / 0.4896 | 0.0345 | 0.8615 | 0.0422 | **−0.0192** | 1.620 | 27.1% |
| **`CAL_CON_MT_Full`** | **3.0** | **0.15** | 0.7992 / 0.4968 | 0.0280 | 0.8632 | **0.0342** | −0.0342 | 1.620 | 26.5% |
| **`Modular_LGBM_Platt`** | — | — | **0.8024 / 0.5002** | **0.0157** | 0.8599 | 0.0425 | −0.0425 | **1.591** | **30.2%** |

- **Honest exploratory interpretation (single seed, no CIs):** `CAL_CON_MT_Full` is an exploratory proof-of-concept comparing end-to-end multi-task training vs modular LightGBM without bootstrap CIs. Tiny differences across variants (e.g., `0.0005` ROC-AUC or `0.0342` vs `0.0425` `Max Race |CITL|`) should **not** be claimed as statistically established wins; notably, `DualHead_ConformalSharp` shows the lowest single-seed NH-Black `CITL` (`−0.0192`).
- **Where modular pipeline remains clearly preferable:** `Modular_LGBM_Platt` retains higher overall `Any CKD` AUC (`0.8024`), substantially lower global ECE (`0.0157` vs `0.0280`, since the soft conformal penalty pushes logits toward extremes), sharper conformal sets (`1.591`, `30.2%` skip vs `26.5%`), and when paired with race-aware post-hoc shrunk `race_age_multical` reaches `Max Race |CITL| = 0.0198` and `ECE = 0.0118`.

![End-to-end CAL-CON-MT ablation](../figures/fig20_cal_con_mt_ablation.png)

---

## 4. Explicit Honest Limitations for Reviewers to Scrutinize
1. **Cross-sectional US endpoint:** NHANES defines KDIGO CKD from a single-timepoint `eGFR`/`uACR` rather than 3-month persistent confirmation (partially mitigated by the 9-year longitudinal UAE Tawam cohort).
2. **No continuous South Asian clinical cohort:** `UCI-857` (Bangladesh) has `14/29` pre-discretized interval columns and is used strictly for audit, never continuous modeling.
3. **UAE Tawam cross-task & sample size (`n=491`, `56` events):** Tawam `event_ckd35` is longitudinal **9-year incident** CKD Stage 3–5 progression (distinct from NHANES prevalent CKD). Target-only conformal calibration (`15%` split = ~8 positive events) has wide variance (`0.935 ± 0.079`); unweighted US Mondrian CP achieves `Cov1 = 0.9107` and density-ratio weighted US Mondrian CP achieves `Cov1 = 0.8929` (raising marginal coverage `0.9084 → 0.9430` and rule-out `49.5% → 56.0%`) without target labels.
4. **No fasting `TyG` index:** Omitted to preserve full adult sample size (`n=21,261`) rather than discarding ~70% non-fasting adults; `serum_uric_acid_mgdl`, `serum_glucose_mgdl`, `serum_albumin_gdl`, and `whtr` are used instead.
5. **Single-seed deep learning sweeps locally:** Deterministic `seed=42` on CPU; multi-seed GPU scaling (`TabResNet` / `FT-Transformer`) is packaged cleanly in [kaggle_gpu_deep_tabular_ckd.ipynb](../notebooks/kaggle_gpu_deep_tabular_ckd.ipynb).
6. **Research prototype only:** Explicitly not a cleared medical device or clinical diagnostic tool.
7. **Race-aware recalibration, conformal race-conditioning & modified partial SCORED:** `race_age_multical` uses a race-free base model plus **race-aware post-hoc recalibration (requires race/ethnicity at inference)**; use `age_sex_multical` when race-free inference is required. Likewise, **`race_class_gc_mcp`, `hierarchical_eb_gc_mcp`, `max_envelope_gc_mcp`, and `Tier0_Conformal_TwoStage` select quantiles using race/ethnicity at inference** (race-conditional decisioning); use `age_class_gc_mcp` or `class_mondrian_cp` for race-free conformal inference. Model key `Mod_Partial_SCORED_2007` is a **modified partial non-renal proxy omitting proteinuria & PVD** (originally developed for `eGFR < 60`, not albuminuria-inclusive KDIGO CKD).
8. **Fresh-clone test portability:** Tests that require gitignored `data/raw/*` or `data/processed/*.csv` are decorated with `@pytest.mark.skipif` so fresh clones pass cleanly without failing on absent raw files (61 passed, 5 skipped); running `download_data.py` + `harmonize.py` runs all 66 tests locally with 0 skips (including SEQN-overlap, schema, SHA-256, and CVD-leakage checks).
9. **Conservative off-by-one conformal rank (resolved in M8):** Legacy `exp5` / `exp9` used `ceil((n+1)(1-alpha))/n` + `method="higher"` (one rank conservative, e.g., rank 92 vs 91 at `n=100`). `exp17` introduces exact `exact_conformal_quantile` (unit-tested in `test_milestone8.py`) and benchmarks exact vs legacy across 10 splits.
10. **Download-time SHA-256 checksums & `WTPH2YR` survey weights (updated in M8):** `results/data_manifest.json` logs checksums computed at download time (integrity log, not pre-pinned provenance hashes). `exp8`, `exp15`, and `exp17` all use CDC **phlebotomy weight `WTPH2YR`** (required for blood analytes in NHANES 2021–2023; `232.27M` complete-case vs `253.64M` full `BIOPRO_L` adult target). `exp17` uses a **Rao–Wu (`m_h−1=1`, `2×` rescaled) PSU-cluster bootstrap (500 reps)** with post-stratification **re-estimated inside each replicate**.
11. **Post hoc family, Nadeau–Bengio, multiplicity & tautological leakage demo:** `exp17` consolidates a **post hoc 4-hypothesis Holm-adjusted primary family** (using `(k+1)/(B+1)` p-value floors), **10-seed algorithmic/CV stability** (`subsample_freq=0` default), **per-variant conformal calibration**, and a **Nadeau–Bengio corrected resampled t-test** on 50 overlapping Tawam splits (`ΔAUC = +0.0326`, **`p = 0.55592`**, not significant!). In `audit_gaps.py`, adding creatinine to a creatinine-defined label (`0.49 → 0.74` PR-AUC) remains a **tautological magnitude illustration** of circular leakage.
12. **Mixed economic bases & conditional routing metric:** In `exp15`, `LMIC_Bangladesh_USD` is unweighted NHANES prevalence/`KIQ022` paired with illustrative Bangladesh lab unit costs (zero Bangladeshi patient data), whereas `US_CMS_Medicare_USD` is `WTPH2YR`-weighted; the two bases are not directly comparable. In `exp11`, first-test routing `BAcc = 71.9%` is computed strictly on exclusive true CKD positives and does not measure routing of false positives.
13. **`exp18` design-weighted conformal heuristic, 10-split baseline & descriptive local recalibration:** Survey-weighted conformal quantiles (`WTMEC2YR / 3.0`, conservative `w_test = max(w)` padding) across distinct CDC cycles (`2013–18 → 2021–23`) are an empirical **design-weighted heuristic**, not a formal Tibshirani (2019) guarantee. Prior work: **Wieczorek** & **`arXiv:2606.10563`** (applied-only scope). `sd_age_class_gc_mcp` exceeds `0.90` in point estimate on all 5 groups, though `18–44` (`0.9429 [0.8762, 1.0000]`, `ESS = 61.3`) dips below `0.90`, and acts as a **young-adult safeguard** (`+12.1` overall missed / 1k). Headline tests saved uses the **10-split mean ± SD** (`SCORED`: `+53.4 ± 22.1` / `+51.1 ± 17.1`; `KDIGO`: `+7.6 ± 25.0` / `−2.4 ± 26.1`), because canonical seed 42 was the worst of 10 splits on `KDIGO × Tier_1B` (`−50.5`). Part C (`n_local ∈ {100, 200, 500}`) reports **descriptive 20-split `[5th–95th pct]` spread** (NOT Nadeau–Bengio CIs) against the 10-split static mean (`gain = +67.0 / 1k` at `n_local = 500`; honest variance caveat: local recalibration removes mean sensitivity overshoot but is **substantially more variable than static thresholds** — `SD = 84.9` vs `26.1`, `p05–p95` gain `[−108.7, +160.5]`; optimistic within-cycle pool). Note: no **raw** data files (`.xpt`, `.xlsx`, `.dat`) are committed to Git; `results/` intentionally tracks derived CSV summaries including NHANES-L prediction tables (`exp1`/`exp6`).
14. **Milestone 10 & 11 linked mortality, competing risks, 10-split rolling, `CV+` & 3-setting DCA caveats:** In `exp19`, `UCOD_LEADING == 1` is **diseases of heart only** (`184` deaths), separately tracked alongside combined **heart + stroke (`001+005`, `208` deaths)**, diabetes (`007`, `15`), and kidney (`009`, `12`). Composite `cohort × sdmvstra` yields **45 unique strata** (`0` raw cross-cycle overlaps); **Rao–Wu (`m_h − 1`) PSU replicates** are drawn on the **full design** and subsetted **inside** each domain. Primary Cox PH & Fine–Gray subdistribution hazard (`sHR`) models are **survey-weighted** (`WTMEC2YR/3`, mean-1 normalized; unweighted Cox sensitivity draws PSUs without rescaling [`~√2` conservative CI]; Fine–Gray uses pooled censoring KM `G(t)` across H/I/J despite shorter `J` follow-up). `fig24` Panel B reports survey-weighted age+sex+cycle-adjusted Cox HRs vs `Skip_{0}` instead of the unweighted, age-confounded log-rank test. Unadjusted for age, `Age_Only` (`0.8203`) matches `Tier_0` (`0.8203`) and `Tier_1B` (`0.8191`); **`Simple_AgeSexDMHTN_LogReg_OOF` is trained on `ckd_kdigo` (not mortality)**. Age-stratified (`Tier_1B = 0.6175` vs `SCORED = 0.5919`) and incremental 5-fold OOF `Cox(Age + Tier_1B)` (**`B = 2,000`** full-design PSU CIs: `0.8185 → 0.8298`, `Δ = +0.0113 [+0.0049, +0.0179]`, **`p_holm = 0.00900`**; Heart `001`: **`p_holm = 0.00900`**) quantify modest added signal beyond age. **10-split rolling `H→I→J→L`** (`seeds 42..51`) shows `KDIGO ΔwSens` jumps from `−0.0006 ± 0.0158` (`H→I`) and `+0.0028 ± 0.0129` (`H+I→J`) to `+0.0304 ± 0.0144` (`H+I+J→L`, `s42 = +0.0474`). In `exp20`, Basrah Iraq (`n=1,779`, Alidrisi 2025, `10.6084/m9.figshare.28642319.v1`) is a single-center tertiary **T2DM** cohort (missing HTN/smoking, 3 anomalous cholesterol `<=20` set `NaN`, unspecified Figshare license — raw `.xlsx` gitignored). **`Platt_CV_Plus` & `Target_Only_CV_Plus`** apply 5-fold Cross-Conformal / CV+ strictly inside `loc_idx` (**theoretical worst-case coverage bound is `1 − 2α` [`80%` at `α = 0.10`, Barber et al., 2021]**, not `1 − α`; empirically `~90%`); at `n_local ≤ 100`, `Platt_Recal` 95th-pct ECE (`0.1009–0.1072`) can exceed zero-shot (`0.0656`) in ~5% of small splits. Intercept/Platt split-quantile sets are identical (rank-invariant). On age-driven `ckd_stage35`, partial SCORED proxy (`0.7473`) exceeds `ckd_kdigo`-trained NHANES models (`0.5858–0.6420`) due to endpoint mismatch. `exp21` evaluates 3-setting DCA using strictly out-of-sample/OOF probabilities (`NHANES-L` CKD Bayes 5:1 `Tier_1B NB = 0.06283`, avoiding `47.25` / `11.20` / `7.09` tests per 100 vs `Treat_All` / `Age_Only` / `SCORED`; exploratory 5-yr mortality `pt=0.05` where `Tier_1B` & `Tier_0` alone include zero vs `Age_Only` and only `Cox(Age+T1B)` excludes zero [`+0.00224 [+0.00057, +0.00390]`]; Basrah Iraq `pt=0.50` using **unstratified bootstrap** [`Treat_All = −0.02080 [−0.06577, +0.02754]`] vs fair locally recalibrated 5-fold CV Age/SCORED baselines, noting `ΔZS = +0.00169` is negligible).
