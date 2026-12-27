# Cross-Dataset, Non-Circular, Calibrated & Cost-Sensitive CKD Screening Research

A fully reproducible, leak-free, zero-private-data research repository addressing verified methodological gaps in recent Chronic Kidney Disease (CKD) machine learning literature:
- **Mumu et al. (2026)**, *PLOS One* (`10.1371/journal.pone.0362320`)
- **Chouit et al. (2026)**, *PLOS One* (`10.1371/journal.pone.0343205`)
- **Moreno-Sánchez (2023)**, *IEEE Access* (`10.1109/access.2023.3264270`)

## Public Cohorts Used (100% Legal Open Access — Zero Private Data)

| Cohort | Role | n | Target Definition | Prevalence |
|---|---|---:|---|---:|
| US CDC **NHANES 2013–2018** (`*_H`, `*_I`, `*_J.xpt`) | Multi-Cycle Development (Milestones 1–3) | 15,745 | KDIGO CKD (`eGFR < 60` OR `uACR >= 30 mg/g`, CKD-EPI 2021 race-free) | 17.19% (2,706) |
| US CDC **NHANES 2021–2023** (`*_L.xpt`) | Temporal External Validation (0 SEQN overlap) | 5,516 | KDIGO CKD (Stage 3–5: 8.23%; `KIQ022` unaware: 85.62%) | 17.17% (947) |
| **UAE Tawam Hospital** (PLOS One 2018 / Figshare) | Geographic & Clinical External Validation | 491 | Incident CKD Stage 3–5 (`EventCKD35`) | 11.41% (56) |
| **Basrah, Iraq T2DM-CKD** (Alidrisi 2025 / Figshare `28642319`) | Non-US LMIC Cross-Country Validation (both SCr & uACR) | 1,779 | KDIGO CKD (`eGFR < 60` OR `uACR >= 30`; HTN/smoking unmeasured) | 48.96% (871) |
| **CDC/NCHS Linked Mortality** (`2013–2018` → 2019 NDI) | Hard-Outcome Prognostic Validation | 15,697 | All-cause (`683`) & heart disease (`184`; combined heart+stroke `208`) mortality (median FU `47.0` mo) | 4.35% (683) |
| **UCI-857 Enam Medical College** (Bangladesh) | Literature Audit (Mumu et al. 2026 source set) | 200 | Discretized binary label (audit only — not used for continuous modeling) | 64.00% (128) |

> **Data-dictionary note:** The unified processed column `ckd_stage35` denotes **cross-sectional prevalent** CKD Stage 3–5 (`eGFR < 60`) in NHANES, whereas in UAE Tawam it is an alias for **longitudinal 9-year incident** CKD Stage 3–5 progression (`event_ckd35`).

## Repository Structure

```text
ckd_research/
├── src/
│   ├── download_data.py                  # Fetches all 8 legal public cohorts + mortality + SHA-256 manifest
│   ├── harmonize.py                      # CKD-EPI 2021 & EKFC 2021 eGFR, KDIGO tiers, WTMEC2YR/WTPH2YR, metabolic surrogates
│   ├── metrics_utils.py                  # ECE, Platt, bootstrap CIs, Holm, DCA
│   ├── survival_utils.py                 # Weighted Cox PH, Fine-Gray sHR, Harrell/stratified C, KM, log-rank, IPCW
│   ├── audit_gaps.py                     # Milestone 1: Empirical proof of 4 research gaps
│   ├── exp1_calibration_benchmark.py     # Milestone 2: calibration, thresholds & DCA
│   ├── exp2_domain_adaptation.py         # Milestone 2: NHANES -> UAE Tawam transfer (20 splits)
│   ├── exp3_xai_and_fairness.py          # Milestone 2: SHAP/PIA stability & subgroup audit
│   ├── exp4_multicalibration_fairness.py # Milestone 3: scaling, shrunk multicalibration & KIQ022 yield
│   ├── exp5_conformal_uncertainty.py     # Milestone 3: Mondrian split conformal & selective referral
│   ├── exp6_deep_tabular_and_cost_ladder.py # Milestone 3: TabResNet, FT-Transformer, stacking & cost ladder
│   ├── exp7_stress_and_sample_efficiency.py # Milestone 3: sample efficiency, missing-lab & noise stress
│   ├── exp8_clinical_baselines_and_survey_weights.py # Milestone 4: Mod. partial SCORED, NRI/IDI & WTPH2YR
│   ├── exp9_group_conditional_conformal.py # Milestone 4: Age×Class & Race×Class GC-MCP
│   ├── exp10_survival_transfer_tawam.py  # Milestone 4: 9-yr UAE Tawam survival transfer & KM
│   ├── exp11_multitask_kdigo_phenotypes.py # Milestone 4: DualHeadTabResNet & lab routing
│   ├── exp12_ekfc_age_adapted_and_metabolic_panel.py # Milestone 5: EKFC, age-adapted CKD & 6-tier metabolic ladder
│   ├── exp13_shift_adaptive_conformal_and_readiness.py # Milestone 5: weighted CP & Online ACI vs static baselines
│   ├── exp14_intersectional_conformal_and_recourse.py # Milestone 6: H-GC-MCP, Max-Envelope & counterfactual recourse
│   ├── exp15_health_economics_and_ablation.py # Milestone 6: LMIC/US economics, Murphy Brier & full ablation
│   ├── exp16_end_to_end_conformal_fair_net.py # Milestone 7: End-to-end differentiable CAL-CON-MT ablation
│   ├── exp17_core5_publication_rigor.py  # Milestone 8: Core-5 SAP, 10-seed, Rao-Wu PSU CIs, exact CP, 50-split Tawam
│   ├── exp18_survey_weighted_conformal_and_test_budget.py # Milestone 9: Race-free SD-GC-MCP & fixed test-budget triage
│   ├── exp19_mortality_linkage_and_rolling_audit.py # Milestone 10/11: Wtd Cox, Fine-Gray, incremental C & 10-sp rolling
│   ├── exp20_iraq_lmic_external_validation.py # Milestone 10/11: Basrah Iraq T2DM-CKD + 5-fold CV+ recalibration
│   ├── exp21_decision_curve_and_clinical_utility.py # Milestone 11: 3-setting Decision Curve Analysis (Net Benefit)
│   ├── clinical_triage_engine.py         # Milestone 4: Deployable 253 KB triage engine + local SHAP
│   ├── make_figures.py                   # Milestone 2 figures (fig1–fig5)
│   ├── make_figures_m3.py                # Milestone 3 figures (fig6–fig10)
│   ├── make_figures_m4.py                # Milestone 4 figures (fig11–fig15)
│   ├── make_figures_m5.py                # Milestone 5 figures (fig16–fig17)
│   ├── make_figures_m6.py                # Milestone 6 figures (fig18–fig19)
│   ├── make_figures_m7.py                # Milestone 7 figure (fig20)
│   ├── make_figures_m8.py                # Milestone 8 figure (fig21)
│   ├── make_figures_m9.py                # Milestone 9 figures (fig22–fig23)
│   ├── make_figures_m10.py               # Milestone 10 figures (fig24–fig25)
│   └── make_figures_m11.py               # Milestone 11 figure (fig26)
├── web/
│   ├── app.py                            # Zero-dependency ThreadingHTTPServer API & static host
│   └── static/                           # Offline-capable SPA (index.html, style.css, app.js)
├── notebooks/
│   └── kaggle_gpu_deep_tabular_ckd.ipynb # Self-contained Kaggle GPU multi-seed deep tabular sweep
├── tests/                                # Automated integrity & invariant test suite (M1–M7 + Web)
├── results/                              # Tracked manifests, JSON/CSV summaries (incl. derived NHANES-L prediction tables results/exp1_nhanes_l_predictions.csv & results/exp6_nhanes_l_predictions.csv; raw data/ gitignored)
├── figures/                              # 26 publication-quality (300 DPI) PNG figures
└── docs/
    ├── MILESTONE_11_DCA_COMPETING_RISK_AND_CVPLUS.md # Milestone 11: 3-setting DCA, Fine-Gray & CV+ tables
    ├── MILESTONE_10_MORTALITY_ROLLING_AND_LMIC_EXTERNAL.md # Milestone 10: Mortality, rolling & Basrah Iraq tables
    ├── MILESTONE_9_SURVEY_CONFORMAL_AND_TEST_BUDGET.md # Milestone 9: Auto-generated SD-GC-MCP & test-budget tables
    ├── CORE_5_PAPER_SAP_AND_TABLES.md         # Milestone 8: Auto-generated Core-5 SAP & canonical tables
    ├── MILESTONE_1_GAP_VERIFICATION.md        # Gap audit report (Bangla + English)
    ├── MILESTONE_2_METHODOLOGY_AND_RESULTS.md # Milestone 2 methodology & results
    ├── MILESTONE_3_ADVANCED_EXTENSIONS.md     # Milestone 3 technical experiment log
    ├── MILESTONE_4_CLINICAL_TRANSLATION.md    # Milestone 4 clinical translation log
    ├── LITERATURE_COMPARISON_AND_MILESTONE_5.md # 2023–2026 literature matrix & Milestone 5 log
    ├── MILESTONE_6_FINAL_CONTRIBUTIONS.md     # Intersectional CP, recourse, economics & ablation
    └── AUDIT_GUIDE_FOR_INDEPENDENT_REVIEWER.md # Start here for Claude AI / peer-review audit
```

## Quick Verification (For Any User or Independent Auditor Agent)

```powershell
# 1. Create local venv & install dependencies (if fresh clone)
python -m venv --system-site-packages .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Download & harmonize public cohorts (raw files are gitignored; manifest is tracked)
.\.venv\Scripts\python.exe src\download_data.py
.\.venv\Scripts\python.exe src\harmonize.py

# 3. Run Milestone 1 gap audit, Milestone 2 & Milestone 3 experiments + figures
.\.venv\Scripts\python.exe src\audit_gaps.py
.\.venv\Scripts\python.exe src\exp1_calibration_benchmark.py
.\.venv\Scripts\python.exe src\exp2_domain_adaptation.py
.\.venv\Scripts\python.exe src\exp3_xai_and_fairness.py
.\.venv\Scripts\python.exe src\make_figures.py
.\.venv\Scripts\python.exe src\exp4_multicalibration_fairness.py
.\.venv\Scripts\python.exe src\exp5_conformal_uncertainty.py
.\.venv\Scripts\python.exe src\exp6_deep_tabular_and_cost_ladder.py
.\.venv\Scripts\python.exe src\exp7_stress_and_sample_efficiency.py
.\.venv\Scripts\python.exe src\make_figures_m3.py

# 4. Run full automated integrity & results test suite (66 tests; 61 pass + 5 skip on fresh clone without raw data)
.\.venv\Scripts\pytest.exe tests/ -v

# 5. Launch the interactive local web demo (zero extra packages needed)
.\.venv\Scripts\python.exe web\app.py --host 127.0.0.1 --port 8080
# Open http://127.0.0.1:8080 in your browser
```

## Interactive Web Demo (`web/`)

A zero-dependency local web application (Python stdlib `ThreadingHTTPServer` + vanilla HTML/CSS/JS, works fully offline) exposing the trained `253 KB` `CKDTriageEngine`:

- **Tab 1 — Patient Triage Calculator:** 5 one-click clinical vignette presets (including **Zero-Lab Rural Clinic** missing HbA1c & Cholesterol), live **90% Age×Class GC-MCP** triage badge (`SKIP_LAB` / `REFER_LAB` / `PRIORITY_REFER`), 4 calibrated risk gauges (note: `Race×Age` recalibration is **race-aware at inference**, while the base tree model is race-free), **Modified Partial Bang SCORED (2007)** lower-bound comparison, dual-phenotype first-test routing (`Serum Creatinine / eGFR` vs `Urine ACR`), and live SVG diverging **local TreeSHAP** attributions.
- **Tab 2 — Research Evidence & 26 Figures:** Headline verified metrics loaded dynamically from `results/*.json`, milestone filter pills (`M2`–`M11`), and click-to-zoom lightbox viewer for all 26 300-DPI figures.
- **API Endpoints:** `GET /api/health`, `GET /api/presets`, `GET /api/evidence`, `POST /api/predict` (strict input validation + path-traversal guards on `/static/` and `/figures/`).

> **Disclaimer:** Research prototype strictly for academic demonstration on public datasets — not a medical device and not intended for clinical diagnosis.

## Headline Milestone 11 Results — 3-Setting Decision Curve Analysis, Competing-Risk Fine–Gray & 5-Fold Cross-Conformal / CV+ (See `docs/MILESTONE_11_DCA_COMPETING_RISK_AND_CVPLUS.md`)

- **Decision Curve Analysis / Net Benefit (Turns Discrimination Into Clinical Utility Across 3 Settings):**
  - **Blind `NHANES 2021–2023` KDIGO CKD (`WTPH2YR` post-stratified, Bayes 5:1 `pt = 0.1667`, 500 Rao–Wu reps):** **`Tier_1B_Common10_LGBM` `NB = 0.06283`** (`ΔAge = +0.02240 [+0.01689, +0.02680]`, `ΔSCORED = +0.01418 [+0.00762, +0.01900]`; **tests avoided / 100 patients: `47.25` vs `Treat_All = −0.03169`, `11.20` vs `Age_Only_Cal = 0.04043`, `7.09` vs `Mod_Partial_SCORED_Cal = 0.04864`**); **`Tier_0_ZeroLab_LGBM` `NB = 0.06123`** (`46.45` / `10.40` / `6.29` avoided / 100).
  - **`NHANES 2013–2018` 5-Year All-Cause Mortality Survival DCA (strictly OOF, exploratory check at `pt = 0.05` without a single standardized clinical action for a CKD-trained score, full-design PSU CIs):** `Tier_1B_Common10_LGBM` alone (**`NB = 0.02209`**, **`ΔAge = +0.00163 [−0.00050, +0.00360]`**) and `Tier_0_ZeroLab_LGBM` alone (**`0.02275`**, **`ΔAge = +0.00229 [−0.00055, +0.00459]`**) **both include zero** vs `Age_Only = 0.02046`; only **`Cox(Age + Tier_1B)`** excludes zero (**`NB = 0.02270`**, **`ΔAge = +0.00224 [+0.00057, +0.00390]`**; `Treat_All = −0.00584`).
  - **`Basrah, Southern Iraq T2DM-CKD` (`n = 1,779`, `pt = 0.50`, 1,000 *unstratified* bootstrap CIs so `Treat_All = −0.02080 [−0.06577, +0.02754]` varies honestly):** Compared against fair **locally recalibrated 5-fold CV** baselines (`Age_Only_Iraq_CV_OOF = 0.07926`, `Mod_Partial_SCORED_Iraq_CV_OOF = 0.05902`; US-calibrated `SCORED` is degenerate `0.0000` at `pt = 0.50`), **`NHANES_Shared8_Platt_CV_OOF` reaches `NB = 0.10849 [0.07754, 0.13886]`** (**`ΔSCORED_Local = +0.04947 [+0.01574, +0.07982]`**, **`ΔAge_Local = +0.02923 [−0.00056, +0.05902]`**; `ΔZS = +0.00169` over Zero-Shot at `pt = 0.50` is **negligible**, while local Platt removes the `pt = 0.20–0.30` deficit vs `Treat_All`).
- **Survey-Weighted Cox PH & Fine–Gray Competing Risks (`cohort × sdmvstra`: 45 unique strata, `0` cross-cycle overlaps; full-design domain PSU bootstrap):**
  - `Tier_1B` FP vs TN (`WTMEC2YR/3`): All-Cause **`aHR = 2.535 [1.646, 4.217]`** (age+sex+cycle), **`2.429 [1.428, 4.412]`** (full cardiometabolic; unweighted sensitivity `2.156` / `2.111`, drawn without weight rescaling so `~√2` conservative CI). `Tier_0`: **`2.347 [1.487, 3.669]`** / **`2.220 [1.254, 4.210]`**.
  - Competing-risk **Fine–Gray `sHR`** (non-CKD, age+sex+cycle; pooled censoring KM `G(t)` caveat): Heart `001` **`1.222 [0.374, 8.690]`**, Combined CVD `001+005` **`1.384 [0.523, 7.632]`** (wide due to sparse non-CKD CVD events: `40` / `51`).
  - **Age-stratified & incremental 5-fold OOF `Cox(Age + ML)` (`B = 2,000` full-design PSU CIs):** Within 5 age strata, All-Cause `Tier_1B = 0.6175`, `Tier_0 = 0.6108` vs `SCORED = 0.5919`. Adding `Tier_1B` logit to `Cox(Age)` lifts OOF C-index **`0.8185 → 0.8298`** (**`Δ = +0.0113 [+0.0049, +0.0179]`**, **`p_holm = 0.00900`**); `Tier_0`: **`Δ = +0.0112 [+0.0052, +0.0175]`** (`p_holm = 0.00900`); Heart `001`: **`0.8601 → 0.8797`** (**`Δ = +0.0197 [+0.0104, +0.0293]`**, **`p_holm = 0.00900`**).
- **5-Fold Cross-Conformal / CV+ Local Recalibration (`exp20` Basrah Iraq, 20 splits):** Eliminates same-`loc_idx` non-exchangeability (*theoretical worst-case coverage bound is **`1 − 2α` (`80%` at `α = 0.10`, Barber et al., 2021)**, not `1 − α`*; empirically `~90%` here) — `Platt_CV_Plus` achieves **`Cov1 = 0.902 [0.821, 0.970]`** (`n=100`), **`0.906 [0.852, 0.953]`** (`n=200`, `ECE = 0.0356`, `Size = 1.665`), and **`0.905 [0.873, 0.946]`** (`n=500`, `ECE = 0.0297`, `Size = 1.688`), outperforming `Target_Only_CV_Plus` (`n=200`: `AUC 0.6309`, `ECE 0.0948`, `Size 1.792`).

## Headline Milestone 10 Results — Linked Mortality, 10-Split Rolling Audit & Non-US LMIC Validation (See `docs/MILESTONE_10_MORTALITY_ROLLING_AND_LMIC_EXTERNAL.md`)

- **CDC/NCHS Public-Use Linked Mortality Validation (`NHANES 2013–2018` → 2019 NDI cutoff, `n = 15,697`, `683` all-cause / `184` heart disease [`UCOD 001`] / `208` combined heart+stroke [`001+005`] deaths, strictly OOF; survey-weighted Cox PH + Fine–Gray + full-design PSU CIs across 45 composite strata):**
  - **Screen-positive non-CKD adults represent a cardiometabolic risk-enriched group:** Among baseline `ckd_kdigo == 0`, `FP_NonCKD_ScreenPos` (`n=3,228`, **`17.07 / 1k-py`**, wtd 5-yr KM `8.74%`) vs `TN_NonCKD_ScreenNeg` (`n=9,767`, **`2.34 / 1k-py`**, wtd 5-yr KM `1.17%`) shows survey-weighted age+sex+cycle all-cause **`aHR = 2.535 [1.646, 4.217]`** (`p = 0.00664`, `B=300` floor) and **full cardiometabolic-adjusted** (`+DM, HTN, smoking, BMI`) **`aHR = 2.429 [1.428, 4.412]`** (unweighted sensitivity: `2.156` / `2.111`). *(Heart disease `001` Fine–Gray `sHR = 1.222 [0.374, 8.690]` and combined heart+stroke `001+005` `sHR = 1.384 [0.523, 7.632]` are underpowered; framed honestly as cardiometabolic risk enrichment, not CKD-specific causal alarms.)*
  - **Conformal `{0}` Skip-Lab triage safety (`SD-GC-MCP` OOF):** Weighted mortality rises monotonically — `Skip_{0}` (`14.0%`, **`3.47 / 1k-py`**, heart disease `0.1`) < `Refer_{0,1}` (`70.5%`, **`7.58`**) < `Priority_{1}` (`15.6%`, **`24.12`**); primary survey-weighted age+sex+cycle-adjusted Cox HR vs `Skip_{0}`: **`Refer_{0,1}` `aHR = 1.83 [1.29, 2.87]`**, **`Priority_{1}` `aHR = 3.75 [2.66, 5.49]`** *(unweighted log-rank is omitted as primary evidence because it ignores survey weights and age confounding)*.
  - **Hard-outcome discrimination (Harrell's C-index, full-design PSU CIs + Holm correction):** On all-cause mortality (`n=15,697`), **`Age_Only` (`0.8203`)** matches `Tier_0` (`0.8203`) and `Tier_1B` (`0.8191`) — do not claim ML beats age unadjusted for age. (`Simple_AgeSexDMHTN_LogReg_OOF` is trained on **`ckd_kdigo`**, not mortality.) See Milestone 11 for age-stratified & incremental `Cox(Age + ML)` results.
- **10-Split Prospective-Style Rolling Cycle-by-Cycle Audit (`H → I → J → L`, `seeds 42..51`):**
  - `KDIGO ΔwSens` shifts from **`−0.0006 ± 0.0158`** (`H→I`, `s42 = +0.0126`, saved `+15.3 ± 22.7/1k`) and **`+0.0028 ± 0.0129`** (`H+I→J`, `s42 = +0.0113`, saved `+6.6 ± 24.9/1k`) to **`+0.0304 ± 0.0144`** (`H+I+J→L`, post-COVID/`WTPH2YR`, `s42 = +0.0474`, saved `−2.4 ± 26.1/1k`).
- **Real Non-US LMIC External Validation — Basrah, Southern Iraq T2DM-CKD (`Alidrisi 2025`, `n = 1,779`, single-center tertiary T2DM cohort with SCr & uACR, `49.0%` CKD):**
  - **Zero-shot transportability (`ckd_kdigo`):** `NHANES_Shared8_LGBM_ZeroShot` achieves **`ROC-AUC = 0.6591 [0.6334, 0.6858]`** (`ECE = 0.0656`, `ΔAUC = +0.0622` vs partial SCORED proxy `0.5969`); `DMOnly` US source hits **`ECE = 0.0511`**. *(Endpoint-mismatch note: on age-driven `ckd_stage35`, age-heavy partial SCORED proxy hits `0.7473` vs `0.5858–0.6420` for `ckd_kdigo`-trained NHANES models.)*
  - **Label-efficient cross-country recalibration (descriptive 20-split `[5th–95th pct]` spread; `Platt_CV_Plus` & `Target_Only_CV_Plus` use 5-fold CV+ inside `n_local`):** **`Platt_Recal` at `n_local = 200`** cuts ECE **`0.0656 → 0.0356 [0.0195, 0.0601]`** (`Cov1 = 0.9056`); at `n_local = 500`, **`ECE = 0.0298 [0.0208, 0.0404]`** (`Cov1 = 0.9054`). *(Honest tail note: at `n_local ≤ 100`, `Platt_Recal` 95th-pct ECE [`0.1009–0.1072`] can exceed zero-shot [`0.0656`] in ~5% of small splits.)*

## Headline Milestone 9 Results — Design-Weighted Group Conformal Heuristic, Cross-Cycle Shift Audit & Local Recalibration (Race-Free; See `docs/MILESTONE_9_SURVEY_CONFORMAL_AND_TEST_BUDGET.md`)

- **Design-Weighted `Age×Class` Conformal Heuristic (`SD-GC-MCP`, strictly race-free, `WTPH2YR` post-stratified `253.64M`, 500 Rao–Wu reps):**
  - *Methodological note & prior work:* Uses CDC survey design weights (`WTMEC2YR / 3.0`) with conservative padding `w_test = max(w)` across distinct survey cycles (`2013–18 → 2021–23`) — an empirical **design-weighted heuristic**, *not* a formal Tibshirani (2019) covariate-shift finite-sample guarantee (cross-cycle shift is unmodeled). Prior work includes **Wieczorek** (design-based conformal prediction) and **NHANES survey-weighted conformal (`arXiv:2606.10563`)**; scope is strictly applied evaluation (no priority claim). `ckd_kdigo` is a **single-visit screening indicator** (no 3-month repeat confirmation; screening triage only, not clinical diagnosis).
  - `unweighted_class_mondrian` drops **below 90%** in the US population (**`wCKD = 0.8791 [0.8542, 0.9037]`**, `18–44 = 0.5653`).
  - `survey_weighted_class_mondrian` restores overall population coverage (**`wCKD = 0.9170 [0.8942, 0.9392]`**, `Size = 1.5263`, `Refer = 52.6%`).
  - **`sd_age_class_gc_mcp`** achieves **`wCKD = 0.9373 [0.9125, 0.9635]`**, **`18–44 = 0.9429 [0.8762, 1.0000]`** (**point estimates** exceed `0.90` on all 5 evaluated groups, though the `18–44` Rao–Wu 95% CI lower bound dips below `0.90` due to calibration cell `ESS = 61.3`; conservative trade-off: `Size = 1.7316`, `Refer = 73.2%`).
- **Dev-Cal-Frozen Lab-Test Budget Triage (All thresholds & `α` frozen on `2013–18` dev-cal; zero blind-test leakage; per 1,000 US adults):**
  - At **`Budget_SCORED_ge_4`** (`cal 314.9 → blind ref 335.2 / 1,000`): `Tier_1B_Common10_LGBM` (`337.9/1k`, `ΔTests = +2.7 [−9.6, +15.2]`) misses **`33.2`** vs `43.9` CKD/1,000 (**`Δ = −10.7 [−14.6, −5.6]`**); `Tier_0_ZeroLab_LGBM` (`324.9/1k`, `ΔTests = −10.3`) misses **`37.4`** (**`Δ = −6.4 [−10.2, −2.2]`**).
  - At **`Budget_KDIGO_Rule`** (`cal 468.2 → blind ref 460.7 / 1,000`): `Tier_1B` shifts to `485.5/1k` (`ΔTests = +24.8 [+11.4, +38.6]`) and misses **`23.1`** vs `27.8` (**`Δ = −4.7 [−8.3, −1.1]`**); `Tier_0` (`471.4/1k`) misses **`23.6`** (`Δ = −4.1 [−8.0, −0.6]`). **`SD_GC_MCP_cal_alpha_0.430`** (`472.5/1k`) is strictly a **young-adult (`18–44`) safeguard**, trading higher overall misses (`39.9`, `Δ = +12.1 [+6.5, +17.9]`) to halve **`18–44` missed CKD (`36.2 → 17.8 / 1,000` young adults)**.
- **Dev-Cal-Frozen Sensitivity Matching — 10-Split Mean (Headline) & Canonical Seed-42 Audit (`p = 0.00399` is the `B = 500` `(k+1)/(B+1)` floor):**
  - *Cross-cycle shift note:* `2013–18 → 2021–23` conflates population change, lab/measurement change, and survey-weight change (`WTMEC2YR/3 → WTPH2YR`).
  - Matching `Mod_Partial_SCORED_ge_4` (`cal 0.6701 → blind ref 0.6872`): **10-split mean (`seeds 42..51`)** saves **`+53.4 ± 22.1 [+12.5, +80.6]` (`Tier_0`)** and **`+51.1 ± 17.1 [+19.2, +77.8]` (`Tier_1B`)** (positive in 10/10 splits; seed 42: `65.1` / `62.3`).
  - Matching `KDIGO_Guideline_Rule` (`cal 0.8311 → blind ref 0.8021`): **10-split mean** is **`+7.6 ± 25.0 [−40.8, +39.9]` (`Tier_0`)** and **`−2.4 ± 26.1 [−50.5, +30.4]` (`Tier_1B`)**. Seed 42 happened to be the **worst of 10 splits** on `KDIGO × Tier_1B` (`−50.5 [−65.2, −36.9]`, blind `ΔwSens = +0.0474` — extra tests capture more CKD cases, not a "loss").
- **Label-Efficient Local Threshold Recalibration (`NHANES 2021–23`, descriptive 20-split `[5th–95th pct]` spread vs 10-split static mean):**
  - At `KDIGO_Guideline_Rule` with **`n_local = 500`** disjoint patients: **`Tier_0`** aligns sensitivity (`ΔwSens = +0.0015`, `tests_saved = +29.4 [−107.4, +120.2] / 1k`, gain vs 10-split static **`+21.8`**); **`Tier_1B`** yields `ΔwSens = −0.0115`, **`tests_saved = +64.6 [−111.1, +158.1] / 1k`**, gain vs 10-split static **`+67.0`** *(honest variance note: local recalibration removes mean sensitivity overshoot, **but is substantially more variable than static thresholds at `n ≤ 500`** — `KDIGO × Tier_1B` `SD = 84.9` vs static `SD = 26.1`, `p05–p95` gain `[−108.7, +160.5]`; optimistic within-cycle simulation)*.

## Headline Milestone 8 Results — Core-5 Statistical Rigor (Audit-Clean; See `docs/CORE_5_PAPER_SAP_AND_TABLES.md`)

- **Post Hoc Primary Hypothesis Family (4 tests, Holm-Bonferroni, `(k+1)/(B+1)` p-value floor — zero `p=0.00000`):**
  - `H1` (`lgbm_j_platt` vs **recalibrated** `lgbm_j_ro_tl_platt`, primary **`ΔECE`** — zero outcome switching): **`ΔECE = −0.0022 [−0.0086, +0.0066]`**, **`p_raw = 0.76523, p_holm = 1.00000`** (**null after recalibration**: Platt rescues `RO+TL`'s calibration damage; uncalibrated `RO+TL` replication `ΔECE = −0.2152`; secondary `seed42 ΔAUC = +0.0046`, 10-seed mean `ΔAUC = +0.0024`).
  - `H2` (`NHANES 2013–18` vs `2017–18` scaling): **`ΔROC-AUC = +0.0059 [+0.0018, +0.0099]`**, **`p_raw = 0.00999, p_holm = 0.02997`**.
  - `H3` (`Tier_1B_LGBM` vs `Mod_Partial_SCORED_2007`, Rao–Wu `m_h−1=1`, `2×` rescaled, replicate post-stratified **`WTPH2YR` `253.64M`**): **`ΔwAUC = +0.0324 [+0.0174, +0.0446]`**, **`p_raw = 0.00399, p_holm = 0.01596`**.
  - `H4` (50-split cross-task transfer, US prevalent → UAE 9-yr incident, **Nadeau–Bengio corrected resampled t-test**, `df=49`): **`ΔROC-AUC = +0.0326 [−0.0778, +0.1430]`**, `t = 0.593`, **`p_raw = 0.55592, p_holm = 1.00000`** (**not statistically significant** after accounting for split overlap; `ΔBrier = −0.0292 [−0.0682, +0.0098]`, `p = 0.13877`).
- **Descriptive Subgroup Conformal Summary (no tautological nested-set p-value):** Exact finite-sample `age_class_gc_mcp` lifts `18–44` CKD coverage from `0.5670` → **`0.8965`** across 10 splits (`Size = 1.5914`, `Skip = 29.4%` vs legacy `0.9000 / 1.6058 / 28.1%`).
- **Per-Variant Conformal Calibration (Part D, 80/20 split):** `Default_RaceFree__GlobalPlatt_AgeClassGC` (`Size 1.5845, Refer 58.45%, WAge 0.848, WRace 0.849`) vs `RaceFree__AgeSexMultical_AgeClassGC` (`1.5794 / 57.94% / 0.832 / 0.844`) vs `RaceAware_Prob__RaceAgeMultical_AgeClassGC` (`1.5796 / 57.96% / 0.840 / 0.783` — **degrades worst-race coverage!**) vs `RaceAware_Conf__GlobalPlatt_MaxEnvelopeGC` (`1.7634 / 76.34% / 0.871 / 0.949`). **`Default_RaceFree__GlobalPlatt_AgeClassGC` remains the recommended deployable default.**
- **10-Seed Algorithmic/CV Stability (`seeds 42..51`; `subsample_freq=0`):** `lgbm_hij_platt` **`AUC 0.8027 ± 0.0003, PR 0.5035 ± 0.0010, ECE 0.0125 ± 0.0013, NB 0.0843 ± 0.0004`**.
- **CDC `WTPH2YR` Rao–Wu PSU-Cluster Bootstrap (500 reps, replicate post-stratification `232.27M → 253.64M`):**
  - `KDIGO_Guideline_Rule` (`60.2%` screened): **`24.0M [22.1, 25.9]`** (highest raw count because it flags the most adults).
  - `Tier_1B_matched_to_SCORED_ge_4` (`48.3%` screened): **`23.5M [21.7, 25.2]`** vs `Mod_Partial_SCORED_ge_4` (**`20.2M [18.5, 22.2]`**; paired `Δ = +3.26M [+1.70, +4.55]`, `p = 0.00399`).
  - `Tier_1B_Common10_LGBM_global` (`Bayes 5:1`): **`wAUC 0.8097 [0.7855, 0.8319]`**, `21.2M [19.5, 22.9]`.

## Headline Milestone 6 Results (See `docs/MILESTONE_6_FINAL_CONTRIBUTIONS.md`)

- **Joint Intersectional Conformal (`max_envelope_gc_mcp` / `hierarchical_eb_gc_mcp`):** Closes Age & Race coverage gaps simultaneously (`SimWorst`: **`0.565 → 0.883`**, `WorstRace`: **`0.950–0.951`**), at the explicit efficiency trade-off of wider sets (**LGBM `Size 1.769`, `17.8%` skip `{0}`, `76.9%` refer `{0,1}`**; **XGB `Size 1.781`, `16.2%` skip, `78.1%` refer**). `hierarchical_eb_gc_mcp` preserves tighter sets (`Size 1.633`, `26.6%` skip) while lifting the worst `Age × Race` cell from **`0.500 → 0.840`** (`XGBoost`). *(Disclosure: `race_class_gc_mcp`, `hierarchical_eb_gc_mcp`, `max_envelope_gc_mcp`, and `Tier0_Conformal_TwoStage` select quantiles using **race/ethnicity at inference** — race-conditional decisioning; use `age_class_gc_mcp` or `class_mondrian_cp` for race-free conformal inference.)*
- **Actionable Modifiable-Only Counterfactual Recourse:** With immutable `age, sex, DM, HTN` frozen, combined `BP (<130/80) + HbA1c (≤6.8%) + 10% Weight Loss` cuts mean CKD risk by **`−20.8%` relative** (`Δp = −0.0735`, **`−0.1066`** in high-risk) and reclassifies **`20.5%`** below Bayes 5:1.
- **Dual-Setting Health Economics (illustrative unit-cost scenarios; different weighting bases — NOT directly comparable across settings):**
  - **LMIC/Bangladesh (`$4` SCr+uACR, unweighted NHANES sample; zero Bangladeshi patient data — illustrative Bangladesh lab prices applied to US NHANES prevalence/`KIQ022`):** **`Tier0_ZeroLab_Bayes5`** cuts cost per new undiagnosed CKD case to **`$13.73` vs `$26.96`** universal (**`60.6%` saved**).
  - **US CMS Medicare (`$24` SCr+uACR, CDC `WTPH2YR` phlebotomy weight):** **`Tier0_ZeroLab_Bayes5`** yields **`$82.22` vs `$196.26`** universal (**`70.7%` saved**), and `Tier0_ZeroLab_Bayes10` detects **`84.1%`** of undiagnosed CKD at **`$112.36 / case`** (`51.8%` saved).
- **10-Bin Murphy (1973) Brier Decomposition (binned approximation; intra-bin gap `+0.00026` to `+0.00313`):** `xgb__ro_tl` (`0.07292`) and `xgb__smote` (`0.04440`) massively inflate **Reliability error** vs calibrated models (`0.00019–0.00024`), while `lgbm__Tier_2B_RoutineNoRenal` achieves peak **Resolution (`0.03196`)**. (Tiny differences between `0.00019` and `0.00024` are within binning noise and not ranked as meaningful wins.)

## Headline Milestone 5 Results & 2023–2026 Literature Comparison (See `docs/LITERATURE_COMPARISON_AND_MILESTONE_5.md`)

- **EKFC 2021 & Age-Adapted Sensitivity (`MERWACS` comparison):** Under `EKFC 2021` (`<60`), `LightGBM` hits **`AUC 0.8205 / PR 0.5794` (`ECE 0.0110`)**. Under the harder `Age-Adapted` endpoint (`<75/<60/<45`), `LightGBM` hits **`AUC 0.7492`** (vs `MERWACS`'s `0.68–0.73` external KNHANES) and cuts `Age Sensitivity Gap` to `0.623`.
- **2025–2026 Non-Renal Metabolic Surrogate Ladder:** Adding `WHtR`, `pulse_pressure`, `serum_uric_acid_mgdl`, `serum_glucose_mgdl`, and `serum_albumin_gdl` (zero renal markers) jumps blind `NHANES 2021–2023` **`XGBoost` to `AUC 0.8147 / PR 0.5562`** (`Tier_2A`: `PR 0.5578`, +5.42 pp PR-AUC), with **`serum_uric_acid_mgdl` ranking #2 overall in TreeSHAP** (`0.2585`, above HTN history, hemoglobin, and HbA1c).
- **Shift-Adaptive Conformal Prediction (Cross-Task & Abrupt Shift; Eniolade May 2026 `arXiv:2605.21566`):**
  - On cross-task transfer **US prevalent CKD 3–5 → UAE Tawam 9-year incident CKD 3–5** (ZERO Tawam labels; 5-fold cross-fitted domain-classifier weights, `ESS = 1,118.3 / 3,149`), **class-conditional Mondrian splitting** itself prevents the marginal CP collapse (`Cov1 = 0.0000 → 0.9107` unweighted). Density-ratio **`weighted_us_mondrian_cp`** gives **`Cov1 = 0.8929`** (slightly *below* unweighted `0.9107`), while raising marginal coverage (`0.9084 → 0.9430`), `Cov0` (`0.9080 → 0.9494`), and safe rule-out (`49.5% → 56.0%`). *(Caveat: weighted CP assumes invariant `P(Y|X)`, which fails by construction under prevalent-to-incident transfer — treat as an empirical stress check, not a theoretical guarantee.)*
  - Under an abrupt referral-clinic shock (`prev 7.5% → 25.2%`), reporting **all** baselines side by side: `static_marginal` (`P2=0.873, P2_CKD=0.531, WorstWin=0.828`), **`static_mondrian` (`P2=0.880, P2_CKD=0.996, WorstWin=0.852`)**, `aci_marginal_g0.005` (`P2=0.887, P2_CKD=0.590, WorstWin=0.752`), `aci_marginal_g0.02` (`P2=0.897, P2_CKD=0.619, WorstWin=0.848`), and `aci_class_conditional_g0.02` (`P2=0.899, P2_CKD=0.914, WorstWin=0.828`). Notice `static_mondrian` already achieves the highest `P2_CKD` and `WorstWin`, while ACI tracks closer to the 90% nominal marginal target.

## Headline Milestone 4 Results (See `docs/MILESTONE_4_CLINICAL_TRANSLATION.md`)

- **Outperforms Modified Partial `Mod_Partial_SCORED_2007` Across 3 Endpoints (`exp8` descriptive deltas; `H3` `ckd_kdigo` post-stratified `WTPH2YR` `p_holm = 0.01596`):** Note that our NHANES implementation (`Mod_Partial_SCORED_2007` key) is a **modified partial non-renal proxy omitting proteinuria/uACR (to avoid leakage) and PVD (unavailable in NHANES)**; original SCORED was developed for `eGFR < 60`, not albuminuria-inclusive KDIGO CKD. On blind `NHANES 2021–2023`, `Tier_0_ZeroLab_LGBM` ($0 lab) beats this proxy by **`+0.0290` AUC** (`0.7978` vs `0.7688`, `PR +7.42 pp`), `Tier_1B_Common10_LGBM` by **`+0.0345` AUC**, and `Tier_1C_CBC_LGBM` by **`+0.0363` AUC** (`ckd_kdigo_high_risk`: **`0.8701`**, `cNRI = +0.388`).
- **CDC Survey-Weighted US Projections (`WTPH2YR`, `232.3M` US adults complete-case; `253.6M` post-stratified in M8):** **`27.5M (87.1%)`** of **`32.5M`** US CKD adults are unaware. Weighted `Tier_1B_race_age_mc` reaches **AUC `0.8124`** (`PR 0.4874`). At the exact `48.3%` workload of `Mod_Partial_SCORED_ge_4`, our model detects **`660` vs `611`** undiagnosed CKD cases (**`21.4M` vs `18.4M` raw `WTPH2YR`**; **`23.5M` vs `20.2M` post-stratified**).
- **Group-Conditional Conformal (`age_class_gc_mcp` / `race_class_gc_mcp`):** Fixes young-adult (`18–44`) CKD under-coverage from **`0.565 → 0.904`** (LGBM) and **`0.609 → 0.913`** (XGB); `race_class_gc_mcp` *(requires race at inference)* lifts worst-race CKD coverage from **`0.854 → 0.912`** / **`0.872 → 0.917`**.
- **9-Year UAE Tawam Survival Transfer (`transfer_cox_ph`):** 20-split C-index **`0.8022 ± 0.017`** (`5-yr IPCW AUC 0.8321`), beating both zero-shot (`0.7682`) and Tawam-only Cox (`0.7951`). 5-fold OOF **C-index `0.8203`**, **log-rank `χ² = 61.09`, `p = 5.42 × 10⁻¹⁴`** (Low **`0.6%`** vs High **`26.8%`**).
- **Multi-Task Dual-Head Screening (`DualHeadTabResNet`):** Tops `ckd_stage35` (**`AUC 0.8627, PR 0.3741, ECE 0.0049`**) and `ckd_kdigo_high_risk` (**`AUC 0.8656`**), and routes first confirmatory lab test (`Creatinine/eGFR` vs `Urine ACR`) at **`BAcc = 71.9%`** *(conditional on exclusive true CKD positives only; does not evaluate false-positive routing)*.
- **Deployable Triage Engine (`253.0 KB`):** Self-contained `CKDTriageEngine` combining calibrated risk, shrunk multicalibration, 90% GC-MCP set, phenotype routing, and local `TreeSHAP`.

## Headline Milestone 3 Results (See `docs/MILESTONE_3_ADVANCED_EXTENSIONS.md`)

- **Multi-Cycle Scaling (`21,261` US adults, 0 pairwise `SEQN` overlap):** Pooling `2013–2018` (`n=15,745`) lifts blind `NHANES 2021–2023` `LightGBM` ROC-AUC from **`0.7973 → 0.8033`** (`p_holm = 0.048`), Brier **`0.1135 → 0.1123`** (`p_holm = 0.048`), and cuts ECE by **33%** (`0.0198 → 0.0132`).
- **Race-Aware Post-Hoc Multicalibration Remediation:** Race-free modeling alone leaves **`−4.45%`** Non-Hispanic Black under-prediction; shrunk **`race_age_multical`** (race-free base model + **race-aware post-hoc recalibration requiring race/ethnicity at inference**) cuts `Max Race |CITL|` by **55–56%** (`0.0445 → 0.0198`), `|NH Black CITL|` by **`−0.0247` (`p = 0.024`)**, and *improves* overall ECE (`0.0132 → 0.0118`). When race cannot be used at inference, `age_sex_multical` stays strictly race-free. Age-stratified thresholds collapse the `65+ vs 18–44` sensitivity gap **`0.718 → 0.091`**.
- **Undiagnosed CKD Yield (`KIQ022`):** **`85.6%`** of CKD cases (`786/918`; **`96.1%`** of albuminuria-only) are unaware. Our model flags **`77.9%`** of undiagnosed CKD at Bayes 5:1 (`NNS = 3.4` tests per new case) and **`88.3%`** at Bayes 10:1 (`NNS = 4.4`).
- **Mondrian Split Conformal Selective Referral:** **Observed** ≥90% CKD coverage (`0.9187–0.9271`, 90% nominal target; formal finite-sample guarantee does *not* hold under temporal shift) on blind `NHANES 2021–2023`. `lgbm__raw_platt` rules out **`31.1%`** of patients (`{0}`, `NPV = 0.956`) and sharpens set size vs `SMOTE`/`RO+TL` — while uncovering a new gap: `18–44` CKD subgroup coverage drops to **`0.5826`**.
- **Deep Tabular, Stacking & Cost Ladder:** PyTorch `TabResNet` (`0.7982`) and `Mini-FT-Transformer` (`0.7988`) beat `LogReg` (`0.7837`); `calibrated_stack_ensemble` reaches top **PR-AUC `0.5050`**. Zero-Lab (`8` features, $0 lab) keeps **99.5%** of lipid+HbA1c AUC (`0.7987`), while `+CBC Hemoglobin` reaches **AUC `0.8054` / PR-AUC `0.5140`** (`p_holm = 0.024`).
- **Sample Efficiency & Stress Tests:** At `n_adapt = 25` UAE Tawam patients, `regularized_stacking_transfer` achieves higher point AUC than `Mumu RO+TL` retraining (**`0.7827` vs `0.6421`**, +14.1 pp) and **5× lower ECE** (`0.0470` vs `0.2374`; descriptive — see M8 Nadeau–Bengio test on 50 splits). `xgb_mice_ind` retains **AUC `0.7986`** even at **100%** simultaneous `hba1c` + `total_chol_mmol` missingness.

## Headline Milestone 2 Results (See `docs/MILESTONE_2_METHODOLOGY_AND_RESULTS.md`)

- **Experiment 1 (NHANES 2017–18 → 2021–23, n=5,516, 10 non-renal features):**
  - `lgbm__raw_isotonic`: **ROC-AUC `0.8003`**, **PR-AUC `0.4967`**, **Brier `0.1130`**, **ECE `0.0166`**.
  - `xgb__raw_platt` (OOF-selected): **ROC-AUC `0.7997`** vs `xgb__smote` (`0.7895`, `p_holm < 0.002`) and `xgb__ro_tl` (`0.7956`, `p_holm = 0.02400`).
  - At the clinical **Bayes 5:1 threshold (`p = 0.1667`)**: `xgb__raw_platt` achieves **BAcc `0.7437`** (`Sen 0.722 / Spe 0.765`), whereas uncalibrated `xgb__ro_tl` collapses to **BAcc `0.5636`** (`Sen 0.967 / Spe 0.160`).
- **Experiment 2 (Cross-Task Transfer: US Prevalent CKD → UAE Tawam 9-Year Incident CKD Stage 3–5, 20 repeated 20/80 splits):**
  - `regularized_stacking_transfer` (`lgbm`): **ROC-AUC `0.8222 ± 0.015`**, **PR-AUC `0.3628 ± 0.031`**, **Brier `0.0871`**, **ECE `0.0342`** (vs `zero_shot_source` `0.7585`, and `Mumu RO+TL` retraining `0.7947`, `ECE 0.0884`). *(Note: overlapping-split Wilcoxon tests in `exp2` overstate significance; under the proper 50-split **Nadeau–Bengio corrected t-test** in Milestone 8, `ΔAUC = +0.0326`, **`p = 0.55592`**, not significant.)*
- **Experiment 3 (XAI Stability & Fairness Audit):**
  - `raw` LightGBM achieves **SHAP Spearman ρ `0.9025`** & **Top-5 Jaccard `0.8102`** vs `smote` (`0.8432`, Top-5 Jaccard **`0.6877`**).
  - Cross-cohort SHAP rank agreement (10 features, same fitted model — modest sanity check): `NHANES_J vs NHANES_L` = **`1.0000`**, `NHANES_J vs UAE Tawam` = **`0.9758`**.
  - Fairness audit flags `Non-Hispanic Black` under-prediction (`CITL = -0.0500`, `ECE = 0.0643`) and `18–44` low sensitivity (`0.226`) under a single global threshold.

## Key Milestone 1 Results (See `docs/MILESTONE_1_GAP_VERIFICATION.md`)

1. **Majority-Class Accuracy Trap (Mumu et al. 2026):** `1372 / 1494 = 91.83%` trivial baseline vs `91.97%` reported accuracy (+0.14 pp, with only `5.74%` specificity). Also **14 / 29** columns in UCI-857 are pre-discretized interval strings.
2. **Circular Label Leakage:** Adding `serum_creatinine_mgdl` on NHANES 2017–18 → 2021–23 inflates PR-AUC from **`0.4930` → `0.7405`** (+24.75 pp) and ROC-AUC from **`0.7991` → `0.8691`**.
3. **Calibration Destruction by Resampling:** On NHANES 2017–18 → 2021–23 (`XGBoost`), **`SMOTE` increases ECE 13.3×** (`0.0143` → `0.1901`) and **`RO+TL` increases ECE 16.0×** (`0.0143` → `0.2285`) while *hurting* ROC-AUC (`0.7991` → `0.7895` / `0.7956`) and PR-AUC! Even `class_weighted` degrades ECE to `0.2262`. Training on natural prevalence + post-hoc calibration + cost-sensitive thresholding (Milestone 2) solves this directly.
4. **Severe Geographic/Clinical Distribution Shift:** NHANES 2017–18 → UAE Tawam shows `PSI > 0.25` on **6 of 10** Tier-1 features (`hba1c` PSI = `0.559`, `age` PSI = `0.519`, `diabetes_hx` PSI = `0.414`, `hypertension_hx` PSI = `0.411`, `smoking_hx` PSI = `0.337`, `sbp` PSI = `0.278`).

## Repository Origin
Synced on branch `main` at [Jahid-kuet/ckd-calibrated-cross-cohort](https://github.com/Jahid-kuet/ckd-calibrated-cross-cohort).
