# Milestone 10 — Linked Mortality Validation, Competing Risks, 10-Split Rolling Audit & Non-US LMIC External Validation

> **Auto-generated directly from** `results/exp19_mortality_and_rolling_audit.json` and `results/exp20_iraq_external_validation.json` by `src/exp20_iraq_lmic_external_validation.py`. All models are **strictly race-free at inference** with zero test-set leakage. *(Updated in Milestone 11 with survey-weighted Cox + Fine–Gray competing risks, full-design domain PSU bootstrap, incremental-beyond-age C-index, 10-split rolling audit, and 5-fold Cross-Conformal / CV+.)*

## 1. CDC/NCHS Public-Use Linked Mortality Validation (`NHANES 2013–2018` → 2019 NDI Cutoff)

Linked **`n = 15,697`** eligible adults (**`683`** all-cause deaths, **`184`** heart-disease deaths [`UCOD 001`], **`208`** combined heart+stroke [`UCOD 001+005`], `15` diabetes [`007`, non-CKD=`3`], `12` kidney [`009`, non-CKD=`1`]; median follow-up **`47.0` months**; `4` zero-month exam deaths clamped to `0.5/12` yr). Composite **`cohort × sdmvstra`** yields **`45` unique strata** (`0` raw `sdmvstra` cross-cycle overlaps verified). All **Rao–Wu (`m_h − 1`, rescaled) PSU-cluster bootstrap replicates (`B=300`, floor `p=0.00664`)** are drawn on the **full design** and restricted to each domain **inside** every replicate.

### 1.1 Cardiometabolic Risk Enrichment of Screen-Positive Non-CKD Adults (`Tier_1B_Common10_LGBM`, Bayes 5:1 = `0.1667`)

| Group | `n` | All-Cause | Heart (`001`) | Heart+Stroke (`001+005`) | Crude / 1k-py | Weighted / 1k-py | 5-Yr Wtd KM Mortality |
|---|---:|---:|---:|---:|---:|---:|---:|
| `TN_NonCKD_ScreenNeg` | 9,767 | 93 | 13 | 15 | 2.33 | 2.34 | 1.17% |
| `FP_NonCKD_ScreenPos` | 3,228 | 222 | 40 | 51 | 18.17 | 17.07 | 8.74% |
| `FN_CKD_ScreenNeg` | 792 | 21 | 7 | 7 | 6.53 | 4.63 | 2.29% |
| `TP_CKD_ScreenPos` | 1,910 | 347 | 124 | 135 | 51.64 | 49.05 | 22.65% |

### 1.2 Survey-Weighted Cox PH vs Unweighted Sensitivity vs Fine–Gray Competing-Risk sHR (`Tier_1B`, FP vs TN)

| Endpoint | Estimator | Adjustment | HR / sHR [Full-Design PSU 95% CI] | `p` (`B=300` floor `0.00664`) |
|---|---|---|---:|---:|
| `All_Cause` | `Cox_SurveyWeighted` | `Age+Sex+Cycle` | **2.535 [1.646, 4.217]** | `0.00664` |
| `All_Cause` | `Cox_SurveyWeighted` | `Full_Cardiometabolic` | **2.429 [1.428, 4.412]** | `0.00664` |
| `All_Cause` | `Cox_Unweighted_Sens` | `Age+Sex+Cycle` | **2.156 [1.602, 2.985]** | `0.00664` |
| `All_Cause` | `Cox_Unweighted_Sens` | `Full_Cardiometabolic` | **2.111 [1.500, 2.904]** | `0.00664` |
| `Heart_001` | `CauseSpecific_Cox_Wtd` | `Age+Sex+Cycle` | **1.246 [0.381, 8.625]** | `0.80399` |
| `Heart_001` | `CauseSpecific_Cox_Wtd` | `Full_Cardiometabolic` | **0.987 [0.367, 5.016]** | `0.94352` |
| `Heart_001` | `FineGray_sHR_Wtd` | `Age+Sex+Cycle` | **1.222 [0.374, 8.690]** | `0.82392` |
| `Heart_001` | `FineGray_sHR_Wtd` | `Full_Cardiometabolic` | **0.963 [0.363, 4.929]** | `0.89037` |
| `CVD_001_005` | `CauseSpecific_Cox_Wtd` | `Age+Sex+Cycle` | **1.405 [0.534, 7.702]** | `0.59801` |
| `CVD_001_005` | `CauseSpecific_Cox_Wtd` | `Full_Cardiometabolic` | **1.171 [0.432, 4.890]** | `0.83056` |
| `CVD_001_005` | `FineGray_sHR_Wtd` | `Age+Sex+Cycle` | **1.384 [0.523, 7.632]** | `0.60465` |
| `CVD_001_005` | `FineGray_sHR_Wtd` | `Full_Cardiometabolic` | **1.146 [0.427, 4.763]** | `0.85050` |

*(Honest interpretation: even after full cardiometabolic adjustment [`+DM, HTN, smoking, BMI`], screen-positive non-CKD adults show survey-weighted all-cause `aHR = 2.429 [1.428, 4.412]` — a **cardiometabolic risk-enriched group**, NOT a CKD-specific causal effect. `UCOD 007` [`15`] and `009` [`12`] remain descriptive counts only due to sparse events. Caveats: Fine–Gray uses pooled censoring KM `G(t)` across H/I/J despite shorter `J` follow-up; unweighted Cox sensitivity draws Rao–Wu PSUs without weight rescaling [`~√2` conservative CI].)*

### 1.3 Real-World Mortality Safety of Conformal `{0}` Skip-Lab Triage (`SD-GC-MCP` OOF)

| Conformal Set | `n` (% Cohort) | All-Cause | Heart (`001`) | Heart+Stroke (`001+005`) | Weighted / 1k-py | 5-Yr Wtd KM Mortality |
|---|---:|---:|---:|---:|---:|---:|
| `Skip_{0}` | 2,198 (14.0%) | 41 | 4 | 6 | 3.47 | 1.87% |
| `Refer_{0,1}` | 11,058 (70.5%) | 400 | 107 | 121 | 7.58 | 3.82% |
| `Priority_{1}` | 2,441 (15.6%) | 242 | 73 | 81 | 24.12 | 11.68% |

- **Primary conformal-safety inference (survey-weighted age+sex+cycle-adjusted Cox HR vs `Skip_{0}`, full-design PSU 95% CIs):** **`Refer_{0,1}` `aHR = 1.829 [1.287, 2.870]`**, **`Priority_{1}` `aHR = 3.755 [2.656, 5.487]`** (Heart `001` Fine–Gray **`sHR = 16.043 [8.237, 34.504]`** / **`28.984 [13.967, 61.350]`**). *(Note: unweighted Mantel–Haenszel log-rank `χ² = 263.97` ignores survey weights and age confounding — not used as primary evidence.)*

### 1.4 Hard-Outcome Mortality Discrimination (Full-Design PSU CIs + Holm Correction)

*Note: `Simple_AgeSexDMHTN_LogReg_OOF` is trained on **`ckd_kdigo`** (NOT mortality), matching the training target of `Tier_0` and `Tier_1B`. On all-cause mortality, **`Age_Only` matches the CKD-trained ML scores** — do not claim ML beats age for mortality prognosis.*

| Subset | Outcome | Model | C-Index [95% PSU CI] | `ΔC` vs Age-Only | `ΔC` vs Partial SCORED [95% CI] | `p_holm` (vs SCORED) |
|---|---|---|---:|---:|---:|---:|
| `All_Eligible_Adults` | `All_Cause_Mortality` | `Age_Only` | 0.8203 [0.8038, 0.8342] | ref | +0.0101 [+0.0003, +0.0182] | — |
| `All_Eligible_Adults` | `All_Cause_Mortality` | `Simple_AgeSexDMHTN_LogReg_OOF` | 0.8026 [0.7878, 0.8170] | -0.0177 | -0.0075 [-0.0131, -0.0012] | — |
| `All_Eligible_Adults` | `All_Cause_Mortality` | `Mod_Partial_SCORED_2007` | 0.8101 [0.7944, 0.8261] | -0.0101 | ref | — |
| `All_Eligible_Adults` | `All_Cause_Mortality` | `Tier_0_ZeroLab_LGBM` | 0.8203 [0.8057, 0.8341] | -0.0000 | +0.0101 [+0.0009, +0.0184] | `0.33220` |
| `All_Eligible_Adults` | `All_Cause_Mortality` | `Tier_1B_Common10_LGBM` | 0.8191 [0.8039, 0.8344] | -0.0011 | +0.0090 [-0.0016, +0.0199] | `1.00000` |
| `All_Eligible_Adults` | `Heart_Disease_UCOD001` | `Age_Only` | 0.8631 [0.8371, 0.8870] | ref | -0.0054 [-0.0241, +0.0115] | — |
| `All_Eligible_Adults` | `Heart_Disease_UCOD001` | `Simple_AgeSexDMHTN_LogReg_OOF` | 0.8536 [0.8268, 0.8781] | -0.0095 | -0.0149 [-0.0289, -0.0025] | — |
| `All_Eligible_Adults` | `Heart_Disease_UCOD001` | `Mod_Partial_SCORED_2007` | 0.8685 [0.8399, 0.8977] | +0.0054 | ref | — |
| `All_Eligible_Adults` | `Heart_Disease_UCOD001` | `Tier_0_ZeroLab_LGBM` | 0.8694 [0.8431, 0.8950] | +0.0063 | +0.0009 [-0.0170, +0.0175] | `1.00000` |
| `All_Eligible_Adults` | `Heart_Disease_UCOD001` | `Tier_1B_Common10_LGBM` | 0.8699 [0.8413, 0.8952] | +0.0068 | +0.0014 [-0.0175, +0.0186] | `1.00000` |
| `All_Eligible_Adults` | `Combined_CVD_001_005` | `Age_Only` | 0.8664 [0.8410, 0.8879] | ref | -0.0003 [-0.0184, +0.0152] | — |
| `All_Eligible_Adults` | `Combined_CVD_001_005` | `Simple_AgeSexDMHTN_LogReg_OOF` | 0.8512 [0.8257, 0.8722] | -0.0152 | -0.0155 [-0.0280, -0.0044] | — |
| `All_Eligible_Adults` | `Combined_CVD_001_005` | `Mod_Partial_SCORED_2007` | 0.8667 [0.8415, 0.8926] | +0.0003 | ref | — |
| `All_Eligible_Adults` | `Combined_CVD_001_005` | `Tier_0_ZeroLab_LGBM` | 0.8683 [0.8427, 0.8911] | +0.0018 | +0.0016 [-0.0135, +0.0165] | `1.00000` |
| `All_Eligible_Adults` | `Combined_CVD_001_005` | `Tier_1B_Common10_LGBM` | 0.8682 [0.8426, 0.8917] | +0.0018 | +0.0015 [-0.0153, +0.0177] | `1.00000` |
| `Undiagnosed_CKD_KIQ022` | `All_Cause_Mortality` | `Age_Only` | 0.7330 [0.7044, 0.7553] | ref | +0.0248 [+0.0020, +0.0499] | — |
| `Undiagnosed_CKD_KIQ022` | `All_Cause_Mortality` | `Simple_AgeSexDMHTN_LogReg_OOF` | 0.6809 [0.6508, 0.7126] | -0.0521 | -0.0273 [-0.0448, -0.0105] | — |
| `Undiagnosed_CKD_KIQ022` | `All_Cause_Mortality` | `Mod_Partial_SCORED_2007` | 0.7082 [0.6779, 0.7379] | -0.0248 | ref | — |
| `Undiagnosed_CKD_KIQ022` | `All_Cause_Mortality` | `Tier_0_ZeroLab_LGBM` | 0.7148 [0.6867, 0.7411] | -0.0182 | +0.0066 [-0.0140, +0.0292] | `1.00000` |
| `Undiagnosed_CKD_KIQ022` | `All_Cause_Mortality` | `Tier_1B_Common10_LGBM` | 0.7054 [0.6794, 0.7315] | -0.0276 | -0.0029 [-0.0226, +0.0185] | `1.00000` |
| `Baseline_NonCKD` | `All_Cause_Mortality` | `Age_Only` | 0.7846 [0.7568, 0.8091] | ref | +0.0215 [+0.0063, +0.0339] | — |
| `Baseline_NonCKD` | `All_Cause_Mortality` | `Simple_AgeSexDMHTN_LogReg_OOF` | 0.7634 [0.7360, 0.7888] | -0.0212 | +0.0003 [-0.0088, +0.0087] | — |
| `Baseline_NonCKD` | `All_Cause_Mortality` | `Mod_Partial_SCORED_2007` | 0.7632 [0.7318, 0.7913] | -0.0215 | ref | — |
| `Baseline_NonCKD` | `All_Cause_Mortality` | `Tier_0_ZeroLab_LGBM` | 0.7719 [0.7424, 0.8041] | -0.0127 | +0.0088 [-0.0058, +0.0223] | `1.00000` |
| `Baseline_NonCKD` | `All_Cause_Mortality` | `Tier_1B_Common10_LGBM` | 0.7749 [0.7475, 0.8069] | -0.0098 | +0.0117 [-0.0050, +0.0279] | `1.00000` |

### 1.5 Age-Stratified & Incremental 5-Fold OOF `Cox(Age + ML)` Beyond Age (`B = 2,000` Full-Design PSU CIs)

| Analysis | Outcome | Model | C-Index [95% PSU CI] | `ΔC` vs Ref [95% CI] | `p_holm` |
|---|---|---|---:|---:|---:|
| `Age_Stratified_CIndex` | `All_Cause_Mortality` | `Simple_AgeSexDMHTN_LogReg_OOF` | 0.5797 [0.5497, 0.6120] | -0.0122 [-0.0343, +0.0090] | — |
| `Age_Stratified_CIndex` | `All_Cause_Mortality` | `Mod_Partial_SCORED_2007` | 0.5919 [0.5602, 0.6272] | ref | — |
| `Age_Stratified_CIndex` | `All_Cause_Mortality` | `Tier_0_ZeroLab_LGBM` | 0.6108 [0.5760, 0.6465] | +0.0189 [-0.0061, +0.0422] | — |
| `Age_Stratified_CIndex` | `All_Cause_Mortality` | `Tier_1B_Common10_LGBM` | 0.6175 [0.5802, 0.6539] | +0.0256 [-0.0014, +0.0504] | — |
| `Age_Stratified_CIndex` | `Heart_Disease_UCOD001` | `Simple_AgeSexDMHTN_LogReg_OOF` | 0.6359 [0.5757, 0.6923] | -0.0358 [-0.0843, +0.0057] | — |
| `Age_Stratified_CIndex` | `Heart_Disease_UCOD001` | `Mod_Partial_SCORED_2007` | 0.6718 [0.6183, 0.7250] | ref | — |
| `Age_Stratified_CIndex` | `Heart_Disease_UCOD001` | `Tier_0_ZeroLab_LGBM` | 0.6687 [0.6213, 0.7128] | -0.0030 [-0.0457, +0.0355] | — |
| `Age_Stratified_CIndex` | `Heart_Disease_UCOD001` | `Tier_1B_Common10_LGBM` | 0.6760 [0.6252, 0.7229] | +0.0043 [-0.0388, +0.0429] | — |
| `Age_Stratified_CIndex` | `Combined_CVD_001_005` | `Simple_AgeSexDMHTN_LogReg_OOF` | 0.6177 [0.5619, 0.6709] | -0.0411 [-0.0884, +0.0022] | — |
| `Age_Stratified_CIndex` | `Combined_CVD_001_005` | `Mod_Partial_SCORED_2007` | 0.6588 [0.6113, 0.7067] | ref | — |
| `Age_Stratified_CIndex` | `Combined_CVD_001_005` | `Tier_0_ZeroLab_LGBM` | 0.6537 [0.6117, 0.6935] | -0.0052 [-0.0429, +0.0308] | — |
| `Age_Stratified_CIndex` | `Combined_CVD_001_005` | `Tier_1B_Common10_LGBM` | 0.6603 [0.6138, 0.7041] | +0.0014 [-0.0391, +0.0374] | — |
| `Incremental_Cox_Beyond_Age_OOF` | `All_Cause_Mortality` | `Cox_Age_Only` | 0.8185 [0.8017, 0.8351] | ref | — |
| `Incremental_Cox_Beyond_Age_OOF` | `All_Cause_Mortality` | `Cox_Age_plus_SCORED` | 0.8248 [0.8085, 0.8413] | +0.0063 [+0.0013, +0.0114] | `0.01000` |
| `Incremental_Cox_Beyond_Age_OOF` | `All_Cause_Mortality` | `Cox_Age_plus_Tier0_Logit` | 0.8297 [0.8149, 0.8441] | +0.0112 [+0.0052, +0.0175] | `0.00900` |
| `Incremental_Cox_Beyond_Age_OOF` | `All_Cause_Mortality` | `Cox_Age_plus_Tier1B_Logit` | 0.8298 [0.8151, 0.8442] | +0.0113 [+0.0049, +0.0179] | `0.00900` |
| `Incremental_Cox_Beyond_Age_OOF` | `Heart_Disease_UCOD001` | `Cox_Age_Only` | 0.8601 [0.8348, 0.8821] | ref | — |
| `Incremental_Cox_Beyond_Age_OOF` | `Heart_Disease_UCOD001` | `Cox_Age_plus_SCORED` | 0.8794 [0.8555, 0.9019] | +0.0194 [+0.0085, +0.0306] | `0.00900` |
| `Incremental_Cox_Beyond_Age_OOF` | `Heart_Disease_UCOD001` | `Cox_Age_plus_Tier0_Logit` | 0.8785 [0.8544, 0.9000] | +0.0184 [+0.0105, +0.0267] | `0.00900` |
| `Incremental_Cox_Beyond_Age_OOF` | `Heart_Disease_UCOD001` | `Cox_Age_plus_Tier1B_Logit` | 0.8797 [0.8559, 0.9015] | +0.0197 [+0.0104, +0.0293] | `0.00900` |
| `Incremental_Cox_Beyond_Age_OOF` | `Combined_CVD_001_005` | `Cox_Age_Only` | 0.8629 [0.8386, 0.8848] | ref | — |
| `Incremental_Cox_Beyond_Age_OOF` | `Combined_CVD_001_005` | `Cox_Age_plus_SCORED` | 0.8784 [0.8557, 0.8987] | +0.0154 [+0.0066, +0.0251] | `0.00900` |
| `Incremental_Cox_Beyond_Age_OOF` | `Combined_CVD_001_005` | `Cox_Age_plus_Tier0_Logit` | 0.8778 [0.8549, 0.8980] | +0.0148 [+0.0079, +0.0222] | `0.00900` |
| `Incremental_Cox_Beyond_Age_OOF` | `Combined_CVD_001_005` | `Cox_Age_plus_Tier1B_Logit` | 0.8787 [0.8554, 0.9002] | +0.0158 [+0.0081, +0.0244] | `0.00900` |

## 2. 10-Split Prospective-Style Rolling Cycle-by-Cycle Audit (`H → I → J → L`, `seeds 42..51`)

Reports **10-split mean ± SD** across dev-cal splits alongside canonical **`seed 42`** in parentheses (`Step3` canonical seed 42 was previously the worst of 10 splits on `KDIGO ΔwSens`!):

| Transition | Weight Regime | Blind AUC (10-sp) | ECE (10-sp) | KDIGO `ΔwSens` (mean ± SD; s42) | KDIGO Saved / 1k (mean ± SD; s42) | SCORED `ΔwSens` (mean ± SD; s42) |
|---|---|---:|---:|---:|---:|---:|
| `Step1_H_to_I` | WTMEC2YR->WTMEC2YR (same design) | 0.7983 ± 0.0015 | 0.0178 ± 0.0017 | -0.0006 ± 0.0158 (`+0.0126`) | +15.3 ± 22.7 (`-9.9`) | +0.0169 ± 0.0302 (`+0.0517`) |
| `Step2_HI_to_J` | WTMEC2YR/2->WTMEC2YR (same design) | 0.7939 ± 0.0010 | 0.0097 ± 0.0017 | +0.0028 ± 0.0129 (`+0.0113`) | +6.6 ± 24.9 (`+3.5`) | +0.0077 ± 0.0243 (`+0.0222`) |
| `Step3_HIJ_to_L` | WTMEC2YR/3->WTPH2YR (post-COVID shift) | 0.8016 ± 0.0013 | 0.0150 ± 0.0018 | +0.0304 ± 0.0144 (`+0.0474`) | -2.4 ± 26.1 (`-50.5`) | +0.0223 ± 0.0157 (`+0.0155`) |

![Linked Mortality Validation & Rolling Cycle-by-Cycle Audit](../figures/fig24_mortality_and_rolling_audit.png)

## 3. Non-US LMIC External Validation — Basrah, Southern Iraq T2DM-CKD (`Alidrisi 2025`, `n = 1,779`)

Real single-center tertiary **T2DM** hospital cohort (not general LMIC population) with **both continuous serum creatinine (`CKD-EPI 2021`) and urine ACR** (`ckd_kdigo`: **`871` / `1779` = `49.0%`**; `ckd_stage35`: `204` = `11.5%`; `albuminuria`: `807` = `45.4%`). `hypertension_hx` and `smoking_hx` are unmeasured (`NaN`, never fabricated); `3` anomalous cholesterol entries `<= 20` were set to `NaN`.

### 3.1 Zero-Shot Cross-Country Transportability (`ckd_kdigo`, 1,000 Stratified Bootstrap CIs)

| Model (Trained Only on US NHANES 2013–18) | ROC-AUC [95% CI] | PR-AUC | Brier | ECE (10q) | CITL | `ΔAUC` vs Partial SCORED Proxy |
|---|---:|---:|---:|---:|---:|---:|
| `NHANES_Tier1B_10feat_ZeroShot` | 0.6528 [0.6260, 0.6790] | 0.6384 | 0.2393 | 0.0813 | -0.0357 | +0.0559 [+0.0228, +0.0887] |
| `NHANES_Shared8_LGBM_ZeroShot` | 0.6591 [0.6334, 0.6858] | 0.6383 | 0.2365 | 0.0656 | +0.0126 | +0.0622 [+0.0298, +0.0931] |
| `NHANES_Shared8_DMOnly_ZeroShot` | 0.6532 [0.6267, 0.6802] | 0.6282 | 0.2359 | 0.0511 | -0.0228 | +0.0563 [+0.0251, +0.0864] |
| `NHANES_ZeroLab_Shared6_ZeroShot` | 0.6451 [0.6200, 0.6716] | 0.6370 | 0.2423 | 0.0847 | -0.0829 | +0.0482 [+0.0204, +0.0769] |
| `Mod_Partial_SCORED_IraqProxy` | 0.5969 [0.5716, 0.6230] | 0.5619 | — | — | — | ref |

*Endpoint-mismatch note on `ckd_stage35`:* NHANES models trained on `ckd_kdigo` weight albuminuria-driven cardiometabolic risk factors (`HbA1c`, `SBP`), whereas `ckd_stage35` (`eGFR < 60`) is heavily age-driven — explaining why age-heavy `Mod_Partial_SCORED_IraqProxy` achieves higher AUC on `ckd_stage35` (`0.7473` vs `0.5858–0.6420`), while trailing on `ckd_kdigo` (`0.5969` vs `0.6591`) and `albuminuria` (`0.5615` vs `0.6558`).

### 3.2 Label-Efficient Local Recalibration & 90% Cross-Conformal / CV+ (`NHANES_Shared8_LGBM_ZeroShot`, 20 Splits)

Summarized as **20-split mean ± SD [5th–95th pct]** (descriptive spread, NOT formal inference CIs). **`Platt_CV_Plus` & `Target_Only_CV_Plus`** apply **5-fold Cross-Conformal / CV+** strictly inside `loc_idx`, eliminating same-`loc_idx` non-exchangeability. **Theoretical guarantee note:** CV+ (Barber et al., 2021) has a proven worst-case coverage bound of **`1 − 2α` (`80%` at `α = 0.10`)**, not `1 − α`, though empirically it achieves `~90%` (`0.902–0.906`) here. Note honestly that **`Platt_Recal` helps on average, but at `n_local ≤ 100` its 95th-percentile ECE can exceed zero-shot ECE (`0.0656`) in ~5% of small splits**. Intercept & Platt split-quantile sets are identical (monotone rank-invariance).

| Method | `n_local` | AUC | ECE [5th–95th pct] | Brier [5th–95th pct] | CITL | 90% CKD Cov [p05–p95] | Avg Size |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ZeroShot_NHANES` | 0 | 0.6591 | 0.0656 [0.0656, 0.0656] | 0.2365 [0.2365, 0.2365] | +0.0126 | — | — |
| `Intercept_Recal` | 50 | 0.6590 | 0.0682 [0.0637, 0.0733] | 0.2371 [0.2361, 0.2393] | -0.0047 | 0.9271 [0.852, 0.974] | 1.7670 |
| `Platt_Recal` | 50 | 0.6590 | 0.0415 [0.0226, 0.1009] | 0.2337 [0.2309, 0.2447] | -0.0098 | 0.9271 [0.852, 0.974] | 1.7670 |
| `Platt_CV_Plus` | 50 | 0.6590 | 0.0415 [0.0222, 0.1024] | 0.2338 [0.2309, 0.2452] | -0.0099 | 0.9282 [0.852, 0.975] | 1.7769 |
| `Target_Only_LGBM` | 50 | 0.5983 | 0.0886 [0.0283, 0.1485] | 0.2528 [0.2384, 0.2674] | -0.0067 | 0.7788 [0.604, 0.942] | 1.4068 |
| `Target_Only_CV_Plus` | 50 | 0.5746 | 0.0492 [0.0091, 0.0690] | 0.2460 [0.2427, 0.2492] | -0.0080 | 1.0000 [1.000, 1.000] | 2.0000 |
| `Intercept_Recal` | 100 | 0.6591 | 0.0663 [0.0606, 0.0726] | 0.2366 [0.2344, 0.2394] | +0.0014 | 0.8984 [0.821, 0.936] | 1.6894 |
| `Platt_Recal` | 100 | 0.6591 | 0.0449 [0.0201, 0.1072] | 0.2343 [0.2309, 0.2446] | +0.0017 | 0.8984 [0.821, 0.936] | 1.6894 |
| `Platt_CV_Plus` | 100 | 0.6591 | 0.0449 [0.0204, 0.1075] | 0.2343 [0.2309, 0.2446] | +0.0019 | 0.9017 [0.821, 0.970] | 1.7000 |
| `Target_Only_LGBM` | 100 | 0.6032 | 0.1239 [0.0817, 0.1591] | 0.2610 [0.2478, 0.2728] | -0.0050 | 0.8697 [0.749, 0.960] | 1.6801 |
| `Target_Only_CV_Plus` | 100 | 0.6137 | 0.0879 [0.0578, 0.1271] | 0.2492 [0.2391, 0.2616] | -0.0050 | 0.9224 [0.848, 0.993] | 1.7931 |
| `Intercept_Recal` | 200 | 0.6575 | 0.0684 [0.0625, 0.0749] | 0.2373 [0.2344, 0.2396] | +0.0058 | 0.9056 [0.852, 0.954] | 1.6646 |
| `Platt_Recal` | 200 | 0.6575 | 0.0356 [0.0195, 0.0601] | 0.2327 [0.2307, 0.2371] | +0.0039 | 0.9056 [0.852, 0.954] | 1.6646 |
| `Platt_CV_Plus` | 200 | 0.6575 | 0.0356 [0.0196, 0.0603] | 0.2327 [0.2306, 0.2371] | +0.0039 | 0.9056 [0.852, 0.954] | 1.6646 |
| `Target_Only_LGBM` | 200 | 0.6250 | 0.1141 [0.0845, 0.1505] | 0.2547 [0.2448, 0.2648] | +0.0001 | 0.9103 [0.832, 0.968] | 1.7236 |
| `Target_Only_CV_Plus` | 200 | 0.6309 | 0.0948 [0.0648, 0.1307] | 0.2479 [0.2397, 0.2574] | +0.0007 | 0.9372 [0.893, 0.981] | 1.7920 |
| `Intercept_Recal` | 500 | 0.6607 | 0.0657 [0.0585, 0.0755] | 0.2359 [0.2324, 0.2402] | -0.0013 | 0.9054 [0.873, 0.946] | 1.6875 |
| `Platt_Recal` | 500 | 0.6607 | 0.0298 [0.0208, 0.0404] | 0.2310 [0.2295, 0.2346] | -0.0009 | 0.9054 [0.873, 0.946] | 1.6875 |
| `Platt_CV_Plus` | 500 | 0.6607 | 0.0297 [0.0208, 0.0404] | 0.2310 [0.2295, 0.2346] | -0.0009 | 0.9054 [0.873, 0.946] | 1.6875 |
| `Target_Only_LGBM` | 500 | 0.6442 | 0.0686 [0.0438, 0.0900] | 0.2393 [0.2318, 0.2483] | -0.0052 | 0.9192 [0.852, 0.957] | 1.7329 |
| `Target_Only_CV_Plus` | 500 | 0.6501 | 0.0591 [0.0364, 0.0821] | 0.2364 [0.2303, 0.2447] | -0.0047 | 0.9336 [0.877, 0.961] | 1.7795 |

![Basrah Iraq LMIC External Validation & Local Recalibration](../figures/fig25_iraq_lmic_external_validation.png)

> **Honest limitations:** (1) Under the 2019 NDI cutoff, `NHANES 2017–2018` (`J`) has shorter follow-up than `H`/`I`, so Cox/Fine–Gray models adjust for cycle indicators. (2) Basrah Iraq is a single-center tertiary **T2DM** cohort (not general population, missing HTN/smoking, unspecified Figshare license metadata so the raw `.xlsx` is gitignored and never redistributed).
