# Milestone 10 — Linked Mortality Validation, Rolling Cycle Audit & Non-US LMIC External Validation

> **Auto-generated directly from** `results/exp19_mortality_and_rolling_audit.json` and `results/exp20_iraq_external_validation.json` by `src/exp20_iraq_lmic_external_validation.py`. All models are **strictly race-free at inference** with zero test-set leakage.

## 1. CDC/NCHS Public-Use Linked Mortality Validation (`NHANES 2013–2018` → 2019 NDI Cutoff)

Linked **`n = 15,697`** eligible adults (**`683`** all-cause deaths, **`184`** heart-disease deaths [`UCOD 001`], **`208`** combined heart+stroke [`UCOD 001+005`], `15` diabetes [`007`, non-CKD=`3`], `12` kidney [`009`, non-CKD=`1`]; median follow-up **`47.0` months**; `4` zero-month exam deaths clamped to `0.5/12` yr). All predictions and `SD-GC-MCP` conformal sets are **strictly out-of-fold** (5-fold CV with inner 80/20 fit/cal per fold). Cox PH fits unweighted partial likelihood with **Rao–Wu PSU-cluster bootstrap 95% CIs (`B=300`, floor `p=0.00664`)**.

### 1.1 Cardiometabolic Risk Enrichment of Screen-Positive Non-CKD Adults (`Tier_1B_Common10_LGBM`, Bayes 5:1 = `0.1667`)

| Group | `n` | All-Cause | Heart (`001`) | Heart+Stroke (`001+005`) | Crude / 1k-py | Weighted / 1k-py | 5-Yr KM Mortality |
|---|---:|---:|---:|---:|---:|---:|---:|
| `TN_NonCKD_ScreenNeg` | 9,767 | 93 | 13 | 15 | 2.33 | 2.34 | 1.17% |
| `FP_NonCKD_ScreenPos` | 3,228 | 222 | 40 | 51 | 18.17 | 17.07 | 8.96% |
| `FN_CKD_ScreenNeg` | 792 | 21 | 7 | 7 | 6.53 | 4.63 | 3.40% |
| `TP_CKD_ScreenPos` | 1,910 | 347 | 124 | 135 | 51.64 | 49.05 | 23.78% |

- **FP vs TN (baseline `ckd_kdigo == 0`, PSU-cluster bootstrap CIs):** age+sex+cycle-adjusted **All-Cause `aHR = 2.156 [1.572, 2.936]`** (`p = 0.00664`); **full cardiometabolic-adjusted** (`+DM, HTN, smoking, BMI`) **All-Cause `aHR = 2.111 [1.442, 3.070]`** (`p = 0.00664`); age+sex+cycle **Heart Disease (`001`) `aHR = 1.721 [0.559, 7.136]`**; **Combined Heart+Stroke (`001+005`) `aHR = 1.776 [0.687, 5.500]`**. *(Honest interpretation: screen-positive non-CKD adults represent a **cardiometabolic risk-enriched high-risk group**, NOT a CKD-specific causal effect independent of DM/HTN/smoking.)*

### 1.2 Real-World Mortality Safety of Conformal `{0}` Skip-Lab Triage (`SD-GC-MCP` OOF)

| Conformal Set | `n` (% Cohort) | All-Cause | Heart (`001`) | Heart+Stroke (`001+005`) | Weighted / 1k-py | 5-Yr KM Mortality |
|---|---:|---:|---:|---:|---:|---:|
| `Skip_{0}` | 2,198 (14.0%) | 41 | 4 | 6 | 3.47 | 2.26% |
| `Refer_{0,1}` | 11,058 (70.5%) | 400 | 107 | 121 | 7.58 | 4.58% |
| `Priority_{1}` | 2,441 (15.6%) | 242 | 73 | 81 | 24.12 | 12.65% |

- **Exact Mantel–Haenszel log-rank:** `χ² = 263.97` (`p = 4.78e-58`). Age+sex+cycle-adjusted Cox HR vs `Skip_{0}` (PSU-cluster CIs): **`Refer_{0,1}` `aHR = 1.568 [1.205, 2.157]`**, **`Priority_{1}` `aHR = 2.856 [1.975, 4.262]`**.

### 1.3 Hard-Outcome Mortality Discrimination (Harrell's C-Index, PSU-Cluster CIs + Holm Correction)

| Subset | Outcome | Model | C-Index [95% PSU CI] | `ΔC` vs Age-Only | `ΔC` vs Partial SCORED [95% CI] | `p_holm` (vs SCORED) |
|---|---|---|---:|---:|---:|---:|
| `All_Eligible_Adults` | `All_Cause_Mortality` | `Age_Only` | 0.8203 [0.8025, 0.8351] | ref | +0.0101 [+0.0009, +0.0186] | — |
| `All_Eligible_Adults` | `All_Cause_Mortality` | `Simple_AgeSexDMHTN_LogReg_OOF` | 0.8026 [0.7873, 0.8181] | -0.0177 | -0.0075 [-0.0137, -0.0008] | — |
| `All_Eligible_Adults` | `All_Cause_Mortality` | `Mod_Partial_SCORED_2007` | 0.8101 [0.7953, 0.8262] | -0.0101 | ref | — |
| `All_Eligible_Adults` | `All_Cause_Mortality` | `Tier_0_ZeroLab_LGBM` | 0.8203 [0.8071, 0.8341] | -0.0000 | +0.0101 [+0.0013, +0.0206] | `0.39870` |
| `All_Eligible_Adults` | `All_Cause_Mortality` | `Tier_1B_Common10_LGBM` | 0.8191 [0.8048, 0.8350] | -0.0011 | +0.0090 [-0.0005, +0.0202] | `0.65781` |
| `All_Eligible_Adults` | `Heart_Disease_UCOD001` | `Age_Only` | 0.8631 [0.8337, 0.8896] | ref | -0.0054 [-0.0235, +0.0138] | — |
| `All_Eligible_Adults` | `Heart_Disease_UCOD001` | `Simple_AgeSexDMHTN_LogReg_OOF` | 0.8536 [0.8271, 0.8793] | -0.0095 | -0.0149 [-0.0287, -0.0015] | — |
| `All_Eligible_Adults` | `Heart_Disease_UCOD001` | `Mod_Partial_SCORED_2007` | 0.8685 [0.8358, 0.8982] | +0.0054 | ref | — |
| `All_Eligible_Adults` | `Heart_Disease_UCOD001` | `Tier_0_ZeroLab_LGBM` | 0.8694 [0.8411, 0.8967] | +0.0063 | +0.0009 [-0.0148, +0.0166] | `1.00000` |
| `All_Eligible_Adults` | `Heart_Disease_UCOD001` | `Tier_1B_Common10_LGBM` | 0.8699 [0.8404, 0.8963] | +0.0068 | +0.0014 [-0.0171, +0.0195] | `1.00000` |
| `All_Eligible_Adults` | `Combined_CVD_001_005` | `Age_Only` | 0.8664 [0.8402, 0.8901] | ref | -0.0003 [-0.0197, +0.0194] | — |
| `All_Eligible_Adults` | `Combined_CVD_001_005` | `Simple_AgeSexDMHTN_LogReg_OOF` | 0.8512 [0.8274, 0.8760] | -0.0152 | -0.0155 [-0.0285, -0.0028] | — |
| `All_Eligible_Adults` | `Combined_CVD_001_005` | `Mod_Partial_SCORED_2007` | 0.8667 [0.8424, 0.8946] | +0.0003 | ref | — |
| `All_Eligible_Adults` | `Combined_CVD_001_005` | `Tier_0_ZeroLab_LGBM` | 0.8683 [0.8443, 0.8934] | +0.0018 | +0.0016 [-0.0136, +0.0168] | `1.00000` |
| `All_Eligible_Adults` | `Combined_CVD_001_005` | `Tier_1B_Common10_LGBM` | 0.8682 [0.8438, 0.8939] | +0.0018 | +0.0015 [-0.0152, +0.0184] | `1.00000` |
| `Undiagnosed_CKD_KIQ022` | `All_Cause_Mortality` | `Age_Only` | 0.7330 [0.7075, 0.7562] | ref | +0.0248 [-0.0001, +0.0477] | — |
| `Undiagnosed_CKD_KIQ022` | `All_Cause_Mortality` | `Simple_AgeSexDMHTN_LogReg_OOF` | 0.6809 [0.6492, 0.7107] | -0.0521 | -0.0273 [-0.0432, -0.0111] | — |
| `Undiagnosed_CKD_KIQ022` | `All_Cause_Mortality` | `Mod_Partial_SCORED_2007` | 0.7082 [0.6777, 0.7382] | -0.0248 | ref | — |
| `Undiagnosed_CKD_KIQ022` | `All_Cause_Mortality` | `Tier_0_ZeroLab_LGBM` | 0.7148 [0.6864, 0.7405] | -0.0182 | +0.0066 [-0.0178, +0.0285] | `1.00000` |
| `Undiagnosed_CKD_KIQ022` | `All_Cause_Mortality` | `Tier_1B_Common10_LGBM` | 0.7054 [0.6747, 0.7340] | -0.0276 | -0.0029 [-0.0275, +0.0199] | `1.00000` |
| `Baseline_NonCKD` | `All_Cause_Mortality` | `Age_Only` | 0.7846 [0.7584, 0.8108] | ref | +0.0215 [+0.0058, +0.0347] | — |
| `Baseline_NonCKD` | `All_Cause_Mortality` | `Simple_AgeSexDMHTN_LogReg_OOF` | 0.7634 [0.7370, 0.7937] | -0.0212 | +0.0003 [-0.0086, +0.0090] | — |
| `Baseline_NonCKD` | `All_Cause_Mortality` | `Mod_Partial_SCORED_2007` | 0.7632 [0.7381, 0.7933] | -0.0215 | ref | — |
| `Baseline_NonCKD` | `All_Cause_Mortality` | `Tier_0_ZeroLab_LGBM` | 0.7719 [0.7440, 0.8012] | -0.0127 | +0.0088 [-0.0064, +0.0224] | `1.00000` |
| `Baseline_NonCKD` | `All_Cause_Mortality` | `Tier_1B_Common10_LGBM` | 0.7749 [0.7466, 0.8035] | -0.0098 | +0.0117 [-0.0062, +0.0285] | `1.00000` |

## 2. Prospective-Style Rolling Cycle-by-Cycle Audit (`H → I → J → L`, Single-Split Descriptive)

Single-split descriptive estimates without CIs. Note explicitly that **`SCORED`'s largest sensitivity shift occurs at `H → I` (`+5.2 pp`)**, whereas **`KDIGO`'s largest shift occurs at `H+I+J → L` (`+4.7 pp`, post-COVID / `WTPH2YR`)**:

| Transition | Weight Regime | `n_dev → n_test` | Blind AUC | ECE | SD wCKD Cov | KDIGO `ΔwSens` | KDIGO Saved / 1k | SCORED `ΔwSens` | SCORED Saved / 1k |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Step1_H_to_I` | WTMEC2YR->WTMEC2YR (same design) | 5,480 → 5,249 | 0.7972 | 0.0196 | 0.9511 | +0.0126 | -9.9 | +0.0517 | -23.0 |
| `Step2_HI_to_J` | WTMEC2YR/2->WTMEC2YR (same design) | 10,729 → 5,016 | 0.7940 | 0.0124 | 0.9474 | +0.0113 | +3.5 | +0.0222 | +30.3 |
| `Step3_HIJ_to_L` | WTMEC2YR/3->WTPH2YR (post-COVID shift) | 15,745 → 5,516 | 0.8024 | 0.0157 | 0.9373 | +0.0474 | -50.5 | +0.0155 | +62.3 |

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

### 3.2 Label-Efficient Local Recalibration & 90% Mondrian Conformal (`NHANES_Shared8_LGBM_ZeroShot`, Descriptive 20-Split Spread)

Summarized as **20-split mean ± SD [5th–95th pct]** (descriptive spread, NOT formal inference CIs). **`Target_Only_LGBM` uses strictly 5-fold OOF probabilities inside `loc_idx`** for conformal quantile fitting (zero in-sample overfitting bias). Note that **Intercept & Platt are monotone transformations and therefore yield identical rank-based Mondrian conformal sets** (not independent evidence). Fitting 1–2 recalibration params and conformal quantiles on the same `loc_idx` is not formally exchangeable (mild finite-sample bias).

| Method | `n_local` | AUC | ECE [5th–95th pct] | Brier [5th–95th pct] | CITL | 90% CKD Cov | Non-CKD Cov | Avg Size |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ZeroShot_NHANES` | 0 | 0.6591 | 0.0656 [0.0656, 0.0656] | 0.2365 [0.2365, 0.2365] | +0.0126 | — | — | — |
| `Intercept_Recal` | 50 | 0.6590 | 0.0682 [0.0637, 0.0733] | 0.2371 [0.2361, 0.2393] | -0.0047 | 0.9271 | 0.9357 | 1.7670 |
| `Platt_Recal` | 50 | 0.6590 | 0.0415 [0.0226, 0.1009] | 0.2337 [0.2309, 0.2447] | -0.0098 | 0.9271 | 0.9357 | 1.7670 |
| `Target_Only_LGBM` | 50 | 0.5983 | 0.0886 [0.0283, 0.1485] | 0.2528 [0.2384, 0.2674] | -0.0067 | 0.7788 | 0.7388 | 1.4008 |
| `Intercept_Recal` | 100 | 0.6591 | 0.0663 [0.0606, 0.0726] | 0.2366 [0.2344, 0.2394] | +0.0014 | 0.8984 | 0.9133 | 1.6894 |
| `Platt_Recal` | 100 | 0.6591 | 0.0449 [0.0201, 0.1072] | 0.2343 [0.2309, 0.2446] | +0.0017 | 0.8984 | 0.9133 | 1.6894 |
| `Target_Only_LGBM` | 100 | 0.6032 | 0.1239 [0.0817, 0.1591] | 0.2610 [0.2478, 0.2728] | -0.0050 | 0.8703 | 0.8946 | 1.6803 |
| `Intercept_Recal` | 200 | 0.6575 | 0.0684 [0.0625, 0.0749] | 0.2373 [0.2344, 0.2396] | +0.0058 | 0.9056 | 0.8857 | 1.6646 |
| `Platt_Recal` | 200 | 0.6575 | 0.0356 [0.0195, 0.0601] | 0.2327 [0.2307, 0.2371] | +0.0039 | 0.9056 | 0.8857 | 1.6646 |
| `Target_Only_LGBM` | 200 | 0.6250 | 0.1141 [0.0845, 0.1505] | 0.2547 [0.2448, 0.2648] | +0.0001 | 0.9131 | 0.9058 | 1.7281 |
| `Intercept_Recal` | 500 | 0.6607 | 0.0657 [0.0585, 0.0755] | 0.2359 [0.2324, 0.2402] | -0.0013 | 0.9054 | 0.9086 | 1.6875 |
| `Platt_Recal` | 500 | 0.6607 | 0.0298 [0.0208, 0.0404] | 0.2310 [0.2295, 0.2346] | -0.0009 | 0.9054 | 0.9086 | 1.6875 |
| `Target_Only_LGBM` | 500 | 0.6442 | 0.0686 [0.0438, 0.0900] | 0.2393 [0.2318, 0.2483] | -0.0052 | 0.9175 | 0.9208 | 1.7312 |

![Linked Mortality Validation & Rolling Cycle-by-Cycle Audit](../figures/fig24_mortality_and_rolling_audit.png)

![Basrah Iraq LMIC External Validation & Local Recalibration](../figures/fig25_iraq_lmic_external_validation.png)

> **Honest limitations:** (1) Under the 2019 NDI cutoff, `NHANES 2017–2018` (`J`) has shorter follow-up than `H`/`I`, so Cox models adjust for cycle indicators (unweighted partial likelihood with PSU-cluster Rao–Wu CIs). (2) Basrah Iraq is a single-center tertiary **T2DM** cohort (not general population, missing HTN/smoking, unspecified Figshare license metadata so the raw `.xlsx` is gitignored and never redistributed).
