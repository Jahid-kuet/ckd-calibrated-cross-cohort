# Milestone 10 — Linked Mortality Validation, Rolling Cycle Audit & Non-US LMIC External Validation

> **Auto-generated directly from** `results/exp19_mortality_and_rolling_audit.json` and `results/exp20_iraq_external_validation.json` by `src/exp20_iraq_lmic_external_validation.py`. All models are **strictly race-free at inference** with zero test-set leakage.

## 1. CDC/NCHS Public-Use Linked Mortality Validation (`NHANES 2013–2018` → 2019 NDI Cutoff)

Linked **`n = 15,697`** eligible adults (**`683`** all-cause deaths, **`184`** CVD deaths, median follow-up **`47.0` months**; `4` zero-month exam deaths clamped to `0.5/12` yr). All predictions and `SD-GC-MCP` conformal sets are **strictly out-of-fold** (5-fold CV with inner 80/20 fit/cal per fold).

### 1.1 Prognostic Validity of Screen-Positive "False Positives" (`Tier_1B_Common10_LGBM`, Bayes 5:1 = `0.1667`)

| Group | `n` | All-Cause Deaths | CVD Deaths | Crude Rate / 1k-py | Weighted Rate / 1k-py | 5-Yr KM Mortality (All-Cause) |
|---|---:|---:|---:|---:|---:|---:|
| `TN_NonCKD_ScreenNeg` | 9,767 | 93 | 13 | 2.33 | 2.34 | 1.17% |
| `FP_NonCKD_ScreenPos` | 3,228 | 222 | 40 | 18.17 | 17.07 | 8.96% |
| `FN_CKD_ScreenNeg` | 792 | 21 | 7 | 6.53 | 4.63 | 3.40% |
| `TP_CKD_ScreenPos` | 1,910 | 347 | 124 | 51.64 | 49.05 | 23.78% |

- **FP vs TN (baseline `ckd_kdigo == 0`):** exact log-rank `χ² = 398.39` (`p = 1.23e-88`); age+sex+cycle-adjusted **All-Cause `aHR = 2.156 [1.648, 3.044]`** (`p = 0.00664`, `B=300` floor `0.00664`); **CVD `aHR = 1.721 [0.722, 4.324]`** (`p = 0.31229`).

### 1.2 Real-World Mortality Safety of Conformal `{0}` Skip-Lab Triage (`SD-GC-MCP` OOF)

| Conformal Set | `n` (% Cohort) | All-Cause Deaths | CVD Deaths | Weighted Rate / 1k-py | 5-Yr KM Mortality |
|---|---:|---:|---:|---:|---:|
| `Skip_{0}` | 2,198 (14.0%) | 41 | 4 | 3.47 | 2.26% |
| `Refer_{0,1}` | 11,058 (70.5%) | 400 | 107 | 7.58 | 4.58% |
| `Priority_{1}` | 2,441 (15.6%) | 242 | 73 | 24.12 | 12.65% |

- **Exact Mantel–Haenszel log-rank:** `χ² = 263.97` (`p = 4.78e-58`). Age+sex+cycle-adjusted Cox HR vs `Skip_{0}`: **`Refer_{0,1}` `aHR = 1.568 [1.193, 2.287]`**, **`Priority_{1}` `aHR = 2.856 [2.042, 4.027]`**.

### 1.3 Hard-Outcome Mortality Discrimination (Harrell's C-Index, 300 Stratified Bootstrap CIs)

| Subset | Outcome | Model | C-Index [95% CI] | `ΔC` vs Partial SCORED [95% CI] | `p` floor |
|---|---|---|---:|---:|---:|
| `All_Eligible_Adults` | `All_Cause_Mortality` | `Mod_Partial_SCORED_2007` | 0.8101 [0.7932, 0.8279] | ref | `1.00000` |
| `All_Eligible_Adults` | `All_Cause_Mortality` | `Tier_0_ZeroLab_LGBM` | 0.8203 [0.8048, 0.8368] | +0.0101 [+0.0016, +0.0197] | `0.01329` |
| `All_Eligible_Adults` | `All_Cause_Mortality` | `Tier_1B_Common10_LGBM` | 0.8191 [0.8036, 0.8347] | +0.0090 [+0.0005, +0.0187] | `0.04651` |
| `All_Eligible_Adults` | `CVD_Mortality` | `Mod_Partial_SCORED_2007` | 0.8685 [0.8433, 0.8917] | ref | `1.00000` |
| `All_Eligible_Adults` | `CVD_Mortality` | `Tier_0_ZeroLab_LGBM` | 0.8694 [0.8450, 0.8936] | +0.0009 [-0.0150, +0.0188] | `0.97010` |
| `All_Eligible_Adults` | `CVD_Mortality` | `Tier_1B_Common10_LGBM` | 0.8699 [0.8438, 0.8928] | +0.0014 [-0.0175, +0.0215] | `0.95017` |
| `Undiagnosed_CKD_KIQ022` | `All_Cause_Mortality` | `Mod_Partial_SCORED_2007` | 0.7082 [0.6825, 0.7353] | ref | `1.00000` |
| `Undiagnosed_CKD_KIQ022` | `All_Cause_Mortality` | `Tier_0_ZeroLab_LGBM` | 0.7148 [0.6882, 0.7426] | +0.0066 [-0.0147, +0.0293] | `0.58472` |
| `Undiagnosed_CKD_KIQ022` | `All_Cause_Mortality` | `Tier_1B_Common10_LGBM` | 0.7054 [0.6801, 0.7325] | -0.0029 [-0.0282, +0.0240] | `0.83721` |
| `Baseline_NonCKD` | `All_Cause_Mortality` | `Mod_Partial_SCORED_2007` | 0.7632 [0.7311, 0.7950] | ref | `1.00000` |
| `Baseline_NonCKD` | `All_Cause_Mortality` | `Tier_0_ZeroLab_LGBM` | 0.7719 [0.7394, 0.8036] | +0.0088 [-0.0076, +0.0263] | `0.31894` |
| `Baseline_NonCKD` | `All_Cause_Mortality` | `Tier_1B_Common10_LGBM` | 0.7749 [0.7448, 0.8061] | +0.0117 [-0.0048, +0.0295] | `0.18605` |

## 2. Prospective-Style Rolling Cycle-by-Cycle Audit (`H → I → J → L`)

Separates constant-design multi-year shift (`WTMEC2YR`) from the `2021–2023` post-COVID / `WTPH2YR` transition:

| Transition | Weight Regime | `n_dev → n_test` | Blind AUC | ECE | SD wCKD Cov | KDIGO `ΔwSens` | KDIGO Saved / 1k | SCORED Saved / 1k |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Step1_H_to_I` | WTMEC2YR->WTMEC2YR (same design) | 5,480 → 5,249 | 0.7972 | 0.0196 | 0.9511 | +0.0126 | -9.9 | -23.0 |
| `Step2_HI_to_J` | WTMEC2YR/2->WTMEC2YR (same design) | 10,729 → 5,016 | 0.7940 | 0.0124 | 0.9474 | +0.0113 | +3.5 | +30.3 |
| `Step3_HIJ_to_L` | WTMEC2YR/3->WTPH2YR (post-COVID shift) | 15,745 → 5,516 | 0.8024 | 0.0157 | 0.9373 | +0.0474 | -50.5 | +62.3 |

![Linked Mortality Validation & Rolling Cycle-by-Cycle Audit](../figures/fig24_mortality_and_rolling_audit.png)

## 3. Non-US LMIC External Validation — Basrah, Southern Iraq T2DM-CKD (`Alidrisi 2025`, `n = 1,779`)

Real hospital cohort with **both continuous serum creatinine (`CKD-EPI 2021`) and urine ACR** (`ckd_kdigo`: **`871` / `1779` = `49.0%`**; `ckd_stage35`: `204` = `11.5%`; `albuminuria`: `807` = `45.4%`). `hypertension_hx` and `smoking_hx` are unmeasured (`NaN`, never fabricated); `3` anomalous cholesterol entries `<= 20` were set to `NaN`.

### 3.1 Zero-Shot Cross-Country Transportability (`ckd_kdigo`, 1,000 Stratified Bootstrap CIs)

| Model (Trained Only on US NHANES 2013–18) | ROC-AUC [95% CI] | PR-AUC | Brier | ECE (10q) | CITL | `ΔAUC` vs Partial SCORED Proxy |
|---|---:|---:|---:|---:|---:|---:|
| `NHANES_Tier1B_10feat_ZeroShot` | 0.6528 [0.6260, 0.6790] | 0.6384 | 0.2393 | 0.0813 | -0.0357 | +0.0559 [+0.0228, +0.0887] |
| `NHANES_Shared8_LGBM_ZeroShot` | 0.6591 [0.6334, 0.6858] | 0.6383 | 0.2365 | 0.0656 | +0.0126 | +0.0622 [+0.0298, +0.0931] |
| `NHANES_Shared8_DMOnly_ZeroShot` | 0.6532 [0.6267, 0.6802] | 0.6282 | 0.2359 | 0.0511 | -0.0228 | +0.0563 [+0.0251, +0.0864] |
| `NHANES_ZeroLab_Shared6_ZeroShot` | 0.6451 [0.6200, 0.6716] | 0.6370 | 0.2423 | 0.0847 | -0.0829 | +0.0482 [+0.0204, +0.0769] |
| `Mod_Partial_SCORED_IraqProxy` | 0.5969 [0.5716, 0.6230] | 0.5619 | — | — | — | ref |

### 3.2 Label-Efficient Local Recalibration & 90% Mondrian Conformal (`NHANES_Shared8_LGBM_ZeroShot`, 20 Disjoint Splits)

| Method | `n_local` | AUC | ECE [NB 95% CI] | Brier [NB 95% CI] | CITL | 90% CKD Cov | Non-CKD Cov | Avg Size |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ZeroShot_NHANES` | 0 | 0.6591 | 0.0656 [0.0656, 0.0656] | 0.2365 [0.2365, 0.2365] | +0.0126 | — | — | — |
| `Intercept_Recal` | 50 | 0.6590 | 0.0682 [0.0659, 0.0706] | 0.2371 [0.2364, 0.2377] | -0.0047 | 0.9271 | 0.9357 | 1.7670 |
| `Platt_Recal` | 50 | 0.6590 | 0.0415 [0.0256, 0.0574] | 0.2337 [0.2309, 0.2366] | -0.0098 | 0.9271 | 0.9357 | 1.7670 |
| `Target_Only_LGBM` | 50 | 0.5983 | 0.0886 [0.0675, 0.1097] | 0.2528 [0.2476, 0.2580] | -0.0067 | 0.8289 | 0.8434 | 1.5785 |
| `Intercept_Recal` | 100 | 0.6591 | 0.0663 [0.0636, 0.0691] | 0.2366 [0.2356, 0.2376] | +0.0014 | 0.8984 | 0.9133 | 1.6894 |
| `Platt_Recal` | 100 | 0.6591 | 0.0449 [0.0242, 0.0655] | 0.2343 [0.2307, 0.2379] | +0.0017 | 0.8984 | 0.9133 | 1.6894 |
| `Target_Only_LGBM` | 100 | 0.6032 | 0.1239 [0.1071, 0.1406] | 0.2610 [0.2554, 0.2665] | -0.0050 | 0.6384 | 0.6788 | 1.1724 |
| `Intercept_Recal` | 200 | 0.6575 | 0.0684 [0.0647, 0.0721] | 0.2373 [0.2358, 0.2387] | +0.0058 | 0.9056 | 0.8857 | 1.6646 |
| `Platt_Recal` | 200 | 0.6575 | 0.0356 [0.0235, 0.0477] | 0.2327 [0.2307, 0.2347] | +0.0039 | 0.9056 | 0.8857 | 1.6646 |
| `Target_Only_LGBM` | 200 | 0.6250 | 0.1141 [0.0938, 0.1343] | 0.2547 [0.2488, 0.2606] | +0.0001 | 0.6651 | 0.6639 | 1.1523 |
| `Intercept_Recal` | 500 | 0.6607 | 0.0657 [0.0571, 0.0742] | 0.2359 [0.2325, 0.2393] | -0.0013 | 0.9054 | 0.9086 | 1.6875 |
| `Platt_Recal` | 500 | 0.6607 | 0.0298 [0.0183, 0.0413] | 0.2310 [0.2288, 0.2333] | -0.0009 | 0.9054 | 0.9086 | 1.6875 |
| `Target_Only_LGBM` | 500 | 0.6442 | 0.0686 [0.0429, 0.0943] | 0.2393 [0.2311, 0.2475] | -0.0052 | 0.7363 | 0.7636 | 1.3057 |

![Basrah Iraq LMIC External Validation & Local Recalibration](../figures/fig25_iraq_lmic_external_validation.png)

> **Honest limitations:** (1) Under the 2019 NDI cutoff, `NHANES 2017–2018` (`J`) has shorter follow-up than `H`/`I`, so Cox models adjust for cycle indicators. (2) Basrah Iraq is a single-center tertiary **T2DM** cohort (not general population, missing HTN/smoking, and Figshare license metadata is unspecified so the raw `.xlsx` is gitignored and never redistributed).
