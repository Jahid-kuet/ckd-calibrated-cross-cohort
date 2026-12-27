# Milestone 11 — 3-Setting Decision Curve Analysis, Competing-Risk Fine–Gray & 5-Fold Cross-Conformal / CV+

> **Auto-generated directly from** `results/exp19_mortality_and_rolling_audit.json`, `results/exp20_iraq_external_validation.json`, and `results/exp21_dca_summary.json` by `src/exp21_decision_curve_and_clinical_utility.py`. Zero new private data, zero test-set leakage, strictly race-free at inference.

## 1. Decision Curve Analysis (Clinical Net Benefit Across 3 Settings)

### 1.1 Blind `NHANES 2021–2023` KDIGO CKD (`WTPH2YR` Post-Stratified, Bayes 5:1 = `0.1667`, 500 Rao–Wu Reps)

| Policy | Net Benefit [95% RW CI] | `ΔNB` vs `Age_Only` [95% CI] | `ΔNB` vs `SCORED` [95% CI] | Avoided / 100 vs All | vs `Age_Only` | vs `SCORED` |
|---|---:|---:|---:|---:|---:|---:|
| `Treat_All` | -0.03169 [-0.04537, -0.01616] | — | — | 0.00 | 0.00 | 0.00 |
| `Age_Only_Cal` | 0.04043 [0.03101, 0.05219] | +0.00000 [+0.00000, +0.00000] | -0.00822 [-0.01185, -0.00449] | 36.05 | 0.00 | -4.11 |
| `Mod_Partial_SCORED_Cal` | 0.04864 [0.03971, 0.05948] | +0.00822 [+0.00449, +0.01185] | +0.00000 [+0.00000, +0.00000] | 40.16 | 4.11 | 0.00 |
| `Tier_0_ZeroLab_LGBM` | 0.06123 [0.05405, 0.06966] | +0.02080 [+0.01639, +0.02477] | +0.01259 [+0.00728, +0.01696] | 46.45 | 10.40 | 6.29 |
| `Tier_1B_Common10_LGBM` | 0.06283 [0.05342, 0.07223] | +0.02240 [+0.01689, +0.02680] | +0.01418 [+0.00762, +0.01900] | 47.25 | 11.20 | 7.09 |

### 1.2 `NHANES 2013–2018` 5-Year All-Cause Mortality Survival DCA (Strictly OOF, `pt = 0.05`, Full-Design PSU CIs)

*Exploratory caveat:* No single standardized clinical action is tied to `pt = 0.05` for a CKD-trained score. **`Tier_1B` alone and `Tier_0` alone have 95% CIs including zero vs `Age_Only`; only `Cox(Age + Tier_1B)` excludes zero.**

| Policy | 5-Yr Survival NB [95% PSU CI] | `ΔNB` vs Treat-All | `ΔNB` vs `Age_Only` [95% PSU CI] |
|---|---:|---:|---:|
| `Treat_All` | -0.00584 [-0.01225, 0.00085] | 0.00000 | — |
| `Age_Only` | 0.02046 [0.01457, 0.02667] | +0.02629 | — |
| `Mod_Partial_SCORED` | 0.02109 [0.01558, 0.02712] | +0.02692 | +0.00063 [-0.00109, +0.00232] |
| `Tier_0_ZeroLab_LGBM` | 0.02275 [0.01677, 0.02890] | +0.02858 | +0.00229 [-0.00055, +0.00459] |
| `Tier_1B_Common10_LGBM` | 0.02209 [0.01663, 0.02784] | +0.02793 | +0.00163 [-0.00050, +0.00360] |
| `Cox_Age_plus_Tier1B` | 0.02270 [0.01721, 0.02810] | +0.02853 | +0.00224 [+0.00057, +0.00390] |

### 1.3 `Basrah, Southern Iraq T2DM-CKD` (`n = 1,779`, `pt = 0.50`, 1,000 **Unstratified** Bootstrap CIs)

*Fair comparator & honesty note:* Unstratified resampling lets prevalence vary (non-zero `Treat_All` CI). US-calibrated `Age_Only_USCal` and `Mod_Partial_SCORED_USCal` are degenerate/near-zero at `pt = 0.50` under `17% → 49%` prevalence shift; the fair comparators are **locally recalibrated 5-fold CV** `Age_Only_Iraq_CV_OOF` and `Mod_Partial_SCORED_Iraq_CV_OOF`. At `pt = 0.50`, `ΔZS = +0.00169` for local Platt over Zero-Shot is **negligible** (local Platt mainly eliminates the `pt = 0.20–0.30` deficit vs `Treat_All`).

| Policy | Net Benefit [Unstrat. 95% CI] | `ΔNB` vs `Age_Local` [95% CI] | `ΔNB` vs `SCORED_Local` [95% CI] | `ΔNB` vs Zero-Shot | `n=200` Holdout [p05–p95] |
|---|---:|---:|---:|---:|---:|
| `Treat_All` | -0.02080 [-0.06577, 0.02754] | — | — | — | — |
| `Age_Only_USCal` | 0.00112 [0.00000, 0.00281] | -0.07813 [-0.11075, -0.04553] | -0.05790 [-0.09332, -0.02191] | -0.10568 | — |
| `Mod_Partial_SCORED_USCal` | 0.00000 [0.00000, 0.00000] | -0.07926 [-0.11131, -0.04664] | -0.05902 [-0.09500, -0.02305] | -0.10680 | — |
| `Age_Only_Iraq_CV_OOF` | 0.07926 [0.04664, 0.11131] | +0.00000 [+0.00000, +0.00000] | +0.02024 [+0.00169, +0.03936] | -0.02754 | — |
| `Mod_Partial_SCORED_Iraq_CV_OOF` | 0.05902 [0.02305, 0.09500] | -0.02024 [-0.03936, -0.00169] | +0.00000 [+0.00000, +0.00000] | -0.04778 | — |
| `NHANES_Shared8_ZeroShot` | 0.10680 [0.07476, 0.13886] | +0.02754 [-0.00337, +0.05734] | +0.04778 [+0.01516, +0.07757] | +0.00000 | — |
| `NHANES_Shared8_Platt_CV_OOF` | 0.10849 [0.07754, 0.13886] | +0.02923 [-0.00056, +0.05902] | +0.04947 [+0.01574, +0.07982] | +0.00169 | 0.10491 [0.09797, 0.11086] |

## 2. Survey-Weighted Cox PH & Fine–Gray Competing Risks + Incremental Beyond Age (`exp19`, `B = 2,000`)

- **Composite `cohort × sdmvstra`:** `45` unique strata (`0` raw `sdmvstra` cross-cycle overlaps); full-design Rao–Wu PSU replicates subsetted **inside** each domain. *(Limitations: pooled censoring KM `G(t)` across H/I/J despite shorter `J` follow-up; unweighted Cox sensitivity draws PSUs without rescaling [`~√2` conservative CI].)*
- **`Tier_1B` FP vs TN (survey-weighted `WTMEC2YR/3`, full-design PSU 95% CIs):** All-Cause (`age+sex+cycle`) **`aHR = 2.535 [1.646, 4.217]`** | All-Cause (**full cardiometabolic**) **`aHR = 2.429 [1.428, 4.412]`** | Heart `001` **Fine–Gray `sHR = 1.222 [0.374, 8.690]`** | Combined CVD `001+005` **Fine–Gray `sHR = 1.384 [0.523, 7.632]`**.

| Incremental 5-Fold OOF Cox (All-Cause) | C-Index [95% PSU CI] | `ΔC` vs `Cox(Age)` [95% CI] | `p_holm` (`B = 2,000`) |
|---|---:|---:|---:|
| `Cox_Age_Only` | 0.8185 [0.8017, 0.8351] | ref | — |
| `Cox_Age_plus_SCORED` | 0.8248 [0.8085, 0.8413] | +0.0063 [+0.0013, +0.0114] | `0.01000` |
| `Cox_Age_plus_Tier0_Logit` | 0.8297 [0.8149, 0.8441] | +0.0112 [+0.0052, +0.0175] | `0.00900` |
| `Cox_Age_plus_Tier1B_Logit` | 0.8298 [0.8151, 0.8442] | +0.0113 [+0.0049, +0.0179] | `0.00900` |

## 3. 5-Fold Cross-Conformal / CV+ Local Recalibration (`exp20` Basrah Iraq)

*Theoretical guarantee note:* CV+ (Barber et al., 2021) has a proven worst-case coverage bound of **`1 − 2α` (`80%` at `α = 0.10`)**, not `1 − α`; empirically it achieves `~90%` (`0.902–0.906`) in finite samples here.

| Method | `n_local` | AUC | ECE [p05–p95] | 90% CKD Cov [p05–p95] | Avg Size |
|---|---:|---:|---:|---:|---:|
| `Platt_CV_Plus` | 50 | 0.6590 | 0.0415 [0.0222, 0.1024] | 0.9282 [0.852, 0.975] | 1.7769 |
| `Target_Only_CV_Plus` | 50 | 0.5746 | 0.0492 [0.0091, 0.0690] | 1.0000 [1.000, 1.000] | 2.0000 |
| `Platt_CV_Plus` | 100 | 0.6591 | 0.0449 [0.0204, 0.1075] | 0.9017 [0.821, 0.970] | 1.7000 |
| `Target_Only_CV_Plus` | 100 | 0.6137 | 0.0879 [0.0578, 0.1271] | 0.9224 [0.848, 0.993] | 1.7931 |
| `Platt_CV_Plus` | 200 | 0.6575 | 0.0356 [0.0196, 0.0603] | 0.9056 [0.852, 0.954] | 1.6646 |
| `Target_Only_CV_Plus` | 200 | 0.6309 | 0.0948 [0.0648, 0.1307] | 0.9372 [0.893, 0.981] | 1.7920 |
| `Platt_CV_Plus` | 500 | 0.6607 | 0.0297 [0.0208, 0.0404] | 0.9054 [0.873, 0.946] | 1.6875 |
| `Target_Only_CV_Plus` | 500 | 0.6501 | 0.0591 [0.0364, 0.0821] | 0.9336 [0.877, 0.961] | 1.7795 |

![3-Setting Decision Curve Analysis & Competing-Risk Forest Plot](../figures/fig26_decision_curve_and_competing_risk.png)
