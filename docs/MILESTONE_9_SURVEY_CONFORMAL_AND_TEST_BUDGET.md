# Milestone 9 — Survey-Design-Aware Group Conformal (`SD-GC-MCP`) & Fixed Lab-Test Budget Evaluation

> **Auto-generated directly from** `results/exp18_survey_conformal_and_test_budget.json` by `src/exp18_survey_weighted_conformal_and_test_budget.py`. All methods are **strictly race-free at inference** (`TIER1_COMMON_FEATURES` only). All population estimates use CDC phlebotomy weight **`WTPH2YR`** post-stratified to `BIOPRO_L` (`253.64M` adults) with **500 Rao–Wu (`m_h − 1 = 1, 2×` rescaled) PSU-cluster replicates** and replicate-level post-stratification. *(No priority/"first" claim is made.)*

## 1. Survey-Design-Aware Group-Conditional Conformal (`SD-GC-MCP`, 90% Nominal)

| Method | wCKD Cov [95% RW CI] | `18–44` wCov | `45–64` wCov | `65+` wCov | Worst Race wCov | wAvg Size | `{0}` Skip | `{0,1}` Refer |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `unweighted_class_mondrian` | 0.8791 [0.8542, 0.9037] | 0.5653 | 0.8658 | 1.0000 | 0.7976 | 1.4800 | 40.7% | 48.0% |
| `survey_weighted_class_mondrian` | 0.9170 [0.8942, 0.9392] | 0.6894 | 0.9154 | 1.0000 | 0.8148 | 1.5263 | 31.9% | 52.6% |
| `unweighted_age_class_gc_mcp` | 0.8686 [0.8369, 0.9012] | 0.8971 | 0.8317 | 0.8794 | 0.8525 | 1.5751 | 32.0% | 57.5% |
| `sd_age_class_gc_mcp` | 0.9373 [0.9125, 0.9635] | 0.9429 | 0.9181 | 0.9464 | 0.9133 | 1.7316 | 13.9% | 73.2% |

**Paired Rao–Wu difference (`sd_age_class_gc_mcp − unweighted_age_class_gc_mcp`):** `ΔwCKD = +0.0688 [+0.0526, +0.0873]`, `Δ18–44 = +0.0458 [+0.0092, +0.0906]`, `ΔSize = +0.1565 [+0.1417, +0.1726]`.

## 2. Fixed Lab-Test Budget Triage (Per 1,000 US Adults, Paired Rao–Wu 95% CIs)

| Budget | Policy | Tests / 1k | CKD Missed / 1k (`Δ` vs Ref) | Undiag. Missed / 1k | `18–44` Missed / 1k Young | wSens |
|---|---|---:|---:|---:|---:|---:|
| `Budget_SCORED_ge_4` | `Mod_Partial_SCORED_ge_4` | 335.2 | 43.9 (ref) | 39.1 | 54.0 | 0.6872 |
| `Budget_SCORED_ge_4` | `Tier_0_ZeroLab_LGBM` | 335.4 | 36.7 (-7.2 [-10.7, -3.0]) | 31.4 | 43.3 | 0.7382 |
| `Budget_SCORED_ge_4` | `Tier_1B_Common10_LGBM` | 335.3 | 33.5 (-10.4 [-14.1, -5.5]) | 28.5 | 37.6 | 0.7611 |
| `Budget_SCORED_ge_4` | `SD_GC_MCP_cal_alpha_0.380` | 430.4 | 44.4 (+0.5 [-6.1, +7.8]) | 38.7 | 18.5 | 0.6834 |
| `Budget_KDIGO_Rule` | `KDIGO_Guideline_Rule` | 460.7 | 27.8 (ref) | 24.3 | 36.2 | 0.8021 |
| `Budget_KDIGO_Rule` | `Tier_0_ZeroLab_LGBM` | 461.0 | 24.4 (-3.3 [-7.2, +0.1]) | 21.0 | 32.8 | 0.8259 |
| `Budget_KDIGO_Rule` | `Tier_1B_Common10_LGBM` | 460.8 | 24.1 (-3.7 [-7.0, -0.2]) | 20.3 | 31.9 | 0.8286 |
| `Budget_KDIGO_Rule` | `SD_GC_MCP_cal_alpha_0.425` | 465.1 | 42.2 (+14.4 [+9.4, +19.9]) | 36.8 | 17.8 | 0.6993 |

## 3. Lab Tests Saved at Matched Guideline CKD Sensitivity (Paired Rao–Wu 95% CIs)

| Matched Reference | Target wSens | Model | Ref Tests / 1k | Model Tests / 1k | Saved / 1k [95% CI] | US Millions Saved | `p` |
|---|---:|---|---:|---:|---:|---:|---:|
| `Mod_Partial_SCORED_ge_4` | 0.6872 | `Tier_0_ZeroLab_LGBM` | 335.2 | 275.3 | **59.9** [45.9, 73.3] | 15.19M | `0.00399` |
| `Mod_Partial_SCORED_ge_4` | 0.6872 | `Tier_1B_Common10_LGBM` | 335.2 | 260.6 | **74.6** [60.3, 87.7] | 18.92M | `0.00399` |
| `KDIGO_Guideline_Rule` | 0.8021 | `Tier_0_ZeroLab_LGBM` | 460.7 | 422.9 | **37.8** [27.7, 47.5] | 9.60M | `0.00399` |
| `KDIGO_Guideline_Rule` | 0.8021 | `Tier_1B_Common10_LGBM` | 460.7 | 400.3 | **60.4** [50.4, 70.7] | 15.33M | `0.00399` |

![Survey-Design-Aware Conformal & Fixed Lab-Test Budget Evaluation](../figures/fig22_survey_conformal_and_test_budget.png)
