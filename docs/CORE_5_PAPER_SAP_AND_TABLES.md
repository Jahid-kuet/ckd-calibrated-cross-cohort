# Core-5 Paper Statistical Analysis Plan & Canonical Result Tables

> **Auto-generated directly from** `results/exp17_core5_publication_rigor.json` by `src/exp17_core5_publication_rigor.py` (**zero manual transcription**). Every row is verified by `tests/test_milestone8.py`. This is a verified results registry — **not** a manuscript draft.

## 1. Pre-Specified 5-Hypothesis Primary Family (Holm-Bonferroni Adjusted)

| Hypothesis | Comparison | Primary Metric | Estimate | 95% CI | `p_raw` | `p_holm` | Secondary Note |
|---|---|---|---:|---:|---:|---:|---|
| `H1_Calibration_vs_ROTL` | lgbm_j_platt minus lgbm_j_ro_tl | `delta_ece_10q` | `-0.2152` | `[-0.2208, -0.2030]` | `0.00000` | **`0.00000`** | delta_NB@0.167=+0.0610 [+0.0559, +0.0661] |
| `H2_MultiCycle_Scaling` | lgbm_hij_platt minus lgbm_j_platt | `delta_roc_auc` | `+0.0059` | `[+0.0018, +0.0099]` | `0.00800` | **`0.00800`** | NHANES 2013-18 (15,745) vs 2017-18 (5,016) -> blind 2021-23 |
| `H3_SurveyWeighted_vs_SCORED` | Tier_1B_LGBM minus Mod_Partial_SCORED_2007 | `delta_poststrat_wAUC` | `+0.0315` | `[+0.0220, +0.0407]` | `0.00000` | **`0.00000`** | delta_wNB@0.167=+0.0140 [+0.0099, +0.0177] (PSU boot B=500) |
| `H4_RaceFree_Conformal_18_44` | age_class_gc_mcp minus class_mondrian_cp (exact rank) | `delta_ckd_cov_18_44` | `+0.3391` | `[+0.2607, +0.4263]` | `0.00000` | **`0.00000`** | n_pos_18_44=115, race_at_inference=False |
| `H5_CrossTask_Tawam_Transfer` | stacking_transfer minus mumu_retrain_ro_tl (50 splits) | `mean_delta_roc_auc` | `+0.0326` | `[-0.0056, +0.0737]` | `0.00000` | **`0.00000`** | mean_delta_brier=-0.0292 (US prev -> UAE 9-yr incident) |

## 2. Exact Finite-Sample vs Legacy Conservative Conformal Rank (10 Splits, 90% Nominal)

| Method | Rank Rule | CKD Cov (Mean ± SD) | `18–44` Cov | `45–64` Cov | `65+` Cov | Worst Race | Avg Size | `{0}` Skip | `{0,1}` Refer |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `class_mondrian_cp` | `exact_finite_sample` | 0.9181 ± 0.0098 | 0.5670 | 0.8922 | 0.9997 | 0.8421 | 1.5195 | 31.7% | 51.9% |
| `age_class_gc_mcp` | `exact_finite_sample` | 0.8690 ± 0.0205 | 0.8965 | 0.8711 | 0.8625 | 0.8483 | 1.5914 | 29.4% | 59.1% |
| `class_mondrian_cp` | `legacy_conservative` | 0.9197 ± 0.0092 | 0.5730 | 0.8953 | 0.9998 | 0.8437 | 1.5264 | 31.1% | 52.6% |
| `age_class_gc_mcp` | `legacy_conservative` | 0.8753 ± 0.0179 | 0.9000 | 0.8781 | 0.8691 | 0.8553 | 1.6058 | 28.1% | 60.6% |

## 3. Race-Free Deployable Default vs Race-Aware Variants (1,000 Stratified Bootstrap CIs)

| Variant | Race at Inf.? | ROC-AUC [95% CI] | ECE [95% CI] | Max Race `\|CITL\|` | NH Black CITL | Worst Age Cov | Worst Race Cov | Avg Size | `{0,1}` Refer |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Default_RaceFree__GlobalPlatt_AgeClassGC` | `No (Default)` | 0.8024 [0.7866, 0.8177] | 0.0157 [0.0133, 0.0266] | 0.0425 | -0.0425 | 0.848 | 0.849 | 1.585 | 58.4% |
| `RaceFree__AgeSexMultical_AgeClassGC` | `No (Default)` | 0.8032 [0.7874, 0.8184] | 0.0169 [0.0134, 0.0274] | 0.0422 | -0.0422 | 0.848 | 0.849 | 1.585 | 58.4% |
| `RaceAware_Prob__RaceAgeMultical_AgeClassGC` | `Yes` | 0.8056 [0.7900, 0.8211] | 0.0150 [0.0116, 0.0247] | 0.0250 | -0.0170 | 0.848 | 0.849 | 1.585 | 58.4% |
| `RaceAware_Conf__GlobalPlatt_MaxEnvelopeGC` | `Yes` | 0.8024 [0.7866, 0.8177] | 0.0157 [0.0133, 0.0266] | 0.0425 | -0.0425 | 0.871 | 0.949 | 1.763 | 76.3% |

## 4. CDC Complex-Survey PSU-Stratified Bootstrap (500 Reps; Raw `221.33M` vs Post-Stratified `253.82M`)

Post-stratification scheme: `age_band_x_sex_x_race_eth` (36 cells, `DEMO_L` adult target = `253.82M`, `n = 8153`).

| Weight Basis | Model | wROC-AUC [95% CI] | wPR-AUC [95% CI] | wECE [95% CI] | Undiag. Detected (Millions) [95% CI] |
|---|---|---:|---:|---:|---:|
| `raw_wtmec2yr` | `Mod_Partial_SCORED_2007` | 0.7783 [0.7620, 0.7948] | 0.3844 [0.3592, 0.4117] | 0.0224 [0.0177, 0.0304] | 17.59M [15.90, 18.91] |
| `raw_wtmec2yr` | `Tier_0_ZeroLab_LGBM` | 0.8054 [0.7896, 0.8203] | 0.4537 [0.4265, 0.4852] | 0.0138 [0.0126, 0.0223] | 18.36M [16.68, 19.75] |
| `raw_wtmec2yr` | `Tier_1B_Common10_LGBM_global` | 0.8101 [0.7939, 0.8264] | 0.4822 [0.4458, 0.5233] | 0.0131 [0.0107, 0.0226] | 18.37M [16.81, 19.57] |
| `raw_wtmec2yr` | `Tier_1B_Common10_LGBM_race_age_mc` | 0.8131 [0.7969, 0.8290] | 0.4854 [0.4488, 0.5254] | 0.0147 [0.0103, 0.0230] | 18.24M [16.68, 19.43] |
| `raw_wtmec2yr` | `Tier_1C_CBC_LGBM` | 0.8113 [0.7944, 0.8274] | 0.4855 [0.4508, 0.5225] | 0.0157 [0.0108, 0.0232] | 18.38M [16.66, 19.66] |
| `raw_wtmec2yr` | `KDIGO_Guideline_Rule` | — | — | — | 20.80M [19.40, 22.09] |
| `post_stratified_wtmec2yr` | `Mod_Partial_SCORED_2007` | 0.7794 [0.7633, 0.7956] | 0.3871 [0.3612, 0.4149] | 0.0224 [0.0175, 0.0303] | 20.21M [18.24, 21.83] |
| `post_stratified_wtmec2yr` | `Tier_0_ZeroLab_LGBM` | 0.8062 [0.7903, 0.8212] | 0.4561 [0.4276, 0.4888] | 0.0137 [0.0125, 0.0222] | 21.09M [19.19, 22.74] |
| `post_stratified_wtmec2yr` | `Tier_1B_Common10_LGBM_global` | 0.8109 [0.7944, 0.8269] | 0.4849 [0.4472, 0.5269] | 0.0134 [0.0109, 0.0227] | 21.13M [19.30, 22.54] |
| `post_stratified_wtmec2yr` | `Tier_1B_Common10_LGBM_race_age_mc` | 0.8139 [0.7973, 0.8300] | 0.4880 [0.4497, 0.5295] | 0.0143 [0.0104, 0.0231] | 20.98M [19.16, 22.39] |
| `post_stratified_wtmec2yr` | `Tier_1C_CBC_LGBM` | 0.8120 [0.7951, 0.8279] | 0.4878 [0.4518, 0.5257] | 0.0157 [0.0113, 0.0233] | 21.15M [19.13, 22.64] |
| `post_stratified_wtmec2yr` | `KDIGO_Guideline_Rule` | — | — | — | 23.90M [22.21, 25.43] |

## 5. 50-Split Cross-Task Transfer (`US Prevalent` → `UAE Tawam 9-Yr Incident`, LightGBM)

> Caveat: NHANES source label is prevalent CKD Stage 3–5 whereas Tawam target is 9-year incident CKD Stage 3–5 (`event_ckd35`).

| Strategy | ROC-AUC (Mean ± SD) [95% CI] | PR-AUC (Mean ± SD) | Brier (Mean ± SD) | ECE (Mean ± SD) |
|---|---:|---:|---:|---:|
| `zero_shot_source` | 0.7611 ± 0.0132 [0.7446, 0.7909] | 0.2635 ± 0.0199 | 0.0952 ± 0.0011 | 0.0480 ± 0.0042 |
| `mumu_retrain_ro_tl` | 0.7841 ± 0.0317 [0.7338, 0.8387] | 0.3134 ± 0.0415 | 0.1167 ± 0.0105 | 0.0928 ± 0.0182 |
| `regularized_stacking_transfer` | 0.8167 ± 0.0212 [0.7555, 0.8417] | 0.3595 ± 0.0316 | 0.0875 ± 0.0022 | 0.0349 ± 0.0077 |

## 6. 10-Seed Stability Summary (`seeds 42..51`)

| Core / Model | Metric | Seeds | Mean ± SD | [Min, Max] |
|---|---|---:|---:|---:|
| `core3__Mod_Partial_SCORED_2007` | `roc_auc` | 1 | 0.7688 ± 0.0000 | [0.7688, 0.7688] |
| `core3__Mod_Partial_SCORED_2007` | `pr_auc` | 1 | 0.4100 ± 0.0000 | [0.4100, 0.4100] |
| `core3__Mod_Partial_SCORED_2007` | `brier` | 1 | 0.1203 ± 0.0000 | [0.1203, 0.1203] |
| `core3__Mod_Partial_SCORED_2007` | `ece_10q` | 1 | 0.0321 ± 0.0000 | [0.0321, 0.0321] |
| `core3__Mod_Partial_SCORED_2007` | `nb_167` | 1 | 0.0679 ± 0.0000 | [0.0679, 0.0679] |
| `core1__lgbm_j_only_platt` | `roc_auc` | 10 | 0.7972 ± 0.0005 | [0.7963, 0.7981] |
| `core1__lgbm_j_only_platt` | `pr_auc` | 10 | 0.4920 ± 0.0016 | [0.4901, 0.4943] |
| `core1__lgbm_j_only_platt` | `brier` | 10 | 0.1136 ± 0.0001 | [0.1134, 0.1138] |
| `core1__lgbm_j_only_platt` | `ece_10q` | 10 | 0.0194 ± 0.0015 | [0.0168, 0.0221] |
| `core1__lgbm_j_only_platt` | `nb_167` | 10 | 0.0830 ± 0.0006 | [0.0820, 0.0838] |
| `core1__lgbm_hij_platt` | `roc_auc` | 10 | 0.8027 ± 0.0003 | [0.8022, 0.8033] |
| `core1__lgbm_hij_platt` | `pr_auc` | 10 | 0.5035 ± 0.0010 | [0.5021, 0.5049] |
| `core1__lgbm_hij_platt` | `brier` | 10 | 0.1124 ± 0.0001 | [0.1123, 0.1125] |
| `core1__lgbm_hij_platt` | `ece_10q` | 10 | 0.0125 ± 0.0013 | [0.0106, 0.0144] |
| `core1__lgbm_hij_platt` | `nb_167` | 10 | 0.0843 ± 0.0004 | [0.0839, 0.0849] |
| `core1__lgbm_j_only_smote` | `roc_auc` | 10 | 0.7896 ± 0.0014 | [0.7875, 0.7913] |
| `core1__lgbm_j_only_smote` | `pr_auc` | 10 | 0.4830 ± 0.0031 | [0.4784, 0.4885] |
| `core1__lgbm_j_only_smote` | `brier` | 10 | 0.1516 ± 0.0015 | [0.1500, 0.1543] |
| `core1__lgbm_j_only_smote` | `ece_10q` | 10 | 0.1720 ± 0.0035 | [0.1676, 0.1800] |
| `core1__lgbm_j_only_smote` | `nb_167` | 10 | 0.0519 ± 0.0024 | [0.0462, 0.0543] |
| `core1__lgbm_j_only_ro_tl` | `roc_auc` | 10 | 0.7948 ± 0.0014 | [0.7928, 0.7969] |
| `core1__lgbm_j_only_ro_tl` | `pr_auc` | 10 | 0.4861 ± 0.0035 | [0.4800, 0.4922] |
| `core1__lgbm_j_only_ro_tl` | `brier` | 10 | 0.1756 ± 0.0011 | [0.1739, 0.1772] |
| `core1__lgbm_j_only_ro_tl` | `ece_10q` | 10 | 0.2317 ± 0.0024 | [0.2279, 0.2350] |
| `core1__lgbm_j_only_ro_tl` | `nb_167` | 10 | 0.0268 ± 0.0029 | [0.0227, 0.0316] |
| `core1__xgb_j_only_platt` | `roc_auc` | 10 | 0.7989 ± 0.0009 | [0.7975, 0.8002] |
| `core1__xgb_j_only_platt` | `pr_auc` | 10 | 0.4916 ± 0.0017 | [0.4879, 0.4939] |
| `core1__xgb_j_only_platt` | `brier` | 10 | 0.1134 ± 0.0002 | [0.1132, 0.1137] |
| `core1__xgb_j_only_platt` | `ece_10q` | 10 | 0.0186 ± 0.0017 | [0.0158, 0.0207] |
| `core1__xgb_j_only_platt` | `nb_167` | 10 | 0.0834 ± 0.0007 | [0.0821, 0.0843] |
| `core1__xgb_hij_platt` | `roc_auc` | 10 | 0.8025 ± 0.0006 | [0.8018, 0.8035] |
| `core1__xgb_hij_platt` | `pr_auc` | 10 | 0.5013 ± 0.0011 | [0.5000, 0.5036] |
| `core1__xgb_hij_platt` | `brier` | 10 | 0.1126 ± 0.0001 | [0.1124, 0.1128] |
| `core1__xgb_hij_platt` | `ece_10q` | 10 | 0.0146 ± 0.0014 | [0.0122, 0.0164] |
| `core1__xgb_hij_platt` | `nb_167` | 10 | 0.0845 ± 0.0004 | [0.0840, 0.0853] |
| `core1__xgb_j_only_ro_tl` | `roc_auc` | 10 | 0.7961 ± 0.0010 | [0.7945, 0.7980] |
| `core1__xgb_j_only_ro_tl` | `pr_auc` | 10 | 0.4873 ± 0.0035 | [0.4815, 0.4931] |
| `core1__xgb_j_only_ro_tl` | `brier` | 10 | 0.1736 ± 0.0011 | [0.1716, 0.1753] |
| `core1__xgb_j_only_ro_tl` | `ece_10q` | 10 | 0.2275 ± 0.0024 | [0.2233, 0.2308] |
| `core1__xgb_j_only_ro_tl` | `nb_167` | 10 | 0.0298 ± 0.0024 | [0.0264, 0.0334] |
| `core3__Tier_0_ZeroLab_LGBM` | `roc_auc` | 10 | 0.7982 ± 0.0005 | [0.7976, 0.7988] |
| `core3__Tier_0_ZeroLab_LGBM` | `pr_auc` | 10 | 0.4867 ± 0.0017 | [0.4842, 0.4894] |
| `core3__Tier_0_ZeroLab_LGBM` | `brier` | 10 | 0.1138 ± 0.0001 | [0.1136, 0.1140] |
| `core3__Tier_0_ZeroLab_LGBM` | `ece_10q` | 10 | 0.0189 ± 0.0011 | [0.0171, 0.0205] |
| `core3__Tier_0_ZeroLab_LGBM` | `nb_167` | 10 | 0.0824 ± 0.0006 | [0.0812, 0.0833] |
| `core3__Tier_1B_Common10_LGBM` | `roc_auc` | 10 | 0.8027 ± 0.0003 | [0.8022, 0.8033] |
| `core3__Tier_1B_Common10_LGBM` | `pr_auc` | 10 | 0.5035 ± 0.0010 | [0.5021, 0.5049] |
| `core3__Tier_1B_Common10_LGBM` | `brier` | 10 | 0.1124 ± 0.0001 | [0.1123, 0.1125] |
| `core3__Tier_1B_Common10_LGBM` | `ece_10q` | 10 | 0.0125 ± 0.0013 | [0.0106, 0.0144] |
| `core3__Tier_1B_Common10_LGBM` | `nb_167` | 10 | 0.0843 ± 0.0004 | [0.0839, 0.0849] |
| `core3__Tier_1C_CBC_LGBM` | `roc_auc` | 10 | 0.8048 ± 0.0003 | [0.8044, 0.8054] |
| `core3__Tier_1C_CBC_LGBM` | `pr_auc` | 10 | 0.5107 ± 0.0019 | [0.5069, 0.5130] |
| `core3__Tier_1C_CBC_LGBM` | `brier` | 10 | 0.1117 ± 0.0001 | [0.1116, 0.1119] |
| `core3__Tier_1C_CBC_LGBM` | `ece_10q` | 10 | 0.0148 ± 0.0015 | [0.0126, 0.0180] |
| `core3__Tier_1C_CBC_LGBM` | `nb_167` | 10 | 0.0835 ± 0.0004 | [0.0828, 0.0841] |
| `core5__global_platt_racefree` | `roc_auc` | 10 | 0.8027 ± 0.0003 | [0.8022, 0.8033] |
| `core5__global_platt_racefree` | `brier` | 10 | 0.1124 ± 0.0001 | [0.1123, 0.1125] |
| `core5__global_platt_racefree` | `ece_10q` | 10 | 0.0125 ± 0.0013 | [0.0106, 0.0144] |
| `core5__global_platt_racefree` | `max_race_abs_citl` | 10 | 0.0442 ± 0.0005 | [0.0434, 0.0447] |
| `core5__global_platt_racefree` | `nh_black_citl` | 10 | -0.0442 ± 0.0005 | [-0.0447, -0.0434] |
| `core5__age_sex_multical_racefree` | `roc_auc` | 10 | 0.8033 ± 0.0003 | [0.8028, 0.8038] |
| `core5__age_sex_multical_racefree` | `brier` | 10 | 0.1124 ± 0.0001 | [0.1123, 0.1125] |
| `core5__age_sex_multical_racefree` | `ece_10q` | 10 | 0.0145 ± 0.0010 | [0.0120, 0.0155] |
| `core5__age_sex_multical_racefree` | `max_race_abs_citl` | 10 | 0.0438 ± 0.0005 | [0.0429, 0.0442] |
| `core5__age_sex_multical_racefree` | `nh_black_citl` | 10 | -0.0438 ± 0.0005 | [-0.0442, -0.0429] |
| `core5__race_age_multical_raceaware` | `roc_auc` | 10 | 0.8051 ± 0.0003 | [0.8045, 0.8056] |
| `core5__race_age_multical_raceaware` | `brier` | 10 | 0.1118 ± 0.0001 | [0.1116, 0.1119] |
| `core5__race_age_multical_raceaware` | `ece_10q` | 10 | 0.0118 ± 0.0009 | [0.0107, 0.0135] |
| `core5__race_age_multical_raceaware` | `max_race_abs_citl` | 10 | 0.0207 ± 0.0007 | [0.0195, 0.0217] |
| `core5__race_age_multical_raceaware` | `nh_black_citl` | 10 | -0.0187 ± 0.0004 | [-0.0191, -0.0179] |

![Milestone 8 Core-5 Publication Rigor Summary](../figures/fig21_core5_publication_rigor.png)
