# Core-5 Paper Post Hoc Primary Family & Canonical Result Tables

> **Auto-generated directly from** `results/exp17_core5_publication_rigor.json` by `src/exp17_core5_publication_rigor.py` (**zero manual transcription**). Every row is verified by `tests/test_milestone8.py`. Note: these 4 primary hypotheses were consolidated **post hoc** after exploratory Milestones 1–7 — not pre-registered prior to seeing the data.

## 1. Post Hoc Primary Hypothesis Family (4 Confirmatory Tests, Holm-Bonferroni)

| Hypothesis | Comparison | Primary Metric | Estimate | 95% CI | `p_raw` | `p_holm` | Secondary Note |
|---|---|---|---:|---:|---:|---:|---|
| `H1_NaturalPrev_vs_RecalROTL` | lgbm_j_platt minus lgbm_j_ro_tl_platt | `delta_ece_10q` | `-0.0022` | `[-0.0086, +0.0066]` | `0.76523` | **`1.00000`** | Null after recalibration (uncal RO+TL repl. dECE=-0.2152); seed42 dAUC=+0.0046, 10-seed mean dAUC=+0.0024 |
| `H2_MultiCycle_Scaling` | lgbm_hij_platt minus lgbm_j_platt | `delta_roc_auc` | `+0.0059` | `[+0.0018, +0.0099]` | `0.00999` | **`0.02997`** | NHANES 2013-18 (15,745) vs 2017-18 (5,016) -> blind 2021-23 |
| `H3_RaoWu_WTPH2YR_vs_SCORED` | Tier_1B_LGBM minus Mod_Partial_SCORED_2007 | `delta_poststrat_wAUC` | `+0.0324` | `[+0.0174, +0.0446]` | `0.00399` | **`0.01596`** | Rao-Wu (m_h-1=1, 2x scale, repl. post-strat); dNB@0.167=+0.0142 [+0.0076, +0.0190] |
| `H4_CrossTask_Tawam_NadeauBengio` | stacking_transfer minus mumu_retrain_ro_tl (50 splits) | `mean_delta_roc_auc` | `+0.0326` | `[-0.0778, +0.1430]` | `0.55592` | **`1.00000`** | NB t=0.593 (df=49); dBrier=-0.0292 [-0.0682, +0.0098], p=0.13877 |

### Descriptive Subgroup Conformal Summary (`18–44` CKD, No Tautological p-Value)

- `class_mondrian_cp` → `age_class_gc_mcp` (exact rank, race-free, `n_pos = 115`): `0.5652` → **`0.9043`** (`Δ = +0.3391` `[+0.2607, +0.4263]`), overall `(0, 1)` referral `53.55%` → `58.45%`.
- *Reported descriptively without a hypothesis-test p-value because looser young-adult quantiles produce nested prediction sets where paired coverage differences are non-negative by construction.*

## 2. Exact Finite-Sample vs Legacy Conservative Conformal Rank (10 Splits, 90% Nominal)

| Method | Rank Rule | CKD Cov (Mean ± SD) | `18–44` Cov | `45–64` Cov | `65+` Cov | Worst Race | Avg Size | `{0}` Skip | `{0,1}` Refer |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `class_mondrian_cp` | `exact_finite_sample` | 0.9181 ± 0.0098 | 0.5670 | 0.8922 | 0.9997 | 0.8421 | 1.5195 | 31.7% | 51.9% |
| `age_class_gc_mcp` | `exact_finite_sample` | 0.8690 ± 0.0205 | 0.8965 | 0.8711 | 0.8625 | 0.8483 | 1.5914 | 29.4% | 59.1% |
| `class_mondrian_cp` | `legacy_conservative` | 0.9197 ± 0.0092 | 0.5730 | 0.8953 | 0.9998 | 0.8437 | 1.5264 | 31.1% | 52.6% |
| `age_class_gc_mcp` | `legacy_conservative` | 0.8753 ± 0.0179 | 0.9000 | 0.8781 | 0.8691 | 0.8553 | 1.6058 | 28.1% | 60.6% |

## 3. Race-Free Deployable Default vs Race-Aware Variants (Own Conformal Cal., 1,000 Boot CIs)

> Each variant is conformalized on its **own** calibration probabilities (`80/20` split of `NHANES 2013–2018`, `fit=12,596 / cal=3,149`, distinct from full-dev Part E). Note: percentile bootstrap CIs on min/max subgroup statistics (`Max |CITL|`, `Worst Age/Race`) can be slightly biased.

| Variant | Race at Inf.? | ROC-AUC [95% CI] | ECE [95% CI] | Max Race `\|CITL\|` | Avg Size (`Δ` vs Default) | `{0,1}` Refer (`Δ`) | Worst Age | Worst Race |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Default_RaceFree__GlobalPlatt_AgeClassGC` | `No (Default)` | 0.8024 [0.7866, 0.8177] | 0.0157 [0.0133, 0.0266] | 0.0425 | 1.5845 (+0.0000) | 58.45% (+0.00%) | 0.848 | 0.849 |
| `RaceFree__AgeSexMultical_AgeClassGC` | `No (Default)` | 0.8032 [0.7874, 0.8184] | 0.0169 [0.0134, 0.0274] | 0.0422 | 1.5794 (-0.0051) | 57.94% (-0.51%) | 0.832 | 0.844 |
| `RaceAware_Prob__RaceAgeMultical_AgeClassGC` | `Yes` | 0.8056 [0.7900, 0.8211] | 0.0150 [0.0116, 0.0247] | 0.0250 | 1.5796 (-0.0049) | 57.96% (-0.49%) | 0.840 | 0.783 |
| `RaceAware_Conf__GlobalPlatt_MaxEnvelopeGC` | `Yes` | 0.8024 [0.7866, 0.8177] | 0.0157 [0.0133, 0.0266] | 0.0425 | 1.7634 (+0.1789) | 76.34% (+17.89%) | 0.871 | 0.949 |

> Note: `RaceAware_Prob__RaceAgeMultical_AgeClassGC` degrades worst-race CKD coverage (`0.849 → 0.783`) and its `delta_max_race_abs_citl` CI spans/touches zero; **`Default_RaceFree__GlobalPlatt_AgeClassGC` remains the recommended deployable default**.

## 4. CDC `WTPH2YR` Rao–Wu PSU-Cluster Bootstrap (500 Reps; Raw `232.27M` vs Post-Stratified `253.64M`)

Uses CDC phlebotomy weight **`WTPH2YR`** (`BIOPRO_L` + `DEMO_L` adult target = `253.64M`, `n = 6337`). Each replicate draws `m_h - 1 = 1` PSU per stratum (15 strata) with `2.0×` weight rescaling and **re-estimates post-stratification scaling inside each replicate** (2-way fallback triggered in `0` / `500` reps). Matched-workload (`48.3%`) paired difference (`Tier_1B − Mod_Partial_SCORED_ge_4`): **`+3.26M [+1.70, +4.55]`** (`p = 0.00399`, post-stratified) / **`+3.00M [+1.61, +4.30]`** (raw).

> Note: `wECE` reports point estimate ± Rao–Wu SD only (no percentile CI, because L1 ECE bootstrap distributions are upwardly biased in finite PSU replicates).

| Weight Basis | Model | wROC-AUC [95% CI] | wPR-AUC [95% CI] | wECE (± RW SD) | Undiag. Detected (Millions) [95% CI] |
|---|---|---:|---:|---:|---:|
| `raw_wtph2yr` | `Mod_Partial_SCORED_2007` | 0.7769 [0.7530, 0.7999] | 0.3834 [0.3512, 0.4209] | 0.0224 (± 0.0042) | 18.38M [16.15, 20.39] |
| `raw_wtph2yr` | `Tier_1B_matched_to_SCORED_ge_4` | 0.8095 [0.7870, 0.8313] | 0.4843 [0.4341, 0.5351] | 0.0128 (± 0.0040) | 21.37M [19.42, 23.62] |
| `raw_wtph2yr` | `Tier_0_ZeroLab_LGBM` | 0.8045 [0.7809, 0.8259] | 0.4550 [0.4169, 0.4970] | 0.0131 (± 0.0032) | 19.22M [17.28, 21.35] |
| `raw_wtph2yr` | `Tier_1B_Common10_LGBM_global` | 0.8095 [0.7870, 0.8313] | 0.4843 [0.4341, 0.5351] | 0.0128 (± 0.0040) | 19.27M [17.55, 21.18] |
| `raw_wtph2yr` | `Tier_1B_Common10_LGBM_race_age_mc` | 0.8124 [0.7895, 0.8334] | 0.4874 [0.4372, 0.5382] | 0.0141 (± 0.0042) | 19.16M [17.46, 21.08] |
| `raw_wtph2yr` | `Tier_1C_CBC_LGBM` | 0.8103 [0.7867, 0.8317] | 0.4861 [0.4381, 0.5348] | 0.0152 (± 0.0039) | 19.28M [17.39, 21.40] |
| `raw_wtph2yr` | `KDIGO_Guideline_Rule` | — | — | — | 21.84M [20.03, 23.71] |
| `post_stratified_wtph2yr` | `Mod_Partial_SCORED_2007` | 0.7772 [0.7545, 0.7992] | 0.3854 [0.3496, 0.4257] | 0.0237 (± 0.0041) | 20.20M [18.48, 22.20] |
| `post_stratified_wtph2yr` | `Tier_1B_matched_to_SCORED_ge_4` | 0.8097 [0.7855, 0.8319] | 0.4859 [0.4312, 0.5395] | 0.0128 (± 0.0041) | 23.46M [21.66, 25.17] |
| `post_stratified_wtph2yr` | `Tier_0_ZeroLab_LGBM` | 0.8047 [0.7811, 0.8257] | 0.4564 [0.4140, 0.5008] | 0.0131 (± 0.0032) | 21.10M [19.51, 22.77] |
| `post_stratified_wtph2yr` | `Tier_1B_Common10_LGBM_global` | 0.8097 [0.7855, 0.8319] | 0.4859 [0.4312, 0.5395] | 0.0128 (± 0.0041) | 21.17M [19.49, 22.87] |
| `post_stratified_wtph2yr` | `Tier_1B_Common10_LGBM_race_age_mc` | 0.8127 [0.7882, 0.8346] | 0.4890 [0.4351, 0.5418] | 0.0135 (± 0.0044) | 21.06M [19.47, 22.69] |
| `post_stratified_wtph2yr` | `Tier_1C_CBC_LGBM` | 0.8105 [0.7862, 0.8320] | 0.4875 [0.4369, 0.5395] | 0.0151 (± 0.0040) | 21.19M [19.65, 22.70] |
| `post_stratified_wtph2yr` | `KDIGO_Guideline_Rule` | — | — | — | 23.96M [22.11, 25.92] |

## 5. 50-Split Cross-Task Transfer (`US Prevalent` → `UAE Tawam 9-Yr Incident`, LightGBM)

> Caveat: NHANES source is prevalent CKD Stage 3–5 while Tawam target is 9-year incident CKD Stage 3–5 (`event_ckd35`). Nadeau–Bengio corrected resampled t-test (`stacking − RO+TL`, `df=49`): `ΔAUC = +0.0326 [-0.0778, +0.1430]` (`p = 0.55592`), `ΔBrier = -0.0292 [-0.0682, +0.0098]` (`p = 0.13877`).

| Strategy | ROC-AUC (Mean ± SD) [95% Split Range] | PR-AUC (Mean ± SD) | Brier (Mean ± SD) | ECE (Mean ± SD) |
|---|---:|---:|---:|---:|
| `zero_shot_source` | 0.7611 ± 0.0132 [0.7446, 0.7909] | 0.2635 ± 0.0199 | 0.0952 ± 0.0011 | 0.0480 ± 0.0042 |
| `mumu_retrain_ro_tl` | 0.7841 ± 0.0317 [0.7338, 0.8387] | 0.3134 ± 0.0415 | 0.1167 ± 0.0105 | 0.0928 ± 0.0182 |
| `regularized_stacking_transfer` | 0.8167 ± 0.0212 [0.7555, 0.8417] | 0.3595 ± 0.0316 | 0.0875 ± 0.0022 | 0.0349 ± 0.0077 |

## 6. 10-Seed Algorithmic/CV Stability (`seeds 42..51`)

> Note: Captures LightGBM `colsample_bytree=0.8` + 5-fold CV-split randomness (`subsample_freq=0` default, matching `exp4`/`exp8`), **not** data-sampling uncertainty.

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
| `core1__lgbm_j_only_smote_platt` | `roc_auc` | 10 | 0.7896 ± 0.0014 | [0.7875, 0.7913] |
| `core1__lgbm_j_only_smote_platt` | `pr_auc` | 10 | 0.4830 ± 0.0031 | [0.4784, 0.4885] |
| `core1__lgbm_j_only_smote_platt` | `brier` | 10 | 0.1153 ± 0.0003 | [0.1149, 0.1160] |
| `core1__lgbm_j_only_smote_platt` | `ece_10q` | 10 | 0.0183 ± 0.0025 | [0.0149, 0.0234] |
| `core1__lgbm_j_only_smote_platt` | `nb_167` | 10 | 0.0819 ± 0.0010 | [0.0804, 0.0837] |
| `core1__lgbm_j_only_ro_tl` | `roc_auc` | 10 | 0.7948 ± 0.0014 | [0.7928, 0.7969] |
| `core1__lgbm_j_only_ro_tl` | `pr_auc` | 10 | 0.4861 ± 0.0035 | [0.4800, 0.4922] |
| `core1__lgbm_j_only_ro_tl` | `brier` | 10 | 0.1756 ± 0.0011 | [0.1739, 0.1772] |
| `core1__lgbm_j_only_ro_tl` | `ece_10q` | 10 | 0.2317 ± 0.0024 | [0.2279, 0.2350] |
| `core1__lgbm_j_only_ro_tl` | `nb_167` | 10 | 0.0268 ± 0.0029 | [0.0227, 0.0316] |
| `core1__lgbm_j_only_ro_tl_platt` | `roc_auc` | 10 | 0.7948 ± 0.0014 | [0.7928, 0.7969] |
| `core1__lgbm_j_only_ro_tl_platt` | `pr_auc` | 10 | 0.4861 ± 0.0035 | [0.4800, 0.4922] |
| `core1__lgbm_j_only_ro_tl_platt` | `brier` | 10 | 0.1143 ± 0.0003 | [0.1137, 0.1147] |
| `core1__lgbm_j_only_ro_tl_platt` | `ece_10q` | 10 | 0.0205 ± 0.0023 | [0.0174, 0.0238] |
| `core1__lgbm_j_only_ro_tl_platt` | `nb_167` | 10 | 0.0813 ± 0.0009 | [0.0799, 0.0831] |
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

![Milestone 8 Core-5 Statistical Rigor (Dot-and-CI Summary)](../figures/fig21_core5_publication_rigor.png)
