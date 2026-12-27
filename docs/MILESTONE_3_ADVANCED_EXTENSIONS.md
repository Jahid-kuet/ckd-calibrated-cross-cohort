# Milestone 3 — Journal-Grade Methodological Extensions (Technical Log)

> **Scope note:** This document is a concise, auditable technical experiment log — **not** a manuscript draft. Every number below is generated deterministically (`seed=42`) from legal public datasets and verified by `pytest tests/ -v`.

---

## 1. Expanded Multi-Cycle Public Cohorts (**21,261** US Adults + UAE Tawam)

| Cohort | Cycle / Source | n | KDIGO CKD | Stage 3–5 (`eGFR < 60`) | Role |
|---|---|---:|---:|---:|---|
| `NHANES_H` | 2013–2014 (`*_H.xpt`) | 5,480 | 907 (16.55%) | 403 (7.35%) | Dev (multi-cycle) |
| `NHANES_I` | 2015–2016 (`*_I.xpt`) | 5,249 | 861 (16.40%) | 357 (6.80%) | Dev (multi-cycle) |
| `NHANES_J` | 2017–2018 (`*_J.xpt`) | 5,016 | 938 (18.70%) | 411 (8.19%) | Dev (multi-cycle) |
| **`NHANES_DEV_2013_2018`** | Pooled `H + I + J` | **15,745** | **2,706 (17.19%)** | **1,171 (7.44%)** | **Primary Dev Cohort** |
| **`NHANES_L`** | 2021–2023 (`*_L.xpt`) | **5,516** | **947 (17.17%)** | **454 (8.23%)** | **Strictly Blind Temporal Test** |
| `TAWAM_UAE` | PLOS One 2018 (`s002.xlsx`) | 491 | — | 56 (11.41% incident) | Geographic/Clinical Shift |
| `UCI-857` | Enam Medical College (BD) | 200 | 128 (64.00%) | — | Literature Audit Only |

- **Zero patient leakage:** All 6 pairwise `SEQN` intersections across `H, I, J, L` are confirmed **`0`**.
- **Feature missingness:** `< 4.4%` across all 4 NHANES cycles on every `TIER1_COMMON_FEATURES` variable.
- **Strict leakage exclusion:** `ckd_awareness_kiq022` (`KIQ_U_*.xpt`) is strictly listed in `EXCLUDED_LEAKAGE_FEATURES` and used **only** for post-hoc screening-yield evaluation.

---

## 2. Experiment 4 — Multi-Cycle Scaling, Multicalibration Fairness & Undiagnosed CKD Yield

Script: [exp4_multicalibration_fairness.py](../src/exp4_multicalibration_fairness.py) | Outputs: `results/exp4_*`

### 2.1 Decade-Long Temporal Drift & Scaling (Blind `NHANES 2021–2023`, n = 5,516)
| Model | Split | Train n → Test n | ROC-AUC | PR-AUC | Brier | ECE (10q) | CITL |
|---|---|---:|---:|---:|---:|---:|---:|
| `lgbm` | `H → I` (rolling) | 5,480 → 5,249 | 0.7984 | 0.4761 | 0.1096 | 0.0147 | +0.0128 |
| `lgbm` | `H+I → J` (rolling) | 10,729 → 5,016 | 0.7951 | 0.4956 | 0.1218 | 0.0076 | −0.0020 |
| `lgbm` | `J only → L` | 5,016 → 5,516 | 0.7973 | 0.4943 | 0.1135 | 0.0198 | +0.0124 |
| `lgbm` | `I+J → L` | 10,265 → 5,516 | 0.8003 | 0.4974 | 0.1128 | 0.0106 | +0.0067 |
| **`lgbm`** | **`H+I+J → L`** | **15,745 → 5,516** | **0.8033** | **0.5041** | **0.1123** | **0.0132** | **+0.0095** |
| `xgb` | `J only → L` | 5,016 → 5,516 | 0.7991 | 0.4930 | 0.1133 | 0.0171 | +0.0124 |
| **`xgb`** | **`H+I+J → L`** | **15,745 → 5,516** | **0.8020** | **0.5036** | **0.1126** | **0.0122** | **+0.0101** |

- Paired stratified bootstrap (`LightGBM`, `H+I+J` vs `J only`): **`ΔROC-AUC = +0.0059` (`p_holm = 0.048`)**, **`ΔBrier = −0.0012` (`p_holm = 0.048`)**.

### 2.2 Empirical-Bayes Shrunk Multicalibration & Age-Stratified Thresholding
Base risk models remain **strictly race-free** (`TIER1_COMMON_FEATURES`). Delta-Platt updates `(Δa, Δb)` are L2-shrunk (`λ = 10.0`) toward global Platt `(a0, b0)` on OOF logits only. Note: **`race_age_multical` is race-aware post-hoc recalibration (requires race/ethnicity at inference to pick the stratum)**; use `age_sex_multical` when strictly race-free inference is required.

| Model | Regime | ECE | Worst Race ECE | Max Race `\|CITL\|` | NH Black CITL | Age Sen Gap | Net Benefit (`p_t=0.167`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `lgbm` | `global_platt__global_bayes5` | 0.0132 | 0.0523 | 0.0445 | −0.0445 | 0.718 | 0.0848 |
| `lgbm` | `age_sex_multical__global_bayes5` | 0.0150 | **0.0470** | 0.0441 | −0.0441 | 0.710 | 0.0843 |
| **`lgbm`** | **`race_age_multical__global_bayes5`** | **0.0118** | 0.0507 | **0.0198** | **−0.0184** | 0.708 | 0.0838 |
| `lgbm` | `global_platt__age_stratified_thr` | 0.0132 | 0.0523 | 0.0445 | −0.0445 | **0.091** | 0.0591 |
| `xgb` | `global_platt__global_bayes5` | 0.0122 | 0.0540 | 0.0437 | −0.0437 | 0.708 | 0.0845 |
| **`xgb`** | **`race_age_multical__global_bayes5`** | **0.0107** | 0.0569 | **0.0193** | **−0.0183** | 0.706 | 0.0838 |
| `xgb` | `age_sex_multical__age_stratified_thr` | 0.0137 | 0.0529 | 0.0434 | −0.0434 | **0.081** | 0.0593 |

- **Key scientific insight:** Removing race from the feature vector (`race-free`) **does not** eliminate racial calibration bias — `Non-Hispanic Black` remains systematically under-predicted by **4.4–4.5%**. Race-free `age_sex_multical` leaves that bias virtually unchanged (`−0.0441`). Shrunk **`race_age_multical`** reduces **`|NH Black CITL|`** by **`−0.0247` (`p = 0.024`, LGBM)** / **`−0.0240` (`p = 0.032`, XGB)** and cuts **`Brier`** by **`−0.00068` (`p = 0.012`)**, while *improving* overall ECE (`0.0132 → 0.0118`, `0.0122 → 0.0107`).
- **Age Pareto finding:** OOF age-stratified thresholds collapse the `65+ vs 18–44` sensitivity gap from **`0.718 → 0.091`**, with an explicit, quantifiable Net Benefit trade-off (`0.0848 → 0.0591`).

### 2.3 Real-World Undiagnosed CKD Screening Yield (`KIQ022` on Blind `NHANES 2021–2023`)
| Phenotype | Unaware (`KIQ022=No`) | Detected @ Bayes 5:1 (`0.167`) | NNS @ 5:1 | Detected @ Bayes 10:1 (`0.091`) | NNS @ 10:1 |
|---|---:|---:|---:|---:|---:|
| **All KDIGO CKD** | **786 / 918 (85.6%)** | **612 (77.9%)** | **3.4** | **694 (88.3%)** | **4.4** |
| Stage 3–5 (`eGFR < 60`) | 337 / 451 (74.7%) | 295 (87.5%) | 7.0 | 317 (94.1%) | 9.6 |
| Albuminuria-only | **449 / 467 (96.1%)** | 317 (70.6%) | 6.5 | 377 (84.0%) | 8.1 |

![Multi-cycle scaling and undiagnosed CKD screening yield](../figures/fig6_multicycle_scaling_and_undiagnosed.png)
![Multicalibration fairness remediation and age Pareto frontier](../figures/fig7_multicalibration_fairness_remediation.png)

---

## 3. Experiment 5 — Mondrian Split Conformal Prediction & Selective Referral

Script: [exp5_conformal_uncertainty.py](../src/exp5_conformal_uncertainty.py) | Outputs: `results/exp5_*`

### 3.1 Blind `NHANES 2021–2023` @ 90% Nominal Coverage (`fit=12,596`, `cal=3,149`, `test=5,516`)
| Model | Treatment | CKD Cov (`y=1`) | Non-CKD Cov (`y=0`) | Avg Set Size | `{0}` Skip Lab (NPV) | `{1}` Prioritize | `{0,1}` Refer |
|---|---|---:|---:|---:|---:|---:|---:|
| **`xgb`** | **`raw_platt`** | **0.9187** | **0.9111** | **1.5386** | **30.9% (0.955)** | **15.3%** | **53.9%** |
| `xgb` | `smote` | 0.9197 | 0.9120 | 1.5528 | 30.0% (0.954) | 14.7% | 55.3% |
| `xgb` | `ro_tl` | 0.9250 | 0.9122 | 1.5464 | 30.4% (0.958) | 15.0% | 54.6% |
| **`lgbm`** | **`raw_platt`** | **0.9208** | **0.9151** | **1.5424** | **31.1% (0.956)** | **14.6%** | **54.2%** |
| `lgbm` | `smote` | 0.9166 | 0.9109 | 1.5439 | 30.9% (0.954) | 14.7% | 54.4% |
| `lgbm` | `ro_tl` | 0.9271 | 0.9133 | 1.5638 | 28.9% (0.957) | 14.7% | 56.4% |

- **New research gap discovered (subgroup conformal coverage):** Even though overall CKD coverage is **`0.9208`** (≥ 0.90), class-conditional coverage *disaggregated by age* reveals severe under-coverage in **`18–44` (`0.5826`, n=115 CKD)** vs **`45–64` (`0.8945`)** and **`65+` (`1.0000`)**. Across race/ethnicity, `Mexican American` (`0.8542`) and `Other Hispanic` (`0.8590`) also dip slightly below 0.90 while `NH Black` (`0.9359`) and `NH White` (`0.9281`) exceed it. Future work should investigate **age-conditional / group-conditional Mondrian conformal sets**.
- **UAE Tawam (20 splits, 15% adapt / 15% cal / 70% holdout, 90% nominal):** Zero-shot US quantiles achieved `Cov1 = 0.917 ± 0.023`, `Size = 1.426 ± 0.013` (`42.6%` refer). Target Mondrian (`~8` CKD cases in `15%` cal!) achieved `Cov1 = 0.935 ± 0.079`, `Size = 1.498 ± 0.158` (`49.8%` refer) — illustrating the honest finite-sample variance ceiling when target-hospital positive counts are very small.

![Mondrian conformal prediction and selective referral](../figures/fig8_conformal_selective_referral.png)

---

## 4. Experiment 6 — Modern Tabular Deep Learning, Stacking & Clinical Cost Ladder

Script: [exp6_deep_tabular_and_cost_ladder.py](../src/exp6_deep_tabular_and_cost_ladder.py) | Outputs: `results/exp6_*`

### 4.1 5-Fold OOF Platt-Calibrated Models (`NHANES 2013–18` → Blind `2021–23`, 10 Non-Renal Features)
| Model | ROC-AUC [95% CI] | PR-AUC | Brier | ECE (10q) | Net Benefit (`p_t=0.167`) |
|---|---|---:|---:|---:|---:|
| `logreg_platt` | 0.7837 [0.7676, 0.7999] | 0.4645 | 0.1171 | 0.0238 | 0.0804 |
| `tabresnet_platt` (PyTorch) | 0.7982 [0.7818, 0.8140] | 0.4930 | 0.1137 | 0.0136 | 0.0824 |
| `ft_transformer_platt` (PyTorch) | 0.7988 [0.7825, 0.8148] | 0.4959 | 0.1132 | 0.0156 | 0.0840 |
| `lgbm_platt` | 0.8031 [0.7872, 0.8185] | 0.5043 | 0.1124 | **0.0129** | **0.0849** |
| **`xgb_platt`** | **0.8032** [0.7872, 0.8187] | 0.5033 | 0.1124 | 0.0170 | 0.0844 |
| **`calibrated_stack_ensemble`** | 0.8026 [0.7863, 0.8180] | **0.5050** | 0.1124 | 0.0169 | 0.0842 |

- Both `TabResNet` and `Mini-FT-Transformer` clearly beat `LogReg` (+1.45–1.51 pp AUC, +2.85–3.14 pp PR-AUC), and the meta-learner assigns **`0.6158`** weight to `xgb`, **`0.4215`** to `tabresnet`, and **`0.0889`** to `ft_transformer`. After Holm correction, no deep/stacking difference vs GBDTs reached `p_holm < 0.05` — faithfully echoing tabular ML benchmark findings.

### 4.2 4-Tier Clinical Diagnostic Cost Ladder (Zero-Lab → CBC)
| Tier | Features | `lgbm` AUC | `lgbm` PR | `lgbm` NB | `xgb` AUC | `xgb` PR | `xgb` `p_holm` (ΔPR vs T0) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`Tier_0_ZeroLab`** | 8 ($0 lab) | 0.7987 | 0.4892 | 0.0818 | 0.7979 | 0.4862 | ref |
| `Tier_1A_HbA1c` | 9 (+HbA1c) | 0.8022 | 0.5038 | 0.0848 | 0.8019 | 0.5024 | 0.060 |
| `Tier_1B_Lipids` | 10 (+Chol) | 0.8031 | 0.5044 | 0.0849 | 0.8032 | 0.5033 | **0.044** |
| **`Tier_1C_CBC`** | **11 (+Hgb)** | **0.8052** | **0.5126** | 0.0839 | **0.8054** | **0.5140** | **0.024** |

- **Practical primary-care takeaway:** Zero-lab vitals/history retain **99.5%** of the lipid+HbA1c ROC-AUC (`0.7987` vs `0.8031`). Adding **HbA1c** gives the largest single lab leap (`+1.46–1.61 pp` PR-AUC), **cholesterol** adds negligible incremental value (`+0.06–0.09 pp` PR), and **CBC hemoglobin** delivers a strong second lift (`+2.78 pp` PR over Zero-Lab, `p_holm = 0.024` for XGBoost).

![Deep tabular models and clinical diagnostic cost ladder](../figures/fig9_deep_tabular_and_cost_ladder.png)

---

## 5. Experiment 7 — Sample Efficiency, Missing-Lab & Noise Stress Tests

Script: [exp7_stress_and_sample_efficiency.py](../src/exp7_stress_and_sample_efficiency.py) | Outputs: `results/exp7_*`

1. **UAE Tawam Sample-Efficiency Curve (`20 splits` per size, `NHANES 2013–18` source):**
   - `n_adapt = 25`: `regularized_stacking_transfer` **AUC `0.7827` (ECE `0.0470`)** vs `mumu_retrain_ro_tl` **AUC `0.6421` (ECE `0.2374`)** (**+14.1 pp AUC, 5× better ECE!**).
   - `n_adapt = 50`: `0.8175` vs `0.7622`; `n_adapt = 75`: `0.8260` vs `0.7711`; `n_adapt = 100`: `0.8294` vs `0.7804`; `n_adapt = 150`: **`0.8339` (ECE `0.0416`)** vs `0.7862` (ECE `0.0904`).
2. **Missing-Lab MCAR Stress Test (simultaneous `hba1c` + `total_chol_mmol` dropout):**
   - At **100% lab dropout**: **`xgb_mice_ind`** (`IterativeImputer + MissingIndicator`) retains **AUC `0.7986`** (**ECE `0.0314`**) vs `xgb_median` (`0.7900`) and `lgbm_native_nan` (`0.7908`, hurt because training missingness on `hba1c` was `<0.1%`, leaving NaN branches under-trained).
3. **Measurement-Noise Stress Test (`0×`–`3×`, `1×` = SBP 5, DBP 3, BMI 0.5, HbA1c 0.2, Chol 0.2):**
   - Even under **severe `3×` noise**, `lgbm_platt` loses `< 0.009` AUC (`0.8031 → 0.7944`) and `xgb_platt` loses `0.0098` AUC (`0.8038 → 0.7940`), though `lgbm_platt` ECE drifts (`0.0123 → 0.0365`) — confirming periodic clinic recalibration is essential when sensor quality degrades.

![Sample efficiency, missing-lab and noise stress tests](../figures/fig10_stress_and_sample_efficiency.png)

---

## 6. Kaggle GPU Companion Notebook

A self-contained, GPU-ready notebook is provided at [kaggle_gpu_deep_tabular_ckd.ipynb](../notebooks/kaggle_gpu_deep_tabular_ckd.ipynb) for multi-seed T4/GPU sweeps (`TabResNet` hidden=128/4 blocks, `FT-Transformer` d_model=64/3 layers, 3 seeds × 5 folds) downloading NHANES 2013–2023 directly from CDC.

## 7. Open Next-Frontier Gaps Identified for Future Work

1. **Age-conditional & group-conditional Mondrian conformal prediction** to close the `18–44` CKD under-coverage gap (`0.5826` vs nominal `0.90`).
2. **Multi-seed GPU hyperparameter scaling** of `FT-Transformer` / `TabPFN` / `RealMLP` via the Kaggle GPU notebook.
3. **External South Asian continuous clinical cohort validation** (non-discretized serum/urine labs) to complement US NHANES and UAE Tawam.
