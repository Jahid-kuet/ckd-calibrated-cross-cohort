# Milestone 4 — Clinical Translation, Survival Transfer, Group-Conditional Conformal & Deployable Triage Engine

> **Scope note:** Concise, auditable technical experiment log — **not** a manuscript draft. Every metric is generated deterministically (`seed=42`) from legal public datasets and verified by `pytest tests/ -v`.

---

## 1. Non-Breaking Data Enrichment (`NHANES 2013–2023`, `n = 21,261`)

- Added `MCQ_H/I/J/L.xpt` strictly to derive `cvd_hx` and `chf_hx` for the published **Bang et al. (2007) SCORED** baseline (**NOT** in `TIER1_COMMON_FEATURES`).
- Extracted CDC complex survey weights (`wtmec2yr`, `sdmvpsu`, `sdmvstra`, plus NHANES 2021–2023 phlebotomy weight **`wtph2yr`** required for blood analytes) strictly for nationally representative population inference (`232.3M` complete-case `WTPH2YR`, `253.64M` post-stratified in M8).
- Added official KDIGO prognosis targets: `ckd_albuminuria_only` (`uACR >= 30 & eGFR >= 60`, `8.94%` in blind `NHANES_L`) and `ckd_kdigo_high_risk` (`eGFR < 45` OR `G3a + uACR >= 30` OR `uACR >= 300`, `4.50%` in blind `NHANES_L`).

---

## 2. Experiment 8 — Modified Partial Clinical Baseline (Modified Partial Bang SCORED 2007), KDIGO Rule, NRI/IDI & Survey-Weighted Inference

Script: [exp8_clinical_baselines_and_survey_weights.py](../src/exp8_clinical_baselines_and_survey_weights.py) | Outputs: `results/exp8_*`

> **Fairness note:** Model key `Mod_Partial_SCORED_2007` denotes a **modified partial non-renal proxy** omitting proteinuria/uACR (to prevent circular leakage) and peripheral vascular disease (PVD, unavailable in NHANES 2013–2023). The original Bang et al. (2007) score was developed for `eGFR < 60 mL/min/1.73m²`, not albuminuria-inclusive KDIGO CKD.

### 2.1 Blind `NHANES 2021–2023` (n = 5,516) vs Modified Partial Non-Renal `Mod_Partial_SCORED_2007`
| Endpoint | Model | ROC-AUC | PR-AUC | Brier | ECE | ΔAUC (p) | cNRI | catNRI (@0.167) | IDI |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ckd_kdigo` | `Mod_Partial_SCORED_2007` | 0.7688 | 0.4100 | 0.1203 | 0.0321 | ref | ref | ref | ref |
| `ckd_kdigo` | **`Tier_0_ZeroLab_LGBM` ($0)** | **0.7978** | **0.4842** | 0.1140 | 0.0176 | **+0.0290 (`0.0000`)** | +0.251 | +0.090 | +0.0273 |
| `ckd_kdigo` | **`Tier_1B_Common10_LGBM`** | **0.8033** | **0.5041** | 0.1123 | **0.0132** | **+0.0345 (`0.0000`)** | +0.251 | **+0.102** | +0.0395 |
| `ckd_kdigo` | **`Tier_1C_CBC_LGBM`** | **0.8051** | **0.5117** | **0.1117** | 0.0157 | **+0.0363 (`0.0000`)** | **+0.351** | +0.093 | **+0.0493** |
| `ckd_stage35` | `Mod_Partial_SCORED_2007` | 0.8490 | 0.2966 | 0.0640 | 0.0087 | ref | ref | ref | ref |
| `ckd_stage35` | **`Tier_1C_CBC_LGBM`** | **0.8675** | **0.3907** | **0.0606** | **0.0070** | **+0.0185 (`0.0000`)** | **+0.373** | **+0.072** | **+0.0296** |
| `ckd_kdigo_high_risk` | `Mod_Partial_SCORED_2007` | 0.8464 | 0.2050 | 0.0386 | 0.0175 | ref | ref | ref | ref |
| `ckd_kdigo_high_risk` | **`Tier_1C_CBC_LGBM`** | **0.8701** | **0.3087** | **0.0368** | 0.0115 | **+0.0237 (`0.0020`)** | **+0.388** | **+0.101** | **+0.0464** |

### 2.2 Matched-Workload Undiagnosed CKD Yield (`KIQ022`) & US National Projections (`WTPH2YR`)
- **US adults represented:** **`232.3M`** *(un-renormalized complete-case sum of CDC phlebotomy weight `WTPH2YR` after missing-lab/`KIQ022` exclusions vs `253.64M` full `BIOPRO_L` adult target)* | **KDIGO CKD:** **`32.5M`** | **Unaware (`KIQ022=No`):** **`27.5M (87.1% weighted)`**.
- **Survey-weighted ROC-AUC (`WTPH2YR`):** `Mod_Partial_SCORED_2007` = `0.7769` (`PR 0.3834`) vs `Tier_0_ZeroLab_LGBM` = `0.8045`, `Tier_1B_Common10_LGBM_global` = `0.8095`, **`Tier_1B_Common10_LGBM_race_age_mc` = `0.8124`** (`Brier 0.0942`), `Tier_1C_CBC_LGBM` = `0.8103`.
- **Matched workload (`48.3%` screened):** `Mod_Partial_SCORED_ge_4` detects **`611/786 (77.7%, NNS 4.18)`** vs `Tier_1B_LGBM` **`660/786 (84.0%, NNS 3.87)`** (**+49 more undiagnosed CKD cases**, or **+2.8M more US adults** at identical lab workload!).
- **Lower workload (`38.8%` screened, Bayes 5:1):** `Tier_1B_LGBM` detects **`612/786 (77.9%, NNS 3.36)`** — matching `Mod_Partial_SCORED_ge_4` while sparing **`9.5%` of the entire population** from unnecessary lab tests!

![Clinical baselines and CDC survey-weighted projections](../figures/fig11_clinical_baselines_and_survey_weights.png)

---

## 3. Experiment 9 — Group-Conditional Shrunk Mondrian Conformal Prediction (GC-MCP)

Script: [exp9_group_conditional_conformal.py](../src/exp9_group_conditional_conformal.py) | Outputs: `results/exp9_*`

Directly solves the Milestone 3 discovery where global class-conditional Mondrian left `18–44` young adults severely under-covered (`0.565–0.609` vs nominal `0.90`).

| Model | Method (@ 90% nominal) | CKD Cov (`y=1`) | **`18–44` Cov** | Worst Age | Worst Race | Avg Size | `{0}` Skip (NPV) |
|---|---|---:|---:|---:|---:|---:|---:|
| `lgbm` | `marginal_split_cp` | 0.457 | **0.104** | 0.104 | 0.292 | 1.133 | 84.5% (0.890) |
| `lgbm` | `class_mondrian_cp` | 0.918 | **0.565** | 0.565 | 0.854 | 1.538 | 31.5% (0.955) |
| **`lgbm`** | **`age_class_gc_mcp`** | 0.872 | **0.904** | **0.859** | 0.851 | 1.591 | 30.2% (0.927) |
| `lgbm` | `multical_plus_age_class_gc_mcp` | 0.869 | 0.896 | 0.840 | 0.783 | 1.589 | 30.8% (0.927) |
| **`lgbm`** | **`race_class_gc_mcp`** | **0.924** | 0.643 | 0.643 | **0.912** | 1.567 | 30.8% (**0.958**) |
| `xgb` | `class_mondrian_cp` | 0.926 | 0.609 | 0.609 | 0.872 | 1.556 | 29.1% (0.956) |
| **`xgb`** | **`age_class_gc_mcp`** | 0.871 | **0.913** | **0.859** | 0.851 | 1.606 | 28.5% (0.922) |
| **`xgb`** | **`race_class_gc_mcp`** | **0.927** | 0.670 | 0.670 | **0.917** | 1.592 | 28.4% (0.956) |

- **Key scientific insight:** `age_class_gc_mcp` boosts young-adult (`18–44`) CKD coverage by **+33.9 pp** (LGBM) / **+30.4 pp** (XGB) with minimal efficiency cost (`+0.05` set size), while `race_class_gc_mcp` *(note: **requires race/ethnicity at inference** to select the quantile stratum)* lifts worst-race CKD coverage above **91%**. Combining racial multicalibration *with* age-only quantiles slightly degrades worst-race coverage (`0.851 → 0.783`), confirming probability recalibration and conformal conditioning must target aligned strata.

![Group-conditional Mondrian conformal prediction](../figures/fig12_group_conditional_conformal.png)

---

## 4. Experiment 10 — Cross-Continent Survival Transfer Learning (9-Year UAE Tawam)

Scripts: [survival_utils.py](../src/survival_utils.py), [exp10_survival_transfer_tawam.py](../src/exp10_survival_transfer_tawam.py) | Outputs: `results/exp10_*`

| Model (20 × 20/80 Tawam splits, `n_adapt~98`) | Harrell's C-index | 5-Yr IPCW AUC | 5-Yr IPCW Brier | 7-Yr IPCW AUC |
|---|---:|---:|---:|---:|
| `zero_shot_us_risk_score` (0 target labels) | 0.7682 ± 0.010 | 0.7936 | 0.0618 | 0.7743 |
| `tawam_only_cox_ph` (discards US source) | 0.7951 ± 0.020 | 0.8269 | 0.0634 | 0.7865 |
| **`transfer_cox_ph` (ours: US log-odds + local)** | **0.8022 ± 0.017** | **0.8321** | 0.0632 | **0.7954** |
| `renal_oracle_cox_ph` *(+baseline eGFR ceiling)* | *0.8557 ± 0.015* | *0.8994* | *0.0565* | *0.8491* |

- **5-Fold OOF Kaplan–Meier Risk Tertiles (`n = 491`, 56 events over 111 months):**
  - **C-index = `0.8203`** | **Mantel–Haenszel Log-rank `χ² = 61.09`, `p = 5.42 × 10⁻¹⁴`**
  - **Low Risk:** `1 / 164` (**`0.6%`**) | **Intermediate Risk:** `11 / 163` (**`6.7%`**) | **High Risk:** `44 / 164` (**`26.8%`** — **44× gradient**)

![9-year UAE Tawam survival transfer learning](../figures/fig13_tawam_survival_transfer.png)

---

## 5. Experiment 11 — Multi-Task Dual-Head KDIGO Phenotype Screening & First-Test Routing

Script: [exp11_multitask_kdigo_phenotypes.py](../src/exp11_multitask_kdigo_phenotypes.py) | Outputs: `results/exp11_*`

| Model | Any KDIGO AUC / PR | Stage 3–5 AUC / PR (ECE) | Albuminuria-Only AUC | KDIGO High-Risk AUC / PR |
|---|---:|---:|---:|---:|
| **`DualHeadTabResNet` (PyTorch)** | 0.7991 / **0.5049** | **0.8627 / 0.3741 (0.0049)** | 0.7346 | **0.8656** / 0.2563 |
| **`DualHead_LGBM_Union`** | 0.8028 / 0.4977 | 0.8591 / 0.3540 (0.0079) | **0.7388** | 0.8602 / 0.2389 |
| `lgbm` (single-task) | **0.8033** / 0.5041 | 0.8591 / 0.3540 (0.0079) | 0.7317 | 0.8616 / **0.2698** |
| `xgb` (single-task) | 0.8020 / 0.5036 | 0.8599 / 0.3636 (0.0089) | 0.7331 | 0.8599 / 0.2510 |
| `histgb` (single-task) | 0.8020 / **0.5081** | 0.8598 / 0.3636 (0.0098) | 0.7289 | 0.8590 / 0.2638 |

- **Novel Confirmatory-Lab Routing:** On exclusive blind-test CKD cases (`311` Stage 3–5 only vs `493` Albuminuria-only), **`DualHeadTabResNet`** achieves **`BAcc = 71.9%`** (**`83.9%`** eGFR-only recall, **`59.8%`** Albuminuria-only recall), beating `DualHead_LGBM_Union` (`70.4%`). *(Caveat: conditional on exclusive true CKD positives only — does not evaluate routing of false positives.)*

![Multi-task dual-head KDIGO phenotype screening](../figures/fig14_multitask_kdigo_phenotypes.png)

---

## 6. Deployable Clinical CKD Triage Engine (`253.0 KB`)

Script: [clinical_triage_engine.py](../src/clinical_triage_engine.py) | Artifacts: `results/triage_engine_config.json` (`3.7 KB`), `results/triage_engine_models.joblib` (`253.0 KB`), `results/triage_engine_demo_cases.json`

Combines 4 calibrated LightGBM endpoints + shrunk `race_age_multical` + exchangeable `age_class_gc_mcp` (`90%` nominal) + exact local `TreeSHAP` attributions + first-test phenotype recommendation.

- **Case 1 (28F Healthy):** Any CKD `4.3%` → `[0]` → **`SKIP_LAB`**
- **Case 2 (54M Uncontrolled DM/HTN, NH Black):** Any CKD `71.1%` (MC `67.5%`) → `[1]` → **`PRIORITY_REFER`** (`Urine ACR`)
- **Case 3 (52F Borderline Pre-Diabetic, Mex. Amer.):** Any CKD `12.5%` → `[0, 1]` → **`REFER_LAB`** (`Urine ACR`)
- **Case 4 (74M Hypertensive Smoker, NH White):** Any CKD `35.3%` → `[0, 1]` → **`REFER_LAB`** (`Serum Creatinine / eGFR`)

![Patient-level triage vignettes with local SHAP](../figures/fig15_patient_triage_vignettes.png)
