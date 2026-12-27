# Milestone 6 — Joint Intersectional Conformal, Counterfactual Recourse, Health Economics, Murphy Brier Decomposition & Full Ablation

> **Scope note:** Concise, auditable technical experiment log — **not** a manuscript draft. Every number is deterministically computed (`seed=42`) from verified public cohorts and checked by `pytest tests/ -v`.

---

## 1. Experiment 14 — Joint Intersectional Conformal (`H-GC-MCP` / `Max-Envelope`) & Modifiable Counterfactual Recourse

Script: [exp14_intersectional_conformal_and_recourse.py](../src/exp14_intersectional_conformal_and_recourse.py) | Outputs: `results/exp14_*`

### 1.1 Simultaneous Age, Race, Sex & Intersectional Cell Coverage (@ 90% nominal, Blind `NHANES 2021–2023`)
| Model | Method | CKD Cov | Worst Age | Worst Race | Sim. Min | Worst Cell (`n_pos≥15`) | Avg Size | `{0}` Skip (NPV) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `lgbm` | `class_mondrian_cp` | 0.918 | 0.565 | 0.854 | 0.565 | 0.455 | 1.538 | 31.5% (0.955) |
| `lgbm` | `age_class_gc_mcp` | 0.872 | 0.859 | 0.851 | 0.851 | 0.823 | 1.591 | 30.2% (0.927) |
| `lgbm` | `race_class_gc_mcp` | 0.924 | 0.643 | 0.912 | 0.643 | 0.409 | 1.567 | 30.8% (0.958) |
| `lgbm` | `hierarchical_eb_gc_mcp` | 0.900 | 0.835 | 0.885 | 0.835 | 0.795 | 1.636 | 26.7% (0.936) |
| **`lgbm`** | **`max_envelope_gc_mcp`** | **0.956** | **0.883** | **0.950** | **0.883** | **0.823** | 1.769 | 17.8% (0.957) |
| `xgb` | `hierarchical_eb_gc_mcp` | 0.894 | 0.852 | 0.874 | 0.852 | **0.840** | 1.633 | 26.6% (0.932) |
| **`xgb`** | **`max_envelope_gc_mcp`** | **0.957** | **0.883** | **0.951** | **0.883** | 0.823 | 1.781 | 16.2% (0.954) |

- **`max_envelope_gc_mcp`** closes the Age-vs-Race trade-off simultaneously (`SimWorst` jumps **`0.565 → 0.883`, +31.8 pp**, `WorstRace = 0.950–0.951`), **at a steep referral cost**: **`Size = 1.769`, `17.8%` skip `{0}`, `76.9%` refer `{0,1}`** (XGB: `Size = 1.781`, `16.2%` skip, `78.1%` refer). By contrast, **`hierarchical_eb_gc_mcp`** keeps tighter sets (`Size = 1.633`, `26.6%` skip at `NPV = 0.932`) and lifts the worst intersectional `Age × Race` cell from **`0.500 → 0.840`** (`XGBoost`, +34.0 pp).
- **Race-at-inference disclosure:** **`race_class_gc_mcp`, `hierarchical_eb_gc_mcp`, `max_envelope_gc_mcp`, and `Tier0_Conformal_TwoStage` all select conformal quantiles using race/ethnicity at inference** (race-conditional decisioning). For strictly race-free conformal inference, use `age_class_gc_mcp` or `class_mondrian_cp`.

### 1.2 Actionable Modifiable-Only Counterfactual Recourse (Immutable `age, sex, DM, HTN` Frozen)
Flagged patients (`p ≥ 0.1667`): `n = 2,064 / 5,516` (`37.4%`), mean baseline risk **`35.30%`**.

| Preventive Intervention | Mean `Δp` | Relative Reduction | Reclassified `< 0.167` | High-Risk (`p≥0.30`) `Δp` |
|---|---:|---:|---:|---:|
| `BP Control (<130/80 mmHg)` | −0.0416 | **−11.8%** | 12.0% | −0.0590 |
| `Glycemic Control (HbA1c ≤6.8%)` | −0.0267 | −7.6% | 3.8% | −0.0427 |
| `Smoking Cessation` | −0.0095 | −2.7% | 3.1% | −0.0114 |
| `Weight Loss (−10% BMI if >25)` | −0.0085 | −2.4% | 3.5% | −0.0107 |
| **`Combined (BP + HbA1c + Weight)`** | **−0.0735** | **−20.8%** | **20.5%** | **−0.1066** |

![Intersectional conformal prediction and modifiable counterfactual recourse](../figures/fig18_intersectional_conformal_and_recourse.png)

---

## 2. Experiment 15 — Dual-Setting Health Economics, Murphy Brier Decomposition & Full Ablation

Script: [exp15_health_economics_and_ablation.py](../src/exp15_health_economics_and_ablation.py) | Outputs: `results/exp15_*`

### 2.1 Health-Economic Cost-Effectiveness (Per 10,000 Adults; Transparent Unit Costs)
> **Weighting-basis caveat:** `LMIC_Bangladesh_USD` is **unweighted** NHANES sample prevalence/`KIQ022` unawareness paired with illustrative Bangladesh lab unit prices (**zero Bangladeshi patient data**), while `US_CMS_Medicare_USD` uses CDC phlebotomy weight **`WTPH2YR`** (un-renormalized complete-case sum). The two settings are **not** on the same weighting basis and should not be compared directly.

- **LMIC / Bangladesh (`$4.00` SCr+uACR, unweighted NHANES sample — `us_national_savings_billions = null`):**
  - `Universal`: **`$26.96 / new case`**, `$40,000 / 10k`
  - `KDIGO Rule`: **`$18.86 / new case`** (`39.8%` saved)
  - **`Tier0_ZeroLab_Bayes5` (`$0` pre-screen):** **`$13.73 / new case`**, `$15,757 / 10k` (**`60.6%` saved** — nearly **half** the cost per case of universal testing!)
  - **`Tier1B_Common10_EHR`:** **`$13.43 / new case`** (**`61.2%` saved**)
  - *Crucial practical finding:* Ordering **new** HbA1c+Chol solely for CKD pre-screening (`Tier1B_Common10_NewLabs`) costs **`$52.39 / new case` (`−51.3%` loss vs Universal!)** — proving `$0` Zero-Lab screening is optimal when labs are not already in the EHR.
- **US CMS Medicare (`$24.00` SCr+uACR, CDC `WTPH2YR` survey-weighted):**
  - `Universal`: `100.0%` tested, `1,222.9 / 10k`, **`$196.26 / new case`**, `$240,000 / 10k`
  - `KDIGO Rule`: `47.4%` tested, `972.4 / 10k (79.5%)`, **`$116.98 / new case`** (`52.6%` saved)
  - `Mod_Partial_SCORED_ge_4_EHR`: `34.4%` tested, `818.0 / 10k (66.9%)`, **`$101.07 / new case`** (`65.6%` saved)
  - **`Tier0_ZeroLab_Bayes5`:** `29.3%` tested, `855.4 / 10k (69.9%)`, **`$82.22 / new case`** (**`70.7%` saved** vs universal!)
  - **`Tier0_ZeroLab_Bayes10`:** `48.2%` tested, **`1,028.7 / 10k (84.1%)`**, **`$112.36 / new case`** (`51.8%` saved — beats `KDIGO Rule` on both detection and cost/case!)
  - `Tier1B_Common10_EHR`: `29.0%` tested, `857.9 / 10k (70.2%)`, **`$81.09 / new case`** (**`71.0%` saved**)

### 2.2 Binned 10-Bin Murphy (1973) Brier Decomposition (`Brier ≈ REL − RES + UNC`, `UNC = 0.14221`)
Quantile binning introduces a small intra-bin variance gap (`+0.00026` to `+0.00313`). Do **not** over-interpret differences of `0.00001–0.00005` among well-calibrated models (`0.00019–0.00024`).

| Model | Brier | **Reliability (↓)** | **Resolution (↑)** | Decomp. Gap |
|---|---:|---:|---:|---:|
| `xgb__ro_tl` | 0.18569 | **0.07292 (massive error)** | 0.02811 | +0.00133 |
| `xgb__smote` | 0.15864 | **0.04440 (massive error)** | 0.02639 | +0.00158 |
| `Mod_Partial_SCORED_2007` | 0.12030 | 0.00156 | 0.02321 | +0.00026 |
| `xgb__raw` | 0.11257 | 0.00023 | 0.02783 | +0.00204 |
| `lgbm__Tier_0_Basic` | 0.11399 | 0.00050 | 0.02693 | +0.00179 |
| `lgbm__raw_platt` | 0.11229 | 0.00024 | 0.02761 | +0.00255 |
| `lgbm__race_age_multical` | 0.11161 | 0.00019 | 0.02859 | +0.00220 |
| **`lgbm__Tier_2B_RoutineNoRenal`** | **0.10734** | 0.00023 | **0.03196 (highest!)** | +0.00313 |

### 2.3 Full End-to-End Pipeline Ablation (Synced Directly to `results/exp15_pipeline_ablation.csv`)
| Component Removed | Primary Metric | With | Without | Verified Impact |
|---|---|---:|---:|---|
| Full Framework (Reference) | Blind AUC / ECE / Refer | `0.8033 / 0.0118 / 76.9%` | — | Ref (`Size=1.769, Skip=17.8%, race at inf.`) |
| − Multi-Cycle Scaling (`5k` only) | ROC-AUC / ECE | `0.8033 / 0.0132` | `0.7973 / 0.0198` | −0.0060 AUC, +50% ECE |
| − Natural Prev. + Platt (`RO+TL`) | ECE / BAcc@0.167 | `0.0296 / 0.7437` | `0.2285 / 0.5636` | **7.7× worse ECE, −0.180 BAcc** |
| − Cost-Sensitive Thr. (`0.50`) | Sensitivity / BAcc | `0.722 / 0.744` | `0.239 / 0.603` | **−48.4 pp Sensitivity** |
| − Race-Aware `Race×Age` Multical | NH Black `\|CITL\|` | `0.0184` | `0.0445` | +142% NH Black bias (requires race at inf.) |
| − `Max-Envelope GC-MCP` | Worst Age / Race / Refer | `0.883 / 0.950 / 76.9%` | `0.104 / 0.292 / —` | `18–44` drops; env. trades `76.9%` refer (race at inf.) |
| − `MICE + MissingIndicator` | AUC @ 100% Lab Miss. | `0.7986` | `0.7900` | −0.86 pp AUC drop |
| − Cross-Cohort Transfer | Tawam AUC @ `n=25` | `0.7827` | `0.6421` | **−14.1 pp AUC collapse** |

![Health-economic frontier and Murphy Brier decomposition](../figures/fig19_health_economics_and_brier_decomp.png)
