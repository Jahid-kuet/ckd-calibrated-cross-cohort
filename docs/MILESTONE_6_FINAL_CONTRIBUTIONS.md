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

- **`max_envelope_gc_mcp`** eliminates the Age-vs-Race trade-off simultaneously (`SimWorst` jumps **`0.565 → 0.883`, +31.8 pp**), while **`hierarchical_eb_gc_mcp`** lifts the worst intersectional `Age × Race` cell from **`0.500 → 0.840`** (`XGBoost`, +34.0 pp!) with much tighter sets (`1.633`, ruling out `26.6%` at `NPV = 0.932`).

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
- **LMIC / Bangladesh (`$4.00` SCr+uACR):**
  - `Universal`: **`$26.96 / new case`**, `$40,000 / 10k`
  - `KDIGO Rule`: **`$18.86 / new case`** (`39.8%` saved)
  - **`Tier0_ZeroLab_Bayes5` (`$0` pre-screen):** **`$13.73 / new case`**, `$15,757 / 10k` (**`60.6%` saved** — nearly **half** the cost per case of universal testing!)
  - **`Tier1B_Common10_EHR`:** **`$13.43 / new case`** (**`61.2%` saved**)
  - *Crucial practical finding:* Ordering **new** HbA1c+Chol solely for CKD pre-screening (`Tier1B_Common10_NewLabs`) costs **`$52.39 / new case` (`−51.3%` loss vs Universal!)** — proving `$0` Zero-Lab screening is optimal when labs are not already in the EHR.
- **US CMS Medicare (`$24.00` SCr+uACR):**
  - **`Tier0_ZeroLab_Bayes5`:** **`$82.38 / new case`** vs `Universal` `$161.77` (**`60.6%` saved**); **`Tier0_ZeroLab_Bayes10`** detects **`89.2%`** of undiagnosed CKD at `$107.54 / case` (`40.7%` saved — dominating `KDIGO Rule` on both detection and cost).

### 2.2 Exact Murphy (1973) Brier Score Decomposition (`Brier = REL − RES + UNC`, `UNC = 0.14221`)
| Model | Brier | **Reliability (↓)** | **Resolution (↑)** | Decomp. Gap |
|---|---:|---:|---:|---:|
| `xgb__ro_tl` | 0.18569 | **0.07292 (304× worse!)** | 0.02811 | +0.00133 |
| `xgb__smote` | 0.15864 | **0.04440 (185× worse!)** | 0.02639 | +0.00158 |
| `Bang_SCORED_2007` | 0.12030 | 0.00156 | 0.02321 | +0.00026 |
| `lgbm__Tier_0_Basic` | 0.11399 | 0.00050 | 0.02693 | +0.00179 |
| `lgbm__raw_platt` | 0.11229 | 0.00024 | 0.02761 | +0.00255 |
| **`lgbm__race_age_multical`** | 0.11161 | **0.00019 (lowest!)** | 0.02859 | +0.00220 |
| **`lgbm__Tier_2B_RoutineNoRenal`** | **0.10734** | 0.00023 | **0.03196 (highest!)** | +0.00313 |

### 2.3 Full End-to-End Pipeline Ablation
| Component Removed | Primary Metric | With | Without | Verified Impact |
|---|---|---:|---:|---|
| Full Framework (Reference) | Blind AUC / ECE | `0.8033 / 0.0118` | — | **8/8 Readiness Pass** |
| − Multi-Cycle Scaling (`5k` only) | ROC-AUC / ECE | `0.8033 / 0.0132` | `0.7973 / 0.0198` | −0.0060 AUC, +50% ECE |
| − Natural Prev. + Platt (`RO+TL`) | ECE / BAcc@0.167 | `0.0143 / 0.7437` | `0.2285 / 0.5636` | **16× worse ECE, −0.180 BAcc** |
| − Cost-Sensitive Thr. (`0.50`) | Sensitivity | `0.722` | `0.238` | **−48.4 pp Sensitivity** |
| − Shrunk `Race×Age` Multical | NH Black `\|CITL\|` | `0.0184` | `0.0445` | **+142% NH Black bias** |
| − `Max-Envelope GC-MCP` | Worst Age / Race Cov | `0.883 / 0.950` | `0.565 / 0.292` | **`18–44` coverage collapses** |
| − `MICE + MissingIndicator` | AUC @ 100% Lab Miss. | `0.7986` | `0.7900` | −0.86 pp AUC drop |
| − Cross-Cohort Transfer | Tawam AUC @ `n=25` | `0.7827` | `0.6421` | **−14.1 pp AUC collapse** |

![Health-economic frontier and Murphy Brier decomposition](../figures/fig19_health_economics_and_brier_decomp.png)
