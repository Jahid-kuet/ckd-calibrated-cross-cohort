# Literature Comparison (2023–2026) & Milestone 5 Technical Log

> **Scope note:** Concise, auditable technical comparison against verified 2023–2026 peer-reviewed and preprint literature — **not** a manuscript draft. Every number for our work is computed deterministically (`seed=42`) from legal public datasets and verified by `pytest tests/ -v`. External paper figures are quoted strictly as published / retrieved.

---

## 1. Side-by-Side Comparison With Latest Related Work (2023–2026)

| Study (Venue, Year) | Cohort(s) | Non-Renal (No Leakage)? | External Temporal + Cross-Country? | Calibration & DCA? | Subgroup Fairness / Multical? | Shift-Adaptive / Group Conformal UQ? | Survival / Multi-Task / Routing? | Reported Performance |
|---|---|---|---|---|---|---|---|---|
| **Moreno-Sánchez (2023)**, *IEEE Access* | UCI-336 (n=400) | Partial (uses SCr/BU in full sets) | No | No | No | No | No | High internal accuracy on small UCI-336 |
| **Chouit et al. (2026)**, *PLOS One* | Single/benchmark CKD sets | Mixed | Limited | Limited | No | No | No | Focus on explainability / feature selection |
| **Mumu et al. (2026)**, *PLOS One* (`10.1371/journal.pone.0362320`) | UCI-857 (n=200, 14/29 discretized) + holdout | Mixed | Retrains fresh `RO+TL` on target (discards source) | No (`RO+TL` destroys ECE 16×) | No | No | No | `91.97%` acc vs **`91.83%`** dummy baseline (`5.74%` Spe) |
| **MERWACS** (*PLOS Digital Health*, 2025/2026) | NHANES (n=9,534) → **KNHANES** (n=6,454) | **Yes** (non-invasive, no labs) | **Yes** (US → Korea) | Limited | Age-adapted target (2.5th pct / EKFC) | No | No | `ROC-AUC 0.68–0.70` int., **`0.71–0.73`** ext. KNHANES |
| **Eniolade (May 2026)**, `arXiv:2605.21566` | UCI-336 (n=400) → MIMIC-IV demo (n=97) | Partial (renal lab features) | **Yes** (stress test) | **Yes** (Platt, ECE, Brier) | Checklist noted | Static split CP (**collapsed to 21–25%** vs 90%!) | No | **0/5 models passed** 8-criterion readiness check |
| **2025–2026 NHANES Metabolic-Index Studies** | NHANES (cross-sectional) | Often mixed | Usually internal only | Rare | Rare | No | No | Highlight `WHtR`, `uric acid`, `TyG` + `SHAP` |
| **Our Framework (Milestones 1–5)** | **NHANES 2013–2023 (n=21,261)** + **UAE Tawam (n=491, 9-yr incident)** + UCI-857 audit | **Yes** (strictly non-renal + awareness excluded) | **Yes** (decade temporal + US prev → UAE 9-yr incident) | **Yes** (Platt/Iso, Brier, ECE, DCA, NRI/IDI, `WTMEC2YR`) | **Yes** (race-aware `Race×Age` multical, race-free `Age×Sex`, Age Pareto) | **Yes** (`Age×Class`/`Race×Class` GC-MCP + Weighted CP + Online ACI) | **Yes** (Transfer Cox PH + `DualHeadTabResNet` + 1st-test routing) | **`AUC 0.8033` (T1B) / `0.8147` (T2B) / `0.7492` (Age-Adapted) / `0.8205` (EKFC) / `0.8701` (High-Risk)** |

---

## 2. How Milestone 5 Directly Solves the Latest 2025–2026 Limitations

### 2.1 Experiment 12 — EKFC 2021, Age-Adapted CKD (`MERWACS`) & 2025–2026 Metabolic Biomarkers
Script: [exp12_ekfc_age_adapted_and_metabolic_panel.py](../src/exp12_ekfc_age_adapted_and_metabolic_panel.py) | Outputs: `results/exp12_*`

**A. Definition Sensitivity (`TIER1_COMMON_FEATURES`, Blind `NHANES 2021–2023`, `n=5,516`):**
| CKD Definition | Overall Prev | 18–44 Prev | 65+ Prev | `lgbm` AUC / PR (ECE) | `xgb` AUC / PR (ECE) | Age Sen Gap |
|---|---:|---:|---:|---:|---:|---:|
| `ckd_kdigo` (CKD-EPI 2021 `<60`) | 17.17% | 6.0% | 32.9% | 0.8033 / 0.5041 (0.0132) | 0.8020 / 0.5036 (0.0122) | 0.718 |
| `ckd_ekfc_kdigo` (EKFC 2021 `<60`) | 21.68% | 6.0% | 44.2% | **0.8205 / 0.5794 (0.0110)** | 0.8203 / 0.5801 (0.0146) | 0.748 |
| `ckd_age_adapted` (`<75/<60/<45`) | 13.89% | 7.2% | 21.3% | **0.7492** / 0.3837 (0.0152) | **0.7493** / 0.3883 (0.0169) | **0.623** |

- Bridges our `0.8033` directly to **MERWACS** (`0.68–0.73` external KNHANES): removing the elderly prevalence gradient via age-adapted thresholds lowers AUC to **`0.7492`**, still ahead of `MERWACS`'s upper bound.

**B. 6-Tier Clinical & 2025–2026 Non-Renal Metabolic Surrogate Ladder (Blind `NHANES 2021–2023`):**
| Tier | Feats | Description | `lgbm` AUC / PR (NB) | `xgb` AUC / PR (NB) |
|---|---:|---|---:|---:|
| `Tier_0_Basic` | 8 | Demographics + Vitals ($0 lab) | 0.7978 / 0.4842 (0.0827) | 0.7969 / 0.4850 (0.0816) |
| `Tier_0_NonInvasive_Plus` | 10 | + `WHtR` + `Pulse Pressure` ($0 lab) | 0.7978 / 0.4869 (0.0819) | 0.7973 / 0.4859 (0.0818) |
| `Tier_1B_Common10` | 10 | + `HbA1c` + `Total Chol` | 0.8033 / 0.5041 (0.0848) | 0.8020 / 0.5036 (0.0845) |
| `Tier_1C_CBC` | 11 | + `Hemoglobin` (CBC) | 0.8051 / 0.5117 (0.0833) | 0.8041 / 0.5111 (0.0848) |
| **`Tier_2A_UricAcid_Metab`** | **15** | **+ `WHtR`, `PP`, `Uric Acid`, `Glucose`** | **0.8134 / 0.5565 (0.0867)** | **0.8133 / 0.5578 (0.0869)** |
| **`Tier_2B_RoutineNoRenal`** | **16** | **+ `Serum Albumin` (no renal labs)** | **0.8142 / 0.5541 (0.0864)** | **0.8147 / 0.5562 (0.0862)** |

- **Top-5 TreeSHAP drivers on `Tier_2B_RoutineNoRenal`:** `#1 age (0.4571)`, **`#2 serum_uric_acid_mgdl (0.2585)`**, `#3 hypertension_hx (0.2327)`, `#4 hemoglobin (0.1968)`, `#5 hba1c (0.1514)` (`serum_albumin_gdl` ranks `#10`, `0.0559`). Adding routine non-renal uric acid + metabolic markers delivers a **+5.42 pp PR-AUC jump** (`0.5036 → 0.5578`) on blind temporal validation!

![EKFC/age-adapted sensitivity and 6-tier biomarker ladder](../figures/fig16_ekfc_age_adapted_and_biomarker_ladder.png)

### 2.2 Experiment 13 — Shift-Adaptive Conformal Prediction (Cross-Task & Abrupt Shift)
Script: [exp13_shift_adaptive_conformal_and_readiness.py](../src/exp13_shift_adaptive_conformal_and_readiness.py) | Outputs: `results/exp13_*`

**A. Unlabeled Density-Ratio Weighted Conformal Prediction (Tibshirani et al., NeurIPS 2019; Cross-Task US prevalent CKD 3–5 → UAE Tawam 9-year incident CKD 3–5, ZERO Tawam labels):**
- `unweighted_us_marginal_cp`: `Marg = 0.8758`, **`Cov1 = 0.0000`**, `Cov0 = 0.9885`, `Size = 0.9796`, `Neg = 98.0%`.
- `weighted_us_marginal_cp`: `Marg = 0.8839`, **`Cov1 = 0.0000`**, `Cov0 = 0.9977`, `Size = 0.9939`, `Neg = 99.4%`.
- **`unweighted_us_mondrian_cp`:** `Marg = 0.9084`, **`Cov1 = 0.9107`** (highest incident CKD coverage!), `Cov0 = 0.9080`, `Size = 1.3890`, `Neg = 49.5%`.
- **`weighted_us_mondrian_cp` (5-fold cross-fitted domain weights, `ESS = 1,118.3 / 3,149`):** `Marg = 0.9430`, **`Cov1 = 0.8929`** (slightly *below* unweighted `0.9107`), `Cov0 = 0.9494`, `Size = 1.3747`, `Neg = 56.0%`. Class-conditional Mondrian splitting itself prevents the marginal collapse; density-ratio weighting improves marginal coverage and rule-out efficiency, not minority-class coverage. *(Caveat: density-ratio weighted CP assumes invariant $P(Y \mid X)$ across domains, which fails by construction under US prevalent → UAE 9-year incident transfer — interpret as an empirical stress check, not a theoretical guarantee.)*

**B. Online Adaptive Conformal Inference (ACI, Gibbs & Candès NeurIPS 2021) Under Abrupt Referral-Clinic Shock (`prev 7.5% → 25.2%` @ `t=2,500`):**
All baselines reported side by side (including `static_mondrian`):
- `static_marginal`: `All = 0.902`, `P1 = 0.936`, `P2 = 0.873`, `P2_CKD = 0.531`, `WorstWin = 0.828`, `Size = 1.133`.
- **`static_mondrian`:** `All = 0.914`, `P1 = 0.956`, `P2 = 0.880`, **`P2_CKD = 0.996`**, **`WorstWin = 0.852`**, `Size = 1.538`.
- `aci_marginal_g0.005`: `All = 0.899`, `P1 = 0.914`, `P2 = 0.887`, `P2_CKD = 0.590`, `WorstWin = 0.752`, `Size = 1.148`.
- `aci_marginal_g0.02`: `All = 0.900`, `P1 = 0.904`, `P2 = 0.897`, `P2_CKD = 0.619`, `WorstWin = 0.848`, `Size = 1.161`.
- `aci_class_conditional_g0.02`: `All = 0.901`, `P1 = 0.903`, `P2 = 0.899`, `P2_CKD = 0.914`, `WorstWin = 0.828`, `Size = 1.565`.

*(Note: A previously included 8-criterion readiness scorecard was removed after independent peer review identified a misattributed comparison value and inconsistent model/NA scoring across columns.)*

![Online ACI vs static baselines and cross-task UAE Tawam conformal comparison](../figures/fig17_shift_adaptive_conformal_and_readiness.png)

---

## 3. Remaining Honest Limitations (Future Work Beyond Milestone 5)
1. **No prospective Asian/Bangladeshi continuous-lab cohort:** UCI-857 is pre-discretized (`14/29` cols); external validation on continuous KNHANES / CHARLS / local hospital EHR (with IRB) remains the highest-value next step.
2. **No fasting `TyG` index:** Computing exact `TyG` requires fasting triglycerides/glucose (`TRIGLY_*.xpt` only covers ~30% morning-fasting subsample of NHANES); we intentionally retained full-adult `n=21,261` coverage using `serum_uric_acid_mgdl`, `serum_glucose_mgdl`, `serum_albumin_gdl`, and `whtr`.
3. **Cross-sectional US outcome:** US NHANES defines CKD from single-timepoint `eGFR`/`uACR` rather than 3-month persistent KDIGO confirmation (mitigated in part by our 9-year incident UAE Tawam survival cohort).
