# Milestone 9 — Design-Weighted Group Conformal Heuristic (`SD-GC-MCP`), Cross-Cycle Shift Audit & Local Recalibration

> **Auto-generated directly from** `results/exp18_survey_conformal_and_test_budget.json` by `src/exp18_survey_weighted_conformal_and_test_budget.py`. All methods are **strictly race-free at inference** (`TIER1_COMMON_FEATURES` only). All population estimates use CDC phlebotomy weight **`WTPH2YR`** post-stratified to `BIOPRO_L` (`253.64M` adults) with **500 Rao–Wu (`m_h − 1 = 1, 2×` rescaled) PSU-cluster replicates** and replicate-level post-stratification.

> **Methodological framing & prior literature:**
> - **Design-weighted heuristic (not a formal Tibshirani guarantee):** Incorporating CDC survey weights (`WTMEC2YR / 3.0`) with conservative padding `w_test = max(w)` across distinct survey cycles (`2013–2018` → `2021–2023`) is an empirical **design-weighted heuristic**, *not* a formal Tibshirani (2019) covariate-shift finite-sample guarantee (design weights are not `dP_target / dP_source` density ratios and cross-cycle shift is unmodeled).
> - **Prior literature (no priority claim):** Survey-weighted / design-based conformal prediction already exists — notably **Wieczorek** (design-based conformal prediction) and **NHANES survey-weighted conformal (`arXiv:2606.10563`)**. Our scope is strictly applied evaluation (race-free `Age×Class` CKD triage + dev-cal-frozen fixed-budget cross-cycle shift audit; targeted search, not a systematic review).
> - **Zero test-set threshold leakage (Part B):** Every risk threshold, matched-sensitivity threshold, frontier cutoff, and `SD-GC-MCP` `α` in Part B is selected **strictly on the `2013–2018` dev-calibration split (`ci`)** using `y_cal` and `w_cal = WTMEC2YR / 3.0`, frozen, and evaluated blindly on `NHANES 2021–2023`. Note: **`p = 0.00399`** is the `B = 500` Rao–Wu `(k+1)/(B+1)` floor (`0 / 500` sign reversals).
> - **Single-visit screening endpoint:** `ckd_kdigo` is derived from a single NHANES visit (`eGFR < 60` or `uACR ≥ 30 mg/g`) without 3-month repeat confirmation — screening triage only, not clinical diagnosis.

## 1. Design-Weighted Group-Conditional Conformal Heuristic (`SD-GC-MCP`, 90% Nominal)

| Method | wCKD Cov [95% RW CI] | `18–44` wCov [95% RW CI] | `45–64` wCov | `65+` wCov | Worst Race wCov | wAvg Size | `{0}` Skip | `{0,1}` Refer |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `unweighted_class_mondrian` | 0.8791 [0.8542, 0.9037] | 0.5653 [0.4819, 0.6413] | 0.8658 | 1.0000 | 0.7976 | 1.4800 | 40.7% | 48.0% |
| `survey_weighted_class_mondrian` | 0.9170 [0.8942, 0.9392] | 0.6894 [0.5853, 0.7605] | 0.9154 | 1.0000 | 0.8148 | 1.5263 | 31.9% | 52.6% |
| `unweighted_age_class_gc_mcp` | 0.8686 [0.8369, 0.9012] | 0.8971 [0.8159, 0.9710] | 0.8317 | 0.8794 | 0.8525 | 1.5751 | 32.0% | 57.5% |
| `sd_age_class_gc_mcp` | 0.9373 [0.9125, 0.9635] | 0.9429 [0.8762, 1.0000] | 0.9181 | 0.9464 | 0.9133 | 1.7316 | 13.9% | 73.2% |

*Point-estimate vs CI nuance:* `sd_age_class_gc_mcp` exceeds `0.90` in **point estimate** on all 5 groups, but `18–44` (`0.9429`, Rao–Wu 95% CI **`[0.8762, 1.0000]`**) extends below `0.90`, reflecting the modest calibration cell effective sample size (`18-44__y1 ESS = 61.3`).

**Paired Rao–Wu difference (`sd_age_class_gc_mcp − unweighted_age_class_gc_mcp`):** `ΔwCKD = +0.0688 [+0.0526, +0.0873]`, `Δ18–44 = +0.0458 [+0.0092, +0.0906]`, `ΔSize = +0.1565 [+0.1417, +0.1726]`.

## 2. Dev-Cal-Frozen Lab-Test Budget Triage & Cross-Cycle Shift Audit (Per 1,000 US Adults)

All thresholds and `SD-GC-MCP` `α` values are frozen on `2013–2018` dev-cal (`w_cal = WTMEC2YR / 3.0`) and applied blindly to `NHANES 2021–2023` (`WTPH2YR` post-stratified). **`cross-cycle shift` conflates population change, lab/measurement change, and survey-weight change (`WTMEC2YR/3 → WTPH2YR`), which cannot be separated in this dataset.** **`SD-GC-MCP` should be interpreted strictly as a young-adult (`18–44`) safeguard**, not an overall missed-CKD minimizer: at KDIGO-level budget, it trades higher overall missed CKD (`Δ = +12.1 [+6.5, +17.9] / 1k`) to reduce `18–44` missed CKD (`Δ = -18.5 / 1k` young adults). Note also that `Mod_Partial_SCORED_2007` is discrete-valued, producing flat steps on the budget frontier where adjacent dev-cal targets map to the same integer score cutoff.

| Budget | Policy | Cal Target / 1k | Blind Tests / 1k (`Δ` vs Ref) | Shift vs Cal / 1k | CKD Missed / 1k (`Δ` vs Ref) | Undiag. Missed / 1k | `18–44` Missed / 1k Young | Blind wSens |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Budget_SCORED_ge_4` | `Mod_Partial_SCORED_ge_4` | 314.9 | 335.2 (ref) | +20.3 | 43.9 (ref) | 39.1 | 54.0 | 0.6872 |
| `Budget_SCORED_ge_4` | `Tier_0_ZeroLab_LGBM` | 314.9 | 324.9 (-10.3 [-23.6, +3.5]) | +9.7 | 37.4 (-6.4 [-10.2, -2.2]) | 32.1 | 43.3 | 0.7331 |
| `Budget_SCORED_ge_4` | `Tier_1B_Common10_LGBM` | 314.9 | 337.9 (+2.7 [-9.6, +15.2]) | +23.0 | 33.2 (-10.7 [-14.6, -5.6]) | 28.2 | 37.6 | 0.7633 |
| `Budget_SCORED_ge_4` | `SD_GC_MCP_cal_alpha_0.380` | 314.9 | 430.4 (+95.2 [+76.8, +116.3]) | +8.5 | 44.4 (+0.5 [-6.1, +7.8]) | 38.7 | 18.5 | 0.6834 |
| `Budget_KDIGO_Rule` | `KDIGO_Guideline_Rule` | 468.2 | 460.7 (ref) | -7.5 | 27.8 (ref) | 24.3 | 36.2 | 0.8021 |
| `Budget_KDIGO_Rule` | `Tier_0_ZeroLab_LGBM` | 468.2 | 471.4 (+10.7 [-1.1, +22.5]) | +2.8 | 23.6 (-4.1 [-8.0, -0.6]) | 20.3 | 32.6 | 0.8316 |
| `Budget_KDIGO_Rule` | `Tier_1B_Common10_LGBM` | 468.2 | 485.5 (+24.8 [+11.4, +38.6]) | +17.2 | 23.1 (-4.7 [-8.3, -1.1]) | 19.4 | 30.9 | 0.8356 |
| `Budget_KDIGO_Rule` | `SD_GC_MCP_cal_alpha_0.430` | 468.2 | 472.5 (+11.8 [-5.3, +25.8]) | +5.8 | 39.9 (+12.1 [+6.5, +17.9]) | 35.0 | 17.8 | 0.7159 |

## 3. Blind Tests Saved Using Dev-Cal-Frozen Guideline Sensitivity Thresholds (Zero Test Labels)

Thresholds are frozen on `2013–2018` dev-cal (`y_cal`, `w_cal`) to match the dev-cal guideline sensitivity, then applied blindly to `NHANES 2021–2023`. Note that `Mod_Partial_SCORED_ge_4` and `KDIGO_Guideline_Rule` represent **two distinct clinical operating points** (not a head-to-head guideline ranking).

| Reference Guideline | Cal Target wSens | Model | Blind Ref wSens | Blind Model wSens (`Δ` vs Ref [95% CI]) | Ref Tests / 1k | Model Tests / 1k | Saved / 1k [95% CI] | US Millions Saved | `p` (`B=500` floor `0.00399`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `Mod_Partial_SCORED_ge_4` | 0.6701 | `Tier_0_ZeroLab_LGBM` | 0.6872 | 0.6849 (-0.0023 [-0.0439, +0.0334]) | 335.2 | 270.1 | **65.1** [50.7, 78.7] | 16.52M | `0.00399` |
| `Mod_Partial_SCORED_ge_4` | 0.6701 | `Tier_1B_Common10_LGBM` | 0.6872 | 0.7027 (+0.0155 [-0.0315, +0.0500]) | 335.2 | 272.9 | **62.3** [49.1, 76.3] | 15.79M | `0.00399` |
| `KDIGO_Guideline_Rule` | 0.8311 | `Tier_0_ZeroLab_LGBM` | 0.8021 | 0.8395 (+0.0374 [+0.0132, +0.0627]) | 460.7 | 484.1 | **-23.4** [-36.9, -10.1] | -5.92M | `0.00399` |
| `KDIGO_Guideline_Rule` | 0.8311 | `Tier_1B_Common10_LGBM` | 0.8021 | 0.8495 (+0.0474 [+0.0186, +0.0771]) | 460.7 | 511.2 | **-50.5** [-65.2, -36.9] | -12.80M | `0.00399` |

> **Cross-cycle shift interpretation (spin-free):** Against `Mod_Partial_SCORED_ge_4` (`cal 0.6701 → blind ref 0.6872`), frozen thresholds stay near matched sensitivity (`0.6849–0.7027`) and save **`62.3–65.1` tests / 1,000 US adults (`15.79–16.52M` tests; `p = 0.00399` floor, `0/500` sign reversals)**. Against `KDIGO_Guideline_Rule`, KDIGO sensitivity shifts down (`0.8311 → 0.8021`) while static frozen ML thresholds **overshoot blind sensitivity by `+0.0374` to `+0.0474`**, therefore requiring **`23.4–50.5` extra tests / 1,000** (`tests_saved = -23.4` to `-50.5`). Those extra tests capture more CKD cases (not a "loss"), and in the apples-to-apples budget table above ML misses fewer CKD cases (`−4.1` and `−4.7 / 1k`). This pattern **is consistent with** cross-cycle operating-point shift and is directly tested via local recalibration in Section 4 (Part C) below.

## 3B. 10-Split Dev-Cal Threshold-Selection Stability (`seeds 42..51`)

Captures threshold-selection variance across 10 independent `80/20` dev-cal splits (complementing seed-42 Rao–Wu test-side CIs):

| Reference | Model | Cal wSens (Mean ± SD) | Blind `ΔwSens` Mean ± SD [Min, Max] | Tests Saved / 1k Mean ± SD [Min, Max] | US Millions Mean ± SD |
|---|---|---:|---:|---:|---:|
| `Mod_Partial_SCORED_ge_4` | `Tier_0_ZeroLab_LGBM` | 0.6664 ± 0.0330 | +0.0092 ± 0.0265 [-0.0219, +0.0564] | **+53.4 ± 22.1** [+12.5, +80.6] | +13.55 ± 5.60M |
| `Mod_Partial_SCORED_ge_4` | `Tier_1B_Common10_LGBM` | 0.6664 ± 0.0330 | +0.0223 ± 0.0157 [-0.0073, +0.0495] | **+51.1 ± 17.1** [+19.2, +77.8] | +12.95 ± 4.33M |
| `KDIGO_Guideline_Rule` | `Tier_0_ZeroLab_LGBM` | 0.7967 ± 0.0254 | +0.0223 ± 0.0125 [+0.0016, +0.0428] | **+7.6 ± 25.0** [-40.8, +39.9] | +1.92 ± 6.35M |
| `KDIGO_Guideline_Rule` | `Tier_1B_Common10_LGBM` | 0.7967 ± 0.0254 | +0.0304 ± 0.0144 [+0.0030, +0.0484] | **-2.4 ± 26.1** [-50.5, +30.4] | -0.60 ± 6.62M |

## 4. Part C — Label-Efficient Local Threshold Recalibration (`NHANES 2021–2023`, 20 Disjoint Splits)

Tests whether recalibrating sensitivity thresholds on `n_local ∈ {100, 200, 500}` labelled local patients (strictly disjoint from holdout `ev_idx`; 20 overlapping stratified splits summarized with **Nadeau–Bengio corrected resampled 95% CIs**, `df = 19`) recovers guideline sensitivity and test efficiency vs static `2013–2018` frozen thresholds (`n_local = 0`). *(Caveat: local subsets inherit NHANES `WTPH2YR` survey weights; real-world clinics would recalibrate unweighted or with local target-population weights.)*

| Reference | Model | `n_local` | Holdout Ref wSens | Holdout Model wSens (`Δ` [NB 95% CI]) | Tests Saved / 1k [NB 95% CI] | Gain vs Static / 1k [NB 95% CI] | Splits `|ΔwSens| ≤ 2 pp` |
|---|---|---:|---:|---:|---:|---:|---:|
| `Mod_Partial_SCORED_ge_4` | `Tier_0_ZeroLab_LGBM` | 0 | 0.6872 | 0.6849 (-0.0023 [-0.0439, +0.0334]) | **+65.1** [+50.7, +78.7] | +0.0 [+0.0, +0.0] | 100.0% |
| `Mod_Partial_SCORED_ge_4` | `Tier_0_ZeroLab_LGBM` | 100 | 0.6870 | 0.6391 (-0.0479 [-0.0949, -0.0009]) | **+88.8** [+53.8, +123.8] | +23.7 [-11.2, +58.6] | 30.0% |
| `Mod_Partial_SCORED_ge_4` | `Tier_0_ZeroLab_LGBM` | 200 | 0.6876 | 0.6837 (-0.0039 [-0.0704, +0.0626]) | **+41.6** [-23.3, +106.5] | -23.6 [-88.4, +41.2] | 25.0% |
| `Mod_Partial_SCORED_ge_4` | `Tier_0_ZeroLab_LGBM` | 500 | 0.6866 | 0.6762 (-0.0104 [-0.0514, +0.0305]) | **+63.5** [+28.9, +98.0] | -1.4 [-35.1, +32.4] | 45.0% |
| `Mod_Partial_SCORED_ge_4` | `Tier_1B_Common10_LGBM` | 0 | 0.6872 | 0.7027 (+0.0155 [-0.0315, +0.0500]) | **+62.3** [+49.1, +76.3] | +0.0 [+0.0, +0.0] | 100.0% |
| `Mod_Partial_SCORED_ge_4` | `Tier_1B_Common10_LGBM` | 100 | 0.6870 | 0.6599 (-0.0271 [-0.0789, +0.0246]) | **+80.3** [+40.0, +120.6] | +18.1 [-22.0, +58.3] | 30.0% |
| `Mod_Partial_SCORED_ge_4` | `Tier_1B_Common10_LGBM` | 200 | 0.6876 | 0.6738 (-0.0138 [-0.0893, +0.0617]) | **+56.5** [-10.5, +123.5] | -5.7 [-72.5, +61.0] | 5.0% |
| `Mod_Partial_SCORED_ge_4` | `Tier_1B_Common10_LGBM` | 500 | 0.6866 | 0.6729 (-0.0138 [-0.0658, +0.0383]) | **+78.5** [+43.1, +114.0] | +16.2 [-18.5, +50.9] | 45.0% |
| `KDIGO_Guideline_Rule` | `Tier_0_ZeroLab_LGBM` | 0 | 0.8021 | 0.8395 (+0.0374 [+0.0132, +0.0627]) | **-23.4** [-36.9, -10.1] | +0.0 [+0.0, +0.0] | 0.0% |
| `KDIGO_Guideline_Rule` | `Tier_0_ZeroLab_LGBM` | 100 | 0.8013 | 0.7738 (-0.0276 [-0.0726, +0.0175]) | **+60.1** [-7.2, +127.4] | +83.5 [+16.1, +150.8] | 15.0% |
| `KDIGO_Guideline_Rule` | `Tier_0_ZeroLab_LGBM` | 200 | 0.8014 | 0.7912 (-0.0103 [-0.0523, +0.0317]) | **+36.9** [-24.0, +97.9] | +60.3 [-0.6, +121.2] | 30.0% |
| `KDIGO_Guideline_Rule` | `Tier_0_ZeroLab_LGBM` | 500 | 0.8012 | 0.8027 (+0.0015 [-0.0366, +0.0397]) | **+29.4** [-29.0, +87.8] | +53.0 [-4.7, +110.8] | 35.0% |
| `KDIGO_Guideline_Rule` | `Tier_1B_Common10_LGBM` | 0 | 0.8021 | 0.8495 (+0.0474 [+0.0186, +0.0771]) | **-50.5** [-65.2, -36.9] | +0.0 [+0.0, +0.0] | 0.0% |
| `KDIGO_Guideline_Rule` | `Tier_1B_Common10_LGBM` | 100 | 0.8013 | 0.7991 (-0.0022 [-0.0446, +0.0402]) | **+33.6** [-41.3, +108.4] | +84.1 [+9.2, +159.0] | 20.0% |
| `KDIGO_Guideline_Rule` | `Tier_1B_Common10_LGBM` | 200 | 0.8014 | 0.7995 (-0.0019 [-0.0446, +0.0408]) | **+37.3** [-28.8, +103.4] | +88.0 [+21.9, +154.0] | 15.0% |
| `KDIGO_Guideline_Rule` | `Tier_1B_Common10_LGBM` | 500 | 0.8012 | 0.7897 (-0.0115 [-0.0507, +0.0278]) | **+64.6** [-4.2, +133.3] | +115.7 [+47.0, +184.3] | 35.0% |

![Design-Weighted Group Conformal Heuristic & Dev-Cal-Frozen Lab-Test Budget Audit](../figures/fig22_survey_conformal_and_test_budget.png)

![10-Split Threshold-Selection Stability & Local Threshold Recalibration](../figures/fig23_threshold_stability_and_local_recal.png)
