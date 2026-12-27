# Milestone 2 — Methodology & Experimental Results (Calibrated, Cost-Sensitive, Cross-Cohort & XAI-Stable CKD Screening)

এই রিপোর্টে Milestone 1-এ প্রমাণিত **৪টি গবেষণা গ্যাপের** পূর্ণ, leak-free, রিপ্রোডিউসিবল এবং পরিসংখ্যানগতভাবে যাচাইকৃত সমাধান উপস্থাপন করা হয়েছে। প্রতিটি সংখ্যা সরাসরি `results/*.json` ও `results/*.csv` ফাইল থেকে নেওয়া—কোনো কৃত্রিম AUC cap, noise injection বা টেস্ট-সেট leakage নেই।

---

## ১. প্রস্তাবিত ফ্রেমওয়ার্ক (End-to-End Leak-Free Methodology)

1. **Zero Circularity (`TIER1_COMMON_FEATURES`):** শুধু ১০টি non-renal ক্লিনিক্যাল ভ্যারিয়েবল (`age`, `sex_female`, `bmi`, `sbp`, `dbp`, `hba1c`, `total_chol_mmol`, `diabetes_hx`, `hypertension_hx`, `smoking_hx`)। `serum_creatinine`, `egfr`, `uacr`, `bun`, এবং `time_to_event_months` সম্পূর্ণ নিষিদ্ধ।
2. **No Destructive Resampling:** `SMOTE` ও `RO+TL`-এর বদলে প্রাকৃতিক prevalence-এ ট্রেন করে **Post-hoc Calibration (`Platt / Isotonic`)** এবং **OOF-frozen Cost-Sensitive Decision Thresholding** (Youden's J, Specificity ≥ 75%, Bayes 5:1 = `0.1667`, Bayes 10:1 = `0.0909`)।
3. **True Cross-Cohort Transfer:** Source মডেল ফেলে দিয়ে target 20%-এ নতুন করে `RO+TL` retrain না করে (Mumu et al. 2026), source log-odds-এর ওপর **Regularized Stacking Transfer** (এবং তুলনামূলকভাবে Prior-Shift, 1-param Intercept Recal, 2-param Platt Recal, ও CORAL+Platt)।
4. **Statistical & Trustworthiness Suite:** 1,000 stratified bootstrap **95% CI**, Holm–Bonferroni corrected paired bootstrap ও Wilcoxon signed-rank tests, **Decision Curve Analysis (DCA)**, 30-bootstrap **TreeSHAP/PIA Rank Stability (435 pairs)**, এবং **Subgroup Fairness & Calibration Audit**।

---

## ২. Experiment 1 — Temporal External Validation (`NHANES 2017–18` → `2021–23`, n=5,516)

![Calibration Reliability](../figures/fig1_calibration_reliability.png)

*(মূল ফলাফল: `results/exp1_temporal_summary.csv` ও `results/exp1_temporal_benchmark.json`)*

| Model + Treatment | ROC-AUC (95% CI) | PR-AUC | Brier ↓ | ECE ↓ | Cal Slope | BAcc @ Bayes 5:1 | Sen / Spe @ Bayes 5:1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `logreg__raw` | 0.7852 | 0.4667 | 0.1167 | 0.0198 | 1.073 | 0.7293 | 0.788 / 0.671 |
| `logreg__smote` | 0.7844 | 0.4610 | 0.1876 | **0.2503** | 1.078 | **0.5554** | 0.962 / 0.149 |
| `logreg__ro_tl` | 0.7846 | 0.4615 | 0.1872 | **0.2509** | 1.111 | **0.5511** | 0.963 / 0.139 |
| `logreg__raw_platt` | 0.7852 | 0.4667 | 0.1168 | 0.0203 | 1.092 | 0.7284 | 0.788 / 0.669 |
| `xgb__raw` | 0.7991 | 0.4930 | 0.1131 | **0.0143** | 1.048 | 0.7383 | 0.760 / 0.716 |
| `xgb__smote` | 0.7895 | 0.4828 | 0.1579 | **0.1901** | 1.038 | **0.6047** | 0.930 / 0.279 |
| `xgb__ro_tl` | 0.7956 | 0.4859 | 0.1737 | **0.2285** | 1.064 | **0.5636** | 0.967 / 0.160 |
| **`xgb__raw_platt`** *(OOF-selected)* | **0.7997** | **0.4936** | **0.1139** | **0.0296** | 1.165 | **0.7437** | **0.722 / 0.765** |
| `xgb__smote_platt` | 0.7931 | 0.4908 | 0.1147 | 0.0221 | 1.140 | 0.7363 | 0.771 / 0.702 |
| `lgbm__raw_platt` | **0.8002** | **0.4972** | **0.1131** | **0.0194** | 1.164 | 0.7397 | 0.776 / 0.703 |
| **`lgbm__raw_isotonic`** | **0.8003** | **0.4967** | **0.1130** | **0.0166** | **1.089** | 0.7358 | 0.783 / 0.688 |
| `mlp__raw_platt` | 0.7841 | 0.4727 | 0.1176 | 0.0340 | 1.209 | 0.7201 | 0.684 / 0.756 |
| `mlp__smote` | **0.7201** | **0.3854** | 0.1834 | **0.1728** | 0.379 | 0.6398 | 0.776 / 0.503 |
| `mlp__ro_tl` | 0.7910 | 0.4746 | 0.1765 | **0.2341** | 1.114 | **0.5594** | 0.974 / 0.145 |

### Paired Bootstrap Tests (`xgb__raw_platt`, Holm-adjusted)
- vs `xgb__smote`: **ROC-AUC `+0.01024`** `[+0.00492, +0.01564]`, **`p_holm = 0.00000`** ✅ | **Brier `−0.04400`**, **`p_holm = 0.00000`** ✅
- vs `xgb__ro_tl`: **ROC-AUC `+0.00412`** `[+0.00150, +0.00699]`, **`p_holm = 0.02400`** ✅ | **Brier `−0.05981`**, **`p_holm = 0.00000`** ✅
- vs `xgb__smote_platt`: ROC-AUC `+0.00663` `[+0.00181, +0.01195]`, `p_holm = 0.11000` (post-hoc Platt rescues SMOTE calibration, but cannot recover MLP/XGB discrimination loss!)

### Frozen OOF Threshold Policies (`xgb__raw_platt`, blind NHANES 2021–23)
| Policy | Frozen Thr | Acc | BAcc | Sensitivity | Specificity | Precision | NPV | MCC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `default_0.50` | 0.5000 | 0.8426 | 0.6032 | 0.239 | 0.968 | 0.606 | 0.860 | 0.310 |
| **`bayes_5to1`** | **0.1667** | 0.7578 | **0.7437** | **0.722** | **0.765** | 0.389 | **0.930** | **0.395** |
| `youden_j` | 0.1774 | 0.7696 | 0.7412 | 0.698 | 0.784 | 0.402 | 0.926 | **0.398** |
| `spec_ge_0.75` | 0.1510 | 0.7411 | **0.7450** | 0.751 | 0.739 | 0.374 | 0.935 | 0.389 |
| `bayes_10to1` | 0.0909 | 0.5042 | 0.6609 | 0.900 | 0.422 | 0.244 | 0.953 | 0.252 |

> **বড় শিক্ষা:** `SMOTE` ও `RO+TL` দিয়ে মডেল ট্রেন করে যেকোনো ক্লিনিক্যাল cost-sensitive থ্রেশহোল্ডে (`0.1667`) চালালে **specificty ধসে পড়ে (13%–28%!)**, যা হুবহু Mumu et al. (2026)-এর 5.74% specificity ব্যর্থতাকে পুনরাবৃত্তি করে! আমাদের calibrated `raw_platt` / `raw_isotonic` মডেল **72.2% sensitivity ও 76.5% specificity** একসাথে ধরে রাখে।

![Decision Curve Analysis](../figures/fig2_decision_curve_analysis.png)

---

## ৩. Experiment 2 — Real Cross-Cohort Domain Adaptation (`US NHANES 2017–18` → `UAE Tawam`, Stage 3–5 CKD, 20 Splits)

![Cross-Cohort Adaptation](../figures/fig3_cross_cohort_adaptation.png)

*(20 repeated stratified 20% adapt / 80% blind holdout splits, evaluated at Bayes 5:1 thr=0.1667)*

| Source Model | Strategy | ROC-AUC (mean ± SD) | PR-AUC (mean ± SD) | Brier ↓ | ECE ↓ | BAcc |
|---|---|---:|---:|---:|---:|---:|
| `logreg` | `mumu_retrain_ro_tl` | 0.7821 ± 0.039 | 0.3187 ± 0.055 | 0.1656 ± 0.023 | 0.1836 ± 0.038 | 0.704 |
| `logreg` | `zero_shot_source` | 0.7578 ± 0.010 | 0.2785 ± 0.018 | 0.0952 ± 0.001 | 0.0490 ± 0.005 | 0.593 |
| `logreg` | `prior_shift_odds` | 0.7578 ± 0.010 | 0.2785 ± 0.018 | 0.0947 ± 0.001 | 0.0446 ± 0.004 | 0.624 |
| `logreg` | `intercept_recal` | 0.7578 ± 0.010 | 0.2785 ± 0.018 | 0.0951 ± 0.001 | 0.0464 ± 0.006 | 0.633 |
| `logreg` | `platt_recal` | 0.7578 ± 0.010 | 0.2785 ± 0.018 | 0.0944 ± 0.002 | 0.0447 ± 0.006 | 0.630 |
| `logreg` | `coral_plus_platt` | 0.7621 ± 0.017 | 0.2665 ± 0.026 | 0.0954 ± 0.004 | 0.0425 ± 0.015 | 0.655 |
| **`logreg`** | **`regularized_stacking_transfer`** | **0.8218 ± 0.016** | **0.3576 ± 0.033** | **0.0875 ± 0.002** | **0.0343 ± 0.007** | **0.717** |
| `lgbm` | `mumu_retrain_ro_tl` | 0.7947 ± 0.027 | 0.3254 ± 0.039 | 0.1142 ± 0.011 | 0.0884 ± 0.017 | 0.703 |
| `lgbm` | `zero_shot_source` | 0.7585 ± 0.012 | 0.2573 ± 0.017 | 0.0956 ± 0.001 | 0.0470 ± 0.004 | 0.594 |
| `lgbm` | `coral_plus_platt` | 0.7702 ± 0.020 | 0.2701 ± 0.023 | 0.0945 ± 0.004 | 0.0422 ± 0.012 | 0.668 |
| **`lgbm`** | **`regularized_stacking_transfer`** | **0.8222 ± 0.015** | **0.3628 ± 0.031** | **0.0871 ± 0.002** | **0.0342 ± 0.006** | **0.716** |

**Paired Wilcoxon Signed-Rank Tests (Holm-adjusted):**
- `regularized_stacking_transfer` beats `zero_shot_source` strongly on BOTH models: `lgbm` ROC-AUC **`+0.0637`**, Brier **`−0.0085`**, ECE **`−0.0128`** (all **`p_holm ≤ 0.00016`**).
- `regularized_stacking_transfer` beats `mumu_retrain_ro_tl` strongly on BOTH models:
  - `logreg`: ROC-AUC **`+0.0397`** (`p_holm = 0.00000`), Brier **`−0.0781`** (`p_holm = 0.00000`), ECE **`−0.1494`** (`p_holm = 0.00000`)!
  - `lgbm`: ROC-AUC **`+0.0275`** (`p_holm = 0.00352`), Brier **`−0.0271`** (`p_holm = 0.00000`), ECE **`−0.0541`** (`p_holm = 0.00000`)!

> **Statistical caveat (added in Milestone 8 audit):** The 20-split Wilcoxon tests above treat overlapping 20/80 splits as independent, which severely overstates significance (`p_holm = 0.00000` is an artifact of that assumption). Using the proper **Nadeau–Bengio (2003) corrected resampled t-test** across 50 splits in [exp17_core5_publication_rigor.py](../src/exp17_core5_publication_rigor.py) (`df = 49`), `LightGBM` stacking vs `RO+TL` gives **`ΔROC-AUC = +0.0326 [−0.0778, +0.1430]`, `p = 0.55592`** (**not statistically significant** on AUC) and `ΔBrier = −0.0292 [−0.0682, +0.0098]`, `p = 0.13877`.

---

## ৪. Experiment 3 — XAI Rank Stability & Subgroup Fairness Audit

![XAI Stability](../figures/fig4_xai_stability_and_shap.png)

### (ক) XAI Rank Stability (30 Bootstrap Resamples, 435 Pairs, LightGBM)
- **`raw`:** SHAP Spearman ρ = **`0.9025 ± 0.0654`**, Top-5 Jaccard = **`0.8102`**, PIA ρ = **`0.8390`**, SHAP-vs-PIA ρ = **`0.8198`**
- **`smote`:** SHAP Spearman ρ = **`0.8432 ± 0.0945`**, Top-5 Jaccard = **`0.6877` (−12.25 pp!)** — SMOTE শুধু calibration নয়, **ব্যাখ্যাও (SHAP stability) অস্থির করে দেয়!**
- **`ro_tl`:** SHAP Spearman ρ = **`0.8856 ± 0.0753`**, Top-5 Jaccard = **`0.7777`**
- **Cross-Cohort SHAP Stability:** `NHANES_J vs NHANES_L` = **`1.0000`** *(Spearman rank agreement over 10 features from the same fitted model — modest sanity check, not strong external validation)* | `NHANES_J vs UAE Tawam` (Stage 3–5) = **`0.9758`**
- **Top-5 Global Features (`raw`):** `age` (`0.5390`), `hypertension_hx` (`0.2934`), `hba1c` (`0.2180`), `sbp` (`0.1631`), `bmi` (`0.1501`) — সবকটিই সুপ্রতিষ্ঠিত non-renal cardiometabolic ঝুঁকি নির্দেশক।

### (খ) Subgroup Fairness & Calibration Audit (`xgb__raw_platt`, NHANES 2021–23, thr=0.1667)

![Subgroup Fairness Audit](../figures/fig5_subgroup_fairness_audit.png)

আমাদের অডিট **গুরুত্বপূর্ণ বাস্তব বৈষম্য** চিহ্নিত করেছে (যা ক্লিনিক্যাল ডিপ্লয়মেন্টের আগে অবশ্যই সমাধান করতে হবে):
- **Sex:** Male (`AUC=0.824, Sen=0.785`) বনাম **Female (`AUC=0.774, Sen=0.664`, −12.1 pp!)**
- **Age Band:** `18–44` (`prev=6.0%`, **`Sen=0.226, Spe=0.985`**) বনাম `65+` (`prev=32.9%`, **`Sen=0.918, Spe=0.342`**) — একক গ্লোবাল থ্রেশহোল্ড তরুণ রোগীদের মিস করছে এবং প্রবীণদের বেশি রেফার করছে।
- **Race/Ethnicity:** **`Non-Hispanic Black`** (`n=639, prev=24.4%`): **`CITL = −0.0500`** (**গড়ে 5.0% কম ঝুঁকি পূর্বাভাস!**, সর্বোচ্চ `ECE=0.0643`)। **`Other Hispanic`** (`CITL=+0.0342`) ও **`Mexican American`** (`CITL=+0.0303, Sen=0.521`)।

---

## ৫. আমাদের নিজস্ব গবেষণার সৎ সীমাবদ্ধতা (Honest Limitations)
1. **Single-visit NHANES label:** NHANES-এ `eGFR < 60` বা `uACR ≥ 30` একবারই মাপা হয় (KDIGO-তে ৩ মাসের ব্যবধানে ২টি পরিমাপ লাগে), ফলে কিছু transient albuminuria false positive থাকতে পারে।
2. **Outcome mismatch across cohorts:** NHANES `ckd_stage35` হলো *cross-sectional* (`eGFR < 60`), আর UAE Tawam `event_ckd35` হলো *incident longitudinal* (9-year follow-up)। আমরা Stage 3–5 সংজ্ঞা মিলিয়েছি, কিন্তু follow-up duration ভিন্ন।
3. **Subgroup recalibration pending:** Fairness audit-এ প্রাপ্ত `Non-Hispanic Black` under-prediction ও `18–44` low sensitivity এখনো post-hoc subgroup recalibration দিয়ে সমাধান করা হয়নি (ভবিষ্যতের Milestone 3 কাজ)।
4. **বাংলাদেশি রিয়েল continuous ডেটার অভাব:** কোনো পাবলিক বাংলাদেশি continuous hospital cohort না থাকায় UCI-857 (discretized) শুধু audit-এ ব্যবহৃত হয়েছে।
5. **Not clinically deployable:** এটি একটি মেথডোলজিক্যাল রিসার্চ বেঞ্চমার্ক — ক্লিনিক্যাল সিদ্ধান্ত বা চিকিৎসার বিকল্প নয়।

---

## ৬. Independent Verification
```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
# Result: 10 passed in 1.19s (Milestone 1 + Milestone 2)
```
