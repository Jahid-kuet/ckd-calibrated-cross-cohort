"""Experiment 6: Modern Tabular Deep Learning (TabResNet + Mini-FT-Transformer),
Calibrated Stacking Meta-Ensemble, and 4-Tier Clinical Diagnostic Cost Ladder.

Development: NHANES 2013-2018 (n~15,000+, KDIGO CKD)
Blind Temporal Test: NHANES 2021-2023 (n=5,516, 0 SEQN overlap)
"""

from __future__ import annotations

import copy
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from harmonize import TIER1_COMMON_FEATURES  # noqa: E402
from metrics_utils import (  # noqa: E402
    bootstrap_ci,
    clip_logit,
    decision_curve_net_benefit,
    evaluate_at_threshold,
    holm_bonferroni,
    paired_bootstrap_test,
    sigmoid,
)

warnings.filterwarnings("ignore")

PROC_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42
BAYES_5 = 1.0 / 6.0

torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(4)
DEVICE = torch.device("cpu")


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class TabResNet(nn.Module):
    def __init__(self, d_in: int, hidden: int = 64, n_blocks: int = 3, dropout: float = 0.2) -> None:
        super().__init__()
        self.in_proj = nn.Linear(d_in, hidden)
        self.blocks = nn.Sequential(*[ResBlock(hidden, dropout=dropout) for _ in range(n_blocks)])
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = self.blocks(h)
        return self.head(h).squeeze(-1)


class MiniFTTransformer(nn.Module):
    """Per-feature learnable tokenizer + [CLS] + 2-layer Pre-LN Transformer Encoder."""

    def __init__(
        self,
        d_in: int,
        d_model: int = 32,
        nhead: int = 4,
        n_layers: int = 2,
        ff_dim: int = 64,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(d_in, d_model) * 0.05)
        self.bias = nn.Parameter(torch.zeros(d_in, d_model))
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, F) -> tokens: (B, F, D)
        tokens = x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        seq = torch.cat([cls, tokens], dim=1)
        out = self.encoder(seq)
        return self.head(out[:, 0, :]).squeeze(-1)


def train_torch_binary(
    model_cls,
    d_in: int,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    X_te: np.ndarray,
    seed: int,
    max_epochs: int = 45,
    patience: int = 7,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Internal 15% stratified split for early stopping (zero leak into outer val/test)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    tr_i, es_i = next(sss.split(X_tr, y_tr))

    ds_tr = TensorDataset(
        torch.tensor(X_tr[tr_i], dtype=torch.float32),
        torch.tensor(y_tr[tr_i], dtype=torch.float32),
    )
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True)

    X_es_t = torch.tensor(X_tr[es_i], dtype=torch.float32, device=DEVICE)
    y_es_t = torch.tensor(y_tr[es_i], dtype=torch.float32, device=DEVICE)
    X_val_t = torch.tensor(X_val, dtype=torch.float32, device=DEVICE)
    X_te_t = torch.tensor(X_te, dtype=torch.float32, device=DEVICE)

    model = model_cls(d_in).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    loss_fn = nn.BCEWithLogitsLoss()

    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_imp = 0

    for _epoch in range(max_epochs):
        model.train()
        for xb, yb in dl_tr:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            es_loss = float(loss_fn(model(X_es_t), y_es_t).item())
        if es_loss < best_loss - 1e-5:
            best_loss = es_loss
            best_state = copy.deepcopy(model.state_dict())
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_logits = model(X_val_t).cpu().numpy()
        te_logits = model(X_te_t).cpu().numpy()
    return val_logits, te_logits


def fit_platt(oof_logits: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    lr = LogisticRegression(C=100.0, solver="lbfgs", max_iter=1000)
    lr.fit(oof_logits.reshape(-1, 1), y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def main() -> None:
    t0 = time.time()
    nh_dev = pd.read_csv(PROC_DIR / "nhanes_dev_2013_2018.csv")
    nh_l = pd.read_csv(PROC_DIR / "nhanes_2021_2023.csv")

    X_dev_df = nh_dev[TIER1_COMMON_FEATURES]
    y_dev = nh_dev["ckd_kdigo"].values
    X_l_df = nh_l[TIER1_COMMON_FEATURES]
    y_l = nh_l["ckd_kdigo"].values

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    base_names = ["logreg", "xgb", "lgbm", "tabresnet", "ft_transformer"]
    oof_logits: dict[str, np.ndarray] = {m: np.zeros(len(y_dev), dtype=float) for m in base_names}
    te_logits_folds: dict[str, list[np.ndarray]] = {m: [] for m in base_names}

    print(
        f"=== Experiment 6 Part A: Tabular Deep Learning + Stacking "
        f"(dev={len(y_dev)}, blind test={len(y_l)}, 5-fold CV) ===",
        flush=True,
    )

    for fold_i, (tr_idx, va_idx) in enumerate(skf.split(X_dev_df, y_dev)):
        tf = time.time()
        imp = SimpleImputer(strategy="median")
        scl = StandardScaler()
        X_tr = scl.fit_transform(imp.fit_transform(X_dev_df.iloc[tr_idx].values))
        X_va = scl.transform(imp.transform(X_dev_df.iloc[va_idx].values))
        X_te = scl.transform(imp.transform(X_l_df.values))
        y_tr = y_dev[tr_idx]
        d_in = X_tr.shape[1]

        # 1. Logistic Regression
        lr = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED + fold_i)
        lr.fit(X_tr, y_tr)
        oof_logits["logreg"][va_idx] = clip_logit(lr.predict_proba(X_va)[:, 1])
        te_logits_folds["logreg"].append(clip_logit(lr.predict_proba(X_te)[:, 1]))

        # 2. XGBoost
        xgb = XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=2.0,
            eval_metric="logloss", random_state=SEED + fold_i, n_jobs=1,
        )
        xgb.fit(X_tr, y_tr)
        oof_logits["xgb"][va_idx] = clip_logit(xgb.predict_proba(X_va)[:, 1])
        te_logits_folds["xgb"].append(clip_logit(xgb.predict_proba(X_te)[:, 1]))

        # 3. LightGBM
        lgbm = LGBMClassifier(
            n_estimators=200, max_depth=3, num_leaves=7, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=2.0,
            random_state=SEED + fold_i, n_jobs=1, verbose=-1,
        )
        lgbm.fit(X_tr, y_tr)
        oof_logits["lgbm"][va_idx] = clip_logit(lgbm.predict_proba(X_va)[:, 1])
        te_logits_folds["lgbm"].append(clip_logit(lgbm.predict_proba(X_te)[:, 1]))

        # 4. PyTorch TabResNet
        va_l_rn, te_l_rn = train_torch_binary(
            TabResNet, d_in, X_tr, y_tr, X_va, X_te, seed=SEED + fold_i * 10
        )
        oof_logits["tabresnet"][va_idx] = va_l_rn
        te_logits_folds["tabresnet"].append(te_l_rn)

        # 5. PyTorch Mini-FT-Transformer
        va_l_ft, te_l_ft = train_torch_binary(
            MiniFTTransformer, d_in, X_tr, y_tr, X_va, X_te, seed=SEED + fold_i * 10 + 1
        )
        oof_logits["ft_transformer"][va_idx] = va_l_ft
        te_logits_folds["ft_transformer"].append(te_l_ft)

        print(f"  Fold {fold_i + 1}/5 complete ({time.time() - tf:.1f}s)", flush=True)

    # Calibrate each base model strictly from OOF logits
    te_probs: dict[str, np.ndarray] = {}
    oof_probs: dict[str, np.ndarray] = {}
    pred_df = pd.DataFrame({
        "patient_id": nh_l["patient_id"].values,
        "y_true_ckd_kdigo": y_l,
    })
    for m in base_names:
        a, b = fit_platt(oof_logits[m], y_dev)
        mean_te_logit = np.mean(np.vstack(te_logits_folds[m]), axis=0)
        oof_probs[f"{m}_platt"] = sigmoid(a * oof_logits[m] + b)
        te_probs[f"{m}_platt"] = sigmoid(a * mean_te_logit + b)
        pred_df[f"{m}_platt"] = np.round(te_probs[f"{m}_platt"], 6)

    # 6. Calibrated Stacking Meta-Ensemble on OOF logits (zero test leakage!)
    Z_oof = np.column_stack([oof_logits[m] for m in base_names])
    Z_te = np.column_stack([np.mean(np.vstack(te_logits_folds[m]), axis=0) for m in base_names])
    meta_lr = LogisticRegression(C=0.5, max_iter=1000, random_state=SEED)
    meta_lr.fit(Z_oof, y_dev)
    meta_weights = {m: round(float(meta_lr.coef_[0, i]), 4) for i, m in enumerate(base_names)}
    meta_weights["intercept"] = round(float(meta_lr.intercept_[0]), 4)
    oof_probs["calibrated_stack_ensemble"] = meta_lr.predict_proba(Z_oof)[:, 1]
    te_probs["calibrated_stack_ensemble"] = meta_lr.predict_proba(Z_te)[:, 1]
    pred_df["calibrated_stack_ensemble"] = np.round(te_probs["calibrated_stack_ensemble"], 6)

    model_rows = []
    model_details: dict = {}
    for k in [f"{m}_platt" for m in base_names] + ["calibrated_stack_ensemble"]:
        ev = evaluate_at_threshold(y_l, te_probs[k], threshold=BAYES_5)
        ci = bootstrap_ci(y_l, te_probs[k], BAYES_5, n_boot=1000, seed=SEED)
        nb = decision_curve_net_benefit(y_l, te_probs[k], [BAYES_5])[0]["net_benefit_model"]
        model_details[k] = {"metrics_bayes5": ev, "ci_95": ci, "net_benefit_bayes5": nb}
        model_rows.append({
            "model": k,
            "roc_auc": ev["roc_auc"],
            "roc_auc_ci_lo": ci["roc_auc"][0],
            "roc_auc_ci_hi": ci["roc_auc"][1],
            "pr_auc": ev["pr_auc"],
            "pr_auc_ci_lo": ci["pr_auc"][0],
            "pr_auc_ci_hi": ci["pr_auc"][1],
            "brier": ev["brier"],
            "ece_10q": ev["ece_10q"],
            "cal_slope": ev["cal_slope"],
            "bacc_bayes5": ev["balanced_accuracy"],
            "sen_bayes5": ev["sensitivity"],
            "spe_bayes5": ev["specificity"],
            "net_benefit_bayes5": nb,
        })
        print(
            f"  {k:26s} | AUC={ev['roc_auc']:.4f} [{ci['roc_auc'][0]:.4f},{ci['roc_auc'][1]:.4f}] "
            f"| PR={ev['pr_auc']:.4f} | Brier={ev['brier']:.4f} | ECE={ev['ece_10q']:.4f} "
            f"| NB={nb:.4f}",
            flush=True,
        )
    print(f"  Stacking meta-learner weights: {meta_weights}", flush=True)

    # Paired bootstrap tests (Holm-corrected)
    comp_tests = []
    for ma in ["calibrated_stack_ensemble", "tabresnet_platt", "ft_transformer_platt"]:
        for mb in ["lgbm_platt", "xgb_platt"]:
            for met_name, fn in [("roc_auc", roc_auc_score), ("pr_auc", average_precision_score), ("brier", brier_score_loss)]:
                r = paired_bootstrap_test(y_l, te_probs[ma], te_probs[mb], fn, n_boot=1000, seed=SEED)
                comp_tests.append({"model_a": ma, "model_b": mb, "metric": met_name, **r})
    adj_ps = holm_bonferroni([t["p_value"] for t in comp_tests])
    for t, ap in zip(comp_tests, adj_ps):
        t["p_holm"] = ap
        t["significant_0.05"] = bool(ap < 0.05)

    # ------------------------------------------------------------------
    # PART B: 4-Tier Clinical Diagnostic Cost-vs-Performance Ladder
    # ------------------------------------------------------------------
    print("\n=== Experiment 6 Part B: Clinical Diagnostic Cost Ladder (4 Resource Tiers) ===", flush=True)
    tiers = {
        "Tier_0_ZeroLab": ["age", "sex_female", "bmi", "sbp", "dbp", "diabetes_hx", "hypertension_hx", "smoking_hx"],
        "Tier_1A_HbA1c": ["age", "sex_female", "bmi", "sbp", "dbp", "diabetes_hx", "hypertension_hx", "smoking_hx", "hba1c"],
        "Tier_1B_Lipids": list(TIER1_COMMON_FEATURES),
        "Tier_1C_CBC": list(TIER1_COMMON_FEATURES) + ["hemoglobin"],
    }
    tier_desc = {
        "Tier_0_ZeroLab": "Questionnaire + Vitals only ($0 lab)",
        "Tier_1A_HbA1c": "Tier 0 + HbA1c",
        "Tier_1B_Lipids": "Tier 1A + Total Cholesterol (Common 10)",
        "Tier_1C_CBC": "Tier 1B + Hemoglobin (CBC)",
    }

    ladder_rows = []
    ladder_probs: dict[str, np.ndarray] = {}
    for m_name in ["lgbm", "xgb"]:
        for t_name, feats in tiers.items():
            X_tr_t = nh_dev[feats].values
            X_te_t = nh_l[feats].values
            oof_l = np.zeros(len(y_dev), dtype=float)
            te_lf = []
            for fold_i, (tr_idx, va_idx) in enumerate(skf.split(X_tr_t, y_dev)):
                imp = SimpleImputer(strategy="median")
                scl = StandardScaler()
                Xt = scl.fit_transform(imp.fit_transform(X_tr_t[tr_idx]))
                Xv = scl.transform(imp.transform(X_tr_t[va_idx]))
                Xe = scl.transform(imp.transform(X_te_t))
                if m_name == "lgbm":
                    clf = LGBMClassifier(
                        n_estimators=200, max_depth=3, num_leaves=7, learning_rate=0.05,
                        subsample=0.8, colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=2.0,
                        random_state=SEED + fold_i, n_jobs=1, verbose=-1,
                    )
                else:
                    clf = XGBClassifier(
                        n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
                        colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=2.0,
                        eval_metric="logloss", random_state=SEED + fold_i, n_jobs=1,
                    )
                clf.fit(Xt, y_dev[tr_idx])
                oof_l[va_idx] = clip_logit(clf.predict_proba(Xv)[:, 1])
                te_lf.append(clip_logit(clf.predict_proba(Xe)[:, 1]))

            a, b = fit_platt(oof_l, y_dev)
            p_te_t = sigmoid(a * np.mean(np.vstack(te_lf), axis=0) + b)
            ladder_probs[f"{m_name}__{t_name}"] = p_te_t
            ev = evaluate_at_threshold(y_l, p_te_t, threshold=BAYES_5)
            nb = decision_curve_net_benefit(y_l, p_te_t, [BAYES_5])[0]["net_benefit_model"]
            ladder_rows.append({
                "model": m_name,
                "tier": t_name,
                "description": tier_desc[t_name],
                "n_features": len(feats),
                "roc_auc": ev["roc_auc"],
                "pr_auc": ev["pr_auc"],
                "brier": ev["brier"],
                "ece_10q": ev["ece_10q"],
                "net_benefit_bayes5": nb,
                "sen_bayes5": ev["sensitivity"],
                "spe_bayes5": ev["specificity"],
                "bacc_bayes5": ev["balanced_accuracy"],
            })
            print(
                f"  [{m_name}] {t_name:16s} ({len(feats):2d} feats) | AUC={ev['roc_auc']:.4f} "
                f"| PR={ev['pr_auc']:.4f} | Brier={ev['brier']:.4f} | ECE={ev['ece_10q']:.4f} "
                f"| NB={nb:.4f}",
                flush=True,
            )

    ladder_tests = []
    for m_name in ["lgbm", "xgb"]:
        p0 = ladder_probs[f"{m_name}__Tier_0_ZeroLab"]
        for t_name in ["Tier_1A_HbA1c", "Tier_1B_Lipids", "Tier_1C_CBC"]:
            pt = ladder_probs[f"{m_name}__{t_name}"]
            for met_name, fn in [("roc_auc", roc_auc_score), ("pr_auc", average_precision_score)]:
                r = paired_bootstrap_test(y_l, pt, p0, fn, n_boot=1000, seed=SEED)
                ladder_tests.append({"model": m_name, "tier_a": t_name, "tier_b": "Tier_0_ZeroLab", "metric": met_name, **r})
    adj_lp = holm_bonferroni([t["p_value"] for t in ladder_tests])
    for t, ap in zip(ladder_tests, adj_lp):
        t["p_holm"] = ap
        t["significant_0.05"] = bool(ap < 0.05)

    out_json = {
        "seed": SEED,
        "elapsed_seconds": round(time.time() - t0, 2),
        "train_n": int(len(y_dev)),
        "test_n": int(len(y_l)),
        "stacking_meta_weights": meta_weights,
        "models": model_details,
        "paired_bootstrap_tests": comp_tests,
        "cost_ladder_rows": ladder_rows,
        "cost_ladder_paired_tests": ladder_tests,
    }
    (RESULTS_DIR / "exp6_deep_tabular_cost.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    pd.DataFrame(model_rows).to_csv(RESULTS_DIR / "exp6_model_comparison.csv", index=False)
    pd.DataFrame(ladder_rows).to_csv(RESULTS_DIR / "exp6_cost_ladder.csv", index=False)
    pred_df.to_csv(RESULTS_DIR / "exp6_nhanes_l_predictions.csv", index=False)
    print(f"\nSaved all Experiment 6 results cleanly in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
