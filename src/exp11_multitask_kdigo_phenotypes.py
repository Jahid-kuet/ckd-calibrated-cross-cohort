"""Experiment 11: Multi-Task Dual-Head KDIGO Phenotype Screening
(eGFR < 60 + uACR >= 30 -> Probabilistic Union & KDIGO High-Risk Prognosis).

Dev: NHANES 2013-2018 (n=15,745, 5-fold OOF) -> Blind Test: NHANES 2021-2023 (n=5,516)
Features: Strictly TIER1_COMMON_FEATURES (10 non-renal variables)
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
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp4_multicalibration_fairness import fit_global_platt  # noqa: E402
from harmonize import TIER1_COMMON_FEATURES  # noqa: E402
from metrics_utils import bootstrap_ci, clip_logit, evaluate_at_threshold, sigmoid  # noqa: E402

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
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class DualHeadTabResNet(nn.Module):
    """Shared residual trunk predicting both CKD pathways simultaneously:
    Head 1 -> eGFR < 60 (ckd_stage35)
    Head 2 -> uACR >= 30 mg/g (albuminuria)
    """

    def __init__(self, d_in: int, hidden: int = 64, n_blocks: int = 3, dropout: float = 0.2) -> None:
        super().__init__()
        self.proj = nn.Linear(d_in, hidden)
        self.blocks = nn.Sequential(*[ResBlock(hidden, dropout=dropout) for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(hidden)
        self.head_egfr = nn.Linear(hidden, 1)
        self.head_uacr = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.norm(self.blocks(self.proj(x)))
        return self.head_egfr(h).squeeze(-1), self.head_uacr(h).squeeze(-1)


def train_dual_resnet_fold(
    X_tr: np.ndarray,
    y_egfr_tr: np.ndarray,
    y_uacr_tr: np.ndarray,
    X_va: np.ndarray,
    X_te: np.ndarray,
    seed: int,
    max_epochs: int = 40,
    patience: int = 6,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    strat_lbl = y_egfr_tr * 2 + y_uacr_tr
    tr_i, es_i = next(StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed).split(X_tr, strat_lbl))

    ds = TensorDataset(
        torch.tensor(X_tr[tr_i], dtype=torch.float32),
        torch.tensor(y_egfr_tr[tr_i], dtype=torch.float32),
        torch.tensor(y_uacr_tr[tr_i], dtype=torch.float32),
    )
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)

    Xes = torch.tensor(X_tr[es_i], dtype=torch.float32, device=DEVICE)
    ye_es = torch.tensor(y_egfr_tr[es_i], dtype=torch.float32, device=DEVICE)
    ya_es = torch.tensor(y_uacr_tr[es_i], dtype=torch.float32, device=DEVICE)
    Xva = torch.tensor(X_va, dtype=torch.float32, device=DEVICE)
    Xte = torch.tensor(X_te, dtype=torch.float32, device=DEVICE)

    model = DualHeadTabResNet(X_tr.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    bce = nn.BCEWithLogitsLoss()

    best_loss, best_state, bad = float("inf"), copy.deepcopy(model.state_dict()), 0
    for _ in range(max_epochs):
        model.train()
        for xb, ye, ya in dl:
            xb, ye, ya = xb.to(DEVICE), ye.to(DEVICE), ya.to(DEVICE)
            opt.zero_grad()
            le, la = model(xb)
            loss = bce(le, ye) + bce(la, ya)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            le_v, la_v = model(Xes)
            vl = float((bce(le_v, ye_es) + bce(la_v, ya_es)).item())
        if vl < best_loss - 1e-5:
            best_loss = vl
            best_state = copy.deepcopy(model.state_dict())
            no_imp = 0
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        va_e, va_a = model(Xva)
        te_e, te_a = model(Xte)
    return va_e.cpu().numpy(), va_a.cpu().numpy(), te_e.cpu().numpy(), te_a.cpu().numpy()


def make_single_pipe(name: str) -> Pipeline:
    if name == "lgbm":
        clf = LGBMClassifier(
            n_estimators=200, max_depth=3, num_leaves=7, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=2.0,
            random_state=SEED, n_jobs=1, verbose=-1,
        )
    elif name == "xgb":
        clf = XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=2.0,
            eval_metric="logloss", random_state=SEED, n_jobs=1,
        )
    elif name == "histgb":
        clf = HistGradientBoostingClassifier(
            max_iter=200, max_depth=3, learning_rate=0.05,
            l2_regularization=2.0, random_state=SEED,
        )
    else:
        raise ValueError(name)
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("scl", StandardScaler()),
        ("clf", clf),
    ])


def main() -> None:
    t0 = time.time()
    nh_dev = pd.read_csv(PROC_DIR / "nhanes_dev_2013_2018.csv")
    nh_l = pd.read_csv(PROC_DIR / "nhanes_2021_2023.csv")

    X_dev_df = nh_dev[TIER1_COMMON_FEATURES]
    X_l_df = nh_l[TIER1_COMMON_FEATURES]
    y_egfr_dev = nh_dev["ckd_stage35"].values
    y_uacr_dev = nh_dev["albuminuria"].values
    y_egfr_l = nh_l["ckd_stage35"].values
    y_uacr_l = nh_l["albuminuria"].values

    endpoints = ["ckd_kdigo", "ckd_stage35", "ckd_albuminuria_only", "ckd_kdigo_high_risk"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    print("=== Experiment 11: Multi-Task Dual-Head KDIGO Phenotype Screening ===", flush=True)

    # 1. DualHeadTabResNet (5-fold CV)
    oof_rn_e = np.zeros(len(nh_dev), dtype=float)
    oof_rn_a = np.zeros(len(nh_dev), dtype=float)
    te_rn_e_f, te_rn_a_f = [], []
    strat_all = y_egfr_dev * 2 + y_uacr_dev
    for fi, (ti, vi) in enumerate(cv.split(X_dev_df, strat_all)):
        imp = SimpleImputer(strategy="median")
        scl = StandardScaler()
        Xt = scl.fit_transform(imp.fit_transform(X_dev_df.iloc[ti].values))
        Xv = scl.transform(imp.transform(X_dev_df.iloc[vi].values))
        Xe = scl.transform(imp.transform(X_l_df.values))
        ve, va, te, ta = train_dual_resnet_fold(Xt, y_egfr_dev[ti], y_uacr_dev[ti], Xv, Xe, seed=SEED + fi * 10)
        oof_rn_e[vi] = ve; oof_rn_a[vi] = va
        te_rn_e_f.append(te); te_rn_a_f.append(ta)
        print(f"  DualHeadTabResNet fold {fi + 1}/5 done ({time.time() - t0:.1f}s)", flush=True)

    te_rn_e = np.mean(np.vstack(te_rn_e_f), axis=0)
    te_rn_a = np.mean(np.vstack(te_rn_a_f), axis=0)

    def combine_dual_heads(oof_e: np.ndarray, oof_a: np.ndarray, te_e: np.ndarray, te_a: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
        ae, be = fit_global_platt(oof_e, y_egfr_dev)
        aa, ba = fit_global_platt(oof_a, y_uacr_dev)
        p_oof_e, p_te_e = sigmoid(ae * oof_e + be), sigmoid(ae * te_e + be)
        p_oof_a, p_te_a = sigmoid(aa * oof_a + ba), sigmoid(aa * te_a + ba)

        # Probabilistic union: P(eGFR<60 OR uACR>=30) = 1 - (1 - p_e)*(1 - p_a) -> Platt calibrate
        u_oof = clip_logit(1.0 - (1.0 - p_oof_e) * (1.0 - p_oof_a))
        u_te = clip_logit(1.0 - (1.0 - p_te_e) * (1.0 - p_te_a))
        au, bu = fit_global_platt(u_oof, nh_dev["ckd_kdigo"].values)
        p_te_union = sigmoid(au * u_te + bu)

        # 2-logit calibrated meta-head for albuminuria-only and KDIGO high-risk
        Z_oof = np.column_stack([oof_e, oof_a])
        Z_te = np.column_stack([te_e, te_a])
        lr_ao = LogisticRegression(C=1.0, max_iter=1000).fit(Z_oof, nh_dev["ckd_albuminuria_only"].values)
        lr_hr = LogisticRegression(C=1.0, max_iter=1000).fit(Z_oof, nh_dev["ckd_kdigo_high_risk"].values)

        preds = {
            "ckd_kdigo": p_te_union,
            "ckd_stage35": p_te_e,
            "ckd_albuminuria_only": lr_ao.predict_proba(Z_te)[:, 1],
            "ckd_kdigo_high_risk": lr_hr.predict_proba(Z_te)[:, 1],
        }
        return preds, p_te_e, p_te_a

    preds_all: dict[str, dict[str, np.ndarray]] = {}
    preds_all["DualHeadTabResNet"], rn_pe, rn_pa = combine_dual_heads(oof_rn_e, oof_rn_a, te_rn_e, te_rn_a)

    # 2. Single-task calibrated GBDTs (LightGBM, XGBoost, HistGBDT)
    lgb_oof_ea: dict[str, np.ndarray] = {}
    lgb_te_ea: dict[str, np.ndarray] = {}
    for m_name in ["lgbm", "xgb", "histgb"]:
        preds_all[m_name] = {}
        for ep in endpoints + ["albuminuria"]:
            y_d = nh_dev[ep].values
            p_oof = cross_val_predict(make_single_pipe(m_name), X_dev_df, y_d, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
            lo_oof = clip_logit(p_oof)
            a, b = fit_global_platt(lo_oof, y_d)
            pf = make_single_pipe(m_name).fit(X_dev_df, y_d)
            lo_te = clip_logit(pf.predict_proba(X_l_df)[:, 1])
            if ep in endpoints:
                preds_all[m_name][ep] = sigmoid(a * lo_te + b)
            if m_name == "lgbm" and ep in ("ckd_stage35", "albuminuria"):
                lgb_oof_ea[ep] = lo_oof
                lgb_te_ea[ep] = lo_te

    # 3. DualHead_LGBM_Union
    preds_all["DualHead_LGBM_Union"], lgb_pe, lgb_pa = combine_dual_heads(
        lgb_oof_ea["ckd_stage35"], lgb_oof_ea["albuminuria"],
        lgb_te_ea["ckd_stage35"], lgb_te_ea["albuminuria"],
    )

    # Evaluate all 5 models x 4 endpoints
    comp_rows = []
    model_order = ["DualHeadTabResNet", "DualHead_LGBM_Union", "lgbm", "xgb", "histgb"]
    for ep in endpoints:
        y_l = nh_l[ep].values
        print(f"\n--- Endpoint: {ep} (prev={y_l.mean()*100:.2f}%) ---", flush=True)
        for m_name in model_order:
            pr = preds_all[m_name][ep]
            ev = evaluate_at_threshold(y_l, pr, threshold=BAYES_5)
            ci = bootstrap_ci(y_l, pr, BAYES_5, n_boot=1000, seed=SEED)
            comp_rows.append({
                "endpoint": ep,
                "model": m_name,
                "roc_auc": ev["roc_auc"],
                "roc_auc_ci_lo": ci["roc_auc"][0],
                "roc_auc_ci_hi": ci["roc_auc"][1],
                "pr_auc": ev["pr_auc"],
                "brier": ev["brier"],
                "ece_10q": ev["ece_10q"],
                "sen_bayes5": ev["sensitivity"],
                "spe_bayes5": ev["specificity"],
            })
            print(
                f"  {m_name:22s} | AUC={ev['roc_auc']:.4f} [{ci['roc_auc'][0]:.4f},{ci['roc_auc'][1]:.4f}] "
                f"| PR={ev['pr_auc']:.4f} | Brier={ev['brier']:.4f} | ECE={ev['ece_10q']:.4f}",
                flush=True,
            )

    # ------------------------------------------------------------------
    # Confirmatory-Lab Phenotype Routing Audit (eGFR-only vs Albuminuria-only)
    # ------------------------------------------------------------------
    print("\n=== Confirmatory-Lab Phenotype Routing Audit (NHANES 2021-23 Exclusive CKD Cases) ===", flush=True)
    m_egfr_only = (y_egfr_l == 1) & (y_uacr_l == 0)
    m_alb_only = (y_uacr_l == 1) & (y_egfr_l == 0)
    pi_e = float(y_egfr_dev.mean())
    pi_a = float(y_uacr_dev.mean())

    routing_rows = []
    routing_summary = {}
    for m_lbl, pe, pa in [("DualHeadTabResNet", rn_pe, rn_pa), ("DualHead_LGBM_Union", lgb_pe, lgb_pa)]:
        # Relative risk ratio: which pathway shows higher elevation above population baseline?
        pred_egfr_first = (pe / pi_e) >= (pa / pi_a)
        tp_e = int((m_egfr_only & pred_egfr_first).sum())
        fn_e = int((m_egfr_only & (~pred_egfr_first)).sum())
        tp_a = int((m_alb_only & (~pred_egfr_first)).sum())
        fn_a = int((m_alb_only & pred_egfr_first).sum())
        rec_e = tp_e / max(1, tp_e + fn_e)
        rec_a = tp_a / max(1, tp_a + fn_a)
        bacc = 0.5 * (rec_e + rec_a)
        routing_rows.extend([
            {"model": m_lbl, "true_phenotype": "Stage3-5 Only (eGFR<60)", "routed_creatinine_egfr": tp_e, "routed_urine_acr": fn_e, "recall": round(rec_e, 4)},
            {"model": m_lbl, "true_phenotype": "Albuminuria Only (uACR>=30)", "routed_creatinine_egfr": fn_a, "routed_urine_acr": tp_a, "recall": round(rec_a, 4)},
        ])
        routing_summary[m_lbl] = {
            "egfr_only_n": int(m_egfr_only.sum()),
            "alb_only_n": int(m_alb_only.sum()),
            "egfr_only_recall": round(rec_e, 4),
            "alb_only_recall": round(rec_a, 4),
            "balanced_routing_accuracy": round(bacc, 4),
        }
        print(
            f"  {m_lbl:22s} | eGFR-only recall={rec_e:.3f} ({tp_e}/{tp_e+fn_e}) "
            f"| Alb-only recall={rec_a:.3f} ({tp_a}/{tp_a+fn_a}) | BAcc={bacc:.3f}",
            flush=True,
        )

    out_json = {
        "seed": SEED,
        "elapsed_seconds": round(time.time() - t0, 2),
        "endpoint_comparison": comp_rows,
        "phenotype_routing_summary": routing_summary,
        "phenotype_routing_matrix": routing_rows,
    }
    (RESULTS_DIR / "exp11_multitask_phenotypes.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    pd.DataFrame(comp_rows).to_csv(RESULTS_DIR / "exp11_endpoint_comparison.csv", index=False)
    pd.DataFrame(routing_rows).to_csv(RESULTS_DIR / "exp11_phenotype_routing.csv", index=False)
    print(f"\nSaved all Experiment 11 results cleanly in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
