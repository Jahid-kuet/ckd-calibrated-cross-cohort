"""Experiment 16: End-to-End Differentiable CAL-CON-MT Network
(Calibrated, Fairness-Regularized, Conformal-Sharpness Multi-Task TabResNet).

Composite training objective (ZERO race feature used at inference time!):
  L_total = L_task (eGFR<60 + uACR>=30 + 0.5*probabilistic_union)
          + lam_cal  * L_subgroup_cal   (batch race-group calibration penalty)
          + lam_conf * L_soft_conformal (differentiable {0,1} ambiguity penalty)

Controlled ablation on strictly leak-free 80/20 NHANES 2013-2018 -> blind 2021-2023:
  1. Base_DualHead          (lam_cal=0.0, lam_conf=0.0)
  2. DualHead_SubgroupCal   (lam_cal=3.0, lam_conf=0.0)
  3. DualHead_ConformalSharp(lam_cal=0.0, lam_conf=0.15)
  4. CAL_CON_MT_Full        (lam_cal=3.0, lam_conf=0.15)
  5. Modular_LGBM_Platt     (modular reference on exact same 80/20 split)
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
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp4_multicalibration_fairness import age_band_arr, fit_global_platt  # noqa: E402
from exp9_group_conditional_conformal import RACE_LABELS, fit_group_quantiles  # noqa: E402
from harmonize import TIER1_COMMON_FEATURES  # noqa: E402
from metrics_utils import clip_logit, compute_ece, evaluate_at_threshold, sigmoid  # noqa: E402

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


class DualHeadCalConNet(nn.Module):
    """Shared residual trunk -> (eGFR<60 logit, uACR>=30 logit). Strictly race-free input."""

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


def cal_con_mt_loss(
    z_e: torch.Tensor,
    z_a: torch.Tensor,
    y_e: torch.Tensor,
    y_a: torch.Tensor,
    y_k: torch.Tensor,
    race_id: torch.Tensor,
    lam_cal: float,
    lam_conf: float,
    tau0: float = 0.22,
    tau1: float = 0.90,
    temp: float = 0.05,
) -> torch.Tensor:
    bce = nn.BCEWithLogitsLoss()
    p_e = torch.sigmoid(z_e)
    p_a = torch.sigmoid(z_a)
    p_union = torch.clamp(1.0 - (1.0 - p_e) * (1.0 - p_a), 1e-6, 1.0 - 1e-6)
    z_union = torch.logit(p_union)

    loss = bce(z_e, y_e) + bce(z_a, y_a) + 0.5 * bce(z_union, y_k)

    # Differentiable race-group calibration penalty (training loss ONLY; never a model feature!)
    if lam_cal > 0.0:
        b_size = float(y_k.size(0))
        pen_cal = torch.zeros((), dtype=z_e.dtype, device=z_e.device)
        for gid in torch.unique(race_id):
            mask = race_id == gid
            ng = mask.sum()
            if ng >= 8:
                gap = p_union[mask].mean() - y_k[mask].mean()
                pen_cal = pen_cal + (float(ng.item()) / b_size) * (gap * gap)
        loss = loss + lam_cal * pen_cal

    # Differentiable soft conformal ambiguity penalty (encourages sharp {0} / {1} separation)
    if lam_conf > 0.0:
        soft_in0 = torch.sigmoid((tau0 - p_union) / temp)
        soft_in1 = torch.sigmoid((tau1 - (1.0 - p_union)) / temp)
        pen_conf = torch.mean(soft_in0 * soft_in1)
        loss = loss + lam_conf * pen_conf

    return loss


def train_variant(
    X_fit: np.ndarray,
    ye_fit: np.ndarray,
    ya_fit: np.ndarray,
    yk_fit: np.ndarray,
    rc_fit: np.ndarray,
    X_cal: np.ndarray,
    X_te: np.ndarray,
    lam_cal: float,
    lam_conf: float,
    seed: int = SEED,
    max_epochs: int = 45,
    patience: int = 7,
    batch_size: int = 512,
) -> dict[str, np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    strat = ye_fit * 2 + ya_fit
    tr_i, es_i = next(StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed).split(X_fit, strat))

    ds = TensorDataset(
        torch.tensor(X_fit[tr_i], dtype=torch.float32),
        torch.tensor(ye_fit[tr_i], dtype=torch.float32),
        torch.tensor(ya_fit[tr_i], dtype=torch.float32),
        torch.tensor(yk_fit[tr_i], dtype=torch.float32),
        torch.tensor(rc_fit[tr_i], dtype=torch.long),
    )
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)

    Xes = torch.tensor(X_fit[es_i], dtype=torch.float32, device=DEVICE)
    yee = torch.tensor(ye_fit[es_i], dtype=torch.float32, device=DEVICE)
    yae = torch.tensor(ya_fit[es_i], dtype=torch.float32, device=DEVICE)
    yke = torch.tensor(yk_fit[es_i], dtype=torch.float32, device=DEVICE)
    rce = torch.tensor(rc_fit[es_i], dtype=torch.long, device=DEVICE)

    model = DualHeadCalConNet(X_fit.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)

    best_loss, best_state, bad = float("inf"), copy.deepcopy(model.state_dict()), 0
    for _ in range(max_epochs):
        model.train()
        for xb, ye, ya, yk, rc in dl:
            xb, ye, ya, yk, rc = xb.to(DEVICE), ye.to(DEVICE), ya.to(DEVICE), yk.to(DEVICE), rc.to(DEVICE)
            opt.zero_grad()
            ze, za = model(xb)
            loss = cal_con_mt_loss(ze, za, ye, ya, yk, rc, lam_cal=lam_cal, lam_conf=lam_conf)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            ze_v, za_v = model(Xes)
            vl = float(cal_con_mt_loss(ze_v, za_v, yee, yae, yke, rce, lam_cal=lam_cal, lam_conf=lam_conf).item())
        if vl < best_loss - 1e-5:
            best_loss = vl
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        def infer(X_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            zt = torch.tensor(X_arr, dtype=torch.float32, device=DEVICE)
            ze, za = model(zt)
            pe = torch.sigmoid(ze).cpu().numpy()
            pa = torch.sigmoid(za).cpu().numpy()
            pu = np.clip(1.0 - (1.0 - pe) * (1.0 - pa), 1e-6, 1.0 - 1e-6)
            return pe, pa, pu

        pe_c, pa_c, pu_c = infer(X_cal)
        pe_t, pa_t, pu_t = infer(X_te)

    return {"pe_cal": pe_c, "pa_cal": pa_c, "pu_cal": pu_c, "pe_te": pe_t, "pa_te": pa_t, "pu_te": pu_t}


def eval_variant(
    name: str,
    y_cal: np.ndarray,
    ab_cal: np.ndarray,
    p_cal: np.ndarray,
    y_l: np.ndarray,
    ye_l: np.ndarray,
    yh_l: np.ndarray,
    ab_l: np.ndarray,
    rc_l: np.ndarray,
    p_te: np.ndarray,
    pe_te: np.ndarray,
    lam_cal: float,
    lam_conf: float,
) -> tuple[dict, list[dict]]:
    ev = evaluate_at_threshold(y_l, p_te, threshold=BAYES_5)
    auc_s35 = float(roc_auc_score(ye_l, pe_te))
    auc_hr = float(roc_auc_score(yh_l, p_te))

    # Race-free inference equity audit
    race_citls = {}
    sub_rows = []
    for r in sorted(set(rc_l)):
        mr = rc_l == r
        citl_r = float(p_te[mr].mean() - y_l[mr].mean())
        ece_r = compute_ece(y_l[mr], p_te[mr], n_bins=10)
        race_citls[r] = citl_r
        sub_rows.append({
            "variant": name,
            "race": r,
            "n": int(mr.sum()),
            "prev": round(float(y_l[mr].mean()), 4),
            "citl": round(citl_r, 4),
            "ece_10q": round(ece_r, 4),
        })
    max_abs_citl = max(abs(v) for v in race_citls.values())
    nhb_citl = race_citls.get("Non-Hispanic Black", 0.0)

    # Exchangeable 90% Age×Class GC-MCP conformal sets fitted strictly on cal_holdout
    q0_a, q1_a = fit_group_quantiles(y_cal, p_cal, ab_cal, alpha=0.10, min_group_n=25)
    in0 = p_te <= np.array([q0_a[a] for a in ab_l])
    in1 = (1.0 - p_te) <= np.array([q1_a[a] for a in ab_l])
    sz = in0.astype(int) + in1.astype(int)
    only0 = in0 & (~in1)
    both = in0 & in1
    w_age = min(float(np.mean(in1[(ab_l == a) & (y_l == 1)])) for a in sorted(set(ab_l)))

    row = {
        "variant": name,
        "lam_cal": lam_cal,
        "lam_conf": lam_conf,
        "roc_auc_kdigo": ev["roc_auc"],
        "pr_auc_kdigo": ev["pr_auc"],
        "brier_kdigo": ev["brier"],
        "ece_kdigo": ev["ece_10q"],
        "roc_auc_stage35": round(auc_s35, 4),
        "roc_auc_high_risk": round(auc_hr, 4),
        "max_race_abs_citl": round(max_abs_citl, 4),
        "nh_black_citl": round(nhb_citl, 4),
        "gc_mcp_worst_age_cov": round(w_age, 4),
        "gc_mcp_avg_set_size": round(float(np.mean(sz)), 4),
        "gc_mcp_pct_conf_neg": round(100.0 * float(np.mean(only0)), 2),
        "gc_mcp_pct_refer": round(100.0 * float(np.mean(both)), 2),
        "gc_mcp_npv_neg": round(float(np.mean(y_l[only0] == 0)), 4) if np.any(only0) else 0.0,
    }
    return row, sub_rows


def main() -> None:
    t0 = time.time()
    nh_dev = pd.read_csv(PROC_DIR / "nhanes_dev_2013_2018.csv")
    nh_l = pd.read_csv(PROC_DIR / "nhanes_2021_2023.csv")

    X_dev_df = nh_dev[TIER1_COMMON_FEATURES]
    X_l_df = nh_l[TIER1_COMMON_FEATURES]
    ye_dev = nh_dev["ckd_stage35"].values
    ya_dev = nh_dev["albuminuria"].values
    yk_dev = nh_dev["ckd_kdigo"].values

    ye_l = nh_l["ckd_stage35"].values
    yh_l = nh_l["ckd_kdigo_high_risk"].values
    yk_l = nh_l["ckd_kdigo"].values

    ab_dev = age_band_arr(nh_dev["age"].values)
    ab_l = age_band_arr(nh_l["age"].values)
    rc_dev_str = pd.Series(nh_dev["race_eth_code"].values).map(RACE_LABELS).fillna("Other/Multi-Racial").values
    rc_l_str = pd.Series(nh_l["race_eth_code"].values).map(RACE_LABELS).fillna("Other/Multi-Racial").values
    rc_map = {r: i for i, r in enumerate(sorted(set(rc_dev_str)))}
    rc_dev_id = np.array([rc_map[r] for r in rc_dev_str], dtype=int)

    # Strictly exchangeable 80/20 split of NHANES 2013-2018
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    fit_i, cal_i = next(sss.split(X_dev_df, yk_dev))

    imp = SimpleImputer(strategy="median")
    scl = StandardScaler()
    X_fit = scl.fit_transform(imp.fit_transform(X_dev_df.iloc[fit_i].values))
    X_cal = scl.transform(imp.transform(X_dev_df.iloc[cal_i].values))
    X_te = scl.transform(imp.transform(X_l_df.values))

    print(f"=== Experiment 16: End-to-End Differentiable CAL-CON-MT Ablation (fit={len(fit_i)}, cal={len(cal_i)}, test={len(yk_l)}) ===", flush=True)
    comp_rows = []
    sub_all = []

    configs = [
        ("Base_DualHead", 0.0, 0.0),
        ("DualHead_SubgroupCal", 3.0, 0.0),
        ("DualHead_ConformalSharp", 0.0, 0.15),
        ("CAL_CON_MT_Full", 3.0, 0.15),
    ]
    for name, l_cal, l_conf in configs:
        out = train_variant(
            X_fit, ye_dev[fit_i], ya_dev[fit_i], yk_dev[fit_i], rc_dev_id[fit_i],
            X_cal, X_te, lam_cal=l_cal, lam_conf=l_conf, seed=SEED,
        )
        row, srows = eval_variant(
            name, yk_dev[cal_i], ab_dev[cal_i], out["pu_cal"],
            yk_l, ye_l, yh_l, ab_l, rc_l_str, out["pu_te"], out["pe_te"],
            l_cal, l_conf,
        )
        comp_rows.append(row)
        sub_all.extend(srows)
        print(
            f"  {name:24s} | AUC={row['roc_auc_kdigo']:.4f} | PR={row['pr_auc_kdigo']:.4f} "
            f"| ECE={row['ece_kdigo']:.4f} | S35={row['roc_auc_stage35']:.4f} "
            f"| Max|CITL|={row['max_race_abs_citl']:.4f} | NHB={row['nh_black_citl']:+.4f} "
            f"| Size={row['gc_mcp_avg_set_size']:.3f} | Neg={row['gc_mcp_pct_conf_neg']:4.1f}%",
            flush=True,
        )

    # Modular LightGBM reference on exact same 80/20 split
    cv_in = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    def lgbm_pipe() -> Pipeline:
        return Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("scl", StandardScaler()),
            ("clf", LGBMClassifier(
                n_estimators=200, max_depth=3, num_leaves=7, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=2.0,
                random_state=SEED, n_jobs=1, verbose=-1,
            )),
        ])

    oof_lk = cross_val_predict(lgbm_pipe(), X_dev_df.iloc[fit_i], yk_dev[fit_i], cv=cv_in, method="predict_proba", n_jobs=1)[:, 1]
    ak, bk = fit_global_platt(clip_logit(oof_lk), yk_dev[fit_i])
    pf_lk = lgbm_pipe().fit(X_dev_df.iloc[fit_i], yk_dev[fit_i])
    p_cal_l = sigmoid(ak * clip_logit(pf_lk.predict_proba(X_dev_df.iloc[cal_i])[:, 1]) + bk)
    p_te_l = sigmoid(ak * clip_logit(pf_lk.predict_proba(X_l_df)[:, 1]) + bk)

    pf_le = lgbm_pipe().fit(X_dev_df.iloc[fit_i], ye_dev[fit_i])
    pe_te_l = pf_le.predict_proba(X_l_df)[:, 1]

    row_l, srows_l = eval_variant(
        "Modular_LGBM_Platt", yk_dev[cal_i], ab_dev[cal_i], p_cal_l,
        yk_l, ye_l, yh_l, ab_l, rc_l_str, p_te_l, pe_te_l, 0.0, 0.0,
    )
    comp_rows.append(row_l)
    sub_all.extend(srows_l)
    print(
        f"  {'Modular_LGBM_Platt':24s} | AUC={row_l['roc_auc_kdigo']:.4f} | PR={row_l['pr_auc_kdigo']:.4f} "
        f"| ECE={row_l['ece_kdigo']:.4f} | S35={row_l['roc_auc_stage35']:.4f} "
        f"| Max|CITL|={row_l['max_race_abs_citl']:.4f} | NHB={row_l['nh_black_citl']:+.4f} "
        f"| Size={row_l['gc_mcp_avg_set_size']:.3f} | Neg={row_l['gc_mcp_pct_conf_neg']:4.1f}%",
        flush=True,
    )

    out_json = {
        "seed": SEED,
        "elapsed_seconds": round(time.time() - t0, 2),
        "inference_features": list(TIER1_COMMON_FEATURES),
        "race_used_at_inference": False,
        "comparison": comp_rows,
        "subgroup_details": sub_all,
    }
    (RESULTS_DIR / "exp16_cal_con_mt.json").write_text(json.dumps(out_json, indent=2, allow_nan=False), encoding="utf-8")
    pd.DataFrame(comp_rows).to_csv(RESULTS_DIR / "exp16_cal_con_mt_comparison.csv", index=False)
    pd.DataFrame(sub_all).to_csv(RESULTS_DIR / "exp16_cal_con_mt_subgroups.csv", index=False)
    print(f"\nSaved all Experiment 16 results cleanly in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
