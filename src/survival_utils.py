"""Pure NumPy/SciPy survival analysis utilities (zero external survival packages).

Implements:
  - L2-penalized Cox Proportional Hazards (Breslow partial log-likelihood, exact gradient)
  - Breslow baseline cumulative hazard H0(t) & horizon survival/risk predictions
  - Harrell's concordance index (handling risk ties cleanly)
  - Kaplan-Meier survival curve estimator
  - Exact K-group Mantel-Haenszel log-rank test
  - IPCW time-dependent Brier score & Uno/IPCW time-dependent ROC-AUC
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2 as chi2_dist


def kaplan_meier(time: np.ndarray, event: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted unique event times and KM survival estimates S(t)."""
    t = np.asarray(time, dtype=float)
    e = np.asarray(event, dtype=int)
    u_times = np.sort(np.unique(t[e == 1]))
    if len(u_times) == 0:
        return np.array([0.0]), np.array([1.0])
    s_vals = np.empty(len(u_times), dtype=float)
    s_cur = 1.0
    for i, tu in enumerate(u_times):
        n_risk = float(np.sum(t >= tu))
        d_ev = float(np.sum((t == tu) & (e == 1)))
        if n_risk > 0:
            s_cur *= (1.0 - d_ev / n_risk)
        s_vals[i] = s_cur
    return u_times, s_vals


def km_eval_step(u_times: np.ndarray, s_vals: np.ndarray, query_times: np.ndarray) -> np.ndarray:
    """Evaluate right-continuous step survival function S(t) at query_times."""
    qt = np.asarray(query_times, dtype=float)
    idx = np.searchsorted(u_times, qt, side="right") - 1
    out = np.ones(len(qt), dtype=float)
    valid = idx >= 0
    out[valid] = s_vals[idx[valid]]
    return out


def logrank_test_multigroup(time: np.ndarray, event: np.ndarray, groups: np.ndarray) -> dict[str, float]:
    """Exact K-group Mantel-Haenszel log-rank test."""
    t = np.asarray(time, dtype=float)
    e = np.asarray(event, dtype=int)
    g = np.asarray(groups)
    levels = np.unique(g)
    k = len(levels)
    if k < 2:
        return {"chi2": 0.0, "df": 0, "p_value": 1.0}

    u_times = np.sort(np.unique(t[e == 1]))
    obs_exp = np.zeros(k, dtype=float)
    cov = np.zeros((k, k), dtype=float)

    for tu in u_times:
        at_risk = t >= tu
        ev_at = (t == tu) & (e == 1)
        n_tot = float(np.sum(at_risk))
        d_tot = float(np.sum(ev_at))
        if n_tot <= 1.0 or d_tot == 0.0:
            continue
        n_g = np.array([float(np.sum(at_risk & (g == lv))) for lv in levels])
        d_g = np.array([float(np.sum(ev_at & (g == lv))) for lv in levels])
        obs_exp += d_g - d_tot * (n_g / n_tot)

        factor = d_tot * (n_tot - d_tot) / (n_tot * n_tot * (n_tot - 1.0))
        cov += factor * (np.diag(n_g) * n_tot - np.outer(n_g, n_g))

    # Drop last redundant row/col (sum to 0)
    oe_r = obs_exp[:-1]
    cov_r = cov[:-1, :-1]
    try:
        chi2_stat = float(oe_r @ np.linalg.pinv(cov_r) @ oe_r)
    except np.linalg.LinAlgError:
        chi2_stat = 0.0
    df = k - 1
    pval = float(chi2_dist.sf(max(0.0, chi2_stat), df=df))
    return {"chi2": round(chi2_stat, 4), "df": int(df), "p_value": float(pval)}


def harrell_c_index(time: np.ndarray, event: np.ndarray, risk_score: np.ndarray) -> float:
    """Exact Harrell's C-index (higher risk_score should correspond to shorter time)."""
    t = np.asarray(time, dtype=float)
    e = np.asarray(event, dtype=int)
    r = np.asarray(risk_score, dtype=float)
    concordant = 0.0
    permissible = 0.0
    n = len(t)
    ev_idx = np.where(e == 1)[0]
    for i in ev_idx:
        # Compare i against all j with t[j] > t[i]
        later = t > t[i]
        if not np.any(later):
            continue
        rj = r[later]
        permissible += len(rj)
        concordant += float(np.sum(r[i] > rj)) + 0.5 * float(np.sum(r[i] == rj))
    if permissible == 0.0:
        return float("nan")
    return float(concordant / permissible)


class PenalizedCoxPH:
    """L2-penalized Cox Proportional Hazards model using Breslow ties."""

    def __init__(self, l2: float = 1.0) -> None:
        self.l2 = float(l2)
        self.coef_: np.ndarray | None = None
        self.base_times_: np.ndarray | None = None
        self.base_cumhaz_: np.ndarray | None = None

    def fit(self, X: np.ndarray, time: np.ndarray, event: np.ndarray) -> "PenalizedCoxPH":
        X_arr = np.asarray(X, dtype=float)
        t = np.asarray(time, dtype=float)
        e = np.asarray(event, dtype=int)
        p = X_arr.shape[1]

        # Precompute unique event times and risk-set indices (sorted descending for fast cumsum)
        order = np.argsort(-t)
        X_s = X_arr[order]
        t_s = t[order]
        e_s = e[order]

        u_times = np.sort(np.unique(t_s[e_s == 1]))
        # Descending unique event times align with forward cumsum on t_s
        u_desc = u_times[::-1]
        d_counts = np.array([int(np.sum((t_s == tu) & (e_s == 1))) for tu in u_desc], dtype=float)
        ev_X_sum = np.array([np.sum(X_s[(t_s == tu) & (e_s == 1)], axis=0) for tu in u_desc], dtype=float)
        # Last index in sorted-descending t_s where t_s >= tu
        risk_end = np.array([int(np.searchsorted(-t_s, -tu, side="right")) - 1 for tu in u_desc], dtype=int)

        def neg_log_lik_and_grad(beta: np.ndarray) -> tuple[float, np.ndarray]:
            eta = np.clip(X_s @ beta, -30.0, 30.0)
            w = np.exp(eta)
            cum_w = np.cumsum(w)
            cum_wX = np.cumsum(X_s * w[:, None], axis=0)

            risk_w = cum_w[risk_end]
            risk_wX = cum_wX[risk_end]

            # Breslow negative partial log-likelihood + L2 penalty
            ll = float(np.sum(ev_X_sum @ beta) - np.sum(d_counts * np.log(np.maximum(risk_w, 1e-12))))
            pen = 0.5 * self.l2 * float(np.dot(beta, beta))
            nll = -ll + pen

            grad_ll = np.sum(ev_X_sum, axis=0) - np.sum((d_counts / np.maximum(risk_w, 1e-12))[:, None] * risk_wX, axis=0)
            grad = -grad_ll + self.l2 * beta
            return nll, grad

        res = minimize(
            neg_log_lik_and_grad,
            x0=np.zeros(p, dtype=float),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 500, "ftol": 1e-10},
        )
        self.coef_ = res.x.copy()

        # Breslow baseline cumulative hazard H0(t) on ascending u_times
        eta = np.clip(X_s @ self.coef_, -30.0, 30.0)
        cum_w = np.cumsum(np.exp(eta))
        h0_desc = d_counts / np.maximum(cum_w[risk_end], 1e-12)
        self.base_times_ = u_times
        self.base_cumhaz_ = np.cumsum(h0_desc[::-1])
        return self

    def predict_linear_predictor(self, X: np.ndarray) -> np.ndarray:
        assert self.coef_ is not None
        return np.clip(np.asarray(X, dtype=float) @ self.coef_, -30.0, 30.0)

    def predict_event_prob(self, X: np.ndarray, horizon: float) -> np.ndarray:
        """Predict cumulative event probability P(T <= horizon | X)."""
        assert self.base_times_ is not None and self.base_cumhaz_ is not None
        eta = self.predict_linear_predictor(X)
        idx = int(np.searchsorted(self.base_times_, horizon, side="right")) - 1
        h0_t = float(self.base_cumhaz_[idx]) if idx >= 0 else 0.0
        surv = np.exp(-h0_t * np.exp(eta))
        return np.clip(1.0 - surv, 0.0, 1.0)


def ipcw_brier_and_auc(
    time_tr: np.ndarray,
    event_tr: np.ndarray,
    time_te: np.ndarray,
    event_te: np.ndarray,
    pred_risk: np.ndarray,
    horizon: float,
    g_min: float = 0.05,
) -> dict[str, float]:
    """IPCW time-dependent Brier score & Uno/IPCW ROC-AUC at horizon.

    Censoring distribution G(t) is estimated strictly on (time_tr, 1 - event_tr).
    """
    t_tr = np.asarray(time_tr, dtype=float)
    c_tr = 1 - np.asarray(event_tr, dtype=int)
    u_g, g_vals = kaplan_meier(t_tr, c_tr)

    t_te = np.asarray(time_te, dtype=float)
    e_te = np.asarray(event_te, dtype=int)
    p = np.asarray(pred_risk, dtype=float)

    cases = (t_te <= horizon) & (e_te == 1)
    controls = t_te > horizon

    # Evaluate G(T_i-) for cases (shift slightly left) and G(horizon) for controls
    g_cases = np.clip(km_eval_step(u_g, g_vals, np.maximum(0.0, t_te - 1e-6)), g_min, 1.0)
    g_h = float(np.clip(km_eval_step(u_g, g_vals, np.array([horizon]))[0], g_min, 1.0))

    # IPCW Brier Score
    weights = np.zeros(len(t_te), dtype=float)
    y_h = np.zeros(len(t_te), dtype=float)
    weights[cases] = 1.0 / g_cases[cases]
    y_h[cases] = 1.0
    weights[controls] = 1.0 / g_h
    y_h[controls] = 0.0
    brier = float(np.mean(weights * (y_h - p) ** 2))

    # IPCW Time-Dependent ROC-AUC
    case_idx = np.where(cases)[0]
    ctrl_idx = np.where(controls)[0]
    if len(case_idx) == 0 or len(ctrl_idx) == 0:
        auc = float("nan")
    else:
        num = 0.0
        den = 0.0
        for ci in case_idx:
            wi = 1.0 / g_cases[ci]
            pc = p[ctrl_idx]
            conc = np.sum(p[ci] > pc) + 0.5 * np.sum(p[ci] == pc)
            num += wi * float(conc)
            den += wi * float(len(ctrl_idx))
        auc = float(num / den) if den > 0 else float("nan")

    return {"ipcw_brier": brier, "ipcw_auc": auc, "n_cases": int(cases.sum()), "n_controls": int(controls.sum())}
