"""Pure NumPy/SciPy survival analysis utilities (zero external survival packages).

Implements:
  - L2-penalized Cox Proportional Hazards (Breslow partial log-likelihood, exact gradient,
    optional survey sample weights normalized to mean 1)
  - Fine-Gray subdistribution hazard model (IPCW competing-risk weighting via KM censoring G(t))
  - Breslow baseline cumulative hazard H0(t) & horizon survival/risk predictions
  - Harrell's concordance index & age-stratified Harrell's C-index
  - Kaplan-Meier survival curve estimator (optional survey sample weights)
  - Exact K-group Mantel-Haenszel log-rank test
  - IPCW time-dependent Brier score & Uno/IPCW time-dependent ROC-AUC
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2 as chi2_dist


def kaplan_meier(
    time: np.ndarray,
    event: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted unique event times and (optionally weighted) KM survival estimates S(t)."""
    t = np.asarray(time, dtype=float)
    e = np.asarray(event, dtype=int)
    sw = np.ones(len(t), dtype=float) if sample_weight is None else np.asarray(sample_weight, dtype=float)
    u_times = np.sort(np.unique(t[e == 1]))
    if len(u_times) == 0:
        return np.array([0.0]), np.array([1.0])
    s_vals = np.empty(len(u_times), dtype=float)
    s_cur = 1.0
    for i, tu in enumerate(u_times):
        n_risk = float(np.sum(sw[t >= tu]))
        d_ev = float(np.sum(sw[(t == tu) & (e == 1)]))
        if n_risk > 0.0:
            s_cur *= max(0.0, 1.0 - d_ev / n_risk)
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
    """Exact Harrell's C-index (higher risk_score should correspond to shorter time).

    Uses an exact rank-histogram sweep when unique event times <= 250 (e.g., NHANES
    integer-month follow-up), matching the naive pairwise definition to floating-point precision.
    """
    t = np.asarray(time, dtype=float)
    e = np.asarray(event, dtype=int)
    r = np.asarray(risk_score, dtype=float)
    ev_idx = np.where(e == 1)[0]
    if len(ev_idx) == 0:
        return float("nan")

    u_times = np.unique(t[ev_idx])
    if len(u_times) <= 250:
        uniq_r, inv = np.unique(r, return_inverse=True)
        k_ranks = len(uniq_r)
        order = np.argsort(-t)
        t_s = t[order]
        e_s = e[order]
        inv_s = inv[order]

        hist = np.zeros(k_ranks, dtype=np.int64)
        tot_later = 0
        ptr = 0
        concordant = 0.0
        permissible = 0.0

        # Precompute slice boundaries for descending t_s
        neg_t_s = -t_s
        for tu in u_times[::-1]:
            new_ptr = int(np.searchsorted(neg_t_s, -tu, side="left"))
            if new_ptr > ptr:
                hist += np.bincount(inv_s[ptr:new_ptr], minlength=k_ranks)
                tot_later += new_ptr - ptr
                ptr = new_ptr
            if tot_later == 0:
                continue
            ev_end = int(np.searchsorted(neg_t_s, -tu, side="right"))
            ev_mask = e_s[ptr:ev_end] == 1
            if np.any(ev_mask):
                ev_ranks = inv_s[ptr:ev_end][ev_mask]
                cum_lt = np.cumsum(hist) - hist
                permissible += float(len(ev_ranks)) * float(tot_later)
                concordant += float(np.sum(cum_lt[ev_ranks])) + 0.5 * float(np.sum(hist[ev_ranks]))
        if permissible == 0.0:
            return float("nan")
        return float(concordant / permissible)

    concordant = 0.0
    permissible = 0.0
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


def age_stratified_harrell_c_index(
    time: np.ndarray,
    event: np.ndarray,
    risk_score: np.ndarray,
    strata: np.ndarray,
) -> float:
    """Harrell's C-index pooling concordant and permissible pairs strictly within strata."""
    t = np.asarray(time, dtype=float)
    e = np.asarray(event, dtype=int)
    r = np.asarray(risk_score, dtype=float)
    s = np.asarray(strata)
    total_conc = 0.0
    total_perm = 0.0
    for sv in np.unique(s):
        mk = s == sv
        ts, es, rs = t[mk], e[mk], r[mk]
        ev_idx = np.where(es == 1)[0]
        for i in ev_idx:
            later = ts > ts[i]
            if not np.any(later):
                continue
            rj = rs[later]
            total_perm += float(len(rj))
            total_conc += float(np.sum(rs[i] > rj)) + 0.5 * float(np.sum(rs[i] == rj))
    if total_perm == 0.0:
        return float("nan")
    return float(total_conc / total_perm)


class PenalizedCoxPH:
    """L2-penalized Cox Proportional Hazards model using Breslow ties and optional survey weights."""

    def __init__(self, l2: float = 1.0) -> None:
        self.l2 = float(l2)
        self.coef_: np.ndarray | None = None
        self.base_times_: np.ndarray | None = None
        self.base_cumhaz_: np.ndarray | None = None

    def fit(
        self,
        X: np.ndarray,
        time: np.ndarray,
        event: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "PenalizedCoxPH":
        X_arr = np.asarray(X, dtype=float)
        t = np.asarray(time, dtype=float)
        e = np.asarray(event, dtype=int)
        n, p = X_arr.shape
        if sample_weight is None:
            sw = np.ones(n, dtype=float)
        else:
            sw_raw = np.asarray(sample_weight, dtype=float)
            sw_sum = float(np.sum(sw_raw))
            sw = sw_raw * (n / sw_sum) if sw_sum > 0.0 else np.ones(n, dtype=float)

        # Precompute unique event times and risk-set indices (sorted descending for fast cumsum)
        order = np.argsort(-t)
        X_s = X_arr[order]
        t_s = t[order]
        e_s = e[order]
        sw_s = sw[order]

        u_times = np.sort(np.unique(t_s[e_s == 1]))
        if len(u_times) == 0:
            self.coef_ = np.zeros(p, dtype=float)
            self.base_times_ = np.array([0.0], dtype=float)
            self.base_cumhaz_ = np.array([0.0], dtype=float)
            return self

        # Descending unique event times align with forward cumsum on t_s
        u_desc = u_times[::-1]
        d_w = np.empty(len(u_desc), dtype=float)
        ev_wX_sum = np.empty((len(u_desc), p), dtype=float)
        for idx_u, tu in enumerate(u_desc):
            mk = (t_s == tu) & (e_s == 1)
            sw_ev = sw_s[mk]
            d_w[idx_u] = float(np.sum(sw_ev))
            ev_wX_sum[idx_u] = np.sum(X_s[mk] * sw_ev[:, None], axis=0)
        ev_wX_total = np.sum(ev_wX_sum, axis=0)

        # Last index in sorted-descending t_s where t_s >= tu
        risk_end = np.searchsorted(-t_s, -u_desc, side="right") - 1

        def neg_log_lik_and_grad(beta: np.ndarray) -> tuple[float, np.ndarray]:
            eta = np.clip(X_s @ beta, -30.0, 30.0)
            w_risk = sw_s * np.exp(eta)
            cum_w = np.cumsum(w_risk)
            cum_wX = np.cumsum(X_s * w_risk[:, None], axis=0)

            risk_w = np.maximum(cum_w[risk_end], 1e-12)
            risk_wX = cum_wX[risk_end]

            # Weighted Breslow negative partial log-likelihood + L2 penalty
            ll = float(ev_wX_total @ beta - np.sum(d_w * np.log(risk_w)))
            pen = 0.5 * self.l2 * float(np.dot(beta, beta))
            nll = -ll + pen

            grad_ll = ev_wX_total - np.sum((d_w / risk_w)[:, None] * risk_wX, axis=0)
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

        # Weighted Breslow baseline cumulative hazard H0(t) on ascending u_times
        eta = np.clip(X_s @ self.coef_, -30.0, 30.0)
        cum_w = np.cumsum(sw_s * np.exp(eta))
        h0_desc = d_w / np.maximum(cum_w[risk_end], 1e-12)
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


class FineGraySubdistCox:
    """L2-penalized Fine-Gray subdistribution hazard model using IPCW competing-risk weighting.

    status coding:
      0 = right-censored
      1 = primary event of interest
      2 = competing event
    """

    def __init__(self, l2: float = 1e-4, g_min: float = 0.05) -> None:
        self.l2 = float(l2)
        self.g_min = float(g_min)
        self.coef_: np.ndarray | None = None

    def fit(
        self,
        X: np.ndarray,
        time: np.ndarray,
        status: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "FineGraySubdistCox":
        X_arr = np.asarray(X, dtype=float)
        t = np.asarray(time, dtype=float)
        st = np.asarray(status, dtype=int)
        n, p = X_arr.shape
        if sample_weight is None:
            sw = np.ones(n, dtype=float)
        else:
            sw_raw = np.asarray(sample_weight, dtype=float)
            sw_sum = float(np.sum(sw_raw))
            sw = sw_raw * (n / sw_sum) if sw_sum > 0.0 else np.ones(n, dtype=float)

        # Estimate censoring survival distribution G(t) using (weighted) KM
        u_g, g_vals = kaplan_meier(t, (st == 0).astype(int), sample_weight=sw)

        # Sort all rows descending by time for active risk-set (T_j >= t_u) cumsum
        order = np.argsort(-t)
        X_s = X_arr[order]
        t_s = t[order]
        st_s = st[order]
        sw_s = sw[order]

        u_times = np.sort(np.unique(t_s[st_s == 1]))
        if len(u_times) == 0:
            self.coef_ = np.zeros(p, dtype=float)
            return self
        u_desc = u_times[::-1]
        n_u = len(u_desc)

        d_w = np.empty(n_u, dtype=float)
        ev_wX_sum = np.empty((n_u, p), dtype=float)
        for idx_u, tu in enumerate(u_desc):
            mk = (t_s == tu) & (st_s == 1)
            sw_ev = sw_s[mk]
            d_w[idx_u] = float(np.sum(sw_ev))
            ev_wX_sum[idx_u] = np.sum(X_s[mk] * sw_ev[:, None], axis=0)
        ev_wX_total = np.sum(ev_wX_sum, axis=0)

        risk_end = np.searchsorted(-t_s, -u_desc, side="right") - 1

        # Competing-event subjects remain in the subdistribution risk set for tu > t_comp
        # ONLY (strictly < avoids double-counting t_comp >= tu already in active cumsum).
        comp_mask = st_s == 2
        has_comp = bool(np.any(comp_mask))
        if has_comp:
            t_comp = t_s[comp_mask]
            X_comp = X_s[comp_mask]
            sw_comp = sw_s[comp_mask]
            g_tu = np.clip(km_eval_step(u_g, g_vals, np.maximum(0.0, u_desc - 1e-6)), self.g_min, 1.0)
            g_tc = np.clip(km_eval_step(u_g, g_vals, np.maximum(0.0, t_comp - 1e-6)), self.g_min, 1.0)
            # Matrix shape (n_u, n_comp)
            in_ipcw = t_comp[None, :] < u_desc[:, None]
            ratio = np.minimum(1.0, g_tu[:, None] / g_tc[None, :])
            comp_w_mat = np.where(in_ipcw, sw_comp[None, :] * ratio, 0.0)
        else:
            X_comp = np.empty((0, p), dtype=float)
            comp_w_mat = np.empty((n_u, 0), dtype=float)

        def neg_log_lik_and_grad(beta: np.ndarray) -> tuple[float, np.ndarray]:
            eta_s = np.clip(X_s @ beta, -30.0, 30.0)
            exp_s = np.exp(eta_s)
            w_act = sw_s * exp_s
            cum_w = np.cumsum(w_act)
            cum_wX = np.cumsum(X_s * w_act[:, None], axis=0)

            risk_w_act = cum_w[risk_end]
            risk_wX_act = cum_wX[risk_end]
            if has_comp:
                exp_comp = exp_s[comp_mask]
                cw_exp = comp_w_mat * exp_comp[None, :]
                risk_w_comp = np.sum(cw_exp, axis=1)
                risk_wX_comp = cw_exp @ X_comp
                risk_w = np.maximum(risk_w_act + risk_w_comp, 1e-12)
                risk_wX = risk_wX_act + risk_wX_comp
            else:
                risk_w = np.maximum(risk_w_act, 1e-12)
                risk_wX = risk_wX_act

            ll = float(ev_wX_total @ beta - np.sum(d_w * np.log(risk_w)))
            pen = 0.5 * self.l2 * float(np.dot(beta, beta))
            nll = -ll + pen

            grad_ll = ev_wX_total - np.sum((d_w / risk_w)[:, None] * risk_wX, axis=0)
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
        return self

    def predict_linear_predictor(self, X: np.ndarray) -> np.ndarray:
        assert self.coef_ is not None
        return np.clip(np.asarray(X, dtype=float) @ self.coef_, -30.0, 30.0)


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
