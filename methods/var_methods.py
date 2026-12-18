"""VAR-based time-series causal discovery: Multivariate Granger and VAR-LiNGAM.

Uses statsmodels VAR and lingam.VARLiNGAM directly (no OLS or jitter workarounds,
since closed-loop actuator noise e_u with sigma_u = 0.02 guarantees full-rank Sigma_u).
"""
from __future__ import annotations

import time
import warnings
from typing import Any, Dict, List, Optional, Tuple

import lingam
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.api import VAR

from config import METHOD_CONFIG
from methods import MethodResult


def run_granger_var(
    df_obs: pd.DataFrame,
    cfg_override: Optional[Dict[str, Any]] = None,
) -> MethodResult:
    """Multivariate VAR Granger causality with BIC lag order and BH-FDR correction."""
    cfg = {**METHOD_CONFIG["Granger"], **(cfg_override or {})}
    maxlags = max(1, int(cfg["maxlags"]))
    alpha = float(cfg["alpha"])
    variables = list(df_obs.columns)
    n = len(variables)
    t0 = time.perf_counter()

    # Optional Cascade regressor restriction: fit per-target OLS using only self-lags + candidate lags
    cand_links = cfg.get("candidate_links")
    if cand_links is not None:
        from scipy import stats as _stats

        var_idx = {v: i for i, v in enumerate(variables)}
        X = df_obs.to_numpy(dtype=float)
        T = X.shape[0]
        p = int(cfg["fixed_lag"]) if cfg.get("fixed_lag") is not None else maxlags
        p = max(1, min(p, max(1, T - 20)))
        adj = np.zeros((n, n), dtype=int)
        undec = np.zeros((n, n), dtype=int)
        weights = np.zeros((n, n), dtype=float)
        lag_info: Dict[Tuple[str, str], List[int]] = {}

        # Group allowed lagged causes per target j
        cands_by_tgt: Dict[int, Dict[int, List[int]]] = {j: {} for j in range(n)}
        for src, dst, lg in cand_links:
            lg_i = int(lg)
            if src == dst or src not in var_idx or dst not in var_idx or lg_i < 1 or lg_i > p:
                continue
            cands_by_tgt[var_idx[dst]].setdefault(var_idx[src], []).append(lg_i)
        for j in cands_by_tgt:
            for si in cands_by_tgt[j]:
                cands_by_tgt[j][si] = sorted(set(cands_by_tgt[j][si]))

        pairs_r: List[Tuple[int, int]] = []
        pvals_r: List[float] = []
        n_eff = T - p
        if n_eff > 15:
            for j in range(n):
                if not cands_by_tgt[j]:
                    continue
                y_t = X[p:, j]
                cols = [np.ones(n_eff, dtype=float)]
                col_owner: List[int] = [-1]
                # Keep all self-lags 1..p
                for lg in range(1, p + 1):
                    cols.append(X[p - lg : T - lg, j])
                    col_owner.append(j)
                for si, lgs in cands_by_tgt[j].items():
                    for lg in lgs:
                        cols.append(X[p - lg : T - lg, si])
                        col_owner.append(si)
                Z_full = np.column_stack(cols)
                k_full = Z_full.shape[1]
                df2 = n_eff - k_full
                if df2 <= 2:
                    continue
                beta_u, _, _, _ = np.linalg.lstsq(Z_full, y_t, rcond=None)
                rss_u = float(np.sum((y_t - Z_full @ beta_u) ** 2))
                for si, lgs in cands_by_tgt[j].items():
                    keep_cols = [c_i for c_i, own in enumerate(col_owner) if own != si]
                    Z_red = Z_full[:, keep_cols]
                    beta_r, _, _, _ = np.linalg.lstsq(Z_red, y_t, rcond=None)
                    rss_r = float(np.sum((y_t - Z_red @ beta_r) ** 2))
                    q = len(lgs)
                    if rss_u <= 1e-15:
                        pv = 0.0 if rss_r > 1e-12 else 1.0
                    else:
                        f_val = max(0.0, (rss_r - rss_u) / q) / (rss_u / df2)
                        pv = float(_stats.f.sf(f_val, q, df2))
                    pairs_r.append((si, j))
                    pvals_r.append(pv if np.isfinite(pv) else 1.0)
                    si_coefs = [abs(beta_u[c_i]) for c_i, own in enumerate(col_owner) if own == si]
                    weights[si, j] = max(si_coefs) if si_coefs else 0.0
                    lag_info[(variables[si], variables[j])] = list(lgs)

        if pairs_r:
            reject_r, _, _, _ = multipletests(pvals_r, alpha=alpha, method=cfg["correction"])
            kept_pairs = set()
            for (si, j), rej in zip(pairs_r, reject_r):
                if rej:
                    adj[si, j] = 1
                    kept_pairs.add((variables[si], variables[j]))
            lag_info = {k: v for k, v in lag_info.items() if k in kept_pairs}
        else:
            lag_info = {}
        np.fill_diagonal(adj, 0)
        return MethodResult(
            name="Granger",
            variables=variables,
            adj=adj,
            undecided=undec,
            runtime_sec=time.perf_counter() - t0,
            status="done",
            lag_info=lag_info,
            weights=weights,
            notes=(
                f"Restricted Granger OLS (lag≤{p}, {len(pairs_r)} candidate pairs tested, "
                f"alpha={alpha}, {cfg['correction']})."
            ),
            extra={
                "lag_order": p,
                "restricted_candidates": True,
                "tested_pairs": [(variables[si], variables[j]) for si, j in pairs_r],
            },
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = VAR(df_obs)
        if cfg.get("fixed_lag") is not None:
            lag_order = max(1, int(cfg["fixed_lag"]))
            lag_lbl = f"fixed lag {lag_order}"
        elif not cfg.get("ic"):
            lag_order = maxlags
            lag_lbl = f"fixed lag {lag_order}"
        else:
            order_res = model.select_order(maxlags=maxlags)
            lag_order = int(order_res.selected_orders.get(cfg["ic"], 1))
            lag_order = max(1, min(lag_order, maxlags))
            lag_lbl = f"chosen by {str(cfg['ic']).upper()}"
        fitted = model.fit(lag_order)

    pairs: List[Tuple[int, int]] = []
    pvals_list: List[float] = []
    fstat_mat = np.zeros((n, n), dtype=float)
    raw_pval_mat = np.ones((n, n), dtype=float)

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            test_res = fitted.test_causality(
                caused=variables[j],
                causing=[variables[i]],
                kind="f",
            )
            pv = float(test_res.pvalue)
            fs = float(test_res.test_statistic)
            pairs.append((i, j))
            pvals_list.append(pv if np.isfinite(pv) else 1.0)
            fstat_mat[i, j] = fs if np.isfinite(fs) else 0.0
            raw_pval_mat[i, j] = pv if np.isfinite(pv) else 1.0

    reject, qvals, _, _ = multipletests(
        pvals_list, alpha=alpha, method=cfg["correction"]
    )

    adj = np.zeros((n, n), dtype=int)
    undec = np.zeros((n, n), dtype=int)
    qval_mat = np.ones((n, n), dtype=float)
    for (i, j), rej, qv in zip(pairs, reject, qvals):
        qval_mat[i, j] = float(qv)
        if rej:
            adj[i, j] = 1

    # fitted.coefs shape: (p, effect, cause) -> transpose to (p, cause, effect)
    coefs_ce = np.transpose(np.asarray(fitted.coefs, dtype=float), (0, 2, 1))
    weights_max = np.max(np.abs(coefs_ce), axis=0)
    lag1_weights = coefs_ce[0].copy()

    lag_info: Dict[Tuple[str, str], List[int]] = {}
    for i in range(n):
        for j in range(n):
            if adj[i, j] == 1:
                sig_lags = [
                    k + 1
                    for k in range(lag_order)
                    if abs(coefs_ce[k, i, j]) > 0.02
                ]
                lag_info[(variables[i], variables[j])] = sig_lags or [1]

    dt = time.perf_counter() - t0
    return MethodResult(
        name="Granger",
        variables=variables,
        adj=adj,
        undecided=undec,
        runtime_sec=dt,
        status="done",
        lag_info=lag_info,
        weights=lag1_weights,
        notes=(
            f"Multivariate VAR({lag_order}) ({lag_lbl}), "
            f"Wald F-test alpha={cfg['alpha']} ({cfg['correction']})."
        ),
        extra={
            "lag_order": lag_order,
            "var_coefs_cause_effect": coefs_ce,
            "weights_max_abs": weights_max,
            "fstats": fstat_mat,
            "pvals": raw_pval_mat,
            "qvals": qval_mat,
        },
    )


def run_var_lingam(
    df_obs: pd.DataFrame,
    seed: int = 42,
    cfg_override: Optional[Dict[str, Any]] = None,
) -> MethodResult:
    """VAR-LiNGAM (lagged VAR + instantaneous DirectLiNGAM on residuals)."""
    cfg = {**METHOD_CONFIG["VAR-LiNGAM"], **(cfg_override or {})}
    lags = max(1, int(cfg["lags"]))
    variables = list(df_obs.columns)
    n = len(variables)
    X = df_obs.to_numpy(dtype=float)
    t0 = time.perf_counter()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = lingam.VARLiNGAM(lags=lags, prune=False, random_state=seed)
        model.fit(X)

    mats_ce = [np.asarray(B, dtype=float).T for B in model.adjacency_matrices_]
    thresh = float(cfg["threshold"])

    adj = np.zeros((n, n), dtype=int)
    undec = np.zeros((n, n), dtype=int)
    lag_info: Dict[Tuple[str, str], List[int]] = {}
    weights = np.zeros((n, n), dtype=float)

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            lags_found = []
            best_w = 0.0
            for k, M in enumerate(mats_ce):
                w = float(M[i, j])
                if abs(w) > abs(best_w):
                    best_w = w
                if abs(w) > thresh:
                    lags_found.append(k)
            weights[i, j] = best_w
            if lags_found:
                adj[i, j] = 1
                lag_info[(variables[i], variables[j])] = lags_found

    dt = time.perf_counter() - t0
    return MethodResult(
        name="VAR-LiNGAM",
        variables=variables,
        adj=adj,
        undecided=undec,
        runtime_sec=dt,
        status="done",
        lag_info=lag_info,
        weights=weights,
        notes=f"VAR-LiNGAM (lags={cfg['lags']}, threshold={thresh}).",
        extra={"adjacency_matrices_ce": mats_ce},
    )
