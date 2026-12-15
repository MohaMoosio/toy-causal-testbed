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
