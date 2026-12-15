"""DYNOTEARS (Pamfil et al., 2020) implemented directly in NumPy + SciPy (Part A6).

Minimizes the linear SVAR objective with L1 sparsity and smooth acyclicity on
contemporaneous weights W:
    min_{W, A}  1/(2T) || X_0 - X_0 W - Y_lag A ||_F^2
              + lambda_w ||W||_1 + lambda_a ||A||_1
    subject to  h(W) = tr(expm(W o W)) - d = 0,  diag(W) = 0

Solved via augmented Lagrangian with L-BFGS-B using positive/negative splits
W = W+ - W-, A = A+ - A- (non-negative box bounds for smooth L1 optimization).
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.linalg import expm
from scipy.optimize import minimize

from config import METHOD_CONFIG
from methods import MethodResult


def _build_svar_matrices(X: np.ndarray, p: int) -> Tuple[np.ndarray, np.ndarray]:
    """Build contemporaneous X_0 (T_eff x d) and stacked lagged Y_lag (T_eff x (p*d))."""
    T, d = X.shape
    X0 = X[p:, :]
    lags = [X[p - k : T - k, :] for k in range(1, p + 1)]
    Y_lag = np.hstack(lags)
    return X0, Y_lag


def run_dynotears(
    df_obs: pd.DataFrame,
    cfg_override: Optional[Dict[str, Any]] = None,
) -> MethodResult:
    """Run NumPy/SciPy DYNOTEARS on standardised time-series observations."""
    cfg = {**METHOD_CONFIG["DYNOTEARS"], **(cfg_override or {})}
    variables = list(df_obs.columns)
    d = len(variables)
    t0 = time.perf_counter()

    p = max(1, int(cfg.get("tau_max", 2)))
    lambda_w = float(cfg.get("lambda_w", 0.05))
    lambda_a = float(cfg.get("lambda_a", 0.05))
    w_thresh = float(cfg.get("threshold", 0.10))
    max_iter = int(cfg.get("max_iter", 100))
    h_tol = float(cfg.get("h_tol", 1e-8))
    rho_max = 1e16

    X_raw = df_obs.to_numpy(dtype=float)
    sd = np.std(X_raw, axis=0)
    sd_safe = np.where(sd > 1e-8, sd, 1.0)
    X = (X_raw - np.mean(X_raw, axis=0)) / sd_safe

    X0, Y_lag = _build_svar_matrices(X, p)
    n_eff = len(X0)
    pd_dim = p * d

    # Precompute sufficient statistics (Gram matrices) for O(d^3) objective & gradient!
    # Reduces every L-BFGS-B iteration from O(T * d^2) to O(d^3) -> >100x faster!
    inv_n = 1.0 / max(1, n_eff)
    S_xx = inv_n * (X0.T @ X0)          # (d, d)
    S_yx = inv_n * (Y_lag.T @ X0)       # (p*d, d)
    S_yy = inv_n * (Y_lag.T @ Y_lag)    # (p*d, p*d)
    tr_Sxx = float(np.trace(S_xx))

    n_w = d * d
    n_a = pd_dim * d
    n_total = 2 * n_w + 2 * n_a

    # Bounds: non-negative everywhere, and 0 on diagonal of W+ and W-
    bounds = [(0.0, None)] * n_total
    for i in range(d):
        diag_pos = i * d + i
        bounds[diag_pos] = (0.0, 0.0)
        bounds[n_w + diag_pos] = (0.0, 0.0)

    def _unpack(theta: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        wp = theta[:n_w].reshape(d, d)
        wm = theta[n_w : 2 * n_w].reshape(d, d)
        ap = theta[2 * n_w : 2 * n_w + n_a].reshape(pd_dim, d)
        am = theta[2 * n_w + n_a :].reshape(pd_dim, d)
        return wp, wm, ap, am

    def _h_and_grad(W: np.ndarray) -> Tuple[float, np.ndarray]:
        M = W * W
        E = expm(M)
        h = float(np.trace(E) - d)
        g_h = 2.0 * W * E.T
        return h, g_h

    rho = 1.0
    alpha_al = 0.0
    h_prev = np.inf
    theta = np.zeros(n_total, dtype=float)

    for _ in range(max_iter):
        def _obj_and_grad(th: np.ndarray) -> Tuple[float, np.ndarray]:
            wp, wm, ap, am = _unpack(th)
            W = wp - wm
            A = ap - am
            # Residual loss = 0.5 / n * ||X0 - X0 W - Y A||_F^2
            # = 0.5 * tr((I - W)^T S_xx (I - W) - 2 (I - W)^T S_yx^T A + A^T S_yy A)
            I_W = np.eye(d) - W
            G_W_term = S_xx @ I_W - S_yx.T @ A  # (d, d)
            loss = 0.5 * (
                float(np.sum(I_W * G_W_term))
                + float(np.sum(A * (S_yy @ A - S_yx @ I_W)))
            )
            # Exact gradients: d(loss)/dW = -S_xx (I - W) + S_yx^T A = -G_W_term
            grad_W = -G_W_term
            grad_A = S_yy @ A - S_yx @ I_W

            h, g_h = _h_and_grad(W)
            aug = 0.5 * rho * h * h + alpha_al * h
            grad_W_aug = grad_W + (rho * h + alpha_al) * g_h

            l1 = lambda_w * float(np.sum(wp + wm)) + lambda_a * float(np.sum(ap + am))
            val = loss + aug + l1

            g_wp = grad_W_aug + lambda_w
            g_wm = -grad_W_aug + lambda_w
            g_ap = grad_A + lambda_a
            g_am = -grad_A + lambda_a
            grad = np.concatenate([g_wp.ravel(), g_wm.ravel(), g_ap.ravel(), g_am.ravel()])
            return float(val), grad

        while rho < rho_max:
            sol = minimize(
                _obj_and_grad,
                theta,
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options={"maxiter": 300, "ftol": 1e-10},
            )
            theta_new = sol.x
            wp_n, wm_n, _, _ = _unpack(theta_new)
            W_new = wp_n - wm_n
            h_new, _ = _h_and_grad(W_new)
            if h_new > 0.25 * h_prev:
                rho *= 10.0
            else:
                theta = theta_new
                break
        else:
            break

        h_prev = h_new
        alpha_al += rho * h_new
        if h_new <= h_tol or rho >= rho_max:
            break

    wp, wm, ap, am = _unpack(theta)
    W_est = wp - wm
    np.fill_diagonal(W_est, 0.0)
    A_est = ap - am  # shape (p*d, d)

    adj = np.zeros((d, d), dtype=int)
    undec = np.zeros((d, d), dtype=int)
    weights = np.abs(W_est).copy()
    lag_info: Dict[Tuple[str, str], List[int]] = {}

    for i in range(d):
        for j in range(d):
            if i == j:
                continue
            lags_found: List[int] = []
            if abs(W_est[i, j]) >= w_thresh:
                lags_found.append(0)
            for k in range(1, p + 1):
                c_val = float(A_est[(k - 1) * d + i, j])
                weights[i, j] = max(weights[i, j], abs(c_val))
                if abs(c_val) >= w_thresh:
                    lags_found.append(k)
            if lags_found:
                adj[i, j] = 1
                lag_info[(variables[i], variables[j])] = lags_found

    np.fill_diagonal(adj, 0)
    np.fill_diagonal(weights, 0.0)
    h_final, _ = _h_and_grad(W_est)
    dt = time.perf_counter() - t0
    return MethodResult(
        name="DYNOTEARS",
        variables=variables,
        adj=adj,
        undecided=undec,
        runtime_sec=dt,
        status="done",
        lag_info=lag_info,
        weights=weights,
        notes=(
            f"DYNOTEARS (NumPy/SciPy L-BFGS-B, p={p}, λ_w={lambda_w}, λ_a={lambda_a}, "
            f"threshold={w_thresh}, h(W)={h_final:.2e})."
        ),
        extra={"W": W_est, "A": A_est, "h_final": float(h_final), "tau_max": p},
    )
