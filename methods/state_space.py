"""Step 6: Hidden-state Kalman filter (linear-Gaussian state-space) and Step 6b 2-state HMM."""
from __future__ import annotations

import time
import warnings
from typing import Any, Dict

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

from config import DEFAULT_PARAMS, SimSwitches
from simulate import SimResult, get_effective_dynamics


def run_kalman_tension(sim_res: SimResult) -> Dict[str, Any]:
    """Recover hidden web tension T from observed y, v, w using a Kalman filter.

    Also builds the 3-state DBN state-transition matrix A (over [v, w, T]) and
    measurement matrix C (mapping [v, w, T] -> [v_obs, w_obs, y]) for Panel D.
    """
    t0 = time.perf_counter()
    sw = sim_res.switches
    dyn = get_effective_dynamics(sw)
    df_full = sim_res.data_full

    v = df_full["v"].to_numpy(dtype=float)
    w = df_full["w"].to_numpy(dtype=float)
    y = df_full["y"].to_numpy(dtype=float)
    T_true = df_full["T"].to_numpy(dtype=float)

    N = len(y)
    d = int(sw.delay_d) if sw.F1_transport_delay else 1
    a_T = dyn["a_T"]
    b_T = dyn["b_T"]
    Q = float(sw.sigma) ** 2
    sigma_y = DEFAULT_PARAMS["sigma_y_det"] if sw.F6_near_det_sensor else float(sw.sigma)
    R = sigma_y ** 2

    # 1D Kalman filter for latent state T[t] with known exogenous drive b_T * (w[t-d] - v[t-d])
    T_filt = np.zeros(N, dtype=float)
    P_filt = np.zeros(N, dtype=float)
    T_pred = np.zeros(N, dtype=float)
    innov = np.zeros(N, dtype=float)

    x_est = float(y[0])
    P = max(R, 1e-4)
    T_filt[0] = x_est
    P_filt[0] = P

    for t in range(1, N):
        idx_lag = max(0, t - d)
        diff = w[idx_lag] - v[idx_lag]
        drive = b_T * np.tanh(2.0 * diff) / 2.0 if sw.nonlinear_tension else b_T * diff
        # Predict
        x_prior = a_T * x_est + drive
        P_prior = (a_T ** 2) * P + Q
        T_pred[t] = x_prior
        # Update with y[t] = 1.0 * T[t] + e_y[t]
        S = P_prior + R
        K = P_prior / S
        inn = y[t] - x_prior
        x_est = x_prior + K * inn
        P = (1.0 - K) * P_prior

        T_filt[t] = x_est
        P_filt[t] = P
        innov[t] = inn

    T_std = np.sqrt(np.maximum(P_filt, 0.0))
    err_kalman = T_filt - T_true
    err_raw_y = y - T_true
    rmse_kalman = float(np.sqrt(np.mean(err_kalman ** 2)))
    rmse_raw_y = float(np.sqrt(np.mean(err_raw_y ** 2)))
    cov_2sigma = float(np.mean(np.abs(err_kalman) <= 2.0 * T_std))

    # Data-driven OLS check of (a_T, b_T) from lagged y vs (w - v) (no true T used)
    diff_lag = np.zeros(N, dtype=float)
    diff_lag[d:] = w[:-d] - v[:-d]
    X_reg = np.column_stack([y[:-1], diff_lag[1:]])
    coef_est, _, _, _ = np.linalg.lstsq(X_reg, y[1:], rcond=None)

    # DBN state-transition matrix A over states [v, w, T] and measurement matrix C -> [v, w, y]
    state_labels = ["v", "w", "T (hidden)"]
    obs_labels = ["v (obs)", "w (obs)", "y (sensor)"]
    A_mat = np.array(
        [
            [dyn["a_v"], 0.0, 0.0],
            [0.0, dyn["a_w"], 0.0],
            [-b_T, b_T, a_T],
        ],
        dtype=float,
    )
    C_mat = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )

    return {
        "T_true": T_true,
        "T_hat": T_filt,
        "T_pred": T_pred,
        "T_std": T_std,
        "y": y,
        "innovation": innov,
        "rmse_kalman": rmse_kalman,
        "rmse_raw_y": rmse_raw_y,
        "rmse_reduction_pct": 100.0 * (1.0 - rmse_kalman / max(rmse_raw_y, 1e-12)),
        "coverage_2sigma": cov_2sigma,
        "A_mat": A_mat,
        "C_mat": C_mat,
        "state_labels": state_labels,
        "obs_labels": obs_labels,
        "a_T_true": a_T,
        "b_T_true": b_T,
        "a_T_ols_from_y": float(coef_est[0]),
        "b_T_ols_from_y": float(coef_est[1]),
        "runtime_sec": time.perf_counter() - t0,
    }


def run_hmm_roller_wear(sim_res: SimResult) -> Dict[str, Any]:
    """Step 6b (EXPLORATORY): Fit a 2-state Gaussian HMM on upstream roller v residuals."""
    t0 = time.perf_counter()
    sw = sim_res.switches
    dyn = get_effective_dynamics(sw)
    df = sim_res.data_full

    v_ref = df["v_ref"].to_numpy(dtype=float)
    v = df["v"].to_numpy(dtype=float)
    true_mode = sim_res.meta.get("wear_mode")

    # Healthy-model residual: r[t] = v[t] - (a_v*v[t-1] + b_vref_v*v_ref[t-1])
    # In healthy mode: r_v ~ N(0, sigma^2).
    # In worn mode (gain halved): r_v = -0.5*b_vref_v*v_ref[t-1] + e_v (much larger variance & signed drop).
    r_v = np.zeros_like(v)
    r_v[1:] = v[1:] - (dyn["a_v"] * v[:-1] + dyn["b_vref_v"] * v_ref[:-1])
    v_ref_prev = np.zeros_like(v_ref)
    v_ref_prev[1:] = v_ref[:-1]
    signed_drop = -r_v * np.sign(v_ref_prev)

    # Fit 2-state Gaussian HMM directly on 1D residuals r_v (variance-switching:
    # healthy var ≈ sigma^2, worn var ≈ sigma^2 + (0.5*b_vref_v)^2 * Var(v_ref))
    features = r_v.reshape(-1, 1)
    base_var = max(float(sw.sigma) ** 2, 1e-4)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hmm = GaussianHMM(
            n_components=2,
            covariance_type="full",
            n_iter=200,
            init_params="",
            params="stmc",
            random_state=int(sw.seed),
        )
        hmm.startprob_ = np.array([0.8, 0.2])
        hmm.transmat_ = np.array([[0.99, 0.01], [0.01, 0.99]])
        hmm.means_ = np.array([[0.0], [0.0]])
        hmm.covars_ = np.array([[[base_var]], [[6.0 * base_var]]])
        hmm.fit(features)
        raw_states = hmm.predict(features)

    # Align state labels so state 1 = worn (larger residual variance)
    var_0 = float(np.mean(r_v[raw_states == 0] ** 2)) if np.any(raw_states == 0) else 0.0
    var_1 = float(np.mean(r_v[raw_states == 1] ** 2)) if np.any(raw_states == 1) else 0.0
    if var_0 > var_1:
        decoded = 1 - raw_states
        transmat = hmm.transmat_[np.ix_([1, 0], [1, 0])]
    else:
        decoded = raw_states
        transmat = hmm.transmat_.copy()

    true_trans = np.array(
        [
            [DEFAULT_PARAMS["hmm_p_stay_healthy"], 1.0 - DEFAULT_PARAMS["hmm_p_stay_healthy"]],
            [1.0 - DEFAULT_PARAMS["hmm_p_stay_worn"], DEFAULT_PARAMS["hmm_p_stay_worn"]],
        ],
        dtype=float,
    )

    acc = float("nan")
    bal_acc = float("nan")
    if true_mode is not None:
        tm = np.asarray(true_mode, dtype=int)
        acc = float(np.mean(decoded == tm))
        rec0 = float(np.mean(decoded[tm == 0] == 0)) if np.any(tm == 0) else 1.0
        rec1 = float(np.mean(decoded[tm == 1] == 1)) if np.any(tm == 1) else 1.0
        bal_acc = 0.5 * (rec0 + rec1)

    return {
        "decoded_mode": decoded,
        "true_mode": true_mode,
        "residuals_v": r_v,
        "transmat_learned": transmat,
        "transmat_true": true_trans,
        "state_names": ["Healthy (0)", "Worn (1)"],
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "runtime_sec": time.perf_counter() - t0,
    }
