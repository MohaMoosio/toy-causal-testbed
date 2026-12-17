"""Convergent Cross Mapping (CCM) for time-series causal discovery (Part A2).

Uses time-delay embedding and Sugihara simplex projection (vectorized cKDTree
simplex with Theiler exclusion window for exact multi-surrogate speed, keeping
runtime fast on <= 2000 samples).

Direction convention (CCM):
  To test X -> Y, embed Y's delay manifold M_Y and cross-map to predict X.
  Call X -> Y an edge iff BOTH hold:
    (a) Convergence: skill rho rises with library size
        (rho(L_max) - rho(L_min) > 0.05 and rho(L_max) > 0);
    (b) Surrogate significance: rho(L_max) > 95th percentile across 50
        block-preserving circular-shift surrogates of X (p < 0.05).

Note: CCM is pairwise, so it cannot separate direct causes from indirect chains.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from config import METHOD_CONFIG
from methods import MethodResult


def _delay_embed(x: np.ndarray, E: int, tau: int = 1) -> Tuple[np.ndarray, int]:
    """Build delay embedding matrix of shape (M, E) with offset start = (E - 1) * tau."""
    n = len(x)
    start = (E - 1) * tau
    m = n - start
    if m <= E + 3:
        return np.empty((0, E), dtype=float), start
    emb = np.empty((m, E), dtype=float)
    for k in range(E):
        lag_start = start - k * tau
        emb[:, k] = x[lag_start : lag_start + m]
    return emb, start


def _simplex_neighbors_and_weights(
    lib_emb: np.ndarray,
    query_emb: np.ndarray,
    k: int,
    *,
    query_idx_in_lib: Optional[np.ndarray] = None,
    theiler: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Find k nearest neighbors (respecting Theiler exclusion window) & exponential simplex weights."""
    n_lib = len(lib_emb)
    n_q = len(query_emb)
    tree = cKDTree(lib_emb)

    if query_idx_in_lib is not None and theiler > 0:
        # Query extra neighbors so enough remain outside |j - i| <= theiler
        k_fetch = min(n_lib, k + 2 * theiler + 2)
    elif query_idx_in_lib is not None:
        k_fetch = min(n_lib, k + 1)
    else:
        k_fetch = min(n_lib, k)

    dists, idxs = tree.query(query_emb, k=k_fetch)
    if k_fetch == 1:
        dists = dists[:, None]
        idxs = idxs[:, None]

    if query_idx_in_lib is not None:
        # Mask out self and points within Theiler radius
        excl = np.abs(idxs - query_idx_in_lib[:, None]) <= max(0, theiler)
        sel_dists = np.empty((n_q, k), dtype=float)
        sel_idxs = np.empty((n_q, k), dtype=int)
        for row in range(n_q):
            valid = np.flatnonzero(~excl[row])
            if len(valid) >= k:
                chosen = valid[:k]
            else:
                # Fallback if library is tiny: take farthest-in-time points
                order = np.argsort(-np.abs(idxs[row] - query_idx_in_lib[row]))
                chosen = order[:k]
            sel_dists[row] = dists[row, chosen]
            sel_idxs[row] = idxs[row, chosen]
        dists, idxs = sel_dists, sel_idxs
    else:
        dists = dists[:, :k]
        idxs = idxs[:, :k]

    # Exact Sugihara simplex exponential weights
    d_min = np.maximum(dists[:, 0:1], 1e-12)
    u = np.exp(-dists / d_min)
    u_sum = np.sum(u, axis=1, keepdims=True)
    weights = np.where(u_sum > 1e-15, u / np.maximum(u_sum, 1e-15), 1.0 / k)
    return idxs, weights


def _pearson_cols(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Vectorized Pearson correlation between matching columns of (M, S) arrays."""
    yt = y_true - np.mean(y_true, axis=0, keepdims=True)
    yp = y_pred - np.mean(y_pred, axis=0, keepdims=True)
    num = np.sum(yt * yp, axis=0)
    den = np.sqrt(np.sum(yt * yt, axis=0) * np.sum(yp * yp, axis=0))
    out = np.zeros_like(num, dtype=float)
    mask = den > 1e-12
    out[mask] = num[mask] / den[mask]
    return out


def _select_embedding_dim(
    x: np.ndarray,
    max_E: int = 6,
    tau: int = 1,
    theiler: int = 5,
) -> Tuple[int, float]:
    """Select embedding dimension E in 1..max_E maximizing 1-step simplex prediction skill."""
    best_E = 2
    best_rho = -2.0
    n = len(x)
    # Use at most 600 points for fast E selection
    x_sub = x[: min(n, 600)]
    for E in range(1, max(1, int(max_E)) + 1):
        emb, start = _delay_embed(x_sub, E=E, tau=tau)
        if len(emb) < E + 25:
            continue
        # Predict 1 step ahead: emb[t] -> x_sub[start + t + 1]
        X_e = emb[:-1]
        y_next = x_sub[start + 1 : start + len(emb)]
        q_idx = np.arange(len(X_e))
        idxs, w = _simplex_neighbors_and_weights(X_e, X_e, k=E + 1, query_idx_in_lib=q_idx, theiler=max(theiler, E))
        pred = np.sum(w * y_next[idxs], axis=1)
        rho = float(_pearson_cols(y_next[:, None], pred[:, None])[0])
        if rho > best_rho:
            best_rho = rho
            best_E = E
    return best_E, best_rho


def _make_block_surrogates(
    x: np.ndarray,
    n_surrogates: int,
    rng: np.random.Generator,
    min_shift: int = 25,
) -> np.ndarray:
    """Create autocorrelation-preserving circular-shift surrogates (shape (N, n_surrogates)).

    Circular shifts preserve exact AR(1) / short-memory autocorrelation structure while
    breaking phase alignment with other variables, preventing spurious positives on
    independent autocorrelated series.
    """
    n = len(x)
    lo = min(max(1, min_shift), max(1, n // 5))
    hi = max(lo + 1, n - lo)
    out = np.empty((n, n_surrogates), dtype=float)
    shifts = rng.integers(lo, hi, size=n_surrogates)
    for s_idx, sh in enumerate(shifts):
        out[:, s_idx] = np.roll(x, int(sh))
    return out


def run_ccm(
    df_obs: pd.DataFrame,
    seed: int = 42,
    cfg_override: Optional[Dict[str, Any]] = None,
) -> MethodResult:
    """Run Convergent Cross Mapping across all observed variable pairs."""
    cfg = {**METHOD_CONFIG["CCM"], **(cfg_override or {})}
    variables = list(df_obs.columns)
    n_vars = len(variables)
    t0 = time.perf_counter()

    max_n = max(100, int(cfg.get("max_samples", 2000)))
    X_raw = df_obs.to_numpy(dtype=float)
    truncated_note = ""
    if len(X_raw) > max_n:
        X_raw = X_raw[:max_n]
        truncated_note = f" [first {max_n} samples]"

    n_samples = len(X_raw)
    # Standardize columns for clean Euclidean distances
    mu = np.mean(X_raw, axis=0)
    sd = np.std(X_raw, axis=0)
    sd_safe = np.where(sd > 1e-8, sd, 1.0)
    X = (X_raw - mu) / sd_safe

    tau = max(1, int(cfg.get("tau", 1)))
    max_E = max(1, int(cfg.get("max_E", 6)))
    fixed_E = cfg.get("E")
    n_surr = max(20, int(cfg.get("n_surrogates", 50)))
    conv_delta = float(cfg.get("convergence_delta", 0.05))
    alpha = float(cfg.get("alpha", 0.05))
    n_sub = max(5, int(cfg.get("n_subsamples", 15)))
    rng = np.random.default_rng(int(seed) + 7711)

    # Theiler exclusion radius scales conservatively with data length so AR(1) points don't leak
    theiler_base = min(15, max(6, n_samples // 100))

    # 1. Select embedding dimension E_j for each target manifold M_j
    E_by_var: Dict[str, int] = {}
    for j, vname in enumerate(variables):
        if fixed_E is not None:
            E_by_var[vname] = max(1, int(fixed_E))
        else:
            e_opt, _ = _select_embedding_dim(X[:, j], max_E=max_E, tau=tau, theiler=theiler_base)
            E_by_var[vname] = e_opt

    # 2. Pre-generate 50 autocorrelation-preserving surrogates for each candidate cause X_i
    surrogates_all: List[np.ndarray] = [
        _make_block_surrogates(X[:, i], n_surr, rng, min_shift=max(25, n_samples // 10))
        for i in range(n_vars)
    ]

    adj = np.zeros((n_vars, n_vars), dtype=int)
    undec = np.zeros((n_vars, n_vars), dtype=int)
    weights = np.zeros((n_vars, n_vars), dtype=float)
    pair_details: Dict[str, Dict[str, Any]] = {}

    cand_links = cfg.get("candidate_links")
    allowed_pairs: Optional[set[Tuple[str, str]]] = (
        {(str(s), str(d)) for s, d, _ in cand_links if s != d}
        if cand_links is not None
        else None
    )

    # 3. For each target Y (index j): build M_Y ONCE, compute L_max and L_min simplex weights ONCE,
    #    then cross-map candidate causes X_i + their 50 surrogates in vectorized matrix ops!
    for j in range(n_vars):
        if allowed_pairs is not None and not any(d == variables[j] for _, d in allowed_pairs):
            continue
        Ej = E_by_var[variables[j]]
        emb_Y, start = _delay_embed(X[:, j], E=Ej, tau=tau)
        M = len(emb_Y)
        if M < Ej + 20:
            continue
        k_nn = Ej + 1
        theiler = max(theiler_base, Ej)

        # Largest library (full manifold M_Y, leave-one-out with Theiler window)
        q_idx_full = np.arange(M)
        nbr_full, w_full = _simplex_neighbors_and_weights(
            emb_Y, emb_Y, k=k_nn, query_idx_in_lib=q_idx_full, theiler=theiler
        )

        # Smallest library: contiguous random blocks of length L_min averaged over n_sub draws
        L_min = min(max(k_nn + 12, 20), max(k_nn + 4, M // 8))
        n_q_small = min(M, 300)
        q_eval = rng.choice(M, size=n_q_small, replace=False)
        small_libs: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        max_start = max(1, M - L_min)
        for _ in range(n_sub):
            s0 = int(rng.integers(0, max_start))
            lib_pts = np.arange(s0, s0 + L_min)
            nbr_s, w_s = _simplex_neighbors_and_weights(
                emb_Y[lib_pts], emb_Y[q_eval], k=k_nn, query_idx_in_lib=None, theiler=0
            )
            small_libs.append((lib_pts[nbr_s], w_s, q_eval))

        # Test every candidate cause X_i -> Y_j
        for i in range(n_vars):
            if i == j:
                continue
            if allowed_pairs is not None and (variables[i], variables[j]) not in allowed_pairs:
                continue
            x_aligned = X[start : start + M, i]
            surr_aligned = surrogates_all[i][start : start + M, :]  # (M, n_surr)
            # Stack real series + 50 surrogates -> (M, 1 + n_surr)
            targets_mat = np.column_stack([x_aligned, surr_aligned])

            # Cross-map at L_max for real + all 50 surrogates in ONE vectorized einsum
            gathered = targets_mat[nbr_full]  # (M, k_nn, 1 + n_surr)
            preds_full = np.einsum("mk,mks->ms", w_full, gathered)
            rhos_full = _pearson_cols(targets_mat, preds_full)
            rho_max = float(rhos_full[0])
            surr_rhos = rhos_full[1:]

            # Cross-map at L_min averaged across n_sub sub-libraries
            rho_min_list: List[float] = []
            for lib_nbr_idx, w_s, q_ev in small_libs:
                pred_s = np.sum(w_s * x_aligned[lib_nbr_idx], axis=1)
                rho_min_list.append(float(_pearson_cols(x_aligned[q_ev, None], pred_s[:, None])[0]))
            rho_min = float(np.mean(rho_min_list))

            delta_rho = rho_max - rho_min
            surr_thresh = float(np.percentile(surr_rhos, 100.0 * (1.0 - alpha)))
            p_emp = float((1 + np.sum(surr_rhos >= rho_max)) / (n_surr + 1))

            passed_conv = (rho_max > 0.0) and (delta_rho > conv_delta)
            passed_surr = rho_max > surr_thresh
            is_edge = bool(passed_conv and passed_surr)

            if is_edge:
                adj[i, j] = 1
            weights[i, j] = max(0.0, rho_max)
            pair_details[f"{variables[i]} -> {variables[j]}"] = {
                "rho_min": round(rho_min, 3),
                "rho_max": round(rho_max, 3),
                "delta_rho": round(delta_rho, 3),
                "surr_95": round(surr_thresh, 3),
                "p_val": round(p_emp, 4),
                "E_target": Ej,
                "edge": is_edge,
            }

    np.fill_diagonal(adj, 0)
    dt = time.perf_counter() - t0
    return MethodResult(
        name="CCM",
        variables=variables,
        adj=adj,
        undecided=undec,
        runtime_sec=dt,
        status="done",
        lag_info=None,
        weights=weights,
        notes=(
            f"CCM (N={n_samples}, tau={tau}, E={E_by_var}, {n_surr} surrogates, "
            f"Δρ>{conv_delta}, p<{alpha}). Pairwise method: cannot separate direct from indirect chains.{truncated_note}"
        ),
        extra={
            "E_by_var": E_by_var,
            "pair_details": pair_details,
            "n_used": n_samples,
            "n_surrogates": n_surr,
        },
    )
