"""Discrete-time SINDy (Sparse Identification of Nonlinear Dynamics) via PySINDy (Part A4).

Fits x[t+1] = Theta(x[t], x[t-1], ..., x[t - tau_max + 1]) @ Xi using STLSQ on
standardised time-series data with a polynomial library of degree 1 (default) or 2.

An edge i -> j is drawn whenever ANY non-zero term in j's equation involves variable i
(excluding self-loops from the summary matrix). Stores fitted equations (rounded to
2 decimals) alongside true physical equations from truth.py.
"""
from __future__ import annotations

import re
import time
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pysindy as ps

from config import METHOD_CONFIG, SimSwitches
from methods import MethodResult
from truth import TrueGraphResult, true_equations_text


def _build_lag_features(
    Z: np.ndarray,
    variables: List[str],
    tau_max: int,
) -> Tuple[np.ndarray, np.ndarray, List[str], List[Tuple[int, int]]]:
    """Construct lagged feature matrix predicting Z[t+1] from Z[t], ..., Z[t - tau_max + 1].

    Lag convention:
      lag = 1 -> variable at time t   (predicting t+1)
      lag = k -> variable at time t-(k-1) (predicting t+1)
    """
    T, d = Z.shape
    p = max(1, int(tau_max))
    n_eff = T - p
    if n_eff <= 10:
        return np.empty((0, 0)), np.empty((0, 0)), [], []
    # Targets at time t+1 for t = p-1 .. T-2  -> indices p .. T-1
    Y_next = Z[p:, :]
    cols = []
    feat_names: List[str] = []
    feat_meta: List[Tuple[int, int]] = []
    for lag in range(1, p + 1):
        # lag=1 uses Z[p-1 : T-1]; lag=k uses Z[p-k : T-k]
        cols.append(Z[p - lag : T - lag, :])
        suffix = "t" if lag == 1 else f"t-{lag - 1}"
        for vi, vname in enumerate(variables):
            # Use safe token without spaces so PySINDy polynomial names parse unambiguously
            feat_names.append(f"{vname}__lag{lag}")
            feat_meta.append((vi, lag))
    X_in = np.hstack(cols)
    return X_in, Y_next, feat_names, feat_meta


def _pretty_token(tok: str) -> str:
    """Convert internal 'v__lag1' / 'v__lag4' token to readable 'v[t]' / 'v[t-3]'."""
    def _repl(m: re.Match) -> str:
        v = m.group(1)
        lag = int(m.group(2))
        return f"{v}[t]" if lag == 1 else f"{v}[t-{lag - 1}]"

    s = re.sub(r"([A-Za-z0-9_]+)__lag(\d+)", _repl, tok)
    return s.replace(" ", " * ")


def _extract_vars_and_lags(term_name: str, var_to_idx: Dict[str, int]) -> List[Tuple[int, int]]:
    """Return list of (var_idx, lag) pairs appearing in a PySINDy library term string."""
    out: List[Tuple[int, int]] = []
    for m in re.finditer(r"([A-Za-z0-9_]+)__lag(\d+)", term_name):
        v = m.group(1)
        lag = int(m.group(2))
        if v in var_to_idx:
            out.append((var_to_idx[v], lag))
    return out


def run_sindy(
    df_obs: pd.DataFrame,
    *,
    switches: Optional[SimSwitches] = None,
    truth: Optional[TrueGraphResult] = None,
    cfg_override: Optional[Dict[str, Any]] = None,
) -> MethodResult:
    """Run discrete-time PySINDy STLSQ on standardised lagged observations."""
    cfg = {**METHOD_CONFIG["SINDy"], **(cfg_override or {})}
    variables = list(df_obs.columns)
    n_vars = len(variables)
    var_to_idx = {v: i for i, v in enumerate(variables)}
    t0 = time.perf_counter()

    tau_max = max(1, int(cfg.get("tau_max", 3)))
    degree = max(1, min(2, int(cfg.get("degree", 1))))
    threshold = float(cfg.get("threshold", 0.05))
    ridge_alpha = float(cfg.get("ridge_alpha", 0.05))

    X_raw = df_obs.to_numpy(dtype=float)
    mu = np.mean(X_raw, axis=0)
    sd = np.std(X_raw, axis=0)
    sd_safe = np.where(sd > 1e-8, sd, 1.0)
    Z = (X_raw - mu) / sd_safe

    X_in, Y_next, feat_names, feat_meta = _build_lag_features(Z, variables, tau_max)
    cand_links = cfg.get("candidate_links")

    adj = np.zeros((n_vars, n_vars), dtype=int)
    undec = np.zeros((n_vars, n_vars), dtype=int)
    weights = np.zeros((n_vars, n_vars), dtype=float)
    lag_info: Dict[Tuple[str, str], List[int]] = {}
    equations_std: Dict[str, str] = {}
    equations_raw: Dict[str, str] = {}
    coef_raw_map: Dict[Tuple[str, str, int], float] = {}

    if cand_links is not None:
        # Restrict PySINDy library terms per target j to self-lags + candidate (src, lag) links
        cand_set = {(str(s), str(d), int(l)) for s, d, l in cand_links}
        for j, target_name in enumerate(variables):
            keep_idx = [
                f_i for f_i, (vi, lag) in enumerate(feat_meta)
                if vi == j or (variables[vi], target_name, lag) in cand_set
            ]
            if not keep_idx or len(Y_next) == 0:
                equations_std[target_name] = f"{target_name}[t+1] = 0.00"
                equations_raw[target_name] = equations_std[target_name]
                continue
            X_sub = X_in[:, keep_idx]
            fn_sub = [feat_names[f_i] for f_i in keep_idx]
            y_sub = Y_next[:, j : j + 1]
            lib_j = ps.PolynomialLibrary(degree=degree, include_bias=False)
            opt_j = ps.STLSQ(threshold=threshold, alpha=ridge_alpha)
            mod_j = ps.SINDy(optimizer=opt_j, feature_library=lib_j)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mod_j.fit(X_sub, t=1, x_dot=y_sub, feature_names=fn_sub)
            cj = np.asarray(mod_j.coefficients(), dtype=float)[0]
            tn_j = list(mod_j.get_feature_names())
            std_terms: List[str] = []
            raw_terms: List[str] = []
            edge_lags: Dict[int, set[int]] = {}
            for k, tname in enumerate(tn_j):
                c_val = float(cj[k])
                if abs(c_val) <= 1e-12:
                    continue
                pretty = _pretty_token(tname)
                std_terms.append(f"{c_val:+.2f}*{pretty}")
                vl_pairs = _extract_vars_and_lags(tname, var_to_idx)
                for vi, lag in vl_pairs:
                    if vi != j:
                        adj[vi, j] = 1
                        weights[vi, j] = max(weights[vi, j], abs(c_val))
                        edge_lags.setdefault(vi, set()).add(lag)
                if len(vl_pairs) == 1 and "^" not in tname:
                    vi, lag = vl_pairs[0]
                    c_raw = c_val * (sd_safe[j] / sd_safe[vi])
                    coef_raw_map[(target_name, variables[vi], lag)] = float(c_raw)
                    raw_terms.append(f"{c_raw:+.2f}*{pretty}")
            for vi, lset in edge_lags.items():
                lag_info[(variables[vi], target_name)] = sorted(lset)
            eq_s = " ".join(std_terms) if std_terms else "0.00"
            equations_std[target_name] = f"{target_name}[t+1] = {eq_s}"
            equations_raw[target_name] = (
                f"{target_name}[t+1] = {' '.join(raw_terms) if raw_terms else '0.00'}"
                if degree == 1
                else equations_std[target_name] + "  (standardised)"
            )
    else:
        lib = ps.PolynomialLibrary(degree=degree, include_bias=False)
        opt = ps.STLSQ(threshold=threshold, alpha=ridge_alpha)
        model = ps.SINDy(optimizer=opt, feature_library=lib)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X_in, t=1, x_dot=Y_next, feature_names=feat_names)

        coef_std = np.asarray(model.coefficients(), dtype=float)  # (n_vars, n_terms)
        term_names = list(model.get_feature_names())

        for j, target_name in enumerate(variables):
            std_terms = []
            raw_terms = []
            edge_lags = {}

            for k, tname in enumerate(term_names):
                c_val = float(coef_std[j, k])
                if abs(c_val) <= 1e-12:
                    continue
                pretty = _pretty_token(tname)
                std_terms.append(f"{c_val:+.2f}*{pretty}")

                vl_pairs = _extract_vars_and_lags(tname, var_to_idx)
                for vi, lag in vl_pairs:
                    if vi != j:
                        adj[vi, j] = 1
                        weights[vi, j] = max(weights[vi, j], abs(c_val))
                        edge_lags.setdefault(vi, set()).add(lag)

                if len(vl_pairs) == 1 and "^" not in tname:
                    vi, lag = vl_pairs[0]
                    c_raw = c_val * (sd_safe[j] / sd_safe[vi])
                    coef_raw_map[(target_name, variables[vi], lag)] = float(c_raw)
                    raw_terms.append(f"{c_raw:+.2f}*{pretty}")

            for vi, lset in edge_lags.items():
                lag_info[(variables[vi], target_name)] = sorted(lset)

            eq_s = " ".join(std_terms) if std_terms else "0.00"
            equations_std[target_name] = f"{target_name}[t+1] = {eq_s}"
            if degree == 1:
                eq_r = " ".join(raw_terms) if raw_terms else "0.00"
                equations_raw[target_name] = f"{target_name}[t+1] = {eq_r}"
            else:
                equations_raw[target_name] = equations_std[target_name] + "  (standardised)"

    np.fill_diagonal(adj, 0)
    np.fill_diagonal(weights, 0.0)

    true_eqs = (
        true_equations_text(switches, truth)
        if (switches is not None and truth is not None)
        else {}
    )
    dt = time.perf_counter() - t0
    return MethodResult(
        name="SINDy",
        variables=variables,
        adj=adj,
        undecided=undec,
        runtime_sec=dt,
        status="done",
        lag_info=lag_info,
        weights=weights,
        notes=(
            f"PySINDy discrete-time STLSQ (degree={degree}, tau_max={tau_max}, "
            f"threshold={threshold:.2f} on standardised data). Graph depends on threshold."
        ),
        extra={
            "equations_std": equations_std,
            "equations_raw": equations_raw,
            "true_equations": true_eqs,
            "coef_raw_map": coef_raw_map,
            "degree": degree,
            "threshold": threshold,
            "tau_max": tau_max,
        },
    )
