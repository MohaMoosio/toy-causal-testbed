"""Tigramite time-series causal discovery: PCMCI+ and LPCMCI."""
from __future__ import annotations

import time
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from tigramite import data_processing as pp
from tigramite.independence_tests.cmiknn import CMIknn
from tigramite.independence_tests.parcorr import ParCorr
from tigramite.lpcmci import LPCMCI
from tigramite.pcmci import PCMCI

from config import METHOD_CONFIG
from methods import MethodResult


def _parse_tigramite_graph(
    graph: np.ndarray,
    variables: List[str],
) -> Tuple[np.ndarray, np.ndarray, Dict[Tuple[str, str], List[int]]]:
    """Convert tigramite 3D graph (N, N, tau_max+1) into summary (adj, undecided, lags).

    Tigramite token conventions:
      graph[i, j, tau] == "-->" : directed link i(t-tau) -> j(t)
      graph[i, j, 0]   == "<--" : directed link j(t) -> i(t) (handled at (j, i, 0))
      "o-o", "o->", "<-o", "<->", "x-x", "--", "o-?", etc. => undecided
    """
    n, _, tau_plus_1 = graph.shape
    adj = np.zeros((n, n), dtype=int)
    undec = np.zeros((n, n), dtype=int)
    lag_info: Dict[Tuple[str, str], List[int]] = {}

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            directed_lags: List[int] = []
            has_undecided = False
            for tau in range(tau_plus_1):
                tok = str(graph[i, j, tau]).strip()
                if tok == "" or tok == "None":
                    continue
                if tok == "-->":
                    directed_lags.append(tau)
                elif tok == "<--":
                    # Reverse orientation at tau=0; skip here because (j, i, 0) has "-->"
                    continue
                else:
                    # Undirected / PAG circle / bidirected / conflict mark
                    has_undecided = True

            if directed_lags:
                adj[i, j] = 1
                lag_info[(variables[i], variables[j])] = directed_lags
            elif has_undecided:
                undec[i, j] = 1

    np.fill_diagonal(adj, 0)
    np.fill_diagonal(undec, 0)
    return adj, undec, lag_info


def run_pcmci_plus(
    df_obs: pd.DataFrame,
    cfg_override: Optional[Dict[str, Any]] = None,
) -> MethodResult:
    cfg = {**METHOD_CONFIG["PCMCI+"], **(cfg_override or {})}
    variables = list(df_obs.columns)
    X = df_obs.to_numpy(dtype=float)
    t0 = time.perf_counter()

    dataframe = pp.DataFrame(X, var_names=variables)
    cond_ind_test = ParCorr(significance="analytic")
    pcmci = PCMCI(dataframe=dataframe, cond_ind_test=cond_ind_test, verbosity=0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = pcmci.run_pcmciplus(
            tau_min=0,
            tau_max=max(1, int(cfg["tau_max"])),
            pc_alpha=None if cfg["pc_alpha"] is None else float(cfg["pc_alpha"]),
        )

    adj, undec, lag_info = _parse_tigramite_graph(res["graph"], variables)
    val_mat = np.asarray(res["val_matrix"], dtype=float)
    weights = np.max(np.abs(val_mat), axis=2)
    np.fill_diagonal(weights, 0.0)

    dt = time.perf_counter() - t0
    return MethodResult(
        name="PCMCI+",
        variables=variables,
        adj=adj,
        undecided=undec,
        runtime_sec=dt,
        status="done",
        lag_info=lag_info,
        weights=weights,
        notes=(
            f"PCMCI+ ({cfg['cond_ind_test']}, tau_max={cfg['tau_max']}, "
            f"alpha={cfg['pc_alpha']}); {int(undec.sum())} undecided marks."
        ),
        extra={"raw_graph": res["graph"], "val_matrix": val_mat},
    )


def run_lpcmci(
    df_obs: pd.DataFrame,
    cfg_override: Optional[Dict[str, Any]] = None,
) -> MethodResult:
    cfg = {**METHOD_CONFIG["LPCMCI"], **(cfg_override or {})}
    variables = list(df_obs.columns)
    X = df_obs.to_numpy(dtype=float)
    t0 = time.perf_counter()

    dataframe = pp.DataFrame(X, var_names=variables)
    cond_ind_test = ParCorr(significance="analytic")
    lpcmci = LPCMCI(dataframe=dataframe, cond_ind_test=cond_ind_test, verbosity=0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = lpcmci.run_lpcmci(
            tau_min=0,
            tau_max=max(1, int(cfg["tau_max"])),
            pc_alpha=float(cfg["pc_alpha"]),
        )

    adj, undec, lag_info = _parse_tigramite_graph(res["graph"], variables)
    val_mat = np.asarray(res["val_matrix"], dtype=float)
    weights = np.max(np.abs(val_mat), axis=2)
    np.fill_diagonal(weights, 0.0)

    dt = time.perf_counter() - t0
    return MethodResult(
        name="LPCMCI",
        variables=variables,
        adj=adj,
        undecided=undec,
        runtime_sec=dt,
        status="done",
        lag_info=lag_info,
        weights=weights,
        notes=(
            f"LPCMCI ({cfg['cond_ind_test']}, tau_max={cfg['tau_max']}, "
            f"alpha={cfg['pc_alpha']}); {int(undec.sum())} latent/uncertain PAG marks."
        ),
        extra={"raw_graph": res["graph"], "val_matrix": val_mat},
    )


def run_pcmci_parcorr_matched(
    df_obs: pd.DataFrame,
    cfg_override: Optional[Dict[str, Any]] = None,
) -> MethodResult:
    """Linear PCMCI+ (ParCorr) capped to the exact same N & tau_max as CMIknn for fair comparison."""
    cfg = {**METHOD_CONFIG["PCMCI+ (ParCorr, matched)"], **(cfg_override or {})}
    variables = list(df_obs.columns)
    max_n = int(cfg.get("max_samples", 400))
    X = df_obs.to_numpy(dtype=float)[:max_n]
    t0 = time.perf_counter()

    dataframe = pp.DataFrame(X, var_names=variables)
    cond_ind_test = ParCorr(significance="analytic")
    pcmci = PCMCI(dataframe=dataframe, cond_ind_test=cond_ind_test, verbosity=0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = pcmci.run_pcmciplus(
            tau_min=0,
            tau_max=max(1, int(cfg["tau_max"])),
            pc_alpha=float(cfg["pc_alpha"]),
        )

    adj, undec, lag_info = _parse_tigramite_graph(res["graph"], variables)
    val_mat = np.asarray(res["val_matrix"], dtype=float)
    weights = np.max(np.abs(val_mat), axis=2)
    np.fill_diagonal(weights, 0.0)

    dt = time.perf_counter() - t0
    return MethodResult(
        name="PCMCI+ (ParCorr, matched)",
        variables=variables,
        adj=adj,
        undecided=undec,
        runtime_sec=dt,
        status="done",
        lag_info=lag_info,
        weights=weights,
        notes=(
            f"PCMCI+ ParCorr matched budget (N={len(X)}, tau_max={cfg['tau_max']}, "
            f"alpha={cfg['pc_alpha']}); {int(undec.sum())} undecided marks."
        ),
        extra={"raw_graph": res["graph"], "val_matrix": val_mat},
    )


def run_pcmci_cmiknn(
    df_obs: pd.DataFrame,
    cfg_override: Optional[Dict[str, Any]] = None,
) -> MethodResult:
    """Nonlinear PCMCI+ using k-NN Conditional Mutual Information (CMIknn)."""
    cfg = {**METHOD_CONFIG["PCMCI+ (CMIknn)"], **(cfg_override or {})}
    variables = list(df_obs.columns)
    max_n = int(cfg.get("max_samples", 1000))
    X = df_obs.to_numpy(dtype=float)
    truncated_note = ""
    if len(X) > max_n:
        X = X[:max_n]
        truncated_note = f" [first {max_n} samples used for STOP gate B runtime budget]"
    t0 = time.perf_counter()

    dataframe = pp.DataFrame(X, var_names=variables)
    cond_ind_test = CMIknn(
        significance="shuffle_test",
        knn=float(cfg["knn"]),
        shuffle_neighbors=int(cfg["shuffle_neighbors"]),
        sig_samples=int(cfg["sig_samples"]),
    )
    pcmci = PCMCI(dataframe=dataframe, cond_ind_test=cond_ind_test, verbosity=0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = pcmci.run_pcmciplus(
            tau_min=0,
            tau_max=max(1, int(cfg["tau_max"])),
            pc_alpha=float(cfg["pc_alpha"]),
        )

    adj, undec, lag_info = _parse_tigramite_graph(res["graph"], variables)
    val_mat = np.asarray(res["val_matrix"], dtype=float)
    weights = np.max(np.abs(val_mat), axis=2)
    np.fill_diagonal(weights, 0.0)

    dt = time.perf_counter() - t0
    return MethodResult(
        name="PCMCI+ (CMIknn)",
        variables=variables,
        adj=adj,
        undecided=undec,
        runtime_sec=dt,
        status="done",
        lag_info=lag_info,
        weights=weights,
        notes=(
            f"PCMCI+ nonlinear CMIknn (knn={cfg['knn']}, sig_samples={cfg['sig_samples']}, "
            f"tau_max={cfg['tau_max']}, alpha={cfg['pc_alpha']}); "
            f"{int(undec.sum())} undecided marks.{truncated_note}"
        ),
        extra={"raw_graph": res["graph"], "val_matrix": val_mat},
    )
