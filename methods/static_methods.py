"""Static (i.i.d.) causal discovery methods: PC, FCI, GES, DirectLiNGAM."""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from causallearn.search.ConstraintBased.FCI import fci
from causallearn.search.ConstraintBased.PC import pc
from causallearn.search.ScoreBased.GES import ges
import lingam

from config import METHOD_CONFIG
from methods import MethodResult


def _parse_causallearn_graph(G_mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert causal-learn endpoint matrix into (directed_adj, undecided_mask).

    causal-learn endpoint convention (rows=node1, cols=node2):
      G[j, i] == 1 and G[i, j] == -1  =>  i -> j (definite directed)
      G[i, j] == -1 and G[j, i] == -1 =>  i -- j (undirected -> undecided)
      G[i, j] == 1 and G[j, i] == 1   =>  i <-> j (bidirected -> undecided)
      Any endpoint == 2 (circle 'o')  =>  o-o, o->, <-o (-> undecided)
    """
    n = G_mat.shape[0]
    adj = np.zeros((n, n), dtype=int)
    undec = np.zeros((n, n), dtype=int)

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            g_ij = int(G_mat[i, j])
            g_ji = int(G_mat[j, i])
            if g_ij == 0 and g_ji == 0:
                continue
            # Definite directed i -> j: tail at i (-1 in [i, j]) and arrowhead at j (1 in [j, i])
            if g_ji == 1 and g_ij == -1:
                adj[i, j] = 1
            elif g_ij == 1 and g_ji == -1:
                # That's j -> i; handled when indices swap
                continue
            else:
                # Undirected (--), bidirected (<->), or circle marks (o-o, o->, <-o)
                undec[i, j] = 1
    np.fill_diagonal(adj, 0)
    np.fill_diagonal(undec, 0)
    return adj, undec


def run_pc(df_obs: pd.DataFrame, cfg_override: Optional[Dict[str, Any]] = None) -> MethodResult:
    cfg = {**METHOD_CONFIG["PC"], **(cfg_override or {})}
    variables = list(df_obs.columns)
    X = df_obs.to_numpy(dtype=float)
    t0 = time.perf_counter()
    cg = pc(X, alpha=float(cfg["alpha"]), indep_test=cfg["indep_test"], show_progress=False)
    adj, undec = _parse_causallearn_graph(cg.G.graph)
    dt = time.perf_counter() - t0
    return MethodResult(
        name="PC",
        variables=variables,
        adj=adj,
        undecided=undec,
        runtime_sec=dt,
        status="done",
        notes=f"PC ({cfg['indep_test']}, alpha={cfg['alpha']}); {int(undec.sum())} undecided marks.",
    )


def run_fci(df_obs: pd.DataFrame, cfg_override: Optional[Dict[str, Any]] = None) -> MethodResult:
    cfg = {**METHOD_CONFIG["FCI"], **(cfg_override or {})}
    variables = list(df_obs.columns)
    X = df_obs.to_numpy(dtype=float)
    t0 = time.perf_counter()
    G, _edges = fci(
        X,
        independence_test_method=cfg["indep_test"],
        alpha=float(cfg["alpha"]),
        verbose=False,
        show_progress=False,
    )
    adj, undec = _parse_causallearn_graph(G.graph)
    dt = time.perf_counter() - t0
    return MethodResult(
        name="FCI",
        variables=variables,
        adj=adj,
        undecided=undec,
        runtime_sec=dt,
        status="done",
        notes=f"FCI ({cfg['indep_test']}, alpha={cfg['alpha']}); {int(undec.sum())} uncertain/PAG marks.",
    )


def run_ges(df_obs: pd.DataFrame, cfg_override: Optional[Dict[str, Any]] = None) -> MethodResult:
    cfg = {**METHOD_CONFIG["GES"], **(cfg_override or {})}
    variables = list(df_obs.columns)
    X = df_obs.to_numpy(dtype=float)
    t0 = time.perf_counter()
    record = ges(X, score_func=cfg["score_func"])
    adj, undec = _parse_causallearn_graph(record["G"].graph)
    dt = time.perf_counter() - t0
    return MethodResult(
        name="GES",
        variables=variables,
        adj=adj,
        undecided=undec,
        runtime_sec=dt,
        status="done",
        notes=f"GES ({cfg['score_func']}); {int(undec.sum())} undirected CPDAG marks.",
    )


def run_direct_lingam(
    df_obs: pd.DataFrame,
    seed: int = 42,
    cfg_override: Optional[Dict[str, Any]] = None,
) -> MethodResult:
    cfg = {**METHOD_CONFIG["DirectLiNGAM"], **(cfg_override or {})}
    variables = list(df_obs.columns)
    X = df_obs.to_numpy(dtype=float)
    t0 = time.perf_counter()
    model = lingam.DirectLiNGAM(random_state=seed)
    model.fit(X)
    # lingam convention: B[effect, cause] -> transpose to [cause, effect]
    W = np.asarray(model.adjacency_matrix_, dtype=float).T
    np.fill_diagonal(W, 0.0)
    adj = (np.abs(W) > float(cfg["threshold"])).astype(int)
    undec = np.zeros_like(adj)
    dt = time.perf_counter() - t0
    return MethodResult(
        name="DirectLiNGAM",
        variables=variables,
        adj=adj,
        undecided=undec,
        runtime_sec=dt,
        status="done",
        weights=W,
        notes=f"DirectLiNGAM (|B| > {cfg['threshold']}).",
    )
