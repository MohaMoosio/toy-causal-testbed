"""Tigramite time-series causal discovery: PCMCI, PCMCI+, PCMCI-nonlinear (GPDC/CMIknn), and LPCMCI."""
from __future__ import annotations

import os
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

# Ensure Numba disk cache uses a short path on Windows before dcor/GPDC import
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(tempfile.gettempdir()) / "nb_c"))

import numpy as np
import pandas as pd
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from tigramite import data_processing as pp
from tigramite.independence_tests.cmiknn import CMIknn
from tigramite.independence_tests.parcorr import ParCorr
from tigramite.lpcmci import LPCMCI
from tigramite.pcmci import PCMCI

from config import METHOD_CONFIG
from methods import MethodResult


def build_tigramite_link_assumptions(
    variables: List[str],
    candidate_links: Optional[Iterable[Tuple[str, str, int]]],
    tau_min: int,
    tau_max: int,
    forbidden_targets: Optional[Iterable[str]] = None,
) -> Optional[Dict[int, Dict[Tuple[int, int], str]]]:
    """Convert candidate_links & forbidden_targets into tigramite link_assumptions.

    Always preserves self-lags (j, -tau): '-?>' so conditioning on a variable's own past
    stays intact. Omitted cross-variable entries are treated as absent by tigramite.
    """
    var_idx = {v: i for i, v in enumerate(variables)}
    forb_idx = {var_idx[str(v)] for v in (forbidden_targets or []) if str(v) in var_idx}
    if candidate_links is None and not forb_idx:
        return None
    n = len(variables)
    la: Dict[int, Dict[Tuple[int, int], str]] = {j: {} for j in range(n)}

    # Keep all self-lags (tau >= 1)
    for j in range(n):
        for tau in range(max(1, tau_min), tau_max + 1):
            la[j][(j, -tau)] = "-?>"

    contemp_directed: Set[Tuple[int, int]] = set()
    if candidate_links is None:
        for di in range(n):
            if di in forb_idx:
                continue
            for si in range(n):
                if si == di:
                    continue
                for tau in range(max(1, tau_min), tau_max + 1):
                    la[di][(si, -tau)] = "-?>"
                if tau_min == 0:
                    contemp_directed.add((si, di))
    else:
        for src, dst, lag in candidate_links:
            if src == dst or src not in var_idx or dst not in var_idx:
                continue
            si, di = var_idx[src], var_idx[dst]
            if di in forb_idx:
                continue
            lg = int(lag)
            if lg < tau_min or lg > tau_max:
                continue
            if lg == 0:
                contemp_directed.add((si, di))
            else:
                la[di][(si, -lg)] = "-?>"

    # Contemporaneous links must be symmetric in tigramite: orient cleanly only when one
    # endpoint is physics-forbidden (sources in forb_idx have in-degree 0 so they never cycle);
    # otherwise use 'o?o' so cyclic screens never create contemporaneous directed cycles.
    if tau_min == 0:
        for a in range(n):
            for b in range(a + 1, n):
                a_forb = a in forb_idx
                b_forb = b in forb_idx
                if a_forb and b_forb:
                    continue
                ab = (a, b) in contemp_directed and not b_forb
                ba = (b, a) in contemp_directed and not a_forb
                if not ab and not ba:
                    continue
                if a_forb and ab:
                    la[b][(a, 0)] = "-?>"
                    la[a][(b, 0)] = "<?-"
                elif b_forb and ba:
                    la[a][(b, 0)] = "-?>"
                    la[b][(a, 0)] = "<?-"
                elif (not a_forb) and (not b_forb):
                    la[b][(a, 0)] = "o?o"
                    la[a][(b, 0)] = "o?o"
    return la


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

    tau_max = max(1, int(cfg["tau_max"]))
    cand_links = cfg.get("candidate_links")
    if cand_links is not None and len(cand_links) == 0:
        n = len(variables)
        return MethodResult(
            name="PCMCI+", variables=variables,
            adj=np.zeros((n, n), dtype=int), undecided=np.zeros((n, n), dtype=int),
            runtime_sec=time.perf_counter() - t0, status="done",
            lag_info={}, notes="PCMCI+ (0 candidate links passed in — skipped).",
        )
    forb = [v for v in (cfg.get("forbidden_targets") or []) if v in variables]
    link_assumptions = build_tigramite_link_assumptions(variables, cand_links, 0, tau_max, forbidden_targets=forb)

    dataframe = pp.DataFrame(X, var_names=variables)
    cond_ind_test = ParCorr(significance="analytic")
    pcmci = PCMCI(dataframe=dataframe, cond_ind_test=cond_ind_test, verbosity=0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = pcmci.run_pcmciplus(
            tau_min=0,
            tau_max=tau_max,
            pc_alpha=None if cfg["pc_alpha"] is None else float(cfg["pc_alpha"]),
            link_assumptions=link_assumptions,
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
            + (f" [link_assumptions: no arrows into {', '.join(forb)}]" if forb else "")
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

    tau_max = max(1, int(cfg["tau_max"]))
    cand_links = cfg.get("candidate_links")
    if cand_links is not None and len(cand_links) == 0:
        n = len(variables)
        return MethodResult(
            name="LPCMCI", variables=variables,
            adj=np.zeros((n, n), dtype=int), undecided=np.zeros((n, n), dtype=int),
            runtime_sec=time.perf_counter() - t0, status="done",
            lag_info={}, notes="LPCMCI (0 candidate links passed in — skipped).",
        )
    forb = [v for v in (cfg.get("forbidden_targets") or []) if v in variables]
    link_assumptions = build_tigramite_link_assumptions(variables, cand_links, 0, tau_max, forbidden_targets=forb)

    dataframe = pp.DataFrame(X, var_names=variables)
    cond_ind_test = ParCorr(significance="analytic")
    lpcmci = LPCMCI(dataframe=dataframe, cond_ind_test=cond_ind_test, verbosity=0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = lpcmci.run_lpcmci(
            tau_min=0,
            tau_max=tau_max,
            pc_alpha=float(cfg["pc_alpha"]),
            link_assumptions=link_assumptions,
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
            + (f" [link_assumptions: no arrows into {', '.join(forb)}]" if forb else "")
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

    tau_max = max(1, int(cfg["tau_max"]))
    cand_links = cfg.get("candidate_links")
    if cand_links is not None and len(cand_links) == 0:
        n = len(variables)
        return MethodResult(
            name="PCMCI+ (ParCorr, matched)", variables=variables,
            adj=np.zeros((n, n), dtype=int), undecided=np.zeros((n, n), dtype=int),
            runtime_sec=time.perf_counter() - t0, status="done",
            lag_info={}, notes="PCMCI+ (ParCorr, matched) (0 candidate links — skipped).",
        )
    forb = [v for v in (cfg.get("forbidden_targets") or []) if v in variables]
    link_assumptions = build_tigramite_link_assumptions(variables, cand_links, 0, tau_max, forbidden_targets=forb)

    dataframe = pp.DataFrame(X, var_names=variables)
    cond_ind_test = ParCorr(significance="analytic")
    pcmci = PCMCI(dataframe=dataframe, cond_ind_test=cond_ind_test, verbosity=0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = pcmci.run_pcmciplus(
            tau_min=0,
            tau_max=tau_max,
            pc_alpha=float(cfg["pc_alpha"]),
            link_assumptions=link_assumptions,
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
            + (f" [link_assumptions: no arrows into {', '.join(forb)}]" if forb else "")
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

    tau_max = max(1, int(cfg["tau_max"]))
    cand_links = cfg.get("candidate_links")
    if cand_links is not None and len(cand_links) == 0:
        n = len(variables)
        return MethodResult(
            name="PCMCI+ (CMIknn)", variables=variables,
            adj=np.zeros((n, n), dtype=int), undecided=np.zeros((n, n), dtype=int),
            runtime_sec=time.perf_counter() - t0, status="done",
            lag_info={}, notes="PCMCI+ (CMIknn) (0 candidate links — skipped).",
        )
    forb = [v for v in (cfg.get("forbidden_targets") or []) if v in variables]
    link_assumptions = build_tigramite_link_assumptions(variables, cand_links, 0, tau_max, forbidden_targets=forb)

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
            tau_max=tau_max,
            pc_alpha=float(cfg["pc_alpha"]),
            link_assumptions=link_assumptions,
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
            + (f" [link_assumptions: no arrows into {', '.join(forb)}]" if forb else "")
        ),
        extra={"raw_graph": res["graph"], "val_matrix": val_mat},
    )


def run_pcmci_classic(
    df_obs: pd.DataFrame,
    cfg_override: Optional[Dict[str, Any]] = None,
) -> MethodResult:
    """Classic PCMCI (without +) using ParCorr: lagged links only (tau_min=1..tau_max).

    Uses pc_alpha=None by default (tigramite selects optimal pc_alpha) and alpha_level=0.05.
    """
    cfg = {**METHOD_CONFIG["PCMCI"], **(cfg_override or {})}
    variables = list(df_obs.columns)
    X = df_obs.to_numpy(dtype=float)
    t0 = time.perf_counter()

    dataframe = pp.DataFrame(X, var_names=variables)
    cond_ind_test = ParCorr(significance="analytic")
    pcmci = PCMCI(dataframe=dataframe, cond_ind_test=cond_ind_test, verbosity=0)

    tau_max = max(1, int(cfg["tau_max"]))
    cand_links = cfg.get("candidate_links")
    if cand_links is not None and len(cand_links) == 0:
        n = len(variables)
        return MethodResult(
            name="PCMCI", variables=variables,
            adj=np.zeros((n, n), dtype=int), undecided=np.zeros((n, n), dtype=int),
            runtime_sec=time.perf_counter() - t0, status="done",
            lag_info={}, notes="Classic PCMCI (0 candidate links — skipped).",
        )
    forb = [v for v in (cfg.get("forbidden_targets") or []) if v in variables]
    link_assumptions = build_tigramite_link_assumptions(variables, cand_links, 1, tau_max, forbidden_targets=forb)
    pc_alpha = None if cfg.get("pc_alpha") is None else float(cfg["pc_alpha"])
    alpha_level = float(cfg.get("alpha_level", cfg.get("alpha", 0.05)))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = pcmci.run_pcmci(
            tau_min=1,
            tau_max=tau_max,
            pc_alpha=pc_alpha,
            alpha_level=alpha_level,
            link_assumptions=link_assumptions,
        )

    adj, undec, lag_info = _parse_tigramite_graph(res["graph"], variables)
    val_mat = np.asarray(res["val_matrix"], dtype=float)
    weights = np.max(np.abs(val_mat[:, :, 1:]), axis=2) if val_mat.shape[2] > 1 else np.zeros((len(variables), len(variables)))
    np.fill_diagonal(weights, 0.0)

    dt = time.perf_counter() - t0
    pc_lbl = "auto" if pc_alpha is None else f"{pc_alpha}"
    return MethodResult(
        name="PCMCI",
        variables=variables,
        adj=adj,
        undecided=undec,
        runtime_sec=dt,
        status="done",
        lag_info=lag_info,
        weights=weights,
        notes=(
            f"Classic PCMCI (ParCorr, tau_max={tau_max}, pc_alpha={pc_lbl}, "
            f"alpha_level={alpha_level}); lagged links only (tau >= 1)."
            + (f" [link_assumptions: no arrows into {', '.join(forb)}]" if forb else "")
        ),
        extra={"raw_graph": res["graph"], "val_matrix": val_mat, "p_matrix": np.asarray(res["p_matrix"], dtype=float)},
    )


def run_pcmci_nonlinear(
    df_obs: pd.DataFrame,
    cfg_override: Optional[Dict[str, Any]] = None,
) -> MethodResult:
    """Nonlinear PCMCI using GPDC (default) or CMIknn, capped at N <= 1000 and tau_max <= 3."""
    cfg = {**METHOD_CONFIG["PCMCI-nonlinear"], **(cfg_override or {})}
    variables = list(df_obs.columns)
    max_n = min(1000, max(50, int(cfg.get("max_samples", 500))))
    tau_cap = 10 if bool(cfg.get("allow_higher_tau", False)) else 3
    tau_max = min(tau_cap, max(1, int(cfg.get("tau_max", 2))))
    test_name = str(cfg.get("cond_ind_test", "GPDC")).strip()
    pc_alpha = None if cfg.get("pc_alpha") is None else float(cfg["pc_alpha"])
    alpha_level = float(cfg.get("alpha_level", cfg.get("alpha", 0.05)))

    X = df_obs.to_numpy(dtype=float)
    truncated_note = ""
    if len(X) > max_n:
        X = X[:max_n]
        truncated_note = f" [capped to first {max_n} samples]"
    sd = np.std(X, axis=0)
    sd_safe = np.where(sd > 1e-8, sd, 1.0)
    X_std = (X - np.mean(X, axis=0)) / sd_safe

    t0 = time.perf_counter()
    dataframe = pp.DataFrame(X_std, var_names=variables)

    if test_name.upper() == "CMIKNN":
        cond_ind_test = CMIknn(
            significance="shuffle_test",
            knn=float(cfg.get("knn", 0.1)),
            shuffle_neighbors=int(cfg.get("shuffle_neighbors", 5)),
            sig_samples=int(cfg.get("sig_samples", 30)),
        )
        used_test = "CMIknn"
    else:
        from tigramite.independence_tests.gpdc import GPDC

        gp_params = {
            "optimizer": None,
            "kernel": RBF(length_scale=1.0) + WhiteKernel(noise_level=0.1),
        }
        cond_ind_test = GPDC(significance="analytic", gp_params=gp_params)
        used_test = "GPDC"

    cand_links = cfg.get("candidate_links")
    if cand_links is not None and len(cand_links) == 0:
        n = len(variables)
        return MethodResult(
            name="PCMCI-nonlinear", variables=variables,
            adj=np.zeros((n, n), dtype=int), undecided=np.zeros((n, n), dtype=int),
            runtime_sec=time.perf_counter() - t0, status="done",
            lag_info={}, notes=f"PCMCI-nonlinear ({used_test}) (0 candidate links — skipped).",
        )
    forb = [v for v in (cfg.get("forbidden_targets") or []) if v in variables]
    link_assumptions = build_tigramite_link_assumptions(variables, cand_links, 1, tau_max, forbidden_targets=forb)

    pcmci = PCMCI(dataframe=dataframe, cond_ind_test=cond_ind_test, verbosity=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = pcmci.run_pcmci(
            tau_min=1,
            tau_max=tau_max,
            pc_alpha=pc_alpha,
            alpha_level=alpha_level,
            link_assumptions=link_assumptions,
        )

    adj, undec, lag_info = _parse_tigramite_graph(res["graph"], variables)
    val_mat = np.asarray(res["val_matrix"], dtype=float)
    weights = np.max(np.abs(val_mat[:, :, 1:]), axis=2) if val_mat.shape[2] > 1 else np.zeros((len(variables), len(variables)))
    np.fill_diagonal(weights, 0.0)

    dt = time.perf_counter() - t0
    return MethodResult(
        name="PCMCI-nonlinear",
        variables=variables,
        adj=adj,
        undecided=undec,
        runtime_sec=dt,
        status="done",
        lag_info=lag_info,
        weights=weights,
        notes=(
            f"PCMCI-nonlinear ({used_test}, N={len(X)}, tau_max={tau_max}, "
            f"pc_alpha={pc_alpha}, alpha={alpha_level}); {int(undec.sum())} undecided.{truncated_note}"
            + (f" [link_assumptions: no arrows into {', '.join(forb)}]" if forb else "")
        ),
        extra={
            "raw_graph": res["graph"],
            "val_matrix": val_mat,
            "p_matrix": np.asarray(res["p_matrix"], dtype=float),
            "cond_ind_test": used_test,
            "n_used": len(X),
        },
    )
