"""Scoring metrics and cell classification for causal discovery evaluation.

Follows Section 5 of the specification:
- Strict score: chain (indirect) arrows count as FP.
- Lenient score: chain arrows are excluded from FP.
- Ancestral score: evaluates against the total-effect (reachability) graph (Step 5).
- Undecided marks are scored as not drawn and counted separately.
- Hidden variables are excluded from numeric scoring and shaded in full-matrix displays.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

from truth import TrueGraphResult


@dataclass
class ScoreSummary:
    found: int
    wrong: int
    chain: int
    missed: int
    undecided: int
    precision_strict: float
    recall_strict: float
    f1_strict: float
    precision_lenient: float
    recall_lenient: float
    f1_lenient: float
    shd: int
    # Ancestral (total-effect) metrics for interventions
    ancestral_tp: int
    ancestral_fp: int
    ancestral_fn: int
    ancestral_f1: float
    n_true_direct: int
    n_true_ancestral: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den > 0 else 0.0


def compute_shd(true_adj: np.ndarray, pred_adj: np.ndarray) -> int:
    """Directed structural Hamming distance (reversals count as 1 edit)."""
    n = true_adj.shape[0]
    shd = 0
    for i in range(n):
        for j in range(i + 1, n):
            t_ij, t_ji = int(true_adj[i, j]), int(true_adj[j, i])
            p_ij, p_ji = int(pred_adj[i, j]), int(pred_adj[j, i])
            if (t_ij, t_ji) == (p_ij, p_ji):
                continue
            # Single reversal: (1, 0) <-> (0, 1)
            if (t_ij, t_ji) == (1, 0) and (p_ij, p_ji) == (0, 1):
                shd += 1
            elif (t_ij, t_ji) == (0, 1) and (p_ij, p_ji) == (1, 0):
                shd += 1
            else:
                shd += int(t_ij != p_ij) + int(t_ji != p_ji)
    return shd


def score_graph(
    pred_obs: np.ndarray,
    truth: TrueGraphResult,
    undecided_obs: Optional[np.ndarray] = None,
) -> ScoreSummary:
    """Score a predicted observed-variable adjacency matrix against ground truth."""
    n_obs = len(truth.observed_vars)
    pred = np.asarray(pred_obs, dtype=int).copy()
    if pred.shape != (n_obs, n_obs):
        raise ValueError(f"Expected pred shape {(n_obs, n_obs)}, got {pred.shape}")
    np.fill_diagonal(pred, 0)

    if undecided_obs is None:
        undec = np.zeros((n_obs, n_obs), dtype=int)
    else:
        undec = np.asarray(undecided_obs, dtype=int).copy()
        np.fill_diagonal(undec, 0)

    # Undecided marks are scored as NOT drawn (Section 4)
    pred_scored = np.where(undec > 0, 0, (pred > 0).astype(int))
    np.fill_diagonal(pred_scored, 0)

    true_direct = truth.submatrix_observed(truth.direct_adj).copy()
    true_ancestral = truth.submatrix_observed(truth.ancestral_adj).copy()
    np.fill_diagonal(true_direct, 0)
    np.fill_diagonal(true_ancestral, 0)

    found = 0
    wrong = 0
    chain = 0
    missed = 0
    undecided = 0

    for i in range(n_obs):
        for j in range(n_obs):
            if i == j:
                continue
            if undec[i, j] > 0:
                undecided += 1
            if pred_scored[i, j] == 1:
                if true_direct[i, j] == 1:
                    found += 1
                elif true_ancestral[i, j] == 1:
                    chain += 1
                else:
                    wrong += 1
            else:
                if true_direct[i, j] == 1:
                    missed += 1

    fp_strict = wrong + chain
    fp_lenient = wrong

    prec_strict = _safe_div(found, found + fp_strict)
    rec_strict = _safe_div(found, found + missed)
    f1_strict = _safe_div(2 * found, 2 * found + fp_strict + missed)

    prec_lenient = _safe_div(found, found + fp_lenient)
    rec_lenient = rec_strict
    f1_lenient = _safe_div(2 * found, 2 * found + fp_lenient + missed)

    shd = compute_shd(true_direct, pred_scored)

    # Ancestral (total-effect) score
    anc_tp = int(np.sum((pred_scored == 1) & (true_ancestral == 1)))
    anc_fp = int(np.sum((pred_scored == 1) & (true_ancestral == 0)))
    anc_fn = int(np.sum((pred_scored == 0) & (true_ancestral == 1)))
    anc_f1 = _safe_div(2 * anc_tp, 2 * anc_tp + anc_fp + anc_fn)

    return ScoreSummary(
        found=found,
        wrong=wrong,
        chain=chain,
        missed=missed,
        undecided=undecided,
        precision_strict=prec_strict,
        recall_strict=rec_strict,
        f1_strict=f1_strict,
        precision_lenient=prec_lenient,
        recall_lenient=rec_lenient,
        f1_lenient=f1_lenient,
        shd=shd,
        ancestral_tp=anc_tp,
        ancestral_fp=anc_fp,
        ancestral_fn=anc_fn,
        ancestral_f1=anc_f1,
        n_true_direct=int(np.sum(true_direct)),
        n_true_ancestral=int(np.sum(true_ancestral)),
    )


def build_full_status_matrix(
    truth: TrueGraphResult,
    pred_obs: Optional[np.ndarray] = None,
    undecided_obs: Optional[np.ndarray] = None,
    is_truth_matrix: bool = False,
) -> List[List[str]]:
    """Build (V, V) status label matrix over all active variables (including hidden).

    Status codes:
        "truth", "found", "missed", "wrong", "chain", "undecided", "hidden", "empty", "diag"
    """
    n_all = len(truth.variables)
    hidden_set = set(truth.hidden_vars)
    obs_idx = {v: k for k, v in enumerate(truth.observed_vars)}

    status: List[List[str]] = [["empty" for _ in range(n_all)] for _ in range(n_all)]

    for i, src in enumerate(truth.variables):
        for j, dst in enumerate(truth.variables):
            if i == j:
                status[i][j] = "hidden" if src in hidden_set else "diag"
                continue
            if is_truth_matrix:
                if truth.direct_adj[i, j] == 1:
                    status[i][j] = "truth"
                elif src in hidden_set or dst in hidden_set:
                    status[i][j] = "hidden"
                else:
                    status[i][j] = "empty"
                continue

            if src in hidden_set or dst in hidden_set:
                status[i][j] = "hidden"
                continue

            assert pred_obs is not None
            oi, oj = obs_idx[src], obs_idx[dst]
            is_undec = bool(undecided_obs is not None and undecided_obs[oi, oj] > 0)
            is_pred = bool(pred_obs[oi, oj] > 0 and not is_undec)
            is_true = bool(truth.direct_adj[i, j] == 1)
            is_anc = bool(truth.ancestral_adj[i, j] == 1)

            if is_undec:
                status[i][j] = "undecided"
            elif is_pred and is_true:
                status[i][j] = "found"
            elif is_pred and is_anc:
                status[i][j] = "chain"
            elif is_pred:
                status[i][j] = "wrong"
            elif is_true:
                status[i][j] = "missed"
            else:
                status[i][j] = "empty"

    return status


def build_drawn_only_status_matrix(
    variables: List[str],
    pred_obs: np.ndarray,
    undecided_obs: Optional[np.ndarray] = None,
) -> List[List[str]]:
    """Build (V, V) status matrix when no ground truth is available (real CSV data).

    Status codes: 'drawn', 'undecided', 'empty', 'diag'.
    """
    n = len(variables)
    status: List[List[str]] = [["empty" for _ in range(n)] for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i == j:
                status[i][j] = "diag"
                continue
            is_undec = bool(undecided_obs is not None and undecided_obs[i, j] > 0)
            is_pred = bool(pred_obs[i, j] > 0 and not is_undec)
            if is_undec:
                status[i][j] = "undecided"
            elif is_pred:
                status[i][j] = "drawn"
            else:
                status[i][j] = "empty"
    return status


def mean_ci95(values: List[float]) -> Tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) for a 95% Student-t confidence interval."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    m = float(np.mean(arr))
    if n == 1:
        return (m, m, m)
    sd = float(np.std(arr, ddof=1))
    if sd == 0.0:
        return (m, m, m)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    half = t_crit * sd / np.sqrt(n)
    return (m, m - half, m + half)
