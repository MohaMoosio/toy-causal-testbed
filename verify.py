"""Verification checks for causal discovery graphs (Part D — CausAICA RR3).

Implements 6 independent diagnostics, each returning a standardized CheckResult
with status (PASS / WARN / FAIL / NOT_TESTABLE / NOT_APPLICABLE), metrics,
plain-language meaning, details table, and runtime:
  1. Implied independences (exact Bayes-Ball d-separation on unrolled lagged DAG
     or acyclic summary graph; cyclic lag-free graphs marked NOT_TESTABLE;
     undecided marks treated conservatively as bidirectional edges)
  2. Placebo fake intervention times (Event study methods)
  3. Random fake cause (pure i.i.d. noise + slowly drifting AR(1) noise for TS)
  4. Data subsets (first/second half for TS, random 50/50 split for i.i.d., Jaccard)
  5. Shuffle null test (circular shifts for TS, row permutations for i.i.d.)
  6. Against truth (simulator-only / known-truth reference check)
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from config import METHOD_CONFIG, SimSwitches
from methods import MethodResult
from methods.event_study import _window_shift, run_event_study
from methods.runner import run_method
from scoring import score_graph
from simulate import SimResult
from truth import TrueGraphResult
from ui_helpers import fmt_pct, fmt_score


@dataclass
class CheckResult:
    """Standardized output of one verification check."""
    check_id: str
    title: str
    status: str                     # "PASS" | "WARN" | "FAIL" | "NOT_TESTABLE" | "NOT_APPLICABLE"
    summary: str                    # Key numbers in plain text
    meaning: str                    # One-sentence interpretation
    runtime_sec: float
    metrics: Dict[str, Any] = field(default_factory=dict)
    details_df: Optional[pd.DataFrame] = None
    notes: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Graph / d-Separation Helpers for Check 1
# ---------------------------------------------------------------------------
def _has_directed_cycle(nodes: Sequence[Any], edges: Sequence[Tuple[Any, Any]]) -> bool:
    """Return True if the directed graph (nodes, edges) contains any directed cycle."""
    adj: Dict[Any, List[Any]] = {u: [] for u in nodes}
    indeg: Dict[Any, int] = {u: 0 for u in nodes}
    for u, v in edges:
        if u == v:
            return True
        if u in adj and v in indeg:
            adj[u].append(v)
            indeg[v] += 1
    q = deque([u for u in nodes if indeg[u] == 0])
    visited = 0
    while q:
        cur = q.popleft()
        visited += 1
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                q.append(nxt)
    return visited < len(nodes)


def _topological_order(nodes: Sequence[Any], edges: Sequence[Tuple[Any, Any]]) -> List[Any]:
    adj: Dict[Any, List[Any]] = {u: [] for u in nodes}
    indeg: Dict[Any, int] = {u: 0 for u in nodes}
    for u, v in edges:
        if u in adj and v in indeg:
            adj[u].append(v)
            indeg[v] += 1
    q = deque([u for u in nodes if indeg[u] == 0])
    order: List[Any] = []
    while q:
        cur = q.popleft()
        order.append(cur)
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                q.append(nxt)
    return order


def _d_separated(
    src: Any,
    dst: Any,
    cond: Set[Any],
    parents: Dict[Any, Set[Any]],
    children: Dict[Any, Set[Any]],
) -> bool:
    """Exact Bayes-Ball reachability test: True iff src and dst are d-separated given cond."""
    if src == dst or src in cond or dst in cond:
        return True

    # Phase 1: compute ancestors of cond (inclusive)
    anc_z: Set[Any] = set()
    q_anc = deque(cond)
    while q_anc:
        cur = q_anc.popleft()
        if cur in anc_z:
            continue
        anc_z.add(cur)
        for p in parents.get(cur, ()):
            if p not in anc_z:
                q_anc.append(p)

    # Phase 2: traverse active trails via (node, direction)
    visited: Set[Tuple[Any, str]] = set()
    q: deque[Tuple[Any, str]] = deque([(src, "up"), (src, "down")])
    while q:
        node, direction = q.popleft()
        if (node, direction) in visited:
            continue
        visited.add((node, direction))
        if node == dst:
            return False

        if direction == "up" and node not in cond:
            for p in parents.get(node, ()):
                if (p, "up") not in visited:
                    q.append((p, "up"))
            for c in children.get(node, ()):
                if (c, "down") not in visited:
                    q.append((c, "down"))
        elif direction == "down":
            if node not in cond:
                for c in children.get(node, ()):
                    if (c, "down") not in visited:
                        q.append((c, "down"))
            if node in anc_z:
                for p in parents.get(node, ()):
                    if (p, "up") not in visited:
                        q.append((p, "up"))
    return True


def _partial_corr_fisher_z(
    X: np.ndarray,
    idx_a: int,
    idx_b: int,
    cond_idxs: Sequence[int],
) -> Tuple[float, float]:
    """Partial correlation and two-sided Fisher-z p-value via OLS residualization."""
    N = X.shape[0]
    a = X[:, idx_a]
    b = X[:, idx_b]
    if len(cond_idxs) == 0:
        ra = a - np.mean(a)
        rb = b - np.mean(b)
    else:
        Z = np.column_stack([np.ones(N, dtype=float), X[:, list(cond_idxs)]])
        ba, _, _, _ = np.linalg.lstsq(Z, a, rcond=None)
        bb, _, _, _ = np.linalg.lstsq(Z, b, rcond=None)
        ra = a - Z @ ba
        rb = b - Z @ bb

    denom = float(np.sqrt(np.sum(ra ** 2) * np.sum(rb ** 2)))
    if denom < 1e-12:
        return 0.0, 1.0
    r = float(np.clip(np.dot(ra, rb) / denom, -0.9999999, 0.9999999))
    dof = max(1, N - len(cond_idxs) - 3)
    z = 0.5 * np.log((1.0 + r) / (1.0 - r)) * np.sqrt(dof)
    pval = float(2.0 * stats.norm.sf(abs(z)))
    return r, pval


def _extract_lag_edges_for_result(
    method_res: MethodResult,
    is_static: bool,
) -> Tuple[Optional[Dict[Tuple[int, int], List[int]]], List[Tuple[int, int, int]]]:
    """Extract lagged directed edges {(i, j): [lags]} and undecided marks [(i, j, lag)] if available."""
    if is_static:
        return None, []
    vars_list = list(method_res.variables)
    n = len(vars_list)
    v2i = {v: i for i, v in enumerate(vars_list)}

    # 1. Tigramite raw 3D graph (PCMCI+, LPCMCI, CMIknn) has exact lagged + undecided info
    raw_g = method_res.extra.get("raw_graph")
    if raw_g is not None and isinstance(raw_g, np.ndarray) and raw_g.ndim == 3:
        lag_edges: Dict[Tuple[int, int], List[int]] = {}
        undec_edges: List[Tuple[int, int, int]] = []
        tau_p1 = raw_g.shape[2]
        for i in range(n):
            for j in range(n):
                for tau in range(tau_p1):
                    if i == j and tau == 0:
                        continue
                    tok = str(raw_g[i, j, tau]).strip()
                    if tok in ("", "None", "<--"):
                        continue
                    if tok == "-->":
                        lag_edges.setdefault((i, j), []).append(tau)
                    else:
                        undec_edges.append((i, j, tau))
        return lag_edges, undec_edges

    # 2. Explicit lag_info dict (Granger, VAR-LiNGAM, or truth-derived MethodResult)
    if method_res.lag_info:
        lag_edges = {}
        for (src, dst), lags in method_res.lag_info.items():
            if src in v2i and dst in v2i:
                lag_edges[(v2i[src], v2i[dst])] = sorted({int(l) for l in lags})
        undec_edges = []
        for i in range(n):
            for j in range(n):
                if i != j and method_res.undecided[i, j] > 0:
                    undec_edges.append((i, j, 0))
        return lag_edges, undec_edges

    return None, []


# ---------------------------------------------------------------------------
# Check 1 — Implied Independences (d-Separation)
# ---------------------------------------------------------------------------
def check_implied_independences(
    sim_res: SimResult,
    method_res: MethodResult,
    alpha: float = 0.01,
    max_tau_cap: int = 4,
) -> CheckResult:
    """Test conditional independences implied by the learned graph via Fisher-z + BH-FDR."""
    t0 = time.perf_counter()
    df_obs = sim_res.data_obs
    vars_list = list(method_res.variables)
    n = len(vars_list)
    is_static = bool(sim_res.switches.static)
    notes: List[str] = []

    lag_edges, lag_undec = _extract_lag_edges_for_result(method_res, is_static)
    use_lagged = (not is_static) and (lag_edges is not None)

    if use_lagged and lag_edges is not None:
        all_lags = [l for ls in lag_edges.values() for l in ls]
        tau_max = max(3, min(max_tau_cap, max(all_lags) if all_lags else 3))
        nodes: List[Tuple[int, int]] = [(i, -tau) for tau in range(tau_max + 1) for i in range(n)]
        def_edges: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()

        # Allow own-variable autoregressive persistence up to tau_max so tests check
        # cross-variable causal structure rather than exogenous AR order (e.g. step inputs)
        for i in range(n):
            for s in range(-tau_max + 1, 1):
                for k in range(1, s + tau_max + 1):
                    def_edges.add(((i, s - k), (i, s)))

        # Repeat learned cross-variable & self lagged edges across all valid time slices
        for (i, j), lags in lag_edges.items():
            for lag in lags:
                if lag < 0 or lag > tau_max:
                    continue
                for s in range(-tau_max + lag, 1):
                    if i == j and lag == 0:
                        continue
                    def_edges.add(((i, s - lag), (j, s)))

        if _has_directed_cycle(nodes, list(def_edges)):
            return CheckResult(
                check_id="implied_indep",
                title="1. Implied independences (d-separation)",
                status="NOT_TESTABLE",
                summary="Not testable: unrolled lagged graph contains a lag-0 directed cycle.",
                meaning="A cyclic graph without a valid topological order cannot be tested via DAG d-separation.",
                runtime_sec=time.perf_counter() - t0,
            )

        topo = _topological_order(nodes, list(def_edges))
        topo_rank = {nd: k for k, nd in enumerate(topo)}

        parents: Dict[Any, Set[Any]] = {nd: set() for nd in nodes}
        children: Dict[Any, Set[Any]] = {nd: set() for nd in nodes}
        for u, v in def_edges:
            parents[v].add(u)
            children[u].add(v)

        # Conservative handling of undecided marks: add in BOTH directions
        n_undec_applied = 0
        for i, j, tau in lag_undec:
            if tau > tau_max:
                continue
            for s in range(-tau_max + tau, 1):
                u_nd, v_nd = (i, s - tau), (j, s)
                if u_nd == v_nd:
                    continue
                parents[v_nd].add(u_nd)
                children[u_nd].add(v_nd)
                parents[u_nd].add(v_nd)
                children[v_nd].add(u_nd)
                n_undec_applied += 1
        if n_undec_applied > 0:
            notes.append(
                f"Undecided marks ({len(lag_undec)}) were treated conservatively as edges in both directions "
                "(fewer implied independences, preventing false FAILs)."
            )

        # Build aligned lagged data matrix X_lag for columns matching `nodes`
        X_raw = df_obs[vars_list].to_numpy(dtype=float)
        T_len = X_raw.shape[0]
        eff_T = T_len - tau_max
        col_map: Dict[Tuple[int, int], int] = {}
        cols_arr = []
        for col_idx, (vi, neg_tau) in enumerate(nodes):
            tau = -neg_tau
            col_map[(vi, neg_tau)] = col_idx
            cols_arr.append(X_raw[tau_max - tau : T_len - tau, vi])
        X_mat = np.column_stack(cols_arr)

        def _fmt_node(nd: Tuple[int, int]) -> str:
            vi, neg_tau = nd
            return f"{vars_list[vi]}[t]" if neg_tau == 0 else f"{vars_list[vi]}[t{neg_tau}]"

        # Candidate cross-variable non-adjacent pairs targeting slice t=0
        candidate_pairs: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                for tau in range(tau_max + 1):
                    if tau == 0 and i > j:
                        continue
                    a_nd, b_nd = (i, -tau), (j, 0)
                    if b_nd in children[a_nd] or a_nd in children[b_nd]:
                        continue
                    candidate_pairs.append((a_nd, b_nd))
        notes.append(f"Tested on unrolled lagged DAG up to tau_max = {tau_max} ({eff_T} aligned samples).")
    else:
        # Summary / static graph without lag information
        nodes_s = list(range(n))
        adj = (np.asarray(method_res.adj, dtype=int) > 0).astype(int)
        und = (np.asarray(method_res.undecided, dtype=int) > 0).astype(int)
        np.fill_diagonal(adj, 0)
        np.fill_diagonal(und, 0)

        def_edges_s = [(i, j) for i in range(n) for j in range(n) if i != j and adj[i, j] == 1 and und[i, j] == 0]
        if _has_directed_cycle(nodes_s, def_edges_s):
            return CheckResult(
                check_id="implied_indep",
                title="1. Implied independences (d-separation)",
                status="NOT_TESTABLE",
                summary="Not testable: cyclic summary graph without lags.",
                meaning=(
                    "Not testable: cyclic summary graph without lags — removing arrows would create "
                    "independences the graph does not claim."
                ),
                runtime_sec=time.perf_counter() - t0,
                metrics={"tested": 0, "violated": 0},
            )

        topo = _topological_order(nodes_s, def_edges_s)
        topo_rank = {nd: k for k, nd in enumerate(topo)}
        parents = {nd: set() for nd in nodes_s}
        children = {nd: set() for nd in nodes_s}
        for u, v in def_edges_s:
            parents[v].add(u)
            children[u].add(v)

        und_pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if und[i, j] == 1 or und[j, i] == 1]
        for i, j in und_pairs:
            parents[j].add(i)
            children[i].add(j)
            parents[i].add(j)
            children[j].add(i)
        if und_pairs:
            notes.append(
                f"Undecided marks ({len(und_pairs)} pairs) were treated conservatively as edges in both directions "
                "(fewer implied independences, preventing false FAILs)."
            )

        X_mat = df_obs[vars_list].to_numpy(dtype=float)
        col_map = {i: i for i in nodes_s}

        def _fmt_node(nd: int) -> str:
            return vars_list[nd]

        candidate_pairs = [
            (i, j)
            for i in range(n)
            for j in range(i + 1, n)
            if j not in children[i] and i not in children[j]
        ]

    # For each non-adjacent pair, find a separating set Z verified by Bayes-Ball
    tests: List[Tuple[Any, Any, List[Any], float, float]] = []
    for a_nd, b_nd in candidate_pairs:
        later, earlier = (b_nd, a_nd) if topo_rank[b_nd] >= topo_rank[a_nd] else (a_nd, b_nd)
        z_cand = set(parents[later]) - {a_nd, b_nd}
        if not _d_separated(a_nd, b_nd, z_cand, parents, children):
            # Try union of parents (still conservative if undecided marks open a path)
            z_cand = (set(parents[a_nd]) | set(parents[b_nd])) - {a_nd, b_nd}
            if not _d_separated(a_nd, b_nd, z_cand, parents, children):
                continue

        z_list = sorted(z_cand, key=lambda x: str(x))
        r, pval = _partial_corr_fisher_z(
            X_mat, col_map[a_nd], col_map[b_nd], [col_map[z] for z in z_list]
        )
        tests.append((a_nd, b_nd, z_list, r, pval))

    dt = time.perf_counter() - t0
    if not tests:
        return CheckResult(
            check_id="implied_indep",
            title="1. Implied independences (d-separation)",
            status="WARN",
            summary="0 testable implied independences (graph is complete or fully connected via undecided marks).",
            meaning="A dense/complete graph makes no conditional independence claims, so data cannot falsify it.",
            runtime_sec=dt,
            metrics={"tested": 0, "violated": 0, "violation_rate": 0.0},
            notes=notes,
        )

    pvals = [t[4] for t in tests]
    reject, qvals, _, _ = multipletests(pvals, alpha=alpha, method="fdr_bh")

    rows: List[Dict[str, Any]] = []
    for (a_nd, b_nd, z_list, r, pval), rej, qv in zip(tests, reject, qvals):
        z_str = ", ".join(_fmt_node(z) for z in z_list) if z_list else "∅"
        rows.append(
            {
                "Implied independence": f"{_fmt_node(a_nd)} ⊥ {_fmt_node(b_nd)} | {{{z_str}}}",
                "ParCorr r": round(r, 4),
                "p-value": round(pval, 6),
                "BH q-value": round(float(qv), 6),
                "Violated?": "YES" if rej else "no",
            }
        )
    det_df = pd.DataFrame(rows).sort_values(by=["Violated?", "BH q-value", "ParCorr r"], ascending=[False, True, True]).reset_index(drop=True)
    # Sort worst violations first (smallest q-value, largest |r|)
    det_df["_abs_r"] = det_df["ParCorr r"].abs()
    det_df = det_df.sort_values(by=["BH q-value", "_abs_r"], ascending=[True, False]).drop(columns=["_abs_r"]).reset_index(drop=True)

    n_tested = len(tests)
    n_viol = int(np.sum(reject))
    v_rate = n_viol / float(n_tested)
    # With thousands of samples even tiny dependences are "significant", so the share of violations
    # alone is not enough: one STRONG violation (|r| >= 0.2) almost always means a missing arrow
    # (e.g. Granger cannot draw the same-time sensor link T -> y), and must not be reported as a mild WARN.
    strong_r = 0.2
    n_strong = int(sum(1 for (_, _, _, r, _), rej in zip(tests, reject) if rej and abs(r) >= strong_r))

    if n_viol == 0:
        status = "PASS"
    elif n_strong > 0:
        status = "FAIL"
    elif v_rate <= 0.10 or n_viol == 1:
        status = "WARN"
    else:
        status = "FAIL"

    worst_txt = ""
    if n_viol > 0:
        top_w = det_df.iloc[0]
        worst_txt = f" Worst: `{top_w['Implied independence']}` (r={top_w['ParCorr r']:+.2f}, q={top_w['BH q-value']:.4g})."

    return CheckResult(
        check_id="implied_indep",
        title="1. Implied independences (d-separation)",
        status=status,
        summary=(
            f"{n_viol} / {n_tested} implied independences violated ({fmt_pct(v_rate)} at BH-FDR α={alpha}); "
            f"{n_strong} strongly (|r| ≥ {strong_r}), which usually means a missing arrow.{worst_txt}"
        ),
        meaning="A correct causal graph's implied conditional independences should hold in the data.",
        runtime_sec=dt,
        metrics={"tested": n_tested, "violated": n_viol, "violation_rate": v_rate, "strong_violations": n_strong},
        details_df=det_df,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# Check 2 — Placebo Fake Intervention Times (Event Study only)
# ---------------------------------------------------------------------------
def check_placebo_fake_times(
    sim_res: SimResult,
    method_res: MethodResult,
    interv_data: Optional[Dict[str, Any]] = None,
) -> CheckResult:
    """Rerun Event study with random fake intervention times on calm runs; arrows should vanish."""
    t0 = time.perf_counter()
    m_name = method_res.name
    if not m_name.startswith("Event study"):
        return CheckResult(
            check_id="placebo_times",
            title="2. Placebo (fake intervention times)",
            status="NOT_APPLICABLE",
            summary="Applies only to Event study (intervention) methods.",
            meaning="Fake-time placebo testing checks whether an event-study detector triggers on calm, unstepped windows.",
            runtime_sec=time.perf_counter() - t0,
        )

    cfg = METHOD_CONFIG.get(m_name, METHOD_CONFIG["Event study (placebo)"])
    bw = int(cfg["before_win"])
    as_ = int(cfg["after_start"])
    ae = int(cfg["after_end"])
    alpha = float(cfg["fdr_alpha"])
    vars_list = list(method_res.variables)
    rng = np.random.default_rng(int(sim_res.switches.seed) + 91000)

    if sim_res.meta.get("source") == "csv":
        # Real CSV: split calm windows (> full_win from any logged event) into fake-step vs reference calm
        full_win = bw + ae
        N = len(sim_res.data_obs)
        events = sim_res.meta.get("csv_events") or []
        all_ev = [int(e["index"]) for e in events]
        calm_all = [t for t in range(bw, N - ae) if all(abs(t - ev_t) > full_win for ev_t in all_ev)]
        if len(calm_all) < 10:
            return CheckResult(
                check_id="placebo_times",
                title="2. Placebo (fake intervention times)",
                status="NOT_TESTABLE",
                summary=f"Only {len(calm_all)} calm positions available in CSV (need >= 10).",
                meaning="Needs at least 10 calm windows far from logged events to test fake intervention times.",
                runtime_sec=time.perf_counter() - t0,
            )
        tested_vars = method_res.extra.get("tested_vars") or vars_list
        n_pool = min(len(calm_all), 60)
        pool = [calm_all[int(k)] for k in np.sort(rng.choice(len(calm_all), size=n_pool, replace=False))]
        half = n_pool // 2
        pairs: List[Tuple[str, str]] = []
        pvals: List[float] = []
        diffs: List[float] = []
        for src in tested_vars:
            if src not in vars_list:
                continue
            perm = rng.permutation(n_pool)
            fake_t = [pool[int(k)] for k in perm[:half]]
            ref_t = [pool[int(k)] for k in perm[half:]]
            for dst in vars_list:
                if src == dst:
                    continue
                arr = sim_res.data_obs[dst].to_numpy(dtype=float)
                a_f = np.asarray([_window_shift(arr, tc, bw, as_, ae) for tc in fake_t], dtype=float)
                a_r = np.asarray([_window_shift(arr, tc, bw, as_, ae) for tc in ref_t], dtype=float)
                _, pv = stats.ttest_ind(a_f, a_r, equal_var=False)
                pairs.append((src, dst))
                pvals.append(float(pv) if np.isfinite(pv) else 1.0)
                diffs.append(float(np.mean(a_f) - np.mean(a_r)))
    else:
        iv = interv_data or method_res.extra.get("interv_data")
        if iv is None:
            from methods.event_study import _ensure_full_interventions
            iv = _ensure_full_interventions(sim_res.switches)

        placebos = iv.get("placebos", [])
        if len(placebos) < 10:
            return CheckResult(
                check_id="placebo_times",
                title="2. Placebo (fake intervention times)",
                status="NOT_TESTABLE",
                summary="Too few calm placebo runs available to split for fake-time test.",
                meaning="Needs at least 10 calm runs to form fake-intervention vs reference placebo groups.",
                runtime_sec=time.perf_counter() - t0,
            )

        # Split calm placebo runs into fake-stepped vs reference calm with fresh random fake times
        n_p = len(placebos)
        half = n_p // 2
        tested_vars = method_res.extra.get("tested_vars", vars_list)

        pairs = []
        pvals = []
        diffs = []

        for src in tested_vars:
            if src not in vars_list:
                continue
            perm = rng.permutation(n_p)
            fake_grp = [placebos[int(k)] for k in perm[:half]]
            ref_grp = [placebos[int(k)] for k in perm[half:]]
            for dst in vars_list:
                if src == dst:
                    continue
                s_fake = []
                for r in fake_grp:
                    arr = r["data_obs"][dst].to_numpy(dtype=float)
                    t_fake = int(rng.integers(bw + 5, max(bw + 6, len(arr) - ae - 5)))
                    s_fake.append(_window_shift(arr, t_fake, bw, as_, ae))
                s_ref = []
                for r in ref_grp:
                    arr = r["data_obs"][dst].to_numpy(dtype=float)
                    t_ref = int(rng.integers(bw + 5, max(bw + 6, len(arr) - ae - 5)))
                    s_ref.append(_window_shift(arr, t_ref, bw, as_, ae))
                a_f = np.asarray(s_fake, dtype=float)
                a_r = np.asarray(s_ref, dtype=float)
                _, pv = stats.ttest_ind(a_f, a_r, equal_var=False)
                pairs.append((src, dst))
                pvals.append(float(pv) if np.isfinite(pv) else 1.0)
                diffs.append(float(np.mean(a_f) - np.mean(a_r)))

    reject, qvals, _, _ = multipletests(pvals, alpha=alpha, method="fdr_bh") if pairs else ([], [], 0, 0)
    surviving = [f"{s} → {d}" for (s, d), rj in zip(pairs, reject) if rj]
    n_surv = len(surviving)
    n_tot = len(pairs)
    rate = n_surv / float(max(1, n_tot))

    if n_surv == 0 or rate <= 0.05:
        status = "PASS"
    elif rate <= 0.15:
        status = "WARN"
    else:
        status = "FAIL"

    det_df = pd.DataFrame(
        [
            {"Pair": f"{s} → {d}", "Fake shift diff": round(dfv, 4), "p-value": round(pv, 5), "BH q-value": round(float(qv), 5), "Survived?": "YES" if rj else "no"}
            for (s, d), dfv, pv, qv, rj in zip(pairs, diffs, pvals, qvals, reject)
        ]
    ).sort_values("BH q-value").reset_index(drop=True)

    dt = time.perf_counter() - t0
    return CheckResult(
        check_id="placebo_times",
        title="2. Placebo (fake intervention times)",
        status=status,
        summary=f"{n_surv} / {n_tot} arrows survived under random fake step times ({fmt_pct(rate)} vs nominal {fmt_pct(alpha)} FDR).",
        meaning="With fake step times where no intervention occurred, almost all detected arrows should disappear.",
        runtime_sec=dt,
        metrics={"surviving": n_surv, "tested": n_tot, "surviving_rate": rate, "surviving_arrows": surviving},
        details_df=det_df,
    )


# ---------------------------------------------------------------------------
# Check 3 — Random Fake Cause
# ---------------------------------------------------------------------------
def _make_fake_columns(N: int, is_static: bool, seed: int) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(int(seed) + 55000)
    cols: Dict[str, np.ndarray] = {"noise_iid": rng.normal(0.0, 1.0, size=N)}
    if not is_static:
        z = np.zeros(N, dtype=float)
        eps = rng.normal(0.0, 1.0, size=N)
        for t in range(1, N):
            z[t] = 0.95 * z[t - 1] + eps[t]
        z_std = float(np.std(z))
        cols["noise_drift"] = z / max(z_std, 1e-9)
    return cols


def check_random_fake_cause(
    sim_res: SimResult,
    method_res: MethodResult,
    interv_data: Optional[Dict[str, Any]] = None,
) -> CheckResult:
    """Add pure noise (and slow drifting noise for TS) and rerun; any link to it is false."""
    t0 = time.perf_counter()
    m_name = method_res.name
    sw = sim_res.switches
    df_aug = sim_res.data_obs.copy()
    fake_cols = _make_fake_columns(len(df_aug), sw.static, int(sw.seed))
    fake_names = list(fake_cols.keys())
    for k, arr in fake_cols.items():
        df_aug[k] = arr

    aug_sim = SimResult(
        data_full=df_aug,
        data_obs=df_aug,
        truth=sim_res.truth,
        switches=sw,
        meta=dict(sim_res.meta),
    )

    aug_iv = None
    if m_name.startswith("Event study") and sim_res.meta.get("source") != "csv":
        iv = interv_data or method_res.extra.get("interv_data")
        if iv is None:
            from methods.event_study import _ensure_full_interventions
            iv = _ensure_full_interventions(sw)
        # Attach independent fake columns to every stepped, twin, and placebo run
        rng_iv = np.random.default_rng(int(sw.seed) + 55123)
        by_t_aug: Dict[str, List[Dict[str, Any]]] = {}
        for tgt, runs in iv["by_target"].items():
            new_runs = []
            for idx_r, r in enumerate(runs):
                L = len(r["stepped_obs"])
                fc = _make_fake_columns(L, False, int(rng_iv.integers(1, 2**30)))
                st_o = r["stepped_obs"].copy()
                tw_o = r["twin_obs"].copy()
                for fk, arr in fc.items():
                    st_o[fk] = arr
                    tw_o[fk] = arr  # same twin noise -> exact zero difference on twin
                new_runs.append({**r, "stepped_obs": st_o, "twin_obs": tw_o})
            by_t_aug[tgt] = new_runs
        pla_aug = []
        for p in iv["placebos"]:
            L = len(p["data_obs"])
            fc = _make_fake_columns(L, False, int(rng_iv.integers(1, 2**30)))
            po = p["data_obs"].copy()
            for fk, arr in fc.items():
                po[fk] = arr
            pla_aug.append({**p, "data_obs": po})
        aug_iv = {
            **iv,
            "by_target": by_t_aug,
            "placebos": pla_aug,
            "observed_vars": list(iv["observed_vars"]) + fake_names,
        }

    # For FCI on Step 3b/3b-strong, pass use_static_analogue_for_fci_3b=False so our augmented df is used!
    aug_res = run_method(
        m_name,
        aug_sim,
        interv_data=aug_iv,
        use_static_analogue_for_fci_3b=False,
    )
    dt = time.perf_counter() - t0
    if aug_res.status != "done":
        return CheckResult(
            check_id="fake_cause",
            title="3. Random fake cause",
            status="NOT_TESTABLE",
            summary=f"Method did not complete on augmented data ({aug_res.notes}).",
            meaning="Any arrow into or out of an independent random column is a guaranteed false positive.",
            runtime_sec=dt,
        )

    v_aug = list(aug_res.variables)
    fake_set = set(fake_names)
    false_arrows: List[Dict[str, Any]] = []
    undec_arrows: List[str] = []
    for i, src in enumerate(v_aug):
        for j, dst in enumerate(v_aug):
            if i == j:
                continue
            if (src in fake_set) or (dst in fake_set):
                if aug_res.undecided[i, j] > 0:
                    undec_arrows.append(f"{src} — {dst}")
                elif aug_res.adj[i, j] == 1:
                    false_arrows.append(
                        {
                            "False arrow": f"{src} → {dst}",
                            "Fake column": src if src in fake_set else dst,
                            "Direction": "from fake" if src in fake_set else "into fake",
                        }
                    )

    n_false = len(false_arrows)
    n_iid_false = sum(1 for r in false_arrows if r["Fake column"] == "noise_iid")
    if n_false == 0:
        status = "PASS"
    elif n_false == 1 and n_iid_false == 0:
        status = "WARN"
    else:
        status = "FAIL"

    added_txt = ", ".join(f"`{f}`" for f in fake_names)
    arr_preview = ", ".join(r["False arrow"] for r in false_arrows[:6])
    extra_txt = f" ({arr_preview}{'...' if n_false > 6 else ''})" if n_false > 0 else ""

    return CheckResult(
        check_id="fake_cause",
        title="3. Random fake cause",
        status=status,
        summary=f"{n_false} false arrow(s) connected to {added_txt}{extra_txt}.",
        meaning="Any arrow from or into an independent noise column is a guaranteed false positive.",
        runtime_sec=dt,
        metrics={
            "n_false_arrows": n_false,
            "n_iid_false": n_iid_false,
            "n_undecided_fake": len(undec_arrows),
            "fake_columns": fake_names,
        },
        details_df=pd.DataFrame(false_arrows) if false_arrows else None,
        notes=[f"{len(undec_arrows)} undecided mark(s) touched a fake column."] if undec_arrows else [],
    )


# ---------------------------------------------------------------------------
# Check 4 — Data Subsets (Half-Split Agreement)
# ---------------------------------------------------------------------------
def check_data_subsets(
    sim_res: SimResult,
    method_res: MethodResult,
    interv_data: Optional[Dict[str, Any]] = None,
) -> CheckResult:
    """Split data into two halves, rerun method on each, and compute Jaccard agreement."""
    t0 = time.perf_counter()
    m_name = method_res.name
    sw = sim_res.switches
    df_obs = sim_res.data_obs
    N = len(df_obs)

    if m_name.startswith("Event study"):
        if sim_res.meta.get("source") == "csv":
            from csv_loader import run_csv_event_study
            events = sim_res.meta.get("csv_events") or []
            by_v: Dict[str, List[Dict[str, Any]]] = {}
            for e in events:
                by_v.setdefault(str(e["variable"]), []).append(e)
            ev1, ev2 = [], []
            for v_k, lst in by_v.items():
                if len(lst) >= 6:
                    mid_e = len(lst) // 2
                    ev1.extend(lst[:mid_e])
                    ev2.extend(lst[mid_e:])
            if not ev1 or not ev2:
                return CheckResult(
                    check_id="data_subsets",
                    title="4. Data subsets (half-split)",
                    status="NOT_TESTABLE",
                    summary="Need at least 6 logged events for a variable to split into two halves.",
                    meaning="Half-split agreement compares arrows detected in the first vs second half of logged events.",
                    runtime_sec=time.perf_counter() - t0,
                )
            r1 = run_csv_event_study(df_obs, ev1, method_name=m_name, min_events=3, seed=int(sw.seed))
            r2 = run_csv_event_study(df_obs, ev2, method_name=m_name, min_events=3, seed=int(sw.seed) + 1)
            split_desc = "first vs second half of logged CSV events"
        else:
            iv = interv_data or method_res.extra.get("interv_data")
            if iv is None:
                from methods.event_study import _ensure_full_interventions
                iv = _ensure_full_interventions(sw)
            iv1 = {
                **iv,
                "by_target": {k: v[: len(v) // 2] for k, v in iv["by_target"].items()},
                "placebos": iv["placebos"][: len(iv["placebos"]) // 2],
            }
            iv2 = {
                **iv,
                "by_target": {k: v[len(v) // 2 :] for k, v in iv["by_target"].items()},
                "placebos": iv["placebos"][len(iv["placebos"]) // 2 :],
            }
            r1 = run_method(m_name, sim_res, interv_data=iv1)
            r2 = run_method(m_name, sim_res, interv_data=iv2)
            split_desc = "first vs second half of intervention repeats"
    else:
        if sw.static:
            rng = np.random.default_rng(int(sw.seed) + 66000)
            perm = rng.permutation(N)
            df1 = df_obs.iloc[perm[: N // 2]].reset_index(drop=True)
            df2 = df_obs.iloc[perm[N // 2 :]].reset_index(drop=True)
            split_desc = "random 50/50 i.i.d. halves"
        else:
            df1 = df_obs.iloc[: N // 2].reset_index(drop=True)
            df2 = df_obs.iloc[N // 2 :].reset_index(drop=True)
            split_desc = "first half vs second half (chronological)"
        s1 = SimResult(data_full=df1, data_obs=df1, truth=sim_res.truth, switches=sw, meta=dict(sim_res.meta))
        s2 = SimResult(data_full=df2, data_obs=df2, truth=sim_res.truth, switches=sw, meta=dict(sim_res.meta))
        r1 = run_method(m_name, s1, use_static_analogue_for_fci_3b=False)
        r2 = run_method(m_name, s2, use_static_analogue_for_fci_3b=False)

    dt = time.perf_counter() - t0
    if r1.status != "done" or r2.status != "done":
        return CheckResult(
            check_id="data_subsets",
            title="4. Data subsets (half-split)",
            status="NOT_TESTABLE",
            summary=f"Half-split failed to run ({r1.status}, {r2.status}).",
            meaning="A reliable causal graph should stay consistent across two halves of the dataset.",
            runtime_sec=dt,
        )

    vs = list(r1.variables)
    e1 = {
        (vs[i], vs[j])
        for i in range(len(vs))
        for j in range(len(vs))
        if i != j and r1.adj[i, j] == 1 and r1.undecided[i, j] == 0
    }
    e2 = {
        (vs[i], vs[j])
        for i in range(len(vs))
        for j in range(len(vs))
        if i != j and r2.adj[i, j] == 1 and r2.undecided[i, j] == 0
    }
    inter = e1 & e2
    union = e1 | e2
    jaccard = (len(inter) / float(len(union))) if union else 1.0
    only1 = sorted(e1 - e2)
    only2 = sorted(e2 - e1)

    if jaccard >= 0.75:
        status = "PASS"
    elif jaccard >= 0.45:
        status = "WARN"
    else:
        status = "FAIL"

    rows = (
        [{"Arrow": f"{s} → {d}", "Presence": "Both halves"} for s, d in sorted(inter)]
        + [{"Arrow": f"{s} → {d}", "Presence": "Only Half 1"} for s, d in only1]
        + [{"Arrow": f"{s} → {d}", "Presence": "Only Half 2"} for s, d in only2]
    )

    return CheckResult(
        check_id="data_subsets",
        title="4. Data subsets (half-split)",
        status=status,
        summary=(
            f"Jaccard agreement = **{jaccard:.2f}** ({split_desc}): "
            f"{len(inter)} shared, {len(only1)} only in Half 1, {len(only2)} only in Half 2."
        ),
        meaning="Stable causal arrows should appear in both halves; one-half-only arrows signal fragility or non-stationarity.",
        runtime_sec=dt,
        metrics={
            "jaccard": jaccard,
            "shared": len(inter),
            "only_half1": [f"{s} → {d}" for s, d in only1],
            "only_half2": [f"{s} → {d}" for s, d in only2],
        },
        details_df=pd.DataFrame(rows) if rows else None,
    )


# ---------------------------------------------------------------------------
# Check 5 — Shuffle Null Test (Circular Shift / Permutation)
# ---------------------------------------------------------------------------
def check_shuffle_null(
    sim_res: SimResult,
    method_res: MethodResult,
    interv_data: Optional[Dict[str, Any]] = None,
) -> CheckResult:
    """Break all cross-variable links (circular shift for TS, permutation for i.i.d.) and rerun."""
    t0 = time.perf_counter()
    m_name = method_res.name
    sw = sim_res.switches
    df_obs = sim_res.data_obs
    N = len(df_obs)
    vars_list = list(df_obs.columns)
    rng = np.random.default_rng(int(sw.seed) + 77000)

    if m_name.startswith("Event study") and sim_res.meta.get("source") != "csv":
        iv = interv_data or method_res.extra.get("interv_data")
        if iv is None:
            from methods.event_study import _ensure_full_interventions
            iv = _ensure_full_interventions(sw)
        # Circularly shift each stepped column independently to sever step alignment
        by_t_shuf: Dict[str, List[Dict[str, Any]]] = {}
        for tgt, runs in iv["by_target"].items():
            s_runs = []
            for r in runs:
                st_s = r["stepped_obs"].copy()
                L = len(st_s)
                for c_idx, col in enumerate(st_s.columns):
                    sh = int(rng.integers(max(1, L // 5), max(2, 4 * L // 5)))
                    st_s[col] = np.roll(st_s[col].to_numpy(dtype=float), sh)
                s_runs.append({**r, "stepped_obs": st_s})
            by_t_shuf[tgt] = s_runs
        iv_shuf = {**iv, "by_target": by_t_shuf}
        shuf_res = run_method(m_name, sim_res, interv_data=iv_shuf)
        how = "independent circular shifts on stepped runs"
    else:
        df_shuf = pd.DataFrame(index=df_obs.index)
        if sw.static:
            for col in vars_list:
                arr = df_obs[col].to_numpy(dtype=float)
                df_shuf[col] = arr[rng.permutation(N)]
            how = "independent row permutations per column (i.i.d.)"
        else:
            # Spread circular shifts evenly + jitter so no two columns stay close in lag
            n_cols = len(vars_list)
            base_stride = max(25, N // max(n_cols + 1, 2))
            for idx_c, col in enumerate(vars_list):
                arr = df_obs[col].to_numpy(dtype=float)
                jitter = int(rng.integers(-max(1, base_stride // 6), max(2, base_stride // 6)))
                shift = (idx_c * base_stride + jitter) % max(1, N)
                df_shuf[col] = np.roll(arr, shift)
            how = "independent circular shifts per column (preserves autocorrelation)"
        sim_shuf = SimResult(data_full=df_shuf, data_obs=df_shuf, truth=sim_res.truth, switches=sw, meta=dict(sim_res.meta))
        shuf_res = run_method(m_name, sim_shuf, use_static_analogue_for_fci_3b=False)

    dt = time.perf_counter() - t0
    if shuf_res.status != "done":
        return CheckResult(
            check_id="shuffle_null",
            title="5. Shuffle test (null graph)",
            status="NOT_TESTABLE",
            summary=f"Method failed on shuffled null data ({shuf_res.notes}).",
            meaning="Once cross-variable links are broken, a well-calibrated method should find (almost) no arrows.",
            runtime_sec=dt,
        )

    vs = list(shuf_res.variables)
    found_arrows = [
        f"{vs[i]} → {vs[j]}"
        for i in range(len(vs))
        for j in range(len(vs))
        if i != j and shuf_res.adj[i, j] == 1 and shuf_res.undecided[i, j] == 0
    ]
    n_found = len(found_arrows)
    n_possible = max(1, len(vs) * (len(vs) - 1))

    if n_found == 0:
        status = "PASS"
    elif n_found <= 2 and (n_found / n_possible) <= 0.08:
        status = "WARN"
    else:
        status = "FAIL"

    det_df = pd.DataFrame({"Spurious null arrow": found_arrows}) if found_arrows else None
    return CheckResult(
        check_id="shuffle_null",
        title="5. Shuffle test (null graph)",
        status=status,
        summary=f"{n_found} / {n_possible} arrows found after destroying cross-variable links ({how}).",
        meaning="With all real cross-variable links destroyed, a calibrated method should return an empty (or near-empty) graph.",
        runtime_sec=dt,
        metrics={"n_found": n_found, "n_possible": n_possible, "arrows": found_arrows},
        details_df=det_df,
    )


# ---------------------------------------------------------------------------
# Check 6 — Against Truth (Simulator / Known Truth Only)
# ---------------------------------------------------------------------------
def check_against_truth(
    sim_res: SimResult,
    method_res: MethodResult,
    has_truth: bool = True,
) -> CheckResult:
    """Compare against ground truth (clearly labelled simulator-only)."""
    t0 = time.perf_counter()
    if not has_truth:
        return CheckResult(
            check_id="against_truth",
            title="6. Against truth (simulator only)",
            status="NOT_APPLICABLE",
            summary="No ground-truth graph provided for this CSV workspace.",
            meaning="Ground-truth scoring is only possible in a simulator or when a true graph is supplied.",
            runtime_sec=time.perf_counter() - t0,
        )

    sc = score_graph(method_res.adj, sim_res.truth, method_res.undecided)
    n_obs = len(sim_res.truth.observed_vars)
    all_adj = np.ones((n_obs, n_obs), dtype=int)
    np.fill_diagonal(all_adj, 0)
    sc_all = score_graph(all_adj, sim_res.truth)

    if sc.f1_strict >= 0.75 and sc.f1_strict > sc_all.f1_strict + 0.10:
        status = "PASS"
    elif sc.f1_strict >= 0.45 and sc.f1_strict > sc_all.f1_strict:
        status = "WARN"
    else:
        status = "FAIL"

    det_df = pd.DataFrame(
        [
            {
                "Metric": "Method (" + method_res.name + ")",
                "F1 strict": fmt_score(sc.f1_strict),
                "F1 lenient": fmt_score(sc.f1_lenient),
                "Ancestral F1": fmt_score(sc.ancestral_f1),
                "SHD": sc.shd,
                "Found / Wrong / Chain / Missed / Undec": f"{sc.found} / {sc.wrong} / {sc.chain} / {sc.missed} / {sc.undecided}",
            },
            {
                "Metric": "Baseline: all",
                "F1 strict": fmt_score(sc_all.f1_strict),
                "F1 lenient": fmt_score(sc_all.f1_lenient),
                "Ancestral F1": fmt_score(sc_all.ancestral_f1),
                "SHD": sc_all.shd,
                "Found / Wrong / Chain / Missed / Undec": f"{sc_all.found} / {sc_all.wrong} / {sc_all.chain} / {sc_all.missed} / 0",
            },
            {
                "Metric": "Baseline: empty",
                "F1 strict": "0.00",
                "F1 lenient": "0.00",
                "Ancestral F1": "0.00",
                "SHD": sc.n_true_direct,
                "Found / Wrong / Chain / Missed / Undec": f"0 / 0 / 0 / {sc.n_true_direct} / 0",
            },
        ]
    )

    return CheckResult(
        check_id="against_truth",
        title="6. Against truth (only possible in a simulator)",
        status=status,
        summary=(
            f"F1 strict = **{fmt_score(sc.f1_strict)}** (lenient {fmt_score(sc.f1_lenient)}, SHD {sc.shd}; "
            f"F={sc.found}, W={sc.wrong}, C={sc.chain}, M={sc.missed}) vs Baseline: all F1 = {fmt_score(sc_all.f1_strict)}."
        ),
        meaning="Only possible in a simulator (or with a known ground truth): directly measures recovery of the true equations.",
        runtime_sec=time.perf_counter() - t0,
        metrics=sc.to_dict(),
        details_df=det_df,
    )


ALL_CHECK_IDS: List[str] = [
    "implied_indep",
    "placebo_times",
    "fake_cause",
    "data_subsets",
    "shuffle_null",
    "against_truth",
]


def run_verification_check(
    check_id: str,
    sim_res: SimResult,
    method_res: MethodResult,
    *,
    interv_data: Optional[Dict[str, Any]] = None,
    has_truth: bool = True,
) -> CheckResult:
    """Dispatch a single RR3 verification check by ID."""
    if check_id == "implied_indep":
        return check_implied_independences(sim_res, method_res)
    if check_id == "placebo_times":
        return check_placebo_fake_times(sim_res, method_res, interv_data=interv_data)
    if check_id == "fake_cause":
        return check_random_fake_cause(sim_res, method_res, interv_data=interv_data)
    if check_id == "data_subsets":
        return check_data_subsets(sim_res, method_res, interv_data=interv_data)
    if check_id == "shuffle_null":
        return check_shuffle_null(sim_res, method_res, interv_data=interv_data)
    if check_id == "against_truth":
        return check_against_truth(sim_res, method_res, has_truth=has_truth)
    raise ValueError(f"Unknown verification check: {check_id!r}")
