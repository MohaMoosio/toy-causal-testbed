"""Step-by-step teaching tracers for the 'How it works' interactive tab.

Each tracer logs ~10-30 clean frames (flowchart stage, evolving graph, plain-language
caption, highlighted edge/conditioning set, and optional diagnostic payload) plus a
full 'all_tests' table, and verifies exact parity against the library implementation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Dict, List, Optional, Tuple
import warnings

import lingam
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.api import VAR
from tigramite import data_processing as pp
from tigramite.independence_tests.parcorr import ParCorr
from tigramite.pcmci import PCMCI

from config import METHOD_CONFIG, METHOD_DATA_TYPE, SimSwitches
from methods.event_study import _ensure_full_interventions, _target_key_for_var, _window_shift
from methods.state_space import run_kalman_tension
from methods.tigramite_methods import _parse_tigramite_graph
from simulate import SimResult


@dataclass
class TeachingFrame:
    step_num: int
    stage_idx: int
    caption: str
    adj: np.ndarray
    undecided: np.ndarray
    highlight_edge: Optional[Tuple[str, str]] = None
    highlight_kind: str = "none"  # "test" | "remove" | "keep" | "orient" | "add" | "none"
    highlight_cond: List[str] = field(default_factory=list)
    detail: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TeachingTrace:
    method_name: str
    data_type: str
    variables: List[str]
    stages: List[str]
    frames: List[TeachingFrame]
    all_tests: List[Dict[str, Any]]
    final_adj: np.ndarray
    final_undecided: np.ndarray
    parity_matches: Optional[bool] = None
    parity_note: str = ""


def _fisher_z_test(corr_mat: np.ndarray, N: int, i: int, j: int, cond: Tuple[int, ...]) -> Tuple[float, float]:
    """Exact Fisher-z partial correlation test matching causal-learn."""
    if len(cond) == 0:
        r = float(corr_mat[i, j])
    else:
        idx = [i, j] + list(cond)
        sub = corr_mat[np.ix_(idx, idx)]
        prec = np.linalg.pinv(sub)
        denom = np.sqrt(max(prec[0, 0] * prec[1, 1], 1e-18))
        r = float(-prec[0, 1] / denom)
    r = float(np.clip(r, -0.9999999, 0.9999999))
    z = 0.5 * np.log((1.0 + r) / (1.0 - r)) * np.sqrt(max(1, N - len(cond) - 3))
    p = float(2.0 * stats.norm.sf(abs(z)))
    return r, p


def _flatten_sepsets(raw) -> List[Tuple[int, ...]]:
    """causal-learn stores sepsets as a list of tuples, sometimes nested one level deeper."""
    out: List[Tuple[int, ...]] = []
    for S in raw or []:
        if len(S) > 0 and isinstance(S[0], tuple):
            out.extend(tuple(int(k) for k in s) for s in S)
        else:
            out.append(tuple(int(k) for k in S))
    seen, uniq = set(), []
    for S in out:
        key = tuple(sorted(S))
        if key not in seen:
            seen.add(key)
            uniq.append(key)
    return uniq


def trace_pc(df_obs: pd.DataFrame) -> TeachingTrace:
    """Teaching PC trace built from the *library's own* intermediate results.

    Runs causal-learn's three PC phases exactly as ``causallearn.search.ConstraintBased.PC.pc``
    does with our settings (stable skeleton, uc_rule = 0, uc_priority = 2, Meek rules), and turns
    the differences between phases into animation frames. The final graph is therefore identical
    to the library result by construction; the parity check stays as a safety net.
    """
    from copy import deepcopy

    from causallearn.utils.cit import CIT
    from causallearn.utils.PCUtils import Meek, SkeletonDiscovery, UCSepset

    from methods.static_methods import _parse_causallearn_graph

    cfg = METHOD_CONFIG["PC"]
    alpha = float(cfg["alpha"])
    vars_list = list(df_obs.columns)
    n = len(vars_list)
    X = df_obs.to_numpy(dtype=float)
    N = X.shape[0]
    corr = np.corrcoef(X, rowvar=False)

    stages = [
        "1. Complete skeleton",
        "2. Prune via Fisher-z",
        "3. Orient colliders",
        "4. Meek propagation",
    ]

    cit = CIT(X, cfg["indep_test"])
    cg1 = SkeletonDiscovery.skeleton_discovery(X, alpha, cit, stable=True, show_progress=False)
    cg2 = UCSepset.uc_sepset(deepcopy(cg1), 2)
    cg3 = Meek.meek(deepcopy(cg2))

    skel = (cg1.G.graph != 0).astype(int)
    np.fill_diagonal(skel, 0)
    adj1 = np.zeros((n, n), dtype=int)
    adj2, und2 = _parse_causallearn_graph(cg2.G.graph)
    adj3, und3 = _parse_causallearn_graph(cg3.G.graph)

    frames: List[TeachingFrame] = []
    all_tests: List[Dict[str, Any]] = []
    full = np.ones((n, n), dtype=int)
    np.fill_diagonal(full, 0)
    frames.append(
        TeachingFrame(
            step_num=0,
            stage_idx=0,
            caption=f"Start with a complete undirected graph over {n} variables ({n*(n-1)//2} links).",
            adj=adj1.copy(),
            undecided=full.copy(),
        )
    )

    # Phase 1: removed pairs, grouped by the size of the separating set the library used.
    removals: List[Tuple[int, int, int, Tuple[int, ...], List[Tuple[int, ...]]]] = []
    for i in range(n):
        for j in range(i + 1, n):
            if skel[i, j] == 1:
                continue
            seps = _flatten_sepsets(cg1.sepset[i, j])
            if not seps:
                continue
            first = min(seps, key=lambda S: (len(S), S))
            removals.append((len(first), i, j, first, seps))
    removals.sort()
    current = full.copy()
    depth_seen = -1
    for depth, i, j, Z, seps in removals:
        if depth != depth_seen:
            depth_seen = depth
        r, pval = _fisher_z_test(corr, N, i, j, Z)
        cond_names = [vars_list[k] for k in Z]
        cond_str = ", ".join(cond_names) if cond_names else "∅ (marginal)"
        all_tests.append(
            {
                "Stage": f"Prune (|Z|={depth})",
                "Pair": f"{vars_list[i]} — {vars_list[j]}",
                "Conditioning set": ", ".join(cond_names) if cond_names else "∅",
                "ParCorr r": round(r, 4),
                "p-value": round(pval, 5),
                "Decision": "Remove edge",
                "Other separating sets": "; ".join(
                    "{" + ", ".join(vars_list[k] for k in S) + "}" for S in seps if S != Z
                ),
            }
        )
        current[i, j] = current[j, i] = 0
        frames.append(
            TeachingFrame(
                step_num=len(frames),
                stage_idx=1,
                caption=(
                    f"{vars_list[i]} and {vars_list[j]} are independent given {cond_str} "
                    f"(r = {r:.2f}, p = {pval:.3f} > {alpha}) → remove the line."
                ),
                adj=adj1.copy(),
                undecided=current.copy(),
                highlight_edge=(vars_list[i], vars_list[j]),
                highlight_kind="remove",
                highlight_cond=cond_names,
            )
        )
    for i in range(n):
        for j in range(i + 1, n):
            if skel[i, j] == 1:
                r0, p0 = _fisher_z_test(corr, N, i, j, ())
                all_tests.append(
                    {
                        "Stage": "Kept",
                        "Pair": f"{vars_list[i]} — {vars_list[j]}",
                        "Conditioning set": "no separating set found",
                        "ParCorr r": round(r0, 4),
                        "p-value": round(p0, 5),
                        "Decision": "Keep edge",
                        "Other separating sets": "",
                    }
                )
    frames.append(
        TeachingFrame(
            step_num=len(frames),
            stage_idx=1,
            caption=f"Skeleton done: {int(skel.sum()) // 2} lines survive every independence test.",
            adj=adj1.copy(),
            undecided=skel.copy(),
        )
    )

    # Phase 2: colliders, from the library's uc_sepset result.
    new_dir = [(i, k) for i in range(n) for k in range(n) if adj2[i, k] == 1]
    by_target: Dict[int, List[int]] = {}
    for i, k in new_dir:
        by_target.setdefault(k, []).append(i)
    adj_step = adj1.copy()
    und_step = skel.copy()
    for k, parents in sorted(by_target.items()):
        for i in parents:
            adj_step[i, k] = 1
            und_step[i, k] = und_step[k, i] = 0
        names = [vars_list[i] for i in parents]
        frames.append(
            TeachingFrame(
                step_num=len(frames),
                stage_idx=2,
                caption=(
                    f"Collider at {vars_list[k]}: {' and '.join(names)} are not adjacent and "
                    f"{vars_list[k]} is not in their separating set → orient "
                    + " → ".join([", ".join(names), vars_list[k]])
                    + "."
                ),
                adj=adj_step.copy(),
                undecided=und_step.copy(),
                highlight_edge=(names[0], vars_list[k]),
                highlight_kind="orient",
                highlight_cond=names[1:],
            )
        )
    if not by_target:
        frames.append(
            TeachingFrame(
                step_num=len(frames),
                stage_idx=2,
                caption="No unshielded collider found: nothing can be oriented from independence tests alone.",
                adj=adj2.copy(),
                undecided=und2.copy(),
            )
        )
    # Sync to the exact library state after phase 2 (covers conflict resolution).
    adj_step, und_step = adj2.copy(), und2.copy()

    # Phase 3: Meek propagation, from the library's meek result.
    meek_new = [(j, k) for j in range(n) for k in range(n) if adj3[j, k] == 1 and adj2[j, k] == 0]
    for j, k in meek_new:
        adj_step[j, k] = 1
        und_step[j, k] = und_step[k, j] = 0
        r1 = [i for i in range(n) if adj2[i, j] == 1 and skel[i, k] == 0 and i != k]
        r2 = [m for m in range(n) if adj3[j, m] == 1 and adj3[m, k] == 1]
        if r1:
            why = f"Meek R1: {vars_list[r1[0]]} → {vars_list[j]} — {vars_list[k]} and {vars_list[r1[0]]}, {vars_list[k]} not adjacent (no new collider allowed)"
        elif r2:
            why = f"Meek R2: {vars_list[j]} → {vars_list[r2[0]]} → {vars_list[k]} (no cycle allowed)"
        else:
            why = "Meek R3/R4: the only orientation that creates no new collider and no cycle"
        frames.append(
            TeachingFrame(
                step_num=len(frames),
                stage_idx=3,
                caption=f"{why} → orient {vars_list[j]} → {vars_list[k]}.",
                adj=adj_step.copy(),
                undecided=und_step.copy(),
                highlight_edge=(vars_list[j], vars_list[k]),
                highlight_kind="orient",
            )
        )

    frames.append(
        TeachingFrame(
            step_num=len(frames),
            stage_idx=3,
            caption=(
                f"Done: {int(adj3.sum())} directed arrows and {int(und3.sum()) // 2} unresolved edges "
                f"(undirected or conflicting; shown as undecided)."
            ),
            adj=adj3.copy(),
            undecided=und3.copy(),
        )
    )

    if len(frames) > 28:
        keep_idx = {0, len(frames) - 1}
        for idx, fr in enumerate(frames):
            if fr.stage_idx >= 2:
                keep_idx.add(idx)
        prune_idxs = [idx for idx, fr in enumerate(frames) if fr.stage_idx == 1]
        step = max(1, len(prune_idxs) // 14)
        keep_idx.update(prune_idxs[::step])
        keep_idx.add(prune_idxs[-1])
        frames = [frames[idx] for idx in sorted(keep_idx)]
        for k, fr in enumerate(frames):
            fr.step_num = k

    return TeachingTrace(
        method_name="PC",
        data_type=METHOD_DATA_TYPE["PC"],
        variables=vars_list,
        stages=stages,
        frames=frames,
        all_tests=all_tests,
        final_adj=adj3,
        final_undecided=und3,
    )


def trace_granger(df_obs: pd.DataFrame, focus_pair: Optional[Tuple[str, str]] = None) -> TeachingTrace:
    """Teaching multivariate Granger (VAR BIC -> restricted vs full F-test -> BH-FDR)."""
    cfg = METHOD_CONFIG["Granger"]
    vars_list = list(df_obs.columns)
    n = len(vars_list)
    stages = [
        "1. Choose VAR lag (BIC)",
        "2. Restricted vs Full F-tests",
        "3. Apply BH-FDR threshold",
    ]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = VAR(df_obs)
        order_res = model.select_order(maxlags=cfg["maxlags"])
        lag_order = max(1, min(int(order_res.selected_orders.get(cfg["ic"], 1)), cfg["maxlags"]))
        fitted = model.fit(lag_order)

    # Run all pairwise F-tests identically to run_granger_var
    pairs: List[Tuple[int, int]] = []
    pvals: List[float] = []
    fstats: List[float] = []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            tr = fitted.test_causality(caused=vars_list[j], causing=[vars_list[i]], kind="f")
            pairs.append((i, j))
            pvals.append(float(tr.pvalue) if np.isfinite(tr.pvalue) else 1.0)
            fstats.append(float(tr.test_statistic) if np.isfinite(tr.test_statistic) else 0.0)

    reject, qvals, _, _ = multipletests(pvals, alpha=cfg["alpha"], method=cfg["correction"])

    # Helper to compute restricted vs full residual series for visual inspection
    X = df_obs.to_numpy(dtype=float)
    T = X.shape[0]
    eff_T = T - lag_order
    Z_cols = [np.ones((eff_T, 1))] + [X[lag_order - lag : T - lag, :] for lag in range(1, lag_order + 1)]
    Z_full = np.hstack(Z_cols)
    Y_full = X[lag_order:, :]

    def pair_residuals(i: int, j: int) -> Tuple[np.ndarray, np.ndarray]:
        y = Y_full[:, j]
        b_f, _, _, _ = np.linalg.lstsq(Z_full, y, rcond=None)
        res_f = y - Z_full @ b_f
        drop = {1 + lag * n + i for lag in range(lag_order)}
        keep = [k for k in range(Z_full.shape[1]) if k not in drop]
        b_r, _, _, _ = np.linalg.lstsq(Z_full[:, keep], y, rcond=None)
        res_r = y - Z_full[:, keep] @ b_r
        return res_r[:200], res_f[:200]

    all_tests = []
    for (i, j), fs, pv, qv, rej in zip(pairs, fstats, pvals, qvals, reject):
        all_tests.append(
            {
                "Cause": vars_list[i],
                "Effect": vars_list[j],
                "VAR lag p": lag_order,
                "Wald F": round(fs, 2),
                "p-value": round(pv, 6),
                "BH q-value": round(qv, 6),
                "Decision": "Draw arrow" if rej else "No arrow",
            }
        )

    adj = np.zeros((n, n), dtype=int)
    undec = np.zeros((n, n), dtype=int)
    frames: List[TeachingFrame] = [
        TeachingFrame(
            step_num=0,
            stage_idx=0,
            caption=f"Fit multivariate VAR(p) with lag p = {lag_order} selected by BIC (searching 1..{cfg['maxlags']}).",
            adj=adj.copy(),
            undecided=undec.copy(),
        )
    ]

    # Build a curated sequence of ~14-20 frames: focus_pair first (if given), then significant arrows, then top non-significant
    indexed = list(zip(pairs, fstats, pvals, qvals, reject))
    ordered_show: List[Any] = []
    if focus_pair and focus_pair[0] in vars_list and focus_pair[1] in vars_list and focus_pair[0] != focus_pair[1]:
        fi, fj = vars_list.index(focus_pair[0]), vars_list.index(focus_pair[1])
        for item in indexed:
            if item[0] == (fi, fj):
                ordered_show.append(item)
                break
    sig_items = [x for x in sorted(indexed, key=lambda z: -z[1]) if x[4] and x not in ordered_show]
    nonsig_items = [x for x in sorted(indexed, key=lambda z: -z[1]) if (not x[4]) and x not in ordered_show]

    # Show up to 14 significant + 4 strongest non-significant individually, then finalize all
    for item in sig_items[:14] + nonsig_items[:4]:
        ordered_show.append(item)

    for (i, j), fs, pv, qv, rej in ordered_show:
        res_r, res_f = pair_residuals(i, j)
        if rej:
            adj[i, j] = 1
        frames.append(
            TeachingFrame(
                step_num=len(frames),
                stage_idx=1,
                caption=(
                    f"Test {vars_list[i]} → {vars_list[j]}: F = {fs:.1f}, q = {qv:.4f} "
                    f"({'residual error drops → draw arrow' if rej else 'no significant improvement → skip'})."
                ),
                adj=adj.copy(),
                undecided=undec.copy(),
                highlight_edge=(vars_list[i], vars_list[j]),
                highlight_kind="add" if rej else "test",
                detail={
                    "kind": "granger_residuals",
                    "cause": vars_list[i],
                    "effect": vars_list[j],
                    "res_restricted": res_r,
                    "res_full": res_f,
                    "mse_restricted": float(np.mean(res_r ** 2)),
                    "mse_full": float(np.mean(res_f ** 2)),
                    "f_stat": fs,
                    "q_val": qv,
                },
            )
        )

    # Final frame ensures EVERY BH-FDR rejected edge is present (exact library parity)
    final_adj = np.zeros((n, n), dtype=int)
    for (i, j), rej in zip(pairs, reject):
        if rej:
            final_adj[i, j] = 1

    frames.append(
        TeachingFrame(
            step_num=len(frames),
            stage_idx=2,
            caption=f"BH-FDR (α = {cfg['alpha']}) complete: {int(final_adj.sum())} directed arrows drawn from {len(pairs)} tests.",
            adj=final_adj.copy(),
            undecided=undec.copy(),
        )
    )

    return TeachingTrace(
        method_name="Granger",
        data_type=METHOD_DATA_TYPE["Granger"],
        variables=vars_list,
        stages=stages,
        frames=frames,
        all_tests=all_tests,
        final_adj=final_adj,
        final_undecided=undec,
    )


def trace_event_study(
    switches: SimSwitches,
    mode: str = "placebo",
    interv_data: Optional[Dict[str, Any]] = None,
) -> TeachingTrace:
    """Teaching Event Study: placebo spread -> before/after window tests -> BH-FDR."""
    name = "Event study (actuators only, placebo)" if mode == "actuators_only" else "Event study (placebo)"
    cfg = METHOD_CONFIG[name]
    bw, as_, ae, alpha = int(cfg["before_win"]), int(cfg["after_start"]), int(cfg["after_end"]), float(cfg["fdr_alpha"])

    if mode == "actuators_only" and interv_data is not None and "v_ref" in interv_data["by_target"]:
        data = interv_data
    else:
        data = _ensure_full_interventions(switches, interv_data)

    vars_list = list(data["observed_vars"])
    n = len(vars_list)
    stages = [
        "1. Placebo baseline spread",
        "2. Before/after step shifts",
        "3. Apply BH-FDR threshold",
    ]

    placebo_shifts: Dict[str, np.ndarray] = {}
    for var in vars_list:
        placebo_shifts[var] = np.asarray(
            [_window_shift(p["data_obs"][var].to_numpy(dtype=float), p["step_t"], bw, as_, ae) for p in data["placebos"]],
            dtype=float,
        )

    tested_vars = [v for v in ("v_ref", "u") if v in vars_list] if mode == "actuators_only" else list(vars_list)
    pairs: List[Tuple[int, int]] = []
    pvals: List[float] = []
    shift_records: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray, float]] = {}

    for i, src in enumerate(vars_list):
        if src not in tested_vars:
            continue
        tkey = _target_key_for_var(src, switches, data["by_target"])
        if tkey is None:
            continue
        runs = data["by_target"][tkey]
        for j, dst in enumerate(vars_list):
            if i == j:
                continue
            step_shifts = np.asarray(
                [_window_shift(r["stepped_obs"][dst].to_numpy(dtype=float), r["step_t"], bw, as_, ae) for r in runs],
                dtype=float,
            )
            pl = placebo_shifts[dst]
            mean_eff = float(np.mean(step_shifts) - np.mean(pl))
            if float(np.std(step_shifts, ddof=1)) < 1e-12 and float(np.std(pl, ddof=1)) < 1e-12:
                pv = 0.0 if abs(mean_eff) > 1e-9 else 1.0
            else:
                _, pv = stats.ttest_ind(step_shifts, pl, equal_var=False)
                pv = float(pv) if np.isfinite(pv) else 1.0
            pairs.append((i, j))
            pvals.append(pv)
            shift_records[(i, j)] = (step_shifts, pl, mean_eff)

    reject, qvals, _, _ = multipletests(pvals, alpha=alpha, method="fdr_bh") if pairs else ([], [], 0, 0)

    all_tests = []
    for (i, j), pv, qv, rej in zip(pairs, pvals, qvals, reject):
        _, _, meff = shift_records[(i, j)]
        all_tests.append(
            {
                "Intervened X": vars_list[i],
                "Observed Y": vars_list[j],
                "Mean shift": round(meff, 4),
                "p-value": round(pv, 6),
                "BH q-value": round(qv, 6),
                "Decision": "Draw arrow" if rej else "No arrow",
            }
        )

    adj = np.zeros((n, n), dtype=int)
    undec = np.zeros((n, n), dtype=int)
    frames: List[TeachingFrame] = [
        TeachingFrame(
            step_num=0,
            stage_idx=0,
            caption=f"Measure natural before/after shift spread across {len(data['placebos'])} calm placebo runs (before={bw}, after={as_}..{ae}).",
            adj=adj.copy(),
            undecided=undec.copy(),
        )
    ]

    # Show up to 16 informative pairs (mix of strong significant + non-significant)
    zipped = list(zip(pairs, pvals, qvals, reject))
    sig_z = [z for z in sorted(zipped, key=lambda x: x[2]) if z[3]]
    non_z = [z for z in sorted(zipped, key=lambda x: x[2]) if not z[3]]
    show_list = sig_z[:14] + non_z[:4]

    for (i, j), pv, qv, rej in show_list:
        st_sh, pl_sh, meff = shift_records[(i, j)]
        if rej:
            adj[i, j] = 1
        frames.append(
            TeachingFrame(
                step_num=len(frames),
                stage_idx=1,
                caption=(
                    f"Step {vars_list[i]} → check {vars_list[j]}: shift = {meff:+.3f} vs placebo σ = {np.std(pl_sh):.3f} "
                    f"(q = {qv:.4f}) → {'draw arrow' if rej else 'inside placebo noise'}."
                ),
                adj=adj.copy(),
                undecided=undec.copy(),
                highlight_edge=(vars_list[i], vars_list[j]),
                highlight_kind="add" if rej else "test",
                detail={
                    "kind": "event_shifts",
                    "cause": vars_list[i],
                    "effect": vars_list[j],
                    "step_shifts": st_sh,
                    "placebo_shifts": pl_sh,
                    "mean_diff": meff,
                    "q_val": qv,
                },
            )
        )

    final_adj = np.zeros((n, n), dtype=int)
    for (i, j), rej in zip(pairs, reject):
        if rej:
            final_adj[i, j] = 1

    frames.append(
        TeachingFrame(
            step_num=len(frames),
            stage_idx=2,
            caption=f"BH-FDR (α = {alpha}) complete: {int(final_adj.sum())} total-effect (direct + chain) arrows discovered.",
            adj=final_adj.copy(),
            undecided=undec.copy(),
        )
    )

    return TeachingTrace(
        method_name=name,
        data_type=METHOD_DATA_TYPE[name],
        variables=vars_list,
        stages=stages,
        frames=frames,
        all_tests=all_tests,
        final_adj=final_adj,
        final_undecided=undec,
    )


def trace_pcmci_plus(df_obs: pd.DataFrame) -> TeachingTrace:
    """Teaching PCMCI+: Phase 1 PC1 candidate parents -> Phase 2 MCI lagged & lag-0 tests."""
    cfg = METHOD_CONFIG["PCMCI+"]
    vars_list = list(df_obs.columns)
    n = len(vars_list)
    tau_max = int(cfg["tau_max"])
    pc_alpha = float(cfg["pc_alpha"])

    stages = [
        "1. Phase 1: PC1 parents",
        "2. Phase 2: Lagged MCI",
        "3. Phase 2: Same-time links",
    ]

    dataframe = pp.DataFrame(df_obs.to_numpy(dtype=float), var_names=vars_list)
    pcmci = PCMCI(dataframe=dataframe, cond_ind_test=ParCorr(significance="analytic"), verbosity=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pc1_parents = pcmci.run_pc_stable(tau_max=tau_max, pc_alpha=pc_alpha)
        res = pcmci.run_pcmciplus(tau_min=0, tau_max=tau_max, pc_alpha=pc_alpha)

    final_adj, final_undec, _ = _parse_tigramite_graph(res["graph"], vars_list)
    graph = res["graph"]
    val_mat = np.asarray(res["val_matrix"], dtype=float)
    p_mat = np.asarray(res["p_matrix"], dtype=float)

    all_tests: List[Dict[str, Any]] = []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            for tau in range(tau_max + 1):
                tok = str(graph[i, j, tau]).strip()
                all_tests.append(
                    {
                        "Link": f"{vars_list[i]}[t-{tau}] → {vars_list[j]}[t]" if tau > 0 else f"{vars_list[i]}[t] — {vars_list[j]}[t]",
                        "Lag": tau,
                        "ParCorr": round(float(val_mat[i, j, tau]), 4),
                        "p-value": round(float(p_mat[i, j, tau]), 6),
                        "Token": tok if tok else "none",
                    }
                )

    adj = np.zeros((n, n), dtype=int)
    undec = np.zeros((n, n), dtype=int)
    frames: List[TeachingFrame] = []

    # Stage 0: Show PC1 candidate parent sets shrinking per target variable
    for j in range(n):
        plist = [(vars_list[i], -lag) for (i, lag) in pc1_parents[j] if i != j]
        p_txt = ", ".join(f"{v}[t-{l}]" for v, l in plist) if plist else "none"
        cand_undec = undec.copy()
        for (i, _lag) in pc1_parents[j]:
            if i != j:
                cand_undec[i, j] = 1
        undec = cand_undec
        frames.append(
            TeachingFrame(
                step_num=len(frames),
                stage_idx=0,
                caption=f"Phase 1 (PC1) for {vars_list[j]}: narrowed candidate lagged parents to {{{p_txt}}}.",
                adj=adj.copy(),
                undecided=undec.copy(),
                highlight_cond=[v for v, _ in plist],
            )
        )

    # Stage 1: Lagged MCI links confirmed (tau >= 1)
    undec = np.zeros((n, n), dtype=int)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            lag_hits = [tau for tau in range(1, tau_max + 1) if str(graph[i, j, tau]).strip() == "-->"]
            if lag_hits:
                adj[i, j] = 1
                best_t = lag_hits[0]
                frames.append(
                    TeachingFrame(
                        step_num=len(frames),
                        stage_idx=1,
                        caption=(
                            f"Phase 2 (Lagged MCI): {vars_list[i]}[t-{best_t}] → {vars_list[j]}[t] survives conditioning "
                            f"(r = {val_mat[i, j, best_t]:+.3f}, p = {p_mat[i, j, best_t]:.4f}) → add arrow."
                        ),
                        adj=adj.copy(),
                        undecided=undec.copy(),
                        highlight_edge=(vars_list[i], vars_list[j]),
                        highlight_kind="add",
                    )
                )

    # Stage 2: Contemporaneous links (tau == 0)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            tok = str(graph[i, j, 0]).strip()
            if tok == "-->":
                adj[i, j] = 1
                frames.append(
                    TeachingFrame(
                        step_num=len(frames),
                        stage_idx=2,
                        caption=(
                            f"Phase 2 (Same-time lag 0): oriented {vars_list[i]}[t] → {vars_list[j]}[t] "
                            f"(r = {val_mat[i, j, 0]:+.3f}, p = {p_mat[i, j, 0]:.4f})."
                        ),
                        adj=adj.copy(),
                        undecided=undec.copy(),
                        highlight_edge=(vars_list[i], vars_list[j]),
                        highlight_kind="orient",
                    )
                )
            elif tok not in ("", "None", "<--"):
                undec[i, j] = 1
                if i < j:
                    frames.append(
                        TeachingFrame(
                            step_num=len(frames),
                            stage_idx=2,
                            caption=f"Phase 2 (Same-time lag 0): {vars_list[i]} {tok} {vars_list[j]} marked uncertain/undirected.",
                            adj=adj.copy(),
                            undecided=undec.copy(),
                            highlight_edge=(vars_list[i], vars_list[j]),
                            highlight_kind="test",
                        )
                    )

    frames.append(
        TeachingFrame(
            step_num=len(frames),
            stage_idx=2,
            caption=f"Done: {int(final_adj.sum())} directed arrows and {int(final_undec.sum())} undecided marks.",
            adj=final_adj.copy(),
            undecided=final_undec.copy(),
        )
    )

    return TeachingTrace(
        method_name="PCMCI+",
        data_type=METHOD_DATA_TYPE["PCMCI+"],
        variables=vars_list,
        stages=stages,
        frames=frames,
        all_tests=all_tests,
        final_adj=final_adj,
        final_undecided=final_undec,
    )


def trace_direct_lingam(df_obs: pd.DataFrame, seed: int = 42) -> TeachingTrace:
    """Teaching DirectLiNGAM: peel off most exogenous variable step by step -> prune weights."""
    cfg = METHOD_CONFIG["DirectLiNGAM"]
    thresh = float(cfg["threshold"])
    vars_list = list(df_obs.columns)
    n = len(vars_list)
    X = df_obs.to_numpy(dtype=float)

    stages = [
        "1. Find exogenous root",
        "2. Regress out & repeat",
        "3. Prune small weights",
    ]

    model = lingam.DirectLiNGAM(random_state=seed)
    model.fit(X)
    order = [int(k) for k in model.causal_order_]
    W = np.asarray(model.adjacency_matrix_, dtype=float).T
    np.fill_diagonal(W, 0.0)
    final_adj = (np.abs(W) > thresh).astype(int)
    undec = np.zeros((n, n), dtype=int)

    all_tests: List[Dict[str, Any]] = []
    for step_idx, node in enumerate(order):
        downstream = [vars_list[j] for j in order[step_idx + 1 :] if abs(W[node, j]) > thresh]
        all_tests.append(
            {
                "Order rank": step_idx + 1,
                "Selected root": vars_list[node],
                "Outgoing edges (|B| > threshold)": ", ".join(downstream) if downstream else "none (sink)",
                "Max |weight|": round(float(np.max(np.abs(W[node, :]))) if n > 1 else 0.0, 4),
            }
        )

    adj = np.zeros((n, n), dtype=int)
    frames: List[TeachingFrame] = [
        TeachingFrame(
            step_num=0,
            stage_idx=0,
            caption="Use non-Gaussian residual independence to peel off variables from most exogenous to sink.",
            adj=adj.copy(),
            undecided=undec.copy(),
        )
    ]

    for rank, src in enumerate(order):
        out_nodes = [dst for dst in order[rank + 1 :] if abs(W[src, dst]) > thresh]
        for dst in out_nodes:
            adj[src, dst] = 1
        out_str = ", ".join(f"{vars_list[d]} ({W[src, d]:+.2f})" for d in out_nodes) if out_nodes else "no downstream arrows"
        frames.append(
            TeachingFrame(
                step_num=len(frames),
                stage_idx=0 if rank == 0 else 1,
                caption=f"Rank #{rank + 1} most exogenous: {vars_list[src]} → regress it out of remaining variables ({out_str}).",
                adj=adj.copy(),
                undecided=undec.copy(),
                highlight_edge=(vars_list[src], vars_list[out_nodes[0]]) if out_nodes else None,
                highlight_kind="add" if out_nodes else "none",
                highlight_cond=[vars_list[src]],
            )
        )

    frames.append(
        TeachingFrame(
            step_num=len(frames),
            stage_idx=2,
            caption=f"Prune |B| ≤ {thresh}: final causal order {' → '.join(vars_list[k] for k in order)} ({int(final_adj.sum())} arrows).",
            adj=final_adj.copy(),
            undecided=undec.copy(),
        )
    )

    return TeachingTrace(
        method_name="DirectLiNGAM",
        data_type=METHOD_DATA_TYPE["DirectLiNGAM"],
        variables=vars_list,
        stages=stages,
        frames=frames,
        all_tests=all_tests,
        final_adj=final_adj,
        final_undecided=undec,
    )


def trace_kalman(sim_res: SimResult, start_t: int = 20, n_steps: int = 12) -> TeachingTrace:
    """Teaching Kalman Filter: alternating Predict (band widens) & Update (band shrinks)."""
    kf = run_kalman_tension(sim_res)
    stages = [
        "1. Predict via dynamics A",
        "2. Measure noisy sensor y[t]",
        "3. Update T̂ & shrink ±2σ",
    ]
    T_true = kf["T_true"]
    T_hat = kf["T_hat"]
    T_pred = kf["T_pred"]
    T_std = kf["T_std"]
    y = kf["y"]
    n = len(sim_res.truth.observed_vars)
    zero = np.zeros((n, n), dtype=int)

    frames: List[TeachingFrame] = []
    all_tests: List[Dict[str, Any]] = []
    t_end = min(len(T_true) - 1, start_t + n_steps)
    for t in range(start_t, t_end):
        # Predict frame
        frames.append(
            TeachingFrame(
                step_num=len(frames),
                stage_idx=0,
                caption=f"t = {t} PREDICT: propagate dynamics A·T̂[t-1] + b·(w-v) → prior T̂⁻ = {T_pred[t]:+.3f} (uncertainty grows by Q).",
                adj=zero.copy(),
                undecided=zero.copy(),
                detail={"kind": "kalman_step", "t": t, "phase": "predict", "kf": kf, "window_lo": max(0, start_t - 5)},
            )
        )
        # Update frame
        frames.append(
            TeachingFrame(
                step_num=len(frames),
                stage_idx=2,
                caption=(
                    f"t = {t} UPDATE: observe sensor y[{t}] = {y[t]:+.3f} (innovation {y[t]-T_pred[t]:+.3f}) → "
                    f"posterior T̂ = {T_hat[t]:+.3f} ± {2*T_std[t]:.3f} (true T = {T_true[t]:+.3f})."
                ),
                adj=zero.copy(),
                undecided=zero.copy(),
                detail={"kind": "kalman_step", "t": t, "phase": "update", "kf": kf, "window_lo": max(0, start_t - 5)},
            )
        )
        all_tests.append(
            {
                "t": t,
                "True T (hidden)": round(float(T_true[t]), 4),
                "Prior T̂⁻": round(float(T_pred[t]), 4),
                "Sensor y[t]": round(float(y[t]), 4),
                "Posterior T̂": round(float(T_hat[t]), 4),
                "±2σ half-width": round(float(2 * T_std[t]), 4),
            }
        )

    return TeachingTrace(
        method_name="Kalman filter",
        data_type="time series",
        variables=list(sim_res.truth.observed_vars),
        stages=stages,
        frames=frames,
        all_tests=all_tests,
        final_adj=zero,
        final_undecided=zero,
        parity_matches=True,
        parity_note="Exact match with Step 6 Kalman filter.",
    )


def check_teaching_parity(
    trace: TeachingTrace,
    lib_adj: np.ndarray,
    lib_undec: np.ndarray,
) -> Tuple[bool, str]:
    """Compare teaching final graph against library result (required parity check)."""
    same_adj = bool(np.array_equal(trace.final_adj, lib_adj))
    same_undec = bool(np.array_equal(trace.final_undecided, lib_undec))
    if same_adj and same_undec:
        return True, "Exact match with library implementation (directed & undecided edges identical)."
    diff_adj = int(np.sum(trace.final_adj != lib_adj))
    diff_und = int(np.sum(trace.final_undecided != lib_undec))
    return (
        False,
        f"DIFFERS from library result: {diff_adj} directed-edge differences, {diff_und} undecided-mark differences.",
    )
