"""Step 5 Event Study methods: Placebo-calibrated and Twin (simulator-only).

Computes before/after signal shifts over configured windows, applies BH-FDR
at alpha = 0.05, and returns both the full reachability matrix and detailed
step-response profiles for plotting in the Data tab.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests

from config import METHOD_CONFIG, SimSwitches
from methods import MethodResult
from simulate import simulate_interventions


def _window_shift(series: np.ndarray, step_t: int, before_w: int, after_s: int, after_e: int) -> float:
    before = series[max(0, step_t - before_w) : step_t]
    after = series[step_t + after_s : min(len(series), step_t + after_e + 1)]
    return float(np.mean(after) - np.mean(before))


def compute_step_responses(
    interv_data: Dict[str, Any],
    pre: int = 30,
    post: int = 60,
) -> Dict[str, Dict[str, Any]]:
    """Aggregate aligned step-response curves (stepped - twin, stepped vs placebo band)."""
    obs_vars = interv_data["observed_vars"]
    placebos = interv_data["placebos"]
    lags = np.arange(-pre, post + 1)

    # Placebo baseline shifts relative to pre-step mean
    placebo_curves: Dict[str, np.ndarray] = {}
    for var in obs_vars:
        mat = []
        for p in placebos:
            s = p["data_obs"][var].to_numpy(dtype=float)
            t0 = p["step_t"]
            base = float(np.mean(s[max(0, t0 - 20) : t0]))
            mat.append(s[t0 - pre : t0 + post + 1] - base)
        placebo_curves[var] = np.asarray(mat, dtype=float)

    out: Dict[str, Dict[str, Any]] = {}
    for tgt, runs in interv_data["by_target"].items():
        tgt_dict: Dict[str, Any] = {"lags": lags, "variables": {}}
        for var in obs_vars:
            diff_mat = []
            step_mat = []
            for r in runs:
                t0 = r["step_t"]
                st = r["stepped_obs"][var].to_numpy(dtype=float)
                tw = r["twin_obs"][var].to_numpy(dtype=float)
                base = float(np.mean(st[max(0, t0 - 20) : t0]))
                diff_mat.append(st[t0 - pre : t0 + post + 1] - tw[t0 - pre : t0 + post + 1])
                step_mat.append(st[t0 - pre : t0 + post + 1] - base)
            diff_arr = np.asarray(diff_mat, dtype=float)
            step_arr = np.asarray(step_mat, dtype=float)
            pl_arr = placebo_curves[var]
            tgt_dict["variables"][var] = {
                "twin_diff_mean": np.mean(diff_arr, axis=0),
                "twin_diff_std": np.std(diff_arr, axis=0, ddof=1),
                "step_mean": np.mean(step_arr, axis=0),
                "step_std": np.std(step_arr, axis=0, ddof=1),
                "placebo_mean": np.mean(pl_arr, axis=0),
                "placebo_std": np.std(pl_arr, axis=0, ddof=1),
            }
        out[tgt] = tgt_dict
    return out


def _ensure_full_interventions(
    switches: SimSwitches,
    interv_data: Optional[Dict[str, Any]] = None,
    *,
    step_size: Optional[float] = None,
    n_repeats: Optional[int] = None,
) -> Dict[str, Any]:
    """Ensure intervention runs exist for all observed variables plus T_ref and u_open."""
    if (
        interv_data is not None
        and step_size is None
        and n_repeats is None
        and all(
            (v in interv_data["by_target"] or (v == "u" and ("u_closed_additive" in interv_data["by_target"] or "u_open" in interv_data["by_target"])))
            for v in interv_data["observed_vars"]
        )
    ):
        return interv_data

    # Determine targets: actuator/setpoint targets + remaining observed variables via do(X)
    from truth import true_graph
    obs_vars = true_graph(switches).observed_vars
    targets: List[str] = []
    if switches.controller_closed:
        targets.extend(["v_ref", "u_closed_additive", "u_open", "T_ref"])
    else:
        targets.extend(["v_ref", "u_open"])
    for v in obs_vars:
        if v not in ("v_ref", "u") and v not in targets:
            targets.append(v)
    return simulate_interventions(switches, targets=targets, n_repeats=n_repeats, step_size=step_size)


def _target_key_for_var(var: str, switches: SimSwitches, by_target: Dict[str, Any]) -> Optional[str]:
    if var == "u":
        if switches.controller_closed and "u_closed_additive" in by_target:
            return "u_closed_additive"
        if "u_open" in by_target:
            return "u_open"
    if var in by_target:
        return var
    return None


def run_event_study(
    switches: SimSwitches,
    mode: str = "placebo",  # "placebo" | "twin" | "actuators_only"
    interv_data: Optional[Dict[str, Any]] = None,
    cfg_override: Optional[Dict[str, Any]] = None,
) -> MethodResult:
    """Run Event Study ('actuators_only', 'placebo', or 'twin') and build reachability adjacency.

    - actuators_only: realistic machine experiment stepping ONLY v_ref, u, and T_ref (no internal do(X)).
    - placebo: full simulator experiment stepping all observed variables vs 50 calm placebos.
    - twin: full simulator counterfactual (stepped minus twin, simulator only).
    """
    is_twin = mode == "twin"
    is_act_only = mode == "actuators_only"
    if is_act_only:
        name = "Event study (actuators only, placebo)"
    elif is_twin:
        name = "Event study (twin, simulator only)"
    else:
        name = "Event study (placebo)"

    cfg = {**METHOD_CONFIG[name], **(cfg_override or {})}
    bw = int(cfg["before_win"])
    as_ = int(cfg["after_start"])
    ae = int(cfg["after_end"])
    alpha = float(cfg["fdr_alpha"])
    step_size = cfg.get("step_size")
    n_repeats = int(cfg["n_repeats"]) if cfg.get("n_repeats") is not None else None

    t0 = time.perf_counter()
    if is_act_only:
        # Only step realistic actuators: v_ref, u (closed additive / open), T_ref
        if interv_data is not None and step_size is None and n_repeats is None and "v_ref" in interv_data["by_target"]:
            data = interv_data
        else:
            targets = ["v_ref", "u_closed_additive", "u_open", "T_ref"] if switches.controller_closed else ["v_ref", "u_open"]
            data = simulate_interventions(switches, targets=targets, n_repeats=n_repeats, step_size=step_size)
    else:
        data = _ensure_full_interventions(switches, interv_data, step_size=step_size, n_repeats=n_repeats)

    variables = list(data["observed_vars"])
    n = len(variables)

    # Pre-compute placebo shift distributions per effect variable
    placebo_shifts: Dict[str, np.ndarray] = {}
    for var in variables:
        shifts = [
            _window_shift(p["data_obs"][var].to_numpy(dtype=float), p["step_t"], bw, as_, ae)
            for p in data["placebos"]
        ]
        placebo_shifts[var] = np.asarray(shifts, dtype=float)

    tested_vars = [v for v in ("v_ref", "u") if v in variables] if is_act_only else list(variables)
    pairs: List[Tuple[int, int]] = []
    pvals: List[float] = []
    effect_sizes = np.zeros((n, n), dtype=float)

    for i, src in enumerate(variables):
        if src not in tested_vars:
            continue
        tkey = _target_key_for_var(src, switches, data["by_target"])
        if tkey is None:
            continue
        runs = data["by_target"][tkey]
        for j, dst in enumerate(variables):
            if i == j:
                continue
            if is_twin:
                diffs = []
                for r in runs:
                    st = r["stepped_obs"][dst].to_numpy(dtype=float)
                    tw = r["twin_obs"][dst].to_numpy(dtype=float)
                    t_s = r["step_t"]
                    after_diff = st[t_s + as_ : min(len(st), t_s + ae + 1)] - tw[t_s + as_ : min(len(tw), t_s + ae + 1)]
                    diffs.append(float(np.mean(after_diff)))
                arr = np.asarray(diffs, dtype=float)
                mean_eff = float(np.mean(arr))
                effect_sizes[i, j] = mean_eff
                if np.allclose(arr, 0.0, atol=1e-12):
                    pv = 1.0
                elif float(np.std(arr, ddof=1)) < 1e-12:
                    pv = 0.0 if abs(mean_eff) > 1e-9 else 1.0
                else:
                    _, pv = stats.ttest_1samp(arr, popmean=0.0)
                    pv = float(pv) if np.isfinite(pv) else 1.0
            else:
                step_shifts = np.asarray(
                    [
                        _window_shift(r["stepped_obs"][dst].to_numpy(dtype=float), r["step_t"], bw, as_, ae)
                        for r in runs
                    ],
                    dtype=float,
                )
                pl = placebo_shifts[dst]
                mean_eff = float(np.mean(step_shifts) - np.mean(pl))
                effect_sizes[i, j] = mean_eff
                if float(np.std(step_shifts, ddof=1)) < 1e-12 and float(np.std(pl, ddof=1)) < 1e-12:
                    pv = 0.0 if abs(mean_eff) > 1e-9 else 1.0
                else:
                    _, pv = stats.ttest_ind(step_shifts, pl, equal_var=False)
                    pv = float(pv) if np.isfinite(pv) else 1.0

            pairs.append((i, j))
            pvals.append(pv)

    # Also test T_ref setpoint effects (not a node in obs_vars, reported in extra & notes)
    tref_effects: List[str] = []
    if "T_ref" in data["by_target"]:
        tref_runs = data["by_target"]["T_ref"]
        tref_pvals = []
        for var in variables:
            step_shifts = np.asarray(
                [
                    _window_shift(r["stepped_obs"][var].to_numpy(dtype=float), r["step_t"], bw, as_, ae)
                    for r in tref_runs
                ],
                dtype=float,
            )
            pl = placebo_shifts[var]
            _, pv = stats.ttest_ind(step_shifts, pl, equal_var=False)
            tref_pvals.append(float(pv) if np.isfinite(pv) else 1.0)
        rej_tr, _, _, _ = multipletests(tref_pvals, alpha=alpha, method="fdr_bh")
        tref_effects = [v for v, rj in zip(variables, rej_tr) if rj]

    adj = np.zeros((n, n), dtype=int)
    undec = np.zeros((n, n), dtype=int)
    qval_mat = np.ones((n, n), dtype=float)
    if pairs:
        reject, qvals, _, _ = multipletests(pvals, alpha=alpha, method="fdr_bh")
        for (i, j), rej, qv in zip(pairs, reject, qvals):
            qval_mat[i, j] = float(qv)
            if rej:
                adj[i, j] = 1

    # Compute actuator-rows-only ancestral F1 for clear interpretation
    from truth import true_graph
    tg = true_graph(switches)
    anc_obs = tg.submatrix_observed(tg.ancestral_adj)
    act_rows = [variables.index(v) for v in tested_vars]
    tp_act = int(np.sum((adj[act_rows] == 1) & (anc_obs[act_rows] == 1)))
    fp_act = int(np.sum((adj[act_rows] == 1) & (anc_obs[act_rows] == 0)))
    fn_act = int(np.sum((adj[act_rows] == 0) & (anc_obs[act_rows] == 1)))
    f1_act_anc = (2.0 * tp_act / (2.0 * tp_act + fp_act + fn_act)) if (2 * tp_act + fp_act + fn_act) > 0 else 0.0

    dt = time.perf_counter() - t0
    if is_act_only:
        note = (
            f"Realistic actuators-only event study (steps v_ref, u, T_ref vs 50 placebos; "
            f"internal rows v,w,T,y untestable). Tested-row ancestral F1={f1_act_anc:.3f}; "
            f"T_ref moves: {tref_effects}."
        )
    else:
        note = (
            f"Event study ({'twin counterfactual, simulator only' if is_twin else 'all vars vs 50 calm placebos'}), "
            f"before={bw}, after={as_}..{ae}, BH-FDR alpha={alpha}. "
            f"Recovers total-effect (direct + chain) reachability."
        )
    return MethodResult(
        name=name,
        variables=variables,
        adj=adj,
        undecided=undec,
        runtime_sec=dt,
        status="done",
        weights=effect_sizes,
        notes=note,
        extra={
            "qvals": qval_mat,
            "interv_data": data,
            "step_responses": compute_step_responses(data),
            "tested_vars": tested_vars,
            "tested_rows_ancestral_f1": f1_act_anc,
            "T_ref_significant_effects": tref_effects,
        },
    )
