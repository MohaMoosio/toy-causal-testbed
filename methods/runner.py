"""Unified method runner with STOP gate B exception handling and data-type checks."""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from config import METHOD_DATA_TYPE, SimSwitches
from methods import MethodResult, empty_method_result
from methods.baselines import run_baseline_all, run_baseline_empty
from methods.ccm import run_ccm
from methods.dynotears import run_dynotears
from methods.event_study import run_event_study
from methods.icp import run_icp
from methods.sindy_method import run_sindy
from methods.static_methods import run_direct_lingam, run_fci, run_ges, run_pc
from methods.tigramite_methods import (
    run_lpcmci,
    run_pcmci_classic,
    run_pcmci_cmiknn,
    run_pcmci_nonlinear,
    run_pcmci_parcorr_matched,
    run_pcmci_plus,
)
from methods.var_methods import run_granger_var, run_var_lingam
from simulate import SimResult, simulate

ALL_DISCOVERY_METHODS: List[str] = [
    "PC",
    "FCI",
    "GES",
    "DirectLiNGAM",
    "Granger",
    "VAR-LiNGAM",
    "PCMCI+",
    "PCMCI",
    "PCMCI-nonlinear",
    "PCMCI+ (CMIknn)",
    "LPCMCI",
    "CCM",
    "ICP",
    "SINDy",
    "DYNOTEARS",
    "Event study (actuators only, placebo)",
    "Event study (placebo)",
    "Event study (twin, simulator only)",
    "Baseline: all",
    "Baseline: empty",
]


NATIVE_FORBIDDEN_METHODS = {
    "PC",
    "FCI",
    "PCMCI+",
    "PCMCI",
    "LPCMCI",
    "PCMCI-nonlinear",
    "PCMCI+ (ParCorr, matched)",
    "PCMCI+ (CMIknn)",
}


def _apply_forbidden_targets(
    res: MethodResult,
    method_name: str,
    forbidden_targets: Optional[Sequence[str]],
) -> MethodResult:
    """Enforce physics 'no arrows into' knowledge on res and document it in res.notes."""
    if not forbidden_targets or str(method_name).startswith("Baseline:") or res.status != "done":
        return res
    forb_present = [v for v in dict.fromkeys(str(x) for x in forbidden_targets) if v in res.variables]
    if not forb_present:
        return res
    forb_idx = {res.variables.index(v) for v in forb_present}

    adj = res.adj.copy()
    undec = res.undecided.copy()
    removed = 0
    for j in sorted(forb_idx):
        removed += int(adj[:, j].sum()) + int(undec[:, j].sum())
        adj[:, j] = 0
        undec[:, j] = 0
    # Clear symmetric undecided mark u[j, i] if its pair (i, j) was forbidden
    for i in range(len(res.variables)):
        for j in sorted(forb_idx):
            if i != j and undec[j, i] == 1 and adj[j, i] == 0:
                undec[j, i] = 0

    lag_info = {
        (s, d): lgs
        for (s, d), lgs in (res.lag_info or {}).items()
        if d not in forb_present
    }
    weights = res.weights
    if weights is not None and isinstance(weights, np.ndarray) and weights.ndim == 2 and weights.shape == adj.shape:
        weights = weights.copy()
        for j in sorted(forb_idx):
            weights[:, j] = 0.0

    extra = dict(res.extra or {})
    extra["forbidden_targets"] = list(forb_present)
    notes = res.notes
    if method_name not in NATIVE_FORBIDDEN_METHODS:
        notes = (
            f"{notes} [post-filtered: removed {removed} forbidden arrow(s) into "
            f"{', '.join(forb_present)} after fitting]"
        ).strip()

    res.adj = adj
    res.undecided = undec
    res.lag_info = lag_info
    res.weights = weights
    res.extra = extra
    res.notes = notes
    return res


def run_method(
    method_name: str,
    sim_res: SimResult,
    *,
    interv_data: Optional[Dict[str, Any]] = None,
    use_static_analogue_for_fci_3b: bool = True,
    cfg_override: Optional[Dict[str, Any]] = None,
) -> MethodResult:
    """Execute one causal discovery method safely (STOP gate B)."""
    res = _run_method_inner(
        method_name,
        sim_res,
        interv_data=interv_data,
        use_static_analogue_for_fci_3b=use_static_analogue_for_fci_3b,
        cfg_override=cfg_override,
    )
    return _apply_forbidden_targets(res, method_name, (cfg_override or {}).get("forbidden_targets"))


def _run_method_inner(
    method_name: str,
    sim_res: SimResult,
    *,
    interv_data: Optional[Dict[str, Any]] = None,
    use_static_analogue_for_fci_3b: bool = True,
    cfg_override: Optional[Dict[str, Any]] = None,
) -> MethodResult:
    """Internal dispatcher wrapped by run_method()."""
    df_obs = sim_res.data_obs
    variables = list(df_obs.columns)
    sw = sim_res.switches
    t0 = time.perf_counter()

    # Check data-type mismatch for i.i.d. methods run on time-series data
    dtype = METHOD_DATA_TYPE.get(method_name, "any")
    iid_on_ts_warn = ""
    if dtype == "i.i.d." and (not sw.static):
        iid_on_ts_warn = " [Warning: i.i.d. method run on time-series data — ignores time order.]"

    try:
        if method_name == "Baseline: all":
            return run_baseline_all(variables)
        if method_name == "Baseline: empty":
            return run_baseline_empty(variables)
        if method_name == "PC":
            res = run_pc(df_obs, cfg_override=cfg_override)
            res.notes += iid_on_ts_warn
            return res
        if method_name == "FCI":
            if use_static_analogue_for_fci_3b and (not sw.static) and sw.step_id in ("3b", "3b-strong"):
                sw_stat = SimSwitches(**{**sw.to_dict(), "static": True})
                stat_sim = simulate(sw_stat)
                res = run_fci(stat_sim.data_obs, cfg_override=cfg_override)
                res.notes += f" [Run on Step {sw.step_id} static analogue with hidden h.]"
                return res
            res = run_fci(df_obs, cfg_override=cfg_override)
            res.notes += iid_on_ts_warn
            return res
        if method_name == "GES":
            res = run_ges(df_obs, cfg_override=cfg_override)
            res.notes += iid_on_ts_warn
            return res
        if method_name == "DirectLiNGAM":
            res = run_direct_lingam(df_obs, seed=int(sw.seed), cfg_override=cfg_override)
            res.notes += iid_on_ts_warn
            return res
        if method_name == "Granger":
            if sw.static:
                return empty_method_result(
                    method_name, variables, status="not_applicable",
                    notes="Not run: Granger [time series] requires time-series data.",
                )
            return run_granger_var(df_obs, cfg_override=cfg_override)
        if method_name == "VAR-LiNGAM":
            if sw.static:
                return empty_method_result(
                    method_name, variables, status="not_applicable",
                    notes="Not run: VAR-LiNGAM [time series] requires time-series data.",
                )
            return run_var_lingam(df_obs, seed=int(sw.seed), cfg_override=cfg_override)
        if method_name == "PCMCI+":
            if sw.static:
                return empty_method_result(
                    method_name, variables, status="not_applicable",
                    notes="Not run: PCMCI+ [time series] requires time-series data.",
                )
            return run_pcmci_plus(df_obs, cfg_override=cfg_override)
        if method_name == "PCMCI":
            if sw.static:
                return empty_method_result(
                    method_name, variables, status="not_applicable",
                    notes="Not run: PCMCI [time series] requires time-series data.",
                )
            return run_pcmci_classic(df_obs, cfg_override=cfg_override)
        if method_name == "PCMCI-nonlinear":
            if sw.static:
                return empty_method_result(
                    method_name, variables, status="not_applicable",
                    notes="Not run: PCMCI-nonlinear [time series] requires time-series data.",
                )
            return run_pcmci_nonlinear(df_obs, cfg_override=cfg_override)
        if method_name == "PCMCI+ (ParCorr, matched)":
            if sw.static:
                return empty_method_result(
                    method_name, variables, status="not_applicable",
                    notes="Not run: PCMCI+ (ParCorr, matched) [time series] requires time-series data.",
                )
            return run_pcmci_parcorr_matched(df_obs, cfg_override=cfg_override)
        if method_name == "PCMCI+ (CMIknn)":
            if sw.static:
                return empty_method_result(
                    method_name, variables, status="not_applicable",
                    notes="Not run: PCMCI+ (CMIknn) [time series] requires time-series data.",
                )
            return run_pcmci_cmiknn(df_obs, cfg_override=cfg_override)
        if method_name == "LPCMCI":
            if sw.static:
                return empty_method_result(
                    method_name, variables, status="not_applicable",
                    notes="Not run: LPCMCI [time series] requires time-series data.",
                )
            return run_lpcmci(df_obs, cfg_override=cfg_override)
        if method_name == "CCM":
            if sw.static:
                return empty_method_result(
                    method_name, variables, status="not_applicable",
                    notes="Not run: CCM [time series] requires time-series trajectories for delay embedding.",
                )
            return run_ccm(df_obs, seed=int(sw.seed), cfg_override=cfg_override)
        if method_name == "ICP":
            if sw.static:
                return empty_method_result(
                    method_name, variables, status="not_applicable",
                    notes="Not run: no regime changes in this data (static preset).",
                )
            return run_icp(sim_res, interv_data=interv_data, cfg_override=cfg_override)
        if method_name == "SINDy":
            if sw.static:
                return empty_method_result(
                    method_name, variables, status="not_applicable",
                    notes="Not run: SINDy [time series] fits discrete-time x[t+1] equations.",
                )
            return run_sindy(df_obs, switches=sw, truth=sim_res.truth, cfg_override=cfg_override)
        if method_name == "DYNOTEARS":
            if sw.static:
                return empty_method_result(
                    method_name, variables, status="not_applicable",
                    notes="Not run: DYNOTEARS [time series] fits a lagged SVAR.",
                )
            return run_dynotears(df_obs, cfg_override=cfg_override)
        if method_name in ("Event study (actuators only, placebo)", "Event study (placebo)"):
            if sw.static:
                return empty_method_result(
                    method_name, variables, status="not_applicable",
                    notes="Not run: Event study [time series] requires time-series step interventions.",
                )
            if sim_res.meta.get("source") == "csv":
                csv_events = sim_res.meta.get("csv_events") or []
                if not csv_events:
                    return empty_method_result(
                        method_name, variables, status="not_applicable",
                        notes="Not run: No known interventions CSV was provided for this workspace.",
                    )
                from csv_loader import run_csv_event_study
                return run_csv_event_study(
                    df_obs,
                    csv_events,
                    method_name=method_name,
                    cfg_override=cfg_override,
                    seed=int(sw.seed),
                )
            mode = "actuators_only" if method_name == "Event study (actuators only, placebo)" else "placebo"
            return run_event_study(sw, mode=mode, interv_data=interv_data, cfg_override=cfg_override)
        if method_name == "Event study (twin, simulator only)":
            if sim_res.meta.get("source") == "csv":
                return empty_method_result(
                    method_name, variables, status="not_applicable",
                    notes="Not run: Twin event study is simulator-only and unavailable for real CSV data.",
                )
            if sw.static:
                return empty_method_result(
                    method_name, variables, status="not_applicable",
                    notes="Not run: Event study [time series] requires time-series step interventions.",
                )
            return run_event_study(sw, mode="twin", interv_data=interv_data, cfg_override=cfg_override)

        return empty_method_result(
            method_name, variables, status="failed", notes=f"Unknown method: {method_name}",
        )
    except Exception as exc:
        dt = time.perf_counter() - t0
        return empty_method_result(
            method_name,
            variables,
            status="failed",
            notes=f"Not run (error: {type(exc).__name__}: {exc})",
            runtime_sec=dt,
        )
