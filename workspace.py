"""Workspace management, comparison helpers, and on-disk persistence (Part A & B).

A Workspace represents one complete, independent run with its own switches/settings,
simulated data, method results, teaching traces, Bridge/Step 7 caches, and reproducibility
stamp. Multiple workspaces can stay open in memory simultaneously and be compared side by
side or persisted under ``workspaces/<timestamp>_<name>/``.

Storage format for saved workspace sets (simple & lossless):
  workspaces/<YYYYMMDD_HHMMSS>_<safe_name>/
    manifest.json           # Set name, save timestamp, workspace folders, summary stamp
    01_<workspace_slug>/
      settings.json         # Human-readable metadata, switches, method_overrides
      stamp.json            # Full reproducibility stamp (git hash, versions, settings, seeds)
      state.pkl             # Pickled simulation data, method results, and caches (if present)
"""
from __future__ import annotations

import copy
import datetime as dt
import json
import pickle
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from config import (
    ALL_VARS,
    DEFAULT_PARAMS,
    METHOD_CONFIG,
    METHOD_DATA_TYPE,
    STEP_METADATA,
    WORKSPACES_DIR,
    SimSwitches,
    get_preset_switches,
    method_label,
)
from methods import MethodResult
from methods.runner import ALL_DISCOVERY_METHODS, run_method
from scoring import ScoreSummary, score_graph
from simulate import SimResult
from stamp import build_stamp, format_stamp_one_line
from truth import TrueGraphResult, true_graph


MAX_LAG_DEFAULT = 3
MAX_LAG_MIN = 1
MAX_LAG_MAX = 10
PCMCI_NL_MAX_TAU = 3
PHYSICS_OVERRIDE_KEY = "_physics"
TAU_MAX_METHODS: Tuple[str, ...] = ("PCMCI", "PCMCI+", "LPCMCI", "ICP", "SINDy", "DYNOTEARS")
MAX_LAG_PARAM_BY_METHOD: Dict[str, str] = {
    **{m: "tau_max" for m in TAU_MAX_METHODS},
    "Granger": "maxlags",
    "VAR-LiNGAM": "lags",
    "PCMCI-nonlinear": "tau_max",
}


def default_forbidden_inputs(
    switches: SimSwitches,
    observed_vars: Sequence[str],
    kind: str = "toy",
) -> List[str]:
    """Default 'Inputs: no arrows into these variables' selection for a workspace.

    CSV workspaces start empty; toy steps preset exogenous inputs (s, v_ref when not
    driven by s, u when loop open and not driven by s, and observed h).
    """
    if kind == "csv":
        return []
    obs = set(observed_vars)
    out: List[str] = []
    has_observed_s = bool(switches.F3_common_driver and not switches.hide_s and "s" in obs)
    if has_observed_s:
        out.append("s")
    if "v_ref" in obs and not has_observed_s:
        out.append("v_ref")
    if "u" in obs and not switches.controller_closed and not has_observed_s:
        out.append("u")
    if "h" in obs:
        out.append("h")
    return out


def get_forbidden_targets(method_overrides: Optional[Dict[str, Dict[str, Any]]]) -> List[str]:
    """Return ordered list of variable names locked as 'no arrows into'."""
    if not method_overrides:
        return []
    raw = (method_overrides.get(PHYSICS_OVERRIDE_KEY) or {}).get("forbidden_targets") or []
    seen = set()
    out: List[str] = []
    for v in raw:
        sv = str(v).strip()
        if sv and sv not in seen:
            seen.add(sv)
            out.append(sv)
    return out


def set_forbidden_targets(
    method_overrides: Optional[Dict[str, Dict[str, Any]]],
    targets: Sequence[str],
) -> Dict[str, Dict[str, Any]]:
    """Return updated method_overrides storing physics 'no arrows into' knowledge."""
    out: Dict[str, Dict[str, Any]] = copy.deepcopy(method_overrides or {})
    seen = set()
    cleaned: List[str] = []
    for v in targets:
        sv = str(v).strip()
        if sv and sv not in seen:
            seen.add(sv)
            cleaned.append(sv)
    if cleaned:
        out[PHYSICS_OVERRIDE_KEY] = {"forbidden_targets": cleaned}
    else:
        out.pop(PHYSICS_OVERRIDE_KEY, None)
    return out


def get_method_cfg_override(
    method_overrides: Optional[Dict[str, Dict[str, Any]]],
    method_name: str,
) -> Optional[Dict[str, Any]]:
    """Merge per-method hyperparameter overrides with physics forbidden_targets."""
    if not method_overrides:
        return None
    base = dict(method_overrides.get(method_name) or {})
    forb = get_forbidden_targets(method_overrides)
    if forb and not str(method_name).startswith("Baseline:"):
        base["forbidden_targets"] = list(forb)
    return base or None


def apply_max_lag_override(
    method_overrides: Optional[Dict[str, Dict[str, Any]]],
    max_lag: int,
    *,
    nl_tau_override: Optional[int] = None,
) -> Dict[str, Dict[str, Any]]:
    """Return updated method_overrides setting the unified max lag for all time-series methods."""
    lag = max(MAX_LAG_MIN, min(MAX_LAG_MAX, int(max_lag)))
    out: Dict[str, Dict[str, Any]] = copy.deepcopy(method_overrides or {})
    for m_name in TAU_MAX_METHODS:
        out.setdefault(m_name, {})["tau_max"] = lag
    out.setdefault("Granger", {})["maxlags"] = lag
    out.setdefault("VAR-LiNGAM", {})["lags"] = lag
    nl_lag = (
        min(PCMCI_NL_MAX_TAU, max(1, int(nl_tau_override)))
        if nl_tau_override is not None
        else min(PCMCI_NL_MAX_TAU, lag)
    )
    out.setdefault("PCMCI-nonlinear", {})["tau_max"] = nl_lag
    return out


def get_max_lag_override(method_overrides: Optional[Dict[str, Dict[str, Any]]]) -> int:
    """Read the unified max lag from method_overrides, defaulting to 3."""
    if not method_overrides:
        return MAX_LAG_DEFAULT
    for m_name, param in (
        ("PCMCI+", "tau_max"),
        ("PCMCI", "tau_max"),
        ("LPCMCI", "tau_max"),
        ("ICP", "tau_max"),
        ("SINDy", "tau_max"),
        ("DYNOTEARS", "tau_max"),
        ("Granger", "maxlags"),
        ("VAR-LiNGAM", "lags"),
    ):
        val = method_overrides.get(m_name, {}).get(param)
        if val is not None:
            try:
                return max(MAX_LAG_MIN, min(MAX_LAG_MAX, int(val)))
            except (TypeError, ValueError):
                pass
    return MAX_LAG_DEFAULT


def effective_method_lag(
    method_name: str,
    method_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Optional[Tuple[str, int]]:
    """Return (param_name, effective_lag) for lag-controlled methods, or None."""
    param = MAX_LAG_PARAM_BY_METHOD.get(method_name)
    if param is None and method_name in ("PCMCI+ (ParCorr, matched)", "PCMCI+ (CMIknn)"):
        param = "tau_max"
    if param is None:
        return None
    ov = (method_overrides or {}).get(method_name, {})
    val = ov.get(param)
    if val is None:
        val = METHOD_CONFIG.get(method_name, {}).get(param)
    if val is None:
        return None
    lag_i = int(val)
    if method_name == "PCMCI-nonlinear" and not bool(ov.get("allow_higher_tau", False)):
        lag_i = min(PCMCI_NL_MAX_TAU, lag_i)
    return (param, lag_i)


def format_method_lag_tag(
    method_name: str,
    method_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
) -> str:
    """Short human-readable lag badge for UI captions, tables, and heatmaps."""
    eff = effective_method_lag(method_name, method_overrides)
    if eff is None:
        return ""
    param, val = eff
    if param == "tau_max":
        lbl = f"τ_max={val}"
        if (
            method_name == "PCMCI-nonlinear"
            and get_max_lag_override(method_overrides) > PCMCI_NL_MAX_TAU
            and val == PCMCI_NL_MAX_TAU
        ):
            lbl += " (cap)"
        return lbl
    if param == "maxlags":
        return f"maxlags={val}"
    if param == "lags":
        return f"lags={val}"
    return f"{param}={val}"


def _slugify(text: str, max_len: int = 40) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip()).strip("_")
    return (s or "workspace")[:max_len]


def unique_name(base: str, existing_names: Iterable[str]) -> str:
    """Return a unique workspace name without colliding with existing_names."""
    taken = set(existing_names)
    if base not in taken:
        return base
    k = 2
    while f"{base} ({k})" in taken:
        k += 1
    return f"{base} ({k})"


def summarize_switches(sw: SimSwitches, method_overrides: Optional[Dict[str, Dict[str, Any]]] = None) -> str:
    """Auto-generate a short human-readable summary of a workspace's settings."""
    parts: List[str] = [f"Step {sw.step_id}"]
    parts.append("static" if sw.static else ("closed loop" if sw.controller_closed else "open loop"))
    parts.append(f"N={sw.N}")
    parts.append(f"seed={sw.seed}")
    if sw.controller_closed and not sw.static:
        parts.append(f"Kp={sw.Kp:g}, Ki={sw.Ki:g}")
    if sw.sigma != DEFAULT_PARAMS["sigma"]:
        parts.append(f"σ={sw.sigma:g}")
    if sw.noise_type != "gaussian":
        parts.append(sw.noise_type)
    if sw.sampling_factor > 1:
        parts.append(f"k={sw.sampling_factor}")
    if getattr(sw, "regime_changes", False):
        parts.append("regimes=4")
    if sw.disturbance_on:
        parts.append(f"h({'hidden' if sw.hide_h else 'obs'}, g={sw.g:g})")
    hidden = [
        v
        for v, flag in (
            ("v", sw.hide_v),
            ("w", sw.hide_w),
            ("u", sw.hide_u),
            ("T", sw.hide_T),
            ("s", sw.F3_common_driver and sw.hide_s),
        )
        if flag
    ]
    if hidden:
        parts.append("hide=" + ",".join(hidden))
    feats = [
        tag
        for tag, on in (
            ("F1", sw.F1_transport_delay),
            ("F2", sw.F2_strong_self_dep),
            ("F3", sw.F3_common_driver),
            ("F4", sw.F4_cancelling_ff),
            ("F5", sw.F5_weak_link),
            ("F6", sw.F6_near_det_sensor),
            ("F7", sw.F7_second_sensor),
            ("F8", sw.F8_alarm_logic),
            ("F9", sw.F9_mult_nonlin),
            ("F10", sw.F10_nonstationary),
        )
        if on
    ]
    if feats:
        parts.append("+".join(feats))
    if method_overrides:
        ov_bits = []
        uncapped_lag_vals = [
            method_overrides.get(m, {}).get(MAX_LAG_PARAM_BY_METHOD[m])
            for m in (*TAU_MAX_METHODS, "Granger", "VAR-LiNGAM")
        ]
        unified_lag = (
            int(uncapped_lag_vals[0])
            if uncapped_lag_vals[0] is not None and all(v == uncapped_lag_vals[0] for v in uncapped_lag_vals)
            else None
        )
        if unified_lag is not None and unified_lag != MAX_LAG_DEFAULT:
            ov_bits.append(f"max_lag={unified_lag}")
        for m, cfg in method_overrides.items():
            if m == PHYSICS_OVERRIDE_KEY:
                continue
            for k, v in cfg.items():
                if unified_lag is not None and MAX_LAG_PARAM_BY_METHOD.get(m) == k:
                    if m == "PCMCI-nonlinear" and v == min(PCMCI_NL_MAX_TAU, unified_lag):
                        continue
                    if m != "PCMCI-nonlinear" and v == unified_lag:
                        continue
                ov_bits.append(f"{m}.{k}={v}")
        forb = get_forbidden_targets(method_overrides)
        if forb:
            ov_bits.append(f"no_in={','.join(forb)}")
        if ov_bits:
            parts.append("; ".join(ov_bits))
    return " · ".join(parts)


@dataclass
class Workspace:
    """One complete, independent simulation & discovery workspace."""
    ws_id: str
    name: str
    switches: SimSwitches
    kind: str = "toy"  # "toy" | "csv" (Part E)
    has_truth: bool = True
    csv_meta: Dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    method_overrides: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    # True while the name is the automatic "Step X — ..." name: it then follows preset changes.
    # Set to False as soon as the user renames the workspace.
    auto_named: bool = True
    last_run_at: float = 0.0

    # Simulation & method state (isolated to this workspace)
    sim_result: Optional[SimResult] = None
    sim_signature: Optional[tuple] = None
    sim_interv_data: Optional[Dict[str, Any]] = None
    sim_step_responses: Optional[Dict[str, Any]] = None
    method_results: Dict[str, MethodResult] = field(default_factory=dict)
    settings_changed_notice: bool = False

    # Per-workspace UI/analysis caches
    teaching_cache: Dict[Any, Any] = field(default_factory=dict)
    teaching_step: int = 0
    teaching_playing: bool = False
    teaching_active_key: Optional[Any] = None
    bridge_var_result: Optional[MethodResult] = None
    bridge_kalman_result: Optional[Dict[str, Any]] = None
    bridge_hmm_result: Optional[Dict[str, Any]] = None
    rc_live_result: Optional[Dict[str, Any]] = None
    sweep_results: Dict[str, Any] = field(default_factory=dict)
    stability_results: Dict[str, Any] = field(default_factory=dict)
    verify_results: Dict[str, Any] = field(default_factory=dict)
    ensemble_results: Dict[str, Any] = field(default_factory=dict)
    cascade_config: Dict[str, Any] = field(default_factory=dict)
    cascade_results: Dict[str, Any] = field(default_factory=dict)

    # Reproducibility stamp (Part B)
    stamp: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.stamp:
            self.refresh_stamp()

    def refresh_stamp(self, seeds: Optional[Sequence[int]] = None) -> Dict[str, Any]:
        """Update reproducibility stamp from current settings and git/env state."""
        extra = {"source": "csv", **self.csv_meta} if self.kind == "csv" else None
        self.stamp = build_stamp(
            workspace_name=self.name,
            switches=self.switches,
            method_overrides=self.method_overrides,
            seeds=seeds,
            extra=extra,
        )
        return self.stamp

    def settings_summary(self) -> str:
        if self.kind == "csv":
            fname = self.csv_meta.get("filename", "uploaded.csv")
            n_rows = len(self.sim_result.data_obs) if self.sim_result is not None else self.switches.N
            n_vars = len(self.sim_result.data_obs.columns) if self.sim_result is not None else 0
            kind_txt = "i.i.d." if self.switches.static else "time series"
            truth_txt = "with truth" if self.has_truth else "no truth"
            parts = [f"CSV ({fname})", f"{n_rows} rows × {n_vars} vars", kind_txt, truth_txt]
            n_ev = int(self.csv_meta.get("n_events", 0))
            if n_ev > 0:
                parts.append(f"{n_ev} logged events")
            if self.csv_meta.get("use_diff"):
                parts.append("Δx")
            forb = get_forbidden_targets(self.method_overrides)
            if forb:
                parts.append(f"no_in={','.join(forb)}")
            return " · ".join(parts)
        return summarize_switches(self.switches, self.method_overrides)

    def current_truth(self) -> TrueGraphResult:
        if self.sim_result is not None and self.data_is_fresh():
            return self.sim_result.truth
        return true_graph(self.switches)

    def data_is_fresh(self) -> bool:
        if self.kind == "csv":
            return self.sim_result is not None
        return (
            self.sim_result is not None
            and self.sim_signature == self.switches.signature()
        )

    def done_methods(self) -> List[str]:
        if not self.data_is_fresh():
            return []
        return [m for m, r in self.method_results.items() if r.status == "done"]

    def status_label(self) -> str:
        has_ens = self.ensemble_results.get("latest") is not None
        if not self.data_is_fresh():
            return "ensemble ready" if has_ens else "empty"
        n_done = len(self.done_methods())
        if n_done == 0:
            if has_ens:
                return "ensemble ready"
            return "CSV loaded" if self.kind == "csv" else "simulated"
        base = f"{n_done} method run" if n_done == 1 else f"{n_done} methods run"
        return f"{base} + ens" if has_ens else base

    def get_comparable_result(self, method_name: str) -> Optional[MethodResult]:
        """Return a completed MethodResult for single methods, Ensemble, or Cascade."""
        if method_name == "Ensemble":
            ens = self.ensemble_results.get("latest")
            if ens is not None and getattr(ens, "method_result", None) is not None:
                if ens.method_result.status == "done":
                    return ens.method_result
            return None
        if method_name == "Cascade":
            casc = self.cascade_results.get("latest")
            if casc is not None and getattr(casc, "method_result", None) is not None:
                if casc.method_result.status == "done" and (self.data_is_fresh() or self.kind == "csv"):
                    return casc.method_result
            return None
        if not self.data_is_fresh():
            return None
        res = self.method_results.get(method_name)
        if res is not None and res.status == "done":
            return res
        return None

    def clear_results(self, mark_settings_changed: bool = False) -> None:
        """Clear all simulated data, method results, and caches in THIS workspace only."""
        had_data = self.sim_result is not None or bool(self.method_results)
        self.sim_result = None
        self.sim_signature = None
        self.sim_interv_data = None
        self.sim_step_responses = None
        self.method_results = {}
        self.teaching_cache = {}
        self.teaching_step = 0
        self.teaching_playing = False
        self.teaching_active_key = None
        self.bridge_var_result = None
        self.bridge_kalman_result = None
        self.bridge_hmm_result = None
        self.rc_live_result = None
        self.sweep_results = {}
        self.stability_results = {}
        self.verify_results = {}
        self.ensemble_results = {}
        self.cascade_results = {}
        self.last_run_at = 0.0
        self.settings_changed_notice = bool(mark_settings_changed and had_data)

    def update_switches(self, new_switches: SimSwitches) -> bool:
        """Apply updated switches; if anything changed, clear ONLY this workspace's results."""
        if new_switches.signature() == self.switches.signature():
            return False
        self.switches = new_switches
        self.clear_results(mark_settings_changed=True)
        self.refresh_stamp()
        return True

    def set_simulation(
        self,
        sim_res: SimResult,
        interv_data: Optional[Dict[str, Any]] = None,
        step_responses: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Store freshly simulated data and clear stale method caches."""
        self.clear_results(mark_settings_changed=False)
        self.sim_result = sim_res
        self.sim_signature = self.switches.signature()
        self.sim_interv_data = interv_data
        self.sim_step_responses = step_responses
        self.settings_changed_notice = False
        self.refresh_stamp()

    def score_for_method(self, method_name: str) -> Optional[ScoreSummary]:
        """Compute ScoreSummary for a completed method, Ensemble, or Cascade in this workspace."""
        if not self.has_truth:
            return None
        if method_name in ("Ensemble", "Cascade"):
            res = self.get_comparable_result(method_name)
            if res is None:
                return None
            return score_graph(res.adj, self.current_truth(), res.undecided)
        if (not self.data_is_fresh()) or self.sim_result is None:
            return None
        res = self.method_results.get(method_name)
        if res is None or res.status != "done":
            return None
        return score_graph(res.adj, self.sim_result.truth, res.undecided)


# ---------------------------------------------------------------------------
# Workspace Collection Operations (New / Duplicate / Rename / Delete / CSV)
# ---------------------------------------------------------------------------
def create_workspace(
    step_id: str = "2",
    name: Optional[str] = None,
    existing_names: Iterable[str] = (),
    **switch_overrides: Any,
) -> Workspace:
    """Create a fresh empty workspace from a preset."""
    sw = get_preset_switches(step_id, **switch_overrides)
    default_name = f"Step {step_id} — {STEP_METADATA[step_id]['name']}" if step_id in STEP_METADATA else f"Step {step_id}"
    final_name = unique_name(name or default_name, existing_names)
    ws_id = f"ws_{uuid.uuid4().hex[:8]}"
    return Workspace(ws_id=ws_id, name=final_name, switches=sw, auto_named=(name is None))


def auto_name_for_step(step_id: str, existing_names: Iterable[str] = ()) -> str:
    """Automatic workspace name for a preset, made unique among the other workspaces."""
    base = f"Step {step_id} — {STEP_METADATA[step_id]['name']}" if step_id in STEP_METADATA else f"Step {step_id}"
    return unique_name(base, existing_names)


def create_csv_workspace(
    name: str,
    clean_df: pd.DataFrame,
    *,
    is_static: bool = False,
    truth: Optional[TrueGraphResult] = None,
    has_truth: bool = False,
    events: Optional[List[Dict[str, Any]]] = None,
    csv_meta: Optional[Dict[str, Any]] = None,
    existing_names: Iterable[str] = (),
) -> Workspace:
    """Create a ready-to-run Workspace backed by a cleaned user CSV dataset (Part E)."""
    from csv_loader import build_empty_truth_for_csv

    vars_list = list(clean_df.columns)
    truth_obj = truth if (has_truth and truth is not None) else build_empty_truth_for_csv(vars_list)
    meta_clean = dict(csv_meta or {})
    meta_clean.setdefault("n_events", len(events or []))
    meta_clean["has_truth"] = bool(has_truth and truth is not None)
    meta_clean["variables"] = vars_list
    meta_clean["n_rows"] = len(clean_df)
    meta_clean["is_static"] = bool(is_static)

    sw = SimSwitches(
        step_id="csv",
        static=bool(is_static),
        controller_closed=False,
        N=len(clean_df),
        seed=42,
    )
    sim_res = SimResult(
        data_full=clean_df,
        data_obs=clean_df,
        truth=truth_obj,
        switches=sw,
        meta={
            "source": "csv",
            "has_truth": bool(has_truth and truth is not None),
            "csv_events": list(events or []),
            **meta_clean,
        },
    )
    final_name = unique_name(name or "CSV dataset", existing_names)
    ws_id = f"ws_{uuid.uuid4().hex[:8]}"
    return Workspace(
        ws_id=ws_id,
        name=final_name,
        switches=sw,
        kind="csv",
        has_truth=bool(has_truth and truth is not None),
        csv_meta=meta_clean,
        sim_result=sim_res,
        sim_signature=sw.signature(),
    )


def duplicate_workspace(ws: Workspace, existing_names: Iterable[str] = ()) -> Workspace:
    """Duplicate a workspace: copies settings only (NO results; CSV shares its immutable DataFrame reference)."""
    copy_name = unique_name(f"{ws.name} (copy)", existing_names)
    ws_id = f"ws_{uuid.uuid4().hex[:8]}"
    new_sw = SimSwitches(**ws.switches.to_dict())
    new_ov = copy.deepcopy(ws.method_overrides)
    new_casc = copy.deepcopy(getattr(ws, "cascade_config", {}))
    if ws.kind == "csv":
        return Workspace(
            ws_id=ws_id,
            name=copy_name,
            switches=new_sw,
            kind="csv",
            has_truth=ws.has_truth,
            csv_meta=copy.deepcopy(ws.csv_meta),
            method_overrides=new_ov,
            cascade_config=new_casc,
            sim_result=ws.sim_result,
            sim_signature=ws.sim_signature,
        )
    return Workspace(
        ws_id=ws_id,
        name=copy_name,
        switches=new_sw,
        kind=ws.kind,
        has_truth=ws.has_truth,
        method_overrides=new_ov,
        cascade_config=new_casc,
    )


def rename_workspace(
    workspaces: Dict[str, Workspace],
    ws_id: str,
    new_name: str,
) -> str:
    """Rename a workspace cleanly (deduplicating against sibling names)."""
    cleaned = new_name.strip()
    if not cleaned or ws_id not in workspaces:
        return workspaces[ws_id].name if ws_id in workspaces else ""
    siblings = [w.name for wid, w in workspaces.items() if wid != ws_id]
    final_name = unique_name(cleaned, siblings)
    workspaces[ws_id].name = final_name
    workspaces[ws_id].auto_named = False
    workspaces[ws_id].stamp["workspace_name"] = final_name
    return final_name


def delete_workspace(
    workspaces: Dict[str, Workspace],
    ws_id: str,
    default_step_id: str = "2",
) -> str:
    """Delete ws_id; if it was the last workspace, create one fresh empty workspace.

    Returns the new active workspace ID.
    """
    if ws_id in workspaces:
        del workspaces[ws_id]
    if not workspaces:
        fresh = create_workspace(step_id=default_step_id)
        workspaces[fresh.ws_id] = fresh
        return fresh.ws_id
    return next(iter(workspaces.keys()))


# ---------------------------------------------------------------------------
# Comparison Helpers (Part A3)
# ---------------------------------------------------------------------------
_SETTING_LABELS: Dict[str, str] = {
    "step_id": "Preset step",
    "static": "Static (no time)",
    "controller_closed": "Controller closed",
    "disturbance_on": "Disturbance h on",
    "hide_h": "Hide h",
    "hide_v": "Hide v",
    "hide_w": "Hide w",
    "hide_u": "Hide u",
    "hide_T": "Hide T",
    "hide_s": "Hide s",
    "interventions_on": "Interventions on",
    "faults_on": "Faults on",
    "hmm_wear_on": "HMM wear (6b)",
    "sampling_factor": "Sampling factor k",
    "speed_sensor_noise": "Speed sensor noise",
    "nonlinear_tension": "Nonlinear tension",
    "regime_changes": "Regime changes (ICP)",
    "F1_transport_delay": "F1: Transport delay",
    "delay_d": "Delay d",
    "F2_strong_self_dep": "F2: Slow dynamics",
    "F3_common_driver": "F3: Master speed s",
    "F4_cancelling_ff": "F4: Feedforward",
    "F5_weak_link": "F5: Weak link",
    "F6_near_det_sensor": "F6: Near-det sensor",
    "F7_second_sensor": "F7: Proxy sensor y2",
    "F8_alarm_logic": "F8: PLC alarm a",
    "F9_mult_nonlin": "F9: Mult. nonlin.",
    "F10_nonstationary": "F10: Start-up ramp",
    "Kp": "Kp",
    "Ki": "Ki",
    "g": "g (disturbance)",
    "a_h": "a_h (h persistence)",
    "T_ref": "T_ref",
    "sigma": "Noise sigma",
    "sigma_u": "Actuator sigma_u",
    "noise_type": "Noise distribution",
    "N": "N samples",
    "seed": "Seed",
    "f4_kf": "F4 kf override",
}


def _fmt_setting_val(v: Any) -> str:
    """Format heterogeneous setting values as clean Arrow-compatible strings."""
    if v is None:
        return "auto"
    if isinstance(v, bool):
        return "On" if v else "Off"
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def build_settings_diff_table(
    workspaces: Sequence[Workspace],
    show_all: bool = False,
) -> Tuple[pd.DataFrame, List[str]]:
    """Return (DataFrame[Setting, ws1, ws2, ...], differing_setting_labels).

    By default returns ONLY rows where at least two workspaces differ.
    """
    if not workspaces:
        return pd.DataFrame(), []

    all_dicts = [ws.switches.to_dict() for ws in workspaces]
    keys = list(all_dicts[0].keys())
    # Include any method_override keys across workspaces
    ov_keys = sorted(
        {
            f"method:{m}.{k}"
            for ws in workspaces
            for m, cfg in ws.method_overrides.items()
            if m != PHYSICS_OVERRIDE_KEY
            for k in cfg
        }
    )

    rows: List[Dict[str, Any]] = []
    diff_labels: List[str] = []

    if any(ws.kind == "csv" for ws in workspaces):
        src_vals = [
            f"CSV ({ws.csv_meta.get('filename', 'uploaded')})" if ws.kind == "csv" else f"Toy Step {ws.switches.step_id}"
            for ws in workspaces
        ]
        differs = len(set(src_vals)) > 1
        if differs:
            diff_labels.append("Data source")
        if show_all or differs:
            row_src: Dict[str, Any] = {"Setting": "Data source"}
            for ws, v in zip(workspaces, src_vals):
                row_src[ws.name] = v
            rows.append(row_src)

        diff_vals = [
            ("yes (Δx)" if ws.csv_meta.get("use_diff") else "no") if ws.kind == "csv" else "—"
            for ws in workspaces
        ]
        diff_differs = len(set(diff_vals)) > 1
        if diff_differs:
            diff_labels.append("Use changes (Δx)")
        if show_all or diff_differs:
            row_dx: Dict[str, Any] = {"Setting": "Use changes (Δx)"}
            for ws, v in zip(workspaces, diff_vals):
                row_dx[ws.name] = v
            rows.append(row_dx)

    for k in keys:
        vals = [d.get(k) for d in all_dicts]
        differs = len({repr(v) for v in vals}) > 1
        lbl = _SETTING_LABELS.get(k, k)
        if differs:
            diff_labels.append(lbl)
        if show_all or differs:
            row: Dict[str, Any] = {"Setting": lbl}
            for ws, v in zip(workspaces, vals):
                row[ws.name] = _fmt_setting_val(v)
            rows.append(row)

    unified_lags = [get_max_lag_override(ws.method_overrides) for ws in workspaces]
    any_lag_ov = any(
        MAX_LAG_PARAM_BY_METHOD.get(m) in cfg
        for ws in workspaces
        for m, cfg in ws.method_overrides.items()
    )
    if show_all or (any_lag_ov and len(set(unified_lags)) > 1):
        differs_lag = len(set(unified_lags)) > 1
        lag_lbl = "Max lag (all time-series methods)"
        if differs_lag:
            diff_labels.append(lag_lbl)
        row_lag: Dict[str, Any] = {"Setting": lag_lbl}
        for ws, lv in zip(workspaces, unified_lags):
            row_lag[ws.name] = str(lv)
        rows.append(row_lag)

    forb_lists = [", ".join(get_forbidden_targets(ws.method_overrides)) or "none" for ws in workspaces]
    forb_differs = len(set(forb_lists)) > 1
    if forb_differs:
        diff_labels.append("Inputs (no arrows into)")
    if show_all or forb_differs:
        row_forb: Dict[str, Any] = {"Setting": "Inputs (no arrows into)"}
        for ws, fv in zip(workspaces, forb_lists):
            row_forb[ws.name] = fv
        rows.append(row_forb)

    for ok in ov_keys:
        _, rest = ok.split(":", 1)
        m_name, param = rest.rsplit(".", 1)
        if MAX_LAG_PARAM_BY_METHOD.get(m_name) == param and m_name != "PCMCI-nonlinear":
            redundant = all(
                ws.method_overrides.get(m_name, {}).get(param) in (None, ul)
                for ws, ul in zip(workspaces, unified_lags)
            )
            if redundant:
                continue
        vals = [ws.method_overrides.get(m_name, {}).get(param, "default") for ws in workspaces]
        differs = len({repr(v) for v in vals}) > 1
        lbl = f"{m_name}: {param}"
        if differs:
            diff_labels.append(lbl)
        if show_all or differs:
            row = {"Setting": lbl}
            for ws, v in zip(workspaces, vals):
                row[ws.name] = _fmt_setting_val(v)
            rows.append(row)

    return pd.DataFrame(rows), diff_labels


def methods_run_in_any(workspaces: Sequence[Workspace]) -> List[str]:
    """Ordered list of methods (plus Ensemble when available) completed in at least one workspace."""
    seen = {
        m
        for ws in workspaces
        if ws.data_is_fresh()
        for m, r in ws.method_results.items()
        if r.status == "done"
    }
    has_ens = any(ws.get_comparable_result("Ensemble") is not None for ws in workspaces)
    has_casc = any(ws.get_comparable_result("Cascade") is not None for ws in workspaces)
    ordered = [m for m in ALL_DISCOVERY_METHODS if m in seen]
    for m in sorted(seen):
        if m not in ordered:
            ordered.append(m)
    if has_ens and "Ensemble" not in ordered:
        b_idx = next((i for i, m in enumerate(ordered) if str(m).startswith("Baseline:")), len(ordered))
        ordered.insert(b_idx, "Ensemble")
    if has_casc and "Cascade" not in ordered:
        b_idx = next((i for i, m in enumerate(ordered) if str(m).startswith("Baseline:")), len(ordered))
        ordered.insert(b_idx, "Cascade")
    return ordered


def build_compare_scores(
    workspaces: Sequence[Workspace],
    include_baselines: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build long tidy score DataFrame and formatted wide display DataFrame.

    When include_baselines is True, trivial baselines ('Baseline: all', 'Baseline: empty')
    are included automatically for every workspace with fresh data.
    """
    methods = methods_run_in_any(workspaces)
    if include_baselines:
        for b in ("Baseline: all", "Baseline: empty"):
            if b not in methods:
                methods.append(b)

    long_rows: List[Dict[str, Any]] = []
    wide_rows: List[Dict[str, Any]] = []

    for m_name in methods:
        wide_rec: Dict[str, Any] = {
            "Method": method_label(m_name),
            "Data type": METHOD_DATA_TYPE.get(m_name, "any"),
        }
        for ws in workspaces:
            sc: Optional[ScoreSummary] = None
            if not getattr(ws, "has_truth", True):
                wide_rec[ws.name] = "no truth (CSV)"
                continue
            if m_name in ("Ensemble", "Cascade"):
                sc = ws.score_for_method(m_name)
            elif ws.data_is_fresh() and ws.sim_result is not None:
                if m_name in ws.method_results and ws.method_results[m_name].status == "done":
                    sc = ws.score_for_method(m_name)
                elif include_baselines and m_name.startswith("Baseline:"):
                    bres = run_method(m_name, ws.sim_result)
                    sc = score_graph(bres.adj, ws.sim_result.truth, bres.undecided)
            elif include_baselines and m_name.startswith("Baseline:") and ws.get_comparable_result("Ensemble") is not None:
                tg = ws.current_truth()
                n_o = len(tg.observed_vars)
                b_adj = np.ones((n_o, n_o), dtype=int) if m_name == "Baseline: all" else np.zeros((n_o, n_o), dtype=int)
                np.fill_diagonal(b_adj, 0)
                sc = score_graph(b_adj, tg)

            if sc is not None:
                long_rows.append(
                    {
                        "workspace": ws.name,
                        "ws_id": ws.ws_id,
                        "preset": ws.switches.step_id,
                        "method": m_name,
                        "method_label": method_label(m_name),
                        "data_type": METHOD_DATA_TYPE.get(m_name, "any"),
                        "found": sc.found,
                        "wrong": sc.wrong,
                        "chain": sc.chain,
                        "missed": sc.missed,
                        "undecided": sc.undecided,
                        "f1_strict": sc.f1_strict,
                        "f1_lenient": sc.f1_lenient,
                        "ancestral_f1": sc.ancestral_f1,
                        "shd": sc.shd,
                    }
                )
                wide_rec[ws.name] = (
                    f"{sc.f1_strict:.2f} / {sc.f1_lenient:.2f}  "
                    f"(F={sc.found} W={sc.wrong} C={sc.chain} M={sc.missed})"
                )
            else:
                wide_rec[ws.name] = "not run"
        wide_rows.append(wide_rec)

    return pd.DataFrame(long_rows), pd.DataFrame(wide_rows)


def compute_two_workspace_diff(
    ws_a: Workspace,
    ws_b: Workspace,
    method_name: str,
) -> Dict[str, Any]:
    """Compare one method's drawn graph between two workspaces A and B.

    Aligns both graphs onto the canonical union of their variables (ALL_VARS order).
    Cell statuses:
      - "same_both":   drawn in both A and B
      - "only_a":      drawn in A only
      - "only_b":      drawn in B only
      - "empty":       drawn in neither (observable in both)
      - "unavailable": variable not observed in at least one workspace
      - "diag":        diagonal
    """
    res_a = ws_a.get_comparable_result(method_name)
    res_b = ws_b.get_comparable_result(method_name)
    if res_a is None or res_a.status != "done" or res_b is None or res_b.status != "done":
        return {"ready": False, "reason": f"{method_name} must be run in both workspaces."}

    obs_a = set(res_a.variables)
    obs_b = set(res_b.variables)
    union_set = obs_a | obs_b
    variables = [v for v in ALL_VARS if v in union_set] + [
        v for v in sorted(union_set) if v not in ALL_VARS
    ]
    n = len(variables)

    idx_a = {v: i for i, v in enumerate(res_a.variables)}
    idx_b = {v: i for i, v in enumerate(res_b.variables)}

    status = [["empty" for _ in range(n)] for _ in range(n)]
    counts = {"same_both": 0, "only_a": 0, "only_b": 0, "unavailable": 0}

    for i, src in enumerate(variables):
        for j, dst in enumerate(variables):
            if i == j:
                status[i][j] = "diag"
                continue
            in_a = src in obs_a and dst in obs_a
            in_b = src in obs_b and dst in obs_b
            if not (in_a and in_b):
                # Still show if drawn in the one where it exists
                drawn_a = bool(in_a and res_a.adj[idx_a[src], idx_a[dst]] == 1 and res_a.undecided[idx_a[src], idx_a[dst]] == 0)
                drawn_b = bool(in_b and res_b.adj[idx_b[src], idx_b[dst]] == 1 and res_b.undecided[idx_b[src], idx_b[dst]] == 0)
                if drawn_a:
                    status[i][j] = "only_a"
                    counts["only_a"] += 1
                elif drawn_b:
                    status[i][j] = "only_b"
                    counts["only_b"] += 1
                else:
                    status[i][j] = "unavailable"
                    counts["unavailable"] += 1
                continue

            drawn_a = bool(res_a.adj[idx_a[src], idx_a[dst]] == 1 and res_a.undecided[idx_a[src], idx_a[dst]] == 0)
            drawn_b = bool(res_b.adj[idx_b[src], idx_b[dst]] == 1 and res_b.undecided[idx_b[src], idx_b[dst]] == 0)
            if drawn_a and drawn_b:
                status[i][j] = "same_both"
                counts["same_both"] += 1
            elif drawn_a:
                status[i][j] = "only_a"
                counts["only_a"] += 1
            elif drawn_b:
                status[i][j] = "only_b"
                counts["only_b"] += 1
            else:
                status[i][j] = "empty"

    return {
        "ready": True,
        "variables": variables,
        "status": status,
        "counts": counts,
        "name_a": ws_a.name,
        "name_b": ws_b.name,
        "method_name": method_name,
    }


# ---------------------------------------------------------------------------
# Persistence: Save & Load Workspace Sets (Part A4 & Part B)
# ---------------------------------------------------------------------------
def save_workspaces(
    workspaces: Sequence[Workspace],
    set_name: str = "session",
    base_dir: Path = WORKSPACES_DIR,
) -> Path:
    """Save a collection of workspaces to workspaces/<timestamp>_<set_name>/."""
    base_dir.mkdir(parents=True, exist_ok=True)
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    folder_name = f"{ts}_{_slugify(set_name)}"
    target_dir = base_dir / folder_name
    k = 2
    while target_dir.exists():
        target_dir = base_dir / f"{folder_name}_{k}"
        k += 1
    target_dir.mkdir(parents=True, exist_ok=True)

    manifest_entries: List[Dict[str, Any]] = []
    for idx, ws in enumerate(workspaces, start=1):
        sub_name = f"{idx:02d}_{_slugify(ws.name)}"
        ws_dir = target_dir / sub_name
        ws_dir.mkdir(parents=True, exist_ok=True)

        # Preserve stamp if already built, otherwise build one
        if not ws.stamp:
            ws.refresh_stamp()

        settings_payload = {
            "ws_id": ws.ws_id,
            "name": ws.name,
            "auto_named": bool(getattr(ws, "auto_named", False)),
            "last_run_at": float(getattr(ws, "last_run_at", 0.0)),
            "kind": ws.kind,
            "has_truth": bool(ws.has_truth),
            "csv_meta": ws.csv_meta,
            "created_at": ws.created_at,
            "settings_summary": ws.settings_summary(),
            "switches": ws.switches.to_dict(),
            "method_overrides": ws.method_overrides,
            "cascade_config": ws.cascade_config,
            "status_label": ws.status_label(),
        }
        (ws_dir / "settings.json").write_text(
            json.dumps(settings_payload, indent=2), encoding="utf-8"
        )
        (ws_dir / "stamp.json").write_text(
            json.dumps(ws.stamp, indent=2), encoding="utf-8"
        )

        # Save simulation data & results as pickle (lossless numpy/pandas/MethodResult)
        state_payload = {
            "sim_result": ws.sim_result,
            "sim_signature": ws.sim_signature,
            "sim_interv_data": ws.sim_interv_data,
            "sim_step_responses": ws.sim_step_responses,
            "method_results": ws.method_results,
            "settings_changed_notice": ws.settings_changed_notice,
            "teaching_cache": ws.teaching_cache,
            "bridge_var_result": ws.bridge_var_result,
            "bridge_kalman_result": ws.bridge_kalman_result,
            "bridge_hmm_result": ws.bridge_hmm_result,
            "rc_live_result": ws.rc_live_result,
            "sweep_results": {k: v for k, v in ws.sweep_results.items() if k != "_job"},
            "stability_results": {k: v for k, v in ws.stability_results.items() if k != "_job"},
            "verify_results": {k: v for k, v in ws.verify_results.items() if k != "_job"},
            "ensemble_results": {k: v for k, v in ws.ensemble_results.items() if k != "_job"},
            "cascade_results": {k: v for k, v in ws.cascade_results.items() if k != "_job"},
        }
        with open(ws_dir / "state.pkl", "wb") as f:
            pickle.dump(state_payload, f, protocol=pickle.HIGHEST_PROTOCOL)

        manifest_entries.append(
            {
                "folder": sub_name,
                "name": ws.name,
                "preset": ws.switches.step_id,
                "status": ws.status_label(),
                "stamp_line": format_stamp_one_line(ws.stamp),
            }
        )

    manifest = {
        "set_name": set_name,
        "saved_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "n_workspaces": len(workspaces),
        "workspaces": manifest_entries,
    }
    (target_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return target_dir


def list_saved_workspace_sets(base_dir: Path = WORKSPACES_DIR) -> List[Dict[str, Any]]:
    """List available saved workspace sets sorted newest-first."""
    if not base_dir.exists():
        return []
    out: List[Dict[str, Any]] = []
    for sub in sorted(base_dir.iterdir(), reverse=True):
        mf = sub / "manifest.json"
        if sub.is_dir() and mf.is_file():
            try:
                data = json.loads(mf.read_text(encoding="utf-8"))
                out.append(
                    {
                        "path": sub,
                        "folder": sub.name,
                        "set_name": data.get("set_name", sub.name),
                        "saved_at": data.get("saved_at", ""),
                        "n_workspaces": int(data.get("n_workspaces", 0)),
                        "label": f"{sub.name} ({data.get('n_workspaces', 0)} workspaces · {data.get('saved_at', '')})",
                    }
                )
            except Exception:
                continue
    return out


def load_workspaces(
    set_dir: Path,
    existing_workspaces: Optional[Dict[str, Workspace]] = None,
) -> List[Workspace]:
    """Load saved workspaces as additional Workspace objects (never overwriting open ones)."""
    mf_path = set_dir / "manifest.json"
    manifest = json.loads(mf_path.read_text(encoding="utf-8"))
    taken_names = {w.name for w in (existing_workspaces or {}).values()}
    loaded: List[Workspace] = []

    for entry in manifest.get("workspaces", []):
        ws_dir = set_dir / entry["folder"]
        settings = json.loads((ws_dir / "settings.json").read_text(encoding="utf-8"))
        stamp_path = ws_dir / "stamp.json"
        saved_stamp = (
            json.loads(stamp_path.read_text(encoding="utf-8"))
            if stamp_path.is_file()
            else {}
        )
        sw = SimSwitches(**settings["switches"])
        restored_name = unique_name(settings["name"], taken_names)
        taken_names.add(restored_name)

        state: Dict[str, Any] = {}
        pkl_path = ws_dir / "state.pkl"
        if pkl_path.is_file():
            with open(pkl_path, "rb") as f:
                state = pickle.load(f)

        ws = Workspace(
            ws_id=f"ws_{uuid.uuid4().hex[:8]}",
            name=restored_name,
            switches=sw,
            kind=settings.get("kind", "toy"),
            auto_named=bool(settings.get("auto_named", False)),
            last_run_at=float(settings.get("last_run_at", 0.0)),
            has_truth=bool(settings.get("has_truth", True)),
            csv_meta=dict(settings.get("csv_meta", {})),
            created_at=settings.get("created_at", ""),
            method_overrides=settings.get("method_overrides", {}),
            cascade_config=settings.get("cascade_config", {}),
            sim_result=state.get("sim_result"),
            sim_signature=state.get("sim_signature"),
            sim_interv_data=state.get("sim_interv_data"),
            sim_step_responses=state.get("sim_step_responses"),
            method_results=state.get("method_results", {}),
            settings_changed_notice=bool(state.get("settings_changed_notice", False)),
            teaching_cache=state.get("teaching_cache", {}),
            bridge_var_result=state.get("bridge_var_result"),
            bridge_kalman_result=state.get("bridge_kalman_result"),
            bridge_hmm_result=state.get("bridge_hmm_result"),
            rc_live_result=state.get("rc_live_result"),
            sweep_results=state.get("sweep_results", {}),
            stability_results=state.get("stability_results", {}),
            verify_results=state.get("verify_results", {}),
            ensemble_results=state.get("ensemble_results", {}),
            cascade_results=state.get("cascade_results", {}),
            stamp=saved_stamp,
        )
        loaded.append(ws)
    return loaded
