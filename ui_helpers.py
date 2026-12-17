"""Pure UI state helpers for workflow progress strip, workspace tabs, method picker,
and Presentation / Story mode (Parts 2.1 - 2.3).

Kept free of Streamlit calls so every rule can be unit-tested cleanly with pytest.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from config import METHOD_DATA_TYPE, STEP_METADATA
from workspace import Workspace

# ---------------------------------------------------------------------------
# 2.4 Unified Number Formatting Helpers (scores, percentages, runtimes, deltas)
# ---------------------------------------------------------------------------
def fmt_score(val: Any) -> str:
    """Format a score (F1, precision, recall, Jaccard, MAP@3) to two decimals, e.g. '0.71'."""
    if val is None:
        return "—"
    try:
        f = float(val)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(f):
        return "—"
    return f"{f:.2f}"


def fmt_pct(val: Any, *, already_pct: bool = False) -> str:
    """Format a proportion (0..1) or percentage (0..100) as a whole-number percent, e.g. '95 %'."""
    if val is None:
        return "—"
    try:
        f = float(val)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(f):
        return "—"
    pct = f if already_pct else (100.0 * f)
    return f"{round(pct):.0f} %"


def fmt_runtime(seconds: Any) -> str:
    """Format a duration cleanly as '0.2 s', '1.5 s', or '2.1 min'."""
    if seconds is None:
        return "—"
    try:
        s = float(seconds)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(s) or s < 0.0:
        return "—"
    if s < 60.0:
        return f"{s:.1f} s"
    return f"{s / 60.0:.1f} min"


def fmt_delta(
    delta: Any,
    *,
    lower_is_better: bool = False,
    tol: float = 0.02,
    is_int: bool = False,
) -> Tuple[str, str]:
    """Format a change against a reference workspace and classify as 'better' | 'worse' | 'neutral'."""
    if delta is None:
        return ("", "neutral")
    try:
        d = float(delta)
    except (TypeError, ValueError):
        return ("", "neutral")
    if not math.isfinite(d):
        return ("", "neutral")
    txt = f"{d:+.0f}" if is_int else f"{d:+.2f}"
    if abs(d) <= tol + 1e-12:
        return (txt, "neutral")
    improved = (d < 0.0) if lower_is_better else (d > 0.0)
    return (txt, "better" if improved else "worse")


def build_compare_delta_table(
    long_df: pd.DataFrame,
    ws_names: Sequence[str],
    ref_ws_name: Optional[str],
    metric: str = "f1_strict",
) -> Tuple[pd.DataFrame, Dict[Tuple[int, str], str]]:
    """Build Compare score table showing value + delta vs ref_ws_name and per-cell tone map.

    Tones: 'ref', 'better', 'worse', 'neutral', 'empty'.
    """
    if long_df.empty:
        return pd.DataFrame(), {}

    lower_is_better = metric == "shd"
    is_int = metric == "shd"
    tol = 0.0 if is_int else 0.02

    methods_order = list(dict.fromkeys(long_df["method_label"].tolist()))
    dtype_map = dict(zip(long_df["method_label"], long_df["data_type"]))
    # Build lookup (method_label, workspace) -> metric value
    val_map: Dict[Tuple[str, str], float] = {}
    for _, r in long_df.iterrows():
        v = r.get(metric)
        if pd.notna(v):
            val_map[(str(r["method_label"]), str(r["workspace"]))] = float(v)

    rows: List[Dict[str, str]] = []
    tones: Dict[Tuple[int, str], str] = {}

    for row_idx, m_lbl in enumerate(methods_order):
        rec: Dict[str, str] = {
            "Method": m_lbl,
            "Data type": str(dtype_map.get(m_lbl, "any")),
        }
        ref_val = val_map.get((m_lbl, ref_ws_name)) if ref_ws_name else None

        for w_name in ws_names:
            val = val_map.get((m_lbl, w_name))
            if val is None:
                rec[w_name] = "—"
                tones[(row_idx, w_name)] = "empty"
                continue
            v_str = f"{val:.0f}" if is_int else fmt_score(val)
            if ref_ws_name and w_name == ref_ws_name:
                rec[w_name] = f"{v_str} (ref)"
                tones[(row_idx, w_name)] = "ref"
            elif ref_val is not None:
                d_str, tone = fmt_delta(val - ref_val, lower_is_better=lower_is_better, tol=tol, is_int=is_int)
                rec[w_name] = f"{v_str} ({d_str})"
                tones[(row_idx, w_name)] = tone
            else:
                rec[w_name] = v_str
                tones[(row_idx, w_name)] = "neutral"
        rows.append(rec)

    return pd.DataFrame(rows), tones

# ---------------------------------------------------------------------------
# 2.1 Workflow Progress Strip Logic
# ---------------------------------------------------------------------------
WORKFLOW_STAGES: Tuple[Tuple[str, str], ...] = (
    ("setup", "Set up"),
    ("simulate", "Simulate"),
    ("run", "Run methods"),
    ("results", "Look at results"),
)


def workflow_stage_state(
    ws: Workspace,
    selected_methods: Sequence[str] = (),
) -> Dict[str, Any]:
    """Compute stage statuses ('done' | 'current' | 'pending') and next primary action.

    Stages: Set up -> Simulate -> Run methods -> Look at results.
    """
    has_data = ws.data_is_fresh()
    done_m = ws.done_methods()
    ens_dict = getattr(ws, "ensemble_results", {}) or {}
    has_ens = (ens_dict.get("latest") is not None) or (ens_dict.get("stage1") is not None)
    has_casc = has_data and (getattr(ws, "cascade_results", {}) or {}).get("latest") is not None
    has_results = (
        has_data
        and (
            len(done_m) > 0
            or ws.bridge_kalman_result is not None
            or ws.rc_live_result is not None
            or has_casc
        )
    ) or has_ens

    if not has_data and not has_ens:
        stages = [
            {"id": "setup", "label": "Set up", "status": "done"},
            {"id": "simulate", "label": "Simulate", "status": "current"},
            {"id": "run", "label": "Run methods", "status": "pending"},
            {"id": "results", "label": "Look at results", "status": "pending"},
        ]
        next_action = "simulate"
        action_label = "▶ Simulate"
        action_enabled = True
        hint = "Generate data for this workspace's current settings."
    elif not has_results:
        sim_lbl = "Data loaded" if ws.kind == "csv" else "Simulate"
        stages = [
            {"id": "setup", "label": "Set up", "status": "done"},
            {"id": "simulate", "label": sim_lbl, "status": "done"},
            {"id": "run", "label": "Run methods", "status": "current"},
            {"id": "results", "label": "Look at results", "status": "pending"},
        ]
        next_action = "run_methods"
        action_label = "▶ Run selected methods"
        action_enabled = len(selected_methods) > 0
        hint = (
            f"Ready to run {len(selected_methods)} selected method(s)."
            if action_enabled
            else "Select one or more methods in the sidebar (or press ★ Recommended)."
        )
    else:
        sim_lbl = "Data loaded" if ws.kind == "csv" else "Simulate"
        stages = [
            {"id": "setup", "label": "Set up", "status": "done"},
            {"id": "simulate", "label": sim_lbl, "status": "done"},
            {"id": "run", "label": "Run methods", "status": "done"},
            {"id": "results", "label": "Look at results", "status": "current"},
        ]
        next_action = "view_results"
        action_label = "View Graphs →"
        action_enabled = True
        n_done = len(done_m)
        hint = (
            f"{n_done} method(s) finished — inspect Graphs, Scores, Stability, or Verify."
            if n_done > 0
            else "Results ready to inspect."
        )

    return {
        "stages": stages,
        "next_action": next_action,
        "action_label": action_label,
        "action_enabled": action_enabled,
        "hint": hint,
    }


def format_run_toast(run_timings: Sequence[Tuple[str, float]]) -> str:
    """Format a compact toast message when methods finish, e.g. 'Done: Granger 0.1 s · PCMCI+ 1.5 s'."""
    if not run_timings:
        return "Done."
    parts = [f"{name} {fmt_runtime(sec)}" for name, sec in run_timings]
    return "Done: " + " · ".join(parts)


# ---------------------------------------------------------------------------
# 2.2 Workspace Tab Helpers & Method Families
# ---------------------------------------------------------------------------
METHOD_FAMILIES: List[Tuple[str, List[str]]] = [
    ("i.i.d.", ["PC", "FCI", "GES", "DirectLiNGAM"]),
    (
        "Time series",
        [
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
        ],
    ),
    (
        "Interventions",
        [
            "Event study (actuators only, placebo)",
            "Event study (placebo)",
            "Event study (twin, simulator only)",
        ],
    ),
    ("Baselines", ["Baseline: all", "Baseline: empty"]),
]


def workspace_status_dot(ws: Workspace) -> Tuple[str, str, str]:
    """Return (dot_emoji, hex_color, short_state) for a workspace tab."""
    ens_dict = getattr(ws, "ensemble_results", {}) or {}
    if ens_dict.get("latest") is not None or ens_dict.get("stage1") is not None:
        return ("🟢", "#16A34A", "has results")
    if not ws.data_is_fresh():
        return ("⚪", "#94A3B8", "empty")
    if (
        len(ws.done_methods()) > 0
        or ws.bridge_kalman_result is not None
        or ws.rc_live_result is not None
        or (getattr(ws, "cascade_results", {}) or {}).get("latest") is not None
    ):
        return ("🟢", "#16A34A", "has results")
    return ("🔵", "#1E64C8", "simulated")


def truncate_tab_name(name: str, max_chars: int = 20) -> str:
    """Truncate long workspace names with an ellipsis while preserving trailing ' (k)' / ' (copy)' tags."""
    import re

    clean = name.strip()
    if len(clean) <= max_chars:
        return clean
    m = re.search(r"(\s*\([^()]{1,10}\))$", clean)
    if m and len(m.group(1)) + 5 < max_chars:
        suf = m.group(1)
        head_len = max_chars - len(suf) - 1
        return clean[: max(3, head_len)].rstrip() + "…" + suf
    return clean[: max(4, max_chars - 1)].rstrip() + "…"


def method_disabled_reason(ws: Workspace, method_name: str) -> str:
    """Return empty string if method is enabled on ws, else a short reason string."""
    m_dtype = METHOD_DATA_TYPE.get(method_name, "any")
    if m_dtype == "time series" and ws.switches.static:
        return "needs time series"
    if ws.kind == "csv":
        if method_name == "Event study (twin, simulator only)":
            return "simulator only"
        has_events = bool(ws.sim_result is not None and ws.sim_result.meta.get("csv_events"))
        if method_name.startswith("Event study") and not has_events:
            return "needs interventions CSV"
    return ""


def recommended_methods_for_workspace(ws: Workspace) -> List[str]:
    """Return enabled recommended discovery methods for a toy workspace's current preset."""
    if ws.kind == "csv":
        return []
    recs = STEP_METADATA.get(ws.switches.step_id, {}).get("default_methods", [])
    return [
        m
        for m in recs
        if (not m.startswith("Baseline:")) and (not method_disabled_reason(ws, m))
    ]


# ---------------------------------------------------------------------------
# 2.3 Presentation & Story Mode Helpers
# ---------------------------------------------------------------------------
STORY_STEPS: List[str] = ["1", "2", "2b", "3a", "3b", "4", "5", "6", "8"]


def story_step_has_results(ws: Workspace, step_id: str) -> bool:
    """Check whether workspace ws has cached results usable for Story mode step_id."""
    if ws.kind != "toy" or ws.switches.step_id != step_id or not ws.data_is_fresh():
        return False
    if step_id == "6":
        return ws.bridge_kalman_result is not None or len(ws.done_methods()) > 0
    return len(ws.done_methods()) > 0


def find_story_workspace(
    workspaces: Dict[str, Workspace],
    step_id: str,
) -> Optional[Workspace]:
    """Return the most recently run open workspace matching step_id, or None.

    Tie-breaks cleanly by insertion order (later workspace wins if timestamps match).
    """
    candidates: List[Tuple[float, int, Workspace]] = []
    for order_idx, ws in enumerate(workspaces.values()):
        if story_step_has_results(ws, step_id):
            candidates.append((float(getattr(ws, "last_run_at", 0.0)), order_idx, ws))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return candidates[0][2]


def story_talking_points(step_id: str) -> Dict[str, str]:
    """Return concise projector talking points derived strictly from STEP_METADATA."""
    meta = STEP_METADATA[step_id]
    return {
        "title": f"Step {step_id}: {meta['name']}",
        "adds": meta["adds"],
        "watch_for": meta["watch_for"],
    }
