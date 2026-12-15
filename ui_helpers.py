"""Pure UI state helpers for workflow progress strip, workspace tabs, method picker,
and Presentation / Story mode (Parts 2.1 - 2.3).

Kept free of Streamlit calls so every rule can be unit-tested cleanly with pytest.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from config import METHOD_DATA_TYPE, STEP_METADATA
from workspace import Workspace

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
    has_results = has_data and (
        len(done_m) > 0
        or ws.bridge_kalman_result is not None
        or ws.rc_live_result is not None
    )

    if not has_data:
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
    parts = [f"{name} {sec:.1f} s" for name, sec in run_timings]
    return "Done: " + " · ".join(parts)


# ---------------------------------------------------------------------------
# 2.2 Workspace Tab Helpers & Method Families
# ---------------------------------------------------------------------------
METHOD_FAMILIES: List[Tuple[str, List[str]]] = [
    ("i.i.d.", ["PC", "FCI", "GES", "DirectLiNGAM"]),
    ("Time series", ["Granger", "VAR-LiNGAM", "PCMCI+", "PCMCI+ (CMIknn)", "LPCMCI"]),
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
    if not ws.data_is_fresh():
        return ("⚪", "#94A3B8", "empty")
    if len(ws.done_methods()) > 0 or ws.bridge_kalman_result is not None or ws.rc_live_result is not None:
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
