"""Toy Causal Test Bed — Interactive Streamlit Application (Workspaces + Reproducibility Stamps).

Manual 3-stage workflow per workspace (nothing runs automatically):
  1. Choose or create a workspace, pick preset / switches, and click "Simulate"
  2. Tick methods and click "Run selected methods"
  3. Inspect Understand / Results tabs or compare multiple workspaces side by side in Compare

Run locally:
    streamlit run app.py
"""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cascade import (
    CASCADE_PRESETS,
    CASCADE_PRESET_ORDER,
    NATIVE_SPEED_GAIN_NOTES,
    SPLIT_EXPLANATION,
    TIME_FILTER_METHODS,
    TOO_LITTLE_DATA_WARNING,
    CascadeResult,
    build_cascade_comparison,
    cascade_data_type,
    cascade_evidence_group,
    cascade_flow_label,
    default_cascade_config,
    make_cascade_runner,
    make_stage,
    reset_cascade_config_and_state,
    run_cascade,
    stages_from_config,
    validate_cascade,
)
from cascade_recommend import (
    RecommendationReport,
    lookup_saved_benchmark_score,
    recommend_cascades,
)
from config import (
    ALL_VARS,
    COLORS,
    DATA_DIR,
    DEFAULT_PARAMS,
    FEATURE_TOOLTIPS,
    METHOD_CONFIG,
    METHOD_DATA_TYPE,
    METHOD_EVIDENCE_GROUP,
    RESULTS_DIR,
    STEP_METADATA,
    STEP_ORDER,
    SimSwitches,
    get_preset_switches,
    method_evidence_group,
    method_label,
)
from csv_loader import (
    find_companion_files,
    format_csv_row_summary,
    inspect_csv_dataframe,
    list_data_csv_files,
    parse_interventions_csv,
    parse_truth_graph_csv,
    prepare_csv_dataset,
    preview_csv_cleaning,
)
from ensemble import (
    ENSEMBLE_INFO_LINE,
    ENSEMBLE_LAG_NOTE,
    ENSEMBLE_RULES,
    ENSEMBLE_RULE_LABELS,
    EnsembleResult,
    append_ensemble_to_sweep,
    collect_cached_stabilities,
    combine_ensemble,
    compute_auto_weights,
    extract_method_stabilities_from_sweep,
    extract_verify_and_intervention_support,
    reset_ensemble_widget_state,
    store_stage1_cache,
)
from glossary import GLOSSARY_ENTRIES, search_glossary, term_badge_html, term_help
from methods import METHOD_CARDS, diagnose_broken_assumption
from methods.event_study import compute_step_responses
from methods.root_cause import FAULT_TYPES, run_root_cause_study
from methods.runner import ALL_DISCOVERY_METHODS, run_method
from methods.state_space import run_hmm_roller_wear, run_kalman_tension
from methods.teaching import (
    TeachingTrace,
    check_teaching_parity,
    trace_direct_lingam,
    trace_event_study,
    trace_granger,
    trace_kalman,
    trace_pc,
    trace_pcmci_plus,
)
from plots import (
    FOUND_ACCESSIBLE_COLOR,
    export_adjacency_grid_png_bytes,
    export_compare_matrices_png_bytes,
    plot_adjacency_matrix,
    plot_cascade_funnel_chart,
    plot_cascade_stage_matrix,
    plot_cascade_time_windows,
    plot_compare_scores_bar,
    plot_compare_variable_timeseries,
    plot_confusion_matrix,
    plot_cross_step_f1,
    plot_dbn_unrolled,
    plot_ensemble_f1_vs_k,
    plot_ensemble_matrix,
    plot_event_shifts_frame,
    plot_f1_bar_chart,
    plot_granger_residuals_frame,
    plot_hmm_decoding,
    plot_kalman_recovery,
    plot_kalman_step_frame,
    plot_network_view,
    plot_not_run_placeholder,
    plot_stability_heatmap,
    plot_step_responses,
    plot_sweep_count_curve,
    plot_sweep_f1_curve,
    plot_teaching_flowchart,
    plot_teaching_graph_frame,
    plot_timeseries,
    plot_true_graph_diagram,
    plot_weighted_matrix,
    plot_workspace_diff_matrix,
)
from scoring import ScoreSummary, build_drawn_only_status_matrix, build_full_status_matrix, score_graph
from simulate import (
    compute_f4_kf,
    get_effective_dynamics,
    simulate,
    simulate_interventions,
)
from stamp import (
    dataframe_to_stamped_csv,
    format_compare_stamp_one_line,
    format_stamp_one_line,
)
from sweep import (
    SWEEP_PARAMS,
    SweepJob,
    SweepResult,
    aggregate_sweep_results,
    compute_break_points,
    compute_stability_summary,
    estimate_runtime_sec,
    pilot_runtime_sec,
    evaluate_stability_selection,
    generate_sweep_values,
)
from truth import TrueGraphResult, do_cut_matrix, true_graph
from ui_helpers import (
    METHOD_FAMILIES,
    STORY_STEPS,
    build_compare_delta_table,
    find_story_workspace,
    fmt_delta,
    fmt_pct,
    fmt_runtime,
    fmt_score,
    format_run_toast,
    method_disabled_reason,
    recommended_methods_for_workspace,
    story_talking_points,
    truncate_tab_name,
    workflow_stage_state,
    workspace_status_dot,
)
from verify import ALL_CHECK_IDS, CheckResult, run_verification_check
from workspace import (
    MAX_LAG_DEFAULT,
    MAX_LAG_MAX,
    MAX_LAG_MIN,
    MAX_LAG_PARAM_BY_METHOD,
    PCMCI_NL_MAX_TAU,
    PHYSICS_OVERRIDE_KEY,
    apply_max_lag_override,
    auto_name_for_step,
    Workspace,
    build_compare_scores,
    build_settings_diff_table,
    compute_two_workspace_diff,
    create_csv_workspace,
    create_workspace,
    default_forbidden_inputs,
    delete_workspace,
    duplicate_workspace,
    format_method_lag_tag,
    get_forbidden_targets,
    get_max_lag_override,
    get_method_cfg_override,
    list_saved_workspace_sets,
    load_workspaces,
    methods_run_in_any,
    rename_workspace,
    save_workspaces,
    set_forbidden_targets,
)

# ---------------------------------------------------------------------------
# Navigation Structure (3 groups, max 5 tabs each — projector-friendly)
# ---------------------------------------------------------------------------
NAV_GROUPS: Dict[str, List[str]] = {
    "Understand": ["System", "Data", "How it works", "Why?", "Bridge"],
    "Results": ["Graphs", "Scores", "Ensemble", "Cascade", "Root cause"],
    "Compare & check": ["Compare", "Sweep", "Stability", "Verify"],
}

# ---------------------------------------------------------------------------
# Page Config & Ghent University Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Toy Causal Test Bed — CausAICA",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"""
    <style>
        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            color: {COLORS['truth']};
        }}
        header[data-testid="stHeader"] {{
            background: transparent !important;
            height: 0 !important;
            min-height: 0 !important;
            overflow: visible !important;
            pointer-events: none;
        }}
        header[data-testid="stHeader"] button {{
            pointer-events: auto;
        }}
        [data-testid="stToolbar"] {{
            background: transparent !important;
            pointer-events: none !important;
        }}
        [data-testid="stToolbarActions"],
        [data-testid="stMainMenu"],
        [data-testid="stDecoration"],
        [data-testid="stAppDeployButton"] {{
            display: none !important;
        }}
        [data-testid="stExpandSidebarButton"] {{
            position: fixed !important;
            top: 10px !important;
            left: 10px !important;
            z-index: 999999 !important;
            pointer-events: auto !important;
            background: #FFFFFF !important;
            border: 1px solid #CBD5E1 !important;
            border-radius: 6px !important;
            box-shadow: 0 1px 4px rgba(14, 42, 82, 0.14) !important;
            color: {COLORS['truth']} !important;
        }}
        [data-testid="stExpandSidebarButton"]:hover {{
            background: #EEF4FC !important;
            border-color: {COLORS['found']} !important;
        }}
        .block-container {{
            padding-top: 1.35rem !important;
            padding-left: 2.25rem !important;
            padding-right: 2.25rem !important;
            padding-bottom: 2rem;
        }}
        section[data-testid="stSidebar"]:not([data-collapsed="true"]) {{
            min-width: 320px !important;
            width: 320px !important;
        }}
        section[data-testid="stSidebar"][data-collapsed="true"] {{
            min-width: 0 !important;
            width: 0 !important;
            overflow: hidden !important;
        }}
        section[data-testid="stSidebar"] > div:first-child {{
            padding-top: 1.1rem !important;
        }}
        /* Compact wrapping pill tabs for workspaces (grows vertically as workspaces are added) */
        .st-key-ws_pill_strip {{
            display: flex !important;
            flex-direction: row !important;
            flex-wrap: wrap !important;
            align-items: center !important;
            gap: 6px !important;
            background: #F8FAFD;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 6px 8px !important;
            overflow: visible !important;
            max-width: 100%;
        }}
        .st-key-ws_pill_strip > div {{
            flex: 0 0 auto !important;
            width: auto !important;
            min-width: 0 !important;
            max-width: none !important;
        }}
        .st-key-ws_pill_strip [data-testid="stPopover"],
        .st-key-ws_pill_strip [data-testid="stPopover"] > div,
        .st-key-ws_pill_strip [data-testid="stButton"] {{
            width: auto !important;
            display: inline-flex !important;
        }}
        .st-key-ws_pill_strip button {{
            width: auto !important;
            border-radius: 999px !important;
            padding: 0.20rem 0.72rem !important;
            min-height: 30px !important;
            height: 30px !important;
            font-size: 0.84rem !important;
            line-height: 1.2 !important;
            white-space: nowrap !important;
            box-shadow: none !important;
        }}
        .st-key-ws_pill_strip [data-testid="stPopover"] span[data-testid="stIconMaterial"],
        .st-key-ws_pill_strip [data-testid="stPopover"] svg {{
            display: none !important;
        }}
        /* Separate right-aligned compact toolbar actions (distinct from workspace pills) */
        .st-key-ws_actions_bar {{
            display: flex !important;
            flex-direction: row !important;
            flex-wrap: nowrap !important;
            align-items: center !important;
            justify-content: flex-end !important;
            gap: 6px !important;
            padding: 3px 0 !important;
        }}
        .st-key-ws_actions_bar > div {{
            flex: 0 0 auto !important;
            width: auto !important;
        }}
        .st-key-ws_actions_bar button {{
            width: auto !important;
            border-radius: 6px !important;
            padding: 0.22rem 0.58rem !important;
            min-height: 30px !important;
            height: 30px !important;
            font-size: 0.82rem !important;
            line-height: 1.2 !important;
            white-space: nowrap !important;
            color: {COLORS['truth']} !important;
            border: 1px solid #DCE4F0 !important;
            background: #FFFFFF !important;
        }}
        .st-key-ws_actions_bar button:hover {{
            background: #EEF4FC !important;
            border-color: {COLORS['found']} !important;
        }}
        .wf-strip {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 8px;
            padding: 0.42rem 0.75rem;
            background: #F6F9FE;
            border: 1px solid #D6E3F5;
            border-radius: 8px;
            font-size: 0.90rem;
        }}
        .wf-step {{
            display: inline-flex;
            align-items: center;
            gap: 5px;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            font-weight: 600;
            font-size: 0.86rem;
        }}
        .wf-done {{
            background: #E8F5E9;
            color: #166534;
            border: 1px solid #BBF7D0;
        }}
        .wf-current {{
            background: {COLORS['found']};
            color: #FFFFFF;
            border: 1px solid {COLORS['truth']};
        }}
        .wf-pending {{
            background: #F1F5F9;
            color: #64748B;
            border: 1px solid #E2E8F0;
        }}
        .wf-arrow {{
            color: #94A3B8;
            font-weight: 700;
        }}
        .story-talk-box {{
            border-left: 6px solid {COLORS['found']};
            background: #F4F8FF;
            padding: 0.95rem 1.25rem;
            border-radius: 8px;
            margin: 0.5rem 0 1.0rem 0;
            font-size: 1.15rem;
            line-height: 1.5;
        }}
        h1, h2, h3 {{
            color: {COLORS['truth']};
            letter-spacing: -0.01em;
        }}
        .ugent-banner {{
            border-left: 5px solid {COLORS['found']};
            background: #F6F8FC;
            padding: 0.7rem 1.0rem;
            border-radius: 6px;
            margin-bottom: 0.8rem;
            font-size: 0.99rem;
        }}
        .ugent-warn {{
            border-left: 5px solid {COLORS['chain']};
            background: #FFFDF0;
            padding: 0.7rem 1.0rem;
            border-radius: 6px;
            margin-bottom: 0.8rem;
            font-size: 0.98rem;
        }}
        .method-card {{
            border: 1px solid #DDE5F0;
            border-top: 4px solid {COLORS['found']};
            border-radius: 8px;
            padding: 0.9rem 1.05rem;
            background: #FFFFFF;
            margin-bottom: 0.9rem;
            box-shadow: 0 1px 3px rgba(14, 42, 82, 0.05);
        }}
        .method-card h4 {{
            margin: 0 0 0.45rem 0;
            color: {COLORS['truth']};
        }}
        .method-card p {{
            margin: 0.25rem 0;
            font-size: 0.94rem;
            line-height: 1.42;
        }}
        .step-caption {{
            border-left: 5px solid {COLORS['found']};
            background: #F0F6FF;
            padding: 0.75rem 1.05rem;
            border-radius: 6px;
            font-size: 1.04rem;
            font-weight: 500;
            color: {COLORS['truth']};
            margin: 0.6rem 0 0.8rem 0;
        }}
        .legend-row {{
            display: flex;
            flex-wrap: wrap;
            gap: 14px;
            align-items: center;
            padding: 0.55rem 0.85rem;
            background: #F8FAFD;
            border: 1px solid #E2E8F0;
            border-radius: 6px;
            margin-bottom: 0.8rem;
            font-size: 0.92rem;
        }}
        .legend-chip {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            font-weight: 500;
        }}
        .legend-box {{
            width: 17px;
            height: 17px;
            border-radius: 3px;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-size: 11px;
            font-weight: 800;
            line-height: 1;
            border: 1px solid #CBD5E1;
            box-sizing: border-box;
        }}
        .term-wrap {{
            display: inline-flex;
            align-items: center;
            gap: 3px;
            cursor: help;
        }}
        .term-q {{
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 14px;
            height: 14px;
            border-radius: 999px;
            background: #E8EFFA;
            border: 1px solid #B7CBE8;
            color: {COLORS['truth']};
            font-size: 10px;
            font-weight: 700;
            line-height: 1;
            cursor: help;
        }}
        .glossary-card {{
            border: 1px solid #E2E8F0;
            border-left: 4px solid {COLORS['found']};
            border-radius: 6px;
            padding: 0.65rem 0.85rem;
            margin-bottom: 0.55rem;
            background: #FAFCFF;
        }}
        .glossary-card h5 {{
            margin: 0 0 0.25rem 0;
            color: {COLORS['truth']};
            font-size: 1.0rem;
        }}
        .glossary-card p {{
            margin: 0.15rem 0;
            font-size: 0.9rem;
            line-height: 1.4;
        }}
        .ws-meta-pill {{
            display: inline-block;
            background: #EEF4FC;
            color: {COLORS['truth']};
            border: 1px solid #D3E1F5;
            border-radius: 5px;
            padding: 0.2rem 0.55rem;
            font-size: 0.86rem;
            font-weight: 500;
            margin-bottom: 0.25rem;
        }}
        .nav-bar-box {{
            background: #F8FAFD;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 0.55rem 0.8rem 0.35rem 0.8rem;
            margin-bottom: 0.85rem;
        }}
        /* Compact ? Glossary & ⓘ Run details trigger pills */
        .st-key-hdr_controls {{
            display: flex !important;
            flex-direction: row !important;
            align-items: center !important;
            justify-content: flex-end !important;
            gap: 10px !important;
            padding-top: 0.65rem !important;
        }}
        .st-key-hdr_controls > div {{
            flex: 0 0 auto !important;
            width: auto !important;
        }}
        .st-key-hdr_controls button {{
            border-radius: 999px !important;
            min-height: 30px !important;
            height: 30px !important;
            padding: 0.15rem 0.7rem !important;
            font-size: 0.84rem !important;
            white-space: nowrap !important;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Workspace Session-State Helpers (zero leakage across workspaces)
# ---------------------------------------------------------------------------
def _ws_key(ws_id: str, suffix: str) -> str:
    return f"{ws_id}_{suffix}"


def _ensure_cascade_cfg(ws: Workspace) -> Dict[str, Any]:
    """Return ws.cascade_config, initializing the default for the workspace's data type if empty."""
    if not ws.cascade_config or not isinstance(ws.cascade_config, dict) or not ws.cascade_config.get("stages"):
        ws.cascade_config = default_cascade_config(is_static=bool(ws.switches.static))
    return ws.cascade_config


def _cascade_is_compatible(ws: Workspace, cfg: Dict[str, Any]) -> bool:
    stages = stages_from_config(cfg)
    if not any(s.filter_type == "links" for s in stages):
        return False
    if ws.switches.static and cascade_data_type(stages) == "time series":
        return False
    return True


def _clear_cascade_widget_keys(ws_id: str) -> None:
    prefix = f"{ws_id}_casc_"
    for k in [key for key in list(st.session_state.keys()) if str(key).startswith(prefix)]:
        del st.session_state[k]


def _sync_widget_keys_from_workspace(
    ws: Workspace,
    overwrite: bool = False,
    include_preset: bool = True,
) -> None:
    """Populate per-workspace Streamlit widget keys from ws.switches."""
    d = ws.switches.to_dict()
    for k, v in d.items():
        if k == "f4_kf":
            continue
        wkey = _ws_key(ws.ws_id, f"sw_{k}")
        if overwrite or wkey not in st.session_state:
            st.session_state[wkey] = v
    if include_preset:
        pkey = _ws_key(ws.ws_id, "preset_sel")
        if overwrite or pkey not in st.session_state:
            st.session_state[pkey] = ws.switches.step_id


def _request_active_workspace(ws_id: str) -> None:
    """Schedule switching active workspace on the next rerun (before selector instantiation)."""
    st.session_state["_pending_active_ws"] = ws_id
    st.session_state["confirm_delete_ws"] = None
    st.session_state["rename_mode_ws"] = None


def _cleanup_ws_widget_keys(ws_id: str) -> None:
    prefix = f"{ws_id}_"
    for k in [key for key in list(st.session_state.keys()) if str(key).startswith(prefix)]:
        del st.session_state[k]


def _init_state() -> None:
    if "workspaces" not in st.session_state or not st.session_state["workspaces"]:
        ws0 = create_workspace(step_id="2")
        st.session_state["workspaces"] = {ws0.ws_id: ws0}
        st.session_state["active_ws"] = ws0.ws_id
        _sync_widget_keys_from_workspace(ws0, overwrite=True)

    workspaces: Dict[str, Workspace] = st.session_state["workspaces"]
    pending_ws = st.session_state.pop("_pending_active_ws", None)
    if pending_ws in workspaces:
        st.session_state["active_ws"] = pending_ws
        st.session_state["ws_selector_box"] = pending_ws
    if st.session_state.get("active_ws") not in workspaces:
        st.session_state["active_ws"] = next(iter(workspaces.keys()))
    if st.session_state.get("ws_selector_box") not in workspaces:
        st.session_state["ws_selector_box"] = st.session_state["active_ws"]

    # Pending navigation switch (e.g. auto-switch to Results -> Graphs after running methods)
    pending_nav = st.session_state.pop("_pending_nav", None)
    if isinstance(pending_nav, tuple) and len(pending_nav) == 2:
        p_grp, p_tab = pending_nav
        if p_grp in NAV_GROUPS and p_tab in NAV_GROUPS[p_grp]:
            st.session_state["nav_group"] = p_grp
            st.session_state[f"nav_tab_{p_grp}"] = p_tab

    # Navigation state remembered across workspace switches
    if "nav_group" not in st.session_state or st.session_state["nav_group"] not in NAV_GROUPS:
        st.session_state["nav_group"] = "Understand"
    for grp, tabs in NAV_GROUPS.items():
        tkey = f"nav_tab_{grp}"
        if tkey not in st.session_state or st.session_state[tkey] not in tabs:
            st.session_state[tkey] = tabs[0]

    ui_defaults = {
        "show_saved_20": False,
        "show_saved_rc": False,
        "confirm_delete_ws": None,
        "rename_mode_ws": None,
        "eq_align": "Left",
        "csv_wizard_open": False,
        "presentation_mode": False,
        "pres_view_mode": "Current tab",
        "story_idx": 0,
        "story_show_saved_20": False,
        "story_display_mode": "Graphs",
    }
    for k, v in ui_defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    pending_toast = st.session_state.pop("_pending_toast", None)
    if pending_toast:
        st.toast(str(pending_toast))


def _build_switches_from_ws_widgets(ws: Workspace) -> SimSwitches:
    wid = ws.ws_id
    return SimSwitches(
        step_id=str(st.session_state[_ws_key(wid, "preset_sel")]),
        static=bool(st.session_state[_ws_key(wid, "sw_static")]),
        controller_closed=bool(st.session_state[_ws_key(wid, "sw_controller_closed")]),
        disturbance_on=bool(st.session_state[_ws_key(wid, "sw_disturbance_on")]),
        hide_h=bool(st.session_state[_ws_key(wid, "sw_hide_h")]),
        hide_v=bool(st.session_state[_ws_key(wid, "sw_hide_v")]),
        hide_w=bool(st.session_state[_ws_key(wid, "sw_hide_w")]),
        hide_u=bool(st.session_state[_ws_key(wid, "sw_hide_u")]),
        hide_T=bool(st.session_state[_ws_key(wid, "sw_hide_T")]),
        hide_s=bool(st.session_state[_ws_key(wid, "sw_hide_s")]),
        interventions_on=bool(st.session_state[_ws_key(wid, "sw_interventions_on")]),
        faults_on=bool(st.session_state[_ws_key(wid, "sw_faults_on")]),
        hmm_wear_on=bool(st.session_state[_ws_key(wid, "sw_hmm_wear_on")]),
        sampling_factor=int(st.session_state[_ws_key(wid, "sw_sampling_factor")]),
        speed_sensor_noise=bool(st.session_state[_ws_key(wid, "sw_speed_sensor_noise")]),
        nonlinear_tension=bool(st.session_state[_ws_key(wid, "sw_nonlinear_tension")]),
        regime_changes=bool(st.session_state.get(_ws_key(wid, "sw_regime_changes"), False)),
        F1_transport_delay=bool(st.session_state[_ws_key(wid, "sw_F1_transport_delay")]),
        delay_d=int(st.session_state[_ws_key(wid, "sw_delay_d")]),
        F2_strong_self_dep=bool(st.session_state[_ws_key(wid, "sw_F2_strong_self_dep")]),
        F3_common_driver=bool(st.session_state[_ws_key(wid, "sw_F3_common_driver")]),
        F4_cancelling_ff=bool(st.session_state[_ws_key(wid, "sw_F4_cancelling_ff")]),
        F5_weak_link=bool(st.session_state[_ws_key(wid, "sw_F5_weak_link")]),
        F6_near_det_sensor=bool(st.session_state[_ws_key(wid, "sw_F6_near_det_sensor")]),
        F7_second_sensor=bool(st.session_state[_ws_key(wid, "sw_F7_second_sensor")]),
        F8_alarm_logic=bool(st.session_state[_ws_key(wid, "sw_F8_alarm_logic")]),
        F9_mult_nonlin=bool(st.session_state[_ws_key(wid, "sw_F9_mult_nonlin")]),
        F10_nonstationary=bool(st.session_state[_ws_key(wid, "sw_F10_nonstationary")]),
        Kp=float(st.session_state[_ws_key(wid, "sw_Kp")]),
        Ki=float(st.session_state[_ws_key(wid, "sw_Ki")]),
        g=float(st.session_state[_ws_key(wid, "sw_g")]),
        a_h=float(st.session_state[_ws_key(wid, "sw_a_h")]),
        T_ref=float(st.session_state[_ws_key(wid, "sw_T_ref")]),
        sigma=float(st.session_state[_ws_key(wid, "sw_sigma")]),
        sigma_u=float(st.session_state[_ws_key(wid, "sw_sigma_u")]),
        sigma_m=float(st.session_state.get(_ws_key(wid, "sw_sigma_m"), DEFAULT_PARAMS["sigma_m"])),
        noise_type=str(st.session_state[_ws_key(wid, "sw_noise_type")]),
        N=int(st.session_state[_ws_key(wid, "sw_N")]),
        seed=int(st.session_state[_ws_key(wid, "sw_seed")]),
    )


def _render_equations_latex(
    sw: SimSwitches,
    tg: TrueGraphResult,
    align: str = "Left",
) -> str:
    """Build LaTeX block for current step's equations with hidden variables greyed out."""
    hid = set(tg.hidden_vars)

    def sym(name: str) -> str:
        tex = r"v_{\mathrm{ref}}" if name == "v_ref" else (r"y_2" if name == "y2" else name)
        if name in hid:
            return r"\color{#9AA8BC}{" + tex + "}"
        return tex

    lines: List[str] = []
    if sw.static:
        if sw.disturbance_on:
            lines.append(rf"{sym('h')} = e_h")
        if sw.F3_common_driver:
            lines.append(rf"{sym('s')} = e_s")
        lines.append(
            rf"{sym('v_ref')} = {sym('s')} + e_{{v_{{\mathrm{{ref}}}}}}"
            if sw.F3_common_driver
            else rf"{sym('v_ref')} = e_{{v_{{\mathrm{{ref}}}}}}"
        )
        lines.append(
            rf"{sym('u')} = 0.5\,{sym('s')} + e_u" if sw.F3_common_driver else rf"{sym('u')} = e_u"
        )
        h_term = rf" + {sw.g:.2f}\,{sym('h')}" if sw.disturbance_on else ""
        lines.append(rf"{sym('v')} = 0.8\,{sym('v_ref')}{h_term} + e_v")
        f5 = rf" + 0.05\,{sym('v_ref')}" if sw.F5_weak_link else ""
        lines.append(rf"{sym('w')} = 0.8\,{sym('u')}{h_term}{f5} + e_w")
        diff_expr = (
            rf"0.7\,\tanh(2({sym('w')}-{sym('v')}))/2"
            if sw.nonlinear_tension
            else rf"0.7\,({sym('w')} - {sym('v')})"
        )
        lines.append(rf"{sym('T')} = {diff_expr} + e_T")
        lines.append(rf"{sym('y')} = {sym('T')} + e_y")
    else:
        dyn = get_effective_dynamics(sw)
        d = int(sw.delay_d) if sw.F1_transport_delay else 1
        lag_txt = f"t-{d}"
        if sw.disturbance_on:
            lines.append(rf"{sym('h')}[t] = {dyn['a_h']:.2f}\,{sym('h')}[t-1] + e_h")
        if sw.F3_common_driver:
            ramp_txt = r" + \mathrm{ramp}(t)" if sw.F10_nonstationary else ""
            lines.append(rf"{sym('s')}[t] = s_{{\mathrm{{steps}}}}[t]{ramp_txt}")
            lines.append(rf"{sym('v_ref')}[t] = {sym('s')}[t] + \mathrm{{trim}}[t]")
        elif sw.F10_nonstationary:
            lines.append(rf"{sym('v_ref')}[t] = v_{{\mathrm{{ref,steps}}}}[t] + \mathrm{{ramp}}(t)")

        hv = rf" + {dyn['g_v']:.3f}\,{sym('h')}[t-1]" if sw.disturbance_on else ""
        hw = rf" + {dyn['g_w']:.3f}\,{sym('h')}[t-1]" if sw.disturbance_on else ""
        f5 = rf" + {dyn['f5_gain']:.4f}\,{sym('v_ref')}[t-1]" if sw.F5_weak_link else ""
        lines.append(rf"{sym('v')}[t] = {dyn['a_v']:.2f}\,{sym('v')}[t-1] + {dyn['b_vref_v']:.3f}\,{sym('v_ref')}[t-1]{hv} + e_v")
        lines.append(rf"{sym('w')}[t] = {dyn['a_w']:.2f}\,{sym('w')}[t-1] + {dyn['b_uw']:.3f}\,{sym('u')}[t-1]{hw}{f5} + e_w")

        diff_expr = (
            rf"{dyn['b_T']:.3f}\,\tanh\!\big(2({sym('w')}[{lag_txt}] - {sym('v')}[{lag_txt}])\big)/2"
            if sw.nonlinear_tension
            else rf"{dyn['b_T']:.3f}\,({sym('w')}[{lag_txt}] - {sym('v')}[{lag_txt}])"
        )
        if sw.F9_mult_nonlin and sw.disturbance_on:
            diff_expr += rf"\,(1 + 0.5\,{sym('h')}[t-1])"
        lines.append(rf"{sym('T')}[t] = {dyn['a_T']:.2f}\,{sym('T')}[t-1] + {diff_expr} + e_T")

        sig_y = DEFAULT_PARAMS["sigma_y_det"] if sw.F6_near_det_sensor else sw.sigma
        lines.append(rf"{sym('y')}[t] = {sym('T')}[t] + e_y \quad (\sigma_y = {sig_y:g})")
        if sw.F7_second_sensor:
            lines.append(rf"{sym('y2')}[t] = {sym('T')}[t-1] + e_{{y_2}}")
        if sw.F8_alarm_logic:
            lines.append(rf"{sym('a')}[t] = \mathbf{{1}}[{sym('y')}[t] > 1.0]")

        if sw.controller_closed:
            lines.append(rf"\mathrm{{err}}[t] = {sw.T_ref:.1f} - {sym('y')}[t]")
            lines.append(
                rf"u_{{\mathrm{{PI}}}}[t] = u_{{\mathrm{{PI}}}}[t-1] + {sw.Kp:.2f}\,(\mathrm{{err}}[t]-\mathrm{{err}}[t-1]) + {sw.Ki:.3f}\,\mathrm{{err}}[t]"
            )
            extras = ""
            if sw.F3_common_driver:
                extras += rf" + 0.5\,{sym('s')}[t]"
            if sw.F4_cancelling_ff:
                kf = compute_f4_kf(sw)
                extras += rf" + {kf:.2f}\,{sym('v')}[t-1]"
            if sw.F8_alarm_logic:
                extras += rf" - 0.5\,{sym('a')}[t]"
            lines.append(rf"{sym('u')}[t] = u_{{\mathrm{{PI}}}}[t]{extras} + e_u \quad (\sigma_u = {sw.sigma_u:g})")
        else:
            s_add = rf" + 0.5\,{sym('s')}[t]" if sw.F3_common_driver else ""
            lines.append(rf"{sym('u')}[t] = u_{{\mathrm{{steps}}}}[t]{s_add} \quad (\text{{open loop}})")

    if align == "Left":
        body = r" \\ ".join("& " + ln for ln in lines)
        return r"\begin{aligned}" + body + r"\end{aligned}"
    if align == "Middle":
        return r"\begin{gathered}" + r" \\ ".join(lines) + r"\end{gathered}"
    return r"\begin{aligned}" + r" \\ ".join(lines) + r"\end{aligned}"


def _render_color_legend(has_truth: bool = True, has_forbidden: bool = False) -> None:
    """Colour- and symbol-accessible legend with '?' tooltips (Parts 2.5 & 2.6)."""
    if has_truth:
        # (label, bg_hex, fg_hex, symbol, glossary_term_or_None, extra_box_css)
        items = [
            ("Truth", COLORS["truth"], "#FFFFFF", "●", None, "box-shadow: inset 0 0 0 2px #FFFFFF;"),
            ("Found (TP)", FOUND_ACCESSIBLE_COLOR, "#FFFFFF", "✓", None, ""),
            ("Missed (FN)", COLORS["missed"], "#0E2A52", "", "missed", ""),
            ("Wrong (FP)", COLORS["wrong"], "#0E2A52", "×", "wrong", ""),
            ("Chain (indirect)", COLORS["chain"], "#0E2A52", "⇢", "chain", ""),
            ("Undecided", COLORS["undecided"], "#0E2A52", "○", "undecided", ""),
            ("Hidden var", COLORS["hidden"], "#475569", "", None, ""),
        ]
    else:
        items = [
            ("Drawn arrow", FOUND_ACCESSIBLE_COLOR, "#FFFFFF", "●", None, ""),
            ("Undecided", COLORS["undecided"], "#0E2A52", "○", "undecided", ""),
        ]
    if has_forbidden:
        items.append(("Forbidden (no arrows in)", "#E2E8F0", "#475569", "🔒", None, ""))
    chips_list: List[str] = []
    for lbl, col, fg, mark, gterm, extra_css in items:
        lbl_html = term_badge_html(gterm, lbl) if gterm else lbl
        chips_list.append(
            f'<span class="legend-chip">'
            f'<span class="legend-box" style="background:{col};color:{fg};{extra_css}">{mark}</span>'
            f"{lbl_html}</span>"
        )
    chips_list.append(
        '<span class="legend-chip" style="margin-left:auto;color:#5B6B82;font-weight:400;">'
        "Read each matrix as: row = cause → column = effect</span>"
    )
    st.markdown(f'<div class="legend-row">{"".join(chips_list)}</div>', unsafe_allow_html=True)


def _render_diff_legend(name_a: str, name_b: str) -> None:
    items = [
        ("Same in both (=)", FOUND_ACCESSIBLE_COLOR, "#FFFFFF", "="),
        (f"Only in A: {name_a}", COLORS["wrong"], "#0E2A52", "A"),
        (f"Only in B: {name_b}", "#2E8B57", "#FFFFFF", "B"),
        ("Not observed in both", COLORS["hidden"], "#475569", ""),
    ]
    chips = "".join(
        f'<span class="legend-chip"><span class="legend-box" style="background:{col};color:{fg};">{mark}</span>{lbl}</span>'
        for lbl, col, fg, mark in items
    )
    st.markdown(f'<div class="legend-row">{chips}</div>', unsafe_allow_html=True)


@st.dialog("📖 Glossary — plain-language terms", width="large")
def _show_glossary_dialog() -> None:
    """Searchable glossary modal accessible from any tab via the header '? Glossary' button (Part 2.5)."""
    q = st.text_input(
        "Search terms",
        placeholder="Type a term or keyword (e.g. F1, chain, d-separation, bootstrap, tau_max)...",
        key="glossary_search_input",
    )
    matches = search_glossary(q)
    st.caption(f"Showing **{len(matches)}** of **{len(GLOSSARY_ENTRIES)}** terms.")
    if not matches:
        st.info("No matching glossary terms. Try a shorter keyword.")
    else:
        for entry in matches:
            st.markdown(
                f"""
                <div class="glossary-card">
                    <h5>{entry['term']}</h5>
                    <p><b>In short:</b> {entry['short']}</p>
                    <p>{entry['detail']}</p>
                    <p style="color:#475569;"><i>Example:</i> {entry['example']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
    if st.button("Close", type="primary", key="glossary_close_btn"):
        st.rerun()


@st.dialog("Enlarged view", width="large")
def _show_focus_dialog(fig: go.Figure, caption: str = "") -> None:
    """Full-width focus view modal for any adjacency matrix, network view, or heatmap (Part 2.4)."""
    if caption:
        st.caption(caption)
    st.plotly_chart(fig, width="stretch", key="focus_dialog_chart")
    if st.button("Close (or press Esc)", type="secondary", key="focus_dialog_close_btn"):
        st.rerun()


def _render_enlargeable_matrix(
    fig: go.Figure,
    focus_fig_factory: Any,
    *,
    key: str,
    width: str = "stretch",
    focus_caption: str = "",
) -> None:
    """Render a matrix/heatmap chart with a compact '⤢ Enlarge' button opening the Focus dialog."""
    _render_chart(fig, width=width, key=key)
    if st.button(
        "⤢ Enlarge",
        type="tertiary",
        key=f"{key}_enlarge",
        help="Open this matrix full width with larger labels (Esc or Close returns).",
    ):
        _show_focus_dialog(focus_fig_factory(), caption=focus_caption)


def _render_run_details_popover(ws: Workspace) -> None:
    """Compact 'ⓘ Run details' popover button replacing the full-width stamp expander (Part 2.6)."""
    stamp = ws.stamp or ws.refresh_stamp()
    one_line = format_stamp_one_line(stamp)
    git = stamp.get("git", {})
    with st.popover(
        "ⓘ Run details",
        type="tertiary",
        width="content",
        help="Reproducibility stamp: git commit, Python/package versions, seed, and full settings.",
    ):
        st.markdown("**Reproducibility stamp**")
        st.code(one_line, language=None)
        c1, c2 = st.columns(2)
        c1.metric("Git commit", git.get("commit_short", "unknown"), delta=git.get("status_text", ""), delta_color="off")
        c2.metric("Python", stamp.get("python", "?"))
        p_lbl = (
            f"CSV · {ws.csv_meta.get('filename', 'custom')}"
            if ws.kind == "csv"
            else f"Step {stamp.get('preset', '?')} · s={stamp.get('seeds', ['?'])[0]}"
        )
        c3, c4 = st.columns(2)
        c3.metric("Source / Seed", p_lbl)
        c4.metric("Timestamp", stamp.get("timestamp", ""))
        pkgs = stamp.get("packages", {})
        st.caption("Installed package versions")
        st.dataframe(
            pd.DataFrame({"Package": list(pkgs.keys()), "Version": list(pkgs.values())}),
            width="stretch",
            hide_index=True,
            height=170,
        )
        with st.expander("Full settings JSON", expanded=False):
            st.json(stamp.get("settings", {}), expanded=False)


def _render_chart(
    fig: go.Figure,
    *,
    width: str = "stretch",
    key: str | None = None,
    pres_height_boost: int = 115,
) -> None:
    """Render a Plotly chart; enlarges height/fonts and hides toolbar in Presentation mode."""
    pres_on = bool(st.session_state.get("presentation_mode", False))
    if pres_on:
        fig_show = go.Figure(fig)
        cur_h = fig_show.layout.height or 380
        fig_show.update_layout(
            height=int(cur_h) + pres_height_boost,
            font=dict(size=14),
        )
        st.plotly_chart(fig_show, width=width, key=key, config={"displayModeBar": False})
    else:
        st.plotly_chart(fig, width=width, key=key)


def _execute_simulate(ws: Workspace) -> None:
    """Simulate active toy workspace (shared by sidebar & in-page workflow buttons)."""
    with st.spinner("Simulating mini web-tension line..."):
        sim_res = simulate(ws.switches)
        interv_data = None
        step_resp = None
        if ws.switches.interventions_on and not ws.switches.static:
            interv_data = simulate_interventions(ws.switches)
            step_resp = compute_step_responses(interv_data)
        ws.set_simulation(sim_res, interv_data=interv_data, step_responses=step_resp)
    st.session_state["_pending_toast"] = f"Simulated {ws.name} (N={ws.switches.N}, seed={ws.switches.seed})."
    st.rerun()


def _execute_run_methods(
    ws: Workspace,
    selected_methods: List[str],
    *,
    auto_switch_to_graphs: bool = True,
) -> None:
    """Run selected methods sequentially, show toast, and switch to Results -> Graphs."""
    if not ws.data_is_fresh() or ws.sim_result is None:
        return
    sim_res = ws.sim_result
    to_run = [m for m in selected_methods if m not in ws.method_results]
    if not to_run:
        st.session_state["_pending_toast"] = "All selected methods are already cached for this workspace."
        if auto_switch_to_graphs and st.session_state.get("nav_group") != "Results":
            st.session_state["_pending_nav"] = ("Results", "Graphs")
        st.rerun()
        return

    prog = st.progress(0.0, text="Starting selected methods...")
    interv_data = ws.sim_interv_data
    timings: List[tuple[str, float]] = []
    for idx, m_name in enumerate(to_run):
        prog.progress(idx / len(to_run), text=f"Running {method_label(m_name)}...")
        cfg_ov = get_method_cfg_override(ws.method_overrides, m_name)
        res = run_method(m_name, sim_res, interv_data=interv_data, cfg_override=cfg_ov)
        if "interv_data" in res.extra and interv_data is None:
            interv_data = res.extra["interv_data"]
            ws.sim_interv_data = interv_data
            ws.sim_step_responses = res.extra.get("step_responses")
        ws.method_results[m_name] = res
        if res.status == "done":
            timings.append((m_name, res.runtime_sec))
    ws.last_run_at = time.time()
    ws.refresh_stamp()
    prog.progress(1.0, text="Done.")
    st.session_state["_pending_toast"] = format_run_toast(timings)
    if auto_switch_to_graphs and st.session_state.get("nav_group") != "Results":
        st.session_state["_pending_nav"] = ("Results", "Graphs")
    st.rerun()


def _render_empty_simulate_cta(ws: Workspace, message: str, key_suffix: str) -> None:
    """In-page empty-state callout with a direct primary Simulate button (Part 2.1)."""
    with st.container(border=True):
        c_msg, c_btn = st.columns([3.2, 1.1])
        c_msg.markdown(f"**{message}**")
        if ws.kind == "toy":
            if c_btn.button(
                "▶ Simulate",
                type="primary",
                width="stretch",
                key=_ws_key(ws.ws_id, f"cta_sim_{key_suffix}"),
            ):
                _execute_simulate(ws)


def _render_workspace_tab_bar(workspaces: Dict[str, Workspace], active_id: str) -> None:
    """Compact single-row horizontally scrolling pill tabs + separate right-aligned action toolbar."""
    ws_ids = list(workspaces.keys())

    # Two distinct zones: wrapping pill tabs (left, grows vertically) | utility toolbar (top-right)
    col_tabs, col_actions = st.columns([3.35, 1.65], gap="small", vertical_alignment="top")

    with col_tabs:
        with st.container(horizontal=True, wrap=True, gap="small", key="ws_pill_strip"):
            for wid in ws_ids:
                w = workspaces[wid]
                dot, _, state_lbl = workspace_status_dot(w)
                is_act = (wid == active_id)
                short_name = truncate_tab_name(w.name, max_chars=18)
                tip = f"{w.name} [{state_lbl}] — {w.settings_summary()}"

                if is_act:
                    # Active tab: single highlighted pill with "⋯" menu inside the pill
                    with st.popover(
                        f"{dot} {short_name}  ⋯",
                        type="primary",
                        width="content",
                        help=f"{tip} · Click for Rename / Duplicate / Delete",
                        key=f"ws_tab_active_{wid}",
                    ):
                        st.caption(f"**{w.name}**  \n{w.settings_summary()}  \nCreated {w.created_at}")
                        new_nm = st.text_input("Rename workspace", value=w.name, key=f"ws_tab_rename_in_{wid}")
                        if st.button("Save name", type="primary", width="stretch", key=f"ws_tab_rename_save_{wid}"):
                            rename_workspace(workspaces, wid, new_nm)
                            st.rerun()
                        c_dup, c_del = st.columns(2)
                        if c_dup.button(
                            "📋 Duplicate",
                            width="stretch",
                            key=f"ws_tab_dup_{wid}",
                            help="Copy settings only (no results)",
                        ):
                            dup = duplicate_workspace(w, existing_names=[x.name for x in workspaces.values()])
                            workspaces[dup.ws_id] = dup
                            _sync_widget_keys_from_workspace(dup, overwrite=True)
                            _request_active_workspace(dup.ws_id)
                            st.rerun()
                        if c_del.button("🗑️ Delete", width="stretch", key=f"ws_tab_del_{wid}"):
                            st.session_state["confirm_delete_ws"] = wid
                            st.rerun()
                else:
                    # Inactive tab: clean compact pill only (no ⋯ box)
                    if st.button(
                        f"{dot} {short_name}",
                        type="secondary",
                        width="content",
                        key=f"ws_tab_btn_{wid}",
                        help=tip,
                    ):
                        _request_active_workspace(wid)
                        st.rerun()

    with col_actions:
        with st.container(
            horizontal=True,
            wrap=False,
            horizontal_alignment="right",
            gap="small",
            key="ws_actions_bar",
        ):
            if st.button(
                "+ New",
                type="tertiary",
                width="content",
                key="ws_tab_add_btn",
                help="Create a new empty workspace (Step 2)",
            ):
                new_ws = create_workspace(step_id="2", existing_names=[w.name for w in workspaces.values()])
                workspaces[new_ws.ws_id] = new_ws
                _sync_widget_keys_from_workspace(new_ws, overwrite=True)
                _request_active_workspace(new_ws.ws_id)
                st.rerun()

            if st.button(
                "📄 CSV",
                type="tertiary",
                width="content",
                key="ws_tab_csv_btn",
                help="Load a real CSV dataset (From CSV) into a new workspace",
            ):
                st.session_state["csv_wizard_open"] = not bool(st.session_state.get("csv_wizard_open", False))
                st.rerun()

            with st.popover(
                "💾 Save / Load",
                type="tertiary",
                width="content",
                help="Save all open workspaces or load a saved set",
            ):
                set_name = st.text_input("Save set name", value="session", key="ws_save_set_name")
                if st.button("Save all workspaces", width="stretch", key="ws_tab_save_all_btn"):
                    saved_path = save_workspaces(list(workspaces.values()), set_name=set_name or "session")
                    st.success(f"Saved {len(workspaces)} workspace(s) to `{saved_path.name}`.")
                st.divider()
                saved_sets = list_saved_workspace_sets()
                if saved_sets:
                    if st.session_state.get("ws_load_set_idx", 0) >= len(saved_sets):
                        st.session_state["ws_load_set_idx"] = 0
                    chosen_idx = st.selectbox(
                        "Saved workspace sets",
                        options=list(range(len(saved_sets))),
                        format_func=lambda i: saved_sets[i]["label"],
                        key="ws_load_set_idx",
                    )
                    if st.button("Load workspaces", width="stretch", key="ws_tab_load_btn"):
                        loaded = load_workspaces(saved_sets[chosen_idx]["path"], existing_workspaces=workspaces)
                        for lws in loaded:
                            workspaces[lws.ws_id] = lws
                            _sync_widget_keys_from_workspace(lws, overwrite=True)
                        if loaded:
                            _request_active_workspace(loaded[0].ws_id)
                            st.rerun()
                else:
                    st.caption("No saved workspace sets in `workspaces/` yet.")

    # Clear delete confirmation banner directly below the tab strip
    del_target = st.session_state.get("confirm_delete_ws")
    if del_target in workspaces:
        w_del = workspaces[del_target]
        last_msg = " (A fresh empty workspace will be created.)" if len(workspaces) == 1 else ""
        with st.container(border=True):
            dc_msg, dc_ok, dc_no = st.columns([3.4, 1.1, 0.85])
            dc_msg.warning(f"Delete workspace **{w_del.name}**?{last_msg}")
            if dc_ok.button("Confirm delete", type="primary", width="stretch", key="ws_tab_del_confirm"):
                next_id = delete_workspace(workspaces, del_target, default_step_id="2")
                _cleanup_ws_widget_keys(del_target)
                _sync_widget_keys_from_workspace(workspaces[next_id], overwrite=False)
                st.session_state["confirm_delete_ws"] = None
                _request_active_workspace(next_id)
                st.rerun()
            if dc_no.button("Cancel", width="stretch", key="ws_tab_del_cancel"):
                st.session_state["confirm_delete_ws"] = None
                st.rerun()


def _render_workflow_strip(
    ws: Workspace,
    selected_methods: List[str],
    active_group: str,
) -> None:
    """Slim workflow progress strip: Set up -> Simulate -> Run methods -> Look at results (Part 2.1)."""
    wf = workflow_stage_state(ws, selected_methods)
    chips: List[str] = []
    for idx_s, stg in enumerate(wf["stages"]):
        status = stg["status"]
        lbl = stg["label"]
        icon = "✓ " if status == "done" else ("● " if status == "current" else "")
        cls = f"wf-{status}"
        chips.append(f'<span class="wf-step {cls}">{icon}{lbl}</span>')
        if idx_s < len(wf["stages"]) - 1:
            chips.append('<span class="wf-arrow">→</span>')
    strip_html = f'<div class="wf-strip">{"".join(chips)}</div>'

    c_strip, c_act = st.columns([3.3, 1.35], gap="small")
    c_strip.markdown(strip_html, unsafe_allow_html=True)

    next_act = wf["next_action"]
    if next_act == "simulate":
        if c_act.button(
            wf["action_label"],
            type="primary",
            width="stretch",
            key=_ws_key(ws.ws_id, "wf_sim_btn"),
            help=wf["hint"],
        ):
            _execute_simulate(ws)
    elif next_act == "run_methods":
        if c_act.button(
            wf["action_label"],
            type="primary",
            disabled=not wf["action_enabled"],
            width="stretch",
            key=_ws_key(ws.ws_id, "wf_run_btn"),
            help=wf["hint"],
        ):
            _execute_run_methods(ws, selected_methods)
    elif next_act == "view_results":
        if active_group != "Results":
            if c_act.button(
                wf["action_label"],
                type="secondary",
                width="stretch",
                key=_ws_key(ws.ws_id, "wf_view_btn"),
                help=wf["hint"],
            ):
                st.session_state["_pending_nav"] = ("Results", "Graphs")
                st.rerun()
        else:
            c_act.markdown(
                '<div style="text-align:right;padding-top:6px;color:#166534;font-weight:600;font-size:0.88rem;">✓ Results ready</div>',
                unsafe_allow_html=True,
            )


def _render_story_mode(workspaces: Dict[str, Workspace]) -> None:
    """Guided Story Mode inside Presentation Mode: 1 -> 2 -> 2b -> 3a -> 3b -> 4 -> 5 -> 6 -> 8 (Part 2.3)."""
    n_steps = len(STORY_STEPS)
    idx = max(0, min(int(st.session_state.get("story_idx", 0)), n_steps - 1))
    st.session_state["story_idx"] = idx
    sid = STORY_STEPS[idx]
    talk = story_talking_points(sid)

    # Navigation bar: Back | Step X of 9 | Next | Display view | Saved 20-seed toggle
    sc1, sc2, sc3, sc4, sc5 = st.columns([0.75, 2.25, 0.75, 1.10, 2.15], gap="small")
    if sc1.button("◀ Back", disabled=(idx <= 0), width="stretch", key="story_back_btn"):
        st.session_state["story_idx"] = max(0, idx - 1)
        st.rerun()
    sc2.markdown(
        f"<div style='text-align:center;font-size:1.12rem;font-weight:700;padding-top:5px;'>"
        f"Step {idx + 1} of {n_steps} &nbsp;·&nbsp; {talk['title']}</div>",
        unsafe_allow_html=True,
    )
    if sc3.button("Next ▶", disabled=(idx >= n_steps - 1), width="stretch", key="story_next_btn"):
        st.session_state["story_idx"] = min(n_steps - 1, idx + 1)
        st.rerun()
    view_choice = sc4.selectbox(
        "Show",
        options=["Graphs", "System", "Both"],
        key="story_display_mode",
        label_visibility="collapsed",
    )
    show_saved_20 = sc5.toggle(
        "Show saved 20-seed scores",
        key="story_show_saved_20",
        help="Off by default. Shows saved 20-seed benchmark results from results/summary_20seeds.csv.",
    )

    # Concise 2-3 line projector talking points
    st.markdown(
        f'<div class="story-talk-box">'
        f"<strong>What this step adds:</strong> {talk['adds']}<br>"
        f"<strong>What to watch for:</strong> {talk['watch_for']}"
        f"</div>",
        unsafe_allow_html=True,
    )

    matched_ws = find_story_workspace(workspaces, sid)
    sw_step = matched_ws.switches if matched_ws is not None else get_preset_switches(sid)
    tg_step = matched_ws.current_truth() if matched_ws is not None else true_graph(sw_step)

    if matched_ws is None:
        # Never run anything automatically — show System diagram + explicit run button
        c_warn, c_run = st.columns([1.85, 2.45])
        c_warn.warning(
            f"**Run this step first:** no open workspace has cached results for Step {sid} yet."
        )
        if c_run.button(
            f"▶ Create workspace for Step {sid} and run recommended methods",
            type="primary",
            width="stretch",
            key=f"story_run_step_{sid}",
        ):
            new_ws = create_workspace(step_id=sid, existing_names=[w.name for w in workspaces.values()])
            workspaces[new_ws.ws_id] = new_ws
            _sync_widget_keys_from_workspace(new_ws, overwrite=True)
            with st.spinner(f"Simulating Step {sid} and running recommended methods..."):
                sim_res = simulate(new_ws.switches)
                iv_data = None
                step_resp = None
                if new_ws.switches.interventions_on and not new_ws.switches.static:
                    iv_data = simulate_interventions(new_ws.switches)
                    step_resp = compute_step_responses(iv_data)
                new_ws.set_simulation(sim_res, interv_data=iv_data, step_responses=step_resp)
                recs = recommended_methods_for_workspace(new_ws)
                timings: List[tuple[str, float]] = []
                for m_name in recs:
                    res = run_method(m_name, sim_res, interv_data=iv_data)
                    if "interv_data" in res.extra and iv_data is None:
                        iv_data = res.extra["interv_data"]
                        new_ws.sim_interv_data = iv_data
                        new_ws.sim_step_responses = res.extra.get("step_responses")
                    new_ws.method_results[m_name] = res
                    if res.status == "done":
                        timings.append((m_name, res.runtime_sec))
                if sid == "6":
                    new_ws.bridge_kalman_result = run_kalman_tension(sim_res)
                new_ws.last_run_at = time.time()
                new_ws.refresh_stamp()
            st.session_state["_pending_toast"] = format_run_toast(timings)
            st.rerun()

        _render_chart(plot_true_graph_diagram(tg_step, sw_step), key=f"story_sys_empty_{sid}")
    else:
        st.caption(f"Showing cached results from workspace: **{matched_ws.name}** ({matched_ws.settings_summary()})")
        if view_choice in ("System", "Both"):
            _render_chart(plot_true_graph_diagram(tg_step, sw_step), key=f"story_sys_{sid}")

        if view_choice in ("Graphs", "Both"):
            if sid == "6" and matched_ws.bridge_kalman_result is not None:
                _render_chart(plot_kalman_recovery(matched_ws.bridge_kalman_result), key=f"story_kf_{sid}")

            done_map = matched_ws.method_results
            sim_res = matched_ws.sim_result
            if sim_res is not None:
                panels = [
                    {
                        "title": "Truth",
                        "status_mat": build_full_status_matrix(sim_res.truth, is_truth_matrix=True),
                        "caption": f"{len(sim_res.truth.direct_edges)} direct arrows",
                        "lag_info": None,
                    }
                ]
                for m_name in ALL_DISCOVERY_METHODS:
                    if m_name in done_map and done_map[m_name].status == "done":
                        res = done_map[m_name]
                        sc = score_graph(res.adj, sim_res.truth, res.undecided)
                        cap = f"F1={fmt_score(sc.f1_strict)} · found {sc.found} · wrong {sc.wrong} · chain {sc.chain} · missed {sc.missed}"
                        panels.append(
                            {
                                "title": f"{method_label(m_name)}",
                                "status_mat": build_full_status_matrix(sim_res.truth, res.adj, res.undecided),
                                "caption": cap,
                                "lag_info": res.lag_info,
                            }
                        )
                if len(panels) > 1:
                    _render_color_legend(has_truth=True)
                    ncols = 2
                    for r0 in range(0, len(panels), ncols):
                        cols = st.columns(ncols)
                        for ci, panel in enumerate(panels[r0 : r0 + ncols]):
                            with cols[ci]:
                                fig = plot_adjacency_matrix(
                                    sim_res.truth,
                                    panel["status_mat"],
                                    matched_ws.switches,
                                    panel["title"],
                                    panel["caption"],
                                    method_lag_info=panel["lag_info"],
                                    height=380,
                                )
                                _render_enlargeable_matrix(
                                    fig,
                                    lambda p=panel: plot_adjacency_matrix(
                                        sim_res.truth,
                                        p["status_mat"],
                                        matched_ws.switches,
                                        p["title"],
                                        p["caption"],
                                        method_lag_info=p["lag_info"],
                                        height=620,
                                        focus=True,
                                    ),
                                    key=f"story_mat_{sid}_{r0}_{ci}",
                                    focus_caption=f"Step {sid} — {panel['title']}",
                                )

    if show_saved_20:
        saved_csv = RESULTS_DIR / "summary_20seeds.csv"
        saved_meta = RESULTS_DIR / "metadata.json"
        if not saved_csv.exists() or not saved_meta.exists():
            st.warning("Saved 20-seed results not found in `results/`. Run `python run_all.py` first.")
        else:
            df20 = pd.read_csv(saved_csv)
            with open(saved_meta, "r", encoding="utf-8") as f:
                meta20 = json.load(f)
            step_sub = df20[df20["step_id"] == sid]
            st.info(
                f"**Saved 20-seed benchmark results** (seeds {meta20['seeds'][0]}–{meta20['seeds'][-1]} · "
                f"generated **{meta20['generated_at']}**)"
            )
            if not step_sub.empty:
                disp = pd.DataFrame(
                    {
                        "Method": [method_label(m) for m in step_sub["method"]],
                        "F1 strict": [fmt_score(v) for v in step_sub["f1_strict_mean"]],
                        "95% CI": [
                            f"[{fmt_score(lo)}, {fmt_score(hi)}]"
                            for lo, hi in zip(step_sub["f1_strict_ci_low"], step_sub["f1_strict_ci_high"])
                        ],
                        "F1 lenient": [fmt_score(v) for v in step_sub["f1_lenient_mean"]],
                        "SHD": step_sub["shd_mean"].round(1),
                    }
                )
                st.dataframe(
                    disp,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "F1 strict": st.column_config.Column(help=term_help("F1 strict")),
                        "F1 lenient": st.column_config.Column(help=term_help("F1 lenient")),
                        "SHD": st.column_config.Column(help=term_help("SHD")),
                    },
                )


# ---------------------------------------------------------------------------
# Main Application Boot
# ---------------------------------------------------------------------------
_init_state()
workspaces: Dict[str, Workspace] = st.session_state["workspaces"]
active_id: str = st.session_state["active_ws"]
ws: Workspace = workspaces[active_id]
_sync_widget_keys_from_workspace(ws, overwrite=False)
pres_mode: bool = bool(st.session_state.get("presentation_mode", False))

if pres_mode:
    st.markdown(
        """
        <style>
            section[data-testid="stSidebar"] { display: none !important; }
            [data-testid="collapsedControl"],
            [data-testid="stExpandSidebarButton"] { display: none !important; }
            .block-container { padding-top: 0.75rem !important; max-width: 100% !important; }
            html, body, [class*="css"] { font-size: 1.18rem; }
            h1 { font-size: 2.3rem !important; }
            h2 { font-size: 1.75rem !important; }
            h3 { font-size: 1.4rem !important; }
            .ugent-banner, .ugent-warn, .step-caption, .method-card p { font-size: 1.12rem !important; }
            .stDownloadButton { display: none !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )

# ===========================================================================
# SIDEBAR — ACTIVE WORKSPACE SETTINGS & COMPACT FAMILY-GROUPED METHOD PICKER
# (Workspace manager moved to top browser-like tabs; hidden in Presentation mode)
# ===========================================================================
is_csv_ws = (ws.kind == "csv")
selected_methods: List[str] = []

if pres_mode:
    current_switches = ws.switches
    current_truth = ws.current_truth()
    data_is_fresh = ws.data_is_fresh()
    settings_changed = ws.settings_changed_notice
else:
    with st.sidebar:
        if is_csv_ws:
            st.markdown("## 📄 CSV workspace")
            cm = ws.csv_meta
            diff_badge = " · **Δx** (x[t] − x[t−1])" if cm.get("use_diff") else ""
            row_sum, row_warn = format_csv_row_summary(cm)
            st.info(
                f"**File:** `{cm.get('filename', 'uploaded.csv')}`  \n"
                f"**Rows × Vars:** {cm.get('n_rows', len(ws.sim_result.data_obs) if ws.sim_result else 0)} × "
                f"{len(cm.get('variables', []))} (`{'i.i.d.' if ws.switches.static else 'time series'}`){diff_badge}  \n"
                f"**Import counts:** {row_sum}  \n"
                f"**True graph:** {'supplied' if ws.has_truth else 'none (scores hidden)'}  \n"
                f"**Logged events:** {cm.get('n_events', 0)}"
            )
            if row_warn:
                st.warning(row_warn)
            current_switches = ws.switches
            current_truth = ws.current_truth()
            data_is_fresh = ws.data_is_fresh()
            settings_changed = False
        else:
            st.markdown("## ⚙️ Settings")
            preset_labels = {s: f"Step {s} — {STEP_METADATA[s]['name']}" for s in STEP_ORDER}
            preset_key = _ws_key(active_id, "preset_sel")
            selected_step = st.selectbox(
                "Step preset",
                options=STEP_ORDER,
                format_func=lambda s: preset_labels[s],
                key=preset_key,
                help="Choosing a preset updates all switches in THIS workspace only. Press 'Simulate' to generate data.",
            )
            if selected_step != ws.switches.step_id:
                new_preset_sw = get_preset_switches(selected_step)
                ws.update_switches(new_preset_sw)
                if getattr(ws, "auto_named", False):
                    ws.name = auto_name_for_step(
                        selected_step, [w.name for wid, w in workspaces.items() if wid != active_id]
                    )
                _sync_widget_keys_from_workspace(ws, overwrite=True, include_preset=False)
                st.rerun()

            with st.expander("Advanced switches & parameters", expanded=False):
                st.caption("Core structure")
                st.checkbox("Static version (no time lags)", key=_ws_key(active_id, "sw_static"))
                st.checkbox("Controller closed (PI feedback loop)", key=_ws_key(active_id, "sw_controller_closed"))
                st.checkbox("Hidden disturbance h on", key=_ws_key(active_id, "sw_disturbance_on"))
                st.checkbox("Hide h (unobserved)", key=_ws_key(active_id, "sw_hide_h"))
                st.checkbox("Hide v (hidden mediator)", key=_ws_key(active_id, "sw_hide_v"))
                st.checkbox("Hide w (downstream speed)", key=_ws_key(active_id, "sw_hide_w"))
                st.checkbox("Hide u (controller output)", key=_ws_key(active_id, "sw_hide_u"))
                st.checkbox("Hide T (latent state)", key=_ws_key(active_id, "sw_hide_T"))
                st.checkbox("Interventions on (Step 5)", key=_ws_key(active_id, "sw_interventions_on"))
                st.checkbox("Faults on (Step 7)", key=_ws_key(active_id, "sw_faults_on"))
                st.checkbox("2-state HMM roller wear (6b, EXPLORATORY)", key=_ws_key(active_id, "sw_hmm_wear_on"))

                st.divider()
                st.caption("Extra switches")
                st.selectbox("Sampling factor k", options=[1, 2, 5, 10], key=_ws_key(active_id, "sw_sampling_factor"))
                st.checkbox("Speed sensor noise on v, w", key=_ws_key(active_id, "sw_speed_sensor_noise"))
                if st.session_state[_ws_key(active_id, "sw_speed_sensor_noise")]:
                    st.number_input("Speed noise sigma_m", min_value=0.0, max_value=1.0, step=0.05, format="%.3f", key=_ws_key(active_id, "sw_sigma_m"))
                st.checkbox("Nonlinear tension tanh (EXPLORATORY)", key=_ws_key(active_id, "sw_nonlinear_tension"))
                st.checkbox(
                    "Regime changes (ICP environments)",
                    key=_ws_key(active_id, "sw_regime_changes"),
                    help=FEATURE_TOOLTIPS["regime_changes"],
                )

                st.divider()
                st.caption("Harder dependency features (F1–F10)")
                st.checkbox("F1: Transport delay", key=_ws_key(active_id, "sw_F1_transport_delay"), help=FEATURE_TOOLTIPS["F1_transport_delay"])
                if st.session_state[_ws_key(active_id, "sw_F1_transport_delay")]:
                    st.slider("Delay d (samples)", 1, 8, key=_ws_key(active_id, "sw_delay_d"))
                st.checkbox("F2: Strong self-dependence", key=_ws_key(active_id, "sw_F2_strong_self_dep"), help=FEATURE_TOOLTIPS["F2_strong_self_dep"])
                st.checkbox("F3: Observed common driver (s)", key=_ws_key(active_id, "sw_F3_common_driver"), help=FEATURE_TOOLTIPS["F3_common_driver"])
                if st.session_state[_ws_key(active_id, "sw_F3_common_driver")]:
                    st.checkbox("Hide s (creates false v_ref–u link)", key=_ws_key(active_id, "sw_hide_s"))
                st.checkbox("F4: Cancelling feedforward", key=_ws_key(active_id, "sw_F4_cancelling_ff"), help=FEATURE_TOOLTIPS["F4_cancelling_ff"])
                st.checkbox("F5: Weak frame link (v_ref→w)", key=_ws_key(active_id, "sw_F5_weak_link"), help=FEATURE_TOOLTIPS["F5_weak_link"])
                st.checkbox("F6: Near-deterministic sensor", key=_ws_key(active_id, "sw_F6_near_det_sensor"), help=FEATURE_TOOLTIPS["F6_near_det_sensor"])
                st.checkbox("F7: Second sensor (proxy y2)", key=_ws_key(active_id, "sw_F7_second_sensor"), help=FEATURE_TOOLTIPS["F7_second_sensor"])
                st.checkbox("F8: On/off PLC alarm (a)", key=_ws_key(active_id, "sw_F8_alarm_logic"), help=FEATURE_TOOLTIPS["F8_alarm_logic"])
                st.checkbox("F9: Multiplicative nonlinearity", key=_ws_key(active_id, "sw_F9_mult_nonlin"), help=FEATURE_TOOLTIPS["F9_mult_nonlin"])
                st.checkbox("F10: Non-stationary start-up ramp", key=_ws_key(active_id, "sw_F10_nonstationary"), help=FEATURE_TOOLTIPS["F10_nonstationary"])

                st.divider()
                st.caption("Numeric parameters")
                c1, c2 = st.columns(2)
                c1.number_input("Kp", min_value=0.0, max_value=2.0, step=0.05, format="%.3f", key=_ws_key(active_id, "sw_Kp"))
                c2.number_input("Ki", min_value=0.0, max_value=0.5, step=0.005, format="%.4f", key=_ws_key(active_id, "sw_Ki"))
                c3, c4 = st.columns(2)
                c3.number_input("g (disturbance)", min_value=0.0, max_value=3.0, step=0.1, format="%.2f", key=_ws_key(active_id, "sw_g"))
                c4.number_input("a_h (h persistence)", min_value=0.1, max_value=0.99, step=0.05, format="%.2f", key=_ws_key(active_id, "sw_a_h"))
                c3b, c4b = st.columns(2)
                c3b.number_input("Noise sigma", min_value=0.0, max_value=1.0, step=0.02, format="%.3f", key=_ws_key(active_id, "sw_sigma"))
                c4b.number_input("Actuator sigma_u", min_value=0.0, max_value=0.5, step=0.01, format="%.3f", key=_ws_key(active_id, "sw_sigma_u"))
                st.selectbox("Noise distribution", options=["gaussian", "uniform", "laplace"], key=_ws_key(active_id, "sw_noise_type"))
                c5, c6 = st.columns(2)
                c5.number_input("N samples", min_value=200, max_value=20000, step=500, key=_ws_key(active_id, "sw_N"))
                c6.number_input("Seed", min_value=0, max_value=99999, step=1, key=_ws_key(active_id, "sw_seed"))

            edited_switches = _build_switches_from_ws_widgets(ws)
            ws.update_switches(edited_switches)
            current_switches = ws.switches
            current_truth = ws.current_truth()
            data_is_fresh = ws.data_is_fresh()
            settings_changed = ws.settings_changed_notice

            if settings_changed:
                st.warning("Settings changed — click **Simulate** again so results match the new system.")

            if st.button("▶ Simulate", type="primary", width="stretch", key=_ws_key(active_id, "sim_btn")):
                _execute_simulate(ws)

        st.divider()
        st.markdown("## 🧪 Methods")

        # Compact quick-select controls (★ Recommended + Clear)
        rec_list = recommended_methods_for_workspace(ws)
        rec_set = set(rec_list)
        qb1, qb2 = st.columns([1.85, 1.0], gap="small")
        if qb1.button(
            "★ Recommended",
            disabled=(len(rec_list) == 0),
            width="stretch",
            key=_ws_key(active_id, "btn_rec_methods"),
            help=(
                "Tick the recommended discovery methods for this step preset."
                if rec_list
                else "No preset recommendations for custom CSV datasets."
            ),
        ):
            for m in ALL_DISCOVERY_METHODS:
                st.session_state[_ws_key(active_id, f"chk_{m}")] = (m in rec_set)
            st.rerun()
        if qb2.button("Clear", width="stretch", key=_ws_key(active_id, "btn_clear_methods")):
            for m in ALL_DISCOVERY_METHODS:
                st.session_state[_ws_key(active_id, f"chk_{m}")] = False
            st.rerun()

        # Compact single family-grouped control (4 tabs: i.i.d. | Time series | Interv. | Baselines)
        done_map = ws.method_results if data_is_fresh else {}
        mismatched_iid: List[str] = []

        # Ensure all per-workspace checkboxes exist before rendering family tabs
        for m_name in ALL_DISCOVERY_METHODS:
            st.session_state.setdefault(_ws_key(active_id, f"chk_{m_name}"), False)

        with st.container(border=True):
            fam_tab_labels = ["i.i.d.", "Time series", "Interv.", "Baselines"]
            fam_tabs = st.tabs(fam_tab_labels)
            for (fam_name, fam_methods), ftab in zip(METHOD_FAMILIES, fam_tabs):
                with ftab:
                    enabled_in_fam = [m for m in fam_methods if not method_disabled_reason(ws, m)]
                    if enabled_in_fam:
                        if st.button(
                            f"Select all {fam_name}",
                            width="stretch",
                            key=_ws_key(active_id, f"sel_fam_{fam_name}"),
                        ):
                            for m in enabled_in_fam:
                                st.session_state[_ws_key(active_id, f"chk_{m}")] = True
                            st.rerun()
                    for m_name in fam_methods:
                        m_dtype = METHOD_DATA_TYPE.get(m_name, "any")
                        dis_reason = method_disabled_reason(ws, m_name)
                        is_disabled = bool(dis_reason)
                        m_res = done_map.get(m_name)
                        if is_disabled:
                            badge = f" :gray[· {dis_reason}]"
                        elif m_res is None:
                            badge = ""
                        elif m_res.status == "done":
                            lag_t = format_method_lag_tag(m_name, ws.method_overrides)
                            badge = f" :green[✓ {fmt_runtime(m_res.runtime_sec)}{(' · ' + lag_t) if lag_t else ''}]"
                        elif m_res.status == "not_applicable":
                            badge = " :gray[n/a]"
                        else:
                            badge = " :red[✗ failed]"

                        rec_mark = " ★" if m_name in rec_set else ""
                        lbl = method_label(m_name)
                        chk_key = _ws_key(active_id, f"chk_{m_name}")
                        if is_disabled:
                            m_help = f"Disabled: {dis_reason}."
                        elif m_name == "Event study (twin, simulator only)":
                            m_help = term_help("twin run")
                        elif m_name.startswith("Event study"):
                            m_help = term_help("placebo")
                        elif m_dtype == "i.i.d." and not current_switches.static:
                            m_help = f"{term_help('i.i.d.')} On time-series steps it ignores time order."
                        elif m_dtype == "i.i.d.":
                            m_help = term_help("i.i.d.")
                        elif m_name == "ICP":
                            m_help = "Invariant Causal Prediction across regimes. Requires regime changes, F10 ramp, or interventions; returns 'not run' otherwise."
                        elif m_name == "CCM":
                            m_help = "Pairwise Convergent Cross Mapping (<= 2000 samples, ~0.3 s). Cannot separate direct from indirect links — expect yellow chain arrows."
                        elif m_name == "SINDy":
                            m_help = "Sparse discrete-time equations (PySINDy STLSQ). Adjust threshold/degree under Method options below."
                        elif m_name == "PCMCI-nonlinear":
                            m_help = "Nonlinear PCMCI with GPDC (default, ~10 s) or CMIknn (~30 s), capped at N <= 1000 and tau_max <= 3."
                        elif m_dtype == "time series":
                            m_help = term_help("time series")
                        else:
                            m_help = None
                        checked = st.checkbox(
                            f"{lbl}{rec_mark}{badge}",
                            disabled=is_disabled,
                            key=chk_key,
                            help=m_help,
                        )
                        if checked and not is_disabled:
                            selected_methods.append(m_name)
                            if m_dtype == "i.i.d." and (not current_switches.static) and not (
                                m_name == "FCI" and current_switches.step_id in ("3b", "3b-strong")
                            ):
                                mismatched_iid.append(m_name)

        if selected_methods:
            st.caption(f"Selected ({len(selected_methods)}): {', '.join(selected_methods)}")
        else:
            st.caption("None selected — pick a family above or click ★ Recommended.")

        # Method options (unified Max lag + Inputs: no arrows into + SINDy + PCMCI-nonlinear + CCM)
        cur_max_lag = get_max_lag_override(ws.method_overrides)
        forb_opts = list(current_truth.observed_vars)
        def_forb = default_forbidden_inputs(current_switches, forb_opts, kind=ws.kind)
        forb_k = _ws_key(active_id, "opt_forb_targets")
        prev_forb_k = _ws_key(active_id, "opt_forb_prev")
        forb_sig_k = _ws_key(active_id, "opt_forb_sig")
        forb_sig = (
            ws.kind,
            current_switches.step_id,
            tuple(forb_opts),
            bool(current_switches.controller_closed),
            bool(current_switches.F3_common_driver),
            bool(current_switches.hide_s),
        )
        old_ov_peek = ws.method_overrides
        if st.session_state.get(forb_sig_k) != forb_sig:
            st.session_state[forb_sig_k] = forb_sig
            if PHYSICS_OVERRIDE_KEY in old_ov_peek:
                init_forb = [v for v in get_forbidden_targets(old_ov_peek) if v in forb_opts]
            elif ws.kind == "toy" and not ws.method_results:
                init_forb = list(def_forb)
            else:
                init_forb = []
            st.session_state[forb_k] = init_forb
            st.session_state[prev_forb_k] = list(init_forb)
        else:
            cur_valid = [v for v in st.session_state.get(forb_k, []) if v in forb_opts]
            if cur_valid != st.session_state.get(forb_k, []):
                st.session_state[forb_k] = cur_valid
            st.session_state.setdefault(prev_forb_k, list(st.session_state.get(forb_k, [])))

        cur_forb_preview = list(st.session_state.get(forb_k, []))
        with st.expander(
            "Method options",
            expanded=(
                cur_max_lag != MAX_LAG_DEFAULT
                or len(cur_forb_preview) > 0
                or "SINDy" in selected_methods
                or "PCMCI-nonlinear" in selected_methods
            ),
        ):
            chosen_forb = st.multiselect(
                "Inputs: no arrows into these variables",
                options=forb_opts,
                key=forb_k,
                help=(
                    "Physics knowledge: forbids any method from drawing arrows into these exogenous inputs. "
                    "Passed natively to tigramite (link_assumptions) and PC/FCI (background_knowledge); "
                    "post-filtered for other methods. Forbidden cells appear grey with 🔒."
                ),
            )
            forb_changed = list(chosen_forb) != list(st.session_state.get(prev_forb_k, []))
            st.session_state[prev_forb_k] = list(chosen_forb)
            st.divider()

            lag_k = _ws_key(active_id, "opt_max_lag")
            prev_lag_k = _ws_key(active_id, "opt_max_lag_prev")
            nl_tau_k = _ws_key(active_id, "opt_nl_tau")
            st.session_state.setdefault(lag_k, cur_max_lag)
            st.session_state.setdefault(prev_lag_k, cur_max_lag)
            chosen_max_lag = int(
                st.slider(
                    "Max lag (all time-series methods)",
                    min_value=MAX_LAG_MIN,
                    max_value=MAX_LAG_MAX,
                    step=1,
                    key=lag_k,
                    help=(
                        "Sets tau_max for PCMCI, PCMCI+, LPCMCI, ICP, SINDy and DYNOTEARS; "
                        "maxlags for Granger; and lags for VAR-LiNGAM. "
                        f"PCMCI-nonlinear is capped at its own limit (≤ {PCMCI_NL_MAX_TAU})."
                    ),
                )
            )
            lag_changed = chosen_max_lag != int(st.session_state[prev_lag_k])
            if lag_changed:
                st.session_state[nl_tau_k] = min(PCMCI_NL_MAX_TAU, chosen_max_lag)
                st.session_state[prev_lag_k] = chosen_max_lag
            if chosen_max_lag > PCMCI_NL_MAX_TAU:
                st.caption(f"PCMCI-nonlinear stays capped at ≤ {PCMCI_NL_MAX_TAU}.")

            st.divider()
            old_ov = ws.method_overrides
            sindy_ov = old_ov.get("SINDy", {})
            sindy_th = st.slider(
                "SINDy threshold (standardised scale)",
                min_value=0.01,
                max_value=0.30,
                value=float(sindy_ov.get("threshold", METHOD_CONFIG["SINDy"]["threshold"])),
                step=0.01,
                key=_ws_key(active_id, "opt_sindy_thresh"),
                help="STLSQ sparsity cutoff on standardised data. The learned SINDy graph depends directly on this threshold.",
            )
            sindy_deg = st.radio(
                "SINDy polynomial degree",
                options=[1, 2],
                index=0 if int(sindy_ov.get("degree", 1)) == 1 else 1,
                horizontal=True,
                key=_ws_key(active_id, "opt_sindy_deg"),
                help="Degree 1 = linear terms; degree 2 adds quadratic & multiplicative interactions (e.g. w*h).",
            )
            st.caption("Note: SINDy's graph depends directly on the standardised threshold (default 0.05).")

            st.divider()
            nl_ov = old_ov.get("PCMCI-nonlinear", {})
            nl_test = st.radio(
                "PCMCI-nonlinear CI test",
                options=["GPDC", "CMIknn"],
                index=0 if str(nl_ov.get("cond_ind_test", "GPDC")) == "GPDC" else 1,
                horizontal=True,
                key=_ws_key(active_id, "opt_nl_test"),
            )
            nl_cap = st.slider(
                "PCMCI-nonlinear max samples (≤ 1000)",
                min_value=200,
                max_value=1000,
                value=int(nl_ov.get("max_samples", METHOD_CONFIG["PCMCI-nonlinear"]["max_samples"])),
                step=100,
                key=_ws_key(active_id, "opt_nl_cap"),
            )
            st.session_state.setdefault(
                nl_tau_k,
                min(PCMCI_NL_MAX_TAU, int(nl_ov.get("tau_max", METHOD_CONFIG["PCMCI-nonlinear"]["tau_max"]))),
            )
            nl_tau = st.slider(
                f"PCMCI-nonlinear tau_max (≤ {PCMCI_NL_MAX_TAU})",
                min_value=1,
                max_value=PCMCI_NL_MAX_TAU,
                step=1,
                key=nl_tau_k,
            )

            sindy_nonlag_changed = (
                round(float(sindy_ov.get("threshold", METHOD_CONFIG["SINDy"]["threshold"])), 3) != round(float(sindy_th), 3)
                or int(sindy_ov.get("degree", METHOD_CONFIG["SINDy"]["degree"])) != int(sindy_deg)
            )
            nl_changed = (
                str(nl_ov.get("cond_ind_test", METHOD_CONFIG["PCMCI-nonlinear"]["cond_ind_test"])) != str(nl_test)
                or int(nl_ov.get("max_samples", METHOD_CONFIG["PCMCI-nonlinear"]["max_samples"])) != int(nl_cap)
                or int(nl_ov.get("tau_max", METHOD_CONFIG["PCMCI-nonlinear"]["tau_max"])) != min(PCMCI_NL_MAX_TAU, int(nl_tau))
            )

            new_ov = apply_max_lag_override(old_ov, chosen_max_lag, nl_tau_override=int(nl_tau))
            new_ov = set_forbidden_targets(new_ov, chosen_forb)
            new_ov["SINDy"]["threshold"] = round(float(sindy_th), 3)
            new_ov["SINDy"]["degree"] = int(sindy_deg)
            new_ov["PCMCI-nonlinear"]["cond_ind_test"] = nl_test
            new_ov["PCMCI-nonlinear"]["max_samples"] = int(nl_cap)
            new_ov["PCMCI-nonlinear"]["tau_max"] = min(PCMCI_NL_MAX_TAU, int(nl_tau))

            if forb_changed:
                for m_non_b in [k for k in list(ws.method_results.keys()) if not str(k).startswith("Baseline:")]:
                    ws.method_results.pop(m_non_b, None)
                    ws.verify_results.pop(m_non_b, None)
            if lag_changed:
                for m_lag in MAX_LAG_PARAM_BY_METHOD:
                    ws.method_results.pop(m_lag, None)
                    ws.verify_results.pop(m_lag, None)
            if sindy_nonlag_changed:
                ws.method_results.pop("SINDy", None)
                ws.verify_results.pop("SINDy", None)
            if nl_changed:
                ws.method_results.pop("PCMCI-nonlinear", None)
                ws.verify_results.pop("PCMCI-nonlinear", None)

            if new_ov != old_ov:
                ws.method_overrides = new_ov
                ws.refresh_stamp()

            est_nl_s = (
                (10.0 * (nl_cap / 500.0) ** 2.4 * (nl_tau / 2.0))
                if nl_test == "GPDC"
                else (32.0 * (nl_cap / 400.0) * (nl_tau / 1.0))
            )
            st.caption(
                f"Estimated runtime — **PCMCI-nonlinear ({nl_test})**: ~{fmt_runtime(est_nl_s)} · "
                f"**CCM** (≤ 2000 samples, 50 surrogates): ~0.3 s."
            )

        if "PCMCI-nonlinear" in selected_methods or "CCM" in selected_methods:
            est_bits = []
            if "PCMCI-nonlinear" in selected_methods:
                est_bits.append(f"PCMCI-nonlinear ({nl_test}, N≤{nl_cap}, τ≤{nl_tau}): ~{fmt_runtime(est_nl_s)}")
            if "CCM" in selected_methods:
                est_bits.append("CCM (N≤2000, 50 surrogates): ~0.3 s")
            st.info("⏱ Expected runtime: " + " · ".join(est_bits))

        if mismatched_iid:
            st.warning(
                f"⚠️ Data-type mismatch: {', '.join(mismatched_iid)} assume **[i.i.d.]** samples "
                "and will ignore time order on this time-series step."
            )

        run_btn = st.button(
            "▶ Run selected methods",
            type="primary" if (data_is_fresh and len(selected_methods) > 0) else "secondary",
            disabled=(not data_is_fresh or len(selected_methods) == 0),
            width="stretch",
            key=_ws_key(active_id, "run_btn"),
        )
        if run_btn and data_is_fresh and ws.sim_result is not None:
            _execute_run_methods(ws, selected_methods)


# ===========================================================================
# TOP WORKSPACE TAB BAR (hidden in Presentation mode)
# ===========================================================================
if not pres_mode:
    _render_workspace_tab_bar(workspaces, active_id)


# ===========================================================================
# CSV IMPORT WIZARD (Part E — opened from top "From CSV" button)
# ===========================================================================
if (not pres_mode) and st.session_state.get("csv_wizard_open", False):
    with st.container(border=True):
        wh1, wh2 = st.columns([4.0, 0.8])
        wh1.subheader("📄 Load Real Data from CSV (New Workspace)")
        if wh2.button("✕ Close", width="stretch", key="csv_wiz_close"):
            st.session_state["csv_wizard_open"] = False
            st.rerun()

        src_mode = st.radio(
            "CSV source",
            options=["Choose from data/ folder", "Upload a CSV file"],
            horizontal=True,
            key="csv_wiz_src_mode",
        )

        df_raw_csv: pd.DataFrame | None = None
        chosen_csv_path: Path | None = None
        csv_filename = ""
        companions: Dict[str, Any] = {"truth": None, "interventions": None}

        if src_mode == "Choose from data/ folder":
            avail_files = list_data_csv_files(DATA_DIR)
            if not avail_files:
                st.warning(f"No primary CSV files found in `{DATA_DIR}`.")
            else:
                sel_path = st.selectbox(
                    "Available CSV files in data/",
                    options=avail_files,
                    format_func=lambda p: str(p.relative_to(DATA_DIR)).replace("\\", "/"),
                    key="csv_wiz_folder_sel",
                )
                chosen_csv_path = sel_path
                csv_filename = sel_path.name
                companions = find_companion_files(sel_path)
                try:
                    df_raw_csv = pd.read_csv(sel_path)
                except Exception as exc:
                    st.error(f"Could not read CSV: {exc}")
        else:
            up_file = st.file_uploader("Upload primary data CSV", type=["csv"], key="csv_wiz_upload")
            if up_file is not None:
                csv_filename = up_file.name
                try:
                    df_raw_csv = pd.read_csv(up_file)
                except Exception as exc:
                    st.error(f"Could not read uploaded CSV: {exc}")

        if df_raw_csv is not None and len(df_raw_csv.columns) > 0:
            cols_raw = list(df_raw_csv.columns)
            default_t_idx = 0
            for idx_c, cname in enumerate(cols_raw, start=1):
                if str(cname).strip().lower() in ("time", "t", "timestamp", "datetime", "sample"):
                    default_t_idx = idx_c
                    break

            c_meta1, c_meta2 = st.columns([1.3, 1.3])
            ws_name_in = c_meta1.text_input(
                "Workspace name",
                value=Path(csv_filename).stem if csv_filename else "CSV dataset",
                key=f"csv_wiz_name_{csv_filename}",
            )
            t_opts = ["None (i.i.d. data)"] + cols_raw
            chosen_t_lbl = c_meta2.selectbox(
                "Time column",
                options=t_opts,
                index=default_t_idx,
                key=f"csv_wiz_tcol_{csv_filename}",
                help="Select a time column for time-series methods, or 'None (i.i.d. data)' for independent samples.",
            )
            time_col_val = None if chosen_t_lbl == "None (i.i.d. data)" else chosen_t_lbl
            is_static_csv = time_col_val is None

            pre_info = inspect_csv_dataframe(df_raw_csv, time_col=time_col_val)
            num_cols = pre_info["numeric_cols"]
            sel_vars_csv = st.multiselect(
                "Variables to include",
                options=num_cols,
                default=num_cols,
                key=f"csv_wiz_vars_{csv_filename}_{chosen_t_lbl}",
            )

            qc_info = inspect_csv_dataframe(df_raw_csv, time_col=time_col_val, selected_vars=sel_vars_csv)

            # Cleaning, Δx differencing & optional resampling
            cl1, cl2 = st.columns(2)
            miss_strat = cl1.selectbox(
                "Missing values",
                options=["drop", "ffill"],
                format_func=lambda x: "Drop rows with missing values" if x == "drop" else "Forward fill (then drop leading NaNs)",
                key="csv_wiz_miss",
            )
            resample_in = cl2.text_input(
                "Optional resampling interval",
                value="",
                placeholder="blank = none, e.g. 2 or 5 (every k-th row) or 1s (datetime)",
                key="csv_wiz_resample",
            )

            use_diff_csv = False
            if not is_static_csv:
                use_diff_csv = st.checkbox(
                    "Use changes (Δx = x[t] − x[t−1])",
                    value=False,
                    key=f"csv_wiz_diff_{csv_filename}",
                    help="Replaces each selected variable with x[t] − x[t−1] and drops the first row. Keeps the same true graph.",
                )
                st.caption("Use this when inputs drift (random walks) or sensors drift slowly; methods assume the data doesn't wander.")

            # Data-quality check & exact row-count preview shown BEFORE accepting
            prev_rep = preview_csv_cleaning(
                df_raw_csv,
                time_col=time_col_val,
                selected_vars=sel_vars_csv,
                missing_strategy=miss_strat,
                resample_rule=resample_in,
                use_diff=(use_diff_csv and not is_static_csv),
            )
            row_summary_line, drop_warn_line = format_csv_row_summary(prev_rep)

            st.markdown("**Data checks & row counts (before loading)**")
            st.info(row_summary_line)
            if drop_warn_line:
                st.warning(drop_warn_line)

            qm1, qm2, qm3, qm4 = st.columns(4)
            qm1.metric("Rows in file", f"{prev_rep['raw_rows']:,}")
            qm2.metric("Rows kept", f"{prev_rep['clean_rows']:,}")
            qm3.metric("Selected numeric vars", str(len(sel_vars_csv)))
            qm4.metric("Constant cols (dropped)", str(len(qc_info["constant_cols"])))
            if qc_info["warnings"]:
                for w_msg in qc_info["warnings"]:
                    st.warning(w_msg)
            elif not drop_warn_line:
                dt_info = qc_info["sampling_info"]
                dt_txt = f" · median dt = {dt_info['median_dt']:g}" if "median_dt" in dt_info else ""
                st.success(f"All data checks passed ({len(sel_vars_csv)} numeric variables{dt_txt}).")

            # Optional Ground-Truth Graph & Known Interventions
            opt1, opt2 = st.columns(2)
            with opt1:
                st.markdown("**Optional: True graph CSV**")
                use_comp_truth = False
                if companions["truth"] is not None:
                    use_comp_truth = st.checkbox(
                        f"Use matching companion `{companions['truth'].name}`",
                        value=True,
                        key=f"csv_wiz_use_comp_truth_{csv_filename}",
                    )
                up_truth = st.file_uploader(
                    "Or upload adjacency matrix / edge-list CSV (cause,effect,lag)",
                    type=["csv"],
                    key="csv_wiz_truth_up",
                )
            with opt2:
                st.markdown("**Optional: Known interventions CSV**")
                use_comp_int = False
                if companions["interventions"] is not None:
                    use_comp_int = st.checkbox(
                        f"Use matching companion `{companions['interventions'].name}`",
                        value=True,
                        key=f"csv_wiz_use_comp_int_{csv_filename}",
                    )
                up_int = st.file_uploader(
                    "Or upload interventions CSV (time,variable,new_value)",
                    type=["csv"],
                    key="csv_wiz_int_up",
                )

            if st.button(
                "✓ Create CSV workspace",
                type="primary",
                disabled=(len(sel_vars_csv) < 2),
                key="csv_wiz_create_btn",
            ):
                try:
                    clean_df, clean_time, prep_report = prepare_csv_dataset(
                        df_raw_csv,
                        time_col=time_col_val,
                        selected_vars=sel_vars_csv,
                        missing_strategy=miss_strat,
                        resample_rule=resample_in,
                        use_diff=(use_diff_csv and not is_static_csv),
                    )
                    row_summary_created, drop_warn_created = format_csv_row_summary(prep_report)
                    truth_obj = None
                    has_truth_flag = False
                    truth_src_name = None
                    if up_truth is not None:
                        truth_obj = parse_truth_graph_csv(pd.read_csv(up_truth), clean_df.columns)
                        has_truth_flag = True
                        truth_src_name = up_truth.name
                    elif use_comp_truth and companions["truth"] is not None:
                        truth_obj = parse_truth_graph_csv(pd.read_csv(companions["truth"]), clean_df.columns)
                        has_truth_flag = True
                        truth_src_name = companions["truth"].name

                    events_list: List[Dict[str, Any]] = []
                    int_src_name = None
                    if up_int is not None:
                        events_list = parse_interventions_csv(pd.read_csv(up_int), clean_time, clean_df.columns, len(clean_df))
                        int_src_name = up_int.name
                    elif use_comp_int and companions["interventions"] is not None:
                        events_list = parse_interventions_csv(pd.read_csv(companions["interventions"]), clean_time, clean_df.columns, len(clean_df))
                        int_src_name = companions["interventions"].name

                    csv_meta = {
                        "filename": csv_filename,
                        "time_col": time_col_val,
                        "missing_strategy": miss_strat,
                        "resample_rule": prep_report["resample_rule"],
                        "use_diff": bool(prep_report["use_diff"]),
                        "raw_rows": int(prep_report["raw_rows"]),
                        "clean_rows": int(prep_report["clean_rows"]),
                        "dropped_rows": int(prep_report["dropped_rows"]),
                        "dropped_missing_rows": int(prep_report["dropped_missing_rows"]),
                        "dropped_missing_cols": dict(prep_report["dropped_missing_cols"]),
                        "dropped_time_rows": int(prep_report["dropped_time_rows"]),
                        "dropped_resample_rows": int(prep_report["dropped_resample_rows"]),
                        "dropped_diff_rows": int(prep_report["dropped_diff_rows"]),
                        "row_summary": row_summary_created,
                        "drop_warning": drop_warn_created,
                        "dropped_constants": prep_report["dropped_constants"],
                        "warnings": prep_report["warnings"],
                        "truth_file": truth_src_name,
                        "interventions_file": int_src_name,
                        "n_events": len(events_list),
                    }
                    new_csv_ws = create_csv_workspace(
                        name=ws_name_in or Path(csv_filename).stem,
                        clean_df=clean_df,
                        is_static=is_static_csv,
                        truth=truth_obj,
                        has_truth=has_truth_flag,
                        events=events_list,
                        csv_meta=csv_meta,
                        existing_names=[w.name for w in workspaces.values()],
                    )
                    workspaces[new_csv_ws.ws_id] = new_csv_ws
                    st.session_state["csv_wizard_open"] = False
                    _request_active_workspace(new_csv_ws.ws_id)
                    st.rerun()
                except Exception as exc:
                    st.error(f"Failed to load CSV workspace: {exc}")


# ===========================================================================
# MAIN AREA HEADER, PRESENTATION MODE & 3-GROUP PERSISTENT NAVIGATION
# ===========================================================================
if is_csv_ws:
    step_info = {
        "name": f"CSV ({ws.csv_meta.get('filename', 'custom')})",
        "adds": "User-loaded CSV dataset.",
        "watch_for": "Inspect the Data, Graphs, Stability, and Verify tabs.",
    }
    page_title_txt = ws.name
else:
    step_info = STEP_METADATA[current_switches.step_id]
    _step_title = f"Step {current_switches.step_id}: {step_info['name']}"
    page_title_txt = _step_title if getattr(ws, "auto_named", False) else f"{ws.name} — {_step_title}"

if pres_mode:
    # Slim Presentation bar: Current tab | Story mode | Switch tab popover | Exit toggle
    p_c1, p_c2, p_c3 = st.columns([1.8, 1.3, 1.15], gap="small")
    pres_view = p_c1.segmented_control(
        "Presentation view",
        options=["Current tab", "📖 Story mode"],
        required=True,
        key="pres_view_mode",
        label_visibility="collapsed",
    )
    active_group = st.session_state["nav_group"]
    active_tab = st.session_state[f"nav_tab_{active_group}"]
    if pres_view == "Current tab":
        with p_c2.popover(f"📑 {active_group} › {active_tab}", use_container_width=True):
            chosen_pg = st.segmented_control(
                "Section",
                options=list(NAV_GROUPS.keys()),
                required=True,
                key="nav_group",
                label_visibility="collapsed",
            )
            chosen_pt = st.segmented_control(
                "Tab",
                options=NAV_GROUPS[chosen_pg],
                required=True,
                key=f"nav_tab_{chosen_pg}",
                label_visibility="collapsed",
            )
            active_group, active_tab = chosen_pg, chosen_pt
    else:
        p_c2.caption("Guided walkthrough · 9 steps")
    p_c3.toggle("🎤 Presentation mode", key="presentation_mode")

    if pres_view == "📖 Story mode":
        _render_story_mode(workspaces)
        st.stop()
    else:
        st.title(page_title_txt)
else:
    hdr_title, hdr_ctrl = st.columns([3.0, 1.95], gap="small", vertical_alignment="center")
    hdr_title.title(page_title_txt)
    with hdr_ctrl:
        with st.container(horizontal=True, wrap=False, horizontal_alignment="right", vertical_alignment="center", gap="small", key="hdr_controls"):
            if st.button(
                "? Glossary",
                type="secondary",
                width="content",
                key="header_glossary_btn",
                help="Search plain-language definitions of F1, chain, SHD, d-separation, bootstrap, tau_max, and more.",
            ):
                _show_glossary_dialog()
            st.toggle("🎤 Presentation mode", key="presentation_mode")

    meta_l, meta_r = st.columns([3.85, 1.05], gap="small", vertical_alignment="center")
    meta_l.markdown(
        f'<span class="ws-meta-pill">Workspace: {ws.name} · {ws.status_label()}</span> '
        f'<span style="color:#5B6B82;font-size:0.9rem;">{ws.settings_summary()}</span>',
        unsafe_allow_html=True,
    )
    with meta_r:
        with st.container(horizontal=True, horizontal_alignment="right"):
            _render_run_details_popover(ws)

    # Top-level 3-group navigation (stacked rows, remembers group & tab across workspace switches)
    with st.container(border=True):
        nav_c1 = st.container()
        nav_c2 = st.container()
        with nav_c1:
            active_group = st.segmented_control(
                "Section",
                options=list(NAV_GROUPS.keys()),
                required=True,
                key="nav_group",
                label_visibility="collapsed",
            )
        tab_options = NAV_GROUPS[active_group]
        with nav_c2:
            active_tab = st.segmented_control(
                "Tab",
                options=tab_options,
                required=True,
                key=f"nav_tab_{active_group}",
                label_visibility="collapsed",
            )

    # Slim workflow progress strip + inline next action (Part 2.1)
    if active_tab != "Compare":
        _render_workflow_strip(ws, selected_methods, active_group)
        if settings_changed:
            st.markdown(
                '<div class="ugent-warn"><strong>Settings changed — simulate again.</strong> '
                "This workspace's old results were cleared; other workspaces are untouched.</div>",
                unsafe_allow_html=True,
            )


# ===========================================================================
# GROUP 1 — UNDERSTAND
# ===========================================================================
if active_tab == "System":
    if is_csv_ws:
        st.info(
            "**Toy-only feature:** the physical web-tension line diagram and differential/difference equations apply only "
            "to simulated toy workspaces. Below is a summary of your loaded CSV dataset"
            + (" and its supplied ground-truth graph." if ws.has_truth else ".")
        )
        if ws.has_truth:
            _render_chart(plot_true_graph_diagram(current_truth, current_switches), width="stretch")
        if ws.sim_result is not None:
            st.markdown("### Dataset summary")
            desc_df = ws.sim_result.data_obs.describe().T[["count", "mean", "std", "min", "max"]].round(4)
            st.dataframe(desc_df, width="stretch")
            evs_csv = ws.sim_result.meta.get("csv_events") or []
            if evs_csv:
                st.markdown(f"### Loaded known interventions ({len(evs_csv)} events)")
                st.dataframe(pd.DataFrame(evs_csv), width="stretch", hide_index=True)
    else:
        col_diag, col_info = st.columns([1.7, 1.0])
        with col_diag:
            _render_chart(plot_true_graph_diagram(current_truth, current_switches), width="stretch")
        with col_info:
            st.subheader("What this step adds")
            st.write(step_info["adds"])
            st.subheader("What to watch for")
            st.write(step_info["watch_for"])

            if current_switches.F4_cancelling_ff and current_switches.controller_closed:
                st.warning(
                    "**F4 (Cancelling feedforward):** F4 cancels the total effect of `v` on `T`; "
                    "multivariate time-series methods can still see the direct lag-1 arrow."
                )
            if current_switches.F6_near_det_sensor:
                st.warning(
                    "**F6 (Near-deterministic sensor):** The arrow `T → y` is **real**, "
                    "but `sigma_y = 0.001` makes `y ≈ T`, so conditioning on `y` hides `T`'s links in the data."
                )

            st.caption(
                f"Observed ({len(current_truth.observed_vars)}): `{', '.join(current_truth.observed_vars)}` · "
                f"Hidden ({len(current_truth.hidden_vars)}): `{', '.join(current_truth.hidden_vars) or 'none'}` · "
                f"Direct arrows: **{len(current_truth.direct_edges)}**"
            )

        eq_hdr, eq_ctl = st.columns([2.2, 1.0])
        with eq_hdr:
            st.subheader("Equations of the current step (hidden variables greyed)")
        with eq_ctl:
            eq_align = st.radio(
                "Equation alignment",
                options=["Left", "Middle", "Right"],
                horizontal=True,
                key="eq_align",
                label_visibility="collapsed",
            )
        css_align = {"Left": "left", "Middle": "center", "Right": "right"}[eq_align]
        st.markdown(
            f"<style>.stLatex .katex-display {{ text-align: {css_align} !important; }}</style>",
            unsafe_allow_html=True,
        )
        st.latex(_render_equations_latex(current_switches, current_truth, align=eq_align))


elif active_tab == "Data":
    if not data_is_fresh or ws.sim_result is None:
        _render_empty_simulate_cta(ws, "No simulated data for the current settings yet.", "data")
    else:
        sim_res = ws.sim_result
        max_slider = max(100, min(2500, len(sim_res.data_full)))
        n_show = st.slider(
            "Samples to display",
            min_value=min(50, len(sim_res.data_full)),
            max_value=max_slider,
            value=min(600, max_slider),
            step=50,
            key=_ws_key(active_id, "data_n_show"),
        )
        csv_vlines = None
        if is_csv_ws:
            evs_csv = sim_res.meta.get("csv_events") or []
            csv_vlines = [int(e["index"]) for e in evs_csv if int(e["index"]) < n_show]
        _render_chart(plot_timeseries(sim_res, max_points=n_show, vlines=csv_vlines), width="stretch")

        if (not is_csv_ws) and current_switches.controller_closed and not current_switches.static:
            st.subheader("Controller hiding effect (open loop vs closed loop)")
            sw_open_ref = SimSwitches(**{**current_switches.to_dict(), "controller_closed": False})
            sim_open_ref = simulate(sw_open_ref)
            var_T_open = float(sim_open_ref.data_full["T"].var())
            var_T_cl = float(sim_res.data_full["T"].var())
            var_u_open = float(sim_open_ref.data_full["u"].var())
            var_u_cl = float(sim_res.data_full["u"].var())
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Var(T) open loop", f"{var_T_open:.3f}")
            m2.metric(
                "Var(T) closed loop",
                f"{var_T_cl:.3f}",
                delta=f"{round(100*(var_T_cl/max(var_T_open,1e-9)-1)):+.0f} %",
                delta_color="inverse",
            )
            m3.metric("Var(u) open loop", f"{var_u_open:.3f}")
            m4.metric("Var(u) closed loop", f"{var_u_cl:.3f}")
            st.caption(
                "Closing the PI loop suppresses web tension variation Var(T) while shifting disturbance energy into controller output u."
            )

        if ws.sim_step_responses is not None:
            st.markdown(
                f"### Step 5: Average step response (Stepped − {term_badge_html('twin run', 'Twin')} vs "
                f"{term_badge_html('placebo', 'Placebo')} band)",
                unsafe_allow_html=True,
            )
            sr = ws.sim_step_responses
            tgt = st.selectbox("Intervention target", options=list(sr.keys()), key=_ws_key(active_id, "step_resp_tgt"))
            _render_chart(plot_step_responses(sr, tgt), width="stretch")


elif active_tab == "How it works":
    st.subheader("How it works — step-by-step algorithm walkthrough")
    if not data_is_fresh or ws.sim_result is None:
        _render_empty_simulate_cta(ws, "Simulate data first so the step-by-step walkthrough runs on this workspace.", "how")
    else:
        sim_res = ws.sim_result
        obs_vars = sim_res.truth.observed_vars

        teaching_options = (
            ["PC", "Granger", "PCMCI+", "DirectLiNGAM"]
            if is_csv_ws
            else [
                "PC",
                "Granger",
                "Event study (placebo)",
                "Event study (actuators only, placebo)",
                "PCMCI+",
                "DirectLiNGAM",
                "Kalman filter",
            ]
        )
        if is_csv_ws:
            st.caption("Note: Simulator-only walkthroughs (Event study twin/placebo & Kalman filter) are hidden for CSV workspaces.")
        col_sel, col_opt, col_go = st.columns([1.4, 1.4, 1.0])
        with col_sel:
            chosen_algo = st.selectbox(
                "Algorithm to animate",
                options=teaching_options,
                format_func=lambda m: f"{m} [{METHOD_DATA_TYPE.get(m, 'time series')}]",
                key=_ws_key(active_id, "teach_algo"),
            )
        focus_pair = None
        with col_opt:
            if chosen_algo == "Granger" and len(obs_vars) >= 2:
                c_src, c_dst = st.columns(2)
                def_src = obs_vars.index("v") if "v" in obs_vars else 0
                def_dst = obs_vars.index("T") if "T" in obs_vars else min(1, len(obs_vars) - 1)
                f_src = c_src.selectbox("Focus cause", obs_vars, index=def_src, key=_ws_key(active_id, "teach_src"))
                f_dst = c_dst.selectbox("Focus effect", obs_vars, index=def_dst, key=_ws_key(active_id, "teach_dst"))
                focus_pair = (f_src, f_dst)
            else:
                st.caption(f"Uses workspace '{ws.name}' (seed {current_switches.seed}).")

        algo_needs_ts = chosen_algo in (
            "Granger",
            "Event study (placebo)",
            "Event study (actuators only, placebo)",
            "PCMCI+",
            "Kalman filter",
        )
        algo_disabled = algo_needs_ts and current_switches.static
        if algo_disabled:
            st.warning(f"`{chosen_algo}` requires time-series data — switch off 'Static version' or pick Step 2–8.")
        elif METHOD_DATA_TYPE.get(chosen_algo) == "i.i.d." and not current_switches.static:
            st.warning(f"⚠️ `{chosen_algo} [i.i.d.]` ignores time order on this time-series step.")

        trace_key = (chosen_algo, focus_pair)
        with col_go:
            st.write("")
            if st.button("▶ Build step-by-step trace", disabled=algo_disabled, width="stretch", key=_ws_key(active_id, "teach_go")):
                with st.spinner(f"Tracing {chosen_algo}..."):
                    if chosen_algo == "PC":
                        tr = trace_pc(sim_res.data_obs)
                        lib = run_method("PC", sim_res)
                        tr.parity_matches, tr.parity_note = check_teaching_parity(tr, lib.adj, lib.undecided)
                    elif chosen_algo == "Granger":
                        tr = trace_granger(sim_res.data_obs, focus_pair=focus_pair)
                        lib = run_method("Granger", sim_res)
                        tr.parity_matches, tr.parity_note = check_teaching_parity(tr, lib.adj, lib.undecided)
                    elif chosen_algo == "Event study (placebo)":
                        iv = ws.sim_interv_data
                        lib = run_method("Event study (placebo)", sim_res, interv_data=iv)
                        iv_full = lib.extra.get("interv_data", iv)
                        tr = trace_event_study(current_switches, mode="placebo", interv_data=iv_full)
                        tr.parity_matches, tr.parity_note = check_teaching_parity(tr, lib.adj, lib.undecided)
                    elif chosen_algo == "Event study (actuators only, placebo)":
                        iv = ws.sim_interv_data
                        lib = run_method("Event study (actuators only, placebo)", sim_res, interv_data=iv)
                        iv_used = lib.extra.get("interv_data", iv)
                        tr = trace_event_study(current_switches, mode="actuators_only", interv_data=iv_used)
                        tr.parity_matches, tr.parity_note = check_teaching_parity(tr, lib.adj, lib.undecided)
                    elif chosen_algo == "PCMCI+":
                        tr = trace_pcmci_plus(sim_res.data_obs)
                        lib = run_method("PCMCI+", sim_res)
                        tr.parity_matches, tr.parity_note = check_teaching_parity(tr, lib.adj, lib.undecided)
                    elif chosen_algo == "DirectLiNGAM":
                        tr = trace_direct_lingam(sim_res.data_obs, seed=int(current_switches.seed))
                        lib = run_method("DirectLiNGAM", sim_res)
                        tr.parity_matches, tr.parity_note = check_teaching_parity(tr, lib.adj, lib.undecided)
                    else:
                        tr = trace_kalman(sim_res)

                    ws.teaching_cache[trace_key] = tr
                    ws.teaching_active_key = trace_key
                    ws.teaching_step = 0
                    ws.teaching_playing = False
                st.rerun()

        tr: TeachingTrace | None = ws.teaching_cache.get(trace_key)
        if tr is None:
            st.info("Select an algorithm above and click **Build step-by-step trace** to start the visual walkthrough.")
        else:
            if tr.parity_matches is True:
                st.success(f"Library parity check passed: {tr.parity_note}")
            elif tr.parity_matches is False:
                st.error(f"⚠️ Teaching vs Library mismatch: {tr.parity_note}")

            n_frames = len(tr.frames)
            cur_idx = min(int(ws.teaching_step), n_frames - 1)

            b1, b2, b3, b4 = st.columns([0.8, 1.0, 0.8, 3.4])
            if b1.button("◀ Back", disabled=(cur_idx <= 0), width="stretch", key=_ws_key(active_id, "t_back")):
                ws.teaching_playing = False
                ws.teaching_step = max(0, cur_idx - 1)
                st.rerun()
            play_lbl = "⏸ Pause" if ws.teaching_playing else "▶ Play"
            if b2.button(play_lbl, width="stretch", key=_ws_key(active_id, "t_play")):
                ws.teaching_playing = not ws.teaching_playing
                if ws.teaching_playing and cur_idx >= n_frames - 1:
                    ws.teaching_step = 0
                st.rerun()
            if b3.button("Next ▶", disabled=(cur_idx >= n_frames - 1), width="stretch", key=_ws_key(active_id, "t_next")):
                ws.teaching_playing = False
                ws.teaching_step = min(n_frames - 1, cur_idx + 1)
                st.rerun()
            slider_val = b4.slider(
                f"Jump to step (1–{n_frames})",
                min_value=1,
                max_value=max(2, n_frames),
                value=cur_idx + 1,
                key=_ws_key(active_id, f"t_slider_{chosen_algo}_{cur_idx}"),
            )
            if slider_val - 1 != cur_idx:
                ws.teaching_playing = False
                ws.teaching_step = min(n_frames - 1, slider_val - 1)
                st.rerun()

            frame = tr.frames[cur_idx]
            st.markdown(
                f'<div class="step-caption">Step {cur_idx + 1} of {n_frames}: {frame.caption}</div>',
                unsafe_allow_html=True,
            )

            col_flow, col_vis = st.columns([0.9, 2.1])
            with col_flow:
                _render_chart(plot_teaching_flowchart(tr.stages, frame.stage_idx), width="stretch")
            with col_vis:
                if frame.detail.get("kind") == "kalman_step":
                    _render_chart(plot_kalman_step_frame(frame.detail), width="stretch")
                else:
                    _render_chart(
                        plot_teaching_graph_frame(
                            tr.variables,
                            frame.adj,
                            frame.undecided,
                            highlight_edge=frame.highlight_edge,
                            highlight_kind=frame.highlight_kind,
                            highlight_cond=frame.highlight_cond,
                            title=f"{tr.method_name} [{tr.data_type}] — Graph at Step {cur_idx + 1}/{n_frames}",
                        ),
                        width="stretch",
                    )
                    if frame.detail.get("kind") == "granger_residuals":
                        _render_chart(plot_granger_residuals_frame(frame.detail), width="stretch")
                    elif frame.detail.get("kind") == "event_shifts":
                        _render_chart(plot_event_shifts_frame(frame.detail), width="stretch")

            with st.expander(f"Show all tests ({len(tr.all_tests)} rows)", expanded=False):
                st.dataframe(pd.DataFrame(tr.all_tests), width="stretch", hide_index=True)

            if ws.teaching_playing:
                if cur_idx < n_frames - 1:
                    time.sleep(0.85)
                    ws.teaching_step = cur_idx + 1
                    st.rerun()
                else:
                    ws.teaching_playing = False


elif active_tab == "Why?":
    hdr_why = f"Why each method works or fails — {ws.name}" if is_csv_ws else f"Why each method works or fails on Step {current_switches.step_id}"
    st.subheader(hdr_why)
    st.caption("Each card summarizes the method in 4 lines, followed by a live diagnosis for this workspace.")
    done_map = ws.method_results if data_is_fresh else {}

    card_methods = [m for m in ALL_DISCOVERY_METHODS if m in METHOD_CARDS]
    cols_why = st.columns(2)
    for idx, m_name in enumerate(card_methods):
        card = METHOD_CARDS[m_name]
        if is_csv_ws:
            diag = (
                "Real CSV dataset — check the Verify and Stability tabs to inspect empirical assumptions."
                if not (METHOD_DATA_TYPE.get(m_name) == "i.i.d." and not current_switches.static)
                else "Data-type warning: this i.i.d. method ignores time order on time-series CSV data."
            )
            diag_lbl = "CSV workspace note:"
        else:
            diag = diagnose_broken_assumption(m_name, current_switches)
            diag_lbl = f"Step {current_switches.step_id} diagnosis:"

        live_score_str = ""
        if m_name in done_map and done_map[m_name].status == "done" and data_is_fresh and ws.sim_result is not None:
            if ws.has_truth:
                sc = score_graph(done_map[m_name].adj, ws.sim_result.truth, done_map[m_name].undecided)
                live_score_str = (
                    f" — <b>This run:</b> F1 strict = {fmt_score(sc.f1_strict)}, F1 lenient = {fmt_score(sc.f1_lenient)} "
                    f"(F={sc.found}, W={sc.wrong}, C={sc.chain}, M={sc.missed})"
                )
            else:
                n_dr = int(np.sum((done_map[m_name].adj > 0) & (done_map[m_name].undecided == 0)))
                live_score_str = f" — <b>This run:</b> {n_dr} drawn arrows (no ground truth)"

        ev_grp = method_evidence_group(m_name)
        ev_badge = (
            f' <span style="display:inline-block;white-space:nowrap;font-size:0.78rem;background:#EEF4FC;'
            f'color:{COLORS["truth"]};border:1px solid #D3E1F5;border-radius:999px;padding:1px 8px;font-weight:500;">{ev_grp}</span>'
            if ev_grp
            else ""
        )
        with cols_why[idx % 2]:
            st.markdown(
                f"""
                <div class="method-card">
                    <h4>{method_label(m_name)}{ev_badge}</h4>
                    <p><b>How it works:</b> {card['how']}</p>
                    <p><b>Assumes:</b> {card['assumes']}</p>
                    <p><b>Outputs:</b> {card['outputs']}</p>
                    <p><b>Main weakness:</b> {card['weakness']}</p>
                    <p style="margin-top:0.5rem;padding-top:0.4rem;border-top:1px solid #EEF2F7;color:{COLORS['found']};">
                        <b>{diag_lbl}</b> {diag}{live_score_str}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )


elif active_tab == "Bridge":
    st.subheader("Bridge: Adjacency Matrices, Dynamic Bayesian Networks, and HMMs")

    st.markdown("### Panel A — VAR Coefficient Matrix (Weighted Adjacency) vs True Adjacency")
    st.write(
        "A linear VAR(1) coefficient matrix is simply a weighted adjacency matrix where entry `(i, j)` measures how strongly `i[t-1]` drives `j[t]`. "
        "Comparing its magnitudes side-by-side with the binary true adjacency matrix shows how regression weights encode causal structure (and where lag-0 or feedback links leak)."
    )
    if current_switches.static:
        st.info("VAR(1) requires a time-series workspace (switch off Static version or pick Steps 2–8).")
    elif not data_is_fresh or ws.sim_result is None:
        _render_empty_simulate_cta(ws, "Simulate this time-series workspace to compute the VAR(1) coefficient matrix.", "bridge_a")
    else:
        sim_res = ws.sim_result
        var_res = ws.method_results.get("Granger") or ws.bridge_var_result
        if var_res is None:
            if st.button("Compute VAR coefficient matrix (Panel A)", key=_ws_key(active_id, "bridge_var_btn")):
                ws.bridge_var_result = run_method("Granger", sim_res)
                st.rerun()
        else:
            c_a1, c_a2 = st.columns(2)
            with c_a1:
                _render_enlargeable_matrix(
                    plot_weighted_matrix(
                        var_res.weights,
                        var_res.variables,
                        var_res.variables,
                        title="VAR Lag-1 Coefficient Matrix",
                        subtitle="Rows = cause (t-1), columns = effect (t)",
                    ),
                    lambda: plot_weighted_matrix(
                        var_res.weights,
                        var_res.variables,
                        var_res.variables,
                        title="VAR Lag-1 Coefficient Matrix",
                        subtitle="Rows = cause (t-1), columns = effect (t)",
                        height=600,
                        focus=True,
                    ),
                    key=_ws_key(active_id, "bridge_var_mat"),
                )
            with c_a2:
                if ws.has_truth:
                    obs_true = sim_res.truth.submatrix_observed(sim_res.truth.direct_adj).astype(float)
                    _render_enlargeable_matrix(
                        plot_weighted_matrix(
                            obs_true,
                            sim_res.truth.observed_vars,
                            sim_res.truth.observed_vars,
                            title="True Direct Adjacency Matrix",
                            subtitle="Rows = cause, columns = effect (1 = direct arrow)",
                        ),
                        lambda: plot_weighted_matrix(
                            obs_true,
                            sim_res.truth.observed_vars,
                            sim_res.truth.observed_vars,
                            title="True Direct Adjacency Matrix",
                            subtitle="Rows = cause, columns = effect (1 = direct arrow)",
                            height=600,
                            focus=True,
                        ),
                        key=_ws_key(active_id, "bridge_true_mat"),
                    )
                else:
                    st.info("No ground-truth graph supplied for this CSV workspace — showing VAR(1) weights only.")

    st.divider()
    st.markdown("### Panel B — Graph Surgery Demo: `do(X)` Cuts All Incoming Arrows")
    st.write(
        "Setting a variable by intervention `do(X = x)` replaces its physical equation, which zeros column `X` of the adjacency matrix. "
        "**An intervention cuts all arrows into X**, severing any upstream confounding or feedback into `X` while preserving its downstream effects."
    )
    if is_csv_ws and not ws.has_truth:
        st.info("Toy-only / known-graph feature: graph surgery requires a known adjacency matrix and simulator equations.")
    else:
        do_var = st.selectbox(
            "Pick a variable X for do(X)",
            options=current_truth.variables,
            index=current_truth.variables.index("u") if "u" in current_truth.variables else 0,
            key=_ws_key(active_id, "bridge_do_var"),
        )
        do_idx = current_truth.idx(do_var)
        adj_before = current_truth.direct_adj.astype(float)
        adj_after = do_cut_matrix(current_truth.direct_adj, do_idx).astype(float)
        cb1, cb2 = st.columns(2)
        with cb1:
            _render_enlargeable_matrix(
                plot_weighted_matrix(adj_before, current_truth.variables, current_truth.variables, f"Before do({do_var})"),
                lambda: plot_weighted_matrix(adj_before, current_truth.variables, current_truth.variables, f"Before do({do_var})", height=600, focus=True),
                key=_ws_key(active_id, f"bridge_do_before_{do_var}"),
            )
        with cb2:
            _render_enlargeable_matrix(
                plot_weighted_matrix(adj_after, current_truth.variables, current_truth.variables, f"After do({do_var}) — column '{do_var}' zeroed"),
                lambda: plot_weighted_matrix(adj_after, current_truth.variables, current_truth.variables, f"After do({do_var}) — column '{do_var}' zeroed", height=600, focus=True),
                key=_ws_key(active_id, f"bridge_do_after_{do_var}"),
            )

        if is_csv_ws:
            st.caption("Toy-only: simulating a counterfactual `do(X)` time series requires the physical simulator equations.")
        elif st.button(f"Simulate do({do_var} = +1.0) at t = 150 vs baseline", key=_ws_key(active_id, "bridge_do_btn")):
            sw_demo = SimSwitches(**{**current_switches.to_dict(), "N": 300, "static": False})
            r_base = simulate(sw_demo)
            r_do = simulate(sw_demo, do_interventions={do_var: (150, 1.0)})
            fig_do = go.Figure()
            t_ax = np.arange(300)
            for v_plot in ["v", "w", "T", "u"]:
                if v_plot in r_base.data_full.columns:
                    diff = r_do.data_full[v_plot].to_numpy() - r_base.data_full[v_plot].to_numpy()
                    fig_do.add_trace(go.Scatter(x=t_ax, y=diff, mode="lines", name=f"Δ {v_plot}"))
            fig_do.add_vline(x=150, line_dash="dash", line_color=COLORS["wrong"])
            fig_do.update_layout(
                title=f"Effect of do({do_var} = +1.0) at t = 150 (Intervened minus Twin Baseline)",
                xaxis_title="Sample index t",
                yaxis_title="Change relative to twin",
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                height=300,
            )
            _render_chart(fig_do, width="stretch")

    st.divider()
    st.markdown("### Panel C — Unrolled Dynamic Bayesian Network (Two Time Slices)")
    st.write(
        "Unrolling a time-series system across slices `t − 1 → t` turns any cyclic feedback summary graph (`T → y → u → w → T`) into an acyclic Dynamic Bayesian Network. "
        "Lag-0 mechanisms (`T → y`, `y → u`) act vertically within slice `t`, while lag-1/lag-d dynamics cross cleanly from `t − 1` to `t`."
    )
    if is_csv_ws and not ws.has_truth:
        st.info("Requires a known ground-truth lagged graph (supply a truth edge-list CSV to view the unrolled DBN).")
    else:
        _render_chart(plot_dbn_unrolled(current_truth, current_switches), width="stretch")

    st.divider()
    st.markdown("### Panel D — Hidden State (Kalman Filter) & Discrete Mode (Step 6b HMM)")
    st.write(
        "When web tension `T` is unmeasured, the state-transition matrix `A` (hidden → next hidden) and measurement matrix `C` (hidden → sensor) are the weighted adjacency matrices of a linear-Gaussian state-space DBN. "
        "In contrast, a Hidden Markov Model's 2×2 transition matrix links discrete latent *states* (healthy vs worn), not physical *variables*, so it is not a causal graph by itself."
    )
    if is_csv_ws:
        st.info("Toy-only feature: the state-space Kalman tension filter and Step 6b roller-wear HMM use the known web-tension plant equations.")
    elif current_switches.static:
        st.info("Kalman state-space recovery requires a time-series step (especially Step 6).")
    elif not data_is_fresh or ws.sim_result is None:
        _render_empty_simulate_cta(ws, "Simulate this time-series step to run the Kalman filter and optional Step 6b HMM.", "bridge_d")
    else:
        sim_res = ws.sim_result
        col_kbtn, col_hbtn = st.columns(2)
        if col_kbtn.button("Run Kalman filter (recover hidden T)", width="stretch", key=_ws_key(active_id, "bridge_kf_btn")):
            ws.bridge_kalman_result = run_kalman_tension(sim_res)
            ws.last_run_at = time.time()
            st.rerun()
        if col_hbtn.button("Run Step 6b 2-state HMM (EXPLORATORY)", width="stretch", key=_ws_key(active_id, "bridge_hmm_btn")):
            sw_6b = SimSwitches(**{**current_switches.to_dict(), "hmm_wear_on": True})
            sim_6b = simulate(sw_6b) if not current_switches.hmm_wear_on else sim_res
            ws.bridge_hmm_result = run_hmm_roller_wear(sim_6b)

        kf_res = ws.bridge_kalman_result
        if kf_res is not None:
            _render_chart(plot_kalman_recovery(kf_res), width="stretch")
            cm1, cm2 = st.columns(2)
            with cm1:
                _render_enlargeable_matrix(
                    plot_weighted_matrix(
                        kf_res["A_mat"],
                        kf_res["state_labels"],
                        kf_res["state_labels"],
                        title="State Transition Matrix A",
                        subtitle="Hidden state(t-1) → Hidden state(t) (row=effect, col=cause in x_t = A x_{t-1})",
                    ),
                    lambda: plot_weighted_matrix(
                        kf_res["A_mat"],
                        kf_res["state_labels"],
                        kf_res["state_labels"],
                        title="State Transition Matrix A",
                        subtitle="Hidden state(t-1) → Hidden state(t) (row=effect, col=cause in x_t = A x_{t-1})",
                        height=600,
                        focus=True,
                    ),
                    key=_ws_key(active_id, "bridge_kf_A"),
                )
            with cm2:
                _render_enlargeable_matrix(
                    plot_weighted_matrix(
                        kf_res["C_mat"],
                        kf_res["obs_labels"],
                        kf_res["state_labels"],
                        title="Measurement Matrix C",
                        subtitle="Hidden state(t) → Recorded observation(t) (y_t = C x_t)",
                    ),
                    lambda: plot_weighted_matrix(
                        kf_res["C_mat"],
                        kf_res["obs_labels"],
                        kf_res["state_labels"],
                        title="Measurement Matrix C",
                        subtitle="Hidden state(t) → Recorded observation(t) (y_t = C x_t)",
                        height=600,
                        focus=True,
                    ),
                    key=_ws_key(active_id, "bridge_kf_C"),
                )

        hmm_res = ws.bridge_hmm_result
        if hmm_res is not None:
            st.markdown("#### Step 6b (`EXPLORATORY`) — 2-State Gaussian HMM on Upstream Roller `v` Residuals")
            ch1, ch2 = st.columns([2.0, 1.0])
            with ch1:
                _render_chart(plot_hmm_decoding(hmm_res), width="stretch")
            with ch2:
                _render_enlargeable_matrix(
                    plot_weighted_matrix(
                        hmm_res["transmat_learned"],
                        hmm_res["state_names"],
                        hmm_res["state_names"],
                        title="Learned 2×2 HMM Transition Matrix",
                        subtitle="P(state t | state t-1) — links states, not variables",
                        height=330,
                    ),
                    lambda: plot_weighted_matrix(
                        hmm_res["transmat_learned"],
                        hmm_res["state_names"],
                        hmm_res["state_names"],
                        title="Learned 2×2 HMM Transition Matrix",
                        subtitle="P(state t | state t-1) — links states, not variables",
                        height=580,
                        focus=True,
                    ),
                    key=_ws_key(active_id, "bridge_hmm_T"),
                )


# ===========================================================================
# GROUP 2 — RESULTS
# ===========================================================================
elif active_tab == "Graphs":
    forb_targets = get_forbidden_targets(ws.method_overrides)
    _render_color_legend(has_truth=ws.has_truth, has_forbidden=bool(forb_targets))
    if forb_targets:
        st.caption(
            f"🔒 Locked inputs (no arrows allowed into): **{', '.join(forb_targets)}** "
            "(shaded grey with 🔒 — from setup knowledge, not data)."
        )
    view_mode = st.radio(
        "Display mode",
        options=["Adjacency matrices", "Network view"],
        horizontal=True,
        key=_ws_key(active_id, "graphs_view_mode"),
    )

    if not data_is_fresh or ws.sim_result is None:
        _render_empty_simulate_cta(ws, "Simulate data first, then select and run methods to compare their graphs against Truth.", "graphs")
        truth_st = build_full_status_matrix(current_truth, is_truth_matrix=True)
        fig_t = (
            plot_adjacency_matrix(current_truth, truth_st, current_switches, "Truth", f"{len(current_truth.direct_edges)} direct arrows")
            if view_mode == "Adjacency matrices"
            else plot_network_view(current_truth, truth_st, current_switches, "Truth", f"{len(current_truth.direct_edges)} direct arrows")
        )
        _render_enlargeable_matrix(
            fig_t,
            lambda: (
                plot_adjacency_matrix(current_truth, truth_st, current_switches, "Truth", f"{len(current_truth.direct_edges)} direct arrows", height=620, focus=True)
                if view_mode == "Adjacency matrices"
                else plot_network_view(current_truth, truth_st, current_switches, "Truth", f"{len(current_truth.direct_edges)} direct arrows", height=620, focus=True)
            ),
            key=_ws_key(active_id, f"graphs_truth_empty_{view_mode}"),
            width="content",
            focus_caption="Truth — direct causal equations",
        )
    else:
        sim_res = ws.sim_result
        done_map = ws.method_results

        panels: List[Dict[str, Any]] = []
        if ws.has_truth:
            panels.append(
                {
                    "title": "Truth",
                    "is_truth": True,
                    "is_baseline": False,
                    "status_mat": build_full_status_matrix(sim_res.truth, is_truth_matrix=True),
                    "caption": f"{len(sim_res.truth.direct_edges)} direct arrows",
                    "lag_info": None,
                }
            )
        for m_name in ALL_DISCOVERY_METHODS:
            if m_name not in done_map:
                continue
            res = done_map[m_name]
            if res.status != "done":
                continue
            if ws.has_truth:
                sc = score_graph(res.adj, sim_res.truth, res.undecided)
                cap = f"found {sc.found} · wrong {sc.wrong} · chain {sc.chain} · missed {sc.missed}"
                if sc.undecided > 0:
                    cap += f" · undec {sc.undecided}"
                st_mat = build_full_status_matrix(sim_res.truth, res.adj, res.undecided)
            else:
                n_dr = int(np.sum((res.adj > 0) & (res.undecided == 0)))
                n_un = int(np.sum(res.undecided > 0))
                cap = f"{n_dr} drawn" + (f" · {n_un} undecided" if n_un > 0 else "") + " (no ground truth)"
                st_mat = build_drawn_only_status_matrix(sim_res.truth.variables, res.adj, res.undecided)
            lag_t = format_method_lag_tag(m_name, ws.method_overrides)
            if lag_t:
                cap = f"{lag_t} · {cap}"
            if METHOD_DATA_TYPE.get(m_name) == "i.i.d." and not current_switches.static and not (
                m_name == "FCI" and current_switches.step_id in ("3b", "3b-strong")
            ):
                cap += " · ⚠️ ignores time order"
            panels.append(
                {
                    "title": f"{method_label(m_name)} ({fmt_runtime(res.runtime_sec)})",
                    "is_truth": False,
                    "is_baseline": str(m_name).startswith("Baseline:"),
                    "status_mat": st_mat,
                    "caption": cap,
                    "lag_info": res.lag_info,
                }
            )

        min_for_methods = 1 if ws.has_truth else 0
        if len(panels) <= min_for_methods:
            with st.container(border=True):
                gc_m, gc_b = st.columns([3.2, 1.2])
                gc_m.markdown("**No methods have run in this workspace yet.** Pick methods in the sidebar (or click **★ Recommended**).")
                if gc_b.button(
                    "▶ Run selected methods",
                    type="primary",
                    disabled=(len(selected_methods) == 0),
                    width="stretch",
                    key=_ws_key(active_id, "cta_run_graphs"),
                ):
                    _execute_run_methods(ws, selected_methods)

        ncols = 2 if pres_mode else 3
        for row_start in range(0, len(panels), ncols):
            cols = st.columns(ncols)
            for c_idx, panel in enumerate(panels[row_start : row_start + ncols]):
                with cols[c_idx]:
                    p_forb = [] if (panel.get("is_truth") or panel.get("is_baseline")) else forb_targets
                    if view_mode == "Adjacency matrices":
                        fig = plot_adjacency_matrix(
                            sim_res.truth,
                            panel["status_mat"],
                            current_switches,
                            panel["title"],
                            panel["caption"],
                            method_lag_info=panel["lag_info"],
                            forbidden_targets=p_forb,
                        )
                        focus_fn = lambda p=panel, pf=p_forb: plot_adjacency_matrix(
                            sim_res.truth,
                            p["status_mat"],
                            current_switches,
                            p["title"],
                            p["caption"],
                            method_lag_info=p["lag_info"],
                            height=620,
                            focus=True,
                            forbidden_targets=pf,
                        )
                    else:
                        fig = plot_network_view(
                            sim_res.truth,
                            panel["status_mat"],
                            current_switches,
                            panel["title"],
                            panel["caption"],
                        )
                        focus_fn = lambda p=panel: plot_network_view(
                            sim_res.truth,
                            p["status_mat"],
                            current_switches,
                            p["title"],
                            p["caption"],
                            height=620,
                            focus=True,
                        )
                    _render_enlargeable_matrix(
                        fig,
                        focus_fn,
                        key=_ws_key(active_id, f"graphs_p_{row_start}_{c_idx}_{view_mode}"),
                        width="stretch",
                        focus_caption=f"{ws.name} — {panel['title']}",
                    )

        if len(panels) > min_for_methods:
            stamp_line = format_stamp_one_line(ws.stamp)
            vars_g = sim_res.truth.variables
            forb_idx_g = {vars_g.index(v) for v in forb_targets if v in vars_g}

            def _apply_forb_to_png_mat(p_dict: Dict[str, Any]) -> List[List[str]]:
                mat_c = [list(r) for r in p_dict["status_mat"]]
                if forb_idx_g and not (p_dict.get("is_truth") or p_dict.get("is_baseline")):
                    for i_r in range(len(vars_g)):
                        for j_c in forb_idx_g:
                            if i_r != j_c and mat_c[i_r][j_c] == "empty":
                                mat_c[i_r][j_c] = "forbidden"
                return mat_c

            png_bytes = export_adjacency_grid_png_bytes(
                sim_res.truth,
                [(p["title"], _apply_forb_to_png_mat(p), p["caption"]) for p in panels],
                suptitle=(
                    f"{ws.name} (CSV)"
                    if is_csv_ws
                    else f"{ws.name} (Step {current_switches.step_id}, Seed {current_switches.seed})"
                ),
                stamp_line=stamp_line,
            )
            st.download_button(
                "⬇ Download matrices PNG (with stamp)",
                data=png_bytes,
                file_name=f"matrices_{ws.switches.step_id}_seed{ws.switches.seed}.png",
                mime="image/png",
            )

        not_run = [method_label(m) for m in ALL_DISCOVERY_METHODS if m not in done_map]
        failed = [f"{method_label(m)} ({done_map[m].notes})" for m in done_map if done_map[m].status != "done"]
        if failed:
            st.warning("Not completed: " + " | ".join(failed))

        # Method-specific diagnostic panels (SINDy equations, ICP environments, CCM note)
        if "SINDy" in done_map and done_map["SINDy"].status == "done":
            s_ex = done_map["SINDy"].extra
            with st.expander("SINDy fitted equations vs true equations (rounded to 2 decimals)", expanded=True):
                st.caption(
                    f"Threshold = **{s_ex.get('threshold', 0.05):.2f}** on standardised scale · "
                    f"Degree = **{s_ex.get('degree', 1)}** · tau_max = **{s_ex.get('tau_max', 3)}**. "
                    "Adjust the threshold slider in the sidebar (**Method options**) to see how sparsity changes the graph."
                )
                eq_rows = []
                eq_raw = s_ex.get("equations_raw", {})
                eq_true = s_ex.get("true_equations", {})
                for v_nm in done_map["SINDy"].variables:
                    eq_rows.append(
                        {
                            "Variable": v_nm,
                            "SINDy fitted equation": eq_raw.get(v_nm, "—"),
                            "True equation (truth.py)": eq_true.get(v_nm, "— (not available)"),
                        }
                    )
                st.dataframe(pd.DataFrame(eq_rows), width="stretch", hide_index=True)

        if "ICP" in done_map and done_map["ICP"].status == "done":
            i_ex = done_map["ICP"].extra
            env_u = i_ex.get("environments_used", {})
            with st.expander("ICP environments used & per-target invariance", expanded=True):
                st.markdown(
                    f"**Environments used:** {env_u.get('description', '—')}  \n"
                    f"**Counts per environment:** `{env_u.get('counts', {})}`"
                )
                pt_rows = []
                for v_nm, info in i_ex.get("per_target", {}).items():
                    if info["status"] == "no_invariant_set":
                        par_str = "no invariant set found"
                    else:
                        par_str = ", ".join(info["parents"]) if info["parents"] else "∅ (no lagged parents)"
                    pt_rows.append(
                        {
                            "Target": v_nm,
                            "Invariance outcome": info["status"].replace("_", " "),
                            "Accepted sets": info["n_accepted_sets"],
                            "Recovered parents (intersection)": par_str,
                            "Pre-selected candidates": ", ".join(info.get("candidates", [])),
                        }
                    )
                st.dataframe(pd.DataFrame(pt_rows), width="stretch", hide_index=True)

        if "CCM" in done_map and done_map["CCM"].status == "done":
            c_ex = done_map["CCM"].extra
            st.info(
                f"**CCM note:** Convergent Cross Mapping is a **pairwise** dynamics-reconstruction method "
                f"(N={c_ex.get('n_used', '?')}, {c_ex.get('n_surrogates', 50)} circular-shift surrogates, "
                f"selected E={c_ex.get('E_by_var', {})}). Because it tests pairs in isolation, it cannot "
                "separate direct causes from indirect paths — expect yellow chain arrows."
            )

        if not_run:
            st.caption("Not run yet: " + ", ".join(not_run))


elif active_tab == "Scores":
    st.subheader(
        f"Scores — {ws.name}" + ("" if is_csv_ws else f" (seed {current_switches.seed})")
    )
    if is_csv_ws and not ws.has_truth:
        st.info(
            "**Scores hidden:** no ground-truth causal graph was supplied for this CSV workspace. "
            "Use the **Graphs**, **Stability**, and **Verify** tabs to inspect drawn arrows, bootstrap stability, and data-only RR3 checks."
        )
        if ws.sim_result is not None and ws.method_results:
            sum_rows = []
            for m_name in ALL_DISCOVERY_METHODS:
                if m_name not in ws.method_results:
                    continue
                res = ws.method_results[m_name]
                n_dr = int(np.sum((res.adj > 0) & (res.undecided == 0))) if res.status == "done" else None
                n_un = int(np.sum(res.undecided > 0)) if res.status == "done" else None
                sum_rows.append(
                    {
                        "Method": method_label(m_name),
                        "Data type": METHOD_DATA_TYPE.get(m_name, "any"),
                        "Max lag": format_method_lag_tag(m_name, ws.method_overrides) or "—",
                        "Status": res.status,
                        "Drawn arrows": n_dr,
                        "Undecided": n_un,
                        "Runtime": fmt_runtime(res.runtime_sec),
                        "Notes": res.notes,
                    }
                )
            if sum_rows:
                st.dataframe(
                    pd.DataFrame(sum_rows),
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Data type": st.column_config.Column(help=f"i.i.d.: {term_help('i.i.d.')} | time series: {term_help('time series')}"),
                        "Undecided": st.column_config.Column(help=term_help("undecided")),
                    },
                )
    elif not data_is_fresh or ws.sim_result is None:
        _render_empty_simulate_cta(ws, "Simulate data and run methods to compute single-run scores.", "scores")
    else:
        sim_res = ws.sim_result
        done_map = ws.method_results
        score_map: Dict[str, ScoreSummary] = {}
        table_rows: List[Dict[str, Any]] = []

        for m_name in ALL_DISCOVERY_METHODS:
            if m_name not in done_map:
                continue
            res = done_map[m_name]
            if res.status != "done":
                table_rows.append(
                    {
                        "Method": method_label(m_name),
                        "Data type": METHOD_DATA_TYPE.get(m_name, "any"),
                        "Max lag": format_method_lag_tag(m_name, ws.method_overrides) or "—",
                        "Status": res.status,
                        "Found": None, "Wrong": None, "Chain": None, "Missed": None, "Undecided": None,
                        "Precision (strict)": "—", "Recall": "—", "F1 strict": "—", "F1 lenient": "—",
                        "Ancestral F1": "—", "SHD": None,
                        "Runtime": fmt_runtime(res.runtime_sec),
                        "Notes": res.notes,
                    }
                )
                continue
            sc = score_graph(res.adj, sim_res.truth, res.undecided)
            score_map[method_label(m_name)] = sc
            table_rows.append(
                {
                    "Method": method_label(m_name),
                    "Data type": METHOD_DATA_TYPE.get(m_name, "any"),
                    "Max lag": format_method_lag_tag(m_name, ws.method_overrides) or "—",
                    "Status": "done",
                    "Found": sc.found,
                    "Wrong": sc.wrong,
                    "Chain": sc.chain,
                    "Missed": sc.missed,
                    "Undecided": sc.undecided,
                    "Precision (strict)": fmt_score(sc.precision_strict),
                    "Recall": fmt_score(sc.recall_strict),
                    "F1 strict": fmt_score(sc.f1_strict),
                    "F1 lenient": fmt_score(sc.f1_lenient),
                    "Ancestral F1": fmt_score(sc.ancestral_f1),
                    "SHD": sc.shd,
                    "Runtime": fmt_runtime(res.runtime_sec),
                    "Notes": res.notes,
                }
            )

        if not score_map:
            st.info("No methods have finished yet for this workspace. Tick methods and click **Run selected methods**.")
        else:
            plot_scores = dict(score_map)
            for bname in ("Baseline: all", "Baseline: empty"):
                if bname not in plot_scores:
                    bres = run_method(bname, sim_res)
                    bsc = score_graph(bres.adj, sim_res.truth, bres.undecided)
                    plot_scores[bname] = bsc
                    table_rows.append(
                        {
                            "Method": bname,
                            "Data type": "any",
                            "Max lag": "—",
                            "Status": "baseline",
                            "Found": bsc.found,
                            "Wrong": bsc.wrong,
                            "Chain": bsc.chain,
                            "Missed": bsc.missed,
                            "Undecided": bsc.undecided,
                            "Precision (strict)": fmt_score(bsc.precision_strict),
                            "Recall": fmt_score(bsc.recall_strict),
                            "F1 strict": fmt_score(bsc.f1_strict),
                            "F1 lenient": fmt_score(bsc.f1_lenient),
                            "Ancestral F1": fmt_score(bsc.ancestral_f1),
                            "SHD": bsc.shd,
                            "Runtime": fmt_runtime(0.0),
                            "Notes": bres.notes,
                        }
                    )

            _render_chart(plot_f1_bar_chart(plot_scores), width="stretch")
            scores_df = pd.DataFrame(table_rows)
            st.dataframe(
                scores_df,
                width="stretch",
                hide_index=True,
                column_config={
                    "Data type": st.column_config.Column(help=f"i.i.d.: {term_help('i.i.d.')} | time series: {term_help('time series')}"),
                    "Wrong": st.column_config.Column(help=term_help("wrong")),
                    "Chain": st.column_config.Column(help=term_help("chain")),
                    "Missed": st.column_config.Column(help=term_help("missed")),
                    "Undecided": st.column_config.Column(help=term_help("undecided")),
                    "F1 strict": st.column_config.Column(help=term_help("F1 strict")),
                    "F1 lenient": st.column_config.Column(help=term_help("F1 lenient")),
                    "SHD": st.column_config.Column(help=term_help("SHD")),
                },
            )
            st.download_button(
                "⬇ Download scores CSV (with stamp)",
                data=dataframe_to_stamped_csv(scores_df, format_stamp_one_line(ws.stamp)),
                file_name=f"scores_step{ws.switches.step_id}_seed{ws.switches.seed}.csv",
                mime="text/csv",
            )

    st.divider()
    st.subheader("Saved 20-seed benchmark results (seeds 42–61)")
    saved_csv = RESULTS_DIR / "summary_20seeds.csv"
    saved_meta = RESULTS_DIR / "metadata.json"

    col_btn1, col_btn2 = st.columns([1, 3])
    with col_btn1:
        if st.button("Load saved 20-seed results", width="stretch"):
            st.session_state["show_saved_20"] = True
    with col_btn2:
        if st.session_state["show_saved_20"]:
            if st.button("Hide saved results"):
                st.session_state["show_saved_20"] = False
                st.rerun()

    if st.session_state["show_saved_20"]:
        if not saved_csv.exists() or not saved_meta.exists():
            st.warning("Saved 20-seed results not found in `results/`. Run `python run_all.py` first.")
        else:
            df20 = pd.read_csv(saved_csv)
            with open(saved_meta, "r", encoding="utf-8") as f:
                meta20 = json.load(f)
            st.success(
                f"**Saved 20-seed results** (seeds {meta20['seeds'][0]}–{meta20['seeds'][-1]}) — "
                f"generated on **{meta20['generated_at']}**."
            )
            step_scope = st.radio(
                "Cross-step chart scope",
                options=["Core steps (1 → 6)", "All steps (1 → 8)"],
                horizontal=True,
            )
            steps_plot = (
                ["1", "2", "2b", "3a", "3b", "3b-strong", "4", "5", "6"]
                if step_scope.startswith("Core")
                else ["1", "2", "2b", "3a", "3b", "3b-strong", "4", "4b", "4b-hidden", "4c", "4d", "4e-nonlin", "5", "6", "8"]
            )
            _render_chart(plot_cross_step_f1(df20, steps=steps_plot), width="stretch")

            step_sub = df20[df20["step_id"] == current_switches.step_id]
            if not step_sub.empty:
                st.markdown(f"**Saved 20-seed summary for Step `{current_switches.step_id}`**")
                disp = pd.DataFrame(
                    {
                        "Method": [method_label(m) for m in step_sub["method"]],
                        "Data type": [METHOD_DATA_TYPE.get(m, "any") for m in step_sub["method"]],
                        "Found": [fmt_score(v) for v in step_sub["found_mean"]],
                        "Wrong": [fmt_score(v) for v in step_sub["wrong_mean"]],
                        "Chain": [fmt_score(v) for v in step_sub["chain_mean"]],
                        "Missed": [fmt_score(v) for v in step_sub["missed_mean"]],
                        "Undecided": [fmt_score(v) for v in step_sub["undecided_mean"]],
                        "F1 strict (mean)": [fmt_score(v) for v in step_sub["f1_strict_mean"]],
                        "F1 strict 95% CI": [
                            f"[{fmt_score(lo)}, {fmt_score(hi)}]"
                            for lo, hi in zip(step_sub["f1_strict_ci_low"], step_sub["f1_strict_ci_high"])
                        ],
                        "F1 lenient (mean)": [fmt_score(v) for v in step_sub["f1_lenient_mean"]],
                        "SHD (mean)": [fmt_score(v) for v in step_sub["shd_mean"]],
                        "Runtime": [fmt_runtime(v) for v in step_sub["runtime_sec_mean"]],
                    }
                )
                st.dataframe(
                    disp,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Data type": st.column_config.Column(help=f"i.i.d.: {term_help('i.i.d.')} | time series: {term_help('time series')}"),
                        "Wrong": st.column_config.Column(help=term_help("wrong")),
                        "Chain": st.column_config.Column(help=term_help("chain")),
                        "Missed": st.column_config.Column(help=term_help("missed")),
                        "Undecided": st.column_config.Column(help=term_help("undecided")),
                        "F1 strict (mean)": st.column_config.Column(help=term_help("F1 strict")),
                        "F1 lenient (mean)": st.column_config.Column(help=term_help("F1 lenient")),
                        "SHD (mean)": st.column_config.Column(help=term_help("SHD")),
                    },
                )
            else:
                st.info(f"No saved discovery benchmark table for Step `{current_switches.step_id}` (see Root cause tab for Step 7).")


elif active_tab == "Ensemble":
    casc_cfg_ens = _ensure_cascade_cfg(ws)
    casc_grp_ens = cascade_evidence_group(casc_cfg_ens)
    casc_flow_ens = cascade_flow_label(stages_from_config(casc_cfg_ens))
    ens_group_map: Dict[str, str | None] = {"Cascade": casc_grp_ens}
    ens_custom_runners = {"Cascade": make_cascade_runner(casc_cfg_ens, has_truth=ws.has_truth)}

    non_base_ens = [m for m in ALL_DISCOVERY_METHODS if not m.startswith("Baseline:")]
    if is_csv_ws:
        non_base_ens = [
            m for m in non_base_ens
            if not method_disabled_reason(ws, m) and not m.startswith("Event study")
        ]
    if current_switches.static:
        avail_ens_methods = [m for m in non_base_ens if METHOD_DATA_TYPE.get(m) == "i.i.d."]
        default_ens_methods = [m for m in ("PC", "FCI", "GES", "DirectLiNGAM") if m in avail_ens_methods]
    else:
        avail_ens_methods = list(non_base_ens)
        default_ens_methods = [
            m for m in ("Granger", "PCMCI", "PCMCI+", "VAR-LiNGAM", "SINDy", "DYNOTEARS")
            if m in avail_ens_methods
        ]
        if current_switches.step_id == "4e-nonlin" and "PCMCI-nonlinear" in avail_ens_methods:
            default_ens_methods.append("PCMCI-nonlinear")
        if current_switches.step_id == "5" and "Event study (placebo)" in avail_ens_methods:
            default_ens_methods.append("Event study (placebo)")
    if _cascade_is_compatible(ws, casc_cfg_ens) and "Cascade" not in avail_ens_methods:
        avail_ens_methods.append("Cascade")

    ens_hdr_l, ens_hdr_r = st.columns([3.4, 1.15], vertical_alignment="center")
    ens_hdr_l.subheader(f"Ensemble View — {ws.name}")
    if not pres_mode:
        all_weight_ms = list(dict.fromkeys(list(avail_ens_methods) + list(ws.ensemble_results.get("stage1", {}).get("stabilities", {}).keys())))
        ens_hdr_r.button(
            "↺ Reset to defaults",
            width="stretch",
            key=_ws_key(active_id, "ens_reset_btn"),
            help="Restore τ_stab, seeds, combination rule, k, group-aware mode, weights, Auto weights, and methods to config.py defaults (keeps all cached Stage 1 runs and results).",
            on_click=reset_ensemble_widget_state,
            kwargs={
                "state": st.session_state,
                "ws_id": active_id,
                "default_methods": default_ens_methods,
                "all_weight_methods": all_weight_ms,
                "is_csv_ws": is_csv_ws,
            },
        )
    st.markdown(
        '<div class="ugent-banner">'
        f"<strong>Two-stage consensus:</strong> Stage 1 measures each method's stability across runs "
        f"(keeping arrows with frequency ≥ τ_stab); Stage 2 votes across each {term_badge_html('evidence group')}.<br>"
        f"<strong>Important:</strong> {ENSEMBLE_INFO_LINE}<br>"
        f"<span style='font-size:0.88rem;color:#334155;'>{ENSEMBLE_LAG_NOTE} "
        "Defaults (<code>τ_stab = 0.60</code>, <code>Majority of groups k = ⌈G/2⌉</code>) are fixed by reasoning before looking at scores.</span>"
        "</div>",
        unsafe_allow_html=True,
    )

    def _ens_group_of(m_name: str, stabs_lookup: Dict[str, Any] | None = None) -> str | None:
        if m_name == "Cascade":
            if stabs_lookup and m_name in stabs_lookup and getattr(stabs_lookup[m_name], "evidence_group", None):
                return stabs_lookup[m_name].evidence_group
            return casc_grp_ens
        return method_evidence_group(m_name)

    def _ens_method_fmt(m_name: str) -> str:
        if m_name == "Cascade":
            dt_c = cascade_data_type(casc_cfg_ens)
            grp = casc_grp_ens or "Other"
            short_f = casc_flow_ens if len(casc_flow_ens) <= 46 else casc_flow_ens[:45] + "…"
            return f"Cascade ({short_f}) [{dt_c}] · {grp}"
        grp = method_evidence_group(m_name) or "Other"
        return f"{method_label(m_name)} · {grp}"

    # --- Stage 1 Configuration (Stability per method) ---
    if not pres_mode:
        with st.container(border=True):
            st.markdown("#### Stage 1 — Stability per method (reuses Stability cache)")
            ec1, ec2, ec3 = st.columns([1.45, 0.85, 0.95])
            emode_k = _ws_key(active_id, "ens_mode")
            if is_csv_ws:
                st.session_state[emode_k] = "bootstrap"
                ens_mode = "bootstrap"
                ec1.info(
                    "Real CSV data uses **"
                    + ("plain bootstrap (i.i.d.)" if current_switches.static else "moving-block bootstrap")
                    + "**."
                )
            else:
                st.session_state.setdefault(emode_k, "seeds")
                ens_mode = ec1.radio(
                    "Stage 1 resampling",
                    options=["seeds", "bootstrap"],
                    format_func=lambda x: (
                        "Many seeds (independent simulations)"
                        if x == "seeds"
                        else ("Plain bootstrap (i.i.d.)" if current_switches.static else "Block bootstrap")
                    ),
                    horizontal=True,
                    key=emode_k,
                )

            eruns_k = _ws_key(active_id, "ens_n_seeds")
            st.session_state.setdefault(eruns_k, DEFAULT_PARAMS["ensemble_default_seeds"])
            ens_n_seeds = int(ec2.number_input("Seeds / runs (S)", min_value=5, max_value=50, step=5, key=eruns_k))

            eblk_k = _ws_key(active_id, "ens_block_len")
            st.session_state.setdefault(eblk_k, DEFAULT_PARAMS["bootstrap_block_len"])
            if ens_mode == "bootstrap" and not current_switches.static:
                ens_block_len = int(ec3.number_input("Block length", min_value=5, max_value=200, step=5, key=eblk_k))
            else:
                ens_block_len = int(st.session_state[eblk_k])
                ec3.caption("Seeds start at workspace seed." if ens_mode == "seeds" else "Plain row bootstrap.")

            em_k = _ws_key(active_id, "ens_methods")
            if em_k not in st.session_state:
                st.session_state[em_k] = list(default_ens_methods)
            else:
                st.session_state[em_k] = [m for m in st.session_state[em_k] if m in avail_ens_methods]
            ens_methods = st.multiselect(
                "Methods in ensemble (grouped by evidence group; baselines excluded)",
                options=avail_ens_methods,
                format_func=_ens_method_fmt,
                key=em_k,
            )

            ens_seed_list = list(range(int(current_switches.seed), int(current_switches.seed) + ens_n_seeds))
            cached_map, missing_ens_methods = collect_cached_stabilities(
                ws, ens_methods, ens_mode, ens_seed_list, ens_block_len
            )
            if ens_methods:
                n_cached = len(cached_map)
                n_miss = len(missing_ens_methods)
                if n_miss == 0:
                    st.caption(
                        f"✅ All **{n_cached} / {len(ens_methods)}** selected method(s) are already cached "
                        "(instant Stage 2 vote, ~0 s)."
                    )
                else:
                    obs_rt = {m: r.runtime_sec for m, r in ws.method_results.items() if r.status == "done"}
                    c_latest_rt = ws.cascade_results.get("latest")
                    if c_latest_rt is not None and getattr(c_latest_rt, "total_runtime_sec", 0.0) > 0:
                        obs_rt["Cascade"] = float(c_latest_rt.total_runtime_sec)
                    n_vars_ov = len(ws.sim_result.data_obs.columns) if (is_csv_ws and ws.sim_result is not None) else None
                    est_e = estimate_runtime_sec(
                        current_switches,
                        missing_ens_methods,
                        1,
                        ens_n_seeds,
                        observed_runtimes=obs_rt,
                        n_vars_override=n_vars_ov,
                    )
                    ens_pilot_sig = (
                        ens_mode, tuple(missing_ens_methods),
                        str(sorted(current_switches.to_dict().items())), str(ws.method_overrides),
                        json.dumps(casc_cfg_ens, sort_keys=True) if "Cascade" in missing_ens_methods else "",
                    )
                    e_pilot = ws.ensemble_results.get("_pilot")
                    if e_pilot is not None and e_pilot.get("sig") == ens_pilot_sig:
                        tot = sum(e_pilot["sec"].get(m, 0.0) for m in missing_ens_methods) * ens_n_seeds
                        est_e = dict(est_e)
                        est_e.update(
                            total_sec=tot,
                            needs_confirm=tot > 120.0,
                            measured=True,
                            label=(f"about {tot:.0f} s" if tot < 60 else f"about {tot / 60.0:.1f} min"),
                        )
                    else:
                        tot_raw = float(est_e["total_sec"])
                        est_e = dict(est_e)
                        est_e["label"] = f"about {tot_raw:.0f} s" if tot_raw < 60 else f"about {tot_raw / 60.0:.1f} min"

                    ep1, ep2 = st.columns([3.0, 1.2])
                    ep1.caption(
                        f"Estimated runtime: **{est_e['label']}** "
                        f"({n_cached} cached · {n_miss} to run × {ens_n_seeds} runs)"
                        + (" · measured on this computer" if est_e.get("measured") else " · rough guess: press ⏱ Time a test run for a real estimate")
                    )
                    if ep2.button(
                        "⏱ Time a test run",
                        disabled=len(missing_ens_methods) == 0,
                        width="stretch",
                        key=_ws_key(active_id, "ens_pilot_btn"),
                        help="Runs each uncached method once on one seed and times it.",
                    ):
                        with st.spinner("Timing one test run of each uncached method…"):
                            sec = pilot_runtime_sec(
                                SimSwitches(**current_switches.to_dict()),
                                list(missing_ens_methods),
                                None,
                                None,
                                resampling="fixed" if is_csv_ws else "seeds",
                                base_sim_result=ws.sim_result if is_csv_ws else None,
                                base_method_overrides=copy.deepcopy(ws.method_overrides),
                                custom_runners=ens_custom_runners if "Cascade" in missing_ens_methods else None,
                            )
                        ws.ensemble_results["_pilot"] = {"sig": ens_pilot_sig, "sec": sec}
                        st.rerun()
            else:
                est_e = {"needs_confirm": False, "label": "0 s"}

            ens_confirm_ok = True
            if missing_ens_methods and est_e.get("needs_confirm"):
                st.warning(f"Estimated runtime is **{est_e['label']}** (> 2 minutes). Tick to confirm before running.")
                ens_confirm_ok = st.checkbox(
                    "Yes, run this long ensemble",
                    value=False,
                    key=_ws_key(active_id, "ens_confirm_long"),
                )

            e_job: SweepJob | None = ws.ensemble_results.get("_job")
            e_running = e_job is not None and e_job.is_running()

            eb_run, eb_cancel = st.columns([1.4, 1.0])
            if eb_run.button(
                "▶ Run ensemble",
                type="primary",
                disabled=(e_running or len(ens_methods) == 0 or not ens_confirm_ok),
                width="stretch",
                key=_ws_key(active_id, "ens_run_btn"),
            ):
                if len(missing_ens_methods) == 0:
                    # Everything is already cached — assemble Stage 1 immediately
                    ws.ensemble_results["stage1"] = {
                        "stabilities": cached_map,
                        "methods": list(ens_methods),
                        "seeds": ens_seed_list,
                        "resampling": ens_mode,
                        "block_len": ens_block_len,
                        "truth": current_truth,
                        "runtime_sec": 0.0,
                        "cancelled": False,
                        "stamp": ws.refresh_stamp(seeds=ens_seed_list),
                    }
                    ws.last_run_at = time.time()
                    st.rerun()
                else:
                    base_sim = ws.sim_result if data_is_fresh else None
                    base_iv = ws.sim_interv_data if data_is_fresh else None
                    job = SweepJob(
                        {
                            "base_switches": SimSwitches(**current_switches.to_dict()),
                            "methods": list(missing_ens_methods),
                            "param_key": None,
                            "values": [None],
                            "seeds": ens_seed_list,
                            "workspace_name": ws.name,
                            "resampling": ens_mode,
                            "base_sim_result": base_sim,
                            "base_interv_data": base_iv,
                            "block_len": int(ens_block_len),
                            "base_method_overrides": copy.deepcopy(ws.method_overrides),
                            "custom_runners": ens_custom_runners if "Cascade" in missing_ens_methods else None,
                            "include_baselines": False,
                        }
                    )
                    ws.ensemble_results["_job"] = job
                    ws.ensemble_results["_job_meta"] = {
                        "methods": list(ens_methods),
                        "cached_map": cached_map,
                        "seeds": ens_seed_list,
                        "resampling": ens_mode,
                        "block_len": ens_block_len,
                    }
                    job.start()
                    st.rerun()

            if e_running and e_job is not None:
                if eb_cancel.button("⏹ Cancel", width="stretch", key=_ws_key(active_id, "ens_cancel_btn")):
                    e_job.cancel()
                    st.rerun()

    # Live progress polling for active background Ensemble Stage 1 job
    e_job = ws.ensemble_results.get("_job")
    if e_job is not None:
        done_n, tot_n, status_txt, elapsed = e_job.progress()
        if e_job.is_running():
            eta = e_job.eta_sec()
            eta_txt = (
                f" · about {eta:.0f} s left"
                if eta is not None and eta < 90
                else (f" · about {eta / 60:.1f} min left" if eta is not None else "")
            )
            st.progress(min(1.0, done_n / max(1, tot_n)), text=f"{status_txt} ({done_n}/{tot_n} · {elapsed:.0f}s{eta_txt})")
            time.sleep(0.25)
            st.rerun()
        else:
            if e_job.error:
                st.error(f"Ensemble run failed: {e_job.error}")
            elif e_job.result is not None:
                jmeta = ws.ensemble_results.get("_job_meta", {})
                fresh_stabs = extract_method_stabilities_from_sweep(
                    e_job.result, group_map=ens_group_map, source="fresh"
                )
                if not e_job.result.cancelled:
                    store_stage1_cache(
                        ws,
                        fresh_stabs,
                        jmeta.get("resampling", "seeds"),
                        jmeta.get("seeds", e_job.result.seeds),
                        int(jmeta.get("block_len", DEFAULT_PARAMS["bootstrap_block_len"])),
                    )
                merged_stabs = dict(jmeta.get("cached_map", {}))
                merged_stabs.update(fresh_stabs)
                ordered_stabs = {m: merged_stabs[m] for m in jmeta.get("methods", list(merged_stabs.keys())) if m in merged_stabs}
                ws.ensemble_results["stage1"] = {
                    "stabilities": ordered_stabs,
                    "methods": list(ordered_stabs.keys()),
                    "seeds": list(jmeta.get("seeds", e_job.result.seeds)),
                    "resampling": str(jmeta.get("resampling", e_job.result.resampling)),
                    "block_len": int(jmeta.get("block_len", e_job.result.block_len)),
                    "truth": e_job.result.truth,
                    "runtime_sec": float(e_job.result.runtime_sec),
                    "cancelled": bool(e_job.result.cancelled),
                    "stamp": e_job.result.stamp,
                }
                ws.last_run_at = time.time()
            ws.ensemble_results.pop("_job", None)
            ws.ensemble_results.pop("_job_meta", None)
            st.rerun()

    # --- Stage 2: Vote Across Methods & Display ---
    stage1_data = ws.ensemble_results.get("stage1")
    if stage1_data is None:
        st.info("Choose methods and seeds above, then press **▶ Run ensemble** to compute stability and vote across evidence groups.")
    else:
        stabs_map = stage1_data["stabilities"]
        ens_truth = stage1_data["truth"]
        if stage1_data.get("cancelled"):
            st.warning("Stage 1 was cancelled partway through; showing completed runs.")

        # Reference simulation for Auto-weights checks (uses workspace data or lightweight single seed if needed)
        sim_for_aw = ws.sim_result if data_is_fresh else ws.ensemble_results.get("_aw_sim")
        if sim_for_aw is None and not is_csv_ws:
            sim_for_aw = simulate(SimSwitches(**current_switches.to_dict()))
            ws.ensemble_results["_aw_sim"] = sim_for_aw

        aw_details = compute_auto_weights(
            sim_for_aw,
            list(stabs_map.keys()),
            switches=current_switches,
            interv_data=ws.sim_interv_data if data_is_fresh else None,
            method_overrides=ws.method_overrides,
        )

        # Stage 2 voting controls (instant recomputation from cached Stage 1 stabilities)
        tau_k = _ws_key(active_id, "ens_tau_stab")
        rule_k = _ws_key(active_id, "ens_rule")
        k_k = _ws_key(active_id, "ens_k_groups")
        ga_k = _ws_key(active_id, "ens_group_aware")
        gagg_k = _ws_key(active_id, "ens_group_agg")
        aw_k = _ws_key(active_id, "ens_auto_weights")

        st.session_state.setdefault(tau_k, DEFAULT_PARAMS["ensemble_default_tau_stab"])
        st.session_state.setdefault(rule_k, DEFAULT_PARAMS["ensemble_default_rule"])
        st.session_state.setdefault(k_k, DEFAULT_PARAMS["ensemble_default_k"])
        st.session_state.setdefault(ga_k, DEFAULT_PARAMS["ensemble_default_group_aware"])
        st.session_state.setdefault(gagg_k, DEFAULT_PARAMS["ensemble_default_group_agg"])
        st.session_state.setdefault(aw_k, DEFAULT_PARAMS["ensemble_default_auto_weights"])

        manual_weights: Dict[str, float] = {}
        if not pres_mode:
            with st.container(border=True):
                st.markdown("#### Stage 2 — Vote across evidence groups (instant on cached Stage 1)")
                v1, v2, v3, v4 = st.columns([1.05, 1.35, 0.95, 0.95])
                tau_stab_val = float(
                    v1.slider(
                        "Stability cutoff τ_stab",
                        min_value=0.10,
                        max_value=1.00,
                        step=0.05,
                        key=tau_k,
                        help="Keep an arrow for method m only if f_m(e) ≥ τ_stab (default 0.60, fixed before seeing scores).",
                    )
                )
                rule_val = str(
                    v2.selectbox(
                        "Combination rule",
                        options=ENSEMBLE_RULES,
                        format_func=lambda r: ENSEMBLE_RULE_LABELS[r],
                        key=rule_k,
                    )
                )
                group_aware_val = bool(
                    v3.checkbox(
                        "Group-aware",
                        key=ga_k,
                        help="One vote per evidence group so close relatives do not double-count. " + term_help("evidence group"),
                    )
                )
                group_agg_val = str(
                    v3.radio(
                        "Within a group",
                        options=["any", "majority"],
                        format_func=lambda x: "Any member" if x == "any" else "Majority (>50%)",
                        horizontal=True,
                        disabled=not group_aware_val,
                        key=gagg_k,
                    )
                )
                auto_weights_val = bool(
                    v4.toggle(
                        "Auto weights",
                        key=aw_k,
                        help="Automatically lowers a method's weight when its statistical assumption check fails on this data.",
                    )
                )

                # Compute active group count G to bound k slider cleanly
                active_grps_preview = []
                for m_nm, m_d in stabs_map.items():
                    if m_d.status == "done" and m_d.n_runs > 0:
                        w_check = aw_details[m_nm].multiplier if auto_weights_val else 1.0
                        if w_check > 0:
                            g_nm = (_ens_group_of(m_nm, stabs_map) or m_nm) if group_aware_val else m_nm
                            if g_nm not in active_grps_preview:
                                active_grps_preview.append(g_nm)
                max_g_slider = max(1, len(active_grps_preview))
                if int(st.session_state[k_k]) > max_g_slider:
                    st.session_state[k_k] = max_g_slider
                if rule_val == "at_least_k":
                    if max_g_slider > 1:
                        k_val = int(
                            v1.slider(
                                f"Minimum agreeing groups k (1 … {max_g_slider})",
                                min_value=1,
                                max_value=max_g_slider,
                                step=1,
                                key=k_k,
                                help="Custom group threshold k (default rule is Majority of groups k = ⌈G/2⌉).",
                            )
                        )
                    else:
                        k_val = 1
                        v1.caption("Only 1 active group (k = 1).")
                elif rule_val == "majority_groups":
                    k_val = max(1, int(np.ceil(max_g_slider / 2.0)))
                    v1.caption(f"Majority rule: **k = ⌈{max_g_slider}/2⌉ = {k_val}** of {max_g_slider} active group(s).")
                else:
                    k_val = int(st.session_state[k_k])

                # Optional per-method weights + Auto weights assumption-check reasons
                with st.expander(
                    "Method weights & Auto-weight assumption checks",
                    expanded=auto_weights_val,
                ):
                    w_cols_hdr = st.columns([1.4, 1.15, 0.75, 0.75, 2.2])
                    w_cols_hdr[0].markdown("**Method**")
                    w_cols_hdr[1].markdown("**Evidence group**")
                    w_cols_hdr[2].markdown("**Base weight**")
                    w_cols_hdr[3].markdown("**Effective**")
                    w_cols_hdr[4].markdown("**Assumption check / reason**")
                    for m_nm in stabs_map:
                        mw_k = _ws_key(active_id, f"ens_mw_{m_nm}")
                        st.session_state.setdefault(mw_k, 1.0)
                        wc = st.columns([1.4, 1.15, 0.75, 0.75, 2.2])
                        wc[0].markdown(f"`{m_nm}`")
                        wc[1].caption(_ens_group_of(m_nm, stabs_map) or "—")
                        base_w = float(
                            wc[2].number_input(
                                f"w_{m_nm}",
                                min_value=0.0,
                                max_value=2.0,
                                step=0.1,
                                label_visibility="collapsed",
                                key=mw_k,
                            )
                        )
                        manual_weights[m_nm] = base_w
                        aw_i = aw_details.get(m_nm)
                        eff_w = round(base_w * (aw_i.multiplier if (auto_weights_val and aw_i) else 1.0), 2)
                        wc[3].markdown(f"**{eff_w:.2f}**")
                        md_i = stabs_map[m_nm]
                        if md_i.status != "done" or md_i.n_runs <= 0:
                            wc[4].caption(f"Not run: {md_i.notes or md_i.status}")
                        elif auto_weights_val and aw_i and aw_i.reasons:
                            wc[4].caption("⚠️ " + " ; ".join(aw_i.reasons))
                        elif aw_i and aw_i.reasons:
                            wc[4].caption("ℹ️ (Auto weights off) " + " ; ".join(aw_i.reasons))
                        else:
                            wc[4].caption("✓ Assumption checks passed")
        else:
            tau_stab_val = float(st.session_state[tau_k])
            rule_val = str(st.session_state[rule_k])
            k_val = int(st.session_state[k_k])
            group_aware_val = bool(st.session_state[ga_k])
            group_agg_val = str(st.session_state[gagg_k])
            auto_weights_val = bool(st.session_state[aw_k])
            for m_nm in stabs_map:
                manual_weights[m_nm] = float(st.session_state.get(_ws_key(active_id, f"ens_mw_{m_nm}"), 1.0))

        eff_ens_group_map = {"Cascade": _ens_group_of("Cascade", stabs_map)}
        # Support flags for Pipeline (from Interventions & Verify tab checks)
        sup_flags = extract_verify_and_intervention_support(
            ens_truth.observed_vars,
            method_stabilities=stabs_map,
            tau_stab=tau_stab_val,
            method_results=ws.method_results if data_is_fresh else None,
            verify_results=ws.verify_results,
            group_map=eff_ens_group_map,
        )

        ens_res: EnsembleResult = combine_ensemble(
            stabs_map,
            ens_truth,
            tau_stab=tau_stab_val,
            rule=rule_val,
            k_groups=k_val,
            group_aware=group_aware_val,
            group_agg=group_agg_val,
            manual_weights=manual_weights,
            auto_weights=auto_weights_val,
            auto_weight_details=aw_details,
            group_map=eff_ens_group_map,
            support_flags=sup_flags,
            has_truth=ws.has_truth,
            n_seeds=len(stage1_data["seeds"]),
            resampling=stage1_data["resampling"],
            runtime_sec=float(stage1_data.get("runtime_sec", 0.0)),
            stamp=stage1_data.get("stamp", {}),
        )
        ws.ensemble_results["latest"] = ens_res

        # Summary header: active groups, skipped methods, Pipeline notes
        ens_ov = stage1_data.get("stamp", {}).get("method_overrides") or ws.method_overrides
        if ens_res.active_groups:
            def _fmt_grp_member(m_nm: str) -> str:
                lt = format_method_lag_tag(m_nm, ens_ov)
                return f"{m_nm} ({lt})" if lt else m_nm

            grp_pills = " ".join(
                f'<span style="display:inline-block;background:#EEF4FC;color:#0E2A52;border:1px solid #C5D8F6;'
                f'border-radius:999px;padding:2px 9px;font-size:0.82rem;margin:2px 3px 2px 0;">'
                f'<strong>{g}</strong>: {", ".join(_fmt_grp_member(m) for m in ens_res.group_members[g])}</span>'
                for g in ens_res.active_groups
            )
            st.markdown(
                f"<div style='margin:0.2rem 0 0.5rem 0;'><strong>Active voting groups ({ens_res.n_active_groups}):</strong> {grp_pills}</div>",
                unsafe_allow_html=True,
            )
        if ens_res.skipped_methods:
            sk_txt = " · ".join(f"{m} ({rsn})" for m, rsn in ens_res.skipped_methods.items())
            st.caption(f"Excluded from vote (weight 0 or not run): {sk_txt}")
        for pn in ens_res.pipeline_notes:
            st.warning(pn)

        # --- 1. Ensemble Adjacency Matrix ("k / G" + truth overlay + hover) ---
        st.markdown("### 1. Ensemble vote matrix (`k / G` groups)")
        st.markdown(
            '<div class="legend-row">'
            f'<span class="legend-chip"><span class="legend-box" style="background:#FFFFFF;border:2px solid {COLORS["truth"]};color:{COLORS["truth"]};">✓</span>Found (true direct)</span>'
            f'<span class="legend-chip"><span class="legend-box" style="background:rgba(255,210,0,0.38);border:2px solid {COLORS["chain"]};color:{COLORS["truth"]};">⇢</span>Chain (indirect)</span>'
            f'<span class="legend-chip"><span class="legend-box" style="background:rgba(242,166,94,0.32);border:2px solid {COLORS["wrong"]};color:{COLORS["truth"]};">×</span>Wrong (FP)</span>'
            f'<span class="legend-chip"><span class="legend-box" style="background:#DCE3EC;border:2px dotted #64748B;color:{COLORS["truth"]};">·</span>Missed (true)</span>'
            f'<span class="legend-chip"><span class="legend-box" style="background:{COLORS["undecided"]};border:2px dashed {FOUND_ACCESSIBLE_COLOR};color:{COLORS["truth"]};">○</span>Undecided (tie / no dir)</span>'
            f'<span class="legend-chip"><span class="legend-box" style="background:{COLORS["hidden"]};"></span>Hidden var</span>'
            + (f'<span class="legend-chip"><span class="legend-box" style="background:#FFFFFF;border:1.5px solid {COLORS["truth"]};color:{COLORS["truth"]};">★</span>Verify / Interv. support</span>' if ens_res.rule == "pipeline" else "")
            + "</div>",
            unsafe_allow_html=True,
        )
        _render_enlargeable_matrix(
            plot_ensemble_matrix(ens_res, height=490),
            lambda _er=ens_res: plot_ensemble_matrix(_er, height=640, focus=True),
            key=_ws_key(active_id, f"ens_mat_{ens_res.rule}_{ens_res.k_groups}_{ens_res.tau_stab}"),
            focus_caption=f"Ensemble Vote Matrix — {ws.name}",
        )
        st.caption("Hover any cell to see every method's Stage 1 stability f_m(e) and its evidence group.")

        # --- 2. Comparison table under the matrix (Ensemble vs Best single vs Baselines) ---
        st.markdown("### 2. Ensemble vs best single method and trivial baselines")
        if ws.has_truth and not ens_res.comparison_df.empty:
            cdisp = ens_res.comparison_df.copy()
            for col in ("F1 strict", "F1 lenient"):
                cdisp[col] = [fmt_score(v) for v in cdisp[col]]
            cdisp["SHD"] = [fmt_score(v) if (isinstance(v, float) and not v.is_integer()) else f"{int(round(v))}" for v in cdisp["SHD"]]
            st.dataframe(
                cdisp,
                width="stretch",
                hide_index=True,
                column_config={
                    "F1 strict": st.column_config.Column(help=term_help("F1 strict")),
                    "F1 lenient": st.column_config.Column(help=term_help("F1 lenient")),
                    "SHD": st.column_config.Column(help=term_help("SHD")),
                    "Wrong": st.column_config.Column(help=term_help("wrong")),
                    "Chain": st.column_config.Column(help=term_help("chain")),
                    "Missed": st.column_config.Column(help=term_help("missed")),
                    "Undecided": st.column_config.Column(help=term_help("undecided")),
                },
            )
        else:
            st.info(
                f"No ground truth supplied — Ensemble selected **{int(ens_res.adj.sum())}** directed arrow(s) "
                f"and **{int(ens_res.undecided.sum() // 2)}** undecided pair(s)."
            )

        # --- 3. Explanatory F1-against-k plot ---
        st.markdown("### 3. Precision / recall trade-off across k (`1 … G`) — *for explanation only*")
        b_all_f1 = None
        if not ens_res.comparison_df.empty:
            b_rows = ens_res.comparison_df[ens_res.comparison_df["Model"].str.startswith("Baseline: all")]
            if not b_rows.empty:
                b_all_f1 = float(b_rows["F1 strict"].iloc[0])
        _render_chart(
            plot_ensemble_f1_vs_k(
                ens_res.f1_vs_k_df,
                ens_res.k_groups,
                baseline_all_f1=b_all_f1,
                has_truth=ws.has_truth,
                height=380,
            ),
            width="stretch",
            key=_ws_key(active_id, f"ens_f1k_{ens_res.rule}_{ens_res.k_groups}_{ens_res.tau_stab}"),
        )

        # --- Detailed tables & stamped export ---
        if not pres_mode:
            with st.expander("Per-method Stage 1 breakdown & edge vote list", expanded=False):
                if not ens_res.per_method_df.empty:
                    pm_disp = ens_res.per_method_df.copy()
                    if "method_key" in pm_disp.columns:
                        lag_col = [format_method_lag_tag(str(mk), ens_ov) or "—" for mk in pm_disp["method_key"]]
                        ins_at = list(pm_disp.columns).index("Method") + 1 if "Method" in pm_disp.columns else 1
                        pm_disp.insert(ins_at, "Max lag", lag_col)
                        pm_disp = pm_disp.drop(columns=["method_key"])
                    for col in ("F1 strict (mean)", "F1 lenient (mean)", "SHD (mean)", "F1 strict (τ_stab)", "F1 lenient (τ_stab)", "SHD (τ_stab)"):
                        if col in pm_disp.columns:
                            pm_disp[col] = [fmt_score(v) for v in pm_disp[col]]
                    st.dataframe(pm_disp, width="stretch", hide_index=True)

                # Build edge-level vote table for all selected / undecided edges
                e_rows = []
                obs_v = ens_res.variables
                td_obs = ens_truth.submatrix_observed(ens_truth.direct_adj) if ws.has_truth else None
                ta_obs = ens_truth.submatrix_observed(ens_truth.ancestral_adj) if ws.has_truth else None
                for i, src in enumerate(obs_v):
                    for j, dst in enumerate(obs_v):
                        if i == j:
                            continue
                        is_sel = ens_res.adj[i, j] == 1
                        is_und = ens_res.undecided[i, j] == 1 and i < j
                        if not (is_sel or is_und):
                            continue
                        if is_und:
                            arrow_s = f"{src} ○—○ {dst}"
                            k_c = int(ens_res.adj_pair_group_count[i, j])
                            t_st = "undecided"
                        else:
                            arrow_s = f"{src} → {dst}"
                            k_c = int(ens_res.dir_group_count[i, j])
                            if ws.has_truth and td_obs is not None and ta_obs is not None:
                                t_st = "found ✓" if td_obs[i, j] == 1 else ("chain ⇢" if ta_obs[i, j] == 1 else "wrong ×")
                            else:
                                t_st = "selected"
                        sup_s = ", ".join(ens_res.support_flags.get((i, j), [])) or "—"
                        e_rows.append(
                            {
                                "Edge": arrow_s,
                                "Votes": f"{k_c} / {ens_res.n_active_groups}",
                                "Vote share": fmt_pct(ens_res.vote_share[i, j]),
                                "Status": t_st,
                                "Verify / Interventions support": sup_s,
                            }
                        )
                if e_rows:
                    edge_df = pd.DataFrame(e_rows)
                    st.dataframe(edge_df, width="stretch", hide_index=True)
                    stamp_line = format_stamp_one_line(ens_res.stamp or ws.stamp)
                    st.download_button(
                        "⬇ Download ensemble edges CSV (stamped)",
                        data=dataframe_to_stamped_csv(edge_df, stamp_line),
                        file_name=f"ensemble_step{ws.switches.step_id}_{ens_res.rule}.csv",
                        mime="text/csv",
                    )


elif active_tab == "Cascade":
    casc_cfg = _ensure_cascade_cfg(ws)
    st.subheader(f"Cascade View — {ws.name}")
    st.markdown(
        '<div class="ugent-banner">'
        "<strong>Chain methods as sequential filters:</strong> Whereas <em>Ensemble</em> runs methods side by side and votes, "
        "a <em>Cascade</em> runs them one after another — each stage only tests the links (or time windows) the previous stage let through. "
        "<strong>All variables stay in the data</strong> at every stage so dropping a common cause never creates wrong arrows downstream. "
        "A true link lost in an early stage can never come back."
        "</div>",
        unsafe_allow_html=True,
    )

    if current_switches.static and cascade_data_type(casc_cfg) == "time series" and not pres_mode:
        ci_l, ci_r = st.columns([3.0, 1.3], vertical_alignment="center")
        ci_l.info("This workspace is **static (i.i.d.)**, while the current cascade contains time-series stages.")
        if ci_r.button("Load default i.i.d. cascade", width="stretch", key=_ws_key(active_id, "casc_load_iid")):
            ws.cascade_config = default_cascade_config(is_static=True)
            _clear_cascade_widget_keys(active_id)
            st.rerun()

    # Available links-filter methods for this workspace
    non_base_casc = [m for m in ALL_DISCOVERY_METHODS if not m.startswith("Baseline:")]
    if is_csv_ws:
        non_base_casc = [m for m in non_base_casc if not method_disabled_reason(ws, m)]
    if current_switches.static:
        avail_casc_links = [m for m in non_base_casc if METHOD_DATA_TYPE.get(m) == "i.i.d."]
    else:
        avail_casc_links = list(non_base_casc)
    non_alpha_methods = {"SINDy", "VAR-LiNGAM", "DYNOTEARS", "DirectLiNGAM", "GES"}

    # --- Top Builder Controls: Preset Loader, Recommend Button & Split Option ---
    if not pres_mode:
        with st.container(border=True):
            pc1, pc2, pc_rec, pc3 = st.columns([2.05, 0.72, 0.98, 2.05], gap="small", vertical_alignment="top")
            pk_key = _ws_key(active_id, "casc_preset_pick")
            cur_pk = casc_cfg.get("preset_key")
            st.session_state.setdefault(pk_key, cur_pk if cur_pk in CASCADE_PRESET_ORDER else CASCADE_PRESET_ORDER[0])
            picked_preset = pc1.selectbox(
                "Load example cascade",
                options=CASCADE_PRESET_ORDER,
                format_func=lambda k: CASCADE_PRESETS[k]["label"],
                key=pk_key,
            )
            pc2.markdown("<div style='height:1.72rem;'></div>", unsafe_allow_html=True)
            if pc2.button("Load", width="stretch", key=_ws_key(active_id, "casc_load_preset_btn")):
                ws.cascade_config = default_cascade_config(preset_key=picked_preset)
                _clear_cascade_widget_keys(active_id)
                st.rerun()
            pc_rec.markdown("<div style='height:1.72rem;'></div>", unsafe_allow_html=True)
            if pc_rec.button(
                "✨ Recommend",
                width="stretch",
                disabled=not data_is_fresh,
                key=_ws_key(active_id, "casc_recommend_btn"),
                help="Run 7 quick statistical checks on the observed data (no ground truth used) and suggest cascades.",
            ):
                with st.spinner("Running data checks (no truth used)…"):
                    rep = recommend_cascades(
                        ws.sim_result.data_obs,
                        is_static=bool(current_switches.static),
                        meta=ws.sim_result.meta,
                        interv_data=ws.sim_interv_data,
                        tau_ref=3,
                        seed=int(current_switches.seed),
                    )
                ws.cascade_results["_recommend"] = rep
                st.rerun()
            pc1.caption(CASCADE_PRESETS[picked_preset]["description"])

            split_key = _ws_key(active_id, "casc_split_data")
            st.session_state.setdefault(
                split_key, bool(casc_cfg.get("split_data", DEFAULT_PARAMS["cascade_default_split"]))
            )
            split_choice = pc3.radio(
                "Data split across links stages",
                options=[True, False],
                format_func=lambda b: (
                    "Split: first half screens, second half confirms" if b else "Same data for all stages"
                ),
                key=split_key,
                help=SPLIT_EXPLANATION,
            )
            casc_cfg["split_data"] = bool(split_choice)
            has_tf_stage = any(s.get("filter_type") == "time" for s in casc_cfg.get("stages", []))
            pc3.caption(
                SPLIT_EXPLANATION
                + (" With a time filter, the split happens inside the selected windows." if has_tf_stage else "")
            )

    # --- Part B: Recommendation Panel (shown after user clicks "✨ Recommend") ---
    rec_rep: RecommendationReport | None = ws.cascade_results.get("_recommend")
    if rec_rep is not None:
        with st.container(border=True):
            rh_l, rh_r = st.columns([4.0, 0.85], vertical_alignment="center")
            rh_l.markdown(
                f"#### ✨ Recommended cascades — *data checks only, no truth used* "
                f"<span style='display:inline-block;white-space:nowrap;font-size:0.82rem;color:#64748B;font-weight:400;'>"
                f"({rec_rep.n_samples:,} rows × {rec_rep.n_vars} vars · {fmt_runtime(rec_rep.runtime_sec)})</span>",
                unsafe_allow_html=True,
            )
            if not pres_mode and rh_r.button("Hide", width="stretch", key=_ws_key(active_id, "casc_rec_hide_btn")):
                ws.cascade_results.pop("_recommend", None)
                st.rerun()
            st.caption(
                "All 7 checks inspect only the observed data — never the true graph or preset ID. "
                "Rules come from reasoning about method assumptions, not from tuning on benchmark scores."
            )

            import html as _html
            tr_parts: List[str] = []
            for ch in rec_rep.checks:
                if not ch.applicable:
                    badge_html = (
                        "<span style='display:inline-block;white-space:nowrap;background:#F1F5F9;color:#475569;"
                        "border:1px solid #CBD5E1;border-radius:999px;padding:1px 8px;font-size:0.78rem;'>— n/a</span>"
                    )
                    row_bg = "#FFFFFF"
                elif ch.triggered:
                    badge_html = (
                        "<span style='display:inline-block;white-space:nowrap;background:#FEF3C7;color:#92400E;"
                        "border:1px solid #FCD34D;border-radius:999px;padding:1px 8px;font-size:0.78rem;font-weight:600;'>⚠️ Triggered</span>"
                    )
                    row_bg = "#FFFDF5"
                else:
                    badge_html = (
                        "<span style='display:inline-block;white-space:nowrap;background:#ECFDF5;color:#065F46;"
                        "border:1px solid #A7F3D0;border-radius:999px;padding:1px 8px;font-size:0.78rem;'>✓ Clear</span>"
                    )
                    row_bg = "#FFFFFF"
                tr_parts.append(
                    f"<tr style='background:{row_bg};border-top:1px solid #E2E8F0;'>"
                    f"<td style='padding:6px 9px;font-weight:600;color:#0F172A;vertical-align:top;width:22%;'>{_html.escape(ch.label)}</td>"
                    f"<td style='padding:6px 8px;vertical-align:top;width:12%;'>{badge_html}</td>"
                    f"<td style='padding:6px 9px;color:#334155;vertical-align:top;width:31%;'>{_html.escape(ch.metric_text)}</td>"
                    f"<td style='padding:6px 9px;color:#1E293B;vertical-align:top;width:35%;'>{_html.escape(ch.suggestion)}</td>"
                    f"</tr>"
                )
            st.markdown(
                "<div style='border:1px solid #E2E8F0;border-radius:7px;overflow:hidden;margin:0.2rem 0 0.45rem 0;'>"
                "<table style='width:100%;border-collapse:collapse;font-size:0.84rem;line-height:1.35;'>"
                "<thead><tr style='background:#F8FAFC;color:#475569;text-align:left;font-size:0.8rem;'>"
                "<th style='padding:6px 9px;font-weight:600;'>Check</th>"
                "<th style='padding:6px 8px;font-weight:600;'>Result</th>"
                "<th style='padding:6px 9px;font-weight:600;'>Observed statistic</th>"
                "<th style='padding:6px 9px;font-weight:600;'>Implication</th>"
                "</tr></thead>"
                f"<tbody>{''.join(tr_parts)}</tbody></table></div>",
                unsafe_allow_html=True,
            )

            # General rules (always shown)
            gr_html = "".join(f"<li>{r_txt}</li>" for r_txt in rec_rep.general_rules)
            st.markdown(
                '<div style="background:#F8FAFC;border:1px solid #CBD5E1;border-radius:6px;'
                'padding:7px 12px;margin:0.35rem 0 0.65rem 0;font-size:0.85rem;color:#334155;">'
                f'<strong>General rules (always apply):</strong><ul style="margin:3px 0 0 18px;padding:0;">{gr_html}</ul></div>',
                unsafe_allow_html=True,
            )

            # Ranked suggestion cards
            for rec in rec_rep.recommendations:
                badge = "★ Primary suggestion" if rec.rank == 1 else f"Option #{rec.rank}"
                sp_pill = "Split ON" if rec.split_data else "Split OFF"
                with st.container(border=True):
                    sc_l, sc_r = st.columns([3.8, 1.1], vertical_alignment="center")
                    sc_l.markdown(
                        f"**{badge}:** `{rec.title}` &nbsp; "
                        f"<span style='display:inline-block;white-space:nowrap;background:#EEF4FC;color:{COLORS['truth']};border:1px solid #BFDBFE;"
                        f"border-radius:999px;padding:1px 8px;font-size:0.78rem;'>{sp_pill}</span>",
                        unsafe_allow_html=True,
                    )
                    sc_l.markdown(f"<span style='font-size:0.9rem;color:#1E293B;'>{rec.reason}</span>", unsafe_allow_html=True)
                    sc_l.caption(rec.split_reason)
                    for rw in rec.warnings:
                        sc_l.caption(f"ℹ️ {rw}")
                    if not is_csv_ws:
                        bm = lookup_saved_benchmark_score(current_switches.step_id, rec)
                        if bm is not None and bm.get("metrics_cell"):
                            ci_bit = ""
                            if bm.get("f1_strict_ci_lo") is not None and bm.get("f1_strict_ci_hi") is not None:
                                ci_bit = f" (95% CI {bm['f1_strict_ci_lo']:.2f}–{bm['f1_strict_ci_hi']:.2f})"
                            rt_bit = f" · {fmt_runtime(bm['runtime_sec'])}" if pd.notna(bm.get("runtime_sec")) else ""
                            sc_l.markdown(
                                f"<div style='display:inline-block;background:#FFFBEB;border:1px solid #FCD34D;"
                                f"border-radius:5px;padding:2px 8px;font-size:0.8rem;color:#78350F;margin-top:2px;'>"
                                f"<strong>Step {current_switches.step_id} saved 20-seed score:</strong> "
                                f"<code>{bm['metrics_cell']}</code>{ci_bit}{rt_bit} — "
                                f"<em>benchmark result, not used to choose</em></div>",
                                unsafe_allow_html=True,
                            )
                    if not pres_mode and sc_r.button(
                        "Use this cascade",
                        type=("primary" if rec.rank == 1 else "secondary"),
                        width="stretch",
                        key=_ws_key(active_id, f"casc_rec_use_{rec.rank}"),
                    ):
                        import copy as _copy
                        ws.cascade_config = _copy.deepcopy(rec.cascade_config)
                        _clear_cascade_widget_keys(active_id)
                        st.session_state["_pending_toast"] = f"Loaded: {rec.title} (press ▶ Run cascade to run)"
                        st.rerun()

    # --- Live Chain Flow Strip ---
    stages_dicts: List[Dict[str, Any]] = casc_cfg.setdefault("stages", [])
    stages_obj_preview = stages_from_config(casc_cfg)
    ev_grp_prev = cascade_evidence_group(stages_obj_preview)
    if stages_obj_preview:
        pill_parts: List[str] = []
        for s_i, st_o in enumerate(stages_obj_preview, start=1):
            if st_o.filter_type == "time":
                bg, bd = "#FEF9C3", "#EAB308"
                tag = "time"
            elif st_o.role == "screen":
                bg, bd = "#EEF4FC", "#93C5FD"
                tag = f"screen, α={st_o.alpha:g}" if st_o.method not in non_alpha_methods else "screen"
            else:
                bg, bd = "#DBEAFE", COLORS["found"]
                tag = f"confirm, α={st_o.alpha:g}" if st_o.method not in non_alpha_methods else "confirm"
            extra_lbl = ""
            if st_o.method == "PCMCI-nonlinear" and st_o.params.get("cond_ind_test"):
                extra_lbl = f" [{st_o.params['cond_ind_test']}]"
            pill_parts.append(
                f'<span style="display:inline-block;background:{bg};color:{COLORS["truth"]};'
                f'border:1.5px solid {bd};border-radius:999px;padding:4px 12px;font-size:0.88rem;'
                f'font-weight:600;margin:2px 0;">S{s_i}: {st_o.method}{extra_lbl} '
                f'<span style="font-weight:400;color:#334155;">({tag})</span></span>'
            )
        flow_html = ' <span style="font-size:1.1rem;font-weight:700;color:#475569;margin:0 4px;">→</span> '.join(pill_parts)
    else:
        flow_html = '<span style="color:#64748B;">(empty cascade — add a stage below)</span>'
    grp_badge = (
        f'<span style="display:inline-block;background:#F1F5F9;color:#334155;border:1px solid #CBD5E1;'
        f'border-radius:6px;padding:2px 8px;font-size:0.8rem;margin-left:10px;">'
        f'Evidence group: <strong>{ev_grp_prev or "None"}</strong> (last stage)</span>'
    )
    st.markdown(
        f"<div style='margin:0.35rem 0 0.7rem 0;line-height:2.1;'>{flow_html}{grp_badge}</div>",
        unsafe_allow_html=True,
    )

    # --- Vertical Stage Cards (hidden in presentation mode) ---
    if not pres_mode:
        mutated_stages = False
        n_st = len(stages_dicts)
        seen_links_so_far = 0
        for idx in range(n_st):
            sd = stages_dicts[idx]
            sid = str(sd.get("stage_id") or f"st_{idx}")
            sd["stage_id"] = sid
            params = sd.setdefault("params", {})
            with st.container(border=True):
                # Compact card header strip: stage label + speed badge on left, ↑ ↓ ✕ buttons on right
                if sd["filter_type"] == "time":
                    hdr_badge = "time filter (row selection)"
                elif seen_links_so_far == 0:
                    hdr_badge = "first links stage (full candidate set)"
                elif sd["method"] in NATIVE_SPEED_GAIN_NOTES:
                    hdr_badge = f"✓ {NATIVE_SPEED_GAIN_NOTES[sd['method']]}"
                else:
                    hdr_badge = "no speed gain (fits full, intersects candidates)"

                hc_l, hc_r = st.columns([3.8, 1.35], gap="small", vertical_alignment="center")
                hc_l.markdown(
                    f"<span style='font-weight:700;font-size:0.96rem;color:{COLORS['truth']};'>Stage {idx + 1}</span>"
                    f"<span style='font-size:0.8rem;color:#64748B;margin-left:10px;'>{hdr_badge}</span>",
                    unsafe_allow_html=True,
                )
                with hc_r:
                    with st.container(horizontal=True, horizontal_alignment="right", gap="small"):
                        if st.button("↑", disabled=(idx == 0), key=_ws_key(active_id, f"casc_st_{sid}_up"), help="Move stage up"):
                            stages_dicts[idx - 1], stages_dicts[idx] = stages_dicts[idx], stages_dicts[idx - 1]
                            casc_cfg["preset_key"] = None
                            st.rerun()
                        if st.button("↓", disabled=(idx == n_st - 1), key=_ws_key(active_id, f"casc_st_{sid}_dn"), help="Move stage down"):
                            stages_dicts[idx + 1], stages_dicts[idx] = stages_dicts[idx], stages_dicts[idx + 1]
                            casc_cfg["preset_key"] = None
                            st.rerun()
                        if st.button("✕", disabled=(n_st <= 1), key=_ws_key(active_id, f"casc_st_{sid}_rm"), help="Remove stage"):
                            stages_dicts.pop(idx)
                            casc_cfg["preset_key"] = None
                            st.rerun()

                rc1, rc2, rc3, rc4 = st.columns(
                    [0.95, 2.55, 1.25, 0.95],
                    gap="small",
                    vertical_alignment="bottom",
                )

                ft_opts = ["links"] if current_switches.static else ["links", "time"]
                cur_ft = sd.get("filter_type", "links")
                if cur_ft not in ft_opts:
                    cur_ft = "links"
                    sd["filter_type"] = "links"
                ft_k = _ws_key(active_id, f"casc_st_{sid}_ft")
                st.session_state.setdefault(ft_k, cur_ft)
                if st.session_state[ft_k] not in ft_opts:
                    st.session_state[ft_k] = cur_ft
                new_ft = str(
                    rc1.selectbox(
                        "Filter type",
                        options=ft_opts,
                        format_func=lambda x: "Links" if x == "links" else "Time",
                        key=ft_k,
                    )
                )
                if new_ft != sd.get("filter_type"):
                    sd["filter_type"] = new_ft
                    sd["method"] = TIME_FILTER_METHODS[0] if new_ft == "time" else (avail_casc_links[0] if avail_casc_links else "Granger")
                    sd["params"] = {}
                    st.session_state.pop(_ws_key(active_id, f"casc_st_{sid}_meth"), None)
                    casc_cfg["preset_key"] = None
                    mutated_stages = True

                m_opts = TIME_FILTER_METHODS if sd["filter_type"] == "time" else avail_casc_links
                cur_m = sd.get("method", m_opts[0] if m_opts else "Granger")
                if cur_m not in m_opts and m_opts:
                    cur_m = m_opts[0]
                    sd["method"] = cur_m
                mk = _ws_key(active_id, f"casc_st_{sid}_meth")
                st.session_state.setdefault(mk, cur_m)
                if st.session_state[mk] not in m_opts and m_opts:
                    st.session_state[mk] = cur_m
                new_m = str(
                    rc2.selectbox(
                        "Method" if sd["filter_type"] == "links" else "Time filter",
                        options=m_opts,
                        format_func=(lambda m: m) if sd["filter_type"] == "time" else method_label,
                        key=mk,
                    )
                )
                if new_m != sd.get("method"):
                    sd["method"] = new_m
                    sd["params"] = {}
                    casc_cfg["preset_key"] = None
                    mutated_stages = True

                if sd["filter_type"] == "time":
                    rc3.caption("Role\n\n`time`")
                    rc4.caption("α\n\n`—`")
                else:
                    prev_role = sd.get("role", "confirm")
                    rk = _ws_key(active_id, f"casc_st_{sid}_role")
                    st.session_state.setdefault(rk, prev_role if prev_role in ("screen", "confirm") else "confirm")
                    new_role = str(
                        rc3.selectbox(
                            "Role",
                            options=["screen", "confirm"],
                            format_func=lambda r: "screen (loose)" if r == "screen" else "confirm (strict)",
                            key=rk,
                            help="Sets default α (screen = 0.20, confirm = 0.05). You can still edit α.",
                        )
                    )
                    if new_role != prev_role:
                        sd["role"] = new_role
                        sd["alpha"] = float(
                            DEFAULT_PARAMS["cascade_screen_alpha"]
                            if new_role == "screen"
                            else DEFAULT_PARAMS["cascade_confirm_alpha"]
                        )
                        st.session_state.pop(_ws_key(active_id, f"casc_st_{sid}_alpha"), None)
                        casc_cfg["preset_key"] = None
                        mutated_stages = True

                    uses_alpha = sd["method"] not in non_alpha_methods
                    ak = _ws_key(active_id, f"casc_st_{sid}_alpha")
                    st.session_state.setdefault(ak, float(sd.get("alpha", DEFAULT_PARAMS["cascade_confirm_alpha"])))
                    new_alpha = float(
                        rc4.number_input(
                            "α",
                            min_value=0.001,
                            max_value=0.50,
                            step=0.01,
                            format="%.3f",
                            disabled=not uses_alpha,
                            key=ak,
                            help=(
                                "Significance level for this stage."
                                if uses_alpha
                                else "This method uses its threshold or BIC score below instead of α."
                            ),
                        )
                    )
                    if uses_alpha and abs(new_alpha - float(sd.get("alpha", 0.05))) > 1e-9:
                        sd["alpha"] = new_alpha
                        casc_cfg["preset_key"] = None

                # Compact method-specific settings row
                m_cur = sd["method"]
                base_mcfg = METHOD_CONFIG.get(m_cur, {})
                sp_cols = st.columns([1.0, 1.0, 1.0, 1.0, 1.85], gap="small", vertical_alignment="bottom")
                if sd["filter_type"] == "time":
                    if m_cur == "HMM regimes":
                        kmin_k = _ws_key(active_id, f"casc_st_{sid}_kmin")
                        kmax_k = _ws_key(active_id, f"casc_st_{sid}_kmax")
                        sel_k = _ws_key(active_id, f"casc_st_{sid}_hsel")
                        st.session_state.setdefault(kmin_k, int(params.get("k_min", DEFAULT_PARAMS["cascade_hmm_k_min"])))
                        st.session_state.setdefault(kmax_k, int(params.get("k_max", DEFAULT_PARAMS["cascade_hmm_k_max"])))
                        st.session_state.setdefault(sel_k, list(params.get("selected_states") or []))
                        params["k_min"] = int(sp_cols[0].number_input("Min states K", min_value=2, max_value=4, step=1, key=kmin_k))
                        if int(st.session_state[kmax_k]) < params["k_min"]:
                            st.session_state[kmax_k] = params["k_min"]
                        params["k_max"] = int(sp_cols[1].number_input("Max states K", min_value=max(2, params["k_min"]), max_value=4, step=1, key=kmax_k))
                        st.session_state[sel_k] = [s for s in st.session_state[sel_k] if 0 <= int(s) < params["k_max"]]
                        sel_st = sp_cols[2].multiselect(
                            "Keep state(s)",
                            options=list(range(params["k_max"])),
                            key=sel_k,
                            help="Leave empty to auto-pick the state least like normal operation.",
                        )
                        params["selected_states"] = list(sel_st) if sel_st else None
                        md_k = _ws_key(active_id, f"casc_st_{sid}_mdsd")
                        st.session_state.setdefault(md_k, float(params.get("min_mean_diff_sd", DEFAULT_PARAMS["cascade_hmm_min_mean_diff_sd"])))
                        params["min_mean_diff_sd"] = float(
                            sp_cols[3].number_input(
                                "Min Δμ (SD)",
                                min_value=0.0,
                                max_value=3.0,
                                step=0.1,
                                format="%.1f",
                                key=md_k,
                                help="Minimum mean shift vs normal state on ≥1 variable; otherwise 'not run: no distinct regime'.",
                            )
                        )
                        sp_cols[4].caption("Compares K=1..4 by BIC; stops if K=1 or max Δμ < threshold.")
                    else:
                        wm_k = _ws_key(active_id, f"casc_st_{sid}_wmode")
                        mb_k = _ws_key(active_id, f"casc_st_{sid}_mb")
                        ma_k = _ws_key(active_id, f"casc_st_{sid}_ma")
                        ct_k = _ws_key(active_id, f"casc_st_{sid}_cth")
                        st.session_state.setdefault(wm_k, str(params.get("window_mode", "auto")))
                        st.session_state.setdefault(mb_k, int(params.get("margin_before", DEFAULT_PARAMS["cascade_window_margin_before"])))
                        st.session_state.setdefault(ma_k, int(params.get("margin_after", DEFAULT_PARAMS["cascade_window_margin_after"])))
                        st.session_state.setdefault(ct_k, float(params.get("cusum_thresh", DEFAULT_PARAMS["cascade_cusum_thresh"])))
                        params["window_mode"] = str(sp_cols[0].selectbox("Source", options=["auto", "known", "cusum"], key=wm_k))
                        params["margin_before"] = int(sp_cols[1].number_input("Margin before", min_value=0, max_value=500, step=10, key=mb_k))
                        params["margin_after"] = int(sp_cols[2].number_input("Margin after", min_value=10, max_value=1000, step=10, key=ma_k))
                        params["cusum_thresh"] = float(sp_cols[3].number_input("CUSUM thresh", min_value=2.0, max_value=50.0, step=1.0, key=ct_k))
                        sp_cols[4].caption("Uses known fault/regime times, else VAR(1) residual CUSUM.")
                else:
                    if m_cur == "Granger":
                        ml_k = _ws_key(active_id, f"casc_st_{sid}_maxlags")
                        fl_k = _ws_key(active_id, f"casc_st_{sid}_fixedlag")
                        st.session_state.setdefault(ml_k, int(params.get("maxlags", base_mcfg.get("maxlags", 5))))
                        st.session_state.setdefault(fl_k, int(params.get("fixed_lag") or 0))
                        params["maxlags"] = int(sp_cols[0].number_input("maxlags", min_value=1, max_value=10, step=1, key=ml_k))
                        fl_v = int(sp_cols[1].number_input("fixed_lag (0=BIC)", min_value=0, max_value=10, step=1, key=fl_k))
                        if fl_v > 0:
                            params["fixed_lag"] = fl_v
                        else:
                            params.pop("fixed_lag", None)
                    elif m_cur in ("PCMCI+", "LPCMCI"):
                        tm_k = _ws_key(active_id, f"casc_st_{sid}_tmax")
                        st.session_state.setdefault(tm_k, int(params.get("tau_max", base_mcfg.get("tau_max", 3))))
                        params["tau_max"] = int(sp_cols[0].number_input("tau_max", min_value=1, max_value=8, step=1, key=tm_k))
                    elif m_cur == "PCMCI":
                        tm_k = _ws_key(active_id, f"casc_st_{sid}_tmax")
                        pa_k = _ws_key(active_id, f"casc_st_{sid}_pca")
                        st.session_state.setdefault(tm_k, int(params.get("tau_max", base_mcfg.get("tau_max", 3))))
                        st.session_state.setdefault(pa_k, float(params.get("pc_alpha") or 0.0))
                        params["tau_max"] = int(sp_cols[0].number_input("tau_max", min_value=1, max_value=8, step=1, key=tm_k))
                        pa_v = float(sp_cols[1].number_input("pc_alpha (0=auto)", min_value=0.0, max_value=0.5, step=0.05, format="%.2f", key=pa_k))
                        params["pc_alpha"] = pa_v if pa_v > 0 else None
                    elif m_cur == "PCMCI-nonlinear":
                        ci_k = _ws_key(active_id, f"casc_st_{sid}_cit")
                        tm_k = _ws_key(active_id, f"casc_st_{sid}_tmax")
                        ms_k = _ws_key(active_id, f"casc_st_{sid}_ms")
                        st.session_state.setdefault(ci_k, str(params.get("cond_ind_test", base_mcfg.get("cond_ind_test", "GPDC"))))
                        st.session_state.setdefault(tm_k, int(params.get("tau_max", base_mcfg.get("tau_max", 2))))
                        st.session_state.setdefault(ms_k, int(params.get("max_samples", base_mcfg.get("max_samples", 500))))
                        params["cond_ind_test"] = str(sp_cols[0].selectbox("CI test", options=["GPDC", "CMIknn"], key=ci_k))
                        params["tau_max"] = int(sp_cols[1].number_input("tau_max", min_value=1, max_value=6, step=1, key=tm_k))
                        params["allow_higher_tau"] = bool(params["tau_max"] > 3)
                        params["max_samples"] = int(sp_cols[2].number_input("max_samples", min_value=100, max_value=1000, step=50, key=ms_k))
                        if params["cond_ind_test"] == "CMIknn":
                            ss_k = _ws_key(active_id, f"casc_st_{sid}_sigs")
                            st.session_state.setdefault(ss_k, int(params.get("sig_samples", base_mcfg.get("sig_samples", 25))))
                            params["sig_samples"] = int(sp_cols[3].number_input("sig_samples", min_value=10, max_value=100, step=5, key=ss_k))
                    elif m_cur in ("PCMCI+ (ParCorr, matched)", "PCMCI+ (CMIknn)"):
                        tm_k = _ws_key(active_id, f"casc_st_{sid}_tmax")
                        ms_k = _ws_key(active_id, f"casc_st_{sid}_ms")
                        st.session_state.setdefault(tm_k, int(params.get("tau_max", base_mcfg.get("tau_max", 1))))
                        st.session_state.setdefault(ms_k, int(params.get("max_samples", base_mcfg.get("max_samples", 400))))
                        params["tau_max"] = int(sp_cols[0].number_input("tau_max", min_value=1, max_value=3, step=1, key=tm_k))
                        params["max_samples"] = int(sp_cols[1].number_input("max_samples", min_value=100, max_value=1000, step=50, key=ms_k))
                    elif m_cur == "SINDy":
                        th_k = _ws_key(active_id, f"casc_st_{sid}_thr")
                        tm_k = _ws_key(active_id, f"casc_st_{sid}_tmax")
                        dg_k = _ws_key(active_id, f"casc_st_{sid}_deg")
                        st.session_state.setdefault(th_k, float(params.get("threshold", base_mcfg.get("threshold", 0.05))))
                        st.session_state.setdefault(tm_k, int(params.get("tau_max", base_mcfg.get("tau_max", 3))))
                        st.session_state.setdefault(dg_k, int(params.get("degree", base_mcfg.get("degree", 1))))
                        params["threshold"] = float(sp_cols[0].number_input("threshold", min_value=0.005, max_value=0.50, step=0.005, format="%.3f", key=th_k))
                        params["tau_max"] = int(sp_cols[1].number_input("tau_max", min_value=1, max_value=8, step=1, key=tm_k))
                        params["degree"] = int(sp_cols[2].selectbox("poly degree", options=[1, 2], key=dg_k))
                    elif m_cur == "VAR-LiNGAM":
                        lg_k = _ws_key(active_id, f"casc_st_{sid}_lags")
                        th_k = _ws_key(active_id, f"casc_st_{sid}_thr")
                        st.session_state.setdefault(lg_k, int(params.get("lags", base_mcfg.get("lags", 2))))
                        st.session_state.setdefault(th_k, float(params.get("threshold", base_mcfg.get("threshold", 0.05))))
                        params["lags"] = int(sp_cols[0].number_input("lags", min_value=1, max_value=5, step=1, key=lg_k))
                        params["threshold"] = float(sp_cols[1].number_input("threshold", min_value=0.005, max_value=0.50, step=0.01, format="%.3f", key=th_k))
                    elif m_cur == "DYNOTEARS":
                        tm_k = _ws_key(active_id, f"casc_st_{sid}_tmax")
                        th_k = _ws_key(active_id, f"casc_st_{sid}_thr")
                        st.session_state.setdefault(tm_k, int(params.get("tau_max", base_mcfg.get("tau_max", 2))))
                        st.session_state.setdefault(th_k, float(params.get("threshold", base_mcfg.get("threshold", 0.10))))
                        params["tau_max"] = int(sp_cols[0].number_input("tau_max", min_value=1, max_value=5, step=1, key=tm_k))
                        params["threshold"] = float(sp_cols[1].number_input("threshold", min_value=0.01, max_value=0.50, step=0.01, format="%.2f", key=th_k))
                    elif m_cur == "DirectLiNGAM":
                        th_k = _ws_key(active_id, f"casc_st_{sid}_thr")
                        st.session_state.setdefault(th_k, float(params.get("threshold", base_mcfg.get("threshold", 0.05))))
                        params["threshold"] = float(sp_cols[0].number_input("threshold", min_value=0.005, max_value=0.50, step=0.01, format="%.3f", key=th_k))
                    elif m_cur == "ICP":
                        tm_k = _ws_key(active_id, f"casc_st_{sid}_tmax")
                        mc_k = _ws_key(active_id, f"casc_st_{sid}_mc")
                        ms_k = _ws_key(active_id, f"casc_st_{sid}_mss")
                        st.session_state.setdefault(tm_k, int(params.get("tau_max", base_mcfg.get("tau_max", 3))))
                        st.session_state.setdefault(mc_k, int(params.get("max_candidates", base_mcfg.get("max_candidates", 6))))
                        st.session_state.setdefault(ms_k, int(params.get("max_subset_size", base_mcfg.get("max_subset_size", 3))))
                        params["tau_max"] = int(sp_cols[0].number_input("tau_max", min_value=1, max_value=6, step=1, key=tm_k))
                        params["max_candidates"] = int(sp_cols[1].number_input("max_candidates", min_value=2, max_value=10, step=1, key=mc_k))
                        params["max_subset_size"] = int(sp_cols[2].number_input("max_subset", min_value=1, max_value=4, step=1, key=ms_k))
                    elif m_cur == "CCM":
                        ms_k = _ws_key(active_id, f"casc_st_{sid}_ms")
                        ns_k = _ws_key(active_id, f"casc_st_{sid}_nsur")
                        cd_k = _ws_key(active_id, f"casc_st_{sid}_cdel")
                        st.session_state.setdefault(ms_k, int(params.get("max_samples", base_mcfg.get("max_samples", 2000))))
                        st.session_state.setdefault(ns_k, int(params.get("n_surrogates", base_mcfg.get("n_surrogates", 50))))
                        st.session_state.setdefault(cd_k, float(params.get("convergence_delta", base_mcfg.get("convergence_delta", 0.05))))
                        params["max_samples"] = int(sp_cols[0].number_input("max_samples", min_value=200, max_value=3000, step=100, key=ms_k))
                        params["n_surrogates"] = int(sp_cols[1].number_input("surrogates", min_value=20, max_value=100, step=10, key=ns_k))
                        params["convergence_delta"] = float(sp_cols[2].number_input("min Δρ", min_value=0.0, max_value=0.3, step=0.01, format="%.2f", key=cd_k))

                    seen_links_so_far += 1

        if mutated_stages:
            st.rerun()

        # Buttons below the stage list: + Add stage & ↺ Reset to defaults
        ba1, ba2, _ = st.columns([1.05, 1.25, 2.7])
        if ba1.button("+ Add stage", width="stretch", key=_ws_key(active_id, "casc_add_stage_btn")):
            default_next_m = "GES" if current_switches.static else ("PCMCI+" if "PCMCI+" in avail_casc_links else avail_casc_links[0])
            stages_dicts.append(make_stage(default_next_m, filter_type="links", role="confirm").to_dict())
            casc_cfg["preset_key"] = None
            st.rerun()
        ba2.button(
            "↺ Reset to defaults",
            width="stretch",
            key=_ws_key(active_id, "casc_reset_btn"),
            help="Restore the default cascade stages and split setting without deleting cached cascade results.",
            on_click=reset_cascade_config_and_state,
            kwargs={"ws": ws, "state": st.session_state},
        )

    # Sync auto name & check validation warnings (run still allowed!)
    stages_obj = stages_from_config(casc_cfg)
    casc_cfg["name"] = (
        CASCADE_PRESETS[casc_cfg["preset_key"]]["label"]
        if casc_cfg.get("preset_key") in CASCADE_PRESETS
        else cascade_flow_label(stages_obj)
    )
    val_warns = validate_cascade(stages_obj)
    for vw in val_warns:
        st.warning(vw)
    if (
        not is_csv_ws
        and any(s.filter_type == "links" and s.method == "ICP" for s in stages_obj)
        and not (current_switches.regime_changes or current_switches.F10_nonstationary or current_switches.interventions_on)
    ):
        st.info(
            "ℹ️ **ICP** requires genuine regime changes (enable *Regime changes* in the sidebar's Advanced panel, "
            "or pick a preset with `F10` / interventions). Without regimes, ICP reports `not run`."
        )

    # --- Run Button (manual only) ---
    if not data_is_fresh:
        _render_empty_simulate_cta(ws, "Simulate data first to run this cascade on the active workspace.", "casc")
    elif not pres_mode:
        has_links_stage = any(s.filter_type == "links" for s in stages_obj)
        has_slow_nl = any(
            s.filter_type == "links"
            and (s.method == "PCMCI+ (CMIknn)" or (s.method == "PCMCI-nonlinear" and s.params.get("cond_ind_test") == "CMIknn"))
            for s in stages_obj
        )
        rb1, rb2 = st.columns([1.3, 2.7], vertical_alignment="center")
        inc_cmp_k = _ws_key(active_id, "casc_inc_cmp")
        st.session_state.setdefault(inc_cmp_k, True)
        inc_cmp_val = bool(
            rb2.checkbox(
                "Also run first & last method alone on full data (for the comparison table)",
                key=inc_cmp_k,
            )
        )
        if has_slow_nl:
            st.caption("⏱ Includes nonlinear **CMIknn** (capped by `max_samples`); standalone comparison can take ~30–60 s.")
        if rb1.button(
            "▶ Run cascade",
            type="primary",
            disabled=not has_links_stage,
            width="stretch",
            key=_ws_key(active_id, "casc_run_btn"),
        ):
            prog_c = st.progress(0.0, text="Starting cascade…")

            def _casc_cb(done_i: int, tot_i: int, msg: str) -> None:
                prog_c.progress(min(1.0, done_i / max(1, tot_i)), text=msg)

            res_c = run_cascade(
                ws.sim_result,
                stages_obj,
                name=str(casc_cfg.get("name", "Cascade")),
                split_data=bool(casc_cfg.get("split_data", True)),
                interv_data=ws.sim_interv_data,
                has_truth=ws.has_truth,
                include_comparison=inc_cmp_val,
                forbidden_targets=get_forbidden_targets(ws.method_overrides),
                progress_cb=_casc_cb,
                stamp=ws.refresh_stamp(),
            )
            prog_c.progress(1.0, text="Done.")
            ws.cascade_results["latest"] = res_c
            ws.last_run_at = time.time()
            st.session_state["_pending_toast"] = f"Cascade done in {fmt_runtime(res_c.total_runtime_sec)}"
            st.rerun()

    # --- Display Cached Cascade Results ---
    casc_res: CascadeResult | None = ws.cascade_results.get("latest")
    if casc_res is None:
        if data_is_fresh:
            st.info("Configure stages above (or load an example) and click **▶ Run cascade**.")
    else:
        st.divider()
        n_links_ran = sum(1 for o in casc_res.stage_outcomes if o.stage.filter_type == "links")
        if casc_res.split_data:
            split_tag = (
                "Split (disjoint rows per links stage)"
                if n_links_ran >= 2
                else "Split on (1 links stage — all kept rows used)"
            )
        else:
            split_tag = "Same data for all stages"
        if casc_res.status != "done":
            st.warning(f"Cascade stopped with status **{casc_res.status}**: {casc_res.notes}")
        else:
            if casc_res.has_truth and casc_res.score is not None:
                sc_c = casc_res.score
                score_bit = (
                    f"F1 strict **{fmt_score(sc_c.f1_strict)}** · F1 lenient **{fmt_score(sc_c.f1_lenient)}** · "
                    f"Recall **{sc_c.found}/{sc_c.n_true_direct}** · Wrong **W={sc_c.wrong}** · SHD **{sc_c.shd}**"
                )
            else:
                n_dr = int(np.sum((casc_res.adj > 0) & (casc_res.undecided == 0)))
                score_bit = f"**{n_dr}** directed arrow(s) drawn (no ground truth)"
            st.success(
                f"**{cascade_flow_label(casc_res.stages)}** · {fmt_runtime(casc_res.total_runtime_sec)} · "
                f"{split_tag} · {score_bit}"
            )

        # Surface any per-stage warnings (time-filter <300 warning is shown right above its plot)
        for out in casc_res.stage_outcomes:
            for w_msg in out.warnings:
                if out.stage.filter_type == "time" and w_msg == TOO_LITTLE_DATA_WARNING and out.time_filter_info:
                    continue
                st.warning(f"Stage {out.stage_idx} ({out.stage.method}): {w_msg}")

        # --- Time-filter plots (if any time stage ran and selected windows) ---
        tf_outcomes = [
            o for o in casc_res.stage_outcomes
            if o.stage.filter_type == "time" and o.time_filter_info and o.time_filter_info.get("status") != "not_applicable"
        ]
        if tf_outcomes and ws.sim_result is not None:
            st.markdown("### Time-filter selected windows")
            for o in tf_outcomes:
                st.caption(
                    f"**Stage {o.stage_idx} — {o.stage.method}:** {o.n_samples_used:,} / {o.n_samples_in:,} samples kept. "
                    f"{o.notes}"
                )
                if o.n_samples_used < int(DEFAULT_PARAMS["cascade_min_samples_warn"]):
                    st.warning(f"⚠️ {TOO_LITTLE_DATA_WARNING} ({o.n_samples_used} samples left)")
                _render_chart(
                    plot_cascade_time_windows(
                        ws.sim_result.data_obs,
                        o.time_filter_info,
                        title=f"Stage {o.stage_idx}: {o.stage.method} — {o.n_samples_used:,} / {o.n_samples_in:,} samples kept",
                    ),
                    width="stretch",
                    key=_ws_key(active_id, f"casc_tf_plot_{o.stage_idx}_{int(casc_res.total_runtime_sec * 1000)}"),
                )

        # --- 1. Funnel Display ---
        st.markdown("### 1. Stage-by-stage funnel")
        if casc_res.has_truth and casc_res.status == "done":
            n_undec_true = 0
            if casc_res.score is not None:
                td_o = casc_res.truth.submatrix_observed(casc_res.truth.direct_adj)
                n_undec_true = int(np.sum((td_o == 1) & (casc_res.undecided > 0)))
            if casc_res.lost_true_by_stage:
                lost_items = "".join(
                    f"<li><strong>{edge_lbl}</strong> — dropped by <span style='color:#991B1B;font-weight:600;'>{dropper}</span></li>"
                    for edge_lbl, dropper in sorted(casc_res.lost_true_by_stage.items())
                )
                extra_u = (
                    f"<div style='margin-top:5px;font-size:0.88rem;'>Additionally, <strong>{n_undec_true}</strong> true direct link(s) "
                    "remain <em>undecided</em> (○, kept as undirected candidates, counted as not drawn in Recall).</div>"
                    if n_undec_true > 0
                    else ""
                )
                st.markdown(
                    '<div style="background:#FEF2F2;border:1.5px solid #DC2626;border-left:5px solid #DC2626;'
                    'border-radius:8px;padding:10px 14px;margin-bottom:0.75rem;color:#7F1D1D;">'
                    f'<strong>True links lost ({len(casc_res.lost_true_by_stage)}):</strong> '
                    "A true link lost in an early stage can never come back."
                    f"<ul style='margin:6px 0 0 18px;padding:0;'>{lost_items}</ul>{extra_u}</div>",
                    unsafe_allow_html=True,
                )
            else:
                undec_note = (
                    f" — <strong>{n_undec_true}</strong> remain <em>undecided</em> (○, kept as undirected candidates, counted as not drawn in Recall)."
                    if n_undec_true > 0
                    else " — every true observed direct arrow survived all stages."
                )
                st.markdown(
                    '<div style="background:#F0FDF4;border:1.5px solid #16A34A;border-left:5px solid #16A34A;'
                    'border-radius:8px;padding:8px 14px;margin-bottom:0.75rem;color:#14532D;">'
                    f"<strong>No true direct links were dropped</strong>{undec_note}"
                    "</div>",
                    unsafe_allow_html=True,
                )

        untested_map = getattr(casc_res, "untested_by_edge", None) or {}
        if untested_map and casc_res.status == "done":
            u_items = "".join(
                f"<li><strong>{e_lbl}</strong> — {'; '.join(tags)}</li>"
                for e_lbl, tags in sorted(untested_map.items())
            )
            st.markdown(
                '<div style="background:#F8FAFC;border:1.5px solid #64748B;border-left:5px solid #475569;'
                'border-radius:8px;padding:8px 14px;margin-bottom:0.75rem;color:#1E293B;font-size:0.9rem;">'
                f'<strong>Passed through untested ({len(untested_map)}):</strong> '
                "A stage only removes links it actually tested and rejected; these could not be tested and passed on unchanged."
                f"<ul style='margin:5px 0 0 18px;padding:0;'>{u_items}</ul></div>",
                unsafe_allow_html=True,
            )

        _render_chart(
            plot_cascade_funnel_chart(casc_res.stage_outcomes, has_truth=casc_res.has_truth, height=280),
            width="stretch",
            key=_ws_key(active_id, f"casc_funnel_{int(casc_res.total_runtime_sec * 1000)}"),
        )

        funnel_rows: List[Dict[str, Any]] = []
        funnel_disp_rows: List[Dict[str, Any]] = []
        for o in casc_res.stage_outcomes:
            a_str = f"{o.stage.alpha:g}" if (o.stage.filter_type == "links" and o.stage.method not in non_alpha_methods) else "—"
            role_a = "time" if o.stage.filter_type == "time" else (f"{o.stage.role} ({a_str})" if a_str != "—" else o.stage.role)
            if o.stage.filter_type == "time":
                spd_short = "time"
                tkru_str = "—"
            elif o.status != "done":
                spd_short = o.status
                tkru_str = "—"
            else:
                if "first links" in o.speed_note:
                    spd_short = "full"
                elif o.speed_gain:
                    spd_short = "native ✓"
                else:
                    spd_short = "no speedup"
                tp_n = int(getattr(o, "tested_pairs", 0))
                kp_n = int(getattr(o, "kept_pairs", o.pairs_out))
                rp_n = int(getattr(o, "rejected_pairs", max(0, o.pairs_in - o.pairs_out)))
                up_n = int(getattr(o, "untested_pairs", 0))
                tkru_str = f"{tp_n} / {kp_n} / {rp_n} / {up_n}"

            row_f: Dict[str, Any] = {
                "Stage": f"S{o.stage_idx}: {o.stage.method}",
                "Filter": o.stage.filter_type,
                "Role": o.stage.role if o.stage.filter_type == "links" else "time",
                "α": a_str,
                "Rows used": f"{o.n_samples_used:,} / {o.n_samples_in:,}",
                "Vars": o.n_vars_passed,
                "Pairs in → out": f"{o.pairs_in} → {o.pairs_out}",
                "Tested pairs": int(getattr(o, "tested_pairs", 0)),
                "Kept pairs": int(getattr(o, "kept_pairs", 0)),
                "Rejected pairs": int(getattr(o, "rejected_pairs", 0)),
                "Untested pairs": int(getattr(o, "untested_pairs", 0)),
                "Tested lags": int(getattr(o, "tested_lags", 0)),
                "Kept lags": int(getattr(o, "kept_lags", 0)),
                "Rejected lags": int(getattr(o, "rejected_lags", 0)),
                "Untested lags": int(getattr(o, "untested_lags", 0)),
                "Status": o.status,
                "Speed note": o.speed_note,
                "Runtime": fmt_runtime(o.runtime_sec),
            }
            row_d: Dict[str, Any] = {
                "Stage": f"S{o.stage_idx}: {o.stage.method}",
                "Role (α)": role_a,
                "Rows": f"{o.n_samples_used:,}",
                "Vars": o.n_vars_passed,
                "Pairs": f"{o.pairs_in} → {o.pairs_out}",
                "T / K / R / U": tkru_str,
            }
            if casc_res.has_truth:
                row_f["True kept"] = len(o.true_links_kept)
                row_f["True lost here"] = ", ".join(o.true_links_lost) if o.true_links_lost else "0"
                row_d["True kept"] = len(o.true_links_kept)
                row_d["True lost"] = ", ".join(o.true_links_lost) if o.true_links_lost else "0"
            row_d["Speed"] = spd_short if o.status == "done" else o.status
            row_d["Time"] = fmt_runtime(o.runtime_sec)
            funnel_rows.append(row_f)
            funnel_disp_rows.append(row_d)
        funnel_df = pd.DataFrame(funnel_rows)
        st.dataframe(
            pd.DataFrame(funnel_disp_rows),
            width="stretch",
            hide_index=True,
            column_config={
                "T / K / R / U": st.column_config.Column(
                    help="Directed pairs at this stage: Tested / Kept / Rejected / Untested (pass-through). Stage 1 untested pairs (e.g. skipped sources) are not emitted."
                ),
            },
        )

        # --- 2. Small-Multiple Adjacency Matrices per Stage ---
        st.markdown("### 2. Graph after each stage")
        _render_color_legend()
        if casc_res.has_truth:
            st.caption(
                "Bold red box (`✕ Sk`) = true direct link rejected at stage *k* (dotted red = rejected earlier; can never return). "
                "Dashed slate box (`U`) = link passed through untested (`untested by Sk`). Rows = cause, columns = effect."
            )
        link_outcomes = [o for o in casc_res.stage_outcomes if o.stage.filter_type == "links"]
        cards_to_draw: List[tuple[str, Any]] = []
        if casc_res.has_truth:
            cards_to_draw.append(("truth", None))
        for o in link_outcomes:
            cards_to_draw.append(("stage", o))

        for chunk_i in range(0, len(cards_to_draw), 3):
            chunk = cards_to_draw[chunk_i : chunk_i + 3]
            cols_m = st.columns(3 if len(cards_to_draw) >= 3 else len(chunk))
            for ci, (kind_c, obj_c) in enumerate(chunk):
                with cols_m[ci]:
                    if kind_c == "truth":
                        t_st = build_full_status_matrix(casc_res.truth, is_truth_matrix=True)
                        t_cap = f"{len(casc_res.truth.direct_edges)} direct edges"
                        _render_enlargeable_matrix(
                            plot_adjacency_matrix(casc_res.truth, t_st, current_switches, "Truth", t_cap, height=340),
                            lambda _tg=casc_res.truth, _ts=t_st, _sw=current_switches, _tc=t_cap: plot_adjacency_matrix(
                                _tg, _ts, _sw, "Truth", _tc, height=620, focus=True
                            ),
                            key=_ws_key(active_id, f"casc_mat_truth_{chunk_i}_{ci}"),
                            focus_caption="Truth Graph",
                        )
                    else:
                        o_m = obj_c
                        if o_m.status != "done":
                            _render_chart(
                                plot_not_run_placeholder(
                                    f"S{o_m.stage_idx}: {o_m.stage.method}",
                                    o_m.notes or o_m.status,
                                    height=340,
                                ),
                                width="stretch",
                                key=_ws_key(active_id, f"casc_mat_s{o_m.stage_idx}_na"),
                            )
                        else:
                            _render_enlargeable_matrix(
                                plot_cascade_stage_matrix(
                                    o_m, casc_res.truth, current_switches, casc_res.lost_true_by_stage,
                                    has_truth=casc_res.has_truth, height=340,
                                ),
                                lambda _om=o_m, _tg=casc_res.truth, _sw=current_switches, _lt=casc_res.lost_true_by_stage, _ht=casc_res.has_truth: plot_cascade_stage_matrix(
                                    _om, _tg, _sw, _lt, has_truth=_ht, height=620, focus=True
                                ),
                                key=_ws_key(active_id, f"casc_mat_s{o_m.stage_idx}_{int(casc_res.total_runtime_sec * 1000)}"),
                                focus_caption=f"Stage {o_m.stage_idx}: {o_m.stage.method}",
                            )

        # --- 3. Comparison Table (Cascade vs Last alone vs First alone vs Baselines) ---
        st.markdown("### 3. Does the cascade beat the last method alone?")
        if casc_res.comparison_df is None or casc_res.comparison_df.empty:
            if not pres_mode and data_is_fresh:
                if st.button(
                    "▶ Compute comparison (first & last method alone + baselines)",
                    key=_ws_key(active_id, "casc_cmp_btn"),
                ):
                    with st.spinner("Running first & last method alone on full data…"):
                        cdf, fres, lres = build_cascade_comparison(
                            ws.sim_result,
                            casc_res.stages,
                            casc_res.method_result,
                            casc_res.score,
                            casc_res.total_runtime_sec,
                            has_truth=casc_res.has_truth,
                            interv_data=ws.sim_interv_data,
                            stage_outcomes=casc_res.stage_outcomes,
                            split_data=casc_res.split_data,
                        )
                        casc_res.comparison_df = cdf
                        casc_res.first_alone_result = fres
                        casc_res.last_alone_result = lres
                    st.rerun()
        else:
            c_disp = casc_res.comparison_df.copy()
            for col in ("F1 strict", "F1 lenient"):
                c_disp[col] = [fmt_score(v) if pd.notna(v) else "—" for v in c_disp[col]]
            c_disp["SHD"] = [
                f"{int(round(v))}" if pd.notna(v) else "—" for v in c_disp["SHD"]
            ]
            c_disp["Runtime"] = [fmt_runtime(v) for v in c_disp["Runtime (s)"]]
            c_disp = c_disp.drop(columns=["Runtime (s)"])
            st.dataframe(
                c_disp,
                width="stretch",
                hide_index=True,
                column_config={
                    "F1 strict": st.column_config.Column(help=term_help("F1 strict")),
                    "F1 lenient": st.column_config.Column(help=term_help("F1 lenient")),
                    "SHD": st.column_config.Column(help=term_help("SHD")),
                    "Summary": st.column_config.Column(help="F1 strict / F1 lenient / recall / wrong arrows"),
                },
            )
            raw_cdf = casc_res.comparison_df
            last_rows = raw_cdf[raw_cdf["Model"].str.startswith("Last method alone:")]
            if len(raw_cdf) >= 1 and not last_rows.empty:
                c_f1 = raw_cdf["F1 strict"].iloc[0]
                l_f1 = last_rows["F1 strict"].iloc[0]
                c_rt = float(raw_cdf["Runtime (s)"].iloc[0])
                l_rt = float(last_rows["Runtime (s)"].iloc[0])
                bits: List[str] = []
                if pd.notna(c_f1) and pd.notna(l_f1):
                    df1 = float(c_f1) - float(l_f1)
                    if df1 > 0.02:
                        bits.append(f"**+{df1:.2f} higher** F1 strict than the last method alone")
                    elif df1 < -0.02:
                        bits.append(f"**{df1:.2f} lower** F1 strict than the last method alone")
                    else:
                        bits.append(f"**similar** F1 strict ({df1:+.2f}) to the last method alone")
                if c_rt > 0 and l_rt > 0:
                    ratio = l_rt / c_rt
                    if ratio >= 1.15:
                        bits.append(f"**{ratio:.1f}× faster** ({fmt_runtime(c_rt)} vs {fmt_runtime(l_rt)})")
                    elif ratio <= 0.85:
                        bits.append(f"**{1.0 / ratio:.1f}× slower** ({fmt_runtime(c_rt)} vs {fmt_runtime(l_rt)})")
                    else:
                        bits.append(f"similar runtime ({fmt_runtime(c_rt)} vs {fmt_runtime(l_rt)})")
                if bits:
                    st.caption("Takeaway (single run): " + " · ".join(bits) + ".")

        if not pres_mode:
            stamp_line_c = format_stamp_one_line(casc_res.stamp or ws.stamp)
            dl_c1, dl_c2 = st.columns(2)
            dl_c1.download_button(
                "⬇ Download funnel table (CSV, stamped)",
                data=dataframe_to_stamped_csv(funnel_df, stamp_line_c),
                file_name=f"cascade_funnel_step{ws.switches.step_id}.csv",
                mime="text/csv",
                width="stretch",
                key=_ws_key(active_id, "casc_dl_funnel"),
            )
            if casc_res.comparison_df is not None and not casc_res.comparison_df.empty:
                dl_c2.download_button(
                    "⬇ Download comparison table (CSV, stamped)",
                    data=dataframe_to_stamped_csv(casc_res.comparison_df, stamp_line_c),
                    file_name=f"cascade_comparison_step{ws.switches.step_id}.csv",
                    mime="text/csv",
                    width="stretch",
                    key=_ws_key(active_id, "casc_dl_cmp"),
                )


elif active_tab == "Root cause":
    st.subheader("Step 7 — Root-Cause Analysis (Fingerprints vs Kalman-T vs Structural-Residual Graph RCA)")
    if is_csv_ws:
        st.info(
            "**Toy-only feature:** Step 7 injects synthetic physical faults (roller wear, slip, sensor bias, hidden burst) "
            "into the simulated closed-loop web-tension plant. Switch to a toy workspace to run it live, or inspect saved 20-seed reference results below."
        )
    st.markdown(
        """
        | Injected Fault | Exact Physical Root | Earliest Observable Child(ren) | Observable when `h` is hidden? |
        |---|---|---|---|
        | `roller_wear` (`b_vref_v` drops) | `v` | `{v}` | Yes |
        | `downstream_slip` (`b_uw` drops) | `w` | `{w}` | Yes |
        | `sensor_bias` (`y += +bias`) | `y` | `{y}` | Yes |
        | `disturbance_burst` (`h` jumps) | `h` (hidden) | `{v, w}` | **No** (max strict exact-root ceiling = **75 %**) |
        """
    )

    rc_b1, rc_b2 = st.columns(2)
    if rc_b1.button(
        "▶ Run Step 7 root-cause study (this workspace seed)",
        disabled=is_csv_ws,
        width="stretch",
        key=_ws_key(active_id, "rc_run_btn"),
    ):
        with st.spinner("Simulating 4 faults × 3 sizes × 30 runs + 50 no-fault runs and scoring..."):
            sw4_s = get_preset_switches("4", seed=current_switches.seed)
            sim4_s = simulate(sw4_s)
            learned = {}
            for m_g in ("Granger", "VAR-LiNGAM", "PCMCI+"):
                rg = run_method(m_g, sim4_s)
                if rg.status == "done":
                    learned[m_g] = (rg.adj, rg.variables)
            ws.rc_live_result = run_root_cause_study(
                get_preset_switches("7", seed=current_switches.seed),
                learned_graphs=learned,
            )
    if rc_b2.button("Load saved 20-seed Step 7 results", width="stretch"):
        st.session_state["show_saved_rc"] = True

    rc_live = ws.rc_live_result
    if rc_live is not None:
        st.markdown(f"#### Single-seed Step 7 results ({ws.name}, seed {current_switches.seed})")
        fp_rows = []
        for k, lbl in [
            ("fingerprint_no_T", "Observed without T (v_ref,v,u,w,y)"),
            ("fingerprint_kalman_T", "Kalman-augmented (+ T_kalman, y - T_kalman)"),
            ("fingerprint_full_obs", "Full observed fair (+ true T, y - T)"),
        ]:
            d = rc_live[k]
            fp_rows.append(
                {
                    "Feature set": lbl,
                    "Overall Top-1": fmt_score(d["overall_top1"]),
                    "Overall Top-3": fmt_score(d["overall_top3"]),
                    "Small Top-1": fmt_score(d["per_size"]["small"]["top1_acc"]),
                    "Medium Top-1": fmt_score(d["per_size"]["medium"]["top1_acc"]),
                    "Large Top-1": fmt_score(d["per_size"]["large"]["top1_acc"]),
                    "False-alarm rate": fmt_score(d["false_alarm_rate"]),
                    "Sensor-bias recall": fmt_pct(d["sensor_bias_recall"]),
                }
            )
        st.dataframe(pd.DataFrame(fp_rows), width="stretch", hide_index=True)

        cc1, cc2 = st.columns(2)
        with cc1:
            _render_chart(
                plot_confusion_matrix(rc_live["fingerprint_no_T"]["confusion_all"], FAULT_TYPES, "Confusion: Without T"),
                width="stretch",
            )
        with cc2:
            _render_chart(
                plot_confusion_matrix(rc_live["fingerprint_kalman_T"]["confusion_all"], FAULT_TYPES, "Confusion: With Kalman T & y − T̂"),
                width="stretch",
            )

        st.markdown(
            f"#### Graph-based structural-residual parent ranking (single seed · includes {term_badge_html('MAP@3')})",
            unsafe_allow_html=True,
        )
        gr_rows = []
        for gname, d in rc_live["graph_ranking"].items():
            gr_rows.append(
                {
                    "Graph": gname,
                    "Earliest-child Top-1 (max 1.00)": fmt_score(d["overall_top1"]),
                    "Earliest-child Top-3": fmt_score(d["overall_top3"]),
                    "MAP@3": fmt_score(d.get("overall_map3")),
                    "Strict exact-root Top-1 (max 0.75)": fmt_score(d["strict_exact_top1"]),
                    "Observable-3 faults Top-1": fmt_score(d["obs3_top1"]),
                    "False-alarm rate": fmt_score(d["false_alarm_rate"]),
                }
            )
        st.dataframe(
            pd.DataFrame(gr_rows),
            width="stretch",
            hide_index=True,
            column_config={"MAP@3": st.column_config.Column(help=term_help("MAP@3"))},
        )

    if st.session_state["show_saved_rc"]:
        meta_path = RESULTS_DIR / "metadata.json"
        if not meta_path.exists():
            st.warning("Saved results not found. Run `python run_all.py` first.")
        else:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta20 = json.load(f)
            s7 = meta20["step7"]
            st.success(f"**Saved 20-seed Step 7 results** (generated {meta20['generated_at']})")
            fp20_rows = []
            for k, lbl in [
                ("fingerprint_no_T", "Observed without T (v_ref,v,u,w,y)"),
                ("fingerprint_kalman_T", "Kalman-augmented (+ T_kalman, y - T_kalman)"),
                ("fingerprint_full_obs", "Full observed fair (+ true T, y - T)"),
            ]:
                d = s7["fingerprints"][k]
                fp20_rows.append(
                    {
                        "Feature set": lbl,
                        "Overall Top-1": f"{fmt_score(d['top1'][0])} [{fmt_score(d['top1'][1])}, {fmt_score(d['top1'][2])}]",
                        "Overall Top-3": fmt_score(d["top3"][0]),
                        "Small / Med / Large Top-1": f"{fmt_score(d['small_top1'][0])} / {fmt_score(d['medium_top1'][0])} / {fmt_score(d['large_top1'][0])}",
                        "FAR": fmt_score(d["far"][0]),
                        "Sensor-bias recall": fmt_pct(d["sensor_bias_rec"][0]),
                    }
                )
            st.dataframe(pd.DataFrame(fp20_rows), width="stretch", hide_index=True)

            gr20_rows = []
            for gname, d in s7["graph_ranking"].items():
                gr20_rows.append(
                    {
                        "Graph": gname,
                        "Earliest-child Top-1 (max 1.00)": f"{fmt_score(d['top1'][0])} [{fmt_score(d['top1'][1])}, {fmt_score(d['top1'][2])}]",
                        "Earliest-child Top-3": fmt_score(d["top3"][0]),
                        "Strict exact-root Top-1 (max 0.75)": fmt_score(d["strict_exact_top1"][0]),
                        "Observable-3 faults Top-1": fmt_score(d["obs3_top1"][0]),
                        "FAR": fmt_score(d["far"][0]),
                    }
                )
            st.dataframe(pd.DataFrame(gr20_rows), width="stretch", hide_index=True)


# ===========================================================================
# GROUP 3 — COMPARE & CHECK
# ===========================================================================
elif active_tab == "Compare":
    st.subheader("Compare Workspaces Side by Side")

    all_ids = list(workspaces.keys())
    if len(all_ids) < 2:
        st.info(
            "Open at least **2 workspaces** to compare them side by side. "
            "Use **➕** or **⋯ → Duplicate** in the workspace tab bar at the top."
        )
    else:
        with_results = [
            wid for wid in all_ids
            if len(workspaces[wid].done_methods()) > 0
            or workspaces[wid].get_comparable_result("Ensemble") is not None
            or workspaces[wid].get_comparable_result("Cascade") is not None
        ]
        default_sel = with_results if len(with_results) >= 2 else all_ids
        if "cmp_ws_multiselect" not in st.session_state:
            st.session_state["cmp_ws_multiselect"] = list(default_sel)
        else:
            cleaned = [wid for wid in st.session_state["cmp_ws_multiselect"] if wid in workspaces]
            if len(cleaned) < 2 and len(default_sel) >= 2:
                cleaned = list(default_sel)
            st.session_state["cmp_ws_multiselect"] = cleaned

        sel_ids = st.multiselect(
            "Workspaces to compare (choose 2 or more)",
            options=all_ids,
            format_func=lambda wid: f"{workspaces[wid].name} [{workspaces[wid].status_label()}]",
            key="cmp_ws_multiselect",
        )
        sel_ws: List[Workspace] = [workspaces[wid] for wid in sel_ids if wid in workspaces]

        if len(sel_ws) < 2:
            st.warning("Select at least **2 workspaces** above.")
        else:
            # Compact 'ⓘ Run details' popover for compared workspaces (Part B & 2.6; hidden in Presentation mode)
            compare_stamp_line = format_compare_stamp_one_line([w.stamp for w in sel_ws])
            if not pres_mode:
                with st.popover(
                    "ⓘ Run details (compared workspaces)",
                    type="tertiary",
                    width="content",
                    help="Reproducibility stamps for all compared workspaces.",
                ):
                    st.code(compare_stamp_line, language=None)
                    for w in sel_ws:
                        st.caption(f"**{w.name}** — `{format_stamp_one_line(w.stamp)}`")

            # --- 1. Settings difference table ---
            st.markdown("### 1. Settings differences")
            show_all_settings = st.checkbox("Show all settings", value=False, key="cmp_show_all_settings")
            diff_df, diff_labels = build_settings_diff_table(sel_ws, show_all=show_all_settings)
            if diff_df.empty:
                st.info("All selected workspaces currently have identical settings.")
            else:
                diff_set = set(diff_labels)

                def _highlight_diff_row(row: pd.Series) -> List[str]:
                    if row["Setting"] in diff_set:
                        return ["background-color: #FFF9DB; font-weight: 600;" for _ in row]
                    return ["" for _ in row]

                st.dataframe(
                    diff_df.style.apply(_highlight_diff_row, axis=1),
                    width="stretch",
                    hide_index=True,
                )

            # --- 2. Graphs side by side ---
            st.divider()
            st.markdown("### 2. Graphs side by side")
            avail_methods = methods_run_in_any(sel_ws)
            chosen_method: str | None = None
            diff_info: Dict[str, Any] | None = None

            if not avail_methods:
                st.info("No methods have been run in the selected workspaces yet. Run at least one method in a workspace first.")
            else:
                if st.session_state.get("cmp_method_sel") not in avail_methods:
                    st.session_state["cmp_method_sel"] = avail_methods[0]
                g_c1, g_c2 = st.columns([1.6, 1.0])
                chosen_method = g_c1.selectbox(
                    "Method to compare",
                    options=avail_methods,
                    format_func=method_label,
                    key="cmp_method_sel",
                )
                cmp_view = g_c2.radio(
                    "Graph view",
                    options=["Adjacency matrices", "Network view"],
                    horizontal=True,
                    key="cmp_graph_view",
                )
                _render_color_legend()

                # Wrap into rows of 3 workspaces (Truth row above Method row)
                for chunk_start in range(0, len(sel_ws), 3):
                    chunk = sel_ws[chunk_start : chunk_start + 3]
                    n_c = len(chunk)

                    # Truth row
                    t_cols = st.columns(n_c)
                    for idx, w in enumerate(chunk):
                        tg = w.current_truth()
                        with t_cols[idx]:
                            if getattr(w, "has_truth", True):
                                t_st = build_full_status_matrix(tg, is_truth_matrix=True)
                                t_title = f"{w.name} — Truth"
                                t_cap = (
                                    f"CSV truth · {len(tg.direct_edges)} edges"
                                    if w.kind == "csv"
                                    else f"Step {w.switches.step_id} · {len(tg.direct_edges)} direct edges"
                                )
                                fig_t = (
                                    plot_adjacency_matrix(tg, t_st, w.switches, t_title, t_cap, height=340)
                                    if cmp_view == "Adjacency matrices"
                                    else plot_network_view(tg, t_st, w.switches, t_title, t_cap, height=340)
                                )
                                _render_enlargeable_matrix(
                                    fig_t,
                                    lambda _tg=tg, _st=t_st, _sw=w.switches, _tt=t_title, _tc=t_cap, _cv=cmp_view: (
                                        plot_adjacency_matrix(_tg, _st, _sw, _tt, _tc, height=620, focus=True)
                                        if _cv == "Adjacency matrices"
                                        else plot_network_view(_tg, _st, _sw, _tt, _tc, height=620, focus=True)
                                    ),
                                    key=f"cmp_t_{w.ws_id}_{chosen_method}_{cmp_view}",
                                    focus_caption=t_title,
                                )
                            else:
                                fig_t = plot_not_run_placeholder(f"{w.name} — Truth", "No ground truth (real CSV)", height=340)
                                _render_chart(fig_t, width="stretch", key=f"cmp_t_{w.ws_id}_{chosen_method}_{cmp_view}")

                    # Method row
                    m_cols = st.columns(n_c)
                    for idx, w in enumerate(chunk):
                        m_res = w.get_comparable_result(chosen_method)
                        with m_cols[idx]:
                            if m_res is not None and m_res.status == "done":
                                tg_m = w.sim_result.truth if w.sim_result is not None else w.current_truth()
                                m_title = f"{w.name} — {method_label(chosen_method)}"
                                if getattr(w, "has_truth", True):
                                    sc = score_graph(m_res.adj, tg_m, m_res.undecided)
                                    m_st = build_full_status_matrix(tg_m, m_res.adj, m_res.undecided)
                                    m_cap = f"F1={fmt_score(sc.f1_strict)} · found {sc.found} · wrong {sc.wrong} · chain {sc.chain} · missed {sc.missed}"
                                else:
                                    m_st = build_drawn_only_status_matrix(tg_m.variables, m_res.adj, m_res.undecided)
                                    n_dr = int(np.sum((m_res.adj > 0) & (m_res.undecided == 0)))
                                    m_cap = f"{n_dr} drawn arrows (no ground truth)"
                                m_lag_t = format_method_lag_tag(chosen_method, w.method_overrides)
                                if m_lag_t:
                                    m_cap = f"{m_lag_t} · {m_cap}"
                                w_forb = [] if str(chosen_method).startswith("Baseline:") else get_forbidden_targets(w.method_overrides)
                                fig_m = (
                                    plot_adjacency_matrix(
                                        tg_m, m_st, w.switches, m_title, m_cap,
                                        method_lag_info=m_res.lag_info, height=360,
                                        forbidden_targets=w_forb,
                                    )
                                    if cmp_view == "Adjacency matrices"
                                    else plot_network_view(tg_m, m_st, w.switches, m_title, m_cap, height=360)
                                )
                                _render_enlargeable_matrix(
                                    fig_m,
                                    lambda _tg=tg_m, _st=m_st, _sw=w.switches, _mt=m_title, _mc=m_cap, _lg=m_res.lag_info, _cv=cmp_view, _wf=w_forb: (
                                        plot_adjacency_matrix(_tg, _st, _sw, _mt, _mc, method_lag_info=_lg, height=620, focus=True, forbidden_targets=_wf)
                                        if _cv == "Adjacency matrices"
                                        else plot_network_view(_tg, _st, _sw, _mt, _mc, height=620, focus=True)
                                    ),
                                    key=f"cmp_m_{w.ws_id}_{chosen_method}_{cmp_view}",
                                    focus_caption=m_title,
                                )
                            else:
                                _render_chart(
                                    plot_not_run_placeholder(w.name, method_label(chosen_method), height=360),
                                    width="stretch",
                                    key=f"cmp_nr_{w.ws_id}_{chosen_method}",
                                )

                # --- 3. Difference matrix (exact 2 workspaces only) ---
                if len(sel_ws) == 2 and chosen_method is not None:
                    st.markdown("### 3. Difference matrix (A vs B)")
                    diff_info = compute_two_workspace_diff(sel_ws[0], sel_ws[1], chosen_method)
                    if diff_info.get("ready"):
                        _render_diff_legend(sel_ws[0].name, sel_ws[1].name)
                        d_left, d_right = st.columns([1.15, 1.0])
                        with d_left:
                            _render_enlargeable_matrix(
                                plot_workspace_diff_matrix(diff_info, height=390),
                                lambda _di=diff_info: plot_workspace_diff_matrix(_di, height=620, focus=True),
                                key=f"cmp_diff_{sel_ws[0].ws_id}_{sel_ws[1].ws_id}_{chosen_method}",
                                focus_caption=f"Difference: {sel_ws[0].name} vs {sel_ws[1].name}",
                            )
                        with d_right:
                            cnt = diff_info["counts"]
                            st.markdown(
                                f"**A:** {sel_ws[0].name}  \n"
                                f"**B:** {sel_ws[1].name}  \n"
                                f"**Method:** {method_label(chosen_method)}\n\n"
                                f"- **Same in both (`=`):** {cnt['same_both']} arrows\n"
                                f"- **Only in A (`A`):** {cnt['only_a']} arrows\n"
                                f"- **Only in B (`B`):** {cnt['only_b']} arrows"
                            )
                    else:
                        st.info(diff_info.get("reason", "Run the selected method in both workspaces to view the difference matrix."))

            # --- 4. Scores side by side (with reference-workspace deltas — Part 2.4) ---
            st.divider()
            st.markdown("### 4. Scores side by side")
            long_scores, wide_scores = build_compare_scores(sel_ws, include_baselines=True)
            if long_scores.empty:
                st.info("Simulate and run at least one method in the selected workspaces to compare scores.")
            else:
                ws_names_cmp = [w.name for w in sel_ws]
                ref_opts = ws_names_cmp + ["None (raw values only)"]
                if st.session_state.get("cmp_ref_ws") not in ref_opts:
                    st.session_state["cmp_ref_ws"] = ws_names_cmp[0]

                sc_c1, sc_c2 = st.columns([1.35, 1.15])
                metric_choice = sc_c1.radio(
                    "Metric",
                    options=["f1_strict", "f1_lenient", "shd"],
                    format_func=lambda m: {"f1_strict": "F1 strict", "f1_lenient": "F1 lenient", "shd": "SHD (lower is better)"}[m],
                    horizontal=True,
                    key="cmp_score_metric",
                    help=f"F1 strict: {term_help('F1 strict')} | F1 lenient: {term_help('F1 lenient')} | SHD: {term_help('SHD')}",
                )
                ref_choice = sc_c2.selectbox(
                    "Reference workspace (for deltas)",
                    options=ref_opts,
                    key="cmp_ref_ws",
                    help="Other workspaces show value and change vs this reference: green = better, orange = worse, grey = within ±0.02.",
                )
                ref_ws_arg = None if ref_choice == "None (raw values only)" else ref_choice

                _render_chart(
                    plot_compare_scores_bar(long_scores, metric=metric_choice, ref_workspace=ref_ws_arg),
                    width="stretch",
                )

                delta_df, delta_tones = build_compare_delta_table(
                    long_scores, ws_names_cmp, ref_ws_arg, metric=metric_choice
                )
                tone_css = {
                    "better": "background-color: #E8F5E9; color: #166534; font-weight: 700;",
                    "worse": "background-color: #FFF4E5; color: #B45309; font-weight: 700;",
                    "neutral": "background-color: #F8FAFC; color: #475569;",
                    "ref": "background-color: #EFF6FF; color: #0E2A52; font-weight: 700;",
                    "empty": "color: #94A3B8;",
                }

                def _style_delta_table(df_in: pd.DataFrame) -> pd.DataFrame:
                    styles = pd.DataFrame("", index=df_in.index, columns=df_in.columns)
                    for r_i in range(len(df_in)):
                        for w_nm in ws_names_cmp:
                            if w_nm in df_in.columns:
                                styles.at[df_in.index[r_i], w_nm] = tone_css.get(delta_tones.get((r_i, w_nm), ""), "")
                    return styles

                st.caption(
                    f"Delta table (**{metric_choice.replace('_', ' ').upper()}**"
                    + (f" vs **{ref_ws_arg}**" if ref_ws_arg else "")
                    + "): green = better · orange = worse · grey = within ±0.02. Trivial baselines included."
                )
                st.dataframe(
                    delta_df.style.apply(_style_delta_table, axis=None),
                    width="stretch",
                    hide_index=True,
                )
                with st.expander("Full counts breakdown (F1 strict / lenient / F / W / C / M)", expanded=False):
                    st.dataframe(wide_scores, width="stretch", hide_index=True)

            # --- 5. Data side by side (optional toggle) ---
            st.divider()
            show_data_cmp = st.checkbox("Show data side by side (stacked signal comparison)", value=False, key="cmp_show_data")
            if show_data_cmp:
                sim_ws = [w for w in sel_ws if w.data_is_fresh() and w.sim_result is not None]
                if not sim_ws:
                    st.info("No simulated data in the selected workspaces yet.")
                else:
                    seen_cols = [
                        v
                        for v in ALL_VARS
                        if any(v in w.sim_result.data_full.columns for w in sim_ws)
                    ]
                    extra_cols = sorted(
                        {
                            c
                            for w in sim_ws
                            for c in w.sim_result.data_full.columns
                            if c not in seen_cols
                        }
                    )
                    all_avail = seen_cols + extra_cols
                    dc1, dc2 = st.columns([1.0, 2.0])
                    cmp_var = dc1.selectbox(
                        "Variable to plot",
                        options=all_avail,
                        index=all_avail.index("T") if "T" in all_avail else 0,
                        key="cmp_data_var",
                    )
                    cmp_n = dc2.slider("Samples to display", 100, 2000, 600, step=100, key="cmp_data_n")
                    _render_chart(plot_compare_variable_timeseries(sim_ws, cmp_var, max_points=cmp_n), width="stretch")

            # --- 6. Export comparison (CSV + PNG with reproducibility stamp) ---
            st.divider()
            st.markdown("### Export comparison (for slides & RR3)")
            ex1, ex2 = st.columns(2)
            with ex1:
                if not long_scores.empty:
                    csv_bytes = dataframe_to_stamped_csv(long_scores, compare_stamp_line)
                    st.download_button(
                        "⬇ Download score table (CSV, stamped)",
                        data=csv_bytes,
                        file_name="workspace_comparison_scores.csv",
                        mime="text/csv",
                        width="stretch",
                    )
                else:
                    st.caption("Run at least one method to export scores CSV.")
            with ex2:
                if chosen_method is not None:
                    png_bytes = export_compare_matrices_png_bytes(
                        sel_ws,
                        chosen_method,
                        method_label(chosen_method),
                        stamp_line=compare_stamp_line,
                        diff_info=diff_info,
                    )
                    st.download_button(
                        "⬇ Download side-by-side matrices (PNG, stamped)",
                        data=png_bytes,
                        file_name=f"workspace_comparison_{chosen_method.lower().replace(' ', '_')}.png",
                        mime="image/png",
                        width="stretch",
                    )
                else:
                    st.caption("Select a run method above to export the side-by-side PNG.")


elif active_tab == "Sweep":
    st.subheader(f"Parameter Sweep — {ws.name}")
    st.caption(
        "Vary one setting across a range, rerun chosen methods over multiple seeds, and pinpoint where each method breaks. "
        "Nothing runs until you press Run sweep; results are cached in this workspace."
    )

    casc_cfg_sw = _ensure_cascade_cfg(ws)
    casc_flow_sw = cascade_flow_label(stages_from_config(casc_cfg_sw))
    sw_custom_runners = {"Cascade": make_cascade_runner(casc_cfg_sw, has_truth=ws.has_truth)}
    sw_group_map = {"Cascade": cascade_evidence_group(casc_cfg_sw)}

    non_base_methods = [m for m in ALL_DISCOVERY_METHODS if not m.startswith("Baseline:")]
    if is_csv_ws:
        non_base_methods = [m for m in non_base_methods if not method_disabled_reason(ws, m)]
    if current_switches.static:
        avail_sweep_methods = [m for m in non_base_methods if METHOD_DATA_TYPE.get(m) == "i.i.d."]
        default_sweep_methods = [m for m in ("PC", "DirectLiNGAM") if m in avail_sweep_methods]
    else:
        avail_sweep_methods = list(non_base_methods)
        default_sweep_methods = [m for m in ("Granger", "PCMCI+") if m in avail_sweep_methods]
    if _cascade_is_compatible(ws, casc_cfg_sw) and "Cascade" not in avail_sweep_methods:
        avail_sweep_methods.append("Cascade")

    # Sweep configuration panel
    with st.container(border=True):
        if is_csv_ws:
            param_keys = ["alpha", "max_lag"]
            st.caption("CSV workspace: only method parameters (`alpha`, `max_lag`) can be swept on fixed real data.")
        else:
            param_keys = list(SWEEP_PARAMS.keys())
        p_key = _ws_key(active_id, "sweep_param")
        if st.session_state.get(p_key) not in param_keys:
            st.session_state[p_key] = "max_lag" if (not current_switches.static and "max_lag" in param_keys) else param_keys[0]
        chosen_param = st.selectbox(
            "Setting to vary",
            options=param_keys,
            format_func=lambda k: SWEEP_PARAMS[k]["label"],
            key=p_key,
            help=f"Choose one setting to vary. For max lag (tau_max): {term_help('tau_max')}",
        )
        spec = SWEEP_PARAMS[chosen_param]
        if chosen_param == "max_lag":
            st.markdown(
                f"<span style='color:#5B6B82;font-size:0.88rem;'>{spec['help']} &nbsp;({term_badge_html('tau_max')})</span>",
                unsafe_allow_html=True,
            )
        else:
            st.caption(spec["help"])

        # Reset range widgets cleanly when parameter changes
        prev_p_key = _ws_key(active_id, "sweep_prev_param")
        start_k = _ws_key(active_id, "sweep_start")
        stop_k = _ws_key(active_id, "sweep_stop")
        pts_k = _ws_key(active_id, "sweep_pts")
        sp_k = _ws_key(active_id, "sweep_spacing")
        if st.session_state.get(prev_p_key) != chosen_param:
            st.session_state[prev_p_key] = chosen_param
            st.session_state[start_k] = spec["default_start"]
            st.session_state[stop_k] = spec["default_stop"]
            st.session_state[pts_k] = spec["default_points"]
            st.session_state[sp_k] = spec["default_spacing"]

        sc1, sc2, sc3, sc4, sc5 = st.columns([1.0, 1.0, 0.85, 0.95, 0.95])
        if spec["dtype"] == "int":
            sw_start = sc1.number_input(
                "Start",
                min_value=int(spec["min_val"]),
                max_value=int(spec["max_val"]),
                step=1,
                key=start_k,
            )
            sw_stop = sc2.number_input(
                "Stop",
                min_value=int(spec["min_val"]),
                max_value=int(spec["max_val"]),
                step=1,
                key=stop_k,
            )
        else:
            step_f = 0.005 if chosen_param == "alpha" else 0.05
            fmt_f = "%.4f" if chosen_param == "alpha" else "%.3f"
            sw_start = sc1.number_input(
                "Start",
                min_value=float(spec["min_val"]),
                max_value=float(spec["max_val"]),
                step=step_f,
                format=fmt_f,
                key=start_k,
            )
            sw_stop = sc2.number_input(
                "Stop",
                min_value=float(spec["min_val"]),
                max_value=float(spec["max_val"]),
                step=step_f,
                format=fmt_f,
                key=stop_k,
            )
        sw_pts = sc3.number_input("Points", min_value=2, max_value=15, step=1, key=pts_k)
        sw_spacing = sc4.selectbox("Spacing", options=["linear", "log"], key=sp_k)
        seeds_k = _ws_key(active_id, "sweep_n_seeds")
        st.session_state.setdefault(seeds_k, 1 if is_csv_ws else DEFAULT_PARAMS["sweep_default_seeds"])
        if is_csv_ws:
            sw_n_seeds = 1
            sc5.caption("Fixed CSV\n(1 run / pt)")
        else:
            sw_n_seeds = sc5.number_input("Seeds", min_value=2, max_value=50, step=1, key=seeds_k)

        grid_vals = generate_sweep_values(chosen_param, sw_start, sw_stop, int(sw_pts), spacing=str(sw_spacing))
        st.caption(f"Grid ({len(grid_vals)} points): `{', '.join(str(v) for v in grid_vals)}`")

        meth_k = _ws_key(active_id, "sweep_methods")
        if meth_k not in st.session_state:
            st.session_state[meth_k] = list(default_sweep_methods)
        else:
            st.session_state[meth_k] = [m for m in st.session_state[meth_k] if m in avail_sweep_methods]
        sweep_methods = st.multiselect(
            "Methods to sweep (trivial baselines are added automatically)",
            options=avail_sweep_methods,
            format_func=lambda m: (
                f"Cascade ({casc_flow_sw[:42] + '…' if len(casc_flow_sw) > 43 else casc_flow_sw}) [{cascade_data_type(casc_cfg_sw)}]"
                if m == "Cascade"
                else method_label(m)
            ),
            key=meth_k,
        )

        # Optional Ensemble curve evaluated from the swept methods (zero extra method runs)
        sw_ens_on_k = _ws_key(active_id, "sweep_inc_ens")
        sw_ens_rule_k = _ws_key(active_id, "sweep_ens_rule")
        sw_ens_k_k = _ws_key(active_id, "sweep_ens_k")
        sw_ens_tau_k = _ws_key(active_id, "sweep_ens_tau")
        st.session_state.setdefault(sw_ens_on_k, False)
        st.session_state.setdefault(sw_ens_rule_k, DEFAULT_PARAMS["ensemble_default_rule"])
        st.session_state.setdefault(sw_ens_k_k, DEFAULT_PARAMS["ensemble_default_k"])
        st.session_state.setdefault(sw_ens_tau_k, DEFAULT_PARAMS["ensemble_default_tau_stab"])
        inc_ens_sweep = st.checkbox(
            "Include Ensemble in sweep (group-aware vote across the selected methods, zero extra method runs)",
            disabled=(len(sweep_methods) < 2),
            key=sw_ens_on_k,
        )
        if inc_ens_sweep and len(sweep_methods) >= 2:
            se1, se2, se3 = st.columns([1.4, 0.85, 0.95])
            se1.selectbox(
                "Ensemble rule",
                options=ENSEMBLE_RULES,
                format_func=lambda r: ENSEMBLE_RULE_LABELS[r],
                key=sw_ens_rule_k,
            )
            se2.number_input("k groups", min_value=1, max_value=8, step=1, key=sw_ens_k_k)
            se3.slider("τ_stab", min_value=0.10, max_value=1.00, step=0.05, key=sw_ens_tau_k)

        # Estimate runtime before starting + >2 min confirmation gate
        obs_rt = {m: r.runtime_sec for m, r in ws.method_results.items() if r.status == "done"}
        c_sw_rt = ws.cascade_results.get("latest")
        if c_sw_rt is not None and getattr(c_sw_rt, "total_runtime_sec", 0.0) > 0:
            obs_rt["Cascade"] = float(c_sw_rt.total_runtime_sec)
        n_vars_ov = len(ws.sim_result.data_obs.columns) if (is_csv_ws and ws.sim_result is not None) else None
        est = estimate_runtime_sec(
            current_switches,
            sweep_methods,
            len(grid_vals),
            int(sw_n_seeds),
            observed_runtimes=obs_rt,
            param_key=chosen_param,
            values=grid_vals,
            n_vars_override=n_vars_ov,
        )
        # A single timed test run on this computer replaces the rough guess (speed depends on the
        # machine, the preset and the swept value).
        pilot_sig = (
            str(chosen_param), tuple(str(v) for v in grid_vals), tuple(sweep_methods),
            str(sorted(current_switches.to_dict().items())), str(ws.method_overrides),
            json.dumps(casc_cfg_sw, sort_keys=True) if "Cascade" in sweep_methods else "",
        )
        pilot = ws.sweep_results.get("_pilot")
        if pilot is not None and pilot.get("sig") == pilot_sig and sweep_methods:
            tot = sum(pilot["sec"].get(m, 0.0) for m in sweep_methods) * len(grid_vals) * int(sw_n_seeds)
            est = dict(est)
            est["total_sec"] = tot
            est["needs_confirm"] = tot > 120.0
            est["label"] = f"~{tot:.0f} s" if tot < 60 else f"~{tot / 60.0:.1f} min"
            est["measured"] = True
        est_cols = st.columns([3.0, 1.2])
        est_cols[0].caption(
            f"Estimated runtime: **{est['label']}** "
            f"({len(grid_vals)} values × {int(sw_n_seeds)} seeds × {len(sweep_methods)} method(s))"
            + (" · measured on this computer" if est.get("measured") else " · rough guess: press ⏱ Time a test run for a real estimate")
        )
        if est_cols[1].button(
            "⏱ Time a test run",
            disabled=len(sweep_methods) == 0,
            width="stretch",
            key=_ws_key(active_id, "sweep_pilot_btn"),
            help="Runs each chosen method once (middle grid value, one seed) and times it.",
        ):
            with st.spinner("Timing one test run of each method…"):
                mid_val = grid_vals[len(grid_vals) // 2] if grid_vals else None
                sec = pilot_runtime_sec(
                    SimSwitches(**current_switches.to_dict()),
                    list(sweep_methods),
                    chosen_param,
                    mid_val,
                    resampling="fixed" if is_csv_ws else "seeds",
                    base_sim_result=ws.sim_result if is_csv_ws else None,
                    base_method_overrides=copy.deepcopy(ws.method_overrides),
                    custom_runners=sw_custom_runners if "Cascade" in sweep_methods else None,
                )
            ws.sweep_results["_pilot"] = {"sig": pilot_sig, "sec": sec}
            st.rerun()

        confirm_ok = True
        if est["needs_confirm"]:
            st.warning(
                f"Estimated runtime is **{est['label']}** (> 2 minutes). "
                "Consider fewer points/seeds or tick the box below to confirm."
            )
            confirm_ok = st.checkbox(
                "Yes, run this long sweep",
                value=False,
                key=_ws_key(active_id, "sweep_confirm_long"),
            )

        active_job: SweepJob | None = ws.sweep_results.get("_job")
        job_running = active_job is not None and active_job.is_running()

        b_run, b_cancel = st.columns([1.4, 1.0])
        if b_run.button(
            "▶ Run sweep",
            type="primary",
            disabled=(job_running or len(sweep_methods) == 0 or not confirm_ok),
            width="stretch",
            key=_ws_key(active_id, "sweep_run_btn"),
        ):
            seed_list = list(range(int(current_switches.seed), int(current_switches.seed) + int(sw_n_seeds)))
            job = SweepJob(
                {
                    "base_switches": SimSwitches(**current_switches.to_dict()),
                    "methods": list(sweep_methods),
                    "param_key": chosen_param,
                    "values": list(grid_vals),
                    "seeds": seed_list,
                    "workspace_name": ws.name,
                    "resampling": "fixed" if is_csv_ws else "seeds",
                    "base_sim_result": ws.sim_result if is_csv_ws else None,
                    "base_method_overrides": copy.deepcopy(ws.method_overrides),
                    "custom_runners": sw_custom_runners if "Cascade" in sweep_methods else None,
                    "include_baselines": bool(ws.has_truth),
                }
            )
            ws.sweep_results["_job"] = job
            job.start()
            st.rerun()

        if job_running and active_job is not None:
            if b_cancel.button("⏹ Cancel", width="stretch", key=_ws_key(active_id, "sweep_cancel_btn")):
                active_job.cancel()
                st.rerun()

    # Live progress polling for active background sweep job
    active_job = ws.sweep_results.get("_job")
    if active_job is not None:
        done_n, tot_n, status_txt, elapsed = active_job.progress()
        if active_job.is_running():
            eta = active_job.eta_sec()
            eta_txt = f" · about {eta:.0f} s left" if eta is not None and eta < 90 else (f" · about {eta / 60:.1f} min left" if eta is not None else "")
            st.progress(min(1.0, done_n / max(1, tot_n)), text=f"{status_txt} ({done_n}/{tot_n} · {elapsed:.0f}s{eta_txt})")
            time.sleep(0.25)
            st.rerun()
        else:
            if active_job.error:
                st.error(f"Sweep failed: {active_job.error}")
            elif active_job.result is not None:
                sw_out = active_job.result
                if st.session_state.get(_ws_key(active_id, "sweep_inc_ens"), False):
                    sw_out = append_ensemble_to_sweep(
                        sw_out,
                        tau_stab=float(st.session_state.get(_ws_key(active_id, "sweep_ens_tau"), 0.60)),
                        rule=str(st.session_state.get(_ws_key(active_id, "sweep_ens_rule"), DEFAULT_PARAMS["ensemble_default_rule"])),
                        k_groups=int(st.session_state.get(_ws_key(active_id, "sweep_ens_k"), 2)),
                        group_map=sw_group_map,
                        has_truth=ws.has_truth,
                    )
                ws.sweep_results["latest"] = sw_out
                ws.sweep_results["use_log_x"] = (str(st.session_state.get(sp_k, "linear")) == "log")
            ws.sweep_results.pop("_job", None)
            st.rerun()

    # Display cached Sweep results for this workspace
    sweep_res: SweepResult | None = ws.sweep_results.get("latest")
    if sweep_res is None:
        st.info("Configure a setting and press **▶ Run sweep** above. Example: on Step 4d (or Step 2 + F1 delay=4), vary **Max lag** from 1 to 6 for PCMCI+ and Granger.")
    else:
        if sweep_res.cancelled:
            st.warning(
                f"Sweep was **cancelled** after {sweep_res.completed_tasks}/{sweep_res.total_tasks} evaluations "
                f"({fmt_runtime(sweep_res.runtime_sec)}). Partial results are shown below."
            )
        else:
            st.success(
                f"Sweep complete in **{fmt_runtime(sweep_res.runtime_sec)}** "
                f"({len(sweep_res.values)} points × {len(sweep_res.seeds)} seeds)."
            )
        st.caption(f"Stamp: `{format_stamp_one_line(sweep_res.stamp)}`")
        if sweep_res.param_key != "max_lag":
            sw_ov = (sweep_res.stamp or {}).get("method_overrides") or ws.method_overrides
            sw_lag = get_max_lag_override(sw_ov)
            nl_lag_s = format_method_lag_tag("PCMCI-nonlinear", sw_ov)
            st.caption(
                f"Active time-series lag setting: **Max lag = {sw_lag}** "
                f"(Granger `maxlags={sw_lag}` · VAR-LiNGAM `lags={sw_lag}` · PCMCI-nonlinear `{nl_lag_s}`)"
            )

        agg_df = aggregate_sweep_results(sweep_res)
        if agg_df.empty:
            st.warning("No completed runs to display.")
        elif not ws.has_truth:
            st.info("No ground-truth graph supplied — showing drawn arrow counts and runtimes across the swept setting.")
            sw_tbl = sweep_res.table.copy()
            sw_tbl["Drawn arrows"] = [
                int(np.sum((a > 0) & (u == 0))) if (a is not None and u is not None) else None
                for a, u in zip(sw_tbl["drawn_adj"], sw_tbl["undecided_mask"])
            ]
            st.dataframe(
                sw_tbl[["param_value", "method_label", "status", "Drawn arrows", "undecided", "runtime_sec"]],
                width="stretch",
                hide_index=True,
            )
            stamp_line = format_stamp_one_line(sweep_res.stamp)
            st.download_button(
                "⬇ Download sweep table (CSV, stamped)",
                data=dataframe_to_stamped_csv(sweep_res.export_df(), stamp_line),
                file_name=f"sweep_{sweep_res.param_key}_csv.csv",
                mime="text/csv",
            )
        else:
            # Plain-language computed break points
            bps = compute_break_points(agg_df, sweep_res.param_key or "")
            if bps:
                st.markdown("### Where each method breaks (> 0.10 F1 drop from best)")
                for bp in bps:
                    st.markdown(f"- {bp['summary']}")

            use_log_x = bool(ws.sweep_results.get("use_log_x", False))
            f1_metric = st.radio(
                "F1 metric",
                options=["f1_strict", "f1_lenient"],
                format_func=lambda k: "F1 strict (chains = wrong)" if k == "f1_strict" else "F1 lenient (chains excluded)",
                horizontal=True,
                key=_ws_key(active_id, "sweep_f1_metric"),
                help=f"F1 strict: {term_help('F1 strict')} | F1 lenient: {term_help('F1 lenient')}",
            )
            _render_chart(
                plot_sweep_f1_curve(agg_df, sweep_res.param_label, metric=f1_metric, use_log_x=use_log_x),
                width="stretch",
            )

            count_choice = st.radio(
                "Arrow count chart",
                options=["wrong", "missed", "chain", "undecided"],
                format_func=lambda k: {
                    "wrong": "Wrong (FP)",
                    "missed": "Missed (FN)",
                    "chain": "Chain (indirect)",
                    "undecided": "Undecided",
                }[k],
                horizontal=True,
                key=_ws_key(active_id, "sweep_count_metric"),
                help=f"Wrong: {term_help('wrong')} | Missed: {term_help('missed')} | Chain: {term_help('chain')}",
            )
            _render_chart(
                plot_sweep_count_curve(agg_df, sweep_res.param_label, count_col=count_choice, use_log_x=use_log_x),
                width="stretch",
            )

            st.markdown("### Sweep results table")
            disp_cols = [
                "param_value", "method_label", "n_done",
                "f1_strict_mean", "f1_lenient_mean", "shd_mean",
                "found_mean", "wrong_mean", "chain_mean", "missed_mean", "undecided_mean", "runtime_sec_mean",
            ]
            disp_df = agg_df[disp_cols].rename(
                columns={
                    "param_value": sweep_res.param_key or "value",
                    "method_label": "Method",
                    "n_done": "Runs",
                    "f1_strict_mean": "F1 strict",
                    "f1_lenient_mean": "F1 lenient",
                    "shd_mean": "SHD",
                    "found_mean": "Found",
                    "wrong_mean": "Wrong",
                    "chain_mean": "Chain",
                    "missed_mean": "Missed",
                    "undecided_mean": "Undecided",
                    "runtime_sec_mean": "Runtime",
                }
            )
            for col in ("F1 strict", "F1 lenient", "SHD", "Found", "Wrong", "Chain", "Missed", "Undecided"):
                disp_df[col] = [fmt_score(v) for v in disp_df[col]]
            disp_df["Runtime"] = [fmt_runtime(v) for v in disp_df["Runtime"]]
            st.dataframe(
                disp_df,
                width="stretch",
                hide_index=True,
                column_config={
                    "F1 strict": st.column_config.Column(help=term_help("F1 strict")),
                    "F1 lenient": st.column_config.Column(help=term_help("F1 lenient")),
                    "SHD": st.column_config.Column(help=term_help("SHD")),
                    "Wrong": st.column_config.Column(help=term_help("wrong")),
                    "Chain": st.column_config.Column(help=term_help("chain")),
                    "Missed": st.column_config.Column(help=term_help("missed")),
                    "Undecided": st.column_config.Column(help=term_help("undecided")),
                },
            )

            stamp_line = format_stamp_one_line(sweep_res.stamp)
            dl1, dl2 = st.columns(2)
            dl1.download_button(
                "⬇ Download summary table (CSV, stamped)",
                data=dataframe_to_stamped_csv(agg_df, stamp_line),
                file_name=f"sweep_{sweep_res.param_key}_summary.csv",
                mime="text/csv",
                width="stretch",
            )
            dl2.download_button(
                "⬇ Download all per-seed rows (CSV, stamped)",
                data=dataframe_to_stamped_csv(sweep_res.export_df(), stamp_line),
                file_name=f"sweep_{sweep_res.param_key}_all_runs.csv",
                mime="text/csv",
                width="stretch",
            )


elif active_tab == "Stability":
    st.subheader(f"Arrow Stability & Bootstrap — {ws.name}")
    st.markdown(
        '<div class="ugent-banner">An arrow found in <strong>95 %</strong> of runs is solid; '
        "one found in <strong>40 %</strong> is a coin flip that a single run could show or hide. "
        f"Rerunning across many seeds, {term_badge_html('bootstrap')} resamples, or "
        f"{term_badge_html('block bootstrap')} exposes both true-but-unstable and false-but-stable arrows.</div>",
        unsafe_allow_html=True,
    )

    casc_cfg_st = _ensure_cascade_cfg(ws)
    casc_flow_st = cascade_flow_label(stages_from_config(casc_cfg_st))
    st_custom_runners = {"Cascade": make_cascade_runner(casc_cfg_st, has_truth=ws.has_truth)}

    non_base_methods = [m for m in ALL_DISCOVERY_METHODS if not m.startswith("Baseline:")]
    if is_csv_ws:
        # Exclude simulator-only Event study twin & non-bootstrap CSV Event study if no events
        non_base_methods = [
            m for m in non_base_methods
            if not method_disabled_reason(ws, m) and not m.startswith("Event study")
        ]
    if current_switches.static:
        avail_stab_methods = [m for m in non_base_methods if METHOD_DATA_TYPE.get(m) == "i.i.d."]
        default_stab_methods = [m for m in ("PC", "DirectLiNGAM") if m in avail_stab_methods]
    else:
        avail_stab_methods = list(non_base_methods)
        default_stab_methods = [m for m in ("Granger", "PCMCI+") if m in avail_stab_methods]
    if _cascade_is_compatible(ws, casc_cfg_st) and "Cascade" not in avail_stab_methods:
        avail_stab_methods.append("Cascade")

    with st.container(border=True):
        st1, st2, st3 = st.columns([1.4, 0.9, 1.0])
        mode_k = _ws_key(active_id, "stab_mode")
        if is_csv_ws:
            st.session_state[mode_k] = "bootstrap"
            stab_mode = "bootstrap"
            st1.info(
                "Real CSV data uses **"
                + ("plain bootstrap (i.i.d.)" if current_switches.static else "moving-block bootstrap")
                + "** resampling."
            )
        else:
            st.session_state.setdefault(mode_k, "seeds")
            stab_mode = st1.radio(
                "Resampling mode",
                options=["seeds", "bootstrap"],
                format_func=lambda x: (
                    "Many seeds (independent simulations)"
                    if x == "seeds"
                    else ("Plain bootstrap (i.i.d. resamples)" if current_switches.static else "Block bootstrap (resamples of current data)")
                ),
                horizontal=True,
                key=mode_k,
                help=term_help("bootstrap") if current_switches.static else term_help("block bootstrap"),
            )
        runs_k = _ws_key(active_id, "stab_n_runs")
        st.session_state.setdefault(runs_k, DEFAULT_PARAMS["stability_default_runs"])
        stab_n_runs = st2.number_input("Number of runs", min_value=5, max_value=50, step=5, key=runs_k)

        blk_k = _ws_key(active_id, "stab_block_len")
        st.session_state.setdefault(blk_k, DEFAULT_PARAMS["bootstrap_block_len"])
        if stab_mode == "bootstrap" and not current_switches.static:
            stab_block_len = st3.number_input(
                "Block length (samples)",
                min_value=5,
                max_value=200,
                step=5,
                key=blk_k,
                help="Contiguous block size for moving-block time-series bootstrap (default from config.py).",
            )
        else:
            stab_block_len = int(st.session_state[blk_k])
            st3.caption("Uses current workspace settings." if stab_mode == "seeds" else "Plain row bootstrap (i.i.d.).")

        sm_k = _ws_key(active_id, "stab_methods")
        if sm_k not in st.session_state:
            st.session_state[sm_k] = list(default_stab_methods)
        else:
            st.session_state[sm_k] = [m for m in st.session_state[sm_k] if m in avail_stab_methods]
        stab_methods = st.multiselect(
            "Methods to check stability for",
            options=avail_stab_methods,
            format_func=lambda m: (
                f"Cascade ({casc_flow_st[:42] + '…' if len(casc_flow_st) > 43 else casc_flow_st}) [{cascade_data_type(casc_cfg_st)}]"
                if m == "Cascade"
                else method_label(m)
            ),
            key=sm_k,
        )

        if stab_mode == "bootstrap" and not data_is_fresh:
            _render_empty_simulate_cta(ws, "Bootstrap mode resamples this workspace's simulated data (or simulates automatically when you press Run).", "stab")

        obs_rt = {m: r.runtime_sec for m, r in ws.method_results.items() if r.status == "done"}
        c_st_rt = ws.cascade_results.get("latest")
        if c_st_rt is not None and getattr(c_st_rt, "total_runtime_sec", 0.0) > 0:
            obs_rt["Cascade"] = float(c_st_rt.total_runtime_sec)
        n_vars_ov = len(ws.sim_result.data_obs.columns) if (is_csv_ws and ws.sim_result is not None) else None
        est_s = estimate_runtime_sec(
            current_switches,
            stab_methods,
            1,
            int(stab_n_runs),
            observed_runtimes=obs_rt,
            n_vars_override=n_vars_ov,
        )
        stab_sig = (
            stab_mode, tuple(stab_methods), str(sorted(current_switches.to_dict().items())), str(ws.method_overrides),
            json.dumps(casc_cfg_st, sort_keys=True) if "Cascade" in stab_methods else "",
        )
        s_pilot = ws.stability_results.get("_pilot")
        if s_pilot is not None and s_pilot.get("sig") == stab_sig and stab_methods:
            tot = sum(s_pilot["sec"].get(m, 0.0) for m in stab_methods) * int(stab_n_runs)
            est_s = dict(est_s)
            est_s.update(total_sec=tot, needs_confirm=tot > 120.0, measured=True,
                         label=(f"~{tot:.0f} s" if tot < 60 else f"~{tot / 60.0:.1f} min"))
        s_cols = st.columns([3.0, 1.2])
        s_cols[0].caption(
            f"Estimated runtime: **{est_s['label']}** ({int(stab_n_runs)} runs × {len(stab_methods)} method(s))"
            + (" · measured on this computer" if est_s.get("measured") else " · rough guess: press ⏱ Time a test run for a real estimate")
        )
        if s_cols[1].button(
            "⏱ Time a test run",
            disabled=len(stab_methods) == 0,
            width="stretch",
            key=_ws_key(active_id, "stab_pilot_btn"),
            help="Runs each chosen method once on one seed and times it.",
        ):
            with st.spinner("Timing one test run of each method…"):
                sec = pilot_runtime_sec(
                    SimSwitches(**current_switches.to_dict()),
                    list(stab_methods),
                    None,
                    None,
                    resampling="fixed" if is_csv_ws else "seeds",
                    base_sim_result=ws.sim_result if is_csv_ws else None,
                    base_method_overrides=copy.deepcopy(ws.method_overrides),
                    custom_runners=st_custom_runners if "Cascade" in stab_methods else None,
                )
            ws.stability_results["_pilot"] = {"sig": stab_sig, "sec": sec}
            st.rerun()

        stab_confirm_ok = True
        if est_s["needs_confirm"]:
            st.warning(f"Estimated runtime is **{est_s['label']}** (> 2 minutes). Tick to confirm before running.")
            stab_confirm_ok = st.checkbox(
                "Yes, run this long stability check",
                value=False,
                key=_ws_key(active_id, "stab_confirm_long"),
            )

        s_job: SweepJob | None = ws.stability_results.get("_job")
        s_running = s_job is not None and s_job.is_running()

        sb_run, sb_cancel = st.columns([1.4, 1.0])
        if sb_run.button(
            "▶ Run stability check",
            type="primary",
            disabled=(s_running or len(stab_methods) == 0 or not stab_confirm_ok),
            width="stretch",
            key=_ws_key(active_id, "stab_run_btn"),
        ):
            seed_list = list(range(int(current_switches.seed), int(current_switches.seed) + int(stab_n_runs)))
            base_sim = ws.sim_result if data_is_fresh else None
            base_iv = ws.sim_interv_data if data_is_fresh else None
            job = SweepJob(
                {
                    "base_switches": SimSwitches(**current_switches.to_dict()),
                    "methods": list(stab_methods),
                    "param_key": None,
                    "values": [None],
                    "seeds": seed_list,
                    "workspace_name": ws.name,
                    "resampling": stab_mode,
                    "base_sim_result": base_sim,
                    "base_interv_data": base_iv,
                    "block_len": int(stab_block_len),
                    "base_method_overrides": copy.deepcopy(ws.method_overrides),
                    "custom_runners": st_custom_runners if "Cascade" in stab_methods else None,
                    "include_baselines": bool(ws.has_truth),
                }
            )
            ws.stability_results["_job"] = job
            job.start()
            st.rerun()

        if s_running and s_job is not None:
            if sb_cancel.button("⏹ Cancel", width="stretch", key=_ws_key(active_id, "stab_cancel_btn")):
                s_job.cancel()
                st.rerun()

    # Live progress polling for stability job
    s_job = ws.stability_results.get("_job")
    if s_job is not None:
        done_n, tot_n, status_txt, elapsed = s_job.progress()
        if s_job.is_running():
            eta = s_job.eta_sec()
            eta_txt = f" · about {eta:.0f} s left" if eta is not None and eta < 90 else (f" · about {eta / 60:.1f} min left" if eta is not None else "")
            st.progress(min(1.0, done_n / max(1, tot_n)), text=f"{status_txt} ({done_n}/{tot_n} · {elapsed:.0f}s{eta_txt})")
            time.sleep(0.25)
            st.rerun()
        else:
            if s_job.error:
                st.error(f"Stability check failed: {s_job.error}")
            elif s_job.result is not None:
                ws.stability_results["latest"] = s_job.result
            ws.stability_results.pop("_job", None)
            st.rerun()

    stab_res: SweepResult | None = ws.stability_results.get("latest")
    if stab_res is None:
        st.info("Choose seeds or bootstrap above and click **▶ Run stability check**.")
    else:
        if stab_res.cancelled:
            st.warning(
                f"Stability check **cancelled** after {stab_res.completed_tasks}/{stab_res.total_tasks} evaluations "
                f"({fmt_runtime(stab_res.runtime_sec)}). Showing completed runs."
            )
        else:
            mode_txt = (
                f"{len(stab_res.seeds)} independent seeds"
                if stab_res.resampling == "seeds"
                else (
                    f"{len(stab_res.seeds)} i.i.d. bootstrap resamples"
                    if current_switches.static
                    else f"{len(stab_res.seeds)} block-bootstrap resamples (L={stab_res.block_len})"
                )
            )
            st.success(f"Stability check complete in **{fmt_runtime(stab_res.runtime_sec)}** ({mode_txt}).")
        st.caption(f"Stamp: `{format_stamp_one_line(stab_res.stamp)}`")

        stab_summary = compute_stability_summary(stab_res, has_truth=ws.has_truth)
        by_m = stab_summary["by_method"]
        if not by_m:
            st.warning("No completed method runs to summarize.")
        else:
            stab_ov = (stab_res.stamp or {}).get("method_overrides") or ws.method_overrides
            mode_short = "seeds" if stab_res.resampling == "seeds" else f"bootstrap (L={stab_res.block_len})"
            m_list = list(by_m.keys())

            # Stability heatmaps (2 per row, gold outlines around true direct arrows when truth exists)
            st.markdown("### 1. Arrow stability heatmaps (0–100 %)")
            for row_i in range(0, len(m_list), 2):
                chunk_m = m_list[row_i : row_i + 2]
                h_cols = st.columns(len(chunk_m))
                for col_i, m_name in enumerate(chunk_m):
                    info = by_m[m_name]
                    m_lag_t = format_method_lag_tag(m_name, stab_ov)
                    mode_lbl = f"{mode_short} · {m_lag_t}" if m_lag_t else mode_short
                    with h_cols[col_i]:
                        _render_enlargeable_matrix(
                            plot_stability_heatmap(
                                stab_summary["truth"],
                                info["freq_full"],
                                info["method_label"],
                                info["n_runs"],
                                mode_lbl,
                                has_truth=ws.has_truth,
                            ),
                            lambda _tr=stab_summary["truth"], _in=info, _ml=mode_lbl: plot_stability_heatmap(
                                _tr,
                                _in["freq_full"],
                                _in["method_label"],
                                _in["n_runs"],
                                _ml,
                                height=620,
                                has_truth=ws.has_truth,
                                focus=True,
                            ),
                            width="stretch",
                            key=_ws_key(active_id, f"stab_hm_{m_name}"),
                            focus_caption=f"Stability heatmap — {info['method_label']}{(' (' + m_lag_t + ')') if m_lag_t else ''}",
                        )

            # Detailed arrow list & Stability Selection for one chosen method
            st.divider()
            st.markdown("### 2. Sorted arrows & Stability Selection")
            focus_k = _ws_key(active_id, "stab_focus_method")
            if st.session_state.get(focus_k) not in m_list:
                st.session_state[focus_k] = m_list[0]
            focus_m = st.selectbox(
                "Inspect method",
                options=m_list,
                format_func=method_label,
                key=focus_k,
            )
            f_info = by_m[focus_m]
            f_lag_t = format_method_lag_tag(focus_m, stab_ov)

            col_tbl, col_sel = st.columns([1.05, 1.25])
            with col_tbl:
                st.markdown(f"**Arrows sorted by stability — {f_info['method_label']}{(' (' + f_lag_t + ')') if f_lag_t else ''}**")
                st.dataframe(
                    f_info["arrow_table"],
                    width="stretch",
                    hide_index=True,
                    height=380,
                    column_config={
                        "Stability (%)": st.column_config.NumberColumn("Stability", format="%d %%"),
                        "Truth status": st.column_config.Column(
                            help=f"true: direct equation arrow | chain: {term_help('chain')} | wrong: {term_help('wrong')}"
                        ),
                    },
                )
                if not f_info["arrow_table"].empty:
                    st.download_button(
                        "⬇ Download arrow stability CSV (stamped)",
                        data=dataframe_to_stamped_csv(f_info["arrow_table"], format_stamp_one_line(stab_res.stamp)),
                        file_name=f"stability_{focus_m.lower().replace(' ', '_')}.csv",
                        mime="text/csv",
                        width="stretch",
                    )

            with col_sel:
                st.markdown("**Stability selection (keep arrows found in at least X % of runs)**")
                thresh_pct = st.slider(
                    "Keep arrows with stability ≥ X %",
                    min_value=5,
                    max_value=100,
                    value=70,
                    step=5,
                    key=_ws_key(active_id, f"stab_thresh_{focus_m}"),
                )
                sel_adj, sel_sc = evaluate_stability_selection(f_info["freq_obs"], stab_summary["truth"], thresh_pct)

                if ws.has_truth:
                    # Trivial baselines for reference
                    n_obs_s = len(stab_summary["truth"].observed_vars)
                    base_all_adj = np.ones((n_obs_s, n_obs_s), dtype=int)
                    np.fill_diagonal(base_all_adj, 0)
                    sc_all = score_graph(base_all_adj, stab_summary["truth"])

                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric(
                        "Selected F1 strict",
                        fmt_score(sel_sc.f1_strict),
                        delta=f"{sel_sc.f1_strict - f_info['mean_f1_strict']:+.2f} vs mean",
                        help=term_help("F1 strict"),
                    )
                    m2.metric("Selected F1 lenient", fmt_score(sel_sc.f1_lenient), help=term_help("F1 lenient"))
                    m3.metric("SHD", str(sel_sc.shd), help=term_help("SHD"))
                    m4.metric("Baseline: all F1", fmt_score(sc_all.f1_strict), delta="empty = 0.00", delta_color="off")

                    sel_st = build_full_status_matrix(stab_summary["truth"], sel_adj)
                    sel_cap = f"{(f_lag_t + ' · ') if f_lag_t else ''}≥ {thresh_pct} % · found {sel_sc.found} · wrong {sel_sc.wrong} · chain {sel_sc.chain} · missed {sel_sc.missed}"
                else:
                    n_kept = int(np.sum(sel_adj > 0))
                    st.metric("Arrows kept (≥ threshold)", f"{n_kept}")
                    sel_st = build_drawn_only_status_matrix(stab_summary["truth"].variables, sel_adj)
                    sel_cap = f"{(f_lag_t + ' · ') if f_lag_t else ''}≥ {thresh_pct} % · {n_kept} arrows kept (no ground truth)"

                _render_enlargeable_matrix(
                    plot_adjacency_matrix(
                        stab_summary["truth"],
                        sel_st,
                        current_switches,
                        f"{f_info['method_label']} (stability ≥ {thresh_pct} %)",
                        sel_cap,
                        height=360,
                    ),
                    lambda: plot_adjacency_matrix(
                        stab_summary["truth"],
                        sel_st,
                        current_switches,
                        f"{f_info['method_label']} (stability ≥ {thresh_pct} %)",
                        sel_cap,
                        height=620,
                        focus=True,
                    ),
                    width="stretch",
                    key=_ws_key(active_id, f"stab_sel_mat_{focus_m}_{thresh_pct}"),
                    focus_caption=f"Stability selection ≥ {thresh_pct} % — {f_info['method_label']}",
                )


elif active_tab == "Verify":
    st.subheader(f"Verification Checks (RR3) — {ws.name}")
    st.markdown(
        '<div class="ugent-banner"><strong>No single check proves a graph is right; together they show where it is fragile.</strong> '
        "Run checks individually or all at once on any finished method in this workspace.</div>",
        unsafe_allow_html=True,
    )

    done_for_verify = ws.done_methods()
    if not data_is_fresh or ws.sim_result is None:
        _render_empty_simulate_cta(ws, "Simulate data and run at least one method before verifying its graph.", "verify")
    elif not done_for_verify:
        with st.container(border=True):
            vc_m, vc_b = st.columns([3.2, 1.2])
            vc_m.markdown("**No methods have run in this workspace yet.** Pick methods in the sidebar (or click **★ Recommended**).")
            if vc_b.button(
                "▶ Run selected methods",
                type="primary",
                disabled=(len(selected_methods) == 0),
                width="stretch",
                key=_ws_key(active_id, "cta_run_verify"),
            ):
                _execute_run_methods(ws, selected_methods, auto_switch_to_graphs=False)
    else:
        sim_res = ws.sim_result
        has_truth = bool(getattr(ws, "has_truth", True))
        vm_key = _ws_key(active_id, "verify_method")
        if st.session_state.get(vm_key) not in done_for_verify:
            st.session_state[vm_key] = done_for_verify[0]

        vc1, vc2 = st.columns([1.8, 1.0])
        chosen_vm = vc1.selectbox(
            "Method result to verify",
            options=done_for_verify,
            format_func=method_label,
            key=vm_key,
        )
        m_res_v = ws.method_results[chosen_vm]
        v_cache: Dict[str, CheckResult] = ws.verify_results.setdefault(chosen_vm, {})

        with vc2:
            st.write("")
            if st.button("▶ Run all 6 checks", type="primary", width="stretch", key=_ws_key(active_id, f"verify_all_{chosen_vm}")):
                prog_v = st.progress(0.0, text="Running verification checks...")
                for idx_c, cid in enumerate(ALL_CHECK_IDS):
                    prog_v.progress(idx_c / len(ALL_CHECK_IDS), text=f"Running check {idx_c + 1}/6 ({cid})...")
                    v_cache[cid] = run_verification_check(
                        cid,
                        sim_res,
                        m_res_v,
                        interv_data=ws.sim_interv_data,
                        has_truth=has_truth,
                    )
                prog_v.progress(1.0, text="Done.")
                st.rerun()

        check_meta = [
            ("implied_indep", f"1. Implied independences ({term_badge_html('d-separation')})", f"Test conditional independences implied by the graph (unrolled lagged DAG up to {term_badge_html('tau_max')} when lags exist)."),
            ("placebo_times", f"2. {term_badge_html('placebo', 'Placebo')} (fake intervention times)", "For Event study: rerun with random fake step times on calm runs; arrows should disappear."),
            ("fake_cause", "3. Random fake cause", "Add pure noise (and slow drifting noise for time series) and rerun; any link to it is false."),
            ("data_subsets", f"4. Data subsets (half-split · {term_badge_html('Jaccard')})", "Split data into two halves and measure arrow agreement and one-half-only arrows."),
            ("shuffle_null", "5. Shuffle test (null graph)", f"Destroy cross-variable links (circular shifts for {term_badge_html('time series')}, permutations for {term_badge_html('i.i.d.')}) and rerun."),
            ("against_truth", f"6. Against truth (only possible in a simulator · {term_badge_html('F1 strict')} / {term_badge_html('SHD')})", "Existing F1 / SHD scores against the true graph, alongside trivial baselines."),
        ]

        badge_styles = {
            "PASS": ("#DCFCE7", "#166534"),
            "WARN": ("#FEF3C7", "#92400E"),
            "FAIL": ("#FEE2E2", "#991B1B"),
            "NOT_TESTABLE": ("#E2E8F0", "#334155"),
            "NOT_APPLICABLE": ("#F1F5F9", "#475569"),
        }

        for cid, ctitle, cdesc in check_meta:
            with st.container(border=True):
                h1, h2 = st.columns([3.4, 1.0])
                h1.markdown(f"<strong>{ctitle}</strong><br><span style='color:#5B6B82;font-size:0.88rem;'>{cdesc}</span>", unsafe_allow_html=True)
                if h2.button("▶ Run check", width="stretch", key=_ws_key(active_id, f"vbtn_{chosen_vm}_{cid}")):
                    with st.spinner("Running verification check..."):
                        v_cache[cid] = run_verification_check(
                            cid,
                            sim_res,
                            m_res_v,
                            interv_data=ws.sim_interv_data,
                            has_truth=has_truth,
                        )
                    st.rerun()

                chk = v_cache.get(cid)
                if chk is not None:
                    bg, fg = badge_styles.get(chk.status, ("#E2E8F0", "#334155"))
                    lbl_txt = chk.status.replace("_", " ")
                    st.markdown(
                        f'<span style="background:{bg};color:{fg};padding:0.18rem 0.6rem;border-radius:4px;'
                        f'font-weight:700;font-size:0.85rem;margin-right:8px;">{lbl_txt}</span>'
                        f'<span style="color:#64748B;font-size:0.86rem;">Runtime: {fmt_runtime(chk.runtime_sec)}</span>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(chk.summary)
                    st.caption(f"Meaning: {chk.meaning}")
                    for nt in chk.notes:
                        st.caption(f"Note: {nt}")
                    if chk.details_df is not None and not chk.details_df.empty:
                        with st.expander(f"Details ({len(chk.details_df)} rows)", expanded=(chk.status == "FAIL" or cid == "against_truth")):
                            st.dataframe(chk.details_df, width="stretch", hide_index=True)

        if v_cache:
            st.caption(f"Stamp: `{format_stamp_one_line(ws.stamp)}`")
