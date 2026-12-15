"""Unit tests for UX/UI Pass Parts 2.1 - 2.6 (workflow strip, workspace tabs, method picker,
Story mode, unified number formatting, Compare deltas, Glossary, and accessible plots)."""
from __future__ import annotations

import pandas as pd

from config import COLORS
from glossary import GLOSSARY_ENTRIES, search_glossary, term_badge_html, term_help
from methods.runner import ALL_DISCOVERY_METHODS, run_method
from plots import (
    FOUND_ACCESSIBLE_COLOR,
    plot_adjacency_matrix,
    plot_compare_scores_bar,
    plot_network_view,
)
from scoring import build_full_status_matrix
from simulate import simulate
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
from workspace import (
    create_csv_workspace,
    create_workspace,
    delete_workspace,
    duplicate_workspace,
    rename_workspace,
)


def test_workflow_stage_state_progression():
    """Progress strip advances Set up -> Simulate -> Run methods -> Look at results."""
    ws = create_workspace("2", N=400, seed=42)

    # 1. Fresh empty toy workspace -> Simulate is current
    s0 = workflow_stage_state(ws, selected_methods=[])
    assert [x["status"] for x in s0["stages"]] == ["done", "current", "pending", "pending"]
    assert s0["next_action"] == "simulate"
    assert s0["action_label"] == "▶ Simulate"
    assert s0["action_enabled"] is True

    # 2. Simulated, no methods ticked -> Run methods is current (disabled until picked)
    ws.set_simulation(simulate(ws.switches))
    s1 = workflow_stage_state(ws, selected_methods=[])
    assert [x["status"] for x in s1["stages"]] == ["done", "done", "current", "pending"]
    assert s1["next_action"] == "run_methods"
    assert s1["action_enabled"] is False

    # 3. Simulated, methods ticked -> Run methods enabled
    s2 = workflow_stage_state(ws, selected_methods=["Granger"])
    assert s2["next_action"] == "run_methods"
    assert s2["action_enabled"] is True

    # 4. Method finished -> Look at results is current
    ws.method_results["Granger"] = run_method("Granger", ws.sim_result)
    s3 = workflow_stage_state(ws, selected_methods=["Granger"])
    assert [x["status"] for x in s3["stages"]] == ["done", "done", "done", "current"]
    assert s3["next_action"] == "view_results"

    # 5. CSV workspace starts already loaded -> Run methods is current immediately
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [2.0, 1.0, 4.0, 3.0]})
    ws_csv = create_csv_workspace("Plant", df, is_static=False, has_truth=False)
    sc = workflow_stage_state(ws_csv, selected_methods=["Granger"])
    assert [x["status"] for x in sc["stages"]] == ["done", "done", "current", "pending"]
    assert sc["stages"][1]["label"] == "Data loaded"


def test_status_dots_truncation_and_toast():
    """Status dots reflect empty / simulated / results; truncation preserves readability."""
    ws = create_workspace("2", N=400, seed=42)
    assert workspace_status_dot(ws)[2] == "empty"
    ws.set_simulation(simulate(ws.switches))
    assert workspace_status_dot(ws)[2] == "simulated"
    ws.method_results["Granger"] = run_method("Granger", ws.sim_result)
    assert workspace_status_dot(ws)[2] == "has results"

    long_name = "Step 4 — Close the controller loop with a very long custom title"
    short = truncate_tab_name(long_name, max_chars=20)
    assert len(short) <= 20 and short.endswith("…")
    assert truncate_tab_name("Step 2 — Add time (8)", max_chars=18).endswith("(8)")
    assert truncate_tab_name("Step 2", max_chars=20) == "Step 2"

    assert format_run_toast([("Granger", 0.12), ("PCMCI+", 1.49)]) == "Done: Granger 0.1 s · PCMCI+ 1.5 s"


def test_method_families_cover_all_methods_and_recommended_picker():
    """All discovery methods belong to exactly one family; recommended omits baselines & disabled."""
    grouped = [m for _, ms in METHOD_FAMILIES for m in ms]
    assert set(grouped) == set(ALL_DISCOVERY_METHODS)
    assert len(grouped) == len(ALL_DISCOVERY_METHODS)

    ws1 = create_workspace("1")
    recs1 = recommended_methods_for_workspace(ws1)
    assert "PC" in recs1 and "Granger" not in recs1
    assert all(not m.startswith("Baseline:") for m in recs1)
    assert method_disabled_reason(ws1, "Granger") == "needs time series"

    ws4 = create_workspace("4")
    recs4 = recommended_methods_for_workspace(ws4)
    assert "Granger" in recs4 and "PCMCI+" in recs4

    df = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [3.0, 2.0, 1.0]})
    ws_csv = create_csv_workspace("Real", df, is_static=False, has_truth=False)
    assert recommended_methods_for_workspace(ws_csv) == []
    assert method_disabled_reason(ws_csv, "Event study (twin, simulator only)") == "simulator only"
    assert method_disabled_reason(ws_csv, "Event study (placebo)") == "needs interventions CSV"


def test_workspace_tab_lifecycle_create_rename_duplicate_delete():
    """Workspace tab operations keep state isolated and never leave 0 workspaces."""
    ws1 = create_workspace("2", N=400, seed=42)
    wss = {ws1.ws_id: ws1}

    rename_workspace(wss, ws1.ws_id, "Baseline open loop")
    assert ws1.name == "Baseline open loop" and ws1.auto_named is False

    ws2 = duplicate_workspace(ws1, existing_names=[w.name for w in wss.values()])
    wss[ws2.ws_id] = ws2
    assert ws2.name == "Baseline open loop (copy)"
    assert ws2.sim_result is None and ws2.method_results == {}

    next_id = delete_workspace(wss, ws2.ws_id)
    assert ws2.ws_id not in wss and next_id == ws1.ws_id

    # Deleting the last remaining workspace creates a fresh empty workspace
    fresh_id = delete_workspace(wss, ws1.ws_id)
    assert len(wss) == 1 and fresh_id in wss and wss[fresh_id].sim_result is None


def test_story_mode_order_most_recent_selection_and_unrun_state():
    """Story mode follows exact 9-step sequence, returns None if unrun, and picks most recently run."""
    assert STORY_STEPS == ["1", "2", "2b", "3a", "3b", "4", "5", "6", "8"]
    for sid in STORY_STEPS:
        tp = story_talking_points(sid)
        assert tp["title"] and tp["adds"] and tp["watch_for"]

    ws_empty = create_workspace("4", N=400, seed=42)
    wss = {ws_empty.ws_id: ws_empty}
    # Empty workspace -> Story mode shows "run this step first" (None)
    assert find_story_workspace(wss, "4") is None

    # Simulated only (no method run) -> still None
    ws_empty.set_simulation(simulate(ws_empty.switches))
    assert find_story_workspace(wss, "4") is None

    # Run Granger on ws_older (t=100) and ws_newer (t=200) -> Story mode picks ws_newer
    ws_empty.method_results["Granger"] = run_method("Granger", ws_empty.sim_result)
    ws_empty.last_run_at = 100.0
    assert find_story_workspace(wss, "4") is ws_empty

    ws_newer = create_workspace("4", name="Step 4 custom", N=400, seed=43)
    ws_newer.set_simulation(simulate(ws_newer.switches))
    ws_newer.method_results["Granger"] = run_method("Granger", ws_newer.sim_result)
    ws_newer.last_run_at = 200.0
    wss[ws_newer.ws_id] = ws_newer
    assert find_story_workspace(wss, "4") is ws_newer
    assert find_story_workspace(wss, "3a") is None


def test_number_formatting_helpers():
    """Unified number helpers format scores (2 dp), whole-number %, runtimes, and deltas."""
    assert fmt_score(0.714) == "0.71"
    assert fmt_score(1.0) == "1.00"
    assert fmt_score(None) == "—"
    assert fmt_score(float("nan")) == "—"

    assert fmt_pct(0.954) == "95 %"
    assert fmt_pct(95.4, already_pct=True) == "95 %"
    assert fmt_pct(0.0) == "0 %"
    assert fmt_pct(None) == "—"

    assert fmt_runtime(0.24) == "0.2 s"
    assert fmt_runtime(1.52) == "1.5 s"
    assert fmt_runtime(126.0) == "2.1 min"
    assert fmt_runtime(-1.0) == "—"

    # Delta thresholds: within ±0.02 is neutral, > +0.02 better (F1), < -0.02 worse (F1)
    assert fmt_delta(0.06) == ("+0.06", "better")
    assert fmt_delta(-0.08) == ("-0.08", "worse")
    assert fmt_delta(0.015) == ("+0.01", "neutral")
    assert fmt_delta(-0.02) == ("-0.02", "neutral")
    # SHD: lower is better, integer formatting
    assert fmt_delta(-2, lower_is_better=True, tol=0.0, is_int=True) == ("-2", "better")
    assert fmt_delta(3, lower_is_better=True, tol=0.0, is_int=True) == ("+3", "worse")
    assert fmt_delta(0, lower_is_better=True, tol=0.0, is_int=True) == ("+0", "neutral")


def test_compare_delta_table_and_bar_chart():
    """Compare deltas mark reference, better (green), worse (orange), and within ±0.02 (grey)."""
    long_df = pd.DataFrame(
        [
            {"workspace": "Base", "method_label": "Granger [time series]", "data_type": "time series", "f1_strict": 0.71, "f1_lenient": 0.75, "shd": 4},
            {"workspace": "Kp=0.2", "method_label": "Granger [time series]", "data_type": "time series", "f1_strict": 0.77, "f1_lenient": 0.76, "shd": 3},
            {"workspace": "Realistic", "method_label": "Granger [time series]", "data_type": "time series", "f1_strict": 0.50, "f1_lenient": 0.60, "shd": 8},
            {"workspace": "Base", "method_label": "PCMCI+ [time series]", "data_type": "time series", "f1_strict": 0.80, "f1_lenient": 0.80, "shd": 2},
            {"workspace": "Kp=0.2", "method_label": "PCMCI+ [time series]", "data_type": "time series", "f1_strict": 0.81, "f1_lenient": 0.81, "shd": 2},
        ]
    )
    ws_names = ["Base", "Kp=0.2", "Realistic"]
    df_f1, tones_f1 = build_compare_delta_table(long_df, ws_names, "Base", metric="f1_strict")
    assert df_f1.loc[0, "Base"] == "0.71 (ref)"
    assert df_f1.loc[0, "Kp=0.2"] == "0.77 (+0.06)"
    assert df_f1.loc[0, "Realistic"] == "0.50 (-0.21)"
    assert tones_f1[(0, "Base")] == "ref"
    assert tones_f1[(0, "Kp=0.2")] == "better"
    assert tones_f1[(0, "Realistic")] == "worse"
    # +0.01 is within ±0.02 -> neutral; missing cell -> '—'
    assert tones_f1[(1, "Kp=0.2")] == "neutral"
    assert df_f1.loc[1, "Realistic"] == "—"
    assert tones_f1[(1, "Realistic")] == "empty"

    # Lower-is-better SHD
    df_shd, tones_shd = build_compare_delta_table(long_df, ws_names, "Base", metric="shd")
    assert df_shd.loc[0, "Kp=0.2"] == "3 (-1)"
    assert tones_shd[(0, "Kp=0.2")] == "better"
    assert tones_shd[(0, "Realistic")] == "worse"

    # Grouped bar chart renders with reference annotations
    fig = plot_compare_scores_bar(long_df, metric="f1_strict", ref_workspace="Base")
    assert len(fig.data) == 3
    assert any("(ref)" in str(t) for t in fig.data[0].text)
    assert any("+0.06" in str(t) for t in fig.data[1].text)


def test_glossary_covers_all_required_terms_and_search():
    """All 17 required vocabulary terms exist in the glossary with tooltips and live search."""
    required = [
        "F1 strict", "F1 lenient", "chain", "undecided", "wrong", "missed",
        "SHD", "MAP@3", "d-separation", "Jaccard", "bootstrap", "block bootstrap",
        "placebo", "twin run", "i.i.d.", "time series", "tau_max",
    ]
    terms = {e["term"] for e in GLOSSARY_ENTRIES}
    for req in required:
        assert req in terms, f"Missing glossary term: {req}"
        assert len(term_help(req)) > 10

    badge = term_badge_html("d-separation")
    assert "term-q" in badge and "?" in badge and "d-separation" in badge

    assert len(search_glossary("")) == len(GLOSSARY_ENTRIES)
    res_boot = search_glossary("bootstrap")
    assert {e["term"] for e in res_boot} >= {"bootstrap", "block bootstrap"}
    assert search_glossary("zz_nonexistent_term_xyz") == []


def test_accessible_matrix_and_network_symbols_and_subtitles():
    """Truth has white inner border, Found uses distinct lighter blue, subtitles >= 11px, symbols present."""
    assert FOUND_ACCESSIBLE_COLOR.lower() != COLORS["truth"].lower()

    ws = create_workspace("2", N=300, seed=42)
    sim = simulate(ws.switches)
    res = run_method("Granger", sim)

    # Truth matrix: white inner border shapes + ● annotations + >=11px subtitle
    st_truth = build_full_status_matrix(sim.truth, is_truth_matrix=True)
    fig_t = plot_adjacency_matrix(sim.truth, st_truth, ws.switches, "Truth", "5 direct arrows")
    assert len(fig_t.layout.shapes) == len(sim.truth.direct_edges)
    assert any("●" in str(a.text) for a in fig_t.layout.annotations)
    assert "font-size:11.5px" in str(fig_t.layout.title.text)

    # Focus mode enlarges subtitle to 13px
    fig_t_focus = plot_adjacency_matrix(sim.truth, st_truth, ws.switches, "Truth", "5 direct arrows", height=620, focus=True)
    assert "font-size:13.0px" in str(fig_t_focus.layout.title.text)

    # Method matrix + network view carry accessible symbols (✓ / × / ⇢ / ○)
    st_m = build_full_status_matrix(sim.truth, res.adj, res.undecided)
    fig_m = plot_adjacency_matrix(sim.truth, st_m, ws.switches, "Granger", "found 4 · wrong 0")
    assert any("✓" in str(a.text) for a in fig_m.layout.annotations)
    fig_net = plot_network_view(sim.truth, st_m, ws.switches, "Granger", "found 4 · wrong 0")
    assert any("✓" in str(a.text) for a in fig_net.layout.annotations)
