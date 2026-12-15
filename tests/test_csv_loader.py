"""Tests for Part E — Real-data CSV workspaces, data checks, truth/event parsers, and CSV Event study."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from config import EXAMPLES_DIR, get_preset_switches
from csv_loader import (
    find_companion_files,
    inspect_csv_dataframe,
    list_data_csv_files,
    parse_interventions_csv,
    parse_truth_graph_csv,
    prepare_csv_dataset,
    run_csv_event_study,
)
from methods.runner import run_method
from plots import plot_adjacency_matrix, plot_network_view, plot_stability_heatmap
from scoring import build_drawn_only_status_matrix, score_graph
from simulate import simulate
from sweep import compute_stability_summary, run_sweep_engine
from verify import ALL_CHECK_IDS, run_verification_check
from workspace import (
    create_csv_workspace,
    create_workspace,
    load_workspaces,
    save_workspaces,
)


def test_toy_exported_csv_gives_identical_scores_to_toy_workspace():
    """Required Part E test: importing the toy-exported CSV + truth gives identical scores."""
    data_csv = EXAMPLES_DIR / "toy_step2_open_loop.csv"
    edges_csv = EXAMPLES_DIR / "toy_step2_open_loop_truth_edges.csv"
    mat_csv = EXAMPLES_DIR / "toy_step2_open_loop_truth_matrix.csv"
    assert data_csv.is_file() and edges_csv.is_file() and mat_csv.is_file()

    # 1. Original toy workspace (Step 2, N=1000, seed=42)
    ws_toy = create_workspace("2", name="Toy Step 2", N=1000, seed=42)
    sim_toy = simulate(ws_toy.switches)
    ws_toy.set_simulation(sim_toy)

    # 2. CSV workspace imported from data/examples/toy_step2_open_loop.csv
    df_raw = pd.read_csv(data_csv)
    vars_sel = [c for c in df_raw.columns if c != "time"]
    clean_df, _, _ = prepare_csv_dataset(df_raw, time_col="time", selected_vars=vars_sel)

    truth_edges = parse_truth_graph_csv(pd.read_csv(edges_csv), clean_df.columns)
    truth_mat = parse_truth_graph_csv(pd.read_csv(mat_csv), clean_df.columns)
    np.testing.assert_array_equal(truth_edges.direct_adj, truth_mat.direct_adj)
    np.testing.assert_array_equal(truth_edges.ancestral_adj, truth_mat.ancestral_adj)
    np.testing.assert_array_equal(truth_edges.direct_adj, sim_toy.truth.direct_adj)

    ws_csv = create_csv_workspace(
        name="CSV Step 2",
        clean_df=clean_df,
        is_static=False,
        truth=truth_edges,
        has_truth=True,
        csv_meta={"filename": data_csv.name},
    )

    for m_name in ("Granger", "PCMCI+"):
        res_toy = run_method(m_name, ws_toy.sim_result)
        res_csv = run_method(m_name, ws_csv.sim_result)
        ws_toy.method_results[m_name] = res_toy
        ws_csv.method_results[m_name] = res_csv

        np.testing.assert_array_equal(res_csv.adj, res_toy.adj)
        np.testing.assert_array_equal(res_csv.undecided, res_toy.undecided)

        sc_toy = ws_toy.score_for_method(m_name)
        sc_csv = ws_csv.score_for_method(m_name)
        assert sc_toy is not None and sc_csv is not None
        assert sc_csv.f1_strict == pytest.approx(sc_toy.f1_strict, abs=1e-12)
        assert sc_csv.f1_lenient == pytest.approx(sc_toy.f1_lenient, abs=1e-12)
        assert sc_csv.shd == sc_toy.shd
        assert (sc_csv.found, sc_csv.wrong, sc_csv.chain, sc_csv.missed) == (
            sc_toy.found, sc_toy.wrong, sc_toy.chain, sc_toy.missed,
        )


def test_data_quality_checks_and_cleaning():
    """Verify missing values, constant columns, non-numeric columns, irregular dt, and resampling."""
    rng = np.random.default_rng(42)
    t_irreg = [0, 1, 2, 3, 25, 26, 27, 28, 29, 30, 31, 32]
    df_messy = pd.DataFrame(
        {
            "time": t_irreg,
            "x": [1.0, 2.0, np.nan, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
            "y": rng.normal(0.0, 1.0, size=12),
            "const_col": [5.0] * 12,
            "note": ["ok"] * 12,
        }
    )
    info = inspect_csv_dataframe(df_messy, time_col="time")
    assert "note" in info["non_numeric_cols"]
    assert "const_col" in info["constant_cols"]
    assert info["total_rows_with_na"] == 1
    warn_blob = " ".join(info["warnings"]).lower()
    assert "non-numeric" in warn_blob
    assert "constant" in warn_blob
    assert "missing" in warn_blob
    assert "irregular" in warn_blob

    # Drop strategy
    clean_drop, _, rep_drop = prepare_csv_dataset(
        df_messy, time_col="time", selected_vars=["x", "y", "const_col"], missing_strategy="drop"
    )
    assert list(clean_drop.columns) == ["x", "y"]
    assert len(clean_drop) == 11
    assert "const_col" in rep_drop["dropped_constants"]

    # Forward-fill + integer resampling every 2nd row
    clean_ff, _, _ = prepare_csv_dataset(
        df_messy, time_col="time", selected_vars=["x", "y"], missing_strategy="ffill", resample_rule="2"
    )
    assert len(clean_ff) == 6
    assert clean_ff.isna().sum().sum() == 0


def test_csv_event_study_safeguards():
    """Verify calm-window exclusion, overlapping-event drop, >= 5 events gate, and example recovery."""
    data_csv = EXAMPLES_DIR / "toy_step4_closed_loop.csv"
    int_csv = EXAMPLES_DIR / "toy_step4_closed_loop_interventions.csv"
    df_raw = pd.read_csv(data_csv)
    vars_sel = [c for c in df_raw.columns if c != "time"]
    clean_df, clean_t, _ = prepare_csv_dataset(df_raw, time_col="time", selected_vars=vars_sel)
    events = parse_interventions_csv(pd.read_csv(int_csv), clean_t, vars_sel, len(clean_df))

    # 1. Full example: 7 v_ref + 7 u events -> clean ancestral recovery, 0 false positives
    res = run_csv_event_study(clean_df, events)
    assert res.status == "done"
    assert res.extra["n_calm_windows"] == 50
    assert res.extra["dropped_overlap"] == 0
    assert res.extra["usable_events_by_var"]["v_ref"] == 7
    assert res.extra["usable_events_by_var"]["u"] == 7
    # Safeguard: every calm window strictly > full_win (40) from every logged event
    ev_idxs = [e["index"] for e in events]
    for tc in res.extra["calm_indices"]:
        assert all(abs(tc - e_t) > 40 for e_t in ev_idxs)
    edges = {
        (res.variables[i], res.variables[j])
        for i in range(len(res.variables))
        for j in range(len(res.variables))
        if res.adj[i, j] == 1
    }
    assert ("v_ref", "v") in edges and ("u", "w") in edges and ("u", "T") in edges
    assert ("u", "v") not in edges and ("u", "v_ref") not in edges

    # 2. Fewer than 5 usable events -> reported as 'not enough events' and 0 arrows from that variable
    few_events = [e for e in events if e["variable"] == "v_ref"][:4]
    res_few = run_csv_event_study(clean_df, few_events)
    assert res_few.status == "done"
    assert "v_ref" in res_few.extra["not_enough_events_vars"]
    assert "v_ref" not in res_few.extra["tested_vars"]
    assert "not enough events" in res_few.notes.lower()
    assert int(res_few.adj.sum()) == 0

    # 3. Overlapping events inside [t - bw, t + ae] are dropped
    overlap_events = list(events) + [
        {"index": 125, "time": 125, "variable": "u", "new_value": 0.5}  # 5 samples after v_ref at 120
    ]
    res_ov = run_csv_event_study(clean_df, overlap_events)
    assert res_ov.extra["dropped_overlap"] >= 2

    # 4. Twin event study on CSV workspace is simulator-only -> not_applicable
    ws_csv = create_csv_workspace(
        "CSV Step 4", clean_df, is_static=False, has_truth=False, events=events, csv_meta={"filename": data_csv.name}
    )
    res_twin = run_method("Event study (twin, simulator only)", ws_csv.sim_result)
    assert res_twin.status == "not_applicable"
    res_ev_runner = run_method("Event study (placebo)", ws_csv.sim_result)
    assert res_ev_runner.status == "done"


def test_custom_variable_names_no_truth_end_to_end():
    """Custom non-toy CSV columns without ground truth render cleanly in Graphs, Stability, and Verify."""
    rng = np.random.default_rng(123)
    N = 400
    rpm = np.zeros(N)
    pressure = np.zeros(N)
    flow = np.zeros(N)
    temp = rng.normal(0, 1, N)
    for t in range(1, N):
        rpm[t] = 0.6 * rpm[t - 1] + rng.normal(0, 0.5)
        pressure[t] = 0.5 * pressure[t - 1] + 0.7 * rpm[t - 1] + rng.normal(0, 0.3)
        flow[t] = 0.5 * flow[t - 1] + 0.8 * pressure[t - 1] + rng.normal(0, 0.3)
    df_custom = pd.DataFrame({"rpm": rpm, "pressure": pressure, "flow": flow, "temp": temp})

    ws = create_csv_workspace(
        "Plant CSV", df_custom, is_static=False, has_truth=False, csv_meta={"filename": "plant.csv"}
    )
    assert not ws.has_truth
    assert ws.score_for_method("Granger") is None

    res = run_method("Granger", ws.sim_result)
    assert res.status == "done"
    ws.method_results["Granger"] = res
    idx_rpm, idx_p, idx_f = 0, 1, 2
    assert res.adj[idx_rpm, idx_p] == 1 and res.adj[idx_p, idx_f] == 1

    # Drawn-only matrix + network view (circle layout fallback) + stability heatmap (no truth)
    st_mat = build_drawn_only_status_matrix(ws.sim_result.truth.variables, res.adj, res.undecided)
    fig_m = plot_adjacency_matrix(ws.sim_result.truth, st_mat, ws.switches, "Granger")
    fig_n = plot_network_view(ws.sim_result.truth, st_mat, ws.switches, "Granger")
    assert len(fig_m.data) >= 1 and len(fig_n.data) >= 4

    stab = run_sweep_engine(
        ws.switches,
        ["Granger"],
        param_key=None,
        values=[None],
        seeds=[42, 43, 44],
        workspace_name=ws.name,
        resampling="bootstrap",
        base_sim_result=ws.sim_result,
        block_len=20,
        include_baselines=False,
    )
    summ = compute_stability_summary(stab, has_truth=False)
    fig_h = plot_stability_heatmap(
        summ["truth"], summ["by_method"]["Granger"]["freq_full"], "Granger", 3, "bootstrap", has_truth=False
    )
    assert len(fig_h.data) == 1

    # All 6 RR3 verification checks execute cleanly; Check 6 is NOT_APPLICABLE without truth
    checks = {cid: run_verification_check(cid, ws.sim_result, res, has_truth=False) for cid in ALL_CHECK_IDS}
    assert checks["against_truth"].status == "NOT_APPLICABLE"
    assert checks["placebo_times"].status == "NOT_APPLICABLE"
    assert checks["fake_cause"].status in ("PASS", "WARN", "FAIL")
    assert checks["shuffle_null"].status in ("PASS", "WARN", "FAIL")
    assert checks["data_subsets"].status in ("PASS", "WARN", "FAIL")


def test_csv_workspace_save_load_preserves_state_and_examples_discovery(tmp_path: Path):
    """Save/Load restores CSV workspace kind, has_truth, csv_meta, stamp, and exact F1."""
    found = list_data_csv_files(EXAMPLES_DIR)
    names = {p.name for p in found}
    assert "toy_step2_open_loop.csv" in names and "toy_step4_closed_loop.csv" in names
    comps = find_companion_files(EXAMPLES_DIR / "toy_step4_closed_loop.csv")
    assert comps["truth"] is not None and comps["interventions"] is not None

    df_raw = pd.read_csv(EXAMPLES_DIR / "toy_step2_open_loop.csv")
    clean_df, _, _ = prepare_csv_dataset(df_raw, time_col="time", selected_vars=[c for c in df_raw.columns if c != "time"])
    tg = parse_truth_graph_csv(pd.read_csv(EXAMPLES_DIR / "toy_step2_open_loop_truth_edges.csv"), clean_df.columns)
    ws = create_csv_workspace("Saved CSV", clean_df, is_static=False, truth=tg, has_truth=True, csv_meta={"filename": "toy_step2_open_loop.csv"})
    ws.method_results["Granger"] = run_method("Granger", ws.sim_result)
    f1_before = ws.score_for_method("Granger").f1_strict

    saved_dir = save_workspaces([ws], set_name="csv_test", base_dir=tmp_path)
    loaded = load_workspaces(saved_dir)
    assert len(loaded) == 1
    ws_l = loaded[0]
    assert ws_l.kind == "csv"
    assert ws_l.has_truth is True
    assert ws_l.csv_meta["filename"] == "toy_step2_open_loop.csv"
    assert ws_l.stamp == ws.stamp
    assert ws_l.score_for_method("Granger").f1_strict == pytest.approx(f1_before, abs=1e-12)
