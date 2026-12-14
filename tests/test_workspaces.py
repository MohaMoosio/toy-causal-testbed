"""Tests for Part A (Workspaces & Compare) and Part B (Reproducibility Stamps)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import SimSwitches, method_label
from methods.runner import run_method
from plots import (
    export_adjacency_grid_png_bytes,
    export_compare_matrices_png_bytes,
    plot_adjacency_matrix,
    plot_compare_scores_bar,
    plot_compare_variable_timeseries,
    plot_network_view,
    plot_not_run_placeholder,
    plot_workspace_diff_matrix,
)
from scoring import build_full_status_matrix, score_graph
from simulate import simulate
from stamp import (
    dataframe_to_stamped_csv,
    format_compare_stamp_one_line,
    format_stamp_one_line,
)
from workspace import (
    build_compare_scores,
    build_settings_diff_table,
    compute_two_workspace_diff,
    create_workspace,
    delete_workspace,
    duplicate_workspace,
    list_saved_workspace_sets,
    load_workspaces,
    methods_run_in_any,
    rename_workspace,
    save_workspaces,
)


def _sim_and_run(ws, method_name: str = "Granger") -> None:
    sim_res = simulate(ws.switches)
    ws.set_simulation(sim_res)
    res = run_method(method_name, sim_res)
    ws.method_results[method_name] = res
    ws.refresh_stamp()


def test_three_workspaces_independent_data_and_results():
    ws_a = create_workspace(step_id="2", name="WS Step 2", N=400, seed=42)
    ws_b = create_workspace(step_id="4", name="WS Step 4", N=400, seed=43)
    ws_c = create_workspace(step_id="8", name="WS Step 8", N=400, seed=44)

    _sim_and_run(ws_a, "Granger")
    _sim_and_run(ws_b, "Granger")
    _sim_and_run(ws_c, "Granger")

    store = {w.ws_id: w for w in (ws_a, ws_b, ws_c)}
    # Switching between them exposes each workspace's exact truth, data, and scores
    assert store[ws_a.ws_id].switches.step_id == "2"
    assert store[ws_b.ws_id].switches.step_id == "4"
    assert store[ws_c.ws_id].switches.step_id == "8"
    assert len(store[ws_a.ws_id].sim_result.truth.variables) == 6
    assert len(store[ws_c.ws_id].sim_result.truth.variables) == 10
    assert not store[ws_a.ws_id].sim_result.data_obs.equals(store[ws_b.ws_id].sim_result.data_obs)
    assert store[ws_a.ws_id].status_label() == "1 method run"
    assert store[ws_b.ws_id].score_for_method("Granger") is not None
    assert store[ws_c.ws_id].score_for_method("Granger") is not None


def test_changing_setting_clears_only_that_workspace():
    ws_a = create_workspace(step_id="4", name="A", N=400, seed=42)
    ws_b = create_workspace(step_id="4", name="B", N=400, seed=42)
    _sim_and_run(ws_a, "Granger")
    _sim_and_run(ws_b, "Granger")

    # Change Kp in A only
    sw_a_new = SimSwitches(**{**ws_a.switches.to_dict(), "Kp": 0.2})
    changed = ws_a.update_switches(sw_a_new)
    assert changed is True
    assert ws_a.sim_result is None
    assert ws_a.method_results == {}
    assert ws_a.settings_changed_notice is True
    assert ws_a.status_label() == "empty"

    # B must remain completely untouched
    assert ws_b.data_is_fresh() is True
    assert "Granger" in ws_b.method_results
    assert ws_b.score_for_method("Granger") is not None
    assert ws_b.status_label() == "1 method run"


def test_duplicate_copies_settings_only_not_results():
    ws = create_workspace(step_id="4", name="Step 4 base", Kp=0.25, N=400)
    _sim_and_run(ws, "Granger")
    assert ws.data_is_fresh()
    assert len(ws.method_results) == 1

    dup = duplicate_workspace(ws, existing_names=[ws.name])
    assert dup.ws_id != ws.ws_id
    assert dup.name == "Step 4 base (copy)"
    assert dup.switches.to_dict() == ws.switches.to_dict()
    assert dup.sim_result is None
    assert dup.method_results == {}
    assert dup.status_label() == "empty"


def test_delete_workspace_and_last_workspace_fallback():
    ws1 = create_workspace(step_id="2", name="One")
    ws2 = create_workspace(step_id="4", name="Two")
    store = {ws1.ws_id: ws1, ws2.ws_id: ws2}

    next_id = delete_workspace(store, ws1.ws_id)
    assert ws1.ws_id not in store
    assert list(store.keys()) == [ws2.ws_id]
    assert next_id == ws2.ws_id

    # Deleting the last workspace leaves one fresh empty workspace
    fallback_id = delete_workspace(store, ws2.ws_id)
    assert len(store) == 1
    assert fallback_id in store
    assert fallback_id != ws2.ws_id
    assert store[fallback_id].status_label() == "empty"


def test_rename_workspace_deduplicates():
    ws1 = create_workspace(step_id="2", name="Alpha")
    ws2 = create_workspace(step_id="4", name="Beta")
    store = {ws1.ws_id: ws1, ws2.ws_id: ws2}
    final = rename_workspace(store, ws2.ws_id, "Alpha")
    assert final == "Alpha (2)"
    assert ws2.name == "Alpha (2)"
    assert ws2.stamp["workspace_name"] == "Alpha (2)"


def test_save_and_load_preserves_settings_f1_and_stamp(tmp_path: Path):
    ws1 = create_workspace(step_id="4", name="Step 4 Kp=0.4", N=400, seed=42, Kp=0.4)
    ws2 = create_workspace(step_id="4", name="Step 4 Kp=0.2", N=400, seed=42, Kp=0.2)
    _sim_and_run(ws1, "Granger")
    _sim_and_run(ws2, "Granger")

    f1_orig_1 = ws1.score_for_method("Granger").f1_strict
    f1_orig_2 = ws2.score_for_method("Granger").f1_strict
    stamp_orig_1 = dict(ws1.stamp)

    saved_dir = save_workspaces([ws1, ws2], set_name="unit_test", base_dir=tmp_path)
    assert (saved_dir / "manifest.json").is_file()

    sets = list_saved_workspace_sets(base_dir=tmp_path)
    assert len(sets) == 1
    assert sets[0]["n_workspaces"] == 2

    # Check stamp.json written on disk for each workspace
    stamp_files = list(saved_dir.glob("*/stamp.json"))
    assert len(stamp_files) == 2
    disk_stamp = json.loads(stamp_files[0].read_text(encoding="utf-8"))
    assert disk_stamp["git"]["commit"] == stamp_orig_1["git"]["commit"]
    assert disk_stamp["settings"] == ws1.switches.to_dict()

    # Load into a dict that ALREADY has ws1 open -> must NOT overwrite and must rename on clash
    open_store = {ws1.ws_id: ws1}
    loaded = load_workspaces(saved_dir, existing_workspaces=open_store)
    assert len(loaded) == 2
    assert loaded[0].name == "Step 4 Kp=0.4 (2)"  # renamed on clash
    assert loaded[1].name == "Step 4 Kp=0.2"      # no clash
    assert loaded[0].switches.to_dict() == ws1.switches.to_dict()
    assert loaded[1].switches.to_dict() == ws2.switches.to_dict()
    assert loaded[0].score_for_method("Granger").f1_strict == pytest.approx(f1_orig_1)
    assert loaded[1].score_for_method("Granger").f1_strict == pytest.approx(f1_orig_2)
    # Part B: stamp preserved identically
    assert loaded[0].stamp == stamp_orig_1


@pytest.mark.parametrize("n_ws", [2, 3, 5])
def test_compare_renders_for_2_3_and_5_workspaces(n_ws: int):
    presets = ["4", "4", "8", "2", "3b"]
    kps = [0.4, 0.2, 0.4, 0.4, 0.4]
    wss = []
    for i in range(n_ws):
        w = create_workspace(
            step_id=presets[i],
            name=f"WS {i + 1} (Step {presets[i]})",
            N=400,
            seed=42,
            Kp=kps[i],
        )
        # Leave last workspace without PCMCI+ in 5-ws case to test 'not run' placeholder
        _sim_and_run(w, "Granger")
        if i < 2:
            res_p = run_method("PCMCI+", w.sim_result)
            w.method_results["PCMCI+"] = res_p
        wss.append(w)

    # 1. Settings diff table
    diff_df, diff_labels = build_settings_diff_table(wss, show_all=False)
    assert not diff_df.empty
    assert len(diff_labels) >= 1

    # 2. Methods & scores
    avail = methods_run_in_any(wss)
    assert "Granger" in avail
    long_df, wide_df = build_compare_scores(wss, include_baselines=True)
    assert not long_df.empty
    assert "Baseline: all" in long_df["method"].values
    assert "Baseline: empty" in long_df["method"].values
    assert len(wide_df) >= 3

    for metric in ("f1_strict", "f1_lenient", "shd"):
        fig_bar = plot_compare_scores_bar(long_df, metric=metric)
        assert len(fig_bar.data) == n_ws

    # 3. Side-by-side matrices, network view, and 'not run' placeholder
    for w in wss:
        tg = w.current_truth()
        t_st = build_full_status_matrix(tg, is_truth_matrix=True)
        fig_t = plot_adjacency_matrix(tg, t_st, w.switches, f"{w.name} — Truth")
        assert len(fig_t.data) == 1
        fig_n = plot_network_view(tg, t_st, w.switches, f"{w.name} — Truth")
        assert len(fig_n.data) > 0
        if "PCMCI+" not in w.method_results:
            fig_nr = plot_not_run_placeholder(w.name, method_label("PCMCI+"))
            assert len(fig_nr.layout.annotations) >= 1

    # 4. Data comparison
    fig_ts = plot_compare_variable_timeseries(wss, "T", max_points=200)
    assert len(fig_ts.data) == n_ws

    # 5. Two-workspace diff matrix + PNG & CSV exports with reproducibility stamp (Part B)
    diff_info = compute_two_workspace_diff(wss[0], wss[1], "Granger") if n_ws == 2 else None
    if diff_info is not None:
        assert diff_info["ready"] is True
        fig_diff = plot_workspace_diff_matrix(diff_info)
        assert len(fig_diff.data) == 1

    stamp_line = format_compare_stamp_one_line([w.stamp for w in wss])
    png_bytes = export_compare_matrices_png_bytes(
        wss, "Granger", method_label("Granger"), stamp_line=stamp_line, diff_info=diff_info
    )
    assert png_bytes.startswith(b"\x89PNG")
    # PNG metadata tEXt chunk contains the reproducibility stamp
    assert stamp_line.encode("latin-1", errors="ignore") in png_bytes

    csv_bytes = dataframe_to_stamped_csv(long_df, stamp_line)
    first_line = csv_bytes.decode("utf-8").splitlines()[0]
    assert first_line.startswith("# ") and stamp_line in first_line


def test_single_workspace_png_export_contains_stamp():
    ws = create_workspace(step_id="2", name="Stamped Step 2", N=400, seed=42)
    _sim_and_run(ws, "Granger")
    stamp_line = format_stamp_one_line(ws.stamp)
    assert "Step 2" in stamp_line
    assert "seed=42" in stamp_line
    assert "git=" in stamp_line

    tg = ws.sim_result.truth
    res = ws.method_results["Granger"]
    panels = [
        ("Truth", build_full_status_matrix(tg, is_truth_matrix=True), "5 direct edges"),
        ("Granger [time series]", build_full_status_matrix(tg, res.adj, res.undecided), "test"),
    ]
    png_bytes = export_adjacency_grid_png_bytes(tg, panels, "Stamped Export", stamp_line=stamp_line)
    assert png_bytes.startswith(b"\x89PNG")
    assert stamp_line.encode("latin-1", errors="ignore") in png_bytes
