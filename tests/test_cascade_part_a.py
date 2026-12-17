"""Tests for Cascade view — Part A (engine, filters, presets, workspace/ensemble/sweep, plots)."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

import cascade
from cascade import (
    CASCADE_PRESETS,
    CASCADE_PRESET_ORDER,
    TOO_LITTLE_DATA_WARNING,
    cascade_data_type,
    cascade_evidence_group,
    cascade_flow_label,
    default_cascade_config,
    make_cascade_runner,
    make_stage,
    reset_cascade_config_and_state,
    run_cascade,
    run_change_window_filter,
    run_hmm_time_filter,
    stages_from_config,
    validate_cascade,
)
from config import DEFAULT_PARAMS, METHOD_EVIDENCE_GROUP, SimSwitches, get_preset_switches
from ensemble import (
    collect_cached_stabilities,
    combine_ensemble,
    extract_method_stabilities_from_sweep,
    store_stage1_cache,
)
from methods import MethodResult
from methods.runner import run_method
from plots import (
    plot_cascade_funnel_chart,
    plot_cascade_stage_matrix,
    plot_cascade_time_windows,
)
from scoring import score_graph
from simulate import simulate
from sweep import run_sweep_engine
from workspace import (
    build_compare_scores,
    create_workspace,
    duplicate_workspace,
    load_workspaces,
    methods_run_in_any,
    save_workspaces,
)


def _sim(step: str, N: int = 800, seed: int = 42, **extra: Any):
    sw = get_preset_switches(step)
    d = sw.to_dict()
    d["N"] = N
    d["seed"] = seed
    d.update(extra)
    return simulate(SimSwitches(**d))


def test_stage_never_adds_dropped_link_real_and_adversarial(monkeypatch):
    """A stage can only remove links; it must never re-introduce a dropped link."""
    sim_res = _sim("2", N=1000, seed=42)
    stages = [
        make_stage("Granger", role="screen", alpha=0.05, params={"maxlags": 3}),
        make_stage("PCMCI+", role="confirm", alpha=0.30, params={"tau_max": 3}),
    ]
    res = run_cascade(sim_res, stages, split_data=True)
    assert res.status == "done"
    o1, o2 = res.stage_outcomes
    assert o2.pairs_out <= o1.pairs_out
    assert o2.candidates_out_lags <= o1.candidates_out_lags
    for i in range(len(res.variables)):
        for j in range(len(res.variables)):
            if o2.adj[i, j] == 1 or o2.undecided[i, j] == 1:
                assert o1.adj[i, j] == 1 or o1.undecided[i, j] == 1 or o1.undecided[j, i] == 1

    # Adversarial check: stage 2 claims EVERY edge, yet stage 1 only emitted (0 -> 1)
    vars_obs = list(sim_res.data_obs.columns)
    n = len(vars_obs)

    def _fake_run(method_name: str, sim_stage, interv_data=None, cfg_override=None):
        adj = np.zeros((n, n), dtype=int)
        und = np.zeros((n, n), dtype=int)
        if method_name == "Granger":
            adj[0, 1] = 1
            return MethodResult(name=method_name, variables=vars_obs, adj=adj, undecided=und, runtime_sec=0.01, status="done", lag_info={(vars_obs[0], vars_obs[1]): [1]})
        adj[:] = 1
        np.fill_diagonal(adj, 0)
        return MethodResult(name=method_name, variables=vars_obs, adj=adj, undecided=und, runtime_sec=0.01, status="done")

    monkeypatch.setattr(cascade, "run_method", _fake_run)
    adv_res = run_cascade(sim_res, [make_stage("Granger", role="screen"), make_stage("VAR-LiNGAM", role="confirm")], split_data=False)
    assert adv_res.status == "done"
    assert int(adv_res.adj.sum()) == 1
    assert adv_res.adj[0, 1] == 1
    assert adv_res.stage_outcomes[1].pairs_out == 1


def test_all_variables_reach_every_stage(monkeypatch):
    """Every stage receives ALL observed variables intact, even when only 1 edge survives."""
    sim_res = _sim("4", N=600, seed=42)
    expected_cols = list(sim_res.data_obs.columns)
    seen_cols: List[List[str]] = []

    def _spy_run(method_name: str, sim_stage, interv_data=None, cfg_override=None):
        seen_cols.append(list(sim_stage.data_obs.columns))
        n = len(expected_cols)
        adj = np.zeros((n, n), dtype=int)
        adj[0, 1] = 1
        return MethodResult(
            name=method_name,
            variables=list(sim_stage.data_obs.columns),
            adj=adj,
            undecided=np.zeros((n, n), dtype=int),
            runtime_sec=0.01,
            status="done",
            lag_info={(expected_cols[0], expected_cols[1]): [1]},
        )

    monkeypatch.setattr(cascade, "run_method", _spy_run)
    stages = [
        make_stage("Granger", role="screen"),
        make_stage("PCMCI+", role="screen"),
        make_stage("SINDy", role="confirm"),
    ]
    res = run_cascade(sim_res, stages, split_data=True)
    assert len(seen_cols) == 3
    for cols, out in zip(seen_cols, res.stage_outcomes):
        assert cols == expected_cols
        assert out.n_vars_passed == len(expected_cols)


def test_split_gives_disjoint_rows_and_preserves_time_filter_and_regimes():
    """With split ON, stage 1 and stage 2 receive disjoint rows (also after time filter and on F10)."""
    sim_res = _sim("2", N=1000, seed=42)
    stages_2 = [
        make_stage("Granger", role="screen", alpha=0.20, params={"maxlags": 2}),
        make_stage("SINDy", role="confirm", params={"threshold": 0.05, "tau_max": 2}),
    ]
    r_split = run_cascade(sim_res, stages_2, split_data=True)
    idx1 = set(r_split.stage_outcomes[0].row_indices.tolist())
    idx2 = set(r_split.stage_outcomes[1].row_indices.tolist())
    assert len(idx1) > 0 and len(idx2) > 0
    assert idx1.isdisjoint(idx2)
    assert idx1 | idx2 == set(range(1000))

    r_same = run_cascade(sim_res, stages_2, split_data=False)
    assert np.array_equal(r_same.stage_outcomes[0].row_indices, np.arange(1000))
    assert np.array_equal(r_same.stage_outcomes[1].row_indices, np.arange(1000))

    # Time filter + 2 links stages with split: disjoint AND subsets of selected windows
    stages_tf = [
        make_stage("HMM regimes", filter_type="time", params={"k_min": 2, "k_max": 2}),
        make_stage("Granger", role="screen", alpha=0.20, params={"maxlags": 2}),
        make_stage("SINDy", role="confirm", params={"threshold": 0.05, "tau_max": 2}),
    ]
    r_tf = run_cascade(sim_res, stages_tf, split_data=True)
    tf_set = set(r_tf.stage_outcomes[0].row_indices.tolist())
    s1_set = set(r_tf.stage_outcomes[1].row_indices.tolist())
    s2_set = set(r_tf.stage_outcomes[2].row_indices.tolist())
    assert s1_set.isdisjoint(s2_set)
    assert s1_set.issubset(tf_set) and s2_set.issubset(tf_set)
    assert s1_set | s2_set == tf_set

    # F10 ramp (switches at N//2) + ICP: stratified split keeps both regimes & stays disjoint
    sim_4d = _sim("4d", N=1000, seed=42)
    env = np.asarray(sim_4d.meta["environments"], dtype=int)
    r_icp = run_cascade(
        sim_4d,
        [
            make_stage("SINDy", role="screen", params={"threshold": 0.02, "tau_max": 2}),
            make_stage("ICP", role="confirm", alpha=0.05, params={"tau_max": 2}),
        ],
        split_data=True,
    )
    a1 = set(r_icp.stage_outcomes[0].row_indices.tolist())
    a2 = set(r_icp.stage_outcomes[1].row_indices.tolist())
    assert a1.isdisjoint(a2)
    icp_envs, icp_cnts = np.unique(env[r_icp.stage_outcomes[1].row_indices], return_counts=True)
    assert len(icp_envs) >= 2 and np.all(icp_cnts >= 30)


def test_one_stage_matches_method_alone():
    """A one-stage cascade produces the exact same graph as running that method alone."""
    sim_ts = _sim("2", N=1000, seed=42)
    for m_name, alpha, params, direct_ov in [
        ("Granger", 0.05, {"maxlags": 3}, {"alpha": 0.05, "maxlags": 3}),
        ("PCMCI+", 0.05, {"tau_max": 2}, {"pc_alpha": 0.05, "tau_max": 2}),
        ("SINDy", 0.05, {"threshold": 0.05, "tau_max": 2}, {"threshold": 0.05, "tau_max": 2}),
    ]:
        alone = run_method(m_name, sim_ts, cfg_override=direct_ov)
        for split_flag in (True, False):
            casc = run_cascade(sim_ts, [make_stage(m_name, role="confirm", alpha=alpha, params=params)], split_data=split_flag)
            assert np.array_equal(casc.adj, alone.adj), f"{m_name} split={split_flag} adj mismatch"
            assert np.array_equal(casc.undecided, alone.undecided), f"{m_name} split={split_flag} undec mismatch"

    sim_s1 = _sim("1", N=1000, seed=42)
    alone_pc = run_method("PC", sim_s1, cfg_override={"alpha": 0.05})
    casc_pc = run_cascade(sim_s1, [make_stage("PC", role="confirm", alpha=0.05)], split_data=True)
    assert np.array_equal(casc_pc.adj, alone_pc.adj)
    assert np.array_equal(casc_pc.undecided, alone_pc.undecided)


def test_cascade_scoring_uses_score_graph():
    """Cascade score must match scoring.score_graph() identically."""
    sim_res = _sim("2", N=1000, seed=42)
    res = run_cascade(
        sim_res,
        [
            make_stage("Granger", role="screen", alpha=0.20, params={"maxlags": 3}),
            make_stage("PCMCI+", role="confirm", alpha=0.05, params={"tau_max": 2}),
        ],
        split_data=True,
    )
    expected = score_graph(res.adj, res.truth, res.undecided)
    assert res.score == expected


def test_reset_restores_defaults_without_deleting_cache():
    """Reset restores default stages & clears only cascade widget keys; cached results stay intact."""
    ws = create_workspace(step_id="2", name="Test WS")
    ws.cascade_config = {
        "name": "Custom",
        "preset_key": None,
        "split_data": False,
        "stages": [make_stage("SINDy", role="confirm").to_dict()],
    }
    sentinel = object()
    ws.cascade_results["latest"] = sentinel
    state = {
        f"{ws.ws_id}_casc_split_data": False,
        f"{ws.ws_id}_casc_st_abc_alpha": 0.42,
        f"{ws.ws_id}_ens_tau_stab": 0.75,
        "other_ws_casc_split_data": False,
    }
    fresh = reset_cascade_config_and_state(ws, state)
    assert fresh["preset_key"] == DEFAULT_PARAMS["cascade_default_preset"]
    assert fresh["split_data"] is True
    assert len(fresh["stages"]) == 2
    assert f"{ws.ws_id}_casc_split_data" not in state
    assert f"{ws.ws_id}_casc_st_abc_alpha" not in state
    assert state[f"{ws.ws_id}_ens_tau_stab"] == 0.75
    assert state["other_ws_casc_split_data"] is False
    assert ws.cascade_results["latest"] is sentinel


def test_undecided_edges_pass_as_both_directions(monkeypatch):
    """Undecided edges from stage 1 pass downstream as BOTH directed candidates."""
    sim_res = _sim("1", N=300, seed=42)
    vars_obs = list(sim_res.data_obs.columns)
    n = len(vars_obs)
    received_cands: List[Any] = []

    def _fake_run(method_name: str, sim_stage, interv_data=None, cfg_override=None):
        received_cands.append((method_name, (cfg_override or {}).get("candidate_links")))
        adj = np.zeros((n, n), dtype=int)
        und = np.zeros((n, n), dtype=int)
        if method_name == "PC":
            und[0, 1] = 1
            und[1, 0] = 1
        else:
            adj[1, 0] = 1  # oriented reverse of (0, 1) — must survive!
        return MethodResult(name=method_name, variables=vars_obs, adj=adj, undecided=und, runtime_sec=0.01, status="done")

    monkeypatch.setattr(cascade, "run_method", _fake_run)
    res = run_cascade(sim_res, [make_stage("PC", role="screen"), make_stage("GES", role="confirm")], split_data=False)
    s2_cands = received_cands[1][1]
    assert (vars_obs[0], vars_obs[1], 0) in s2_cands
    assert (vars_obs[1], vars_obs[0], 0) in s2_cands
    assert res.stage_outcomes[0].pairs_out == 2
    assert res.adj[1, 0] == 1


def test_validation_warnings_and_no_speed_gain_note():
    """screen-after-confirm and looser-alpha-after-stricter warn, yet execution is still allowed."""
    bad = [
        make_stage("Granger", role="confirm", alpha=0.05),
        make_stage("VAR-LiNGAM", role="screen", alpha=0.20),
    ]
    warns = validate_cascade(bad)
    assert any("screen" in w.lower() and "confirm" in w.lower() for w in warns)
    assert any("looser" in w.lower() for w in warns)

    sim_res = _sim("2", N=600, seed=42)
    res = run_cascade(sim_res, bad, split_data=False)
    assert res.status == "done"
    assert res.stage_outcomes[1].speed_gain is False
    assert "no speed gain" in res.stage_outcomes[1].speed_note

    # Empty / time-only returns not_applicable
    res_empty = run_cascade(sim_res, [], split_data=False)
    assert res_empty.status == "not_applicable"
    res_tf_only = run_cascade(sim_res, [make_stage("HMM regimes", filter_type="time")], split_data=False)
    assert res_tf_only.status == "not_applicable"


def test_time_filters_and_short_data_warning():
    """HMM regimes, Change/fault windows (known & CUSUM), and <300 sample warning."""
    sim_res = _sim("2", N=600, seed=42)
    mask_h, info_h = run_hmm_time_filter(sim_res, k_min=2, k_max=3, seed=42)
    assert mask_h.shape == (600,) and mask_h.dtype == bool
    assert 2 <= info_h["chosen_k"] <= 3
    assert set(info_h["bic_by_k"].keys()) == {2, 3}
    assert len(info_h["states"]) == 600

    # CUSUM fallback when no known events
    mask_c, info_c = run_change_window_filter(sim_res, window_mode="cusum", cusum_thresh=6.0)
    assert mask_c.shape == (600,)
    assert "cusum" in info_c["source"].lower() or "CUSUM" in info_c["description"]

    # Known regime boundaries when regime_changes=True
    sim_reg = _sim("2", N=800, seed=42, regime_changes=True)
    mask_k, info_k = run_change_window_filter(sim_reg, window_mode="known", margin_before=20, margin_after=40)
    assert mask_k.sum() > 0
    assert len(info_k["change_points"]) >= 1

    # Too little data warning (< 300 rows)
    sim_short = _sim("2", N=200, seed=42)
    r_short = run_cascade(sim_short, [make_stage("Granger", role="confirm", params={"maxlags": 2})], split_data=False)
    assert TOO_LITTLE_DATA_WARNING in r_short.stage_outcomes[0].warnings


def test_all_five_presets_and_evidence_group():
    """All 5 preset cascades load cleanly and inherit evidence group from the LAST links stage."""
    assert len(CASCADE_PRESET_ORDER) == 5
    for pk in CASCADE_PRESET_ORDER:
        cfg = default_cascade_config(preset_key=pk)
        sts = stages_from_config(cfg)
        assert len(sts) >= 2
        assert cascade_flow_label(sts)
        assert cascade_data_type(sts) == "time series"
        last_links = [s for s in sts if s.filter_type == "links"][-1]
        assert cascade_evidence_group(sts) == METHOD_EVIDENCE_GROUP[last_links.method]

    # Static default
    cfg_s = default_cascade_config(is_static=True)
    assert cascade_data_type(cfg_s) == "i.i.d."
    assert cascade_evidence_group(cfg_s) == "Noise shape"


def test_native_restricted_methods_handle_empty_and_subset_candidates():
    """Native candidate-link filters return empty graph on empty set and stay inside subset."""
    sim_reg = _sim("2", N=600, seed=42, regime_changes=True)
    v = list(sim_reg.data_obs.columns)
    subset = {(v[0], v[1], 1)}

    for m_name, extra in [
        ("Granger", {"maxlags": 2, "alpha": 0.2}),
        ("PCMCI+", {"tau_max": 2, "pc_alpha": 0.2}),
        ("PCMCI", {"tau_max": 2, "pc_alpha": 0.2, "alpha_level": 0.2}),
        ("SINDy", {"tau_max": 2, "threshold": 0.02}),
        ("ICP", {"tau_max": 2, "alpha": 0.1}),
        ("CCM", {"max_samples": 250, "n_surrogates": 10, "convergence_delta": 0.0}),
    ]:
        r_emp = run_method(m_name, sim_reg, cfg_override={**extra, "candidate_links": set()})
        assert r_emp.status == "done"
        assert int(r_emp.adj.sum()) == 0 and int(r_emp.undecided.sum()) == 0

        r_sub = run_method(m_name, sim_reg, cfg_override={**extra, "candidate_links": subset})
        assert r_sub.status == "done"
        for i in range(len(v)):
            for j in range(len(v)):
                if r_sub.adj[i, j] == 1:
                    assert (v[i], v[j]) == (v[0], v[1]), f"{m_name} emitted unexpected {(v[i], v[j])}"


def test_workspace_save_load_compare_sweep_ensemble_and_plots(tmp_path: Path):
    """End-to-end integration: Save/Load, Duplicate, Compare, Sweep, Ensemble group-aware, Plots."""
    ws1 = create_workspace(step_id="2", name="WS A")
    sw1 = get_preset_switches("2")
    ws1.update_switches(SimSwitches(**{**sw1.to_dict(), "N": 600, "seed": 42}))
    ws1.sim_result = simulate(ws1.switches)
    ws1.sim_signature = ws1.switches.signature()
    ws1.cascade_config = {
        "name": "G→P+",
        "preset_key": None,
        "split_data": True,
        "stages": [
            make_stage("Granger", role="screen", alpha=0.20, params={"maxlags": 2}).to_dict(),
            make_stage("PCMCI+", role="confirm", alpha=0.05, params={"tau_max": 2}).to_dict(),
        ],
    }
    res1 = run_cascade(
        ws1.sim_result,
        stages_from_config(ws1.cascade_config),
        split_data=True,
        include_comparison=True,
    )
    ws1.cascade_results["latest"] = res1
    assert res1.comparison_df is not None and len(res1.comparison_df) == 5

    # Plots render cleanly
    fig_f = plot_cascade_funnel_chart(res1.stage_outcomes, has_truth=True)
    assert len(fig_f.data) >= 1
    fig_m = plot_cascade_stage_matrix(res1.stage_outcomes[1], res1.truth, ws1.switches, res1.lost_true_by_stage)
    assert len(fig_m.data) >= 1
    _, tf_info = run_hmm_time_filter(ws1.sim_result, k_min=2, k_max=2, seed=42)
    tf_info["full_mask"] = tf_info["mask"]
    tf_info["full_windows"] = tf_info["windows"]
    fig_t = plot_cascade_time_windows(ws1.sim_result.data_obs, tf_info)
    assert len(fig_t.data) >= 1

    # Duplicate copies cascade_config, NOT cascade_results
    ws_dup = duplicate_workspace(ws1, [ws1.name])
    assert ws_dup.cascade_config["name"] == "G→P+"
    assert ws_dup.cascade_results == {}

    # Save & Load preserves cascade_config and cascade_results F1
    save_dir = save_workspaces([ws1], "casc_bundle", base_dir=tmp_path)
    loaded = load_workspaces(save_dir, {})
    assert len(loaded) == 1
    ws_loaded = loaded[0]
    assert ws_loaded.cascade_config["name"] == "G→P+"
    assert ws_loaded.get_comparable_result("Cascade") is not None
    assert ws_loaded.cascade_results["latest"].score.f1_strict == pytest.approx(res1.score.f1_strict)

    # Compare includes Cascade
    assert "Cascade" in methods_run_in_any([ws1, ws_dup])
    long_df, wide_df = build_compare_scores([ws1, ws_dup])
    assert any("Cascade" in str(x) for x in long_df["method"].tolist())
    assert not wide_df.empty

    # Sweep + Ensemble group-aware inheritance (Granger→PCMCI+ is in Conditional independence, same as PCMCI+)
    runner = make_cascade_runner(ws1.cascade_config, has_truth=True)
    sw_res = run_sweep_engine(
        ws1.switches,
        ["PCMCI+", "Cascade"],
        None,
        [None],
        [42, 43],
        custom_runners={"Cascade": runner},
        include_baselines=False,
    )
    assert len(sw_res.table) == 4
    gmap = {"Cascade": cascade_evidence_group(ws1.cascade_config)}
    assert gmap["Cascade"] == "Conditional independence"
    stabs = extract_method_stabilities_from_sweep(sw_res, group_map=gmap)
    assert stabs["Cascade"].evidence_group == "Conditional independence"
    ens = combine_ensemble(stabs, ws1.current_truth(), tau_stab=0.5, group_aware=True, group_map=gmap)
    assert ens.n_active_groups == 1
    assert ens.active_groups == ["Conditional independence"]

    # Ensemble Stage 1 cache invalidates when cascade_config changes
    store_stage1_cache(ws1, stabs, "seeds", [42, 43], 25)
    c_hit, c_miss = collect_cached_stabilities(ws1, ["Cascade"], "seeds", [42, 43], 25)
    assert "Cascade" in c_hit and not c_miss
    ws1.cascade_config = copy.deepcopy(ws1.cascade_config)
    ws1.cascade_config["split_data"] = False
    c_hit2, c_miss2 = collect_cached_stabilities(ws1, ["Cascade"], "seeds", [42, 43], 25)
    assert "Cascade" in c_miss2

    # clear_results wipes cascade_results but keeps cascade_config
    ws1.clear_results()
    assert ws1.cascade_results == {}
    assert ws1.cascade_config["name"] == "G→P+"
