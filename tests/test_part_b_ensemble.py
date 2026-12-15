"""Tests for Part B — Two-stage Ensemble view (stability + group-aware voting)."""
from __future__ import annotations

import numpy as np
import pytest

from config import DEFAULT_PARAMS, METHOD_EVIDENCE_GROUP, SimSwitches, get_preset_switches
from ensemble import (
    MethodStabilityData,
    append_ensemble_to_sweep,
    collect_cached_stabilities,
    combine_ensemble,
    compute_auto_weights,
    extract_verify_and_intervention_support,
    reset_ensemble_widget_state,
    store_stage1_cache,
)
from methods.var_methods import run_granger_var
from methods import MethodResult
from plots import plot_ensemble_f1_vs_k, plot_ensemble_matrix
from scoring import score_graph
from simulate import simulate
from sweep import run_sweep_engine
from truth import true_graph
from workspace import (
    build_compare_scores,
    compute_two_workspace_diff,
    create_workspace,
    load_workspaces,
    methods_run_in_any,
    save_workspaces,
)


def _toy_truth_step2():
    return true_graph(get_preset_switches("2"))


def _make_stab(
    method: str,
    variables: list[str],
    edges_dir: dict[tuple[str, str], float],
    edges_undec: dict[tuple[str, str], float] | None = None,
    n_runs: int = 20,
    group: str | None = None,
) -> MethodStabilityData:
    n = len(variables)
    idx = {v: i for i, v in enumerate(variables)}
    fd = np.zeros((n, n), dtype=float)
    fu = np.zeros((n, n), dtype=float)
    for (u, v), f in edges_dir.items():
        fd[idx[u], idx[v]] = f
    for (u, v), f in (edges_undec or {}).items():
        fu[idx[u], idx[v]] = f
    return MethodStabilityData(
        method=method,
        evidence_group=group if group is not None else METHOD_EVIDENCE_GROUP.get(method),
        variables=variables,
        n_runs=n_runs,
        freq_dir=fd,
        freq_undec=fu,
        mean_f1_strict=0.70,
        mean_f1_lenient=0.80,
        mean_shd=3.0,
    )


def test_vote_counts_match_handmade_3_methods_2_groups() -> None:
    """Hand-made check: 3 methods across 2 groups with known Stage 1 frequencies."""
    truth = _toy_truth_step2()
    obs = truth.observed_vars
    idx = {v: i for i, v in enumerate(obs)}

    # Group 1 ('Conditional independence'): PCMCI and PCMCI+
    # Group 2 ('Prediction'): Granger
    stabs = {
        "PCMCI": _make_stab(
            "PCMCI",
            obs,
            {
                ("v_ref", "v"): 0.90,  # >= 0.6 -> keeps
                ("v", "T"): 0.80,      # >= 0.6 -> keeps
                ("u", "w"): 0.50,      # <  0.6 -> dropped
            },
        ),
        "PCMCI+": _make_stab(
            "PCMCI+",
            obs,
            {
                ("v_ref", "v"): 0.85,  # >= 0.6 -> same group as PCMCI (still 1 vote!)
                ("w", "T"): 0.70,      # >= 0.6 -> CI group votes via 'any'
            },
        ),
        "Granger": _make_stab(
            "Granger",
            obs,
            {
                ("v_ref", "v"): 0.95,  # >= 0.6 -> Prediction votes (total 2/2 groups!)
                ("v", "T"): 0.75,      # >= 0.6 -> total 2/2 groups!
                ("u", "w"): 0.80,      # >= 0.6 -> only 1/2 groups (PCMCI was 0.50 < 0.6)
            },
        ),
    }

    res = combine_ensemble(
        stabs,
        truth,
        tau_stab=0.60,
        rule="at_least_k",
        k_groups=2,
        group_aware=True,
        group_agg="any",
    )

    assert res.n_active_groups == 2
    assert res.dir_group_count[idx["v_ref"], idx["v"]] == 2
    assert res.dir_group_count[idx["v"], idx["T"]] == 2
    assert res.dir_group_count[idx["w"], idx["T"]] == 1
    assert res.dir_group_count[idx["u"], idx["w"]] == 1

    # At k = 2, exactly v_ref -> v and v -> T survive
    assert res.adj[idx["v_ref"], idx["v"]] == 1
    assert res.adj[idx["v"], idx["T"]] == 1
    assert res.adj[idx["w"], idx["T"]] == 0
    assert res.adj[idx["u"], idx["w"]] == 0
    assert int(res.adj.sum()) == 2

    # With majority inside group, w -> T (only 1 of 2 CI members) drops to 0 votes
    res_maj = combine_ensemble(
        stabs,
        truth,
        tau_stab=0.60,
        rule="union",
        group_aware=True,
        group_agg="majority",
    )
    assert res_maj.dir_group_count[idx["v_ref"], idx["v"]] == 2  # both PCMCI & PCMCI+ + Granger
    assert res_maj.dir_group_count[idx["w"], idx["T"]] == 0      # 1/2 is not > 50%
    assert res_maj.dir_group_count[idx["v"], idx["T"]] == 1      # only Granger (CI has 1/2)


def test_group_aware_adding_same_group_relative_does_not_change_votes() -> None:
    """Group-aware mode: adding a close relative in the same group does not change any vote.

    Verifies:
      1. Canonical groups: adding FCI next to PC (both Conditional independence) and
         PCMCI+ next to PCMCI (both Conditional independence) leaves vote counts identical.
      2. Explicit MEC group: grouping GES next to PC leaves all vote counts identical,
         while disabling group_aware doubles the vote counts.
    """
    truth = true_graph(get_preset_switches("1"))
    obs = truth.observed_vars
    edges = {("v", "T"): 0.90, ("w", "T"): 0.85, ("T", "y"): 0.80}
    lingam_edges = {("v_ref", "v"): 0.90, ("v", "T"): 0.90}

    # 1. Canonical Conditional independence group: PC alone vs PC + FCI
    stabs_pc = {
        "PC": _make_stab("PC", obs, edges),
        "DirectLiNGAM": _make_stab("DirectLiNGAM", obs, lingam_edges),
    }
    stabs_pc_fci = {
        **stabs_pc,
        "FCI": _make_stab("FCI", obs, edges),
    }
    r1 = combine_ensemble(stabs_pc, truth, tau_stab=0.60, k_groups=2, group_aware=True)
    r2 = combine_ensemble(stabs_pc_fci, truth, tau_stab=0.60, k_groups=2, group_aware=True)
    assert r1.n_active_groups == r2.n_active_groups == 2
    assert np.array_equal(r1.dir_group_count, r2.dir_group_count)
    assert np.array_equal(r1.adj, r2.adj)

    # 2. Grouping GES next to PC (same MEC group) does not change any vote
    mec_map = {"PC": "MEC (PC/GES)", "GES": "MEC (PC/GES)", "DirectLiNGAM": "Noise shape"}
    stabs_pc_ges = {
        **stabs_pc,
        "GES": _make_stab("GES", obs, edges, group="MEC (PC/GES)"),
    }
    rg1 = combine_ensemble(stabs_pc, truth, tau_stab=0.60, k_groups=2, group_aware=True, group_map=mec_map)
    rg2 = combine_ensemble(stabs_pc_ges, truth, tau_stab=0.60, k_groups=2, group_aware=True, group_map=mec_map)
    assert rg1.n_active_groups == rg2.n_active_groups == 2
    assert np.array_equal(rg1.dir_group_count, rg2.dir_group_count)
    assert np.array_equal(rg1.adj, rg2.adj)

    # Disabling group_aware DOES double-count GES next to PC
    rg_flat = combine_ensemble(stabs_pc_ges, truth, tau_stab=0.60, k_groups=2, group_aware=False, group_map=mec_map)
    assert rg_flat.n_active_groups == 3
    idx = {v: i for i, v in enumerate(obs)}
    assert rg_flat.dir_group_count[idx["w"], idx["T"]] == 2
    assert rg2.dir_group_count[idx["w"], idx["T"]] == 1


def test_direction_conflicts_and_undirected_evidence_produce_undecided() -> None:
    """Tied A->B vs B->A votes and undirected/circle-only evidence become undecided (not dropped)."""
    truth = _toy_truth_step2()
    obs = truth.observed_vars
    idx = {v: i for i, v in enumerate(obs)}

    stabs = {
        # Group 1: CI votes T -> y directed, and v o-o w undecided
        "PCMCI": _make_stab(
            "PCMCI",
            obs,
            edges_dir={("T", "y"): 0.90, ("v_ref", "v"): 0.90},
            edges_undec={("v", "w"): 0.85, ("w", "v"): 0.85},
        ),
        # Group 2: Prediction votes y -> T (opposite direction!) and v_ref -> v (agrees)
        "Granger": _make_stab(
            "Granger",
            obs,
            edges_dir={("y", "T"): 0.85, ("v_ref", "v"): 0.90},
            edges_undec={("v", "w"): 0.80, ("w", "v"): 0.80},
        ),
    }

    res = combine_ensemble(stabs, truth, tau_stab=0.60, rule="at_least_k", k_groups=2, group_aware=True)

    # Agreed direction: v_ref -> v is directed
    assert res.adj[idx["v_ref"], idx["v"]] == 1
    assert res.undecided[idx["v_ref"], idx["v"]] == 0

    # Direction tie (1 vote T->y vs 1 vote y->T): must be UNDECIDED, not dropped
    assert res.adj[idx["T"], idx["y"]] == 0
    assert res.adj[idx["y"], idx["T"]] == 0
    assert res.undecided[idx["T"], idx["y"]] == 1
    assert res.undecided[idx["y"], idx["T"]] == 1

    # Undirected-only evidence (2 groups on v o-o w): must be UNDECIDED
    assert res.adj[idx["v"], idx["w"]] == 0
    assert res.undecided[idx["v"], idx["w"]] == 1
    assert res.undecided[idx["w"], idx["v"]] == 1


def test_ensemble_scoring_matches_single_method_score_graph() -> None:
    """EnsembleResult.score must match scoring.score_graph(adj, truth, undecided) identically."""
    truth = _toy_truth_step2()
    obs = truth.observed_vars
    stabs = {
        "Granger": _make_stab("Granger", obs, {("v_ref", "v"): 1.0, ("u", "w"): 1.0, ("v", "T"): 0.9, ("v_ref", "T"): 0.8}),
        "PCMCI": _make_stab("PCMCI", obs, {("v_ref", "v"): 1.0, ("u", "w"): 1.0, ("v", "T"): 0.9, ("T", "y"): 0.9}),
        "SINDy": _make_stab("SINDy", obs, {("v_ref", "v"): 1.0, ("u", "w"): 1.0, ("T", "y"): 0.85, ("y", "T"): 0.85}),
    }

    res = combine_ensemble(stabs, truth, tau_stab=0.60, rule="at_least_k", k_groups=2)
    direct_score = score_graph(res.adj, truth, res.undecided)
    assert res.score is not None
    assert res.score.to_dict() == direct_score.to_dict()
    assert res.f1_vs_k_df["k"].tolist() == [1, 2, 3]
    row_k2 = res.f1_vs_k_df[res.f1_vs_k_df["k"] == 2].iloc[0]
    assert pytest.approx(row_k2["f1_strict"]) == direct_score.f1_strict


def test_pipeline_rule_and_support_flags() -> None:
    """Pipeline: Granger proposes -> CI/noise-shape confirms -> majority direction -> Verify/Interv flags."""
    truth = _toy_truth_step2()
    obs = truth.observed_vars
    idx = {v: i for i, v in enumerate(obs)}

    stabs = {
        # Granger proposes (v_ref, v), (v, T), and false pair (v_ref, w)
        "Granger": _make_stab("Granger", obs, {("v_ref", "v"): 0.9, ("v", "T"): 0.9, ("v_ref", "w"): 0.8}),
        # PCMCI confirms (v_ref, v) and (v, T), and also proposes (T, y) which Granger did NOT propose
        "PCMCI": _make_stab("PCMCI", obs, {("v_ref", "v"): 0.9, ("v", "T"): 0.9, ("T", "y"): 0.9}),
        # Event study supports v_ref -> v
        "Event study (placebo)": _make_stab("Event study (placebo)", obs, {("v_ref", "v"): 0.95}),
    }
    flags = extract_verify_and_intervention_support(obs, method_stabilities=stabs, tau_stab=0.60)
    res = combine_ensemble(stabs, truth, tau_stab=0.60, rule="pipeline", support_flags=flags)

    # Confirmed & proposed: v_ref -> v and v -> T
    assert res.adj[idx["v_ref"], idx["v"]] == 1
    assert res.adj[idx["v"], idx["T"]] == 1
    # Granger-only (not confirmed by CI/noise-shape): v_ref -> w dropped
    assert res.adj[idx["v_ref"], idx["w"]] == 0
    # CI-only (not proposed by Granger): T -> y dropped by Pipeline
    assert res.adj[idx["T"], idx["y"]] == 0
    # Intervention flag recorded on v_ref -> v
    assert any("Interventions" in s for s in res.support_flags.get((idx["v_ref"], idx["v"]), []))


def test_auto_weights_assumption_checks() -> None:
    """Auto weights lowers LiNGAM on Gaussian data, keeps it on Laplace, zeroes ICP without regimes, and flags 4e-nonlin."""
    sim_g = simulate(get_preset_switches("1"))
    aw_g = compute_auto_weights(sim_g, ["PC", "DirectLiNGAM", "ICP"])
    assert aw_g["PC"].multiplier == 1.0
    assert aw_g["DirectLiNGAM"].multiplier == pytest.approx(0.3)
    assert aw_g["ICP"].multiplier == 0.0

    sim_l = simulate(SimSwitches(**{**get_preset_switches("1").to_dict(), "noise_type": "laplace"}))
    aw_l = compute_auto_weights(sim_l, ["DirectLiNGAM"])
    assert aw_l["DirectLiNGAM"].multiplier == 1.0

    sim_nl = simulate(get_preset_switches("4e-nonlin"))
    aw_nl = compute_auto_weights(sim_nl, ["Granger", "PCMCI-nonlinear", "ICP"])
    assert aw_nl["Granger"].multiplier == pytest.approx(0.6)
    assert aw_nl["PCMCI-nonlinear"].multiplier == 1.0
    assert aw_nl["ICP"].multiplier == 0.0


def test_ensemble_compare_save_load_sweep_and_plots(tmp_path) -> None:
    """End-to-end check: cache reuse, Compare row, Save/Load, Sweep Ensemble option, and Plotly figures."""
    sw2 = get_preset_switches("2", N=400)
    ws_a = create_workspace(step_id="2", name="Step 2 A", N=400)
    ws_b = create_workspace(step_id="4", name="Step 4 B", N=400)

    # Run a tiny 3-seed Stability sweep on ws_a and verify Stage 1 cache reuse
    seeds = [42, 43, 44]
    sw_res = run_sweep_engine(
        sw2,
        ["Granger", "SINDy"],
        param_key=None,
        values=[None],
        seeds=seeds,
        include_baselines=False,
    )
    ws_a.stability_results["latest"] = sw_res
    cached, missing = collect_cached_stabilities(ws_a, ["Granger", "SINDy", "DYNOTEARS"], "seeds", seeds, 25)
    assert set(cached.keys()) == {"Granger", "SINDy"}
    assert missing == ["DYNOTEARS"]
    store_stage1_cache(ws_a, cached, "seeds", seeds, 25)

    ens_a = combine_ensemble(cached, sw_res.truth, tau_stab=0.60, k_groups=2, n_seeds=3)
    ws_a.ensemble_results["latest"] = ens_a

    # Same for ws_b
    sw4 = get_preset_switches("4", N=400)
    sw_res_b = run_sweep_engine(
        sw4,
        ["Granger", "SINDy"],
        param_key=None,
        values=[None],
        seeds=seeds,
        include_baselines=False,
    )
    ws_b.stability_results["latest"] = sw_res_b
    cached_b, _ = collect_cached_stabilities(ws_b, ["Granger", "SINDy"], "seeds", seeds, 25)
    ens_b = combine_ensemble(cached_b, sw_res_b.truth, tau_stab=0.60, k_groups=2, n_seeds=3)
    ws_b.ensemble_results["latest"] = ens_b

    # Compare includes Ensemble row & diff matrix
    assert "Ensemble" in methods_run_in_any([ws_a, ws_b])
    long_df, wide_df = build_compare_scores([ws_a, ws_b], include_baselines=True)
    assert "Ensemble" in set(long_df["method"])
    assert "Ensemble" in set(wide_df["Method"])
    diff_info = compute_two_workspace_diff(ws_a, ws_b, "Ensemble")
    assert diff_info["ready"] is True

    # Save & Load preserves Ensemble results
    saved_dir = save_workspaces([ws_a, ws_b], set_name="ens_test", base_dir=tmp_path)
    loaded = load_workspaces(saved_dir)
    assert len(loaded) == 2
    assert loaded[0].get_comparable_result("Ensemble") is not None
    assert np.array_equal(loaded[0].get_comparable_result("Ensemble").adj, ens_a.adj)

    # Sweep integration appends Ensemble cleanly
    sw_param = run_sweep_engine(
        sw2,
        ["Granger", "SINDy"],
        param_key="max_lag",
        values=[1, 2],
        seeds=[42, 43, 44],
        include_baselines=True,
    )
    sw_with_ens = append_ensemble_to_sweep(sw_param, tau_stab=0.60, k_groups=2)
    assert "Ensemble" in sw_with_ens.methods
    assert "Ensemble" in set(sw_with_ens.table["method"])

    # Plots render cleanly (with & without truth)
    fig_m = plot_ensemble_matrix(ens_a)
    fig_k = plot_ensemble_f1_vs_k(ens_a.f1_vs_k_df, ens_a.k_groups, has_truth=True)
    assert len(fig_m.data) >= 1
    assert len(fig_k.data) >= 2
    ens_notruth = combine_ensemble(cached, sw_res.truth, has_truth=False)
    fig_m_nt = plot_ensemble_matrix(ens_notruth)
    fig_k_nt = plot_ensemble_f1_vs_k(ens_notruth.f1_vs_k_df, ens_notruth.k_groups, has_truth=False)
    assert len(fig_m_nt.data) >= 1
    assert len(fig_k_nt.data) >= 1


def test_majority_groups_default_rule_and_fair_baseline_row() -> None:
    """Default rule is majority_groups (k = ceil(G / 2)), and comparison_df includes fair Stage 1 baseline."""
    assert DEFAULT_PARAMS["ensemble_default_rule"] == "majority_groups"
    truth = _toy_truth_step2()
    obs = truth.observed_vars
    idx = {v: i for i, v in enumerate(obs)}

    # 3 groups: ceil(3/2) = 2
    stabs3 = {
        "Granger": _make_stab("Granger", obs, {("v_ref", "v"): 1.0, ("v", "T"): 1.0}),
        "PCMCI": _make_stab("PCMCI", obs, {("v_ref", "v"): 1.0, ("u", "w"): 1.0}),
        "SINDy": _make_stab("SINDy", obs, {("u", "w"): 1.0, ("w", "T"): 1.0}),
    }
    res3 = combine_ensemble(stabs3, truth, tau_stab=0.60, rule="majority_groups")
    assert res3.n_active_groups == 3
    assert res3.k_groups == 2
    assert res3.adj[idx["v_ref"], idx["v"]] == 1
    assert res3.adj[idx["u"], idx["w"]] == 1
    assert res3.adj[idx["v"], idx["T"]] == 0
    # Fair Stage 1 single-method baseline row must be present in comparison_df
    assert any("Stage 1 stability" in m for m in res3.comparison_df["Model"].tolist())

    # 5 groups: ceil(5/2) = 3
    stabs5 = {
        **stabs3,
        "VAR-LiNGAM": _make_stab("VAR-LiNGAM", obs, {("v_ref", "v"): 1.0}),
        "DYNOTEARS": _make_stab("DYNOTEARS", obs, {("v_ref", "v"): 1.0, ("u", "w"): 0.0}),
    }
    res5 = combine_ensemble(stabs5, truth, tau_stab=0.60, rule="majority_groups")
    assert res5.n_active_groups == 5
    assert res5.k_groups == 3
    assert res5.adj[idx["v_ref"], idx["v"]] == 1   # 4/5 >= 3
    assert res5.adj[idx["u"], idx["w"]] == 0       # 2/5 < 3


def test_step1_flipped_direction_pair_stability_not_dropped() -> None:
    """Regression test for Step 1 k=3=0.00: a method with 50/50 flipped directions but 100% pair
    adjacency (like DirectLiNGAM on Gaussian data) contributes undecided adjacency, not 0 edges."""
    truth = true_graph(get_preset_switches("1"))
    obs = truth.observed_vars
    idx = {v: i for i, v in enumerate(obs)}
    n = len(obs)

    # PC & GES orient v->T, w->T, T->y and leave v_ref--v, u--w undecided
    dir_mec = {("v", "T"): 1.0, ("w", "T"): 1.0, ("T", "y"): 1.0}
    und_mec = {("v_ref", "v"): 1.0, ("v", "v_ref"): 1.0, ("u", "w"): 1.0, ("w", "u"): 1.0}

    # DirectLiNGAM on Gaussian data: 50/50 orientation flip on every true pair, 100% pair adjacency
    dl_dir = {
        ("v_ref", "v"): 0.45, ("v", "v_ref"): 0.55,
        ("u", "w"): 0.55, ("w", "u"): 0.45,
        ("v", "T"): 0.45, ("T", "v"): 0.50,
        ("w", "T"): 0.50, ("T", "w"): 0.45,
        ("T", "y"): 0.50, ("y", "T"): 0.50,
    }
    dl_stab = _make_stab("DirectLiNGAM", obs, dl_dir)
    fp = np.zeros((n, n), dtype=float)
    for a, b, val in [
        ("v_ref", "v", 1.0), ("u", "w", 1.0), ("v", "T", 0.95), ("w", "T", 0.95), ("T", "y", 1.0),
    ]:
        fp[idx[a], idx[b]] = val
        fp[idx[b], idx[a]] = val
    dl_stab.freq_pair = fp

    stabs = {
        "PC": _make_stab("PC", obs, dir_mec, und_mec),
        "GES": _make_stab("GES", obs, dir_mec, und_mec),
        "DirectLiNGAM": dl_stab,
    }

    res_k3 = combine_ensemble(stabs, truth, tau_stab=0.60, rule="at_least_k", k_groups=3)
    assert res_k3.n_active_groups == 3
    assert res_k3.score is not None
    assert res_k3.score.f1_strict == pytest.approx(0.75)
    assert res_k3.score.found == 3
    assert res_k3.score.wrong == 0
    assert res_k3.adj[idx["v"], idx["T"]] == 1
    assert res_k3.adj[idx["w"], idx["T"]] == 1
    assert res_k3.adj[idx["T"], idx["y"]] == 1
    assert res_k3.undecided[idx["v_ref"], idx["v"]] == 1
    assert res_k3.undecided[idx["u"], idx["w"]] == 1


def test_reset_ensemble_widget_state_preserves_cache() -> None:
    """Reset button restores every Ensemble setting from config.py without deleting cached runs."""
    ws = create_workspace(step_id="2")
    ws.ensemble_results["_stage1_cache"] = {"dummy_key": "cached_data"}
    ws.ensemble_results["stage1"] = {"stabilities": {}}
    ws.ensemble_results["latest"] = "cached_ensemble"

    state = {
        f"{ws.ws_id}_ens_mode": "bootstrap",
        f"{ws.ws_id}_ens_n_seeds": 10,
        f"{ws.ws_id}_ens_block_len": 40,
        f"{ws.ws_id}_ens_methods": ["Granger"],
        f"{ws.ws_id}_ens_tau_stab": 0.85,
        f"{ws.ws_id}_ens_rule": "union",
        f"{ws.ws_id}_ens_k_groups": 4,
        f"{ws.ws_id}_ens_group_aware": False,
        f"{ws.ws_id}_ens_group_agg": "majority",
        f"{ws.ws_id}_ens_auto_weights": True,
        f"{ws.ws_id}_ens_mw_Granger": 0.4,
        f"{ws.ws_id}_ens_mw_PCMCI": 1.7,
    }
    defaults_m = ["Granger", "PCMCI", "PCMCI+"]
    reset_ensemble_widget_state(
        state,
        ws.ws_id,
        default_methods=defaults_m,
        all_weight_methods=["Granger", "PCMCI", "PCMCI+"],
        is_csv_ws=False,
    )

    assert state[f"{ws.ws_id}_ens_mode"] == "seeds"
    assert state[f"{ws.ws_id}_ens_n_seeds"] == DEFAULT_PARAMS["ensemble_default_seeds"]
    assert state[f"{ws.ws_id}_ens_block_len"] == DEFAULT_PARAMS["bootstrap_block_len"]
    assert state[f"{ws.ws_id}_ens_methods"] == defaults_m
    assert state[f"{ws.ws_id}_ens_tau_stab"] == DEFAULT_PARAMS["ensemble_default_tau_stab"]
    assert state[f"{ws.ws_id}_ens_rule"] == DEFAULT_PARAMS["ensemble_default_rule"]
    assert state[f"{ws.ws_id}_ens_k_groups"] == DEFAULT_PARAMS["ensemble_default_k"]
    assert state[f"{ws.ws_id}_ens_group_aware"] is DEFAULT_PARAMS["ensemble_default_group_aware"]
    assert state[f"{ws.ws_id}_ens_group_agg"] == DEFAULT_PARAMS["ensemble_default_group_agg"]
    assert state[f"{ws.ws_id}_ens_auto_weights"] is DEFAULT_PARAMS["ensemble_default_auto_weights"]
    assert state[f"{ws.ws_id}_ens_mw_Granger"] == 1.0
    assert state[f"{ws.ws_id}_ens_mw_PCMCI"] == 1.0
    # Cached Stage 1 runs and Ensemble results are untouched
    assert ws.ensemble_results["_stage1_cache"] == {"dummy_key": "cached_data"}
    assert ws.ensemble_results["stage1"] == {"stabilities": {}}
    assert ws.ensemble_results["latest"] == "cached_ensemble"


def test_granger_fixed_lag_without_bic() -> None:
    """Granger with fixed_lag=5 and ic=None fits an exact VAR(5) without BIC order selection."""
    sim = simulate(get_preset_switches("4d", N=600, seed=42))
    res = run_granger_var(sim.data_obs, cfg_override={"maxlags": 5, "ic": None, "fixed_lag": 5})
    assert res.status == "done"
    assert res.extra["lag_order"] == 5
    assert "fixed lag 5" in res.notes

