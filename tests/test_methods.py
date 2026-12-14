"""Smoke and correctness tests for causal discovery methods, Kalman, HMM, and Step 7."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import get_preset_switches
from methods.runner import run_method
from methods.state_space import run_hmm_roller_wear, run_kalman_tension
from scoring import score_graph
from simulate import simulate


def test_step1_pc_orients_collider_and_lingam_needs_nongaussian():
    sim_g = simulate(get_preset_switches("1", noise_type="gaussian"))
    pc_res = run_method("PC", sim_g)
    sc_pc = score_graph(pc_res.adj, sim_g.truth, pc_res.undecided)
    assert pc_res.status == "done"
    assert sc_pc.found >= 3
    assert sc_pc.wrong == 0
    assert sc_pc.undecided >= 2  # v_ref--v and u--w undirected in CPDAG

    sim_ng = simulate(get_preset_switches("1", noise_type="laplace"))
    lg_res = run_method("DirectLiNGAM", sim_ng)
    sc_lg = score_graph(lg_res.adj, sim_ng.truth, lg_res.undecided)
    assert sc_lg.f1_strict >= 0.95


def test_step2_granger_and_pcmciplus():
    sim2 = simulate(get_preset_switches("2"))
    for m in ("Granger", "PCMCI+", "VAR-LiNGAM"):
        res = run_method(m, sim2)
        assert res.status == "done"
        sc = score_graph(res.adj, sim2.truth, res.undecided)
        assert sc.found >= 4


def test_step4_closed_loop_var_and_pcmciplus():
    sim4 = simulate(get_preset_switches("4"))
    for m in ("Granger", "VAR-LiNGAM", "PCMCI+"):
        res = run_method(m, sim4)
        assert res.status == "done", f"{m} failed: {res.notes}"


def test_step5_event_study_twin_recovers_ancestral_graph():
    sim5 = simulate(get_preset_switches("5"))
    res_twin = run_method("Event study (twin, simulator only)", sim5)
    assert res_twin.status == "done"
    sc = score_graph(res_twin.adj, sim5.truth, res_twin.undecided)
    assert sc.ancestral_f1 >= 0.90


def test_step6_kalman_and_hmm():
    sim6 = simulate(get_preset_switches("6"))
    kf = run_kalman_tension(sim6)
    assert kf["rmse_kalman"] < kf["rmse_raw_y"]
    assert 0.90 <= kf["coverage_2sigma"] <= 0.99

    sim6b = simulate(get_preset_switches("6", hmm_wear_on=True))
    hmm = run_hmm_roller_wear(sim6b)
    assert hmm["accuracy"] >= 0.75
