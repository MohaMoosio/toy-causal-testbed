"""Tests for Part D: RR3 Verification checks (verify.py)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import get_preset_switches
from methods import MethodResult
from methods.runner import run_method
from simulate import simulate
from verify import (
    ALL_CHECK_IDS,
    check_against_truth,
    check_data_subsets,
    check_implied_independences,
    check_placebo_fake_times,
    check_random_fake_cause,
    check_shuffle_null,
    run_verification_check,
)


def test_implied_independences_passes_on_perfect_step2_true_graph():
    """Required test: on a perfect (true) graph from Step 2, implied-independence check passes."""
    sim2 = simulate(get_preset_switches("2", seed=42))
    tg = sim2.truth
    obs_adj = tg.submatrix_observed(tg.direct_adj)
    obs_set = set(tg.observed_vars)
    lag_info = {
        (src, dst): lags
        for (src, dst), lags in tg.lagged_edges.items()
        if src != dst and src in obs_set and dst in obs_set
    }
    perfect_res = MethodResult(
        name="TrueGraph",
        variables=list(tg.observed_vars),
        adj=obs_adj,
        undecided=np.zeros_like(obs_adj),
        runtime_sec=0.0,
        status="done",
        lag_info=lag_info,
    )
    chk = check_implied_independences(sim2, perfect_res)
    assert chk.status == "PASS", f"Expected PASS on perfect Step 2 graph, got {chk.status}: {chk.summary}"
    assert chk.metrics["tested"] > 10
    assert chk.metrics["violated"] == 0


def test_implied_independences_cyclic_summary_without_lags_is_not_testable():
    """Required rule #3: cyclic summary graph without lags reports 'not testable' (never removes arrows)."""
    sim4 = simulate(get_preset_switches("4", N=1000, seed=42))
    tg = sim4.truth
    obs_adj = tg.submatrix_observed(tg.direct_adj)
    cyclic_summary = MethodResult(
        name="Event study (placebo)",
        variables=list(tg.observed_vars),
        adj=obs_adj,
        undecided=np.zeros_like(obs_adj),
        runtime_sec=0.0,
        status="done",
        lag_info=None,  # no lag info!
    )
    chk = check_implied_independences(sim4, cyclic_summary)
    assert chk.status == "NOT_TESTABLE"
    assert "cyclic summary graph without lags" in chk.summary.lower()


def test_implied_independences_conservative_undecided_edges_on_step1_pc():
    """PC CPDAG has undecided undirected edges (v_ref--v, u--w): must pass conservatively & note it."""
    sim1 = simulate(get_preset_switches("1", seed=42))
    pc_res = run_method("PC", sim1)
    chk = check_implied_independences(sim1, pc_res)
    assert chk.status == "PASS", f"PC on Step 1 expected PASS, got {chk.status}: {chk.summary}"
    assert any("both directions" in n.lower() for n in chk.notes)


def test_random_fake_cause_fails_on_draw_every_arrow_and_passes_on_pcmci_step2():
    """Required test: on 'Baseline: all' random-fake-cause check MUST FAIL."""
    sim2 = simulate(get_preset_switches("2", N=1500, seed=42))
    base_all = run_method("Baseline: all", sim2)
    chk_fail = check_random_fake_cause(sim2, base_all)
    assert chk_fail.status == "FAIL"
    assert chk_fail.metrics["n_false_arrows"] > 0

    pcmci_res = run_method("PCMCI+", sim2)
    chk_pcmci = check_random_fake_cause(sim2, pcmci_res)
    assert chk_pcmci.status in ("PASS", "WARN")
    assert chk_pcmci.metrics["n_iid_false"] == 0


def test_shuffle_null_on_step2_pcmci_finds_zero_or_near_zero_arrows():
    """Required test: shuffle test on Step 2 PCMCI+ at default alpha finds 0 arrows (or very few)."""
    sim2 = simulate(get_preset_switches("2", seed=42))
    pcmci_res = run_method("PCMCI+", sim2)
    chk = check_shuffle_null(sim2, pcmci_res)
    assert chk.metrics["n_found"] <= 1, f"Shuffle null found too many arrows: {chk.summary}"
    assert chk.status in ("PASS", "WARN")


def test_all_six_checks_run_on_granger_and_event_study():
    sim2 = simulate(get_preset_switches("2", N=1200, seed=42))
    gr = run_method("Granger", sim2)
    for cid in ALL_CHECK_IDS:
        chk = run_verification_check(cid, sim2, gr)
        assert chk.status in ("PASS", "WARN", "FAIL", "NOT_TESTABLE", "NOT_APPLICABLE")
        assert chk.runtime_sec >= 0.0

    # Event study placebo check runs cleanly on Step 5
    sim5 = simulate(get_preset_switches("5", N=400, seed=42))
    ev = run_method("Event study (actuators only, placebo)", sim5)
    chk_pl = check_placebo_fake_times(sim5, ev)
    assert chk_pl.status in ("PASS", "WARN")
    chk_sub = check_data_subsets(sim5, ev)
    assert chk_sub.status in ("PASS", "WARN", "FAIL")
    chk_tr = check_against_truth(sim5, ev, has_truth=True)
    assert chk_tr.status in ("PASS", "WARN", "FAIL")
