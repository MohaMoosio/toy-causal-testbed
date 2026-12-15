"""Tests for Part A new discovery methods (PCMCI, CCM, ICP, SINDy, PCMCI-nonlinear, DYNOTEARS)
and evidence-group registry."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config import (
    METHOD_DATA_TYPE,
    METHOD_EVIDENCE_GROUP,
    get_preset_switches,
    method_evidence_group,
)
from methods import METHOD_CARDS
from methods.ccm import run_ccm
from methods.runner import ALL_DISCOVERY_METHODS, run_method
from scoring import score_graph
from simulate import simulate
from truth import true_graph

NEW_METHODS = ["PCMCI", "CCM", "ICP", "SINDy", "PCMCI-nonlinear", "DYNOTEARS"]


def test_evidence_group_registry_matches_spec():
    """Every discovery method has its exact evidence_group tag; baselines belong to no group."""
    expected = {
        "PC": "Conditional independence",
        "FCI": "Conditional independence",
        "PCMCI+": "Conditional independence",
        "PCMCI": "Conditional independence",
        "LPCMCI": "Conditional independence",
        "PCMCI-nonlinear": "Conditional independence",
        "GES": "Score / optimisation",
        "DYNOTEARS": "Score / optimisation",
        "DirectLiNGAM": "Noise shape",
        "VAR-LiNGAM": "Noise shape",
        "Granger": "Prediction",
        "CCM": "Dynamics reconstruction",
        "ICP": "Invariance",
        "SINDy": "Equations",
        "Event study (actuators only, placebo)": "Interventions",
        "Event study (placebo)": "Interventions",
        "Event study (twin, simulator only)": "Interventions",
        "Baseline: all": None,
        "Baseline: empty": None,
    }
    for m, grp in expected.items():
        assert method_evidence_group(m) == grp, f"Wrong evidence group for {m}"
        assert m in METHOD_EVIDENCE_GROUP

    for m in ALL_DISCOVERY_METHODS:
        assert m in METHOD_DATA_TYPE
        assert m in METHOD_CARDS


@pytest.mark.parametrize("step_id", ["1", "2", "4", "4e-nonlin"])
def test_all_new_methods_run_cleanly_on_core_presets(step_id: str):
    """Each new method runs on presets 1, 2, 4, and 4e-nonlin and returns a valid matrix or clear not_applicable."""
    # Use modest N=600 for fast test execution while exercising full pipelines
    sim = simulate(get_preset_switches(step_id, N=600, seed=42))
    n_obs = len(sim.truth.observed_vars)

    for m in NEW_METHODS:
        cfg_ov = {"max_samples": 250, "tau_max": 2} if m == "PCMCI-nonlinear" else None
        res = run_method(m, sim, cfg_override=cfg_ov)
        assert res.status in ("done", "not_applicable"), f"{m} failed on Step {step_id}: {res.notes}"
        assert res.adj.shape == (n_obs, n_obs)
        assert res.undecided.shape == (n_obs, n_obs)
        assert np.all(np.diag(res.adj) == 0)
        assert set(np.unique(res.adj)).issubset({0, 1})
        if step_id == "1":
            assert res.status == "not_applicable"
            assert "Not run" in res.notes
        elif m == "ICP":
            # Presets 1, 2, 4, 4e-nonlin have no regime changes
            assert res.status == "not_applicable"
            assert "no regime changes" in res.notes.lower()
        else:
            assert res.status == "done"


def test_pcmci_classic_recovers_v_to_T_on_step4():
    """Sanity check: classic PCMCI recovers true v -> T on closed-loop Step 4 in most seeds."""
    hits = 0
    n_seeds = 10
    for seed in range(42, 42 + n_seeds):
        sim = simulate(get_preset_switches("4", N=2500, seed=seed))
        res = run_method("PCMCI", sim)
        assert res.status == "done"
        iv = res.variables.index("v")
        iT = res.variables.index("T")
        if res.adj[iv, iT] == 1:
            hits += 1
    assert hits >= 8, f"Expected classic PCMCI to recover v->T in >= 8/10 seeds, got {hits}/10"


def test_icp_requires_regimes_and_recovers_invariant_parents():
    """Sanity check: ICP refuses runs with no regimes, preserves truth graph, and recovers parents under regimes."""
    sw_plain = get_preset_switches("2", N=5000, seed=42)
    sw_reg = get_preset_switches("2", N=5000, seed=42, regime_changes=True)

    # Regime changes must NOT change the true causal graph
    tg_plain = true_graph(sw_plain)
    tg_reg = true_graph(sw_reg)
    assert np.array_equal(tg_plain.direct_adj, tg_reg.direct_adj)

    # Without regimes: must return not_applicable with explicit reason (never fake splits)
    res_no = run_method("ICP", simulate(sw_plain))
    assert res_no.status == "not_applicable"
    assert "no regime changes" in res_no.notes.lower()
    assert int(res_no.adj.sum()) == 0

    # With regimes: recovers v_ref->v, u->w, v->T, w->T with zero wrong arrows and distinguishes no_invariant_set
    sim_reg = simulate(sw_reg)
    res_reg = run_method("ICP", sim_reg)
    assert res_reg.status == "done"
    assert "environments_used" in res_reg.extra
    sc = score_graph(res_reg.adj, sim_reg.truth, res_reg.undecided)
    assert sc.wrong == 0
    assert sc.found >= 3
    # Exogenous shifted input v_ref must be marked 'no_invariant_set' (parents=None, NOT empty [])
    pt = res_reg.extra["per_target"]
    assert pt["v_ref"]["status"] == "no_invariant_set"
    assert pt["v_ref"]["parents"] is None
    assert "v_ref" in res_reg.extra["no_invariant_targets"]
    assert pt["v"]["parents"] == ["v_ref"]
    assert pt["w"]["parents"] == ["u"]


def test_sindy_recovers_step2_equations_within_tolerance():
    """Sanity check: SINDy recovers Step 2 physical coefficients within ±0.1 on long data."""
    sim = simulate(get_preset_switches("2", N=5000, seed=42))
    res = run_method("SINDy", sim)
    assert res.status == "done"

    cmap = res.extra["coef_raw_map"]
    expected = {
        ("v", "v", 1): 0.70,
        ("v", "v_ref", 1): 0.50,
        ("w", "w", 1): 0.70,
        ("w", "u", 1): 0.50,
        ("T", "T", 1): 0.80,
        ("T", "w", 1): 0.60,
        ("T", "v", 1): -0.60,
    }
    for key, true_val in expected.items():
        assert key in cmap, f"Missing SINDy term {key}"
        assert abs(cmap[key] - true_val) <= 0.10, f"SINDy {key}={cmap[key]:.3f} vs true {true_val:.2f}"

    assert "v" in res.extra["equations_raw"]
    assert "v" in res.extra["true_equations"]


def test_ccm_no_edge_between_independent_ar1_series():
    """Sanity check: CCM gives no edge between two independent AR(1) series in >= 90% of seeds."""
    fp_seeds = 0
    n_seeds = 20
    for seed in range(42, 42 + n_seeds):
        rng = np.random.default_rng(seed)
        n = 800
        x = np.zeros(n)
        y = np.zeros(n)
        ex = rng.normal(0.0, 0.2, size=n)
        ey = rng.normal(0.0, 0.2, size=n)
        for t in range(1, n):
            x[t] = 0.8 * x[t - 1] + ex[t]
            y[t] = 0.8 * y[t - 1] + ey[t]
        res = run_ccm(pd.DataFrame({"x": x, "y": y}), seed=seed)
        assert res.status == "done"
        if int(res.adj.sum()) > 0:
            fp_seeds += 1
    null_rate = (n_seeds - fp_seeds) / n_seeds
    assert null_rate >= 0.90, f"CCM null rate on independent AR(1) was {null_rate:.2f} (< 0.90)"


def test_pcmci_nonlinear_caps_and_dynotears_acyclicity():
    """Verify PCMCI-nonlinear caps N<=1000 & tau_max<=3, and DYNOTEARS satisfies h(W)<1e-6."""
    sim = simulate(get_preset_switches("2", N=1200, seed=42))
    # Verify N cap (<= 1000) quickly at tau_max=1, and tau_max cap (<= 3) quickly at N=200
    res_n_cap = run_method("PCMCI-nonlinear", sim, cfg_override={"max_samples": 2000, "tau_max": 1})
    assert res_n_cap.status == "done"
    assert res_n_cap.extra["n_used"] <= 1000

    res_t_cap = run_method("PCMCI-nonlinear", sim, cfg_override={"max_samples": 200, "tau_max": 5})
    assert res_t_cap.status == "done"
    assert res_t_cap.extra["val_matrix"].shape[2] - 1 <= 3

    res_dt = run_method("DYNOTEARS", sim)
    assert res_dt.status == "done"
    assert res_dt.extra["h_final"] < 1e-6
