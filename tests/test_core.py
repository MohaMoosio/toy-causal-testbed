"""Required unit tests for simulator, truth graphs, stability, and scoring."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DEFAULT_PARAMS, STEP_ORDER, SimSwitches, get_preset_switches
from scoring import score_graph
from simulate import (
    check_all_presets_stability,
    check_stability,
    compute_f4_kf,
    simulate,
    verify_f4_cancellation,
)
from truth import do_cut_matrix, true_graph


def test_small_sigma_follows_static_equations_exactly():
    sw = get_preset_switches("1", sigma=1e-9, N=500)
    res = simulate(sw)
    df = res.data_full
    assert np.allclose(df["v"], 0.8 * df["v_ref"], atol=1e-6)
    assert np.allclose(df["w"], 0.8 * df["u"], atol=1e-6)
    assert np.allclose(df["T"], 0.7 * (df["w"] - df["v"]), atol=1e-6)
    assert np.allclose(df["y"], df["T"], atol=1e-6)


def test_small_sigma_follows_timeseries_equations_exactly():
    # Open loop
    sw_open = get_preset_switches("2", sigma=1e-9, N=500)
    df = simulate(sw_open, burn_in=50).data_full
    v, v_ref, w, u, T, y = (df[k].to_numpy() for k in ["v", "v_ref", "w", "u", "T", "y"])
    assert np.allclose(v[1:], 0.7 * v[:-1] + 0.5 * v_ref[:-1], atol=1e-6)
    assert np.allclose(w[1:], 0.7 * w[:-1] + 0.5 * u[:-1], atol=1e-6)
    assert np.allclose(T[1:], 0.8 * T[:-1] + 0.6 * (w[:-1] - v[:-1]), atol=1e-6)
    assert np.allclose(y, T, atol=1e-6)

    # Closed loop
    sw_cl = get_preset_switches("4", sigma=1e-9, N=500)
    df_cl = simulate(sw_cl, burn_in=50).data_full
    u_cl = df_cl["u"].to_numpy()
    y_cl = df_cl["y"].to_numpy()
    err = sw_cl.T_ref - y_cl
    expected_du = sw_cl.Kp * (err[1:] - err[:-1]) + sw_cl.Ki * err[1:]
    assert np.allclose(u_cl[1:] - u_cl[:-1], expected_du, atol=1e-6)


def test_do_intervention_cuts_all_incoming_arrows():
    # Static: do(v = independent random signal) must have zero dependence on v_ref
    rng = np.random.default_rng(123)
    N = 4000
    forced_v = rng.normal(0.0, 1.0, size=N)
    sw_static = get_preset_switches("1", N=N)
    res_s = simulate(sw_static, do_interventions={"v": (0, forced_v)})
    corr_vref_v = np.corrcoef(res_s.data_full["v_ref"], res_s.data_full["v"])[0, 1]
    assert abs(corr_vref_v) < 0.05

    # Closed-loop time series: do(u = independent signal) cuts y -> u feedback
    forced_u = rng.normal(0.0, 1.0, size=N)
    sw_cl = get_preset_switches("4", N=N)
    res_cl = simulate(sw_cl, do_interventions={"u": (0, forced_u)})
    # u[t] must equal forced_u and be independent of y[t] (and past y[t-1])
    assert np.allclose(res_cl.data_full["u"].to_numpy(), forced_u)
    corr_yu = np.corrcoef(res_cl.data_full["y"], res_cl.data_full["u"])[0, 1]
    assert abs(corr_yu) < 0.05

    # Graph surgery helper zeros column of X
    tg = true_graph(sw_cl)
    u_idx = tg.idx("u")
    cut = do_cut_matrix(tg.direct_adj, u_idx)
    assert np.all(cut[:, u_idx] == 0)
    assert np.sum(cut) == np.sum(tg.direct_adj) - 1


def test_twin_runs_identical_until_step():
    sw = get_preset_switches("5", N=400, seed=42)
    step_t = 200
    twin = simulate(sw)
    stepped = simulate(sw, additive_steps={"v_ref": (step_t, 1.0)})
    # Bit-for-bit identical before step_t
    assert twin.data_full.iloc[:step_t].equals(stepped.data_full.iloc[:step_t])
    # Diverges strictly after step_t
    assert not twin.data_full.iloc[step_t:].equals(stepped.data_full.iloc[step_t:])
    assert np.isclose(
        stepped.data_full["v_ref"].iloc[step_t] - twin.data_full["v_ref"].iloc[step_t], 1.0
    )


def test_stop_gate_a_all_presets_stable():
    results = check_all_presets_stability()
    step4_max = next(r["sim_max_abs"] for r in results if r["step_id"] == "4")
    for r in results:
        assert r["stable"], f"Preset {r['step_id']} unstable: {r}"
        assert r["max_eig_abs"] < 1.0, f"Preset {r['step_id']} max|eig|={r['max_eig_abs']}"
        if r["controller_closed"]:
            assert r["sim_max_abs"] < 3.0 * step4_max, (
                f"Preset {r['step_id']} max|x|={r['sim_max_abs']} >= 3x Step 4 ({step4_max})"
            )

    # Closed loop reduces std(T) by at least 50% vs open loop
    std_open = simulate(get_preset_switches("2")).data_full["T"].std()
    std_cl = simulate(get_preset_switches("4")).data_full["T"].std()
    assert (1.0 - std_cl / std_open) >= 0.50


def test_f4_feedforward_cancellation():
    for sid in ("4b", "8"):
        f4 = verify_f4_cancellation(get_preset_switches(sid))
        assert np.isclose(f4["kf"], 0.6, atol=1e-6)
        assert f4["f4_vs_open_pct"] < 10.0
        assert f4["f4_peak_vs_open_pct"] < 10.0
        assert f4["f4_ss_vs_open_pct"] < 1.0


def test_true_graph_arrows_per_preset():
    open_core = {("v_ref", "v"), ("u", "w"), ("v", "T"), ("w", "T"), ("T", "y")}
    cl_core = open_core | {("y", "u")}

    # Step 1, 2, 2b, 3a: open core
    for sid in ("1", "2", "2b", "3a"):
        tg = true_graph(get_preset_switches(sid))
        assert set(tg.direct_edges) == open_core

    # Step 3a hides v, yet ancestral graph retains v_ref -> T
    tg3a = true_graph(get_preset_switches("3a"))
    assert tg3a.hidden_vars == ["v"]
    assert "v" not in tg3a.observed_vars
    assert tg3a.ancestral_adj[tg3a.idx("v_ref"), tg3a.idx("T")] == 1

    # Step 3b: open core + h->v, h->w, h hidden
    tg3b = true_graph(get_preset_switches("3b"))
    assert set(tg3b.direct_edges) == open_core | {("h", "v"), ("h", "w")}
    assert tg3b.hidden_vars == ["h"]

    # Step 4, 4d, 5, 6: closed core
    for sid in ("4", "4d", "5", "6"):
        tg = true_graph(get_preset_switches(sid))
        assert set(tg.direct_edges) == cl_core

    # Step 4b adds v -> u (and keeps v -> T!)
    tg4b = true_graph(get_preset_switches("4b"))
    assert set(tg4b.direct_edges) == cl_core | {("v", "u")}
    assert ("v", "T") in tg4b.direct_edges

    # Step 4c adds y -> a and a -> u
    tg4c = true_graph(get_preset_switches("4c"))
    assert set(tg4c.direct_edges) == cl_core | {("y", "a"), ("a", "u")}

    # Step 8 (Realistic): closed + h + F1,F2,F3(s obs),F4,F5,F7,F8,F10
    tg8 = true_graph(get_preset_switches("8"))
    expected_8 = cl_core | {
        ("h", "v"), ("h", "w"),
        ("s", "v_ref"), ("s", "u"),
        ("v", "u"),
        ("v_ref", "w"),
        ("T", "y2"),
        ("y", "a"), ("a", "u"),
    }
    assert set(tg8.direct_edges) == expected_8
    assert tg8.hidden_vars == ["h"]
    assert "s" in tg8.observed_vars
    assert tg8.lagged_edges[("v", "T")] == [4]
    assert tg8.lagged_edges[("w", "T")] == [4]


def test_scoring_perfect_and_empty_and_chain():
    tg = true_graph(get_preset_switches("2"))
    obs_true = tg.submatrix_observed(tg.direct_adj)
    n = obs_true.shape[0]

    # Perfect graph -> F1 = 1, SHD = 0
    s_perf = score_graph(obs_true, tg)
    assert s_perf.f1_strict == pytest.approx(1.0)
    assert s_perf.f1_lenient == pytest.approx(1.0)
    assert s_perf.shd == 0
    assert s_perf.found == int(np.sum(obs_true))
    assert s_perf.wrong == 0 and s_perf.missed == 0

    # Empty graph -> F1 = 0
    s_empty = score_graph(np.zeros((n, n), dtype=int), tg)
    assert s_empty.f1_strict == pytest.approx(0.0)
    assert s_empty.f1_lenient == pytest.approx(0.0)
    assert s_empty.missed == int(np.sum(obs_true))

    # Step 3a: drawing v_ref -> T counts as chain (strict FP, lenient excluded)
    tg3a = true_graph(get_preset_switches("3a"))
    obs3a = tg3a.submatrix_observed(tg3a.direct_adj).copy()
    vref_i = tg3a.observed_vars.index("v_ref")
    T_i = tg3a.observed_vars.index("T")
    obs3a[vref_i, T_i] = 1
    s3a = score_graph(obs3a, tg3a)
    assert s3a.chain == 1
    assert s3a.wrong == 0
    assert s3a.f1_lenient == pytest.approx(1.0)
    assert s3a.f1_strict < 1.0
