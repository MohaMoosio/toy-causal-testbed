"""Tests for Part C: Parameter Sweep engine, Arrow Stability, Bootstrap, and Cancel."""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import get_preset_switches
from methods import MethodResult
from plots import (
    plot_stability_heatmap,
    plot_sweep_count_curve,
    plot_sweep_f1_curve,
)
from simulate import SimResult
from stamp import dataframe_to_stamped_csv, format_stamp_one_line
from sweep import (
    SWEEP_PARAMS,
    SweepJob,
    aggregate_sweep_results,
    compute_break_points,
    compute_stability_summary,
    estimate_runtime_sec,
    evaluate_stability_selection,
    generate_sweep_values,
    iid_bootstrap,
    moving_block_bootstrap,
    run_sweep_engine,
)


def _oracle_true_runner(sim_res: SimResult, _cfg: dict) -> MethodResult:
    """Deterministic dummy method that always returns the exact observed true graph."""
    obs_true = sim_res.truth.submatrix_observed(sim_res.truth.direct_adj).copy()
    np.fill_diagonal(obs_true, 0)
    return MethodResult(
        name="OracleTrue",
        variables=list(sim_res.truth.observed_vars),
        adj=obs_true,
        undecided=np.zeros_like(obs_true),
        runtime_sec=0.001,
        status="done",
        notes="Oracle true graph",
    )


def test_sweep_engine_returns_expected_row_count_and_columns():
    sw = get_preset_switches("2", N=400, seed=42)
    vals = [0.05, 0.15, 0.30]
    seeds = [42, 43]
    methods = ["Granger"]
    res = run_sweep_engine(
        sw,
        methods=methods,
        param_key="sigma",
        values=vals,
        seeds=seeds,
        include_baselines=True,
    )
    # 3 values x 2 seeds x (1 method + 2 baselines) = 18 rows
    assert len(res.table) == 3 * 2 * 3
    assert res.cancelled is False
    assert res.completed_tasks == 18
    for col in ("param_value", "seed", "method", "found", "wrong", "chain", "missed", "f1_strict", "f1_lenient", "shd", "runtime_sec", "drawn_adj"):
        assert col in res.table.columns
    # Every completed row has a valid 2D adjacency matrix
    n_obs = len(res.truth.observed_vars)
    for adj in res.table["drawn_adj"]:
        assert isinstance(adj, np.ndarray)
        assert adj.shape == (n_obs, n_obs)

    agg = aggregate_sweep_results(res)
    assert len(agg) == 3 * 3
    fig_f1 = plot_sweep_f1_curve(agg, res.param_label, metric="f1_strict")
    fig_cnt = plot_sweep_count_curve(agg, res.param_label, count_col="wrong")
    assert len(fig_f1.data) >= 3
    assert len(fig_cnt.data) >= 1

    # Stamped CSV export drops array columns cleanly and includes stamp header
    stamp_line = format_stamp_one_line(res.stamp)
    csv_bytes = dataframe_to_stamped_csv(res.export_df(), stamp_line)
    first_line = csv_bytes.decode("utf-8").splitlines()[0]
    assert first_line.startswith("# ") and stamp_line in first_line


def test_oracle_true_method_gives_100pct_stability_on_true_and_0pct_elsewhere():
    sw = get_preset_switches("4", N=300, seed=42)
    res = run_sweep_engine(
        sw,
        methods=["OracleTrue"],
        param_key=None,
        values=[None],
        seeds=[42, 43, 44, 45, 46],
        custom_runners={"OracleTrue": _oracle_true_runner},
        include_baselines=False,
    )
    assert len(res.table) == 5
    stab = compute_stability_summary(res)
    info = stab["by_method"]["OracleTrue"]
    obs_true = res.truth.submatrix_observed(res.truth.direct_adj)
    freq_obs = info["freq_obs"]

    # True arrows == 100%, every non-true off-diagonal cell == 0%
    assert np.all(freq_obs[obs_true == 1] == pytest.approx(100.0))
    non_true_mask = (obs_true == 0) & (~np.eye(len(res.truth.observed_vars), dtype=bool))
    assert np.all(freq_obs[non_true_mask] == pytest.approx(0.0))

    # Stability selection at 70% recovers exact true graph (F1 = 1.0, SHD = 0)
    sel_adj, sc = evaluate_stability_selection(freq_obs, res.truth, threshold_pct=70.0)
    assert np.array_equal(sel_adj, obs_true)
    assert sc.f1_strict == pytest.approx(1.0)
    assert sc.shd == 0

    # Heatmap renders cleanly with true-edge outlines
    fig_hm = plot_stability_heatmap(res.truth, info["freq_full"], "OracleTrue", info["n_runs"], "seeds")
    assert len(fig_hm.data) == 1
    assert len(fig_hm.layout.shapes) == int(np.sum(obs_true))


def test_cancel_stops_sweep_cleanly():
    sw = get_preset_switches("2", N=300, seed=42)

    def _slow_runner(sim_res: SimResult, _cfg: dict) -> MethodResult:
        time.sleep(0.08)
        return _oracle_true_runner(sim_res, _cfg)

    job = SweepJob(
        {
            "base_switches": sw,
            "methods": ["SlowMethod"],
            "param_key": "sigma",
            "values": [0.05, 0.1, 0.2, 0.3, 0.4],
            "seeds": [42, 43, 44, 45],
            "custom_runners": {"SlowMethod": _slow_runner},
            "include_baselines": False,
        }
    )
    job.start()
    time.sleep(0.20)
    job.cancel()
    job.join(timeout=5.0)

    assert not job.is_running()
    assert job.error is None
    assert job.result is not None
    assert job.result.cancelled is True
    assert 1 <= job.result.completed_tasks < job.result.total_tasks
    assert len(job.result.table) == job.result.completed_tasks


def test_bootstrap_resampling_time_series_and_iid():
    # Time series block bootstrap
    sw_ts = get_preset_switches("2", N=400, seed=42)
    res_ts = run_sweep_engine(
        sw_ts,
        methods=["Granger"],
        param_key=None,
        values=[None],
        seeds=[42, 43, 44],
        resampling="bootstrap",
        block_len=25,
        include_baselines=False,
    )
    assert len(res_ts.table) == 3
    assert all(res_ts.table["status"] == "done")

    # Static plain bootstrap
    sw_st = get_preset_switches("1", N=400, seed=42)
    res_st = run_sweep_engine(
        sw_st,
        methods=["PC"],
        param_key=None,
        values=[None],
        seeds=[42, 43, 44],
        resampling="bootstrap",
        include_baselines=False,
    )
    assert len(res_st.table) == 3
    assert all(res_st.table["status"] == "done")

    # Direct resampler shape checks
    rng = np.random.default_rng(42)
    from simulate import simulate
    df_ts = simulate(sw_ts).data_obs
    assert moving_block_bootstrap(df_ts, 25, rng).shape == df_ts.shape
    assert iid_bootstrap(df_ts, rng).shape == df_ts.shape


def test_runtime_estimator_and_break_point_detection():
    sw = get_preset_switches("4", N=5000, seed=42)
    est_fast = estimate_runtime_sec(sw, ["Granger"], n_values=3, n_runs_per_value=2)
    assert est_fast["needs_confirm"] is False

    est_slow = estimate_runtime_sec(sw, ["PCMCI+ (CMIknn)"], n_values=5, n_runs_per_value=5)
    assert est_slow["needs_confirm"] is True
    assert est_slow["total_sec"] > 120.0

    # Grid generation (linear + log, int deduplication)
    assert generate_sweep_values("max_lag", 1, 6, 6, "linear") == [1, 2, 3, 4, 5, 6]
    log_n = generate_sweep_values("N", 200, 3200, 5, "log")
    assert log_n[0] == 200 and log_n[-1] == 3200 and len(log_n) == 5

    # Break-point detection (both directions)
    import pandas as pd
    agg_inc = pd.DataFrame(
        [
            {"method": "Granger", "method_label": "Granger [time series]", "param_value": 0.1, "f1_strict_mean": 0.90},
            {"method": "Granger", "method_label": "Granger [time series]", "param_value": 0.3, "f1_strict_mean": 0.85},
            {"method": "Granger", "method_label": "Granger [time series]", "param_value": 0.5, "f1_strict_mean": 0.72},
        ]
    )
    bps = compute_break_points(agg_inc, "sigma")
    assert len(bps) == 1
    assert bps[0]["break_value"] == pytest.approx(0.5)

    agg_low = pd.DataFrame(
        [
            {"method": "PCMCI+", "method_label": "PCMCI+ [time series]", "param_value": 2, "f1_strict_mean": 0.65},
            {"method": "PCMCI+", "method_label": "PCMCI+ [time series]", "param_value": 4, "f1_strict_mean": 0.92},
        ]
    )
    bps_low = compute_break_points(agg_low, "max_lag")
    assert bps_low[0]["break_value"] == 2


def test_max_lag_sweep_recovers_delayed_arrows_when_tau_max_ge_4():
    """Verify max_lag override passes through to PCMCI+ so delay d=4 arrows appear for tau_max >= 4."""
    sw = get_preset_switches("2", F1_transport_delay=True, delay_d=4, N=5000, seed=42)
    res = run_sweep_engine(
        sw,
        methods=["PCMCI+"],
        param_key="max_lag",
        values=[2, 5],
        seeds=[42],
        include_baselines=False,
    )
    obs = res.truth.observed_vars
    vi, wi, Ti = obs.index("v"), obs.index("w"), obs.index("T")

    adj_lag2 = res.table[res.table["param_value"] == 2]["drawn_adj"].iloc[0]
    adj_lag5 = res.table[res.table["param_value"] == 5]["drawn_adj"].iloc[0]

    # At tau_max = 2 (< d = 4), PCMCI+ cannot see lag-4 v->T or w->T
    assert adj_lag2[vi, Ti] == 0 and adj_lag2[wi, Ti] == 0
    # At tau_max = 5 (>= d = 4), PCMCI+ recovers both v->T and w->T
    assert adj_lag5[vi, Ti] == 1 and adj_lag5[wi, Ti] == 1
