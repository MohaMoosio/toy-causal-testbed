"""Tests for Cascade view — Part B (truth-free recommendation checks, rules, benchmark lookup)."""
from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cascade import stages_from_config
from cascade_recommend import (
    GENERAL_RULES,
    lookup_saved_benchmark_score,
    recommend_cascades,
)
from config import SimSwitches, get_preset_switches
from simulate import simulate


def _sim(step: str, N: int = 2000, seed: int = 42, **extra):
    d = get_preset_switches(step).to_dict()
    d["N"] = N
    d["seed"] = seed
    d.update(extra)
    return simulate(SimSwitches(**d))


def test_recommend_signature_never_accepts_truth():
    """recommend_cascades() must never take a truth graph or preset ID."""
    params = set(inspect.signature(recommend_cascades).parameters.keys())
    assert "truth" not in params
    assert "step_id" not in params
    assert "switches" not in params


def test_recommend_detects_many_vars_and_short_data():
    """Many vars (>10) triggers Granger screen; short data (<1000) keeps <=2 stages and split=False."""
    rng = np.random.default_rng(7)
    df12 = pd.DataFrame(rng.normal(size=(600, 12)), columns=[f"x{i}" for i in range(12)])
    rep = recommend_cascades(df12, is_static=False, run_hmm_check=False)
    by_id = {c.check_id: c for c in rep.checks}
    assert by_id["many_vars"].triggered is True
    assert by_id["short_data"].triggered is True
    assert len(rep.general_rules) == 3
    primary = rep.recommendations[0]
    sts = stages_from_config(primary.cascade_config)
    assert sts[0].method == "Granger"
    assert len(sts) <= 2
    assert primary.split_data is False


def test_recommend_detects_nonlinearity_on_4e_nonlin():
    """Step 4e-nonlin triggers quadratic nonlinearity and suggests a nonlinear confirm stage."""
    sim = _sim("4e-nonlin", N=2500, seed=42)
    rep = recommend_cascades(sim.data_obs, is_static=False, meta=sim.meta, run_hmm_check=False)
    by_id = {c.check_id: c for c in rep.checks}
    assert by_id["nonlinearity"].triggered is True
    primary = rep.recommendations[0]
    sts = stages_from_config(primary.cascade_config)
    assert sts[-1].method == "PCMCI-nonlinear"


def test_recommend_detects_closed_loop_on_step_4_and_open_on_step_2():
    """Step 2 is open-loop (Granger screen); Step 4 triggers closed-loop (classic PCMCI screen)."""
    s2 = _sim("2", N=2500, seed=42)
    r2 = recommend_cascades(s2.data_obs, is_static=False, meta=s2.meta, run_hmm_check=False)
    c2 = {c.check_id: c for c in r2.checks}
    assert c2["closed_loop"].triggered is False
    assert stages_from_config(r2.recommendations[0].cascade_config)[0].method == "Granger"

    s4 = _sim("4", N=2500, seed=42)
    r4 = recommend_cascades(s4.data_obs, is_static=False, meta=s4.meta, run_hmm_check=False)
    c4 = {c.check_id: c for c in r4.checks}
    assert c4["closed_loop"].triggered is True
    assert stages_from_config(r4.recommendations[0].cascade_config)[0].method == "PCMCI"


def test_recommend_detects_long_delays_and_raises_tau_max():
    """Step 4d (d=4) triggers long delays (>3) and raises tau_max to 5 in every stage."""
    s4d = _sim("4d", N=4000, seed=42)
    rep = recommend_cascades(s4d.data_obs, is_static=False, meta=s4d.meta, run_hmm_check=False)
    by_id = {c.check_id: c for c in rep.checks}
    assert by_id["long_delays"].triggered is True
    primary = rep.recommendations[0]
    for st in stages_from_config(primary.cascade_config):
        if st.method == "Granger":
            assert st.params.get("fixed_lag", 0) >= 5
        elif st.filter_type == "links":
            assert st.params.get("tau_max", 0) >= 5


def test_recommend_detects_non_gaussian_and_regimes_and_static():
    """Non-Gaussian suggests LiNGAM; regimes offer ICP; static produces i.i.d. cascades."""
    s2_reg = _sim("2", N=2500, seed=42, regime_changes=True)
    r_reg = recommend_cascades(s2_reg.data_obs, is_static=False, meta=s2_reg.meta, run_hmm_check=False)
    assert any(r.matched_preset_key == "sindy_icp" for r in r_reg.recommendations)

    s2_lap = _sim("2", N=2500, seed=42, noise_type="laplace")
    r_lap = recommend_cascades(s2_lap.data_obs, is_static=False, meta=s2_lap.meta, run_hmm_check=False)
    c_lap = {c.check_id: c for c in r_lap.checks}
    assert c_lap["non_gaussian"].triggered is True
    assert stages_from_config(r_lap.recommendations[0].cascade_config)[-1].method == "VAR-LiNGAM"

    s1_lap = _sim("1", N=2500, seed=42, noise_type="laplace")
    r1 = recommend_cascades(s1_lap.data_obs, is_static=True, run_hmm_check=False)
    assert stages_from_config(r1.recommendations[0].cascade_config)[-1].method == "DirectLiNGAM"


def test_recommend_split_threshold_by_reasoning():
    """Split threshold is max(1000, 40 * d * tau) per links stage (never tuned on scores)."""
    from cascade_recommend import _split_decision

    rng = np.random.default_rng(11)
    df_1500 = pd.DataFrame(rng.normal(size=(1500, 4)), columns=["a", "b", "c", "d"])
    df_2500 = pd.DataFrame(rng.normal(size=(2500, 4)), columns=["a", "b", "c", "d"])
    assert recommend_cascades(df_1500, is_static=False, run_hmm_check=False).recommendations[0].split_data is False
    assert recommend_cascades(df_2500, is_static=False, run_hmm_check=False).recommendations[0].split_data is True

    # Scaling with 40 * d * tau: Step 8-like (N=5000, d=9, tau=5 -> min_per=1800)
    sp_3, _ = _split_decision(5000, 3, n_vars=9, tau_eff=5)
    sp_2, _ = _split_decision(5000, 2, n_vars=9, tau_eff=5)
    assert sp_3 is False  # 1666 < 1800
    assert sp_2 is True   # 2500 >= 1800


def test_lookup_saved_benchmark_score_decoupled(tmp_path: Path):
    """lookup_saved_benchmark_score matches saved CSV rows and returns None when missing."""
    csv_p = tmp_path / "cascade_summary.csv"
    pd.DataFrame([
        {
            "step": "2",
            "preset_key": "granger_pcmciplus",
            "candidate_id": "granger_pcmciplus",
            "cascade": "1. Granger → PCMCI+",
            "f1_strict": 0.98,
            "f1_strict_ci_lo": 0.95,
            "f1_strict_ci_hi": 1.00,
            "metrics_cell": "0.98 / 0.99 / 5.0/5 / W=0.0",
            "runtime_sec": 0.30,
        }
    ]).to_csv(csv_p, index=False)

    s2 = _sim("2", N=2500, seed=42)
    rep = recommend_cascades(s2.data_obs, is_static=False, run_hmm_check=False)
    rec0 = rep.recommendations[0]
    hit = lookup_saved_benchmark_score("2", rec0, summary_csv=csv_p)
    assert hit is not None and hit["f1_strict"] == pytest.approx(0.98)
    assert lookup_saved_benchmark_score("99", rec0, summary_csv=csv_p) is None
