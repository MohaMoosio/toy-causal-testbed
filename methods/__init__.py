"""Standardized interface and registry for all causal discovery methods."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional
import time
import traceback

import numpy as np


@dataclass
class MethodResult:
    """Standard result object returned by every causal discovery method."""
    name: str
    variables: List[str]                  # Observed variables in order
    adj: np.ndarray                       # (V_obs, V_obs) int 0/1, diag = 0
    undecided: np.ndarray                 # (V_obs, V_obs) int 0/1, diag = 0
    runtime_sec: float
    status: str = "done"                  # "done" | "failed" | "timeout" | "not_applicable"
    notes: str = ""
    lag_info: Optional[Dict[Any, Any]] = None
    weights: Optional[np.ndarray] = None  # Optional weighted adjacency (e.g., VAR / LiNGAM)
    extra: Dict[str, Any] = field(default_factory=dict)


def empty_method_result(
    name: str,
    variables: List[str],
    status: str = "failed",
    notes: str = "",
    runtime_sec: float = 0.0,
) -> MethodResult:
    n = len(variables)
    return MethodResult(
        name=name,
        variables=list(variables),
        adj=np.zeros((n, n), dtype=int),
        undecided=np.zeros((n, n), dtype=int),
        runtime_sec=runtime_sec,
        status=status,
        notes=notes,
    )


METHOD_CARDS: Dict[str, Dict[str, str]] = {
    "PC": {
        "how": "Tests conditional independence (Fisher-z) to prune a skeleton, then orients v-structures (colliders) and applies Meek rules.",
        "assumes": "Acyclic DAG, causal sufficiency (no hidden confounders), faithfulness, i.i.d. linear-Gaussian samples.",
        "outputs": "CPDAG (equivalence class): directed arrows where uniquely identifiable, undirected edges otherwise.",
        "weakness": "Cannot distinguish Markov-equivalent DAGs, breaks under hidden confounders, time autocorrelation, or feedback cycles.",
    },
    "FCI": {
        "how": "Extends PC with extra conditional-independence tests to allow latent confounders.",
        "assumes": "Acyclic DAG (over observed + latent variables), faithfulness, i.i.d. linear-Gaussian samples.",
        "outputs": "PAG with uncertain circle marks (o-o, o->) and bidirected (<->) edges flagging potential hidden confounders.",
        "weakness": "Very conservative (many uncertain marks), slow on dense graphs, still assumes i.i.d. acyclic data.",
    },
    "GES": {
        "how": "Greedy forward/backward search over equivalence classes maximizing the BIC score.",
        "assumes": "Acyclic DAG, causal sufficiency, linear-Gaussian parametric likelihood, i.i.d. samples.",
        "outputs": "CPDAG maximizing penalized likelihood.",
        "weakness": "Sensitive to autocorrelation/trends (overfits extra edges), hidden confounders, and feedback loops.",
    },
    "DirectLiNGAM": {
        "how": "Uses non-Gaussianity (higher-order independence of residuals) to identify causal ordering and estimate a linear DAG.",
        "assumes": "Acyclic linear SCM, causal sufficiency, independent <b>non-Gaussian</b> noise, i.i.d. samples.",
        "outputs": "Fully oriented weighted adjacency matrix (no Markov equivalence ambiguity when non-Gaussian).",
        "weakness": "Fails to orient arrows reliably under Gaussian noise, hidden confounders, or feedback cycles.",
    },
    "Granger": {
        "how": "Fits a multivariate VAR(p) model (lag chosen by BIC) and tests whether past lags of X significantly improve predicting Y (BH-FDR).",
        "assumes": "Stationary linear time series, causal sufficiency, no purely instantaneous (lag-0) causal links.",
        "outputs": "Summary directed graph from lags >= 1 plus lag-wise VAR coefficient matrices.",
        "weakness": "Misses lag-0 effects (instant sensor T->y, subsampling k>1) and draws false arrows under hidden confounders or feedback.",
    },
    "VAR-LiNGAM": {
        "how": "Fits a VAR(p) model for lagged effects, then applies DirectLiNGAM to VAR residuals to orient same-time (lag-0) arrows.",
        "assumes": "Stationary linear time series, causal sufficiency, acyclic instantaneous effects, non-Gaussian innovations.",
        "outputs": "Weighted lag-0 and lagged coefficient matrices (combined into a summary graph).",
        "weakness": "Needs non-Gaussian noise for lag-0 orientation, sensitive to fixed lag order and hidden confounders.",
    },
    "PCMCI+": {
        "how": "Runs lagged condition selection followed by PC-style momentary conditional independence tests (ParCorr) for both lagged and lag-0 links.",
        "assumes": "Stationary linear-Gaussian time series, causal sufficiency, faithfulness, max causal lag <= tau_max.",
        "outputs": "Lagged + contemporaneous time-series graph (directed, undirected, or conflicting marks).",
        "weakness": "Misses delays > tau_max (F1), linear ParCorr misses pure multiplicative nonlinearity (F9), degraded by hidden confounders (3b) or binary logic (F8).",
    },
    "PCMCI+ (CMIknn)": {
        "how": "Nonlinear variant of PCMCI+ using k-NN Conditional Mutual Information (shuffle significance test) instead of linear ParCorr.",
        "assumes": "Stationary time series, causal sufficiency, faithfulness, max causal lag <= tau_max (relaxes linearity).",
        "outputs": "Lagged + contemporaneous time-series graph capturing nonlinear dependencies.",
        "weakness": "Orders of magnitude slower than ParCorr (exceeds 5 min on N=5000, tau_max=3); lower statistical power at small N.",
    },
    "LPCMCI": {
        "how": "Latent-variable extension of PCMCI+ that outputs a time-series PAG allowing unobserved confounders.",
        "assumes": "Stationary linear-Gaussian time series, faithfulness, max lag <= tau_max (relaxes causal sufficiency).",
        "outputs": "Time-series PAG marking potentially confounded links as uncertain (o-o, o->, <->).",
        "weakness": "Substantially slower on dense/feedback graphs; conservative orientation yields more undecided marks.",
    },
    "Event study (actuators only, placebo)": {
        "how": "Realistic machine experiment stepping only controllable actuators/setpoints (v_ref, u, T_ref) vs 50 calm placebo runs (BH-FDR).",
        "assumes": "Controlled actuator steps are unconfounded and responses exceed baseline spread within the window.",
        "outputs": "Partial reachability graph covering only actuator rows (v_ref, u) plus T_ref response list; internal arrows (v, w, T, y) remain untestable.",
        "weakness": "Cannot test internal physical arrows without intervening on internal states, and cannot separate direct arrows from chains.",
    },
    "Event study (placebo)": {
        "how": "Compares post-step minus pre-step signal shifts across 30 intervened runs against the spread of 50 calm placebo runs (BH-FDR).",
        "assumes": "Controlled step interventions are unconfounded and signal shifts exceed baseline noise within the response window.",
        "outputs": "Reachability (total-effect) graph: X -> Y whenever stepping X significantly moves Y.",
        "weakness": "Cannot separate direct arrows from indirect chain arrows, and misses cancelled total effects (F4).",
    },
    "Event study (twin, simulator only)": {
        "how": "Subtracts exact counterfactual twin runs (same seed, no step) from each stepped run and tests mean post-step shift against zero.",
        "assumes": "Simulator counterfactual access (impossible on a real machine; upper bound for active experiments).",
        "outputs": "Noise-cancelled total-effect reachability graph.",
        "weakness": "Simulator-only oracle; still reflects total effects (chains included) rather than purely direct arrows.",
    },
    "Baseline: all": {
        "how": "Trivial baseline that draws every possible off-diagonal arrow.",
        "assumes": "None (always 100% recall, poor precision).",
        "outputs": "Complete directed graph (all 1s off-diagonal).",
        "weakness": "No discrimination — included as a sanity-check reference floor.",
    },
    "Baseline: empty": {
        "how": "Trivial baseline that draws no arrows at all.",
        "assumes": "None (always 0% recall, F1 = 0).",
        "outputs": "Empty graph (all 0s).",
        "weakness": "Included as a reference floor alongside SHD = number of true edges.",
    },
}


def diagnose_broken_assumption(method_name: str, switches: Any) -> str:
    """Generate a one-line diagnosis of which assumption the current step breaks."""
    reasons: List[str] = []
    if method_name in ("PC", "FCI", "GES", "DirectLiNGAM"):
        if not switches.static:
            reasons.append("time autocorrelation violates the i.i.d. assumption")
        if switches.controller_closed:
            reasons.append("the feedback loop violates acyclicity")
        if switches.disturbance_on and switches.hide_h and method_name != "FCI":
            reasons.append("hidden disturbance h violates causal sufficiency")
        if method_name == "DirectLiNGAM" and switches.noise_type == "gaussian":
            reasons.append("Gaussian noise violates DirectLiNGAM's non-Gaussianity requirement")
    elif method_name == "Granger":
        if switches.static:
            reasons.append("static data has no time lags for VAR")
        if switches.sampling_factor > 1:
            reasons.append(f"subsampling (k={switches.sampling_factor}) pushes lag-1 physics to lag 0, which Granger ignores")
        if switches.disturbance_on and switches.hide_h:
            reasons.append("hidden disturbance h creates spurious predictive links between v and w")
        if switches.controller_closed:
            reasons.append("instantaneous sensor/controller feedback (y -> u at lag 0) leaks into VAR residuals")
        if switches.F8_alarm_logic:
            reasons.append("binary threshold alarm a breaks linear-Gaussian VAR assumptions")
        if switches.F10_nonstationary:
            reasons.append("start-up ramp (F10) violates VAR stationarity")
        if switches.F9_mult_nonlin:
            reasons.append("the multiplicative h -> T effect (F9) has zero linear correlation, so a linear VAR cannot see it")
    elif method_name == "VAR-LiNGAM":
        if switches.noise_type == "gaussian":
            reasons.append("Gaussian noise makes lag-0 LiNGAM orientation unreliable")
        if switches.F1_transport_delay and switches.delay_d > 2:
            reasons.append(f"transport delay d={switches.delay_d} exceeds configured VAR lag=2")
        if switches.disturbance_on and switches.hide_h:
            reasons.append("hidden disturbance h violates causal sufficiency")
        if switches.F10_nonstationary:
            reasons.append("start-up ramp (F10) violates stationarity")
    elif method_name in ("PCMCI+", "LPCMCI"):
        if switches.controller_closed and method_name == "PCMCI+":
            reasons.append("in the closed loop, v looks redundant once T's own past is known, so the greedy phase-1 pruning can drop the true v -> T arrow")
        if switches.F9_mult_nonlin:
            reasons.append("the multiplicative h -> T effect (F9) is invisible to the linear ParCorr test")
        if switches.F1_transport_delay and switches.delay_d > 3:
            reasons.append(f"transport delay d={switches.delay_d} exceeds tau_max=3")
        if switches.disturbance_on and switches.hide_h and method_name == "PCMCI+":
            reasons.append("hidden disturbance h violates causal sufficiency (use LPCMCI)")
        if switches.F4_cancelling_ff and switches.controller_closed:
            reasons.append("feedforward cancellation (F4) violates faithfulness for v -> T")
        if switches.F6_near_det_sensor:
            reasons.append("near-deterministic sensor (F6) breaks partial-correlation conditioning")
        if switches.F8_alarm_logic:
            reasons.append("binary PLC alarm (F8) breaks linear ParCorr assumptions")
        if switches.F10_nonstationary:
            reasons.append("start-up ramp (F10) violates stationarity")
    elif method_name.startswith("Event study"):
        if switches.F4_cancelling_ff and switches.controller_closed:
            reasons.append("feedforward cancels the total effect of v on T even under intervention")
        reasons.append("interventions measure total effects (cannot separate direct arrows from chains)")
    elif method_name.startswith("Baseline"):
        return "Trivial reference baseline (ignores data)."

    if not reasons:
        return "All core assumptions are satisfied in this step."
    return "Broken/challenged here: " + "; ".join(reasons) + "."
