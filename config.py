"""Central configuration for the toy causal test bed.

All simulation parameters, presets, method hyperparameters, scoring constants,
and plotting colours live here so nothing is tuned ad hoc.
"""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure Numba disk cache uses a short temp path (avoids Windows 260-char MAX_PATH on dcor/GPDC)
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(tempfile.gettempdir()) / "nb_c"))

# ---------------------------------------------------------------------------
# Paths (relative to this project folder, OS-agnostic via pathlib)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"
WORKSPACES_DIR = PROJECT_ROOT / "workspaces"
DATA_DIR = PROJECT_ROOT / "data"
EXAMPLES_DIR = DATA_DIR / "examples"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
DEFAULT_SEED: int = 42
BENCHMARK_SEEDS: List[int] = list(range(42, 62))  # 20 seeds: 42..61

# ---------------------------------------------------------------------------
# Variables & Metadata
# ---------------------------------------------------------------------------
ALL_VARS: List[str] = ["s", "v_ref", "v", "u", "w", "T", "y", "y2", "a", "h"]
CORE_VARS: List[str] = ["v_ref", "v", "u", "w", "T", "y"]

VAR_INFO: Dict[str, Dict[str, str]] = {
    "s": {
        "label": "Line-speed ref (s)",
        "role": "Master speed reference shared by both drives (F3)",
    },
    "v_ref": {
        "label": "Upstream cmd (v_ref)",
        "role": "Upstream motor speed command (exogenous input)",
    },
    "v": {
        "label": "Upstream speed (v)",
        "role": "Upstream roller speed following v_ref with lag",
    },
    "u": {
        "label": "Controller cmd (u)",
        "role": "Downstream motor command (input if open, PI output if closed)",
    },
    "w": {
        "label": "Downstream speed (w)",
        "role": "Downstream roller speed following u with lag",
    },
    "T": {
        "label": "Web tension (T)",
        "role": "Physical web tension driven by speed difference (w - v)",
    },
    "y": {
        "label": "Tension sensor (y)",
        "role": "Instantaneous tension sensor reading (T + noise)",
    },
    "y2": {
        "label": "Proxy sensor (y2)",
        "role": "Second tension sensor reading lagged by 1 step (F7)",
    },
    "a": {
        "label": "PLC alarm (a)",
        "role": "Binary alarm (1 if y > threshold) feeding PLC rule (F8)",
    },
    "h": {
        "label": "Hidden disturbance (h)",
        "role": "Slow drift (e.g. supply voltage) pushing both v and w",
    },
}

# ---------------------------------------------------------------------------
# Exact Colour Palette (Section 5 & Section 6)
# ---------------------------------------------------------------------------
COLORS: Dict[str, str] = {
    "truth": "#0E2A52",      # Navy
    "found": "#1E64C8",      # UGent blue
    "missed": "#C5CEDA",     # Grey
    "wrong": "#F2A65E",      # Orange
    "chain": "#FFD200",      # UGent yellow
    "undecided": "#9CC0EE",  # Light blue (drawn with hatch / dot)
    "hidden": "#E6ECF5",     # Light grey-blue shading
    "bg": "#FFFFFF",
    "text": "#0E2A52",
}

# ---------------------------------------------------------------------------
# Default Physical & Simulation Parameters
# ---------------------------------------------------------------------------
DEFAULT_PARAMS: Dict[str, Any] = {
    # Time-series dynamics
    "a_h": 0.95,
    "a_v": 0.70,
    "b_vref_v": 0.50,
    "a_w": 0.70,
    "b_uw": 0.50,
    "a_T": 0.80,
    "b_T": 0.60,
    "g": 0.50,
    # F2 overrides (Option 3: scale input gains by (1 - a_new)/(1 - a_old) to preserve DC gain)
    "f2_a_v": 0.95,
    "f2_a_w": 0.95,
    "f2_a_T": 0.97,
    "f2_scale_v": (1.0 - 0.95) / (1.0 - 0.70),  # 1/6 = 0.166667 -> b_vref_v=0.083333, g_v=0.083333
    "f2_scale_w": (1.0 - 0.95) / (1.0 - 0.70),  # 1/6 = 0.166667 -> b_uw=0.083333, g_w=0.083333
    "f2_scale_T": (1.0 - 0.97) / (1.0 - 0.80),  # 0.15 -> b_T=0.09
    # Static dynamics (Step 1)
    "static_b_vref_v": 0.80,
    "static_b_uw": 0.80,
    "static_b_T": 0.70,
    # Controller defaults (unified across all closed-loop presets 4..8 after STOP gate A)
    # Note: With F1 (d=4) + F2 (a_T=0.97, a_w=0.95), the mathematical infimum of max|eig|
    # over all PI gains is 0.9740 (since open-loop a_T=0.97 > 0.95). Kp=0.40, Ki=0.015
    # achieves max|eig|=0.9739 (4..7) and 0.9849 (4d, 8), max|x| <= 1.65x Step 4,
    # 76-85% std(T) reduction, and <10% peak F4 cancellation on both 4b and 8.
    "T_ref": 0.0,
    "Kp": 0.40,
    "Ki": 0.015,
    # Noise
    "sigma": 0.10,
    "sigma_u": 0.02,           # closed-loop actuator noise e_u (breaks exact PI singularity)
    "noise_type": "gaussian",  # "gaussian", "uniform", "laplace"
    "sigma_m": 0.10,           # speed sensor noise when enabled
    "sigma_y_det": 0.001,      # F6 near-deterministic sensor
    "input_noise_sigma": 0.05, # small noise on exogenous random-step inputs
    # Exogenous random-step generator
    "step_hold_min": 50,
    "step_hold_max": 150,
    "s_hold_min": 150,
    "s_hold_max": 300,
    # Dependency feature parameters
    "delay_d": 4,              # F1 transport delay (1..8)
    "f3_u_gain": 0.50,         # F3 master speed gain into u
    "f4_kf": None,             # F4 feedforward gain; None -> computed from equations
    "f5_weak_gain": 0.05,      # F5 weak frame coupling v_ref[t-1] -> w[t]
    "f8_alarm_thresh": 1.0,    # F8 alarm threshold on y[t]
    "f8_alarm_step": -0.5,     # F8 PLC step added to u[t] when a[t] == 1
    "f9_mult_coeff": 0.50,     # F9 multiplicative modulation by h
    "f10_ramp_target": 2.0,    # F10 ramp from 0 to 2 starting halfway through
    # Regime changes for ICP (4 known blocks, step shifts in v_ref / s / open-loop u)
    "regime_n_blocks": 4,
    "regime_vref_shifts": (0.0, 1.5, -1.5, 0.8),
    "regime_s_shifts": (0.0, 0.8, -1.0, 1.5),
    "regime_u_open_shifts": (0.0, -1.2, 1.5, -0.6),
    # Length & burn-in
    "N": 5000,
    "burn_in": 200,
    "stability_steps": 10000,
    "stability_max_abs": 1e4,
    # Stability & bootstrap (Part C2)
    "bootstrap_block_len": 25,
    "sweep_default_seeds": 10,
    "stability_default_runs": 20,
    # Ensemble defaults (Part B — fixed by reasoning before looking at scores; do not tune per preset)
    "ensemble_default_seeds": 20,
    "ensemble_default_tau_stab": 0.60,
    "ensemble_default_k": 2,
    "ensemble_default_rule": "majority_groups",  # k = ceil(G / 2) because G varies from 3 to 8 across presets
    "ensemble_default_group_aware": True,
    "ensemble_default_group_agg": "any",
    "ensemble_default_auto_weights": False,
    # Cascade defaults (Part A — chain methods as filters)
    "cascade_default_split": True,          # Split: first half screens, second half confirms
    "cascade_screen_alpha": 0.20,
    "cascade_confirm_alpha": 0.05,
    "cascade_min_samples_warn": 300,
    "cascade_default_preset": "granger_pcmciplus",
    "cascade_hmm_k_min": 2,
    "cascade_hmm_k_max": 4,
    "cascade_hmm_min_mean_diff_sd": 0.50,   # Require >= 0.5 SD shift vs normal state on >= 1 variable
    "cascade_recommend_split_min_n": 2000,  # Baseline 2-stage floor (>= 1000 samples/stage)
    "cascade_recommend_split_obs_per_param": 40,  # Also require >= 40 obs per (d * tau_max) lagged parameter per stage
    "cascade_cusum_drift": 0.50,
    "cascade_cusum_thresh": 8.0,
    "cascade_window_margin_before": 50,
    "cascade_window_margin_after": 150,
    # Interventions (Step 5)
    "interv_step_size": 1.0,
    "interv_n_repeats": 30,
    "interv_n_placebos": 50,
    "interv_run_length": 400,
    "interv_step_min": 150,
    "interv_step_max": 250,
    # Step 6b (HMM roller wear mode)
    "hmm_p_stay_healthy": 0.995,
    "hmm_p_stay_worn": 0.990,
    "hmm_worn_gain_factor": 0.50,
    # Step 7 (Root cause faults)
    "fault_n_runs": 30,
    "fault_n_nofault": 50,
    "fault_run_length": 400,
    "fault_onset_min": 150,
    "fault_onset_max": 250,
    "fault_before_win": 30,
    "fault_after_start": 5,
    "fault_after_end": 45,
    "fault_sizes": {
        "small": {
            "roller_wear": 0.425,       # gain drops 0.5 -> 0.425
            "sensor_bias": 0.15,        # +0.15 on y
            "downstream_slip": 0.425,   # gain drops 0.5 -> 0.425
            "disturbance_burst": 0.50,  # +0.5 on h
        },
        "medium": {
            "roller_wear": 0.35,        # gain drops 0.5 -> 0.35 (prompt default)
            "sensor_bias": 0.30,        # +0.30 on y (prompt default)
            "downstream_slip": 0.35,    # gain drops 0.5 -> 0.35 (prompt default)
            "disturbance_burst": 1.00,  # +1.0 on h (prompt default)
        },
        "large": {
            "roller_wear": 0.25,        # gain drops 0.5 -> 0.25
            "sensor_bias": 0.60,        # +0.60 on y
            "downstream_slip": 0.25,    # gain drops 0.5 -> 0.25
            "disturbance_burst": 2.00,  # +2.0 on h
        },
    },
}

# ---------------------------------------------------------------------------
# Method Hyperparameters (Section 4)
# ---------------------------------------------------------------------------
METHOD_CONFIG: Dict[str, Dict[str, Any]] = {
    "PC": {
        "indep_test": "fisherz",
        "alpha": 0.01,
    },
    "FCI": {
        "indep_test": "fisherz",
        "alpha": 0.01,
    },
    "GES": {
        "score_func": "local_score_BIC",
    },
    "DirectLiNGAM": {
        "threshold": 0.05,
    },
    "Granger": {
        "maxlags": 5,
        "ic": "bic",
        "alpha": 0.01,
        "correction": "fdr_bh",  # Benjamini-Hochberg FDR
    },
    "VAR-LiNGAM": {
        "lags": 2,
        "threshold": 0.05,
    },
    "PCMCI+": {
        "cond_ind_test": "ParCorr",
        "tau_max": 3,
        "pc_alpha": 0.01,
    },
    "PCMCI": {
        "cond_ind_test": "ParCorr",
        "tau_max": 3,
        "pc_alpha": None,      # None -> tigramite selects optimal pc_alpha automatically
        "alpha_level": 0.05,
    },
    "PCMCI-nonlinear": {
        "cond_ind_test": "GPDC",  # "GPDC" (default) or "CMIknn"
        "tau_max": 2,             # capped <= 3
        "max_samples": 500,       # capped <= 1000
        "pc_alpha": 0.1,
        "alpha_level": 0.05,
        "knn": 0.1,
        "shuffle_neighbors": 5,
        "sig_samples": 30,
    },
    "PCMCI+ (ParCorr, matched)": {
        "cond_ind_test": "ParCorr",
        "tau_max": 1,
        "pc_alpha": 0.05,
        "max_samples": 400,    # exact matched budget with PCMCI+ (CMIknn) for fair Step 4e-nonlin comparison
    },
    "PCMCI+ (CMIknn)": {
        "cond_ind_test": "CMIknn",
        "tau_max": 1,
        "pc_alpha": 0.05,
        "knn": 0.1,
        "shuffle_neighbors": 5,
        "sig_samples": 30,
        "max_samples": 400,    # default N=5000, tau_max=3 exceeds STOP gate B (5 min); capped here & noted in report
    },
    "LPCMCI": {
        "cond_ind_test": "ParCorr",
        "tau_max": 3,
        "pc_alpha": 0.01,
    },
    "CCM": {
        "E": None,             # None -> auto-selected in 1..max_E by simplex prediction skill
        "max_E": 6,
        "tau": 1,
        "max_samples": 2000,
        "n_surrogates": 50,
        "convergence_delta": 0.05,
        "alpha": 0.05,
        "n_lib_sizes": 6,
        "n_subsamples": 15,
    },
    "ICP": {
        "tau_max": 3,
        "max_candidates": 6,
        "max_subset_size": 3,
        "alpha": 0.05,
    },
    "SINDy": {
        "tau_max": 3,
        "degree": 1,           # 1 (linear) or 2 (quadratic)
        "threshold": 0.05,     # on standardised scale
        "ridge_alpha": 0.05,
    },
    "DYNOTEARS": {
        "tau_max": 2,
        "lambda_w": 0.05,
        "lambda_a": 0.05,
        "threshold": 0.10,
        "max_iter": 100,
        "h_tol": 1e-8,
    },
    "Event study (actuators only, placebo)": {
        "before_win": 20,
        "after_start": 2,
        "after_end": 20,
        "fdr_alpha": 0.05,
    },
    "Event study (placebo)": {
        "before_win": 20,
        "after_start": 2,
        "after_end": 20,
        "fdr_alpha": 0.05,
    },
    "Event study (twin, simulator only)": {
        "before_win": 20,
        "after_start": 2,
        "after_end": 20,
        "fdr_alpha": 0.05,
    },
    "Baseline: all": {},
    "Baseline: empty": {},
    "METHOD_TIMEOUT_SEC": 300,  # STOP gate B: 5 minutes
}

# Data-type compatibility tag for every method ("i.i.d." | "time series" | "any")
METHOD_DATA_TYPE: Dict[str, str] = {
    "PC": "i.i.d.",
    "FCI": "i.i.d.",
    "GES": "i.i.d.",
    "DirectLiNGAM": "i.i.d.",
    "DirectLiNGAM (Gaussian)": "i.i.d.",
    "DirectLiNGAM (Laplace)": "i.i.d.",
    "Granger": "time series",
    "VAR-LiNGAM": "time series",
    "PCMCI+": "time series",
    "PCMCI": "time series",
    "PCMCI-nonlinear": "time series",
    "PCMCI+ (ParCorr, matched)": "time series",
    "PCMCI+ (CMIknn)": "time series",
    "LPCMCI": "time series",
    "CCM": "time series",
    "ICP": "time series",
    "SINDy": "time series",
    "DYNOTEARS": "time series",
    "Event study (actuators only, placebo)": "time series",
    "Event study (placebo)": "time series",
    "Event study (twin, simulator only)": "time series",
    "Baseline: all": "any",
    "Baseline: empty": "any",
    "Ensemble": "any",
    "Cascade": "any",
}

# Evidence groups for group-aware Ensemble voting (Part A / Part B; baselines excluded -> None)
EVIDENCE_GROUPS_ORDER: List[str] = [
    "Conditional independence",
    "Score / optimisation",
    "Noise shape",
    "Prediction",
    "Dynamics reconstruction",
    "Invariance",
    "Equations",
    "Interventions",
]

METHOD_EVIDENCE_GROUP: Dict[str, Optional[str]] = {
    "PC": "Conditional independence",
    "FCI": "Conditional independence",
    "PCMCI+": "Conditional independence",
    "PCMCI": "Conditional independence",
    "LPCMCI": "Conditional independence",
    "PCMCI-nonlinear": "Conditional independence",
    "PCMCI+ (ParCorr, matched)": "Conditional independence",
    "PCMCI+ (CMIknn)": "Conditional independence",
    "GES": "Score / optimisation",
    "DYNOTEARS": "Score / optimisation",
    "DirectLiNGAM": "Noise shape",
    "DirectLiNGAM (Gaussian)": "Noise shape",
    "DirectLiNGAM (Laplace)": "Noise shape",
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
    "Ensemble": None,
    "Cascade": None,  # Dynamically takes the evidence group of its last stage
}


def method_evidence_group(method_name: str) -> Optional[str]:
    """Return the evidence group for a method, or None for baselines."""
    return METHOD_EVIDENCE_GROUP.get(method_name)


def method_tag(method_name: str) -> str:
    """Return formatted data-type tag, e.g. '[time series]' or '[i.i.d.]'."""
    dt = METHOD_DATA_TYPE.get(method_name, "any")
    return f"[{dt}]"


def method_label(method_name: str) -> str:
    """Return method name with data-type tag for tables, captions, and checkboxes."""
    dt = METHOD_DATA_TYPE.get(method_name, "any")
    if dt == "any":
        return method_name
    return f"{method_name} [{dt}]"

# ---------------------------------------------------------------------------
# Simulation Switch Specification
# ---------------------------------------------------------------------------
@dataclass
class SimSwitches:
    """All boolean switches and tunable knobs for a simulation run."""
    step_id: str = "2"
    static: bool = False
    controller_closed: bool = False
    disturbance_on: bool = False
    hide_h: bool = True
    hide_v: bool = False
    hide_w: bool = False
    hide_u: bool = False
    hide_T: bool = False
    hide_s: bool = False
    interventions_on: bool = False
    faults_on: bool = False
    hmm_wear_on: bool = False

    # Extra switches (Section 2.1)
    sampling_factor: int = 1
    speed_sensor_noise: bool = False
    nonlinear_tension: bool = False
    regime_changes: bool = False  # Step changes in v_ref & s across 4 blocks (environments for ICP; unchanged true graph)

    # Dependency features F1-F10 (Section 2.1b)
    F1_transport_delay: bool = False
    delay_d: int = 4
    F2_strong_self_dep: bool = False
    F3_common_driver: bool = False
    F4_cancelling_ff: bool = False
    F5_weak_link: bool = False
    F6_near_det_sensor: bool = False
    F7_second_sensor: bool = False
    F8_alarm_logic: bool = False
    F9_mult_nonlin: bool = False
    F10_nonstationary: bool = False

    # Core numeric knobs exposed in UI
    Kp: float = DEFAULT_PARAMS["Kp"]
    Ki: float = DEFAULT_PARAMS["Ki"]
    g: float = DEFAULT_PARAMS["g"]
    a_h: float = DEFAULT_PARAMS["a_h"]
    T_ref: float = DEFAULT_PARAMS["T_ref"]
    sigma: float = DEFAULT_PARAMS["sigma"]
    sigma_u: float = DEFAULT_PARAMS["sigma_u"]
    sigma_m: float = DEFAULT_PARAMS["sigma_m"]
    noise_type: str = DEFAULT_PARAMS["noise_type"]
    N: int = DEFAULT_PARAMS["N"]
    seed: int = DEFAULT_SEED
    f4_kf: Optional[float] = None  # None -> auto-computed from equations

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def signature(self) -> tuple:
        """Hashable signature for cache invalidation in the app."""
        d = self.to_dict()
        return tuple(sorted(d.items()))


# ---------------------------------------------------------------------------
# Feature Tooltips (used in Sidebar Advanced section)
# ---------------------------------------------------------------------------
FEATURE_TOOLTIPS: Dict[str, str] = {
    "F1_transport_delay": "F1 Transport delay: web takes d steps (default 4) to travel between rollers; trips up small tau_max and static methods.",
    "F2_strong_self_dep": "F2 Strong self-dependence: slow dynamics (0.95/0.97) create persistent trends that fool static methods.",
    "F3_common_driver": "F3 Observed common driver (s): master speed reference drives both v_ref and u; hiding s creates a false v_ref-u link.",
    "F4_cancelling_ff": "F4 Cancelling feedforward: u adds kf*v[t-1] so w tracks v and net effect v->T is near zero (faithfulness violation).",
    "F5_weak_link": "F5 Weak link: small mechanical coupling +0.05*v_ref[t-1] into w; tests sample-size limits.",
    "F6_near_det_sensor": "F6 Near-deterministic sensor: sigma_y = 0.001 makes y nearly a copy of T, hurting conditional independence tests.",
    "F7_second_sensor": "F7 Second sensor (y2): lagged proxy y2[t] = T[t-1] + noise; methods may route arrows through the wrong sensor.",
    "F8_alarm_logic": "F8 On/off PLC alarm (a): binary alarm when y > 1.0 triggers -0.5 step in u; breaks Gaussian/linear assumptions.",
    "F9_mult_nonlin": "F9 Multiplicative nonlinearity: tension term scales with (1 + 0.5*h); breaks linear methods.",
    "F10_nonstationary": "F10 Non-stationarity: speed ramps from 0 to 2 halfway through the run (start-up); breaks stationarity.",
    "regime_changes": "Regime changes (ICP environments): 4 known blocks with step shifts in v_ref and master speed s; true causal graph is unchanged.",
}

# ---------------------------------------------------------------------------
# Step Presets (Section 3)
# ---------------------------------------------------------------------------
STEP_ORDER: List[str] = [
    "1", "2", "2b", "3a", "3b", "3b-strong", "4", "4b", "4b-hidden", "4c", "4d", "4e-nonlin", "5", "6", "7", "8"
]

STEP_METADATA: Dict[str, Dict[str, Any]] = {
    "1": {
        "name": "Static chain and collider",
        "adds": "Independent samples (no time lags), open loop, all six core variables observed.",
        "watch_for": "PC and GES orient the collider v -> T <- w but leave the upstream edges undirected; DirectLiNGAM needs non-Gaussian noise to orient all arrows.",
        "switches": dict(step_id="1", static=True),
        "default_methods": ["PC", "FCI", "GES", "DirectLiNGAM", "Baseline: all", "Baseline: empty"],
    },
    "2": {
        "name": "Add time",
        "adds": "Discrete-time lag-1 dynamics with random-step inputs v_ref and u, open loop, all six variables observed.",
        "watch_for": "Time order resolves arrow directions: Granger (VAR) and PCMCI+ recover the causal chain cleanly, and VAR coefficients act as a weighted adjacency matrix.",
        "switches": dict(step_id="2"),
        "default_methods": ["Granger", "VAR-LiNGAM", "PCMCI+", "Baseline: all", "Baseline: empty"],
    },
    "2b": {
        "name": "Slow logger",
        "adds": "Subsampling by factor k = 5: the machine runs fast, but the data logger only keeps every 5th sample.",
        "watch_for": "Lag-1 physical effects collapse into same-time correlations. Granger only looks at lags >= 1, so it still finds the arrows but adds extra chain and wrong ones (F1 0.72 -> 0.59); PCMCI+ tests same-time links and copes better (0.995 -> 0.83).",
        "switches": dict(step_id="2b", sampling_factor=5),
        "default_methods": ["Granger", "VAR-LiNGAM", "PCMCI+", "Baseline: all", "Baseline: empty"],
    },
    "3a": {
        "name": "Hidden mediator",
        "adds": "Upstream roller speed v is unmeasured (hidden from the methods).",
        "watch_for": "Methods draw a shortcut v_ref -> T. This is a chain arrow (real indirect effect via v), shown in yellow — not an invented cause.",
        "switches": dict(step_id="3a", hide_v=True),
        "default_methods": ["Granger", "VAR-LiNGAM", "PCMCI+", "Baseline: all", "Baseline: empty"],
    },
    "3b": {
        "name": "Hidden common cause",
        "adds": "Slow disturbance h (g=0.5, a_h=0.95) pushes both v and w, but h is unmeasured (hidden).",
        "watch_for": "There is no arrow between v and w, yet watching methods invent a false v-w link (orange). LPCMCI and FCI should mark uncertain confounders.",
        "switches": dict(step_id="3b", disturbance_on=True, hide_h=True),
        "default_methods": ["Granger", "VAR-LiNGAM", "PCMCI+", "LPCMCI", "FCI", "Baseline: all", "Baseline: empty"],
    },
    "3b-strong": {
        "name": "Hidden common cause (strong/fast h)",
        "adds": "Stronger, faster hidden disturbance h (g=1.0, a_h=0.70) pushes both v and w so lagged conditioning on v,w cannot absorb h.",
        "watch_for": "Granger and VAR-LiNGAM still draw false v-w arrows. PCMCI+ does not commit to a false arrow: it marks v-w as undecided (about 2 marks per run), and LPCMCI/FCI flag the confounding explicitly. Compare with mild Step 3b (g=0.5, a_h=0.95).",
        "switches": dict(step_id="3b-strong", disturbance_on=True, hide_h=True, g=1.0, a_h=0.70),
        "default_methods": ["Granger", "VAR-LiNGAM", "PCMCI+", "LPCMCI", "FCI", "Baseline: all", "Baseline: empty"],
    },
    "4": {
        "name": "Close the controller loop",
        "adds": "Incremental PI controller feeds y back to u (plus actuator noise sigma_u=0.02), creating the cycle T -> y -> u -> w -> T.",
        "watch_for": "Feedback links the loop variables, so methods add chain arrows around the loop (yellow). The controller also hides tension shifts while moving u strongly, and PCMCI+ drops the true v -> T arrow in most runs (see the report, Step 4 investigation). Classic PCMCI (without the contemporaneous + phase) recovers v -> T in 100 % of seeds (20/20).",
        "switches": dict(step_id="4", controller_closed=True),
        "default_methods": ["Granger", "VAR-LiNGAM", "PCMCI+", "PCMCI", "LPCMCI", "Baseline: all", "Baseline: empty"],
    },
    "4b": {
        "name": "Feedforward cancels (F4)",
        "adds": "Closed loop plus speed feedforward u += 0.6*v[t-1] so w tracks v and cancels v's total effect on T.",
        "watch_for": "Cancellation hides the pairwise / total effect of v on T, while multivariate methods that condition on the cancelling path (w, u) still detect the direct v -> T arrow.",
        "switches": dict(step_id="4b", controller_closed=True, F4_cancelling_ff=True),
        "default_methods": ["Granger", "VAR-LiNGAM", "PCMCI+", "Baseline: all", "Baseline: empty"],
    },
    "4b-hidden": {
        "name": "Feedforward cancels (w, u hidden)",
        "adds": "Step 4b with the cancelling path (w and u) unrecorded, leaving only v_ref, v, T, y observed.",
        "watch_for": "The total effect of v on T is near zero, yet time-series methods still find v -> T: the direct effect arrives after 1 step and the cancelling path after 3 or more, so the timing separates them. Only a method without time order would lose it.",
        "switches": dict(step_id="4b-hidden", controller_closed=True, F4_cancelling_ff=True, hide_w=True, hide_u=True),
        "default_methods": ["Granger", "VAR-LiNGAM", "PCMCI+", "Baseline: all", "Baseline: empty"],
    },
    "4c": {
        "name": "Alarms and logic (F8)",
        "adds": "Closed loop plus binary PLC alarm a (1 when y > 1.0) that steps u by -0.5.",
        "watch_for": "Mixed continuous + binary threshold logic (as in causRCA) breaks linear Gaussian assumptions in VAR/Granger and ParCorr.",
        "switches": dict(step_id="4c", controller_closed=True, F8_alarm_logic=True),
        "default_methods": ["Granger", "VAR-LiNGAM", "PCMCI+", "Baseline: all", "Baseline: empty"],
    },
    "4d": {
        "name": "Delay, slow trends, start-up (F1+F2+F10)",
        "adds": "Closed loop with 4-step web transport delay (F1), slow 0.95/0.97 states (F2), and a start-up ramp (F10).",
        "watch_for": "Delay d=4 exceeds PCMCI+ tau_max=3, slow trends inflate correlations, and the ramp breaks stationarity assumptions.",
        "switches": dict(
            step_id="4d",
            controller_closed=True,
            F1_transport_delay=True,
            F2_strong_self_dep=True,
            F10_nonstationary=True,
        ),
        "default_methods": ["Granger", "VAR-LiNGAM", "PCMCI+", "Baseline: all", "Baseline: empty"],
    },
    "4e-nonlin": {
        "name": "Multiplicative nonlinearity (F9)",
        "adds": "Open loop with observed h modulating tension gain: 0.6*(w - v)*(1 + 0.5*h). Linear correlation between h and T is zero.",
        "watch_for": "The h -> T effect has zero linear correlation, so linear tests (Granger, ParCorr PCMCI+) cannot see it. The nonlinear CMIknn test could in principle, but with the sample size it can afford here (N = 400) it misses it too and is about 250x slower.",
        "switches": dict(
            step_id="4e-nonlin",
            controller_closed=False,
            disturbance_on=True,
            hide_h=False,
            F9_mult_nonlin=True,
        ),
        "default_methods": ["Granger", "PCMCI+", "PCMCI-nonlinear", "PCMCI+ (CMIknn)", "Baseline: all", "Baseline: empty"],
    },
    "5": {
        "name": "Intervene",
        "adds": "Closed loop plus active step interventions on v_ref, u (open & closed additive), and T_ref, with twin and placebo runs.",
        "watch_for": "Compares realistic actuators-only event study (v_ref, u, T_ref) against full simulator do-interventions: active steps recover reachability cleanly but cannot separate direct arrows from chains.",
        "switches": dict(step_id="5", controller_closed=True, interventions_on=True),
        "default_methods": [
            "Event study (actuators only, placebo)",
            "Event study (placebo)",
            "Event study (twin, simulator only)",
            "Granger",
            "PCMCI+",
            "Baseline: all",
            "Baseline: empty",
        ],
    },
    "6": {
        "name": "Hidden state (HMM / Kalman bridge)",
        "adds": "True web tension T is hidden; only noisy sensor y is recorded. Optionally adds a 2-state hidden roller-wear HMM.",
        "watch_for": "T becomes a latent state in a dynamic Bayesian network. A Kalman filter recovers T from y; matrices A and C are state-space adjacency matrices.",
        "switches": dict(step_id="6", controller_closed=True, hide_T=True),
        "default_methods": ["Granger", "PCMCI+", "Baseline: all", "Baseline: empty"],
    },
    "7": {
        "name": "Root cause (which fault?)",
        "adds": "Closed loop with 4 injected faults (roller wear, sensor bias, downstream slip, hidden disturbance burst) at 3 severities.",
        "watch_for": "Compares shift-fingerprint classification against graph-based parent ranking (true vs learned graphs), and checks whether Kalman T separates sensor bias from tension faults.",
        "switches": dict(step_id="7", controller_closed=True, disturbance_on=True, hide_h=True, faults_on=True),
        "default_methods": ["Granger", "PCMCI+", "Baseline: all", "Baseline: empty"],
    },
    "8": {
        "name": "Realistic",
        "adds": "Closed loop with F1 (delay), F2 (slow states), F3 (master speed s observed), F4 (feedforward), F5 (weak link), F7 (proxy y2), F8 (PLC alarm), F10 (ramp), plus hidden disturbance h.",
        "watch_for": "Closest analogue to the real web-winding machine. PCMCI+ (0.81 -> 0.71) and VAR-LiNGAM (0.68 -> 0.59) get worse than in clean Step 4; Granger keeps the same strict F1 (0.71) but draws twice as many extra arrows (SHD 5 -> 10).",
        "switches": dict(
            step_id="8",
            controller_closed=True,
            disturbance_on=True,
            hide_h=True,
            F1_transport_delay=True,
            F2_strong_self_dep=True,
            F3_common_driver=True,
            hide_s=False,
            F4_cancelling_ff=True,
            F5_weak_link=True,
            F7_second_sensor=True,
            F8_alarm_logic=True,
            F10_nonstationary=True,
        ),
        "default_methods": ["Granger", "VAR-LiNGAM", "PCMCI+", "Baseline: all", "Baseline: empty"],
    },
}


# ---------------------------------------------------------------------------
# Verified STOP Gate A Table (Option 3 F2 DC-gain scaling, Kp=0.40, Ki=0.015)
# Generated by simulate.check_all_presets_stability() & verify_f4_cancellation()
# ---------------------------------------------------------------------------
F2_SCALED_INPUT_GAINS: Dict[str, float] = {
    "scale_v": (1.0 - 0.95) / (1.0 - 0.70),  # 0.166667
    "scale_w": (1.0 - 0.95) / (1.0 - 0.70),  # 0.166667
    "scale_T": (1.0 - 0.97) / (1.0 - 0.80),  # 0.150000
    "b_vref_v_f2": 0.50 * (1.0 - 0.95) / (1.0 - 0.70),
    "b_uw_f2": 0.50 * (1.0 - 0.95) / (1.0 - 0.70),
    "b_T_f2": 0.60 * (1.0 - 0.97) / (1.0 - 0.80),
    "g_v_f2": 0.50 * (1.0 - 0.95) / (1.0 - 0.70),
    "g_w_f2": 0.50 * (1.0 - 0.95) / (1.0 - 0.70),
    "f5_weak_gain_f2": 0.05 * (1.0 - 0.95) / (1.0 - 0.70),
    "f4_kf_both_4b_and_8": 0.60,
}

STOP_GATE_A_VERIFIED: Dict[str, Dict[str, Any]] = {
    "1":  {"cl": False, "max_eig": 0.00000, "max_abs_10k": 0.000, "stable": True},
    "2":  {"cl": False, "max_eig": 0.80000, "max_abs_10k": 17.501, "stable": True},
    "2b": {"cl": False, "max_eig": 0.80000, "max_abs_10k": 17.501, "stable": True},
    "3a": {"cl": False, "max_eig": 0.80000, "max_abs_10k": 17.501, "stable": True},
    "3b": {"cl": False, "max_eig": 0.95000, "max_abs_10k": 17.501, "stable": True},
    "4":  {"cl": True,  "max_eig": 0.97385, "max_abs_10k": 5.570, "stable": True},
    "4b": {"cl": True,  "max_eig": 0.97385, "max_abs_10k": 5.694, "stable": True},
    "4c": {"cl": True,  "max_eig": 0.97385, "max_abs_10k": 5.248, "stable": True},
    "4d": {"cl": True,  "max_eig": 0.98489, "max_abs_10k": 9.186, "stable": True},
    "5":  {"cl": True,  "max_eig": 0.97385, "max_abs_10k": 5.570, "stable": True},
    "6":  {"cl": True,  "max_eig": 0.97385, "max_abs_10k": 5.570, "stable": True},
    "7":  {"cl": True,  "max_eig": 0.97385, "max_abs_10k": 5.570, "stable": True},
    "8":  {"cl": True,  "max_eig": 0.98489, "max_abs_10k": 6.622, "stable": True},
}


def get_preset_switches(step_id: str, **overrides: Any) -> SimSwitches:
    """Build a SimSwitches instance for a named preset with optional overrides."""
    if step_id not in STEP_METADATA:
        raise ValueError(f"Unknown step preset: {step_id!r}. Valid: {STEP_ORDER}")
    kw = dict(STEP_METADATA[step_id]["switches"])
    kw.update(overrides)
    return SimSwitches(**kw)
