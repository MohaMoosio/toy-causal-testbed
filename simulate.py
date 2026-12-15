"""Simulator for the mini web-tension line toy causal test bed.

Implements:
- Static structural equations (Step 1)
- Discrete-time open-loop and incremental-PI closed-loop dynamics (Steps 2-8)
- Extra switches (sampling factor k, speed sensor noise, nonlinear tension)
- Dependency features F1-F10
- Hard do(X) interventions (cutting incoming arrows) and additive steps
- Twin runs & placebo ensembles (Step 5)
- Step 6b 2-state hidden Markov roller-wear mode
- Step 7 injected fault generator (4 faults x 3 sizes + no-fault runs)
- STOP gate A closed-loop stability analysis (eigenvalues + 10,000-step check)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import DEFAULT_PARAMS, STEP_ORDER, SimSwitches, get_preset_switches
from truth import TrueGraphResult, true_graph


@dataclass
class SimResult:
    """Output of a single simulation run."""
    data_full: pd.DataFrame          # All active variables (including hidden)
    data_obs: pd.DataFrame           # Only observed variables (passed to methods)
    truth: TrueGraphResult
    switches: SimSwitches
    meta: Dict[str, Any] = field(default_factory=dict)


def _draw_noise(
    rng: np.random.Generator,
    size: int,
    sigma: float,
    noise_type: str,
) -> np.ndarray:
    """Draw zero-mean i.i.d. noise with exact standard deviation `sigma`."""
    if sigma == 0.0:
        return np.zeros(size, dtype=float)
    if noise_type == "gaussian":
        return rng.normal(0.0, sigma, size=size)
    if noise_type == "uniform":
        half = np.sqrt(3.0) * sigma
        return rng.uniform(-half, half, size=size)
    if noise_type == "laplace":
        scale = sigma / np.sqrt(2.0)
        return rng.laplace(0.0, scale, size=size)
    raise ValueError(f"Unknown noise_type: {noise_type!r}")


def _random_steps(
    rng: np.random.Generator,
    length: int,
    hold_min: int,
    hold_max: int,
    noise_sigma: float,
    noise_type: str = "gaussian",
    scale: float = 1.0,
) -> np.ndarray:
    """Piecewise-constant random steps with small additive noise."""
    out = np.empty(length, dtype=float)
    t = 0
    while t < length:
        hold = int(rng.integers(hold_min, hold_max + 1))
        val = float(_draw_noise(rng, 1, scale, noise_type)[0])
        end = min(length, t + hold)
        out[t:end] = val
        t = end
    if noise_sigma > 0.0:
        out = out + _draw_noise(rng, length, noise_sigma, noise_type)
    return out


def get_effective_dynamics(switches: SimSwitches) -> Dict[str, float]:
    """Return effective AR and input gains, applying F2 DC-gain-preserving scaling.

    When F2_strong_self_dep is active, each state's input gains are scaled by
    (1 - a_new) / (1 - a_old) so F2 slows dynamics without altering open-loop DC gain.
    """
    a_v_old = DEFAULT_PARAMS["a_v"]
    a_w_old = DEFAULT_PARAMS["a_w"]
    a_T_old = DEFAULT_PARAMS["a_T"]

    if switches.F2_strong_self_dep:
        a_v = DEFAULT_PARAMS["f2_a_v"]
        a_w = DEFAULT_PARAMS["f2_a_w"]
        a_T = DEFAULT_PARAMS["f2_a_T"]
        scale_v = (1.0 - a_v) / (1.0 - a_v_old)
        scale_w = (1.0 - a_w) / (1.0 - a_w_old)
        scale_T = (1.0 - a_T) / (1.0 - a_T_old)
    else:
        a_v, a_w, a_T = a_v_old, a_w_old, a_T_old
        scale_v = scale_w = scale_T = 1.0

    return {
        "a_h": float(switches.a_h),
        "a_v": a_v,
        "a_w": a_w,
        "a_T": a_T,
        "b_vref_v": DEFAULT_PARAMS["b_vref_v"] * scale_v,
        "b_uw": DEFAULT_PARAMS["b_uw"] * scale_w,
        "b_T": DEFAULT_PARAMS["b_T"] * scale_T,
        "g_v": float(switches.g) * scale_v,
        "g_w": float(switches.g) * scale_w,
        "f5_gain": DEFAULT_PARAMS["f5_weak_gain"] * scale_w,
        "scale_v": scale_v,
        "scale_w": scale_w,
        "scale_T": scale_T,
    }


def compute_f4_kf(switches: SimSwitches) -> float:
    """Compute feedforward gain kf from the equations so w matches v in steady state.

    From w[t] = a_w * w[t-1] + b_uw * u[t-1], the steady-state DC gain from u to w is
    b_uw / (1 - a_w). Setting kf = (1 - a_w) / b_uw gives steady-state w = v.
    """
    if switches.f4_kf is not None:
        return float(switches.f4_kf)
    dyn = get_effective_dynamics(switches)
    return float((1.0 - dyn["a_w"]) / dyn["b_uw"])


def closed_loop_state_matrix(switches: SimSwitches) -> Tuple[np.ndarray, List[str]]:
    """Build exact linearised state-transition matrix for the closed-loop system.

    States (for delay d >= 1):
        [v[t], ..., v[t-d+1], w[t], ..., w[t-d+1], T[t], u_pi[t]] (+ h[t] if disturbance_on)
    """
    dyn = get_effective_dynamics(switches)
    a_v = dyn["a_v"]
    a_w = dyn["a_w"]
    a_T = dyn["a_T"]
    b_uw = dyn["b_uw"]
    b_T = dyn["b_T"]
    a_h = dyn["a_h"]
    g_v = dyn["g_v"]
    g_w = dyn["g_w"]
    Kp = float(switches.Kp)
    Ki = float(switches.Ki)
    d = int(switches.delay_d) if switches.F1_transport_delay else 1
    kf = compute_f4_kf(switches) if (switches.F4_cancelling_ff and switches.controller_closed) else 0.0

    names: List[str] = []
    for k in range(d):
        names.append(f"v[t-{k}]" if k > 0 else "v[t]")
    for k in range(d):
        names.append(f"w[t-{k}]" if k > 0 else "w[t]")
    names.extend(["T[t]", "u_pi[t]"])
    if switches.disturbance_on:
        names.append("h[t]")

    n = len(names)
    A = np.zeros((n, n), dtype=float)

    idx_v0 = 0
    idx_vd = d - 1          # v[t-(d-1)] in x[t-1] corresponds to v[t-d]
    idx_w0 = d
    idx_wd = 2 * d - 1      # w[t-(d-1)] in x[t-1] corresponds to w[t-d]
    idx_T = 2 * d
    idx_upi = 2 * d + 1
    idx_h = 2 * d + 2 if switches.disturbance_on else None

    # v[t] = a_v * v[t-1] + g_v * h[t-1]
    A[idx_v0, idx_v0] = a_v
    if idx_h is not None:
        A[idx_v0, idx_h] = g_v
    for k in range(1, d):
        A[idx_v0 + k, idx_v0 + k - 1] = 1.0

    # w[t] = a_w * w[t-1] + b_uw * u[t-1] + g_w * h[t-1]
    A[idx_w0, idx_w0] = a_w
    if switches.controller_closed:
        A[idx_w0, idx_upi] = b_uw
        if kf != 0.0 and d >= 2:
            A[idx_w0, idx_v0 + 1] = b_uw * kf
    if idx_h is not None:
        A[idx_w0, idx_h] = g_w
    for k in range(1, d):
        A[idx_w0 + k, idx_w0 + k - 1] = 1.0

    # T[t] = a_T * T[t-1] + b_T * w[t-d] - b_T * v[t-d]
    A[idx_T, idx_T] = a_T
    A[idx_T, idx_wd] = b_T
    A[idx_T, idx_vd] = -b_T

    # u_pi[t] = u_pi[t-1] - (Kp + Ki) * T[t] + Kp * T[t-1]
    if switches.controller_closed:
        A[idx_upi, idx_upi] = 1.0
        A[idx_upi, idx_T] = Kp - (Kp + Ki) * a_T
        A[idx_upi, idx_wd] = -(Kp + Ki) * b_T
        A[idx_upi, idx_vd] = +(Kp + Ki) * b_T

    if idx_h is not None:
        A[idx_h, idx_h] = a_h

    return A, names


def check_stability(
    switches: SimSwitches,
    sim_steps: int = DEFAULT_PARAMS["stability_steps"],
    max_abs_bound: float = DEFAULT_PARAMS["stability_max_abs"],
) -> Dict[str, Any]:
    """STOP gate A stability check: eigenvalues of A_cl + 10,000-step simulation."""
    if switches.static:
        return {
            "step_id": switches.step_id,
            "controller_closed": False,
            "max_eig_abs": 0.0,
            "eigenvalues": [],
            "eig_stable": True,
            "sim_max_abs": 0.0,
            "sim_stable": True,
            "stable": True,
        }

    A, state_names = closed_loop_state_matrix(switches)
    eigs = np.linalg.eigvals(A)
    eig_abs = np.abs(eigs)
    # Exclude the unused u_pi eigenvalue (0.0) when open loop
    max_eig = float(np.max(eig_abs)) if len(eig_abs) > 0 else 0.0
    eig_stable = bool(max_eig < 1.0 - 1e-9)

    # Run a 10,000-step simulation (with sampling_factor=1 to check fine-step physics)
    sim_sw = SimSwitches(**{**switches.to_dict(), "N": sim_steps, "sampling_factor": 1})
    sim = simulate(sim_sw)
    vals = sim.data_full.to_numpy(dtype=float)
    sim_finite = bool(np.all(np.isfinite(vals)))
    sim_max_abs = float(np.nanmax(np.abs(vals))) if sim_finite else float("inf")
    sim_stable = bool(sim_finite and sim_max_abs < max_abs_bound)

    return {
        "step_id": switches.step_id,
        "controller_closed": switches.controller_closed,
        "state_names": state_names,
        "max_eig_abs": max_eig,
        "eigenvalues": [complex(e) for e in sorted(eigs, key=lambda z: -abs(z))],
        "eig_stable": eig_stable,
        "sim_max_abs": sim_max_abs,
        "sim_stable": sim_stable,
        "stable": bool(eig_stable and sim_stable),
    }


def _simulate_static(
    switches: SimSwitches,
    do_interventions: Optional[Dict[str, np.ndarray]] = None,
) -> SimResult:
    """Simulate independent static samples (Step 1, and Step 3b static analogue)."""
    rng = np.random.default_rng(switches.seed)
    N = int(switches.N)
    sigma = float(switches.sigma)
    nt = switches.noise_type
    do_map = do_interventions or {}

    truth = true_graph(switches)
    cols: Dict[str, np.ndarray] = {}

    if switches.disturbance_on:
        h = _draw_noise(rng, N, 1.0, nt)
        if "h" in do_map:
            h = np.asarray(do_map["h"], dtype=float)
        cols["h"] = h
    else:
        h = np.zeros(N, dtype=float)

    if switches.F3_common_driver:
        s = _draw_noise(rng, N, 1.0, nt)
        if "s" in do_map:
            s = np.asarray(do_map["s"], dtype=float)
        cols["s"] = s
    else:
        s = np.zeros(N, dtype=float)

    v_ref = (s + _draw_noise(rng, N, sigma, nt)) if switches.F3_common_driver else _draw_noise(rng, N, 1.0, nt)
    if "v_ref" in do_map:
        v_ref = np.asarray(do_map["v_ref"], dtype=float)

    u = (DEFAULT_PARAMS["f3_u_gain"] * s + _draw_noise(rng, N, 1.0, nt)) if switches.F3_common_driver else _draw_noise(rng, N, 1.0, nt)
    if "u" in do_map:
        u = np.asarray(do_map["u"], dtype=float)

    v = DEFAULT_PARAMS["static_b_vref_v"] * v_ref + (switches.g * h if switches.disturbance_on else 0.0) + _draw_noise(rng, N, sigma, nt)
    if "v" in do_map:
        v = np.asarray(do_map["v"], dtype=float)

    w = (
        DEFAULT_PARAMS["static_b_uw"] * u
        + (switches.g * h if switches.disturbance_on else 0.0)
        + (DEFAULT_PARAMS["f5_weak_gain"] * v_ref if switches.F5_weak_link else 0.0)
        + _draw_noise(rng, N, sigma, nt)
    )
    if "w" in do_map:
        w = np.asarray(do_map["w"], dtype=float)

    diff = w - v
    drive = (
        DEFAULT_PARAMS["static_b_T"] * np.tanh(2.0 * diff) / 2.0
        if switches.nonlinear_tension
        else DEFAULT_PARAMS["static_b_T"] * diff
    )
    if switches.F9_mult_nonlin and switches.disturbance_on:
        drive = drive * (1.0 + DEFAULT_PARAMS["f9_mult_coeff"] * h)
    T = drive + _draw_noise(rng, N, sigma, nt)
    if "T" in do_map:
        T = np.asarray(do_map["T"], dtype=float)

    sigma_y = DEFAULT_PARAMS["sigma_y_det"] if switches.F6_near_det_sensor else sigma
    y = T + _draw_noise(rng, N, sigma_y, nt)
    if "y" in do_map:
        y = np.asarray(do_map["y"], dtype=float)

    cols.update({"v_ref": v_ref, "v": v, "u": u, "w": w, "T": T, "y": y})
    if switches.F7_second_sensor:
        cols["y2"] = T + _draw_noise(rng, N, sigma, nt)
    if switches.F8_alarm_logic:
        cols["a"] = (y > DEFAULT_PARAMS["f8_alarm_thresh"]).astype(float)

    if switches.speed_sensor_noise:
        cols["v"] = cols["v"] + _draw_noise(rng, N, float(switches.sigma_m), nt)
        cols["w"] = cols["w"] + _draw_noise(rng, N, float(switches.sigma_m), nt)

    df_full = pd.DataFrame({var: cols[var] for var in truth.variables})
    df_obs = df_full[truth.observed_vars].copy()
    return SimResult(
        data_full=df_full,
        data_obs=df_obs,
        truth=truth,
        switches=switches,
        meta={"static": True, "N": N},
    )


def simulate(
    switches: SimSwitches,
    *,
    burn_in: Optional[int] = None,
    do_interventions: Optional[Dict[str, Tuple[int, np.ndarray | float]]] = None,
    additive_steps: Optional[Dict[str, Tuple[int, float]]] = None,
    fault: Optional[Dict[str, Any]] = None,
) -> SimResult:
    """Run one simulation (static or time-series) with optional do/step/fault hooks.

    Parameters
    ----------
    switches:
        SimSwitches object defining the system configuration and seed.
    burn_in:
        Fine steps simulated before keeping data (defaults to config burn_in).
    do_interventions:
        Mapping var -> (start_idx_after_burnin, value_or_array). Replaces var's equation
        for t >= burn_in + start_idx (true do(X), cutting all incoming arrows).
    additive_steps:
        Mapping target -> (start_idx_after_burnin, delta). Adds +delta to target
        ("v_ref", "u", "T_ref") for t >= burn_in + start_idx without cutting feedback.
    fault:
        Optional dict {"type": str, "onset": int, "value": float} for Step 7 faults.
    """
    if switches.static:
        static_do: Dict[str, np.ndarray] = {}
        if do_interventions:
            for k, (start, val) in do_interventions.items():
                arr = np.full(int(switches.N), val, dtype=float) if np.ndim(val) == 0 else np.asarray(val, dtype=float)
                static_do[k] = arr
        return _simulate_static(switches, do_interventions=static_do)

    rng = np.random.default_rng(switches.seed)
    truth = true_graph(switches)

    k_sub = max(1, int(switches.sampling_factor))
    N_out = int(switches.N)
    b_in = int(DEFAULT_PARAMS["burn_in"] if burn_in is None else burn_in)
    total_len = b_in + N_out * k_sub

    sigma = float(switches.sigma)
    nt = switches.noise_type
    sigma_y = DEFAULT_PARAMS["sigma_y_det"] if switches.F6_near_det_sensor else sigma

    dyn = get_effective_dynamics(switches)
    a_h = dyn["a_h"]
    a_v = dyn["a_v"]
    a_w = dyn["a_w"]
    a_T = dyn["a_T"]
    b_vref_v = dyn["b_vref_v"]
    b_uw = dyn["b_uw"]
    b_T = dyn["b_T"]
    g_v = dyn["g_v"]
    g_w = dyn["g_w"]
    Kp = float(switches.Kp)
    Ki = float(switches.Ki)
    T_ref_base = float(switches.T_ref)
    d = int(switches.delay_d) if switches.F1_transport_delay else 1
    kf = compute_f4_kf(switches) if (switches.F4_cancelling_ff and switches.controller_closed) else 0.0

    # Pre-draw all random sequences in a fixed order so twin runs share exact noise
    in_sigma = min(DEFAULT_PARAMS["input_noise_sigma"], sigma) if sigma < DEFAULT_PARAMS["input_noise_sigma"] else DEFAULT_PARAMS["input_noise_sigma"]
    v_ref_raw = _random_steps(
        rng, total_len, DEFAULT_PARAMS["step_hold_min"], DEFAULT_PARAMS["step_hold_max"],
        noise_sigma=in_sigma, noise_type=nt, scale=1.0,
    )
    u_raw = _random_steps(
        rng, total_len, DEFAULT_PARAMS["step_hold_min"], DEFAULT_PARAMS["step_hold_max"],
        noise_sigma=in_sigma, noise_type=nt, scale=1.0,
    )
    s_raw = _random_steps(
        rng, total_len, DEFAULT_PARAMS["s_hold_min"], DEFAULT_PARAMS["s_hold_max"],
        noise_sigma=in_sigma * 0.5, noise_type=nt, scale=0.8,
    )
    v_ref_trim = _random_steps(
        rng, total_len, DEFAULT_PARAMS["step_hold_min"], DEFAULT_PARAMS["step_hold_max"],
        noise_sigma=in_sigma, noise_type=nt, scale=0.4,
    )

    sigma_u = float(switches.sigma_u)
    # In exact zero/near-zero noise unit tests (sigma < 1e-4), scale actuator noise with sigma
    sigma_u_eff = min(sigma_u, sigma) if sigma < 1e-4 else sigma_u

    e_h = _draw_noise(rng, total_len, sigma, nt)
    e_v = _draw_noise(rng, total_len, sigma, nt)
    e_w = _draw_noise(rng, total_len, sigma, nt)
    e_T = _draw_noise(rng, total_len, sigma, nt)
    e_y = _draw_noise(rng, total_len, sigma_y, nt)
    e_y2 = _draw_noise(rng, total_len, sigma, nt)
    e_u = _draw_noise(rng, total_len, sigma_u_eff, nt)
    e_vm = _draw_noise(rng, total_len, float(switches.sigma_m), nt)
    e_wm = _draw_noise(rng, total_len, float(switches.sigma_m), nt)

    # Optional Step 6b 2-state HMM roller wear mode (0=healthy, 1=worn)
    wear_mode = np.zeros(total_len, dtype=int)
    if switches.hmm_wear_on:
        p00 = DEFAULT_PARAMS["hmm_p_stay_healthy"]
        p11 = DEFAULT_PARAMS["hmm_p_stay_worn"]
        u_hmm = rng.random(total_len)
        for t in range(1, total_len):
            if wear_mode[t - 1] == 0:
                wear_mode[t] = 0 if u_hmm[t] < p00 else 1
            else:
                wear_mode[t] = 1 if u_hmm[t] < p11 else 0

    # F10 start-up ramp: 0 -> 2 starting halfway through the recorded window
    ramp = np.zeros(total_len, dtype=float)
    if switches.F10_nonstationary:
        half = b_in + (N_out * k_sub) // 2
        ramp_len = total_len - half
        if ramp_len > 1:
            ramp[half:] = np.linspace(0.0, DEFAULT_PARAMS["f10_ramp_target"], ramp_len)

    # Optional known regime changes (4 blocks of step shifts in v_ref / s / open-loop u for ICP)
    reg_vref = np.zeros(total_len, dtype=float)
    reg_s = np.zeros(total_len, dtype=float)
    reg_u_open = np.zeros(total_len, dtype=float)
    env_labels_out: Optional[np.ndarray] = None
    env_source: Optional[str] = None
    env_description: Optional[str] = None
    if switches.regime_changes:
        n_blk = int(DEFAULT_PARAMS["regime_n_blocks"])
        v_shifts = DEFAULT_PARAMS["regime_vref_shifts"]
        s_shifts = DEFAULT_PARAMS["regime_s_shifts"]
        u_shifts = DEFAULT_PARAMS["regime_u_open_shifts"]
        env_labels_out = np.zeros(N_out, dtype=int)
        for blk in range(n_blk):
            lo_o = (blk * N_out) // n_blk
            hi_o = ((blk + 1) * N_out) // n_blk if blk < n_blk - 1 else N_out
            env_labels_out[lo_o:hi_o] = blk
            lo_f = b_in + lo_o * k_sub
            hi_f = b_in + hi_o * k_sub
            reg_vref[lo_f:hi_f] = float(v_shifts[blk % len(v_shifts)])
            reg_s[lo_f:hi_f] = float(s_shifts[blk % len(s_shifts)])
            reg_u_open[lo_f:hi_f] = float(u_shifts[blk % len(u_shifts)])
        env_source = "regime_changes"
        env_description = f"{n_blk} known regime blocks (step shifts in v_ref" + (" and s)" if switches.F3_common_driver else ", and open-loop u)" if not switches.controller_closed else ")")
    elif switches.F10_nonstationary:
        env_labels_out = (np.arange(N_out) >= (N_out // 2)).astype(int)
        env_source = "F10_nonstationary"
        env_description = "2 regimes from F10: steady state (first half) vs start-up ramp (second half)"

    # Build do(X) and additive step schedules in fine-time coordinates
    do_arrays: Dict[str, Tuple[int, np.ndarray]] = {}
    if do_interventions:
        for var, (start_idx, val) in do_interventions.items():
            start_fine = b_in + int(start_idx) * k_sub
            if np.ndim(val) == 0:
                arr = np.full(total_len, float(val), dtype=float)
            else:
                v_arr = np.asarray(val, dtype=float)
                arr = np.zeros(total_len, dtype=float)
                if len(v_arr) == total_len:
                    arr[:] = v_arr
                elif len(v_arr) == N_out:
                    arr[b_in:] = np.repeat(v_arr, k_sub)
                else:
                    n_copy = min(len(v_arr), total_len - start_fine)
                    arr[start_fine : start_fine + n_copy] = v_arr[:n_copy]
            do_arrays[var] = (start_fine, arr)

    add_v_ref = np.zeros(total_len, dtype=float)
    add_u = np.zeros(total_len, dtype=float)
    add_Tref = np.zeros(total_len, dtype=float)
    if additive_steps:
        for target, (start_idx, delta) in additive_steps.items():
            sf = b_in + int(start_idx) * k_sub
            if target == "v_ref":
                add_v_ref[sf:] += float(delta)
            elif target == "u":
                add_u[sf:] += float(delta)
            elif target == "T_ref":
                add_Tref[sf:] += float(delta)
            else:
                raise ValueError(f"Unsupported additive step target: {target!r}")

    fault_type = fault["type"] if fault else None
    fault_onset_fine = (b_in + int(fault["onset"]) * k_sub) if fault else total_len + 1
    fault_val = float(fault["value"]) if fault else 0.0

    # Allocate state trajectories
    s = np.zeros(total_len, dtype=float)
    v_ref = np.zeros(total_len, dtype=float)
    v = np.zeros(total_len, dtype=float)
    u = np.zeros(total_len, dtype=float)
    u_pi = np.zeros(total_len, dtype=float)
    w = np.zeros(total_len, dtype=float)
    T = np.zeros(total_len, dtype=float)
    y = np.zeros(total_len, dtype=float)
    y2 = np.zeros(total_len, dtype=float)
    a = np.zeros(total_len, dtype=float)
    h = np.zeros(total_len, dtype=float)
    err = np.zeros(total_len, dtype=float)

    f3_gain = DEFAULT_PARAMS["f3_u_gain"]
    f5_gain = dyn["f5_gain"]
    f8_thresh = DEFAULT_PARAMS["f8_alarm_thresh"]
    f8_step = DEFAULT_PARAMS["f8_alarm_step"]
    f9_coeff = DEFAULT_PARAMS["f9_mult_coeff"]
    worn_factor = DEFAULT_PARAMS["hmm_worn_gain_factor"]

    start_t = max(1, d)
    for t in range(start_t, total_len):
        # 1. Hidden disturbance h
        if switches.disturbance_on:
            h_val = a_h * h[t - 1] + e_h[t]
            if fault_type == "disturbance_burst" and t == fault_onset_fine:
                h_val += fault_val
            h[t] = h_val
        if "h" in do_arrays and t >= do_arrays["h"][0]:
            h[t] = do_arrays["h"][1][t]

        # 2. Master speed reference s (F3)
        if switches.F3_common_driver:
            s[t] = s_raw[t] + ramp[t] + reg_s[t]
        if "s" in do_arrays and t >= do_arrays["s"][0]:
            s[t] = do_arrays["s"][1][t]

        # 3. Upstream motor command v_ref
        if switches.F3_common_driver:
            v_ref[t] = s[t] + v_ref_trim[t] + reg_vref[t] + add_v_ref[t]
        else:
            v_ref[t] = v_ref_raw[t] + (ramp[t] if switches.F10_nonstationary else 0.0) + reg_vref[t] + add_v_ref[t]
        if "v_ref" in do_arrays and t >= do_arrays["v_ref"][0]:
            v_ref[t] = do_arrays["v_ref"][1][t]

        # 4. Upstream roller speed v
        b_vref_v_t = b_vref_v
        if switches.hmm_wear_on and wear_mode[t] == 1:
            b_vref_v_t = b_vref_v * worn_factor
        if fault_type == "roller_wear" and t >= fault_onset_fine:
            b_vref_v_t = fault_val * dyn["scale_v"]
        v[t] = (
            a_v * v[t - 1]
            + b_vref_v_t * v_ref[t - 1]
            + (g_v * h[t - 1] if switches.disturbance_on else 0.0)
            + e_v[t]
        )
        if "v" in do_arrays and t >= do_arrays["v"][0]:
            v[t] = do_arrays["v"][1][t]

        # 5. Downstream roller speed w
        b_uw_t = b_uw
        if fault_type == "downstream_slip" and t >= fault_onset_fine:
            b_uw_t = fault_val * dyn["scale_w"]
        w[t] = (
            a_w * w[t - 1]
            + b_uw_t * u[t - 1]
            + (g_w * h[t - 1] if switches.disturbance_on else 0.0)
            + (f5_gain * v_ref[t - 1] if switches.F5_weak_link else 0.0)
            + e_w[t]
        )
        if "w" in do_arrays and t >= do_arrays["w"][0]:
            w[t] = do_arrays["w"][1][t]

        # 6. Web tension T
        diff = w[t - d] - v[t - d]
        if switches.nonlinear_tension:
            drive = b_T * np.tanh(2.0 * diff) / 2.0
        else:
            drive = b_T * diff
        if switches.F9_mult_nonlin and switches.disturbance_on:
            drive = drive * (1.0 + f9_coeff * h[t - 1])
        T[t] = a_T * T[t - 1] + drive + e_T[t]
        if "T" in do_arrays and t >= do_arrays["T"][0]:
            T[t] = do_arrays["T"][1][t]

        # 7. Tension sensor y (instantaneous)
        bias_t = fault_val if (fault_type == "sensor_bias" and t >= fault_onset_fine) else 0.0
        y[t] = T[t] + e_y[t] + bias_t
        if "y" in do_arrays and t >= do_arrays["y"][0]:
            y[t] = do_arrays["y"][1][t]

        # 8. Second proxy sensor y2 (F7)
        if switches.F7_second_sensor:
            y2[t] = T[t - 1] + e_y2[t]

        # 9. Binary PLC alarm a (F8)
        if switches.F8_alarm_logic:
            a[t] = 1.0 if y[t] > f8_thresh else 0.0

        # 10. Controller command u
        if switches.controller_closed:
            T_ref_t = T_ref_base + add_Tref[t]
            err[t] = T_ref_t - y[t]
            u_pi[t] = u_pi[t - 1] + Kp * (err[t] - err[t - 1]) + Ki * err[t]
            u[t] = (
                u_pi[t]
                + (f3_gain * s[t] if switches.F3_common_driver else 0.0)
                + (kf * v[t - 1] if switches.F4_cancelling_ff else 0.0)
                + (f8_step * a[t] if switches.F8_alarm_logic else 0.0)
                + add_u[t]
                + e_u[t]
            )
        else:
            u[t] = (
                u_raw[t]
                + (f3_gain * s[t] if switches.F3_common_driver else 0.0)
                + reg_u_open[t]
                + add_u[t]
            )
        if "u" in do_arrays and t >= do_arrays["u"][0]:
            u[t] = do_arrays["u"][1][t]

    # Apply speed sensor measurement noise to observed readings only
    v_rec = v + e_vm if switches.speed_sensor_noise else v
    w_rec = w + e_wm if switches.speed_sensor_noise else w

    # Slice post-burn-in and subsample by k
    sl = slice(b_in, total_len, k_sub)
    all_cols = {
        "s": s[sl],
        "v_ref": v_ref[sl],
        "v": v_rec[sl],
        "u": u[sl],
        "w": w_rec[sl],
        "T": T[sl],
        "y": y[sl],
        "y2": y2[sl],
        "a": a[sl],
        "h": h[sl],
    }

    df_full = pd.DataFrame({var: all_cols[var] for var in truth.variables})
    df_obs = df_full[truth.observed_vars].copy()

    meta: Dict[str, Any] = {
        "static": False,
        "N": len(df_full),
        "sampling_factor": k_sub,
        "delay_d": d,
        "kf": kf,
    }
    if env_labels_out is not None:
        meta["environments"] = env_labels_out
        meta["env_source"] = env_source
        meta["env_description"] = env_description
    if switches.hmm_wear_on:
        meta["wear_mode"] = wear_mode[sl]
    if fault:
        meta["fault"] = dict(fault)
    if additive_steps:
        meta["additive_steps"] = dict(additive_steps)
    if do_interventions:
        meta["do_interventions"] = {k: v[0] for k, v in do_interventions.items()}

    return SimResult(
        data_full=df_full,
        data_obs=df_obs,
        truth=truth,
        switches=switches,
        meta=meta,
    )


def verify_f4_cancellation(switches: SimSwitches) -> Dict[str, float]:
    """Verify F4 feedforward cancellation: total effect of a step in v on T vs open loop."""
    kf = compute_f4_kf(switches)
    base_kw = {
        **switches.to_dict(),
        "N": 400,
        "sigma": 0.0,
        "sampling_factor": 1,
        "F10_nonstationary": False,
    }
    # Open loop, no F4: step do(v = 1.0) at t=100 vs do(v = 0.0)
    sw_open = SimSwitches(**{**base_kw, "controller_closed": False, "F4_cancelling_ff": False})
    r_open_0 = simulate(sw_open, burn_in=50, do_interventions={"v": (0, 0.0), "u": (0, 0.0)})
    r_open_1 = simulate(sw_open, burn_in=50, do_interventions={"v": (100, 1.0), "u": (0, 0.0)})
    diff_open = r_open_1.data_full["T"].to_numpy() - r_open_0.data_full["T"].to_numpy()

    # Closed loop with F4
    sw_f4 = SimSwitches(**{**base_kw, "controller_closed": True, "F4_cancelling_ff": True, "f4_kf": kf})
    r_f4_0 = simulate(sw_f4, burn_in=50, do_interventions={"v": (0, 0.0)})
    r_f4_1 = simulate(sw_f4, burn_in=50, do_interventions={"v": (100, 1.0)})
    diff_f4 = r_f4_1.data_full["T"].to_numpy() - r_f4_0.data_full["T"].to_numpy()

    # Closed loop without F4 (for comparison)
    sw_cl = SimSwitches(**{**base_kw, "controller_closed": True, "F4_cancelling_ff": False})
    r_cl_0 = simulate(sw_cl, burn_in=50, do_interventions={"v": (0, 0.0)})
    r_cl_1 = simulate(sw_cl, burn_in=50, do_interventions={"v": (100, 1.0)})
    diff_cl = r_cl_1.data_full["T"].to_numpy() - r_cl_0.data_full["T"].to_numpy()

    win_trans = slice(100, 140)
    win_ss = slice(350, 400)
    open_l1 = float(np.mean(np.abs(diff_open[win_trans])))
    f4_l1 = float(np.mean(np.abs(diff_f4[win_trans])))
    cl_l1 = float(np.mean(np.abs(diff_cl[win_trans])))

    open_peak = float(np.max(np.abs(diff_open[win_trans])))
    f4_peak = float(np.max(np.abs(diff_f4[win_trans])))
    cl_peak = float(np.max(np.abs(diff_cl[win_trans])))

    open_ss = float(np.mean(np.abs(diff_open[win_ss])))
    f4_ss = float(np.mean(np.abs(diff_f4[win_ss])))

    return {
        "kf": kf,
        "open_mean_abs_T": open_l1,
        "cl_mean_abs_T": cl_l1,
        "f4_mean_abs_T": f4_l1,
        "open_peak_abs_T": open_peak,
        "f4_peak_abs_T": f4_peak,
        "open_ss_abs_T": open_ss,
        "f4_ss_abs_T": f4_ss,
        "f4_vs_open_pct": 100.0 * f4_l1 / max(open_l1, 1e-12),
        "f4_peak_vs_open_pct": 100.0 * f4_peak / max(open_peak, 1e-12),
        "f4_ss_vs_open_pct": 100.0 * f4_ss / max(open_ss, 1e-12),
        "cl_vs_open_pct": 100.0 * cl_l1 / max(open_l1, 1e-12),
        "f4_vs_cl_pct": 100.0 * f4_l1 / max(cl_l1, 1e-12),
    }


def simulate_interventions(
    switches: SimSwitches,
    targets: Optional[List[str]] = None,
    n_repeats: Optional[int] = None,
    n_placebos: Optional[int] = None,
    run_length: Optional[int] = None,
    step_size: Optional[float] = None,
) -> Dict[str, Any]:
    """Generate Step 5 intervention datasets (stepped, twin, and placebo runs).

    Supported targets:
    - "v_ref": step on upstream motor command
    - "u_open": step on u with loop open (or do-cut u)
    - "u_closed_additive": setpoint-style additive step on top of PI controller output u
    - "T_ref": setpoint step on T_ref (closed loop)
    - Any observed variable name via do(X) when requested
    """
    n_rep = int(DEFAULT_PARAMS["interv_n_repeats"] if n_repeats is None else n_repeats)
    n_pla = int(DEFAULT_PARAMS["interv_n_placebos"] if n_placebos is None else n_placebos)
    L = int(DEFAULT_PARAMS["interv_run_length"] if run_length is None else run_length)
    delta = float(DEFAULT_PARAMS["interv_step_size"] if step_size is None else step_size)
    t_min = int(DEFAULT_PARAMS["interv_step_min"])
    t_max = int(DEFAULT_PARAMS["interv_step_max"])

    if targets is None:
        if switches.controller_closed:
            targets = ["v_ref", "u_closed_additive", "u_open", "T_ref"]
        else:
            targets = ["v_ref", "u_open"]

    rng = np.random.default_rng(switches.seed + 10000)

    # 1. Placebo runs (calm runs with no step)
    placebos: List[Dict[str, Any]] = []
    for i in range(n_pla):
        run_seed = int(rng.integers(1, 2**31 - 1))
        fake_step = int(rng.integers(t_min, t_max + 1))
        sw_i = SimSwitches(**{**switches.to_dict(), "N": L, "seed": run_seed})
        res = simulate(sw_i)
        placebos.append({"step_t": fake_step, "data_obs": res.data_obs, "data_full": res.data_full})

    # 2. Stepped + exact Twin runs per target
    by_target: Dict[str, List[Dict[str, Any]]] = {}
    for tgt in targets:
        runs: List[Dict[str, Any]] = []
        for i in range(n_rep):
            run_seed = int(rng.integers(1, 2**31 - 1))
            step_t = int(rng.integers(t_min, t_max + 1))
            if tgt == "u_open":
                sw_i = SimSwitches(**{**switches.to_dict(), "controller_closed": False, "N": L, "seed": run_seed})
                twin = simulate(sw_i)
                stepped = simulate(sw_i, additive_steps={"u": (step_t, delta)})
            elif tgt == "u_closed_additive":
                sw_i = SimSwitches(**{**switches.to_dict(), "N": L, "seed": run_seed})
                twin = simulate(sw_i)
                stepped = simulate(sw_i, additive_steps={"u": (step_t, delta)})
            elif tgt in ("v_ref", "T_ref"):
                sw_i = SimSwitches(**{**switches.to_dict(), "N": L, "seed": run_seed})
                twin = simulate(sw_i)
                stepped = simulate(sw_i, additive_steps={tgt: (step_t, delta)})
            else:
                # Generic hard do(X) step relative to twin value at step_t
                sw_i = SimSwitches(**{**switches.to_dict(), "N": L, "seed": run_seed})
                twin = simulate(sw_i)
                base_val = float(twin.data_full[tgt].iloc[step_t])
                stepped = simulate(sw_i, do_interventions={tgt: (step_t, base_val + delta)})

            runs.append({
                "seed": run_seed,
                "step_t": step_t,
                "stepped_obs": stepped.data_obs,
                "twin_obs": twin.data_obs,
                "stepped_full": stepped.data_full,
                "twin_full": twin.data_full,
            })
        by_target[tgt] = runs

    return {
        "targets": targets,
        "by_target": by_target,
        "placebos": placebos,
        "step_size": delta,
        "run_length": L,
        "observed_vars": true_graph(switches).observed_vars,
    }


def simulate_fault_dataset(
    switches: SimSwitches,
    n_runs: Optional[int] = None,
    n_nofault: Optional[int] = None,
    run_length: Optional[int] = None,
) -> Dict[str, Any]:
    """Generate Step 7 fault dataset: 4 fault types x 3 sizes + no-fault runs."""
    n_r = int(DEFAULT_PARAMS["fault_n_runs"] if n_runs is None else n_runs)
    n_nf = int(DEFAULT_PARAMS["fault_n_nofault"] if n_nofault is None else n_nofault)
    L = int(DEFAULT_PARAMS["fault_run_length"] if run_length is None else run_length)
    t_min = int(DEFAULT_PARAMS["fault_onset_min"])
    t_max = int(DEFAULT_PARAMS["fault_onset_max"])

    rng = np.random.default_rng(switches.seed + 20000)
    fault_sizes = DEFAULT_PARAMS["fault_sizes"]
    fault_types = ["roller_wear", "sensor_bias", "downstream_slip", "disturbance_burst"]

    # Ensure closed loop and disturbance_on (hidden) so disturbance_burst works
    base_dict = {
        **switches.to_dict(),
        "controller_closed": True,
        "disturbance_on": True,
        "hide_h": True,
        "N": L,
    }

    nofault_runs: List[Dict[str, Any]] = []
    for _ in range(n_nf):
        run_seed = int(rng.integers(1, 2**31 - 1))
        onset = int(rng.integers(t_min, t_max + 1))
        res = simulate(SimSwitches(**{**base_dict, "seed": run_seed}))
        nofault_runs.append({
            "fault_type": "none",
            "size": "none",
            "onset": onset,
            "data_obs": res.data_obs,
            "data_full": res.data_full,
        })

    fault_runs: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        sz: {ft: [] for ft in fault_types} for sz in fault_sizes
    }
    for sz, spec in fault_sizes.items():
        for ft in fault_types:
            val = spec[ft]
            for _ in range(n_r):
                run_seed = int(rng.integers(1, 2**31 - 1))
                onset = int(rng.integers(t_min, t_max + 1))
                res = simulate(
                    SimSwitches(**{**base_dict, "seed": run_seed}),
                    fault={"type": ft, "onset": onset, "value": val},
                )
                fault_runs[sz][ft].append({
                    "fault_type": ft,
                    "size": sz,
                    "onset": onset,
                    "value": val,
                    "data_obs": res.data_obs,
                    "data_full": res.data_full,
                })

    return {
        "fault_types": fault_types,
        "sizes": list(fault_sizes.keys()),
        "fault_runs": fault_runs,
        "nofault_runs": nofault_runs,
        "observed_vars": true_graph(SimSwitches(**base_dict)).observed_vars,
    }


def check_all_presets_stability() -> List[Dict[str, Any]]:
    """Run STOP gate A across every preset in STEP_ORDER."""
    results = []
    for step_id in STEP_ORDER:
        sw = get_preset_switches(step_id)
        results.append(check_stability(sw))
    return results
