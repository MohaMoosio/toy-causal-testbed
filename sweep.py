"""Shared Parameter Sweep & Arrow Stability engine (Part C).

Provides:
- SWEEP_PARAMS registry covering all 12 sweepable settings (sim, method, intervention)
- Runtime estimator with >2 minute confirmation flag
- Moving-block bootstrap (time series) and plain bootstrap (i.i.d.) resamplers
- run_sweep_engine() producing a tidy DataFrame (value x seed x method, counts, F1, SHD,
  runtime, and drawn adjacency matrix) with clean cancellation support
- SweepJob background-thread runner for live progress + responsive Cancel in Streamlit
- Computed break-point detector (first setting where mean F1 drops > 0.1 from best)
- Arrow stability heatmaps, sorted arrow tables, and X%-threshold stability selection
"""
from __future__ import annotations

import copy
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from config import (
    DEFAULT_PARAMS,
    METHOD_DATA_TYPE,
    SimSwitches,
    method_label,
)
from methods import MethodResult
from methods.runner import run_method
from scoring import ScoreSummary, mean_ci95, score_graph
from simulate import SimResult, simulate, simulate_interventions
from stamp import build_stamp
from truth import TrueGraphResult
from ui_helpers import fmt_pct, fmt_runtime, fmt_score
from workspace import get_method_cfg_override

# ---------------------------------------------------------------------------
# Sweepable Parameter Registry (Part C1)
# ---------------------------------------------------------------------------
SWEEP_PARAMS: Dict[str, Dict[str, Any]] = {
    "N": {
        "label": "Sample size N",
        "kind": "sim",
        "dtype": "int",
        "min_val": 100,
        "max_val": 20000,
        "default_start": 300,
        "default_stop": 5000,
        "default_points": 6,
        "default_spacing": "log",
        "help": "Number of recorded samples N. Tests finite-sample statistical power.",
    },
    "sigma": {
        "label": "Process & sensor noise sigma",
        "kind": "sim",
        "dtype": "float",
        "min_val": 0.005,
        "max_val": 2.0,
        "default_start": 0.02,
        "default_stop": 0.50,
        "default_points": 6,
        "default_spacing": "linear",
        "help": "Standard deviation of independent noise terms e_*.",
    },
    "sigma_m": {
        "label": "Speed sensor noise sigma_m",
        "kind": "sim",
        "dtype": "float",
        "min_val": 0.0,
        "max_val": 1.0,
        "default_start": 0.0,
        "default_stop": 0.40,
        "default_points": 5,
        "default_spacing": "linear",
        "help": "Measurement noise on roller speeds v and w (enables speed_sensor_noise when > 0).",
    },
    "alpha": {
        "label": "Significance level alpha / pc_alpha",
        "kind": "method",
        "dtype": "float",
        "min_val": 0.0001,
        "max_val": 0.25,
        "default_start": 0.001,
        "default_stop": 0.10,
        "default_points": 5,
        "default_spacing": "log",
        "help": "Test threshold alpha (PC, FCI, Granger), pc_alpha (PCMCI+, LPCMCI), fdr_alpha (Event study).",
    },
    "max_lag": {
        "label": "Max lag (tau_max / VAR lags)",
        "kind": "method",
        "dtype": "int",
        "min_val": 1,
        "max_val": 10,
        "default_start": 1,
        "default_stop": 6,
        "default_points": 6,
        "default_spacing": "linear",
        "help": "Sets tau_max for PCMCI+/LPCMCI, maxlags for Granger, and lags for VAR-LiNGAM.",
    },
    "Kp": {
        "label": "Controller proportional gain Kp",
        "kind": "sim",
        "dtype": "float",
        "min_val": 0.0,
        "max_val": 1.5,
        "default_start": 0.05,
        "default_stop": 0.60,
        "default_points": 6,
        "default_spacing": "linear",
        "help": "Proportional gain Kp of the incremental PI tension controller (closed loop).",
    },
    "Ki": {
        "label": "Controller integral gain Ki",
        "kind": "sim",
        "dtype": "float",
        "min_val": 0.0,
        "max_val": 0.20,
        "default_start": 0.0,
        "default_stop": 0.05,
        "default_points": 6,
        "default_spacing": "linear",
        "help": "Integral gain Ki of the incremental PI tension controller (closed loop).",
    },
    "delay_d": {
        "label": "Transport delay d (samples)",
        "kind": "sim",
        "dtype": "int",
        "min_val": 1,
        "max_val": 8,
        "default_start": 1,
        "default_stop": 6,
        "default_points": 6,
        "default_spacing": "linear",
        "help": "Web travel delay d between rollers (enables F1_transport_delay).",
    },
    "g": {
        "label": "Hidden disturbance strength g",
        "kind": "sim",
        "dtype": "float",
        "min_val": 0.0,
        "max_val": 2.5,
        "default_start": 0.0,
        "default_stop": 1.5,
        "default_points": 6,
        "default_spacing": "linear",
        "help": "Coupling strength g of hidden disturbance h into v and w (enables disturbance_on when > 0).",
    },
    "sampling_factor": {
        "label": "Sampling factor k",
        "kind": "sim",
        "dtype": "int",
        "min_val": 1,
        "max_val": 15,
        "default_start": 1,
        "default_stop": 10,
        "default_points": 5,
        "default_spacing": "linear",
        "help": "Logger subsampling factor k (keeps every k-th simulated sample).",
    },
    "interv_step_size": {
        "label": "Intervention step size (Step 5)",
        "kind": "interv",
        "dtype": "float",
        "min_val": 0.1,
        "max_val": 5.0,
        "default_start": 0.2,
        "default_stop": 2.0,
        "default_points": 6,
        "default_spacing": "linear",
        "help": "Step amplitude delta applied during Step 5 active interventions.",
    },
    "interv_n_repeats": {
        "label": "Intervention repeats (Step 5)",
        "kind": "interv",
        "dtype": "int",
        "min_val": 3,
        "max_val": 80,
        "default_start": 5,
        "default_stop": 40,
        "default_points": 6,
        "default_spacing": "linear",
        "help": "Number of repeated step interventions per target in Event study.",
    },
}

# Approximate per-run baseline seconds on N=5000, V=6 (calibrated from 20-seed benchmark)
_APPROX_BASE_SEC: Dict[str, float] = {
    "PC": 0.04,
    "FCI": 0.12,
    "GES": 0.08,
    "DirectLiNGAM": 0.05,
    "Granger": 0.05,
    "VAR-LiNGAM": 0.16,
    "PCMCI+": 0.45,
    "PCMCI": 2.10,
    "PCMCI-nonlinear": 12.0,
    "PCMCI+ (ParCorr, matched)": 0.12,
    "PCMCI+ (CMIknn)": 32.0,
    "LPCMCI": 2.4,
    "CCM": 0.30,
    "ICP": 0.35,
    "SINDy": 0.04,
    "DYNOTEARS": 0.45,
    "Event study (actuators only, placebo)": 0.35,
    "Event study (placebo)": 0.65,
    "Event study (twin, simulator only)": 0.65,
    "Baseline: all": 0.001,
    "Baseline: empty": 0.001,
}


def generate_sweep_values(
    param_key: str,
    start: float,
    stop: float,
    n_points: int,
    spacing: str = "linear",
) -> List[Any]:
    """Generate sorted unique sweep grid values with linear or log spacing."""
    spec = SWEEP_PARAMS[param_key]
    n_pts = max(2, int(n_points))
    lo, hi = float(start), float(stop)
    if lo > hi:
        lo, hi = hi, lo

    if spacing == "log" and lo > 0.0 and hi > 0.0:
        raw = np.geomspace(lo, hi, n_pts)
    else:
        raw = np.linspace(lo, hi, n_pts)

    if spec["dtype"] == "int":
        min_v = int(spec["min_val"])
        vals = sorted({max(min_v, int(round(x))) for x in raw})
        return vals

    vals_f = [round(float(x), 6) for x in raw]
    # Remove accidental duplicates while preserving order
    seen: set = set()
    uniq: List[float] = []
    for v in vals_f:
        if v not in seen:
            seen.add(v)
            uniq.append(v)
    return uniq


def apply_param_value(
    base_switches: SimSwitches,
    param_key: Optional[str],
    value: Any,
    base_method_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[SimSwitches, Dict[str, Dict[str, Any]]]:
    """Apply one sweep parameter value without mutating inputs.

    Returns (updated_switches, per_method_cfg_overrides).
    """
    sw_d = base_switches.to_dict()
    overrides: Dict[str, Dict[str, Any]] = copy.deepcopy(base_method_overrides or {})

    if param_key is None:
        return SimSwitches(**sw_d), overrides

    if param_key == "N":
        sw_d["N"] = max(50, int(round(value)))
    elif param_key == "sigma":
        sw_d["sigma"] = max(0.0, float(value))
    elif param_key == "sigma_m":
        val_f = max(0.0, float(value))
        sw_d["sigma_m"] = val_f
        sw_d["speed_sensor_noise"] = val_f > 0.0
    elif param_key == "Kp":
        sw_d["Kp"] = float(value)
    elif param_key == "Ki":
        sw_d["Ki"] = float(value)
    elif param_key == "delay_d":
        d_int = max(1, int(round(value)))
        sw_d["delay_d"] = d_int
        sw_d["F1_transport_delay"] = d_int > 1
    elif param_key == "g":
        g_f = max(0.0, float(value))
        sw_d["g"] = g_f
        if g_f > 0.0:
            sw_d["disturbance_on"] = True
    elif param_key == "sampling_factor":
        sw_d["sampling_factor"] = max(1, int(round(value)))
    elif param_key == "alpha":
        a_f = float(value)
        for m in ("PC", "FCI", "Granger", "CCM", "ICP"):
            overrides.setdefault(m, {})["alpha"] = a_f
        for m in ("PCMCI+", "LPCMCI", "PCMCI+ (ParCorr, matched)", "PCMCI+ (CMIknn)"):
            overrides.setdefault(m, {})["pc_alpha"] = a_f
        for m in ("PCMCI", "PCMCI-nonlinear"):
            overrides.setdefault(m, {})["alpha_level"] = a_f
        for m in (
            "Event study (actuators only, placebo)",
            "Event study (placebo)",
            "Event study (twin, simulator only)",
        ):
            overrides.setdefault(m, {})["fdr_alpha"] = a_f
        overrides.setdefault("Cascade", {})["alpha"] = a_f
    elif param_key == "max_lag":
        lag_i = max(1, int(round(value)))
        overrides.setdefault("Granger", {})["maxlags"] = lag_i
        overrides.setdefault("VAR-LiNGAM", {})["lags"] = lag_i
        for m in ("PCMCI+", "PCMCI", "LPCMCI", "PCMCI+ (ParCorr, matched)", "PCMCI+ (CMIknn)", "ICP", "SINDy", "DYNOTEARS"):
            overrides.setdefault(m, {})["tau_max"] = lag_i
        overrides.setdefault("PCMCI-nonlinear", {})["tau_max"] = min(3, lag_i)
        overrides.setdefault("Cascade", {})["max_lag"] = lag_i
    elif param_key == "interv_step_size":
        step_f = float(value)
        for m in (
            "Event study (actuators only, placebo)",
            "Event study (placebo)",
            "Event study (twin, simulator only)",
        ):
            overrides.setdefault(m, {})["step_size"] = step_f
    elif param_key == "interv_n_repeats":
        rep_i = max(2, int(round(value)))
        for m in (
            "Event study (actuators only, placebo)",
            "Event study (placebo)",
            "Event study (twin, simulator only)",
        ):
            overrides.setdefault(m, {})["n_repeats"] = rep_i
    else:
        raise ValueError(f"Unknown sweep parameter: {param_key!r}")

    return SimSwitches(**sw_d), overrides


def estimate_runtime_sec(
    switches: SimSwitches,
    methods: Sequence[str],
    n_values: int,
    n_runs_per_value: int,
    *,
    observed_runtimes: Optional[Dict[str, float]] = None,
    param_key: Optional[str] = None,
    values: Optional[Sequence[Any]] = None,
    n_vars_override: Optional[int] = None,
) -> Dict[str, Any]:
    """Estimate total runtime before launching a sweep or stability run."""
    from truth import true_graph

    n_vars = int(n_vars_override) if n_vars_override is not None else len(true_graph(switches).observed_vars)
    var_scale = max(0.7, (n_vars / 6.0) ** 1.4)
    avg_n = float(np.mean(values)) if (param_key == "N" and values) else float(switches.N)
    n_scale = max(0.25, avg_n / 5000.0)
    lag_scale = 1.0
    if param_key == "max_lag" and values:
        lag_scale = max(0.5, float(np.mean(values)) / 3.0)

    total_runs = max(1, int(n_values) * int(n_runs_per_value))
    per_method: Dict[str, float] = {}
    sim_cost = 0.025 * n_scale * total_runs

    for m in methods:
        if observed_runtimes and m in observed_runtimes and observed_runtimes[m] > 0:
            unit = float(observed_runtimes[m])
            if param_key == "N" and values:
                unit *= max(0.2, avg_n / max(float(switches.N), 1.0))
            if param_key == "max_lag" and values and m in ("PCMCI+", "LPCMCI"):
                unit *= lag_scale
        else:
            base = _APPROX_BASE_SEC.get(m, 0.25)
            if m == "PCMCI+ (CMIknn)":
                unit = base * var_scale
            elif m.startswith("Event study"):
                unit = base * (float(np.mean(values)) / 30.0 if (param_key == "interv_n_repeats" and values) else 1.0)
            else:
                unit = base * n_scale * var_scale * (lag_scale if m in ("PCMCI+", "LPCMCI") else 1.0)
        per_method[m] = unit * total_runs

    total_sec = sim_cost + sum(per_method.values())
    measured = bool(observed_runtimes) and all(m in (observed_runtimes or {}) for m in methods)
    needs_confirm = total_sec > 120.0
    if total_sec < 60.0:
        label = f"~{total_sec:.0f} s"
    else:
        label = f"~{total_sec / 60.0:.1f} min"

    return {
        "total_sec": float(total_sec),
        "per_method_sec": per_method,
        "needs_confirm": needs_confirm,
        "label": label,
        "measured": measured,
    }


def pilot_runtime_sec(
    base_switches: SimSwitches,
    methods: Sequence[str],
    param_key: Optional[str],
    value: Any,
    **engine_kwargs: Any,
) -> Dict[str, float]:
    """Time ONE real evaluation (one value, one seed) of each method on this computer.

    The static estimate is a rough guess: actual speed depends on the machine, the preset
    (closed loops and extra variables are slower) and the swept value. A single pilot run gives
    per-method seconds that the estimator can scale by the number of runs.
    """
    res = run_sweep_engine(
        base_switches,
        methods,
        param_key,
        [value],
        [int(base_switches.seed)],
        include_baselines=False,
        **engine_kwargs,
    )
    out: Dict[str, float] = {}
    df = res.export_df() if hasattr(res, "export_df") else None
    if df is not None and "runtime_sec" in df.columns and "method" in df.columns:
        for m, sec in df.groupby("method")["runtime_sec"].sum().items():
            out[str(m)] = float(sec)
    return out


# ---------------------------------------------------------------------------
# Bootstrap Resamplers (Part C2)
# ---------------------------------------------------------------------------
def iid_bootstrap(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Plain row bootstrap with replacement for static/i.i.d. data."""
    n = len(df)
    idx = rng.integers(0, n, size=n)
    return df.iloc[idx].reset_index(drop=True)


def moving_block_bootstrap(
    df: pd.DataFrame,
    block_len: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Moving-block bootstrap preserving local temporal dependence for time series."""
    n = len(df)
    L = max(2, min(int(block_len), max(2, n // 2)))
    max_start = max(1, n - L + 1)
    n_blocks = int(np.ceil(n / L))
    starts = rng.integers(0, max_start, size=n_blocks)
    pieces = [df.iloc[s : s + L] for s in starts]
    out = pd.concat(pieces, ignore_index=True).iloc[:n].reset_index(drop=True)
    return out


def bootstrap_interv_data(
    interv_data: Dict[str, Any],
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """Resample stepped runs & placebo runs with replacement for Event-study bootstrap."""
    by_target_boot: Dict[str, List[Dict[str, Any]]] = {}
    for tgt, runs in interv_data["by_target"].items():
        if runs:
            idx = rng.integers(0, len(runs), size=len(runs))
            by_target_boot[tgt] = [runs[int(i)] for i in idx]
        else:
            by_target_boot[tgt] = []
    placebos = interv_data["placebos"]
    p_idx = rng.integers(0, len(placebos), size=len(placebos)) if placebos else []
    placebos_boot = [placebos[int(i)] for i in p_idx]
    return {
        **interv_data,
        "by_target": by_target_boot,
        "placebos": placebos_boot,
    }


# ---------------------------------------------------------------------------
# Tidy Result Container & Shared Engine
# ---------------------------------------------------------------------------
@dataclass
class SweepResult:
    """Output of run_sweep_engine() shared by Parameter Sweep and Arrow Stability."""
    param_key: Optional[str]
    param_label: str
    values: List[Any]
    methods: List[str]
    seeds: List[int]
    resampling: str                   # "seeds" | "bootstrap"
    block_len: int
    base_switches: SimSwitches
    truth: TrueGraphResult            # Base workspace truth (for Stability)
    table: pd.DataFrame               # Tidy rows: value x seed x method (incl. drawn_adj & undecided_mask)
    cancelled: bool = False
    completed_tasks: int = 0
    total_tasks: int = 0
    runtime_sec: float = 0.0
    stamp: Dict[str, Any] = field(default_factory=dict)

    def export_df(self) -> pd.DataFrame:
        """Scalar-only tidy DataFrame suitable for CSV export (drops array columns)."""
        drop_cols = [c for c in ("drawn_adj", "undecided_mask", "obs_vars") if c in self.table.columns]
        return self.table.drop(columns=drop_cols)


def run_sweep_engine(
    base_switches: SimSwitches,
    methods: Sequence[str],
    param_key: Optional[str],
    values: Sequence[Any],
    seeds: Sequence[int],
    *,
    workspace_name: str = "workspace",
    resampling: str = "seeds",
    base_sim_result: Optional[SimResult] = None,
    base_interv_data: Optional[Dict[str, Any]] = None,
    block_len: int = DEFAULT_PARAMS["bootstrap_block_len"],
    base_method_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    custom_runners: Optional[Dict[str, Callable[[SimResult, Dict[str, Any]], MethodResult]]] = None,
    include_baselines: bool = True,
    cancel_event: Optional[threading.Event] = None,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> SweepResult:
    """Run methods across (values x seeds) or bootstrap resamples and return a tidy table."""
    t_start = time.perf_counter()
    val_list = list(values) if values else [None]
    seed_list = [int(s) for s in seeds]
    method_list = list(dict.fromkeys(methods))
    if include_baselines:
        for b in ("Baseline: all", "Baseline: empty"):
            if b not in method_list:
                method_list.append(b)

    param_label = SWEEP_PARAMS[param_key]["label"] if (param_key and param_key in SWEEP_PARAMS) else "Fixed settings"
    total_tasks = len(val_list) * len(seed_list) * len(method_list)
    completed = 0
    cancelled = False

    # Prepare base simulation if bootstrap mode is requested
    is_csv = bool(base_sim_result is not None and base_sim_result.meta.get("source") == "csv")
    has_truth = bool(base_sim_result.meta.get("has_truth", True)) if is_csv else True
    if resampling == "bootstrap":
        if base_sim_result is None:
            base_sim_result = simulate(base_switches)
        if (
            (not is_csv)
            and base_interv_data is None
            and any(m.startswith("Event study") for m in method_list)
            and not base_switches.static
        ):
            from methods.event_study import _ensure_full_interventions
            base_interv_data = _ensure_full_interventions(base_switches)

    from truth import true_graph
    base_truth = base_sim_result.truth if base_sim_result is not None else true_graph(base_switches)
    rows: List[Dict[str, Any]] = []

    for val in val_list:
        if cancel_event is not None and cancel_event.is_set():
            cancelled = True
            break

        sw_val, ov_map = apply_param_value(base_switches, param_key, val, base_method_overrides)

        for run_idx, sd in enumerate(seed_list):
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break

            sw_run = SimSwitches(**{**sw_val.to_dict(), "seed": int(sd)})
            sim_ok = True
            sim_err = ""
            interv_cache: Optional[Dict[str, Any]] = None

            try:
                if resampling == "bootstrap" and base_sim_result is not None:
                    rng_b = np.random.default_rng(int(sd) + 777000 + run_idx)
                    if sw_run.static:
                        boot_obs = iid_bootstrap(base_sim_result.data_obs, rng_b)
                    else:
                        boot_obs = moving_block_bootstrap(base_sim_result.data_obs, block_len, rng_b)
                    sim_run = SimResult(
                        data_full=base_sim_result.data_full,
                        data_obs=boot_obs,
                        truth=base_sim_result.truth,
                        switches=sw_run,
                        meta={**base_sim_result.meta, "bootstrap_run": run_idx},
                    )
                    if base_interv_data is not None:
                        interv_cache = bootstrap_interv_data(base_interv_data, rng_b)
                elif is_csv and base_sim_result is not None:
                    # Method-parameter sweep on fixed real CSV dataset
                    sim_run = SimResult(
                        data_full=base_sim_result.data_full,
                        data_obs=base_sim_result.data_obs,
                        truth=base_sim_result.truth,
                        switches=sw_run,
                        meta=dict(base_sim_result.meta),
                    )
                else:
                    sim_run = simulate(sw_run)
                    # Guard against numerical blow-up (e.g. extreme Kp/Ki/delay_d)
                    arr_check = sim_run.data_obs.to_numpy(dtype=float)
                    if (not np.all(np.isfinite(arr_check))) or float(np.nanmax(np.abs(arr_check))) > 1e6:
                        sim_ok = False
                        sim_err = "Unstable simulation (signal diverged > 1e6)"
            except Exception as exc:
                sim_ok = False
                sim_err = f"Simulation error: {type(exc).__name__}: {exc}"
                sim_run = None  # type: ignore[assignment]

            for m_name in method_list:
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break

                val_txt = f"{param_key}={val}" if param_key is not None else f"run {run_idx + 1}/{len(seed_list)}"
                if progress_cb is not None:
                    progress_cb(completed, total_tasks, f"{val_txt} · seed {sd} · {m_name}")

                if not sim_ok or sim_run is None:
                    rows.append(
                        {
                            "param_name": param_key or "fixed",
                            "param_value": val,
                            "seed": int(sd),
                            "run_idx": run_idx,
                            "method": m_name,
                            "method_label": method_label(m_name),
                            "data_type": METHOD_DATA_TYPE.get(m_name, "any"),
                            "status": "failed",
                            "found": np.nan, "wrong": np.nan, "chain": np.nan, "missed": np.nan, "undecided": np.nan,
                            "precision_strict": np.nan, "recall_strict": np.nan, "f1_strict": np.nan,
                            "precision_lenient": np.nan, "recall_lenient": np.nan, "f1_lenient": np.nan,
                            "ancestral_f1": np.nan, "shd": np.nan,
                            "runtime_sec": 0.0,
                            "notes": sim_err,
                            "drawn_adj": None,
                            "undecided_mask": None,
                            "obs_vars": list(base_truth.observed_vars),
                        }
                    )
                    completed += 1
                    continue

                m_cfg = get_method_cfg_override(ov_map, m_name)
                if custom_runners and m_name in custom_runners:
                    res = custom_runners[m_name](sim_run, m_cfg or {})
                else:
                    res = run_method(
                        m_name,
                        sim_run,
                        interv_data=interv_cache if m_name.startswith("Event study") else None,
                        cfg_override=m_cfg,
                    )
                    if (
                        m_name == "Event study (placebo)"
                        and "interv_data" in res.extra
                        and (m_cfg is None or ("step_size" not in m_cfg and "n_repeats" not in m_cfg))
                    ):
                        interv_cache = res.extra["interv_data"]

                if res.status == "done":
                    if has_truth:
                        sc = score_graph(res.adj, sim_run.truth, res.undecided)
                        sc_fields = {
                            "found": sc.found,
                            "wrong": sc.wrong,
                            "chain": sc.chain,
                            "missed": sc.missed,
                            "undecided": sc.undecided,
                            "precision_strict": sc.precision_strict,
                            "recall_strict": sc.recall_strict,
                            "f1_strict": sc.f1_strict,
                            "precision_lenient": sc.precision_lenient,
                            "recall_lenient": sc.recall_lenient,
                            "f1_lenient": sc.f1_lenient,
                            "ancestral_f1": sc.ancestral_f1,
                            "shd": sc.shd,
                        }
                    else:
                        sc_fields = {
                            "found": np.nan, "wrong": np.nan, "chain": np.nan, "missed": np.nan,
                            "undecided": int(np.sum(res.undecided > 0)),
                            "precision_strict": np.nan, "recall_strict": np.nan, "f1_strict": np.nan,
                            "precision_lenient": np.nan, "recall_lenient": np.nan, "f1_lenient": np.nan,
                            "ancestral_f1": np.nan, "shd": np.nan,
                        }
                    rows.append(
                        {
                            "param_name": param_key or "fixed",
                            "param_value": val,
                            "seed": int(sd),
                            "run_idx": run_idx,
                            "method": m_name,
                            "method_label": method_label(m_name),
                            "data_type": METHOD_DATA_TYPE.get(m_name, "any"),
                            "status": "done",
                            **sc_fields,
                            "runtime_sec": res.runtime_sec,
                            "notes": res.notes,
                            "drawn_adj": res.adj.copy(),
                            "undecided_mask": res.undecided.copy(),
                            "obs_vars": list(res.variables),
                        }
                    )
                else:
                    rows.append(
                        {
                            "param_name": param_key or "fixed",
                            "param_value": val,
                            "seed": int(sd),
                            "run_idx": run_idx,
                            "method": m_name,
                            "method_label": method_label(m_name),
                            "data_type": METHOD_DATA_TYPE.get(m_name, "any"),
                            "status": res.status,
                            "found": np.nan, "wrong": np.nan, "chain": np.nan, "missed": np.nan, "undecided": np.nan,
                            "precision_strict": np.nan, "recall_strict": np.nan, "f1_strict": np.nan,
                            "precision_lenient": np.nan, "recall_lenient": np.nan, "f1_lenient": np.nan,
                            "ancestral_f1": np.nan, "shd": np.nan,
                            "runtime_sec": res.runtime_sec,
                            "notes": res.notes,
                            "drawn_adj": None,
                            "undecided_mask": None,
                            "obs_vars": list(sim_run.truth.observed_vars),
                        }
                    )
                completed += 1

            if cancelled:
                break
        if cancelled:
            break

    if progress_cb is not None:
        progress_cb(completed, total_tasks, "Cancelled." if cancelled else "Done.")

    stamp_extra: Dict[str, Any] = {
        "mode": "sweep" if param_key else "stability",
        "param_key": param_key,
        "values": val_list,
        "resampling": resampling,
        "block_len": int(block_len) if resampling == "bootstrap" else None,
        "cancelled": cancelled,
    }
    if is_csv and base_sim_result is not None:
        stamp_extra["filename"] = base_sim_result.meta.get("filename")
        stamp_extra["use_diff"] = bool(base_sim_result.meta.get("use_diff", False))

    stamp = build_stamp(
        workspace_name=workspace_name,
        switches=base_switches,
        method_overrides=base_method_overrides,
        seeds=seed_list,
        extra=stamp_extra,
    )

    return SweepResult(
        param_key=param_key,
        param_label=param_label,
        values=val_list,
        methods=method_list,
        seeds=seed_list,
        resampling=resampling,
        block_len=int(block_len),
        base_switches=base_switches,
        truth=base_truth,
        table=pd.DataFrame(rows),
        cancelled=cancelled,
        completed_tasks=completed,
        total_tasks=total_tasks,
        runtime_sec=time.perf_counter() - t_start,
        stamp=stamp,
    )


# ---------------------------------------------------------------------------
# Background Job Wrapper (Thread-Safe Progress + Responsive Cancel)
# ---------------------------------------------------------------------------
class SweepJob:
    """Runs run_sweep_engine() in a background thread with progress & cancellation."""

    def __init__(self, kwargs: Dict[str, Any]) -> None:
        self._cancel_event = threading.Event()
        self._lock = threading.Lock()
        self._done = 0
        self._total = 1
        self._status_text = "Starting..."
        self._started_at = time.perf_counter()
        self.result: Optional[SweepResult] = None
        self.error: Optional[str] = None

        def _on_progress(done: int, total: int, text: str) -> None:
            with self._lock:
                self._done = done
                self._total = max(1, total)
                self._status_text = text

        def _target() -> None:
            try:
                res = run_sweep_engine(
                    **kwargs,
                    cancel_event=self._cancel_event,
                    progress_cb=_on_progress,
                )
                with self._lock:
                    self.result = res
            except Exception as exc:
                with self._lock:
                    self.error = f"{type(exc).__name__}: {exc}"

        self._thread = threading.Thread(target=_target, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def cancel(self) -> None:
        self._cancel_event.set()
        with self._lock:
            self._status_text = "Cancelling after current run..."

    def is_running(self) -> bool:
        return self._thread.is_alive()

    def join(self, timeout: Optional[float] = None) -> None:
        self._thread.join(timeout=timeout)

    def eta_sec(self) -> Optional[float]:
        """Remaining time, extrapolated from the evaluations finished so far."""
        done, total, _, elapsed = self.progress()
        if done <= 0 or total <= 0:
            return None
        return max(0.0, elapsed / done * (total - done))

    def progress(self) -> Tuple[int, int, str, float]:
        with self._lock:
            return (
                self._done,
                self._total,
                self._status_text,
                time.perf_counter() - self._started_at,
            )


# ---------------------------------------------------------------------------
# Sweep Aggregation & Break-Point Detection (Part C1)
# ---------------------------------------------------------------------------
def aggregate_sweep_results(sweep_res: SweepResult) -> pd.DataFrame:
    """Compute mean & 95% CI per (param_value, method) across seeds."""
    df = sweep_res.table
    if df.empty:
        return pd.DataFrame()

    metrics = [
        "f1_strict", "f1_lenient", "shd",
        "found", "wrong", "chain", "missed", "undecided", "runtime_sec",
    ]
    agg_rows: List[Dict[str, Any]] = []
    for m_name in sweep_res.methods:
        for val in sweep_res.values:
            sub = df[(df["method"] == m_name) & (df["param_value"] == val)]
            ok = sub[sub["status"] == "done"]
            if len(sub) == 0:
                continue
            rec: Dict[str, Any] = {
                "param_name": sweep_res.param_key or "fixed",
                "param_value": val,
                "method": m_name,
                "method_label": method_label(m_name),
                "data_type": METHOD_DATA_TYPE.get(m_name, "any"),
                "n_runs": len(sub),
                "n_done": len(ok),
            }
            for col in metrics:
                vals = ok[col].dropna().tolist()
                m, lo, hi = mean_ci95(vals)
                rec[f"{col}_mean"] = m
                rec[f"{col}_ci_low"] = lo
                rec[f"{col}_ci_high"] = hi
            agg_rows.append(rec)
    return pd.DataFrame(agg_rows)


def compute_break_points(
    agg_df: pd.DataFrame,
    param_key: str,
    drop_threshold: float = 0.10,
) -> List[Dict[str, Any]]:
    """Compute where each method 'breaks' (> 0.10 drop in mean F1 strict from its best).

    Every message is computed directly from agg_df — never hand-written.
    """
    if agg_df.empty:
        return []

    param_lbl = SWEEP_PARAMS.get(param_key, {}).get("label", param_key)
    out: List[Dict[str, Any]] = []

    methods = [m for m in dict.fromkeys(agg_df["method"].tolist()) if not str(m).startswith("Baseline:")]
    for m_name in methods:
        sub = agg_df[agg_df["method"] == m_name].dropna(subset=["f1_strict_mean"]).copy()
        if sub.empty:
            out.append(
                {
                    "method": m_name,
                    "method_label": method_label(m_name),
                    "best_value": None,
                    "best_f1": float("nan"),
                    "break_value": None,
                    "break_f1": float("nan"),
                    "summary": f"**{method_label(m_name)}:** no completed runs.",
                }
            )
            continue

        sub = sub.sort_values("param_value").reset_index(drop=True)
        best_idx = int(sub["f1_strict_mean"].idxmax())
        best_f1 = float(sub.loc[best_idx, "f1_strict_mean"])
        best_val = sub.loc[best_idx, "param_value"]
        cutoff = best_f1 - float(drop_threshold)

        # Check degradation after best_val first (e.g. sigma, delay_d, g, k increasing)
        after_bad = sub[(sub.index > best_idx) & (sub["f1_strict_mean"] < cutoff)]
        before_bad = sub[(sub.index < best_idx) & (sub["f1_strict_mean"] < cutoff)]

        if not after_bad.empty:
            first_row = after_bad.iloc[0]
            bv = first_row["param_value"]
            bf1 = float(first_row["f1_strict_mean"])
            msg = (
                f"**{method_label(m_name)}:** breaks at `{param_key} = {bv}` — "
                f"mean F1 drops from **{fmt_score(best_f1)}** (at `{best_val}`) to **{fmt_score(bf1)}** "
                f"(Δ = {bf1 - best_f1:+.2f})."
            )
            out.append(
                {
                    "method": m_name,
                    "method_label": method_label(m_name),
                    "best_value": best_val,
                    "best_f1": best_f1,
                    "break_value": bv,
                    "break_f1": bf1,
                    "summary": msg,
                }
            )
        elif not before_bad.empty:
            first_row = before_bad.iloc[0]
            last_bad = before_bad.iloc[-1]
            bv = first_row["param_value"]
            bf1 = float(first_row["f1_strict_mean"])
            msg = (
                f"**{method_label(m_name)}:** fails for low `{param_key}` (first drop > 0.10 at `{param_key} = {bv}`, "
                f"F1 = **{fmt_score(bf1)}**, broken through `{last_bad['param_value']}`); "
                f"reaches best F1 = **{fmt_score(best_f1)}** at `{param_key} = {best_val}`."
            )
            out.append(
                {
                    "method": m_name,
                    "method_label": method_label(m_name),
                    "best_value": best_val,
                    "best_f1": best_f1,
                    "break_value": bv,
                    "break_f1": bf1,
                    "summary": msg,
                }
            )
        else:
            msg = (
                f"**{method_label(m_name)}:** stays within {fmt_score(drop_threshold)} of its best F1 "
                f"(**{fmt_score(best_f1)}** at `{param_key} = {best_val}`) across the full tested `{param_lbl}` range."
            )
            out.append(
                {
                    "method": m_name,
                    "method_label": method_label(m_name),
                    "best_value": best_val,
                    "best_f1": best_f1,
                    "break_value": None,
                    "break_f1": float("nan"),
                    "summary": msg,
                }
            )
    return out


# ---------------------------------------------------------------------------
# Arrow Stability & Stability Selection (Part C2)
# ---------------------------------------------------------------------------
def compute_stability_summary(
    sweep_res: SweepResult,
    has_truth: bool = True,
) -> Dict[str, Any]:
    """Aggregate drawn adjacency matrices into 0-100% stability heatmaps & arrow lists."""
    df = sweep_res.table
    truth = sweep_res.truth
    all_vars = truth.variables
    obs_vars = truth.observed_vars
    hidden_set = set(truth.hidden_vars)
    n_all = len(all_vars)
    n_obs = len(obs_vars)
    obs_to_all = [all_vars.index(v) for v in obs_vars]

    true_direct_obs = truth.submatrix_observed(truth.direct_adj)
    true_anc_obs = truth.submatrix_observed(truth.ancestral_adj)

    by_method: Dict[str, Dict[str, Any]] = {}
    for m_name in sweep_res.methods:
        if m_name.startswith("Baseline:"):
            continue
        sub = df[(df["method"] == m_name) & (df["status"] == "done")]
        adjs = [a for a in sub["drawn_adj"].tolist() if a is not None]
        undecs = [u for u in sub["undecided_mask"].tolist() if u is not None]
        n_runs = len(adjs)
        if n_runs == 0:
            continue

        # Scored-as-drawn matrix per run (undecided marks excluded, matching Section 4)
        counts_obs = np.zeros((n_obs, n_obs), dtype=int)
        for adj, und in zip(adjs, undecs):
            drawn = np.where(und > 0, 0, (adj > 0).astype(int))
            np.fill_diagonal(drawn, 0)
            counts_obs += drawn

        freq_obs = 100.0 * counts_obs / float(n_runs)
        freq_full = np.full((n_all, n_all), np.nan, dtype=float)
        for oi in range(n_obs):
            for oj in range(n_obs):
                if oi != oj:
                    freq_full[obs_to_all[oi], obs_to_all[oj]] = freq_obs[oi, oj]

        # Build sorted arrow list (all drawn >= 1 time PLUS any missed true arrows at 0%)
        arrow_rows: List[Dict[str, Any]] = []
        for oi, src in enumerate(obs_vars):
            for oj, dst in enumerate(obs_vars):
                if oi == oj:
                    continue
                cnt = int(counts_obs[oi, oj])
                pct = float(freq_obs[oi, oj])
                if has_truth:
                    is_true = bool(true_direct_obs[oi, oj] == 1)
                    is_chain = (not is_true) and bool(true_anc_obs[oi, oj] == 1)
                    if cnt == 0 and not is_true:
                        continue
                    status_lbl = "true" if is_true else ("chain" if is_chain else "wrong")
                else:
                    if cnt == 0:
                        continue
                    status_lbl = "unknown (no truth)"
                arrow_rows.append(
                    {
                        "Cause": src,
                        "Effect": dst,
                        "Arrow": f"{src} → {dst}",
                        "Stability (%)": int(round(pct)),
                        "Runs drawn": f"{cnt} / {n_runs}",
                        "Truth status": status_lbl,
                    }
                )
        arrow_df = pd.DataFrame(arrow_rows)
        if not arrow_df.empty:
            arrow_df = arrow_df.sort_values(
                by=["Stability (%)", "Truth status", "Arrow"],
                ascending=[False, True, True],
            ).reset_index(drop=True)

        mean_f1_s = float(sub["f1_strict"].mean())
        mean_f1_l = float(sub["f1_lenient"].mean())

        by_method[m_name] = {
            "method_label": method_label(m_name),
            "n_runs": n_runs,
            "counts_obs": counts_obs,
            "freq_obs": freq_obs,
            "freq_full": freq_full,
            "arrow_table": arrow_df,
            "mean_f1_strict": mean_f1_s,
            "mean_f1_lenient": mean_f1_l,
        }

    return {
        "truth": truth,
        "has_truth": has_truth,
        "resampling": sweep_res.resampling,
        "block_len": sweep_res.block_len,
        "by_method": by_method,
    }


def evaluate_stability_selection(
    freq_obs: np.ndarray,
    truth: TrueGraphResult,
    threshold_pct: float,
) -> Tuple[np.ndarray, ScoreSummary]:
    """Keep only arrows found in at least threshold_pct % of runs and score the resulting graph."""
    sel_adj = (np.asarray(freq_obs, dtype=float) >= float(threshold_pct) - 1e-9).astype(int)
    np.fill_diagonal(sel_adj, 0)
    sc = score_graph(sel_adj, truth)
    return sel_adj, sc
