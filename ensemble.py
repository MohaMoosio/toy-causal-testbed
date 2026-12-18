"""Two-stage Ensemble causal discovery engine (Part B).

Stage 1 — Stability per method:
    Reuses the Stability engine (sweep.py) and its cache to run each selected method
    over S seeds (or bootstrap resamples on fixed CSV data). For lagged methods, an
    edge X -> Y counts if it appears at any lag (lags are collapsed to a summary graph).
    Edge e is kept for method m when its frequency f_m(e) >= tau_stab (default 0.6).

Stage 2 — Group-aware vote across methods:
    One vote per evidence group by default (so close relatives such as the PCMCI family
    or PC + FCI do not double-count). Supports:
      - Group aggregation: 'any' member (default) or 'majority' (> 50 % of members)
      - Optional per-method weights + data-driven 'Auto weights' assumption checks
      - Combination rules: At least k groups (default k=2), Intersection, Union, Pipeline
      - Separate A -> B and B -> A directed counts; ties or undirected/circle-only
        evidence become 'undecided' (○, light blue) instead of being dropped.
      - Identical scoring via scoring.score_graph() and explanatory F1-vs-k curve.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from config import (
    DEFAULT_PARAMS,
    EVIDENCE_GROUPS_ORDER,
    METHOD_DATA_TYPE,
    METHOD_EVIDENCE_GROUP,
    SimSwitches,
    method_evidence_group,
    method_label,
)
from methods import MethodResult
from methods.icp import _extract_environments
from methods.runner import run_method
from scoring import ScoreSummary, mean_ci95, score_graph
from simulate import SimResult
from stamp import build_stamp
from sweep import SweepResult
from truth import TrueGraphResult

# ---------------------------------------------------------------------------
# Constants & Honesty Texts (Part B4 — fixed before seeing scores)
# ---------------------------------------------------------------------------
ENSEMBLE_RULES: List[str] = ["majority_groups", "at_least_k", "intersection", "union", "pipeline"]

ENSEMBLE_RULE_LABELS: Dict[str, str] = {
    "majority_groups": "Majority of groups (k = ⌈G/2⌉)",
    "at_least_k": "At least k groups",
    "intersection": "Intersection (all groups agree)",
    "union": "Union (any group)",
    "pipeline": "Pipeline (Granger → CI / noise-shape → majority)",
}

ENSEMBLE_INFO_LINE: str = (
    "Agreement helps against random errors, not against a blind spot all methods share "
    "(e.g. a hidden cause or a closed loop)."
)

ENSEMBLE_LAG_NOTE: str = (
    "For lagged methods, an edge X → Y counts if it appears at any lag "
    "(lags are collapsed to a summary adjacency matrix before voting)."
)


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------
@dataclass
class MethodStabilityData:
    """Stage 1 per-method stability summary over S seeds or bootstrap runs."""
    method: str
    evidence_group: Optional[str]
    variables: List[str]
    n_runs: int
    freq_dir: np.ndarray        # (V_obs, V_obs) in [0, 1], directed only
    freq_undec: np.ndarray      # (V_obs, V_obs) in [0, 1], undecided/circle marks
    freq_pair: Optional[np.ndarray] = None  # (V_obs, V_obs) in [0, 1], pair adjacent in any dir or undecided
    mean_f1_strict: float = float("nan")
    mean_f1_lenient: float = float("nan")
    mean_shd: float = float("nan")
    mean_runtime_sec: float = 0.0
    status: str = "done"        # "done" | "not_applicable" | "failed"
    notes: str = ""
    source: str = "fresh"       # "fresh" | "cached"


@dataclass
class AutoWeightInfo:
    """Data-driven assumption check result for one method."""
    method: str
    multiplier: float           # Product of triggered penalties (0.0 .. 1.0)
    reasons: List[str] = field(default_factory=list)


@dataclass
class EnsembleResult:
    """Complete output of Stage 1 + Stage 2 Ensemble voting."""
    variables: List[str]
    truth: TrueGraphResult
    has_truth: bool
    adj: np.ndarray                     # (V_obs, V_obs) int 0/1 (undecided masked out)
    undecided: np.ndarray               # (V_obs, V_obs) int 0/1
    method_result: MethodResult
    score: Optional[ScoreSummary]
    rule: str
    tau_stab: float
    k_groups: int
    group_aware: bool
    group_agg: str
    auto_weights: bool
    n_active_groups: int                # G
    active_groups: List[str]
    group_members: Dict[str, List[str]]
    skipped_methods: Dict[str, str]
    effective_weights: Dict[str, float]
    auto_weight_details: Dict[str, AutoWeightInfo]
    dir_group_count: np.ndarray         # (V_obs, V_obs) int count of groups voting i -> j
    dir_vote_weight: np.ndarray         # (V_obs, V_obs) float weighted directed votes
    undec_group_count: np.ndarray       # (V_obs, V_obs) int count of groups voting undecided
    adj_pair_group_count: np.ndarray    # (V_obs, V_obs) int count of groups voting any edge on {i, j}
    adj_pair_vote_weight: np.ndarray    # (V_obs, V_obs) float weighted pair votes
    total_group_weight: float
    vote_share: np.ndarray              # (V_obs, V_obs) float in [0, 1] for heatmap colour intensity
    cell_breakdown: Dict[Tuple[int, int], List[Dict[str, Any]]]
    support_flags: Dict[Tuple[int, int], List[str]]
    pipeline_notes: List[str]
    method_stabilities: Dict[str, MethodStabilityData]
    f1_vs_k_df: pd.DataFrame
    comparison_df: pd.DataFrame
    per_method_df: pd.DataFrame
    n_seeds: int
    resampling: str
    runtime_sec: float
    stamp: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Stage 1 Helpers: Extract Stability & Cache Reuse
# ---------------------------------------------------------------------------
def stage1_cache_key(
    switches: SimSwitches,
    method_name: str,
    resampling: str,
    seeds: Sequence[int],
    block_len: int,
    method_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    *,
    is_csv: bool = False,
    csv_sig: str = "",
) -> str:
    """Deterministic key tying Stage 1 method runs to exact settings & seeds."""
    from workspace import get_forbidden_targets
    m_ov = (method_overrides or {}).get(method_name, {})
    forb = get_forbidden_targets(method_overrides)
    payload = {
        "m": method_name,
        "sw": switches.signature(),
        "resamp": resampling,
        "seeds": [int(s) for s in seeds],
        "blk": int(block_len) if resampling == "bootstrap" else None,
        "ov": m_ov,
        "forb": forb,
        "csv": csv_sig if is_csv else "",
    }
    return json.dumps(payload, sort_keys=True, default=str)


def extract_method_stabilities_from_sweep(
    sweep_res: SweepResult,
    *,
    param_value: Any = None,
    filter_param: bool = False,
    group_map: Optional[Dict[str, Optional[str]]] = None,
    source: str = "fresh",
) -> Dict[str, MethodStabilityData]:
    """Convert a SweepResult (from Stability or Stage 1) into per-method f_m(e) matrices."""
    df = sweep_res.table
    obs_vars = list(sweep_res.truth.observed_vars)
    n_obs = len(obs_vars)
    gmap = group_map if group_map is not None else METHOD_EVIDENCE_GROUP

    out: Dict[str, MethodStabilityData] = {}
    if df.empty:
        return out

    sub_all = df[df["param_value"] == param_value] if filter_param else df
    for m_name in sweep_res.methods:
        if str(m_name).startswith("Baseline:"):
            continue
        sub = sub_all[sub_all["method"] == m_name]
        if sub.empty:
            continue
        done = sub[sub["status"] == "done"]
        adjs = [a for a in done["drawn_adj"].tolist() if a is not None]
        undecs = [u for u in done["undecided_mask"].tolist() if u is not None]
        n_runs = len(adjs)
        grp = gmap.get(m_name, method_evidence_group(m_name))

        if n_runs == 0:
            first_status = str(sub["status"].iloc[0])
            first_notes = str(sub["notes"].iloc[0]) if "notes" in sub.columns else ""
            out[m_name] = MethodStabilityData(
                method=m_name,
                evidence_group=grp,
                variables=obs_vars,
                n_runs=0,
                freq_dir=np.zeros((n_obs, n_obs), dtype=float),
                freq_undec=np.zeros((n_obs, n_obs), dtype=float),
                mean_runtime_sec=float(sub["runtime_sec"].mean()) if "runtime_sec" in sub.columns else 0.0,
                status=first_status,
                notes=first_notes,
                source=source,
            )
            continue

        # Handle matching variable shapes robustly
        v_names = list(done["obs_vars"].iloc[0]) if "obs_vars" in done.columns else obs_vars
        n_v = len(v_names)
        dir_cnt = np.zeros((n_v, n_v), dtype=float)
        und_cnt = np.zeros((n_v, n_v), dtype=float)
        pair_cnt = np.zeros((n_v, n_v), dtype=float)

        for adj, und in zip(adjs, undecs):
            a_arr = np.asarray(adj, dtype=int)
            u_arr = np.asarray(und, dtype=int)
            if a_arr.shape != (n_v, n_v):
                continue
            drawn = ((a_arr > 0) & (u_arr == 0)).astype(float)
            undec_m = (u_arr > 0).astype(float)
            pair_m = ((drawn > 0) | (drawn.T > 0) | (undec_m > 0) | (undec_m.T > 0)).astype(float)
            np.fill_diagonal(drawn, 0.0)
            np.fill_diagonal(undec_m, 0.0)
            np.fill_diagonal(pair_m, 0.0)
            dir_cnt += drawn
            und_cnt += undec_m
            pair_cnt += pair_m

        f1s = done["f1_strict"].dropna()
        f1l = done["f1_lenient"].dropna()
        shds = done["shd"].dropna()
        rts = done["runtime_sec"].dropna()

        out[m_name] = MethodStabilityData(
            method=m_name,
            evidence_group=grp,
            variables=v_names,
            n_runs=n_runs,
            freq_dir=dir_cnt / float(n_runs),
            freq_undec=und_cnt / float(n_runs),
            freq_pair=pair_cnt / float(n_runs),
            mean_f1_strict=float(f1s.mean()) if not f1s.empty else float("nan"),
            mean_f1_lenient=float(f1l.mean()) if not f1l.empty else float("nan"),
            mean_shd=float(shds.mean()) if not shds.empty else float("nan"),
            mean_runtime_sec=float(rts.mean()) if not rts.empty else 0.0,
            status="done",
            notes=str(done["notes"].iloc[0]) if "notes" in done.columns else "",
            source=source,
        )
    return out


def _effective_stage1_overrides(ws: Any) -> Dict[str, Any]:
    eff = dict(ws.method_overrides or {})
    if getattr(ws, "cascade_config", None):
        eff["Cascade"] = ws.cascade_config
    return eff


def collect_cached_stabilities(
    ws: Any,
    methods: Sequence[str],
    resampling: str,
    seeds: Sequence[int],
    block_len: int,
) -> Tuple[Dict[str, MethodStabilityData], List[str]]:
    """Reuse Stage 1 stability results cached in ws.ensemble_results or ws.stability_results."""
    seed_list = [int(s) for s in seeds]
    is_csv = getattr(ws, "kind", "toy") == "csv"
    csv_sig = str(getattr(ws, "csv_meta", {}).get("filename", "")) if is_csv else ""
    stage1_cache: Dict[str, MethodStabilityData] = ws.ensemble_results.get("_stage1_cache", {})
    eff_ov = _effective_stage1_overrides(ws)

    # Check if ws.stability_results["latest"] matches our exact Stage 1 spec
    stab_matches: Dict[str, MethodStabilityData] = {}
    stab_latest: Optional[SweepResult] = ws.stability_results.get("latest")
    if (
        stab_latest is not None
        and not stab_latest.cancelled
        and stab_latest.param_key is None
        and stab_latest.resampling == resampling
        and [int(s) for s in stab_latest.seeds] == seed_list
        and (resampling != "bootstrap" or int(stab_latest.block_len) == int(block_len))
        and stab_latest.base_switches.signature() == ws.switches.signature()
    ):
        stab_ov = stab_latest.stamp.get("method_overrides", {}) if isinstance(stab_latest.stamp, dict) else {}
        extracted = extract_method_stabilities_from_sweep(stab_latest, source="cached")
        forb_cur = (ws.method_overrides or {}).get("_physics", {})
        forb_stab = stab_ov.get("_physics", {})
        for m_name, m_data in extracted.items():
            if m_name != "Cascade" and forb_stab == forb_cur and stab_ov.get(m_name, {}) == ws.method_overrides.get(m_name, {}):
                stab_matches[m_name] = m_data

    cached: Dict[str, MethodStabilityData] = {}
    missing: List[str] = []
    for m_name in methods:
        key = stage1_cache_key(
            ws.switches,
            m_name,
            resampling,
            seed_list,
            block_len,
            eff_ov,
            is_csv=is_csv,
            csv_sig=csv_sig,
        )
        if key in stage1_cache:
            entry = stage1_cache[key]
            cached[m_name] = MethodStabilityData(
                **{**entry.__dict__, "source": "cached"}
            )
        elif m_name in stab_matches:
            cached[m_name] = stab_matches[m_name]
        else:
            missing.append(m_name)
    return cached, missing


def store_stage1_cache(
    ws: Any,
    stabilities: Dict[str, MethodStabilityData],
    resampling: str,
    seeds: Sequence[int],
    block_len: int,
) -> None:
    """Save newly computed Stage 1 method stabilities into ws.ensemble_results['_stage1_cache']."""
    seed_list = [int(s) for s in seeds]
    is_csv = getattr(ws, "kind", "toy") == "csv"
    csv_sig = str(getattr(ws, "csv_meta", {}).get("filename", "")) if is_csv else ""
    cache = ws.ensemble_results.setdefault("_stage1_cache", {})
    eff_ov = _effective_stage1_overrides(ws)
    for m_name, m_data in stabilities.items():
        key = stage1_cache_key(
            ws.switches,
            m_name,
            resampling,
            seed_list,
            block_len,
            eff_ov,
            is_csv=is_csv,
            csv_sig=csv_sig,
        )
        cache[key] = m_data


# ---------------------------------------------------------------------------
# Stage 2A: Data-Driven Auto Weights (Assumption Checks)
# ---------------------------------------------------------------------------
def _test_residual_gaussianity(df_obs: pd.DataFrame, is_static: bool) -> Dict[str, Any]:
    """Shapiro-Wilk test on OLS/AR(2) residuals across observed variables.

    Returns dict with n_gaussian, n_tested, median_p, appears_gaussian (bool).
    """
    X = df_obs.to_numpy(dtype=float)
    n, d = X.shape
    pvals: List[float] = []
    rng = np.random.default_rng(42)

    for j in range(d):
        y = X[:, j]
        # Skip binary / discrete columns (e.g. PLC alarm a)
        if len(np.unique(np.round(y, 8))) <= 4:
            continue
        if is_static:
            other = [k for k in range(d) if k != j]
            if other:
                Z = np.column_stack([np.ones(n), X[:, other]])
                coef, _, _, _ = np.linalg.lstsq(Z, y, rcond=None)
                res = y - Z @ coef
            else:
                res = y - np.mean(y)
        else:
            lag = min(2, max(1, n // 20))
            if n <= lag + 20:
                res = y - np.mean(y)
            else:
                cols = [np.ones(n - lag)]
                for l in range(1, lag + 1):
                    cols.append(X[lag - l : n - l, :])
                Z = np.column_stack(cols)
                y_t = y[lag:]
                coef, _, _, _ = np.linalg.lstsq(Z, y_t, rcond=None)
                res = y_t - Z @ coef

        res = res[np.isfinite(res)]
        if len(res) < 20 or float(np.std(res)) < 1e-12:
            continue
        if len(res) > 1000:
            idx = rng.choice(len(res), size=1000, replace=False)
            res_sub = res[idx]
        else:
            res_sub = res
        try:
            _, p = stats.shapiro(res_sub)
            pvals.append(float(p))
        except Exception:
            continue

    if not pvals:
        return {"n_gaussian": 0, "n_tested": 0, "median_p": 1.0, "appears_gaussian": False}
    n_gauss = sum(1 for p in pvals if p >= 0.01)
    med_p = float(np.median(pvals))
    # Appears Gaussian when at least half of continuous variables do not reject normality
    appears_gauss = (n_gauss / len(pvals)) >= 0.50
    return {
        "n_gaussian": n_gauss,
        "n_tested": len(pvals),
        "median_p": med_p,
        "appears_gaussian": appears_gauss,
    }


def _test_max_autocorr(df_obs: pd.DataFrame) -> float:
    """Maximum absolute lag-1 autocorrelation across observed variables."""
    X = df_obs.to_numpy(dtype=float)
    if X.shape[0] < 10:
        return 0.0
    best = 0.0
    for j in range(X.shape[1]):
        x0 = X[:-1, j]
        x1 = X[1:, j]
        s0, s1 = float(np.std(x0)), float(np.std(x1))
        if s0 > 1e-12 and s1 > 1e-12:
            r = abs(float(np.corrcoef(x0, x1)[0, 1]))
            if np.isfinite(r):
                best = max(best, r)
    return best


def _test_quadratic_nonlinearity(df_obs: pd.DataFrame, is_static: bool) -> Dict[str, Any]:
    """Compare lag-1 linear OLS vs lag-1 linear + quadratic/interaction OLS on continuous vars.

    Returns max_delta_r2 and min_p across targets. Strong multiplicative interactions
    (such as Step 4e-nonlin) produce a clear ΔR² jump with tiny p-value while clean linear
    systems have ΔR² < 0.01.
    """
    X = df_obs.to_numpy(dtype=float)
    n, d = X.shape
    if n < 80 or d < 2:
        return {"max_partial_r2": 0.0, "min_p": 1.0, "is_nonlinear": False}

    # Standardise columns & cap to 1500 rows for fast diagnostic
    if n > 1500:
        X = X[:1500]
        n = 1500
    mu = np.mean(X, axis=0)
    sd = np.std(X, axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    Xs = (X - mu) / sd

    if is_static:
        return {"max_partial_r2": 0.0, "min_p": 1.0, "is_nonlinear": False}

    Z_lin = Xs[:-1, :]
    Y = Xs[1:, :]
    n_eff = Y.shape[0]

    # Build pairwise cross-products (captures multiplicative interactions like (w-v)*h)
    quad_cols = []
    for a in range(d):
        for b in range(a, d):
            quad_cols.append(Z_lin[:, a] * Z_lin[:, b])
    Z_quad = np.column_stack([np.ones(n_eff), Z_lin] + quad_cols)
    Z_base = np.column_stack([np.ones(n_eff), Z_lin])
    p_base = Z_base.shape[1]
    p_full = Z_quad.shape[1]
    df1 = p_full - p_base
    df2 = n_eff - p_full
    if df1 <= 0 or df2 <= 20:
        return {"max_partial_r2": 0.0, "min_p": 1.0, "is_nonlinear": False}

    max_pr2 = 0.0
    min_p = 1.0
    for j in range(d):
        if len(np.unique(np.round(X[:, j], 8))) <= 4:
            continue
        yj = Y[:, j]
        sst = float(np.sum((yj - np.mean(yj)) ** 2))
        if sst < 1e-12:
            continue
        b0, _, _, _ = np.linalg.lstsq(Z_base, yj, rcond=None)
        sse0 = float(np.sum((yj - Z_base @ b0) ** 2))
        b1, _, _, _ = np.linalg.lstsq(Z_quad, yj, rcond=None)
        sse1 = float(np.sum((yj - Z_quad @ b1) ** 2))
        pr2 = max(0.0, (sse0 - sse1) / max(sse0, 1e-12))
        if sse1 > 1e-12 and sse0 > sse1:
            f_stat = ((sse0 - sse1) / df1) / (sse1 / df2)
            pval = float(stats.f.sf(f_stat, df1, df2))
        else:
            pval = 1.0
        if pr2 > max_pr2:
            max_pr2 = pr2
            min_p = pval

    is_nonlin = (max_pr2 >= 0.15) and (min_p < 1e-4)
    return {"max_partial_r2": max_pr2, "min_p": min_p, "is_nonlinear": is_nonlin}


def compute_auto_weights(
    sim_result: Optional[SimResult],
    methods: Sequence[str],
    *,
    switches: Optional[SimSwitches] = None,
    interv_data: Optional[Dict[str, Any]] = None,
    method_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, AutoWeightInfo]:
    """Evaluate data-driven assumption checks and return per-method Auto weights."""
    is_static = bool(
        sim_result.switches.static if sim_result is not None else (switches.static if switches is not None else False)
    )
    gauss_info = (
        _test_residual_gaussianity(sim_result.data_obs, is_static)
        if sim_result is not None
        else {"n_gaussian": 0, "n_tested": 0, "median_p": 1.0, "appears_gaussian": False}
    )
    max_ac = _test_max_autocorr(sim_result.data_obs) if (sim_result is not None and not is_static) else 0.0
    nonlin_info = (
        _test_quadratic_nonlinearity(sim_result.data_obs, is_static)
        if sim_result is not None
        else {"max_partial_r2": 0.0, "min_p": 1.0, "is_nonlinear": False}
    )

    has_envs = False
    if sim_result is not None:
        has_envs = _extract_environments(sim_result, interv_data=interv_data) is not None
    elif switches is not None:
        has_envs = bool(getattr(switches, "regime_changes", False) or switches.F10_nonstationary or switches.interventions_on)

    linear_ts_methods = {"Granger", "PCMCI+", "PCMCI", "LPCMCI", "VAR-LiNGAM", "DYNOTEARS"}

    out: Dict[str, AutoWeightInfo] = {}
    for m_name in methods:
        mult = 1.0
        reasons: List[str] = []
        m_dtype = METHOD_DATA_TYPE.get(m_name, "any")

        # 1. Data-type compatibility
        if m_dtype == "time series" and is_static:
            mult *= 0.0
            reasons.append("×0.0 — requires time-series data (workspace is static i.i.d.)")
        elif m_dtype == "i.i.d." and (not is_static) and max_ac > 0.30:
            mult *= 0.3
            reasons.append(f"×0.3 — assumes i.i.d. samples, but lag-1 autocorrelation is {max_ac:.2f}")

        # 2. Residual Gaussianity for LiNGAM family (DirectLiNGAM / VAR-LiNGAM)
        if m_name in ("DirectLiNGAM", "VAR-LiNGAM") and gauss_info["appears_gaussian"]:
            mult *= 0.3
            reasons.append(
                f"×0.3 — residuals appear Gaussian (Shapiro p ≥ 0.01 on "
                f"{gauss_info['n_gaussian']}/{gauss_info['n_tested']} vars, median p={gauss_info['median_p']:.2f})"
            )

        # 3. Genuine environments for ICP
        if m_name == "ICP" and not has_envs:
            mult *= 0.0
            reasons.append("×0.0 — no regime changes, ramp, or interventions in this data")

        # 4. Strong nonlinear interactions detected
        sindy_deg = int((method_overrides or {}).get("SINDy", {}).get("degree", 1))
        if nonlin_info["is_nonlinear"] and (m_name in linear_ts_methods or (m_name == "SINDy" and sindy_deg == 1)):
            mult *= 0.6
            reasons.append(
                f"×0.6 — strong nonlinear interaction in residuals (partial R²={nonlin_info['max_partial_r2']:.2f})"
            )

        out[m_name] = AutoWeightInfo(method=m_name, multiplier=round(mult, 4), reasons=reasons)
    return out


# ---------------------------------------------------------------------------
# Stage 2B: Verify & Intervention Support Flags (for Pipeline rule)
# ---------------------------------------------------------------------------
def extract_verify_and_intervention_support(
    variables: Sequence[str],
    *,
    method_stabilities: Optional[Dict[str, MethodStabilityData]] = None,
    tau_stab: float = 0.6,
    method_results: Optional[Dict[str, MethodResult]] = None,
    verify_results: Optional[Dict[Any, Any]] = None,
    group_map: Optional[Dict[str, Optional[str]]] = None,
) -> Dict[Tuple[int, int], List[str]]:
    """Collect edges corroborated by Interventions or completed Verify checks."""
    vars_list = list(variables)
    var_idx = {v: i for i, v in enumerate(vars_list)}
    n = len(vars_list)
    gmap = group_map if group_map is not None else METHOD_EVIDENCE_GROUP
    flags: Dict[Tuple[int, int], List[str]] = {}

    def _add_flag(i: int, j: int, tag: str) -> None:
        lst = flags.setdefault((i, j), [])
        if tag not in lst:
            lst.append(tag)

    # 1. Intervention support from active Stage 1 Event study methods
    if method_stabilities:
        for m_name, m_data in method_stabilities.items():
            grp = gmap.get(m_name, m_data.evidence_group)
            if grp != "Interventions" or m_data.n_runs <= 0:
                continue
            if m_data.freq_dir.shape != (n, n):
                continue
            for i in range(n):
                for j in range(n):
                    if i != j and m_data.freq_dir[i, j] >= tau_stab - 1e-12:
                        _add_flag(i, j, f"Interventions ({m_name})")

    # 2. Intervention support from single-run workspace Event study results
    if method_results:
        for m_name, res in method_results.items():
            grp = gmap.get(m_name, method_evidence_group(m_name))
            if grp != "Interventions" or res.status != "done":
                continue
            r_idx = {v: k for k, v in enumerate(res.variables)}
            for i, src in enumerate(vars_list):
                for j, dst in enumerate(vars_list):
                    if i == j or src not in r_idx or dst not in r_idx:
                        continue
                    ri, rj = r_idx[src], r_idx[dst]
                    if res.adj[ri, rj] == 1 and res.undecided[ri, rj] == 0:
                        _add_flag(i, j, f"Interventions ({m_name})")

    # 3. Verify check support (data subsets agreement + implied independences PASS)
    if verify_results:
        for key, chk in verify_results.items():
            if not isinstance(key, tuple) or len(key) != 2:
                continue
            m_name, chk_id = key
            m_res = (method_results or {}).get(m_name)
            if chk_id == "subsets" and getattr(chk, "status", "") in ("PASS", "WARN"):
                metrics = getattr(chk, "metrics", {}) or {}
                only1 = set(metrics.get("only_half1", []))
                only2 = set(metrics.get("only_half2", []))
                if m_res is not None and m_res.status == "done":
                    r_idx = {v: k for k, v in enumerate(m_res.variables)}
                    for i, src in enumerate(vars_list):
                        for j, dst in enumerate(vars_list):
                            if i == j or src not in r_idx or dst not in r_idx:
                                continue
                            ri, rj = r_idx[src], r_idx[dst]
                            edge_str = f"{src} → {dst}"
                            if (
                                m_res.adj[ri, rj] == 1
                                and m_res.undecided[ri, rj] == 0
                                and edge_str not in only1
                                and edge_str not in only2
                            ):
                                _add_flag(i, j, f"Verify: subsets ({m_name})")
            elif chk_id == "implied_indep" and getattr(chk, "status", "") == "PASS":
                if m_res is not None and m_res.status == "done":
                    r_idx = {v: k for k, v in enumerate(m_res.variables)}
                    for i, src in enumerate(vars_list):
                        for j, dst in enumerate(vars_list):
                            if i == j or src not in r_idx or dst not in r_idx:
                                continue
                            ri, rj = r_idx[src], r_idx[dst]
                            if m_res.adj[ri, rj] == 1 and m_res.undecided[ri, rj] == 0:
                                _add_flag(i, j, f"Verify: implied indep PASS ({m_name})")
    return flags


# ---------------------------------------------------------------------------
# Stage 2C: Core Voting & Combination Rules
# ---------------------------------------------------------------------------
def _compute_group_votes(
    method_stabilities: Dict[str, MethodStabilityData],
    variables: List[str],
    tau_stab: float,
    effective_weights: Dict[str, float],
    group_aware: bool,
    group_agg: str,
    group_map: Dict[str, Optional[str]],
) -> Dict[str, Any]:
    """Compute per-group directed & undecided votes over observed variables."""
    n = len(variables)
    active_methods: List[str] = []
    skipped_methods: Dict[str, str] = {}

    for m_name, m_data in method_stabilities.items():
        if str(m_name).startswith("Baseline:"):
            continue
        w = float(effective_weights.get(m_name, 1.0))
        if m_data.status != "done" or m_data.n_runs <= 0:
            reason = m_data.notes or f"status={m_data.status}"
            skipped_methods[m_name] = reason
            continue
        if w <= 0.0:
            skipped_methods[m_name] = "weight = 0"
            continue
        active_methods.append(m_name)

    # Group partitioning
    group_members: Dict[str, List[str]] = {}
    if group_aware:
        for m_name in active_methods:
            grp = group_map.get(m_name, method_stabilities[m_name].evidence_group) or m_name
            group_members.setdefault(grp, []).append(m_name)
        # Canonical ordering matching EVIDENCE_GROUPS_ORDER, plus any custom groups
        ordered_groups = [g for g in EVIDENCE_GROUPS_ORDER if g in group_members] + [
            g for g in group_members if g not in EVIDENCE_GROUPS_ORDER
        ]
    else:
        for m_name in active_methods:
            group_members[m_name] = [m_name]
        ordered_groups = list(active_methods)

    # Per-method binary keep matrices at tau_stab
    kept_dir: Dict[str, np.ndarray] = {}
    kept_undec: Dict[str, np.ndarray] = {}
    for m_name in active_methods:
        m_data = method_stabilities[m_name]
        fd = np.asarray(m_data.freq_dir, dtype=float)
        fu = np.asarray(m_data.freq_undec, dtype=float)
        kd = (fd >= tau_stab - 1e-12).astype(int)
        # Stable adjacency with unstable or missing orientation -> undecided (do not drop)
        if m_data.freq_pair is not None:
            fp = np.asarray(m_data.freq_pair, dtype=float)
        else:
            fp = np.minimum(1.0, fd + fd.T + np.maximum(fu, fu.T))
        pair_neither_dir = (kd == 0) & (kd.T == 0)
        ku = (
            (kd == 0)
            & (
                (fu >= tau_stab - 1e-12)
                | ((fd + fu) >= tau_stab - 1e-12)
                | (pair_neither_dir & (fp >= tau_stab - 1e-12))
            )
        ).astype(int)
        np.fill_diagonal(kd, 0)
        np.fill_diagonal(ku, 0)
        kept_dir[m_name] = kd
        kept_undec[m_name] = ku

    # Aggregate into per-group directed & undecided votes
    dir_group_count = np.zeros((n, n), dtype=int)
    dir_vote_weight = np.zeros((n, n), dtype=float)
    undec_group_count = np.zeros((n, n), dtype=int)
    adj_pair_group_count = np.zeros((n, n), dtype=int)
    adj_pair_vote_weight = np.zeros((n, n), dtype=float)

    group_dir_vote: Dict[str, np.ndarray] = {}
    group_undec_vote: Dict[str, np.ndarray] = {}
    group_pair_vote: Dict[str, np.ndarray] = {}
    group_weights: Dict[str, float] = {}

    for grp in ordered_groups:
        members = group_members[grp]
        m_ws = [float(effective_weights.get(m, 1.0)) for m in members]
        sum_w = sum(m_ws)
        g_w = max(m_ws) if group_agg == "any" else (sum_w / max(1, len(members)))
        group_weights[grp] = g_w

        g_dir = np.zeros((n, n), dtype=float)
        g_und = np.zeros((n, n), dtype=float)
        g_pair = np.zeros((n, n), dtype=float)

        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                if group_agg == "majority":
                    w_dir_yes = sum(
                        float(effective_weights.get(m, 1.0)) for m in members if kept_dir[m][i, j] == 1
                    )
                    if w_dir_yes > 0.5 * sum_w + 1e-12:
                        # Group votes directed i -> j with group weight
                        g_dir[i, j] = g_w
                else:
                    # Default 'any': group votes if any member kept i -> j
                    voters_w = [
                        float(effective_weights.get(m, 1.0)) for m in members if kept_dir[m][i, j] == 1
                    ]
                    if voters_w:
                        g_dir[i, j] = max(voters_w)

        # Undecided & pair-level adjacency vote per group (for i < j)
        for i in range(n):
            for j in range(i + 1, n):
                if g_dir[i, j] > 0 or g_dir[j, i] > 0:
                    pv = max(g_dir[i, j], g_dir[j, i])
                    g_pair[i, j] = pv
                    g_pair[j, i] = pv
                else:
                    if group_agg == "majority":
                        w_adj_yes = sum(
                            float(effective_weights.get(m, 1.0))
                            for m in members
                            if (
                                kept_undec[m][i, j] == 1
                                or kept_undec[m][j, i] == 1
                                or kept_dir[m][i, j] == 1
                                or kept_dir[m][j, i] == 1
                            )
                        )
                        if w_adj_yes > 0.5 * sum_w + 1e-12:
                            g_und[i, j] = g_w
                            g_und[j, i] = g_w
                            g_pair[i, j] = g_w
                            g_pair[j, i] = g_w
                    else:
                        u_ws = [
                            float(effective_weights.get(m, 1.0))
                            for m in members
                            if (kept_undec[m][i, j] == 1 or kept_undec[m][j, i] == 1)
                        ]
                        if u_ws:
                            uv = max(u_ws)
                            g_und[i, j] = uv
                            g_und[j, i] = uv
                            g_pair[i, j] = uv
                            g_pair[j, i] = uv

        group_dir_vote[grp] = g_dir
        group_undec_vote[grp] = g_und
        group_pair_vote[grp] = g_pair

        dir_group_count += (g_dir > 0).astype(int)
        dir_vote_weight += g_dir
        undec_group_count += (g_und > 0).astype(int)
        adj_pair_group_count += (g_pair > 0).astype(int)
        adj_pair_vote_weight += g_pair

    total_group_weight = float(sum(group_weights.values()))

    # Cell breakdown for rich hover tooltips
    cell_breakdown: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            entries: List[Dict[str, Any]] = []
            for grp in ordered_groups:
                for m_name in group_members[grp]:
                    md = method_stabilities[m_name]
                    entries.append(
                        {
                            "method": m_name,
                            "group": grp,
                            "f_dir": float(md.freq_dir[i, j]),
                            "f_undec": float(md.freq_undec[i, j]),
                            "kept_dir": bool(kept_dir[m_name][i, j] == 1),
                            "kept_undec": bool(kept_undec[m_name][i, j] == 1),
                            "weight": float(effective_weights.get(m_name, 1.0)),
                        }
                    )
            cell_breakdown[(i, j)] = entries

    return {
        "active_methods": active_methods,
        "skipped_methods": skipped_methods,
        "ordered_groups": ordered_groups,
        "group_members": group_members,
        "group_weights": group_weights,
        "group_dir_vote": group_dir_vote,
        "group_undec_vote": group_undec_vote,
        "group_pair_vote": group_pair_vote,
        "dir_group_count": dir_group_count,
        "dir_vote_weight": dir_vote_weight,
        "undec_group_count": undec_group_count,
        "adj_pair_group_count": adj_pair_group_count,
        "adj_pair_vote_weight": adj_pair_vote_weight,
        "total_group_weight": total_group_weight,
        "cell_breakdown": cell_breakdown,
    }


def _apply_rule_and_direction(
    votes: Dict[str, Any],
    n: int,
    rule: str,
    k_groups: int,
    *,
    group_map: Dict[str, Optional[str]],
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Apply combination rule and resolve A->B vs B->A direction (ties -> undecided)."""
    adj = np.zeros((n, n), dtype=int)
    undec = np.zeros((n, n), dtype=int)
    notes: List[str] = []

    ordered_groups: List[str] = votes["ordered_groups"]
    G = len(ordered_groups)
    if G == 0:
        notes.append("No active methods with positive weight.")
        return adj, undec, notes

    dir_w: np.ndarray = votes["dir_vote_weight"]
    pair_w: np.ndarray = votes["adj_pair_vote_weight"]
    total_w: float = float(votes["total_group_weight"])
    group_pair_vote: Dict[str, np.ndarray] = votes["group_pair_vote"]
    group_members: Dict[str, List[str]] = votes["group_members"]

    if rule == "pipeline":
        # Stage P1: Prediction (Granger) union proposes candidate unordered pairs
        pred_groups = [
            g for g in ordered_groups
            if g == "Prediction" or any(group_map.get(m) == "Prediction" for m in group_members[g])
        ]
        if pred_groups:
            cand_mat = np.zeros((n, n), dtype=int)
            for pg in pred_groups:
                cand_mat |= (group_pair_vote[pg] > 0).astype(int)
        else:
            cand_mat = (pair_w > 0).astype(int)
            notes.append(
                "No Prediction (Granger) method selected — using union of active groups as Pipeline candidates."
            )

        # Stage P2: Confirm only if CI or Noise-shape group supports adjacency
        confirm_groups = [
            g for g in ordered_groups
            if g in ("Conditional independence", "Noise shape")
            or any(group_map.get(m) in ("Conditional independence", "Noise shape") for m in group_members[g])
        ]
        if not confirm_groups:
            notes.append(
                "Pipeline confirmation requires at least one Conditional independence or Noise-shape method."
            )
            return adj, undec, notes

        conf_mat = np.zeros((n, n), dtype=int)
        for cg in confirm_groups:
            conf_mat |= (group_pair_vote[cg] > 0).astype(int)

        accepted_pairs = (cand_mat > 0) & (conf_mat > 0)
    else:
        if rule == "union":
            thr = 1e-9
        elif rule == "intersection":
            thr = max(1e-9, total_w - 1e-9)
        elif rule == "majority_groups":
            k_maj = max(1, int(math.ceil(G / 2.0)))
            thr = float(k_maj) - 1e-9
        else:
            # 'at_least_k': compare directly against weighted group votes
            k_eff = max(1, min(int(k_groups), G))
            thr = float(k_eff) - 1e-9
        accepted_pairs = pair_w >= thr

    # Direction resolution: count A->B and B->A votes separately; ties or no-direction -> undecided
    for i in range(n):
        for j in range(i + 1, n):
            if not accepted_pairs[i, j]:
                continue
            w_ij = float(dir_w[i, j])
            w_ji = float(dir_w[j, i])
            if w_ij <= 1e-12 and w_ji <= 1e-12:
                # Only "adjacent, no direction" evidence (e.g. FCI circle / PC undirected)
                undec[i, j] = 1
                undec[j, i] = 1
            elif abs(w_ij - w_ji) <= 1e-9:
                # Direction tie between A -> B and B -> A -> undecided (do not drop)
                undec[i, j] = 1
                undec[j, i] = 1
            elif w_ij > w_ji:
                adj[i, j] = 1
            else:
                adj[j, i] = 1

    np.fill_diagonal(adj, 0)
    np.fill_diagonal(undec, 0)
    return adj, undec, notes


def combine_ensemble(
    method_stabilities: Dict[str, MethodStabilityData],
    truth: TrueGraphResult,
    *,
    tau_stab: float = DEFAULT_PARAMS["ensemble_default_tau_stab"],
    rule: str = DEFAULT_PARAMS["ensemble_default_rule"],
    k_groups: int = DEFAULT_PARAMS["ensemble_default_k"],
    group_aware: bool = DEFAULT_PARAMS["ensemble_default_group_aware"],
    group_agg: str = DEFAULT_PARAMS["ensemble_default_group_agg"],
    manual_weights: Optional[Dict[str, float]] = None,
    auto_weights: bool = DEFAULT_PARAMS["ensemble_default_auto_weights"],
    auto_weight_details: Optional[Dict[str, AutoWeightInfo]] = None,
    group_map: Optional[Dict[str, Optional[str]]] = None,
    support_flags: Optional[Dict[Tuple[int, int], List[str]]] = None,
    has_truth: bool = True,
    n_seeds: int = 20,
    resampling: str = "seeds",
    runtime_sec: float = 0.0,
    stamp: Optional[Dict[str, Any]] = None,
) -> EnsembleResult:
    """Run Stage 2 group-aware voting on Stage 1 per-method stabilities."""
    t0 = time.perf_counter()
    obs_vars = list(truth.observed_vars)
    n = len(obs_vars)
    gmap = dict(METHOD_EVIDENCE_GROUP)
    if group_map is not None:
        gmap.update(group_map)

    # Compute final effective per-method weights
    aw_details = dict(auto_weight_details or {})
    effective_weights: Dict[str, float] = {}
    for m_name in method_stabilities:
        base_w = float((manual_weights or {}).get(m_name, 1.0))
        if auto_weights and m_name in aw_details:
            eff_w = max(0.0, base_w * float(aw_details[m_name].multiplier))
        else:
            eff_w = max(0.0, base_w)
        effective_weights[m_name] = round(eff_w, 4)

    votes = _compute_group_votes(
        method_stabilities=method_stabilities,
        variables=obs_vars,
        tau_stab=float(tau_stab),
        effective_weights=effective_weights,
        group_aware=bool(group_aware),
        group_agg=str(group_agg),
        group_map=gmap,
    )

    ordered_groups: List[str] = votes["ordered_groups"]
    G = len(ordered_groups)
    if str(rule) == "majority_groups":
        k_clamped = max(1, int(math.ceil(max(1, G) / 2.0)))
    elif str(rule) == "intersection":
        k_clamped = max(1, G)
    elif str(rule) == "union":
        k_clamped = 1
    else:
        k_clamped = max(1, min(int(k_groups), max(1, G)))

    adj, undec, pipe_notes = _apply_rule_and_direction(
        votes, n, rule=str(rule), k_groups=k_clamped, group_map=gmap
    )

    # Colour-intensity vote share in [0, 1] per cell (i, j)
    denom = float(max(1, G))
    vote_share = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if undec[i, j] == 1:
                vote_share[i, j] = float(votes["adj_pair_group_count"][i, j]) / denom
            else:
                vote_share[i, j] = float(votes["dir_group_count"][i, j]) / denom

    # Score ensemble using the exact same scoring function as single methods
    ens_score = score_graph(adj, truth, undec) if has_truth else None

    # Build standard MethodResult for Compare tab & downstream tools
    rule_txt = ENSEMBLE_RULE_LABELS.get(rule, rule)
    if rule == "at_least_k":
        k_note = f"k={k_clamped}/{G}"
    elif rule == "majority_groups":
        k_note = f"k=⌈{G}/2⌉={k_clamped}/{G}"
    else:
        k_note = f"{rule} (G={G})"
    ens_notes = (
        f"Ensemble ({rule_txt}, {k_note}, τ_stab={tau_stab:.2f}, "
        f"{'group-aware' if group_aware else 'per-method'} [{group_agg}]"
        + (", Auto weights" if auto_weights else "")
        + f"); {int(adj.sum())} directed, {int(undec.sum() // 2)} undecided pairs."
    )
    ens_method_res = MethodResult(
        name="Ensemble",
        variables=obs_vars,
        adj=adj.copy(),
        undecided=undec.copy(),
        runtime_sec=float(runtime_sec) + (time.perf_counter() - t0),
        status="done" if G > 0 else "not_applicable",
        weights=vote_share.copy(),
        notes=ens_notes,
        extra={
            "rule": rule,
            "k_groups": k_clamped,
            "n_groups": G,
            "tau_stab": float(tau_stab),
            "group_aware": bool(group_aware),
            "active_groups": list(ordered_groups),
        },
    )

    # Explanatory F1-against-k curve (k = 1 .. G)
    f1_k_rows: List[Dict[str, Any]] = []
    if G > 0:
        for k_val in range(1, G + 1):
            a_k, u_k, _ = _apply_rule_and_direction(
                votes, n, rule="at_least_k", k_groups=k_val, group_map=gmap
            )
            n_dir_k = int(a_k.sum())
            n_und_k = int(u_k.sum())
            if has_truth:
                sc_k = score_graph(a_k, truth, u_k)
                f1_k_rows.append(
                    {
                        "k": k_val,
                        "G": G,
                        "f1_strict": sc_k.f1_strict,
                        "f1_lenient": sc_k.f1_lenient,
                        "precision_strict": sc_k.precision_strict,
                        "recall_strict": sc_k.recall_strict,
                        "shd": sc_k.shd,
                        "n_edges": n_dir_k,
                        "n_undecided": n_und_k,
                    }
                )
            else:
                f1_k_rows.append(
                    {
                        "k": k_val,
                        "G": G,
                        "f1_strict": float("nan"),
                        "f1_lenient": float("nan"),
                        "precision_strict": float("nan"),
                        "recall_strict": float("nan"),
                        "shd": float("nan"),
                        "n_edges": n_dir_k,
                        "n_undecided": n_und_k,
                    }
                )
    f1_vs_k_df = pd.DataFrame(f1_k_rows)

    # Per-method summary + Comparison table (Ensemble vs Fair Stage-1 Best single vs Baselines)
    per_m_rows: List[Dict[str, Any]] = []
    best_stab_row: Optional[Dict[str, Any]] = None
    best_stab_f1 = -1.0
    best_mean_row: Optional[Dict[str, Any]] = None
    best_mean_f1 = -1.0

    for m_name in votes["active_methods"]:
        md = method_stabilities[m_name]
        grp = gmap.get(m_name, md.evidence_group) or m_name
        # Fair Stage 1 stability-filtered single-method graph at the same tau_stab
        m_adj = (md.freq_dir >= tau_stab - 1e-12).astype(int)
        fp_m = (
            np.asarray(md.freq_pair, dtype=float)
            if md.freq_pair is not None
            else np.minimum(1.0, md.freq_dir + md.freq_dir.T + np.maximum(md.freq_undec, md.freq_undec.T))
        )
        m_und = (
            (m_adj == 0)
            & (
                (md.freq_undec >= tau_stab - 1e-12)
                | ((m_adj == 0) & (m_adj.T == 0) & (fp_m >= tau_stab - 1e-12))
            )
        ).astype(int)
        np.fill_diagonal(m_adj, 0)
        np.fill_diagonal(m_und, 0)
        sc_m = score_graph(m_adj, truth, m_und) if has_truth else None

        rec = {
            "Method": method_label(m_name),
            "method_key": m_name,
            "Evidence group": grp,
            "Weight": effective_weights[m_name],
            "Runs": md.n_runs,
            "F1 strict (mean)": md.mean_f1_strict,
            "F1 lenient (mean)": md.mean_f1_lenient,
            "SHD (mean)": md.mean_shd,
            "F1 strict (τ_stab)": sc_m.f1_strict if sc_m else float("nan"),
            "F1 lenient (τ_stab)": sc_m.f1_lenient if sc_m else float("nan"),
            "SHD (τ_stab)": sc_m.shd if sc_m else float("nan"),
            "Found": sc_m.found if sc_m else int(m_adj.sum()),
            "Wrong": sc_m.wrong if sc_m else float("nan"),
            "Chain": sc_m.chain if sc_m else float("nan"),
            "Missed": sc_m.missed if sc_m else float("nan"),
            "Undecided": sc_m.undecided if sc_m else int(m_und.sum()),
        }
        per_m_rows.append(rec)

        if has_truth and sc_m is not None and sc_m.f1_strict > best_stab_f1:
            best_stab_f1 = sc_m.f1_strict
            best_stab_row = rec
        if has_truth and math.isfinite(md.mean_f1_strict) and md.mean_f1_strict > best_mean_f1:
            best_mean_f1 = md.mean_f1_strict
            best_mean_row = rec

    per_method_df = pd.DataFrame(per_m_rows)

    comp_rows: List[Dict[str, Any]] = []
    if has_truth and ens_score is not None:
        ens_lbl_suffix = (
            f", k={k_clamped}/{G}"
            if rule in ("at_least_k", "majority_groups")
            else ""
        )
        comp_rows.append(
            {
                "Model": f"Ensemble ({rule_txt}{ens_lbl_suffix})",
                "F1 strict": ens_score.f1_strict,
                "F1 lenient": ens_score.f1_lenient,
                "SHD": float(ens_score.shd),
                "Found": ens_score.found,
                "Wrong": ens_score.wrong,
                "Chain": ens_score.chain,
                "Missed": ens_score.missed,
                "Undecided": ens_score.undecided,
            }
        )
        if best_stab_row is not None:
            comp_rows.append(
                {
                    "Model": f"Best single w/ Stage 1 stability (fair): {best_stab_row['Method']} (τ={tau_stab:.2f})",
                    "F1 strict": best_stab_row["F1 strict (τ_stab)"],
                    "F1 lenient": best_stab_row["F1 lenient (τ_stab)"],
                    "SHD": float(best_stab_row["SHD (τ_stab)"]),
                    "Found": best_stab_row["Found"],
                    "Wrong": best_stab_row["Wrong"],
                    "Chain": best_stab_row["Chain"],
                    "Missed": best_stab_row["Missed"],
                    "Undecided": best_stab_row["Undecided"],
                }
            )
        if best_mean_row is not None:
            m_best_key = best_mean_row["method_key"]
            md_best = method_stabilities[m_best_key]
            comp_rows.append(
                {
                    "Model": f"Best single (per-run mean): {best_mean_row['Method']}",
                    "F1 strict": md_best.mean_f1_strict,
                    "F1 lenient": md_best.mean_f1_lenient,
                    "SHD": md_best.mean_shd,
                    "Found": best_mean_row["Found"],
                    "Wrong": best_mean_row["Wrong"],
                    "Chain": best_mean_row["Chain"],
                    "Missed": best_mean_row["Missed"],
                    "Undecided": best_mean_row["Undecided"],
                }
            )
        # Trivial baselines ("draw every arrow" and "draw nothing")
        all_adj = np.ones((n, n), dtype=int)
        np.fill_diagonal(all_adj, 0)
        sc_all = score_graph(all_adj, truth)
        empty_adj = np.zeros((n, n), dtype=int)
        sc_empty = score_graph(empty_adj, truth)
        for b_lbl, sc_b in (("Baseline: all (draw every arrow)", sc_all), ("Baseline: empty (draw nothing)", sc_empty)):
            comp_rows.append(
                {
                    "Model": b_lbl,
                    "F1 strict": sc_b.f1_strict,
                    "F1 lenient": sc_b.f1_lenient,
                    "SHD": float(sc_b.shd),
                    "Found": sc_b.found,
                    "Wrong": sc_b.wrong,
                    "Chain": sc_b.chain,
                    "Missed": sc_b.missed,
                    "Undecided": sc_b.undecided,
                }
            )
    comparison_df = pd.DataFrame(comp_rows)

    return EnsembleResult(
        variables=obs_vars,
        truth=truth,
        has_truth=has_truth,
        adj=adj,
        undecided=undec,
        method_result=ens_method_res,
        score=ens_score,
        rule=str(rule),
        tau_stab=float(tau_stab),
        k_groups=k_clamped,
        group_aware=bool(group_aware),
        group_agg=str(group_agg),
        auto_weights=bool(auto_weights),
        n_active_groups=G,
        active_groups=ordered_groups,
        group_members=votes["group_members"],
        skipped_methods=votes["skipped_methods"],
        effective_weights=effective_weights,
        auto_weight_details=aw_details,
        dir_group_count=votes["dir_group_count"],
        dir_vote_weight=votes["dir_vote_weight"],
        undec_group_count=votes["undec_group_count"],
        adj_pair_group_count=votes["adj_pair_group_count"],
        adj_pair_vote_weight=votes["adj_pair_vote_weight"],
        total_group_weight=float(votes["total_group_weight"]),
        vote_share=vote_share,
        cell_breakdown=votes["cell_breakdown"],
        support_flags=dict(support_flags or {}),
        pipeline_notes=pipe_notes,
        method_stabilities=method_stabilities,
        f1_vs_k_df=f1_vs_k_df,
        comparison_df=comparison_df,
        per_method_df=per_method_df,
        n_seeds=int(n_seeds),
        resampling=str(resampling),
        runtime_sec=float(runtime_sec) + (time.perf_counter() - t0),
        stamp=dict(stamp or {}),
    )


# ---------------------------------------------------------------------------
# Reset-to-Defaults Helper (Ensemble Tab UI — preserves all Stage 1 caches)
# ---------------------------------------------------------------------------
def reset_ensemble_widget_state(
    state: Dict[str, Any],
    ws_id: str,
    *,
    default_methods: Sequence[str],
    all_weight_methods: Sequence[str],
    is_csv_ws: bool = False,
) -> None:
    """Restore all Ensemble UI settings for ws_id back to config.py defaults.

    Intentionally never touches cached Stage 1 runs or existing Ensemble results.
    """
    prefix = f"{ws_id}_"
    state[f"{prefix}ens_mode"] = "bootstrap" if is_csv_ws else "seeds"
    state[f"{prefix}ens_n_seeds"] = int(DEFAULT_PARAMS["ensemble_default_seeds"])
    state[f"{prefix}ens_block_len"] = int(DEFAULT_PARAMS["bootstrap_block_len"])
    state[f"{prefix}ens_methods"] = list(default_methods)
    state[f"{prefix}ens_tau_stab"] = float(DEFAULT_PARAMS["ensemble_default_tau_stab"])
    state[f"{prefix}ens_rule"] = str(DEFAULT_PARAMS["ensemble_default_rule"])
    state[f"{prefix}ens_k_groups"] = int(DEFAULT_PARAMS["ensemble_default_k"])
    state[f"{prefix}ens_group_aware"] = bool(DEFAULT_PARAMS["ensemble_default_group_aware"])
    state[f"{prefix}ens_group_agg"] = str(DEFAULT_PARAMS["ensemble_default_group_agg"])
    state[f"{prefix}ens_auto_weights"] = bool(DEFAULT_PARAMS["ensemble_default_auto_weights"])
    for m_nm in all_weight_methods:
        state[f"{prefix}ens_mw_{m_nm}"] = 1.0


# ---------------------------------------------------------------------------
# Sweep Integration: Evaluate Ensemble Across Swept Parameter Values
# ---------------------------------------------------------------------------
def append_ensemble_to_sweep(
    sweep_res: SweepResult,
    *,
    tau_stab: float = DEFAULT_PARAMS["ensemble_default_tau_stab"],
    rule: str = DEFAULT_PARAMS["ensemble_default_rule"],
    k_groups: int = DEFAULT_PARAMS["ensemble_default_k"],
    group_aware: bool = DEFAULT_PARAMS["ensemble_default_group_aware"],
    group_agg: str = DEFAULT_PARAMS["ensemble_default_group_agg"],
    group_map: Optional[Dict[str, Optional[str]]] = None,
    has_truth: bool = True,
) -> SweepResult:
    """Append 'Ensemble' rows to an existing SweepResult without rerunning base methods.

    At each swept parameter value:
      - If S >= 3 seeds ran, uses S leave-one-out Stage-1+2 ensemble evaluations (each
        computing stability over S-1 seeds against tau_stab) so both tau_stab and a
        seed-level 95 % CI band are faithfully represented.
      - If S < 3 seeds ran (e.g. fixed CSV), evaluates Stage 2 voting directly per seed.
    """
    from sweep import apply_param_value
    from truth import true_graph

    df = sweep_res.table
    member_methods = [m for m in sweep_res.methods if not str(m).startswith("Baseline:") and m != "Ensemble"]
    if df.empty or len(member_methods) < 2:
        return sweep_res

    ens_rows: List[Dict[str, Any]] = []
    for val in sweep_res.values:
        sw_val, _ = apply_param_value(sweep_res.base_switches, sweep_res.param_key, val)
        truth_val = sweep_res.truth if sweep_res.resampling == "fixed" else true_graph(sw_val)
        obs_vars = list(truth_val.observed_vars)
        n_obs = len(obs_vars)

        sub_val = df[(df["param_value"] == val) & (df["method"].isin(member_methods))]
        seeds_here = list(dict.fromkeys(sub_val["seed"].tolist()))
        if not seeds_here:
            continue

        # Pre-extract per-(method, seed) binary drawn/undecided matrices
        per_m_seed: Dict[str, Dict[int, Tuple[np.ndarray, np.ndarray]]] = {m: {} for m in member_methods}
        for _, r in sub_val.iterrows():
            if r["status"] != "done" or r["drawn_adj"] is None:
                continue
            a = np.asarray(r["drawn_adj"], dtype=int)
            u = np.asarray(r["undecided_mask"], dtype=int)
            if a.shape == (n_obs, n_obs):
                per_m_seed[str(r["method"])][int(r["seed"])] = (
                    ((a > 0) & (u == 0)).astype(float),
                    (u > 0).astype(float),
                )

        use_loo = len(seeds_here) >= 3
        for r_idx, sd in enumerate(seeds_here):
            active_seeds = [s for s in seeds_here if s != sd] if use_loo else [sd]
            stabs: Dict[str, MethodStabilityData] = {}
            for m_name in member_methods:
                mats = [per_m_seed[m_name][s] for s in active_seeds if s in per_m_seed[m_name]]
                if not mats:
                    continue
                f_dir = np.mean([x[0] for x in mats], axis=0)
                f_und = np.mean([x[1] for x in mats], axis=0)
                stabs[m_name] = MethodStabilityData(
                    method=m_name,
                    evidence_group=group_map[m_name] if (group_map and m_name in group_map) else method_evidence_group(m_name),
                    variables=obs_vars,
                    n_runs=len(mats),
                    freq_dir=f_dir,
                    freq_undec=f_und,
                )

            if not stabs:
                continue

            ens_res = combine_ensemble(
                stabs,
                truth_val,
                tau_stab=tau_stab if use_loo else 0.5,
                rule=rule,
                k_groups=k_groups,
                group_aware=group_aware,
                group_agg=group_agg,
                group_map=group_map,
                has_truth=has_truth,
                n_seeds=len(active_seeds),
                resampling=sweep_res.resampling,
            )

            sc = ens_res.score
            ens_rows.append(
                {
                    "param_name": sweep_res.param_key or "fixed",
                    "param_value": val,
                    "seed": int(sd),
                    "run_idx": r_idx,
                    "method": "Ensemble",
                    "method_label": "Ensemble",
                    "data_type": "any",
                    "status": "done" if ens_res.n_active_groups > 0 else "not_applicable",
                    "found": sc.found if sc else np.nan,
                    "wrong": sc.wrong if sc else np.nan,
                    "chain": sc.chain if sc else np.nan,
                    "missed": sc.missed if sc else np.nan,
                    "undecided": sc.undecided if sc else int(np.sum(ens_res.undecided > 0)),
                    "precision_strict": sc.precision_strict if sc else np.nan,
                    "recall_strict": sc.recall_strict if sc else np.nan,
                    "f1_strict": sc.f1_strict if sc else np.nan,
                    "precision_lenient": sc.precision_lenient if sc else np.nan,
                    "recall_lenient": sc.recall_lenient if sc else np.nan,
                    "f1_lenient": sc.f1_lenient if sc else np.nan,
                    "ancestral_f1": sc.ancestral_f1 if sc else np.nan,
                    "shd": sc.shd if sc else np.nan,
                    "runtime_sec": ens_res.runtime_sec,
                    "notes": ens_res.method_result.notes,
                    "drawn_adj": ens_res.adj.copy(),
                    "undecided_mask": ens_res.undecided.copy(),
                    "obs_vars": obs_vars,
                }
            )

    if not ens_rows:
        return sweep_res

    new_methods = list(sweep_res.methods)
    if "Ensemble" not in new_methods:
        # Insert Ensemble right before Baselines so it stands out in charts & tables
        b_idx = next((i for i, m in enumerate(new_methods) if str(m).startswith("Baseline:")), len(new_methods))
        new_methods.insert(b_idx, "Ensemble")

    new_table = pd.concat([df[df["method"] != "Ensemble"], pd.DataFrame(ens_rows)], ignore_index=True)
    return SweepResult(
        param_key=sweep_res.param_key,
        param_label=sweep_res.param_label,
        values=sweep_res.values,
        methods=new_methods,
        seeds=sweep_res.seeds,
        resampling=sweep_res.resampling,
        block_len=sweep_res.block_len,
        base_switches=sweep_res.base_switches,
        truth=sweep_res.truth,
        table=new_table,
        cancelled=sweep_res.cancelled,
        completed_tasks=sweep_res.completed_tasks,
        total_tasks=sweep_res.total_tasks,
        runtime_sec=sweep_res.runtime_sec,
        stamp=sweep_res.stamp,
    )
