"""Data-only Cascade recommendation engine (Part B — never reads ground truth).

Runs quick statistical checks on observed data alone, applies transparent,
assumption-based rules to suggest candidate cascades, and optionally looks up
saved 20-seed benchmark scores AFTER the choice has already been made (labelled
'benchmark result, not used to choose').
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from cascade import (
    CASCADE_PRESETS,
    apply_uniform_tau_to_config,
    cascade_flow_label,
    default_cascade_config,
    make_stage,
    run_change_window_filter,
    run_hmm_time_filter,
    stages_from_config,
)
from config import DEFAULT_PARAMS, RESULTS_DIR, SimSwitches
from ensemble import _test_quadratic_nonlinearity, _test_residual_gaussianity
from methods.icp import _extract_environments
from simulate import SimResult
from truth import TrueGraphResult

GENERAL_RULES: List[str] = [
    "Keep the first stage loose (screen, α = 0.20) and the last stage strict (confirm, α = 0.05) so early stages do not drop true links that can never return.",
    "Use at most 3 stages unless there are many variables (> 10): extra stages add splitting loss and cumulative false-negative risk.",
    "Use the sample split (first half screens, second half confirms) only when each links stage keeps enough data: ≥ max(1,000, 40 × d × τ_max) samples per stage (chosen by regression sample-size reasoning, not tuned on scores). Note that under strong ramps/regime shifts, a chronological split may place different regimes in different stages.",
]


@dataclass
class DataCheckResult:
    """Outcome of a single truth-free diagnostic check on the observed data."""
    check_id: str
    label: str
    triggered: bool
    applicable: bool
    metric_text: str
    suggestion: str
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CascadeRecommendation:
    """One ranked cascade suggestion produced solely from DataCheckResult rules."""
    rank: int
    title: str
    matched_preset_key: Optional[str]
    cascade_config: Dict[str, Any]
    reason: str
    triggered_checks: List[str]
    split_data: bool
    split_reason: str
    warnings: List[str] = field(default_factory=list)


@dataclass
class RecommendationReport:
    """Full output of recommend_cascades() (strictly truth-free)."""
    n_samples: int
    n_vars: int
    is_static: bool
    tau_ref: int
    checks: List[DataCheckResult]
    general_rules: List[str]
    recommendations: List[CascadeRecommendation]
    runtime_sec: float


def _check_long_delays(
    df_obs: pd.DataFrame,
    *,
    tau_ref: int = 3,
    max_lag: int = 8,
    min_abs_r: float = 0.08,
    alpha: float = 0.01,
) -> Dict[str, Any]:
    """Test partial cross-correlation at lags > tau_ref after removing lags 1..tau_ref (VAR residuals).

    Projecting out lags 1..tau_ref prevents slow autocorrelation or short-lag indirect chains
    from masking as long direct transport delays, using Bonferroni-corrected Fisher-z tests.
    """
    X = df_obs.iloc[:5000].to_numpy(dtype=float)
    n, d = X.shape
    cols = list(df_obs.columns)
    cont = [j for j in range(d) if len(np.unique(np.round(X[:, j], 8))) > 4]
    if len(cont) < 2 or n <= max_lag + tau_ref * len(cont) + 25:
        return {"triggered": False, "peak_lag": 1, "max_r": 0.0, "p_bonf": 1.0, "pair": "", "suggested_tau": tau_ref}

    Xs = X[:, cont]
    sd = np.std(Xs, axis=0)
    Xs = (Xs - np.mean(Xs, axis=0)) / np.where(sd > 1e-8, sd, 1.0)
    m = len(cont)
    t0 = max_lag
    n_eff = n - t0
    Z = np.column_stack([np.ones(n_eff)] + [Xs[t0 - lg : n - lg, :] for lg in range(1, tau_ref + 1)])
    Y = Xs[t0:, :]
    RY = Y - Z @ np.linalg.lstsq(Z, Y, rcond=None)[0]
    ry_sd = np.std(RY, axis=0)

    n_tests = max(1, m * (m - 1) * max(1, max_lag - tau_ref))
    dof = max(1, n_eff - Z.shape[1] - 2)
    best_r = 0.0
    best_p = 1.0
    best_lag = 1
    best_pair = ""
    for lg in range(tau_ref + 1, max_lag + 1):
        Xl = Xs[t0 - lg : n - lg, :]
        RX = Xl - Z @ np.linalg.lstsq(Z, Xl, rcond=None)[0]
        rx_sd = np.std(RX, axis=0)
        for i in range(m):
            if rx_sd[i] < 1e-10:
                continue
            for j in range(m):
                if i == j or ry_sd[j] < 1e-10:
                    continue
                r = abs(float(np.corrcoef(RX[:, i], RY[:, j])[0, 1]))
                if np.isfinite(r) and r > best_r:
                    z = np.arctanh(min(r, 0.999999)) * np.sqrt(dof)
                    p = float(2.0 * stats.norm.sf(z))
                    best_r, best_p, best_lag = r, p, lg
                    best_pair = f"{cols[cont[i]]} → {cols[cont[j]]}"

    p_bonf = min(1.0, best_p * n_tests)
    triggered = bool(best_r >= min_abs_r and p_bonf < alpha and best_lag > tau_ref)
    suggested_tau = min(6, best_lag + 1) if triggered else tau_ref
    return {
        "triggered": triggered,
        "peak_lag": int(best_lag),
        "max_r": round(float(best_r), 3),
        "p_bonf": float(p_bonf),
        "pair": best_pair,
        "suggested_tau": int(suggested_tau),
    }


def _check_two_way_granger(
    df_obs: pd.DataFrame,
    *,
    p: int = 5,
    alpha: float = 1e-3,
) -> Dict[str, Any]:
    """Quick pairwise multivariate VAR(p) F-test for strong bidirectional links (closed-loop hint)."""
    X = df_obs.iloc[:2000].to_numpy(dtype=float)
    n, d = X.shape
    cols = list(df_obs.columns)
    cont = [j for j in range(d) if len(np.unique(np.round(X[:, j], 8))) > 4]
    if len(cont) < 2:
        return {"triggered": False, "pairs": [], "lag_used": p}
    m = len(cont)
    p_eff = max(1, min(int(p), 5, max(1, (n - 30) // max(1, m) - 1)))
    n_eff = n - p_eff
    if n_eff <= m * p_eff + 15:
        return {"triggered": False, "pairs": [], "lag_used": p_eff}

    Xs = X[:, cont]
    sd = np.std(Xs, axis=0)
    Xs = (Xs - np.mean(Xs, axis=0)) / np.where(sd > 1e-8, sd, 1.0)
    Z_cols = [np.ones(n_eff, dtype=float)]
    owners = [-1]
    for si in range(m):
        for lg in range(1, p_eff + 1):
            Z_cols.append(Xs[p_eff - lg : n - lg, si])
            owners.append(si)
    Z = np.column_stack(Z_cols)
    df2 = n_eff - Z.shape[1]
    if df2 <= 5:
        return {"triggered": False, "pairs": [], "lag_used": p_eff}

    fmat = np.zeros((m, m), dtype=float)
    pmat = np.ones((m, m), dtype=float)
    for j in range(m):
        y = Xs[p_eff:, j]
        bu, _, _, _ = np.linalg.lstsq(Z, y, rcond=None)
        rss_u = float(np.sum((y - Z @ bu) ** 2))
        if rss_u <= 1e-12:
            continue
        for i in range(m):
            if i == j:
                continue
            keep = [k for k, o in enumerate(owners) if o != i]
            Zr = Z[:, keep]
            br, _, _, _ = np.linalg.lstsq(Zr, y, rcond=None)
            rss_r = float(np.sum((y - Zr @ br) ** 2))
            fv = max(0.0, (rss_r - rss_u) / p_eff) / (rss_u / df2)
            fmat[i, j] = fv
            pmat[i, j] = float(stats.f.sf(fv, p_eff, df2))

    pairs: List[str] = []
    for i in range(m):
        for j in range(i + 1, m):
            if pmat[i, j] < alpha and pmat[j, i] < alpha:
                fmin = min(fmat[i, j], fmat[j, i])
                pairs.append(f"{cols[cont[i]]} ↔ {cols[cont[j]]} (min F={fmin:.1f})")
    return {"triggered": len(pairs) > 0, "pairs": pairs, "lag_used": p_eff}


def _dummy_sim_for_checks(
    df_obs: pd.DataFrame,
    is_static: bool,
    meta: Optional[Dict[str, Any]],
    seed: int = 42,
) -> SimResult:
    """Wrap observed data ONLY (empty dummy truth) so helper calls never see a real true graph."""
    vars_obs = list(df_obs.columns)
    n = len(vars_obs)
    empty = np.zeros((n, n), dtype=int)
    dummy_truth = TrueGraphResult(
        variables=vars_obs,
        observed_vars=vars_obs,
        hidden_vars=[],
        direct_adj=empty,
        ancestral_adj=empty.copy(),
        lagged_edges={},
        direct_edges=[],
        notes=[],
    )
    sw = SimSwitches(step_id="custom", static=bool(is_static), N=len(df_obs), seed=int(seed))
    return SimResult(
        data_full=df_obs,
        data_obs=df_obs,
        truth=dummy_truth,
        switches=sw,
        meta=dict(meta or {}),
    )


def _split_decision(
    n_samples: int,
    n_links_stages: int,
    n_vars: int = 1,
    tau_eff: int = 1,
) -> Tuple[bool, str]:
    """Reasoning-based split rule: require >= max(1000, 40 * d * tau) samples per links stage.

    Follows the standard ~40 observations-per-lagged-regressor rule of thumb under
    autocorrelation (never tuned on benchmark scores), matching the STOP A v2 finding that
    splitting helps suppress false positives on clean runs (N=5000, tau<=3) while hurting
    power on high-lag, multi-variable 3-stage cascades (e.g. Step 8, d=9, tau=5).
    """
    base_per = max(500, int(DEFAULT_PARAMS.get("cascade_recommend_split_min_n", 2000)) // 2)
    opp = int(DEFAULT_PARAMS.get("cascade_recommend_split_obs_per_param", 40))
    min_per = max(base_per, opp * max(1, int(n_vars)) * max(1, int(tau_eff)))
    k = max(1, int(n_links_stages))
    if k <= 1:
        return (False, "Single links stage — splitting does not apply.")
    needed = min_per * k
    per_stage = n_samples // k
    if n_samples >= needed:
        return (
            True,
            f"Split ON: {n_samples:,} samples leaves ~{per_stage:,}/stage "
            f"(≥ {min_per:,}/stage = max(1,000, {opp}×{n_vars}×{tau_eff})), keeping confirmation honest on disjoint rows.",
        )
    return (
        False,
        f"Split OFF: splitting {n_samples:,} samples across {k} links stages leaves ~{per_stage:,}/stage "
        f"(< {min_per:,}/stage = max(1,000, {opp}×{n_vars}×{tau_eff})), weakening test power. "
        "Keep same-data (note p-values are optimistic).",
    )


def _preset_cfg_with_split(
    preset_key: str,
    n_samples: int,
    n_vars: int = 1,
    tau_eff: int = 3,
    tau_override: Optional[int] = None,
) -> Tuple[Dict[str, Any], bool, str]:
    cfg = default_cascade_config(preset_key=preset_key)
    if tau_override is not None:
        cfg = apply_uniform_tau_to_config(cfg, int(tau_override))
    n_links = sum(1 for s in cfg["stages"] if s.get("filter_type", "links") == "links")
    sp, sp_rsn = _split_decision(n_samples, n_links, n_vars=n_vars, tau_eff=int(tau_override or tau_eff))
    cfg["split_data"] = sp
    return cfg, sp, sp_rsn


def recommend_cascades(
    df_obs: pd.DataFrame,
    is_static: bool = False,
    *,
    meta: Optional[Dict[str, Any]] = None,
    interv_data: Optional[Dict[str, Any]] = None,
    tau_ref: int = 3,
    seed: int = 42,
    run_hmm_check: bool = True,
) -> RecommendationReport:
    """Run all 7 Part B1 truth-free data checks and return ranked cascade suggestions.

    By construction this function never receives a true graph or preset ID, so it runs
    identically on real CSV datasets and on toy simulations.
    """
    t0 = time.perf_counter()
    n_samples, n_vars = int(df_obs.shape[0]), int(df_obs.shape[1])
    checks: List[DataCheckResult] = []
    # Strip any simulator-only metadata except genuine labeled environments / logged events
    safe_meta: Dict[str, Any] = {}
    if meta:
        for k in ("environments", "env_source", "env_description", "csv_events", "fault", "fault_onset", "additive_steps", "do_interventions", "source"):
            if k in meta:
                safe_meta[k] = meta[k]
    sim_obs = _dummy_sim_for_checks(df_obs, is_static, safe_meta, seed=seed)

    # 1. Many variables (> 10)
    many_v = n_vars > 10
    checks.append(
        DataCheckResult(
            check_id="many_vars",
            label="Many variables (> 10)",
            triggered=many_v,
            applicable=True,
            metric_text=f"{n_vars} observed variable(s) (threshold > 10)",
            suggestion=(
                "Start with a cheap loose screen (Granger, α = 0.20) to prune links before slower conditional-independence or nonlinear stages."
                if many_v
                else "Moderate variable count — pairwise or CI screens are both affordable."
            ),
            details={"n_vars": n_vars},
        )
    )

    # 2. Nonlinearity (quadratic residual partial R², matching Auto weights)
    if is_static:
        nl_info = {"max_partial_r2": 0.0, "min_p": 1.0, "is_nonlinear": False}
        checks.append(
            DataCheckResult(
                check_id="nonlinearity",
                label="Nonlinearity (quadratic residual R²)",
                triggered=False,
                applicable=False,
                metric_text="Not applicable on static i.i.d. data (lag-1 residual test requires time order).",
                suggestion="Use PC / GES / DirectLiNGAM for static data.",
                details=nl_info,
            )
        )
    else:
        nl_info = _test_quadratic_nonlinearity(df_obs, is_static=False)
        is_nl = bool(nl_info["is_nonlinear"])
        checks.append(
            DataCheckResult(
                check_id="nonlinearity",
                label="Nonlinearity (quadratic residual R²)",
                triggered=is_nl,
                applicable=True,
                metric_text=f"max partial R² = {nl_info['max_partial_r2']:.2f} (min p = {nl_info['min_p']:.2e}; trigger ≥ 0.15, p < 1e-4)",
                suggestion=(
                    "End with nonlinear PCMCI (GPDC or CMIknn) on the screened links to capture nonlinear interactions."
                    if is_nl
                    else "Residuals show no strong quadratic/multiplicative nonlinearity; linear stages are well-suited."
                ),
                details=nl_info,
            )
        )

    # 3. Non-Gaussian residuals (Shapiro-Wilk, matching Auto weights)
    ga_info = _test_residual_gaussianity(df_obs, is_static=is_static)
    is_non_g = bool((not ga_info["appears_gaussian"]) and ga_info["n_tested"] > 0)
    checks.append(
        DataCheckResult(
            check_id="non_gaussian",
            label="Non-Gaussian residuals (Shapiro)",
            triggered=is_non_g,
            applicable=ga_info["n_tested"] > 0,
            metric_text=(
                f"{ga_info['n_gaussian']}/{ga_info['n_tested']} continuous vars look Gaussian "
                f"(median p = {ga_info['median_p']:.3f})"
            ),
            suggestion=(
                "Put DirectLiNGAM (static) or VAR-LiNGAM (time series) as the stage that sets arrow directions."
                if is_non_g
                else "Residuals look mostly Gaussian — avoid relying on LiNGAM alone for orientation."
            ),
            details=ga_info,
        )
    )

    # 4. Regime changes found (labeled environments + CUSUM + HMM)
    has_labeled_env = False
    env_desc = ""
    cusum_n = 0
    hmm_distinct = False
    hmm_desc = "skipped"
    if is_static:
        checks.append(
            DataCheckResult(
                check_id="regime_changes",
                label="Regime changes (HMM / CUSUM / labels)",
                triggered=False,
                applicable=False,
                metric_text="Not applicable on static i.i.d. data.",
                suggestion="Time filters and lagged ICP require time-series data.",
            )
        )
    else:
        env_info = _extract_environments(sim_obs, interv_data=interv_data)
        has_labeled_env = env_info is not None
        env_desc = env_info["description"] if env_info is not None else "none"
        _, cw_info = run_change_window_filter(sim_obs, window_mode="cusum")
        cusum_n = len(cw_info.get("change_points", []))
        if run_hmm_check and n_samples >= 80:
            # Cap at 2000 rows for a snappy <0.5s interactive check
            df_hmm = df_obs.iloc[:2000] if n_samples > 2000 else df_obs
            sim_hmm = _dummy_sim_for_checks(df_hmm, False, safe_meta, seed=seed)
            _, h_info = run_hmm_time_filter(sim_hmm, k_min=2, k_max=3, seed=seed)
            hmm_distinct = bool(h_info.get("distinct_regime", False))
            hmm_desc = (
                f"K={h_info.get('chosen_k')}, max Δμ={h_info.get('max_mean_diff_sd', 0.0):.2f} SD"
                if hmm_distinct
                else "no distinct regime"
            )
        else:
            hmm_desc = "not run"

        # Trigger whenever genuine labeled environments exist, OR both HMM & CUSUM flag unlabelled shifts
        reg_triggered = bool(has_labeled_env or (hmm_distinct and cusum_n >= 1))
        if has_labeled_env:
            reg_sugg = (
                f"Labeled regimes available ({env_desc}) — offer ICP as a confirm stage, "
                "or a time filter (Change / fault windows) to isolate fault/event windows."
            )
        elif reg_triggered:
            reg_sugg = (
                "No labeled regime column, but HMM/CUSUM flagged shifts. You can try a time filter to inspect windows "
                "(note: normal random-step setpoint changes can also trigger HMM/CUSUM). Add regime labels to enable ICP."
            )
        else:
            reg_sugg = "No distinct regime changes detected; ICP and time filters are not needed."
        checks.append(
            DataCheckResult(
                check_id="regime_changes",
                label="Regime changes (HMM / CUSUM / labels)",
                triggered=reg_triggered,
                applicable=True,
                metric_text=f"labels: {env_desc} · CUSUM: {cusum_n} alarm(s) · HMM: {hmm_desc}",
                suggestion=reg_sugg,
                details={
                    "has_labeled_env": has_labeled_env,
                    "env_desc": env_desc,
                    "cusum_alarms": cusum_n,
                    "hmm_distinct": hmm_distinct,
                },
            )
        )

    # 5. Long delays (partial cross-correlation peak > tau_ref)
    if is_static:
        ld_info = {"triggered": False, "peak_lag": 0, "max_r": 0.0, "p_bonf": 1.0, "pair": "", "suggested_tau": 0}
        checks.append(
            DataCheckResult(
                check_id="long_delays",
                label=f"Long delays (peak lag > {tau_ref})",
                triggered=False,
                applicable=False,
                metric_text="Not applicable on static i.i.d. data.",
                suggestion="No lags to set on static data.",
                details=ld_info,
            )
        )
    else:
        ld_info = _check_long_delays(df_obs, tau_ref=tau_ref, max_lag=8)
        ld_trig = bool(ld_info["triggered"])
        checks.append(
            DataCheckResult(
                check_id="long_delays",
                label=f"Long delays (peak lag > {tau_ref})",
                triggered=ld_trig,
                applicable=True,
                metric_text=(
                    f"peak {ld_info['pair']} at lag {ld_info['peak_lag']} "
                    f"(|r| = {ld_info['max_r']:.2f}, p_bonf = {ld_info['p_bonf']:.2e})"
                    if ld_info["pair"]
                    else "insufficient samples/columns"
                ),
                suggestion=(
                    f"Raise tau_max to {ld_info['suggested_tau']} in every stage (or warn) so delayed links are not missed."
                    if ld_trig
                    else f"No strong residual correlation beyond lag {tau_ref}; default tau_max = {tau_ref} is sufficient."
                ),
                details=ld_info,
            )
        )

    # 6. Closed loop suspected (strong two-way Granger links)
    if is_static:
        cl_info = {"triggered": False, "pairs": [], "lag_used": 0}
        checks.append(
            DataCheckResult(
                check_id="closed_loop",
                label="Closed loop suspected (two-way Granger)",
                triggered=False,
                applicable=False,
                metric_text="Not applicable on static i.i.d. data.",
                suggestion="Use PC / GES / FCI on static data.",
                details=cl_info,
            )
        )
    else:
        p_cl = max(3, min(5, int(ld_info.get("suggested_tau", tau_ref))))
        cl_info = _check_two_way_granger(df_obs, p=p_cl)
        cl_trig = bool(cl_info["triggered"])
        checks.append(
            DataCheckResult(
                check_id="closed_loop",
                label="Closed loop suspected (two-way Granger)",
                triggered=cl_trig,
                applicable=True,
                metric_text=(
                    f"{len(cl_info['pairs'])} bidirectional pair(s) at VAR({p_cl}): {', '.join(cl_info['pairs'][:3])}"
                    if cl_trig
                    else f"0 strong bidirectional pairs at VAR({p_cl}) (p < 1e-3)"
                ),
                suggestion=(
                    "Use classic PCMCI as the screen instead of PCMCI+ (our Step 4 finding: PCMCI keeps closed-loop v → T)."
                    if cl_trig
                    else "No strong two-way feedback detected; standard open-loop screens work cleanly."
                ),
                details=cl_info,
            )
        )

    # 7. Short data (< 1000 samples)
    short_d = n_samples < 1000
    tau_for_split = 1 if is_static else int(ld_info["suggested_tau"]) if ld_info["triggered"] else int(tau_ref)
    sp2, sp2_rsn = _split_decision(n_samples, 2, n_vars=n_vars, tau_eff=tau_for_split)
    checks.append(
        DataCheckResult(
            check_id="short_data",
            label="Short data (< 1,000 samples)",
            triggered=short_d,
            applicable=True,
            metric_text=f"N = {n_samples:,} sample(s) (short < 1,000; 2-stage split rule: ≥ max(1,000, 40×d×τ)/stage)",
            suggestion=(
                "Keep to 2 stages and do NOT split — fewer than 1,000 samples leaves too little power if halved."
                if short_d
                else sp2_rsn
            ),
            details={"n_samples": n_samples, "split_2stage": sp2},
        )
    )

    # --- Assemble Ranked Recommendations (purely from triggered checks above) ---
    recs: List[CascadeRecommendation] = []
    tau_ov: Optional[int] = int(ld_info["suggested_tau"]) if (not is_static and ld_info["triggered"]) else None
    delay_warn = (
        [f"Raised tau_max to {tau_ov} in every stage because residual peak correlation appeared at lag {ld_info['peak_lag']} ({ld_info['pair']})."]
        if tau_ov is not None
        else []
    )

    if is_static:
        if is_non_g:
            cfg1 = {
                "name": "PC (screen) → DirectLiNGAM (confirm)",
                "preset_key": None,
                "split_data": sp2,
                "stages": [
                    make_stage("PC", role="screen", alpha=0.20).to_dict(),
                    make_stage("DirectLiNGAM", role="confirm", alpha=0.05).to_dict(),
                ],
            }
            recs.append(
                CascadeRecommendation(
                    rank=1,
                    title="PC (screen) → DirectLiNGAM (confirm)",
                    matched_preset_key=None,
                    cascade_config=cfg1,
                    reason="Static i.i.d. data with non-Gaussian residuals: PC prunes the skeleton and DirectLiNGAM exploits non-Gaussianity to orient arrows.",
                    triggered_checks=["non_gaussian"] + (["short_data"] if short_d else []),
                    split_data=sp2,
                    split_reason=sp2_rsn,
                    warnings=["DirectLiNGAM fits full and intersects candidates (no speed gain)."],
                )
            )
        cfg_ges = {
            "name": "PC (screen) → GES (confirm)",
            "preset_key": None,
            "split_data": sp2,
            "stages": [
                make_stage("PC", role="screen", alpha=0.20).to_dict(),
                make_stage("GES", role="confirm", alpha=0.05).to_dict(),
            ],
        }
        recs.append(
            CascadeRecommendation(
                rank=len(recs) + 1,
                title="PC (screen) → GES (confirm)",
                matched_preset_key=None,
                cascade_config=cfg_ges,
                reason="Static i.i.d. data: loose PC skeleton screen followed by BIC-scored GES confirmation (no non-Gaussianity assumption needed).",
                triggered_checks=(["short_data"] if short_d else []),
                split_data=sp2,
                split_reason=sp2_rsn,
                warnings=["GES fits full and intersects candidates (no speed gain)."],
            )
        )
    else:
        is_nl = bool(nl_info["is_nonlinear"])
        cl_trig = bool(cl_info["triggered"])

        def _add_preset(pk: str, reason: str, trig: List[str], extra_warns: Optional[List[str]] = None) -> None:
            if any(r.matched_preset_key == pk for r in recs):
                return
            cfg, sp_flag, sp_txt = _preset_cfg_with_split(pk, n_samples, n_vars=n_vars, tau_eff=tau_ref, tau_override=tau_ov)
            title = CASCADE_PRESETS[pk]["label"]
            if tau_ov is not None:
                title += f" (τ={tau_ov})"
            ramp_warn = (
                ["Under a ramp or regime shift, a chronological split can place different regimes in different stages (ICP automatically stratifies across regimes; other methods may prefer Split OFF)."]
                if (sp_flag and has_labeled_env)
                else []
            )
            recs.append(
                CascadeRecommendation(
                    rank=len(recs) + 1,
                    title=title,
                    matched_preset_key=pk,
                    cascade_config=cfg,
                    reason=reason,
                    triggered_checks=trig,
                    split_data=sp_flag,
                    split_reason=sp_txt,
                    warnings=list(delay_warn) + ramp_warn + list(extra_warns or []),
                )
            )

        def _add_custom(title: str, stages_list: List[Dict[str, Any]], reason: str, trig: List[str], extra_warns: Optional[List[str]] = None) -> None:
            cfg: Dict[str, Any] = {
                "name": title,
                "preset_key": None,
                "split_data": True,
                "stages": stages_list,
            }
            if tau_ov is not None:
                cfg = apply_uniform_tau_to_config(cfg, tau_ov)
            n_links = sum(1 for s in cfg["stages"] if s.get("filter_type", "links") == "links")
            sp_flag, sp_txt = _split_decision(n_samples, n_links, n_vars=n_vars, tau_eff=int(tau_ov or tau_ref))
            cfg["split_data"] = sp_flag
            full_title = f"{title} (τ={tau_ov})" if tau_ov is not None else title
            cfg["name"] = full_title
            ramp_warn = (
                ["Under a ramp or regime shift, a chronological split can place different regimes in different stages (ICP automatically stratifies across regimes; other methods may prefer Split OFF)."]
                if (sp_flag and has_labeled_env)
                else []
            )
            recs.append(
                CascadeRecommendation(
                    rank=len(recs) + 1,
                    title=full_title,
                    matched_preset_key=None,
                    cascade_config=cfg,
                    reason=reason,
                    triggered_checks=trig,
                    split_data=sp_flag,
                    split_reason=sp_txt,
                    warnings=list(delay_warn) + ramp_warn + list(extra_warns or []),
                )
            )

        # Primary rule branch (strictly from the Part B1 table, no tuning on scores)
        if is_nl:
            if short_d or cl_trig:
                _add_preset(
                    "pcmci_cmiknn",
                    "Strong nonlinear residuals detected"
                    + (" + closed loop suspected (classic PCMCI keeps feedback links)" if cl_trig else "")
                    + (" + short data (2 stages)" if short_d else "")
                    + ": screen with classic PCMCI and confirm with nonlinear CMIknn.",
                    ["nonlinearity"] + (["closed_loop"] if cl_trig else []) + (["short_data"] if short_d else []),
                    extra_warns=["CMIknn is slow (~30–120 s/run)."],
                )
                if not short_d:
                    _add_preset(
                        "granger_pcmciplus_nl",
                        "Faster nonlinear alternative: 3-stage Granger → PCMCI+ → GPDC funnel.",
                        ["nonlinearity"],
                        extra_warns=["Note: linear screens may drop purely multiplicative links with zero linear correlation before GPDC sees them."],
                    )
            else:
                _add_preset(
                    "granger_pcmciplus_nl",
                    "Strong nonlinear residuals detected (partial R² ≥ 0.15): 3-stage screen ending with nonlinear GPDC "
                    "cuts false positives and runs ~3–4× faster than standalone GPDC.",
                    ["nonlinearity"] + (["long_delays"] if tau_ov else []) + (["many_vars"] if many_v else []),
                    extra_warns=["Note: linear screens may drop purely multiplicative links with zero linear correlation before GPDC sees them."],
                )
                _add_preset(
                    "pcmci_cmiknn",
                    "Non-parametric nonlinear alternative: classic PCMCI screen followed by CMIknn.",
                    ["nonlinearity"],
                    extra_warns=["CMIknn is slow (~30–120 s/run)."],
                )
        elif is_non_g:
            first_m = "Granger" if many_v else ("PCMCI" if cl_trig else "Granger")
            first_p = {"maxlags": 5} if first_m == "Granger" else {"tau_max": 3, "pc_alpha": 0.20}
            _add_custom(
                f"{first_m} (screen) → VAR-LiNGAM (confirm)",
                [
                    make_stage(first_m, role="screen", alpha=0.20, params=first_p).to_dict(),
                    make_stage("VAR-LiNGAM", role="confirm", alpha=0.05, params={"lags": 2, "threshold": 0.05}).to_dict(),
                ],
                f"Non-Gaussian residuals detected (Shapiro): screen with {first_m} and let VAR-LiNGAM orient directions using noise shape.",
                ["non_gaussian"] + (["closed_loop"] if cl_trig else []) + (["many_vars"] if many_v else []),
                extra_warns=["VAR-LiNGAM fits full and intersects candidates (no speed gain)."],
            )
            _add_preset(
                "granger_pcmciplus",
                "Fast distribution-free alternative: Granger screen followed by PCMCI+ confirmation.",
                ["non_gaussian"],
            )
        elif many_v:
            _add_preset(
                "granger_pcmciplus",
                f"{n_vars} variables (> 10): start with a cheap loose Granger screen (α = 0.20) to shrink the candidate set before PCMCI+.",
                ["many_vars"] + (["long_delays"] if tau_ov else []),
            )
        elif cl_trig:
            _add_custom(
                "PCMCI (screen) → PCMCI+ (confirm)",
                [
                    make_stage("PCMCI", role="screen", alpha=0.20, params={"tau_max": 3, "pc_alpha": 0.20}).to_dict(),
                    make_stage("PCMCI+", role="confirm", alpha=0.05, params={"tau_max": 3}).to_dict(),
                ],
                "Strong two-way Granger links suggest a closed loop: classic PCMCI screens without dropping lagged feedback arrows (Step 4 finding), then PCMCI+ confirms direct and contemporaneous links.",
                ["closed_loop"] + (["long_delays"] if tau_ov else []),
            )
            _add_preset(
                "granger_pcmciplus",
                "Faster alternative: Granger loose screen followed by PCMCI+ confirmation.",
                ["closed_loop"] + (["long_delays"] if tau_ov else []),
            )
        else:
            _add_preset(
                "granger_pcmciplus",
                "Clean linear open-loop time series: loose Granger screen (α = 0.20) shrinks candidates before PCMCI+ confirms direct and lag-0 arrows.",
                ["long_delays"] if tau_ov else [],
            )

        # Secondary regime-based suggestions when applicable
        if has_labeled_env:
            _add_preset(
                "sindy_icp",
                f"Genuine labeled regimes available ({env_desc}): SINDy screens sparse equations and ICP confirms invariant parents across regimes.",
                ["regime_changes"],
                extra_warns=["Targets where ICP finds no invariant set pass their incoming SINDy candidates through marked 'untested by S2'."],
            )
        if has_labeled_env or (hmm_distinct and cusum_n >= 1):
            _add_preset(
                "hmm_pcmciplus",
                (
                    "Regimes / shifts detected: optionally isolate the abnormal regime with HMM before running PCMCI+."
                    if has_labeled_env
                    else "Unlabelled shifts flagged by HMM/CUSUM: optionally inspect abnormal windows with HMM → PCMCI+."
                ),
                ["regime_changes"],
                extra_warns=[
                    "On normal random-step excitation without real faults, an HMM filter discards most samples and usually lowers F1 — check the plotted windows first."
                ],
            )

    return RecommendationReport(
        n_samples=n_samples,
        n_vars=n_vars,
        is_static=bool(is_static),
        tau_ref=int(tau_ref),
        checks=checks,
        general_rules=list(GENERAL_RULES),
        recommendations=recs,
        runtime_sec=time.perf_counter() - t0,
    )


def lookup_saved_benchmark_score(
    step_id: Optional[str],
    rec: CascadeRecommendation,
    *,
    summary_csv: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    """Look up a saved 20-seed benchmark score AFTER a recommendation was chosen (simulator only).

    Strictly decoupled from recommend_cascades(); returns None if no matching saved row exists.
    """
    if not step_id:
        return None
    path = summary_csv or (RESULTS_DIR / "cascade_summary.csv")
    if not path.exists():
        # Fall back to STOP A v2 summary if the full 16-preset CSV has not been run yet
        alt = RESULTS_DIR / "cascade_stop_a_summary.csv"
        if not alt.exists():
            return None
        path = alt
    try:
        df = pd.read_csv(path)
    except Exception:
        return None
    if df.empty or "step" not in df.columns:
        return None

    sub = df[df["step"].astype(str) == str(step_id)]
    if sub.empty:
        return None

    # Match strictly by candidate_id / preset_key; prefer the exact `recommended` row for rank 1
    exact_key = _custom_candidate_id(rec)
    hit = pd.DataFrame()
    if rec.rank == 1 and exact_key and "kind" in sub.columns and "candidate_id" in sub.columns:
        hr = sub[(sub["kind"].astype(str) == "recommended") & (sub["candidate_id"].astype(str) == exact_key)]
        if not hr.empty:
            hit = hr
    if hit.empty and rec.matched_preset_key and "preset_key" in sub.columns:
        pool = sub[sub["kind"].astype(str).isin(("cascade", "static_cascade"))] if "kind" in sub.columns else sub
        hit = pool[pool["preset_key"].astype(str) == str(rec.matched_preset_key)]
        if hit.empty:
            hit = sub[sub["preset_key"].astype(str) == str(rec.matched_preset_key)]
    if hit.empty and exact_key and "candidate_id" in sub.columns:
        pool = sub[sub["kind"].astype(str).isin(("cascade", "static_cascade", "recommended"))] if "kind" in sub.columns else sub
        hit = pool[pool["candidate_id"].astype(str) == exact_key]
    if hit.empty:
        return None

    r = hit.iloc[0]
    return {
        "source_file": path.name,
        "f1_strict": float(r["f1_strict"]) if "f1_strict" in r and pd.notna(r["f1_strict"]) else (
            float(r["casc_f1s"]) if "casc_f1s" in r and pd.notna(r["casc_f1s"]) else float("nan")
        ),
        "f1_strict_ci_lo": float(r["f1_strict_ci_lo"]) if "f1_strict_ci_lo" in r and pd.notna(r["f1_strict_ci_lo"]) else None,
        "f1_strict_ci_hi": float(r["f1_strict_ci_hi"]) if "f1_strict_ci_hi" in r and pd.notna(r["f1_strict_ci_hi"]) else None,
        "metrics_cell": str(r.get("metrics_cell") or r.get("casc_metrics") or ""),
        "runtime_sec": float(r["runtime_sec"]) if "runtime_sec" in r and pd.notna(r["runtime_sec"]) else (
            float(r["casc_rt_s"]) if "casc_rt_s" in r and pd.notna(r["casc_rt_s"]) else float("nan")
        ),
        "label": str(r.get("cascade") or r.get("label") or rec.title),
    }


def _custom_candidate_id(rec: CascadeRecommendation) -> Optional[str]:
    if rec.matched_preset_key:
        return rec.matched_preset_key
    t = rec.title.lower()
    if "pcmci (screen) → pcmci+" in t:
        return "custom_pcmci_pcmciplus"
    if "var-lingam" in t:
        return "custom_granger_varlingam"
    if "directlingam" in t:
        return "custom_pc_directlingam"
    if "ges" in t:
        return "custom_pc_ges"
    return None
