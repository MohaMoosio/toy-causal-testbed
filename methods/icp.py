"""Invariant Causal Prediction (ICP-style, Peters et al. 2016) for lagged time series (Part A3).

Core idea: a true causal parent set produces the SAME linear structural equation
(invariant residual mean, slopes, and variance) across every regime/environment.

Valid environment sources (NEVER fake splits):
  1. Simulator switch `regime_changes=True` (4 known blocks shifting v_ref / s / open-loop u)
  2. Simulator feature `F10_nonstationary=True` (steady state vs start-up ramp)
  3. Step 5 interventions (`interventions_on=True` / `interv_data`): calm runs + post-step
     windows of other intervened variables (excluding interventions on the target itself)
  4. Real CSV logged interventions (`csv_events`) if >= 2 well-populated regimes exist

If no environments exist, returns status="not_applicable" with
"Not run: no regime changes in this data." and does not output a graph.
"""
from __future__ import annotations

import itertools
import time
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Lasso

from config import METHOD_CONFIG
from methods import MethodResult, empty_method_result
from simulate import SimResult, simulate_interventions


def _extract_environments(
    sim_res: SimResult,
    interv_data: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Return environment definition from genuine regimes/interventions, or None."""
    meta = sim_res.meta or {}
    sw = sim_res.switches

    # 1. Explicit environments array from simulator (regime_changes or F10) or CSV
    if "environments" in meta and meta["environments"] is not None:
        env_arr = np.asarray(meta["environments"], dtype=int)
        uniq, counts = np.unique(env_arr, return_counts=True)
        valid = uniq[counts >= 30]
        if len(valid) >= 2:
            return {
                "kind": "single_series",
                "env_labels": env_arr,
                "source": str(meta.get("env_source", "environments")),
                "description": str(meta.get("env_description", f"{len(valid)} environments")),
                "counts": {int(u): int(c) for u, c in zip(uniq, counts)},
            }

    # 2. Step 5 interventions (or supplied interv_data): pool calm + post-step runs per target
    if interv_data is not None or (sw.interventions_on and not sw.static and meta.get("source") != "csv"):
        iv = interv_data if interv_data is not None else simulate_interventions(sw)
        by_target = iv.get("by_target") if isinstance(iv, dict) else None
        if iv and iv.get("placebos") and by_target:
            # Exclude 'u_open' when system is closed loop (opening the loop changes u's equation)
            usable_targets = [
                k for k in by_target.keys()
                if not (sw.controller_closed and k == "u_open")
            ]
            if usable_targets:
                return {
                    "kind": "interventions",
                    "interv_data": iv,
                    "usable_targets": usable_targets,
                    "source": "interventions",
                    "description": (
                        f"Intervention regimes: calm placebo runs ({len(iv['placebos'])}) + "
                        f"stepped targets ({', '.join(usable_targets)})"
                    ),
                    "counts": {
                        "calm_placebo": len(iv["placebos"]),
                        **{f"step_{k}": len(by_target[k]) for k in usable_targets},
                    },
                }

    # 3. CSV logged events -> pre-first-event vs post-event regimes if >= 2 regimes have >= 30 rows
    csv_events = meta.get("csv_events") or []
    if meta.get("source") == "csv" and len(csv_events) >= 1:
        n = len(sim_res.data_obs)
        # Partition timeline by distinct intervened variables / event blocks
        idxs = sorted({int(e["index"]) for e in csv_events if 0 < int(e["index"]) < n})
        if idxs:
            # Cap to at most 4 well-populated contiguous blocks separated by logged events
            step_pick = np.linspace(0, len(idxs) - 1, min(3, len(idxs)), dtype=int)
            cuts = sorted({idxs[i] for i in step_pick})
            env_arr = np.zeros(n, dtype=int)
            for b_i, c_pt in enumerate(cuts, start=1):
                env_arr[c_pt:] = b_i
            uniq, counts = np.unique(env_arr, return_counts=True)
            if int(np.sum(counts >= 30)) >= 2:
                return {
                    "kind": "single_series",
                    "env_labels": env_arr,
                    "source": "csv_events",
                    "description": f"{len(uniq)} regimes segmented by {len(csv_events)} logged CSV events",
                    "counts": {int(u): int(c) for u, c in zip(uniq, counts)},
                }

    return None


def _build_lagged_xy(
    X: np.ndarray,
    env: np.ndarray,
    target_idx: int,
    tau_max: int,
    variables: List[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Tuple[int, int, str]]]:
    """Build lagged predictor matrix (lags 1..tau_max) predicting X[t, target_idx]."""
    T, d = X.shape
    n_eff = T - tau_max
    if n_eff <= 20:
        return np.empty((0, 0)), np.empty(0), np.empty(0, dtype=int), []
    y = X[tau_max:, target_idx]
    env_eff = env[tau_max:]
    cols = []
    feat_meta: List[Tuple[int, int, str]] = []
    for lag in range(1, tau_max + 1):
        for i in range(d):
            cols.append(X[tau_max - lag : T - lag, i])
            feat_meta.append((i, lag, f"{variables[i]}[t-{lag}]"))
    Z = np.column_stack(cols)
    return Z, y, env_eff, feat_meta


def _build_interventional_lagged_xy(
    iv: Dict[str, Any],
    variables: List[str],
    target_idx: int,
    tau_max: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Tuple[int, int, str]]]:
    """Pool lagged rows across calm runs (env=0) and post-step windows of non-target interventions."""
    target_name = variables[target_idx]
    Zs, ys, envs = [], [], []
    feat_meta: List[Tuple[int, int, str]] = []

    # Env 0: calm placebo runs (use subsample of runs to stay fast & balanced)
    placebos = iv.get("placebos", [])[:15]
    for run in placebos:
        df_r = run["data_obs"][variables].to_numpy(dtype=float)
        Z_r, y_r, _, fm = _build_lagged_xy(df_r, np.zeros(len(df_r), dtype=int), target_idx, tau_max, variables)
        if len(y_r) > 0:
            Zs.append(Z_r)
            ys.append(y_r)
            envs.append(np.zeros(len(y_r), dtype=int))
            feat_meta = fm

    env_code = 1
    by_target = iv.get("by_target", {})
    # Map intervention target label -> variable whose structural equation is directly intervened
    direct_var_map = {
        "u_closed_additive": "u",
        "u_open": "u",
        "T_ref": "u",
    }
    for iv_target, runs in by_target.items():
        if iv_target == "u_open":
            continue
        intervened_var = direct_var_map.get(iv_target, iv_target)
        # In Peters et al. ICP, environments must NOT directly intervene on target_name itself
        if intervened_var == target_name:
            continue
        env_Zs, env_ys = [], []
        for run in runs[:15]:
            df_r = run["stepped_obs"][variables].to_numpy(dtype=float)
            t_step = int(run["step_t"])
            # Keep post-step segment where the regime is shifted
            seg = df_r[max(0, t_step - tau_max) :]
            Z_r, y_r, _, fm = _build_lagged_xy(seg, np.full(len(seg), env_code, dtype=int), target_idx, tau_max, variables)
            if len(y_r) > 0:
                env_Zs.append(Z_r)
                env_ys.append(y_r)
                feat_meta = fm
        if env_Zs:
            Zs.append(np.vstack(env_Zs))
            ys.append(np.concatenate(env_ys))
            envs.append(np.full(sum(len(a) for a in env_ys), env_code, dtype=int))
            env_code += 1

    if not Zs:
        return np.empty((0, 0)), np.empty(0), np.empty(0, dtype=int), []
    return np.vstack(Zs), np.concatenate(ys), np.concatenate(envs), feat_meta


def _preselect_candidates_lasso(
    Z: np.ndarray,
    y: np.ndarray,
    feat_meta: List[Tuple[int, int, str]],
    target_idx: int,
    max_candidates: int = 6,
) -> List[int]:
    """Pre-select at most `max_candidates` lagged predictors via Lasso (always keeping self lag-1)."""
    n_feat = Z.shape[1]
    if n_feat <= max_candidates:
        return list(range(n_feat))

    sd_z = np.std(Z, axis=0)
    sd_z_safe = np.where(sd_z > 1e-8, sd_z, 1.0)
    Z_std = (Z - np.mean(Z, axis=0)) / sd_z_safe
    sd_y = float(np.std(y))
    y_std = (y - np.mean(y)) / (sd_y if sd_y > 1e-8 else 1.0)

    # Fit a lightly regularised Lasso (small alpha so persistent self-lags don't squash
    # true cross-variable causes) and rank lagged candidates by |coef|.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = Lasso(alpha=0.002, max_iter=5000)
        model.fit(Z_std, y_std)
        best_coef = np.abs(model.coef_)

    ranked = list(np.argsort(-best_coef))
    chosen: List[int] = []
    # Always include target's own lag-1 autoregression if present so residual innovations are clean
    self_lag1 = [idx for idx, (vi, lag, _) in enumerate(feat_meta) if vi == target_idx and lag == 1]
    for s_idx in self_lag1:
        chosen.append(s_idx)
    for idx in ranked:
        if idx not in chosen:
            chosen.append(int(idx))
        if len(chosen) >= max_candidates:
            break
    return sorted(chosen[:max_candidates])


def _test_subset_invariance(
    Z_sub: np.ndarray,
    y: np.ndarray,
    env: np.ndarray,
    alpha: float = 0.05,
) -> Tuple[bool, float, float]:
    """Test residual invariance across environments via Chow F-test + Levene variance test."""
    n = len(y)
    k = Z_sub.shape[1] + 1  # predictors + intercept
    X_design = np.column_stack([np.ones(n, dtype=float), Z_sub]) if Z_sub.shape[1] > 0 else np.ones((n, 1), dtype=float)

    # Pooled OLS
    beta_p, _, _, _ = np.linalg.lstsq(X_design, y, rcond=None)
    resid_p = y - X_design @ beta_p
    rss_p = float(np.sum(resid_p ** 2))

    uniq_envs = np.unique(env)
    env_masks = [env == e for e in uniq_envs if int(np.sum(env == e)) > k + 2]
    m_env = len(env_masks)
    if m_env < 2:
        return False, 0.0, 0.0

    # Unconstrained per-environment OLS -> Chow-type F-test for equal regression equation
    rss_u = 0.0
    env_resids: List[np.ndarray] = []
    n_used = 0
    for mask in env_masks:
        Xe = X_design[mask]
        ye = y[mask]
        beta_e, _, _, _ = np.linalg.lstsq(Xe, ye, rcond=None)
        re = ye - Xe @ beta_e
        rss_u += float(np.sum(re ** 2))
        env_resids.append(resid_p[mask])
        n_used += len(ye)

    df1 = (m_env - 1) * k
    df2 = n_used - m_env * k
    if df2 <= 2 or rss_u <= 1e-15:
        p_chow = 1.0 if rss_p <= 1e-12 else 0.0
    else:
        num = max(0.0, (rss_p - rss_u) / df1)
        den = rss_u / df2
        f_stat = num / den
        p_chow = float(stats.f.sf(f_stat, df1, df2))

    # Equal residual variance across environments (Levene test)
    try:
        _, p_lev = stats.levene(*env_resids)
        p_lev = float(p_lev) if np.isfinite(p_lev) else 1.0
    except Exception:
        p_lev = 1.0

    accepted = bool((p_chow >= alpha) and (p_lev >= alpha))
    return accepted, p_chow, p_lev


def run_icp(
    sim_res: SimResult,
    *,
    interv_data: Optional[Dict[str, Any]] = None,
    cfg_override: Optional[Dict[str, Any]] = None,
) -> MethodResult:
    """Run lagged linear ICP across genuine regimes/environments."""
    cfg = {**METHOD_CONFIG["ICP"], **(cfg_override or {})}
    df_obs = sim_res.data_obs
    variables = list(df_obs.columns)
    n_vars = len(variables)
    t0 = time.perf_counter()

    env_info = _extract_environments(sim_res, interv_data=interv_data)
    if env_info is None:
        return empty_method_result(
            "ICP",
            variables,
            status="not_applicable",
            notes="Not run: no regime changes in this data.",
            runtime_sec=time.perf_counter() - t0,
        )

    tau_max = max(1, int(cfg.get("tau_max", 3)))
    max_cand = max(2, int(cfg.get("max_candidates", 6)))
    max_sub = max(1, int(cfg.get("max_subset_size", 3)))
    alpha = float(cfg.get("alpha", 0.05))

    adj = np.zeros((n_vars, n_vars), dtype=int)
    undec = np.zeros((n_vars, n_vars), dtype=int)
    weights = np.zeros((n_vars, n_vars), dtype=float)
    lag_info: Dict[Tuple[str, str], List[int]] = {}
    per_target: Dict[str, Dict[str, Any]] = {}
    no_invariant_targets: List[str] = []

    X_full = df_obs.to_numpy(dtype=float)

    for j, target_name in enumerate(variables):
        if env_info["kind"] == "single_series":
            Z, y, env_eff, feat_meta = _build_lagged_xy(
                X_full, env_info["env_labels"], j, tau_max, variables
            )
        else:
            Z, y, env_eff, feat_meta = _build_interventional_lagged_xy(
                env_info["interv_data"], variables, j, tau_max
            )

        if len(y) < 40 or len(np.unique(env_eff)) < 2:
            no_invariant_targets.append(target_name)
            per_target[target_name] = {
                "status": "no_invariant_set",
                "n_accepted_sets": 0,
                "parents": None,
                "candidates": [],
                "reason": "insufficient valid environments for this target",
            }
            continue

        cand_links = cfg.get("candidate_links")
        if cand_links is not None:
            cand_set = {(str(s), str(d), int(l)) for s, d, l in cand_links}
            allowed_f = [
                f_i for f_i, (vi, lag, _) in enumerate(feat_meta)
                if vi == j or (variables[vi], target_name, lag) in cand_set
            ]
            has_cross = any(feat_meta[f_i][0] != j for f_i in allowed_f)
            if not has_cross:
                per_target[target_name] = {
                    "status": "accepted",
                    "n_accepted_sets": 0,
                    "parents": [],
                    "candidates": [],
                    "reason": "no candidate links from previous cascade stage",
                }
                continue
            Z = Z[:, allowed_f]
            feat_meta = [feat_meta[f_i] for f_i in allowed_f]

        cand_idxs = _preselect_candidates_lasso(Z, y, feat_meta, j, max_candidates=max_cand)
        cand_names = [feat_meta[idx][2] for idx in cand_idxs]

        accepted_var_sets: List[set[int]] = []
        accepted_lag_sets: List[set[Tuple[int, int]]] = []
        max_k = min(max_sub, len(cand_idxs))

        for r in range(0, max_k + 1):
            for comb in itertools.combinations(cand_idxs, r):
                Z_sub = Z[:, list(comb)] if r > 0 else np.empty((len(y), 0), dtype=float)
                ok, _, _ = _test_subset_invariance(Z_sub, y, env_eff, alpha=alpha)
                if ok:
                    vset = {feat_meta[idx][0] for idx in comb if feat_meta[idx][0] != j}
                    lset = {(feat_meta[idx][0], feat_meta[idx][1]) for idx in comb if feat_meta[idx][0] != j}
                    accepted_var_sets.append(vset)
                    accepted_lag_sets.append(lset)

        if not accepted_var_sets:
            # Explicit distinction: NO invariant set found (do NOT conflate with empty parent set!)
            no_invariant_targets.append(target_name)
            per_target[target_name] = {
                "status": "no_invariant_set",
                "n_accepted_sets": 0,
                "parents": None,
                "candidates": cand_names,
            }
        else:
            # Intersection of accepted parent variable sets
            inter_vars = set.intersection(*accepted_var_sets)
            # Collect lags appearing for each surviving parent
            for vi in sorted(inter_vars):
                adj[vi, j] = 1
                weights[vi, j] = 1.0
                lags_for_vi = sorted({lag for ls in accepted_lag_sets for (v_k, lag) in ls if v_k == vi})
                if lags_for_vi:
                    lag_info[(variables[vi], target_name)] = lags_for_vi
            per_target[target_name] = {
                "status": "accepted",
                "n_accepted_sets": len(accepted_var_sets),
                "parents": [variables[vi] for vi in sorted(inter_vars)],
                "candidates": cand_names,
            }

    np.fill_diagonal(adj, 0)
    dt = time.perf_counter() - t0
    no_inv_txt = (
        f" No invariant set found for: {', '.join(no_invariant_targets)}."
        if no_invariant_targets
        else " All targets had >=1 invariant set."
    )
    return MethodResult(
        name="ICP",
        variables=variables,
        adj=adj,
        undecided=undec,
        runtime_sec=dt,
        status="done",
        lag_info=lag_info,
        weights=weights,
        notes=(
            f"ICP (tau_max={tau_max}, alpha={alpha}, environments: {env_info['description']})."
            f"{no_inv_txt}"
        ),
        extra={
            "environments_used": {
                "source": env_info["source"],
                "description": env_info["description"],
                "counts": env_info["counts"],
            },
            "per_target": per_target,
            "no_invariant_targets": no_invariant_targets,
        },
    )
