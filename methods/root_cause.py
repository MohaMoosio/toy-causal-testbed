"""Step 7: Root-cause localization via operating-point-independent shift fingerprints,
Kalman-T augmentation, fair full-observed baseline (incl. y - T), and
parent-conditioned structural-residual graph RCA.

Exact fault-to-root-node mapping:
  - roller_wear       -> v   (observable)
  - downstream_slip   -> w   (observable)
  - sensor_bias       -> y   (observable)
  - disturbance_burst -> h   (HIDDEN; earliest observable children are {v, w})

Theoretical ceilings when h is hidden:
  - Strict exact-root top-1 across all 4 faults: max 75.0% (3/4, since h is unrecorded)
  - Observable-3-faults top-1 (v, w, y):         max 100.0%
  - Earliest-observable-child top-1 (h -> {v,w}): max 100.0%
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from config import DEFAULT_PARAMS, SimSwitches
from methods.state_space import run_kalman_tension
from simulate import SimResult, simulate_fault_dataset
from truth import true_graph


FAULT_TYPES: List[str] = [
    "roller_wear",
    "sensor_bias",
    "downstream_slip",
    "disturbance_burst",
]

# Exact physical root variable (h is hidden when hide_h=True)
FAULT_EXACT_ROOT: Dict[str, str] = {
    "roller_wear": "v",
    "sensor_bias": "y",
    "downstream_slip": "w",
    "disturbance_burst": "h",
}

# Earliest observable variable(s) affected by each fault
FAULT_OBSERVABLE_ROOTS: Dict[str, Set[str]] = {
    "roller_wear": {"v"},
    "sensor_bias": {"y"},
    "downstream_slip": {"w"},
    "disturbance_burst": {"v", "w"},
}


def _extract_op_independent_features(
    df: pd.DataFrame,
    onset: int,
    cols: List[str],
    before_w: int,
    after_s: int,
    after_e: int,
) -> np.ndarray:
    """Extract operating-point-sign-independent shift features per signal.

    For each signal X:
      1. signed shift:        mean(post) - mean(pre)  (captures fixed-sign faults: sensor_bias, h burst)
      2. abs shift:           |mean(post) - mean(pre)| (sign-invariant magnitude)
      3. pre-sign-aligned:    (mean(post) - mean(pre)) * sign(mean(pre))
                              (gain drops always shift toward 0 -> negative regardless of operating-point sign)
      4. energy/RMS jump:     sqrt(mean((post - mean(pre))^2)) - std(pre)
    """
    feats: List[float] = []
    for c in cols:
        arr = df[c].to_numpy(dtype=float)
        pre = arr[max(0, onset - before_w) : onset]
        post = arr[onset + after_s : min(len(arr), onset + after_e)]
        m_pre = float(np.mean(pre))
        m_post = float(np.mean(post))
        s_pre = float(np.std(pre))
        delta = m_post - m_pre
        sign_pre = 1.0 if m_pre >= 0.0 else -1.0
        rms_post = float(np.sqrt(np.mean((post - m_pre) ** 2)))
        feats.extend([delta, abs(delta), delta * sign_pre, rms_post - s_pre])
    return np.asarray(feats, dtype=float)


def _augment_with_kalman(run: Dict[str, Any], switches: SimSwitches) -> pd.DataFrame:
    """Add Kalman T estimate and sensor innovation (y - T_hat) without using true T."""
    sim_stub = SimResult(
        data_full=run["data_full"],
        data_obs=run["data_obs"],
        truth=true_graph(switches),
        switches=switches,
    )
    kf = run_kalman_tension(sim_stub)
    out = run["data_obs"].drop(columns=["T"], errors="ignore").copy()
    out["T_kalman"] = kf["T_hat"]
    out["y_minus_Tk"] = kf["y"] - kf["T_hat"]
    return out


def _augment_full_obs_fair(run: Dict[str, Any]) -> pd.DataFrame:
    """Full observed baseline including true T AND explicit y - T for fair comparison."""
    out = run["data_obs"].copy()
    if "T" in out.columns and "y" in out.columns:
        out["y_minus_T"] = out["y"] - out["T"]
    return out


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return -1.0
    return float(np.dot(a, b) / (na * nb))


def _evaluate_fingerprints(
    dataset: Dict[str, Any],
    switches: SimSwitches,
    feature_mode: str = "no_T",  # "no_T" | "kalman_T" | "full_obs"
) -> Dict[str, Any]:
    """Train fingerprints on first half of medium runs, evaluate held-out runs."""
    bw = int(DEFAULT_PARAMS["fault_before_win"])
    as_ = int(DEFAULT_PARAMS["fault_after_start"])
    ae = int(DEFAULT_PARAMS["fault_after_end"])

    def get_df(run: Dict[str, Any]) -> pd.DataFrame:
        if feature_mode == "kalman_T":
            return _augment_with_kalman(run, switches)
        if feature_mode == "no_T":
            return run["data_obs"].drop(columns=["T"], errors="ignore")
        return _augment_full_obs_fair(run)

    cols = list(get_df(dataset["nofault_runs"][0]).columns)

    nf_runs = dataset["nofault_runs"]
    n_nf_train = len(nf_runs) // 2
    nf_train_vecs = np.array(
        [_extract_op_independent_features(get_df(r), r["onset"], cols, bw, as_, ae) for r in nf_runs[:n_nf_train]]
    )
    nf_test_vecs = np.array(
        [_extract_op_independent_features(get_df(r), r["onset"], cols, bw, as_, ae) for r in nf_runs[n_nf_train:]]
    )

    # Center and scale by no-fault training distribution
    mu_nf = np.mean(nf_train_vecs, axis=0)
    scale = np.std(nf_train_vecs, axis=0, ddof=1)
    scale = np.where(scale < 1e-6, 1.0, scale)

    nf_train_z = (nf_train_vecs - mu_nf) / scale
    nf_test_z = (nf_test_vecs - mu_nf) / scale
    det_thresh = float(np.quantile(np.linalg.norm(nf_train_z, axis=1), 0.95))
    far = float(np.mean(np.linalg.norm(nf_test_z, axis=1) > det_thresh))

    fingerprints: Dict[str, np.ndarray] = {}
    for ft in FAULT_TYPES:
        med_runs = dataset["fault_runs"]["medium"][ft]
        n_tr = len(med_runs) // 2
        vecs = np.array(
            [(_extract_op_independent_features(get_df(r), r["onset"], cols, bw, as_, ae) - mu_nf) / scale for r in med_runs[:n_tr]]
        )
        fingerprints[ft] = np.mean(vecs, axis=0)

    per_size: Dict[str, Dict[str, Any]] = {}
    conf_all = np.zeros((len(FAULT_TYPES), len(FAULT_TYPES)), dtype=int)
    ft_to_i = {ft: i for i, ft in enumerate(FAULT_TYPES)}

    for sz in dataset["sizes"]:
        top1_hits, top3_hits, det_hits = [], [], []
        conf = np.zeros((len(FAULT_TYPES), len(FAULT_TYPES)), dtype=int)

        for ft in FAULT_TYPES:
            runs = dataset["fault_runs"][sz][ft]
            test_runs = runs[len(runs) // 2 :] if sz == "medium" else runs
            for r in test_runs:
                z = (_extract_op_independent_features(get_df(r), r["onset"], cols, bw, as_, ae) - mu_nf) / scale
                det_hits.append(bool(np.linalg.norm(z) > det_thresh))
                sims = sorted(
                    [(cand, _cosine_sim(z, fingerprints[cand])) for cand in FAULT_TYPES],
                    key=lambda kv: -kv[1],
                )
                ranked = [k for k, _ in sims]
                pred = ranked[0]
                conf[ft_to_i[ft], ft_to_i[pred]] += 1
                conf_all[ft_to_i[ft], ft_to_i[pred]] += 1
                top1_hits.append(pred == ft)
                top3_hits.append(ft in ranked[:3])

        per_size[sz] = {
            "detection_rate": float(np.mean(det_hits)),
            "top1_acc": float(np.mean(top1_hits)),
            "top3_acc": float(np.mean(top3_hits)),
            "confusion": conf,
        }

    sb_idx = ft_to_i["sensor_bias"]
    sb_total = int(conf_all[sb_idx].sum())
    sb_acc = float(conf_all[sb_idx, sb_idx] / sb_total) if sb_total > 0 else 0.0

    return {
        "feature_mode": feature_mode,
        "columns": cols,
        "fingerprints": fingerprints,
        "det_threshold": det_thresh,
        "false_alarm_rate": far,
        "per_size": per_size,
        "confusion_all": conf_all,
        "overall_top1": float(np.mean([per_size[s]["top1_acc"] for s in dataset["sizes"]])),
        "overall_top3": float(np.mean([per_size[s]["top3_acc"] for s in dataset["sizes"]])),
        "sensor_bias_recall": sb_acc,
    }


def _build_parent_design(X: np.ndarray, j: int, parents: List[int]) -> Tuple[np.ndarray, np.ndarray]:
    """Build OLS design matrix for structural equation of node j given graph parents PA_G(j).

    Includes intercept, own lag X_j[t-1], and for each parent i in PA_G(j) both X_i[t] and X_i[t-1]
    (capturing both lag-0 mechanisms like T->y, y->u and lag-1 mechanisms like v_ref->v, u->w, v,w->T).
    """
    T = X.shape[0]
    y = X[1:, j]
    cols = [np.ones(T - 1, dtype=float), X[:-1, j]]
    for p in parents:
        cols.append(X[1:, p])   # contemporaneous lag-0 parent
        cols.append(X[:-1, p])  # lag-1 parent
    return np.column_stack(cols), y


def _evaluate_graph_ranking(
    dataset: Dict[str, Any],
    adj: np.ndarray,
    variables: List[str],
    graph_label: str,
) -> Dict[str, Any]:
    """Structural-residual causal root-cause ranking using graph G's parent sets PA_G(j).

    1. Fit each node's normal structural equation X_j[t] ~ X_j[t-1] + PA_G(j) on training no-fault runs.
    2. For a test fault run, compute each node's post-fault standardized residual RMS jump:
       under the true graph, only the variable whose mechanism broke has a residual spike;
       downstream nodes still obey their structural equations so their residuals stay normal.
    """
    as_ = 1
    ae = int(DEFAULT_PARAMS["fault_after_end"])

    nf_runs = dataset["nofault_runs"]
    n_nf_train = len(nf_runs) // 2
    n = len(variables)
    A = (np.asarray(adj, dtype=int) > 0).astype(int)
    np.fill_diagonal(A, 0)

    # Fit structural equations per node on pooled training no-fault runs
    parents_map: List[List[int]] = [[i for i in range(n) if A[i, j] == 1] for j in range(n)]
    betas: List[np.ndarray] = []
    base_stds: np.ndarray = np.ones(n, dtype=float)

    for j in range(n):
        Zs, ys = [], []
        for r in nf_runs[:n_nf_train]:
            X = r["data_obs"][variables].to_numpy(dtype=float)
            Zj, yj = _build_parent_design(X, j, parents_map[j])
            Zs.append(Zj)
            ys.append(yj)
        Z_all = np.vstack(Zs)
        y_all = np.concatenate(ys)
        beta, _, _, _ = np.linalg.lstsq(Z_all, y_all, rcond=None)
        resid = y_all - Z_all @ beta
        betas.append(beta)
        base_stds[j] = max(float(np.std(resid)), 1e-6)

    def node_anomaly_scores(run: Dict[str, Any]) -> np.ndarray:
        X = run["data_obs"][variables].to_numpy(dtype=float)
        onset = int(run["onset"])
        bw = int(DEFAULT_PARAMS["fault_before_win"])
        scores = np.zeros(n, dtype=float)
        pre_lo = max(0, onset - bw - 1)
        pre_hi = max(pre_lo + 1, onset - 1)
        lo = max(0, onset + as_ - 1)
        hi = min(len(X) - 1, onset + ae - 1)
        for j in range(n):
            Zj, yj = _build_parent_design(X, j, parents_map[j])
            res_pre = yj[pre_lo:pre_hi] - Zj[pre_lo:pre_hi] @ betas[j]
            res_post = yj[lo:hi] - Zj[lo:hi] @ betas[j]
            # Subtract pre-fault residual mean to cancel slow hidden-h drift, then measure RMS jump
            shifted = res_post - float(np.mean(res_pre))
            rms = float(np.sqrt(np.mean(shifted ** 2)))
            scores[j] = rms / base_stds[j] - 1.0
        return scores

    # Calibrate detection threshold & false-alarm rate on no-fault runs
    nf_train_max = [float(np.max(node_anomaly_scores(r))) for r in nf_runs[:n_nf_train]]
    nf_test_max = [float(np.max(node_anomaly_scores(r))) for r in nf_runs[n_nf_train:]]
    det_thresh = float(np.quantile(nf_train_max, 0.95))
    far = float(np.mean(np.asarray(nf_test_max) > det_thresh))

    per_size: Dict[str, Dict[str, Any]] = {}
    for sz in dataset["sizes"]:
        strict_t1, strict_t3 = [], []
        obs_child_t1, obs_child_t3, obs_child_ap3 = [], [], []
        obs3_t1, obs3_t3 = [], []

        for ft in FAULT_TYPES:
            exact_root = FAULT_EXACT_ROOT[ft]
            obs_roots = FAULT_OBSERVABLE_ROOTS[ft]
            runs = dataset["fault_runs"][sz][ft]
            test_runs = runs[len(runs) // 2 :] if sz == "medium" else runs
            for r in test_runs:
                sc = node_anomaly_scores(r)
                order = np.argsort(-sc)
                ranked = [variables[k] for k in order]

                # 1. Strict exact root (max possible = 0.75 when h is hidden)
                strict_t1.append(ranked[0] == exact_root)
                strict_t3.append(exact_root in ranked[:3])

                # 2. Earliest observable child mapping (h -> {v, w}; max = 1.00)
                obs_child_t1.append(ranked[0] in obs_roots)
                obs_child_t3.append(any(nd in obs_roots for nd in ranked[:3]))
                hits, ap_sum = 0, 0.0
                for rk, nd in enumerate(ranked[:3], start=1):
                    if nd in obs_roots:
                        hits += 1
                        ap_sum += hits / rk
                obs_child_ap3.append(ap_sum / max(1, min(len(obs_roots), 3)))

                # 3. Observable-3-faults only (roller_wear, downstream_slip, sensor_bias)
                if exact_root in variables:
                    obs3_t1.append(ranked[0] == exact_root)
                    obs3_t3.append(exact_root in ranked[:3])

        per_size[sz] = {
            "top1_acc": float(np.mean(obs_child_t1)),
            "top3_acc": float(np.mean(obs_child_t3)),
            "map3": float(np.mean(obs_child_ap3)),
            "strict_exact_top1": float(np.mean(strict_t1)),
            "strict_exact_top3": float(np.mean(strict_t3)),
            "obs3_top1": float(np.mean(obs3_t1)),
            "obs3_top3": float(np.mean(obs3_t3)),
        }

    return {
        "graph_label": graph_label,
        "false_alarm_rate": far,
        "per_size": per_size,
        "overall_top1": float(np.mean([per_size[s]["top1_acc"] for s in dataset["sizes"]])),
        "overall_top3": float(np.mean([per_size[s]["top3_acc"] for s in dataset["sizes"]])),
        "overall_map3": float(np.mean([per_size[s]["map3"] for s in dataset["sizes"]])),
        "strict_exact_top1": float(np.mean([per_size[s]["strict_exact_top1"] for s in dataset["sizes"]])),
        "obs3_top1": float(np.mean([per_size[s]["obs3_top1"] for s in dataset["sizes"]])),
        "max_strict_ceiling_h_hidden": 0.75,
    }


def run_root_cause_study(
    switches: SimSwitches,
    learned_graphs: Optional[Dict[str, Tuple[np.ndarray, List[str]]]] = None,
    dataset: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run the full Step 7 root-cause comparison."""
    t0 = time.perf_counter()
    ds = simulate_fault_dataset(switches) if dataset is None else dataset

    fp_no_T = _evaluate_fingerprints(ds, switches, feature_mode="no_T")
    fp_kalman = _evaluate_fingerprints(ds, switches, feature_mode="kalman_T")
    fp_full = _evaluate_fingerprints(ds, switches, feature_mode="full_obs")

    cl_sw = SimSwitches(**{**switches.to_dict(), "controller_closed": True, "disturbance_on": True, "hide_h": True})
    tg = true_graph(cl_sw)
    true_obs_adj = tg.submatrix_observed(tg.direct_adj)

    graph_results: Dict[str, Any] = {
        "True graph": _evaluate_graph_ranking(ds, true_obs_adj, tg.observed_vars, "True graph")
    }
    if learned_graphs:
        for mname, (madj, mvars) in learned_graphs.items():
            if all(v in ds["observed_vars"] for v in mvars):
                graph_results[mname] = _evaluate_graph_ranking(ds, madj, mvars, mname)

    return {
        "fault_types": FAULT_TYPES,
        "sizes": ds["sizes"],
        "fingerprint_no_T": fp_no_T,
        "fingerprint_kalman_T": fp_kalman,
        "fingerprint_full_obs": fp_full,
        "graph_ranking": graph_results,
        "dataset": ds,
        "runtime_sec": time.perf_counter() - t0,
    }
