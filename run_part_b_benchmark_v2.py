"""Part B v2 benchmark: fair Stage-1 single-method baseline, 500x seed-bootstrap 95 % CIs,
majority-of-groups default (k = ceil(G/2)), and lag-controlled tau_max = 5 reruns on 4d & 8.

Outputs:
  results/part_b_raw_graphs_tau5.pkl   (4d & 8 with all methods at tau_max = 5, fixed VAR(5))
  results/part_b_summary_v2.csv        (all 16 presets + 4d_tau5 + 8_tau5, full metrics & 95 % CIs)

Usage:
    python run_part_b_benchmark_v2.py
"""
from __future__ import annotations

import math
import os
import pickle
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(tempfile.gettempdir()) / "nb_c"))

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from config import (
    BENCHMARK_SEEDS,
    METHOD_EVIDENCE_GROUP,
    RESULTS_DIR,
    STEP_ORDER,
    get_preset_switches,
)
from ensemble import MethodStabilityData, combine_ensemble
from methods.runner import run_method
from run_part_b_benchmark import IID_POOL, TS_POOL, _methods_for_preset
from scoring import ScoreSummary, score_graph
from simulate import simulate
from truth import TrueGraphResult, true_graph

N_BOOTSTRAP: int = 500
TAU_STAB: float = 0.60

# Uniform lag=5 overrides for lag-controlled 4d & 8 reruns (Granger fixed lag 5, no BIC)
TAU5_OVERRIDES: Dict[str, Dict[str, Any]] = {
    "Granger": {"maxlags": 5, "ic": None, "fixed_lag": 5},
    "VAR-LiNGAM": {"lags": 5},
    "PCMCI+": {"tau_max": 5},
    "PCMCI": {"tau_max": 5},
    "PCMCI-nonlinear": {"tau_max": 5, "allow_higher_tau": True},
    "ICP": {"tau_max": 5},
    "SINDy": {"tau_max": 5},
    "DYNOTEARS": {"tau_max": 5},
    # CCM uses delay embedding E in 1..6 (already covers lag 5; has no tau_max parameter)
}


def _run_one_tau5(args: Tuple[str, int]) -> Dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMBA_NUM_THREADS"] = "1"
    os.environ["NUMBA_CACHE_DIR"] = str(Path(tempfile.gettempdir()) / "nb_c")

    step_id, seed = args
    sw = get_preset_switches(step_id, seed=seed)
    sim_res = simulate(sw)
    methods = _methods_for_preset(step_id)

    per_method: Dict[str, Dict[str, Any]] = {}
    for m_name in methods:
        ov = TAU5_OVERRIDES.get(m_name)
        res = run_method(m_name, sim_res, cfg_override=ov)
        if res.status == "done":
            sc = score_graph(res.adj, sim_res.truth, res.undecided)
            per_method[m_name] = {
                "status": "done",
                "adj": res.adj.astype(np.int8),
                "undecided": res.undecided.astype(np.int8),
                "f1_strict": float(sc.f1_strict),
                "f1_lenient": float(sc.f1_lenient),
                "shd": int(sc.shd),
                "runtime_sec": float(res.runtime_sec),
                "notes": res.notes,
            }
        else:
            per_method[m_name] = {
                "status": res.status,
                "adj": None,
                "undecided": None,
                "f1_strict": float("nan"),
                "f1_lenient": float("nan"),
                "shd": float("nan"),
                "runtime_sec": float(res.runtime_sec),
                "notes": res.notes,
            }

    return {
        "step_id": step_id,
        "seed": seed,
        "obs_vars": list(sim_res.truth.observed_vars),
        "per_method": per_method,
    }


def _prestack_method_arrays(
    recs: List[Dict[str, Any]],
    methods: List[str],
    obs_vars: List[str],
) -> Dict[str, Dict[str, Any]]:
    """Pre-stack per-seed binary (dir, undec, pair) arrays of shape (S, n, n) for fast bootstrap."""
    n = len(obs_vars)
    S = len(recs)
    stacked: Dict[str, Dict[str, Any]] = {}
    for m_name in methods:
        dir_arr = np.zeros((S, n, n), dtype=np.float32)
        und_arr = np.zeros((S, n, n), dtype=np.float32)
        pair_arr = np.zeros((S, n, n), dtype=np.float32)
        valid_mask = np.zeros(S, dtype=bool)
        last_status = "not_applicable"
        last_notes = ""

        for si, rec in enumerate(recs):
            md = rec["per_method"].get(m_name)
            if md is None:
                continue
            last_status = md["status"]
            last_notes = md.get("notes", "")
            if md["status"] == "done" and md["adj"] is not None:
                a = np.asarray(md["adj"], dtype=int)
                u = np.asarray(md["undecided"], dtype=int)
                d = ((a > 0) & (u == 0)).astype(np.float32)
                um = (u > 0).astype(np.float32)
                pm = ((d > 0) | (d.T > 0) | (um > 0) | (um.T > 0)).astype(np.float32)
                np.fill_diagonal(d, 0.0)
                np.fill_diagonal(um, 0.0)
                np.fill_diagonal(pm, 0.0)
                dir_arr[si] = d
                und_arr[si] = um
                pair_arr[si] = pm
                valid_mask[si] = True

        stacked[m_name] = {
            "dir": dir_arr,
            "undec": und_arr,
            "pair": pair_arr,
            "valid": valid_mask,
            "n_valid": int(valid_mask.sum()),
            "status": "done" if valid_mask.any() else last_status,
            "notes": last_notes,
        }
    return stacked


def _stabs_from_indices(
    stacked: Dict[str, Dict[str, Any]],
    methods: List[str],
    obs_vars: List[str],
    idx: np.ndarray,
) -> Dict[str, MethodStabilityData]:
    n = len(obs_vars)
    out: Dict[str, MethodStabilityData] = {}
    for m_name in methods:
        info = stacked[m_name]
        v_mask = info["valid"][idx]
        n_ok = int(v_mask.sum())
        if n_ok == 0:
            out[m_name] = MethodStabilityData(
                method=m_name,
                evidence_group=METHOD_EVIDENCE_GROUP.get(m_name),
                variables=obs_vars,
                n_runs=0,
                freq_dir=np.zeros((n, n), dtype=float),
                freq_undec=np.zeros((n, n), dtype=float),
                freq_pair=np.zeros((n, n), dtype=float),
                status=info["status"],
                notes=info["notes"],
            )
        else:
            sel = idx[v_mask]
            out[m_name] = MethodStabilityData(
                method=m_name,
                evidence_group=METHOD_EVIDENCE_GROUP.get(m_name),
                variables=obs_vars,
                n_runs=n_ok,
                freq_dir=info["dir"][sel].mean(axis=0, dtype=float),
                freq_undec=info["undec"][sel].mean(axis=0, dtype=float),
                freq_pair=info["pair"][sel].mean(axis=0, dtype=float),
                status="done",
                notes=info["notes"],
            )
    return out


def _score_single_stage1(md: MethodStabilityData, truth: TrueGraphResult, tau_stab: float = TAU_STAB) -> ScoreSummary:
    """Score one single method after Stage 1 stability filtering at tau_stab."""
    adj = (md.freq_dir >= tau_stab - 1e-12).astype(int)
    fp = md.freq_pair if md.freq_pair is not None else np.minimum(1.0, md.freq_dir + md.freq_dir.T + np.maximum(md.freq_undec, md.freq_undec.T))
    und = (
        (adj == 0)
        & (
            (md.freq_undec >= tau_stab - 1e-12)
            | ((adj == 0) & (adj.T == 0) & (fp >= tau_stab - 1e-12))
        )
    ).astype(int)
    np.fill_diagonal(adj, 0)
    np.fill_diagonal(und, 0)
    return score_graph(adj, truth, und)


def _fmt_cell(sc: ScoreSummary) -> str:
    """Format metrics as 'F1s / F1l / found/n_true / W=wrong', e.g. '0.71 / 1.00 / 6/6 / W=0'."""
    return f"{sc.f1_strict:.2f} / {sc.f1_lenient:.2f} / {sc.found}/{sc.n_true_direct} / W={sc.wrong}"


def evaluate_preset_v2(
    row_label: str,
    step_id: str,
    recs: List[Dict[str, Any]],
    methods: List[str],
    lag_mode: str,
    n_boot: int = N_BOOTSTRAP,
    boot_seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate fair Stage-1 single-method baseline + 6 Stage-1+2 ensemble rules with 500x seed bootstrap CI."""
    recs_sorted = sorted(recs, key=lambda r: r["seed"])
    truth = true_graph(get_preset_switches(step_id))
    obs_vars = list(truth.observed_vars)
    S = len(recs_sorted)
    stacked = _prestack_method_arrays(recs_sorted, methods, obs_vars)
    full_idx = np.arange(S, dtype=int)
    full_stabs = _stabs_from_indices(stacked, methods, obs_vars, full_idx)

    # 1. Fair baseline: best single method WITH Stage 1 stability (tau_stab = 0.60)
    best_m = ""
    best_sc: Optional[ScoreSummary] = None
    for m_name in methods:
        if full_stabs[m_name].n_runs == 0:
            continue
        sc_m = _score_single_stage1(full_stabs[m_name], truth, TAU_STAB)
        if best_sc is None or (sc_m.f1_strict, sc_m.f1_lenient, -sc_m.shd) > (best_sc.f1_strict, best_sc.f1_lenient, -best_sc.shd):
            best_sc = sc_m
            best_m = m_name
    assert best_sc is not None

    # 2. All 6 Stage 1+2 ensemble rules on full 20 seeds
    rules = [
        ("majority", "majority_groups", 2),
        ("k2", "at_least_k", 2),
        ("k3", "at_least_k", 3),
        ("union", "union", 1),
        ("intersection", "intersection", 1),
        ("pipeline", "pipeline", 2),
    ]
    point_res: Dict[str, Any] = {}
    for tag, rule, kv in rules:
        point_res[tag] = combine_ensemble(
            full_stabs,
            truth,
            tau_stab=TAU_STAB,
            rule=rule,
            k_groups=kv,
            group_aware=True,
            group_agg="any",
            n_seeds=S,
        )

    # 3. 500x bootstrap over the 20 seeds (recomputing Stage 1 stability + Stage 2 vote each time)
    rng = np.random.default_rng(boot_seed)
    boot_indices = rng.integers(0, S, size=(n_boot, S))

    boot_best_f1s = np.empty(n_boot, dtype=float)
    boot_best_f1l = np.empty(n_boot, dtype=float)
    boot_f1s: Dict[str, np.ndarray] = {tag: np.empty(n_boot, dtype=float) for tag, _, _ in rules}
    boot_f1l: Dict[str, np.ndarray] = {tag: np.empty(n_boot, dtype=float) for tag, _, _ in rules}

    for b in range(n_boot):
        b_idx = boot_indices[b]
        b_stabs = _stabs_from_indices(stacked, methods, obs_vars, b_idx)
        # Fair single-method bootstrap (same selected best_m with Stage 1 stability on resampled seeds)
        sc_b_single = _score_single_stage1(b_stabs[best_m], truth, TAU_STAB)
        boot_best_f1s[b] = sc_b_single.f1_strict
        boot_best_f1l[b] = sc_b_single.f1_lenient

        for tag, rule, kv in rules:
            er_b = combine_ensemble(
                b_stabs,
                truth,
                tau_stab=TAU_STAB,
                rule=rule,
                k_groups=kv,
                group_aware=True,
                group_agg="any",
                n_seeds=S,
            )
            assert er_b.score is not None
            boot_f1s[tag][b] = er_b.score.f1_strict
            boot_f1l[tag][b] = er_b.score.f1_lenient

    def _ci95(arr: np.ndarray) -> Tuple[float, float, float]:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return float(np.mean(arr)), float(lo), float(hi)

    bm_s, blo_s, bhi_s = _ci95(boot_best_f1s)
    G_act = point_res["majority"].n_active_groups
    k_maj = point_res["majority"].k_groups

    row: Dict[str, Any] = {
        "preset": row_label,
        "step_id": step_id,
        "lag_mode": lag_mode,
        "n_groups": G_act,
        "k_majority": k_maj,
        "n_true_obs": best_sc.n_true_direct,
        "best_single_stab_name": best_m,
        "best_single_stab_f1s": best_sc.f1_strict,
        "best_single_stab_f1s_ci_lo": blo_s,
        "best_single_stab_f1s_ci_hi": bhi_s,
        "best_single_stab_f1l": best_sc.f1_lenient,
        "best_single_stab_found": best_sc.found,
        "best_single_stab_wrong": best_sc.wrong,
        "best_single_stab_cell": _fmt_cell(best_sc),
    }

    for tag, _, _ in rules:
        er = point_res[tag]
        sc = er.score
        assert sc is not None
        m_s, lo_s, hi_s = _ci95(boot_f1s[tag])
        m_l, lo_l, hi_l = _ci95(boot_f1l[tag])
        row[f"{tag}_f1s"] = sc.f1_strict
        row[f"{tag}_f1s_boot_mean"] = m_s
        row[f"{tag}_f1s_ci_lo"] = lo_s
        row[f"{tag}_f1s_ci_hi"] = hi_s
        row[f"{tag}_f1l"] = sc.f1_lenient
        row[f"{tag}_f1l_ci_lo"] = lo_l
        row[f"{tag}_f1l_ci_hi"] = hi_l
        row[f"{tag}_found"] = sc.found
        row[f"{tag}_wrong"] = sc.wrong
        row[f"{tag}_chain"] = sc.chain
        row[f"{tag}_missed"] = sc.missed
        row[f"{tag}_undecided"] = sc.undecided
        row[f"{tag}_shd"] = sc.shd
        row[f"{tag}_cell"] = _fmt_cell(sc)

    # Compare majority (default) and best ensemble rule vs fair Stage-1 single-method baseline
    maj_f1 = row["majority_f1s"]
    best_ens_tag = max([t for t, _, _ in rules], key=lambda t: (row[f"{t}_f1s"], row[f"{t}_f1l"], -row[f"{t}_wrong"]))
    best_ens_f1 = row[f"{best_ens_tag}_f1s"]
    fair_f1 = best_sc.f1_strict
    diff_maj = maj_f1 - fair_f1
    diff_best = best_ens_f1 - fair_f1

    if diff_maj > 1e-9:
        verdict = f"Majority beats fair baseline ({maj_f1:.2f} vs {fair_f1:.2f}, Δ={diff_maj:+.2f})"
    elif abs(diff_maj) <= 1e-9:
        if diff_best > 1e-9:
            verdict = f"Majority ties fair baseline ({maj_f1:.2f}); {best_ens_tag} beats it ({best_ens_f1:.2f} vs {fair_f1:.2f})"
        else:
            verdict = f"Majority ties fair baseline ({maj_f1:.2f} vs {fair_f1:.2f})"
    else:
        if diff_best > 1e-9:
            verdict = f"Majority trails fair baseline ({maj_f1:.2f} vs {fair_f1:.2f}), but {best_ens_tag} beats it ({best_ens_f1:.2f})"
        elif abs(diff_best) <= 1e-9:
            verdict = f"Majority trails ({maj_f1:.2f} vs {fair_f1:.2f}); {best_ens_tag} ties fair baseline ({best_ens_f1:.2f})"
        else:
            verdict = f"Does not beat fair baseline (majority {maj_f1:.2f}, best {best_ens_tag} {best_ens_f1:.2f} vs {best_m} {fair_f1:.2f})"

    row["majority_beats_fair"] = bool(diff_maj > 1e-9)
    row["any_ens_beats_fair"] = bool(diff_best > 1e-9)
    row["best_ens_rule"] = best_ens_tag
    row["verdict"] = verdict
    return row


def main() -> None:
    raw_pkl = RESULTS_DIR / "part_b_raw_graphs.pkl"
    if not raw_pkl.is_file():
        raise FileNotFoundError(f"Missing {raw_pkl}; run run_part_b_benchmark.py first.")

    with open(raw_pkl, "rb") as f:
        raw_default: Dict[str, List[Dict[str, Any]]] = pickle.load(f)

    # Rerun 4d and 8 with all methods at tau_max = 5 (fixed VAR(5) for Granger, no BIC)
    tau5_pkl = RESULTS_DIR / "part_b_raw_graphs_tau5.pkl"
    if tau5_pkl.is_file():
        print(f"Loading cached tau_max=5 graphs from {tau5_pkl}...", flush=True)
        with open(tau5_pkl, "rb") as f:
            raw_tau5 = pickle.load(f)
    else:
        tasks = [(sid, sd) for sid in ("4d", "8") for sd in BENCHMARK_SEEDS]
        print(f"Running lag-controlled tau_max=5 benchmark on 4d and 8 ({len(tasks)} datasets)...", flush=True)
        t0 = time.perf_counter()
        raw_tau5 = {"4d": [], "8": []}
        max_workers = min(6, max(1, (os.cpu_count() or 4) - 1))
        done = 0
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            futs = {pool.submit(_run_one_tau5, t): t for t in tasks}
            for fut in as_completed(futs):
                rec = fut.result()
                raw_tau5[rec["step_id"]].append(rec)
                done += 1
                if done % 8 == 0 or done == len(tasks):
                    print(f"  tau_max=5 completed {done}/{len(tasks)} ({time.perf_counter() - t0:.1f} s)", flush=True)
        with open(tau5_pkl, "wb") as f:
            pickle.dump(raw_tau5, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"Saved {tau5_pkl} in {time.perf_counter() - t0:.1f} s.", flush=True)

    # Evaluate all 16 default-lag presets + 4d (tau_max=5) + 8 (tau_max=5)
    print(f"Evaluating all 18 rows with {N_BOOTSTRAP}x seed bootstrap...", flush=True)
    t1 = time.perf_counter()
    rows: List[Dict[str, Any]] = []
    for step_id in STEP_ORDER:
        ms = _methods_for_preset(step_id)
        rows.append(
            evaluate_preset_v2(
                row_label=step_id,
                step_id=step_id,
                recs=raw_default[step_id],
                methods=ms,
                lag_mode="default",
            )
        )
        if step_id in ("4d", "8"):
            rows.append(
                evaluate_preset_v2(
                    row_label=f"{step_id} (tau_max=5)",
                    step_id=step_id,
                    recs=raw_tau5[step_id],
                    methods=ms,
                    lag_mode="tau_max=5 (fixed VAR5)",
                )
            )

    df = pd.DataFrame(rows)
    out_csv = RESULTS_DIR / "part_b_summary_v2.csv"
    df.to_csv(out_csv, index=False)
    print(f"Saved {out_csv} ({len(df)} rows) in {time.perf_counter() - t1:.1f} s.\n", flush=True)

    for r in df.itertuples():
        print(
            f"{r.preset:16s} | G={r.n_groups} k_maj={r.k_majority} | "
            f"Fair({r.best_single_stab_name}): {r.best_single_stab_cell} [{r.best_single_stab_f1s_ci_lo:.2f},{r.best_single_stab_f1s_ci_hi:.2f}] | "
            f"Maj: {r.majority_cell} [{r.majority_f1s_ci_lo:.2f},{r.majority_f1s_ci_hi:.2f}] | "
            f"k2: {r.k2_cell} | k3: {r.k3_cell} | Pipe: {r.pipeline_cell} | {r.verdict}"
        )


if __name__ == "__main__":
    main()
