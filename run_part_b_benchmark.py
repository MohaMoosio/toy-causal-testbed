"""Part B 20-seed benchmark across all 16 presets for the Ensemble view.

Runs a fixed, evidence-group-balanced method pool across seeds 42..61 on all 16
presets, saves raw per-seed graphs to results/part_b_raw_graphs.pkl, and evaluates:
  - Best single method in the pool (20-seed mean +/- 95 % CI)
  - Ensemble k=2, Ensemble k=3, Union, Intersection, Pipeline
    * Per-seed independent 20-seed mean +/- 95 % CI (seeds 42..61)
    * Full 20-seed Stage 1 (tau_stab=0.60) + Stage 2 ensemble score
    * Both F1 strict and F1 lenient, plus SHD and Auto-weights comparison

Usage:
    python run_part_b_benchmark.py
"""
from __future__ import annotations

import os
import pickle
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

# Keep BLAS / Numba single-threaded per worker to prevent 15x thread oversubscription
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
    SimSwitches,
    get_preset_switches,
)
from ensemble import (
    MethodStabilityData,
    combine_ensemble,
    compute_auto_weights,
)
from methods.runner import run_method
from scoring import mean_ci95, score_graph
from simulate import simulate
from truth import true_graph

# Fixed method pools (chosen BEFORE seeing scores; never tuned per preset on truth)
IID_POOL: List[str] = ["PC", "FCI", "GES", "DirectLiNGAM"]
TS_POOL: List[str] = [
    "Granger",
    "VAR-LiNGAM",
    "PCMCI+",
    "PCMCI",
    "PCMCI-nonlinear",
    "CCM",
    "ICP",
    "SINDy",
    "DYNOTEARS",
]


def _methods_for_preset(step_id: str) -> List[str]:
    sw = get_preset_switches(step_id)
    if sw.static:
        return list(IID_POOL)
    ms = list(TS_POOL)
    if sw.interventions_on:
        ms.append("Event study (placebo)")
    return ms


def _run_one_preset_seed(args: Tuple[str, int]) -> Dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMBA_NUM_THREADS"] = "1"
    os.environ["NUMBA_CACHE_DIR"] = str(Path(tempfile.gettempdir()) / "nb_c")

    step_id, seed = args
    sw = get_preset_switches(step_id, seed=seed)
    sim_res = simulate(sw)
    methods = _methods_for_preset(step_id)
    interv_cache = None

    per_method: Dict[str, Dict[str, Any]] = {}
    for m_name in methods:
        res = run_method(
            m_name,
            sim_res,
            interv_data=interv_cache if m_name.startswith("Event study") else None,
        )
        if m_name == "Event study (placebo)" and "interv_data" in res.extra:
            interv_cache = res.extra["interv_data"]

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

    # Also evaluate Auto-weights diagnostic on seed 42 (or each seed)
    aw = compute_auto_weights(sim_res, methods, switches=sw, interv_data=interv_cache)
    return {
        "step_id": step_id,
        "seed": seed,
        "obs_vars": list(sim_res.truth.observed_vars),
        "per_method": per_method,
        "auto_weights": aw,
    }


def _build_stabs_from_records(
    records: List[Dict[str, Any]],
    methods: List[str],
    obs_vars: List[str],
) -> Dict[str, MethodStabilityData]:
    n = len(obs_vars)
    stabs: Dict[str, MethodStabilityData] = {}
    for m_name in methods:
        adjs = []
        unds = []
        f1s, f1l, shds, rts = [], [], [], []
        last_status = "not_applicable"
        last_notes = ""
        for rec in records:
            md = rec["per_method"].get(m_name)
            if md is None:
                continue
            last_status = md["status"]
            last_notes = md["notes"]
            if md["status"] == "done" and md["adj"] is not None:
                a = np.asarray(md["adj"], dtype=int)
                u = np.asarray(md["undecided"], dtype=int)
                adjs.append(((a > 0) & (u == 0)).astype(float))
                unds.append((u > 0).astype(float))
                f1s.append(md["f1_strict"])
                f1l.append(md["f1_lenient"])
                shds.append(md["shd"])
                rts.append(md["runtime_sec"])
        n_ok = len(adjs)
        if n_ok == 0:
            stabs[m_name] = MethodStabilityData(
                method=m_name,
                evidence_group=METHOD_EVIDENCE_GROUP.get(m_name),
                variables=obs_vars,
                n_runs=0,
                freq_dir=np.zeros((n, n), dtype=float),
                freq_undec=np.zeros((n, n), dtype=float),
                status=last_status,
                notes=last_notes,
            )
        else:
            stabs[m_name] = MethodStabilityData(
                method=m_name,
                evidence_group=METHOD_EVIDENCE_GROUP.get(m_name),
                variables=obs_vars,
                n_runs=n_ok,
                freq_dir=np.mean(adjs, axis=0),
                freq_undec=np.mean(unds, axis=0),
                mean_f1_strict=float(np.mean(f1s)),
                mean_f1_lenient=float(np.mean(f1l)),
                mean_shd=float(np.mean(shds)),
                mean_runtime_sec=float(np.mean(rts)),
                status="done",
                notes=last_notes,
            )
    return stabs


def evaluate_saved_graphs(raw_by_step: Dict[str, List[Dict[str, Any]]]) -> pd.DataFrame:
    """Compute per-preset 20-seed mean +/- 95 % CI and full 20-seed Stage 1+2 ensemble scores."""
    rows: List[Dict[str, Any]] = []
    variants = [
        ("ens_k2", "at_least_k", 2, False),
        ("ens_k3", "at_least_k", 3, False),
        ("ens_union", "union", 1, False),
        ("ens_intersection", "intersection", 1, False),
        ("ens_pipeline", "pipeline", 2, False),
        ("ens_k2_auto", "at_least_k", 2, True),
    ]

    for step_id in STEP_ORDER:
        recs = sorted(raw_by_step[step_id], key=lambda r: r["seed"])
        truth = true_graph(get_preset_switches(step_id))
        obs_vars = list(truth.observed_vars)
        methods = _methods_for_preset(step_id)

        # Best single method (by 20-seed mean F1 strict)
        best_m = ""
        best_mean_s = -1.0
        best_vals_s: List[float] = []
        best_vals_l: List[float] = []
        for m_name in methods:
            vals_s = [r["per_method"][m_name]["f1_strict"] for r in recs if r["per_method"][m_name]["status"] == "done"]
            vals_l = [r["per_method"][m_name]["f1_lenient"] for r in recs if r["per_method"][m_name]["status"] == "done"]
            if vals_s and float(np.mean(vals_s)) > best_mean_s:
                best_mean_s = float(np.mean(vals_s))
                best_m = m_name
                best_vals_s = vals_s
                best_vals_l = vals_l

        bs_m, bs_lo, bs_hi = mean_ci95(best_vals_s)
        bl_m, bl_lo, bl_hi = mean_ci95(best_vals_l)

        # Trivial baseline: all
        n_obs = len(obs_vars)
        all_adj = np.ones((n_obs, n_obs), dtype=int)
        np.fill_diagonal(all_adj, 0)
        sc_all = score_graph(all_adj, truth)

        row: Dict[str, Any] = {
            "step_id": step_id,
            "best_single_name": best_m,
            "best_single_f1s_mean": bs_m,
            "best_single_f1s_ci": 0.5 * (bs_hi - bs_lo),
            "best_single_f1l_mean": bl_m,
            "best_single_f1l_ci": 0.5 * (bl_hi - bl_lo),
            "baseline_all_f1s": sc_all.f1_strict,
        }

        # Stage 1 full 20-seed stability map
        full_stabs = _build_stabs_from_records(recs, methods, obs_vars)
        aw_ref = recs[0].get("auto_weights", {})

        for tag, rule, k_val, use_aw in variants:
            # 1. Per-seed independent ensemble over 20 seeds (for exact 20-seed mean +/- 95 % CI)
            seed_f1s: List[float] = []
            seed_f1l: List[float] = []
            seed_shd: List[float] = []
            for rec in recs:
                st1 = _build_stabs_from_records([rec], methods, obs_vars)
                er1 = combine_ensemble(
                    st1,
                    truth,
                    tau_stab=0.60,
                    rule=rule,
                    k_groups=k_val,
                    group_aware=True,
                    group_agg="any",
                    auto_weights=use_aw,
                    auto_weight_details=rec.get("auto_weights", {}),
                    n_seeds=1,
                )
                assert er1.score is not None
                seed_f1s.append(er1.score.f1_strict)
                seed_f1l.append(er1.score.f1_lenient)
                seed_shd.append(float(er1.score.shd))

            m_s, lo_s, hi_s = mean_ci95(seed_f1s)
            m_l, lo_l, hi_l = mean_ci95(seed_f1l)
            m_shd, _, _ = mean_ci95(seed_shd)

            # 2. Full 20-seed Stage 1 (tau_stab=0.60) + Stage 2 ensemble score
            er20 = combine_ensemble(
                full_stabs,
                truth,
                tau_stab=0.60,
                rule=rule,
                k_groups=k_val,
                group_aware=True,
                group_agg="any",
                auto_weights=use_aw,
                auto_weight_details=aw_ref,
                n_seeds=len(recs),
            )
            assert er20.score is not None

            row[f"{tag}_f1s_mean"] = m_s
            row[f"{tag}_f1s_ci"] = 0.5 * (hi_s - lo_s)
            row[f"{tag}_f1l_mean"] = m_l
            row[f"{tag}_f1l_ci"] = 0.5 * (hi_l - lo_l)
            row[f"{tag}_shd_mean"] = m_shd
            row[f"{tag}_stab20_f1s"] = er20.score.f1_strict
            row[f"{tag}_stab20_f1l"] = er20.score.f1_lenient
            row[f"{tag}_stab20_shd"] = er20.score.shd
            row[f"{tag}_n_groups"] = er20.n_active_groups

        # Check specific diagnostic edges on 4, 4b-hidden, 4e-nonlin
        idx_map = {v: i for i, v in enumerate(obs_vars)}
        er20_k2 = combine_ensemble(full_stabs, truth, tau_stab=0.60, rule="at_least_k", k_groups=2, n_seeds=len(recs))
        row["k2_stab20_v_to_T"] = int(er20_k2.adj[idx_map["v"], idx_map["T"]]) if ("v" in idx_map and "T" in idx_map) else -1
        row["k2_stab20_h_to_T"] = int(er20_k2.adj[idx_map["h"], idx_map["T"]]) if ("h" in idx_map and "T" in idx_map) else -1
        row["k2_stab20_undec_pairs"] = int(er20_k2.undecided.sum() // 2)
        rows.append(row)

    return pd.DataFrame(rows)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    raw_pkl = RESULTS_DIR / "part_b_raw_graphs.pkl"

    tasks = [(sid, sd) for sid in STEP_ORDER for sd in BENCHMARK_SEEDS]
    print(f"Running Part B 20-seed Ensemble benchmark: {len(STEP_ORDER)} presets x {len(BENCHMARK_SEEDS)} seeds = {len(tasks)} datasets...")
    t0 = time.perf_counter()

    raw_by_step: Dict[str, List[Dict[str, Any]]] = {sid: [] for sid in STEP_ORDER}
    max_workers = min(6, max(1, (os.cpu_count() or 4) - 1))
    done_cnt = 0
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_run_one_preset_seed, t): t for t in tasks}
        for fut in as_completed(futs):
            rec = fut.result()
            raw_by_step[rec["step_id"]].append(rec)
            done_cnt += 1
            if done_cnt % 16 == 0 or done_cnt == len(tasks):
                elapsed = time.perf_counter() - t0
                rate = done_cnt / max(elapsed, 1e-6)
                eta = (len(tasks) - done_cnt) / max(rate, 1e-6)
                print(f"  Completed {done_cnt}/{len(tasks)} datasets ({elapsed:.1f} s elapsed, ~{eta:.0f} s left)", flush=True)

    with open(raw_pkl, "wb") as f:
        pickle.dump(raw_by_step, f, protocol=pickle.HIGHEST_PROTOCOL)

    summary_df = evaluate_saved_graphs(raw_by_step)
    summary_csv = RESULTS_DIR / "part_b_summary.csv"
    summary_df.to_csv(summary_csv, index=False)
    print(f"\nDone in {time.perf_counter() - t0:.1f} s. Saved {summary_csv} and {raw_pkl}.")

    # Print quick readable table
    cols = [
        "step_id",
        "best_single_name",
        "best_single_f1s_mean",
        "ens_k2_f1s_mean",
        "ens_k2_stab20_f1s",
        "ens_k3_f1s_mean",
        "ens_union_f1s_mean",
        "ens_intersection_f1s_mean",
        "ens_pipeline_f1s_mean",
    ]
    print(summary_df[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
