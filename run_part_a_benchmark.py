"""20-seed benchmark of the 6 Part A discovery methods across all 16 presets (STOP A).

Saves:
  results/part_a_raw.csv
  results/part_a_summary.csv

Usage:
  python run_part_a_benchmark.py
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

# Keep BLAS single-threaded per worker and Numba cache in a short path
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(tempfile.gettempdir()) / "nb_c"))

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from config import BENCHMARK_SEEDS, RESULTS_DIR, STEP_ORDER, get_preset_switches
from methods.runner import run_method
from scoring import mean_ci95, score_graph
from simulate import simulate, simulate_interventions

PART_A_METHODS: List[str] = [
    "PCMCI",
    "CCM",
    "ICP",
    "SINDy",
    "PCMCI-nonlinear",
    "DYNOTEARS",
]


def _run_one_seed(args: Tuple[str, int, List[str], Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Worker: simulate one (preset, seed) and run the requested Part A methods."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMBA_CACHE_DIR"] = str(Path(tempfile.gettempdir()) / "nb_c")

    step_id, seed, methods, extra_sw = args
    sw = get_preset_switches(step_id, seed=seed, **extra_sw)
    sim = simulate(sw)
    iv_data = simulate_interventions(sw) if (sw.interventions_on and not sw.static) else None

    rows: List[Dict[str, Any]] = []
    for m in methods:
        res = run_method(m, sim, interv_data=iv_data)
        row: Dict[str, Any] = {
            "step_id": step_id + ("+regimes" if extra_sw.get("regime_changes") else ""),
            "seed": seed,
            "method": m,
            "status": res.status,
            "runtime_sec": float(res.runtime_sec),
            "notes": res.notes,
            "has_v_to_T": False,
            "has_h_to_T": False,
        }
        if res.status == "done":
            sc = score_graph(res.adj, sim.truth, res.undecided)
            row.update(
                {
                    "f1_strict": float(sc.f1_strict),
                    "f1_lenient": float(sc.f1_lenient),
                    "shd": int(sc.shd),
                    "found": int(sc.found),
                    "wrong": int(sc.wrong),
                    "chain": int(sc.chain),
                    "missed": int(sc.missed),
                    "undecided": int(sc.undecided),
                }
            )
            if "v" in res.variables and "T" in res.variables:
                row["has_v_to_T"] = bool(res.adj[res.variables.index("v"), res.variables.index("T")] == 1)
            if "h" in res.variables and "T" in res.variables:
                row["has_h_to_T"] = bool(res.adj[res.variables.index("h"), res.variables.index("T")] == 1)
        else:
            row.update(
                {
                    "f1_strict": np.nan,
                    "f1_lenient": np.nan,
                    "shd": np.nan,
                    "found": np.nan,
                    "wrong": np.nan,
                    "chain": np.nan,
                    "missed": np.nan,
                    "undecided": np.nan,
                }
            )
        rows.append(row)
    return rows


def main() -> None:
    t_start = time.perf_counter()
    tasks: List[Tuple[str, int, List[str], Dict[str, Any]]] = []
    for sid in STEP_ORDER:
        for seed in BENCHMARK_SEEDS:
            tasks.append((sid, seed, PART_A_METHODS, {}))
    # Bonus ICP regime-change runs on Step 2 and Step 4 (20 seeds each)
    for sid in ("2", "4"):
        for seed in BENCHMARK_SEEDS:
            tasks.append((sid, seed, ["ICP"], {"regime_changes": True}))

    n_workers = min(6, max(1, (os.cpu_count() or 4) - 2))
    print(f"Running {len(tasks)} seed jobs across {n_workers} workers (16 presets x 20 seeds + ICP regimes)...", flush=True)

    all_rows: List[Dict[str, Any]] = []
    done_jobs = 0
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(_run_one_seed, t) for t in tasks]
        for fut in as_completed(futs):
            all_rows.extend(fut.result())
            done_jobs += 1
            if done_jobs % 20 == 0 or done_jobs == len(tasks):
                el = time.perf_counter() - t_start
                print(f"  completed {done_jobs}/{len(tasks)} seed-jobs ({el:.1f}s elapsed)", flush=True)

    raw_df = pd.DataFrame(all_rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    raw_df.to_csv(RESULTS_DIR / "part_a_raw.csv", index=False)

    # Summarize per (method, step_id)
    sum_rows: List[Dict[str, Any]] = []
    all_steps = list(STEP_ORDER) + ["2+regimes", "4+regimes"]
    for m in PART_A_METHODS:
        for sid in all_steps:
            sub = raw_df[(raw_df["method"] == m) & (raw_df["step_id"] == sid)]
            if sub.empty:
                continue
            done_sub = sub[sub["status"] == "done"]
            n_done = len(done_sub)
            n_tot = len(sub)
            if n_done > 0:
                f1s_m, f1s_lo, f1s_hi = mean_ci95(done_sub["f1_strict"].to_numpy(float))
                f1l_m, f1l_lo, f1l_hi = mean_ci95(done_sub["f1_lenient"].to_numpy(float))
                shd_m, _, _ = mean_ci95(done_sub["shd"].to_numpy(float))
                rt_m = float(done_sub["runtime_sec"].mean())
                vT_rate = float(done_sub["has_v_to_T"].mean())
                hT_rate = float(done_sub["has_h_to_T"].mean())
            else:
                f1s_m = f1s_lo = f1s_hi = f1l_m = f1l_lo = f1l_hi = shd_m = np.nan
                rt_m = float(sub["runtime_sec"].mean())
                vT_rate = hT_rate = np.nan
            sum_rows.append(
                {
                    "method": m,
                    "step_id": sid,
                    "n_done": n_done,
                    "n_total": n_tot,
                    "status_sample": str(sub["status"].iloc[0]),
                    "f1_strict_mean": f1s_m,
                    "f1_strict_ci_low": f1s_lo,
                    "f1_strict_ci_high": f1s_hi,
                    "f1_lenient_mean": f1l_m,
                    "f1_lenient_ci_low": f1l_lo,
                    "f1_lenient_ci_high": f1l_hi,
                    "shd_mean": shd_m,
                    "runtime_sec_mean": rt_m,
                    "v_to_T_rate": vT_rate,
                    "h_to_T_rate": hT_rate,
                }
            )
    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(RESULTS_DIR / "part_a_summary.csv", index=False)

    tot_el = time.perf_counter() - t_start
    print(f"\nBenchmark complete in {tot_el:.1f}s. Saved results/part_a_summary.csv", flush=True)

    # Print key checks
    pcmci_4 = sum_df[(sum_df["method"] == "PCMCI") & (sum_df["step_id"] == "4")].iloc[0]
    nl_4e = sum_df[(sum_df["method"] == "PCMCI-nonlinear") & (sum_df["step_id"] == "4e-nonlin")].iloc[0]
    print(f"[CHECK] Classic PCMCI on Step 4: v->T recovery = {100*pcmci_4['v_to_T_rate']:.0f}% (20 seeds), F1s={pcmci_4['f1_strict_mean']:.2f}, F1l={pcmci_4['f1_lenient_mean']:.2f}")
    print(f"[CHECK] PCMCI-nonlinear (GPDC) on Step 4e-nonlin: h->T recovery = {100*nl_4e['h_to_T_rate']:.0f}% (20 seeds), F1s={nl_4e['f1_strict_mean']:.2f}, F1l={nl_4e['f1_lenient_mean']:.2f}")


if __name__ == "__main__":
    main()
