"""20-seed benchmark runner across all steps, saving results/, figures/, and REPORT_toy.md.

Usage:
    python run_all.py
    python run_all.py --seeds 42 43 44   # optional subset for quick testing
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    BENCHMARK_SEEDS,
    DEFAULT_PARAMS,
    F2_SCALED_INPUT_GAINS,
    FIGURES_DIR,
    METHOD_DATA_TYPE,
    RESULTS_DIR,
    STEP_METADATA,
    get_preset_switches,
    method_label,
)
from methods.root_cause import run_root_cause_study
from methods.runner import run_method
from methods.state_space import run_hmm_roller_wear, run_kalman_tension
from plots import save_adjacency_grid_png, save_cross_step_png, save_scores_bar_png
from scoring import build_full_status_matrix, mean_ci95, score_graph
from simulate import (
    check_all_presets_stability,
    simulate,
    verify_f4_cancellation,
)

# Methods benchmarked on each step (matches Section 4 + requested variants)
BENCHMARK_PLAN: Dict[str, List[Tuple[str, Dict[str, Any]]]] = {
    "1": [
        ("PC", {}),
        ("FCI", {}),
        ("GES", {}),
        ("DirectLiNGAM (Gaussian)", {"method": "DirectLiNGAM", "noise_type": "gaussian"}),
        ("DirectLiNGAM (Laplace)", {"method": "DirectLiNGAM", "noise_type": "laplace"}),
        ("Baseline: all", {}),
        ("Baseline: empty", {}),
    ],
    "2": [
        ("Granger", {}),
        ("VAR-LiNGAM", {}),
        ("PCMCI+", {}),
        ("Baseline: all", {}),
        ("Baseline: empty", {}),
    ],
    "2b": [
        ("Granger", {}),
        ("VAR-LiNGAM", {}),
        ("PCMCI+", {}),
        ("Baseline: all", {}),
        ("Baseline: empty", {}),
    ],
    "3a": [
        ("Granger", {}),
        ("VAR-LiNGAM", {}),
        ("PCMCI+", {}),
        ("Baseline: all", {}),
        ("Baseline: empty", {}),
    ],
    "3b": [
        ("Granger", {}),
        ("VAR-LiNGAM", {}),
        ("PCMCI+", {}),
        ("LPCMCI", {}),
        ("FCI", {}),
        ("Baseline: all", {}),
        ("Baseline: empty", {}),
    ],
    "3b-strong": [
        ("Granger", {}),
        ("VAR-LiNGAM", {}),
        ("PCMCI+", {}),
        ("LPCMCI", {}),
        ("FCI", {}),
        ("Baseline: all", {}),
        ("Baseline: empty", {}),
    ],
    "4": [
        ("Granger", {}),
        ("VAR-LiNGAM", {}),
        ("PCMCI+", {}),
        ("LPCMCI", {}),
        ("Baseline: all", {}),
        ("Baseline: empty", {}),
    ],
    "4b": [
        ("Granger", {}),
        ("VAR-LiNGAM", {}),
        ("PCMCI+", {}),
        ("Baseline: all", {}),
        ("Baseline: empty", {}),
    ],
    "4b-hidden": [
        ("Granger", {}),
        ("VAR-LiNGAM", {}),
        ("PCMCI+", {}),
        ("Baseline: all", {}),
        ("Baseline: empty", {}),
    ],
    "4c": [
        ("Granger", {}),
        ("VAR-LiNGAM", {}),
        ("PCMCI+", {}),
        ("Baseline: all", {}),
        ("Baseline: empty", {}),
    ],
    "4d": [
        ("Granger", {}),
        ("VAR-LiNGAM", {}),
        ("PCMCI+", {}),
        ("Baseline: all", {}),
        ("Baseline: empty", {}),
    ],
    "4e-nonlin": [
        ("Granger", {}),
        ("PCMCI+", {}),
        ("PCMCI+ (ParCorr, matched)", {}),
        ("PCMCI+ (CMIknn)", {}),
        ("Baseline: all", {}),
        ("Baseline: empty", {}),
    ],
    "5": [
        ("Event study (actuators only, placebo)", {}),
        ("Event study (placebo)", {}),
        ("Event study (twin, simulator only)", {}),
        ("Granger", {}),
        ("VAR-LiNGAM", {}),
        ("PCMCI+", {}),
        ("Baseline: all", {}),
        ("Baseline: empty", {}),
    ],
    "6": [
        ("Granger", {}),
        ("PCMCI+", {}),
        ("Baseline: all", {}),
        ("Baseline: empty", {}),
    ],
    "8": [
        ("Granger", {}),
        ("VAR-LiNGAM", {}),
        ("PCMCI+", {}),
        ("Baseline: all", {}),
        ("Baseline: empty", {}),
    ],
}


def _run_step4_pcmci_investigation(seeds: List[int]) -> Dict[str, Any]:
    """Reproduce Step 4 PCMCI+ v->T investigation (Seed 43 conditioning + 20-seed ablation)."""
    import warnings
    from tigramite import data_processing as pp
    from tigramite.independence_tests.parcorr import ParCorr
    from tigramite.pcmci import PCMCI
    from methods.tigramite_methods import _parse_tigramite_graph

    sim43 = simulate(get_preset_switches("4", seed=43))
    vars43 = list(sim43.data_obs.columns)
    X43 = sim43.data_obs.to_numpy(dtype=float)
    df43 = pp.DataFrame(X43, var_names=vars43)
    ci = ParCorr(significance="analytic")
    ci.set_dataframe(df43)
    vi, wi, Ti = vars43.index("v"), vars43.index("w"), vars43.index("T")

    cond_specs = [
        ("Z = empty (marginal)", []),
        ("Z = {T[t-1]} (PC1 depth-1)", [(Ti, -1)]),
        ("Z = {w[t-1]}", [(wi, -1)]),
        ("Z = {T[t-1], w[t-1]} (full true parents)", [(Ti, -1), (wi, -1)]),
    ]
    seed43_tests: Dict[str, Dict[str, float]] = {}
    for lbl, Z in cond_specs:
        val, pval = ci.run_test(X=[(vi, -1)], Y=[(Ti, 0)], Z=Z)
        seed43_tests[lbl] = {"val": float(val), "pval": float(pval)}

    configs = [
        ("Default PCMCI+ (tau_min=0, tau_max=3, pc_alpha=0.01)", "plus", 0, 3, 0.01),
        ("PCMCI+ with tau_max=5 (tau_min=0, pc_alpha=0.01)", "plus", 0, 5, 0.01),
        ("PCMCI+ with pc_alpha=None (auto, tau_min=0, tau_max=3)", "plus", 0, 3, None),
        ("PCMCI+ without contemp phase (tau_min=1, tau_max=3)", "plus", 1, 3, 0.01),
        ("Classic PCMCI run_pcmci (tau_min=1, tau_max=3)", "classic", 1, 3, 0.01),
    ]
    ablation_rows: List[Dict[str, Any]] = []
    for cfg_label, mode, tmin, tmax, pcalpha in configs:
        hits, vals, pvals, f1s = [], [], [], []
        for sd in seeds:
            sim_s = simulate(get_preset_switches("4", seed=sd))
            vs = list(sim_s.data_obs.columns)
            df_s = pp.DataFrame(sim_s.data_obs.to_numpy(dtype=float), var_names=vs)
            pcmci = PCMCI(dataframe=df_s, cond_ind_test=ParCorr(significance="analytic"), verbosity=0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if mode == "plus":
                    res = pcmci.run_pcmciplus(tau_min=tmin, tau_max=tmax, pc_alpha=pcalpha)
                    adj, undec, _ = _parse_tigramite_graph(res["graph"], vs)
                else:
                    res = pcmci.run_pcmci(tau_min=tmin, tau_max=tmax, pc_alpha=pcalpha)
                    p_mat = np.asarray(res["p_matrix"], dtype=float)
                    adj = np.zeros((len(vs), len(vs)), dtype=int)
                    for i in range(len(vs)):
                        for j in range(len(vs)):
                            if i != j and np.any(p_mat[i, j, 1:] < 0.01):
                                adj[i, j] = 1
                    undec = np.zeros_like(adj)
            sc = score_graph(adj, sim_s.truth, undec)
            v_idx, T_idx = vs.index("v"), vs.index("T")
            hits.append(float(adj[v_idx, T_idx]))
            vals.append(float(res["val_matrix"][v_idx, T_idx, 1]))
            pvals.append(float(res["p_matrix"][v_idx, T_idx, 1]))
            f1s.append(float(sc.f1_strict))
        ablation_rows.append(
            {
                "config": cfg_label,
                "v_to_T_rate": float(np.mean(hits)),
                "val_mean": float(np.mean(vals)),
                "pval_median": float(np.median(pvals)),
                "f1_strict_mean": float(np.mean(f1s)),
            }
        )

    return {
        "seed43_conditioning_tests": seed43_tests,
        "ablation_20seeds": ablation_rows,
    }


def run_benchmark(seeds: List[int]) -> None:
    t_start = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print(f"=== Running Toy Causal Test Bed Benchmark ({len(seeds)} seeds: {seeds[0]}..{seeds[-1]}) ===")

    # 1. STOP gate A stability & F4 & open-vs-closed variance diagnostics
    print("[1/5] Running STOP gate A stability & F4 checks...", flush=True)
    stop_a = check_all_presets_stability()
    for r in stop_a:
        r["eigenvalues_str"] = [
            f"{e.real:.4f}{e.imag:+.4f}i (|λ|={abs(e):.5f})" for e in r["eigenvalues"][:4]
        ]
        del r["eigenvalues"]

    f4_4b = verify_f4_cancellation(get_preset_switches("4b"))
    f4_8 = verify_f4_cancellation(get_preset_switches("8"))

    # Open vs Closed variance comparison (Step 4)
    var_open_T, var_open_u, var_cl_T, var_cl_u = [], [], [], []
    for sd in seeds:
        df_o = simulate(get_preset_switches("2", seed=sd)).data_full
        df_c = simulate(get_preset_switches("4", seed=sd)).data_full
        var_open_T.append(float(df_o["T"].var()))
        var_open_u.append(float(df_o["u"].var()))
        var_cl_T.append(float(df_c["T"].var()))
        var_cl_u.append(float(df_c["u"].var()))

    # 2. Main causal discovery benchmark across steps & seeds
    print("[2/5] Running causal discovery methods across steps and seeds...", flush=True)
    rows: List[Dict[str, Any]] = []
    seed0 = seeds[0]
    seed0_panels: Dict[str, Tuple[Any, List[Tuple[str, List[List[str]], str]]]] = {}
    step4_learned_by_seed: Dict[int, Dict[str, Tuple[np.ndarray, List[str]]]] = {sd: {} for sd in seeds}

    # Step 4b detailed link-strength & lagged-correlation collectors
    step4b_diag: Dict[str, Dict[str, List[float]]] = {
        sid: {
            "corr_v_lag1_T": [],
            "corr_v_lag0_T": [],
            "granger_vT_found": [],
            "granger_vT_B1": [],
            "granger_vT_Fstat": [],
            "varlingam_vT_found": [],
            "varlingam_vT_B1": [],
            "pcmci_vT_found": [],
            "pcmci_vT_val_lag1": [],
        }
        for sid in ("2", "4", "4b", "4b-hidden")
    }
    step5_act_tested_f1: List[float] = []
    step5_tref_counts: Dict[str, int] = {}
    step4e_hT_found: Dict[str, List[float]] = {
        "Granger": [],
        "PCMCI+": [],
        "PCMCI+ (ParCorr, matched)": [],
        "PCMCI+ (CMIknn)": [],
    }
    step4e_hT_val: Dict[str, List[float]] = {
        "PCMCI+": [],
        "PCMCI+ (ParCorr, matched)": [],
        "PCMCI+ (CMIknn)": [],
    }

    for step_id, entries in BENCHMARK_PLAN.items():
        t_step = time.perf_counter()
        print(f"  Step {step_id:>9} ({STEP_METADATA[step_id]['name']})...", flush=True)
        for sd in seeds:
            base_sw = get_preset_switches(step_id, seed=sd)
            base_sim = simulate(base_sw)
            interv_cache = None

            if step_id in step4b_diag:
                v_arr = base_sim.data_full["v"].to_numpy(dtype=float)
                T_arr = base_sim.data_full["T"].to_numpy(dtype=float)
                step4b_diag[step_id]["corr_v_lag1_T"].append(float(np.corrcoef(v_arr[:-1], T_arr[1:])[0, 1]))
                step4b_diag[step_id]["corr_v_lag0_T"].append(float(np.corrcoef(v_arr, T_arr)[0, 1]))

            if sd == seed0:
                truth_st = build_full_status_matrix(base_sim.truth, is_truth_matrix=True)
                seed0_panels[step_id] = (
                    base_sim.truth,
                    [("Truth", truth_st, f"{len(base_sim.truth.direct_edges)} direct edges")],
                )

            for label, opts in entries:
                m_name = opts.get("method", label)
                if "noise_type" in opts:
                    sw_run = get_preset_switches(step_id, seed=sd, noise_type=opts["noise_type"])
                    sim_run = simulate(sw_run)
                else:
                    sim_run = base_sim

                # Reuse full interv_data across Event study variants (actuators_only runs first or shares cache)
                res = run_method(m_name, sim_run, interv_data=interv_cache)
                if m_name == "Event study (placebo)" and "interv_data" in res.extra:
                    interv_cache = res.extra["interv_data"]

                if step_id == "5" and m_name == "Event study (actuators only, placebo)" and res.status == "done":
                    step5_act_tested_f1.append(float(res.extra.get("tested_rows_ancestral_f1", np.nan)))
                    for eff in res.extra.get("T_ref_significant_effects", []):
                        step5_tref_counts[eff] = step5_tref_counts.get(eff, 0) + 1

                if step_id in step4b_diag and res.status == "done":
                    if "v" in res.variables and "T" in res.variables:
                        vi, Ti = res.variables.index("v"), res.variables.index("T")
                        if m_name == "Granger":
                            step4b_diag[step_id]["granger_vT_found"].append(float(res.adj[vi, Ti]))
                            step4b_diag[step_id]["granger_vT_B1"].append(float(res.extra["var_coefs_cause_effect"][0, vi, Ti]))
                            step4b_diag[step_id]["granger_vT_Fstat"].append(float(res.extra["fstats"][vi, Ti]))
                        elif m_name == "VAR-LiNGAM":
                            step4b_diag[step_id]["varlingam_vT_found"].append(float(res.adj[vi, Ti]))
                            step4b_diag[step_id]["varlingam_vT_B1"].append(float(res.extra["adjacency_matrices_ce"][1][vi, Ti]))
                        elif m_name == "PCMCI+":
                            step4b_diag[step_id]["pcmci_vT_found"].append(float(res.adj[vi, Ti]))
                            step4b_diag[step_id]["pcmci_vT_val_lag1"].append(float(res.extra["val_matrix"][vi, Ti, 1]))

                if step_id == "4e-nonlin" and res.status == "done" and m_name in step4e_hT_found:
                    if "h" in res.variables and "T" in res.variables:
                        hi, Ti = res.variables.index("h"), res.variables.index("T")
                        step4e_hT_found[m_name].append(float(res.adj[hi, Ti]))
                        if m_name in step4e_hT_val and "val_matrix" in res.extra:
                            step4e_hT_val[m_name].append(float(res.extra["val_matrix"][hi, Ti, 1]))

                if step_id == "4" and m_name in ("Granger", "VAR-LiNGAM", "PCMCI+") and res.status == "done":
                    step4_learned_by_seed[sd][m_name] = (res.adj.copy(), list(res.variables))

                if res.status == "done":
                    sc = score_graph(res.adj, sim_run.truth, res.undecided)
                    row = {
                        "step_id": step_id,
                        "seed": sd,
                        "method": label,
                        "data_type": METHOD_DATA_TYPE.get(label, "any"),
                        "status": res.status,
                        "runtime_sec": res.runtime_sec,
                        "notes": res.notes,
                        **sc.to_dict(),
                    }
                    if sd == seed0 and not label.startswith("Baseline:"):
                        st_mat = build_full_status_matrix(sim_run.truth, res.adj, res.undecided)
                        cap = f"F={sc.found} · W={sc.wrong} · C={sc.chain} · M={sc.missed}"
                        if sc.undecided > 0:
                            cap += f" · U={sc.undecided}"
                        seed0_panels[step_id][1].append((method_label(label), st_mat, cap))
                else:
                    row = {
                        "step_id": step_id,
                        "seed": sd,
                        "method": label,
                        "data_type": METHOD_DATA_TYPE.get(label, "any"),
                        "status": res.status,
                        "runtime_sec": res.runtime_sec,
                        "notes": res.notes,
                        "found": np.nan, "wrong": np.nan, "chain": np.nan, "missed": np.nan, "undecided": np.nan,
                        "precision_strict": np.nan, "recall_strict": np.nan, "f1_strict": np.nan,
                        "precision_lenient": np.nan, "recall_lenient": np.nan, "f1_lenient": np.nan,
                        "shd": np.nan, "ancestral_tp": np.nan, "ancestral_fp": np.nan, "ancestral_fn": np.nan,
                        "ancestral_f1": np.nan, "n_true_direct": np.nan, "n_true_ancestral": np.nan,
                    }
                rows.append(row)
        print(f"    done in {time.perf_counter() - t_step:.1f}s", flush=True)

    per_seed_df = pd.DataFrame(rows)
    per_seed_df.to_csv(RESULTS_DIR / "per_seed_results.csv", index=False)

    # Aggregate 20-seed mean + 95% CI
    metric_cols = [
        "found", "wrong", "chain", "missed", "undecided",
        "precision_strict", "recall_strict", "f1_strict",
        "precision_lenient", "recall_lenient", "f1_lenient",
        "ancestral_f1", "shd", "runtime_sec",
    ]
    summary_rows: List[Dict[str, Any]] = []
    for step_id, entries in BENCHMARK_PLAN.items():
        for label, _ in entries:
            sub = per_seed_df[(per_seed_df["step_id"] == step_id) & (per_seed_df["method"] == label)]
            ok = sub[sub["status"] == "done"]
            rec: Dict[str, Any] = {
                "step_id": step_id,
                "step_name": STEP_METADATA[step_id]["name"],
                "method": label,
                "data_type": METHOD_DATA_TYPE.get(label, "any"),
                "n_seeds": len(sub),
                "n_done": len(ok),
                "n_failed": int((sub["status"] != "done").sum()),
                "sample_note": str(sub["notes"].iloc[0]) if len(sub) > 0 else "",
            }
            for col in metric_cols:
                vals = ok[col].dropna().tolist()
                m, lo, hi = mean_ci95(vals)
                rec[f"{col}_mean"] = m
                rec[f"{col}_ci_low"] = lo
                rec[f"{col}_ci_high"] = hi
            summary_rows.append(rec)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(RESULTS_DIR / "summary_20seeds.csv", index=False)

    # 3. Step 6 Kalman & Step 6b HMM over 20 seeds
    print("[3/5] Running Step 6 (Kalman) & Step 6b (HMM) across 20 seeds...", flush=True)
    kf_rmse, kf_raw, kf_red, kf_cov = [], [], [], []
    hmm_acc, hmm_bal = [], []
    hmm_tm_sum = np.zeros((2, 2), dtype=float)
    for sd in seeds:
        sim6 = simulate(get_preset_switches("6", seed=sd))
        kf = run_kalman_tension(sim6)
        kf_rmse.append(kf["rmse_kalman"])
        kf_raw.append(kf["rmse_raw_y"])
        kf_red.append(kf["rmse_reduction_pct"])
        kf_cov.append(kf["coverage_2sigma"])

        sim6b = simulate(get_preset_switches("6", seed=sd, hmm_wear_on=True))
        hm = run_hmm_roller_wear(sim6b)
        hmm_acc.append(hm["accuracy"])
        hmm_bal.append(hm["balanced_accuracy"])
        hmm_tm_sum += hm["transmat_learned"]

    step6_summary = {
        "kalman_rmse": mean_ci95(kf_rmse),
        "raw_y_rmse": mean_ci95(kf_raw),
        "rmse_reduction_pct": mean_ci95(kf_red),
        "coverage_2sigma": mean_ci95(kf_cov),
        "hmm_accuracy": mean_ci95(hmm_acc),
        "hmm_balanced_accuracy": mean_ci95(hmm_bal),
        "hmm_transmat_mean": (hmm_tm_sum / len(seeds)).tolist(),
    }

    # 4. Step 7 Root cause over 20 seeds
    print("[4/5] Running Step 7 (Root cause) across 20 seeds...", flush=True)
    rc_modes = ["fingerprint_no_T", "fingerprint_kalman_T", "fingerprint_full_obs"]
    rc_stats: Dict[str, Dict[str, List[float]]] = {
        m: {
            "top1": [], "top3": [], "far": [], "sensor_bias_rec": [],
            "small_top1": [], "medium_top1": [], "large_top1": [],
        }
        for m in rc_modes
    }
    rc_conf_sum: Dict[str, np.ndarray] = {m: np.zeros((4, 4), dtype=int) for m in rc_modes}
    graph_names = ["True graph", "Granger", "VAR-LiNGAM", "PCMCI+"]
    rc_graph_stats: Dict[str, Dict[str, List[float]]] = {
        g: {
            "top1": [], "top3": [], "strict_exact_top1": [], "obs3_top1": [],
            "far": [], "small_top1": [], "medium_top1": [], "large_top1": [],
        }
        for g in graph_names
    }

    for sd in seeds:
        rc = run_root_cause_study(
            get_preset_switches("7", seed=sd),
            learned_graphs=step4_learned_by_seed[sd],
        )
        for m in rc_modes:
            r = rc[m]
            rc_stats[m]["top1"].append(r["overall_top1"])
            rc_stats[m]["top3"].append(r["overall_top3"])
            rc_stats[m]["far"].append(r["false_alarm_rate"])
            rc_stats[m]["sensor_bias_rec"].append(r["sensor_bias_recall"])
            for sz in ("small", "medium", "large"):
                rc_stats[m][f"{sz}_top1"].append(r["per_size"][sz]["top1_acc"])
            rc_conf_sum[m] += r["confusion_all"]
        for g in graph_names:
            if g in rc["graph_ranking"]:
                gr = rc["graph_ranking"][g]
                rc_graph_stats[g]["top1"].append(gr["overall_top1"])
                rc_graph_stats[g]["top3"].append(gr["overall_top3"])
                rc_graph_stats[g]["strict_exact_top1"].append(gr["strict_exact_top1"])
                rc_graph_stats[g]["obs3_top1"].append(gr["obs3_top1"])
                rc_graph_stats[g]["far"].append(gr["false_alarm_rate"])
                for sz in ("small", "medium", "large"):
                    rc_graph_stats[g][f"{sz}_top1"].append(gr["per_size"][sz]["top1_acc"])

    step7_summary = {
        "fault_types": ["roller_wear", "sensor_bias", "downstream_slip", "disturbance_burst"],
        "max_strict_ceiling_h_hidden": 0.75,
        "fingerprints": {
            m: {k: mean_ci95(v) for k, v in d.items()} | {"confusion_sum": rc_conf_sum[m].tolist()}
            for m, d in rc_stats.items()
        },
        "graph_ranking": {
            g: {k: mean_ci95(v) for k, v in d.items()}
            for g, d in rc_graph_stats.items()
            if len(d["top1"]) > 0
        },
    }

    # 5. Export static PNG figures & metadata
    print("[5/5] Exporting static PNG figures and generating REPORT_toy.md...", flush=True)
    for step_id, (tg, panels) in seed0_panels.items():
        save_adjacency_grid_png(
            tg,
            panels,
            FIGURES_DIR / f"adj_grid_step_{step_id}.png",
            suptitle=f"Step {step_id}: {STEP_METADATA[step_id]['name']} (Seed {seed0})",
        )
        step_sub = summary_df[summary_df["step_id"] == step_id]
        save_scores_bar_png(
            step_sub,
            FIGURES_DIR / f"scores_step_{step_id}.png",
            title=f"Step {step_id}: {STEP_METADATA[step_id]['name']} — F1 Strict & Lenient",
        )

    save_cross_step_png(
        summary_df,
        FIGURES_DIR / "cross_step_f1_1_to_6.png",
        steps=["1", "2", "2b", "3a", "3b", "3b-strong", "4", "5", "6"],
        title="F1 Strict Across Core Steps (1 → 6, 20-seed mean ± 95% CI)",
    )
    save_cross_step_png(
        summary_df,
        FIGURES_DIR / "cross_step_f1_all.png",
        steps=["1", "2", "2b", "3a", "3b", "3b-strong", "4", "4b", "4b-hidden", "4c", "4d", "4e-nonlin", "5", "6", "8"],
        title="F1 Strict Across All Steps Including Hard Features & Realistic (Step 8)",
    )

    step4b_summary = {
        sid: {k: mean_ci95(v) for k, v in d.items()}
        for sid, d in step4b_diag.items()
    }
    step4e_summary = {
        "h_to_T_found_rate": {m: mean_ci95(v) for m, v in step4e_hT_found.items()},
        "h_to_T_val_lag1": {m: mean_ci95(v) for m, v in step4e_hT_val.items()},
    }
    step5_extra = {
        "actuators_only_tested_rows_anc_f1": mean_ci95(step5_act_tested_f1),
        "T_ref_detection_counts_out_of_n": step5_tref_counts,
    }

    step4_pcmci_inv = _run_step4_pcmci_investigation(seeds)

    metadata = {
        "generated_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "seeds": seeds,
        "total_runtime_sec": time.perf_counter() - t_start,
        "params": {
            "Kp": DEFAULT_PARAMS["Kp"],
            "Ki": DEFAULT_PARAMS["Ki"],
            "g": DEFAULT_PARAMS["g"],
            "sigma": DEFAULT_PARAMS["sigma"],
            "sigma_u": DEFAULT_PARAMS["sigma_u"],
            "N": DEFAULT_PARAMS["N"],
            "f2_scaled_gains": F2_SCALED_INPUT_GAINS,
        },
        "stop_gate_a": stop_a,
        "f4_cancellation": {"4b": f4_4b, "8": f4_8},
        "step4_variance": {
            "open_var_T": mean_ci95(var_open_T),
            "closed_var_T": mean_ci95(var_cl_T),
            "open_var_u": mean_ci95(var_open_u),
            "closed_var_u": mean_ci95(var_cl_u),
        },
        "step4b_analysis": step4b_summary,
        "step4e_nonlin": step4e_summary,
        "step5_extra": step5_extra,
        "step6": step6_summary,
        "step7": step7_summary,
        "step4_pcmci_investigation": step4_pcmci_inv,
    }
    with open(RESULTS_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    from generate_report import write_report
    write_report()
    print(f"=== Benchmark complete in {time.perf_counter() - t_start:.1f}s ===")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=BENCHMARK_SEEDS)
    args = parser.parse_args()
    run_benchmark(args.seeds)
