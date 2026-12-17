"""STOP A benchmark: 5 example cascades vs last method alone across presets 2, 4, 4d, 4e-nonlin, 8 (20 seeds).

Also evaluates Preset #2 (SINDy -> ICP) on bonus variants `2+regimes` and `4+regimes`
(regime_changes=True) so ICP's regime-invariance behaviour is shown alongside the
standard presets (where ICP rightly returns `not_applicable` when no regimes exist).

Usage:
    python run_cascade_stop_a.py
    python run_cascade_stop_a.py --workers 6 --seeds 20 --resume
"""
from __future__ import annotations

import os
import tempfile

# Pin BLAS / Numba threads BEFORE importing numpy/scipy/sklearn/dcor
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["NUMBA_CACHE_DIR"] = os.path.join(tempfile.gettempdir(), "nb_c")

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CORE_STEPS: List[Tuple[str, str, Dict[str, Any], bool]] = [
    ("2", "2", {}, False),
    ("4", "4", {}, False),
    ("4d", "4d", {}, False),
    ("4e-nonlin", "4e-nonlin", {}, False),
    ("8", "8", {}, False),
    ("2+regimes", "2", {"regime_changes": True}, True),
    ("4+regimes", "4", {"regime_changes": True}, True),
]

ALONE_KEY_FOR_PRESET: Dict[str, str] = {
    "granger_pcmciplus": "alone__pcmciplus",
    "hmm_pcmciplus": "alone__pcmciplus",      # identical last stage (PCMCI+, α=0.05, tau_max=3)
    "sindy_icp": "alone__icp",
    "pcmci_cmiknn": "alone__cmiknn",
    "granger_pcmciplus_nl": "alone__gpdc",
}

PRESET_SHORT_NAME: Dict[str, str] = {
    "granger_pcmciplus": "1. Granger → PCMCI+",
    "sindy_icp": "2. SINDy → ICP",
    "pcmci_cmiknn": "3. PCMCI → PCMCI-nl (CMIknn)",
    "hmm_pcmciplus": "4. HMM (time) → PCMCI+",
    "granger_pcmciplus_nl": "5. Granger → PCMCI+ → PCMCI-nl (GPDC)",
}

ALONE_LABEL: Dict[str, str] = {
    "alone__pcmciplus": "PCMCI+ (α=0.05, τ=3)",
    "alone__icp": "ICP (α=0.05, τ=3)",
    "alone__cmiknn": "PCMCI-nl CMIknn (N=300, τ=1)",
    "alone__gpdc": "PCMCI-nl GPDC (N=500, τ=2)",
}

# Which cascade preset supplies the exact last-stage config for each standalone job
ALONE_SOURCE_PRESET: Dict[str, str] = {
    "alone__pcmciplus": "granger_pcmciplus",
    "alone__icp": "sindy_icp",
    "alone__cmiknn": "pcmci_cmiknn",
    "alone__gpdc": "granger_pcmciplus_nl",
}


def _worker_init() -> None:
    import os as _os
    import tempfile as _tf
    for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
        _os.environ[_k] = "1"
    _os.environ["NUMBA_CACHE_DIR"] = _os.path.join(_tf.gettempdir(), "nb_c")


def _run_one_job(task: Tuple[str, str, str, bool, int, str, str]) -> Dict[str, Any]:
    """Execute one (step, seed, cascade_or_alone) job in an isolated single-threaded worker."""
    step_label, base_step, extra_json, is_bonus, seed, job_kind, job_id = task
    import json as _json
    import sys as _sys
    import time as _time
    from pathlib import Path as _Path

    root = str(_Path(__file__).resolve().parent)
    if root not in _sys.path:
        _sys.path.insert(0, root)

    from cascade import _build_stage_cfg_override, default_cascade_config, run_cascade, stages_from_config
    from config import SimSwitches, get_preset_switches
    from methods.runner import run_method
    from scoring import score_graph
    from simulate import simulate

    sw_d = get_preset_switches(base_step).to_dict()
    sw_d.update(_json.loads(extra_json))
    sw_d["seed"] = int(seed)
    sim_res = simulate(SimSwitches(**sw_d))
    truth = sim_res.truth
    n_true = int(truth.submatrix_observed(truth.direct_adj).sum())

    row: Dict[str, Any] = {
        "step_label": step_label,
        "base_step": base_step,
        "is_bonus": bool(is_bonus),
        "seed": int(seed),
        "job_kind": job_kind,
        "job_id": job_id,
        "n_true": n_true,
        "status": "failed",
        "f1_strict": float("nan"),
        "f1_lenient": float("nan"),
        "found": float("nan"),
        "wrong": float("nan"),
        "chain": float("nan"),
        "missed": float("nan"),
        "undecided": float("nan"),
        "shd": float("nan"),
        "runtime_sec": 0.0,
        "lost_by_stage_json": "{}",
        "stage_labels_json": "[]",
        "notes": "",
    }

    try:
        if job_kind == "cascade":
            cfg = default_cascade_config(preset_key=job_id)
            sts = stages_from_config(cfg)
            res = run_cascade(
                sim_res,
                sts,
                name=cfg["name"],
                split_data=bool(cfg.get("split_data", True)),
                has_truth=True,
                include_comparison=False,
            )
            row["status"] = res.status
            row["runtime_sec"] = float(res.total_runtime_sec)
            row["notes"] = res.notes
            st_labels = [
                f"S{o.stage_idx}:{o.stage.method}"
                for o in res.stage_outcomes
            ]
            lost_map = {
                f"S{o.stage_idx}:{o.stage.method}": list(o.true_links_lost)
                for o in res.stage_outcomes
                if o.stage.filter_type == "links" and o.status == "done"
            }
            row["stage_labels_json"] = _json.dumps(st_labels)
            row["lost_by_stage_json"] = _json.dumps(lost_map)
            if res.status == "done" and res.score is not None:
                sc = res.score
                row["f1_strict"] = float(sc.f1_strict)
                row["f1_lenient"] = float(sc.f1_lenient)
                row["found"] = float(sc.found)
                row["wrong"] = float(sc.wrong)
                row["chain"] = float(sc.chain)
                row["missed"] = float(sc.missed)
                row["undecided"] = float(sc.undecided)
                row["shd"] = float(sc.shd)
        else:
            src_pk = ALONE_SOURCE_PRESET[job_id]
            cfg = default_cascade_config(preset_key=src_pk)
            sts = stages_from_config(cfg)
            last_st = [s for s in sts if s.filter_type == "links"][-1]
            cfg_ov = _build_stage_cfg_override(last_st, candidate_links=None)
            t0 = _time.perf_counter()
            mr = run_method(last_st.method, sim_res, cfg_override=cfg_ov)
            rt = float(mr.runtime_sec or (_time.perf_counter() - t0))
            row["status"] = mr.status
            row["runtime_sec"] = rt
            row["notes"] = mr.notes
            if mr.status == "done":
                sc = score_graph(mr.adj, truth, mr.undecided)
                row["f1_strict"] = float(sc.f1_strict)
                row["f1_lenient"] = float(sc.f1_lenient)
                row["found"] = float(sc.found)
                row["wrong"] = float(sc.wrong)
                row["chain"] = float(sc.chain)
                row["missed"] = float(sc.missed)
                row["undecided"] = float(sc.undecided)
                row["shd"] = float(sc.shd)
    except Exception as exc:
        row["status"] = "failed"
        row["notes"] = f"{type(exc).__name__}: {exc}"
    return row


def _fmt_metric_cell(df_done: pd.DataFrame) -> str:
    if df_done.empty:
        return "—"
    f1s = df_done["f1_strict"].mean()
    f1l = df_done["f1_lenient"].mean()
    fnd = df_done["found"].mean()
    ntr = int(round(df_done["n_true"].iloc[0]))
    wrg = df_done["wrong"].mean()
    return f"{f1s:.2f} / {f1l:.2f} / {fnd:.1f}/{ntr} / W={wrg:.1f}"


def _summarize_lost_per_stage(df_done: pd.DataFrame) -> str:
    if df_done.empty:
        return "—"
    n = len(df_done)
    stage_order: List[str] = []
    counts_per_stage: Dict[str, int] = defaultdict(int)
    edge_counts: Dict[str, Counter] = defaultdict(Counter)
    for raw_s in df_done["lost_by_stage_json"]:
        d = json.loads(raw_s)
        for st_lbl, edges in d.items():
            if st_lbl not in stage_order:
                stage_order.append(st_lbl)
            counts_per_stage[st_lbl] += len(edges)
            for e in edges:
                edge_counts[st_lbl][e] += 1
    if not stage_order:
        return "—"
    parts: List[str] = []
    for st_lbl in stage_order:
        mean_lost = counts_per_stage[st_lbl] / n
        if mean_lost == 0:
            parts.append(f"{st_lbl}: 0.0")
        else:
            top = ", ".join(
                f"{e.replace(' → ', '→')} {int(round(100 * c / n))}%"
                for e, c in edge_counts[st_lbl].most_common(3)
            )
            parts.append(f"{st_lbl}: {mean_lost:.1f} ({top})")
    return " | ".join(parts)


def _fmt_rt(sec: float) -> str:
    if not np.isfinite(sec):
        return "—"
    if sec < 60.0:
        return f"{sec:.2f} s" if sec < 10.0 else f"{sec:.1f} s"
    return f"{sec / 60.0:.2f} min"


def summarize(raw_df: pd.DataFrame, out_csv: Path, out_md: Path) -> pd.DataFrame:
    from cascade import CASCADE_PRESET_ORDER

    rows: List[Dict[str, Any]] = []
    for step_label, _, _, is_bonus in CORE_STEPS:
        presets_here = ["sindy_icp"] if is_bonus else list(CASCADE_PRESET_ORDER)
        for pk in presets_here:
            ak = ALONE_KEY_FOR_PRESET[pk]
            sub_c = raw_df[(raw_df["step_label"] == step_label) & (raw_df["job_kind"] == "cascade") & (raw_df["job_id"] == pk)]
            sub_a = raw_df[(raw_df["step_label"] == step_label) & (raw_df["job_kind"] == "alone") & (raw_df["job_id"] == ak)]
            if sub_c.empty and sub_a.empty:
                continue
            done_c = sub_c[sub_c["status"] == "done"]
            done_a = sub_a[sub_a["status"] == "done"]
            n_tot = max(len(sub_c), len(sub_a))

            c_f1s = float(done_c["f1_strict"].mean()) if not done_c.empty else float("nan")
            a_f1s = float(done_a["f1_strict"].mean()) if not done_a.empty else float("nan")
            c_rt = float(done_c["runtime_sec"].mean()) if not done_c.empty else float("nan")
            a_rt = float(done_a["runtime_sec"].mean()) if not done_a.empty else float("nan")
            c_reason = str(sub_c[sub_c["status"] != "done"]["notes"].iloc[0]) if len(done_c) < len(sub_c) else ""
            a_reason = str(sub_a[sub_a["status"] != "done"]["notes"].iloc[0]) if len(done_a) < len(sub_a) else ""

            rows.append({
                "step": step_label,
                "is_bonus": is_bonus,
                "preset_key": pk,
                "cascade": PRESET_SHORT_NAME[pk],
                "last_method": ALONE_LABEL[ak],
                "n_done_casc": len(done_c),
                "n_done_last": len(done_a),
                "n_total": n_tot,
                "n_true": int(round(sub_c["n_true"].iloc[0])) if not sub_c.empty else int(round(sub_a["n_true"].iloc[0])),
                "casc_f1s": c_f1s,
                "casc_f1l": float(done_c["f1_lenient"].mean()) if not done_c.empty else float("nan"),
                "casc_found": float(done_c["found"].mean()) if not done_c.empty else float("nan"),
                "casc_wrong": float(done_c["wrong"].mean()) if not done_c.empty else float("nan"),
                "casc_shd": float(done_c["shd"].mean()) if not done_c.empty else float("nan"),
                "casc_rt_s": c_rt,
                "casc_metrics": _fmt_metric_cell(done_c) if not done_c.empty else f"not run ({sub_c['status'].iloc[0]})",
                "last_f1s": a_f1s,
                "last_f1l": float(done_a["f1_lenient"].mean()) if not done_a.empty else float("nan"),
                "last_found": float(done_a["found"].mean()) if not done_a.empty else float("nan"),
                "last_wrong": float(done_a["wrong"].mean()) if not done_a.empty else float("nan"),
                "last_shd": float(done_a["shd"].mean()) if not done_a.empty else float("nan"),
                "last_rt_s": a_rt,
                "last_metrics": _fmt_metric_cell(done_a) if not done_a.empty else f"not run ({sub_a['status'].iloc[0]})",
                "delta_f1s": (c_f1s - a_f1s) if (np.isfinite(c_f1s) and np.isfinite(a_f1s)) else float("nan"),
                "speedup": (a_rt / c_rt) if (np.isfinite(a_rt) and np.isfinite(c_rt) and c_rt > 0) else float("nan"),
                "lost_per_stage": _summarize_lost_per_stage(done_c),
                "casc_note": c_reason,
                "last_note": a_reason,
            })

    sum_df = pd.DataFrame(rows)
    sum_df.to_csv(out_csv, index=False)

    # Render concise Markdown table
    lines = [
        "| Step | Cascade | Last alone | Cascade (F1s / F1l / Rec / W) | Last alone (F1s / F1l / Rec / W) | ΔF1s | Runtime (casc vs alone) | Speedup | True links lost per stage (mean) |",
        "|---|---|---|---|---|---:|---|---:|---|",
    ]
    for _, r in sum_df.iterrows():
        df1_s = f"{r['delta_f1s']:+.2f}" if np.isfinite(r["delta_f1s"]) else "—"
        sp_s = f"{r['speedup']:.2f}×" if np.isfinite(r["speedup"]) else "—"
        rt_s = f"{_fmt_rt(r['casc_rt_s'])} vs {_fmt_rt(r['last_rt_s'])}"
        step_s = f"`{r['step']}`" + (" *" if r["is_bonus"] else "")
        c_m = r["casc_metrics"]
        if r["n_done_casc"] == 0 and r["casc_note"]:
            c_m = "not run (no regimes)" if "regime" in r["casc_note"].lower() else f"not run"
        l_m = r["last_metrics"]
        if r["n_done_last"] == 0 and r["last_note"]:
            l_m = "not run (no regimes)" if "regime" in r["last_note"].lower() else f"not run"
        lines.append(
            f"| {step_s} | {r['cascade']} | {r['last_method']} | `{c_m}` | `{l_m}` | {df1_s} | {rt_s} | {sp_s} | {r['lost_per_stage']} |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sum_df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--only-summary", action="store_true")
    args = parser.parse_args()

    from cascade import CASCADE_PRESET_ORDER
    from config import RESULTS_DIR

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    raw_csv = RESULTS_DIR / "cascade_stop_a_raw.csv"
    sum_csv = RESULTS_DIR / "cascade_stop_a_summary.csv"
    sum_md = RESULTS_DIR / "cascade_stop_a_table.md"

    existing_rows: List[Dict[str, Any]] = []
    done_keys = set()
    if (args.resume or args.only_summary) and raw_csv.exists():
        prev = pd.read_csv(raw_csv)
        existing_rows = prev.to_dict(orient="records")
        for r in existing_rows:
            done_keys.add((str(r["step_label"]), int(r["seed"]), str(r["job_kind"]), str(r["job_id"])))
        print(f"Loaded {len(existing_rows)} existing rows from {raw_csv.name}", flush=True)

    if args.only_summary:
        sum_df = summarize(pd.DataFrame(existing_rows), sum_csv, sum_md)
        print(sum_md.read_text(encoding="utf-8"))
        return

    seeds = list(range(42, 42 + int(args.seeds)))
    tasks: List[Tuple[str, str, str, bool, int, str, str]] = []
    for step_label, base_step, extra, is_bonus in CORE_STEPS:
        extra_j = json.dumps(extra, sort_keys=True)
        presets_here = ["sindy_icp"] if is_bonus else list(CASCADE_PRESET_ORDER)
        alones_here = sorted({ALONE_KEY_FOR_PRESET[pk] for pk in presets_here})
        for sd in seeds:
            # Schedule slowest jobs first (CMIknn alone & cascade) for optimal worker load balancing
            ordered_items = []
            for ak in alones_here:
                prio = 0 if "cmiknn" in ak else (1 if "gpdc" in ak else 3)
                ordered_items.append((prio, "alone", ak))
            for pk in presets_here:
                prio = 0 if "cmiknn" in pk else (1 if "nl" in pk else (2 if "hmm" in pk else 3))
                ordered_items.append((prio, "cascade", pk))
            ordered_items.sort(key=lambda x: x[0])
            for _, jk, jid in ordered_items:
                key = (step_label, sd, jk, jid)
                if key not in done_keys:
                    tasks.append((step_label, base_step, extra_j, is_bonus, sd, jk, jid))

    # Global priority sort: slowest jobs (Step 8 CMIknn) first across all seeds
    def _task_prio(t: Tuple[str, str, str, bool, int, str, str]) -> Tuple[int, int]:
        step_l, _, _, _, _, jk, jid = t
        step_rank = {"8": 0, "4d": 1, "4e-nonlin": 2, "4": 3, "2": 4, "4+regimes": 5, "2+regimes": 6}.get(step_l, 7)
        job_rank = 0 if ("cmiknn" in jid and jk == "alone") else (
            1 if "cmiknn" in jid else (2 if ("gpdc" in jid or jid.endswith("_nl")) else 3)
        )
        return (job_rank, step_rank)

    tasks.sort(key=_task_prio)
    total = len(tasks)
    print(f"Running {total} tasks with {args.workers} workers ({len(seeds)} seeds)...", flush=True)
    t_start = time.perf_counter()

    all_rows = list(existing_rows)
    completed = 0
    if total > 0:
        with ProcessPoolExecutor(max_workers=int(args.workers), initializer=_worker_init) as ex:
            futs = [ex.submit(_run_one_job, t) for t in tasks]
            for fut in as_completed(futs):
                row = fut.result()
                all_rows.append(row)
                completed += 1
                if completed % 15 == 0 or completed == total:
                    elapsed = time.perf_counter() - t_start
                    rate = completed / max(elapsed, 1e-6)
                    eta = (total - completed) / max(rate, 1e-6)
                    print(
                        f"  [{completed}/{total}] elapsed={elapsed:.1f}s · last={row['step_label']}/s{row['seed']}/{row['job_id']} "
                        f"({row['status']}, {row['runtime_sec']:.1f}s) · ETA~{eta:.0f}s",
                        flush=True,
                    )
                    pd.DataFrame(all_rows).to_csv(raw_csv, index=False)

    raw_df = pd.DataFrame(all_rows)
    raw_df.to_csv(raw_csv, index=False)
    summarize(raw_df, sum_csv, sum_md)
    print(f"\nSaved {raw_csv.name}, {sum_csv.name}, {sum_md.name} in {time.perf_counter() - t_start:.1f}s", flush=True)
    print("\n" + sum_md.read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
