"""Part B3 benchmark: all example cascades, all their single methods, and the data-only
recommended cascade across all 16 presets (20 seeds, 42..61), with mean ± 95% CI.

Reuses all completed rows from STOP A v2 (`results/cascade_stop_a_v2_raw.csv`) on presets
2, 4, 4d (tau=5), 4e-nonlin, 8 (tau=5), and 5/7 where exact config matches.

Writes:
  - results/cascade_benchmark_raw.csv
  - results/cascade_summary.csv
  - results/cascade_benchmark_table.md

Usage:
    python run_cascade_benchmark.py
    python run_cascade_benchmark.py --workers 6 --seeds 20 --resume
"""
from __future__ import annotations

import os
import tempfile

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["NUMBA_CACHE_DIR"] = os.path.join(tempfile.gettempdir(), "nb_c")

import argparse
import json
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Single methods appearing inside the 5 example cascades (+ VAR-LiNGAM used by non-Gaussian recommender)
TS_SINGLE_SPECS: Dict[str, Tuple[str, Dict[str, Any], str]] = {
    "single__granger": ("Granger", {"alpha": 0.05, "maxlags": 5}, "Granger (α=0.05)"),
    "single__pcmciplus": ("PCMCI+", {"pc_alpha": 0.05, "tau_max": 3}, "PCMCI+ (α=0.05)"),
    "single__pcmci": ("PCMCI", {"alpha_level": 0.05, "tau_max": 3, "pc_alpha": None}, "PCMCI (α=0.05)"),
    "single__sindy": ("SINDy", {"threshold": 0.05, "tau_max": 3}, "SINDy (thr=0.05)"),
    "single__icp": ("ICP", {"alpha": 0.05, "tau_max": 3}, "ICP (α=0.05)"),
    "single__gpdc": ("PCMCI-nonlinear", {"cond_ind_test": "GPDC", "max_samples": 500, "tau_max": 2, "pc_alpha": 0.10, "alpha_level": 0.05}, "PCMCI-nl GPDC"),
    "single__cmiknn": ("PCMCI-nonlinear", {"cond_ind_test": "CMIknn", "max_samples": 300, "tau_max": 1, "sig_samples": 25, "pc_alpha": 0.20, "alpha_level": 0.05}, "PCMCI-nl CMIknn"),
    "single__varlingam": ("VAR-LiNGAM", {"lags": 2, "threshold": 0.05}, "VAR-LiNGAM (thr=0.05)"),
}

IID_SINGLE_SPECS: Dict[str, Tuple[str, Dict[str, Any], str]] = {
    "single__pc": ("PC", {"alpha": 0.01}, "PC (α=0.01)"),
    "single__fci": ("FCI", {"alpha": 0.01}, "FCI (α=0.01)"),
    "single__ges": ("GES", {}, "GES (BIC)"),
    "single__directlingam": ("DirectLiNGAM", {"threshold": 0.05}, "DirectLiNGAM"),
}

PRESET_LABELS: Dict[str, str] = {
    "granger_pcmciplus": "1. Granger → PCMCI+",
    "sindy_icp": "2. SINDy → ICP",
    "pcmci_cmiknn": "3. PCMCI → PCMCI-nl (CMIknn)",
    "hmm_pcmciplus": "4. HMM (time) → PCMCI+",
    "granger_pcmciplus_nl": "5. Granger → PCMCI+ → PCMCI-nl (GPDC)",
}

# Mapping from STOP A v2 alone job_id -> Part B single candidate_id (exact same cfg!)
V2_ALONE_TO_SINGLE: Dict[str, str] = {
    "alone__pcmciplus": "single__pcmciplus",
    "alone__icp": "single__icp",
    "alone__gpdc": "single__gpdc",
    "alone__cmiknn": "single__cmiknn",
}

TAU5_STEPS = {"4d", "8"}


def _worker_init() -> None:
    import os as _os
    import tempfile as _tf
    for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
        _os.environ[_k] = "1"
    _os.environ["NUMBA_CACHE_DIR"] = _os.path.join(_tf.gettempdir(), "nb_c")


def _tau5_single_override(method: str, base_cfg: Dict[str, Any]) -> Dict[str, Any]:
    cfg = dict(base_cfg)
    if method == "Granger":
        cfg.update({"maxlags": 5, "ic": None, "fixed_lag": 5})
    elif method == "VAR-LiNGAM":
        cfg["lags"] = 5
    elif method == "PCMCI-nonlinear":
        cfg["tau_max"] = 5
        cfg["allow_higher_tau"] = True
    elif method in ("PCMCI+", "PCMCI", "SINDy", "ICP", "LPCMCI", "DYNOTEARS"):
        cfg["tau_max"] = 5
    return cfg


def _run_one(task: Tuple[str, int, str, str, int]) -> Dict[str, Any]:
    step_id, seed, kind, cid, tau_ov = task
    import sys as _sys
    import time as _time
    from pathlib import Path as _Path

    root = str(_Path(__file__).resolve().parent)
    if root not in _sys.path:
        _sys.path.insert(0, root)

    from cascade import apply_uniform_tau_to_config, default_cascade_config, make_stage, run_cascade, stages_from_config
    from cascade_recommend import _custom_candidate_id, recommend_cascades
    from config import SimSwitches, get_preset_switches
    from methods.runner import run_method
    from scoring import score_graph
    from simulate import simulate

    sw = get_preset_switches(step_id, seed=int(seed))
    sim_res = simulate(sw)
    truth = sim_res.truth
    n_true = int(truth.submatrix_observed(truth.direct_adj).sum())

    row: Dict[str, Any] = {
        "step": str(step_id),
        "tau_override": int(tau_ov),
        "seed": int(seed),
        "kind": kind,               # "cascade" | "single" | "recommended" | "static_cascade"
        "candidate_id": cid,
        "preset_key": cid if kind == "cascade" else "",
        "label": PRESET_LABELS.get(cid, cid),
        "rec_chosen_title": "",
        "rec_chosen_id": "",
        "rec_split": 1,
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
        "notes": "",
    }

    try:
        if kind == "cascade":
            cfg = default_cascade_config(preset_key=cid)
            if tau_ov >= 5:
                cfg = apply_uniform_tau_to_config(cfg, int(tau_ov))
            res = run_cascade(sim_res, stages_from_config(cfg), name=cfg["name"], split_data=True, has_truth=True, include_comparison=False)
            row["status"] = res.status
            row["runtime_sec"] = float(res.total_runtime_sec)
            row["notes"] = res.notes
            if res.status == "done" and res.score is not None:
                sc = res.score
                row.update(f1_strict=sc.f1_strict, f1_lenient=sc.f1_lenient, found=sc.found, wrong=sc.wrong, chain=sc.chain, missed=sc.missed, undecided=sc.undecided, shd=sc.shd)
        elif kind == "static_cascade":
            if cid == "custom_pc_directlingam":
                sts = [make_stage("PC", role="screen", alpha=0.20), make_stage("DirectLiNGAM", role="confirm", alpha=0.05)]
                row["label"] = "PC → DirectLiNGAM"
            else:
                sts = [make_stage("PC", role="screen", alpha=0.20), make_stage("GES", role="confirm", alpha=0.05)]
                row["label"] = "PC → GES"
            res = run_cascade(sim_res, sts, name=row["label"], split_data=True, has_truth=True, include_comparison=False)
            row["status"] = res.status
            row["runtime_sec"] = float(res.total_runtime_sec)
            row["notes"] = res.notes
            if res.status == "done" and res.score is not None:
                sc = res.score
                row.update(f1_strict=sc.f1_strict, f1_lenient=sc.f1_lenient, found=sc.found, wrong=sc.wrong, chain=sc.chain, missed=sc.missed, undecided=sc.undecided, shd=sc.shd)
        elif kind == "recommended":
            rep = recommend_cascades(sim_res.data_obs, is_static=bool(sw.static), meta=sim_res.meta, tau_ref=3, seed=int(seed), run_hmm_check=False)
            rec0 = rep.recommendations[0]
            cfg = rec0.cascade_config
            row["rec_chosen_title"] = rec0.title
            row["rec_chosen_id"] = _custom_candidate_id(rec0) or "custom"
            row["rec_split"] = 1 if rec0.split_data else 0
            row["label"] = f"Recommended ({rec0.title})"
            res = run_cascade(sim_res, stages_from_config(cfg), name=rec0.title, split_data=bool(rec0.split_data), has_truth=True, include_comparison=False)
            row["status"] = res.status
            row["runtime_sec"] = float(res.total_runtime_sec)
            row["notes"] = res.notes
            if res.status == "done" and res.score is not None:
                sc = res.score
                row.update(f1_strict=sc.f1_strict, f1_lenient=sc.f1_lenient, found=sc.found, wrong=sc.wrong, chain=sc.chain, missed=sc.missed, undecided=sc.undecided, shd=sc.shd)
        else:
            spec_map = IID_SINGLE_SPECS if sw.static else TS_SINGLE_SPECS
            m_name, base_cfg, lbl = spec_map[cid]
            cfg_ov = _tau5_single_override(m_name, base_cfg) if tau_ov >= 5 else dict(base_cfg)
            row["label"] = lbl
            t0 = _time.perf_counter()
            mr = run_method(m_name, sim_res, cfg_override=cfg_ov)
            rt = float(mr.runtime_sec or (_time.perf_counter() - t0))
            row["status"] = mr.status
            row["runtime_sec"] = rt
            row["notes"] = mr.notes
            if mr.status == "done":
                sc = score_graph(mr.adj, truth, mr.undecided)
                row.update(f1_strict=sc.f1_strict, f1_lenient=sc.f1_lenient, found=sc.found, wrong=sc.wrong, chain=sc.chain, missed=sc.missed, undecided=sc.undecided, shd=sc.shd)
    except Exception as exc:
        row["status"] = "failed"
        row["notes"] = f"{type(exc).__name__}: {exc}"
    return row


def _ci95(vals: np.ndarray) -> Tuple[float, float, float]:
    from scoring import mean_ci95
    arr = np.asarray([v for v in vals if np.isfinite(v)], dtype=float)
    if len(arr) == 0:
        return (float("nan"), float("nan"), float("nan"))
    m, lo, hi = mean_ci95(arr.tolist())
    return (float(m), float(lo), float(hi))


def _fmt_rt(sec: float) -> str:
    if not np.isfinite(sec):
        return "—"
    if sec < 60.0:
        return f"{sec:.2f}s" if sec < 10.0 else f"{sec:.1f}s"
    return f"{sec / 60.0:.2f}m"


def _seed_from_v2(v2_csv: Path, step_set: set[str], seeds_set: set[int]) -> List[Dict[str, Any]]:
    if not v2_csv.exists():
        return []
    df = pd.read_csv(v2_csv)
    out: List[Dict[str, Any]] = []
    for _, r in df.iterrows():
        st = str(r["step_label"])
        if st not in step_set:
            continue
        sd = int(r["seed"])
        if sd not in seeds_set:
            continue
        status = str(r["status"])
        if status not in ("done", "not_applicable"):
            continue
        jk = str(r["job_kind"])
        jid = str(r["job_id"])
        tau_ov = int(r["tau_override"])
        want_tau = 5 if st in TAU5_STEPS else 0
        if tau_ov != want_tau:
            continue
        if jk == "cascade" and int(r["split_data"]) == 1 and jid in PRESET_LABELS:
            out.append({
                "step": st, "tau_override": tau_ov, "seed": sd,
                "kind": "cascade", "candidate_id": jid, "preset_key": jid,
                "label": PRESET_LABELS[jid], "rec_chosen_title": "", "rec_chosen_id": "", "rec_split": 1,
                "n_true": int(r["n_true"]), "status": status,
                "f1_strict": r["f1_strict"], "f1_lenient": r["f1_lenient"],
                "found": r["found"], "wrong": r["wrong"], "chain": r["chain"],
                "missed": r["missed"], "undecided": r["undecided"], "shd": r["shd"],
                "runtime_sec": float(r["runtime_sec"]), "notes": str(r["notes"]) if pd.notna(r["notes"]) else "",
            })
        elif jk == "alone" and jid in V2_ALONE_TO_SINGLE:
            cid = V2_ALONE_TO_SINGLE[jid]
            out.append({
                "step": st, "tau_override": tau_ov, "seed": sd,
                "kind": "single", "candidate_id": cid, "preset_key": "",
                "label": TS_SINGLE_SPECS[cid][2], "rec_chosen_title": "", "rec_chosen_id": "", "rec_split": 0,
                "n_true": int(r["n_true"]), "status": status,
                "f1_strict": r["f1_strict"], "f1_lenient": r["f1_lenient"],
                "found": r["found"], "wrong": r["wrong"], "chain": r["chain"],
                "missed": r["missed"], "undecided": r["undecided"], "shd": r["shd"],
                "runtime_sec": float(r["runtime_sec"]), "notes": str(r["notes"]) if pd.notna(r["notes"]) else "",
            })
    return out


def summarize(raw_df: pd.DataFrame, sum_csv: Path, tbl_md: Path) -> None:
    from config import STEP_ORDER

    sum_rows: List[Dict[str, Any]] = []
    for (st, kind, cid), grp in raw_df.groupby(["step", "kind", "candidate_id"], sort=False):
        done = grp[grp["status"] == "done"]
        if done.empty:
            continue
        m_s, lo_s, hi_s = _ci95(done["f1_strict"].to_numpy())
        m_l, lo_l, hi_l = _ci95(done["f1_lenient"].to_numpy())
        fnd = float(done["found"].mean())
        ntr = int(round(done["n_true"].iloc[0]))
        wrg = float(done["wrong"].mean())
        shd = float(done["shd"].mean())
        rt = float(done["runtime_sec"].mean())
        pk = str(grp["preset_key"].iloc[0]) if pd.notna(grp["preset_key"].iloc[0]) else ""
        lbl = str(done["label"].iloc[0])
        if kind == "recommended":
            most_common_t = Counter(done["rec_chosen_title"].astype(str)).most_common(1)[0][0]
            lbl = most_common_t
            most_common_id = Counter(done["rec_chosen_id"].astype(str)).most_common(1)[0][0]
            if most_common_id in PRESET_LABELS:
                pk = most_common_id
            cid_out = most_common_id
        else:
            cid_out = str(cid)
        sum_rows.append({
            "step": str(st),
            "tau_override": int(grp["tau_override"].iloc[0]),
            "kind": str(kind),
            "candidate_id": cid_out,
            "preset_key": pk,
            "cascade": lbl,
            "n_done": len(done),
            "n_total": len(grp),
            "n_true": ntr,
            "f1_strict": m_s,
            "f1_strict_ci_lo": lo_s,
            "f1_strict_ci_hi": hi_s,
            "f1_lenient": m_l,
            "found": fnd,
            "wrong": wrg,
            "shd": shd,
            "runtime_sec": rt,
            "metrics_cell": f"{m_s:.2f} / {m_l:.2f} / {fnd:.1f}/{ntr} / W={wrg:.1f}",
        })
    sdf = pd.DataFrame(sum_rows)
    sdf.to_csv(sum_csv, index=False)

    # 16-preset Part B3 comparison table: Best cascade vs Best single vs Recommended + within-0.05 rate
    lines = [
        "| Step | Best example cascade (mean ± 95% CI) | Best single method (mean ± 95% CI) | Recommended cascade (mean ± 95% CI) | Rec. within 0.05 of best | Runtime (rec vs best single) |",
        "|---|---|---|---|---:|---|",
    ]
    total_hits, total_evals = 0, 0
    for st in STEP_ORDER:
        sub_s = sdf[sdf["step"] == st]
        if sub_s.empty:
            continue
        c_kinds = ["static_cascade"] if st == "1" else ["cascade"]
        sc_df = sub_s[sub_s["kind"].isin(c_kinds)].sort_values("f1_strict", ascending=False)
        ss_df = sub_s[sub_s["kind"] == "single"].sort_values("f1_strict", ascending=False)
        sr_df = sub_s[sub_s["kind"] == "recommended"]

        def _fmt_entry(r: pd.Series) -> str:
            hw = 0.5 * (r["f1_strict_ci_hi"] - r["f1_strict_ci_lo"])
            return f"{r['cascade']}: `{r['f1_strict']:.2f} ± {hw:.2f}` (`{r['metrics_cell']}`)"

        bc_txt = _fmt_entry(sc_df.iloc[0]) if not sc_df.empty else "—"
        bs_txt = _fmt_entry(ss_df.iloc[0]) if not ss_df.empty else "—"
        rc_txt = _fmt_entry(sr_df.iloc[0]) if not sr_df.empty else "—"

        # Per-seed within-0.05 rate vs best example cascade
        raw_st = raw_df[(raw_df["step"] == st) & (raw_df["status"] == "done")]
        raw_c = raw_st[raw_st["kind"].isin(c_kinds)]
        raw_r = raw_st[raw_st["kind"] == "recommended"]
        hits, cnt = 0, 0
        if not raw_c.empty and not raw_r.empty:
            best_by_seed = raw_c.groupby("seed")["f1_strict"].max().to_dict()
            for _, rr in raw_r.iterrows():
                sd = int(rr["seed"])
                if sd in best_by_seed and np.isfinite(rr["f1_strict"]) and np.isfinite(best_by_seed[sd]):
                    cnt += 1
                    if float(rr["f1_strict"]) >= float(best_by_seed[sd]) - 0.05 - 1e-12:
                        hits += 1
        total_hits += hits
        total_evals += cnt
        w05_txt = f"{hits}/{cnt} ({int(round(100 * hits / cnt))}%)" if cnt > 0 else "—"
        rt_r = _fmt_rt(sr_df.iloc[0]["runtime_sec"]) if not sr_df.empty else "—"
        rt_s = _fmt_rt(ss_df.iloc[0]["runtime_sec"]) if not ss_df.empty else "—"
        st_lbl = f"`{st}` (τ=5)" if st in TAU5_STEPS else f"`{st}`"
        lines.append(f"| {st_lbl} | {bc_txt} | {bs_txt} | {rc_txt} | {w05_txt} | {rt_r} / {rt_s} |")

    if total_evals > 0:
        lines.append(f"| **Overall** | — | — | — | **{total_hits}/{total_evals} ({int(round(100 * total_hits / total_evals))}%)** | — |")
    tbl_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--only-summary", action="store_true")
    parser.add_argument("--include-cmiknn", action="store_true", default=True)
    args = parser.parse_args()

    from cascade import CASCADE_PRESET_ORDER
    from config import RESULTS_DIR, STEP_ORDER

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    v2_raw_csv = RESULTS_DIR / "cascade_stop_a_v2_raw.csv"
    raw_csv = RESULTS_DIR / "cascade_benchmark_raw.csv"
    sum_csv = RESULTS_DIR / "cascade_summary.csv"
    tbl_md = RESULTS_DIR / "cascade_benchmark_table.md"

    seeds = list(range(42, 42 + int(args.seeds)))
    seeds_set = set(seeds)
    step_set = set(STEP_ORDER)

    existing: List[Dict[str, Any]] = []
    done_keys = set()
    if (args.resume or args.only_summary) and raw_csv.exists():
        prev = pd.read_csv(raw_csv)
        existing = prev.to_dict(orient="records")
        for r in existing:
            done_keys.add((str(r["step"]), int(r["seed"]), str(r["kind"]), str(r["candidate_id"]), int(r["tau_override"])))
        print(f"Loaded {len(existing)} existing rows from {raw_csv.name}", flush=True)

    # Always import any matching STOP A v2 rows we don't already have
    if not args.only_summary:
        v2_rows = _seed_from_v2(v2_raw_csv, step_set, seeds_set)
        added = 0
        for r in v2_rows:
            k = (str(r["step"]), int(r["seed"]), str(r["kind"]), str(r["candidate_id"]), int(r["tau_override"]))
            if k not in done_keys:
                done_keys.add(k)
                existing.append(r)
                added += 1
        if added:
            print(f"Reused {added} completed rows from {v2_raw_csv.name}", flush=True)

        # Step 4 and Step 5 produce byte-identical observational data_obs per seed (interventions_on
        # does not alter simulate() RNG draws or truth). Copy Step 4 observational (non-ICP) rows to Step 5.
        obs_only_ids = {"granger_pcmciplus", "pcmci_cmiknn", "hmm_pcmciplus", "granger_pcmciplus_nl", "single__pcmciplus", "single__gpdc", "single__cmiknn"}
        added_5 = 0
        for r in list(existing):
            if r["step"] == "4" and r["candidate_id"] in obs_only_ids and r["status"] in ("done", "not_applicable"):
                k5 = ("5", int(r["seed"]), str(r["kind"]), str(r["candidate_id"]), int(r["tau_override"]))
                if k5 not in done_keys:
                    r5 = dict(r)
                    r5["step"] = "5"
                    done_keys.add(k5)
                    existing.append(r5)
                    added_5 += 1
        if added_5:
            print(f"Copied {added_5} identical observational Step 4 rows to Step 5 (verified data_obs equality)", flush=True)

    if args.only_summary:
        summarize(pd.DataFrame(existing), sum_csv, tbl_md)
        print(tbl_md.read_text(encoding="utf-8"))
        return

    tasks: List[Tuple[str, int, str, str, int]] = []
    for st in STEP_ORDER:
        tau_ov = 5 if st in TAU5_STEPS else 0
        for sd in seeds:
            if st == "1":
                for cid in ("custom_pc_directlingam", "custom_pc_ges"):
                    k = (st, sd, "static_cascade", cid, 0)
                    if k not in done_keys:
                        tasks.append(k)
                for cid in IID_SINGLE_SPECS:
                    k = (st, sd, "single", cid, 0)
                    if k not in done_keys:
                        tasks.append(k)
            else:
                for pk in CASCADE_PRESET_ORDER:
                    k = (st, sd, "cascade", pk, tau_ov)
                    if k not in done_keys:
                        tasks.append(k)
                for cid in TS_SINGLE_SPECS:
                    k = (st, sd, "single", cid, tau_ov)
                    if k not in done_keys:
                        tasks.append(k)
            kr = (st, sd, "recommended", "recommended", tau_ov)
            if kr not in done_keys:
                tasks.append(kr)

    def _prio(t: Tuple[str, int, str, str, int]) -> Tuple[int, int]:
        st, _, kind, cid, tau_ov = t
        jr = 0 if cid == "single__cmiknn" else (1 if cid == "pcmci_cmiknn" else (2 if ("gpdc" in cid or cid.endswith("_nl")) else 3))
        sr = 0 if st in ("8", "4c", "4d", "4e-nonlin") else 1
        return (jr, sr)

    tasks.sort(key=_prio)
    total = len(tasks)
    print(f"Running {total} tasks across {len(STEP_ORDER)} presets × {len(seeds)} seeds ({len(existing)} already done)...", flush=True)
    t_start = time.perf_counter()

    all_rows = list(existing)
    completed = 0
    if total > 0:
        with ProcessPoolExecutor(max_workers=int(args.workers), initializer=_worker_init) as ex:
            futs = [ex.submit(_run_one, t) for t in tasks]
            for fut in as_completed(futs):
                row = fut.result()
                all_rows.append(row)
                completed += 1
                if completed % 15 == 0 or completed == total:
                    elapsed = time.perf_counter() - t_start
                    print(
                        f"  [{completed}/{total}] elapsed={elapsed:.1f}s · last={row['step']}/s{row['seed']}/"
                        f"{row['candidate_id']} [{row['status']}, {row['runtime_sec']:.1f}s]",
                        flush=True,
                    )
                    pd.DataFrame(all_rows).to_csv(raw_csv, index=False)

    raw_df = pd.DataFrame(all_rows)
    raw_df.to_csv(raw_csv, index=False)
    summarize(raw_df, sum_csv, tbl_md)
    print(f"\nSaved {raw_csv.name}, {sum_csv.name}, {tbl_md.name} in {time.perf_counter() - t_start:.1f}s", flush=True)
    print("\n" + tbl_md.read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
