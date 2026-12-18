"""STOP A v2 benchmark: 5 example cascades vs last method alone, with Split ON & OFF,
untested pass-through, strict HMM gate, tau_max = 5 on 4d & 8 (fixed VAR(5) Granger),
and Cascade 4 (HMM -> PCMCI+) reruns on event steps (5, 7, 2+regimes).

Reuses unchanged standalone `alone` rows on (2, 4, 4e-nonlin, 2+regimes, 4+regimes)
from v1 `results/cascade_stop_a_raw.csv` (never reusing 4d/8, which rerun at tau_max=5).

Usage:
    python run_cascade_stop_a.py
    python run_cascade_stop_a.py --workers 6 --seeds 20 --resume
"""
from __future__ import annotations

import os
import tempfile

# Pin BLAS / Numba threads and keep short Numba cache path (< Windows MAX_PATH)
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

# (step_label, base_step, switch_overrides, sim_kwargs, tau_override, group_tag)
# group_tag: "core" (all 5 cascades, split ON/OFF), "icp_bonus" (sindy_icp ON/OFF), "hmm_event" (hmm_pcmciplus)
STEP_SPECS: List[Tuple[str, str, Dict[str, Any], Dict[str, Any], Optional[int], str]] = [
    ("2", "2", {}, {}, None, "core"),
    ("4", "4", {}, {}, None, "core"),
    ("4d", "4d", {}, {}, 5, "core"),
    ("4e-nonlin", "4e-nonlin", {}, {}, None, "core"),
    ("8", "8", {}, {}, 5, "core"),
    # Bonus ICP regime variants (same as v1, now split ON/OFF + untested pass-through)
    ("2+regimes", "2", {"regime_changes": True}, {}, None, "icp_bonus"),
    ("4+regimes", "4", {"regime_changes": True}, {}, None, "icp_bonus"),
    # Event-step reruns for Cascade 4 (HMM regimes -> PCMCI+)
    ("5", "5", {}, {}, None, "hmm_event"),
    ("5+step_Tref", "5", {}, {"additive_steps": {"T_ref": [2500, 1.0]}}, None, "hmm_event"),
    ("5+step_vref", "5", {}, {"additive_steps": {"v_ref": [2500, 1.0]}}, None, "hmm_event"),
    ("7", "7", {}, {}, None, "hmm_event"),
    ("7+wear", "7", {}, {"fault": {"type": "roller_wear", "onset": 2500, "value": 0.35}}, None, "hmm_event"),
    ("7+bias", "7", {}, {"fault": {"type": "sensor_bias", "onset": 2500, "value": 0.30}}, None, "hmm_event"),
    ("2+regimes", "2", {"regime_changes": True}, {}, None, "hmm_event"),
]

ALONE_KEY_FOR_PRESET: Dict[str, str] = {
    "granger_pcmciplus": "alone__pcmciplus",
    "hmm_pcmciplus": "alone__pcmciplus",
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
    "alone__pcmciplus": "PCMCI+ (α=0.05)",
    "alone__icp": "ICP (α=0.05)",
    "alone__cmiknn": "PCMCI-nl CMIknn (N=300)",
    "alone__gpdc": "PCMCI-nl GPDC (N=500)",
}

ALONE_SOURCE_PRESET: Dict[str, str] = {
    "alone__pcmciplus": "granger_pcmciplus",
    "alone__icp": "sindy_icp",
    "alone__cmiknn": "pcmci_cmiknn",
    "alone__gpdc": "granger_pcmciplus_nl",
}

REUSABLE_V1_ALONE_STEPS = {"2", "4", "4e-nonlin", "2+regimes", "4+regimes"}


def _worker_init() -> None:
    import os as _os
    import tempfile as _tf
    for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
        _os.environ[_k] = "1"
    _os.environ["NUMBA_CACHE_DIR"] = _os.path.join(_tf.gettempdir(), "nb_c")


def _run_one_job(task: Tuple[str, str, str, str, Optional[int], int, str, str, int]) -> Dict[str, Any]:
    """Execute one (step, tau_ov, seed, job_kind, job_id, split_flag) task."""
    step_label, base_step, extra_json, sim_kw_json, tau_ov, seed, job_kind, job_id, split_int = task
    import json as _json
    import sys as _sys
    import time as _time
    from pathlib import Path as _Path

    root = str(_Path(__file__).resolve().parent)
    if root not in _sys.path:
        _sys.path.insert(0, root)

    from cascade import (
        _build_stage_cfg_override,
        apply_uniform_tau_to_config,
        default_cascade_config,
        run_cascade,
        stages_from_config,
    )
    from config import SimSwitches, get_preset_switches
    from methods.runner import run_method
    from scoring import score_graph
    from simulate import simulate

    sw_d = get_preset_switches(base_step).to_dict()
    sw_d.update(_json.loads(extra_json))
    sw_d["seed"] = int(seed)
    sim_kw = _json.loads(sim_kw_json)
    if "additive_steps" in sim_kw:
        sim_kw["additive_steps"] = {k: (int(v[0]), float(v[1])) for k, v in sim_kw["additive_steps"].items()}
    sim_res = simulate(SimSwitches(**sw_d), **sim_kw)
    truth = sim_res.truth
    n_true = int(truth.submatrix_observed(truth.direct_adj).sum())

    row: Dict[str, Any] = {
        "step_label": step_label,
        "base_step": base_step,
        "tau_override": int(tau_ov) if tau_ov is not None else 0,
        "seed": int(seed),
        "job_kind": job_kind,
        "job_id": job_id,
        "split_data": int(split_int),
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
        "hmm_kept_rows": float("nan"),
        "hmm_chosen_k": float("nan"),
        "hmm_max_diff_sd": float("nan"),
        "lost_by_stage_json": "{}",
        "untested_by_stage_json": "{}",
        "tkru_by_stage_json": "{}",
        "notes": "",
    }

    try:
        if job_kind == "cascade":
            cfg = default_cascade_config(preset_key=job_id)
            if tau_ov is not None:
                cfg = apply_uniform_tau_to_config(cfg, int(tau_ov))
            sts = stages_from_config(cfg)
            res = run_cascade(
                sim_res,
                sts,
                name=cfg["name"],
                split_data=bool(split_int),
                has_truth=True,
                include_comparison=False,
            )
            row["status"] = res.status
            row["runtime_sec"] = float(res.total_runtime_sec)
            row["notes"] = res.notes
            lost_map: Dict[str, List[str]] = {}
            unt_map: Dict[str, List[str]] = {}
            tkru_map: Dict[str, List[int]] = {}
            for o in res.stage_outcomes:
                lbl = f"S{o.stage_idx}:{o.stage.method}"
                if o.stage.filter_type == "time" and o.time_filter_info:
                    tfi = o.time_filter_info
                    row["hmm_kept_rows"] = float(o.n_samples_used)
                    if "chosen_k" in tfi:
                        row["hmm_chosen_k"] = float(tfi["chosen_k"])
                    if "max_mean_diff_sd" in tfi:
                        row["hmm_max_diff_sd"] = float(tfi["max_mean_diff_sd"])
                elif o.stage.filter_type == "links" and o.status == "done":
                    lost_map[lbl] = list(o.true_links_lost)
                    unt_map[lbl] = sorted(o.untested_edges.keys())
                    tkru_map[lbl] = [
                        int(o.tested_pairs),
                        int(o.kept_pairs),
                        int(o.rejected_pairs),
                        int(o.untested_pairs),
                    ]
            row["lost_by_stage_json"] = _json.dumps(lost_map)
            row["untested_by_stage_json"] = _json.dumps(unt_map)
            row["tkru_by_stage_json"] = _json.dumps(tkru_map)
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
            if tau_ov is not None:
                cfg = apply_uniform_tau_to_config(cfg, int(tau_ov))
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


def _fmt_rt(sec: float) -> str:
    if not np.isfinite(sec):
        return "—"
    if sec < 60.0:
        return f"{sec:.2f}s" if sec < 10.0 else f"{sec:.1f}s"
    return f"{sec / 60.0:.2f}m"


def _fmt_not_run(sub: pd.DataFrame) -> str:
    if sub.empty:
        return "—"
    note = str(sub["notes"].iloc[0]).lower()
    if "no distinct regime" in note:
        return "not run (no distinct regime)"
    if "regime" in note:
        return "not run (no regimes)"
    return f"not run ({sub['status'].iloc[0]})"


def _summarize_lost_and_untested(df_done: pd.DataFrame) -> Tuple[str, str]:
    if df_done.empty:
        return "—", "—"
    n = len(df_done)
    st_order: List[str] = []
    lost_cnt: Dict[str, int] = defaultdict(int)
    lost_edges: Dict[str, Counter] = defaultdict(Counter)
    unt_cnt: Dict[str, int] = defaultdict(int)
    unt_edges: Dict[str, Counter] = defaultdict(Counter)
    for l_raw, u_raw in zip(df_done["lost_by_stage_json"], df_done["untested_by_stage_json"]):
        ld = json.loads(l_raw) if isinstance(l_raw, str) else {}
        ud = json.loads(u_raw) if isinstance(u_raw, str) else {}
        for st_lbl in list(ld.keys()) + list(ud.keys()):
            if st_lbl not in st_order:
                st_order.append(st_lbl)
        for st_lbl, edges in ld.items():
            lost_cnt[st_lbl] += len(edges)
            for e in edges:
                lost_edges[st_lbl][e] += 1
        for st_lbl, edges in ud.items():
            unt_cnt[st_lbl] += len(edges)
            for e in edges:
                unt_edges[st_lbl][e] += 1
    l_parts, u_parts = [], []
    for st_lbl in st_order:
        ml = lost_cnt[st_lbl] / n
        if ml == 0:
            l_parts.append(f"{st_lbl}: 0.0")
        else:
            top = ", ".join(f"{e.replace(' → ', '→')} {int(round(100 * c / n))}%" for e, c in lost_edges[st_lbl].most_common(2))
            l_parts.append(f"{st_lbl}: {ml:.1f} ({top})")
        mu = unt_cnt[st_lbl] / n
        if mu > 0:
            top_u = ", ".join(f"{e.replace(' → ', '→')} {int(round(100 * c / n))}%" for e, c in unt_edges[st_lbl].most_common(2))
            u_parts.append(f"{st_lbl}: {mu:.1f} ({top_u})")
    return (" | ".join(l_parts) or "—"), (" | ".join(u_parts) or "0")


def summarize(raw_df: pd.DataFrame, out_csv: Path, out_md: Path, out_ev_md: Path) -> None:
    from cascade import CASCADE_PRESET_ORDER

    rows: List[Dict[str, Any]] = []
    seen_pairs = set()
    for step_label, _, _, _, tau_ov, g_tag in STEP_SPECS:
        if g_tag == "hmm_event":
            continue
        presets_here = ["sindy_icp"] if g_tag == "icp_bonus" else list(CASCADE_PRESET_ORDER)
        for pk in presets_here:
            if (step_label, pk) in seen_pairs:
                continue
            seen_pairs.add((step_label, pk))
            ak = ALONE_KEY_FOR_PRESET[pk]
            sub_on = raw_df[(raw_df["step_label"] == step_label) & (raw_df["job_kind"] == "cascade") & (raw_df["job_id"] == pk) & (raw_df["split_data"] == 1)]
            sub_off = raw_df[(raw_df["step_label"] == step_label) & (raw_df["job_kind"] == "cascade") & (raw_df["job_id"] == pk) & (raw_df["split_data"] == 0)]
            sub_a = raw_df[(raw_df["step_label"] == step_label) & (raw_df["job_kind"] == "alone") & (raw_df["job_id"] == ak)]
            # HMM -> PCMCI+ has only 1 links stage (split ON == OFF identically)
            if pk == "hmm_pcmciplus" and sub_off.empty and not sub_on.empty:
                sub_off = sub_on

            if sub_on.empty and sub_off.empty and sub_a.empty:
                continue
            d_on = sub_on[sub_on["status"] == "done"]
            d_off = sub_off[sub_off["status"] == "done"]
            d_a = sub_a[sub_a["status"] == "done"]
            f1_on = float(d_on["f1_strict"].mean()) if not d_on.empty else float("nan")
            f1_off = float(d_off["f1_strict"].mean()) if not d_off.empty else float("nan")
            f1_a = float(d_a["f1_strict"].mean()) if not d_a.empty else float("nan")
            rt_on = float(d_on["runtime_sec"].mean()) if not d_on.empty else float("nan")
            rt_off = float(d_off["runtime_sec"].mean()) if not d_off.empty else float("nan")
            rt_a = float(d_a["runtime_sec"].mean()) if not d_a.empty else float("nan")
            lost_on, unt_on = _summarize_lost_and_untested(d_on)
            lost_off, unt_off = _summarize_lost_and_untested(d_off)

            rows.append({
                "step": step_label,
                "tau_override": int(tau_ov) if tau_ov is not None else 0,
                "is_bonus": g_tag == "icp_bonus",
                "preset_key": pk,
                "cascade": PRESET_SHORT_NAME[pk],
                "last_method": ALONE_LABEL[ak] + (f", τ={tau_ov}" if tau_ov else ""),
                "n_done_on": len(d_on),
                "n_done_off": len(d_off),
                "n_done_alone": len(d_a),
                "f1s_on": f1_on,
                "f1s_off": f1_off,
                "f1s_alone": f1_a,
                "casc_f1s": f1_on,  # compatibility with lookup_saved_benchmark_score
                "delta_on_vs_alone": (f1_on - f1_a) if (np.isfinite(f1_on) and np.isfinite(f1_a)) else float("nan"),
                "delta_off_vs_alone": (f1_off - f1_a) if (np.isfinite(f1_off) and np.isfinite(f1_a)) else float("nan"),
                "delta_on_minus_off": (f1_on - f1_off) if (np.isfinite(f1_on) and np.isfinite(f1_off)) else float("nan"),
                "rt_on_s": rt_on,
                "rt_off_s": rt_off,
                "rt_alone_s": rt_a,
                "casc_rt_s": rt_on,
                "speedup_on": (rt_a / rt_on) if (np.isfinite(rt_a) and np.isfinite(rt_on) and rt_on > 0) else float("nan"),
                "metrics_on": _fmt_metric_cell(d_on) if not d_on.empty else _fmt_not_run(sub_on),
                "metrics_off": _fmt_metric_cell(d_off) if not d_off.empty else _fmt_not_run(sub_off),
                "metrics_alone": _fmt_metric_cell(d_a) if not d_a.empty else _fmt_not_run(sub_a),
                "casc_metrics": _fmt_metric_cell(d_on) if not d_on.empty else _fmt_not_run(sub_on),
                "lost_on": lost_on,
                "untested_on": unt_on,
                "lost_off": lost_off,
                "untested_off": unt_off,
            })

    sum_df = pd.DataFrame(rows)
    sum_df.to_csv(out_csv, index=False)

    lines = [
        "| Step | Cascade | Split ON (F1s/F1l/Rec/W) | Split OFF (F1s/F1l/Rec/W) | Last alone (F1s/F1l/Rec/W) | Δ(ON−OFF) | Runtime (ON / OFF / alone) | Speedup (ON) | True lost / Untested (Split ON) |",
        "|---|---|---|---|---|---:|---|---:|---|",
    ]
    for _, r in sum_df.iterrows():
        st_s = f"`{r['step']}`" + (f" (τ={r['tau_override']})" if r["tau_override"] else "") + (" *" if r["is_bonus"] else "")
        d_oo = f"{r['delta_on_minus_off']:+.2f}" if np.isfinite(r["delta_on_minus_off"]) else "—"
        sp_s = f"{r['speedup_on']:.2f}×" if np.isfinite(r["speedup_on"]) else "—"
        rt_s = f"{_fmt_rt(r['rt_on_s'])} / {_fmt_rt(r['rt_off_s'])} / {_fmt_rt(r['rt_alone_s'])}"
        lu_s = f"lost: {r['lost_on']}"
        if r["untested_on"] not in ("0", "—"):
            lu_s += f" · untested: {r['untested_on']}"
        m_off_s = "`same (1 link st.)`" if r["preset_key"] == "hmm_pcmciplus" else f"`{r['metrics_off']}`"
        lines.append(
            f"| {st_s} | {r['cascade']} | `{r['metrics_on']}` | {m_off_s} | `{r['metrics_alone']}` | {d_oo} | {rt_s} | {sp_s} | {lu_s} |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Event-step table for Cascade 4 (HMM regimes -> PCMCI+)
    ev_lines = [
        "| Step / Event | Done / 20 | Mean K (BIC) | Max Δμ (SD) | Mean rows kept | Cascade 4: HMM → PCMCI+ | PCMCI+ alone (α=0.05, τ=3) | ΔF1s | Runtime (casc / alone) |",
        "|---|---:|---:|---:|---:|---|---|---:|---|",
    ]
    for step_label, _, _, _, _, g_tag in STEP_SPECS:
        if g_tag != "hmm_event":
            continue
        sub_c = raw_df[(raw_df["step_label"] == step_label) & (raw_df["job_kind"] == "cascade") & (raw_df["job_id"] == "hmm_pcmciplus") & (raw_df["split_data"] == 1)]
        sub_a = raw_df[(raw_df["step_label"] == step_label) & (raw_df["job_kind"] == "alone") & (raw_df["job_id"] == "alone__pcmciplus")]
        if sub_c.empty:
            continue
        dc = sub_c[sub_c["status"] == "done"]
        da = sub_a[sub_a["status"] == "done"]
        mk = sub_c["hmm_chosen_k"].mean()
        md = sub_c["hmm_max_diff_sd"].mean()
        mr = dc["hmm_kept_rows"].mean() if not dc.empty else 0.0
        f1c = dc["f1_strict"].mean() if not dc.empty else float("nan")
        f1a = da["f1_strict"].mean() if not da.empty else float("nan")
        df1 = f"{f1c - f1a:+.2f}" if (np.isfinite(f1c) and np.isfinite(f1a)) else "—"
        cm = _fmt_metric_cell(dc) if not dc.empty else _fmt_not_run(sub_c)
        am = _fmt_metric_cell(da) if not da.empty else _fmt_not_run(sub_a)
        ev_lines.append(
            f"| `{step_label}` | {len(dc)}/{len(sub_c)} | {mk:.1f} | {md:.2f} | {mr:.0f} / 5000 | `{cm}` | `{am}` | {df1} | {_fmt_rt(dc['runtime_sec'].mean() if not dc.empty else float('nan'))} / {_fmt_rt(da['runtime_sec'].mean() if not da.empty else float('nan'))} |"
        )
    out_ev_md.write_text("\n".join(ev_lines) + "\n", encoding="utf-8")


def _load_v1_reusable_alone(v1_csv: Path, seeds_set: set[int]) -> List[Dict[str, Any]]:
    if not v1_csv.exists():
        return []
    df = pd.read_csv(v1_csv)
    keep = df[
        (df["job_kind"] == "alone")
        & (df["step_label"].astype(str).isin(REUSABLE_V1_ALONE_STEPS))
        & (df["seed"].astype(int).isin(seeds_set))
        & (df["status"].isin(["done", "not_applicable"]))
    ]
    out: List[Dict[str, Any]] = []
    for _, r in keep.iterrows():
        out.append({
            "step_label": str(r["step_label"]),
            "base_step": str(r["base_step"]),
            "tau_override": 0,
            "seed": int(r["seed"]),
            "job_kind": "alone",
            "job_id": str(r["job_id"]),
            "split_data": 0,
            "n_true": int(r["n_true"]),
            "status": str(r["status"]),
            "f1_strict": float(r["f1_strict"]) if pd.notna(r["f1_strict"]) else float("nan"),
            "f1_lenient": float(r["f1_lenient"]) if pd.notna(r["f1_lenient"]) else float("nan"),
            "found": float(r["found"]) if pd.notna(r["found"]) else float("nan"),
            "wrong": float(r["wrong"]) if pd.notna(r["wrong"]) else float("nan"),
            "chain": float(r["chain"]) if pd.notna(r["chain"]) else float("nan"),
            "missed": float(r["missed"]) if pd.notna(r["missed"]) else float("nan"),
            "undecided": float(r["undecided"]) if pd.notna(r["undecided"]) else float("nan"),
            "shd": float(r["shd"]) if pd.notna(r["shd"]) else float("nan"),
            "runtime_sec": float(r["runtime_sec"]),
            "hmm_kept_rows": float("nan"),
            "hmm_chosen_k": float("nan"),
            "hmm_max_diff_sd": float("nan"),
            "lost_by_stage_json": "{}",
            "untested_by_stage_json": "{}",
            "tkru_by_stage_json": "{}",
            "notes": str(r["notes"]) if pd.notna(r["notes"]) else "",
        })
    return out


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
    v1_raw_csv = RESULTS_DIR / "cascade_stop_a_raw.csv"
    raw_csv = RESULTS_DIR / "cascade_stop_a_v2_raw.csv"
    sum_csv = RESULTS_DIR / "cascade_stop_a_v2_summary.csv"
    sum_md = RESULTS_DIR / "cascade_stop_a_v2_table.md"
    ev_md = RESULTS_DIR / "cascade_stop_a_v2_events_table.md"
    compat_sum_csv = RESULTS_DIR / "cascade_stop_a_summary.csv"

    seeds = list(range(42, 42 + int(args.seeds)))
    seeds_set = set(seeds)

    existing_rows: List[Dict[str, Any]] = []
    done_keys = set()
    if (args.resume or args.only_summary) and raw_csv.exists():
        prev = pd.read_csv(raw_csv)
        existing_rows = prev.to_dict(orient="records")
        for r in existing_rows:
            done_keys.add((str(r["step_label"]), int(r["tau_override"]), int(r["seed"]), str(r["job_kind"]), str(r["job_id"]), int(r["split_data"])))
        print(f"Loaded {len(existing_rows)} existing rows from {raw_csv.name}", flush=True)
    else:
        reused = _load_v1_reusable_alone(v1_raw_csv, seeds_set)
        for r in reused:
            k = (str(r["step_label"]), int(r["tau_override"]), int(r["seed"]), str(r["job_kind"]), str(r["job_id"]), int(r["split_data"]))
            if k not in done_keys:
                done_keys.add(k)
                existing_rows.append(r)
        if reused:
            print(f"Seeded {len(existing_rows)} unchanged v1 standalone rows from {v1_raw_csv.name}", flush=True)

    if args.only_summary:
        summarize(pd.DataFrame(existing_rows), sum_csv, sum_md, ev_md)
        pd.read_csv(sum_csv).to_csv(compat_sum_csv, index=False)
        print(sum_md.read_text(encoding="utf-8"))
        print(ev_md.read_text(encoding="utf-8"))
        return

    tasks: List[Tuple[str, str, str, str, Optional[int], int, str, str, int]] = []
    queued_keys = set(done_keys)

    def _enqueue(step_l: str, base_s: str, ex_j: str, sk_j: str, tau_ov: Optional[int], sd: int, jk: str, jid: str, sp: int) -> None:
        key = (step_l, int(tau_ov) if tau_ov is not None else 0, int(sd), jk, jid, int(sp))
        if key not in queued_keys:
            queued_keys.add(key)
            tasks.append((step_l, base_s, ex_j, sk_j, tau_ov, int(sd), jk, jid, int(sp)))

    for step_label, base_step, extra, sim_kw, tau_ov, g_tag in STEP_SPECS:
        ex_j = json.dumps(extra, sort_keys=True)
        sk_j = json.dumps(sim_kw, sort_keys=True)
        if g_tag == "core":
            presets_here = list(CASCADE_PRESET_ORDER)
            alones_here = sorted({ALONE_KEY_FOR_PRESET[pk] for pk in presets_here})
            for sd in seeds:
                for ak in alones_here:
                    _enqueue(step_label, base_step, ex_j, sk_j, tau_ov, sd, "alone", ak, 0)
                for pk in presets_here:
                    _enqueue(step_label, base_step, ex_j, sk_j, tau_ov, sd, "cascade", pk, 1)
                    if pk != "hmm_pcmciplus":  # 1 links stage -> split ON == OFF identically
                        _enqueue(step_label, base_step, ex_j, sk_j, tau_ov, sd, "cascade", pk, 0)
        elif g_tag == "icp_bonus":
            for sd in seeds:
                _enqueue(step_label, base_step, ex_j, sk_j, tau_ov, sd, "alone", "alone__icp", 0)
                _enqueue(step_label, base_step, ex_j, sk_j, tau_ov, sd, "cascade", "sindy_icp", 1)
                _enqueue(step_label, base_step, ex_j, sk_j, tau_ov, sd, "cascade", "sindy_icp", 0)
        elif g_tag == "hmm_event":
            for sd in seeds:
                _enqueue(step_label, base_step, ex_j, sk_j, tau_ov, sd, "alone", "alone__pcmciplus", 0)
                _enqueue(step_label, base_step, ex_j, sk_j, tau_ov, sd, "cascade", "hmm_pcmciplus", 1)

    # Slowest-first global priority for optimal load balancing across workers
    def _prio(t: Tuple[str, str, str, str, Optional[int], int, str, str, int]) -> Tuple[int, int, int]:
        step_l, _, _, _, tau_ov, _, jk, jid, sp = t
        is_t5 = 0 if (tau_ov and tau_ov >= 5) else 1
        sr = {"8": 0, "4d": 1, "4e-nonlin": 2, "4": 3, "2": 4}.get(step_l, 5)
        jr = (
            0 if ("cmiknn" in jid and jk == "alone")
            else 1 if "cmiknn" in jid
            else 2 if ("gpdc" in jid or jid.endswith("_nl"))
            else 3 if "hmm" in jid
            else 4
        )
        return (jr, is_t5, sr)

    tasks.sort(key=_prio)
    total = len(tasks)
    print(f"Running {total} tasks with {args.workers} workers ({len(seeds)} seeds; {len(existing_rows)} already done)...", flush=True)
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
                if completed % 10 == 0 or completed == total:
                    elapsed = time.perf_counter() - t_start
                    print(
                        f"  [{completed}/{total}] elapsed={elapsed:.1f}s · last={row['step_label']}/s{row['seed']}/"
                        f"{row['job_id']}(sp={row['split_data']}) [{row['status']}, {row['runtime_sec']:.1f}s]",
                        flush=True,
                    )
                    pd.DataFrame(all_rows).to_csv(raw_csv, index=False)

    raw_df = pd.DataFrame(all_rows)
    raw_df.to_csv(raw_csv, index=False)
    summarize(raw_df, sum_csv, sum_md, ev_md)
    pd.read_csv(sum_csv).to_csv(compat_sum_csv, index=False)
    print(f"\nSaved {raw_csv.name}, {sum_csv.name}, {sum_md.name}, {ev_md.name} in {time.perf_counter() - t_start:.1f}s", flush=True)
    print("\n" + sum_md.read_text(encoding="utf-8"), flush=True)
    print("\n" + ev_md.read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
