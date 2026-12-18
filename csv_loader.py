"""Real-data CSV workspace loader, data-quality checks, truth/intervention parsers,
and calm-window-calibrated CSV Event Study (Part E).

Safeguards for CSV Event Study:
  - Excludes calm windows within one full window length (before_win + after_end) of any logged change.
  - Drops any event that has another logged change inside its before/after window.
  - Uses identical window lengths for events and calm windows.
  - Requires at least 5 usable events per intervened variable; otherwise reports
    'not enough events' for that variable instead of a result.
  - Reports exact counts of usable events and calm windows used.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from config import DATA_DIR, EXAMPLES_DIR, METHOD_CONFIG, SimSwitches, get_preset_switches
from methods import MethodResult
from methods.event_study import _window_shift
from simulate import SimResult, simulate
from truth import TrueGraphResult


def list_data_csv_files(data_dir: Path = DATA_DIR) -> List[Path]:
    """List primary data CSV files under data/ (skipping *_truth*.csv & *_interventions.csv)."""
    if not data_dir.exists():
        return []
    out: List[Path] = []
    for p in sorted(data_dir.rglob("*.csv")):
        low = p.name.lower()
        if any(tag in low for tag in ("_truth", "_edges", "_interventions", "_matrix")):
            continue
        out.append(p)
    return out


def find_companion_files(data_csv: Path) -> Dict[str, Optional[Path]]:
    """Look for matching *_truth_matrix.csv, *_truth_edges.csv, or *_interventions.csv next to data_csv."""
    stem = data_csv.stem
    parent = data_csv.parent
    truth_cand = None
    for suf in ("_truth_edges.csv", "_truth_matrix.csv", "_truth.csv"):
        p = parent / f"{stem}{suf}"
        if p.is_file():
            truth_cand = p
            break
    interv_cand = None
    for suf in ("_interventions.csv", "_events.csv"):
        p = parent / f"{stem}{suf}"
        if p.is_file():
            interv_cand = p
            break
    return {"truth": truth_cand, "interventions": interv_cand}


def inspect_csv_dataframe(
    df_raw: pd.DataFrame,
    time_col: Optional[str] = None,
    selected_vars: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Run data-quality checks before accepting a CSV dataset."""
    cols = list(df_raw.columns)
    cand_cols = [c for c in cols if c != time_col]

    numeric_cols: List[str] = []
    non_numeric_cols: List[str] = []
    for c in cand_cols:
        coerced = pd.to_numeric(df_raw[c], errors="coerce")
        valid_ratio = float(coerced.notna().mean()) if len(df_raw) > 0 else 0.0
        if pd.api.types.is_numeric_dtype(df_raw[c]) or valid_ratio >= 0.80:
            numeric_cols.append(c)
        else:
            non_numeric_cols.append(c)

    vars_to_check = (
        [c for c in selected_vars if c in numeric_cols]
        if selected_vars is not None
        else list(numeric_cols)
    )

    missing_per_col: Dict[str, int] = {}
    constant_cols: List[str] = []
    for c in vars_to_check:
        s = pd.to_numeric(df_raw[c], errors="coerce")
        n_na = int(s.isna().sum())
        if n_na > 0:
            missing_per_col[c] = n_na
        s_valid = s.dropna()
        if len(s_valid) <= 1 or float(s_valid.std(ddof=0)) < 1e-12:
            constant_cols.append(c)

    total_rows_with_na = (
        int(df_raw[vars_to_check].apply(pd.to_numeric, errors="coerce").isna().any(axis=1).sum())
        if vars_to_check
        else 0
    )

    warnings_list: List[str] = []
    if non_numeric_cols:
        warnings_list.append(f"Non-numeric columns ignored: {', '.join(non_numeric_cols)}.")
    if constant_cols:
        warnings_list.append(f"Constant (zero-variance) columns will be dropped: {', '.join(constant_cols)}.")
    if total_rows_with_na > 0:
        warnings_list.append(
            f"Missing values detected in {total_rows_with_na} row(s) "
            f"({', '.join(f'{k}: {v}' for k, v in missing_per_col.items())}). Choose drop or forward-fill."
        )

    # Sampling-rate and strictly-increasing check on time_col
    sampling_info: Dict[str, Any] = {"has_time": time_col is not None}
    non_increasing_time_rows = 0
    if time_col is not None and time_col in df_raw.columns:
        t_raw = df_raw[time_col]
        t_num = pd.to_numeric(t_raw, errors="coerce")
        if t_num.notna().mean() >= 0.95:
            t_vals = t_num.to_numpy(dtype=float)
            diffs = np.diff(t_num.dropna().to_numpy(dtype=float))
            sampling_info["time_kind"] = "numeric"
        else:
            t_dt = pd.to_datetime(t_raw, errors="coerce")
            if t_dt.notna().mean() >= 0.95:
                t_vals = np.where(t_dt.notna(), t_dt.astype("int64").to_numpy(dtype=float) / 1e9, np.nan)
                diffs = np.diff(t_dt.dropna().astype("int64").to_numpy(dtype=float)) / 1e9
                sampling_info["time_kind"] = "datetime"
            else:
                t_vals = np.array([], dtype=float)
                diffs = np.array([], dtype=float)
                sampling_info["time_kind"] = "unparseable"
                warnings_list.append(f"Time column '{time_col}' could not be parsed cleanly as numeric or datetime.")

        if len(t_vals) > 0:
            max_t = -np.inf
            for tv in t_vals:
                if not np.isfinite(tv) or tv <= max_t:
                    non_increasing_time_rows += 1
                else:
                    max_t = tv

        if len(diffs) > 0:
            pos_diffs = diffs[diffs > 0]
            med_dt = float(np.median(pos_diffs)) if len(pos_diffs) > 0 else 0.0
            min_dt = float(np.min(diffs))
            max_dt = float(np.max(diffs))
            sampling_info.update({"median_dt": med_dt, "min_dt": min_dt, "max_dt": max_dt})
            if min_dt <= 0 or non_increasing_time_rows > 0:
                warnings_list.append(
                    f"Time column is not strictly increasing ({non_increasing_time_rows} duplicate, out-of-order, or missing timestamp row(s))."
                )
            elif med_dt > 0 and (max_dt > 2.5 * med_dt or min_dt < 0.4 * med_dt):
                warnings_list.append(
                    f"Irregular sampling rate detected: median dt = {med_dt:g}, min = {min_dt:g}, max = {max_dt:g}. "
                    "Consider setting a resampling interval."
                )

    return {
        "n_rows": len(df_raw),
        "n_cols": len(cols),
        "numeric_cols": numeric_cols,
        "non_numeric_cols": non_numeric_cols,
        "constant_cols": constant_cols,
        "missing_per_col": missing_per_col,
        "total_rows_with_na": total_rows_with_na,
        "non_increasing_time_rows": int(non_increasing_time_rows),
        "sampling_info": sampling_info,
        "warnings": warnings_list,
    }


def prepare_csv_dataset(
    df_raw: pd.DataFrame,
    *,
    time_col: Optional[str] = None,
    selected_vars: Sequence[str],
    missing_strategy: str = "drop",    # "drop" | "ffill"
    resample_rule: Optional[str] = None,
    use_diff: bool = False,
) -> Tuple[pd.DataFrame, Optional[pd.Series], Dict[str, Any]]:
    """Clean, filter timestamps, optionally resample, handle missing values, and apply Δx."""
    raw_rows = int(len(df_raw))
    info = inspect_csv_dataframe(df_raw, time_col=time_col, selected_vars=selected_vars)
    kept_vars = [c for c in selected_vars if c in info["numeric_cols"] and c not in info["constant_cols"]]
    if len(kept_vars) < 2:
        raise ValueError("Need at least 2 non-constant numeric variables to run causal discovery.")

    work = pd.DataFrame({c: pd.to_numeric(df_raw[c], errors="coerce") for c in kept_vars})
    time_s: Optional[pd.Series] = None
    dropped_time_rows = 0

    if time_col is not None and time_col in df_raw.columns:
        t_kind = info["sampling_info"].get("time_kind")
        if t_kind == "datetime":
            time_s = pd.to_datetime(df_raw[time_col], errors="coerce")
            t_vals = np.where(time_s.notna(), time_s.astype("int64").to_numpy(dtype=float) / 1e9, np.nan)
        elif t_kind == "numeric":
            time_s = pd.to_numeric(df_raw[time_col], errors="coerce")
            t_vals = time_s.to_numpy(dtype=float)
        else:
            time_s = pd.Series(np.arange(len(work)), name=time_col)
            t_vals = np.array([], dtype=float)

        if len(t_vals) == len(work) and len(t_vals) > 0:
            t_keep = np.ones(len(t_vals), dtype=bool)
            max_t = -np.inf
            for r_idx, tv in enumerate(t_vals):
                if not np.isfinite(tv) or tv <= max_t:
                    t_keep[r_idx] = False
                else:
                    max_t = tv
            if not bool(np.all(t_keep)):
                dropped_time_rows = int((~t_keep).sum())
                work = work.loc[t_keep].reset_index(drop=True)
                if time_s is not None:
                    time_s = time_s.loc[t_keep].reset_index(drop=True)

    # Optional resampling
    pre_resample_rows = len(work)
    rule = (resample_rule or "").strip()
    if rule:
        if rule.isdigit() and int(rule) > 1:
            k = int(rule)
            work = work.iloc[::k].reset_index(drop=True)
            if time_s is not None:
                time_s = time_s.iloc[::k].reset_index(drop=True)
        elif time_s is not None and pd.api.types.is_datetime64_any_dtype(time_s):
            tmp = work.copy()
            tmp.index = pd.DatetimeIndex(time_s)
            tmp = tmp.resample(rule).mean()
            time_s = pd.Series(tmp.index, name=time_col)
            work = tmp.reset_index(drop=True)
    dropped_resample_rows = max(0, pre_resample_rows - len(work))

    # Missing value handling (compute per-column drops under chosen strategy)
    if missing_strategy == "ffill":
        work = work.ffill()
    dropped_missing_cols = {
        c: int(work[c].isna().sum())
        for c in kept_vars
        if int(work[c].isna().sum()) > 0
    }
    mask = work.notna().all(axis=1)
    dropped_missing_rows = int((~mask).sum())
    work = work.loc[mask].reset_index(drop=True)
    if time_s is not None:
        time_s = time_s.loc[mask].reset_index(drop=True)

    # Optional first-difference Δx = x[t] - x[t-1] (drops the first row)
    dropped_diff_rows = 0
    if use_diff:
        if len(work) < 3:
            raise ValueError("Need at least 3 valid rows to apply Δx differencing.")
        work = work.diff().iloc[1:].reset_index(drop=True)
        if time_s is not None:
            time_s = time_s.iloc[1:].reset_index(drop=True)
        dropped_diff_rows = 1

    # Re-check constant columns after dropping/resampling/differencing
    final_vars = [c for c in kept_vars if len(work[c]) > 1 and float(work[c].std(ddof=0)) >= 1e-12]
    if len(final_vars) < 2:
        raise ValueError("Fewer than 2 non-constant variables remain after cleaning.")
    dropped_after = [c for c in kept_vars if c not in final_vars]
    work = work[final_vars].copy()

    clean_rows = int(len(work))
    dropped_rows = max(0, raw_rows - clean_rows)
    report = {
        **info,
        "kept_vars": final_vars,
        "dropped_constants": list(dict.fromkeys(info["constant_cols"] + dropped_after)),
        "missing_strategy": missing_strategy,
        "resample_rule": rule or None,
        "use_diff": bool(use_diff),
        "raw_rows": raw_rows,
        "clean_rows": clean_rows,
        "dropped_rows": dropped_rows,
        "dropped_time_rows": int(dropped_time_rows),
        "dropped_resample_rows": int(dropped_resample_rows),
        "dropped_missing_rows": int(dropped_missing_rows),
        "dropped_missing_cols": dropped_missing_cols,
        "dropped_diff_rows": int(dropped_diff_rows),
    }
    return work, time_s, report


def preview_csv_cleaning(
    df_raw: pd.DataFrame,
    *,
    time_col: Optional[str] = None,
    selected_vars: Sequence[str],
    missing_strategy: str = "drop",
    resample_rule: Optional[str] = None,
    use_diff: bool = False,
) -> Dict[str, Any]:
    """Run prepare_csv_dataset safely for the import wizard preview without mutating state."""
    try:
        _, _, rep = prepare_csv_dataset(
            df_raw,
            time_col=time_col,
            selected_vars=selected_vars,
            missing_strategy=missing_strategy,
            resample_rule=resample_rule,
            use_diff=use_diff,
        )
        return rep
    except Exception as exc:
        info = inspect_csv_dataframe(df_raw, time_col=time_col, selected_vars=selected_vars)
        return {
            **info,
            "error": str(exc),
            "raw_rows": int(len(df_raw)),
            "clean_rows": 0,
            "dropped_rows": int(len(df_raw)),
            "dropped_time_rows": int(info.get("non_increasing_time_rows", 0)),
            "dropped_resample_rows": 0,
            "dropped_missing_rows": int(info.get("total_rows_with_na", 0)),
            "dropped_missing_cols": dict(info.get("missing_per_col", {})),
            "dropped_diff_rows": 0,
            "use_diff": bool(use_diff),
        }


def format_csv_row_summary(report_or_meta: Dict[str, Any]) -> Tuple[str, Optional[str]]:
    """Format 'raw_rows -> clean_rows (dropped: reasons)' and optional >10% drop warning."""
    raw_rows = int(report_or_meta.get("raw_rows") or report_or_meta.get("n_rows") or 0)
    clean_rows = int(report_or_meta.get("clean_rows") or raw_rows)
    if "dropped_rows" in report_or_meta:
        dropped_rows = int(report_or_meta["dropped_rows"])
    else:
        dropped_rows = max(0, raw_rows - clean_rows)
    d_miss = int(report_or_meta.get("dropped_missing_rows", 0))
    d_cols = dict(report_or_meta.get("dropped_missing_cols") or {})
    d_time = int(report_or_meta.get("dropped_time_rows", 0))
    d_resamp = int(report_or_meta.get("dropped_resample_rows", 0))
    d_diff = int(report_or_meta.get("dropped_diff_rows", 0))
    miss_strat = str(report_or_meta.get("missing_strategy", "drop"))

    reasons: List[str] = []
    sorted_cols = sorted(d_cols.items(), key=lambda kv: (-int(kv[1]), str(kv[0])))
    if d_miss > 0:
        if len(sorted_cols) == 1:
            reasons.append(f"missing values in {sorted_cols[0][0]}")
        elif len(sorted_cols) > 1:
            top_txt = ", ".join(f"{k} ({int(v):,})" for k, v in sorted_cols[:3])
            if len(sorted_cols) > 3:
                top_txt += f", +{len(sorted_cols) - 3} more"
            reasons.append(f"missing values in {top_txt}")
        else:
            reasons.append(f"missing values ({d_miss:,})")
    if d_time > 0:
        reasons.append(f"non-increasing time column ({d_time:,})")
    if d_resamp > 0:
        reasons.append(f"resampling ({d_resamp:,})")
    if d_diff > 0:
        reasons.append("Δx first row (1)")

    if dropped_rows > 0 and reasons:
        line = f"{raw_rows:,} rows in file → {clean_rows:,} kept ({dropped_rows:,} dropped: {'; '.join(reasons)})"
    elif dropped_rows > 0:
        line = f"{raw_rows:,} rows in file → {clean_rows:,} kept ({dropped_rows:,} dropped)"
    else:
        line = f"{raw_rows:,} rows in file → {clean_rows:,} kept (0 dropped)"

    quality_dropped = d_miss + d_time
    warn: Optional[str] = None
    if raw_rows > 0 and (quality_dropped / float(raw_rows)) > 0.10:
        pct = 100.0 * quality_dropped / float(raw_rows)
        if d_miss > 0:
            top_names = ", ".join(k for k, _ in sorted_cols[:3])
            hint = (
                "Try switching Missing values to 'ffill'"
                if miss_strat != "ffill"
                else "Many leading NaNs remain even after ffill"
            )
            if top_names:
                hint += f" or removing column(s): {top_names}."
            else:
                hint += "."
            warn = f"More than 10 % of rows were dropped ({pct:.1f} %, {quality_dropped:,} / {raw_rows:,}). {hint}"
        else:
            warn = (
                f"More than 10 % of rows were dropped ({pct:.1f} %, {quality_dropped:,} / {raw_rows:,}) "
                "because the time column is not strictly increasing."
            )
    return line, warn


def parse_truth_graph_csv(
    df_truth: pd.DataFrame,
    variables: Sequence[str],
) -> TrueGraphResult:
    """Parse either an edge-list CSV (cause,effect[,lag]) or adjacency-matrix CSV."""
    vars_list = list(variables)
    n = len(vars_list)
    v2i = {v: i for i, v in enumerate(vars_list)}

    low_cols = {str(c).strip().lower(): c for c in df_truth.columns}
    lagged_sets: Dict[Tuple[str, str], set] = {}

    if "cause" in low_cols and "effect" in low_cols:
        c_col = low_cols["cause"]
        e_col = low_cols["effect"]
        l_col = low_cols.get("lag")
        for _, row in df_truth.iterrows():
            src = str(row[c_col]).strip()
            dst = str(row[e_col]).strip()
            if src in v2i and dst in v2i:
                lag_val = 1
                if l_col is not None and pd.notna(row[l_col]):
                    try:
                        lag_val = int(float(row[l_col]))
                    except Exception:
                        lag_val = 1
                lagged_sets.setdefault((src, dst), set()).add(lag_val)
    else:
        # Adjacency matrix: rows = cause, columns = effect
        mat_df = df_truth.copy()
        first_col = mat_df.columns[0]
        # If first column holds row variable labels (e.g. unnamed index column)
        if str(first_col).strip() not in v2i:
            row_labels = [str(x).strip() for x in mat_df[first_col].tolist()]
            mat_df = mat_df.drop(columns=[first_col])
            mat_df.index = row_labels
        else:
            if len(mat_df) == n:
                mat_df.index = vars_list
            else:
                mat_df.index = [str(x).strip() for x in mat_df.index]

        mat_df.columns = [str(c).strip() for c in mat_df.columns]
        for src in vars_list:
            if src not in mat_df.index:
                continue
            for dst in vars_list:
                if dst not in mat_df.columns or src == dst:
                    continue
                val = pd.to_numeric(mat_df.loc[src, dst], errors="coerce")
                if pd.notna(val) and float(val) != 0.0:
                    lagged_sets.setdefault((src, dst), set()).add(1)

    direct_adj = np.zeros((n, n), dtype=int)
    direct_edges: List[Tuple[str, str]] = []
    for (src, dst) in lagged_sets:
        if src != dst:
            direct_adj[v2i[src], v2i[dst]] = 1
            direct_edges.append((src, dst))

    # Transitive closure for ancestral graph
    anc = direct_adj.copy().astype(bool)
    for k in range(n):
        anc |= anc[:, k : k + 1] & anc[k : k + 1, :]
    np.fill_diagonal(anc, False)

    return TrueGraphResult(
        variables=vars_list,
        observed_vars=vars_list,
        hidden_vars=[],
        direct_adj=direct_adj,
        ancestral_adj=anc.astype(int),
        lagged_edges={k: sorted(v) for k, v in lagged_sets.items()},
        direct_edges=sorted(direct_edges),
        notes=["Ground-truth graph loaded from CSV."],
    )


def build_empty_truth_for_csv(variables: Sequence[str]) -> TrueGraphResult:
    """Placeholder TrueGraphResult when a CSV workspace has no known ground truth."""
    vars_list = list(variables)
    n = len(vars_list)
    zero = np.zeros((n, n), dtype=int)
    return TrueGraphResult(
        variables=vars_list,
        observed_vars=vars_list,
        hidden_vars=[],
        direct_adj=zero.copy(),
        ancestral_adj=zero.copy(),
        lagged_edges={},
        direct_edges=[],
        notes=["No ground-truth graph provided (real CSV data)."],
    )


def parse_interventions_csv(
    df_int: pd.DataFrame,
    time_series: Optional[pd.Series],
    variables: Sequence[str],
    n_rows: int,
) -> List[Dict[str, Any]]:
    """Parse known interventions CSV (time, variable, new_value) into row-index events."""
    low = {str(c).strip().lower(): c for c in df_int.columns}
    t_col = low.get("time")
    v_col = low.get("variable")
    val_col = low.get("new_value") or low.get("new value") or low.get("value")
    if t_col is None or v_col is None:
        raise ValueError("Interventions CSV must have columns 'time' and 'variable' (and optionally 'new_value').")

    events: List[Dict[str, Any]] = []
    is_dt = time_series is not None and pd.api.types.is_datetime64_any_dtype(time_series)
    t_arr = None
    if time_series is not None:
        if is_dt:
            t_arr = time_series.astype("int64").to_numpy(dtype=float)
        else:
            t_arr = pd.to_numeric(time_series, errors="coerce").to_numpy(dtype=float)

    for _, row in df_int.iterrows():
        var = str(row[v_col]).strip()
        raw_t = row[t_col]
        new_val = float(row[val_col]) if (val_col is not None and pd.notna(row[val_col])) else float("nan")
        if t_arr is not None and len(t_arr) == n_rows:
            if is_dt:
                t_val = float(pd.to_datetime(raw_t).value)
            else:
                t_val = float(pd.to_numeric(raw_t))
            idx = int(np.argmin(np.abs(t_arr - t_val)))
        else:
            idx = int(round(float(raw_t)))
        if 0 <= idx < n_rows:
            events.append({"index": idx, "time": raw_t, "variable": var, "new_value": new_val})
    return sorted(events, key=lambda e: e["index"])


def run_csv_event_study(
    df_obs: pd.DataFrame,
    events: Sequence[Dict[str, Any]],
    *,
    method_name: str = "Event study (placebo)",
    cfg_override: Optional[Dict[str, Any]] = None,
    min_events: int = 5,
    max_calm_windows: int = 50,
    seed: int = 42,
) -> MethodResult:
    """Event study on real CSV data calibrated against random calm windows from the same CSV.

    Safeguards:
      1. Drops any event that has another logged change inside its [t - before_win, t + after_end] window.
      2. Excludes calm windows within one full window length (before_win + after_end) of any logged change.
      3. Uses identical window lengths (before_win, after_start, after_end) for events and calm windows.
      4. Requires >= 5 usable events per intervened variable; otherwise reports 'not enough events'.
      5. Reports exact counts of usable events and calm windows used.
    """
    t0 = time.perf_counter()
    cfg = {**METHOD_CONFIG.get(method_name, METHOD_CONFIG["Event study (placebo)"]), **(cfg_override or {})}
    bw = int(cfg["before_win"])
    as_ = int(cfg["after_start"])
    ae = int(cfg["after_end"])
    alpha = float(cfg["fdr_alpha"])
    full_win = bw + ae

    variables = list(df_obs.columns)
    n_vars = len(variables)
    N = len(df_obs)
    all_event_indices = sorted(int(e["index"]) for e in events)

    # 1. Filter usable events (within bounds and no other logged change inside [t - bw, t + ae])
    usable_by_var: Dict[str, List[int]] = {}
    dropped_overlap = 0
    dropped_bounds = 0
    for e in events:
        idx = int(e["index"])
        var = str(e["variable"])
        if var not in variables:
            continue
        if idx < bw or idx + ae >= N:
            dropped_bounds += 1
            continue
        # Check whether ANY other event falls inside [idx - bw, idx + ae]
        has_conflict = any(
            (other != idx) and (idx - bw <= other <= idx + ae)
            for other in all_event_indices
        )
        # Also detect duplicate events at the exact same timestamp on different variables
        same_t_count = sum(1 for other in all_event_indices if other == idx)
        if has_conflict or same_t_count > 1:
            dropped_overlap += 1
            continue
        usable_by_var.setdefault(var, []).append(idx)

    # 2. Sample calm windows strictly more than one full window length away from ANY logged change
    calm_candidates = [
        t
        for t in range(bw, N - ae)
        if all(abs(t - ev_t) > full_win for ev_t in all_event_indices)
    ]
    rng = np.random.default_rng(int(seed) + 88000)
    if len(calm_candidates) > max_calm_windows:
        chosen_pos = np.sort(rng.choice(len(calm_candidates), size=max_calm_windows, replace=False))
        calm_indices = [calm_candidates[int(p)] for p in chosen_pos]
    else:
        calm_indices = list(calm_candidates)

    if len(calm_indices) < 5:
        return MethodResult(
            name=method_name,
            variables=variables,
            adj=np.zeros((n_vars, n_vars), dtype=int),
            undecided=np.zeros((n_vars, n_vars), dtype=int),
            runtime_sec=time.perf_counter() - t0,
            status="failed",
            notes=(
                f"Not enough calm windows ({len(calm_indices)} found > {full_win} samples from logged changes; "
                f"need >= 5). Total logged events: {len(events)}."
            ),
        )

    calm_shifts: Dict[str, np.ndarray] = {}
    for var in variables:
        arr = df_obs[var].to_numpy(dtype=float)
        calm_shifts[var] = np.asarray(
            [_window_shift(arr, tc, bw, as_, ae) for tc in calm_indices],
            dtype=float,
        )

    # 3. Require >= min_events (5) usable events per variable
    tested_vars: List[str] = []
    not_enough_vars: Dict[str, int] = {}
    for var in variables:
        ev_idxs = usable_by_var.get(var, [])
        if len(ev_idxs) >= min_events:
            tested_vars.append(var)
        elif len(ev_idxs) > 0:
            not_enough_vars[var] = len(ev_idxs)

    pairs: List[Tuple[int, int]] = []
    pvals: List[float] = []
    effect_sizes = np.zeros((n_vars, n_vars), dtype=float)

    for i, src in enumerate(variables):
        if src not in tested_vars:
            continue
        ev_idxs = usable_by_var[src]
        src_arr = df_obs[src].to_numpy(dtype=float)
        # Align event shifts by the observed step sign on src so alternating up/down
        # logged setpoint changes reinforce instead of cancelling out; when all steps
        # share one sign this is mathematically identical to raw signed shifts.
        ev_signs = np.asarray(
            [1.0 if _window_shift(src_arr, t_e, bw, as_, ae) >= 0.0 else -1.0 for t_e in ev_idxs],
            dtype=float,
        )
        for j, dst in enumerate(variables):
            if i == j:
                continue
            arr = df_obs[dst].to_numpy(dtype=float)
            ev_raw = np.asarray([_window_shift(arr, t_e, bw, as_, ae) for t_e in ev_idxs], dtype=float)
            cl_sh = calm_shifts[dst]
            cl_mean = float(np.mean(cl_sh))
            ev_aligned = ev_signs * (ev_raw - cl_mean)
            cl_centered = cl_sh - cl_mean
            mean_eff = float(np.mean(ev_aligned))
            effect_sizes[i, j] = mean_eff
            if float(np.std(ev_aligned, ddof=1)) < 1e-12 and float(np.std(cl_centered, ddof=1)) < 1e-12:
                pv = 0.0 if abs(mean_eff) > 1e-9 else 1.0
            else:
                _, pv = stats.ttest_ind(ev_aligned, cl_centered, equal_var=False)
                pv = float(pv) if np.isfinite(pv) else 1.0
            pairs.append((i, j))
            pvals.append(pv)

    adj = np.zeros((n_vars, n_vars), dtype=int)
    undec = np.zeros((n_vars, n_vars), dtype=int)
    qval_mat = np.ones((n_vars, n_vars), dtype=float)
    if pairs:
        reject, qvals, _, _ = multipletests(pvals, alpha=alpha, method="fdr_bh")
        for (i, j), rej, qv in zip(pairs, reject, qvals):
            qval_mat[i, j] = float(qv)
            if rej:
                adj[i, j] = 1

    counts_txt = ", ".join(f"{v}: {len(usable_by_var[v])}" for v in tested_vars) if tested_vars else "none"
    skip_txt = (
        "; not enough events (<5): " + ", ".join(f"{v} ({c})" for v, c in not_enough_vars.items())
        if not_enough_vars
        else ""
    )
    note = (
        f"CSV Event study vs {len(calm_indices)} calm windows (exclusion ±{full_win}, window={bw}/{as_}..{ae}, "
        f"BH-FDR α={alpha}). Usable events: [{counts_txt}]; dropped {dropped_overlap} overlapping, "
        f"{dropped_bounds} boundary{skip_txt}."
    )

    return MethodResult(
        name=method_name,
        variables=variables,
        adj=adj,
        undecided=undec,
        runtime_sec=time.perf_counter() - t0,
        status="done",
        weights=effect_sizes,
        notes=note,
        extra={
            "qvals": qval_mat,
            "tested_vars": tested_vars,
            "usable_events_by_var": {v: len(usable_by_var.get(v, [])) for v in variables if v in usable_by_var},
            "not_enough_events_vars": not_enough_vars,
            "n_calm_windows": len(calm_indices),
            "dropped_overlap": dropped_overlap,
            "dropped_bounds": dropped_bounds,
            "calm_indices": calm_indices,
        },
    )


def generate_example_csv_files(out_dir: Path = EXAMPLES_DIR) -> Dict[str, Path]:
    """Generate two reproducible example CSV datasets (with truth graphs & logged events) in data/examples/."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}

    # Example 1: Toy Step 2 (open loop, N=1000, seed=42) + both matrix & edge-list truth CSVs
    sw2 = get_preset_switches("2", N=1000, seed=42)
    sim2 = simulate(sw2)
    df2 = sim2.data_obs.copy()
    df2.insert(0, "time", np.arange(len(df2)))
    p_ex1 = out_dir / "toy_step2_open_loop.csv"
    df2.to_csv(p_ex1, index=False)
    paths["step2_data"] = p_ex1

    tg2 = sim2.truth
    mat2 = pd.DataFrame(
        tg2.submatrix_observed(tg2.direct_adj),
        index=tg2.observed_vars,
        columns=tg2.observed_vars,
    )
    p_ex1_mat = out_dir / "toy_step2_open_loop_truth_matrix.csv"
    mat2.to_csv(p_ex1_mat, index_label="cause")
    paths["step2_truth_matrix"] = p_ex1_mat

    edges2 = [
        {"cause": src, "effect": dst, "lag": tg2.lagged_edges[(src, dst)][0]}
        for src, dst in tg2.direct_edges
        if src in tg2.observed_vars and dst in tg2.observed_vars
    ]
    p_ex1_edges = out_dir / "toy_step2_open_loop_truth_edges.csv"
    pd.DataFrame(edges2).to_csv(p_ex1_edges, index=False)
    paths["step2_truth_edges"] = p_ex1_edges

    # Example 2: Toy Step 4 (closed loop, N=2200, seed=42) with 7 v_ref & 7 u well-spaced logged steps
    sw4 = get_preset_switches("4", N=2200, seed=42)
    sim4 = simulate(sw4)
    step_times_vref = [120, 260, 400, 540, 680, 820, 960]
    step_times_u = [1100, 1240, 1380, 1520, 1660, 1800, 1940]
    df4_ev = _simulate_multi_step_example(sw4, step_times_vref, step_times_u)
    event_rows: List[Dict[str, Any]] = []
    for t_p in step_times_vref:
        event_rows.append({"time": t_p, "variable": "v_ref", "new_value": round(float(df4_ev["v_ref"].iloc[t_p]), 3)})
    for t_p in step_times_u:
        event_rows.append({"time": t_p, "variable": "u", "new_value": round(float(df4_ev["u"].iloc[t_p]), 3)})
    df4_ev.insert(0, "time", np.arange(len(df4_ev)))
    p_ex2 = out_dir / "toy_step4_closed_loop.csv"
    df4_ev.to_csv(p_ex2, index=False)
    paths["step4_data"] = p_ex2

    tg4 = sim4.truth
    edges4 = [
        {"cause": src, "effect": dst, "lag": tg4.lagged_edges[(src, dst)][0]}
        for src, dst in tg4.direct_edges
        if src in tg4.observed_vars and dst in tg4.observed_vars
    ]
    p_ex2_edges = out_dir / "toy_step4_closed_loop_truth_edges.csv"
    pd.DataFrame(edges4).to_csv(p_ex2_edges, index=False)
    paths["step4_truth_edges"] = p_ex2_edges

    p_ex2_int = out_dir / "toy_step4_closed_loop_interventions.csv"
    pd.DataFrame(event_rows).to_csv(p_ex2_int, index=False)
    paths["step4_interventions"] = p_ex2_int

    return paths


def _simulate_multi_step_example(
    switches: SimSwitches,
    vref_steps: Sequence[int],
    u_steps: Sequence[int],
    step_amp: float = 1.2,
) -> pd.DataFrame:
    """Simulate a closed-loop run with alternating step-and-hold changes on v_ref and u."""
    rng = np.random.default_rng(switches.seed)
    N = int(switches.N)
    sigma = float(switches.sigma)
    sigma_u = float(switches.sigma_u)
    Kp, Ki = float(switches.Kp), float(switches.Ki)

    v_ref = np.zeros(N, dtype=float)
    u_off = np.zeros(N, dtype=float)
    for k, t0 in enumerate(vref_steps):
        v_ref[t0:] += step_amp if (k % 2 == 0) else -step_amp
    for k, t0 in enumerate(u_steps):
        u_off[t0:] += step_amp if (k % 2 == 0) else -step_amp
    v_ref += rng.normal(0.0, 0.05, size=N)

    v = np.zeros(N, dtype=float)
    u = np.zeros(N, dtype=float)
    u_pi = np.zeros(N, dtype=float)
    w = np.zeros(N, dtype=float)
    T = np.zeros(N, dtype=float)
    y = np.zeros(N, dtype=float)
    err = np.zeros(N, dtype=float)

    e_v = rng.normal(0.0, sigma, size=N)
    e_w = rng.normal(0.0, sigma, size=N)
    e_T = rng.normal(0.0, sigma, size=N)
    e_y = rng.normal(0.0, sigma, size=N)
    e_u = rng.normal(0.0, sigma_u, size=N)

    for t in range(1, N):
        v[t] = 0.70 * v[t - 1] + 0.50 * v_ref[t - 1] + e_v[t]
        w[t] = 0.70 * w[t - 1] + 0.50 * u[t - 1] + e_w[t]
        T[t] = 0.80 * T[t - 1] + 0.60 * (w[t - 1] - v[t - 1]) + e_T[t]
        y[t] = T[t] + e_y[t]
        err[t] = -y[t]
        u_pi[t] = u_pi[t - 1] + Kp * (err[t] - err[t - 1]) + Ki * err[t]
        u[t] = u_pi[t] + u_off[t] + e_u[t]

    return pd.DataFrame({"v_ref": v_ref, "v": v, "u": u, "w": w, "T": T, "y": y})
