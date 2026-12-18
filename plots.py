"""Plotly interactive visualizations and Matplotlib static slide exports.

Uses the exact colour palette from Section 5 & Section 6:
  truth     #0E2A52   (navy)
  found     #1E64C8   (UGent blue)
  missed    #C5CEDA   (grey)
  wrong     #F2A65E   (orange)
  chain     #FFD200   (UGent yellow)
  undecided #9CC0EE   (light blue, with dot/circle mark)
  hidden    #E6ECF5   (light grey-blue shading)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from config import COLORS, STEP_ORDER, SimSwitches
from scoring import ScoreSummary
from simulate import SimResult
from truth import TrueGraphResult, explain_cell
from ui_helpers import fmt_delta, fmt_pct, fmt_runtime, fmt_score

# Fixed production-line coordinates (left to right)
NODE_POS: Dict[str, Tuple[float, float]] = {
    "s": (-1.35, 0.55),
    "v_ref": (0.0, 1.05),
    "v": (1.45, 1.05),
    "u": (0.0, 0.05),
    "w": (1.45, 0.05),
    "T": (2.95, 0.55),
    "y": (4.35, 0.55),
    "y2": (4.35, 1.35),
    "a": (4.35, -0.30),
    "h": (1.45, 1.90),
}


def _get_node_positions(vars_list: List[str]) -> Tuple[Dict[str, Tuple[float, float]], bool]:
    """Return node coordinates; uses toy production-line layout if all vars are toy vars, else circle."""
    if vars_list and all(v in NODE_POS for v in vars_list):
        return {v: NODE_POS[v] for v in vars_list}, True
    n = max(1, len(vars_list))
    rad = max(1.6, 0.35 * n)
    pos = {
        v: (
            rad * float(np.cos(np.pi / 2 - 2 * np.pi * k / n)),
            rad * float(np.sin(np.pi / 2 - 2 * np.pi * k / n)),
        )
        for k, v in enumerate(vars_list)
    }
    return pos, False


def _node_label(var: str) -> str:
    """Compact bold HTML label so v_ref fits cleanly inside graph node circles."""
    if var == "v_ref":
        return "<b>v<sub>ref</sub></b>"
    return f"<b>{var}</b>"

STATUS_CODES: Dict[str, int] = {
    "empty": 0,
    "diag": 1,
    "hidden": 2,
    "missed": 3,
    "undecided": 4,
    "chain": 5,
    "wrong": 6,
    "found": 7,
    "drawn": 8,
    "truth": 9,
    "forbidden": 10,
}

# Accessible lighter blue for Found/Drawn (WCAG AA >= 4.5:1 with white text,
# visually distinct from dark navy Truth #0E2A52 which also gets a white inner frame).
FOUND_ACCESSIBLE_COLOR: str = "#2874DF"

STATUS_COLOR_MAP: Dict[str, str] = {
    "empty": "#FFFFFF",
    "diag": "#F4F6FA",
    "hidden": COLORS["hidden"],
    "missed": COLORS["missed"],
    "undecided": COLORS["undecided"],
    "chain": COLORS["chain"],
    "wrong": COLORS["wrong"],
    "found": FOUND_ACCESSIBLE_COLOR,
    "drawn": FOUND_ACCESSIBLE_COLOR,
    "truth": COLORS["truth"],
    "forbidden": "#E2E8F0",
}

STATUS_SYMBOLS: Dict[str, str] = {
    "truth": "●",
    "found": "✓",
    "drawn": "●",
    "wrong": "×",
    "chain": "⇢",
    "undecided": "○",
    "missed": "",
    "forbidden": "🔒",
}

STATUS_SYMBOL_COLORS: Dict[str, str] = {
    "truth": "#FFFFFF",
    "found": "#FFFFFF",
    "drawn": "#FFFFFF",
    "wrong": "#0E2A52",
    "chain": "#0E2A52",
    "undecided": "#0E2A52",
    "missed": "#0E2A52",
    "forbidden": "#475569",
}


def _matrix_subtitle_html(caption: str, font_px: float = 11.5) -> str:
    """Format a readable >=11 px Plotly subtitle under a matrix/network title."""
    if not caption:
        return ""
    return f"<br><span style='font-size:{font_px:.1f}px;font-weight:400;color:#475569'>{caption}</span>"


def _discrete_colorscale() -> List[List[Any]]:
    ordered = ["empty", "diag", "hidden", "missed", "undecided", "chain", "wrong", "found", "drawn", "truth", "forbidden"]
    n = len(ordered)
    scale: List[List[Any]] = []
    for idx, key in enumerate(ordered):
        lo = idx / n
        hi = (idx + 1) / n
        col = STATUS_COLOR_MAP[key]
        scale.append([lo, col])
        scale.append([hi, col])
    return scale


def _quadratic_bezier(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    n_pts: int = 30,
) -> Tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 1.0, n_pts)
    xs = (1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t ** 2 * p2[0]
    ys = (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t ** 2 * p2[1]
    return xs, ys


def _control_point(
    src: str,
    dst: str,
    p0: Tuple[float, float],
    p2: Tuple[float, float],
    is_toy_layout: bool = True,
) -> Tuple[float, float]:
    mx = 0.5 * (p0[0] + p2[0])
    my = 0.5 * (p0[1] + p2[1])
    if is_toy_layout:
        # Special curved feedback and cross-line arcs so arrows never overlap nodes
        if src == "y" and dst == "u":
            return (2.2, -0.55)
        if src == "a" and dst == "u":
            return (2.2, -1.35)
        if src == "v" and dst == "u":
            return (0.45, 0.65)
        if src == "v_ref" and dst == "w":
            return (0.95, 0.72)
        if src == "h" and dst == "w":
            return (2.15, 1.00)
        if src == "h" and dst == "T":
            return (2.55, 1.45)
    # Slight curve for bidirectional / long edges
    dx, dy = p2[0] - p0[0], p2[1] - p0[1]
    dist = max(np.hypot(dx, dy), 1e-6)
    if (not is_toy_layout) or dist > 2.2:
        curve = 0.12 if not is_toy_layout else 0.18
        return (mx - curve * dy, my + curve * dx)
    return (mx, my)


def plot_true_graph_diagram(truth: TrueGraphResult, switches: SimSwitches) -> go.Figure:
    """Production-line causal diagram (Tab 1: System) or circular layout for custom CSV variables."""
    fig = go.Figure()
    hidden_set = set(truth.hidden_vars)
    pos, is_toy_layout = _get_node_positions(truth.variables)

    # Draw edges with lag labels
    for src, dst in truth.direct_edges:
        p0 = pos[src]
        p2 = pos[dst]
        p1 = _control_point(src, dst, p0, p2, is_toy_layout=is_toy_layout)
        xs, ys = _quadratic_bezier(p0, p1, p2, n_pts=25)
        is_hid = (src in hidden_set) or (dst in hidden_set)
        is_fb = (src == "y" and dst == "u") or (src == "a" and dst == "u")
        color = "#9AA8BC" if is_hid else (COLORS["found"] if is_fb else COLORS["truth"])
        dash = "dash" if is_hid else "solid"

        # Trim ends slightly so arrows stop at node borders
        fig.add_trace(
            go.Scatter(
                x=xs[2:-2],
                y=ys[2:-2],
                mode="lines",
                line=dict(color=color, width=2.6, dash=dash),
                hoverinfo="text",
                text=f"{src} → {dst} (lag {truth.lagged_edges.get((src, dst), [0])})",
                showlegend=False,
            )
        )
        # Arrowhead annotation
        fig.add_annotation(
            x=xs[-3],
            y=ys[-3],
            ax=xs[-5],
            ay=ys[-5],
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=3,
            arrowsize=1.3,
            arrowwidth=2.2,
            arrowcolor=color,
        )
        # Lag label at midpoint
        lags = truth.lagged_edges.get((src, dst), [0])
        lag_txt = ",".join(f"t-{l}" if l > 0 else "t" for l in lags)
        if switches.static:
            lag_txt = ""
        if lag_txt:
            # Place the label a third of the way along the edge and push it sideways, so labels of
            # crossing edges (v_ref->w, v->u) and of the two feedback curves do not sit on top of each other.
            k = 8 if is_fb else 10
            tx, ty = xs[k + 1] - xs[k - 1], ys[k + 1] - ys[k - 1]
            norm = max(float(np.hypot(tx, ty)), 1e-9)
            nx, ny = -ty / norm, tx / norm
            if ny < 0:
                nx, ny = -nx, -ny
            off = 0.13
            fig.add_annotation(
                x=xs[k] + off * nx,
                y=ys[k] + off * ny,
                text=f"<b>{lag_txt}</b>",
                showarrow=False,
                font=dict(size=11, color=color),
                bgcolor="rgba(255,255,255,0.85)",
            )

    # Draw nodes
    for var in truth.variables:
        x, y = pos[var]
        is_hid = var in hidden_set
        fig.add_trace(
            go.Scatter(
                x=[x],
                y=[y],
                mode="markers+text",
                marker=dict(
                    size=44,
                    color=COLORS["hidden"] if is_hid else "#FFFFFF",
                    line=dict(
                        color="#8A99AE" if is_hid else COLORS["truth"],
                        width=2.5,
                    ),
                ),
                text=[_node_label(var)],
                textposition="middle center",
                textfont=dict(
                    size=13,
                    color="#6B7A90" if is_hid else COLORS["truth"],
                ),
                hoverinfo="text",
                hovertext=f"Variable: {var}" + (" (hidden from methods)" if is_hid else " (observed)"),
                showlegend=False,
            )
        )

    for var in truth.variables:
        if var in hidden_set:
            x, y = pos[var]
            fig.add_annotation(
                x=x + 0.36, y=y, text="hidden", showarrow=False, xanchor="left",
                font=dict(size=11, color="#6B7A90"),
            )

    xs_all = [pos[v][0] for v in truth.variables]
    ys_all = [pos[v][1] for v in truth.variables]
    y_min = min(ys_all) - (1.25 if (switches.controller_closed and is_toy_layout) else 0.70)
    y_max = max(ys_all) + 0.70

    fig.update_layout(
        title=dict(
            text="True Causal Graph (Production-Line Layout)" if is_toy_layout else "Supplied Ground-Truth Causal Graph",
            font=dict(size=17, color=COLORS["truth"]),
        ),
        xaxis=dict(visible=False, range=[min(xs_all) - 0.7, max(xs_all) + 0.7]),
        yaxis=dict(visible=False, range=[y_min, y_max], scaleanchor="x", scaleratio=1.0),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        margin=dict(l=15, r=15, t=45, b=15),
        height=430,
    )
    return fig


def plot_timeseries(
    sim_res: SimResult,
    max_points: int = 800,
    vlines: Optional[List[int]] = None,
) -> go.Figure:
    """Stacked shared-x time-series plot (Tab 2: Data)."""
    df = sim_res.data_full.iloc[:max_points]
    vars_list = list(df.columns)
    hidden_set = set(sim_res.truth.hidden_vars)
    n = len(vars_list)

    fig = make_subplots(
        rows=n,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.025,
        subplot_titles=[
            f"{v} (hidden)" if v in hidden_set else v for v in vars_list
        ],
    )
    x_idx = np.arange(len(df))
    for i, var in enumerate(vars_list, start=1):
        is_hid = var in hidden_set
        fig.add_trace(
            go.Scatter(
                x=x_idx,
                y=df[var].to_numpy(dtype=float),
                mode="lines",
                line=dict(
                    color="#7C8DA6" if is_hid else COLORS["found"],
                    width=1.6,
                    dash="dash" if is_hid else "solid",
                ),
                name=var,
                showlegend=False,
            ),
            row=i,
            col=1,
        )
        if vlines:
            for vl in vlines:
                fig.add_vline(x=vl, line_dash="dot", line_color=COLORS["wrong"], row=i, col=1)

    is_csv = sim_res.meta.get("source") == "csv"
    sig_title = (
        f"Loaded CSV Signals (first {len(df)} of {len(sim_res.data_full)} samples)"
        if is_csv
        else f"Simulated Signals (first {len(df)} of {len(sim_res.data_full)} samples; hidden dashed)"
    )
    fig.update_layout(
        title=dict(
            text=sig_title,
            font=dict(size=16, color=COLORS["truth"]),
        ),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        height=max(320, 105 * n),
        margin=dict(l=50, r=20, t=55, b=40),
    )
    fig.update_xaxes(title_text="Sample index t" if not sim_res.switches.static else "Sample index", row=n, col=1)
    return fig


def plot_step_responses(step_responses: Dict[str, Any], target: str) -> go.Figure:
    """Plot Step 5 average step response: stepped - twin AND stepped vs placebo band."""
    if target not in step_responses:
        return go.Figure()
    info = step_responses[target]
    lags = info["lags"]
    vars_list = list(info["variables"].keys())
    n = len(vars_list)

    fig = make_subplots(
        rows=n,
        cols=2,
        shared_xaxes=True,
        vertical_spacing=0.04,
        horizontal_spacing=0.08,
        subplot_titles=[
            t
            for v in vars_list
            for t in (f"{v}: Stepped − Twin (simulator only)", f"{v}: Stepped vs Placebo ±2σ")
        ],
    )
    for row_i, v in enumerate(vars_list, start=1):
        d = info["variables"][v]
        # Col 1: Twin difference
        fig.add_trace(
            go.Scatter(
                x=np.concatenate([lags, lags[::-1]]),
                y=np.concatenate([d["twin_diff_mean"] + d["twin_diff_std"], (d["twin_diff_mean"] - d["twin_diff_std"])[::-1]]),
                fill="toself",
                fillcolor="rgba(30, 100, 200, 0.18)",
                line=dict(color="rgba(0,0,0,0)"),
                showlegend=False,
                hoverinfo="skip",
            ),
            row=row_i,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=lags,
                y=d["twin_diff_mean"],
                mode="lines",
                line=dict(color=COLORS["found"], width=2.2),
                name="Stepped − Twin",
                showlegend=(row_i == 1),
            ),
            row=row_i,
            col=1,
        )
        # Col 2: Stepped vs Placebo band
        fig.add_trace(
            go.Scatter(
                x=np.concatenate([lags, lags[::-1]]),
                y=np.concatenate([d["placebo_mean"] + 2 * d["placebo_std"], (d["placebo_mean"] - 2 * d["placebo_std"])[::-1]]),
                fill="toself",
                fillcolor="rgba(197, 206, 218, 0.45)",
                line=dict(color="rgba(0,0,0,0)"),
                name="Placebo ±2σ",
                showlegend=(row_i == 1),
            ),
            row=row_i,
            col=2,
        )
        fig.add_trace(
            go.Scatter(
                x=lags,
                y=d["step_mean"],
                mode="lines",
                line=dict(color=COLORS["truth"], width=2.2),
                name="Stepped mean",
                showlegend=(row_i == 1),
            ),
            row=row_i,
            col=2,
        )
        fig.add_vline(x=0, line_dash="dash", line_color=COLORS["wrong"], row=row_i, col=1)
        fig.add_vline(x=0, line_dash="dash", line_color=COLORS["wrong"], row=row_i, col=2)

    fig.update_layout(
        title=dict(
            text=f"Step-Response Event Study for Intervention Target: {target}",
            font=dict(size=16, color=COLORS["truth"]),
        ),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        height=max(360, 120 * n),
        margin=dict(l=45, r=20, t=65, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    fig.update_xaxes(title_text="Samples relative to step", row=n, col=1)
    fig.update_xaxes(title_text="Samples relative to step", row=n, col=2)
    return fig


def plot_adjacency_matrix(
    truth: TrueGraphResult,
    status_matrix: List[List[str]],
    switches: SimSwitches,
    title: str,
    caption: str = "",
    method_lag_info: Optional[Dict[Tuple[str, str], List[int]]] = None,
    height: int = 360,
    focus: bool = False,
    forbidden_targets: Optional[List[str]] = None,
) -> go.Figure:
    """Colour- and symbol-coded adjacency matrix with hover explanations (Tab 3: Graphs)."""
    vars_list = truth.variables
    n = len(vars_list)
    forb_set = set(forbidden_targets or [])
    z = np.zeros((n, n), dtype=float)
    hover_text: List[List[str]] = [["" for _ in range(n)] for _ in range(n)]
    eff_status: List[List[str]] = [["" for _ in range(n)] for _ in range(n)]

    for i, src in enumerate(vars_list):
        for j, dst in enumerate(vars_list):
            raw_st = status_matrix[i][j]
            is_forb_cell = bool(src != dst and dst in forb_set and raw_st in ("empty", "missed"))
            st = "forbidden" if (is_forb_cell and raw_st == "empty") else raw_st
            eff_status[i][j] = st
            z[i, j] = STATUS_CODES.get(st, 0) + 0.5
            true_lags = truth.lagged_edges.get((src, dst), [])
            m_lags = method_lag_info.get((src, dst), []) if method_lag_info else []
            if is_forb_cell and raw_st == "missed":
                reason = f"True direct arrow, but forbidden by physics knowledge (no arrows into {dst})."
            else:
                reason = explain_cell(src, dst, st, truth, switches)
            lag_str = f"True lags: {true_lags}" if true_lags else "True lags: none"
            if m_lags:
                lag_str += f" | Method lags: {m_lags}"
            hover_text[i][j] = (
                f"<b>{src} → {dst}</b><br>"
                f"Status: <b>{'forbidden (missed)' if (is_forb_cell and raw_st == 'missed') else st}</b><br>"
                f"{lag_str}<br>"
                f"{reason}"
            )

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=vars_list,
            y=vars_list,
            zmin=0,
            zmax=len(STATUS_CODES),
            colorscale=_discrete_colorscale(),
            showscale=False,
            hoverinfo="text",
            hovertext=hover_text,
            xgap=2,
            ygap=2,
        )
    )

    sym_size = (17 if n <= 7 else 13) if focus else (13.5 if n <= 7 else (9.5 if n >= 10 else 11.5))
    for i, src in enumerate(vars_list):
        for j, dst in enumerate(vars_list):
            st = eff_status[i][j]
            is_forb_missed = bool(src != dst and dst in forb_set and status_matrix[i][j] == "missed")
            if st == "truth":
                # Crisp white inner inset border distinguishes navy Truth from lighter blue Found
                fig.add_shape(
                    type="rect",
                    x0=j - 0.39,
                    x1=j + 0.39,
                    y0=i - 0.39,
                    y1=i + 0.39,
                    fillcolor="rgba(0,0,0,0)",
                    line=dict(color="#FFFFFF", width=(2.0 if focus else 1.5)),
                    layer="above",
                )
            sym = "🔒" if is_forb_missed else STATUS_SYMBOLS.get(st, "")
            if sym:
                ann_sz = max(8.0, sym_size - (1.5 if sym == "🔒" else 0.0))
                fig.add_annotation(
                    x=dst,
                    y=src,
                    text=sym if sym == "🔒" else f"<b>{sym}</b>",
                    showarrow=False,
                    font=dict(size=ann_sz, color=STATUS_SYMBOL_COLORS.get("forbidden" if sym == "🔒" else st, "#0E2A52")),
                )

    sub_px = 13.0 if focus else 11.5
    subtitle = _matrix_subtitle_html(caption, font_px=sub_px)
    title_txt = _wrap_plotly_title(title, max_line=(46 if focus else 28))
    title_sz = 16.5 if focus else 13.5
    max_var_len = max((len(str(v)) for v in vars_list), default=0)
    tall_x_ticks = bool(n >= 8 or max_var_len >= 8)
    extra_top = (min(92, max(28, max_var_len * 5)) if tall_x_ticks else 0)
    if focus:
        tick_sz = 12 if n >= 10 else 14
    else:
        tick_sz = 10 if n >= 10 else 12
    base_top_m = (142 if "<br>" in title_txt else 118) if focus else (140 if "<br>" in title_txt else 112)
    top_m = base_top_m + extra_top
    xaxis_cfg: Dict[str, Any] = dict(
        side="top",
        tickfont=dict(size=tick_sz),
        dtick=1,
    )
    if tall_x_ticks:
        xaxis_cfg["tickangle"] = -55
    yaxis_cfg: Dict[str, Any] = dict(autorange="reversed", tickfont=dict(size=tick_sz), dtick=1)
    if focus:
        xaxis_cfg["constrain"] = "domain"
        yaxis_cfg.update(scaleanchor="x", scaleratio=1.0, constrain="domain")
    fig.update_layout(
        title=dict(text=f"<b>{title_txt}</b>{subtitle}", font=dict(size=title_sz, color=COLORS["truth"]), y=0.98, yanchor="top"),
        xaxis=xaxis_cfg,
        yaxis=yaxis_cfg,
        plot_bgcolor="#D9E2EC",
        paper_bgcolor="#FFFFFF",
        margin=dict(l=(44 if focus else 30), r=16, t=top_m, b=16),
        height=int(height) + extra_top,
    )
    return fig


def plot_network_view(
    truth: TrueGraphResult,
    status_matrix: List[List[str]],
    switches: SimSwitches,
    title: str,
    caption: str = "",
    height: int = 360,
    focus: bool = False,
) -> go.Figure:
    """Network view of a learned or true graph using exact colours AND accessible edge symbols."""
    fig = go.Figure()
    vars_list = truth.variables
    hidden_set = set(truth.hidden_vars)
    pos, is_toy_layout = _get_node_positions(vars_list)

    edge_style = {
        "truth": (COLORS["truth"], "solid", 2.8 if focus else 2.6),
        "found": (FOUND_ACCESSIBLE_COLOR, "solid", 3.0 if focus else 2.8),
        "drawn": (FOUND_ACCESSIBLE_COLOR, "solid", 3.0 if focus else 2.8),
        "missed": (COLORS["missed"], "dash", 2.2 if focus else 2.0),
        "wrong": (COLORS["wrong"], "solid", 2.6 if focus else 2.4),
        "chain": ("#D4A000", "solid", 2.6 if focus else 2.4),
        "undecided": (COLORS["undecided"], "dot", 2.4 if focus else 2.2),
    }

    for i, src in enumerate(vars_list):
        for j, dst in enumerate(vars_list):
            if i == j:
                continue
            st = status_matrix[i][j]
            if st not in edge_style:
                continue
            color, dash, width = edge_style[st]
            p0, p2 = pos[src], pos[dst]
            p1 = _control_point(src, dst, p0, p2, is_toy_layout=is_toy_layout)
            xs, ys = _quadratic_bezier(p0, p1, p2, n_pts=21)
            reason = explain_cell(src, dst, st, truth, switches)
            fig.add_trace(
                go.Scatter(
                    x=xs[2:-2],
                    y=ys[2:-2],
                    mode="lines",
                    line=dict(color=color, width=width, dash=dash),
                    hoverinfo="text",
                    text=f"{src} → {dst} ({st}): {reason}",
                    showlegend=False,
                )
            )
            if st != "undecided":
                fig.add_annotation(
                    x=xs[-3],
                    y=ys[-3],
                    ax=xs[-5],
                    ay=ys[-5],
                    xref="x",
                    yref="y",
                    axref="x",
                    ayref="y",
                    showarrow=True,
                    arrowhead=3,
                    arrowsize=1.2 if focus else 1.15,
                    arrowwidth=2.1 if focus else 1.9,
                    arrowcolor=color,
                )
            sym = STATUS_SYMBOLS.get(st, "")
            if sym:
                badge_bg = STATUS_COLOR_MAP.get(st, "#FFFFFF")
                badge_border = "#FFFFFF" if st == "truth" else ("#B45309" if st == "chain" else color)
                fig.add_annotation(
                    x=float(xs[10]),
                    y=float(ys[10]),
                    text=f"<b>{sym}</b>",
                    showarrow=False,
                    font=dict(size=(12 if focus else 10), color=STATUS_SYMBOL_COLORS.get(st, "#0E2A52")),
                    bgcolor=badge_bg,
                    bordercolor=badge_border,
                    borderwidth=1.1,
                    borderpad=1.5,
                )

    for var in vars_list:
        x, y = pos[var]
        is_hid = var in hidden_set
        fig.add_trace(
            go.Scatter(
                x=[x],
                y=[y],
                mode="markers+text",
                marker=dict(
                    size=(44 if focus else 36),
                    color=COLORS["hidden"] if is_hid else "#FFFFFF",
                    line=dict(color="#8A99AE" if is_hid else COLORS["truth"], width=2),
                ),
                text=[_node_label(var)],
                textposition="middle center",
                textfont=dict(size=(14 if focus else 12), color="#6B7A90" if is_hid else COLORS["truth"]),
                hoverinfo="text",
                hovertext=var + (" (hidden)" if is_hid else ""),
                showlegend=False,
            )
        )

    xs_all = [pos[v][0] for v in vars_list]
    ys_all = [pos[v][1] for v in vars_list]
    sub_px = 13.0 if focus else 11.5
    subtitle = _matrix_subtitle_html(caption, font_px=sub_px)
    title_txt = _wrap_plotly_title(title, max_line=(46 if focus else 28))
    fig.update_layout(
        title=dict(
            text=f"<b>{title_txt}</b>{subtitle}",
            font=dict(size=(16.5 if focus else 13.5), color=COLORS["truth"]),
        ),
        xaxis=dict(visible=False, range=[min(xs_all) - 0.75, max(xs_all) + 0.75]),
        yaxis=dict(visible=False, range=[min(ys_all) - (1.0 if is_toy_layout else 0.75), max(ys_all) + 0.75], scaleanchor="x", scaleratio=1.0),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        margin=dict(l=10, r=10, t=(94 if "<br>" in title_txt else 72), b=10),
        height=height,
    )
    return fig


def plot_f1_bar_chart(scores: Dict[str, ScoreSummary]) -> go.Figure:
    """Grouped F1 strict vs lenient bar chart with baseline reference lines (Tab 4)."""
    base_all = scores.get("Baseline: all")
    base_empty = scores.get("Baseline: empty")

    methods = [m for m in scores if not m.startswith("Baseline:")]
    if not methods:
        methods = list(scores.keys())

    f1_strict = [scores[m].f1_strict for m in methods]
    f1_lenient = [scores[m].f1_lenient for m in methods]

    fig = go.Figure()
    y_labels = [m.replace(" [", "<br>[", 1) if len(m) > 26 else m for m in methods]
    fig.add_trace(
        go.Bar(
            name="F1 strict (chains count as wrong)",
            y=y_labels,
            x=f1_strict,
            orientation="h",
            marker_color=COLORS["truth"],
            text=[fmt_score(v) for v in f1_strict],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.add_trace(
        go.Bar(
            name="F1 lenient (chains not counted)",
            y=y_labels,
            x=f1_lenient,
            orientation="h",
            marker_color=FOUND_ACCESSIBLE_COLOR,
            text=[fmt_score(v) for v in f1_lenient],
            textposition="outside",
            cliponaxis=False,
        )
    )
    if base_all is not None:
        fig.add_vline(
            x=base_all.f1_strict,
            line_dash="dash",
            line_color=COLORS["wrong"],
            annotation_text=f"Draw every arrow: {fmt_score(base_all.f1_strict)}",
            annotation_position="top",
            annotation_font=dict(size=12, color=COLORS["wrong"]),
        )

    fig.update_layout(
        barmode="group",
        title=dict(text="Method F1 scores (higher is better)", font=dict(size=16, color=COLORS["truth"])),
        xaxis=dict(title=dict(text="F1 score", standoff=10), range=[0, 1.12]),
        yaxis=dict(autorange="reversed", tickfont=dict(size=13)),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        height=max(320, 70 * len(methods) + 140),
        margin=dict(l=10, r=30, t=72, b=108),
        legend=dict(orientation="h", yanchor="top", y=-0.30, xanchor="left", x=0.0),
        bargap=0.25,
    )
    return fig


def plot_cross_step_f1(summary_df: pd.DataFrame, steps: Optional[List[str]] = None) -> go.Figure:
    """Line chart of 20-seed mean F1 strict across steps with 95% CI error bars."""
    df = summary_df.copy()
    if steps is not None:
        df = df[df["step_id"].isin(steps)]
    else:
        steps = list(dict.fromkeys(df["step_id"].tolist()))
    # Always show steps in preset order (1, 2, 2b, 3a, ...), not in the order traces first mention them.
    steps = sorted(steps, key=lambda s: STEP_ORDER.index(s) if s in STEP_ORDER else len(STEP_ORDER))

    palette = [
        COLORS["found"],
        COLORS["truth"],
        COLORS["wrong"],
        "#2E8B57",
        "#8B5CF6",
        "#D946EF",
        "#0EA5E9",
        "#64748B",
    ]
    fig = go.Figure()
    methods = [m for m in df["method"].unique() if not str(m).startswith("Baseline:")]
    for idx, m in enumerate(methods):
        sub = df[df["method"] == m].set_index("step_id").reindex(steps).dropna(subset=["f1_strict_mean"])
        if sub.empty:
            continue
        err_hi = (sub["f1_strict_ci_high"] - sub["f1_strict_mean"]).clip(lower=0.0)
        err_lo = (sub["f1_strict_mean"] - sub["f1_strict_ci_low"]).clip(lower=0.0)
        fig.add_trace(
            go.Scatter(
                x=sub.index.tolist(),
                y=sub["f1_strict_mean"].tolist(),
                error_y=dict(type="data", symmetric=False, array=err_hi.tolist(), arrayminus=err_lo.tolist()),
                mode="lines+markers",
                name=m,
                line=dict(width=2.4, color=palette[idx % len(palette)]),
                marker=dict(size=7),
            )
        )

    # Add Baseline: all as dashed reference
    sub_all = df[df["method"] == "Baseline: all"].set_index("step_id").reindex(steps).dropna(subset=["f1_strict_mean"])
    if not sub_all.empty:
        fig.add_trace(
            go.Scatter(
                x=sub_all.index.tolist(),
                y=sub_all["f1_strict_mean"].tolist(),
                mode="lines",
                name="Baseline: all",
                line=dict(width=1.8, dash="dash", color="#94A3B8"),
            )
        )

    fig.update_layout(
        title=dict(text="F1 Strict Across Steps (20-seed mean ± 95% CI)", font=dict(size=16, color=COLORS["truth"])),
        xaxis=dict(title="Step preset", type="category", categoryorder="array", categoryarray=steps),
        yaxis=dict(title="F1 strict", range=[-0.03, 1.08]),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        height=410,
        margin=dict(l=45, r=20, t=55, b=45),
    )
    return fig


def plot_weighted_matrix(
    mat: np.ndarray,
    row_labels: List[str],
    col_labels: List[str],
    title: str,
    subtitle: str = "Rows = cause, columns = effect",
    height: int = 340,
    focus: bool = False,
) -> go.Figure:
    """Heatmap for weighted matrices (VAR, A, C, HMM transition, do(X))."""
    vmax = float(np.max(np.abs(mat))) if mat.size else 1.0
    vmax = max(vmax, 1e-6)
    text_mat = [[fmt_score(mat[i, j]) for j in range(mat.shape[1])] for i in range(mat.shape[0])]
    fig = go.Figure(
        data=go.Heatmap(
            z=mat,
            x=col_labels,
            y=row_labels,
            zmin=-vmax,
            zmax=vmax,
            colorscale=[[0.0, COLORS["wrong"]], [0.5, "#FFFFFF"], [1.0, FOUND_ACCESSIBLE_COLOR]],
            text=text_mat,
            texttemplate="%{text}",
            textfont=dict(size=(14 if focus else 12), color=COLORS["truth"]),
            xgap=2,
            ygap=2,
        )
    )
    sub_html = _matrix_subtitle_html(subtitle, font_px=(12.5 if focus else 11.5))
    x_cfg: Dict[str, Any] = dict(side="top", tickfont=dict(size=(13.5 if focus else 12)))
    y_cfg: Dict[str, Any] = dict(autorange="reversed", tickfont=dict(size=(13.5 if focus else 12)))
    if focus and mat.ndim == 2 and mat.shape[0] == mat.shape[1]:
        x_cfg["constrain"] = "domain"
        y_cfg.update(scaleanchor="x", scaleratio=1.0, constrain="domain")
    fig.update_layout(
        title=dict(text=f"<b>{title}</b>{sub_html}", font=dict(size=(16 if focus else 14), color=COLORS["truth"]), y=0.97, yanchor="top"),
        xaxis=x_cfg,
        yaxis=y_cfg,
        plot_bgcolor="#D9E2EC",
        paper_bgcolor="#FFFFFF",
        height=height,
        margin=dict(l=60, r=20, t=(104 if focus else 92), b=20),
    )
    return fig


def plot_dbn_unrolled(truth: TrueGraphResult, switches: SimSwitches) -> go.Figure:
    """Two-slice Dynamic Bayesian Network (t-1 -> t) visualization (Tab 6 Panel C)."""
    fig = go.Figure()
    vars_list = truth.variables
    hidden_set = set(truth.hidden_vars)
    n = len(vars_list)
    y_pos = {v: float(n - 1 - i) for i, v in enumerate(vars_list)}

    # Draw edges across slices (lag >= 1) and within slice t (lag == 0)
    for (src, dst), lags in truth.lagged_edges.items():
        for lag in lags:
            is_self = src == dst
            color = "#9AA8BC" if (src in hidden_set or dst in hidden_set) else (
                "#CBD5E1" if is_self else (COLORS["found"] if lag == 0 else COLORS["truth"])
            )
            if lag == 0:
                # Within slice t (curved vertical arrow on right)
                x0, y0 = 2.13, y_pos[src]
                x2, y2 = 2.13, y_pos[dst]
                span = abs(y0 - y2)
                p1 = (2.45 + 0.18 * span, 0.5 * (y0 + y2))
                xs, ys = _quadratic_bezier((x0, y0), p1, (x2, y2), n_pts=24)
            else:
                # Across slices: t-1 (x=0) -> t (x=2)
                xs = np.linspace(0.18, 1.82, 12)
                ys = np.linspace(y_pos[src], y_pos[dst], 12)
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines",
                    line=dict(color=color, width=1.6 if is_self else 2.4, dash="dot" if is_self else "solid"),
                    hoverinfo="text",
                    text=f"{src}[t-{lag}] → {dst}[t]" if lag > 0 else f"{src}[t] → {dst}[t]",
                    showlegend=False,
                )
            )
            fig.add_annotation(
                x=xs[-1],
                y=ys[-1],
                ax=xs[-3],
                ay=ys[-3],
                xref="x",
                yref="y",
                axref="x",
                ayref="y",
                showarrow=True,
                arrowhead=3,
                arrowsize=1.1,
                arrowwidth=1.5 if is_self else 2.0,
                arrowcolor=color,
            )

    # Nodes in slice t-1 and slice t
    for x_slice, label in [(0.0, "t − 1"), (2.0, "t")]:
        for var in vars_list:
            is_hid = var in hidden_set
            fig.add_trace(
                go.Scatter(
                    x=[x_slice],
                    y=[y_pos[var]],
                    mode="markers+text",
                    marker=dict(
                        size=34,
                        color=COLORS["hidden"] if is_hid else "#FFFFFF",
                        line=dict(color="#8A99AE" if is_hid else COLORS["truth"], width=2),
                    ),
                    text=[_node_label(var)],
                    textposition="middle center",
                    textfont=dict(size=12, color="#6B7A90" if is_hid else COLORS["truth"]),
                    showlegend=False,
                )
            )
        fig.add_annotation(
            x=x_slice,
            y=n - 0.2,
            text=f"<b>Slice {label}</b>",
            showarrow=False,
            font=dict(size=13, color=COLORS["truth"]),
        )

    fig.update_layout(
        title=dict(text="Unrolled Dynamic Bayesian Network (Two Time Slices)", font=dict(size=15, color=COLORS["truth"])),
        xaxis=dict(visible=False, range=[-0.6, 3.4]),
        yaxis=dict(visible=False, range=[-0.7, n + 0.3]),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        height=max(360, 58 * n),
        margin=dict(l=10, r=10, t=45, b=10),
    )
    return fig


def plot_kalman_recovery(kf_res: Dict[str, Any], max_points: int = 350) -> go.Figure:
    """Step 6: True hidden T vs Kalman estimate ±2σ and noisy sensor y."""
    sl = slice(0, min(max_points, len(kf_res["T_true"])))
    t = np.arange(sl.stop)
    T_true = kf_res["T_true"][sl]
    T_hat = kf_res["T_hat"][sl]
    T_std = kf_res["T_std"][sl]
    y = kf_res["y"][sl]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([t, t[::-1]]),
            y=np.concatenate([T_hat + 2 * T_std, (T_hat - 2 * T_std)[::-1]]),
            fill="toself",
            fillcolor="rgba(30, 100, 200, 0.18)",
            line=dict(color="rgba(0,0,0,0)"),
            name="Kalman ±2σ band",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=t,
            y=y,
            mode="markers",
            marker=dict(size=4, color="#9AA8BC", opacity=0.65),
            name="Sensor y (observed)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=t,
            y=T_true,
            mode="lines",
            line=dict(color=COLORS["truth"], width=2.0),
            name="True T (hidden)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=t,
            y=T_hat,
            mode="lines",
            line=dict(color=COLORS["found"], width=2.0, dash="dash"),
            name="Kalman estimate T̂",
        )
    )
    fig.update_layout(
        title=dict(
            text=(
                f"Hidden Tension Recovery (Kalman RMSE={kf_res['rmse_kalman']:.4f} vs "
                f"raw sensor y RMSE={kf_res['rmse_raw_y']:.4f}, 2σ coverage={fmt_pct(kf_res['coverage_2sigma'])})"
            ),
            font=dict(size=14, color=COLORS["truth"]),
        ),
        xaxis=dict(title="Sample index t"),
        yaxis=dict(title="Web tension"),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        height=370,
        margin=dict(l=45, r=20, t=55, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0),
    )
    return fig


def plot_hmm_decoding(hmm_res: Dict[str, Any], max_points: int = 800) -> go.Figure:
    """Step 6b: True roller-wear mode vs 2-state Gaussian HMM decoded mode."""
    n = min(max_points, len(hmm_res["decoded_mode"]))
    t = np.arange(n)
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=["Roller Wear Mode (0 = Healthy, 1 = Worn)", "Upstream Roller Residual r_v"],
    )
    if hmm_res["true_mode"] is not None:
        fig.add_trace(
            go.Scatter(
                x=t,
                y=hmm_res["true_mode"][:n],
                mode="lines",
                line=dict(color=COLORS["truth"], width=2.4),
                name="True mode",
            ),
            row=1,
            col=1,
        )
    fig.add_trace(
        go.Scatter(
            x=t,
            y=hmm_res["decoded_mode"][:n],
            mode="lines",
            line=dict(color=COLORS["wrong"], width=2.0, dash="dash"),
            name="HMM decoded mode",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=t,
            y=hmm_res["residuals_v"][:n],
            mode="lines",
            line=dict(color=COLORS["found"], width=1.3),
            name="v residual",
        ),
        row=2,
        col=1,
    )
    fig.update_layout(
        title=dict(
            text=f"Step 6b HMM Decoding (accuracy={fmt_pct(hmm_res['accuracy'])}, balanced={fmt_pct(hmm_res['balanced_accuracy'])})",
            font=dict(size=14, color=COLORS["truth"]),
        ),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        height=390,
        margin=dict(l=45, r=20, t=55, b=40),
    )
    return fig


def plot_confusion_matrix(conf: np.ndarray, labels: List[str], title: str) -> go.Figure:
    """Step 7 fault classification confusion matrix."""
    fig = go.Figure(
        data=go.Heatmap(
            z=conf,
            x=labels,
            y=labels,
            colorscale=[[0.0, "#FFFFFF"], [1.0, COLORS["found"]]],
            text=conf.astype(str),
            texttemplate="%{text}",
            textfont=dict(size=13, color=COLORS["truth"]),
            showscale=False,
            xgap=2,
            ygap=2,
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=COLORS["truth"])),
        xaxis=dict(title="Predicted fault", side="top"),
        yaxis=dict(title="True fault", autorange="reversed"),
        plot_bgcolor="#D9E2EC",
        paper_bgcolor="#FFFFFF",
        height=340,
        margin=dict(l=110, r=20, t=75, b=20),
    )
    return fig


# ---------------------------------------------------------------------------
# Teaching ('How it works') Step-by-Step Visualizers
# ---------------------------------------------------------------------------
def plot_teaching_flowchart(stages: List[str], active_idx: int) -> go.Figure:
    """Vertical stage flowchart with the active stage highlighted in UGent blue."""
    fig = go.Figure()
    n = len(stages)
    for idx, label in enumerate(stages):
        y = n - 1 - idx
        is_act = idx == active_idx
        is_done = idx < active_idx
        fill = COLORS["found"] if is_act else ("#E8F0FC" if is_done else "#F8FAFC")
        border = COLORS["truth"] if is_act else ("#9CC0EE" if is_done else "#CBD5E1")
        txt_col = "#FFFFFF" if is_act else COLORS["truth"]

        fig.add_shape(
            type="rect",
            x0=0.05, x1=0.95, y0=y - 0.34, y1=y + 0.34,
            fillcolor=fill,
            line=dict(color=border, width=2.4 if is_act else 1.4),
        )
        fig.add_annotation(
            x=0.50, y=y,
            text=f"<b>{label}</b>" if is_act else label,
            showarrow=False,
            font=dict(size=13, color=txt_col),
        )
        if idx < n - 1:
            fig.add_annotation(
                x=0.50, y=y - 0.62,
                ax=0.50, ay=y - 0.36,
                xref="x", yref="y", axref="x", ayref="y",
                showarrow=True,
                arrowhead=3,
                arrowsize=1.2,
                arrowwidth=1.8,
                arrowcolor=COLORS["found"] if is_done else "#94A3B8",
            )

    fig.update_layout(
        title=dict(text="Algorithm Stages", font=dict(size=14, color=COLORS["truth"])),
        xaxis=dict(visible=False, range=[0, 1]),
        yaxis=dict(visible=False, range=[-0.6, n - 0.4]),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        height=max(260, 88 * n),
        margin=dict(l=8, r=8, t=40, b=8),
    )
    return fig


def plot_teaching_graph_frame(
    variables: List[str],
    adj: np.ndarray,
    undecided: np.ndarray,
    highlight_edge: Optional[Tuple[str, str]] = None,
    highlight_kind: str = "none",
    highlight_cond: Optional[List[str]] = None,
    title: str = "Evolving Graph",
) -> go.Figure:
    """Plot current step of an algorithm's evolving graph with highlighted test edge & Z nodes."""
    fig = go.Figure()
    cond_set = set(highlight_cond or [])
    n = len(variables)
    # Circle layout (in production-line order): with a complete starting graph, curved production-line
    # edges ran through other nodes; straight chords on a circle never do.
    order = [v for v in NODE_POS if v in variables] + [v for v in variables if v not in NODE_POS]
    POS = {
        v: (1.6 * np.cos(np.pi / 2 - 2 * np.pi * k / len(order)), 1.6 * np.sin(np.pi / 2 - 2 * np.pi * k / len(order)))
        for k, v in enumerate(order)
    }

    def _chord(src: str, dst: str, n_pts: int = 21):
        p0, p2 = np.array(POS[src]), np.array(POS[dst])
        d = p2 - p0
        L = max(float(np.hypot(*d)), 1e-9)
        r = 0.26  # node radius in data units: stop lines at the node border
        a = p0 + d * (r / L)
        b = p2 - d * (r / L)
        t = np.linspace(0.0, 1.0, n_pts)
        return a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t

    # Undirected / skeleton edges
    for i in range(n):
        for j in range(i + 1, n):
            if undecided[i, j] == 1 or undecided[j, i] == 1:
                src, dst = variables[i], variables[j]
                xs, ys = _chord(src, dst)
                fig.add_trace(
                    go.Scatter(
                        x=xs, y=ys, mode="lines",
                        line=dict(color=COLORS["undecided"], width=2.4, dash="solid"),
                        hoverinfo="text", text=f"{src} — {dst} (undirected/candidate)",
                        showlegend=False,
                    )
                )

    # Directed edges
    for i in range(n):
        for j in range(n):
            if i == j or adj[i, j] == 0:
                continue
            src, dst = variables[i], variables[j]
            xs, ys = _chord(src, dst)
            is_hi = highlight_edge == (src, dst) and highlight_kind in ("add", "orient")
            col = COLORS["found"] if is_hi else COLORS["truth"]
            fig.add_trace(
                go.Scatter(
                    x=xs, y=ys, mode="lines",
                    line=dict(color=col, width=3.6 if is_hi else 2.5),
                    hoverinfo="text", text=f"{src} → {dst}",
                    showlegend=False,
                )
            )
            fig.add_annotation(
                x=xs[-1], y=ys[-1], ax=xs[-3], ay=ys[-3],
                xref="x", yref="y", axref="x", ayref="y",
                showarrow=True, arrowhead=3, arrowsize=1.3,
                arrowwidth=2.4 if is_hi else 1.9, arrowcolor=col,
            )

    # Highlighted edge currently being tested or removed
    if highlight_edge is not None and highlight_edge[0] in POS and highlight_edge[1] in POS:
        src, dst = highlight_edge
        xs, ys = _chord(src, dst)
        if highlight_kind == "remove":
            fig.add_trace(
                go.Scatter(
                    x=xs, y=ys, mode="lines",
                    line=dict(color=COLORS["wrong"], width=3.5, dash="dot"),
                    hoverinfo="text", text=f"Removed: {src} — {dst}",
                    showlegend=False,
                )
            )
        elif highlight_kind == "test":
            fig.add_trace(
                go.Scatter(
                    x=xs, y=ys, mode="lines",
                    line=dict(color=COLORS["chain"], width=3.6, dash="dash"),
                    hoverinfo="text", text=f"Testing: {src} → {dst}",
                    showlegend=False,
                )
            )

    # Nodes (conditioning set highlighted in UGent yellow)
    for var in variables:
        x, y = POS[var]
        in_z = var in cond_set
        fig.add_trace(
            go.Scatter(
                x=[x], y=[y], mode="markers+text",
                marker=dict(
                    size=40,
                    color=COLORS["chain"] if in_z else "#FFFFFF",
                    line=dict(color=COLORS["truth"], width=2.8 if in_z else 2.2),
                ),
                text=[_node_label(var)],
                textposition="middle center",
                textfont=dict(size=13, color=COLORS["truth"]),
                hoverinfo="text",
                hovertext=f"{var} (in conditioning/focus set)" if in_z else var,
                showlegend=False,
            )
        )

    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=COLORS["truth"])),
        xaxis=dict(visible=False, range=[-2.1, 2.1]),
        yaxis=dict(visible=False, range=[-2.0, 2.0], scaleanchor="x", scaleratio=1.0),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        height=420,
        margin=dict(l=10, r=10, t=42, b=10),
    )
    return fig


def plot_granger_residuals_frame(detail: Dict[str, Any]) -> go.Figure:
    """Side-by-side restricted vs full VAR prediction residuals for one Granger test."""
    res_r = detail["res_restricted"]
    res_f = detail["res_full"]
    t = np.arange(len(res_r))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=t, y=res_r, mode="lines",
            line=dict(color=COLORS["wrong"], width=1.6),
            name=f"Restricted (without {detail['cause']}, MSE={detail['mse_restricted']:.4f})",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=t, y=res_f, mode="lines",
            line=dict(color=COLORS["found"], width=1.6),
            name=f"Full (with {detail['cause']}, MSE={detail['mse_full']:.4f})",
        )
    )
    fig.update_layout(
        title=dict(
            text=f"Granger Residual Comparison: {detail['cause']} → {detail['effect']} (F = {detail['f_stat']:.1f}, q = {detail['q_val']:.4f})",
            font=dict(size=13.5, color=COLORS["truth"]),
        ),
        xaxis=dict(title="Sample index"),
        yaxis=dict(title=f"Prediction error on {detail['effect']}"),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        height=270,
        margin=dict(l=45, r=15, t=45, b=35),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0),
    )
    return fig


def plot_event_shifts_frame(detail: Dict[str, Any]) -> go.Figure:
    """Overlaid histogram of stepped shifts vs calm placebo shift distribution."""
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=detail["placebo_shifts"],
            name="50 calm placebos (no step)",
            marker_color=COLORS["missed"],
            opacity=0.75,
            nbinsx=16,
        )
    )
    fig.add_trace(
        go.Histogram(
            x=detail["step_shifts"],
            name=f"30 runs stepping {detail['cause']}",
            marker_color=COLORS["found"],
            opacity=0.72,
            nbinsx=16,
        )
    )
    fig.update_layout(
        barmode="overlay",
        title=dict(
            text=f"Before/After Shift Distribution on {detail['effect']} (mean diff = {detail['mean_diff']:+.3f}, q = {detail['q_val']:.4f})",
            font=dict(size=13.5, color=COLORS["truth"]),
        ),
        xaxis=dict(title=f"Post-step minus pre-step shift in {detail['effect']}"),
        yaxis=dict(title="Run count"),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        height=270,
        margin=dict(l=45, r=15, t=45, b=35),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0),
    )
    return fig


def plot_kalman_step_frame(detail: Dict[str, Any]) -> go.Figure:
    """Zoomed live Kalman predict/update window up to sample t."""
    kf = detail["kf"]
    t_now = int(detail["t"])
    lo = int(detail["window_lo"])
    phase = detail["phase"]
    ts = np.arange(lo, t_now + 1)

    T_true = kf["T_true"][lo : t_now + 1]
    T_hat = kf["T_hat"][lo : t_now + 1].copy()
    T_std = kf["T_std"][lo : t_now + 1].copy()
    y = kf["y"][lo : t_now + 1]

    # On predict phase, show prior T_pred[t_now] and widened uncertainty before assimilating y[t_now]
    if phase == "predict":
        T_hat[-1] = kf["T_pred"][t_now]
        T_std[-1] = float(np.sqrt((kf["a_T_true"] * T_std[-2]) ** 2 + (kf["rmse_raw_y"]) ** 2)) if len(T_std) > 1 else T_std[-1] * 1.4

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([ts, ts[::-1]]),
            y=np.concatenate([T_hat + 2 * T_std, (T_hat - 2 * T_std)[::-1]]),
            fill="toself",
            fillcolor="rgba(30, 100, 200, 0.22)",
            line=dict(color="rgba(0,0,0,0)"),
            name="±2σ uncertainty band",
        )
    )
    fig.add_trace(go.Scatter(x=ts, y=T_true, mode="lines+markers", line=dict(color=COLORS["truth"], width=2.2), name="True hidden T"))
    fig.add_trace(go.Scatter(x=ts, y=T_hat, mode="lines+markers", line=dict(color=COLORS["found"], width=2.2, dash="dash"), name="Kalman estimate"))
    y_show_end = t_now if phase == "predict" else t_now + 1
    fig.add_trace(
        go.Scatter(
            x=np.arange(lo, y_show_end),
            y=kf["y"][lo:y_show_end],
            mode="markers",
            marker=dict(size=8, color=COLORS["wrong"], symbol="x"),
            name="Observed sensor y",
        )
    )
    fig.update_layout(
        title=dict(
            text=f"Kalman Filter at t = {t_now} ({phase.upper()} phase)",
            font=dict(size=14.5, color=COLORS["truth"]),
        ),
        xaxis=dict(title="Sample index t", range=[lo - 0.5, t_now + 1.5]),
        yaxis=dict(title="Web tension T"),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        height=350,
        margin=dict(l=45, r=15, t=45, b=35),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0),
    )
    return fig


def _wrap_plotly_title(text: str, max_line: int = 28) -> str:
    """Wrap long Plotly titles cleanly onto 2 lines so subplot titles never overlap."""
    if "<br>" in text or len(text) <= max_line:
        return text
    if " [" in text:
        return text.replace(" [", "<br>[", 1)
    words = text.split()
    line1, line2 = [], []
    cur = 0
    for w in words:
        if not line2 and (cur == 0 or cur + 1 + len(w) <= max_line):
            line1.append(w)
            cur += len(w) + (1 if cur else 0)
        else:
            line2.append(w)
    if line2:
        return " ".join(line1) + "<br>" + " ".join(line2)
    return text


def plot_not_run_placeholder(
    ws_name: str,
    method_lbl: str,
    height: int = 360,
) -> go.Figure:
    """Empty framed card shown in Compare when a method did not run in a workspace."""
    fig = go.Figure()
    fig.add_shape(
        type="rect",
        x0=0.05, x1=0.95, y0=0.10, y1=0.90,
        fillcolor="#F8FAFD",
        line=dict(color="#CBD5E1", width=1.6, dash="dash"),
    )
    fig.add_annotation(
        x=0.5, y=0.55,
        text="<b>Not run in this workspace</b>",
        showarrow=False,
        font=dict(size=14, color="#64748B"),
    )
    fig.add_annotation(
        x=0.5, y=0.40,
        text=method_lbl,
        showarrow=False,
        font=dict(size=11.5, color="#94A3B8"),
    )
    t_wrapped = _wrap_plotly_title(ws_name, max_line=26)
    fig.update_layout(
        title=dict(
            text=f"<b>{t_wrapped}</b>{_matrix_subtitle_html('not run', font_px=11.5)}",
            font=dict(size=13.5, color=COLORS["truth"]),
        ),
        xaxis=dict(visible=False, range=[0, 1]),
        yaxis=dict(visible=False, range=[0, 1]),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        margin=dict(l=16, r=16, t=98, b=16),
        height=height,
    )
    return fig


def plot_workspace_diff_matrix(
    diff_info: Dict[str, Any],
    height: int = 390,
    focus: bool = False,
) -> go.Figure:
    """Difference matrix between two workspaces A and B for one method."""
    vars_list = diff_info["variables"]
    status = diff_info["status"]
    counts = diff_info["counts"]
    name_a = diff_info["name_a"]
    name_b = diff_info["name_b"]
    n = len(vars_list)

    code_order = ["empty", "diag", "unavailable", "same_both", "only_a", "only_b"]
    col_map = {
        "empty": "#FFFFFF",
        "diag": "#F4F6FA",
        "unavailable": COLORS["hidden"],
        "same_both": FOUND_ACCESSIBLE_COLOR,
        "only_a": COLORS["wrong"],
        "only_b": "#2E8B57",
    }
    sym_map = {"same_both": "=", "only_a": "A", "only_b": "B"}
    sym_col_map = {"same_both": "#FFFFFF", "only_a": "#0E2A52", "only_b": "#FFFFFF"}
    code_idx = {k: i for i, k in enumerate(code_order)}

    scale: List[List[Any]] = []
    nc = len(code_order)
    for i, key in enumerate(code_order):
        scale.append([i / nc, col_map[key]])
        scale.append([(i + 1) / nc, col_map[key]])

    z = np.zeros((n, n), dtype=float)
    hover_mat = [["" for _ in range(n)] for _ in range(n)]
    for i, src in enumerate(vars_list):
        for j, dst in enumerate(vars_list):
            st = status[i][j]
            z[i, j] = code_idx.get(st, 0) + 0.5
            if st == "same_both":
                desc = f"Drawn in BOTH A ({name_a}) and B ({name_b})"
            elif st == "only_a":
                desc = f"Drawn ONLY in A ({name_a})"
            elif st == "only_b":
                desc = f"Drawn ONLY in B ({name_b})"
            elif st == "unavailable":
                desc = "Variable not observed in both workspaces"
            elif st == "diag":
                desc = "Diagonal (excluded)"
            else:
                desc = "Not drawn in either workspace"
            hover_mat[i][j] = f"<b>{src} → {dst}</b><br>{desc}"

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=vars_list,
            y=vars_list,
            zmin=0,
            zmax=nc,
            colorscale=scale,
            showscale=False,
            hoverinfo="text",
            hovertext=hover_mat,
            xgap=2,
            ygap=2,
        )
    )
    sym_sz = 16 if focus else 13
    for i, src in enumerate(vars_list):
        for j, dst in enumerate(vars_list):
            st = status[i][j]
            sym = sym_map.get(st, "")
            if sym:
                fig.add_annotation(
                    x=dst,
                    y=src,
                    text=f"<b>{sym}</b>",
                    showarrow=False,
                    font=dict(size=sym_sz, color=sym_col_map.get(st, "#FFFFFF")),
                )

    cap = (
        f"Same (=): {counts['same_both']} · "
        f"Only in A: {counts['only_a']} · "
        f"Only in B: {counts['only_b']}"
    )
    dx_cfg: Dict[str, Any] = dict(side="top", tickfont=dict(size=(14 if focus else 12)))
    dy_cfg: Dict[str, Any] = dict(autorange="reversed", tickfont=dict(size=(14 if focus else 12)))
    if focus:
        dx_cfg["constrain"] = "domain"
        dy_cfg.update(scaleanchor="x", scaleratio=1.0, constrain="domain")
    fig.update_layout(
        title=dict(
            text=f"<b>Difference Matrix (A vs B)</b>{_matrix_subtitle_html(cap, font_px=(13.0 if focus else 11.5))}",
            font=dict(size=(16.5 if focus else 14), color=COLORS["truth"]),
            y=0.97,
            yanchor="top",
        ),
        xaxis=dx_cfg,
        yaxis=dy_cfg,
        plot_bgcolor="#D9E2EC",
        paper_bgcolor="#FFFFFF",
        margin=dict(l=35, r=16, t=(124 if focus else 112), b=16),
        height=height,
    )
    return fig


def plot_compare_scores_bar(
    long_df: pd.DataFrame,
    metric: str = "f1_strict",
    ref_workspace: Optional[str] = None,
) -> go.Figure:
    """Grouped bar chart comparing workspaces per method, with optional reference deltas."""
    metric_meta = {
        "f1_strict": ("F1 strict (higher is better)", [0.0, 1.22], False, False),
        "f1_lenient": ("F1 lenient (higher is better)", [0.0, 1.22], False, False),
        "shd": ("SHD — Structural Hamming Distance (lower is better)", None, True, True),
    }
    y_title, y_range, lower_is_better, is_int = metric_meta.get(metric, ("Score", None, False, False))

    palette = [
        FOUND_ACCESSIBLE_COLOR,
        COLORS["truth"],
        COLORS["wrong"],
        "#2E8B57",
        "#8B5CF6",
        "#0EA5E9",
        "#D946EF",
        "#64748B",
    ]
    tone_text_color = {
        "better": "#166534",
        "worse": "#C2410C",
        "neutral": "#475569",
        "ref": COLORS["truth"],
    }
    fig = go.Figure()
    if long_df.empty:
        return fig

    methods_order = list(dict.fromkeys(long_df["method_label"].tolist()))
    ws_order = list(dict.fromkeys(long_df["workspace"].tolist()))
    x_wrapped = [_wrap_plotly_title(m, max_line=20) for m in methods_order]

    ref_vals: Dict[str, float] = {}
    if ref_workspace and ref_workspace in ws_order:
        sub_ref = long_df[long_df["workspace"] == ref_workspace].set_index("method_label")
        for m in methods_order:
            if m in sub_ref.index and pd.notna(sub_ref.loc[m, metric]):
                ref_vals[m] = float(sub_ref.loc[m, metric])

    sep = "<br>" if len(ws_order) >= 3 else " "
    tol = 0.0 if is_int else 0.02

    for idx, ws_name in enumerate(ws_order):
        sub = long_df[long_df["workspace"] == ws_name].set_index("method_label")
        ys: List[Optional[float]] = []
        txt: List[str] = []
        txt_cols: List[str] = []
        for m in methods_order:
            v = float(sub.loc[m, metric]) if (m in sub.index and pd.notna(sub.loc[m, metric])) else None
            ys.append(v)
            if v is None:
                txt.append("")
                txt_cols.append("#475569")
                continue
            v_str = f"{v:.0f}" if is_int else fmt_score(v)
            if ref_workspace and ws_name == ref_workspace:
                txt.append(f"<b>{v_str}</b>{sep}(ref)")
                txt_cols.append(tone_text_color["ref"])
            elif ref_workspace and m in ref_vals:
                d_str, tone = fmt_delta(v - ref_vals[m], lower_is_better=lower_is_better, tol=tol, is_int=is_int)
                txt.append(f"<b>{v_str}</b>{sep}({d_str})")
                txt_cols.append(tone_text_color[tone])
            else:
                txt.append(v_str)
                txt_cols.append("#0E2A52")

        bar_name = f"{ws_name} (ref)" if (ref_workspace and ws_name == ref_workspace) else ws_name
        fig.add_trace(
            go.Bar(
                name=bar_name,
                x=x_wrapped,
                y=ys,
                marker_color=palette[idx % len(palette)],
                text=txt,
                textposition="outside",
                textfont=dict(size=11, color=txt_cols),
                cliponaxis=False,
            )
        )

    title_sub = (
        _matrix_subtitle_html(
            f"Reference: {ref_workspace} · Green = better · Orange = worse · Grey = within ±0.02",
            font_px=11.5,
        )
        if ref_workspace
        else ""
    )
    fig.update_layout(
        barmode="group",
        title=dict(text=f"<b>Scores Across Workspaces — {y_title}</b>{title_sub}", font=dict(size=15, color=COLORS["truth"])),
        xaxis=dict(tickfont=dict(size=11.5)),
        yaxis=dict(title=y_title, range=y_range),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        height=430,
        margin=dict(l=55, r=20, t=78, b=88),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="left", x=0.0),
        bargap=0.22,
    )
    return fig


def plot_compare_variable_timeseries(
    workspaces: List[Any],
    variable: str,
    max_points: int = 600,
) -> go.Figure:
    """Stacked shared-x time-series comparison of one variable across workspaces."""
    valid = [
        ws
        for ws in workspaces
        if ws.data_is_fresh() and ws.sim_result is not None and variable in ws.sim_result.data_full.columns
    ]
    if not valid:
        return go.Figure()
    n = len(valid)
    titles = [
        f"{ws.name} — {variable}" + (" (hidden)" if variable in ws.sim_result.truth.hidden_vars else "")
        for ws in valid
    ]
    fig = make_subplots(
        rows=n,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=max(0.04, 0.12 / max(n, 1)),
        subplot_titles=titles,
    )
    palette = [COLORS["found"], COLORS["truth"], COLORS["wrong"], "#2E8B57", "#8B5CF6", "#0EA5E9"]
    for idx, ws in enumerate(valid, start=1):
        df = ws.sim_result.data_full.iloc[:max_points]
        is_hid = variable in ws.sim_result.truth.hidden_vars
        fig.add_trace(
            go.Scatter(
                x=np.arange(len(df)),
                y=df[variable].to_numpy(dtype=float),
                mode="lines",
                line=dict(
                    color="#7C8DA6" if is_hid else palette[(idx - 1) % len(palette)],
                    width=1.7,
                    dash="dash" if is_hid else "solid",
                ),
                name=ws.name,
                showlegend=False,
            ),
            row=idx,
            col=1,
        )
    fig.update_layout(
        title=dict(
            text=f"Signal '{variable}' Across Workspaces (first {max_points} samples)",
            font=dict(size=15.5, color=COLORS["truth"]),
        ),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        height=max(280, 150 * n),
        margin=dict(l=50, r=20, t=58, b=40),
    )
    fig.update_xaxes(title_text="Sample index t", row=n, col=1)
    return fig


# ---------------------------------------------------------------------------
# Parameter Sweep & Arrow Stability Charts (Part C)
# ---------------------------------------------------------------------------
def _hex_to_rgba(hex_col: str, alpha: float) -> str:
    h = hex_col.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r}, {g}, {b}, {alpha})"


def plot_sweep_f1_curve(
    agg_df: pd.DataFrame,
    param_label: str,
    metric: str = "f1_strict",
    use_log_x: bool = False,
) -> go.Figure:
    """Line chart of mean F1 (± 95% band) vs swept setting with dashed baselines (Part C1)."""
    fig = go.Figure()
    if agg_df.empty:
        return fig

    palette = [
        COLORS["found"],
        COLORS["truth"],
        COLORS["wrong"],
        "#2E8B57",
        "#8B5CF6",
        "#0EA5E9",
        "#D946EF",
        "#64748B",
    ]
    mean_col = f"{metric}_mean"
    lo_col = f"{metric}_ci_low"
    hi_col = f"{metric}_ci_high"
    m_title = "F1 strict" if metric == "f1_strict" else "F1 lenient"

    methods = [m for m in dict.fromkeys(agg_df["method"].tolist()) if not str(m).startswith("Baseline:")]
    for idx, m in enumerate(methods):
        sub = agg_df[agg_df["method"] == m].dropna(subset=[mean_col]).sort_values("param_value")
        if sub.empty:
            continue
        xs = sub["param_value"].tolist()
        ys = sub[mean_col].tolist()
        lo = sub[lo_col].clip(lower=0.0, upper=1.0).tolist()
        hi = sub[hi_col].clip(lower=0.0, upper=1.0).tolist()
        col = palette[idx % len(palette)]
        lbl = str(sub["method_label"].iloc[0])

        fig.add_trace(
            go.Scatter(
                x=xs + xs[::-1],
                y=hi + lo[::-1],
                fill="toself",
                fillcolor=_hex_to_rgba(col, 0.14),
                line=dict(color="rgba(0,0,0,0)"),
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines+markers",
                name=lbl,
                line=dict(color=col, width=2.6),
                marker=dict(size=7),
            )
        )

    # Trivial baselines as dashed reference lines
    for b_name, dash_style, b_col in (
        ("Baseline: all", "dash", "#94A3B8"),
        ("Baseline: empty", "dot", "#CBD5E1"),
    ):
        sub_b = agg_df[agg_df["method"] == b_name].dropna(subset=[mean_col]).sort_values("param_value")
        if not sub_b.empty:
            fig.add_trace(
                go.Scatter(
                    x=sub_b["param_value"].tolist(),
                    y=sub_b[mean_col].tolist(),
                    mode="lines",
                    name=b_name,
                    line=dict(color=b_col, width=2.0, dash=dash_style),
                )
            )

    all_x = agg_df["param_value"].dropna().tolist()
    x_type = "log" if (use_log_x and all(float(x) > 0 for x in all_x)) else "linear"

    fig.update_layout(
        title=dict(text=f"{m_title} vs {param_label} (mean ± 95% CI)", font=dict(size=15.5, color=COLORS["truth"])),
        xaxis=dict(title=param_label, type=x_type),
        yaxis=dict(title=m_title, range=[-0.04, 1.08]),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        height=400,
        margin=dict(l=52, r=20, t=58, b=75),
        legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="left", x=0.0),
    )
    return fig


def plot_sweep_count_curve(
    agg_df: pd.DataFrame,
    param_label: str,
    count_col: str = "wrong",
    use_log_x: bool = False,
) -> go.Figure:
    """Line chart of a chosen arrow count (wrong, missed, chain, undecided) vs setting (Part C1)."""
    fig = go.Figure()
    if agg_df.empty:
        return fig

    palette = [
        COLORS["found"],
        COLORS["truth"],
        COLORS["wrong"],
        "#2E8B57",
        "#8B5CF6",
        "#0EA5E9",
        "#D946EF",
        "#64748B",
    ]
    label_map = {
        "wrong": "Wrong arrows (FP)",
        "missed": "Missed arrows (FN)",
        "chain": "Chain arrows (indirect)",
        "undecided": "Undecided marks",
    }
    mean_col = f"{count_col}_mean"
    lo_col = f"{count_col}_ci_low"
    hi_col = f"{count_col}_ci_high"
    y_lbl = label_map.get(count_col, count_col)

    methods = [m for m in dict.fromkeys(agg_df["method"].tolist()) if not str(m).startswith("Baseline:")]
    for idx, m in enumerate(methods):
        sub = agg_df[agg_df["method"] == m].dropna(subset=[mean_col]).sort_values("param_value")
        if sub.empty:
            continue
        xs = sub["param_value"].tolist()
        ys = sub[mean_col].tolist()
        lo = sub[lo_col].clip(lower=0.0).tolist()
        hi = sub[hi_col].clip(lower=0.0).tolist()
        col = palette[idx % len(palette)]
        lbl = str(sub["method_label"].iloc[0])

        fig.add_trace(
            go.Scatter(
                x=xs + xs[::-1],
                y=hi + lo[::-1],
                fill="toself",
                fillcolor=_hex_to_rgba(col, 0.14),
                line=dict(color="rgba(0,0,0,0)"),
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines+markers",
                name=lbl,
                line=dict(color=col, width=2.4),
                marker=dict(size=7),
            )
        )

    all_x = agg_df["param_value"].dropna().tolist()
    x_type = "log" if (use_log_x and all(float(x) > 0 for x in all_x)) else "linear"

    fig.update_layout(
        title=dict(text=f"{y_lbl} vs {param_label} (mean ± 95% CI)", font=dict(size=15, color=COLORS["truth"])),
        xaxis=dict(title=param_label, type=x_type),
        yaxis=dict(title=y_lbl, rangemode="tozero"),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        height=360,
        margin=dict(l=52, r=20, t=55, b=75),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="left", x=0.0),
    )
    return fig


def plot_stability_heatmap(
    truth: TrueGraphResult,
    freq_full: np.ndarray,
    method_lbl: str,
    n_runs: int,
    mode_lbl: str,
    height: int = 420,
    has_truth: bool = True,
    focus: bool = False,
) -> go.Figure:
    """0-100% arrow stability heatmap with gold outlines around true direct arrows (Part C2)."""
    vars_list = truth.variables
    hidden_set = set(truth.hidden_vars)
    n = len(vars_list)

    z = np.full((n, n), np.nan, dtype=float)
    cell_labels: List[Tuple[str, str, str, str]] = []
    hover_mat = [["" for _ in range(n)] for _ in range(n)]

    for i, src in enumerate(vars_list):
        for j, dst in enumerate(vars_list):
            if i == j:
                hover_mat[i][j] = f"<b>{src} → {dst}</b><br>Diagonal (excluded)"
                continue
            if src in hidden_set or dst in hidden_set:
                hover_mat[i][j] = f"<b>{src} → {dst}</b><br>Hidden variable (unobserved)"
                continue

            val = float(freq_full[i, j]) if np.isfinite(freq_full[i, j]) else 0.0
            z[i, j] = val
            pct_str = fmt_pct(val, already_pct=True)
            cell_txt = f"{round(val):.0f}%" if (n >= 8 and not focus) else pct_str
            txt_col = "#FFFFFF" if val >= 55.0 else "#0E2A52"
            if has_truth:
                is_true = bool(truth.direct_adj[i, j] == 1)
                is_chain = (not is_true) and bool(truth.ancestral_adj[i, j] == 1)
                st_txt = "TRUE direct arrow" if is_true else ("Indirect chain" if is_chain else "Wrong (not a cause)")
                if val > 0.0 or is_true:
                    cell_labels.append((dst, src, cell_txt, txt_col))
                hover_mat[i][j] = (
                    f"<b>{src} → {dst}</b><br>"
                    f"Drawn in: <b>{pct_str}</b> of {n_runs} runs<br>"
                    f"Status: <b>{st_txt}</b>"
                )
            else:
                if val > 0.0:
                    cell_labels.append((dst, src, cell_txt, txt_col))
                hover_mat[i][j] = (
                    f"<b>{src} → {dst}</b><br>"
                    f"Drawn in: <b>{pct_str}</b> of {n_runs} runs<br>"
                    "Status: no ground truth supplied"
                )

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=vars_list,
            y=vars_list,
            zmin=0.0,
            zmax=100.0,
            colorscale=[
                [0.0, "#FFFFFF"],
                [0.25, "#DCE9FA"],
                [0.55, "#6BA3E8"],
                [0.82, FOUND_ACCESSIBLE_COLOR],
                [1.0, COLORS["truth"]],
            ],
            colorbar=dict(title="% drawn", ticksuffix=" %", len=0.82),
            hoverinfo="text",
            hovertext=hover_mat,
            xgap=2,
            ygap=2,
        )
    )

    txt_sz = (13.5 if n <= 7 else 11.5) if focus else (11.5 if n <= 7 else 10.0)
    for dst, src, cell_txt, txt_col in cell_labels:
        fig.add_annotation(
            x=dst,
            y=src,
            text=f"<b>{cell_txt}</b>",
            showarrow=False,
            font=dict(size=txt_sz, color=txt_col),
        )

    # Shade hidden rows/columns and outline EVERY observed true direct arrow in high-contrast gold
    for i, src in enumerate(vars_list):
        for j, dst in enumerate(vars_list):
            if src in hidden_set or dst in hidden_set:
                fig.add_shape(
                    type="rect",
                    x0=j - 0.48, x1=j + 0.48, y0=i - 0.48, y1=i + 0.48,
                    fillcolor=COLORS["hidden"],
                    line=dict(width=0),
                    layer="below",
                )
            elif has_truth and i != j and truth.direct_adj[i, j] == 1:
                fig.add_shape(
                    type="rect",
                    x0=j - 0.47, x1=j + 0.47, y0=i - 0.47, y1=i + 0.47,
                    fillcolor="rgba(0,0,0,0)",
                    line=dict(color="#F59E0B", width=(3.6 if focus else 3.2)),
                    layer="above",
                )

    t_wrapped = _wrap_plotly_title(method_lbl, max_line=(46 if focus else 28))
    cap = (
        f"{n_runs} {mode_lbl} · Gold outline = true direct arrow · Rows = cause, cols = effect"
        if has_truth
        else f"{n_runs} {mode_lbl} · No ground truth · Rows = cause, cols = effect"
    )
    sub_html = _matrix_subtitle_html(cap, font_px=(12.5 if focus else 11.5))
    sx_cfg: Dict[str, Any] = dict(side="top", tickfont=dict(size=(14 if focus else 12)))
    sy_cfg: Dict[str, Any] = dict(autorange="reversed", tickfont=dict(size=(14 if focus else 12)))
    if focus:
        sx_cfg["constrain"] = "domain"
        sy_cfg.update(scaleanchor="x", scaleratio=1.0, constrain="domain")
    fig.update_layout(
        title=dict(text=f"<b>{t_wrapped}</b>{sub_html}", font=dict(size=(16 if focus else 13.5), color=COLORS["truth"]), y=0.97, yanchor="top"),
        xaxis=sx_cfg,
        yaxis=sy_cfg,
        plot_bgcolor="#F1F5F9",
        paper_bgcolor="#FFFFFF",
        margin=dict(l=(44 if focus else 35), r=16, t=(142 if "<br>" in t_wrapped else 118), b=16),
        height=height,
    )
    return fig


# ---------------------------------------------------------------------------
# Ensemble Voting Visualisations (Part B3)
# ---------------------------------------------------------------------------
def plot_ensemble_matrix(
    ens_res: Any,
    height: int = 470,
    focus: bool = False,
) -> go.Figure:
    """Ensemble adjacency matrix: 'k / G' cells, vote-share intensity, truth overlay & method hover."""
    truth: TrueGraphResult = ens_res.truth
    has_truth: bool = bool(ens_res.has_truth)
    vars_list = truth.variables
    obs_vars = ens_res.variables
    obs_idx = {v: k for k, v in enumerate(obs_vars)}
    hidden_set = set(truth.hidden_vars)
    n = len(vars_list)
    G = max(1, int(ens_res.n_active_groups))

    # Build full (V_all, V_all) status overlay using the exact same classifier as single methods
    from scoring import build_drawn_only_status_matrix, build_full_status_matrix

    if has_truth:
        st_full = build_full_status_matrix(truth, ens_res.adj, ens_res.undecided)
    else:
        st_full = build_drawn_only_status_matrix(obs_vars, ens_res.adj, ens_res.undecided)

    z = np.full((n, n), np.nan, dtype=float)
    hover_mat = [["" for _ in range(n)] for _ in range(n)]
    cell_annots: List[Tuple[str, str, str, str, bool]] = []

    status_human = {
        "found": "Found ✓ (true direct arrow)",
        "chain": "Chain ⇢ (real, indirect path)",
        "wrong": "Wrong × (false positive)",
        "missed": "Missed (true direct arrow not selected)",
        "undecided": "Undecided ○ (direction tie or undirected-only)",
        "drawn": "Selected ✓ (no ground truth)",
        "empty": "Not selected",
    }

    for i, src in enumerate(vars_list):
        for j, dst in enumerate(vars_list):
            if i == j:
                hover_mat[i][j] = f"<b>{src} → {dst}</b><br>Diagonal (excluded)"
                continue
            if src in hidden_set or dst in hidden_set:
                hover_mat[i][j] = f"<b>{src} → {dst}</b><br>Hidden variable (unobserved)"
                continue

            oi, oj = obs_idx[src], obs_idx[dst]
            st = st_full[i][j] if has_truth else st_full[oi][oj]
            is_undec = st == "undecided"
            k_cell = int(ens_res.adj_pair_group_count[oi, oj] if is_undec else ens_res.dir_group_count[oi, oj])
            k_rev = int(ens_res.dir_group_count[oj, oi])
            share = float(ens_res.vote_share[oi, oj])
            z[i, j] = share

            flags = ens_res.support_flags.get((oi, oj), [])
            star = " ★" if (ens_res.rule == "pipeline" and flags and st in ("found", "chain", "wrong", "drawn")) else ""

            # Cell label: always "k/G" (plus symbol for selected/undecided/missed)
            k_txt = f"{k_cell}/{G}"
            if st == "found":
                lbl = f"✓ {k_txt}{star}"
                bold = True
            elif st == "chain":
                lbl = f"⇢ {k_txt}{star}"
                bold = True
            elif st == "wrong":
                lbl = f"× {k_txt}{star}"
                bold = True
            elif st == "drawn":
                lbl = f"✓ {k_txt}{star}"
                bold = True
            elif st == "undecided":
                lbl = f"○ {k_txt}"
                bold = True
            elif st == "missed":
                lbl = k_txt
                bold = True
            else:
                lbl = k_txt if k_cell > 0 else ""
                bold = False

            if lbl:
                if st == "undecided":
                    txt_col = COLORS["truth"]
                elif st in ("found", "drawn") and share >= 0.55:
                    txt_col = "#FFFFFF"
                elif share >= 0.62:
                    txt_col = "#FFFFFF"
                elif st == "empty":
                    txt_col = "#64748B"
                else:
                    txt_col = COLORS["truth"]
                cell_annots.append((dst, src, lbl, txt_col, bold))

            # Build rich per-method hover breakdown grouped by evidence group
            lines = [
                f"<b>{src} → {dst}</b>",
                f"Status: <b>{status_human.get(st, st)}</b>",
                f"Votes ({src} → {dst}): <b>{k_cell} / {G}</b> groups ({fmt_pct(share)})",
            ]
            if k_rev > 0:
                lines.append(f"Reverse votes ({dst} → {src}): <b>{k_rev} / {G}</b> groups")
            if flags:
                lines.append(f"Corroborated by: <b>{', '.join(flags)}</b>")
            breakdown = ens_res.cell_breakdown.get((oi, oj), [])
            if breakdown:
                lines.append("────────────────────────")
                for b in breakdown:
                    f_pct = fmt_pct(b["f_dir"])
                    u_note = f" · ○ {fmt_pct(b['f_undec'])}" if b["f_undec"] > 0 else ""
                    mark = " ✓" if b["kept_dir"] else (" ○" if b["kept_undec"] else "")
                    w_note = f" (w={b['weight']:g})" if abs(b["weight"] - 1.0) > 1e-6 else ""
                    lines.append(
                        f"• <b>{b['method']}</b> [{b['group']}]: {f_pct}{u_note}{mark}{w_note}"
                    )
            hover_mat[i][j] = "<br>".join(lines)

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=vars_list,
            y=vars_list,
            zmin=0.0,
            zmax=1.0,
            colorscale=[
                [0.0, "#FFFFFF"],
                [0.25, "#E3EEFC"],
                [0.55, "#8AB6EC"],
                [0.82, FOUND_ACCESSIBLE_COLOR],
                [1.0, COLORS["found"]],
            ],
            colorbar=dict(
                title="Vote share",
                tickvals=[0.0, 0.25, 0.5, 0.75, 1.0],
                ticktext=["0 %", "25 %", "50 %", "75 %", "100 %"],
                len=0.82,
            ),
            hoverinfo="text",
            hovertext=hover_mat,
            xgap=2,
            ygap=2,
        )
    )

    # Overlay cell frames for hidden, diagonal, undecided, and truth categories
    border_w = 3.4 if focus else 2.8
    for i, src in enumerate(vars_list):
        for j, dst in enumerate(vars_list):
            if src in hidden_set or dst in hidden_set:
                fig.add_shape(
                    type="rect",
                    x0=j - 0.48, x1=j + 0.48, y0=i - 0.48, y1=i + 0.48,
                    fillcolor=COLORS["hidden"],
                    line=dict(width=0),
                    layer="above",
                )
                continue
            if i == j:
                fig.add_shape(
                    type="rect",
                    x0=j - 0.48, x1=j + 0.48, y0=i - 0.48, y1=i + 0.48,
                    fillcolor="#F4F6FA",
                    line=dict(width=0),
                    layer="above",
                )
                continue

            oi, oj = obs_idx[src], obs_idx[dst]
            st = st_full[i][j] if has_truth else st_full[oi][oj]
            if st == "undecided":
                fig.add_shape(
                    type="rect",
                    x0=j - 0.47, x1=j + 0.47, y0=i - 0.47, y1=i + 0.47,
                    fillcolor="rgba(156, 192, 238, 0.62)",
                    line=dict(color=FOUND_ACCESSIBLE_COLOR, width=border_w, dash="dash"),
                    layer="above",
                )
            elif st == "found":
                fig.add_shape(
                    type="rect",
                    x0=j - 0.47, x1=j + 0.47, y0=i - 0.47, y1=i + 0.47,
                    fillcolor="rgba(0,0,0,0)",
                    line=dict(color=COLORS["truth"], width=border_w + 0.4),
                    layer="above",
                )
            elif st == "drawn":
                fig.add_shape(
                    type="rect",
                    x0=j - 0.47, x1=j + 0.47, y0=i - 0.47, y1=i + 0.47,
                    fillcolor="rgba(0,0,0,0)",
                    line=dict(color=COLORS["truth"], width=border_w),
                    layer="above",
                )
            elif st == "chain":
                fig.add_shape(
                    type="rect",
                    x0=j - 0.47, x1=j + 0.47, y0=i - 0.47, y1=i + 0.47,
                    fillcolor="rgba(255, 210, 0, 0.24)",
                    line=dict(color=COLORS["chain"], width=border_w + 0.5),
                    layer="above",
                )
            elif st == "wrong":
                fig.add_shape(
                    type="rect",
                    x0=j - 0.47, x1=j + 0.47, y0=i - 0.47, y1=i + 0.47,
                    fillcolor="rgba(242, 166, 94, 0.22)",
                    line=dict(color=COLORS["wrong"], width=border_w + 0.5),
                    layer="above",
                )
            elif st == "missed":
                fig.add_shape(
                    type="rect",
                    x0=j - 0.47, x1=j + 0.47, y0=i - 0.47, y1=i + 0.47,
                    fillcolor="rgba(197, 206, 218, 0.35)",
                    line=dict(color="#64748B", width=border_w, dash="dot"),
                    layer="above",
                )

    txt_sz = (13.0 if n <= 7 else 10.5) if focus else (11.5 if n <= 7 else 9.5)
    for dst, src, lbl, txt_col, bold in cell_annots:
        fig.add_annotation(
            x=dst,
            y=src,
            text=f"<b>{lbl}</b>" if bold else lbl,
            showarrow=False,
            font=dict(size=txt_sz, color=txt_col),
        )

    rule_lbl_map = {
        "majority_groups": f"Majority of groups (k=⌈{G}/2⌉={ens_res.k_groups} / {G})",
        "at_least_k": f"At least k={ens_res.k_groups} / {G} groups",
        "intersection": f"Intersection ({G} / {G} groups)",
        "union": f"Union (≥ 1 / {G} groups)",
        "pipeline": f"Pipeline ({G} active groups)",
    }
    title_main = f"Ensemble Vote Matrix — {rule_lbl_map.get(ens_res.rule, ens_res.rule)}"
    if has_truth and ens_res.score is not None:
        sc = ens_res.score
        sub_txt = (
            f"F1 strict={fmt_score(sc.f1_strict)} · F1 lenient={fmt_score(sc.f1_lenient)} · "
            f"found {sc.found} · wrong {sc.wrong} · chain {sc.chain} · missed {sc.missed} · "
            f"undecided {sc.undecided} · Rows = cause, cols = effect"
        )
    else:
        sub_txt = (
            f"{int(ens_res.adj.sum())} directed · {int(ens_res.undecided.sum() // 2)} undecided pairs · "
            f"τ_stab={ens_res.tau_stab:.2f} · Rows = cause, cols = effect"
        )
    sub_html = _matrix_subtitle_html(sub_txt, font_px=(12.5 if focus else 11.5))
    ex_cfg: Dict[str, Any] = dict(side="top", tickfont=dict(size=(14 if focus else 12)))
    ey_cfg: Dict[str, Any] = dict(autorange="reversed", tickfont=dict(size=(14 if focus else 12)))
    if focus:
        ex_cfg["constrain"] = "domain"
        ey_cfg.update(scaleanchor="x", scaleratio=1.0, constrain="domain")
    fig.update_layout(
        title=dict(
            text=f"<b>{title_main}</b>{sub_html}",
            font=dict(size=(16.5 if focus else 14.5), color=COLORS["truth"]),
            y=0.97,
            yanchor="top",
        ),
        xaxis=ex_cfg,
        yaxis=ey_cfg,
        plot_bgcolor="#F1F5F9",
        paper_bgcolor="#FFFFFF",
        margin=dict(l=(50 if focus else 42), r=20, t=(128 if focus else 115), b=20),
        height=height,
    )
    return fig


def plot_ensemble_f1_vs_k(
    f1_vs_k_df: pd.DataFrame,
    current_k: int,
    *,
    baseline_all_f1: Optional[float] = None,
    has_truth: bool = True,
    height: int = 370,
) -> go.Figure:
    """Explanatory plot of Ensemble F1 / Precision / Recall against k = 1..G (Part B3 & B4)."""
    fig = go.Figure()
    if f1_vs_k_df.empty:
        return fig

    ks = f1_vs_k_df["k"].astype(int).tolist()
    G = int(f1_vs_k_df["G"].iloc[0]) if "G" in f1_vs_k_df.columns else max(ks)

    if has_truth and f1_vs_k_df["f1_strict"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=ks,
                y=f1_vs_k_df["f1_strict"].tolist(),
                mode="lines+markers",
                name="F1 strict",
                line=dict(color=COLORS["truth"], width=3.0),
                marker=dict(size=9),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=ks,
                y=f1_vs_k_df["f1_lenient"].tolist(),
                mode="lines+markers",
                name="F1 lenient",
                line=dict(color=COLORS["found"], width=2.6),
                marker=dict(size=8),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=ks,
                y=f1_vs_k_df["precision_strict"].tolist(),
                mode="lines+markers",
                name="Precision (strict)",
                line=dict(color="#2E8B57", width=2.0, dash="dash"),
                marker=dict(size=6),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=ks,
                y=f1_vs_k_df["recall_strict"].tolist(),
                mode="lines+markers",
                name="Recall (strict)",
                line=dict(color=COLORS["wrong"], width=2.0, dash="dash"),
                marker=dict(size=6),
            )
        )
        if baseline_all_f1 is not None and np.isfinite(baseline_all_f1):
            fig.add_hline(
                y=float(baseline_all_f1),
                line_dash="dot",
                line_color="#94A3B8",
                annotation_text=f"Baseline: all ({fmt_score(baseline_all_f1)})",
                annotation_position="bottom right",
                annotation_font=dict(size=11, color="#64748B"),
            )
        y_title = "Score (0–1)"
        y_range = [-0.04, 1.08]
        title_txt = "Ensemble F1, Precision & Recall vs k (1 … G)"
    else:
        fig.add_trace(
            go.Scatter(
                x=ks,
                y=f1_vs_k_df["n_edges"].tolist(),
                mode="lines+markers",
                name="Directed edges",
                line=dict(color=COLORS["found"], width=2.8),
                marker=dict(size=8),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=ks,
                y=(f1_vs_k_df["n_undecided"] / 2.0).tolist(),
                mode="lines+markers",
                name="Undecided pairs",
                line=dict(color=COLORS["undecided"], width=2.2, dash="dash"),
                marker=dict(size=7),
            )
        )
        y_title = "Edge count"
        y_range = None
        title_txt = "Ensemble Edge Count vs k (1 … G)"

    if current_k in ks:
        fig.add_vline(
            x=int(current_k),
            line_dash="dot",
            line_color=COLORS["found"],
            line_width=1.8,
            annotation_text=f"selected k={current_k}",
            annotation_position="top right",
            annotation_yshift=10,
            annotation_font=dict(size=11.5, color=COLORS["found"]),
        )
    y_range = [-0.04, 1.13] if (has_truth and f1_vs_k_df["f1_strict"].notna().any()) else None

    sub_html = _matrix_subtitle_html(
        f"For explanation only — do not tune k on ground truth (default: majority k = ⌈G/2⌉, fixed by reasoning; G = {G} active groups)",
        font_px=11.5,
    )
    fig.update_layout(
        title=dict(
            text=f"<b>{title_txt}</b>{sub_html}",
            font=dict(size=15, color=COLORS["truth"]),
            y=0.96,
            yanchor="top",
        ),
        xaxis=dict(title="Minimum agreeing groups (k)", dtick=1, tickmode="linear", tick0=1),
        yaxis=dict(title=y_title, range=y_range),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        height=height,
        margin=dict(l=52, r=24, t=82, b=76),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="left", x=0.0),
    )
    return fig


# ---------------------------------------------------------------------------
# Cascade Visualisations: Time Windows, Funnel & Stage Matrices (Part A2)
# ---------------------------------------------------------------------------
def plot_cascade_time_windows(
    df_obs: pd.DataFrame,
    tf_info: Dict[str, Any],
    title: str = "Time Filter — Selected Windows",
    max_points: int = 3000,
) -> go.Figure:
    """Plot key signals with shaded selected time windows (and HMM state strip or change points)."""
    n_tot = len(df_obs)
    step = max(1, int(np.ceil(n_tot / max(200, int(max_points)))))
    t_idx = np.arange(0, n_tot, step)

    pref = ["T", "y", "v", "w", "u", "v_ref", "s", "h", "a"]
    cols = [c for c in pref if c in df_obs.columns] + [c for c in df_obs.columns if c not in pref]
    cols = cols[:4]

    is_hmm = tf_info.get("kind") == "hmm" and tf_info.get("states") is not None
    n_rows = len(cols) + (1 if is_hmm else 0)
    titles = (["HMM decoded state (shaded = kept)"] if is_hmm else []) + [f"Signal: {c}" for c in cols]
    heights = ([0.18] if is_hmm else []) + [((0.82 if is_hmm else 1.0) / max(1, len(cols)))] * len(cols)

    fig = make_subplots(
        rows=n_rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=heights,
        subplot_titles=titles,
    )
    palette = [COLORS["found"], COLORS["truth"], "#2E8B57", COLORS["wrong"]]
    windows = tf_info.get("full_windows") or tf_info.get("windows") or []
    cps = tf_info.get("change_points") or []

    row_offset = 1
    if is_hmm:
        st_arr = np.asarray(tf_info["states"], dtype=int)
        if len(st_arr) == n_tot:
            fig.add_trace(
                go.Scatter(
                    x=t_idx,
                    y=st_arr[t_idx],
                    mode="lines",
                    line=dict(color=COLORS["truth"], width=1.8, shape="hv"),
                    name="HMM state",
                    showlegend=False,
                ),
                row=1,
                col=1,
            )
            fig.update_yaxes(dtick=1, title_text="State", row=1, col=1)
        row_offset = 2

    for idx, c in enumerate(cols):
        r_i = idx + row_offset
        vals = df_obs[c].to_numpy(dtype=float)[t_idx]
        fig.add_trace(
            go.Scatter(
                x=t_idx,
                y=vals,
                mode="lines",
                line=dict(color=palette[idx % len(palette)], width=1.5),
                name=c,
                showlegend=False,
            ),
            row=r_i,
            col=1,
        )

    # Shade selected windows across all subplots (cap vrect count if heavily fragmented)
    for ws_i, we_i in windows[:120]:
        fig.add_vrect(
            x0=ws_i,
            x1=we_i,
            fillcolor="rgba(30, 100, 200, 0.16)",
            line_width=0.6,
            line_color="rgba(30, 100, 200, 0.45)",
            layer="below",
        )
    for cp in cps[:60]:
        fig.add_vline(
            x=int(cp),
            line_dash="dash",
            line_color=COLORS["wrong"],
            line_width=1.6,
        )

    mask = tf_info.get("full_mask") if tf_info.get("full_mask") is not None else tf_info.get("mask")
    n_kept = int(np.sum(mask)) if mask is not None else 0
    pct_kept = 100.0 * n_kept / max(1, n_tot)
    sub_txt = (
        f"Kept {n_kept} / {n_tot} samples ({pct_kept:.0f} %) across {len(windows)} window(s)"
        + (f" · {len(cps)} change point(s)" if cps else "")
        + " · Shaded blue = kept"
    )
    sub_html = _matrix_subtitle_html(sub_txt, font_px=11.5)
    fig.update_layout(
        title=dict(text=f"<b>{title}</b>{sub_html}", font=dict(size=14.5, color=COLORS["truth"]), y=0.97, yanchor="top"),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        height=max(290, 95 * len(cols) + (85 if is_hmm else 55)),
        margin=dict(l=52, r=20, t=78, b=36),
    )
    fig.update_xaxes(title_text="Sample index t", row=n_rows, col=1)
    return fig


def plot_cascade_funnel_chart(
    outcomes: List[Any],
    has_truth: bool = True,
    height: int = 280,
) -> go.Figure:
    """Stacked bar chart tracking tested-kept vs untested pass-through pairs per stage."""
    fig = go.Figure()
    if not outcomes:
        return fig
    labels = ["Start"]
    kept_vals = [int(outcomes[0].pairs_in)]
    untested_vals = [0]
    kept_cols = ["#94A3B8"]
    top_txts = [f"{outcomes[0].pairs_in} pairs"]
    hovers = [f"<b>Start</b><br>All {outcomes[0].pairs_in} directed pairs"]

    for oc in outcomes:
        st = oc.stage
        lbl = f"S{oc.stage_idx}: {st.method}"
        if st.filter_type == "time":
            labels.append(f"{lbl} (time)")
            kept_vals.append(int(oc.pairs_out))
            untested_vals.append(0)
            kept_cols.append("#60A5FA" if oc.status == "done" else "#CBD5E1")
            top_txts.append(f"{oc.n_samples_used} rows" if oc.status == "done" else oc.status)
            hovers.append(f"<b>{lbl}</b><br>{oc.n_samples_used} / {oc.n_samples_in} rows kept<br>{oc.notes}")
        else:
            labels.append(f"{lbl} ({st.role})")
            kp = int(getattr(oc, "kept_pairs", oc.pairs_out))
            up = int(getattr(oc, "untested_pairs", 0))
            tp = int(getattr(oc, "tested_pairs", kp))
            rp = int(getattr(oc, "rejected_pairs", max(0, oc.pairs_in - oc.pairs_out)))
            # On stage 1, untested pairs (e.g. skipped sources) are NOT emitted in pairs_out
            is_s1_full = "first links stage" in str(oc.speed_note)
            bar_u = 0 if is_s1_full else up
            kept_vals.append(kp)
            untested_vals.append(bar_u)
            kept_cols.append("#DC2626" if (has_truth and oc.true_links_lost) else COLORS["found"])
            lost_s = f" · −{len(oc.true_links_lost)} true!" if (has_truth and oc.true_links_lost) else ""
            top_txts.append(f"T:{tp} K:{kp} R:{rp} U:{up}{lost_s}")
            hovers.append(
                f"<b>{lbl} ({st.role})</b><br>"
                f"Tested: {tp} · Kept: {kp} · Rejected: {rp} · Untested: {up}<br>"
                f"Surviving pairs: {oc.pairs_out} / {oc.pairs_in}"
                + (f"<br>True lost: {', '.join(oc.true_links_lost)}" if (has_truth and oc.true_links_lost) else "")
            )

    totals = [k + u for k, u in zip(kept_vals, untested_vals)]
    fig.add_trace(
        go.Bar(
            name="Tested & kept",
            x=labels,
            y=kept_vals,
            marker_color=kept_cols,
            hovertext=hovers,
            hoverinfo="text",
        )
    )
    if any(u > 0 for u in untested_vals):
        fig.add_trace(
            go.Bar(
                name="Untested pass-through",
                x=labels,
                y=untested_vals,
                marker=dict(color="#CBD5E1", pattern=dict(shape="/", fgcolor="#475569", size=6)),
                hovertext=hovers,
                hoverinfo="text",
            )
        )
    for lbl, tot, txt in zip(labels, totals, top_txts):
        fig.add_annotation(
            x=lbl,
            y=tot,
            text=txt,
            showarrow=False,
            yshift=11,
            font=dict(size=10.5, color=COLORS["truth"]),
        )
    sub = _matrix_subtitle_html(
        "Labels show T (tested), K (kept), R (rejected), U (untested pass-through). Red bar = ≥1 true direct link rejected."
        if has_truth
        else "Labels show T (tested), K (kept), R (rejected), U (untested pass-through).",
        font_px=11.0,
    )
    fig.update_layout(
        barmode="stack",
        title=dict(text=f"<b>Candidate-Link Funnel Across Stages</b>{sub}", font=dict(size=14.5, color=COLORS["truth"])),
        yaxis=dict(title="Surviving directed pairs", rangemode="tozero", range=[0, max(1, max(totals)) * 1.28]),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0, font=dict(size=10.5)),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        height=height,
        margin=dict(l=48, r=18, t=78, b=42),
    )
    return fig


def plot_cascade_stage_matrix(
    outcome: Any,
    truth: TrueGraphResult,
    switches: SimSwitches,
    lost_true_by_stage: Dict[str, str],
    *,
    has_truth: bool = True,
    height: int = 340,
    focus: bool = False,
) -> go.Figure:
    """Adjacency matrix for one cascade stage, highlighting lost true links with bold red borders."""
    from scoring import build_drawn_only_status_matrix, build_full_status_matrix, score_graph

    st = outcome.stage
    if has_truth:
        st_mat = build_full_status_matrix(truth, outcome.adj, outcome.undecided)
        sc = score_graph(outcome.adj, truth, outcome.undecided)
        cap = (
            f"Pairs {outcome.pairs_in}→{outcome.pairs_out} · "
            f"F={sc.found} W={sc.wrong} C={sc.chain} M={sc.missed} · {fmt_runtime(outcome.runtime_sec)}"
        )
    else:
        st_mat = build_drawn_only_status_matrix(truth.variables, outcome.adj, outcome.undecided)
        cap = f"Pairs {outcome.pairs_in}→{outcome.pairs_out} · {fmt_runtime(outcome.runtime_sec)}"

    title = f"S{outcome.stage_idx}: {st.method} ({st.role}, α={st.alpha:g})"
    fig = plot_adjacency_matrix(
        truth,
        st_mat,
        switches,
        title,
        cap,
        method_lag_info=outcome.lag_info,
        height=height,
        focus=focus,
    )

    if has_truth:
        vars_list = truth.variables
        v_idx = {v: i for i, v in enumerate(vars_list)}
        lost_here = set(outcome.true_links_lost)
        # Highlight true links lost at THIS stage (solid bold red) or earlier (dashed red)
        for edge_lbl, dropper in lost_true_by_stage.items():
            if " → " not in edge_lbl:
                continue
            src, dst = edge_lbl.split(" → ", 1)
            if src not in v_idx or dst not in v_idx:
                continue
            # Only show on this stage if dropped at <= this stage
            drop_stage_num = None
            if dropper.startswith("Stage "):
                try:
                    drop_stage_num = int(dropper.split(":")[0].replace("Stage ", "").strip())
                except ValueError:
                    drop_stage_num = None
            if drop_stage_num is not None and drop_stage_num > outcome.stage_idx:
                continue
            i, j = v_idx[src], v_idx[dst]
            is_here = edge_lbl in lost_here
            fig.add_shape(
                type="rect",
                x0=j - 0.47, x1=j + 0.47, y0=i - 0.47, y1=i + 0.47,
                fillcolor="rgba(220, 38, 38, 0.24)" if is_here else "rgba(220, 38, 38, 0.10)",
                line=dict(color="#DC2626", width=(3.4 if is_here else 2.2), dash=("solid" if is_here else "dot")),
                layer="above",
            )
            tag_txt = f"✕ S{drop_stage_num}" if drop_stage_num is not None else "✕"
            fig.add_annotation(
                x=dst,
                y=src,
                text=f"<b>{tag_txt}</b>",
                showarrow=False,
                font=dict(size=(11 if focus else 9.5), color="#991B1B"),
            )

    # Outline edges that passed through this stage untested ("untested by Sk")
    untested_edges = getattr(outcome, "untested_edges", None) or {}
    if untested_edges:
        vars_list = truth.variables
        v_idx = {v: i for i, v in enumerate(vars_list)}
        for edge_lbl, tag_u in untested_edges.items():
            if " → " not in edge_lbl:
                continue
            src, dst = edge_lbl.split(" → ", 1)
            if src not in v_idx or dst not in v_idx:
                continue
            i, j = v_idx[src], v_idx[dst]
            fig.add_shape(
                type="rect",
                x0=j - 0.46, x1=j + 0.46, y0=i - 0.46, y1=i + 0.46,
                fillcolor="rgba(0,0,0,0)",
                line=dict(color="#334155", width=2.0, dash="dash"),
                layer="above",
            )
            fig.add_annotation(
                x=dst,
                y=src,
                text=f"<b>U</b>",
                showarrow=False,
                xshift=(14 if focus else 10),
                yshift=(14 if focus else 10),
                font=dict(size=(9 if focus else 7.5), color="#0F172A"),
                bgcolor="rgba(241,245,249,0.88)",
            )
    return fig


# ---------------------------------------------------------------------------
# Static Matplotlib PNG Exporters (for slides in figures/ & app downloads)
# ---------------------------------------------------------------------------
def _draw_mpl_status_matrix(
    ax: Any,
    vars_list: List[str],
    st_mat: List[List[str]],
    title: str,
    caption: str,
    color_map: Optional[Dict[str, str]] = None,
    sym_map: Optional[Dict[str, str]] = None,
) -> None:
    from matplotlib.patches import Rectangle

    cmap = color_map or STATUS_COLOR_MAP
    smap = sym_map if sym_map is not None else STATUS_SYMBOLS
    nv = len(vars_list)
    ax.set_xlim(0, nv)
    ax.set_ylim(nv, 0)
    ax.set_aspect("equal")

    for i in range(nv):
        for j in range(nv):
            st = st_mat[i][j]
            face = cmap.get(st, "#FFFFFF")
            hatch = "///" if st == "undecided" else None
            rect = Rectangle(
                (j, i), 1, 1,
                facecolor=face,
                edgecolor="#D9E2EC",
                linewidth=0.9,
                hatch=hatch,
            )
            ax.add_patch(rect)
            if st == "truth" and color_map is None:
                # Crisp white inner border separates Truth from Found
                inset = Rectangle(
                    (j + 0.10, i + 0.10), 0.80, 0.80,
                    facecolor="none",
                    edgecolor="#FFFFFF",
                    linewidth=1.2,
                )
                ax.add_patch(inset)
            sym = smap.get(st, "")
            if sym == "🔒":
                # Matplotlib DejaVu Sans lacks emoji lock; draw clean ASCII lock marker
                sym = "x" if st != "forbidden" else "lock"
            if sym:
                if color_map is not None:
                    scol = "#0E2A52" if st == "only_a" else "#FFFFFF"
                else:
                    scol = STATUS_SYMBOL_COLORS.get(st, "#0E2A52")
                fsz = (5.5 if sym == "lock" else (8.5 if nv >= 8 else 9.5))
                ax.text(
                    j + 0.5, i + 0.5, sym,
                    ha="center", va="center", fontsize=fsz, color=scol, fontweight="bold",
                )

    ax.set_xticks(np.arange(nv) + 0.5)
    ax.set_yticks(np.arange(nv) + 0.5)
    if nv >= 8:
        ax.set_xticklabels(vars_list, fontsize=8, rotation=35, ha="left")
    else:
        ax.set_xticklabels(vars_list, fontsize=8.5)
    ax.set_yticklabels(vars_list, fontsize=8.5)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.set_title(f"{title}\n{caption}" if caption else title, fontsize=9.5, fontweight="bold", color=COLORS["truth"], pad=11)
    ax.set_xlabel("Effect (columns) · Rows = cause", fontsize=8.0, color="#4A5568")


def _render_adjacency_grid_figure(
    truth: TrueGraphResult,
    panels: List[Tuple[str, List[List[str]], str]],
    suptitle: str,
    stamp_line: str = "",
) -> Any:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    n_panels = len(panels)
    ncols = min(4, n_panels)
    nrows = int(np.ceil(n_panels / ncols))
    vars_list = truth.variables

    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 3.95 * nrows + 1.25), dpi=200)
    axes_flat = np.atleast_1d(axes).ravel()

    for ax_idx, ax in enumerate(axes_flat):
        if ax_idx >= n_panels:
            ax.axis("off")
            continue
        title, st_mat, caption = panels[ax_idx]
        _draw_mpl_status_matrix(ax, vars_list, st_mat, title, caption)

    has_forb = any(
        st == "forbidden"
        for _, st_mat, _ in panels
        for row in st_mat
        for st in row
    )
    legend_handles = [
        Patch(facecolor=COLORS["truth"], edgecolor="#FFFFFF", linewidth=1.2, label="● Truth"),
        Patch(facecolor=FOUND_ACCESSIBLE_COLOR, label="✓ Found (TP)"),
        Patch(facecolor=COLORS["missed"], label="Missed (FN)"),
        Patch(facecolor=COLORS["wrong"], label="× Wrong (FP)"),
        Patch(facecolor=COLORS["chain"], label="⇢ Chain (indirect)"),
        Patch(facecolor=COLORS["undecided"], hatch="///", label="○ Undecided"),
        Patch(facecolor=COLORS["hidden"], label="Hidden var"),
    ]
    if has_forb:
        legend_handles.append(Patch(facecolor=STATUS_COLOR_MAP["forbidden"], label="lock Forbidden (no in)"))
    fig.suptitle(suptitle + "  (Rows = cause, columns = effect)", fontsize=12.5, fontweight="bold", color=COLORS["truth"], y=0.985)
    leg_y = 0.032 if stamp_line else 0.0
    fig.legend(handles=legend_handles, loc="lower center", ncol=len(legend_handles), frameon=False, fontsize=8.0 if has_forb else 8.5, bbox_to_anchor=(0.5, leg_y))
    if stamp_line:
        fig.text(0.5, 0.006, stamp_line, ha="center", va="bottom", fontsize=7.5, color="#64748B")
    plt.tight_layout(rect=[0, 0.075 if stamp_line else 0.05, 1, 0.94], h_pad=3.2)
    return fig


def save_adjacency_grid_png(
    truth: TrueGraphResult,
    panels: List[Tuple[str, List[List[str]], str]],
    out_path: Path,
    suptitle: str,
    stamp_line: str = "",
) -> None:
    """Export a clean slide-ready PNG grid of adjacency matrices using exact colours."""
    import matplotlib.pyplot as plt

    fig = _render_adjacency_grid_figure(truth, panels, suptitle, stamp_line=stamp_line)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"Description": stamp_line, "Software": "CausAICA Toy Causal Test Bed"} if stamp_line else None
    fig.savefig(out_path, bbox_inches="tight", facecolor="#FFFFFF", metadata=meta)
    plt.close(fig)


def export_adjacency_grid_png_bytes(
    truth: TrueGraphResult,
    panels: List[Tuple[str, List[List[str]], str]],
    suptitle: str,
    stamp_line: str = "",
) -> bytes:
    """Render an adjacency grid PNG with reproducibility stamp to in-memory bytes."""
    import io
    import matplotlib.pyplot as plt

    fig = _render_adjacency_grid_figure(truth, panels, suptitle, stamp_line=stamp_line)
    buf = io.BytesIO()
    meta = {"Description": stamp_line, "Software": "CausAICA Toy Causal Test Bed"} if stamp_line else None
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="#FFFFFF", metadata=meta)
    plt.close(fig)
    return buf.getvalue()


def export_compare_matrices_png_bytes(
    workspaces: List[Any],
    method_name: str,
    method_lbl: str,
    stamp_line: str = "",
    diff_info: Optional[Dict[str, Any]] = None,
) -> bytes:
    """Export side-by-side Truth + Method matrices for selected workspaces as one slide PNG."""
    import io
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle
    from scoring import build_full_status_matrix, score_graph

    chunks = [workspaces[i : i + 3] for i in range(0, len(workspaces), 3)]
    include_diff = bool(diff_info and diff_info.get("ready") and len(workspaces) == 2)
    ncols = 3 if include_diff else max(len(c) for c in chunks)
    nrows = 2 * len(chunks)

    fig, axes = plt.subplots(nrows, ncols, figsize=(3.7 * ncols, 4.45 * nrows + 1.55), dpi=200)
    axes_2d = np.asarray(axes).reshape(nrows, ncols)

    for ch_idx, chunk in enumerate(chunks):
        r_truth = 2 * ch_idx
        r_meth = 2 * ch_idx + 1
        for col in range(ncols):
            ax_t = axes_2d[r_truth, col]
            ax_m = axes_2d[r_meth, col]

            if col < len(chunk):
                ws = chunk[col]
                tg = ws.current_truth()
                ws_title = ws.name if len(ws.name) <= 28 else ws.name[:25] + "..."
                if getattr(ws, "has_truth", True):
                    t_st = build_full_status_matrix(tg, is_truth_matrix=True)
                    t_sub = (
                        f"CSV truth · {len(tg.direct_edges)} edges"
                        if ws.kind == "csv"
                        else f"Step {ws.switches.step_id} · {len(tg.direct_edges)} direct edges"
                    )
                    _draw_mpl_status_matrix(
                        ax_t, tg.variables, t_st,
                        f"{ws_title} — Truth",
                        t_sub,
                    )
                else:
                    ax_t.set_xlim(0, 1)
                    ax_t.set_ylim(0, 1)
                    ax_t.add_patch(Rectangle((0.08, 0.12), 0.84, 0.76, facecolor="#F8FAFD", edgecolor="#CBD5E1", linestyle="--"))
                    ax_t.text(0.5, 0.54, "No ground truth\n(real CSV data)", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#64748B")
                    ax_t.set_title(f"{ws_title} — Truth", fontsize=9.2, fontweight="bold", color=COLORS["truth"])
                    ax_t.axis("off")

                res = ws.get_comparable_result(method_name) if hasattr(ws, "get_comparable_result") else (ws.method_results.get(method_name) if ws.data_is_fresh() else None)
                if res is not None and res.status == "done":
                    tg_m = ws.sim_result.truth if ws.sim_result is not None else ws.current_truth()
                    if getattr(ws, "has_truth", True):
                        sc = score_graph(res.adj, tg_m, res.undecided)
                        m_st = build_full_status_matrix(tg_m, res.adj, res.undecided)
                        cap = f"F1={fmt_score(sc.f1_strict)} · F={sc.found} W={sc.wrong} C={sc.chain} M={sc.missed}"
                    else:
                        from scoring import build_drawn_only_status_matrix
                        m_st = build_drawn_only_status_matrix(tg_m.variables, res.adj, res.undecided)
                        n_dr = int(np.sum((res.adj > 0) & (res.undecided == 0)))
                        n_un = int(np.sum(res.undecided > 0))
                        cap = f"{n_dr} drawn · {n_un} undecided (no truth)"
                    _draw_mpl_status_matrix(ax_m, tg_m.variables, m_st, f"{ws_title}", cap)
                else:
                    ax_m.set_xlim(0, 1)
                    ax_m.set_ylim(0, 1)
                    ax_m.add_patch(Rectangle((0.08, 0.12), 0.84, 0.76, facecolor="#F8FAFD", edgecolor="#CBD5E1", linestyle="--"))
                    ax_m.text(0.5, 0.54, "Not run in this workspace", ha="center", va="center", fontsize=9, fontweight="bold", color="#64748B")
                    ax_m.set_title(ws_title, fontsize=9.2, fontweight="bold", color=COLORS["truth"])
                    ax_m.axis("off")
            elif include_diff and ch_idx == 0 and col == 2:
                ax_t.axis("off")
                diff_cmap = {
                    "empty": "#FFFFFF",
                    "diag": "#F4F6FA",
                    "unavailable": COLORS["hidden"],
                    "same_both": COLORS["found"],
                    "only_a": COLORS["wrong"],
                    "only_b": "#2E8B57",
                }
                cnt = diff_info["counts"]
                _draw_mpl_status_matrix(
                    ax_m,
                    diff_info["variables"],
                    diff_info["status"],
                    "Difference (A vs B)",
                    f"Same={cnt['same_both']} · Only A={cnt['only_a']} · Only B={cnt['only_b']}",
                    color_map=diff_cmap,
                    sym_map={"same_both": "=", "only_a": "A", "only_b": "B"},
                )
            else:
                ax_t.axis("off")
                ax_m.axis("off")

    legend_handles = [
        Patch(facecolor=COLORS["truth"], edgecolor="#FFFFFF", linewidth=1.2, label="● Truth"),
        Patch(facecolor=FOUND_ACCESSIBLE_COLOR, label="✓ Found / Same (=)"),
        Patch(facecolor=COLORS["missed"], label="Missed"),
        Patch(facecolor=COLORS["wrong"], label="× Wrong / Only A"),
        Patch(facecolor=COLORS["chain"], label="⇢ Chain"),
        Patch(facecolor=COLORS["undecided"], hatch="///", label="○ Undecided"),
        Patch(facecolor=COLORS["hidden"], label="Hidden"),
    ]
    if include_diff:
        legend_handles.append(Patch(facecolor="#2E8B57", label="Only B"))

    fig.suptitle(
        f"Workspace Comparison — {method_lbl}  (Rows = cause, columns = effect)",
        fontsize=12.5,
        fontweight="bold",
        color=COLORS["truth"],
        y=0.985,
    )
    leg_y = 0.030 if stamp_line else 0.008
    fig.legend(handles=legend_handles, loc="lower center", ncol=len(legend_handles), frameon=False, fontsize=8.2, bbox_to_anchor=(0.5, leg_y))
    if stamp_line:
        fig.text(0.5, 0.006, stamp_line, ha="center", va="bottom", fontsize=7.5, color="#64748B")
    fig.subplots_adjust(left=0.06, right=0.98, top=0.89, bottom=0.10 if stamp_line else 0.07, hspace=0.52, wspace=0.28)

    buf = io.BytesIO()
    meta = {"Description": stamp_line, "Software": "CausAICA Toy Causal Test Bed"} if stamp_line else None
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="#FFFFFF", metadata=meta)
    plt.close(fig)
    return buf.getvalue()


def save_scores_bar_png(
    step_df: pd.DataFrame,
    out_path: Path,
    title: str,
) -> None:
    """Export static PNG bar chart of 20-seed mean F1 strict & lenient with 95% CI."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    base_all = step_df[step_df["method"] == "Baseline: all"]
    sub = step_df[~step_df["method"].str.startswith("Baseline:")].copy()
    if sub.empty:
        return

    methods = sub["method"].tolist()
    x = np.arange(len(methods))
    w = 0.36

    fig, ax = plt.subplots(figsize=(max(6.5, 1.15 * len(methods) + 1.5), 4.2), dpi=200)
    err_s = [
        (sub["f1_strict_mean"] - sub["f1_strict_ci_low"]).clip(lower=0).to_numpy(),
        (sub["f1_strict_ci_high"] - sub["f1_strict_mean"]).clip(lower=0).to_numpy(),
    ]
    err_l = [
        (sub["f1_lenient_mean"] - sub["f1_lenient_ci_low"]).clip(lower=0).to_numpy(),
        (sub["f1_lenient_ci_high"] - sub["f1_lenient_mean"]).clip(lower=0).to_numpy(),
    ]
    ax.bar(x - w / 2, sub["f1_strict_mean"], w, yerr=err_s, capsize=3, color=COLORS["truth"], label="F1 strict (chains = FP)")
    ax.bar(x + w / 2, sub["f1_lenient_mean"], w, yerr=err_l, capsize=3, color=FOUND_ACCESSIBLE_COLOR, label="F1 lenient (chains excluded)")

    if not base_all.empty:
        ba = float(base_all["f1_strict_mean"].iloc[0])
        ax.axhline(ba, linestyle="--", color=COLORS["wrong"], linewidth=1.6, label=f"Baseline: all (F1={fmt_score(ba)})")
    ax.axhline(0.0, linestyle=":", color="#94A3B8", linewidth=1.2, label="Baseline: empty (F1=0.00)")

    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=18, ha="right", fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("F1 score (20-seed mean ± 95% CI)", fontsize=9.5, color=COLORS["truth"])
    ax.set_title(title, fontsize=11.5, fontweight="bold", color=COLORS["truth"])
    ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def save_cross_step_png(
    summary_df: pd.DataFrame,
    out_path: Path,
    steps: List[str],
    title: str,
) -> None:
    """Export static PNG cross-step F1 strict progression chart."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = summary_df[summary_df["step_id"].isin(steps)].copy()
    methods = [m for m in df["method"].unique() if not str(m).startswith("Baseline:")]
    palette = [COLORS["found"], COLORS["truth"], COLORS["wrong"], "#2E8B57", "#8B5CF6", "#D946EF", "#0EA5E9", "#64748B"]

    fig, ax = plt.subplots(figsize=(9.0, 4.6), dpi=200)
    x_map = {s: i for i, s in enumerate(steps)}

    for idx, m in enumerate(methods):
        sub = df[df["method"] == m].set_index("step_id").reindex(steps).dropna(subset=["f1_strict_mean"])
        if sub.empty:
            continue
        xs = [x_map[s] for s in sub.index]
        ys = sub["f1_strict_mean"].to_numpy()
        elo = (sub["f1_strict_mean"] - sub["f1_strict_ci_low"]).clip(lower=0).to_numpy()
        ehi = (sub["f1_strict_ci_high"] - sub["f1_strict_mean"]).clip(lower=0).to_numpy()
        ax.errorbar(xs, ys, yerr=[elo, ehi], marker="o", linewidth=2.0, capsize=3, label=m, color=palette[idx % len(palette)])

    sub_all = df[df["method"] == "Baseline: all"].set_index("step_id").reindex(steps).dropna(subset=["f1_strict_mean"])
    if not sub_all.empty:
        ax.plot([x_map[s] for s in sub_all.index], sub_all["f1_strict_mean"], "--", color="#94A3B8", linewidth=1.6, label="Baseline: all")

    ax.set_xticks(range(len(steps)))
    ax.set_xticklabels(steps, fontsize=9.5)
    ax.set_xlabel("Step preset", fontsize=10, color=COLORS["truth"])
    ax.set_ylabel("F1 strict (20-seed mean ± 95% CI)", fontsize=10, color=COLORS["truth"])
    ax.set_ylim(-0.03, 1.08)
    ax.set_title(title, fontsize=12, fontweight="bold", color=COLORS["truth"])
    ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
