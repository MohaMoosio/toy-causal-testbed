"""Tests for plotting functions and app helper logic (fast, headless)."""
from __future__ import annotations

import ast
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import STEP_ORDER, get_preset_switches
from methods.runner import run_method
from plots import (
    plot_adjacency_matrix,
    plot_dbn_unrolled,
    plot_f1_bar_chart,
    plot_network_view,
    plot_timeseries,
    plot_true_graph_diagram,
)
from scoring import build_full_status_matrix, score_graph
from simulate import simulate
from truth import true_graph


def test_app_py_valid_syntax():
    src = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
    ast.parse(src)


def test_all_presets_render_plots_cleanly():
    for sid in STEP_ORDER:
        sw = get_preset_switches(sid, N=300)
        tg = true_graph(sw)
        fig_diag = plot_true_graph_diagram(tg, sw)
        assert len(fig_diag.data) > 0
        fig_dbn = plot_dbn_unrolled(tg, sw)
        assert len(fig_dbn.data) > 0

    sim2 = simulate(get_preset_switches("2", N=400))
    fig_ts = plot_timeseries(sim2, max_points=200)
    assert len(fig_ts.data) == len(sim2.truth.variables)

    gr = run_method("Granger", sim2)
    st_mat = build_full_status_matrix(sim2.truth, gr.adj, gr.undecided)
    fig_adj = plot_adjacency_matrix(sim2.truth, st_mat, sim2.switches, "Granger")
    fig_net = plot_network_view(sim2.truth, st_mat, sim2.switches, "Granger")
    assert len(fig_adj.data) == 1
    assert len(fig_net.data) > 0

    sc = score_graph(gr.adj, sim2.truth, gr.undecided)
    fig_bar = plot_f1_bar_chart({"Granger": sc})
    assert len(fig_bar.data) == 2
