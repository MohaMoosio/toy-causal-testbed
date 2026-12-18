"""Ground-truth causal graphs derived strictly from SimSwitches.

Provides:
- Direct summary adjacency matrix (rows = cause, columns = effect, no self-loops)
- Lagged graph mapping (cause, effect) -> sorted list of lags (including self-loops)
- Ancestral (total-effect / reachability) adjacency matrix (no self-loops)
- Human-readable edge explanations for interactive plots and reports
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from config import ALL_VARS, SimSwitches


@dataclass
class TrueGraphResult:
    """Container for ground-truth causal structures."""
    variables: List[str]
    observed_vars: List[str]
    hidden_vars: List[str]
    direct_adj: np.ndarray              # shape (V, V), int 0/1, diag = 0
    ancestral_adj: np.ndarray           # shape (V, V), int 0/1, diag = 0
    lagged_edges: Dict[Tuple[str, str], List[int]]
    direct_edges: List[Tuple[str, str]]
    notes: List[str] = field(default_factory=list)

    def idx(self, var: str) -> int:
        return self.variables.index(var)

    def observed_indices(self) -> List[int]:
        return [self.variables.index(v) for v in self.observed_vars]

    def submatrix_observed(self, matrix: np.ndarray) -> np.ndarray:
        idx = self.observed_indices()
        return matrix[np.ix_(idx, idx)]

    def shortest_path(self, src: str, dst: str) -> Optional[List[str]]:
        """Shortest directed path from src to dst in the direct summary graph."""
        if src == dst or src not in self.variables or dst not in self.variables:
            return None
        adj_list: Dict[str, List[str]] = {v: [] for v in self.variables}
        for u, v in self.direct_edges:
            adj_list[u].append(v)
        q: deque[List[str]] = deque([[src]])
        visited: Set[str] = {src}
        while q:
            path = q.popleft()
            node = path[-1]
            for nxt in adj_list[node]:
                if nxt == dst:
                    return path + [nxt]
                if nxt not in visited:
                    visited.add(nxt)
                    q.append(path + [nxt])
        return None


def _add_edge(
    lagged: Dict[Tuple[str, str], Set[int]],
    src: str,
    dst: str,
    lag: int,
) -> None:
    lagged.setdefault((src, dst), set()).add(int(lag))


def true_graph(switches: SimSwitches) -> TrueGraphResult:
    """Compute direct, lagged, and ancestral causal graphs from switches."""
    # 1. Active variables in canonical order
    active_set: Set[str] = {"v_ref", "v", "u", "w", "T", "y"}
    if switches.F3_common_driver:
        active_set.add("s")
    if switches.F7_second_sensor:
        active_set.add("y2")
    if switches.F8_alarm_logic:
        active_set.add("a")
    if switches.disturbance_on:
        active_set.add("h")

    variables = [v for v in ALL_VARS if v in active_set]

    # 2. Hidden vs observed
    hidden_set: Set[str] = set()
    if switches.disturbance_on and switches.hide_h:
        hidden_set.add("h")
    if switches.hide_v:
        hidden_set.add("v")
    if switches.hide_w:
        hidden_set.add("w")
    if switches.hide_u:
        hidden_set.add("u")
    if switches.hide_T:
        hidden_set.add("T")
    if switches.F3_common_driver and switches.hide_s:
        hidden_set.add("s")

    hidden_vars = [v for v in variables if v in hidden_set]
    observed_vars = [v for v in variables if v not in hidden_set]

    # 3. Direct & lagged edges
    lagged_sets: Dict[Tuple[str, str], Set[int]] = {}
    notes: List[str] = []

    if switches.static:
        _add_edge(lagged_sets, "v_ref", "v", 0)
        _add_edge(lagged_sets, "u", "w", 0)
        _add_edge(lagged_sets, "v", "T", 0)
        _add_edge(lagged_sets, "w", "T", 0)
        _add_edge(lagged_sets, "T", "y", 0)

        if switches.disturbance_on:
            _add_edge(lagged_sets, "h", "v", 0)
            _add_edge(lagged_sets, "h", "w", 0)
        if switches.F3_common_driver:
            _add_edge(lagged_sets, "s", "v_ref", 0)
            _add_edge(lagged_sets, "s", "u", 0)
        if switches.F5_weak_link:
            _add_edge(lagged_sets, "v_ref", "w", 0)
        if switches.F7_second_sensor:
            _add_edge(lagged_sets, "T", "y2", 0)
        if switches.F8_alarm_logic:
            _add_edge(lagged_sets, "y", "a", 0)
        if switches.F9_mult_nonlin and switches.disturbance_on:
            _add_edge(lagged_sets, "h", "T", 0)
    else:
        d = int(switches.delay_d) if switches.F1_transport_delay else 1

        # Core plant arrows
        _add_edge(lagged_sets, "v_ref", "v", 1)
        _add_edge(lagged_sets, "u", "w", 1)
        _add_edge(lagged_sets, "v", "T", d)
        _add_edge(lagged_sets, "w", "T", d)
        _add_edge(lagged_sets, "T", "y", 0)

        # Autoregressive self-loops (kept in lagged_edges, excluded from summary matrix)
        _add_edge(lagged_sets, "v", "v", 1)
        _add_edge(lagged_sets, "w", "w", 1)
        _add_edge(lagged_sets, "T", "T", 1)

        if switches.disturbance_on:
            _add_edge(lagged_sets, "h", "h", 1)
            _add_edge(lagged_sets, "h", "v", 1)
            _add_edge(lagged_sets, "h", "w", 1)

        if switches.controller_closed:
            _add_edge(lagged_sets, "u", "u", 1)
            _add_edge(lagged_sets, "y", "u", 0)
            _add_edge(lagged_sets, "y", "u", 1)

        if switches.F3_common_driver:
            _add_edge(lagged_sets, "s", "v_ref", 0)
            _add_edge(lagged_sets, "s", "u", 0)

        if switches.F4_cancelling_ff and switches.controller_closed:
            _add_edge(lagged_sets, "v", "u", 1)
            notes.append(
                "F4 cancels the total effect of v on T; multivariate time-series methods can still see the direct lag-1 arrow."
            )

        if switches.F5_weak_link:
            _add_edge(lagged_sets, "v_ref", "w", 1)

        if switches.F6_near_det_sensor:
            notes.append(
                "F6 active: T -> y is still real, but sigma_y = 0.001 makes y nearly "
                "deterministic so conditioning on y hides T's links."
            )

        if switches.F7_second_sensor:
            _add_edge(lagged_sets, "T", "y2", 1)

        if switches.F8_alarm_logic:
            _add_edge(lagged_sets, "y", "a", 0)
            if switches.controller_closed:
                _add_edge(lagged_sets, "a", "u", 0)

        if switches.F9_mult_nonlin and switches.disturbance_on:
            _add_edge(lagged_sets, "h", "T", 1)

    lagged_edges: Dict[Tuple[str, str], List[int]] = {
        k: sorted(v) for k, v in lagged_sets.items()
    }

    # 4. Direct summary adjacency matrix (excluding self-loops)
    n_vars = len(variables)
    var_to_i = {v: i for i, v in enumerate(variables)}
    direct_adj = np.zeros((n_vars, n_vars), dtype=int)
    direct_edges: List[Tuple[str, str]] = []
    for (src, dst) in lagged_edges:
        if src != dst:
            direct_adj[var_to_i[src], var_to_i[dst]] = 1
            direct_edges.append((src, dst))

    # 5. Ancestral (transitive closure, excluding self-loops)
    ancestral_adj = direct_adj.copy().astype(bool)
    for k in range(n_vars):
        ancestral_adj |= ancestral_adj[:, k : k + 1] & ancestral_adj[k : k + 1, :]
    np.fill_diagonal(ancestral_adj, False)
    ancestral_adj = ancestral_adj.astype(int)

    return TrueGraphResult(
        variables=variables,
        observed_vars=observed_vars,
        hidden_vars=hidden_vars,
        direct_adj=direct_adj,
        ancestral_adj=ancestral_adj,
        lagged_edges=lagged_edges,
        direct_edges=sorted(direct_edges),
        notes=notes,
    )


def do_cut_matrix(adj: np.ndarray, var_idx: int) -> np.ndarray:
    """Graph surgery for do(X): zero the column of X (cut all incoming arrows)."""
    out = adj.copy()
    out[:, var_idx] = 0
    return out


def explain_cell(
    src: str,
    dst: str,
    status: str,
    truth: TrueGraphResult,
    switches: SimSwitches,
) -> str:
    """Return a concise one-line causal explanation for a cell (src -> dst)."""
    if src == dst:
        lags = truth.lagged_edges.get((src, dst), [])
        return f"Self-loop (lag {lags}); excluded from scoring." if lags else "Diagonal (excluded)."

    if src in truth.hidden_vars or dst in truth.hidden_vars:
        return f"Involves hidden variable ({src if src in truth.hidden_vars else dst}); unobserved by methods."

    if status == "forbidden":
        return f"Ruled out by physics knowledge: no arrows allowed into {dst}."

    lags = truth.lagged_edges.get((src, dst), [])
    path = truth.shortest_path(src, dst)

    if status == "drawn":
        return "Arrow drawn by this method (no ground-truth graph supplied)."

    if status == "truth":
        return f"True direct arrow (lag {lags})." if lags else "True direct arrow."

    if status == "found":
        return f"Correctly recovered direct arrow (lag {lags})." if lags else "Correctly recovered direct arrow."

    if switches.step_id == "csv":
        if status == "missed":
            return f"True direct arrow (lag {lags}) not drawn by this method." if lags else "True direct arrow not drawn by this method."
        if status == "chain":
            via = " -> ".join(path) if path else f"{src} -> ... -> {dst}"
            return f"Real indirect chain ({via})."
        if status == "undecided":
            return "Method marked this pair as uncertain/undirected."
        if status == "wrong":
            return "False arrow (no directed causal path in the supplied ground truth)."
        return "No arrow drawn and none in supplied ground truth."

    if status == "missed":
        if src == "v" and dst == "T" and switches.F4_cancelling_ff and switches.controller_closed:
            return "F4 cancels the total effect of v on T; low-order/marginal screening can prune v -> T even though the direct lag-1 arrow exists."
        if switches.F1_transport_delay and lags and max(lags) > 3:
            return f"Missed: true transport delay d={max(lags)} exceeds small max-lag settings."
        if src == "v_ref" and dst == "w" and switches.F5_weak_link:
            return "Missed weak frame-coupling arrow (gain 0.05)."
        if switches.sampling_factor > 1:
            return f"Missed: subsampling (k={switches.sampling_factor}) turns lag-1 physics into same-time links."
        if switches.F6_near_det_sensor and (src in ("T", "y") or dst in ("T", "y")):
            return "Missed: near-deterministic sensor y ≈ T breaks conditional independence tests (F6)."
        return f"True direct arrow (lag {lags}) not drawn by this method."

    if status == "chain":
        via = " -> ".join(path) if path else f"{src} -> ... -> {dst}"
        if path and any(n in truth.hidden_vars for n in path[1:-1]):
            hid = [n for n in path[1:-1] if n in truth.hidden_vars]
            return f"Shortcut chain via hidden {','.join(hid)} ({via})."
        if switches.controller_closed and set(path or []) & {"u", "y"}:
            return f"Indirect chain through feedback loop ({via})."
        return f"Real indirect chain ({via})."

    if status == "undecided":
        if switches.disturbance_on and switches.hide_h and {src, dst} == {"v", "w"}:
            return "Uncertain mark: correctly flags hidden common cause h between v and w."
        if switches.static:
            return "Markov-equivalent orientation: undirected without non-Gaussianity or time."
        return "Method marked this pair as uncertain/undirected."

    if status == "wrong":
        if switches.disturbance_on and switches.hide_h and {src, dst} == {"v", "w"}:
            return "False shortcut caused by hidden common cause h pushing both v and w."
        if switches.F3_common_driver and switches.hide_s and {src, dst} == {"v_ref", "u"}:
            return "False link caused by hidden common speed reference s."
        if switches.controller_closed:
            return "Spurious arrow induced by closed-loop feedback coupling."
        if switches.F10_nonstationary:
            return "False link induced by shared non-stationary start-up trend (F10)."
        if switches.F7_second_sensor and ("y2" in (src, dst)):
            return "Misrouted arrow involving lagged proxy sensor y2 (F7)."
        return "False arrow (no directed causal path in the true system)."

    return "No arrow drawn and none in true direct graph."


def true_equations_text(switches: SimSwitches, truth: TrueGraphResult) -> Dict[str, str]:
    """Return readable plain-text ground-truth equations (rounded to 2 decimals) per variable.

    Used by SINDy (Part A4) to display fitted equations side by side with true equations.
    """
    from config import DEFAULT_PARAMS

    if switches.step_id == "csv":
        return {}
    eqs: Dict[str, str] = {}
    if switches.static:
        if "h" in truth.variables:
            eqs["h"] = "h = e_h"
        if "s" in truth.variables:
            eqs["s"] = "s = e_s"
        eqs["v_ref"] = "v_ref = s + e" if switches.F3_common_driver else "v_ref = e"
        eqs["u"] = f"u = {DEFAULT_PARAMS['f3_u_gain']:.2f}*s + e" if switches.F3_common_driver else "u = e"
        eqs["v"] = f"v = {DEFAULT_PARAMS['static_b_vref_v']:.2f}*v_ref" + (f" + {switches.g:.2f}*h" if switches.disturbance_on else "") + " + e_v"
        eqs["w"] = (
            f"w = {DEFAULT_PARAMS['static_b_uw']:.2f}*u"
            + (f" + {switches.g:.2f}*h" if switches.disturbance_on else "")
            + (f" + {DEFAULT_PARAMS['f5_weak_gain']:.2f}*v_ref" if switches.F5_weak_link else "")
            + " + e_w"
        )
        eqs["T"] = f"T = {DEFAULT_PARAMS['static_b_T']:.2f}*(w - v) + e_T"
        eqs["y"] = "y = T + e_y"
        return eqs

    # Time-series equations (use F2-scaled effective dynamics)
    a_v_old, a_w_old, a_T_old = DEFAULT_PARAMS["a_v"], DEFAULT_PARAMS["a_w"], DEFAULT_PARAMS["a_T"]
    if switches.F2_strong_self_dep:
        a_v, a_w, a_T = DEFAULT_PARAMS["f2_a_v"], DEFAULT_PARAMS["f2_a_w"], DEFAULT_PARAMS["f2_a_T"]
        sv = (1.0 - a_v) / (1.0 - a_v_old)
        sw_ = (1.0 - a_w) / (1.0 - a_w_old)
        sT = (1.0 - a_T) / (1.0 - a_T_old)
    else:
        a_v, a_w, a_T = a_v_old, a_w_old, a_T_old
        sv = sw_ = sT = 1.0

    b_vref_v = DEFAULT_PARAMS["b_vref_v"] * sv
    b_uw = DEFAULT_PARAMS["b_uw"] * sw_
    b_T = DEFAULT_PARAMS["b_T"] * sT
    g_v = float(switches.g) * sv
    g_w = float(switches.g) * sw_
    f5 = DEFAULT_PARAMS["f5_weak_gain"] * sw_
    d = int(switches.delay_d) if switches.F1_transport_delay else 1
    lag_lbl = "t" if d == 1 else f"t-{d - 1}"

    if "h" in truth.variables:
        eqs["h"] = f"h[t+1] = {switches.a_h:.2f}*h[t] + e_h"
    if "s" in truth.variables:
        eqs["s"] = "s[t+1] = exogenous steps" + (" + ramp" if switches.F10_nonstationary else "")
    eqs["v_ref"] = "v_ref[t+1] = s[t+1] + trim" if switches.F3_common_driver else "v_ref[t+1] = exogenous steps"
    eqs["v"] = f"v[t+1] = {a_v:.2f}*v[t] + {b_vref_v:.2f}*v_ref[t]" + (f" + {g_v:.2f}*h[t]" if switches.disturbance_on else "") + " + e_v"
    eqs["w"] = (
        f"w[t+1] = {a_w:.2f}*w[t] + {b_uw:.2f}*u[t]"
        + (f" + {g_w:.2f}*h[t]" if switches.disturbance_on else "")
        + (f" + {f5:.2f}*v_ref[t]" if switches.F5_weak_link else "")
        + " + e_w"
    )
    if switches.controller_closed:
        kf = (1.0 - a_w) / b_uw if switches.f4_kf is None else float(switches.f4_kf)
        u_rhs = f"u_pi[t+1] (PI on y, Kp={switches.Kp:.2f}, Ki={switches.Ki:.3f})"
        if switches.F3_common_driver:
            u_rhs += f" + {DEFAULT_PARAMS['f3_u_gain']:.2f}*s[t+1]"
        if switches.F4_cancelling_ff:
            u_rhs += f" + {kf:.2f}*v[t]"
        if switches.F8_alarm_logic:
            u_rhs += f" {DEFAULT_PARAMS['f8_alarm_step']:+.2f}*a[t+1]"
        eqs["u"] = f"u[t+1] = {u_rhs} + e_u"
    else:
        eqs["u"] = "u[t+1] = exogenous steps" + (f" + {DEFAULT_PARAMS['f3_u_gain']:.2f}*s[t+1]" if switches.F3_common_driver else "")

    t_drive = f"{b_T:.2f}*(w[{lag_lbl}] - v[{lag_lbl}])"
    if switches.nonlinear_tension:
        t_drive = f"{b_T:.2f}*tanh(2*(w[{lag_lbl}] - v[{lag_lbl}]))/2"
    if switches.F9_mult_nonlin and switches.disturbance_on:
        t_drive += f"*(1 + {DEFAULT_PARAMS['f9_mult_coeff']:.2f}*h[t])"
    eqs["T"] = f"T[t+1] = {a_T:.2f}*T[t] + {t_drive} + e_T"
    eqs["y"] = "y[t+1] = T[t+1] + e_y  (instantaneous)"
    if "y2" in truth.variables:
        eqs["y2"] = "y2[t+1] = T[t] + e_y2"
    if "a" in truth.variables:
        eqs["a"] = f"a[t+1] = 1 if y[t+1] > {DEFAULT_PARAMS['f8_alarm_thresh']:.1f} else 0"
    return eqs
