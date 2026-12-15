"""Checks added after the round-3 click-through (workspace names, Verify verdict, runtime estimate)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import get_preset_switches
from methods.runner import run_method
from simulate import simulate
from sweep import pilot_runtime_sec
from verify import check_implied_independences
from workspace import auto_name_for_step, create_workspace, duplicate_workspace, rename_workspace


def test_auto_named_workspace_follows_preset_until_renamed():
    ws = create_workspace(step_id="2")
    assert ws.auto_named
    # The app renames auto-named workspaces when the preset changes:
    ws.name = auto_name_for_step("4", [])
    assert ws.name.startswith("Step 4")
    wss = {ws.ws_id: ws}
    rename_workspace(wss, ws.ws_id, "My Kp test")
    assert ws.name == "My Kp test" and not ws.auto_named
    dup = duplicate_workspace(ws, existing_names=[ws.name])
    assert dup.name == "My Kp test (copy)"


def test_auto_names_are_unique():
    a = auto_name_for_step("4", [])
    b = auto_name_for_step("4", [a])
    assert a != b and b.startswith("Step 4")


def test_strong_implied_independence_violation_fails():
    """Granger cannot draw the same-time sensor link T -> y in Step 4; the resulting implied
    independence T[t] ⊥ y[t] | ... is violated with |r| ~ 0.7 and must FAIL, not WARN."""
    sim = simulate(get_preset_switches("4", seed=42))
    res = run_method("Granger", sim)
    chk = check_implied_independences(sim, res)
    assert chk.metrics.get("strong_violations", 0) >= 1
    assert chk.status == "FAIL", chk.summary


def test_pilot_runtime_returns_seconds_per_method():
    sec = pilot_runtime_sec(get_preset_switches("2", seed=42), ["Granger"], "max_lag", 2)
    assert "Granger" in sec and sec["Granger"] > 0
