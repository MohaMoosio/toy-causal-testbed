"""Required parity tests: teaching versions must match library final graphs on Steps 1, 2, 5 (seed 42)."""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import get_preset_switches
from methods.runner import run_method
from methods.teaching import (
    check_teaching_parity,
    trace_direct_lingam,
    trace_event_study,
    trace_granger,
    trace_kalman,
    trace_pc,
    trace_pcmci_plus,
)
from simulate import simulate


def test_teaching_pc_parity_step1_seed42():
    sim1 = simulate(get_preset_switches("1", seed=42))
    lib = run_method("PC", sim1)
    tr = trace_pc(sim1.data_obs)
    ok, note = check_teaching_parity(tr, lib.adj, lib.undecided)
    assert ok, f"Teaching PC mismatch on Step 1: {note}"
    assert 5 <= len(tr.frames) <= 35
    assert len(tr.all_tests) > 0


def test_teaching_lingam_parity_step1_laplace_seed42():
    sim1 = simulate(get_preset_switches("1", seed=42, noise_type="laplace"))
    lib = run_method("DirectLiNGAM", sim1)
    tr = trace_direct_lingam(sim1.data_obs, seed=42)
    ok, note = check_teaching_parity(tr, lib.adj, lib.undecided)
    assert ok, f"Teaching DirectLiNGAM mismatch on Step 1: {note}"


def test_teaching_granger_parity_step2_seed42():
    sim2 = simulate(get_preset_switches("2", seed=42))
    lib = run_method("Granger", sim2)
    tr = trace_granger(sim2.data_obs, focus_pair=("v", "T"))
    ok, note = check_teaching_parity(tr, lib.adj, lib.undecided)
    assert ok, f"Teaching Granger mismatch on Step 2: {note}"
    assert 5 <= len(tr.frames) <= 35


def test_teaching_pcmci_parity_step2_seed42():
    sim2 = simulate(get_preset_switches("2", seed=42))
    lib = run_method("PCMCI+", sim2)
    tr = trace_pcmci_plus(sim2.data_obs)
    ok, note = check_teaching_parity(tr, lib.adj, lib.undecided)
    assert ok, f"Teaching PCMCI+ mismatch on Step 2: {note}"


def test_teaching_event_study_parity_step5_seed42():
    sim5 = simulate(get_preset_switches("5", seed=42))
    lib = run_method("Event study (placebo)", sim5)
    tr = trace_event_study(sim5.switches, mode="placebo", interv_data=lib.extra["interv_data"])
    ok, note = check_teaching_parity(tr, lib.adj, lib.undecided)
    assert ok, f"Teaching Event Study mismatch on Step 5: {note}"

    lib_act = run_method("Event study (actuators only, placebo)", sim5, interv_data=lib.extra["interv_data"])
    tr_act = trace_event_study(sim5.switches, mode="actuators_only", interv_data=lib.extra["interv_data"])
    ok_a, note_a = check_teaching_parity(tr_act, lib_act.adj, lib_act.undecided)
    assert ok_a, f"Teaching Event Study (actuators only) mismatch on Step 5: {note_a}"


def test_teaching_kalman_step6_seed42():
    sim6 = simulate(get_preset_switches("6", seed=42))
    tr = trace_kalman(sim6)
    assert tr.parity_matches is True
    assert len(tr.frames) == 24


# --- Added: parity on every preset, not only Steps 1, 2 and 5 -------------------------------
# The app's default animation (PC) used to disagree with the library on 9 of 16 presets.
import pytest
from config import STEP_ORDER


@pytest.mark.parametrize("sid", STEP_ORDER)
def test_teaching_pc_and_granger_parity_all_presets(sid):
    sw = get_preset_switches(sid, seed=42)
    sim = simulate(sw)
    lib_pc = run_method("PC", sim)
    ok, note = check_teaching_parity(trace_pc(sim.data_obs), lib_pc.adj, lib_pc.undecided)
    assert ok, f"Teaching PC mismatch on Step {sid}: {note}"
    if not sw.static:
        lib_gr = run_method("Granger", sim)
        ok, note = check_teaching_parity(trace_granger(sim.data_obs), lib_gr.adj, lib_gr.undecided)
        assert ok, f"Teaching Granger mismatch on Step {sid}: {note}"
