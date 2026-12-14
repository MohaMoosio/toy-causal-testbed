"""Trivial baseline methods: draw every arrow and draw nothing."""
from __future__ import annotations

import time
from typing import List

import numpy as np

from methods import MethodResult


def run_baseline_all(variables: List[str]) -> MethodResult:
    t0 = time.perf_counter()
    n = len(variables)
    adj = np.ones((n, n), dtype=int)
    np.fill_diagonal(adj, 0)
    undec = np.zeros((n, n), dtype=int)
    return MethodResult(
        name="Baseline: all",
        variables=list(variables),
        adj=adj,
        undecided=undec,
        runtime_sec=time.perf_counter() - t0,
        status="done",
        notes="Trivial baseline: draws every off-diagonal arrow.",
    )


def run_baseline_empty(variables: List[str]) -> MethodResult:
    t0 = time.perf_counter()
    n = len(variables)
    adj = np.zeros((n, n), dtype=int)
    undec = np.zeros((n, n), dtype=int)
    return MethodResult(
        name="Baseline: empty",
        variables=list(variables),
        adj=adj,
        undecided=undec,
        runtime_sec=time.perf_counter() - t0,
        status="done",
        notes="Trivial baseline: draws no arrows.",
    )
