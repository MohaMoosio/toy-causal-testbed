"""Cascade causal-discovery engine: chain methods sequentially as filters (Part A).

Whereas Ensemble runs methods side by side and votes, a Cascade chains any number of
stages one after another so each stage only tests what the previous stage let through:
  - Links filter: keeps ALL variables in the data (so common causes are never dropped
    silently) and restricts the allowed (cause, effect, lag) candidate set.
      * Tigramite methods use native ``link_assumptions``.
      * Granger, SINDy, and ICP restrict their own regressors / library terms / candidates.
      * CCM restricts pairwise cross-mapping to allowed pairs.
      * VAR-LiNGAM, DYNOTEARS, PC, FCI, GES, DirectLiNGAM, and Event study fit normally
        and intersect the output with candidates (flagged "no speed gain").
      * Strictly monotone: a stage can only remove links, never add back a dropped link.
      * Undecided edges pass downstream as both directions.
  - Time filter: selects a boolean mask of time windows (rows, not links) via either
    ``HMM regimes`` (GaussianHMM, K in 2..4 by BIC) or ``Change / fault windows``
    (known simulator/CSV events or CUSUM on VAR residuals).
  - Data split (default ON): splits rows disjointly across links stages so confirming
    does not reuse the data that screened the links. With a time filter, splits within
    the selected windows.
"""
from __future__ import annotations

import copy
import time
import uuid
import warnings
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

from config import (
    DEFAULT_PARAMS,
    METHOD_CONFIG,
    METHOD_DATA_TYPE,
    METHOD_EVIDENCE_GROUP,
    SimSwitches,
    method_evidence_group,
    method_label,
)
from methods import MethodResult
from methods.runner import run_method
from scoring import ScoreSummary, score_graph
from simulate import SimResult
from stamp import build_stamp
from truth import TrueGraphResult

# ---------------------------------------------------------------------------
# Constants & Method Capabilities
# ---------------------------------------------------------------------------
TIME_FILTER_METHODS: List[str] = ["HMM regimes", "Change / fault windows"]

NATIVE_SPEED_GAIN_NOTES: Dict[str, str] = {
    "PCMCI+": "native link_assumptions (real speed gain)",
    "PCMCI": "native link_assumptions (real speed gain)",
    "PCMCI-nonlinear": "native link_assumptions (real speed gain)",
    "PCMCI+ (ParCorr, matched)": "native link_assumptions (real speed gain)",
    "PCMCI+ (CMIknn)": "native link_assumptions (real speed gain)",
    "LPCMCI": "native link_assumptions (real speed gain)",
    "Granger": "restricted OLS regressors (real speed gain)",
    "SINDy": "restricted library terms (real speed gain)",
    "ICP": "restricted candidate sets (real speed gain)",
    "CCM": "candidate pairs only (real speed gain)",
}

# Methods that only examine lag >= 1 (cannot test lag 0)
LAGGED_ONLY_METHODS: Set[str] = {
    "Granger",
    "PCMCI",
    "PCMCI-nonlinear",
    "SINDy",
    "ICP",
}

# Methods that output summary graphs without per-lag detail
SUMMARY_ONLY_METHODS: Set[str] = {
    "CCM",
    "PC",
    "FCI",
    "GES",
    "DirectLiNGAM",
    "Event study (actuators only, placebo)",
    "Event study (placebo)",
    "Event study (twin, simulator only)",
}

SPLIT_EXPLANATION: str = (
    "Testing on the same data that chose the links makes results look more certain than they are."
)

TOO_LITTLE_DATA_WARNING: str = "Too little data for reliable tests."


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------
@dataclass
class CascadeStage:
    """Configuration for a single stage in a cascade."""
    stage_id: str
    method: str
    filter_type: str = "links"          # "links" | "time"
    role: str = "confirm"               # "screen" | "confirm"
    alpha: float = 0.05
    params: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage_id": self.stage_id,
            "method": self.method,
            "filter_type": self.filter_type,
            "role": self.role,
            "alpha": float(self.alpha),
            "params": copy.deepcopy(self.params),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CascadeStage":
        return cls(
            stage_id=str(d.get("stage_id") or f"st_{uuid.uuid4().hex[:6]}"),
            method=str(d["method"]),
            filter_type=str(d.get("filter_type", "links")),
            role=str(d.get("role", "confirm")),
            alpha=float(d.get("alpha", DEFAULT_PARAMS["cascade_confirm_alpha"])),
            params=copy.deepcopy(dict(d.get("params") or {})),
        )


@dataclass
class StageOutcome:
    """Execution trace & funnel metrics for one stage in a cascade."""
    stage_idx: int                      # 1-based
    stage: CascadeStage
    status: str                         # "done" | "not_applicable" | "failed"
    runtime_sec: float
    n_samples_in: int
    n_samples_used: int
    n_vars_passed: int
    row_indices: np.ndarray
    candidates_in_lags: int
    candidates_out_lags: int
    pairs_in: int
    pairs_out: int
    true_links_kept: List[str]
    true_links_lost: List[str]
    adj: np.ndarray
    undecided: np.ndarray
    lag_info: Dict[Tuple[str, str], List[int]]
    speed_gain: bool
    speed_note: str
    notes: str = ""
    warnings: List[str] = field(default_factory=list)
    time_filter_info: Optional[Dict[str, Any]] = None
    tested_pairs: int = 0
    kept_pairs: int = 0
    rejected_pairs: int = 0
    untested_pairs: int = 0
    tested_lags: int = 0
    kept_lags: int = 0
    rejected_lags: int = 0
    untested_lags: int = 0
    untested_edges: Dict[str, str] = field(default_factory=dict)


@dataclass
class CascadeResult:
    """Complete output of executing a Cascade pipeline."""
    name: str
    stages: List[CascadeStage]
    split_data: bool
    variables: List[str]
    truth: TrueGraphResult
    has_truth: bool
    status: str
    stage_outcomes: List[StageOutcome]
    adj: np.ndarray
    undecided: np.ndarray
    lag_info: Dict[Tuple[str, str], List[int]]
    method_result: MethodResult
    score: Optional[ScoreSummary]
    evidence_group: Optional[str]
    data_type: str                      # "time series" | "i.i.d." | "any"
    total_runtime_sec: float
    lost_true_by_stage: Dict[str, str]
    validation_warnings: List[str]
    comparison_df: Optional[pd.DataFrame] = None
    first_alone_result: Optional[MethodResult] = None
    last_alone_result: Optional[MethodResult] = None
    notes: str = ""
    stamp: Dict[str, Any] = field(default_factory=dict)
    untested_by_edge: Dict[str, List[str]] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Preset Cascades (Part A3)
# ---------------------------------------------------------------------------
CASCADE_PRESETS: Dict[str, Dict[str, Any]] = {
    "granger_pcmciplus": {
        "label": "1. Granger (screen, α 0.2) → PCMCI+ (confirm)",
        "description": "Fast loose VAR screen trims links before PCMCI+ confirms direct and contemporaneous arrows.",
        "split_data": True,
        "stages": [
            {"method": "Granger", "filter_type": "links", "role": "screen", "alpha": 0.20, "params": {"maxlags": 5}},
            {"method": "PCMCI+", "filter_type": "links", "role": "confirm", "alpha": 0.05, "params": {"tau_max": 3}},
        ],
    },
    "sindy_icp": {
        "label": "2. SINDy (screen, low thresh) → ICP (confirm)",
        "description": "Sparse-equation screen feeds narrowed candidate sets into ICP invariance tests (needs regime changes on, F10, or Step 5 interventions).",
        "split_data": True,
        "stages": [
            {"method": "SINDy", "filter_type": "links", "role": "screen", "alpha": 0.20, "params": {"threshold": 0.02, "tau_max": 3}},
            {"method": "ICP", "filter_type": "links", "role": "confirm", "alpha": 0.05, "params": {"tau_max": 3}},
        ],
    },
    "pcmci_cmiknn": {
        "label": "3. PCMCI (screen) → PCMCI-nonlinear CMIknn (confirm)",
        "description": "Classic PCMCI narrows links so slow nonlinear CMIknn only tests surviving candidates (for Step 4e-nonlin).",
        "split_data": True,
        "stages": [
            {"method": "PCMCI", "filter_type": "links", "role": "screen", "alpha": 0.20, "params": {"tau_max": 2, "pc_alpha": 0.20}},
            {
                "method": "PCMCI-nonlinear",
                "filter_type": "links",
                "role": "confirm",
                "alpha": 0.05,
                "params": {
                    "cond_ind_test": "CMIknn",
                    "max_samples": 300,
                    "tau_max": 1,
                    "sig_samples": 25,
                    "pc_alpha": 0.20,
                },
            },
        ],
    },
    "hmm_pcmciplus": {
        "label": "4. HMM regimes (time) → PCMCI+ (confirm)",
        "description": "HMM picks 2–4 states by BIC, isolates the least-normal regime window, then runs PCMCI+ on those samples.",
        "split_data": True,
        "stages": [
            {"method": "HMM regimes", "filter_type": "time", "role": "screen", "alpha": 0.20, "params": {"k_min": 2, "k_max": 4, "selected_states": None}},
            {"method": "PCMCI+", "filter_type": "links", "role": "confirm", "alpha": 0.05, "params": {"tau_max": 3}},
        ],
    },
    "granger_pcmciplus_nl": {
        "label": "5. Granger (screen) → PCMCI+ (screen) → PCMCI-nonlinear (confirm)",
        "description": "Three-stage funnel: cheap Granger screen, conditional-independence screen, then nonlinear GPDC confirmation.",
        "split_data": True,
        "stages": [
            {"method": "Granger", "filter_type": "links", "role": "screen", "alpha": 0.20, "params": {"maxlags": 5}},
            {"method": "PCMCI+", "filter_type": "links", "role": "screen", "alpha": 0.20, "params": {"tau_max": 3}},
            {
                "method": "PCMCI-nonlinear",
                "filter_type": "links",
                "role": "confirm",
                "alpha": 0.05,
                "params": {"cond_ind_test": "GPDC", "max_samples": 500, "tau_max": 2, "pc_alpha": 0.10},
            },
        ],
    },
}

CASCADE_PRESET_ORDER: List[str] = [
    "granger_pcmciplus",
    "sindy_icp",
    "pcmci_cmiknn",
    "hmm_pcmciplus",
    "granger_pcmciplus_nl",
]


def make_stage(
    method: str,
    *,
    filter_type: Optional[str] = None,
    role: str = "confirm",
    alpha: Optional[float] = None,
    params: Optional[Dict[str, Any]] = None,
) -> CascadeStage:
    """Create a CascadeStage with sensible defaults for role & method."""
    ftype = filter_type or ("time" if method in TIME_FILTER_METHODS else "links")
    if alpha is None:
        alpha = (
            DEFAULT_PARAMS["cascade_screen_alpha"]
            if role == "screen"
            else DEFAULT_PARAMS["cascade_confirm_alpha"]
        )
    return CascadeStage(
        stage_id=f"st_{uuid.uuid4().hex[:6]}",
        method=method,
        filter_type=ftype,
        role=role,
        alpha=float(alpha),
        params=copy.deepcopy(dict(params or {})),
    )


def default_cascade_config(
    preset_key: Optional[str] = None,
    *,
    is_static: bool = False,
) -> Dict[str, Any]:
    """Return a clean, JSON-serializable cascade config dictionary."""
    if is_static and preset_key is None:
        stages = [
            make_stage("PC", filter_type="links", role="screen", alpha=DEFAULT_PARAMS["cascade_screen_alpha"]).to_dict(),
            make_stage("DirectLiNGAM", filter_type="links", role="confirm", alpha=DEFAULT_PARAMS["cascade_confirm_alpha"]).to_dict(),
        ]
        return {
            "name": "PC (screen) → DirectLiNGAM (confirm)",
            "preset_key": None,
            "split_data": bool(DEFAULT_PARAMS["cascade_default_split"]),
            "stages": stages,
        }
    key = preset_key or str(DEFAULT_PARAMS["cascade_default_preset"])
    spec = CASCADE_PRESETS[key]
    stages = [
        make_stage(
            s["method"],
            filter_type=s.get("filter_type"),
            role=s.get("role", "confirm"),
            alpha=s.get("alpha"),
            params=s.get("params"),
        ).to_dict()
        for s in spec["stages"]
    ]
    return {
        "name": spec["label"],
        "preset_key": key,
        "split_data": bool(spec.get("split_data", DEFAULT_PARAMS["cascade_default_split"])),
        "stages": stages,
    }


def stages_from_config(cfg: Optional[Dict[str, Any]]) -> List[CascadeStage]:
    if not cfg or not cfg.get("stages"):
        return []
    return [
        s if isinstance(s, CascadeStage) else CascadeStage.from_dict(s)
        for s in cfg["stages"]
    ]


def apply_uniform_tau_to_config(cfg: Dict[str, Any], tau_max: int) -> Dict[str, Any]:
    """Return a deep-copied cascade config with uniform max lag `tau_max` on every stage.

    Matches ensemble v2 (`run_part_b_benchmark_v2.py` TAU5_OVERRIDES): Granger gets fixed lag
    `tau_max` (no BIC shortcut), VAR-LiNGAM gets `lags=tau_max`, and PCMCI-nonlinear sets
    `allow_higher_tau=True` when `tau_max > 3`.
    """
    t = max(1, int(tau_max))
    out = copy.deepcopy(cfg)
    for sd in out.get("stages", []):
        if sd.get("filter_type", "links") != "links":
            continue
        m = str(sd.get("method", ""))
        if m in SUMMARY_ONLY_METHODS:
            continue
        params = sd.setdefault("params", {})
        if m == "Granger":
            params["maxlags"] = t
            params["ic"] = None
            params["fixed_lag"] = t
        elif m == "VAR-LiNGAM":
            params["lags"] = t
        elif m == "PCMCI-nonlinear":
            params["tau_max"] = t
            if t > 3:
                params["allow_higher_tau"] = True
        else:
            params["tau_max"] = t
    return out


def cascade_flow_label(stages: Sequence[CascadeStage]) -> str:
    """Render concise chain summary: 'Granger (screen) → PCMCI+ (confirm)'."""
    if not stages:
        return "(empty cascade)"
    parts: List[str] = []
    for st in stages:
        if st.filter_type == "time":
            parts.append(f"{st.method} (time)")
        else:
            extra = ""
            if st.method == "PCMCI-nonlinear" and st.params.get("cond_ind_test"):
                extra = f" [{st.params['cond_ind_test']}]"
            parts.append(f"{st.method}{extra} ({st.role})")
    return " → ".join(parts)


def cascade_evidence_group(cfg_or_stages: Any) -> Optional[str]:
    """Return the evidence group of the cascade's LAST links stage (Part A2)."""
    if isinstance(cfg_or_stages, CascadeResult):
        return cfg_or_stages.evidence_group
    stages = stages_from_config(cfg_or_stages) if isinstance(cfg_or_stages, dict) else list(cfg_or_stages)
    for st in reversed(stages):
        if st.filter_type == "links":
            grp = method_evidence_group(st.method)
            if grp is not None:
                return grp
    return None


def cascade_data_type(cfg_or_stages: Any) -> str:
    stages = stages_from_config(cfg_or_stages) if isinstance(cfg_or_stages, dict) else list(cfg_or_stages)
    if any(st.filter_type == "time" or METHOD_DATA_TYPE.get(st.method) == "time series" for st in stages):
        return "time series"
    if any(METHOD_DATA_TYPE.get(st.method) == "i.i.d." for st in stages):
        return "i.i.d."
    return "any"


def validate_cascade(stages: Sequence[CascadeStage]) -> List[str]:
    """Check stage ordering & alpha monotonicity; returns human-readable warnings (run still allowed)."""
    warns: List[str] = []
    if not stages:
        warns.append("Add at least one stage before running.")
        return warns

    links_stages = [(i + 1, st) for i, st in enumerate(stages) if st.filter_type == "links"]
    if not links_stages:
        warns.append("Add at least one links-filter stage so the cascade produces a causal graph.")
        return warns

    seen_confirm_idx: Optional[int] = None
    strictest_alpha: Optional[Tuple[int, float]] = None
    for idx, st in links_stages:
        if st.role == "screen" and seen_confirm_idx is not None:
            warns.append(
                f"Stage {idx} ({st.method}) is a **screen** stage placed after a **confirm** stage "
                f"(Stage {seen_confirm_idx}). Normally loose screening comes before strict confirmation."
            )
        if st.role == "confirm" and seen_confirm_idx is None:
            seen_confirm_idx = idx
        if strictest_alpha is not None and float(st.alpha) > strictest_alpha[1] + 1e-12:
            warns.append(
                f"Stage {idx} ({st.method}, α = {st.alpha:g}) is looser (higher α) than "
                f"Stage {strictest_alpha[0]} (α = {strictest_alpha[1]:g})."
            )
        if strictest_alpha is None or float(st.alpha) < strictest_alpha[1]:
            strictest_alpha = (idx, float(st.alpha))
    return warns


# ---------------------------------------------------------------------------
# Time Filters (HMM Regimes & Change / Fault Windows)
# ---------------------------------------------------------------------------
def _mask_to_windows(mask: np.ndarray) -> List[Tuple[int, int]]:
    """Convert boolean row mask into inclusive-exclusive contiguous intervals [(start, end), ...]."""
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return []
    breaks = np.where(np.diff(idx) > 1)[0]
    starts = np.r_[idx[0], idx[breaks + 1]]
    ends = np.r_[idx[breaks] + 1, idx[-1] + 1]
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def run_hmm_time_filter(
    sim_res: SimResult,
    *,
    k_min: int = 2,
    k_max: int = 4,
    selected_states: Optional[Sequence[int]] = None,
    min_mean_diff_sd: Optional[float] = None,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Fit GaussianHMM (K in 1..k_max), choose K by BIC, and select regime windows.

    Rejects and returns `not run: no distinct regime` when BIC prefers K = 1, or (unless
    states are manually forced) when every non-majority state's mean is within
    `min_mean_diff_sd` (default 0.5 SD) of the majority/normal state on every variable.
    """
    df = sim_res.data_obs
    X_raw = df.to_numpy(dtype=float)
    n, d = X_raw.shape
    thresh_sd = float(
        DEFAULT_PARAMS["cascade_hmm_min_mean_diff_sd"]
        if min_mean_diff_sd is None
        else min_mean_diff_sd
    )
    # Keep continuous columns for clean Gaussian HMM; fallback to all if none
    cont_cols = [j for j in range(d) if len(np.unique(np.round(X_raw[:, j], 8))) > 4]
    use_cols = cont_cols if cont_cols else list(range(d))
    X = X_raw[:, use_cols]
    d_u = X.shape[1]
    mu = np.mean(X, axis=0)
    sd = np.std(X, axis=0)
    sd_safe = np.where(sd > 1e-8, sd, 1.0)
    Xs = (X - mu) / sd_safe

    lo_k = max(2, int(k_min))
    hi_k = max(lo_k, min(4, int(k_max)))
    bic_by_k: Dict[int, float] = {}

    # Always score K = 1 (single-regime baseline) on the same diagonal-Gaussian HMM scale
    bic_1: Optional[float] = None
    if n >= 15:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                m1 = GaussianHMM(n_components=1, covariance_type="diag", n_iter=20, random_state=int(seed) + 17)
                m1.fit(Xs)
                ll1 = float(m1.score(Xs))
                bic_1 = -2.0 * ll1 + (2 * d_u) * float(np.log(max(n, 2)))
                bic_by_k[1] = bic_1
            except Exception:
                bic_1 = None

    best_model = None
    best_k = lo_k
    best_bic = float("inf")

    for k in range(lo_k, hi_k + 1):
        if n < k * 15:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                mod = GaussianHMM(
                    n_components=k,
                    covariance_type="diag",
                    n_iter=80,
                    random_state=int(seed) + k * 17,
                )
                mod.fit(Xs)
                log_l = float(mod.score(Xs))
                n_params = (k - 1) + k * (k - 1) + 2 * k * d_u
                bic = -2.0 * log_l + n_params * float(np.log(max(n, 2)))
                bic_by_k[k] = bic
                if bic < best_bic:
                    best_bic = bic
                    best_k = k
                    best_model = mod
            except Exception:
                continue

    if best_model is None or (bic_1 is not None and bic_1 <= best_bic):
        mask = np.zeros(n, dtype=bool)
        reason = (
            "not run: no distinct regime (BIC prefers 1 state)"
            if (bic_1 is not None and (best_model is None or bic_1 <= best_bic))
            else "not run: no distinct regime (HMM fit failed)"
        )
        return mask, {
            "kind": "hmm",
            "status": "not_applicable",
            "distinct_regime": False,
            "chosen_k": 1,
            "bic_by_k": {int(k): round(float(v), 1) for k, v in bic_by_k.items()},
            "states": np.zeros(n, dtype=int),
            "selected_states": [],
            "normal_state": 0,
            "state_counts": {0: n},
            "state_scores": {0: 0.0},
            "max_mean_diff_sd": 0.0,
            "min_mean_diff_sd": thresh_sd,
            "windows": [],
            "n_seams": 0,
            "change_points": [],
            "mask": mask,
            "description": reason,
        }

    states = best_model.predict(Xs).astype(int)
    counts = {c: int(np.sum(states == c)) for c in range(best_k)}
    maj_state = max(counts, key=lambda c: counts[c])
    mu_maj = np.mean(Xs[states == maj_state], axis=0) if counts[maj_state] > 0 else np.zeros(d_u)
    var_maj = np.var(Xs[states == maj_state], axis=0) if counts[maj_state] > 1 else np.ones(d_u)

    state_scores: Dict[int, float] = {}
    state_max_diff: Dict[int, float] = {}
    for c in range(best_k):
        if counts[c] == 0:
            state_scores[c] = -1.0
            state_max_diff[c] = 0.0
            continue
        mu_c = np.mean(Xs[states == c], axis=0)
        var_c = np.var(Xs[states == c], axis=0) if counts[c] > 1 else var_maj
        dist = float(np.linalg.norm(mu_c - mu_maj) / np.sqrt(d_u))
        ex_var = float(np.mean(np.maximum(0.0, var_c - var_maj)))
        state_scores[c] = round(dist + 0.5 * ex_var, 4)
        state_max_diff[c] = round(float(np.max(np.abs(mu_c - mu_maj))), 4)

    max_diff_any = max(
        (state_max_diff[c] for c in range(best_k) if c != maj_state and counts[c] > 0),
        default=0.0,
    )

    if selected_states:
        chosen_states = sorted({int(c) for c in selected_states if 0 <= int(c) < best_k and counts.get(int(c), 0) > 0})
        sel_reason = f"user-selected state(s) {chosen_states}"
    else:
        chosen_states = []
        sel_reason = "auto (least like normal operation)"

    if not chosen_states and max_diff_any < thresh_sd:
        mask = np.zeros(n, dtype=bool)
        reason = (
            f"not run: no distinct regime (max state-mean difference {max_diff_any:.2f} SD "
            f"< {thresh_sd:.2f} SD on every variable)"
        )
        return mask, {
            "kind": "hmm",
            "status": "not_applicable",
            "distinct_regime": False,
            "chosen_k": best_k,
            "bic_by_k": {int(k): round(float(v), 1) for k, v in bic_by_k.items()},
            "states": states,
            "selected_states": [],
            "normal_state": int(maj_state),
            "state_counts": counts,
            "state_scores": state_scores,
            "state_max_diff_sd": state_max_diff,
            "max_mean_diff_sd": max_diff_any,
            "min_mean_diff_sd": thresh_sd,
            "windows": [],
            "n_seams": 0,
            "change_points": [],
            "mask": mask,
            "description": reason,
        }

    if not chosen_states:
        # Pick the state with highest anomaly score (preferring non-tiny states >= 30 rows with >= thresh_sd if possible)
        non_tiny = [c for c in range(best_k) if c != maj_state and counts[c] >= 30 and state_max_diff[c] >= thresh_sd]
        pool = non_tiny or [c for c in range(best_k) if c != maj_state and counts[c] >= 30]
        pool = pool or [c for c in range(best_k) if c != maj_state and counts[c] > 0]
        pick = max(pool, key=lambda c: state_scores[c]) if pool else maj_state
        chosen_states = [int(pick)]
        sel_reason = (
            f"least like normal state {maj_state} "
            f"(max Δμ={state_max_diff[pick]:.2f} SD, anomaly={state_scores[pick]:.2f})"
        )

    mask = np.isin(states, chosen_states)
    windows = _mask_to_windows(mask)
    info = {
        "kind": "hmm",
        "status": "done",
        "distinct_regime": True,
        "chosen_k": best_k,
        "bic_by_k": {int(k): round(float(v), 1) for k, v in bic_by_k.items()},
        "states": states,
        "selected_states": chosen_states,
        "normal_state": int(maj_state),
        "state_counts": counts,
        "state_scores": state_scores,
        "state_max_diff_sd": state_max_diff,
        "max_mean_diff_sd": max_diff_any,
        "min_mean_diff_sd": thresh_sd,
        "windows": windows,
        "n_seams": max(0, len(windows) - 1),
        "change_points": [],
        "mask": mask,
        "description": (
            f"GaussianHMM picked K={best_k} by BIC; kept state(s) {chosen_states} "
            f"({int(mask.sum())}/{n} samples across {len(windows)} window(s)) — {sel_reason}."
        ),
    }
    return mask, info


def run_change_window_filter(
    sim_res: SimResult,
    *,
    window_mode: str = "auto",          # "auto" | "known" | "cusum"
    margin_before: int = 50,
    margin_after: int = 150,
    cusum_drift: float = 0.50,
    cusum_thresh: float = 8.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Select time windows around known simulator/CSV events or VAR-residual CUSUM alarms."""
    df = sim_res.data_obs
    X_raw = df.to_numpy(dtype=float)
    n, d = X_raw.shape
    mb = max(0, int(margin_before))
    ma = max(1, int(margin_after))
    meta = sim_res.meta or {}

    change_points: List[int] = []
    source_used = "cusum"

    if window_mode in ("auto", "known"):
        # 1. Known fault onset (supports both legacy meta['fault_onset'] and simulate.py meta['fault'])
        if meta.get("fault_onset") is not None:
            change_points.append(int(meta["fault_onset"]))
            source_used = "known fault onset"
        elif isinstance(meta.get("fault"), dict) and meta["fault"].get("onset") is not None:
            change_points.append(int(meta["fault"]["onset"]))
            source_used = f"known fault onset ({meta['fault'].get('type', 'fault')})"
        # 1b. Known additive steps or do-interventions injected via simulate()
        elif meta.get("additive_steps") or meta.get("do_interventions"):
            pts: List[int] = []
            for v in (meta.get("additive_steps") or {}).values():
                pts.append(int(v[0]) if isinstance(v, (tuple, list)) else int(v))
            for v in (meta.get("do_interventions") or {}).values():
                pts.append(int(v[0]) if isinstance(v, (tuple, list)) else int(v))
            change_points.extend(sorted({t for t in pts if 0 <= t < n}))
            source_used = "known intervention step"
        # 2. Known CSV logged intervention events
        elif meta.get("csv_events"):
            change_points.extend(sorted({int(e["index"]) for e in meta["csv_events"] if 0 <= int(e["index"]) < n}))
            source_used = "CSV logged events"
        # 3. Simulator environment / regime / ramp boundaries
        elif meta.get("environments") is not None:
            env_arr = np.asarray(meta["environments"], dtype=int)
            if len(env_arr) == n:
                trans = np.where(np.diff(env_arr) != 0)[0] + 1
                if len(trans) > 0:
                    change_points.extend([int(t) for t in trans])
                    source_used = f"known {meta.get('env_source', 'regime')} boundaries"

    if not change_points and window_mode != "known":
        source_used = "CUSUM on VAR(1) residuals"
        if n > 30:
            mu = np.mean(X_raw, axis=0)
            sd = np.std(X_raw, axis=0)
            Xs = (X_raw - mu) / np.where(sd > 1e-8, sd, 1.0)
            Z = np.column_stack([np.ones(n - 1), Xs[:-1]])
            Y = Xs[1:]
            coef, _, _, _ = np.linalg.lstsq(Z, Y, rcond=None)
            resid = Y - Z @ coef
            e_norm = np.linalg.norm(resid, axis=1)
            mu_e = float(np.median(e_norm))
            sd_e = float(np.std(e_norm))
            if sd_e > 1e-12:
                drift = float(cusum_drift) * sd_e
                thresh = float(cusum_thresh) * sd_e
                s_pos = 0.0
                cooldown = 0
                for t in range(len(e_norm)):
                    if cooldown > 0:
                        cooldown -= 1
                        continue
                    s_pos = max(0.0, s_pos + (e_norm[t] - mu_e - drift))
                    if s_pos > thresh:
                        change_points.append(t + 1)
                        s_pos = 0.0
                        cooldown = max(20, ma)

    mask = np.zeros(n, dtype=bool)
    for cp in sorted(set(change_points)):
        lo = max(0, int(cp) - mb)
        hi = min(n, int(cp) + ma)
        mask[lo:hi] = True
    windows = _mask_to_windows(mask)
    info = {
        "kind": "change_windows",
        "source": source_used,
        "change_points": sorted(set(change_points)),
        "margin_before": mb,
        "margin_after": ma,
        "windows": windows,
        "n_seams": max(0, len(windows) - 1),
        "mask": mask,
        "description": (
            f"{source_used}: {len(change_points)} change point(s), "
            f"margin [−{mb}, +{ma}] → {int(mask.sum())}/{n} samples across {len(windows)} window(s)."
        ),
    }
    return mask, info


# ---------------------------------------------------------------------------
# Internal Helpers: Slicing, Stage Config, Candidate Propagation
# ---------------------------------------------------------------------------
def _slice_sim_result(sim_res: SimResult, row_idx: np.ndarray) -> SimResult:
    """Slice SimResult rows while keeping ALL variables intact and aligning metadata."""
    idx = np.asarray(row_idx, dtype=int)
    df_obs_sub = sim_res.data_obs.iloc[idx].reset_index(drop=True)
    df_full_sub = (
        sim_res.data_full.iloc[idx].reset_index(drop=True)
        if sim_res.data_full is not None and len(sim_res.data_full) == len(sim_res.data_obs)
        else sim_res.data_full
    )
    meta_sub = dict(sim_res.meta or {})
    meta_sub["cascade_row_indices"] = idx.copy()
    if meta_sub.get("environments") is not None and len(meta_sub["environments"]) == len(sim_res.data_obs):
        meta_sub["environments"] = np.asarray(meta_sub["environments"], dtype=int)[idx]
    sw_sub = SimSwitches(**{**sim_res.switches.to_dict(), "N": len(idx)})
    return SimResult(
        data_full=df_full_sub,
        data_obs=df_obs_sub,
        truth=sim_res.truth,
        switches=sw_sub,
        meta=meta_sub,
    )


def _split_indices_for_links_stages(
    active_idx: np.ndarray,
    remaining_links_stages: Sequence[CascadeStage],
    sim_res: SimResult,
) -> List[np.ndarray]:
    """Partition active_idx into disjoint row index arrays for each remaining links stage.

    Uses contiguous chunks by default. When ICP is among the stages and a contiguous split
    would collapse a 2-regime array (like F10 ramp) to a single environment inside ICP's
    slice, splits contiguously within each environment so every slice stays disjoint AND
    retains all regimes.
    """
    n_k = len(remaining_links_stages)
    if n_k <= 1:
        return [active_idx.copy()]

    has_icp = any(st.method == "ICP" for st in remaining_links_stages)
    env_raw = (sim_res.meta or {}).get("environments")
    chunks = [np.asarray(c, dtype=int) for c in np.array_split(active_idx, n_k)]

    if has_icp and env_raw is not None and len(env_raw) == len(sim_res.data_obs):
        env_arr = np.asarray(env_raw, dtype=int)
        need_strat = False
        for st, ch in zip(remaining_links_stages, chunks):
            if st.method == "ICP" and len(ch) > 0:
                _, cnts = np.unique(env_arr[ch], return_counts=True)
                if int(np.sum(cnts >= 30)) < 2:
                    need_strat = True
                    break
        if need_strat:
            uniq_envs = np.unique(env_arr[active_idx])
            if len(uniq_envs) >= 2:
                strat_parts: List[List[np.ndarray]] = [[] for _ in range(n_k)]
                for e in uniq_envs:
                    e_idx = active_idx[env_arr[active_idx] == e]
                    e_splits = np.array_split(e_idx, n_k)
                    for k_i in range(n_k):
                        strat_parts[k_i].append(np.asarray(e_splits[k_i], dtype=int))
                chunks = [np.sort(np.concatenate(parts)) if parts else np.empty(0, dtype=int) for parts in strat_parts]
    return chunks


def _build_stage_cfg_override(
    stage: CascadeStage,
    candidate_links: Optional[Set[Tuple[str, str, int]]],
    extra_override: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Translate stage.alpha + stage.params + candidate_links into method cfg_override."""
    cfg = copy.deepcopy(stage.params)
    if extra_override:
        cfg.update(copy.deepcopy(extra_override))

    m = stage.method
    a = float(stage.alpha)
    if m in ("PC", "FCI", "Granger", "CCM", "ICP"):
        cfg.setdefault("alpha", a)
        cfg["alpha"] = a
    elif m in ("PCMCI+", "LPCMCI", "PCMCI+ (ParCorr, matched)", "PCMCI+ (CMIknn)"):
        cfg["pc_alpha"] = a
    elif m in ("PCMCI", "PCMCI-nonlinear"):
        cfg["alpha_level"] = a
        if "pc_alpha" not in stage.params and m == "PCMCI" and stage.role == "screen":
            cfg["pc_alpha"] = max(a, 0.20)
    elif m.startswith("Event study"):
        cfg["fdr_alpha"] = a

    if candidate_links is not None:
        cfg["candidate_links"] = set(candidate_links)
    return cfg


def _stage_lag_bounds(
    stage: CascadeStage,
    cfg_ov: Dict[str, Any],
    is_static: bool,
) -> Tuple[int, Optional[int]]:
    """Return (tau_min, tau_max_eff) testable by this stage; tau_max_eff=None for summary-only."""
    m = stage.method
    if is_static or m in SUMMARY_ONLY_METHODS:
        return (0, None)
    base = METHOD_CONFIG.get(m, {})
    tau_min = 1 if m in LAGGED_ONLY_METHODS else 0
    if m == "Granger":
        if cfg_ov.get("fixed_lag") is not None:
            t_max = int(cfg_ov["fixed_lag"])
        else:
            t_max = int(cfg_ov.get("maxlags", base.get("maxlags", 5)))
    elif m == "VAR-LiNGAM":
        t_max = int(cfg_ov.get("lags", base.get("lags", 2)))
    elif m == "PCMCI-nonlinear":
        cap = 10 if bool(cfg_ov.get("allow_higher_tau", False)) else 3
        t_max = min(cap, max(1, int(cfg_ov.get("tau_max", base.get("tau_max", 2)))))
    else:
        t_max = int(cfg_ov.get("tau_max", base.get("tau_max", 3)))
    return (tau_min, max(1, t_max))


def _partition_candidates_pre_run(
    prev_candidates: Set[Tuple[str, str, int]],
    tau_min: int,
    tau_max_eff: Optional[int],
    is_static: bool,
    open_lag0_pairs: Set[Tuple[str, str]],
) -> Tuple[Set[Tuple[str, str, int]], Set[Tuple[str, str, int]], Dict[Tuple[str, str, int], str]]:
    """Split upstream detected candidates into testable vs pre-run untested (lag-0 / lag > tau_max).

    Returns:
      - testable_orig: subset of prev_candidates (lag >= 0 or -1 wildcard) this stage CAN test.
      - method_cands: expanded (src, dst, lag >= 0) tuples to pass into the method's cfg_override
        (includes open lag-0 slots ONLY when tau_min == 0 so lagged-only -> PCMCI+ can test lag 0,
        while lagged-only -> lagged-only never treats untested speculative lag 0 as a detected edge).
      - pre_untested: dict {(src, dst, lag): reason} for links this stage cannot test.
    """
    testable_orig: Set[Tuple[str, str, int]] = set()
    method_cands: Set[Tuple[str, str, int]] = set()
    pre_untested: Dict[Tuple[str, str, int], str] = {}
    prev_pairs = {(s, d) for s, d, _ in prev_candidates}

    for c in prev_candidates:
        src, dst, lg = c
        if is_static or tau_max_eff is None:
            # Summary-only / i.i.d. tests all lags of a pair together
            testable_orig.add(c)
            method_cands.add((src, dst, 0 if lg < 0 else lg))
        elif lg < 0:
            # Wildcard lag from a summary-only upstream stage (e.g. CCM) -> expand to testable lags
            testable_orig.add(c)
            for l_i in range(tau_min, tau_max_eff + 1):
                method_cands.add((src, dst, l_i))
        elif lg == 0 and tau_min >= 1:
            pre_untested[c] = "lag 0 (lagged-only)"
        elif lg > tau_max_eff:
            pre_untested[c] = f"lag {lg} > tau_max={tau_max_eff}"
        else:
            testable_orig.add(c)
            method_cands.add(c)

    # Allow a lag-0-capable downstream stage to test lag 0 on pairs emitted by an upstream lagged-only stage
    if (not is_static) and tau_min == 0:
        for (src, dst) in (open_lag0_pairs & prev_pairs):
            method_cands.add((src, dst, 0))

    return testable_orig, method_cands, pre_untested


def _detect_post_untested(
    res: MethodResult,
    method_name: str,
    testable_orig: Set[Tuple[str, str, int]],
) -> Dict[Tuple[str, str, int], str]:
    """Identify links that were passed to the stage but skipped / left undecided by it."""
    extra = res.extra or {}
    skipped: Dict[Tuple[str, str, int], str] = {}

    if method_name == "ICP":
        no_inv = set(extra.get("no_invariant_targets") or [])
        if no_inv:
            for c in testable_orig:
                if c[1] in no_inv:
                    skipped[c] = "ICP: no invariant set"
    elif method_name.startswith("Event study"):
        tv = extra.get("tested_vars")
        if tv is not None:
            tv_set = set(tv)
            for c in testable_orig:
                if c[0] not in tv_set:
                    skipped[c] = "not intervened (skipped)"
    elif method_name == "Granger" and extra.get("restricted_candidates"):
        tp = extra.get("tested_pairs")
        if tp is not None:
            tp_set = {(str(a), str(b)) for a, b in tp}
            for c in testable_orig:
                if (c[0], c[1]) not in tp_set:
                    skipped[c] = "skipped (too few df)"
    elif method_name == "CCM":
        pd_map = extra.get("pair_details")
        if isinstance(pd_map, dict) and testable_orig:
            tested_ccm = set()
            for k in pd_map.keys():
                if " -> " in k:
                    a, b = k.split(" -> ", 1)
                    tested_ccm.add((a, b))
            for c in testable_orig:
                if (c[0], c[1]) not in tested_ccm:
                    skipped[c] = "CCM: pair skipped"
    return skipped


def _extract_detected_from_result(
    res: MethodResult,
    method_name: str,
    is_static: bool,
    tau_min: int,
    tau_max_eff: Optional[int],
) -> Tuple[Set[Tuple[str, str]], Set[Tuple[str, str, int]]]:
    """Extract ONLY genuinely detected (src, dst) pairs & (src, dst, lag) tuples (no fake lag 0)."""
    vars_list = list(res.variables)
    n = len(vars_list)
    pairs: Set[Tuple[str, str]] = set()
    cands: Set[Tuple[str, str, int]] = set()
    lag_info = res.lag_info or {}
    is_summary = is_static or (method_name in SUMMARY_ONLY_METHODS) or (tau_max_eff is None)

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            src, dst = vars_list[i], vars_list[j]
            is_undec = bool(res.undecided[i, j] > 0)
            is_dir = bool(res.adj[i, j] > 0 and not is_undec)
            if not (is_dir or is_undec):
                continue

            if is_dir:
                pairs.add((src, dst))
                if is_summary:
                    cands.add((src, dst, 0 if is_static else -1))
                else:
                    lgs = [int(lg) for lg in lag_info.get((src, dst), []) if tau_min <= int(lg) <= int(tau_max_eff)]
                    if not lgs:
                        # Method marked pair significant without per-lag detail -> wildcard within its tested range
                        lgs = [lg for lg in range(tau_min, int(tau_max_eff) + 1)]
                    for lg in lgs:
                        cands.add((src, dst, lg))
            elif is_undec:
                # Undecided edges pass downstream as BOTH directions
                for a_v, b_v in ((src, dst), (dst, src)):
                    pairs.add((a_v, b_v))
                    if is_summary:
                        cands.add((a_v, b_v, 0 if is_static else -1))
                    else:
                        cands.add((a_v, b_v, 0))
                        # Also carry any logged lagged undecided marks if present
                        for lg in lag_info.get((a_v, b_v), []):
                            if tau_min <= int(lg) <= int(tau_max_eff):
                                cands.add((a_v, b_v, int(lg)))
    return pairs, cands


def _mask_result_to_pairs(
    res: MethodResult,
    allowed_pairs: Set[Tuple[str, str]],
) -> Tuple[np.ndarray, np.ndarray, Dict[Tuple[str, str], List[int]]]:
    """Strictly intersect (adj, undecided, lag_info) with allowed directed pairs."""
    vars_list = list(res.variables)
    n = len(vars_list)
    adj = np.zeros((n, n), dtype=int)
    und = np.zeros((n, n), dtype=int)
    lag_out: Dict[Tuple[str, str], List[int]] = {}
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            pair = (vars_list[i], vars_list[j])
            if pair not in allowed_pairs:
                continue
            if res.undecided[i, j] > 0:
                und[i, j] = 1
            elif res.adj[i, j] > 0:
                adj[i, j] = 1
                if res.lag_info and pair in res.lag_info:
                    lag_out[pair] = list(res.lag_info[pair])
    return adj, und, lag_out


def _max_lag_across_stages(stages: Sequence[CascadeStage]) -> int:
    mx = 5
    for st in stages:
        if st.filter_type != "links":
            continue
        base_cfg = METHOD_CONFIG.get(st.method, {})
        for k in ("tau_max", "maxlags", "lags", "fixed_lag"):
            if k in st.params and st.params[k] is not None:
                mx = max(mx, int(st.params[k]))
            elif k in base_cfg and base_cfg[k] is not None:
                mx = max(mx, int(base_cfg[k]))
    return mx


# ---------------------------------------------------------------------------
# Main Cascade Execution Engine
# ---------------------------------------------------------------------------
def run_cascade(
    sim_res: SimResult,
    stages: Sequence[CascadeStage],
    *,
    name: str = "Cascade",
    split_data: bool = True,
    interv_data: Optional[Dict[str, Any]] = None,
    has_truth: bool = True,
    include_comparison: bool = False,
    stage_extra_overrides: Optional[Dict[str, Any]] = None,
    forbidden_targets: Optional[Sequence[str]] = None,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    stamp: Optional[Dict[str, Any]] = None,
) -> CascadeResult:
    """Execute a cascade sequentially on sim_res (keeping all variables intact)."""
    t_total = time.perf_counter()
    stage_list = [s if isinstance(s, CascadeStage) else CascadeStage.from_dict(s) for s in stages]
    obs_vars = list(sim_res.data_obs.columns)
    n_vars = len(obs_vars)
    n_rows_total = len(sim_res.data_obs)
    truth = sim_res.truth
    val_warnings = validate_cascade(stage_list)
    ev_group = cascade_evidence_group(stage_list)
    dtype = cascade_data_type(stage_list)
    max_lag_u = _max_lag_across_stages(stage_list)
    min_warn = int(DEFAULT_PARAMS["cascade_min_samples_warn"])

    # True observed direct edges for funnel tracking (simulator only)
    true_direct_pairs: Set[Tuple[str, str]] = set()
    if has_truth:
        td_obs = truth.submatrix_observed(truth.direct_adj)
        for i in range(n_vars):
            for j in range(n_vars):
                if i != j and td_obs[i, j] == 1:
                    true_direct_pairs.add((obs_vars[i], obs_vars[j]))

    if not stage_list or not any(s.filter_type == "links" for s in stage_list):
        empty_adj = np.zeros((n_vars, n_vars), dtype=int)
        empty_und = np.zeros((n_vars, n_vars), dtype=int)
        note = val_warnings[0] if val_warnings else "No stages configured."
        mr = MethodResult(
            name="Cascade", variables=obs_vars, adj=empty_adj, undecided=empty_und,
            runtime_sec=0.0, status="not_applicable", notes=note,
            extra={"evidence_group": ev_group},
        )
        return CascadeResult(
            name=name, stages=stage_list, split_data=bool(split_data),
            variables=obs_vars, truth=truth, has_truth=has_truth,
            status="not_applicable", stage_outcomes=[], adj=empty_adj, undecided=empty_und,
            lag_info={}, method_result=mr, score=None, evidence_group=ev_group,
            data_type=dtype, total_runtime_sec=0.0, lost_true_by_stage={},
            validation_warnings=val_warnings, notes=note, stamp=dict(stamp or {}),
        )

    raw_forb = forbidden_targets if forbidden_targets is not None else ((stage_extra_overrides or {}).get("forbidden_targets") or [])
    forb_present = [v for v in dict.fromkeys(str(x) for x in raw_forb) if v in set(obs_vars)]
    forb_set = set(forb_present)

    # Universe of initial candidates (before first links stage, excluding physics-forbidden targets)
    all_pairs: Set[Tuple[str, str]] = {
        (obs_vars[i], obs_vars[j])
        for i in range(n_vars)
        for j in range(n_vars)
        if i != j and obs_vars[j] not in forb_set
    }
    n_lags_init = len(all_pairs) * (1 if sim_res.switches.static else (max_lag_u + 1))

    active_mask = np.ones(n_rows_total, dtype=bool)
    current_pairs: Set[Tuple[str, str]] = set(all_pairs)
    current_candidates: Optional[Set[Tuple[str, str, int]]] = None
    open_lag0_pairs: Set[Tuple[str, str]] = set()
    outcomes: List[StageOutcome] = []
    lost_true_by_stage: Dict[str, str] = {}
    untested_by_edge: Dict[str, List[str]] = {}
    var_idx_map: Dict[str, int] = {v: i for i, v in enumerate(obs_vars)}

    # Maintain dynamic split plan for upcoming links stages (recomputed after any time filter)
    remaining_links = [s for s in stage_list if s.filter_type == "links"]
    link_chunks = (
        _split_indices_for_links_stages(np.flatnonzero(active_mask), remaining_links, sim_res)
        if (split_data and len(remaining_links) >= 2)
        else [np.flatnonzero(active_mask) for _ in remaining_links]
    )
    link_cursor = 0

    final_adj = np.zeros((n_vars, n_vars), dtype=int)
    final_und = np.zeros((n_vars, n_vars), dtype=int)
    final_lags: Dict[Tuple[str, str], List[int]] = {}
    final_status = "done"
    final_notes_parts: List[str] = []

    for s_idx, stage in enumerate(stage_list, start=1):
        if progress_cb is not None:
            progress_cb(s_idx - 1, len(stage_list), f"Stage {s_idx}/{len(stage_list)}: {stage.method}")
        t_st = time.perf_counter()
        active_idx = np.flatnonzero(active_mask)
        n_in_rows = len(active_idx)
        pairs_in_n = len(current_pairs)
        cands_in_n = n_lags_init if current_candidates is None else len(current_candidates)

        if stage.filter_type == "time":
            st_warns: List[str] = []
            if sim_res.switches.static:
                outcomes.append(
                    StageOutcome(
                        stage_idx=s_idx, stage=stage, status="not_applicable",
                        runtime_sec=time.perf_counter() - t_st,
                        n_samples_in=n_in_rows, n_samples_used=n_in_rows,
                        n_vars_passed=n_vars, row_indices=active_idx,
                        candidates_in_lags=cands_in_n, candidates_out_lags=cands_in_n,
                        pairs_in=pairs_in_n, pairs_out=pairs_in_n,
                        true_links_kept=sorted(f"{u} → {v}" for u, v in (true_direct_pairs & current_pairs)),
                        true_links_lost=[],
                        adj=np.zeros((n_vars, n_vars), dtype=int),
                        undecided=np.zeros((n_vars, n_vars), dtype=int),
                        lag_info={}, speed_gain=True, speed_note="time filter",
                        notes="Not run: time filter requires time-series data (static workspace).",
                        warnings=["Time filter skipped on static i.i.d. data."],
                    )
                )
                continue

            sub_for_tf = _slice_sim_result(sim_res, active_idx) if n_in_rows < n_rows_total else sim_res
            if stage.method == "HMM regimes":
                sub_mask, tf_info = run_hmm_time_filter(
                    sub_for_tf,
                    k_min=int(stage.params.get("k_min", DEFAULT_PARAMS["cascade_hmm_k_min"])),
                    k_max=int(stage.params.get("k_max", DEFAULT_PARAMS["cascade_hmm_k_max"])),
                    selected_states=stage.params.get("selected_states"),
                    min_mean_diff_sd=stage.params.get("min_mean_diff_sd"),
                    seed=int(sim_res.switches.seed),
                )
            else:
                sub_mask, tf_info = run_change_window_filter(
                    sub_for_tf,
                    window_mode=str(stage.params.get("window_mode", "auto")),
                    margin_before=int(stage.params.get("margin_before", DEFAULT_PARAMS["cascade_window_margin_before"])),
                    margin_after=int(stage.params.get("margin_after", DEFAULT_PARAMS["cascade_window_margin_after"])),
                    cusum_drift=float(stage.params.get("cusum_drift", DEFAULT_PARAMS["cascade_cusum_drift"])),
                    cusum_thresh=float(stage.params.get("cusum_thresh", DEFAULT_PARAMS["cascade_cusum_thresh"])),
                )

            if tf_info.get("status") == "not_applicable":
                tf_info = dict(tf_info)
                tf_info["full_mask"] = np.zeros(n_rows_total, dtype=bool)
                tf_info["full_windows"] = []
                outcomes.append(
                    StageOutcome(
                        stage_idx=s_idx, stage=stage, status="not_applicable",
                        runtime_sec=time.perf_counter() - t_st,
                        n_samples_in=n_in_rows, n_samples_used=0,
                        n_vars_passed=n_vars, row_indices=np.empty(0, dtype=int),
                        candidates_in_lags=cands_in_n, candidates_out_lags=cands_in_n,
                        pairs_in=pairs_in_n, pairs_out=pairs_in_n,
                        true_links_kept=sorted(f"{u} → {v}" for u, v in (true_direct_pairs & current_pairs)),
                        true_links_lost=[],
                        adj=final_adj.copy(), undecided=final_und.copy(),
                        lag_info=dict(final_lags),
                        speed_gain=True, speed_note="time filter (row selection)",
                        notes=str(tf_info.get("description") or "not run: no distinct regime"),
                        warnings=[],
                        time_filter_info=tf_info,
                    )
                )
                final_status = "not_applicable"
                final_notes_parts.append(f"S{s_idx} {stage.method}: {tf_info.get('description', 'not run: no distinct regime')}")
                break

            new_active_idx = active_idx[sub_mask]
            new_full_mask = np.zeros(n_rows_total, dtype=bool)
            new_full_mask[new_active_idx] = True
            active_mask = new_full_mask
            tf_info = dict(tf_info)
            tf_info["full_mask"] = new_full_mask
            tf_info["full_windows"] = _mask_to_windows(new_full_mask)

            if len(new_active_idx) < min_warn:
                st_warns.append(TOO_LITTLE_DATA_WARNING)

            # Recompute split chunks strictly within the newly selected windows for remaining links stages
            rem_links = [s for s in stage_list[s_idx:] if s.filter_type == "links"]
            link_chunks = (
                _split_indices_for_links_stages(new_active_idx, rem_links, sim_res)
                if (split_data and len(rem_links) >= 2)
                else [new_active_idx.copy() for _ in rem_links]
            )
            link_cursor = 0

            # Represent surviving candidate set visually as neutral matrix
            keep_true = sorted(f"{u} → {v}" for u, v in (true_direct_pairs & current_pairs))
            outcomes.append(
                StageOutcome(
                    stage_idx=s_idx, stage=stage,
                    status="done" if len(new_active_idx) >= 25 else "not_applicable",
                    runtime_sec=time.perf_counter() - t_st,
                    n_samples_in=n_in_rows, n_samples_used=len(new_active_idx),
                    n_vars_passed=n_vars, row_indices=new_active_idx,
                    candidates_in_lags=cands_in_n, candidates_out_lags=cands_in_n,
                    pairs_in=pairs_in_n, pairs_out=pairs_in_n,
                    true_links_kept=keep_true, true_links_lost=[],
                    adj=final_adj.copy(), undecided=final_und.copy(),
                    lag_info=dict(final_lags),
                    speed_gain=True, speed_note="time filter (row selection)",
                    notes=tf_info["description"],
                    warnings=st_warns,
                    time_filter_info=tf_info,
                )
            )
            final_notes_parts.append(f"S{s_idx} {stage.method}: {len(new_active_idx)} rows")
            if len(new_active_idx) < 25:
                final_status = "not_applicable"
                final_notes_parts.append("stopped (fewer than 25 rows left after time filter)")
                break
            continue

        # --- Links filter stage ---
        st_warns = []
        stage_row_idx = link_chunks[link_cursor] if link_cursor < len(link_chunks) else active_idx
        link_cursor += 1
        if len(stage_row_idx) < min_warn:
            st_warns.append(TOO_LITTLE_DATA_WARNING)

        is_full_slice = (len(stage_row_idx) == n_rows_total) and np.array_equal(stage_row_idx, np.arange(n_rows_total))
        sim_stage = sim_res if is_full_slice else _slice_sim_result(sim_res, stage_row_idx)
        assert list(sim_stage.data_obs.columns) == obs_vars, "All variables must reach every stage!"

        # Forward alpha/max_lag sweep overrides cleanly if provided
        m_extra = None
        if stage_extra_overrides:
            m_extra = {}
            if "alpha" in stage_extra_overrides:
                m_extra["alpha"] = stage_extra_overrides["alpha"]
            if "max_lag" in stage_extra_overrides:
                lg = int(stage_extra_overrides["max_lag"])
                if stage.method == "Granger":
                    m_extra["maxlags"] = lg
                elif stage.method == "VAR-LiNGAM":
                    m_extra["lags"] = lg
                elif stage.method == "PCMCI-nonlinear":
                    m_extra["tau_max"] = lg
                    if lg > 3:
                        m_extra["allow_higher_tau"] = True
                else:
                    m_extra["tau_max"] = lg

        cfg_ov_base = _build_stage_cfg_override(stage, None, extra_override=m_extra)
        if forb_present:
            cfg_ov_base["forbidden_targets"] = list(forb_present)
        if m_extra and "alpha" in m_extra:
            # Override stage alpha when sweeping alpha
            a_ov = float(m_extra["alpha"])
            if stage.method in ("PCMCI+", "LPCMCI", "PCMCI+ (ParCorr, matched)", "PCMCI+ (CMIknn)"):
                cfg_ov_base["pc_alpha"] = a_ov
            elif stage.method in ("PCMCI", "PCMCI-nonlinear"):
                cfg_ov_base["alpha_level"] = a_ov
            else:
                cfg_ov_base["alpha"] = a_ov

        tau_min_s, tau_max_s = _stage_lag_bounds(stage, cfg_ov_base, bool(sim_res.switches.static))
        is_restricted = current_candidates is not None

        if is_restricted:
            assert current_candidates is not None
            testable_orig, method_cands, pre_untested = _partition_candidates_pre_run(
                current_candidates, tau_min_s, tau_max_s, bool(sim_res.switches.static), open_lag0_pairs
            )
            cfg_ov = dict(cfg_ov_base)
            cfg_ov["candidate_links"] = set(method_cands)
        else:
            testable_orig = set()
            method_cands = set()
            pre_untested = {}
            cfg_ov = dict(cfg_ov_base)

        if is_restricted and stage.method in NATIVE_SPEED_GAIN_NOTES:
            speed_gain = True
            speed_note = NATIVE_SPEED_GAIN_NOTES[stage.method]
        elif is_restricted:
            speed_gain = False
            speed_note = "no speed gain (post-filtered to candidates)"
        else:
            speed_gain = True
            speed_note = "first links stage (full candidate set)"

        if len(stage_row_idx) < 25:
            res = MethodResult(
                name=stage.method, variables=obs_vars,
                adj=np.zeros((n_vars, n_vars), dtype=int),
                undecided=np.zeros((n_vars, n_vars), dtype=int),
                runtime_sec=0.0, status="not_applicable",
                notes=f"Not run: only {len(stage_row_idx)} samples available in this stage.",
            )
        elif is_restricted and len(method_cands) == 0:
            # Every incoming link was outside this stage's testable lags (e.g. lag 0 on lagged-only)
            res = MethodResult(
                name=stage.method, variables=obs_vars,
                adj=np.zeros((n_vars, n_vars), dtype=int),
                undecided=np.zeros((n_vars, n_vars), dtype=int),
                runtime_sec=0.0, status="done", lag_info={},
                notes="All incoming candidate links were untested by this stage — passed through unchanged.",
            )
        else:
            res = run_method(
                stage.method,
                sim_stage,
                interv_data=interv_data if stage.method.startswith("Event study") or stage.method == "ICP" else None,
                cfg_override=cfg_ov,
            )

        if res.status != "done":
            final_status = res.status
            final_notes_parts.append(f"S{s_idx} {stage.method}: {res.notes}")
            outcomes.append(
                StageOutcome(
                    stage_idx=s_idx, stage=stage, status=res.status,
                    runtime_sec=res.runtime_sec,
                    n_samples_in=n_in_rows, n_samples_used=len(stage_row_idx),
                    n_vars_passed=n_vars, row_indices=stage_row_idx,
                    candidates_in_lags=cands_in_n, candidates_out_lags=0,
                    pairs_in=pairs_in_n, pairs_out=0,
                    true_links_kept=[], true_links_lost=[],
                    adj=np.zeros((n_vars, n_vars), dtype=int),
                    undecided=np.zeros((n_vars, n_vars), dtype=int),
                    lag_info={}, speed_gain=speed_gain, speed_note=speed_note,
                    notes=res.notes, warnings=st_warns,
                )
            )
            break

        # Extract genuinely detected links & merge untested pass-through links unchanged
        det_pairs, det_cands = _extract_detected_from_result(
            res, stage.method, bool(sim_res.switches.static), tau_min_s, tau_max_s
        )
        stage_untested_edges: Dict[str, str] = {}

        if not is_restricted:
            # First links stage: screens from scratch (no prior selected edges to force into adj)
            st_adj, st_und, st_lags = _mask_result_to_pairs(res, all_pairs)
            next_pairs = set(det_pairs)
            next_cands = set(det_cands)

            # Track skipped pairs on stage 1 for funnel accounting (without altering adj)
            s1_untested_pairs: Set[Tuple[str, str]] = set()
            if stage.method == "ICP":
                no_inv_1 = set((res.extra or {}).get("no_invariant_targets") or [])
                s1_untested_pairs = {(u, v) for u, v in all_pairs if v in no_inv_1}
            elif stage.method.startswith("Event study"):
                tv_1 = (res.extra or {}).get("tested_vars")
                if tv_1 is not None:
                    tv_set_1 = set(tv_1)
                    s1_untested_pairs = {(u, v) for u, v in all_pairs if u not in tv_set_1}
            tested_pairs_set = all_pairs - s1_untested_pairs
            kept_pairs_set = set(next_pairs)
            rejected_pairs_set = tested_pairs_set - kept_pairs_set
            untested_pass_pairs: Set[Tuple[str, str]] = set(s1_untested_pairs)

            n_lags_per_pair = 1 if (sim_res.switches.static or tau_max_s is None) else (tau_max_s - tau_min_s + 1)
            tested_lags_n = len(tested_pairs_set) * n_lags_per_pair
            kept_lags_n = len(next_cands)
            rejected_lags_n = max(0, tested_lags_n - kept_lags_n)
            untested_lags_n = len(s1_untested_pairs) * n_lags_per_pair
            cands_in_n = tested_lags_n + untested_lags_n

            if (not sim_res.switches.static) and tau_min_s >= 1:
                open_lag0_pairs = set(next_pairs)
            else:
                open_lag0_pairs = set()
        else:
            assert current_candidates is not None
            prev_adj = final_adj.copy()
            prev_und = final_und.copy()
            prev_pairs = {(s, d) for s, d, _ in current_candidates}

            post_untested = _detect_post_untested(res, stage.method, testable_orig)
            untested_cands: Dict[Tuple[str, str, int], str] = {**pre_untested, **post_untested}
            actually_tested_orig = testable_orig - set(post_untested.keys())
            tested_orig_pairs = {(s, d) for s, d, _ in actually_tested_orig}
            tested_wildcard_pairs = {(s, d) for s, d, l in actually_tested_orig if l < 0}
            skipped_pairs_post = {(s, d) for s, d, _ in post_untested.keys()}
            tested_open_lag0 = (open_lag0_pairs & prev_pairs) - skipped_pairs_post if ((not sim_res.switches.static) and tau_min_s == 0) else set()

            # Intersect method's detections strictly against what it was allowed to test
            kept_cands: Set[Tuple[str, str, int]] = set()
            for (s, d, lg) in det_cands:
                if (s, d) in skipped_pairs_post:
                    continue
                if sim_res.switches.static or tau_max_s is None or lg < 0:
                    # Summary-only method confirms/rejects all actually-tested lags of the pair
                    for orig_c in actually_tested_orig:
                        if orig_c[0] == s and orig_c[1] == d:
                            kept_cands.add(orig_c)
                else:
                    if (s, d, lg) in actually_tested_orig:
                        kept_cands.add((s, d, lg))
                    elif (s, d) in tested_wildcard_pairs and tau_min_s <= lg <= int(tau_max_s):
                        kept_cands.add((s, d, lg))
                    elif lg == 0 and (s, d) in tested_open_lag0:
                        kept_cands.add((s, d, 0))

            kept_pairs_set = {(s, d) for s, d, _ in kept_cands}
            # Build stage summary matrix from tested-and-kept links first
            st_adj, st_und, st_lags = _mask_result_to_pairs(res, kept_pairs_set)
            # Populate st_lags strictly from kept_cands (preserving upstream lags for summary-only stages)
            st_lags = {}
            for pair in kept_pairs_set:
                keep_lgs = sorted({l for (s, d, l) in kept_cands if (s, d) == pair and l >= 0})
                if keep_lgs:
                    st_lags[pair] = keep_lgs

            # Merge untested pass-through links UNCHANGED and mark them "untested by Sk"
            reasons_by_pair: Dict[Tuple[str, str], List[str]] = {}
            for (s, d, lg), rsn in untested_cands.items():
                reasons_by_pair.setdefault((s, d), [])
                if rsn not in reasons_by_pair[(s, d)]:
                    reasons_by_pair[(s, d)].append(rsn)
                i_u, j_u = var_idx_map[s], var_idx_map[d]
                if (s, d) in kept_pairs_set:
                    if lg >= 0:
                        existing = set(st_lags.get((s, d), []))
                        existing.add(lg)
                        st_lags[(s, d)] = sorted(existing)
                else:
                    if prev_adj[i_u, j_u] > 0:
                        st_adj[i_u, j_u] = 1
                        if lg >= 0:
                            existing = set(st_lags.get((s, d), []))
                            existing.add(lg)
                            st_lags[(s, d)] = sorted(existing)
                    elif prev_und[i_u, j_u] > 0 and st_adj[j_u, i_u] == 0 and st_adj[i_u, j_u] == 0:
                        st_und[i_u, j_u] = 1
                        st_und[j_u, i_u] = 1

            # Record human-readable "untested by Sk (...)" markers
            for (s, d), rsn_list in sorted(reasons_by_pair.items()):
                lbl = f"{s} → {d}"
                tag = f"untested by S{s_idx} ({', '.join(rsn_list)})"
                stage_untested_edges[lbl] = tag
                untested_by_edge.setdefault(lbl, [])
                if tag not in untested_by_edge[lbl]:
                    untested_by_edge[lbl].append(tag)

            # Drop redundant reverse untested copy if an undecided pair got cleanly oriented
            kept_untested_keys = {
                (s, d, lg)
                for (s, d, lg) in untested_cands.keys()
                if not (
                    prev_adj[var_idx_map[s], var_idx_map[d]] == 0
                    and prev_und[var_idx_map[s], var_idx_map[d]] > 0
                    and st_adj[var_idx_map[d], var_idx_map[s]] > 0
                )
            }
            next_cands = set(kept_cands) | kept_untested_keys
            next_pairs = {(s, d) for s, d, _ in next_cands}

            # Mutually exclusive pair-level funnel counts (tested = kept + rejected; in = tested + untested; out = kept + untested)
            untested_pass_pairs = {(s, d) for s, d, _ in untested_cands.keys()} - kept_pairs_set
            rejected_pairs_set = prev_pairs - kept_pairs_set - untested_pass_pairs
            tested_pairs_set = kept_pairs_set | rejected_pairs_set

            # Lag-candidate-level counts
            tested_lags_n = len(actually_tested_orig) + len(
                {(s, d, 0) for (s, d) in tested_open_lag0 if (s, d, 0) not in actually_tested_orig}
            )
            kept_lags_n = len(kept_cands)
            rejected_lags_n = max(0, tested_lags_n - kept_lags_n)
            untested_lags_n = len(untested_cands)
            cands_in_n = len(current_candidates)

            # Refresh open_lag0_pairs: once a lag-0-capable stage tests a pair, its lag-0 slot is no longer speculative
            if (not sim_res.switches.static) and tau_min_s == 0:
                open_lag0_pairs = (open_lag0_pairs & next_pairs) - tested_open_lag0
            else:
                open_lag0_pairs = open_lag0_pairs & next_pairs

        # True-link survival tracking (simulator only) — untested pass-through links are NOT lost!
        if has_truth:
            prev_true = true_direct_pairs & current_pairs
            kept_true_set = true_direct_pairs & next_pairs
            lost_true_set = prev_true - kept_true_set
            kept_true = sorted(f"{u} → {v}" for u, v in kept_true_set)
            lost_true = sorted(f"{u} → {v}" for u, v in lost_true_set)
            for lbl in lost_true:
                lost_true_by_stage[lbl] = f"Stage {s_idx}: {stage.method} ({stage.role})"
        else:
            kept_true = []
            lost_true = []

        current_pairs = next_pairs
        current_candidates = next_cands
        final_adj = st_adj
        final_und = st_und
        final_lags = st_lags

        note_s = res.notes
        if not speed_gain:
            note_s = f"{note_s} [no speed gain]"
        if untested_pass_pairs:
            note_s = f"{note_s} [{len(untested_pass_pairs)} pair(s) untested pass-through]"
        outcomes.append(
            StageOutcome(
                stage_idx=s_idx, stage=stage, status="done",
                runtime_sec=res.runtime_sec,
                n_samples_in=n_in_rows, n_samples_used=len(stage_row_idx),
                n_vars_passed=n_vars, row_indices=stage_row_idx,
                candidates_in_lags=cands_in_n, candidates_out_lags=len(next_cands),
                pairs_in=pairs_in_n, pairs_out=len(next_pairs),
                true_links_kept=kept_true, true_links_lost=lost_true,
                adj=st_adj, undecided=st_und, lag_info=st_lags,
                speed_gain=speed_gain, speed_note=speed_note,
                notes=note_s, warnings=st_warns,
                tested_pairs=len(tested_pairs_set),
                kept_pairs=len(kept_pairs_set),
                rejected_pairs=len(rejected_pairs_set),
                untested_pairs=len(untested_pass_pairs),
                tested_lags=tested_lags_n,
                kept_lags=kept_lags_n,
                rejected_lags=rejected_lags_n,
                untested_lags=untested_lags_n,
                untested_edges=stage_untested_edges,
            )
        )
        final_notes_parts.append(
            f"S{s_idx} {stage.method}: T={len(tested_pairs_set)} K={len(kept_pairs_set)} "
            f"R={len(rejected_pairs_set)} U={len(untested_pass_pairs)} ({res.runtime_sec:.2f}s)"
        )

    if progress_cb is not None:
        progress_cb(len(stage_list), len(stage_list), "Done.")

    total_rt = time.perf_counter() - t_total
    sc = score_graph(final_adj, truth, final_und) if (has_truth and final_status == "done") else None
    notes_all = " | ".join(final_notes_parts)
    mr = MethodResult(
        name="Cascade",
        variables=obs_vars,
        adj=final_adj.copy(),
        undecided=final_und.copy(),
        runtime_sec=total_rt,
        status=final_status,
        lag_info=dict(final_lags),
        notes=notes_all,
        extra={
            "evidence_group": ev_group,
            "flow": cascade_flow_label(stage_list),
            "split_data": bool(split_data),
            "untested_by_edge": copy.deepcopy(untested_by_edge),
            "forbidden_targets": list(forb_present),
        },
    )

    comp_df: Optional[pd.DataFrame] = None
    first_res: Optional[MethodResult] = None
    last_res: Optional[MethodResult] = None
    if include_comparison:
        comp_df, first_res, last_res = build_cascade_comparison(
            sim_res, stage_list, mr, sc, total_rt,
            has_truth=has_truth, interv_data=interv_data,
            stage_outcomes=outcomes, split_data=split_data,
            forbidden_targets=forb_present,
        )

    return CascadeResult(
        name=name,
        stages=stage_list,
        split_data=bool(split_data),
        variables=obs_vars,
        truth=truth,
        has_truth=has_truth,
        status=final_status,
        stage_outcomes=outcomes,
        adj=final_adj,
        undecided=final_und,
        lag_info=final_lags,
        method_result=mr,
        score=sc,
        evidence_group=ev_group,
        data_type=dtype,
        total_runtime_sec=total_rt,
        lost_true_by_stage=lost_true_by_stage,
        validation_warnings=val_warnings,
        comparison_df=comp_df,
        first_alone_result=first_res,
        last_alone_result=last_res,
        notes=notes_all,
        stamp=dict(stamp or build_stamp(workspace_name=name, switches=sim_res.switches)),
        untested_by_edge=untested_by_edge,
    )


def _fmt_metrics(sc: ScoreSummary) -> str:
    return f"{sc.f1_strict:.2f} / {sc.f1_lenient:.2f} / {sc.found}/{sc.n_true_direct} / W={sc.wrong}"


def build_cascade_comparison(
    sim_res: SimResult,
    stages: Sequence[CascadeStage],
    cascade_mr: MethodResult,
    cascade_score: Optional[ScoreSummary],
    cascade_rt: float,
    *,
    has_truth: bool = True,
    interv_data: Optional[Dict[str, Any]] = None,
    stage_outcomes: Optional[Sequence[StageOutcome]] = None,
    split_data: bool = True,
    forbidden_targets: Optional[Sequence[str]] = None,
) -> Tuple[pd.DataFrame, Optional[MethodResult], Optional[MethodResult]]:
    """Build comparison table: Cascade vs Last method alone vs First method alone vs Baselines."""
    links_stages = [s for s in stages if s.filter_type == "links"]
    first_st = links_stages[0] if links_stages else None
    last_st = links_stages[-1] if links_stages else None
    truth = sim_res.truth
    n_obs = len(truth.observed_vars)
    forb_list = list(forbidden_targets or [])

    def _run_alone(st: CascadeStage) -> MethodResult:
        cfg_ov = _build_stage_cfg_override(st, candidate_links=None)
        if forb_list:
            cfg_ov["forbidden_targets"] = forb_list
        return run_method(
            st.method, sim_res,
            interv_data=interv_data if st.method.startswith("Event study") or st.method == "ICP" else None,
            cfg_override=cfg_ov,
        )

    last_res = _run_alone(last_st) if last_st is not None else None
    if first_st is not None and (last_st is None or first_st.stage_id != last_st.stage_id):
        first_res = _run_alone(first_st)
    else:
        first_res = last_res

    rows: List[Dict[str, Any]] = []

    def _append_row(label: str, sc: Optional[ScoreSummary], rt: float, status: str = "done") -> None:
        if status != "done":
            rows.append({
                "Model": label, "F1 strict": float("nan"), "F1 lenient": float("nan"),
                "Recall": "—", "Wrong": "—", "SHD": float("nan"),
                "Summary": f"not run ({status})", "Runtime (s)": rt,
            })
        elif sc is not None:
            rows.append({
                "Model": label, "F1 strict": sc.f1_strict, "F1 lenient": sc.f1_lenient,
                "Recall": f"{sc.found}/{sc.n_true_direct}", "Wrong": f"W={sc.wrong}",
                "SHD": float(sc.shd), "Summary": _fmt_metrics(sc), "Runtime (s)": rt,
            })
        else:
            rows.append({
                "Model": label, "F1 strict": float("nan"), "F1 lenient": float("nan"),
                "Recall": "no truth", "Wrong": "—", "SHD": float("nan"),
                "Summary": "no truth", "Runtime (s)": rt,
            })

    _append_row(f"Cascade ({cascade_flow_label(stages)})", cascade_score, cascade_rt, cascade_mr.status)
    if last_st is not None and last_res is not None:
        sc_last = score_graph(last_res.adj, truth, last_res.undecided) if (has_truth and last_res.status == "done") else None
        _append_row(f"Last method alone: {method_label(last_st.method)} (full data)", sc_last, last_res.runtime_sec, last_res.status)
    if first_st is not None and first_res is not None and (last_st is None or first_st.stage_id != last_st.stage_id):
        sc_first = score_graph(first_res.adj, truth, first_res.undecided) if (has_truth and first_res.status == "done") else None
        _append_row(f"First method alone: {method_label(first_st.method)} (full data)", sc_first, first_res.runtime_sec, first_res.status)

    if has_truth:
        all_adj = np.ones((n_obs, n_obs), dtype=int)
        np.fill_diagonal(all_adj, 0)
        sc_all = score_graph(all_adj, truth)
        sc_emp = score_graph(np.zeros((n_obs, n_obs), dtype=int), truth)
        _append_row("Baseline: all (draw every arrow)", sc_all, 0.0)
        _append_row("Baseline: empty (draw nothing)", sc_emp, 0.0)

    return pd.DataFrame(rows), first_res, last_res


def make_cascade_runner(
    cascade_cfg: Dict[str, Any],
    *,
    has_truth: bool = True,
) -> Callable[[SimResult, Dict[str, Any]], MethodResult]:
    """Return a custom_runner callable compatible with sweep.run_sweep_engine()."""
    stages = stages_from_config(cascade_cfg)
    split_data = bool(cascade_cfg.get("split_data", DEFAULT_PARAMS["cascade_default_split"]))
    name = str(cascade_cfg.get("name", "Cascade"))

    def _runner(sim_run: SimResult, cfg_ov: Dict[str, Any]) -> MethodResult:
        res = run_cascade(
            sim_run,
            stages,
            name=name,
            split_data=split_data,
            has_truth=has_truth,
            include_comparison=False,
            stage_extra_overrides=cfg_ov or None,
        )
        return res.method_result

    return _runner


def reset_cascade_config_and_state(
    ws: Any,
    state: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Reset workspace cascade builder settings back to defaults WITHOUT clearing cached results."""
    fresh = default_cascade_config(is_static=bool(ws.switches.static))
    ws.cascade_config = fresh
    if state is not None:
        prefix = f"{ws.ws_id}_casc_"
        for k in [key for key in list(state.keys()) if str(key).startswith(prefix)]:
            del state[k]
    return fresh
