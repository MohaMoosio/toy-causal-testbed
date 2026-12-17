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
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Fit GaussianHMM (K in k_min..k_max), choose K by BIC, and select regime windows.

    Default selection (when selected_states is None): the single state that is least like
    normal operation (largest distance + excess variance from the largest-occupancy state).
    """
    df = sim_res.data_obs
    X_raw = df.to_numpy(dtype=float)
    n, d = X_raw.shape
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

    if best_model is None:
        mask = np.ones(n, dtype=bool)
        return mask, {
            "kind": "hmm",
            "chosen_k": 1,
            "bic_by_k": bic_by_k,
            "states": np.zeros(n, dtype=int),
            "selected_states": [0],
            "state_counts": {0: n},
            "state_scores": {0: 0.0},
            "windows": [(0, n)],
            "n_seams": 0,
            "change_points": [],
            "mask": mask,
            "description": "HMM fit failed; kept all samples.",
        }

    states = best_model.predict(Xs).astype(int)
    counts = {c: int(np.sum(states == c)) for c in range(best_k)}
    maj_state = max(counts, key=lambda c: counts[c])
    mu_maj = np.mean(Xs[states == maj_state], axis=0) if counts[maj_state] > 0 else np.zeros(d_u)
    var_maj = np.var(Xs[states == maj_state], axis=0) if counts[maj_state] > 1 else np.ones(d_u)

    state_scores: Dict[int, float] = {}
    for c in range(best_k):
        if counts[c] == 0:
            state_scores[c] = -1.0
            continue
        mu_c = np.mean(Xs[states == c], axis=0)
        var_c = np.var(Xs[states == c], axis=0) if counts[c] > 1 else var_maj
        dist = float(np.linalg.norm(mu_c - mu_maj) / np.sqrt(d_u))
        ex_var = float(np.mean(np.maximum(0.0, var_c - var_maj)))
        state_scores[c] = round(dist + 0.5 * ex_var, 4)

    if selected_states:
        chosen_states = sorted({int(c) for c in selected_states if 0 <= int(c) < best_k and counts.get(int(c), 0) > 0})
        sel_reason = f"user-selected state(s) {chosen_states}"
    else:
        chosen_states = []
        sel_reason = "auto (least like normal operation)"

    if not chosen_states:
        # Pick the state with highest anomaly score (preferring non-tiny states >= 30 rows if possible)
        non_tiny = [c for c in range(best_k) if c != maj_state and counts[c] >= 30]
        pool = non_tiny if non_tiny else [c for c in range(best_k) if c != maj_state and counts[c] > 0]
        pick = max(pool, key=lambda c: state_scores[c]) if pool else maj_state
        chosen_states = [int(pick)]
        sel_reason = f"least like normal state {maj_state} (anomaly score={state_scores[pick]:.2f})"

    mask = np.isin(states, chosen_states)
    windows = _mask_to_windows(mask)
    info = {
        "kind": "hmm",
        "chosen_k": best_k,
        "bic_by_k": {int(k): round(float(v), 1) for k, v in bic_by_k.items()},
        "states": states,
        "selected_states": chosen_states,
        "normal_state": int(maj_state),
        "state_counts": counts,
        "state_scores": state_scores,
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
        # 1. Known fault onset
        if meta.get("fault_onset") is not None:
            change_points.append(int(meta["fault_onset"]))
            source_used = "known fault onset"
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


def _extract_output_candidates(
    res: MethodResult,
    method_name: str,
    max_lag_universe: int,
    prev_candidates: Optional[Set[Tuple[str, str, int]]],
) -> Tuple[Set[Tuple[str, str]], Set[Tuple[str, str, int]]]:
    """Extract surviving directed pairs & (src, dst, lag) tuples; undecided -> both directions."""
    vars_list = list(res.variables)
    n = len(vars_list)
    pairs: Set[Tuple[str, str]] = set()
    cands: Set[Tuple[str, str, int]] = set()
    lag_info = res.lag_info or {}
    is_summary_only = method_name in SUMMARY_ONLY_METHODS
    is_lagged_only = method_name in LAGGED_ONLY_METHODS
    all_lags = list(range(0, max_lag_universe + 1))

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
                if is_summary_only:
                    lgs = all_lags
                else:
                    lgs = list(lag_info.get((src, dst), []))
                    if not lgs:
                        lgs = list(range(1, max_lag_universe + 1)) if is_lagged_only else all_lags
                    if is_lagged_only and 0 not in lgs:
                        # Upstream stage could not test lag 0; keep lag 0 open ONLY for surviving pairs
                        lgs = [0] + lgs
                for lg in lgs:
                    if 0 <= int(lg) <= max_lag_universe:
                        cands.add((src, dst, int(lg)))
            elif is_undec:
                # Undecided edges pass downstream as BOTH directions
                for a_v, b_v in ((src, dst), (dst, src)):
                    pairs.add((a_v, b_v))
                    for lg in all_lags:
                        cands.add((a_v, b_v, lg))

    if prev_candidates is not None:
        prev_pairs = {(s, d) for s, d, _ in prev_candidates}
        pairs &= prev_pairs
        cands &= prev_candidates
        cands = {(s, d, l) for (s, d, l) in cands if (s, d) in pairs}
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

    # Universe of initial candidates (before first links stage)
    all_pairs: Set[Tuple[str, str]] = {(obs_vars[i], obs_vars[j]) for i in range(n_vars) for j in range(n_vars) if i != j}
    n_lags_init = len(all_pairs) * (1 if sim_res.switches.static else (max_lag_u + 1))

    active_mask = np.ones(n_rows_total, dtype=bool)
    current_pairs: Set[Tuple[str, str]] = set(all_pairs)
    current_candidates: Optional[Set[Tuple[str, str, int]]] = None
    outcomes: List[StageOutcome] = []
    lost_true_by_stage: Dict[str, str] = {}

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
                else:
                    m_extra["tau_max"] = lg

        cfg_ov = _build_stage_cfg_override(stage, current_candidates, extra_override=m_extra)
        if m_extra and "alpha" in m_extra:
            # Override stage alpha when sweeping alpha
            a_ov = float(m_extra["alpha"])
            if stage.method in ("PCMCI+", "LPCMCI", "PCMCI+ (ParCorr, matched)", "PCMCI+ (CMIknn)"):
                cfg_ov["pc_alpha"] = a_ov
            elif stage.method in ("PCMCI", "PCMCI-nonlinear"):
                cfg_ov["alpha_level"] = a_ov
            else:
                cfg_ov["alpha"] = a_ov

        is_restricted = current_candidates is not None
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

        # Enforce strict monotonicity against current_pairs / current_candidates
        st_adj, st_und, st_lags = _mask_result_to_pairs(res, current_pairs)
        next_pairs, next_cands = _extract_output_candidates(res, stage.method, max_lag_u, current_candidates)

        # True-link survival tracking (simulator only)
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
            )
        )
        final_notes_parts.append(f"S{s_idx} {stage.method}: {pairs_in_n}→{len(next_pairs)} pairs ({res.runtime_sec:.2f}s)")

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
) -> Tuple[pd.DataFrame, Optional[MethodResult], Optional[MethodResult]]:
    """Build comparison table: Cascade vs Last method alone vs First method alone vs Baselines."""
    links_stages = [s for s in stages if s.filter_type == "links"]
    first_st = links_stages[0] if links_stages else None
    last_st = links_stages[-1] if links_stages else None
    truth = sim_res.truth
    n_obs = len(truth.observed_vars)

    def _run_alone(st: CascadeStage) -> MethodResult:
        cfg_ov = _build_stage_cfg_override(st, candidate_links=None)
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
