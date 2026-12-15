"""Plain-language causal discovery glossary and tooltip helpers (Part 2.5).

Covers all 17 core terms used across the CausAICA test bed, each with:
- short:   one-line meaning for '?' tooltips
- detail:  1-2 sentence explanation for the searchable Glossary dialog
- example: tiny concrete example tied to the mini web-tension line
"""
from __future__ import annotations

from typing import Dict, List

GLOSSARY_ENTRIES: List[Dict[str, str]] = [
    {
        "term": "F1 strict",
        "short": "Harmonic mean of precision and recall on direct arrows; indirect chain arrows count as wrong.",
        "detail": "Scores how accurately a method recovers the direct causal equations (0 = none right, 1 = exact match). Indirect chain arrows count as false positives.",
        "example": "Drawing v_ref → T directly (skipping v) lowers F1 strict even though v_ref really does affect T.",
    },
    {
        "term": "F1 lenient",
        "short": "F1 score on direct arrows where real indirect chain arrows are ignored instead of penalized.",
        "detail": "Same as F1 strict except indirect chain arrows are excluded from false positives, showing whether errors are harmless shortcuts or truly wrong arrows.",
        "example": "In Step 3a (v hidden), v_ref → T is a chain arrow, so F1 lenient stays high while F1 strict drops.",
    },
    {
        "term": "chain",
        "short": "An arrow X → Y that is not direct in the equations, but follows a real directed path X → … → Y.",
        "detail": "Represents a genuine causal influence mediated through one or more intermediate variables. Shown in yellow (⇢) so it is distinguished from truly wrong arrows.",
        "example": "v_ref → T is a chain via v (v_ref → v → T); event studies find chains alongside direct arrows.",
    },
    {
        "term": "undecided",
        "short": "A pair marked uncertain or undirected (o–o, o→, —) because the data alone cannot orient it.",
        "detail": "Methods like PC, FCI, PCMCI+, and LPCMCI leave an edge undecided when two graphs produce the same correlations or a hidden confounder may explain it. Scored as not drawn.",
        "example": "In Step 1 with Gaussian noise, PC cannot orient v_ref — v without time order or non-Gaussianity.",
    },
    {
        "term": "wrong",
        "short": "A drawn arrow X → Y where X has no directed causal path to Y at all (false positive).",
        "detail": "Indicates a spurious link caused by confounding, feedback cycles, trends, or finite-sample noise. Shown in orange (✕).",
        "example": "In Step 3b (hidden disturbance h), methods draw a wrong arrow between roller speeds v and w.",
    },
    {
        "term": "missed",
        "short": "A true direct arrow in the physical equations that the method failed to draw (false negative).",
        "detail": "Occurs when an effect is too weak for sample size N, slower than tau_max, same-time (for Granger), or masked by feedback/conditioning. Shown in grey.",
        "example": "Granger misses the instantaneous sensor link T → y because VAR only tests lagged predictors.",
    },
    {
        "term": "SHD",
        "short": "Structural Hamming Distance: number of edge additions, deletions, or reversals needed to match truth (lower is better).",
        "detail": "Counts total graph edits between the learned summary matrix and the true direct graph; reversing an arrow counts as 1 edit. Zero means an exact match.",
        "example": "If a graph misses 1 true arrow and adds 2 wrong ones, SHD = 3.",
    },
    {
        "term": "MAP@3",
        "short": "Mean Average Precision over the top 3 ranked root-cause candidates (higher is better, max 1.00).",
        "detail": "Measures both whether the true fault appears in the top 3 suspects and how high it is ranked (1st scores 1.00, 2nd scores 0.50, 3rd scores 0.33).",
        "example": "In Step 7 root-cause analysis, ranking the true faulty roller 1st gives higher MAP@3 than ranking it 3rd.",
    },
    {
        "term": "d-separation",
        "short": "Graph rule telling which variables must be conditionally independent if a causal graph is right.",
        "detail": "Checks whether a conditioning set Z blocks every path between X and Y (accounting for chains, forks, and colliders). Used in Verify Check 1 to test a graph against data.",
        "example": "In v_ref → v → T, conditioning on v blocks the path, implying v_ref ⊥ T | v.",
    },
    {
        "term": "Jaccard",
        "short": "Overlap between two edge sets: shared arrows divided by all arrows drawn in either set (0 to 1).",
        "detail": "Measures stability across two runs or two data halves: 1.00 means identical graphs, 0.00 means no arrows in common.",
        "example": "If Half 1 draws 5 arrows, Half 2 draws 5 arrows, and 4 overlap, Jaccard = 4 / 6 = 0.67.",
    },
    {
        "term": "bootstrap",
        "short": "Resampling rows of the dataset with replacement to measure how stable each arrow is.",
        "detail": "Creates many synthetic datasets of the same size from one observed dataset to see which arrows appear reliably (e.g. 95 %) versus by chance (e.g. 40 %). Suitable for i.i.d. data.",
        "example": "In Step 1 (static), plain row bootstrap checks whether PC's collider v → T ← w holds across resamples.",
    },
    {
        "term": "block bootstrap",
        "short": "Bootstrap that resamples contiguous chunks (blocks) of samples to preserve time order and lags.",
        "detail": "Instead of shuffling single rows (which destroys lags), moving-block bootstrap stitches random blocks of length L together so time-series methods keep realistic dynamics.",
        "example": "With block length L = 25, lag-1 and lag-4 roller-to-tension dynamics stay intact inside each block.",
    },
    {
        "term": "placebo",
        "short": "Calm windows or runs with no intervention, used to calibrate what normal drift looks like.",
        "detail": "Provides a null distribution of before/after signal shifts when nothing was stepped. A real intervention effect must stand clearly above the placebo spread.",
        "example": "On real CSV data, calm windows stay at least one full window length away from every logged step.",
    },
    {
        "term": "twin run",
        "short": "A simulator-only identical copy of a run (same random seed) without the intervention step.",
        "detail": "Subtracting the twin run cancels all background noise, isolating the exact causal impulse response. Possible only in a simulator, never on a physical machine.",
        "example": "In Step 5, Stepped − Twin is exactly 0.00 until the sample where the step is applied.",
    },
    {
        "term": "i.i.d.",
        "short": "Independent and identically distributed samples with no time order or lag dependence.",
        "detail": "Each row is an independent snapshot drawn from the same system. Static methods (PC, FCI, GES, DirectLiNGAM) assume i.i.d. data and ignore time order if run on time series.",
        "example": "Step 1 generates 5,000 independent snapshots where time order carries no information.",
    },
    {
        "term": "time series",
        "short": "Ordered sequential measurements over time where past values drive future values.",
        "detail": "Temporal order helps orient cause before effect and unwrap feedback cycles across slices t−1 → t. Granger, VAR-LiNGAM, PCMCI+, LPCMCI, and Event study use time order.",
        "example": "Steps 2–8 record roller speeds and web tension sample by sample as the line runs.",
    },
    {
        "term": "tau_max",
        "short": "Maximum time lag (in samples) that a time-series discovery method looks back for causes.",
        "detail": "Sets how many past steps (t−1 … t−tau_max) PCMCI+, LPCMCI, Granger, or VAR-LiNGAM test. If the true physical delay exceeds tau_max, the arrow is missed.",
        "example": "In Step 4d (transport delay d = 4), PCMCI+ misses v → T when tau_max = 3 but recovers it at tau_max ≥ 4.",
    },
    {
        "term": "evidence group",
        "short": "Family of causal methods that rely on the same statistical principle (e.g. conditional independence, noise shape, equations).",
        "detail": "Group-aware ensemble voting gives each evidence group one vote so closely related methods (such as PCMCI and PCMCI+) do not double-count.",
        "example": "Conditional independence (PCMCI, PCMCI+), Prediction (Granger), and Equations (SINDy) each cast one vote.",
    },
    {
        "term": "ensemble",
        "short": "Two-stage consensus graph: per-method stability filtering (τ_stab) followed by group-aware voting across methods.",
        "detail": "Filters out random finite-sample errors by requiring arrows to survive across seeds and multiple evidence groups, while flagging direction ties as undecided (○).",
        "example": "With k = 2 and τ_stab = 0.60, an arrow is drawn only if at least two evidence groups keep it in ≥ 60 % of seeds.",
    },
]

GLOSSARY_MAP: Dict[str, Dict[str, str]] = {e["term"]: e for e in GLOSSARY_ENTRIES}


def term_help(term: str) -> str:
    """Return the concise one-line tooltip string for a glossary term."""
    entry = GLOSSARY_MAP.get(term)
    if entry is None:
        # Case-insensitive fallback
        low = term.strip().lower()
        for k, v in GLOSSARY_MAP.items():
            if k.lower() == low:
                return v["short"]
        return ""
    return entry["short"]


def term_badge_html(term: str, label: str | None = None) -> str:
    """Inline HTML label with a subtle '?' tooltip showing the plain-language meaning."""
    import html as _html

    tip = _html.escape(term_help(term), quote=True)
    shown = _html.escape(label or term)
    if not tip:
        return shown
    return (
        f'<span class="term-wrap" title="{tip}">{shown}'
        f'<span class="term-q" title="{tip}">?</span></span>'
    )


def search_glossary(query: str = "") -> List[Dict[str, str]]:
    """Filter glossary entries case-insensitively across term, short, detail, and example."""
    q = (query or "").strip().lower()
    if not q:
        return list(GLOSSARY_ENTRIES)
    return [
        e
        for e in GLOSSARY_ENTRIES
        if q in e["term"].lower()
        or q in e["short"].lower()
        or q in e["detail"].lower()
        or q in e["example"].lower()
    ]
