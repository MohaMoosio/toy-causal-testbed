# Toy Causal Test Bed (CausAICA)

Interactive causal-discovery test bed built around a mini web-tension winding line.

## Install & Run
```bash
python -m venv .venv && .venv/Scripts/activate   # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pytest                                            # verify simulator, stability, truth, methods, CSV
python run_all.py                                 # run 20-seed benchmark, figures & REPORT_toy.md
streamlit run app.py                              # launch interactive app in your browser
```

## Workspaces & Compare
Keep unlimited independent workspaces open at once via the sidebar Workspace Manager (**New**, **Duplicate**, **Rename**, **Delete**, and **Save / Load** under `workspaces/`). Editing switches in one workspace clears only that workspace's cached results; other workspaces stay untouched. Open **Compare & check → Compare** to view settings differences, side-by-side truth and method graphs (plus an A-vs-B difference matrix for two workspaces), grouped F1/SHD charts with trivial baselines, stacked signals, and stamped CSV/PNG exports.

## Reproducibility Stamps (RR3)
Every workspace, saved workspace folder (`stamp.json`), and exported CSV or PNG carries a reproducibility stamp recording the git commit hash (and dirty state), Python and venv package versions, preset/source, all settings, seed(s), and timestamp. Inspect the full details at any time in the collapsible **Run details (reproducibility stamp)** box at the top of each workspace and in **Compare**.

## Parameter Sweep
In **Compare & check → Sweep**, vary any single setting (sample size `N`, noise `sigma` / `sigma_m`, `alpha`, `max_lag`, gains `Kp` / `Ki`, transport delay `d`, disturbance `g`, sampling factor `k`, or Step 5 intervention size/repeats) over linear or log grids across multiple seeds. The engine estimates runtime beforehand (asking confirmation above 2 minutes), runs in a background thread with a **Cancel** button, plots mean F1 ± 95% CI against trivial baselines alongside error-count curves, and automatically reports where each method breaks (> 0.10 F1 drop from its best).

## Arrow Stability
In **Compare & check → Stability**, rerun chosen methods across many independent seeds or bootstrap resamples (moving-block bootstrap for time series, plain row bootstrap for i.i.d.) to measure how often each arrow is drawn (0–100%). Inspect the stability heatmap (true direct arrows outlined in gold when ground truth exists), sort arrows by frequency, and apply a stability-selection threshold (≥ X%) to keep only solid arrows.

## Verification Checks (RR3)
In **Compare & check → Verify**, stress-test any learned graph with six independent diagnostics (PASS / WARN / FAIL + runtime): implied conditional independences via Bayes-Ball d-separation (unrolled lagged DAG when lags exist; cyclic lag-free summaries marked not testable; undecided marks handled conservatively in both directions), fake-time placebo checks for Event study, random fake-cause columns (i.i.d. + drifting AR(1)), chronological/random half-split Jaccard agreement, circular-shift/permutation shuffle null tests, and simulator/known-truth scoring.

## Load Your Own Data (CSV)
Click **From CSV (real data)** in the sidebar to upload a CSV or pick one from `data/` (two example datasets with truth graphs and logged interventions live in `data/examples/`). Before accepting, the importer checks for missing values (drop or forward-fill), constant columns, non-numeric columns, and irregular sampling, with optional resampling, optional ground-truth graph CSV (matrix or edge list), and optional logged interventions CSV (`time,variable,new_value`) calibrated against calm windows with strict overlap and minimum-event (≥ 5) safeguards.

