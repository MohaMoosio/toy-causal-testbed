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

## Workspace Tabs & Compare
Keep unlimited independent workspaces open at once using the wrapping pill-tab bar across the top of the app (each tab shows a grey/blue/green status dot; the active pill opens a **⋯** menu for **Rename**, **Duplicate**, and **Delete**; separate **+ New**, **📄 CSV**, and **💾 Save / Load** buttons sit on the right). Editing switches in one workspace clears only that workspace's cached results; other workspaces stay untouched. Open **Compare & check → Compare** to view settings differences, side-by-side truth and method graphs (with **⤢ Enlarge** focus view and an A-vs-B difference matrix), grouped F1/SHD charts and color-coded **delta tables** against a chosen reference workspace (green = better, orange = worse, grey = within ±0.02), stacked signals, and stamped CSV/PNG exports.

## Presentation & Story Mode
Toggle **🎤 Presentation mode** in the header for live meetings: it hides the sidebar, workspace tab row, stamp/download controls, and Plotly toolbars while enlarging fonts and charts for a 1280×720 projector. Inside Presentation mode, switch to **📖 Story mode** for a guided 9-step walkthrough (`1 → 2 → 2b → 3a → 3b → 4 → 5 → 6 → 8`) with **Back / Next** navigation, concise talking points, cached workspace graphs (never running anything automatically—missing steps offer an explicit button), and an optional **Show saved 20-seed scores** toggle.

## Workflow Strip, Glossary & Accessibility
A top progress strip (**Set up → Simulate → Run methods → Look at results**) highlights the active workspace's next step, and the sidebar groups all methods into four families (*i.i.d.*, *Time series*, *Interventions*, *Baselines*) with a one-click **★ Recommended** button. Click **? Glossary** in the header from any tab to open a searchable plain-language reference for all 17 terms (also available inline via `?` tooltips). Every matrix, network view, legend, and slide PNG pairs distinct colours with accessible symbols (`●` truth with white inset border, `✓` found, `⇢` chain, `×` wrong, `○` undecided, blank missed), and every matrix/heatmap includes a **⤢ Enlarge** button.

## Reproducibility Stamps (RR3)
Every workspace, saved workspace folder (`stamp.json`), and exported CSV or PNG carries a reproducibility stamp recording the git commit hash (and dirty state), Python and venv package versions, preset/source, all settings, seed(s), and timestamp. Inspect the full details at any time via the compact **ⓘ Run details** popover button on each workspace and in **Compare**.

## Parameter Sweep
In **Compare & check → Sweep**, vary any single setting (sample size `N`, noise `sigma` / `sigma_m`, `alpha`, `max_lag`, gains `Kp` / `Ki`, transport delay `d`, disturbance `g`, sampling factor `k`, or Step 5 intervention size/repeats) over linear or log grids across multiple seeds. The engine estimates runtime beforehand (asking confirmation above 2 minutes), runs in a background thread with a **Cancel** button, plots mean F1 ± 95% CI against trivial baselines alongside error-count curves, and automatically reports where each method breaks (> 0.10 F1 drop from its best).

## Arrow Stability
In **Compare & check → Stability**, rerun chosen methods across many independent seeds or bootstrap resamples (moving-block bootstrap for time series, plain row bootstrap for i.i.d.) to measure how often each arrow is drawn (0–100%). Inspect the stability heatmap (true direct arrows outlined in gold when ground truth exists), sort arrows by frequency, and apply a stability-selection threshold (≥ X%) to keep only solid arrows.

## New Methods & Evidence Groups
Six additional time-series methods are available alongside the core suite, grouped by statistical principle (*Conditional independence*, *Score / optimisation*, *Noise shape*, *Prediction*, *Dynamics reconstruction*, *Invariance*, *Equations*, *Interventions*): classic **PCMCI** (recovers closed-loop `v → T`), **CCM** (convergent cross mapping with 50 circular-shift surrogates), **ICP** (invariant causal prediction across simulator regime changes, ramps, or logged interventions), **SINDy** (sparse discrete-time equations shown next to the true equations), **PCMCI-nonlinear** (`GPDC` / `CMIknn` capped at `N ≤ 1000`, `tau_max ≤ 3`), and **DYNOTEARS** (NumPy/SciPy L-BFGS-B augmented-Lagrangian SVAR).

## Ensemble View
In **Results → Ensemble**, combine multiple methods in two stages: Stage 1 reuses the Stability engine and cache over `S` seeds (default 20, collapsing lags and keeping arrows with frequency `≥ τ_stab = 0.60`); Stage 2 casts one vote per evidence group (so close relatives do not double-count), with optional per-method weights, data-driven **Auto weights** (Gaussianity, environments, data type, nonlinearity), and five rules (**Majority of groups `k = ⌈G/2⌉`** as default, **At least k groups**, **Intersection**, **Union**, and **Pipeline** with Verify/intervention flags). Choosing **Majority of groups (`k = ⌈G/2⌉`)** as the default comes from reasoning—because the number of active groups `G` varies from 3 to 8 across presets, a fixed integer like `k = 2` ranges from 67 % agreement (`G = 3`) down to 25 % (`G = 8`)—and was **not** picked from the benchmark scores. Direction ties or undirected-only evidence are marked **undecided** (`○`) rather than dropped, accompanied by an ensemble vote matrix (`k / G` with truth overlay and per-method hover), a comparison against the fair Stage-1 single-method baseline and trivial baselines, an explanatory F1-vs-k curve, a **↺ Reset to defaults** button (restores settings from `config.py` without clearing cached runs), and integration into **Compare** and **Sweep**.

## Verification Checks (RR3)
In **Compare & check → Verify**, stress-test any learned graph with six independent diagnostics (PASS / WARN / FAIL + runtime): implied conditional independences via Bayes-Ball d-separation (unrolled lagged DAG when lags exist; cyclic lag-free summaries marked not testable; undecided marks handled conservatively in both directions), fake-time placebo checks for Event study, random fake-cause columns (i.i.d. + drifting AR(1)), chronological/random half-split Jaccard agreement, circular-shift/permutation shuffle null tests, and simulator/known-truth scoring.

## Load Your Own Data (CSV)
Click **📄 CSV** in the top workspace toolbar to upload a CSV or pick one from `data/` (two example datasets with truth graphs and logged interventions live in `data/examples/`). Before accepting, the importer checks for missing values (drop or forward-fill), constant columns, non-numeric columns, and irregular sampling, with optional resampling, optional ground-truth graph CSV (matrix or edge list), and optional logged interventions CSV (`time,variable,new_value`) calibrated against calm windows with strict overlap and minimum-event (≥ 5) safeguards.

