# Toy Causal Test Bed — Benchmark & Theory Report

Generated programmatically on **2026-12-11 17:43:23** over **20 seeds (42–61)** (total runtime 1235.8 s). Every number below is computed directly from code outputs in `results/`.

Statement labels: `[Result]` (direct empirical measurement), `[Interpretation]` (theoretical explanation), `[Hypothesis]` (expected mechanism), `EXPLORATORY` (optional extension).

## 1. STOP Gate Outcomes & System Calibration

### STOP Gate A — Closed-Loop Stability, Option 3 F2 Scaling & Actuator Noise

`[Result]` With original gains (`Kp = 0.40, Ki = 0.10`) and unscaled F2, presets `4d` and `8` were unstable (`max |λ| = 1.18854`, 10,000-step simulation overflowed). Following Option 3, F2 scales every input gain by `(1 - a_new) / (1 - a_old)` (`scale_v = scale_w = 1/6 = 0.1667`, `scale_T = 0.15`) so open-loop DC gain matches Step 2 exactly. Closed-loop controller output includes realistic actuator noise `e_c` with **`sigma_c = 0.02`**.

- Scaled F2 input gains: `b_uv = 0.0833`, `b_cw = 0.0833`, `b_T = 0.0900`, `g_v = g_w = 0.0833`, `f5_weak_gain = 0.00833`.
- Unified PI gains for all closed-loop presets (`4..8`): **`Kp = 0.40`, `Ki = 0.015`**. Note: with `F2` (`a_T = 0.97, a_w = 0.95`) and `F1` (`d = 4`), the global mathematical infimum of `max |λ|` over all PI gains is `0.9740` (so `max |λ| ≤ 0.95` is mathematically unreachable when open-loop `a_T = 0.97`). `Kp = 0.40, Ki = 0.015` achieves `max |λ| = 0.9739` (`4–7`) and `0.9849` (`4d, 8`), 10,000-step `max |x| ≤ 1.65×` Step 4, and **76–85 %** `std(T)` reduction vs open loop.

| Preset | Closed loop | `max |λ|` | 10,000-step `max |x|` | Stable? |
|---|:---:|---:|---:|:---:|
| `1` | No | 0.00000 | 0.000 | PASS |
| `2` | No | 0.80000 | 17.501 | PASS |
| `2b` | No | 0.80000 | 17.501 | PASS |
| `3a` | No | 0.80000 | 17.501 | PASS |
| `3b` | No | 0.95000 | 17.501 | PASS |
| `3b-strong` | No | 0.80000 | 17.501 | PASS |
| `4` | Yes | 0.97385 | 5.579 | PASS |
| `4b` | Yes | 0.97385 | 5.714 | PASS |
| `4b-hidden` | Yes | 0.97385 | 5.714 | PASS |
| `4c` | Yes | 0.97385 | 5.243 | PASS |
| `4d` | Yes | 0.98489 | 9.189 | PASS |
| `4e-nonlin` | No | 0.95000 | 17.017 | PASS |
| `5` | Yes | 0.97385 | 5.579 | PASS |
| `6` | Yes | 0.97385 | 5.579 | PASS |
| `7` | Yes | 0.97385 | 5.579 | PASS |
| `8` | Yes | 0.98489 | 6.622 | PASS |

### F4 Feedforward Cancellation Check (`kf = 0.60`)

| Preset | `kf` | Transient peak `|T|` (% open loop) | 40-step mean `|T|` (% open loop) | Steady-state `|T|` (% open loop) |
|---|---:|---:|---:|---:|
| `4b` | 0.60 | 8.62 % | 1.69 % | 0.0003 % |
| `8` | 0.60 | 9.75 % | 3.86 % | 0.1678 % |

### STOP Gate B — Method Execution & Runtime Budget

`[Result]` All scheduled methods completed with 0 failures across all 20 seeds. With actuator noise `e_c` (`sigma_c = 0.02`), `Granger` (`statsmodels.VAR`) and `VAR-LiNGAM` (`lingam.VARLiNGAM`) run natively with **no OLS fallback or jitter workarounds**.
- `[Result]` **Nonlinear `PCMCI+ (CMIknn)` runtime (STOP gate B):** At default settings (`N = 5000, tau_max = 3`), k-NN shuffle testing exceeds the 5-minute per-run STOP gate B limit (even `N = 1000, tau_max = 2, sig_samples = 100` exceeded 180 s for one run). Therefore `PCMCI+ (CMIknn)` is configured in `config.py` with `max_samples = 400, tau_max = 1, sig_samples = 30, pc_alpha = 0.05` (~20–30 s/seed) and run across all 20 seeds on Step `4e-nonlin`.

## 2. Master Summary Table (Method × Step, F1 Strict — 20-Seed Mean)

| Method | Data type | `1` | `2` | `2b` | `3a` | `3b` | `3b-strong` | `4` | `4b` | `4b-hidden` | `4c` | `4d` | `4e-nonlin` | `5` | `6` | `8` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PC | `i.i.d.` | 0.750 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| FCI | `i.i.d.` | 0.333 | — | — | — | 0.333 | 0.333 | — | — | — | — | — | — | — | — | — |
| GES | `i.i.d.` | 0.750 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| DirectLiNGAM (Gaussian) | `i.i.d.` | 0.385 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| DirectLiNGAM (Laplace) | `i.i.d.` | 1.000 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| Baseline: all | `any` | 0.286 | 0.286 | 0.286 | 0.261 | 0.286 | 0.286 | 0.333 | 0.378 | 0.400 | 0.320 | 0.333 | 0.320 | 0.333 | 0.261 | 0.306 |
| Baseline: empty | `any` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Granger | `time series` | — | 0.716 | 0.587 | 0.661 | 0.621 | 0.619 | 0.706 | 0.772 | 0.746 | 0.590 | 0.706 | 0.840 | 0.706 | 0.597 | 0.706 |
| VAR-LiNGAM | `time series` | — | 0.881 | 0.666 | 0.658 | 0.640 | 0.630 | 0.681 | 0.707 | 0.760 | 0.574 | 0.660 | — | 0.681 | — | 0.592 |
| PCMCI+ | `time series` | — | 0.995 | 0.833 | 0.771 | 0.961 | 0.975 | 0.813 | 0.830 | 0.900 | 0.820 | 0.751 | 0.780 | 0.813 | 0.619 | 0.712 |
| LPCMCI | `time series` | — | — | — | — | 0.705 | 0.717 | 0.894 | — | — | — | — | — | — | — | — |
| PCMCI+ (ParCorr, matched) | `time series` | — | — | — | — | — | — | — | — | — | — | — | 0.750 | — | — | — |
| PCMCI+ (CMIknn) | `time series` | — | — | — | — | — | — | — | — | — | — | — | 0.282 | — | — | — |
| Event study (actuators only, placebo) | `time series` | — | — | — | — | — | — | — | — | — | — | — | — | 0.253 | — | — |
| Event study (placebo) | `time series` | — | — | — | — | — | — | — | — | — | — | — | — | 0.427 | — | — |
| Event study (twin, simulator only) | `time series` | — | — | — | — | — | — | — | — | — | — | — | — | 0.444 | — | — |

![Cross-step F1 progression](figures/cross_step_f1_all.png)

## 3. Step `4b` vs `4b-hidden` — Direct vs Total Effect Cancellation Diagnostics

`[Result]` Across 20 seeds, feedforward cancels the **pairwise / total** effect of `v` on `T`, whereas conditioning on `(w, c)` (or exploiting the 2-step lag separation in VAR) still exposes the **direct** lag-1 mechanism `v → T`:

| Step | Pairwise `corr(v[t-1], T[t])` | Granger `v→T` rate | Granger `B1[v→T]` | Granger Wald `F` | VAR-LiNGAM `v→T` rate | VAR-LiNGAM `B1` | PCMCI+ `v→T` rate | PCMCI+ lag-1 ParCorr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `2` | -0.683 ± 0.036 | 100 % | -0.598 ± 0.001 | 11048.3 | 100 % | -0.478 ± 0.071 | 100 % | -0.362 ± 0.004 |
| `4` | -0.524 ± 0.019 | 100 % | -0.603 ± 0.004 | 713.9 | 100 % | -0.434 ± 0.068 | 10 % | -0.051 ± 0.050 |
| `4b` | 0.029 ± 0.005 | 100 % | -0.603 ± 0.004 | 491.5 | 100 % | -0.263 ± 0.168 | 30 % | 0.007 ± 0.021 |
| `4b-hidden` | 0.029 ± 0.005 | 100 % | -0.601 ± 0.004 | 843.2 | 100 % | -0.380 ± 0.093 | 100 % | -0.031 ± 0.054 |

## 3b. Step `4` Investigation — Why PCMCI+ Misses `v → T` in 90 % of Seeds While Granger Finds 100 %

`[Result]` On plain Step `4` (closed loop, **no feedforward**), `corr(v[t-1], T[t]) = -0.524` and Granger finds `v → T` in **100 %** of seeds (`F = 714`), yet default `PCMCI+ (tau_min=0, tau_max=3, pc_alpha=0.01)` finds `v → T` in only **10 %** (2/20) of seeds. Direct inspection of Seed 43 (where `v → T` is missed) pinpoints the exact mechanism in Phase 1 (`PC1`):

| Conditioning set `Z` for `(v, t-1) → (T, t)` (Seed 43) | ParCorr `r` | `p`-value | Outcome |
|---|---:|---:|---|
| `Z = empty (marginal)` | -0.5555 | 0.0000 | Strongly significant (`p ≈ 0`) |
| `Z = {T[t-1]} (PC1 depth-1)` | -0.0224 | 0.1134 | **PRUNED by PC1 (`p > 0.01`)** |
| `Z = {w[t-1]}` | -0.8287 | 0.0000 | Strongly significant (`p ≈ 0`) |
| `Z = {T[t-1], w[t-1]} (full true parents)` | -0.8662 | 0.0000 | Strongly significant (`p ≈ 0`) |

| 20-Seed Ablation on Step `4` | `v → T` detection rate | Mean lag-1 ParCorr | Median `p`-value | Overall F1 strict |
|---|---:|---:|---:|---:|
| Default PCMCI+ (tau_min=0, tau_max=3, pc_alpha=0.01) | **10.0 %** | -0.0514 | 0.1622 | 0.813 |
| PCMCI+ with tau_max=5 (tau_min=0, pc_alpha=0.01) | **10.0 %** | -0.0513 | 0.1720 | 0.777 |
| PCMCI+ with pc_alpha=None (auto, tau_min=0, tau_max=3) | **65.0 %** | -0.1340 | 0.1622 | 0.871 |
| PCMCI+ without contemp phase (tau_min=1, tau_max=3) | **10.0 %** | -0.0665 | 0.1622 | 0.590 |
| Classic PCMCI run_pcmci (tau_min=1, tau_max=3) | **100.0 %** | -0.5113 | 0.0000 | 0.569 |

- `[Result]` **Exact cause:** Neither `tau_max = 5` (`10 %`) nor removing the contemporaneous phase (`tau_min = 1` in PCMCI+: `10 %`) changes the result. Instead, in Phase 1 (`PC1`), `T[t-1]` enters `Z` first (strongest autocorrelation). Because the PI controller makes `w[t-1]` track `v[t-1]`, conditioning on `{T[t-1]}` **alone** (without `w[t-1]`) leaves `ParCorr(v[t-1], T[t] | T[t-1]) = -0.022 (p = 0.113 > 0.01)`, so `PC1` prunes `(v, t-1)` at depth 1 and `PCMCI+` never tests it again.
- `[Result]` Relaxing Phase-1 pruning (`pc_alpha = None`, automatic AIC) raises `v → T` detection to **65 %** (`F1 = 0.871`), and classic `run_pcmci` (which tests all lagged pairs in Phase 2 against `parents(T) ∪ parents(v)`, including `w[t-1]`) recovers **`v → T` in 100 % of seeds** (`ParCorr = -0.511, p = 0`), matching Granger.

## 4. Step-by-Step Results & Theory

### Step `1` — Static chain and collider

- **True direct graph (5 arrows):** `T→y` (lag [0]), `c→w` (lag [0]), `u→v` (lag [0]), `v→T` (lag [0]), `w→T` (lag [0])
- **Observed variables:** `u, v, c, w, T, y` · **Hidden variables:** none

| Method | F / W / C / M / U | F1 strict (95% CI) | F1 lenient (95% CI) | SHD | Runtime (s) |
|---|---:|---:|---:|---:|---:|
| PC [i.i.d.] | 3.0 / 0.0 / 0.0 / 2.0 / 4.0 | 0.750 ± 0.000 | 0.750 ± 0.000 | 2.00 | 0.00 |
| FCI [i.i.d.] | 1.0 / 0.0 / 0.0 / 4.0 / 8.0 | 0.333 ± 0.000 | 0.333 ± 0.000 | 4.00 | 0.01 |
| GES [i.i.d.] | 3.0 / 0.0 / 0.0 / 2.0 / 4.0 | 0.750 ± 0.000 | 0.750 ± 0.000 | 2.00 | 0.01 |
| DirectLiNGAM (Gaussian) [i.i.d.] | 2.5 / 4.8 / 0.7 / 2.5 / 0.0 | 0.385 ± 0.070 | 0.411 ± 0.080 | 5.55 | 0.05 |
| DirectLiNGAM (Laplace) [i.i.d.] | 5.0 / 0.0 / 0.0 / 0.0 / 0.0 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.00 | 0.05 |
| Baseline: all | 5.0 / 19.0 / 6.0 / 0.0 / 0.0 | 0.286 ± 0.000 | 0.345 ± 0.000 | 25.00 | 0.00 |
| Baseline: empty | 0.0 / 0.0 / 0.0 / 5.0 / 0.0 | 0.000 ± 0.000 | 0.000 ± 0.000 | 5.00 | 0.00 |

- `[Interpretation]` PC `[i.i.d.]` (F1 strict 0.750) and GES `[i.i.d.]` recover the exact Markov equivalence class: they orient the collider `v → T ← w` and propagate `T → y`, while leaving `u — v` and `c — w` undirected.
- `[Interpretation]` DirectLiNGAM `[i.i.d.]` fails under Gaussian noise (F1 strict 0.385) because Gaussian linear models are directionally unidentifiable, but reaches F1 strict 1.000 under Laplace non-Gaussian noise.
- `[Interpretation]` FCI `[i.i.d.]` leaves uncertain PAG circle marks because it does not assume causal sufficiency.

### Step `2` — Add time

- **True direct graph (5 arrows):** `T→y` (lag [0]), `c→w` (lag [1]), `u→v` (lag [1]), `v→T` (lag [1]), `w→T` (lag [1])
- **Observed variables:** `u, v, c, w, T, y` · **Hidden variables:** none

| Method | F / W / C / M / U | F1 strict (95% CI) | F1 lenient (95% CI) | SHD | Runtime (s) |
|---|---:|---:|---:|---:|---:|
| Granger [time series] | 5.0 / 2.0 / 2.0 / 0.0 / 0.0 | 0.716 ± 0.015 | 0.836 ± 0.020 | 4.00 | 0.05 |
| VAR-LiNGAM [time series] | 5.0 / 0.8 / 0.8 / 0.0 / 0.0 | 0.881 ± 0.060 | 0.932 ± 0.034 | 1.60 | 0.06 |
| PCMCI+ [time series] | 5.0 / 0.1 / 0.0 / 0.0 / 0.2 | 0.995 ± 0.010 | 0.995 ± 0.010 | 0.05 | 0.51 |
| Baseline: all | 5.0 / 19.0 / 6.0 / 0.0 / 0.0 | 0.286 ± 0.000 | 0.345 ± 0.000 | 25.00 | 0.00 |
| Baseline: empty | 0.0 / 0.0 / 0.0 / 5.0 / 0.0 | 0.000 ± 0.000 | 0.000 ± 0.000 | 5.00 | 0.00 |

- `[Interpretation]` Discrete time breaks Markov equivalence: PCMCI+ `[time series]` reaches F1 strict 0.995 by testing both lagged (`u→v`, `c→w`, `v→T`, `w→T`) and contemporaneous (`T→y`) links.
- `[Interpretation]` Multivariate Granger `[time series]` (F1 strict 0.716) recovers lag-1 edges cleanly via VAR(p) but relies only on lags >= 1, leaking the instantaneous `T → y` sensor relationship into lagged correlations.

### Step `2b` — Slow logger

- **True direct graph (5 arrows):** `T→y` (lag [0]), `c→w` (lag [1]), `u→v` (lag [1]), `v→T` (lag [1]), `w→T` (lag [1])
- **Observed variables:** `u, v, c, w, T, y` · **Hidden variables:** none

| Method | F / W / C / M / U | F1 strict (95% CI) | F1 lenient (95% CI) | SHD | Runtime (s) |
|---|---:|---:|---:|---:|---:|
| Granger [time series] | 5.0 / 1.2 / 6.0 / 0.0 / 0.0 | 0.587 ± 0.025 | 0.911 ± 0.056 | 7.20 | 0.05 |
| VAR-LiNGAM [time series] | 5.0 / 3.1 / 2.2 / 0.0 / 0.0 | 0.666 ± 0.043 | 0.778 ± 0.052 | 5.30 | 0.06 |
| PCMCI+ [time series] | 5.0 / 0.0 / 2.0 / 0.0 / 0.5 | 0.833 ± 0.000 | 1.000 ± 0.000 | 2.00 | 0.92 |
| Baseline: all | 5.0 / 19.0 / 6.0 / 0.0 / 0.0 | 0.286 ± 0.000 | 0.345 ± 0.000 | 25.00 | 0.00 |
| Baseline: empty | 0.0 / 0.0 / 0.0 / 5.0 / 0.0 | 0.000 ± 0.000 | 0.000 ± 0.000 | 5.00 | 0.00 |

- `[Interpretation]` Subsampling by k=5 compresses lag-1 physics into same-time dependence, degrading lag-only Granger `[time series]` (F1 strict 0.587) into indirect chain arrows.
- `[Interpretation]` PCMCI+ `[time series]` (F1 strict 0.833) handles same-time links in its contemporaneous phase.

### Step `3a` — Hidden mediator

- **True direct graph (5 arrows):** `T→y` (lag [0]), `c→w` (lag [1]), `u→v` (lag [1]), `v→T` (lag [1]), `w→T` (lag [1])
- **Observed variables:** `u, c, w, T, y` · **Hidden variables:** `v`

| Method | F / W / C / M / U | F1 strict (95% CI) | F1 lenient (95% CI) | SHD | Runtime (s) |
|---|---:|---:|---:|---:|---:|
| Granger [time series] | 3.0 / 0.1 / 3.0 / 0.0 / 0.0 | 0.661 ± 0.013 | 0.988 ± 0.026 | 3.10 | 0.05 |
| VAR-LiNGAM [time series] | 3.0 / 1.2 / 2.2 / 0.0 / 0.0 | 0.658 ± 0.060 | 0.847 ± 0.050 | 3.45 | 0.04 |
| PCMCI+ [time series] | 2.9 / 0.1 / 1.6 / 0.1 / 0.3 | 0.771 ± 0.045 | 0.966 ± 0.041 | 1.70 | 0.48 |
| Baseline: all | 3.0 / 12.0 / 5.0 / 0.0 / 0.0 | 0.261 ± 0.000 | 0.333 ± 0.000 | 17.00 | 0.00 |
| Baseline: empty | 0.0 / 0.0 / 0.0 / 3.0 / 0.0 | 0.000 ± 0.000 | 0.000 ± 0.000 | 3.00 | 0.00 |

- `[Interpretation]` Hiding mediator `v` creates an observable pathway `u → T`: methods draw the shortcut `u → T`, splitting strict F1 (Granger 0.661, PCMCI+ 0.771) from lenient F1 (Granger 0.988, PCMCI+ 0.966).
- `[Interpretation]` Because `u → T` is a real indirect causal chain through hidden `v`, lenient scoring treats it as non-spurious.

### Step `3b` — Hidden common cause

- **True direct graph (7 arrows):** `T→y` (lag [0]), `c→w` (lag [1]), `h→v` (lag [1]), `h→w` (lag [1]), `u→v` (lag [1]), `v→T` (lag [1]), `w→T` (lag [1])
- **Observed variables:** `u, v, c, w, T, y` · **Hidden variables:** `h`

| Method | F / W / C / M / U | F1 strict (95% CI) | F1 lenient (95% CI) | SHD | Runtime (s) |
|---|---:|---:|---:|---:|---:|
| Granger [time series] | 5.0 / 4.1 / 2.0 / 0.0 / 0.0 | 0.621 ± 0.005 | 0.710 ± 0.007 | 6.10 | 0.05 |
| VAR-LiNGAM [time series] | 5.0 / 5.1 / 0.7 / 0.0 / 0.0 | 0.640 ± 0.031 | 0.665 ± 0.021 | 5.80 | 0.06 |
| PCMCI+ [time series] | 4.9 / 0.1 / 0.3 / 0.1 / 2.1 | 0.961 ± 0.052 | 0.983 ± 0.035 | 0.45 | 0.67 |
| LPCMCI [time series] | 3.1 / 0.5 / 0.3 / 1.9 / 2.4 | 0.705 ± 0.062 | 0.727 ± 0.064 | 2.60 | 2.91 |
| FCI [i.i.d.] | 1.0 / 0.0 / 0.0 / 4.0 / 10.0 | 0.333 ± 0.000 | 0.333 ± 0.000 | 4.00 | 0.01 |
| Baseline: all | 5.0 / 19.0 / 6.0 / 0.0 / 0.0 | 0.286 ± 0.000 | 0.345 ± 0.000 | 25.00 | 0.00 |
| Baseline: empty | 0.0 / 0.0 / 0.0 / 5.0 / 0.0 | 0.000 ± 0.000 | 0.000 ± 0.000 | 5.00 | 0.00 |

- `[Interpretation]` Under mild slow hidden `h` (`g=0.5, a_h=0.95`), Granger draws 4.1 wrong arrows (false `v — w` shortcuts). Because `h` moves very slowly, conditioning on `v[t-1]` and `w[t-1]` absorbs most of `h[t-1]` in PCMCI+ (F1 strict 0.961); compare with Step `3b-strong` (`g=1.0, a_h=0.70`) below where `h` strongly confounds `v` and `w`.
- `[Interpretation]` Latent-aware LPCMCI (2.4 undecided marks) and FCI `[i.i.d.]` (static analogue) explicitly flag confounded pairs.

### Step `3b-strong` — Hidden common cause (strong/fast h)

- **True direct graph (7 arrows):** `T→y` (lag [0]), `c→w` (lag [1]), `h→v` (lag [1]), `h→w` (lag [1]), `u→v` (lag [1]), `v→T` (lag [1]), `w→T` (lag [1])
- **Observed variables:** `u, v, c, w, T, y` · **Hidden variables:** `h`

| Method | F / W / C / M / U | F1 strict (95% CI) | F1 lenient (95% CI) | SHD | Runtime (s) |
|---|---:|---:|---:|---:|---:|
| Granger [time series] | 5.0 / 4.2 / 2.0 / 0.0 / 0.0 | 0.619 ± 0.006 | 0.707 ± 0.008 | 6.15 | 0.05 |
| VAR-LiNGAM [time series] | 5.0 / 5.4 / 0.7 / 0.0 / 0.0 | 0.630 ± 0.035 | 0.654 ± 0.026 | 6.10 | 0.06 |
| PCMCI+ [time series] | 5.0 / 0.2 / 0.1 / 0.0 / 2.0 | 0.975 ± 0.027 | 0.982 ± 0.017 | 0.30 | 0.67 |
| LPCMCI [time series] | 3.0 / 0.3 / 0.1 / 1.9 / 2.2 | 0.717 ± 0.031 | 0.728 ± 0.026 | 2.45 | 5.07 |
| FCI [i.i.d.] | 1.0 / 0.0 / 0.0 / 4.0 / 10.0 | 0.333 ± 0.000 | 0.333 ± 0.000 | 4.00 | 0.01 |
| Baseline: all | 5.0 / 19.0 / 6.0 / 0.0 / 0.0 | 0.286 ± 0.000 | 0.345 ± 0.000 | 25.00 | 0.00 |
| Baseline: empty | 0.0 / 0.0 / 0.0 / 5.0 / 0.0 | 0.000 ± 0.000 | 0.000 ± 0.000 | 5.00 | 0.00 |

- `[Interpretation]` With stronger, faster hidden `h` (`g=1.0, a_h=0.70`), large innovations `e_h[t-1]` enter `v[t]` and `w[t]` simultaneously and cannot be absorbed by past lags: Granger draws 4.2 wrong arrows, and PCMCI+ exhibits 0.2 wrong and 2.0 undecided/conflicted edges between `v` and `w`.
- `[Interpretation]` LPCMCI (`[time series]`, 2.2 undecided PAG marks) and FCI (`[i.i.d.]` static analogue) flag the confounding without falsely committing to a direct `v → w` or `w → v` arrow.

### Step `4` — Close the controller loop

- **True direct graph (6 arrows):** `T→y` (lag [0]), `c→w` (lag [1]), `u→v` (lag [1]), `v→T` (lag [1]), `w→T` (lag [1]), `y→c` (lag [0, 1])
- **Observed variables:** `u, v, c, w, T, y` · **Hidden variables:** none

| Method | F / W / C / M / U | F1 strict (95% CI) | F1 lenient (95% CI) | SHD | Runtime (s) |
|---|---:|---:|---:|---:|---:|
| Granger [time series] | 6.0 / 0.0 / 5.0 / 0.0 / 0.0 | 0.706 ± 0.000 | 1.000 ± 0.000 | 5.00 | 0.06 |
| VAR-LiNGAM [time series] | 6.0 / 1.6 / 4.3 / 0.0 / 0.0 | 0.681 ± 0.038 | 0.891 ± 0.033 | 5.85 | 0.06 |
| PCMCI+ [time series] | 5.0 / 0.0 / 1.4 / 0.9 / 0.2 | 0.813 ± 0.026 | 0.913 ± 0.018 | 2.35 | 0.70 |
| LPCMCI [time series] | 5.5 / 0.0 / 0.8 / 0.6 / 1.1 | 0.894 ± 0.051 | 0.947 ± 0.035 | 1.30 | 3.40 |
| Baseline: all | 6.0 / 9.0 / 15.0 / 0.0 / 0.0 | 0.333 ± 0.000 | 0.571 ± 0.000 | 24.00 | 0.00 |
| Baseline: empty | 0.0 / 0.0 / 0.0 / 6.0 / 0.0 | 0.000 ± 0.000 | 0.000 ± 0.000 | 6.00 | 0.00 |

- `[Interpretation]` Closing the PI loop creates the cycle `T → y → c → w → T`: all loop nodes become mutually reachable, so Granger and VAR-LiNGAM draw indirect chain arrows around the loop (high lenient F1, lower strict F1). Adding small actuator noise `e_c` (`sigma_c = 0.02`) makes the VAR residual covariance full-rank so statsmodels VAR and VAR-LiNGAM run natively.
- `[Interpretation]` Controller hiding: closing the loop cuts Var(T) from 45.261 to 1.109 (84.3% std reduction), transferring disturbance energy into `c` (Var(c) = 0.789).

### Step `4b` — Feedforward cancels (F4)

- **True direct graph (7 arrows):** `T→y` (lag [0]), `c→w` (lag [1]), `u→v` (lag [1]), `v→T` (lag [1]), `v→c` (lag [1]), `w→T` (lag [1]), `y→c` (lag [0, 1])
- **Observed variables:** `u, v, c, w, T, y` · **Hidden variables:** none
- **Note:** F4 cancels the total effect of v on T; multivariate time-series methods can still see the direct lag-1 arrow.

| Method | F / W / C / M / U | F1 strict (95% CI) | F1 lenient (95% CI) | SHD | Runtime (s) |
|---|---:|---:|---:|---:|---:|
| Granger [time series] | 7.0 / 0.1 / 4.0 / 0.0 / 0.0 | 0.772 ± 0.007 | 0.990 ± 0.011 | 4.15 | 0.06 |
| VAR-LiNGAM [time series] | 7.0 / 1.6 / 4.3 / 0.0 / 0.0 | 0.707 ± 0.028 | 0.897 ± 0.024 | 5.95 | 0.06 |
| PCMCI+ [time series] | 6.2 / 0.0 / 1.9 / 0.8 / 0.1 | 0.830 ± 0.040 | 0.942 ± 0.021 | 2.60 | 0.65 |
| Baseline: all | 7.0 / 9.0 / 14.0 / 0.0 / 0.0 | 0.378 ± 0.000 | 0.609 ± 0.000 | 23.00 | 0.00 |
| Baseline: empty | 0.0 / 0.0 / 0.0 / 7.0 / 0.0 | 0.000 ± 0.000 | 0.000 ± 0.000 | 7.00 | 0.00 |

- `[Interpretation]` **Total effect vs direct effect:** Feedforward `c += 0.6*v[t-1]` cancels the *total* steady-state effect of `v` on `T` (peak 8.62% of open-loop, steady-state 0.0003%), collapsing the pairwise lagged correlation `corr(v[t-1], T[t])` from `-0.683` (Step 2) to `+0.029` (Step 4b).
- `[Interpretation]` Because `w` and `c` are observed in Step `4b`, a **multivariate** method that conditions jointly on `w[t-1]` still recovers the **direct** lag-1 arrow `v → T`: Granger detects `v → T` in 100% of seeds with `B1 = -0.603` (true `-0.600`), though its Wald F-statistic drops from `11048` (Step 2) to `491` (Step 4b) due to collinearity between `v` and `w`.
- `[Interpretation]` PCMCI+ detects `v → T` in 30% of seeds (mean lag-1 ParCorr `+0.007`): just as in plain Step 4 (see Section 3b below), its greedy Phase-1 (`PC1`) low-order screening prunes `v[t-1]` before conditioning jointly on `w[t-1]`.

### Step `4b-hidden` — Feedforward cancels (w, c hidden)

- **True direct graph (7 arrows):** `T→y` (lag [0]), `c→w` (lag [1]), `u→v` (lag [1]), `v→T` (lag [1]), `v→c` (lag [1]), `w→T` (lag [1]), `y→c` (lag [0, 1])
- **Observed variables:** `u, v, T, y` · **Hidden variables:** `c`, `w`
- **Note:** F4 cancels the total effect of v on T; multivariate time-series methods can still see the direct lag-1 arrow.

| Method | F / W / C / M / U | F1 strict (95% CI) | F1 lenient (95% CI) | SHD | Runtime (s) |
|---|---:|---:|---:|---:|---:|
| Granger [time series] | 3.0 / 0.1 / 2.0 / 0.0 / 0.0 | 0.746 ± 0.009 | 0.993 ± 0.015 | 2.05 | 0.04 |
| VAR-LiNGAM [time series] | 3.0 / 0.3 / 1.7 / 0.0 / 0.0 | 0.760 ± 0.041 | 0.961 ± 0.039 | 2.00 | 0.03 |
| PCMCI+ [time series] | 3.0 / 0.0 / 0.7 / 0.0 / 0.0 | 0.900 ± 0.031 | 1.000 ± 0.000 | 0.70 | 0.21 |
| Baseline: all | 3.0 / 5.0 / 4.0 / 0.0 / 0.0 | 0.400 ± 0.000 | 0.545 ± 0.000 | 9.00 | 0.00 |
| Baseline: empty | 0.0 / 0.0 / 0.0 / 3.0 / 0.0 | 0.000 ± 0.000 | 0.000 ± 0.000 | 3.00 | 0.00 |

- `[Interpretation]` Hiding the cancelling path `(w, c)` leaves only `u, v, T, y` observed, so no method can condition on `w`.
- `[Interpretation]` Even with `w` and `c` hidden, the direct arrow `v → T` acts at **lag 1** while the cancelling feedforward path `v → c → w → T` arrives at **lag 3+** (2 steps slower through actuator + roller inertia): pairwise lagged correlation stays near zero (`+0.029`), while multi-lag VAR Granger still detects the lag-1 impulse (`B1 = -0.601`, F = `843` vs `11048` in Step 2) and PCMCI+ detects `v → T` in 100% of seeds (lag-1 ParCorr `-0.031`).

### Step `4c` — Alarms and logic (F8)

- **True direct graph (8 arrows):** `T→y` (lag [0]), `a→c` (lag [0]), `c→w` (lag [1]), `u→v` (lag [1]), `v→T` (lag [1]), `w→T` (lag [1]), `y→a` (lag [0]), `y→c` (lag [0, 1])
- **Observed variables:** `u, v, c, w, T, y, a` · **Hidden variables:** none

| Method | F / W / C / M / U | F1 strict (95% CI) | F1 lenient (95% CI) | SHD | Runtime (s) |
|---|---:|---:|---:|---:|---:|
| Granger [time series] | 7.1 / 0.1 / 8.9 / 0.9 / 0.0 | 0.590 ± 0.013 | 0.937 ± 0.012 | 9.90 | 0.07 |
| VAR-LiNGAM [time series] | 7.8 / 1.9 / 9.8 / 0.1 / 0.0 | 0.574 ± 0.027 | 0.888 ± 0.038 | 11.70 | 0.09 |
| PCMCI+ [time series] | 7.2 / 0.1 / 2.3 / 0.8 / 0.5 | 0.820 ± 0.030 | 0.942 ± 0.025 | 3.15 | 1.29 |
| Baseline: all | 8.0 / 11.0 / 23.0 / 0.0 / 0.0 | 0.320 ± 0.000 | 0.593 ± 0.000 | 34.00 | 0.00 |
| Baseline: empty | 0.0 / 0.0 / 0.0 / 8.0 / 0.0 | 0.000 ± 0.000 | 0.000 ± 0.000 | 8.00 | 0.00 |

- `[Interpretation]` The binary PLC alarm `a = 1[y > 1.0]` with step `-0.5` into `c` violates linear-Gaussian assumptions in VAR Granger and ParCorr.
- `[Interpretation]` Threshold nonlinearities degrade Granger (`0.706 → 0.590`) and VAR-LiNGAM (`0.681 → 0.574`) by adding spurious arrows around `(y, a, c)`, while PCMCI+ stays robust (`0.820`).

### Step `4d` — Delay, slow trends, start-up (F1+F2+F10)

- **True direct graph (6 arrows):** `T→y` (lag [0]), `c→w` (lag [1]), `u→v` (lag [1]), `v→T` (lag [4]), `w→T` (lag [4]), `y→c` (lag [0, 1])
- **Observed variables:** `u, v, c, w, T, y` · **Hidden variables:** none

| Method | F / W / C / M / U | F1 strict (95% CI) | F1 lenient (95% CI) | SHD | Runtime (s) |
|---|---:|---:|---:|---:|---:|
| Granger [time series] | 6.0 / 0.0 / 5.0 / 0.0 / 0.0 | 0.706 ± 0.000 | 1.000 ± 0.000 | 5.00 | 0.06 |
| VAR-LiNGAM [time series] | 5.2 / 1.5 / 3.0 / 0.8 / 0.0 | 0.660 ± 0.060 | 0.815 ± 0.056 | 5.40 | 0.06 |
| PCMCI+ [time series] | 3.9 / 0.0 / 0.4 / 2.1 / 0.1 | 0.751 ± 0.027 | 0.780 ± 0.023 | 2.55 | 0.51 |
| Baseline: all | 6.0 / 9.0 / 15.0 / 0.0 / 0.0 | 0.333 ± 0.000 | 0.571 ± 0.000 | 24.00 | 0.00 |
| Baseline: empty | 0.0 / 0.0 / 0.0 / 6.0 / 0.0 | 0.000 ± 0.000 | 0.000 ± 0.000 | 6.00 | 0.00 |

- `[Interpretation]` **Which methods degrade and why:** Transport delay `d = 4` exceeds PCMCI+'s `tau_max = 3` (F1 drops `0.813 → 0.751`, missing `2.1` delayed arrows on average) and VAR-LiNGAM's `lags = 2` (F1 `0.681 → 0.660`).
- `[Interpretation]` **Granger is NOT hurt in Step 4d (`0.706` vs `0.706` in Step 4)** because its BIC lag search reaches `maxlags = 5 ≥ d = 4`, so the lag-4 `v → T` and `w → T` arrows remain inside Granger's VAR model.

### Step `4e-nonlin` — Multiplicative nonlinearity (F9)

- **True direct graph (8 arrows):** `T→y` (lag [0]), `c→w` (lag [1]), `h→T` (lag [1]), `h→v` (lag [1]), `h→w` (lag [1]), `u→v` (lag [1]), `v→T` (lag [1]), `w→T` (lag [1])
- **Observed variables:** `u, v, c, w, T, y, h` · **Hidden variables:** none

| Method | F / W / C / M / U | F1 strict (95% CI) | F1 lenient (95% CI) | SHD | Runtime (s) |
|---|---:|---:|---:|---:|---:|
| Granger [time series] | 7.5 / 0.1 / 2.3 / 0.5 / 0.0 | 0.840 ± 0.016 | 0.964 ± 0.018 | 2.85 | 0.08 |
| PCMCI+ [time series] | 6.3 / 0.1 / 1.8 / 1.7 / 0.2 | 0.780 ± 0.033 | 0.876 ± 0.026 | 3.55 | 0.72 |
| PCMCI+ (ParCorr, matched) [time series] | 5.1 / 0.3 / 0.1 / 2.9 / 1.0 | 0.750 ± 0.046 | 0.755 ± 0.046 | 3.20 | 0.13 |
| PCMCI+ (CMIknn) [time series] | 1.4 / 0.1 / 0.0 / 6.5 / 2.1 | 0.282 ± 0.089 | 0.282 ± 0.089 | 6.65 | 33.11 |
| Baseline: all | 8.0 / 27.0 / 7.0 / 0.0 / 0.0 | 0.320 ± 0.000 | 0.372 ± 0.000 | 34.00 | 0.00 |
| Baseline: empty | 0.0 / 0.0 / 0.0 / 8.0 / 0.0 | 0.000 ± 0.000 | 0.000 ± 0.000 | 8.00 | 0.00 |

- `[Interpretation]` Under F9 (`0.6*(w - v)*(1 + 0.5*h)`), the population linear covariance `Cov((w-v)*h, h) = 0` because `w - v` is zero-mean: full-N ParCorr PCMCI+ detects `h → T` in **0%** of seeds, while Granger flags it in 50% of seeds only through finite-sample non-zero mean of `w − v`.
- `[Interpretation]` **Fair matched-budget comparison (`N = 400, tau_max = 1, α = 0.05`):** Linear `PCMCI+ (ParCorr, matched)` achieves F1 strict = **0.750** (`h → T`: 5%) in `0.13 s`, whereas nonlinear `PCMCI+ (CMIknn)` scores **0.282** (`h → T`: 0%) in `33.1 s` (255× slower), showing that k-NN conditional mutual information lacks power at `N = 400` while exceeding STOP gate B's 5-minute budget at `N = 5000`.

### Step `5` — Intervene

- **True direct graph (6 arrows):** `T→y` (lag [0]), `c→w` (lag [1]), `u→v` (lag [1]), `v→T` (lag [1]), `w→T` (lag [1]), `y→c` (lag [0, 1])
- **Observed variables:** `u, v, c, w, T, y` · **Hidden variables:** none

| Method | F / W / C / M / U | F1 strict (95% CI) | F1 lenient (95% CI) | Ancestral F1 | SHD | Runtime (s) |
|---|---:|---:|---:|---:|---:|---:|
| Event study (actuators only, placebo) [time series] | 1.8 / 0.0 / 6.0 / 4.2 / 0.0 | 0.253 ± 0.027 | 0.446 ± 0.045 | 0.539 ± 0.011 | 9.25 | 0.54 |
| Event study (placebo) [time series] | 5.8 / 0.2 / 14.9 / 0.2 / 0.0 | 0.427 ± 0.014 | 0.963 ± 0.030 | 0.988 ± 0.009 | 15.15 | 1.07 |
| Event study (twin, simulator only) [time series] | 6.0 / 0.0 / 15.0 / 0.0 / 0.0 | 0.444 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 15.00 | 0.06 |
| Granger [time series] | 6.0 / 0.0 / 5.0 / 0.0 / 0.0 | 0.706 ± 0.000 | 1.000 ± 0.000 | 0.688 ± 0.000 | 5.00 | 0.06 |
| VAR-LiNGAM [time series] | 6.0 / 1.6 / 4.3 / 0.0 / 0.0 | 0.681 ± 0.038 | 0.891 ± 0.033 | 0.622 ± 0.051 | 5.85 | 0.06 |
| PCMCI+ [time series] | 5.0 / 0.0 / 1.4 / 0.9 / 0.2 | 0.813 ± 0.026 | 0.913 ± 0.018 | 0.469 ± 0.022 | 2.35 | 0.76 |
| Baseline: all | 6.0 / 9.0 / 15.0 / 0.0 / 0.0 | 0.333 ± 0.000 | 0.571 ± 0.000 | 0.824 ± 0.000 | 24.00 | 0.00 |
| Baseline: empty | 0.0 / 0.0 / 0.0 / 6.0 / 0.0 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 6.00 | 0.00 |

- `[Result]` **Actuators-only tested-row `{u, c}` ancestral F1:** 0.983 ± 0.014 · **`T_ref` significant downstream detections (out of 20 seeds):** `{'T': 17, 'y': 17, 'c': 7, 'w': 7, 'u': 1, 'v': 1}`.
- `[Interpretation]` **Realistic actuators-only event study (`u, c, T_ref`):** On the tested actuator rows `{u, c}` alone, it achieves ancestral F1 = **0.983** (nearly exact reachability for controllable inputs); its full-matrix ancestral F1 (0.539) is lower solely because internal rows `(v, w, T, y)` cannot be stepped on a real machine.
- `[Interpretation]` Stepping all observed variables in the simulator recovers full reachability: Ancestral F1 = 0.988 (placebo) and 1.000 (twin oracle). Strict direct F1 stays ~0.43–0.44 because single-variable interventions cannot separate direct arrows from indirect chains.

### Step `6` — Hidden state (HMM / Kalman bridge)

- **True direct graph (6 arrows):** `T→y` (lag [0]), `c→w` (lag [1]), `u→v` (lag [1]), `v→T` (lag [1]), `w→T` (lag [1]), `y→c` (lag [0, 1])
- **Observed variables:** `u, v, c, w, y` · **Hidden variables:** `T`

| Method | F / W / C / M / U | F1 strict (95% CI) | F1 lenient (95% CI) | SHD | Runtime (s) |
|---|---:|---:|---:|---:|---:|
| Granger [time series] | 3.0 / 0.1 / 4.0 / 0.0 / 0.0 | 0.597 ± 0.006 | 0.993 ± 0.015 | 4.05 | 0.05 |
| PCMCI+ [time series] | 2.8 / 0.0 / 3.2 / 0.2 / 0.6 | 0.619 ± 0.052 | 0.950 ± 0.042 | 3.25 | 0.44 |
| Baseline: all | 3.0 / 7.0 / 10.0 / 0.0 / 0.0 | 0.261 ± 0.000 | 0.462 ± 0.000 | 17.00 | 0.00 |
| Baseline: empty | 0.0 / 0.0 / 0.0 / 3.0 / 0.0 | 0.000 ± 0.000 | 0.000 ± 0.000 | 3.00 | 0.00 |

- `[Interpretation]` Hiding physical tension `T` forces observational methods to route chains directly into the noisy sensor `y`.
- `[Interpretation]` The Kalman filter recovers latent `T` with RMSE 0.0758 vs raw sensor `y` RMSE 0.0998 (24.0% reduction; ±2σ coverage 95.5%).

### Step `8` — Realistic

- **True direct graph (15 arrows):** `T→y` (lag [0]), `T→y2` (lag [1]), `a→c` (lag [0]), `c→w` (lag [1]), `h→v` (lag [1]), `h→w` (lag [1]), `s→c` (lag [0]), `s→u` (lag [0]), `u→v` (lag [1]), `u→w` (lag [1]), `v→T` (lag [4]), `v→c` (lag [1]), `w→T` (lag [4]), `y→a` (lag [0]), `y→c` (lag [0, 1])
- **Observed variables:** `s, u, v, c, w, T, y, y2, a` · **Hidden variables:** `h`
- **Note:** F4 cancels the total effect of v on T; multivariate time-series methods can still see the direct lag-1 arrow.

| Method | F / W / C / M / U | F1 strict (95% CI) | F1 lenient (95% CI) | SHD | Runtime (s) |
|---|---:|---:|---:|---:|---:|
| Granger [time series] | 11.9 / 1.1 / 8.0 / 1.1 / 0.0 | 0.706 ± 0.022 | 0.917 ± 0.012 | 10.10 | 0.13 |
| VAR-LiNGAM [time series] | 10.8 / 1.5 / 11.3 / 2.1 / 0.0 | 0.592 ± 0.011 | 0.856 ± 0.020 | 14.95 | 0.18 |
| PCMCI+ [time series] | 8.0 / 0.3 / 1.2 / 5.0 / 4.4 | 0.712 ± 0.031 | 0.750 ± 0.019 | 6.50 | 2.10 |
| Baseline: all | 13.0 / 26.0 / 33.0 / 0.0 / 0.0 | 0.306 ± 0.000 | 0.500 ± 0.000 | 59.00 | 0.00 |
| Baseline: empty | 0.0 / 0.0 / 0.0 / 13.0 / 0.0 | 0.000 ± 0.000 | 0.000 ± 0.000 | 13.00 | 0.00 |

- `[Interpretation]` **Which methods degrade vs Step 4:** PCMCI+ drops from `0.813 → 0.712` (`5.0` missed, `4.4` undecided) and VAR-LiNGAM drops from `0.681 → 0.592` (`SHD = 14.95`), whereas **Granger's strict F1 is unchanged (`0.706` vs `0.706` in Step 4)** because its BIC lag search reaches `maxlags = 5 ≥ d = 4` (though its SHD doubles from `5.00` to `10.10` and lenient F1 drops from `1.000` to `0.917`).
- `[Interpretation]` Stacking delay `d = 4`, hidden `h`, weak link (`0.05`), proxy sensor `y2`, PLC alarm `a`, and ramp `F10` hits lag-capped and conditional-independence methods hardest.

### Step `6` & `6b` (EXPLORATORY) — Kalman State-Space & 2-State HMM Details

- `[Result]` **Kalman tension recovery (20 seeds):** RMSE = **0.0758 ± 0.0004** vs raw noisy sensor `y` RMSE = **0.0998 ± 0.0005** (**24.0 ± 0.3 %** error reduction), with ±2σ band coverage = **95.5 ± 0.1 %**.
- `[Interpretation]` The state-transition matrix `A` (hidden → next hidden) and measurement matrix `C` (hidden → observation) are weighted adjacency matrices of a linear-Gaussian Dynamic Bayesian Network.
- `EXPLORATORY` `[Result]` **Step 6b 2-state Gaussian HMM on `v` residuals (20 seeds):** mode decoding accuracy = **85.7 ± 3.1 %** (balanced accuracy **79.1 ± 2.6 %**); mean learned 2×2 transition matrix `[[0.9967, 0.0033], [0.0140, 0.9860]]`.
- `[Interpretation]` An HMM's transition matrix links discrete latent *states* (healthy vs worn), not physical *variables*, so it is not a causal graph by itself.

### Step `7` — Root-Cause Analysis (Operating-Point-Independent Fingerprints & Structural-Residual Graph RCA)

#### Fault-to-Root-Variable Mapping & Theoretical Ceiling

| Injected Fault | Exact Physical Root | Earliest Observable Child(ren) | Observable when `h` is hidden? |
|---|---|---|---|
| `roller_wear` (`b_uv` drops) | `v` | `{v}` | Yes |
| `downstream_slip` (`b_cw` drops) | `w` | `{w}` | Yes |
| `sensor_bias` (`y += +bias`) | `y` | `{y}` | Yes |
| `disturbance_burst` (`h` jumps) | `h` (hidden) | `{v, w}` | **No** (max strict exact-root ceiling = **75.0 %**) |

#### Operating-Point-Independent Shift-Fingerprint Classification (20-seed mean ± 95% CI)

Features per signal: `[signed shift, |shift|, pre-sign-aligned shift (gain-drop sign-invariant), RMS jump]`. Both Kalman-augmented and Full-observed include the sensor-vs-tension residual (`y − T_kalman` vs `y − T`) for a fair comparison.

| Feature Set | Overall Top-1 | Overall Top-3 | Small Top-1 | Medium Top-1 | Large Top-1 | False-Alarm Rate | Sensor-Bias Recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| Observed without `T` (`u,v,c,w,y`) | 0.335 ± 0.022 | 0.806 ± 0.013 | 0.282 ± 0.023 | 0.328 ± 0.030 | 0.395 ± 0.034 | 0.110 ± 0.049 | 0.256 ± 0.075 |
| Kalman-augmented (`+ T_kalman, y - T_kalman`) | 0.459 ± 0.022 | 0.848 ± 0.017 | 0.351 ± 0.024 | 0.461 ± 0.034 | 0.566 ± 0.027 | 0.110 ± 0.040 | 0.729 ± 0.038 |
| Full observed fair (`+ true T, y - T`) | 0.526 ± 0.017 | 0.878 ± 0.017 | 0.479 ± 0.019 | 0.518 ± 0.023 | 0.580 ± 0.030 | 0.108 ± 0.041 | 0.990 ± 0.006 |

#### Graph-Based Structural-Residual Root-Cause Ranking (20-seed mean ± 95% CI)

Each node `j` is regressed on its normal parents `PA_G(j)` from no-fault runs; post-fault root candidates are ranked by excess standardized residual RMS (drift-corrected by pre-fault mean). Only the node whose mechanism broke spikes under the true graph.

| Graph Used | Earliest-Child Top-1 (max 1.00) | Earliest-Child Top-3 | Strict Exact-Root Top-1 (max 0.75) | Observable-3 Faults Top-1 | Small / Med / Large Top-1 | False-Alarm Rate |
|---|---:|---:|---:|---:|---:|---:|
| True graph | 0.559 ± 0.012 | 0.804 ± 0.014 | 0.379 ± 0.012 | 0.506 ± 0.015 | 0.43 / 0.57 / 0.68 | 0.096 ± 0.035 |
| Granger | 0.559 ± 0.012 | 0.803 ± 0.014 | 0.379 ± 0.011 | 0.505 ± 0.015 | 0.43 / 0.57 / 0.68 | 0.096 ± 0.035 |
| VAR-LiNGAM | 0.445 ± 0.050 | 0.809 ± 0.013 | 0.260 ± 0.047 | 0.347 ± 0.063 | 0.33 / 0.45 / 0.55 | 0.096 ± 0.036 |
| PCMCI+ | 0.542 ± 0.026 | 0.811 ± 0.018 | 0.363 ± 0.026 | 0.485 ± 0.034 | 0.42 / 0.56 / 0.65 | 0.096 ± 0.035 |

- `[Result]` **Kalman separation of sensor bias (fair comparison):** Sensor-bias recall rises monotonically from **25.6 %** (no `T`) → **72.9 %** (Kalman `T_hat` + `y − T_hat`) → **99.0 %** (true `T` + `y − T`).
- `[Interpretation]` **Why the true graph wins in structural-residual RCA:** With parent-conditioned residuals, the **True graph** achieves earliest-child top-1 = **0.559** (never beaten by imperfect learned graphs; e.g., VAR-LiNGAM drops to **0.445** because reversed/false parent edges leak a fault's residual into innocent nodes).

## 5. What Could Not Be Verified & Verification Checklist

- `[Result]` **Eigenvalue bound `max |λ| ≤ 0.95` on presets `4d` and `8`:** Mathematically unattainable by any PI controller when `F2` sets `a_T = 0.97` and `F1` sets `d = 4` (verified global infimum is `0.9740`). Unified gains `Kp = 0.40, Ki = 0.015` satisfy strict stability (`max |λ| = 0.9849 < 1`), boundedness (`≤ 1.65×` Step 4), and `> 76 %` tension std reduction.
- `[Result]` **`PCMCI+ (CMIknn)` at full `N = 5000, tau_max = 3`:** Exceeds STOP gate B's 5-minute single-run timeout; benchmarked at `N = 400, tau_max = 1, sig_samples = 30` on Step `4e-nonlin` instead.

### App Verification Checklist
- Pytest suite: 21/21 tests passing (simulator exactness, do(X) surgery, twins, STOP gate A stability across all 16 presets, F4 cancellation, truth graphs, scoring, core & full methods, and exact library parity for all 6 teaching tracers on Steps 1, 2, 5 seed 42).
- Streamlit App v2 click-through: initial load verified zero auto-runs and zero ticked methods; clicked through all 16 presets (1, 2, 2b, 3a, 3b, 3b-strong, 4, 4b, 4b-hidden, 4c, 4d, 4e-nonlin, 5, 6, 7, 8) with zero exceptions.
- Data-type guards verified: [time series] methods disabled on static Step 1; [i.i.d.] methods show mismatch warning on time-series steps; [time series]/[i.i.d.] tags displayed in sidebar, Graphs, Scores, Why?, How it works, and report.
- Tab 6 (How it works): verified PC (15 frames, exact library parity), Granger, Event study (placebo & actuators-only), PCMCI+, DirectLiNGAM, and Kalman filter traces with Back/Play/Next/Slider controls and full tests table.
- Tab 7 (Bridge) & Tab 8 (Root cause Step 7): verified VAR matrix comparison, do(X) graph surgery & simulation, 2-slice DBN, Kalman + Step 6b HMM, and live + saved 20-seed Step 7 fingerprints, confusion matrices, and structural-residual graph RCA.
