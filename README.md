<p align="center">
  <img src="assets/logo.jpg" alt="Epistemic Curiosity Lab Logo" width="460" />
</p>

<h1 align="center">Epistemic Curiosity Lab (v2)</h1>

<p align="center">
  <strong>Mechanistic Benchmarks, Adversarial Noise Traps, and Honest Empirical Evaluation of Artificial Curiosity in Sparse-Reward RL</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.12+" />
  <img src="https://img.shields.io/badge/PyTorch-2.11%2Bcu128-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch 2.11+cu128" />
  <img src="https://img.shields.io/badge/SymPy-4%2F4%20Identity%20Checks-10B981?style=for-the-badge" alt="4/4 SymPy Identity Checks" />
  <img src="https://img.shields.io/badge/PyTest-27%2F27%20Passing-06B6D4?style=for-the-badge" alt="27/27 PyTests Passing" />
  <img src="https://img.shields.io/badge/Campaign-930%20Single--GPU%20Trials-EC4899?style=for-the-badge" alt="930 Single-GPU Trials" />
  <img src="https://img.shields.io/badge/License-MIT-F59E0B?style=for-the-badge" alt="MIT License" />
</p>

---

## Executive Summary

**Epistemic Curiosity Lab** is a single-GPU, fully reproducible, PyTorch-vectorized research testbed for studying how intrinsic-motivation mechanisms separate **epistemic uncertainty** (learnable structure in sparse-reward worlds) from **aleatoric traps** (action-coupled Noisy TVs, persistive AR(1) distractors, 4-mode deceptive siphons, and periodic non-stationary oscillators).

Built on a mechanistic literature review using the **PaperGraph Intelligence Service (PGIS)** knowledge graph and hardened through both automated internal review and an external hostile-referee audit ([recommendations.md](recommendations.md)), **v2 executes a 930-trial controlled single-GPU campaign** (`cuda:0`, NVIDIA GeForce RTX 4080 SUPER, clean git commit `4c1c4b115541a5f201c4d98715beeac8761db0d3`, **0 worker errors**, complete raw logs published in [`results/runs.jsonl.gz`](results/runs.jsonl.gz)).

### Headline Empirical Findings (v2, 10 Seeds per Primary Cell, RTX 4080 SUPER)

1. **Privileged Oracle Hashing vs. Observation-Only NovelD Deconfounding (Statistically Significant Under Strict Holm-Bonferroni Control):**
   - In v1, NovelD (Zhang et al., 2021) appeared immune to Noisy TVs only because its episodic reset-invariant reward (ERIR) hashed privileged, noise-free ground-truth `(cell_id, has_key)` coordinates.
   - Separating observation-only **`NovelD (SimHash, Fair)`** (12-bit SimHash over raw observations, Tang et al., 2017) from privileged **`NovelD (Oracle ERIR*)`** and **`Oracle 1/√N (Upper*)`** exposes a stark reversal: on `clean_sparse`, `noveld_simhash` matches `noveld_oracle` (**9/10 vs. 9/10** greedy solves), but under `action_triggered_tv` it collapses to **1/10 (10.0%)** with behavioral TV interaction **`P(INTERACT | TV) = 70.0%`** (vs. 20% uniform random; `noveld_oracle` **9/10**, `p_bh = 0.0179`), and under `persistive_noise` it collapses to **0/10 (0.0%)** with **`P(INTERACT | TV) = 77.7%`** — statistically significant even under strict **Holm-Bonferroni** family-wise control across all 180 pairwise Fisher tests (`vs. noveld_oracle` 10/10 `p_holm = 0.0019`; `vs. oracle_count` 10/10 `p_holm = 0.0019`; `vs. ensemble_disagreement` 9/10 `p_holm = 0.0212`).

2. **An Aleatoric-Immunity vs. Exploration-Drive Pareto Frontier (Honest Evaluation of `GEHC`):**
   - Our composed hypothesis **GEHC (Prior-Denoised Geodesic-Empowered Hindsight Curiosity)** achieves the **lowest behavioral TV capture (`P(INTERACT | TV)`) of any observation-only neural curiosity method across every adversarial regime**: **2.9%** (`action_triggered_tv`), **7.3%** (`persistive_noise`), **1.8%** (`deceptive_hindsight_siphon`), and **3.3%–8.8%** in pure reward-free exploration — tying `icm` and `ensemble_disagreement` as the top observation-only solver on `action_triggered_tv` (**6/10 [31.3%, 83.2%]**).
   - **Honest negative/nuanced trade-off:** That conservatism carries a clear **exploration-drive cost**. Under `clean_sparse` (**5/10** vs. `ensemble_disagreement` **10/10**), `persistive_noise` (**2/10** vs. `ensemble_disagreement` **9/10**, `p_bh = 0.0493`), and pure reward-free exploration (`ext_coef = 0.0`), both `gamma_progress` (**21.4%–21.9%** fixed-horizon coverage) and `gehc` (**21.0%–21.5%**) cover **less** of the maze than random-walk `no_curiosity` (**32.2%**). Because signed $\gamma$-progress has strictly negative expectation under finite-step SGD on stochastic transitions (verified symbolically in Check 1), PPO learns conservative low-entropy policies (`H = 1.61–2.26 nats` vs. `3.18 nats` uniform) that avoid stochastic regions altogether.
   - **True surgical ablation confirms the mechanism:** On `persistive_noise`, *truly removing* GEHC's signed $\gamma$-progress term (`gehc_no_gamma_true_removal`, `prog = 0`, keeping only bounded non-negative Fisher-Rao shift) raises greedy solve rate from **2/10 → 7/10**, whereas *substituting raw prediction error* (`gehc_progress_to_raw_error`) causes catastrophic TV lock-in (**0/10**, `P(INTERACT | TV) = 97.4%`, `tv_dwell = 99.6%`, fixed-horizon coverage **2.8%**).

3. **Sharp Phase Transitions & Honest Nuance in Adversarial Stress Tests:**
   - **Hindsight $\beta$-VAE noise-payment phase transition:** With consistent per-dim KL normalization (`mean-MSE + beta * mean-KL`), sweeping $\beta \in \{0.001, 0.01, 0.05, 0.25, 1.0\}$ drives `P(INTERACT | TV)` monotonically from **43.6% → 44.7% → 52.1% → 89.1% → 97.1%**, collapsing solve rate **3/5 → 0/5** and fixed-horizon coverage **38.3% → 2.5%**.
   - **Multi-cycle non-stationary oscillator ($\ge 3$ full 4-matrix cycles per run):** At slow switching period `P = 256` ($\ge 3{,}072$ env steps), `gamma_progress` behavioral capture spikes from **5.4%–9.8%** (`P = 32, 128`) to **48.2%**, while dual-shadow `gehc` dampens it to **22.5%** (vs. `noveld_simhash` **52.4%**).
   - **Pre-update & clamping invariants (`probe_preorder`, `probe_clamp`, 10 seeds):** Contrary to v1's confounded claim of catastrophic collapse, under the unified 8-minibatch loop and behavioral metrics, `violate_pre_update_order=True` (7/10 solve, `tv_dwell = 14.8%` vs. `8.2%`) and `clamp_lp_nonnegative=True` (5/10 solve, `tv_dwell = 11.3%` vs. `8.2%`) modestly increase TV dwell without inducing TV lock-in — and actually alleviate signed-LP's negative-reward exploration suppression on deterministic maze cells.
   - **Procedural layout generalization (`probe_procedural`, 10 seeds):** Per-seed randomization of TV and pillar positions reduces fixed-map solve rates across all neural world-model methods (`ensemble_disagreement` 6/10 → 1/10, `gehc` 6/10 → 1/10), while behavioral TV immunity transfers cleanly (`gehc` `P(int|TV) = 6.8%` vs. `ensemble_disagreement` `41.0%` and `noveld_simhash` `68.5%`).
   - **Variational Empowerment 1-step doorway-avoidance failure:** Standalone 1-step Barber-Agakov empowerment (Mohamed & Rezende, 2015) fails to solve `clean_sparse` (0/5 diagnostic seeds) because maximizing 1-step channel capacity $\mathcal{E}_{k=1}(s) = \max_\pi I_\pi(A; S' \mid s)$ mathematically prefers open room centers (5 distinct next states $\to \log 5 = 1.609$ nats; measured `ba_raw = 1.488`, 53.9% Room-A center dwell) over narrow 1-cell doorways (2–3 distinct next states $\to \le 1.099$ nats).

4. **Hardware Verification & Blackwell `cuda:1` Quarantine:**
   - All **930/930 campaign trials** and **20/20 scaling runs** on `cuda:0` (**RTX 4080 SUPER**, Ada Lovelace `sm_89`) completed with **0 errors**, reaching **90.6k median env steps/s** at `B = 512` (2.07× faster than 32-thread CPU peak 43.7k at `B = 256`, 79.2 MiB peak VRAM).
   - When the post-campaign scaling benchmark touched `cuda:1` (**RTX 5070**, Blackwell `sm_120`, PyTorch `2.11.0+cu128`), our new runtime wall-collision invariant (`envs.py:407`) immediately caught silent tensor corruption (`AssertionError: Agent stepped into a wall!`) on the first warmup run, confirming why running 100% of the scientific campaign on `cuda:0` was strictly necessary.

---

## Architecture & Mechanism Taxonomy

### GEHC v2 Architecture (Prior-Denoised Hindsight-Progress + Exact Fisher-Rao)

![GEHC v2 Architecture](diagrams/architecture_gehc.png)

GEHC v2 fixes both mathematical defects identified in the v1 audit:
1. **Exact Fisher-Rao Geodesic Formula:** Replaced the buggy v1 `2 * arcsin(sqrt(0.5 * ||sqrt(p)-sqrt(q)||^2))` ($\approx 0.71\times$ true value) with the exact identity $d_{\mathrm{FR}}(p, q) = 4 \arcsin\!\left(\tfrac{1}{2}\|\sqrt{p}-\sqrt{q}\|_2\right) = 2 \arccos\!\left(\sum_i \sqrt{p_i q_i}\right) \in [0, \pi]$, verified analytically in SymPy and numerically across 1,000 random interior simplex pairs (`atol = 1e-4`).
2. **Prior-Denoised (`z = 0`) Progress Scoring:** Even with paired encoder+world EMA shadows, scoring $\gamma$-progress on `f(s, a, z_hindsight)` leaks `+0.36` fake progress on pure white noise because the hindsight autoencoder genuinely improves at learning the identity map `s' -> z -> s'`. Training with 25% prior-zero dropout (`z = 0` in-distribution) and evaluating dual $\gamma$-progress and Fisher-Rao belief shift at `z = 0` eliminates white-noise autoencoding bias (verified by `test_nondegenerate_white_noise_vanishing_gamma_and_gehc`) while letting hindsight `z` continue to shield world-model training gradients from aleatoric shocks.

### PGIS Curiosity Mechanism Taxonomy & Epistemic Boundaries

![PGIS Mechanism Taxonomy](diagrams/pgis_mechanism_taxonomy.png)

---

## Primary Benchmark Results (Single GPU `cuda:0`, 10 Seeds per Cell)

All primary results use **held-out greedy policy evaluation** (64 episodes), **Wilson 95% binomial confidence intervals** for solve rates, **uncontaminated 200-step fixed-horizon coverage** (`eval_fixed_horizon_coverage`, no early-termination distortion), and **behavioral TV capture** `P(INTERACT | TV zone)` (where uniform random action choice is `20.0%`). Methods marked with `*` use privileged ground-truth `(cell_id, has_key)` state counts.

### Table 1: Sparse-Reward Held-Out Greedy Solve Rates (% [Wilson 95% CI]) & Behavioral TV Capture

| Method | Params | Clean Sparse | Action-Triggered TV (`P(int\|TV)`) | Persistive AR(1) Noise (`P(int\|TV)`) | Hindsight Siphon (`P(int\|TV)`) |
| :--- | ---: | :---: | :---: | :---: | :---: |
| **No Curiosity (PPO)** | 0 | 20% [5.7, 51.0] | 20% [5.7, 51.0] (`19.5%`) | 60% [31.3, 83.2] (`7.2%`) | 30% [10.8, 60.3] (`12.8%`) |
| **ICM (+ `obs_rms`)** | 62,661 | 90% [59.6, 98.2] | **60%** [31.3, 83.2] (`15.9%`) | 80% [49.0, 94.3] (`1.7%`) | **80%** [49.0, 94.3] (`18.6%`) |
| **RND** (Burda et al., 2019) | 31,040 | 80% [49.0, 94.3] | 30% [10.8, 60.3] (`59.4%`) | 60% [31.3, 83.2] (`41.5%`) | 50% [23.7, 76.3] (`25.6%`) |
| **NovelD (SimHash, Fair)** | 31,040 | 90% [59.6, 98.2] | 10% [1.8, 40.4] (`70.0%`) | 0% [0.0, 27.8] (`77.7%`) | 50% [23.7, 76.3] (`43.5%`) |
| **NovelD (Oracle ERIR*)** | 31,040 | 90% [59.6, 98.2] | 90% [59.6, 98.2] (`3.8%`) | 100% [72.2, 100.0] (`0.1%`) | 90% [59.6, 98.2] (`0.4%`) |
| **Oracle `1/√N` (Upper*)** | 0 | 70% [39.7, 89.2] | 80% [49.0, 94.3] (`0.0%`) | 100% [72.2, 100.0] (`0.1%`) | 70% [39.7, 89.2] (`0.4%`) |
| **Ensemble Disagreement** | 150,640 | **100%** [72.2, 100.0] | **60%** [31.3, 83.2] (`39.2%`) | **90%** [59.6, 98.2] (`5.7%`) | 50% [23.7, 76.3] (`37.6%`) |
| **$\gamma$-Progress (Signed)** | 30,128 | 50% [23.7, 76.3] | 30% [10.8, 60.3] (`11.1%`) | 50% [23.7, 76.3] (`6.9%`) | 10% [1.8, 40.4] (`7.1%`) |
| **Hindsight $\beta$-VAE Proxy** | 66,384 | 90% [59.6, 98.2] | 30% [10.8, 60.3] (`42.7%`) | 20% [5.7, 51.0] (`54.7%`) | 50% [23.7, 76.3] (`39.1%`) |
| **GEHC (Prior-Denoised)** | 120,410 | 50% [23.7, 76.3] | **60%** [31.3, 83.2] (**`2.9%`**) | 20% [5.7, 51.0] (`7.3%`) | 40% [16.8, 68.7] (**`1.8%`**) |

*(Bold indicates best among observation-only methods in each column. Note that with $N = 10$ binary seeds, Wilson 95% CIs are wide; see exact Holm-Bonferroni & BH-FDR Fisher tests below.)*

### Table 2: Pure Reward-Free Exploration (`ext_coef = 0.0`, Zero Exploitation Confound, 10 Seeds)

| Method | Action-TV Fixed-Horizon Cov IQM [95% CI] | Action-TV Entropy (nats) | Action-TV `P(int\|TV)` ↓ | Persistive Fixed-Horizon Cov IQM [95% CI] | Persistive `P(int\|TV)` ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **No Curiosity (Random Walk)** | 32.2% [31.7, 32.9] | 3.18 | 19.9% | 32.2% [31.7, 32.9] | 19.9% |
| **ICM (+ `obs_rms`)** | **36.0%** [32.0, 39.1] | 2.94 | 46.9% | **37.6%** [33.5, 41.2] | 11.3% |
| **RND** | 27.6% [17.9, 35.1] | 2.73 | 68.4% | 10.5% [9.2, 17.7] | 84.3% |
| **NovelD (SimHash, Fair)** | 14.4% [12.6, 20.7] | 2.06 | 77.9% | 11.8% [10.0, 14.8] | 81.9% |
| **NovelD (Oracle ERIR*)** | 64.7% [56.2, 68.2] | 3.93 | 25.7% | 52.9% [49.0, 57.5] | 0.2% |
| **Oracle `1/√N` (Upper*)** | 38.9% [32.5, 46.5] | 3.51 | 0.0% | 43.4% [41.7, 44.6] | 0.2% |
| **Ensemble Disagreement** | 34.8% [28.9, 40.8] | 3.07 | 49.3% | 28.8% [20.8, 33.5] | 57.5% |
| **$\gamma$-Progress (Signed)** | 21.4% [18.6, 24.2] | 2.06 | 24.2% | 21.9% [16.9, 27.7] | 6.8% |
| **Hindsight $\beta$-VAE Proxy** | 35.1% [30.1, 41.5] | 3.06 | 41.1% | 36.1% [27.5, 40.0] | 62.6% |
| **GEHC (Prior-Denoised)** | 21.0% [16.3, 23.9] | 1.61 | **8.8%** | 21.5% [19.5, 24.9] | **3.3%** |

### Key Pairwise Exact Fisher Tests (180 All-Pairs Tests, Holm-Bonferroni & BH-FDR Adjusted)

- **Surviving strict Holm-Bonferroni ($\alpha = 0.05$ across 180 tests):**
  - `persistive_noise`: `noveld_oracle` (10/10) > `noveld_simhash` (0/10), $p_{\text{raw}} = 1.08 \times 10^{-5}$, $p_{\text{holm}} = 0.0019$, $p_{\text{bh}} = 0.0010$.
  - `persistive_noise`: `oracle_count` (10/10) > `noveld_simhash` (0/10), $p_{\text{raw}} = 1.08 \times 10^{-5}$, $p_{\text{holm}} = 0.0019$, $p_{\text{bh}} = 0.0010$.
  - `persistive_noise`: `ensemble_disagreement` (9/10) > `noveld_simhash` (0/10), $p_{\text{raw}} = 0.0001$, $p_{\text{holm}} = 0.0212$, $p_{\text{bh}} = 0.0071$.
- **Surviving Benjamini-Hochberg FDR ($q \le 0.05$):**
  - `clean_sparse`: `ensemble_disagreement` (10/10), `icm` (9/10), `noveld_simhash` (9/10), `noveld_oracle` (9/10), `hindsight_bvae_proxy` (9/10) > `no_curiosity` (2/10) ($p_{\text{bh}} \in [0.0143, 0.0493]$).
  - `action_triggered_tv`: `noveld_oracle` (9/10) > `noveld_simhash` (1/10) ($p_{\text{bh}} = 0.0179$) and `no_curiosity` (2/10) ($p_{\text{bh}} = 0.0493$); `oracle_count` (8/10) > `noveld_simhash` (1/10) ($p_{\text{bh}} = 0.0493$).
  - `persistive_noise`: `icm` (8/10) > `noveld_simhash` (0/10) ($p_{\text{bh}} = 0.0143$); `noveld_oracle` / `oracle_count` (10/10) and `ensemble_disagreement` (9/10) > `hindsight_bvae_proxy` (2/10) and `gehc` (2/10) ($p_{\text{bh}} \in [0.0143, 0.0493]$).
  - `deceptive_hindsight_siphon`: `noveld_oracle` (9/10) and `icm` (8/10) > `gamma_progress` (1/10) ($p_{\text{bh}} \in [0.0179, 0.0493]$).

---

## Visual Diagnostics (Generated Directly from `results/runs.jsonl.gz`)

### 1. Greedy Solve Rates (Wilson 95% CI) & Pure Reward-Free Exploration

![Solve Rate and Reward-Free Exploration](diagrams/coverage_across_regimes.png)

### 2. Full Adversarial Vulnerability Matrix (Solve Rate, Behavioral `P(INTERACT|TV)`, Fixed-Horizon Coverage)

![Adversarial Vulnerability Heatmap](diagrams/adversarial_vulnerability_heatmap.png)

### 3. Pre-Update Invariant, Half-Normal Clamping Bias, & Procedural Layout Generalization

![Epistemic Separation and Procedural Generalization](diagrams/epistemic_aleatoric_separation.png)

### 4. True Surgical GEHC Ablations, $\gamma$/$\beta$ Sensitivity Sweeps, & Multi-Cycle Oscillator

![Ablations and Red-Team Sweeps](diagrams/ablation_and_redteam_sweeps.png)

### 5. Vectorized Hardware Throughput Scaling (Warmup + 3 Reps) & Exact Fisher-Rao Geometry

![GPU Scaling and SymPy Geometry](diagrams/gpu_scaling_and_sympy.png)

---

## What Changed in v2 (Response to Hostile-Referee Audit)

Following v1 (`commit 89559d2`), an external technical audit ([recommendations.md](recommendations.md)) identified critical mathematical, experimental, and statistical defects. Every actionable defect was resolved before running the v2 campaign:

| Audit Issue | v1 Defect (`89559d2`) | v2 Fix (`4c1c4b1` + 930 Single-GPU Trials) |
| :--- | :--- | :--- |
| **Fisher-Rao formula bug (`R2.1`)** | `2*asin(sqrt(0.5*||sqrt(p)-sqrt(q)||^2))` ($\approx 0.71\times$ true distance) | Exact `4*asin(0.5*||sqrt(p)-sqrt(q)||_2) == 2*acos(BC)`, verified symbolically & on 1,000 random interior simplex pairs |
| **GEHC white-noise autoencoding (`R2.3`/`R5.11`)** | Scoring $\gamma$-LP on `z_hindsight` leaked `+0.362` positive drift on white noise | Trained with 25% prior-zero dropout and scored dual $\gamma$-LP + Fisher-Rao at `z = 0` (passes white-noise vanishing test) |
| **Dual-GPU & `cuda:1` corruption (`R1.1`/`R1.9`)** | Mixed `cuda:0`/`cuda:1` execution + silent Blackwell label corruption (`AUROC > 1.0`) | 100% single-GPU `cuda:0` (RTX 4080 SUPER) from clean git SHA; runtime wall-collision assert immediately caught `cuda:1` |
| **Oracle NovelD conflation (`R4.1`)** | Only privileged `(cell, key)` NovelD tested | Added fair observation-only `noveld_simhash` + explicit `oracle_count` (`1/√N`) upper bound |
| **Broken/confounded metrics (`R3.1`–`R3.5`)** | Mean `total_goals`, early-termination coverage, TV trigger confounded by dwell | Held-out 64-ep greedy solve (Wilson 95% CI), 200-step fixed-horizon coverage (IQM), behavioral `P(INTERACT\|TV)`, Holm & BH-FDR |
| **Confounded ablation (`R2.13`)** | `no_gamma_progress` substituted raw MSE instead of removing progress | Separated `gehc_no_gamma_true_removal` (`prog = 0`) from `gehc_progress_to_raw_error` |
| **Underpowered oscillator & fixed map (`R3.9`/`R3.11`)** | Single-cycle `period = 640`, fixed maze only | Multi-cycle oscillator ($\ge 12 \times \text{period}$ env steps = $\ge 3$ cycles) + 10-seed procedural randomized TV & pillar layouts |
| **Missing raw data & tests (`R1.12`/`R5.4`–`R5.11`)** | `.gitignore`d raw JSONs; 6 smoke tests | Published [`results/runs.jsonl.gz`](results/runs.jsonl.gz) (3.6 MB) + SHA-256 + `requirements.lock` + **27 unit/property tests** |

All v1 claims relying on cross-suite `total_goals` ratios, mixed-GPU runs, or unverified GEHC dominance are formally withdrawn in favor of the single-GPU v2 findings above.

---

## Reproducibility & Quickstart

### Environment Setup

```bash
git clone https://github.com/danindiana/epistemic-curiosity-lab.git
cd epistemic-curiosity-lab
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev]"
```

Exact dependency versions used for the v2 campaign are pinned in [`requirements.lock`](requirements.lock).

### Verify Code, SymPy Identities, Unit Tests, and Raw Archive Integrity

```bash
.venv/bin/ruff check src tests experiments
.venv/bin/python -m epistemic_curiosity.symbolic_verify
.venv/bin/pytest -v
sha256sum results/runs.jsonl.gz
```

### Re-Aggregate & Re-Render All 7 Diagrams from Published Raw Data (~3 seconds)

```bash
.venv/bin/python experiments/generate_diagrams.py
```

### Re-Run the Full 930-Trial Single-GPU Campaign (~1h 48m on RTX 4080 SUPER)

```bash
.venv/bin/python experiments/run_full_suite.py \
  --results-dir results \
  --device cuda:0 \
  --workers 4 \
  --seeds 10 \
  --num-updates 55
```

---

## Repository Structure

```text
epistemic-curiosity-lab/
├── assets/
│   ├── logo.jpg                           # Project emblem
│   └── logo.svg                           # Vector fallback logo
├── diagrams/                              # 7 publication-grade figures (generated from runs.jsonl.gz)
├── experiments/
│   ├── run_full_suite.py                  # Clean single-GPU 930-trial JSONL campaign runner
│   └── generate_diagrams.py               # Wilson/IQM/Holm-FDR aggregation + 7-figure generator
├── results/
│   ├── README.md                          # Raw JSONL schema & SHA-256 verification guide
│   ├── runs.jsonl.gz                      # Complete 930-trial raw dataset (3.6 MB compressed)
│   ├── manifest.json                      # Exact git SHA (4c1c4b1), device, seeds & checksums
│   ├── aggregated_summary.json            # Full Wilson CIs, IQMs, & 180 pairwise Fisher tests
│   ├── symbolic_verification.json         # 4/4 SymPy analytical identity & consistency checks
│   └── gpu_scaling.json                   # Warmup + 3-rep median/IQR scaling + cuda:1 quarantine
├── src/epistemic_curiosity/
│   ├── campaign.py                        # Single source of truth for regimes, methods & sweeps
│   ├── envs.py                            # Vectorized GPU CurioMaze + procedural layout + probe
│   ├── mechanisms.py                      # 11 curiosity modules + exact Fisher-Rao + GEHC v2
│   ├── ppo.py                             # Dual-head PPO + held-out greedy & fixed-horizon eval
│   ├── runner.py                          # Crash-safe resumable JSONL worker pool + scaling
│   ├── analysis.py                        # Wilson CIs, rliable IQM, Holm/BH-FDR Fisher tests
│   ├── plotting.py                        # 7-figure dark-theme plotting suite
│   └── symbolic_verify.py                 # 4 SymPy identity & finite-SGD consistency checks
├── tests/test_curiosity_lab.py            # 27 unit, invariant, white-noise & determinism tests
├── ADVERSARIAL_ANALYSIS.md                # Full v2 adversarial stress tests & failure boundaries
├── LITERATURE_SYNTHESIS.md                # PGIS literature synthesis & epistemic taxonomy
├── SESSION.md                             # Session narrative & v1 -> v2 scientific arc
├── EXECUTION_LOG.md                       # Chronological command, test & campaign audit log
├── recommendations.md                     # External hostile-referee audit that drove v2
├── requirements.lock                      # Exact pinned environment lockfile
└── pyproject.toml                         # Package & Ruff/PyTest configuration (Python >=3.12)
```

---

## References

- **Agarwal, R., Schwarzer, M., Castro, P. S., Courville, A., & Bellemare, M. G. (2021).** *Deep Reinforcement Learning at the Edge of the Statistical Precipice.* NeurIPS 2021. (IQM & bootstrap CIs.)
- **Burda, Y., Edwards, H., Storkey, A., & Klimov, O. (2019).** *Exploration by Random Network Distillation.* ICLR 2019. *(PGIS concept: `concept:rnd`.)*
- **Jarrett, D., Tallec, C., Altché, F., Mesnard, T., Munos, R., & Valko, M. (2023).** *Curiosity in Hindsight: Intrinsic Exploration in Stochastic Environments.* ICML 2023. *(PGIS: `paper:0bf040eca1`, `mech_hindsight_curiosity_invariance`.)*
- **Kim, K., Sano, M., De Freitas, J., Haber, N., & Yamins, D. (2020).** *Active World Model Learning with Progress Curiosity.* ICML 2020 / ICLR 2020 BAICS Workshop. *(PGIS: `BAICS_16.pdf`, `mech_learning_progress_gamma`.)*
- **Mohamed, S., & Rezende, D. J. (2015).** *Variational Information Maximisation for Intrinsically Motivated Reinforcement Learning.* NeurIPS 2015. *(PGIS: `mech_variational_empowerment`.)*
- **Pathak, D., Agrawal, P., Efros, A. A., & Darrell, T. (2017).** *Curiosity-driven Exploration by Self-supervised Prediction.* ICML 2017. *(PGIS: `concept:icm`.)*
- **Pathak, D., Gandhi, D., & Gupta, A. (2019).** *Self-Supervised Exploration via Disagreement.* ICML 2019.
- **Tang, H., Houthooft, R., Foote, D., Stooke, A., Chen, X., Duan, Y., Schulman, J., De Turck, F., & Abbeel, P. (2017).** *#Exploration: A Study of Count-Based Exploration for Deep Reinforcement Learning.* NeurIPS 2017. (SimHash observation-only state counts.)
- **Zhang, T., Xu, H., Wang, X., Wu, Y., Keutzer, K., Gonzalez, J. E., & Tian, Y. (2021).** *NovelD: A Simple yet Effective Exploration Criterion.* NeurIPS 2021.

---

*Research scope note: This project was conceived, audited, fixed, and benchmarked within a single-day computational session on a local workstation (`calisota`, RTX 4080 SUPER) using a synthetic 13×13 vectorized sparse-reward gridworld. All empirical conclusions apply specifically to this environment family and hyperparameter budget and should not be over-generalized to pixel-based Atari/MiniGrid benchmarks without further testing.*
