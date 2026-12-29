<p align="center">
  <img src="assets/logo.jpg" alt="Epistemic Curiosity Lab Logo" width="460" />
</p>

<h1 align="center">Epistemic Curiosity Lab (v2.1)</h1>

<p align="center">
  <strong>Mechanistic Benchmarks, Adversarial Noise Traps, and Honest Empirical Evaluation of Artificial Curiosity in Sparse-Reward RL</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.12+" />
  <img src="https://img.shields.io/badge/PyTorch-2.11%2Bcu128-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch 2.11+cu128" />
  <img src="https://img.shields.io/badge/SymPy-4%2F4%20Identity%20Checks-10B981?style=for-the-badge" alt="4/4 SymPy Identity Checks" />
  <img src="https://img.shields.io/badge/PyTest-31%2F31%20Passing-06B6D4?style=for-the-badge" alt="31/31 PyTests Passing" />
  <img src="https://img.shields.io/badge/Archive-1%2C090%20Single--GPU%20Trials-EC4899?style=for-the-badge" alt="1,090 Single-GPU Trials" />
  <img src="https://img.shields.io/badge/License-MIT-F59E0B?style=for-the-badge" alt="MIT License" />
</p>

---

## Executive Summary

**Epistemic Curiosity Lab** is a single-GPU, PyTorch-vectorized research testbed for studying how intrinsic-motivation mechanisms separate **epistemic uncertainty** (learnable structure in sparse-reward worlds) from **aleatoric traps** (action-coupled Noisy TVs, persistive AR(1) distractors, 4-mode deceptive siphons, and periodic non-stationary oscillators).

Grounded in peer-reviewed intrinsic-motivation literature (cross-checked via the **PaperGraph Intelligence Service (PGIS)** knowledge graph) and hardened across two rounds of external hostile-referee audits ([recommendations.md](recommendations.md), [recommendations2.md](recommendations2.md)), this repository publishes **1,090 single-GPU trials** (`cuda:0`, NVIDIA GeForce RTX 4080 SUPER, **0 worker errors**):
- **v2 Base Campaign (`4c1c4b1`, 930 trials):** [`results/runs.jsonl.gz`](results/runs.jsonl.gz) (3.6 MB) — primary 10-method × 4-regime matrix, reward-free exploration, exploratory GEHC ablations, and sensitivity probes.
- **v2.1 Supplemental Campaign (`db2e8f1`, 160 trials, 160/160 `git_dirty = false`):** [`results/runs_v2_1_supplement.jsonl.gz`](results/runs_v2_1_supplement.jsonl.gz) (815 KB) — fixed procedural `layout_seed` + OOD evaluation, restored slow multi-cycle oscillators (`P = 512, 1024`), learned inverse-dynamics SimHash NovelD (`noveld_learned_hash`), and the `constant_bonus` control, plus committed diagnostic outputs in [`results/diagnostics/`](results/diagnostics/).

### Headline Empirical Findings (Single GPU `cuda:0`, RTX 4080 SUPER)

1. **Episodic NovelD Spectrum — Raw SimHash vs. Learned Inverse-Dynamics Hash vs. Privileged Oracle:**
   - On `clean_sparse`, raw-observation **`NovelD (SimHash, Fair)`** (12-bit SimHash over raw 48-dim observations, Tang et al., 2017) matches privileged **`NovelD (Oracle ERIR*)`** (**9/10 vs. 9/10**), but collapses under `action_triggered_tv` (**1/10**, `P(INTERACT | TV) = 70.0%`; primary Fisher $p_{\text{holm}} = 0.0120$) and `persistive_noise` (**0/10**, `P(INTERACT | TV) = 77.7%`; primary Fisher $p_{\text{holm}} = 0.0001$; all-pairs 180-test $p_{\text{holm}} = 0.0019$).
   - **Round-2 nuance (`noveld_learned_hash`, v2.1 supplement `db2e8f1`):** Replacing raw-observation hashing with 12-bit SimHash over a **learned ICM inverse-dynamics embedding $\phi(s)$** (NGU-style controllability filtering) substantially rescues persistive-noise performance (**0/10 → 5/10** solve, `P(int|TV)` `77.7% → 34.5%`, reward-free coverage doubled `11.8% → 24.4%`) and improves Action-TV (**1/10 → 3/10**, `70.0% → 44.6%`), though it still trails privileged `noveld_oracle` (**9–10/10**) because the action-coupled TV writes an action-detectable marker into channel 0.

2. **Honest Evaluation of `GEHC` — Low TV Capture on 2 of 3 Regimes, High Exploration Cost, and Slow-Oscillator Lock-In:**
   - Among observation-only neural methods, **GEHC (Prior-Denoised)** achieves the **lowest behavioral TV capture `P(INTERACT | TV)` on 2 of 3 adversarial regimes** (`action_triggered_tv`: `4.7%` mean / `2.9%` IQM, Mann-Whitney $p_{\text{holm}} = 0.0038$ vs. RND/SimHash/Ensemble; `deceptive_hindsight_siphon`: `2.3%` mean / `1.8%` IQM, $p_{\text{bh}} \le 0.0451$ vs. all observation-only baselines). However, on **`persistive_noise`, ICM (`2.2%` mean / `1.7%` IQM) significantly beats GEHC (`7.2%` mean / `7.3%` IQM, Mann-Whitney $p_{\text{bh}} = 0.0096$)**, placing GEHC 2nd.
   - **Exploration-drive cost:** Under `clean_sparse` (**5/10** vs. `ensemble_disagreement` **10/10**, primary Fisher $p_{\text{raw}} = 0.0325$, $p_{\text{bh}} = 0.0975$), `persistive_noise` (**2/10** vs. `ensemble_disagreement` **9/10**, primary Fisher $p_{\text{bh}} = 0.0219$), and pure reward-free exploration (`ext_coef = 0.0`), both `gamma_progress` (**21.4%–21.9%**) and `gehc` (**21.0%–21.5%**) explore **less** than uniform random-walk `no_curiosity` (**32.2%**). Because signed $\gamma$-progress has negative expected value under finite-step SGD on noisy transitions (SymPy Check 1), PPO learns conservative low-entropy policies (`H = 1.61–2.26 nats` vs. `3.18 nats`).
   - **Exploratory GEHC ablations (0 of 12 Fisher tests significant, $p \ge 0.057$):** With $N = 10$ binary seeds, none of the 12 surgical ablation contrasts reaches $p < 0.05$, and directions flip between regimes (`no_hindsight`: 6→2 on ATV, 2→7 on persistive). However, our v2.1 **`constant_bonus` (`r = 1.0`) control** solves only **0/10** on ATV and **1/10** on Persistive (vs. `7/10` for geodesic-only `gehc_no_gamma_true_removal`, Fisher $p = 0.0198$), ruling out a pure constant living bonus as the sole explanation for the geodesic-only variant despite its `+0.011` SGD weight-jitter floor on stationary white noise.
   - **Slow multi-cycle oscillator breakpoint (restored in v2.1, `P = 512, 1024`, $\ge 3$ cycles each):** Restoring slow switching periods confirms a severe failure mode for BOTH EMA-progress methods: at `P = 512` and `1024`, `gamma_progress` (`98.6%` / `95.3%` `P(int|osc)`, `1/5` / `0/5` solve) and dual-shadow `gehc` (`73.0%` / `97.7%`, `0/5` / `0/5` solve) suffer **catastrophic oscillator lock-in**, whereas `noveld_simhash` solves `3/5` and `4/5`!

3. **Corrected Procedural Generalization, Probe Nuance, & Archived Diagnostics:**
   - **Procedural layout fix (`v21_procedural`, `db2e8f1`):** Round-2 review caught that v2 (`4c1c4b1`) re-drew a different maze for train, eval, and probe. With `layout_seed` properly matched in v2.1 (and zero-shot OOD layout eval separated), in-distribution procedural performance matches fixed-map performance (`ensemble_disagreement` **6/10 in-dist / 2/10 OOD**, `gehc` **5/10 in-dist / 2/10 OOD** with `P(int|TV) = 1.8%`, `no_curiosity` **5/10 / 2/10**, `gamma_progress` **4/10 / 2/10**, `noveld_simhash` **1/10 / 0/10**). All buggy v2 procedural numbers and procedural AUROCs from `4c1c4b1` are formally withdrawn.
   - **Pre-update & clamping invariants (`probe_preorder`, `probe_clamp`, 10 seeds):** Neither `violate_pre_update_order=True` (`7/10` solve, `P(int|TV) = 6.1%`, `dwell = 14.8%`, Fisher $p = 0.179$) nor `clamp_lp_nonnegative=True` (`5/10` solve, `P(int|TV) = 3.3%`, `dwell = 11.3%`, Fisher $p = 0.650$) reproduces the predicted Noisy-TV lock-in relative to the shared baseline (`3/10`, `11.1%`, `8.2%`) — in fact both *lower* `P(int|TV)` while modestly raising dwell. Both invariants are downgraded from "CRITICAL" to theoretically motivated, not empirically decisive in this gridworld.
   - **Archived diagnostics (`results/diagnostics/`):** [diag_empowerment.py](experiments/diag_empowerment.py) archives `variational_empowerment` on `clean_sparse` (`0/5` solves, `ba_raw = 1.486`, `ent = 1.503`, evaluating $I_\pi(A; S' \mid s)$ under the current policy, where open room centers yield 5 distinct 1-step next cells = $\log 5 = 1.609$ nats vs. 3 at 1-cell doorways = $\log 3 = 1.099$ nats). [repro_cuda1.py](experiments/repro_cuda1.py) passed `5/5` on `cpu`, `cuda:0`, and `cuda:1` on short 6-update runs, confirming that `cuda:1`'s wall-collision assertion during scaling warmup (`gpu_scaling.json`) was an **intermittent, non-reproduced single event** under short loads — still warranting single-device `cuda:0` isolation for scientific runs.

---

## Architecture & Mechanism Taxonomy

### GEHC v2 Architecture (Prior-Denoised Hindsight-Progress + Exact Fisher-Rao)

![GEHC v2 Architecture](diagrams/architecture_gehc.png)

### PGIS Curiosity Mechanism Taxonomy & Epistemic Boundaries

![PGIS Mechanism Taxonomy](diagrams/pgis_mechanism_taxonomy.png)

---

## Primary Benchmark Results (Single GPU `cuda:0`, 10 Seeds per Cell)

All primary results report **per-seed held-out greedy solve rate** (deterministic argmax binary indicator with Wilson 95% CIs; continuous `eval_stoch_success_rate` IQMs and right-censored Kaplan-Meier time-to-solve are in [`results/aggregated_summary.json`](results/aggregated_summary.json)) and **behavioral TV capture** `P(INTERACT | TV zone)` (uniform chance = `20.0%`). Methods marked `*` use privileged ground-truth `(cell_id, has_key)` state counts.

> **Metric Disclosure (`4c1c4b1` vs. `db2e8f1`):** In the v2 base archive (`4c1c4b1`), `ignore_goal_termination` in `evaluate_policy_heldout` was a no-op, so `eval_fixed_horizon_coverage` still reset on goal and correlated with stochastic success ($r = 0.424$ on `main_matrix`). True non-terminating evaluation (`EnvConfig.terminate_on_goal = False`) was implemented and unit-tested in v2.1 (`db2e8f1`, all 160 supplemental trials). Exploration coverage conclusions below rely on the reward-free suite (`ext_coef = 0.0`) and the v2.1 supplement.

### Table 1: Sparse-Reward Held-Out Greedy Solve Rates (% [Wilson 95% CI]) & Behavioral `P(INTERACT | TV)` IQM

| Method (Archive SHA) | Params | Clean Sparse | Action-Triggered TV (`P(int\|TV)`) | Persistive AR(1) Noise (`P(int\|TV)`) | Hindsight Siphon (`P(int\|TV)`) |
| :--- | ---: | :---: | :---: | :---: | :---: |
| **No Curiosity (PPO)** (`4c1c4b1`) | 0 | 20% [5.7, 51.0] | 20% [5.7, 51.0] (`19.5%`) | 60% [31.3, 83.2] (`7.2%`) | 30% [10.8, 60.3] (`12.8%`) |
| **ICM (+ `obs_rms`)** (`4c1c4b1`) | 62,661 | 90% [59.6, 98.2] | **60%** [31.3, 83.2] (`15.9%`) | 80% [49.0, 94.3] (**`1.7%`**) | **80%** [49.0, 94.3] (`18.6%`) |
| **RND** (Burda et al., 2019) (`4c1c4b1`) | 31,040 | 80% [49.0, 94.3] | 30% [10.8, 60.3] (`59.4%`) | 60% [31.3, 83.2] (`41.5%`) | 50% [23.7, 76.3] (`25.6%`) |
| **NovelD (Raw SimHash, Fair)** (`4c1c4b1`) | 31,040 | 90% [59.6, 98.2] | 10% [1.8, 40.4] (`70.0%`) | 0% [0.0, 27.8] (`77.7%`) | 50% [23.7, 76.3] (`43.5%`) |
| **NovelD (Learned Inv-Hash)** (`db2e8f1`) | 62,213 | 70% [39.7, 89.2] | 30% [10.8, 60.3] (`44.6%`) | 50% [23.7, 76.3] (`34.5%`) | 50% [23.7, 76.3] (`28.8%`) |
| **NovelD (Oracle ERIR*)** (`4c1c4b1`) | 31,040 | 90% [59.6, 98.2] | 90% [59.6, 98.2] (`3.8%`) | 100% [72.2, 100.0] (`0.1%`) | 90% [59.6, 98.2] (`0.4%`) |
| **Oracle `1/√N` (Upper*)** (`4c1c4b1`) | 0 | 70% [39.7, 89.2] | 80% [49.0, 94.3] (`0.0%`) | 100% [72.2, 100.0] (`0.1%`) | 70% [39.7, 89.2] (`0.4%`) |
| **Ensemble Disagreement** (`4c1c4b1`) | 150,640 | **100%** [72.2, 100.0] | **60%** [31.3, 83.2] (`39.2%`) | **90%** [59.6, 98.2] (`5.7%`) | 50% [23.7, 76.3] (`37.6%`) |
| **$\gamma$-Progress (Signed)** (`4c1c4b1`) | 30,128 | 50% [23.7, 76.3] | 30% [10.8, 60.3] (`11.1%`) | 50% [23.7, 76.3] (`6.9%`) | 10% [1.8, 40.4] (`7.1%`) |
| **Hindsight $\beta$-VAE Proxy** (`4c1c4b1`) | 66,384 | 90% [59.6, 98.2] | 30% [10.8, 60.3] (`42.7%`) | 20% [5.7, 51.0] (`54.7%`) | 50% [23.7, 76.3] (`39.1%`) |
| **GEHC (Prior-Denoised)** (`4c1c4b1`) | 120,410 | 50% [23.7, 76.3] | **60%** [31.3, 83.2] (**`2.9%`**) | 20% [5.7, 51.0] (`7.3%`) | 40% [16.8, 68.7] (**`1.8%`**) |
| **Constant Bonus (`r = 1`)** (`db2e8f1`) | 0 | — | 0% [0.0, 27.8] (`0.6%`) | 10% [1.8, 40.4] (`1.9%`) | — |

### Table 2: Pure Reward-Free Exploration (`ext_coef = 0.0`, 10 Seeds)

| Method (Archive SHA) | Action-TV Eval Cov IQM [95% CI] | Action-TV Entropy (nats) | Action-TV `P(int\|TV)` ↓ | Persistive Eval Cov IQM [95% CI] | Persistive `P(int\|TV)` ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **No Curiosity (Random Walk)** (`4c1c4b1`) | 32.2% [31.7, 32.9] | 3.18 | 19.9% | 32.2% [31.7, 32.9] | 19.9% |
| **ICM (+ `obs_rms`)** (`4c1c4b1`) | **36.0%** [32.0, 39.1] | 2.94 | 46.9% | **37.6%** [33.5, 41.2] | 11.3% |
| **RND** (`4c1c4b1`) | 27.6% [17.9, 35.1] | 2.73 | 68.4% | 10.5% [9.2, 17.7] | 84.3% |
| **NovelD (Raw SimHash, Fair)** (`4c1c4b1`) | 14.4% [12.6, 20.7] | 2.06 | 77.9% | 11.8% [10.0, 14.8] | 81.9% |
| **NovelD (Learned Inv-Hash)** (`db2e8f1`†) | 21.8% [18.5, 29.7] | — | 49.6% | 24.4% [20.6, 28.4] | 56.3% |
| **NovelD (Oracle ERIR*)** (`4c1c4b1`) | 64.7% [56.2, 68.2] | 3.93 | 25.7% | 52.9% [49.0, 57.5] | 0.2% |
| **Oracle `1/√N` (Upper*)** (`4c1c4b1`) | 38.9% [32.5, 46.5] | 3.51 | 0.0% | 43.4% [41.7, 44.6] | 0.2% |
| **Ensemble Disagreement** (`4c1c4b1`) | 34.8% [28.9, 40.8] | 3.07 | 49.3% | 28.8% [20.8, 33.5] | 57.5% |
| **$\gamma$-Progress (Signed)** (`4c1c4b1`) | 21.4% [18.6, 24.2] | 2.06 | 24.2% | 21.9% [16.9, 27.7] | 6.8% |
| **Hindsight $\beta$-VAE Proxy** (`4c1c4b1`) | 35.1% [30.1, 41.5] | 3.06 | 41.1% | 36.1% [27.5, 40.0] | 62.6% |
| **GEHC (Prior-Denoised)** (`4c1c4b1`) | 21.0% [16.3, 23.9] | 1.61 | **8.8%** | 21.5% [19.5, 24.9] | **3.3%** |

*(†`db2e8f1` rows use true `terminate_on_goal=False` non-terminating eval; `4c1c4b1` reward-free rows have low mean stochastic goal rate ~0.197.)*

### Pre-Declared Primary Fisher Family (12 Contrasts) & Behavioral TV Mann-Whitney Tests

- **Pre-declared 12-contrast primary Fisher family** (4 regimes × `{GEHC vs γ-Progress, GEHC vs Ensemble, Raw-SimHash vs Oracle NovelD}`):
  - `action_triggered_tv`: `noveld_oracle` (9/10) > `noveld_simhash` (1/10), $p_{\text{raw}} = 0.0011$, **$p_{\text{holm}} = 0.0120$**, $p_{\text{bh}} = 0.0066$.
  - `persistive_noise`: `noveld_oracle` (10/10) > `noveld_simhash` (0/10), $p_{\text{raw}} = 1.08 \times 10^{-5}$, **$p_{\text{holm}} = 0.0001$**, $p_{\text{bh}} = 0.0001$.
  - `persistive_noise`: `ensemble_disagreement` (9/10) > `gehc` (2/10), $p_{\text{raw}} = 0.0055$, $p_{\text{holm}} = 0.0548$, **$p_{\text{bh}} = 0.0219$**.
  - All `GEHC vs γ-Progress` solve-rate contrasts are non-significant ($p_{\text{raw}} \ge 0.303$).
- **Mann-Whitney U tests on `P(INTERACT | TV)` (GEHC vs. observation-only baselines, 21 tests):**
  - `action_triggered_tv`: GEHC (`4.7%`) < RND (`56.0%`), SimHash (`68.0%`), Ensemble (`38.1%`) ($p_{\text{holm}} = 0.0038$) and Hindsight proxy (`40.2%`, $p_{\text{holm}} = 0.0396$); vs. ICM (`19.2%`, $p_{\text{raw}} = 0.0376$, $p_{\text{bh}} = 0.0565$ n.s.) and $\gamma$-Progress (`14.5%`, $p_{\text{raw}} = 0.104$ n.s.).
  - `persistive_noise`: **ICM (`2.2%`) < GEHC (`7.2%`, $p_{\text{bh}} = 0.0096$)**; GEHC < SimHash (`77.7%`) and Hindsight proxy (`51.3%`) ($p_{\text{holm}} = 0.0038$).
  - `deceptive_hindsight_siphon`: GEHC (`2.3%`) < SimHash (`40.5%`), Ensemble (`37.4%`) ($p_{\text{holm}} = 0.0038$), Hindsight proxy (`37.1%`, $p_{\text{holm}} = 0.0396$), ICM (`20.9%`, $p_{\text{bh}} = 0.0403$), and $\gamma$-Progress (`12.7%`, $p_{\text{bh}} = 0.0451$).

---

## Visual Diagnostics

### 1. Greedy Solve Rates (Wilson 95% CI) & Pure Reward-Free Exploration

![Solve Rate and Reward-Free Exploration](diagrams/coverage_across_regimes.png)

### 2. Adversarial Vulnerability Matrix (Solve Rate, Behavioral `P(INTERACT|TV)`, Eval Coverage)

![Adversarial Vulnerability Heatmap](diagrams/adversarial_vulnerability_heatmap.png)

### 3. $\gamma$-Progress Invariant Probes & Fixed v2.1 Procedural Generalization (In-Dist vs. Zero-Shot OOD)

![Epistemic Separation and Procedural Generalization](diagrams/epistemic_aleatoric_separation.png)

### 4. Exploratory GEHC Ablations + Constant-Bonus Control, $\gamma$/$\beta$ Sweeps, & Multi-Cycle Oscillator (32–1024)

![Ablations and Red-Team Sweeps](diagrams/ablation_and_redteam_sweeps.png)

### 5. Vectorized Hardware Throughput Scaling (Warmup + 3 Reps) & Exact Fisher-Rao Geometry

![GPU Scaling and SymPy Geometry](diagrams/gpu_scaling_and_sympy.png)

---

## Audit Remediation Status (Rounds 1 & 2 — Honest Per-Item Accounting)

Rather than claiming every defect is solved, this table tracks the exact disposition of every major item from [recommendations.md](recommendations.md) (Round 1) and [recommendations2.md](recommendations2.md) (Round 2):

| Audit Item | Status | Exact Disposition |
| :--- | :---: | :--- |
| **Single-GPU `cuda:0` isolation & determinism** (R1.1, R1.3) | ✅ Resolved | 1,090/1,090 trials on `cuda:0` (RTX 4080 SUPER); 40/40 duplicate configs bit-identical |
| **Exact Fisher-Rao `4*asin(0.5*||sqrt(p)-sqrt(q)||)`** (R2.1) | ✅ Resolved | Verified symbolically (Check 3) and across 1,000 random interior simplex pairs |
| **GEHC white-noise autoencoding leak** (R2.3, R5.11) | ✅ Resolved | Fixed via 25% prior-zero dropout + `z = 0` scoring; tested on full GEHC & geodesic-only (R2-5.1) |
| **Procedural `layout_seed` & probe trigger parity** (R2-1.1, R2-2.1) | ✅ Resolved | Fixed in `db2e8f1`, verified by unit tests & 50-trial v2.1 rerun (in-dist + OOD); buggy v2 procedural results withdrawn |
| **True non-terminating `terminate_on_goal=False` eval** (R2-3.1) | ✅ Resolved in v2.1 | Implemented & tested in `db2e8f1`; applies to all 160 v2.1 trials (`4c1c4b1` base confound disclosed) |
| **Source-only content-hashed provenance & worker re-queue** (R2-4.1, R2-14.1/2) | ✅ Resolved in v2.1 | 160/160 v2.1 trials `git_dirty = false`; `4c1c4b1` output-induced `git_dirty: true` explained in `results/README.md` |
| **Restored slow multi-cycle oscillators (`P = 512, 1024`)** (R3.9, R2-9.1) | ✅ Resolved | 30 v2.1 trials ($\ge 3$ full cycles each) confirmed severe lock-in for both $\gamma$-progress and GEHC |
| **Learned inverse-dynamics SimHash NovelD & `constant_bonus`** (R2-5.2, R2-10.1) | ✅ Resolved | 60 `noveld_learned_hash` + 20 `constant_bonus` trials in `runs_v2_1_supplement.jsonl.gz` |
| **Archived diagnostics (`empowerment_diag.json`, `cuda1_repro.json`)** (R2-11.1) | ✅ Resolved | Committed scripts & JSON outputs in `results/diagnostics/` |
| **Extended tests & statistics (KM median, MW-U, ablation Fisher)** (R2-13.1–4) | ✅ Resolved | 31/31 unit tests passing; Mann-Whitney, Kaplan-Meier, primary 12-contrast Fisher & ablation Fisher added |
| **Equal random-search tuning budget + fresh held-out seeds (`100+`)** (R4.3, R2-12.2) | ⏳ Open (Future) | Baselines use defaults; GEHC `target_kl`/`prior_dropout` were adjusted after v1 on seeds 0–4 (reused in 0–9) |
| **Normalizer drift on EMA shadows** (R2.5) | ⏳ Open (Future) | Random-policy warmup added, but `obs_rms` still updates online during training |
| **KL-in-reward consistency & contrastive Jarrett invariance critic** (R2.6, R2.10) | ⏳ Open (Future) | `hindsight_bvae_proxy` remains an explicitly labelled $\beta$-VAE proxy rather than InfoNCE |
| **Expiring-positive reducibility probe & centered-reward controls** (R3.7, R2-13.6) | ⏳ Open (Future) | Off-policy probe still labels Rooms C/D permanently positive; reward centering not yet swept |
| **Confirmatory power ($n \approx 30$) & longer budget (`110` updates)** (R2-7.2, R2-13.5) | ⏳ Open (Future) | Primary cells are $n = 10$ at 55 updates (450,560 env steps); ablations are strictly exploratory |

---

## Reproducibility & Quickstart

```bash
git clone https://github.com/danindiana/epistemic-curiosity-lab.git
cd epistemic-curiosity-lab
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev]"

# 1. Verify lint, 4 SymPy identity checks, 31 unit tests, and archive checksums
.venv/bin/ruff check src tests experiments
.venv/bin/python -m epistemic_curiosity.symbolic_verify
.venv/bin/pytest -v
sha256sum results/runs.jsonl.gz results/runs_v2_1_supplement.jsonl.gz

# 2. Re-aggregate statistics & re-render all 7 figures from published archives (~3s)
.venv/bin/python experiments/generate_diagrams.py

# 3. Re-run committed diagnostics or supplemental/full campaigns on cuda:0
.venv/bin/python experiments/diag_empowerment.py
.venv/bin/python experiments/repro_cuda1.py
.venv/bin/python experiments/run_v2_1_supplement.py --device cuda:0 --workers 4
.venv/bin/python experiments/run_full_suite.py --device cuda:0 --workers 4 --seeds 10 --num-updates 55
```

---

## References

- **Agarwal, R., Schwarzer, M., Castro, P. S., Courville, A., & Bellemare, M. G. (2021).** *Deep Reinforcement Learning at the Edge of the Statistical Precipice.* NeurIPS 2021.
- **Badia, A. P., Sprechmann, P., Vitvitskyi, A., Guo, D., Piot, B., Kapturowski, S., Tieleman, O., Arjovsky, M., Pritzel, A., Bolt, A., & Blundell, C. (2020).** *Never Give Up: Learning Directed Exploration Strategies.* ICLR 2020. (Inverse-dynamics episodic embeddings.)
- **Burda, Y., Edwards, H., Storkey, A., & Klimov, O. (2019).** *Exploration by Random Network Distillation.* ICLR 2019. *(PGIS: `concept:rnd`.)*
- **Jarrett, D., Tallec, C., Altché, F., Mesnard, T., Munos, R., & Valko, M. (2023).** *Curiosity in Hindsight: Intrinsic Exploration in Stochastic Environments.* ICML 2023. *(PGIS: `paper:0bf040eca1`, `mech_hindsight_curiosity_invariance`.)*
- **Kim, K., Sano, M., De Freitas, J., Haber, N., & Yamins, D. (2020).** *Active World Model Learning with Progress Curiosity.* ICML 2020 / ICLR 2020 BAICS Workshop. *(PGIS: `BAICS_16.pdf`, `mech_learning_progress_gamma`.)*
- **Mohamed, S., & Rezende, D. J. (2015).** *Variational Information Maximisation for Intrinsically Motivated Reinforcement Learning.* NeurIPS 2015. *(PGIS: `mech_variational_empowerment`.)*
- **Pathak, D., Agrawal, P., Efros, A. A., & Darrell, T. (2017).** *Curiosity-driven Exploration by Self-supervised Prediction.* ICML 2017. *(PGIS: `concept:icm`.)*
- **Pathak, D., Gandhi, D., & Gupta, A. (2019).** *Self-Supervised Exploration via Disagreement.* ICML 2019.
- **Tang, H., Houthooft, R., Foote, D., Stooke, A., Chen, X., Duan, Y., Schulman, J., De Turck, F., & Abbeel, P. (2017).** *#Exploration: A Study of Count-Based Exploration for Deep Reinforcement Learning.* NeurIPS 2017.
- **Zhang, T., Xu, H., Wang, X., Wu, Y., Keutzer, K., Gonzalez, J. E., & Tian, Y. (2021).** *NovelD: A Simple yet Effective Exploration Criterion.* NeurIPS 2021.

---

*Research scope note: All empirical results come from a synthetic 13×13 vectorized sparse-reward gridworld on a single local workstation (`calisota`, RTX 4080 SUPER) at a 55-update budget (450,560 env steps; up to 192 updates for slow oscillators). Conclusions apply specifically to this environment family and budget and should not be over-generalized without fresh held-out seeds and pixel-based benchmarks.*
