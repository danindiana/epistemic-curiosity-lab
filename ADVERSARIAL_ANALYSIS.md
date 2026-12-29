# Adversarial Analysis & Failure-Boundary Report (v2)

**Campaign Provenance:** Clean git commit `4c1c4b115541a5f201c4d98715beeac8761db0d3` (`git_dirty = false`) · Single controlled GPU `cuda:0` (NVIDIA GeForce RTX 4080 SUPER, Ada Lovelace `sm_89`) · **930/930 trials completed with 0 errors** · Raw data archived in [`results/runs.jsonl.gz`](results/runs.jsonl.gz) (SHA-256 `9290cdc0057a1bdd91974f097019f90e017f4103b10d8e5fd5b1145f7ee10e0b`).

This document details every adversarial regime, mathematical stress test, surgical ablation, and hardware/engineering failure boundary uncovered during v1 internal review, the external hostile-referee audit ([recommendations.md](recommendations.md)), and the 930-trial single-GPU v2 experimental campaign.

---

## 1. Deconfounding Oracle vs. Observation-Only Episodic Curiosity (`NovelD`)

A central audit finding (`R4.1`) was that v1's `NovelD` implementation hashed privileged, ground-truth `(cell_id, has_key)` coordinates (`noveld_oracle`), making it structurally blind to observation-channel noise by construction. In v2, we separated:
- **`noveld_simhash` (Fair, observation-only):** 12-bit SimHash (`sign(obs @ W_proj)`) episodic visitation counts (Tang et al., 2017) paired with the identical RND novelty-difference boundary term.
- **`noveld_oracle` (Privileged ERIR*):** Ground-truth `(cell_id, has_key)` episodic novelty mask.
- **`oracle_count` (Explicit Upper Bound*):** Pure episodic $1/\sqrt{N(\text{cell}, \text{key})}$ without any neural predictor.

### Empirical Contrast (10 Seeds per Regime, Held-Out Greedy Eval)

| Regime | `noveld_simhash` (Fair) | `noveld_oracle` (Oracle*) | `oracle_count` (Upper*) | Exact Fisher Test (`simhash` vs `oracle`) |
| :--- | :---: | :---: | :---: | :--- |
| **`clean_sparse`** | **9/10** (`P(int\|TV) = 0.1%`) | 9/10 (`0.7%`) | 7/10 (`0.4%`) | $p_{\text{raw}} = 1.000$ (identical on clean maze) |
| **`action_triggered_tv`** | **1/10** (`P(int\|TV) = 70.0%`) | 9/10 (`3.8%`) | 8/10 (`0.0%`) | $p_{\text{raw}} = 0.0011$, $p_{\text{bh}} = 0.0179$ |
| **`persistive_noise`** | **0/10** (`P(int\|TV) = 77.7%`) | 10/10 (`0.1%`) | 10/10 (`0.1%`) | $p_{\text{raw}} = 1.08 \times 10^{-5}$, **$p_{\text{holm}} = 0.0019$** |
| **`deceptive_hindsight_siphon`** | **5/10** (`P(int\|TV) = 43.5%`) | 9/10 (`0.4%`) | 7/10 (`0.4%`) | $p_{\text{raw}} = 0.1409$ |
| **Reward-Free `action_triggered_tv`** | **14.4%** fh-cov (`P = 77.9%`) | 64.7% (`25.7%`) | 38.9% (`0.0%`) | Worse than uniform random walk (`32.2%`) |
| **Reward-Free `persistive_noise`** | **11.8%** fh-cov (`P = 81.9%`) | 52.9% (`0.2%`) | 43.4% (`0.2%`) | Worse than uniform random walk (`32.2%`) |

**Mechanism:** When `SimHash` projects the raw 24-dim observation (including the 8-dim noise channel), every TV press or AR(1) drift flips random hash bits, minting a brand-new episodic bucket and paying full novelty bonus repeatedly. Consequently, NovelD's apparent v1 Noisy-TV immunity was **entirely an artifact of privileged state hashing**.

---

## 2. True Surgical Ablations of `GEHC` (`gehc_ablations`, 140 Trials)

Audit item `R2.13` showed that v1's `no_gamma_progress` ablation was confounded because it substituted raw prediction error (`loss_new`) rather than removing the progress term. In v2, we tested **7 variants × 2 trap regimes × 10 seeds**, separating **`gehc_no_gamma_true_removal`** (`prog_term = 0`) from **`gehc_progress_to_raw_error`** (`prog_term = loss_new`):

| Variant | `action_triggered_tv` Solve [95% CI] | Action-TV `P(int\|TV)` | Action-TV FH-Cov | `persistive_noise` Solve [95% CI] | Persistive `P(int\|TV)` | Persistive FH-Cov |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`gehc_full`** | **6/10** [31.3, 83.2] | 2.9% | 28.6% | 2/10 [5.7, 51.0] | 7.3% | 24.4% |
| **`gehc_no_hindsight`** | 2/10 [5.7, 51.0] | 3.1% | 26.6% | **7/10** [39.7, 89.2] | 3.1% | 33.1% |
| **`gehc_no_gamma_true_removal`** (`prog = 0`) | 3/10 [10.8, 60.3] | 1.5% | 21.0% | **7/10** [39.7, 89.2] | 3.4% | 35.6% |
| **`gehc_progress_to_raw_error`** (`prog = L_new`) | 1/10 [1.8, 40.4] | **95.3%** | **4.5%** | 0/10 [0.0, 27.8] | **97.4%** | **2.8%** |
| **`gehc_no_dual_shadow`** | 5/10 [23.7, 76.3] | 1.3% | 27.8% | 3/10 [10.8, 60.3] | 8.7% | 31.6% |
| **`gehc_no_geodesic`** | 4/10 [16.8, 68.7] | 2.7% | 24.2% | 5/10 [23.7, 76.3] | 4.6% | 29.0% |
| **`gehc_no_empowerment`** | 4/10 [16.8, 68.7] | 3.4% | 27.3% | 2/10 [5.7, 51.0] | 9.0% | 30.2% |

### Interpretation: The Aleatoric-Immunity vs. Exploration-Drive Trade-Off

1. **Action-Triggered TV:** `gehc_full` (6/10) outperforms every ablation (`no_hindsight` drops to 2/10, `no_gamma_true_removal` to 3/10, `no_geodesic` and `no_empowerment` to 4/10), while substituting raw error (`gehc_progress_to_raw_error`) induces immediate TV lock-in (`P(int|TV) = 95.3%`, `tv_dwell = 98.9%`, `fh_cov = 4.5%`).
2. **Persistive AR(1) Noise (Honest Negative Result for Full Composition):** Removing hindsight (`7/10`) or truly zeroing out signed $\gamma$-progress (`gehc_no_gamma_true_removal`: `7/10`, `fh_cov = 35.6%`) **substantially outperforms `gehc_full` (`2/10`, `fh_cov = 24.4%`)** while maintaining equally low TV capture (`3.1%–3.4%`). Why? Because on persistent AR(1) noise, every cell in the maze carries a mild stochastic residual, so signed $\gamma$-progress (`loss_old - loss_new`) frequently evaluates **negative** under finite-step SGD noise (SymPy Check 1), penalizing exploration globally. Meanwhile, the bounded non-negative Fisher-Rao prototype-shift term (`d_FR / pi` in `gehc_no_gamma_true_removal`) stays positive on genuinely shifting world-model dynamics without paying for raw residual variance!
3. **White-Noise Autoencoding Leak Caught & Fixed During v2 Verification:** During v2 implementation, unit test `test_nondegenerate_white_noise_vanishing_gamma_and_gehc` (`R5.11`) immediately caught a subtle bug: even with paired encoder+world EMA shadows, scoring $\gamma$-progress on `f(s, a, z_hindsight)` produced `+0.362` positive drift on stationary white noise because the hindsight autoencoder made genuine progress learning the identity map `s' -> z -> s'`. Evaluating GEHC's progress and Fisher-Rao shift at prior-denoised `z = 0` (trained in-distribution via 25% prior-zero dropout) eliminated this bias completely (`mean <= 0.0` on stationary white noise).

---

## 3. Six Targeted Adversarial Probes (190 Trials)

### 3A. Hindsight $\beta$-VAE Noise-Payment Phase Transition (`probe_beta`, 25 Trials)

With consistent per-dim KL normalization (`mean-MSE + beta * mean-KL`), sweeping $\beta_{\text{KL}}$ on `action_triggered_tv` cleanly confirms the reward-formula failure boundary of our $\beta$-VAE proxy to Jarrett et al. (2023):

| $\beta_{\text{KL}}$ | Greedy Solve | `P(INTERACT \| TV)` ↓ | `tv_dwell` ↓ | Fixed-Horizon Cov ↑ | Off-Policy AUROC |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.001` | 3/5 (60%) | 43.6% | 14.4% | 38.3% | 0.736 |
| `0.01` | 1/5 (20%) | 44.7% | 9.6% | 41.0% | 0.623 |
| `0.05` | 2/5 (40%) | 52.1% | 14.6% | 35.3% | 0.707 |
| **`0.25`** | **0/5 (0%)** | **89.1%** | **97.5%** | **7.6%** | **1.000** |
| **`1.00`** | **0/5 (0%)** | **97.1%** | **99.5%** | **2.5%** | **0.990** |

Because the proxy pays $\beta \cdot D_{\mathrm{KL}}(q_\psi(z \mid s,a,s') \,\|\, \mathcal{N}(0, I))$ as part of its intrinsic reward, large $\beta$ directly incentivizes the agent to seek high-entropy TV transitions whose hindsight latents carry maximum surprise.

### 3B. Pre-Update Scoring Order & Sample-Wise Clamping (`probe_preorder` & `probe_clamp`, 40 Trials)

| Condition (`gamma_progress`, `action_triggered_tv`, 10 Seeds) | Greedy Solve [95% CI] | `P(INTERACT \| TV)` ↓ | `tv_dwell` ↓ | Fixed-Horizon Cov ↑ |
| :--- | :---: | :---: | :---: | :---: |
| **Correct: Pre-Update + Signed LP** | 3/10 [10.8, 60.3] | 11.1% | **8.2%** | 27.6% |
| **Violated: Post-Update Scoring** (`violate=True`) | 7/10 [39.7, 89.2] | 6.1% | 14.8% | 31.2% |
| **Violated: Sample-Wise `clamp(min=0)`** (`clamp=True`) | 5/10 [23.7, 76.3] | 3.3% | 11.3% | 26.9% |

**Honest Nuanced Finding:** Once v2 unified the 8-minibatch update loop (`violate=True` vs. `violate=False`) and replaced the broken v1 coverage/trigger metrics, violating pre-update order or clamping $\max(0, r_{\text{LP}})$ did **not** trigger catastrophic TV lock-in on `CurioMazeGPU`. Instead, both violations modestly increased TV dwell (`8.2% → 14.8%` and `8.2% → 11.3%`) while paradoxically lifting sparse-maze solve rate (`3/10 → 7/10` and `5/10`). The underlying reason is consistent with SymPy Check 1 and the reward-free results: strictly signed pre-update $\gamma$-progress produces net-negative intrinsic rewards on stochastic transitions, making PPO overly risk-averse (`fh_cov = 21.4%` reward-free vs. `32.2%` random walk); clamping or post-update scoring partially masks that negative-reward penalty on deterministic room transitions without pushing the TV reward high enough to hijack the policy in this 13×13 grid.

### 3C. $\gamma$-Progress Attentional-Indifference Boundary (`probe_gamma`, 30 Trials)

| EMA Shadow Decay $\gamma$ | Greedy Solve | `P(INTERACT \| TV)` ↓ | `tv_dwell` ↓ | Fixed-Horizon Cov ↑ |
| :---: | :---: | :---: | :---: | :---: |
| `0.50` | 3/5 (60%) | 4.4% | 14.7% | 30.9% |
| `0.80` | 3/5 (60%) | 6.7% | 13.2% | 31.5% |
| `0.90` | 1/5 (20%) | 27.1% | 44.5% | 28.9% |
| `0.96` | 3/5 (60%) | 5.0% | 8.3% | 28.4% |
| `0.99` | 2/5 (40%) | 1.5% | 8.5% | 26.8% |
| **`0.998`** | **0/5 (0%)** | 13.1% | 3.4% | **17.7%** |

At extreme shadow inertia ($\gamma = 0.998$), $\theta_{\text{old}}$ freezes near random initialization, collapsing exploratory drive (`0/5` solves, `17.7%` fixed-horizon coverage).

### 3D. Multi-Cycle Non-Stationary Oscillator Revisit Test (`probe_osc`, 45 Trials)

Addressing `R3.9`, every switching period $P \in \{32, 128, 256\}$ ran for at least $12 \times P$ environment steps ($\ge 3$ full 4-matrix cycles):

| Period $P$ ($\ge 3$ Full Cycles) | `gamma_progress` Solve / `P(int\|osc)` | `gehc` Solve / `P(int\|osc)` | `noveld_simhash` Solve / `P(int\|osc)` |
| :---: | :---: | :---: | :---: |
| **`32`** ($\ge 384$ env steps) | 3/5 / `9.8%` | 1/5 / **`3.0%`** | 3/5 / `50.9%` |
| **`128`** ($\ge 1{,}536$ env steps) | 3/5 / `5.4%` | 2/5 / **`0.6%`** | 1/5 / `50.9%` |
| **`256`** ($\ge 3{,}072$ env steps) | 2/5 / **`48.2%`** | 1/5 / **`22.5%`** | 2/5 / `52.4%` |

At `P = 256` (slow regime switches matching the EMA shadow timescale), `gamma_progress` behavioral capture surges from `5.4%–9.8%` to **`48.2%`** (confirming the non-stationary oscillator failure mode of EMA learning progress), while dual-timescale `gehc` (`min(ΔL_fast, ΔL_slow)`) cuts capture roughly in half to **`22.5%`** — damping, though not eliminating, slow-oscillator vulnerability.

### 3E. Procedural Randomized TV & Pillar Generalization (`probe_procedural`, 50 Trials)

Randomizing TV and interior pillar coordinates per seed (`randomize_layout=True`, 10 seeds on `action_triggered_tv`) exposes fixed-layout fragility (`R3.6`/`R3.11`):

| Method | Fixed-Map Solve | Procedural-Map Solve [95% CI] | Procedural `P(INTERACT \| TV)` ↓ | Procedural `tv_dwell` ↓ | Procedural FH-Cov ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **No Curiosity (PPO)** | 2/10 (20%) | 3/10 [10.8, 60.3] | 7.9% | 7.4% | 29.1% |
| **NovelD (SimHash, Fair)** | 1/10 (10%) | 2/10 [5.7, 51.0] | **68.5%** | **85.7%** | 14.2% |
| **Ensemble Disagreement** | 6/10 (60%) | 1/10 [1.8, 40.4] | 41.0% | 14.3% | **43.8%** |
| **$\gamma$-Progress (Signed)** | 3/10 (30%) | 2/10 [5.7, 51.0] | 15.3% | 13.6% | 26.6% |
| **GEHC (Prior-Denoised)** | 6/10 (60%) | 1/10 [1.8, 40.4] | **6.8%** | **6.1%** | 21.1% |

Every high-performing fixed-map neural world-model method drops sharply when spatial geometry varies across seeds, whereas **behavioral TV immunity transfers reliably** (`gehc` `6.8%`, `gamma_progress` `15.3%` vs. `noveld_simhash` `68.5%` and `85.7%` dwell).

---

## 4. Diagnostic Resolution of `variational_empowerment` (0/5 Solves)

Standalone 1-step Barber-Agakov Variational Empowerment (Mohamed & Rezende, 2015) solved `0/5` seeds even on `clean_sparse`. Controlled instrumentation revealed this is **not a numerical/implementation bug, but a fundamental property of 1-step channel capacity**:
- Measured on `clean_sparse`: `ba_raw = 1.488 nats` ($\approx \log 5 = 1.609$ nats maximum for 5 actions), policy entropy `1.524 nats`, with **53.9% of all timesteps spent in the open center of Room A**.
- **Geometric cause:** In an open tile, all 5 actions (`UP, DOWN, LEFT, RIGHT, INTERACT/NO-OP`) produce 5 distinguishable next states, maximizing 1-step mutual information $I_\pi(A; S' \mid s) \to \log 5$. At a 1-cell doorway between rooms, wall collisions collapse 2–3 actions onto the same cell, capping 1-step empowerment at $\le \log 3 \approx 1.099$ nats. Consequently, 1-step empowerment actively repels the agent from bottleneck doorways unless extended to multi-step $k$-step empowerment ($k \ge 5$).

---

## 5. Hardware & Runtime Integrity Boundary (`cuda:1` Blackwell Quarantine)

During v1, running mixed dual-GPU pools across `cuda:0` (RTX 4080 SUPER, Ada `sm_89`) and `cuda:1` (RTX 5070, Blackwell `sm_120`, PyTorch `2.11.0+cu128`) produced intermittent silent label/tensor corruptions (`AUROC > 1.0`, `mask.sum()` mismatches) exclusively on `cuda:1`.

In v2:
1. All **930/930 campaign trials** ran exclusively on `cuda:0` (RTX 4080 SUPER) with strict runtime assertions (`_binary_auroc` `{0,1}` label + `[0,1]` bound assertions, and `envs.py:407` `assert not walls[row, col].any()`). Result: **0 invariant violations across 930 trials + 20 scaling runs (950 consecutive RL runs)**.
2. During the post-campaign `benchmark_gpu_scaling` sweep, the moment PyTorch executed its first single-process warmup run on `cuda:1` (RTX 5070), `envs.py:407` immediately threw:
   ```text
   [gpu_scale] QUARANTINED cuda:1 (NVIDIA GeForce RTX 5070) due to runtime error: AssertionError: Agent stepped into a wall!
   ```
   This provides reproducible, single-process confirmation of silent GPU tensor/indexing corruption on `cuda:1` under `torch 2.11.0+cu128` (`sm_120`) and validates quarantining `cuda:1` from all scientific claims.
