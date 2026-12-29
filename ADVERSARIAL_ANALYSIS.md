# Adversarial Analysis & Failure-Boundary Report (v2.1)

**Campaign Provenance:**
- **v2 Base Campaign (`4c1c4b115541a5f201c4d98715beeac8761db0d3`):** 930/930 trials on `cuda:0` (RTX 4080 SUPER) in [`results/runs.jsonl.gz`](results/runs.jsonl.gz) (SHA-256 `9290cdc0057a1bdd91974f097019f90e017f4103b10d8e5fd5b1145f7ee10e0b`). *(Note: per-trial `git_dirty` recorded `true` due to unignored output writes in `results/`; see `results/README.md`.)*
- **v2.1 Supplement (`db2e8f15306945aab7ea3beb8c3b41d06f7d5e3c`):** 160/160 trials on `cuda:0` (**160/160 `git_dirty = false`**) in [`results/runs_v2_1_supplement.jsonl.gz`](results/runs_v2_1_supplement.jsonl.gz) (SHA-256 `e8bc70dd29778a95fd50951ffdb48fdd570123b84beed283deb2805503291219`), plus committed diagnostics in [`results/diagnostics/`](results/diagnostics/).

This document reports every adversarial regime, failure boundary, exploratory ablation, and audit correction across Rounds 1 and 2 ([recommendations.md](recommendations.md), [recommendations2.md](recommendations2.md)).

---

## 1. Deconfounding Episodic NovelD: Raw SimHash vs. Learned Inverse-Dynamics Hash vs. Privileged Oracle

The `CurioMazeGPU` observation vector is **48-dimensional**: 16 deterministic spatial/key/room features + 16-dimensional `aux_channel` (TV/oscillator/decoy) + 16-dimensional `persistive_state` (zero outside `persistive_noise`, so 16/48 dims are noisy under Action-TV and 32/48 dims are noisy under Persistive AR(1) noise).

Comparing all four episodic-count variants (10 seeds per cell, held-out greedy solve rate and behavioral `P(INTERACT | TV)` IQM):

| Regime | `noveld_simhash` (Raw 48-d, `4c1c4b1`) | `noveld_learned_hash` (ICM $\phi(s)$, `db2e8f1`) | `noveld_oracle` (Oracle*, `4c1c4b1`) | `oracle_count` (Upper*, `4c1c4b1`) |
| :--- | :---: | :---: | :---: | :---: |
| **`clean_sparse`** | 9/10 (`0.1%`) | 7/10 (`2.7%`) | 9/10 (`0.7%`) | 7/10 (`0.4%`) |
| **`action_triggered_tv`** | **1/10** (`70.0%`) | **3/10** (`44.6%`) | 9/10 (`3.8%`) | 8/10 (`0.0%`) |
| **`persistive_noise`** | **0/10** (`77.7%`) | **5/10** (`34.5%`) | 10/10 (`0.1%`) | 10/10 (`0.1%`) |
| **`deceptive_hindsight_siphon`** | 5/10 (`43.5%`) | 5/10 (`28.8%`) | 9/10 (`0.4%`) | 7/10 (`0.4%`) |
| **Reward-Free `action_triggered_tv`** | 14.4% cov (`77.9%`) | 21.8% cov† (`49.6%`) | 64.7% cov (`25.7%`) | 38.9% cov (`0.0%`) |
| **Reward-Free `persistive_noise`** | 11.8% cov (`81.9%`) | 24.4% cov† (`56.3%`) | 52.9% cov (`0.2%`) | 43.4% cov (`0.2%`) |

*(†`db2e8f1` reward-free coverage uses true `terminate_on_goal=False` evaluation.)*

**Key takeaway:**
- Raw-observation SimHash (`noveld_simhash`) collapses completely under noise (`0/10` on `persistive_noise`, primary Fisher $p_{\text{holm}} = 0.0001$ vs. `noveld_oracle`; `1/10` on Action-TV, $p_{\text{holm}} = 0.0120$).
- Hashing a **learned inverse-dynamics embedding $\phi(s)$** (`noveld_learned_hash`, NGU-style controllability filtering) substantially mitigates hash shattering on `persistive_noise` (**0/10 → 5/10**, doubling reward-free coverage `11.8% → 24.4%`), demonstrating that raw-observation SimHash alone overstates the failure of observation-only episodic methods.
- Nevertheless, a large gap persists between learned-embedding hashing (`3/10` Action-TV, `5/10` Persistive) and privileged ground-truth `(cell, key)` hashing (`9–10/10`), because the action-coupled TV injects an action-correlated marker into channel 0 that inverse dynamics must preserve.

---

## 2. Exploratory GEHC Ablations & Constant Living-Bonus Control (160 Trials)

All 12 GEHC ablation contrasts below (`4c1c4b1`, 10 seeds each) are **exploratory**: **0 of 12** reach $p < 0.05$ under two-sided exact Fisher tests, and several component directions flip across regimes. We also include the v2.1 **`constant_bonus` (`r = 1.0`) control** (`db2e8f1`, 10 seeds per regime) to test whether `gehc_no_gamma_true_removal`'s `+0.011` geodesic SGD weight-jitter floor acts merely as a state-independent living bonus:

| Variant | Action-TV Solve [95% CI] | Action-TV `P(int\|TV)` | Fisher $p$ vs `gehc_full` | Persistive Solve [95% CI] | Persistive `P(int\|TV)` | Fisher $p$ vs `gehc_full` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`gehc_full`** | 6/10 [31.3, 83.2] | 2.9% | — | 2/10 [5.7, 51.0] | 7.3% | — |
| **`gehc_no_hindsight`** | 2/10 [5.7, 51.0] | 3.1% | 0.170 (n.s.) | 7/10 [39.7, 89.2] | 3.1% | 0.070 (n.s.) |
| **`gehc_no_gamma_true_removal`** (`prog=0`) | 3/10 [10.8, 60.3] | 1.5% | 0.370 (n.s.) | 7/10 [39.7, 89.2] | 3.4% | 0.070 (n.s.) |
| **`gehc_progress_to_raw_error`** (`prog=L_new`) | 1/10 [1.8, 40.4] | **95.3%** | 0.057 (n.s.) | 0/10 [0.0, 27.8] | **97.4%** | 0.474 (n.s.) |
| **`gehc_no_dual_shadow`** | 5/10 [23.7, 76.3] | 1.3% | 1.000 (n.s.) | 3/10 [10.8, 60.3] | 8.7% | 1.000 (n.s.) |
| **`gehc_no_geodesic`** | 4/10 [16.8, 68.7] | 2.7% | 0.656 (n.s.) | 5/10 [23.7, 76.3] | 4.6% | 0.350 (n.s.) |
| **`gehc_no_empowerment`** | 4/10 [16.8, 68.7] | 3.4% | 0.656 (n.s.) | 2/10 [5.7, 51.0] | 9.0% | 1.000 (n.s.) |
| **`constant_bonus` (`r = 1.0`, `db2e8f1`)** | **0/10** [0.0, 27.8] | 0.6% | 0.011 | **1/10** [1.8, 40.4] | 1.9% | 1.000 |

**Interpretation:**
- No individual ablation claim is statistically established at $N = 10$; confirmatory claims require $n \approx 30$ per arm on fresh seeds.
- On pure stationary white noise, `gehc_no_gamma_true_removal` (`gehc_progress_mode="none"`) retains a small non-negative geodesic SGD jitter floor (`mean = +0.011`, `d_FR ≈ 0.205 rad`), while full GEHC is net negative (`-0.046`, verified in `test_nondegenerate_white_noise_vanishing_gamma_and_gehc`). However, `constant_bonus` (`r = 1.0`) solves only **0/10** on ATV and **1/10** on Persistive (significantly below `gehc_no_gamma_true_removal`'s `7/10` on Persistive, Fisher $p = 0.0198$), ruling out a pure constant living bonus as the explanation for the geodesic-only ablation.

---

## 3. Targeted Adversarial Stress Tests

### 3A. Restored Multi-Cycle Non-Stationary Oscillator Sweep (`P = 32` to `1024`, $\ge 3$ Full 4-Matrix Cycles)

Round-2 review (`R2-9.1`) rightly noted that v2 had dropped the slow oscillator periods (`512`, `1024`) where GEHC previously broke. Restoring them in v2.1 (`db2e8f1`, running `96` updates = `6,144` steps for `P = 512` and `192` updates = `12,288` steps for `P = 1024`, guaranteeing $\ge 3$ full 4-matrix cycles) reveals a **clean, catastrophic failure boundary for both EMA-progress methods**:

| Period $P$ ($\ge 3$ Full Cycles, 5 Seeds) | `gamma_progress` Solve / `P(int\|osc)` | `gehc` Solve / `P(int\|osc)` | `noveld_simhash` Solve / `P(int\|osc)` |
| :---: | :---: | :---: | :---: |
| **`32`** (`4c1c4b1`, 55 upd) | 3/5 / `9.8%` | 1/5 / `3.0%` | 3/5 / `50.9%` |
| **`128`** (`4c1c4b1`, 55 upd) | 3/5 / `5.4%` | 2/5 / `0.6%` | 1/5 / `50.9%` |
| **`256`** (`4c1c4b1`, 55 upd) | 2/5 / `48.2%` | 1/5 / `22.5%` | 2/5 / `52.4%` |
| **`512`** (`db2e8f1`, 96 upd) | **1/5 / `98.6%`** (`fh=1.4%`) | **0/5 / `73.0%`** (`fh=8.0%`) | 3/5 / `33.4%` (`fh=24.7%`) |
| **`1024`** (`db2e8f1`, 192 upd) | **0/5 / `95.3%`** (`fh=3.1%`) | **0/5 / `97.7%`** (`fh=1.1%`) | **4/5 / `16.1%`** (`fh=24.1%`) |

When the deterministic switching period ($512$–$1024$ steps) exceeds the slow EMA shadow horizon, every matrix flip generates genuine learnable prediction improvement, locking both `gamma_progress` and dual-shadow `gehc` onto the oscillator (`73%–99%` interaction, `0/5` solves). Conversely, `noveld_simhash` — which fails on stochastic TVs — distills the 4 deterministic matrices and solves `4/5` at `P = 1024`!

### 3B. Fixed v2.1 Procedural Layout Generalization (`v21_procedural`, `db2e8f1`, 50 Trials)

> **Withdrawal Notice:** The v2 `probe_procedural` results in `runs.jsonl.gz` (`4c1c4b1`) suffered from a `layout_seed` bug where train, eval, and probe instances generated different mazes (0/10 match), invalidating both its solve rates and its procedural AUROCs. Those numbers are withdrawn and replaced below by `v21_procedural` (`db2e8f1`), where train, warmup, probe, and in-distribution eval share the exact same `layout_seed` (with TV candidates at Chebyshev distance $\ge 3$ from start and 100% asserted probe triggers), alongside a separate zero-shot OOD layout eval (`layout_seed = seed + 99999`):

| Method (10 Seeds, Action-TV) | Fixed Map Solve (`4c1c4b1`) | Procedural In-Dist Solve (`db2e8f1`) | Zero-Shot OOD Solve (`db2e8f1`) | Procedural `P(int\|TV)` ↓ | True Non-Term FH-Cov ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **No Curiosity (PPO)** | 2/10 (20%) | 5/10 [23.7, 76.3] | 2/10 (20%) | 5.1% | 23.1% |
| **NovelD (Raw SimHash)** | 1/10 (10%) | **1/10** [1.8, 40.4] | 0/10 (0%) | **65.9%** | 12.3% |
| **Ensemble Disagreement** | 6/10 (60%) | **6/10** [31.3, 83.2] | 2/10 (20%) | 40.8% | **27.9%** |
| **$\gamma$-Progress (Signed)** | 3/10 (30%) | 4/10 [16.8, 68.7] | 2/10 (20%) | 18.2% | 22.4% |
| **GEHC (Prior-Denoised)** | 6/10 (60%) | 5/10 [23.7, 76.3] | 2/10 (20%) | **1.8%** | 23.3% |

Once train and eval layouts match, **in-distribution procedural performance matches fixed-map performance** (`ensemble_disagreement` 6/10 vs 6/10; `gehc` 5/10 vs 6/10 with `P(int|TV) = 1.8%`), while zero-shot OOD transfer to an unseen pillar/TV layout drops uniformly to `20%` across methods (since each trial trains on a single fixed layout rather than per-episode domain randomization).

### 3C. Hindsight $\beta$-VAE Noise-Payment Sweep (`probe_beta`, `4c1c4b1`, 25 Trials)

With consistent per-dim KL normalization (`mean-MSE + beta * mean-KL`) on `action_triggered_tv`:
- $\beta = 0.001 \to 0.01 \to 0.05 \to 0.25 \to 1.0$: `P(INTERACT | TV)` rises monotonically `43.6% → 44.7% → 52.1% → 89.1% → 97.1%`, `tv_dwell` hits `99.5%`, and solve rate drops `3/5 → 1/5 → 2/5 → 0/5 → 0/5`. This failure boundary applies specifically to our $\beta$-VAE proxy (which includes $\beta \cdot D_{\mathrm{KL}}$ in its reward), not to Jarrett et al.'s contrastive InfoNCE estimator.

### 3D. $\gamma$-Progress Attentional-Indifference Sweep (`probe_gamma`, `4c1c4b1`, 30 Trials)

- $\gamma \in \{0.50, 0.80, 0.90, 0.96, 0.99, 0.998\}$: solve rates `3/5, 3/5, 1/5, 3/5, 2/5, 0/5`; at $\gamma = 0.998$, extreme shadow inertia collapses solve rate to `0/5` and eval coverage to `17.7%`.

### 3E. Pre-Update Scoring Order & Sample-Wise Clamping (`probe_preorder` & `probe_clamp`, 40 Trials)

*(Note: the `violate=False` / `clamp=False` baseline is bit-identical to `main|action_triggered_tv|gamma_progress` — one shared control, not three independent replications.)*

| Condition (`gamma_progress`, Action-TV, 10 Seeds) | Greedy Solve [95% CI] | Fisher $p$ vs Baseline | `P(INTERACT \| TV)` IQM ↓ | `tv_dwell` IQM ↓ |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline: Pre-Update + Signed LP** | 3/10 [10.8, 60.3] | — | 11.1% | 8.2% |
| **Violated: Post-Update Scoring** (`violate=True`) | **7/10** [39.7, 89.2] | 0.179 (n.s.) | **6.1%** | 14.8% |
| **Violated: Sample-Wise `clamp(min=0)`** (`clamp=True`) | **5/10** [23.7, 76.3] | 0.650 (n.s.) | **3.3%** | 11.3% |

**Honest conclusion:** On the project's own primary trap metric `P(INTERACT | TV)` and on solve rate, neither `violate=True` nor `clamp=True` produces the predicted Noisy-TV lock-in — both actually *reduce* `P(int|TV)` and increase solve rate (non-significantly) while modestly increasing dwell (`8.2% → 14.8%` / `11.3%`). Accordingly, C1 (clamping) and C3 (pre-update order) are **downgraded from "CRITICAL" to theoretically motivated invariants that are not empirically decisive in this gridworld**.

---

## 4. Archived Diagnostics: `variational_empowerment` & `cuda:1` Hardware Check

1. **`variational_empowerment` (`results/diagnostics/empowerment_diag.json`, produced by `experiments/diag_empowerment.py`):**
   - Across 5 seeds on `clean_sparse`: **0/5 greedy solves**, `mean_tail_ba_raw = 1.486 nats`, `mean_tail_policy_entropy = 1.503 nats`.
   - Note that the implementation estimates the current-policy mutual information $I_\pi(A; S' \mid s)$ (not the maximized channel capacity $\max_\pi I_\pi(A; S' \mid s)$). Direct environment geometry check confirms that an open Room-A center cell `(3,3)` has **5** distinct 1-step next cells ($\log 5 = 1.609$ nats), whereas the 1-cell doorway `(3,6)` and corner `(1,1)` have only **3** distinct 1-step next cells ($\log 3 = 1.099$ nats), geometrically favoring open room centers over narrow doorways.
2. **`cuda:1` RTX 5070 hardware check (`results/diagnostics/cuda1_repro.json`, produced by `experiments/repro_cuda1.py`):**
   - On 5 deterministic 6-update GEHC+PPO runs: `cpu` passed **5/5**, `cuda:0` (RTX 4080 SUPER) passed **5/5**, and `cuda:1` (RTX 5070) also passed **5/5** (`errors = []`).
   - Thus, the `AssertionError: Agent stepped into a wall!` thrown on `cuda:1` during `gpu_scaling.json` warmup was an **intermittent, non-reproduced single-event failure** under short loads (consistent with v1's intermittent ~15% fault rate under sustained RL workloads, not a 100% deterministic single-process bug). Keeping all 1,090 scientific trials strictly isolated to `cuda:0` (0/1,090 errors) remains the right experimental safeguard.
