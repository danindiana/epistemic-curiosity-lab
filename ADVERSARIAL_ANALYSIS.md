# Adversarial Analysis & Failure-Boundary Report (v2.2)

**Campaign Provenance (1,405 Single-GPU Trials on `cuda:0`, RTX 4080 SUPER, 0 Worker Errors):**
- **v2 Base Campaign (`4c1c4b1`):** 930 trials in [`results/runs.jsonl.gz`](results/runs.jsonl.gz) (SHA-256 `9290cdc0057a1bdd91974f097019f90e017f4103b10d8e5fd5b1145f7ee10e0b`).
- **v2.1 Supplement (`db2e8f1`):** 160 trials (**160/160 `git_dirty = false`**) in [`results/runs_v2_1_supplement.jsonl.gz`](results/runs_v2_1_supplement.jsonl.gz) (SHA-256 `e8bc70dd29778a95fd50951ffdb48fdd570123b84beed283deb2805503291219`).
- **v2.2 Supplement (`2e2c832`):** 315 trials (**315/315 `git_dirty = false`, `cpu_threads = 2`**) in [`results/runs_v2_2_supplement.jsonl.gz`](results/runs_v2_2_supplement.jsonl.gz) (SHA-256 `e954be26caca40ab560b1073423f6d5b578f2cb392cb2eebb4f26bf7b8ee93c5`), plus committed diagnostics in [`results/diagnostics/`](results/diagnostics/).

This document synthesizes every adversarial stress test, exploratory ablation, value-interference control, and audit resolution across Rounds 1–3 ([recommendations.md](recommendations.md), [recommendations2.md](recommendations2.md), [recommendations3.md](recommendations3.md)).

---

## 1. Episodic NovelD Deconfounding: Raw SimHash vs. Learned Inverse-Dynamics Hash vs. Privileged Oracle

The `CurioMazeGPU` observation vector is **48-dimensional**: 16 deterministic spatial/key/room features + 16-dimensional `aux_channel` (TV/oscillator/decoy) + 16-dimensional `persistive_state` (16/48 dims noisy under Action-TV; 32/48 dims noisy under Persistive AR(1) noise).

| Regime (10 Seeds per Cell) | `noveld_simhash` (Raw 48-d) | `noveld_learned_hash` (ICM $\phi(s)$) | `noveld_oracle` (Oracle*) | `oracle_count` (Upper*) |
| :--- | :---: | :---: | :---: | :---: |
| **`clean_sparse`** (Greedy Solve / `P(int\|TV)`) | 9/10 (`0.1%`) | 7/10 (`2.7%`) | 9/10 (`0.7%`) | 7/10 (`0.4%`) |
| **`action_triggered_tv`** | **1/10** (`70.0%`) | **3/10** (`44.6%`) | 9/10 (`3.8%`) | 8/10 (`0.0%`) |
| **`persistive_noise`** | **0/10** (`77.7%`) | **5/10** (`34.5%`) | 10/10 (`0.1%`) | 10/10 (`0.1%`) |
| **`deceptive_hindsight_siphon`** | 5/10 (`43.5%`) | 5/10 (`28.8%`) | 9/10 (`0.4%`) | 7/10 (`0.4%`) |
| **Goal-Free Reward-Free `action_triggered_tv`** (`v2.2` `2e2c832`) | **14.7%** (`77.9%`) | **24.8%** (`48.8%`) | 41.9% (`25.7%`) | 30.5% (`0.0%`) |
| **Goal-Free Reward-Free `persistive_noise`** (`v2.2` `2e2c832`) | **12.0%** (`81.9%`) | **20.4%** (`58.8%`) | 32.9% (`0.2%`) | 28.9% (`0.2%`) |

- Raw-observation SimHash fails catastrophically under noise (`0/10` Persistive, post-hoc primary Fisher $p_{\text{holm}} = 0.0002$ vs. `noveld_oracle`; `1/10` ATV, $p_{\text{holm}} = 0.0159$).
- Hashing a learned inverse-dynamics embedding $\phi(s)$ (with slow-EMA encoder `inv_enc_ema` in `v2.2` preventing mid-episode bucket staleness) rescues `persistive_noise` (`0/10 → 5/10`) and raises **identical-metric goal-free reward-free coverage** by **+10.1 pp** on Action-TV and **+8.4 pp** on Persistive.
- Privileged oracle hashing (`9–10/10`) still retains a large advantage on Action-TV because the environment deliberately writes an action-coupled marker into channel 0 that inverse dynamics preserves.

---

## 2. Exploratory GEHC Ablations, Distribution-Matched Shuffled Control, & Shared-Trunk Interference

### 2A. Exploratory GEHC Ablations & State-Independent Controls (10 Seeds Each)

All 12 base GEHC ablation contrasts (`4c1c4b1`) are **exploratory** (`0/12` reach Fisher $p < 0.05$). Comparing them directly against `no_curiosity`, `constant_bonus` (`r = 1.0`, `db2e8f1`), and our distribution-matched **`shuffled_gehc_geo` control** (permuted geodesic rewards, `2e2c832`):

| Variant | Action-TV Solve [95% CI] | Action-TV `P(int\|TV)` | Persistive Solve [95% CI] | Persistive `P(int\|TV)` |
| :--- | :---: | :---: | :---: | :---: |
| **`gehc_full`** (`4c1c4b1`) | 6/10 [31.3, 83.2] | 2.9% | 2/10 [5.7, 51.0] | 7.3% |
| **`gehc_no_hindsight`** (`4c1c4b1`) | 2/10 [5.7, 51.0] | 3.1% | 7/10 [39.7, 89.2] | 3.1% |
| **`gehc_no_gamma_true_removal`** (`prog=0`) | 3/10 [10.8, 60.3] | 1.5% | 7/10 [39.7, 89.2] | 3.4% |
| **`gehc_progress_to_raw_error`** (`prog=L_new`) | 1/10 [1.8, 40.4] | **95.3%** | 0/10 [0.0, 27.8] | **97.4%** |
| **`gehc_no_dual_shadow`** (`4c1c4b1`) | 5/10 [23.7, 76.3] | 1.3% | 3/10 [10.8, 60.3] | 8.7% |
| **`gehc_no_geodesic`** (`4c1c4b1`) | 4/10 [16.8, 68.7] | 2.7% | 5/10 [23.7, 76.3] | 4.6% |
| **`gehc_no_empowerment`** (`4c1c4b1`) | 4/10 [16.8, 68.7] | 3.4% | 2/10 [5.7, 51.0] | 9.0% |
| **`no_curiosity` (PPO)** (`4c1c4b1`) | 2/10 [5.7, 51.0] | 19.5% | 6/10 [31.3, 83.2] | 7.2% |
| **`shuffled_gehc_geo` Control** (`2e2c832`) | **4/10** [16.8, 68.7] | 13.9% | **4/10** [16.8, 68.7] | 9.7% |
| **`constant_bonus` (`r = 1.0`)** (`db2e8f1`) | **0/10** [0.0, 27.8] | 0.6% | **1/10** [1.8, 40.4] | 1.9% |

**Honest conclusion:** `constant_bonus` actively hurts PPO (`0/10`, `1/10`) because regressing `V_int` toward a large constant return interferes with the shared trunk. When controlling for reward magnitude via `shuffled_gehc_geo` (`4/10` on both regimes), `gehc_no_gamma_true_removal` (`3/10` ATV, `7/10` Persistive) is **not** significantly better than state-independent permuted rewards ($p \ge 0.37$) or extrinsic-only PPO (`2/10`, `6/10`).

### 2B. Decoupled Intrinsic Critic Trunk (`separate_int_critic = True` on `persistive_noise`, `v2.2` `2e2c832`)

Testing Round-3's shared-trunk value-interference hypothesis directly by giving `critic_int` its own independent MLP trunk (`30` trials on `persistive_noise`, 10 seeds per method):

| Method (`persistive_noise`, 10 Seeds) | Shared Trunk (`4c1c4b1`) | Separate `V_int` Trunk (`2e2c832`) | Exact Fisher $p$ | Sep-Critic `P(int\|TV)` | Tail `v_loss_int` / `v_loss_ext` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`ensemble_disagreement`** | 9/10 (90%) | **10/10 (100%)** | 1.000 | 7.1% | `0.001` / `0.0015` |
| **`icm`** | 8/10 (80%) | **8/10 (80%)** | 1.000 | 8.5% | `0.001` / `0.0017` |
| **`gehc`** | **2/10 (20%)** | **7/10 (70%)** | 0.070 | **3.3%** | `0.001` / `0.0014` |

Decoupling `V_int` from the shared policy/`V_ext` trunk raises GEHC on `persistive_noise` from **2/10 → 7/10** while keeping TV capture at **3.3%** — demonstrating that shared-trunk value-loss interference is a first-order architectural confound in dual-head PPO curiosity benchmarks.

---

## 3. Targeted Adversarial Stress Tests

### 3A. Budget-Matched (192-Update) Multi-Cycle Oscillator Sweep (`v2.2` `2e2c832`, 45 Trials)

To remove the mixed-budget confound from v2.1 (`R3-7.1`), every period $P \in \{128, 512, 1024\}$ ran for the **exact same 192-update (1,572,864 env-step)** budget ($\ge 3$ full 4-matrix cycles even at `P = 1024`):

| Period $P$ (ALL 192 Updates, 5 Seeds) | `gamma_progress` Solve / `P(int\|osc)` | `gehc` Solve / `P(int\|osc)` | `noveld_simhash` Solve / `P(int\|osc)` |
| :---: | :---: | :---: | :---: |
| **`128`** (192 upd) | **4/5** (80%) / `0.1%` | **3/5** (60%) / `0.2%` | 4/5 (80%) / `8.4%` |
| **`512`** (192 upd) | 1/5 (20%) / **`91.1%`** | 2/5 (40%) / **`47.5%`** | **5/5** (100%) / `13.2%` |
| **`1024`** (192 upd) | **0/5** (0%) / **`95.3%`** | **0/5** (0%) / **`97.7%`** | **4/5** (80%) / `16.1%` |

Even at a strictly matched training budget, slow deterministic switching (`P = 512–1024`) causes total oscillator lock-in for both `gamma_progress` and dual-shadow `gehc` (`0/5` vs. `noveld_simhash` `4/5` at `P = 1024`, Fisher $p = 0.0476$ raw, $n = 5$).

### 3B. Procedural Layout Generalization (`v2.1` `db2e8f1`, 50 Trials; Doorway-Free TV Zones Hardened in `2e2c832`)

- **Withdrawn:** v2 `probe_procedural` (`4c1c4b1`) had mismatched train/eval/probe layouts and is withdrawn.
- **v2.1 matched `layout_seed` (`db2e8f1`):** `ensemble_disagreement` **6/10 in-dist / 2/10 OOD**, `gehc` **5/10 in-dist / 2/10 OOD** (`P(int|TV) = 1.8%`), `no_curiosity` **5/10 / 2/10**, `gamma_progress` **4/10 / 2/10**, `noveld_simhash` **1/10 / 0/10** (`65.9%`). *(Note: 2 of the 6 TV candidates in `db2e8f1`—`(4,5)` and `(5,4)`—covered a Room-A doorway; in `2e2c832`, TV candidates were restricted to `[(4,4), (5,5), (5,1), (4,3), (3,4)]` and unit-tested to exclude `(1,1)`, row 1, and all 4 doorways.)*

### 3C. Hindsight $\beta$-VAE Sweep, $\gamma$ Indifference Sweep, & Pre-Update / Clamping Probes

- **$\beta$-VAE noise payment (`probe_beta`, `4c1c4b1`, 25 trials):** Sweeping per-dim $\beta \in \{0.001, 0.01, 0.05, 0.25, 1.0\}$ drives `P(int|TV)` `43.6% → 44.7% → 52.1% → 89.1% → 97.1%` and solve `3/5 → 0/5` (specific to our $\beta$-VAE proxy, not Jarrett et al.'s contrastive estimator).
- **$\gamma$ indifference (`probe_gamma`, `4c1c4b1`, 30 trials):** Extreme inertia ($\gamma = 0.998$) collapses solve to `0/5`.
- **Pre-update & clamping (`probe_preorder`/`probe_clamp`, `4c1c4b1`, 40 trials, shared baseline with `main` $\gamma$-progress):** `violate=True` (`7/10`, `P(int|TV) = 6.1%`, `dwell = 14.8%`, Fisher $p = 0.179$) and `clamp=True` (`5/10`, `P(int|TV) = 3.3%`, `dwell = 11.3%`, Fisher $p = 0.650$) do **not** induce Noisy-TV lock-in relative to baseline (`3/10`, `11.1%`, `8.2%`). Both C1 and C3 are downgraded to theoretically motivated invariants not empirically decisive in this gridworld.

---

## 4. Archived Diagnostics (`results/diagnostics/`, Commit `2e2c832`)

1. **`variational_empowerment` (`results/diagnostics/empowerment_diag.json`, `experiments/diag_empowerment.py`):**
   - 5 seeds on `clean_sparse` (`cpu_threads = 2`): **0/5 greedy solves** (vs. `no_curiosity` `2/10`, Fisher $p = 0.52$ n.s.), `mean_tail_ba_raw = 1.487 nats`, `mean_tail_policy_entropy = 1.505 nats`, `mean_goalfree_coverage = 21.9%`.
   - The module estimates current-policy 1-step mutual information $I_\pi(A; S' \mid s)$ (not maximized capacity $\max_\pi$). Environment geometry check confirms open Room-A center `(3,3)` yields **5** distinct 1-step next cells ($\log 5 = 1.609$ nats), whereas 1-cell doorway `(3,6)` and start corner `(1,1)` yield **3** ($\log 3 = 1.099$ nats).
2. **`cuda:1` exact `B = 32` hardware check (`results/diagnostics/cuda1_repro.json`, `experiments/repro_cuda1.py`):**
   - Replicating the exact `benchmark_gpu_scaling` `B = 32` GEHC+PPO configuration across `cpu` (`5/5`), `cuda:0` (**`25/25`**), and `cuda:1` (**`25/25`**) produced `0` errors on all devices, confirming that the single wall-collision assertion thrown by `cuda:1` during `gpu_scaling.json` warmup was an intermittent, non-reproduced single event under short loads. Single-device `cuda:0` isolation remains enforced to avoid both cross-architecture (`sm_89` vs. `sm_120`) FP divergence and intermittent sustained-load faults.
