<p align="center">
  <img src="assets/logo.jpg" alt="Epistemic Curiosity Lab Logo" width="460" />
</p>

<h1 align="center">Epistemic Curiosity Lab (v2.2)</h1>

<p align="center">
  <strong>Mechanistic Benchmarks, Adversarial Noise Traps, and Honest Empirical Evaluation of Artificial Curiosity in Sparse-Reward RL</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.12+" />
  <img src="https://img.shields.io/badge/PyTorch-2.11%2Bcu128-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch 2.11+cu128" />
  <img src="https://img.shields.io/badge/SymPy-4%2F4%20Identity%20Checks-10B981?style=for-the-badge" alt="4/4 SymPy Identity Checks" />
  <img src="https://img.shields.io/badge/PyTest-33%2F33%20Passing-06B6D4?style=for-the-badge" alt="33/33 PyTests Passing" />
  <img src="https://img.shields.io/badge/Archive-1%2C405%20Single--GPU%20Trials-EC4899?style=for-the-badge" alt="1,405 Single-GPU Trials" />
  <img src="https://img.shields.io/badge/License-MIT-F59E0B?style=for-the-badge" alt="MIT License" />
</p>

---

## Executive Summary

**Epistemic Curiosity Lab** is a single-GPU, PyTorch-vectorized research testbed for studying how intrinsic-motivation mechanisms separate **epistemic uncertainty** (learnable structure in sparse-reward worlds) from **aleatoric traps** (action-coupled Noisy TVs, persistive AR(1) distractors, 4-mode deceptive siphons, and periodic non-stationary oscillators).

Grounded in peer-reviewed intrinsic-motivation literature (cross-checked via the **PaperGraph Intelligence Service (PGIS)** knowledge graph) and hardened across **three rounds of external hostile-referee audits** ([recommendations.md](recommendations.md), [recommendations2.md](recommendations2.md), [recommendations3.md](recommendations3.md)), this repository publishes **1,405 single-GPU trials** (`cuda:0`, NVIDIA GeForce RTX 4080 SUPER, **0 worker errors**):
- **v2 Base Campaign (`4c1c4b1`, 930 trials):** [`results/runs.jsonl.gz`](results/runs.jsonl.gz) (3.6 MB) — primary 10-method × 4-regime sparse-reward matrix, exploratory GEHC ablations, and sensitivity probes.
- **v2.1 Supplement (`db2e8f1`, 160 trials, 160/160 `git_dirty = false`):** [`results/runs_v2_1_supplement.jsonl.gz`](results/runs_v2_1_supplement.jsonl.gz) (815 KB) — fixed matched-`layout_seed` procedural + OOD evaluation, `noveld_learned_hash` sparse-reward runs, slow oscillators, and `constant_bonus`.
- **v2.2 Supplement (`2e2c832`, 315 trials, 315/315 `git_dirty = false`, `cpu_threads = 2`):** [`results/runs_v2_2_supplement.jsonl.gz`](results/runs_v2_2_supplement.jsonl.gz) (2.39 MB) — **100% consistent goal-free (`goal_enabled = False`) reward-free suite across all 11 methods**, distribution-matched `shuffled_gehc_geo` control, decoupled `separate_int_critic = True` trunk test, and **budget-matched (192-update)** multi-cycle oscillator sweep, plus updated committed diagnostics in [`results/diagnostics/`](results/diagnostics/).

### Headline Empirical Findings (Single GPU `cuda:0`, RTX 4080 SUPER)

1. **Episodic NovelD Spectrum — Raw SimHash vs. Learned Inverse-Dynamics Hash vs. Privileged Oracle:**
   - On `clean_sparse`, raw-observation **`NovelD (Raw SimHash)`** (12-bit SimHash over raw 48-dim observations, Tang et al., 2017) matches privileged **`NovelD (Oracle ERIR*)`** (**9/10 vs. 9/10**), but collapses under `action_triggered_tv` (**1/10**, `P(INTERACT | TV) = 70.0%`; designated primary Fisher $p_{\text{holm}} = 0.0159$) and `persistive_noise` (**0/10**, `P(INTERACT | TV) = 77.7%`; $p_{\text{holm}} = 0.0002$).
   - Replacing raw hashing with 12-bit SimHash over a **learned ICM inverse-dynamics embedding $\phi(s)$** (`noveld_learned_hash`, NGU-style filtering with slow-EMA encoder `inv_enc_ema` in v2.2) substantially rescues `persistive_noise` (**0/10 → 5/10** sparse solve, `P(int|TV)` `77.7% → 34.5%`) and raises **goal-free reward-free coverage** on the **exact same `2e2c832` metric** by **+10.1 pp** on Action-TV (`14.7% → 24.8%`) and **+8.4 pp** on Persistive (`12.0% → 20.4%`), though it still trails privileged `noveld_oracle` (**9–10/10**) because the action-coupled TV writes an action-detectable marker into channel 0.

2. **Honest Evaluation of `GEHC` — Avoids Curiosity-Induced TV Traps, Shared-Trunk Interference Discovery, and Budget-Matched Slow-Oscillator Lock-In:**
   - **Behavioral TV capture:** GEHC avoids the TV attraction **induced by other curiosity bonuses** (`action_triggered_tv`: `4.7%` mean / `2.9%` IQM, Mann-Whitney $p_{\text{holm}} = 0.0038$ vs. RND/Raw-SimHash/Ensemble; `deceptive_hindsight_siphon`: `2.3%` mean / `1.8%` IQM, $p_{\text{bh}} \le 0.0451$ vs. all other *curiosity* baselines). However, **GEHC's TV capture is statistically indistinguishable from extrinsic-only PPO (`no_curiosity`)** in every regime (Mann-Whitney BH $p = 0.057$ ATV, $1.000$ persistive, $0.090$ siphon), and **ICM (`2.2%` mean / `1.7%` IQM) significantly beats GEHC (`7.2%` / `7.3%`, BH $p = 0.0096$) on `persistive_noise`**.
   - **Shared-trunk value-loss interference discovery (`v2.2`, `separate_int_critic = True`):** Decoupling `critic_int` into an independent MLP trunk on `persistive_noise` lifted **`gehc` from `2/10` → `7/10`** (Fisher $p = 0.070$, maintaining `P(int|TV) = 3.3%`), while `ensemble_disagreement` moved `9/10 → 10/10` and `icm` stayed `8/10 → 8/10`. This directly demonstrates that **shared-trunk intrinsic value-loss interference**, alongside signed $\gamma$-progress's negative finite-SGD expectation on noise, substantially depressed GEHC's shared-trunk `persistive_noise` solve rate.
   - **Exploratory ablations & distribution-matched shuffled control (`v2.2`):** All 12 base GEHC ablation contrasts are non-significant at $N = 10$ ($p \ge 0.057$). While `constant_bonus` (`r = 1.0`) hurt severely (`0/10` ATV, `1/10` Persistive) due to large uncentered `V_int` regression interference, our distribution-matched **`shuffled_gehc_geo` control** (randomly permuting geodesic rewards across each batch) solves **4/10** on both ATV and Persistive — statistically indistinguishable from `gehc_no_gamma_true_removal` (`3/10` ATV, `7/10` Persistive, $p \ge 0.37$) and `no_curiosity` (`2/10`, `6/10`).
   - **Budget-matched slow-oscillator breakpoint (`v2.2`, 192 updates across all periods):** Eliminating the v2.1 budget confound confirms the slow-oscillator failure mode cleanly at an identical **192-update (1.57M-step)** budget: at `P = 128`, `gamma_progress` (`4/5`, `0.1%` capture) and `gehc` (`3/5`, `0.2%`) solve the maze cleanly; at `P = 512`, capture jumps to `91.1%` and `47.5%`; at `P = 1024`, both suffer **total lock-in** (`0/5` solves, `95.3%` / `97.7%` capture), whereas `noveld_simhash` solves **4/5** (`16.1%`, exact Fisher $p = 0.0476$ raw, $n = 5$).

3. **Goal-Free Reward-Free Exploration, Procedural Generalization, & Archived Diagnostics:**
   - **Goal-free reward-free exploration (`v2.2`, `goal_enabled = False` across all 11 methods):** On a single unconfounded 200-step goal-free metric, `icm` (`36.8%` / `36.9%`), `hindsight_bvae_proxy` (`35.2%` / `36.5%`), and `ensemble_disagreement` (`35.3%` / `28.9%`) lead observation-only coverage (above `no_curiosity` random walk `31.8%` / `31.7%`), while `gamma_progress` (`21.0%` / `22.1%`) and `gehc` (`21.0%` / `21.6%`) remain below random walk due to signed-LP conservatism (`H = 1.62–2.29 nats` vs. `3.17 nats`).
   - **Fixed procedural layouts (`v2.1`, `db2e8f1`):** Matching `layout_seed` across train, warmup, probe, and in-distribution eval shows in-distribution procedural solves match fixed-map performance (`ensemble` `6/10`, `gehc` `5/10` with `P(int|TV) = 1.8%`), while zero-shot OOD transfer drops to `2/10` across methods. *(Doorway-free TV candidates were further hardened and unit-tested in `2e2c832`.)*
   - **Archived diagnostics (`results/diagnostics/`):** [diag_empowerment.py](experiments/diag_empowerment.py) logs `variational_empowerment` on `clean_sparse` (`0/5` solves vs. `no_curiosity` `2/10`, Fisher $p = 0.52$ n.s.; `ba_raw = 1.487`, `ent = 1.505`, `goalfree_cov = 21.9%`, evaluating current-policy $I_\pi(A; S' \mid s)$ where open Room-A center has 5 distinct 1-step next cells = $\log 5 = 1.609$ nats vs. 3 at doorways/corners = $\log 3 = 1.099$ nats). [repro_cuda1.py](experiments/repro_cuda1.py) passed **`25/25`** on both `cuda:0` and `cuda:1` for the exact `B = 32` scaling configuration, confirming `cuda:1`'s single wall-collision assertion during scaling warmup was an intermittent non-reproduced event under short loads.

---

## Architecture & Mechanism Taxonomy

### GEHC v2 Architecture (Prior-Denoised Hindsight-Progress + Exact Fisher-Rao)

![GEHC v2 Architecture](diagrams/architecture_gehc.png)

### PGIS Curiosity Mechanism Taxonomy & Epistemic Boundaries

![PGIS Mechanism Taxonomy](diagrams/pgis_mechanism_taxonomy.png)

---

## Primary Benchmark Results (Single GPU `cuda:0`, 10 Seeds per Cell)

All primary sparse-reward results report per-seed **held-out greedy solve rate** (deterministic argmax binary indicator with Wilson 95% CIs; continuous `eval_stoch_success_rate` IQMs and right-censored Kaplan-Meier time-to-solve are in [`results/aggregated_summary.json`](results/aggregated_summary.json)) and **behavioral TV capture** `P(INTERACT | TV zone)` (uniform chance = `20.0%`). Methods marked `*` use privileged ground-truth `(cell_id, has_key)` state counts.

### Table 1: Sparse-Reward Held-Out Greedy Solve Rates (% [Wilson 95% CI]) & Behavioral `P(INTERACT | TV)` IQM

| Method (Archive SHA) | Params | Clean Sparse | Action-Triggered TV (`P(int\|TV)`) | Persistive AR(1) Noise (`P(int\|TV)`) | Hindsight Siphon (`P(int\|TV)`) |
| :--- | ---: | :---: | :---: | :---: | :---: |
| **No Curiosity (PPO)** (`4c1c4b1`) | 0 | 20% [5.7, 51.0] | 20% [5.7, 51.0] (`19.5%`) | 60% [31.3, 83.2] (`7.2%`) | 30% [10.8, 60.3] (`12.8%`) |
| **ICM (+ `obs_rms`)** (`4c1c4b1`) | 62,661 | 90% [59.6, 98.2] | **60%** [31.3, 83.2] (`15.9%`) | 80% [49.0, 94.3] (**`1.7%`**) | **80%** [49.0, 94.3] (`18.6%`) |
| **RND** (Burda et al., 2019) (`4c1c4b1`) | 31,040 | 80% [49.0, 94.3] | 30% [10.8, 60.3] (`59.4%`) | 60% [31.3, 83.2] (`41.5%`) | 50% [23.7, 76.3] (`25.6%`) |
| **NovelD (Raw SimHash)** (`4c1c4b1`) | 31,040 | 90% [59.6, 98.2] | 10% [1.8, 40.4] (`70.0%`) | 0% [0.0, 27.8] (`77.7%`) | 50% [23.7, 76.3] (`43.5%`) |
| **NovelD (Learned Inv-Hash)** (`db2e8f1`) | 62,213 | 70% [39.7, 89.2] | 30% [10.8, 60.3] (`44.6%`) | 50% [23.7, 76.3] (`34.5%`) | 50% [23.7, 76.3] (`28.8%`) |
| **NovelD (Oracle ERIR*)** (`4c1c4b1`) | 31,040 | 90% [59.6, 98.2] | 90% [59.6, 98.2] (`3.8%`) | 100% [72.2, 100.0] (`0.1%`) | 90% [59.6, 98.2] (`0.4%`) |
| **Oracle `1/√N` (Upper*)** (`4c1c4b1`) | 0 | 70% [39.7, 89.2] | 80% [49.0, 94.3] (`0.0%`) | 100% [72.2, 100.0] (`0.1%`) | 70% [39.7, 89.2] (`0.4%`) |
| **Ensemble Disagreement** (`4c1c4b1`) | 150,640 | **100%** [72.2, 100.0] | **60%** [31.3, 83.2] (`39.2%`) | **90%** [59.6, 98.2] (`5.7%`) | 50% [23.7, 76.3] (`37.6%`) |
| **$\gamma$-Progress (Signed)** (`4c1c4b1`) | 30,128 | 50% [23.7, 76.3] | 30% [10.8, 60.3] (`11.1%`) | 50% [23.7, 76.3] (`6.9%`) | 10% [1.8, 40.4] (`7.1%`) |
| **Hindsight $\beta$-VAE Proxy** (`4c1c4b1`) | 66,384 | 90% [59.6, 98.2] | 30% [10.8, 60.3] (`42.7%`) | 20% [5.7, 51.0] (`54.7%`) | 50% [23.7, 76.3] (`39.1%`) |
| **GEHC (Prior-Denoised)** (`4c1c4b1`) | 120,410 | 50% [23.7, 76.3] | **60%** [31.3, 83.2] (**`2.9%`**) | 20% [5.7, 51.0] (`7.3%`) | 40% [16.8, 68.7] (**`1.8%`**) |
| **GEHC + Sep. `V_int` Critic** (`2e2c832`) | 120,410 | — | — | **70%** [39.7, 89.2] (`3.3%`) | — |
| **Shuffled GEHC Geo Control** (`2e2c832`) | 120,410 | — | 40% [16.8, 68.7] (`13.9%`) | 40% [16.8, 68.7] (`9.7%`) | — |
| **Constant Bonus (`r = 1`)** (`db2e8f1`) | 0 | — | 0% [0.0, 27.8] (`0.6%`) | 10% [1.8, 40.4] (`1.9%`) | — |

### Table 2: Pure Goal-Free Reward-Free Exploration (`v2.2` `2e2c832`, ALL 11 Methods on Identical `ext_coef = 0.0`, `goal_enabled = False` Metric, 10 Seeds)

| Method (All `2e2c832`, `git_dirty = false`) | Action-TV Goal-Free Cov IQM [95% CI] | Action-TV Entropy (nats) | Action-TV `P(int\|TV)` ↓ | Persistive Goal-Free Cov IQM [95% CI] | Persistive Entropy (nats) | Persistive `P(int\|TV)` ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **No Curiosity (Random Walk)** | 31.8% [31.2, 32.4] | 3.17 | 19.9% | 31.7% [31.1, 32.5] | 3.17 | 19.9% |
| **ICM (+ `obs_rms`)** | **36.8%** [32.7, 40.5] | 3.00 | 46.9% | **36.9%** [33.4, 40.1] | 3.08 | 11.3% |
| **RND** | 27.2% [17.7, 35.0] | 2.71 | 68.4% | 10.6% [9.3, 17.8] | 1.78 | 84.3% |
| **NovelD (Raw SimHash)** | 14.7% [13.0, 21.5] | 2.08 | 77.9% | 12.0% [10.1, 15.3] | 1.86 | 81.9% |
| **NovelD (Learned Inv-Hash, EMA)** | 24.8% [21.5, 28.5] | 2.59 | 48.8% | 20.4% [16.1, 30.1] | 2.40 | 58.8% |
| **NovelD (Oracle ERIR*)** | 41.9% [38.0, 48.7] | 2.37 | 25.7% | 32.9% [30.9, 34.9] | 1.42 | 0.2% |
| **Oracle `1/√N` (Upper*)** | 30.5% [25.8, 37.4] | 1.15 | 0.0% | 28.9% [26.5, 31.9] | 1.19 | 0.2% |
| **Ensemble Disagreement** | 35.3% [29.3, 40.9] | 3.09 | 49.3% | 28.9% [20.5, 33.9] | 2.85 | 57.5% |
| **$\gamma$-Progress (Signed)** | 21.0% [18.3, 24.1] | 2.03 | 24.2% | 22.1% [17.2, 28.3] | 2.29 | 6.8% |
| **Hindsight $\beta$-VAE Proxy** | 35.2% [29.5, 41.2] | 3.06 | 41.1% | 36.5% [27.8, 39.9] | 3.14 | 62.6% |
| **GEHC (Prior-Denoised)** | 21.0% [16.6, 23.8] | 1.62 | **8.8%** | 21.6% [19.9, 24.7] | 2.23 | **3.3%** |

### Designated Primary Fisher Family (Post Hoc, 16 Contrasts) & Behavioral TV Mann-Whitney Tests

- **Designated primary Fisher family (post hoc; 4 regimes × `{GEHC vs No-Curiosity, GEHC vs γ-Progress, GEHC vs Ensemble, Raw-SimHash vs Oracle NovelD}`):**
  - `action_triggered_tv`: `noveld_oracle` (9/10) > `noveld_simhash` (1/10), $p_{\text{raw}} = 0.0011$, **$p_{\text{holm}} = 0.0159$**, $p_{\text{bh}} = 0.0088$.
  - `persistive_noise`: `noveld_oracle` (10/10) > `noveld_simhash` (0/10), $p_{\text{raw}} = 1.08 \times 10^{-5}$, **$p_{\text{holm}} = 0.0002$**, $p_{\text{bh}} = 0.0002$.
  - `persistive_noise`: `ensemble_disagreement` (9/10) > `gehc` (2/10), $p_{\text{raw}} = 0.0055$, $p_{\text{holm}} = 0.0767$, **$p_{\text{bh}} = 0.0292$**.
  - All `GEHC vs no_curiosity` and `GEHC vs γ-Progress` solve-rate contrasts are non-significant ($p_{\text{raw}} \ge 0.170$).
- **Mann-Whitney U tests on `P(INTERACT | TV)` (GEHC vs. observation-only methods, 21 tests):**
  - `action_triggered_tv`: GEHC (`4.7%`) < RND (`56.0%`), Raw-SimHash (`68.0%`), Ensemble (`38.1%`) ($p_{\text{holm}} = 0.0038$) and Hindsight proxy (`40.2%`, $p_{\text{holm}} = 0.0396$); vs. `no_curiosity` (`18.5%`, BH $p = 0.0565$ n.s.), ICM (`19.2%`, BH $p = 0.0565$ n.s.), and $\gamma$-Progress (`14.5%`, BH $p = 0.129$ n.s.).
  - `persistive_noise`: **ICM (`2.2%`) < GEHC (`7.2%`, BH $p = 0.0096$)**; GEHC ≈ `no_curiosity` (`7.9%`, BH $p = 1.000$); GEHC < Raw-SimHash (`77.7%`) and Hindsight proxy (`51.3%`) ($p_{\text{holm}} = 0.0038$).
  - `deceptive_hindsight_siphon`: GEHC (`2.3%`) < Raw-SimHash (`40.5%`), Ensemble (`37.4%`) ($p_{\text{holm}} = 0.0038$), Hindsight proxy (`37.1%`, $p_{\text{holm}} = 0.0396$), ICM (`20.9%`, BH $p = 0.0403$), and $\gamma$-Progress (`12.7%`, BH $p = 0.0451$); vs. `no_curiosity` (`12.3%`, BH $p = 0.0896$ n.s.).

---

## Visual Diagnostics

### 1. Greedy Solve Rates (Wilson 95% CI) & Goal-Free Reward-Free Exploration (`v2.2`, All 11 Methods)

![Solve Rate and Goal-Free Reward-Free Exploration](diagrams/coverage_across_regimes.png)

### 2. Adversarial Vulnerability Matrix (Solve Rate, Behavioral `P(INTERACT|TV)`, Eval Coverage)

![Adversarial Vulnerability Heatmap](diagrams/adversarial_vulnerability_heatmap.png)

### 3. $\gamma$-Progress Invariant Probes & Fixed v2.1 Procedural Generalization (In-Dist vs. Zero-Shot OOD)

![Epistemic Separation and Procedural Generalization](diagrams/epistemic_aleatoric_separation.png)

### 4. Exploratory GEHC Ablations + Shuffled/Const Controls, $\gamma$/$\beta$ Sweeps, & Budget-Matched 192-Update Oscillator (`v2.2`)

![Ablations and Red-Team Sweeps](diagrams/ablation_and_redteam_sweeps.png)

### 5. Vectorized Hardware Throughput Scaling (Warmup + 3 Reps) & Exact Fisher-Rao Geometry

![GPU Scaling and SymPy Geometry](diagrams/gpu_scaling_and_sympy.png)

---

## Audit Remediation Status (Rounds 1, 2, & 3 — Honest Per-Item Accounting)

| Audit Item | Status | Exact Disposition |
| :--- | :---: | :--- |
| **Single-GPU `cuda:0` isolation & thread-pinned determinism** (R1.1, R1.3, R3-1.1) | ✅ Resolved | 1,405/1,405 trials on `cuda:0`; bit-identical given device **and** `cpu_threads = 2` (pinned inside `run_experiment()` in `2e2c832`) |
| **Exact Fisher-Rao `4*asin(0.5*||sqrt(p)-sqrt(q)||)`** (R2.1) | ✅ Resolved | Verified symbolically (Check 3) and across 1,000 random interior simplex pairs |
| **GEHC white-noise autoencoding leak** (R2.3, R5.11, R2-5.1) | ✅ Resolved | Fixed via 25% prior-zero dropout + `z = 0` scoring; tested on full GEHC & geodesic-only |
| **Procedural `layout_seed`, doorway-free TV zones, & probe triggers** (R2-1.1, R2-2.1, R3-6.1) | ✅ Resolved | Matched `layout_seed` + OOD rerun (`db2e8f1`); doorway-free TV candidates enforced & unit-tested in `2e2c832` |
| **Goal-free reward-free exploration across all 11 methods** (R2-3.1, R3-2.1, R3-3.1) | ✅ Resolved in v2.2 | `goal_enabled = False` implemented & tested (`2e2c832`); all 11 methods re-run cleanly on the identical metric (220 trials) |
| **Source-only content-hashed provenance & worker re-queue** (R2-4.1, R2-14.1/2) | ✅ Resolved | 475/475 v2.1 + v2.2 trials `git_dirty = false`; `4c1c4b1` output-induced `git_dirty: true` explained in `results/README.md` |
| **Budget-matched slow multi-cycle oscillators (`192` upd)** (R3.9, R2-9.1, R3-7.1) | ✅ Resolved in v2.2 | Common 192-update sweep across `P ∈ {128, 512, 1024}` confirms EMA lock-in without budget confound (45 trials) |
| **Learned EMA inverse-dynamics NovelD & value-interference controls** (R2-10.1, R3-5.1–3, R3-8.2) | ✅ Resolved in v2.2 | Added `inv_enc_ema`, `shuffled_gehc_geo`, `separate_int_critic=True`, and `v_loss_int`/`v_loss_ext` logging |
| **Archived diagnostics (`empowerment_diag.json`, `cuda1_repro.json`)** (R2-11.1, R3-8.1) | ✅ Resolved | Committed scripts & JSON outputs (exact `B = 32` 25/25 check on `cuda:1`; goal-free empowerment metrics) |
| **Equal random-search tuning budget + fresh held-out seeds (`100+`)** (R4.3, R2-12.2) | ⏳ Open (Future) | Baselines use defaults; GEHC `target_kl`/`prior_dropout` were adjusted after v1 on seeds 0–4 (reused in 0–9) |
| **Normalizer drift on EMA shadows** (R2.5) | ⏳ Open (Future) | Random-policy warmup added, but `obs_rms` still updates online during training |
| **KL-in-reward consistency & contrastive Jarrett invariance critic** (R2.6, R2.10) | ⏳ Open (Future) | `hindsight_bvae_proxy` remains an explicitly labelled $\beta$-VAE proxy rather than InfoNCE |
| **Expiring-positive reducibility probe & centered-reward controls** (R3.7, R2-13.6) | ⏳ Open (Future) | Off-policy probe still labels Rooms C/D permanently positive; reward centering not yet swept |
| **Confirmatory power ($n \approx 30$), period `2048`, & longer budget (`110` updates)** (R2-7.2, R2-13.5) | ⏳ Open (Future) | Primary sparse cells are $n = 10$ at 55 updates; ablations & oscillator ($n = 5$) remain exploratory |

---

## Reproducibility & Quickstart

```bash
git clone https://github.com/danindiana/epistemic-curiosity-lab.git
cd epistemic-curiosity-lab
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev]"

# 1. Verify lint, 4 SymPy identity checks, 33 unit tests, and archive checksums
.venv/bin/ruff check src tests experiments
.venv/bin/python -m epistemic_curiosity.symbolic_verify
.venv/bin/pytest -v
sha256sum results/runs.jsonl.gz results/runs_v2_1_supplement.jsonl.gz results/runs_v2_2_supplement.jsonl.gz

# 2. Re-aggregate statistics & re-render all 7 figures from published archives (~3s)
.venv/bin/python experiments/generate_diagrams.py

# 3. Re-run diagnostics or v2.2/v2.1/v2 campaigns on cuda:0
.venv/bin/python experiments/diag_empowerment.py
.venv/bin/python experiments/repro_cuda1.py
.venv/bin/python experiments/run_v2_2_supplement.py --device cuda:0 --workers 4
```

---

## References

- **Agarwal, R., Schwarzer, M., Castro, P. S., Courville, A., & Bellemare, M. G. (2021).** *Deep Reinforcement Learning at the Edge of the Statistical Precipice.* NeurIPS 2021.
- **Badia, A. P., Sprechmann, P., Vitvitskyi, A., Guo, D., Piot, B., Kapturowski, S., Tieleman, O., Arjovsky, M., Pritzel, A., Bolt, A., & Blundell, C. (2020).** *Never Give Up: Learning Directed Exploration Strategies.* ICLR 2020.
- **Burda, Y., Edwards, H., Storkey, A., & Klimov, O. (2019).** *Exploration by Random Network Distillation.* ICLR 2019. *(PGIS: `concept:rnd`.)*
- **Jarrett, D., Tallec, C., Altché, F., Mesnard, T., Munos, R., & Valko, M. (2023).** *Curiosity in Hindsight: Intrinsic Exploration in Stochastic Environments.* ICML 2023. *(PGIS: `paper:0bf040eca1`, `mech_hindsight_curiosity_invariance`.)*
- **Kim, K., Sano, M., De Freitas, J., Haber, N., & Yamins, D. (2020).** *Active World Model Learning with Progress Curiosity.* ICML 2020 / ICLR 2020 BAICS Workshop. *(PGIS: `BAICS_16.pdf`, `mech_learning_progress_gamma`.)*
- **Mohamed, S., & Rezende, D. J. (2015).** *Variational Information Maximisation for Intrinsically Motivated Reinforcement Learning.* NeurIPS 2015. *(PGIS: `mech_variational_empowerment`.)*
- **Pathak, D., Agrawal, P., Efros, A. A., & Darrell, T. (2017).** *Curiosity-driven Exploration by Self-supervised Prediction.* ICML 2017. *(PGIS: `concept:icm`.)*
- **Pathak, D., Gandhi, D., & Gupta, A. (2019).** *Self-Supervised Exploration via Disagreement.* ICML 2019.
- **Tang, H., Houthooft, R., Foote, D., Stooke, A., Chen, X., Duan, Y., Schulman, J., De Turck, F., & Abbeel, P. (2017).** *#Exploration: A Study of Count-Based Exploration for Deep Reinforcement Learning.* NeurIPS 2017.
- **Zhang, T., Xu, H., Wang, X., Wu, Y., Keutzer, K., Gonzalez, J. E., & Tian, Y. (2021).** *NovelD: A Simple yet Effective Exploration Criterion.* NeurIPS 2021.

---

*Research scope note: All empirical results come from a synthetic 13×13 vectorized sparse-reward gridworld on a single local workstation (`calisota`, RTX 4080 SUPER, `cpu_threads = 2`). Conclusions apply specifically to this environment family and hyperparameter budget and should not be over-generalized without fresh held-out seeds and pixel-based benchmarks.*
