<p align="center">
  <img src="assets/logo.jpg" alt="Epistemic Curiosity Lab Logo" width="460" />
</p>

<h1 align="center">Epistemic Curiosity Lab (v2.4)</h1>

<p align="center">
  <strong>Mechanistic Benchmarks, Adversarial Noise Traps, and Pre-Registered Multi-Init Evaluation of Artificial Curiosity in Sparse-Reward RL</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.12+" />
  <img src="https://img.shields.io/badge/PyTorch-2.11%2Bcu128-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch 2.11+cu128" />
  <img src="https://img.shields.io/badge/SymPy-4%2F4%20Identity%20Checks-10B981?style=for-the-badge" alt="4/4 SymPy Identity Checks" />
  <img src="https://img.shields.io/badge/PyTest-34%2F34%20Passing-06B6D4?style=for-the-badge" alt="34/34 PyTests Passing" />
  <img src="https://img.shields.io/badge/Archive-2%2C075%20Single--GPU%20Trials-EC4899?style=for-the-badge" alt="2,075 Single-GPU Trials" />
  <img src="https://img.shields.io/badge/License-MIT-F59E0B?style=for-the-badge" alt="MIT License" />
</p>

---

## Executive Summary

**Epistemic Curiosity Lab** is a single-GPU, PyTorch-vectorized research testbed for studying how intrinsic-motivation mechanisms separate **epistemic uncertainty** (learnable structure in sparse-reward worlds) from **aleatoric traps** (action-coupled Noisy TVs, persistive AR(1) distractors, 4-mode deceptive siphons, and periodic non-stationary oscillators).

Grounded in peer-reviewed intrinsic-motivation literature (cross-checked via the **PaperGraph Intelligence Service (PGIS)** knowledge graph) and hardened across **seven rounds of external hostile-referee audits** ([recommendations.md](recommendations.md) through [recommendations7.md](recommendations7.md)), this repository publishes **2,075 single-GPU trials** (`cuda:0`, NVIDIA GeForce RTX 4080 SUPER, **0 worker errors**):
- **v2.4 In-Repo Pre-Registered Mechanistic Action-TV Study (`b66e336`, 90 trials, 90/90 `git_dirty = false`, `cpu_threads = 2`):** [`results/runs_v2_4_mechanistic.jsonl.gz`](results/runs_v2_4_mechanistic.jsonl.gz) (986 KB) — same-commit $N = 30$/arm comparison (`gehc_full` vs. `gehc_geodesic_only` vs. `shuffled_gehc_geo`, fresh env seeds `200..214` × 2 weight-only `init_seed` offsets `3000`, `4000` with CUDA RNG fork-isolation fixed at `b66e336`), plus per-update on-policy `tv_trig_raw_int_mean` vs. `nontv_raw_int_mean` logging.
- **v2.3 In-Repo Pre-Registered Confirmatory & Reset-Free Reward-Free Suite (`f65ea5b`, 580 trials, 580/580 `git_dirty = false`, `cpu_threads = 2`):** [`results/runs_v2_3_confirmatory.jsonl.gz`](results/runs_v2_3_confirmatory.jsonl.gz) (3.7 MB) — **360 fresh-seed confirmatory trials** ($N = 30$/cell: 15 fresh env seeds `100..114` × 2 init+sampling offsets `1000`, `2000`; contrasts committed at `f65ea5b` 2026-12-29 18:25 CST before data collection finished at 19:37 CST) + **220 truly reset-free, goal-free reward-free trials** (`ext_coef = 0.0`, `goal_enabled = False` during *both* training and evaluation across all 11 methods, 0 training goals).
- **v2 Base Exploratory Archive (`4c1c4b1`, 930 trials)**, **v2.1 Supplement (`db2e8f1`, 160 trials)**, **v2.2 Supplement (`2e2c832`, 315 trials)**, and committed diagnostic archives in [`results/diagnostics/`](results/diagnostics/).

### Pre-Registered Confirmatory Findings (`v2.3` `f65ea5b`, $N = 30$/Cell, Fresh Seeds `100..114` × 2 Init+Sampling Offsets)

*(Family structure: in-repo pre-registered at `f65ea5b` as two 10-contrast families — Fisher exact on `solved_greedy` and Mann-Whitney U on `tail_p_interact_given_tv` — each Holm-Bonferroni corrected separately. Applying a joint 20-test Holm correction leaves every confirmed conclusion below unchanged. Paired env-seed concordance across the 180 `(regime, method, env_seed)` pairs is `129/180 = 0.717` vs. `0.728` expected under independence, permutation $p = 0.71$, confirming the $N = 30$ trials behave as effectively independent.)*

1. **Raw-Observation SimHash NovelD Collapses Under Noise While Privileged Oracle ERIR Solves Nearly Every Seed:**
   - On `action_triggered_tv` ($N = 30$): `noveld_simhash` solves **6/30 (20.0% [9.5, 37.3])** (`P(int|TV) = 67.3%`, dwell `77.2%`, trigger `55.0%`) vs. `noveld_oracle*` **29/30 (96.7% [83.3, 99.4])** (`1.7%`; Fisher **$p_{\text{holm}} < 10^{-5}$**, Mann-Whitney **$p_{\text{holm}} < 10^{-5}$**).
   - On `persistive_noise` ($N = 30$): `noveld_simhash` solves **1/30 (3.3% [0.6, 16.7])** (`80.1%`, dwell `87.5%`, trigger `70.5%`) vs. `noveld_oracle*` **30/30 (100.0% [88.6, 100.0])** (`0.1%`; **$p_{\text{holm}} < 10^{-5}$**).
   - Hashing a learned inverse-dynamics embedding (`noveld_learned_hash`, exploratory `db2e8f1`/`2e2c832`) substantially mitigates raw-obs hash shattering (`persistive_noise` `0/10 → 5/10` sparse; true goal-free reward-free coverage `+10.3 pp` ATV and `+7.3 pp` Persistive over raw SimHash in `f65ea5b`).

2. **Confirmatory Verdict on `GEHC` — Suppressed `INTERACT` Inside the Action-TV Zone (Dwell Unchanged), Zero Solve-Rate Advantage Over Plain PPO, Outperformed by `Ensemble Disagreement` (Both Regimes) and `ICM` (on Action-TV):**
   - **Action-Triggered TV ($N = 30$):** GEHC suppresses `INTERACT` inside the TV zone **even below extrinsic-only PPO (`no_curiosity`)** — `P(int|TV)` `4.1%` mean (`2.2%` IQM) vs. `no_curiosity` `14.1%` (Mann-Whitney **$p_{\text{holm}} = 0.00055$**; trigger rate `0.78%` vs. `2.65%`, $p_{\text{raw}} = 0.0008$), vs. `ensemble_disagreement` `39.6%` (**$p_{\text{holm}} < 10^{-5}$**), and vs. `icm` `12.0%` ($p_{\text{bh}} = 0.0451$). **Importantly, TV-zone dwell is unchanged** (`13.7%` vs. `15.9%`, MW $p = 0.21$) — this is `INTERACT` suppression inside the zone, not spatial repulsion. The effect survives within-solve-status stratification (rank-perm $p < 5 \times 10^{-5}$). **However**, on sparse-reward solve rate, GEHC (**13/30 = 43.3% [27.4, 60.8]**, `i1000=6/15`, `i2000=7/15`) does **not** beat `no_curiosity` (**9/30 = 30.0%**, $p_{\text{raw}} = 0.422$) and loses decisively to **`ensemble_disagreement` (27/30 = 90.0%, $p_{\text{holm}} = 0.00150$)** and **`icm` (25/30 = 83.3%, $p_{\text{holm}} = 0.01233$)**.
   - **Persistive AR(1) Noise ($N = 30$):** GEHC solves **16/30 (53.3% [36.1, 69.8])** (`i1000 = 8/15`, `i2000 = 8/15`, consistent with chance relative to v2's `2/10`, Fisher $p = 0.082$ on different seeds and pre-`init_seed` code). GEHC still fails to beat `no_curiosity` (**19/30 = 63.3%**, $p = 0.601$), loses decisively to **`ensemble_disagreement` (29/30 = 96.7%, $p_{\text{holm}} = 0.00119$)**, and is statistically indistinguishable from **`icm` (21/30 = 70.0%, $p_{\text{holm}} = 0.86$)**. Unstratified `persistive_noise` `P(int|TV)` is null for `gehc` (`4.8%`) vs. `no_curiosity` (`8.5%`, $p_{\text{holm}} = 0.72$) and `icm` (`4.0%`, $p_{\text{raw}} = 0.819$), though exploratory solve-status stratification uncovers a post-treatment difference vs. `no_curiosity` ($p = 0.0014$, see `ADVERSARIAL_ANALYSIS.md`).
   - **Withdrawal of v2.2 shared-trunk interference claim (`R5-1.1`):** Round 5's sham control (`8/10` with an unused `trunk_int`), Round 6's v2.3 CUDA-stream sham (`4/10`), and our diagnostic ([init_and_scaler_diag.json](results/diagnostics/init_and_scaler_diag.json): `2/10` shared vs. `6/10` separate, Fisher $p = 0.170$ n.s.) prove v2.2's `2/10 → 7/10` jump was an RNG-stream artifact, not shared-trunk value interference. That claim is formally withdrawn.

3. **v2.4 In-Repo Pre-Registered Mechanistic Action-TV Study (`b66e336`, $N = 30$/Arm, Fresh Seeds `200..214` × 2 Weight-Only `init_seed` Offsets):**
   - To test whether the state-dependent Fisher-Rao geodesic term drives GEHC's confirmed ATV `INTERACT` suppression (`R7-2.1`), we committed 3 contrasts (`MECHANISTIC_CONTRASTS` in `campaign.py`) at `b66e336` (2026-12-30 00:15 CST) before running 90 clean trials on `action_triggered_tv` (`gehc_full`, `gehc_geodesic_only`, `shuffled_gehc_geo`, primary endpoint `tail_p_interact_given_tv`).
   - **Pre-registered unstratified primary endpoint is directional but NULL at $\alpha = 0.05$:** `gehc_full` solves **13/30 (43.3%)** (exact independent replication of v2.3's `13/30`!) with `P(int|TV) = 3.80%` (`1.47%` IQM); `gehc_geodesic_only` solves **12/30 (40.0%)** with `4.99%` (`1.70%` IQM); `shuffled_gehc_geo` solves **16/30 (53.3%)** with `9.20%` (`6.40%` IQM). Pre-registered MW-U contrasts: `gehc_geodesic_only` vs. `shuffled_gehc_geo` $p_{\text{raw}} = 0.126$ (**$p_{\text{holm}} = 0.252$**, n.s.); `gehc_full` vs. `shuffled_gehc_geo` $p_{\text{raw}} = 0.068$ (**$p_{\text{holm}} = 0.204$**, n.s.); `gehc_full` vs. `gehc_geodesic_only` $p_{\text{raw}} = 0.610$. Secondary solve Fisher tests are all n.s. ($p_{\text{raw}} \ge 0.438$, $p_{\text{holm}} = 1.0$).
   - **Why unstratified was null + direct on-policy reward telemetry (`R7-5.3`):** Because `shuffled_gehc_geo` solved slightly more seeds (`16/30` vs. `12/30` / `13/30`) and solvers rarely interact with the TV, exploratory within-solve-status stratification (post-treatment caveat) shows `gehc_geodesic_only` (`1.10%` solved / `7.58%` unsolved) and `gehc_full` (`0.14%` / `6.59%`) both sit well below `shuffled_gehc_geo` (`2.51%` / `16.85%`; rank-perm $p = 0.0022$ and $p = 0.0011$; `gehc_full` vs. `gehc_geodesic_only` $p = 0.997$). Simultaneously, on-policy reward logging reveals two distinct signals: in `gehc_full`, the unclamped signed progress term makes tail TV-trigger rewards **strictly negative / aversive (`-0.0240` vs. `+0.0210` non-TV)**, while in `gehc_geodesic_only`, TV triggers earn **28% less geodesic reward than non-TV transitions (`+0.00622` vs. `+0.00864`)**, a gap largely washed out by batch shuffling (`+0.00725` vs. `+0.00817`). A clean confound-free confirmatory test remains reward-free `P(int|zone)` (`R7-4.2`).

4. **True Reset-Free Reward-Free Exploration (`f65ea5b`, `goal_enabled = False` in Train & Eval, 0 Training Goals, Exploratory $n = 10$):**
   - Disabling `goal_enabled` during *training* eliminates the implicit goal-reset reward discovered in Round 4 (`train_goals = 0` for all 11 methods). Once goal resets are removed, privileged `oracle_count*` (**71.4% / 71.5%**, `H = 4.12 / 4.09 nats`) and `noveld_oracle*` (**63.4% / 75.3%**, `H = 3.83 / 4.15 nats`) act as genuine exploration upper bounds.
   - Among observation-only methods, `ensemble_disagreement` (**40.2%** ATV) and `icm` (**36.7%** Persistive) lead spatial coverage, while `gamma_progress` (**23.7% / 23.9%**) and `gehc` (**18.8% / 21.3%**, `H = 1.46 / 2.30 nats`) remain well below uniform random walk (`no_curiosity` **31.7%**, `H = 3.17 nats`).

5. **Exploratory Failure Boundaries & Controls (Rounds 1–7):**
   - **Budget-matched slow oscillator lock-in (`v2.2`, 192 updates across `P ∈ {128, 512, 1024}`, $n = 5$ exploratory):** At an identical 1.57M-step budget, both `gamma_progress` (`4/5 → 0/5`, `0.1% → 95.3%` capture) and `gehc` (`3/5 → 0/5`, `0.2% → 97.7%`) suffer complete slow-oscillator lock-in at `P = 1024`, whereas `noveld_simhash` solves `4/5` (`16.1%`, Fisher $p = 0.0476$ raw).
   - **Shuffled geodesic & `constant_bonus` controls:** For sparse-reward *solving*, there is no evidence that the geodesic term's state dependence helps (`v2.4` $N = 30$: `gehc_geodesic_only` `12/30` vs. `shuffled_gehc_geo` `16/30`, Fisher $p = 0.438$); for ATV `INTERACT` suppression, pre-registered unstratified MW-U is null ($p_{\text{holm}} = 0.252$) while exploratory solve-stratified evidence and on-policy reward logs point toward a real TV-vs-nonTV signal. On `constant_bonus` (`0/5` shared, `1/5` separate), direct telemetry ([init_and_scaler_diag.json](results/diagnostics/init_and_scaler_diag.json)) refutes both shared-trunk interference and `RunningReturnScaler` $\sigma \to 0$ collapse (`mean_scaler_std = 12.21`, `scaled_abs = 0.082`), leaving the harm mechanism **unidentified**.

---

## Architecture & Mechanism Taxonomy

![GEHC v2 Architecture](diagrams/architecture_gehc.png)

![PGIS Mechanism Taxonomy](diagrams/pgis_mechanism_taxonomy.png)

---

## Pre-Registered Confirmatory Results (`v2.3` `f65ea5b` & `v2.4` `b66e336`)

### Table 1: v2.3 Confirmatory Sparse-Reward Solve Rates ($N = 30$, Wilson 95% CI, Init+Sampling Splits), Failure Breakdown, & TV Metrics (`f65ea5b`)

*(Unsolved runs are split as `0-goal / ≥1-goal`: never reached goal vs. reached goal at least once but failed to learn it. In `f65ea5b`, `i1000 / i2000` controlled both weight init and policy-sampling CUDA RNG; fixed to weight-only in `b66e336`.)*

| Method (`f65ea5b`, `git_dirty=false`) | ATV Solve ($N=30$) [95% CI] | `i1000` / `i2000` (Init+Samp) | ATV Unsolved (`0g`/`≥1g`) | ATV `P(int\|TV)` IQM (Mean) | ATV Trig / Dwell | Persistive Solve ($N=30$) [95% CI] | `i1000` / `i2000` (Init+Samp) | Pers Unsolved (`0g`/`≥1g`) | Pers `P(int\|TV)` IQM (Mean) | Pers Trig / Dwell |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **No Curiosity (PPO)** | 9/30 (**30.0%**) [16.7, 47.9] | 6/15 · 3/15 | 21 (`9`/`12`) | 15.2% (`14.1%`) | 2.65% / 15.9% | 19/30 (**63.3%**) [45.5, 78.1] | 10/15 · 9/15 | 11 (`4`/`7`) | 5.6% (`8.5%`) | 1.30% / 14.2% |
| **ICM (+ `obs_rms`)** | 25/30 (**83.3%**) [66.4, 92.7] | 12/15 · 13/15 | 5 (`2`/`3`) | 7.8% (`12.0%`) | 1.60% / 13.9% | 21/30 (**70.0%**) [52.1, 83.3] | 10/15 · 11/15 | 9 (`4`/`5`) | **2.3%** (`4.0%`) | 0.31% / 10.5% |
| **NovelD (Raw SimHash)** | 6/30 (**20.0%**) [9.5, 37.3] | 3/15 · 3/15 | 24 (`11`/`13`) | 71.8% (`67.3%`) | 54.98% / 77.2% | 1/30 (**3.3%**) [0.6, 16.7] | 0/15 · 1/15 | 29 (`7`/`22`) | 80.5% (`80.1%`) | 70.45% / 87.5% |
| **NovelD (Oracle ERIR*)** | 29/30 (**96.7%**) [83.3, 99.4] | 15/15 · 14/15 | 1 (`1`/`0`) | 0.3% (`1.7%`) | 0.25% / 14.8% | 30/30 (**100.0%**) [88.6, 100.0] | 15/15 · 15/15 | 0 (`0`/`0`) | 0.1% (`0.1%`) | 0.02% / 14.9% |
| **Ensemble Disagreement** | 27/30 (**90.0%**) [74.4, 96.5] | 14/15 · 13/15 | 3 (`3`/`0`) | 42.1% (`39.6%`) | 10.65% / 25.2% | 29/30 (**96.7%**) [83.3, 99.4] | 15/15 · 14/15 | 1 (`0`/`1`) | 5.7% (`10.0%`) | 2.11% / 15.3% |
| **GEHC (Prior-Denoised)** | 13/30 (**43.3%**) [27.4, 60.8] | 6/15 · 7/15 | 17 (`8`/`9`) | **2.2%** (**`4.1%`**) | **0.78%** / 13.7% | 16/30 (**53.3%**) [36.1, 69.8] | 8/15 · 8/15 | 14 (`2`/`12`) | 3.5% (`4.8%`) | 0.78% / 15.1% |

### Table 2: v2.3 Pre-Registered Confirmatory Hypothesis Tests (Two 10-Contrast Families, $N = 30$/Arm, Holm-Bonferroni & BH-FDR)

| Regime | Pre-Registered Contrast | Solve Rates | Fisher $p_{\text{raw}}$ | **Fisher $p_{\text{holm}}$** | Mean `P(int\|TV)` | MW-U $p_{\text{raw}}$ | **MW-U $p_{\text{holm}}$** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `action_triggered_tv` | `noveld_simhash` vs `noveld_oracle*` | 6/30 vs 29/30 | `< 1e-5` | **`< 1e-5`** | 67.3% vs 1.7% | `< 1e-5` | **`< 1e-5`** |
| `action_triggered_tv` | `gehc` vs `no_curiosity` | 13/30 vs 9/30 | 0.4220 | 0.8645 (n.s.) | **4.1% vs 14.1%** | 0.00009 | **`0.00055`** |
| `action_triggered_tv` | `gehc` vs `ensemble_disagreement` | 13/30 vs **27/30** | 0.00025 | **`0.00150`** | **4.1% vs 39.6%** | `< 1e-5` | **`< 1e-5`** |
| `action_triggered_tv` | `gehc` vs `icm` | 13/30 vs **25/30** | 0.00278 | **`0.01233`** | **4.1% vs 12.0%** | 0.02709 | 0.1354 (BH `0.0451`) |
| `action_triggered_tv` | `ensemble_disagreement` vs `no_curiosity` | **27/30** vs 9/30 | `< 1e-5` | **`0.00003`** | 39.6% vs 14.1% | `< 1e-5` | **`< 1e-5`** |
| `persistive_noise` | `noveld_simhash` vs `noveld_oracle*` | 1/30 vs 30/30 | `< 1e-5` | **`< 1e-5`** | 80.1% vs 0.1% | `< 1e-5` | **`< 1e-5`** |
| `persistive_noise` | `gehc` vs `no_curiosity` | 16/30 vs 19/30 | 0.6010 | 0.8645 (n.s.) | 4.8% vs 8.5% | 0.2772 | 0.7196 (n.s.) |
| `persistive_noise` | `gehc` vs `ensemble_disagreement` | 16/30 vs **29/30** | 0.00017 | **`0.00119`** | 4.8% vs 10.0% | 0.0468 | 0.1870 (n.s.) |
| `persistive_noise` | `gehc` vs `icm` | 16/30 vs 21/30 | 0.2882 | 0.8645 (n.s.) | 4.8% vs 4.0% | 0.8188 | 0.8188 (n.s.) |
| `persistive_noise` | `ensemble_disagreement` vs `no_curiosity` | **29/30** vs 19/30 | 0.00247 | **`0.01233`** | 10.0% vs 8.5% | 0.2399 | 0.7196 (n.s.) |

### Table 2B: v2.4 In-Repo Pre-Registered Mechanistic Action-TV Study (`b66e336`, $N = 30$/Arm, Fresh Seeds `200..214` × 2 Weight-Only `init_seed` Offsets)

| Arm (`b66e336`, `git_dirty=false`) | Solve ($N=30$) [95% CI] | Unsolved (`0g`/`≥1g`) | `P(int\|TV)` IQM (Mean) | Trig / Dwell | Tail Raw `r_int` (TV / Non-TV) | u1–10 Raw `r_int` (TV / Non-TV) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`gehc_full`** | 13/30 (43.3%) [27.4, 60.8] | 17 (`3`/`14`) | **1.47%** (`3.80%`) | 1.64% / 16.5% | **`-0.0240`** / `+0.0210` | `+0.0769` / `+0.1435` |
| **`gehc_geodesic_only`** | 12/30 (40.0%) [24.6, 57.7] | 18 (`8`/`10`) | 1.70% (`4.99%`) | 2.44% / 13.8% | `+0.00622` / `+0.00864` | `+0.0218` / `+0.0262` |
| **`shuffled_gehc_geo`** | 16/30 (53.3%) [36.1, 69.8] | 14 (`7`/`7`) | 6.40% (`9.20%`) | 2.45% / 16.3% | `+0.00725` / `+0.00817` | `+0.0235` / `+0.0240` |

*Pre-registered 3-contrast primary MW-U (`tail_p_interact_given_tv`): `gehc_geodesic_only` vs `shuffled_gehc_geo` $p_{\text{raw}} = 0.126, p_{\text{holm}} = 0.252$ (n.s.); `gehc_full` vs `shuffled_gehc_geo` $p_{\text{raw}} = 0.068, p_{\text{holm}} = 0.204$ (n.s.); `gehc_full` vs `gehc_geodesic_only` $p_{\text{raw}} = 0.610$ (n.s.). Secondary solve Fisher: all $p_{\text{raw}} \ge 0.438$ ($p_{\text{holm}} = 1.0$). Exploratory within-solve-status rank-perm (post-treatment caveat): `gehc_geodesic_only` vs `shuffled_gehc_geo` $p = 0.0022$; `gehc_full` vs `shuffled_gehc_geo` $p = 0.0011$; `gehc_full` vs `gehc_geodesic_only` $p = 0.997$.*

### Table 3: True Reset-Free Reward-Free Exploration (`v2.3` `f65ea5b`, `ext_coef = 0.0`, `goal_enabled = False` in Train & Eval, 10 Seeds, 0 Training Goals, Exploratory)

| Method (`f65ea5b`, all `train_goals = 0`) | Action-TV Cov IQM [95% CI] | Action-TV `H` (nats) | Action-TV `P(int\|TV)` ↓ | Persistive Cov IQM [95% CI] | Persistive `H` (nats) | Persistive `P(int\|TV)` ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **No Curiosity (Random Walk)** | 31.7% [31.1, 32.5] | 3.17 | 19.9% | 31.7% [31.2, 32.5] | 3.17 | 19.9% |
| **ICM (+ `obs_rms`)** | 33.7% [31.4, 36.6] | 2.84 | 38.5% | **36.7%** [32.6, 40.3] | 3.01 | 7.8% |
| **RND** (Burda et al., 2019) | 26.9% [16.1, 37.1] | 2.71 | 71.0% | 11.1% [9.6, 19.3] | 1.84 | 84.8% |
| **NovelD (Raw SimHash)** | 15.1% [12.5, 22.0] | 2.09 | 78.4% | 12.0% [10.6, 17.5] | 1.85 | 81.2% |
| **NovelD (Learned Inv-Hash, EMA)** | 25.4% [22.3, 29.1] | 2.64 | 48.7% | 19.3% [14.6, 27.4] | 2.31 | 61.7% |
| **NovelD (Oracle ERIR*)** | 63.4% [60.2, 66.0] | 3.83 | 27.5% | **75.3%** [74.0, 77.0] | 4.15 | 0.9% |
| **Oracle `1/√N` (Upper*)** | **71.4%** [70.2, 72.8] | 4.12 | 0.2% | 71.5% [66.8, 74.0] | 4.09 | 0.4% |
| **Ensemble Disagreement** | **40.2%** [31.1, 45.5] | 3.18 | 48.3% | 34.8% [26.3, 39.2] | 3.03 | 53.6% |
| **$\gamma$-Progress (Signed)** | 23.7% [17.5, 28.0] | 2.35 | 23.5% | 23.9% [20.0, 26.7] | 2.25 | 5.1% |
| **Hindsight $\beta$-VAE Proxy** | 35.9% [29.0, 40.9] | 3.15 | 42.4% | 35.0% [27.6, 39.5] | 3.13 | 62.5% |
| **GEHC (Prior-Denoised)** | 18.8% [12.9, 22.3] | 1.46 | **6.3%** | 21.3% [20.4, 26.4] | 2.30 | **3.6%** |

*(Exploratory 10-seed 10×4 base matrix across all 4 regimes, including `clean_sparse` and `deceptive_hindsight_siphon` where ATV SimHash vs. Oracle post-hoc primary $p_{\text{holm}} = 0.0164$, is preserved in [`results/aggregated_summary.json`](results/aggregated_summary.json) and `ADVERSARIAL_ANALYSIS.md`.)*

---

## Visual Diagnostics

### 1. Pre-Registered $N = 30$ Confirmatory Solve Rates & True Reset-Free Reward-Free Exploration (`v2.3`)

![Confirmatory Solve Rates and True Reset-Free Reward-Free Exploration](diagrams/coverage_across_regimes.png)

### 2. Exploratory 10×4 Adversarial Matrix (`4c1c4b1`, 10 Seeds)

![Adversarial Vulnerability Heatmap](diagrams/adversarial_vulnerability_heatmap.png)

### 3. $\gamma$-Progress Invariant Probes & Fixed v2.1 Procedural Generalization (In-Dist vs. Zero-Shot OOD)

![Epistemic Separation and Procedural Generalization](diagrams/epistemic_aleatoric_separation.png)

### 4. Exploratory GEHC Ablations + Shuffled/Const Controls, $\gamma$/$\beta$ Sweeps, & Budget-Matched 192-Update Oscillator (`v2.2`)

![Ablations and Red-Team Sweeps](diagrams/ablation_and_redteam_sweeps.png)

### 5. Vectorized Hardware Throughput Scaling (Warmup + 3 Reps) & Exact Fisher-Rao Geometry

![GPU Scaling and SymPy Geometry](diagrams/gpu_scaling_and_sympy.png)

---

## Seven-Round Audit Remediation Scorecard (Honest Per-Item Accounting)

| Audit Item | Status | Exact Disposition |
| :--- | :---: | :--- |
| **Single-GPU `cuda:0` isolation & thread-pinned determinism** (R1.1, R3-1.1, R4-7.1) | ✅ Resolved | 2,075/2,075 trials on `cuda:0`; `cpu_threads = 2` pinned inside `run_experiment()` & caller threads restored via `try/finally` |
| **Exact Fisher-Rao `4*asin(0.5*||sqrt(p)-sqrt(q)||)`** (R2.1) | ✅ Resolved | Verified symbolically (Check 3) and across 1,000 random interior simplex pairs |
| **GEHC white-noise autoencoding leak & docstrings** (R2.3, R7-5.1–5.3) | ✅ Resolved | 25% prior-zero dropout + `z = 0` scoring; docstrings fixed to unclamped signed `r_prog` + narrow gate note; on-policy TV vs non-TV raw `r_int` logged |
| **Architecture-invariant `init_seed` (CPU & CUDA RNG)** (R5-1.2, R6-1.1–1.3) | ✅ Resolved | Fixed in `b66e336` via `fork_rng(devices=[cuda_dev])` and unit-tested bit-identical for BOTH CPU and CUDA RNG; v2.3 `i1000/i2000` relabelled "Init + Sampling Seed" |
| **In-repo pre-registered $N = 30$ confirmatory & mechanistic suites** (R5-2.1, R7-2.1) | ✅ Resolved | 360 v2.3 confirmatory (`f65ea5b`, 18:25 CST) + 90 v2.4 mechanistic ATV (`b66e336`, 00:15 CST), all `git_dirty = false`; independence verified (concordance `0.717` vs `0.728`, $p = 0.71$) |
| **True reset-free, goal-free reward-free training** (R4-4.1) | ✅ Resolved | 220 trials (`f65ea5b`, `goal_enabled = False` in train & eval, 0 training goals across all 11 methods) |
| **Procedural `layout_seed`, doorway-free TV zones, & probe triggers** (R2-1.1, R3-6.1) | ✅ Resolved | Matched `layout_seed` + OOD (`db2e8f1`); doorway-free candidates enforced & tested in `2e2c832` |
| **Source-only content-hashed provenance & worker re-queue** (R2-4.1, R2-14.1/2) | ✅ Resolved | 1,145/1,145 v2.1–v2.4 trials `git_dirty = false` |
| **Budget-matched slow oscillators (`192` upd) & diagnostics** (R3-7.1, R5-3.1, R6-4) | ✅ Resolved | 192-upd oscillator confirms lock-in; `scaler_std = 12.21` refutes $\sigma \to 0$; `constant_bonus` harm mechanism marked unidentified |
| **Reward-free mechanistic `P(int\|zone)` test & equal baseline HPO** (R4.3, R7-4.2) | ⏳ Open (Future) | Reward-free `gehc_geodesic_only` vs `shuffled_gehc_geo` avoids the solve-status confound; baselines use literature defaults |
| **Normalizer drift on EMA shadows & contrastive Jarrett InfoNCE critic** (R2.5, R2.6, R2.10) | ⏳ Open (Future) | `obs_rms` updates online; `hindsight_bvae_proxy` remains an explicitly labelled $\beta$-VAE proxy |
| **Expiring-positive reducibility probe, period `2048`, & centered rewards** (R3.7, R2-13.6) | ⏳ Open (Future) | Off-policy probe labels Rooms C/D permanently positive; reward centering not yet swept |

---

## Reproducibility & Quickstart

```bash
git clone https://github.com/danindiana/epistemic-curiosity-lab.git
cd epistemic-curiosity-lab
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev]"

# 1. Verify lint, 4 SymPy identity checks, 34 unit tests (incl. CPU+CUDA RNG invariance), and archive checksums
.venv/bin/ruff check src tests experiments
.venv/bin/python -m epistemic_curiosity.symbolic_verify
CUDA_VISIBLE_DEVICES=0 .venv/bin/pytest -v
sha256sum results/runs*.jsonl.gz

# 2. Re-aggregate all 2,075 trials & re-render all 7 figures (~4s)
CUDA_VISIBLE_DEVICES=0 .venv/bin/python experiments/generate_diagrams.py

# 3. Re-run the in-repo pre-registered v2.3 confirmatory or v2.4 mechanistic ATV suites on cuda:0
CUDA_VISIBLE_DEVICES=0 .venv/bin/python experiments/run_v2_3_confirmatory.py --device cuda:0 --workers 6
CUDA_VISIBLE_DEVICES=0 .venv/bin/python experiments/run_v2_4_mechanistic.py --device cuda:0 --workers 6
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

*Research scope note: All empirical results come from a synthetic 13×13 vectorized sparse-reward gridworld on a single workstation (`calisota`, RTX 4080 SUPER, `cpu_threads = 2`). Confirmatory claims rest specifically on the in-repo pre-registered $N = 30$ blocks (`f65ea5b` for v2.3, `b66e336` for v2.4); all $n = 5$ and $n = 10$ probes/ablations and post-treatment stratified analyses are explicitly labelled exploratory.*
