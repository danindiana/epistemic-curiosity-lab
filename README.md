<p align="center">
  <img src="assets/logo.jpg" alt="Epistemic Curiosity Lab Logo" width="460" />
</p>

<h1 align="center">Epistemic Curiosity Lab (v2.3)</h1>

<p align="center">
  <strong>Mechanistic Benchmarks, Adversarial Noise Traps, and Pre-Registered Multi-Init Evaluation of Artificial Curiosity in Sparse-Reward RL</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.12+" />
  <img src="https://img.shields.io/badge/PyTorch-2.11%2Bcu128-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch 2.11+cu128" />
  <img src="https://img.shields.io/badge/SymPy-4%2F4%20Identity%20Checks-10B981?style=for-the-badge" alt="4/4 SymPy Identity Checks" />
  <img src="https://img.shields.io/badge/PyTest-34%2F34%20Passing-06B6D4?style=for-the-badge" alt="34/34 PyTests Passing" />
  <img src="https://img.shields.io/badge/Archive-1%2C985%20Single--GPU%20Trials-EC4899?style=for-the-badge" alt="1,985 Single-GPU Trials" />
  <img src="https://img.shields.io/badge/License-MIT-F59E0B?style=for-the-badge" alt="MIT License" />
</p>

---

## Executive Summary

**Epistemic Curiosity Lab** is a single-GPU, PyTorch-vectorized research testbed for studying how intrinsic-motivation mechanisms separate **epistemic uncertainty** (learnable structure in sparse-reward worlds) from **aleatoric traps** (action-coupled Noisy TVs, persistive AR(1) distractors, 4-mode deceptive siphons, and periodic non-stationary oscillators).

Grounded in peer-reviewed intrinsic-motivation literature (cross-checked via the **PaperGraph Intelligence Service (PGIS)** knowledge graph) and hardened across **five rounds of external hostile-referee audits** ([recommendations.md](recommendations.md) through [recommendations5.md](recommendations5.md)), this repository publishes **1,985 single-GPU trials** (`cuda:0`, NVIDIA GeForce RTX 4080 SUPER, **0 worker errors**):
- **v2.3 Pre-Registered Confirmatory & Reset-Free Reward-Free Suite (`f65ea5b`, 580 trials, 580/580 `git_dirty = false`, `cpu_threads = 2`):** [`results/runs_v2_3_confirmatory.jsonl.gz`](results/runs_v2_3_confirmatory.jsonl.gz) (3.86 MB) — **360 fresh-seed multi-init confirmatory trials** ($N = 30$/cell: 15 fresh env seeds `100..114` × 2 independent `init_seed` streams `1000`, `2000`, contrasts pre-registered in `campaign.py` at `f65ea5b` *before* running data) + **220 truly reset-free, goal-free reward-free trials** (`ext_coef = 0.0`, `goal_enabled = False` during *both* training and evaluation across all 11 methods, 0 training goals).
- **v2 Base Exploratory Archive (`4c1c4b1`, 930 trials)**, **v2.1 Supplement (`db2e8f1`, 160 trials)**, **v2.2 Supplement (`2e2c832`, 315 trials)**, and committed diagnostic archives in [`results/diagnostics/`](results/diagnostics/).

### Pre-Registered Confirmatory Findings ($N = 30$/Cell, Fresh Seeds `100..114` × 2 Init Streams, `f65ea5b`)

1. **Raw-Observation SimHash NovelD Collapses Under Noise While Privileged Oracle ERIR Solves Nearly Every Seed:**
   - On `action_triggered_tv` ($N = 30$): `noveld_simhash` solves **6/30 (20.0% [9.5, 37.3])** (`P(int|TV) = 67.3%`) vs. `noveld_oracle*` **29/30 (96.7% [83.3, 99.4])** (`1.7%`; pre-registered Fisher **$p_{\text{holm}} < 10^{-5}$**, Mann-Whitney **$p_{\text{holm}} < 10^{-5}$**).
   - On `persistive_noise` ($N = 30$): `noveld_simhash` solves **1/30 (3.3% [0.6, 16.7])** (`80.1%`) vs. `noveld_oracle*` **30/30 (100.0% [88.6, 100.0])** (`0.1%`; **$p_{\text{holm}} < 10^{-5}$**).
   - Hashing a learned inverse-dynamics embedding (`noveld_learned_hash`, exploratory `db2e8f1`/`2e2c832`) substantially mitigates raw-obs hash shattering (`persistive_noise` `0/10 → 5/10` sparse; true goal-free reward-free coverage `+10.3 pp` ATV and `+7.3 pp` Persistive over raw SimHash in `f65ea5b`).

2. **Confirmatory Verdict on `GEHC` — Genuine Action-TV Repulsion, Zero Solve-Rate Advantage Over Plain PPO, Decisively Outperformed by `Ensemble Disagreement` and `ICM`:**
   - **Action-Triggered TV ($N = 30$):** GEHC genuinely suppresses behavioral TV interaction **even below extrinsic-only PPO (`no_curiosity`)** — `4.1%` mean (`2.2%` IQM) vs. `no_curiosity` `14.1%` (pre-registered Mann-Whitney **$p_{\text{holm}} = 0.00055$**), vs. `ensemble_disagreement` `39.6%` (**$p_{\text{holm}} < 10^{-5}$**), and vs. `icm` `12.0%` ($p_{\text{bh}} = 0.0451$). **However**, on sparse-reward solve rate, GEHC (**13/30 = 43.3% [27.4, 60.8]**, `i1000=6/15`, `i2000=7/15`) does **not** beat `no_curiosity` (**9/30 = 30.0%**, $p_{\text{raw}} = 0.422$) and loses decisively to **`ensemble_disagreement` (27/30 = 90.0%, $p_{\text{holm}} = 0.00150$)** and **`icm` (25/30 = 83.3%, $p_{\text{holm}} = 0.01233$)**!
   - **Persistive AR(1) Noise ($N = 30$):** GEHC solves **16/30 (53.3% [36.1, 69.8])** — rock-solidly consistent across both init streams (`i1000 = 8/15`, `i2000 = 8/15`), proving v2's `2/10` was an unlucky $n = 10$ init draw! Yet GEHC still fails to beat `no_curiosity` (**19/30 = 63.3%**, $p = 0.601$) and loses decisively to **`ensemble_disagreement` (29/30 = 96.7%, $p_{\text{holm}} = 0.00119$)**. On `persistive_noise` TV capture, **`icm` (`4.0%`) and `gehc` (`4.8%`) are completely indistinguishable ($p_{\text{raw}} = 0.819$)** (reversing the spurious $n = 10$ difference!).
   - **Withdrawal of v2.2 shared-trunk interference claim (`R5-1.1`):** Round 5's sham control (`8/10` with an unused `trunk_int`) and our architecture-invariant diagnostic ([init_and_scaler_diag.json](results/diagnostics/init_and_scaler_diag.json): `2/10` shared vs. `6/10` separate with bit-identical shared/actor initial weights, Fisher $p = 0.170$ n.s.) prove v2.2's `2/10 → 7/10` jump was an initialization-RNG artifact, not shared-trunk value interference. That claim is formally withdrawn.

3. **True Reset-Free Reward-Free Exploration (`f65ea5b`, `goal_enabled = False` in Train & Eval, 0 Training Goals):**
   - Disabling `goal_enabled` during *training* eliminates the implicit goal-reset reward discovered in Round 4 (`train_goals = 0` for all 11 methods). Once goal resets are removed, privileged `oracle_count*` (**71.4% / 71.5%**, `H = 4.12 / 4.09 nats`) and `noveld_oracle*` (**63.4% / 75.3%**, `H = 3.83 / 4.15 nats`) act as genuine exploration upper bounds.
   - Among observation-only methods, `ensemble_disagreement` (**40.2%** ATV) and `icm` (**36.7%** Persistive) lead spatial coverage, while `gamma_progress` (**23.7% / 23.9%**) and `gehc` (**18.8% / 21.3%**, `H = 1.46 / 2.30 nats`) remain well below uniform random walk (`no_curiosity` **31.7%**, `H = 3.17 nats`).

4. **Exploratory Failure Boundaries & Controls (Rounds 1–5):**
   - **Budget-matched slow oscillator lock-in (`v2.2`, 192 updates across `P ∈ {128, 512, 1024}`, $n = 5$ exploratory):** At an identical 1.57M-step budget, both `gamma_progress` (`4/5 → 0/5`, `0.1% → 95.3%` capture) and `gehc` (`3/5 → 0/5`, `0.2% → 97.7%`) suffer complete slow-oscillator lock-in at `P = 1024`, whereas `noveld_simhash` solves `4/5` (`16.1%`, Fisher $p = 0.0476$ raw).
   - **Distribution-matched shuffled geodesic control (`v2.2`) & `constant_bonus` scaler telemetry (`v2.3`):** `shuffled_gehc_geo` solves `4/10` on both ATV and Persistive (indistinguishable from geodesic-only `gehc_no_gamma_true_removal`, $p \ge 0.37$), finding no evidence that the Fisher-Rao term's state dependence aids exploration. On `constant_bonus` (`0/5` shared, `1/5` separate), direct telemetry ([init_and_scaler_diag.json](results/diagnostics/init_and_scaler_diag.json)) refutes both shared-trunk interference and `RunningReturnScaler` $\sigma \to 0$ collapse (`mean_scaler_std = 12.21`, `scaled_abs = 0.082`, `v_loss_int = 0.00279` vs `v_loss_ext = 0.00061`).

---

## Architecture & Mechanism Taxonomy

![GEHC v2 Architecture](diagrams/architecture_gehc.png)

![PGIS Mechanism Taxonomy](diagrams/pgis_mechanism_taxonomy.png)

---

## Pre-Registered Confirmatory Results (`v2.3` `f65ea5b`, $N = 30$/Cell, Fresh Seeds `100..114` × 2 Init Streams)

### Table 1: Confirmatory Sparse-Reward Solve Rates ($N = 30$, Wilson 95% CI, Split by Init Stream) & Behavioral `P(INTERACT | TV)`

| Method (`f65ea5b`, `git_dirty=false`) | Action-TV Solve ($N=30$) [95% CI] | `i1000` / `i2000` | Action-TV `P(int\|TV)` IQM (Mean) | Persistive Solve ($N=30$) [95% CI] | `i1000` / `i2000` | Persistive `P(int\|TV)` IQM (Mean) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **No Curiosity (PPO)** | 9/30 (**30.0%**) [16.7, 47.9] | 6/15 · 3/15 | 15.2% (`14.1%`) | 19/30 (**63.3%**) [45.5, 78.1] | 10/15 · 9/15 | 5.6% (`8.5%`) |
| **ICM (+ `obs_rms`)** | 25/30 (**83.3%**) [66.4, 92.7] | 12/15 · 13/15 | 7.8% (`12.0%`) | 21/30 (**70.0%**) [52.1, 83.3] | 10/15 · 11/15 | **2.3%** (`4.0%`) |
| **NovelD (Raw SimHash)** | 6/30 (**20.0%**) [9.5, 37.3] | 3/15 · 3/15 | 71.8% (`67.3%`) | 1/30 (**3.3%**) [0.6, 16.7] | 0/15 · 1/15 | 80.5% (`80.1%`) |
| **NovelD (Oracle ERIR*)** | 29/30 (**96.7%**) [83.3, 99.4] | 15/15 · 14/15 | 0.3% (`1.7%`) | 30/30 (**100.0%**) [88.6, 100.0] | 15/15 · 15/15 | 0.1% (`0.1%`) |
| **Ensemble Disagreement** | 27/30 (**90.0%**) [74.4, 96.5] | 14/15 · 13/15 | 42.1% (`39.6%`) | 29/30 (**96.7%**) [83.3, 99.4] | 15/15 · 14/15 | 5.7% (`10.0%`) |
| **GEHC (Prior-Denoised)** | 13/30 (**43.3%**) [27.4, 60.8] | 6/15 · 7/15 | **2.2%** (**`4.1%`**) | 16/30 (**53.3%**) [36.1, 69.8] | 8/15 · 8/15 | 3.5% (`4.8%`) |

### Table 2: Pre-Registered 10-Contrast Confirmatory Hypothesis Tests ($N = 30$/Arm, Holm-Bonferroni & BH-FDR)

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

### Table 3: True Reset-Free Reward-Free Exploration (`v2.3` `f65ea5b`, `ext_coef = 0.0`, `goal_enabled = False` in Train & Eval, 10 Seeds, 0 Training Goals)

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

## Five-Round Audit Remediation Scorecard (Honest Per-Item Accounting)

| Audit Item | Status | Exact Disposition |
| :--- | :---: | :--- |
| **Single-GPU `cuda:0` isolation & thread-pinned determinism** (R1.1, R3-1.1, R4-7.1) | ✅ Resolved | 1,985/1,985 trials on `cuda:0`; `cpu_threads = 2` pinned inside `run_experiment()` & caller threads restored via `try/finally` |
| **Exact Fisher-Rao `4*asin(0.5*||sqrt(p)-sqrt(q)||)`** (R2.1) | ✅ Resolved | Verified symbolically (Check 3) and across 1,000 random interior simplex pairs |
| **GEHC white-noise autoencoding leak** (R2.3, R5.11, R2-5.1) | ✅ Resolved | Fixed via 25% prior-zero dropout + `z = 0` scoring; tested on full GEHC & geodesic-only |
| **Architecture-invariant `init_seed` & sham-control withdrawal** (R5-1.1–2, R5-2.2) | ✅ Resolved | `trunk_int` forked after shared modules (unit-tested bit-identical); shared-trunk claim withdrawn |
| **Pre-registered fresh-seed multi-init confirmatory block ($N = 30$)** (R5-2.1, R5-5.4) | ✅ Resolved | 360 trials (`f65ea5b`, seeds `100..114` × 2 init streams), 10 pre-registered Holm/BH contrasts |
| **True reset-free, goal-free reward-free training** (R4-4.1) | ✅ Resolved | 220 trials (`f65ea5b`, `goal_enabled = False` in train & eval, 0 training goals across all 11 methods) |
| **Procedural `layout_seed`, doorway-free TV zones, & probe triggers** (R2-1.1, R3-6.1) | ✅ Resolved | Matched `layout_seed` + OOD (`db2e8f1`); doorway-free candidates enforced & tested in `2e2c832` |
| **Source-only content-hashed provenance & worker re-queue** (R2-4.1, R2-14.1/2) | ✅ Resolved | 1,055/1,055 v2.1–v2.3 trials `git_dirty = false` |
| **Budget-matched slow oscillators (`192` upd) & shuffled/scaler diagnostics** (R3-7.1, R5-3.1) | ✅ Resolved | 192-upd oscillator confirms lock-in; `shuffled_gehc_geo` ≈ geo-only; `scaler_std = 12.21` measured |
| **Equal random-search hyperparameter tuning across all baselines** (R4.3) | ⏳ Open (Future) | Baselines use literature defaults; GEHC `target_kl`/`prior_dropout` tuned on exploratory seeds `0..4` (now validated on fresh `100..114`!) |
| **Normalizer drift on EMA shadows & contrastive Jarrett InfoNCE critic** (R2.5, R2.6, R2.10) | ⏳ Open (Future) | `obs_rms` updates online; `hindsight_bvae_proxy` remains an explicitly labelled $\beta$-VAE proxy |
| **Expiring-positive reducibility probe, period `2048`, & centered rewards** (R3.7, R2-13.6) | ⏳ Open (Future) | Off-policy probe labels Rooms C/D permanently positive; reward centering not yet swept |

---

## Reproducibility & Quickstart

```bash
git clone https://github.com/danindiana/epistemic-curiosity-lab.git
cd epistemic-curiosity-lab
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev]"

# 1. Verify lint, 4 SymPy identity checks, 34 unit tests, and archive checksums
.venv/bin/ruff check src tests experiments
.venv/bin/python -m epistemic_curiosity.symbolic_verify
.venv/bin/pytest -v
sha256sum results/runs*.jsonl.gz

# 2. Re-aggregate all 1,985 trials & re-render all 7 figures (~4s)
.venv/bin/python experiments/generate_diagrams.py

# 3. Re-run committed diagnostics or the pre-registered v2.3 confirmatory suite on cuda:0
.venv/bin/python experiments/diag_init_and_scaler.py
.venv/bin/python experiments/run_v2_3_confirmatory.py --device cuda:0 --workers 6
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

*Research scope note: All empirical results come from a synthetic 13×13 vectorized sparse-reward gridworld on a single workstation (`calisota`, RTX 4080 SUPER, `cpu_threads = 2`). Confirmatory claims rest specifically on the pre-registered $N = 30$ fresh-seed block (`f65ea5b`); all $n = 5$ and $n = 10$ probes/ablations are explicitly labelled exploratory.*
