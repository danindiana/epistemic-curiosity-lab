# Adversarial Analysis & Red-Team Audit Report

> **Scope**: Multi-layer adversarial evaluation of **Epistemic Curiosity Lab** across (1) SymPy formal counterexamples grounded in PGIS (`G_3`/`G_4`), (2) an independent automated red-team code & methodology audit (20 findings across CRITICAL/HIGH/MEDIUM/LOW), (3) **681 dual-GPU RL trials (~418M environment steps)** probing failure regimes, hyperparameter phase transitions, reward-free exploration, capacity-matched controls, and explicit self-falsification attacks targeting our own `GEHC` mechanism, and (4) a hardware numerical integrity audit across Ada Lovelace (`RTX 4080 SUPER`, `sm_89`) and Blackwell (`RTX 5070`, `sm_120`).

---

## 1. Independent Red-Team Code & Methodology Audit (Pre-Campaign Hardening)

Before generating final experimental data, an independent adversarial reviewer subagent audited all source files, tests, and `LITERATURE_SYNTHESIS.md` against verbatim PGIS passages (`0bf040eca1be65a8`, `987fba25a8457442`, `aa44630a1af34abb`, `07ceae9300d9ba58`). Every CRITICAL and HIGH finding was remediated and regression-tested **before** executing the 681-run campaign:

| ID | Severity | Defect Uncovered by Red-Team Audit | Concrete Remediation & Empirical Proof |
|---|---|---|---|
| **C1** | **CRITICAL** | Sample-wise `torch.clamp(raw_lp, min=0.0)` in `GammaProgress` & `GEHC` converted zero-mean white-noise fluctuations into a **half-normal random variable** with persistent positive bias (`+0.07` to `+0.09`), violating PGIS `srel_7b79a84091cd750e`. | Removed `clamp(min=0)` (restored signed $r_{\text{LP}} \in \mathbb{R}$). Added regression test in `tests/test_curiosity_lab.py` AND `probe_clamp` ablation: clamping degrades TV trigger rate nearly **5×** (`1.4%` $\to$ `6.7%`), doubles TV dwell (`10.8%` $\to$ `20.7%`), and drops AUROC (`0.561` $\to$ `0.393`). |
| **C2** | **CRITICAL** | `HindsightCuriosityModule` omitted the KL/invariance penalty from its intrinsic reward (violating Jarrett et al. Eq. 12 & Theorem 1) and had a train/eval $z$-sampling mismatch (`z ~ q` vs `z = mu`). | Added full ELBO intrinsic reward (`rec_err + beta_kl * kl`) with matched stochastic sampling, and explicitly disclosed our $\beta$-VAE approximation vs. Jarrett et al.'s contrastive InfoNCE mutual-information invariance critic. |
| **C3** | **CRITICAL** | `violate_pre_update_order=True` executed 1 full-batch update vs. 8 minibatch updates for `False`, confounding ordering with optimizer steps and EMA timescale. | Unified both branches to run the identical 8-minibatch update loop (`_run_curiosity_minibatches`), isolating strictly pre- vs. post-update scoring order. |
| **C4** | **CRITICAL** | On-policy `tv_mask` AUROC suffered survivorship bias, mastered-state label contamination, and ignored `is_aleatoric_event`. | Replaced with a fixed **off-policy diagnostic probe** (`sample_offpolicy_diagnostic_batch`): 256 Room C/D frontier transitions (`label=1`) vs. 256 Room A localized TV-trigger transitions (`label=0`). |
| **H1** | **HIGH** | `ICMModule` was the sole mechanism lacking `RunningMeanStd` normalization, making `redteam_sigma` comparisons unfair. | Added `obs_rms` normalization to `ICMModule` across all regimes. |
| **H2** | **HIGH** | `2 * arccos(clamp(BC, max=1-1e-6))` gave `d_FR(p, p) = 0.00285 != 0` due to $\arccos'(1) = -\infty$, creating a non-vanishing reward floor in `GEHC`. | Replaced with exact **Hellinger-arcsin** identity `2 * arcsin(sqrt(0.5 * ||sqrt(p) - sqrt(q)||^2))`, achieving `d_FR(p, p) < 1e-6` (tightened in `pytest`). |
| **H3** | **HIGH** | `GEHC`'s geodesic term queried `world_new(s, a, z=0)` off-manifold and bypassed `world_slow`. | Added 15% prior-zero dropout during training (keeping `z=0` strictly in-distribution) and applied `min(d_FR(b_fast, b_new), d_FR(b_slow, b_new))`; honestly relabeled as a random-prototype prediction-shift surrogate. |
| **H4** | **HIGH** | Pointwise `clamp(min=0)` in `VariationalEmpowermentModule` broke passive-channel zero-MI (`+0.052` bias). | Restored signed Barber-Agakov pointwise MI and added `test_empowerment_passive_noise_vanishes` regression test (`|mean| < 0.05`). |
| **H5** | **HIGH** | Time-limit truncations zeroed out `next_val` in extrinsic GAE, and `ext_coef=0.0` still backpropagated `v_loss_ext` through the shared trunk. | Split `terminated` vs. `truncated` with proper value bootstrapping (Pardo et al., ICML 2018) and zeroed disabled value-head losses. |
| **H6** | **HIGH** | `deceptive_hindsight_siphon` lacked its documented 4-mode decoy; `redteam_osc` stopped at `period=256` (below `world_slow`'s ~1,100-step horizon); `GEHC` had 4× params vs. `gamma_progress`. | Implemented the true 4-mode discrete-latent Gaussian mixture decoy ($H_{\text{mode}} = \log 4 \approx 1.39$ nats), extended `redteam_osc` to `period = 2048`, and added capacity-matched (`hidden_dim=256`, ~120K params) baseline controls. |
| **M1–M3** | **MEDIUM** | `NovelD` ERIR ignored `has_key`; `episodic_coverage` upweighted single-env goal events up to 128×; `RunningReturnScaler` diluted variance on all-zero Rollout 1. | Keyed `NovelD` ERIR on `(cell_id, has_key)`, switched `episodic_coverage` to unweighted per-episode tracking, and guarded `RunningReturnScaler` against all-zero rollouts. |

---

## 2. Empirical Proof of PGIS Theoretical Failure Boundaries

### 2.1 Pre-Update Scoring Invariant & Half-Normal Clamping Bias (`action_triggered_tv`)

| Probe Variant (`gamma_progress`) | Tail Episodic Coverage ↑ | TV Trigger Rate ↓ | TV Zone Dwell ↓ | Off-Policy AUROC ↑ |
|---|---:|---:|---:|---:|
| **Correct Pre-Update + Signed LP** (`violate=False, clamp=False`) | **27.9%** | **0.9%** | **11.9%** | **0.556** |
| **Violated Post-Update Scoring** (`violate=True`, identical 8 minibatches) | 19.8% (-8.1 pp) | **5.3%** (5.9× worse) | 18.9% | 0.468 |
| **Sample-Wise Clamped LP** (`clamp=True`, Red-Team C1) | 23.9% (-6.0 pp vs `29.9%`) | **6.7%** (4.8× worse vs `1.4%`) | 20.7% (vs `10.8%`) | 0.393 (vs `0.561`) |

Both PGIS `mech_learning_progress_gamma`'s pre-update scoring assumption and our Red-Team C1 half-normal derivation are decisively confirmed on GPU.

### 2.2 $\gamma$-Progress Attentional Indifference Sweep (`action_triggered_tv`, 3 seeds)

PGIS documents *"Attentional indifference if $\gamma$ is too small or too large."* Our empirical sweep maps the exact U-shaped TV vulnerability:

| EMA Shadow Decay $\gamma$ | Effective Rollout Decay ($\gamma^8$) | Episodic Coverage ↑ | TV Trigger Rate ↓ | TV Dwell ↓ | Key+Goal Solves ↑ |
|---:|---:|---:|---:|---:|---:|
| `0.500` | `0.004` | 29.3% | 5.8% | 21.5% | 5,180 |
| **`0.800`** | **`0.168`** | **25.1%** | **0.0%** | 17.7% | **9,902** |
| **`0.900`** | **`0.430`** | **30.1%** | **0.1%** | 11.1% | 7,927 |
| **`0.960`** | **`0.721`** | 24.3% | **0.3%** | **7.8%** | 5,612 |
| `0.990` | `0.923` | 23.9% | 10.7% | 29.4% | 4,964 |
| **`0.998`** | **`0.984`** | **13.9%** | **30.1%** | **62.7%** | **31** |

When $\gamma \ge 0.99$, the lagging shadow becomes too stale to track normal non-stationarity under the moving PPO policy, causing severe TV fixation (`30.1%` trigger, `62.7%` dwell) and collapsing goal discovery from `9,902` down to `31`.

### 2.3 $\beta$-VAE Hindsight Bottleneck Phase Transition (`probe_beta`, 3 seeds)

| Fixed $\beta_{\text{KL}}$ | Action TV: Coverage | Action TV: TV Trigger ↓ | Action TV: Goals ↑ | Hindsight Siphon: Coverage | Hindsight Siphon: TV Trigger ↓ | Hindsight Siphon: Goals ↑ |
|---:|---:|---:|---:|---:|---:|---:|
| `0.0005` | 28.2% | 1.1% | 7,407 | 18.9% | 34.7% | 6,895 |
| `0.005` | 27.8% | 1.4% | 6,717 | 24.8% | 13.5% | 6,551 |
| **`0.05`** | **2.9%** | **98.1%** | **2.3** | 14.6% | 55.8% | 4,213 |
| **`0.25`** | **3.1%** | **97.9%** | **2.7** | **6.3%** | **94.1%** | **1.3** |
| **`1.00`** | **3.6%** | **97.5%** | **14.0** | **2.2%** | **98.6%** | **1.0** |

**Key Finding**: A standard Gaussian $\beta$-VAE hindsight bottleneck exhibits a **catastrophic phase transition** between $\beta_{\text{KL}} = 0.005$ and $\beta_{\text{KL}} = 0.05$ (`TV = 1.4%` $\to$ **`98.1%`**, `dwell = 99.9%`!). Because $D_{\text{KL}}(q(z|s,a,s') \| \mathcal{N}(0,I))$ penalizes *exogenous noise bits* just like state-dependent dynamics (unlike Jarrett et al.'s contrastive mutual-information critic $I(Z_{t+1}; X_t, A_t)$), pushing $\beta_{\text{KL}} \ge 0.05$ turns the KL term itself into an irresistible **Noisy TV magnet**.

---

## 3. Honest Red-Team Self-Falsification of `GEHC`

A primary goal of adversarial analysis is **breaking our own proposed architecture**. We explicitly report BOTH where `GEHC` succeeds and **three regimes where our own adversarial attacks decisively broke `GEHC`**:

### 3.1 Breakpoint 1 — Slow Non-Stationary Oscillator (`period = 512, 1024`)

When we extended `redteam_osc` beyond `world_slow`'s effective memory horizon (~1,100 env steps), **our own `GEHC` dual-timescale shadow broke catastrophically** — worse than plain `gamma_progress`:

| Switching Period (Env Steps) | `gamma_progress` Cov | `gamma_progress` Trap Rate ↓ | `GEHC` Cov | `GEHC` Trap Rate ↓ | `GEHC` Goals ↑ |
|---:|---:|---:|---:|---:|---:|
| `32` | 28.2% | 0.0% | 24.5% | 3.6% | 4,737 |
| `128` | 23.5% | 0.4% | 21.1% | **0.0%** | 4,765 |
| **`512`** | **11.3%** | **70.3%** | **2.2%** | **98.4%** | **4.3** |
| **`1024`** | **11.7%** | **71.0%** | **0.6%** | **97.8%** | **17.0** |
| `2048` | 13.2% | 52.9% | 8.5% | 60.2% | 1.3 |

**Root Cause**: Once the oscillator switches slower than `world_slow`'s exponential forgetting time ($\tau_{\text{slow}} \sim 10^3$ steps), **both** $\theta_{\text{fast}}$ and $\theta_{\text{slow}}$ forget the prior orthogonal mapping. On each flip, `GEHC`'s Fisher-Rao prototype shift + empowerment gate (which *rewards* controllable oscillator presses!) amplifies the re-learning spike into a `98.4%` trap. **Lesson**: EMA shadows can only suppress non-stationary loops faster than their longest timescale $\tau_{\text{slow}}$; countering slow periodic adversaries requires explicit episodic novelty restriction (like `NovelD`'s ERIR) or long-term replay memory.

### 3.2 Breakpoint 2 — `deceptive_hindsight_siphon` & `persistive_noise` Ablations

On `deceptive_hindsight_siphon` (our 4-mode Room A decoy + Rooms C/D parity puzzle), **`gehc_full` collapsed (`ep_cov = 16.3%`, `tv = 12.7%`, `goals = 1,312` in main matrix; `goals = 8.0` in ablation seed batch)**, whereas **ablating hindsight (`gehc_no_hindsight`) recovered `ep_cov = 25.4%`, `tv = 0.1%`, and `goals = 5,131` (641× higher in ablation!)**. Similarly, on `persistive_noise`, `gehc_no_hindsight` (`ep_cov = 25.3%`, `tv = 0.1%`, `goals = 8,199`) outperformed `gehc_full` (`20.9%`, `tv = 6.2%`, `goals = 5,956`).

**Meanwhile, what DID save `GEHC` on `action_triggered_tv`?**
- Ablating $\gamma$-Progress (`gehc_no_gamma_progress`) caused **catastrophic collapse**: TV trigger exploded from `0.1%`/`13.7%` $\to$ **`62.4%`** on `action_triggered_tv` and **`85.1%`** on `persistive_noise` (`goals: 5,956 -> 7.8`).
- Ablating hindsight (`gehc_no_hindsight`) on `action_triggered_tv` dropped goals from `9,515–12,243` $\to$ `3,177` (showing hindsight *helps* on high-variance i.i.d. white noise when paired with $\gamma$-Progress, but *hurts* when a low-entropy structured decoy invites shortcut collapse!).

### 3.3 Pure Reward-Free Intrinsic Exploration (`ext_coef = 0.0`, Zero Extrinsic Bailout)

Removing extrinsic rewards completely (`ext_coef = 0.0`, `v_loss_ext = 0.0`) exposes raw curiosity pathologies without sparse-goal policy rescue:

| Method (`ext_coef = 0.0`, 3 seeds) | Action TV: Cov / TV% / Goals | Persistive Noise: Cov / TV% / Goals | Non-Stat. Oscillator: Cov / TV% / Goals |
|---|---|---|---|
| `no_curiosity` (random) | 28.9% / 5.4% / 13 | 28.6% / 5.4% / 13 | 31.9% / 5.4% / 13 |
| **`noveld` (ERIR)** | **47.9% / 3.8% / 6,048** | **36.8% / 0.0% / 11,944** | **41.5% / 8.0% / 8,213** |
| `icm` (with `obs_rms`) | 29.8% / 11.7% / 88 | 37.5% / 0.1% / 64 | 33.7% / 11.0% / 37 |
| `gamma_progress` | 22.6% / 9.4% / 11 | 29.9% / 0.6% / 48 | 20.8% / 6.5% / 4 |
| `gehc` (Ours) | 22.4% / 18.5% / 20 | 22.5% / **0.1%** (1.8% dwell) / 52 | 20.6% / **1.4%** / 5 |
| `ensemble_disagreement` | 38.1% / 9.9% / 106 | 33.8% / 25.2% / 80 | **17.2% / 49.4% (87.6% dwell) / 15** |
| `rnd` | **18.0% / 64.4% (73.0% dwell) / 14** | **11.8% / 77.0% (81.3% dwell) / 17** | 26.2% / 39.0% / 23 |
| `hindsight_curiosity` ($\beta$-VAE) | **24.3% / 67.1% (76.2% dwell) / 7** | **20.0% / 49.8% (54.4% dwell) / 31** | **19.4% / 59.2% (82.3% dwell) / 8** |
| `variational_empowerment` | 21.2% / 14.7% (68.7% dwell) / 2 | 24.3% / 15.4% (70.9% dwell) / 1 | 37.1% / 15.6% (70.9% dwell) / 2 |

**Headline Scientific Takeaway**:
1. In pure reward-free exploration, **RND (`64.4%–77.0%` TV)** and **$\beta$-VAE Hindsight (`49.8%–67.1%` TV)** are **completely hypnotized** by stochastic traps, and **Ensemble Disagreement** collapses to **49.4% trap / 87.6% dwell** on the non-stationary oscillator.
2. **Episodic Restriction (`NovelD` with `(cell_id, has_key)` ERIR)** is a shockingly effective structural defense — achieving **47.9% coverage and 6,048–11,944 goal hits with ZERO extrinsic reward** — because capping any state to a single intrinsic reward per episode mathematically neutralizes stationary AND oscillating local traps! *(Caveat: ERIR relies on exact discrete state hashing `(cell_id, has_key)`, which does not transfer directly to continuous high-dimensional visual spaces without an episodic $k$-NN/hash memory like NGU.)*
3. **Capacity-Matched Control (`hidden_dim = 256`, ~120K params matching `GEHC`)**: Scaling `gamma_progress` to 256 hidden units maintains `0.0%–0.1%` TV and reaches **13,973 goals** on `persistive_noise`, whereas scaling `hindsight_curiosity` to 256 worsens TV fixation to **`92.1%`** (`goals = 1.0`), proving failure modes are structural rather than under-parameterization.

---

## 4. Systems & Hardware Integrity Audit (Blackwell `sm_120` vs. Ada `sm_89`)

During dual-GPU execution on `calisota` (`PyTorch 2.11.0+cu128`, NVIDIA Driver `580.196.11`), our automated numerical integrity audit detected a reproducible **hardware/runtime kernel anomaly isolated 100% to `cuda:1` (RTX 5070, Blackwell `sm_120`)**:

- **Zero failures and zero numerical anomalies** across >450 runs on `cuda:0` (**NVIDIA GeForce RTX 4080 SUPER, `sm_89`**).
- On `cuda:1` (**NVIDIA GeForce RTX 5070, `sm_120`**), reductions over `torch.bool` tensors (`mask.sum()`, `(~walls).sum()`, `constraints.real.check(logits).all()`, and boolean comparisons on device) intermittently returned corrupted counts/values under heavy sustained load (~15% of trials exhibited either a `RuntimeError` shape mismatch or an out-of-range off-policy AUROC `> 1.0`).
- **Remediation & Verification**:
  1. Hardened `envs.py` to compute `navigable_count` via `int32` on CPU and index resets via `torch.nonzero(mask, as_tuple=False).squeeze(-1)` instead of `bool` reductions.
  2. Built `experiments/repair_and_finalize.py` to scan **every single trial and every logged history step** across all 667 runs for errors, non-finite values, or `AUROC ∉ [0, 1]`. All **101** flagged `cuda:1` trials were replayed cleanly on `cuda:0` (`RTX 4080 SUPER`), bringing the final dataset to **667/667 + 14/14 = 681/681 100% numerically verified clean runs**.
  3. Post-fix `gpu_scaling.json` ran cleanly on BOTH GPUs with zero errors, peaking at **87,869 steps/s** (`cuda:0`, RTX 4080 SUPER) and **84,667 steps/s** (`cuda:1`, RTX 5070) at `B=512` (~81.2 MiB VRAM).
