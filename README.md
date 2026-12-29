<p align="center">
  <img src="assets/logo.png" alt="Epistemic Curiosity Lab Logo" width="240" />
</p>

<h1 align="center">Epistemic Curiosity Lab</h1>

<p align="center">
  <strong>PGIS-Grounded Artificial Curiosity Mechanisms, Executable SymPy Invariant Proofs, and Dual-GPU Adversarial Exploration Benchmarks</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-00E5FF?style=for-the-badge" alt="MIT License" /></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/PyTorch-2.11%20CUDA%2012.8-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch CUDA 12.8" />
  <img src="https://img.shields.io/badge/Dual--GPU-RTX%204080S%20%2B%20RTX%205070-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="Dual GPU" />
  <img src="https://img.shields.io/badge/PGIS%20Grounded-55%2C085%20Papers-7C4DFF?style=for-the-badge" alt="PGIS Grounded" />
  <img src="https://img.shields.io/badge/SymPy%20Proofs-5%2F5%20Verified-10B981?style=for-the-badge" alt="SymPy Verified" />
  <img src="https://img.shields.io/badge/Pytest-21%2F21%20Passing-22C55E?style=for-the-badge&logo=pytest&logoColor=white" alt="Pytest Passing" />
  <img src="https://img.shields.io/badge/Ruff-0%20Errors-F59E0B?style=for-the-badge" alt="Ruff Clean" />
  <img src="https://img.shields.io/badge/Benchmark-681%20Trials%20%7C%20418M%20Steps-EC4899?style=for-the-badge" alt="681 GPU Trials" />
</p>

---

## Overview

**Epistemic Curiosity Lab** is a rigorous, end-to-end artificial curiosity research library and adversarial stress-testing benchmark grounded directly in the live **PaperGraph Intelligence Service (`papergraph_pgis` v0.3.0, 55,085 indexed papers, 1,591 consolidated formal mechanisms)**.

Rather than treating intrinsic motivation bonuses as heuristic add-ons, this repository bridges **three levels of scientific verification**:
1. **Executable Symbolic Verification (`SymPy`)**: Independently proves 5 core PGIS mathematical invariants and counterexamples — including white-noise fixation (`srel_7b79a84091cd750e`), exchangeable EMA order-swap path-dependence & strict 1-step Data Processing Inequality gap (`srel_a5c4e8b6ed406039`), Fisher-Rao Riemannian local KL equivalence & global triangle-inequality metric bounds (`srel_a49964b56181e1b1`), universal concavity of information-geometric $f_\alpha$ curiosity (`mech_info_geom_alpha_curiosity`), and the Barber-Agakov empowerment tightness gap (`mech_variational_empowerment`).
2. **GPU-Vectorized Adversarial Curiosity Suite (`CurioMazeGPU`)**: Evaluates **9 curiosity mechanisms** (including our novel PGIS-composed **GEHC** architecture) across **6 adversarial exploration regimes** at up to **87,869 environment steps/sec** on CUDA, totaling **681 full RL training runs (~418 million simulated environment steps)** on dual GPUs (**RTX 4080 SUPER `sm_89`** + **RTX 5070 `sm_120`**).
3. **Ruthless Red-Team Auditing & Honest Self-Falsification**: Incorporates an independent adversarial audit (uncovering and fixing 4 CRITICAL + 6 HIGH mathematical/RL flaws prior to final runs), proves where classical methods collapse (e.g., RND & $\beta$-VAE Hindsight reaching **64%–77%** TV fixation reward-free; Ensemble Disagreement hitting **49.4% trap / 87.6% dwell** on oscillating dynamics), **and explicitly breaks our own `GEHC` mechanism** on slow non-stationary oscillators (`period = 512, 1024`) and deceptive hindsight siphons.

---

## Table of Contents

- [PGIS Knowledge Graph Grounding & Taxonomy](#pgis-knowledge-graph-grounding--taxonomy)
- [Curiosity Mechanisms & GEHC Architecture](#curiosity-mechanisms--gehc-architecture)
- [Adversarial Environment Suite (CurioMaze-GPU)](#adversarial-environment-suite-curiomaze-gpu)
- [Empirical Results (681 Dual-GPU Trials)](#empirical-results-681-dual-gpu-trials)
- [Adversarial Stress Tests & Self-Falsification](#adversarial-stress-tests--self-falsification)
- [Dual-GPU Hardware Scaling & Integrity Audit](#dual-gpu-hardware-scaling--integrity-audit)
- [Quickstart & Reproducibility](#quickstart--reproducibility)
- [Repository Layout & Session Documents](#repository-layout--session-documents)
- [PGIS Provenance Bibliography](#pgis-provenance-bibliography)

---

## PGIS Knowledge Graph Grounding & Taxonomy

Every mechanism, equivalence boundary, and failure mode in this repository obeys strict PGIS epistemic separation: `symbolically_verified` equivalences are never conflated with `conditionally_equivalent` bounds or `STRUCTURALLY_ANALOGOUS_TO` parallels.

<p align="center">
  <img src="diagrams/pgis_mechanism_taxonomy.png" alt="PGIS Artificial Curiosity Mechanism Taxonomy" width="100%" />
</p>

### Executable SymPy Formal Proofs (`src/epistemic_curiosity/symbolic_verify.py`)

Run `.venv/bin/python -m epistemic_curiosity.symbolic_verify` to reproduce all 5 verified properties:

| Check | PGIS Reference | Verified Mathematical Statement |
|---|---|---|
| **White-Noise Fixation Witness** | `srel_7b79a84091cd750e` | For $Y \sim \mathcal{N}(\mu, \sigma_a^2)$, Bayes-optimal L2 error stays $\sigma_a^2 > 0$ (`4` at $\sigma_a=2$) while stationary $\gamma$-Progress $= 0$ and Gaussian Bayesian IG $\to 0$ as $\sigma_e \to 0$. |
| **Exchangeable EMA Counterexample & DPI** | `srel_a5c4e8b6ed406039` | Swapping $(y_1, y_2) \leftrightarrow (y_2, y_1)$ leaves Bayesian posterior & $C_{\text{IG}}$ invariant ($\Delta = 0$) while EMA shadow shifts by $\gamma(1-\gamma)\frac{\sigma_0^2}{\sigma_0^2+\sigma_a^2}(y_1-y_2) \neq 0$; proves strict 1-step DPI gap $I(\theta; y) - I(y'; y) = \frac{1}{2}\log(1 + \sigma_{\text{post}}^2/\sigma_a^2) > 0$. |
| **Fisher-Rao Geodesic Metric Bounds** | `srel_a49964b56181e1b1` | Proves $\lim_{\epsilon \to 0^+} d_{\text{FR}}(p, p+\epsilon)^2 / (2 D_{\text{KL}}(p+\epsilon \| p)) = 1$, exact Hellinger identity $H^2 = 1 - \cos(d_{\text{FR}}/2)$, global metric bound $d_{\text{FR}} \in [0, \pi]$, and triangle-inequality failure of $D_{\text{KL}}$ (`1.7578 > 0.8789`). |
| **Info-Geom $f_\alpha$ Curiosity** | `mech_info_geom_alpha_curiosity` | $f_\alpha(x) = \frac{x^{\alpha+1}-1}{1-\alpha^2}$ recovers Shannon surprisal $-\frac{1}{2}\log p(s)$ as $\alpha \to -1$, count-based $\frac{4}{3}(p(s)^{-1/2}-1)$ at $\alpha = -1/2$, and is symbolically strictly concave ($f_\alpha''(x) < 0$) for all $\alpha \in (-1, 0), x > 0$. |
| **Variational Empowerment Bound** | `mech_variational_empowerment` | Barber-Agakov gap equals $D_{\text{KL}}(p(a|s',s) \| q_\phi(a|s',s)) \ge 0$ (`0` at exact inverse) and vanishes identically ($I(A; S') = 0$) on passive uncontrollable channels. |

---

## Curiosity Mechanisms & GEHC Architecture

We implement **9 GPU-native mechanisms** in [`src/epistemic_curiosity/mechanisms.py`](src/epistemic_curiosity/mechanisms.py) coupled with a **Dual-Head PPO** agent ([`ppo.py`](src/epistemic_curiosity/ppo.py): separate episodic $V_{\text{ext}}$ and non-episodic $V_{\text{int}}$ value heads, time-limit truncation bootstrapping, running return-std scaling, and strict pre-update scoring):

| Method Key | Citation / PGIS Grounding | Core Intrinsic Signal $r_i(s_t, a_t, s_{t+1})$ | Trainable Params (`h=128`) |
|---|---|---|---:|
| `no_curiosity` | Extrinsic-only PPO control | $0$ | `0` |
| `icm` | Pathak et al. ICML '17 (`paper:aa44630a1a`, + `obs_rms`) | $\frac{1}{2}\|\hat\phi(s_{t+1}) - \phi(s_{t+1})\|_2^2$ (inverse-dynamics encoder) | `62,661` |
| `rnd` | Burda et al. ICLR '19 (`paper:07ceae9300d9ba58`) | $\|\hat{f}_\theta(\tilde{s}_{t+1}) - f_{\text{rand}}(\tilde{s}_{t+1})\|_2^2$ | `31,040` |
| `noveld` | Zhang et al. (`paper:38340dfc3e`, ERIR on `(cell, key)`) | $\max(N(s_{t+1}) - \alpha N(s_t), 0) \cdot \mathbb{I}\{N_{\text{ep}}(s_{t+1}, k)=1\}$ | `31,040` |
| `ensemble_disagreement` | Pathak et al. '19 / `BAICS_16.pdf` (`987fba25a8`) | $\text{Var}_{k=1..5}(\hat{f}_{\theta_k}(s_t, a_t))$ (bootstrapped ensemble) | `150,640` |
| `gamma_progress` | AWML `BAICS_16.pdf` (`mech_learning_progress_gamma`) | $\mathcal{L}(\theta_{\text{old}}, x_t) - \mathcal{L}(\theta_{\text{new}}, x_t)$ (signed, pre-update) | `30,128` |
| `hindsight_curiosity` | $\beta$-VAE approx. of Jarrett et al. (`0bf040eca1`) | $\|f_\theta(s_t, a_t, z_t) - \tilde{s}_{t+1}\|_2^2 + \beta_{\text{KL}} D_{\text{KL}}(q_\psi \| \mathcal{N}(0, I))$ | `66,384` |
| `variational_empowerment` | Mohamed & Rezende (`mech_variational_empowerment`) | $\log q_\phi(a_t \mid s_{t+1}, s_t) - \log p_\omega(a_t \mid s_t)$ (signed BA MI) | `54,026` |
| **`gehc` (Ours)** | Composed PGIS primitives (see below) | $g_t(\mathcal{E}_\phi) \cdot \left(\min(\Delta\mathcal{L}_{\text{fast}}, \Delta\mathcal{L}_{\text{slow}}) + \lambda \frac{d_{\text{FR}}}{\pi}\right)$ | `120,410` |

### Novel PGIS-Composed Mechanism: GEHC

<p align="center">
  <img src="diagrams/architecture_gehc.png" alt="GEHC Architecture Diagram" width="100%" />
</p>

**GEHC (*Geodesic-Empowerment Hindsight-Progress Curiosity*)** composes four PGIS-inspired components (each individually toggleable for ablation):
1. **Adaptive-Capacity $\beta$-VAE Hindsight Bottleneck**: Dual-Lagrange multiplier $\beta_t$ tracks target KL rate $C_{\text{target}}$ with 15% prior-zero dropout (`z=0` stays strictly in-distribution).
2. **Signed Dual-Timescale $\gamma$-Progress**: Fast ($\gamma_{\text{fast}} = 0.96$) and slow ($\gamma_{\text{slow}} = 0.995$) EMA shadows compute signed $\min(\Delta\mathcal{L}_{\text{fast}}, \Delta\mathcal{L}_{\text{slow}})$ strictly *before* parameter updates (zero half-normal white-noise bias).
3. **Bounded Fisher-Rao Geodesic Prototype-Shift Surrogate**: Exact Hellinger-arcsin geodesic distance $d_{\text{FR}}(p, q) = 2\arcsin(\sqrt{\frac{1}{2}\|\sqrt{p}-\sqrt{q}\|_2^2}) \in [0, \pi]$ (`d_FR(p,p) = 0` identically) over prior-denoised (`z=0`) discrete prototypes with dual-shadow `min`.
4. **Barber-Agakov Empowerment Competence Gate**: Soft sigmoid gate $g_t = 0.35 + 0.65\sigma(\mathcal{E}_\phi(s_t))$ favoring controllable transitions over passive distractors.

---

## Adversarial Environment Suite (`CurioMaze-GPU`)

`CurioMazeGPU` (`src/epistemic_curiosity/envs.py`) is a 13×13 4-room sparse-reward labyrinth (`100` navigable cells, `48`-dim structured + auxiliary observations, `5` actions: 4 moves + `INTERACT`) requiring the agent to navigate narrow doorways from Room A (`1,1`) $\to$ collect the Key in Room B (`2,10`) $\to$ reach the locked sparse Goal in Room D (`11,11`, `+1.0` reward & immediate episode reset; zero intermediate shaping):

1. **`clean_sparse`**: Deterministic baseline testing deep multi-room frontier exploration.
2. **`passive_noisy_tv`**: 16 channels of uncontrollable i.i.d. $\mathcal{N}(0, 4)$ white noise every step.
3. **`action_triggered_tv`** *(PGIS `srel_7b79a84091cd750e`)*: Pressing `INTERACT` in Room A's TV zone broadcasts fresh high-variance white noise plus an action-coupled channel bit so inverse dynamics cannot trivially drop it.
4. **`persistive_noise`** *(Jarrett et al., `paper:0bf040eca1`, p. 21)*: Additive AR(1) temporally autocorrelated persistive noise ($\rho = 0.85$) mixed directly into structured spatial features plus action-triggered bursts.
5. **`nonstationary_oscillator`** *(PGIS `srel_a5c4e8b6ed406039`)*: Deterministic Room A oscillator whose orthogonal transformation matrix rotates cyclically every $T_{\text{switch}}$ steps to induce fake re-learning progress loops.
6. **`deceptive_hindsight_siphon`**: Low-entropy 4-mode Gaussian mixture decoy ($H_{\text{mode}} = \log 4 \approx 1.39$ nats) in Room A paired with a nonlinear parity dynamics puzzle in Rooms C/D — explicitly designed to trigger hindsight shortcut collapse.

---

## Empirical Results (681 Dual-GPU Trials)

All 270 main-matrix trials (`9 methods × 6 regimes × 5 seeds`, `614,400` env steps/trial = `165.9M` steps) plus 120 ablation trials and 277 adversarial probes are **100% numerically verified clean** (`results/aggregated_summary.json`).

### Multi-Regime Learning Curves & Adversarial Vulnerability Matrix

<p align="center">
  <img src="diagrams/coverage_across_regimes.png" alt="Episodic Coverage Across 6 Adversarial Regimes" width="100%" />
</p>

<p align="center">
  <img src="diagrams/adversarial_vulnerability_heatmap.png" alt="Adversarial Vulnerability Heatmap" width="100%" />
</p>

### Headline Summary Table (Mean Across 5 Seeds; TV Trigger Rate % ↓ / Sparse Key+Goal Solves ↑)

| Method | Clean Sparse (TV% / Goals) | Passive TV (TV% / Goals) | Action-Triggered TV (TV% / Goals) | Persistive AR(1) (TV% / Goals) | Non-Stat. Oscillator (TV% / Goals) | Hindsight Siphon (TV% / Goals) |
|---|---:|---:|---:|---:|---:|---:|
| `no_curiosity` | 0.9% / 3,943 | 0.2% / 10,641 | 0.7% / 8,982 | 1.3% / 6,374 | 0.7% / 8,885 | 1.6% / 4,456 |
| `icm` (+ `obs_rms`) | 0.0% / 11,428 | 0.1% / 10,384 | 2.3% / 13,846 | 0.1% / 6,561 | 1.7% / 11,564 | 3.3% / 10,562 |
| `rnd` | 0.4% / 12,263 | 0.1% / 10,575 | **22.4%** / 9,082 | **44.2%** / 5,292 | 2.3% / 11,043 | 1.0% / 11,192 |
| **`noveld` (ERIR)** | **0.0% / 18,274** | **0.0% / 15,555** | 4.9% / **16,571** | **0.0% / 17,926** | 7.2% / **15,415** | 1.4% / **16,916** |
| `ensemble_disagreement` | 0.1% / 14,298 | 0.1% / 12,363 | 7.2% / 5,691 | 3.1% / 11,814 | **30.8%** / 6,883 | 4.1% / 6,922 |
| `gamma_progress` | 0.1% / 7,389 | 0.4% / 8,370 | **0.9%** / 9,186 | **0.3%** / 10,225 | 1.2% / 9,531 | **0.1%** / 2,988 |
| `hindsight_curiosity` | 0.0% / 16,423 | 0.1% / 12,594 | **29.0%** / 2,660 | **52.5%** / 367 | 4.6% / 4,258 | **17.0%** / 4,238 |
| `variational_empowerment` | 10.8% / 3 | 12.0% / 2 | 14.0% / 2 | 15.7% / 2 | 14.7% / 4 | 14.9% / 1 |
| **`gehc` (Ours)** | 0.2% / 5,527 | 0.2% / 4,830 | **0.1%** / 12,243 | 20.7% / 2,840 | **0.0%** / 6,147 | 12.7% / 1,312 |

### Key Scientific Takeaways

1. **Episodic Restriction (`NovelD` with `(cell_id, has_key)` ERIR) Dominates Sparse Goal Discovery Across All 6 Regimes** (`15,415–18,274` solves) AND achieves **47.9% coverage & 6,048–11,944 goal hits completely reward-free (`ext_coef = 0.0`)** — because limiting intrinsic bonus to 1 visit per `(cell, key)` per episode structurally prevents local trap fixation. *(Requires discrete/hashed episodic state identity.)*
2. **RND & $\beta$-VAE Hindsight Collapse Under Stochastic Traps**: On `persistive_noise` (and reward-free `action_triggered_tv`), `RND` hits **44.2%–77.0%** TV fixation and $\beta$-VAE `hindsight_curiosity` hits **49.8%–67.1%** TV fixation because standard Gaussian KL penalizes exogenous noise bits.
3. **Ensemble Disagreement Achieves Near-Perfect Off-Policy AUROC (`0.973–0.999`) Yet Fails on Non-Stationary Oscillators** (`30.8%` trap rate sparse-reward; **`49.4%` trap / `87.6%` dwell** reward-free!).
4. **Variational Empowerment Is Conservatively Locked Near Start States** (`50%–70%` Room A dwell, `1–4` goals across all 6 regimes), empirically confirming PGIS `mech_variational_empowerment`'s competence-vs-exploration trade-off.
5. **GEHC Achieves Lowest Trap Rate on Action-Triggered TV (`0.1%`, `12,243` goals) and Fast Oscillators (`0.0%`)**, while **honestly failing our own red-team attacks** on slow oscillators (`period = 512, 1024` $\implies$ `98%` trap) and `deceptive_hindsight_siphon` (where ablating hindsight boosts solves 641×!).

---

## Adversarial Stress Tests & Self-Falsification

<p align="center">
  <img src="diagrams/epistemic_aleatoric_separation.png" alt="Epistemic vs Aleatoric Separation and Pre-Update Invariant Proof" width="100%" />
</p>

<p align="center">
  <img src="diagrams/ablation_and_redteam_sweeps.png" alt="GEHC Ablations, Hyperparameter Sweeps, and Red-Team Breakpoints" width="100%" />
</p>

- **Pre-Update Invariant Proof** *(Fig. 5b)*: Scoring `gamma_progress` *after* the identical 8-minibatch update loop increases TV fixation **5.9×** (`0.9% -> 5.3%`) and cuts coverage from `27.9%` to `19.8%`.
- **Half-Normal Clamping Bias** *(Red-Team C1)*: Clamping `gamma_progress` sample-wise to `>= 0` increases TV trigger **4.8×** (`1.4% -> 6.7%`) and cuts AUROC (`0.561 -> 0.393`).
- **Attentional Indifference** *(Fig. 6b)*: Pushing $\gamma$ from `0.90` to `0.998` causes TV fixation to jump from `0.1%` to **`30.1%`** and goals to collapse `7,927 -> 31`.
- **$\beta_{\text{KL}}$ Phase Transition** *(Fig. 6c)*: Crossing $\beta_{\text{KL}} = 0.05$ flips $\beta$-VAE hindsight from `1.4%` to **`98.1%`** TV fixation (`99.9%` dwell).
- **Breaking Our Own `GEHC`** *(Fig. 6d)*: Slowing the oscillator to `period = 512, 1024` (exceeding `world_slow`'s ~1,100-step horizon) drives `GEHC` trap rate to **`98.4%`**! Full details in [`ADVERSARIAL_ANALYSIS.md`](ADVERSARIAL_ANALYSIS.md).

---

## Dual-GPU Hardware Scaling & Integrity Audit

<p align="center">
  <img src="diagrams/gpu_scaling_and_sympy.png" alt="Dual-GPU Scaling and Fisher-Rao Geometry" width="100%" />
</p>

| Device (`calisota`) | Architecture | `B=64` (steps/s) | `B=128` (steps/s) | `B=256` (steps/s) | `B=512` (steps/s) | Peak VRAM (`B=512`) |
|---|---|---:|---:|---:|---:|---:|
| CPU (32-thread) | x86_64 | 33,965 | 44,545 | 51,821 | — | 0 MiB |
| `cuda:0` RTX 4080 SUPER | Ada `sm_89` | 27,151 | 43,468 | 67,636 | **87,869** | 81.2 MiB |
| `cuda:1` RTX 5070 | Blackwell `sm_120` | 25,842 | 42,152 | 63,231 | **84,667** | 81.2 MiB |

> **Blackwell `sm_120` Integrity Note**: Under PyTorch `2.11.0+cu128`, `torch.bool` reductions on `cuda:1` (`RTX 5070`) exhibited intermittent corruption under sustained multi-trial load (0% on `cuda:0`). We hardened `envs.py` using `int32` / `torch.nonzero` indexing and automatically replayed all 101 flagged trials on `cuda:0` via [`experiments/repair_and_finalize.py`](experiments/repair_and_finalize.py), guaranteeing **681/681** clean verified trials.

---

## Quickstart & Reproducibility

```bash
# 1. Clone and create virtual environment (PyTorch CUDA 12.8 for Ada + Blackwell GPUs)
git clone https://github.com/danindiana/epistemic-curiosity-lab.git
cd epistemic-curiosity-lab
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python -e ".[dev]"

# 2. Run all 5 PGIS SymPy formal proofs + 21 pytest unit/invariant/GPU checks
.venv/bin/python -m epistemic_curiosity.symbolic_verify
.venv/bin/pytest -v
.venv/bin/ruff check src tests experiments

# 3. Run a fast single-GPU trial
.venv/bin/python -c "
from epistemic_curiosity.ppo import PPOConfig, run_experiment
res = run_experiment(PPOConfig(method='gehc', regime='action_triggered_tv', num_updates=40), device='cuda:0')
print(res['summary'])
"

# 4. Reproduce the full 681-run dual-GPU campaign and regenerate all 7 diagrams
.venv/bin/python experiments/run_full_suite.py --results-dir results --seeds 5
.venv/bin/python experiments/generate_diagrams.py
```

---

## Repository Layout & Session Documents

```text
epistemic-curiosity-lab/
├── README.md                          # Project overview, equations, results & reproducibility
├── SESSION.md                         # topicsystemtimedate session record
├── LITERATURE_SYNTHESIS.md            # PGIS 6-category epistemic synthesis & Final Evidence Audit
├── ADVERSARIAL_ANALYSIS.md            # Red-team audit, failure proofs & GEHC self-falsification
├── EXECUTION_LOG.md                   # Chronological command, GPU & verification log
├── LICENSE                            # MIT License
├── pyproject.toml                     # Package config, pytest & ruff settings
├── assets/
│   ├── logo.png                       # 1024x1024 custom emblem logo
│   └── logo.svg                       # Scalable vector emblem logo
├── diagrams/                          # 7 high-DPI publication figures
│   ├── architecture_gehc.png
│   ├── pgis_mechanism_taxonomy.png
│   ├── coverage_across_regimes.png
│   ├── adversarial_vulnerability_heatmap.png
│   ├── epistemic_aleatoric_separation.png
│   ├── ablation_and_redteam_sweeps.png
│   └── gpu_scaling_and_sympy.png
├── results/
│   ├── aggregated_summary.json        # Complete bootstrap-CI & Welch/MWU statistics (681 runs)
│   ├── symbolic_verification.json     # Machine-readable 5/5 SymPy proof report
│   └── gpu_scaling.json               # CPU vs RTX 4080 SUPER vs RTX 5070 scaling table
├── src/epistemic_curiosity/
│   ├── envs.py                        # CurioMazeGPU (6 adversarial regimes on CUDA)
│   ├── mechanisms.py                  # 9 PGIS-grounded curiosity engines + GEHC
│   ├── ppo.py                         # Dual-Head PPO + off-policy AUROC diagnostic probe
│   ├── symbolic_verify.py             # Executable SymPy PGIS invariant/counterexample suite
│   ├── runner.py                      # Dual-GPU parallel harness & red-team probes
│   ├── analysis.py                    # Bootstrap CIs, Welch/MWU tests & aggregation
│   └── plotting.py                    # 7-figure publication diagram generator
├── experiments/
│   ├── run_full_suite.py              # Full 681-run campaign CLI
│   ├── generate_diagrams.py           # Aggregation + diagram rendering CLI
│   └── repair_and_finalize.py         # Automated integrity auditor & cuda:0 replay tool
└── tests/
    └── test_curiosity_lab.py          # 21 symbolic, metric, invariant & GPU tests
```

---

## PGIS Provenance Bibliography

All corpus references carry explicit PGIS `paper_hash`, filename, and orthogonal provenance status (see [`LITERATURE_SYNTHESIS.md`](LITERATURE_SYNTHESIS.md) for full 6-category epistemic breakdown):

- **[P1]** `BAICS_16.pdf` — *Active World Model Learning (AWML) with $\gamma$-Progress* (ICLR 2020 BAICS) · `hash:987fba25a8457442` · **`source_verified`** (verbatim PDF attested)
- **[P2]** `Curiosity in Hindsight Intrinsic Exploration in Stochastic Environments.pdf` — Jarrett, Tallec, Altché, Mesnard, Munos, Valko · `hash:0bf040eca1be65a8` · **`source_available`** (verbatim PDF attested)
- **[P3]** `Curiosity-driven Exploration by Self-supervised Prediction.pdf` — Pathak et al. (ICML 2017) · `hash:aa44630a1af34abb` · **`source_verified`** (verbatim PDF attested)
- **[P4]** `2502.15820v2.pdf` — *Universal AI Maximizes Variational Empowerment* · `arXiv:2502.15820v2` · `hash:7c0e8857949a669a` · **`source_verified`**
- **[P5]** `d428d_7_622e_f4363fceae11f4a3576-Paper.pdf` — *NovelD: A Simple yet Effective Exploration Criterion* · `hash:38340dfc3e483d92` · **`extraction_only`** *(provenance gap disclosed)*
- **[P6]** `Variational Information Maximisation for Intrinsically Motivated Reinforcement Learning.pdf` — Mohamed & Rezende · `hash:15b647ddc19e848c` · **`extraction_only`** *(provenance gap disclosed)*
- **[P7]** `2209.08890v1.pdf` — *An Information-theoretic Perspective on Intrinsic Motivation in RL* · `arXiv:2209.08890v1` · `hash:9bc40988d0883bdf` · **`extraction_only`** *(provenance gap disclosed)*
- **[P8]** `Exploration by Random Network Distillation.pdf` — Burda et al. (ICLR 2019) · `arXiv:1810.12894` · `hash:07ceae9300d9ba58` · **`source_verified`**
