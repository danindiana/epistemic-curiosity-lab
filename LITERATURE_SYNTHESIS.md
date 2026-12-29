# PGIS Scientific Literature Synthesis & Epistemic Grounding: Artificial Curiosity

> **Provenance Watermark**: Live PaperGraph Intelligence Service (`papergraph_pgis` v0.3.0, manifest `pgis-tools-0.3.0-3ad412b313`, ranking `fundamentality_v2.1`) queried on `2026-12-29T12:10–12:12` CST (`sqlite_papers=55,085`, `neo4j_papers=55,082`, `consolidated_papers=55,066`).
>
> **Epistemic Discipline Notice**: All corpus extractions, mechanisms, equivalences, and provenance records are strictly classified under the six required PGIS epistemic categories. Lexically inferred edges (`REFERS_TO`, `IMPLEMENTS`, `MENTIONS`) are never treated as mathematical entailment or causal proof, and `STRUCTURALLY_ANALOGOUS_TO` is strictly separated from `symbolically_verified` equivalence.

---

## 1. Concept Disambiguation (`resolve_concept`)

Before expanding mechanisms or citing literature, polysemous curiosity terms were disambiguated via `resolve_concept`:

| Query Term | Selected Canonical Sense (`canonical_id`) | Verification Status | Excluded Polysemous Collisions |
|---|---|---|---|
| **Curiosity** | *Artificial Curiosity / Computational Intrinsic Motivation* (`cc_a892ef33768eddb9`, `curiosity_and_novelty`, 41 papers) | `verified_conditional` | Biological / Cognitive Epistemic Curiosity (`cc_3ce1223be9691c5c`, fMRI/EEG trivia appraisal) |
| **Learning Progress** | *Learning Progress / Compression Progress Curiosity* (`cc_8e4749243a16699c`, `curiosity_and_novelty`, 14 papers) | `verified_conditional` | Progressive Adversarial Learning (`PAL`), Progressive Granularity Learning (`PGL`), Progressive Modality Learning (`PML`) |
| **ICM** | *Intrinsic Curiosity Module (ICM)* (`cc_f57d966d84ede4b7`, `curiosity_and_novelty`, 3 confirmed papers) | `verified_conditional` | Iterated Conditional Modes (`cc_501cb3b23c8c298b`, Besag 1986 MRF MAP), Ideal Cipher Model (`cc_a97adbc1c3321209`), Independent Cause-Mechanism Assumption (`cc_e51efb00bafce81c`), ICM-LoRA (`cc_98c4e8984704556e`) |
| **RND** | *Random Network Distillation (RND)* (`cc_cf35f105a949c610`, `curiosity_and_novelty`, 3 confirmed papers) | `verified_conditional` | Relative Neighbor Density (`cc_07ac9eb84b8f646a`), Corporate/Macroeconomic Research & Development (`cc_28191c082cdcee14`) |
| **Empowerment** | *Information-Theoretic & Variational Empowerment* (`cc_380cb920ea620381`, `curiosity_and_novelty`, 6 confirmed papers) | `verified_conditional` | Patient self-management autonomy (`cc_0b2d3dacfe8d601b`), WRAAK labor framework (`cc_96d9d53a21018683`) |
| **Surprise** | *Bayesian Surprise / Epistemic Information Gain* (`cc_80d4340d07cfaffd`) vs *Shannon Surprisal* (`cc_c219c5515ec9194b`) | `verified_conditional` | Adversarial operational surprise metric (`cc_b8520f84daab0ebe`), cross-modal probit discrepancy (`cc_c68911143b8e704d`) |

---

## 2. Corpus Provenance Ledger (Verified Sources & Honest Gaps)

Every paper cited in this project is logged with its exact PGIS `paper_hash`, filename (`paper_name`), title/arXiv ID (when present), and orthogonal provenance status (`get_provenance` & `get_source_passage`):

| Ref | Paper File / Title | PGIS Hash | arXiv / DOI | Provenance & Passage Status | Core Role in This Project |
|---|---|---|---|---|---|
| **[P1]** | `BAICS_16.pdf` — *Active World Model Learning (AWML) with $\gamma$-Progress* (ICLR 2020 BAICS Workshop) | `987fba25a8457442` | — | **`source_verified`** (SHA-256 matched; **verbatim PDF passage attested**, pp. 8, 10) | Formalizes AWML, proves raw prediction error and Disagreement ensembles suffer the white-noise problem, and introduces $\gamma$-Progress EMA curiosity. |
| **[P2]** | `Curiosity in Hindsight Intrinsic Exploration in Stochastic Environments.pdf` (Jarrett, Tallec, Altché, Mesnard, Munos, Valko) | `0bf040eca1be65a8` | — | **`source_available`** (PDF on disk, hash verification deferred; **verbatim PDF passage attested**, pp. 1, 21) | Causal hindsight representations disentangling noise from novelty; introduces **Persistive Noise** (temporally autocorrelated additive noise) benchmark regime. |
| **[P3]** | `Curiosity-driven Exploration by Self-supervised Prediction.pdf` (Pathak et al., ICML 2017) | `aa44630a1af34abb` | — | **`source_verified`** (SHA-256 matched; **verbatim PDF passage attested**, pp. 3, 5) | Canonical **ICM** (inverse dynamics feature encoder + forward dynamics error), filtering passive uncontrollable noise while remaining vulnerable to action-triggered noise. |
| **[P4]** | `2502.15820v2.pdf` — *Universal AI Maximizes Variational Empowerment* | `7c0e8857949a669a` | `arXiv:2502.15820v2` | **`source_verified`** (SHA-256 matched) | Connects universal artificial intelligence and variational empowerment lower bounds. |
| **[P5]** | `d428d_7_622e_f4363fceae11f4a3576-Paper.pdf` — *NovelD: A Simple yet Effective Exploration Criterion* | `38340dfc3e483d92` | — | **`extraction_only`** (PDF missing on disk; LLM-extracted summary only — *not verbatim-attested*) | Frontier novelty-difference criterion $r_i = \max[\text{nov}(s') - \alpha\,\text{nov}(s), 0] \cdot \mathbb{I}\{N_e(s')=1\}$ addressing RND detachment. |
| **[P6]** | `Variational Information Maximisation for Intrinsically Motivated Reinforcement Learning.pdf` (Mohamed & Rezende) | `15b647ddc19e848c` | — | **`extraction_only`** (PDF missing on disk; LLM-extracted summary only — *not verbatim-attested*) | Introduces Stochastic Variational Information Maximization (SVIM) / Barber-Agakov empowerment lower bound. |
| **[P7]** | `2209.08890v1.pdf` — *An Information-theoretic Perspective on Intrinsic Motivation in Reinforcement Learning* | `9bc40988d0883bdf` | `arXiv:2209.08890v1` | **`extraction_only`** (survey extraction — *not verbatim-attested*) | Unified three-pillar taxonomy: Surprise (Information Gain), Novelty (Entropy Maximization), and Skill Learning (Mutual Information). |
| **[P8]** | `Exploration by Random Network Distillation.pdf` (Burda et al., ICLR 2019) | `07ceae9300d9ba58` | `arXiv:1810.12894` | **`source_verified`** (SHA-256 matched to `1810.12894.pdf`) | RND fixed-target state-novelty bonus + Dual-Head RND-PPO architecture (separate episodic/non-episodic value heads and running return-std reward scaling). |

> **Background Citations Outside Local Verified PDFs**: Ensemble Disagreement (Pathak et al., 2019) is cited verbatim via `[P1]` (`BAICS_16.pdf`, p. 10, Eq. 6); Bayesian Surprise / VIME (`mech_bayesian_surprise_info_gain`) and Information-Geometric $\alpha$-Divergence Curiosity (`mech_info_geom_alpha_curiosity`) are grounded via PGIS `symbolically_verified` formal mechanism records (`G_3`/`G_4`) and independently re-verified in `symbolic_verify.py`.
>
> **Honest Implementation Approximation Disclosures (Red-Team Hardened)**:
> - `HindsightCuriosityModule` and `GEHC`'s hindsight block implement a **$\beta$-VAE Hindsight Bottleneck Approximation** ($q_\psi(z \mid s, a, s')$ regularized against $\mathcal{N}(0,I)$ with ELBO intrinsic reward $\text{MSE}_{\text{rec}} + \beta_{\text{KL}} D_{\text{KL}}$) rather than Jarrett et al.'s contrastive InfoNCE mutual-information invariance critic $I(Z_{t+1}; X_t, A_t)$.
> - `GEHC`'s Fisher-Rao geodesic term is a **bounded random-prototype prediction-shift surrogate** $d_{\text{FR}}(b_{\text{old}}, b_{\text{new}})$ inspired by `mech_geodesic_belief_surprise`, not an exact Bayesian posterior update over dynamics parameters.
> - `VariationalEmpowermentModule` and `GEHC`'s empowerment gate compute 1-step behavioral action-state MI $I_\pi(A; S' \mid s_t)$ rather than $k$-step channel capacity $\max_p I(A_{1:k}; S_{t+k} \mid s_t)$, which down-weights *passive* uncontrollable noise but remains high on *action-triggered* Noisy TVs.

> **Honest Provenance Gap Disclosure**: `[P5]`, `[P6]`, and `[P7]` are currently `extraction_only` in the local PGIS SQLite store (original PDFs unavailable on disk at query time). Their mathematical mechanisms (`mech_variational_empowerment`, `mech_bayesian_surprise_info_gain`) are independently verified via PGIS SymPy records and our own executable SymPy suite (`symbolic_verify.py`), while paper-specific empirical claims from `[P5]`–`[P7]` are treated as unverified extracted summaries rather than verbatim attested passages. Furthermore, the Tenstorrent Grayskull NMI live-embedding coprocessor returned `degraded: true` during `counterevidence_search`; all counterevidence below is grounded in PGIS symbolic `find_counterevidence` (`G_4` verified scientific adjudications) and verbatim passages.

---

## 3. Formal Mechanisms & Epistemic Categorization

### Category 1 — Directly Supported / Symbolically Verified Claims

All five mathematical properties below are `symbolically_verified` in PGIS and **independently re-verified** by our executable SymPy verifier (`src/epistemic_curiosity/symbolic_verify.py`, 5/5 PASS):

1. **White-Noise Fixation Contrast (`srel_7b79a84091cd750e`, `mech_learning_progress_gamma` vs `mech_icm_prediction_error`)**:
   - On stationary irreducible white noise $Y \sim \mathcal{N}(\mu, \sigma_a^2)$ with $\sigma_a > 0$ and a Bayes-optimal predictor $\hat{y} = \mu$:
     $$\mathbb{E}\!\left[(Y - \hat{y})^2\right] = \sigma_a^2 > 0 \quad (\text{witness at } \sigma_a = 2:\; 4 > 0)$$
   - In contrast, stationary **$\gamma$-Progress** yields $\mathbb{E}[\mathcal{L}(\theta_{\text{old}}, Y) - \mathcal{L}(\theta_{\text{new}}, Y)] = 0$, and conjugate Gaussian **Bayesian Information Gain** $I(Y; \Theta) = \frac{1}{2}\log(1 + \sigma_e^2/\sigma_a^2) \to 0$ as epistemic variance $\sigma_e \to 0$ for any $\sigma_a > 0$.
   - *Verbatim passage confirmation*: `[P1]` (`BAICS_16.pdf`, p. 10) states that adversarial prediction-error reward $r = -\log \omega_\theta(s'|s,a)$ is *"perpetually high when the target is unlearnable by the model class... As a result, the curious agent suffers from the white noise problem (Schmidhuber, 2010), i.e it endlessly fixates on unlearnable stimuli."*

2. **Exchangeable Order-Swap Refutation of Unconditional $\gamma$-Progress $\equiv$ Bayesian IG (`srel_a5c4e8b6ed406039`)**:
   - Under a conjugate Gaussian model $\theta \sim \mathcal{N}(\mu_0, \sigma_0^2)$, $y_t \mid \theta \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(\theta, \sigma_a^2)$, swapping exchangeable observations $D_A = (y_1, y_2)$ vs $D_B = (y_2, y_1)$ yields **identical posteriors** ($\mu_2^A = \mu_2^B$, $C_{\text{IG}}^A = C_{\text{IG}}^B$), yet strictly different EMA shadows:
     $$\bar{\theta}_2^A - \bar{\theta}_2^B = \gamma(1-\gamma)\frac{\sigma_0^2}{\sigma_0^2 + \sigma_a^2}(y_1 - y_2) \neq 0$$
   - Moreover, 1-step out-of-sample predictive log-loss reduction strictly trails parameter-space information gain by the Data Processing Inequality gap:
     $$I(\theta; y) - I(y'; y) = \frac{1}{2}\log\!\left(1 + \frac{\sigma_{\text{post}}^2}{\sigma_a^2}\right) > 0.$$
   - **Disposition (`evaluate_mechanism_pair`)**: `conditionally_equivalent` — holds *only* under history synchronization to exact prior predictive, strictly proper log-scoring, and stationarity.

3. **Fisher-Rao Geodesic Belief Surprise (`mech_geodesic_belief_surprise`, `srel_a49964b56181e1b1`)**:
   - On the discrete categorical simplex $\Delta^{n-1}$:
     $$d_{\text{FR}}(p, q) = 2\arccos\!\left(\sum_{i=1}^n \sqrt{p_i q_i}\right) \in [0, \pi], \qquad H^2(p, q) = 1 - \cos\!\left(\frac{d_{\text{FR}}(p, q)}{2}\right)$$
   - Locally matches KL divergence to second order in the simplex interior:
     $$\lim_{\delta \to 0^+} \frac{d_{\text{FR}}(p, p+\delta)^2}{2\, D_{\text{KL}}(p+\delta \,\|\, p)} = 1$$
   - Globally, $d_{\text{FR}}$ is a **bounded true metric** obeying the triangle inequality even at simplex boundaries ($d_{\text{FR}} \le \pi$), whereas $D_{\text{KL}}$ is unbounded, asymmetric, and violates the triangle inequality (explicit witness: $p=(0.1,0.9), r=(0.5,0.5), q=(0.9,0.1)$ gives $D_{\text{KL}}(p\|q)=1.7578 > D_{\text{KL}}(p\|r)+D_{\text{KL}}(r\|q)=0.8789$).
   - **Boundary constraint**: Strictly applies to discrete simplex $\Delta^{n-1}$; continuous Gaussian manifolds obey hyperbolic $\mathbb{H}^2$ geometry, NOT $2\arccos(\text{BC})$.

4. **Information-Geometric $\alpha$-Divergence Curiosity (`mech_info_geom_alpha_curiosity`)**:
   - $f_\alpha(x) = \frac{x^{\alpha+1} - 1}{1 - \alpha^2}$ evaluated at $x = p_\pi(s)^{-1}$ is strictly concave for $\alpha \in (-1, 0)$, continuously recovers Shannon surprisal $\frac{1}{2}(-\log p_\pi(s))$ as $\alpha \to -1$, and recovers count-based $1/\sqrt{N}$ bonus $\frac{4}{3}(p_\pi(s)^{-1/2} - 1)$ at $\alpha = -1/2$.

5. **Variational Empowerment Barber-Agakov Lower Bound (`mech_variational_empowerment`)**:
   - $\mathcal{E}_\phi(s_t) = \mathbb{E}_{p(a, s' \mid s_t)}[\log q_\phi(a \mid s', s_t) - \log p(a \mid s_t)] \le \max_{p(a \mid s_t)} I(A; S' \mid s_t)$ with exact nonnegative tightness gap $\mathbb{E}_{s'}[D_{\text{KL}}(p(a \mid s', s_t) \,\|\, q_\phi(a \mid s', s_t))] \ge 0$, vanishing identically on passive uncontrollable channels ($I(A; S') = 0$).

### Category 2 — Logically Derived Conclusions (Design of `GEHC`)

From the verified failure boundaries above, we deduce that no single existing mechanism simultaneously resists all four adversarial pathologies:
- **ICM & RND & NovelD** are vulnerable to **action-triggered high-entropy stochasticity** (where the agent's action causally produces fresh unique noise frames).
- **Single-timescale $\gamma$-Progress** is immune to stationary white noise, but vulnerable to **non-stationary periodic oscillators / catastrophic forgetting cycles** (where re-learning old patterns creates perpetual progress spikes) and to **in-sample scoring bugs** if $\theta_{\text{new}}$ is updated before scoring $x_t$.
- **Fixed-$\beta$ Hindsight Curiosity** filters persistive and action-triggered noise, but risks **hindsight shortcut collapse** (if $\beta_{\text{KL}}$ is too small, $z_t$ absorbs learnable complexity) or **noise leakage** (if $\beta_{\text{KL}}$ is too large).
- **Variational Empowerment** ignores passive noise and seeks controllable states, but is conservative rather than frontier-seeking on its own.

Therefore, composing **(1) Dual-Lagrange Adaptive-Capacity Hindsight Bottleneck** + **(2) Dual-Timescale ($\gamma_{\text{fast}}, \gamma_{\text{slow}}$) Pre-Update $\gamma$-Progress** + **(3) Bounded Fisher-Rao Geodesic Prototype Belief Surprise** + **(4) Barber-Agakov Empowerment Competence Gating** yields our novel **GEHC** mechanism — with every single component isolated for ablation and red-team falsification.

### Category 3 — Structural Analogies (Explicitly NOT Equivalences)

- `ICM` $\leftrightarrow$ `RND`: PGIS `evaluate_mechanism_pair` returns **`structurally_analogous`** (not equivalent). ICM measures feature-space transition prediction error; RND measures deterministic state-novelty distillation error.
- `Variational Empowerment` $\leftrightarrow$ `Bayesian Surprise (VIME)`: `STRUCTURALLY_ANALOGOUS_TO` (`human_reviewed`, `verified_conditional`). Both maximize mutual information, but Empowerment maximizes *action-to-state controllability* $I(A_{1:k}; S_{t+k} \mid s_t)$ while VIME maximizes *observation-to-parameter information gain* $I(S'; \Theta \mid s, a, \mathcal{D})$.
- `Geodesic Belief Surprise` $\leftrightarrow$ `Information-Geometric Alpha-Divergence Curiosity`: `STRUCTURALLY_ANALOGOUS_TO` — shared information-geometric ancestry, distinct objects (belief-manifold geodesic vs state-occupancy $f$-divergence).

### Category 4 — Unverified Hypotheses & Candidate Mappings

- Cross-domain NMI search (`cross_domain_search` on `mech_learning_progress_gamma`) surfaced candidate analogies to Expected Improvement (`EI`, cosine `0.315`), instantaneous NLL reduction (`PFP`, `0.314`), and slow EMA target encoders in storage/representation systems (`EMA`, `0.281`). These are unverified `ConceptSense` analogies (`< 0.35` cosine) and are NOT claimed as formal equivalences.
- Our novel `GEHC` dual-shadow anti-oscillation guard ($\min(\Delta\mathcal{L}_{\text{fast}}, \Delta\mathcal{L}_{\text{slow}})$) is an **empirical hypothesis** tested and adversarially challenged in `ADVERSARIAL_ANALYSIS.md` — not a proven theorem.

### Category 5 — Contested Propositions & Failure Regimes

- **Ensemble Disagreement on Stochastic Targets**: `[P1]` (`BAICS_16.pdf`, p. 10, verbatim) contests the assumption that ensemble variance eliminates the white-noise problem, noting that *"for complex target functions all members of the ensemble do not converge to a single model and as a result the white noise problem persists."*
- **Persistive vs I.I.D. Pixel Noise**: `[P2]` (`Curiosity in Hindsight`, p. 21, verbatim) notes that prior non-additive or non-persistive noise benchmarks are artificially easy for learned encoders to ignore, whereas additive temporally correlated **Persistive Noise** breaks standard self-supervised curiosity (`BYOL-Explore`).
- **Attentional Indifference in $\gamma$-Progress**: PGIS `mech_learning_progress_gamma` documents that mistuning $\gamma$ causes attentional indifference (too small: $\theta_{\text{old}}$ tracks $\theta_{\text{new}}$ too quickly; too large: stale reference fails to reflect current progress).

### Category 6 — Unknown Information & Coverage Gaps

- PGIS corpus consolidation covers 55,066 / 55,085 papers with 1,591 consolidated `FormalMechanism` records (coverage is incremental).
- Three cited references (`[P5]` NovelD, `[P6]` Mohamed & Rezende SVIM, `[P7]` arXiv:2209.08890v1) lack local PDF text in PGIS (`extraction_only`).
- Our empirical benchmark (`CurioMaze-GPU`) uses structured 48-dim GPU-vectorized observations rather than raw Atari/Montezuma pixel frames; findings establish mechanism behavior under controlled stochasticity/non-stationarity regimes and should not be extrapolated uncritically to high-resolution visual RL without pixel-encoder testing.

---

## 4. Six-Point PGIS Final Evidence Audit

1. **Support check**: All 5 core theoretical claims are backed by PGIS `symbolically_verified` records + our independent SymPy suite (`symbolic_verify.py`); key empirical critiques are backed by verbatim passages from `[P1]`–`[P3]`.
2. **Real paper provenance**: Every citation uses explicit `paper_name`, `paper_hash`, `title`/`arXiv` from PGIS Provenance (`P`), never concept names.
3. **Polysemy disambiguation**: `Curiosity`, `Learning Progress`, `ICM`, `RND`, `Empowerment`, and `Surprise` were explicitly resolved via `resolve_concept` before expansion.
4. **Analogy vs Equivalence separation**: `ICM <-> RND` and `Empowerment <-> VIME` are explicitly labeled `STRUCTURALLY_ANALOGOUS_TO`, while `gamma-Progress <-> Bayesian IG` is strictly `conditionally_equivalent` with its SymPy refutation counterexample preserved.
5. **Assumptions & failure boundaries preserved**: Pre-update scoring order, discrete simplex boundary for Fisher-Rao, stationarity for $\gamma$-Progress, and hindsight bottleneck capacity limits are all explicitly retained and empirically tested.
6. **Provenance gaps honestly reported**: `extraction_only` papers (`[P5]`–`[P7]`), Grayskull coprocessor degradation during `counterevidence_search`, and 48-dim vs pixel-observation scope boundaries are explicitly disclosed.
