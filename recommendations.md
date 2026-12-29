# Recommendations: Adversarial Review of Epistemic Curiosity Lab

**Reviewed commit:** `89559d2` · **Review date:** 2026-12-29 · **Scope:** all tracked source, tests, experiments, docs, and the local raw result files (`results/main_matrix.json`, `results/gehc_ablations.json`, `results/adversarial_probes.json`, which are present on disk but git-ignored).

This review treats the repository the way a hostile referee would. It does not repeat `ADVERSARIAL_ANALYSIS.md`. It looks for problems that review missed, including problems in the fixes it made. Every quantitative claim below was recomputed from the raw JSON or by running the code, using scripts like the ones described in [Appendix A](#appendix-a--how-the-evidence-in-this-document-was-produced).

What was confirmed working: `pytest` passes 21/21, `ruff check` is clean, all 5 SymPy checks pass, and the result files are internally consistent with `aggregated_summary.json`. The problems below are about **what those checks actually show** and **whether the experiments support the conclusions drawn from them**.

---

## 0. Executive summary

| # | Severity | Finding | Consequence |
|---|---|---|---|
| 1 | **CRITICAL** | **Which GPU ran a trial changes the result, and that variable is uncontrolled.** Identical `(config, seed)` pairs reproduce exactly on the same GPU but diverge completely across GPUs (e.g. 15,880 vs 0 goals). The GPU was assigned by queue order, and 101 trials were later moved from cuda:1 to cuda:0. | Seed-level outcomes are partly an artifact of scheduling. Several headline numbers and the "641×" ablation claim are driven by this. |
| 2 | **CRITICAL** | **The final dataset mixes two code versions.** 169 cuda:1 trials were produced by the *pre-hardening* `envs.py`; the 101 repaired trials used the *post-hardening* code. The committed code reproduces neither set exactly. | The dataset is not reproducible from any single commit. |
| 3 | **CRITICAL** | **The cuda:1 corruption diagnosis does not explain the symptom.** An AUROC above 1.0 cannot come from a corrupted boolean reduction in the env. It requires non-{0,1} label values, i.e. corrupted tensor memory. The un-flagged cuda:1 runs may be silently corrupted too. | All 169 retained cuda:1 trials are suspect. |
| 4 | **CRITICAL** | **`fisher_rao_geodesic_distance` is not the Fisher-Rao distance.** It returns about 0.71× the true value (≈1/√2) everywhere except at the two endpoints, which happen to be the only cases the tests check. The SymPy "proof" verifies `2·acos(BC)`, a different formula from the one the code runs. | The "exact" and "symbolically verified" claims for GEHC's geodesic term are false. |
| 5 | **HIGH** | **Outcomes are bimodal (solved or not), yet they are reported as means.** In solved runs `total_full_goals` is about 13k–18k; in unsolved runs it is about 0–100. A 5-seed mean is effectively (solve count) × 15k. | Ratios such as 641× and 9,902-vs-31 are meaningless. Solve rate with a binomial CI is the correct statistic. |
| 6 | **HIGH** | **Episodic coverage is confounded with success.** Solved runs converge to coverage ≈ 0.25, the shortest-path length. The metric penalizes solving the task. | "Coverage ↑" comparisons are not an exploration measure once a policy exploits. |
| 7 | **HIGH** | **The headline GEHC results do not hold up.** Extrinsic-only PPO solves 3/5 seeds of `action_triggered_tv`. GEHC solves 1–2/5 in 4 of 6 regimes, where NovelD and Ensemble solve 5/5. Of 144 significance tests, 31 have raw p<0.05 and 5 survive Holm correction. | The README's framing of GEHC as best on the TV and oscillator regimes is not supported. |
| 8 | **HIGH** | **NovelD uses privileged information.** Its episodic count comes from ground-truth `(cell_id, has_key)`, which ignores all noise channels by construction. | NovelD's "shocking" robustness to the noisy TV is built into the setup, not discovered. |
| 9 | **HIGH** | **The off-policy AUROC probe is mislabelled and confounded.** Deterministic, learnable oscillator transitions are labelled "aleatoric", the frontier label never expires, the negative class is a single state, and the probe only ever shows oscillator matrix 0. | AUROC values for the oscillator regime are uninterpretable, and the others are weak evidence. |
| 10 | **HIGH** | **The slow-oscillator breakpoint is misexplained.** With 4,800 env steps per run, periods 1024 and 2048 never or almost never revisit a matrix, so there is no prior mapping to "forget". | The failure analysis in §3.1 of `ADVERSARIAL_ANALYSIS.md` must be rewritten. |
| 11 | **HIGH** | **GEHC has encoder–shadow mismatch and an inconsistent reward.** Its EMA world-model shadows are fed `z` from the *current* hindsight encoder. Its reward also omits the KL term that the C2 fix made mandatory for the baseline. | Causes positive progress bias under encoder drift and an unfair asymmetry against the baseline. Likely explains the hindsight ablation results. |
| 12 | **MEDIUM** | **The SymPy checks are mostly tautologies or textbook identities that are never connected to the code.** Check 1 computes `x − x = 0`. Check 4 (α-divergence) verifies a function that is not implemented anywhere. | The "5/5 Proofs Verified" badge overstates what was shown. |
| 13 | **MEDIUM** | **The β-sweep "phase transition" follows directly from the reward formula**, `r = rec + β·KL_sum`: the reward pays for the information content of the noise. It is not an emergent property of the β-VAE. | The conclusion should be reframed. |
| 14 | **MEDIUM** | **The GEHC `no_gamma_progress` ablation substitutes rather than removes.** It replaces progress with raw hindsight prediction error. | The ablation attributes the failure of the substitute signal to the missing component. |
| 15 | **MEDIUM** | **The white-noise regression test runs on degenerate inputs.** With all-zero `obs`, the variance floor is 1e-6 and `next_obs` saturates at ±5. | The C1 regression test does not test the case it claims to test. |
| 16 | **MEDIUM** | **The study is underpowered and has many researcher degrees of freedom.** It uses 3 seeds for all probes, ≥9 GEHC hyperparameters chosen on the evaluation regimes, and baselines at defaults. | High false-discovery risk. |
| 17 | **LOW–MEDIUM** | **Engineering issues:** the runner can hang forever, results are written only at the end of each suite, raw data is git-ignored, there is no lockfile, the GPU benchmark has no warmup, and more. | Fragility and poor reproducibility. |

Sections 1–6 explain each finding with evidence and a concrete fix. Section 7 is a prioritized action plan.

---

## 1. Data integrity & reproducibility (CRITICAL)

### 1.1 The GPU a trial ran on changes its outcome, and it was never controlled

**Evidence.** The main matrix and the ablation suite both contain `gehc` with an empty override set (`gehc_full`). They are byte-identical configurations: `config` dicts differ only in `mech_overrides: None` vs `{}`. Comparing the two seed by seed:

| Regime | Seed | Device (main / abl) | Goals (main / abl) |
|---|---|---|---|
| action_triggered_tv | s0 | cuda:0 / cuda:0 | 15,880 / 15,880 ✅ identical |
| action_triggered_tv | s1 | cuda:1 / cuda:1 | 15,627 / 15,627 ✅ identical |
| action_triggered_tv | **s3** | **cuda:1 / cuda:0** | **13,639 / 0** ❌ |
| persistive_noise | **s1** | **cuda:0 / cuda:1** | **2 / 15,681** ❌ |
| persistive_noise | **s4** | **cuda:0 / cuda:1** | **103 / 3** ❌ |
| deceptive_hindsight_siphon | **s1** | **cuda:1 / cuda:0** | **6,531 / 1** ❌ |
| deceptive_hindsight_siphon | **s2** | **cuda:0 / cuda:1** | **0 / 8** ❌ |

Every same-device pair matches exactly; every cross-device pair diverges. Runs are therefore deterministic *per device*, and the device acts like a second hidden seed. That by itself is ordinary floating-point divergence: different SMs and different kernel choices, amplified by chaotic RL dynamics. The problem is how the study handled it:

1. **The GPU was assigned by queue order** (`runner.py` `run_batch_parallel`), so it varies uncontrollably between suites. cuda:1 ran 87/270 main trials, 34/120 ablation trials, and 48/277 probes.
2. **Solve rates differ by device:** 63.9% of trials solve on cuda:1 vs 47.6% on cuda:0. This is partly a selection effect because of which tasks landed where, but it shows the two devices are not exchangeable.
3. **The repair step moved 101 trials from cuda:1 to cuda:0**, systematically changing the device mix of whichever cells contained a flagged trial.
4. **Comparisons across suites are invalid.** `ADVERSARIAL_ANALYSIS.md` §3.2 contrasts `gehc_full` siphon goals of 1,312 (main matrix) with 8.0 (ablation batch), and derives the "641× higher in ablation" figure from the latter. The discrepancy is entirely explained by s1 and s2 running on different GPUs in the two suites. Likewise the README headline "GEHC 0.1% / 12,243 goals on action-triggered TV" includes s3 = 13,639 from cuda:1; the cuda:0 re-run of the same seed gives 0.

**Recommendations.**
- **R1.1** Re-run the entire campaign on a single device type. Or, if both GPUs are used, make the device part of the design: run every `(config, seed)` on both GPUs, or block by device and report it as a factor.
- **R1.2** Record `device`, `gpu_name`, `torch.__version__`, CUDA/driver version, and the **git SHA** in each result record. The device is recorded now; the SHA is not.
- **R1.3** Add a determinism test: run the same config twice on the same device and assert identical summaries. This currently holds and should be locked in. Optionally enable `torch.use_deterministic_algorithms(True)` with `CUBLAS_WORKSPACE_CONFIG=:4096:8` and measure the throughput cost.
- **R1.4** Remove every cross-suite comparison (main vs ablation, `probe_preorder` vs `probe_clamp` controls) unless the runs share device and code version. The same `gamma_progress` / `action_triggered_tv` control appears in `ADVERSARIAL_ANALYSIS.md` §2.1 as both "27.9% / 0.9%" and "29.9% / 1.4%". That gap is a symptom of the same issue plus different seed counts.
- **R1.5** Treat the device-induced divergence as evidence: if a GPU swap flips a run between "solves" and "never solves", seed-level variance is enormous, and 3–5 seeds cannot resolve the differences being claimed (§3).

### 1.2 The final dataset comes from two different code versions

**Evidence.** According to `EXECUTION_LOG.md`, the campaign ran 12:31–13:37, the `envs.py` hardening (`int32` counts, `torch.nonzero` indexing) happened 13:37–13:55, and only then were the 101 flagged trials re-run. The 169 retained cuda:1 trials (and all 566 cuda:0 originals) therefore come from the pre-hardening code, while the repaired trials come from the post-hardening code. The commit contains only the post-hardening code.

The hardening is probably numerically neutral on cuda:0, since `nonzero` indexing and boolean-mask indexing have the same semantics. But "probably" is not good enough when the stated purpose of the change was to alter behaviour on cuda:1.

**Recommendations.**
- **R1.6** Re-run everything from one tagged commit (the same action as R1.1). Until then, add a prominent disclosure to `README.md` and `ADVERSARIAL_ANALYSIS.md`.
- **R1.7** Have `run_experiment` embed `git rev-parse HEAD` and a `git diff --stat` hash into `config`. Have the runner refuse to start from a dirty tree unless `--allow-dirty` is passed.

### 1.3 The cuda:1 "bool-reduction corruption" diagnosis does not fit the evidence

**Evidence.** The repair criterion `_needs_repair` flags `AUROC > 1`. `_binary_auroc` (`ppo.py`) runs **on CPU in NumPy**. Given labels in {0,1}, a rank-sum AUROC is mathematically bounded in [0,1]: the rank sum of the positives lies between `n_pos(n_pos+1)/2` and `n_pos(n_pos+1)/2 + n_pos·n_neg`. A value above 1 needs `n_pos + n_neg < len(scores)`, meaning **some label values were neither 0 nor 1**. The labels are created by `torch.cat([torch.zeros(...), torch.ones(...)])` on the GPU. So the symptom points to corrupted GPU memory in a tensor that involves no boolean reduction at all.

Possible causes include a driver or kernel bug, an out-of-bounds write elsewhere, or a memory-pressure problem with concurrent processes. Whatever the cause, it is **not confined to bool reductions**, and the detector only catches gross symptoms (crashes and impossible AUROC). Corruption of positions, rewards, `has_key`, or visit counts would pass the audit silently. The statement "681/681 100% numerically verified clean runs" is not justified.

**Recommendations.**
- **R1.8** Quarantine all 169 retained cuda:1 trials, or re-run them on cuda:0 and compare.
- **R1.9** Write a minimal standalone reproducer (env stepping plus label construction in a loop, compared against a CPU reference) before attributing the fault to `sm_120` or the driver. Without one, "hardware/runtime kernel anomaly isolated 100% to cuda:1" is a hypothesis, not a finding. Run `compute-sanitizer --tool memcheck` on a short run.
- **R1.10** Add invariant checks inside the env during runs: `labels ∈ {0,1}`, `0 ≤ row,col < 13`, no agent inside a wall, `ep_visits.sum()` equals the step count since reset, `0 ≤ AUROC ≤ 1`. Fail loudly instead of repairing after the fact.
- **R1.11** Do not count the 14 `gpu_scaling` benchmark rows as "trials" in the "681" total. They are short, 6-update throughput probes. The scientific campaign has 667 trials.

### 1.4 Raw data is not in the repository

`.gitignore` excludes the three raw JSON files, about 29 MB in total. `aggregated_summary.json` cannot be regenerated or audited from the repo, and nobody can rerun the analyses in this review without the local files.

- **R1.12** Publish the raw results: gzip compresses them about 10×, so they fit in git, git-LFS, or a Zenodo/HF dataset with a DOI. Add a `results/README.md` with the schema and checksums.
- **R1.13** Write results incrementally as JSONL, one line per finished trial (see §6.1), so partial campaigns survive crashes and can be audited.

---

## 2. Mathematical & implementation correctness

### 2.1 `fisher_rao_geodesic_distance` computes the wrong quantity (CRITICAL)

**Location:** `mechanisms.py:652–665`. **Claim in the docstring:** "Exact Fisher-Rao Riemannian geodesic distance … `d_FR(p,q) = 2·arcsin(sqrt(0.5·Σ(√pᵢ − √qᵢ)²))`."

**Derivation.** Let `BC = Σ√(pᵢqᵢ) = cos θ`. Then `Σ(√pᵢ − √qᵢ)² = 2 − 2BC`, so the code computes `2·arcsin(√(1 − cos θ)) = 2·arcsin(√2·sin(θ/2))`. The Fisher-Rao distance on the simplex (with the `2·acos(BC)` convention used in `symbolic_verify.py:177`) is `2θ = 4·arcsin(‖√p − √q‖/2)`. The two agree only at θ = 0 and θ = π/2, where both give 0 and π. For small θ the code returns `√2·θ` instead of `2θ`.

**Empirical check** (10,000 random 16-category pairs): code/true ratio min 0.708, median 0.714, max 0.740; near-identical pair ratio 0.724.

**Why the tests did not catch it.** `test_fisher_rao_metric_axioms` checks only `d(p,p) = 0`, symmetry, the π bound, the triangle inequality, and the orthogonal one-hot case `= π`. All of those hold for any monotone concave rescaling, and the two endpoint checks are exactly where the formulas coincide.

**Impact.** The quantity is still a valid bounded dissimilarity, so GEHC is not broken, but:
- The README, docstrings, and `ADVERSARIAL_ANALYSIS.md` H2 call it "exact".
- SymPy check 3 proves `lim d_FR²/(2·KL) = 1` for `2·acos(BC)`. For the implemented function the limit is ½. The "symbolically verified" label does not apply to the code.
- The geodesic term has effectively about 0.71× the stated weight `gehc_geodesic_weight = 0.25`.

**Fix.**
```python
def fisher_rao_geodesic_distance(p, q, eps=1e-8):
    p = p.clamp_min(eps); p = p / p.sum(-1, keepdim=True)
    q = q.clamp_min(eps); q = q / q.sum(-1, keepdim=True)
    half_chord = 0.5 * (p.sqrt() - q.sqrt()).norm(dim=-1)        # = sin(θ/2), θ = acos(BC)
    return 4.0 * torch.asin(half_chord.clamp(0.0, 1.0 / math.sqrt(2.0)))  # = 2·acos(BC) ∈ [0, π]
```
This is exactly zero at p = q, has a finite gradient away from p = q, and matches `2·acos(BC)`.
- **R2.1** Apply the fix. Add a test asserting `allclose(code, 2*acos(BC))` on random interior pairs. Change SymPy check 3 to verify **the implemented expression** symbolically (e.g. `sp.simplify(impl_expr - 2*sp.acos(bc)) == 0` on the binary simplex), not a separate formula.
- **R2.2** Rerun every GEHC configuration after the fix, since its reward changes.

### 2.2 GEHC: encoder–shadow mismatch creates spurious "progress" (HIGH)

**Location:** `mechanisms.py:767–791, 856–866`. The EMA shadows `world_fast` and `world_slow` track `world_new`. **The hindsight encoder has no shadow.** At scoring time, `z_eval` comes from the *current* encoder and is fed to all three world models. The shadows were trained, on average, against `z` produced by older encoder weights. Whenever the encoder drifts, `L_fast(z_now)` and `L_slow(z_now)` are evaluated off-distribution and tend to exceed `L_new(z_now)`. The result is **positive "progress" with no real learning**, which is the same bias family as C1, re-introduced through a different route.

`obs_rms` drifts in the same way for every shadow-based method (`gamma_progress` and `gehc`): shadows trained under old normalization statistics are scored under new ones.

This is a plausible mechanistic explanation for the reported finding that `gehc_no_hindsight` beats `gehc_full` on `deceptive_hindsight_siphon` and `persistive_noise`. The current explanation (hindsight "shortcut collapse") has not been isolated from it.

**Recommendations.**
- **R2.3** Either keep EMA shadows of the encoder too and score each shadow world model with its paired shadow encoder, or compute the progress term with `z = 0` / prior samples only, which the 15% prior dropout already supports.
- **R2.4** Add a stationary-noise test for `gehc` like the `gamma_progress` one, with hindsight enabled and the encoder training. The signed progress mean should vanish. The likely outcome is a positive bias.
- **R2.5** Make the normalizer drift explicit: freeze `obs_rms` after a warmup period, or store and re-apply the normalization statistics alongside the shadow weights.

### 2.3 GEHC reward omits the KL term that C2 declared mandatory (HIGH)

C2 states that leaving the KL/invariance term out of the hindsight intrinsic reward "violates Jarrett et al. Eq. 12 & Theorem 1", and adds `β·KL` to `HindsightCuriosityModule`'s reward. GEHC computes `kl` (`mechanisms.py:771`) but **does not use it in the reward** (`mechanisms.py:833`). Either the C2 argument is right and GEHC is mis-specified, or it is wrong and the baseline was changed for the worse. In either case the comparison is asymmetric, and the asymmetry happens to favour GEHC, given the β-sweep results in §2.5.

- **R2.6** Pick one formulation, justify it, and apply it to both modules. Report both variants if the choice matters.

### 2.4 GEHC dual ascent can push β into the regime the paper calls catastrophic (MEDIUM)

`log_beta` is adjusted every minibatch toward `KL_sum = 4.0` nats, with a clamp of `[0.001, 1.0]` (`mechanisms.py:905–910`). The `probe_beta` sweep finds β ≥ 0.05 catastrophic for the baseline. Nothing prevents GEHC's β from going there: if the encoder carries more than 4 nats, β rises toward 1.0. `gehc_beta` is logged in the full history but **dropped from the compact history** that gets saved (`runner.py` `_worker_loop`), so it cannot be checked after the fact.

- **R2.7** Keep `gehc_beta`, `gehc_kl_mean`, `gehc_prog_mean`, `gehc_fisher_rao_mean`, and `gehc_emp_gate_mean` in the compact history and plot their trajectories.
- **R2.8** Justify `target_kl = 4.0` nats. For comparison, a 4-mode decoy carries log 4 ≈ 1.39 nats and a σ = 2 Gaussian over 16 dimensions carries far more.

### 2.5 The β-VAE "phase transition" follows directly from the reward formula (MEDIUM)

`HindsightCuriosityModule` reward = `rec_err + β·KL`, where `rec_err` is a **mean** over 48 dimensions and `KL` is a **sum** over 16 latent dimensions (`mechanisms.py:543–545`). On a TV transition the encoder can only reconstruct fresh noise by putting it into `z`, which raises KL. The reward then pays the agent roughly β × (information content of the noise). Once β·KL outweighs `rec_err`, the noisy TV becomes the highest-reward state. That outcome is **determined by the reward definition**, not an emergent instability of β-VAEs, and the dimension-scaling mismatch (mean vs sum) sets where the "transition" happens.

The explanation in `ADVERSARIAL_ANALYSIS.md` §2.3 ("KL penalizes exogenous noise bits") describes the *loss*. In the *reward*, the same term **pays** for noise bits.

- **R2.9** Reframe the finding: "adding the posterior KL to the intrinsic reward makes the reward an information-content bonus, which noise maximizes."
- **R2.10** Implement the actual mechanism from Jarrett et al.: an invariance or independence critic that forces `z ⟂ (s, a)`, with the reward being only the hindsight-conditioned prediction error. Report it alongside the β-VAE proxy. Keep the existing β-VAE as a named, clearly labelled ablation (`hindsight_bvae_proxy`).
- **R2.11** Normalize KL and reconstruction consistently (both per-dimension means, or both sums) and repeat the sweep, to show whether the transition point is a scaling artifact.

### 2.6 `variational_empowerment` solves 0/5 seeds in all 6 regimes (MEDIUM)

It is the only method with zero solves anywhere, worse than `no_curiosity`. That pattern suggests an implementation or reward-scale pathology, not a scientific finding. Two likely causes:
- The pointwise reward `log q(a|s,s') − log p(a|s)` is policy-dependent (`p` learns the policy's action marginal), so a deterministic policy drives both terms to 0. Combined with `RunningReturnScaler` on a signed reward, the reward can be dominated by negative values that push the agent toward degenerate behaviour.
- The method measures `I_π(A; S' | s)` under the current policy, not channel capacity (the literature synthesis acknowledges this).

- **R2.12** Diagnose before reporting: the sign distribution of the raw reward, policy entropy over time, and per-state reward maps. If the method is simply broken in this setup, say so and leave it out of the rankings.

### 2.7 The GEHC `no_gamma_progress` ablation is a substitution, not a removal (MEDIUM)

With `gehc_use_gamma_progress=False`, `prog_term = loss_new` (`mechanisms.py:789–791`): the raw hindsight-conditioned prediction error, which is a known noisy-TV magnet. The "catastrophic collapse" seen in this ablation therefore measures **adding raw prediction error**, not **removing γ-progress**.

- **R2.13** Add a true removal (`prog_term = 0`, leaving geodesic × gate) and keep the current variant under an honest name such as `gehc_progress→raw_error`.

### 2.8 Minor mechanism issues

- **ICM vulnerability is designed into the environment.** The TV channel-0 marker (`1.5 + 0.5·noise` when triggered) is added "so inverse dynamics CAN detect action=4", which deliberately keeps the TV channel in ICM's feature space. That is a legitimate stress test, but it should be stated as a design choice that disadvantages ICM.
- **RND/NovelD `obs_rms` starts at mean 0, variance 1** with no random-policy warmup. The original RND implementation warms up the normalizer. Add a warmup so the first rollouts' novelty is not determined by unnormalized inputs.
- **Hindsight `z` is sampled at reward time.** This adds Monte-Carlo noise to the reward. Consider the mean of several samples, or report its variance.
- **Gamma-progress shadow decay happens once per minibatch** (8 per rollout). "Effective rollout decay γ⁸" in `ADVERSARIAL_ANALYSIS.md` §2.2 is right, but the "~1,100-step horizon" for `world_slow` is a **half-life** (ln 2 / 0.005 ≈ 138 updates ≈ 17 rollouts ≈ 1,106 env steps). The e-folding time is ≈ 1,600 steps. State which one is meant. An EMA in parameter space is also not an EMA in function space.
- **`next_obs` is normalized with statistics fitted on `obs`** in every module. This is harmless in the env, where both have the same distribution, but it is what breaks the unit test in §5.2.

---

## 3. Metrics & environment design (HIGH)

### 3.1 Goal counts are bimodal; report solve rates, not means

Histogram of `total_full_goals` across all 667 trials:

| bin | 0 | 1–9 | 10–99 | 100–999 | 1k–5k | 5k–10k | ≥10k |
|---|---|---|---|---|---|---|---|
| trials | 74 | 160 | 71 | 17 | 58 | 63 | 224 |

`total_full_goals` is **cumulative over training**. A run that learns the task produces roughly 13k–18k goals; a run that does not produces fewer than 100. The 5-seed mean is therefore mostly (solve count / 5) × ~15k. Headline comparisons such as "9,902 vs 31", "641×", and "goals: 5,956 → 7.8" are ratios of a few lucky seeds.

**Solve-rate view of the main matrix** (seeds with more than 1,000 goals, out of 5):

| regime | no_cur | icm | rnd | noveld | ens | γ-prog | hindsight | emp | **gehc** |
|---|---|---|---|---|---|---|---|---|---|
| action_triggered_tv | 3 | 5 | 4 | 5 | 4 | 4 | 2 | 0 | **4** |
| clean_sparse | 2 | 4 | 4 | 5 | 5 | 4 | 5 | 0 | **3** |
| deceptive_hindsight_siphon | 3 | 4 | 5 | 5 | 5 | 1 | 2 | 0 | **1** |
| nonstationary_oscillator | 3 | 5 | 5 | 5 | 5 | 3 | 5 | 0 | **2** |
| passive_noisy_tv | 4 | 5 | 5 | 5 | 5 | 5 | 5 | 0 | **2** |
| persistive_noise | 2 | 4 | 2 | 5 | 5 | 4 | 1 | 0 | **1** |

Read this way, NovelD and Ensemble Disagreement dominate, extrinsic-only PPO is competitive, and GEHC is in the bottom half in 4 of 6 regimes. This should be the headline table.

- **R3.1** Report **solve rate with Wilson or Clopper-Pearson CIs**, **steps-to-first-solve** (with censoring), and **final greedy-policy success rate** on held-out evaluation episodes. Use the interquartile mean (IQM) and probability of improvement (Agarwal et al., 2021, *rliable*) instead of means of heavy-tailed counts.
- **R3.2** Drop or relabel `total_goals` (`ppo.py:274`). It counts every visit to the goal cell **without** the key, which does not terminate the episode, so loitering on the goal cell inflates it. It measures nothing useful.

### 3.2 Episodic coverage penalizes success

Coverage is the unique-cell fraction over the last 256 *completed* episodes (`envs.py:423`). A solving policy finishes episodes along the shortest path (about 25 of 100 cells), so coverage converges to about 0.25. Measured: solved runs have coverage 0.266 ± 0.039, unsolved runs 0.200 ± 0.104, and corr(coverage, log goals) = 0.41. Many entries in the probe tables (25.0%, 25.1%, 24.5%…) are just shortest-path coverage.

- **R3.3** Measure exploration only where exploitation cannot contaminate it: (a) the reward-free suite; (b) fixed-length evaluation rollouts that do not terminate at the goal; or (c) state-visitation entropy or count-coverage over a fixed window of *environment steps* rather than episodes.
- **R3.4** Never put "coverage ↑" and "goals ↑" next to each other as independent goods when one mechanically lowers the other.

### 3.3 TV-trap metrics lack a behavioural baseline

The TV zone (`envs.py:194`) is a 3×3 block covering rows 1–3 and columns 2–4: 9 of Room A's 25 cells, right next to the start at (1,1), and on natural routes to the A→B door. "Dwell" is therefore high for any agent passing through Room A. `no_curiosity` already dwells 9–17% of the time.

The right fixation statistic is **P(INTERACT | in zone)** compared with the uniform-policy rate of 0.2. Measured for `no_curiosity`: 0.06–0.14, below uniform, because PPO learns to move. Trigger rates of 0.1% vs 0.9% are well inside this behavioural range and say nothing about curiosity.

- **R3.5** Report `P(interact | zone)` and the share of intrinsic return earned in the zone. Define "trapped" as `P(interact | zone)` clearly above 0.2 **and** dwell clearly above the `no_curiosity` baseline.
- **R3.6** Move the TV away from the start and off the main routes, or randomize its location per seed, so that dwelling there requires a deliberate choice.

### 3.4 The off-policy AUROC probe is mislabelled and confounded

`sample_offpolicy_diagnostic_batch` (`envs.py:453`):
1. **The oscillator is labelled "aleatoric" (label 0), but it is deterministic and learnable.** The env itself marks `is_aleatoric_event = 0` for this regime. An agent that rewards a new deterministic mapping is doing *epistemic* curiosity correctly. AUROC for `nonstationary_oscillator` therefore measures the opposite of what its label says.
2. **The probe always shows oscillator matrix 0.** `probe_env.global_step = 1` after a single step, so `regime_idx = 0` (`envs.py:371`), whatever phase training is in.
3. **The "frontier" label never expires.** Room C/D transitions are labelled epistemic throughout training, even after the world model has learned them. Methods that rarely reach C/D keep high error there, which inflates AUROC. Methods that explore well "lose" AUROC. In the data, AUROC is 0.618 in solved runs vs 0.505 in unsolved runs, so the two are entangled.
4. **The negative class is one state.** All 256 negatives are at (2,3) pressing INTERACT, starting from `aux_channel = 0`, which on-policy TV presses rarely start from. The positives are spread across about 50 cells. AUROC therefore compares a single state's mean reward against a population.
5. **AUROC rankings contradict outcomes:** NovelD 0.251 (best solver) vs Ensemble 0.987. Both solve almost everything, so the metric does not predict exploration success.

- **R3.7** Rebuild the probe: label by **ground-truth reducibility**. Positives are transitions whose model error is still above the irreducible error, i.e. (current model loss − Bayes-optimal loss) > τ, computable here because the env is known. Negatives are noise-dominated transitions. Sample negatives from the on-policy distribution of TV presses (several aux histories), and refresh the oscillator matrix to the current phase.
- **R3.8** Drop the oscillator from the aleatoric AUROC entirely, or report it as a separate "non-stationarity responsiveness" metric where *higher* reward on flips is the intended behaviour.

### 3.5 The slow-oscillator failure analysis has the wrong cause

Each run is `75 updates × 64 steps = 4,800` env steps, and `regime_idx = (global_step // period) % 4`.

| period | flips per run | matrices visited | revisits |
|---|---|---|---|
| 512 | ~9 | 0→1→2→3→0→… | yes (about 2 cycles) |
| 1024 | ~4 | 0,1,2,3,0 | **one, at the very end** |
| 2048 | ~2 | 0,1,2 | **none** |

The explanation in `ADVERSARIAL_ANALYSIS.md` §3.1 is that both shadows "forget the prior orthogonal mapping" and are then trapped by re-learning spikes. That cannot apply at 2048, and barely at 1024: almost no mapping is ever revisited. What GEHC actually does at these periods is respond to **brand-new, deterministic, controllable dynamics**, which arguably is what a curiosity signal should do. Whether that is a "failure" depends on whether the 98% "trap rate" stops the agent from solving the task, and that question is answered by solve rate, not trigger rate.

- **R3.9** Run long enough to cover at least 3 full 4-matrix cycles at every period (e.g. ≥ 12 × period env steps), or vary the number of distinct matrices independently of the period. Then separate "responding to novelty" (fine) from "repeatedly re-farming a revisited mapping" (the actual pathology).
- **R3.10** Rename the "trap rate" for this regime. Use "oscillator interaction rate" and report it together with solve rate.

### 3.6 Environment scale and the "high-complexity puzzle"

- The state space has about 200 reachable `(cell, has_key)` combinations. Any world model can memorize it in a few thousand steps, so findings about "learnable vs unlearnable" dynamics are about a lookup table.
- The `deceptive_hindsight_siphon` "nonlinear parity puzzle" (`tanh(W·f + sin 3f)`) is a fixed deterministic re-encoding of the cell features. It is neither a parity function nor high-complexity. Rename it, or make it genuinely hard: for example, make it depend on action history, or use an XOR of bits that only reveal themselves over multiple steps.
- **R3.11** Add at least one scaled-up or procedurally generated variant (larger mazes, random layouts per episode, MiniGrid/Crafter-style), so the results are not specific to one 13×13 map. All seeds currently share the same layout, the same TV position, and the same fixed feature generator (seed 1337).

---

## 4. Experimental design & statistics (HIGH)

### 4.1 Baseline fairness: NovelD's ERIR uses an oracle

`ep_visit_counts` comes from the environment's ground-truth `(cell_id, has_key)` table (`envs.py:317`). Every noise channel, the TV, the AR(1) noise, and the oscillator are invisible to this count **by construction**. NovelD's "shockingly effective structural defense" (reward-free suite) and its 5/5 solve rate everywhere are therefore mostly properties of an oracle state abstraction. The caveat in the docs mentions transfer to visual domains but understates the effect inside this benchmark.

- **R4.1** Add (a) a plain **oracle count bonus** `1/√N(cell, key)` as an explicit upper bound, and (b) NovelD with a **learned or approximate episodic memory** computed from observations (SimHash on the observation, or an NGU-style kNN on embeddings). Only (b) is a fair comparison with methods that see raw observations.
- **R4.2** Give every method the same information interface, or make the asymmetry a labelled experimental factor.

### 4.2 Hyperparameter tuning asymmetry

GEHC has at least 9 tunable knobs: `gamma_fast`, `gamma_slow`, `target_kl`, `kl_dual_lr`, `num_prototypes`, the prototype softmax temperature (2.0), `geodesic_weight`, `prior_dropout`, and the gate floor (0.35). Their values were chosen during the same 2-hour session, on the same regimes they are evaluated on, while the baselines use defaults. The γ-sweep and β-sweep show that baselines are highly sensitive to exactly these kinds of parameters (e.g. γ-progress goes from 0.3% to 30% trigger as γ moves from 0.96 to 0.998).

- **R4.3** Give every method an equal tuning budget (same number of configurations, e.g. random search over 16–32 settings) on **development regimes or seeds**. Report final numbers on **held-out seeds**, ideally on held-out regime variants (different TV position, noise scale, layout).
- **R4.4** Ablate or sweep the GEHC knobs that were never examined: temperature, gate floor, prototype count, target KL.

### 4.3 Statistical power and multiple comparisons

- **Seeds:** 5 for the main matrix and ablations, **3 for all 89 probe cells**. With n = 3 the percentile bootstrap (`runner.py:155`) has only 10 distinct resample means. Its "95% CI" is essentially [min, max] of three numbers and badly under-covers. Example: `probe_gamma|g=0.998` goals = [2, 3, 89] → CI [2, 89].
- **Tests:** `significance_vs_gehc` runs **144** Welch tests (6 regimes × 8 baselines × 3 metrics). 31 have raw p < 0.05; **5 survive Holm-Bonferroni**. Mann-Whitney with 5 vs 5 cannot go below p = 0.0079, so after correction it can essentially never reject.
- **Welch t-tests on bimodal counts** violate their assumptions badly. Cohen's d is not meaningful for a two-point mixture.
- **Only GEHC-vs-others is tested**, so the design is built around the proposed method. Comparisons among baselines (e.g. NovelD vs ICM) are never tested.
- Words such as "decisively confirmed", "proves", and "mathematically neutralizes" are used for n = 3 results.

**Recommendations.**
- **R4.5** Run a power analysis from the pilot variance. Given the bimodality, expect 15–30 seeds per cell for solve-rate differences of about 0.3. Cut the number of cells (fewer probe arms) to pay for more seeds.
- **R4.6** Use stratified bootstrap CIs over seeds (rliable). Use exact binomial or Fisher tests for solve rates. Control the false discovery rate (Benjamini-Hochberg) across *all* reported comparisons, and pre-declare a small set of primary hypotheses.
- **R4.7** Replace causal language ("proves", "confirms") with effect sizes and CIs.

### 4.4 Training and evaluation are not separated

All "tail" metrics (`ppo.py:444`) are computed from **training rollouts** of a stochastic policy that is still being shaped by intrinsic reward. There is no evaluation phase.

- **R4.8** Every K updates, run deterministic (greedy) and stochastic evaluation episodes on fresh env instances, and report extrinsic success separately from exploration behaviour.

### 4.5 Unequal compute between methods

Each method gets one curiosity epoch (8 minibatches) per rollout, but per-step cost differs widely: Ensemble trains 5 models, GEHC 4 networks, RND 1. Wall-clock and FLOPs are not reported per method. The "capacity-matched" control is approximate: GEHC has 120K trainable parameters at h128, vs γ-progress 93K, hindsight 198K, and RND 95K at h256.

- **R4.9** Report parameters and FLOPs per method. Match capacity more tightly, or sweep capacity on a curve instead of using a single h256 point.

---

## 5. Verification, tests & symbolic "proofs" (MEDIUM)

### 5.1 What the SymPy checks actually establish

| Check | What it does | Problem |
|---|---|---|
| 1. White-noise fixation (`symbolic_verify.py:42`) | `expected_gamma_lp = simplify(σ² − σ²)` (line 51) | **Tautology.** It assumes `θ_old = θ_new` at stationarity, which is exactly the claim at issue (finite-sample SGD shadows never coincide). The IG limit as σ_e → 0 says "no epistemic uncertainty → no info gain" and has nothing to do with white noise. |
| 2. Exchangeable EMA + DPI | Correct algebra | A textbook fact about EMAs of posterior means. γ-progress uses EMAs of **neural network parameters**, so the connection to the code is not made. |
| 3. Fisher-Rao | Verifies `2·acos(BC)` | **Not the function the code implements** (§2.1). |
| 4. α-divergence curiosity | Limits and concavity of `f_α` | **`f_α` is not used anywhere in the codebase.** It verifies an unimplemented mechanism. |
| 5. Barber-Agakov bound | 2-action binary symmetric channel gap = KL | A correct textbook identity, but the implementation uses a learned, policy-dependent prior, so the "passive → 0" property depends on training dynamics, not on this identity. |

The badge "SymPy Proofs 5/5 Verified" and phrases like "Independently proves 5 core PGIS mathematical invariants" suggest the implementation has been verified. It has not.

- **R5.1** Rename to "symbolic sanity checks of background identities". Remove check 4, or implement the mechanism. Add **implementation-linked** checks: for each formula in `mechanisms.py`, write the SymPy expression of the *code path* and prove it equals the paper's formula (e.g. the FR fix, the signed-LP expectation under a Gaussian model with an explicit SGD shadow, and the BA estimator's expectation).
- **R5.2** Replace check 1 with a real finite-sample statement: for a linear-Gaussian model trained by SGD with step size η and an EMA shadow with decay γ, derive `E[L_old − L_new]` and `Var[L_old − L_new]` symbolically. This would actually say something about C1 and the clamp bias.

### 5.2 The C1 white-noise regression test runs on degenerate inputs

`test_gamma_progress_stationary_white_noise_vanishes` (`tests/test_curiosity_lab.py:99`) uses `obs = zeros`. `obs_rms` fits mean 0 and variance at the floor `1e-6`, and **`next_obs` is normalized with those statistics**, so `next/√(2e-6) ≈ 707·next` is clipped to ±5. The target is effectively a random ±5 sign vector, not the documented "σ = 2 Gaussian". The test still checks *a* noise case, but its tolerance (0.05) and the clamped-bias threshold (0.03) are tuned to this artifact.

- **R5.3** Use non-degenerate `obs` (e.g. random states with a fixed noise distribution for `next`), or give `next_obs` its own normalizer. Assert the bias **relative to the reward's standard deviation**, not as an absolute number.

### 5.3 Missing tests that would have caught the bugs above

- **R5.4** FR distance equals `2·acos(BC)` on random interior pairs (catches §2.1).
- **R5.5** `_binary_auroc` matches `sklearn.metrics.roc_auc_score` on random inputs with ties; assert the result is in [0,1] and labels are in {0,1}.
- **R5.6** Env semantics: key pickup, termination only with the key, `truncated` only at the time limit, `next_obs` is the pre-reset terminal observation, `ep_visit_counts` equals the true count, ERIR keyed by key status, the oscillator phase schedule.
- **R5.7** Pre-update ordering: a mock curiosity module records call order; assert `compute_intrinsic_reward` runs before `update` when `violate=False`.
- **R5.8** GAE truncation bootstrap: hand-computed tiny example.
- **R5.9** Determinism: same config, seed, and device → identical summary.
- **R5.10** `_tag_to_config` round-trips: for every tag generated by the campaign, `_tag_to_config(tag) == original_cfg`. The repair path currently trusts this reconstruction without checking it.
- **R5.11** GEHC stationary-noise bias with the encoder training (§2.2).

---

## 6. Engineering & reproducibility (LOW–MEDIUM)

### 6.1 Runner robustness (`runner.py`)
- `res_q.get()` (line 133) has no timeout. If a worker dies hard (segfault, CUDA fault, OOM kill), the parent blocks forever and the task is lost. **R6.1:** use `get(timeout=…)`, check `p.is_alive()`, and re-queue the in-flight tasks of dead workers.
- Results are written only after a whole suite finishes, so a crash loses up to about an hour. **R6.2:** append JSONL per trial, and resume by skipping tags that already exist.
- The worker count per GPU is hard-coded by architecture (`props.major >= 12 → 1 worker`). This is a workaround for the unexplained cuda:1 fault and also distorts throughput comparisons between the GPUs. **R6.3:** make it a CLI flag and record it in the results.

### 6.2 The repair pipeline (`experiments/repair_and_finalize.py`)
- It replaces data in place (`path.write_text`) with no backup and no record of the original failed record. **R6.4:** write to a new file, keep originals in `results/quarantine/`, and log a manifest of each `(tag, old_device, new_device, reason)`.
- `_tag_to_config` duplicates the campaign definitions by hand, so the two can drift apart silently. **R6.5:** always store the full config in failure records (the worker has `cfg_dict` on hand when it catches an exception), and delete the reconstruction code.
- Repair runs only on cuda:0, so it is selective re-sampling on a different device (§1.1). Prefer R1.1.

### 6.3 Environment and packaging
- `pyproject.toml` uses lower-bound pins only (`torch>=2.5`) with no lockfile, while the results come from `torch 2.11.0+cu128`. **R6.6:** commit `uv.lock` (or `requirements.lock`) and record the exact torch/CUDA/driver versions in the results.
- `requires-python = ">=3.10"` but `ruff target-version = "py312"`. Align them.
- `.venv` is 6.9 GB inside the project folder. It is git-ignored, but worth relocating or documenting.

### 6.4 GPU scaling benchmark
- There is no warmup run, so the first configuration on each device includes CUDA context and kernel-selection overhead. It also uses 6 updates of a single method. **R6.7:** discard a warmup run, use ≥3 repetitions, and report the median and IQR. Benchmark each GPU with the same number of workers.

### 6.5 Plotting
- `plotting.py` hard-codes sweep values (`gammas`, `betas`, `periods`) that are also hard-coded in `runner.py`. **R6.8:** define them once (e.g. in a `campaign.py` spec) and derive both the tasks and the figures from it.

---

## 7. Documentation & claims hygiene

1. **"Independent red-team audit."** The audit was a subagent in the same automated session, given about 6 minutes, and fixes were applied about 3 minutes later (per `EXECUTION_LOG.md`). Call it an "automated internal review" instead.
2. **"681 trials / 100% numerically verified clean."** The campaign has 667 trials plus 14 benchmark rows. "Clean" means "passed a crash and AUROC check", not "verified" (§1.3).
3. **"Proofs."** See §5.1.
4. **"Exact Fisher-Rao."** See §2.1.
5. **GEHC headline claims** (README item 5: "lowest trap rate on action-triggered TV, 0.1%, 12,243 goals"). Trigger-rate differences at the 0.1–1% level fall within the behavioural noise of `no_curiosity` (§3.3). The goal mean depends on one cuda:1 seed (§1.1), and solve-rate rankings put GEHC below NovelD and Ensemble almost everywhere (§3.1). Replace with the solve-rate table and corrected statistics.
6. **Opaque provenance IDs.** `srel_7b79a…`, `mech_learning_progress_gamma`, `paper:987fba25…` and so on refer to a private PGIS service that outside readers cannot resolve. Several references ([P5]–[P7]) are `extraction_only`. **R7.1:** cite standard bibliographic references (authors, venue, year, arXiv ID) first and treat PGIS IDs as secondary metadata. Note that `BAICS_16.pdf` should be cited as Kim et al., *Active World Model Learning with Progress Curiosity* (ICML 2020; workshop version at ICLR 2020 BAICS).
7. **The scope of the 2-hour session** should be stated in the README abstract. Readers should know the code, campaign, audit, and write-up were produced in one automated sitting, which explains why the results are preliminary.
8. **`ADVERSARIAL_ANALYSIS.md` §3.2 and §3.1** need rewriting in light of §1.1 and §3.5.

---

## 8. Prioritized action plan

**Phase 1: make the existing data honest (no new compute)**
1. Add disclosures for §1.1–§1.3 to the README and `ADVERSARIAL_ANALYSIS.md`; withdraw the "641×" and cross-suite comparisons.
2. Replace mean-goal tables with solve-rate tables plus binomial CIs (§3.1) and Holm-corrected tests (§4.3).
3. Fix the FR claims (§2.1) and reword the SymPy "proof" language (§5.1).
4. Publish the raw JSON with checksums (§1.4).

**Phase 2: fix the code (cheap)**
5. Fix the FR distance and add its test (R2.1).
6. Fix GEHC encoder–shadow mismatch and KL consistency (R2.3, R2.6); keep diagnostic logs (R2.7).
7. Add a true `no_gamma_progress` removal (R2.13), oracle-count and learned-hash NovelD baselines (R4.1), and a rebuilt AUROC probe (R3.7).
8. Add the missing tests (§5.3), runner robustness, JSONL output, and SHA stamping (§6).
9. Diagnose `variational_empowerment` (R2.12).

**Phase 3: re-run properly (compute)**
10. Single device type (or device as a blocked factor), single tagged commit, deterministic flags where affordable.
11. Equal tuning budget on development seeds or regimes; ≥15–20 held-out seeds per primary cell; fewer probe arms.
12. Separate evaluation episodes; exploration metrics that cannot be contaminated by exploitation (§3.2); P(interact | zone) as the trap metric (§3.3).
13. Oscillator runs long enough for ≥3 cycles at every period (§3.5); at least one larger or procedurally generated environment (§3.6).

**Phase 4: re-write**
14. Rebuild the README results around pre-declared primary hypotheses, IQM and solve-rate figures, and an honest positioning of GEHC. If the corrected results put it behind NovelD or Ensemble, that is a valid and publishable negative result about composing curiosity signals.

---

## Appendix A: how the evidence in this document was produced

All figures were computed locally with the project's `.venv` against the files in `results/` at commit `89559d2`:

- **FR ratio:** 10,000 random pairs `softmax(randn(16))` vs `softmax(0.3·randn(16))`, comparing `fisher_rao_geodesic_distance(p,q)` with `2·acos(Σ√(pq))`. Ratio min 0.708, median 0.714, max 0.740; near-identical pair 0.724.
- **Device determinism:** a seed-by-seed join of `main|<regime>|gehc|sK` with `abl|<regime>|gehc_full|sK` on `config` and `device`.
- **Device counts:** main 183 cuda:0 / 87 cuda:1; ablations 86 / 34; probes 229 / 48.
- **Solve rate:** `total_full_goals > 1000`. Overall rate by device: cuda:0 47.6% (n = 498), cuda:1 63.9% (n = 169).
- **Coverage confound:** solved 0.266 ± 0.039 vs unsolved 0.200 ± 0.104; Pearson r(coverage, log(1+goals)) = 0.413 over 667 trials.
- **TV baseline:** `no_curiosity` trigger/dwell ratio per regime between 0.013 and 0.138.
- **AUROC by method (main):** no_curiosity 0.497, icm 0.754, rnd 0.745, noveld 0.251, ensemble 0.987, γ-progress 0.447, hindsight 0.620, empowerment 0.292, gehc 0.528. Solved runs 0.618 vs unsolved 0.505.
- **Multiple comparisons:** 144 tests in `significance_vs_gehc`; 31 with raw p_welch < 0.05; 5 survive Holm.
- **Parameter counts (trainable):** gehc h128 120,410; γ-progress h256 92,976; hindsight h256 198,224; rnd h256 94,784.
- **Test and lint status:** `pytest` 21 passed in 3.4 s; `ruff check` clean.
