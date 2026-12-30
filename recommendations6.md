# Recommendations, Round 6: Adversarial Review of v2.3 (Pre-Registered N = 30 Confirmatory Block)

**Sweep time:** 2026-12-29 19:47–20:10 CST (on demand) · **Baseline:** round 5 (`7d0731c`) · **Reviewed:**
- `f65ea5b` ("Refactor v2.3": `init_seed`, thread restore, scaler logging, goal-free training, pre-registered suite, 34 tests; 18:25);
- `7dc1558` ("Publish v2.3": 580 trials, diagnostics, docs; 19:41);
- `results/runs_v2_3_confirmatory.jsonl` (580/580 ok, all `f65ea5b`, clean, `cpu_threads = 2`);
- `results/diagnostics/init_and_scaler_diag.json`;
- the rewritten README, ADVERSARIAL_ANALYSIS and results/README;
- one new control experiment run for this review (10 trials, scratch-only).

**Checks:** `pytest` 34/34 passed · `ruff` clean · working tree clean · archived v2 trial `main|action_triggered_tv|icm|s0` still reproduces exactly at HEAD (3,714 goals, AUROC 0.70380), so the v2.3 refactor didn't break backward reproducibility.

---

## 0. What changed since round 5

| Change | Verified |
|---|---|
| `PPOConfig.init_seed`: agent and curiosity module built inside `torch.random.fork_rng` with their own seed | ⚠️ Works for **weights**, but has a GPU-RNG side effect (§3.1) |
| `trunk_int` built last, in a forked RNG with its own seed | ⚠️ Same side effect; the "architecture-invariant" claim is only half true (§3.1) |
| `run_experiment` restores the caller's thread count | ✅ |
| Scaler σ and scaled-reward magnitude logged | ✅ |
| `goal_enabled=False` usable in **training** | ✅ All 220 reward-free trials have 0 training goals |
| Pre-registered confirmatory suite: 6 methods × 2 regimes × 15 fresh env seeds (100–114) × 2 init offsets, 10 contrasts, Fisher + MW, Holm + BH | ✅ Contrasts and analysis code committed in `f65ea5b` (18:25) before the data run, which finished at 19:37 with manifest SHA `f65ea5b`, clean |
| Docs: interference claim withdrawn; scaler hypothesis tested; oracle rows relabelled; confirmatory tables | ✅ All 20 confirmatory p-values match my independent recomputation from the raw JSONL (§4) |

**This is the strongest version of the project so far.** It has a real fresh-seed confirmatory block, the contrasts were fixed in code before the data existed, and the published numbers reproduce exactly. The remaining problems are much smaller than in earlier rounds.

---

## 1. Status of round-5 findings

| R5 # | Finding | Status | Evidence |
|---|---|---|---|
| 1 | The "interference discovery" is an init artifact | ✅ **Withdrawn** in README/AA | README:40 |
| 1.2 | Make init independent of architecture flags | ⚠️ **Partly**: weights are invariant, the GPU sampling stream is not (§3.1) | Sham under v2.3: 4/10 vs shared 2/10 with identical weights |
| 2 | Init variance dominates n = 10 | ✅ **Addressed**: N = 30 with init seeds separate from env seeds | Same env seed with two different init seeds: same outcome in only 72% of 180 pairs |
| 3 | Constant-bonus harm isn't the trunk; my scaler σ→0 hypothesis | ✅ **Tested, and my hypothesis is refuted**: σ = 12.2 (not collapsed), mean \|scaled r\| = 0.082 | `init_and_scaler_diag.json`. Mechanism still unknown (§3.4) |
| 4 | Reward-free oracles used the goal reset | ✅ **Fixed**: reset-free training; oracles now really are upper bounds (71–75% coverage, entropy 3.8–4.15) | |
| 5 | ICM-vs-GEHC init caveat | ✅ **Superseded**: the confirmatory block decides it (persistive MW p = 0.82, n.s.) | |
| 6 | Holm 0.0159 vs 0.0164 | ✅ Old family superseded by the confirmatory family | |
| R4-7.1 | Thread restore | ✅ | |

**Round-5 tally:** 6 fixed or superseded, 1 partly fixed. My own round-5 scaler hypothesis was shown wrong by the project's own data.

---

## 2. Executive summary of round-6 findings

| # | Severity | Finding | Consequence |
|---|---|---|---|
| 1 | **MEDIUM** | **`torch.manual_seed` inside `fork_rng(devices=[])` reseeds the global CUDA RNG, and `fork_rng` doesn't restore it.** After model construction, the GPU stream (action sampling, PPO minibatch `randperm`) is set to `init_seed` (or to `init_seed + 99991` when `trunk_int` exists), not to the env seed. The unit test only checks the **CPU** RNG. | (a) The `separate_int_critic` diagnostic (2/10 vs 6/10) still compares **two different sampling streams**. A sham (unused `trunk_int`, weights bit-identical to shared) solves **4/10**, with a different set of solved seeds from shared. (b) In the confirmatory block, "init stream" really means "init **and** all policy-sampling randomness"; the env seed controls only env noise and warmup. The conclusions survive, but labels and the invariance claim need fixing. |
| 2 | **LOW–MEDIUM** | **The "init-stream stability verified" claim (ADVERSARIAL_ANALYSIS:17) is weak evidence.** Agreement between two random halves of 30 trials is expected. The informative statistic is the per-env-seed agreement across the two init offsets: **72%** (130/180 pairs). | Outcomes for a given env seed are about 28% coin-flip. That's another reason the N = 30 design was necessary, and a reason to report the paired agreement rather than "stability verified". |
| 3 | **LOW** | **The scope of confirmatory claims needs care.** Only ATV and persistive, 6 methods, 10 contrasts. Everything about `clean_sparse`, siphon, the oscillator, ablations and procedural results is still exploratory, as the scope note says. But headline wording such as "Decisively Outperformed by Ensemble and ICM" covers ICM, which beat GEHC only on ATV (persistive 21/30 vs 16/30, Holm 0.86). | Headline 2 should say "on Action-TV" for ICM. |
| 4 | **LOW** | **Constant-bonus harm is unexplained, and the test is small.** The scaler diagnostic has n = 5 per arm (0/5 shared, 1/5 separate). With σ = 12.2 and \|scaled r\| = 0.082, the bonus is *small* after scaling, so magnitude is an unlikely cause. One candidate: the uncentered constant shifts the **combined advantage normalization** (`int_coef`·A_int + A_ext) during the early updates before `V_int` converges. | Mark as unexplained; don't build anything on it. |
| 5 | **LOW** | **The pre-registration is internal**: in-repo, git-timestamped and plausible, but not externally registered. The family structure (Fisher and MW each Holm-corrected over 10, not jointly over 20) is reasonable but should be stated. | Wording. |

---

## 3. Detailed findings

### 3.1 The GPU RNG is reseeded by `init_seed` and `trunk_int_seed` (MEDIUM)

**Code.** `ppo.py`, two places:

```python
with torch.random.fork_rng(devices=[]):     # forks/restores CPU RNG only
    torch.manual_seed(cfg.init_seed)          # ...but manual_seed ALSO seeds every CUDA device
    curiosity = build_curiosity_module(...); agent = DualHeadActorCritic(..., trunk_int_seed=...)
```

and the same pattern inside `DualHeadActorCritic.__init__` for `trunk_int`. `torch.manual_seed` seeds the CPU and **all CUDA generators**. `fork_rng(devices=[])` restores only the CPU state, so the CUDA generator leaves construction seeded with the last `manual_seed` value.

**Direct check:**

| | actor weight sum | next CPU draw | next CUDA draw |
|---|---|---|---|
| `separate_int_critic=False` | −0.025969 | 0.008925 | **0.95460** |
| `separate_int_critic=True` | −0.025969 | 0.008925 | **0.06695** |

Also, after `manual_seed(100)` or `manual_seed(101)` followed by the forked `manual_seed(1000)`: the CUDA draw is 0.393149 in **both** cases. The env seed's CUDA stream is overwritten.

**Effect on the critic diagnostic.** Sham control under v2.3 code: `separate_int_critic=True`, `init_seed = seed`, `forward` patched to ignore `trunk_int`. Weights and optimization are then bit-identical to shared; only the CUDA stream differs.

| GEHC, persistive, seeds 0–9 | solved | solved seeds |
|---|---|---|
| shared (`init_and_scaler_diag.json`) | 2/10 | 3, 6 |
| **sham, v2.3** | **4/10** | 1, 5, 6, 7 |
| real separate (diag) | 6/10 | 1, 2, 3, 5, 7, 8 |

Sham vs shared p = 0.63; sham vs separate p = 0.66. The diagnostic's conclusion ("not significant") is right. But changing only the GPU sampling stream changes which seeds solve (only seed 6 overlaps between shared and sham), so "bit-identical" doesn't make the comparison controlled.

**Effect on the confirmatory block.** `init_seed = 1000 + env_seed` or `2000 + env_seed`, so every trial has a unique value and no two trials share a GPU stream. The trials remain independent and the tests valid. But the factor labelled "init stream" is really an **init + sampling** stream.

**Fixes.**
- **R6-1.1** Use a local generator for initialization instead of the global seed. For example, `g = torch.Generator().manual_seed(init_seed)` and `nn.init.orthogonal_(w, generator=g)` (supported by PyTorch ≥ 2.x init functions). Or call `torch.random.fork_rng(devices=[dev_index])` so CUDA is forked too.
- **R6-1.2** Extend `test_separate_critic_init_invariance_and_init_seed_split` to compare `torch.cuda.get_rng_state()` (or a CUDA draw) after construction.
- **R6-1.3** Relabel "init stream" as "init + policy-sampling seed" in README Table 1 and in ADVERSARIAL_ANALYSIS. After R6-1.1, the confirmatory block could be re-run to separate init variance from sampling variance (optional).

### 3.2 What the paired init comparison actually shows (LOW–MEDIUM)

ADVERSARIAL_ANALYSIS:17 reports per-stream totals agreeing within 3/15 as "stability verified". Under a model where each trial is an independent Bernoulli draw, two halves of 30 will usually agree, so this says little.

The informative quantity is paired: for each (regime, method, env seed), do the two init offsets give the same outcome? **130/180 = 72%** agree. Outcomes vary substantially with init + sampling randomness for a fixed env seed. That is exactly why N = 30 with separated seeds was the right call. Recommend reporting the 72% figure instead of "stability verified".

### 3.3 Confirmatory results: what is now established (verified)

From the raw 360 confirmatory trials (my recomputation matches `aggregated_summary.json` and the README to every printed digit):

| Claim (pre-registered) | ATV | Persistive |
|---|---|---|
| Raw SimHash ≪ oracle NovelD (solve) | 6/30 vs 29/30, Holm 6e-9 ✅ | 1/30 vs 30/30, Holm 5e-15 ✅ |
| Ensemble > no_curiosity (solve) | 27/30 vs 9/30, Holm 3e-5 ✅ | 29/30 vs 19/30, Holm 0.012 ✅ |
| GEHC < Ensemble (solve) | 13 vs 27, Holm 0.0015 ✅ | 16 vs 29, Holm 0.0012 ✅ |
| GEHC < ICM (solve) | 13 vs 25, Holm 0.012 ✅ | 16 vs 21, Holm 0.86 ✗ |
| GEHC vs no_curiosity (solve) | 13 vs 9, n.s. | 16 vs 19, n.s. |
| GEHC < no_curiosity (TV capture, MW) | 4.1% vs 14.1%, **Holm 0.00055** ✅ | 4.8% vs 8.5%, Holm 0.72 ✗ |

Notably, **GEHC's lower Action-TV capture compared with plain PPO is now confirmed** (Holm 0.00055). In round 3 it was not significant at n = 10. That is the one GEHC-specific positive result that has survived confirmation. It does not hold on persistive noise, and it doesn't turn into a solve-rate advantage.

Reset-free reward-free suite (220 trials, 0 training goals): coverage IQMs order sensibly. Privileged oracles lead at 63–75%. Ensemble (40.2%) and ICM (36.7%) lead among observation-only methods. γ-progress and GEHC (18.8–23.9%) stay below random walk (31.7%). This suite is exploratory (n = 10) but no longer confounded.

### 3.4 Constant bonus: still unexplained (LOW)

Diagnostic (n = 5 per arm): shared 0/5, separate 1/5. σ = 12.21, mean |scaled r| = 0.082, `v_loss_int` 0.0028 vs `v_loss_ext` 0.0006. So the scaled bonus is small, and neither "shared-trunk interference" nor "σ → 0 collapse" (my round-5 hypothesis) explains the harm.

Remaining candidate: early in training, before `V_int` fits the constant, A_int is systematically positive and large *relative to* the sparse A_ext. If advantages are normalized after combining, that could swamp the extrinsic signal in the first updates, when key discovery happens. Test it by logging the per-update ratio `std(A_int·int_coef) / std(A_ext)`. Until then, keep the explanation as "unidentified".

### 3.5 Wording items (LOW)

1. README Headline 2: "Decisively Outperformed by Ensemble Disagreement and ICM". ICM only on ATV; on persistive ICM vs GEHC is Holm 0.86.
2. README audit row "Architecture-invariant `init_seed` … unit-tested bit-identical" should say "weights bit-identical; GPU RNG stream not yet invariant (R6-1)".
3. State the family structure explicitly: two families of 10 (Fisher on solve, MW on `P(int|TV)`), each Holm-corrected separately. Joint Holm over 20 doesn't change any of the conclusions above. The smallest affected p is GEHC vs no_curiosity MW: 9.2e-5 × 20 ≈ 0.0018, still significant.
4. "Pre-registered" → "pre-registered in-repo (committed at `f65ea5b` 18:25 before data collection; data finished 19:37)". That is honest and checkable.

---

## 4. Claims checked against the data

| Claim | Verdict |
|---|---|
| 580/580 clean at `f65ea5b`, `cpu_threads = 2`; manifest SHAs | ✅ |
| Confirmatory Table 1 solve rates and per-stream splits (e.g. GEHC ATV 6/15 · 7/15) | ✅ All 12 cells match |
| Table 2: all 10 Fisher and 10 MW raw, Holm and BH p-values | ✅ Match my independent recomputation |
| Reset-free RF: 0 training goals for all 11 methods; oracle 71.4/71.5%, 63.4/75.3% | ✅ |
| Ensemble 40.2% ATV, ICM 36.7% persistive lead observation-only methods; GEHC 18.8/21.3%, γ 23.7/23.9% | ✅ |
| Withdrawal of the shared-trunk interference claim | ✅ Correct |
| Diagnostic "2/10 vs 6/10 with bit-identical initial weights, p = 0.170" | ✅ Numbers / ⚠️ "controlled" is overstated (§3.1) |
| Scaler: σ = 12.21, \|r\| = 0.082, `v_loss_int` 0.00279 vs 0.00061; σ-collapse refuted | ✅ |
| "Init-stream stability verified" | ⚠️ Weak evidence (§3.2) |
| Backward reproducibility of the v2 archive | ✅ Verified (3,714) |

---

## 5. Action plan

1. **Code (small):** RNG fix with local init generators (R6-1.1), plus a CUDA-RNG test (R6-1.2).
2. **Docs (minutes):** the R6-1.3 relabelling, the paired-agreement statistic, ICM scope in Headline 2, the audit-row wording, the family structure, and the pre-registration wording.
3. **Optional compute:** after R6-1.1, run a 2 × 2 factorial (init seed × sampling seed) on one or two cells to separate the two variance sources. Log the advantage ratio to settle the constant-bonus question.
4. **If extending the confirmatory claims:** pre-register in-repo, the same way, a second block covering `clean_sparse` and `deceptive_hindsight_siphon` (the GEHC capture result on siphon is currently exploratory).

---

## Appendix A: evidence

- **Commits:** `git log 7d0731c..HEAD` → `f65ea5b` (18:25:43), `7dc1558` (19:41:17). Confirmatory manifest: `git_sha = f65ea5b`, clean, 6 workers, 580 trials, `sha256_gz = 3ed4a746…`.
- **RNG check** (`r6_rng.py`): `torch.manual_seed(7)`, then build `DualHeadActorCritic` with sep False / True. Actor weight sums are equal (−0.025969) and the next CPU draws are equal (0.008925). The next CUDA draws differ: 0.95460 vs 0.06695. A forked `manual_seed(1000)` after `manual_seed(100)` or `manual_seed(101)` gives the same CUDA draw (0.393149).
- **Sham v2.3** (`r6_sham.py`; `separate_int_critic=True`, `init_seed = seed`, forward ignores `trunk_int`): solved {1, 5, 6, 7} → 4/10. Fisher vs shared 2/10: p = 0.628; vs separate 6/10: p = 0.656.
- **Confirmatory recomputation** (`r6_conf.py`, own Holm/BH): see §3.3. Paired agreement 130/180 = 0.722. Fisher on per-init-offset splits: all p ≥ 0.43.
- **MW on `P(int|TV)`, GEHC vs others:** ATV — vs no_curiosity p = 9.2e-5, ICM 0.027, Ensemble 9.0e-11, SimHash 3.0e-11. Persistive — 0.277, 0.819, 0.047, 3.0e-11.
- **Reset-free RF coverage IQMs:** see §3.3; mean training goals 0 for all 22 cells.
- **Backward reproducibility:** HEAD `run_experiment(PPOConfig(method="icm", regime="action_triggered_tv", seed=0, num_updates=55))` gives 3,714 goals and AUROC 0.7038014729817709.
- **Tests and lint:** 34 passed (12.1 s); ruff clean.
- **Baseline for any further sweep:** `/tmp/claude-1000/s/088909026645/scratchpad/baseline_r6` (HEAD `7dc1558`, clean).

---

## Cumulative scorecard, rounds 1–6

| Round | Headline problem | Outcome |
|---|---|---|
| R1 | Mixed devices and versions, wrong Fisher-Rao, vacuous proofs | Fixed |
| R2 | Procedural layout and probe bugs, no-op eval, dirty provenance | Fixed |
| R3 | Thread dependence, eval confound, GEHC ≈ PPO at n = 10 | Fixed; GEHC vs PPO on ATV capture is now *confirmed* in GEHC's favour at N = 30 |
| R4 | Reward-free oracles use the goal reset; controls | Fixed (reset-free training) |
| R5 | Critic "discovery" was an init artifact; n = 10 dominated by init | Fixed: claim withdrawn; pre-registered N = 30 block |
| R6 | GPU RNG reseeded during init; "invariance" and "stability" overstated | Open (minor) |

**Net state.** The project now has a pre-registered confirmatory result set that reproduces exactly from raw data, and a backward-reproducible archive. Its confirmed conclusions are narrow:
- raw-observation SimHash NovelD fails under action-coupled and persistive noise, where privileged hashing doesn't;
- ensemble disagreement reliably beats plain PPO and GEHC on solve rate in both trap regimes;
- GEHC reduces Action-TV interaction below plain PPO, without any solve-rate benefit.

Everything else is clearly labelled exploratory. After six rounds, the remaining issues are about RNG handling and wording, not about whether the results hold.
