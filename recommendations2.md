# Recommendations, Round 2: Adversarial Review of Epistemic Curiosity Lab v2

**Reviewed commits:** `4c1c4b1` (the code that produced the data) and `14d7d0c` (HEAD: docs, plots, benchmark changes) · **Data:** `results/runs.jsonl` (930 trials, SHA-256 `04367a43…`, matches `manifest.json`) · **Review date:** 2026-12-29 · **Predecessor:** [`recommendations.md`](recommendations.md) (round 1, referred to below as "R1.x" / "v1")

This round asks three questions:
1. Did the v2 fixes actually fix what round 1 found?
2. Did the refactor introduce new defects?
3. Do the v2 README and `ADVERSARIAL_ANALYSIS.md` claims follow from the v2 data?

Every number below was recomputed from `results/runs.jsonl` or by running the code at HEAD (see [Appendix A](#appendix-a--evidence-and-how-it-was-produced)).

---

## 0. What v2 got right (verified)

The improvements are substantial. Credit where it is due:

| Area | v1 problem | v2 status | Verified how |
|---|---|---|---|
| Device confound (R1.1) | Mixed GPUs, outcome depended on GPU | **Fixed.** 930/930 on `cuda:0` | `device` field on every record |
| Determinism (R1.3) | Not tested | **Fixed and holds.** 40/40 duplicate-config pairs give identical results, even with 4 concurrent workers | Main vs ablation vs probe duplicates (Appendix A) |
| Single code version (R1.6) | Two code versions mixed | **Fixed.** All 930 records have `git_sha = 4c1c4b1` | `summary.git_sha` |
| Fisher-Rao formula (R2.1) | About 0.71× true distance | **Fixed.** `4·asin(½‖√p−√q‖)` equals `2·acos(BC)`; tested on interior pairs | Code review + `test_fisher_rao_exact_interior_match_and_axioms` |
| Raw data (R1.12) | Git-ignored | **Fixed.** `runs.jsonl.gz` + SHA-256 + `requirements.lock` | Checksums match the manifest |
| Metrics (R3.1–R3.5) | Means of bimodal counts | **Much better.** Solve rate + Wilson CI, IQM, `P(INTERACT\|zone)`, held-out eval | `analysis.py` |
| Multiple comparisons (R4.6) | 144 uncorrected tests | **Fixed for the main matrix.** 180 all-pairs Fisher tests, Holm + BH | `aggregated_summary.json` |
| NovelD oracle (R4.1) | Privileged counts unlabelled | **Addressed.** `noveld_oracle`, `oracle_count`, `noveld_simhash` added and labelled | `mechanisms.py` |
| Ablation substitution (R2.13) | `no_gamma_progress` = raw error | **Fixed.** `none` and `raw_error` modes are separate | `campaign.py` |
| Honesty | Overclaiming | **Much improved.** v1 claims withdrawn; GEHC's exploration cost reported; the v1 pre-update "collapse" claim reversed in the text | README §Headline 2–3 |
| Tests | 21, some vacuous | 27 tests, all passing; real semantics tests (env, GAE, AUROC, call order, determinism) | `pytest` 27/27 in 5.6 s, `ruff` clean |

The rest of this document is about what remains, and about the new problems.

---

## 1. Executive summary of round-2 findings

| # | Severity | Finding | Consequence |
|---|---|---|---|
| 1 | **CRITICAL** | **Procedural mode uses a different maze for every env instance.** The layout is seeded from `EnvConfig.seed`, but training (`seed+1000`), warmup (`+2000`), probe (`+9000`), greedy eval (`+50001`) and stochastic eval (`+60001`) all pass different seeds. In 10/10 seeds, the greedy eval maze ≠ the training maze. | The "procedural generalization drop" (Ensemble 6/10 → 1/10) is mostly a **train/test maze mismatch**. Ensemble's training-time solve rate in procedural mode is 6/10, the same as on the fixed map. |
| 2 | **CRITICAL** | **The off-policy probe mislabels negatives in procedural mode.** Negatives are placed around the *training* env's TV but stepped in the *probe* env, whose TV is elsewhere. In 6/10 seeds, only 0–70% of the "noisy TV" negatives actually trigger the TV (0% in two seeds). | Procedural AUROCs (Ensemble ≈ 0.99, NovelD ≈ 0.95) partly compare "standing still" vs "moving". They are invalid. |
| 3 | **HIGH** | **The "fixed-horizon, non-terminating" eval is not non-terminating.** `ignore_goal_termination` runs `pass` (`ppo.py`), and `env.step` still resets on goal. Fixed-horizon coverage still correlates with success (r = 0.42 on the main matrix). | The claim "uncontaminated 200-step fixed-horizon coverage" (README Table 1/2) is false. The confound changed sign; it did not go away. |
| 4 | **HIGH** | **Every trial is recorded as `git_dirty: true`** (930/930, single diff hash `d62fc013…`), while `manifest.json` says `git_dirty: false`. The per-trial hash covers only the filenames from `git status --porcelain`, so what was dirty can't be determined. The most likely cause is the campaign's own outputs, since `results/runs.jsonl` was not git-ignored at `4c1c4b1`. | Probably benign, but the provenance guard (R1.7) is defeated by its own output files and cannot tell code edits from data writes. |
| 5 | **HIGH** | **A central README claim is false.** "GEHC achieves the **lowest** `P(INTERACT\|TV)` of any observation-only neural method **across every adversarial regime**." On `persistive_noise`, ICM is 2.2% (mean) / 1.7% (IQM) vs GEHC 7.2% / 7.3%, and Ensemble (5.7%) and γ-progress (6.9%) also beat GEHC. | The headline must be corrected. |
| 6 | **HIGH** | **The ablation conclusions are not significant.** None of the 12 GEHC ablation contrasts reaches p < 0.05 (Fisher exact; the smallest p is 0.057). Directions flip between regimes (removing hindsight: 6→2 on ATV, 2→7 on persistive). Yet the README says "True surgical ablation **confirms the mechanism**". | Restate as exploratory. No ablation result is established. |
| 7 | **HIGH** | **GEHC's geodesic term adds a positive, noise-independent reward floor.** On pure white noise, `d_FR(b_fast, b_new)` stays at about 0.20 rad (SGD weight jitter) and gives a reward of +0.011 with near-zero variance. The new white-noise test **turns off the geodesic term and the gate**, so it can't see this. | `gehc_no_gamma_true_removal` (the "7/10" variant) is essentially PPO plus a near-constant living bonus. The ablation needs a constant-bonus control. |
| 8 | **HIGH** | **The slow-oscillator regime that broke GEHC in v1 was removed, not repaired.** `OSCILLATOR_PERIODS` went from (32 … 2048) to (32, 128, 256). R3.9 asked to run *longer*; `req_updates` would have done that automatically for 512–2048. | Selective removal of a known failure condition. Restore 512/1024/2048 with ≥3 cycles each. |
| 9 | **HIGH** | **The pre-update and clamp probes contradict the v1 "CRITICAL" fixes, and the text reports them selectively.** `clamp=True` *lowers* `P(INTERACT\|TV)` (3.3% vs 11.1% IQM) and raises the solve rate (5/10 vs 3/10). `violate=True` solves 7/10 vs 3/10 with lower `P(int\|TV)`. The README mentions only the dwell increase. | C1/C3 were labelled CRITICAL on theoretical grounds; the data does not show they matter, or shows the opposite. Say so plainly and report the preferred metric. |
| 10 | **MEDIUM** | **Several round-1 items are unaddressed but described as resolved** ("Every actionable defect was resolved"): equal tuning budget and held-out seeds (R4.3), normalizer drift (R2.5), KL consistency between GEHC and the baseline (R2.6), a real invariance critic (R2.10), a reducibility-labelled probe (R3.7). GEHC hyperparameters were also *changed* (`target_kl`, `prior_dropout`) after seeing v1 results on seeds 0–4, which are reused in v2. | Test-set tuning risk remains. The README overstates completeness. |
| 11 | **MEDIUM** | **The "fair" observation-only NovelD is a weak baseline.** 12-bit SimHash on **raw** normalized observations, where 16 of 48 dimensions are the noise channel (32 of 48 under persistive noise), is designed to fail on noise. The standard fair alternative hashes or kNN-matches a *learned, controllability-filtered embedding* (NGU / inverse-dynamics features). | The conclusion "NovelD's robustness is entirely the oracle" goes too far. It shows that raw-observation SimHash fails. |
| 12 | **MEDIUM** | **Claims rest on runs that are not in the archive.** The `variational_empowerment` diagnosis ("0/5 seeds", `ba_raw = 1.488`, "53.9% center dwell") and the cuda:1 "reproducible confirmation" come from runs that are not in `runs.jsonl.gz` and have no committed script. | Not reproducible from published artifacts. |
| 13 | **MEDIUM** | **Statistics gaps.** Only the main matrix is tested. Ablations, probes, reward-free, oscillator and procedural results (n = 5–10) are described as "confirming"/"cleanly" with no test. `steps_to_first_solve` IQM treats the 16.8% censored runs as if they solved at budget+1. Duplicate control arms (`probe_preorder` False = `probe_clamp` False = `main` γ-progress) are presented as separate evidence. | Over-reading of n = 5–10 binary outcomes. |
| 14 | **LOW–MEDIUM** | **Smaller issues.** Two of the five procedural TV candidates sit on the start cell or the start corridor, despite "off main corridor". `ADVERSARIAL_ANALYSIS.md` §1 says the observation is "24-dim with an 8-dim noise channel" (it is 48 with 16). The runner docstring promises automatic re-queue, which is not implemented. Resume matches trials by tag only, with no config or SHA check. The white-noise test docstring describes "paired encoder shadows" that the code does not have. The per-step wall assert forces a GPU sync. The training budget was cut from 75 to 55 updates with no sensitivity check. | Correctness and hygiene. |

---

## 2. New defects introduced in v2

### 2.1 Procedural layout is re-drawn for every env instance (CRITICAL)

**Location:** `envs.py` `CurioMazeGPU.__init__` (`lay_gen = Generator().manual_seed(config.seed + 777)`), together with the seed offsets in `ppo.py` (`seed=cfg.seed + 1000` for training, `+2000` warmup, `+50001` / `+60001` eval) and `ppo.py` → `sample_offpolicy_diagnostic_batch(seed=cfg.seed + 9000)`.

Because `EnvConfig.seed` controls both the **noise RNG** and the **layout RNG**, each env instance in a procedural trial gets a different maze:

| seed | train TV | greedy-eval TV | probe TV | train maze = eval maze? | = probe maze? | = warmup maze? |
|---|---|---|---|---|---|---|
| 0 | (3,1) | (4,4) | (3,1) | ✗ | ✗ (pillars differ) | ✗ |
| 2 | (2,2) | (4,2) | (3,1) | ✗ | ✗ | ✗ |
| 5 | (1,4) | (3,1) | (3,1) | ✗ | ✗ | ✗ |
| … | | | | **0/10 match** | **0/10 match** | **0/10 match** |

**Consequences:**
- `eval_greedy_success_rate` in `probe_procedural` measures **zero-shot transfer to an unseen maze**. Greedy and stochastic evals also use *different* unseen mazes from each other, so their numbers aren't comparable either.
- The training-time solve indicator tells a different story: `ensemble_disagreement` is 6/10 in procedural training vs 6/10 greedy on the fixed map, and `no_curiosity` is 5/10. The README's "Ensemble 6/10 → 1/10, GEHC 6/10 → 1/10" is mostly the maze mismatch.
- The obs normalizer is warmed up on yet another maze. With only pillar differences the effect is small, but it should be the same maze.

**Fix:**
```python
@dataclass(frozen=True)
class EnvConfig:
    ...
    seed: int = 42            # noise / dynamics RNG only
    layout_seed: int | None = None   # procedural layout RNG; None -> fixed default layout
```
Set `layout_seed = cfg.seed` once in `PPOConfig`, and pass the **same** `layout_seed` to the training, warmup, probe and *in-distribution* eval envs. If zero-shot transfer is the goal, add a separate, explicitly named `eval_ood_layout_seed` and report **both** in-distribution and OOD success.

- **R2-1.1** Implement the split and add a test: `env_train.walls == env_eval.walls and env_train.tv_pos == env_eval.tv_pos` for `randomize_layout=True`.
- **R2-1.2** Re-run `probe_procedural`. Withdraw the current procedural claims in the README (§Headline 3) and `ADVERSARIAL_ANALYSIS.md` §3E until then.
- **R2-1.3** Procedural mode still gives each *trial* a single fixed maze shared by all 128 envs and every episode. That is "10 different fixed maps", not procedural generation. For a real generalization test, sample the layout per episode (or per env) during training and evaluate on held-out layouts.

### 2.2 The probe mislabels negatives in procedural mode (CRITICAL)

`sample_offpolicy_diagnostic_batch` chooses negative cells using `self.tv_pos` and `self.walls` (the **training** env), then places agents and steps them in `probe_env`, which has its **own** `tv_pos` and walls (§2.1). Measured fraction of label-0 negatives whose INTERACT actually triggers the TV inside the probe env:

| randomize_layout | per-seed trigger fraction (s0…s9) |
|---|---|
| False | 1.00 ×10 ✅ |
| True | 1.00, 1.00, **0.46, 0.08**, 0.70, **0.00**, 1.00, 0.68, **0.00**, 0.27 |

In those seeds the negatives are agents standing still in a quiet room, compared against moving agents in Rooms C/D. Methods whose reward is near zero for "stay" (NovelD-SimHash, Ensemble) then score AUROC ≈ 1.0 regardless of their noise robustness. Positives can also be placed inside a probe-env pillar, which happens not to trigger the new wall assert only because most moves leave the pillar.

- **R2-2.1** Build the probe from the training env's own layout (`probe_env.walls = self.walls; probe_env.tv_pos = self.tv_pos`) or use the shared `layout_seed`. Assert `info["tv_triggered"][:n_neg].all()` and that no positive starts inside a wall.
- **R2-2.2** Exclude procedural AUROCs from every figure and table until re-run.

### 2.3 Fixed-horizon eval still terminates at the goal (HIGH)

In `evaluate_policy_heldout`:
```python
if ignore_goal_termination and info["reached_full_goal"].any():
    # Continue walking rather than measuring truncated shortest-path episodes
    pass
```
This is a no-op, and `CurioMazeGPU.step` calls `self.reset(done)` internally. Successful agents teleport back to the start and re-walk the solution path. The result is still a function of exploitation: on the main matrix, corr(stochastic success, fixed-horizon coverage) = **0.424**, and coverage is 0.364 when success > 0.9 vs 0.261 when success < 0.1. The direction of the confound flipped relative to v1, but the metric is not "uncontaminated", as README Table 1/2 and the `ppo.py` docstring claim.

- **R2-3.1** Add `EnvConfig.terminate_on_goal: bool = True`. In fixed-horizon eval, set it to False: grant the reward but don't reset, and let the agent keep walking. Add a test asserting no resets occur within 200 steps when the flag is off.
- **R2-3.2** Exploration claims should rest on the reward-free suite, where `ext_coef = 0`. There, stochastic success is 0.197 on average and the contamination is smaller but present. The cleanest option is to compute exploration metrics in eval envs with **no goal at all**.

### 2.4 Provenance: every trial records `git_dirty = true` (HIGH)

- `manifest.json` reports `git_dirty: false`, computed once at campaign start.
- Every one of the 930 per-trial records reports `git_dirty: true` with the same `git_diff_hash = d62fc0130d2e`.
- At `4c1c4b1`, `.gitignore` did **not** list `results/runs.jsonl`; that entry was added in `14d7d0c`. `run_v2_campaign` also rewrites the tracked `results/symbolic_verification.json` before launching trials. Either would dirty the tree.
- `git_diff_hash` hashes the output of `git status --porcelain`, i.e. **filenames only**. Even had a source file been edited mid-run, the hash couldn't show it. I couldn't reproduce `d62fc013…` from the likely candidate strings, so the cause can't be confirmed from the record.

- **R2-4.1** Compute dirtiness over **tracked source only**: `git status --porcelain -- src tests experiments pyproject.toml requirements.lock`. Hash the actual content diff (`git diff HEAD -- src … | sha256`). Never write campaign outputs to tracked paths, or write them to an ignored run directory and copy them into `results/` at the end.
- **R2-4.2** Fail the campaign if the per-trial `git_sha` or dirty hash ever differs from the manifest.
- **R2-4.3** Add a short note to `results/README.md` explaining the `git_dirty: true` values in the published archive.

### 2.5 GEHC's geodesic term pays a living bonus on pure noise (HIGH)

At HEAD, on stationary white noise (the same setup as `test_nondegenerate_white_noise_vanishing_gamma_and_gehc`, 45 tail steps):

| GEHC configuration | mean reward | mean `d_FR` (rad) | std of step means |
|---|---|---|---|
| Full (dual γ + geodesic + gate) | −0.046 | 0.205 | 0.014 |
| **Geodesic only** (`progress_mode="none"`) | **+0.011** | **0.205** | **0.001** |
| Test configuration (no geodesic, no gate) | −0.085 | 0 | 0.023 |

`d_FR(b_fast, b_new)` is ≥ 0 by construction and stays about 0.2 rad because SGD keeps moving `world_new` relative to its EMA, even when there's nothing to learn. This is the same family of positive bias that C1 condemned in clamped LP. Here it is near-constant, so it acts as a **state-independent living bonus**, not a TV attractor.

Two consequences:
1. The headline ablation "removing γ-progress: 2/10 → 7/10 on persistive" (p = 0.07, n.s.) compares the full method with **"PPO + an almost-constant positive bonus"**. A constant intrinsic bonus is a known regularizer for value learning and exploration under PPO with return normalization. It's an obvious alternative explanation that the current design can't rule out.
2. The full GEHC reward on noise is **net negative** (−0.046), driven by the signed-LP term (consistent with SymPy check 1, which proves `E[ΔL] < 0` under SGD). Signed γ-progress therefore *penalizes* every partly learned or noisy state. The README says this "suppresses exploration", which may be the actual mechanism behind GEHC's low TV capture **and** its exploration cost. It is one effect, not a trade-off between two.

- **R2-5.1** Extend the white-noise test to full GEHC and to each ablation mode, and assert separately on the geodesic term (e.g. `|E[geo]| < ε·std`).
- **R2-5.2** Add controls: `constant_bonus` (r = c, with c matched to GEHC's mean scaled reward) and `centered_gamma_progress` (r − running mean). If `constant_bonus` matches `gehc_no_gamma_true_removal`, the ablation says nothing about GEHC's components.
- **R2-5.3** Make the geodesic term vanish under stationarity. Score it against a shadow that has converged *in function space*, or subtract a running baseline of `d_FR` measured on held-out, already-learned transitions.

---

## 3. Claims not supported by the v2 data

### 3.1 "Lowest TV capture across every adversarial regime" is false

Mean `tail_p_interact_given_tv`, observation-only neural methods, main matrix, 10 seeds:

| regime | 1st | 2nd | 3rd | GEHC |
|---|---|---|---|---|
| action_triggered_tv | **gehc 4.7%** | γ-prog 14.5% | icm 19.2% | 1st ✅ |
| persistive_noise | **icm 2.2%** | gehc 7.2% | γ-prog 10.8% | **2nd** ❌ |
| deceptive_hindsight_siphon | **gehc 2.3%** | γ-prog 12.7% | icm 20.9% | 1st ✅ |

The README's own Table 1 shows ICM at 1.7% vs GEHC 7.3% on persistive noise, so the text contradicts the table. No test was run on `P(int|TV)` at all.
- **R2-6.1** Correct the claim to "lowest on 2 of 3 adversarial regimes", and add a Mann-Whitney / bootstrap test with FDR control for the `P(int|TV)` comparisons.

### 3.2 Ablations: nothing is significant; "confirms the mechanism" must go

| regime | gehc_full | variant | variant solve | Fisher p |
|---|---|---|---|---|
| ATV | 6/10 | no_hindsight | 2/10 | 0.170 |
| ATV | 6/10 | no_gamma_true_removal | 3/10 | 0.370 |
| ATV | 6/10 | progress_to_raw_error | 1/10 | 0.057 |
| persistive | 2/10 | no_hindsight | 7/10 | 0.070 |
| persistive | 2/10 | no_gamma_true_removal | 7/10 | 0.070 |
| persistive | 2/10 | no_geodesic | 5/10 | 0.350 |
| (all others) | | | | ≥ 0.47 |

Before any correction, **0 of 12** contrasts reach p < 0.05. The directions also disagree across regimes: hindsight helps on ATV and hurts on persistive; γ-progress helps on ATV and hurts on persistive. With n = 10 binary outcomes, Fisher's test needs roughly ≥5/10 separation to reach p < 0.05.
- **R2-7.1** Label all ablation results as exploratory and remove "confirms" wording (README §Headline 2, `ADVERSARIAL_ANALYSIS.md` §2).
- **R2-7.2** If ablations are a primary claim, pre-register 2–3 contrasts and run n ≈ 30 per arm, which gives about 80% power for 0.3 → 0.7. Also use a continuous outcome, such as eval success rate under a *stochastic* policy or the area under the learning curve, which carries more information per seed than a 0/1 greedy solve.

### 3.3 Pre-update and clamp probes: report what the data shows

| arm (10 seeds, ATV) | greedy solve | `P(int\|TV)` IQM | dwell IQM |
|---|---|---|---|
| baseline (`violate=False`, `clamp=False`) | 3/10 | 11.1% | 8.2% |
| `violate_pre_update_order=True` | **7/10** | **6.1%** | 14.8% |
| `clamp_lp_nonnegative=True` | 5/10 | **3.3%** | 11.3% |

On the project's own preferred trap metric (`P(int|TV)`, R3.5), both "violations" make the agent **less** trapped and more successful. The README reports only the dwell increase ("modestly increase TV dwell without inducing TV lock-in"), leaving out the metric that goes the other way. Note also that the baseline row is literally the same 10 runs as `main|action_triggered_tv|gamma_progress` (bit-identical). It is one control, not three.
- **R2-8.1** Report all three metrics in the text. State that, in this environment, neither C1 (clamp) nor C3 (ordering) produces the predicted noisy-TV failure, and downgrade their "CRITICAL" labels in `ADVERSARIAL_ANALYSIS.md` to "theoretically motivated, not empirically supported here".
- **R2-8.2** Use fresh seeds for probe arms so the duplicated controls aren't counted as independent corroboration.

### 3.4 The oscillator sweep dropped the condition that broke GEHC

v1 found GEHC breaks at periods 512 and 1024 (98% trap). Round 1 (R3.9) found the v1 explanation wrong because runs were too short for matrices to recur, and asked for **longer runs**. v2 instead set `OSCILLATOR_PERIODS = (32, 128, 256)`. Its `req_updates = max(num_updates, ceil(12·period/64))` logic would have run 96 / 192 / 384 updates for 512 / 1024 / 2048 automatically.

The remaining v2 oscillator evidence (n = 5) shows small solve-rate differences (GEHC 1/5, 2/5, 1/5 vs γ-progress 3/5, 3/5, 2/5), with no tests.
- **R2-9.1** Restore periods 512, 1024 and 2048 with ≥3 full cycles each and 10 seeds. Report the results whatever they show. If cost is the issue, drop the 32-period arm, which is the least informative.
- **R2-9.2** In the docs, state explicitly that the v1 slow-oscillator breakpoint is **untested** in v2, not resolved.

### 3.5 "Fair NovelD" overreaches

`noveld_simhash` hashes raw normalized observations with 12 random hyperplanes. Every TV press therefore flips bits through the 16 noise dimensions; under persistive noise, 32 of 48 dimensions are noisy. Failure under noise is guaranteed by the design. In the literature, observation-only episodic methods hash or kNN-match **learned embeddings** that filter uncontrollable variation (NGU uses inverse-dynamics features; Tang et al. also propose AE-learned hashes).
- **R2-10.1** Add `noveld_learned_hash`: SimHash or kNN over the ICM inverse-dynamics encoder φ(s), which the repo already trains. That is the fair test of "is episodic restriction without an oracle robust?"
- **R2-10.2** Report the SimHash collision rate (distinct `(cell, key)` states per bucket in `clean_sparse`) and the bucket-reuse rate on TV presses. This quantifies both under- and over-counting.
- **R2-10.3** Fix `ADVERSARIAL_ANALYSIS.md` §1: the observation is 48-dim with a 16-dim aux channel, not "24-dim with an 8-dim noise channel".

### 3.6 Claims from runs not in the archive

- **Variational empowerment** ("0/5 diagnostic seeds", `ba_raw = 1.488`, "53.9% Room-A center dwell"): there are no `variational_empowerment` trials in `runs.jsonl`. (The only "empowerment" tags are `gehc_no_empowerment`.) The explanation is plausible, but the doc also writes `max_π I_π(A;S'|s)`, while the implementation computes `I_π` under the *current* policy, not a capacity.
- **cuda:1 corruption** ("reproducible, single-process confirmation"): one assertion during a benchmark warmup, with no committed reproducer and no CPU cross-check. It is consistent with a device fault, but it is one event, not a reproduction.
- **R2-11.1** Add `experiments/diag_empowerment.py` and `experiments/repro_cuda1.py`, write their outputs to `results/diagnostics/`, and cite those files. Otherwise label both claims as anecdotal.

---

## 4. Round-1 items still open (but described as resolved)

README §"What Changed in v2" says "Every actionable defect was resolved before running the v2 campaign." These were not:

| R1 item | Status | What remains |
|---|---|---|
| **R4.3** Equal tuning budget; held-out seeds or regimes | ❌ Not done | Baselines use defaults. GEHC's `target_kl` (4.0 nats sum → 0.25 per dim) and `prior_dropout` (0.15 → 0.25) were changed after v1 results on seeds 0–4, and v2 reuses seeds 0–9. Tuning on the test set is still possible. |
| **R2.5** Normalizer drift for EMA shadows | ❌ Not done | `obs_rms` keeps updating during training; shadows trained under old statistics are scored under new ones. Only a warmup was added. |
| **R2.6** KL treatment consistent between GEHC and the hindsight baseline | ❌ Not done | `hindsight_bvae_proxy` reward includes `β·KL` (`hindsight_reward_include_kl=True`); GEHC computes `kl_new` and discards it. |
| **R2.10** Real Jarrett-style invariance critic | ❌ Not done | Only the β-VAE proxy exists (now honestly labelled). "Curiosity in Hindsight" itself is still untested. |
| **R3.7** Probe labelled by ground-truth reducibility | ⚠️ Partial | Negatives are now diverse (good). Positives are still "any C/D cell, forever", which never expires once learned. ERIR/count methods are scored with `p_ep = 1`, which disables the very component that makes them robust: `noveld_oracle` AUROC = 0.004 and `oracle_count` = 0.5 (constant) are artifacts of the probe, not of the methods. |
| **R4.5** Power | ⚠️ Partial | n = 10 primary and n = 5 for curves. Only very large effects (≥ 0.6 in solve rate) survive Holm. |
| **R3.9** Oscillator cycles | ⚠️ Changed, not fixed | See §3.4. |
| **R6.1** Re-queue dead workers | ⚠️ Partial | Timeout + liveness check added; **re-queue is not implemented**, though the docstring claims it. A hard worker crash aborts the campaign once the other workers finish. |

- **R2-12.1** Replace "Every actionable defect was resolved" with a per-item status table like the one above.
- **R2-12.2** For confirmatory claims, run a **fresh seed block** (e.g. 100–129) never used during development. Give each method the same small random-search budget on seeds 0–9.

---

## 5. Methodology & statistics (remaining)

### 5.1 Only the main matrix is tested
The pairwise Fisher tests cover only `main_matrix` greedy solve rates. Ablations, probes, reward-free coverage and entropy, oscillator, procedural, and every `P(int|TV)` comparison have **no test**, yet the docs say "cleanly confirms", "confirming", and "transfers reliably".
- **R2-13.1** Extend `analysis.py` with: Mann-Whitney or permutation tests on continuous metrics (`P(int|TV)`, coverage IQM, eval success rate), Fisher tests for ablations and probes, and one FDR family per *section*, with the primary contrasts pre-declared.

### 5.2 The test family is diluted by oracle comparisons
The 180 Fisher tests include 45 pairs per regime, many of them oracle-vs-oracle or oracle-vs-baseline comparisons with no scientific interest. This reduces Holm power for the contrasts that matter (GEHC vs γ-progress, GEHC vs best observation-only method, simhash vs oracle).
- **R2-13.2** Define a small primary family (e.g. 4 regimes × 3 contrasts = 12 tests) and report all-pairs as secondary.

### 5.3 Censoring in `steps_to_first_solve`
16.8% of trials never solve, and are assigned `total_steps + 1`. IQM and bootstrap then treat them as observed values.
- **R2-13.3** Use Kaplan-Meier median time-to-solve with the log-rank test, or report the "solved by budget" fraction together with the conditional median among solvers.

### 5.4 Greedy eval carries one bit
Of 930 trials, 373 have greedy success exactly 1.0, 544 exactly 0.0, and only 13 lie in between. With deterministic argmax, a single start state, and dynamics deterministic except for observation noise, the "64 eval episodes" are essentially 64 copies of one trajectory.
- **R2-13.4** Describe greedy eval as a per-seed binary indicator. Add a continuous success metric, such as the stochastic-policy success rate (already computed but not used in the tables) or success from randomized start cells.

### 5.5 Training budget
`num_updates` dropped from 75 (v1) to 55 (v2; the `PPOConfig` default is 60), i.e. 450,560 env steps. Several methods are censored at that budget, so rankings may depend on it.
- **R2-13.5** Plot learning curves of eval success against env steps for all methods. Check whether the ranking at 55 updates still holds at 110.

### 5.6 Reward sign matters, and no control tests it
Signed γ-progress (and therefore GEHC) has **negative** expected reward on noise and on mastered states (SymPy check 1 and §2.5). Return-std scaling in `RunningReturnScaler` doesn't center rewards, so these methods effectively apply a *penalty field*, while RND, ICM and the ensemble apply bonuses. Many of the "trap immunity vs exploration drive" differences may simply reflect bonus vs penalty.
- **R2-13.6** Add centered variants of every method (subtract the running mean of raw intrinsic reward) as a controlled factor.

---

## 6. Engineering & hygiene

1. **Resume uses tags only.** `run_batch_jsonl` skips any tag already in `runs.jsonl`, even if its config or `git_sha` differs. **R2-14.1:** key on `(tag, sha256(config), git_sha)`. Refuse to resume across a different SHA unless `--allow-mixed` is passed.
2. **Re-queue is missing** (see §4). **R2-14.2:** track `in_flight[worker_id] = tag` via a "started" message and re-queue it when the worker dies.
3. **The wall assert forces a GPU sync every step** (`.any().item()`). **R2-14.3:** accumulate a device-side violation flag and check it once per rollout.
4. **Procedural TV candidates:** with `(2,2)`, the 3×3 zone contains the start cell (1,1), as in seeds 2, 3 and 9. With `(1,4)`, the zone lies on row 1, the direct corridor from the start. The comment "off main A→B corridor" is wrong for 2 of the 5 candidates. **R2-14.4:** choose candidates whose zone is at Chebyshev distance ≥2 from the start and from shortest paths.
5. **Stale docstrings.** The white-noise test claims "paired encoder shadows"; the GEHC docstring and the `prior_dropout` comment say progress "guarantees E[ΔL] ≤ 0". That holds only in the scalar linear model (SymPy check 1), not for the MLP. **R2-14.5:** align the wording.
6. **`tv_int_share`** uses |reward| over the 3×3 *zone* rather than over *triggered* transitions, and absolute values for signed rewards. **R2-14.6:** report the signed share on triggered transitions separately.
7. **The benchmark changed after the data was produced** (`runner.py` diff in `14d7d0c`). This is benign, since the change only affects `benchmark_gpu_scaling`, but the manifest SHA (`4c1c4b1`) is not the code that produced `gpu_scaling.json`. **R2-14.7:** record the SHA in `gpu_scaling.json` as well.

---

## 7. Prioritized action plan

**Phase 1: corrections to documents (no compute)**
1. Fix the false "lowest across every regime" claim (§3.1), remove "confirms the mechanism" (§3.2), report all probe metrics (§3.3), and state the oscillator gap (§3.4).
2. Withdraw procedural results and procedural AUROCs (§2.1–2.2), and the "uncontaminated coverage" wording (§2.3).
3. Replace "every defect resolved" with the status table in §4. Explain the `git_dirty` values (§2.4). Label the empowerment and cuda:1 claims as unarchived (§3.6).

**Phase 2: code fixes (cheap)**
4. `layout_seed` split + tests (R2-1.1), probe built on the training layout + trigger assert (R2-2.1), a real `terminate_on_goal=False` eval (R2-3.1).
5. Provenance over tracked source with a content hash (R2-4.1); resume keyed on config + SHA; worker re-queue.
6. White-noise test on full GEHC and all ablation modes; constant-bonus and centered-reward controls (R2-5.1, R2-5.2, R2-13.6).
7. `noveld_learned_hash` (R2-10.1); a probe with ERIR enabled and expiring positives (§4, R3.7).
8. KL consistency (R2.6) and frozen or paired normalizers (R2.5).

**Phase 3: confirmatory re-run**
9. Equal random-search tuning on seeds 0–9 for every method, then a fresh seed block (100+) for final numbers.
10. Restore slow oscillator periods with ≥3 cycles; re-run procedural with matched and OOD layouts; n ≈ 30 for the 2–3 pre-registered ablation contrasts.
11. Learning curves and a longer-budget check; Kaplan-Meier time-to-solve; tests on every reported comparison.

---

## Appendix A: evidence and how it was produced

All computations used the project `.venv` at HEAD (`14d7d0c`) on `cuda:0` and `results/runs.jsonl`, whose SHA matches the manifest.

- **Dataset integrity:** 930 records, all `ok`, 930 unique tags; `git_sha` = `4c1c4b1` for all; `git_dirty = True` for **all 930**, `git_diff_hash = d62fc0130d2e` for all; device `cuda:0` for all. Tag prefixes: main 400, rewardfree 200, abl 140, probe_procedural 50, probe_osc 45, probe_gamma 30, probe_beta 25, probe_preorder 20, probe_clamp 20. There are **no `variational_empowerment` trials**.
- **Determinism:** 40/40 duplicate-config pairs are identical in `total_full_goals` and `eval_greedy_success_rate` (main ↔ `abl gehc_full` for ATV and persistive; main γ-progress ↔ `probe_preorder` False ↔ `probe_clamp` False). `probe_gamma g=0.96` ≡ main γ-progress (seeds 0–4).
- **Procedural layout mismatch:** `CurioMazeGPU(EnvConfig(randomize_layout=True, seed=s+k))` for k ∈ {1000, 2000, 9000, 50001, 60001}. Walls and `tv_pos` are equal to training in 0/10 seeds for each of eval-greedy, eval-stochastic, probe and warmup.
- **Probe negative trigger rate:** `CurioMazeGPU.step` was patched to capture `tv_triggered` for the 512-env probe batch. Fixed layout: 1.00 in all seeds. Procedural: [1.00, 1.00, 0.46, 0.08, 0.70, 0.00, 1.00, 0.68, 0.00, 0.27].
- **Fixed-horizon coverage confound:** Pearson r(`eval_stoch_success_rate`, `eval_fixed_horizon_coverage`) = 0.424 over the 400 main trials. Mean coverage is 0.364 (success > 0.9, n = 241) vs 0.261 (success < 0.1, n = 144).
- **Greedy eval granularity:** greedy success exactly 0 in 544 trials, exactly 1 in 373, strictly between in 13. `solved_greedy` agrees with `solved_training` in 96.0% of trials. 16.8% of trials are censored for first solve.
- **`P(INTERACT|TV)` means (main, 10 seeds):** ATV: GEHC 0.047, γ-prog 0.145, ICM 0.192, Ensemble 0.381. Persistive: **ICM 0.022**, GEHC 0.072, γ-prog 0.108, Ensemble 0.119. Siphon: GEHC 0.023, γ-prog 0.127, ICM 0.209, RND 0.288.
- **Ablation Fisher tests:** see the table in §3.2. The smallest p is 0.057.
- **Probe IQMs** (from `aggregated_summary.json`): preorder False 3/10, `P(int)` 0.111, dwell 0.082; violate=True 7/10, 0.061, 0.148; clamp=True 5/10, 0.033, 0.113.
- **GEHC dual ascent** (main, 40 runs, final update): β ∈ [0.0056, 0.117], median 0.027, never at either clamp; final per-dimension KL median 0.133 (target 0.25). There's no evidence of β being driven into the catastrophic regime, so R2.4 is resolved in practice.
- **Geodesic floor:** the setup of `test_nondegenerate_white_noise_vanishing_gamma_and_gehc` (obs_dim 16, hidden 64, 90 steps, tail 45) with `gehc_progress_mode="none"`: mean reward +0.0110, std of step means 0.0010, mean `d_FR` 0.205 rad. Full GEHC: −0.046. Test configuration: −0.085.
- **Oscillator (n = 5, 55 updates for every period):** solve and `P(int|TV)`. P=32: γ 3/5 0.102, GEHC 1/5 0.048, SimHash 3/5 0.486. P=128: γ 3/5 0.065, GEHC 2/5 0.012, SimHash 1/5 0.511. P=256: γ 2/5 0.486, GEHC 1/5 0.313, SimHash 2/5 0.502.
- **Procedural training vs greedy-eval solves (10 seeds):** no_curiosity 5 vs 3; SimHash 3 vs 2; Ensemble **6 vs 1**; γ-prog 4 vs 2; GEHC 3 vs 1.
- **AUROC artifacts (main ATV means):** noveld_oracle 0.004, oracle_count 0.500, no_curiosity 0.500, ensemble 0.991, SimHash 0.911.
- **Tests and lint:** `pytest` 27 passed in 5.62 s; `ruff check` clean.
