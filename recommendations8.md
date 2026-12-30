# Recommendations, Round 8: Adversarial Review of v2.4 (Mechanistic ATV Study and Round-6/7 Fixes)

**Date:** 2026-12-30
**HEAD:** `87baf6b` (data and docs) on top of `b66e336` (code); working tree clean
**Baseline snapshot:** `/tmp/claude-1000/s/088909026645/scratchpad/baseline_r8`
**Checks:** pytest 34/34 passed · ruff clean · 2,075 trials, all `ok`, all `cuda:0`; all 1,145 v2.1–v2.4 trials `git_dirty = false`

---

## 0. What changed since round 7

| Commit | Time (CST) | Content |
|---|---|---|
| `b66e336` | 00:15 | CUDA-aware `fork_rng` in `run_experiment` and `DualHeadActorCritic`; GEHC docstring rewritten (signed progress, narrow gate); per-update `tv_trig_raw_int_mean` / `nontv_raw_int_mean` logging; `unsolved_goal_split` and trigger-rate summaries; pre-registered `MECHANISTIC_ARMS` / `MECHANISTIC_CONTRASTS`; extended RNG test |
| `87baf6b` | 00:30 | 90-trial v2.4 mechanistic ATV archive (`gehc_full`, `gehc_geodesic_only`, `shuffled_gehc_geo`; env seeds 200–214 × init offsets 3000/4000); README, ADVERSARIAL_ANALYSIS and results README updated |

The contrasts were committed before the data, and the data were produced by that same clean commit. The manifest and per-trial provenance agree: 90/90 at `b66e336`, clean, `cpu_threads = 2`.

---

## 1. Status of round-6 and round-7 findings

| # | Finding | Status | Evidence |
|---|---|---|---|
| R6-1.1 | `manual_seed` in `fork_rng(devices=[])` reseeds CUDA | ✅ **Fixed** | At HEAD, toggling `separate_int_critic` leaves actor weights (−0.025969), the next CPU draw (0.008925) **and** the next CUDA draw (0.954597) identical. Changing `init_seed` with the env seed fixed leaves the first rollout CUDA draw identical (0.083609 for env 200 with init 3200 or 4200) |
| R6-1.2 | Test checks only the CPU RNG | ✅ Partly | The test now checks CUDA for the `DualHeadActorCritic` fork. The `run_experiment` `init_seed` fork is still untested (R8-5) |
| R6-1.3 | Relabel v2.3 offsets "init + sampling" | ✅ Fixed | README Table 1 and ADVERSARIAL_ANALYSIS §1 |
| R6-2 / R7-1.1 | "Stability verified" | ✅ Fixed | Replaced by concordance 0.717 vs 0.728 expected, p = 0.71 |
| R6-3 | ICM > GEHC on ATV only | ✅ Fixed | Headline 2 |
| R6-5 | Pre-registration wording and family structure | ✅ Fixed | Timestamps and "two 10-contrast families, Holm each" stated |
| R7-2.1 | Same-commit N = 30 geodesic vs shuffled run | ✅ **Done** | 90 clean trials. Pre-registered primary is **null** (§3.2) |
| R7-2.2 | Qualify the shuffled-geodesic sentence | ✅ Fixed | README §5 bullet |
| R7-3.1 / 3.2 | "Repulsion" → INTERACT suppression; dwell and trigger columns | ✅ Fixed | Headline 2, Table 1 |
| R7-4.1 | Capture–solve coupling and stratified check | ✅ Fixed | Exploratory caveat stated |
| R7-4.2 | Reward-free capture endpoint | ⏳ Open | Listed as future work |
| R7-5.1 / 5.2 | Docstring: signed progress; gate does not screen controllable TVs | ✅ Fixed | `mechanisms.py:893–913` |
| R7-5.3 | Log reward split by TV-trigger | ✅ Done, **but the aggregate is biased** | R8-1 |
| R7-6.1 | Never-reached vs reached-not-learned split | ✅ Fixed | `unsolved_goal_split`, Table 1 |
| README:39 "proving" | → "consistent with chance (p = 0.082)" | ✅ Fixed | |
| R6-4 | Constant-bonus harm unexplained | ⏳ Open (honestly labelled) | |

**14 of 16 items addressed.** The remediation is thorough and the null result is reported as a null.

---

## 2. Executive summary of round-8 findings

| # | Severity | Finding | Effect on claims |
|---|---|---|---|
| R8-1 | **MEDIUM** | **The new TV-reward telemetry is biased toward zero.** `tv_trig_raw_int_mean` is set to 0.0 in updates with no TV triggers, and the tail average then includes those zeros. 20–44% of tail updates have no triggers. Corrected, the geodesic-only tail TV/non-TV ratio is **1.01** (p = 0.53), not the reported "28% lower". The same bias gives a *shuffled* reward a spurious 12% gap (24/30 runs, p = 8e-5), which a permuted reward cannot really have. | The "28% lower geodesic reward on TV triggers" claim (Table 2B; ADVERSARIAL_ANALYSIS §2) is an artifact. Corrected: the geodesic penalizes TV **early** (ratio 0.87, 29/30 runs, p = 4e-9), not in the tail. Full GEHC's negative TV reward is real and stronger than reported (−0.035, not −0.024). |
| R8-2 | LOW–MEDIUM | **My round-7 hypothesis was not confirmed.** The geo-only vs shuffled gap shrank from 11.5 pp (2.3% vs 13.8%, exploratory) to 4.2 pp (5.0% vs 9.2%, pre-registered p = 0.126, Holm 0.25). That pattern is typical of a post hoc pick regressing to the mean. The stratified (p = 0.0019) and paired (p = 0.061) re-analyses are post hoc rescues of a pre-registered null. | The docs' "point toward a real TV-vs-nonTV signal" is too warm. State that the pre-registered test failed and that the follow-up must pre-register its analysis. |
| R8-3 | LOW–MEDIUM | **The CUDA fix created common random numbers across arms**, which no analysis uses. At the same (init, env), the three arms now share identical initial weights and an identical sampling stream. Their `P(INTERACT \| zone)` values correlate (Spearman 0.37–0.48, p ≤ 0.047). The pre-registered MW-U treats arms as independent samples. That is valid but wastes the pairing. | Future pre-registrations should name a **paired** test. Paired Wilcoxon, post hoc: geo vs shuffled p = 0.061, full vs shuffled p = 0.015 raw (Holm 0.046). |
| R8-4 | LOW–MEDIUM | **The v2.3 archive no longer reproduces at HEAD.** I re-ran `v23_confirm\|action_triggered_tv\|no_curiosity\|i1000\|s100`: goals went 1 → 0 and `P(INTERACT \| zone)` 0.0739 → 0.1366. That is expected after the RNG fix, but README §Reproduce tells users to re-run v2.3 at HEAD. v2 still reproduces exactly (0.080507). | Add "v2.3 reproduces at `git checkout f65ea5b` only". Add one golden-trial regression test per archive. |
| R8-5 | LOW | The extended test covers the `DualHeadActorCritic` fork only. The `run_experiment` `init_seed` fork, the one that actually leaked in v2.3, has no test. | Add a test: same `seed`, different `init_seed` → same first-rollout CUDA draw. |
| R8-6 | LOW | Wording: "**exact independent replication** of v2.3's 13/30!" is a matching count, not a replication. "**Directly confirming** Round 7's … aversive mechanism": the aversive TV reward in full GEHC is real, but it has **no behavioural effect** beyond geodesic-only (capture 3.8% vs 5.0%, p = 0.61; stratified p = 0.97). | Use "same count (13/30)". Use "the signed progress term gives negative reward on TV triggers, but this does not reduce capture relative to geodesic-only." |
| ✅ | — | **Verified:** within each arm, the two init offsets of an env seed share a CUDA stream now, but their outcomes stay uncorrelated (ρ −0.23 to +0.18; solve concordance 0.47–0.60 vs 0.50–0.52 expected). The N = 30 MW and Fisher tests remain valid. All v2.4 table numbers except the telemetry tail columns match my recomputation. | |

---

## 3. Detailed findings

### 3.1 Zero-filled TV-reward telemetry (MEDIUM)

`ppo.py` (b66e336) logs one value per update:

```python
tv_trig_raw_int_mean = float(raw_int_flat[tv_mask].mean().item()) if n_tv_trig > 0 else 0.0
...
"tail_tv_trig_raw_int_mean": float(np.mean([h["tv_trig_raw_int_mean"] for h in tail])),
```

An update with no TV triggers contributes 0.0 to the tail mean. Low-capture arms have many such updates, so their TV mean is pulled toward 0. Positive rewards look smaller and negative rewards look less negative. The non-TV mean is never zero-filled, because there are always non-TV transitions. The comparison is therefore biased in a known direction.

How many of the 14 tail updates have no triggers (30 runs × 14 = 420 per arm):

| Arm | Zero-trigger tail updates |
|---|---|
| `gehc_full` | 185 (44%) |
| `gehc_geodesic_only` | 138 (33%) |
| `shuffled_gehc_geo` | 81 (19%) |

Recomputed from the per-update `history`, averaging only updates with at least one trigger:

| Window | Arm | Reported TV | **Corrected TV** | Non-TV | Corrected TV/non-TV | Runs TV < non-TV | Signed-rank p |
|---|---|---|---|---|---|---|---|
| u1–10 | `gehc_full` | +0.0769 | +0.0867 | +0.1435 | 0.60 | 29/30 | 4e-9 |
| u1–10 | `gehc_geodesic_only` | +0.0218 | +0.0226 | +0.0262 | **0.87** | **29/30** | **4e-9** |
| u1–10 | `shuffled_gehc_geo` | +0.0235 | +0.0243 | +0.0240 | 1.01 | 10/30 | 0.12 |
| tail | `gehc_full` | −0.0240 | **−0.0352** | +0.0210 | −1.67 | 29/30 | 6e-9 |
| tail | `gehc_geodesic_only` | +0.0062 | +0.0088 | +0.0086 | **1.01** | 12/30 | **0.53** |
| tail | `shuffled_gehc_geo` | +0.0073 | +0.0082 | +0.0082 | 1.01 | 14/30 | 0.57 |

The shuffled arm is the internal check. Under the biased metric it shows TV < non-TV in 24/30 runs (p = 8e-5). A batch-permuted reward cannot really have a class gap, so that result comes from the metric. Corrected, the gap vanishes (1.01).

**What the corrected data say:**
- The geodesic term *does* carry a state-dependent TV signal, but **only early in training**: about 13% less reward on TV triggers in updates 1–10, in 29/30 runs. By the tail it is gone.
- This is consistent with an early, transient shaping effect. It does not support the docs' "28% lower in the tail".
- Full GEHC's signed progress term makes TV triggers clearly aversive throughout training, more so than reported.

**Fixes.**
- **R8-1.1** Log `NaN` when `n_tv_trig == 0` and aggregate with `np.nanmean`. Better, log the per-update sum and count and pool them (Σ sum / Σ count), which weights updates by trigger count.
- **R8-1.2** Regenerate Table 2B and the ADVERSARIAL_ANALYSIS §2 telemetry bullets from `history`. No rerun is needed, because the per-update values and `tv_trigger_rate` are archived.
- **R8-1.3** Replace "28% lower geodesic reward on TV triggers" with "≈13% lower in updates 1–10 (29/30 runs), no difference in the tail".

### 3.2 The pre-registered mechanistic test is null; treat the rescues as hypotheses (LOW–MEDIUM)

| Contrast (MW-U, `P(INTERACT \| zone)`) | Means | p raw | p Holm |
|---|---|---|---|
| geo-only vs shuffled (my R7-1 hypothesis) | 5.0% vs 9.2% | 0.126 | 0.252 |
| full vs shuffled | 3.8% vs 9.2% | 0.068 | 0.204 |
| full vs geo-only | 3.8% vs 5.0% | 0.610 | 0.610 |

These match the docs exactly. Secondary endpoints (trigger, dwell, solve) are all Holm ≥ 0.17.

**My hypothesis was not confirmed.** The exploratory cross-commit gap of 11.5 pp shrank to 4.2 pp. The geo-only arm moved from 2.3% to 5.0% and the shuffled arm from 13.8% to 9.2%. That is the expected behaviour of an effect picked post hoc from n = 10 data.

The docs then offer two rescues:
1. A within-solve-status stratified permutation test. I reproduce it: geo vs shuffled p = 0.0019, full vs shuffled p = 0.0006, full vs geo p = 0.97.
2. The telemetry, which R8-1 corrects.

The stratification argument is coherent. Shuffled solved slightly more (16 vs 12), and solvers interact less, which shrinks the unstratified gap. But the analysis was proposed *after* seeing data with this pattern. Solve status is post-treatment. And the pre-registration named a different test. Three analyses have now been run on one dataset (MW, stratified, paired), and only the non-pre-registered ones are significant.

- **R8-2.1** In README §3 and ADVERSARIAL_ANALYSIS §2, lead with: "The pre-registered test did not support the geodesic-mechanism hypothesis (Holm 0.25)." Present the stratified result as hypothesis-generating. Drop "point toward a real TV-vs-nonTV signal", since the corrected telemetry shows the tail signal is absent.
- **R8-2.2** The reward-free follow-up (R7-4.2) is the right next step. **Pre-register both the endpoint and the test** (e.g. paired Wilcoxon on reward-free `P(INTERACT | zone)`, 3 contrasts, Holm) before running.

### 3.3 Common random numbers across arms (LOW–MEDIUM)

After `b66e336`, the global CUDA stream at rollout start depends only on `cfg.seed` (the env seed). Initial weights depend only on `init_seed`. All three arms construct the same `GEHCModule`/`DualHeadActorCritic` layout, and `shuffled_gehc_geo` subclasses `GEHCModule`. So at a given (init, env) the arms start from **bit-identical weights and the same random stream**. They differ only in the reward function. This is a textbook common-random-numbers design.

| | Spearman ρ of `P(INTERACT \| zone)` at matched (init, env) | p |
|---|---|---|
| geo-only vs shuffled | 0.38 | 0.039 |
| full vs shuffled | 0.37 | 0.047 |
| full vs geo-only | 0.48 | 0.007 |

Paired Wilcoxon, post hoc, on 30 matched pairs: geo vs shuffled p = 0.061, full vs shuffled p = 0.015 (Holm 0.046), full vs geo p = 0.98.

Within an arm, the two init offsets of one env seed also share a CUDA stream now. Their outcomes stay uncorrelated (ρ −0.23 to +0.18, all p > 0.4; solve concordance matches the independence expectation). So the unpaired MW and Fisher tests remain **valid**, just inefficient.

- **R8-3.1** State the common-random-numbers property in the v2.4 method description.
- **R8-3.2** For the next pre-registration, specify a paired test (Wilcoxon signed-rank on matched (init, env), or a stratified permutation by env seed). That is the most powerful *legitimate* way to recover the efficiency the stratified rescue was reaching for.

### 3.4 The v2.3 archive no longer reproduces at HEAD (LOW–MEDIUM)

| Trial | Archive | HEAD `87baf6b` |
|---|---|---|
| `v23_confirm\|action_triggered_tv\|no_curiosity\|i1000\|s100` | goals 1, P(INTERACT \| zone) 0.073935 | goals **0**, **0.136628** |
| `main\|action_triggered_tv\|no_curiosity\|s0` (v2) | goals 0, 0.080507 | goals 0, 0.080507 ✅ |

This is a direct and expected consequence of the RNG fix. Every trial with `init_seed` set now gets a different sampling stream. v2.2 `separate_int_critic=True` runs (no `init_seed`) are affected too, because the `trunk_int` fork now restores CUDA. Nothing is wrong with the archives. But README §Reproduce step 3 ("Re-run the … v2.3 confirmatory … suites on cuda:0") implies they reproduce at HEAD, and they won't.

- **R8-4.1** README §Reproduce: "v2.3 (and v2.2 separate-critic) archives reproduce bit-for-bit only at their recorded commits (`git checkout f65ea5b` / `2e2c832`). At HEAD, re-runs are statistically, not bitwise, comparable."
- **R8-4.2** Add a golden-trial test per archive. Run one short archived config at its commit's semantics and assert `total_full_goals` and one float. Mark it `slow` if needed. This would have flagged the semantic change automatically.

### 3.5 The test gap on the `run_experiment` fork (LOW)

`test_separate_critic_init_invariance_and_init_seed_split` now checks the CUDA stream around `DualHeadActorCritic` construction. The v2.3 leak, though, was in the **outer** `run_experiment` fork (`ppo.py:447–451`), which nothing tests. My check (`/tmp/claude-1000/s/088909026645/scratchpad/r8_rng.py`) confirms it is fixed: the first rollout CUDA draw is 0.083609 for env 200 with both init 3200 and 4200, and 0.382775 for env 201 with both inits. But a regression would go unnoticed.

- **R8-5.1** Add a test: two `run_experiment` calls with equal `seed` and different `init_seed` (`num_updates=1`, `eval_episodes=0`). Assert that the first sampled action batch is identical and that the initial actor weights differ.
- Minor: the inner fork uses `torch.cuda.current_device()` rather than the model's device. That is correct in practice, because `run_experiment` calls `torch.cuda.set_device(dev)` first. A direct caller constructing the model for `cuda:1` without `set_device` would leak again. Passing `device` explicitly would remove the dependency.

### 3.6 Wording (LOW)

1. "`13/30 (43.3%)` (**exact independent replication** of v2.3's `13/30`!)". Same count on fresh seeds; the 95% CI is [27, 61], so it is consistent with v2.3, not a replication of anything specific. Use "same solve count as v2.3 (13/30)".
2. "tail TV-trigger rewards **strictly negative / aversive** … **directly confirming** Round 7's unclamped signed-progress aversive mechanism". The negative reward is real (27/30 runs negative; corrected mean −0.035). But full GEHC does not capture less than geo-only (3.8% vs 5.0%, p = 0.61; stratified p = 0.97). So the aversive reward has no demonstrated *behavioural* effect. Say that.
3. ADVERSARIAL_ANALYSIS still reports 0.0007896 for the ATV trigger-rate contrast as "p_raw = 0.0008". That is fine, but it was computed post hoc in round 7. Label it "(exploratory)" for consistency with the stratified results.

---

## 4. Claims checked against the data

| Claim (location) | Verdict | Evidence |
|---|---|---|
| 2,075 trials, 0 errors, all `cuda:0` | ✅ | 930 + 160 + 315 + 580 + 90; all `ok` |
| 1,145/1,145 v2.1–v2.4 `git_dirty = false` | ✅ | v2 (930) dirty, as documented since round 2 |
| v2.4: 90/90 at `b66e336`, clean, 2 threads | ✅ | Per-trial and manifest |
| v2.4 Table 2B solve, `P(INTERACT \| zone)`, trigger, dwell, unsolved split | ✅ Match | `r8_mech.py` |
| v2.4 primary MW-U p raw/Holm (0.126/0.252, 0.068/0.204, 0.610) | ✅ Match | |
| Stratified p (0.0022, 0.0011, 0.997) | ✅ Match within permutation noise (0.0019, 0.0006, 0.969) | `r8_strat.py` |
| Tail raw `r_int` TV columns; "28% lower" for geo-only | ✗ **Biased** | Corrected ratio 1.01, p = 0.53 (R8-1) |
| "Batch shuffling largely erases the TV-vs-nonTV gap" | ⚠️ Right conclusion, wrong numbers | The biased metric shows a gap for shuffled too; corrected, both geo-only and shuffled tails show none |
| CUDA RNG invariance (R6-1) | ✅ Fixed | `r8_rng.py` |
| "Unit-tested bit-identical for BOTH CPU and CUDA RNG" (scorecard) | ⚠️ Partly | Only the inner fork is tested (R8-5) |
| Reproduce step 3 (re-run v2.3 at HEAD) | ✗ Not bitwise | R8-4 |
| v2 archive reproduces at HEAD | ✅ | 0.080507 identical |

---

## 5. Action plan

**Do first (no reruns; regenerate from archived `history`):**
1. R8-1.1 to R8-1.3: fix the zero-fill in `ppo.py`. Recompute Table 2B and the §2 bullets from `history` using trigger-weighted pooling. Correct "28% lower".
2. R8-2.1: lead the v2.4 section with the pre-registered null. Frame the stratified result as hypothesis-generating.
3. R8-4.1: add the per-archive reproduction commit to README §Reproduce.
4. R8-6: fix the "replication" and "directly confirming" wording.

**Then:**
5. R8-5.1 and R8-4.2: add the `run_experiment` `init_seed` CUDA test and the golden-trial regression tests.
6. R8-2.2 and R8-3.2: pre-register the reward-free mechanistic follow-up with a **paired** test before running. About 90 trials, ~15 min.

**Still open from earlier rounds:**
- The constant-bonus mechanism (R6-4).
- Equal hyperparameter search across baselines (R4.3).

---

## Appendix A: evidence

All scripts are in `/tmp/claude-1000/s/088909026645/scratchpad/` and run with `CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I` from the project root.

| Script | Computes |
|---|---|
| `r8_rng.py` | CPU/CUDA RNG after the critic toggle; first rollout CUDA draw for (env 200/201) × (init 3xxx/4xxx) |
| `r8_mech.py` | v2.4 provenance, per-arm summaries, pre-registered MW-U + Holm, paired Wilcoxon, Fisher, within-env and across-arm correlation, per-init halves, 15-cluster means |
| `r8_tel.py`, `r8_tel2.py` | Zero-trigger tail updates; biased vs corrected TV reward means, u1–10 and tail; sign tests |
| `r8_strat.py` | Within-solve-status rank-permutation tests (20,000 draws) |
| `r8_repro.py` | Re-runs one v2.3 and one v2 archived config at HEAD and compares them with the archive |

Key raw numbers:
- Zero-trigger tail updates (of 420): full 185, geo 138, shuffled 81.
- Biased-metric shuffled gap: 24/30 runs TV < non-TV, signed-rank p = 7.9e-5. Corrected: 14/30, p = 0.57.
- Across-arm Spearman at matched (init, env): 0.38 / 0.37 / 0.48.
- v2.3 trial at HEAD: goals 1 → 0; P(INTERACT \| zone) 0.073935 → 0.136628.

---

## Cumulative scorecard, rounds 1–8

| Round | Main findings | Status |
|---|---|---|
| R1 | Mixed devices and versions, wrong Fisher-Rao, vacuous proofs | Fixed |
| R2 | Procedural layout and probe bugs, no-op eval, dirty provenance | Fixed |
| R3 | Thread dependence, eval confound, GEHC ≈ PPO at n = 10 | Fixed; GEHC < PPO on ATV capture confirmed at N = 30 |
| R4 | Reward-free oracles use the goal reset; controls | Fixed (reset-free training) |
| R5 | Critic "discovery" was an init artifact; n = 10 dominated by init | Fixed: claim withdrawn; pre-registered N = 30 block |
| R6 | GPU RNG reseeded during init; "invariance" and "stability" overstated | **Fixed** in v2.4 (outer-fork test still missing) |
| R7 | Capture is INTERACT suppression, not repulsion; geodesic mechanism hypothesis; gate and clamp docstrings | Wording and docstrings fixed; **the geodesic hypothesis failed its pre-registered test** |
| R8 | Zero-filled TV telemetry fabricates a tail gap; post hoc rescue of a null; unused common random numbers; v2.3 not reproducible at HEAD | Open (one code fix and table regeneration, no rerun needed) |

**Overall.** v2.4 is a clean, honestly reported pre-registered test, and it came back null on the hypothesis I proposed. The confirmed v2.3 results are unaffected.

The one substantive new problem is the telemetry bias. It turns "no tail difference" into an apparent 28% gap, and it does so even for a shuffled reward. Fixing it needs only a recompute from archived history. The corrected picture is simpler than the docs':
- the geodesic term penalizes TV triggers early in training and not later;
- full GEHC's signed progress term penalizes them throughout;
- neither has been shown to drive the confirmed capture effect.
