# Recommendations, Round 7: Second-Pass Audit of v2.3 (No New Commits)

**Date:** 2026-12-30
**HEAD:** `7dc1558` (unchanged since round 6; working tree clean apart from the untracked `recommendations6.md` and this file)
**Baseline snapshot:** `/tmp/claude-1000/s/088909026645/scratchpad/baseline_r7`
**Checks:** pytest 34/34 passed · ruff clean · all result archives byte-identical to round 6

Nothing changed in the code or data since round 6. This round therefore audits areas earlier rounds had not examined closely, all against the existing raw JSONL:

- the independence assumption behind the N = 30 tests;
- what the TV-capture metric measures;
- the greedy-eval threshold and the training budget;
- the internals of the GEHC empowerment gate and progress term;
- the shuffled-geodesic control on the metric it was never scored on.

---

## 0. What changed since round 6

| Area | Change |
|---|---|
| Commits | None (`git log` HEAD = `7dc1558`) |
| Results | `runs*.jsonl(.gz)` and `diagnostics/*.json` checksums identical to the round-6 baseline |
| Tests / lint | 34/34, clean (unchanged) |

---

## 1. Status of round-6 findings

No code or docs changed, so every round-6 item is still open. One item is refined by new evidence in this round.

| R6 # | Finding | Status | Note |
|---|---|---|---|
| 1 | `manual_seed` inside `fork_rng(devices=[])` reseeds the CUDA RNG | ⏳ Open | |
| 1.2 | Test checks only the CPU RNG | ⏳ Open | |
| 1.3 | Relabel "init stream" as "init + sampling seed" | ⏳ Open | |
| 2 | "Stability verified" is weak; report 72% paired agreement | ⏳ Open, **refined** (§3.1) | 72% is exactly what independence predicts. The env seed carries no outcome information |
| 3 | ICM > GEHC holds only on ATV | ⏳ Open | |
| 4 | Constant-bonus harm unexplained | ⏳ Open | |
| 5 | "Pre-registered" should say "in-repo, commit `f65ea5b` 18:25" | ⏳ Open | |

---

## 2. Executive summary of round-7 findings

| # | Severity | Finding | Effect on claims |
|---|---|---|---|
| R7-1 | **MEDIUM (interpretive)** | The **shuffled-geodesic control was scored only on solve rate.** On TV capture, the *state-dependent* geodesic-only GEHC is far below its shuffled twin on ATV: 2.3% vs 13.8%, MW p = 0.007, n = 10, cross-commit. The shuffled twin sits at plain-PPO level. | The docs say the geodesic's state dependence brings "no evidence" of benefit. That is true for solving but likely false for the one confirmed GEHC effect. The geodesic term is the leading candidate for *why* GEHC suppresses TV interaction. |
| R7-2 | LOW–MEDIUM | **"Genuine Action-TV Repulsion" is the wrong word.** GEHC's time in the TV zone is no lower than plain PPO's: ATV 13.7% vs 15.9%, p = 0.21; persistive p = 0.80. What drops is pressing INTERACT *inside* the zone. | Rename the headline to "INTERACT suppression". Report dwell and trigger rate next to `P(INTERACT \| zone)`. |
| R7-3 | LOW–MEDIUM | `P(INTERACT \| zone)` is **strongly tied to solve status** (point-biserial r = −0.55, p = 5e-30). Agents that solve pass through the zone without stopping. GEHC's ATV effect survives stratifying by solve status (perm p < 5e-5). On persistive noise, stratifying *uncovers* a GEHC effect: raw p = 0.0014, exploratory. | The confirmed ATV result stands. The persistive null was partly masked, because plain PPO solves more there and solvers interact less. |
| R7-4 | LOW | The **empowerment gate does not discriminate the TV.** On TV-interact transitions it is *highest* (0.89–0.90, against 0.87 for moves and 0.81–0.82 for INTERACT outside the zone). INTERACT in the zone is 98–99% decodable from (s, s′) by design. The v2 ablation agrees: removing the gate leaves ATV capture unchanged (4.9% vs 4.7%). | The GEHC docstring says the gate prioritizes "controllable frontiers over passive distractors". The Action-TV is controllable, so the gate cannot do that here. Attribute the effect elsewhere (R7-1). |
| R7-5 | LOW | **Docstring vs code: the progress term is unclamped by default** (`clamp_lp_nonnegative=False`), but the GEHC docstring states `r_prog = max(min(…), 0)`. Under random-policy training, GEHC's mean reward on TV-interact transitions is ≈ 0 or slightly negative (−0.019 to +0.004). | Fix the docstring. The signed term may make the TV mildly *aversive*, which is a different mechanism from "zero reward on noise". |
| ✅ | — | **Verified:** the N = 30 independence assumption holds (§3.1). Greedy success is effectively binary, so the 0.5 threshold is not fragile (§3.5). The 55-update budget has plateaued (§3.6). | Strengthens the confirmatory block. |

---

## 3. Detailed findings

### 3.1 The env-seed pairing induces no outcome correlation (verification; refines R6-2)

In the confirmatory block, each env seed 100–114 is run twice, once per init offset (1000 and 2000). If the env seed (env noise stream, warm-up, probe) influenced outcomes, the pairs would be correlated. The Fisher tests at N = 30 would then overstate independence.

- Observed pair concordance: **129/180 = 0.717**. (Round 6 reported 130/180; that was an off-by-one on my part. The percentage, 72%, is unchanged.)
- Expected under independence, given each cell's solve rate (Σ p² + (1−p)²): **0.728**.
- Permutation test (shuffle partners within each cell, 20,000 draws): p(concordance ≥ observed) = **0.71**.
- Per-cell φ ranges from −0.58 to +0.29 with no consistent sign. That is noise across 12 cells.

**Conclusion.** The env seed explains none of the outcome variance. All of it comes from the init + sampling stream (R6-1). The 30 trials per cell behave as independent, so the pre-registered Fisher and Mann-Whitney tests are valid as run.

This also sharpens R6-2. The 72% figure is not evidence of "stability" or of "instability". It is exactly the independence baseline. Report it together with its expected value.

- **R7-1.1** In ADVERSARIAL_ANALYSIS, replace "init-stream stability verified" with: "Paired concordance 0.717 vs 0.728 expected under independence (perm p = 0.71): env seed carries no outcome information; trials are effectively independent."

### 3.2 The shuffled-geodesic control on TV capture (MEDIUM, interpretive)

`shuffled_gehc_geo` (v2.2) permutes the geodesic-only GEHC reward across the batch. That keeps the reward's distribution and removes its state dependence. The docs (README:48) judge it only on solve rate: "4/10 … indistinguishable from geodesic-only … no evidence that the Fisher-Rao term's state dependence aids exploration."

Scored on TV behaviour, using the raw per-trial records:

| ATV, n = 10 each | Geodesic-only (`gehc_no_gamma_true_removal`, v2 `4c1c4b1`) | Shuffled geodesic (v2.2 `2e2c832`) | `no_curiosity` (v2) | Geo vs shuffled MW p | Shuffled vs PPO MW p |
|---|---|---|---|---|---|
| P(INTERACT \| zone) | **2.3%** | 13.8% | 18.5% | **0.0073** | 0.43 |
| TV trigger rate | 0.1% | 2.4% | 7.3% | **0.0022** | 0.21 |
| TV dwell rate | 5.1% | 14.0% | 29.2% | 0.026 | 0.064 |

On persistive noise the direction is the same but not significant: 3.9% vs 9.8%, p = 0.12.

**Interpretation.** Taking the state dependence out of the geodesic reward takes its TV suppression with it. The shuffled control behaves like plain PPO. So the geodesic term is the best current candidate for the mechanism behind GEHC's one confirmed effect (lower ATV capture than PPO, Holm 0.00055). "No evidence the state dependence helps" holds for solving only.

**Caveats.**
1. Cross-commit: v2 at `4c1c4b1` vs v2.2 at `2e2c832`. v2.2 pinned CPU threads and changed procedural TV placement. The fixed layout used here should be unaffected, but this is not a same-commit comparison.
2. n = 10 and post hoc.
3. One test out of six shown.

**Fixes.**
- **R7-2.1** Rerun geodesic-only vs `shuffled_gehc_geo` vs full GEHC at one commit, on ATV, with N = 30. Pre-register TV capture (`tail_p_interact_given_tv`) as the primary endpoint. About 90 trials, roughly 15 min at the v2.3 throughput.
- **R7-2.2** Until then, change README:48 to: "no evidence the geodesic's state dependence aids *solving*; exploratory evidence (n = 10, cross-commit) that it drives the reduction in ATV interaction."

### 3.3 "Repulsion" vs INTERACT suppression (LOW–MEDIUM)

Per trial over N = 30, `no_curiosity` vs `gehc`:

| Regime | Metric | GEHC | PPO | MW p (raw) |
|---|---|---|---|---|
| ATV | P(INTERACT \| zone) | 4.1% | 14.1% | 9e-5 |
| ATV | TV trigger rate (per step) | 0.78% | 2.65% | 0.0008 |
| ATV | **TV dwell rate** | **13.7%** | **15.9%** | **0.21** |
| Persistive | P(INTERACT \| zone) | 4.8% | 8.5% | 0.28 |
| Persistive | **TV dwell rate** | **15.1%** | **14.2%** | **0.80** |

GEHC agents spend as much time in the TV zone as plain PPO agents. They just press INTERACT there less often. Every method's dwell is 10–25%, including the oracle at 14.8%, so passing through the zone is largely forced by where it sits on the path. "Repulsion" suggests the agent avoids the zone, which the data contradict.

- **R7-3.1** README Headline 2: change "Genuine Action-TV Repulsion" to "Suppressed INTERACT inside the Action-TV zone (dwell unchanged)".
- **R7-3.2** Add dwell rate and trigger rate as columns in Table 1 next to `P(INTERACT | zone)`.

### 3.4 Capture is associated with solve status (LOW–MEDIUM)

Over all 360 confirmatory trials, `tail_p_interact_given_tv` and `solved_greedy` have point-biserial **r = −0.55** (p = 5e-30). For every method, agents that solve interact less: for example, ATV `no_curiosity` solved 5.0% vs unsolved 18.0%. A method that solves more will therefore look less captured, whether or not it resists the TV at all.

Stratifying GEHC vs `no_curiosity` by solve status (within-stratum rank permutation, 20,000 draws):

| Regime | P(INTERACT \| zone) | Trigger rate | Dwell |
|---|---|---|---|
| ATV | p < 5e-5 (solved 0.5% vs 5.0%; unsolved 6.8% vs 18.0%) | 0.0013 | 0.16 |
| Persistive | **p = 0.0014** (solved 1.3% vs 1.8%; unsolved 8.8% vs 20.0%) | 0.010 | 0.76 |

- The confirmed ATV result is robust: it holds within solvers and within non-solvers.
- On persistive noise the pre-registered test was null (Holm 0.72), partly because PPO solves more there (19 vs 16). Within strata, GEHC interacts less.
- Caveat: solve status is a *post-treatment* variable. Stratifying on it is descriptive, not causal adjustment. Report it as exploratory and do not promote it to a confirmed result.
- Per init offset, the ATV effect has the same sign in both halves: i1000 p = 0.075, i2000 p = 0.0004.

- **R7-4.1** In ADVERSARIAL_ANALYSIS §2, state that capture and solve rate are linked (r = −0.55). Give the stratified ATV result as a robustness check. Give the stratified persistive result as exploratory.
- **R7-4.2** For future work, a cleaner capture endpoint is P(INTERACT | zone) measured in the **reward-free** suite, where there is no goal-path confound. The v2.2 reward-free ATV numbers already lean the same way (GEHC 10.0% vs PPO 19.9%, n = 10).

### 3.5 The greedy-eval threshold is not fragile (verification)

`solved_greedy = eval_greedy_success_rate ≥ 0.5` over 64 episodes. Of 360 confirmatory trials, **354 score exactly 0.0 or 1.0**, and none score between 0.3 and 0.7. Greedy and stochastic solve calls agree in 97.2% of trials. The binary endpoint therefore matches the continuous one, and moving the threshold anywhere in (0.15, 0.75) would change no classification.

### 3.6 The training budget has plateaued (verification), and how unsolved runs fail

Over 450,560 steps (55 updates): across all 12 cells, at most two runs per cell first solve in the final 25% of training. At most two unsolved runs per cell show rising goal counts at the end. Running longer would not plausibly reorder the methods.

Unsolved runs split into two kinds, and the docs treat them as one. The table counts training goals reached by runs that never solved:

| Cell | Unsolved | 0 goals | 1–9 goals | ≥ 10 goals |
|---|---|---|---|---|
| ATV `gehc` | 17 | 8 | 8 | 1 |
| ATV `no_curiosity` | 21 | 9 | 9 | 3 |
| Persistive `gehc` | 14 | 2 | 6 | 6 |
| Persistive `noveld_simhash` | 29 | 7 | 16 | 6 |

About half of the failures reached the goal at least once and still failed to learn it. That is a credit-assignment or consolidation failure, not purely an exploration failure.

- **R7-6.1** (LOW) In Table 1 or in the text, split failures into "never reached goal" and "reached but not learned".

### 3.7 GEHC empowerment gate and progress-term sign (LOW)

**Experiment** (`/tmp/claude-1000/s/088909026645/scratchpad/r7_gate.py`):
- A standalone GEHC module was trained on random-policy rollouts, using the same 55 × 64 × 128 schedule and minibatch 1024 as the real runs.
- It was then scored on the last rollout, split by transition type.
- 3 seeds × 2 regimes. Results were consistent across seeds; ATV seed 0 is shown.

| Transition type | n | Gate | Inverse model q(a_true \| s, s′) | GEHC reward |
|---|---|---|---|---|
| INTERACT in TV zone | 441 | **0.896** | **0.994** | 0.001 (range −0.019 to +0.004) |
| Move | 6,519 | 0.870 | 0.885 | 0.006 |
| INTERACT outside zone | 1,232 | 0.819 | 0.586 | 0.004 |

- On ATV, INTERACT in the zone writes a marker of 1.5 into `aux[0]`, so the inverse model decodes it almost perfectly. The gate is therefore *largest* on the distractor. The Action-TV is controllable by construction, so a controllability gate cannot screen it out.
- The gate only ranges over about 0.81–0.90, so it acts as a near-constant multiplier.
- This agrees with the v2 ablation: `gehc_no_empowerment` capture is 4.9% vs 4.7% for full GEHC on ATV.
- The **signed** progress term gives near-zero or negative reward on TV transitions. `clamp_lp_nonnegative=False` by default (`mechanisms.py:112`). The class docstring (`mechanisms.py:900–902`) states `r_prog = max(min(L_fast − L_new, L_slow − L_new), 0)`, which is the clamped form.
- Caveat: these numbers come from random-policy data. On-policy distributions differ.

**Fixes.**
- **R7-5.1** Correct the docstring to the signed form. Or, if the clamp is meant to be the default, change the default and say so, since that would invalidate the confirmatory block.
- **R7-5.2** Drop or qualify "prioritize causally controllable frontiers over passive distractors". None of the trap regimes contains a passive distractor (`passive_noisy_tv` is not in the confirmatory set).
- **R7-5.3** Log the gate and reward means on `tv_triggered` vs other transitions per update. It costs two extra `float()` calls in `ppo.py` and would make the mechanism visible in the real runs.

---

## 4. Claims checked against the data

| Claim (location) | Verdict | Evidence |
|---|---|---|
| All confirmatory p-values (README Table 2) | ✅ Match (round 6; data unchanged) | |
| N = 30 trials are independent (implicit in Fisher/MW) | ✅ **Holds** | Concordance 0.717 vs 0.728 expected, perm p = 0.71 |
| "Genuine Action-TV Repulsion" (README:37) | ⚠️ **Mis-described** | Dwell n.s. (p = 0.21); INTERACT inside the zone is what drops |
| "GEHC suppresses TV interaction below PPO" (ATV) | ✅ Robust | Holds within solvers and non-solvers; same sign in both init halves |
| Persistive GEHC ≈ PPO on capture | ⚠️ Masked | Stratified p = 0.0014 (exploratory, post-treatment) |
| "No evidence the geodesic's state dependence aids exploration" (README:48) | ⚠️ **Incomplete** | True for solving; on ATV capture, geo-only 2.3% vs shuffled 13.8%, p = 0.007 |
| Empowerment gate "prioritizes controllable frontiers over passive distractors" (docstring) | ✗ Not supported here | Gate is highest on TV-interact; ablation shows no capture change |
| `r_prog = max(…, 0)` (docstring) | ✗ Code is unclamped by default | `mechanisms.py:112` |
| "8/15 · 8/15 … proving v2's 2/10 was an unlucky draw" (README:39) | ⚠️ Overstated | 2/10 vs 16/30 Fisher p = 0.082. Consistent with chance; "proving" is too strong, and v2 used other seeds and no `init_seed` |
| Greedy ≥ 0.5 endpoint | ✅ Not fragile | 354/360 trials at exactly 0 or 1 |
| 55-update budget adequate | ✅ Plateaued | At most 2 late first-solves or rising unsolved runs per cell |

---

## 5. Action plan

**Do first (wording and docstrings, no reruns):**
1. R7-3.1: change "Repulsion" to "INTERACT suppression (dwell unchanged)". Add dwell and trigger-rate columns.
2. R7-2.2: qualify the shuffled-geodesic sentence (solving only; capture evidence pending).
3. R7-5.1 and R7-5.2: fix the progress-clamp docstring and the gate claim.
4. R7-1.1: replace "stability verified" with the concordance-vs-independence statistic.
5. README:39: change "proving … unlucky draw" to "consistent with" (Fisher p = 0.082).
6. Carry over from round 6: the R6-1 CUDA RNG fix and test, R6-1.3 relabel, Holm family statement, pre-registration timestamp.

**Then (one small confirmatory run, ~15 min):**
7. R7-2.1: same-commit N = 30 ATV run of full GEHC, geodesic-only and `shuffled_gehc_geo`, with TV capture as the pre-registered primary endpoint. If the geodesic-only < shuffled gap holds, that is the first *mechanistic* result for GEHC.

**Optional:**
8. R7-5.3: log the gate and reward split by `tv_triggered`.
9. R7-6.1: split failures into "never reached goal" vs "reached but not learned".
10. R7-4.2: make reward-free P(INTERACT | zone) a capture endpoint without the goal-path confound.

---

## Appendix A: evidence

All scripts are in `/tmp/claude-1000/s/088909026645/scratchpad/` and run with `.venv/bin/python -I`, reading the committed `results/*.jsonl.gz`.

| Script | Computes |
|---|---|
| `r7_data.py` | Pair concordance vs independence, permutation test, TV dwell / trigger / P(INTERACT\|zone) by method, point-biserial with solve status |
| `r7_strat.py` | Within-solve-status rank permutation test (GEHC vs PPO), per-init-offset MW |
| `r7_eval.py` | Greedy success distribution, greedy vs stochastic agreement |
| `r7_budget.py`, `r7_unsolved.py` | Late first-solves, rising goal counts, goal counts among unsolved runs |
| `r7_shuf.py` | Geodesic-only (v2 ablation) vs `shuffled_gehc_geo` (v2.2) vs PPO capture |
| `r7_gate.py` → `r7_gate.json` | Empowerment gate, inverse-model accuracy and GEHC reward by transition type (random-policy training, 3 seeds × 2 regimes, `cuda:0`) |

Key raw numbers:
- Concordance 129/180 observed; 131.0 expected analytically and 130.4 as the permutation null mean; p = 0.7068.
- Point-biserial solved vs P(INTERACT \| zone): r = −0.551, p = 5.4e-30.
- Fisher 2/10 vs 16/30: p = 0.0823.
- Gate on ATV TV-interact across seeds: 0.896, 0.891, 0.890. Moves: 0.870, 0.869, 0.872.

Environment note: `r7_gate.py` failed at CUDA lazy initialization in this shell with "device=1, num_gpus=1". Setting `CUDA_VISIBLE_DEVICES=0` explicitly fixed it. The project's own scripts and tests were unaffected (34/34 passed with the same setting). This looks like a local environment quirk (one 4080 SUPER and one 5070 visible), not a project bug, so it is noted only for anyone reproducing the scratch scripts.

---

## Cumulative scorecard, rounds 1–7

| Round | Main findings | Status |
|---|---|---|
| R1 | Mixed devices and versions, wrong Fisher-Rao, vacuous proofs | Fixed |
| R2 | Procedural layout and probe bugs, no-op eval, dirty provenance | Fixed |
| R3 | Thread dependence, eval confound, GEHC ≈ PPO at n = 10 | Fixed; GEHC < PPO on ATV capture *confirmed* at N = 30 |
| R4 | Reward-free oracles use the goal reset; controls | Fixed (reset-free training) |
| R5 | Critic "discovery" was an init artifact; n = 10 dominated by init | Fixed: claim withdrawn; pre-registered N = 30 block |
| R6 | GPU RNG reseeded during init; "invariance" and "stability" overstated | Open (minor) |
| R7 | Independence verified; capture effect is INTERACT suppression, not repulsion; likely driven by the state-dependent geodesic (untested at N = 30); gate and clamp docstrings wrong | Open (wording, plus one ~15-min confirmatory run) |

**Overall.** The confirmatory block holds up: trials are independent, the endpoint is not fragile, and the budget has plateaued. Most of what remains is description. The one substantive open question is mechanistic: GEHC's confirmed reduction in ATV interaction lines up with its state-dependent geodesic term, the component the docs currently call useless. A same-commit N = 30 run of geodesic-only vs shuffled would settle it.
