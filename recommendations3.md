# Recommendations, Round 3: Adversarial Review of Epistemic Curiosity Lab v2.1

**Sweep time:** 2026-12-29 17:00 CST (scheduled sweep #3) · **Baseline (round 2):** `14d7d0c` + working-tree diff · **Reviewed:**
- commit `db2e8f1` ("Refactor v2.1"; code, tests, diagnostics scripts);
- the completed supplement `results/runs_v2_1_supplement.jsonl` (160/160 trials, `db2e8f1`, `git_dirty = false` on all 160);
- `results/diagnostics/{cuda1_repro,empowerment_diag}.json`;
- commit `1318ef3` ("Publish v2.1 supplement …", committed during this sweep): `README.md`, `ADVERSARIAL_ANALYSIS.md`, `SESSION.md`, `EXECUTION_LOG.md`, `LITERATURE_SYNTHESIS.md`, `results/README.md`, `plotting.py`, two diagrams, `aggregated_summary.json`, diagnostics, and the supplement archive.

**Predecessors:** [`recommendations.md`](recommendations.md) (R1.x), [`recommendations2.md`](recommendations2.md) (R2-x.y)

Every number was recomputed from the raw JSONL or by running code (see Appendix A). `pytest`: **31/31 passed** (14.6 s). `ruff`: clean.

---

## 0. What changed since round 2

| Change | Where | Verified |
|---|---|---|
| `layout_seed` split from noise seed; training/warmup/probe/eval share one layout; separate OOD eval | `envs.py`, `ppo.py` | ✅ Test + data: matched procedural solve rates ≈ fixed map |
| Probe copies training `walls`/`tv_pos` and asserts 100% negative TV trigger | `envs.py` | ✅ Asserts pass on all 50 procedural trials |
| `terminate_on_goal=False` for fixed-horizon eval | `envs.py`, `ppo.py` | ✅ Implemented and tested, but see §2.2 |
| Provenance over tracked source + content hash; drift check per trial; SHA- and config-keyed resume; worker re-queue | `ppo.py`, `runner.py` | ✅ 160/160 clean, single SHA |
| Device-side wall flag (one sync per rollout) | `envs.py` | ✅ |
| New procedural TV candidates ≥3 Chebyshev from start | `envs.py` | ⚠️ See §2.3 |
| `noveld_learned_hash`, `constant_bonus` | `mechanisms.py` | ✅ Implemented; see §2.4 and §3.3 |
| KM time-to-solve, primary 12-contrast family, MW-U on `P(int\|TV)`, ablation and probe Fisher tests, isolated supplement section | `analysis.py` | ✅ Runs; KM verified on hand cases |
| `diag_empowerment.py`, `repro_cuda1.py` + JSON outputs | `experiments/`, `results/diagnostics/` | ✅ Present; see §3.5 |
| Supplement: procedural (50), oscillator 512/1024 (30), learned hash (60), constant bonus (20) | `runs_v2_1_supplement.jsonl` | ✅ 160/160 ok |
| Docs: per-item audit-status table; corrected GEHC claims; withdrawn procedural numbers; downgraded C1/C3; metric disclosure | README & co. (`1318ef3`) | ✅ Mostly accurate; see §4 |

The response to round 2 is thorough and largely honest. The docs now include a per-item remediation table that marks open items as open, which is exactly what R2-12.1 asked for.

---

## 1. Status of round-2 findings (verified against code and data, not docs)

| R2 # | Finding | Status | Evidence |
|---|---|---|---|
| 1 | Procedural mode re-draws the maze for every env | ✅ **Fixed** | `layout_seed` shared; matched procedural solves: Ensemble 6/10 (fixed map 6/10), GEHC 5/10 (6/10), no_curiosity 5/10, γ-prog 4/10, SimHash 1/10 |
| 2 | Probe negatives don't trigger the TV | ✅ **Fixed** | Probe copies layout and asserts `tv_triggered.all()`; all 50 procedural trials passed |
| 3 | "Non-terminating" eval was a no-op | ⚠️ **Partly fixed** | No longer resets, but the confound reversed (§2.2): corr(success, entropy) = −0.48 in the supplement |
| 4 | `git_dirty = true` on all v2 trials | ✅ **Fixed for v2.1** | 160/160 `git_dirty = false`; v2 cause explained in `results/README.md` |
| 5 | False "lowest TV capture in every regime" | ✅ **Fixed in docs** | Now "2 of 3 regimes; ICM significantly beats GEHC on persistive (BH p = 0.0096)". But see §3.1 |
| 6 | Ablations n.s. but called "confirms" | ✅ **Fixed in docs** | Now "Exploratory … 0 of 12 significant". Analysis: min Holm p = 0.69 |
| 7 | Geodesic floor on noise | ✅ **Measured and tested** / ⚠️ control weak | Test asserts `0 ≤ floor < 0.05`; constant-bonus control added but confounded (§3.3) |
| 8 | Slow oscillator periods dropped | ✅ **Fixed** | 512/1024 restored with ≥3 cycles; GEHC 0/5 and 0/5 solve (§3.4). 2048 not restored (minor) |
| 9 | Clamp/order probes reported selectively | ✅ **Fixed in docs** | All three metrics reported; C1/C3 downgraded |
| 10 | Round-1 items listed as resolved | ✅ **Fixed in docs** | R4.3, R2.5, R2.6, R2.10, R3.7, power and budget now marked "Open (Future)" |
| 11 | Weak "fair" NovelD | ✅ **Addressed** | `noveld_learned_hash`: persistive 0/10 → 5/10, ATV 1/10 → 3/10, still below oracle 9–10/10 |
| 12 | Claims from unarchived runs | ✅ **Fixed** / ⚠️ one leftover | Scripts and outputs committed; the cuda:1 claim is now "non-reproduced single event". ⚠️ The "53.9% Room-A center dwell" figure is not measured by `diag_empowerment.py` (§3.5) |
| 13 | Statistics gaps | ✅ **Mostly fixed** | KM, MW, ablation and probe tests added; ⚠️ "pre-declared" family is post hoc (§3.6) |
| 14 | Hygiene items | ✅ **Mostly fixed** | Re-queue, resume key, wall sync, docstrings fixed; ⚠️ TV candidates (§2.3) |

**Round-2 tally:** 10 fixed, 4 partly fixed, 0 untouched.

---

## 2. Executive summary of round-3 findings

| # | Severity | Finding | Consequence |
|---|---|---|---|
| 1 | **HIGH** | **Results depend on the CPU thread count, and it isn't recorded.** Archived `main\|action_triggered_tv\|icm\|s0` reproduces exactly (3,714 goals) only with `torch.set_num_threads(2)`, which campaign workers set. With the default thread count, the **same code** gives 3,487 goals and a different AUROC. This holds for both `4c1c4b1` and `db2e8f1`. | Archived numbers can't be reproduced by calling `run_experiment` directly (README quickstart, both diagnostic scripts) or on a machine with a different default. "Determinism ✅ Resolved" is true only within a fixed thread setting. |
| 2 | **HIGH** | **The non-terminating eval reversed the confound instead of removing it.** Without a reset, a solving agent reaches the goal and parks there. Re-running archived v2 configs on v2.1: ICM ATV s0 entropy 3.33 → 0.82 and coverage 0.31 → 0.25; Ensemble persistive s1 coverage 0.48 → 0.26. In the supplement, corr(success, entropy) = **−0.48** and corr(success, coverage) = +0.35. | Fixed-horizon coverage and entropy still measure exploitation. They now penalize success (entropy) or reward reaching the goal room (coverage). Only goal-free evaluation removes this. |
| 3 | **HIGH** | **Coverage is compared across metric versions.** README Table 2 puts `noveld_learned_hash` (v2.1, non-terminating eval) next to all other methods (v2, resetting eval). The headline "reward-free coverage doubled 11.8% → 24.4%" compares the two definitions. | The coverage claim is unsupported. Solve rates and training-time `P(int\|TV)` *are* comparable across versions (§2.1), so those claims stand. |
| 4 | **MEDIUM** | **GEHC's TV capture is not significantly lower than having no curiosity at all.** In the project's own Mann-Whitney family, GEHC vs `no_curiosity` gives BH p = **0.057** (ATV), **1.0** (persistive: 7.2% vs 7.9%), **0.090** (siphon). GEHC vs γ-progress is also n.s. on ATV (0.13) and persistive (0.81). | GEHC's distinctive property is "lower capture than *other curiosity bonuses*", not "TV immunity". README §Headline 2 ("vs. all observation-only baselines") counts `no_curiosity` in the family but doesn't mention it. |
| 5 | **MEDIUM** | **The constant-bonus control isn't neutral; it actively hurts** (ATV 0/10 vs no_curiosity 2/10; persistive **1/10 vs 6/10**). The likely cause is value-head interference through the shared trunk: a constant non-episodic reward makes `V_int` regress toward a large target. | The "ruling out a constant living bonus" argument leans on a confounded control. It also points to a general confound: **intrinsic value-loss interference can drive method rankings independently of exploration quality**. |
| 6 | **MEDIUM** | **Procedural TV candidates put doorways inside the TV zone.** `(4,5)` covers the A↔B door `(3,6)`; `(5,4)` covers the A↔C door `(6,3)`. The new test checks distance from the start only. | Any agent leaving Room A passes through the TV zone in those layouts, which inflates dwell and capture for reasons unrelated to curiosity. |
| 7 | **MEDIUM** | **The oscillator figure and README mix budgets and commits on one curve.** P ∈ {32, 128, 256} come from v2 (`4c1c4b1`, 55 updates); P ∈ {512, 1024} come from v2.1 (`db2e8f1`, **96 and 192 updates**). | Longer training is confounded with slower switching. The "breakpoint" is real descriptively (GEHC 0/5 and 0/5, SimHash 3/5 and 4/5) but untested (n = 5; GEHC vs SimHash at 1024: Fisher p ≈ 0.048 raw). |
| 8 | **LOW–MEDIUM** | **Leftovers.** "Pre-declared" primary family is post hoc. `ADVERSARIAL_ANALYSIS.md` still cites "53.9% center dwell", which no script measures. `repro_cuda1.py` doesn't replicate the failing configuration. `learned_hash` encoder drift makes episodic counts stale within an episode. Period 2048 not restored. | Wording and reproducibility. |

---

## 3. Detailed findings

### 3.1 CPU thread count is a hidden reproducibility variable (HIGH)

**Evidence** (same `PPOConfig`: `icm`, `action_triggered_tv`, seed 0, 55 updates, `cuda:0`):

| code | `torch.set_num_threads` | total_full_goals | epistemic_auroc_mean |
|---|---|---|---|
| `4c1c4b1` (extracted with `git archive`) | **2** | **3,714** ✅ (= archive) | **0.70380** ✅ |
| `4c1c4b1` | default (32-thread host) | 3,487 | 0.68725 |
| `db2e8f1` (HEAD) | **2** | **3,714** ✅ | **0.70380** ✅ |
| `db2e8f1` | default | 3,487 (×2 runs, identical) | 0.68725 |

So:
- (a) v2.1 did **not** change training dynamics on fixed layouts. That is good news for cross-version solve-rate comparisons.
- (b) The run is deterministic *given* a thread count.
- (c) The thread count changes the trajectory. Some CPU-side op whose reduction order depends on the thread count (numpy, CPU generators, or a CPU fallback) feeds back into training.

`_worker_loop` sets `torch.set_num_threads(2)`, but `run_experiment` does not. The README quickstart (`run_experiment(...)` directly), `diag_empowerment.py`, `repro_cuda1.py`, and `test_same_device_determinism` all run under the default. The default depends on the machine's core count.

**Recommendations.**
- **R3-1.1** Set the thread count inside `run_experiment` (e.g. `torch.set_num_threads(cfg.cpu_threads)` with `cpu_threads: int = 2` in `PPOConfig`). Record it in `summary` with `torch.get_num_threads()`.
- **R3-1.2** Add a test that runs the same config under two thread counts. Either assert equality (if the CPU op can be made thread-invariant) or document the dependence explicitly.
- **R3-1.3** Find the op responsible (bisect by forcing CPU ops to one thread) and move it to the GPU or make it order-invariant.
- **R3-1.4** Qualify the "Determinism ✅ Resolved" row in the README: "bit-identical given device **and** `torch.set_num_threads(2)`".

### 3.2 Non-terminating eval: the confound flipped sign again (HIGH)

With `terminate_on_goal=False`, an agent that reaches the goal keeps collecting `reached_full_goal` and mostly stays put, because the trained policy has never seen post-goal states. Paired re-evaluation of archived configs (same training trajectory, thread-matched; Appendix A):

| trial | metric | v2 eval (resets at goal) | v2.1 eval (no reset) |
|---|---|---|---|
| main ATV icm s0 | fixed-horizon coverage | 0.313 | **0.248** |
| | visitation entropy (nats) | 3.33 | **0.82** |
| main persistive ensemble s1 | fixed-horizon coverage | 0.476 | **0.257** |
| | visitation entropy | 3.66 | **1.00** |

Across the 160 supplement trials: corr(stochastic success, coverage) = +0.345 and corr(success, entropy) = **−0.477**. Both metrics are still functions of exploitation: v1 penalized success through short episodes, v2 rewarded it through repeated re-walks, and v2.1 penalizes it again through parking.

- **R3-2.1** Measure exploration in an eval env **without a goal**: no reward, no reset, a 200-step horizon (`EnvConfig(goal_enabled=False)`, or move the goal off-map). That is the only version that can't be contaminated.
- **R3-2.2** Or compute coverage only up to the first goal visit, and report it alongside time-to-goal.
- **R3-2.3** Mark the README "✅ Resolved in v2.1" row for R2-3.1 as "⚠️ changed, not resolved".

### 3.3 Mixed-metric coverage comparisons (HIGH)

README Table 2 (reward-free) lists `noveld_learned_hash` (dagger, `db2e8f1`, non-terminating eval) next to nine `4c1c4b1` rows (resetting eval). Headline 1 says learned hashing "doubled" reward-free coverage, 11.8% → 24.4%. Per §3.2, the two numbers come from different definitions, so their ratio means nothing. The footnote discloses the version difference but the headline uses the comparison anyway.

What *is* comparable across versions, by §3.1: training-time metrics (`tail_p_interact_given_tv`, `total_full_goals`) and greedy solve rate (the greedy eval is unchanged: resetting, same seeds, same layout for fixed maps). So "persistive 0/10 → 5/10" and "`P(int|TV)` 77.7% → 34.5%" stand.
- **R3-3.1** Re-run reward-free for `noveld_simhash` and `noveld_oracle` (and ideally all ten methods, about 200 trials, ~25 min on 4 workers) at `db2e8f1` with the goal-free eval from R3-2.1. Or drop the coverage half of the claim.

### 3.4 GEHC vs no curiosity on TV capture (MEDIUM)

From the project's own `mannwhitney_tv_capture` family (regenerated here on a scratch copy of `results/`):

| regime | GEHC mean | no_curiosity mean | p_raw | **p_BH** | GEHC vs γ-prog p_BH |
|---|---|---|---|---|---|
| action_triggered_tv | 4.7% | 18.5% | 0.038 | **0.057** | 0.129 |
| persistive_noise | 7.2% | 7.9% | 1.000 | **1.000** | 0.811 |
| deceptive_hindsight_siphon | 2.3% | 12.3% | 0.064 | **0.090** | 0.045 |

GEHC's significant wins are against RND, NovelD-SimHash, Ensemble, the hindsight proxy, and ICM (siphon only), i.e. against *other curiosity bonuses that create TV attraction*. It isn't significantly different from plain PPO in any regime. The plain-PPO policy already avoids pressing INTERACT (`P ≈ 8–19%`, below the 20% uniform rate).
- **R3-4.1** Change README Headline 2 to: "GEHC avoids the TV attraction *induced by* other curiosity bonuses; its capture is statistically indistinguishable from extrinsic-only PPO".
- **R3-4.2** Make "vs `no_curiosity`" a primary contrast. That is the test of whether a curiosity method is *trap-immune* rather than merely *not trap-seeking*.

### 3.5 The constant bonus hurts, so value interference is a confound for every method (MEDIUM)

| regime | constant_bonus | no_curiosity | gehc_no_gamma_true_removal |
|---|---|---|---|
| action_triggered_tv | **0/10** | 2/10 | 3/10 |
| persistive_noise | **1/10** | 6/10 | 7/10 (Fisher vs constant p = 0.020) |

In the non-episodic intrinsic GAE, a constant reward of 1 leaves the *advantage* unchanged once `V_int` converges. Getting there, however, means regressing `V_int` toward the discounted constant (~100 before scaling) through the **shared trunk**, with `vf_coef = 0.5`. The large, early value loss competes with the extrinsic value and policy gradients. Whatever the exact mechanism, a reward with *zero* exploration content changes outcomes by 0/10 vs 6/10. Intrinsic-reward magnitude and value-loss interference therefore have to be controlled before ranking methods.

So the README is right that "geodesic-only ≠ constant bonus" (p = 0.02). But it doesn't follow that the geodesic term helps: `gehc_no_gamma_true_removal` (7/10) ≈ `no_curiosity` (6/10). The most parsimonious reading is that **removing the signed γ-progress term makes GEHC behave like extrinsic-only PPO**.
- **R3-5.1** Replace or supplement `constant_bonus` with a **distribution-matched shuffled control**: compute GEHC's geodesic reward, then permute it randomly across the batch each rollout. This keeps magnitude and value-loss pressure but destroys state dependence.
- **R3-5.2** Add a factor that separates the intrinsic value head from the trunk (a separate critic network for `V_int`), as RND-PPO implementations commonly do via separate heads with a larger capacity. Rerun the top 3 methods to see whether rankings survive.
- **R3-5.3** Log `v_loss_int`, `v_loss_ext` and their trunk-gradient norms per update, so interference can be read off the data.

### 3.6 Procedural TV candidates cover doorways (MEDIUM)

The new candidates `[(4,4),(4,5),(5,4),(5,5),(5,1),(1,5)]` are all ≥3 Chebyshev from the start, but:
- `(4,5)` → zone rows 3–5, cols 4–6 **contains the A↔B doorway (3,6)**;
- `(5,4)` → zone rows 4–6, cols 3–5 **contains the A↔C doorway (6,3)**;
- `(1,5)` → zone covers (1–2, 4–5), on the row-1 approach to the A↔B door.

In these layouts every Room-A exit passes through the TV zone, so `P(INTERACT|zone)` and dwell mix "pressing the TV" with "walking through the door".
- **R3-6.1** Constrain candidates so the zone excludes all doorways and cells on any start→door shortest path, and add a test for it. Report the procedural results stratified by TV candidate.

### 3.7 Oscillator curve mixes budgets and commits (MEDIUM)

| period | source | updates | GEHC solve / P(int) | γ-prog | SimHash |
|---|---|---|---|---|---|
| 32 | v2 `4c1c4b1` | 55 | 1/5 / 4.8% | 3/5 / 10.2% | 3/5 / 48.6% |
| 128 | v2 | 55 | 2/5 / 1.2% | 3/5 / 6.5% | 1/5 / 51.1% |
| 256 | v2 | 55 | 1/5 / 31.3% | 2/5 / 48.6% | 2/5 / 50.2% |
| **512** | **v2.1 `db2e8f1`** | **96** | **0/5 / 64.4%** | 1/5 / 91.0% | 3/5 / 32.4% |
| **1024** | **v2.1** | **192** | **0/5 / 92.5%** | 0/5 / 93.8% | 4/5 / 22.4% |

(Means; README quotes IQMs.) The v1 breakpoint is reproduced: EMA-progress methods lock onto slow oscillators. But period and budget move together: runs at 1024 train 3.5× longer. And SimHash's capture *falls* as the period grows, so the "4/5" may partly reflect the longer budget.
- **R3-7.1** Run every period at a common budget (e.g. 192 updates for all five periods; 75 trials). Or plot curves against env steps.
- **R3-7.2** Add n ≥ 10 and a test for the 512/1024 contrasts. Restore 2048 (~384 updates) for completeness.

### 3.8 Leftovers (LOW–MEDIUM)

1. **"Pre-declared" primary family.** The 12 contrasts were chosen after the v2 data and round-2 review existed. Call it "designated primary family (post hoc)". Only a fresh seed block (R2-12.2, still open) can make it confirmatory.
2. **Empowerment "53.9% Room-A center dwell".** `diag_empowerment.py` records `ba_raw`, entropy, solves and a geometry check, but **no dwell measurement**. Remove the figure or add the measurement. Also: corner start (1,1) has the same 1-step capacity as the doorway (log 3), so the "doorway repulsion" story predicts start-corner repulsion too, which is untested. And 0/5 vs no_curiosity's 2/10 is not a significant difference (Fisher p ≈ 0.52).
3. **`repro_cuda1.py`** runs a different configuration (64 envs, 32-step rollouts, 6 updates, no warmup, no eval) from the failing one: the `benchmark_gpu_scaling` **B = 32** warmup with probe and eval. A non-reproduction on a different workload is weak evidence. **R3-8.1:** replicate the exact failing config in a 50-run loop and add `compute-sanitizer` output.
4. **`noveld_learned_hash` staleness.** `inv_enc` is updated every minibatch, but `_ep_table` keeps counts from earlier rollouts of the same episode (episodes last about 3 rollouts), hashed under older encoder weights. **R3-8.2:** reset the table when the encoder changes, or hash with a slowly updated EMA copy of the encoder. Also note the env's channel-0 action marker deliberately makes the TV *controllable*, so inverse-dynamics filtering is expected to keep it. The 3/10 on ATV follows from the env's design, not from a limit of the method.
5. **`tv_signed_int_share`** is new but not yet reported or tested.

---

## 4. Claims in the `1318ef3` docs (checked against data)

| Claim (README at `1318ef3`) | Verdict |
|---|---|
| 1,090 single-GPU trials, 160/160 v2.1 clean | ✅ True |
| SimHash vs oracle: ATV 1/10 vs 9/10 (Holm 0.012), persistive 0/10 vs 10/10 (Holm 0.0001) | ✅ Matches the primary family |
| Learned hash: persistive 0 → 5/10, ATV 1 → 3/10, `P(int)` 77.7 → 34.5%, 70.0 → 44.6% | ✅ Solves and training metrics comparable (§3.1); `P(int)` values are IQMs (means: 32.9%, 41.4%) |
| Learned hash: "reward-free coverage doubled 11.8% → 24.4%" | ❌ Compares different coverage definitions (§3.3) |
| GEHC lowest capture on 2/3 regimes; ICM beats it on persistive (BH 0.0096) | ✅ True. ⚠️ Leaves out that GEHC ≈ `no_curiosity` (§3.4) |
| ATV: MW Holm p = 0.0038 vs RND/SimHash/Ensemble | ✅ True |
| Siphon: "p_bh ≤ 0.0451 vs all observation-only baselines" | ⚠️ False for `no_curiosity` (BH 0.090), which the family includes |
| Persistive: GEHC 2/10 vs Ensemble 9/10, primary BH 0.0219 | ✅ True (Holm 0.055) |
| Constant bonus 0/10 ATV, 1/10 persistive vs 7/10 (p = 0.0198) | ✅ Numbers true. ⚠️ "7/10" is the persistive arm only (ATV no-gamma is 3/10); the inference is confounded (§3.5) |
| Slow oscillator: severe lock-in for both EMA methods | ✅ Descriptively true; ⚠️ budget confound and no test (§3.7) |
| Procedural: matched ≈ fixed map; OOD 2/10; v2 procedural withdrawn | ✅ True |
| Clamp and order downgraded; all metrics reported | ✅ True |
| cuda:1: "intermittent, non-reproduced single event" | ✅ Honest; see §3.8 (3) |
| "Determinism ✅ Resolved" | ⚠️ Only at fixed thread count (§3.1) |
| "Non-terminating eval ✅ Resolved in v2.1" | ⚠️ Confound reversed, not removed (§3.2) |
| "Pre-Declared Primary Fisher Family" | ⚠️ Post hoc (§3.8 (1)) |
| Open items table (R4.3, R2.5, R2.6/R2.10, R3.7, power) | ✅ Accurate and honest |

---

## 5. Prioritized action plan

**Doc corrections (minutes)**
1. Remove or qualify the "coverage doubled" claim (§3.3). Add the `no_curiosity` comparison to Headline 2 (§3.4). Fix the siphon "vs all" wording. Qualify the determinism row and the non-terminating-eval row (§3.1, §3.2). Rename "pre-declared". Drop the "53.9%" figure.

**Code (cheap)**
2. Set `cpu_threads` inside `run_experiment` and record it (R3-1.1); add a thread-count test (R3-1.2).
3. Goal-free exploration eval (R3-2.1).
4. Doorway-free TV candidates + test (R3-6.1).
5. Shuffled-reward control; separate intrinsic critic; log value-loss interference (R3-5.1–5.3).
6. Learned-hash table reset or EMA encoder (R3-8.2).

**Compute (about 1–2 h on 4 workers)**
7. Reward-free suite for all methods under the goal-free eval (about 200 trials).
8. Oscillator sweep at a common 192-update budget, n = 10, including 2048.
9. Then the still-open confirmatory block: equal tuning budget on seeds 0–9, final numbers on seeds 100–129 (R2-12.2).

---

## Appendix A: evidence and how it was produced

All runs used the project `.venv` on `cuda:0` while the supplement was finishing on the same GPU. Determinism was unaffected: two in-process runs were identical.

- **Change detection:** `git log 14d7d0c..HEAD` → `db2e8f1`. Working tree at 16:59: `?? results/diagnostics/`, supplement JSONL growing (129 → 132 lines in 20 s), PID `run_v2_1_supplement.py --workers 4`. Completed 160/160 before analysis. Doc, plot and summary edits appeared during the sweep and were committed as `1318ef3` at about 17:08 (README +258 lines, ADVERSARIAL_ANALYSIS +178, …).
- **Supplement integrity:** 160 records, all `ok`; `(git_sha, git_dirty) = (db2e8f1, False)` for all 160. SHA-256 of `runs_v2_1_supplement.jsonl.gz` = `e8bc70dd…`.
- **Thread dependence:** `git archive 4c1c4b1 src` extracted to the scratchpad. `run_experiment(PPOConfig(method="icm", regime="action_triggered_tv", seed=0, num_updates=55))` with `torch.set_num_threads(2)` → 3,714 / 0.70380 (equals the archive); default → 3,487 / 0.68725; HEAD with 2 threads → 3,714 / 0.70380; HEAD default twice → 3,487 / 0.68725 both times; HEAD default with `eval_episodes=0` → 3,487.
- **Eval-definition change:** HEAD with the archived configs (training identical when thread-matched). ICM ATV s0 coverage 0.3134 → 0.2478 (0.2488 at 2 threads), entropy 3.333 → 0.816. Ensemble persistive s1 coverage 0.4761 → 0.2573, entropy 3.659 → 1.003.
- **Supplement correlations (160 trials):** r(stoch success, coverage) = 0.345; r(stoch success, entropy) = −0.477.
- **Procedural (v2.1):** matched / OOD / training solves: no_curiosity 5/2/5, SimHash 1/0/1, Ensemble 6/2/7, γ-prog 4/2/4, GEHC 5/2/5. Mean AUROC 0.50, 0.84, 0.95, 0.47, 0.61. Mean `P(int|TV)` 0.078, 0.620, 0.353, 0.218, 0.024.
- **Oscillator (v2.1, n = 5):** P=512: γ 1/5 (0.910), GEHC 0/5 (0.644), SimHash 3/5 (0.324). P=1024: γ 0/5 (0.938), GEHC 0/5 (0.925), SimHash 4/5 (0.224). Updates 96 and 192.
- **Learned hash (n = 10):** clean 7 (SimHash 9, oracle 9); ATV 3 (1, 9); persistive 5 (0, 10); siphon 5 (5, 9). Mean `P(int|TV)` 0.047 / 0.414 / 0.329 / 0.259. Reward-free coverage 0.243 (ATV), 0.259 (persistive) under the v2.1 eval.
- **Constant bonus (n = 10):** ATV 0/10, persistive 1/10. Fisher vs `gehc_no_gamma_true_removal` (persistive 7/10): p = 0.020.
- **Analysis regenerated on a scratch copy** (`summarize_v2_all` on copied `results/`): primary family (k_a/k_b, p_raw, p_holm): clean GEHC–Ens 5/10 p = 0.0325 Holm 0.29; ATV SimHash–oracle 1/9 p = 0.0011 Holm 0.012; persistive GEHC–Ens 2/9 p = 0.0055 Holm 0.055; persistive SimHash–oracle 0/10 Holm 0.0001; all GEHC–γ contrasts Holm 1.0. MW GEHC vs no_curiosity BH: 0.0565 / 1.0 / 0.0896; vs γ-prog BH: 0.129 / 0.811 / 0.045; vs ICM persistive BH 0.0096 (GEHC worse). Ablation min Holm 0.687. Probe Fisher: preorder p = 0.179, clamp p = 0.650.
- **KM check:** `[10 solved, 20 solved, 100 censored, 100 censored]` → KM median 20, conditional median 15; `[10 solved, 3 censored]` → KM median None. Both correct.
- **Tests and lint:** `pytest` 31 passed in 14.57 s; `ruff check` clean.
- **Round-3 baseline saved** to the scratchpad `baseline_r3/` (HEAD `1318ef3`, working-tree diff, status, results checksums).
