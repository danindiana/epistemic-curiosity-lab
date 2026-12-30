# Recommendations, Round 4 (final scheduled sweep): Adversarial Review of Epistemic Curiosity Lab v2.2

**Sweep time:** 2026-12-29 18:00–18:15 CST (scheduled sweep #4, the last one) · **Baseline (round 3):** `1318ef3` · **Reviewed:**
- commit `2e2c832` ("Refactor v2.2": `cpu_threads`, goal-free eval, doorway-free TV zones, `shuffled_gehc_geo`, `separate_int_critic`, EMA learned hash, 33 tests);
- the completed v2.2 supplement `results/runs_v2_2_supplement.jsonl` (315/315 trials, all at `2e2c832`, `git_dirty = false`, `cpu_threads = 2`);
- the re-run `results/diagnostics/*.json` (uncommitted);
- the in-progress regeneration of `results/aggregated_summary.json` (uncommitted).

**Not changed in this round:** `README.md`, `ADVERSARIAL_ANALYSIS.md`, `results/README.md`, `SESSION.md`. The round-3 doc findings are therefore still open (§1).

**Predecessors:** [`recommendations.md`](recommendations.md), [`recommendations2.md`](recommendations2.md), [`recommendations3.md`](recommendations3.md)

**Checks:** `pytest` 33/33 passed (23.8 s) · `ruff` clean · every number below recomputed from raw JSONL or by running code (Appendix A).

---

## 0. What changed since round 3

| Change | Where | Verified |
|---|---|---|
| `PPOConfig.cpu_threads = 2`, set in `run_experiment`, recorded in summary | `ppo.py` | ✅ A direct call from a 16-thread caller now reproduces the archived trial exactly (3,714 goals, AUROC 0.70380) |
| Goal-free eval pass (`goal_enabled=False`) for coverage, entropy and eval `P(int)`; pre-goal coverage from the stochastic pass | `envs.py`, `ppo.py` | ✅ Implemented. ⚠️ The parking confound remains for goal-trained agents (§3.1) |
| Doorway-free TV candidates `(4,4),(5,5),(5,1),(4,3),(3,4)` | `envs.py` | ✅ Over 400 layout seeds, no zone contains a door, row 1 or the start |
| `shuffled_gehc_geo` (permutes the geodesic reward across the flattened rollout) | `mechanisms.py` | ✅ Correct and distribution-matched |
| `separate_int_critic` (separate trunk for `V_int`) | `ppo.py` | ✅ Correct. When off, no extra RNG draws, so old trajectories are unchanged |
| `v_loss_ext`, `v_loss_int`, `pg_loss` logged | `ppo.py`, `runner.py`, `analysis.py` | ✅ |
| EMA (0.99) copy of the inverse-dynamics encoder for hashing | `mechanisms.py` | ✅ |
| Primary family now 16 contrasts including GEHC vs `no_curiosity`, labelled "post hoc" in code | `analysis.py` | ✅ In code. ❌ The README still says "Pre-Declared … 12 Contrasts" |
| `repro_cuda1.py` uses the exact gpu_scaling B=32 config, 25 trials per GPU | `experiments/` | ✅ cuda:1 25/25 passed |
| `diag_empowerment.py` measures dwell and goal-free coverage | `experiments/` | ✅ Goal-free coverage 0.219. ⚠️ Dwell keys: see §3.6 |
| v2.2 supplement: goal-free reward-free for all 11 methods (220), shuffled control (20), separate critic (30), oscillator at a common 192-update budget (45) | `runs_v2_2_supplement.jsonl` | ✅ 315/315 |

This round responds directly to every round-3 HIGH and MEDIUM item with an experiment, not just a wording change. The new data are informative, and in two places they **overturn conclusions in the current README** (§3.2, §3.3).

---

## 1. Status of round-3 findings (verified against code and data)

| R3 # | Finding | Status | Evidence |
|---|---|---|---|
| 1 | Results depend on CPU thread count | ✅ **Fixed** | `torch.set_num_threads(16)` then `run_experiment(...)` → 3,714 goals, `cpu_threads = 2` recorded. All 315 v2.2 trials record 2. Side effect: the caller's thread count is left at 2 (§3.7) |
| 2 | Non-terminating eval reversed the confound | ⚠️ **Partly fixed** | Goal-free eval removes reward and reset, but goal-trained agents still walk to the goal cell and stay there: archived ICM ATV s0 goal-free entropy is **0.88 nats** (resetting eval: 3.33). Across the 95 non-reward-free v2.2 trials, corr(success, goal-free entropy) = **−0.37**, corr(success, goal-free coverage) = +0.49 (§3.1) |
| 3 | Mixed-metric coverage comparisons | ✅ **Fixed in data** / ❌ **not in docs** | All 11 methods now share one eval. The learned-hash advantage holds (persistive 0.204 vs SimHash 0.120; ATV 0.248 vs 0.147). The README still shows the old mixed table and "11.8% → 24.4%" |
| 4 | GEHC ≈ `no_curiosity` on TV capture | ✅ **Fixed in analysis** / ❌ **not in docs** | Contrast added to the primary family. README Headline 2 unchanged |
| 5 | Constant bonus confounded; value interference | ✅ **Tested**. Result is decisive (§3.2, §3.3) | Shuffled control and separate critic both run |
| 6 | Doorways inside the TV zone | ✅ **Fixed** | 400-seed scan: 0 doors, 0 row-1 cells, 0 start cells in any zone. Note: v2.1 procedural results (old candidates) were not re-run |
| 7 | Oscillator mixes budgets | ✅ **Mostly fixed** | P ∈ {128, 512, 1024} all at 192 updates; 32 and 256 still at 55; n = 5 |
| 8.1 | "Pre-declared" family | ⚠️ Code fixed, README not | `analysis.py` comment says post hoc; README §"Pre-Declared Primary Fisher Family (12 Contrasts)" |
| 8.2 | "53.9% center dwell" claim not measured | ⚠️ Partly fixed | Script now records dwell; the `ADVERSARIAL_ANALYSIS.md` figure hasn't been refreshed from it |
| 8.3 | cuda:1 repro used a different config | ✅ **Fixed** | Exact B=32 config, 25/25 pass on cuda:1. The original failure is not reproduced |
| 8.4 | Learned-hash staleness | ✅ **Fixed** | EMA encoder |
| 8.5 | `tv_signed_int_share` unreported | ⏳ Not addressed (minor) | |

**Round-3 tally:** 7 fixed, 4 partly fixed (mostly docs not yet updated), 1 not addressed (minor).

---

## 2. Executive summary of round-4 findings

| # | Severity | Finding | Consequence |
|---|---|---|---|
| 1 | **HIGH** | **The separate intrinsic critic rescues GEHC on persistive noise: 2/10 → 7/10** (Fisher p = 0.070). Ensemble (9 → 10) and ICM (8 → 8) don't change. GEHC's TV capture also halves (7.2% → 3.8%), while ICM's rises (2.2% → 9.8%). | The README's "exploration-drive cost: GEHC 2/10 vs Ensemble 9/10" and "ICM significantly beats GEHC on persistive" describe **an artifact of the shared value trunk**, not the curiosity signal. Under a separate critic, the persistive ranking on `P(int\|TV)` reverses. |
| 2 | **HIGH** | **The shuffled geodesic reward performs the same as the real one**: ATV 4/10 vs 3/10, persistive 4/10 vs 7/10 (p = 0.37). The constant bonus (0/10, 1/10) was the outlier, not the geodesic term. | No evidence that the Fisher-Rao geodesic term's *state dependence* contributes anything. The round-3 README sentence "ruling out a pure constant living bonus" is accurate but beside the point. The correct statement is "a distribution-matched random reward does as well". |
| 3 | **HIGH** | **"Reward-free" oracle agents are not reward-free.** With `ext_coef = 0`, `oracle_count` and `noveld_oracle` still reach the goal thousands of times in training (mean 7,021–8,049 full goals on persistive) and solve 100% of stochastic eval episodes. The goal's **reset to start** acts as an implicit reward: a teleport back to the start whose states have higher count-novelty. In the goal-free eval, these agents park (entropy 1.18–1.46), and their coverage drops from 52.9–64.7% to 32.9–41.9%. | The reward-free suite measures "learned to use the reset" for count-based methods. The oracle "upper bounds" in the reward-free table are inflated (old eval) or deflated (goal-free eval) by this effect. Reward-free training must also disable goal termination. |
| 4 | **MEDIUM** | **The goal-free eval does not remove the parking confound for goal-trained policies** (corr(success, entropy) = −0.37; archived ICM s0 entropy 0.88 nats). It is only a clean coverage metric for agents that weren't trained to reach the goal. | Use goal-free coverage only in the reward-free suite, once (3) is fixed. For extrinsic-reward runs, report pre-goal coverage together with time-to-goal, or skip coverage. |
| 5 | **MEDIUM** | **The docs are now behind the data.** None of the v2.2 results, and none of the round-3 wording fixes, have reached README or ADVERSARIAL_ANALYSIS. Several current headline sentences are contradicted by v2.2 (finding 1: exploration cost; finding 2: geodesic; 53.9%; "pre-declared"; the mixed coverage table). | The repository is internally inconsistent: `aggregated_summary.json` (being regenerated) will disagree with the README. |
| 6 | **LOW–MEDIUM** | **Oscillator lock-in is confirmed at a matched budget, but n = 5.** At 192 updates: P = 128 → γ 4/5, GEHC 3/5, SimHash 4/5; P = 512 → 1/5, 2/5, 5/5; P = 1024 → 0/5, 0/5, 4/5, with capture 94% and 93% vs 22%. GEHC vs SimHash at 1024: Fisher p = 0.048 (raw, single test). The v2.1 1024 runs (also 192 updates) reproduce bit-for-bit across commits. | The breakpoint finding is now credible as a direction. It still needs n ≥ 10 and correction for multiple comparisons before it's called "confirmed". |
| 7 | **LOW** | **Small code issues.** `run_experiment` changes the process-wide thread count. The probe AUROC for `shuffled_gehc_geo` is meaningless by construction (the probe calls the shuffled reward). `clip_grad_norm_` still couples the separate critic's gradients through the global norm. v2.1 procedural results were not re-run under the doorway-free candidates. | Hygiene and labelling. |

---

## 3. Detailed findings

### 3.1 The goal-free eval fixes the measurement, not the policy (MEDIUM)

`goal_enabled=False` removes the goal's reward and reset, but a policy trained to reach (11,11) still goes there and then wanders locally. Evidence:
- Archived `main|action_triggered_tv|icm|s0` re-run at HEAD: goal-free coverage 0.250, **entropy 0.88 nats**, pre-goal coverage 0.241 (resetting eval in v2: 0.313 coverage, 3.33 nats).
- 95 non-reward-free v2.2 trials: corr(stochastic success, goal-free coverage) = **+0.49**, corr(success, entropy) = **−0.37**.
- For agents that never learned the goal, goal-free and old coverage agree closely. Reward-free (v2 → v2.2): ICM 0.360 → 0.368, no_curiosity 0.322 → 0.318, GEHC 0.210 → 0.210, SimHash 0.144 → 0.147, RND 0.276 → 0.272. This shows the new metric is sound *where the policy isn't goal-directed*.

**Fix.** R4-1.1: in the docs, restrict coverage and entropy claims to the reward-free suite. For extrinsic-reward runs, show `eval_pre_goal_coverage` together with KM time-to-solve, and say explicitly that coverage confounds with solving.

### 3.2 Value-trunk interference explains GEHC's persistive failure (HIGH)

Persistive noise, n = 10. Shared-critic numbers are from the v2 main matrix; training there is identical to HEAD at `cpu_threads = 2` (verified bit-for-bit in §A).

| method | shared critic solve | **separate critic solve** | `P(int\|TV)` shared → separate | tail `v_loss_int` / `v_loss_ext` (separate) |
|---|---|---|---|---|
| ensemble_disagreement | 9/10 | 10/10 | 11.9% → 9.8% | 0.0014 / 0.0018 |
| icm | 8/10 | 8/10 | **2.2% → 9.8%** | 0.0008 / 0.0021 |
| **gehc** | **2/10** | **7/10** (p = 0.070) | **7.2% → 3.8%** | 0.0009 / 0.0017 |

Effects on current README claims:
- "Exploration-drive cost: persistive GEHC 2/10 vs Ensemble 9/10 (BH 0.022)". With a separate critic it is 7/10 vs 10/10 (p ≈ 0.21). The cost is mostly caused by the architecture.
- "ICM significantly beats GEHC on persistive (2.2% vs 7.2%, BH 0.0096)". With a separate critic it is 9.8% vs 3.8%, the other way round. This conclusion depends on the critic architecture.
- Separately, the shared-trunk design penalizes exactly the methods whose intrinsic returns are hardest to fit: GEHC's signed, near-zero-mean progress reward.

**Fixes.**
- **R4-2.1** Make `separate_int_critic=True` the default, or add it as a full factor. Re-run the 10 × 4 main matrix with it (400 trials, about 50 min on 4 workers). Rankings that change between the two architectures should be reported as architecture-dependent.
- **R4-2.2** Even with the separate trunk, `clip_grad_norm_(agent.parameters())` couples the gradient magnitudes. Clip each group separately, or use a separate optimizer for the intrinsic critic.
- **R4-2.3** Report `tail_v_loss_int` for the shared-critic GEHC runs as well. One persistive shared-critic GEHC seed at HEAD would show whether the shared critic's `v_loss_int` is much larger.

### 3.3 The geodesic term isn't distinguishable from a shuffled control (HIGH)

| regime | `shuffled_gehc_geo` | geo-only (`gehc_no_gamma_true_removal`) | constant bonus | no_curiosity |
|---|---|---|---|---|
| action_triggered_tv | 4/10 | 3/10 | 0/10 | 2/10 |
| persistive_noise | 4/10 | 7/10 | 1/10 | 6/10 |

Fisher exact, shuffled vs geo-only: p = 1.00 (ATV), p = 0.37 (persistive). The permutation keeps the reward's distribution and value-loss pressure (tail `v_loss_int` ≈ 0.001) but removes every link to states. Performance doesn't change significantly. What hurt in round 3 was the constant bonus's *magnitude*, which is consistent with the value-interference result in §3.2.

**Fixes.**
- **R4-3.1** Replace the README sentence about the constant bonus with: "a distribution-matched shuffled geodesic reward performs indistinguishably from the real geodesic term (4/10 vs 3/10; 4/10 vs 7/10, n.s.); we find no evidence that the geodesic term's state dependence aids exploration in this environment."
- **R4-3.2** If the geodesic term is kept in GEHC, justify it on another ground (e.g. TV capture). Or remove it as unsupported.
- Note: the shuffled module's probe AUROC is ~0.5 by construction, because the probe calls the shuffled `compute_intrinsic_reward`. Exclude it from AUROC tables.

### 3.4 Reward-free runs still contain a reward: the goal reset (HIGH)

| reward-free, `ext_coef = 0` | mean training full-goals | stochastic eval success | goal-free entropy | coverage: old eval → goal-free |
|---|---|---|---|---|
| oracle_count, persistive | **7,021** | **1.00** | 1.18 | 0.434 → 0.289 |
| noveld_oracle, persistive | **8,049** | **1.00** | 1.46 | 0.529 → 0.329 |
| oracle_count, ATV | 7,491 | 1.00 | 1.28 | 0.389 → 0.305 |
| noveld_oracle, ATV | 3,236 | 0.76 | 2.50 | 0.647 → 0.419 |
| icm / no_curiosity / gehc | 8–13 | 0.00–0.01 | 1.6–3.2 | unchanged |

With intrinsic GAE being non-episodic, reaching the goal with the key resets the agent to the start and to `has_key = False`. For a count-based reward over `(cell, has_key)`, that reset is a reliable route to fresh-looking states, so oracle agents learn to solve the maze *for the reset*. This is a known pitfall: non-episodic intrinsic returns make episode termination behave like a reward.

**Fixes.**
- **R4-4.1** Train the reward-free suite with `goal_enabled=False` (or at least `terminate_on_goal=False`). Then reward-free means reward-free, and the goal-free eval is the matching measurement.
- **R4-4.2** Until then, label the oracle rows in the reward-free table "uses goal reset". Don't call them exploration upper bounds.

### 3.5 The docs are now behind the data (MEDIUM)

README.md and ADVERSARIAL_ANALYSIS.md were not touched in `2e2c832`. The following sentences now conflict with committed data:

| Location | Current text | Data |
|---|---|---|
| README Headline 2, "Exploration-drive cost" | GEHC 2/10 vs Ensemble 9/10 on persistive | Separate critic: 7/10 vs 10/10 (§3.2) |
| README Headline 2 | "ICM significantly beats GEHC on persistive" | Reverses with a separate critic (§3.2) |
| README Headline 2 | Constant-bonus control "ruling out…" | Shuffled control ≈ geodesic (§3.3) |
| README Headline 2 | GEHC "lowest on 2 of 3" without the `no_curiosity` comparison | Primary family now contains GEHC vs `no_curiosity` (BH 0.057 / 1.0 / 0.090 in round 3) |
| README Table 2 and ADVERSARIAL_ANALYSIS.md:24 | Mixed v2/v2.1 coverage; learned hash "24.4%" | v2.2 common eval: learned hash 0.204 / 0.248 vs SimHash 0.120 / 0.147; oracle rows must be relabelled (§3.4) |
| README §"Pre-Declared Primary Fisher Family (12 Contrasts)" | "Pre-declared", 12 | Code: post hoc, 16 |
| README audit table | R3 items not listed; "Determinism ✅" unqualified | Now really pinned (thread count fixed) |
| ADVERSARIAL_ANALYSIS.md "53.9% center dwell" | | Replace with the measured values from `empowerment_diag.json` |
| README oscillator bullet | 512 at 96 updates (`0/5` GEHC) | 192-update result: GEHC 2/5 at 512, 0/5 at 1024 |

**R4-5.1** Regenerate the figures and tables from `aggregated_summary.json` (now including `v2_2_supplement`), and rewrite Headline 2 around §3.2 and §3.3.

### 3.6 The oscillator breakpoint at a common budget (LOW–MEDIUM)

| P (192 updates, n = 5) | γ-progress solve / capture | GEHC | NovelD-SimHash |
|---|---|---|---|
| 128 | 4/5 · 3.2% | 3/5 · 0.4% | 4/5 · 17.7% |
| 512 | 1/5 · 84.6% | 2/5 · 51.9% | 5/5 · 18.8% |
| 1024 | 0/5 · 93.8% | 0/5 · 92.5% | 4/5 · 22.4% |

- At a matched budget, both EMA-progress methods go from no capture at P = 128 to near-total capture at P = 1024, while SimHash stays flat. That supports the lock-in mechanism much better than the round-3 mixed-budget curve did.
- The v2.1 P = 1024 cell (also 192 updates) **reproduces exactly** at `2e2c832` (0/5 at 93.8%, 0/5 at 92.5%, 4/5 at 22.4%): a good cross-commit determinism check.
- **R4-6.1** Increase to n = 10, add P = 32, 256 and 2048 at the same budget, and test capture with Mann-Whitney + Holm. The capture difference (93% vs 22%) is likely to survive even at n = 10.
- `diag_empowerment.py` now has dwell measurements, but the README still quotes the 53.9% figure; replace it with the measured values.

### 3.7 Small code items (LOW)

1. `run_experiment` calls `torch.set_num_threads(cfg.cpu_threads)` and never restores the caller's value. Notebooks or tests that call it then run slowly. Save and restore it (`try/finally`), or document the side effect.
2. `shuffled_gehc_geo` probe AUROC (§3.3). Also, GEHC's dual ascent on β sees the unshuffled diagnostic KL. That's fine, but worth a note.
3. Global `clip_grad_norm_` couples the two critics (R4-2.2).
4. The v2.1 procedural cells (50 trials) used the old TV candidates. Re-run them under the doorway-free candidates, or note that they predate R3-6.1.
5. The new test `test_cpu_thread_pinning_and_separate_int_critic` checks that pinning is set. It doesn't check that two thread settings of the *caller* now give equal results. That is what was fixed, and it is cheap to test with 2 updates.

---

## 4. Prioritized action plan

1. **Docs (now):** apply §3.5 in full. Headline 2 especially should be rewritten around the critic and shuffled-control results.
2. **Reward-free suite:** retrain with `goal_enabled=False` (R4-4.1). That's 220 trials, about 30 min.
3. **Main matrix with `separate_int_critic=True`** (R4-2.1): 400 trials, about 50 min. This decides which method rankings are real.
4. **Oscillator:** n = 10, P ∈ {32, 128, 256, 512, 1024, 2048} at 192+ updates.
5. **Then the confirmatory block** that has been open since round 1: equal tuning budget on seeds 0–9, final numbers on fresh seeds 100–129, with the primary contrasts written down *before* the run.

---

## Appendix A: evidence

- **Change detection:** `git log 1318ef3..HEAD` → `2e2c832` (17:16). Working tree: `M results/aggregated_summary.json`, `M results/diagnostics/{cuda1_repro,empowerment_diag}.json`, `?? results/manifest_v2_2_supplement.json`, `?? results/runs_v2_2_supplement.jsonl.gz`. `runs.jsonl*` and `runs_v2_1_supplement.jsonl*` checksums unchanged.
- **Supplement:** 315/315 `ok`; `(git_sha, dirty, threads) = (2e2c832, False, 2)` for all 315. Runner PID 2381491 finished around 18:10.
- **Thread fix:** `torch.set_num_threads(16)`, then `run_experiment(PPOConfig(method="icm", regime="action_triggered_tv", seed=0, num_updates=55), "cuda:0")` gives 3,714 goals and AUROC 0.7038014729817709 (same as the archive), with `summary.cpu_threads = 2`. `torch.get_num_threads()` afterwards returns 2. The same run gives goal-free coverage 0.2497, entropy 0.879, pre-goal coverage 0.241, greedy 1.0.
- **TV candidates:** 400 layout seeds → (4,4)×81, (3,4)×65, (5,5)×81, (4,3)×77, (5,1)×96. No zone intersects {(3,6), (6,3), (6,9), (9,6)}, row 1 or (1,1). OOD layout (`seed + 99999`) equals the in-distribution layout for 0 of 100 seeds.
- **Goal-free reward-free coverage IQM (n = 10):**
  - ATV: noveld_oracle 0.419, icm 0.368, ensemble 0.353, bvae 0.352, no_curiosity 0.318, oracle_count 0.305, rnd 0.272, learned_hash 0.248, gehc 0.210, γ 0.210, simhash 0.147.
  - Persistive: icm 0.369, bvae 0.365, noveld_oracle 0.329, no_curiosity 0.317, ensemble 0.289, oracle_count 0.289, γ 0.221, gehc 0.216, learned_hash 0.204, simhash 0.120, rnd 0.106.
  - Stochastic success: oracle methods 0.76–1.00, all others ≤ 0.07.
- **v2 reward-free (resetting eval) for comparison:** noveld_oracle 0.647 / 0.529, oracle_count 0.389 / 0.434, icm 0.360 / 0.376, no_curiosity 0.322 / 0.322, gehc 0.210 / 0.215, simhash 0.144 / 0.118, rnd 0.276 / 0.105. Training full-goals for the oracle methods: 3,236–8,049.
- **Controls:** shuffled ATV 4/10, persistive 4/10 (tail `v_loss_int` 0.0010 / 0.0013). Separate critic, persistive: ensemble 10/10, icm 8/10, gehc 7/10. Fisher vs shared: 1.0, 1.0, 0.070.
- **Correlations:** non-reward-free v2.2 (n = 95): r(success, goal-free coverage) = 0.491, r(success, entropy) = −0.372. Reward-free v2.2 (n = 220): r = 0.283 / −0.545 (driven by the oracle rows).
- **Oscillator:** see the §3.6 table. 1024 cells identical to the v2.1 records.
- **Diagnostics:** `cuda1_repro.json`: cpu 5/5, cuda:0 25/25, cuda:1 25/25 on `exact_gpu_scaling_B32_gehc`. `empowerment_diag.json`: 0/5 solved, ba_raw 1.487, entropy 1.505, goal-free coverage 0.219.
- **Tests and lint:** 33 passed in 23.83 s; ruff "All checks passed!".

---

## Cumulative scorecard, rounds 1–4

| Round (commit reviewed) | Main problems found | How they were addressed |
|---|---|---|
| **R1** (`89559d2`) | Mixed devices and code versions; Fisher-Rao off by ~0.71×; vacuous SymPy checks; NovelD oracle labelled fair; coverage confounded with success; GEHC claims not supported by the tests | **Nearly all fixed** in v2: single GPU, exact Fisher-Rao, fair baselines, Wilson/IQM/Holm, a real JSONL runner. Still open: equal tuning budget, normalizer drift, contrastive invariance critic, expiring-positive probe |
| **R2** (`4c1c4b1`/`14d7d0c`) | Procedural layout re-drawn per env; probe negatives not triggering the TV; no-op non-terminating eval; dirty provenance; "lowest in every regime" false; ablations n.s.; slow oscillators dropped | **10/14 fixed, 4 partly** in v2.1. Documentation became honest (audit table, withdrawn numbers, "exploratory" labels) |
| **R3** (`db2e8f1`/`1318ef3`) | Thread-count dependence; non-terminating eval reversed the confound; mixed-metric coverage; GEHC ≈ no_curiosity; constant-bonus control confounded; TV zones on doorways; oscillator budget mix | **7 fixed, 4 partly** in v2.2 within about 15 minutes, each with a targeted experiment |
| **R4** (`2e2c832`) | Separate critic rescues GEHC (2 → 7/10); shuffled geodesic ≈ real; reward-free oracles exploit the goal reset; goal-free eval still confounded for goal-trained agents; docs lag the data | Open |

**Overall trajectory.** The engineering went from not reproducible (R1) to strong:
- deterministic at fixed device and thread count, verified bit-for-bit across three commits;
- clean single-SHA provenance;
- a resumable runner;
- 33 tests.

The statistics and reporting went from overclaiming to mostly honest. The **scientific conclusions about GEHC shrank in every round**:
- **R1:** "TV-immune curiosity".
- **R2:** "lowest TV capture in 2 of 3 regimes".
- **R3:** "not distinguishable from extrinsic-only PPO on capture".
- **R4:** its main exploration cost is a shared-critic artifact, and its geodesic component performs like shuffled noise.

What still holds up: raw-observation SimHash NovelD collapses under action-coupled and persistive noise, while learned and oracle hashing don't; EMA-progress methods lock onto slow oscillators (now at a matched budget); and shared intrinsic and extrinsic value trunks can change method rankings. That last point is a useful methodological result in its own right. The step that would make these confirmatory is still the same: a fresh seed block with the contrasts fixed before the run.
