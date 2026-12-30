# Recommendations, Round 5: Adversarial Review of the v2.2 Publication (`7d0731c`)

**Sweep time:** 2026-12-29 18:12–18:45 CST (on-demand sweep after the scheduled series ended) · **Baseline:** round-4 state (`2e2c832` + uncommitted results) · **Reviewed:**
- commit `7d0731c` ("Publish v2.2 supplement … and round-3 doc fixes"): README, ADVERSARIAL_ANALYSIS, results/README, SESSION, EXECUTION_LOG, plotting.py, 4 diagrams, aggregated_summary.json, the v2.2 archive, and `recommendations4.md`;
- three new control experiments run for this review: 40 trials, scratch-only, nothing written to the repo.

**Predecessors:** [`recommendations.md`](recommendations.md) … [`recommendations4.md`](recommendations4.md)

**Checks:** `pytest` 33/33 passed · `ruff` clean · `runs_v2_2_supplement.jsonl.gz` SHA-256 `e954be26…` matches the hash quoted in ADVERSARIAL_ANALYSIS.md · working tree clean at `7d0731c`.

> **Timing note.** The docs in `7d0731c` were written at 18:11:55, 39 seconds after `recommendations4.md` was saved. They respond to round 3, not round 4. Most of the round-4 findings are therefore "not yet addressed" rather than "rejected".

---

## 0. What changed since round 4

| Change | Verified |
|---|---|
| README and ADVERSARIAL_ANALYSIS rewritten for v2.2: Table 2 now uses one goal-free metric for all 11 methods; primary family relabelled "designated, post hoc, 16 contrasts"; GEHC ≈ `no_curiosity` disclosed; shuffled-control and separate-critic results added; 192-update oscillator table; doorway note on the v2.1 procedural runs; "53.9%" removed | ✅ Numbers match `aggregated_summary.json` and the raw JSONL (§4), with one small p-value mismatch |
| `plotting.py` reads v2.2 cells (`supp22_cells`) for the ablation, control and oscillator panels | ✅ No hard-coded values; figures are driven by the data |
| Audit table extended to round 3 | ✅ Mostly accurate. ⚠️ Marks reward-free as "Resolved" (§3.3) |

---

## 1. Status of round-4 findings

| R4 # | Finding | Status | Evidence |
|---|---|---|---|
| 1 | Separate critic rescues GEHC; shared-critic claims are artifacts | ⚠️ **Adopted, but the mechanism is wrong**. See §3.1: the rescue comes from **re-drawn initial weights**, not from separating the critic | Sham control: 8/10 |
| 2 | Shuffled geodesic ≈ real | ✅ **Adopted** in ADVERSARIAL_ANALYSIS §2A ("not significantly better than state-independent permuted rewards") | |
| 3 | Reward-free oracles use the goal reset | ❌ **Not addressed** | Table 2 still lists `oracle_count` as "Upper*" with 30.5% coverage, below random walk's 31.8%, and doesn't say it solves 10/10 greedy with `ext_coef = 0` |
| 4 | Goal-free eval is still confounded for goal-reaching agents | ❌ **Not addressed** | README calls Table 2 "a single unconfounded … metric", yet the oracle rows have entropy 1.15–1.42 nats (parking) |
| 5 | Docs behind the data | ✅ **Mostly fixed** | Except: "ICM significantly beats GEHC on persistive" is still stated without the critic/initialization caveat (§3.4) |
| 6 | Oscillator n = 5 | ✅ **Disclosed** ("exploratory", n = 5) | |
| 7.1 | `run_experiment` leaves the caller's thread count at 2 | ❌ Not addressed (minor) | |
| 7.2 | Shuffled probe AUROC is meaningless by construction | ❌ Not addressed (minor; not reported prominently) | |
| 7.3 | Global grad-norm couples the two critics | ❌ Not addressed (moot after §3.1) | |
| 7.4 | v2.1 procedural runs used doorway-covering TV candidates | ✅ **Disclosed** in ADVERSARIAL_ANALYSIS §3B | |

---

## 2. Executive summary of round-5 findings

| # | Severity | Finding | Consequence |
|---|---|---|---|
| 1 | **CRITICAL** | **The "shared-trunk interference discovery" is an initialization artifact.** A **sham** separate critic (`trunk_int` constructed, so the same RNG draws, but never used: all heads read the shared trunk) solves **8/10** GEHC persistive. The real separate critic solves 7/10 and the original shared critic 2/10. Sham vs shared: Fisher **p = 0.023**; sham vs separate: p = 1.0. Tail `v_loss_int` under the shared critic (0.0013) is about the same size as `v_loss_ext` (0.0012), so there is no sign of a large interfering loss. | README Headline 2 ("directly demonstrates that shared-trunk intrinsic value-loss interference … substantially depressed GEHC") and ADVERSARIAL_ANALYSIS §2B ("first-order architectural confound") are **refuted**. What the data show is that **changing only the network's random initialization moves GEHC persistive from 2/10 to 8/10**. |
| 2 | **HIGH** | **So n = 10 results are dominated by initialization luck.** The same 10 seed indices, same code and same algorithm, with only the weight-init RNG stream shifted, give 2/10 vs 8/10. That gap is larger than almost every method contrast in the main matrix. | Every per-cell solve rate in the paper carries an unmodelled initialization variance of roughly ±30 pp. Method rankings at n = 10 (e.g. "GEHC 2/10 vs Ensemble 9/10") can't be separated from it. Reporting should treat init as a random effect: many seeds, or several init streams per seed. |
| 3 | **HIGH** | **The constant-bonus harm isn't caused by the shared trunk either.** With `separate_int_critic=True`, `constant_bonus` still solves **0/10** on persistive (shared: 1/10), and its `v_loss_int` (0.0021) is *higher* than under the shared critic. | ADVERSARIAL_ANALYSIS §2A's explanation ("regressing `V_int` toward a large constant … interferes with the shared trunk") is refuted. The more likely mechanism is in the **intrinsic reward scaling**: `RunningReturnScaler` divides by return std, which shrinks toward 0 for a constant stream. The scaled intrinsic advantage then becomes large noise that swamps the extrinsic advantage. |
| 4 | **MEDIUM** | **Reward-free oracles and "unconfounded" coverage (carried over from R4-3/4).** `oracle_count` reward-free gets **10/10 greedy solves** on ATV and persistive, and `noveld_oracle` 10/10 on persistive, all with `ext_coef = 0`. Their goal-free entropy is 1.15–1.42 nats. | Table 2's "Upper*" rows aren't exploration upper bounds, and "unconfounded" is incorrect for them. |
| 5 | **MEDIUM** | **The `ICM < GEHC` persistive capture claim is kept without the init caveat.** Under the separate critic, which per §3.1 amounts to a re-drawn init, ICM is 8.5% vs GEHC 3.3% (IQM), the reverse of 1.7% vs 7.3%. | Any claim at this effect size needs to be stable across init streams before it's stated as significant. |
| 6 | **LOW** | **Small mismatches and labels.** README and ADVERSARIAL_ANALYSIS quote Holm p = **0.0159** for ATV SimHash vs oracle; `aggregated_summary.json` gives **0.0164**. The README still calls `oracle_count` "Upper*". "Due to signed-LP conservatism" is a causal claim. In a new check it is at least *consistent* with the data: reward-free GEHC with a separate critic still covers only 18.7% (IQM), entropy 1.77. | Wording. |

---

## 3. Detailed findings

### 3.1 The separate-critic "rescue" is a re-initialization effect (CRITICAL)

**Why suspect it.** In `DualHeadActorCritic.__init__`, `trunk_int` is created **before** `actor`, `critic_ext` and `critic_int`, and the orthogonal-init loop runs over all `nn.Linear` modules. Setting `separate_int_critic=True` therefore changes the random draws used to initialize the **actor and the shared trunk**. That alone is a new initialization for every seed, regardless of what `trunk_int` computes.

**Sham control (run for this review).** Same `PPOConfig(method="gehc", regime="persistive_noise", separate_int_critic=True, seeds 0–9)`, but `forward` is patched so every head reads the shared trunk `h`. `trunk_int` is constructed (identical RNG consumption) but receives no gradient. Adam and `clip_grad_norm_` skip parameters whose `grad` is `None`, so optimization is identical to the shared critic.

| GEHC, persistive_noise, seeds 0–9 | solved | seeds solved | mean `P(int\|TV)` (tail) |
|---|---|---|---|
| shared critic (v2 archive; re-run at HEAD gives the same 2/10) | **2/10** | 3, 6 | 7.2% |
| **sham**: shared critic, init RNG shifted by an unused trunk | **8/10** | 0,1,2,3,4,6,8,9 | 3.0% |
| real separate critic (v2.2) | **7/10** | 0,1,2,3,4,7,8 | 3.8% |

Fisher exact: shared vs sham **p = 0.023**; sham vs separate **p = 1.00**. Tail losses: shared `v_loss_int` 0.00133 vs `v_loss_ext` 0.00119; separate 0.00089 vs 0.00172. These are similar magnitudes, so there is no large intrinsic loss competing for the trunk.

**Conclusion.** Decoupling the critic contributes nothing measurable beyond re-drawing the initial weights. The persistive GEHC 2/10 is an unlucky set of initializations, not an architectural confound.

**Fixes.**
- **R5-1.1** Withdraw the "shared-trunk value-loss interference discovery" (README Headline 2; ADVERSARIAL_ANALYSIS §2B; the audit table row for R3-5.2). Replace it with the sham-control result.
- **R5-1.2** Make the initialization RNG independent of architecture flags: seed a dedicated `torch.Generator` for each submodule (e.g. `seed*1000 + k`), or build `trunk_int` *after* the shared modules and with its own generator. Then add a test that `separate_int_critic=False` and `True` give an identical actor and shared trunk at init.
- **R5-1.3** If decoupling is still of interest, rerun with init made independent of the flag (R5-1.2) and n ≥ 30.

### 3.2 Initialization variance dominates n = 10 cells (HIGH)

The main matrix uses one init per seed, with the seed index also driving env noise, so init variance and env-noise variance are confounded. §3.1 shows that shifting *only* the init stream moves a cell by 60 pp. Consequences:
- Wilson CIs at n = 10 (e.g. 2/10 → [5.7%, 51.0%]) are computed as if trials were exchangeable. The 2/10 → 8/10 shift is unusual under that model (p = 0.023), which suggests structured init sensitivity, or just a heavy-tailed outcome.
- Contrasts like "GEHC 2/10 vs Ensemble 9/10" (BH 0.029) are the same size as the init-only shift. They can't be read as method effects.

**Fixes.**
- **R5-2.1** For every reported cell, run at least 30 seeds. Or use 10 seeds × 3 independent init streams (`init_seed` separate from `env_seed`) and report the spread across init streams.
- **R5-2.2** Add `init_seed` to `PPOConfig`, separate from `seed`. Log it, and use it in the R5-1.2 fix.
- **R5-2.3** Re-check every "significant" sparse-reward solve-rate claim against a second init stream before publication. This is about 400 trials (one 10 × 4 matrix), roughly 50 minutes on 4 workers.

### 3.3 Constant-bonus harm: the scaler, not the trunk (HIGH)

| `constant_bonus`, persistive | solved | tail `v_loss_int` | tail `v_loss_ext` | mean `P(int\|TV)` |
|---|---|---|---|---|
| shared critic (v2.1) | 1/10 | (not logged in v2.1) | — | 1.9% |
| **separate critic** (run for this review) | **0/10** | 0.00207 | 0.00047 | 1.8% |

The trunk hypothesis predicts that decoupling should rescue the constant bonus. It doesn't (p = 1.0). A mechanism that fits the observations:
- `RunningReturnScaler` divides the intrinsic reward by the running std of the discounted intrinsic return, without centering.
- For a constant reward stream, that std collapses toward 0 once the running estimate converges. The scaled reward `1/σ` then grows large, and `V_int` targets (and `v_loss_int`, 4× `v_loss_ext` here) stay noisy.
- With `int_coef` weighting, the combined advantage is dominated by intrinsic noise, and the extrinsic signal is lost.

This also explains why the shuffled geodesic control (same distribution as GEHC's geodesic reward, non-zero variance) does not hurt.

**Fixes.**
- **R5-3.1** Log the scaler's σ and the scaled intrinsic reward magnitude per update, to confirm or refute this mechanism.
- **R5-3.2** Put a floor on the scaler's σ (e.g. `max(σ, 1e-2·|mean|)`), or normalize advantages per stream before combining them. Re-run `constant_bonus`.
- **R5-3.3** Rewrite ADVERSARIAL_ANALYSIS §2A's explanation until R5-3.1 is done: "harm mechanism unidentified; not the shared trunk (separate-critic control 0/10)".

### 3.4 Remaining claim problems (MEDIUM)

1. **Reward-free oracle rows.** Unchanged from R4-3:
   - Reward-free `oracle_count`: greedy 10/10 on both regimes, training full-goals 7,021–7,491.
   - Reward-free `noveld_oracle`: 4/10 (ATV) and 10/10 (persistive).
   - Entropy under goal-free eval is 1.15–2.37.

   Relabel "Upper*" as "privileged; exploits goal reset". Move the rows out of the coverage ranking, or retrain them with `goal_enabled=False` (R4-4.1).
2. **"A single unconfounded 200-step goal-free metric".** The metric is common to all 11 methods, but it is unconfounded only for agents that don't head for the goal. Change the wording to "common".
3. **ICM vs GEHC on persistive capture (BH 0.0096).** Keep it, but add: "not stable across initialization streams (separate-critic / re-init run: ICM 8.5% vs GEHC 3.3% IQM)".
4. **Holm p 0.0159 vs 0.0164.** Regenerate the quoted p-values from `aggregated_summary.json`. The 16-contrast family gives `p_holm = 0.016400`.
5. **Signed-LP conservatism.** The new reward-free control (GEHC, separate critic, persistive, n = 10) gives goal-free coverage IQM **18.7%** and entropy 1.77, still below `no_curiosity` (31.7%). So low reward-free coverage for GEHC is robust to the critic and init change. The claim holds descriptively; the stated cause is still an untested hypothesis.

---

## 4. Claims in `7d0731c` checked against the data

| Claim | Verdict |
|---|---|
| 1,405 trials; v2.2 315/315 clean at `cpu_threads = 2`; archive SHA `e954be26…` | ✅ |
| Learned hash vs raw SimHash, common metric: +10.1 pp ATV (14.7 → 24.8), +8.4 pp persistive (12.0 → 20.4) | ✅ IQMs match |
| Table 2 coverage, entropy and `P(int)` values | ✅ Match the cells. Note the `P(int)` column is training-time, so it's identical to v2 (training is unchanged) |
| "Unconfounded" metric; `oracle_count` "Upper*" | ❌ §3.4 (1, 2) |
| GEHC ≈ `no_curiosity` on capture (BH 0.057 / 1.0 / 0.090) | ✅ |
| Primary family: Holm 0.0159 (ATV SimHash–oracle) | ⚠️ 0.0164 in the summary |
| Persistive GEHC 2/10 vs Ensemble 9/10, Holm 0.0767 / BH 0.0292 | ✅ Numbers. ⚠️ Not robust to init (§3.2) |
| Separate critic: GEHC 2 → 7/10, `P(int)` 3.3%, "directly demonstrates interference" | ✅ Numbers / ❌ **interpretation refuted** (§3.1) |
| Shuffled 4/10, 4/10; ≈ geo-only (p ≥ 0.37) | ✅ |
| Constant bonus hurts "because of shared-trunk `V_int` regression" | ❌ Refuted (§3.3) |
| Oscillator at 192 updates: 128 → 4/5, 3/5; 512 → 91.1%, 47.5%; 1024 → 0/5, 0/5 at 95.3%, 97.7%; SimHash 4/5 at 16.1%; Fisher 0.0476 | ✅ IQMs match the cells |
| Procedural note: 2 of 6 v2.1 candidates covered a doorway | ✅ |
| Empowerment: 0/5 vs 2/10, p = 0.52; ba_raw 1.487; goal-free coverage 21.9% | ✅ |
| cuda:1 25/25 on the exact B=32 config | ✅ |

---

## 5. Prioritized action plan

1. **Docs (now):**
   - Withdraw the interference "discovery" (R5-1.1).
   - Rewrite the constant-bonus explanation (R5-3.3).
   - Relabel the oracle rows and drop "unconfounded" (§3.4).
   - Add the init caveat to ICM-vs-GEHC.
   - Fix Holm 0.0164.
2. **Code (small):**
   - Make network initialization independent of architecture flags, with a dedicated `init_seed` (R5-1.2, R5-2.2), plus a test.
   - Log the scaler's σ (R5-3.1).
   - Save and restore the caller's thread count (R4-7.1).
3. **Compute:**
   - Re-run the 10 × 4 main matrix with a second `init_seed` stream (R5-2.3, about 400 trials).
   - Run reward-free with `goal_enabled=False` during training (R4-4.1, 220 trials).
4. **Confirmatory:**
   - With init and env seeds separated, run the designated contrasts on fresh seeds 100–129 × 2 init streams. Until then, every n = 10 solve-rate contrast should be labelled exploratory.

---

## Appendix A: evidence

Every experiment below ran at `7d0731c`, which has the same source as `2e2c832`, on `cuda:0` with `cpu_threads = 2`, from scratchpad scripts. Nothing was written to the repo.

- **Change detection:** `git log 2e2c832..HEAD` → `7d0731c` (18:12:20). Working tree clean. New tracked files: the v2.2 archive, `manifest_v2_2_supplement.json`, `recommendations4.md`.
- **Sham control** (`r5_sham.py`: monkeypatched `DualHeadActorCritic.forward` to ignore `trunk_int`, `separate_int_critic=True`): solved seeds {0,1,2,3,4,6,8,9}, training goals 7788, 6149, 5693, 8134, 3534, 64, 827, 0, 7580, 10402.
- **Shared GEHC persistive re-run at HEAD:** solved {3, 6} (2/10), goals 8, 18, 4, 4494, 4, 1, 852, 1, 1, 91, identical to the v2 archive (`main|persistive_noise|gehc|s*`). Mean tail `v_loss_int` 0.001326, `v_loss_ext` 0.001185.
- **v2.2 separate-critic GEHC:** solved {0,1,2,3,4,7,8}, `v_loss_int` 0.000891, `v_loss_ext` 0.001723.
- **Constant bonus, separate critic, persistive:** 0/10 (training goals 0–8). `v_loss_int` 0.00207, `v_loss_ext` 0.00047, mean `P(int|TV)` 1.77%.
- **GEHC reward-free, separate critic, persistive (goal-free eval):** coverage IQM 0.187, mean entropy 1.77, mean `P(int|TV)` 4.0%.
- **Fisher exact:** 2/10 vs 8/10 → p = 0.0230; 8/10 vs 7/10 → 1.000; 1/10 vs 0/10 → 1.000.
- **Summary cells used in §4:** `v22_osc_192` IQMs (128: 0.0007 / 0.0018 / 0.084; 512: 0.911 / 0.4746 / 0.1322; 1024: 0.9532 / 0.977 / 0.1613). `v22_sepcritic` IQM `P(int)`: ensemble 0.0714, icm 0.0854, gehc 0.0326. Reward-free oracle greedy: `oracle_count` 10/10 on both regimes, `noveld_oracle` 4/10 on ATV and 10/10 on persistive. Primary ATV SimHash–oracle `p_holm` = 0.016400.
- **Tests and lint:** 33 passed (36.4 s under GPU load); ruff clean.
- **Baseline for any further sweep:** saved to `/tmp/claude-1000/s/088909026645/scratchpad/baseline_r5` (HEAD `7d0731c`, clean tree, results checksums).

---

## Cumulative scorecard, rounds 1–5

| Round | Headline problem | Outcome |
|---|---|---|
| R1 | Mixed devices and versions, wrong Fisher-Rao, vacuous proofs | Fixed |
| R2 | Procedural layout and probe bugs, no-op eval, dirty provenance | Fixed |
| R3 | Thread dependence, eval confound, mixed metrics, GEHC ≈ PPO | Fixed or disclosed |
| R4 | Critic and shuffled controls; reward-free oracles use the goal reset | Controls adopted; reward-free issue open |
| R5 | **The critic "discovery" is an initialization artifact; n = 10 cells swing by 60 pp from init alone** | Open |

Engineering and transparency have kept improving, and every requested control was run within the hour. The round-5 sham experiment points to what has limited the science all along: **with one initialization per seed and n = 10, outcome variance from initialization is as large as the effects being reported.** Separating `init_seed` from `env_seed` and running more seeds is now the most valuable change in the project. It matters more than any further mechanism work.
