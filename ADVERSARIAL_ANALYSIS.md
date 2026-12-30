# Adversarial Analysis & Failure-Boundary Report (v2.4)

**Published Single-GPU Archives (`cuda:0`, RTX 4080 SUPER, 2,075 Total Trials, 0 Worker Errors):**
- **v2.4 In-Repo Pre-Registered Mechanistic ATV Study (`b66e336`, committed 2026-12-30 00:15 CST):** 90 trials (**90/90 `git_dirty = false`**, `cpu_threads = 2`) in [`results/runs_v2_4_mechanistic.jsonl.gz`](results/runs_v2_4_mechanistic.jsonl.gz) (SHA-256 `c32acd4e7d71619f72610d3e8a841a387222659f4d7c00fff341dc5350f59ae2`).
- **v2.3 In-Repo Pre-Registered Confirmatory & Reset-Free RF (`f65ea5b`, committed 2026-12-29 18:25 CST):** 580 trials (**580/580 `git_dirty = false`**, `cpu_threads = 2`) in [`results/runs_v2_3_confirmatory.jsonl.gz`](results/runs_v2_3_confirmatory.jsonl.gz) (SHA-256 `3ed4a746139c5fc097386c0ad7399f0e4511819de2ba2a0c4bd160ea8eb061aa`).
- **v2.2 Supplement (`2e2c832`):** 315 trials (`315/315 git_dirty = false`) in [`results/runs_v2_2_supplement.jsonl.gz`](results/runs_v2_2_supplement.jsonl.gz).
- **v2.1 Supplement (`db2e8f1`):** 160 trials (`160/160 git_dirty = false`) in [`results/runs_v2_1_supplement.jsonl.gz`](results/runs_v2_1_supplement.jsonl.gz).
- **v2 Exploratory Base (`4c1c4b1`):** 930 trials in [`results/runs.jsonl.gz`](results/runs.jsonl.gz).

This report synthesizes our in-repo pre-registered confirmatory findings and every adversarial failure boundary uncovered across seven audit rounds ([recommendations.md](recommendations.md) through [recommendations7.md](recommendations7.md)).

---

## 1. v2.3 In-Repo Pre-Registered $N = 30$ Confirmatory Block (`f65ea5b`)

Round 5's sham-control experiment (`recommendations5.md` §3.1) showed that initialization variance alone can swing $n = 10$ cells by 60 percentage points (`2/10 → 8/10`). We therefore pre-registered 10 contrasts in-repo (`CONFIRMATORY_CONTRASTS` in `campaign.py`, committed at `f65ea5b` 2026-12-29 18:25 CST before data collection finished at 19:37 CST) across **15 fresh never-seen environment seeds (`100..114`) × 2 init+sampling offsets (`1000`, `2000`) = $N = 30$ trials per cell** (two 10-contrast families — Fisher exact on `solved_greedy` and Mann-Whitney U on `tail_p_interact_given_tv` — each Holm-corrected separately; joint 20-test Holm leaves every conclusion unchanged):

- **Independence verified (replaces earlier "stability verified" wording, `R7-1.1`):** Across the 180 `(regime, method, env_seed)` pairs, observed pair concordance is **`129/180 = 0.717`** vs. **`0.728` expected analytically under independence** (20,000-draw within-cell permutation $p = 0.71$). Thus the environment seed carries no outcome information and the $N = 30$ trials behave as effectively independent.
- **RNG-stream audit (`R6-1`):** In `f65ea5b`, `torch.manual_seed(init_seed)` inside `fork_rng(devices=[])` reseeded the global CUDA RNG without restoring it, so v2.3's `i1000 / i2000` offsets acted as **init + policy-sampling seeds** (still unique and independent per trial, leaving every v2.3 test valid). Fixed in v2.4 (`b66e336`) by passing `devices=[cuda_dev]` to `fork_rng` and unit-testing bit-identical CPU and CUDA RNG states.
- **Endpoint & budget robustness (`R7-3.5`–`R7-3.6`):** Of 360 confirmatory trials, **`354/360` score exactly `0.0` or `1.0`** on 64-episode greedy evaluation (none between `0.3` and `0.7`; `97.2%` greedy/stochastic agreement), and training has plateaued by update 55 ($\le 2$ late first-solves or rising unsolved runs per cell). Across unsolved runs, roughly half reached the goal at least once without learning it (e.g., ATV `gehc` `8` never-reached vs. `9` reached-not-learned; Persistive `gehc` `2` vs. `12`; Persistive `noveld_simhash` `7` vs. `22`), indicating consolidation/credit-assignment failures alongside exploration failures.
- **Confirmed findings surviving Holm-Bonferroni:**
  1. **Raw-SimHash NovelD collapse vs. Oracle ERIR:** ATV `6/30 (20.0%)` vs. `29/30 (96.7%)` ($p_{\text{holm}} < 10^{-5}$); Persistive `1/30 (3.3%)` vs. `30/30 (100.0%)` ($p_{\text{holm}} < 10^{-5}$).
  2. **GEHC suppresses `INTERACT` inside the Action-TV zone below extrinsic-only PPO (dwell unchanged):** ATV `P(int|TV)` `4.1%` mean (`2.2%` IQM) vs. `no_curiosity` `14.1%` (MW $p_{\text{holm}} = 0.00055$; trigger rate `0.78%` vs. `2.65%`, $p_{\text{raw}} = 0.0008$) and vs. `ensemble_disagreement` `39.6%` ($p_{\text{holm}} < 10^{-5}$). **TV-zone dwell is unchanged** (`13.7%` vs. `15.9%`, MW $p = 0.21$; Persistive `15.1%` vs. `14.2%`, $p = 0.80$), so this is `INTERACT` suppression rather than spatial repulsion (`R7-3.1`).
  3. **GEHC trails `ensemble_disagreement` (both regimes) and `icm` (on Action-TV only) on solve rate:** ATV `13/30 (43.3%)` vs. `ensemble` `27/30 (90.0%, p_holm = 0.00150)` and `icm` `25/30 (83.3%, p_holm = 0.01233)`; Persistive `16/30 (53.3%)` vs. `ensemble` `29/30 (96.7%, p_holm = 0.00119)`, whereas `icm` (`21/30 = 70.0%`) is n.s. ($p_{\text{holm}} = 0.86$). GEHC does **not** beat `no_curiosity` on solve rate in either regime ($p_{\text{raw}} = 0.422, 0.601$).
  4. **Capture–solve coupling & stratified check (`R7-4.1`):** Across all 360 trials, `tail_p_interact_given_tv` correlates strongly with `solved_greedy` (point-biserial **$r = -0.55$**, $p = 5.4 \times 10^{-30}$) because solvers traverse the zone without stopping. Within-solve-status rank permutation confirms GEHC's ATV effect is robust (**$p < 5 \times 10^{-5}$**: solved `0.5%` vs. `5.0%`; unsolved `6.8%` vs. `18.0%`) and uncovers an **exploratory** persistive difference (**$p = 0.0014$**: solved `1.3%` vs. `1.8%`; unsolved `8.8%` vs. `20.0%`; post-treatment caveat — descriptive only, not a confirmed claim).

---

## 2. v2.4 In-Repo Pre-Registered Mechanistic Action-TV Study (`b66e336`, $N = 30$/Arm)

Round 7 (`R7-1` / `R7-2.1`) noted that on exploratory cross-commit $n = 10$ archives (`4c1c4b1` vs. `2e2c832`), geodesic-only GEHC (`2.3%` `P(int|TV)`) sat far below `shuffled_gehc_geo` (`13.8%`, MW $p = 0.0073$), while the empowerment gate actually peaks on Action-TV interactions (`0.896` vs. `0.870` on moves and `0.819` on non-TV `INTERACT`, because ATV writes marker `1.5` into channel 0, making the inverse model `99.4%` accurate — acting as a near-constant `0.81–0.90` multiplier rather than filtering out Action-TVs).

To test the geodesic mechanism cleanly at one commit (`b66e336`, committed 2026-12-30 00:15 CST with CUDA RNG fork isolation fixed), we ran **90 clean trials** (`N = 30`/arm, fresh env seeds `200..214` × 2 weight-only `init_seed` offsets `3000`, `4000`, 90/90 `git_dirty = false`, `cpu_threads = 2`) comparing `gehc_full`, `gehc_geodesic_only` (`gehc_progress_mode = "none"`), and `shuffled_gehc_geo` on `action_triggered_tv` with `tail_p_interact_given_tv` pre-registered as the primary endpoint:

- **Pre-registered unstratified MW-U primary endpoint is directional but NULL at $\alpha = 0.05$:**
  - `gehc_full`: solve `13/30 (43.3%)` (exact independent replication of v2.3's `13/30`!), `P(int|TV)` `3.80%` mean (`1.47%` IQM), trigger `1.64%`, dwell `16.5%`.
  - `gehc_geodesic_only`: solve `12/30 (40.0%)`, `P(int|TV)` `4.99%` mean (`1.70%` IQM), trigger `2.44%`, dwell `13.8%`.
  - `shuffled_gehc_geo`: solve `16/30 (53.3%)`, `P(int|TV)` `9.20%` mean (`6.40%` IQM), trigger `2.45%`, dwell `16.3%`.
  - Primary MW-U: `gehc_geodesic_only` vs. `shuffled_gehc_geo` $p_{\text{raw}} = 0.126, p_{\text{holm}} = 0.252$; `gehc_full` vs. `shuffled_gehc_geo` $p_{\text{raw}} = 0.068, p_{\text{holm}} = 0.204$; `gehc_full` vs. `gehc_geodesic_only` $p_{\text{raw}} = 0.610$. Secondary trigger ($p_{\text{holm}} \ge 0.172$), dwell ($p_{\text{holm}} \ge 0.276$), and solve Fisher ($p_{\text{raw}} \ge 0.438, p_{\text{holm}} = 1.0$) are all non-significant.
- **Solve-status confound & exploratory stratification (post-treatment caveat):** Because `shuffled_gehc_geo` happened to solve more seeds (`16/30` vs. `12/30` / `13/30`) and solvers interact far less, its unstratified mean was pulled down. Within solve strata, both `gehc_geodesic_only` (`1.10%` solved, `7.58%` unsolved; rank-perm $p = 0.0022$) and `gehc_full` (`0.14%` solved, `6.59%` unsolved; $p = 0.0011$) sit well below `shuffled_gehc_geo` (`2.51%` solved, `16.85%` unsolved), while `gehc_full` and `gehc_geodesic_only` are indistinguishable ($p = 0.997$).
- **Direct on-policy `R7-5.3` reward telemetry (`tv_trig_raw_int_mean` vs. `nontv_raw_int_mean`):**
  - `gehc_full`: u1–10 `+0.0769` (TV) vs. `+0.1435` (non-TV); tail **`-0.0240` (strictly negative / aversive on TV triggers!)** vs. `+0.0210` (non-TV) — directly confirming Round 7's unclamped signed-progress aversive mechanism on policy.
  - `gehc_geodesic_only`: u1–10 `+0.0218` vs. `+0.0262`; tail `+0.00622` vs. `+0.00864` (**28% lower** geodesic reward on TV triggers than non-TV transitions).
  - `shuffled_gehc_geo`: u1–10 `+0.0235` vs. `+0.0240`; tail `+0.00725` vs. `+0.00817` (batch shuffling largely erases the TV-vs-nonTV gap).
- **Bottom line:** Sparse-reward solve status confounds unstratified ATV capture comparisons when solve rates differ slightly; a clean confound-free future test is running these three arms in the **reset-free reward-free** regime (`R7-4.2`).

---

## 3. True Reset-Free Reward-Free Exploration (`f65ea5b`, `goal_enabled = False`, Exploratory $n = 10$)

Disabling `goal_enabled` during *both* training and evaluation (`f65ea5b`, 220 trials, **`train_goals = 0` across all 11 methods**) eliminates the Round-4 oracle goal-reset reward:
- Restores `oracle_count*` (`71.4%` ATV, `71.5%` Persistive; `H = 4.12 / 4.09 nats`) and `noveld_oracle*` (`63.4%` / `75.3%`; `H = 3.83 / 4.15 nats`) as genuine reset-free exploration upper bounds.
- Confirms `noveld_learned_hash` improves coverage over raw `noveld_simhash` (`25.4%` vs `15.1%` ATV; `19.3%` vs `12.0%` Persistive).
- Confirms `gamma_progress` (`23.7% / 23.9%`) and `gehc` (`18.8% / 21.3%`) remain below uniform random walk (`31.7%`), while `gehc` still posts the lowest `P(int|TV)` (`6.3%` ATV, `3.6%` Persistive vs. random walk `19.9%`).

---

## 4. Refuted & Unidentified Hypotheses (`init_and_scaler_diag.json`)

1. **Shared-Trunk Value Interference Claim WITHDRAWN (`R5-1.1`):** Round 5's sham control (`8/10`), Round 6's v2.3 CUDA-stream sham (`4/10`), and our diagnostic (`2/10` shared vs. `6/10` separate, Fisher $p = 0.170$ n.s., plus fresh $N = 30$ shared-trunk GEHC `16/30 = 53.3%`) refute the v2.2 interference claim; formally withdrawn.
2. **`constant_bonus` Harm Mechanism UNIDENTIFIED (`R5-3.1`, `R6-4`):** `constant_bonus` (`r = 1.0`) fails under both shared (`0/5`) and separate (`1/5`) critics, refuting shared-trunk interference, and direct scaler telemetry refutes `RunningReturnScaler` $\sigma \to 0$ collapse (`mean_scaler_std = 12.213`, `mean_scaled_abs_reward = 0.082`, `v_loss_int = 0.00279` vs. `v_loss_ext = 0.00061`). The underlying cause remains **unidentified** (one untested candidate from Round 6 is early uncentered advantage normalization before `V_int` converges).

---

## 5. Exploratory Adversarial Stress Tests & Diagnostics

- **Budget-matched slow-oscillator lock-in (`v2.2` `2e2c832`, 192 updates across `P ∈ {128, 512, 1024}`, $n = 5$):** `gamma_progress` `4/5 (0.1%) → 1/5 (91.1%) → 0/5 (95.3%)`, `gehc` `3/5 (0.2%) → 2/5 (47.5%) → 0/5 (97.7%)`, `noveld_simhash` `4/5 (8.4%) → 5/5 (13.2%) → 4/5 (16.1%)` (`P = 1024` raw Fisher $p = 0.0476$).
- **Procedural layouts (`v2.1` `db2e8f1`, $n = 10$; doorway-free candidates enforced in `2e2c832`):** Matched in-distribution solves match fixed-map solves (`ensemble` `6/10`, `gehc` `5/10` with `P(int|TV) = 1.8%`), while zero-shot OOD transfer is `2/10`. Buggy v2 `probe_procedural` (`4c1c4b1`) is withdrawn.
- **$\beta$-VAE sweep (`4c1c4b1`, $n = 5$):** Per-dim $\beta \in \{0.001..1.0\}$ drives `P(int|TV)` `43.6% → 97.1%` and solve `3/5 → 0/5` (specific to our $\beta$-VAE proxy).
- **$\gamma$ indifference (`4c1c4b1`, $n = 5$):** $\gamma = 0.998$ collapses solve to `0/5`.
- **Pre-update & clamping probes (`4c1c4b1`, $n = 10$, shared baseline):** `violate=True` (`7/10`, `P = 6.1%`, `dwell = 14.8%`, $p = 0.179$) and `clamp=True` (`5/10`, `P = 3.3%`, `dwell = 11.3%`, $p = 0.650$) do not induce TV lock-in vs. baseline (`3/10`, `11.1%`, `8.2%`); C1/C3 downgraded to theoretically motivated.
- **Archived diagnostics (`results/diagnostics/`):** `empowerment_diag.json` (`0/5` vs. `no_curiosity` `2/10`, $p = 0.52$ n.s.; `ba_raw = 1.487`, `ent = 1.505`, `goalfree_cov = 21.9%`, center = 5 vs doorway/corner = 3 distinct 1-step cells); `cuda1_repro.json` (`25/25` passed on both `cuda:0` and `cuda:1` on the exact `B = 32` scaling config).
