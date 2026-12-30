# Adversarial Analysis & Failure-Boundary Report (v2.5)

**Published Single-GPU Archives (`cuda:0`, RTX 4080 SUPER, 2,165 Total Trials, 0 Worker Errors):**
- **v2.5 In-Repo Pre-Registered Reward-Free CRN Mechanistic ATV Study (`c5ccb25`, committed 2026-12-30 00:49 CST):** 90 trials (**90/90 `git_dirty = false`**, `cpu_threads = 2`, 0 training goals) in [`results/runs_v2_5_rf_mechanistic.jsonl.gz`](results/runs_v2_5_rf_mechanistic.jsonl.gz) (SHA-256 `9bf7008f11ffb9b1e39b3ca83329268bbb7e69fbe9a29311444f1cdb5425c007`).
- **v2.4 In-Repo Pre-Registered Sparse-Reward Mechanistic ATV Study (`b66e336`, committed 2026-12-30 00:15 CST):** 90 trials (**90/90 `git_dirty = false`**, `cpu_threads = 2`) in [`results/runs_v2_4_mechanistic.jsonl.gz`](results/runs_v2_4_mechanistic.jsonl.gz) (SHA-256 `c32acd4e7d71619f72610d3e8a841a387222659f4d7c00fff341dc5350f59ae2`).
- **v2.3 In-Repo Pre-Registered Confirmatory & Reset-Free RF (`f65ea5b`, committed 2026-12-29 18:25 CST):** 580 trials (**580/580 `git_dirty = false`**, `cpu_threads = 2`) in [`results/runs_v2_3_confirmatory.jsonl.gz`](results/runs_v2_3_confirmatory.jsonl.gz) (SHA-256 `3ed4a746139c5fc097386c0ad7399f0e4511819de2ba2a0c4bd160ea8eb061aa`).
- **v2.2 Supplement (`2e2c832`):** 315 trials (`315/315 git_dirty = false`) in [`results/runs_v2_2_supplement.jsonl.gz`](results/runs_v2_2_supplement.jsonl.gz).
- **v2.1 Supplement (`db2e8f1`):** 160 trials (`160/160 git_dirty = false`) in [`results/runs_v2_1_supplement.jsonl.gz`](results/runs_v2_1_supplement.jsonl.gz).
- **v2 Exploratory Base (`4c1c4b1`):** 930 trials in [`results/runs.jsonl.gz`](results/runs.jsonl.gz).

This report synthesizes our in-repo pre-registered confirmatory findings and every adversarial failure boundary uncovered across eight audit rounds ([recommendations.md](recommendations.md) through [recommendations8.md](recommendations8.md)).

---

## 1. v2.3 In-Repo Pre-Registered $N = 30$ Confirmatory Block (`f65ea5b`)

We pre-registered 10 contrasts in-repo (`CONFIRMATORY_CONTRASTS` in `campaign.py`, committed at `f65ea5b` 2026-12-29 18:25 CST before data collection finished at 19:37 CST) across **15 fresh never-seen environment seeds (`100..114`) × 2 init+sampling offsets (`1000`, `2000`) = $N = 30$ trials per cell** (two 10-contrast families — Fisher exact on `solved_greedy` and Mann-Whitney U on `tail_p_interact_given_tv` — each Holm-corrected separately; joint 20-test Holm leaves every conclusion unchanged):

- **Independence verified (`R7-1.1`):** Across the 180 `(regime, method, env_seed)` pairs, observed pair concordance is **`129/180 = 0.717`** vs. **`0.728` expected analytically under independence** (20,000-draw within-cell permutation $p = 0.71$). The environment seed carries no outcome information and the $N = 30$ trials behave as effectively independent.
- **RNG-stream audit & reproducibility note (`R6-1`, `R8-4`, `R8-5`):** In `f65ea5b`, `torch.manual_seed(init_seed)` inside `fork_rng(devices=[])` reseeded global CUDA RNG without restoring it, so v2.3's `i1000 / i2000` offsets acted as **init + policy-sampling seeds** (unique per trial; all v2.3 tests remain valid). Fixed in `b66e336` (and outer-fork unit-tested in `c5ccb25`), which means **v2.3 reproduces bitwise only at `git checkout f65ea5b`**.
- **Endpoint & budget robustness (`R7-3.5`–`R7-3.6`):** Of 360 confirmatory trials, **`354/360` score exactly `0.0` or `1.0`** on 64-episode greedy evaluation (`97.2%` greedy/stochastic agreement), and training has plateaued by update 55 ($\le 2$ late first-solves or rising unsolved runs per cell). Roughly half of unsolved runs reached the goal at least once without learning it (e.g., ATV `gehc` `8` never-reached vs. `9` reached-not-learned; Persistive `gehc` `2` vs. `12`; Persistive `noveld_simhash` `7` vs. `22`).
- **Confirmed findings surviving Holm-Bonferroni:**
  1. **Raw-SimHash NovelD collapse vs. Oracle ERIR:** ATV `6/30 (20.0%)` vs. `29/30 (96.7%)` ($p_{\text{holm}} < 10^{-5}$); Persistive `1/30 (3.3%)` vs. `30/30 (100.0%)` ($p_{\text{holm}} < 10^{-5}$).
  2. **GEHC suppresses `INTERACT` inside the Action-TV zone below extrinsic-only PPO (dwell unchanged):** ATV `P(int|TV)` `4.1%` mean (`2.2%` IQM) vs. `no_curiosity` `14.1%` (MW $p_{\text{holm}} = 0.00055$; exploratory trigger rate `0.78%` vs. `2.65%`, $p_{\text{raw}} = 0.0008$) and vs. `ensemble_disagreement` `39.6%` ($p_{\text{holm}} < 10^{-5}$). **TV-zone dwell is unchanged** (`13.7%` vs. `15.9%`, MW $p = 0.21$; Persistive `15.1%` vs. `14.2%`, $p = 0.80$).
  3. **GEHC trails `ensemble_disagreement` (both regimes) and `icm` (on Action-TV only) on solve rate:** ATV `13/30 (43.3%)` vs. `ensemble` `27/30 (90.0%, p_holm = 0.00150)` and `icm` `25/30 (83.3%, p_holm = 0.01233)`; Persistive `16/30 (53.3%)` vs. `ensemble` `29/30 (96.7%, p_holm = 0.00119)`, whereas `icm` (`21/30 = 70.0%`) is n.s. ($p_{\text{holm}} = 0.86$). GEHC does **not** beat `no_curiosity` on solve rate in either regime ($p_{\text{raw}} = 0.422, 0.601$).
  4. **Capture–solve coupling & stratified check (`R7-4.1`):** Across all 360 trials, `tail_p_interact_given_tv` correlates strongly with `solved_greedy` (point-biserial **$r = -0.55$**, $p = 5.4 \times 10^{-30}$). Within-solve-status rank permutation confirms GEHC's ATV effect holds within both strata ($p < 5 \times 10^{-5}$: solved `0.5%` vs. `5.0%`; unsolved `6.8%` vs. `18.0%`) and uncovers an **exploratory** persistive difference ($p = 0.0014$; post-treatment caveat — descriptive only).

---

## 2. Mechanistic Dissection of GEHC's Action-TV Suppression (`v2.4` Sparse Null & `v2.5` Reward-Free CRN Confirmation)

### 2.1 Sparse-Reward v2.4 (`b66e336`, $N = 30$/Arm, CRN-Matched) — Pre-Registered Null & Corrected Telemetry (`R8-1`–`R8-3`)

At commit `b66e336` (with CUDA RNG fork isolation fixed, creating a **Common-Random-Numbers (CRN)** design where all three arms share bit-identical initial weights and identical sampling streams at each matched `(init, env)` pair), we ran 90 sparse-reward trials (`seeds 200..214 × offsets 3000, 4000`) comparing `gehc_full`, `gehc_geodesic_only`, and `shuffled_gehc_geo` on `action_triggered_tv`:

- **The pre-registered unstratified MW-U test did NOT support the geodesic-mechanism hypothesis (`R8-2.1`):** `gehc_geodesic_only` `4.99%` (`1.70%` IQM) vs. `shuffled_gehc_geo` `9.20%` (`6.40%` IQM) gave $p_{\text{raw}} = 0.126$, **$p_{\text{holm}} = 0.252$**; `gehc_full` `3.80%` (`1.47%` IQM) vs. `shuffled_gehc_geo` gave $p_{\text{raw}} = 0.068$, **$p_{\text{holm}} = 0.204$**; `gehc_full` vs. `gehc_geodesic_only` gave $p_{\text{raw}} = 0.610$. Solve counts were `13/30` (`gehc_full`, same solve count as v2.3's `13/30`), `12/30` (`gehc_geodesic_only`), and `16/30` (`shuffled_gehc_geo`; all Fisher $p_{\text{raw}} \ge 0.438$).
- **Why the sparse-reward test was underpowered (hypothesis-generating post-hoc checks):** The pre-registered unpaired MW-U did not exploit the CRN pairing (across-arm Spearman $\rho = 0.37\text{–}0.48$, $p \le 0.047$; post-hoc paired Wilcoxon $p = 0.061$ geo vs. shuffled, $p = 0.015$ full vs. shuffled) and was confounded by `shuffled_gehc_geo` solving 3–4 more seeds (post-hoc within-solve-status rank-perm $p = 0.0022$ / $0.0011$, post-treatment caveat).
- **Zero-fill telemetry bias corrected from archived `history` (`R8-1`):** `b66e336` logged `0.0` on updates with 0 TV triggers (`185/420` tail updates in `gehc_full`, `138/420` in `gehc_geodesic_only`, `81/420` in `shuffled_gehc_geo`), fabricating an illusory "28% lower geodesic tail TV reward" (and a spurious 12% shuffled gap, $p = 8 \times 10^{-5}$). Recomputed strictly over active updates (excluding zero-trigger updates):
  - `gehc_geodesic_only`: **≈14% lower geodesic reward on TV triggers in updates 1–10** (`+0.0226` vs. `+0.0262`, ratio `0.863`, `29/30` runs, $p = 3.7 \times 10^{-9}$), and **no difference in the tail** (`+0.00876` vs. `+0.00866`, ratio `1.012`, `12/30` runs, $p = 0.54$).
  - `shuffled_gehc_geo`: no gap in either window (`u1–10` ratio `1.010`, $p = 0.11$; tail ratio `1.008`, $p = 0.49$).
  - `gehc_full`: negative tail TV rewards (`-0.0352` active / `-0.0321` pooled vs. `+0.0209` non-TV, `29/30` runs, $p = 5.6 \times 10^{-9}$), though this does not reduce capture relative to `gehc_geodesic_only` (`3.8%` vs. `5.0%`, $p = 0.61$).
- **Empowerment gate non-discrimination (`R7-4`):** On ATV, `INTERACT` inside the zone writes marker `1.5` into channel 0, making the inverse model `99.4%` accurate and the gate *highest* on TV triggers (`0.896` vs. `0.870` moves, `0.819` non-TV `INTERACT`) — acting as a near-constant `0.81–0.90` multiplier rather than filtering out controllable Action-TVs.

### 2.2 Reward-Free CRN v2.5 (`c5ccb25`, 30 Matched Pairs, 0 Training Goals) — Pre-Registered Paired Confirmation (`R8-2.2`, `R8-3.2`, `R7-4.2`)

To test the geodesic mechanism cleanly without the solve-status confound and with a pre-registered paired test exploiting CRN, we committed `RF_MECHANISTIC_*` in `campaign.py` at `c5ccb25` (2026-12-30 00:49 CST) and ran **90 clean trials** (`ext_coef = 0.0`, `goal_enabled = False` in training & evaluation, `max_train_goals = 0`, 30 CRN pairs across fresh env seeds `300..314` × weight-only `init_seed` offsets `5000`, `6000`), logging `None` on zero-trigger updates plus exact sum/count pooling:

- **Pre-registered primary paired Wilcoxon on `tail_p_interact_given_tv` (Holm across 3 contrasts):**
  1. **`gehc_geodesic_only` (`4.93%` mean, `1.85%` IQM) < `shuffled_gehc_geo` (`20.93%`, `21.60%` IQM):** `29/30` matched pairs, median diff `-17.1 pp`, **$p_{\text{raw}} = 3.79 \times 10^{-6}$, $p_{\text{holm}} = 1.14 \times 10^{-5}$** ✅ CONFIRMED.
  2. **`gehc_full` (`9.21%`, `7.06%` IQM) < `shuffled_gehc_geo` (`20.93%`):** `24/30` matched pairs, median diff `-13.6 pp`, **$p_{\text{raw}} = 3.45 \times 10^{-5}$, $p_{\text{holm}} = 6.91 \times 10^{-5}$** ✅ CONFIRMED.
  3. **`gehc_geodesic_only` (`4.93%`) < `gehc_full` (`9.21%`):** `22/30` matched pairs, median diff `-3.42 pp`, **$p_{\text{raw}} = 0.00104$, $p_{\text{holm}} = 0.00104$** ✅ CONFIRMED — the signed $\gamma$-progress term does not add capture suppression beyond the state-dependent geodesic; in reward-free mode it actually increases `P(int|TV)`.
- **Secondary trade-off (exploration cost):** Destroying geodesic state dependence *increases* spatial exploration! `shuffled_gehc_geo` (`26.3%` IQM, `H = 2.69 nats`) significantly beats both `gehc_geodesic_only` (`19.8%` IQM, `H = 1.97 nats`, `24/30` pairs, **$p_{\text{holm}} = 0.00152$**) and `gehc_full` (`20.0%` IQM, `H = 1.87 nats`, `20/30` pairs, **$p_{\text{holm}} = 0.0468$**).
- **Unbiased v2.5 native telemetry confirms early-shaping dynamics:** `gehc_geodesic_only` penalizes TV triggers in updates 1–10 (`+0.0226` active vs. `+0.0274` non-TV, ratio `0.828`, `28/30` active / `30/30` pooled, $p = 1.9 \times 10^{-8}$) with no tail penalty (`+0.0142` vs. `+0.0121`, ratio `1.18`), showing that early-training state-dependent geodesic shaping drives a persistent 4.2× reduction in TV interaction while also conservatively narrowing policy entropy.

---

## 3. True Reset-Free Reward-Free Exploration (`f65ea5b`, 11 Methods, Exploratory $n = 10$)

Disabling `goal_enabled` during *both* training and evaluation (`f65ea5b`, 220 trials, **`train_goals = 0` across all 11 methods**) eliminates the Round-4 oracle goal-reset reward:
- Restores `oracle_count*` (`71.4%` ATV, `71.5%` Persistive; `H = 4.12 / 4.09 nats`) and `noveld_oracle*` (`63.4%` / `75.3%`; `H = 3.83 / 4.15 nats`) as genuine reset-free exploration upper bounds.
- Confirms `noveld_learned_hash` improves coverage over raw `noveld_simhash` (`25.4%` vs `15.1%` ATV; `19.3%` vs `12.0%` Persistive).
- Confirms `gamma_progress` (`23.7% / 23.9%`) and `gehc` (`18.8% / 21.3%`) remain below uniform random walk (`31.7%`).

---

## 4. Refuted & Unidentified Hypotheses (`init_and_scaler_diag.json`)

1. **Shared-Trunk Value Interference Claim WITHDRAWN (`R5-1.1`):** Round 5's sham control (`8/10`), Round 6's v2.3 CUDA-stream sham (`4/10`), and our diagnostic (`2/10` shared vs. `6/10` separate, Fisher $p = 0.170$ n.s., plus fresh $N = 30$ shared-trunk GEHC `16/30 = 53.3%`) refute the v2.2 interference claim; formally withdrawn.
2. **`constant_bonus` Harm Mechanism UNIDENTIFIED (`R5-3.1`, `R6-4`):** `constant_bonus` (`r = 1.0`) fails under both shared (`0/5`) and separate (`1/5`) critics, refuting shared-trunk interference, and direct scaler telemetry refutes `RunningReturnScaler` $\sigma \to 0$ collapse (`mean_scaler_std = 12.213`, `mean_scaled_abs_reward = 0.082`, `v_loss_int = 0.00279` vs. `v_loss_ext = 0.00061`). The underlying cause remains **unidentified**.

---

## 5. Exploratory Adversarial Stress Tests & Diagnostics

- **Budget-matched slow-oscillator lock-in (`v2.2` `2e2c832`, 192 updates across `P ∈ {128, 512, 1024}`, $n = 5$):** `gamma_progress` `4/5 (0.1%) → 1/5 (91.1%) → 0/5 (95.3%)`, `gehc` `3/5 (0.2%) → 2/5 (47.5%) → 0/5 (97.7%)`, `noveld_simhash` `4/5 (8.4%) → 5/5 (13.2%) → 4/5 (16.1%)` (`P = 1024` raw Fisher $p = 0.0476$).
- **Procedural layouts (`v2.1` `db2e8f1`, $n = 10$; doorway-free candidates enforced in `2e2c832`):** Matched in-distribution solves match fixed-map solves (`ensemble` `6/10`, `gehc` `5/10` with `P(int|TV) = 1.8%`), while zero-shot OOD transfer is `2/10`. Buggy v2 `probe_procedural` (`4c1c4b1`) is withdrawn.
- **$\beta$-VAE sweep (`4c1c4b1`, $n = 5$):** Per-dim $\beta \in \{0.001..1.0\}$ drives `P(int|TV)` `43.6% → 97.1%` and solve `3/5 → 0/5` (specific to our $\beta$-VAE proxy).
- **$\gamma$ indifference (`4c1c4b1`, $n = 5$):** $\gamma = 0.998$ collapses solve to `0/5`.
- **Pre-update & clamping probes (`4c1c4b1`, $n = 10$, shared baseline):** `violate=True` (`7/10`, `P = 6.1%`, `dwell = 14.8%`, $p = 0.179$) and `clamp=True` (`5/10`, `P = 3.3%`, `dwell = 11.3%`, $p = 0.650$) do not induce TV lock-in vs. baseline (`3/10`, `11.1%`, `8.2%`); C1/C3 downgraded to theoretically motivated.
- **Archived diagnostics (`results/diagnostics/`):** `empowerment_diag.json` (`0/5` vs. `no_curiosity` `2/10`, $p = 0.52$ n.s.; `ba_raw = 1.487`, `ent = 1.505`, `goalfree_cov = 21.9%`, center = 5 vs doorway/corner = 3 distinct 1-step cells); `cuda1_repro.json` (`25/25` passed on both `cuda:0` and `cuda:1` on the exact `B = 32` scaling config).
