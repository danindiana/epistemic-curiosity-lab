# Adversarial Analysis & Failure-Boundary Report (v2.3)

**Published Single-GPU Archives (`cuda:0`, RTX 4080 SUPER, 1,985 Total Trials, 0 Worker Errors):**
- **v2.3 Pre-Registered Confirmatory & Reset-Free RF (`f65ea5b`):** 580 trials (**580/580 `git_dirty = false`**, `cpu_threads = 2`) in [`results/runs_v2_3_confirmatory.jsonl.gz`](results/runs_v2_3_confirmatory.jsonl.gz) (SHA-256 `3ed4a746139c5fc097386c0ad7399f0e4511819de2ba2a0c4bd160ea8eb061aa`).
- **v2.2 Supplement (`2e2c832`):** 315 trials (`315/315 git_dirty = false`) in [`results/runs_v2_2_supplement.jsonl.gz`](results/runs_v2_2_supplement.jsonl.gz).
- **v2.1 Supplement (`db2e8f1`):** 160 trials (`160/160 git_dirty = false`) in [`results/runs_v2_1_supplement.jsonl.gz`](results/runs_v2_1_supplement.jsonl.gz).
- **v2 Exploratory Base (`4c1c4b1`):** 930 trials in [`results/runs.jsonl.gz`](results/runs.jsonl.gz).

This report synthesizes our pre-registered confirmatory findings and every adversarial failure boundary uncovered across five audit rounds ([recommendations.md](recommendations.md) through [recommendations5.md](recommendations5.md)).

---

## 1. Pre-Registered $N = 30$ Multi-Init Confirmatory Block (`f65ea5b`)

Round 5's sham-control experiment (`recommendations5.md` §3.1) demonstrated that initialization variance alone can swing $n = 10$ cells by 60 percentage points (`2/10 → 8/10`). To establish genuine confirmatory evidence, we pre-registered 10 contrasts (`CONFIRMATORY_CONTRASTS` in `campaign.py`) at commit `f65ea5b` *before* running data over **15 fresh never-seen environment seeds (`100..114`) × 2 independent `init_seed` streams (`1000`, `2000`) = $N = 30$ trials per cell**:

- **Init-stream stability verified at $n = 15$ per stream:** Every method agreed within $\le 3/15$ across the two independent init streams (`gehc` ATV `6/15` vs `7/15`, Persistive `8/15` vs `8/15`; `ensemble` ATV `14/15` vs `13/15`, Persistive `15/15` vs `14/15`; `icm` ATV `12/15` vs `13/15`, Persistive `10/15` vs `11/15`).
- **Confirmed findings surviving strict Holm-Bonferroni across all 10 pre-registered contrasts:**
  1. **Raw-SimHash NovelD collapse vs. Oracle ERIR:** ATV `6/30 (20.0%)` vs. `29/30 (96.7%)` ($p_{\text{holm}} < 10^{-5}$); Persistive `1/30 (3.3%)` vs. `30/30 (100.0%)` ($p_{\text{holm}} < 10^{-5}$).
  2. **GEHC actively suppresses Action-TV interaction below extrinsic-only PPO:** `4.1%` mean vs. `no_curiosity` `14.1%` (Mann-Whitney $p_{\text{holm}} = 0.00055$) and vs. `ensemble_disagreement` `39.6%` ($p_{\text{holm}} < 10^{-5}$).
  3. **GEHC decisively trails `ensemble_disagreement` & `icm` on sparse-reward solve rate:** ATV `13/30 (43.3%)` vs. `ensemble` `27/30 (90.0%, p_holm = 0.00150)` and `icm` `25/30 (83.3%, p_holm = 0.01233)`; Persistive `16/30 (53.3%)` vs. `ensemble` `29/30 (96.7%, p_holm = 0.00119)`. GEHC does **not** beat `no_curiosity` on solve rate in either regime ($p_{\text{raw}} = 0.422, 0.601$).
  4. **Previous $n = 10$ `ICM < GEHC` persistive TV-capture difference vanishes at $N = 30$:** `4.0%` vs. `4.8%` ($p_{\text{raw}} = 0.819$), confirming Round 5's warning against over-interpreting $n = 10$ contrasts.

---

## 2. True Reset-Free Reward-Free Exploration (`f65ea5b`, `goal_enabled = False`)

Round 4 revealed that with `ext_coef = 0.0` and `goal_enabled = True`, count-based oracles (`oracle_count`, `noveld_oracle`) still solved the maze `7,021–8,049` times during training because the goal's reset-to-start acted as an implicit count-novelty reward. Retraining all 11 methods with **`goal_enabled = False` during BOTH training and evaluation** (`f65ea5b`, 220 trials, **`train_goals = 0` for all 11 methods**):
- Restores `oracle_count*` (`71.4%` ATV, `71.5%` Persistive; `H = 4.12 / 4.09 nats`) and `noveld_oracle*` (`63.4%` / `75.3%`; `H = 3.83 / 4.15 nats`) as genuine, reset-free exploration upper bounds.
- Confirms `noveld_learned_hash` (EMA inverse-dynamics SimHash) improves reset-free coverage over raw `noveld_simhash` (`25.4%` vs `15.1%` ATV; `19.3%` vs `12.0%` Persistive).
- Confirms `gamma_progress` (`23.7% / 23.9%`) and `gehc` (`18.8% / 21.3%`) remain well below uniform random walk (`31.7%`), consistent with signed learning progress penalizing stochastic transitions.

---

## 3. Refutation & Withdrawal of Two v2.2 Hypotheses (`init_and_scaler_diag.json`)

1. **Shared-Trunk Value Interference Claim WITHDRAWN (`R5-1.1`):**
   - In v2.2, constructing `trunk_int` before `actor`/`critic_ext` shifted the weight-initialization RNG stream, causing GEHC `persistive_noise` ($n = 10$) to jump `2/10 → 7/10`.
   - Round 5's sham control (constructing unused `trunk_int`) solved `8/10` (Fisher $p = 0.023$ vs. shared). Our architecture-invariant diagnostic (`results/diagnostics/init_and_scaler_diag.json`, where `trunk_int` is forked after shared modules so initial weights are bit-identical) gave `2/10` shared vs. `6/10` separate (Fisher $p = 0.170$ n.s.), and fresh $N = 30$ shared-trunk GEHC solved `16/30 = 53.3%`. Thus, the v2.2 shared-trunk interference claim is **refuted and withdrawn**.
2. **`constant_bonus` Harm Mechanism (`R5-3.1`, `R5-3.3`):**
   - `constant_bonus` (`r = 1.0`) fails under both shared (`0/5`) and separate (`1/5`) critics, refuting the shared-trunk explanation.
   - Direct scaler telemetry in `init_and_scaler_diag.json` ALSO refutes `RunningReturnScaler` $\sigma \to 0$ collapse: `mean_scaler_std = 12.213` (driven by the discounted return ramp `0 → 100`), giving `mean_scaled_abs_reward = 0.082` and `v_loss_int = 0.00279` (4.6× `v_loss_ext = 0.00061`). Thus the failure stems from constant-reward bootstrapping TD-error noise swamping early sparse extrinsic gradients rather than either shared-trunk coupling or $\sigma \to 0$.
3. **Exploratory GEHC Ablations & Shuffled Control (`4c1c4b1` / `2e2c832`, $n = 10$):**
   - All 12 base GEHC ablation contrasts are non-significant ($p \ge 0.057$). Distribution-matched `shuffled_gehc_geo` solves `4/10` on both ATV and Persistive (indistinguishable from geodesic-only `gehc_no_gamma_true_removal` `3/10` / `7/10`, $p \ge 0.37$), finding no evidence that the geodesic term's state dependence aids exploration.

---

## 4. Exploratory Adversarial Stress Tests & Diagnostics

- **Budget-matched slow-oscillator lock-in (`v2.2` `2e2c832`, 192 updates across `P ∈ {128, 512, 1024}`, $n = 5$ exploratory):** `gamma_progress` `4/5 (0.1%) → 1/5 (91.1%) → 0/5 (95.3%)`, `gehc` `3/5 (0.2%) → 2/5 (47.5%) → 0/5 (97.7%)`, `noveld_simhash` `4/5 (8.4%) → 5/5 (13.2%) → 4/5 (16.1%)` (`P = 1024` raw Fisher $p = 0.0476$).
- **Procedural layouts (`v2.1` `db2e8f1`, $n = 10$; doorway-free candidates enforced in `2e2c832`):** Matched in-distribution solves match fixed-map solves (`ensemble` `6/10`, `gehc` `5/10` with `P(int|TV) = 1.8%`), while zero-shot OOD transfer is `2/10`. Buggy v2 `probe_procedural` (`4c1c4b1`) is withdrawn.
- **$\beta$-VAE sweep (`4c1c4b1`, $n = 5$):** Per-dim $\beta \in \{0.001..1.0\}$ drives `P(int|TV)` `43.6% → 97.1%` and solve `3/5 → 0/5` (specific to our $\beta$-VAE proxy).
- **$\gamma$ indifference (`4c1c4b1`, $n = 5$):** $\gamma = 0.998$ collapses solve to `0/5`.
- **Pre-update & clamping probes (`4c1c4b1`, $n = 10$, shared baseline):** `violate=True` (`7/10`, `P = 6.1%`, `dwell = 14.8%`, $p = 0.179$) and `clamp=True` (`5/10`, `P = 3.3%`, `dwell = 11.3%`, $p = 0.650$) do not induce TV lock-in vs. baseline (`3/10`, `11.1%`, `8.2%`); C1/C3 downgraded to theoretically motivated.
- **Archived diagnostics (`results/diagnostics/`):** `empowerment_diag.json` (`0/5` vs. `no_curiosity` `2/10`, $p = 0.52$ n.s.; `ba_raw = 1.487`, `ent = 1.505`, `goalfree_cov = 21.9%`, center = 5 vs doorway/corner = 3 distinct 1-step cells); `cuda1_repro.json` (`25/25` passed on both `cuda:0` and `cuda:1` on the exact `B = 32` scaling config).
