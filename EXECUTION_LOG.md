# Execution & Verification Log (v1 → v2 → v2.1 → v2.2 → v2.3 → v2.4 → v2.5)

## Environment Snapshot

- **Host:** `calisota` (Linux x86_64, 32 CPU threads; `cpu_threads = 2` pinned & caller-restored in `f65ea5b`)
- **Python / PyTorch:** Python `3.12.3`, PyTorch `2.11.0+cu128`, pinned in [`requirements.lock`](requirements.lock)
- **Scientific Compute GPU (`cuda:0`):** NVIDIA GeForce RTX 4080 SUPER (16 GiB, Ada Lovelace `sm_89`) — **2,165/2,165 campaign trials + 20/20 scaling + 65/65 diagnostic runs, 0 errors**

---

## Chronological Audit Log

1. **v1 (`89559d2`):** Initial PGIS-grounded prototype & dual-GPU benchmark.
2. **v2 (`4c1c4b1` → `14d7d0c`):** 930 exploratory single-GPU trials (`6,481.9s`) → `runs.jsonl.gz` (SHA-256 `9290cdc0…`).
3. **v2.1 (`db2e8f1` → `1318ef3`):** 160 clean trials (`1,409.8s`, `git_dirty = false`) → `runs_v2_1_supplement.jsonl.gz` (SHA-256 `e8bc70dd…`).
4. **v2.2 (`2e2c832` → `7d0731c`):** 315 clean trials (`2,999.8s`, `git_dirty = false`, `cpu_threads = 2`) → `runs_v2_2_supplement.jsonl.gz` (SHA-256 `e954be26…`).
5. **v2.3 (`f65ea5b` → `7dc1558`):** 580 clean trials (`3,950.1s`, `580/580 git_dirty = false`, `cpu_threads = 2`, 220 truly reset-free RF + 360 in-repo pre-registered $N=30$ confirmatory) → `runs_v2_3_confirmatory.jsonl.gz` (SHA-256 `3ed4a746…`), plus `diagnostics/init_and_scaler_diag.json`.
6. **v2.4 (`b66e336` → `87baf6b`):** 90 clean trials (`657.7s`, `90/90 git_dirty = false`, `cpu_threads = 2`, sparse-reward CRN mechanistic ATV study; pre-registered unstratified MW-U null at $p_{\text{holm}} = 0.252 / 0.204$) → `runs_v2_4_mechanistic.jsonl.gz` (SHA-256 `c32acd4e…`).
7. **v2.5 (`c5ccb25` → HEAD):**
   - Fixed zero-fill TV telemetry bias in `ppo.py` (`None` on 0 triggers + exact `tv_trig_count`/`tv_trig_raw_int_sum` pooling, `R8-1.1`), added `_summarize_unbiased_tv_telemetry` in `analysis.py` (`R8-1.2`), added explicit `device` to `DualHeadActorCritic`, added outer-fork CUDA RNG test (`R8-5.1`) and golden-archive regression test (`R8-4.2`), and committed the in-repo pre-registered 3-contrast paired-Wilcoxon reward-free CRN specification (`RF_MECHANISTIC_*` in `campaign.py`) at `c5ccb25` (2026-12-30 00:49:30 CST) *before* data collection.
   - Pre-campaign verification at `c5ccb25`: `ruff` 0 errors, SymPy 4/4 PASS, `CUDA_VISIBLE_DEVICES=0 pytest -v` **36/36 PASS** (`21.33s`).
   - Executed **90/90 clean v2.5 reward-free CRN mechanistic ATV trials** on `cuda:0` (6 workers, `545.7s` = 9m 06s, 0 errors, **90/90 `git_dirty = false`**, `cpu_threads = 2`, `max_train_goals = 0`, `git_sha = c5ccb25`) → `results/runs_v2_5_rf_mechanistic.jsonl.gz` (1.1 MB, SHA-256 `9bf7008f11ffb9b1e39b3ca83329268bbb7e69fbe9a29311444f1cdb5425c007`):
     - `gehc_geodesic_only`: `P(int|TV) = 4.93%` (`1.85%` IQM), cov `19.8%` IQM (`H = 1.97`), u1–10 unbiased active TV/non-TV `+0.0226/+0.0274` (`0.828`, $p = 1.9 \times 10^{-8}$), tail `+0.0142/+0.0121` (`1.18`).
     - `gehc_full`: `P(int|TV) = 9.21%` (`7.06%` IQM), cov `20.0%` IQM (`H = 1.87`), tail unbiased active TV/non-TV `-0.0222/+0.0235` ($p = 3.2 \times 10^{-6}$).
     - `shuffled_gehc_geo`: `P(int|TV) = 20.93%` (`21.60%` IQM), cov `26.3%` IQM (`H = 2.69`), u1–10 `+0.0249/+0.0248` (`1.005`), tail `+0.00835/+0.00820` (`1.018`).
     - Pre-registered paired Wilcoxon (`tail_p_interact_given_tv`, 30 CRN pairs): `gehc_geodesic_only` vs `shuffled_gehc_geo` **$p_{\text{holm}} = 1.14 \times 10^{-5}$** (`29/30` pairs); `gehc_full` vs `shuffled_gehc_geo` **$p_{\text{holm}} = 6.91 \times 10^{-5}$** (`24/30`); `gehc_full` vs `gehc_geodesic_only` **$p_{\text{holm}} = 0.00104$** (`gehc_geodesic_only` lower). Secondary coverage: `shuffled_gehc_geo` > `gehc_geodesic_only` **$p_{\text{holm}} = 0.00152$** and > `gehc_full` **$p_{\text{holm}} = 0.0468$**.
   - Re-aggregated all **2,165 trials** into `results/aggregated_summary.json`, updated all Round-8 documentation, verified lint/SymPy/36 tests/checksums, and pushed cleanly to `origin/main`.
