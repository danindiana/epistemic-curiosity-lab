# Execution & Verification Log (v1 → v2 → v2.1 → v2.2 → v2.3 → v2.4)

## Environment Snapshot

- **Host:** `calisota` (Linux x86_64, 32 CPU threads; `cpu_threads = 2` pinned & caller-restored in `f65ea5b`)
- **Python / PyTorch:** Python `3.12.3`, PyTorch `2.11.0+cu128`, pinned in [`requirements.lock`](requirements.lock)
- **Scientific Compute GPU (`cuda:0`):** NVIDIA GeForce RTX 4080 SUPER (16 GiB, Ada Lovelace `sm_89`) — **2,075/2,075 campaign trials + 20/20 scaling + 65/65 diagnostic runs, 0 errors**

---

## Chronological Audit Log

1. **v1 (`89559d2`):** Initial PGIS-grounded prototype & dual-GPU benchmark.
2. **v2 (`4c1c4b1` → `14d7d0c`):** 930 exploratory single-GPU trials (`6,481.9s`) → `runs.jsonl.gz` (SHA-256 `9290cdc0…`).
3. **v2.1 (`db2e8f1` → `1318ef3`):** 160 clean trials (`1,409.8s`, `git_dirty = false`) → `runs_v2_1_supplement.jsonl.gz` (SHA-256 `e8bc70dd…`).
4. **v2.2 (`2e2c832` → `7d0731c`):** 315 clean trials (`2,999.8s`, `git_dirty = false`, `cpu_threads = 2`) → `runs_v2_2_supplement.jsonl.gz` (SHA-256 `e954be26…`).
5. **v2.3 (`f65ea5b` → `7dc1558`):** 580 clean trials (`3,950.1s`, `580/580 git_dirty = false`, `cpu_threads = 2`, 220 truly reset-free RF + 360 in-repo pre-registered $N=30$ confirmatory) → `runs_v2_3_confirmatory.jsonl.gz` (SHA-256 `3ed4a746…`), plus `diagnostics/init_and_scaler_diag.json`.
6. **v2.4 (`b66e336` → HEAD):**
   - Fixed `fork_rng` CUDA RNG side effect in `ppo.py` (`devices=[cuda_dev]`), extended `test_separate_critic_init_invariance_and_init_seed_split` to assert BOTH CPU and CUDA RNG bit-identity (`R6-1.1`–`R6-1.2`), corrected `GEHCModule` docstrings (`R7-5.1`–`R7-5.2`), added per-update on-policy `tv_trig_raw_int_mean` / `nontv_raw_int_mean` logging (`R7-5.3`), added `tail_tv_trigger_rate` and `unsolved_goal_split` to aggregation (`R7-6.1`), and committed the in-repo pre-registered 3-contrast mechanistic Action-TV specification (`MECHANISTIC_CONTRASTS` in `campaign.py`) at `b66e336` (2026-12-30 00:15:04 CST) *before* data collection.
   - Pre-campaign verification at `b66e336`: `ruff` 0 errors, SymPy 4/4 PASS, `CUDA_VISIBLE_DEVICES=0 pytest -v` **34/34 PASS** (`11.48s`).
   - Executed **90/90 clean v2.4 mechanistic Action-TV trials** on `cuda:0` (6 workers, `657.7s` = 10m 58s, 0 errors, **90/90 `git_dirty = false`**, `cpu_threads = 2`, `git_sha = b66e336`) → `results/runs_v2_4_mechanistic.jsonl.gz` (986 KB, SHA-256 `c32acd4e7d71619f72610d3e8a841a387222659f4d7c00fff341dc5350f59ae2`):
     - `gehc_full`: `13/30 (43.3%)`, `P(int|TV) = 3.80%` (`1.47%` IQM), tail raw `r_int` TV `-0.0240` vs. non-TV `+0.0210`.
     - `gehc_geodesic_only`: `12/30 (40.0%)`, `P(int|TV) = 4.99%` (`1.70%` IQM), tail raw `r_int` TV `+0.00622` vs. non-TV `+0.00864`.
     - `shuffled_gehc_geo`: `16/30 (53.3%)`, `P(int|TV) = 9.20%` (`6.40%` IQM), tail raw `r_int` TV `+0.00725` vs. non-TV `+0.00817`.
     - Pre-registered unstratified primary MW-U: `gehc_geodesic_only` vs `shuffled_gehc_geo` $p_{\text{holm}} = 0.252$ (n.s.); `gehc_full` vs `shuffled_gehc_geo` $p_{\text{holm}} = 0.204$ (n.s.); `gehc_full` vs `gehc_geodesic_only` $p_{\text{holm}} = 0.610$ (n.s.). Exploratory within-solve-status rank-perm: `p = 0.0022`, `p = 0.0011`, `p = 0.997` (post-treatment caveat).
   - Re-aggregated all **2,075 trials** into `results/aggregated_summary.json`, updated all Round-6 & Round-7 documentation, verified lint/SymPy/pytest/checksums, and pushed cleanly to `origin/main`.
