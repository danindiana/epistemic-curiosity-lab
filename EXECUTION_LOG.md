# Execution & Verification Log (v1 → v2 → v2.1 → v2.2 → v2.3)

## Environment Snapshot

- **Host:** `calisota` (Linux x86_64, 32 CPU threads; `cpu_threads = 2` pinned & caller-restored in `f65ea5b`)
- **Python / PyTorch:** Python `3.12.3`, PyTorch `2.11.0+cu128`, pinned in [`requirements.lock`](requirements.lock)
- **Scientific Compute GPU (`cuda:0`):** NVIDIA GeForce RTX 4080 SUPER (16 GiB, Ada Lovelace `sm_89`) — **1,985/1,985 campaign trials + 20/20 scaling + 65/65 diagnostic runs, 0 errors**

---

## Chronological Audit Log

1. **v1 (`89559d2`):** Initial PGIS-grounded prototype & dual-GPU benchmark.
2. **v2 (`4c1c4b1` → `14d7d0c`):** 930 exploratory single-GPU trials (`6,481.9s`) → `runs.jsonl.gz` (SHA-256 `9290cdc0…`).
3. **v2.1 (`db2e8f1` → `1318ef3`):** 160 clean trials (`1,409.8s`, `git_dirty = false`) → `runs_v2_1_supplement.jsonl.gz` (SHA-256 `e8bc70dd…`).
4. **v2.2 (`2e2c832` → `7d0731c`):** 315 clean trials (`2,999.8s`, `git_dirty = false`, `cpu_threads = 2`) → `runs_v2_2_supplement.jsonl.gz` (SHA-256 `e954be26…`).
5. **v2.3 (`f65ea5b` → HEAD):**
   - Refactored `DualHeadActorCritic` for architecture-invariant initialization + independent `init_seed`, caller thread restoration (`try/finally`), `int_scaler_std` logging, `goal_enabled = False` training, and pre-registered 10 confirmatory contrasts in `campaign.py` *before* launching runs.
   - Pre-campaign verification at `f65ea5b`: `ruff` 0 errors, SymPy 4/4 PASS, `pytest` **34/34 PASS** (`12.06s`).
   - Committed diagnostic (`experiments/diag_init_and_scaler.py` → `results/diagnostics/init_and_scaler_diag.json`): init-matched GEHC shared `2/10` vs. separate `6/10` ($p = 0.170$ n.s.); `constant_bonus` `0/5` shared, `1/5` separate, `mean_scaler_std = 12.213`, `mean_scaled_abs_reward = 0.082`, `v_loss_int = 0.00279` vs `v_loss_ext = 0.00061`.
   - Executed **580/580 clean v2.3 confirmatory & true reset-free RF trials** on `cuda:0` (6 workers, `3,950.1s` = 1h 05m 50s, 0 errors, **580/580 `git_dirty = false`**, `cpu_threads = 2`) → `results/runs_v2_3_confirmatory.jsonl.gz` (3.86 MB, SHA-256 `3ed4a746139c5fc097386c0ad7399f0e4511819de2ba2a0c4bd160ea8eb061aa`):
     - 220 true reset-free reward-free trials (`goal_enabled = False` in train & eval, `train_goals = 0` across all 11 methods)
     - 360 pre-registered fresh-seed multi-init confirmatory trials (`15` fresh seeds `100..114` × `2` init streams `1000`, `2000` = $N = 30$/cell across 6 methods × 2 trap regimes)
   - Regenerated & visually inspected Diagram 3 (`coverage_across_regimes.png`), rewrote all documentation honestly (withdrawing refuted v2.2 interference/scaler claims), verified all 34 tests & checksums, and pushed cleanly to `origin/main`.
