# Execution & Verification Log (v1 → v2 → v2.1 → v2.2)

## Environment Snapshot

- **Host:** `calisota` (Linux x86_64, 32 CPU threads, pinned `cpu_threads = 2` in `2e2c832`)
- **Python / PyTorch:** Python `3.12.3`, PyTorch `2.11.0+cu128`, pinned in [`requirements.lock`](requirements.lock)
- **Scientific Compute GPU (`cuda:0`):** NVIDIA GeForce RTX 4080 SUPER (16 GiB, Ada Lovelace `sm_89`) — **1,405/1,405 campaign trials + 20/20 scaling + 35/35 diagnostic runs, 0 errors**
- **Secondary GPU (`cuda:1`):** NVIDIA GeForce RTX 5070 (12 GiB, Blackwell `sm_120`) — Excluded from scientific runs; single-event wall assert during `gpu_scaling.json` warmup, passed 25/25 short exact `B=32` runs in `results/diagnostics/cuda1_repro.json`

---

## Chronological Audit Log

1. **v1 Baseline (`89559d2`):** Connected PGIS MCP (`worlock`), built initial lab, ran dual-GPU suite, pushed `89559d2`.
2. **Round-1 Audit & v2 (`4c1c4b1` → `14d7d0c`):** Fixed Fisher-Rao & GEHC white-noise bias, added fair baselines & Wilson/IQM/Fisher stats, ran **930/930 trials** on `cuda:0` (`6,481.9s`, 0 errors) → `results/runs.jsonl.gz` (3.6 MB, SHA-256 `9290cdc0057a1bdd91974f097019f90e017f4103b10d8e5fd5b1145f7ee10e0b`).
3. **Round-2 Audit & v2.1 (`db2e8f1` → `1318ef3`):** Fixed procedural `layout_seed`/probe parity, source-only provenance, worker re-queue, `noveld_learned_hash`, `constant_bonus`, slow oscillators; ran **160/160 trials** (`1,409.8s`, 0 errors, `160/160 git_dirty = false`) → `results/runs_v2_1_supplement.jsonl.gz` (815 KB, SHA-256 `e8bc70dd29778a95fd50951ffdb48fdd570123b84beed283deb2805503291219`).
4. **Round-3 Audit & v2.2 (`2e2c832` → HEAD):**
   - Pinned `cpu_threads = 2` in `run_experiment()`, added true goal-free eval (`goal_enabled = False`), doorway-free procedural TV candidates, slow-EMA `inv_enc_ema`, `shuffled_gehc_geo`, `separate_int_critic = True`, and per-update `v_loss_ext`/`v_loss_int` logging.
   - Verification at `2e2c832`: `ruff` 0 errors, SymPy 4/4 PASS, `pytest` **33/33 PASS** (`10.72s`).
   - Updated committed diagnostics (`2e2c832`):
     - `experiments/repro_cuda1.py` (exact `B = 32` scaling config): `cpu` 5/5, `cuda:0` 25/25, `cuda:1` 25/25 → `results/diagnostics/cuda1_repro.json`.
     - `experiments/diag_empowerment.py`: 0/5 solves, `ba_raw = 1.487`, `ent = 1.505`, `goalfree_cov = 0.219` → `results/diagnostics/empowerment_diag.json`.
   - Executed **315/315 v2.2 supplement trials** on `cuda:0` (`2,999.8s` = 50m 00s, 0 errors, **315/315 `git_dirty = false`**, `cpu_threads = 2`) → `results/runs_v2_2_supplement.jsonl.gz` (2.39 MB, SHA-256 `e954be26caca40ab560b1073423f6d5b578f2cb392cb2eebb4f26bf7b8ee93c5`):
     - 220 goal-free reward-free trials (all 11 methods × 2 regimes × 10 seeds, identical metric)
     - 20 `shuffled_gehc_geo` trials (4/10 ATV, 4/10 Persistive)
     - 30 `separate_int_critic = True` trials on `persistive_noise` (`ensemble` 10/10, `icm` 8/10, `gehc` **7/10** vs. 2/10 shared!)
     - 45 budget-matched 192-update oscillator trials (`P ∈ {128, 512, 1024}`)
   - Regenerated & visually inspected updated Diagrams 3 & 6, updated all documentation honestly, verified all tests & checksums, and pushed to `origin/main`.
