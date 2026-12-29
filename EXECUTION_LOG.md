# Execution & Verification Log (v1 → v2 → v2.1)

## Environment Snapshot

- **Host:** `calisota` (Linux x86_64, 32 CPU threads)
- **Python / PyTorch:** Python `3.12.3`, PyTorch `2.11.0+cu128`, pinned in [`requirements.lock`](requirements.lock)
- **Scientific Compute GPU (`cuda:0`):** NVIDIA GeForce RTX 4080 SUPER (16 GiB, Ada Lovelace `sm_89`) — **1,090/1,090 campaign trials + 20/20 scaling + 10/10 diagnostic runs, 0 errors**
- **Secondary GPU (`cuda:1`):** NVIDIA GeForce RTX 5070 (12 GiB, Blackwell `sm_120`) — Quarantined after intermittent v1 corruption & single-event scaling warmup wall assert (`gpu_scaling.json`), though short 6-update runs passed 5/5 in `repro_cuda1.py` (`results/diagnostics/cuda1_repro.json`)

---

## Chronological Audit Log

### 1. v1 Baseline (`89559d2`)
- Connected `papergraph` v0.4.0 MCP plugin to `worlock`, built initial curiosity lab, ran dual-GPU suite, pushed `89559d2`.

### 2. Round-1 Audit & v2 Single-GPU Base Campaign (`4c1c4b1` → `14d7d0c`)
- Fixed Fisher-Rao formula (`4*asin(0.5*||sqrt(p)-sqrt(q)||_2)`), eliminated GEHC white-noise autoencoding bias via 25% prior-zero dropout + `z = 0` scoring, added `noveld_simhash`, `oracle_count`, `gehc_no_gamma_true_removal`, `gehc_progress_to_raw_error`, Wilson CIs, IQMs, and 180 pairwise Fisher tests.
- Executed **930/930 trials** on `cuda:0` (`4c1c4b1`, wall time `6,481.9s` = 1h 48m, 0 worker errors) → [`results/runs.jsonl.gz`](results/runs.jsonl.gz) (3.6 MB, SHA-256 `9290cdc0057a1bdd91974f097019f90e017f4103b10d8e5fd5b1145f7ee10e0b`).
- Ran warmup + 3-rep GPU scaling (`cuda:0` B=512 median **90.6k steps/s**, peak VRAM `79.2 MiB`; `cuda:1` threw single-event `AssertionError: Agent stepped into a wall!` on warmup).

### 3. Round-2 Audit & v2.1 Hardening (`db2e8f1` → HEAD)
- Received [recommendations2.md](recommendations2.md) catching procedural `layout_seed`/probe mismatch, `terminate_on_goal` no-op, output-induced `git_dirty: true`, dropped slow oscillator periods, false "lowest across every regime" claim, non-significant ablations, and unarchived diagnostics.
- Implemented all Phase 2 code fixes, expanded unit test suite to **31/31 passing** (`6.40s`), verified `ruff` (0 errors) and SymPy (4/4 PASS), and committed cleanly at `db2e8f15306945aab7ea3beb8c3b41d06f7d5e3c`.
- Ran committed diagnostics & **160-trial v2.1 supplemental campaign** on `cuda:0` (wall time `1,409.8s` = 23m 30s, **0 worker errors**, **160/160 `git_dirty = false`**):
  - `experiments/repro_cuda1.py` → `results/diagnostics/cuda1_repro.json` (`cpu`: 5/5, `cuda:0`: 5/5, `cuda:1`: 5/5)
  - `experiments/diag_empowerment.py` → `results/diagnostics/empowerment_diag.json` (`0/5` solves, `ba_raw = 1.486`, `ent = 1.503`)
  - `experiments/run_v2_1_supplement.py` → [`results/runs_v2_1_supplement.jsonl.gz`](results/runs_v2_1_supplement.jsonl.gz) (815 KB, SHA-256 `e8bc70dd29778a95fd50951ffdb48fdd570123b84beed283deb2805503291219`):
    - 50 fixed procedural layout trials (`v21_procedural`, matched `layout_seed` + OOD eval)
    - 30 slow multi-cycle oscillator trials (`v21_osc`, `P = 512` at 96 updates & `P = 1024` at 192 updates)
    - 60 learned inverse-dynamics SimHash NovelD trials (`noveld_learned_hash`, 4 main + 2 reward-free)
    - 20 constant living-bonus control trials (`constant_bonus`, ATV + Persistive)
- Re-aggregated `results/aggregated_summary.json` (adding primary 12-contrast Fisher family, Mann-Whitney U + BH-FDR on `P(int|TV)`, ablation & probe Fisher tests, Kaplan-Meier right-censored medians, and continuous `eval_stoch_success_rate` IQMs), updated & visually verified Diagrams 5 & 6, rewrote all docs honestly, ran final verification, and pushed to `origin/main`.
