# Execution & Verification Log (v1 → v2)

## Environment Snapshot

- **Host:** `calisota` (Linux x86_64, 32 CPU threads)
- **Python / PyTorch:** Python `3.12.3`, PyTorch `2.11.0+cu128`, pinned in [`requirements.lock`](requirements.lock)
- **Primary GPU (`cuda:0`):** NVIDIA GeForce RTX 4080 SUPER (16 GiB, Ada Lovelace `sm_89`) — **930/930 campaign trials + 20/20 scaling trials, 0 errors**
- **Quarantined GPU (`cuda:1`):** NVIDIA GeForce RTX 5070 (12 GiB, Blackwell `sm_120`) — **Quarantined** after throwing `AssertionError: Agent stepped into a wall!` on single-process warmup in `envs.py:407`

---

## Chronological Log

### 1. v1 Baseline Publication (`89559d2`)
- Connected `papergraph` v0.4.0 MCP plugin to `worlock` (`http://192.168.1.85:8787/mcp`).
- Built initial `epistemic-curiosity-lab` package, ran initial dual-GPU suite, generated 7 figures and logo, pushed `89559d2` to `https://github.com/danindiana/epistemic-curiosity-lab`.

### 2. External Hostile-Referee Audit (`recommendations.md`)
- Received 48.8 KB audit ([recommendations.md](recommendations.md)) identifying 17 defects across Phases 1–4.
- Ran targeted diagnostics:
  - `variational_empowerment` on `clean_sparse`: confirmed `ba_raw = 1.488 nats` ($\approx \log 5 = 1.609$), `ent = 1.524 nats`, `Room-A center dwell = 53.9%`, 0/5 solves (1-step doorway-avoidance geometry, not an implementation bug).
  - Standalone `cuda:1` trivial loop check: 0/200 corruptions in trivial toy loop, confirming fault surfaces under full PyTorch RL workloads.

### 3. v2 Codebase Overhaul & Pre-Campaign Verification (`4c1c4b1`)
- Fixed Fisher-Rao formula (`4*asin(0.5*||sqrt(p)-sqrt(q)||_2) == 2*acos(BC)`).
- Caught `+0.362` GEHC white-noise autoencoding drift via new unit test `test_nondegenerate_white_noise_vanishing_gamma_and_gehc` (`R5.11`); fixed by training with 25% prior-zero dropout and evaluating dual $\gamma$-progress and Fisher-Rao belief shift at `z = 0`.
- Added `noveld_simhash`, `oracle_count`, `gehc_no_gamma_true_removal`, `gehc_progress_to_raw_error`, `randomize_layout=True`, multi-cycle oscillator (`>= 12 * period` env steps), held-out 64-episode greedy eval, 200-step fixed-horizon coverage, behavioral `P(INTERACT | TV)`, Wilson 95% CIs, rliable IQMs, 180 all-pairs Fisher exact tests (Holm + BH-FDR), single-GPU JSONL runner, and runtime invariant guards (`envs.py:407`, `_binary_auroc`).
- Pre-campaign verification checks:
  ```text
  .venv/bin/ruff check src tests experiments         -> All checks passed! (0 errors)
  .venv/bin/python -m epistemic_curiosity.symbolic_verify -> 4/4 PASS
  .venv/bin/pytest -v                                -> 27 passed in 5.66s
  ```
- Committed cleanly before launching experiments:
  ```text
  Commit SHA: 4c1c4b115541a5f201c4d98715beeac8761db0d3
  git_dirty:  false
  ```

### 4. Controlled Single-GPU v2 Experimental Campaign (`cuda:0`, 930 Trials)
- Command:
  ```bash
  PYTHONUNBUFFERED=1 .venv/bin/python experiments/run_full_suite.py \
    --results-dir results --device cuda:0 --workers 4 --seeds 10 --num-updates 55
  ```
- Breakdown of **930/930 completed trials (0 worker errors, wall time 6,481.9s = 1h 48m 02s)**:
  - Primary sparse-reward matrix (`main`): 10 methods × 4 regimes × 10 seeds = **400 trials**
  - Pure reward-free exploration (`rewardfree`, `ext_coef = 0.0`): 10 methods × 2 regimes × 10 seeds = **200 trials**
  - True surgical GEHC ablations (`abl`): 7 variants × 2 regimes × 10 seeds = **140 trials**
  - Adversarial & generalization probes (`probe_*`): preorder (20) + clamp (20) + gamma sweep (30) + per-dim beta sweep (25) + multi-cycle oscillator (45) + procedural randomized layout (50) = **190 trials**
- Archive checksums (`results/manifest.json`):
  - `results/runs.jsonl`: 22,286,787 bytes, SHA-256 `04367a43c1d15baf64ec26f272e52988ec73ad254237068c8e898af77ebb8dc5`
  - `results/runs.jsonl.gz`: 3,687,742 bytes (3.6 MB), SHA-256 `9290cdc0057a1bdd91974f097019f90e017f4103b10d8e5fd5b1145f7ee10e0b`

### 5. Warmup + 3-Rep Hardware Scaling & `cuda:1` Quarantine
- `cpu` (32-thread): B=32 `19.7k`, B=64 `30.4k`, B=128 `36.7k`, B=256 `43.7k` median env steps/s.
- `cuda:0` (RTX 4080 SUPER): B=32 `13.4k`, B=64 `27.0k`, B=128 `44.8k`, B=256 `67.4k`, B=512 **`90.6k`** median env steps/s (IQR `89.9k–90.9k`, peak VRAM `79.2 MiB`).
- `cuda:1` (RTX 5070): Quarantined automatically on warmup (`AssertionError: Agent stepped into a wall!`).

### 6. Aggregation, Visual QA, Documentation & Final Push
- Generated `results/aggregated_summary.json` and all 7 PNG figures via `.venv/bin/python experiments/generate_diagrams.py`.
- Visually inspected all 7 figures, updated GEHC architecture labels (`Prior-Denoised`, `z = 0`, 25% prior dropout) and legend/annotation spacing, and re-verified the updated PNGs.
- Wrote `results/README.md` and rewrote `README.md`, `ADVERSARIAL_ANALYSIS.md`, `LITERATURE_SYNTHESIS.md`, `SESSION.md`, and `EXECUTION_LOG.md`.
- Final pre-push verification (`ruff`, `symbolic_verify`, `pytest`, `sha256sum`) and `git push origin main`.
