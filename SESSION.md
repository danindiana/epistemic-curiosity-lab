# Session Record: Epistemic Curiosity Lab (`artificial-curiosity_calisota_1798567832_20261229`)

## Session Metadata

- **Workspace:** `/home/smduck/Documents/agy_sessions/artificial-curiosity_calisota_1798567832_20261229`
- **Public Repository:** `https://github.com/danindiana/epistemic-curiosity-lab`
- **Host:** `calisota` (Linux, Python 3.12.3, PyTorch `2.11.0+cu128`)
- **Active Scientific Compute Device (v2):** `cuda:0` — NVIDIA GeForce RTX 4080 SUPER (16 GiB, Ada Lovelace `sm_89`)
- **Quarantined Device:** `cuda:1` — NVIDIA GeForce RTX 5070 (12 GiB, Blackwell `sm_120`; quarantined after triggering runtime tensor/wall-collision corruption under `torch 2.11.0+cu128`)
- **Knowledge Graph:** PaperGraph Intelligence Service (PGIS) MCP server (`papergraph` v0.4.0 on `worlock`, `55,085` papers)

---

## Narrative Arc: From v1 Exploration to v2 Audit-Hardened Science

### Phase A — v1 Discovery, Prototype, and Initial Publication (`commit 89559d2`)
1. Configured the `papergraph` MCP plugin on `calisota` targeting `worlock` (`http://192.168.1.85:8787/mcp`) and queried PGIS on artificial curiosity mechanisms (ICM, RND, $\gamma$-Progress, Hindsight Curiosity, Bayesian Surprise, Fisher-Rao geometry, Variational Empowerment).
2. Built the GPU-vectorized `CurioMazeGPU` 13×13 sparse-reward gridworld, 9 curiosity engines (including the composed GEHC hypothesis), dual-head PPO, SymPy checks, and a 7-diagram plotting pipeline.
3. Ran an initial dual-GPU (`cuda:0` + `cuda:1`) campaign and pushed v1 (`89559d2`) to GitHub.

### Phase B — External Hostile-Referee Audit (`recommendations.md`)
An independent external model generated a rigorous 48.8 KB hostile-referee audit ([recommendations.md](recommendations.md)) identifying 17 major defects across math, experimental design, statistical analysis, test coverage, and claims hygiene — notably:
- A `0.71×` Fisher-Rao formula bug (`2*asin(sqrt(0.5*||sqrt(p)-sqrt(q)||^2))` instead of `4*asin(0.5*||sqrt(p)-sqrt(q)||_2)`).
- Cross-GPU (`cuda:0` + `cuda:1`) mixing and silent `cuda:1` Blackwell label corruption (`AUROC > 1.0`).
- Privileged oracle hashing in `NovelD` without a fair observation-only counterpart (`noveld_simhash`) or explicit `oracle_count` upper bound.
- Confounded metrics (`total_goals` skewed by early solves, early-termination coverage bias, TV trigger rate confounded by dwell).
- Confounded `no_gamma_progress` ablation (substituting raw MSE instead of removing progress).
- Single-cycle oscillator stress test and fixed-only maze layout.
- Missing raw data archive in git and inflated claims/badges.

### Phase C — Full v2 Remediation & Controlled Single-GPU Campaign (`commit 4c1c4b1`)
1. **Math & Code Fixes:** Fixed the exact Fisher-Rao formula; added 27 unit/invariant tests (catching a `+0.362` GEHC white-noise autoencoding leak via test `R5.11` and resolving it via 25% prior-zero dropout + `z = 0` progress scoring); added `noveld_simhash` and `oracle_count`; separated `gehc_no_gamma_true_removal` from `gehc_progress_to_raw_error`; diagnosed `variational_empowerment`'s 0/5 solves as 1-step doorway avoidance (`ba_raw = 1.488 ≈ log 5`, 53.9% Room-A center dwell); added held-out 64-episode greedy evaluation, 200-step fixed-horizon coverage, behavioral `P(INTERACT | TV)`, Wilson 95% CIs, rliable IQMs, and 180 all-pairs Holm-Bonferroni / BH-FDR Fisher exact tests; added `randomize_layout=True` procedural maps and multi-cycle oscillators ($\ge 12 \times P$ env steps).
2. **Clean Commit Before Execution:** Verified `ruff` (0 errors), `symbolic_verify` (4/4 PASS), and `pytest` (27/27 PASS), then committed cleanly at `4c1c4b115541a5f201c4d98715beeac8761db0d3` (`git_dirty = false`).
3. **Controlled Single-GPU Execution (930 Trials, 0 Errors):** Executed all 930 trials exclusively on `cuda:0` (RTX 4080 SUPER, 4 workers, 1h 48m, incremental JSONL), archived to [`results/runs.jsonl.gz`](results/runs.jsonl.gz) (3.6 MB) with SHA-256 verification.
4. **Hardware Quarantine Confirmation:** When `benchmark_gpu_scaling` touched `cuda:1` (RTX 5070), our new `R1.10` runtime invariant (`envs.py:407`) caught `AssertionError: Agent stepped into a wall!` on the very first warmup run, cleanly documenting why `cuda:1` was quarantined.
5. **Honest Synthesis & Publication:** Regenerated and visually inspected all 7 figures, rewrote all documentation honestly (withdrawing invalid v1 claims and reporting both the Holm-significant `noveld_simhash` vs. `noveld_oracle` deconfounding and GEHC's honest aleatoric-immunity vs. exploration-drive trade-off), verified all tests, and pushed to `origin/main`.
