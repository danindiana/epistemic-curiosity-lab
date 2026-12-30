# Experimental Results Archive (`results/`)

This directory contains all raw single-device experimental artifacts for **Epistemic Curiosity Lab (v2, v2.1, & v2.2)** — **1,405 total trials** executed exclusively on `cuda:0` (NVIDIA GeForce RTX 4080 SUPER, Ada Lovelace `sm_89`, **0 worker errors**).

## Archives & SHA-256 Integrity Checksums

| File | Size | Trials | Commit SHA | Per-Trial `git_dirty` | `cpu_threads` | SHA-256 |
| :--- | ---: | ---: | :---: | :---: | :---: | :--- |
| `runs.jsonl.gz` | 3.6 MB | 930 | `4c1c4b1` | `true` (see note) | 2 (worker) | `9290cdc0057a1bdd91974f097019f90e017f4103b10d8e5fd5b1145f7ee10e0b` |
| `runs_v2_1_supplement.jsonl.gz` | 815 KB | 160 | `db2e8f1` | **`false` (160/160)** | 2 (worker) | `e8bc70dd29778a95fd50951ffdb48fdd570123b84beed283deb2805503291219` |
| `runs_v2_2_supplement.jsonl.gz` | 2.39 MB | 315 | `2e2c832` | **`false` (315/315)** | **`2` (pinned & stamped)** | `e954be26caca40ab560b1073423f6d5b578f2cb392cb2eebb4f26bf7b8ee93c5` |
| `manifest.json` | 531 B | — | `4c1c4b1` | `false` at start | — | v2 base campaign manifest |
| `manifest_v2_1_supplement.json` | 571 B | — | `db2e8f1` | `false` | — | v2.1 supplement manifest |
| `manifest_v2_2_supplement.json` | 572 B | — | `2e2c832` | `false` | — | v2.2 supplement manifest |
| `aggregated_summary.json` | ~850 KB | 1,405 | — | — | — | Wilson CIs, IQMs, KM medians, designated & all-pairs Fisher, Mann-Whitney U, and isolated v2.1/v2.2 summaries |
| `symbolic_verification.json` | 2.4 KB | — | `4c1c4b1` | — | — | 4/4 SymPy identity & consistency checks |
| `gpu_scaling.json` | ~2 KB | — | `14d7d0c` | — | — | Warmup + 3-rep median/IQR scaling (`cpu`, `cuda:0`) + single-event `cuda:1` warmup quarantine |
| `diagnostics/empowerment_diag.json` | ~2 KB | 5 | `2e2c832` | `false` | `2` | 5-seed `variational_empowerment` diagnostic (`experiments/diag_empowerment.py`) |
| `diagnostics/cuda1_repro.json` | ~1 KB | 55 | `2e2c832` | `false` | `2` | Exact `B=32` 25-trial hardware check on `cuda:0` & `cuda:1` (`experiments/repro_cuda1.py`) |

> **Provenance & Metric Notes:**
> 1. **`git_dirty: true` in `runs.jsonl.gz` (`4c1c4b1`):** `manifest.json` verified `git_dirty: false` before launch, but `4c1c4b1`'s `get_git_provenance()` checked the entire working tree, so writing `runs.jsonl` and overwriting `symbolic_verification.json` marked per-trial records dirty (`d62fc0130d2e`). From `db2e8f1` onward, provenance checks tracked source paths only with content diff hashing (`475/475` trials `git_dirty: false`).
> 2. **Superseded sections:** `probe_procedural|*` in `runs.jsonl.gz` (`4c1c4b1`) is withdrawn (replaced by `v21_procedural|*` in `runs_v2_1_supplement.jsonl.gz`). Reward-free exploration coverage comparisons across all 11 methods use `v22_rewardfree|*` in `runs_v2_2_supplement.jsonl.gz` (`goal_enabled = False`, identical metric across every method). Budget-matched oscillator results use `v22_osc_192|*` (`192` updates for all periods).

## Verify Checksums & Re-Render All Figures

```bash
sha256sum results/runs.jsonl.gz results/runs_v2_1_supplement.jsonl.gz results/runs_v2_2_supplement.jsonl.gz
.venv/bin/python experiments/generate_diagrams.py
```
