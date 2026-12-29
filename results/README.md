# Experimental Results Archive (`results/`)

This directory contains the complete, raw, single-device experimental artifacts for **Epistemic Curiosity Lab (v2 & v2.1)**, executed exclusively on a single controlled GPU (`cuda:0`, NVIDIA GeForce RTX 4080 SUPER, Ada Lovelace `sm_89`).

## Archives & SHA-256 Integrity Checksums

| File | Size | Trials | Source Commit | Per-Trial `git_dirty` | SHA-256 |
| :--- | ---: | ---: | :---: | :---: | :--- |
| `runs.jsonl.gz` | 3.6 MB | 930 | `4c1c4b1` | `true` (see note below) | `9290cdc0057a1bdd91974f097019f90e017f4103b10d8e5fd5b1145f7ee10e0b` |
| `runs_v2_1_supplement.jsonl.gz` | 815 KB | 160 | `db2e8f1` | **`false` (160/160 clean)** | `e8bc70dd29778a95fd50951ffdb48fdd570123b84beed283deb2805503291219` |
| `manifest.json` | 531 B | — | `4c1c4b1` | `false` at start | — |
| `manifest_v2_1_supplement.json` | 571 B | — | `db2e8f1` | `false` at start & throughout | — |
| `aggregated_summary.json` | ~650 KB | 1,090 | — | — | Precomputed Wilson CIs, IQMs, KM medians, primary & all-pairs Fisher tests, Mann-Whitney U tests, and v2.1 supplement summaries |
| `symbolic_verification.json` | 2.4 KB | — | `4c1c4b1` | — | 4/4 SymPy analytical identity & implementation-consistency checks |
| `gpu_scaling.json` | ~2 KB | — | `14d7d0c` | — | Warmup + 3-rep median/IQR scaling (`cpu`, `cuda:0`) + single-event `cuda:1` warmup quarantine |
| `diagnostics/empowerment_diag.json` | ~2 KB | 5 | `db2e8f1` | `false` | Archived 5-seed `variational_empowerment` doorway-avoidance diagnostic (`experiments/diag_empowerment.py`) |
| `diagnostics/cuda1_repro.json` | ~1 KB | 15 | `db2e8f1` | `false` | Archived 5-trial × 3-device (`cpu`, `cuda:0`, `cuda:1`) hardware check (`experiments/repro_cuda1.py`) |

> **Provenance Note on `git_dirty: true` in `runs.jsonl.gz` (`4c1c4b1`):**
> `manifest.json` verified `git_dirty: false` at commit `4c1c4b1` immediately before launching workers. However, at `4c1c4b1`, `get_git_provenance()` ran `git status --porcelain` across the entire repo (including output files), so overwriting tracked `results/symbolic_verification.json` and creating `results/runs.jsonl` caused every worker trial in `runs.jsonl.gz` to stamp `git_dirty: true` (`git_diff_hash = d62fc0130d2e`). In v2.1 (`db2e8f1`), `get_git_provenance()` restricts dirtiness checks and content diff hashing strictly to tracked source paths (`src`, `tests`, `experiments`, `pyproject.toml`, `requirements.lock`), yielding **160/160 `git_dirty: false`** trials in `runs_v2_1_supplement.jsonl.gz`.
>
> **Withdrawal Note on `probe_procedural` inside `runs.jsonl.gz` (`4c1c4b1`):**
> The 50 `probe_procedural|*` records in `runs.jsonl.gz` suffered from a train/eval/probe `layout_seed` mismatch and are superseded by the 50 `v21_procedural|*` records in `runs_v2_1_supplement.jsonl.gz` (`db2e8f1`).

## Verify Integrity & Re-Render All Figures

```bash
sha256sum results/runs.jsonl.gz results/runs_v2_1_supplement.jsonl.gz
.venv/bin/python experiments/generate_diagrams.py
```
