# Experimental Results Archive (`results/`)

Complete raw single-device experimental artifacts for **Epistemic Curiosity Lab (v2 – v2.5)** — **2,165 total trials** executed exclusively on `cuda:0` (NVIDIA GeForce RTX 4080 SUPER, Ada Lovelace `sm_89`, **0 worker errors**).

## Archives & SHA-256 Integrity Checksums

| File | Size | Trials | Commit SHA | Per-Trial `git_dirty` | `cpu_threads` | SHA-256 |
| :--- | ---: | ---: | :---: | :---: | :---: | :--- |
| `runs_v2_5_rf_mechanistic.jsonl.gz` | 1.1 MB | **90** | `c5ccb25` | **`false` (90/90)** | **`2` (pinned)** | `9bf7008f11ffb9b1e39b3ca83329268bbb7e69fbe9a29311444f1cdb5425c007` |
| `runs_v2_4_mechanistic.jsonl.gz` | 986 KB | **90** | `b66e336` | **`false` (90/90)** | **`2` (pinned)** | `c32acd4e7d71619f72610d3e8a841a387222659f4d7c00fff341dc5350f59ae2` |
| `runs_v2_3_confirmatory.jsonl.gz` | 3.7 MB | **580** | `f65ea5b` | **`false` (580/580)** | **`2` (pinned)** | `3ed4a746139c5fc097386c0ad7399f0e4511819de2ba2a0c4bd160ea8eb061aa` |
| `runs_v2_2_supplement.jsonl.gz` | 2.3 MB | 315 | `2e2c832` | **`false` (315/315)** | **`2` (pinned)** | `e954be26caca40ab560b1073423f6d5b578f2cb392cb2eebb4f26bf7b8ee93c5` |
| `runs_v2_1_supplement.jsonl.gz` | 796 KB | 160 | `db2e8f1` | **`false` (160/160)** | 2 (worker) | `e8bc70dd29778a95fd50951ffdb48fdd570123b84beed283deb2805503291219` |
| `runs.jsonl.gz` | 3.6 MB | 930 | `4c1c4b1` | `true` (output write) | 2 (worker) | `9290cdc0057a1bdd91974f097019f90e017f4103b10d8e5fd5b1145f7ee10e0b` |
| `manifest_v2_5_rf_mechanistic.json` | 554 B | — | `c5ccb25` | `false` | — | In-repo pre-registered v2.5 reward-free CRN mechanistic manifest |
| `manifest_v2_4_mechanistic.json` | 548 B | — | `b66e336` | `false` | — | In-repo pre-registered v2.4 sparse mechanistic ATV manifest |
| `manifest_v2_3_confirmatory.json` | 552 B | — | `f65ea5b` | `false` | — | In-repo pre-registered v2.3 confirmatory & reset-free RF manifest |
| `manifest_v2_2_supplement.json` | 563 B | — | `2e2c832` | `false` | — | v2.2 supplement manifest |
| `manifest_v2_1_supplement.json` | 561 B | — | `db2e8f1` | `false` | — | v2.1 supplement manifest |
| `manifest.json` | 531 B | — | `4c1c4b1` | `false` at start | — | v2 base exploratory manifest |
| `aggregated_summary.json` | 838 KB | 2,165 | — | — | — | Full Wilson CIs, IQMs, KM medians, v2.3 confirmatory, unbiased v2.4, v2.5 RF CRN, & exploratory summaries |
| `diagnostics/init_and_scaler_diag.json` | ~5 KB | 30 | `f65ea5b` | `false` | `2` | Architecture-invariant critic & `constant_bonus` scaler-$\sigma$ diagnostic |
| `diagnostics/empowerment_diag.json` | ~2 KB | 5 | `2e2c832` | `false` | `2` | 5-seed `variational_empowerment` diagnostic |
| `diagnostics/cuda1_repro.json` | ~1 KB | 55 | `2e2c832` | `false` | `2` | Exact `B=32` 25-trial check on `cuda:0` & `cuda:1` |
| `symbolic_verification.json` | 2.4 KB | — | `4c1c4b1` | — | — | 4/4 SymPy identity & consistency checks |
| `gpu_scaling.json` | ~2 KB | — | `14d7d0c` | — | — | Warmup + 3-rep median/IQR scaling (`cpu`, `cuda:0`) + `cuda:1` single-event warmup quarantine |

## Verify All Checksums & Re-Render Diagrams

```bash
sha256sum results/runs*.jsonl.gz
CUDA_VISIBLE_DEVICES=0 .venv/bin/python experiments/generate_diagrams.py
```
