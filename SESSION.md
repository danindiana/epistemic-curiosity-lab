# Session Record: Epistemic Curiosity Lab (`artificial-curiosity_calisota_1798567832_20261229`)

## Session Metadata

- **Workspace:** `/home/smduck/Documents/agy_sessions/artificial-curiosity_calisota_1798567832_20261229`
- **Public Repository:** `https://github.com/danindiana/epistemic-curiosity-lab`
- **Host:** `calisota` (Linux, Python 3.12.3, PyTorch `2.11.0+cu128`)
- **Active Scientific Compute Device:** `cuda:0` — NVIDIA GeForce RTX 4080 SUPER (16 GiB, Ada Lovelace `sm_89`, **1,090/1,090 trials with 0 errors**)
- **Quarantined Device:** `cuda:1` — NVIDIA GeForce RTX 5070 (12 GiB, Blackwell `sm_120`; intermittent runtime corruption under sustained RL workloads, single-event wall assert during scaling warmup, passed 5/5 short runs in `repro_cuda1.py`)
- **Knowledge Graph:** PaperGraph Intelligence Service (PGIS) MCP server (`papergraph` v0.4.0 on `worlock`, `55,085` papers)

---

## Narrative Arc: v1 Prototype → Round-1 Audit (v2) → Round-2 Audit (v2.1)

### Phase A — v1 Discovery, Prototype, and Initial Publication (`89559d2`)
- Connected `papergraph` v0.4.0 MCP plugin on `calisota` to `worlock`, queried PGIS on artificial curiosity mechanisms, built `CurioMazeGPU` + 9 curiosity modules + dual-head PPO + SymPy checks, ran initial dual-GPU benchmark, and pushed `89559d2`.

### Phase B — Round-1 External Audit & v2 Remediation (`recommendations.md` → `4c1c4b1`, `14d7d0c`)
- Fixed the `0.71×` Fisher-Rao formula bug, caught & eliminated a `+0.362` GEHC white-noise autoencoding leak via 25% prior-zero dropout + `z = 0` scoring, separated `noveld_simhash` and `oracle_count` from `noveld_oracle`, separated `gehc_no_gamma_true_removal` from `gehc_progress_to_raw_error`, expanded tests to 27, ran **930 single-GPU trials** on `cuda:0` (`runs.jsonl.gz`), and published `14d7d0c`.

### Phase C — Round-2 External Audit & v2.1 Hardening (`recommendations2.md` → `db2e8f1`, HEAD)
A second rigorous review ([recommendations2.md](recommendations2.md)) verified our v2 fixes and uncovered subtle new bugs and overstatements:
1. **Procedural `layout_seed` & probe bug:** Train, eval, and probe instances drew different mazes in `4c1c4b1`. Fixed in `db2e8f1` with dedicated `layout_seed`, Chebyshev $\ge 3$ TV candidates, 100% asserted probe triggers, explicit OOD eval, and a 50-trial rerun showing in-distribution procedural performance matches fixed-map performance (`ensemble` 6/10, `gehc` 5/10).
2. **Fixed-horizon eval bug:** `ignore_goal_termination` was a no-op in `4c1c4b1`. Fixed in `db2e8f1` via `EnvConfig.terminate_on_goal = False` (unit tested) and disclosed transparently for `4c1c4b1`.
3. **Provenance & runner hygiene:** Restricted `get_git_provenance()` to tracked source paths with content diff hashing (**160/160 `git_dirty = false`** in `runs_v2_1_supplement.jsonl.gz`), added SHA+config resume guard and true dead-worker re-queue.
4. **Restored slow oscillators (`P = 512, 1024`, $\ge 3$ cycles each):** Caught catastrophic oscillator lock-in for BOTH `gamma_progress` (`95%–99%`) and `gehc` (`73%–98%`, `0/5` solves) while `noveld_simhash` solved `4/5` at `P = 1024`.
5. **Fairer observation-only NovelD & living-bonus control:** Added `noveld_learned_hash` (ICM inverse-dynamics SimHash: rescued `persistive_noise` `0/10 → 5/10`) and `constant_bonus` (`0/10` ATV, `1/10` Persistive — ruling out a pure constant bonus for `gehc_no_gamma_true_removal`).
6. **Claims & statistics rigor:** Corrected "lowest across every regime" to "2 of 3 regimes" (ICM beats GEHC on `persistive_noise`, $p_{\text{bh}} = 0.0096$), labelled all 12 GEHC ablations as exploratory/non-significant, reported all 3 probe metrics (`preorder`/`clamp` do not induce TV lock-in), added Mann-Whitney U, Kaplan-Meier median, primary 12-contrast Fisher family, committed diagnostic scripts (`results/diagnostics/`), expanded tests to **31/31**, regenerated figures, and pushed to `origin/main`.
