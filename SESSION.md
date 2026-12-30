# Session Record: Epistemic Curiosity Lab (`artificial-curiosity_calisota_1798567832_20261229`)

## Session Metadata

- **Workspace:** `/home/smduck/Documents/agy_sessions/artificial-curiosity_calisota_1798567832_20261229`
- **Public Repository:** `https://github.com/danindiana/epistemic-curiosity-lab`
- **Host:** `calisota` (Linux, Python 3.12.3, PyTorch `2.11.0+cu128`, pinned `cpu_threads = 2` with caller restore)
- **Scientific Compute Device:** `cuda:0` — NVIDIA GeForce RTX 4080 SUPER (16 GiB, Ada Lovelace `sm_89`, **2,165/2,165 campaign trials with 0 errors**)
- **Knowledge Graph:** PaperGraph Intelligence Service (PGIS) MCP server (`papergraph` v0.4.0 on `worlock`, `55,085` papers)

---

## Full Eight-Round Scientific Arc (v1 → v2 → v2.1 → v2.2 → v2.3 → v2.4 → v2.5)

1. **v1 (`89559d2`):** Configured PGIS MCP on `calisota`, surveyed artificial curiosity literature, built `CurioMazeGPU` + 9 curiosity modules + dual-head PPO + SymPy checks, ran initial dual-GPU benchmark.
2. **Round 1 → v2 (`recommendations.md` → `4c1c4b1`, `14d7d0c`, 930 trials):** Fixed `0.71×` Fisher-Rao bug, eliminated GEHC white-noise autoencoding bias, added `noveld_simhash` & `oracle_count`, isolated single-GPU `cuda:0`, added Wilson/IQM/Holm stats, expanded to 27 tests.
3. **Round 2 → v2.1 (`recommendations2.md` → `db2e8f1`, `1318ef3`, 160 trials):** Fixed procedural `layout_seed`/probe parity, source-only provenance (`git_dirty = false`), worker re-queue, `noveld_learned_hash`, `constant_bonus`, slow oscillators (`512`, `1024`), archived diagnostics, 31 tests.
4. **Round 3 → v2.2 (`recommendations3.md` → `2e2c832`, `7d0731c`, 315 trials):** Pinned `cpu_threads = 2`, added goal-free eval, doorway-free TV zones, slow-EMA learned hash, `shuffled_gehc_geo`, `separate_int_critic`, budget-matched 192-update oscillator sweep, 33 tests.
5. **Rounds 4 & 5 → v2.3 (`recommendations4.md`, `recommendations5.md` → `f65ea5b`, `7dc1558`, 580 trials):** Withdrew refuted v2.2 shared-trunk interference claim, added decoupled `init_seed`, caller thread restore, `int_scaler_std` logging, `goal_enabled = False` training, and ran **220 truly reset-free RF trials** (`train_goals = 0`) + **360 in-repo pre-registered confirmatory trials** ($N = 30$/cell, 10 contrasts).
6. **Rounds 6 & 7 → v2.4 (`recommendations6.md`, `recommendations7.md` → `b66e336`, `87baf6b`, 90 trials):** Fixed `fork_rng` CUDA RNG isolation (`devices=[cuda_dev]`), corrected `GEHCModule` docstrings, added TV reward logging, and ran the **90-trial sparse-reward mechanistic Action-TV study** (pre-registered unstratified primary MW-U was null: $p_{\text{holm}} = 0.252 / 0.204$).
7. **Round 8 → v2.5 (`recommendations8.md` → `c5ccb25`, HEAD, 90 trials):**
   - Fixed the zero-filled TV-reward telemetry bias (`None` on zero-trigger updates + exact sum/count pooling; recomputed v2.4 telemetry cleanly from `history`, confirming geodesic TV penalty is early-only `u1–10` ratio `0.863`, no tail gap `1.012`), passed explicit `device` into `DualHeadActorCritic`, added the outer `run_experiment` `init_seed` CUDA-fork test and golden-archive regression test (**36/36 passing**), and documented per-archive bitwise reproduction commits.
   - Executed the **90-trial in-repo pre-registered reward-free CRN mechanistic Action-TV study** (`c5ccb25`, 30 CRN-matched pairs, `goal_enabled = False`, 0 training goals, paired Wilcoxon across 3 contrasts): **decisively confirmed the state-dependent Fisher-Rao geodesic mechanism** (`gehc_geodesic_only` `4.93%` vs. `shuffled_gehc_geo` `20.93%`, `29/30` pairs, **$p_{\text{holm}} = 1.14 \times 10^{-5}$**; `gehc_full` `9.21%` vs. `shuffled_gehc_geo`, `24/30` pairs, **$p_{\text{holm}} = 6.91 \times 10^{-5}$**; `gehc_geodesic_only` < `gehc_full`, $p_{\text{holm}} = 0.00104$), while simultaneously exposing its exploration cost (`shuffled_gehc_geo` `26.3%` IQM > `gehc_geodesic_only` `19.8%`, $p_{\text{holm}} = 0.00152$).
