# Session Record: Epistemic Curiosity Lab (`artificial-curiosity_calisota_1798567832_20261229`)

## Session Metadata

- **Workspace:** `/home/smduck/Documents/agy_sessions/artificial-curiosity_calisota_1798567832_20261229`
- **Public Repository:** `https://github.com/danindiana/epistemic-curiosity-lab`
- **Host:** `calisota` (Linux, Python 3.12.3, PyTorch `2.11.0+cu128`, pinned `cpu_threads = 2` with caller restore)
- **Scientific Compute Device:** `cuda:0` — NVIDIA GeForce RTX 4080 SUPER (16 GiB, Ada Lovelace `sm_89`, **2,075/2,075 campaign trials with 0 errors**)
- **Knowledge Graph:** PaperGraph Intelligence Service (PGIS) MCP server (`papergraph` v0.4.0 on `worlock`, `55,085` papers)

---

## Full Seven-Round Scientific Arc (v1 → v2 → v2.1 → v2.2 → v2.3 → v2.4)

1. **v1 (`89559d2`):** Configured PGIS MCP on `calisota`, surveyed artificial curiosity literature, built `CurioMazeGPU` + 9 curiosity modules + dual-head PPO + SymPy checks, ran initial dual-GPU benchmark.
2. **Round 1 → v2 (`recommendations.md` → `4c1c4b1`, `14d7d0c`, 930 trials):** Fixed `0.71×` Fisher-Rao bug, eliminated GEHC white-noise autoencoding bias, added `noveld_simhash` & `oracle_count`, isolated single-GPU `cuda:0`, added Wilson/IQM/Holm stats, expanded to 27 tests.
3. **Round 2 → v2.1 (`recommendations2.md` → `db2e8f1`, `1318ef3`, 160 trials):** Fixed procedural `layout_seed`/probe parity, source-only provenance (`git_dirty = false`), worker re-queue, `noveld_learned_hash`, `constant_bonus`, slow oscillators (`512`, `1024`), archived diagnostics, 31 tests.
4. **Round 3 → v2.2 (`recommendations3.md` → `2e2c832`, `7d0731c`, 315 trials):** Pinned `cpu_threads = 2`, added goal-free eval, doorway-free TV zones, slow-EMA learned hash, `shuffled_gehc_geo`, `separate_int_critic`, budget-matched 192-update oscillator sweep, 33 tests.
5. **Rounds 4 & 5 → v2.3 (`recommendations4.md`, `recommendations5.md` → `f65ea5b`, `7dc1558`, 580 trials):** Withdrew refuted v2.2 shared-trunk interference claim, added decoupled `init_seed`, caller thread restore, `int_scaler_std` logging, `goal_enabled = False` training, and ran **220 truly reset-free RF trials** (`train_goals = 0`) + **360 in-repo pre-registered confirmatory trials** ($N = 30$/cell, 10 contrasts).
6. **Rounds 6 & 7 → v2.4 (`recommendations6.md`, `recommendations7.md` → `b66e336`, HEAD, 90 trials):**
   - Fixed `fork_rng` to isolate BOTH CPU and CUDA RNG (`devices=[cuda_dev]`, unit-tested bit-identical in 34/34 tests), corrected `GEHCModule` docstrings (unclamped signed `r_prog` + narrow empowerment gate note), and added per-update on-policy `tv_trig_raw_int_mean` / `nontv_raw_int_mean` logging.
   - Executed the **90-trial in-repo pre-registered same-commit mechanistic Action-TV study** (`b66e336`, $N = 30$/arm across `gehc_full`, `gehc_geodesic_only`, `shuffled_gehc_geo`, `90/90 git_dirty = false`): unstratified primary MW-U on `tail_p_interact_given_tv` was directional but **null at $\alpha = 0.05$** (`3.80%` / `4.99%` vs. `9.20%`, $p_{\text{holm}} = 0.204, 0.252$) due to slight solve-rate differences (`13/30`, `12/30` vs. `16/30`), while exploratory solve-stratified rank-perm ($p = 0.0011 / 0.0022$, post-treatment caveat) and direct on-policy reward logs (`gehc_full` tail TV `-0.0240` vs. non-TV `+0.0210`; `gehc_geodesic_only` `+0.00622` vs. `+0.00864`; `shuffled_gehc_geo` `+0.00725` vs. `+0.00817`) expose both mechanisms directly.
   - Updated all documentation with every Round-6 and Round-7 calibration (`INTERACT` suppression with dwell unchanged, exact concordance `0.717` vs `0.728`, Table 1 dwell/trigger/failure-split columns, ICM scope on ATV, `constant_bonus` unidentified, in-repo pre-registration timestamps & family structure).
