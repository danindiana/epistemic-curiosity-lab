# Session Record: Epistemic Curiosity Lab (`artificial-curiosity_calisota_1798567832_20261229`)

## Session Metadata

- **Workspace:** `/home/smduck/Documents/agy_sessions/artificial-curiosity_calisota_1798567832_20261229`
- **Public Repository:** `https://github.com/danindiana/epistemic-curiosity-lab`
- **Host:** `calisota` (Linux, Python 3.12.3, PyTorch `2.11.0+cu128`, pinned `cpu_threads = 2` with caller restore)
- **Scientific Compute Device:** `cuda:0` — NVIDIA GeForce RTX 4080 SUPER (16 GiB, Ada Lovelace `sm_89`, **1,985/1,985 campaign trials with 0 errors**)
- **Knowledge Graph:** PaperGraph Intelligence Service (PGIS) MCP server (`papergraph` v0.4.0 on `worlock`, `55,085` papers)

---

## Full Five-Round Scientific Arc (v1 → v2 → v2.1 → v2.2 → v2.3)

1. **v1 (`89559d2`):** Configured PGIS MCP on `calisota`, surveyed artificial curiosity literature, built `CurioMazeGPU` + 9 curiosity modules + dual-head PPO + SymPy checks, ran initial dual-GPU benchmark.
2. **Round 1 → v2 (`recommendations.md` → `4c1c4b1`, `14d7d0c`, 930 trials):** Fixed `0.71×` Fisher-Rao bug, eliminated GEHC white-noise autoencoding bias, added `noveld_simhash` & `oracle_count`, isolated single-GPU `cuda:0`, added Wilson/IQM/Holm stats, expanded to 27 tests.
3. **Round 2 → v2.1 (`recommendations2.md` → `db2e8f1`, `1318ef3`, 160 trials):** Fixed procedural `layout_seed`/probe parity, source-only provenance (`git_dirty = false`), worker re-queue, `noveld_learned_hash`, `constant_bonus`, slow oscillators (`512`, `1024`), archived diagnostics, 31 tests.
4. **Round 3 → v2.2 (`recommendations3.md` → `2e2c832`, `7d0731c`, 315 trials):** Pinned `cpu_threads = 2`, added goal-free eval, doorway-free TV zones, slow-EMA learned hash, `shuffled_gehc_geo`, `separate_int_critic`, budget-matched 192-update oscillator sweep, 33 tests.
5. **Rounds 4 & 5 → v2.3 (`recommendations4.md`, `recommendations5.md` → `f65ea5b`, HEAD, 580 trials):**
   - Acted on Round 5's sham-control proof that v2.2's separate-critic jump was an initialization-RNG artifact: refactored `DualHeadActorCritic` for architecture-invariant initialization + decoupled `init_seed`, restored caller `cpu_threads`, logged `int_scaler_std`, added `goal_enabled = False` during *training* (eliminating the Round-4 oracle goal-reset reward), expanded to **34/34 tests**, and **pre-registered 10 confirmatory contrasts** in `campaign.py` *before* running data.
   - Executed **580 clean trials** (`580/580 git_dirty = false`, `cpu_threads = 2`): **220 truly reset-free reward-free trials** (`train_goals = 0` across all 11 methods, restoring `oracle_count*`/`noveld_oracle*` to `63–75%` true upper bounds) + **360 fresh-seed multi-init confirmatory trials** (`15` fresh seeds `100..114` × `2` init streams = $N = 30$/cell), establishing clean Holm-significant findings: `noveld_simhash` collapses vs. `noveld_oracle*` ($p_{\text{holm}} < 10^{-5}$), `gehc` actively suppresses Action-TV interaction below `no_curiosity` ($p_{\text{holm}} = 0.00055$) yet fails to beat `no_curiosity` on solve rate and loses decisively to `ensemble_disagreement` ($p_{\text{holm}} \le 0.0015$) and `icm` on ATV ($p_{\text{holm}} = 0.0123$).
