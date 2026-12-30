# Session Record: Epistemic Curiosity Lab (`artificial-curiosity_calisota_1798567832_20261229`)

## Session Metadata

- **Workspace:** `/home/smduck/Documents/agy_sessions/artificial-curiosity_calisota_1798567832_20261229`
- **Public Repository:** `https://github.com/danindiana/epistemic-curiosity-lab`
- **Host:** `calisota` (Linux, Python 3.12.3, PyTorch `2.11.0+cu128`, pinned `cpu_threads = 2`)
- **Scientific Compute Device:** `cuda:0` — NVIDIA GeForce RTX 4080 SUPER (16 GiB, Ada Lovelace `sm_89`, **1,405/1,405 trials with 0 errors**)
- **Secondary Device:** `cuda:1` — NVIDIA GeForce RTX 5070 (12 GiB, Blackwell `sm_120`; excluded from scientific campaigns for cross-architecture FP consistency & intermittent sustained-load faults, though short exact `B=32` reproducer passed 25/25 in `repro_cuda1.py`)
- **Knowledge Graph:** PaperGraph Intelligence Service (PGIS) MCP server (`papergraph` v0.4.0 on `worlock`, `55,085` papers)

---

## Narrative Arc: v1 Prototype → Round-1 Audit (v2) → Round-2 Audit (v2.1) → Round-3 Audit (v2.2)

1. **v1 (`89559d2`):** Configured PGIS MCP on `calisota`, surveyed curiosity literature, built `CurioMazeGPU` + 9 curiosity modules + dual-head PPO + SymPy checks, ran initial dual-GPU benchmark.
2. **Round-1 Audit & v2 (`recommendations.md` → `4c1c4b1`, `14d7d0c`):** Fixed `0.71×` Fisher-Rao bug, eliminated GEHC white-noise autoencoding bias via 25% prior-zero dropout + `z = 0` scoring, added `noveld_simhash` & `oracle_count`, separated `gehc_no_gamma_true_removal` from `raw_error`, expanded tests to 27, ran **930 single-GPU trials** on `cuda:0`.
3. **Round-2 Audit & v2.1 (`recommendations2.md` → `db2e8f1`, `1318ef3`):** Fixed procedural `layout_seed` & probe trigger parity, implemented source-only content-hashed provenance + SHA/config resume + dead-worker re-queue, added `noveld_learned_hash` and `constant_bonus`, restored slow multi-cycle oscillators (`512`, `1024`), archived committed diagnostics, expanded tests to 31, ran **160 clean trials** (`160/160 git_dirty = false`).
4. **Round-3 Audit & v2.2 (`recommendations3.md` → `2e2c832`, HEAD):**
   - Pinned `cpu_threads = 2` directly inside `run_experiment()` and stamped it into every `summary` (eliminating worker vs. standalone thread-count divergence).
   - Added true **goal-free exploration eval (`EnvConfig.goal_enabled = False`)** and re-ran ALL 11 methods in reward-free mode on the identical metric (220 trials), eliminating cross-version coverage comparisons.
   - Hardened procedural TV candidates to exclude `(1,1)`, row 1, and all 4 doorways; added slow-EMA encoder `inv_enc_ema` to `NovelDLearnedHashModule`.
   - Added `shuffled_gehc_geo` (4/10 ATV, 4/10 Persistive — ruling out geodesic-only superiority over state-independent magnitude-matched noise) and `separate_int_critic = True` — discovering that **decoupling `V_int` lifts GEHC on `persistive_noise` from `2/10 → 7/10`** (`P(int|TV) = 3.3%`).
   - Ran a **budget-matched (192-update)** oscillator sweep across `P ∈ {128, 512, 1024}` confirming EMA lock-in (`0/5`, `95–98%` capture vs. `noveld_simhash` `4/5`) with zero budget confound.
   - Expanded tests to **33/33 PASS**, regenerated plots, corrected all Round-3 doc items, and pushed cleanly to `origin/main`.
