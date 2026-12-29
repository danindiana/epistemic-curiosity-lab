# Experimental Results Archive (`results/`)

This directory contains the complete, raw, single-device experimental artifacts for **Epistemic Curiosity Lab v2**, executed end-to-end on a single controlled GPU (`cuda:0`, NVIDIA GeForce RTX 4080 SUPER, Ada Lovelace `sm_89`) from a clean git commit (`git_dirty = false`).

## Files & SHA-256 Integrity Checksums

| File | Size | Description | SHA-256 |
| :--- | ---: | :--- | :--- |
| `runs.jsonl.gz` | 3.6 MB | Complete gzip-compressed raw trial log (**930 trials**, 0 worker errors, 1 line per trial) | `9290cdc0057a1bdd91974f097019f90e017f4103b10d8e5fd5b1145f7ee10e0b` |
| `manifest.json` | 531 B | Exact code commit SHA (`4c1c4b115541a5f201c4d98715beeac8761db0d3`), hardware device, seeds, and raw/gzip checksums | — |
| `aggregated_summary.json` | ~500 KB | Precomputed Wilson 95% CIs, rliable IQMs with bootstrap 95% CIs, and all-pairs Fisher exact tests with Holm-Bonferroni & Benjamini-Hochberg FDR adjustments | — |
| `symbolic_verification.json` | 2.4 KB | Outputs of the 4 SymPy analytical identity & implementation-consistency checks | — |
| `gpu_scaling.json` | ~2 KB | Warmup + 3-repetition median/IQR throughput benchmarks across CPU & `cuda:0`, plus documented runtime quarantine of `cuda:1` (RTX 5070 `sm_120`) | — |

To verify archive integrity and re-aggregate or re-render all 7 figures from scratch:

```bash
sha256sum results/runs.jsonl.gz
# Expected: 9290cdc0057a1bdd91974f097019f90e017f4103b10d8e5fd5b1145f7ee10e0b

.venv/bin/python experiments/generate_diagrams.py
```

## Raw Trial Record Schema (`runs.jsonl.gz`)

Each newline-delimited JSON object in `runs.jsonl.gz` corresponds to one completed RL trial (`ok: true`) with:

- `tag`: Unique structured identifier (`main|...`, `rewardfree|...`, `abl|...`, `probe_preorder|...`, `probe_clamp|...`, `probe_gamma|...`, `probe_beta|...`, `probe_osc|...`, `probe_procedural|...`).
- `device`, `worker_id`, `wall_s`: Exact execution device (`cuda:0`), worker index (`0`–`3`), and wall-clock duration.
- `config`: Full serialized `PPOConfig` dataclass (`method`, `regime`, `seed`, `num_envs=128`, `rollout_steps=64`, `num_updates`, `ext_coef`, `int_coef`, `randomize_layout`, `oscillator_period`, `mech_overrides`).
- `summary`: Trial-level summary metrics including:
  - Provenance: `git_sha`, `git_dirty`, `git_diff_hash`, `torch_version`, `cuda_version`, `trainable_params`.
  - Held-out evaluation (64 eval episodes, fixed-horizon 200-step non-terminating probe): `eval_greedy_success_rate`, `eval_stoch_success_rate`, `eval_fixed_horizon_coverage`, `eval_visitation_entropy_nats`.
  - Behavioral TV capture & training dynamics: `tail_p_interact_given_tv` (`P(INTERACT | TV zone)` vs. 20% uniform baseline), `tail_tv_dwell_rate`, `tail_tv_int_share`, `steps_to_first_solve`, `solved_during_training`, `total_full_goals`.
  - Off-policy probe diagnostic: `epistemic_auroc` (verified `{0,1}` labels, bounded `[0, 1]`).
- `history`: Per-update compact trajectory (`update`, `total_steps`, `mean_env_coverage`, `episodic_coverage`, `tv_trigger_rate`, `tv_dwell_rate`, `p_interact_given_tv`, `tv_int_share`, `total_full_goals`, `epistemic_auroc`, `policy_entropy`, plus GEHC internal diagnostics `gehc_beta`, `gehc_kl_mean`, `gehc_prog_mean`, `gehc_fisher_rao_mean`, `gehc_emp_gate_mean`).
