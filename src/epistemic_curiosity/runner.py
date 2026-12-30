"""Crash-safe, resumable, single-device JSONL experiment runner and GPU benchmark harness.

Implements all engineering & experimental-integrity recommendations (R1.1, R1.2, R1.7,
R2.7, R6.1–R6.8):
  - Single-device default (cuda:0 RTX 4080 SUPER) with explicit --workers CLI flag,
    eliminating cross-GPU floating-point divergence and cuda:1 memory corruption.
  - Incremental JSONL persistence (results/runs.jsonl) with automatic resume.
  - Worker health monitoring (queue timeout + is_alive() + automatic task re-queue).
  - Full config saved even on worker failures (zero tag-reconstruction drift).
  - Retains GEHC internal diagnostics (beta, kl, prog, fisher_rao, emp_gate) in history.
  - Clean git-tree guard (blocks dirty runs unless --allow-dirty is explicitly set).
  - GPU scaling benchmark with warmup run + 3-repetition median/IQR.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import multiprocessing as mp
import pathlib
import queue
import shutil
import time
from dataclasses import asdict
from typing import Any

import numpy as np
import torch

from epistemic_curiosity.campaign import (
    BETA_SWEEP_VALUES,
    CONFIRMATORY_ENV_SEEDS,
    CONFIRMATORY_INIT_SEEDS,
    CONFIRMATORY_METHODS,
    CONFIRMATORY_REGIMES,
    GAMMA_SWEEP_VALUES,
    GEHC_ABLATION_VARIANTS,
    HPO_METHODS,
    HPO_TUNE_SEEDS,
    MECHANISTIC_ARMS,
    MECHANISTIC_ENV_SEEDS,
    MECHANISTIC_INIT_SEEDS,
    MECHANISTIC_REGIME,
    NINE_ROOM_ENV_SEEDS,
    NINE_ROOM_INIT_SEEDS,
    NINE_ROOM_REGIMES,
    NINE_ROOM_UPDATES,
    OSCILLATOR_PERIODS,
    PRIMARY_METHODS,
    PRIMARY_REGIMES,
    REWARD_FREE_REGIMES,
    RF_MECHANISTIC_ARMS,
    RF_MECHANISTIC_ENV_SEEDS,
    RF_MECHANISTIC_INIT_SEEDS,
    RF_MECHANISTIC_REGIME,
    TUNED_ENV_SEEDS,
    TUNED_INIT_SEEDS,
    hpo_candidate_configs,
    select_hpo_config,
)
from epistemic_curiosity.ppo import PPOConfig, get_git_provenance, run_experiment
from epistemic_curiosity.symbolic_verify import run_all_symbolic_checks

COMPACT_HISTORY_KEYS: tuple[str, ...] = (
    "update",
    "total_steps",
    "mean_env_coverage",
    "episodic_coverage",
    "tv_trigger_rate",
    "tv_dwell_rate",
    "p_interact_given_tv",
    "tv_int_share",
    "tv_signed_int_share",
    "tv_trig_count",
    "tv_trig_raw_int_sum",
    "tv_trig_raw_int_mean",
    "nontv_count",
    "nontv_raw_int_sum",
    "nontv_raw_int_mean",
    "total_full_goals",
    "epistemic_auroc",
    "policy_entropy",
    "v_loss_ext",
    "v_loss_int",
    "int_scaler_std",
    "int_scaled_abs_mean",
    "gehc_beta",
    "gehc_kl_mean",
    "gehc_prog_mean",
    "gehc_fisher_rao_mean",
    "gehc_emp_gate_mean",
)


def _config_hash(cfg_dict: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(cfg_dict, sort_keys=True).encode()).hexdigest()[:16]


def _worker_loop(
    worker_id: int,
    device: str,
    task_queue: mp.Queue,
    result_queue: mp.Queue,
) -> None:
    torch.set_num_threads(2)
    if device.startswith("cuda"):
        torch.cuda.set_device(torch.device(device))
    while True:
        item = task_queue.get()
        if item is None:
            break
        tag, cfg_dict = item
        result_queue.put({"kind": "started", "worker_id": worker_id, "tag": tag})
        cfg = PPOConfig(**cfg_dict)
        t0 = time.perf_counter()
        try:
            out = run_experiment(cfg, device=device)
            compact_hist = [
                {k: h[k] for k in COMPACT_HISTORY_KEYS if k in h}
                for h in out["history"]
            ]
            result_queue.put(
                {
                    "kind": "result",
                    "ok": True,
                    "tag": tag,
                    "worker_id": worker_id,
                    "device": device,
                    "config": out["config"],
                    "config_sha": _config_hash(cfg_dict),
                    "summary": out["summary"],
                    "history": compact_hist,
                    "wall_s": time.perf_counter() - t0,
                }
            )
        except Exception as exc:  # noqa: BLE001 — worker boundary captures runtime failures
            result_queue.put(
                {
                    "kind": "result",
                    "ok": False,
                    "tag": tag,
                    "worker_id": worker_id,
                    "device": device,
                    "config": cfg_dict,  # Always store full config on failure (R6.5)
                    "config_sha": _config_hash(cfg_dict),
                    "error": repr(exc),
                }
            )


def run_batch_jsonl(
    tasks: list[tuple[str, PPOConfig]],
    jsonl_path: pathlib.Path,
    device: str = "cuda:0",
    workers: int = 3,
    progress_label: str = "campaign",
    poll_timeout_s: float = 180.0,
    allow_mixed_sha: bool = False,
) -> list[dict[str, Any]]:
    """Run tasks on a single controlled device with SHA/config-guarded resume & worker re-queue (R2-14.1, R2-14.2)."""
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    expected_git = get_git_provenance()
    completed: dict[tuple[str, str], dict[str, Any]] = {}
    if jsonl_path.exists():
        for line in jsonl_path.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if not rec.get("ok"):
                continue
            rec_sha = rec.get("summary", {}).get("git_sha")
            if not allow_mixed_sha and rec_sha and rec_sha != expected_git["git_sha"]:
                raise RuntimeError(
                    f"Refusing to resume {jsonl_path.name} across mismatched git SHA "
                    f"({rec_sha} vs {expected_git['git_sha']}); pass allow_mixed_sha=True to override."
                )
            c_sha = rec.get("config_sha") or _config_hash(rec.get("config", {}))
            completed[(rec["tag"], c_sha)] = rec

    task_keys = [(tag, cfg, _config_hash(asdict(cfg))) for tag, cfg in tasks]
    pending = [(tag, cfg, c_sha) for tag, cfg, c_sha in task_keys if (tag, c_sha) not in completed]
    if not pending:
        print(f"[{progress_label}] All {len(tasks)} tasks already present in {jsonl_path.name}; skipping.", flush=True)
        return [completed[(tag, c_sha)] for tag, _, c_sha in task_keys]

    print(
        f"[{progress_label}] Launching {len(pending)}/{len(tasks)} tasks on {device} "
        f"({workers} workers; {len(tasks) - len(pending)} resumed)...",
        flush=True,
    )

    ctx = mp.get_context("spawn")
    task_q: mp.Queue = ctx.Queue()
    res_q: mp.Queue = ctx.Queue()

    pending_map: dict[str, dict[str, Any]] = {tag: asdict(cfg) for tag, cfg, _ in pending}
    for tag, cfg_d in pending_map.items():
        task_q.put((tag, cfg_d))

    procs: dict[int, mp.Process] = {}
    in_flight: dict[int, str] = {}
    next_wid = 0

    def _spawn_worker() -> None:
        nonlocal next_wid
        wid = next_wid
        next_wid += 1
        p = ctx.Process(target=_worker_loop, args=(wid, device, task_q, res_q))
        p.start()
        procs[wid] = p

    for _ in range(workers):
        _spawn_worker()

    n_pending = len(pending)
    done_now = 0
    errors = 0
    t0 = time.perf_counter()
    with jsonl_path.open("a", encoding="utf-8") as fh:
        while done_now < n_pending:
            try:
                msg = res_q.get(timeout=min(poll_timeout_s, 30.0))
            except queue.Empty:
                # Re-queue any task whose worker died unexpectedly and respawn replacement (R2-14.2)
                dead_wids = [wid for wid, p in list(procs.items()) if not p.is_alive()]
                for wid in dead_wids:
                    procs.pop(wid, None)
                    lost_tag = in_flight.pop(wid, None)
                    if lost_tag is not None:
                        print(
                            f"[{progress_label}] Worker {wid} died mid-task; re-queuing {lost_tag}...",
                            flush=True,
                        )
                        task_q.put((lost_tag, pending_map[lost_tag]))
                    _spawn_worker()
                if not procs:
                    raise RuntimeError(
                        f"[{progress_label}] No live workers remaining ({done_now}/{n_pending} finished)."
                    ) from None
                continue

            if msg.get("kind") == "started":
                in_flight[msg["worker_id"]] = msg["tag"]
                continue

            res = {k: v for k, v in msg.items() if k != "kind"}
            in_flight.pop(res["worker_id"], None)
            if res["ok"]:
                s_meta = res["summary"]
                if not allow_mixed_sha and (
                    s_meta.get("git_sha") != expected_git["git_sha"]
                    or s_meta.get("git_dirty") != expected_git["git_dirty"]
                ):
                    raise RuntimeError(
                        f"Provenance drift detected during campaign on {res['tag']}: "
                        f"expected {expected_git}, got ({s_meta.get('git_sha')}, dirty={s_meta.get('git_dirty')})"
                    )
                completed[(res["tag"], res["config_sha"])] = res
            else:
                errors += 1
                print(f"[{progress_label}] ERROR {res['tag']}: {res['error']}", flush=True)

            fh.write(json.dumps(res) + "\n")
            fh.flush()
            done_now += 1

            if done_now % max(1, n_pending // 20) == 0 or done_now == n_pending:
                elapsed = time.perf_counter() - t0
                rate = done_now / max(elapsed, 1e-6)
                eta = (n_pending - done_now) / max(rate, 1e-6)
                if res["ok"]:
                    s = res["summary"]
                    print(
                        f"[{progress_label}] {done_now}/{n_pending} ({100.0 * done_now / n_pending:5.1f}%) | "
                        f"{res['tag']} -> greedy={s['eval_greedy_success_rate']:.2f} "
                        f"fh_cov={s['eval_fixed_horizon_coverage']:.3f} "
                        f"p_int_tv={s['tail_p_interact_given_tv']:.3f} | "
                        f"elapsed={elapsed:.1f}s eta={eta:.1f}s",
                        flush=True,
                    )

    for _ in range(len(procs) + 2):
        task_q.put(None)
    for p in procs.values():
        p.join(timeout=15)
        if p.is_alive():
            p.terminate()

    if errors > 0:
        raise RuntimeError(f"[{progress_label}] Completed with {errors} worker errors.")
    return [completed[(tag, c_sha)] for tag, _, c_sha in task_keys]


def build_v2_campaign_tasks(seeds: int = 10, num_updates: int = 55) -> list[tuple[str, PPOConfig]]:
    """Construct the clean, single-device v2 experimental campaign (~685 high-power trials)."""
    tasks: list[tuple[str, PPOConfig]] = []
    seed_list = list(range(seeds))

    # 1. Primary Sparse-Reward Matrix: 10 methods (incl. noveld_simhash & oracle_count) x 4 regimes x 10 seeds = 400
    for regime in PRIMARY_REGIMES:
        for method in PRIMARY_METHODS:
            for s in seed_list:
                tasks.append(
                    (
                        f"main|{regime}|{method}|s{s}",
                        PPOConfig(
                            method=method,
                            regime=regime,
                            seed=s,
                            num_updates=num_updates,
                        ),
                    )
                )

    # 2. Pure Reward-Free Exploration (ext_coef=0.0): 10 methods x 2 trap regimes x 10 seeds = 200
    for regime in REWARD_FREE_REGIMES:
        for method in PRIMARY_METHODS:
            for s in seed_list:
                tasks.append(
                    (
                        f"rewardfree|{regime}|{method}|s{s}",
                        PPOConfig(
                            method=method,
                            regime=regime,
                            seed=s,
                            num_updates=num_updates,
                            ext_coef=0.0,
                            int_coef=1.0,
                        ),
                    )
                )

    # 3. True Surgical GEHC Ablations (incl. true removal prog_term=0 vs raw_error substitution):
    #    7 variants x 2 regimes x 10 seeds = 140
    for regime in ("action_triggered_tv", "persistive_noise"):
        for vname, overrides in GEHC_ABLATION_VARIANTS.items():
            for s in seed_list:
                tasks.append(
                    (
                        f"abl|{regime}|{vname}|s{s}",
                        PPOConfig(
                            method="gehc",
                            regime=regime,
                            seed=s,
                            num_updates=num_updates,
                            mech_overrides=dict(overrides),
                        ),
                    )
                )

    # 4. High-Power Adversarial Probes (10 seeds for binary hypotheses; 5 seeds for curves):
    #   4A. Pre-update vs Post-update invariant (10 seeds x 2 = 20)
    for violate in (False, True):
        for s in seed_list:
            tasks.append(
                (
                    f"probe_preorder|violate={violate}|s{s}",
                    PPOConfig(
                        method="gamma_progress",
                        regime="action_triggered_tv",
                        seed=s,
                        num_updates=num_updates,
                        mech_overrides={"violate_pre_update_order": violate},
                    ),
                )
            )
    #   4B. Half-normal clamping bias (10 seeds x 2 = 20)
    for clamp_nn in (False, True):
        for s in seed_list:
            tasks.append(
                (
                    f"probe_clamp|clamp={clamp_nn}|s{s}",
                    PPOConfig(
                        method="gamma_progress",
                        regime="action_triggered_tv",
                        seed=s,
                        num_updates=num_updates,
                        mech_overrides={"clamp_lp_nonnegative": clamp_nn},
                    ),
                )
            )
    #   4C. Gamma attentional-indifference sweep (5 seeds x 6 = 30)
    for ema_g in GAMMA_SWEEP_VALUES:
        for s in seed_list[:5]:
            tasks.append(
                (
                    f"probe_gamma|g={ema_g}|s{s}",
                    PPOConfig(
                        method="gamma_progress",
                        regime="action_triggered_tv",
                        seed=s,
                        num_updates=num_updates,
                        mech_overrides={"ema_gamma": ema_g},
                    ),
                )
            )
    #   4D. Per-dim normalized beta_KL sweep (5 seeds x 5 = 25)
    for beta_kl in BETA_SWEEP_VALUES:
        for s in seed_list[:5]:
            tasks.append(
                (
                    f"probe_beta|beta={beta_kl}|s{s}",
                    PPOConfig(
                        method="hindsight_bvae_proxy",
                        regime="action_triggered_tv",
                        seed=s,
                        num_updates=num_updates,
                        mech_overrides={"hindsight_beta_kl": beta_kl},
                    ),
                )
            )
    #   4E. Multi-Cycle Oscillator Sweep (R3.9: EVERY period runs >= 3 full 4-matrix cycles = 12*period steps!)
    for period in OSCILLATOR_PERIODS:
        # 12 * period env steps / 64 steps per update -> at least 3 full 4-matrix cycles!
        req_updates = max(num_updates, (12 * period + 63) // 64)
        for method in ("gamma_progress", "gehc", "noveld_simhash"):
            for s in seed_list[:5]:
                tasks.append(
                    (
                        f"probe_osc|period={period}|{method}|s{s}",
                        PPOConfig(
                            method=method,
                            regime="nonstationary_oscillator",
                            seed=s,
                            num_updates=req_updates,
                            oscillator_period=period,
                        ),
                    )
                )
    #   4F. Procedural Randomized TV & Pillar Layout Generalization (R3.11: 5 methods x 10 seeds = 50)
    for method in ("no_curiosity", "noveld_simhash", "ensemble_disagreement", "gamma_progress", "gehc"):
        for s in seed_list:
            tasks.append(
                (
                    f"probe_procedural|{method}|s{s}",
                    PPOConfig(
                        method=method,
                        regime="action_triggered_tv",
                        seed=s,
                        num_updates=num_updates,
                        randomize_layout=True,
                    ),
                )
            )

    return tasks


def benchmark_gpu_scaling(output_path: pathlib.Path, reps: int = 3) -> dict[str, Any]:
    """Warmup + 3-repetition median/IQR throughput benchmark across CPU & CUDA devices (R6.7)."""
    batch_sizes = [32, 64, 128, 256, 512]
    devices = ["cpu"] + [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    rows: list[dict[str, Any]] = []
    device_errors: dict[str, str] = {}

    for dev in devices:
        dev_label = torch.cuda.get_device_name(dev) if dev.startswith("cuda") else "CPU (32-thread)"
        try:
            for bsz in batch_sizes:
                if dev == "cpu" and bsz > 256:
                    continue
                cfg = PPOConfig(
                    method="gehc",
                    regime="action_triggered_tv",
                    seed=0,
                    num_envs=bsz,
                    rollout_steps=32,
                    num_updates=6,
                    minibatch_size=min(1024, bsz * 16),
                    obs_rms_warmup_steps=0,
                    eval_episodes=0,
                )
                # Untimed warmup run to eliminate CUDA context & cuBLAS init skew (R6.7)
                run_experiment(cfg, device=dev)

                sps_reps: list[float] = []
                peak_mb = 0.0
                for r_idx in range(reps):
                    if dev.startswith("cuda"):
                        torch.cuda.set_device(torch.device(dev))
                        torch.cuda.reset_peak_memory_stats(dev)
                    res = run_experiment(PPOConfig(**{**asdict(cfg), "seed": r_idx + 1}), device=dev)
                    sps_reps.append(float(res["summary"]["steps_per_sec"]))
                    if dev.startswith("cuda"):
                        peak_mb = max(peak_mb, float(torch.cuda.max_memory_allocated(dev) / (1024**2)))

                arr = np.asarray(sps_reps, dtype=np.float64)
                q25, med, q75 = np.percentile(arr, [25, 50, 75])
                row = {
                    "device": dev,
                    "device_name": dev_label,
                    "num_envs": bsz,
                    "steps_per_sec": float(med),
                    "steps_per_sec_q25": float(q25),
                    "steps_per_sec_q75": float(q75),
                    "reps": reps,
                    "peak_vram_mb": peak_mb,
                }
                rows.append(row)
                print(
                    f"[gpu_scale] {dev} ({dev_label}) B={bsz:4d} -> "
                    f"median={med:9.1f} [IQR {q25:.0f}–{q75:.0f}] steps/s | peak_vram={peak_mb:.1f} MiB",
                    flush=True,
                )
        except Exception as exc:  # noqa: BLE001 — isolate faulty/incompatible CUDA devices cleanly
            err_msg = f"{type(exc).__name__}: {exc}"
            device_errors[f"{dev} ({dev_label})"] = err_msg
            print(f"[gpu_scale] QUARANTINED {dev} ({dev_label}) due to runtime error: {err_msg}", flush=True)

    payload = {"git": get_git_provenance(), "rows": rows, "device_errors": device_errors}
    output_path.write_text(json.dumps(payload, indent=2))
    return payload


def build_v2_1_supplement_tasks(seeds: int = 10, num_updates: int = 55) -> list[tuple[str, PPOConfig]]:
    """Build the targeted v2.1 supplement addressing all round-2 audit defects (160 trials):
      1. Fixed procedural layout evaluation (matched layout_seed + OOD transfer + valid probe): 50 trials.
      2. Restored slow multi-cycle oscillator periods (512 & 1024, >= 3 full 4-matrix cycles): 30 trials.
      3. Learned inverse-dynamics SimHash NovelD (noveld_learned_hash, 4 main + 2 reward-free): 60 trials.
      4. State-independent constant living-bonus control (constant_bonus, ATV + persistive): 20 trials.
    """
    tasks: list[tuple[str, PPOConfig]] = []
    seed_list = list(range(seeds))

    # 1. Fixed procedural layout probe (5 methods x 10 seeds = 50)
    for method in ("no_curiosity", "noveld_simhash", "ensemble_disagreement", "gamma_progress", "gehc"):
        for s in seed_list:
            tasks.append(
                (
                    f"v21_procedural|{method}|s{s}",
                    PPOConfig(
                        method=method,
                        regime="action_triggered_tv",
                        seed=s,
                        num_updates=num_updates,
                        randomize_layout=True,
                    ),
                )
            )

    # 2. Restored slow multi-cycle oscillator periods 512 & 1024 (>= 12*period env steps = 3 cycles)
    for period in (512, 1024):
        req_updates = max(num_updates, (12 * period + 63) // 64)
        for method in ("gamma_progress", "gehc", "noveld_simhash"):
            for s in seed_list[:5]:
                tasks.append(
                    (
                        f"v21_osc|period={period}|{method}|s{s}",
                        PPOConfig(
                            method=method,
                            regime="nonstationary_oscillator",
                            seed=s,
                            num_updates=req_updates,
                            oscillator_period=period,
                        ),
                    )
                )

    # 3. Learned inverse-dynamics SimHash NovelD (R2-10.1): 4 primary + 2 reward-free x 10 seeds = 60
    for regime in PRIMARY_REGIMES:
        for s in seed_list:
            tasks.append(
                (
                    f"v21_main|{regime}|noveld_learned_hash|s{s}",
                    PPOConfig(
                        method="noveld_learned_hash",
                        regime=regime,
                        seed=s,
                        num_updates=num_updates,
                    ),
                )
            )
    for regime in REWARD_FREE_REGIMES:
        for s in seed_list:
            tasks.append(
                (
                    f"v21_rewardfree|{regime}|noveld_learned_hash|s{s}",
                    PPOConfig(
                        method="noveld_learned_hash",
                        regime=regime,
                        seed=s,
                        num_updates=num_updates,
                        ext_coef=0.0,
                        int_coef=1.0,
                    ),
                )
            )

    # 4. Constant living-bonus control (R2-5.2): 2 trap regimes x 10 seeds = 20
    for regime in ("action_triggered_tv", "persistive_noise"):
        for s in seed_list:
            tasks.append(
                (
                    f"v21_control|{regime}|constant_bonus|s{s}",
                    PPOConfig(
                        method="constant_bonus",
                        regime=regime,
                        seed=s,
                        num_updates=num_updates,
                    ),
                )
            )

    return tasks


def run_v2_1_supplement(
    results_dir: pathlib.Path,
    device: str = "cuda:0",
    workers: int = 4,
    seeds: int = 10,
    num_updates: int = 55,
    allow_dirty: bool = False,
) -> dict[str, Any]:
    """Run the clean, single-GPU v2.1 supplemental campaign into runs_v2_1_supplement.jsonl.gz."""
    git_meta = get_git_provenance()
    if git_meta["git_dirty"] and not allow_dirty:
        raise RuntimeError(
            "Refusing to launch v2.1 supplement from a dirty source tree (R2-4.1). "
            "Commit source changes first or pass --allow-dirty."
        )
    results_dir.mkdir(parents=True, exist_ok=True)
    tasks = build_v2_1_supplement_tasks(seeds=seeds, num_updates=num_updates)
    jsonl_path = results_dir / "runs_v2_1_supplement.jsonl"
    records = run_batch_jsonl(
        tasks,
        jsonl_path=jsonl_path,
        device=device,
        workers=workers,
        progress_label="v2_1_supplement",
    )
    archive_info = compress_and_checksum_jsonl(jsonl_path)
    (results_dir / "manifest_v2_1_supplement.json").write_text(
        json.dumps(
            {
                "git": git_meta,
                "device": device,
                "workers": workers,
                "seeds": seeds,
                "num_updates": num_updates,
                "total_trials": len(records),
                "archive": archive_info,
            },
            indent=2,
        )
    )
    return {"total_trials": len(records), "archive": archive_info}


def build_v2_2_supplement_tasks(seeds: int = 10, num_updates: int = 55) -> list[tuple[str, PPOConfig]]:
    """Build the clean v2.2 supplement resolving all Round-3 HIGH & MEDIUM items (315 trials):
      1. Goal-free reward-free suite for ALL 11 methods (10 primary + noveld_learned_hash)
         x 2 trap regimes x 10 seeds = 220 trials (R3-2.1, R3-3.1).
      2. Value-interference & state-dependence controls (R3-5.1–R3-5.3):
         - shuffled_gehc_geo x 2 regimes x 10 seeds = 20 trials
         - separate_int_critic=True on {ensemble_disagreement, icm, gehc} on persistive_noise x 10 = 30 trials
      3. Common-budget (192 updates) oscillator sweep across P in {128, 512, 1024} x 3 methods x 5 = 45 trials (R3-7.1).
    """
    tasks: list[tuple[str, PPOConfig]] = []
    seed_list = list(range(seeds))

    # 1. Clean goal-free reward-free exploration across ALL 11 methods (220 trials)
    all_rf_methods = (*PRIMARY_METHODS, "noveld_learned_hash")
    for regime in REWARD_FREE_REGIMES:
        for method in all_rf_methods:
            for s in seed_list:
                tasks.append(
                    (
                        f"v22_rewardfree|{regime}|{method}|s{s}",
                        PPOConfig(
                            method=method,
                            regime=regime,
                            seed=s,
                            num_updates=num_updates,
                            ext_coef=0.0,
                            int_coef=1.0,
                        ),
                    )
                )

    # 2A. Distribution-matched shuffled GEHC geodesic control (20 trials)
    for regime in ("action_triggered_tv", "persistive_noise"):
        for s in seed_list:
            tasks.append(
                (
                    f"v22_shuffled|{regime}|shuffled_gehc_geo|s{s}",
                    PPOConfig(
                        method="shuffled_gehc_geo",
                        regime=regime,
                        seed=s,
                        num_updates=num_updates,
                    ),
                )
            )

    # 2B. Separate intrinsic critic trunk control on persistive_noise (30 trials)
    for method in ("ensemble_disagreement", "icm", "gehc"):
        for s in seed_list:
            tasks.append(
                (
                    f"v22_sepcritic|persistive_noise|{method}|s{s}",
                    PPOConfig(
                        method=method,
                        regime="persistive_noise",
                        seed=s,
                        num_updates=num_updates,
                        separate_int_critic=True,
                    ),
                )
            )

    # 3. Common-budget (192 updates) oscillator sweep across P in {128, 512, 1024} (45 trials)
    for period in (128, 512, 1024):
        for method in ("gamma_progress", "gehc", "noveld_simhash"):
            for s in seed_list[:5]:
                tasks.append(
                    (
                        f"v22_osc_192|period={period}|{method}|s{s}",
                        PPOConfig(
                            method=method,
                            regime="nonstationary_oscillator",
                            seed=s,
                            num_updates=192,
                            oscillator_period=period,
                        ),
                    )
                )

    return tasks


def run_v2_2_supplement(
    results_dir: pathlib.Path,
    device: str = "cuda:0",
    workers: int = 4,
    seeds: int = 10,
    num_updates: int = 55,
    allow_dirty: bool = False,
) -> dict[str, Any]:
    """Run the clean single-GPU v2.2 supplemental campaign into runs_v2_2_supplement.jsonl.gz."""
    git_meta = get_git_provenance()
    if git_meta["git_dirty"] and not allow_dirty:
        raise RuntimeError(
            "Refusing to launch v2.2 supplement from a dirty source tree. "
            "Commit source changes first or pass --allow-dirty."
        )
    results_dir.mkdir(parents=True, exist_ok=True)
    tasks = build_v2_2_supplement_tasks(seeds=seeds, num_updates=num_updates)
    jsonl_path = results_dir / "runs_v2_2_supplement.jsonl"
    records = run_batch_jsonl(
        tasks,
        jsonl_path=jsonl_path,
        device=device,
        workers=workers,
        progress_label="v2_2_supplement",
    )
    archive_info = compress_and_checksum_jsonl(jsonl_path)
    (results_dir / "manifest_v2_2_supplement.json").write_text(
        json.dumps(
            {
                "git": git_meta,
                "device": device,
                "workers": workers,
                "seeds": seeds,
                "num_updates": num_updates,
                "total_trials": len(records),
                "archive": archive_info,
            },
            indent=2,
        )
    )
    return {"total_trials": len(records), "archive": archive_info}


def build_v2_3_confirmatory_tasks(num_updates: int = 55) -> list[tuple[str, PPOConfig]]:
    """Build the clean v2.3 confirmatory & true goal-free reward-free suite (580 trials):
      1. True Goal-Free Reward-Free Training (ext_coef=0.0, goal_enabled=False during BOTH
         training and eval, R4-4.1): all 11 methods x 2 trap regimes x 10 seeds = 220 trials.
      2. Pre-Registered Multi-Init Fresh-Seed Confirmatory Block (R5-2.1, R5-2.2, R5-5.4):
         6 methods x 2 trap regimes x 15 fresh env seeds (100..114) x 2 independent init_seed
         streams (1000, 2000) = N = 30 trials per cell (360 trials).
    """
    tasks: list[tuple[str, PPOConfig]] = []

    # 1. Truly reward-free AND reset-free training across all 11 methods (220 trials)
    all_rf_methods = (*PRIMARY_METHODS, "noveld_learned_hash")
    for regime in REWARD_FREE_REGIMES:
        for method in all_rf_methods:
            for s in range(10):
                tasks.append(
                    (
                        f"v23_rf_goalfree|{regime}|{method}|s{s}",
                        PPOConfig(
                            method=method,
                            regime=regime,
                            seed=s,
                            num_updates=num_updates,
                            ext_coef=0.0,
                            int_coef=1.0,
                            goal_enabled=False,
                        ),
                    )
                )

    # 2. Pre-registered fresh-seed multi-init confirmatory block (N = 30 / cell, 360 trials)
    for regime in CONFIRMATORY_REGIMES:
        for method in CONFIRMATORY_METHODS:
            for init_s in CONFIRMATORY_INIT_SEEDS:
                for env_s in CONFIRMATORY_ENV_SEEDS:
                    tasks.append(
                        (
                            f"v23_confirm|{regime}|{method}|i{init_s}|s{env_s}",
                            PPOConfig(
                                method=method,
                                regime=regime,
                                seed=env_s,
                                init_seed=init_s + env_s,
                                num_updates=num_updates,
                            ),
                        )
                    )

    return tasks


def run_v2_3_confirmatory(
    results_dir: pathlib.Path,
    device: str = "cuda:0",
    workers: int = 6,
    num_updates: int = 55,
    allow_dirty: bool = False,
) -> dict[str, Any]:
    """Run the clean single-GPU v2.3 confirmatory suite into runs_v2_3_confirmatory.jsonl.gz."""
    git_meta = get_git_provenance()
    if git_meta["git_dirty"] and not allow_dirty:
        raise RuntimeError(
            "Refusing to launch v2.3 confirmatory suite from a dirty source tree. "
            "Commit source changes first or pass --allow-dirty."
        )
    results_dir.mkdir(parents=True, exist_ok=True)
    tasks = build_v2_3_confirmatory_tasks(num_updates=num_updates)
    jsonl_path = results_dir / "runs_v2_3_confirmatory.jsonl"
    records = run_batch_jsonl(
        tasks,
        jsonl_path=jsonl_path,
        device=device,
        workers=workers,
        progress_label="v2_3_confirmatory",
    )
    archive_info = compress_and_checksum_jsonl(jsonl_path)
    (results_dir / "manifest_v2_3_confirmatory.json").write_text(
        json.dumps(
            {
                "git": git_meta,
                "device": device,
                "workers": workers,
                "num_updates": num_updates,
                "total_trials": len(records),
                "archive": archive_info,
            },
            indent=2,
        )
    )
    return {"total_trials": len(records), "archive": archive_info}


def build_v2_4_mechanistic_tasks(num_updates: int = 55) -> list[tuple[str, PPOConfig]]:
    """Build the pre-registered v2.4 same-commit N=30 mechanistic ATV test (R7-2.1, 90 trials):
    3 arms (gehc_full, gehc_geodesic_only, shuffled_gehc_geo) x 15 fresh env seeds (200..214)
    x 2 CUDA-RNG-isolated init_seeds (3000, 4000) = N = 30 trials per arm.
    """
    tasks: list[tuple[str, PPOConfig]] = []
    for arm_name, (method_name, overrides) in MECHANISTIC_ARMS.items():
        for init_s in MECHANISTIC_INIT_SEEDS:
            for env_s in MECHANISTIC_ENV_SEEDS:
                tasks.append(
                    (
                        f"v24_mech|{arm_name}|i{init_s}|s{env_s}",
                        PPOConfig(
                            method=method_name,
                            regime=MECHANISTIC_REGIME,
                            seed=env_s,
                            init_seed=init_s + env_s,
                            num_updates=num_updates,
                            mech_overrides=dict(overrides) if overrides else None,
                        ),
                    )
                )
    return tasks


def run_v2_4_mechanistic(
    results_dir: pathlib.Path,
    device: str = "cuda:0",
    workers: int = 6,
    num_updates: int = 55,
    allow_dirty: bool = False,
) -> dict[str, Any]:
    """Run the pre-registered v2.4 mechanistic ATV test into runs_v2_4_mechanistic.jsonl.gz."""
    git_meta = get_git_provenance()
    if git_meta["git_dirty"] and not allow_dirty:
        raise RuntimeError(
            "Refusing to launch v2.4 mechanistic suite from a dirty source tree. "
            "Commit source changes first or pass --allow-dirty."
        )
    results_dir.mkdir(parents=True, exist_ok=True)
    tasks = build_v2_4_mechanistic_tasks(num_updates=num_updates)
    jsonl_path = results_dir / "runs_v2_4_mechanistic.jsonl"
    records = run_batch_jsonl(
        tasks,
        jsonl_path=jsonl_path,
        device=device,
        workers=workers,
        progress_label="v2_4_mechanistic",
    )
    archive_info = compress_and_checksum_jsonl(jsonl_path)
    (results_dir / "manifest_v2_4_mechanistic.json").write_text(
        json.dumps(
            {
                "git": git_meta,
                "device": device,
                "workers": workers,
                "num_updates": num_updates,
                "total_trials": len(records),
                "archive": archive_info,
            },
            indent=2,
        )
    )
    return {"total_trials": len(records), "archive": archive_info}


def build_v2_5_rf_mechanistic_tasks(num_updates: int = 55) -> list[tuple[str, PPOConfig]]:
    """Build the in-repo pre-registered v2.5 reward-free CRN mechanistic ATV study (90 trials).

    R8-2.2, R8-3.2, R7-4.2: ext_coef=0.0 & goal_enabled=False in BOTH training and eval,
    completely removing the solve-status confound; 30 matched (init_seed, env_seed) CRN pairs
    across 3 arms = 90 trials.
    """
    tasks: list[tuple[str, PPOConfig]] = []
    for arm_name, (method_name, overrides) in RF_MECHANISTIC_ARMS.items():
        for init_offset in RF_MECHANISTIC_INIT_SEEDS:
            for env_seed in RF_MECHANISTIC_ENV_SEEDS:
                init_seed = int(init_offset + env_seed)
                tasks.append(
                    (
                        f"v25_rf_mech|{arm_name}|i{init_offset}|s{env_seed}",
                        PPOConfig(
                            method=method_name,
                            regime=RF_MECHANISTIC_REGIME,
                            seed=env_seed,
                            init_seed=init_seed,
                            goal_enabled=False,
                            ext_coef=0.0,
                            int_coef=1.0,
                            num_updates=num_updates,
                            mech_overrides=dict(overrides) if overrides else None,
                        ),
                    )
                )
    return tasks


def run_v2_5_rf_mechanistic(
    results_dir: pathlib.Path,
    device: str = "cuda:0",
    workers: int = 6,
    num_updates: int = 55,
    allow_dirty: bool = False,
) -> dict[str, Any]:
    """Run the pre-registered v2.5 reward-free CRN mechanistic ATV study into runs_v2_5_rf_mechanistic.jsonl.gz."""
    git_meta = get_git_provenance()
    if git_meta["git_dirty"] and not allow_dirty:
        raise RuntimeError(
            "Refusing to launch v2.5 reward-free mechanistic suite from a dirty source tree. "
            "Commit source changes first or pass --allow-dirty."
        )
    results_dir.mkdir(parents=True, exist_ok=True)
    tasks = build_v2_5_rf_mechanistic_tasks(num_updates=num_updates)
    jsonl_path = results_dir / "runs_v2_5_rf_mechanistic.jsonl"
    records = run_batch_jsonl(
        tasks,
        jsonl_path=jsonl_path,
        device=device,
        workers=workers,
        progress_label="v2_5_rf_mechanistic",
    )
    archive_info = compress_and_checksum_jsonl(jsonl_path)
    (results_dir / "manifest_v2_5_rf_mechanistic.json").write_text(
        json.dumps(
            {
                "git": git_meta,
                "device": device,
                "workers": workers,
                "num_updates": num_updates,
                "total_trials": len(records),
                "archive": archive_info,
            },
            indent=2,
        )
    )
    return {"total_trials": len(records), "archive": archive_info}


def build_v2_6_hpo_tasks(num_updates: int = 55) -> list[tuple[str, PPOConfig]]:
    """Stage A: equal-budget shared random-search grid (4 methods x 8 configs x 3 tuning seeds)."""
    tasks: list[tuple[str, PPOConfig]] = []
    for method in HPO_METHODS:
        for cid, hp in enumerate(hpo_candidate_configs()):
            for seed in HPO_TUNE_SEEDS:
                tasks.append(
                    (
                        f"v26_hpo|{method}|c{cid}|s{seed}",
                        PPOConfig(
                            method=method,
                            regime="action_triggered_tv",
                            seed=seed,
                            init_seed=seed + 50000,
                            num_updates=num_updates,
                            lr=hp["lr"],
                            ent_coef=hp["ent_coef"],
                            int_coef=hp["int_coef"],
                        ),
                    )
                )
    return tasks


def select_v2_6_configs(hpo_records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Apply the pre-registered selection rule to Stage-A records (no human choice)."""
    grid = hpo_candidate_configs()
    out: dict[str, dict[str, Any]] = {}
    for method in HPO_METHODS:
        rows = []
        for cid in range(len(grid)):
            runs = [
                r for r in hpo_records
                if r.get("ok") and r["tag"].startswith(f"v26_hpo|{method}|c{cid}|")
            ]
            if not runs:
                continue
            rows.append(
                {
                    "config_id": cid,
                    "n": len(runs),
                    "mean_greedy": float(np.mean([r["summary"]["eval_greedy_success_rate"] for r in runs])),
                    "mean_stoch": float(np.mean([r["summary"]["eval_stoch_success_rate"] for r in runs])),
                }
            )
        best = select_hpo_config(rows)
        out[method] = {"selected_config_id": best, "hyperparameters": grid[best], "table": rows}
    return out


def build_v2_6_tuned_tasks(
    selection: dict[str, dict[str, Any]], num_updates: int = 55
) -> list[tuple[str, PPOConfig]]:
    """Stage B: tuned N = 30 confirmatory on four-room ATV (fresh seeds 600..614 x 2 inits)."""
    tasks: list[tuple[str, PPOConfig]] = []
    for method in HPO_METHODS:
        hp = selection[method]["hyperparameters"]
        for init_offset in TUNED_INIT_SEEDS:
            for env_seed in TUNED_ENV_SEEDS:
                tasks.append(
                    (
                        f"v26_tuned|{method}|i{init_offset}|s{env_seed}",
                        PPOConfig(
                            method=method,
                            regime="action_triggered_tv",
                            seed=env_seed,
                            init_seed=init_offset + env_seed,
                            num_updates=num_updates,
                            lr=hp["lr"],
                            ent_coef=hp["ent_coef"],
                            int_coef=hp["int_coef"],
                        ),
                    )
                )
    return tasks


def build_v2_6_nine_room_tasks(num_updates: int = NINE_ROOM_UPDATES) -> list[tuple[str, PPOConfig]]:
    """Stage C: nine-room replication with literature-default configs (2 regimes x 4 methods x 30)."""
    tasks: list[tuple[str, PPOConfig]] = []
    for regime in NINE_ROOM_REGIMES:
        for method in HPO_METHODS:
            for init_offset in NINE_ROOM_INIT_SEEDS:
                for env_seed in NINE_ROOM_ENV_SEEDS:
                    tasks.append(
                        (
                            f"v26_nine|{regime}|{method}|i{init_offset}|s{env_seed}",
                            PPOConfig(
                                method=method,
                                regime=regime,  # type: ignore[arg-type]
                                layout="nine_room",
                                seed=env_seed,
                                init_seed=init_offset + env_seed,
                                num_updates=num_updates,
                            ),
                        )
                    )
    return tasks


def run_v2_6_generalization(
    results_dir: pathlib.Path,
    device: str = "cuda:0",
    workers: int = 6,
    allow_dirty: bool = False,
    stages: str = "ABC",
) -> dict[str, Any]:
    """Run the pre-registered v2.6 stages A (HPO) -> B (tuned N=30) -> C (nine-room N=30)."""
    git_meta = get_git_provenance()
    if git_meta["git_dirty"] and not allow_dirty:
        raise RuntimeError(
            "Refusing to launch v2.6 generalization suite from a dirty source tree. "
            "Commit source changes first or pass --allow-dirty."
        )
    results_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = results_dir / "runs_v2_6_generalization.jsonl"
    selection: dict[str, dict[str, Any]] = {}
    n_total = 0
    if "A" in stages or "B" in stages:
        hpo_recs = run_batch_jsonl(
            build_v2_6_hpo_tasks(), jsonl_path=jsonl_path, device=device, workers=workers,
            progress_label="v2_6_A_hpo",
        )
        selection = select_v2_6_configs(hpo_recs)
        (results_dir / "hpo_selection_v2_6.json").write_text(json.dumps(selection, indent=2))
        n_total = len(hpo_recs)
    if "B" in stages:
        recs_b = run_batch_jsonl(
            build_v2_6_tuned_tasks(selection), jsonl_path=jsonl_path, device=device,
            workers=workers, progress_label="v2_6_B_tuned",
        )
        n_total = len(recs_b)
    if "C" in stages:
        recs_c = run_batch_jsonl(
            build_v2_6_nine_room_tasks(), jsonl_path=jsonl_path, device=device,
            workers=workers, progress_label="v2_6_C_nine_room",
        )
        n_total = len(recs_c)
    archive_info = compress_and_checksum_jsonl(jsonl_path)
    (results_dir / "manifest_v2_6_generalization.json").write_text(
        json.dumps(
            {
                "git": git_meta,
                "device": device,
                "workers": workers,
                "stages": stages,
                "total_trials": n_total,
                "hpo_selection": {m: v["selected_config_id"] for m, v in selection.items()},
                "archive": archive_info,
            },
            indent=2,
        )
    )
    return {"total_trials": n_total, "selection": selection, "archive": archive_info}


def compress_and_checksum_jsonl(jsonl_path: pathlib.Path) -> dict[str, Any]:
    """Compress raw JSONL into results/runs.jsonl.gz and record SHA-256 for git publication (R1.12)."""
    gz_path = jsonl_path.with_suffix(".jsonl.gz")
    with jsonl_path.open("rb") as f_in, gzip.open(gz_path, "wb", compresslevel=9) as f_out:
        shutil.copyfileobj(f_in, f_out)
    sha256_gz = hashlib.sha256(gz_path.read_bytes()).hexdigest()
    sha256_raw = hashlib.sha256(jsonl_path.read_bytes()).hexdigest()
    return {
        "raw_file": jsonl_path.name,
        "gz_file": gz_path.name,
        "raw_bytes": jsonl_path.stat().st_size,
        "gz_bytes": gz_path.stat().st_size,
        "sha256_raw": sha256_raw,
        "sha256_gz": sha256_gz,
    }


def run_v2_campaign(
    results_dir: pathlib.Path,
    device: str = "cuda:0",
    workers: int = 3,
    seeds: int = 10,
    num_updates: int = 55,
    allow_dirty: bool = False,
) -> dict[str, Any]:
    """Execute the complete single-device, single-commit v2 experimental campaign."""
    git_meta = get_git_provenance()
    if git_meta["git_dirty"] and not allow_dirty:
        raise RuntimeError(
            "Refusing to launch campaign from a dirty git tree (R1.7). "
            "Commit your changes first or pass --allow-dirty for development runs."
        )

    results_dir.mkdir(parents=True, exist_ok=True)
    sym_results = [asdict(r) for r in run_all_symbolic_checks()]
    (results_dir / "symbolic_verification.json").write_text(json.dumps(sym_results, indent=2))

    tasks = build_v2_campaign_tasks(seeds=seeds, num_updates=num_updates)
    jsonl_path = results_dir / "runs.jsonl"
    records = run_batch_jsonl(
        tasks,
        jsonl_path=jsonl_path,
        device=device,
        workers=workers,
        progress_label="v2_single_gpu",
    )
    archive_info = compress_and_checksum_jsonl(jsonl_path)
    (results_dir / "manifest.json").write_text(
        json.dumps(
            {
                "git": git_meta,
                "device": device,
                "workers": workers,
                "seeds": seeds,
                "num_updates": num_updates,
                "total_trials": len(records),
                "archive": archive_info,
            },
            indent=2,
        )
    )
    gpu_scale = benchmark_gpu_scaling(results_dir / "gpu_scaling.json", reps=3)
    return {
        "total_trials": len(records),
        "symbolic_checks": len(sym_results),
        "gpu_scale_rows": len(gpu_scale["rows"]),
        "archive": archive_info,
    }
