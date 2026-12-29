"""Dual-GPU parallel experiment runner and adversarial stress-test suite.

Distributes PPO + Artificial Curiosity trials concurrently across all available CUDA
devices (e.g., cuda:0 RTX 4080 SUPER and cuda:1 RTX 5070) via multiprocessing spawn workers,
saving complete structured results and bootstrap statistical summaries to JSON.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import pathlib
import time
from dataclasses import asdict
from typing import Any

import numpy as np
import torch
from scipy import stats

from epistemic_curiosity.envs import ALL_REGIMES
from epistemic_curiosity.mechanisms import ALL_METHODS
from epistemic_curiosity.ppo import PPOConfig, run_experiment
from epistemic_curiosity.symbolic_verify import run_all_symbolic_checks


def _worker_loop(
    worker_id: int,
    device: str,
    task_queue: mp.Queue,
    result_queue: mp.Queue,
) -> None:
    """Persistent worker pinned to a specific CUDA device."""
    torch.set_num_threads(2)
    if device.startswith("cuda"):
        torch.cuda.set_device(torch.device(device))
    while True:
        item = task_queue.get()
        if item is None:
            break
        tag, cfg_dict = item
        cfg = PPOConfig(**cfg_dict)
        t0 = time.perf_counter()
        try:
            out = run_experiment(cfg, device=device)
            # Keep compact learning-curve downsampled history + full summary
            compact_hist = [
                {
                    "update": h["update"],
                    "total_steps": h["total_steps"],
                    "mean_env_coverage": h["mean_env_coverage"],
                    "episodic_coverage": h["episodic_coverage"],
                    "tv_trigger_rate": h["tv_trigger_rate"],
                    "tv_dwell_rate": h["tv_dwell_rate"],
                    "room_d_frac": h["room_d_frac"],
                    "room_cd_frac": h["room_cd_frac"],
                    "total_goals": h["total_goals"],
                    "total_full_goals": h["total_full_goals"],
                    "int_tv_mean": h["int_tv_mean"],
                    "int_non_tv_mean": h["int_non_tv_mean"],
                    "int_deep_mean": h["int_deep_mean"],
                    "epistemic_auroc": h["epistemic_auroc"],
                }
                for h in out["history"]
            ]
            result_queue.put(
                {
                    "ok": True,
                    "tag": tag,
                    "worker_id": worker_id,
                    "device": device,
                    "config": out["config"],
                    "summary": out["summary"],
                    "history": compact_hist,
                    "wall_s": time.perf_counter() - t0,
                }
            )
        except Exception as exc:  # noqa: BLE001 — worker boundary captures any CUDA/runtime failure
            result_queue.put(
                {
                    "ok": False,
                    "tag": tag,
                    "worker_id": worker_id,
                    "device": device,
                    "error": repr(exc),
                }
            )


def run_batch_parallel(
    tasks: list[tuple[str, PPOConfig]],
    devices: list[str] | None = None,
    workers_per_gpu: int = 2,
    progress_label: str = "suite",
) -> list[dict[str, Any]]:
    """Execute a list of (tag, PPOConfig) tasks in parallel across all GPUs."""
    if devices is None:
        n_gpu = torch.cuda.device_count()
        devices = [f"cuda:{i}" for i in range(n_gpu)] if n_gpu > 0 else ["cpu"]

    worker_devices: list[str] = []
    for d in devices:
        if d.startswith("cuda"):
            # Blackwell sm_120 (RTX 5070) runs most reliably with 1 dedicated process per GPU;
            # Ada Lovelace sm_89 (RTX 4080 SUPER) cleanly supports workers_per_gpu concurrent workers.
            props = torch.cuda.get_device_properties(torch.device(d))
            n_w = 1 if props.major >= 12 else workers_per_gpu
            for _ in range(n_w):
                worker_devices.append(d)
        else:
            worker_devices.append(d)

    ctx = mp.get_context("spawn")
    task_q: mp.Queue = ctx.Queue()
    res_q: mp.Queue = ctx.Queue()

    for tag, cfg in tasks:
        task_q.put((tag, asdict(cfg)))
    for _ in worker_devices:
        task_q.put(None)

    procs = [
        ctx.Process(target=_worker_loop, args=(wid, dev, task_q, res_q))
        for wid, dev in enumerate(worker_devices)
    ]
    t0 = time.perf_counter()
    for p in procs:
        p.start()

    results: list[dict[str, Any]] = []
    n_total = len(tasks)
    for i in range(1, n_total + 1):
        res = res_q.get()
        results.append(res)
        if not res["ok"]:
            print(f"[{progress_label}] ERROR {res['tag']} on {res['device']}: {res['error']}", flush=True)
        elif i % max(1, n_total // 15) == 0 or i == n_total:
            elapsed = time.perf_counter() - t0
            rate = i / max(elapsed, 1e-6)
            eta = (n_total - i) / max(rate, 1e-6)
            s = res["summary"]
            print(
                f"[{progress_label}] {i}/{n_total} ({100.0 * i / n_total:5.1f}%) | "
                f"{res['device']} | {res['tag']} -> ep_cov={s['tail_episodic_coverage']:.3f} "
                f"tv={s['tail_tv_trigger_rate']:.3f} goals={s['total_full_goals']} | "
                f"elapsed={elapsed:.1f}s eta={eta:.1f}s",
                flush=True,
            )

    for p in procs:
        p.join()
    return results


def bootstrap_ci(values: list[float], n_boot: int = 2000, seed: int = 42) -> dict[str, float]:
    """Compute mean, std, and percentile 95% bootstrap confidence interval."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "std": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "n": 0}
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    if arr.size == 1:
        return {"mean": mean, "std": 0.0, "ci_lo": mean, "ci_hi": mean, "n": 1}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {"mean": mean, "std": std, "ci_lo": float(lo), "ci_hi": float(hi), "n": int(arr.size)}


def welch_test(a: list[float], b: list[float]) -> dict[str, float]:
    """Welch two-sample t-test + Mann-Whitney U p-value for non-parametric robustness."""
    if len(a) < 2 or len(b) < 2:
        return {"t_stat": 0.0, "p_welch": 1.0, "p_mwu": 1.0, "cohens_d": 0.0}
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    t_stat, p_welch = stats.ttest_ind(arr_a, arr_b, equal_var=False)
    try:
        _, p_mwu = stats.mannwhitneyu(arr_a, arr_b, alternative="two-sided")
    except ValueError:
        p_mwu = 1.0
    pooled_sd = np.sqrt(0.5 * (arr_a.var(ddof=1) + arr_b.var(ddof=1)) + 1e-12)
    cohens_d = float((arr_a.mean() - arr_b.mean()) / pooled_sd)
    return {
        "t_stat": float(t_stat) if np.isfinite(t_stat) else 0.0,
        "p_welch": float(p_welch) if np.isfinite(p_welch) else 1.0,
        "p_mwu": float(p_mwu) if np.isfinite(p_mwu) else 1.0,
        "cohens_d": cohens_d,
    }


def benchmark_gpu_scaling(output_path: pathlib.Path) -> dict[str, Any]:
    """Measure throughput & peak VRAM scaling across CPU, cuda:0, and cuda:1."""
    batch_sizes = [32, 64, 128, 256, 512]
    devices = ["cpu"] + [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    rows: list[dict[str, Any]] = []

    for dev in devices:
        dev_label = torch.cuda.get_device_name(dev) if dev.startswith("cuda") else "CPU (32-thread)"
        for bsz in batch_sizes:
            if dev == "cpu" and bsz > 256:
                continue
            if dev.startswith("cuda"):
                torch.cuda.set_device(torch.device(dev))
                torch.cuda.reset_peak_memory_stats(dev)
            cfg = PPOConfig(
                method="gehc",
                regime="action_triggered_tv",
                seed=0,
                num_envs=bsz,
                rollout_steps=32,
                num_updates=6,
                minibatch_size=min(1024, bsz * 16),
            )
            res = run_experiment(cfg, device=dev)
            peak_mb = (
                float(torch.cuda.max_memory_allocated(dev) / (1024**2))
                if dev.startswith("cuda")
                else 0.0
            )
            row = {
                "device": dev,
                "device_name": dev_label,
                "num_envs": bsz,
                "steps_per_sec": res["summary"]["steps_per_sec"],
                "elapsed_s": res["summary"]["elapsed_s"],
                "peak_vram_mb": peak_mb,
            }
            rows.append(row)
            print(
                f"[gpu_scale] {dev} ({dev_label}) B={bsz:4d} -> "
                f"{row['steps_per_sec']:9.1f} steps/s | peak_vram={peak_mb:.1f} MiB",
                flush=True,
            )

    payload = {"rows": rows}
    output_path.write_text(json.dumps(payload, indent=2))
    return payload


def run_full_experimental_campaign(results_dir: pathlib.Path, seeds: int = 5) -> dict[str, Any]:
    """Run all 4 experimental suites + symbolic verification across dual GPUs."""
    results_dir.mkdir(parents=True, exist_ok=True)
    seed_list = list(range(seeds))

    # 0. Save SymPy verification report
    sym_results = [asdict(r) for r in run_all_symbolic_checks()]
    (results_dir / "symbolic_verification.json").write_text(json.dumps(sym_results, indent=2))

    # 1. Main 9 methods x 6 regimes x 5 seeds = 270 runs
    main_tasks: list[tuple[str, PPOConfig]] = []
    for regime in ALL_REGIMES:
        for method in ALL_METHODS:
            for s in seed_list:
                tag = f"main|{regime}|{method}|s{s}"
                main_tasks.append(
                    (
                        tag,
                        PPOConfig(
                            method=method,
                            regime=regime,
                            seed=s,
                            num_envs=128,
                            rollout_steps=64,
                            num_updates=75,
                            minibatch_size=1024,
                        ),
                    )
                )
    main_res = run_batch_parallel(main_tasks, workers_per_gpu=2, progress_label="main_matrix")
    (results_dir / "main_matrix.json").write_text(json.dumps(main_res, indent=2))

    # 2. GEHC Component Ablations: 6 variants x 4 adversarial regimes x 5 seeds = 120 runs
    ablation_variants: dict[str, dict[str, Any]] = {
        "gehc_full": {},
        "gehc_no_hindsight": {"gehc_use_hindsight": False},
        "gehc_no_gamma_progress": {"gehc_use_gamma_progress": False},
        "gehc_no_dual_shadow": {"gehc_use_dual_shadow": False},
        "gehc_no_geodesic": {"gehc_use_geodesic": False},
        "gehc_no_empowerment": {"gehc_use_empowerment_gate": False},
    }
    ablation_regimes = (
        "action_triggered_tv",
        "persistive_noise",
        "nonstationary_oscillator",
        "deceptive_hindsight_siphon",
    )
    abl_tasks: list[tuple[str, PPOConfig]] = []
    for regime in ablation_regimes:
        for vname, overrides in ablation_variants.items():
            for s in seed_list:
                tag = f"abl|{regime}|{vname}|s{s}"
                abl_tasks.append(
                    (
                        tag,
                        PPOConfig(
                            method="gehc",
                            regime=regime,
                            seed=s,
                            num_envs=128,
                            rollout_steps=64,
                            num_updates=75,
                            minibatch_size=1024,
                            mech_overrides=overrides,
                        ),
                    )
                )
    abl_res = run_batch_parallel(abl_tasks, workers_per_gpu=2, progress_label="gehc_ablations")
    (results_dir / "gehc_ablations.json").write_text(json.dumps(abl_res, indent=2))

    # 3. Adversarial Failure-Boundary Probes & Red-Team Breakpoint Sweeps
    probe_tasks: list[tuple[str, PPOConfig]] = []
    # 3A: Pre-update vs Post-update scoring bug & Clamping half-normal bias on gamma_progress
    for violate in (False, True):
        for s in seed_list:
            tag = f"probe_preorder|violate={violate}|s{s}"
            probe_tasks.append(
                (
                    tag,
                    PPOConfig(
                        method="gamma_progress",
                        regime="action_triggered_tv",
                        seed=s,
                        num_envs=128,
                        rollout_steps=64,
                        num_updates=75,
                        mech_overrides={"violate_pre_update_order": violate},
                    ),
                )
            )
    for clamp_nn in (False, True):
        for s in seed_list[:3]:
            tag = f"probe_clamp|clamp={clamp_nn}|s{s}"
            probe_tasks.append(
                (
                    tag,
                    PPOConfig(
                        method="gamma_progress",
                        regime="action_triggered_tv",
                        seed=s,
                        num_envs=128,
                        rollout_steps=64,
                        num_updates=75,
                        mech_overrides={"clamp_lp_nonnegative": clamp_nn},
                    ),
                )
            )
    # 3B: Gamma attentional-indifference sweep
    for ema_g in (0.50, 0.80, 0.90, 0.96, 0.99, 0.998):
        for s in seed_list[:3]:
            tag = f"probe_gamma|g={ema_g}|s{s}"
            probe_tasks.append(
                (
                    tag,
                    PPOConfig(
                        method="gamma_progress",
                        regime="action_triggered_tv",
                        seed=s,
                        num_envs=128,
                        rollout_steps=64,
                        num_updates=75,
                        mech_overrides={"ema_gamma": ema_g},
                    ),
                )
            )
    # 3C: Hindsight beta_KL bottleneck collapse sweep (on deceptive_hindsight_siphon & action_triggered_tv)
    for regime in ("action_triggered_tv", "deceptive_hindsight_siphon"):
        for beta_kl in (0.0005, 0.005, 0.05, 0.25, 1.0):
            for s in seed_list[:3]:
                tag = f"probe_beta|{regime}|beta={beta_kl}|s{s}"
                probe_tasks.append(
                    (
                        tag,
                        PPOConfig(
                            method="hindsight_curiosity",
                            regime=regime,
                            seed=s,
                            num_envs=128,
                            rollout_steps=64,
                            num_updates=75,
                            mech_overrides={"hindsight_beta_kl": beta_kl},
                        ),
                    )
                )
    # 3D: Red-Team Attacks Trying to BREAK GEHC!
    #   (i) Extreme TV noise amplitude sigma in {1.0, 2.0, 5.0, 10.0}
    for sig in (1.0, 2.0, 5.0, 10.0):
        for method in ("icm", "rnd", "gamma_progress", "gehc"):
            for s in seed_list[:3]:
                tag = f"redteam_sigma|{method}|sigma={sig}|s{s}"
                probe_tasks.append(
                    (
                        tag,
                        PPOConfig(
                            method=method,
                            regime="action_triggered_tv",
                            seed=s,
                            num_envs=128,
                            rollout_steps=64,
                            num_updates=75,
                            tv_noise_std=sig,
                        ),
                    )
                )
    #   (ii) Resonant & Slow Non-Stationary Oscillator period sweep (up to 2048 steps,
    #        deliberately exceeding world_slow's ~1100-step memory horizon per red-team H6!)
    for period in (32, 128, 512, 1024, 2048):
        for method in ("gamma_progress", "gehc"):
            for s in seed_list[:3]:
                tag = f"redteam_osc|{method}|period={period}|s{s}"
                probe_tasks.append(
                    (
                        tag,
                        PPOConfig(
                            method=method,
                            regime="nonstationary_oscillator",
                            seed=s,
                            num_envs=128,
                            rollout_steps=64,
                            num_updates=75,
                            oscillator_period=period,
                        ),
                    )
                )
    #   (iii-b) Capacity-matched baselines (hidden_dim=256, ~120K params matching GEHC; red-team H6)
    for regime in ("action_triggered_tv", "persistive_noise"):
        for method in ("gamma_progress", "hindsight_curiosity", "rnd"):
            for s in seed_list[:3]:
                tag = f"redteam_cap|{regime}|{method}_h256|s{s}"
                probe_tasks.append(
                    (
                        tag,
                        PPOConfig(
                            method=method,
                            regime=regime,
                            seed=s,
                            num_envs=128,
                            rollout_steps=64,
                            num_updates=75,
                            mech_overrides={"hidden_dim": 256},
                        ),
                    )
                )
    #   (iii) Extreme Persistive Autocorrelation Drift rho in {0.5, 0.85, 0.97, 0.995}
    for rho in (0.50, 0.85, 0.97, 0.995):
        for method in ("rnd", "hindsight_curiosity", "gehc"):
            for s in seed_list[:3]:
                tag = f"redteam_rho|{method}|rho={rho}|s{s}"
                probe_tasks.append(
                    (
                        tag,
                        PPOConfig(
                            method=method,
                            regime="persistive_noise",
                            seed=s,
                            num_envs=128,
                            rollout_steps=64,
                            num_updates=75,
                            persistive_rho=rho,
                        ),
                    )
                )

    #   (iv) Pure Reward-Free Intrinsic Exploration (ext_coef=0.0) across all 9 methods
    #        on the 3 hardest adversarial trap regimes (eliminates extrinsic bailout!)
    for regime in ("action_triggered_tv", "persistive_noise", "nonstationary_oscillator"):
        for method in ALL_METHODS:
            for s in seed_list[:3]:
                tag = f"rewardfree|{regime}|{method}|s{s}"
                probe_tasks.append(
                    (
                        tag,
                        PPOConfig(
                            method=method,
                            regime=regime,
                            seed=s,
                            num_envs=128,
                            rollout_steps=64,
                            num_updates=75,
                            ext_coef=0.0,
                            int_coef=1.0,
                        ),
                    )
                )

    probe_res = run_batch_parallel(probe_tasks, workers_per_gpu=2, progress_label="adversarial_probes")
    (results_dir / "adversarial_probes.json").write_text(json.dumps(probe_res, indent=2))

    # 4. Dual-GPU scaling benchmark
    gpu_scale = benchmark_gpu_scaling(results_dir / "gpu_scaling.json")

    return {
        "symbolic_count": len(sym_results),
        "main_count": len(main_res),
        "ablation_count": len(abl_res),
        "probe_count": len(probe_res),
        "gpu_scale_rows": len(gpu_scale["rows"]),
    }
