"""Committed hardware reproducer matching the EXACT failing gpu_scaling B=32 config (R3-8.1).

Replicates the exact benchmark_gpu_scaling B=32 GEHC+PPO configuration (num_envs=32,
rollout_steps=32, num_updates=6, minibatch_size=512, obs_rms_warmup_steps=0, eval_episodes=0)
across 25 seeds on CPU, cuda:0, and cuda:1, saving results to results/diagnostics/cuda1_repro.json.
"""

from __future__ import annotations

import json
import pathlib

import torch

from epistemic_curiosity.ppo import PPOConfig, get_git_provenance, run_experiment


def main() -> None:
    out_dir = pathlib.Path("results/diagnostics")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)

    devices = ["cpu"] + [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    results: list[dict[str, object]] = []

    for dev in devices:
        dev_name = torch.cuda.get_device_name(dev) if dev.startswith("cuda") else "CPU"
        n_trials = 25 if dev.startswith("cuda") else 5
        passed = 0
        errors: list[dict[str, object]] = []
        for s in range(n_trials):
            cfg = PPOConfig(
                method="gehc",
                regime="action_triggered_tv",
                seed=s,
                num_envs=32,
                rollout_steps=32,
                num_updates=6,
                minibatch_size=512,
                obs_rms_warmup_steps=0,
                eval_episodes=0,
                cpu_threads=2,
            )
            try:
                run_experiment(cfg, device=dev)
                passed += 1
            except Exception as exc:  # noqa: BLE001
                errors.append({"seed": s, "error": f"{type(exc).__name__}: {exc}"})
        row = {
            "device": dev,
            "device_name": dev_name,
            "config": "exact_gpu_scaling_B32_gehc",
            "trials": n_trials,
            "passed": passed,
            "failed": n_trials - passed,
            "errors": errors,
        }
        results.append(row)
        print(f"[repro_cuda1] {dev} ({dev_name}): {passed}/{n_trials} passed | errors={errors}")

    payload = {
        "git": get_git_provenance(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda or "none",
        "cpu_threads": int(torch.get_num_threads()),
        "devices": results,
    }
    out_path = out_dir / "cuda1_repro.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
