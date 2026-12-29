"""Audit all dual-GPU JSON results for failed/anomalous trials, repair on cuda:0, and generate diagrams."""

from __future__ import annotations

import json
import math
import pathlib
from typing import Any

from epistemic_curiosity.analysis import summarize_all
from epistemic_curiosity.plotting import generate_all_diagrams
from epistemic_curiosity.ppo import PPOConfig
from epistemic_curiosity.runner import benchmark_gpu_scaling, run_batch_parallel


def _needs_repair(rec: dict[str, Any]) -> str | None:
    if not rec.get("ok"):
        return f"error:{rec.get('error', '')[:60]}"
    s = rec.get("summary", {})
    au = s.get("epistemic_auroc_mean")
    if au is not None and (not math.isfinite(au) or au < -1e-6 or au > 1.0 + 1e-6):
        return f"bad_auroc:{au}"
    for h in rec.get("history", []):
        hau = h.get("epistemic_auroc", -1.0)
        if hau >= 0.0 and (not math.isfinite(hau) or hau > 1.0 + 1e-6):
            return f"bad_hist_auroc:{hau}"
    for k, v in s.items():
        if isinstance(v, float) and not math.isfinite(v):
            return f"nonfinite:{k}"
    return None


def _tag_to_config(tag: str) -> PPOConfig:
    """Reconstruct exact PPOConfig from task tag for failed trials (which lacked config dict)."""
    parts = tag.split("|")
    prefix = parts[0]
    if prefix == "main":
        _, regime, method, s_str = parts
        return PPOConfig(
            method=method,
            regime=regime,
            seed=int(s_str[1:]),
            num_envs=128,
            rollout_steps=64,
            num_updates=75,
            minibatch_size=1024,
        )
    if prefix == "abl":
        _, regime, vname, s_str = parts
        overrides_map = {
            "gehc_full": {},
            "gehc_no_hindsight": {"gehc_use_hindsight": False},
            "gehc_no_gamma_progress": {"gehc_use_gamma_progress": False},
            "gehc_no_dual_shadow": {"gehc_use_dual_shadow": False},
            "gehc_no_geodesic": {"gehc_use_geodesic": False},
            "gehc_no_empowerment": {"gehc_use_empowerment_gate": False},
        }
        return PPOConfig(
            method="gehc",
            regime=regime,
            seed=int(s_str[1:]),
            num_envs=128,
            rollout_steps=64,
            num_updates=75,
            minibatch_size=1024,
            mech_overrides=overrides_map[vname],
        )
    if prefix == "probe_preorder":
        violate = parts[1].split("=")[1] == "True"
        return PPOConfig(
            method="gamma_progress",
            regime="action_triggered_tv",
            seed=int(parts[2][1:]),
            num_envs=128,
            rollout_steps=64,
            num_updates=75,
            mech_overrides={"violate_pre_update_order": violate},
        )
    if prefix == "probe_clamp":
        clamp = parts[1].split("=")[1] == "True"
        return PPOConfig(
            method="gamma_progress",
            regime="action_triggered_tv",
            seed=int(parts[2][1:]),
            num_envs=128,
            rollout_steps=64,
            num_updates=75,
            mech_overrides={"clamp_lp_nonnegative": clamp},
        )
    if prefix == "probe_gamma":
        ema_g = float(parts[1].split("=")[1])
        return PPOConfig(
            method="gamma_progress",
            regime="action_triggered_tv",
            seed=int(parts[2][1:]),
            num_envs=128,
            rollout_steps=64,
            num_updates=75,
            mech_overrides={"ema_gamma": ema_g},
        )
    if prefix == "probe_beta":
        regime = parts[1]
        beta = float(parts[2].split("=")[1])
        return PPOConfig(
            method="hindsight_curiosity",
            regime=regime,
            seed=int(parts[3][1:]),
            num_envs=128,
            rollout_steps=64,
            num_updates=75,
            mech_overrides={"hindsight_beta_kl": beta},
        )
    if prefix == "redteam_sigma":
        method = parts[1]
        sig = float(parts[2].split("=")[1])
        return PPOConfig(
            method=method,
            regime="action_triggered_tv",
            seed=int(parts[3][1:]),
            num_envs=128,
            rollout_steps=64,
            num_updates=75,
            tv_noise_std=sig,
        )
    if prefix == "redteam_osc":
        method = parts[1]
        period = int(parts[2].split("=")[1])
        return PPOConfig(
            method=method,
            regime="nonstationary_oscillator",
            seed=int(parts[3][1:]),
            num_envs=128,
            rollout_steps=64,
            num_updates=75,
            oscillator_period=period,
        )
    if prefix == "redteam_cap":
        regime = parts[1]
        method = parts[2].replace("_h256", "")
        return PPOConfig(
            method=method,
            regime=regime,
            seed=int(parts[3][1:]),
            num_envs=128,
            rollout_steps=64,
            num_updates=75,
            mech_overrides={"hidden_dim": 256},
        )
    if prefix == "redteam_rho":
        method = parts[1]
        rho = float(parts[2].split("=")[1])
        return PPOConfig(
            method=method,
            regime="persistive_noise",
            seed=int(parts[3][1:]),
            num_envs=128,
            rollout_steps=64,
            num_updates=75,
            persistive_rho=rho,
        )
    if prefix == "rewardfree":
        _, regime, method, s_str = parts
        return PPOConfig(
            method=method,
            regime=regime,
            seed=int(s_str[1:]),
            num_envs=128,
            rollout_steps=64,
            num_updates=75,
            ext_coef=0.0,
            int_coef=1.0,
        )
    raise ValueError(f"Unrecognized tag format: {tag}")


def repair_file(path: pathlib.Path) -> tuple[int, int]:
    data: list[dict[str, Any]] = json.loads(path.read_text())
    bad_indices: list[tuple[int, str, PPOConfig]] = []
    for i, rec in enumerate(data):
        reason = _needs_repair(rec)
        if reason is not None:
            cfg = PPOConfig(**rec["config"]) if "config" in rec else _tag_to_config(rec["tag"])
            bad_indices.append((i, reason, cfg))

    if not bad_indices:
        print(f"[audit] {path.name}: {len(data)}/{len(data)} clean (0 repairs needed)")
        return len(data), 0

    print(f"[audit] {path.name}: repairing {len(bad_indices)}/{len(data)} cuda:1 glitch trials on cuda:0...")
    tasks = [(data[i]["tag"], cfg) for i, _, cfg in bad_indices]
    repaired = run_batch_parallel(tasks, devices=["cuda:0"], workers_per_gpu=2, progress_label=f"repair_{path.stem}")
    by_tag = {r["tag"]: r for r in repaired}

    for i, reason, _ in bad_indices:
        tag = data[i]["tag"]
        new_rec = by_tag[tag]
        new_reason = _needs_repair(new_rec)
        assert new_reason is None, f"Repair failed for {tag}: {new_reason}"
        data[i] = new_rec
        print(f"  [repaired] {tag} (was {reason}) -> ok on {new_rec['device']}")

    path.write_text(json.dumps(data, indent=2))
    return len(data), len(bad_indices)


def main() -> None:
    results_dir = pathlib.Path("results")
    diagrams_dir = pathlib.Path("diagrams")
    total_repaired = 0
    for name in ("main_matrix.json", "gehc_ablations.json", "adversarial_probes.json"):
        _, n_rep = repair_file(results_dir / name)
        total_repaired += n_rep
    print(f"\n[audit] Total repaired trials across all suites: {total_repaired}")
    if not (results_dir / "gpu_scaling.json").exists():
        benchmark_gpu_scaling(results_dir / "gpu_scaling.json")
    summarize_all(results_dir)
    files = generate_all_diagrams(results_dir, diagrams_dir)
    print(f"[diagrams] Generated {len(files)} diagrams: {files}")


if __name__ == "__main__":
    main()
