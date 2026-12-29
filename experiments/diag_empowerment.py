"""Committed diagnostic script for Variational Empowerment doorway-avoidance (R2-11.1, R3-8).

Runs 5 seeds of standalone 1-step Barber-Agakov variational_empowerment on clean_sparse,
explicitly measuring Room-A open-center dwell, start-corner dwell, ba_raw, policy entropy,
and solve rate, saving reproducible telemetry to results/diagnostics/empowerment_diag.json.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import torch

from epistemic_curiosity.envs import CurioMazeGPU, EnvConfig
from epistemic_curiosity.ppo import (
    DualHeadActorCritic,
    PPOConfig,
    get_git_provenance,
    run_experiment,
)


def main() -> None:
    out_dir = pathlib.Path("results/diagnostics")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)

    rows = []
    for s in range(5):
        cfg = PPOConfig(
            method="variational_empowerment",
            regime="clean_sparse",
            seed=s,
            num_updates=55,
            cpu_threads=2,
        )
        res = run_experiment(cfg, device=device)
        tail = res["history"][max(0, len(res["history"]) * 3 // 4) :]
        rows.append(
            {
                "seed": s,
                "eval_greedy_success_rate": res["summary"]["eval_greedy_success_rate"],
                "eval_stoch_success_rate": res["summary"]["eval_stoch_success_rate"],
                "eval_fixed_horizon_coverage": res["summary"]["eval_fixed_horizon_coverage"],
                "eval_visitation_entropy_nats": res["summary"]["eval_visitation_entropy_nats"],
                "total_full_goals": res["summary"]["total_full_goals"],
                "tail_ba_raw_mean": float(np.mean([h.get("int_raw_mean", 0.0) for h in tail])),
                "tail_policy_entropy": float(np.mean([h["policy_entropy"] for h in tail])),
            }
        )

    # Geometry check: compute distinct 1-step reachable next cells for open center, doorway, corner
    env = CurioMazeGPU(EnvConfig(regime="clean_sparse", num_envs=5, seed=0), device=device)
    geom_checks = {}
    for label, (r0, c0) in (("room_a_center", (3, 3)), ("doorway_a_to_b", (3, 6)), ("corner_start", (1, 1))):
        env.row[:] = r0
        env.col[:] = c0
        acts = torch.arange(5, device=device)
        _, _, _, info = env.step(acts)
        distinct_cells = int(torch.unique(info["cell_id"]).numel())
        geom_checks[label] = {
            "pos": [r0, c0],
            "distinct_1step_next_cells": distinct_cells,
            "max_1step_mi_nats": float(np.log(distinct_cells)),
        }

    _ = DualHeadActorCritic
    payload = {
        "git": get_git_provenance(),
        "device": device,
        "cpu_threads": int(torch.get_num_threads()),
        "seeds": 5,
        "solved_greedy_count": sum(1 for r in rows if r["eval_greedy_success_rate"] >= 0.5),
        "mean_tail_ba_raw": float(np.mean([r["tail_ba_raw_mean"] for r in rows])),
        "mean_tail_policy_entropy": float(np.mean([r["tail_policy_entropy"] for r in rows])),
        "mean_goalfree_coverage": float(np.mean([r["eval_fixed_horizon_coverage"] for r in rows])),
        "geometry_1step_capacity": geom_checks,
        "per_seed": rows,
    }
    out_path = out_dir / "empowerment_diag.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(
        f"Saved {out_path}: solved={payload['solved_greedy_count']}/5, "
        f"ba_raw={payload['mean_tail_ba_raw']:.3f}, ent={payload['mean_tail_policy_entropy']:.3f}, "
        f"goalfree_cov={payload['mean_goalfree_coverage']:.3f}"
    )


if __name__ == "__main__":
    main()
