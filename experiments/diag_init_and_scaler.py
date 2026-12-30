"""Committed Round-5 diagnostic: architecture-invariant separate_int_critic & scaler sigma (R5-1, R5-3).

Tests two Round-5 mechanistic questions cleanly with architecture-invariant initialization:
  1. With separate_int_critic=False vs True sharing BIT-IDENTICAL initial weights for trunk/actor/
     critic_ext/critic_int (via init_seed), does decoupling V_int actually rescue GEHC on
     persistive_noise, or was v2.2's 2/10 -> 7/10 jump purely an initialization RNG shift?
  2. Does RunningReturnScaler's sigma collapse toward 1e-3 on constant_bonus (inflating scaled
     intrinsic rewards and v_loss_int) even under a decoupled separate_int_critic=True?
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
from scipy import stats

from epistemic_curiosity.ppo import PPOConfig, get_git_provenance, run_experiment


def main() -> None:
    out_dir = pathlib.Path("results/diagnostics")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"

    # 1. Architecture-invariant shared vs separate V_int critic on GEHC persistive_noise (10 seeds)
    shared_rows, sep_rows = [], []
    for s in range(10):
        r_sh = run_experiment(
            PPOConfig(
                method="gehc",
                regime="persistive_noise",
                seed=s,
                init_seed=s,
                num_updates=55,
                separate_int_critic=False,
            ),
            device=device,
        )["summary"]
        r_sp = run_experiment(
            PPOConfig(
                method="gehc",
                regime="persistive_noise",
                seed=s,
                init_seed=s,
                num_updates=55,
                separate_int_critic=True,
            ),
            device=device,
        )["summary"]
        shared_rows.append(
            {
                "seed": s,
                "solved_greedy": r_sh["solved_greedy"],
                "p_int_tv": r_sh["tail_p_interact_given_tv"],
                "v_loss_int": r_sh["tail_v_loss_int"],
                "v_loss_ext": r_sh["tail_v_loss_ext"],
                "scaler_std": r_sh["tail_int_scaler_std"],
            }
        )
        sep_rows.append(
            {
                "seed": s,
                "solved_greedy": r_sp["solved_greedy"],
                "p_int_tv": r_sp["tail_p_interact_given_tv"],
                "v_loss_int": r_sp["tail_v_loss_int"],
                "v_loss_ext": r_sp["tail_v_loss_ext"],
                "scaler_std": r_sp["tail_int_scaler_std"],
            }
        )

    k_sh = sum(1 for r in shared_rows if r["solved_greedy"])
    k_sp = sum(1 for r in sep_rows if r["solved_greedy"])
    _, p_critic = stats.fisher_exact([[k_sh, 10 - k_sh], [k_sp, 10 - k_sp]])

    # 2. Constant bonus scaler-sigma diagnostic (5 seeds, shared vs separate critic)
    cb_rows = []
    for sep in (False, True):
        for s in range(5):
            r_cb = run_experiment(
                PPOConfig(
                    method="constant_bonus",
                    regime="persistive_noise",
                    seed=s,
                    init_seed=s,
                    num_updates=55,
                    separate_int_critic=sep,
                ),
                device=device,
            )["summary"]
            cb_rows.append(
                {
                    "separate_int_critic": sep,
                    "seed": s,
                    "solved_greedy": r_cb["solved_greedy"],
                    "v_loss_int": r_cb["tail_v_loss_int"],
                    "v_loss_ext": r_cb["tail_v_loss_ext"],
                    "scaler_std": r_cb["tail_int_scaler_std"],
                    "scaled_abs_mean": r_cb["tail_int_scaled_abs_mean"],
                }
            )

    payload = {
        "git": get_git_provenance(),
        "device": device,
        "gehc_persistive_init_matched": {
            "shared_solved": k_sh,
            "separate_solved": k_sp,
            "n": 10,
            "fisher_p": float(p_critic),
            "shared_mean_p_int_tv": float(np.mean([r["p_int_tv"] for r in shared_rows])),
            "separate_mean_p_int_tv": float(np.mean([r["p_int_tv"] for r in sep_rows])),
            "shared_mean_v_loss_int": float(np.mean([r["v_loss_int"] for r in shared_rows])),
            "separate_mean_v_loss_int": float(np.mean([r["v_loss_int"] for r in sep_rows])),
            "shared_per_seed": shared_rows,
            "separate_per_seed": sep_rows,
        },
        "constant_bonus_scaler_diag": {
            "shared_solved": sum(1 for r in cb_rows if not r["separate_int_critic"] and r["solved_greedy"]),
            "separate_solved": sum(1 for r in cb_rows if r["separate_int_critic"] and r["solved_greedy"]),
            "mean_scaler_std": float(np.mean([r["scaler_std"] for r in cb_rows])),
            "mean_scaled_abs_reward": float(np.mean([r["scaled_abs_mean"] for r in cb_rows])),
            "mean_v_loss_int": float(np.mean([r["v_loss_int"] for r in cb_rows])),
            "mean_v_loss_ext": float(np.mean([r["v_loss_ext"] for r in cb_rows])),
            "per_run": cb_rows,
        },
    }
    out_path = out_dir / "init_and_scaler_diag.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(
        f"Saved {out_path} | init-matched GEHC shared={k_sh}/10 vs sep={k_sp}/10 (p={p_critic:.3f}) | "
        f"const_bonus scaler_std={payload['constant_bonus_scaler_diag']['mean_scaler_std']:.5f}, "
        f"scaled_abs={payload['constant_bonus_scaler_diag']['mean_scaled_abs_reward']:.2f}"
    )


if __name__ == "__main__":
    main()
