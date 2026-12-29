"""Aggregate v2 single-GPU JSONL results, print Wilson CI + IQM tables, and render all 7 diagrams."""

from __future__ import annotations

import pathlib

from epistemic_curiosity.analysis import summarize_v2_all
from epistemic_curiosity.campaign import PRIMARY_METHODS, PRIMARY_REGIMES, REWARD_FREE_REGIMES
from epistemic_curiosity.plotting import generate_all_diagrams


def main() -> None:
    results_dir = pathlib.Path("results")
    diagrams_dir = pathlib.Path("diagrams")

    agg = summarize_v2_all(results_dir)
    files = generate_all_diagrams(results_dir, diagrams_dir)
    print(f"Generated {len(files)} diagrams in {diagrams_dir}: {files}\n")

    print("=== MAIN MATRIX: GREEDY SOLVE RATE (Wilson 95% CI) | P(INTERACT|TV) | FIXED-HORIZON COV ===")
    for reg in PRIMARY_REGIMES:
        print(f"\n[{reg}]")
        for m in PRIMARY_METHODS:
            c = agg["main_matrix"][reg][m]
            sr = c["solve_rate_greedy"]
            pi = c["tail_p_interact_given_tv"]
            fh = c["eval_fixed_horizon_coverage"]
            st = c["steps_to_first_solve"]
            print(
                f"  {m:22s} | solve={sr['k']:2d}/{sr['n']:2d} ({sr['rate']*100:5.1f}% [{sr['ci_lo']*100:4.1f},{sr['ci_hi']*100:4.1f}]) "
                f"| P(int|TV)={pi['iqm']:.3f} | fh_cov={fh['iqm']*100:4.1f}% | 1st_solve_IQM={st['iqm']/1000:5.1f}k"
            )

    print("\n=== REWARD-FREE EXPLORATION (ext_coef=0.0): FIXED-HORIZON COV | ENTROPY | P(INTERACT|TV) ===")
    for reg in REWARD_FREE_REGIMES:
        print(f"\n[{reg}]")
        for m in PRIMARY_METHODS:
            c = agg["reward_free"][reg][m]
            fh = c["eval_fixed_horizon_coverage"]
            ent = c["eval_visitation_entropy_nats"]
            pi = c["tail_p_interact_given_tv"]
            print(
                f"  {m:22s} | fh_cov={fh['iqm']*100:5.1f}% [{fh['ci_lo']*100:4.1f},{fh['ci_hi']*100:4.1f}] "
                f"| H={ent['iqm']:.2f} nats | P(int|TV)={pi['iqm']:.3f}"
            )


if __name__ == "__main__":
    main()
