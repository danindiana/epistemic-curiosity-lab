"""Aggregate results, print statistical reports, and generate all 7 publication diagrams."""

from __future__ import annotations

import pathlib

from epistemic_curiosity.analysis import summarize_all
from epistemic_curiosity.envs import ALL_REGIMES
from epistemic_curiosity.mechanisms import ALL_METHODS
from epistemic_curiosity.plotting import generate_all_diagrams


def main() -> None:
    results_dir = pathlib.Path("results")
    diagrams_dir = pathlib.Path("diagrams")

    agg = summarize_all(results_dir)
    files = generate_all_diagrams(results_dir, diagrams_dir)
    print(f"Generated {len(files)} diagrams in {diagrams_dir}: {files}\n")

    table = agg["main_matrix"]["table"]
    print("=== MAIN MATRIX SUMMARY (Mean Episodic Coverage % | TV Trigger % | Key+Goal Solves | Epistemic AUROC) ===")
    for regime in ALL_REGIMES:
        print(f"\n--- Regime: {regime} ---")
        for method in ALL_METHODS:
            c = table[regime][method]
            cov = c["tail_episodic_coverage"]
            tv = c["tail_tv_trigger_rate"]
            goals = c["total_full_goals"]
            au = c["epistemic_auroc_mean"]
            au_s = f"{au['mean']:.3f}" if au["n"] > 0 else "  N/A"
            print(
                f"  {method:24s} | cov={cov['mean']*100:5.1f}% [{cov['ci_lo']*100:4.1f},{cov['ci_hi']*100:4.1f}] "
                f"| tv={tv['mean']*100:5.1f}% | goals={goals['mean']:7.1f} | auroc={au_s}"
            )


if __name__ == "__main__":
    main()
