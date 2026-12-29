"""CLI entrypoint to run the complete dual-GPU Epistemic Curiosity Lab experimental campaign."""

from __future__ import annotations

import argparse
import pathlib
import time

from epistemic_curiosity.runner import run_full_experimental_campaign


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Epistemic Curiosity Lab dual-GPU suite.")
    parser.add_argument(
        "--results-dir",
        type=pathlib.Path,
        default=pathlib.Path("results"),
        help="Directory to write structured JSON results.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=5,
        help="Number of random seeds per (method, regime) cell.",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    summary = run_full_experimental_campaign(args.results_dir, seeds=args.seeds)
    elapsed = time.perf_counter() - t0
    print(f"\n=== FULL CAMPAIGN COMPLETE in {elapsed:.1f}s ===", flush=True)
    for k, v in summary.items():
        print(f"  {k}: {v}", flush=True)


if __name__ == "__main__":
    main()
