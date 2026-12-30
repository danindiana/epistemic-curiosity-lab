"""CLI entrypoint for the pre-registered v2.4 N=30 mechanistic ATV test (R7-2.1, 90 trials)."""

from __future__ import annotations

import argparse
import pathlib
import time

from epistemic_curiosity.runner import run_v2_4_mechanistic


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Epistemic Curiosity Lab v2.4 mechanistic ATV test.")
    parser.add_argument("--results-dir", type=pathlib.Path, default=pathlib.Path("results"))
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--num-updates", type=int, default=55)
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    summary = run_v2_4_mechanistic(
        args.results_dir,
        device=args.device,
        workers=args.workers,
        num_updates=args.num_updates,
        allow_dirty=args.allow_dirty,
    )
    elapsed = time.perf_counter() - t0
    print(f"\n=== V2.4 MECHANISTIC ATV TEST COMPLETE in {elapsed:.1f}s ===", flush=True)
    for k, v in summary.items():
        print(f"  {k}: {v}", flush=True)


if __name__ == "__main__":
    main()
