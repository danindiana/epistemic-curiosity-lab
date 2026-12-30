"""Run the in-repo pre-registered v2.5 reward-free CRN mechanistic Action-TV study (90 trials)."""

from __future__ import annotations

import argparse
import pathlib
import time

from epistemic_curiosity.runner import run_v2_5_rf_mechanistic


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run v2.5 pre-registered reward-free CRN mechanistic Action-TV study (90 trials)."
    )
    parser.add_argument("--results-dir", type=pathlib.Path, default=pathlib.Path("results"))
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--num-updates", type=int, default=55)
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    res = run_v2_5_rf_mechanistic(
        results_dir=args.results_dir,
        device=args.device,
        workers=args.workers,
        num_updates=args.num_updates,
        allow_dirty=args.allow_dirty,
    )
    dt = time.perf_counter() - t0
    print(f"\n=== V2.5 REWARD-FREE MECHANISTIC ATV STUDY COMPLETE in {dt:.1f}s ===")
    print(f"  total_trials: {res['total_trials']}")
    print(f"  archive: {res['archive']}")


if __name__ == "__main__":
    main()
