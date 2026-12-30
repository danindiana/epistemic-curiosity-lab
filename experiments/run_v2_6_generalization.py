"""CLI entrypoint for the pre-registered v2.6 generalization suite (HPO -> tuned N=30 -> nine-room N=30)."""

from __future__ import annotations

import argparse
import json
import pathlib
import time

from epistemic_curiosity.runner import run_v2_6_generalization


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Epistemic Curiosity Lab v2.6 generalization suite.")
    parser.add_argument("--results-dir", type=pathlib.Path, default=pathlib.Path("results"))
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--stages", type=str, default="ABC")
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    summary = run_v2_6_generalization(
        args.results_dir,
        device=args.device,
        workers=args.workers,
        allow_dirty=args.allow_dirty,
        stages=args.stages,
    )
    print(f"\n=== V2.6 GENERALIZATION SUITE COMPLETE in {time.perf_counter() - t0:.1f}s ===", flush=True)
    print(json.dumps({m: v["selected_config_id"] for m, v in summary["selection"].items()}), flush=True)
    print(f"total_trials: {summary['total_trials']}", flush=True)


if __name__ == "__main__":
    main()
