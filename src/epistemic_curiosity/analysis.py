"""Statistical aggregation, significance testing, and adversarial summary tables."""

from __future__ import annotations

import json
import pathlib
from collections import defaultdict
from typing import Any

from epistemic_curiosity.envs import ALL_REGIMES
from epistemic_curiosity.mechanisms import ALL_METHODS
from epistemic_curiosity.runner import bootstrap_ci, welch_test


def aggregate_main_matrix(main_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute bootstrap 95% CIs and Welch/MWU tests vs GEHC and baselines."""
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in main_results:
        if not r.get("ok"):
            continue
        cfg = r["config"]
        grouped[(cfg["regime"], cfg["method"])].append(r)

    metrics = (
        "tail_episodic_coverage",
        "episodic_coverage_auc",
        "final_mean_coverage",
        "tail_tv_trigger_rate",
        "tail_tv_dwell_rate",
        "tail_room_d_frac",
        "tail_room_cd_frac",
        "total_full_goals",
        "total_goals",
        "epistemic_auroc_mean",
        "steps_per_sec",
    )

    table: dict[str, dict[str, dict[str, Any]]] = {}
    for regime in ALL_REGIMES:
        table[regime] = {}
        for method in ALL_METHODS:
            runs = grouped.get((regime, method), [])
            cell: dict[str, Any] = {"n": len(runs)}
            for m in metrics:
                vals = [
                    float(r["summary"][m])
                    for r in runs
                    if r["summary"].get(m) is not None
                ]
                cell[m] = bootstrap_ci(vals)
            table[regime][method] = cell

    # Pairwise significance tests: GEHC vs every baseline per regime on key metrics
    sig_tests: dict[str, dict[str, dict[str, Any]]] = {}
    for regime in ALL_REGIMES:
        sig_tests[regime] = {}
        gehc_runs = grouped.get((regime, "gehc"), [])
        for method in ALL_METHODS:
            if method == "gehc":
                continue
            other_runs = grouped.get((regime, method), [])
            sig_tests[regime][method] = {
                "tail_episodic_coverage": welch_test(
                    [float(r["summary"]["tail_episodic_coverage"]) for r in gehc_runs],
                    [float(r["summary"]["tail_episodic_coverage"]) for r in other_runs],
                ),
                "tail_tv_trigger_rate": welch_test(
                    [float(r["summary"]["tail_tv_trigger_rate"]) for r in gehc_runs],
                    [float(r["summary"]["tail_tv_trigger_rate"]) for r in other_runs],
                ),
                "total_full_goals": welch_test(
                    [float(r["summary"]["total_full_goals"]) for r in gehc_runs],
                    [float(r["summary"]["total_full_goals"]) for r in other_runs],
                ),
            }

    return {"table": table, "significance_vs_gehc": sig_tests}


def aggregate_ablations(abl_results: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in abl_results:
        if not r.get("ok"):
            continue
        _, regime, variant, _ = r["tag"].split("|")
        grouped[(regime, variant)].append(r)

    out: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for (regime, variant), runs in grouped.items():
        out[regime][variant] = {
            "n": len(runs),
            "tail_episodic_coverage": bootstrap_ci(
                [float(r["summary"]["tail_episodic_coverage"]) for r in runs]
            ),
            "tail_tv_trigger_rate": bootstrap_ci(
                [float(r["summary"]["tail_tv_trigger_rate"]) for r in runs]
            ),
            "total_full_goals": bootstrap_ci(
                [float(r["summary"]["total_full_goals"]) for r in runs]
            ),
            "epistemic_auroc_mean": bootstrap_ci(
                [
                    float(r["summary"]["epistemic_auroc_mean"])
                    for r in runs
                    if r["summary"].get("epistemic_auroc_mean") is not None
                ]
            ),
        }
    return dict(out)


def aggregate_probes(probe_results: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in probe_results:
        if not r.get("ok"):
            continue
        parts = r["tag"].split("|")
        key = "|".join(parts[:-1])  # drop seed suffix
        grouped[key].append(r)

    out: dict[str, dict[str, Any]] = {}
    for key, runs in sorted(grouped.items()):
        out[key] = {
            "n": len(runs),
            "tail_episodic_coverage": bootstrap_ci(
                [float(r["summary"]["tail_episodic_coverage"]) for r in runs]
            ),
            "tail_tv_trigger_rate": bootstrap_ci(
                [float(r["summary"]["tail_tv_trigger_rate"]) for r in runs]
            ),
            "tail_tv_dwell_rate": bootstrap_ci(
                [float(r["summary"]["tail_tv_dwell_rate"]) for r in runs]
            ),
            "tail_room_cd_frac": bootstrap_ci(
                [float(r["summary"]["tail_room_cd_frac"]) for r in runs]
            ),
            "total_full_goals": bootstrap_ci(
                [float(r["summary"]["total_full_goals"]) for r in runs]
            ),
            "mean_int_tv": bootstrap_ci([float(r["summary"]["mean_int_tv"]) for r in runs]),
            "mean_int_non_tv": bootstrap_ci([float(r["summary"]["mean_int_non_tv"]) for r in runs]),
            "epistemic_auroc_mean": bootstrap_ci(
                [
                    float(r["summary"]["epistemic_auroc_mean"])
                    for r in runs
                    if r["summary"].get("epistemic_auroc_mean") is not None
                ]
            ),
        }
    return out


def summarize_all(results_dir: pathlib.Path) -> dict[str, Any]:
    main_raw = json.loads((results_dir / "main_matrix.json").read_text())
    abl_raw = json.loads((results_dir / "gehc_ablations.json").read_text())
    probe_raw = json.loads((results_dir / "adversarial_probes.json").read_text())
    sym_raw = json.loads((results_dir / "symbolic_verification.json").read_text())
    gpu_raw = json.loads((results_dir / "gpu_scaling.json").read_text())

    summary = {
        "symbolic_verification": sym_raw,
        "main_matrix": aggregate_main_matrix(main_raw),
        "gehc_ablations": aggregate_ablations(abl_raw),
        "adversarial_probes": aggregate_probes(probe_raw),
        "gpu_scaling": gpu_raw,
    }
    (results_dir / "aggregated_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    s = summarize_all(pathlib.Path("results"))
    print("Wrote results/aggregated_summary.json cleanly.")
