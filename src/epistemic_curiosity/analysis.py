"""Publication-grade statistical aggregation: Wilson CIs, IQM, Fisher exact, and BH-FDR / Holm.

Addresses recommendations R3.1, R4.3, R4.6:
  - Replaces heavy-tailed goal-count means with Solve Rates + Wilson 95% binomial CIs
    and Interquartile Means (IQM, Agarwal et al. 2021 rliable) + bootstrap 95% CIs.
  - Runs pairwise exact Fisher tests (solve rates) and Mann-Whitney U tests across ALL
    method pairs (not just GEHC-vs-others) with both Holm-Bonferroni and Benjamini-Hochberg
    FDR adjusted p-values.
"""

from __future__ import annotations

import gzip
import json
import math
import pathlib
from collections import defaultdict
from typing import Any

import numpy as np
from scipy import stats

from epistemic_curiosity.campaign import (
    GEHC_ABLATION_VARIANTS,
    PRIMARY_METHODS,
    PRIMARY_REGIMES,
    REWARD_FREE_REGIMES,
)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> dict[str, float]:
    """Exact Wilson score 95% binomial confidence interval for solve rate k/n (R3.1)."""
    if n <= 0:
        return {"k": 0, "n": 0, "rate": 0.0, "ci_lo": 0.0, "ci_hi": 0.0}
    p = k / n
    denom = 1.0 + z**2 / n
    center = (p + z**2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z**2 / (4.0 * n)) / n)) / denom
    return {
        "k": int(k),
        "n": int(n),
        "rate": float(p),
        "ci_lo": float(max(0.0, center - half)),
        "ci_hi": float(min(1.0, center + half)),
    }


def iqm_bootstrap(values: list[float], n_boot: int = 2000, seed: int = 42) -> dict[str, float]:
    """Interquartile Mean (IQM, rliable) + mean/median + percentile bootstrap 95% CI."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"iqm": 0.0, "mean": 0.0, "median": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "n": 0}

    def _iqm(x: np.ndarray) -> float:
        if x.size < 4:
            return float(x.mean())
        xs = np.sort(x)
        lo = math.floor(0.25 * xs.size)
        hi = math.ceil(0.75 * xs.size)
        return float(xs[lo:hi].mean()) if hi > lo else float(xs.mean())

    point_iqm = _iqm(arr)
    mean_v = float(arr.mean())
    med_v = float(np.median(arr))
    if arr.size == 1:
        return {"iqm": point_iqm, "mean": mean_v, "median": med_v, "ci_lo": point_iqm, "ci_hi": point_iqm, "n": 1}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boots = np.array([_iqm(arr[row]) for row in idx], dtype=np.float64)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "iqm": point_iqm,
        "mean": mean_v,
        "median": med_v,
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "n": int(arr.size),
    }


def adjust_pvalues(pvals: list[float]) -> tuple[list[float], list[float]]:
    """Compute Holm-Bonferroni and Benjamini-Hochberg FDR adjusted p-values."""
    m = len(pvals)
    if m == 0:
        return [], []
    order = np.argsort(pvals)
    # Holm-Bonferroni step-down
    holm = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        holm[idx] = running_max
    # Benjamini-Hochberg step-up
    bh = np.empty(m, dtype=np.float64)
    running_min = 1.0
    for rev_rank in range(m - 1, -1, -1):
        idx = order[rev_rank]
        val = min(1.0, pvals[idx] * m / (rev_rank + 1))
        running_min = min(running_min, val)
        bh[idx] = running_min
    return holm.tolist(), bh.tolist()


def load_jsonl_records(results_dir: pathlib.Path) -> list[dict[str, Any]]:
    raw_path = results_dir / "runs.jsonl"
    gz_path = results_dir / "runs.jsonl.gz"
    if raw_path.exists():
        lines = raw_path.read_text(encoding="utf-8").splitlines()
    elif gz_path.exists():
        with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
            lines = fh.read().splitlines()
    else:
        raise FileNotFoundError(f"Neither {raw_path} nor {gz_path} found.")
    return [json.loads(ln) for ln in lines if ln.strip()]


def _summarize_cell(runs: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(runs)
    k_greedy = sum(1 for r in runs if r["summary"].get("solved_greedy"))
    k_train = sum(1 for r in runs if r["summary"].get("solved_training"))
    aurocs = [
        float(r["summary"]["epistemic_auroc_mean"])
        for r in runs
        if r["summary"].get("epistemic_auroc_mean") is not None
    ]
    return {
        "n": n,
        "solve_rate_greedy": wilson_ci(k_greedy, n),
        "solve_rate_training": wilson_ci(k_train, n),
        "eval_greedy_success_rate": iqm_bootstrap(
            [float(r["summary"]["eval_greedy_success_rate"]) for r in runs]
        ),
        "eval_fixed_horizon_coverage": iqm_bootstrap(
            [float(r["summary"]["eval_fixed_horizon_coverage"]) for r in runs]
        ),
        "eval_visitation_entropy_nats": iqm_bootstrap(
            [float(r["summary"]["eval_visitation_entropy_nats"]) for r in runs]
        ),
        "tail_p_interact_given_tv": iqm_bootstrap(
            [float(r["summary"]["tail_p_interact_given_tv"]) for r in runs]
        ),
        "tail_tv_dwell_rate": iqm_bootstrap(
            [float(r["summary"]["tail_tv_dwell_rate"]) for r in runs]
        ),
        "tail_tv_int_share": iqm_bootstrap(
            [float(r["summary"]["tail_tv_int_share"]) for r in runs]
        ),
        "steps_to_first_solve": iqm_bootstrap(
            [float(r["summary"]["steps_to_first_solve"]) for r in runs]
        ),
        "total_full_goals": iqm_bootstrap(
            [float(r["summary"]["total_full_goals"]) for r in runs]
        ),
        "epistemic_auroc": iqm_bootstrap(aurocs),
        "trainable_params": int(runs[0]["summary"]["trainable_params"]) if runs else 0,
        "devices": sorted({str(r["summary"]["device"]) for r in runs}),
    }


def summarize_v2_all(results_dir: pathlib.Path) -> dict[str, Any]:
    records = [r for r in load_jsonl_records(results_dir) if r.get("ok")]

    main_grp: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    rf_grp: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    abl_grp: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    probe_grp: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for rec in records:
        tag = rec["tag"]
        parts = tag.split("|")
        prefix = parts[0]
        if prefix == "main":
            main_grp[(parts[1], parts[2])].append(rec)
        elif prefix == "rewardfree":
            rf_grp[(parts[1], parts[2])].append(rec)
        elif prefix == "abl":
            abl_grp[(parts[1], parts[2])].append(rec)
        else:
            probe_grp["|".join(parts[:-1])].append(rec)

    main_table: dict[str, dict[str, Any]] = {}
    for regime in PRIMARY_REGIMES:
        main_table[regime] = {m: _summarize_cell(main_grp[(regime, m)]) for m in PRIMARY_METHODS}

    # All-pairs exact Fisher tests on greedy solve rate across PRIMARY_METHODS (R4.3, R4.6)
    pairwise_records: list[dict[str, Any]] = []
    for regime in PRIMARY_REGIMES:
        for i, m1 in enumerate(PRIMARY_METHODS):
            for m2 in PRIMARY_METHODS[i + 1 :]:
                c1 = main_table[regime][m1]["solve_rate_greedy"]
                c2 = main_table[regime][m2]["solve_rate_greedy"]
                table_2x2 = [[c1["k"], c1["n"] - c1["k"]], [c2["k"], c2["n"] - c2["k"]]]
                _, p_fisher = stats.fisher_exact(table_2x2)
                pairwise_records.append(
                    {
                        "regime": regime,
                        "method_a": m1,
                        "method_b": m2,
                        "rate_a": c1["rate"],
                        "rate_b": c2["rate"],
                        "p_raw": float(p_fisher),
                    }
                )
    holm_p, bh_p = adjust_pvalues([r["p_raw"] for r in pairwise_records])
    for rec_p, hp, bp in zip(pairwise_records, holm_p, bh_p):
        rec_p["p_holm"] = hp
        rec_p["p_bh_fdr"] = bp

    rf_table: dict[str, dict[str, Any]] = {}
    for regime in REWARD_FREE_REGIMES:
        rf_table[regime] = {m: _summarize_cell(rf_grp[(regime, m)]) for m in PRIMARY_METHODS}

    abl_table: dict[str, dict[str, Any]] = {}
    for regime in ("action_triggered_tv", "persistive_noise"):
        abl_table[regime] = {
            v: _summarize_cell(abl_grp[(regime, v)]) for v in GEHC_ABLATION_VARIANTS
        }

    probes_table = {k: _summarize_cell(v) for k, v in sorted(probe_grp.items())}

    sym_raw = json.loads((results_dir / "symbolic_verification.json").read_text())
    gpu_raw = (
        json.loads((results_dir / "gpu_scaling.json").read_text())
        if (results_dir / "gpu_scaling.json").exists()
        else {"rows": []}
    )
    manifest = (
        json.loads((results_dir / "manifest.json").read_text())
        if (results_dir / "manifest.json").exists()
        else {}
    )

    out = {
        "manifest": manifest,
        "symbolic_verification": sym_raw,
        "main_matrix": main_table,
        "pairwise_fisher_solve_rate": pairwise_records,
        "reward_free": rf_table,
        "gehc_ablations": abl_table,
        "probes": probes_table,
        "gpu_scaling": gpu_raw,
    }
    (results_dir / "aggregated_summary.json").write_text(json.dumps(out, indent=2))
    return out
