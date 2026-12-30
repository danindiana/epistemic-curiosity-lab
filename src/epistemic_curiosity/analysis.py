"""Publication-grade statistical aggregation: Wilson CIs, IQM, Kaplan-Meier, Fisher, & Mann-Whitney.

Addresses R3.1, R4.3, R4.6, R2-6.1, R2-7.1, R2-13.1–R2-13.4:
  - Solve Rates + Wilson 95% binomial CIs alongside continuous stochastic success IQM.
  - Interquartile Means (IQM, Agarwal et al. 2021 rliable) + bootstrap 95% CIs.
  - Exact Kaplan-Meier median & conditional solver median for right-censored steps_to_first_solve.
  - Pre-declared 12-contrast primary Fisher family + 180 all-pairs secondary Fisher table
    (Holm-Bonferroni & Benjamini-Hochberg FDR).
  - Mann-Whitney U + BH-FDR on behavioral P(INTERACT | TV) and Fisher tests on all ablations & probes.
  - Cleanly summarizes optional v2.1 supplemental archive (runs_v2_1_supplement.jsonl.gz) in a
    separate provenance-isolated section without mixing commit SHAs into v2 tables.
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
    CONFIRMATORY_CONTRASTS,
    CONFIRMATORY_INIT_SEEDS,
    CONFIRMATORY_METHODS,
    CONFIRMATORY_REGIMES,
    GEHC_ABLATION_VARIANTS,
    GENERALIZATION_CONTRASTS,
    HPO_METHODS,
    MECHANISTIC_ARMS,
    MECHANISTIC_CONTRASTS,
    NINE_ROOM_REGIMES,
    PRIMARY_METHODS,
    PRIMARY_REGIMES,
    REWARD_FREE_REGIMES,
    RF_MECHANISTIC_ARMS,
    RF_MECHANISTIC_CONTRASTS,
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


def kaplan_meier_time_to_solve(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Proper right-censored survival summary for steps_to_first_solve (R2-13.3)."""
    if not runs:
        return {"n": 0, "solved_fraction": 0.0, "km_median": None, "cond_median_solvers": None}
    events = [
        (float(r["summary"]["steps_to_first_solve"]), not bool(r["summary"].get("censored_first_solve", False)))
        for r in runs
    ]
    n = len(events)
    solved_times = sorted(t for t, ev in events if ev)
    solved_frac = len(solved_times) / n
    cond_med = float(np.median(solved_times)) if solved_times else None

    # Standard product-limit Kaplan-Meier survival curve S(t) = P(T > t)
    events.sort(key=lambda x: x[0])
    at_risk = n
    surv = 1.0
    km_med: float | None = None
    i = 0
    while i < n:
        t = events[i][0]
        d = 0
        c = 0
        while i < n and events[i][0] == t:
            if events[i][1]:
                d += 1
            else:
                c += 1
            i += 1
        if d > 0 and at_risk > 0:
            surv *= 1.0 - d / at_risk
            if km_med is None and surv <= 0.5:
                km_med = float(t)
        at_risk -= d + c

    return {
        "n": n,
        "solved_fraction": float(solved_frac),
        "km_median": km_med,
        "cond_median_solvers": cond_med,
    }


def adjust_pvalues(pvals: list[float]) -> tuple[list[float], list[float]]:
    """Compute Holm-Bonferroni and Benjamini-Hochberg FDR adjusted p-values."""
    m = len(pvals)
    if m == 0:
        return [], []
    order = np.argsort(pvals)
    holm = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        holm[idx] = running_max
    bh = np.empty(m, dtype=np.float64)
    running_min = 1.0
    for rev_rank in range(m - 1, -1, -1):
        idx = order[rev_rank]
        val = min(1.0, pvals[idx] * m / (rev_rank + 1))
        running_min = min(running_min, val)
        bh[idx] = running_min
    return holm.tolist(), bh.tolist()


def _summarize_unbiased_tv_telemetry(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Unbiased TV vs non-TV raw intrinsic reward telemetry from per-update history (R8-1.1/1.2).

    Excludes zero-trigger updates (which were zero-filled in v2.4) and reports both:
      - trigger-weighted pooled per-run means (Sigma(sum) / Sigma(count))
      - active-update unweighted per-run means (averaging only updates with n_tv_trig > 0)
    across updates 1..10 (early) and the final 25% tail window.
    """
    out: dict[str, Any] = {}
    for win_name, slice_fn in (
        ("u1_10", lambda h: h[:10]),
        ("tail", lambda h: h[max(0, len(h) * 3 // 4) :]),
    ):
        pooled_tv_vals: list[float] = []
        active_tv_vals: list[float] = []
        pooled_ntv_vals: list[float] = []
        zero_upd = 0
        tot_upd = 0
        for rec in records:
            hist = rec.get("history") or []
            if not hist:
                continue
            cfg = rec.get("config") or {}
            tb = float(cfg.get("num_envs", 128) * cfg.get("rollout_steps", 64))
            win = slice_fn(hist)
            tv_sum = 0.0
            tv_cnt = 0.0
            ntv_sum = 0.0
            ntv_cnt = 0.0
            active_means: list[float] = []
            for h in win:
                if "tv_trig_raw_int_mean" not in h or "nontv_raw_int_mean" not in h:
                    continue
                tot_upd += 1
                cnt = (
                    float(h["tv_trig_count"])
                    if "tv_trig_count" in h and h["tv_trig_count"] is not None
                    else float(round(float(h.get("tv_trigger_rate", 0.0)) * tb))
                )
                ncnt = (
                    float(h["nontv_count"])
                    if "nontv_count" in h and h["nontv_count"] is not None
                    else max(0.0, tb - cnt)
                )
                tv_m = h["tv_trig_raw_int_mean"]
                ntv_m = h["nontv_raw_int_mean"]
                if cnt > 0.0 and tv_m is not None:
                    s_tv = (
                        float(h["tv_trig_raw_int_sum"])
                        if "tv_trig_raw_int_sum" in h and h["tv_trig_raw_int_sum"] is not None
                        else float(tv_m) * cnt
                    )
                    tv_sum += s_tv
                    tv_cnt += cnt
                    active_means.append(float(tv_m))
                else:
                    zero_upd += 1
                if ncnt > 0.0 and ntv_m is not None:
                    s_ntv = (
                        float(h["nontv_raw_int_sum"])
                        if "nontv_raw_int_sum" in h and h["nontv_raw_int_sum"] is not None
                        else float(ntv_m) * ncnt
                    )
                    ntv_sum += s_ntv
                    ntv_cnt += ncnt
            if tv_cnt > 0.0 and ntv_cnt > 0.0:
                pooled_tv_vals.append(tv_sum / tv_cnt)
                active_tv_vals.append(float(np.mean(active_means)))
                pooled_ntv_vals.append(ntv_sum / ntv_cnt)

        if pooled_tv_vals:
            tv_p = np.asarray(pooled_tv_vals, dtype=np.float64)
            tv_a = np.asarray(active_tv_vals, dtype=np.float64)
            ntv_p = np.asarray(pooled_ntv_vals, dtype=np.float64)
            _, p_pool = stats.wilcoxon(tv_p, ntv_p, alternative="two-sided", zero_method="wilcox")
            _, p_act = stats.wilcoxon(tv_a, ntv_p, alternative="two-sided", zero_method="wilcox")
            ntv_mean = float(np.mean(ntv_p))
            out[win_name] = {
                "n_valid_runs": len(pooled_tv_vals),
                "zero_trigger_updates": zero_upd,
                "total_updates": tot_upd,
                "tv_pooled_mean": float(np.mean(tv_p)),
                "tv_active_mean": float(np.mean(tv_a)),
                "nontv_pooled_mean": ntv_mean,
                "ratio_pooled": float(np.mean(tv_p) / ntv_mean) if abs(ntv_mean) > 1e-12 else 0.0,
                "ratio_active": float(np.mean(tv_a) / ntv_mean) if abs(ntv_mean) > 1e-12 else 0.0,
                "runs_tv_lt_nontv_pooled": int(np.sum(tv_p < ntv_p)),
                "runs_tv_lt_nontv_active": int(np.sum(tv_a < ntv_p)),
                "wilcoxon_p_pooled": float(p_pool),
                "wilcoxon_p_active": float(p_act),
            }
        else:
            out[win_name] = {"n_valid_runs": 0, "zero_trigger_updates": int(zero_upd), "total_updates": int(tot_upd)}
    return out


def _load_jsonl_pair(results_dir: pathlib.Path, stem: str) -> list[dict[str, Any]]:
    raw_path = results_dir / f"{stem}.jsonl"
    gz_path = results_dir / f"{stem}.jsonl.gz"
    if raw_path.exists():
        lines = raw_path.read_text(encoding="utf-8").splitlines()
    elif gz_path.exists():
        with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
            lines = fh.read().splitlines()
    else:
        return []
    return [json.loads(ln) for ln in lines if ln.strip()]


def load_jsonl_records(results_dir: pathlib.Path) -> list[dict[str, Any]]:
    recs = _load_jsonl_pair(results_dir, "runs")
    if not recs:
        raise FileNotFoundError(f"Neither runs.jsonl nor runs.jsonl.gz found in {results_dir}.")
    return recs


def _summarize_cell(runs: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(runs)
    k_greedy = sum(1 for r in runs if r["summary"].get("solved_greedy"))
    k_train = sum(1 for r in runs if r["summary"].get("solved_training"))
    aurocs = [
        float(r["summary"]["epistemic_auroc_mean"])
        for r in runs
        if r["summary"].get("epistemic_auroc_mean") is not None
    ]
    ood_vals = [
        float(r["summary"]["eval_ood_greedy_success_rate"])
        for r in runs
        if "eval_ood_greedy_success_rate" in r["summary"]
    ]
    k_ood = sum(1 for v in ood_vals if v >= 0.5)
    out: dict[str, Any] = {
        "n": n,
        "solve_rate_greedy": wilson_ci(k_greedy, n),
        "solve_rate_training": wilson_ci(k_train, n),
        "eval_greedy_success_rate": iqm_bootstrap(
            [float(r["summary"]["eval_greedy_success_rate"]) for r in runs]
        ),
        "eval_stoch_success_rate": iqm_bootstrap(
            [float(r["summary"]["eval_stoch_success_rate"]) for r in runs]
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
        "tail_tv_trigger_rate": iqm_bootstrap(
            [float(r["summary"].get("tail_tv_trigger_rate", 0.0)) for r in runs]
        ),
        "tail_tv_int_share": iqm_bootstrap(
            [float(r["summary"]["tail_tv_int_share"]) for r in runs]
        ),
        "unsolved_goal_split": {
            "unsolved_total": sum(1 for r in runs if not r["summary"].get("solved_greedy")),
            "never_reached_goal": sum(
                1 for r in runs if not r["summary"].get("solved_greedy") and int(r["summary"]["total_full_goals"]) == 0
            ),
            "reached_not_learned": sum(
                1 for r in runs if not r["summary"].get("solved_greedy") and int(r["summary"]["total_full_goals"]) > 0
            ),
        },
        "steps_to_first_solve": iqm_bootstrap(
            [float(r["summary"]["steps_to_first_solve"]) for r in runs]
        ),
        "steps_to_first_solve_km": kaplan_meier_time_to_solve(runs),
        "total_full_goals": iqm_bootstrap(
            [float(r["summary"]["total_full_goals"]) for r in runs]
        ),
        "epistemic_auroc": iqm_bootstrap(aurocs),
        "trainable_params": int(runs[0]["summary"]["trainable_params"]) if runs else 0,
        "devices": sorted({str(r["summary"]["device"]) for r in runs}),
        "git_shas": sorted({str(r["summary"].get("git_sha", "unknown")) for r in runs}),
    }
    if ood_vals:
        out["solve_rate_ood_greedy"] = wilson_ci(k_ood, len(ood_vals))
        out["eval_ood_greedy_success_rate"] = iqm_bootstrap(ood_vals)
    v_int_vals = [float(r["summary"]["tail_v_loss_int"]) for r in runs if "tail_v_loss_int" in r["summary"]]
    if v_int_vals:
        out["tail_v_loss_int"] = iqm_bootstrap(v_int_vals)
    v_ext_vals = [float(r["summary"]["tail_v_loss_ext"]) for r in runs if "tail_v_loss_ext" in r["summary"]]
    if v_ext_vals:
        out["tail_v_loss_ext"] = iqm_bootstrap(v_ext_vals)
    pre_goal_vals = [float(r["summary"]["eval_pre_goal_coverage"]) for r in runs if "eval_pre_goal_coverage" in r["summary"]]
    if pre_goal_vals:
        out["eval_pre_goal_coverage"] = iqm_bootstrap(pre_goal_vals)
    return out


def _fisher_row(label: str, c1: dict[str, float], c2: dict[str, float], name_a: str, name_b: str) -> dict[str, Any]:
    _, p = stats.fisher_exact([[c1["k"], c1["n"] - c1["k"]], [c2["k"], c2["n"] - c2["k"]]])
    return {
        "group": label,
        "method_a": name_a,
        "method_b": name_b,
        "k_a": c1["k"],
        "n_a": c1["n"],
        "k_b": c2["k"],
        "n_b": c2["n"],
        "rate_a": c1["rate"],
        "rate_b": c2["rate"],
        "p_raw": float(p),
    }


def _attach_adjusted(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    holm_p, bh_p = adjust_pvalues([r["p_raw"] for r in rows])
    for row, hp, bp in zip(rows, holm_p, bh_p):
        row["p_holm"] = hp
        row["p_bh_fdr"] = bp
    return rows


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

    # 1. Designated primary Fisher family (post hoc, 16 contrasts incl. vs no_curiosity, R2-13.2 & R3-4.2)
    primary_contrasts_spec = (
        ("gehc", "no_curiosity"),
        ("gehc", "gamma_progress"),
        ("gehc", "ensemble_disagreement"),
        ("noveld_simhash", "noveld_oracle"),
    )
    primary_fisher: list[dict[str, Any]] = []
    for regime in PRIMARY_REGIMES:
        for m1, m2 in primary_contrasts_spec:
            primary_fisher.append(
                _fisher_row(
                    regime,
                    main_table[regime][m1]["solve_rate_greedy"],
                    main_table[regime][m2]["solve_rate_greedy"],
                    m1,
                    m2,
                )
            )
    _attach_adjusted(primary_fisher)

    # 2. All-pairs secondary exact Fisher tests on greedy solve rate (180 pairs)
    pairwise_records: list[dict[str, Any]] = []
    for regime in PRIMARY_REGIMES:
        for i, m1 in enumerate(PRIMARY_METHODS):
            for m2 in PRIMARY_METHODS[i + 1 :]:
                c1 = main_table[regime][m1]["solve_rate_greedy"]
                c2 = main_table[regime][m2]["solve_rate_greedy"]
                _, p_fisher = stats.fisher_exact(
                    [[c1["k"], c1["n"] - c1["k"]], [c2["k"], c2["n"] - c2["k"]]]
                )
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
    _attach_adjusted(pairwise_records)

    # 3. Mann-Whitney U tests on behavioral P(INTERACT | TV) for GEHC vs observation-only methods (R2-6.1, R2-13.1)
    obs_only = ("no_curiosity", "icm", "rnd", "noveld_simhash", "ensemble_disagreement", "gamma_progress", "hindsight_bvae_proxy")
    mw_tv_rows: list[dict[str, Any]] = []
    for regime in ("action_triggered_tv", "persistive_noise", "deceptive_hindsight_siphon"):
        gehc_vals = [float(r["summary"]["tail_p_interact_given_tv"]) for r in main_grp[(regime, "gehc")]]
        for other in obs_only:
            oth_vals = [float(r["summary"]["tail_p_interact_given_tv"]) for r in main_grp[(regime, other)]]
            if gehc_vals and oth_vals:
                _, p_mw = stats.mannwhitneyu(gehc_vals, oth_vals, alternative="two-sided")
                mw_tv_rows.append(
                    {
                        "regime": regime,
                        "method_a": "gehc",
                        "method_b": other,
                        "mean_a": float(np.mean(gehc_vals)),
                        "mean_b": float(np.mean(oth_vals)),
                        "p_raw": float(p_mw),
                    }
                )
    _attach_adjusted(mw_tv_rows)

    rf_table: dict[str, dict[str, Any]] = {}
    for regime in REWARD_FREE_REGIMES:
        rf_table[regime] = {m: _summarize_cell(rf_grp[(regime, m)]) for m in PRIMARY_METHODS}

    abl_table: dict[str, dict[str, Any]] = {}
    abl_fisher: list[dict[str, Any]] = []
    for regime in ("action_triggered_tv", "persistive_noise"):
        abl_table[regime] = {
            v: _summarize_cell(abl_grp[(regime, v)]) for v in GEHC_ABLATION_VARIANTS
        }
        full_c = abl_table[regime]["gehc_full"]["solve_rate_greedy"]
        for v in GEHC_ABLATION_VARIANTS:
            if v == "gehc_full":
                continue
            abl_fisher.append(
                _fisher_row(regime, full_c, abl_table[regime][v]["solve_rate_greedy"], "gehc_full", v)
            )
    _attach_adjusted(abl_fisher)

    probes_table = {k: _summarize_cell(v) for k, v in sorted(probe_grp.items())}
    probe_fisher: list[dict[str, Any]] = []
    if "probe_preorder|violate=False" in probes_table and "probe_preorder|violate=True" in probes_table:
        probe_fisher.append(
            _fisher_row(
                "probe_preorder",
                probes_table["probe_preorder|violate=False"]["solve_rate_greedy"],
                probes_table["probe_preorder|violate=True"]["solve_rate_greedy"],
                "violate=False",
                "violate=True",
            )
        )
    if "probe_clamp|clamp=False" in probes_table and "probe_clamp|clamp=True" in probes_table:
        probe_fisher.append(
            _fisher_row(
                "probe_clamp",
                probes_table["probe_clamp|clamp=False"]["solve_rate_greedy"],
                probes_table["probe_clamp|clamp=True"]["solve_rate_greedy"],
                "clamp=False",
                "clamp=True",
            )
        )
    _attach_adjusted(probe_fisher)

    # 4. Separate provenance-isolated v2.1 and v2.2 supplement aggregations (if present)
    def _load_supp(stem: str, manifest_name: str) -> dict[str, Any]:
        s_recs = [r for r in _load_jsonl_pair(results_dir, stem) if r.get("ok")]
        if not s_recs:
            return {}
        s_grp: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rec in s_recs:
            parts = rec["tag"].split("|")
            s_grp["|".join(parts[:-1])].append(rec)
        res_d: dict[str, Any] = {"cells": {k: _summarize_cell(v) for k, v in sorted(s_grp.items())}}
        m_path = results_dir / manifest_name
        if m_path.exists():
            res_d["manifest"] = json.loads(m_path.read_text())
        return res_d

    supp_summary = _load_supp("runs_v2_1_supplement", "manifest_v2_1_supplement.json")
    supp_v22_summary = _load_supp("runs_v2_2_supplement", "manifest_v2_2_supplement.json")

    # 5. Isolated v2.3 confirmatory block (true goal-free RF + pre-registered N=30 multi-init)
    v23_recs = [r for r in _load_jsonl_pair(results_dir, "runs_v2_3_confirmatory") if r.get("ok")]
    v23_summary: dict[str, Any] = {}
    if v23_recs:
        rf23_grp: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        conf_grp: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        conf_by_init: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
        for rec in v23_recs:
            parts = rec["tag"].split("|")
            if parts[0] == "v23_rf_goalfree":
                rf23_grp[(parts[1], parts[2])].append(rec)
            elif parts[0] == "v23_confirm":
                # v23_confirm|{regime}|{method}|i{init_s}|s{env_s}
                conf_grp[(parts[1], parts[2])].append(rec)
                conf_by_init[(parts[1], parts[2], parts[3])].append(rec)

        rf23_table: dict[str, dict[str, Any]] = {}
        all_rf_m = (*PRIMARY_METHODS, "noveld_learned_hash")
        for reg in REWARD_FREE_REGIMES:
            rf23_table[reg] = {m: _summarize_cell(rf23_grp[(reg, m)]) for m in all_rf_m if rf23_grp[(reg, m)]}

        conf_table: dict[str, dict[str, Any]] = {}
        for reg in CONFIRMATORY_REGIMES:
            conf_table[reg] = {}
            for m in CONFIRMATORY_METHODS:
                if not conf_grp[(reg, m)]:
                    continue
                cell = _summarize_cell(conf_grp[(reg, m)])
                cell["by_init_stream"] = {
                    f"i{init_s}": _summarize_cell(conf_by_init[(reg, m, f"i{init_s}")])["solve_rate_greedy"]
                    for init_s in CONFIRMATORY_INIT_SEEDS
                    if conf_by_init[(reg, m, f"i{init_s}")]
                }
                conf_table[reg][m] = cell

        # Pre-registered 10-contrast Fisher & Mann-Whitney families (Holm + BH-FDR)
        conf_fisher: list[dict[str, Any]] = []
        conf_mw_tv: list[dict[str, Any]] = []
        for reg in CONFIRMATORY_REGIMES:
            for m1, m2 in CONFIRMATORY_CONTRASTS:
                if m1 in conf_table.get(reg, {}) and m2 in conf_table.get(reg, {}):
                    conf_fisher.append(
                        _fisher_row(
                            reg,
                            conf_table[reg][m1]["solve_rate_greedy"],
                            conf_table[reg][m2]["solve_rate_greedy"],
                            m1,
                            m2,
                        )
                    )
                    v1 = [float(r["summary"]["tail_p_interact_given_tv"]) for r in conf_grp[(reg, m1)]]
                    v2 = [float(r["summary"]["tail_p_interact_given_tv"]) for r in conf_grp[(reg, m2)]]
                    _, p_mw = stats.mannwhitneyu(v1, v2, alternative="two-sided")
                    conf_mw_tv.append(
                        {
                            "regime": reg,
                            "method_a": m1,
                            "method_b": m2,
                            "mean_a": float(np.mean(v1)),
                            "mean_b": float(np.mean(v2)),
                            "p_raw": float(p_mw),
                        }
                    )
        _attach_adjusted(conf_fisher)
        _attach_adjusted(conf_mw_tv)

        v23_summary = {
            "reward_free_true_goalfree": rf23_table,
            "confirmatory_n30": conf_table,
            "preregistered_fisher": conf_fisher,
            "preregistered_mw_tv": conf_mw_tv,
        }
        m23 = results_dir / "manifest_v2_3_confirmatory.json"
        if m23.exists():
            v23_summary["manifest"] = json.loads(m23.read_text())

    # 6. Isolated v2.4 pre-registered N=30 mechanistic ATV test (R7-2.1)
    v24_recs = [r for r in _load_jsonl_pair(results_dir, "runs_v2_4_mechanistic") if r.get("ok")]
    v24_summary: dict[str, Any] = {}
    if v24_recs:
        m_grp: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rec in v24_recs:
            parts = rec["tag"].split("|")
            if parts[0] == "v24_mech":
                m_grp[parts[1]].append(rec)
        arm_cells = {arm: _summarize_cell(m_grp[arm]) for arm in MECHANISTIC_ARMS if m_grp[arm]}
        for arm, cell in arm_cells.items():
            cell["telemetry_unbiased"] = _summarize_unbiased_tv_telemetry(m_grp[arm])

        mw_primary: list[dict[str, Any]] = []
        mw_trigger: list[dict[str, Any]] = []
        mw_dwell: list[dict[str, Any]] = []
        fisher_solve: list[dict[str, Any]] = []
        for a1, a2 in MECHANISTIC_CONTRASTS:
            if a1 in m_grp and a2 in m_grp:
                for metric_key, bucket in (
                    ("tail_p_interact_given_tv", mw_primary),
                    ("tail_tv_trigger_rate", mw_trigger),
                    ("tail_tv_dwell_rate", mw_dwell),
                ):
                    v1 = [float(r["summary"][metric_key]) for r in m_grp[a1]]
                    v2 = [float(r["summary"][metric_key]) for r in m_grp[a2]]
                    _, p_mw = stats.mannwhitneyu(v1, v2, alternative="two-sided")
                    bucket.append(
                        {
                            "arm_a": a1,
                            "arm_b": a2,
                            "mean_a": float(np.mean(v1)),
                            "mean_b": float(np.mean(v2)),
                            "p_raw": float(p_mw),
                        }
                    )
                fisher_solve.append(
                    _fisher_row(
                        "action_triggered_tv",
                        arm_cells[a1]["solve_rate_greedy"],
                        arm_cells[a2]["solve_rate_greedy"],
                        a1,
                        a2,
                    )
                )
        for bucket in (mw_primary, mw_trigger, mw_dwell, fisher_solve):
            _attach_adjusted(bucket)

        v24_summary = {
            "arms": arm_cells,
            "preregistered_mw_p_interact": mw_primary,
            "secondary_mw_trigger": mw_trigger,
            "secondary_mw_dwell": mw_dwell,
            "secondary_fisher_solve": fisher_solve,
        }
        m24 = results_dir / "manifest_v2_4_mechanistic.json"
        if m24.exists():
            v24_summary["manifest"] = json.loads(m24.read_text())

    # 7. Isolated v2.5 pre-registered reward-free CRN mechanistic ATV study (R8-2.2, R8-3.2, R7-4.2)
    v25_recs = [r for r in _load_jsonl_pair(results_dir, "runs_v2_5_rf_mechanistic") if r.get("ok")]
    v25_summary: dict[str, Any] = {}
    if v25_recs:
        rfm_grp: dict[str, list[dict[str, Any]]] = defaultdict(list)
        rfm_by_pair: dict[str, dict[tuple[str, str], dict[str, Any]]] = defaultdict(dict)
        for rec in v25_recs:
            parts = rec["tag"].split("|")
            if parts[0] == "v25_rf_mech" and len(parts) >= 4:
                arm_name, init_tag, seed_tag = parts[1], parts[2], parts[3]
                rfm_grp[arm_name].append(rec)
                rfm_by_pair[arm_name][(init_tag, seed_tag)] = rec

        rfm_arms = {arm: _summarize_cell(rfm_grp[arm]) for arm in RF_MECHANISTIC_ARMS if rfm_grp[arm]}
        for arm, cell in rfm_arms.items():
            cell["telemetry_unbiased"] = _summarize_unbiased_tv_telemetry(rfm_grp[arm])

        wilcoxon_primary: list[dict[str, Any]] = []
        wilcoxon_trigger: list[dict[str, Any]] = []
        wilcoxon_dwell: list[dict[str, Any]] = []
        wilcoxon_cov: list[dict[str, Any]] = []
        for a1, a2 in RF_MECHANISTIC_CONTRASTS:
            shared_keys = sorted(set(rfm_by_pair[a1]).intersection(rfm_by_pair[a2]))
            if not shared_keys:
                continue
            for metric_key, bucket in (
                ("tail_p_interact_given_tv", wilcoxon_primary),
                ("tail_tv_trigger_rate", wilcoxon_trigger),
                ("tail_tv_dwell_rate", wilcoxon_dwell),
                ("eval_fixed_horizon_coverage", wilcoxon_cov),
            ):
                v1 = np.array([float(rfm_by_pair[a1][k]["summary"][metric_key]) for k in shared_keys])
                v2 = np.array([float(rfm_by_pair[a2][k]["summary"][metric_key]) for k in shared_keys])
                diffs = v1 - v2
                if np.allclose(diffs, 0.0):
                    p_w = 1.0
                else:
                    _, p_w = stats.wilcoxon(v1, v2, alternative="two-sided", zero_method="wilcox")
                rho, p_rho = stats.spearmanr(v1, v2)
                bucket.append(
                    {
                        "arm_a": a1,
                        "arm_b": a2,
                        "n_pairs": len(shared_keys),
                        "mean_a": float(np.mean(v1)),
                        "mean_b": float(np.mean(v2)),
                        "median_diff": float(np.median(diffs)),
                        "n_a_lt_b": int(np.sum(v1 < v2)),
                        "spearman_rho": float(rho) if math.isfinite(float(rho)) else 0.0,
                        "spearman_p": float(p_rho) if math.isfinite(float(p_rho)) else 1.0,
                        "p_raw": float(p_w),
                    }
                )
        for bucket in (wilcoxon_primary, wilcoxon_trigger, wilcoxon_dwell, wilcoxon_cov):
            _attach_adjusted(bucket)

        v25_summary = {
            "arms": rfm_arms,
            "preregistered_wilcoxon_p_interact": wilcoxon_primary,
            "secondary_wilcoxon_trigger": wilcoxon_trigger,
            "secondary_wilcoxon_dwell": wilcoxon_dwell,
            "secondary_wilcoxon_coverage": wilcoxon_cov,
        }
        m25 = results_dir / "manifest_v2_5_rf_mechanistic.json"
        if m25.exists():
            v25_summary["manifest"] = json.loads(m25.read_text())

    # 8. Isolated v2.6 pre-registered generalization suite (HPO -> tuned N=30 -> nine-room N=30)
    v26_recs = [r for r in _load_jsonl_pair(results_dir, "runs_v2_6_generalization") if r.get("ok")]
    v26_summary: dict[str, Any] = {}
    if v26_recs:

        def _families(cells_runs: dict[str, list[dict[str, Any]]], label: str) -> dict[str, Any]:
            cells = {m: _summarize_cell(v) for m, v in cells_runs.items() if v}
            fisher: list[dict[str, Any]] = []
            mw: list[dict[str, Any]] = []
            for m1, m2 in GENERALIZATION_CONTRASTS:
                if m1 not in cells or m2 not in cells:
                    continue
                fisher.append(
                    _fisher_row(label, cells[m1]["solve_rate_greedy"], cells[m2]["solve_rate_greedy"], m1, m2)
                )
                v1 = [float(r["summary"]["tail_p_interact_given_tv"]) for r in cells_runs[m1]]
                v2 = [float(r["summary"]["tail_p_interact_given_tv"]) for r in cells_runs[m2]]
                _, p_mw = stats.mannwhitneyu(v1, v2, alternative="two-sided")
                mw.append(
                    {
                        "regime": label,
                        "method_a": m1,
                        "method_b": m2,
                        "mean_a": float(np.mean(v1)),
                        "mean_b": float(np.mean(v2)),
                        "p_raw": float(p_mw),
                    }
                )
            _attach_adjusted(fisher)
            _attach_adjusted(mw)
            return {"cells": cells, "preregistered_fisher": fisher, "preregistered_mw_tv": mw}

        hpo_grp: dict[str, list[dict[str, Any]]] = defaultdict(list)
        tuned_grp: dict[str, list[dict[str, Any]]] = defaultdict(list)
        nine_grp: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
        for rec in v26_recs:
            parts = rec["tag"].split("|")
            if parts[0] == "v26_hpo":
                hpo_grp[f"{parts[1]}|{parts[2]}"].append(rec)
            elif parts[0] == "v26_tuned":
                tuned_grp[parts[1]].append(rec)
            elif parts[0] == "v26_nine":
                nine_grp[parts[1]][parts[2]].append(rec)
        hpo_table = {
            k: {
                "n": len(v),
                "mean_greedy": float(np.mean([r["summary"]["eval_greedy_success_rate"] for r in v])),
                "mean_stoch": float(np.mean([r["summary"]["eval_stoch_success_rate"] for r in v])),
                "lr": float(v[0]["config"]["lr"]),
                "ent_coef": float(v[0]["config"]["ent_coef"]),
                "int_coef": float(v[0]["config"]["int_coef"]),
            }
            for k, v in sorted(hpo_grp.items())
        }
        v26_summary = {"hpo_grid": hpo_table}
        sel_path = results_dir / "hpo_selection_v2_6.json"
        if sel_path.exists():
            v26_summary["hpo_selection"] = json.loads(sel_path.read_text())
        if tuned_grp:
            v26_summary["tuned_four_room_atv"] = _families(
                {m: tuned_grp[m] for m in HPO_METHODS}, "action_triggered_tv"
            )
        if nine_grp:
            v26_summary["nine_room"] = {
                reg: _families({m: nine_grp[reg][m] for m in HPO_METHODS}, reg)
                for reg in NINE_ROOM_REGIMES
                if reg in nine_grp
            }
        m26 = results_dir / "manifest_v2_6_generalization.json"
        if m26.exists():
            v26_summary["manifest"] = json.loads(m26.read_text())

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
        "primary_fisher_contrasts": primary_fisher,
        "pairwise_fisher_solve_rate": pairwise_records,
        "mannwhitney_tv_capture": mw_tv_rows,
        "reward_free": rf_table,
        "gehc_ablations": abl_table,
        "ablation_fisher_tests": abl_fisher,
        "probes": probes_table,
        "probe_fisher_tests": probe_fisher,
        "v2_1_supplement": supp_summary,
        "v2_2_supplement": supp_v22_summary,
        "v2_3_confirmatory": v23_summary,
        "v2_4_mechanistic": v24_summary,
        "v2_5_rf_mechanistic": v25_summary,
        "v2_6_generalization": v26_summary,
        "gpu_scaling": gpu_raw,
    }
    (results_dir / "aggregated_summary.json").write_text(json.dumps(out, indent=2))
    return out
