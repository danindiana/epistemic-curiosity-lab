"""Single source of truth for experimental campaign specifications (R6.8).

Shared by runner.py, analysis.py, and plotting.py so sweep grids, regimes,
and method lists can never drift out of sync.
"""

from __future__ import annotations

PRIMARY_REGIMES: tuple[str, ...] = (
    "clean_sparse",
    "action_triggered_tv",
    "persistive_noise",
    "deceptive_hindsight_siphon",
)

REWARD_FREE_REGIMES: tuple[str, ...] = (
    "action_triggered_tv",
    "persistive_noise",
)

PRIMARY_METHODS: tuple[str, ...] = (
    "no_curiosity",
    "icm",
    "rnd",
    "noveld_simhash",
    "noveld_oracle",
    "oracle_count",
    "ensemble_disagreement",
    "gamma_progress",
    "hindsight_bvae_proxy",
    "gehc",
)

GEHC_ABLATION_VARIANTS: dict[str, dict[str, object]] = {
    "gehc_full": {},
    "gehc_no_hindsight": {"gehc_use_hindsight": False},
    "gehc_no_gamma_true_removal": {"gehc_progress_mode": "none"},
    "gehc_progress_to_raw_error": {"gehc_progress_mode": "raw_error"},
    "gehc_no_dual_shadow": {"gehc_progress_mode": "single_gamma"},
    "gehc_no_geodesic": {"gehc_use_geodesic": False},
    "gehc_no_empowerment": {"gehc_use_empowerment_gate": False},
}

GAMMA_SWEEP_VALUES: tuple[float, ...] = (0.50, 0.80, 0.90, 0.96, 0.99, 0.998)
BETA_SWEEP_VALUES: tuple[float, ...] = (0.001, 0.01, 0.05, 0.25, 1.0)
# Multi-cycle oscillator sweep: every period runs >= 3 full 4-matrix cycles (12 * period env steps)!
OSCILLATOR_PERIODS: tuple[int, ...] = (32, 128, 256, 512, 1024)

# ==============================================================================
# PRE-REGISTERED v2.3 CONFIRMATORY SPECIFICATION (committed BEFORE running data!)
# Addresses recommendations5.md R5-2.1, R5-2.2, R5-5.4 & R4-4.1:
#   - 15 fresh, never-used environment seeds (100..114) x 2 independent init_seed
#     streams (1000, 2000) = N = 30 trials per cell across 6 methods x 2 trap regimes.
#   - 10 pre-registered primary contrasts (5 pairs x 2 regimes), Holm + BH-FDR adjusted.
# ==============================================================================
CONFIRMATORY_REGIMES: tuple[str, ...] = (
    "action_triggered_tv",
    "persistive_noise",
)

CONFIRMATORY_METHODS: tuple[str, ...] = (
    "no_curiosity",
    "icm",
    "noveld_simhash",
    "noveld_oracle",
    "ensemble_disagreement",
    "gehc",
)

CONFIRMATORY_ENV_SEEDS: tuple[int, ...] = tuple(range(100, 115))
CONFIRMATORY_INIT_SEEDS: tuple[int, ...] = (1000, 2000)

CONFIRMATORY_CONTRASTS: tuple[tuple[str, str], ...] = (
    ("noveld_simhash", "noveld_oracle"),
    ("gehc", "no_curiosity"),
    ("gehc", "ensemble_disagreement"),
    ("gehc", "icm"),
    ("ensemble_disagreement", "no_curiosity"),
)

# ==============================================================================
# PRE-REGISTERED v2.4 MECHANISTIC ATV CONFIRMATORY SPECIFICATION (R7-2.1)
# Committed BEFORE running data:
#   - Same-commit N = 30/arm (15 fresh env seeds 200..214 x 2 CUDA-isolated init
#     seeds 3000, 4000) on action_triggered_tv across 3 arms (90 trials):
#       1. gehc_full           (dual signed gamma-LP + exact Fisher-Rao + gate)
#       2. gehc_geodesic_only  (gehc_progress_mode='none', exact Fisher-Rao + gate)
#       3. shuffled_gehc_geo   (distribution-matched permuted Fisher-Rao + gate)
#   - Primary pre-registered endpoint: tail_p_interact_given_tv (Mann-Whitney U,
#     3 pairwise contrasts with Holm-Bonferroni & BH-FDR).
#   - Secondary endpoints: tail_tv_trigger_rate, tail_tv_dwell_rate, solve_rate_greedy.
# ==============================================================================
MECHANISTIC_REGIME = "action_triggered_tv"
MECHANISTIC_ARMS: dict[str, tuple[str, dict[str, object]]] = {
    "gehc_full": ("gehc", {}),
    "gehc_geodesic_only": ("gehc", {"gehc_progress_mode": "none"}),
    "shuffled_gehc_geo": ("shuffled_gehc_geo", {}),
}
MECHANISTIC_ENV_SEEDS: tuple[int, ...] = tuple(range(200, 215))
MECHANISTIC_INIT_SEEDS: tuple[int, ...] = (3000, 4000)
MECHANISTIC_CONTRASTS: tuple[tuple[str, str], ...] = (
    ("gehc_geodesic_only", "shuffled_gehc_geo"),
    ("gehc_full", "shuffled_gehc_geo"),
    ("gehc_full", "gehc_geodesic_only"),
)

# ==============================================================================
# PRE-REGISTERED v2.5 REWARD-FREE MECHANISTIC ATV SPECIFICATION (R8-2.2, R8-3.2, R7-4.2)
# Committed BEFORE running data:
#   - Eliminates the sparse-reward solve-status confound completely by setting
#     ext_coef=0.0 and goal_enabled=False during BOTH training and evaluation!
#   - Same-commit Common-Random-Numbers (CRN) design: 30 matched (init_seed, env_seed)
#     pairs across 15 brand-new env seeds (300..314) x 2 weight-only CUDA-isolated
#     init_seed offsets (5000, 6000) across the 3 GEHC arms (90 trials total).
#     At each matched (init, env), all 3 arms share bit-identical initial weights and
#     identical env/policy CUDA sampling stream, differing ONLY in intrinsic reward.
#   - PRIMARY PRE-REGISTERED ENDPOINT & TEST: tail_p_interact_given_tv tested via
#     two-sided PAIRED Wilcoxon signed-rank test across the 30 matched (init, env)
#     pairs, Holm-Bonferroni & BH-FDR corrected across the 3 contrasts.
#   - Secondary endpoints: paired Wilcoxon on tail_tv_trigger_rate, tail_tv_dwell_rate,
#     eval_fixed_horizon_coverage, plus unbiased trigger-weighted TV vs non-TV raw r_int.
# ==============================================================================
RF_MECHANISTIC_REGIME = "action_triggered_tv"
RF_MECHANISTIC_ARMS: dict[str, tuple[str, dict[str, object]]] = MECHANISTIC_ARMS
RF_MECHANISTIC_ENV_SEEDS: tuple[int, ...] = tuple(range(300, 315))
RF_MECHANISTIC_INIT_SEEDS: tuple[int, ...] = (5000, 6000)
RF_MECHANISTIC_CONTRASTS: tuple[tuple[str, str], ...] = MECHANISTIC_CONTRASTS
