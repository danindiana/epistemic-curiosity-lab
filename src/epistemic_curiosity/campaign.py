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
