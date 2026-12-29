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
