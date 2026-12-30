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

# ==============================================================================
# PRE-REGISTERED v2.6 SPECIFICATION: EXTERNAL VALIDITY + EQUAL-BUDGET TUNING
# Committed BEFORE running any v2.6 data. Three stages, run in order by
# runner.run_v2_6_generalization(); no human choice occurs between stages.
#
# Stage A - Equal-budget random-search HPO (exploratory, selection only):
#   - Methods: HPO_METHODS (4). Each gets the SAME 8 candidate configs: config 0 is the
#     literature default; configs 1..7 are drawn once from HPO_SEARCH_SEED over
#     lr ~ logU[1e-4, 1e-3], ent_coef ~ logU[3e-3, 5e-2], int_coef ~ logU[0.25, 4.0]
#     (int_coef is inert for no_curiosity, so it gets the identical lr/ent_coef grid).
#   - Tuning data: four_room action_triggered_tv, 55 updates, tuning seeds HPO_TUNE_SEEDS
#     (disjoint from every confirmatory seed block), 4 x 8 x 3 = 96 trials.
#   - Selection rule (fixed): maximize mean eval_greedy_success_rate over the 3 tuning
#     seeds; ties -> higher mean eval_stoch_success_rate; remaining ties -> lower config id.
#
# Stage B - Tuned confirmatory (pre-registered, four_room ATV, N = 30/method):
#   - Each method's selected config, env seeds 600..614 x init offsets (7000, 8000)
#     -> 120 trials. Contrasts GENERALIZATION_CONTRASTS; two families (Fisher exact on
#     solved_greedy; Mann-Whitney U on tail_p_interact_given_tv), each Holm-corrected.
#
# Stage C - Nine-room replication (pre-registered, literature-default configs, N = 30):
#   - layout="nine_room" (16x16 snake maze), regimes action_triggered_tv & persistive_noise,
#     NINE_ROOM_UPDATES = 100 updates (55 left every non-oracle method at 0/4 in a pilot),
#     env seeds 700..714 x init offsets (9000, 10000), HPO_METHODS -> 240 trials.
#   - Same contrasts and families per regime (Holm within each 8-test family per regime).
#   - Pre-stated risk: in a 4-seed pilot only ensemble_disagreement solved (3/4), so
#     GEHC-vs-PPO solve contrasts may sit at the floor; capture contrasts remain informative.
# ==============================================================================
HPO_METHODS: tuple[str, ...] = ("no_curiosity", "icm", "ensemble_disagreement", "gehc")
HPO_NUM_CONFIGS: int = 8
HPO_SEARCH_SEED: int = 20261230
HPO_TUNE_SEEDS: tuple[int, ...] = (500, 501, 502)
HPO_DEFAULT: dict[str, float] = {"lr": 3e-4, "ent_coef": 0.015, "int_coef": 1.0}
HPO_BOUNDS: dict[str, tuple[float, float]] = {
    "lr": (1e-4, 1e-3),
    "ent_coef": (3e-3, 5e-2),
    "int_coef": (0.25, 4.0),
}
TUNED_ENV_SEEDS: tuple[int, ...] = tuple(range(600, 615))
TUNED_INIT_SEEDS: tuple[int, ...] = (7000, 8000)
NINE_ROOM_REGIMES: tuple[str, ...] = ("action_triggered_tv", "persistive_noise")
NINE_ROOM_ENV_SEEDS: tuple[int, ...] = tuple(range(700, 715))
NINE_ROOM_INIT_SEEDS: tuple[int, ...] = (9000, 10000)
NINE_ROOM_UPDATES: int = 100
GENERALIZATION_CONTRASTS: tuple[tuple[str, str], ...] = (
    ("ensemble_disagreement", "no_curiosity"),
    ("gehc", "no_curiosity"),
    ("gehc", "ensemble_disagreement"),
    ("gehc", "icm"),
)


def hpo_candidate_configs() -> list[dict[str, float]]:
    """Deterministic shared HPO grid: config 0 = literature default, 1..7 log-uniform draws."""
    import math
    import random

    rng = random.Random(HPO_SEARCH_SEED)
    out: list[dict[str, float]] = [dict(HPO_DEFAULT)]
    for _ in range(HPO_NUM_CONFIGS - 1):
        cfg: dict[str, float] = {}
        for key in ("lr", "ent_coef", "int_coef"):
            lo, hi = HPO_BOUNDS[key]
            cfg[key] = float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
        out.append(cfg)
    return out


def select_hpo_config(rows: list[dict[str, float]]) -> int:
    """Fixed selection rule over per-config means: greedy success, then stochastic, then id."""
    best = sorted(rows, key=lambda r: (-r["mean_greedy"], -r["mean_stoch"], int(r["config_id"])))
    return int(best[0]["config_id"])
