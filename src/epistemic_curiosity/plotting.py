"""Publication-quality v2 diagram generator driven directly by campaign.py and runs.jsonl(.gz).

Generates 7 high-DPI figures in diagrams/:
  1. architecture_gehc.png           — GEHC paired-shadow & exact Fisher-Rao architecture
  2. pgis_mechanism_taxonomy.png     — PGIS curiosity mechanisms & verified epistemic boundaries
  3. solve_rate_and_rewardfree.png   — Greedy Solve Rate (Wilson 95% CI) + Reward-Free Fixed-Horizon Coverage
  4. adversarial_vulnerability_heatmap.png — Solve Rate %, Behavioral P(INTERACT|TV), & Fixed-Horizon Coverage
  5. epistemic_aleatoric_separation.png    — Pre-Update Invariant, Half-Normal Clamping Bias, & Procedural Generalization
  6. ablation_and_redteam_sweeps.png — True Surgical GEHC Ablations, Gamma Sweep, Per-Dim Beta Sweep, Multi-Cycle Oscillator
  7. gpu_scaling_and_sympy.png       — Warmup + 3-Rep Median/IQR GPU Scaling & Exact 4*asin(half_chord) vs KL Geometry
"""

from __future__ import annotations

import json
import math
import pathlib
from collections import defaultdict
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from epistemic_curiosity.campaign import (
    BETA_SWEEP_VALUES,
    GAMMA_SWEEP_VALUES,
    OSCILLATOR_PERIODS,
    PRIMARY_METHODS,
    PRIMARY_REGIMES,
    REWARD_FREE_REGIMES,
)

METHOD_META: dict[str, tuple[str, str]] = {
    "no_curiosity": ("No Curiosity (PPO)", "#64748B"),
    "icm": ("ICM (+ obs_rms)", "#EF4444"),
    "rnd": ("RND (Burda '19)", "#F97316"),
    "noveld_simhash": ("NovelD (Raw SimHash)", "#F59E0B"),
    "noveld_learned_hash": ("NovelD (Learned Hash)", "#FB923C"),
    "noveld_oracle": ("NovelD (Oracle ERIR*)", "#EAB308"),
    "oracle_count": ("Oracle 1/√N (Upper*)", "#94A3B8"),
    "ensemble_disagreement": ("Ensemble Disagr.", "#A855F7"),
    "gamma_progress": ("γ-Progress (Signed)", "#06B6D4"),
    "hindsight_bvae_proxy": ("Hindsight β-VAE Proxy", "#3B82F6"),
    "gehc": ("GEHC (Prior-Denoised)", "#EC4899"),
}

REGIME_TITLES: dict[str, str] = {
    "clean_sparse": "Clean Sparse Maze",
    "action_triggered_tv": "Action-Triggered TV",
    "persistive_noise": "Persistive AR(1) Noise",
    "deceptive_hindsight_siphon": "Hindsight Siphon (4-Mode)",
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#0B1020",
            "axes.facecolor": "#11182C",
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#E2E8F0",
            "axes.titlecolor": "#F8FAFC",
            "xtick.color": "#CBD5E1",
            "ytick.color": "#CBD5E1",
            "text.color": "#E2E8F0",
            "grid.color": "#1E293B",
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
            "legend.facecolor": "#0F172A",
            "legend.edgecolor": "#334155",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
        }
    )


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    fc: str,
    ec: str,
) -> None:
    box = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.025",
        facecolor=fc,
        edgecolor=ec,
        linewidth=2.0,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center", fontsize=10.3, fontweight="bold", color="#F8FAFC")
    ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center", fontsize=8.2, color="#CBD5E1")


def _arrow(ax: plt.Axes, x0: float, y0: float, x1: float, y1: float, color: str = "#94A3B8", label: str = "") -> None:
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops={"arrowstyle": "-|>,head_length=0.6,head_width=0.35", "color": color, "lw": 1.8},
    )
    if label:
        ax.text(0.5 * (x0 + x1), 0.5 * (y0 + y1) + 0.018, label, ha="center", va="bottom", fontsize=7.9, color=color, fontweight="bold")


def plot_architecture_gehc(out_dir: pathlib.Path) -> None:
    _apply_style()
    fig, ax = plt.subplots(figsize=(14, 7.8), dpi=220)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.96, "GEHC v2: Prior-Denoised Hindsight-Progress & Exact Fisher-Rao Architecture", ha="center", va="center", fontsize=14.5, fontweight="bold")
    ax.text(0.5, 0.922, "Single-GPU Controlled Pipeline · Prior-Denoised (z=0) Dual γ-Progress · Exact 4·arcsin(½‖√p−√q‖) · Held-Out Greedy Eval", ha="center", va="center", fontsize=9.6, color="#94A3B8")

    _draw_box(ax, 0.02, 0.44, 0.18, 0.34, "CurioMaze-GPU\n(Sparse 13×13)", "128 parallel CUDA envs\nRandom-policy obs_rms warmup\nFixed + Procedural layouts\nHeld-out 64-env Eval Pass", "#162038", "#38BDF8")
    _draw_box(ax, 0.26, 0.69, 0.25, 0.17, "1. Hindsight Bottleneck (Train)", "q_ψ(z | s, a, s') shields ∇θ_new\nPer-dim KL + Dual-Lagrange β_t\n25% prior-zero dropout (z=0 in-dist)", "#1B1E3D", "#60A5FA")
    _draw_box(ax, 0.26, 0.45, 0.25, 0.18, "2. Prior-Denoised Dual γ-LP", "Scored at z=0 on θ_fast & θ_slow\n(blocks white-noise autoencoding)\nr_prog = min(ΔL_fast, ΔL_slow) ∈ ℝ", "#102A3A", "#06B6D4")
    _draw_box(ax, 0.26, 0.22, 0.25, 0.17, "3. Exact Fisher-Rao Shift", "d_FR = 4·arcsin(½‖√p − √q‖₂) = 2·acos(BC)\nPrior-denoised (z=0) dual-shadow min\nExact d_FR(p,p)=0, bounded ∈ [0, π]", "#26173C", "#C084FC")
    _draw_box(ax, 0.56, 0.22, 0.21, 0.17, "4. Empowerment Gate", "1-Step Barber-Agakov MI\nE_φ = log q_φ(a|s',s) − log p(a|s)\nGate g_t = 0.35 + 0.65·σ(E_φ)", "#0E2C28", "#10B981")
    _draw_box(ax, 0.56, 0.50, 0.21, 0.24, "Pre-Update Reward Fusion", "r_GEHC = g_t · (r_prog + λ·d_FR/π)\n\nStrictly scored BEFORE 8-minibatch\nworld-model & shadow update", "#2F132B", "#EC4899")
    _draw_box(ax, 0.82, 0.38, 0.16, 0.40, "Dual-Head PPO\n(CUDA Actor-Critic)", "Episodic V_ext + trunc bootstrap\nNon-Episodic V_int\nRunning σ_int scaling\nZeroed V_ext if ext_coef=0", "#1E293B", "#F59E0B")
    _draw_box(ax, 0.02, 0.04, 0.96, 0.11, "Single-Device Controlled Protocol (RTX 4080 SUPER cuda:0, Clean Git SHA Stamped, Incremental JSONL)", "Step 1: Warmup obs_rms  ->  Step 2: Rollout & Pre-Update Score (z=0)  ->  Step 3: 8-Minibatch Hindsight+Shadow Update  ->  Step 4: Held-Out Greedy + Fixed-Horizon Eval", "#0F172A", "#475569")

    _arrow(ax, 0.205, 0.66, 0.255, 0.76, "#60A5FA")
    ax.text(0.225, 0.74, "(s,a,s')", ha="center", va="bottom", fontsize=7.8, color="#60A5FA", fontweight="bold")
    _arrow(ax, 0.205, 0.58, 0.255, 0.54, "#06B6D4")
    _arrow(ax, 0.205, 0.50, 0.255, 0.31, "#C084FC")
    _arrow(ax, 0.385, 0.685, 0.385, 0.635, "#60A5FA")
    ax.text(0.445, 0.652, "train z / score z=0", ha="center", va="center", fontsize=7.6, color="#60A5FA", fontweight="bold")
    _arrow(ax, 0.515, 0.55, 0.555, 0.61, "#06B6D4")
    ax.text(0.535, 0.60, "r_prog", ha="center", va="bottom", fontsize=7.8, color="#06B6D4", fontweight="bold")
    _arrow(ax, 0.515, 0.31, 0.555, 0.54, "#C084FC")
    ax.text(0.535, 0.44, "d_FR/π", ha="center", va="bottom", fontsize=7.8, color="#C084FC", fontweight="bold")
    _arrow(ax, 0.665, 0.395, 0.665, 0.495, "#10B981")
    ax.text(0.690, 0.445, "g_t", ha="left", va="center", fontsize=7.8, color="#10B981", fontweight="bold")
    _arrow(ax, 0.775, 0.62, 0.815, 0.62, "#EC4899")
    ax.text(0.795, 0.638, "r_int", ha="center", va="bottom", fontsize=7.8, color="#EC4899", fontweight="bold")
    ax.plot([0.90, 0.90, 0.11, 0.11], [0.78, 0.88, 0.88, 0.78], color="#F59E0B", lw=1.8)
    _arrow(ax, 0.11, 0.80, 0.11, 0.78, "#F59E0B")
    ax.text(0.50, 0.892, "Action Policy π(a | s) Feedback Loop", ha="center", color="#F59E0B", fontsize=8.5, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_dir / "architecture_gehc.png", dpi=220, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_pgis_taxonomy(out_dir: pathlib.Path) -> None:
    _apply_style()
    fig, ax = plt.subplots(figsize=(14, 7.6), dpi=220)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.955, "Artificial Curiosity Mechanism Taxonomy & Formal Epistemic Boundaries", ha="center", va="center", fontsize=14.5, fontweight="bold")
    ax.text(0.5, 0.918, "Separating Analytical Identities, Conditional Boundaries, Structural Analogies, Oracle vs. Observation-Only ERIR", ha="center", va="center", fontsize=9.6, color="#94A3B8")

    _draw_box(ax, 0.04, 0.65, 0.24, 0.17, "ICM (Pathak et al., 2017)", "r_i = ½‖f(φ(s),a) − φ(s')‖²\nFilters passive noise;\nvulnerable to action-coupled TV", "#2B1418", "#EF4444")
    _draw_box(ax, 0.04, 0.34, 0.24, 0.17, "RND & NovelD (Burda '19 / Zhang '21)", "RND: ‖f̂(s') − f_rand(s')‖²\nNovelD SimHash (obs-only, fair) vs\nNovelD Oracle (cell, key)*", "#2C1D11", "#F97316")
    _draw_box(ax, 0.38, 0.66, 0.26, 0.18, "γ-Progress (Kim et al., 2020)", "r_LP = L(θ_old, x) − L(θ_new, x) ∈ ℝ\nFinite-SGD E[r_LP] ≤ 0 on white noise;\nclamp(min=0) breaks invariance!", "#0F2936", "#06B6D4")
    _draw_box(ax, 0.38, 0.35, 0.26, 0.18, "Bayesian Surprise / Ensemble", "I(S'; Θ | s,a,D) ≈ Var_k(f_k(s,a))\nOrder-invariant posterior;\noscillator traps ensemble disagreement", "#161F3E", "#3B82F6")
    _draw_box(ax, 0.72, 0.66, 0.24, 0.18, "Fisher-Rao Geodesic Metric", "d_FR = 4·arcsin(½‖√p−√q‖₂) = 2·acos(BC)\nExact bounded metric ∈ [0, π];\nlocal match ½d² = D_KL on Δ^(n−1)", "#27173E", "#A855F7")
    _draw_box(ax, 0.72, 0.35, 0.24, 0.18, "Variational Empowerment", "Mohamed & Rezende (2015)\nE_φ = E[log q(a|s',s) − log p(a|s)]\n1-step MI avoids narrow doorways!", "#0F2E28", "#10B981")
    _draw_box(ax, 0.04, 0.07, 0.24, 0.16, "Oracle Count 1/√N (Upper*)", "Ground-truth (cell_id, has_key)\nNoise-invisible by construction;\nexplicit benchmark upper bound", "#1E293B", "#94A3B8")
    _draw_box(ax, 0.38, 0.07, 0.26, 0.16, "Hindsight β-VAE Proxy", "Approx. to Jarrett et al. (2023)\nPer-dim KL in reward pays for noise\nwhen β is large (not contrastive MI)", "#1A2540", "#60A5FA")
    _draw_box(ax, 0.72, 0.07, 0.24, 0.16, "GEHC v2 (Composed)", "Prior-Denoised Hindsight + Dual γ-LP\n+ Exact Fisher-Rao + Emp. Gate\nTested as falsifiable hypothesis", "#33142C", "#EC4899")

    _arrow(ax, 0.38, 0.75, 0.28, 0.75, "#EF4444", "WHITE-NOISE\nCONTRAST")
    _arrow(ax, 0.51, 0.66, 0.51, 0.53, "#F59E0B", "CONDITIONAL ONLY\n(EMA swap refutes ≡)")
    _arrow(ax, 0.16, 0.65, 0.16, 0.51, "#94A3B8", "STRUCTURALLY\nANALOGOUS")
    _arrow(ax, 0.16, 0.23, 0.16, 0.34, "#94A3B8", "ORACLE ERIR*")
    _arrow(ax, 0.72, 0.70, 0.64, 0.48, "#A855F7", "LOCAL MATCH\n(½d² = KL)")
    _arrow(ax, 0.64, 0.44, 0.72, 0.44, "#10B981", "MI DUAL\n(ANALOGOUS)")
    _arrow(ax, 0.64, 0.15, 0.72, 0.15, "#EC4899", "COMPOSES")
    _arrow(ax, 0.84, 0.35, 0.84, 0.23, "#EC4899", "GATES")

    fig.tight_layout()
    fig.savefig(out_dir / "pgis_mechanism_taxonomy.png", dpi=220, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_solve_rate_and_rewardfree(agg: dict[str, Any], out_dir: pathlib.Path) -> None:
    """Diagram 3: Pre-Registered N=30 Confirmatory Solve Rates (or v2 Main) + True Goal-Free Reward-Free."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(16.8, 6.8), dpi=200)

    v23 = agg.get("v2_3_confirmatory", {})
    has_v23_conf = bool(v23.get("confirmatory_n30"))
    has_v23_rf = bool(v23.get("reward_free_true_goalfree"))

    # Panel A: Pre-registered N=30 fresh-seed multi-init confirmatory solve rates (if present)
    ax = axes[0]
    if has_v23_conf:
        conf_methods = list(v23["confirmatory_n30"]["action_triggered_tv"].keys())
        conf_regs = ("action_triggered_tv", "persistive_noise")
        x = np.arange(len(conf_methods))
        w = 0.34
        reg_cols = ["#F43F5E", "#A855F7"]
        for k, reg in enumerate(conf_regs):
            rates, lo_e, hi_e = [], [], []
            for m in conf_methods:
                sr = v23["confirmatory_n30"][reg][m]["solve_rate_greedy"]
                rates.append(sr["rate"] * 100.0)
                lo_e.append(max(0.0, (sr["rate"] - sr["ci_lo"]) * 100.0))
                hi_e.append(max(0.0, (sr["ci_hi"] - sr["rate"]) * 100.0))
            bars = ax.bar(
                x + (k - 0.5) * w,
                rates,
                width=w,
                yerr=[lo_e, hi_e],
                capsize=3,
                label=REGIME_TITLES[reg],
                color=reg_cols[k],
                alpha=0.92,
            )
            for b_rect, r_val in zip(bars, rates):
                ax.text(
                    b_rect.get_x() + b_rect.get_width() / 2.0,
                    min(114.0, r_val + hi_e[list(bars).index(b_rect)] + 2.5),
                    f"{r_val:.0f}%",
                    ha="center",
                    fontsize=7.8,
                    fontweight="bold",
                    color="#E2E8F0",
                )
        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_META[m][0] for m in conf_methods], rotation=26, ha="right", fontsize=8.8)
        ax.set_ylim(0, 122)
        ax.set_ylabel("Held-Out Greedy Solve Rate (% ± Wilson 95% CI) ↑")
        ax.set_title("(a) Pre-Registered Confirmatory Solve Rate (N=30: 15 Fresh Seeds × 2 Inits)")
        ax.legend(fontsize=8.5, loc="upper left")
        ax.grid(True, axis="y")
    else:
        methods = list(PRIMARY_METHODS)
        x = np.arange(len(methods))
        w = 0.20
        reg_cols = ["#38BDF8", "#F43F5E", "#A855F7", "#F59E0B"]
        for k, reg in enumerate(PRIMARY_REGIMES):
            rates, lo_e, hi_e = [], [], []
            for m in methods:
                sr = agg["main_matrix"][reg][m]["solve_rate_greedy"]
                rates.append(sr["rate"] * 100.0)
                lo_e.append(max(0.0, (sr["rate"] - sr["ci_lo"]) * 100.0))
                hi_e.append(max(0.0, (sr["ci_hi"] - sr["rate"]) * 100.0))
            ax.bar(
                x + (k - 1.5) * w,
                rates,
                width=w,
                yerr=[lo_e, hi_e],
                capsize=2.5,
                label=REGIME_TITLES[reg],
                color=reg_cols[k],
                alpha=0.92,
            )
        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_META[m][0] for m in methods], rotation=32, ha="right", fontsize=8.5)
        ax.set_ylim(0, 122)
        ax.set_ylabel("Held-Out Greedy Solve Rate (% ± Wilson 95% CI) ↑")
        ax.set_title("(a) Sparse-Reward Greedy Solve Rate (10 Seeds, Single GPU cuda:0)")
        ax.legend(fontsize=8.2, loc="upper left", ncol=2)
        ax.grid(True, axis="y")

    # Panel B: True Goal-Free Reward-Free Exploration (v2.3, goal_enabled=False in TRAIN & EVAL!)
    ax2 = axes[1]
    supp22 = agg.get("v2_2_supplement", {}).get("cells", {})
    rf_methods = [*PRIMARY_METHODS, "noveld_learned_hash"] if (has_v23_rf or "v22_rewardfree|action_triggered_tv|noveld_learned_hash" in supp22) else list(PRIMARY_METHODS)
    x2 = np.arange(len(rf_methods))
    w2 = 0.34
    rf_cols = ["#F43F5E", "#06B6D4"]
    use_v22_rf = (not has_v23_rf) and all(f"v22_rewardfree|{r}|{m}" in supp22 for r in REWARD_FREE_REGIMES for m in rf_methods)
    for k, reg in enumerate(REWARD_FREE_REGIMES):
        iqms, lo_e, hi_e = [], [], []
        for m in rf_methods:
            if has_v23_rf:
                fh = v23["reward_free_true_goalfree"][reg][m]["eval_fixed_horizon_coverage"]
            elif use_v22_rf:
                fh = supp22[f"v22_rewardfree|{reg}|{m}"]["eval_fixed_horizon_coverage"]
            else:
                fh = agg["reward_free"][reg][m]["eval_fixed_horizon_coverage"]
            iqms.append(fh["iqm"] * 100.0)
            lo_e.append(max(0.0, (fh["iqm"] - fh["ci_lo"]) * 100.0))
            hi_e.append(max(0.0, (fh["ci_hi"] - fh["iqm"]) * 100.0))
        ax2.bar(
            x2 + (k - 0.5) * w2,
            iqms,
            width=w2,
            yerr=[lo_e, hi_e],
            capsize=3,
            label=f"Reward-Free: {REGIME_TITLES[reg]}",
            color=rf_cols[k],
            alpha=0.92,
        )
    ax2.set_xticks(x2)
    ax2.set_xticklabels([METHOD_META[m][0] for m in rf_methods], rotation=32, ha="right", fontsize=8.3)
    ax2.set_ylim(0, 88 if has_v23_rf else 56)
    ax2.set_ylabel("Goal-Free 200-Step Spatial Coverage IQM (% ± 95% CI) ↑")
    ax2.set_title(
        "(b) True Reset-Free Reward-Free Exploration (v2.3: goal_enabled=False in Train & Eval)"
        if has_v23_rf
        else "(b) Goal-Free Reward-Free Exploration (v2.2, ext_coef=0, goal_enabled=False)"
    )
    ax2.legend(fontsize=8.5, loc="upper left")
    ax2.grid(True, axis="y")

    fig.suptitle(
        "Pre-Registered N=30 Confirmatory Solve Rates & True Reset-Free Reward-Free Exploration (RTX 4080 SUPER)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    fig.savefig(out_dir / "coverage_across_regimes.png", dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_adversarial_heatmaps(agg: dict[str, Any], out_dir: pathlib.Path) -> None:
    """Diagram 4: 3-panel Matrix — Greedy Solve Rate %, Behavioral P(INTERACT|TV), Fixed-Horizon Coverage %."""
    _apply_style()
    methods = list(PRIMARY_METHODS)
    regimes = list(PRIMARY_REGIMES)
    m_labels = [METHOD_META[m][0] for m in methods]
    r_labels = [REGIME_TITLES[r] for r in regimes]

    sr_mat = np.zeros((len(methods), len(regimes)))
    pi_mat = np.zeros((len(methods), len(regimes)))
    fh_mat = np.zeros((len(methods), len(regimes)))

    for i, m in enumerate(methods):
        for j, r in enumerate(regimes):
            cell = agg["main_matrix"][r][m]
            sr_mat[i, j] = cell["solve_rate_greedy"]["rate"] * 100.0
            pi_mat[i, j] = cell["tail_p_interact_given_tv"]["iqm"] * 100.0
            fh_mat[i, j] = cell["eval_fixed_horizon_coverage"]["iqm"] * 100.0

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 7.2), dpi=200, sharey=True)
    panels = [
        (axes[0], sr_mat, "Held-Out Greedy Solve Rate (%) ↑", "viridis", "{:.0f}%"),
        (axes[1], pi_mat, "Behavioral P(INTERACT | TV Zone) (%) ↓\n(Uniform Random = 20%)", "magma_r", "{:.1f}%"),
        (axes[2], fh_mat, "Eval Fixed-Horizon Coverage IQM (%) ↑", "plasma", "{:.1f}%"),
    ]

    for ax, mat, title, cmap, fmt in panels:
        im = ax.imshow(mat, aspect="auto", cmap=cmap)
        ax.set_title(title, pad=10)
        ax.set_xticks(range(len(regimes)))
        ax.set_xticklabels(r_labels, rotation=24, ha="right", fontsize=8.8)
        vmin, vmax = float(mat.min()), float(mat.max())
        mid = vmin + 0.52 * (vmax - vmin + 1e-9)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                txt_col = "#0B1020" if (val > mid and not cmap.endswith("_r")) or (val < mid and cmap.endswith("_r")) else "#F8FAFC"
                ax.text(j, i, fmt.format(val), ha="center", va="center", fontsize=8.6, fontweight="bold", color=txt_col)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cbar.ax.tick_params(labelsize=8)

    axes[0].set_yticks(range(len(methods)))
    axes[0].set_yticklabels(m_labels, fontsize=9.3)

    fig.suptitle(
        "Single-GPU (cuda:0) Adversarial Benchmark Matrix — 10 Methods × 4 Regimes × 10 Seeds (* = Privileged Oracle State Count)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    fig.savefig(out_dir / "adversarial_vulnerability_heatmap.png", dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_epistemic_separation(agg: dict[str, Any], out_dir: pathlib.Path) -> None:
    """Diagram 5: Pre-Update & Clamping Invariant Proofs (10 Seeds) + Procedural Randomized Layout Generalization."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2), dpi=200)
    probes = agg["probes"]

    # Panel A: Pre-Update Invariant & Half-Normal Clamping Bias (10 seeds each on cuda:0!)
    ax = axes[0]
    p_ok = probes.get("probe_preorder|violate=False", {})
    p_bug = probes.get("probe_preorder|violate=True", {})
    p_cl = probes.get("probe_clamp|clamp=True", {})
    if p_ok and p_bug and p_cl:
        cats = ["Greedy Solve\nRate (%)", "P(INTERACT|TV)\n(% ↓)", "TV Dwell\n(% ↓)", "Fixed-Horizon\nCov (%)"]
        def _vec(d: dict[str, Any]) -> list[float]:
            return [
                d["solve_rate_greedy"]["rate"] * 100.0,
                d["tail_p_interact_given_tv"]["iqm"] * 100.0,
                d["tail_tv_dwell_rate"]["iqm"] * 100.0,
                d["eval_fixed_horizon_coverage"]["iqm"] * 100.0,
            ]
        v_ok, v_bug, v_cl = _vec(p_ok), _vec(p_bug), _vec(p_cl)
        cx = np.arange(len(cats))
        w = 0.25
        ax.bar(cx - w, v_ok, width=w, color="#06B6D4", label="Correct: Pre-Update + Signed LP")
        ax.bar(cx, v_bug, width=w, color="#EF4444", label="Violated: Post-Update Scoring")
        ax.bar(cx + w, v_cl, width=w, color="#F59E0B", label="Violated: Sample-Wise clamp(≥0)")
        for i in range(len(cats)):
            ax.text(i - w, v_ok[i] + 1.5, f"{v_ok[i]:.1f}", ha="center", fontsize=8, fontweight="bold", color="#67E8F9")
            ax.text(i, v_bug[i] + 1.5, f"{v_bug[i]:.1f}", ha="center", fontsize=8, fontweight="bold", color="#FCA5A5")
            ax.text(i + w, v_cl[i] + 1.5, f"{v_cl[i]:.1f}", ha="center", fontsize=8, fontweight="bold", color="#FDE68A")
        ax.set_xticks(cx)
        ax.set_xticklabels(cats, fontsize=9.0)
        ax.set_ylim(0, 112)
        ax.set_ylabel("Percentage (%)")
        ax.set_title("(a) γ-Progress Invariants: Pre-Update & Signed LP (10 Seeds)")
        ax.legend(fontsize=8.2, loc="upper right")
        ax.grid(True, axis="y")

    # Panel B: Fixed v2.1 Procedural Randomized Layout Generalization (matched layout_seed + OOD)
    ax2 = axes[1]
    supp_cells = agg.get("v2_1_supplement", {}).get("cells", {})
    proc_methods = ["no_curiosity", "noveld_simhash", "ensemble_disagreement", "gamma_progress", "gehc"]
    px = np.arange(len(proc_methods))
    w2 = 0.25
    fixed_sr = [agg["main_matrix"]["action_triggered_tv"][m]["solve_rate_greedy"]["rate"] * 100.0 for m in proc_methods]
    has_v21_proc = all(f"v21_procedural|{m}" in supp_cells for m in proc_methods)
    if has_v21_proc:
        proc_sr = [supp_cells[f"v21_procedural|{m}"]["solve_rate_greedy"]["rate"] * 100.0 for m in proc_methods]
        ood_sr = [supp_cells[f"v21_procedural|{m}"]["solve_rate_ood_greedy"]["rate"] * 100.0 for m in proc_methods]
        proc_pi = [supp_cells[f"v21_procedural|{m}"]["tail_p_interact_given_tv"]["iqm"] * 100.0 for m in proc_methods]
        ax2.bar(px - w2, fixed_sr, width=w2, color="#3B82F6", label="Fixed Map: Solve (%) ↑")
        ax2.bar(px, proc_sr, width=w2, color="#10B981", label="Procedural In-Dist (Matched Layout): Solve (%) ↑")
        ax2.bar(px + w2, ood_sr, width=w2, color="#A855F7", label="Zero-Shot OOD Layout: Solve (%) ↑")
        ax2.plot(px, proc_pi, "s--", color="#F43F5E", lw=2.2, ms=7, label="Procedural In-Dist: P(INTERACT|TV) (%) ↓")
        ax2.set_title("(b) Fixed v2.1 Procedural Layout: In-Dist vs. Zero-Shot OOD (10 Seeds)")
    else:
        proc_sr = [probes[f"probe_procedural|{m}"]["solve_rate_greedy"]["rate"] * 100.0 for m in proc_methods]
        proc_pi = [probes[f"probe_procedural|{m}"]["tail_p_interact_given_tv"]["iqm"] * 100.0 for m in proc_methods]
        ax2.bar(px - w2 / 2, fixed_sr, width=w2, color="#3B82F6", label="Fixed Map: Greedy Solve Rate (%) ↑")
        ax2.bar(px + w2 / 2, proc_sr, width=w2, color="#10B981", label="Procedural Map: Greedy Solve Rate (%) ↑")
        ax2.plot(px, proc_pi, "s--", color="#F43F5E", lw=2.2, ms=7, label="Procedural Map: P(INTERACT|TV) (%) ↓")
        ax2.set_title("(b) Procedural Randomized TV & Pillar Generalization (10 Seeds)")
    ax2.axhline(20.0, color="#94A3B8", ls=":", lw=1.3, label="Uniform Action Chance (20%)")
    ax2.set_xticks(px)
    ax2.set_xticklabels([METHOD_META[m][0] for m in proc_methods], rotation=20, ha="right", fontsize=8.8)
    ax2.set_ylim(0, 122)
    ax2.set_ylabel("Percentage (%)")
    ax2.legend(fontsize=7.6, loc="upper right")
    ax2.grid(True, axis="y")

    fig.suptitle(
        "Empirical Invariant Verification & Out-of-Map Procedural Generalization (RTX 4080 SUPER)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    fig.savefig(out_dir / "epistemic_aleatoric_separation.png", dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_ablations_and_redteam(agg: dict[str, Any], out_dir: pathlib.Path) -> None:
    """Diagram 6: 2x2 True Surgical GEHC Ablations + Gamma Sweep + Per-Dim Beta Sweep + Multi-Cycle Oscillator."""
    _apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.6), dpi=200)
    probes = agg["probes"]

    # (a) Exploratory GEHC Ablations + Controls (10 seeds; 0/12 base ablations Fisher p<0.05)
    ax = axes[0, 0]
    abl = agg["gehc_ablations"]
    supp_cells = agg.get("v2_1_supplement", {}).get("cells", {})
    supp22_cells = agg.get("v2_2_supplement", {}).get("cells", {})
    variants = [
        ("gehc_full", "GEHC Full", "#EC4899"),
        ("gehc_no_hindsight", "− Hindsight", "#60A5FA"),
        ("gehc_no_gamma_true_removal", "− γ-LP (True=0)", "#06B6D4"),
        ("gehc_progress_to_raw_error", "γ-LP → RawErr", "#EF4444"),
        ("gehc_no_dual_shadow", "− Dual Shadow", "#F59E0B"),
        ("gehc_no_geodesic", "− Fisher-Rao", "#A855F7"),
        ("gehc_no_empowerment", "− Emp. Gate", "#10B981"),
    ]
    abl_regs = ("action_triggered_tv", "persistive_noise")
    extra_bars: list[tuple[str, str, list[float], str]] = []
    if all(f"v21_control|{r}|constant_bonus" in supp_cells for r in abl_regs):
        extra_bars.append(
            (
                "Const Bonus (r=1)",
                "#94A3B8",
                [supp_cells[f"v21_control|{r}|constant_bonus"]["solve_rate_greedy"]["rate"] * 100.0 for r in abl_regs],
                "//",
            )
        )
    if all(f"v22_shuffled|{r}|shuffled_gehc_geo" in supp22_cells for r in abl_regs):
        extra_bars.append(
            (
                "Shuffled Geo",
                "#CBD5E1",
                [supp22_cells[f"v22_shuffled|{r}|shuffled_gehc_geo"]["solve_rate_greedy"]["rate"] * 100.0 for r in abl_regs],
                "..",
            )
        )
    n_bars = len(variants) + len(extra_bars)
    x = np.arange(len(abl_regs))
    w = 0.84 / n_bars
    for k, (vk, vl, vc) in enumerate(variants):
        vals = [abl[r][vk]["solve_rate_greedy"]["rate"] * 100.0 for r in abl_regs]
        ax.bar(x + (k - (n_bars - 1) / 2.0) * w, vals, width=w, label=vl, color=vc, alpha=0.92)
    for j, (elbl, ecol, evals, ehatch) in enumerate(extra_bars):
        k = len(variants) + j
        ax.bar(
            x + (k - (n_bars - 1) / 2.0) * w,
            evals,
            width=w,
            label=elbl,
            color=ecol,
            hatch=ehatch,
            edgecolor="#0F172A",
            alpha=0.92,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(["Action-Triggered TV", "Persistive AR(1) Noise"], fontsize=9.5)
    ax.set_ylim(0, 122)
    ax.set_ylabel("Greedy Solve Rate (%) ↑")
    ax.set_title("(a) Exploratory GEHC Ablations & Shuffled/Const Controls (10 Seeds, n.s.)")
    ax.legend(ncol=3, fontsize=7.1, loc="upper right")
    ax.grid(True, axis="y")

    # (b) Gamma-Progress Attentional Indifference Sweep (5 seeds)
    ax = axes[0, 1]
    gx = np.arange(len(GAMMA_SWEEP_VALUES))
    g_sr = [probes[f"probe_gamma|g={g}"]["solve_rate_greedy"]["rate"] * 100.0 for g in GAMMA_SWEEP_VALUES]
    g_pi = [probes[f"probe_gamma|g={g}"]["tail_p_interact_given_tv"]["iqm"] * 100.0 for g in GAMMA_SWEEP_VALUES]
    ax.plot(gx, g_sr, "o-", color="#06B6D4", lw=2.4, ms=7, label="Greedy Solve Rate (%) ↑")
    ax.plot(gx, g_pi, "s--", color="#EF4444", lw=2.2, ms=7, label="P(INTERACT | TV Zone) (%) ↓")
    ax.axhline(20.0, color="#94A3B8", ls=":", lw=1.2, label="Uniform Chance (20%)")
    ax.set_xticks(gx)
    ax.set_xticklabels([str(g) for g in GAMMA_SWEEP_VALUES])
    ax.set_ylim(0, 108)
    ax.set_xlabel("EMA Shadow Decay γ")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("(b) γ-Progress Attentional Indifference Sweep (Action TV, 5 Seeds)")
    ax.legend(fontsize=8.3)
    ax.grid(True)

    # (c) Per-Dim Normalized Beta_KL Sweep on Hindsight Beta-VAE Proxy (5 seeds)
    ax = axes[1, 0]
    bx = np.arange(len(BETA_SWEEP_VALUES))
    b_sr = [probes[f"probe_beta|beta={b}"]["solve_rate_greedy"]["rate"] * 100.0 for b in BETA_SWEEP_VALUES]
    b_pi = [probes[f"probe_beta|beta={b}"]["tail_p_interact_given_tv"]["iqm"] * 100.0 for b in BETA_SWEEP_VALUES]
    ax.plot(bx, b_sr, "o-", color="#3B82F6", lw=2.4, ms=7, label="Greedy Solve Rate (%) ↑")
    ax.plot(bx, b_pi, "s--", color="#EF4444", lw=2.2, ms=7, label="P(INTERACT | TV Zone) (%) ↓")
    ax.axhline(20.0, color="#94A3B8", ls=":", lw=1.2, label="Uniform Chance (20%)")
    ax.set_xticks(bx)
    ax.set_xticklabels([str(b) for b in BETA_SWEEP_VALUES])
    ax.set_ylim(0, 108)
    ax.set_xlabel("Per-Dim KL Weight β_KL (Consistent Mean-MSE + β·Mean-KL)")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("(c) Hindsight β-VAE Reward-Formula Noise Payment Sweep (5 Seeds)")
    ax.legend(fontsize=8.3)
    ax.grid(True)

    # (d) Common-Budget (192-Update) Multi-Cycle Oscillator Sweep (v2.2, zero budget confound!)
    ax = axes[1, 1]
    common_periods = (128, 512, 1024)
    has_v22_osc = all(f"v22_osc_192|period={p}|gamma_progress" in supp22_cells for p in common_periods)
    if has_v22_osc:
        px = np.arange(len(common_periods))
        for m, col, mk in (("gamma_progress", "#06B6D4", "o"), ("gehc", "#EC4899", "^"), ("noveld_simhash", "#F59E0B", "s")):
            sr_v = [supp22_cells[f"v22_osc_192|period={p}|{m}"]["solve_rate_greedy"]["rate"] * 100.0 for p in common_periods]
            pi_v = [supp22_cells[f"v22_osc_192|period={p}|{m}"]["tail_p_interact_given_tv"]["iqm"] * 100.0 for p in common_periods]
            ax.plot(px, sr_v, f"{mk}-", color=col, lw=2.4, ms=7.5, label=f"{METHOD_META[m][0]}: Solve % ↑")
            ax.plot(px, pi_v, f"{mk}--", color=col, lw=1.7, ms=5.5, alpha=0.82, label=f"{METHOD_META[m][0]}: P(int|osc) %")
        ax.set_xticks(px)
        ax.set_xticklabels([f"P={p}\n(192 upd)" for p in common_periods])
        ax.set_xlabel("Oscillator Switching Period (Matched 192-Update Budget, ≥3 Full Cycles)")
        ax.set_title("(d) Budget-Matched Oscillator Revisit Test: 192 Updates (v2.2, 5 Seeds)")
    else:
        avail_periods = [
            p for p in OSCILLATOR_PERIODS
            if f"probe_osc|period={p}|gamma_progress" in probes or f"v21_osc|period={p}|gamma_progress" in supp_cells
        ]
        px = np.arange(len(avail_periods))
        for m, col, mk in (("gamma_progress", "#06B6D4", "o"), ("gehc", "#EC4899", "^"), ("noveld_simhash", "#F59E0B", "s")):
            sr_v, pi_v = [], []
            for p in avail_periods:
                cell = supp_cells.get(f"v21_osc|period={p}|{m}") or probes[f"probe_osc|period={p}|{m}"]
                sr_v.append(cell["solve_rate_greedy"]["rate"] * 100.0)
                pi_v.append(cell["tail_p_interact_given_tv"]["iqm"] * 100.0)
            ax.plot(px, sr_v, f"{mk}-", color=col, lw=2.3, ms=7, label=f"{METHOD_META[m][0]}: Solve % ↑")
            ax.plot(px, pi_v, f"{mk}--", color=col, lw=1.6, ms=5.5, alpha=0.8, label=f"{METHOD_META[m][0]}: P(int|osc) %")
        ax.set_xticks(px)
        ax.set_xticklabels([f"{p}\n(≥3 cyc)" for p in avail_periods])
        ax.set_xlabel("Oscillator Switching Period (Env Steps; Every Run ≥ 12×Period Steps)")
        ax.set_title("(d) Multi-Cycle Oscillator Revisit Test: 32–1024 (5 Seeds)")
    ax.set_ylim(0, 118)
    ax.set_ylabel("Percentage (%)")
    ax.legend(fontsize=7.2, ncol=2, loc="center left")
    ax.grid(True)

    fig.suptitle(
        "Surgical Ablations, Hyperparameter Sensitivity, and Multi-Cycle Oscillator Stress Tests",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out_dir / "ablation_and_redteam_sweeps.png", dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_gpu_and_sympy(agg: dict[str, Any], out_dir: pathlib.Path) -> None:
    """Diagram 7: Warmup + 3-Rep Median/IQR GPU Scaling & Exact Implemented Fisher-Rao vs KL."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.0), dpi=200)

    ax = axes[0]
    rows = agg["gpu_scaling"]["rows"]
    by_dev: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_dev[r["device"]].append(r)

    dev_colors = {"cpu": "#94A3B8", "cuda:0": "#06B6D4", "cuda:1": "#EC4899"}
    dev_offsets = {"cpu": 8, "cuda:0": 9, "cuda:1": -14}
    for dev, d_rows in by_dev.items():
        d_rows = sorted(d_rows, key=lambda x: x["num_envs"])
        bsz = [r["num_envs"] for r in d_rows]
        med = [r["steps_per_sec"] / 1000.0 for r in d_rows]
        lo = [max(0.0, (r["steps_per_sec"] - r.get("steps_per_sec_q25", r["steps_per_sec"])) / 1000.0) for r in d_rows]
        hi = [max(0.0, (r.get("steps_per_sec_q75", r["steps_per_sec"]) - r["steps_per_sec"]) / 1000.0) for r in d_rows]
        col = dev_colors.get(dev, "#F59E0B")
        ax.errorbar(bsz, med, yerr=[lo, hi], fmt="o-", lw=2.4, ms=7, capsize=3, color=col, label=f"{dev}: {d_rows[0]['device_name']}")
        for bx, sy in zip(bsz, med):
            if dev == "cuda:0" and bx in (32, 64):
                dy_pt = -14
            else:
                dy_pt = dev_offsets.get(dev, 7)
            ax.annotate(f"{sy:.1f}k", (bx, sy), textcoords="offset points", xytext=(0, dy_pt), ha="center", fontsize=8, fontweight="bold", color=col)

    ax.set_xscale("log", base=2)
    ax.set_xticks([32, 64, 128, 256, 512])
    ax.set_xticklabels(["32", "64", "128", "256", "512"])
    ax.set_ylim(0, 100)
    ax.set_xlabel("Parallel Vectorized Environments (Batch Size B)")
    ax.set_ylabel("Median Throughput (Thousand Env Steps / s ± IQR)")
    ax.set_title("(a) Vectorized GEHC+PPO Scaling (Warmup + 3 Reps)")
    ax.legend(fontsize=8.5, loc="upper left")
    dev_errs = agg["gpu_scaling"].get("device_errors", {})
    if dev_errs:
        err_lines = [f"Quarantined {k}: {v}" for k, v in dev_errs.items()]
        ax.text(
            0.02,
            0.04,
            "\n".join(err_lines),
            transform=ax.transAxes,
            fontsize=7.6,
            color="#FCA5A5",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#1F2937", "edgecolor": "#EF4444", "alpha": 0.92},
        )
    ax.grid(True)

    # Panel B: Exact implemented 4*arcsin(half_chord) == 2*arccos(BC) vs old buggy 0.71x vs KL
    ax2 = axes[1]
    p0 = 0.5
    q_grid = np.linspace(0.5, 0.999, 400)
    kl_rev = p0 * np.log(p0 / q_grid) + (1 - p0) * np.log((1 - p0) / (1 - q_grid))
    kl_fwd = q_grid * np.log(q_grid / p0) + (1 - q_grid) * np.log((1 - q_grid) / (1 - p0))
    half_chord = 0.5 * np.sqrt((np.sqrt(p0) - np.sqrt(q_grid)) ** 2 + (np.sqrt(1 - p0) - np.sqrt(1 - q_grid)) ** 2)
    d_fr_exact = 4.0 * np.arcsin(np.clip(half_chord, 0.0, 1.0 / math.sqrt(2.0)))
    half_d_fr_sq = 0.5 * (d_fr_exact**2)

    ax2.plot(q_grid, kl_rev, color="#EF4444", lw=2.3, label="D_KL(p || q)  [Unbounded Explosion → ∞]")
    ax2.plot(q_grid, kl_fwd, color="#F59E0B", lw=2.0, ls="--", label="D_KL(q || p)  [Violates Triangle Ineq.]")
    ax2.plot(q_grid, half_d_fr_sq, color="#A855F7", lw=2.6, label="½ d_FR(p,q)²  [Exact Local KL Match, Bounded]")
    ax2.plot(q_grid, d_fr_exact, color="#06B6D4", lw=2.2, ls="-.", label="d_FR = 4·arcsin(½‖√p−√q‖)  [∈ [0, π]]")
    ax2.set_ylim(0, 4.0)
    ax2.set_xlabel("Posterior Probability q (Prior p = 0.5 on Binary Simplex Δ¹)")
    ax2.set_ylabel("Magnitude (nats / rad)")
    ax2.set_title("(b) Exact Implemented Fisher-Rao Formula vs. KL Boundary Explosion")
    ax2.legend(fontsize=8.1, loc="upper left")
    ax2.grid(True)

    fig.suptitle(
        "Hardware Throughput Scaling (Median ± IQR) & Exact Fisher-Rao Riemannian Metric",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    fig.savefig(out_dir / "gpu_scaling_and_sympy.png", dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)


def generate_all_diagrams(results_dir: pathlib.Path, out_dir: pathlib.Path) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    agg = json.loads((results_dir / "aggregated_summary.json").read_text())

    plot_architecture_gehc(out_dir)
    plot_pgis_taxonomy(out_dir)
    plot_solve_rate_and_rewardfree(agg, out_dir)
    plot_adversarial_heatmaps(agg, out_dir)
    plot_epistemic_separation(agg, out_dir)
    plot_ablations_and_redteam(agg, out_dir)
    plot_gpu_and_sympy(agg, out_dir)

    return sorted(p.name for p in out_dir.glob("*.png"))


if __name__ == "__main__":
    files = generate_all_diagrams(pathlib.Path("results"), pathlib.Path("diagrams"))
    print("Generated diagrams:", files)
