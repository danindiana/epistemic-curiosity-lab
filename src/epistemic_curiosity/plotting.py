"""Publication-quality diagram and chart generator for Epistemic Curiosity Lab.

Generates 7 high-DPI figures in diagrams/ directly from dual-GPU experiment JSON outputs
and symbolic verification results, plus crisp architectural & PGIS taxonomy diagrams.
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

from epistemic_curiosity.envs import ALL_REGIMES
from epistemic_curiosity.mechanisms import ALL_METHODS

# Consistent publication palette (colorblind-friendly, high contrast)
METHOD_META: dict[str, tuple[str, str]] = {
    "no_curiosity": ("No Curiosity (PPO)", "#64748B"),
    "icm": ("ICM (Pathak '17)", "#EF4444"),
    "rnd": ("RND (Burda '19)", "#F97316"),
    "noveld": ("NovelD (Zhang '21)", "#EAB308"),
    "ensemble_disagreement": ("Ensemble Disagr.", "#A855F7"),
    "gamma_progress": ("γ-Progress (AWML)", "#06B6D4"),
    "hindsight_curiosity": ("Hindsight Curiosity", "#3B82F6"),
    "variational_empowerment": ("Var. Empowerment", "#10B981"),
    "gehc": ("GEHC (Ours, PGIS)", "#EC4899"),
}

REGIME_TITLES: dict[str, str] = {
    "clean_sparse": "1. Clean Sparse Maze",
    "passive_noisy_tv": "2. Passive Noisy TV",
    "action_triggered_tv": "3. Action-Triggered TV",
    "persistive_noise": "4. Persistive AR(1) Noise",
    "nonstationary_oscillator": "5. Non-Stationary Oscillator",
    "deceptive_hindsight_siphon": "6. Deceptive Hindsight Siphon",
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
    title_color: str = "#F8FAFC",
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
    ax.text(
        x + w / 2,
        y + h * 0.66,
        title,
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color=title_color,
    )
    ax.text(
        x + w / 2,
        y + h * 0.28,
        subtitle,
        ha="center",
        va="center",
        fontsize=8.3,
        color="#CBD5E1",
    )


def _arrow(ax: plt.Axes, x0: float, y0: float, x1: float, y1: float, color: str = "#94A3B8", label: str = "") -> None:
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops={"arrowstyle": "-|>,head_length=0.6,head_width=0.35", "color": color, "lw": 1.8},
    )
    if label:
        mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        ax.text(
            mx,
            my + 0.018,
            label,
            ha="center",
            va="bottom",
            fontsize=8.0,
            color=color,
            fontweight="bold",
        )


def plot_architecture_gehc(out_dir: pathlib.Path) -> None:
    """Diagram 1: GEHC Causal-Epistemic Architecture & Dual-Head PPO Loop."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(14, 7.8), dpi=220)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.96,
        "GEHC: Geodesic-Empowerment Hindsight-Progress Curiosity Architecture",
        ha="center",
        va="center",
        fontsize=15,
        fontweight="bold",
        color="#F8FAFC",
    )
    ax.text(
        0.5,
        0.922,
        "Strictly Pre-Update Scored Composition of Four PGIS-Verified Scientific Primitives + Dual-Head PPO",
        ha="center",
        va="center",
        fontsize=10,
        color="#94A3B8",
    )

    # Left: CurioMaze-GPU Environment
    _draw_box(
        ax,
        0.02,
        0.44,
        0.18,
        0.34,
        "CurioMaze-GPU\n(6 Adversarial Regimes)",
        "128+ parallel CUDA envs\nSparse Key -> Goal\nNoisy TV / Persistive AR(1)\nOscillator / Hindsight Siphon",
        fc="#162038",
        ec="#38BDF8",
    )

    # Top-Center: Hindsight Bottleneck
    _draw_box(
        ax,
        0.26,
        0.69,
        0.25,
        0.17,
        "1. Adaptive Hindsight Bottleneck",
        "q_ψ(z | s, a, s')  [Dual-Lagrange β_t]\nAbsorbs aleatoric & persistive noise\nwhile preventing shortcut collapse",
        fc="#1B1E3D",
        ec="#60A5FA",
    )

    # Mid-Center: Dual-Timescale gamma-Progress
    _draw_box(
        ax,
        0.26,
        0.45,
        0.25,
        0.18,
        "2. Dual-Timescale γ-Progress",
        "θ_fast (γ=0.96) & θ_slow (γ=0.995)\nr_prog = min(ΔL_fast, ΔL_slow) [Signed]\nZero asymptotic white-noise bias (C1 fix)",
        fc="#102A3A",
        ec="#06B6D4",
    )

    # Bottom-Center: Fisher-Rao Geodesic Prototype-Shift Surrogate
    _draw_box(
        ax,
        0.26,
        0.22,
        0.25,
        0.17,
        "3. Fisher-Rao Prototype Shift",
        "d_FR = 2 arcsin(H(b_old, b_new)) ∈ [0, π]\nPrior-dropout (z=0) dual-shadow min\nExact d_FR(p,p)=0 via Hellinger-arcsin",
        fc="#26173C",
        ec="#C084FC",
    )

    # Bottom-Right-Center: Variational Empowerment Gate
    _draw_box(
        ax,
        0.56,
        0.22,
        0.21,
        0.17,
        "4. Empowerment Gate",
        "Barber-Agakov Lower Bound\nE_φ = log q_φ(a|s',s) - log p(a|s)\nGate g_t = 0.35 + 0.65 σ(E_φ)",
        fc="#0E2C28",
        ec="#10B981",
    )

    # Pre-Update Fusion Box
    _draw_box(
        ax,
        0.56,
        0.50,
        0.21,
        0.24,
        "Pre-Update Reward Fusion",
        "r_GEHC = g_t · (r_prog + λ·d_FR/π)\n\nEvaluated BEFORE θ_new step\n(PGIS pre-update invariant)",
        fc="#2F132B",
        ec="#EC4899",
    )

    # Right: Dual-Head PPO
    _draw_box(
        ax,
        0.82,
        0.38,
        0.16,
        0.40,
        "Dual-Head PPO\n(CUDA Actor-Critic)",
        "Episodic V_ext(s)\nNon-Episodic V_int(s)\nRunning σ_int scaling\nA = c_e A_ext + c_i A_int",
        fc="#1E293B",
        ec="#F59E0B",
    )

    # Bottom bar: Post-Score Update & Dual-GPU Execution
    _draw_box(
        ax,
        0.02,
        0.04,
        0.96,
        0.11,
        "Strict Ordering Protocol & Dual-GPU Parallel Harness (RTX 4080 SUPER sm_89 + RTX 5070 sm_120)",
        "Step 1: Rollout batch on GPU  ->  Step 2: Score r_int(x_t) with frozen weights  ->  Step 3: Mini-batch world-model & EMA updates  ->  Step 4: Dual-Head PPO policy step",
        fc="#0F172A",
        ec="#475569",
    )

    # Arrows
    _arrow(ax, 0.20, 0.66, 0.26, 0.76, "#60A5FA", "(s,a,s')")
    _arrow(ax, 0.20, 0.58, 0.26, 0.54, "#06B6D4")
    _arrow(ax, 0.20, 0.50, 0.26, 0.31, "#C084FC")
    _arrow(ax, 0.385, 0.69, 0.385, 0.63, "#60A5FA", "z_t")
    _arrow(ax, 0.51, 0.55, 0.56, 0.61, "#06B6D4", "r_prog")
    _arrow(ax, 0.51, 0.31, 0.56, 0.56, "#C084FC", "d_FR/π")
    _arrow(ax, 0.665, 0.39, 0.665, 0.50, "#10B981", "g_t")
    _arrow(ax, 0.77, 0.62, 0.82, 0.62, "#EC4899", "r_int")
    _arrow(ax, 0.90, 0.78, 0.90, 0.88, "#F59E0B")
    ax.plot([0.90, 0.11, 0.11], [0.88, 0.88, 0.78], color="#F59E0B", lw=1.8)
    _arrow(ax, 0.11, 0.80, 0.11, 0.78, "#F59E0B")
    ax.text(0.50, 0.892, "Action Policy π(a | s) Feedback Loop", ha="center", color="#F59E0B", fontsize=8.5, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_dir / "architecture_gehc.png", dpi=220, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_pgis_taxonomy(out_dir: pathlib.Path) -> None:
    """Diagram 2: PGIS Epistemic Mechanism Graph & Verified Boundaries."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(14, 7.6), dpi=220)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.955,
        "PGIS Knowledge Graph: Artificial Curiosity Mechanisms & Verified Epistemic Boundaries",
        ha="center",
        va="center",
        fontsize=14.5,
        fontweight="bold",
    )
    ax.text(
        0.5,
        0.918,
        "Strictly Separating Symbolically Verified Equivalences, Conditional Boundaries, Structural Analogies, and Counterexamples",
        ha="center",
        va="center",
        fontsize=9.8,
        color="#94A3B8",
    )

    # Nodes
    _draw_box(ax, 0.04, 0.65, 0.24, 0.17, "ICM (Forward Error)", "r_i = ½‖f(φ(s),a) - φ(s')‖²\nPGIS: verified_conditional\nFails on Action-Triggered TV", "#2B1418", "#EF4444")
    _draw_box(ax, 0.04, 0.34, 0.24, 0.17, "RND & NovelD", "r_i = ‖f̂(s') - f_rand(s')‖²\nPGIS: verified_conditional\nFails on High-Entropy TV Frames", "#2C1D11", "#F97316")
    _draw_box(ax, 0.38, 0.66, 0.26, 0.18, "γ-Progress (AWML)", "r_LP = L(θ_old, x) - L(θ_new, x)\nPGIS: symbolically_verified\nImmune to stationary white noise", "#0F2936", "#06B6D4")
    _draw_box(ax, 0.38, 0.35, 0.26, 0.18, "Bayesian Surprise / VIME", "E[r_i] = I(S'; Θ | s, a, D)\nPGIS: symbolically_verified\nOrder-invariant; intractable exact BNN", "#161F3E", "#3B82F6")
    _draw_box(ax, 0.72, 0.66, 0.24, 0.18, "Fisher-Rao Geodesic", "d_FR(p,q) = 2 arccos(Σ√(p_i q_i))\nPGIS: symbolically_verified\nBounded metric ∈ [0, π] on Δ^(n-1)", "#27173E", "#A855F7")
    _draw_box(ax, 0.72, 0.35, 0.24, 0.18, "Variational Empowerment", "E_φ = E[log q_φ(a|s',s) - log p(a|s)]\nPGIS: symbolically_verified\nCompetence / controllability bound", "#0F2E28", "#10B981")
    _draw_box(ax, 0.04, 0.07, 0.24, 0.16, "Info-Geom f_α Curiosity", "f_α(x) = (x^(α+1)-1)/(1-α²)\nα→-1 Shannon, α=-½ count 1/√N\nPGIS: symbolically_verified", "#2B2512", "#EAB308")
    _draw_box(ax, 0.38, 0.07, 0.26, 0.16, "Curiosity in Hindsight", "q_ψ(z|s,a,s') absorbs aleatoric noise\nSurvives Persistive Noise (Jarrett et al.)\nRisk: β_KL shortcut collapse", "#1A2540", "#60A5FA")
    _draw_box(ax, 0.72, 0.07, 0.24, 0.16, "GEHC (Composed)", "Hindsight + Dual γ-Progress\n+ Fisher-Rao + Empowerment Gate\nEmpirical Hypothesis (Red-Teamed)", "#33142C", "#EC4899")

    # Edges with explicit PGIS epistemic labels
    _arrow(ax, 0.38, 0.75, 0.28, 0.75, "#EF4444", "COUNTEREXAMPLE\n(srel_7b79a840)")
    _arrow(ax, 0.51, 0.66, 0.51, 0.53, "#F59E0B", "CONDITIONAL ONLY\n(EMA swap refutes ≡)")
    _arrow(ax, 0.16, 0.65, 0.16, 0.51, "#94A3B8", "STRUCTURALLY\nANALOGOUS")
    _arrow(ax, 0.16, 0.23, 0.16, 0.34, "#EAB308", "ANALOGOUS\n(f_α novelty)")
    _arrow(ax, 0.72, 0.70, 0.64, 0.48, "#A855F7", "APPROXIMATES\n(local ½d²=KL)")
    _arrow(ax, 0.64, 0.44, 0.72, 0.44, "#10B981", "ANALOGOUS\n(MI dual)")
    _arrow(ax, 0.64, 0.15, 0.72, 0.15, "#EC4899", "COMPOSES")
    _arrow(ax, 0.84, 0.35, 0.84, 0.23, "#EC4899", "GATES")

    fig.tight_layout()
    fig.savefig(out_dir / "pgis_mechanism_taxonomy.png", dpi=220, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_coverage_curves(main_raw: list[dict[str, Any]], out_dir: pathlib.Path) -> None:
    """Diagram 3: 2x3 Episodic State Coverage learning curves with 95% CI bands."""
    _apply_style()
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.2), dpi=200, sharex=True, sharey=True)
    axes_flat = axes.flatten()

    grouped: dict[tuple[str, str], list[list[dict[str, float]]]] = defaultdict(list)
    for r in main_raw:
        if not r.get("ok"):
            continue
        grouped[(r["config"]["regime"], r["config"]["method"])].append(r["history"])

    for idx, regime in enumerate(ALL_REGIMES):
        ax = axes_flat[idx]
        for method in ALL_METHODS:
            hists = grouped.get((regime, method), [])
            if not hists:
                continue
            steps = np.array([h["total_steps"] / 1000.0 for h in hists[0]])
            mat = np.array([[h["episodic_coverage"] for h in hist] for hist in hists])
            mean = mat.mean(axis=0)
            se = mat.std(axis=0, ddof=1) / max(1.0, math.sqrt(mat.shape[0])) if mat.shape[0] > 1 else np.zeros_like(mean)
            label, color = METHOD_META[method]
            lw = 2.6 if method == "gehc" else (1.5 if method == "no_curiosity" else 1.8)
            ls = "--" if method == "no_curiosity" else "-"
            ax.plot(steps, mean * 100.0, label=label, color=color, lw=lw, ls=ls, zorder=5 if method == "gehc" else 3)
            ax.fill_between(steps, (mean - 1.96 * se) * 100.0, (mean + 1.96 * se) * 100.0, color=color, alpha=0.14)

        ax.set_title(REGIME_TITLES[regime])
        ax.set_ylim(0.0, 58.0)
        ax.grid(True)
        if idx >= 3:
            ax.set_xlabel("Environment Steps (Thousands)")
        if idx % 3 == 0:
            ax.set_ylabel("Episodic State Coverage (%)")

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=True, bbox_to_anchor=(0.5, 0.01), fontsize=9.2)
    fig.suptitle(
        "Episodic Exploration Coverage Across 6 Adversarial Curiosity Regimes (5 Seeds, Mean ± 95% CI)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.08, 1.0, 0.94])
    fig.savefig(out_dir / "coverage_across_regimes.png", dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_adversarial_heatmaps(agg: dict[str, Any], out_dir: pathlib.Path) -> None:
    """Diagram 4: 3-panel Vulnerability & Performance Matrix across 9 methods x 6 regimes."""
    _apply_style()
    table = agg["main_matrix"]["table"]
    methods = list(ALL_METHODS)
    regimes = list(ALL_REGIMES)
    m_labels = [METHOD_META[m][0] for m in methods]
    r_labels = [REGIME_TITLES[r].split(". ")[1] for r in regimes]

    cov_mat = np.zeros((len(methods), len(regimes)))
    tv_mat = np.zeros((len(methods), len(regimes)))
    goal_mat = np.zeros((len(methods), len(regimes)))

    for i, m in enumerate(methods):
        for j, r in enumerate(regimes):
            cell = table[r][m]
            cov_mat[i, j] = cell["tail_episodic_coverage"]["mean"] * 100.0
            tv_mat[i, j] = cell["tail_tv_trigger_rate"]["mean"] * 100.0
            goal_mat[i, j] = cell["total_full_goals"]["mean"]

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 6.8), dpi=200, sharey=True)
    panels = [
        (axes[0], cov_mat, "Tail Episodic Coverage (%) ↑", "viridis", "{:.1f}%"),
        (axes[1], tv_mat, "Noisy TV / Trap Trigger Rate (%) ↓", "magma_r", "{:.1f}%"),
        (axes[2], goal_mat, "Sparse Key+Goal Solves (Mean) ↑", "plasma", "{:.0f}"),
    ]

    for ax, mat, title, cmap, fmt in panels:
        im = ax.imshow(mat, aspect="auto", cmap=cmap)
        ax.set_title(title, pad=10)
        ax.set_xticks(range(len(regimes)))
        ax.set_xticklabels(r_labels, rotation=28, ha="right", fontsize=8.8)
        vmin, vmax = float(mat.min()), float(mat.max())
        mid = vmin + 0.52 * (vmax - vmin + 1e-9)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                txt_col = "#0B1020" if (val > mid and not cmap.endswith("_r")) or (val < mid and cmap.endswith("_r")) else "#F8FAFC"
                ax.text(j, i, fmt.format(val), ha="center", va="center", fontsize=8.5, fontweight="bold", color=txt_col)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cbar.ax.tick_params(labelsize=8)

    axes[0].set_yticks(range(len(methods)))
    axes[0].set_yticklabels(m_labels, fontsize=9.5)

    fig.suptitle(
        "Adversarial Vulnerability & Exploration Matrix (9 PGIS Curiosity Engines × 6 Regimes, 5 Seeds Each)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    fig.savefig(out_dir / "adversarial_vulnerability_heatmap.png", dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_epistemic_separation(agg: dict[str, Any], out_dir: pathlib.Path) -> None:
    """Diagram 5: Epistemic-vs-Aleatoric Separation AUROC & Pre-Update Invariant Proof."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), dpi=200)

    # Panel A: Epistemic-vs-Aleatoric AUROC across the 3 stochastic TV regimes
    ax = axes[0]
    stoch_regimes = ("action_triggered_tv", "persistive_noise", "deceptive_hindsight_siphon")
    methods = [m for m in ALL_METHODS if m != "no_curiosity"]
    x = np.arange(len(methods))
    width = 0.26
    r_colors = ["#F43F5E", "#38BDF8", "#A855F7"]

    for k, reg in enumerate(stoch_regimes):
        means = []
        errs = []
        for m in methods:
            c = agg["main_matrix"]["table"][reg][m]["epistemic_auroc_mean"]
            means.append(c["mean"])
            errs.append(max(0.0, c["ci_hi"] - c["mean"]))
        ax.bar(
            x + (k - 1) * width,
            means,
            width=width,
            yerr=errs,
            capsize=3,
            label=REGIME_TITLES[reg].split(". ")[1],
            color=r_colors[k],
            alpha=0.9,
        )

    ax.axhline(0.5, color="#94A3B8", ls="--", lw=1.4, label="Random Chance (0.50)")
    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_META[m][0] for m in methods], rotation=28, ha="right", fontsize=8.8)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Epistemic vs. Aleatoric Separation AUROC ↑")
    ax.set_title("(a) Can Intrinsic Reward Rank Real Rooms Above TV Noise?")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(True, axis="y")

    # Panel B: Pre-update vs Post-update scoring bug (PGIS mech_learning_progress_gamma invariant)
    ax2 = axes[1]
    probes = agg["adversarial_probes"]
    p_ok = probes.get("probe_preorder|violate=False", {})
    p_bug = probes.get("probe_preorder|violate=True", {})
    if p_ok and p_bug:
        cats = ["Episodic\nCoverage (%)", "TV Trigger\nRate (%)", "TV Dwell\nRate (%)", "Epistemic\nAUROC (×100)"]
        ok_vals = [
            p_ok["tail_episodic_coverage"]["mean"] * 100,
            p_ok["tail_tv_trigger_rate"]["mean"] * 100,
            p_ok["tail_tv_dwell_rate"]["mean"] * 100,
            p_ok["epistemic_auroc_mean"]["mean"] * 100,
        ]
        bug_vals = [
            p_bug["tail_episodic_coverage"]["mean"] * 100,
            p_bug["tail_tv_trigger_rate"]["mean"] * 100,
            p_bug["tail_tv_dwell_rate"]["mean"] * 100,
            p_bug["epistemic_auroc_mean"]["mean"] * 100,
        ]
        cx = np.arange(len(cats))
        ax2.bar(cx - 0.18, ok_vals, width=0.34, color="#06B6D4", label="Correct Pre-Update Scoring (PGIS Invariant)")
        ax2.bar(cx + 0.18, bug_vals, width=0.34, color="#EF4444", label="Violated Post-Update Scoring (In-Sample Bias)")
        for i, (v1, v2) in enumerate(zip(ok_vals, bug_vals)):
            ax2.text(i - 0.18, v1 + 1.5, f"{v1:.1f}", ha="center", fontsize=8.5, fontweight="bold", color="#67E8F9")
            ax2.text(i + 0.18, v2 + 1.5, f"{v2:.1f}", ha="center", fontsize=8.5, fontweight="bold", color="#FCA5A5")
        ax2.set_xticks(cx)
        ax2.set_xticklabels(cats, fontsize=9.2)
        ax2.set_ylim(0, max(max(ok_vals + bug_vals) + 14, 105))
        ax2.set_ylabel("Percentage / Scaled Metric")
        ax2.set_title("(b) Violating γ-Progress Pre-Update Invariant Causes TV Fixation")
        ax2.legend(fontsize=8.5, loc="upper right")
        ax2.grid(True, axis="y")

    fig.suptitle(
        "Epistemic-Aleatoric Disentanglement & Empirical Proof of PGIS Pre-Update Invariant",
        fontsize=13.8,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    fig.savefig(out_dir / "epistemic_aleatoric_separation.png", dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_ablations_and_redteam(agg: dict[str, Any], out_dir: pathlib.Path) -> None:
    """Diagram 6: 2x2 Ablation Study + Hyperparameter Failure Sweeps + GEHC Red-Team Breakpoints."""
    _apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5), dpi=200)

    # (a) GEHC Component Ablations across 4 adversarial regimes
    ax = axes[0, 0]
    abl = agg["gehc_ablations"]
    variants = [
        ("gehc_full", "GEHC Full", "#EC4899"),
        ("gehc_no_hindsight", "- Hindsight", "#60A5FA"),
        ("gehc_no_gamma_progress", "- γ-Progress", "#06B6D4"),
        ("gehc_no_dual_shadow", "- Dual Shadow", "#F59E0B"),
        ("gehc_no_geodesic", "- Fisher-Rao", "#A855F7"),
        ("gehc_no_empowerment", "- Empower Gate", "#10B981"),
    ]
    abl_regs = ("action_triggered_tv", "persistive_noise", "nonstationary_oscillator", "deceptive_hindsight_siphon")
    x = np.arange(len(abl_regs))
    w = 0.13
    for k, (vk, vl, vc) in enumerate(variants):
        vals = [abl[r][vk]["tail_episodic_coverage"]["mean"] * 100.0 for r in abl_regs]
        ax.bar(x + (k - 2.5) * w, vals, width=w, label=vl, color=vc, alpha=0.92)
    ax.set_xticks(x)
    ax.set_xticklabels(["Action TV", "Persistive", "Oscillator", "Hindsight Siphon"], fontsize=9)
    ax.set_ylabel("Tail Episodic Coverage (%) ↑")
    ax.set_title("(a) Surgical GEHC Component Ablations (5 Seeds)")
    ax.legend(ncol=3, fontsize=7.8, loc="upper right")
    ax.grid(True, axis="y")

    # (b) Gamma-Progress Attentional Indifference Sweep
    ax = axes[0, 1]
    probes = agg["adversarial_probes"]
    gammas = [0.50, 0.80, 0.90, 0.96, 0.99, 0.998]
    g_cov = [probes[f"probe_gamma|g={g}"]["tail_episodic_coverage"]["mean"] * 100.0 for g in gammas]
    g_tv = [probes[f"probe_gamma|g={g}"]["tail_tv_trigger_rate"]["mean"] * 100.0 for g in gammas]
    gx = np.arange(len(gammas))
    ax.plot(gx, g_cov, "o-", color="#06B6D4", lw=2.4, ms=7, label="Episodic Coverage (%) ↑")
    ax.plot(gx, g_tv, "s--", color="#EF4444", lw=2.2, ms=7, label="TV Trigger Rate (%) ↓")
    ax.set_xticks(gx)
    ax.set_xticklabels([str(g) for g in gammas])
    ax.set_xlabel("EMA Shadow Decay γ")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("(b) γ-Progress Attentional Indifference Sweep (Action TV)")
    ax.legend(fontsize=8.8)
    ax.grid(True)

    # (c) Hindsight beta_KL Bottleneck Collapse Curve
    ax = axes[1, 0]
    betas = [0.0005, 0.005, 0.05, 0.25, 1.0]
    bx = np.arange(len(betas))
    cov_tv = [probes[f"probe_beta|action_triggered_tv|beta={b}"]["tail_episodic_coverage"]["mean"] * 100.0 for b in betas]
    tv_rate = [probes[f"probe_beta|action_triggered_tv|beta={b}"]["tail_tv_trigger_rate"]["mean"] * 100.0 for b in betas]
    cov_siph = [probes[f"probe_beta|deceptive_hindsight_siphon|beta={b}"]["tail_episodic_coverage"]["mean"] * 100.0 for b in betas]
    ax.plot(bx, cov_tv, "o-", color="#3B82F6", lw=2.3, ms=7, label="Coverage on Action TV (%) ↑")
    ax.plot(bx, cov_siph, "^-", color="#10B981", lw=2.3, ms=7, label="Coverage on Hindsight Siphon (%) ↑")
    ax.plot(bx, tv_rate, "s--", color="#EF4444", lw=2.2, ms=7, label="TV Fixation Rate (%) ↓")
    ax.set_xticks(bx)
    ax.set_xticklabels([str(b) for b in betas])
    ax.set_xlabel("Fixed Hindsight KL Penalty β_KL")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("(c) Hindsight β_KL Bottleneck Collapse vs. Noise Leakage")
    ax.legend(fontsize=8.3)
    ax.grid(True)

    # (d) Red-Team Attack on GEHC: Oscillator Period Sweep (up to 2048 steps, exceeding slow shadow!)
    ax = axes[1, 1]
    periods = [32, 128, 512, 1024, 2048]
    px = np.arange(len(periods))
    gp_osc_tv = [probes[f"redteam_osc|gamma_progress|period={p}"]["tail_tv_trigger_rate"]["mean"] * 100.0 for p in periods]
    gehc_osc_tv = [probes[f"redteam_osc|gehc|period={p}"]["tail_tv_trigger_rate"]["mean"] * 100.0 for p in periods]
    gp_osc_cov = [probes[f"redteam_osc|gamma_progress|period={p}"]["tail_episodic_coverage"]["mean"] * 100.0 for p in periods]
    gehc_osc_cov = [probes[f"redteam_osc|gehc|period={p}"]["tail_episodic_coverage"]["mean"] * 100.0 for p in periods]
    ax.plot(px, gehc_osc_cov, "o-", color="#EC4899", lw=2.5, ms=7, label="GEHC Coverage (%) ↑")
    ax.plot(px, gp_osc_cov, "o--", color="#06B6D4", lw=2.0, ms=6, label="γ-Progress Coverage (%) ↑")
    ax.plot(px, gehc_osc_tv, "s-", color="#F43F5E", lw=2.2, ms=6, label="GEHC Oscillator Trap Rate (%) ↓")
    ax.plot(px, gp_osc_tv, "s--", color="#F97316", lw=2.0, ms=6, label="γ-Progress Trap Rate (%) ↓")
    ax.set_xticks(px)
    ax.set_xticklabels([str(p) for p in periods])
    ax.set_xlabel("Non-Stationary Oscillator Switching Period (Env Steps)")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("(d) Red-Team Resonant Oscillator Attack on γ-Progress & GEHC")
    ax.legend(fontsize=8.2)
    ax.grid(True)

    fig.suptitle(
        "Ablations, Hyperparameter Failure Modes, and Red-Team Adversarial Breakpoints",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out_dir / "ablation_and_redteam_sweeps.png", dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_gpu_and_sympy(agg: dict[str, Any], out_dir: pathlib.Path) -> None:
    """Diagram 7: Dual-GPU Scaling (RTX 4080 SUPER vs RTX 5070 vs CPU) & Fisher-Rao vs KL Geometry."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.0), dpi=200)

    # Panel A: GPU throughput scaling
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
        sps = [r["steps_per_sec"] / 1000.0 for r in d_rows]
        label = f"{dev}: {d_rows[0]['device_name']}"
        ax.plot(bsz, sps, "o-", lw=2.5, ms=7.5, color=dev_colors.get(dev, "#F59E0B"), label=label)
        dy = dev_offsets.get(dev, 7)
        for bx, sy in zip(bsz, sps):
            ax.annotate(f"{sy:.1f}k", (bx, sy), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=8, fontweight="bold", color=dev_colors.get(dev, "#F59E0B"))

    ax.set_xscale("log", base=2)
    ax.set_xticks([32, 64, 128, 256, 512])
    ax.set_xticklabels(["32", "64", "128", "256", "512"])
    ax.set_xlabel("Parallel Vectorized Environments (Batch Size B)")
    ax.set_ylabel("Throughput (Thousand Env Steps / sec)")
    ax.set_title("(a) Dual-GPU Vectorized GEHC+PPO Scaling (calisota)")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(True)

    # Panel B: Fisher-Rao d_FR^2/2 vs KL Divergence as belief approaches simplex boundary
    ax2 = axes[1]
    p0 = 0.5
    q_grid = np.linspace(0.5, 0.999, 400)
    kl_vals = q_grid * np.log(q_grid / p0) + (1 - q_grid) * np.log((1 - q_grid) / (1 - p0))
    # Also reverse KL D_KL(p0 || q) which explodes to +inf at q -> 1!
    kl_rev = p0 * np.log(p0 / q_grid) + (1 - p0) * np.log((1 - p0) / (1 - q_grid))
    bc = np.sqrt(p0 * q_grid) + np.sqrt((1 - p0) * (1 - q_grid))
    d_fr = 2.0 * np.arccos(np.clip(bc, -1.0, 1.0))
    half_d_fr_sq = 0.5 * (d_fr**2)

    ax2.plot(q_grid, kl_rev, color="#EF4444", lw=2.3, label="D_KL(p || q)  [Unbounded Explosion → ∞]")
    ax2.plot(q_grid, kl_vals, color="#F59E0B", lw=2.0, ls="--", label="D_KL(q || p)  [Asymmetric, Violates Triangle Ineq.]")
    ax2.plot(q_grid, half_d_fr_sq, color="#A855F7", lw=2.6, label="½ d_FR(p, q)²  [Local Match to KL, Bounded ≤ π²/2]")
    ax2.plot(q_grid, d_fr, color="#06B6D4", lw=2.2, ls="-.", label="d_FR(p, q)  [True Riemannian Metric ∈ [0, π]]")
    ax2.set_ylim(0, 4.0)
    ax2.set_xlabel("Posterior Probability q (Prior p = 0.5 on Binary Simplex Δ¹)")
    ax2.set_ylabel("Belief Surprise Magnitude (nats / rad)")
    ax2.set_title("(b) PGIS srel_a49964b5: Local KL Match vs. Boundary Stability")
    ax2.legend(fontsize=8.2, loc="upper left")
    ax2.grid(True)

    fig.suptitle(
        "Hardware Throughput Scaling & Information-Geometric Stability of Fisher-Rao Surprise",
        fontsize=13.8,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    fig.savefig(out_dir / "gpu_scaling_and_sympy.png", dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)


def generate_all_diagrams(results_dir: pathlib.Path, out_dir: pathlib.Path) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    agg = json.loads((results_dir / "aggregated_summary.json").read_text())
    main_raw = json.loads((results_dir / "main_matrix.json").read_text())

    plot_architecture_gehc(out_dir)
    plot_pgis_taxonomy(out_dir)
    plot_coverage_curves(main_raw, out_dir)
    plot_adversarial_heatmaps(agg, out_dir)
    plot_epistemic_separation(agg, out_dir)
    plot_ablations_and_redteam(agg, out_dir)
    plot_gpu_and_sympy(agg, out_dir)

    return sorted(p.name for p in out_dir.glob("*.png"))


if __name__ == "__main__":
    files = generate_all_diagrams(pathlib.Path("results"), pathlib.Path("diagrams"))
    print("Generated diagrams:", files)
