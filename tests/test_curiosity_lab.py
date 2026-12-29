"""Comprehensive unit, symbolic, and GPU integration tests for Epistemic Curiosity Lab."""

from __future__ import annotations

import math

import pytest
import torch

from epistemic_curiosity.envs import ALL_REGIMES, CurioMazeGPU, EnvConfig
from epistemic_curiosity.mechanisms import (
    ALL_METHODS,
    MechanismConfig,
    build_curiosity_module,
    fisher_rao_geodesic_distance,
)
from epistemic_curiosity.ppo import PPOConfig, run_experiment
from epistemic_curiosity.symbolic_verify import run_all_symbolic_checks

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


def test_all_pgis_symbolic_verifications_pass() -> None:
    results = run_all_symbolic_checks()
    assert len(results) == 5
    for res in results:
        assert res.passed, f"Symbolic check failed: {res.name} ({res.pgis_ref}): {res.summary}"


def test_fisher_rao_metric_axioms() -> None:
    torch.manual_seed(0)
    p = torch.softmax(torch.randn(64, 16), dim=-1)
    q = torch.softmax(torch.randn(64, 16), dim=-1)
    r = torch.softmax(torch.randn(64, 16), dim=-1)

    d_pp = fisher_rao_geodesic_distance(p, p)
    d_pq = fisher_rao_geodesic_distance(p, q)
    d_qp = fisher_rao_geodesic_distance(q, p)
    d_pr = fisher_rao_geodesic_distance(p, r)
    d_rq = fisher_rao_geodesic_distance(r, q)

    # Exact identity (d_FR(p, p) == 0 via Hellinger-arcsin; red-team H2), symmetry, pi bound, triangle ineq
    assert torch.all(d_pp < 1e-6)
    assert torch.allclose(d_pq, d_qp, atol=1e-5)
    assert torch.all((d_pq >= 0.0) & (d_pq <= math.pi + 1e-5))
    assert torch.all(d_pq <= d_pr + d_rq + 1e-4)

    # Boundary finiteness on orthogonal one-hot distributions
    e0 = torch.tensor([[1.0, 0.0, 0.0]])
    e1 = torch.tensor([[0.0, 1.0, 0.0]])
    d_orth = fisher_rao_geodesic_distance(e0, e1).item()
    assert math.isclose(d_orth, math.pi, rel_tol=1e-2)


@pytest.mark.parametrize("regime", ALL_REGIMES)
def test_env_regimes_gpu_step_and_reset(regime: str) -> None:
    env = CurioMazeGPU(EnvConfig(regime=regime, num_envs=32, max_steps=50, seed=7), device=DEVICE)
    obs = env.reset()
    assert obs.shape == (32, env.OBS_DIM)
    assert torch.isfinite(obs).all()

    for _ in range(60):
        actions = torch.randint(0, env.NUM_ACTIONS, (32,), device=DEVICE)
        next_obs, ext_r, done, info = env.step(actions)
        assert next_obs.shape == (32, env.OBS_DIM)
        assert ext_r.shape == (32,)
        assert done.shape == (32,)
        assert torch.isfinite(next_obs).all()
        assert "ep_visit_counts" in info
        assert "tv_triggered" in info

    stats = env.coverage_stats()
    assert 0.0 < stats["mean_env_coverage"] <= 1.0
    assert 0.0 < stats["episodic_coverage"] <= 1.0


@pytest.mark.parametrize("method", ALL_METHODS)
def test_all_curiosity_mechanisms_forward_and_update(method: str) -> None:
    cfg = MechanismConfig(obs_dim=48, num_actions=5, hidden_dim=64)
    mod = build_curiosity_module(method, cfg).to(DEVICE)

    obs = torch.randn(64, 48, device=DEVICE)
    next_obs = torch.randn(64, 48, device=DEVICE)
    actions = torch.randint(0, 5, (64,), device=DEVICE)
    ep_counts = torch.ones(64, dtype=torch.int32, device=DEVICE)

    r_int, diag = mod.compute_intrinsic_reward(obs, actions, next_obs, ep_counts)
    assert r_int.shape == (64,)
    assert torch.isfinite(r_int).all()
    if method not in ("gamma_progress", "variational_empowerment", "gehc"):
        assert torch.all(r_int >= 0.0)
    assert "int_raw_mean" in diag

    upd = mod.update(obs, actions, next_obs)
    assert "curiosity_loss" in upd
    assert math.isfinite(upd["curiosity_loss"])


def test_gamma_progress_stationary_white_noise_vanishes() -> None:
    """Empirical check of PGIS srel_7b79a84091cd750e & Red-Team C1:
    Signed r_int vanishes on white noise, whereas sample-wise clamp(min=0) injects positive bias!
    """
    torch.manual_seed(123)
    gp_signed = build_curiosity_module(
        "gamma_progress", MechanismConfig(obs_dim=16, num_actions=5, hidden_dim=64, ema_gamma=0.95)
    ).to(DEVICE)
    gp_clamped = build_curiosity_module(
        "gamma_progress",
        MechanismConfig(
            obs_dim=16, num_actions=5, hidden_dim=64, ema_gamma=0.95, clamp_lp_nonnegative=True
        ),
    ).to(DEVICE)

    signed_rewards = []
    clamped_rewards = []
    for step in range(80):
        obs = torch.zeros(256, 16, device=DEVICE)
        act = torch.zeros(256, dtype=torch.long, device=DEVICE)
        next_obs = torch.randn(256, 16, device=DEVICE) * 2.0
        r_s, _ = gp_signed.compute_intrinsic_reward(obs, act, next_obs)
        r_c, _ = gp_clamped.compute_intrinsic_reward(obs, act, next_obs)
        if step >= 40:
            signed_rewards.append(float(r_s.mean().item()))
            clamped_rewards.append(float(r_c.mean().item()))
        gp_signed.update(obs, act, next_obs)
        gp_clamped.update(obs, act, next_obs)

    mean_signed = sum(signed_rewards) / len(signed_rewards)
    mean_clamped = sum(clamped_rewards) / len(clamped_rewards)
    assert abs(mean_signed) < 0.05, f"Signed r_int must vanish on white noise, got {mean_signed}"
    assert mean_clamped > 0.03, f"Clamped r_int should exhibit half-normal bias, got {mean_clamped}"


def test_empowerment_passive_noise_vanishes() -> None:
    """Empirical check of PGIS mech_variational_empowerment & Red-Team H4:
    Signed Barber-Agakov MI vanishes on a pure passive uncontrollable channel (I(A; S') = 0).
    """
    torch.manual_seed(77)
    emp = build_curiosity_module(
        "variational_empowerment", MechanismConfig(obs_dim=16, num_actions=5, hidden_dim=64)
    ).to(DEVICE)
    tail_vals = []
    for step in range(60):
        obs = torch.randn(256, 16, device=DEVICE)
        act = torch.randint(0, 5, (256,), device=DEVICE)
        next_obs = torch.randn(256, 16, device=DEVICE)  # independent of action!
        r, _ = emp.compute_intrinsic_reward(obs, act, next_obs)
        if step >= 30:
            tail_vals.append(float(r.mean().item()))
        emp.update(obs, act, next_obs)
    mean_mi = sum(tail_vals) / len(tail_vals)
    assert abs(mean_mi) < 0.05, f"Passive uncontrollable channel MI should be ~0, got {mean_mi}"


def test_gehc_ablation_switches() -> None:
    for flag in (
        "gehc_use_hindsight",
        "gehc_use_gamma_progress",
        "gehc_use_dual_shadow",
        "gehc_use_geodesic",
        "gehc_use_empowerment_gate",
    ):
        mod = build_curiosity_module("gehc", **{flag: False}).to(DEVICE)
        obs = torch.randn(32, 48, device=DEVICE)
        next_obs = torch.randn(32, 48, device=DEVICE)
        act = torch.randint(0, 5, (32,), device=DEVICE)
        r, _ = mod.compute_intrinsic_reward(obs, act, next_obs)
        u = mod.update(obs, act, next_obs)
        assert torch.isfinite(r).all()
        assert math.isfinite(u["curiosity_loss"])


def test_ppo_gpu_smoke_run() -> None:
    res = run_experiment(
        PPOConfig(
            method="gehc",
            regime="action_triggered_tv",
            seed=1,
            num_envs=32,
            rollout_steps=16,
            num_updates=4,
            minibatch_size=128,
        ),
        device=DEVICE,
    )
    assert res["summary"]["steps_per_sec"] > 0.0
    assert len(res["history"]) == 4
    assert 0.0 < res["summary"]["final_mean_coverage"] <= 1.0
