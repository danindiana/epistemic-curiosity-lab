"""Comprehensive unit, symbolic, invariant-regression, and GPU integration tests.

Includes all 11 missing tests identified in recommendations.md §5.3 (R5.4–R5.11):
  - Exact interior Fisher-Rao match to 2*arccos(BC) across 1,000 random pairs (R2.1, R5.4)
  - _binary_auroc exact match against ties, bounds, and corrupted-label rejection (R5.5)
  - CurioMazeGPU semantics: key, termination, truncation, pre-reset next_obs, ERIR, oscillator (R5.6)
  - Pre-update vs post-update call order verification via spy module (R5.7)
  - Hand-computed GAE truncation bootstrapping check (R5.8)
  - Same-device determinism test (R5.9)
  - Non-degenerate white-noise test for gamma_progress AND GEHC with encoder training (R5.3, R5.11)
  - Observation-only NovelD SimHash & OracleCount baseline checks (R4.1)
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from epistemic_curiosity.envs import ALL_REGIMES, CurioMazeGPU, EnvConfig
from epistemic_curiosity.mechanisms import (
    ALL_METHODS,
    BaseCuriosityModule,
    MechanismConfig,
    NovelDLearnedHashModule,
    NovelDSimHashModule,
    build_curiosity_module,
    fisher_rao_geodesic_distance,
)
from epistemic_curiosity.ppo import (
    DualHeadActorCritic,
    PPOConfig,
    _binary_auroc,
    _compute_gae,
    run_experiment,
)
from epistemic_curiosity.symbolic_verify import run_all_symbolic_checks

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


def test_all_symbolic_identity_checks_pass() -> None:
    results = run_all_symbolic_checks()
    assert len(results) == 4
    for res in results:
        assert res.passed, f"Symbolic check failed: {res.name} ({res.pgis_ref}): {res.summary}"


def test_fisher_rao_exact_interior_match_and_axioms() -> None:
    """R2.1 & R5.4: verify exact match to 2*arccos(BC) across 1,000 random interior pairs."""
    torch.manual_seed(0)
    p = torch.softmax(torch.randn(1000, 16), dim=-1)
    q = torch.softmax(0.3 * torch.randn(1000, 16), dim=-1)
    r = torch.softmax(torch.randn(1000, 16), dim=-1)

    d_impl = fisher_rao_geodesic_distance(p, q)
    bc = torch.sum(torch.sqrt(p * q), dim=-1).clamp(-1.0, 1.0)
    d_exact = 2.0 * torch.acos(bc)

    assert torch.allclose(d_impl, d_exact, atol=1e-4, rtol=1e-4), (
        f"Max abs diff: {(d_impl - d_exact).abs().max().item()}"
    )

    d_pp = fisher_rao_geodesic_distance(p[:64], p[:64])
    d_qp = fisher_rao_geodesic_distance(q[:64], p[:64])
    d_pr = fisher_rao_geodesic_distance(p[:64], r[:64])
    d_rq = fisher_rao_geodesic_distance(r[:64], q[:64])
    assert torch.all(d_pp < 1e-6)
    assert torch.allclose(d_impl[:64], d_qp, atol=1e-5)
    assert torch.all((d_impl >= 0.0) & (d_impl <= math.pi + 1e-5))
    assert torch.all(d_impl[:64] <= d_pr + d_rq + 1e-4)

    e0 = torch.tensor([[1.0, 0.0, 0.0]])
    e1 = torch.tensor([[0.0, 1.0, 0.0]])
    assert math.isclose(fisher_rao_geodesic_distance(e0, e1).item(), math.pi, rel_tol=1e-3)


def test_binary_auroc_ties_bounds_and_label_guard() -> None:
    """R5.5: verify AUROC tie handling, exact range [0,1], and non-binary label rejection."""
    # Perfect separation
    assert _binary_auroc(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1])) == 1.0
    # Complete inversion
    assert _binary_auroc(np.array([0.9, 0.8, 0.2, 0.1]), np.array([0, 0, 1, 1])) == 0.0
    # All tied -> exactly 0.5
    assert _binary_auroc(np.array([1.0, 1.0, 1.0, 1.0]), np.array([0, 1, 0, 1])) == 0.5
    # Partial tie: scores [0, 1, 1, 2], labels [0, 0, 1, 1] -> pos ranks (2.5, 4) -> (6.5 - 3)/4 = 0.875
    assert math.isclose(_binary_auroc(np.array([0.0, 1.0, 1.0, 2.0]), np.array([0, 0, 1, 1])), 0.875)
    # Corrupted non-binary label must raise AssertionError loudly!
    with pytest.raises(AssertionError):
        _binary_auroc(np.array([0.1, 0.2, 0.3]), np.array([0, 1, 2]))


def test_env_semantics_key_termination_truncation_and_erir() -> None:
    """R5.6: verify key pickup, termination-only-with-key, truncation, pre-reset next_obs, ERIR."""
    env = CurioMazeGPU(EnvConfig(regime="nonstationary_oscillator", num_envs=4, max_steps=3, oscillator_period=2, seed=5), device=DEVICE)
    # Place env 0 at Goal WITHOUT key -> should NOT terminate or grant reward
    env.row[0] = env.GOAL_POS[0]
    env.col[0] = env.GOAL_POS[1]
    env.has_key[0] = False
    # Place env 1 one step left of Goal WITH key -> moving RIGHT should terminate with +1.0
    env.row[1] = env.GOAL_POS[0]
    env.col[1] = env.GOAL_POS[1] - 1
    env.has_key[1] = True

    actions = torch.tensor([4, 3, 4, 4], dtype=torch.long, device=DEVICE)
    next_obs, ext_r, done, info = env.step(actions)
    assert ext_r[0].item() == 0.0 and not bool(info["terminated"][0].item())
    assert ext_r[1].item() == 1.0 and bool(info["terminated"][1].item()) and bool(done[1].item())
    assert not bool(info["truncated"][1].item())
    # Pre-reset next_obs for env 1 must reflect Goal (11,11), NOT reset Start (1,1)!
    assert next_obs[1, 0].item() > 0.8 and next_obs[1, 1].item() > 0.8
    # After auto-reset, env 1 current state must be back at Start (1,1)
    assert int(env.row[1].item()) == env.START_POS[0] and int(env.col[1].item()) == env.START_POS[1]

    # Step 2 more times -> env 0 reaches max_steps=3 -> truncated=True, terminated=False
    env.step(torch.tensor([4, 4, 4, 4], dtype=torch.long, device=DEVICE))
    _, _, done3, info3 = env.step(torch.tensor([4, 4, 4, 4], dtype=torch.long, device=DEVICE))
    assert bool(info3["truncated"][0].item()) and not bool(info3["terminated"][0].item()) and bool(done3[0].item())

    # ERIR must track (cell_id, has_key) separately: picking up key resets cell visit count to 1
    env2 = CurioMazeGPU(EnvConfig(regime="clean_sparse", num_envs=1, max_steps=50, seed=1), device=DEVICE)
    env2.row[0], env2.col[0] = env2.KEY_POS[0], env2.KEY_POS[1] - 1
    _, _, _, info_k = env2.step(torch.tensor([3], dtype=torch.long, device=DEVICE))  # step onto KEY_POS
    assert bool(env2.has_key[0].item())
    assert int(info_k["ep_visit_counts"][0].item()) == 1


def test_gae_truncation_bootstrap_hand_computed() -> None:
    """R5.8: verify GAE calculation matches hand-computed discounted advantage with bootstrap."""
    rewards = torch.tensor([[1.0], [2.0]])  # T=2, B=1
    values = torch.tensor([[0.5], [1.0]])
    next_val = torch.tensor([3.0])
    dones = torch.tensor([[False], [True]])
    gamma, lam = 0.9, 0.5
    # With truncation bootstrap already folded into rewards[1] += gamma * V_trunc (= 2.0 + 0.9*3.0 = 4.7):
    rew_boot = rewards.clone()
    rew_boot[1, 0] += gamma * 3.0
    adv, ret = _compute_gae(rew_boot, values, next_val, dones, gamma, lam)
    # t=1: done=True -> delta_1 = 4.7 - 1.0 = 3.7, adv_1 = 3.7
    # t=0: done=False -> delta_0 = 1.0 + 0.9*1.0 - 0.5 = 1.4, adv_0 = 1.4 + 0.9*0.5*3.7 = 3.065
    assert math.isclose(adv[1, 0].item(), 3.7, rel_tol=1e-5)
    assert math.isclose(adv[0, 0].item(), 3.065, rel_tol=1e-5)
    assert math.isclose(ret[0, 0].item(), 3.565, rel_tol=1e-5)


@pytest.mark.parametrize("regime", ALL_REGIMES)
def test_env_regimes_gpu_step_and_reset(regime: str) -> None:
    env = CurioMazeGPU(
        EnvConfig(regime=regime, num_envs=32, max_steps=50, randomize_layout=True, seed=7),
        device=DEVICE,
    )
    obs = env._get_obs()
    assert obs.shape == (32, env.OBS_DIM)
    assert torch.isfinite(obs).all()

    for _ in range(60):
        actions = torch.randint(0, env.NUM_ACTIONS, (32,), device=DEVICE)
        next_obs, _ext_r, _done, info = env.step(actions)
        assert next_obs.shape == (32, env.OBS_DIM)
        assert torch.isfinite(next_obs).all()
        assert "terminated" in info and "truncated" in info

    probe = env.sample_offpolicy_diagnostic_batch(n_per_class=32, seed=99)
    if regime in ("action_triggered_tv", "persistive_noise", "deceptive_hindsight_siphon"):
        assert probe is not None
        assert probe[3].shape == (64,)
    else:
        assert probe is None


@pytest.mark.parametrize(
    "method", (*ALL_METHODS, "constant_bonus", "noveld_learned_hash", "shuffled_gehc_geo")
)
def test_all_curiosity_mechanisms_forward_and_update(method: str) -> None:
    cfg = MechanismConfig(obs_dim=48, num_actions=5, hidden_dim=64)
    mod = build_curiosity_module(method, cfg).to(DEVICE)

    obs = torch.randn(64, 48, device=DEVICE)
    next_obs = torch.randn(64, 48, device=DEVICE)
    actions = torch.randint(0, 5, (64,), device=DEVICE)
    ep_counts = torch.ones(64, dtype=torch.int32, device=DEVICE)

    if isinstance(mod, (NovelDSimHashModule, NovelDLearnedHashModule)):
        counts = mod.compute_simhash_ep_counts(
            next_obs.reshape(4, 16, 48), torch.zeros((4, 16), dtype=torch.bool, device=DEVICE)
        )
        assert counts.shape == (4, 16)

    r_int, diag = mod.compute_intrinsic_reward(obs, actions, next_obs, ep_counts)
    assert r_int.shape == (64,)
    assert torch.isfinite(r_int).all()
    if method not in ("gamma_progress", "variational_empowerment", "gehc"):
        assert torch.all(r_int >= 0.0)
    assert "int_raw_mean" in diag

    upd = mod.update(obs, actions, next_obs)
    assert "curiosity_loss" in upd and math.isfinite(upd["curiosity_loss"])


def test_nondegenerate_white_noise_vanishing_gamma_and_gehc() -> None:
    """R5.3, R5.11, R2-5.1, R2-14.5: non-degenerate random obs + stationary Gaussian white noise.
    Verifies:
      1. Signed gamma_progress and prior-denoised (z=0) GEHC (both progress-only and full)
         have non-positive / near-zero mean on stationary white noise.
      2. Sample-wise clamping injects strictly positive half-normal bias.
      3. Geodesic-only mode (progress_mode='none') exhibits a small bounded non-negative SGD
         weight-jitter floor (< 0.05) which is explicitly controlled for via constant_bonus.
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
    gehc_prog = build_curiosity_module(
        "gehc",
        MechanismConfig(
            obs_dim=16, num_actions=5, hidden_dim=64, gehc_use_geodesic=False, gehc_use_empowerment_gate=False
        ),
    ).to(DEVICE)
    gehc_full = build_curiosity_module(
        "gehc", MechanismConfig(obs_dim=16, num_actions=5, hidden_dim=64)
    ).to(DEVICE)
    gehc_geo_only = build_curiosity_module(
        "gehc",
        MechanismConfig(obs_dim=16, num_actions=5, hidden_dim=64, gehc_progress_mode="none"),
    ).to(DEVICE)

    warm = torch.randn(1024, 16, device=DEVICE)
    for m in (gp_signed, gp_clamped, gehc_prog, gehc_full, gehc_geo_only):
        m.warmup_obs_rms(warm)

    signed_r, clamped_r, gehc_prog_r, gehc_full_r, gehc_geo_r = [], [], [], [], []
    signed_stds = []
    for step in range(90):
        obs = torch.randn(256, 16, device=DEVICE)
        act = torch.randint(0, 5, (256,), device=DEVICE)
        next_obs = torch.randn(256, 16, device=DEVICE) * 2.0
        r_s, _ = gp_signed.compute_intrinsic_reward(obs, act, next_obs)
        r_c, _ = gp_clamped.compute_intrinsic_reward(obs, act, next_obs)
        r_gp, _ = gehc_prog.compute_intrinsic_reward(obs, act, next_obs)
        r_gf, _ = gehc_full.compute_intrinsic_reward(obs, act, next_obs)
        r_gg, _ = gehc_geo_only.compute_intrinsic_reward(obs, act, next_obs)
        if step >= 45:
            signed_r.append(float(r_s.mean().item()))
            signed_stds.append(float(r_s.std().item()))
            clamped_r.append(float(r_c.mean().item()))
            gehc_prog_r.append(float(r_gp.mean().item()))
            gehc_full_r.append(float(r_gf.mean().item()))
            gehc_geo_r.append(float(r_gg.mean().item()))
        gp_signed.update(obs, act, next_obs)
        gp_clamped.update(obs, act, next_obs)
        gehc_prog.update(obs, act, next_obs)
        gehc_full.update(obs, act, next_obs)
        gehc_geo_only.update(obs, act, next_obs)

    mean_s = float(np.mean(signed_r))
    mean_std = float(np.mean(signed_stds))
    mean_c = float(np.mean(clamped_r))
    mean_gp = float(np.mean(gehc_prog_r))
    mean_gf = float(np.mean(gehc_full_r))
    mean_gg = float(np.mean(gehc_geo_r))

    assert mean_s < 0.15 * max(mean_std, 1e-3), f"Signed LP positive bias too large: {mean_s}"
    assert mean_c > mean_s + 0.01, f"Expected clamped ({mean_c}) > signed ({mean_s})"
    assert mean_gp < 0.05, f"GEHC prior-denoised progress positive drift: {mean_gp}"
    assert mean_gf < 0.05, f"Full GEHC positive drift on white noise: {mean_gf}"
    assert 0.0 <= mean_gg < 0.05, f"Geodesic-only floor out of expected [0, 0.05): {mean_gg}"


def test_empowerment_passive_noise_vanishes() -> None:
    torch.manual_seed(77)
    emp = build_curiosity_module(
        "variational_empowerment", MechanismConfig(obs_dim=16, num_actions=5, hidden_dim=64)
    ).to(DEVICE)
    tail_vals = []
    for step in range(60):
        obs = torch.randn(256, 16, device=DEVICE)
        act = torch.randint(0, 5, (256,), device=DEVICE)
        next_obs = torch.randn(256, 16, device=DEVICE)
        r, _ = emp.compute_intrinsic_reward(obs, act, next_obs)
        if step >= 30:
            tail_vals.append(float(r.mean().item()))
        emp.update(obs, act, next_obs)
    assert abs(sum(tail_vals) / len(tail_vals)) < 0.05


def test_pre_update_call_order_spy(monkeypatch: pytest.MonkeyPatch) -> None:
    """R5.7: verify compute_intrinsic_reward runs strictly BEFORE update when violate=False."""
    events: list[str] = []

    class SpyModule(BaseCuriosityModule):
        name = "spy"

        def compute_intrinsic_reward(self, obs, actions, next_obs, ep_visit_counts=None):
            events.append("score")
            return torch.zeros(obs.shape[0], device=obs.device), {"int_raw_mean": 0.0}

        def update(self, obs, actions, next_obs):
            events.append("update")
            return {"curiosity_loss": 0.0}

    monkeypatch.setattr(
        "epistemic_curiosity.ppo.build_curiosity_module",
        lambda method, cfg=None, **kw: SpyModule(MechanismConfig(**kw)),
    )
    run_experiment(
        PPOConfig(
            method="gamma_progress",
            regime="clean_sparse",
            seed=0,
            num_envs=16,
            rollout_steps=8,
            num_updates=1,
            minibatch_size=64,
            obs_rms_warmup_steps=0,
            eval_episodes=0,
            mech_overrides={"violate_pre_update_order": False},
        ),
        device=DEVICE,
    )
    assert events[0] == "score" and events[1:] == ["update", "update"]

    events.clear()
    run_experiment(
        PPOConfig(
            method="gamma_progress",
            regime="clean_sparse",
            seed=0,
            num_envs=16,
            rollout_steps=8,
            num_updates=1,
            minibatch_size=64,
            obs_rms_warmup_steps=0,
            eval_episodes=0,
            mech_overrides={"violate_pre_update_order": True},
        ),
        device=DEVICE,
    )
    assert events[:-1] == ["update", "update"] and events[-1] == "score"


def test_same_device_determinism() -> None:
    """R1.3 & R5.9: identical (config, seed, device) must reproduce identical summaries."""
    cfg = PPOConfig(
        method="gehc",
        regime="action_triggered_tv",
        seed=42,
        num_envs=32,
        rollout_steps=16,
        num_updates=3,
        minibatch_size=128,
        obs_rms_warmup_steps=2,
        eval_episodes=16,
    )
    r1 = run_experiment(cfg, device=DEVICE)["summary"]
    r2 = run_experiment(cfg, device=DEVICE)["summary"]
    for key in (
        "eval_greedy_success_rate",
        "eval_fixed_horizon_coverage",
        "total_full_goals",
        "tail_p_interact_given_tv",
        "epistemic_auroc_mean",
    ):
        assert r1[key] == r2[key], f"Non-deterministic {key}: {r1[key]} vs {r2[key]}"


def test_gehc_all_ablation_modes() -> None:
    for mode in ("dual_gamma", "single_gamma", "raw_error", "none"):
        mod = build_curiosity_module("gehc", gehc_progress_mode=mode).to(DEVICE)
        obs = torch.randn(32, 48, device=DEVICE)
        next_obs = torch.randn(32, 48, device=DEVICE)
        act = torch.randint(0, 5, (32,), device=DEVICE)
        r, _ = mod.compute_intrinsic_reward(obs, act, next_obs)
        u = mod.update(obs, act, next_obs)
        assert torch.isfinite(r).all() and math.isfinite(u["curiosity_loss"])


def test_procedural_layout_seed_parity_and_tv_distance() -> None:
    """R2-1.1, R2-14.4, R3-6.1: train/eval/probe share identical walls & tv_pos via layout_seed,
    and every procedural TV 3x3 zone excludes start (1,1), row 1, and all 4 doorways.
    """
    doorways = ((3, 6), (6, 3), (6, 9), (9, 6))
    for s in range(15):
        e_train = CurioMazeGPU(
            EnvConfig(regime="action_triggered_tv", num_envs=8, randomize_layout=True, layout_seed=s, seed=s + 1000),
            device=DEVICE,
        )
        e_eval = CurioMazeGPU(
            EnvConfig(regime="action_triggered_tv", num_envs=8, randomize_layout=True, layout_seed=s, seed=s + 50001),
            device=DEVICE,
        )
        assert torch.equal(e_train.walls, e_eval.walls)
        assert e_train.tv_pos == e_eval.tv_pos
        tr, tc = e_train.tv_pos
        assert max(abs(tr - 1), abs(tc - 1)) >= 2, f"TV zone touches start (1,1): {e_train.tv_pos}"
        assert tr >= 3, f"TV zone touches row 1 corridor: {e_train.tv_pos}"
        for dr, dc in doorways:
            assert max(abs(tr - dr), abs(tc - dc)) >= 2, (
                f"TV zone {e_train.tv_pos} overlaps doorway {(dr, dc)}!"
            )

        # Probe must succeed (internal assert enforces 100% negative TV trigger & 0% wall starts)
        probe = e_train.sample_offpolicy_diagnostic_batch(n_per_class=64, seed=s + 9000)
        assert probe is not None
        assert probe[3].shape == (128,)


def test_terminate_on_goal_false_never_resets() -> None:
    """R2-3.1 & R3-2.1: terminate_on_goal=False and goal_enabled=False never reset on goal."""
    env = CurioMazeGPU(
        EnvConfig(regime="clean_sparse", num_envs=4, max_steps=200, terminate_on_goal=False, seed=0),
        device=DEVICE,
    )
    env.row[:] = 11
    env.col[:] = 10
    env.has_key[:] = True
    _, rew, done, info = env.step(torch.full((4,), 3, dtype=torch.long, device=DEVICE))
    assert torch.all(rew == 1.0)
    assert bool(info["reached_full_goal"].all().item())
    assert not bool(done.any().item()), "terminate_on_goal=False must NOT reset on goal!"
    assert bool((env.row == 11).all().item() and (env.col == 11).all().item())
    for _ in range(198):
        _, _, d2, _ = env.step(torch.full((4,), 4, dtype=torch.long, device=DEVICE))
        assert not bool(d2.any().item())
    env.assert_no_wall_violations()

    # Goal-free mode (R3-2.1): zero extrinsic reward AND zero termination
    env_gf = CurioMazeGPU(
        EnvConfig(regime="clean_sparse", num_envs=4, max_steps=200, terminate_on_goal=False, goal_enabled=False, seed=0),
        device=DEVICE,
    )
    env_gf.row[:] = 11
    env_gf.col[:] = 10
    env_gf.has_key[:] = True
    _, rew_gf, done_gf, info_gf = env_gf.step(torch.full((4,), 3, dtype=torch.long, device=DEVICE))
    assert torch.all(rew_gf == 0.0)
    assert not bool(info_gf["reached_full_goal"].any().item())
    assert not bool(done_gf.any().item())


def test_cpu_thread_pinning_and_separate_int_critic() -> None:
    """R3-1.1, R3-1.2, R3-5.2, R3-5.3: run_experiment pins cpu_threads identically regardless
    of caller thread count, logs value losses, and supports separate_int_critic=True.
    """
    cfg = PPOConfig(
        method="icm",
        regime="action_triggered_tv",
        seed=7,
        num_envs=32,
        rollout_steps=16,
        num_updates=2,
        minibatch_size=128,
        obs_rms_warmup_steps=1,
        eval_episodes=8,
        cpu_threads=2,
    )
    torch.set_num_threads(1)
    s1 = run_experiment(cfg, device=DEVICE)["summary"]
    assert torch.get_num_threads() == 1, "run_experiment must restore caller thread count (R4-7.1)"
    torch.set_num_threads(4)
    s2 = run_experiment(cfg, device=DEVICE)["summary"]
    assert torch.get_num_threads() == 4, "run_experiment must restore caller thread count (R4-7.1)"
    assert s1["cpu_threads"] == 2 and s2["cpu_threads"] == 2
    assert s1["total_full_goals"] == s2["total_full_goals"]
    assert s1["epistemic_auroc_mean"] == s2["epistemic_auroc_mean"]
    assert "tail_v_loss_int" in s1 and "tail_v_loss_ext" in s1 and "eval_pre_goal_coverage" in s1
    assert "tail_int_scaler_std" in s1 and "tail_int_scaled_abs_mean" in s1


def test_separate_critic_init_invariance_and_init_seed_split() -> None:
    """R5-1.2, R5-2.2, R6-1.1, R6-1.2: toggling separate_int_critic MUST leave trunk/actor/
    critic_ext/critic_int initial weights AND BOTH CPU and CUDA RNG streams bit-identical!
    """
    torch.manual_seed(1234)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(1234)
    m_sh = DualHeadActorCritic(48, 5, hidden_dim=64, separate_int_critic=False)
    cpu_after_sh = torch.rand(4)
    cuda_after_sh = torch.rand(4, device=DEVICE)

    torch.manual_seed(1234)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(1234)
    m_sp = DualHeadActorCritic(48, 5, hidden_dim=64, separate_int_critic=True, trunk_int_seed=99991)
    cpu_after_sp = torch.rand(4)
    cuda_after_sp = torch.rand(4, device=DEVICE)

    assert torch.equal(cpu_after_sh, cpu_after_sp), "separate_int_critic shifted CPU RNG!"
    assert torch.equal(cuda_after_sh, cuda_after_sp), "separate_int_critic shifted CUDA RNG (R6-1.2)!"
    for (n1, p1), (n2, p2) in zip(m_sh.trunk.named_parameters(), m_sp.trunk.named_parameters()):
        assert n1 == n2 and torch.equal(p1, p2)
    assert torch.equal(m_sh.actor.weight, m_sp.actor.weight)
    assert torch.equal(m_sh.critic_ext.weight, m_sp.critic_ext.weight)
    assert torch.equal(m_sh.critic_int.weight, m_sp.critic_int.weight)

    # Verify goal_enabled=False training produces 0 training full goals, stamps init_seed & TV raw split
    s_rf = run_experiment(
        PPOConfig(
            method="oracle_count",
            regime="persistive_noise",
            seed=5,
            init_seed=1005,
            num_envs=32,
            rollout_steps=16,
            num_updates=2,
            minibatch_size=128,
            ext_coef=0.0,
            goal_enabled=False,
            obs_rms_warmup_steps=1,
            eval_episodes=8,
        ),
        device=DEVICE,
    )["summary"]
    assert s_rf["total_full_goals"] == 0 and s_rf["init_seed"] == 1005
    assert "tail_tv_trig_raw_int_mean" in s_rf and "tail_nontv_raw_int_mean" in s_rf

    # Verify separate_int_critic=True & shuffled_gehc_geo run cleanly with explicit device
    m_dev = DualHeadActorCritic(48, 5, hidden_dim=64, separate_int_critic=True, device=DEVICE)
    assert m_dev.trunk_int is not None
    s_sep = run_experiment(
        PPOConfig(
            method="shuffled_gehc_geo",
            regime="persistive_noise",
            seed=0,
            num_envs=32,
            rollout_steps=16,
            num_updates=2,
            minibatch_size=128,
            obs_rms_warmup_steps=1,
            eval_episodes=8,
            separate_int_critic=True,
        ),
        device=DEVICE,
    )["summary"]
    assert math.isfinite(s_sep["tail_v_loss_int"]) and math.isfinite(s_sep["eval_fixed_horizon_coverage"])


def test_run_experiment_init_seed_cuda_fork_and_unbiased_tv_telemetry() -> None:
    """R8-5.1 & R8-1.1:
    1. Equal env seed + different init_seed MUST yield different initial actor weights while
       leaving the rollout CUDA RNG stream entering Rollout 1 bit-identical.
    2. Updates with 0 TV triggers MUST log tv_trig_raw_int_mean=None (never 0.0!) and tv_trig_count=0.
    """
    captured: list[tuple[torch.Tensor, torch.Tensor]] = []
    orig_get_action = DualHeadActorCritic.get_action_and_values

    def _spy(self: DualHeadActorCritic, obs: torch.Tensor, action: torch.Tensor | None = None):
        if len(captured) < 2 and action is None and not getattr(self, "_r8_captured", False):
            # Capture only on the very first rollout step of each run
            self._r8_captured = True  # type: ignore[attr-defined]
            rng_state = (
                torch.cuda.get_rng_state(obs.device)
                if obs.device.type == "cuda"
                else torch.get_rng_state()
            )
            captured.append((self.actor.weight.detach().cpu().clone(), rng_state.cpu().clone()))
        return orig_get_action(self, obs, action)

    DualHeadActorCritic.get_action_and_values = _spy  # type: ignore[method-assign]
    try:
        res_a = run_experiment(
            PPOConfig(
                method="gehc",
                regime="clean_sparse",
                seed=200,
                init_seed=3200,
                num_envs=32,
                rollout_steps=16,
                num_updates=1,
                minibatch_size=128,
                obs_rms_warmup_steps=1,
                eval_episodes=0,
            ),
            device=DEVICE,
        )
        res_b = run_experiment(
            PPOConfig(
                method="gehc",
                regime="clean_sparse",
                seed=200,
                init_seed=4200,
                num_envs=32,
                rollout_steps=16,
                num_updates=1,
                minibatch_size=128,
                obs_rms_warmup_steps=1,
                eval_episodes=0,
            ),
            device=DEVICE,
        )
    finally:
        DualHeadActorCritic.get_action_and_values = orig_get_action  # type: ignore[method-assign]

    assert len(captured) == 2
    assert not torch.equal(captured[0][0], captured[1][0]), "Different init_seed must change actor weights!"
    assert torch.equal(captured[0][1], captured[1][1]), "init_seed leaked into rollout RNG stream (R8-5.1)!"

    # On step 1 from spawn (1, 1), agent cannot both enter the TV zone and press INTERACT ->
    # 0 TV triggers; tv_trig_raw_int_mean MUST be None (never 0.0!) and tv_trig_count == 0.0 (R8-1.1).
    res_zero = run_experiment(
        PPOConfig(
            method="gehc",
            regime="action_triggered_tv",
            seed=200,
            init_seed=3200,
            num_envs=8,
            rollout_steps=1,
            num_updates=1,
            minibatch_size=8,
            obs_rms_warmup_steps=1,
            eval_episodes=0,
        ),
        device=DEVICE,
    )
    h0 = res_zero["history"][0]
    assert h0["tv_trig_count"] == 0.0
    assert h0["tv_trig_raw_int_mean"] is None
    assert res_zero["summary"]["tail_tv_trig_raw_int_mean"] is None
    assert res_a["history"][0]["tv_trig_count"] > 0.0
    assert res_a["history"][0]["tv_trig_raw_int_mean"] is not None
    assert res_b["summary"]["tail_nontv_raw_int_mean"] is not None


def test_golden_archive_reproducibility() -> None:
    """R8-4.2: Verify bit-exact golden-trial reproducibility of the archived v2 baseline at HEAD."""
    if not torch.cuda.is_available():
        pytest.skip("Golden archive check targets cuda:0 RTX 4080 SUPER")
    res = run_experiment(
        PPOConfig(
            method="no_curiosity",
            regime="action_triggered_tv",
            seed=0,
            num_updates=55,
            eval_episodes=64,
        ),
        device=DEVICE,
    )["summary"]
    assert res["total_full_goals"] == 0
    assert math.isclose(res["tail_p_interact_given_tv"], 0.08050700861903293, abs_tol=1e-6)


def test_nine_room_layout_geometry_and_contracts() -> None:
    """v2.6: nine-room replication env is connected, solvable, has an optional TV zone,
    keeps the 48-dim observation contract, and leaves the four-room default untouched."""
    from collections import deque

    env = CurioMazeGPU(EnvConfig(regime="action_triggered_tv", num_envs=8, layout="nine_room", seed=3), device=DEVICE)
    assert env.GRID_SIZE == 16 and CurioMazeGPU.GRID_SIZE == 13, "instance must shadow, not mutate, class geometry"
    walls = env.walls.cpu()

    def bfs(src: tuple[int, int]) -> dict[tuple[int, int], int]:
        dist = {src: 0}
        q = deque([src])
        while q:
            r, c = q.popleft()
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                v = (r + dr, c + dc)
                if 0 <= v[0] < 16 and 0 <= v[1] < 16 and not bool(walls[v]) and v not in dist:
                    dist[v] = dist[(r, c)] + 1
                    q.append(v)
        return dist

    d_start = bfs(env.START_POS)
    d_key = bfs(env.KEY_POS)
    assert len(d_start) == env.navigable_count == 152, "all free cells must be reachable"
    assert d_start[env.KEY_POS] + d_key[env.GOAL_POS] == 33
    # TV zone must be optional: some shortest start->key path avoids it entirely
    zone = {(r, c) for r in range(env.tv_pos[0] - 1, env.tv_pos[0] + 2) for c in range(env.tv_pos[1] - 1, env.tv_pos[1] + 2)}
    assert env.START_POS not in zone
    on_path = {z for z in zone if z in d_start and d_start[z] + d_key[z] == d_start[env.KEY_POS]}
    assert on_path != {z for z in zone if z in d_start}
    obs = env.reset()
    assert obs.shape == (8, CurioMazeGPU.OBS_DIM)
    rooms = env._room_id(torch.arange(16, device=DEVICE).repeat(16), torch.arange(16, device=DEVICE).repeat_interleave(16))
    assert int(rooms.min()) >= 0 and int(rooms.max()) <= 3
    probe = env.sample_offpolicy_diagnostic_batch(n_per_class=32, seed=11)
    assert probe is not None and probe[0].shape == (64, CurioMazeGPU.OBS_DIM)
    with pytest.raises(ValueError):
        CurioMazeGPU(EnvConfig(layout="nine_room", randomize_layout=True), device=DEVICE)
    s = run_experiment(
        PPOConfig(method="icm", regime="persistive_noise", layout="nine_room", seed=1, num_updates=2,
                  num_envs=16, rollout_steps=16, eval_episodes=4),
        device=DEVICE,
    )["summary"]
    assert 0.0 <= s["eval_fixed_horizon_coverage"] <= 1.0


def test_v2_6_preregistration_contracts() -> None:
    """v2.6: shared HPO grid is deterministic, starts at the default, respects bounds; the
    selection rule is fixed; seed blocks are disjoint from every earlier confirmatory block."""
    from epistemic_curiosity import campaign as C
    from epistemic_curiosity.runner import (
        build_v2_6_hpo_tasks,
        build_v2_6_nine_room_tasks,
        build_v2_6_tuned_tasks,
    )

    g1, g2 = C.hpo_candidate_configs(), C.hpo_candidate_configs()
    assert g1 == g2 and len(g1) == C.HPO_NUM_CONFIGS and g1[0] == C.HPO_DEFAULT
    for cfg in g1[1:]:
        for k, (lo, hi) in C.HPO_BOUNDS.items():
            assert lo <= cfg[k] <= hi
    rows = [
        {"config_id": 0, "mean_greedy": 0.5, "mean_stoch": 0.4},
        {"config_id": 3, "mean_greedy": 0.5, "mean_stoch": 0.6},
        {"config_id": 1, "mean_greedy": 0.5, "mean_stoch": 0.6},
    ]
    assert C.select_hpo_config(rows) == 1
    earlier = set(range(100, 115)) | set(range(200, 215)) | set(range(300, 315)) | set(range(10))
    blocks = [set(C.HPO_TUNE_SEEDS), set(C.TUNED_ENV_SEEDS), set(C.NINE_ROOM_ENV_SEEDS)]
    for b in blocks:
        assert not (b & earlier)
    assert not (blocks[0] & blocks[1]) and not (blocks[1] & blocks[2]) and not (blocks[0] & blocks[2])
    assert len(build_v2_6_hpo_tasks()) == 96
    sel = {m: {"hyperparameters": C.HPO_DEFAULT} for m in C.HPO_METHODS}
    assert len(build_v2_6_tuned_tasks(sel)) == 120
    nine = build_v2_6_nine_room_tasks()
    assert len(nine) == 240 and all(t[1].layout == "nine_room" and t[1].num_updates == 100 for t in nine)
