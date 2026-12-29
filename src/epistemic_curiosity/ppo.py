"""GPU-vectorized Dual-Head PPO Agent with Intrinsically Motivated Exploration.

Follows Burda et al. (RND-PPO, PGIS mech_rnd_novelty_bonus / paper:07ceae9300d9ba58):
  - Separate episodic extrinsic value head V_ext(s) and non-episodic intrinsic value head V_int(s).
  - Running standard-deviation scaling of intrinsic rewards (preserving sign for signed LP/MI).
  - Proper time-limit truncation bootstrapping in extrinsic GAE (Pardo et al., ICML 2018).
  - Strict pre-update intrinsic reward evaluation (enforcing PGIS mech_learning_progress_gamma).
  - Off-policy diagnostic frontier-vs-TV probe for unconfounded Epistemic vs Aleatoric AUROC.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Categorical

from epistemic_curiosity.envs import CurioMazeGPU, EnvConfig, RegimeName
from epistemic_curiosity.mechanisms import MechanismConfig, build_curiosity_module


@dataclass
class PPOConfig:
    method: str = "gehc"
    regime: RegimeName = "clean_sparse"
    seed: int = 0
    num_envs: int = 128
    rollout_steps: int = 64
    num_updates: int = 80  # 128 * 64 * 80 = 655,360 env steps per run!
    ppo_epochs: int = 4
    minibatch_size: int = 1024
    lr: float = 3e-4
    gamma_ext: float = 0.99
    gamma_int: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    ent_coef: float = 0.015
    vf_coef: float = 0.5
    ext_coef: float = 2.0
    int_coef: float = 1.0
    max_grad_norm: float = 0.5
    hidden_dim: int = 128
    max_episode_steps: int = 200
    tv_noise_std: float = 2.0
    persistive_rho: float = 0.85
    persistive_std: float = 0.65
    oscillator_period: int = 128
    # Optional overrides forwarded to MechanismConfig
    mech_overrides: dict[str, Any] | None = None


class DualHeadActorCritic(nn.Module):
    """Shared trunk with policy logits, extrinsic value head, and intrinsic value head."""

    def __init__(self, obs_dim: int, num_actions: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
        )
        self.actor = nn.Linear(hidden_dim, num_actions)
        self.critic_ext = nn.Linear(hidden_dim, 1)
        self.critic_int = nn.Linear(hidden_dim, 1)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2.0))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.orthogonal_(self.critic_ext.weight, gain=1.0)
        nn.init.orthogonal_(self.critic_int.weight, gain=1.0)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.trunk(obs)
        return self.actor(h), self.critic_ext(h).squeeze(-1), self.critic_int(h).squeeze(-1)

    def get_action_and_values(
        self, obs: torch.Tensor, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, v_ext, v_int = self.forward(obs)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), v_ext, v_int


class RunningReturnScaler:
    """Scales intrinsic rewards by running discounted return std (Burda et al. 2019)."""

    def __init__(self, num_envs: int, gamma: float, device: torch.device) -> None:
        self.gamma = gamma
        self.ret = torch.zeros(num_envs, device=device)
        self.mean = torch.tensor(0.0, device=device)
        self.var = torch.tensor(1.0, device=device)
        self.count = torch.tensor(1e-4, device=device)

    @torch.no_grad()
    def scale(self, r_int: torch.Tensor) -> torch.Tensor:
        # r_int shape: (T, B)
        if r_int.abs().max() < 1e-12:
            # Skip updating running stats on all-zero rollouts (e.g. Rollout 1 of gamma_progress,
            # avoiding variance dilution per red-team M3).
            return r_int
        T = r_int.shape[0]
        rets = []
        for t in range(T):
            self.ret = self.ret * self.gamma + r_int[t]
            rets.append(self.ret.clone())
        all_rets = torch.stack(rets, dim=0).reshape(-1)
        batch_mean = all_rets.mean()
        batch_var = all_rets.var(unbiased=False)
        batch_count = float(all_rets.numel())

        delta = batch_mean - self.mean
        tot = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot)
        m2 = (
            self.var * self.count
            + batch_var * batch_count
            + delta.pow(2) * (self.count * batch_count / tot)
        )
        self.mean = new_mean
        self.var = torch.clamp(m2 / tot, min=1e-6)
        self.count = tot
        return r_int / torch.sqrt(self.var + 1e-6)


def _compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    next_value: torch.Tensor,
    dones: torch.Tensor | None,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    T, B = rewards.shape
    advantages = torch.zeros_like(rewards)
    last_gae = torch.zeros(B, device=rewards.device)
    for t in reversed(range(T)):
        if t == T - 1:
            next_val = next_value
        else:
            next_val = values[t + 1]
        not_done = 1.0 - dones[t].float() if dones is not None else 1.0
        delta = rewards[t] + gamma * next_val * not_done - values[t]
        last_gae = delta + gamma * gae_lambda * not_done * last_gae
        advantages[t] = last_gae
    returns = advantages + values
    return advantages, returns


def _binary_auroc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """Fast rank-based AUROC without sklearn dependency."""
    pos = labels == 1
    neg = labels == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    # Handle ties with average rank
    sorted_scores = scores[order]
    i = 0
    n = len(sorted_scores)
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        if j - i > 1:
            avg_r = 0.5 * (i + 1 + j)
            ranks[order[i:j]] = avg_r
        i = j
    rank_sum_pos = ranks[pos].sum()
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def run_experiment(cfg: PPOConfig, device: str = "cuda:0") -> dict[str, Any]:
    """Run a single GPU-accelerated PPO + Curiosity training & evaluation trial."""
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)

    env = CurioMazeGPU(
        EnvConfig(
            regime=cfg.regime,
            num_envs=cfg.num_envs,
            max_steps=cfg.max_episode_steps,
            tv_noise_std=cfg.tv_noise_std,
            persistive_rho=cfg.persistive_rho,
            persistive_std=cfg.persistive_std,
            oscillator_period=cfg.oscillator_period,
            seed=cfg.seed + 1000,
        ),
        device=dev,
    )

    mech_cfg = MechanismConfig(
        obs_dim=env.OBS_DIM,
        num_actions=env.NUM_ACTIONS,
        hidden_dim=cfg.hidden_dim,
    )
    curiosity = build_curiosity_module(
        cfg.method, cfg=mech_cfg, **(cfg.mech_overrides or {})
    ).to(dev)

    agent = DualHeadActorCritic(env.OBS_DIM, env.NUM_ACTIONS, hidden_dim=cfg.hidden_dim).to(dev)
    optimizer = torch.optim.Adam(agent.parameters(), lr=cfg.lr, eps=1e-5)
    int_scaler = RunningReturnScaler(cfg.num_envs, cfg.gamma_int, dev)

    T = cfg.rollout_steps
    B = cfg.num_envs
    obs = env._get_obs()  # CurioMazeGPU.__init__ already called reset() (red-team L2)
    offpolicy_probe = env.sample_offpolicy_diagnostic_batch(n_per_class=256, seed=cfg.seed + 9000)

    history: list[dict[str, float]] = []
    total_goals = 0
    total_full_goals = 0
    total_steps = 0
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t_start = time.perf_counter()

    # Rollout buffers on GPU
    buf_obs = torch.zeros((T, B, env.OBS_DIM), device=dev)
    buf_next_obs = torch.zeros((T, B, env.OBS_DIM), device=dev)
    buf_actions = torch.zeros((T, B), dtype=torch.long, device=dev)
    buf_logprobs = torch.zeros((T, B), device=dev)
    buf_ext_rew = torch.zeros((T, B), device=dev)
    buf_int_rew = torch.zeros((T, B), device=dev)
    buf_dones = torch.zeros((T, B), dtype=torch.bool, device=dev)
    buf_truncated = torch.zeros((T, B), dtype=torch.bool, device=dev)
    buf_v_ext = torch.zeros((T, B), device=dev)
    buf_v_int = torch.zeros((T, B), device=dev)
    buf_tv_trig = torch.zeros((T, B), dtype=torch.bool, device=dev)
    buf_in_tv = torch.zeros((T, B), dtype=torch.bool, device=dev)
    buf_room = torch.zeros((T, B), dtype=torch.long, device=dev)

    for update_idx in range(1, cfg.num_updates + 1):
        ep_counts_buf = torch.zeros((T, B), dtype=torch.int32, device=dev)
        for t in range(T):
            buf_obs[t] = obs
            with torch.no_grad():
                action, logprob, _, v_ext, v_int = agent.get_action_and_values(obs)
            next_obs, ext_r, done, info = env.step(action)

            buf_next_obs[t] = next_obs
            buf_actions[t] = action
            buf_logprobs[t] = logprob
            buf_ext_rew[t] = ext_r
            buf_dones[t] = done
            buf_truncated[t] = info["truncated"]
            buf_v_ext[t] = v_ext
            buf_v_int[t] = v_int
            buf_tv_trig[t] = info["tv_triggered"]
            buf_in_tv[t] = info["in_tv_zone"]
            buf_room[t] = info["room_id"]
            ep_counts_buf[t] = info["ep_visit_counts"]

            total_goals += int(info["reached_goal"].sum().item())
            total_full_goals += int(info["reached_full_goal"].sum().item())
            total_steps += B
            obs = env._get_obs()

        # Flatten transition batch
        flat_obs = buf_obs.reshape(-1, env.OBS_DIM)
        flat_next = buf_next_obs.reshape(-1, env.OBS_DIM)
        flat_act = buf_actions.reshape(-1)
        flat_ep_cnt = ep_counts_buf.reshape(-1)

        def _run_curiosity_minibatches(
            obs_b: torch.Tensor, act_b: torch.Tensor, next_b: torch.Tensor
        ) -> dict[str, float]:
            perm_c = torch.randperm(obs_b.shape[0], device=dev)
            accum: dict[str, float] = {}
            n_mb = 0
            for start in range(0, obs_b.shape[0], cfg.minibatch_size):
                mb = perm_c[start : start + cfg.minibatch_size]
                m_out = curiosity.update(obs_b[mb], act_b[mb], next_b[mb])
                for k, v in m_out.items():
                    accum[k] = accum.get(k, 0.0) + float(v)
                n_mb += 1
            return {k: v / max(1, n_mb) for k, v in accum.items()}

        # STRICT PRE-UPDATE SCORING (both branches run identical 8-minibatch loop; red-team C3!)
        violate_order = bool(getattr(curiosity.cfg, "violate_pre_update_order", False))
        if violate_order:
            curiosity_update_metrics = _run_curiosity_minibatches(flat_obs, flat_act, flat_next)
            raw_int_flat, int_diag = curiosity.compute_intrinsic_reward(
                flat_obs, flat_act, flat_next, flat_ep_cnt
            )
        else:
            raw_int_flat, int_diag = curiosity.compute_intrinsic_reward(
                flat_obs, flat_act, flat_next, flat_ep_cnt
            )
            curiosity_update_metrics = _run_curiosity_minibatches(flat_obs, flat_act, flat_next)

        buf_int_rew = raw_int_flat.reshape(T, B)
        scaled_int_rew = int_scaler.scale(buf_int_rew)

        # Epistemic vs Aleatoric diagnostics:
        # 1. On-policy reward magnitudes on TV vs non-TV transitions
        tv_mask = buf_tv_trig.reshape(-1)
        non_tv_room_cd = (buf_room.reshape(-1) >= 2) & (~tv_mask)
        int_tv_mean = float(raw_int_flat[tv_mask].mean().item()) if tv_mask.any() else 0.0
        int_non_tv_mean = float(raw_int_flat[~tv_mask].mean().item()) if (~tv_mask).any() else 0.0
        int_deep_mean = (
            float(raw_int_flat[non_tv_room_cd].mean().item()) if non_tv_room_cd.any() else 0.0
        )

        # 2. Unconfounded OFF-POLICY diagnostic AUROC (Room C/D frontier=1 vs Room A TV trap=0;
        #    eliminates on-policy survivorship & mastered-state bias per red-team C4!)
        auroc_val = None
        if offpolicy_probe is not None and (update_idx % 5 == 0 or update_idx == cfg.num_updates):
            p_obs, p_act, p_next, p_lbl = offpolicy_probe
            p_ep = torch.ones_like(p_act, dtype=torch.int32)
            p_scores, _ = curiosity.compute_intrinsic_reward(p_obs, p_act, p_next, p_ep)
            auroc_val = _binary_auroc(
                p_scores.detach().cpu().numpy(), p_lbl.detach().cpu().numpy().astype(np.int32)
            )

        # Proper time-limit truncation bootstrapping for extrinsic GAE (red-team H5)
        ext_rew_boot = buf_ext_rew.clone()
        if buf_truncated.any() and cfg.ext_coef > 0.0:
            with torch.no_grad():
                _, trunc_v_ext, _ = agent.forward(buf_next_obs[buf_truncated])
            ext_rew_boot[buf_truncated] = ext_rew_boot[buf_truncated] + cfg.gamma_ext * trunc_v_ext

        # Compute GAE for extrinsic (episodic) and intrinsic (non-episodic)
        with torch.no_grad():
            _, next_v_ext, next_v_int = agent.forward(obs)
        adv_ext, ret_ext = _compute_gae(
            ext_rew_boot, buf_v_ext, next_v_ext, buf_dones, cfg.gamma_ext, cfg.gae_lambda
        )
        if cfg.method == "no_curiosity":
            adv_int = torch.zeros_like(adv_ext)
            ret_int = torch.zeros_like(ret_ext)
            adv_total = cfg.ext_coef * adv_ext
        else:
            adv_int, ret_int = _compute_gae(
                scaled_int_rew, buf_v_int, next_v_int, None, cfg.gamma_int, cfg.gae_lambda
            )
            adv_total = cfg.ext_coef * adv_ext + cfg.int_coef * adv_int

        # Flatten for PPO epochs
        b_obs = flat_obs
        b_act = flat_act
        b_logp = buf_logprobs.reshape(-1)
        b_adv = adv_total.reshape(-1)
        adv_std = b_adv.std()
        if adv_std > 1e-6:
            b_adv = (b_adv - b_adv.mean()) / (adv_std + 1e-8)
        else:
            b_adv = torch.zeros_like(b_adv)
        b_ret_ext = ret_ext.reshape(-1)
        b_ret_int = ret_int.reshape(-1)

        n_samples = b_obs.shape[0]
        ent_sum = 0.0
        ent_count = 0
        for _ in range(cfg.ppo_epochs):
            perm = torch.randperm(n_samples, device=dev)
            for start in range(0, n_samples, cfg.minibatch_size):
                mb = perm[start : start + cfg.minibatch_size]
                _, new_logp, entropy, new_v_ext, new_v_int = agent.get_action_and_values(
                    b_obs[mb], b_act[mb]
                )
                ratio = (new_logp - b_logp[mb]).exp()
                mb_adv = b_adv[mb]
                pg1 = -mb_adv * ratio
                pg2 = -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
                pg_loss = torch.max(pg1, pg2).mean()

                # Zero disabled value heads so ext_coef=0.0 never leaks extrinsic grads (red-team H6)
                v_loss_ext = (
                    0.5 * F.mse_loss(new_v_ext, b_ret_ext[mb])
                    if cfg.ext_coef > 0.0
                    else torch.tensor(0.0, device=dev)
                )
                v_loss_int = (
                    0.5 * F.mse_loss(new_v_int, b_ret_int[mb])
                    if cfg.method != "no_curiosity" and cfg.int_coef > 0.0
                    else torch.tensor(0.0, device=dev)
                )
                ent_loss = entropy.mean()
                loss = pg_loss - cfg.ent_coef * ent_loss + cfg.vf_coef * (v_loss_ext + v_loss_int)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
                optimizer.step()
                ent_sum += float(ent_loss.item())
                ent_count += 1
        last_ent = ent_sum / max(1, ent_count)

        cov = env.coverage_stats()
        tv_trigger_rate = float(buf_tv_trig.float().mean().item())
        tv_dwell_rate = float(buf_in_tv.float().mean().item())
        room_d_frac = float((buf_room == 3).float().mean().item())
        room_cd_frac = float((buf_room >= 2).float().mean().item())

        rec = {
            "update": float(update_idx),
            "total_steps": float(total_steps),
            "mean_env_coverage": cov["mean_env_coverage"],
            "episodic_coverage": cov["episodic_coverage"],
            "union_coverage": cov["union_coverage"],
            "tv_trigger_rate": tv_trigger_rate,
            "tv_dwell_rate": tv_dwell_rate,
            "room_d_frac": room_d_frac,
            "room_cd_frac": room_cd_frac,
            "ext_reward_sum": float(buf_ext_rew.sum().item()),
            "total_goals": float(total_goals),
            "total_full_goals": float(total_full_goals),
            "int_tv_mean": int_tv_mean,
            "int_non_tv_mean": int_non_tv_mean,
            "int_deep_mean": int_deep_mean,
            "epistemic_auroc": float(auroc_val) if auroc_val is not None else -1.0,
            "policy_entropy": last_ent,
        }
        rec.update(int_diag)
        rec.update(curiosity_update_metrics)
        history.append(rec)

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed_s = time.perf_counter() - t_start
    cov_final = env.coverage_stats()
    # Compute last-quarter averages for steady-state adversarial behavior
    tail = history[max(0, len(history) * 3 // 4) :]
    tail_aurocs = [h["epistemic_auroc"] for h in tail if h["epistemic_auroc"] >= 0.0]
    valid_aurocs = tail_aurocs or [h["epistemic_auroc"] for h in history if h["epistemic_auroc"] >= 0.0]

    summary = {
        "final_mean_coverage": cov_final["mean_env_coverage"],
        "final_std_coverage": cov_final["std_env_coverage"],
        "final_union_coverage": cov_final["union_coverage"],
        "tail_episodic_coverage": float(np.mean([h["episodic_coverage"] for h in tail])),
        "episodic_coverage_auc": float(np.mean([h["episodic_coverage"] for h in history])),
        "coverage_auc": float(np.mean([h["mean_env_coverage"] for h in history])),
        "tail_tv_trigger_rate": float(np.mean([h["tv_trigger_rate"] for h in tail])),
        "tail_tv_dwell_rate": float(np.mean([h["tv_dwell_rate"] for h in tail])),
        "tail_room_d_frac": float(np.mean([h["room_d_frac"] for h in tail])),
        "tail_room_cd_frac": float(np.mean([h["room_cd_frac"] for h in tail])),
        "total_goals": int(total_goals),
        "total_full_goals": int(total_full_goals),
        "mean_int_tv": float(np.mean([h["int_tv_mean"] for h in tail])),
        "mean_int_non_tv": float(np.mean([h["int_non_tv_mean"] for h in tail])),
        "mean_int_deep": float(np.mean([h["int_deep_mean"] for h in tail])),
        "epistemic_auroc_mean": float(np.mean(valid_aurocs)) if valid_aurocs else None,
        "elapsed_s": float(elapsed_s),
        "steps_per_sec": float(total_steps / max(elapsed_s, 1e-6)),
        "device": str(dev),
        "gpu_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
    }
    return {
        "config": asdict(cfg),
        "summary": summary,
        "history": history,
    }
