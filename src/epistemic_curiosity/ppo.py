"""GPU-vectorized Dual-Head PPO Agent with Intrinsically Motivated Exploration.

Follows Burda et al. (ICLR 2019, arXiv:1810.12894 / PGIS paper:07ceae9300d9ba58):
  - Separate episodic extrinsic value head V_ext(s) and non-episodic intrinsic value head V_int(s).
  - Running return-std scaling of intrinsic rewards (preserving sign for signed LP/MI).
  - Random-policy obs_rms warmup prior to Rollout 1 (§2.8).
  - Proper time-limit truncation bootstrapping in extrinsic GAE (Pardo et al., ICML 2018).
  - Strict pre-update intrinsic reward evaluation (with identical 8-minibatch loop in both branches).
  - Separate held-out greedy & stochastic evaluation + uncontaminated fixed-horizon spatial
    visitation entropy/coverage (R3.3, R4.8).
  - Behavioral trap metrics: P(INTERACT | in TV zone) and TV share of intrinsic reward (R3.5).
  - Off-policy diagnostic frontier-vs-TV AUROC with strict {0,1} label & [0,1] range assertions.
"""

from __future__ import annotations

import hashlib
import math
import subprocess
import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Categorical

from epistemic_curiosity.envs import CurioMazeGPU, EnvConfig, RegimeName
from epistemic_curiosity.mechanisms import (
    MechanismConfig,
    NovelDLearnedHashModule,
    NovelDSimHashModule,
    build_curiosity_module,
)

TRACKED_SOURCE_PATHS: tuple[str, ...] = (
    "src",
    "tests",
    "experiments",
    "pyproject.toml",
    "requirements.lock",
)


def get_git_provenance() -> dict[str, Any]:
    """Capture exact git SHA and content-hashed dirtiness over tracked source paths (R2-4.1)."""
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        status_src = subprocess.check_output(
            ["git", "status", "--porcelain", "--", *TRACKED_SOURCE_PATHS],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = bool(status_src)
        if dirty:
            diff_content = subprocess.check_output(
                ["git", "diff", "HEAD", "--", *TRACKED_SOURCE_PATHS],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            payload = f"{status_src}\n---\n{diff_content}"
            diff_hash = hashlib.sha256(payload.encode()).hexdigest()[:12]
        else:
            diff_hash = "clean"
        return {"git_sha": sha, "git_dirty": dirty, "git_diff_hash": diff_hash}
    except Exception:  # noqa: BLE001
        return {"git_sha": "unknown", "git_dirty": True, "git_diff_hash": "unknown"}


@dataclass
class PPOConfig:
    method: str = "gehc"
    regime: RegimeName = "clean_sparse"
    seed: int = 0
    init_seed: int | None = None  # independent weight-init RNG seed (R5-2.2); None -> uses seed stream
    goal_enabled: bool = True  # False for truly reward-free & reset-free training (R4-4.1)
    num_envs: int = 128
    rollout_steps: int = 64
    num_updates: int = 60  # 128 * 64 * 60 = 491,520 env steps per trial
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
    randomize_layout: bool = False
    layout: str = "four_room"  # "nine_room" = v2.6 out-of-distribution replication env
    obs_rms_warmup_steps: int = 8  # 8 * 128 = 1024 random samples before Rollout 1 (§2.8)
    eval_episodes: int = 64
    cpu_threads: int = 2  # explicit thread pinning for cross-host reproducibility (R3-1.1)
    separate_int_critic: bool = False  # decouple V_int trunk from policy/V_ext trunk (R3-5.2)
    mech_overrides: dict[str, Any] | None = None


class DualHeadActorCritic(nn.Module):
    """Actor-critic with optional decoupled intrinsic value trunk (R3-5.2, R5-1.2).

    Architecture-invariant initialization (R5-1.2): shared trunk, actor, critic_ext, and
    critic_int are ALWAYS constructed and orthogonally initialized FIRST, and trunk_int (if
    enabled) is constructed and initialized AFTERWARDS inside an isolated forked RNG context
    so toggling separate_int_critic NEVER shifts actor/shared-trunk initial weights!
    """

    def __init__(
        self,
        obs_dim: int,
        num_actions: int,
        hidden_dim: int = 128,
        separate_int_critic: bool = False,
        trunk_int_seed: int = 99991,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.separate_int_critic = separate_int_critic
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

        if separate_int_critic:
            if device is not None:
                d = torch.device(device)
                fork_devs = (
                    [d.index if d.index is not None else torch.cuda.current_device()]
                    if d.type == "cuda"
                    else []
                )
            else:
                fork_devs = [torch.cuda.current_device()] if torch.cuda.is_available() else []
            with torch.random.fork_rng(devices=fork_devs):
                torch.manual_seed(trunk_int_seed)
                self.trunk_int: nn.Module | None = nn.Sequential(
                    nn.Linear(obs_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.Tanh(),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.Tanh(),
                )
                for m in self.trunk_int.modules():
                    if isinstance(m, nn.Linear):
                        nn.init.orthogonal_(m.weight, gain=np.sqrt(2.0))
                        nn.init.zeros_(m.bias)
        else:
            self.trunk_int = None

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.trunk(obs)
        h_int = self.trunk_int(obs) if self.trunk_int is not None else h
        return self.actor(h), self.critic_ext(h).squeeze(-1), self.critic_int(h_int).squeeze(-1)

    def get_action_and_values(
        self, obs: torch.Tensor, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, v_ext, v_int = self.forward(obs)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), v_ext, v_int


class RunningReturnScaler:
    """Scales intrinsic rewards by running discounted return std (Burda et al., ICLR 2019)."""

    def __init__(self, num_envs: int, gamma: float, device: torch.device) -> None:
        self.gamma = gamma
        self.ret = torch.zeros(num_envs, device=device)
        self.mean = torch.tensor(0.0, device=device)
        self.var = torch.tensor(1.0, device=device)
        self.count = torch.tensor(1e-4, device=device)
        self.last_std: float = 1.0

    @torch.no_grad()
    def scale(self, r_int: torch.Tensor) -> torch.Tensor:
        if r_int.abs().max() < 1e-12:
            self.last_std = 0.0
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
        denom = torch.sqrt(self.var + 1e-6)
        self.last_std = float(denom.item())
        return r_int / denom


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
        next_val = next_value if t == T - 1 else values[t + 1]
        not_done = 1.0 - dones[t].float() if dones is not None else 1.0
        delta = rewards[t] + gamma * next_val * not_done - values[t]
        last_gae = delta + gamma * gae_lambda * not_done * last_gae
        advantages[t] = last_gae
    returns = advantages + values
    return advantages, returns


def _binary_auroc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """Rank-based AUROC with strict {0,1} label & [0,1] output invariants (R1.10, R5.5)."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    assert scores.shape == labels.shape, f"Shape mismatch: {scores.shape} vs {labels.shape}"
    assert np.isfinite(scores).all(), "Non-finite scores passed to _binary_auroc"
    assert np.isin(labels, [0, 1]).all(), f"Corrupted non-binary labels in _binary_auroc: {np.unique(labels)}"

    pos = labels == 1
    neg = labels == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    sorted_scores = scores[order]
    i = 0
    n = len(sorted_scores)
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    auroc = float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))
    assert -1e-9 <= auroc <= 1.0 + 1e-9, f"AUROC out of [0,1]: {auroc}"
    return float(min(1.0, max(0.0, auroc)))


@torch.no_grad()
def evaluate_policy_heldout(
    agent: DualHeadActorCritic,
    cfg: PPOConfig,
    device: torch.device,
) -> dict[str, float]:
    """Run held-out evaluation episodes separated from training (R3.3, R4.8, R2-1.1, R3-2.1).

    Evaluates:
      1. Greedy policy success rate on the MATCHED training layout (resetting on goal).
      2. Stochastic policy success rate & pre-goal exploration coverage (unique cells up to
         first goal visit, R3-2.2).
      3. TRUE goal-free exploration coverage & visitation entropy (goal_enabled=False,
         terminate_on_goal=False, 200 continuous steps with zero reward & zero reset, R3-2.1).
      4. When randomize_layout=True, an explicit zero-shot OOD layout transfer pass.
    """
    n_eval = max(1, cfg.eval_episodes)
    in_dist_layout_seed = cfg.seed if cfg.randomize_layout else None

    def _run_eval_pass(
        greedy: bool,
        terminate_on_goal: bool,
        goal_enabled: bool,
        layout_seed: int | None,
        dyn_seed_offset: int,
    ) -> dict[str, float]:
        eval_env = CurioMazeGPU(
            EnvConfig(
                regime=cfg.regime,
                num_envs=n_eval,
                max_steps=cfg.max_episode_steps,
                tv_noise_std=cfg.tv_noise_std,
                persistive_rho=cfg.persistive_rho,
                persistive_std=cfg.persistive_std,
                oscillator_period=cfg.oscillator_period,
                randomize_layout=cfg.randomize_layout,
                layout=cfg.layout,
                layout_seed=layout_seed,
                terminate_on_goal=terminate_on_goal,
                goal_enabled=goal_enabled,
                seed=cfg.seed + dyn_seed_offset,
            ),
            device=device,
        )
        obs = eval_env._get_obs()
        solved_once = torch.zeros(n_eval, dtype=torch.bool, device=device)
        cell_counts = torch.zeros(
            (n_eval, eval_env.GRID_SIZE * eval_env.GRID_SIZE), dtype=torch.float32, device=device
        )
        pre_goal_counts = torch.zeros_like(cell_counts)
        tv_in = 0
        tv_trig = 0
        batch_idx = torch.arange(n_eval, device=device)

        for _ in range(cfg.max_episode_steps):
            logits, _, _ = agent.forward(obs)
            if greedy:
                action = logits.argmax(dim=-1)
            else:
                action = Categorical(logits=logits).sample()
            _, _, _, info = eval_env.step(action)
            not_yet_solved = ~solved_once
            pre_goal_counts[batch_idx, info["cell_id"]] += not_yet_solved.float()
            solved_once = solved_once | info["reached_full_goal"]
            cell_counts[batch_idx, info["cell_id"]] += 1.0
            tv_in += int(info["in_tv_zone"].to(torch.int32).sum().item())
            tv_trig += int(info["tv_triggered"].to(torch.int32).sum().item())
            obs = eval_env._get_obs()

        eval_env.assert_no_wall_violations()
        unique_cov = (cell_counts > 0).float().sum(dim=-1) / float(eval_env.navigable_count)
        pre_goal_cov = (pre_goal_counts > 0).float().sum(dim=-1) / float(eval_env.navigable_count)
        probs = cell_counts / cell_counts.sum(dim=-1, keepdim=True).clamp_min(1.0)
        ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)
        return {
            "success_rate": float(solved_once.float().mean().item()),
            "fixed_horizon_coverage": float(unique_cov.mean().item()),
            "pre_goal_coverage": float(pre_goal_cov.mean().item()),
            "visitation_entropy_nats": float(ent.mean().item()),
            "p_interact_given_tv": float(tv_trig / max(1, tv_in)),
        }

    greedy_res = _run_eval_pass(
        greedy=True,
        terminate_on_goal=True,
        goal_enabled=True,
        layout_seed=in_dist_layout_seed,
        dyn_seed_offset=50001,
    )
    stoch_res = _run_eval_pass(
        greedy=False,
        terminate_on_goal=True,
        goal_enabled=True,
        layout_seed=in_dist_layout_seed,
        dyn_seed_offset=60001,
    )
    goalfree_res = _run_eval_pass(
        greedy=False,
        terminate_on_goal=False,
        goal_enabled=False,
        layout_seed=in_dist_layout_seed,
        dyn_seed_offset=65001,
    )
    out = {
        "eval_greedy_success_rate": greedy_res["success_rate"],
        "eval_stoch_success_rate": stoch_res["success_rate"],
        "eval_pre_goal_coverage": stoch_res["pre_goal_coverage"],
        "eval_fixed_horizon_coverage": goalfree_res["fixed_horizon_coverage"],
        "eval_visitation_entropy_nats": goalfree_res["visitation_entropy_nats"],
        "eval_p_interact_given_tv": goalfree_res["p_interact_given_tv"],
    }
    if cfg.randomize_layout:
        ood_res = _run_eval_pass(
            greedy=True,
            terminate_on_goal=True,
            goal_enabled=True,
            layout_seed=cfg.seed + 99999,
            dyn_seed_offset=70001,
        )
        out["eval_ood_greedy_success_rate"] = ood_res["success_rate"]
    return out


def run_experiment(cfg: PPOConfig, device: str = "cuda:0") -> dict[str, Any]:
    """Run a single GPU-accelerated PPO + Curiosity training & held-out evaluation trial.

    Saves and restores the caller's CPU thread count (R4-7.1) while pinning cpu_threads
    internally for exact cross-host reproducibility (R3-1.1).
    """
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(cfg.cpu_threads)
    try:
        return _run_experiment_inner(cfg, device)
    finally:
        torch.set_num_threads(prev_threads)


def _run_experiment_inner(cfg: PPOConfig, device: str = "cuda:0") -> dict[str, Any]:
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)

    layout_seed = cfg.seed if cfg.randomize_layout else None
    env = CurioMazeGPU(
        EnvConfig(
            regime=cfg.regime,
            num_envs=cfg.num_envs,
            max_steps=cfg.max_episode_steps,
            tv_noise_std=cfg.tv_noise_std,
            persistive_rho=cfg.persistive_rho,
            persistive_std=cfg.persistive_std,
            oscillator_period=cfg.oscillator_period,
            randomize_layout=cfg.randomize_layout,
            layout=cfg.layout,
            layout_seed=layout_seed,
            goal_enabled=cfg.goal_enabled,
            seed=cfg.seed + 1000,
        ),
        device=dev,
    )

    mech_cfg = MechanismConfig(
        obs_dim=env.OBS_DIM,
        num_actions=env.NUM_ACTIONS,
        hidden_dim=cfg.hidden_dim,
    )
    eff_init_seed = cfg.init_seed if cfg.init_seed is not None else cfg.seed
    if cfg.init_seed is not None:
        # Independent weight-initialization stream decoupled from BOTH CPU & CUDA sampling RNG (R6-1.1)
        fork_devs = [dev.index if dev.index is not None else torch.cuda.current_device()] if dev.type == "cuda" else []
        with torch.random.fork_rng(devices=fork_devs):
            torch.manual_seed(cfg.init_seed)
            curiosity = build_curiosity_module(
                cfg.method, cfg=mech_cfg, **(cfg.mech_overrides or {})
            ).to(dev)
            agent = DualHeadActorCritic(
                env.OBS_DIM,
                env.NUM_ACTIONS,
                hidden_dim=cfg.hidden_dim,
                separate_int_critic=cfg.separate_int_critic,
                trunk_int_seed=cfg.init_seed + 99991,
                device=dev,
            ).to(dev)
    else:
        curiosity = build_curiosity_module(
            cfg.method, cfg=mech_cfg, **(cfg.mech_overrides or {})
        ).to(dev)
        agent = DualHeadActorCritic(
            env.OBS_DIM,
            env.NUM_ACTIONS,
            hidden_dim=cfg.hidden_dim,
            separate_int_critic=cfg.separate_int_critic,
            trunk_int_seed=cfg.seed + 99991,
            device=dev,
        ).to(dev)
    trainable_params = int(sum(p.numel() for p in curiosity.parameters() if p.requires_grad))

    # Random-policy obs_rms warmup prior to Rollout 1 (§2.8) on the SAME layout (R2-1.1)
    if cfg.obs_rms_warmup_steps > 0:
        warm_env = CurioMazeGPU(
            EnvConfig(
                regime=cfg.regime,
                num_envs=cfg.num_envs,
                max_steps=cfg.max_episode_steps,
                tv_noise_std=cfg.tv_noise_std,
                persistive_rho=cfg.persistive_rho,
                persistive_std=cfg.persistive_std,
                oscillator_period=cfg.oscillator_period,
                randomize_layout=cfg.randomize_layout,
                layout=cfg.layout,
                layout_seed=layout_seed,
                goal_enabled=cfg.goal_enabled,
                seed=cfg.seed + 2000,
            ),
            device=dev,
        )
        warm_gen = torch.Generator(device=dev).manual_seed(cfg.seed + 2001)
        warm_chunks = [warm_env._get_obs()]
        for _ in range(cfg.obs_rms_warmup_steps):
            ra = torch.randint(0, env.NUM_ACTIONS, (cfg.num_envs,), generator=warm_gen, device=dev)
            nxt, _, _, _ = warm_env.step(ra)
            warm_chunks.append(nxt)
        warm_env.assert_no_wall_violations()
        curiosity.warmup_obs_rms(torch.cat(warm_chunks, dim=0))

    optimizer = torch.optim.Adam(agent.parameters(), lr=cfg.lr, eps=1e-5)
    int_scaler = RunningReturnScaler(cfg.num_envs, cfg.gamma_int, dev)

    T = cfg.rollout_steps
    B = cfg.num_envs
    obs = env._get_obs()
    offpolicy_probe = env.sample_offpolicy_diagnostic_batch(n_per_class=256, seed=cfg.seed + 9000)

    history: list[dict[str, float]] = []
    total_full_goals = 0
    steps_to_first_solve: int | None = None
    total_steps = 0
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t_start = time.perf_counter()

    buf_obs = torch.zeros((T, B, env.OBS_DIM), device=dev)
    buf_next_obs = torch.zeros((T, B, env.OBS_DIM), device=dev)
    buf_actions = torch.zeros((T, B), dtype=torch.long, device=dev)
    buf_logprobs = torch.zeros((T, B), device=dev)
    buf_ext_rew = torch.zeros((T, B), device=dev)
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

            solved_now = int(info["reached_full_goal"].to(torch.int32).sum().item())
            total_steps += B
            if solved_now > 0 and steps_to_first_solve is None:
                steps_to_first_solve = total_steps
            total_full_goals += solved_now
            obs = env._get_obs()

        env.assert_no_wall_violations()

        # Observation-only NovelD (raw or learned-embedding SimHash) computes episodic counts
        # strictly from observations without privileged ground-truth state IDs (R4.1, R2-10.1)
        if isinstance(curiosity, (NovelDSimHashModule, NovelDLearnedHashModule)):
            ep_counts_buf = curiosity.compute_simhash_ep_counts(buf_next_obs, buf_dones)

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

        # Behavioral TV-zone metrics (R3.5)
        tv_mask = buf_tv_trig.reshape(-1)
        in_tv_mask = buf_in_tv.reshape(-1)
        n_in_tv = int(in_tv_mask.to(torch.int32).sum().item())
        n_tv_trig = int(tv_mask.to(torch.int32).sum().item())
        p_interact_given_tv = float(n_tv_trig / max(1, n_in_tv))

        abs_int = raw_int_flat.abs()
        tot_abs_int = float(abs_int.sum().item())
        tv_int_share = float(abs_int[in_tv_mask].sum().item() / max(tot_abs_int, 1e-12))
        # Signed share & unbiased per-class raw intrinsic reward split (R2-14.6, R7-5.3, R8-1.1):
        # Log None (never 0.0!) when n_tv_trig == 0, plus exact sum & count for trigger-weighted pooling.
        tv_signed_int_share = float(raw_int_flat[tv_mask].sum().item() / max(tot_abs_int, 1e-12))
        n_nontv = int(raw_int_flat.numel() - n_tv_trig)
        tv_trig_raw_int_sum = float(raw_int_flat[tv_mask].sum().item()) if n_tv_trig > 0 else 0.0
        nontv_raw_int_sum = float(raw_int_flat[~tv_mask].sum().item()) if n_nontv > 0 else 0.0
        tv_trig_raw_int_mean: float | None = (
            float(tv_trig_raw_int_sum / n_tv_trig) if n_tv_trig > 0 else None
        )
        nontv_raw_int_mean: float | None = (
            float(nontv_raw_int_sum / n_nontv) if n_nontv > 0 else None
        )

        auroc_val = None
        if offpolicy_probe is not None and (update_idx % 5 == 0 or update_idx == cfg.num_updates):
            p_obs, p_act, p_next, p_lbl = offpolicy_probe
            p_ep = torch.ones_like(p_act, dtype=torch.int32)
            p_scores, _ = curiosity.compute_intrinsic_reward(p_obs, p_act, p_next, p_ep)
            auroc_val = _binary_auroc(
                p_scores.detach().cpu().numpy(), p_lbl.detach().cpu().numpy()
            )

        # Proper time-limit truncation bootstrapping for extrinsic GAE
        ext_rew_boot = buf_ext_rew.clone()
        if buf_truncated.any() and cfg.ext_coef > 0.0:
            with torch.no_grad():
                _, trunc_v_ext, _ = agent.forward(buf_next_obs[buf_truncated])
            ext_rew_boot[buf_truncated] = ext_rew_boot[buf_truncated] + cfg.gamma_ext * trunc_v_ext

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

        b_obs = flat_obs
        b_act = flat_act
        b_logp = buf_logprobs.reshape(-1)
        b_adv = adv_total.reshape(-1)
        adv_std = b_adv.std()
        b_adv = (b_adv - b_adv.mean()) / (adv_std + 1e-8) if adv_std > 1e-6 else torch.zeros_like(b_adv)
        b_ret_ext = ret_ext.reshape(-1)
        b_ret_int = ret_int.reshape(-1)

        n_samples = b_obs.shape[0]
        ent_sum = 0.0
        v_ext_sum = 0.0
        v_int_sum = 0.0
        pg_sum = 0.0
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
                v_ext_sum += float(v_loss_ext.item())
                v_int_sum += float(v_loss_int.item())
                pg_sum += float(pg_loss.item())
                ent_count += 1
        last_ent = ent_sum / max(1, ent_count)
        last_v_ext = v_ext_sum / max(1, ent_count)
        last_v_int = v_int_sum / max(1, ent_count)
        last_pg = pg_sum / max(1, ent_count)

        cov = env.coverage_stats()
        rec: dict[str, float | None] = {
            "update": float(update_idx),
            "total_steps": float(total_steps),
            "mean_env_coverage": cov["mean_env_coverage"],
            "episodic_coverage": cov["episodic_coverage"],
            "tv_trigger_rate": float(n_tv_trig / max(1, T * B)),
            "tv_dwell_rate": float(n_in_tv / max(1, T * B)),
            "p_interact_given_tv": p_interact_given_tv,
            "tv_int_share": tv_int_share,
            "tv_signed_int_share": tv_signed_int_share,
            "tv_trig_count": float(n_tv_trig),
            "tv_trig_raw_int_sum": tv_trig_raw_int_sum,
            "tv_trig_raw_int_mean": tv_trig_raw_int_mean,
            "nontv_count": float(n_nontv),
            "nontv_raw_int_sum": nontv_raw_int_sum,
            "nontv_raw_int_mean": nontv_raw_int_mean,
            "total_full_goals": float(total_full_goals),
            "epistemic_auroc": float(auroc_val) if auroc_val is not None else -1.0,
            "policy_entropy": last_ent,
            "v_loss_ext": last_v_ext,
            "v_loss_int": last_v_int,
            "pg_loss": last_pg,
            "int_scaler_std": int_scaler.last_std,
            "int_scaled_abs_mean": float(scaled_int_rew.abs().mean().item()),
        }
        rec.update(int_diag)
        rec.update(curiosity_update_metrics)
        history.append(rec)

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed_s = time.perf_counter() - t_start

    # Separate held-out evaluation pass (R3.3, R4.8, R3-2.1)
    eval_metrics = evaluate_policy_heldout(agent, cfg, dev) if cfg.eval_episodes > 0 else {
        "eval_greedy_success_rate": 0.0,
        "eval_stoch_success_rate": 0.0,
        "eval_pre_goal_coverage": 0.0,
        "eval_fixed_horizon_coverage": 0.0,
        "eval_visitation_entropy_nats": 0.0,
        "eval_p_interact_given_tv": 0.0,
    }

    cov_final = env.coverage_stats()
    tail = history[max(0, len(history) * 3 // 4) :]
    tail_aurocs = [h["epistemic_auroc"] for h in tail if h["epistemic_auroc"] >= 0.0]
    valid_aurocs = tail_aurocs or [h["epistemic_auroc"] for h in history if h["epistemic_auroc"] >= 0.0]
    git_meta = get_git_provenance()

    tail_tv_cnt = sum(float(h["tv_trig_count"]) for h in tail)
    tail_tv_sum = sum(float(h["tv_trig_raw_int_sum"]) for h in tail)
    tail_ntv_cnt = sum(float(h["nontv_count"]) for h in tail)
    tail_ntv_sum = sum(float(h["nontv_raw_int_sum"]) for h in tail)
    tail_tv_active = [float(h["tv_trig_raw_int_mean"]) for h in tail if h["tv_trig_raw_int_mean"] is not None]
    tail_ntv_active = [float(h["nontv_raw_int_mean"]) for h in tail if h["nontv_raw_int_mean"] is not None]

    summary: dict[str, Any] = {
        "solved_greedy": bool(eval_metrics["eval_greedy_success_rate"] >= 0.5),
        "solved_training": bool(total_full_goals >= 1000),
        "eval_greedy_success_rate": eval_metrics["eval_greedy_success_rate"],
        "eval_stoch_success_rate": eval_metrics["eval_stoch_success_rate"],
        "eval_pre_goal_coverage": eval_metrics["eval_pre_goal_coverage"],
        "eval_fixed_horizon_coverage": eval_metrics["eval_fixed_horizon_coverage"],
        "eval_visitation_entropy_nats": eval_metrics["eval_visitation_entropy_nats"],
        "eval_p_interact_given_tv": eval_metrics["eval_p_interact_given_tv"],
        **(
            {"eval_ood_greedy_success_rate": eval_metrics["eval_ood_greedy_success_rate"]}
            if "eval_ood_greedy_success_rate" in eval_metrics
            else {}
        ),
        "steps_to_first_solve": int(steps_to_first_solve) if steps_to_first_solve is not None else int(total_steps + 1),
        "censored_first_solve": bool(steps_to_first_solve is None),
        "total_full_goals": int(total_full_goals),
        "final_mean_coverage": cov_final["mean_env_coverage"],
        "tail_episodic_coverage": float(np.mean([h["episodic_coverage"] for h in tail])),
        "tail_tv_trigger_rate": float(np.mean([h["tv_trigger_rate"] for h in tail])),
        "tail_tv_dwell_rate": float(np.mean([h["tv_dwell_rate"] for h in tail])),
        "tail_p_interact_given_tv": float(np.mean([h["p_interact_given_tv"] for h in tail])),
        "tail_tv_int_share": float(np.mean([h["tv_int_share"] for h in tail])),
        "tail_tv_signed_int_share": float(np.mean([h["tv_signed_int_share"] for h in tail])),
        # Trigger-weighted pooled unbiased means (R8-1.1); None if 0 triggers across tail
        "tail_tv_trig_raw_int_mean": float(tail_tv_sum / tail_tv_cnt) if tail_tv_cnt > 0 else None,
        "tail_tv_trig_raw_int_active_mean": float(np.mean(tail_tv_active)) if tail_tv_active else None,
        "tail_nontv_raw_int_mean": float(tail_ntv_sum / tail_ntv_cnt) if tail_ntv_cnt > 0 else None,
        "tail_nontv_raw_int_active_mean": float(np.mean(tail_ntv_active)) if tail_ntv_active else None,
        "tail_v_loss_ext": float(np.mean([h["v_loss_ext"] for h in tail])),
        "tail_v_loss_int": float(np.mean([h["v_loss_int"] for h in tail])),
        "tail_int_scaler_std": float(np.mean([h["int_scaler_std"] for h in tail])),
        "tail_int_scaled_abs_mean": float(np.mean([h["int_scaled_abs_mean"] for h in tail])),
        "epistemic_auroc_mean": float(np.mean(valid_aurocs)) if valid_aurocs else None,
        "trainable_params": trainable_params,
        "init_seed": int(eff_init_seed),
        "cpu_threads": int(torch.get_num_threads()),
        "elapsed_s": float(elapsed_s),
        "steps_per_sec": float(total_steps / max(elapsed_s, 1e-6)),
        "device": str(dev),
        "gpu_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda or "none",
        **git_meta,
    }
    if not math.isfinite(summary["steps_per_sec"]):
        raise RuntimeError("Non-finite steps_per_sec")
    return {
        "config": asdict(cfg),
        "summary": summary,
        "history": history,
    }
