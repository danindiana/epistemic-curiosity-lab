"""PGIS-Grounded Artificial Curiosity & Intrinsic Motivation Mechanisms (PyTorch GPU-native).

Implements 8 intrinsic motivation mechanisms (plus a NoCuriosity control) directly grounded
in verified formal mechanisms and papers from PaperGraph Intelligence Service (PGIS v0.3.0):

  1. no_curiosity            — Extrinsic-only PPO control.
  2. icm                     — Intrinsic Curiosity Module (Pathak et al., paper:aa44630a1a).
  3. rnd                     — Random Network Distillation (Burda et al., mech_rnd_novelty_bonus).
  4. noveld                  — Frontier Novelty Difference + ERIR (Zhang et al., paper:38340dfc3e).
  5. ensemble_disagreement   — Deep Ensemble Epistemic Variance (Pathak et al. 2019 / VIME approx,
                               mech_bayesian_surprise_info_gain, critiqued in paper:987fba25a8).
  6. gamma_progress          — AWML gamma-Progress EMA Compression Progress (BAICS_16.pdf,
                               paper:987fba25a8, mech_learning_progress_gamma).
  7. hindsight_curiosity     — Causal Hindsight Variational Bottleneck (Jarrett et al.,
                               Curiosity in Hindsight, paper:0bf040eca1).
  8. variational_empowerment — Barber-Agakov Action-State Mutual Information Lower Bound
                               (Mohamed & Rezende, paper:15b647ddc1, paper:7c0e885794,
                               mech_variational_empowerment).
  9. gehc                    — Novel PGIS-Composed Mechanism: Geodesic-Empowerment
                               Hindsight-Progress Curiosity (composing adaptive hindsight
                               bottleneck + dual-timescale gamma-Progress + bounded Fisher-Rao
                               geodesic belief surprise + Barber-Agakov empowerment gate).

All mechanisms enforce strict pre-update scoring (evaluating r_i(x_t) BEFORE updating
world-model parameters on x_t) unless explicitly toggled for adversarial ablations.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import nn

ALL_METHODS: tuple[str, ...] = (
    "no_curiosity",
    "icm",
    "rnd",
    "noveld_simhash",
    "noveld_oracle",
    "oracle_count",
    "ensemble_disagreement",
    "gamma_progress",
    "hindsight_bvae_proxy",
    "variational_empowerment",
    "gehc",
)


class RunningMeanStd(nn.Module):
    """Welford online running mean/variance normalizer on GPU."""

    def __init__(self, shape: tuple[int, ...], eps: float = 1e-4) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(shape, dtype=torch.float32))
        self.register_buffer("var", torch.ones(shape, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(eps, dtype=torch.float32))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        if x.numel() == 0:
            return
        batch_mean = x.mean(dim=0)
        batch_var = x.var(dim=0, unbiased=False)
        batch_count = float(x.shape[0])

        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta.pow(2) * (self.count * batch_count / tot_count)
        self.mean.copy_(new_mean)
        self.var.copy_(torch.clamp(m2 / tot_count, min=1e-6))
        self.count.copy_(tot_count)

    def normalize(self, x: torch.Tensor, clip: float = 5.0) -> torch.Tensor:
        return torch.clamp((x - self.mean) / torch.sqrt(self.var + 1e-6), -clip, clip)


def _mlp(in_dim: int, hidden_dim: int, out_dim: int, depth: int = 2) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = in_dim
    for _ in range(depth):
        layers.append(nn.Linear(d, hidden_dim))
        layers.append(nn.LayerNorm(hidden_dim))
        layers.append(nn.SiLU())
        d = hidden_dim
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


@dataclass
class MechanismConfig:
    obs_dim: int = 48
    num_actions: int = 5
    hidden_dim: int = 128
    feature_dim: int = 32
    lr: float = 1e-3
    # NovelD
    noveld_alpha: float = 0.5
    simhash_bits: int = 12  # 4096 hash buckets for observation-only NovelD SimHash (R4.1)
    # Ensemble Disagreement
    ensemble_size: int = 5
    # Gamma-Progress
    ema_gamma: float = 0.96
    violate_pre_update_order: bool = False  # Adversarial ablation flag
    clamp_lp_nonnegative: bool = False  # Adversarial ablation flag (C1 half-normal bias)
    # Hindsight Curiosity (beta-VAE proxy with consistent per-dim KL scaling; R2.9-R2.11)
    hindsight_latent_dim: int = 16
    hindsight_beta_kl: float = 0.01
    hindsight_reward_include_kl: bool = True
    # GEHC-specific parameters & true ablation switches (R2.3, R2.13)
    gehc_gamma_fast: float = 0.96
    gehc_gamma_slow: float = 0.995
    gehc_target_kl: float = 0.25  # per-latent-dim target KL (0.25 * 16 = 4.0 nats total)
    gehc_kl_dual_lr: float = 0.05
    gehc_num_prototypes: int = 16
    gehc_geodesic_weight: float = 0.25
    gehc_prior_dropout: float = 0.25  # trains f(s,a,z=0) = E[s'|s,a] cleanly in-distribution (R2.3)
    gehc_use_hindsight: bool = True
    gehc_progress_mode: Literal["dual_gamma", "single_gamma", "raw_error", "none"] = "dual_gamma"
    gehc_use_geodesic: bool = True
    gehc_use_empowerment_gate: bool = True


class BaseCuriosityModule(nn.Module):
    """Unified interface for all PGIS-grounded curiosity engines."""

    name: str = "base"

    def __init__(self, cfg: MechanismConfig) -> None:
        super().__init__()
        self.cfg = cfg

    @torch.no_grad()
    def warmup_obs_rms(self, obs: torch.Tensor) -> None:
        """Warm up observation normalizer with random-policy samples before Rollout 1 (§2.8)."""
        rms = getattr(self, "obs_rms", None)
        if isinstance(rms, RunningMeanStd):
            rms.update(obs)

    @torch.no_grad()
    def compute_intrinsic_reward(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        next_obs: torch.Tensor,
        ep_visit_counts: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        raise NotImplementedError

    def update(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        next_obs: torch.Tensor,
    ) -> dict[str, float]:
        raise NotImplementedError


class NoCuriosityModule(BaseCuriosityModule):
    """Extrinsic-only baseline control (zero intrinsic reward)."""

    name = "no_curiosity"

    @torch.no_grad()
    def compute_intrinsic_reward(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        next_obs: torch.Tensor,
        ep_visit_counts: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        return torch.zeros(obs.shape[0], device=obs.device), {"int_raw_mean": 0.0}

    def update(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        next_obs: torch.Tensor,
    ) -> dict[str, float]:
        return {"curiosity_loss": 0.0}


class ICMModule(BaseCuriosityModule):
    """Intrinsic Curiosity Module (Pathak et al. ICML 2017, PGIS paper:aa44630a1a).

    Encodes s -> phi(s) via inverse dynamics g(phi(s), phi(s')) -> a_hat, and computes
    intrinsic reward as forward dynamics MSE: r_i = 0.5 * ||f(phi(s), a) - phi(s')||_2^2.
    """

    name = "icm"

    def __init__(self, cfg: MechanismConfig, beta: float = 0.2) -> None:
        super().__init__(cfg)
        self.beta = beta
        self.obs_rms = RunningMeanStd((cfg.obs_dim,))
        self.encoder = _mlp(cfg.obs_dim, cfg.hidden_dim, cfg.feature_dim, depth=2)
        self.inverse_head = _mlp(cfg.feature_dim * 2, cfg.hidden_dim, cfg.num_actions, depth=1)
        self.forward_head = _mlp(
            cfg.feature_dim + cfg.num_actions, cfg.hidden_dim, cfg.feature_dim, depth=2
        )
        self.opt = torch.optim.Adam(self.parameters(), lr=cfg.lr)

    @torch.no_grad()
    def compute_intrinsic_reward(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        next_obs: torch.Tensor,
        ep_visit_counts: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        norm_s = self.obs_rms.normalize(obs)
        norm_next = self.obs_rms.normalize(next_obs)
        phi_s = self.encoder(norm_s)
        phi_next = self.encoder(norm_next)
        a_oh = F.one_hot(actions.long(), num_classes=self.cfg.num_actions).float()
        pred_phi_next = self.forward_head(torch.cat([phi_s, a_oh], dim=-1))
        reward = 0.5 * (pred_phi_next - phi_next).pow(2).mean(dim=-1)
        return reward, {"int_raw_mean": float(reward.mean().item())}

    def update(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        next_obs: torch.Tensor,
    ) -> dict[str, float]:
        self.obs_rms.update(obs)
        norm_s = self.obs_rms.normalize(obs)
        norm_next = self.obs_rms.normalize(next_obs)
        phi_s = self.encoder(norm_s)
        phi_next = self.encoder(norm_next)
        a_oh = F.one_hot(actions.long(), num_classes=self.cfg.num_actions).float()

        pred_a_logits = self.inverse_head(torch.cat([phi_s, phi_next], dim=-1))
        inv_loss = F.cross_entropy(pred_a_logits, actions.long())

        pred_phi_next = self.forward_head(torch.cat([phi_s.detach(), a_oh], dim=-1))
        fwd_loss = 0.5 * F.mse_loss(pred_phi_next, phi_next.detach())

        loss = (1.0 - self.beta) * inv_loss + self.beta * fwd_loss
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.parameters(), 5.0)
        self.opt.step()
        return {
            "curiosity_loss": float(loss.item()),
            "icm_inv_loss": float(inv_loss.item()),
            "icm_fwd_loss": float(fwd_loss.item()),
        }


class RNDModule(BaseCuriosityModule):
    """Random Network Distillation (Burda et al. ICLR 2019, PGIS mech_rnd_novelty_bonus).

    Fixed random target f(s') vs trainable predictor f_hat(s') over normalized observations.
    """

    name = "rnd"

    def __init__(self, cfg: MechanismConfig) -> None:
        super().__init__(cfg)
        self.obs_rms = RunningMeanStd((cfg.obs_dim,))
        self.target = nn.Sequential(
            nn.Linear(cfg.obs_dim, cfg.hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(cfg.hidden_dim, 64),
        )
        for p in self.target.parameters():
            p.requires_grad_(False)
        for m in self.target.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(m.bias)

        self.predictor = nn.Sequential(
            nn.Linear(cfg.obs_dim, cfg.hidden_dim),
            nn.ReLU(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.ReLU(),
            nn.Linear(cfg.hidden_dim, 64),
        )
        self.opt = torch.optim.Adam(self.predictor.parameters(), lr=cfg.lr)

    @torch.no_grad()
    def novelty(self, states: torch.Tensor) -> torch.Tensor:
        norm_s = self.obs_rms.normalize(states)
        t_out = self.target(norm_s)
        p_out = self.predictor(norm_s)
        return (p_out - t_out).pow(2).mean(dim=-1)

    @torch.no_grad()
    def compute_intrinsic_reward(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        next_obs: torch.Tensor,
        ep_visit_counts: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        reward = self.novelty(next_obs)
        return reward, {"int_raw_mean": float(reward.mean().item())}

    def update(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        next_obs: torch.Tensor,
    ) -> dict[str, float]:
        self.obs_rms.update(next_obs)
        norm_s = self.obs_rms.normalize(next_obs)
        with torch.no_grad():
            t_out = self.target(norm_s)
        p_out = self.predictor(norm_s)
        loss = F.mse_loss(p_out, t_out)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.predictor.parameters(), 5.0)
        self.opt.step()
        return {"curiosity_loss": float(loss.item())}


class NovelDModule(RNDModule):
    """NovelD Frontier Exploration with Oracle ERIR (Zhang et al., PGIS paper:38340dfc3e).

    NOTE (review R4.1): uses ground-truth environment episodic counts (cell_id, has_key),
    which are noise-invariant by construction. Compare with NovelDSimHashModule for a
    fair observation-only episodic restriction baseline.
    """

    name = "noveld_oracle"

    @torch.no_grad()
    def compute_intrinsic_reward(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        next_obs: torch.Tensor,
        ep_visit_counts: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        nov_s = self.novelty(obs)
        nov_next = self.novelty(next_obs)
        diff = torch.clamp(nov_next - self.cfg.noveld_alpha * nov_s, min=0.0)
        if ep_visit_counts is not None:
            erir_mask = (ep_visit_counts == 1).float()
            reward = diff * erir_mask
        else:
            reward = diff
        return reward, {
            "int_raw_mean": float(reward.mean().item()),
            "noveld_diff_mean": float(diff.mean().item()),
        }


class ConstantBonusModule(BaseCuriosityModule):
    """State-independent constant living-bonus control (review R2-5.2).

    Returns r_int = 1.0 everywhere so PPO + RunningReturnScaler is tested against a pure
    constant positive bonus floor (directly controlling for GEHC geodesic weight-jitter bias).
    """

    name = "constant_bonus"

    @torch.no_grad()
    def compute_intrinsic_reward(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        next_obs: torch.Tensor,
        ep_visit_counts: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        return torch.ones(obs.shape[0], device=obs.device), {"int_raw_mean": 1.0}

    def update(
        self, obs: torch.Tensor, actions: torch.Tensor, next_obs: torch.Tensor
    ) -> dict[str, float]:
        return {"curiosity_loss": 0.0}


class NovelDLearnedHashModule(RNDModule):
    """Observation-Only NovelD with Learned Inverse-Dynamics SimHash (review R2-10.1).

    Follows NGU (Badia et al., ICLR 2020) / ICM controllability-filtered embeddings:
    learns an inverse-dynamics encoder phi(s) predicting a_t from (phi(s_t), phi(s_{t+1}))
    and applies 12-bit SimHash episodic counting in phi(s)-space rather than raw noisy obs.
    """

    name = "noveld_learned_hash"

    def __init__(self, cfg: MechanismConfig) -> None:
        super().__init__(cfg)
        n_bits = cfg.simhash_bits
        self.feat_dim = cfg.feature_dim
        self.inv_enc = _mlp(cfg.obs_dim, cfg.hidden_dim, self.feat_dim, depth=2)
        # Slow EMA copy prevents mid-episode hash-bucket drift (R3-8.2)
        self.inv_enc_ema = copy.deepcopy(self.inv_enc)
        for p in self.inv_enc_ema.parameters():
            p.requires_grad_(False)
        self.inv_head = _mlp(self.feat_dim * 2, cfg.hidden_dim, cfg.num_actions, depth=1)
        self.inv_opt = torch.optim.Adam(
            list(self.inv_enc.parameters()) + list(self.inv_head.parameters()), lr=cfg.lr
        )
        self.register_buffer("hash_proj", torch.randn((self.feat_dim, n_bits), dtype=torch.float32))
        self.register_buffer("bit_weights", (2 ** torch.arange(n_bits, dtype=torch.long)))
        self._table_size = 1 << n_bits
        self._ep_table: torch.Tensor | None = None

    @torch.no_grad()
    def compute_simhash_ep_counts(
        self, obs_seq: torch.Tensor, dones_seq: torch.Tensor
    ) -> torch.Tensor:
        """Compute per-step episodic SimHash counts in slow-EMA inverse-dynamics space phi(s)."""
        T, B, _ = obs_seq.shape
        if self._ep_table is None or self._ep_table.shape[0] != B or self._ep_table.device != obs_seq.device:
            self._ep_table = torch.zeros((B, self._table_size), dtype=torch.int32, device=obs_seq.device)
        batch_idx = torch.arange(B, device=obs_seq.device)
        counts = torch.zeros((T, B), dtype=torch.int32, device=obs_seq.device)
        for t in range(T):
            norm_s = self.obs_rms.normalize(obs_seq[t])
            phi = self.inv_enc_ema(norm_s)
            phi_centered = phi - phi.mean(dim=-1, keepdim=True)
            bits = (phi_centered @ self.hash_proj > 0.0).long()
            bucket = (bits * self.bit_weights).sum(dim=-1)
            self._ep_table[batch_idx, bucket] += 1
            counts[t] = self._ep_table[batch_idx, bucket]
            if dones_seq[t].any():
                done_idx = torch.nonzero(dones_seq[t], as_tuple=False).squeeze(-1)
                self._ep_table[done_idx] = 0
        return counts

    @torch.no_grad()
    def compute_intrinsic_reward(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        next_obs: torch.Tensor,
        ep_visit_counts: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        nov_s = self.novelty(obs)
        nov_next = self.novelty(next_obs)
        diff = torch.clamp(nov_next - self.cfg.noveld_alpha * nov_s, min=0.0)
        if ep_visit_counts is not None:
            reward = diff * (ep_visit_counts == 1).float()
        else:
            reward = diff
        return reward, {
            "int_raw_mean": float(reward.mean().item()),
            "noveld_diff_mean": float(diff.mean().item()),
        }

    def update(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        next_obs: torch.Tensor,
    ) -> dict[str, float]:
        rnd_out = super().update(obs, actions, next_obs)
        norm_s = self.obs_rms.normalize(obs)
        norm_next = self.obs_rms.normalize(next_obs)
        phi_s = self.inv_enc(norm_s)
        phi_next = self.inv_enc(norm_next)
        inv_logits = self.inv_head(torch.cat([phi_s, phi_next], dim=-1))
        inv_loss = F.cross_entropy(inv_logits, actions.long())
        self.inv_opt.zero_grad(set_to_none=True)
        inv_loss.backward()
        nn.utils.clip_grad_norm_(
            list(self.inv_enc.parameters()) + list(self.inv_head.parameters()), 5.0
        )
        self.inv_opt.step()
        with torch.no_grad():
            for p_ema, p_cur in zip(self.inv_enc_ema.parameters(), self.inv_enc.parameters()):
                p_ema.mul_(0.99).add_(p_cur, alpha=0.01)
        return {
            "curiosity_loss": float(rnd_out["curiosity_loss"] + inv_loss.item()),
            "inv_loss": float(inv_loss.item()),
        }


class NovelDSimHashModule(RNDModule):
    """Fair Observation-Only NovelD using SimHash Episodic Memory (review R4.1).

    Computes episodic state visit counts strictly from raw normalized observations via
    random-hyperplane SimHash (Tang et al., NeurIPS 2017): h(s) = bitpack(sign(A * norm(s))).
    Because noise channels are part of obs, action-triggered white noise hashes to fresh
    buckets — providing an apples-to-apples comparison without oracle state abstraction!
    """

    name = "noveld_simhash"

    def __init__(self, cfg: MechanismConfig) -> None:
        super().__init__(cfg)
        n_bits = cfg.simhash_bits
        self.register_buffer("hash_proj", torch.randn((cfg.obs_dim, n_bits), dtype=torch.float32))
        self.register_buffer("bit_weights", (2 ** torch.arange(n_bits, dtype=torch.long)))
        self._table_size = 1 << n_bits
        self._ep_table: torch.Tensor | None = None

    @torch.no_grad()
    def compute_simhash_ep_counts(
        self, obs_seq: torch.Tensor, dones_seq: torch.Tensor
    ) -> torch.Tensor:
        """Compute per-step episodic SimHash counts over a (T, B, D) rollout tensor."""
        T, B, _ = obs_seq.shape
        if self._ep_table is None or self._ep_table.shape[0] != B or self._ep_table.device != obs_seq.device:
            self._ep_table = torch.zeros((B, self._table_size), dtype=torch.int32, device=obs_seq.device)
        batch_idx = torch.arange(B, device=obs_seq.device)
        counts = torch.zeros((T, B), dtype=torch.int32, device=obs_seq.device)
        for t in range(T):
            norm_s = self.obs_rms.normalize(obs_seq[t])
            bits = (norm_s @ self.hash_proj > 0.0).long()
            bucket = (bits * self.bit_weights).sum(dim=-1)
            self._ep_table[batch_idx, bucket] += 1
            counts[t] = self._ep_table[batch_idx, bucket]
            if dones_seq[t].any():
                done_idx = torch.nonzero(dones_seq[t], as_tuple=False).squeeze(-1)
                self._ep_table[done_idx] = 0
        return counts

    @torch.no_grad()
    def compute_intrinsic_reward(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        next_obs: torch.Tensor,
        ep_visit_counts: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        nov_s = self.novelty(obs)
        nov_next = self.novelty(next_obs)
        diff = torch.clamp(nov_next - self.cfg.noveld_alpha * nov_s, min=0.0)
        if ep_visit_counts is not None:
            reward = diff * (ep_visit_counts == 1).float()
        else:
            reward = diff
        return reward, {
            "int_raw_mean": float(reward.mean().item()),
            "noveld_diff_mean": float(diff.mean().item()),
        }


class OracleCountModule(BaseCuriosityModule):
    """Explicit Oracle Upper-Bound Exploration Bonus: r_i = 1 / sqrt(N_ep(cell, has_key)) (R4.1)."""

    name = "oracle_count"

    @torch.no_grad()
    def compute_intrinsic_reward(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        next_obs: torch.Tensor,
        ep_visit_counts: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        if ep_visit_counts is None:
            reward = torch.ones(obs.shape[0], device=obs.device)
        else:
            reward = 1.0 / torch.sqrt(ep_visit_counts.float().clamp_min(1.0))
        return reward, {"int_raw_mean": float(reward.mean().item())}

    def update(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        next_obs: torch.Tensor,
    ) -> dict[str, float]:
        return {"curiosity_loss": 0.0}


class EnsembleDisagreementModule(BaseCuriosityModule):
    """Deep Ensemble Disagreement / Epistemic Variance (Pathak et al. 2019; PGIS BAICS_16.pdf).

    Approximates Bayesian Epistemic Information Gain via ensemble predictive variance
    r_i(s, a, s') = Var_k(f_{theta_k}(s, a)) across K independently initialized forward models.
    """

    name = "ensemble_disagreement"

    def __init__(self, cfg: MechanismConfig) -> None:
        super().__init__(cfg)
        self.obs_rms = RunningMeanStd((cfg.obs_dim,))
        self.models = nn.ModuleList(
            [
                _mlp(cfg.obs_dim + cfg.num_actions, cfg.hidden_dim, cfg.obs_dim, depth=2)
                for _ in range(cfg.ensemble_size)
            ]
        )
        self.opt = torch.optim.Adam(self.models.parameters(), lr=cfg.lr)

    @torch.no_grad()
    def compute_intrinsic_reward(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        next_obs: torch.Tensor,
        ep_visit_counts: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        norm_s = self.obs_rms.normalize(obs)
        a_oh = F.one_hot(actions.long(), num_classes=self.cfg.num_actions).float()
        inp = torch.cat([norm_s, a_oh], dim=-1)
        preds = torch.stack([m(inp) for m in self.models], dim=0)  # (K, B, D)
        var = preds.var(dim=0, unbiased=False).mean(dim=-1)  # (B,)
        return var, {"int_raw_mean": float(var.mean().item())}

    def update(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        next_obs: torch.Tensor,
    ) -> dict[str, float]:
        self.obs_rms.update(obs)
        norm_s = self.obs_rms.normalize(obs)
        norm_next = self.obs_rms.normalize(next_obs)
        a_oh = F.one_hot(actions.long(), num_classes=self.cfg.num_actions).float()
        inp = torch.cat([norm_s, a_oh], dim=-1)

        total_loss = torch.tensor(0.0, device=obs.device)
        B = obs.shape[0]
        for m in self.models:
            # Bagging/bootstrap Bernoulli(0.8) mask maintains epistemic diversity across ensemble
            mask = (torch.rand(B, device=obs.device) < 0.8).float()
            if mask.sum() < 1.0:
                mask = torch.ones(B, device=obs.device)
            pred = m(inp)
            per_sample = (pred - norm_next).pow(2).mean(dim=-1)
            total_loss = total_loss + (per_sample * mask).sum() / mask.sum()
        loss = total_loss / float(len(self.models))
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.models.parameters(), 5.0)
        self.opt.step()
        return {"curiosity_loss": float(loss.item())}


class GammaProgressModule(BaseCuriosityModule):
    """Active World Model Learning with gamma-Progress (BAICS_16.pdf, PGIS mech_learning_progress_gamma).

    r_LP(x_t) = L(theta_old, x_t) - L(theta_new, x_t), with EMA shadow
    theta_old <- gamma * theta_old + (1 - gamma) * theta_new.
    Enforces strict pre-update scoring (unless violate_pre_update_order=True for ablation).
    """

    name = "gamma_progress"

    def __init__(self, cfg: MechanismConfig) -> None:
        super().__init__(cfg)
        self.obs_rms = RunningMeanStd((cfg.obs_dim,))
        self.model_new = _mlp(cfg.obs_dim + cfg.num_actions, cfg.hidden_dim, cfg.obs_dim, depth=2)
        self.model_old = copy.deepcopy(self.model_new)
        for p in self.model_old.parameters():
            p.requires_grad_(False)
        self.opt = torch.optim.Adam(self.model_new.parameters(), lr=cfg.lr)

    def _per_sample_loss(
        self, model: nn.Module, norm_s: torch.Tensor, a_oh: torch.Tensor, norm_next: torch.Tensor
    ) -> torch.Tensor:
        pred = model(torch.cat([norm_s, a_oh], dim=-1))
        return (pred - norm_next).pow(2).mean(dim=-1)

    @torch.no_grad()
    def compute_intrinsic_reward(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        next_obs: torch.Tensor,
        ep_visit_counts: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        norm_s = self.obs_rms.normalize(obs)
        norm_next = self.obs_rms.normalize(next_obs)
        a_oh = F.one_hot(actions.long(), num_classes=self.cfg.num_actions).float()

        loss_old = self._per_sample_loss(self.model_old, norm_s, a_oh, norm_next)
        loss_new = self._per_sample_loss(self.model_new, norm_s, a_oh, norm_next)
        raw_lp = loss_old - loss_new
        # Preserve signed r_LP in R per PGIS mech_learning_progress_gamma & srel_7b79a84091cd750e:
        # sample-wise clamp(min=0) injects half-normal positive white-noise bias (red-team C1).
        reward = torch.clamp(raw_lp, min=0.0) if self.cfg.clamp_lp_nonnegative else raw_lp
        return reward, {
            "int_raw_mean": float(reward.mean().item()),
            "signed_lp_mean": float(raw_lp.mean().item()),
            "loss_new_mean": float(loss_new.mean().item()),
            "loss_old_mean": float(loss_old.mean().item()),
        }

    def update(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        next_obs: torch.Tensor,
    ) -> dict[str, float]:
        self.obs_rms.update(obs)
        norm_s = self.obs_rms.normalize(obs)
        norm_next = self.obs_rms.normalize(next_obs)
        a_oh = F.one_hot(actions.long(), num_classes=self.cfg.num_actions).float()

        # First decay shadow toward current theta_new BEFORE stepping theta_new,
        # so theta_old tracks the trailing EMA trajectory cleanly.
        with torch.no_grad():
            g = self.cfg.ema_gamma
            for p_old, p_new in zip(self.model_old.parameters(), self.model_new.parameters()):
                p_old.mul_(g).add_(p_new, alpha=1.0 - g)

        loss = self._per_sample_loss(self.model_new, norm_s, a_oh, norm_next).mean()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.model_new.parameters(), 5.0)
        self.opt.step()
        return {"curiosity_loss": float(loss.item())}


class HindsightCuriosityModule(BaseCuriosityModule):
    """Beta-VAE Hindsight Bottleneck Proxy (approximate proxy to Jarrett et al., paper:0bf040eca1).

    NOTE (review R2.9–R2.11): Uses a standard Gaussian prior D_KL(q_psi(z|s,a,s') || N(0,I))
    normalized per latent dimension (mean over z_dim, matching per-obs-dim mean MSE) rather
    than Jarrett et al.'s contrastive InfoNCE mutual-information invariance critic I(Z; S, A).
    """

    name = "hindsight_bvae_proxy"

    def __init__(self, cfg: MechanismConfig) -> None:
        super().__init__(cfg)
        self.obs_rms = RunningMeanStd((cfg.obs_dim,))
        z_dim = cfg.hindsight_latent_dim
        self.hindsight_enc = _mlp(
            cfg.obs_dim * 2 + cfg.num_actions, cfg.hidden_dim, z_dim * 2, depth=2
        )
        self.predictor = _mlp(
            cfg.obs_dim + cfg.num_actions + z_dim, cfg.hidden_dim, cfg.obs_dim, depth=2
        )
        self.opt = torch.optim.Adam(self.parameters(), lr=cfg.lr)

    def _encode_hindsight(
        self, norm_s: torch.Tensor, a_oh: torch.Tensor, norm_next: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.hindsight_enc(torch.cat([norm_s, a_oh, norm_next], dim=-1))
        mu, logvar = h.chunk(2, dim=-1)
        logvar = torch.clamp(logvar, -6.0, 2.0)
        return mu, logvar

    @torch.no_grad()
    def compute_intrinsic_reward(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        next_obs: torch.Tensor,
        ep_visit_counts: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        norm_s = self.obs_rms.normalize(obs)
        norm_next = self.obs_rms.normalize(next_obs)
        a_oh = F.one_hot(actions.long(), num_classes=self.cfg.num_actions).float()

        mu, logvar = self._encode_hindsight(norm_s, a_oh, norm_next)
        std = torch.exp(0.5 * logvar)
        z = mu + std * torch.randn_like(std)
        pred_hindsight = self.predictor(torch.cat([norm_s, a_oh, z], dim=-1))
        rec_err = (pred_hindsight - norm_next).pow(2).mean(dim=-1)
        # Consistent per-dim mean KL matching per-dim mean MSE (review R2.11)
        kl = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).mean(dim=-1)
        reward = (
            rec_err + self.cfg.hindsight_beta_kl * kl
            if self.cfg.hindsight_reward_include_kl
            else rec_err
        )
        return reward, {
            "int_raw_mean": float(reward.mean().item()),
            "hindsight_rec_mean": float(rec_err.mean().item()),
            "hindsight_kl_mean": float(kl.mean().item()),
        }

    def update(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        next_obs: torch.Tensor,
    ) -> dict[str, float]:
        self.obs_rms.update(obs)
        norm_s = self.obs_rms.normalize(obs)
        norm_next = self.obs_rms.normalize(next_obs)
        a_oh = F.one_hot(actions.long(), num_classes=self.cfg.num_actions).float()

        mu, logvar = self._encode_hindsight(norm_s, a_oh, norm_next)
        std = torch.exp(0.5 * logvar)
        z = mu + std * torch.randn_like(std)
        pred = self.predictor(torch.cat([norm_s, a_oh, z], dim=-1))
        rec_loss = (pred - norm_next).pow(2).mean(dim=-1).mean()
        kl_loss = (-0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).mean(dim=-1)).mean()
        loss = rec_loss + self.cfg.hindsight_beta_kl * kl_loss

        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.parameters(), 5.0)
        self.opt.step()
        return {
            "curiosity_loss": float(loss.item()),
            "hindsight_rec_loss": float(rec_loss.item()),
            "hindsight_kl_loss": float(kl_loss.item()),
        }


class VariationalEmpowermentModule(BaseCuriosityModule):
    """Variational Empowerment (Mohamed & Rezende, PGIS mech_variational_empowerment).

    Maximizes Barber-Agakov lower bound on action-state channel capacity:
      E_phi(s_t) = E[log q_phi(a_t | s_{t+1}, s_t) - log p_omega(a_t | s_t)] <= I(A; S' | s_t).
    """

    name = "variational_empowerment"

    def __init__(self, cfg: MechanismConfig) -> None:
        super().__init__(cfg)
        self.obs_rms = RunningMeanStd((cfg.obs_dim,))
        self.inverse_q = _mlp(cfg.obs_dim * 2, cfg.hidden_dim, cfg.num_actions, depth=2)
        self.prior_p = _mlp(cfg.obs_dim, cfg.hidden_dim, cfg.num_actions, depth=2)
        self.opt = torch.optim.Adam(self.parameters(), lr=cfg.lr)

    @torch.no_grad()
    def compute_empowerment_raw(
        self, obs: torch.Tensor, actions: torch.Tensor, next_obs: torch.Tensor
    ) -> torch.Tensor:
        norm_s = self.obs_rms.normalize(obs)
        norm_next = self.obs_rms.normalize(next_obs)
        log_q = F.log_softmax(self.inverse_q(torch.cat([norm_s, norm_next], dim=-1)), dim=-1)
        log_p = F.log_softmax(self.prior_p(norm_s), dim=-1)
        idx = actions.long().unsqueeze(-1)
        return (log_q.gather(-1, idx) - log_p.gather(-1, idx)).squeeze(-1)

    @torch.no_grad()
    def compute_intrinsic_reward(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        next_obs: torch.Tensor,
        ep_visit_counts: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        # Use signed Barber-Agakov pointwise MI so passive uncontrollable channels have E[r]=0
        # without half-normal clamping bias (red-team H4).
        ba_raw = self.compute_empowerment_raw(obs, actions, next_obs)
        return ba_raw, {
            "int_raw_mean": float(ba_raw.mean().item()),
            "empowerment_ba_raw": float(ba_raw.mean().item()),
        }

    def update(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        next_obs: torch.Tensor,
    ) -> dict[str, float]:
        self.obs_rms.update(obs)
        norm_s = self.obs_rms.normalize(obs)
        norm_next = self.obs_rms.normalize(next_obs)

        q_logits = self.inverse_q(torch.cat([norm_s, norm_next], dim=-1))
        p_logits = self.prior_p(norm_s)
        q_loss = F.cross_entropy(q_logits, actions.long())
        p_loss = F.cross_entropy(p_logits, actions.long())
        loss = q_loss + p_loss

        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.parameters(), 5.0)
        self.opt.step()
        return {
            "curiosity_loss": float(loss.item()),
            "emp_q_loss": float(q_loss.item()),
            "emp_p_loss": float(p_loss.item()),
        }


def fisher_rao_geodesic_distance(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Exact Fisher-Rao Riemannian geodesic distance on the categorical simplex Delta^(M-1).

    Review R2.1 fix: on the unit sphere in the positive orthant, BC = cos(theta) and
    ||sqrt(p) - sqrt(q)||_2 = 2 * sin(theta/2), so:
      d_FR(p, q) = 2 * arccos(BC) = 4 * arcsin(0.5 * ||sqrt(p) - sqrt(q)||_2) in [0, pi].
    Equals 0.0 identically at p == q, matches 2*arccos(BC) everywhere in the interior,
    and avoids arccos'(1) = -inf numerical blowup.
    """
    p_safe = torch.clamp(p, min=eps)
    q_safe = torch.clamp(q, min=eps)
    p_safe = p_safe / p_safe.sum(dim=-1, keepdim=True)
    q_safe = q_safe / q_safe.sum(dim=-1, keepdim=True)
    half_chord = 0.5 * torch.linalg.vector_norm(torch.sqrt(p_safe) - torch.sqrt(q_safe), dim=-1)
    return 4.0 * torch.asin(torch.clamp(half_chord, min=0.0, max=1.0 / math.sqrt(2.0)))


class GEHCModule(BaseCuriosityModule):
    """Geodesic-Empowerment Hindsight-Progress Curiosity (GEHC) — Empirical Composition Hypothesis.

    Composes four intrinsic-motivation primitives with explicit ablation switches:
      1. Adaptive-Capacity Hindsight Bottleneck (beta-VAE proxy to Jarrett et al., 2023):
         Dual-Lagrange beta_t targets per-dim KL rate C_target while 25% prior-zero dropout
         keeps z = 0 in-distribution so progress/shift can be scored without white-noise
         autoencoding drift.
      2. Dual-Timescale Signed gamma-Progress Shadow (Kim et al., 2020):
         Fast (gamma=0.96) & slow (gamma=0.995) EMA world shadows compute pre-update signed
         progress r_prog = min(L_fast - L_new, L_slow - L_new) in R (unclamped by default,
         clamp_lp_nonnegative=False; review R7-5.1). Under finite-step SGD on stationary noise,
         the signed term yields slightly negative/near-zero reward on TV transitions.
      3. Exact Bounded Fisher-Rao Geodesic Prototype Shift:
         d_FR(b_old, b_new) / pi in [0, 1] via 4*arcsin(0.5*||sqrt(p)-sqrt(q)||_2) == 2*acos(BC)
         over fixed orthogonal prototypes of prior-denoised (z=0) world predictions.
      4. Variational Empowerment Gate (Mohamed & Rezende, 2015):
         Modulates reward by g_t = 0.35 + 0.65 * sigma(E_phi(s_t)) using current-policy
         1-step Barber-Agakov MI. Note (review R7-5.2): on action-triggered TVs the distractor
         is action-coupled (controllable by construction), so g_t ranges narrowly (~0.81-0.90)
         and does NOT screen out controllable TVs.
    """

    name = "gehc"

    def __init__(self, cfg: MechanismConfig) -> None:
        super().__init__(cfg)
        self.obs_rms = RunningMeanStd((cfg.obs_dim,))
        z_dim = cfg.hindsight_latent_dim

        # 1. Hindsight variational bottleneck + EMA world-model shadows (review R2.3):
        #    hindsight_enc shields world_new gradients from aleatoric noise during training,
        #    while learning progress & Fisher-Rao belief shifts are scored at z = 0 (prior-
        #    denoised via prior_dropout) so white noise cannot be autoencoded into fake progress.
        self.hindsight_enc = _mlp(
            cfg.obs_dim * 2 + cfg.num_actions, cfg.hidden_dim, z_dim * 2, depth=2
        )
        pred_in = cfg.obs_dim + cfg.num_actions + (z_dim if cfg.gehc_use_hindsight else 0)
        self.world_new = _mlp(pred_in, cfg.hidden_dim, cfg.obs_dim, depth=2)
        self.world_fast = copy.deepcopy(self.world_new)
        self.world_slow = copy.deepcopy(self.world_new)
        for p in list(self.world_fast.parameters()) + list(self.world_slow.parameters()):
            p.requires_grad_(False)

        # Dual Lagrange multiplier log(beta) for target KL capacity control
        self.register_buffer(
            "log_beta", torch.tensor(math.log(max(cfg.hindsight_beta_kl, 1e-4)), dtype=torch.float32)
        )

        # 2. Fixed random projection defines stable discrete belief prototypes over denoised
        #    prior-predicted next states f_theta(s, a, z=0), so Fisher-Rao geodesic belief
        #    surprise measures epistemic shift of the predictable world model (vanishing on TV!).
        self.proto_assign = nn.Linear(cfg.obs_dim, cfg.gehc_num_prototypes, bias=False)
        nn.init.orthogonal_(self.proto_assign.weight)
        for p in self.proto_assign.parameters():
            p.requires_grad_(False)

        # 3. Variational Empowerment inverse decoder & action prior
        self.emp_inverse_q = _mlp(cfg.obs_dim * 2, cfg.hidden_dim, cfg.num_actions, depth=2)
        self.emp_prior_p = _mlp(cfg.obs_dim, cfg.hidden_dim, cfg.num_actions, depth=2)

        trainable_params = (
            list(self.hindsight_enc.parameters())
            + list(self.world_new.parameters())
            + list(self.emp_inverse_q.parameters())
            + list(self.emp_prior_p.parameters())
        )
        self.opt = torch.optim.Adam(trainable_params, lr=cfg.lr)

    def _encode_hindsight_with(
        self,
        enc: nn.Module,
        norm_s: torch.Tensor,
        a_oh: torch.Tensor,
        norm_next: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = enc(torch.cat([norm_s, a_oh, norm_next], dim=-1))
        mu, logvar = h.chunk(2, dim=-1)
        logvar = torch.clamp(logvar, -6.0, 2.0)
        return mu, logvar

    def _world_loss(
        self,
        model: nn.Module,
        norm_s: torch.Tensor,
        a_oh: torch.Tensor,
        z: torch.Tensor | None,
        norm_next: torch.Tensor,
    ) -> torch.Tensor:
        if z is not None:
            inp = torch.cat([norm_s, a_oh, z], dim=-1)
        else:
            inp = torch.cat([norm_s, a_oh], dim=-1)
        pred = model(inp)
        return (pred - norm_next).pow(2).mean(dim=-1)

    @torch.no_grad()
    def compute_intrinsic_reward(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        next_obs: torch.Tensor,
        ep_visit_counts: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        norm_s = self.obs_rms.normalize(obs)
        norm_next = self.obs_rms.normalize(next_obs)
        a_oh = F.one_hot(actions.long(), num_classes=self.cfg.num_actions).float()

        # Evaluate learning progress on the PRIOR-DENOISED forward prediction z = 0 (review R2.3):
        # Scoring f(s, a, z_hindsight) allows the hindsight autoencoder to make genuine progress
        # learning the identity map on pure white noise (+0.36 bias caught by test R5.11!).
        # Evaluating progress at z = 0 (trained in-distribution via prior dropout) prevents
        # white-noise autoencoding drift (verified analytically in the linear model in Check 1
        # and empirically on MLPs via white-noise tests) while hindsight z still shields
        # world-model training gradients from aleatoric noise.
        if self.cfg.gehc_use_hindsight:
            mu_n, lv_n = self._encode_hindsight_with(self.hindsight_enc, norm_s, a_oh, norm_next)
            kl_new = -0.5 * (1.0 + lv_n - mu_n.pow(2) - lv_n.exp()).mean(dim=-1)
            z_zero: torch.Tensor | None = torch.zeros(
                (obs.shape[0], self.cfg.hindsight_latent_dim), device=obs.device
            )
        else:
            kl_new = torch.zeros(obs.shape[0], device=obs.device)
            z_zero = None

        beta_cur = self.log_beta.exp().detach()
        loss_new = self._world_loss(self.world_new, norm_s, a_oh, z_zero, norm_next)

        mode = self.cfg.gehc_progress_mode
        if mode in ("dual_gamma", "single_gamma"):
            loss_fast = self._world_loss(self.world_fast, norm_s, a_oh, z_zero, norm_next)
            delta_fast = loss_fast - loss_new
            if mode == "dual_gamma":
                loss_slow = self._world_loss(self.world_slow, norm_s, a_oh, z_zero, norm_next)
                delta_slow = loss_slow - loss_new
                raw_prog = torch.minimum(delta_fast, delta_slow)
            else:
                raw_prog = delta_fast
            prog_term = torch.clamp(raw_prog, min=0.0) if self.cfg.clamp_lp_nonnegative else raw_prog
        elif mode == "raw_error":
            raw_prog = loss_new
            prog_term = loss_new
        elif mode == "none":
            raw_prog = torch.zeros(obs.shape[0], device=obs.device)
            prog_term = raw_prog
        else:
            raise ValueError(f"Unknown gehc_progress_mode: {mode!r}")

        # Exact Fisher-Rao geodesic prototype-shift surrogate d_FR / pi in [0, 1] (review R2.1, H3).
        if self.cfg.gehc_use_geodesic:
            inp_prior = (
                torch.cat([norm_s, a_oh, z_zero], dim=-1)
                if z_zero is not None
                else torch.cat([norm_s, a_oh], dim=-1)
            )
            pred_new_prior = self.world_new(inp_prior)
            pred_fast_prior = self.world_fast(inp_prior)
            b_new = F.softmax(self.proto_assign(pred_new_prior) * 2.0, dim=-1)
            b_fast = F.softmax(self.proto_assign(pred_fast_prior) * 2.0, dim=-1)
            d_fr = fisher_rao_geodesic_distance(b_fast, b_new)
            if mode == "dual_gamma":
                pred_slow_prior = self.world_slow(inp_prior)
                b_slow = F.softmax(self.proto_assign(pred_slow_prior) * 2.0, dim=-1)
                d_fr = torch.minimum(d_fr, fisher_rao_geodesic_distance(b_slow, b_new))
            geo_term = d_fr / math.pi
        else:
            d_fr = torch.zeros(obs.shape[0], device=obs.device)
            geo_term = d_fr

        # Variational Empowerment competence gate in [0.35, 1.0]
        if self.cfg.gehc_use_empowerment_gate:
            log_q = F.log_softmax(
                self.emp_inverse_q(torch.cat([norm_s, norm_next], dim=-1)), dim=-1
            )
            log_p = F.log_softmax(self.emp_prior_p(norm_s), dim=-1)
            idx = actions.long().unsqueeze(-1)
            emp_ba = (log_q.gather(-1, idx) - log_p.gather(-1, idx)).squeeze(-1)
            gate = 0.35 + 0.65 * torch.sigmoid(emp_ba)
        else:
            emp_ba = torch.zeros(obs.shape[0], device=obs.device)
            gate = torch.ones(obs.shape[0], device=obs.device)

        reward = gate * (prog_term + self.cfg.gehc_geodesic_weight * geo_term)
        return reward, {
            "int_raw_mean": float(reward.mean().item()),
            "gehc_prog_mean": float(prog_term.mean().item()),
            "gehc_raw_prog_mean": float(raw_prog.mean().item()),
            "gehc_fisher_rao_mean": float(d_fr.mean().item()),
            "gehc_emp_gate_mean": float(gate.mean().item()),
            "gehc_emp_ba_mean": float(emp_ba.mean().item()),
            "gehc_kl_mean": float(kl_new.mean().item()),
            "gehc_beta": float(beta_cur.item()),
        }

    def update(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        next_obs: torch.Tensor,
    ) -> dict[str, float]:
        self.obs_rms.update(obs)
        norm_s = self.obs_rms.normalize(obs)
        norm_next = self.obs_rms.normalize(next_obs)
        a_oh = F.one_hot(actions.long(), num_classes=self.cfg.num_actions).float()

        # Update EMA world-model shadows BEFORE stepping new weights
        with torch.no_grad():
            gf = self.cfg.gehc_gamma_fast
            gs = self.cfg.gehc_gamma_slow
            for p_f, p_s, p_n in zip(
                self.world_fast.parameters(),
                self.world_slow.parameters(),
                self.world_new.parameters(),
            ):
                p_f.mul_(gf).add_(p_n, alpha=1.0 - gf)
                p_s.mul_(gs).add_(p_n, alpha=1.0 - gs)

        # 1. Hindsight-conditioned world model ELBO with prior-zero dropout
        if self.cfg.gehc_use_hindsight:
            mu, logvar = self._encode_hindsight_with(self.hindsight_enc, norm_s, a_oh, norm_next)
            std = torch.exp(0.5 * logvar)
            z = mu + std * torch.randn_like(std)
            if self.cfg.gehc_prior_dropout > 0.0:
                keep_mask = (
                    torch.rand((obs.shape[0], 1), device=obs.device) >= self.cfg.gehc_prior_dropout
                ).float()
                z = z * keep_mask
            rec_loss = self._world_loss(self.world_new, norm_s, a_oh, z, norm_next).mean()
            kl_loss = (-0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).mean(dim=-1)).mean()
            beta = self.log_beta.exp().detach()
            world_loss = rec_loss + beta * kl_loss
        else:
            rec_loss = self._world_loss(self.world_new, norm_s, a_oh, None, norm_next).mean()
            kl_loss = torch.tensor(0.0, device=obs.device)
            world_loss = rec_loss

        # 2. Empowerment inverse decoder & prior loss
        if self.cfg.gehc_use_empowerment_gate:
            q_logits = self.emp_inverse_q(torch.cat([norm_s, norm_next], dim=-1))
            p_logits = self.emp_prior_p(norm_s)
            emp_loss = F.cross_entropy(q_logits, actions.long()) + F.cross_entropy(
                p_logits, actions.long()
            )
        else:
            emp_loss = torch.tensor(0.0, device=obs.device)

        total_loss = world_loss + 0.5 * emp_loss
        self.opt.zero_grad(set_to_none=True)
        total_loss.backward()
        nn.utils.clip_grad_norm_(self.parameters(), 5.0)
        self.opt.step()

        # Dual ascent on log(beta) to maintain target per-dim KL rate C_target
        if self.cfg.gehc_use_hindsight:
            with torch.no_grad():
                kl_err = kl_loss.detach() - self.cfg.gehc_target_kl
                self.log_beta.add_(self.cfg.gehc_kl_dual_lr * kl_err)
                self.log_beta.clamp_(math.log(0.001), math.log(1.0))

        return {
            "curiosity_loss": float(total_loss.item()),
            "gehc_rec_loss": float(rec_loss.item()),
            "gehc_kl_loss": float(kl_loss.item()),
            "gehc_emp_loss": float(emp_loss.item()),
            "gehc_beta": float(self.log_beta.exp().item()),
        }


class ShuffledGEHCGeoModule(GEHCModule):
    """Distribution-matched shuffled control for GEHC geodesic shift (review R3-5.1).

    Computes the exact GEHC geodesic-only reward (gehc_progress_mode='none'), then randomly
    permutes it across the batch each rollout — preserving exact reward magnitude, variance,
    and intrinsic value-loss pressure while destroying state-transition dependence.
    """

    name = "shuffled_gehc_geo"

    def __init__(self, cfg: MechanismConfig) -> None:
        c = copy.copy(cfg)
        c.gehc_progress_mode = "none"
        super().__init__(c)

    @torch.no_grad()
    def compute_intrinsic_reward(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        next_obs: torch.Tensor,
        ep_visit_counts: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        reward, diag = super().compute_intrinsic_reward(obs, actions, next_obs, ep_visit_counts)
        perm = torch.randperm(reward.shape[0], device=reward.device)
        return reward[perm], diag


def build_curiosity_module(
    method: str, cfg: MechanismConfig | None = None, **overrides: Any
) -> BaseCuriosityModule:
    """Factory creating any of the PGIS-grounded curiosity engines or ablations."""
    c = cfg if cfg is not None else MechanismConfig()
    if overrides:
        c = copy.copy(c)
        for k, v in overrides.items():
            setattr(c, k, v)

    registry: dict[str, type[BaseCuriosityModule]] = {
        "no_curiosity": NoCuriosityModule,
        "constant_bonus": ConstantBonusModule,
        "shuffled_gehc_geo": ShuffledGEHCGeoModule,
        "icm": ICMModule,
        "rnd": RNDModule,
        "noveld": NovelDModule,
        "noveld_oracle": NovelDModule,
        "noveld_simhash": NovelDSimHashModule,
        "noveld_learned_hash": NovelDLearnedHashModule,
        "oracle_count": OracleCountModule,
        "ensemble_disagreement": EnsembleDisagreementModule,
        "gamma_progress": GammaProgressModule,
        "hindsight_curiosity": HindsightCuriosityModule,
        "hindsight_bvae_proxy": HindsightCuriosityModule,
        "variational_empowerment": VariationalEmpowermentModule,
        "gehc": GEHCModule,
    }
    if method not in registry:
        raise ValueError(f"Unknown curiosity method {method!r}; expected one of {list(registry)}")
    return registry[method](c)
