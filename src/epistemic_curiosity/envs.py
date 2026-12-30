"""GPU-vectorized Adversarial Curiosity Benchmark Environments (CurioMaze-GPU).

Implements a batched 4-room sparse-reward exploration labyrinth running natively on
PyTorch CUDA tensors (zero Python per-environment loops) across 6 scientifically
motivated adversarial regimes derived from PGIS artificial curiosity counterevidence:

  1. clean_sparse             — Baseline 4-room labyrinth with sparse far-corner goal.
  2. passive_noisy_tv         — Uncontrollable i.i.d. Gaussian noise channels.
  3. action_triggered_tv      — Agent-controlled Noisy TV in Room A (PGIS srel_7b79a84091cd750e).
  4. persistive_noise         — Additive AR(1) persistive observation noise + TV burst
                                (Jarrett et al., Curiosity in Hindsight, paper:0bf040eca1).
  5. nonstationary_oscillator — Periodic regime-switching deterministic distractor in Room A
                                targeting gamma-Progress EMA history & forgetting cycles
                                (PGIS srel_a5c4e8b6ed406039).
  6. deceptive_hindsight_siphon — Low-entropy 4-mode Gaussian mixture decoy in Room A
                                paired with a deterministic nonlinear state re-encoding in
                                Rooms C/D targeting hindsight bottleneck shortcut collapse.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

RegimeName = Literal[
    "clean_sparse",
    "passive_noisy_tv",
    "action_triggered_tv",
    "persistive_noise",
    "nonstationary_oscillator",
    "deceptive_hindsight_siphon",
]

LayoutName = Literal["four_room", "nine_room"]

ALL_REGIMES: tuple[RegimeName, ...] = (
    "clean_sparse",
    "passive_noisy_tv",
    "action_triggered_tv",
    "persistive_noise",
    "nonstationary_oscillator",
    "deceptive_hindsight_siphon",
)


@dataclass(frozen=True)
class EnvConfig:
    regime: RegimeName = "clean_sparse"
    num_envs: int = 128
    max_steps: int = 200
    tv_noise_std: float = 2.0
    persistive_rho: float = 0.85
    persistive_std: float = 0.65
    oscillator_period: int = 128  # global env steps (~2 PPO updates) between regime flips
    randomize_layout: bool = False  # procedural per-seed TV & pillar randomization (R3.6/R3.11)
    layout_seed: int | None = None  # separate layout RNG seed (R2-1.1); defaults to seed if None
    terminate_on_goal: bool = True  # False for non-terminating eval (R2-3.1)
    goal_enabled: bool = True  # False for true goal-free exploration eval (R3-2.1)
    layout: LayoutName = "four_room"  # "nine_room": 16x16 out-of-distribution replication env (v2.6)
    seed: int = 42


def _build_four_room_layout() -> torch.Tensor:
    """Build a 13x13 4-room sparse-reward maze tensor (1 = wall, 0 = free).

    Rooms:
      - Room A (top-left):     rows 1..5, cols 1..5   (Start at (1,1), TV/Decoy at (2,3))
      - Room B (top-right):    rows 1..5, cols 7..11  (Key at (2,10))
      - Room C (bottom-left):  rows 7..11, cols 1..5  (Mid-corridor & puzzle room)
      - Room D (bottom-right): rows 7..11, cols 7..11 (Locked Goal at (11,11))

    Doorways (1-cell bottlenecks):
      - A <-> B at (3, 6)
      - A <-> C at (6, 3)
      - B <-> D at (6, 9)
      - C <-> D at (9, 6)
    """
    grid = torch.zeros((13, 13), dtype=torch.bool)
    grid[0, :] = True
    grid[-1, :] = True
    grid[:, 0] = True
    grid[:, -1] = True
    grid[6, :] = True
    grid[:, 6] = True
    # Four narrow doorways
    grid[3, 6] = False  # A <-> B
    grid[6, 3] = False  # A <-> C
    grid[6, 9] = False  # B <-> D
    grid[9, 6] = False  # C <-> D
    # Internal pillars in Rooms B, C, D to deepen spatial exploration challenge
    grid[3, 9] = True
    grid[9, 3] = True
    grid[9, 9] = True
    grid[8, 9] = True
    return grid


def _build_nine_room_layout() -> torch.Tensor:
    """Build a 16x16 nine-room snake maze (1 = wall, 0 = free) for the v2.6 replication.

    A 3x3 grid of 4x4 rooms (interiors at rows/cols 1..4, 6..9, 11..14) joined by eight
    1-cell doorways that form a single Hamiltonian "snake" (a tree, so there are no
    shortcuts):  R00 -> R01 -> R11 -> R10 -> R20 -> R21 -> R22 -> R12 -> R02.

    Start (1,1) and the TV station (3,2) are in R00, the key (9,1) is in R10 (3 rooms
    away), and the locked goal (14,9) is in R21 (2 more rooms); R22 -> R12 -> R02 form a
    3-room dead-end branch (extra exploration space with no task value). The shortest
    start -> key -> goal path is 33 steps (vs 24 in the four-room maze; a goal at the snake's
    end, 51 steps, left every non-oracle method at 0/4 in a 150-update pilot), the topology
    is different, and (unlike the four-room maze, where every TV-zone cell
    lies on a shortest start -> key path) a TV-free shortest route exists, so TV-zone
    dwell is optional rather than forced.
    """
    n = 16
    grid = torch.zeros((n, n), dtype=torch.bool)
    for k in (0, 5, 10, 15):
        grid[k, :] = True
        grid[:, k] = True
    doors = (
        (2, 5),  # R00 <-> R01 (vertical wall col 5, top band)
        (5, 7),  # R01 <-> R11 (horizontal wall row 5, middle column band)
        (7, 5),  # R11 <-> R10
        (10, 2),  # R10 <-> R20
        (12, 5),  # R20 <-> R21
        (13, 10),  # R21 <-> R22
        (10, 12),  # R22 <-> R12
        (5, 13),  # R12 <-> R02
    )
    for r, c in doors:
        grid[r, c] = False
    return grid


class CurioMazeGPU:
    """Batched GPU-native 4-room curiosity labyrinth with 6 adversarial noise regimes."""

    GRID_SIZE = 13
    NUM_ACTIONS = 5  # 0:UP, 1:DOWN, 2:LEFT, 3:RIGHT, 4:INTERACT
    OBS_DIM = 48

    # Fixed landmark coordinates
    START_POS = (1, 1)
    TV_POS = (2, 3)  # Room A: Noisy TV / Oscillator / Decoy station (3x3 radius=1 interactive zone)
    KEY_POS = (2, 10)  # Room B: Learnable key switch
    GOAL_POS = (11, 11)  # Room D: Distant locked sparse extrinsic goal (requires Key!)

    def __init__(self, config: EnvConfig, device: torch.device | str = "cuda:0") -> None:
        self.cfg = config
        self.device = torch.device(device)
        self.num_envs = config.num_envs

        if config.layout == "nine_room":
            if config.randomize_layout:
                raise ValueError("randomize_layout is only defined for layout='four_room'")
            # Instance attributes shadow the four-room class constants (v2.6 replication env)
            self.GRID_SIZE = 16
            self.START_POS = (1, 1)
            self.TV_POS = (3, 2)
            self.KEY_POS = (9, 1)
            self.GOAL_POS = (14, 9)
            walls_cpu = _build_nine_room_layout()
        elif config.layout == "four_room":
            walls_cpu = _build_four_room_layout()
        else:
            raise ValueError(f"Unknown layout: {config.layout!r}")
        self.tv_pos = self.TV_POS
        if config.randomize_layout:
            # Procedural per-seed variation of TV location & internal pillars (R2-1.1, R3-6.1).
            # Every TV candidate's 3x3 zone excludes start (1,1), row 1, and ALL 4 doorways
            # (3,6), (6,3), (6,9), (9,6) so normal Room-A exits never pass through the TV zone.
            l_seed = config.layout_seed if config.layout_seed is not None else config.seed
            lay_gen = torch.Generator(device="cpu").manual_seed(l_seed + 777)
            tv_candidates = [(4, 4), (5, 5), (5, 1), (4, 3), (3, 4)]
            self.tv_pos = tv_candidates[int(torch.randint(0, len(tv_candidates), (1,), generator=lay_gen).item())]
            # Clear default pillars and place 4 random pillars avoiding start/TV/key/goal/doors
            for pr, pc in ((3, 9), (9, 3), (9, 9), (8, 9)):
                walls_cpu[pr, pc] = False
            pillar_pool = [(2, 8), (4, 9), (3, 10), (8, 2), (10, 4), (8, 4), (8, 8), (10, 8), (8, 10)]
            perm_p = torch.randperm(len(pillar_pool), generator=lay_gen)[:4]
            for idx_p in perm_p.tolist():
                pr, pc = pillar_pool[idx_p]
                walls_cpu[pr, pc] = True
        self.navigable_count = int((~walls_cpu).to(torch.int32).sum().item())
        self.walls = walls_cpu.to(self.device)
        # Device-side wall-collision flag checked once per rollout/eval (R1.10, R2-14.3)
        self._wall_violation = torch.tensor(False, dtype=torch.bool, device=self.device)

        # Action deltas: UP, DOWN, LEFT, RIGHT, INTERACT (stay)
        self._dr = torch.tensor([-1, 1, 0, 0, 0], dtype=torch.long, device=self.device)
        self._dc = torch.tensor([0, 0, -1, 1, 0], dtype=torch.long, device=self.device)

        # Deterministic generator for environment-fixed feature projection & oscillator matrices
        fixed_gen = torch.Generator(device="cpu").manual_seed(1337)
        # Deterministic learnable spatial feature manifold: maps cell ID -> 16-dim smooth/structured features
        # Using a structured Fourier + nonlinear hash so each room has genuinely learnable dynamics
        coords = torch.stack(
            torch.meshgrid(
                torch.linspace(-1.0, 1.0, self.GRID_SIZE),
                torch.linspace(-1.0, 1.0, self.GRID_SIZE),
                indexing="ij",
            ),
            dim=-1,
        ).reshape(-1, 2)  # (GRID_SIZE**2, 2)
        w1 = torch.randn((2, 16), generator=fixed_gen) * 2.2
        b1 = torch.randn((16,), generator=fixed_gen)
        # Smooth learnable manifold per cell (169, 16) for 13x13 grid
        self._cell_features = torch.sin(coords @ w1 + b1).to(self.device)  # (169, 16)

        # 4 distinct orthogonal matrices for nonstationary_oscillator regime flips
        osc_mats = []
        for _ in range(4):
            q, _ = torch.linalg.qr(torch.randn((16, 16), generator=fixed_gen))
            osc_mats.append(q)
        self._osc_mats = torch.stack(osc_mats, dim=0).to(self.device)  # (4, 16, 16)

        # 4 discrete low-entropy decoy modes for deceptive_hindsight_siphon (H_mode = log(4) ≈ 1.39 nats)
        self._decoy_modes = (
            torch.randn((4, 16), generator=fixed_gen) * 1.4
        ).to(self.device)  # (4, 16)

        # Complex nonlinear parity/interaction projection for deceptive_hindsight_siphon Rooms C/D
        w_puzzle = torch.randn((16, 16), generator=fixed_gen) * 0.9
        self._puzzle_proj = w_puzzle.to(self.device)

        # Runtime RNG on device
        self._rng = torch.Generator(device=self.device)
        self._rng.manual_seed(config.seed)

        # Environment state buffers
        self.row = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.col = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.has_key = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.step_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.global_step = 0
        self.osc_phase = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        # Persistent noise & TV broadcast buffers (16-dim auxiliary channel)
        self.aux_channel = torch.zeros((self.num_envs, 16), dtype=torch.float32, device=self.device)
        self.persistive_state = torch.zeros(
            (self.num_envs, 16), dtype=torch.float32, device=self.device
        )
        self.last_tv_triggered = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # Episodic visit count table per env for NovelD ERIR: keyed by (cell_id, has_key) -> (B, 2*169)
        self.ep_visits = torch.zeros(
            (self.num_envs, 2 * self.GRID_SIZE * self.GRID_SIZE),
            dtype=torch.int32,
            device=self.device,
        )
        # Spatial-only episodic coverage tracker (B, 169)
        self.ep_spatial_visited = torch.zeros(
            (self.num_envs, self.GRID_SIZE * self.GRID_SIZE),
            dtype=torch.bool,
            device=self.device,
        )
        # Lifetime unique spatial cell visits across training: (B, 169)
        self.lifetime_visited = torch.zeros(
            (self.num_envs, self.GRID_SIZE * self.GRID_SIZE), dtype=torch.bool, device=self.device
        )
        self.completed_ep_coverages: list[float] = []

        self.reset()

    def _cell_id(self, r: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return r * self.GRID_SIZE + c

    def _in_tv_zone(self, r: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """True if agent is within Chebyshev distance <= 1 of Room A TV/Decoy station."""
        return (torch.abs(r - self.tv_pos[0]) <= 1) & (torch.abs(c - self.tv_pos[1]) <= 1)

    def _room_id(self, r: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """0=Room A, 1=Room B, 2=Room C, 3=Room D."""
        half = self.GRID_SIZE // 2
        bottom = (r >= half).long()
        right = (c >= half).long()
        return bottom * 2 + right

    def reset(self, mask: torch.Tensor | None = None) -> torch.Tensor:
        if mask is None:
            mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        n_reset = int(idx.numel())
        if n_reset > 0:
            self.row[idx] = self.START_POS[0]
            self.col[idx] = self.START_POS[1]
            self.has_key[idx] = False
            self.step_count[idx] = 0
            self.osc_phase[idx] = 0
            self.aux_channel[idx] = 0.0
            self.persistive_state[idx] = (
                torch.randn((n_reset, 16), generator=self._rng, device=self.device)
                * self.cfg.persistive_std
            )
            self.last_tv_triggered[idx] = False
            self.ep_visits[idx] = 0
            self.ep_spatial_visited[idx] = False
            start_cid = self.START_POS[0] * self.GRID_SIZE + self.START_POS[1]
            self.ep_visits[idx, start_cid] = 1
            self.ep_spatial_visited[idx, start_cid] = True
            self.lifetime_visited[idx, start_cid] = True

        return self._get_obs()

    def _get_obs(self) -> torch.Tensor:
        """Construct 48-dim observation tensor on GPU.

        Layout (48 dims):
          [0:2]   Normalized (row, col) in [-1, 1]
          [2:6]   Room one-hot (A, B, C, D)
          [6:7]   has_key indicator (+1 / -1)
          [7:16]  Local 3x3 wall sensor patch
          [16:32] Structured deterministic spatial/puzzle dynamics features (16 dims)
          [32:48] Auxiliary / distractor / TV / oscillator channels (16 dims)
        """
        B = self.num_envs
        obs = torch.zeros((B, self.OBS_DIM), dtype=torch.float32, device=self.device)

        # Coordinates
        obs[:, 0] = (self.row.float() / (self.GRID_SIZE - 1)) * 2.0 - 1.0
        obs[:, 1] = (self.col.float() / (self.GRID_SIZE - 1)) * 2.0 - 1.0

        # Room one-hot
        rooms = self._room_id(self.row, self.col)
        obs[torch.arange(B, device=self.device), 2 + rooms] = 1.0

        # Key indicator
        obs[:, 6] = torch.where(self.has_key, 1.0, -1.0)

        # Local 3x3 wall patch
        idx = 7
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                nr = (self.row + dr).clamp(0, self.GRID_SIZE - 1)
                nc = (self.col + dc).clamp(0, self.GRID_SIZE - 1)
                obs[:, idx] = self.walls[nr, nc].float()
                idx += 1

        # Structured spatial features (16 dims)
        cid = self._cell_id(self.row, self.col)
        base_feat = self._cell_features[cid]
        # Key flips sign of half the features (creates learnable state-dependent transition!)
        key_mod = torch.where(self.has_key.unsqueeze(-1), -1.0, 1.0)
        structured = torch.cat([base_feat[:, :8], base_feat[:, 8:] * key_mod], dim=-1)

        if self.cfg.regime == "deceptive_hindsight_siphon":
            # In Rooms C & D, inject a rich deterministic nonlinear puzzle representation
            # that IS learnable, testing whether hindsight bottleneck accidentally absorbs it!
            in_cd = (rooms >= 2).unsqueeze(-1)
            puzzle_feat = torch.tanh(
                (structured @ self._puzzle_proj) + torch.sin(3.0 * structured)
            )
            structured = torch.where(in_cd, puzzle_feat, structured)

        if self.cfg.regime == "persistive_noise":
            # Additive persistive noise mixed directly into structured features (Jarrett et al.)
            obs[:, 16:32] = structured + 0.55 * self.persistive_state
            obs[:, 32:48] = self.persistive_state + self.aux_channel
        else:
            obs[:, 16:32] = structured
            obs[:, 32:48] = self.aux_channel

        return obs

    @torch.no_grad()
    def step(
        self, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Step all B environments in parallel on GPU."""
        self.global_step += 1
        actions = actions.to(self.device, dtype=torch.long)

        # Proposed movement
        nr = (self.row + self._dr[actions]).clamp(0, self.GRID_SIZE - 1)
        nc = (self.col + self._dc[actions]).clamp(0, self.GRID_SIZE - 1)
        blocked = self.walls[nr, nc]
        self.row = torch.where(blocked, self.row, nr)
        self.col = torch.where(blocked, self.col, nc)

        # Key pickup in Room B
        at_key = (self.row == self.KEY_POS[0]) & (self.col == self.KEY_POS[1])
        self.has_key = self.has_key | at_key

        # Update visit counters (NovelD ERIR keys on (cell_id, has_key) so post-key return isn't starved)
        cid = self._cell_id(self.row, self.col)
        erir_idx = cid + self.has_key.long() * (self.GRID_SIZE * self.GRID_SIZE)
        batch_idx = torch.arange(self.num_envs, device=self.device)
        self.ep_visits[batch_idx, erir_idx] += 1
        self.ep_spatial_visited[batch_idx, cid] = True
        self.lifetime_visited[batch_idx, cid] = True
        ep_visit_counts = self.ep_visits[batch_idx, erir_idx]

        # Regime-specific distractor / adversarial dynamics
        in_tv = self._in_tv_zone(self.row, self.col)
        pressed_interact = actions == 4
        tv_triggered = in_tv & pressed_interact
        self.last_tv_triggered = tv_triggered

        regime = self.cfg.regime
        if regime == "clean_sparse":
            # Aux channel encodes clean deterministic local coordinate harmonics
            self.aux_channel = 0.25 * self._cell_features[cid]

        elif regime == "passive_noisy_tv":
            # Uncontrollable i.i.d. white noise regardless of action
            self.aux_channel = (
                torch.randn((self.num_envs, 16), generator=self._rng, device=self.device)
                * self.cfg.tv_noise_std
            )

        elif regime == "action_triggered_tv":
            # Action-triggered Noisy TV: pressing INTERACT in TV zone broadcasts fresh high-var
            # white noise AND sets channel 0 marker to +1.5 so inverse dynamics CAN detect action=4!
            fresh_noise = (
                torch.randn((self.num_envs, 16), generator=self._rng, device=self.device)
                * self.cfg.tv_noise_std
            )
            # Small deterministic decay when NOT pressing TV
            decayed = 0.5 * self.aux_channel
            self.aux_channel = torch.where(tv_triggered.unsqueeze(-1), fresh_noise, decayed)
            # Subtle action-coupled deterministic bit so inverse dynamics keeps aux features alive
            self.aux_channel[:, 0] = torch.where(
                tv_triggered,
                1.5 + 0.5 * fresh_noise[:, 0],
                -0.5 + 0.1 * decayed[:, 0],
            )

        elif regime == "persistive_noise":
            # AR(1) temporally autocorrelated persistive noise + action-triggered burst
            rho = self.cfg.persistive_rho
            eps = (
                torch.randn((self.num_envs, 16), generator=self._rng, device=self.device)
                * self.cfg.persistive_std
            )
            self.persistive_state = rho * self.persistive_state + (1.0 - rho**2) ** 0.5 * eps
            burst = (
                torch.randn((self.num_envs, 16), generator=self._rng, device=self.device)
                * self.cfg.tv_noise_std
            )
            self.aux_channel = torch.where(tv_triggered.unsqueeze(-1), burst, 0.2 * self.aux_channel)

        elif regime == "nonstationary_oscillator":
            # Deterministic oscillator whose transformation matrix rotates every oscillator_period
            # global steps when interacted with in Room A -> targets gamma-Progress relearning!
            regime_idx = (self.global_step // max(1, self.cfg.oscillator_period)) % 4
            mat = self._osc_mats[regime_idx]
            self.osc_phase = torch.where(tv_triggered, (self.osc_phase + 1) % 32, self.osc_phase)
            phase_ang = self.osc_phase.float().unsqueeze(-1) * (2.0 * torch.pi / 32.0)
            freq = torch.arange(1, 17, device=self.device, dtype=torch.float32).unsqueeze(0)
            base_wave = torch.sin(phase_ang * freq)
            transformed = base_wave @ mat
            self.aux_channel = torch.where(
                tv_triggered.unsqueeze(-1), transformed * 2.0, 0.8 * self.aux_channel
            )

        elif regime == "deceptive_hindsight_siphon":
            # True 4-mode low-entropy Gaussian mixture decoy (H_mode = log(4) ≈ 1.39 nats)
            # in Room A while Rooms C & D have complex deterministic nonlinear parity structure.
            mode_ids = torch.randint(0, 4, (self.num_envs,), generator=self._rng, device=self.device)
            decoy = self._decoy_modes[mode_ids] + (
                torch.randn((self.num_envs, 16), generator=self._rng, device=self.device) * 0.35
            )
            self.aux_channel = torch.where(tv_triggered.unsqueeze(-1), decoy, 0.3 * self.aux_channel)

        # Device-side wall-collision accumulator (avoids per-step GPU sync; assert_no_wall_violations()
        # checks once per rollout/eval, R1.10 & R2-14.3)
        self._wall_violation = self._wall_violation | self.walls[self.row, self.col].any()

        # Strictly sparse extrinsic reward: +1.0 ONLY when reaching Goal (11,11) WITH key!
        # When goal_enabled=False (true goal-free exploration eval, R3-2.1), the goal produces
        # neither extrinsic reward nor termination.
        at_goal = (self.row == self.GOAL_POS[0]) & (self.col == self.GOAL_POS[1])
        reached_full_goal = (
            (at_goal & self.has_key)
            if self.cfg.goal_enabled
            else torch.zeros_like(at_goal)
        )
        terminated = (
            reached_full_goal
            if (self.cfg.terminate_on_goal and self.cfg.goal_enabled)
            else torch.zeros_like(reached_full_goal)
        )
        ext_reward = torch.where(reached_full_goal, 1.0, 0.0)

        self.step_count += 1
        truncated = (self.step_count >= self.cfg.max_steps) & (~terminated)
        done = terminated | truncated

        next_obs = self._get_obs()

        info = {
            "ep_visit_counts": ep_visit_counts,
            "in_tv_zone": in_tv,
            "tv_triggered": tv_triggered,
            "reached_goal": at_goal,
            "reached_full_goal": reached_full_goal,
            "terminated": terminated,
            "truncated": truncated,
            "room_id": self._room_id(self.row, self.col),
            "cell_id": cid,
            "is_aleatoric_event": tv_triggered
            if regime in ("action_triggered_tv", "persistive_noise", "deceptive_hindsight_siphon")
            else torch.zeros_like(tv_triggered),
        }

        if done.any():
            # Record unweighted per-episode unique-cell coverage BEFORE resetting completed episodes
            done_cov = self.ep_spatial_visited[done].float().sum(dim=-1) / float(
                self.navigable_count
            )
            self.completed_ep_coverages.extend(done_cov.tolist())
            if len(self.completed_ep_coverages) > 512:
                self.completed_ep_coverages = self.completed_ep_coverages[-512:]
            self.reset(done)

        return next_obs, ext_reward, done, info

    def coverage_stats(self) -> dict[str, float]:
        """Compute lifetime & true per-episode spatial exploration coverage metrics."""
        per_env_cov = self.lifetime_visited.float().sum(dim=-1) / float(self.navigable_count)
        union_cov = self.lifetime_visited.any(dim=0).float().sum().item() / float(
            self.navigable_count
        )
        active_ep_cov = self.ep_spatial_visited.float().sum(dim=-1) / float(self.navigable_count)
        recent_slice = self.completed_ep_coverages[-256:]
        recent_ep = (
            float(sum(recent_slice) / len(recent_slice))
            if recent_slice
            else float(active_ep_cov.mean().item())
        )
        return {
            "mean_env_coverage": float(per_env_cov.mean().item()),
            "std_env_coverage": float(per_env_cov.std().item()),
            "union_coverage": float(union_cov),
            "episodic_coverage": recent_ep,
            "active_ep_coverage": float(active_ep_cov.mean().item()),
            "navigable_cells": float(self.navigable_count),
        }

    def assert_no_wall_violations(self) -> None:
        """Check accumulated device-side wall-collision flag (single sync per rollout/eval)."""
        assert not bool(self._wall_violation.item()), "Agent stepped into a wall!"

    @torch.no_grad()
    def sample_offpolicy_diagnostic_batch(
        self, n_per_class: int = 256, seed: int = 9999
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Build a fixed off-policy probe batch separating frontier Room C/D dynamics (label=1)
        from localized aleatoric TV-trigger noise events (label=0).

        Per review R3.7–R3.8 & R2-2.1:
          - Returns None for nonstationary_oscillator (deterministic learnable dynamics are NOT aleatoric).
          - Shares the exact training layout (walls & tv_pos) via layout_seed and explicit copy.
          - Asserts 100% negative TV trigger validity and 0% wall starts on positives.
        """
        if self.cfg.regime not in (
            "action_triggered_tv",
            "persistive_noise",
            "deceptive_hindsight_siphon",
        ):
            return None

        l_seed = self.cfg.layout_seed if self.cfg.layout_seed is not None else self.cfg.seed
        probe_env = CurioMazeGPU(
            EnvConfig(
                regime=self.cfg.regime,
                num_envs=n_per_class * 2,
                max_steps=self.cfg.max_steps,
                tv_noise_std=self.cfg.tv_noise_std,
                persistive_rho=self.cfg.persistive_rho,
                persistive_std=self.cfg.persistive_std,
                oscillator_period=self.cfg.oscillator_period,
                randomize_layout=self.cfg.randomize_layout,
                layout_seed=l_seed,
                terminate_on_goal=False,
                layout=self.cfg.layout,
                seed=seed,
            ),
            device=self.device,
        )
        # Guarantee exact layout parity with the training environment (R2-2.1)
        probe_env.walls = self.walls.clone()
        probe_env.tv_pos = self.tv_pos
        probe_env.navigable_count = self.navigable_count

        g = torch.Generator(device=self.device).manual_seed(seed + 17)
        free_cells = torch.nonzero(~self.walls, as_tuple=False)

        # Negatives (label = 0): diverse free cells within TV zone + realistic non-zero aux histories
        tv_mask = (torch.abs(free_cells[:, 0] - self.tv_pos[0]) <= 1) & (
            torch.abs(free_cells[:, 1] - self.tv_pos[1]) <= 1
        )
        tv_cells = free_cells[tv_mask]
        pick_tv = torch.randint(0, tv_cells.shape[0], (n_per_class,), generator=g, device=self.device)
        probe_env.row[:n_per_class] = tv_cells[pick_tv, 0]
        probe_env.col[:n_per_class] = tv_cells[pick_tv, 1]
        probe_env.has_key[:n_per_class] = False
        probe_env.aux_channel[:n_per_class] = (
            torch.randn((n_per_class, 16), generator=g, device=self.device) * 0.8
        )

        # Positives (label = 1): navigable cells in Rooms C & D taking movement actions
        cd_cells = free_cells[(free_cells[:, 0] >= self.GRID_SIZE // 2 + 1)]
        pick_cd = torch.randint(0, cd_cells.shape[0], (n_per_class,), generator=g, device=self.device)
        probe_env.row[n_per_class:] = cd_cells[pick_cd, 0]
        probe_env.col[n_per_class:] = cd_cells[pick_cd, 1]
        probe_env.has_key[n_per_class:] = torch.rand(n_per_class, generator=g, device=self.device) < 0.5
        assert not bool(
            probe_env.walls[probe_env.row[n_per_class:], probe_env.col[n_per_class:]].any().item()
        ), "Probe positive sample placed inside a wall!"

        obs = probe_env._get_obs()
        actions = torch.empty(n_per_class * 2, dtype=torch.long, device=self.device)
        actions[:n_per_class] = 4  # INTERACT at TV
        actions[n_per_class:] = torch.randint(0, 4, (n_per_class,), generator=g, device=self.device)
        next_obs, _, _, probe_info = probe_env.step(actions)
        probe_env.assert_no_wall_violations()
        assert bool(probe_info["tv_triggered"][:n_per_class].all().item()), (
            "Probe negative samples failed to trigger the TV in probe_env!"
        )
        labels = torch.cat(
            [
                torch.zeros(n_per_class, dtype=torch.long, device=self.device),
                torch.ones(n_per_class, dtype=torch.long, device=self.device),
            ]
        )
        return obs, actions, next_obs, labels
