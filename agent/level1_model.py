# level1_model.py
# Location: source/workspace/turtlebot3nav/agent/level1_model.py
#
# Observation layout (state_dim=7, lidar_dim=360, history_length=H):
#   state: dx(0), dy(1), linear_vel(2), angular_vel(3),
#          dir_x(4), dir_y(5), dir_z(6)
#   lidar: (N, H, 360)
#
# Data flow:
#   obs (N, H, 367)
#     ├─ lidar (N, H, lidar_dim) → LidarEncoder(Conv1d) → (N, H, 64)
#     └─ state (N, H,          7) → PosEncoder(Linear)  → (N, H, 32)
#     concat → (N, H, 96)
#     → timestep_encoder (Linear+ELU) → (N, H, 96)
#     → + pos_embedding               → (N, H, 96)
#     → TransformerEncoder(d=96)      → (N, H, 96)
#     → last_token                    → (N, 96)
#     → MLPModel.mlp → output_dim

from __future__ import annotations

import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.modules import HiddenState
from turtlebot3nav.cfg_loader import C
from rsl_rl.models.mlp_model import MLPModel


# ── LidarEncoder ─────────────────────────────────────────────────────────────

class LidarEncoder(nn.Module):
    """Progressive Conv1d encoder for LiDAR input, capped at 64 channels.

    Input:  (N, lidar_dim)  or  (N, H, lidar_dim)
    Output: (N, 64)         or  (N, H, 64)
    """

    def __init__(self, lidar_dim: int = 360):
        super().__init__()

        layers = []
        L = lidar_dim
        in_ch = 1

        while L > 1:
            if in_ch == 1:
                k, s = 8, 2
            elif in_ch < 64:
                k, s = 6, 2
            else:
                k = min(5, L)
                s = 2 if L > 2 else 1

            if in_ch == 1:
                out_ch = 16
            elif in_ch == 16:
                out_ch = 32
            else:
                out_ch = 64

            next_L = (L - k) // s + 1
            act = nn.Tanh() if next_L <= 1 else nn.ELU()
            layers += [nn.Conv1d(in_ch, out_ch, kernel_size=k, stride=s), act]
            in_ch = out_ch
            L = next_L

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode raw LiDAR scan(s) into a 64-dim feature vector."""
        orig_dim   = x.dim()
        orig_shape = x.shape

        if orig_dim == 2:
            x = x.unsqueeze(1)                        # (N, 1, lidar_dim)
        elif orig_dim == 3:
            x = x.view(-1, 1, orig_shape[-1])         # (N*H, 1, lidar_dim)

        x = self.net(x)    # → (Batch, 64, 1)
        x = x.squeeze(-1)  # → (Batch, 64)

        if orig_dim == 3:
            x = x.view(orig_shape[0], orig_shape[1], 64)  # (N, H, 64)

        return x


# ── PosEncoder ───────────────────────────────────────────────────────────────

class PosEncoder(nn.Module):
    """Two-layer MLP encoder for navigation state.

    Input:  (N, state_dim)
    Output: (N, 32)
    """

    def __init__(self, input_dim: int = 7):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ELU(),
            nn.Linear(16, 32),
            nn.ELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project navigation state to a 32-dim embedding."""
        return self.net(x)


# ── Level1Model ──────────────────────────────────────────────────────────────

class Level1Model(MLPModel):
    """Transformer-based policy model with LidarEncoder and PosEncoder.

    Architecture:
        LidarEncoder(64) + PosEncoder(32) → concat(96) → TransformerEncoder → MLPModel

    No recurrent memory (HistoryMemory not used).
    Latent dim = 96, fed into MLPModel.mlp → output_dim.
    """

    is_recurrent: bool = False

    LIDAR_ENC_DIM: int = 64
    POS_ENC_DIM:   int = 32
    D_MODEL:       int = 64 + 32   # = 96

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        history_length:         int = 15,
        state_dim:              int = 7,
        lidar_dim:              int = 360,
        transformer_d_model:    int = 96,    # LIDAR_ENC_DIM(64) + POS_ENC_DIM(32)
        transformer_nhead:      int = 4,     # 96 / 4 = 24
        transformer_num_layers: int = 2,
        hidden_dims: tuple[int, ...] | list[int] = (256, 128),
        activation:             str = "elu",
        obs_normalization:      bool = False,
        distribution_cfg:       dict | None = None,
        **kwargs,
    ) -> None:

        object.__setattr__(self, "_history_length",      history_length)
        object.__setattr__(self, "_state_dim",           state_dim)
        object.__setattr__(self, "_lidar_dim",           lidar_dim)
        object.__setattr__(self, "_transformer_d_model", transformer_d_model)

        super().__init__(
            obs=obs,
            obs_groups=obs_groups,
            obs_set=obs_set,
            output_dim=output_dim,
            hidden_dims=hidden_dims,
            activation=activation,
            obs_normalization=obs_normalization,
            distribution_cfg=distribution_cfg,
        )

        # ── log_std clamp (linked to yaml config) ────────────────────────
        # yaml keys: algorithm.log_std_min / log_std_max
        self._log_std_min = float(getattr(C.algorithm, 'log_std_min', -4.0))
        self._log_std_max = float(getattr(C.algorithm, 'log_std_max', -1.0))
        print(f"[Level1Model] log_std clamp: [{self._log_std_min}, {self._log_std_max}] "
              f"→ std ∈ [{self._log_std_min:.3f}~{self._log_std_max:.3f}] "
              f"(exp: [{__import__('math').exp(self._log_std_min):.4f}, {__import__('math').exp(self._log_std_max):.4f}])")

        def _clamp_log_std_hook(module, input, output):
            """Forward hook that clamps log_std_param after each forward pass."""
            dist = getattr(module, 'distribution', None)
            if dist is not None and hasattr(dist, 'log_std_param'):
                dist.log_std_param.data.clamp_(
                    module._log_std_min, module._log_std_max
                )
        self.register_forward_hook(_clamp_log_std_hook)

        # ── Encoders ──────────────────────────────────────────────────────
        self.lidar_encoder = LidarEncoder(lidar_dim=lidar_dim)  # (N, H, lidar_dim) → (N, H, 64)
        self.pos_encoder   = PosEncoder(input_dim=state_dim)    # (N, H, 7)         → (N, H, 32)

        # ── Transformer stack ─────────────────────────────────────────────
        self.timestep_encoder = nn.Sequential(
            nn.Linear(transformer_d_model, transformer_d_model),
            nn.ELU(),
        )

        self.pos_embedding = nn.Parameter(
            torch.randn(1, history_length, transformer_d_model)
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=transformer_d_model,
            nhead=transformer_nhead,
            dim_feedforward=transformer_d_model * 4,
            batch_first=True,
            dropout=0.1,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=transformer_num_layers
        )

    # ── MLPModel overrides ────────────────────────────────────────────────

    def _get_obs_dim(self, obs, obs_groups, obs_set):
        """Compute total observation dimension across all active obs groups."""
        active_groups = obs_groups[obs_set]
        obs_dim = 0
        for og in active_groups:
            shape = obs[og].shape
            if len(shape) == 2:
                obs_dim += shape[-1]
            elif len(shape) == 3:
                obs_dim += shape[-2] * shape[-1]
            else:
                raise ValueError(f"Unexpected obs shape {shape} for '{og}'")
        return active_groups, obs_dim

    def _get_latent_dim(self) -> int:
        """Return latent dim fed into MLPModel.mlp (= transformer_d_model = 96)."""
        return self._transformer_d_model

    def get_latent(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: HiddenState = None,
    ) -> torch.Tensor:
        """Encode observations into a latent vector via Transformer.

        Steps:
            1. Concatenate obs groups and reshape to (N, H, state_dim + lidar_dim).
            2. Split into state and lidar streams and encode each.
            3. Fuse encodings, apply timestep encoding and positional embedding.
            4. Pass through TransformerEncoder and return the last token.
        """
        obs_list = [obs[og] for og in self.obs_groups]
        x = torch.cat(obs_list, dim=-1)

        # Reshape flat history to (N, H, state_dim + lidar_dim)
        if x.dim() == 2:
            N = x.shape[0]
            x = x.view(N, self._history_length, self._state_dim + self._lidar_dim)

        N, H, _ = x.shape
        state = x[..., : self._state_dim]   # (N, H,  7)
        lidar = x[..., self._state_dim :]   # (N, H, lidar_dim)

        # ── 1. Encode ──────────────────────────────────────────────────────
        lidar_enc = self.lidar_encoder(lidar)    # (N, H, 64)
        pos_enc   = self.pos_encoder(state)      # (N, H, 32)

        # ── 2. Fuse → (N, H, 96) ──────────────────────────────────────────
        fused = torch.cat([lidar_enc, pos_enc], dim=-1)   # (N, H, 96)

        # ── 3. Timestep encoding + positional embedding ────────────────────
        fused = self.timestep_encoder(fused)               # (N, H, 96)
        fused = fused + self.pos_embedding                 # (N, H, 96)

        # ── 4. Transformer → last token ────────────────────────────────────
        out        = self.transformer_encoder(fused)       # (N, H, 96)
        last_token = out[:, -1, :]                         # (N, 96)

        return last_token