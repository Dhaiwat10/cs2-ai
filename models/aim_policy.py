"""
Stage 2: Lightweight temporal neural aim & fire policy.
Maps a sequence of target observations + previous actions -> (delta_yaw, delta_pitch, shoot_logit).
"""

import torch
import torch.nn as nn


class AimFirePolicy(nn.Module):
    def __init__(self, in_features: int = 10, hidden_dim: int = 128, num_layers: int = 2):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.aim_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 2),  # delta_yaw, delta_pitch (degrees)
        )
        self.fire_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),  # shoot logit
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [B, T, F]
        h = self.encoder(x)
        out, _ = self.gru(h)
        last = out[:, -1, :]
        delta = self.aim_head(last)
        fire_logit = self.fire_head(last).squeeze(-1)
        return delta, fire_logit
