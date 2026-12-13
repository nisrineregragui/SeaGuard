import torch
import torch.nn as nn

from .features import (
    PHYSICS_FEATURES,
    WEATHER_FEATURES,
    CONTEXT_FEATURES,
    QUALITY_FEATURES,
)


class MultimodalProjector(nn.Module):

    def __init__(self):
        super().__init__()

        self.phys_dim = len(PHYSICS_FEATURES)
        self.weather_dim = len(WEATHER_FEATURES)
        self.ctx_dim = len(CONTEXT_FEATURES)
        self.qual_dim = len(QUALITY_FEATURES)

        self.d_model = 128

        self.physics_proj = nn.Linear(self.phys_dim, 64)
        self.weather_proj = nn.Linear(self.weather_dim, 24)
        self.context_proj = nn.Linear(self.ctx_dim, 24)
        self.quality_proj = nn.Linear(self.qual_dim, 16)

        self.act = nn.GELU()
        self.norm = nn.LayerNorm(self.d_model)

        self.cls_token = nn.Parameter(
            torch.randn(1, 1, self.d_model) * 0.02
        )

        self.mask_token = nn.Parameter(
            torch.randn(1, 1, self.d_model) * 0.02
        )

    def project_sequence_base(self, features):

        physics, weather, context, quality = torch.split(
            features,
            [
                self.phys_dim,
                self.weather_dim,
                self.ctx_dim,
                self.qual_dim,
            ],
            dim=-1,
        )

        projected = torch.cat(
            [
                self.act(self.physics_proj(physics)),
                self.act(self.weather_proj(weather)),
                self.act(self.context_proj(context)),
                self.act(self.quality_proj(quality)),
            ],
            dim=-1,
        )

        return self.norm(projected)