import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import ALL_FEATURES, FEATURE_INDEX
from .feature_projection import MultimodalProjector
from .temporal_encoding import FoundationSpatiotemporalPositionEncoder


class MaritimeMAE(nn.Module):

    def __init__(
        self,
        d_model=128,
        n_heads=8,
        n_layers=4,
        recon_layers=2,
        dropout=0.1,
    ):
        super().__init__()

        self.d_model = d_model

        self.projector = MultimodalProjector()

        self.temporal_encoder = (
            FoundationSpatiotemporalPositionEncoder(d_model)
        )

        self.input_norm = nn.LayerNorm(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers,
        )

        reconstruction_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=max(1, n_heads // 2),
            dim_feedforward=d_model * 2,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )

        self.reconstruction_refiner = nn.TransformerEncoder(
            reconstruction_layer,
            num_layers=recon_layers,
        )

        self.reconstruction_head = nn.Linear(
            d_model, len(ALL_FEATURES)
        )

        self.contrastive_projection_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 64),
        )

    def forward(self, features, attention_mask=None):

        if features.dim() == 2:
            features = features.unsqueeze(0)

        if attention_mask is not None and attention_mask.dim() == 1:
            attention_mask = attention_mask.unsqueeze(0)

        features = torch.nan_to_num(
            features,
            nan=0.0,
            posinf=50.0,
            neginf=-50.0,
        )

        features = torch.clamp(features, -50.0, 50.0)

        batch_size, seq_len, feature_dim = features.shape

        if feature_dim != len(ALL_FEATURES):
            raise ValueError("Expected 41 input features")

        log_time_diffs = features[
            :, :, FEATURE_INDEX["log_time_diff"]
        ]

        x_seq = self.projector.project_sequence_base(features)
        x_seq = self.input_norm(x_seq)

        cls_tokens = self.projector.cls_token.expand(
            batch_size, -1, -1
        )

        x = torch.cat([cls_tokens, x_seq], dim=1)

        x = x + self.temporal_encoder(log_time_diffs)

        full_padding_mask = None

        if attention_mask is not None:

            if attention_mask.shape != features.shape[:2]:
                raise ValueError("Invalid attention mask shape")

            padding_mask = ~attention_mask.bool()

            cls_pad = torch.zeros(
                batch_size, 1,
                dtype=torch.bool,
                device=features.device,
            )

            full_padding_mask = torch.cat(
                [cls_pad, padding_mask], dim=1
            )

        x_lat = self.transformer(
            x,
            src_key_padding_mask=full_padding_mask,
        )

        raw_cls = x_lat[:, 0, :]

        cls_embedding = F.normalize(
            raw_cls, p=2, dim=-1
        )

        contrastive_embedding = F.normalize(
            self.contrastive_projection_head(raw_cls),
            p=2,
            dim=-1,
        )

        refined = self.reconstruction_refiner(
            x_lat,
            src_key_padding_mask=full_padding_mask,
        )

        reconstructed = self.reconstruction_head(
            refined[:, 1:, :]
        )

        return reconstructed, cls_embedding, contrastive_embedding