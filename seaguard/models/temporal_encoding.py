import math
import torch
import torch.nn as nn


class FoundationSpatiotemporalPositionEncoder(nn.Module):

    def __init__(
        self,
        d_model=128,
        max_window_size=200,
        max_time_scale=10000.0,
    ):
        super().__init__()

        self.d_model = d_model

        self.absolute_position_embed = nn.Embedding(
            max_window_size, d_model
        )

        self.delta_time_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        self.cum_time_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        div_term = torch.exp(
            torch.arange(0, d_model, 2).float()
            * (-math.log(max_time_scale) / d_model)
        )

        self.register_buffer("div_term", div_term)

    def sinusoidal_encoding(self, values):

        batch_size, seq_len = values.shape

        encoding = torch.zeros(
            batch_size,
            seq_len,
            self.d_model,
            device=values.device,
        )

        angles = values.unsqueeze(-1) * self.div_term

        encoding[:, :, 0::2] = torch.sin(angles)
        encoding[:, :, 1::2] = torch.cos(angles)

        return encoding

    def forward(self, log_time_diffs):

        batch_size, seq_len = log_time_diffs.shape
        device = log_time_diffs.device

        if seq_len > self.absolute_position_embed.num_embeddings:
            raise ValueError("Sequence length exceeds model capacity")

        h_delta = self.delta_time_mlp(
            self.sinusoidal_encoding(log_time_diffs)
        )

        cumulative_time = torch.cumsum(log_time_diffs, dim=1)

        h_cum = self.cum_time_mlp(
            self.sinusoidal_encoding(cumulative_time)
        )

        positions = torch.arange(
            seq_len, device=device
        ).unsqueeze(0).expand(batch_size, -1)

        h_pos = self.absolute_position_embed(positions)

        trajectory_signals = h_pos + h_delta + h_cum

        cls_placeholder = torch.zeros(
            batch_size, 1, self.d_model, device=device
        )

        return torch.cat(
            [cls_placeholder, trajectory_signals], dim=1
        )