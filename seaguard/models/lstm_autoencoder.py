import torch
import torch.nn as nn

from .features import ALL_FEATURES


class LSTMAutoencoder(nn.Module):

    def __init__(self, feature_dim=len(ALL_FEATURES), hidden_dim=64):
        super().__init__()

        self.hidden_dim = hidden_dim

        self.encoder = nn.LSTM(
            input_size=feature_dim,
            hidden_size=hidden_dim,
            batch_first=True,
        )

        self.decoder = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            batch_first=True,
        )

        self.output_layer = nn.Linear(
            hidden_dim, feature_dim
        )

    def forward(self, x):

        batch_size, seq_len, _ = x.size()

        _, (hidden, cell) = self.encoder(x)

        dec_in = torch.zeros(
            batch_size,
            seq_len,
            self.hidden_dim,
            device=x.device,
        )

        dec_out, _ = self.decoder(
            dec_in, (hidden, cell)
        )

        return self.output_layer(dec_out)