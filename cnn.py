"""CNN: from the two transmission maps (TE, TM) to the geometry (P, w, h) of the grating, with an error bar.

The CNN shares the input data, training loop and loss with mlp.py and has its own training settings.
Each angle contributes a TE trace and a TM trace. The filters slide along wavelength and mix all angles.

    python cnn.py                 train with the defects of an optical bench added to the simulations (default)
    python cnn.py --plain         train with pixel noise and small gain changes
    python cnn.py --epochs 10     shorter training, to try the script

Writes models/cnn1d.pt and figures/cnn1d_test.png, and prints the prediction for the measured sample.
"""
import torch.nn.functional as F
from torch import nn

import helpers
from mlp import arguments, run          # the loss, the training loop and the tests are those of the MLP

EPOCHS = 100
LEARNING_RATE = 2e-3
WEIGHT_DECAY = 1e-4
WIDTH = 64                              # number of filters in each residual block


class ResidualBlock(nn.Module):
    """Refine each spectral feature while retaining the original signal."""

    def __init__(self, width):
        super().__init__()
        self.fn = nn.Sequential(
            nn.Conv1d(width, width, 3, padding=1), nn.SiLU(),
            nn.Conv1d(width, width, 3, padding=1))

    def forward(self, x):
        return x + 0.35 * self.fn(x)


class GeometryCNN(nn.Module):
    """Filter along wavelength and predict normalized P, w/P and h and their variances."""

    def __init__(self, pixel_mean, pixel_std, width=WIDTH, n_outputs=3):
        super().__init__()
        self.register_buffer("pixel_mean", pixel_mean)
        self.register_buffer("pixel_std", pixel_std)
        channels = 2*pixel_mean.shape[-1]                      # TE and TM for each angle
        self.encoder = nn.Sequential(
            nn.Conv1d(channels, width, 5, padding=2), nn.SiLU(),
            ResidualBlock(width), ResidualBlock(width),
            nn.AvgPool1d(2),
            ResidualBlock(width), ResidualBlock(width),
            nn.Conv1d(width, width, 3, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool1d(6))  # Retain the position of features in six wavelength bands.
        self.head = nn.Sequential(
            nn.Linear(6*width, 128), nn.SiLU(),
            nn.Linear(128, 64), nn.SiLU(),
            nn.Linear(64, 2*n_outputs))

    def forward(self, maps):
        """Take paired maps [N, 2, wavelength, angle] and return values and variances in normalized target units."""
        normalized = (maps - self.pixel_mean)/self.pixel_std
        # Channels ordered TE(0°), TM(0°), TE(2°), TM(2°), ... with wavelength last.
        traces = normalized.permute(0, 3, 1, 2).flatten(1, 2)
        value, raw = self.head(self.encoder(traces).flatten(1)).chunk(2, dim=1)
        return value, F.softplus(raw) + 1e-6


if __name__ == "__main__":
    args = arguments(EPOCHS)
    run(GeometryCNN, "CNN1D", helpers.PLAIN if args.plain else helpers.BENCH, epochs=args.epochs, lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY, report_every=10)
