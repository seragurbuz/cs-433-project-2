"""Residual encoder and geometry regression head for the two CNN studies.

Inputs are sequences with shape (batch, samples, channels). Each experiment
chooses its own spectral grid, input normalization and training procedure.
"""

import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.fn = nn.Sequential(
            nn.Conv2d(c, c, (1, 3), padding=(0, 1)), nn.SiLU(), nn.Conv2d(c, c, (1, 3), padding=(0, 1))
        )

    def forward(self, x):
        return x + 0.35 * self.fn(x)


class Encoder(nn.Module):
    """Convolve along the sample axis using kernels of height one."""

    def __init__(self, channels, c):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, c, (1, 5), padding=(0, 2)),
            nn.SiLU(),
            Block(c),
            Block(c),
            nn.AvgPool2d((1, 2)),
            Block(c),
            Block(c),
            nn.Conv2d(c, c, (1, 3), padding=(0, 1)),
            nn.SiLU(),
        )

    def forward(self, x):
        x = x.transpose(1, 2).unsqueeze(2).contiguous(memory_format=torch.channels_last)
        z = self.net(x)
        # Pool into six bands along the selected axis, keeping the endpoints.
        return F.adaptive_avg_pool2d(z, (1, 6)).flatten(1)


class Direct(nn.Module):
    """Combine one or more encoded sequences to predict three scaled dimensions."""

    def __init__(self, channels, c):
        super().__init__()
        self.encoders = nn.ModuleList([Encoder(n, c) for n in channels])
        self.head = nn.Sequential(
            nn.Linear(6 * c * len(channels), 128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, 3),
        )

    def forward(self, *inputs):
        return self.head(torch.cat([m(x) for m, x in zip(self.encoders, inputs, strict=True)], dim=1))


def decode(pred):
    """Recover period, width and height in nm, enforcing a minimum 60 nm ridge and gap."""
    p = (pred[:, 0] * 225 + 600).clamp(200, 1000)
    fill = (pred[:, 1] * 0.17 + 0.5).clamp(0.2, 0.8)
    width = torch.minimum((p * fill).clamp_min(60), p - 60)
    return torch.stack((p, width, (pred[:, 2] * 320 + 650).clamp(100, 1200)), dim=1)


def encode(y):
    """Scale period, fill fraction and height for regression."""
    p, w, h = y.T
    return torch.stack(((p - 600) / 225, (w / p - 0.5) / 0.17, (h - 650) / 320), dim=1)
