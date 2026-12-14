"""Two-dimensional and single-axis residual CNNs for TE and TM transmission."""

import torch
from torch import nn
from torch.nn import functional as F

WIDTH = 64  # number of filters of the first block; it doubles at each block


def convolution_block(channels_in, channels_out):
    """Two 3 x 3 convolutions, then the map is halved in both directions."""
    return nn.Sequential(
        nn.Conv2d(channels_in, channels_out, 3, padding=1),
        nn.BatchNorm2d(channels_out),
        nn.ReLU(),
        nn.Conv2d(channels_out, channels_out, 3, padding=1),
        nn.BatchNorm2d(channels_out),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class GeometryCNN(nn.Module):
    """Use four convolution blocks and a dense head to predict P, w/P and h and their variances."""

    def __init__(self, pixel_mean, pixel_std, width=WIDTH, n_outputs=3):
        super().__init__()
        self.register_buffer("pixel_mean", pixel_mean)
        self.register_buffer("pixel_std", pixel_std)
        blocks, channels = [], 2 + 2  # TE, TM + the two coordinate channels
        for channels_out in (width, 2 * width, 4 * width, 8 * width):
            blocks.append(convolution_block(channels, channels_out))
            channels = channels_out
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(channels * 16, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 2 * n_outputs),
        )

    def forward(self, maps):
        """Take paired maps [N, 2, wavelength, angle] and return values and variances in normalized target units."""
        n, _, n_wavelengths, n_angles = maps.shape
        # A filter does not know where it is in the map, but here the position matters (a resonance at 700 nm is
        # not one at 1100 nm). Two extra channels give every pixel its wavelength and its angle, from -1 to 1.
        wavelength = torch.linspace(-1, 1, n_wavelengths, device=maps.device).view(1, 1, -1, 1)
        angle = torch.linspace(-1, 1, n_angles, device=maps.device).view(1, 1, 1, -1)
        image = torch.cat(
            [
                (maps - self.pixel_mean) / self.pixel_std,
                wavelength.expand(n, 1, n_wavelengths, n_angles),
                angle.expand(n, 1, n_wavelengths, n_angles),
            ],
            dim=1,
        )
        value, raw = self.head(self.blocks(image)).chunk(2, dim=1)
        return value, F.softplus(raw) + 1e-6


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.fn = nn.Sequential(
            nn.Conv2d(c, c, (1, 3), padding=(0, 1)), nn.SiLU(), nn.Conv2d(c, c, (1, 3), padding=(0, 1))
        )

    def forward(self, x):
        return x + 0.35 * self.fn(x)


class Encoder(nn.Module):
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
    p = (pred[:, 0] * 225 + 600).clamp(200, 1000)
    fill = (pred[:, 1] * 0.17 + 0.5).clamp(0.2, 0.8)
    width = torch.minimum((p * fill).clamp_min(60), p - 60)
    return torch.stack((p, width, (pred[:, 2] * 320 + 650).clamp(100, 1200)), dim=1)


def encode(y):
    p, w, h = y.T
    return torch.stack(((p - 600) / 225, (w / p - 0.5) / 0.17, (h - 650) / 320), dim=1)


def series(maps, axis):
    """Arrange channels as adjacent TE/TM pairs for one-dimensional filtering."""
    if axis == "wave":
        return maps.permute(0, 2, 3, 1).flatten(2).contiguous()
    if axis == "angle":
        return maps.permute(0, 3, 2, 1).flatten(2).contiguous()
    raise ValueError(f"Unknown axis {axis}")


class AxisCNN(nn.Module):
    """Use the same residual encoder on wavelength traces or angle traces."""

    def __init__(self, mean, std, axis, width):
        super().__init__()
        self.register_buffer("pixel_mean", mean)
        self.register_buffer("pixel_std", std)
        self.axis = axis
        n_channels = 2 * (mean.shape[2] if axis == "wave" else mean.shape[1])
        self.direct = Direct([n_channels], width)
        # Match the original initialization order and predict means and variances.
        self.direct.head[-1] = nn.Linear(self.direct.head[-1].in_features, 6)

    def forward(self, maps):
        z = series((maps - self.pixel_mean) / self.pixel_std, self.axis)
        value, raw = self.direct(z).chunk(2, dim=1)
        return value, F.softplus(raw) + 1e-6


SINGLES = ("main_2d", "wave_64", "angle_64", "angle_51")


def make_model(name, mean, std):
    if name == "main_2d":
        return GeometryCNN(mean, std)
    if name not in SINGLES:
        raise ValueError(f"Unknown architecture {name}")
    axis, width = name.split("_")
    return AxisCNN(mean, std, axis, int(width))
