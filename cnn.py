"""CNN: from the two transmission maps (TE, TM) to the geometry (P, w, h) of the grating, with an error bar.

Same task, same data and same training as mlp.py; only the network changes. A convolutional network keeps the map
as an image and slides small filters over it, so a resonance is recognised wherever it is in the map.

    python cnn.py                 train with the defects of an optical bench added to the simulations (default)
    python cnn.py --plain         train on almost ideal simulations (noise only), for comparison
    python cnn.py --epochs 10     shorter training, to try the script

Writes models/cnn.pt and figures/cnn_test.png, and prints the prediction for the measured sample.
The step-by-step version is tutorial/2_cnn.ipynb; the theory is tutorial/2_cnn_theory.pdf.
"""
import torch
import torch.nn.functional as F
from torch import nn

import helpers
from mlp import arguments, run          # the loss, the training loop and the tests are those of the MLP

EPOCHS = 100
LEARNING_RATE = 2e-3
WEIGHT_DECAY = 1e-4
WIDTH = 64                              # number of filters of the first block; it doubles at each block


def convolution_block(channels_in, channels_out):
    """Two 3 x 3 convolutions, then the map is halved in both directions."""
    return nn.Sequential(
        nn.Conv2d(channels_in, channels_out, 3, padding=1), nn.BatchNorm2d(channels_out), nn.ReLU(),
        nn.Conv2d(channels_out, channels_out, 3, padding=1), nn.BatchNorm2d(channels_out), nn.ReLU(),
        nn.MaxPool2d(2))


class GeometryCNN(nn.Module):
    """Four convolution blocks, then a small dense head -> (value, variance) of P, w/P and h, scaled to [0, 1]."""

    def __init__(self, pixel_mean, pixel_std, width=WIDTH, n_outputs=3):
        super().__init__()
        self.register_buffer("pixel_mean", pixel_mean)
        self.register_buffer("pixel_std", pixel_std)
        blocks, channels = [], 2 + 2                            # TE, TM + the two coordinate channels
        for channels_out in (width, 2*width, 4*width, 8*width):
            blocks.append(convolution_block(channels, channels_out))
            channels = channels_out
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(), nn.Linear(channels*16, 256), nn.ReLU(),
                                  nn.Dropout(0.1), nn.Linear(256, 2*n_outputs))

    def forward(self, maps):
        n, _, n_wavelengths, n_angles = maps.shape
        # A filter does not know where it is in the map, but here the position matters (a resonance at 700 nm is
        # not one at 1100 nm). Two extra channels give every pixel its wavelength and its angle, from -1 to 1.
        wavelength = torch.linspace(-1, 1, n_wavelengths, device=maps.device).view(1, 1, -1, 1)
        angle = torch.linspace(-1, 1, n_angles, device=maps.device).view(1, 1, 1, -1)
        image = torch.cat([(maps - self.pixel_mean)/self.pixel_std,
                           wavelength.expand(n, 1, n_wavelengths, n_angles),
                           angle.expand(n, 1, n_wavelengths, n_angles)], dim=1)
        value, raw = self.head(self.blocks(image)).chunk(2, dim=1)
        return value, F.softplus(raw) + 1e-6


if __name__ == "__main__":
    args = arguments(EPOCHS)
    run(GeometryCNN, "CNN", helpers.PLAIN if args.plain else helpers.BENCH, epochs=args.epochs, lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY, report_every=10)
