"""Dense forward surrogate for zeroth-order TE and TM transmission."""
import math

import numpy as np
import torch
from torch import nn


WAVES = np.arange(1000, 1601, 2)  # nm
ANGLES = np.arange(51)            # degrees


def encode_geometry(dimensions):
    """Convert nm dimensions to normalized period, width-to-period ratio, and height."""
    period, width, height = dimensions.unbind(-1)
    return torch.stack(((period - 200) / 800, (width / period - 0.2) / 0.6,
                        (height - 100) / 1100), dim=-1)


def decode_geometry(unit):
    """Convert normalized search coordinates back to period, width, and height in nm."""
    period, fill, height = unit.unbind(-1)
    period = 200 + 800 * period
    return torch.stack((period, period * (0.2 + 0.6 * fill), 100 + 1100 * height), dim=-1)


@torch.no_grad()
def bound_geometry(unit):
    """Project onto the training ranges and the 60 nm minimum ridge and gap."""
    unit.clamp_(0, 1)
    period = 200 + 800 * unit[..., 0]
    minimum_fill = ((60 / period - 0.2) / 0.6).clamp_min(0)
    unit[..., 1].clamp_(min=minimum_fill, max=1 - minimum_fill)


def optical_grid(data, device):
    """Flatten wavelength (nm) and angle (degrees) axes to paired (nm, rad) coordinates."""
    waves = torch.as_tensor(data.wavelengths, dtype=torch.float32, device=device)
    angles = torch.deg2rad(torch.as_tensor(data.angles, dtype=torch.float32, device=device))
    wavelength, angle = torch.meshgrid(waves, angles, indexing="ij")
    return torch.stack((wavelength.flatten(), angle.flatten()), dim=-1)


class DenseMLP(nn.Module):
    """Map a grating and one optical coordinate to its paired transmission fractions."""

    def __init__(self):
        super().__init__()
        layers = []
        inputs = 5
        for _ in range(4):
            layers.extend([nn.Linear(inputs, 128), nn.SiLU()])
            inputs = 128
        self.network = nn.Sequential(*layers, nn.Linear(128, 2), nn.Sigmoid())

    def forward(self, unit, coords):
        """Return [TE, TM] transmission fractions for a geometry at each optical point."""
        wavelength, theta = coords.unbind(-1)
        # Scale geometry and optical inputs to roughly [-1, 1] on the training grid.
        optical = torch.stack(((wavelength - 1300) / 300, theta / math.radians(25) - 1), -1)
        return self.network(torch.cat((unit * 2 - 1, optical), -1))


def build():
    """Build the 50,562-parameter network used by the checkpoint."""
    return DenseMLP()
