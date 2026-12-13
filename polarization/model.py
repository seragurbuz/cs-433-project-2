"""Predict TE and TM power from geometry, wavelength and angle."""
import math
import time

import numpy as np
import torch
from torch import nn

STEPS, BATCH = 6000, 3072
LR = .0017


def encode_geometry(dimensions):
    period, width, height = dimensions.unbind(-1)
    return torch.stack(((period - 200) / 800, (width / period - 0.2) / 0.6,
                        (height - 100) / 1100), dim=-1)


def decode_geometry(unit):
    period, fill, height = unit.unbind(-1)
    period = 200 + 800 * period
    return torch.stack((period, period * (0.2 + 0.6 * fill), 100 + 1100 * height), dim=-1)


@torch.no_grad()
def bound_geometry(unit):
    unit.clamp_(0, 1)
    # Both the silicon ridge and the intervening gap must be at least 60 nm.
    period = 200 + 800 * unit[..., 0]
    minimum_fill = ((60 / period - 0.2) / 0.6).clamp_min(0)
    unit[..., 1].clamp_(min=minimum_fill, max=1 - minimum_fill)


def optical_grid(data, device):
    waves = torch.as_tensor(data.wavelengths, dtype=torch.float32, device=device)
    angles = torch.deg2rad(torch.as_tensor(data.angles, dtype=torch.float32, device=device))
    w, a = torch.meshgrid(waves, angles, indexing="ij")
    return torch.stack((w.flatten(), a.flatten()), dim=-1)


def paired_maps(maps, device):
    n = len(maps["TE"])
    values = np.stack([maps[p].reshape(n, -1) for p in ("TE", "TM")], axis=-1)
    return torch.as_tensor(values, device=device)


def mlp(inputs):
    layers = []
    for width in (128, 128, 128, 128):
        layers.extend([nn.Linear(inputs, width), nn.SiLU()])
        inputs = width
    return nn.Sequential(*layers, nn.Linear(inputs, 2), nn.Sigmoid())


class Plain(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = mlp(5)

    def forward(self, unit, coords):
        wavelength, theta = coords.unbind(-1)
        optical = torch.stack(((wavelength-1300)/300, theta/math.radians(25)-1), -1)
        return self.network(torch.cat((unit*2-1, optical), -1))


class OnePolarization(nn.Module):
    """Expose a single predicted power in the two slots expected by the established solver."""

    def __init__(self, model, channel):
        super().__init__()
        self.model = model
        self.channel = channel

    def forward(self, geometry, coordinates):
        power = self.model(geometry, coordinates)[:, self.channel:self.channel+1]
        return power.expand(-1, 2)


def fit(path, data, device):
    seed, steps = 42, STEPS
    name = "plain"
    coords = optical_grid(data, device)
    torch.manual_seed(seed)
    model = Plain().to(device)
    if path.exists():
        state = torch.load(path, map_location=device, weights_only=True)
        np.testing.assert_array_equal(state["training_ids"].cpu().numpy(), data.train_ids)
        if state["seed"] != seed or state["method"] != name or state["steps"] != steps:
            raise ValueError(f"Checkpoint configuration disagrees for {path}")
        model.load_state_dict(state["weights"])
        return model
    train = encode_geometry(torch.as_tensor(data.train_y, dtype=torch.float32, device=device))
    maps = paired_maps(data.train_maps, device)
    generator = torch.Generator(device=device).manual_seed(433)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.0001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=LR*.06)
    start = time.perf_counter()
    for step in range(1, steps+1):
        ids = torch.randint(len(train), (BATCH,), generator=generator, device=device)
        pixels = torch.randint(len(coords), (BATCH,), generator=generator, device=device)
        pred = model(train[ids], coords[pixels])
        loss = (pred-maps[ids,pixels]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 2000 == 0:
            print(f"{path.stem} {step}/{steps} batch MSE {loss.item():.5f}", flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter()-start
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(weights=model.state_dict(), training_ids=torch.as_tensor(data.train_ids),
                    training_seconds=seconds, method=name, fold=path.stem, steps=steps,
                    batch_size=BATCH, lr=LR, seed=seed), path)
    return model
