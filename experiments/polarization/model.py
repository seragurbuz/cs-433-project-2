"""Predict TE and TM power from geometry, wavelength and angle."""
import time

import numpy as np
import torch
from torch import nn

# The polarization study fits the same network using its own splits and schedule.
from experiments.dense_mlp.model import (
    DenseMLP as Plain,
    bound_geometry,
    decode_geometry,
    encode_geometry,
    optical_grid,
)

STEPS, BATCH = 6000, 3072
LR = .0017


def paired_maps(maps, device):
    n = len(maps["TE"])
    values = np.stack([maps[p].reshape(n, -1) for p in ("TE", "TM")], axis=-1)
    return torch.as_tensor(values, device=device)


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
