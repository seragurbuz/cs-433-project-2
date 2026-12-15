"""Dense MLP: a forward network that predicts the transmission of a grating, then a search for the geometry
whose predicted maps match the observed ones.

The network learns the solver: from (P, w/P, h, wavelength, angle) it returns the zero-order transmission in TE and
TM at that one point (5 numbers in, 2 out, about 50 000 weights). To read a geometry from two maps, it does not
answer in one pass like mlp.py: it starts from a few guesses (the nearest training maps and a library of 16 384
quasi-random geometries) and moves them by gradient descent until the predicted maps match the observed ones.
It is a least-squares fit in which the network replaces the solver. Method of experiments/dense_mlp/ (S. S. Gurbuz), rewritten
on helpers.py so that the four models share the data, the split, the bench defects and the measurement.

    python mlp_dense.py               train for 100 epochs (about 50 minutes on an RTX 4070 Ti), test, fit the measured sample
    python mlp_dense.py --epochs 5    shorter training, to try the script

Writes models/mlp_dense.pt and figures/mlp_dense_test.png, and prints the fit of the measured sample.
"""
import argparse
import math
import time

import numpy as np
import torch
from torch import nn

import helpers

EPOCHS = 100
BATCH = 3072                    # (grating, wavelength, angle) points per update
LEARNING_RATE = 1.7e-3          # cosine schedule down to 6 % of it
WEIGHT_DECAY = 1e-4
HIDDEN, LAYERS = 128, 4
N_NEAREST, N_LIBRARY = 4, 6     # starting guesses: nearest training maps, separated picks from the library
LIBRARY = 16384                 # quasi-random (Sobol) geometries tried before the descent
MIN_FEATURE = 60.0              # nm: narrowest ridge and narrowest gap that the search may propose


class ForwardMLP(nn.Module):
    """(P, w/P, h) scaled to [0, 1], wavelength (nm), angle (deg) -> transmission (TE, TM) between 0 and 1."""

    def __init__(self, wavelengths, angles, hidden=HIDDEN, layers=LAYERS):
        super().__init__()
        self.register_buffer("optical_lo", torch.tensor([wavelengths[0], angles[0]], dtype=torch.float32))
        self.register_buffer("optical_hi", torch.tensor([wavelengths[-1], angles[-1]], dtype=torch.float32))
        body, size = [], 5
        for _ in range(layers):
            body += [nn.Linear(size, hidden), nn.SiLU()]
            size = hidden
        self.network = nn.Sequential(*body, nn.Linear(size, 2), nn.Sigmoid())

    def forward(self, unit, optical):
        """unit [N, 3], optical [N, 2] = (wavelength, angle) -> [N, 2]. Every input is brought to [-1, 1]."""
        optical = 2*(optical - self.optical_lo)/(self.optical_hi - self.optical_lo) - 1
        return self.network(torch.cat([2*unit - 1, optical], dim=1))

    def maps(self, unit, optical):
        """Predicted maps of many geometries on the same points: unit [G, 3], optical [M, 2] -> [G, M, 2]."""
        g, m = len(unit), len(optical)
        return self(unit.repeat_interleave(m, 0), optical.repeat(g, 1)).view(g, m, 2)


def optical_grid(wavelengths, angles):
    """All (wavelength, angle) pairs of the map, in the order of maps[:, :, i, j].flatten() -> [M, 2]."""
    w, a = torch.meshgrid(torch.as_tensor(wavelengths, dtype=torch.float32),
                          torch.as_tensor(angles, dtype=torch.float32), indexing="ij")
    return torch.stack([w.flatten(), a.flatten()], dim=1).to(helpers.DEVICE)


def as_points(maps):
    """Maps [N, 2, wavelength, angle] -> [N, M, 2]: one row per optical point, TE and TM side by side."""
    return maps.flatten(2).transpose(1, 2)


def train(model, units, targets, val_units, val_targets, optical, epochs=EPOCHS, batch=BATCH, lr=LEARNING_RATE,
          seed=42):
    """Mean squared error on random (grating, optical point) pairs; every pair is seen once per epoch.
    Keeps the weights with the lowest validation error."""
    n_points = len(optical)
    total = len(units)*n_points
    steps_per_epoch = math.ceil(total/batch)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs*steps_per_epoch, eta_min=0.06*lr)
    torch.manual_seed(seed)
    best, best_weights, start = math.inf, None, time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        for chosen in torch.randperm(total, device=helpers.DEVICE).split(batch):
            grating, point = chosen // n_points, chosen % n_points
            loss = (model(units[grating], optical[point]) - targets[grating, point]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
        model.eval()
        with torch.no_grad():
            error = sum((model.maps(val_units[i:i + 50], optical) - val_targets[i:i + 50]).square().sum().item()
                        for i in range(0, len(val_units), 50))/val_targets.numel()
        if error < best:
            best, best_weights = error, {k: v.clone() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"   epoch {epoch:3d}  train mse {loss.item():.5f}  validation rmse {math.sqrt(error):.4f}  "
                  f"({time.time() - start:.0f} s)")
    model.load_state_dict(best_weights)


def keep_inside(unit, lo, hi):
    """Clamp guesses to the box and keep the ridge and the gap at least MIN_FEATURE wide."""
    with torch.no_grad():
        unit.clamp_(0, 1)
        period = lo[0] + unit[..., 0]*(hi[0] - lo[0])
        least = ((MIN_FEATURE/period - lo[1])/(hi[1] - lo[1])).clamp(0, 0.5)
        fill = unit[..., 1]
        fill.copy_(torch.minimum(torch.maximum(fill, least), 1 - least))


def misfit(model, guesses, optical, observed, valid):
    """Mean squared difference between predicted and observed maps: guesses [N, K, 3] -> [N, K]."""
    n, k, _ = guesses.shape
    predicted = model.maps(guesses.reshape(n*k, 3), optical).view(n, k, -1, 2)
    squared = (predicted - observed[:, None]).square()*valid[:, None]
    return squared.sum((2, 3))/valid.sum((1, 2))[:, None]


def search(model, observed, train_units, train_points, optical, lo, hi, chunk=8):
    """Fit the geometry of every observed map. observed [N, M, 2] (NaN where there is no signal) -> unit [N, 3].

    1. Starting guesses: the geometries of the N_NEAREST closest training maps, and N_LIBRARY well separated
       geometries among LIBRARY quasi-random ones, ranked by how well their predicted maps fit.
    2. Adam moves all guesses together for 80 steps; the best guess of each map is kept.
    3. 48 more steps on that guess alone, with a Huber loss that gives less weight to badly fitting pixels.
    """
    model.eval().requires_grad_(False)
    valid = torch.isfinite(observed).float()
    observed = torch.nan_to_num(observed)
    lo_t, hi_t = (torch.tensor(v, dtype=torch.float32, device=helpers.DEVICE) for v in (lo, hi))

    # 1. starting guesses
    pixel_mean, pixel_std = train_points.mean(0), train_points.std(0) + 0.02
    scaled = ((train_points - pixel_mean)/pixel_std).flatten(1)
    library = torch.quasirandom.SobolEngine(3, scramble=True, seed=433).draw(LIBRARY).to(helpers.DEVICE)
    keep_inside(library, lo_t, hi_t)
    coarse = torch.arange(0, len(optical), 7, device=helpers.DEVICE)
    with torch.no_grad():
        library_maps = torch.cat([model.maps(library[i:i + 512], optical[coarse]) for i in range(0, LIBRARY, 512)])
    results = []
    for i in range(0, len(observed), chunk):
        obs, ok = observed[i:i + chunk], valid[i:i + chunk]
        query = ((torch.where(ok > 0, obs, pixel_mean) - pixel_mean)/pixel_std).flatten(1)
        nearest = torch.cdist(query, scaled).topk(N_NEAREST, largest=False).indices
        guesses = [train_units[nearest]]
        distance = ((library_maps[None] - obs[:, None, coarse]).square()*ok[:, None, coarse]).sum((2, 3))
        for _ in range(N_LIBRARY):
            pick = library[distance.argmin(1)]
            guesses.append(pick[:, None])
            distance = distance.masked_fill(torch.cdist(pick, library) < 0.12, math.inf)
        guesses = torch.cat(guesses, 1).clone().requires_grad_(True)

        # 2. descent from every guess
        optimizer = torch.optim.Adam([guesses], lr=0.012)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 80, eta_min=0.001)
        for _ in range(80):
            optimizer.zero_grad(set_to_none=True)
            misfit(model, guesses, optical, obs, ok).sum().backward()
            optimizer.step()
            schedule.step()
            keep_inside(guesses.data, lo_t, hi_t)
        with torch.no_grad():
            best = guesses[torch.arange(len(obs)), misfit(model, guesses, optical, obs, ok).argmin(1)]

        # 3. refinement of the best guess
        best = best.clone().requires_grad_(True)
        optimizer = torch.optim.Adam([best], lr=0.004)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 48, eta_min=0.00015)
        for _ in range(48):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.huber_loss(model.maps(best, optical), obs, delta=0.07, reduction="none")
            ((loss*ok).sum((1, 2))/ok.sum((1, 2))).sum().backward()
            optimizer.step()
            schedule.step()
            keep_inside(best.data, lo_t, hi_t)
        results.append(best.detach())
    return torch.cat(results)


def run(epochs=EPOCHS):
    """Data, training, test on simulations (ideal and with bench defects), fit of the measured sample."""
    torch.manual_seed(0)
    data = helpers.load_simulations()
    lo, hi = helpers.box_limits(data["box"])
    maps = torch.tensor(data["maps"], device=helpers.DEVICE)
    units = torch.tensor(helpers.to_unit(data["params"], lo, hi), dtype=torch.float32, device=helpers.DEVICE)
    points = as_points(maps)
    optical = optical_grid(data["wavelengths"], data["angles"])
    i_train, i_val, i_test = helpers.split(len(maps))
    model = ForwardMLP(data["wavelengths"], data["angles"]).to(helpers.DEVICE)
    print(f"Dense MLP: {sum(p.numel() for p in model.parameters())} weights, {len(i_train)} training gratings x "
          f"{len(optical)} optical points, on {helpers.DEVICE}")

    train(model, units[i_train], points[i_train], units[i_val], points[i_val], optical, epochs=epochs)

    def fit(observed):
        return helpers.from_unit(search(model, observed, units[i_train], points[i_train], optical, lo, hi)
                                 .cpu().numpy(), lo, hi)

    truth = data["params"][i_test]
    predicted = fit(points[i_test])
    helpers.print_errors(predicted, truth, title="   test, ideal simulations, mean |error| (nm)")
    torch.manual_seed(7)
    with_defects = helpers.process_maps(maps[i_test], **helpers.BENCH)
    helpers.print_errors(fit(as_points(with_defects)), truth,
                         title="   test, simulations with bench defects, mean |error| (nm)")
    helpers.plot_predictions(truth, predicted, colour=helpers.SAFFRON, title="Dense MLP on the test set (nm)",
                             path=helpers.ROOT/"figures"/"mlp_dense_test.png")

    measured = torch.tensor(helpers.load_measurement(), device=helpers.DEVICE)
    value = fit(as_points(measured[None]))[0]
    print("   measured sample: " + ", ".join(f"{n} = {v:.1f} nm" for n, v in zip("Pwh", value))
          + f"   (design: {helpers.DESIGN[0]:.0f}, {helpers.DESIGN[1]:.0f}, {helpers.DESIGN[2]:.0f})")

    path = helpers.ROOT/"models"/"mlp_dense.pt"
    path.parent.mkdir(exist_ok=True)
    torch.save(dict(weights=model.state_dict(), lo=lo, hi=hi, wavelengths=data["wavelengths"],
                    angles=data["angles"]), path)
    print(f"   model: {path}")
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    run(parser.parse_args().epochs)
