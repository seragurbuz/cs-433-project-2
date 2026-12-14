"""Wavelength CNN for the grating geometry (P, w, h) from paired TE and TM maps.

The single CNN shares its training loop and loss with mlp.py and predicts error bars.
The optional ensemble averages three independent point predictions in nanometers.
Each angle contributes a TE trace and a TM trace. The filters slide along wavelength and mix all angles.

    python cnn.py                      train one CNN with simulated bench effects (default)
    python cnn.py --plain              train with pixel noise and small gain changes
    python cnn.py --epochs 10          shorter training, to try the script
    python cnn.py --ensemble           train and evaluate the three wavelength CNNs
    python cnn.py --ensemble --load    evaluate the saved ensemble without retraining

The single CNN and ensemble write separate checkpoints and figures.
"""
import argparse
import copy
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import helpers
from mlp import run

EPOCHS = 100
LEARNING_RATE = 2e-3
WEIGHT_DECAY = 1e-4
WIDTH = 64                              # number of filters in each residual block

# Seed, filters, epochs and peak learning rate from the wavelength comparison.
MEMBERS = ((72, 64, 400, 0.0018), (71, 48, 250, 0.0018), (73, 48, 350, 0.0014))


class ResidualBlock(nn.Module):
    """Refine each spectral feature while retaining the original signal."""

    def __init__(self, width):
        super().__init__()
        self.fn = nn.Sequential(
            nn.Conv1d(width, width, 3, padding=1), nn.SiLU(),
            nn.Conv1d(width, width, 3, padding=1))

    def forward(self, x):
        return x + 0.35 * self.fn(x)


class WavelengthCNN(nn.Module):
    """Shared spectral encoder and regression head."""

    def __init__(self, pixel_mean, pixel_std, width, outputs):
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
            nn.Linear(64, outputs))

    def forward(self, maps):
        """Take paired maps [N, 2, wavelength, angle] and return raw network outputs."""
        normalized = (maps - self.pixel_mean)/self.pixel_std
        # Channels ordered TE(0°), TM(0°), TE(2°), TM(2°), ... with wavelength last.
        traces = normalized.permute(0, 3, 1, 2).flatten(1, 2)
        return self.head(self.encoder(traces).flatten(1))


class GeometryCNN(WavelengthCNN):
    """Predict normalized P, w/P and h and their variances for the shared MLP trainer."""

    def __init__(self, pixel_mean, pixel_std, width=WIDTH, n_outputs=3):
        super().__init__(pixel_mean, pixel_std, width, 2*n_outputs)

    def forward(self, maps):
        value, raw = super().forward(maps).chunk(2, dim=1)
        return value, F.softplus(raw) + 1e-6


def encode(params):
    """Scale the three ensemble targets as in the direct regression experiment."""
    p, w, h = params.T
    return torch.stack(((p-600)/225, (w/p-0.5)/0.17, (h-650)/320), dim=1)


def decode(prediction):
    """Convert an individual prediction to nm and enforce the simulated geometry bounds."""
    p = (prediction[:, 0]*225 + 600).clamp(200, 1000)
    fill = (prediction[:, 1]*0.17 + 0.5).clamp(0.2, 0.8)
    w = torch.minimum((p*fill).clamp_min(60), p-60)
    h = (prediction[:, 2]*320 + 650).clamp(100, 1200)
    return torch.stack((p, w, h), dim=1)


class Ensemble(nn.Module):
    """Average the physical predictions. The spread describes member disagreement only."""

    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, maps):
        # Width depends on both period and fill, so decode before averaging.
        predictions = torch.stack([decode(model(maps)) for model in self.members])
        return predictions.mean(0), predictions.std(0, unbiased=False)


def train_member(maps, params, train, valid, augmentation, seed, width, epochs, peak):
    """Fit one point regressor, selecting the lowest validation MAE in nm."""
    torch.manual_seed(seed)
    device = maps.device
    mean = maps[train].mean(0)
    std = maps[train].std(0).clamp_min(0.025)
    model = WavelengthCNN(mean, std, width, 3).to(device)
    targets = encode(params)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.01, fused=maps.is_cuda)
    with torch.random.fork_rng(devices=[device] if maps.is_cuda else []):
        torch.manual_seed(123)
        validation = helpers.process_maps(maps[valid], **augmentation)

    def step(batch, ids):
        optimizer.zero_grad(set_to_none=True)
        loss = F.smooth_l1_loss(model(batch), targets[ids], beta=0.08)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()

    # Reproduce the three warm-up updates from the original CUDA training loop.
    batch_size = 160
    for ids in train[:3*batch_size].split(batch_size):
        step(helpers.process_maps(maps[ids], **augmentation), ids)
    best = math.inf
    for epoch in range(1, epochs+1):
        cosine = (1 + math.cos(math.pi*epoch/epochs))/2
        optimizer.param_groups[0]["lr"] = peak*min(epoch/8, 1)*(0.015 + 0.985*cosine)
        model.train()
        order = train[torch.randperm(len(train), device=device)]
        for group in order.split(5*batch_size):
            augmented = helpers.process_maps(maps[group], **augmentation)
            for batch, ids in zip(augmented.split(batch_size), group.split(batch_size)):
                step(batch, ids)

        if epoch % 10 == 0 or epoch == epochs:
            model.eval()
            with torch.no_grad():
                error = (decode(model(validation)) - params[valid]).abs().mean().item()
            if not math.isfinite(error):
                raise RuntimeError(f"Nonfinite validation MAE for seed {seed}")
            if error < best:
                best, weights = error, copy.deepcopy(model.state_dict())
            if epoch % 50 == 0 or epoch == epochs:
                print(f"   seed {seed}, epoch {epoch}/{epochs}, best validation MAE {best:.2f} nm", flush=True)
    model.load_state_dict(weights)
    return model


def load_ensemble(path, device=helpers.DEVICE):
    """Restore the three CNNs without needing simulation data."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    weights = state["weights"]
    members = [WavelengthCNN(weights[f"members.{i}.pixel_mean"], weights[f"members.{i}.pixel_std"], width, 3)
               for i, (_, width, _, _) in enumerate(state["settings"])]
    model = Ensemble(members)
    model.load_state_dict(weights)
    return model.to(device).eval()


def report(predicted, truth, label):
    """Report the error per dimension and the fraction of gratings passing all three tolerances."""
    helpers.print_errors(predicted, truth, title=f"   test, {label}, mean |error| (nm)")
    passed = np.all(np.abs(predicted - truth) <= 20, axis=1)
    print(f"   all dimensions within 20 nm: {passed.sum()}/{len(passed)} ({100*passed.mean():.1f} %)")


def run_ensemble(plain=False, epochs=None, load=False):
    """Train or load the ensemble, score the common test set and predict the measured sample."""
    name = "cnn1d_ensemble" + ("_plain" if plain else "") + (f"_{epochs}epochs" if epochs else "")
    path = helpers.ROOT/"models"/f"{name}.pt"
    if load and not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run the same command without --load to train the ensemble.")
    data = helpers.load_simulations()
    maps = torch.as_tensor(data["maps"], device=helpers.DEVICE)
    params = torch.as_tensor(data["params"], dtype=torch.float32, device=helpers.DEVICE)
    train, valid, test = [torch.as_tensor(i, device=maps.device) for i in helpers.split(len(maps))]
    if load:
        model = load_ensemble(path)
        mean = model.members[0].pixel_mean
        if mean.shape != maps.shape[1:] or not torch.allclose(mean, maps[train].mean(0), atol=1e-6):
            raise ValueError("The saved ensemble's training maps differ from the current simulation split.")
    else:
        augmentation = helpers.PLAIN if plain else helpers.BENCH
        settings = [(seed, width, epochs or length, peak) for seed, width, length, peak in MEMBERS]
        print(f"Ensemble: {len(train)} training maps, on {maps.device}")
        model = Ensemble([train_member(maps, params, train, valid, augmentation, *s) for s in settings]).eval()
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(weights=model.state_dict(), settings=settings, augmentation=augmentation,
                        wavelengths=torch.as_tensor(data["wavelengths"]), angles=torch.as_tensor(data["angles"])), path)
    print(f"   model: {path}")
    with torch.no_grad():
        truth = params[test].cpu().numpy()
        predicted = model(maps[test])[0].cpu().numpy()
        report(predicted, truth, "ideal simulations")
        torch.manual_seed(7)
        distorted = helpers.process_maps(maps[test], **helpers.BENCH)
        report(model(distorted)[0].cpu().numpy(), truth, "simulations with bench defects")
        helpers.plot_predictions(truth, predicted, colour=helpers.TURQUOISE, title="CNN ensemble on the test set (nm)",
                                 path=helpers.ROOT/"figures"/f"{name}_test.png")

        measured, replaced = helpers.fill_missing(helpers.load_measurement(), model.members[0].pixel_mean)
        value, spread = model(torch.as_tensor(measured[None], device=maps.device))
        print(f"   measured sample ({100*replaced:.1f} % replaced), mean and member spread in nm: "
              + ", ".join(f"{n} = {v:.1f} (spread {s:.1f})" for n, v, s in zip("Pwh", value[0], spread[0])))
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plain", action="store_true", help="train with pixel noise and small gain changes")
    parser.add_argument("--epochs", type=int, help="override epochs per network (single 100, ensemble 400/250/350)")
    parser.add_argument("--ensemble", action="store_true", help="average three wavelength CNNs in nm")
    parser.add_argument("--load", action="store_true", help="evaluate the matching saved ensemble without training")
    args = parser.parse_args()
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.load and not args.ensemble:
        parser.error("--load requires --ensemble")
    if args.ensemble:
        run_ensemble(args.plain, args.epochs, args.load)
    else:
        run(GeometryCNN, "CNN1D", helpers.PLAIN if args.plain else helpers.BENCH, epochs=args.epochs or EPOCHS,
            lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, report_every=10)


if __name__ == "__main__":
    main()
