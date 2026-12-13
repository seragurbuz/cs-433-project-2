"""MLP: from the two transmission maps (TE, TM) to the geometry (P, w, h) of the grating, with an error bar.

The map is flattened into one long vector (2 x 151 x 41 = 12 382 numbers) and goes through fully connected layers.
The network returns, for each of P, w/P and h, a value and a variance: it says how sure it is.

    python mlp.py                 train with the defects of an optical bench added to the simulations (default)
    python mlp.py --plain         train with pixel noise and small gain changes
    python mlp.py --epochs 20     shorter training, to try the script

Writes models/mlp.pt and figures/mlp_test.png, and prints the prediction for the measured sample.
The step-by-step version is tutorial/1_mlp.ipynb; the theory is tutorial/1_mlp_theory.pdf.
"""
import argparse
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import helpers

EPOCHS = 300
BATCH = 64
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-2
HIDDEN = (1024, 512, 256)          # sizes of the hidden layers
DROPOUT = 0.1


class GeometryMLP(nn.Module):
    """Flatten paired maps and use fully connected layers to predict P, w/P and h with one variance per target.

    The training targets are scaled to [0, 1].
    """

    def __init__(self, pixel_mean, pixel_std, hidden=HIDDEN, dropout=DROPOUT, n_outputs=3):
        super().__init__()
        self.register_buffer("pixel_mean", pixel_mean)          # saved with the model, not trained
        self.register_buffer("pixel_std", pixel_std)
        layers, size = [], pixel_mean.numel()
        for width in hidden:
            layers += [nn.Linear(size, width), nn.LayerNorm(width), nn.GELU(), nn.Dropout(dropout)]
            size = width
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(size, 2*n_outputs)                # first half: values, second half: variances

    def forward(self, maps):
        """Take paired maps [N, 2, wavelength, angle] and return values and variances, each [N, 3] by default."""
        pixels = ((maps - self.pixel_mean)/self.pixel_std).flatten(1)
        value, raw = self.head(self.body(pixels)).chunk(2, dim=1)
        return value, F.softplus(raw) + 1e-6                    # softplus keeps the variance positive


def train(model, x_train, y_train, x_val, y_val, augmentation, epochs=EPOCHS, batch=BATCH, lr=LEARNING_RATE,
          weight_decay=WEIGHT_DECAY, report_every=50):
    """Train a network that predicts values and variances. Keep the weights with the lowest validation MAE
    averaged over the normalized P, w/P and h targets.

    The loss is the plain squared error during the first tenth of the training, then the Gaussian negative
    log-likelihood: (value - truth)^2 / variance + log(variance). Starting directly with the second one is
    unstable, because the network can lower its loss by announcing a huge variance instead of learning.
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps = epochs*math.ceil(len(x_train)/batch)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, lr, total_steps=steps)
    # The validation maps get the same defects as the training maps, drawn once, so that the model that is kept
    # is the one that resists them.
    generator_state = torch.random.get_rng_state()
    torch.manual_seed(123)
    x_val = helpers.process_maps(x_val, **augmentation)
    torch.random.set_rng_state(generator_state)

    best_error, best_weights, start = np.inf, None, time.time()
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(x_train), device=x_train.device)
        for i in range(0, len(x_train), batch):
            chosen = order[i:i + batch]
            value, variance = model(helpers.process_maps(x_train[chosen], **augmentation))
            if epoch < epochs//10:
                loss = F.mse_loss(value, y_train[chosen])
            else:
                loss = F.gaussian_nll_loss(value, y_train[chosen], variance)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
        error = (predict(model, x_val)[0] - y_val).abs().mean().item()
        if error < best_error:
            best_error = error
            best_weights = {name: weights.clone() for name, weights in model.state_dict().items()}
        if (epoch + 1) % report_every == 0 or epoch + 1 == epochs:
            print(f"   epoch {epoch + 1}/{epochs}: validation error {error:.4f} (best {best_error:.4f}), "
                  f"{time.time() - start:.0f} s", flush=True)
    model.load_state_dict(best_weights)
    return model


@torch.no_grad()
def predict(model, maps, batch=200):
    """Return predictions and standard deviations in normalized target units."""
    model.eval()
    outputs = [model(maps[i:i + batch]) for i in range(0, len(maps), batch)]
    return torch.cat([value for value, _ in outputs]), torch.cat([variance for _, variance in outputs]).sqrt()


def predict_nm(model, maps, lo, hi):
    """P, w, h and their error bars in nm, as numpy arrays [N, 3]."""
    value, sigma = predict(model, maps)
    return helpers.from_unit(value.cpu().numpy(), lo, hi, sigma=sigma.cpu().numpy())


def run(make_model, name, augmentation, **training):
    """The whole experiment, shared with cnn.py: data, training, test on simulations, prediction of the measurement.
    make_model(pixel_mean, pixel_std) builds the network."""
    torch.manual_seed(0)
    data = helpers.load_simulations()
    lo, hi = helpers.box_limits(data["box"])
    maps = torch.tensor(data["maps"], device=helpers.DEVICE)
    targets = torch.tensor(helpers.to_unit(data["params"], lo, hi), dtype=torch.float32, device=helpers.DEVICE)
    i_train, i_val, i_test = helpers.split(len(maps))
    pixel_mean, pixel_std = helpers.pixel_statistics(maps[i_train])
    model = make_model(pixel_mean, pixel_std).to(helpers.DEVICE)
    print(f"{name}: {sum(p.numel() for p in model.parameters())/1e6:.1f} million weights, "
          f"{len(i_train)} training maps, on {helpers.DEVICE}")

    train(model, maps[i_train], targets[i_train], maps[i_val], targets[i_val], augmentation, **training)

    truth = data["params"][i_test]
    predicted, sigma = predict_nm(model, maps[i_test], lo, hi)
    helpers.print_errors(predicted, truth, title="   test, ideal simulations, mean |error| (nm)")
    # Both training presets use the same bench effects for this second test.
    torch.manual_seed(7)
    with_defects = helpers.process_maps(maps[i_test], **helpers.BENCH)
    helpers.print_errors(predict_nm(model, with_defects, lo, hi)[0], truth,
                         title="   test, simulations with bench defects, mean |error| (nm)")
    helpers.plot_predictions(truth, predicted, sigma, colour=helpers.TURQUOISE, title=f"{name} on the test set (nm)",
                             path=helpers.ROOT/"figures"/f"{name.lower()}_test.png")

    measured, replaced = helpers.fill_missing(helpers.load_measurement(), pixel_mean)
    value, sigma = predict_nm(model, torch.tensor(measured[None], device=helpers.DEVICE), lo, hi)
    print(f"   measured sample ({100*replaced:.1f} % of the pixels were missing): "
          + ", ".join(f"{n} = {v:.1f} +- {s:.1f} nm" for n, v, s in zip("Pwh", value[0], sigma[0]))
          + f"   (design: {helpers.DESIGN[0]:.0f}, {helpers.DESIGN[1]:.0f}, {helpers.DESIGN[2]:.0f})")

    path = helpers.ROOT/"models"/f"{name.lower()}.pt"
    path.parent.mkdir(exist_ok=True)
    torch.save(dict(weights=model.state_dict(), lo=lo, hi=hi, wavelengths=data["wavelengths"],
                    angles=data["angles"]), path)
    print(f"   model: {path}")
    return model


def arguments(default_epochs):
    """Parse the epoch count and augmentation preset shared by the MLP and CNN scripts."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--plain", action="store_true", help="use pixel noise and up to 5%% gain variation")
    parser.add_argument("--epochs", type=int, default=default_epochs)
    return parser.parse_args()


if __name__ == "__main__":
    args = arguments(EPOCHS)
    run(GeometryMLP, "MLP", helpers.PLAIN if args.plain else helpers.BENCH, epochs=args.epochs)
