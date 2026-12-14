"""Train a single architecture or the full set using the 2D reference procedure."""

import argparse
import math
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

from . import helpers
from .models import SINGLES, make_model

EPOCHS = 100
BATCH = 64
LEARNING_RATE = 0.002
WEIGHT_DECAY = 0.0001


def train(
    model,
    x_train,
    y_train,
    x_val,
    y_val,
    augmentation,
    epochs=EPOCHS,
    batch=BATCH,
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
    report_every=50,
):
    """Train a network that predicts values and variances. Keep the weights with the lowest validation MAE
    averaged over the normalized P, w/P and h targets.

    The loss is the plain squared error during the first tenth of the training, then the Gaussian negative
    log-likelihood: (value - truth)^2 / variance + log(variance). Starting directly with the second one is
    unstable, because the network can lower its loss by announcing a huge variance instead of learning.
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps = epochs * math.ceil(len(x_train) / batch)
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
            chosen = order[i : i + batch]
            value, variance = model(helpers.process_maps(x_train[chosen], **augmentation))
            if epoch < epochs // 10:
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
            print(
                f"   epoch {epoch + 1}/{epochs}: validation error {error:.4f} (best {best_error:.4f}), "
                f"{time.time() - start:.0f} s",
                flush=True,
            )
    model.load_state_dict(best_weights)
    return model


@torch.no_grad()
def predict(model, maps, batch=200):
    """Return predictions and standard deviations in normalized target units."""
    model.eval()
    outputs = [model(maps[i : i + batch]) for i in range(0, len(maps), batch)]
    return (
        torch.cat([value for value, _ in outputs]),
        torch.cat([variance for _, variance in outputs]).sqrt(),
    )


def predict_nm(model, maps, lo, hi):
    """P, w, h and their error bars in nm, as numpy arrays [N, 3]."""
    value, sigma = predict(model, maps)
    return helpers.from_unit(value.cpu().numpy(), lo, hi, sigma=sigma.cpu().numpy())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=SINGLES, default=list(SINGLES))
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--out", type=Path, default=helpers.ROOT / "models")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    data = helpers.load_simulations()
    lo, hi = helpers.box_limits(data["box"])
    maps = torch.as_tensor(data["maps"], device=helpers.DEVICE)
    targets = torch.as_tensor(
        helpers.to_unit(data["params"], lo, hi), dtype=torch.float32, device=helpers.DEVICE
    )
    tr, va, te = helpers.split(len(maps))
    stats = helpers.pixel_statistics(maps[tr])
    for name in args.models:
        path = args.out / (name + ".pt")
        if path.exists():
            print("Keeping", path)
            continue
        torch.manual_seed(0)
        model = make_model(name, *stats).to(helpers.DEVICE)
        print(name, sum(p.numel() for p in model.parameters()), "parameters")
        train(
            model,
            maps[tr],
            targets[tr],
            maps[va],
            targets[va],
            helpers.BENCH,
            epochs=args.epochs,
            report_every=10,
        )
        torch.save(
            dict(
                weights=model.cpu().state_dict(),
                model=name,
                seed=0,
                epochs=args.epochs,
                train=torch.tensor(tr),
                valid=torch.tensor(va),
                test=torch.tensor(te),
            ),
            path.with_suffix(".tmp"),
        )
        path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    main()
