"""Flow: from the two transmission maps (TE, TM) to the whole probability distribution of the parameters.

The MLP and the CNN give one answer with an error bar. The flow gives the posterior: every combination of
(P, w, h, a, b, k_scale) that is compatible with the map, and how likely each one is. The ridge index (a, b,
k_scale) is unknown as well, and so is the instrument: the flow learns six instrument settings together with the
grating, which is what makes it agree with the physical fit on the measured sample.

    python flow.py                     grating + instrument (12 unknowns), simulations of the "focused" box
    python flow.py --training fixed    another way of degrading the training maps (ideal, fixed, family, infer):
                                       ideal adds noise only, fixed adds the bench defects of helpers.BENCH,
                                       family draws a whole instrument (helpers.INSTRUMENT) at every step, and
                                       infer (the default) does the same and learns the instrument settings too
    python flow.py --no-instrument     the same as --training fixed
    python flow.py --box broad         another set of simulations (broad, medium, focused, narrow)
    python flow.py --epochs 10         shorter training, to try the script

Writes models/flow.pt, figures/flow_test.png and figures/flow_measurement.png, and prints the result for the
measured sample. Another training, box or seed adds its name to these files (models/flow_family.pt,
models/flow_seed1.pt, ...), so the default model is never overwritten. The step-by-step version is tutorial/3_flow.ipynb; the theory is tutorial/3_flow_theory.pdf.
"""
import argparse
import math
import time

import numpy as np
import torch
from torch import nn

import helpers

EPOCHS = 150
BATCH = 128
LEARNING_RATE = 1e-3
N_LAYERS = 8                    # coupling layers of the flow
CONTEXT = 128                   # size of the summary that the embedding network makes of a map
N_SAMPLES = 1000                # samples drawn from the posterior of each test map

# The six instrument settings that are inferred, and the range in which each one is drawn during training.
INSTRUMENT_NAMES = ["blur angle (deg)", "blur wavelength (nm)", "angle offset (deg)", "drop TE", "drop TM",
                    "stray light"]
INSTRUMENT_LO = torch.tensor([0.0, 0.0, -1.5, 0.0, 0.0, 0.0])
INSTRUMENT_HI = torch.tensor([2.0, 10.0, 1.5, 0.9, 0.9, 0.05])


class Embedding(nn.Module):
    """A small CNN that summarises a map [2, wavelength, angle] into CONTEXT numbers."""

    def __init__(self, pixel_mean, pixel_std, size=CONTEXT, widths=(32, 64, 96, 128), dropout=0.2):
        super().__init__()
        self.register_buffer("pixel_mean", pixel_mean)
        self.register_buffer("pixel_std", pixel_std)
        layers, channels = [nn.Conv2d(2, widths[0], 3, padding=1), nn.GELU()], widths[0]
        for width in widths:                                    # each step halves the map
            layers += [nn.Conv2d(channels, width, 3, stride=2, padding=1), nn.BatchNorm2d(width), nn.GELU()]
            channels = width
        self.convolutions = nn.Sequential(*layers, nn.AdaptiveAvgPool2d((4, 2)), nn.Flatten())
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(channels*8, 256), nn.GELU(), nn.Linear(256, size))

    def forward(self, maps):
        """Standardize the paired maps and return one context vector per map pair."""
        return self.head(self.convolutions((maps - self.pixel_mean)/self.pixel_std))


class AffineCoupling(nn.Module):
    """One invertible layer. The coordinates marked 1 in `kept` pass unchanged; the others are multiplied by
    exp(scale) and shifted, where scale and shift are computed from the kept coordinates and from the context."""

    def __init__(self, dim, kept, context, hidden=256):
        super().__init__()
        self.register_buffer("kept", kept)
        self.network = nn.Sequential(nn.Linear(dim + context, hidden), nn.GELU(), nn.Linear(hidden, hidden),
                                     nn.GELU(), nn.Linear(hidden, 2*dim))
        nn.init.zeros_(self.network[-1].weight)                 # the layer starts as the identity: stable start
        nn.init.zeros_(self.network[-1].bias)

    def scale_and_shift(self, unchanged, context):
        """Compute the transform for the coordinates that this layer updates."""
        scale, shift = self.network(torch.cat([unchanged, context], 1)).chunk(2, 1)
        scale = 2*torch.tanh(scale/2)                           # the factor exp(scale) stays between e^-2 and e^2
        return scale*(1 - self.kept), shift*(1 - self.kept)

    def forward(self, v, context):
        """Parameters -> noise. Also returns log |determinant| of the transformation."""
        scale, shift = self.scale_and_shift(v*self.kept, context)
        return v*self.kept + (1 - self.kept)*(v*torch.exp(scale) + shift), scale.sum(1)

    def inverse(self, z, context):
        """Noise -> parameters."""
        scale, shift = self.scale_and_shift(z*self.kept, context)
        return z*self.kept + (1 - self.kept)*(z - shift)*torch.exp(-scale)


class PosteriorFlow(nn.Module):
    """Learn the conditional distribution q(v | map) of parameters v given paired maps.

    v holds the physical parameters in logit coordinates, and z lives in the Gaussian base space.
    Training maps v to z to evaluate its likelihood. Sampling reverses this transform.
    """

    def __init__(self, pixel_mean, pixel_std, dim=6, n_layers=N_LAYERS, context=CONTEXT):
        super().__init__()
        self.dim = dim
        self.embedding = Embedding(pixel_mean, pixel_std, context)
        self.layers = nn.ModuleList()
        generator, orders = torch.Generator().manual_seed(0), []
        for i in range(n_layers):
            kept = torch.zeros(dim)
            kept[i % 2::2] = 1                                  # even coordinates, then odd ones, and so on
            self.layers.append(AffineCoupling(dim, kept, context))
            orders.append(torch.randperm(dim, generator=generator))
        self.register_buffer("orders", torch.stack(orders))     # the coordinates are shuffled before each layer

    def log_prob(self, v, maps):
        """log q(v | map), exactly, by the change-of-variables formula."""
        context = self.embedding(maps)
        z, log_determinant = v, 0.0
        for layer, order in zip(self.layers, self.orders):
            z, contribution = layer(z[:, order], context)
            log_determinant = log_determinant + contribution
        return -0.5*(z**2).sum(1) - 0.5*self.dim*math.log(2*math.pi) + log_determinant

    @torch.no_grad()
    def sample(self, maps, n):
        """n samples of v for each map: [N, n, dim]. Gaussian noise goes through the layers backwards."""
        context = self.embedding(maps).repeat_interleave(n, 0)
        z = torch.randn(len(context), self.dim, device=context.device)
        for layer, order in zip(reversed(self.layers), reversed(self.orders)):
            z = layer.inverse(z, context)
            z = z[:, torch.argsort(order)]                      # undo the shuffle
        return z.view(len(maps), n, self.dim)


def instrument_logit(values):
    """The drawn instrument settings (from helpers.process_maps) -> six numbers without limits, like the grating
    parameters."""
    settings = torch.cat([values["blur_angle"][:, None], values["blur_wavelength"][:, None],
                          values["shift_angle"][:, None], values["drop"], values["stray"][:, None]], 1)
    lo, hi = INSTRUMENT_LO.to(settings), INSTRUMENT_HI.to(settings)
    unit = ((settings - lo)/(hi - lo)).clamp(1e-4, 1 - 1e-4)
    return torch.log(unit/(1 - unit))


# How the simulated maps are degraded during training, for each variant.
TRAININGS = {"ideal": dict(noise=0.01), "fixed": helpers.BENCH, "family": helpers.INSTRUMENT,
             "infer": helpers.INSTRUMENT}


def observe(maps, v, training):
    """What the bench would record for simulated maps, for one training variant of TRAININGS (True means "infer",
    False "fixed"). With "infer", the settings that were drawn are appended to the parameters v, so the flow learns
    to recover them too."""
    training = {True: "infer", False: "fixed"}.get(training, training)
    if training != "infer":
        return helpers.process_maps(maps, **TRAININGS[training]), v
    maps, values = helpers.process_maps(maps, **helpers.INSTRUMENT, return_values=True)
    return maps, torch.cat([v, instrument_logit(values)], 1)


def train(flow, x_train, v_train, x_val, v_val, training, epochs=EPOCHS, batch=BATCH, lr=LEARNING_RATE,
          report_every=25):
    """Maximises log q(true parameters | map) on the training set; keeps the best model on the validation set."""
    optimizer = torch.optim.AdamW(flow.parameters(), lr=lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, lr, total_steps=epochs*math.ceil(len(x_train)/batch))
    generator_state = torch.random.get_rng_state()
    torch.manual_seed(1234)
    x_val, v_val = observe(x_val, v_val, training)      # one fixed draw of the defects for the validation
    torch.random.set_rng_state(generator_state)

    best_loss, best_weights, start = np.inf, None, time.time()
    for epoch in range(epochs):
        flow.train()
        order = torch.randperm(len(x_train), device=x_train.device)
        for i in range(0, len(x_train), batch):
            chosen = order[i:i + batch]
            maps, v = observe(x_train[chosen], v_train[chosen], training)
            loss = -flow.log_prob(v, maps).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(flow.parameters(), 5.0)
            optimizer.step()
            schedule.step()
        flow.eval()
        with torch.no_grad():
            loss = -sum(flow.log_prob(v_val[i:i + 500], x_val[i:i + 500]).sum().item()
                        for i in range(0, len(x_val), 500))/len(x_val)
        if loss < best_loss:
            best_loss = loss
            best_weights = {name: weights.clone() for name, weights in flow.state_dict().items()}
        if (epoch + 1) % report_every == 0 or epoch + 1 == epochs:
            print(f"   epoch {epoch + 1}/{epochs}: validation -log q {loss:+.3f} (best {best_loss:+.3f}), "
                  f"{time.time() - start:.0f} s", flush=True)
    flow.load_state_dict(best_weights)
    return flow


@torch.no_grad()
def posterior(flow, maps, n=N_SAMPLES, batch=50):
    """Samples of v for each map, as a numpy array [N, n, dim]."""
    flow.eval()
    return np.concatenate([flow.sample(maps[i:i + batch], n).cpu().numpy() for i in range(0, len(maps), batch)])


def instrument_settings(v):
    """The last six columns of the samples, back in physical units."""
    lo, hi = INSTRUMENT_LO.numpy(), INSTRUMENT_HI.numpy()
    return lo + (hi - lo)/(1 + np.exp(-v))


def plot_posterior(samples, names, path, title=""):
    """One histogram per parameter, with the median and the 95 % interval."""
    plt = helpers._style()
    fig, axes = plt.subplots(1, len(names), figsize=(3.2*len(names), 3.2))
    for ax, values, name in zip(axes, samples.T, names):
        low, median, high = np.percentile(values, [2.5, 50, 97.5])
        ax.hist(values, 60, color=helpers.COBALT, alpha=0.85)
        ax.axvline(median, color=helpers.RED, lw=1.5)
        ax.set_title(f"{name}\n{median:.4g}  [{low:.4g}, {high:.4g}]", fontsize=10)
        ax.set_yticks([])
        ax.locator_params(axis="x", nbins=4)                    # few ticks, so that their labels never touch
    if title:
        fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return helpers._finish(fig, path)


def run(box="focused", training="infer", epochs=EPOCHS, seed=0):
    """Train on simulations from one parameter box, test on held-out scans, and fit the measured sample.

    Report test MAE and 90% interval coverage, then report 95% intervals for the measurement.
    Save the trained flow and its parameter bounds for reuse.
    """
    infer_instrument = training == "infer"
    stem = "flow" + "".join(f"_{part}" for part, default in ((training, "infer"), (box, "focused"), (f"seed{seed}", "seed0"))
                            if part != default)
    torch.manual_seed(seed)
    data = helpers.load_index_simulations(box)
    lo, hi = helpers.box_limits(box, 6)
    maps = torch.tensor(data["maps"], device=helpers.DEVICE)
    v = torch.tensor(helpers.to_logit(data["params"], lo, hi), dtype=torch.float32, device=helpers.DEVICE)
    i_train, i_val, i_test = helpers.split(len(maps))
    pixel_mean, pixel_std = helpers.pixel_statistics(maps[i_train])
    flow = PosteriorFlow(pixel_mean, pixel_std, dim=12 if infer_instrument else 6).to(helpers.DEVICE)
    print(f"Flow: {sum(p.numel() for p in flow.parameters())/1e6:.1f} million weights, {len(i_train)} training maps "
          f"of the '{box}' box, training '{training}', {flow.dim} unknowns, on {helpers.DEVICE}")

    train(flow, maps[i_train], v[i_train], maps[i_val], v[i_val], training, epochs)

    # Test: each test map is "measured" by a bench drawn at random, then its posterior is sampled.
    torch.manual_seed(7)
    truth = data["params"][i_test]
    observed, _ = observe(maps[i_test], v[i_test], training)
    samples = helpers.from_logit(posterior(flow, observed)[..., :6], lo, hi)             # [N, n, 6]
    median = np.median(samples, 1)
    low, high = np.percentile(samples, [5, 95], 1)
    helpers.print_errors(median, truth, helpers.NAMES, "   test, mean |posterior median - truth|")
    inside = ((truth >= low) & (truth <= high)).mean(0)
    print("   test, truth inside the 90 % interval: " + ", ".join(f"{n} {100*c:.0f} %"
                                                                   for n, c in zip(helpers.NAMES, inside)))
    helpers.plot_predictions(truth[:, :3], median[:, :3], (high - low)[:, :3]/3.29, colour=helpers.COBALT,
                             title="Flow on the test set: posterior median (nm)",
                             path=helpers.ROOT/"figures"/f"{stem}_test.png")

    measured, _ = helpers.fill_missing(helpers.load_measurement(), pixel_mean)
    drawn = posterior(flow, torch.tensor(measured[None], device=helpers.DEVICE), n=5000)[0]
    grating = helpers.from_logit(drawn[:, :6], lo, hi)
    print("   measured sample, median and 95 % interval:")
    for name, values in zip(helpers.NAMES, grating.T):
        print(f"      {name:8s} {np.median(values):8.4g}   [{np.percentile(values, 2.5):.4g}, "
              f"{np.percentile(values, 97.5):.4g}]")
    names, shown = list(helpers.NAMES), grating
    if infer_instrument:
        instrument = instrument_settings(drawn[:, 6:])
        print("      instrument: " + ", ".join(f"{n} {np.median(s):.3g}" for n, s in zip(INSTRUMENT_NAMES, instrument.T)))
        names, shown = names + INSTRUMENT_NAMES, np.concatenate([grating, instrument], 1)
    plot_posterior(shown[:, :6], names[:6], helpers.ROOT/"figures"/f"{stem}_measurement.png",
                   "Posterior for the measured sample")

    path = helpers.ROOT/"models"/f"{stem}.pt"
    path.parent.mkdir(exist_ok=True)
    torch.save(dict(weights=flow.state_dict(), lo=lo, hi=hi, box=box, training=training, infer_instrument=infer_instrument,
                    wavelengths=data["wavelengths"], angles=data["angles"]), path)
    print(f"   model: {path}")
    return flow


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--box", default="focused", choices=list(helpers.GEOMETRY_BOXES))
    parser.add_argument("--training", default="infer", choices=list(TRAININGS),
                        help="how the training maps are degraded (default: infer)")
    parser.add_argument("--no-instrument", action="store_true", help="the same as --training fixed")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run(args.box, "fixed" if args.no_instrument else args.training, args.epochs, args.seed)
