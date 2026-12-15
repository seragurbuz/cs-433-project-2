"""Find a grating with the measured polarization responses."""
import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits

from .model import bound_geometry, decode_geometry, encode_geometry, optical_grid, paired_maps

LIBRARY_SIZE = 16384
INVERSE_STEPS = 80


def query_distances(training, queries):
    """Same standardized mean-squared map distance as the established inverse solver.

    Summing in pixel blocks avoids allocating a dense training-by-training matrix,
    which the solver never uses. All statistics are fitted on training maps.
    """
    x = training.reshape(len(training), -1)
    q = queries.reshape(len(queries), -1)
    out = np.zeros((len(q), len(x)), dtype=np.float64)
    with threadpool_limits(limits=2, user_api="blas"):
        for j in range(0, x.shape[1], 512):
            train_block = x[:, j:j+512].astype(np.float64)
            test_block = q[:, j:j+512].astype(np.float64)
            center = train_block.mean(axis=0)
            scale = np.maximum(train_block.std(axis=0), 1e-8)
            train_block -= center
            train_block /= scale
            test_block -= center
            test_block /= scale
            out += np.sum(train_block * train_block, axis=1)[None, :]
            out += np.sum(test_block * test_block, axis=1)[:, None]
            out -= 2 * (test_block @ train_block.T)
    return np.maximum(out / x.shape[1], 0.)


def closest(distances):
    return np.argsort(distances, axis=1, kind="stable")[:, :4].copy()


def residuals(model, candidates, points, measured, channels):
    n, k, _ = candidates.shape
    coords = points.repeat(n*k, 1)
    geom = candidates.reshape(-1, 3).repeat_interleave(len(points), 0)
    powers = model(geom, coords)[:, channels].reshape(n, k, len(points), len(channels))
    return (powers - measured[:, None]).square().mean(dim=(-1,-2))


def invert(model, starts, measurements, coords, ranking, pixel_batches, channels):
    # Candidate positions live in normalized (period, fill fraction, height) space.
    candidates = nn.Parameter(starts.clone())
    bound_geometry(candidates)
    opt = torch.optim.Adam([candidates], lr=.012)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, INVERSE_STEPS, eta_min=.001)
    rows = torch.arange(len(starts), device=coords.device)
    with torch.no_grad():
        best, idx = residuals(model, candidates, coords[ranking], measurements[:, ranking], channels).min(1)
        best_geom = candidates[rows, idx].clone()
    for step, pixels in enumerate(pixel_batches, 1):
        opt.zero_grad(set_to_none=True)
        loss = residuals(model, candidates, coords[pixels], measurements[:, pixels], channels)
        loss.sum().backward()
        opt.step()
        bound_geometry(candidates)
        lr.step()
        if step % 10 == 0:
            with torch.no_grad():
                error, idx = residuals(model, candidates, coords[ranking], measurements[:, ranking], channels).min(1)
                best_geom = torch.where((error < best)[:, None], candidates[rows, idx], best_geom)
                best = torch.minimum(best, error)
    return decode_geometry(best_geom).cpu().numpy(), best.sqrt().cpu().numpy()


@torch.no_grad()
def synthetic_maps(model, shapes, points):
    """Evaluate the optical model in chunks, preserving candidate and pixel order."""
    chunks = []
    for group in shapes.split(max(1, 16384 // len(points))):
        powers = model(group.repeat_interleave(len(points), dim=0), points.repeat(len(group), 1))
        chunks.append(powers.reshape(len(group), len(points), 2))
    return torch.cat(chunks)


@torch.no_grad()
def library_starts(model, observed, coords, grid, device):
    # A fixed Sobol design covers the geometry box without using query labels.
    shapes = torch.quasirandom.SobolEngine(3, scramble=True, seed=433).draw(LIBRARY_SIZE).to(device)
    bound_geometry(shapes)
    pixels = grid[::20, ::6].flatten()
    spectra = synthetic_maps(model, shapes, coords[pixels]).flatten(1)
    distances = torch.cdist(observed[:, pixels].flatten(1), spectra)
    # Keep six distinct basins. Distance is measured in normalized geometry space.
    choices = []
    for _ in range(6):
        selected = shapes[distances.argmin(1)]
        choices.append(selected)
        distances.masked_fill_(torch.cdist(selected, shapes) < .12, torch.inf)
    return torch.stack(choices, dim=1)


def invert_starts(model, starts, observed, coords, grid, device):
    batch = 5
    gen = torch.Generator(device=device).manual_seed(43)
    rank = grid[::5, ::2].flatten()
    estimates = []
    for i in range(0, len(starts), batch):
        samples = torch.randint(len(coords), (80, 192), generator=gen, device=device)
        geom, _ = invert(model, starts[i:i+batch], observed[i:i+batch], coords, rank, samples, [0, 1])
        estimates.append(geom)
    return np.concatenate(estimates)


def refine(model, initial, observed, coords, grid, device):
    pixels = grid[::10, ::4].flatten()
    points = coords[pixels]
    shapes = encode_geometry(torch.as_tensor(initial, dtype=torch.float32, device=device))
    estimates = []
    for start in range(0, len(shapes), 12):
        units = torch.nn.Parameter(shapes[start:start+12].clone())
        measurements = observed[start:start+len(units), pixels]
        opt = torch.optim.Adam([units], lr=.004)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 48, eta_min=.00015)
        best_loss = torch.full((len(units),), torch.inf, device=device)
        best = units.detach().clone()
        for step in range(49):
            prediction = model(units.repeat_interleave(len(points), 0), points.repeat(len(units), 1))
            prediction = prediction.reshape(len(units), len(points), 2)
            error = torch.nn.functional.huber_loss(prediction, measurements, delta=.07, reduction="none")
            score = error.mean(dim=(1, 2))
            with torch.no_grad():
                best = torch.where((score < best_loss)[:, None], units, best)
                best_loss = torch.minimum(best_loss, score)
            if step == 48:
                break
            opt.zero_grad(set_to_none=True)
            score.sum().backward()
            opt.step()
            bound_geometry(units)
            scheduler.step()
        estimates.append(decode_geometry(best).cpu().numpy())
    return np.concatenate(estimates)


def solve(model, fold, device, nearest_references):
    model.to(device).eval().requires_grad_(False)
    coords = optical_grid(fold, device)
    grid = torch.arange(len(coords), device=device).reshape(len(fold.wavelengths), len(fold.angles))
    observed = paired_maps(fold.query_maps, device)
    train = encode_geometry(torch.as_tensor(fold.train_y, dtype=torch.float32, device=device))
    starts = train[torch.as_tensor(nearest_references, device=device)]
    library = library_starts(model, observed, coords, grid, device)
    initial = invert_starts(model, torch.cat((starts, library), dim=1), observed, coords, grid, device)
    return refine(model, initial, observed, coords, grid, device)
