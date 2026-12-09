"""Recover period, ridge width, and height from paired transmission scans."""
from types import SimpleNamespace

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .model import ANGLES, WAVES, bound_geometry, decode_geometry, encode_geometry, optical_grid


def _distances(training, queries):
    """Compare squared map distances after scaling each pixel using training statistics."""
    train = training.reshape(len(training), -1)
    query = queries.reshape(len(queries), -1)
    distances = np.zeros((len(query), len(train)), dtype=np.float64)
    # Process pixel blocks so the distance calculation needs less temporary memory.
    with threadpool_limits(limits=2, user_api="blas"):
        for start in range(0, train.shape[1], 512):
            x = train[:, start:start + 512].astype(np.float64)
            q = query[:, start:start + 512].astype(np.float64)
            center = x.mean(axis=0)
            scale = np.maximum(x.std(axis=0), 1e-8)
            x -= center
            x /= scale
            q -= center
            q /= scale
            distances += np.sum(x * x, axis=1)[None, :]
            distances += np.sum(q * q, axis=1)[:, None]
            distances -= 2 * (q @ x.T)
    return np.maximum(distances / train.shape[1], 0.)


@torch.no_grad()
def _library_starts(model, observed, coords, grid, wavelength_stride, angle_stride):
    """Keep six separated candidate geometries from a library of 16,384 Sobol samples."""
    shapes = torch.quasirandom.SobolEngine(3, scramble=True, seed=433).draw(16384).to(coords.device)
    bound_geometry(shapes)
    pixels = grid[::wavelength_stride, ::angle_stride].flatten()
    points = coords[pixels]
    spectra = []
    for group in shapes.split(16384 // len(points)):
        response = model(group.repeat_interleave(len(points), dim=0), points.repeat(len(group), 1))
        spectra.append(response.reshape(len(group), -1))
    distances = torch.cdist(observed[:, pixels].flatten(1), torch.cat(spectra))
    choices = []
    for _ in range(6):
        selected = shapes[distances.argmin(1)]
        choices.append(selected)
        # Spread the starts across different parts of the normalized geometry space.
        distances.masked_fill_(torch.cdist(selected, shapes) < .12, torch.inf)
    return torch.stack(choices, dim=1)


def _residuals(model, candidates, points, measured):
    """Return one MSE per query and candidate, averaged over points and polarizations."""
    n, k, _ = candidates.shape
    units = candidates.reshape(n*k, 3).repeat_interleave(len(points), 0)
    powers = model(units, points.repeat(n*k, 1))[:, [0, 1]].reshape(n, k, len(points), 2)
    return (powers - measured[:, None]).square().mean(dim=(-1, -2))


def _fit_candidates(model, starts, observed, coords, ranking, samples):
    """Fit every start and keep the best geometry found for each query."""
    candidates = torch.nn.Parameter(starts.clone())
    bound_geometry(candidates)
    optimizer = torch.optim.Adam([candidates], lr=.012)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 80, eta_min=.001)
    rows = torch.arange(len(starts), device=coords.device)
    with torch.no_grad():
        best, idx = _residuals(model, candidates, coords[ranking], observed[:, ranking]).min(1)
        best_geom = candidates[rows, idx].clone()
    for step, pixels in enumerate(samples, 1):
        optimizer.zero_grad(set_to_none=True)
        score = _residuals(model, candidates, coords[pixels], observed[:, pixels])
        score.sum().backward()
        optimizer.step()
        bound_geometry(candidates)
        schedule.step()
        # A fixed ranking grid makes scores comparable across random update batches.
        if step % 10 == 0:
            with torch.no_grad():
                error, idx = _residuals(model, candidates, coords[ranking], observed[:, ranking]).min(1)
                best_geom = torch.where((error < best)[:, None], candidates[rows, idx], best_geom)
                best = torch.minimum(best, error)
    return decode_geometry(best_geom)


def _refine(model, dimensions, measured, points):
    """Refine each best candidate for 48 updates using the paired Huber objective."""
    units = torch.nn.Parameter(encode_geometry(dimensions).clone())
    optimizer = torch.optim.Adam([units], lr=.004)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 48, eta_min=.00015)
    best_loss = torch.full((len(units),), torch.inf, device=points.device)
    best = units.detach().clone()
    for step in range(49):
        prediction = model(units.repeat_interleave(len(points), 0), points.repeat(len(units), 1))
        # Huber loss reduces the influence of points with unusually large residuals.
        errors = torch.nn.functional.huber_loss(prediction.reshape_as(measured), measured,
                                                delta=.07, reduction="none")
        score = errors.mean(dim=(1, 2))
        with torch.no_grad():
            best = torch.where((score < best_loss)[:, None], units, best)
            best_loss = torch.minimum(best_loss, score)
        if step == 48:
            break
        optimizer.zero_grad(set_to_none=True)
        score.sum().backward()
        optimizer.step()
        bound_geometry(units)
        schedule.step()
    return decode_geometry(best)


def recover(model, train_geometry, train_maps, query_maps, device, *, wavelengths=WAVES, angles=ANGLES,
            wavelength_strides=(20, 5, 10), angle_strides=(6, 2, 4)):
    """Return one [period, width, height] row in nm for each query.

    Each scan mapping holds TE and TM arrays of shape [gratings, wavelengths, angles]
    in fractions of incident power. Candidate starts come from nearby training scans
    and a Sobol library. The optimizer updates the geometries with the model weights fixed.

    The strides select points for the candidate library, ranking, and refinement grids.
    Keep the archived query order to reproduce the same random coordinate batches.
    """
    train_geometry = np.asarray(train_geometry)
    ntrain, nquery = len(train_geometry), len(query_maps["TE"])
    if train_geometry.shape != (ntrain, 3) or ntrain < 4 or nquery == 0:
        raise ValueError("Expected at least four training geometries with three dimensions and one query")
    for mapping, n in ((train_maps, ntrain), (query_maps, nquery)):
        if any(np.shape(mapping[p]) != (n, len(wavelengths), len(angles)) for p in ("TE", "TM")):
            raise ValueError("TE and TM maps must match the supplied wavelength and angle axes")
    distances = sum(_distances(train_maps[p], query_maps[p]) for p in ("TE", "TM"))
    near = np.argsort(distances, axis=1, kind="stable")[:, :4].copy()
    reference = encode_geometry(torch.as_tensor(train_geometry, dtype=torch.float32, device=device))
    starts = reference[torch.as_tensor(near, device=device)]
    # Match optical_grid's point order and put TE/TM in the last dimension.
    observed = np.stack([query_maps[p].reshape(nquery, -1) for p in ("TE", "TM")], axis=-1)
    observed = torch.as_tensor(observed, dtype=torch.float32, device=device)
    model.to(device).eval().requires_grad_(False)
    coords = optical_grid(SimpleNamespace(wavelengths=wavelengths, angles=angles), device)
    grid = torch.arange(len(coords), device=device).reshape(len(wavelengths), len(angles))
    library_waves, ranking_waves, refinement_waves = wavelength_strides
    library_angles, ranking_angles, refinement_angles = angle_strides
    starts = torch.cat((starts, _library_starts(model, observed, coords, grid, library_waves, library_angles)), dim=1)
    ranking = grid[::ranking_waves, ::ranking_angles].flatten()
    generator = torch.Generator(device=device).manual_seed(43)
    guesses = []
    for start in range(0, nquery, 5):
        samples = torch.randint(len(coords), (80, 192), generator=generator, device=device)
        batch = slice(start, start + 5)
        guesses.append(_fit_candidates(model, starts[batch], observed[batch], coords, ranking, samples))
    guesses = torch.cat(guesses)
    pixels = grid[::refinement_waves, ::refinement_angles].flatten()
    result = []
    for start in range(0, nquery, 12):
        batch = slice(start, start + 12)
        result.append(_refine(model, guesses[batch], observed[batch, pixels], coords[pixels]))
    return torch.cat(result).cpu().numpy()
