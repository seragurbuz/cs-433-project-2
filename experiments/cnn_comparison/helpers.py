"""Simulation data, target transforms and bench augmentation shared by the three CNNs.

Adapted from helpers.py on main at 77c1641. Maps use the axis order
[grating, polarization (TE, TM), wavelength in nm, angle in degrees].
"""

import csv
import hashlib
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs" / "cnn_comparison"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WAVELENGTHS = np.arange(600.0, 1201.0, 4.0)
ANGLES = np.arange(0.0, 81.0, 2.0)
BENCH = dict(noise=0.01, level=0.35, shape=0.15, blur_angle=(0, 2), blur_wavelength=(0, 10))

# The reference split uses row indices. A different ordering changes the test set.
GEOMETRY_SHA256 = "2cd2e75e42531cdabe3b8344362e863d1100d65617117a85e34fbea55e826fb9"
CACHE_NAME = "aSiH_600-1200nm_151_0-80deg_41.npz"
MAP_SHAPE = (5000, 2, len(WAVELENGTHS), len(ANGLES))


def _check_geometry(params, source):
    digest = hashlib.sha256(np.asarray(params, dtype="<f8").tobytes()).hexdigest()
    if params.shape != (5000, 3) or digest != GEOMETRY_SHA256:
        raise ValueError(
            f"{source} must contain the 5000 reference aSiH geometries in their original order."
        )


def _positions(grid, wanted):
    indices = np.searchsorted(grid, wanted)
    if indices.max() >= len(grid) or not np.allclose(grid[indices], wanted):
        raise ValueError(
            "The source grid must cover 600–1200 nm every 4 nm and 0–80 degrees every 2 degrees."
        )
    return indices


def _read_pairs(folder):
    files = []
    for pol in ("TE", "TM"):
        table = folder / pol / "geometries.csv"
        if not table.exists():
            raise FileNotFoundError(
                f"Missing {table}. Download the paired aSiH dataset or set CNN_DATA_ROOT."
            )
        with table.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        params = np.array([[float(r[k]) for k in ("P_nm", "w_nm", "h_nm")] for r in rows])
        _check_geometry(params, table)
        paths = [table.parent / row["file"] for row in rows]
        missing = [p for p in paths if not p.is_file()]
        if missing:
            raise FileNotFoundError(
                f"Missing {len(missing)} of 5000 {pol} simulations, including {missing[0]}. "
                "See the README for the complete paired dataset."
            )
        files.append(paths)

    maps = np.empty(MAP_SHAPE, np.float32)
    print("Reading 5000 paired aSiH simulations for the first time ...", flush=True)
    for i, pair in enumerate(zip(*files)):
        for p, path in enumerate(pair):
            with np.load(path) as f:
                if (
                    not np.array_equal(f["geometry"], params[i])
                    or str(f["polarization"]) != ("TE", "TM")[p]
                ):
                    raise ValueError(f"Geometry or polarization mismatch in {path}")
                rows = _positions(f["wavelengths"], WAVELENGTHS)
                cols = _positions(f["angles"], ANGLES)
                order = f["orders"].tolist().index(0)
                maps[i, p] = f["T_orders"][rows[:, None], cols, order]
    return maps, params


def load_simulations():
    """Load the reference grid from cache or extract order zero from Dataset/aSiH."""
    root = Path(os.environ.get("CNN_DATA_ROOT", ROOT)).expanduser()
    cache = root / "cache" / CACHE_NAME
    cached = cache.is_file()
    if cached:
        with np.load(cache) as data:
            maps, params = data["maps"], data["params"]
        _check_geometry(params, cache)
    else:
        maps, params = _read_pairs(root / "Dataset" / "aSiH")
    if maps.shape != MAP_SHAPE or maps.dtype != np.float32 or not np.isfinite(maps).all():
        raise ValueError(
            f"Expected finite float32 maps of shape {MAP_SHAPE}. Check the dataset and {cache}."
        )
    if not cached:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, maps=maps, params=params)
    return dict(
        maps=maps,
        params=params,
        names=["P", "w", "h"],
        wavelengths=WAVELENGTHS,
        angles=ANGLES,
        box="broad",
    )


def split(n, seed=0):
    """Return the same training, validation and test indices as main."""
    order = np.random.default_rng(seed).permutation(n)
    tenth = max(n // 10, 1)
    return order[2 * tenth :], order[tenth : 2 * tenth], order[:tenth]


def pixel_statistics(maps):
    """Compute per-pixel mean and regularized standard deviation on training maps."""
    return maps.mean(0), maps.std(0) + 0.02


def box_limits(box="broad"):
    """Bounds of period, fill factor and height for the aSiH dataset."""
    if box != "broad":
        raise ValueError("These experiments use the broad aSiH geometry range.")
    return np.array([200.0, 0.2, 100.0]), np.array([1000.0, 0.8, 1200.0])


def to_unit(params, lo, hi):
    """Convert physical dimensions to normalized period, fill factor and height."""
    scaled = np.array(params, float)
    scaled[..., 1] = scaled[..., 1] / scaled[..., 0]
    return (scaled - lo) / (hi - lo)


def from_unit(unit, lo, hi, sigma=None):
    """Decode dimensions in nm and optionally propagate uncertainty through w = P × fill."""
    scaled = lo + np.asarray(unit, float) * (hi - lo)
    params = scaled.copy()
    params[..., 1] = scaled[..., 1] * scaled[..., 0]
    if sigma is None:
        return params
    sigma = np.asarray(sigma, float) * (hi - lo)
    sigma[..., 1] = np.hypot(scaled[..., 1] * sigma[..., 0], scaled[..., 0] * sigma[..., 1])
    return params, sigma


def process_maps(maps, noise=0.0, level=0.0, shape=0.0, blur_angle=0.0, blur_wavelength=0.0):
    """Apply the BENCH perturbations on the physical grid before changing CNN axes.

    Blur widths in degrees and nm are shared across TE and TM for each grating.
    Each polarization gets its own gain and smooth polynomial distortion. The
    final Gaussian detector noise is independent at every pixel. The random
    draw order matches the original benchmark for the same seed and device.
    """
    is_numpy, single = not torch.is_tensor(maps), np.ndim(maps) == 3
    x = torch.as_tensor(maps, dtype=torch.float32, device=DEVICE if is_numpy else None)
    if single:
        x = x[None]
    n = len(x)
    for width, step, axis in (
        (blur_angle, ANGLES[1] - ANGLES[0], 3),
        (blur_wavelength, WAVELENGTHS[1] - WAVELENGTHS[0], 2),
    ):
        if isinstance(width, (tuple, list)):
            width = width[0] + (width[1] - width[0]) * torch.rand(n, device=x.device)
        elif torch.is_tensor(width):
            width = width.to(x).reshape(n)
        elif width:
            width = torch.full((n,), float(width), device=x.device)
        else:
            continue
        x = _blur(x, width / float(step), axis)
    if level:
        x = x * (1 + level * (2 * torch.rand(n, 2, 1, 1, device=x.device) - 1))
    if shape:
        wavelength = torch.linspace(-1, 1, x.shape[2], device=x.device)
        angle = torch.linspace(-1, 1, x.shape[3], device=x.device)
        basis = torch.stack(
            [torch.outer(wavelength**i, angle**j) for i in range(3) for j in range(3) if i + j > 0]
        )
        coefficients = shape * (2 * torch.rand(n, 2, len(basis), 1, 1, device=x.device) - 1)
        x = x * (1 + (coefficients * basis).sum(2))
    if noise:
        x = x + noise * torch.randn_like(x)
    if single:
        x = x[0]
    return x.cpu().numpy() if is_numpy else x


def _blur(x, width, axis):
    """Apply one Gaussian per sample with repeated edge values."""
    n, channels = x.shape[:2]
    reach = min(math.ceil(3 * float(width.max())), x.shape[axis] - 1)
    if reach == 0:
        return x
    distance = torch.arange(-reach, reach + 1, device=x.device, dtype=x.dtype)[None]
    kernel = torch.exp(-0.5 * (distance / width.clamp_min(1e-3)[:, None]) ** 2)
    kernel = (kernel / kernel.sum(1, keepdim=True)).repeat_interleave(channels, 0)
    kernel = kernel.view(-1, 1, 2 * reach + 1, 1) if axis == 2 else kernel.view(-1, 1, 1, 2 * reach + 1)
    padding = (0, 0, reach, reach) if axis == 2 else (reach, reach, 0, 0)
    padded = F.pad(x.reshape(1, n * channels, *x.shape[2:]), padding, mode="replicate")
    return F.conv2d(padded, kernel, groups=n * channels).view_as(x)
