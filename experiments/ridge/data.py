"""Load full-grid, zero-order maps and reproduce the original geometry split."""

from pathlib import Path

import numpy as np

from helpers import read_folder


def training_data(root, polarization, *, limit=None, quantity="T", angle=None):
    """Read one polarization of a-Si:H, optionally restricting the first N indices."""
    folder = Path(root) / "aSiH" / polarization
    info, targets, names = read_folder(folder)
    if limit is None:
        indices = [i for i, name in enumerate(names) if (folder / name).is_file()]
        if not indices:
            raise FileNotFoundError(f"No simulation files found under {folder}")
    else:
        if not 1 <= limit <= len(names):
            raise ValueError(f"Expected --limit between 1 and {len(names)}")
        indices = list(range(limit))
        # A hole in this prefix would change the historical split.
        for i in indices:
            if not (folder / names[i]).is_file():
                raise FileNotFoundError(f"Missing {folder / names[i]} in the first {limit} simulations")

    wavelengths = np.asarray(info["wavelengths"])
    angles = np.asarray(info["angles"])
    order = info["orders"].index(0)
    if angle is None:
        columns = slice(None)
    else:
        positions = np.flatnonzero(angles == angle)
        if len(positions) != 1:
            raise ValueError(f"{angle:g} degrees is not on the dataset angle grid")
        columns = slice(positions[0], positions[0] + 1)
        angles = angles[columns]

    maps = np.empty((len(indices), len(wavelengths), len(angles), 1), dtype=np.float32)
    for row, i in enumerate(indices):
        with np.load(folder / names[i]) as sample:
            maps[row, ..., 0] = sample[f"{quantity}_orders"][:, columns, order]
    return dict(X=targets[indices], Y=maps, index=np.asarray(indices), material="aSiH",
                wavelengths=wavelengths, angles=angles)


def split(data, seed=0):
    """Split complete geometries 80/10/10 using the branch's seeded permutation."""
    order = np.random.default_rng(seed).permutation(len(data["X"]))
    cuts = np.round(np.array([0.8, 0.9]) * len(order)).astype(int)
    return [dict(data, X=data["X"][part], Y=data["Y"][part], index=data["index"][part])
            for part in np.split(order, cuts)]
