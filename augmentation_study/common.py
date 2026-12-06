"""Optical augmentations and fixed stress tests on the original direct-model grid."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "expanded_study/data/arrays.npz"
POLS = {"TE": ("TE",), "TM": ("TM",), "BOTH": ("TE", "TM")}
TRAIN_SIGMA = {"gauss005": .005, "gauss010": .01, "gauss020": .02}
TEST_SIGMA = {"005": .005, "010": .01, "020": .02, "050": .05}
REPEATS = range(3)


def load_data():
    with np.load(DATA, allow_pickle=False) as archive:
        geometry = archive["geometry"]
        ids = {k: archive[k] for k in ("train_large", "train_old", "val", "legacy_test", "test")}
        features = {p: np.ascontiguousarray(archive["sparse_" + p].reshape(len(geometry), 61*9),
                                            dtype=np.float32) for p in ("TE", "TM")}
    features["BOTH"] = np.concatenate([features["TE"], features["TM"]], axis=1)
    return geometry, features, ids


def measurement_augment(x, y, channel, recipe, seed):
    """Add independent Gaussian noise to half of the original scans each epoch."""
    sigma = TRAIN_SIGMA[recipe]
    rng = np.random.default_rng(seed)
    count = x.shape[0] // 2
    if x.shape != (len(y), len(POLS[channel])*61*9):
        raise ValueError("Incorrect shape for the selected channels")

    def epoch(raw_x, raw_y):
        chosen = rng.choice(len(raw_x), count, replace=False)
        curves = raw_x[chosen]
        curves += sigma * rng.standard_normal(curves.shape, dtype=np.float32)
        augmented = raw_x.copy()
        augmented[chosen] = np.clip(curves, 0, 1)
        return augmented, raw_y

    return epoch


def eval_views(channel, ids, clean_features):
    """Use reproducible Gaussian draws keyed by geometry, repeat and physical channel."""
    curves = clean_features.reshape(len(ids), len(POLS[channel]), 61, 9)
    views = {"clean": clean_features}
    for rep in REPEATS:
        noise = np.empty_like(curves)
        for j, pol in enumerate(POLS[channel]):
            for i, gid in enumerate(ids):
                rng = np.random.default_rng([4337202, rep, int(gid), int(pol == "TM")])
                noise[i, j] = rng.standard_normal((61, 9), dtype=np.float32)
        for label, sigma in TEST_SIGMA.items():
            perturbed = np.clip(curves + sigma * noise, 0, 1)
            views[f"sigma{label}_r{rep}"] = perturbed.reshape(clean_features.shape)
    return views
